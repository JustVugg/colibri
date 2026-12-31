#include "backend_cuda.h"
#include "qwen36_cuda_profile.h"
#define COLI_CUDA_CHAIN_NO_WRAPPERS
#include "cuda_chain.h"
#include "cuda_fp4.h"
  /* CcExpert, CcMoe: the chain's routed experts (coli_cuda_moe_async) */
#include "fp8_format.h"   /* FP8_BLOCK: the shared fmt=8 scale-block edge (see that header) */

#include "backend_gpu_compat.h"
#include "cuda_bd.cuh"        /* a GGUF's block formats: fmt 100 + ggml type (blockdec_host.h's table) */
#include "cuda_bdrp.cuh"      /* the IQ types' GEMV on Volta, over a second copy of the weights */
#include "cuda_uma.h"         /* a shared-memory device's free memory */
#include "cuda_route.cuh"     /* the chain's routes over 256 experts (router_route_k's last block) */
#include "ledger_map.h"       /* LEDGER_OUT: the memory map and the window Ledger reads */
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
#include <cuda_profiler_api.h>
#endif

static_assert(FP8_BLOCK == 128, "fmt=8 on-disk containers carry ceil(dim/128)-edged scale "
              "grids (mint tool, docs/FORMATS.md); FP8_BLOCK is container format, not a "
              "tunable -- an edit here is a format change");

/* Optional fmt=8 decode candidate (COLI_CUDA_F8_WARP=2): cuda_fp8.h maps
 * __nv_cvt_fp8_to_halfraw to an sm_89+ cvt instruction, with a bit-manip
 * fallback below 890. CUDA-only; the HIP build keeps the LUT decode. */
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && defined(CUDART_VERSION) && CUDART_VERSION >= 11080 && !defined(COLI_GPU_PORTABLE_ONLY)
#include <cuda_fp8.h>
#define COLI_F8_HWCVT 1
#else
#define COLI_F8_HWCVT 0
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef COLI_ANS
#include <dietgpu/ans/GpuANSCodec.h>
#include <dietgpu/utils/StackDeviceMemory.h>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#include <sys/stat.h>
#endif

/* The ragged KV cache is hosted by the kv_b tensor and only ever touched by
 * coli_cuda_attention_project_ragged. It is allocated on first use so the
 * many uploaded expert tensors that never see a ragged decode do not each
 * carry 28 KiB of empty slots. */
#ifndef COLI_RAGGED_KV_SLOTS
#define COLI_RAGGED_KV_SLOTS 512
#endif

struct RaggedKVEntry {
    const void *key;
    const float *host_l,*host_r;
    float **latent_pages,**rope_pages;
    int length,page_count,K,R;
};

#ifndef COLI_KV_PAGE_TOKENS
#define COLI_KV_PAGE_TOKENS 64
#endif

static void ragged_kv_clear(RaggedKVEntry *e) {
    for (int i=0;i<e->page_count;i++) {
        if (e->latent_pages[i]) cudaFree(e->latent_pages[i]);
        if (e->rope_pages[i]) cudaFree(e->rope_pages[i]);
    }
    std::free(e->latent_pages);
    std::free(e->rope_pages);
    e->latent_pages=e->rope_pages=nullptr;
    e->length=e->page_count=0;
}

struct ColiCudaTensor {
    void *weights;
    float *scales;
    size_t weight_bytes;
    int fmt, I, O, device;
    int gs;                    /* quant group size; 0 = per-row scales (#334) */
    int ng;                    /* number of scale groups per row = ceil(I/gs) for fmt=4 */
    int row_words;             /* fmt >= 100 (a GGUF's blocks): a row's 32-bit words, zero-padded */
    size_t scale_count;        /* scale elements: ue8m0 bytes for fmt=7, floats otherwise */
    int tracked;
    int weights_owned;
    int arena;                 /* weights and scales in an arena's slot (coli_cuda_tensor_upload_g_at): freed with it, not here */
#ifdef COLI_ANS
    size_t archive_bytes;
    int compressed;
#endif
    RaggedKVEntry *ragged;     /* lazily allocated cache; null until a ragged decode */
    int ragged_count;
    void *pfg_w;               /* pfg_gemm's f16 rows of the weights, kept (pfg_w_keep); NULL: converted each product */
    const void *pfg_w_of;      /* the weights they were made from: read only while they are still the tensor's */
    int pfg_w_tried;           /* pfg_w_keep asked once (1 from the start: a tensor whose rows change, none kept) */
    void *rp;                  /* cuda_bdrp.cuh's copy of an IQ matrix (sm_70, bdrp_of); NULL: none */
    const void *rp_of;         /* the weights it was made from */
    int rp_tried;              /* asked for once: a matrix whose rows change after that gets no other */
};

/* The chain can attest adjacent operations. Standalone callers retain the five-argument entry. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
namespace qwen36_cuda {
static int tensor_gemm_seq(ColiCudaTensor *, float *, const float *, int, void *, uint64_t);
}
#else
extern "C" int coli_cuda_qwen36_gemm_async(ColiCudaTensor *, float *, const float *, int, void *);
#endif
extern "C" int coli_cuda_qwen36_gemm_seq_async(ColiCudaTensor *t, float *y, const float *x, int S, void *stream, uint64_t seq) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    return qwen36_cuda::tensor_gemm_seq(t, y, x, S, stream, seq);
#else
    (void)seq;
    return coli_cuda_qwen36_gemm_async(t, y, x, S, stream);
#endif
}

static size_t tensor_scale_bytes(const ColiCudaTensor *t) {
    if (!t->fmt || t->fmt == 6 || t->fmt == 9) return 0;   /* fmt_scale_free (below) */
    return t->scale_count * (t->fmt == 7 ? sizeof(uint8_t) : sizeof(float));
}

#ifdef COLI_ANS
struct AnsArenaChunk { uint8_t *p; size_t used,cap; };
#endif
struct HcgHalfCache {
    void *storage;
    size_t capacity;
    cudaStream_t owner;
    const float *source;
    size_t source_floats;
    int rows, columns;
    uint64_t epoch, source_epoch, seq;
};

typedef struct {
    int device;
    int compute_major,compute_minor;
    float *x, *y, *gate, *up;
    size_t x_cap, y_cap, gate_cap, up_cap;
    /* Streaming MXFP4 weights are refreshed on every call; only storage is reused. */
    void *mxfp4_weights, *mxfp4_scales;
    size_t mxfp4_weights_cap, mxfp4_scales_cap;
    void *mxfp4_expert_weights, *mxfp4_expert_scales;
    size_t mxfp4_expert_weights_cap, mxfp4_expert_scales_cap;
    /* Staging of the resident dense matvec (coli_cuda_matmul), apart from
     * x/y: the expert group (coli_cuda_expert_group_issue) runs on ctx->stream
     * asynchronously while the engine's thread keeps computing -- qwen38's
     * shared expert and the Qwen3.8 trunk go through coli_cuda_matmul between
     * qt_issue and qt_take. Sharing x/y there overwrote the group's input and
     * output mid-flight (silent, output-only corruption, no CUDA error). */
    float *dx, *dy; size_t dx_cap, dy_cap;
    uint8_t *qx; float *qscale;
    size_t qx_cap, qscale_cap;
    uint8_t *qx_slot[2]; float *qscale_slot[2];
    size_t qx_slot_cap[2], qscale_slot_cap[2];
    const float *qx_src[2]; int qx_S[2], qx_I[2];
    const void *qx_last_w[2]; uint64_t qx_slot_epoch[2], qx_epoch; int qx_only_i8[2];
    HcgHalfCache qx_half;
    int qwen36_active, l2_fetch_changed, device_profile;
    size_t saved_l2_fetch_limit;
    unsigned kernel_mask;
    float *host_x,*host_y,*host_kv; size_t host_x_cap,host_y_cap,host_kv_cap;
    float *aq,*al,*ar,*ac; size_t aq_cap,al_cap,ar_cap,ac_cap;
    float *pipe_buf[27]; size_t pipe_cap[27];   /* scratch persistenti del resident pipeline */
    cudaStream_t stream;
    cudaEvent_t ev_done; int ev_done_ok;        /* resident-group issue completion (#431 PR-C0) */
    void *group_desc; size_t group_desc_cap;
    size_t tensor_count, tensor_bytes;
    int group_pending; size_t group_pending_bytes;   /* async expert-group in flight (Inc.4) */
    void *moe_tab; size_t moe_tab_cap; float *moe_host; size_t moe_host_cap;   /* group_moe_launch's table and row ids */
    struct { cudaStream_t st; void *p; size_t cap; } hcm_scr[4];   /* half scratch per stream for hcm_mix_k & hcm_moe (hcm_scr_get: grown as a call needs) */
    struct { cudaStream_t st; void *p; size_t cap; } hcm_lent;      /* a caller's room for it (coli_cuda_hcm_scratch_lend), first */
    bd_u32 *bdtab;          /* blockdec_host.h's table, made with the first block-format tensor */
    size_t smem_optin;      /* shared bytes a block may ask for (the block GEMVs past 48 KiB) */
    int sms;                /* multiprocessors (f32_gemm_launch's tile) */
    char *moe_stage; size_t moe_stage_slot; int moe_stage_n;   /* coli_cuda_moe_stage: a decode step's host experts' copies */
    struct { cudaStream_t st; void *p; size_t cap; } skp[8];   /* gemv_i8_w4's split partials, a buffer a stream (gemv_sk_part; CUDA: COLI_CUDA_SK_PART=1) */
#ifdef COLI_ANS
    void *ans_raw; size_t ans_raw_cap;
    void *ans_host; size_t ans_host_cap;
    int ans_copy_pending;
    dietgpu::StackDeviceMemory *ans_scratch;
    std::vector<AnsArenaChunk> *ans_chunks;
#endif
} DeviceContext;

typedef struct {
    const void *g,*u,*d; const float *gs,*us,*ds;
    int gf,uf,df,rows,offset;
    int ggs,ugs,dgs;      /* per-tensor quant group size; 0 = per-row scales (#334 fmt=4) */
} GroupDesc;

static bool use_plain_swiglu_schedule(const DeviceContext *ctx) {
    if (!ctx->qwen36_active) return false;
    switch (ctx->device_profile) {
    case Q36_GPU_A100:
    case Q36_GPU_3090:
    case Q36_GPU_AMPERE:
    case Q36_GPU_L40S:
        return true;
    default:
        return false;
    }
}

static bool use_dense_i8_schedule(const DeviceContext *ctx) {
    if (!ctx->qwen36_active) return false;
    switch (ctx->device_profile) {
    case Q36_GPU_PRO4000:
    case Q36_GPU_PRO6000:
    case Q36_GPU_HOPPER:
        return true;
    default:
        return false;
    }
}

static bool use_short_projection_kernels(const DeviceContext *ctx) {
    if (!ctx->qwen36_active) return false;
    switch (ctx->device_profile) {
    case Q36_GPU_4090:
    case Q36_GPU_5090:
    case Q36_GPU_PRO6000:
        return true;
    default:
        return false;
    }
}

static bool is_qwen36_pro6000(const DeviceContext *ctx) {
    return ctx->qwen36_active && ctx->device_profile == Q36_GPU_PRO6000;
}

static DeviceContext g_ctx[COLI_CUDA_MAX_DEVICES];
static std::mutex g_qx_half_mutex[COLI_CUDA_MAX_DEVICES];
static std::mutex &hcg_half_mutex(const DeviceContext *ctx) { return g_qx_half_mutex[ctx - g_ctx]; }
static std::atomic<int> g_qx_half_active[COLI_CUDA_MAX_DEVICES];
static std::atomic<int> &hcg_half_active(const DeviceContext *ctx) { return g_qx_half_active[ctx - g_ctx]; }
static int g_nctx;
static uint64_t g_group_calls,g_group_experts,g_group_rows;
static double g_group_h2d_ms,g_group_kernel_ms,g_group_d2h_ms;
static uint64_t g_device_group_calls[COLI_CUDA_MAX_DEVICES];
static uint64_t g_device_group_experts[COLI_CUDA_MAX_DEVICES];
static uint64_t g_device_group_rows[COLI_CUDA_MAX_DEVICES];
static double g_device_group_h2d_ms[COLI_CUDA_MAX_DEVICES];
static double g_device_group_kernel_ms[COLI_CUDA_MAX_DEVICES];
static double g_device_group_d2h_ms[COLI_CUDA_MAX_DEVICES];
static std::mutex g_group_stats_mu;
#ifdef COLI_ANS
static FILE *g_ans_sidecar;
static int g_ans_sidecar_pack;
#if defined(__linux__)
static int g_ans_direct_fd=-1;
static off_t g_ans_direct_off;
#endif
static uint64_t g_ans_load_records;
static double g_ans_header_s,g_ans_read_s,g_ans_stage_s,g_ans_enqueue_s;
static int g_ans_profile_printed;
static double ans_now_s(){
    using clock=std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
#endif

static int cuda_ok(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return 1;
    std::fprintf(stderr, "[CUDA] %s: %s\n", what, cudaGetErrorString(err));
    (void)cudaGetLastError();   /* consume the sticky error: a failed call must
                                   not poison the next launch's error check */
    return 0;
}

static DeviceContext *find_ctx(int device) {
    for (int i = 0; i < g_nctx; i++) if (g_ctx[i].device == device) return &g_ctx[i];
    return nullptr;
}

/* cudaSetDevice on every call doubles expert-matmul time on 2 GPUs when the
 * serial expert loop alternates devices (measured on RTX 5090 + 4090: 14.3s
 * -> 25.4s per 32 tokens), so the switch is skipped when the thread is already
 * on the device. The runtime is asked which one it is (cudaGetDevice reads the
 * thread's own state, no driver call): the tier (cu_xb.cu) and the chain
 * (cuda_chain.cu) switch it with cudaSetDevice of their own, which a cache kept
 * here did not see, and the next call for the other device then ran on the
 * wrong one with its streams and pointers (an illegal address on the first
 * request with the chain on device 0 and the experts on device 1). */
static int select_ctx(DeviceContext *ctx, bool force = false) {
    if (!ctx) return 0;
    int cur = -1;
    if (!force && cudaGetDevice(&cur) == cudaSuccess && cur == ctx->device) return 1;
    return cuda_ok(cudaSetDevice(ctx->device), "select device");
}

/* fmt=6 (E8/IQ3) geometry, mirroring quant.h. A super-block packs 256 weights
 * into 98 bytes: 64 codebook indices, 8 words of (4x7 signs + 4-bit sub-scale),
 * and one fp16 super-scale. Scales live INSIDE the block, so fmt=6 tensors carry
 * no separate scale array (#452). */
#define COLI_E8_QK      256
#define COLI_E8_SUB      32
#define COLI_E8_BBYTES   98

/* Formats with no separate scale buffer: fmt=0 (f32) and fmt=9 (bf16) carry
 * their magnitude in the weights themselves, fmt=6 keeps its scales inside each
 * block. None of them has a scale array to allocate, upload, charge against the
 * device budget or refresh -- the rule lives here so the call sites that used to
 * spell out `fmt && fmt != 6` cannot drift apart as formats are added. */
__host__ __device__ static int fmt_scale_free(int fmt) {
    return fmt == 0 || fmt == 6 || fmt == 9;
}

__host__ __device__ static size_t row_bytes(int fmt, int I) {
    if (fmt == 0) return (size_t)I * sizeof(float);
    if (fmt == 1) return (size_t)I;
    if (fmt == 2 || fmt == 4) return (size_t)(I + 1) / 2;   /* fmt=4: same packed int4 */
    if (fmt == 3) return (size_t)(I + 3) / 4;
    if (fmt == 4) return (size_t)(I + 1) / 2;   /* grouped int4: nibbles like fmt 2 */
    if (fmt == 7) return (size_t)(I + 1) / 2;   /* MXFP4: e2m1 nibbles, 2 per byte */
    if (fmt == 6) return (size_t)(((int64_t)I + COLI_E8_QK - 1) / COLI_E8_QK) * COLI_E8_BBYTES;
    if (fmt == 8) return (size_t)I;             /* fp8-e4m3: raw bytes, layout of fmt=1 */
    if (fmt == 9) return (size_t)I * 2;         /* bf16: two raw bytes per weight, no scales */
    return 0;
}

/* fmt=9 (bf16) decode. bf16 -> f32 is the identity on the top 16 bits: no
 * rounding, no table, no <cuda_bf16.h> dependency. Mirrors the CPU reference
 * bf16_to_f32 in st.h bit for bit, NaN and Inf patterns included. */
__device__ static inline float bf16_at(const uint8_t *base, size_t i) {
    return __uint_as_float((uint32_t)reinterpret_cast<const uint16_t *>(base)[i] << 16);
}

/* The E8 codebook, uploaded once per device from quant.h's e8_grid so the table
 * has a single source of truth and cannot drift from the CPU decoder. */
__constant__ uint8_t c_e8_grid[256][4];

/* The fmt=8 e4m3 decode table, uploaded once per device from quant.h's
 * E4M3_LUT — same single-source-of-truth arrangement as c_e8_grid. Uploads of
 * fmt=8 tensors are refused until it is published (g_fp8_lut_ready): a kernel
 * reading the zero-initialized table would compute silent zeros, the exact
 * failure mode this format's dispatch work exists to prevent. */
__constant__ float c_e4m3[256];
static int g_fp8_lut_ready;

/* A super-block is 98 bytes, so nothing inside it is guaranteed 4- or 2-byte
 * aligned: assemble the words byte-wise instead of dereferencing. */
__device__ __forceinline__ uint32_t e8_ld_u32(const uint8_t *p){
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
/* Mirrors e8_fp16_to_f32 rather than calling __half2float, so the two decoders
 * cannot disagree on subnormals. */
__device__ __forceinline__ float e8_fp16(const uint8_t *p){
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1]<<8);
    uint32_t sign=(uint32_t)(h&0x8000)<<16, exp=(h>>10)&0x1F, man=h&0x3FF, bits;
    if (!exp)         bits = man ? (sign|((127u-15u+1u-1u)<<23)|(man<<13)) : sign;
    else if (exp==31) bits = sign|0x7F800000u|(man<<13);
    else              bits = sign|((exp+112u)<<23)|(man<<13);
    float f; memcpy(&f,&bits,4); return f;
}
/* Expand one 32-weight sub-block; mirrors e8_expand_sub in quant.h. */
__device__ __forceinline__ void e8_expand_sub_dev(const uint8_t *blk, int ib, float d, float *out){
    uint32_t word = e8_ld_u32(blk + COLI_E8_QK/4 + ib*4);
    float db = d * (0.5f + (float)((word>>28)&0xF)) * 0.5f;
    const uint8_t *idx = blk + ib*8;
    for (int l=0;l<4;l++){
        uint32_t seven=(word>>(7*l))&0x7F;
        const uint8_t *g0=c_e8_grid[idx[l*2+0]], *g1=c_e8_grid[idx[l*2+1]];
        int par=0;
        for (int j=0;j<8;j++){
            int neg = j<7 ? (int)((seven>>j)&1) : 0;
            if (j<7) par^=neg; else neg=par;        /* odd parity closes the block */
            float mag = (j<4 ? (float)g0[j] : (float)g1[j-4]) * 0.5f;
            out[l*8+j] = neg ? -mag*db : mag*db;
        }
    }
}

/* ---- MXFP4 (OCP microscaling FP4), fmt=7 -----------------------------------
 * Same layout the CPU path decodes in quant.h's matmul_mxfp4, and the same two
 * tricks, so the two agree bit for bit:
 *
 *   packed [O, I/2]  u8 — e2m1 nibbles, LOW nibble = even column, bit3 = sign,
 *                         bits 0..2 index {0,.5,1,1.5,2,3,4,6}
 *   scales [O, I/32] u8 — ue8m0 exponent per 32-column group, w = v * 2^(s-127)
 *
 * The exponent is decoded as a bit pattern rather than exp2f: (uint32)s << 23
 * reinterpreted as float IS 2^(s-127) for s in [1,254], and reproduces the CPU
 * path's documented edge behaviour exactly -- s=0 gives +0 and s=255 gives +inf
 * on both sides. Using exp2f here would agree for the normal range and diverge
 * at the ends, which is precisely where a silent mismatch would hide.
 *
 * The LUT holds DOUBLED values so every entry is an exact small integer; the
 * compensating 0.5f rides along in mx4_scale_dev, as it does on the CPU. */
/* Decoded arithmetically rather than from a __constant__ table: a file-scope
 * __constant__ array with static linkage is initialised per translation unit,
 * and this kernel is also compiled into the HIP build and the DLL, where that
 * silently yields garbage. The magnitude is 2^(exp-1) * 0.5 for exp in 1..3 and
 * 0 for exp 0, which is exactly the OCP e2m1 table {0,.5,1,1.5,2,3,4,6}. */
__device__ static inline float mx4_decode(int n) {
    int mant = n & 1, exp = (n >> 1) & 3;
    float mag = exp ? ldexpf(1.0f + 0.5f * (float)mant, exp - 1) : 0.5f * (float)mant;
    return (n & 8) ? -mag : mag;
}

__device__ static inline float mx4_scale_dev(uint8_t s) {
    union { uint32_t u; float f; } b;
    b.u = static_cast<uint32_t>(s) << 23;
    return b.f;
}

/* e2m1 nibble at column i of a packed row. */
__device__ static inline float mx4_weight_at(const uint8_t *q, int i) {
    uint8_t v = q[i >> 1];
    return mx4_decode((i & 1) ? (v >> 4) : (v & 15));
}

/* Generic per-element weight decode for the kernels that need one (the absorb
 * kernels and the generic grouped-expert path). fmt=3 (int2) is now an EXPLICIT
 * branch and the fall-through is a refusal.
 *
 * It used to be the other way round: int2 was the fall-through, so every format
 * this function does not decode -- fmt=5 (int3-g64), fmt=6 (E8/IQ3), and
 * anything added later -- was read as 2-bit values and returned numbers.
 * (fmt=8 was in that misread set too, then refused, until it gained its own
 * explicit branch below for the absorb path.) Meanwhile the CPU functions
 * doing the same job on the same tensor, qt_addrow and qt_matvec_rows
 * (colibri.c), both exit(1) naming the function and the fmt. Two backends,
 * identical unsupported input, one refusing and one fabricating: that
 * asymmetry is the defect, independent of any particular format's arrival.
 *
 * WHY __trap() AND NOT A DIAGNOSTIC. This is device code inside a running
 * kernel; there is no stderr to name the tensor on and no way to unwind. __trap
 * aborts the kernel and poisons the context, so the next cuda_ok() call on the
 * host reports a failure instead of the caller consuming fabricated values --
 * the same "stop rather than misread" outcome as the CPU's exit(1), reached the
 * only way device code can reach it.
 *
 * IT IS A BACKSTOP, NOT THE PRIMARY GATE -- and the gates above it are several
 * DIFFERENT checks, not one. Naming them exactly, because "every launcher checks
 * coli_cuda_weight_at_supported" would be false and a reader will verify it:
 *   - UPLOAD is the widest gate. coli_cuda_tensor_upload{,_g} refuse when
 *     row_bytes(fmt,I) == 0, which is every fmt this file has no row stride for --
 *     fmt=5 (int3-g64), every negative fmt, every unknown fmt. Those can never
 *     become a ColiCudaTensor at all, so the uploadable set is {0,1,2,3,4,6,7,8}.
 *   - quant_matmul dispatches 6, 7, 4 and 8 in explicit branches of its own, so
 *     the generic else that calls this function sees only 0/1/2/3 out of that set.
 *   - the generic grouped-expert path refuses gf>3 || uf>3 || df>3 on the host.
 *   - the absorb call sites (the other caller of this function) are the ones
 *     gated by coli_cuda_weight_at_supported, via absorb_fmt_ok below -- one
 *     caller, not "every launcher".
 * Each of those is sufficient on its own for the sites it covers; this trap
 * exists because none of them is a property of THIS function. Reaching this line
 * means a launch site got past its own gate, which is a bug in that gate. */
__device__ static float weight_at(const void *weights, int fmt, size_t row, int i) {
    const uint8_t *base = static_cast<const uint8_t *>(weights) + row;
    if (fmt == 0) return reinterpret_cast<const float *>(base)[i];
    if (fmt == 1) return static_cast<float>(reinterpret_cast<const int8_t *>(base)[i]);
    /* fmt=8 (fp8-e4m3): raw byte, same layout as fmt=1 (row_bytes(8,I)==I), decoded
     * through the shared c_e4m3 LUT (same table quant_matmul's fmt==8 branch reads,
     * uploaded once by coli_cuda_fp8_set_lut). Callers gate on the LUT being live
     * before a fmt=8 tensor ever reaches this function (coli_cuda_tensor_upload
     * refuses the upload otherwise), so the table is always populated here. Returns
     * the decoded WEIGHT only, unscaled -- absorb_scale below applies the
     * per-128x128-block scale, exactly like every other quantized fmt returns
     * unscaled through this function. */
    if (fmt == 8) return c_e4m3[base[i]];
    const uint8_t *q = base;
    if (fmt == 2 || fmt == 4) {                               /* fmt=4: same nibble layout */
        uint8_t v = q[i >> 1];
        int n=(i&1)?(v>>4):(v&15); return static_cast<float>(n&8?n-16:n);
    }
    if (fmt == 3) {                                           /* int2 */
        uint8_t v = q[i >> 2];
        return static_cast<float>(((v >> ((i & 3) * 2)) & 3) - 2);
    }
    __trap();
    return 0.0f;   /* not reached: __trap() does not return */
}

/* Scale for output `row`, input element `k`. Three layouts reach this: fmt=4
 * (grouped int4) stores ng scales per row at scales[row*ng + k/gs]; fmt=8
 * (fp8-e4m3) stores one scale per 128x128 BLOCK, block-row-major, and is
 * handled by its own branch below; every OTHER quantized format has one scale
 * per row at scales[row]. Mirrors quant_matmul's fmt==4 branch so the
 * attention absorb kernels apply per-group scales instead of the per-row
 * (fmt=2) semantic that crashed #298's g64 kv_b. */
__device__ static float absorb_scale(const float *wscale, int fmt, int gs, int ng, int row, int k) {
    if (fmt_scale_free(fmt)) return 1.f;
    if (fmt == 8) {
        /* fp8-e4m3: one f32 scale per 128x128 BLOCK, block-row-major
         * ([ceil(O/128), ceil(I/128)]), exactly quant_matmul's fmt==8 indexing
         * (scl[i >> 7] on a scale row selected by o >> 7) and matmul_fp8's CPU
         * reference (quant.h). `ng` here is coli_cuda_tensor_upload's t->ng,
         * which for fmt=8 is set to ceil(I/128) specifically (not the fmt=4
         * group count) -- see the upload-time assignment there. `gs` is unused
         * for fmt=8 (always 0, only fmt=4 sets it), so the block edge is the
         * fixed FP8_BLOCK constant (fp8_format.h, shared with the CPU side),
         * not a caller-supplied group size. Rounding note: the GEOMETRY here
         * matches quant_matmul_f8w/matmul_fp8, but their fp8 accumulation
         * convention (f32 partial per block, scale once per partial, double
         * across blocks) is NOT carried into the absorb kernels -- they apply
         * the scale per element into a float accumulator, matching their own
         * fmt=4 arm's long-standing behavior; CPU-vs-CUDA absorb divergence
         * is an accepted, documented class (#510). */
        int rowBlk = row / FP8_BLOCK, colBlk = k / FP8_BLOCK;
        return wscale[(size_t)rowBlk * ng + colBlk];
    }
    if (fmt != 4) return wscale[row];
    int g = k / gs; if (g >= ng) g = ng - 1;   /* tail of the last (partial) group */
    return wscale[(size_t)row * ng + g];
}

__global__ static void offset_to_signed_s4(uint8_t *q,size_t n){
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)q[i]^=0x88;
}

/* ---- fmt=8 (fp8-e4m3) warp decode/accumulate helpers -----------------------
 * The fmt=8 dot products are compared against the CPU reference (quant.h
 * matmul_fp8) by the cross-tier parity tests, so this TU must never be built
 * with fast-math: nvcc's --use_fast_math implies -ftz=true, which flushes the
 * scale*subnormal contributions the denormal-scale test pins down. (-ftz has
 * no macro of its own to test; the Makefile pins -ftz=false on the nvcc line.) */
#if (defined(__USE_FAST_MATH__) && !defined(COLI_GPU_PORTABLE_ONLY)) || defined(__FAST_MATH__)   /* the migration tool predefines nvcc's */
#error "backend_cuda.cu: fmt=8 kernels forbid fast-math builds (FTZ breaks CPU parity)"
#endif

/* Fixed-order 5-shuffle reduce over a 32-lane logical warp. Width pinned to 32
 * so a HIP wave64 device does not fold two output rows into one reduction. */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define f8_shfl_down(v,o) __shfl_down((v),(o),32)
#else
#define f8_shfl_down(v,o) __shfl_down_sync(0xffffffffu,(v),(o),32)
#endif

/* Decode one e4m3 byte. Default: a __shared__ copy of c_e4m3 — per-thread
 * data-dependent indices are the __constant__ cache's documented worst case
 * (accesses to different addresses within a warp serialize), while shared
 * memory takes them at full rate. HW=1 (COLI_CUDA_F8_WARP=2, CUDA-only): the
 * cuda_fp8.h route. Every finite e4m3 value is exactly representable in f16,
 * so the two paths should agree bit for bit — but the on-device 256-value
 * sweep is the authority, and the LUT stays the default until the sweep
 * certifies the cvt path on the target silicon. */
template<int HW>
__device__ __forceinline__ float f8_dec(const float *slut, uint8_t b){
#if COLI_F8_HWCVT
    if (HW) return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
#endif
    return slut[b];
}

/* One 128-column scale block, one warp: 32 lanes x 4 bytes is the exact
 * FP8_BLOCK fit. Weights are decoded once and reused across ns activation
 * rows (weights are the traffic; activations come from cache), then each
 * row's per-lane products are tree-reduced in fixed order — the block partial
 * lands in LANE 0 of gp[]/up_[] (other lanes hold partials). vec picks the
 * LOAD width only (uchar4/float4 on aligned full blocks, guarded bytes on
 * tails and unaligned bases — e.g. zero-copy views: correct, slower); both
 * load paths feed ONE shared product/accumulate sequence below, and the
 * vec/byte parity test asserts their bit-equality on identical data. Tail
 * padding contributes +0.0f terms, which can at most flip a -0.0 partial to
 * +0.0. DUAL folds a second weight row (gate+up) against the same
 * activations without re-reading x. The per-row arithmetic never depends on
 * ns or s, so S-tiling cannot reorder a dot (B5). */
template<int HW,int DUAL>
__device__ __forceinline__ void f8w_block(const float *slut,const uint8_t *gr,
        const uint8_t *ur,const float *xs,int xstride,int ns,int base,int len,
        int vec,float *gp,float *up_){
    int lane=threadIdx.x&31,i0=base+lane*4,full=vec&&len==128;
    float gw[4],uw[4]={0,0,0,0};
    if(full){
        uchar4 q=*(const uchar4*)(gr+i0);
        gw[0]=f8_dec<HW>(slut,q.x);gw[1]=f8_dec<HW>(slut,q.y);
        gw[2]=f8_dec<HW>(slut,q.z);gw[3]=f8_dec<HW>(slut,q.w);
        if(DUAL){uchar4 r=*(const uchar4*)(ur+i0);
            uw[0]=f8_dec<HW>(slut,r.x);uw[1]=f8_dec<HW>(slut,r.y);
            uw[2]=f8_dec<HW>(slut,r.z);uw[3]=f8_dec<HW>(slut,r.w);}
    }else for(int k=0;k<4;k++){
        int in=i0+k<base+len;
        gw[k]=in?f8_dec<HW>(slut,gr[i0+k]):0.f;
        if(DUAL)uw[k]=in?f8_dec<HW>(slut,ur[i0+k]):0.f;
    }
    for(int s=0;s<ns;s++){
        const float *xr=xs+(size_t)s*xstride;
        float xv[4];
        if(full){
            float4 xf=*(const float4*)(xr+i0);
            xv[0]=xf.x;xv[1]=xf.y;xv[2]=xf.z;xv[3]=xf.w;
        }else for(int k=0;k<4;k++) xv[k]=i0+k<base+len?xr[i0+k]:0.f;
        float g=0,u=0;
        for(int k=0;k<4;k++){g+=xv[k]*gw[k];if(DUAL)u+=xv[k]*uw[k];}
        for(int off=16;off;off>>=1){g+=f8_shfl_down(g,off);if(DUAL)u+=f8_shfl_down(u,off);}
        gp[s]=g;if(DUAL)up_[s]=u;
    }
}

/* Dense fmt=8 rework: quant_matmul's fmt=8 branch as its OWN kernel, so
 * COLI_CUDA_F8_WARP=0 restores the fully original dense behavior too (the
 * host picks in quant_matmul_launch). Same grid/block contract as
 * quant_matmul: one 256-thread block per (o,s). Accumulation mirrors the CPU
 * reference: f32 partial per 128-block (f8w_block), the scale applied ONCE
 * per partial, double across blocks. Warps stride the block axis; the
 * cross-warp double sum runs in fixed warp order, so the reduction order is
 * a pure function of the dims. Decode reads a shared copy of c_e4m3
 * (data-dependent __constant__ indices serialize); the cvt candidate stays
 * grouped-path-only until certified. NaN bytes decode to NaN and propagate,
 * same policy as the CPU path. */
__global__ static void quant_matmul_f8w(float *y,const float *x,const void *weights,
                                        const float *scales,int S,int I,int O){
    COLI_PDL_WAIT();
    int o=blockIdx.x,s=blockIdx.y;
    const float *xs=x+(size_t)s*I;
    __shared__ float slut[256];
    __shared__ double dsum[32];
    for(int i=threadIdx.x;i<256;i+=blockDim.x) slut[i]=c_e4m3[i];
    __syncthreads();
    const uint8_t *wrow=(const uint8_t*)weights+(size_t)o*I;
    const float *scl=scales+(size_t)(o>>7)*(size_t)((I+127)>>7);
    int warp=threadIdx.x>>5,nw=blockDim.x>>5,nblk=(I+127)>>7;
    int vec=!(I&3)&&!((size_t)wrow&3)&&!((size_t)xs&15);
    double a=0;
    for(int bi=warp;bi<nblk;bi+=nw){
        int base=bi<<7,len=I-base<128?I-base:128;
        float p;
        f8w_block<0,0>(slut,wrow,nullptr,xs,0,1,base,len,vec,&p,nullptr);
        if(!(threadIdx.x&31)) a+=(double)p*scl[bi];
    }
    if(!(threadIdx.x&31)) dsum[warp]=a;
    __syncthreads();
    if(!threadIdx.x){
        for(int w=1;w<nw;w++) a+=dsum[w];
        y[(size_t)s*O+o]=(float)a;
    }
    (void)S;
}

/* fmt 8 (E4M3 with a scale per 128 x 128 block) as f16 rows for a prompt chunk's tensor-core tiles (tensor_gemm_async):
 * each weight its E4M3 value times its block's scale, rounded to f16 once, as a GGUF block matrix's weights reach the
 * same tiles. Four weights a thread (I a multiple of 4). */
__global__ static void f8_half_k(__half *__restrict__ wh, const uint8_t *__restrict__ w, const float *__restrict__ sc,
                                 int I, size_t n) {
    COLI_PDL_WAIT();
    __shared__ float slut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) slut[i] = c_e4m3[i];
    __syncthreads();
    const size_t nb = (size_t)((I + 127) >> 7), step = (size_t)gridDim.x * blockDim.x * 4;
    for (size_t k = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4; k < n; k += step) {
        const size_t o = k / (size_t)I, i = k % (size_t)I;
        const float s = sc[(o >> 7) * nb + (i >> 7)];
        const uint32_t q = *reinterpret_cast<const uint32_t *>(w + k);
        __half2 *d = reinterpret_cast<__half2 *>(wh + k);
        d[0] = __floats2half2_rn(slut[q & 255u] * s, slut[(q >> 8) & 255u] * s);
        d[1] = __floats2half2_rn(slut[(q >> 16) & 255u] * s, slut[q >> 24] * s);
    }
}

__global__ static void quant_matmul(float *y, const float *x, const void *weights,
                                    const float *scales, int fmt, int S, int I, int O,
                                    size_t rb, int gs, int ng) {
    COLI_PDL_WAIT();
    int o = blockIdx.x;
    int s = blockIdx.y;
    float sum = 0.0f;
    size_t row = (size_t)o * rb;
    const float *xs = x + (size_t)s * I;
    if (fmt == 6) {
        /* E8/IQ3: decode is per 32-weight sub-block, so threads stride over
         * sub-blocks rather than elements -- expanding once per 32 weights
         * instead of redoing the word/parity work for every element. */
        const uint8_t *wrow = static_cast<const uint8_t *>(weights) + row;
        int nsub = (I + COLI_E8_SUB - 1) / COLI_E8_SUB;
        for (int sb = threadIdx.x; sb < nsub; sb += blockDim.x) {
            const uint8_t *blk = wrow + (size_t)(sb / (COLI_E8_QK/COLI_E8_SUB)) * COLI_E8_BBYTES;
            float w[COLI_E8_SUB];
            e8_expand_sub_dev(blk, sb % (COLI_E8_QK/COLI_E8_SUB), e8_fp16(blk+96), w);
            int off = sb*COLI_E8_SUB, n = I-off < COLI_E8_SUB ? I-off : COLI_E8_SUB;
            for (int k=0;k<n;k++) sum += xs[off+k]*w[k];
        }
    } else if (fmt == 7) {
        /* MXFP4: one ue8m0 exponent per 32 columns. The SCALAR CPU reference
         * (quant.h matmul_mxfp4's scalar loop -- its AVX2 sibling applies the
         * scale per 8-lane FMA instead and disagrees with it at s=255)
         * accumulates each 32-group UNSCALED and multiplies the group
         * subtotal by the scale once. For scales in [0,254] -- every value a
         * real checkpoint contains -- the scale is a finite power of two,
         * scaling each element or the subtotal is exact either way, so
         * threads stride over columns exactly as before and outputs stay
         * bit-identical with prior builds. s=255 decodes to +inf (the
         * documented edge), and there the application point is visible:
         * per-element scaling turns every zero product into 0*inf = NaN,
         * where the scalar reference's finite-subtotal-times-inf keeps the
         * group's sign. Rows carrying a 255 scale byte therefore take the
         * per-group path mirroring that scalar loop; the row's +-inf/NaN
         * classification does not depend on summation order unless several
         * large-finite (s~254) group results overflow only in aggregate --
         * out-of-domain either way -- so the tree reduce below needs no
         * change. */
        const uint8_t *wrow = static_cast<const uint8_t *>(weights) + row;
        const uint8_t *scl = reinterpret_cast<const uint8_t *>(scales) + (size_t)o * ng;
        __shared__ int scale_inf;
        if (!threadIdx.x) scale_inf = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < ng; g += blockDim.x)
            if (scl[g] == 255) scale_inf = 1;
        __syncthreads();
        if (!scale_inf) {
            for (int i = threadIdx.x; i < I; i += blockDim.x) {
                int g = i >> 5;
                if (g >= ng) g = ng - 1;
                sum += xs[i] * mx4_weight_at(wrow, i) * mx4_scale_dev(scl[g]);
            }
        } else {
            for (int g = threadIdx.x; g < ng; g += blockDim.x) {
                /* same element->group mapping as the clamp above: the last
                 * group takes every remaining column, a group past the data
                 * contributes nothing */
                int base = g << 5, end = base + 32;
                if (g == ng - 1 || end > I) end = I;
                if (base >= end) continue;
                float ga = 0.0f;
                for (int i = base; i < end; i++)
                    ga += xs[i] * mx4_weight_at(wrow, i);
                sum += ga * mx4_scale_dev(scl[g]);
            }
        }
    } else if (fmt == 4) {
        /* Grouped int4: one f32 scale per gs elements along I (ng groups per row).
         * Scale layout: scales[o*ng + g]. Each thread strides through I, applying
         * the appropriate group scale as it crosses group boundaries. This matches
         * the CPU matmul_i4_grouped accumulation exactly. */
        const float *scl = scales + (size_t)o * ng;
        for (int i = threadIdx.x; i < I; i += blockDim.x) {
            int g = i / gs;
            if (g >= ng) g = ng - 1;  /* tail elements in the last (partial) group */
            sum += xs[i] * weight_at(weights, fmt, row, i) * scl[g];
        }
    } else if (fmt == 8) {
        /* fp8-e4m3 (matmul_fp8): one byte per weight (layout of fmt=1), one f32
         * scale per 128x128 BLOCK of [O,I] — scales[(o/128)*ceil(I/128) + i/128].
         * The block edge is a fixed property of the format (FP8_BLOCK), so the
         * geometry derives from I alone and gs/ng are ignored: this branch is
         * correct no matter which call site launched it. NaN bytes decode to NaN
         * through the LUT and propagate, same policy as the CPU path. This is
         * the ORIGINAL dense path, kept for COLI_CUDA_F8_WARP=0; the default
         * routes fmt=8 to quant_matmul_f8w instead (quant_matmul_launch). */
        const uint8_t *wrow = static_cast<const uint8_t *>(weights) + row;
        const float *scl = scales + (size_t)(o / FP8_BLOCK) * (size_t)((I + FP8_BLOCK - 1) / FP8_BLOCK);
        for (int i = threadIdx.x; i < I; i += blockDim.x)
            sum += xs[i] * c_e4m3[wrow[i]] * scl[i / FP8_BLOCK];
    } else if (fmt == 9) {
        /* bf16: the magnitude is in the weight, so there is nothing to apply
         * before or after the reduce -- see the epilogue's scale-free test. */
        const uint8_t *wrow = static_cast<const uint8_t *>(weights) + row;
        for (int i = threadIdx.x; i < I; i += blockDim.x)
            sum += xs[i] * bf16_at(wrow, (size_t)i);
    } else {
        for (int i = threadIdx.x; i < I; i += blockDim.x)
            sum += xs[i] * weight_at(weights, fmt, row, i);
    }

    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int n = blockDim.x >> 1; n; n >>= 1) {
        if (threadIdx.x < n) partial[threadIdx.x] += partial[threadIdx.x + n];
        __syncthreads();
    }
    if (!threadIdx.x)
        /* fmt 4/6/7/8 already applied their scaling inside the loop: 4 and 7 are
         * per-group (one scale per gs / per 32 columns), 6 carries it in the
         * block header, 8 reads a per-128 block scale alongside the weights.
         * Only the per-row formats get the trailing multiply --
         * and for fmt=7 `scales` points at ue8m0 BYTES, so reading it as float
         * here does not merely double-scale, it reads garbage. The scale-free
         * formats (0, 6, 9) are excluded through the shared predicate: they have
         * no `scales` array at all, so the multiply would dereference NULL. */
        y[(size_t)s * O + o] = (!fmt_scale_free(fmt) && fmt != 4 && fmt != 7 && fmt != 8) ? partial[0] * scales[o] : partial[0];
}

/* fmt=6 activation rotation, y = Q^T x for Q = D*H/sqrt(n) (#452). One block per
 * row; the power-of-two block is staged in shared memory, capping n at 4096
 * floats -- which covers every block GLM produces (6144 -> 2048+4096, 1536 ->
 * 512+1024). The sign stream is regenerated in-kernel from the same xorshift64*
 * that quant.h's e8_signs uses, so no rotation data is stored or uploaded.
 *
 * Placement note: all routed experts of a layer share one gate/up input, so that
 * rotation belongs to the CALLER (once per layer). This kernel exists for the
 * down projection, whose input is the per-expert silu(gate)*up product and so
 * cannot be shared -- mirroring colibri.c's split at moe(). */
__global__ static void e8_rot_rows_kernel(float *rows, int dim, int off, int n){
    extern __shared__ float sh[];
    __shared__ uint8_t sbits[4096/8];
    if (!threadIdx.x) {
        uint64_t s = 417u + (uint64_t)n;
        for (int i=0;i<(n+7)/8;i++){
            s^=s>>12; s^=s<<25; s^=s>>27;
            sbits[i] = (uint8_t)((s*2685821657736338717ULL)>>56);
        }
    }
    __syncthreads();
    float *row = rows + (size_t)blockIdx.x*dim + off;
    for (int i=threadIdx.x;i<n;i+=blockDim.x){
        float v=row[i];
        sh[i] = (sbits[i>>3]>>(i&7)&1) ? -v : v;
    }
    __syncthreads();
    for (int len=1;len<n;len<<=1){
        for (int j=threadIdx.x;j<n/2;j+=blockDim.x){
            int i = (j/len)*(len<<1) + (j%len);
            float u=sh[i], v=sh[i+len];
            sh[i]=u+v; sh[i+len]=u-v;
        }
        __syncthreads();
    }
    float sc=rsqrtf((float)n);
    for (int i=threadIdx.x;i<n;i+=blockDim.x) row[i]=sh[i]*sc;
}

/* Rotate nr rows in place, tiling non-power-of-two dims block-diagonally exactly
 * as e8_rot_rows does. Returns 0 if a block exceeds the shared-memory cap. */
static int e8_rot_rows_dev(float *rows, int nr, int dim, cudaStream_t stream){
    int off = 0;
    while (off < dim) {
        int rem = dim-off, b = rem & (-rem);
        while (b > 4096) b >>= 1;
        e8_rot_rows_kernel<<<(unsigned)nr, 256, (size_t)b*sizeof(float), stream>>>(rows, dim, off, b);
        if (cudaGetLastError() != cudaSuccess) return 0;
        off += b;
    }
    return 1;
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* The caller must have selected ctx's device. */
static void apply_l2_fetch_limit(DeviceContext *ctx, int enabled) {
    if (ctx->compute_major < 8) return;
    if (enabled && !ctx->l2_fetch_changed) {
        const char *val = getenv("COLI_CUDA_L2_GRAN");
        int gran = val && *val ? atoi(val) : 128;
        if (gran > 0 && cudaDeviceGetLimit(&ctx->saved_l2_fetch_limit, cudaLimitMaxL2FetchGranularity) == cudaSuccess)
            ctx->l2_fetch_changed = cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, (size_t)gran) == cudaSuccess;
    } else if (!enabled && ctx->l2_fetch_changed) {
        if (cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, ctx->saved_l2_fetch_limit) == cudaSuccess)
            ctx->l2_fetch_changed = 0;
    }
    (void)cudaGetLastError();
}
#endif

/* Apply the L2 fetch limit when the request enables prompt caching. */
extern "C" void coli_cuda_set_l2_fetch(int device, int enabled) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)device; (void)enabled;
#else
    DeviceContext *ctx = find_ctx(device);
    // The chain can switch devices independently of the backend's cached selection.
    if (select_ctx(ctx, true)) apply_l2_fetch_limit(ctx, enabled);
#endif
}

extern "C" void coli_cuda_set_qwen36_mask(int device, unsigned mask) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || ctx->kernel_mask == mask) return;
    ctx->kernel_mask = mask;
    ctx->qx_src[0] = ctx->qx_src[1] = nullptr;
    {
        std::lock_guard<std::mutex> lock(hcg_half_mutex(ctx));
        ctx->qx_half.source = nullptr;
        hcg_half_active(ctx).store(0, std::memory_order_release);
    }
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template<typename T>
static bool release_activation_storage(T *&ptr, size_t &capacity) {
    // These buffers come from cudaMalloc. Free waits for their queued users.
    if (ptr && !cuda_ok(cudaFree(ptr), "release Qwen3.6 activation scratch")) return false;
    ptr = nullptr;
    capacity = 0;
    return true;
}

static bool release_qwen36_activation_cache(DeviceContext *ctx, bool selected) {
    // Invalidate even if selecting the device failed. Keep ownership of allocations
    // that could not be freed so reactivation or backend shutdown can retry.
    ctx->qx_epoch = 0;
    bool released = true;
    for (int slot = 0; slot < 2; slot++) {
        ctx->qx_src[slot] = nullptr;
        ctx->qx_S[slot] = ctx->qx_I[slot] = 0;
        ctx->qx_last_w[slot] = nullptr;
        ctx->qx_slot_epoch[slot] = 0;
        ctx->qx_only_i8[slot] = 0;
        if (selected) {
            if (!release_activation_storage(ctx->qx_slot[slot], ctx->qx_slot_cap[slot])) released = false;
            if (!release_activation_storage(ctx->qscale_slot[slot], ctx->qscale_slot_cap[slot])) released = false;
        } else if (ctx->qx_slot[slot] || ctx->qscale_slot[slot]) {
            released = false;
        }
    }
    std::lock_guard<std::mutex> lock(hcg_half_mutex(ctx));
    ctx->qx_half.source = nullptr;
    hcg_half_active(ctx).store(0, std::memory_order_release);
    if (selected && release_activation_storage(ctx->qx_half.storage, ctx->qx_half.capacity))
        ctx->qx_half = {};
    return released && !ctx->qx_half.storage;
}
#endif

/* Both the device and the selected fatbinary image must support the native INT8 tiles.
 * A driver can JIT an older compute_75 PTX image on an sm_89 device. */
extern "C" int coli_cuda_enable_qwen36(int device, int enabled) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)device;
    return !enabled;
#else
    DeviceContext *ctx = find_ctx(device);
    if (!ctx) return !enabled;
    const bool selected = ctx->compute_major >= 6 && select_ctx(ctx, true);
    if (!enabled) {
        ctx->qwen36_active = 0;
        ctx->kernel_mask = 0;
        (void)release_qwen36_activation_cache(ctx, selected);
        if (selected && ctx->compute_major >= 8) apply_l2_fetch_limit(ctx, 0);
        return 1;
    }
    if (!selected) return 0;
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, (const void *)quant_matmul) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const int min_ptx = ctx->compute_major >= 8 ? 80 : 60;
    if (attr.ptxVersion < min_ptx) return 0;
    if (!ctx->qwen36_active && !release_qwen36_activation_cache(ctx, true)) return 0;
    ctx->qwen36_active = 1;
    ctx->qx_src[0] = ctx->qx_src[1] = nullptr;
    {
        std::lock_guard<std::mutex> lock(hcg_half_mutex(ctx));
        ctx->qx_half.source = nullptr;
        hcg_half_active(ctx).store(0, std::memory_order_release);
    }
    if (ctx->compute_major >= 8) apply_l2_fetch_limit(ctx, 1);
    return 1;
#endif
}

__global__ static void silu_mul(float *gate, const float *up, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        gate[i] = (v / (1.0f + expf(-v))) * up[i];
    }
}

__global__ static void situ_mul(float *gate, const float *up, size_t n, float b1, float b2) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i], u = up[i];
        gate[i] = b1 * tanhf(g / b1) * (1.f / (1.f + expf(-g))) * b2 * tanhf(u / b2);
    }
}

/* Four warps share one A tile and compute 16x64 outputs.  This matters for
 * prefill: the first prototype reloaded/converter A once per 16 output cols. */
__global__ static void w4a16_matmul(float *y,const float *x,const uint8_t *w,
                                    const float *scale,int M,int K,int N){
#if __CUDA_ARCH__ >= 700 && !defined(COLI_GPU_PORTABLE_ONLY)
    using namespace nvcuda;int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int m0=blockIdx.y*16,n0=blockIdx.x*64+warp*16;
    __shared__ __half ah[256],bh[4][256];
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
    size_t rb=(size_t)(K+1)/2;
    for(int k0=0;k0<K;k0+=16){
        for(int z=threadIdx.x;z<256;z+=blockDim.x){
            int m=z/16,k=z%16,gm=m0+m,gk=k0+k;
            ah[z]=(gm<M&&gk<K)?__float2half(x[(size_t)gm*K+gk]):__float2half(0.f);
        }
        for(int z=lane;z<256;z+=32){
            int n=z/16,gk=k0+(z%16),gn=n0+n;float v=0.f;
            if(gn<N&&gk<K){uint8_t q=w[(size_t)gn*rb+(gk>>1)];int a=(gk&1)?q>>4:q&15;
                v=(float)(a&8?a-16:a)*scale[gn];}
            bh[warp][z]=__float2half(v);           /* [Ntile,Ktile] == B col-major */
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf;
        wmma::load_matrix_sync(af,ah,16);wmma::load_matrix_sync(bf,bh[warp],16);
        wmma::mma_sync(acc,af,bf,acc);__syncthreads();
    }
    __shared__ float out[4][256];wmma::store_matrix_sync(out[warp],acc,16,wmma::mem_row_major);__syncwarp();
    for(int z=lane;z<256;z+=32){int m=z/16,n=z%16;
        if(m0+m<M&&n0+n<N)y[(size_t)(m0+m)*N+n0+n]=out[warp][z];}
#endif
}

/* Gate and up use the same input.  Eight warps compute both 16x64 projections
 * while sharing the FP32->FP16 conversion of A. */
__global__ static void w4a16_gate_up(float *gate,float *up,const float *x,
        const uint8_t *gw,const uint8_t *uw,const float *gs,const float *us,
        int M,int K,int N){
#if __CUDA_ARCH__ >= 700 && !defined(COLI_GPU_PORTABLE_ONLY)
    using namespace nvcuda;int warp=threadIdx.x>>5,lane=threadIdx.x&31,which=warp&1,tile=warp>>1;
    int m0=blockIdx.y*16,n0=blockIdx.x*64+tile*16;const uint8_t *w=which?uw:gw;
    const float *scale=which?us:gs;float *y=which?up:gate;size_t rb=(size_t)(K+1)/2;
    __shared__ __half ah[256],bh[8][256];
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
    for(int k0=0;k0<K;k0+=16){
        for(int z=threadIdx.x;z<256;z+=blockDim.x){int m=z/16,k=z%16,gm=m0+m,gk=k0+k;
            ah[z]=(gm<M&&gk<K)?__float2half(x[(size_t)gm*K+gk]):__float2half(0.f);}
        for(int z=lane;z<256;z+=32){int n=z/16,gk=k0+(z%16),gn=n0+n;float v=0.f;
            if(gn<N&&gk<K){uint8_t q=w[(size_t)gn*rb+(gk>>1)];int a=(gk&1)?q>>4:q&15;
                v=(float)(a&8?a-16:a)*scale[gn];}bh[warp][z]=__float2half(v);}
        __syncthreads();
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf;
        wmma::load_matrix_sync(af,ah,16);wmma::load_matrix_sync(bf,bh[warp],16);
        wmma::mma_sync(acc,af,bf,acc);__syncthreads();
    }
    __shared__ float out[8][256];wmma::store_matrix_sync(out[warp],acc,16,wmma::mem_row_major);__syncwarp();
    for(int z=lane;z<256;z+=32){int m=z/16,n=z%16;
        if(m0+m<M&&n0+n<N)y[(size_t)(m0+m)*N+n0+n]=out[warp][z];}
#endif
}

__global__ static void quantize_s4_rows(uint8_t *q,float *scale,const float *x,int S,int K){
    int s=blockIdx.x; if(s>=S)return; const float *xs=x+(size_t)s*K;
    float v=0; for(int i=threadIdx.x;i<K;i+=blockDim.x)v=fmaxf(v,fabsf(xs[i]));
    __shared__ float m[256]; m[threadIdx.x]=v; __syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)m[threadIdx.x]=fmaxf(m[threadIdx.x],m[threadIdx.x+n]);__syncthreads();}
    float sc=m[0]>0?m[0]/7.f:1.f; if(!threadIdx.x)scale[s]=sc;
    uint8_t *dst=q+(size_t)s*((K+1)/2);
    for(int b=threadIdx.x;b<(K+1)/2;b+=blockDim.x){
        int i=b*2,a=__float2int_rn(xs[i]/sc),c=i+1<K?__float2int_rn(xs[i+1]/sc):0;
        a=max(-8,min(7,a)); c=max(-8,min(7,c)); dst[b]=(uint8_t)((a&15)|((c&15)<<4));
    }
}

__global__ static void grouped_s4_wmma(float *y,const uint8_t *x,const float *xscale,
                                        const GroupDesc *desc,int K,int O,int which){
#if __CUDA_ARCH__ >= 750 && !defined(COLI_GPU_PORTABLE_ONLY)
    using namespace nvcuda;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,tile=blockIdx.x*8+warp,c=blockIdx.y;
    if(tile*8>=O)return; GroupDesc d=desc[c];
    const void *w=which==0?d.g:(which==1?d.u:d.d);
    const float *ws=which==0?d.gs:(which==1?d.us:d.ds);
    int fmt=which==0?d.gf:(which==1?d.uf:d.df);
    if(fmt!=2)return;
    wmma::fragment<wmma::accumulator,8,8,32,int> acc; wmma::fill_fragment(acc,0);
    const uint8_t *a=x+(size_t)d.offset*((K+1)/2);
    const uint8_t *b=(const uint8_t*)w+(size_t)(tile*8)*((K+1)/2);
    for(int k=0;k<K;k+=32){
        wmma::fragment<wmma::matrix_a,8,8,32,wmma::experimental::precision::s4,wmma::row_major> af;
        wmma::fragment<wmma::matrix_b,8,8,32,wmma::experimental::precision::s4,wmma::col_major> bf;
        wmma::load_matrix_sync(af,a+k/2,K);
        wmma::load_matrix_sync(bf,b+k/2,K);
        wmma::mma_sync(acc,af,bf,acc);
    }
    __shared__ int out[8][64]; wmma::store_matrix_sync(out[warp],acc,8,wmma::mem_row_major);
    __syncwarp();   /* i due fratelli sopra la portano; stessa lettura cross-lane di out[warp]
                     * subito sotto -> stesso requisito di visibilita' (racecheck: 3 hazard qui).
                     * EN: the two sibling kernels carry this; same cross-lane read follows. */
    for(int i=lane;i<64;i+=32){int s=i/8,o=tile*8+i%8;
        if(s<d.rows&&o<O)y[(size_t)(d.offset+s)*O+o]=(float)out[warp][i]*xscale[d.offset+s]*ws[o];}
#endif
}

__global__ static void grouped_hidden(float *y,const float *x,const GroupDesc *desc,
                                      int I,int D,int which){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z; GroupDesc d=desc[c];
    if(s>=d.rows) return;
    const void *w=which?d.u:d.g; const float *sc=which?d.us:d.gs; int fmt=which?d.uf:d.gf;
    size_t rb=row_bytes(fmt,D),row=(size_t)o*rb; const float *xs=x+(size_t)(d.offset+s)*D;
    float sum=0; for(int i=threadIdx.x;i<D;i+=blockDim.x) sum+=xs[i]*weight_at(w,fmt,row,i);
    __shared__ float p[256]; p[threadIdx.x]=sum; __syncthreads();
    for(int n=128;n;n>>=1){ if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n]; __syncthreads(); }
    if(!threadIdx.x) y[(size_t)(d.offset+s)*I+o]=p[0]*(fmt?sc[o]:1.f);
}

__global__ static void grouped_down(float *y,const float *x,const GroupDesc *desc,int D,int I){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z; GroupDesc d=desc[c];
    if(s>=d.rows) return;
    size_t rb=row_bytes(d.df,I),row=(size_t)o*rb; const float *xs=x+(size_t)(d.offset+s)*I;
    float sum=0; for(int i=threadIdx.x;i<I;i+=blockDim.x) sum+=xs[i]*weight_at(d.d,d.df,row,i);
    __shared__ float p[256]; p[threadIdx.x]=sum; __syncthreads();
    for(int n=128;n;n>>=1){ if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n]; __syncthreads(); }
    if(!threadIdx.x) y[(size_t)(d.offset+s)*D+o]=p[0]*(d.df?d.ds[o]:1.f);
}

/* Native fmt=6 expert groups.  One block owns one (expert,row,output) and
 * expands each 32-weight E8 sub-block once for both gate/up projections. */
__global__ static void grouped_hidden_e8_dual(float *gate,const float *x,
                                               const GroupDesc *desc,int I,int D){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    size_t rb=row_bytes(6,D);
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*rb;
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*rb;
    const float *xs=x+(size_t)(d.offset+s)*D;float ga=0,ua=0;
    int nsub=(D+COLI_E8_SUB-1)/COLI_E8_SUB;
    for(int sb=threadIdx.x;sb<nsub;sb+=blockDim.x){
        int ib=sb%(COLI_E8_QK/COLI_E8_SUB);
        const uint8_t *gb=gr+(size_t)(sb/(COLI_E8_QK/COLI_E8_SUB))*COLI_E8_BBYTES;
        const uint8_t *ub=ur+(size_t)(sb/(COLI_E8_QK/COLI_E8_SUB))*COLI_E8_BBYTES;
        float gw[COLI_E8_SUB],uw[COLI_E8_SUB];
        e8_expand_sub_dev(gb,ib,e8_fp16(gb+96),gw);
        e8_expand_sub_dev(ub,ib,e8_fp16(ub+96),uw);
        int off=sb*COLI_E8_SUB,n=D-off<COLI_E8_SUB?D-off:COLI_E8_SUB;
        for(int k=0;k<n;k++){float v=xs[off+k];ga+=v*gw[k];ua+=v*uw[k];}
    }
    __shared__ float gp[256],up[256];gp[threadIdx.x]=ga;up[threadIdx.x]=ua;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n){gp[threadIdx.x]+=gp[threadIdx.x+n];up[threadIdx.x]+=up[threadIdx.x+n];}__syncthreads();}
    if(!threadIdx.x){float g=gp[0];gate[(size_t)(d.offset+s)*I+o]=(g/(1.f+expf(-g)))*up[0];}
}

__global__ static void grouped_down_e8(float *y,const float *x,const GroupDesc *desc,int D,int I){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    size_t rb=row_bytes(6,I);const uint8_t *wr=(const uint8_t*)d.d+(size_t)o*rb;
    const float *xs=x+(size_t)(d.offset+s)*I;float sum=0;
    int nsub=(I+COLI_E8_SUB-1)/COLI_E8_SUB;
    for(int sb=threadIdx.x;sb<nsub;sb+=blockDim.x){
        int ib=sb%(COLI_E8_QK/COLI_E8_SUB);
        const uint8_t *blk=wr+(size_t)(sb/(COLI_E8_QK/COLI_E8_SUB))*COLI_E8_BBYTES;
        float w[COLI_E8_SUB];e8_expand_sub_dev(blk,ib,e8_fp16(blk+96),w);
        int off=sb*COLI_E8_SUB,n=I-off<COLI_E8_SUB?I-off:COLI_E8_SUB;
        for(int k=0;k<n;k++)sum+=xs[off+k]*w[k];
    }
    __shared__ float p[256];p[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n];__syncthreads();}
    if(!threadIdx.x)y[(size_t)(d.offset+s)*D+o]=p[0];
}

/* ---- Warp-per-row fmt=6 expert kernels -----------------------------------
 * The block-per-output kernels above give a whole 256-thread block to ONE
 * output element. With COLI_E8_SUB=32 only width/32 threads have a sub-block to
 * decode, and the single float they produce is folded by an 8-round
 * __syncthreads tree:
 *
 *   kernel                    width  sub-blocks  idle threads  bytes/block
 *   grouped_hidden_e8_dual    6144      192          25 %         4704
 *   grouped_down_e8           2048       64          75 %          784
 *
 * Measured on GB10 / GLM-5.2 decode: 8.3 GB of expert weights per token in
 * ~425 ms = ~21 GB/s out of the machine's 273 GB/s, with nvidia-smi reporting
 * 96 % "utilization" at 40 W -- the signature of a kernel that is always
 * resident and always synchronizing, not one that is short of bandwidth or of
 * blocks (grouped_down_e8 launches 49152 blocks per layer).
 *
 * Here one WARP owns one output row and folds with __shfl_down_sync: no barrier
 * and no shared memory in the reduction. COLI_E8_WARPS_PER_BLOCK warps share ONE
 * staged copy of the activation row, so the activation is read from global
 * memory once per block instead of once per output.
 *
 * The shared copy is PADDED to 33 floats per sub-block. Without the pad, lane L
 * reads sx[L*32+k]: for a fixed k every lane lands on bank (L*32+k)%32 == k%32,
 * i.e. a 32-WAY bank conflict that would have made the staging slower than the
 * global reads it replaces. With stride 33 the bank is (L+k)%32 -- all distinct.
 *
 * The tail sub-block is zero-filled instead of clamped, so the inner loop is a
 * fixed 32 iterations: a zero activation contributes nothing to the dot product.
 *
 * ACCUMULATION ORDER DIFFERS from the block-tree version (warp-strided, folded
 * pairwise across 5 shuffle rounds, instead of block-strided folded across 8
 * shared-memory rounds). Results are therefore NOT bit-identical. This matters:
 * an E8 dot product is 6144 fp32 terms, and reordering one can flip an argmax on
 * a marginal token. Both orders must be checked against a DOUBLE precision
 * reference, never against each other -- a test is never better than its oracle.
 *
 * COLI_E8_WARP=0 restores the block-per-output kernels for A/B without a rebuild. */
#define COLI_E8_WARPS_PER_BLOCK 8
#define COLI_E8_SPAD (COLI_E8_SUB+1)
static_assert(COLI_E8_SUB==32,"the >>5 / &31 sub-block indexing below assumes COLI_E8_SUB==32");

static int e8_warp_kernels(void){
    static int v=-1;
    if(v<0){ const char *e=std::getenv("COLI_E8_WARP"); v=e?std::atoi(e):1; }
    return v;
}

__device__ __forceinline__ float e8_warp_fold(float v){
    for(int off=16;off;off>>=1) v+=f8_shfl_down(v,off);   /* CUDA: __shfl_down_sync, HIP: __shfl_down */
    return v;
}
/* Stage one activation row into padded shared memory; zero-fill the tail. */
__device__ __forceinline__ void e8_stage_x(float *sx,const float *xs,int n,int nsub){
    for(int i=threadIdx.x;i<n;i+=blockDim.x)
        sx[(size_t)(i>>5)*COLI_E8_SPAD+(i&31)]=xs[i];
    for(int i=n+(int)threadIdx.x;i<nsub*COLI_E8_SUB;i+=blockDim.x)
        sx[(size_t)(i>>5)*COLI_E8_SPAD+(i&31)]=0.f;
}
/* Stage the E8 codebook into shared memory, PRE-SCALED by the 0.5 that
 * e8_expand_sub_dev applies to every magnitude.
 *
 * __constant__ memory is built for BROADCAST -- every thread at one address,
 * one cycle. Here each lane decodes a different sub-block, so the eight
 * c_e8_grid[idx] lookups per sub-block are 32 DIVERGENT addresses per warp, and
 * the constant cache serializes them. Shared memory is banked and takes
 * divergent addresses in one or two cycles, which is the standard remedy.
 *
 * Storing floats rather than the packed bytes also removes an int->float
 * conversion and a multiply PER WEIGHT, and makes the access a natural 4-byte
 * bank read instead of a byte extract. Cost: 4 KB of shared memory per block. */
#define COLI_E8_CB_FLOATS 1024
__device__ __forceinline__ void e8_stage_codebook(float *cb){
    for(int i=threadIdx.x;i<COLI_E8_CB_FLOATS;i+=blockDim.x)
        cb[i]=(float)((const uint8_t*)c_e8_grid)[i]*0.5f;
}
/* e8_expand_sub_dev with the codebook in shared memory and the parity computed
 * in one instruction instead of an 8-step serial XOR chain. The odd-parity bit
 * that closes each group of 8 is the XOR of the 7 explicit sign bits, i.e.
 * __popc(seven)&1 -- same value, no dependency chain. Numerically identical to
 * e8_expand_sub_dev term by term. */
__device__ __forceinline__ void e8_expand_sub_sm(const uint8_t *blk,int ib,float d,
                                                 float *out,const float *cb){
    uint32_t word=e8_ld_u32(blk+COLI_E8_QK/4+ib*4);
    float db=d*(0.5f+(float)((word>>28)&0xF))*0.5f;
    const uint8_t *idx=blk+ib*8;
    for(int l=0;l<4;l++){
        uint32_t seven=(word>>(7*l))&0x7F;
        uint32_t signs=seven|((uint32_t)(__popc(seven)&1)<<7);
        const float *g0=cb+(size_t)idx[l*2+0]*4,*g1=cb+(size_t)idx[l*2+1]*4;
        for(int j=0;j<8;j++){
            float mag=(j<4?g0[j]:g1[j-4]);
            out[l*8+j]=((signs>>j)&1)?-mag*db:mag*db;
        }
    }
}

/* One sub-block's contribution to a dot product, summed locally before it joins
 * the caller's accumulator: 32 terms then one add, instead of 32 adds onto a
 * running total.
 *
 * COLI_E8_ACCS independent accumulators per lane keep the rounding chain short.
 * Measured against the double reference at GLM-5.2's decode shape (I=6144,
 * O=2048, tests/test_backend_cuda.cu with T6_I/T6_O/T6_VERBOSE): one accumulator
 * per lane gave relative_rms 3.94e-07 against the block kernel's 2.72e-07 --
 * both far inside the 2e-4 limit, but a 45 % regression bought for nothing. A
 * warp holds 32 lanes over nsub sub-blocks, so one accumulator means a 192-term
 * chain at D=6144; four means at most 64. This is the same argument that made
 * the NEON path MORE accurate than the scalar one it replaced: independent
 * accumulators break the rounding chain of a long single-precision sum. */
#define COLI_E8_ACCS 4
static_assert(COLI_E8_QK/COLI_E8_SUB==8,"the sb>>3 / sb&7 block indexing assumes QK/SUB==8");
__device__ __forceinline__ void e8_dot_sub(const uint8_t *row,int sb,const float *sx,
                                           const float *cb,float *acc){
    const uint8_t *blk=row+(size_t)(sb>>3)*COLI_E8_BBYTES;
    float w[COLI_E8_SUB]; e8_expand_sub_sm(blk,sb&7,e8_fp16(blk+96),w,cb);
    const float *xv=sx+(size_t)sb*COLI_E8_SPAD;
    float s=0; for(int k=0;k<COLI_E8_SUB;k++) s+=xv[k]*w[k];
    *acc+=s;
}

__global__ static void grouped_hidden_e8_dual_warp(float *gate,const float *x,
                                                   const GroupDesc *desc,int I,int D){
    extern __shared__ float sx[];
    int lane=threadIdx.x&31,w=threadIdx.x>>5;
    int s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];
    int nsub=(D+COLI_E8_SUB-1)/COLI_E8_SUB;
    float *cb=sx+(size_t)nsub*COLI_E8_SPAD;
    if(s<d.rows) e8_stage_x(sx,x+(size_t)(d.offset+s)*D,D,nsub);
    e8_stage_codebook(cb);
    __syncthreads();                       /* one barrier per BLOCK, not per output */
    if(s>=d.rows) return;
    int o=blockIdx.x*COLI_E8_WARPS_PER_BLOCK+w; if(o>=I) return;
    size_t rb=row_bytes(6,D);
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*rb;
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*rb;
    float g0=0,g1=0,g2=0,g3=0,u0=0,u1=0,u2=0,u3=0;
    for(int sb=lane;sb<nsub;sb+=32*COLI_E8_ACCS){
                            e8_dot_sub(gr,sb,   sx,cb,&g0), e8_dot_sub(ur,sb,   sx,cb,&u0);
        if(sb+32<nsub)      e8_dot_sub(gr,sb+32,sx,cb,&g1), e8_dot_sub(ur,sb+32,sx,cb,&u1);
        if(sb+64<nsub)      e8_dot_sub(gr,sb+64,sx,cb,&g2), e8_dot_sub(ur,sb+64,sx,cb,&u2);
        if(sb+96<nsub)      e8_dot_sub(gr,sb+96,sx,cb,&g3), e8_dot_sub(ur,sb+96,sx,cb,&u3);
    }
    float ga=(g0+g1)+(g2+g3),ua=(u0+u1)+(u2+u3);
    ga=e8_warp_fold(ga); ua=e8_warp_fold(ua);
    if(!lane) gate[(size_t)(d.offset+s)*I+o]=(ga/(1.f+expf(-ga)))*ua;
}

__global__ static void grouped_down_e8_warp(float *y,const float *x,
                                            const GroupDesc *desc,int D,int I){
    extern __shared__ float sx[];
    int lane=threadIdx.x&31,w=threadIdx.x>>5;
    int s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];
    int nsub=(I+COLI_E8_SUB-1)/COLI_E8_SUB;
    float *cb=sx+(size_t)nsub*COLI_E8_SPAD;
    if(s<d.rows) e8_stage_x(sx,x+(size_t)(d.offset+s)*I,I,nsub);
    e8_stage_codebook(cb);
    __syncthreads();
    if(s>=d.rows) return;
    int o=blockIdx.x*COLI_E8_WARPS_PER_BLOCK+w; if(o>=D) return;
    size_t rb=row_bytes(6,I);
    const uint8_t *wr=(const uint8_t*)d.d+(size_t)o*rb;
    float a0=0,a1=0,a2=0,a3=0;
    for(int sb=lane;sb<nsub;sb+=32*COLI_E8_ACCS){
                       e8_dot_sub(wr,sb,   sx,cb,&a0);
        if(sb+32<nsub) e8_dot_sub(wr,sb+32,sx,cb,&a1);
        if(sb+64<nsub) e8_dot_sub(wr,sb+64,sx,cb,&a2);
        if(sb+96<nsub) e8_dot_sub(wr,sb+96,sx,cb,&a3);
    }
    float sum=(a0+a1)+(a2+a3);
    sum=e8_warp_fold(sum);
    if(!lane) y[(size_t)(d.offset+s)*D+o]=sum;
}
/* Shared-memory bytes one warp-kernel block needs: the padded activation row
 * plus the pre-scaled codebook. D=6144 -> (192*33 + 1024)*4 = 29440 B; I=2048 ->
 * 12544 B. Both inside the 48 KB a block gets without an opt-in call. */
static size_t e8_warp_smem(int width){
    int nsub=(width+COLI_E8_SUB-1)/COLI_E8_SUB;
    return ((size_t)nsub*COLI_E8_SPAD+COLI_E8_CB_FLOATS)*sizeof(float);
}
/* The fmt=6 group, on either kernel family. Both call sites (the synchronous
 * coli_cuda_expert_group and the issue/take split) go through here so the two
 * cannot drift -- the rotate between the two matmuls is part of the sequence,
 * not of either kernel. */
static int e8_group_launch(DeviceContext *ctx,GroupDesc *dev,int I,int D,
                           int max_rows,int count,int total){
    /* the warp kernels stage a whole row in shared memory: past the 48 KB a block gets without
     * an opt-in (a width over 10 912) they would not launch, so such a group keeps the block ones */
    if(e8_warp_kernels() && e8_warp_smem(D) <= 48u*1024u && e8_warp_smem(I) <= 48u*1024u){
        unsigned hb=(unsigned)((I+COLI_E8_WARPS_PER_BLOCK-1)/COLI_E8_WARPS_PER_BLOCK);
        unsigned ob=(unsigned)((D+COLI_E8_WARPS_PER_BLOCK-1)/COLI_E8_WARPS_PER_BLOCK);
        dim3 hg(hb,(unsigned)max_rows,(unsigned)count),og(ob,(unsigned)max_rows,(unsigned)count);
        grouped_hidden_e8_dual_warp<<<hg,256,e8_warp_smem(D),ctx->stream>>>(ctx->gate,ctx->x,dev,I,D);
        if(!e8_rot_rows_dev(ctx->gate,total,I,ctx->stream))return 0;
        grouped_down_e8_warp<<<og,256,e8_warp_smem(I),ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
        return 1;
    }
    dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count),
         og((unsigned)D,(unsigned)max_rows,(unsigned)count);
    grouped_hidden_e8_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->x,dev,I,D);
    if(!e8_rot_rows_dev(ctx->gate,total,I,ctx->stream))return 0;
    grouped_down_e8<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    return 1;
}

__device__ static void unpack_s4(uint8_t v,float *lo,float *hi){
    int a=v&15,b=v>>4; *lo=(float)(a&8?a-16:a); *hi=(float)(b&8?b-16:b);
}

/* Exact low-row W4A32 path. It consumes each packed weight byte once instead
 * of routing both nibbles through weight_at(), preserving FP32 activations. */
__global__ static void grouped_hidden_w4(float *y,const float *x,const GroupDesc *desc,
                                         int I,int D,int which){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *w=(const uint8_t*)(which?d.u:d.g);const float *sc=which?d.us:d.gs;
    const uint8_t *row=w+(size_t)o*((D+1)/2);const float *xs=x+(size_t)(d.offset+s)*D;
    float sum=0;for(int b=threadIdx.x;b<(D+1)/2;b+=blockDim.x){float a,z;unpack_s4(row[b],&a,&z);
        int i=b*2;sum+=xs[i]*a;if(i+1<D)sum+=xs[i+1]*z;}
    __shared__ float p[256];p[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n];__syncthreads();}
    if(!threadIdx.x)y[(size_t)(d.offset+s)*I+o]=p[0]*sc[o];
}

__global__ static void grouped_hidden_w4_dual(float *gate,float *up,const float *x,
                                               const GroupDesc *desc,int I,int D){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*((D+1)/2);
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*((D+1)/2);
    const float *xs=x+(size_t)(d.offset+s)*D;float ga=0,ua=0;
    for(int b=threadIdx.x;b<(D+1)/2;b+=blockDim.x){float g0,g1,u0,u1;unpack_s4(gr[b],&g0,&g1);unpack_s4(ur[b],&u0,&u1);
        int i=b*2;ga+=xs[i]*g0;ua+=xs[i]*u0;if(i+1<D){ga+=xs[i+1]*g1;ua+=xs[i+1]*u1;}}
    __shared__ float gp[256],upv[256];gp[threadIdx.x]=ga;upv[threadIdx.x]=ua;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n){gp[threadIdx.x]+=gp[threadIdx.x+n];upv[threadIdx.x]+=upv[threadIdx.x+n];}__syncthreads();}
    /* Fused epilogue: silu(gate)*up lands here instead of a third kernel —
     * the exact silu_mul expression on the exact same inputs, so bit-identical,
     * and the up[] round-trip through global memory disappears. up stays a
     * param so the launch sites keep their signature. */
    if(!threadIdx.x){size_t z=(size_t)(d.offset+s)*I+o;
        float g=gp[0]*d.gs[o],u=upv[0]*d.us[o];
        gate[z]=(g/(1.0f+expf(-g)))*u;(void)up;}
}

__global__ static void grouped_down_w4(float *y,const float *x,const GroupDesc *desc,int D,int I){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *row=(const uint8_t*)d.d+(size_t)o*((I+1)/2);
    const float *xs=x+(size_t)(d.offset+s)*I;float sum=0;
    for(int b=threadIdx.x;b<(I+1)/2;b+=blockDim.x){float a,z;unpack_s4(row[b],&a,&z);
        int i=b*2;sum+=xs[i]*a;if(i+1<I)sum+=xs[i+1]*z;}
    __shared__ float p[256];p[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n];__syncthreads();}
    if(!threadIdx.x)y[(size_t)(d.offset+s)*D+o]=p[0]*d.ds[o];
}

/* fmt=4 grouped-int4 variants (#334): identical structure to the w4 kernels,
 * but the scale varies along the input dimension — sc[o*ng + i/gs], applied
 * per element inside the accumulation (gs is even, so a packed byte never
 * straddles a group). gs<=0 degrades to per-row (ng=1), so mixed fmt2/fmt4
 * groups run correctly through this one kernel family. */
__global__ static void grouped_hidden_g4_dual(float *gate,float *up,const float *x,
                                              const GroupDesc *desc,int I,int D){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*((D+1)/2);
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*((D+1)/2);
    int ggs=d.ggs>0?d.ggs:D, ugs=d.ugs>0?d.ugs:D;
    const float *gsc=d.gs+(size_t)o*(size_t)((D+ggs-1)/ggs);
    const float *usc=d.us+(size_t)o*(size_t)((D+ugs-1)/ugs);
    const float *xs=x+(size_t)(d.offset+s)*D;float ga=0,ua=0;
    for(int b=threadIdx.x;b<(D+1)/2;b+=blockDim.x){float g0,g1,u0,u1;unpack_s4(gr[b],&g0,&g1);unpack_s4(ur[b],&u0,&u1);
        int i=b*2;float gv=gsc[i/ggs],uv=usc[i/ugs];
        ga+=xs[i]*g0*gv;ua+=xs[i]*u0*uv;
        if(i+1<D){ga+=xs[i+1]*g1*gv;ua+=xs[i+1]*u1*uv;}}
    __shared__ float gp[256],upv[256];gp[threadIdx.x]=ga;upv[threadIdx.x]=ua;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n){gp[threadIdx.x]+=gp[threadIdx.x+n];upv[threadIdx.x]+=upv[threadIdx.x+n];}__syncthreads();}
    /* same epilogue fusion as the w4 dual above (per-group scales already
     * applied inside the accumulation, so silu runs on the raw sums) */
    if(!threadIdx.x){size_t z=(size_t)(d.offset+s)*I+o;
        float g=gp[0],u=upv[0];
        gate[z]=(g/(1.0f+expf(-g)))*u;(void)up;}
}
__global__ static void grouped_down_g4(float *y,const float *x,const GroupDesc *desc,int D,int I){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *row=(const uint8_t*)d.d+(size_t)o*((I+1)/2);
    int dgs=d.dgs>0?d.dgs:I;
    const float *dsc=d.ds+(size_t)o*(size_t)((I+dgs-1)/dgs);
    const float *xs=x+(size_t)(d.offset+s)*I;float sum=0;
    for(int b=threadIdx.x;b<(I+1)/2;b+=blockDim.x){float a,z;unpack_s4(row[b],&a,&z);
        int i=b*2;float sv=dsc[i/dgs];
        sum+=xs[i]*a*sv;if(i+1<I)sum+=xs[i+1]*z*sv;}
    __shared__ float p[256];p[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n];__syncthreads();}
    if(!threadIdx.x)y[(size_t)(d.offset+s)*D+o]=p[0];
}

/* fmt=8 fp8-e4m3 variants: same structure as the g4 kernels, but one byte per
 * weight (decoded through c_e4m3) and the scale is per 128x128 BLOCK of the
 * member's [O,I] matrix — sc[(o/128)*ceil(I/128) + i/128]. The block edge is a
 * property of the format, so the geometry derives from the dims alone; these
 * kernels require every member to be fmt=8 (no ride-along: a per-row member's
 * scales are [O], which this indexing would read out of bounds). */
__global__ static void grouped_hidden_f8_dual(float *gate,float *up,const float *x,
                                              const GroupDesc *desc,int I,int D){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*D;
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*D;
    int nblk=(D+127)>>7;
    const float *gsc=d.gs+(size_t)(o>>7)*nblk;
    const float *usc=d.us+(size_t)(o>>7)*nblk;
    const float *xs=x+(size_t)(d.offset+s)*D;float ga=0,ua=0;
    for(int i=threadIdx.x;i<D;i+=blockDim.x){float xv=xs[i];int b=i>>7;
        ga+=xv*c_e4m3[gr[i]]*gsc[b];ua+=xv*c_e4m3[ur[i]]*usc[b];}
    __shared__ float gp[256],upv[256];gp[threadIdx.x]=ga;upv[threadIdx.x]=ua;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n){gp[threadIdx.x]+=gp[threadIdx.x+n];upv[threadIdx.x]+=upv[threadIdx.x+n];}__syncthreads();}
    /* same fused epilogue as the w4/g4 duals: scales applied in the
     * accumulation, silu(gate)*up lands in gate[], up[] is never written */
    if(!threadIdx.x){size_t z=(size_t)(d.offset+s)*I+o;
        float g=gp[0],u=upv[0];
        gate[z]=(g/(1.0f+expf(-g)))*u;(void)up;}
}
__global__ static void grouped_down_f8(float *y,const float *x,const GroupDesc *desc,int D,int I){
    int o=blockIdx.x,s=blockIdx.y,c=blockIdx.z;GroupDesc d=desc[c];if(s>=d.rows)return;
    const uint8_t *row=(const uint8_t*)d.d+(size_t)o*I;
    int nblk=(I+127)>>7;
    const float *dsc=d.ds+(size_t)(o>>7)*nblk;
    const float *xs=x+(size_t)(d.offset+s)*I;float sum=0;
    for(int i=threadIdx.x;i<I;i+=blockDim.x)sum+=xs[i]*c_e4m3[row[i]]*dsc[i>>7];
    __shared__ float p[256];p[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)p[threadIdx.x]+=p[threadIdx.x+n];__syncthreads();}
    if(!threadIdx.x)y[(size_t)(d.offset+s)*D+o]=p[0];
}

/* fmt=8 warp rework (COLI_CUDA_F8_WARP, default on): one WARP owns one
 * (expert,output-row) pair and walks the row block-major through f8w_block —
 * weights stream once per tile of up to 4 activation rows instead of once per
 * (o,s) 256-thread block, and the accumulation is the CPU reference's (f32
 * block partial, scale once per block, double across blocks) instead of the
 * old flat per-element-scale f32 sum. Same descriptor surface as the old
 * kernels; grid (ceil(O/8), count): 8 warps per 256-thread block, rows looped
 * in-kernel. The old kernels stay compiled and selectable (=0) as the field
 * escape hatch. */
template<int HW>
__global__ static void grouped_hidden_f8w_dual(float *gate,float *up,const float *x,
                                               const GroupDesc *desc,int I,int D){
    __shared__ float slut[256];
    for(int i=threadIdx.x;i<256;i+=blockDim.x)slut[i]=c_e4m3[i];
    __syncthreads();
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int o=blockIdx.x*(blockDim.x>>5)+warp,c=blockIdx.y;GroupDesc d=desc[c];
    if(o>=I)return;
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*D;
    const uint8_t *ur=(const uint8_t*)d.u+(size_t)o*D;
    int nblk=(D+127)>>7;
    const float *gsc=d.gs+(size_t)(o>>7)*nblk;
    const float *usc=d.us+(size_t)(o>>7)*nblk;
    int vec=!(D&3)&&!(((size_t)gr|(size_t)ur)&3)&&!((size_t)x&15);
    for(int s0=0;s0<d.rows;s0+=4){
        int ns=d.rows-s0<4?d.rows-s0:4;
        const float *xs=x+(size_t)(d.offset+s0)*D;
        double ga[4]={0,0,0,0},ua[4]={0,0,0,0};
        for(int bi=0;bi<nblk;bi++){
            int base=bi<<7,len=D-base<128?D-base:128;
            float gp[4],up_[4];
            f8w_block<HW,1>(slut,gr,ur,xs,D,ns,base,len,vec,gp,up_);
            if(!lane){float sg=gsc[bi],su=usc[bi];
                for(int s=0;s<ns;s++){ga[s]+=(double)gp[s]*sg;ua[s]+=(double)up_[s]*su;}}
        }
        /* same fused epilogue as the old dual: silu(gate)*up lands in gate[],
         * up[] is never written */
        if(!lane)for(int s=0;s<ns;s++){
            float g=(float)ga[s],u=(float)ua[s];
            gate[(size_t)(d.offset+s0+s)*I+o]=(g/(1.f+expf(-g)))*u;
        }
    }
    (void)up;
}
template<int HW>
__global__ static void grouped_down_f8w(float *y,const float *x,const GroupDesc *desc,int D,int I){
    __shared__ float slut[256];
    for(int i=threadIdx.x;i<256;i+=blockDim.x)slut[i]=c_e4m3[i];
    __syncthreads();
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int o=blockIdx.x*(blockDim.x>>5)+warp,c=blockIdx.y;GroupDesc d=desc[c];
    if(o>=D)return;
    const uint8_t *row=(const uint8_t*)d.d+(size_t)o*I;
    int nblk=(I+127)>>7;
    const float *dsc=d.ds+(size_t)(o>>7)*nblk;
    int vec=!(I&3)&&!((size_t)row&3)&&!((size_t)x&15);
    for(int s0=0;s0<d.rows;s0+=4){
        int ns=d.rows-s0<4?d.rows-s0:4;
        const float *xs=x+(size_t)(d.offset+s0)*I;
        double a[4]={0,0,0,0};
        for(int bi=0;bi<nblk;bi++){
            int base=bi<<7,len=I-base<128?I-base:128;
            float p[4];
            f8w_block<HW,0>(slut,row,nullptr,xs,I,ns,base,len,vec,p,nullptr);
            if(!lane){float sd=dsc[bi];
                for(int s=0;s<ns;s++)a[s]+=(double)p[s]*sd;}
        }
        if(!lane)for(int s=0;s<ns;s++)
            y[(size_t)(d.offset+s0+s)*D+o]=(float)a[s];
    }
}

/* fmt=8 groups on the tensor cores (COLI_CUDA_F8_TC=1, off by default). A prompt chunk's expert
 * has tens of rows (2048 rows, the top 10 of 512 experts: 40 on average), and the warp kernels
 * above read the expert's weights once for every 4 of them. Here a block takes a tile of
 * F8TC_R rows by F8TC_O outputs of one expert: each chunk of F8TC_K inputs of the tile's weights
 * decoded once into shared memory as half (the e4m3 byte times its 128x128 block's scale, one
 * scale for the whole chunk: the tile's 128 outputs are a block's, the chunk inside one), the
 * rows as half, the products summed in float on 16x16x16 WMMA tiles, four warps of 32 outputs
 * each. DUAL: the gate's and the up's tiles together, silu(g)*u written to gate as the warp
 * kernels write it (up untouched); else down. Not the warp kernels' bits: rows and weights pass
 * through half, as the chain's hcm_moe's do. The caller checks the shapes (inputs a multiple of
 * F8TC_K, the weights on 4-byte boundaries). */
#define F8TC_R 32
#define F8TC_O 128
#define F8TC_K 64
#define F8TC_LD (F8TC_K + 8)    /* a row of the shared tiles in halves: 144 bytes, off the banks' stride */
#define F8TC_OLD (F8TC_O + 4)   /* the epilogue's rows in floats */
template<int DUAL>
__global__ static void __launch_bounds__(128) grouped_f8_tc(float *out, const float *x, const GroupDesc *desc, int K, int O) {
#if __CUDA_ARCH__ >= 700 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    using namespace nvcuda;
    const int c = blockIdx.y, o0 = blockIdx.x * F8TC_O, r0 = blockIdx.z * F8TC_R;
    const GroupDesc d = desc[c];
    if (r0 >= d.rows || o0 >= O) return;   /* the whole block: before any barrier */
    const int warp = threadIdx.x >> 5, t = threadIdx.x;
    constexpr int WB = (DUAL ? 2 : 1) * F8TC_O * F8TC_LD * 2, EB = (DUAL ? 2 : 1) * F8TC_R * F8TC_OLD * 4;
    __shared__ float slut[256];
    __shared__ __align__(32) __half xs[F8TC_R * F8TC_LD];
    __shared__ __align__(32) unsigned char wbuf[WB > EB ? WB : EB];
    __half *wa = (__half *)wbuf, *wb = wa + F8TC_O * F8TC_LD;
    for (int i = t; i < 256; i += 128) slut[i] = c_e4m3[i];
    const uint8_t *A = (const uint8_t *)(DUAL ? d.g : d.d), *B = (const uint8_t *)d.u;
    const float *As = DUAL ? d.gs : d.ds, *Bs = d.us;
    const int nbk = (K + 127) >> 7, ob = o0 >> 7, nr = d.rows - r0 < F8TC_R ? d.rows - r0 : F8TC_R;
    const float *xr = x + (size_t)(d.offset + r0) * K;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> ca[2][2], cb[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { wmma::fill_fragment(ca[i][j], 0.f); wmma::fill_fragment(cb[i][j], 0.f); }
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += F8TC_K) {
        for (int q = t; q < F8TC_R * F8TC_K / 4; q += 128) {   /* the rows, four floats at a time, past nr zeros */
            const int r = q / (F8TC_K / 4), k = (q % (F8TC_K / 4)) * 4;
            const float4 v = r < nr ? *(const float4 *)(xr + (size_t)r * K + k0 + k) : make_float4(0.f, 0.f, 0.f, 0.f);
            __half2 *dst = (__half2 *)(xs + r * F8TC_LD + k);
            dst[0] = __floats2half2_rn(v.x, v.y); dst[1] = __floats2half2_rn(v.z, v.w);
        }
        const float sa = As[(size_t)ob * nbk + (k0 >> 7)], sb = DUAL ? Bs[(size_t)ob * nbk + (k0 >> 7)] : 0.f;
        for (int q = t; q < F8TC_O * F8TC_K / 4; q += 128) {   /* the weights, four bytes at a time, times the block's scale */
            const int o = q / (F8TC_K / 4), k = (q % (F8TC_K / 4)) * 4, go = o0 + o;
            uint32_t a4 = 0, b4 = 0;
            if (go < O) { a4 = *(const uint32_t *)(A + (size_t)go * K + k0 + k); if (DUAL) b4 = *(const uint32_t *)(B + (size_t)go * K + k0 + k); }
            const float ma = go < O ? sa : 0.f, mb = go < O ? sb : 0.f;
            __half2 *da = (__half2 *)(wa + o * F8TC_LD + k);
            da[0] = __floats2half2_rn(slut[a4 & 255] * ma, slut[(a4 >> 8) & 255] * ma);
            da[1] = __floats2half2_rn(slut[(a4 >> 16) & 255] * ma, slut[a4 >> 24] * ma);
            if (DUAL) {
                __half2 *db = (__half2 *)(wb + o * F8TC_LD + k);
                db[0] = __floats2half2_rn(slut[b4 & 255] * mb, slut[(b4 >> 8) & 255] * mb);
                db[1] = __floats2half2_rn(slut[(b4 >> 16) & 255] * mb, slut[b4 >> 24] * mb);
            }
        }
        __syncthreads();
        for (int kk = 0; kk < F8TC_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], xs + (i * 16) * F8TC_LD + kk, F8TC_LD);
            for (int j = 0; j < 2; j++) {
                const int oc = warp * 32 + j * 16;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, wa + oc * F8TC_LD + kk, F8TC_LD);
                for (int i = 0; i < 2; i++) wmma::mma_sync(ca[i][j], fa[i], fb, ca[i][j]);
                if (DUAL) {
                    wmma::load_matrix_sync(fb, wb + oc * F8TC_LD + kk, F8TC_LD);
                    for (int i = 0; i < 2; i++) wmma::mma_sync(cb[i][j], fa[i], fb, cb[i][j]);
                }
            }
        }
        __syncthreads();
    }
    float *ea = (float *)wbuf, *eb = ea + F8TC_R * F8TC_OLD;   /* the weights' tiles are free: the sums through them */
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(ea + (i * 16) * F8TC_OLD + warp * 32 + j * 16, ca[i][j], F8TC_OLD, wmma::mem_row_major);
        if (DUAL) wmma::store_matrix_sync(eb + (i * 16) * F8TC_OLD + warp * 32 + j * 16, cb[i][j], F8TC_OLD, wmma::mem_row_major);
    }
    __syncthreads();
    for (int q = t; q < nr * F8TC_O; q += 128) {
        const int r = q / F8TC_O, oc = q % F8TC_O, go = o0 + oc;
        if (go >= O) continue;
        float v = ea[r * F8TC_OLD + oc];
        if (DUAL) { const float u = eb[r * F8TC_OLD + oc]; v = (v / (1.f + expf(-v))) * u; }
        out[(size_t)(d.offset + r0 + r) * O + go] = v;
    }
#else
    (void)out; (void)x; (void)desc; (void)K; (void)O;
#endif
}
/* COLI_CUDA_F8_TC=1: an fmt=8 group with an expert of COLI_CUDA_F8_TC_MIN_ROWS rows or more (16)
 * through grouped_f8_tc, where the card has the tensor cores (7.0) and the shapes fit */
static int f8_tc_take(const DeviceContext *ctx, const GroupDesc *host, int count, int I, int D, int max_rows) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)ctx; (void)host; (void)count; (void)I; (void)D; (void)max_rows; return 0;
#else
    /* read at each group, as COLI_CUDA_TC_INT4 is: a group's launch costs far more than two getenv */
    const char *e = std::getenv("COLI_CUDA_F8_TC");
    const int on = e && *e == '1';
    e = std::getenv("COLI_CUDA_F8_TC_MIN_ROWS");
    const int min_rows = e && *e ? (std::atoi(e) > 0 ? std::atoi(e) : 1) : 16;
    if (!on || !ctx || ctx->compute_major < 7 || max_rows < min_rows || D % F8TC_K || I % F8TC_K || !host) return 0;
    for (int c = 0; c < count; c++)
        if (((size_t)host[c].g | (size_t)host[c].u | (size_t)host[c].d) & 3) return 0;
    return 1;
#endif
}

/* fmt=7 (MXFP4) expert groups: one WARP owns one (expert, output row) and its
 * lanes take the row's 32-input groups in turn (16 bytes of e2m1 nibbles and one
 * ue8m0 byte each), each decoded once for a tile of up to 4 activation rows. As
 * in quant.h's matmul_mxfp4, a group's products are summed unscaled in column
 * order and scaled once by mx4_scale_dev (s=0 gives +0, s=255 +inf, as on the
 * CPU); the lanes' sums then fold across the warp, so the result matches the CPU
 * to rounding, not to the bit. K%32==0 rows on 16-byte boundaries take vector
 * loads, any other K (a short last group) a byte at a time. The 16 decoded
 * values sit in shared memory, filled from mx4_decode itself. Grid
 * (ceil(O/8), count) of 256 threads, like the fmt=8 warp kernels. */
__device__ __forceinline__ void mx4_lut_fill(float *lut){
    if(threadIdx.x<16)lut[threadIdx.x]=mx4_decode((int)threadIdx.x);
    __syncthreads();
}
__device__ __forceinline__ void mx4_group(const float *lut,const uint8_t *row,int g,int glen,int vec,float *w){
    if(vec){
        uint4 q=*(const uint4*)(row+(size_t)g*16);
        uint32_t v[4]={q.x,q.y,q.z,q.w};
#pragma unroll
        for(int j=0;j<4;j++)
#pragma unroll
            for(int k=0;k<8;k++)w[j*8+k]=lut[(v[j]>>(4*k))&15];   /* low nibble: the even column */
        return;
    }
#pragma unroll
    for(int k=0;k<32;k++){int i=(g<<5)+k;w[k]=k<glen?lut[(row[i>>1]>>((i&1)*4))&15]:0.f;}
}
/* Up to 4 rows of xs (K wide) against row a (and b, DUAL); pa/pb hold the warp's sums on every lane. */
template<int DUAL>
__device__ __forceinline__ void mx4_rows(const float *lut,const uint8_t *a,const uint8_t *as,
                                         const uint8_t *b,const uint8_t *bs,const float *xs,
                                         int K,int ns,float *pa,float *pb){
    int lane=threadIdx.x&31,ng=(K+31)>>5;
    int vec=!(K&31)&&!((size_t)a&15)&&(!DUAL||!((size_t)b&15))&&!((size_t)xs&15);
    float sa_[4]={0,0,0,0},sb_[4]={0,0,0,0};
    for(int g=lane;g<ng;g+=32){
        int glen=K-(g<<5)<32?K-(g<<5):32;
        float wa[32],wb[32];
        mx4_group(lut,a,g,glen,vec,wa);
        if(DUAL)mx4_group(lut,b,g,glen,vec,wb);
        float ka=mx4_scale_dev(as[g]),kb=DUAL?mx4_scale_dev(bs[g]):0.f;
#pragma unroll
        for(int s=0;s<4;s++){
            if(s>=ns)break;
            const float *xr=xs+(size_t)s*K+((size_t)g<<5);
            float ga=0.f,gb=0.f;
            if(vec){
                const float4 *xp=(const float4*)xr;
#pragma unroll
                for(int q=0;q<8;q++){
                    float4 xv=xp[q];
                    ga+=xv.x*wa[4*q];ga+=xv.y*wa[4*q+1];ga+=xv.z*wa[4*q+2];ga+=xv.w*wa[4*q+3];
                    if(DUAL){gb+=xv.x*wb[4*q];gb+=xv.y*wb[4*q+1];gb+=xv.z*wb[4*q+2];gb+=xv.w*wb[4*q+3];}
                }
            }else{
#pragma unroll
                for(int k=0;k<32;k++)if(k<glen){ga+=xr[k]*wa[k];if(DUAL)gb+=xr[k]*wb[k];}
            }
            sa_[s]+=ga*ka;if(DUAL)sb_[s]+=gb*kb;
        }
    }
#pragma unroll
    for(int s=0;s<4;s++){
        for(int off=16;off;off>>=1){sa_[s]+=f8_shfl_down(sa_[s],off);if(DUAL)sb_[s]+=f8_shfl_down(sb_[s],off);}
        pa[s]=sa_[s];if(DUAL)pb[s]=sb_[s];
    }
}
__global__ static void grouped_hidden_mx4_dual(float *gate,const float *x,const GroupDesc *desc,int I,int D){
    __shared__ float lut[16];mx4_lut_fill(lut);
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int o=blockIdx.x*(blockDim.x>>5)+warp,c=blockIdx.y;GroupDesc d=desc[c];
    if(o>=I)return;
    size_t rb=(size_t)(D+1)/2,sb=(size_t)(D+31)/32;
    const uint8_t *gr=(const uint8_t*)d.g+(size_t)o*rb,*ur=(const uint8_t*)d.u+(size_t)o*rb;
    const uint8_t *gs=(const uint8_t*)d.gs+(size_t)o*sb,*us=(const uint8_t*)d.us+(size_t)o*sb;   /* ue8m0 bytes */
    for(int s0=0;s0<d.rows;s0+=4){
        int ns=d.rows-s0<4?d.rows-s0:4;
        float g[4],u[4];
        mx4_rows<1>(lut,gr,gs,ur,us,x+(size_t)(d.offset+s0)*D,D,ns,g,u);
        /* the duals' fused epilogue: silu(gate)*up lands in gate[] */
        if(!lane)for(int s=0;s<ns;s++)gate[(size_t)(d.offset+s0+s)*I+o]=(g[s]/(1.f+expf(-g[s])))*u[s];
    }
}
__global__ static void grouped_down_mx4(float *y,const float *x,const GroupDesc *desc,int D,int I){
    __shared__ float lut[16];mx4_lut_fill(lut);
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int o=blockIdx.x*(blockDim.x>>5)+warp,c=blockIdx.y;GroupDesc d=desc[c];
    if(o>=D)return;
    const uint8_t *row=(const uint8_t*)d.d+(size_t)o*((I+1)/2),*sc=(const uint8_t*)d.ds+(size_t)o*((I+31)/32);
    for(int s0=0;s0<d.rows;s0+=4){
        int ns=d.rows-s0<4?d.rows-s0:4;
        float p[4];
        mx4_rows<0>(lut,row,sc,nullptr,nullptr,x+(size_t)(d.offset+s0)*I,I,ns,p,nullptr);
        if(!lane)for(int s=0;s<ns;s++)y[(size_t)(d.offset+s0+s)*D+o]=p[s];
    }
}

__global__ static void attention_absorb_kernel(float *ctx,const float *q,const float *latent,
                                                const float *rope,const void *weights,const float *wscale,
                                                int fmt,int H,int Q,int R,int V,int K,int T,float scale,
                                                int gs,int ng){
    int h=blockIdx.x,tid=threadIdx.x,rbase=h*(Q+V);extern __shared__ float sm[];
    float *qa=sm,*cl=qa+K,*scores=cl+K;
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int d=0;d<Q;d++)
        a+=q[(size_t)h*(Q+R)+d]*weight_at(weights,fmt,(size_t)(rbase+d)*row_bytes(fmt,K),k)*absorb_scale(wscale,fmt,gs,ng,rbase+d,k);qa[k]=a;}
    __syncthreads();
    for(int t=tid;t<T;t+=blockDim.x){float a=0;const float *lt=latent+(size_t)t*K,*rt=rope+(size_t)t*R;
        for(int k=0;k<K;k++)a+=qa[k]*lt[k];for(int d=0;d<R;d++)a+=q[(size_t)h*(Q+R)+Q+d]*rt[d];scores[t]=a*scale;}
    __syncthreads();
    if(!tid){float mx=scores[0];for(int t=1;t<T;t++)mx=fmaxf(mx,scores[t]);float z=0;
        for(int t=0;t<T;t++){scores[t]=expf(scores[t]-mx);z+=scores[t];}for(int t=0;t<T;t++)scores[t]/=z;}
    __syncthreads();
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int t=0;t<T;t++)a+=scores[t]*latent[(size_t)t*K+k];cl[k]=a;}
    __syncthreads();
    for(int v=tid;v<V;v+=blockDim.x){int row=rbase+Q+v;float a=0;size_t rb=row_bytes(fmt,K);
        for(int k=0;k<K;k++)a+=cl[k]*weight_at(weights,fmt,(size_t)row*rb,k)*absorb_scale(wscale,fmt,gs,ng,row,k);ctx[(size_t)h*V+v]=a;}
}

__global__ static void attention_absorb_batch_kernel(float *ctx,const float *q,
        const float *latent,const float *rope,const void *weights,const float *wscale,
        int fmt,int S,int H,int Q,int R,int V,int K,int T,float scale,
        int gs,int ng){
    int s=blockIdx.y,h=blockIdx.x,tid=threadIdx.x,nt=T-S+s+1,rbase=h*(Q+V);
    if(s>=S||nt<1)return;
    extern __shared__ float sm[];float *qa=sm,*cl=qa+K,*scores=cl+K,*red=scores+T;
    const float *qs=q+((size_t)s*H+h)*(Q+R);
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int d=0;d<Q;d++)
        a+=qs[d]*weight_at(weights,fmt,(size_t)(rbase+d)*row_bytes(fmt,K),k)*
          absorb_scale(wscale,fmt,gs,ng,rbase+d,k);qa[k]=a;}
    __syncthreads();
    for(int t=tid;t<nt;t+=blockDim.x){float a=0;const float *lt=latent+(size_t)t*K;
        const float *rt=rope+(size_t)t*R;for(int k=0;k<K;k++)a+=qa[k]*lt[k];
        for(int d=0;d<R;d++)a+=qs[Q+d]*rt[d];scores[t]=a*scale;}
    __syncthreads();
    float local=-3.402823466e+38F;for(int t=tid;t<nt;t+=blockDim.x)local=fmaxf(local,scores[t]);
    red[tid]=local;__syncthreads();
    for(int n=blockDim.x>>1;n;n>>=1){if(tid<n)red[tid]=fmaxf(red[tid],red[tid+n]);__syncthreads();}
    float mx=red[0];local=0;for(int t=tid;t<nt;t+=blockDim.x){float e=expf(scores[t]-mx);scores[t]=e;local+=e;}
    __syncthreads(); /* every warp must read red[0] above before red[] is reused below */
    red[tid]=local;__syncthreads();
    for(int n=blockDim.x>>1;n;n>>=1){if(tid<n)red[tid]+=red[tid+n];__syncthreads();}
    float inv=1.f/red[0];for(int t=tid;t<nt;t+=blockDim.x)scores[t]*=inv;
    __syncthreads();
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int t=0;t<nt;t++)
        a+=scores[t]*latent[(size_t)t*K+k];cl[k]=a;}
    __syncthreads();
    for(int v=tid;v<V;v+=blockDim.x){int row=rbase+Q+v;float a=0;size_t rb=row_bytes(fmt,K);
        for(int k=0;k<K;k++)a+=cl[k]*weight_at(weights,fmt,(size_t)row*rb,k)*absorb_scale(wscale,fmt,gs,ng,row,k);
        ctx[((size_t)s*H+h)*V+v]=a;}
}

/* Independent device-resident KV sequence per row. lengths selects the valid
 * prefix; latent/rope point at paged caches updated by the host wrapper. */
__global__ static void attention_absorb_ragged_kernel(float *ctx,const float *q,
        const float *const *latent,const float *const *rope,const int *lengths,
        const void *weights,const float *wscale,int fmt,int S,int H,int Q,int R,
        int V,int K,int T,int page_stride,float scale,int gs,int ng){
    int s=blockIdx.y,h=blockIdx.x,tid=threadIdx.x,nt=lengths[s],rbase=h*(Q+V);
    if(s>=S||nt<1||nt>T)return;
    extern __shared__ float sm[];float *qa=sm,*cl=qa+K,*scores=cl+K,*red=scores+T;
    const float *qs=q+((size_t)s*H+h)*(Q+R);
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int d=0;d<Q;d++)
        a+=qs[d]*weight_at(weights,fmt,(size_t)(rbase+d)*row_bytes(fmt,K),k)*
          absorb_scale(wscale,fmt,gs,ng,rbase+d,k);qa[k]=a;}
    __syncthreads();
    for(int t=tid;t<nt;t+=blockDim.x){float a=0;int pg=t/COLI_KV_PAGE_TOKENS,pt=t%COLI_KV_PAGE_TOKENS;
        const float *lt=latent[(size_t)s*page_stride+pg]+(size_t)pt*K;
        const float *rt=rope[(size_t)s*page_stride+pg]+(size_t)pt*R;for(int k=0;k<K;k++)a+=qa[k]*lt[k];
        for(int d=0;d<R;d++)a+=qs[Q+d]*rt[d];scores[t]=a*scale;}
    __syncthreads();
    float local=-3.402823466e+38F;for(int t=tid;t<nt;t+=blockDim.x)local=fmaxf(local,scores[t]);
    red[tid]=local;__syncthreads();
    for(int n=blockDim.x>>1;n;n>>=1){if(tid<n)red[tid]=fmaxf(red[tid],red[tid+n]);__syncthreads();}
    float mx=red[0];local=0;for(int t=tid;t<nt;t+=blockDim.x){float e=expf(scores[t]-mx);scores[t]=e;local+=e;}
    __syncthreads(); /* every warp must read red[0] above before red[] is reused below */
    red[tid]=local;__syncthreads();
    for(int n=blockDim.x>>1;n;n>>=1){if(tid<n)red[tid]+=red[tid+n];__syncthreads();}
    float inv=1.f/red[0];for(int t=tid;t<nt;t+=blockDim.x)scores[t]*=inv;
    __syncthreads();
    for(int k=tid;k<K;k+=blockDim.x){float a=0;for(int t=0;t<nt;t++){
        const float *lt=latent[(size_t)s*page_stride+t/COLI_KV_PAGE_TOKENS]+
                        (size_t)(t%COLI_KV_PAGE_TOKENS)*K;
        a+=scores[t]*lt[k];}cl[k]=a;}
    __syncthreads();
    for(int v=tid;v<V;v+=blockDim.x){int row=rbase+Q+v;float a=0;size_t rb=row_bytes(fmt,K);
        for(int k=0;k<K;k++)a+=cl[k]*weight_at(weights,fmt,(size_t)row*rb,k)*
            absorb_scale(wscale,fmt,gs,ng,row,k);
        ctx[((size_t)s*H+h)*V+v]=a;}
}

__global__ static void ragged_kv_append(float *const *latent,float *const *rope,
        const float *packed,const int *old_len,const int *add,const int *offset,
        int K,int R,int page_stride){
    int s=blockIdx.x,n=add[s],base=offset[s];
    for(int t=0;t<n;t++){
        int pos=old_len[s]+t,pg=pos/COLI_KV_PAGE_TOKENS,pt=pos%COLI_KV_PAGE_TOKENS;
        float *lp=latent[(size_t)s*page_stride+pg]+(size_t)pt*K;
        float *rp=rope[(size_t)s*page_stride+pg]+(size_t)pt*R;
        for(int k=threadIdx.x;k<K;k+=blockDim.x)lp[k]=packed[base+(size_t)t*K+k];
        for(int r=threadIdx.x;r<R;r+=blockDim.x)rp[r]=packed[base+(size_t)n*K+(size_t)t*R+r];
    }
}

static int reserve(float **ptr, size_t *cap, size_t bytes) {
    if (*cap >= bytes) return 1;
    if (*ptr) cudaFree(*ptr);
    *ptr = nullptr;
    *cap = 0;
    if (!cuda_ok(cudaMalloc(ptr, bytes), "scratch allocation")) return 0;
    coli_ledger::add(*ptr, bytes, "buffer", coli_ledger::numbered("scratch"), {(long long)bytes}, "uint8");
    *cap = bytes;
    return 1;
}

static int reserve_bytes(void **ptr,size_t *cap,size_t bytes){
    if(*cap>=bytes) return 1; if(*ptr) cudaFree(*ptr); *ptr=nullptr; *cap=0;
    if(!cuda_ok(cudaMalloc(ptr,bytes),"descriptor allocation")) return 0; *cap=bytes;
    coli_ledger::add(*ptr,bytes,"buffer",coli_ledger::numbered("descriptors"),{(long long)bytes},"uint8"); return 1;
}

static int reserve_pinned(float **ptr,size_t *cap,size_t bytes){
    if(*cap>=bytes)return 1;if(*ptr)cudaFreeHost(*ptr);*ptr=nullptr;*cap=0;
    if(!cuda_ok(cudaMallocHost(ptr,bytes),"pinned staging allocation"))return 0;*cap=bytes;return 1;
}

#ifdef COLI_ANS
static void *ans_arena_alloc(DeviceContext *ctx,size_t bytes){
    bytes=(bytes+255)&~size_t(255);
    if(!ctx->ans_chunks)ctx->ans_chunks=new std::vector<AnsArenaChunk>;
    if(ctx->ans_chunks->empty()||ctx->ans_chunks->back().cap-ctx->ans_chunks->back().used<bytes){
        size_t cap=256ull<<20;if(cap<bytes)cap=bytes;
        uint8_t *p=nullptr;if(!cuda_ok(cudaMalloc(&p,cap),"ANS arena chunk"))return nullptr;
        ctx->ans_chunks->push_back({p,0,cap});
    }
    AnsArenaChunk &c=ctx->ans_chunks->back();void *p=c.p+c.used;c.used+=bytes;return p;
}
static int ans_host_reserve(DeviceContext *ctx,size_t bytes){
    if(ctx->ans_copy_pending){
        if(!cuda_ok(cudaStreamSynchronize(ctx->stream),"ANS sidecar upload synchronize"))return 0;
        ctx->ans_copy_pending=0;
    }
    if(ctx->ans_host_cap>=bytes)return 1;
    if(ctx->ans_host)cudaFreeHost(ctx->ans_host);
    ctx->ans_host=nullptr;ctx->ans_host_cap=0;
    if(!cuda_ok(cudaMallocHost(&ctx->ans_host,bytes),"ANS pinned staging allocation"))return 0;
    ctx->ans_host_cap=bytes;return 1;
}
static int prepare_group_weights(DeviceContext *ctx,
        ColiCudaTensor *const *gates,ColiCudaTensor *const *ups,
        ColiCudaTensor *const *downs,int count,GroupDesc *host){
    int n=0; size_t total=0;
    for(int c=0;c<count;c++){
        ColiCudaTensor *q[3]={gates[c],ups[c],downs[c]};
        for(int k=0;k<3;k++) if(q[k]->compressed){n++;total+=q[k]->weight_bytes;}
    }
    if(!n) return 1;
    if(!g_ans_profile_printed&&std::getenv("COLI_ANS_PROFILE")){
        g_ans_profile_printed=1;
        std::fprintf(stderr,
            "[ANS] load profile: %llu records | header %.2fs | read %.2fs | "
            "staging/alloc %.2fs | enqueue %.2fs\n",
            (unsigned long long)g_ans_load_records,g_ans_header_s,g_ans_read_s,
            g_ans_stage_s,g_ans_enqueue_s);
    }
    if(!ctx->ans_scratch||!reserve_bytes(&ctx->ans_raw,&ctx->ans_raw_cap,total)) return 0;
    std::vector<const void*> in; in.reserve(n);
    std::vector<void*> out; out.reserve(n);
    std::vector<uint32_t> cap; cap.reserve(n);
    size_t off=0;
    for(int c=0;c<count;c++){
        ColiCudaTensor *q[3]={gates[c],ups[c],downs[c]};
        const void **dst[3]={&host[c].g,&host[c].u,&host[c].d};
        for(int k=0;k<3;k++) if(q[k]->compressed){
            void *raw=(uint8_t*)ctx->ans_raw+off;
            in.push_back(q[k]->weights);out.push_back(raw);cap.push_back((uint32_t)q[k]->weight_bytes);
            *dst[k]=raw;off+=q[k]->weight_bytes;
        }
    }
    dietgpu::ANSCodecConfig config(11,false);
    dietgpu::ansDecodeBatchPointer(*ctx->ans_scratch,config,(uint32_t)n,in.data(),out.data(),
                                   cap.data(),nullptr,nullptr,ctx->stream);
    return cuda_ok(cudaGetLastError(),"ANS expert decode launch");
}
#else
static int prepare_group_weights(DeviceContext *,ColiCudaTensor *const *,
        ColiCudaTensor *const *,ColiCudaTensor *const *,int,GroupDesc *){return 1;}
#endif

/* Publish quant.h's E8 codebook to every configured device. __constant__ memory
 * is per-device, so this walks the contexts; the engine calls it once after init
 * rather than the backend carrying a second copy of the table that could drift
 * from the CPU decoder's (#452). Safe to call before any fmt=6 upload only. */
extern "C" int coli_cuda_e8_set_grid(const void *grid) {
    if (!grid || g_nctx < 1) return 0;
    for (int i = 0; i < g_nctx; i++) {
        if (!select_ctx(&g_ctx[i])) return 0;
        if (!cuda_ok(cudaMemcpyToSymbol(c_e8_grid, grid, sizeof(c_e8_grid)), "E8 codebook upload"))
            return 0;
    }
    return 1;
}

/* Publish quant.h's E4M3_LUT the same way — one source of truth for the fmt=8
 * decode on CPU and GPU. Until this succeeds, fmt=8 uploads are refused. */
extern "C" int coli_cuda_fp8_set_lut(const float *lut) {
    if (!lut || g_nctx < 1) return 0;
    for (int i = 0; i < g_nctx; i++) {
        if (!select_ctx(&g_ctx[i])) return 0;
        if (!cuda_ok(cudaMemcpyToSymbol(c_e4m3, lut, sizeof(c_e4m3)), "e4m3 LUT upload"))
            return 0;
    }
    g_fp8_lut_ready = 1;
    return 1;
}

extern "C" int coli_cuda_init(const int *devices, int count) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    /* #509: the ROCm runtime (comgr, MIOpen, roctracer) reads $TEMP as a temp-dir
     * path. A stray numeric TEMP (the engine's legacy sampling alias) makes comgr's
     * lazy init fail inside the first stream create -- SIGSEGV in the error-unwind
     * on gfx1100, clean hipErrorOutOfMemory on gfx1030. The engine has already
     * parsed g_temp by the time we get here, so a TEMP that is not a real directory
     * is safe to drop before the first ROCm call; a genuine temp-dir is preserved. */
    {
        const char *t = std::getenv("TEMP");
        struct stat st;
        /* Same test on both hosts; only the CRT spelling differs. The MSVC CRT
         * (Windows hipcc's host pass) has no S_ISDIR and no unsetenv — it spells
         * the directory bit _S_IFDIR/_S_IFMT and clears a variable by assigning
         * an empty value. This is an OS/CRT difference, NOT a vendor one, so it
         * stays a _WIN32 branch and adds no CUDA-vs-HIP conditional. */
#ifdef _WIN32
        if (t && *t && (stat(t, &st) != 0 ||
                        (st.st_mode & _S_IFMT) != _S_IFDIR)) _putenv_s("TEMP", "");
#else
        if (t && *t && (stat(t, &st) != 0 || !S_ISDIR(st.st_mode))) unsetenv("TEMP");
#endif
    }
#endif
    int available = 0;
    if (!devices || count < 1 || count > COLI_CUDA_MAX_DEVICES) return 0;
    if (!cuda_ok(cudaGetDeviceCount(&available), "device discovery")) return 0;
    /* Validate the whole list before creating resources or replacing state. */
    for (int i = 0; i < count; i++) {
        if (devices[i] < 0 || devices[i] >= available) {
            std::fprintf(stderr, "[CUDA] invalid device %d (available: 0..%d)\n", devices[i], available - 1);
            return 0;
        }
        for (int j = 0; j < i; j++) if (devices[j] == devices[i]) {
            std::fprintf(stderr, "[CUDA] duplicate device %d\n", devices[i]);
            return 0;
        }
    }
    if (g_nctx) {
        /* Same decision as before, routed through the shared predicate in
         * backend_cuda.h so a host-side test can pin it without nvcc; the
         * return value is unchanged (1 for the same set, 0 otherwise). */
        int live[COLI_CUDA_MAX_DEVICES];
        for (int i = 0; i < g_nctx; i++) live[i] = g_ctx[i].device;
        int d = coli_cuda_init_disposition(g_nctx, count, devices, live);
        if (d == COLI_CUDA_INIT_REFUSE)
            std::fprintf(stderr, "[CUDA] device list change requires shutdown first\n");
        return d == COLI_CUDA_INIT_ACCEPT;
    }
    for (int i = 0; i < count; i++) {
        int device = devices[i];
        DeviceContext *ctx = &g_ctx[g_nctx];
        *ctx = {};
        ctx->device = device;
        if (!select_ctx(ctx)) { coli_cuda_shutdown(); return 0; }
        cudaDeviceProp prop{};
        if (!cuda_ok(cudaGetDeviceProperties(&prop, device), "device properties")) { coli_cuda_shutdown(); return 0; }
        ctx->compute_major=prop.major;ctx->compute_minor=prop.minor;
        ctx->device_profile = q36_cuda_device_profile(prop.major, prop.minor, prop.name, prop.totalGlobalMem);
        ctx->sms=prop.multiProcessorCount>0?prop.multiProcessorCount:1;
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
        ctx->smem_optin=48*1024;
#else
        ctx->smem_optin=prop.sharedMemPerBlockOptin>48*1024?(size_t)prop.sharedMemPerBlockOptin:48*1024;
#endif
        if(!cuda_ok(cudaStreamCreateWithFlags(&ctx->stream,cudaStreamNonBlocking),"stream creation")){
            coli_cuda_shutdown();return 0;
        }
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && !defined(COLI_GPU_PORTABLE_ONLY)
        {   /* the scratch the kernels take with cudaMallocAsync stays in the device's pool up to 64 MiB:
             * with the default threshold of 0 every synchronization handed it back and the next
             * allocation went to the driver again (300 us between two MTP drafts on an RTX PRO 4000) */
            cudaMemPool_t pool;
            if(cudaDeviceGetDefaultMemPool(&pool,device)==cudaSuccess){
                uint64_t keep=64ull<<20;
                (void)cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&keep);
            }
            (void)cudaGetLastError();
        }
#endif
#ifdef COLI_ANS
        if(std::getenv("CUDA_RAW_EXPERTS")){
            ctx->ans_scratch = new dietgpu::StackDeviceMemory(device, 1ull << 30);
            ctx->ans_chunks = new std::vector<AnsArenaChunk>;
        }
#endif
        g_nctx++;
        /* the PCI address too: nvidia-smi's numbering is the bus order, the runtime's the
         * CUDA_DEVICE_ORDER the process started with (coli sets PCI_BUS_ID, #2887) */
        std::fprintf(stderr, "[CUDA] device %d: %s, %.1f GB VRAM, sm_%d%d, PCI %04x:%02x:%02x\n",
                     device, prop.name, prop.totalGlobalMem / 1e9, prop.major, prop.minor,
                     (unsigned)prop.pciDomainID, (unsigned)prop.pciBusID, (unsigned)prop.pciDeviceID);
    }
    return 1;
}

extern "C" int coli_cuda_available_device_count(void) {
    int available = 0;
    if (cudaGetDeviceCount(&available) != cudaSuccess) return 0;
    return available;
}

extern "C" void coli_cuda_shutdown(void) {
    for (int i = 0; i < g_nctx; i++) {
        DeviceContext *ctx = &g_ctx[i];
        if (!select_ctx(ctx, true)) continue;
        if (ctx->bdtab) cudaFree(ctx->bdtab);
        if (ctx->mxfp4_weights) cudaFree(ctx->mxfp4_weights);
        if (ctx->mxfp4_scales) cudaFree(ctx->mxfp4_scales);
        if (ctx->mxfp4_expert_weights) cudaFree(ctx->mxfp4_expert_weights);
        if (ctx->mxfp4_expert_scales) cudaFree(ctx->mxfp4_expert_scales);
        if (ctx->x) cudaFree(ctx->x);
        if (ctx->y) cudaFree(ctx->y);
        if (ctx->dx) cudaFree(ctx->dx);
        if (ctx->dy) cudaFree(ctx->dy);
        if (ctx->gate) cudaFree(ctx->gate);
        if (ctx->up) cudaFree(ctx->up);
        if (ctx->qx) cudaFree(ctx->qx);
        if (ctx->qscale) cudaFree(ctx->qscale);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        (void)release_qwen36_activation_cache(ctx, true);
        if (ctx->qwen36_active || ctx->l2_fetch_changed) apply_l2_fetch_limit(ctx, 0);
#endif
        if(ctx->aq)cudaFree(ctx->aq);if(ctx->al)cudaFree(ctx->al);if(ctx->ar)cudaFree(ctx->ar);if(ctx->ac)cudaFree(ctx->ac);
        for(int b=0;b<27;b++) if(ctx->pipe_buf[b]) cudaFree(ctx->pipe_buf[b]);
        for(int b=0;b<8;b++) if(ctx->skp[b].p) cudaFree(ctx->skp[b].p);
        if (ctx->host_x) cudaFreeHost(ctx->host_x);
        if (ctx->host_y) cudaFreeHost(ctx->host_y);
        if (ctx->host_kv) cudaFreeHost(ctx->host_kv);
        if (ctx->stream) cudaStreamDestroy(ctx->stream);
        if (ctx->group_desc) cudaFree(ctx->group_desc);
        if (ctx->moe_tab) cudaFree(ctx->moe_tab);
        for (int b = 0; b < 4; b++) {
            if (ctx->hcm_scr[b].p) cudaFree(ctx->hcm_scr[b].p);
            ctx->hcm_scr[b].st = nullptr; ctx->hcm_scr[b].p = nullptr; ctx->hcm_scr[b].cap = 0;
        }
        if (ctx->moe_host) cudaFreeHost(ctx->moe_host);
#ifdef COLI_ANS
        if(ctx->ans_copy_pending)cudaStreamSynchronize(ctx->stream);
        if(ctx->ans_host)cudaFreeHost(ctx->ans_host);
        if (ctx->ans_raw) cudaFree(ctx->ans_raw);
        if(ctx->ans_chunks){for(auto &c:*ctx->ans_chunks)cudaFree(c.p);delete ctx->ans_chunks;}
        delete ctx->ans_scratch;
        ctx->ans_scratch=nullptr;ctx->ans_chunks=nullptr;ctx->ans_raw=nullptr;ctx->ans_raw_cap=0;
        ctx->ans_host=nullptr;ctx->ans_host_cap=0;ctx->ans_copy_pending=0;
#endif
        ctx->mxfp4_weights = ctx->mxfp4_scales = nullptr;
        ctx->mxfp4_weights_cap = ctx->mxfp4_scales_cap = 0;
        ctx->mxfp4_expert_weights = ctx->mxfp4_expert_scales = nullptr;
        ctx->mxfp4_expert_weights_cap = ctx->mxfp4_expert_scales_cap = 0;
        ctx->x = ctx->y = ctx->gate = ctx->up = nullptr;
        ctx->dx = ctx->dy = nullptr; ctx->dx_cap = ctx->dy_cap = 0;
        ctx->qx=nullptr; ctx->qscale=nullptr;
        ctx->aq=ctx->al=ctx->ar=ctx->ac=nullptr;
        ctx->host_x=ctx->host_y=ctx->host_kv=nullptr;ctx->stream=nullptr;
        ctx->x_cap = ctx->y_cap = ctx->gate_cap = ctx->up_cap = 0;
        ctx->qx_cap=ctx->qscale_cap=0;
        ctx->aq_cap=ctx->al_cap=ctx->ar_cap=ctx->ac_cap=0;
        ctx->host_x_cap=ctx->host_y_cap=ctx->host_kv_cap=0;
        ctx->group_desc=nullptr; ctx->group_desc_cap=0;
        ctx->moe_tab=nullptr; ctx->moe_tab_cap=0; ctx->moe_host=nullptr; ctx->moe_host_cap=0;
    }
    g_nctx = 0;
    /* g_fp8_lut_ready is PROCESS-WIDE while the e4m3 table (c_e4m3, a
     * __constant__ device symbol whose lifetime is the CUDA primary context,
     * not this file's host-side DeviceContext structs) is PER-DEVICE. A later
     * coli_cuda_init may select a device the previous span never published to;
     * without this reset the upload gate (g_fp8_lut_ready, checked in
     * coli_cuda_tensor_upload) would still be satisfied from the PREVIOUS
     * boot and admit fmt=8 tensors whose kernels there decode against an
     * unwritten (zero) table: silent all-zero weights, the exact
     * fabricated-numbers failure mode the format gates exist to refuse.
     * Reset so every boot must publish its own LUT (coli_cuda_fp8_set_lut)
     * before any fmt=8 upload. Shutdown is the ONLY site that needs to clear
     * the flag: coli_cuda_init refuses a re-init that names a different
     * device set (it returns early while g_nctx is non-zero, leaving the
     * existing contexts and their published table untouched), so the device
     * set can only WIDEN by passing through here first. */
    g_fp8_lut_ready = 0;
#ifdef COLI_ANS
    if(g_ans_sidecar){std::fclose(g_ans_sidecar);g_ans_sidecar=nullptr;}
#if defined(__linux__)
    if(g_ans_direct_fd>=0){close(g_ans_direct_fd);g_ans_direct_fd=-1;g_ans_direct_off=0;}
#endif
#endif
}

extern "C" int coli_cuda_device_count(void) { return g_nctx; }

extern "C" int coli_cuda_device_at(int index) {
    return index >= 0 && index < g_nctx ? g_ctx[index].device : -1;
}

extern "C" int coli_cuda_mem_info(int device, size_t *free_bytes, size_t *total_bytes) {
    DeviceContext *ctx = find_ctx(device);
    if (!free_bytes || !total_bytes || !select_ctx(ctx)) return 0;
    if (!cuda_ok(cudaMemGetInfo(free_bytes, total_bytes), "memory info")) return 0;
    int igpu = 0;   /* shared memory: what the host can give back counts (cuda_uma.h) */
    if (cudaDeviceGetAttribute(&igpu, cudaDevAttrIntegrated, ctx->device) != cudaSuccess) { (void)cudaGetLastError(); igpu = 0; }
    if (igpu) *free_bytes = coli_uma_free(*free_bytes);
    return 1;
}

/* #653: 1 when the device shares physical memory with the host (Grace-Blackwell /
 * GB10, Jetson, integrated GPUs). On these the expert tier and the RAM cache draw
 * from the same pool, so the RAM budget must account for the tier; on a discrete GPU
 * VRAM is a separate pool and this returns 0. */
extern "C" int coli_cuda_device_integrated(int device) {
    cudaDeviceProp prop{};
    if (!cuda_ok(cudaGetDeviceProperties(&prop, device), "device properties")) return 0;
    return prop.integrated ? 1 : 0;
}
/* 1 when the device reads any host address, malloc'd memory and file mappings too, through the host's page tables
 * (cudaDevAttrPageableMemoryAccess with ...UsesHostPageTables: GB10 and Grace parts; not Jetson): its kernels may take
 * a host pointer as it is. A GB10 read 4 GB of malloc'd memory at 163 GB/s this way (its own at 242). */
extern "C" int coli_cuda_device_ats(int device) {
    int pageable = 0, tables = 0;
    if (cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return pageable && tables;
}

extern "C" void coli_cuda_stats(int device, size_t *tensor_count, size_t *tensor_bytes) {
    size_t count = 0, bytes = 0;
    for (int i = 0; i < g_nctx; i++) if (device < 0 || g_ctx[i].device == device) {
        count += g_ctx[i].tensor_count;
        bytes += g_ctx[i].tensor_bytes;
    }
    if (tensor_count) *tensor_count = count;
    if (tensor_bytes) *tensor_bytes = bytes;
}

extern "C" void coli_cuda_group_stats(uint64_t *calls, uint64_t *experts, uint64_t *rows,
                                        double *h2d_ms, double *kernel_ms, double *d2h_ms) {
    if(calls) *calls=g_group_calls; if(experts) *experts=g_group_experts; if(rows) *rows=g_group_rows;
    if(h2d_ms) *h2d_ms=g_group_h2d_ms; if(kernel_ms) *kernel_ms=g_group_kernel_ms;
    if(d2h_ms) *d2h_ms=g_group_d2h_ms;
}

extern "C" void coli_cuda_group_stats_device(
    int device, uint64_t *calls, uint64_t *experts, uint64_t *rows,
    double *h2d_ms, double *kernel_ms, double *d2h_ms) {
    std::lock_guard<std::mutex> lock(g_group_stats_mu);
    int index=-1;
    for(int i=0;i<g_nctx;i++) if(g_ctx[i].device==device){ index=i; break; }
    if(calls) *calls=index<0?0:g_device_group_calls[index];
    if(experts) *experts=index<0?0:g_device_group_experts[index];
    if(rows) *rows=index<0?0:g_device_group_rows[index];
    if(h2d_ms) *h2d_ms=index<0?0:g_device_group_h2d_ms[index];
    if(kernel_ms) *kernel_ms=index<0?0:g_device_group_kernel_ms[index];
    if(d2h_ms) *d2h_ms=index<0?0:g_device_group_d2h_ms[index];
}

/* ---- a GGUF's block formats (cuda_bd.cuh): fmt 100 + ggml type, the rows as the file
 * stores them, each padded to whole words; no scale array (the scales are in the blocks).
 * The decoders' table (blockdec_host.h) goes to a device with its first such tensor. */
static std::mutex g_bdtab_mx;
static const bd_u32 *bd_table(DeviceContext *ctx) {
    std::lock_guard<std::mutex> lk(g_bdtab_mx);
    if (ctx->bdtab) return ctx->bdtab;
    std::vector<uint32_t> t(BDT_CU_WORDS);
    bd_cu_tab_fill(t.data());
    bd_u32 *d = NULL;
    if (!cuda_ok(cudaMalloc(&d, (size_t)BDT_CU_WORDS * 4), "block table allocation")) return NULL;
    if (!cuda_ok(cudaMemcpy(d, t.data(), (size_t)BDT_CU_WORDS * 4, cudaMemcpyHostToDevice), "block table upload")) { cudaFree(d); return NULL; }
    ctx->bdtab = d;
    return d;
}
/* the file's bytes of a row of I inputs, 0 when the format or the width is not one cuda_bd.cuh takes */
static size_t bd_file_row_bytes(int fmt, int I) {
    if (!bd_fmt_ok(fmt) || I < 32 || I % 32 || I % BD_BLK[fmt - 100]) return 0;
    return (size_t)I / BD_BLK[fmt - 100] * BD_BYTES[fmt - 100];
}
/* A resident tensor's copies done on the device before the caller may use it: a cudaMemcpy
 * from pageable host memory returns once the bytes are staged, its DMA (and a conversion
 * kernel after it) still on the legacy stream, which the chain's non-blocking stream does
 * not wait for. A kernel there read a just-uploaded f32 matrix's later rows unwritten. */
static int upload_settled(const char *what) { return cuda_ok(cudaStreamSynchronize(0), what); }
static const char *ledger_dtype(int fmt) {
    switch (fmt) {
    case 0: return "float32";
    case 1: return "int8";
    case 2: case 4: return "int4";
    case 6: return "e8";
    case 7: return "mxfp4";
    case 8: return "float8_e4m3fn";
    default: return fmt >= 100 ? "gguf_block" : "uint8";
    }
}
/* a tensor's weights and scales in the Ledger map, under the engine's label or tensor.<n> */
static void ledger_tensor(const ColiCudaTensor *t) {
    if (!coli_ledger::on()) return;
    const std::string kind = coli_ledger::kind("weight"), name = coli_ledger::name("tensor");
    coli_ledger::add(t->weights, t->weight_bytes, kind, name + ".weight", {t->O, t->I}, ledger_dtype(t->fmt));
    if (t->scales) coli_ledger::add(t->scales, tensor_scale_bytes(t), kind, name + ".scale", {}, "float32");
}
/* cuda_bdrp.cuh's copies asked for and not made yet (bdrp_of, coli_cuda_bd_between_frames) */
struct BdrpWant { ColiCudaTensor *t; const ColiCudaTensor *with; };
static std::vector<BdrpWant> g_bdrp_want;
static std::mutex g_bdrp_mx;
static std::atomic<int> g_bdrp_wants{0};
static void bdrp_drop(ColiCudaTensor *t) {   /* t's rows change or go: so does its copy, or the asking for it */
    if (!t->rp_tried) return;
    std::lock_guard<std::mutex> lk(g_bdrp_mx);
    for (size_t i = 0; i < g_bdrp_want.size();) {
        if (g_bdrp_want[i].t == t || g_bdrp_want[i].with == t) g_bdrp_want.erase(g_bdrp_want.begin() + (long)i); else i++;
    }
    g_bdrp_wants = (int)g_bdrp_want.size();
    if (t->rp) { cudaFree(t->rp); t->rp = nullptr; }
}
/* n rows of rb bytes from the host into rows row0.. of row_words words; zero_pad: the whole
 * tensor's padding zeroed first (a new tensor's; a refill keeps what the upload wrote there) */
static int bd_rows_copy_at(ColiCudaTensor *t, const void *weights, int row0, int n, int zero_pad) {
    size_t rb = bd_file_row_bytes(t->fmt, t->I), pitch = (size_t)t->row_words * 4;
    char *dst = static_cast<char *>(t->weights) + (size_t)row0 * pitch;
    if (t->pfg_w) { cudaFree(t->pfg_w); t->pfg_w = nullptr; }   /* new rows: pfg_gemm's f16 copy made again at its next product */
    t->pfg_w_tried = 0;
    bdrp_drop(t);   /* and bdrp_of's, which is not made again */
    if (pitch == rb) return cuda_ok(cudaMemcpy(dst, weights, rb * (size_t)n, cudaMemcpyHostToDevice), "block tensor upload") &&
                            upload_settled("block tensor upload");
    return (!zero_pad || cuda_ok(cudaMemset(t->weights, 0, t->weight_bytes), "block tensor padding")) &&
           cuda_ok(cudaMemcpy2D(dst, pitch, weights, rb, rb, (size_t)n, cudaMemcpyHostToDevice), "block tensor upload") &&
           upload_settled("block tensor upload");
}
static int bd_rows_copy(ColiCudaTensor *t, const void *weights, int zero_pad) { return bd_rows_copy_at(t, weights, 0, t->O, zero_pad); }
/* a block-format tensor of O rows, its first n from weights (n < O: coli_cuda_tensor_upload_rows brings the rest) */
static int bd_tensor_upload(ColiCudaTensor **tensor, const void *weights, int fmt, int I, int O, int device, int n) {
    DeviceContext *ctx = find_ctx(device);
    size_t rb = bd_file_row_bytes(fmt, I);
    if (!weights || !rb || O < 1 || !select_ctx(ctx) || !bd_table(ctx)) return 0;
    ColiCudaTensor *t = static_cast<ColiCudaTensor *>(std::calloc(1, sizeof(*t)));
    if (!t) return 0;
    t->fmt = fmt; t->I = I; t->O = O; t->device = device; t->ng = 1;
    t->row_words = (int)((rb + 3) / 4);
    t->weight_bytes = (size_t)t->row_words * 4 * (size_t)O;
    if (!cuda_ok(cudaMalloc(&t->weights, t->weight_bytes), "tensor allocation")) { coli_cuda_tensor_free(t); return 0; }
    t->weights_owned = 1;
    if (!bd_rows_copy_at(t, weights, 0, n, 1)) { coli_cuda_tensor_free(t); return 0; }
    ledger_tensor(t);
    t->tracked = 1;
    ctx->tensor_count++;
    ctx->tensor_bytes += t->weight_bytes;
    *tensor = t;
    return 1;
}
extern "C" int coli_cuda_tensor_upload_rows(ColiCudaTensor **tensor, const void *weights, int fmt, int I, int O, int device,
                                            int row0, int n) {
    if (!tensor) return 1;                   /* probe */
    if (!weights || fmt < 100 || n < 1 || row0 < 0 || n > O - row0) return 0;
    if (!*tensor) return !row0 && bd_tensor_upload(tensor, weights, fmt, I, O, device, n);
    ColiCudaTensor *t = *tensor;
    return t->fmt == fmt && t->I == I && t->O == O && t->device == device && t->weights && t->weights_owned &&
           select_ctx(find_ctx(device)) && bd_rows_copy_at(t, weights, row0, n, 0);
}
/* y[S, O] = x[S, I] W^T for a block-format tensor, on stream st (device pointers): up to
 * BD_GEMV_MAX_S rows (a decode step, a verify's) on the GEMV, each row a decode step's bits;
 * more (a prompt chunk) through the tensor cores' tiles where the device has them (bd_tensor_gemm) */
#define BD_GEMV_MAX_S 8
/* bd_mmg_k up to this many rows: a verify's of up to 7 drafts, 8 conversations' (more on the GEMV's
 * tiles, whose bits no GEMV row has) */
#define BD_MMQ_MAX_S 8
/* and for matrices of this many outputs or more: a smaller one (Qwen3.8-27B's k and v, 1024; its
 * DeltaNet's alpha and beta, 48) has too few blocks for it, and stays on the GEMV for every row
 * count (a matrix's form is its shape's, never its rows': its rows keep the same bits) */
#define BD_MMQ_MIN_O 2048
/* the first row count bd_mmg_k takes for t, as quick as the GEMV from there (whose bits its are), by
 * type and shape from an RTX PRO 4000's measures (us at 1 / 2 / 3 / 4 rows, GEMV against bd_mmg_k):
 * Q3_K from one row on every shape (5120 x 17408 133 / 119 at 1; the lm_head, 5120 x 248320, 2184 /
 * 2013); Q6_K and Q8_0 from 2 (Q6_K 17408 x 5120 240 / 210 at 2), the lm_head and Q6_K's rows of 2560 or
 * fewer inputs from 3 (Q6_K 5120 x 248320 3064 / 3160 at 2, 3288 / 3258 at 3), Q8_0's matrices under
 * 2^24 weights from 3; Q4_K from 3 (5120 x 10240 82.9 / 83.3 at 3, 90.7 / 86.5 at 4); Q5_K from 3 where
 * the outputs are 16384 or more, else 4 (17408 x 5120 170.6 / 177.6 at 3); IQ4_XS and IQ4_NL from 3,
 * rows of 2560 or fewer inputs from 4 (2560 x 10240 42.0 / 43.9 at 3); IQ2_XXS and IQ1_S from 3,
 * IQ2_XXS 2560 x 8192 or more from 5 (2560 x 10240 34.2 / 35.6 at 4); IQ2_XS, IQ2_S, IQ3_XXS, Q2_K
 * from 4 (IQ2_XS 5120 x 17408 116.7 / 126.6 at 3, 135.6 / 129.8 at 4); IQ3_S from 4, rows of 2560
 * inputs from 5 (2560 x 10240 40.7 / 43.1 at 4). COLI_CUDA_BD_MMQ=n: from n rows for every matrix, 0
 * never. */
static inline int bd_mmq_min(const ColiCudaTensor *t) {
    static int v = -2;
    if (v == -2) { const char *e = std::getenv("COLI_CUDA_BD_MMQ"); v = e && *e ? (std::atoi(e) > 0 ? std::atoi(e) : 0) : -1; }
    if (v >= 0) return v;
    const int ty = t->fmt - 100;
    const size_t n = (size_t)t->I * t->O;
    if (ty == 11) return 1;
    if (ty == 19) return 3;
    if (ty == 16) return t->I <= 2560 && t->O >= 8192 ? 5 : 3;
    if (ty == 21) return t->I <= 2560 ? 5 : 4;
    if (ty == 10 || ty == 17 || ty == 18 || ty == 22) return 4;
    if (ty == 14) return t->O >= 131072 || t->I <= 2560 ? 3 : 2;
    if (ty == 8) return t->O >= 131072 || n < ((size_t)1 << 24) ? 3 : 2;
    if (ty == 13) return t->O >= 16384 ? 3 : 4;
    if (ty == 12) return 3;
    return t->I <= 2560 ? 4 : 3;   /* IQ4_XS, IQ4_NL */
}
/* whether bd_mmg_k takes S rows of t (sm_80 on): its types, the GEMV's classes 8 or more, 2048 outputs or
 * more (a smaller matrix has too few blocks for it and stays on the GEMV) */
static inline int bd_mmq_takes(const DeviceContext *ctx, const ColiCudaTensor *t, int S) {
    const int m = bd_mmq_min(t);
    return ctx && m > 0 && S >= m && S <= BD_MMQ_MAX_S && t->fmt >= 100 && bd_mmq_has(t->fmt - 100) && t->O >= BD_MMQ_MIN_O &&
           t->I % 256 == 0 && bd_lpr(t->I) >= 8 && ctx->compute_major >= 8;
}
/* cuda_chain.cu's: x unchanged since this thread's last matmul on the stream (bd_xq_quant keeps its quantization) */
extern "C" void coli_cuda_bd_x_same(int on) { g_bd_x_same = on; }
static int bd_tensor_gemm(DeviceContext *ctx, ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st);
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
/* cuda_bdrp.cuh's tables on a device, and its SMs */
static struct BdrpDev { const bd_u32 *tab; int sms, tried; } g_bdrp_dev[32];
static const BdrpDev *bdrp_dev(DeviceContext *ctx) {
    static std::mutex mx;
    std::lock_guard<std::mutex> lk(mx);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev > 31) return nullptr;
    BdrpDev *d = &g_bdrp_dev[dev];
    if (!d->tried) {
        d->tried = 1;
        cudaFuncAttributes fa;   /* sm_61's PTX runs on Volta too, with these kernels' bodies empty */
        const bd_u32 *bd = cudaFuncGetAttributes(&fa, bdrp_make_k) == cudaSuccess && fa.ptxVersion == 70 ? bd_table(ctx) : nullptr;
        std::vector<uint32_t> b(BDT_CU_WORDS), t(BDRP_TAB_WORDS);
        bd_cu_tab_fill(b.data()); bdrp_tab_fill(t.data(), b.data());
        bd_u32 *p = nullptr;
        if (bd && cudaDeviceGetAttribute(&d->sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && d->sms > 0 &&
            cudaMalloc(&p, (size_t)BDRP_TAB_WORDS * 4) == cudaSuccess) {
            if (cudaMemcpy(p, t.data(), (size_t)BDRP_TAB_WORDS * 4, cudaMemcpyHostToDevice) == cudaSuccess) d->tab = p; else cudaFree(p);
        }
        (void)cudaGetLastError();
    }
    return d->tab ? d : nullptr;
}
/* t's copy for bdrp_launch; NULL: none yet, not Volta, not a type or a shape it takes, COLI_CUDA_BD_RP=0 (the file's
 * rows serve, the same bits). The first GEMV only asks for it: an allocation or a wait inside a frame can stop for good
 * behind a hybrid layer's kernel, which waits for a word the host writes later in the frame (cc_wait_host).
 * with: a second matrix of the same type and shape, no use without its own copy: room for both or neither */
static bool bdrp_fits(const ColiCudaTensor *t) { return t->weights_owned && bdrp_takes(t->fmt, t->I, t->O); }
static const bd_u32 *bdrp_of(DeviceContext *ctx, ColiCudaTensor *t, const ColiCudaTensor *with = nullptr) {
    if (t->rp) return t->rp_of == t->weights ? (const bd_u32 *)t->rp : nullptr;
    if (t->rp_tried || !ctx || ctx->compute_major != 7 || ctx->compute_minor != 0 || !bdrp_fits(t) || (with && !bdrp_fits(with))) return nullptr;
    static const bool on = [] { const char *e = std::getenv("COLI_CUDA_BD_RP"); return !(e && *e == '0'); }();
    t->rp_tried = 1;
    if (on) { std::lock_guard<std::mutex> lk(g_bdrp_mx); g_bdrp_want.push_back({t, with}); g_bdrp_wants = (int)g_bdrp_want.size(); }
    return nullptr;
}
/* The copies asked for on this device, while COLI_CUDA_BD_RP_FREE_GB (5) stay free past them. cuda_chain.cu's cc_submit
 * and cc_finish, after their wait: the stream is empty */
extern "C" void coli_cuda_bd_between_frames(int device, void *stream) {
    if (!g_bdrp_wants.load(std::memory_order_relaxed)) return;
    static const size_t keep = [] {
        const char *k = std::getenv("COLI_CUDA_BD_RP_FREE_GB");
        const double gb = k && *k ? std::atof(k) : 5.0;
        return (size_t)((gb > 0 ? gb : 0) * 1073741824.0);
    }();
    static int full, made; static size_t made_bytes;
    DeviceContext *ctx = find_ctx(device);
    const cudaStream_t st = (cudaStream_t)stream;
    if (!ctx || !select_ctx(ctx)) return;
    std::lock_guard<std::mutex> lk(g_bdrp_mx);
    const BdrpDev *d = bdrp_dev(ctx);
    std::vector<BdrpWant> later;
    std::vector<std::pair<ColiCudaTensor *, void *>> now;
    for (const BdrpWant &w : g_bdrp_want) {
        ColiCudaTensor *t = w.t;
        if (t->device != device) { later.push_back(w); continue; }
        const int ty = t->fmt - 100;
        const size_t bytes = (size_t)bdrp_row_words(ty, t->I) * 4 * t->O;
        size_t fr = 0, tot = 0;
        if (!d || cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
        const bool alone = w.with && !w.with->rp && std::none_of(now.begin(), now.end(), [&](const std::pair<ColiCudaTensor *, void *> &m) { return m.first == w.with; });
        if (fr < (alone ? 2 : 1) * bytes + keep) {
            if (!full++) std::fprintf(stderr, "[CUDA] IQ GEMV on Volta: %d matrices in its own form (%.1f GB); the others keep the file's, "
                                              "%.1f GB stay free (COLI_CUDA_BD_RP_FREE_GB)\n", made, made_bytes / 1e9, keep / 1e9);
            continue;
        }
        void *p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) continue;
        const size_t blocks = (size_t)t->O * (t->I / 256);
        const dim3 g((unsigned)std::min<size_t>((blocks + 255) / 256, 1 << 20));
        coli_launch(bdrp_make_k, g, 256, 0, st, (bd_u32 *)p, (const bd_u32 *)t->weights, bd_table(ctx), ty, (int)BD_BYTES[ty], t->I, t->O, t->row_words);
        if (cudaGetLastError() != cudaSuccess) { cudaFree(p); continue; }
        made_bytes += bytes; now.push_back({t, p});
        if (!made++) std::fprintf(stderr, "[CUDA] IQ GEMV on Volta: over its own form of the weights (COLI_CUDA_BD_RP)\n");
    }
    /* whole before anyone reads them: a drafter shares the head and has a stream of its own */
    const bool whole = now.empty() || cudaStreamSynchronize(st) == cudaSuccess;
    for (const auto &m : now) { if (whole) { m.first->rp_of = m.first->weights; m.first->rp = m.second; } else cudaFree(m.second); }
    (void)cudaGetLastError();
    g_bdrp_want.swap(later); g_bdrp_wants = (int)g_bdrp_want.size();
}
#else
extern "C" void coli_cuda_bd_between_frames(int, void *) {}
#endif
static int bd_tensor_gemv(DeviceContext *ctx, ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st) {
    const bd_u32 *tab = bd_table(ctx);
    if (!tab || ((uintptr_t)x & 15)) return 0;
    /* the float form for every type and every row count: COLI_CUDA_BD_FLOAT=1 (tests), or
     * GQ_EXACT=1, where the CPU's GGUF matmuls are the float reference (as cu_xb.cu's) */
    static int exact = -1;
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
    }
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    /* a verify's rows and several conversations' (bd_mmq_min to BD_MMQ_MAX_S): the tensor cores'
     * integer steps (bd_mmg_k), each row the GEMV's bits */
    if (!exact && bd_mmq_takes(ctx, t, S) &&
        bd_mmg_launch(y, x, (const bd_u32 *)t->weights, t->fmt, t->I, t->O, t->row_words, S, st, tab))
        return cuda_ok(cudaGetLastError(), "block mmq launch");
#endif
    if (!exact && S > BD_GEMV_MAX_S && bd_tensor_gemm(ctx, t, y, x, S, st)) return 1;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if (!exact && S <= 8) {   /* Volta, an IQ type: the same bits over its own form of the weights */
        const bd_u32 *rp = bdrp_of(ctx, t);
        const BdrpDev *d = rp ? bdrp_dev(ctx) : nullptr;
        if (d && bdrp_launch(y, x, rp, d->tab, t->fmt, t->I, t->O, S, d->sms, ctx->smem_optin, st)) return cuda_ok(cudaGetLastError(), "Volta block gemv launch");
    }
#endif
    if (!bd_gemv_launch(y, x, (const bd_u32 *)t->weights, tab, t->fmt, t->I, t->O, t->row_words, S, ctx->smem_optin, exact, st)) return 0;
    return cuda_ok(cudaGetLastError(), "block gemv launch");
}
/* page-locked staging for the tier's uploads (backend_cuda.h): the SYCL backend's; not offered here */
extern "C" void *coli_cuda_host_alloc(int device, size_t bytes) { (void)device; (void)bytes; return NULL; }
extern "C" void coli_cuda_host_free(int device, void *p) { (void)device; (void)p; }
/* the native int4 format in an arena's slot (backend_cuda.h): the SYCL backend's; not offered here,
 * so the tier keeps a cudaMalloc a matrix on this backend */
extern "C" int coli_cuda_slot_fill_s4(int device, void *dev_w, const void *w, size_t nw,
                                      float *dev_s, const float *s, size_t ns) {
    (void)device; (void)dev_w; (void)w; (void)nw; (void)dev_s; (void)s; (void)ns;
    return 0;
}
extern "C" int coli_cuda_tensor_at_g(ColiCudaTensor **tensor, void *dev_w, float *dev_s,
                                     int I, int O, int device, int gs) {
    (void)tensor; (void)dev_w; (void)dev_s; (void)I; (void)O; (void)device; (void)gs;
    return 0;
}
/* the fp8 format over an arena's slot (backend_cuda.h): the SYCL backend's; not offered here, so the
 * tier's question at qt_init is answered 0 and it keeps a cudaMalloc a matrix on this backend */
extern "C" int coli_cuda_tensor_at_f8(ColiCudaTensor **tensor, void *dev_w, float *dev_s,
                                      int I, int O, int device) {
    (void)tensor; (void)dev_w; (void)dev_s; (void)I; (void)O; (void)device;
    return 0;
}
/* a block-format tensor in device memory the caller owns (an arena's slot of cap bytes):
 * coli_cuda_tensor_free leaves the memory, and its bytes are counted where it was allocated */
extern "C" int coli_cuda_tensor_upload_at(ColiCudaTensor **tensor, void *dev, size_t cap, const void *weights,
                                          int fmt, int I, int O, int device) {
    if (!tensor || *tensor || !dev) return 0;
    DeviceContext *ctx = find_ctx(device);
    size_t rb = bd_file_row_bytes(fmt, I);
    if (!weights || !rb || O < 1 || !select_ctx(ctx) || !bd_table(ctx)) return 0;
    size_t rw = (rb + 3) / 4;
    if (rw * 4 * (size_t)O > cap) return 0;
    ColiCudaTensor *t = static_cast<ColiCudaTensor *>(std::calloc(1, sizeof(*t)));
    if (!t) return 0;
    t->fmt = fmt; t->I = I; t->O = O; t->device = device; t->ng = 1;
    t->row_words = (int)rw; t->weight_bytes = rw * 4 * (size_t)O;
    t->weights = dev; t->weights_owned = 0;
    if (!bd_rows_copy(t, weights, 1)) { std::free(t); return 0; }
    ledger_tensor(t);
    *tensor = t;
    return 1;
}
/* An int4 tensor with group scales (fmt 4, gs) in an arena's slot of `cap` bytes at dev: the weights (converted to signed
 * nibbles, as coli_cuda_tensor_upload does), then at the next 256 bytes its O x ceil(I/gs) float scales. The arena owns
 * the memory: coli_cuda_tensor_free frees neither. An expert tier's arena of them holds an expert in its bytes, where three
 * weight and three scale allocations each took the allocator's rounding (Qwen3.8-Flash-Next's int4-g64 experts: 3.33 MB
 * each, 2.76 MB in an arena's slot). */
extern "C" int coli_cuda_tensor_upload_g_at(ColiCudaTensor **tensor, void *dev, size_t cap, const void *weights, const float *scales,
                                            int fmt, int I, int O, int device, int gs) {
    if (!tensor || *tensor || !dev || !weights || !scales || fmt != 4 || gs <= 0 || I < 1 || O < 1) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    const size_t rb = row_bytes(fmt, I);
    if (!rb) return 0;
    ColiCudaTensor *t = static_cast<ColiCudaTensor *>(std::calloc(1, sizeof(*t)));
    if (!t) return 0;
    t->fmt = fmt; t->I = I; t->O = O; t->device = device; t->weight_bytes = rb * (size_t)O;
    t->gs = gs; t->ng = (I + gs - 1) / gs; t->scale_count = (size_t)O * (size_t)t->ng;
    const size_t woff = (t->weight_bytes + 255) / 256 * 256;
    if (woff + tensor_scale_bytes(t) > cap) { std::free(t); return 0; }
    t->weights = dev; t->weights_owned = 0; t->arena = 1;
    t->scales = reinterpret_cast<float *>(static_cast<char *>(dev) + woff);
    if (!cuda_ok(cudaMemcpy(t->weights, weights, t->weight_bytes, cudaMemcpyHostToDevice), "tensor upload")) { std::free(t); return 0; }
    offset_to_signed_s4<<<(unsigned)((t->weight_bytes + 255) / 256), 256>>>((uint8_t *)t->weights, t->weight_bytes);
    if (!cuda_ok(cudaGetLastError(), "int4 weight conversion") ||
        !cuda_ok(cudaMemcpy(t->scales, scales, tensor_scale_bytes(t), cudaMemcpyHostToDevice), "scale upload") ||
        !upload_settled("tensor upload")) { std::free(t); return 0; }
    ledger_tensor(t);
    *tensor = t;
    return 1;
}
extern "C" int coli_cuda_upload_g_at_ok(void) { return 1; }
extern "C" int coli_cuda_block_elems(int fmt) { return bd_file_row_bytes(fmt, 256) && fmt >= 100 ? (int)BD_BLK[fmt - 100] : 0; }

/* group size for the NEXT upload on this thread (fmt=4): routed through a
 * thread_local so the widely-wired upload signature (and the Windows DLL ABI)
 * stays untouched. pin_load uploads in parallel, hence thread_local. */
static thread_local int g_upload_gs = 0;
extern "C" int coli_cuda_tensor_upload_g(ColiCudaTensor **tensor,
                                         const void *weights, const float *scales,
                                         int fmt, int I, int O, int device, int gs);
extern "C" int coli_cuda_tensor_upload(ColiCudaTensor **tensor,
                                        const void *weights, const float *scales,
                                        int fmt, int I, int O, int device) {
    if (!tensor) return 0;
    if (*tensor) {
        /* Cached device copy: usable even when the caller's host pointers are
         * gone. CUDA_RELEASE_HOST slots null their host pointers after upload,
         * and with the old order (!weights checked first) every later matmul
         * on such a slot failed here — the GPU tier silently never computed
         * for host-released slab experts. */
        ColiCudaTensor *t = *tensor;
        int want_gs = (fmt==4 && g_upload_gs>0) ? g_upload_gs : 0;
        return t->fmt == fmt && t->I == I && t->O == O && t->device == device && t->gs == want_gs;
    }
    if (fmt >= 100) return bd_tensor_upload(tensor, weights, fmt, I, O, device, O);
    DeviceContext *ctx = find_ctx(device);
    if (!weights || I < 1 || O < 1 || !select_ctx(ctx)) return 0;
    size_t rb = row_bytes(fmt, I);
    /* fmt=6 keeps its scales inside each 98-byte block, so it is the one
     * quantized format that legitimately arrives with scales == NULL. */
    if (!rb || (!fmt_scale_free(fmt) && !scales)) return 0;
    /* kernels would read a zero LUT; shared predicate, pinned by
     * tests/test_cuda_lut_gate.c without a CUDA toolchain */
    if (!coli_cuda_fp8_gate_admits(fmt, g_fp8_lut_ready)) return 0;
    ColiCudaTensor *t = static_cast<ColiCudaTensor *>(std::calloc(1, sizeof(*t)));
    if (!t) return 0;
    t->fmt = fmt; t->I = I; t->O = O; t->device = device; t->weight_bytes = rb * (size_t)O;
    t->gs = (fmt==4 && g_upload_gs>0) ? g_upload_gs : 0;
    t->ng = t->gs ? (I + t->gs - 1) / t->gs : 1;
    t->scale_count = t->gs ? (size_t)O * (size_t)t->ng : (size_t)O;
    if (fmt == 7) {
        t->ng = (I + 31) / 32;
        t->scale_count = (size_t)O * t->ng;
    }
    if (fmt == 8) {   /* per-block scales: [ceil(O/FP8_BLOCK), ceil(I/FP8_BLOCK)] (fp8_format.h) */
        t->ng = (int)fp8_nblk(I);
        t->scale_count = (size_t)fp8_nblk(O) * (size_t)t->ng;
    }
    if (!cuda_ok(cudaMalloc(&t->weights, t->weight_bytes), "tensor allocation")) {
        coli_cuda_tensor_free(t);
        return 0;
    }
    /* Ownership is a fact of the allocation, not the copy: set it BEFORE the
     * memcpy, or a failed H2D upload frees the tensor while weights_owned is
     * still 0 and free()'s ownership gate leaks the device buffer. */
    t->weights_owned=1;
    if (!cuda_ok(cudaMemcpy(t->weights, weights, t->weight_bytes, cudaMemcpyHostToDevice), "tensor upload")) {
        coli_cuda_tensor_free(t);
        return 0;
    }
    if(fmt==2||fmt==4){ /* same nibble layout: offset-binary -> signed in place */
        offset_to_signed_s4<<<(unsigned)((t->weight_bytes+255)/256),256>>>((uint8_t*)t->weights,t->weight_bytes);
        if(!cuda_ok(cudaGetLastError(),"int4 weight conversion")){coli_cuda_tensor_free(t);return 0;}}
    if (!fmt_scale_free(fmt)) {
        if (!cuda_ok(cudaMalloc(&t->scales, tensor_scale_bytes(t)), "scale allocation") ||
            !cuda_ok(cudaMemcpy(t->scales, scales, tensor_scale_bytes(t), cudaMemcpyHostToDevice), "scale upload")) {
            coli_cuda_tensor_free(t);
            return 0;
        }
    }
    if (!upload_settled("tensor upload")) { coli_cuda_tensor_free(t); return 0; }
    if (fmt == 6) t->scale_count = 0;      /* in-block scales: nothing separate to track */
    ledger_tensor(t);
    t->tracked = 1;
    ctx->tensor_count++;
    ctx->tensor_bytes += t->weight_bytes + tensor_scale_bytes(t);
    *tensor = t;
    return 1;
}
extern "C" int coli_cuda_tensor_upload_g(ColiCudaTensor **tensor,
                                         const void *weights, const float *scales,
                                         int fmt, int I, int O, int device, int gs){
    g_upload_gs = gs>0 ? gs : 0;
    int r = coli_cuda_tensor_upload(tensor, weights, scales, fmt, I, O, device);
    g_upload_gs = 0;
    return r;
}

extern "C" int coli_cuda_tensor_overwrite(ColiCudaTensor *t, const void *weights, const float *scales) {
    /* a block-format tensor: its own buffer or an arena's slot (coli_cuda_tensor_upload_at) */
    if (t && weights && t->weights && t->fmt >= 100) { DeviceContext *c = find_ctx(t->device); return select_ctx(c) && bd_rows_copy(t, weights, 0); }
    if (!t || !weights || !t->weights || !(t->weights_owned || t->arena)) return 0;
#ifdef COLI_ANS
    if (t->compressed) return 0;            /* archive bytes, not a weight buffer of this size */
#endif
    if (!fmt_scale_free(t->fmt) && (!scales || !t->scales)) return 0;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return 0;
    /* Same steps as the upload, into the buffers already there. A failure
     * half-way leaves the tensor's content undefined: the caller frees it. */
    if (!cuda_ok(cudaMemcpy(t->weights, weights, t->weight_bytes, cudaMemcpyHostToDevice), "tensor overwrite")) return 0;
    if (t->fmt==2||t->fmt==4) {
        offset_to_signed_s4<<<(unsigned)((t->weight_bytes+255)/256),256>>>((uint8_t*)t->weights,t->weight_bytes);
        if (!cuda_ok(cudaGetLastError(),"int4 weight conversion")) return 0;
    }
    if (!fmt_scale_free(t->fmt) &&
        !cuda_ok(cudaMemcpy(t->scales, scales, tensor_scale_bytes(t), cudaMemcpyHostToDevice), "scale overwrite")) return 0;
    return upload_settled("tensor overwrite");
}

#ifdef COLI_ANS
struct AnsSidecarHeader {
    uint32_t magic,raw_bytes,archive_bytes,fmt,I,O;
};
static FILE *ans_sidecar(void){
    if(g_ans_sidecar) return g_ans_sidecar;
    const char *path=std::getenv("COLI_ANS_SIDECAR");
    if(!path||!*path) return nullptr;
    g_ans_sidecar_pack=std::getenv("COLI_ANS_PACK")&&std::atoi(std::getenv("COLI_ANS_PACK"));
    g_ans_sidecar=std::fopen(path,g_ans_sidecar_pack?"wb":"rb");
#if defined(__linux__)
    if(g_ans_sidecar&&!g_ans_sidecar_pack&&std::getenv("COLI_ANS_DIRECT")&&
       std::atoi(std::getenv("COLI_ANS_DIRECT"))){
        g_ans_direct_fd=open(path,O_RDONLY|O_DIRECT);
        if(g_ans_direct_fd<0)std::fprintf(stderr,"[ANS] O_DIRECT unavailable; using buffered sidecar\n");
    }
    if(g_ans_sidecar&&!g_ans_sidecar_pack&&g_ans_direct_fd<0)
        posix_fadvise(fileno(g_ans_sidecar),0,0,POSIX_FADV_SEQUENTIAL);
#endif
    return g_ans_sidecar;
}
extern "C" int coli_cuda_tensor_upload_compressed(ColiCudaTensor **tensor,
        const void *weights,const float *scales,int fmt,int I,int O,int device){
    if(fmt!=2 || !tensor || *tensor) return 0;  /* prototype: per-row int4 experts only */
    FILE *sidecar=ans_sidecar();
    if(sidecar&&!g_ans_sidecar_pack){
        AnsSidecarHeader h{};
        size_t expected=((size_t)I+1)/2*(size_t)O;
        double t0=ans_now_s();
#if defined(__linux__)
        size_t direct_delta=0,direct_bytes=0,direct_data=0;
        if(g_ans_direct_fd>=0){
            alignas(4096) uint8_t first[8192];
            off_t start=g_ans_direct_off&~off_t(4095);
            direct_delta=(size_t)(g_ans_direct_off-start);
            ssize_t got=pread(g_ans_direct_fd,first,sizeof(first),start);
            if(got<(ssize_t)(direct_delta+sizeof(h))){
                std::fprintf(stderr,"[ANS] direct header read failed at %lld: got %lld errno %d\n",
                    (long long)g_ans_direct_off,(long long)got,errno);
                return 0;
            }
            std::memcpy(&h,first+direct_delta,sizeof(h));
        }else
#endif
        if(std::fread(&h,sizeof(h),1,sidecar)!=1)return 0;
        if(h.magic!=0x31534e41u||
           h.fmt!=(uint32_t)fmt||h.I!=(uint32_t)I||h.O!=(uint32_t)O||
           expected>UINT32_MAX||h.raw_bytes!=(uint32_t)expected||
           !h.archive_bytes||h.archive_bytes>dietgpu::getMaxCompressedSize(h.raw_bytes)){
            std::fprintf(stderr,"[ANS] invalid or mismatched sidecar record\n");
            return 0;
        }
        g_ans_header_s+=ans_now_s()-t0;
        DeviceContext *ctx=find_ctx(device); if(!ctx||!select_ctx(ctx)) return 0;
        ColiCudaTensor *t=(ColiCudaTensor*)std::calloc(1,sizeof(*t)); if(!t)return 0;
        t->fmt=fmt;t->I=I;t->O=O;t->device=device;t->weight_bytes=h.raw_bytes;
        t->scale_count=(size_t)O;t->archive_bytes=h.archive_bytes;t->compressed=1;
        t0=ans_now_s();
        t->weights=ans_arena_alloc(ctx,h.archive_bytes);
        size_t scale_bytes=(size_t)O*sizeof(float),scale_off;
#if defined(__linux__)
        if(g_ans_direct_fd>=0){
            size_t record_bytes=sizeof(h)+(size_t)h.archive_bytes;
            direct_data=direct_delta+sizeof(h);
            direct_bytes=(direct_delta+record_bytes+4095)&~size_t(4095);
            scale_off=(direct_bytes+255)&~size_t(255);
        }else
#endif
            scale_off=(h.archive_bytes+255)&~size_t(255);
        if(!t->weights||!ans_host_reserve(ctx,scale_off+scale_bytes)||
           !cuda_ok(cudaMalloc(&t->scales,scale_bytes),"ANS sidecar scales")){
            coli_cuda_tensor_free(t);return 0;
        }
        g_ans_stage_s+=ans_now_s()-t0;
        t0=ans_now_s();
#if defined(__linux__)
        if(g_ans_direct_fd>=0){
            off_t start=g_ans_direct_off&~off_t(4095);
            ssize_t got=pread(g_ans_direct_fd,ctx->ans_host,direct_bytes,start);
            if(got<(ssize_t)(direct_data+h.archive_bytes)){
                std::fprintf(stderr,
                    "[ANS] direct record read failed at %lld: need %zu got %lld errno %d\n",
                    (long long)g_ans_direct_off,direct_data+h.archive_bytes,
                    (long long)got,errno);
                coli_cuda_tensor_free(t);return 0;
            }
            g_ans_direct_off+=(off_t)sizeof(h)+(off_t)h.archive_bytes;
        }else
#endif
        if(std::fread(ctx->ans_host,h.archive_bytes,1,sidecar)!=1){
            std::fprintf(stderr,"[ANS] truncated sidecar record\n");
            coli_cuda_tensor_free(t);return 0;
        }
        g_ans_read_s+=ans_now_s()-t0;
        std::memcpy((uint8_t*)ctx->ans_host+scale_off,scales,scale_bytes);
        t0=ans_now_s();
        void *archive_src=
#if defined(__linux__)
            g_ans_direct_fd>=0?(uint8_t*)ctx->ans_host+direct_data:
#endif
            ctx->ans_host;
        if(!cuda_ok(cudaMemcpyAsync(t->weights,archive_src,h.archive_bytes,
                                   cudaMemcpyHostToDevice,ctx->stream),"ANS sidecar upload")||
           !cuda_ok(cudaMemcpyAsync(t->scales,(uint8_t*)ctx->ans_host+scale_off,scale_bytes,
                                   cudaMemcpyHostToDevice,ctx->stream),"ANS sidecar scale upload")){
            coli_cuda_tensor_free(t);return 0;
        }
        g_ans_enqueue_s+=ans_now_s()-t0;g_ans_load_records++;
        ctx->ans_copy_pending=1;
        t->tracked=1;ctx->tensor_count++;ctx->tensor_bytes+=h.archive_bytes+(size_t)O*sizeof(float);
        *tensor=t;return 1;
    }
    if(!sidecar||!g_ans_sidecar_pack) return 0;
    if(!coli_cuda_tensor_upload(tensor,weights,scales,fmt,I,O,device)) return 0;
    ColiCudaTensor *t=*tensor;
    DeviceContext *ctx=find_ctx(device);
    if(!ctx||!ctx->ans_scratch||!select_ctx(ctx)){ coli_cuda_tensor_free(t);*tensor=nullptr;return 0; }
    uint32_t raw=(uint32_t)t->weight_bytes;
    uint32_t bound=dietgpu::getMaxCompressedSize(raw), *dsize=nullptr;
    void *tmp=nullptr;
    if(!cuda_ok(cudaMalloc(&tmp,bound),"ANS archive allocation")||
       !cuda_ok(cudaMalloc(&dsize,sizeof(*dsize)),"ANS size allocation")){
        if(tmp)cudaFree(tmp);if(dsize)cudaFree(dsize);coli_cuda_tensor_free(t);*tensor=nullptr;return 0;
    }
    dietgpu::ANSCodecConfig config(11,false);
    /* tensor_upload converted offset-binary nibbles on the legacy stream.
     * ctx->stream is explicitly non-blocking, so it does not inherit the
     * legacy-stream dependency. Finish that one-time conversion before the
     * encoder reads the bytes. */
    if(!cuda_ok(cudaStreamSynchronize(0),"ANS source conversion synchronize")){
        cudaFree(tmp);cudaFree(dsize);coli_cuda_tensor_free(t);*tensor=nullptr;return 0;
    }
    dietgpu::ansEncodeBatchStride(*ctx->ans_scratch,config,1,t->weights,raw,raw,nullptr,
                                  tmp,bound,dsize,ctx->stream);
    uint32_t used=0;
    int ok=cuda_ok(cudaMemcpyAsync(&used,dsize,sizeof(used),cudaMemcpyDeviceToHost,ctx->stream),
                   "ANS size download")&&
           cuda_ok(cudaStreamSynchronize(ctx->stream),"ANS encode synchronize")&&used>0&&used<raw;
    cudaFree(dsize);
    if(!ok){cudaFree(tmp);coli_cuda_tensor_free(t);*tensor=nullptr;return 0;}
    if(g_ans_sidecar_pack){
        std::vector<uint8_t> archive(used);
        AnsSidecarHeader h{0x31534e41u,raw,used,(uint32_t)fmt,(uint32_t)I,(uint32_t)O};
        ok=cuda_ok(cudaMemcpy(archive.data(),tmp,used,cudaMemcpyDeviceToHost),"ANS sidecar download")&&
           std::fwrite(&h,sizeof(h),1,sidecar)==1&&
           std::fwrite(archive.data(),archive.size(),1,sidecar)==1;
        cudaFree(tmp);coli_cuda_tensor_free(t);*tensor=nullptr;
        if(!ok)return 0;
        t=(ColiCudaTensor*)std::calloc(1,sizeof(*t));if(!t)return 0;
        t->fmt=fmt;t->I=I;t->O=O;t->device=device;t->weight_bytes=raw;
        t->archive_bytes=used;t->compressed=1;*tensor=t;
        return 1;
    }
    return 0;
}
#endif

extern "C" int coli_cuda_tensor_update(ColiCudaTensor *tensor,
                                          const void *weights,
                                          const float *scales) {
    if (tensor && weights && tensor->fmt >= 100) { DeviceContext *c = find_ctx(tensor->device); return select_ctx(c) && bd_rows_copy(tensor, weights, 0); }
    if (!tensor || !weights || (!fmt_scale_free(tensor->fmt) && !scales)) return 0;
#ifdef COLI_ANS
    if(tensor->compressed) return 0;
#endif
    DeviceContext *ctx=find_ctx(tensor->device);
    if (!select_ctx(ctx)) return 0;
    if (!cuda_ok(cudaMemcpy(tensor->weights,weights,tensor->weight_bytes,
                            cudaMemcpyHostToDevice),"tensor refresh")) return 0;
    if(tensor->fmt==2||tensor->fmt==4){
        offset_to_signed_s4<<<(unsigned)((tensor->weight_bytes+255)/256),256>>>(
            (uint8_t*)tensor->weights,tensor->weight_bytes);
        if(!cuda_ok(cudaGetLastError(),"int4 weight refresh")) return 0;
    }
    /* Scale-free formats have no scale buffer to refresh: fmt=6 keeps its scales in-block, fmt=0
     * and fmt=9 (bf16) carry their magnitude in the weights; fmt=7 stores byte exponents separately. */
    return fmt_scale_free(tensor->fmt) || cuda_ok(cudaMemcpy(tensor->scales,scales,
        tensor_scale_bytes(tensor),
        cudaMemcpyHostToDevice),"scale refresh");
}

/* Test hook: COLI_GPU_FAIL_AFTER=N makes every GPU COMPUTE entry point report
 * failure after N successful calls (N=0: every call fails), exercising the
 * engine's CPU fallbacks and host-rematerialization end-to-end without real
 * hardware faults. Uploads/queries are not gated. Unset: no effect. */
static long g_gpu_calls;
static int fault_injected(void) {
    const char *fa = std::getenv("COLI_GPU_FAIL_AFTER");
    return fa && g_gpu_calls++ >= std::atol(fa);
}

/* COLI_CUDA_F8_WARP mode, re-read per dispatch like its siblings. Strict
 * parse: a non-numeric value selects the DEFAULT, not atoi's silent 0.
 * Default 1 (warp kernels) on CUDA; 0 (original kernels) on HIP — the warp
 * kernels' wave64 width-32 shuffle sub-grouping has never been validated on
 * AMD silicon, and a scoring instrument must not default onto an untested
 * reduction. Opt in explicitly with =1/=2 once hip-test certifies it. */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define COLI_F8_DEFAULT 0
#else
#define COLI_F8_DEFAULT 1
#endif
static int f8_warp_mode(void) {
    const char *e = std::getenv("COLI_CUDA_F8_WARP");
    if (!e || !*e) return COLI_F8_DEFAULT;
    char *end; long v = std::strtol(e, &end, 10);
    return *end ? COLI_F8_DEFAULT : (int)v;
}

/* One launch site for the dense matvec so fmt=8 honors the same toggle as
 * f8_group_launch: mode 0 runs the original quant_matmul branch (fully
 * original behavior), anything else the warp/shared-LUT rework. */
static void quant_matmul_launch(float *y, const float *x, const void *w,
        const float *sc, int fmt, int S, int I, int O, size_t rb, int gs, int ng) {
    dim3 grid((unsigned)O, (unsigned)S);
    if (fmt == 8 && f8_warp_mode())
        coli_launch(quant_matmul_f8w, grid, 256, 0, 0, y, x, w, sc, S, I, O);
    else
        coli_launch(quant_matmul, grid, 256, 0, 0, y, x, w, sc, fmt, S, I, O, rb, gs, ng);
}

/* fmt 9's fast products (below, beside the chain's matmul) */
static int bf16_gemm_launch(DeviceContext *ctx, ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, cudaStream_t st);
extern "C" int coli_cuda_matmul(ColiCudaTensor **tensor,
                                 float *y, const float *x,
                                 const void *weights, const float *scales,
                                 int fmt, int S, int I, int O, int device, int gs) {
    if (fault_injected()) return 0;
    /* fmt=4 carries [O, ceil(I/gs)] scales: without the group size the plain
     * upload truncates the buffer to O floats and quant_matmul divides by
     * gs==0. Callers must come through the gs>0 path (upload_g) or stay on
     * the CPU (#298, #334). */
    if (fmt == 4 && gs <= 0) return 0;
    if (S < 1) return 0;
    if (gs > 0) { if (!coli_cuda_tensor_upload_g(tensor, weights, scales, fmt, I, O, device, gs)) return 0; }
    else        { if (!coli_cuda_tensor_upload(tensor, weights, scales, fmt, I, O, device)) return 0; }
    ColiCudaTensor *t = *tensor;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return 0;
    size_t rb = row_bytes(fmt, I);
    size_t xb = (size_t)S * I * sizeof(float), yb = (size_t)S * O * sizeof(float);
    if (!reserve(&ctx->dx, &ctx->dx_cap, xb) || !reserve(&ctx->dy, &ctx->dy_cap, yb)) return 0;
    if (!cuda_ok(cudaMemcpy(ctx->dx, x, xb, cudaMemcpyHostToDevice), "input upload")) return 0;
    if (fmt >= 100) { if (!bd_tensor_gemv(ctx, t, ctx->dy, ctx->dx, S, 0)) return 0; }
    else if (!(fmt == 9 && t->fmt == 9 && bf16_gemm_launch(ctx, t, ctx->dy, ctx->dx, S, 0)))
        quant_matmul_launch(ctx->dy, ctx->dx, t->weights, t->scales, fmt, S, I, O, rb, t->gs, t->ng);
    if (!cuda_ok(cudaGetLastError(), "matmul launch") ||
        !cuda_ok(cudaMemcpy(y, ctx->dy, yb, cudaMemcpyDeviceToHost), "output download")) return 0;
    return 1;
}

/* coli_cuda_matmul_i8act (backend_cuda.h): the SYCL backend's exact int8 product (Qwen3.8's Q38_TRUNK_GPU_I8); here
 * 0, so an engine asking for it keeps the CPU path */
extern "C" int coli_cuda_matmul_i8act(ColiCudaTensor *tensor, float *y, const signed char *xq, const float *sx,
                                      int S, int I, int O) {
    (void)tensor; (void)y; (void)xq; (void)sx; (void)S; (void)I; (void)O;
    return 0;
}

/* coli_cuda_tuned_default (backend_cuda.h): the SYCL backend's per-architecture defaults; no table here, so every
 * switch keeps the code's own default */
extern "C" int coli_cuda_tuned_default(const char *knob, int generic) {
    (void)knob;
    return generic;
}

/* ---- a vision tower's attention (see backend_cuda.h) ---------------------- */
/* One thread a query of one head, the block's 128 queries sharing each tile of VA_KT keys and values
 * through shared memory; the softmax online, in float32, the keys in their order: the result does
 * not depend on the launch. qkv is [n][3][heads][D] (q, k, v of a row side by side, as the tower's
 * qkv matrix writes them), out [n][heads][D]. */
#define VA_KT 32
template <int D>
__global__ static void vis_attn_k(const float *__restrict__ qkv, float *__restrict__ out, int n, int heads, float scale) {
    __shared__ float ks[VA_KT][D], vs[VA_KT][D];
    const int h = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, H = heads * D;
    const size_t row = (size_t)3 * H;
    const bool live = i < n;
    float q[D], acc[D], m = -INFINITY, l = 0.f;
    for (int d = 0; d < D; d++) { q[d] = live ? qkv[(size_t)i * row + (size_t)h * D + d] * scale : 0.f; acc[d] = 0.f; }
    for (int j0 = 0; j0 < n; j0 += VA_KT) {
        const int tn = n - j0 < VA_KT ? n - j0 : VA_KT;
        for (int t = threadIdx.x; t < tn * D; t += blockDim.x) {
            const int jj = t / D, d = t % D;
            const float *r = qkv + (size_t)(j0 + jj) * row + (size_t)h * D + d;
            ks[jj][d] = r[H];
            vs[jj][d] = r[2 * H];
        }
        __syncthreads();
        if (live)
            for (int jj = 0; jj < tn; jj++) {
                float s = 0.f;
                for (int d = 0; d < D; d++) s = fmaf(q[d], ks[jj][d], s);
                if (s > m) {
                    const float c = expf(m - s);
                    l *= c;
                    for (int d = 0; d < D; d++) acc[d] *= c;
                    m = s;
                }
                const float p = expf(s - m);
                l += p;
                for (int d = 0; d < D; d++) acc[d] = fmaf(p, vs[jj][d], acc[d]);
            }
        __syncthreads();
    }
    if (live) {
        const float inv = 1.f / l;
        for (int d = 0; d < D; d++) out[(size_t)i * H + (size_t)h * D + d] = acc[d] * inv;
    }
}

/* Hy4-Flash's attention (coli_cuda_hy4_attention): block (h, s) is head h of row s, eight warps.
 * The absorbed query (q's nope part through the head's Q latent rows), each chosen KV row's score
 * (latent and rope parts), the softmax with the head's sink in its denominator, the attended
 * latent, and the head's output through its V rows. Weights are bf16 as the GGUF has them; every
 * sum is f32 and in a fixed order (the same bits for the same rows, whatever the batch). */
__device__ static inline float hy4_bf16(uint16_t b){ return __uint_as_float((uint32_t)b << 16); }

__global__ static void hy4_kv_scatter_kernel(float *kv, const float *rows, const int *slots, int nw, int KR){
    for (int i = blockIdx.x; i < nw; i += gridDim.x)
        for (int k = threadIdx.x; k < KR; k += blockDim.x) kv[(size_t)slots[i] * KR + k] = rows[(size_t)i * KR + k];
}

/* 1. The absorbed query of head h of row s: qa[s][h][0, K) = q's nope part through the head's Q
 * latent rows, qa[s][h][K, K+R) = q's rope part as it is: one vector to score a KV row with. */
__global__ static void hy4_absorb_kernel(float *qa, const float *q, const uint16_t *w, int H, int Q, int R, int V, int K){
    const int h = blockIdx.x, s = blockIdx.y, KR = K + R;
    const float *qh = q + ((size_t)s * H + h) * (Q + R);
    const uint16_t *wk = w + (size_t)h * (Q + V) * K;
    float *out = qa + ((size_t)s * H + h) * KR;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float a = 0.f;
        for (int d = 0; d < Q; d++) a += qh[d] * hy4_bf16(wk[(size_t)d * K + k]);
        out[k] = a;
    }
    for (int d = threadIdx.x; d < R; d += blockDim.x) out[K + d] = qh[Q + d];
}

/* 2. Scores: block (tile, s) reads its 16 chosen KV rows into shared memory once and scores them
 * for every head, a warp per (head, row), lanes along the row. */
#define HY4_TILE 16
__global__ static void hy4_score_kernel(float *sc, const float *qa, const int *idx, const int *offs,
        const float *kv, int H, int K, int R, int nmax, float scale){
    const int s = blockIdx.y, t0 = blockIdx.x * HY4_TILE, KR = K + R, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int n = offs[s + 1] - offs[s], nt = n - t0 < HY4_TILE ? n - t0 : HY4_TILE;
    if (nt <= 0) return;
    const int *rows = idx + offs[s] + t0;
    extern __shared__ float tile[];
    for (int i = threadIdx.x; i < nt * KR; i += blockDim.x) tile[i] = kv[(size_t)rows[i / KR] * KR + i % KR];
    __syncthreads();
    for (int p = warp; p < H * nt; p += nw) {
        const int h = p / nt, t = p % nt;
        const float *a = qa + ((size_t)s * H + h) * KR, *r = tile + (size_t)t * KR;
        float v = 0.f;
        for (int k = lane; k < KR; k += 32) v += a[k] * r[k];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (!lane) sc[((size_t)s * H + h) * nmax + t0 + t] = v * scale;
    }
}

/* 3. The softmax of head h of row s, its sink in the denominator: the scores become weights. */
__global__ static void hy4_softmax_kernel(float *sc, const int *offs, const float *sinks, int H, int nmax){
    const int h = blockIdx.x, s = blockIdx.y, n = offs[s + 1] - offs[s], lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float *p = sc + ((size_t)s * H + h) * nmax;
    __shared__ float red[32];
    float m = -3.402823466e+38F;
    for (int t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, p[t]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = sinks[h];
    for (int i = 0; i < nw; i++) m = fmaxf(m, red[i]);
    __syncthreads();
    float z = 0.f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) { const float e = expf(p[t] - m); p[t] = e; z += e; }
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (!lane) red[warp] = z;
    __syncthreads();
    z = expf(sinks[h] - m);
    for (int i = 0; i < nw; i++) z += red[i];
    const float inv = 1.f / z;
    for (int t = threadIdx.x; t < n; t += blockDim.x) p[t] *= inv;
}

/* 4. The attended latent, in parts of 256 chosen rows: block (64 columns, s, part) runs down its
 * part's rows once for every head, a thread per (column, 16 heads), so each KV row is read once a
 * 64 columns, not once a head; the parts land in part[z] and 4b adds them in order. A row's parts
 * depend on its own rows only, so its bits are the same whatever the batch. */
#define HY4_PART 256
__global__ static void hy4_latent_kernel(float *part, const float *sc, const int *idx, const int *offs,
        const float *kv, int S, int H, int K, int R, int nmax){
    const int s = blockIdx.y, z = blockIdx.z, k = blockIdx.x * 64 + (threadIdx.x & 63), hg = threadIdx.x >> 6, ng = blockDim.x >> 6, KR = K + R;
    const int n = offs[s + 1] - offs[s], t0 = z * HY4_PART, t1 = n < t0 + HY4_PART ? n : t0 + HY4_PART;
    if (t0 >= n || k >= K) return;
    const int *rows = idx + offs[s];
    float *out = part + (size_t)z * S * H * K;
    for (int h0 = hg * 16; h0 < H; h0 += ng * 16) {
        const int nh = H - h0 < 16 ? H - h0 : 16;
        float acc[16];
        for (int j = 0; j < 16; j++) acc[j] = 0.f;
        for (int t = t0; t < t1; t++) {
            const float v = kv[(size_t)rows[t] * KR + k];
            const float *p = sc + ((size_t)s * H + h0) * nmax + t;
            for (int j = 0; j < nh; j++) acc[j] += p[(size_t)j * nmax] * v;
        }
        for (int j = 0; j < nh; j++) out[((size_t)s * H + h0 + j) * K + k] = acc[j];
    }
}

/* 4b. A row's parts added in order: cl[s][h][k] = part[0] + part[1] + ... */
__global__ static void hy4_latent_sum_kernel(float *cl, const float *part, const int *offs, int S, int H, int K){
    const int s = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * K) return;
    const int n = offs[s + 1] - offs[s], nz = (n + HY4_PART - 1) / HY4_PART;
    const size_t at = (size_t)s * H * K + i;
    float a = part[at];
    for (int z = 1; z < nz; z++) a += part[(size_t)z * S * H * K + at];
    cl[at] = a;
}

/* 5. Head h of row s's output through its V rows, a warp per output. */
__global__ static void hy4_out_kernel(float *ctx, const float *cl, const uint16_t *w, int H, int Q, int V, int K){
    const int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint16_t *wv = w + (size_t)h * (Q + V) * K + (size_t)Q * K;
    const float *c = cl + ((size_t)s * H + h) * K;
    for (int v = warp; v < V; v += nw) {
        const uint16_t *row = wv + (size_t)v * K;
        float a = 0.f;
        for (int k = lane; k < K; k += 32) a += c[k] * hy4_bf16(row[k]);
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (!lane) ctx[((size_t)s * H + h) * V + v] = a;
    }
}

extern "C" int coli_cuda_hy4_attention(int device, float *ctx, const float *q, int S,
                                       const float *new_rows, const int *new_slots, int nw,
                                       const int *idx, const int *offs, const void *w_dev,
                                       float *kv_dev, const float *sinks_dev, int H, int Q, int R,
                                       int V, int K, float scale){
    if (fault_injected()) return 0;
    if (!ctx || !q || !offs || !w_dev || !kv_dev || !sinks_dev || S < 1 || H < 1 || Q < 1 || R < 0 ||
        V < 1 || K < 1 || K > 1024 || nw < 0 || (nw && (!new_rows || !new_slots))) return 0;
    int nmax = 0;
    for (int s = 0; s < S; s++) {
        const int n = offs[s + 1] - offs[s];
        if (n < 1 || n > 4096 || offs[s] < 0) return 0;
        if (n > nmax) nmax = n;
    }
    if (!idx) return 0;
    DeviceContext *dc = find_ctx(device); if (!select_ctx(dc)) return 0;
    const int KR = K + R, total = offs[S];
    if (KR * HY4_TILE * (int)sizeof(float) > 48 * 1024) return 0;
    const size_t qb = (size_t)S * H * (Q + R) * sizeof(float), cb = (size_t)S * H * V * sizeof(float);
    const size_t ib = ((size_t)total + S + 1 + nw) * sizeof(int), rb = (size_t)nw * KR * sizeof(float);
    /* the scratch on the card: q (aq), its absorbed form and the scores and latents (ar, after the
     * new KV rows), the rows and offsets (al), the output (ac) */
    const int nz = (nmax + HY4_PART - 1) / HY4_PART;
    const size_t nb = (size_t)nw * KR, ab = (size_t)S * H * KR, sb = (size_t)S * H * nmax, lb = (size_t)S * H * K;
    if (!reserve(&dc->aq, &dc->aq_cap, qb) || !reserve(&dc->al, &dc->al_cap, ib) || !reserve(&dc->ac, &dc->ac_cap, cb) ||
        !reserve(&dc->ar, &dc->ar_cap, (nb + ab + sb + lb + (size_t)nz * lb) * sizeof(float))) return 0;
    float *d_rows = dc->ar, *d_qa = d_rows + nb, *d_sc = d_qa + ab, *d_cl = d_sc + sb, *d_part = d_cl + lb;
    int *d_idx = (int *)dc->al, *d_offs = d_idx + total, *d_slots = d_offs + S + 1;
    (void)rb;
    if (nw && (!cuda_ok(cudaMemcpyAsync(d_rows, new_rows, nb * sizeof(float), cudaMemcpyHostToDevice, dc->stream), "hy4 attention kv rows") ||
               !cuda_ok(cudaMemcpyAsync(d_slots, new_slots, (size_t)nw * sizeof(int), cudaMemcpyHostToDevice, dc->stream), "hy4 attention kv slots"))) return 0;
    if (!cuda_ok(cudaMemcpyAsync(dc->aq, q, qb, cudaMemcpyHostToDevice, dc->stream), "hy4 attention q") ||
        !cuda_ok(cudaMemcpyAsync(d_idx, idx, (size_t)total * sizeof(int), cudaMemcpyHostToDevice, dc->stream), "hy4 attention rows") ||
        !cuda_ok(cudaMemcpyAsync(d_offs, offs, (size_t)(S + 1) * sizeof(int), cudaMemcpyHostToDevice, dc->stream), "hy4 attention offsets")) return 0;
    if (nw) hy4_kv_scatter_kernel<<<nw < 64 ? nw : 64, 256, 0, dc->stream>>>(kv_dev, d_rows, d_slots, nw, KR);
    const uint16_t *w = (const uint16_t *)w_dev;
    hy4_absorb_kernel<<<dim3(H, S), 256, 0, dc->stream>>>(d_qa, dc->aq, w, H, Q, R, V, K);
    hy4_score_kernel<<<dim3((nmax + HY4_TILE - 1) / HY4_TILE, S), 256, (size_t)HY4_TILE * KR * sizeof(float), dc->stream>>>(
        d_sc, d_qa, d_idx, d_offs, kv_dev, H, K, R, nmax, scale);
    hy4_softmax_kernel<<<dim3(H, S), 256, 0, dc->stream>>>(d_sc, d_offs, sinks_dev, H, nmax);
    hy4_latent_kernel<<<dim3((K + 63) / 64, S, nz), 256, 0, dc->stream>>>(d_part, d_sc, d_idx, d_offs, kv_dev, S, H, K, R, nmax);
    hy4_latent_sum_kernel<<<dim3((H * K + 255) / 256, S), 256, 0, dc->stream>>>(d_cl, d_part, d_offs, S, H, K);
    hy4_out_kernel<<<dim3(H, S), 256, 0, dc->stream>>>(dc->ac, d_cl, w, H, Q, V, K);
    if (!cuda_ok(cudaGetLastError(), "hy4 attention launch") ||
        !cuda_ok(cudaMemcpyAsync(ctx, dc->ac, cb, cudaMemcpyDeviceToHost, dc->stream), "hy4 attention ctx") ||
        !cuda_ok(cudaStreamSynchronize(dc->stream), "hy4 attention sync")) return 0;
    return 1;
}

extern "C" int coli_cuda_vision_attention(int device, float *out, const float *qkv, int n, int heads, int D, float scale) {
    if (fault_injected()) return 0;
    if (n < 1 || heads < 1 || !out || !qkv) return 0;
    if (D != 64 && D != 72 && D != 80 && D != 96 && D != 128) return 0;   /* another head width: the CPU's */
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    const size_t xb = (size_t)n * 3 * heads * D * sizeof(float), yb = (size_t)n * heads * D * sizeof(float);
    if (!reserve(&ctx->dx, &ctx->dx_cap, xb) || !reserve(&ctx->dy, &ctx->dy_cap, yb)) return 0;
    if (!cuda_ok(cudaMemcpy(ctx->dx, qkv, xb, cudaMemcpyHostToDevice), "vision qkv upload")) return 0;
    dim3 grid((unsigned)((n + 127) / 128), (unsigned)heads);
    switch (D) {
    case 64: coli_launch(vis_attn_k<64>, grid, 128, 0, 0, (const float *)ctx->dx, ctx->dy, n, heads, scale); break;
    case 72: coli_launch(vis_attn_k<72>, grid, 128, 0, 0, (const float *)ctx->dx, ctx->dy, n, heads, scale); break;
    case 80: coli_launch(vis_attn_k<80>, grid, 128, 0, 0, (const float *)ctx->dx, ctx->dy, n, heads, scale); break;
    case 96: coli_launch(vis_attn_k<96>, grid, 128, 0, 0, (const float *)ctx->dx, ctx->dy, n, heads, scale); break;
    default: coli_launch(vis_attn_k<128>, grid, 128, 0, 0, (const float *)ctx->dx, ctx->dy, n, heads, scale); break;
    }
    if (!cuda_ok(cudaGetLastError(), "vision attention launch") ||
        !cuda_ok(cudaMemcpy(out, ctx->dy, yb, cudaMemcpyDeviceToHost), "vision attention download")) return 0;
    return 1;
}

/* ---- gated delta layer on the device (see backend_cuda.h) ---------------- */
#define DN_MAX_HEADS 64
struct DnGates { float egh[DN_MAX_HEADS]; float beta[DN_MAX_HEADS]; };
struct ColiCudaDn {
    int device, vh, vk, kdim, vdim, conv_dim, convk, hidden;
    float eps; int gate_sigmoid;
    float *ring, *rec, *conv_w, *norm_w;              /* resident */
    float *x, *qkvz, *conv_out, *outr, *out;          /* scratch for one token */
};

/* one thread per channel: causal depthwise conv over the ring + this token,
 * SiLU, then the ring advances (drop oldest, append this token's value) */
__global__ void dn_conv_kernel(const float *__restrict__ qkv, float *__restrict__ ring,
                               const float *__restrict__ w, float *__restrict__ conv_out,
                               int conv_dim, int convk) {
    int cc = blockIdx.x * blockDim.x + threadIdx.x;
    if (cc >= conv_dim) return;
    const float *wc = w + (size_t)cc * convk;
    float *rg = ring + (size_t)cc * (convk - 1);
    float acc = 0.f;
    for (int kk = 0; kk < convk - 1; kk++) acc += wc[kk] * rg[kk];
    float cur = qkv[cc];
    acc += wc[convk - 1] * cur;
    conv_out[cc] = acc / (1.f + expf(-acc));
    for (int kk = 0; kk < convk - 2; kk++) rg[kk] = rg[kk + 1];
    rg[convk - 2] = cur;
}

__device__ static double dn_block_sum(double v, double *sh) {
    /* blockDim <= 1024; warp shuffle then one pass over warps */
    for (int o = 16; o > 0; o >>= 1) v += f8_shfl_down(v, o);   /* CUDA: __shfl_down_sync, HIP: __shfl_down (backend_gpu_compat) */
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    double r = 0.0;
    int nw = (blockDim.x + 31) >> 5;
    for (int i = 0; i < nw; i++) r += sh[i];
    return r;
}

/* one block per value head; thread t owns column t of the state (vdim) and
 * element t of q/k (kdim). Same arithmetic as the CPU deltanet(): norms in
 * double with eps inside the sqrt, S = S*egh + k delta^T with delta read from
 * the decayed state, out = q^T S over the updated state, then the gated
 * RMSNorm with silu(z). */
__global__ void __launch_bounds__(256) dn_head_kernel(const float *__restrict__ conv_out, const float *__restrict__ z,
                               float *__restrict__ S, float *__restrict__ outr,
                               const float *__restrict__ normw, DnGates g,
                               int rep, int kdim, int vdim, int key_dim_tot, float scale, float eps, int gate_sigmoid) {
    __shared__ float q[256], k[256], delta[256];
    __shared__ double red[32];
    int h = blockIdx.x, t = threadIdx.x;
    int kh = h / rep;
    const float *qs = conv_out + (size_t)kh * kdim;
    const float *ks = conv_out + key_dim_tot + (size_t)kh * kdim;
    const float *vs = conv_out + 2 * (size_t)key_dim_tot + (size_t)h * vdim;
    float qv = t < kdim ? qs[t] : 0.f, kv_ = t < kdim ? ks[t] : 0.f;
    double sq = dn_block_sum((double)qv * qv, red);
    double sk = dn_block_sum((double)kv_ * kv_, red);
    double nq = sqrt(sq + 1e-6), nk = sqrt(sk + 1e-6);
    if (t < kdim) { q[t] = (float)((double)qv / nq * scale); k[t] = (float)((double)kv_ / nk); }
    __syncthreads();
    float egh = g.egh[h], beta = g.beta[h];
    float *Sh = S + (size_t)h * kdim * vdim;
    float o = 0.f;
    if (t < vdim) {
        float kvsum = 0.f;
        for (int kk = 0; kk < kdim; kk++) kvsum += k[kk] * (Sh[(size_t)kk * vdim + t] * egh);
        delta[t] = (vs[t] - kvsum) * beta;
        for (int kk = 0; kk < kdim; kk++) {
            float s = Sh[(size_t)kk * vdim + t] * egh + k[kk] * delta[t];
            Sh[(size_t)kk * vdim + t] = s;
            o += q[kk] * s;
        }
    }
    double ms = dn_block_sum((double)o * o, red);
    if (t < vdim) {
        float r = 1.f / sqrtf((float)(ms / vdim) + eps);
        float zz = z[(size_t)h * vdim + t];
        float gate = gate_sigmoid ? 1.f / (1.f + expf(-zz)) : zz / (1.f + expf(-zz));
        outr[(size_t)h * vdim + t] = (o * r * normw[t]) * gate;
    }
}

extern "C" ColiCudaDn *coli_cuda_dn_create(int device, int vh, int vk, int kdim, int vdim,
                            int conv_dim, int convk, int hidden,
                            const float *conv_w, const float *norm_w, float eps, int gate_sigmoid) {
    if (vh < 1 || vh > DN_MAX_HEADS || vk < 1 || vh % vk || kdim < 1 || kdim > 256 || vdim < 1 || vdim > 256 ||
        convk < 2 || conv_dim != 2 * vk * kdim + vh * vdim || hidden < 1 || !conv_w || !norm_w) return NULL;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return NULL;
    ColiCudaDn *d = static_cast<ColiCudaDn *>(std::calloc(1, sizeof(*d)));
    if (!d) return NULL;
    d->device = device; d->vh = vh; d->vk = vk; d->kdim = kdim; d->vdim = vdim;
    d->conv_dim = conv_dim; d->convk = convk; d->hidden = hidden; d->eps = eps; d->gate_sigmoid = gate_sigmoid ? 1 : 0;
    size_t ring_b = (size_t)conv_dim * (convk - 1) * sizeof(float), rec_b = (size_t)vh * kdim * vdim * sizeof(float);
    size_t proj = (size_t)conv_dim + (size_t)vh * vdim;
    int ok = cuda_ok(cudaMalloc(&d->ring, ring_b), "dn ring") && cuda_ok(cudaMalloc(&d->rec, rec_b), "dn state") &&
             cuda_ok(cudaMalloc(&d->conv_w, (size_t)conv_dim * convk * sizeof(float)), "dn conv weights") &&
             cuda_ok(cudaMalloc(&d->norm_w, (size_t)vdim * sizeof(float)), "dn norm weights") &&
             cuda_ok(cudaMalloc(&d->x, (size_t)hidden * sizeof(float)), "dn x") &&
             cuda_ok(cudaMalloc(&d->qkvz, proj * sizeof(float)), "dn qkvz") &&
             cuda_ok(cudaMalloc(&d->conv_out, (size_t)conv_dim * sizeof(float)), "dn conv out") &&
             cuda_ok(cudaMalloc(&d->outr, (size_t)vh * vdim * sizeof(float)), "dn outr") &&
             cuda_ok(cudaMalloc(&d->out, (size_t)hidden * sizeof(float)), "dn out") &&
             cuda_ok(cudaMemcpy(d->conv_w, conv_w, (size_t)conv_dim * convk * sizeof(float), cudaMemcpyHostToDevice), "dn conv upload") &&
             cuda_ok(cudaMemcpy(d->norm_w, norm_w, (size_t)vdim * sizeof(float), cudaMemcpyHostToDevice), "dn norm upload") &&
             cuda_ok(cudaMemset(d->ring, 0, ring_b), "dn ring zero") && cuda_ok(cudaMemset(d->rec, 0, rec_b), "dn state zero");
    if (!ok) { coli_cuda_dn_free(d); return NULL; }
    if (coli_ledger::on()) {
        const std::string n = coli_ledger::name("deltanet");
        coli_ledger::add(d->ring, ring_b, "cache", n + ".conv_state", {conv_dim, convk - 1}, "float32");
        coli_ledger::add(d->rec, rec_b, "cache", n + ".recurrent_state", {vh, kdim, vdim}, "float32");
        coli_ledger::add(d->conv_w, (size_t)conv_dim * convk * sizeof(float), "weight", n + ".conv1d", {conv_dim, convk}, "float32");
        coli_ledger::add(d->norm_w, (size_t)vdim * sizeof(float), "weight", n + ".norm", {vdim}, "float32");
    }
    return d;
}
extern "C" void coli_cuda_dn_free(ColiCudaDn *d) {
    if (!d) return;
    DeviceContext *ctx = find_ctx(d->device);
    if (ctx) select_ctx(ctx);
    float *bufs[] = { d->ring, d->rec, d->conv_w, d->norm_w, d->x, d->qkvz, d->conv_out, d->outr, d->out };
    for (float *b : bufs) if (b) cudaFree(b);
    std::free(d);
}
extern "C" int coli_cuda_dn_set_state(ColiCudaDn *d, const float *ring, const float *rec) {
    if (!d) return 0;
    if (!select_ctx(find_ctx(d->device))) return 0;
    size_t ring_b = (size_t)d->conv_dim * (d->convk - 1) * sizeof(float), rec_b = (size_t)d->vh * d->kdim * d->vdim * sizeof(float);
    int ok = ring ? cuda_ok(cudaMemcpy(d->ring, ring, ring_b, cudaMemcpyHostToDevice), "dn ring set")
                  : cuda_ok(cudaMemset(d->ring, 0, ring_b), "dn ring zero");
    ok = ok && (rec ? cuda_ok(cudaMemcpy(d->rec, rec, rec_b, cudaMemcpyHostToDevice), "dn state set")
                    : cuda_ok(cudaMemset(d->rec, 0, rec_b), "dn state zero"));
    return ok;
}
extern "C" int coli_cuda_dn_get_state(ColiCudaDn *d, float *ring, float *rec) {
    if (!d || !ring || !rec) return 0;
    if (!select_ctx(find_ctx(d->device))) return 0;
    size_t ring_b = (size_t)d->conv_dim * (d->convk - 1) * sizeof(float), rec_b = (size_t)d->vh * d->kdim * d->vdim * sizeof(float);
    return cuda_ok(cudaMemcpy(ring, d->ring, ring_b, cudaMemcpyDeviceToHost), "dn ring get") &&
           cuda_ok(cudaMemcpy(rec, d->rec, rec_b, cudaMemcpyDeviceToHost), "dn state get");
}
extern "C" int coli_cuda_dn_step(ColiCudaDn *d, ColiCudaTensor *proj, ColiCudaTensor *projz, ColiCudaTensor *outp,
                            const float *x, float *out, const float *egh, const float *beta) {
    if (fault_injected()) return 0;
    if (!d || !proj || !outp || !x || !out || !egh || !beta) return 0;
    size_t proj_dim = (size_t)d->conv_dim + (size_t)d->vh * d->vdim, value_dim = (size_t)d->vh * d->vdim;
    size_t want_o = projz ? (size_t)d->conv_dim : proj_dim;
    if (proj->fmt != 1 || proj->I != d->hidden || (size_t)proj->O != want_o || proj->device != d->device ||
        outp->fmt != 1 || (size_t)outp->I != value_dim || outp->O != d->hidden || outp->device != d->device) return 0;
    if (projz && (projz->fmt != 1 || projz->I != d->hidden || (size_t)projz->O != value_dim || projz->device != d->device)) return 0;
    if (!select_ctx(find_ctx(d->device))) return 0;
    DnGates g;
    for (int h = 0; h < d->vh; h++) { g.egh[h] = egh[h]; g.beta[h] = beta[h]; }
    if (!cuda_ok(cudaMemcpy(d->x, x, (size_t)d->hidden * sizeof(float), cudaMemcpyHostToDevice), "dn x upload")) return 0;
    quant_matmul_launch(d->qkvz, d->x, proj->weights, proj->scales, 1, 1, d->hidden, (int)want_o,
                        row_bytes(1, d->hidden), proj->gs, proj->ng);
    if (projz)
        quant_matmul_launch(d->qkvz + d->conv_dim, d->x, projz->weights, projz->scales, 1, 1, d->hidden, (int)value_dim,
                            row_bytes(1, d->hidden), projz->gs, projz->ng);
    dn_conv_kernel<<<(unsigned)((d->conv_dim + 255) / 256), 256>>>(d->qkvz, d->ring, d->conv_w, d->conv_out, d->conv_dim, d->convk);
    int threads = d->kdim > d->vdim ? d->kdim : d->vdim;
    threads = ((threads + 31) / 32) * 32;
    dn_head_kernel<<<(unsigned)d->vh, threads>>>(d->conv_out, d->qkvz + d->conv_dim, d->rec, d->outr, d->norm_w, g,
                                                 d->vh / d->vk, d->kdim, d->vdim, d->vk * d->kdim,
                                                 1.f / sqrtf((float)d->kdim), d->eps, d->gate_sigmoid);
    quant_matmul_launch(d->out, d->outr, outp->weights, outp->scales, 1, 1, (int)value_dim, d->hidden,
                        row_bytes(1, (int)value_dim), outp->gs, outp->ng);
    return cuda_ok(cudaGetLastError(), "dn step launch") &&
           cuda_ok(cudaMemcpy(out, d->out, (size_t)d->hidden * sizeof(float), cudaMemcpyDeviceToHost), "dn out download");
}

/* MXFP4 matmul, stateless. Separate from coli_cuda_matmul on purpose: that one
 * takes scales as const float* and caches an uploaded tensor, while MXFP4
 * scales are ue8m0 BYTES -- passing them through the float* parameter would
 * compile and silently reinterpret the buffer. Kimi K3's routed experts stream
 * (a fill-once tier at decode), so there is nothing to cache here anyway; the
 * weights go up with the call.
 *
 * Returns 0 and leaves y untouched on any failure, which is the contract the
 * engine's GPU paths already use to fall back to CPU. */
extern "C" int coli_cuda_matmul_mxfp4(float *y, const float *x,
                                      const uint8_t *q4, const uint8_t *e8s,
                                      int S, int I, int O) {
    if (fault_injected()) return 0;
    if (S < 1 || I < 1 || O < 1 || !y || !x || !q4 || !e8s) return 0;
    DeviceContext *ctx = find_ctx(0);
    if (!select_ctx(ctx)) return 0;

    size_t rb = (size_t)(I + 1) / 2, ng = (size_t)(I + 31) / 32;
    size_t wb = (size_t)O * rb, sb = (size_t)O * ng;
    size_t xb = (size_t)S * I * sizeof(float), yb = (size_t)S * O * sizeof(float);

    if (!reserve_bytes(&ctx->mxfp4_weights, &ctx->mxfp4_weights_cap, wb) ||
        !reserve_bytes(&ctx->mxfp4_scales, &ctx->mxfp4_scales_cap, sb)) return 0;
    uint8_t *dw = static_cast<uint8_t *>(ctx->mxfp4_weights);
    uint8_t *ds = static_cast<uint8_t *>(ctx->mxfp4_scales);

    int ok = reserve(&ctx->x, &ctx->x_cap, xb) && reserve(&ctx->y, &ctx->y_cap, yb) &&
             cuda_ok(cudaMemcpy(dw, q4, wb, cudaMemcpyHostToDevice), "mxfp4 weight upload") &&
             cuda_ok(cudaMemcpy(ds, e8s, sb, cudaMemcpyHostToDevice), "mxfp4 scale upload") &&
             cuda_ok(cudaMemcpy(ctx->x, x, xb, cudaMemcpyHostToDevice), "mxfp4 input upload");
    if (ok) {
        dim3 grid((unsigned)O, (unsigned)S);
        coli_launch(quant_matmul, grid, 256, 0, 0, ctx->y, ctx->x, dw, reinterpret_cast<const float *>(ds),
                                    7, S, I, O, rb, 32, (int)ng);
        ok = cuda_ok(cudaGetLastError(), "mxfp4 launch") &&
             cuda_ok(cudaMemcpy(y, ctx->y, yb, cudaMemcpyDeviceToHost), "mxfp4 output download");
    }
    return ok;
}

/* Reuse one weight/scale staging allocation across the three projections.
 * Default-stream copies are ordered after the previous projection's reads. */
static int mxfp4_project(float *y, const float *x, uint8_t *dw, uint8_t *ds,
        const uint8_t *w, const uint8_t *sc, int S, int I, int O) {
    size_t rb = ((size_t)I + 1) / 2, ng = ((size_t)I + 31) / 32;
    if (!cuda_ok(cudaMemcpy(dw, w, (size_t)O * rb, cudaMemcpyHostToDevice), "expert weight upload") ||
        !cuda_ok(cudaMemcpy(ds, sc, (size_t)O * ng, cudaMemcpyHostToDevice), "expert scale upload")) return 0;
    coli_launch(quant_matmul, dim3(O, S), 256, 0, 0, y, x, dw, reinterpret_cast<const float *>(ds),
                                    7, S, I, O, rb, 32, (int)ng);
    return cuda_ok(cudaGetLastError(), "MXFP4 expert projection");
}

extern "C" int coli_cuda_expert_mxfp4(float *y, const float *x,
        const unsigned char *gate_w, const unsigned char *gate_s,
        const unsigned char *up_w, const unsigned char *up_s,
        const unsigned char *down_w, const unsigned char *down_s,
        int S, int D, int I, float b1, float b2) {
    if (fault_injected() || !x || !y || !gate_w || !gate_s || !up_w || !up_s ||
        !down_w || !down_s || S < 1 || S > 65535 || D < 1 || I < 1 ||
        !(b1 > 0.f) || !(b2 > 0.f) || !std::isfinite(b1) || !std::isfinite(b2)) return 0;
    DeviceContext *ctx = find_ctx(0);
    if (!select_ctx(ctx)) return 0;
    size_t xb = (size_t)S * D * sizeof(float), ib = (size_t)S * I * sizeof(float);
    if (!reserve(&ctx->x, &ctx->x_cap, xb) || !reserve(&ctx->y, &ctx->y_cap, xb) ||
        !reserve(&ctx->gate, &ctx->gate_cap, ib) || !reserve(&ctx->up, &ctx->up_cap, ib)) return 0;
    size_t gw = (size_t)I * (((size_t)D + 1) / 2), dwb = (size_t)D * (((size_t)I + 1) / 2);
    size_t gs = (size_t)I * (((size_t)D + 31) / 32), dsb = (size_t)D * (((size_t)I + 31) / 32);
    /* Grow to the largest projection seen, then reuse across routed experts.
     * Slot identity is irrelevant: every call refreshes all weight bytes. */
    if (!reserve_bytes(&ctx->mxfp4_expert_weights, &ctx->mxfp4_expert_weights_cap, gw > dwb ? gw : dwb) ||
        !reserve_bytes(&ctx->mxfp4_expert_scales, &ctx->mxfp4_expert_scales_cap, gs > dsb ? gs : dsb)) return 0;
    uint8_t *dw = static_cast<uint8_t *>(ctx->mxfp4_expert_weights);
    uint8_t *ds = static_cast<uint8_t *>(ctx->mxfp4_expert_scales);
    int ok = cuda_ok(cudaMemcpy(ctx->x, x, xb, cudaMemcpyHostToDevice), "expert input upload") &&
        mxfp4_project(ctx->gate, ctx->x, dw, ds, gate_w, gate_s, S, D, I) &&
        mxfp4_project(ctx->up, ctx->x, dw, ds, up_w, up_s, S, D, I);
    if (ok) {
        size_t n = (size_t)S * I;
        situ_mul<<<(unsigned)((n + 255) / 256), 256>>>(ctx->gate, ctx->up, n, b1, b2);
        ok = cuda_ok(cudaGetLastError(), "SiTU-GLU launch") &&
            mxfp4_project(ctx->y, ctx->gate, dw, ds, down_w, down_s, S, I, D) &&
            cuda_ok(cudaMemcpy(y, ctx->y, xb, cudaMemcpyDeviceToHost), "expert output download");
    }
    return ok;
}

extern "C" int coli_cuda_expert_mlp(ColiCudaTensor *gate, ColiCudaTensor *up,
                                      ColiCudaTensor *down, float *y,
                                      const float *x, int S) {
    if (fault_injected()) return 0;
    /* same reason as coli_cuda_matmul: fmt=4 without recorded group info would
     * misread the scales (and divide by gs==0 in the kernel). */
    if (gate && ((gate->fmt == 4 && gate->gs <= 0) ||
                 (up && up->fmt == 4 && up->gs <= 0) ||
                 (down && down->fmt == 4 && down->gs <= 0))) return 0;
    if ((gate && gate->fmt >= 100) || (up && up->fmt >= 100) || (down && down->fmt >= 100)) return 0;   /* the block formats: the chain's GEMVs only */
    if (!gate || !up || !down || !x || !y || S < 1 ||
        gate->device != up->device || gate->device != down->device ||
        gate->I != up->I || gate->O != up->O ||
        down->I != gate->O || down->O != gate->I) return 0;
    DeviceContext *ctx = find_ctx(gate->device);
    if (!select_ctx(ctx)) return 0;
    int D = gate->I, I = gate->O;
    size_t xb=(size_t)S*D*sizeof(float), ib=(size_t)S*I*sizeof(float);
    size_t yb=(size_t)S*D*sizeof(float);
    if (!reserve(&ctx->x,&ctx->x_cap,xb) || !reserve(&ctx->y,&ctx->y_cap,yb) ||
        !reserve(&ctx->gate,&ctx->gate_cap,ib) || !reserve(&ctx->up,&ctx->up_cap,ib)) return 0;
    if (!cuda_ok(cudaMemcpy(ctx->x,x,xb,cudaMemcpyHostToDevice),"expert input upload")) return 0;
    quant_matmul_launch(ctx->gate,ctx->x,gate->weights,gate->scales,
        gate->fmt,S,D,I,row_bytes(gate->fmt,D),gate->gs,gate->ng);
    quant_matmul_launch(ctx->up,ctx->x,up->weights,up->scales,
        up->fmt,S,D,I,row_bytes(up->fmt,D),up->gs,up->ng);
    size_t n=(size_t)S*I;
    silu_mul<<<(unsigned)((n+255)/256),256>>>(ctx->gate,ctx->up,n);
    /* fmt=6: the down projection stores W@Q, so its input needs Q^T applied. This
     * one is per-expert (the silu product is not shared), unlike the gate/up input
     * rotation, which the caller does once per layer -- same split as moe(). */
    if (down->fmt == 6 && !e8_rot_rows_dev(ctx->gate, S, I, 0)) return 0;
    quant_matmul_launch(ctx->y,ctx->gate,down->weights,down->scales,
        down->fmt,S,I,D,row_bytes(down->fmt,I),down->gs,down->ng);
    if (!cuda_ok(cudaGetLastError(),"expert MLP launch") ||
        !cuda_ok(cudaMemcpy(y,ctx->y,yb,cudaMemcpyDeviceToHost),"expert output download")) return 0;
    return 1;
}

extern "C" int coli_cuda_shared_mlp_w4a16(ColiCudaTensor *gate,ColiCudaTensor *up,
        ColiCudaTensor *down,float *y,const float *x,int S){
    if (fault_injected()) return 0;
    if(!gate||!up||!down||!x||!y||S<1||gate->fmt!=2||up->fmt!=2||down->fmt!=2||
       gate->device!=up->device||gate->device!=down->device||gate->I!=up->I||
       gate->O!=up->O||down->I!=gate->O||down->O!=gate->I)return 0;
    DeviceContext *ctx=find_ctx(gate->device);if(!select_ctx(ctx)||!COLI_GPU_HAS_WMMA||ctx->compute_major<7)return 0;
    int D=gate->I,I=gate->O;size_t xb=(size_t)S*D*sizeof(float),ib=(size_t)S*I*sizeof(float);
    if(!reserve(&ctx->x,&ctx->x_cap,xb)||!reserve(&ctx->gate,&ctx->gate_cap,ib)||
       !reserve(&ctx->up,&ctx->up_cap,ib)||!reserve(&ctx->y,&ctx->y_cap,xb)||
       !reserve_pinned(&ctx->host_x,&ctx->host_x_cap,xb)||
       !reserve_pinned(&ctx->host_y,&ctx->host_y_cap,xb))return 0;
    std::memcpy(ctx->host_x,x,xb);
    if(!cuda_ok(cudaMemcpyAsync(ctx->x,ctx->host_x,xb,cudaMemcpyHostToDevice,ctx->stream),
                               "shared w4a16 input upload"))return 0;
    dim3 hidden((unsigned)((I+63)/64),(unsigned)((S+15)/16));
    dim3 output((unsigned)((D+63)/64),(unsigned)((S+15)/16));
    w4a16_gate_up<<<hidden,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,
        (const uint8_t*)gate->weights,(const uint8_t*)up->weights,gate->scales,up->scales,S,D,I);
    silu_mul<<<(unsigned)(((size_t)S*I+255)/256),256,0,ctx->stream>>>(ctx->gate,ctx->up,(size_t)S*I);
    w4a16_matmul<<<output,128,0,ctx->stream>>>(ctx->y,ctx->gate,(const uint8_t*)down->weights,down->scales,S,I,D);
    if(!cuda_ok(cudaGetLastError(),"shared w4a16 launch")||
       !cuda_ok(cudaMemcpyAsync(ctx->host_y,ctx->y,xb,cudaMemcpyDeviceToHost,ctx->stream),
                               "shared w4a16 output download")||
       !cuda_ok(cudaStreamSynchronize(ctx->stream),"shared w4a16 synchronize"))return 0;
    std::memcpy(y,ctx->host_y,xb);
    return 1;
}

/* Single launch site for the fmt=8 group kernels, shared by the sync and the
 * issue/take dispatches so both stay one-line call sites (rebase-tolerant
 * against #935's e8_group_launch refactor of the adjacent branch).
 * COLI_CUDA_F8_WARP (docs/ENVIRONMENT.md, parsed by f8_warp_mode): 1 = warp
 * kernels (the CUDA default; HIP defaults to 0), 0 = the original per-(o,s)
 * kernels (field escape hatch, dense path included via quant_matmul_launch),
 * 2 = warp kernels decoding through cuda_fp8.h — a real cvt instruction only
 * on sm_89+, the header's bit-manip emulation below that, and plain =1
 * behavior where cuda_fp8.h is absent (HIP); experimental until the
 * 256-value sweep certifies it bit-identical on the target silicon. */
static void f8_group_launch(DeviceContext *ctx,GroupDesc *dev,int I,int D,
                            int max_rows,int count,const GroupDesc *host){
    if(f8_tc_take(ctx,host,count,I,D,max_rows)){   /* COLI_CUDA_F8_TC: the tensor cores' tiles */
        const unsigned rz=(unsigned)((max_rows+F8TC_R-1)/F8TC_R);
        grouped_f8_tc<1><<<dim3((unsigned)((I+F8TC_O-1)/F8TC_O),(unsigned)count,rz),128,0,ctx->stream>>>(ctx->gate,ctx->x,dev,D,I);
        grouped_f8_tc<0><<<dim3((unsigned)((D+F8TC_O-1)/F8TC_O),(unsigned)count,rz),128,0,ctx->stream>>>(ctx->y,ctx->gate,dev,I,D);
        return;
    }
    int mode=f8_warp_mode();
    if(mode){
        dim3 hg((unsigned)((I+7)/8),(unsigned)count),og((unsigned)((D+7)/8),(unsigned)count);
#if COLI_F8_HWCVT
        if(mode==2){
            grouped_hidden_f8w_dual<1><<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
            grouped_down_f8w<1><<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
            return;
        }
#endif
        grouped_hidden_f8w_dual<0><<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
        grouped_down_f8w<0><<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
        return;
    }
    dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count),og((unsigned)D,(unsigned)max_rows,(unsigned)count);
    grouped_hidden_f8_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
    grouped_down_f8<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
}

/* fmt=7 groups, the sync and the issue dispatch alike (silu fused in the dual) */
static void mx4_group_launch(DeviceContext *ctx,GroupDesc *dev,int I,int D,int count){
    dim3 hg((unsigned)((I+7)/8),(unsigned)count),og((unsigned)((D+7)/8),(unsigned)count);
    grouped_hidden_mx4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->x,dev,I,D);
    grouped_down_mx4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
}

/* The kernels the CUDA chain runs a decode step's routed experts on (coli_cuda_moe_async: a
 * block of output rows of one (row, slot) pair a launch, its input row in shared memory,
 * 16-byte weight loads), for a small group whose experts share one format: every row of the
 * group a pair of its own (S rows, K 1), the experts a table of their own. The grouped
 * kernels further down take a block of 256 threads per output row and a byte a thread a
 * step: GLM-5.2's eight int4-g64 experts of 6144 x 2048 took 1165 us a step on an RTX PRO
 * 4000 with the round trip, these 537 without it. The sync and the async group take it alike,
 * so their bits stay one path's. COLI_CUDA_GROUP_MOE=0 keeps the grouped kernels. */
extern "C" int coli_cuda_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream);
static int group_moe_ok(const GroupDesc *host, int count, int D, int I) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_GROUP_MOE"); on = !(e && *e == '0'); }
    if (!on || count < 1 || D < 32 || I < 32 || D % 32 || I % 32 || D > CC_MOE_DIM_MAX || I > CC_MOE_DIM_MAX) return 0;
    int f = host[0].gf, gs = host[0].ggs, fd = host[0].df;
    if (f >= 100) {   /* a GGUF's blocks: gate and up of one type, down of one, both with an integer step */
        if (fd < 100 || f >= 143 || fd >= 143 || !bdi_has(f - 100) || !bdi_has(fd - 100)) return 0;
        for (int c = 0; c < count; c++) if (host[c].gf != f || host[c].uf != f || host[c].df != fd) return 0;
        return 1;
    }
    if (!(f == 1 || f == 2 || (f == 4 && gs >= 16 && gs % 16 == 0))) return 0;
    for (int c = 0; c < count; c++)
        if (host[c].gf != f || host[c].uf != f || host[c].df != f ||
            (f == 4 && (host[c].ggs != gs || host[c].ugs != gs || host[c].dgs != gs))) return 0;
    return 1;
}
static uint64_t g_group_moe_calls;   /* groups group_moe_launch took (tests/test_grouped_g4_cuda.cu) */
/* the group's x already in ctx->x (its rows expert by expert); y into ctx->y the same way */
static int group_moe_launch(DeviceContext *ctx, int device, const GroupDesc *host, int count, const int *rows,
                            int total, int D, int I, int pin) {
    /* the table, then the rows' experts, then a weight of 1 a row: the chain's own sum of a
     * row's slots in rank order (K 1) puts each row's down output in its place, a prompt
     * chunk's from the tensor cores' sorted rows (more than CC_MOE_FRAME_ROWS rows) too */
    size_t tb = (size_t)count * sizeof(CcExpert), nb = tb + (size_t)total * (sizeof(int) + sizeof(float));
    if (!reserve_bytes(&ctx->moe_tab, &ctx->moe_tab_cap, nb) || !reserve_pinned(&ctx->moe_host, &ctx->moe_host_cap, nb) ||
        !reserve(&ctx->gate, &ctx->gate_cap, cc_moe_hid_floats(total, 1, D, I, pin ? 0 : count) * sizeof(float))) return 0;
    CcExpert *t = (CcExpert *)ctx->moe_host;
    int *ids = (int *)((char *)ctx->moe_host + tb);
    float *w1 = (float *)(ids + total);
    for (int c = 0, r = 0; c < count; c++) {
        t[c].g = host[c].g; t[c].u = host[c].u; t[c].d = host[c].d;
        t[c].gs = host[c].gs; t[c].us = host[c].us; t[c].ds = host[c].ds; t[c].planar = 0; t[c].host = 0;
        for (int k = 0; k < rows[c]; k++) { w1[r] = 1.f; ids[r++] = c; }
    }
    if (!cuda_ok(cudaMemcpyAsync(ctx->moe_tab, ctx->moe_host, nb, cudaMemcpyHostToDevice, ctx->stream), "expert group table")) return 0;
    CcMoe mp; std::memset(&mp, 0, sizeof mp);
    mp.S = total; mp.K = 1; mp.D = D; mp.I = I; mp.fmt = host[0].gf; mp.gs = host[0].gf == 4 ? host[0].ggs : 0;
    if (host[0].gf >= 100) mp.fmt_d = host[0].df;   /* a GGUF's down: its own type */
    /* pin (a speculation's verify, coli_cuda_expert_group_pinned): the warp kernels at any rows
     * (E 0), whose rows are a decode step's bits; else past CC_MOE_FRAME_ROWS the tensor cores */
    mp.parts = 3; mp.x_row = D; mp.i_row = 1; mp.w_row = 1; mp.y_row = D; mp.h_off = -1; mp.E = pin ? 0 : count;
    const int *dids = (const int *)((char *)ctx->moe_tab + tb);
    if (!coli_cuda_moe_async(device, (const CcExpert *)ctx->moe_tab, ctx->x, dids, (const float *)(dids + total),
                             ctx->gate, ctx->y, nullptr, &mp, (void *)ctx->stream)) return 0;
    g_group_moe_calls++;
    return 1;
}
static int expert_group_impl(ColiCudaTensor *const *gates,
                             ColiCudaTensor *const *ups,
                             ColiCudaTensor *const *downs,
                             const int *rows, int count,
                             float *y, const float *x,
                             int pin_small_batch) {
    if (fault_injected()) return 0;
    if (!gates || !ups || !downs || !rows || !x || !y || count < 1) return 0;
    ColiCudaTensor *first=gates[0];
    if (!first) return 0;
    int device=first->device,D=first->I,I=first->O,total=0,max_rows=0;
    GroupDesc host[64]; if(count>64) return 0;
    int all_s4=1,all_q4=1,any_g4=0,any_e8=0,all_e8=1,any_f8=0,all_f8=1,all_mx4=1;
    for(int c=0;c<count;c++){
        ColiCudaTensor *g=gates[c],*u=ups[c],*d=downs[c];
        if(!g||!u||!d||rows[c]<1||g->device!=device||u->device!=device||d->device!=device||
           g->I!=D||u->I!=D||g->O!=I||u->O!=I||d->I!=I||d->O!=D) return 0;
        host[c]={g->weights,u->weights,d->weights,g->scales,u->scales,d->scales,
                 g->fmt,u->fmt,d->fmt,rows[c],total,
                 g->gs,u->gs,d->gs};
        all_s4&=g->fmt==2&&u->fmt==2&&d->fmt==2;
        all_q4&=(g->fmt==2||g->fmt==4)&&(u->fmt==2||u->fmt==4)&&(d->fmt==2||d->fmt==4)&&
                !(g->gs&1)&&!(u->gs&1)&&!(d->gs&1);   /* even gs: a packed byte never straddles groups */
        any_g4|=g->fmt==4||u->fmt==4||d->fmt==4;
        any_e8|=g->fmt==6||u->fmt==6||d->fmt==6;
        all_e8&=g->fmt==6&&u->fmt==6&&d->fmt==6;
        any_f8|=g->fmt==8||u->fmt==8||d->fmt==8;
        all_f8&=g->fmt==8&&u->fmt==8&&d->fmt==8;
        all_mx4&=g->fmt==7&&u->fmt==7&&d->fmt==7;
        total+=rows[c]; if(rows[c]>max_rows) max_rows=rows[c];
    }
    /* Mixed E8/FP8 groups cannot use a homogeneous grouped kernel. */
    if((any_e8&&!all_e8)||(any_f8&&!all_f8)){
        int off=0;
        for(int c=0;c<count;c++){
            if(!coli_cuda_expert_mlp(gates[c],ups[c],downs[c],
                    y+(size_t)off*D,x+(size_t)off*D,rows[c])) return 0;
            off+=rows[c];
        }
        { std::lock_guard<std::mutex> lock(g_group_stats_mu);
          g_group_calls++; g_group_experts+=(uint64_t)count; g_group_rows+=(uint64_t)total; }
        return 1;
    }
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    if(!prepare_group_weights(ctx,gates,ups,downs,count,host)) return 0;
    size_t xb=(size_t)total*D*sizeof(float), ib=(size_t)total*I*sizeof(float);
    if(!reserve(&ctx->x,&ctx->x_cap,xb)||!reserve(&ctx->y,&ctx->y_cap,xb)||
       !reserve(&ctx->gate,&ctx->gate_cap,ib)||!reserve(&ctx->up,&ctx->up_cap,ib)||
       !reserve_bytes(&ctx->group_desc,&ctx->group_desc_cap,(size_t)count*sizeof(GroupDesc))) return 0;
    int async=!getenv("COLI_CUDA_ASYNC")||atoi(getenv("COLI_CUDA_ASYNC"));
    if(async&&(!reserve_pinned(&ctx->host_x,&ctx->host_x_cap,xb)||
               !reserve_pinned(&ctx->host_y,&ctx->host_y_cap,xb)))return 0;
    cudaError_t copy_desc=async?cudaMemcpyAsync(ctx->group_desc,host,(size_t)count*sizeof(GroupDesc),
                                                cudaMemcpyHostToDevice,ctx->stream)
                               :cudaMemcpy(ctx->group_desc,host,(size_t)count*sizeof(GroupDesc),cudaMemcpyHostToDevice);
    if(!cuda_ok(copy_desc,"expert group descriptors"))return 0;
    int profile=getenv("COLI_CUDA_PROFILE")&&atoi(getenv("COLI_CUDA_PROFILE"));
    cudaEvent_t ev[4]={};
    if(profile) for(int i=0;i<4;i++) if(!cuda_ok(cudaEventCreate(&ev[i]),"profile event")){
        for(int j=0;j<i;j++) cudaEventDestroy(ev[j]); profile=0; break; }   /* (#B8) don't leak the events already created */
    if(profile) cudaEventRecord(ev[0],ctx->stream);
    if(async)std::memcpy(ctx->host_x,x,xb);
    cudaError_t copy_x=async?cudaMemcpyAsync(ctx->x,ctx->host_x,xb,cudaMemcpyHostToDevice,ctx->stream)
                            :cudaMemcpy(ctx->x,x,xb,cudaMemcpyHostToDevice);
    if(!cuda_ok(copy_x,"expert group input upload")) return 0;
    if(profile) cudaEventRecord(ev[1],ctx->stream);
    GroupDesc *dev=(GroupDesc*)ctx->group_desc;
    int tc=getenv("COLI_CUDA_TC_INT4")&&atoi(getenv("COLI_CUDA_TC_INT4"));
    /* grouped_s4_wmma's body needs __CUDA_ARCH__>=750 AND the s4 fragment type:
     * on a build where either is missing (COLI_HIP_NO_WMMA, or rocWMMA, which
     * has no sub-byte precision and defines __CUDA_ARCH__ 700) the launch
     * succeeds with an EMPTY kernel and the output buffer silently keeps the
     * previous call's data (#1499). So the gate mirrors the body's own guard:
     * the s4 flag from backend_gpu_compat.h plus the device's compute
     * capability, not WMMA availability alone. */
    tc=tc&&!pin_small_batch&&COLI_GPU_HAS_WMMA&&COLI_GPU_HAS_S4_WMMA&&
       (ctx->compute_major*10+ctx->compute_minor>=75)&&
       all_s4&&D%32==0&&I%32==0&&D%8==0&&I%8==0;
    int tc_min=getenv("COLI_CUDA_TC_MIN_ROWS")?atoi(getenv("COLI_CUDA_TC_MIN_ROWS")):8;
    for(int c=0;c<count&&tc;c++)tc=rows[c]>=tc_min;
    if(all_e8){
        if(!e8_group_launch(ctx,dev,I,D,max_rows,count,total)) return 0;
    }else if(all_f8){
        /* fp8-e4m3 groups: silu fused in the dual epilogue, like the w4/g4 duals. */
        f8_group_launch(ctx,dev,I,D,max_rows,count,host);
    }else if(all_mx4){
        mx4_group_launch(ctx,dev,I,D,count);
    }else if(tc){
        size_t qb=(size_t)(total+7)*(size_t)(D>I?D:I)/2;
        if(!reserve_bytes((void**)&ctx->qx,&ctx->qx_cap,qb)||
           !reserve(&ctx->qscale,&ctx->qscale_cap,(size_t)(total+7)*sizeof(float)))return 0;
        cudaMemsetAsync(ctx->qx,0,qb,ctx->stream);
        quantize_s4_rows<<<total,256,0,ctx->stream>>>(ctx->qx,ctx->qscale,ctx->x,total,D);
        grouped_s4_wmma<<<dim3((unsigned)((I+63)/64),(unsigned)count),256,0,ctx->stream>>>(ctx->gate,ctx->qx,ctx->qscale,dev,D,I,0);
        grouped_s4_wmma<<<dim3((unsigned)((I+63)/64),(unsigned)count),256,0,ctx->stream>>>(ctx->up,ctx->qx,ctx->qscale,dev,D,I,1);
        silu_mul<<<(unsigned)(((size_t)total*I+255)/256),256,0,ctx->stream>>>(ctx->gate,ctx->up,(size_t)total*I);
        quantize_s4_rows<<<total,256,0,ctx->stream>>>(ctx->qx,ctx->qscale,ctx->gate,total,I);
        grouped_s4_wmma<<<dim3((unsigned)((D+63)/64),(unsigned)count),256,0,ctx->stream>>>(ctx->y,ctx->qx,ctx->qscale,dev,I,D,2);
    }else if(!pin_small_batch&&all_s4&&COLI_GPU_HAS_WMMA&&ctx->compute_major>=7&&getenv("COLI_CUDA_TC_W4A16")&&
             atoi(getenv("COLI_CUDA_TC_W4A16"))&&
             [&]{ int tc16_min=getenv("COLI_CUDA_TC_W4A16_MIN")?atoi(getenv("COLI_CUDA_TC_W4A16_MIN")):16;
                  for(int c=0;c<count;c++) if(rows[c]>=tc16_min) return 1;
                  return 0; }()){
        /* At least one expert has enough rows for a Tensor Core tile. Groups
         * where EVERY expert is below the threshold (decode: r=1) fall through
         * to the grouped-W4 path below — 3 launches for the whole group instead
         * of 4 per expert (#431: the launch flood measured at ~981 micro-kernels
         * per token came from decode riding this branch's per-expert fallback). */
        /* W4A16 Tensor Core per gruppo: attivazioni fp16 per tile (lossless al
         * contrario del path W4A4), un lancio per expert dentro lo stream —
         * l'overhead di lancio e' trascurabile rispetto ai GEMM. */
        int tc16_min=getenv("COLI_CUDA_TC_W4A16_MIN")?atoi(getenv("COLI_CUDA_TC_W4A16_MIN")):16;
        int off16=0;
        for(int c=0;c<count;c++){
            int r=rows[c];
            float *g16=ctx->gate+(size_t)off16*I,*u16=ctx->up+(size_t)off16*I;
            float *x16=ctx->x+(size_t)off16*D,*y16=ctx->y+(size_t)off16*D;
            if(r>=tc16_min){
                dim3 hg16((unsigned)((I+63)/64),(unsigned)((r+15)/16));
                dim3 og16((unsigned)((D+63)/64),(unsigned)((r+15)/16));
                w4a16_gate_up<<<hg16,256,0,ctx->stream>>>(g16,u16,x16,
                    (const uint8_t*)host[c].g,(const uint8_t*)host[c].u,host[c].gs,host[c].us,r,D,I);
                silu_mul<<<(unsigned)(((size_t)r*I+255)/256),256,0,ctx->stream>>>(g16,u16,(size_t)r*I);
                w4a16_matmul<<<og16,128,0,ctx->stream>>>(y16,g16,
                    (const uint8_t*)host[c].d,host[c].ds,r,I,D);
            }else{
                /* piccoli batch: tile TC quasi vuoti + overhead di lancio — il
                 * kernel naive per-elemento resta piu' veloce (misurato in decode) */
                coli_launch(quant_matmul, dim3((unsigned)I,(unsigned)r),256,0,ctx->stream, g16,x16,
                    host[c].g,host[c].gs,host[c].gf,r,D,I,row_bytes(host[c].gf,D),0,1);
                coli_launch(quant_matmul, dim3((unsigned)I,(unsigned)r),256,0,ctx->stream, u16,x16,
                    host[c].u,host[c].us,host[c].uf,r,D,I,row_bytes(host[c].uf,D),0,1);
                silu_mul<<<(unsigned)(((size_t)r*I+255)/256),256,0,ctx->stream>>>(g16,u16,(size_t)r*I);
                coli_launch(quant_matmul, dim3((unsigned)D,(unsigned)r),256,0,ctx->stream, y16,g16,
                    host[c].d,host[c].ds,host[c].df,r,I,D,row_bytes(host[c].df,I),0,1);
            }
            off16+=r;
        }
    }else if(group_moe_ok(host,count,D,I)){
        if(!group_moe_launch(ctx,device,host,count,rows,total,D,I,pin_small_batch))return 0;
    }else if(all_s4&&(!getenv("COLI_CUDA_W4_PACKED")||atoi(getenv("COLI_CUDA_W4_PACKED")))){
        dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count),og((unsigned)D,(unsigned)max_rows,(unsigned)count);
        int dual=!getenv("COLI_CUDA_DUAL_PROJ")||atoi(getenv("COLI_CUDA_DUAL_PROJ"));
        if(dual)grouped_hidden_w4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
        else{   /* non-dual path has no fused epilogue: silu stays a kernel here */
            grouped_hidden_w4<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->x,dev,I,D,0);
            grouped_hidden_w4<<<hg,256,0,ctx->stream>>>(ctx->up,ctx->x,dev,I,D,1);
            silu_mul<<<(unsigned)(((size_t)total*I+255)/256),256,0,ctx->stream>>>(ctx->gate,ctx->up,(size_t)total*I);
        }
        grouped_down_w4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    }else if(all_q4&&any_g4){
        /* grouped-int4 (fmt=4) present: per-group scales (#334). fmt=2 members
         * ride along as the ng=1 special case. silu fused in the dual epilogue. */
        dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count),og((unsigned)D,(unsigned)max_rows,(unsigned)count);
        grouped_hidden_g4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
        grouped_down_g4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    }else{
        /* generic path decodes fmt 0/1/2/3 only — refuse everything else rather
         * than whitelist known offenders: a fmt=4 group that slipped the gates
         * above (odd gs) must NOT be silently decoded as int2 (#334), and any
         * group/block-scaled format that gains CUDA tensors later (fmt=5, fmt=8)
         * carries scale geometry this kernel's epilogue does not apply.
         * STRICTER than weight_at's own admissible set on purpose: fmt=4 belongs
         * on the g4 path above, and returning 0 here keeps the CORRECT CPU
         * fallback, which is the outcome we want — weight_at's device-side
         * __trap backstop is for a launch that got past a gate like this one,
         * not a substitute for having the gate. */
        for(int c=0;c<count;c++)
            if(host[c].gf>3||host[c].uf>3||host[c].df>3) return 0;
        dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count),og((unsigned)D,(unsigned)max_rows,(unsigned)count);
        grouped_hidden<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->x,dev,I,D,0);
        grouped_hidden<<<hg,256,0,ctx->stream>>>(ctx->up,ctx->x,dev,I,D,1);
        silu_mul<<<(unsigned)(((size_t)total*I+255)/256),256,0,ctx->stream>>>(ctx->gate,ctx->up,(size_t)total*I);
        grouped_down<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    }
    if(profile) cudaEventRecord(ev[2],ctx->stream);
    if(!async&&!cuda_ok(cudaStreamSynchronize(ctx->stream),"expert group synchronize"))return 0;
    cudaError_t copy_y=async?cudaMemcpyAsync(ctx->host_y,ctx->y,xb,cudaMemcpyDeviceToHost,ctx->stream)
                            :cudaMemcpy(y,ctx->y,xb,cudaMemcpyDeviceToHost);
    if(!cuda_ok(cudaGetLastError(),"expert group launch")||!cuda_ok(copy_y,"expert group output download"))return 0;
    if(async){if(!cuda_ok(cudaStreamSynchronize(ctx->stream),"expert group synchronize"))return 0;
        std::memcpy(y,ctx->host_y,xb);}
    if(profile){
        cudaEventRecord(ev[3],ctx->stream); cudaEventSynchronize(ev[3]); float a=0,b=0,c=0;
        cudaEventElapsedTime(&a,ev[0],ev[1]); cudaEventElapsedTime(&b,ev[1],ev[2]);
        cudaEventElapsedTime(&c,ev[2],ev[3]);
        { std::lock_guard<std::mutex> lock(g_group_stats_mu);
          int index=(int)(ctx-g_ctx);
          g_group_h2d_ms+=a; g_group_kernel_ms+=b; g_group_d2h_ms+=c;
          g_device_group_h2d_ms[index]+=a;
          g_device_group_kernel_ms[index]+=b;
          g_device_group_d2h_ms[index]+=c; }
        for(int i=0;i<4;i++) cudaEventDestroy(ev[i]);
    }
    { std::lock_guard<std::mutex> lock(g_group_stats_mu);
      int index=(int)(ctx-g_ctx);
      g_group_calls++; g_group_experts+=(uint64_t)count; g_group_rows+=(uint64_t)total;
      g_device_group_calls[index]++; g_device_group_experts[index]+=(uint64_t)count;
      g_device_group_rows[index]+=(uint64_t)total; }
    return 1;
}

extern "C" int coli_cuda_expert_group(ColiCudaTensor *const *gates,
                                        ColiCudaTensor *const *ups,
                                        ColiCudaTensor *const *downs,
                                        const int *rows, int count,
                                        float *y, const float *x) {
    return expert_group_impl(gates,ups,downs,rows,count,y,x,0);
}

extern "C" int coli_cuda_expert_group_pinned(ColiCudaTensor *const *gates,
                                               ColiCudaTensor *const *ups,
                                               ColiCudaTensor *const *downs,
                                               const int *rows, int count,
                                               float *y, const float *x,
                                               int pin_small_batch) {
    return expert_group_impl(gates,ups,downs,rows,count,y,x,pin_small_batch);
}

/* ---- Async expert group (Inc.4): issue/take split of coli_cuda_expert_group ----
 * The measured cost of the sync call at decode is ~0.45 ms/call of HOST-side wait
 * (stream sync + staging), vs ~0.18 ms of actual GPU work — 70% tax, paid ~5x per
 * layer because a token's 8 experts scatter across devices. issue() stages and
 * launches on the device stream and returns immediately; take() syncs and hands
 * back the pinned result rows. One issue may be outstanding per device; moe()
 * takes at each layer end, which also orders the next layer's reuse of the ctx
 * scratch buffers. Small batches only (decode/spec): bigger totals keep the sync
 * path with its TC variants. Numerics are the sync path's small-batch kernels,
 * so greedy output is byte-identical by construction. */
extern "C" int coli_cuda_expert_group_issue(ColiCudaTensor *const *gates,
                                              ColiCudaTensor *const *ups,
                                              ColiCudaTensor *const *downs,
                                              const int *rows, int count,
                                              const float *x) {
    if (!gates || !ups || !downs || !rows || !x || count < 1 || count > 64) return 0;
    ColiCudaTensor *first=gates[0];
    if (!first) return 0;
    int device=first->device,D=first->I,I=first->O,total=0,max_rows=0,all_s4=1,any_e8=0,all_e8=1,
        all_q4=1,any_g4=0,any_f8=0,all_f8=1,all_mx4=1;
    GroupDesc host[64];
    for(int c=0;c<count;c++){
        ColiCudaTensor *g=gates[c],*u=ups[c],*d=downs[c];
        if(!g||!u||!d||rows[c]<1||g->device!=device||u->device!=device||d->device!=device||
           g->I!=D||u->I!=D||g->O!=I||u->O!=I||d->I!=I||d->O!=D) return 0;
        host[c]={g->weights,u->weights,d->weights,g->scales,u->scales,d->scales,
                 g->fmt,u->fmt,d->fmt,rows[c],total,
                 g->gs,u->gs,d->gs};
        all_s4&=g->fmt==2&&u->fmt==2&&d->fmt==2;
        any_e8|=g->fmt==6||u->fmt==6||d->fmt==6;
        all_e8&=g->fmt==6&&u->fmt==6&&d->fmt==6;
        all_q4&=(g->fmt==2||g->fmt==4)&&(u->fmt==2||u->fmt==4)&&(d->fmt==2||d->fmt==4)&&
                !(g->gs&1)&&!(u->gs&1)&&!(d->gs&1);   /* even gs: a packed byte never straddles groups */
        any_g4|=g->fmt==4||u->fmt==4||d->fmt==4;
        any_f8|=g->fmt==8||u->fmt==8||d->fmt==8;
        all_f8&=g->fmt==8&&u->fmt==8&&d->fmt==8;
        all_mx4&=g->fmt==7&&u->fmt==7&&d->fmt==7;
        total+=rows[c]; if(rows[c]>max_rows) max_rows=rows[c];
    }
    if(any_e8&&!all_e8) return 0;
    if(any_f8&&!all_f8) return 0;   /* mixed FP8: no homogeneous kernel, sync path has the per-expert loop */
    /* Decode scale: the qwen36 tier issues one group per device per token, up to its
     * QT_MAX_ROWS (32) rows, i.e. a model's top-k when every routed expert is resident
     * on one card (Qwen3.8 routes 10). Above 32 the caller keeps the CPU path. */
    if(total>32) return 0;
    DeviceContext *ctx=find_ctx(device); if(!ctx||ctx->group_pending||!select_ctx(ctx)) return 0;
    if(!prepare_group_weights(ctx,gates,ups,downs,count,host)) return 0;
    size_t xb=(size_t)total*D*sizeof(float), ib=(size_t)total*I*sizeof(float);
    if(!reserve(&ctx->x,&ctx->x_cap,xb)||!reserve(&ctx->y,&ctx->y_cap,xb)||
       !reserve(&ctx->gate,&ctx->gate_cap,ib)||!reserve(&ctx->up,&ctx->up_cap,ib)||
       !reserve_bytes(&ctx->group_desc,&ctx->group_desc_cap,(size_t)count*sizeof(GroupDesc))||
       !reserve_pinned(&ctx->host_x,&ctx->host_x_cap,xb)||
       !reserve_pinned(&ctx->host_y,&ctx->host_y_cap,xb)) return 0;
    std::memcpy(ctx->host_x,x,xb);
    if(!cuda_ok(cudaMemcpyAsync(ctx->group_desc,host,(size_t)count*sizeof(GroupDesc),
                                cudaMemcpyHostToDevice,ctx->stream),
                "expert group issue descriptors")||
       !cuda_ok(cudaMemcpyAsync(ctx->x,ctx->host_x,xb,cudaMemcpyHostToDevice,ctx->stream),
                "expert group issue upload")) return 0;
    if(all_e8){
        GroupDesc *dev=(GroupDesc*)ctx->group_desc;
        if(!e8_group_launch(ctx,dev,I,D,max_rows,count,total)) return 0;
    }else if(all_f8){
        /* fp8-e4m3 groups on the async decode path: same launch helper as the
         * sync dispatch, silu fused in the dual epilogue. */
        f8_group_launch(ctx,(GroupDesc*)ctx->group_desc,I,D,max_rows,count,host);
    }else if(all_mx4){
        mx4_group_launch(ctx,(GroupDesc*)ctx->group_desc,I,D,count);
    }else if(group_moe_ok(host,count,D,I)){
        /* pin 1: the warp kernels at any row count, so 9..32 rows give the bits of the
         * same experts issued 8 rows at a time (the tensor-core family past
         * CC_MOE_FRAME_ROWS is for prompt chunks, not a decode step). */
        if(!group_moe_launch(ctx,device,host,count,rows,total,D,I,1))return 0;
    }else if(all_s4&&(!getenv("COLI_CUDA_W4_PACKED")||atoi(getenv("COLI_CUDA_W4_PACKED")))){
        GroupDesc *dev=(GroupDesc*)ctx->group_desc;
        dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count);
        dim3 og((unsigned)D,(unsigned)max_rows,(unsigned)count);
        int dual=!getenv("COLI_CUDA_DUAL_PROJ")||atoi(getenv("COLI_CUDA_DUAL_PROJ"));
        if(dual) grouped_hidden_w4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
        else {
            grouped_hidden_w4<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->x,dev,I,D,0);
            grouped_hidden_w4<<<hg,256,0,ctx->stream>>>(ctx->up,ctx->x,dev,I,D,1);
            silu_mul<<<(unsigned)(((size_t)total*I+255)/256),256,0,ctx->stream>>>(
                ctx->gate,ctx->up,(size_t)total*I);
        }
        grouped_down_w4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    } else if(all_q4&&any_g4){
        /* grouped int4 (fmt=4) present in the async decode path: per-group
         * scales via the #334 kernels (fmt=2 members ride along as ng=1). The
         * previous fallback ran quant_matmul with gs=0,ng=1, which silently
         * applied one per-row scale to a grouped container -> wrong output. */
        GroupDesc *dev=(GroupDesc*)ctx->group_desc;
        dim3 hg((unsigned)I,(unsigned)max_rows,(unsigned)count);
        dim3 og((unsigned)D,(unsigned)max_rows,(unsigned)count);
        /* silu is fused in the dual kernel's epilogue (like the sync path):
         * an extra silu_mul here would re-apply it against the never-written
         * ctx->up buffer. */
        grouped_hidden_g4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);
        grouped_down_g4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    } else {
        /* Fallback runs quant_matmul with gs=0,ng=1 — per-row-scale semantics.
         * That is only correct for fmt 0/1/2/3: refuse group/block-scaled
         * members (fmt=4 with odd gs today; fmt=5/8 if they ever gain CUDA
         * tensors) instead of silently mis-scaling them, mirroring the sync
         * path's refusal (#334). fmt=6 cannot reach here (any_e8 gates above). */
        for(int c=0;c<count;c++)
            if(host[c].gf>3||host[c].uf>3||host[c].df>3) return 0;
        for(int c=0;c<count;c++){
        int r=rows[c];
        float *g16=ctx->gate+(size_t)host[c].offset*I,*u16=ctx->up+(size_t)host[c].offset*I;
        float *x16=ctx->x+(size_t)host[c].offset*D,*y16=ctx->y+(size_t)host[c].offset*D;
        coli_launch(quant_matmul, dim3((unsigned)I,(unsigned)r),256,0,ctx->stream, g16,x16,
            host[c].g,host[c].gs,host[c].gf,r,D,I,row_bytes(host[c].gf,D),0,1);
        coli_launch(quant_matmul, dim3((unsigned)I,(unsigned)r),256,0,ctx->stream, u16,x16,
            host[c].u,host[c].us,host[c].uf,r,D,I,row_bytes(host[c].uf,D),0,1);
        silu_mul<<<(unsigned)(((size_t)r*I+255)/256),256,0,ctx->stream>>>(g16,u16,(size_t)r*I);
        coli_launch(quant_matmul, dim3((unsigned)D,(unsigned)r),256,0,ctx->stream, y16,g16,
            host[c].d,host[c].ds,host[c].df,r,I,D,row_bytes(host[c].df,I),0,1);
    }}
    if(!cuda_ok(cudaGetLastError(),"expert group issue launch")||
       !cuda_ok(cudaMemcpyAsync(ctx->host_y,ctx->y,xb,cudaMemcpyDeviceToHost,ctx->stream),
                "expert group issue download")) return 0;
    ctx->group_pending=1; ctx->group_pending_bytes=xb;
    { std::lock_guard<std::mutex> lock(g_group_stats_mu);
      int index=(int)(ctx-g_ctx);
      g_group_calls++; g_group_experts+=(uint64_t)count; g_group_rows+=(uint64_t)total;
      g_device_group_calls[index]++; g_device_group_experts[index]+=(uint64_t)count;
      g_device_group_rows[index]+=(uint64_t)total; }
    return 1;
}

extern "C" const float *coli_cuda_expert_group_take(int device) {
    DeviceContext *ctx=find_ctx(device);
    if(!ctx||!ctx->group_pending) return nullptr;
    ctx->group_pending=0;
    if(!select_ctx(ctx)) return nullptr;
    if(!cuda_ok(cudaStreamSynchronize(ctx->stream),"expert group take")) return nullptr;
    return ctx->host_y;
}


/* The absorb kernels decode `w` through weight_at + absorb_scale, which know
 * per-row scales, fmt=4 group scales, and fmt=8 per-128x128-block scales.
 * Refuse anything else (fmt=5/6/7) rather than mis-decode it — the caller
 * keeps its CPU attention path. (`proj` tensors are exempt: they run through
 * quant_matmul, which dispatches every format it uploads.) fmt=8 support
 * funnels through this one predicate for all the absorb host wrappers below,
 * so none of them needed a separate change.
 *
 * The admissible set is weight_at's own, taken from the shared predicate rather
 * than restated as an inequality: this gate and weight_at's device-side
 * backstop must not be able to drift apart, and the old `fmt <= 4` also
 * admitted NEGATIVE fmt values, which weight_at would then have fallen through
 * on. A fmt=8 tensor implies a live e4m3 LUT (upload refuses it otherwise --
 * see the predicate's caveat note in backend_cuda.h), so no extra gate is
 * needed here. */
static int absorb_fmt_ok(const ColiCudaTensor *w){
    return w && coli_cuda_weight_at_supported(w->fmt);
}

extern "C" int coli_cuda_attention_absorb(ColiCudaTensor *w,float *ctx,const float *q,
                                            const float *latent,const float *rope,int H,int Q,
                                            int R,int V,int K,int T,float scale){
    if (fault_injected()) return 0;
    if(!absorb_fmt_ok(w)||!ctx||!q||!latent||!rope||H<1||Q<1||R<1||V<1||K<1||K>512||T<1||T>4096||
       w->I!=K||w->O!=H*(Q+V))return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t qb=(size_t)H*(Q+R)*sizeof(float),lb=(size_t)T*K*sizeof(float);
    size_t rb=(size_t)T*R*sizeof(float),cb=(size_t)H*V*sizeof(float);
    if(!reserve(&dc->aq,&dc->aq_cap,qb)||!reserve(&dc->al,&dc->al_cap,lb)||
       !reserve(&dc->ar,&dc->ar_cap,rb)||!reserve(&dc->ac,&dc->ac_cap,cb))return 0;
    if(!cuda_ok(cudaMemcpyAsync(dc->aq,q,qb,cudaMemcpyHostToDevice,dc->stream),"attention q upload")||
       !cuda_ok(cudaMemcpyAsync(dc->al,latent,lb,cudaMemcpyHostToDevice,dc->stream),"attention latent upload")||
       !cuda_ok(cudaMemcpyAsync(dc->ar,rope,rb,cudaMemcpyHostToDevice,dc->stream),"attention rope upload"))return 0;
    size_t shared=(size_t)(2*K+T)*sizeof(float);
    attention_absorb_kernel<<<H,256,shared,dc->stream>>>(dc->ac,dc->aq,dc->al,dc->ar,w->weights,w->scales,
        w->fmt,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"attention absorb launch")||
       !cuda_ok(cudaMemcpyAsync(ctx,dc->ac,cb,cudaMemcpyDeviceToHost,dc->stream),"attention context download")||
       !cuda_ok(cudaStreamSynchronize(dc->stream),"attention synchronize"))return 0;
    return 1;
}

static int attention_absorb_batch_run(ColiCudaTensor *w,ColiCudaTensor *proj,float *out,
        const float *q,const float *latent,const float *rope,int S,int H,int Q,int R,int V,
        int K,int T,float scale){
    if(!absorb_fmt_ok(w)||!out||!q||!latent||!rope||S<1||H<1||Q<1||R<1||V<1||K<1||K>512||
       T<S||T>8192||w->I!=K||w->O!=H*(Q+V))return 0;
    if(proj&&(proj->device!=w->device||proj->I!=H*V))return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t qb=(size_t)S*H*(Q+R)*sizeof(float),lb=(size_t)T*K*sizeof(float);
    size_t rb=(size_t)T*R*sizeof(float),cb=(size_t)S*H*V*sizeof(float);
    if(!reserve(&dc->aq,&dc->aq_cap,qb)||!reserve(&dc->al,&dc->al_cap,lb)||
       !reserve(&dc->ar,&dc->ar_cap,rb)||!reserve(&dc->ac,&dc->ac_cap,cb))return 0;
    if(!cuda_ok(cudaMemcpyAsync(dc->aq,q,qb,cudaMemcpyHostToDevice,dc->stream),"attention batch q upload")||
       !cuda_ok(cudaMemcpyAsync(dc->al,latent,lb,cudaMemcpyHostToDevice,dc->stream),"attention batch latent upload")||
       !cuda_ok(cudaMemcpyAsync(dc->ar,rope,rb,cudaMemcpyHostToDevice,dc->stream),"attention batch rope upload"))return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_batch_kernel<<<dim3(H,S),256,shared,dc->stream>>>(dc->ac,dc->aq,dc->al,
        dc->ar,w->weights,w->scales,w->fmt,S,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"attention batch launch"))return 0;
    const float *src=dc->ac;size_t ob=cb;
    if(proj){
        ob=(size_t)S*proj->O*sizeof(float);if(!reserve(&dc->y,&dc->y_cap,ob))return 0;
        coli_launch(quant_matmul, dim3(proj->O,S),256,0,dc->stream, dc->y,dc->ac,proj->weights,
            proj->scales,proj->fmt,S,proj->I,proj->O,row_bytes(proj->fmt,proj->I),proj->gs,proj->ng);
        if(!cuda_ok(cudaGetLastError(),"attention o_proj launch"))return 0;src=dc->y;
    }
    if(!cuda_ok(cudaMemcpyAsync(out,src,ob,cudaMemcpyDeviceToHost,dc->stream),
                               proj?"attention projected output download":"attention batch context download")||
       !cuda_ok(cudaStreamSynchronize(dc->stream),"attention batch synchronize"))return 0;
    return 1;
}

extern "C" int coli_cuda_attention_absorb_batch(ColiCudaTensor *w,float *ctx,const float *q,
        const float *latent,const float *rope,int S,int H,int Q,int R,int V,int K,int T,
        float scale){
    if (fault_injected()) return 0;
    return attention_absorb_batch_run(w,nullptr,ctx,q,latent,rope,S,H,Q,R,V,K,T,scale);
}

extern "C" int coli_cuda_attention_project_batch(ColiCudaTensor *w,ColiCudaTensor *proj,
        float *out,const float *q,const float *latent,const float *rope,int S,int H,int Q,
        int R,int V,int K,int T,float scale){
    if (fault_injected()) return 0;
    return attention_absorb_batch_run(w,proj,out,q,latent,rope,S,H,Q,R,V,K,T,scale);
}

extern "C" int coli_cuda_attention_project_ragged(ColiCudaTensor *w,ColiCudaTensor *proj,
        float *out,const float *q,const void *const *keys,
        const float *const *latent,const float *const *rope,
        const int *lengths,int S,int H,int Q,int R,int V,int K,int T,float scale){
    if(!absorb_fmt_ok(w)||!proj||!out||!q||!keys||!latent||!rope||!lengths||S<1||S>512||T<1||T>8192||
       H<1||Q<1||R<1||V<1||K<1||K>512||w->I!=K||w->O!=H*(Q+V)||
       proj->device!=w->device||proj->I!=H*V)return 0;
    DeviceContext *dc=find_ctx(w->device);
    if(!select_ctx(dc))return 0;
    if(!w->ragged){
        w->ragged=(RaggedKVEntry*)std::calloc(COLI_RAGGED_KV_SLOTS,sizeof(*w->ragged));
        if(!w->ragged)return 0;
    }
    int *old=(int*)std::malloc((size_t)S*sizeof(*old));
    int *add=(int*)std::malloc((size_t)S*sizeof(*add));
    int *off=(int*)std::malloc((size_t)S*sizeof(*off));int packed_n=0;
    if(!old||!add||!off){std::free(old);std::free(add);std::free(off);return 0;}
    int page_stride=0;
    for(int s=0;s<S;s++){
        if(!keys[s]||lengths[s]<1||lengths[s]>T){std::free(old);std::free(add);std::free(off);return 0;}
        RaggedKVEntry *e=nullptr;
        for(int i=0;i<w->ragged_count;i++)if(w->ragged[i].key==keys[s]){e=&w->ragged[i];break;}
        if(!e){
            if(w->ragged_count>=COLI_RAGGED_KV_SLOTS){std::free(old);std::free(add);std::free(off);return 0;}
            e=&w->ragged[w->ragged_count++];std::memset(e,0,sizeof(*e));e->key=keys[s];
        }
        if(e->K!=K||e->R!=R||e->host_l!=latent[s]||e->host_r!=rope[s]||lengths[s]<e->length){
            ragged_kv_clear(e);
            e->K=K;e->R=R;e->host_l=latent[s];e->host_r=rope[s];
        }
        int need=(lengths[s]+COLI_KV_PAGE_TOKENS-1)/COLI_KV_PAGE_TOKENS;
        if(need>e->page_count){
            float **nl=(float**)std::calloc((size_t)need,sizeof(*nl));
            float **nr=(float**)std::calloc((size_t)need,sizeof(*nr));
            if(!nl||!nr){std::free(nl);std::free(nr);std::free(old);std::free(add);std::free(off);return 0;}
            for(int i=0;i<e->page_count;i++){nl[i]=e->latent_pages[i];nr[i]=e->rope_pages[i];}
            int made=e->page_count;
            for(;made<need;made++){
                if(!cuda_ok(cudaMalloc(&nl[made],(size_t)COLI_KV_PAGE_TOKENS*K*sizeof(float)),"ragged KV latent page")||
                   !cuda_ok(cudaMalloc(&nr[made],(size_t)COLI_KV_PAGE_TOKENS*R*sizeof(float)),"ragged KV rope page"))break;
            }
            if(made<need){
                if(nl[made])cudaFree(nl[made]);if(nr[made])cudaFree(nr[made]);
                for(int i=e->page_count;i<made;i++){cudaFree(nl[i]);cudaFree(nr[i]);}
                std::free(nl);std::free(nr);std::free(old);std::free(add);std::free(off);return 0;
            }
            std::free(e->latent_pages);std::free(e->rope_pages);
            e->latent_pages=nl;e->rope_pages=nr;e->page_count=need;
            for(int i=0;coli_ledger::on()&&i<need;i++){   /* the older pages are re-added unchanged */
                const std::string n="kv.seq"+std::to_string((long long)(e-w->ragged))+".page."+std::to_string(i);
                coli_ledger::add(nl[i],(size_t)COLI_KV_PAGE_TOKENS*K*sizeof(float),"cache",n+".latent",{COLI_KV_PAGE_TOKENS,K},"float32");
                coli_ledger::add(nr[i],(size_t)COLI_KV_PAGE_TOKENS*R*sizeof(float),"cache",n+".rope",{COLI_KV_PAGE_TOKENS,R},"float32");
            }
        }
        if(e->page_count>page_stride)page_stride=e->page_count;
        old[s]=e->length;add[s]=lengths[s]-e->length;
        off[s]=packed_n;packed_n+=add[s]*(K+R);
    }
    size_t table_n=(size_t)S*page_stride;
    float **dl=(float**)std::calloc(table_n,sizeof(*dl));
    float **dr=(float**)std::calloc(table_n,sizeof(*dr));
    if(!dl||!dr){std::free(dl);std::free(dr);std::free(old);std::free(add);std::free(off);return 0;}
    for(int s=0;s<S;s++)for(int i=0;i<w->ragged_count;i++)if(w->ragged[i].key==keys[s]){
        for(int p=0;p<w->ragged[i].page_count;p++){
            dl[(size_t)s*page_stride+p]=w->ragged[i].latent_pages[p];
            dr[(size_t)s*page_stride+p]=w->ragged[i].rope_pages[p];
        }
        break;
    }
    size_t qb=(size_t)S*H*(Q+R)*sizeof(float);
    size_t cb=(size_t)S*H*V*sizeof(float),ob=(size_t)S*proj->O*sizeof(float);
    size_t pb=(size_t)packed_n*sizeof(float);
    size_t desc=2*table_n*sizeof(float*)+(size_t)S*4*sizeof(int);
    int ok=reserve(&dc->aq,&dc->aq_cap,qb)&&reserve(&dc->ac,&dc->ac_cap,cb)&&
           reserve(&dc->y,&dc->y_cap,ob)&&reserve_bytes(&dc->group_desc,&dc->group_desc_cap,desc)&&
           (!pb||(reserve(&dc->al,&dc->al_cap,pb)&&reserve_pinned(&dc->host_kv,&dc->host_kv_cap,pb)));
    char *db=(char*)dc->group_desc;float **ddl=(float**)db,**ddr=ddl+table_n;
    int *dn=(int*)(ddr+table_n),*dold=dn+S,*dadd=dold+S,*doff=dadd+S;
    if(ok&&pb){
        for(int s=0;s<S;s++)if(add[s]){
            float *p=dc->host_kv+off[s];
            std::memcpy(p,latent[s]+(size_t)old[s]*K,(size_t)add[s]*K*sizeof(float));
            std::memcpy(p+(size_t)add[s]*K,rope[s]+(size_t)old[s]*R,(size_t)add[s]*R*sizeof(float));
        }
        ok=cuda_ok(cudaMemcpyAsync(dc->al,dc->host_kv,pb,cudaMemcpyHostToDevice,dc->stream),"ragged KV append upload");
    }
    if(ok)ok=cuda_ok(cudaMemcpyAsync(dc->aq,q,qb,cudaMemcpyHostToDevice,dc->stream),"ragged q upload")&&
             cuda_ok(cudaMemcpyAsync(ddl,dl,table_n*sizeof(float*),cudaMemcpyHostToDevice,dc->stream),"ragged latent page table")&&
             cuda_ok(cudaMemcpyAsync(ddr,dr,table_n*sizeof(float*),cudaMemcpyHostToDevice,dc->stream),"ragged rope page table")&&
             cuda_ok(cudaMemcpyAsync(dn,lengths,(size_t)S*sizeof(int),cudaMemcpyHostToDevice,dc->stream),"ragged lengths upload")&&
             cuda_ok(cudaMemcpyAsync(dold,old,(size_t)S*sizeof(int),cudaMemcpyHostToDevice,dc->stream),"ragged old lengths")&&
             cuda_ok(cudaMemcpyAsync(dadd,add,(size_t)S*sizeof(int),cudaMemcpyHostToDevice,dc->stream),"ragged append lengths")&&
             cuda_ok(cudaMemcpyAsync(doff,off,(size_t)S*sizeof(int),cudaMemcpyHostToDevice,dc->stream),"ragged append offsets");
    if(ok&&pb)ragged_kv_append<<<S,256,0,dc->stream>>>(ddl,ddr,dc->al,dold,dadd,doff,K,R,page_stride);
    if(ok)for(int s=0;s<S;s++){
        for(int i=0;i<w->ragged_count;i++)if(w->ragged[i].key==keys[s]){w->ragged[i].length=lengths[s];break;}
    }
    std::free(dl);std::free(dr);std::free(old);std::free(add);std::free(off);if(!ok)return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_ragged_kernel<<<dim3(H,S),256,shared,dc->stream>>>(dc->ac,dc->aq,ddl,ddr,
        dn,w->weights,w->scales,w->fmt,S,H,Q,R,V,K,T,page_stride,scale,w->gs,w->ng);
    coli_launch(quant_matmul, dim3(proj->O,S),256,0,dc->stream, dc->y,dc->ac,proj->weights,
        proj->scales,proj->fmt,S,proj->I,proj->O,row_bytes(proj->fmt,proj->I),proj->gs,proj->ng);
    return cuda_ok(cudaGetLastError(),"ragged attention launch")&&
           cuda_ok(cudaMemcpyAsync(out,dc->y,ob,cudaMemcpyDeviceToHost,dc->stream),"ragged output download")&&
           cuda_ok(cudaStreamSynchronize(dc->stream),"ragged attention synchronize");
}

/* pfg_upmix's f16 copies of an up projection's weights (decoded once, not at every call), by tensor: dropped with it */
struct PfgWc { const ColiCudaTensor *t; const void *w; int fmt, I, H, dev; void *buf; };
static PfgWc g_pfg_wc[512];
static void pfg_wc_forget(const ColiCudaTensor *t) {
    for (auto &e : g_pfg_wc)
        if (e.t == t && e.buf) { (void)cudaDeviceSynchronize(); cudaFree(e.buf); e = PfgWc{}; (void)cudaGetLastError(); }
}
extern "C" void coli_cuda_ragged_forget(ColiCudaTensor *w,const void *key,int from_pos){
    if(!w||!key)return;
    for(int i=0;i<w->ragged_count;i++){
        RaggedKVEntry *e=&w->ragged[i];
        if(e->key!=key)continue;
        if(from_pos<=0){
            if(e->page_count>0){
                DeviceContext *dc=find_ctx(w->device);
                if(dc)select_ctx(dc);
            }
            ragged_kv_clear(e);
            e->host_l=nullptr;
            e->host_r=nullptr;
        }else if(e->length>from_pos){
            e->length=from_pos;
        }
        break;
    }
}

extern "C" void coli_cuda_tensor_free(ColiCudaTensor *tensor) {
    if (!tensor) return;
    pfg_wc_forget(tensor);
    DeviceContext *ctx = find_ctx(tensor->device);
    if (ctx) select_ctx(ctx);
    if (tensor->tracked && ctx) {
        /* Charge and release the same format-specific scale storage. */
        size_t storage_bytes =
#ifdef COLI_ANS
            tensor->compressed ? tensor->archive_bytes :
#endif
            tensor->weight_bytes;
        size_t bytes = storage_bytes +
            tensor_scale_bytes(tensor);
        if (ctx->tensor_count) ctx->tensor_count--;
        if (ctx->tensor_bytes >= bytes) ctx->tensor_bytes -= bytes;
    }
    if (tensor->weights&&tensor->weights_owned) cudaFree(tensor->weights);
    if (tensor->pfg_w) cudaFree(tensor->pfg_w);
    bdrp_drop(tensor);
    if (tensor->scales && !tensor->arena) cudaFree(tensor->scales);
    if (tensor->ragged) {
        for(int i=0;i<tensor->ragged_count;i++)ragged_kv_clear(&tensor->ragged[i]);
        std::free(tensor->ragged);
    }
    std::free(tensor);
}

extern "C" size_t coli_cuda_tensor_bytes(const ColiCudaTensor *tensor) {
    if (!tensor) return 0;
    /* Logical size uses the same scale layout as upload and free. */
    size_t storage_bytes =
#ifdef COLI_ANS
        tensor->compressed ? tensor->archive_bytes :
#endif
        tensor->weight_bytes;
    return storage_bytes +
        tensor_scale_bytes(tensor);
}

/* What a cudaMalloc of `bytes` actually takes off the card.
 *
 * coli_cuda_tensor_bytes() above is the LOGICAL size and must stay that way -
 * it mirrors upload and free so the three cannot drift. This is a different
 * question: the allocator rounds a request up, and nothing was charging the
 * difference to the expert budget.
 *
 * Measured on an RTX 3090 (sm_86, CUDA 13.1):
 *
 *     request              actual      overhead
 *     0.75 MiB          1.00 MiB        +0.25     <- int4-g64 scale array
 *     1.00 MiB          1.00 MiB        +0.00
 *     1.00 MiB + 1 B    2.00 MiB        +1.00
 *     1.50 MiB          2.00 MiB        +0.50
 *     2.00 MiB          2.00 MiB        +0.00
 *     2.00 MiB + 1 B    4.00 MiB        +2.00
 *     6.00 MiB          6.00 MiB        +0.00     <- int4-g64 weight tensor
 *
 * A GLM-5.2 int4-g64 expert is three 6 MiB weight arrays, which are already on
 * a boundary and cost nothing extra, and three 0.75 MiB scale arrays, each
 * padded to 1 MiB. 3 x 0.25 = 0.75 MiB per expert unaccounted - which is the
 * 0.741 MiB/expert (sigma 0.019) measured independently on H100 and H200 in
 * #687, from the other direction.
 *
 * PROBED, not modelled. The table above is not a rule this hardcodes: the
 * rounding is a driver and architecture property, and a formula fitted to one
 * card would be silently wrong on the next. Probed once per distinct size
 * and cached, so the cost does not scale with the tier.
 *
 * cudaMemGetInfo is the obvious alternative and it does not survive contact
 * with the numbers: it is O(live allocations), measured 0.52 us empty and
 * 68.2 us with 12,000 live, so charging it per expert would be quadratic
 * across a tier that places thousands.
 *
 * Returns `bytes` unchanged if the probe cannot run. Under-reporting is the
 * pre-existing behaviour and degrades to exactly what this replaced; refusing
 * to size at all would be worse.
 */
#define COLI_CUDA_FOOTPRINT_CACHE 16
static struct { size_t req, real; } g_fp_cache[COLI_CUDA_FOOTPRINT_CACHE];
static int g_fp_cache_n = 0;

/* The probe MUST allocate several buffers and divide, not one and measure it.
 *
 * A single cudaMalloc reserves a whole 2 MiB VMM page, so one allocation of
 * anything smaller reads as a flat 2 MiB and the answer is the page size
 * rather than the per-allocation cost. Later allocations suballocate from
 * pages already reserved, so the real amortised figure only appears once
 * enough of them are live to fill a page. Measured both ways on sm_86, same
 * 786,432-byte request:
 *
 *     1 allocation    2.00 MiB   <- the page, not the allocation
 *     64 allocations  1.00 MiB   <- the truth, and what the tier will pay
 *
 * The single-shot version of this function shipped in an earlier draft and its
 * own test caught it: it over-reported every expert by 3x and would have
 * shrunk the tier far more than the bug it fixes.
 */
#define COLI_CUDA_FOOTPRINT_PROBE_BYTES (24u << 20)   /* transient probe budget */
#define COLI_CUDA_FOOTPRINT_PROBE_MAX   64

extern "C" size_t coli_cuda_alloc_footprint(size_t bytes) {
    if (!bytes) return 0;
    for (int i = 0; i < g_fp_cache_n; i++)
        if (g_fp_cache[i].req == bytes) return g_fp_cache[i].real;

    /* Enough allocations to cross a page boundary, capped so the probe never
     * takes a meaningful bite out of a card that is about to be filled. */
    int want = (int)(COLI_CUDA_FOOTPRINT_PROBE_BYTES / bytes);
    if (want < 8) want = 8;
    if (want > COLI_CUDA_FOOTPRINT_PROBE_MAX) want = COLI_CUDA_FOOTPRINT_PROBE_MAX;

    size_t free_before = 0, free_after = 0, total = 0, real = bytes;
    void *p[COLI_CUDA_FOOTPRINT_PROBE_MAX];
    int made = 0;
    if (cudaMemGetInfo(&free_before, &total) == cudaSuccess) {
        for (int i = 0; i < want; i++) {
            if (cudaMalloc(&p[i], bytes) != cudaSuccess) break;
            made++;
        }
        if (made > 0 && cudaMemGetInfo(&free_after, &total) == cudaSuccess &&
            free_before > free_after) {
            size_t avg = (free_before - free_after) / (size_t)made;
            /* Only ever round UP. A concurrent free elsewhere on the device
             * can make the delta read small, and charging less than the
             * logical size is the failure this exists to fix. */
            if (avg > real) real = avg;
        }
        for (int i = 0; i < made; i++) cudaFree(p[i]);
    }
    /* Cache even a failed probe: `real` is then the logical size, which is the
     * pre-existing behaviour, and retrying per expert on a card that just
     * refused 8 allocations would be the worst possible time to try again. */
    if (g_fp_cache_n < COLI_CUDA_FOOTPRINT_CACHE)
        g_fp_cache[g_fp_cache_n++] = { bytes, real };
    return real;
}

/* Same split as coli_cuda_tensor_bytes, but per ALLOCATION rather than summed
 * first: the weights and the scales are two separate cudaMallocs and each is
 * rounded on its own. Summing then rounding once would miss the scale array's
 * padding entirely, which is the whole term. */
extern "C" size_t coli_cuda_tensor_vram(const ColiCudaTensor *tensor) {
    if (!tensor) return 0;
    size_t storage_bytes =
#ifdef COLI_ANS
        tensor->compressed ? tensor->archive_bytes :
#endif
        tensor->weight_bytes;
    size_t total = coli_cuda_alloc_footprint(storage_bytes);
    if (!fmt_scale_free(tensor->fmt))
        total += coli_cuda_alloc_footprint(tensor_scale_bytes(tensor));
    return total;
}

extern "C" int coli_cuda_tensor_device(const ColiCudaTensor *tensor) {
    return tensor ? tensor->device : -1;
}
/* A valid pair outside these fused formats can use two independent projections. */
extern "C" int coli_cuda_swiglu_formats_supported(const ColiCudaTensor *g, const ColiCudaTensor *u) {
    return g->fmt == u->fmt && g->gs == u->gs &&
           (g->fmt == 0 || g->fmt == 1 || (g->fmt == 4 && g->gs == 64));
}
extern "C" int coli_cuda_tensor_shape(const ColiCudaTensor *t, int *fmt, int *I, int *O) {
    if (!t) return 0;
    if (fmt) *fmt = t->fmt;
    if (I) *I = t->I;
    if (O) *O = t->O;
    return 1;
}
/* ---- a prompt's GEMMs on the tensor cores (TF32 fragments, sm_80 and later) ----------
 * Y[m][n] = sum_k X[xrow(m)][k] * W[n][k] for M rows, N outputs, K inputs (K a multiple of
 * 32): a block of 128 threads (four warps, 2 x 2) takes 64 rows x 64 outputs, K in steps
 * of 32 through shared memory, each warp 32 x 32 of it in 16 x 16 x 8 fragments. The
 * weights are staged as their codes: int8 rows (fmt 1) and int4 rows (fmt 2) exact (an
 * integer of up to 8 bits is a TF32 value), the row's scale applied to the sum; int4 with
 * a scale per gs inputs (fmt 4, gs a multiple of 32) times the group's scale as staged.
 * The inputs go in as floats, rounded to TF32 by the fragment (a 10-bit mantissa, the
 * fp32 range), the sums in fp32. The dense chain's matmul takes it
 * for a prompt chunk (tcg_dense_k); the routed experts of one (tcg_moe_k) take it per
 * expert, the rows of each expert gathered by a counting sort (moe_sort_*). */
#define TCG_BM 64
#define TCG_BN 64
#define TCG_BK 32
#define TCG_LD (TCG_BK + 4)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
#define TCG_BODY 1
#else
#define TCG_BODY 0
#endif
/* rows n0.. (64 of them, N in all) of W, inputs k0..k0+31: a thread 16 weights of one row */
template<int WF>
__device__ __forceinline__ void tcg_stage_w(float (*Ws)[TCG_LD], const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                            int gs, int ng, int n0, int N, int k0, int K) {
    int t = threadIdx.x, r = t >> 1, kh = (t & 1) * 16, n = n0 + r;
    float v[16];
    if (n < N) {
        if (WF == 1) {
            int4 q = *reinterpret_cast<const int4 *>(W + (size_t)n * K + k0 + kh);
            const int8_t *b = reinterpret_cast<const int8_t *>(&q);
            #pragma unroll
            for (int j = 0; j < 16; j++) v[j] = (float)b[j];   /* exact in TF32: the row's scale after the sum */
        } else if (WF == 9) {   /* bf16: exact in TF32 (its 7 mantissa bits within TF32's 10), no scale */
            const uint4 *p = reinterpret_cast<const uint4 *>(W + ((size_t)n * K + k0 + kh) * 2);
            const uint4 q0 = p[0], q1 = p[1];
            const unsigned u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            #pragma unroll
            for (int j = 0; j < 8; j++) { v[2 * j] = __uint_as_float(u[j] << 16); v[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u); }
        } else {
            uint2 q = *reinterpret_cast<const uint2 *>(W + ((size_t)n * K + k0 + kh) / 2);
            float sv = WF == 4 ? sc[(size_t)n * ng + (k0 + kh) / gs] : 1.f;   /* fmt 2: exact codes, the row's scale after the sum */
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned bb = ((j < 4 ? q.x : q.y) >> (8 * (j & 3))) & 255u;
                int lo = (int)(bb & 15u), hi = (int)(bb >> 4);
                v[2 * j] = (float)(lo & 8 ? lo - 16 : lo) * sv; v[2 * j + 1] = (float)(hi & 8 ? hi - 16 : hi) * sv;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; j++) v[j] = 0.f;
    }
    #pragma unroll
    for (int j = 0; j < 16; j++) Ws[r][kh + j] = v[j];
}
/* rows m0.. of the tile (64, M in all; xr: their input rows), inputs k0..k0+31 */
__device__ __forceinline__ void tcg_stage_x(float (*Xs)[TCG_LD], const float *__restrict__ X, int xld, const int *xr, int M, int k0) {
    int t = threadIdx.x, r = t >> 1, kh = (t & 1) * 16;
    if (r < M) {
        const float4 *src = reinterpret_cast<const float4 *>(X + (size_t)xr[r] * xld + k0 + kh);
        #pragma unroll
        for (int j = 0; j < 4; j++) { float4 f = src[j]; Xs[r][kh + 4 * j] = f.x; Xs[r][kh + 4 * j + 1] = f.y; Xs[r][kh + 4 * j + 2] = f.z; Xs[r][kh + 4 * j + 3] = f.w; }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; j++) Xs[r][kh + j] = 0.f;
    }
}
#if TCG_BODY
/* one K step of 32: the warp's 2 x 2 fragments of each of the NW weight tiles */
template<int NW>
__device__ __forceinline__ void tcg_mma(nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> (*acc)[2][2],
                                        float (*Xs)[TCG_LD], float (*Ws)[TCG_BN][TCG_LD]) {
    using namespace nvcuda;
    int warp = threadIdx.x >> 5, wm = warp >> 1, wn = warp & 1;
    #pragma unroll
    for (int kk = 0; kk < TCG_BK; kk += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            wmma::load_matrix_sync(a[i], &Xs[wm * 32 + i * 16][kk], TCG_LD);
            #pragma unroll
            for (int e = 0; e < a[i].num_elements; e++) a[i].x[e] = wmma::__float_to_tf32(a[i].x[e]);
        }
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b[2];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                wmma::load_matrix_sync(b[j], &Ws[w][wn * 32 + j * 16][kk], TCG_LD);
                #pragma unroll
                for (int e = 0; e < b[j].num_elements; e++) b[j].x[e] = wmma::__float_to_tf32(b[j].x[e]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::mma_sync(acc[w][i][j], a[i], b[j], acc[w][i][j]);
        }
    }
}
#endif
/* The tile loop and its epilogue, NW weight matrices (1, or 2: gate and up into silu(g) * u):
 * rows xr[0..M) of X against rows n0.. of W[0..NW), into Y's rows yr[] at yld */
template<int WF, int NW>
__device__ __forceinline__ void tcg_tile(float *__restrict__ Y, int yld, const int *yr, const float *__restrict__ X, int xld, const int *xr,
                                         int M, const uint8_t *const *W, const float *const *sc, int gs, int N, int K, int n0) {
#if TCG_BODY
    using namespace nvcuda;
    /* the staging, then the epilogue's NW tiles of 64 x (64 + 4) in the same memory */
    constexpr int STG = TCG_BM * TCG_LD + NW * TCG_BN * TCG_LD, EPI = NW * TCG_BM * (TCG_BN + 4);
    __shared__ __align__(32) float sm[STG > EPI ? STG : EPI];
    float (*Xs)[TCG_LD] = reinterpret_cast<float (*)[TCG_LD]>(sm);
    float (*Ws)[TCG_BN][TCG_LD] = reinterpret_cast<float (*)[TCG_BN][TCG_LD]>(sm + TCG_BM * TCG_LD);
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[NW][2][2];
    #pragma unroll
    for (int w = 0; w < NW; w++) for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[w][i][j], 0.f);
    int ng = WF == 4 ? (K + gs - 1) / gs : 1;
    for (int k0 = 0; k0 < K; k0 += TCG_BK) {
        tcg_stage_x(Xs, X, xld, xr, M, k0);
        #pragma unroll
        for (int w = 0; w < NW; w++) tcg_stage_w<WF>(Ws[w], W[w], sc[w], gs, ng, n0, N, k0, K);
        __syncthreads();
        tcg_mma<NW>(acc, Xs, Ws);
        __syncthreads();
    }
    /* the fragments through shared memory (the staging, reused) to the rows they belong to */
    int warp = threadIdx.x >> 5, wm = warp >> 1, wn = warp & 1;
    float *Cs = sm;   /* [NW][64][TCG_BN + 4] */
    const int CL = TCG_BN + 4;
    #pragma unroll
    for (int w = 0; w < NW; w++) for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(Cs + (size_t)w * TCG_BM * CL + (wm * 32 + i * 16) * CL + wn * 32 + j * 16, acc[w][i][j], CL, wmma::mem_row_major);
    __syncthreads();
    for (int e = threadIdx.x; e < TCG_BM * TCG_BN; e += 128) {
        int r = e / TCG_BN, c = e - r * TCG_BN, n = n0 + c;
        if (r >= M || n >= N) continue;
        float g = Cs[r * CL + c];
        if (WF != 4 && WF != 9) g *= sc[0][n];   /* int8 and int4 rows: the codes went in exact, the row's scale here */
        if (NW == 2) {
            float u = Cs[TCG_BM * CL + r * CL + c];
            if (WF != 4 && WF != 9) u *= sc[NW - 1][n];
            g = (g / (1.f + expf(-g))) * u;
        }
        Y[(size_t)yr[r] * yld + n] = g;
    }
#else
    (void)Y; (void)yld; (void)yr; (void)X; (void)xld; (void)xr; (void)M; (void)W; (void)sc; (void)gs; (void)N; (void)K; (void)n0;
#endif
}
/* ---- the same GEMMs in f16 (WMMA 16 x 16 x 16, sm_70 and later) ---------------------------
 * Twice the TF32 fragments' rate, and a tile that keeps more of the device busy: a block of 256
 * threads (eight warps) takes 64 rows x 64 outputs of each of the NW matrices, K in steps of 64
 * through shared memory, the next step's words and inputs fetched into registers while the
 * tensor cores work on the current one. Warp w: rows 16 (w & 3) .. + 15, outputs 32 (w >> 2) ..
 * + 31. int8 and int4 rows go in as their codes, exact in f16, the row's scale after the sum;
 * int4 per gs (gs a multiple of 16) times the group's scale, rounded to f16; x rounded to f16,
 * held to +-65504 so a large input saturates instead of turning into inf. Sums in fp32. Needs K
 * a multiple of 64. */
#define HCG_BK 64
#define HCG_LDH (HCG_BK + 8)   /* halves a staged row: 144 bytes, the warps' rows on other banks */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
#define HCG_BODY 1
#elif (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && COLI_GPU_HAS_WMMA
/* AMD with matrix cores (RDNA3/3.5/4 WMMA, CDNA MFMA): the same tiles through rocWMMA's 16 x 16 x 16 f16 fragments, as
 * the prompt's GEMMs of other engines there. Without them a prompt's GGUF experts ran on the decode's GEMV kernels: 172 s
 * of a 10649-token prompt's 255 on a Radeon 8060S (gfx1151) */
#define HCG_BODY 1
#else
#define HCG_BODY 0
#endif
#if HCG_BODY
/* a thread's share of a step: row t >> 2 of the 64, inputs k0 + 16 (t & 3) .. + 15 */
template<int WF> struct HcgW { int4 q; float sv; };
/* planar 1: the row in expert_ffn.h's planar blocks (CcExpert.planar; int4 per 64 only): the
 * thread's 16 weights are 16 bytes of block k0 / 64, their low nibbles (kq < 32) or high; planar 2:
 * a CUDA tier's int4 rows (weight 2j low) with each nibble v + 8 (moe_nib_xor) */
template<int WF>
__device__ __forceinline__ void hcg_fetch_w(HcgW<WF> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                            int gs, int ng, int n, int N, int k0, int K, int planar) {
    int kq = (threadIdx.x & 3) * 16;
    if (n >= N) { r.q = make_int4(0, 0, 0, 0); r.sv = 0.f; return; }
    if (WF == 1) { r.q = *reinterpret_cast<const int4 *>(W + (size_t)n * K + k0 + kq); r.sv = 1.f; }
    else if (WF == 4 && planar == 1) {
        r.q = *reinterpret_cast<const int4 *>(W + ((size_t)n * K + k0) / 2 + (kq & 31));
        r.sv = sc[(size_t)n * ng + (k0 + kq) / gs];
    } else {
        uint2 v = *reinterpret_cast<const uint2 *>(W + ((size_t)n * K + k0 + kq) / 2);
        if (WF == 4 && planar == 2) { v.x ^= 0x88888888u; v.y ^= 0x88888888u; }
        r.q = make_int4((int)v.x, (int)v.y, 0, 0);
        r.sv = WF == 4 ? sc[(size_t)n * ng + (k0 + kq) / gs] : 1.f;
    }
}
template<int WF>
__device__ __forceinline__ void hcg_store_w(__half (*Ws)[HCG_LDH], const HcgW<WF> &r, int planar) {
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    __align__(16) __half v[16];
    if (WF == 4 && planar == 1) {   /* 16 bytes, a nibble each: v + 8 */
        const uint8_t *b = reinterpret_cast<const uint8_t *>(&r.q);
        int sh = kq < 32 ? 0 : 4;
        #pragma unroll
        for (int j = 0; j < 16; j++) v[j] = __float2half_rn((float)((int)((b[j] >> sh) & 15u) - 8) * r.sv);
    } else if (WF == 1) {
        const int8_t *b = reinterpret_cast<const int8_t *>(&r.q);
        #pragma unroll
        for (int j = 0; j < 16; j++) v[j] = __int2half_rn((int)b[j]);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned bb = (((unsigned)(j < 4 ? r.q.x : r.q.y)) >> (8 * (j & 3))) & 255u;
            int lo = (int)(bb & 15u), hi = (int)(bb >> 4);
            float a = (float)(lo & 8 ? lo - 16 : lo), b = (float)(hi & 8 ? hi - 16 : hi);
            if (WF == 4) { a *= r.sv; b *= r.sv; }
            v[2 * j] = __float2half_rn(a); v[2 * j + 1] = __float2half_rn(b);
        }
    }
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]);
    dst[0] = *reinterpret_cast<const uint4 *>(&v[0]); dst[1] = *reinterpret_cast<const uint4 *>(&v[8]);
}
__device__ __forceinline__ void hcg_fetch_x(float4 (&xr4)[4], const void *__restrict__ x, int xld, const int *xr, int M, int k0) {
    const float *X = static_cast<const float *>(x);
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    if (row < M) {
        const float4 *src = reinterpret_cast<const float4 *>(X + (size_t)xr[row] * xld + k0 + kq);
        #pragma unroll
        for (int j = 0; j < 4; j++) xr4[j] = src[j];
    } else {
        #pragma unroll
        for (int j = 0; j < 4; j++) xr4[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}
/* Same 16 half operands and padding as hcg_store_x. Copy their bits directly. */
__device__ __forceinline__ void hcg_fetch_x(uint4 (&packed)[2], const void *__restrict__ x, int xld, const int *xr, int M, int k0) {
    const __half *X = static_cast<const __half *>(x);
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    if (row < M) {
        const uint4 *src = reinterpret_cast<const uint4 *>(X + (size_t)xr[row] * xld + k0 + kq);
        packed[0] = src[0];
        packed[1] = src[1];
    } else {
        packed[0] = packed[1] = make_uint4(0u, 0u, 0u, 0u);
    }
}
__device__ __forceinline__ void hcg_store_x(__half (*Xs)[HCG_LDH], const uint4 (&packed)[2]) {
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    uint4 *dst = reinterpret_cast<uint4 *>(&Xs[row][kq]);
    dst[0] = packed[0];
    dst[1] = packed[1];
}
__device__ __forceinline__ __half hcg_h(float f) { return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f)); }   /* a NaN stays one */
__device__ __forceinline__ void hcg_store_x(__half (*Xs)[HCG_LDH], const float4 (&xr4)[4]) {
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    __align__(16) __half v[16];
    #pragma unroll
    for (int j = 0; j < 4; j++) { v[4 * j] = hcg_h(xr4[j].x); v[4 * j + 1] = hcg_h(xr4[j].y); v[4 * j + 2] = hcg_h(xr4[j].z); v[4 * j + 3] = hcg_h(xr4[j].w); }
    uint4 *dst = reinterpret_cast<uint4 *>(&Xs[row][kq]);
    dst[0] = *reinterpret_cast<const uint4 *>(&v[0]); dst[1] = *reinterpret_cast<const uint4 *>(&v[8]);
}
/* WF 100: a GGUF's blocks (cuda_bd.cuh's float form, bdf_decode), the format in gs, the
 * decoders' table in sc: the thread's 16 weights are half of a 32-weight unit, decoded with
 * its scales and mins (weight = s * w - m) and rounded to f16, the scales in the weights */
template<> struct HcgW<100> { bd_u32 h[8]; };   /* the 16 weights in f16, two a word */
template<>
__device__ __forceinline__ void hcg_fetch_w<100>(HcgW<100> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                                 int gs, int ng, int n, int N, int k0, int K, int planar) {
    (void)ng; (void)planar;
    int kq = (threadIdx.x & 3) * 16;
    if (n >= N) {
        #pragma unroll
        for (int j = 0; j < 8; j++) r.h[j] = 0u;
        return;
    }
    const bd_u32 *tab = reinterpret_cast<const bd_u32 *>(sc);
    int t = gs - 100;
    bd_u32 B = __ldg(tab + BDT_BLK + t), T = __ldg(tab + BDT_BYTES + t);
    size_t rw = ((size_t)K / B * T + 3) / 4;
    const bd_u32 *Wr = reinterpret_cast<const bd_u32 *>(W) + (size_t)n * rw;
    if (bd_dec16h(t, Wr, (bd_u32)(k0 + kq), r.h)) return;   /* Q8_0 and the K-quants: their codes to f16 by their bits */
    float f[16];
    if (!bd_dec16(t, Wr, (bd_u32)(k0 + kq), tab, f)) {   /* the other common types: their 16, word loads */
        int wv[32]; float sA, mA, sB, mB;
        bdf_decode(gs, Wr, (bd_u32)((k0 + kq) >> 5), tab, wv, sA, mA, sB, mB);
        if ((kq >> 4) & 1) {
            #pragma unroll
            for (int j = 0; j < 16; j++) f[j] = sB * (float)wv[16 + j] - mB;
        } else {
            #pragma unroll
            for (int j = 0; j < 16; j++) f[j] = sA * (float)wv[j] - mA;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) r.h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1])));
}
template<>
__device__ __forceinline__ void hcg_store_w<100>(__half (*Ws)[HCG_LDH], const HcgW<100> &r, int planar) {
    (void)planar;
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]);
    dst[0] = make_uint4(r.h[0], r.h[1], r.h[2], r.h[3]); dst[1] = make_uint4(r.h[4], r.h[5], r.h[6], r.h[7]);
}
/* A GGUF's rows of a type known when the kernel is built (WF 200 + t; here Q8_0, Q4_K, Q5_K, Q6_K):
 * WF 100's steps for that type alone. The runtime type's kernel holds every decoder: Qwen3.6's
 * gate and up took 255 registers a thread, one block a multiprocessor, 115 ms at 1K tokens on
 * an RTX PRO 4000 (93 at 128 registers and two blocks) */
template<int T> struct HcgBt { static constexpr bd_u32 B = T == 8 ? 32u : 256u, BYTES = T == 8 ? 34u : T == 12 ? 144u : T == 13 ? 176u : 210u; };
#define HCG_BT(WF) \
template<> struct HcgW<WF> { bd_u32 h[8]; }; \
template<> __device__ __forceinline__ void hcg_fetch_w<WF>(HcgW<WF> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc, \
                                                        int gs, int ng, int n, int N, int k0, int K, int planar) { \
    (void)sc; (void)gs; (void)ng; (void)planar; \
    if (n >= N) { for (int j = 0; j < 8; j++) r.h[j] = 0u; return; } \
    constexpr int t = WF - 200; \
    size_t rw = ((size_t)K / HcgBt<t>::B * HcgBt<t>::BYTES + 3) / 4; \
    bd_dec16h(t, reinterpret_cast<const bd_u32 *>(W) + (size_t)n * rw, (bd_u32)(k0 + (threadIdx.x & 3) * 16), r.h); \
} \
template<> __device__ __forceinline__ void hcg_store_w<WF>(__half (*Ws)[HCG_LDH], const HcgW<WF> &r, int planar) { \
    (void)planar; \
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16; \
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]); \
    dst[0] = make_uint4(r.h[0], r.h[1], r.h[2], r.h[3]); dst[1] = make_uint4(r.h[4], r.h[5], r.h[6], r.h[7]); \
}
HCG_BT(208) HCG_BT(212) HCG_BT(213) HCG_BT(214)
#undef HCG_BT
/* the other types bd_dec16 decodes (Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S,
 * IQ4_XS), in floats rounded to f16 as WF 100 does them, the type known: Flint UD-Q3_K_XL's IQ3_S
 * and IQ4_XS experts */
#define HCG_BTF(WF) \
template<> struct HcgW<WF> { bd_u32 h[8]; }; \
template<> __device__ __forceinline__ void hcg_fetch_w<WF>(HcgW<WF> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc, \
                                                        int gs, int ng, int n, int N, int k0, int K, int planar) { \
    (void)gs; (void)ng; (void)planar; \
    if (n >= N) { for (int j = 0; j < 8; j++) r.h[j] = 0u; return; } \
    constexpr int t = WF - 200; \
    const bd_u32 *tab = reinterpret_cast<const bd_u32 *>(sc); \
    size_t rw = ((size_t)K / __ldg(tab + BDT_BLK + t) * __ldg(tab + BDT_BYTES + t) + 3) / 4; \
    float f[16]; \
    bd_dec16(t, reinterpret_cast<const bd_u32 *>(W) + (size_t)n * rw, (bd_u32)(k0 + (threadIdx.x & 3) * 16), tab, f); \
    for (int j = 0; j < 8; j++) r.h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1]))); \
} \
template<> __device__ __forceinline__ void hcg_store_w<WF>(__half (*Ws)[HCG_LDH], const HcgW<WF> &r, int planar) { \
    (void)planar; \
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16; \
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]); \
    dst[0] = make_uint4(r.h[0], r.h[1], r.h[2], r.h[3]); dst[1] = make_uint4(r.h[4], r.h[5], r.h[6], r.h[7]); \
}
HCG_BTF(210) HCG_BTF(211) HCG_BTF(216) HCG_BTF(217) HCG_BTF(218) HCG_BTF(220) HCG_BTF(221) HCG_BTF(222) HCG_BTF(223)
#undef HCG_BTF
#endif
/* the tiles' WF for a GGUF type fmt (100 + t): its own where one is built, else the runtime type's */
static inline int hcg_bt_wf(int fmt) {
    int t = fmt - 100;
    return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 20 || t == 21 ||
           t == 22 || t == 23 ? fmt + 100 : 100;
}
/* a launch of kernel K<WF> for a GGUF type fmt: its own tiles where built (hcg_bt_wf), else WF 100's */
#define HCG_BT_LAUNCH(K, fmt, grid, st, ...) do { \
    switch (hcg_bt_wf(fmt)) { \
    case 208: K<208><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 210: K<210><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 211: K<211><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 212: K<212><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 213: K<213><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 214: K<214><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 216: K<216><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 217: K<217><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 218: K<218><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 220: K<220><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 221: K<221><<<grid, 256, 0, st>>>(__VA_ARGS__); break; case 222: K<222><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    case 223: K<223><<<grid, 256, 0, st>>>(__VA_ARGS__); break; default: K<100><<<grid, 256, 0, st>>>(__VA_ARGS__); break; \
    } } while (0)
#if HCG_BODY
__device__ __forceinline__ bd_u32 hcg_i8_h2(bd_u32 u, bd_u32 sel) {
    return bd_h2u(__hsub2(bd_u2h(__byte_perm(u, 0x64646464u, sel)), __float2half2_rn(1152.f)));
}
template<int WF, bool PAIR_CODES>
__device__ __forceinline__ void hcg_store_w_tile(__half (*Ws)[HCG_LDH], const HcgW<WF> &r, int planar) {
    if constexpr (PAIR_CODES) {
        static_assert(WF == 1, "pair conversion requires signed INT8 row weights");
        // Each biased byte represents the exact FP16 integer 1024 + (code + 128).
        const int t = threadIdx.x;
        const bd_u32 words[] = {(bd_u32)r.q.x, (bd_u32)r.q.y, (bd_u32)r.q.z, (bd_u32)r.q.w};
        __align__(16) bd_u32 pairs[8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const bd_u32 biased = words[j] ^ 0x80808080u;
            pairs[2 * j] = hcg_i8_h2(biased, 0x5140u);
            pairs[2 * j + 1] = hcg_i8_h2(biased, 0x5342u);
        }
        uint4 *dst = reinterpret_cast<uint4 *>(&Ws[t >> 2][(t & 3) * 16]);
        dst[0] = *reinterpret_cast<const uint4 *>(&pairs[0]);
        dst[1] = *reinterpret_cast<const uint4 *>(&pairs[4]);
    } else {
        hcg_store_w<WF>(Ws, r, planar);
    }
}
#endif
/* A routed expert's epilogue on the tiles (CcMoe.act, esc_off): act 1 Inkling-2's SiTU-GLU with the caps a and b
 * (moe_glu's expression), gsc the gate's and up's scale outside the matrices and osc down's (0: none). The
 * default (all zero) is the plain silu(g) * u with no scale, the same expression as before. */
struct HcgEpi { int act; float a, b, gsc, osc; };
__device__ __forceinline__ float hcg_epi_glu(const HcgEpi &ep, float g, float u) {
    if (ep.gsc != 0.f) { g *= ep.gsc; u *= ep.gsc; }
    if (ep.act == 1) return ep.a * tanhf(g / ep.a) * (1.f / (1.f + expf(-g))) * ep.b * tanhf(u / ep.b);
    if (ep.act == 2) { g = fminf(g, ep.a); u = fminf(fmaxf(u, -ep.a), ep.a); }   /* the clamped SwiGLU (GLM-5.3's), its limit a */
    return (g / (1.f + expf(-g))) * u;
}
template<int WF, int NW, bool PACKED = false, bool PARTIAL_GLU = false, bool PAIR_CODES = false>
__device__ __forceinline__ void hcg_tile(float *__restrict__ Y, int yld, const int *yr, const void *__restrict__ X, int xld, const int *xr,
                                         int M, const uint8_t *const *W, const float *const *sc, int gs, int N, int K, int n0,
                                         int planar = 0, int kb = 0, int ke = -1, float *__restrict__ Yu = nullptr,
                                         HcgEpi ep = HcgEpi{0, 0.f, 0.f, 0.f, 0.f}) {
#if HCG_BODY
    using namespace nvcuda;
    constexpr int STG = (1 + NW) * TCG_BM * HCG_LDH * 2, EPI = NW * TCG_BM * (TCG_BN + 4) * 4;   /* bytes */
    __shared__ __align__(32) unsigned char sm[STG > EPI ? STG : EPI];
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[TCG_BN][HCG_LDH] = reinterpret_cast<__half (*)[TCG_BN][HCG_LDH]>(sm + TCG_BM * HCG_LDH * 2);
    int warp = threadIdx.x >> 5, rt = warp & 3, ch = warp >> 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NW][2];
    #pragma unroll
    for (int w = 0; w < NW; w++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[w][j], 0.f);
    int ng = WF == 4 ? (K + gs - 1) / gs : 1, n = n0 + (threadIdx.x >> 2);
    HcgW<WF> rw[NW];
    typename std::conditional<PACKED, uint4[2], float4[4]>::type rx;
    if (ke < 0) ke = K;
    hcg_fetch_x(rx, X, xld, xr, M, kb);
    #pragma unroll
    for (int w = 0; w < NW; w++) hcg_fetch_w<WF>(rw[w], W[w], sc[w], gs, ng, n, N, kb, K, planar);
    hcg_store_x(Xs, rx);
    #pragma unroll
    for (int w = 0; w < NW; w++) hcg_store_w_tile<WF, PAIR_CODES>(Ws[w], rw[w], planar);
    __syncthreads();
    for (int k0 = kb; k0 < ke; k0 += HCG_BK) {
        bool next = k0 + HCG_BK < ke;   /* block-uniform */
        if (next) {   /* in flight while the tensor cores work on this step */
            hcg_fetch_x(rx, X, xld, xr, M, k0 + HCG_BK);
            #pragma unroll
            for (int w = 0; w < NW; w++) hcg_fetch_w<WF>(rw[w], W[w], sc[w], gs, ng, n, N, k0 + HCG_BK, K, planar);
        }
        #pragma unroll
        for (int kk = 0; kk < HCG_BK / 16; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, &Xs[rt * 16][kk * 16], HCG_LDH);
            #pragma unroll
            for (int w = 0; w < NW; w++)
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                    wmma::load_matrix_sync(b, &Ws[w][ch * 32 + j * 16][kk * 16], HCG_LDH);
                    wmma::mma_sync(acc[w][j], a, b, acc[w][j]);
                }
        }
        __syncthreads();
        if (next) {
            hcg_store_x(Xs, rx);
            #pragma unroll
            for (int w = 0; w < NW; w++) hcg_store_w_tile<WF, PAIR_CODES>(Ws[w], rw[w], planar);
            __syncthreads();
        }
    }
    /* the fragments through shared memory (the staging, reused) to the rows they belong to */
    float *Cs = reinterpret_cast<float *>(sm);   /* [NW][64][TCG_BN + 4] */
    const int CL = TCG_BN + 4;
    #pragma unroll
    for (int w = 0; w < NW; w++) for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(Cs + (size_t)w * TCG_BM * CL + (rt * 16) * CL + ch * 32 + j * 16, acc[w][j], CL, wmma::mem_row_major);
    __syncthreads();
    for (int e = threadIdx.x; e < TCG_BM * TCG_BN; e += 256) {
        int r = e / TCG_BN, c = e - r * TCG_BN, nn = n0 + c;
        if (r >= M || nn >= N) continue;
        float g = Cs[r * CL + c];
        if (WF != 4 && WF < 100) g *= sc[0][nn];   /* int8 and int4 rows: the codes went in exact, the row's scale here */
        if (NW == 2) {
            float u = Cs[TCG_BM * CL + r * CL + c];
            if (WF != 4 && WF < 100) u *= sc[NW - 1][nn];
            if (PARTIAL_GLU) Yu[(size_t)yr[r] * yld + nn] = u;
            else g = hcg_epi_glu(ep, g, u);
        } else if (ep.osc != 0.f) g *= ep.osc;
        Y[(size_t)yr[r] * yld + nn] = g;
    }
#else
    (void)Y; (void)yld; (void)yr; (void)X; (void)xld; (void)xr; (void)M; (void)W; (void)sc; (void)gs; (void)N; (void)K; (void)n0; (void)planar;
    (void)kb; (void)ke; (void)Yu; (void)ep;
#endif
}
template<int WF, bool PACKED = false>
__global__ static void __launch_bounds__(256) hcg_dense_k(float *__restrict__ y, const void *__restrict__ x, const uint8_t *__restrict__ w,
                                                          const float *__restrict__ sc, int gs, int S, int I, int O, int kc) {
    COLI_PDL_WAIT();
    __shared__ int rows[TCG_BM];
    int m0 = blockIdx.y * TCG_BM, M = S - m0 < TCG_BM ? S - m0 : TCG_BM;
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + (threadIdx.x < M ? threadIdx.x : 0);
    __syncthreads();
    const uint8_t *W[1] = {w}; const float *Sc[1] = {sc};
    const int kb = (int)blockIdx.z * kc;   /* split K (hcg_split): this block's inputs, its partial sums at split z */
    hcg_tile<WF, 1, PACKED>(y + (size_t)blockIdx.z * S * O, O, rows, x, I, rows, M, W, Sc, gs, O, I, blockIdx.x * TCG_BN, 0, kb, I - kb < kc ? I : kb + kc);
}
/* A prompt chunk's rows of a block-format tensor through tiles four times hcg_tile's: 128 rows
 * x 128 outputs a block of 256 threads, K in steps of 64. Warp w: rows 64 (w & 1) .. + 63,
 * outputs 32 (w >> 1) .. + 31, 4 x 2 fragments: 32 products a step where hcg_tile's 64 x 64
 * does 8, so the weights' decoding, the inputs' rounding and the barriers weigh a quarter as
 * much, and every decoded weight serves 128 rows instead of 64. A thread decodes and rounds
 * two of hcg_tile's shares a step (rows t >> 2 and 64 + t >> 2, inputs 16 (t & 3) ..): the
 * same f16 values, each output's sums in fp32 over the same 16-wide steps. */
#define HCG2_BM 128
#define HCG2_BN 128
template<int WF>
__global__ static void __launch_bounds__(256) hcg2_dense_k(float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ w,
                                                           const float *__restrict__ sc, int gs, int S, int I, int O, int kc) {
    COLI_PDL_WAIT();
#if HCG_BODY
    using namespace nvcuda;
    __shared__ __align__(32) unsigned char sm[2 * HCG2_BM * HCG_LDH * 2];
    __shared__ int rows[HCG2_BM];
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm + HCG2_BM * HCG_LDH * 2);
    const int m0 = blockIdx.y * HCG2_BM, M = S - m0 < HCG2_BM ? S - m0 : HCG2_BM, n0 = blockIdx.x * HCG2_BN;
    if (threadIdx.x < HCG2_BM) rows[threadIdx.x] = m0 + ((int)threadIdx.x < M ? (int)threadIdx.x : 0);
    __syncthreads();
    const int warp = threadIdx.x >> 5, wr = warp & 1, wc = warp >> 1, nt = n0 + (threadIdx.x >> 2);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);
    HcgW<WF> rw0, rw1; float4 rx0[4], rx1[4];
    const int M1 = M - 64;   /* the rows of the second half (<= 0: none) */
    const int kb = (int)blockIdx.z * kc, ke = I - kb < kc ? I : kb + kc;   /* split K (hcg_split): this block's inputs */
    y += (size_t)blockIdx.z * S * O;   /* its partial sums */
    hcg_fetch_x(rx0, x, I, rows, M, kb); hcg_fetch_x(rx1, x, I, rows + 64, M1, kb);
    hcg_fetch_w<WF>(rw0, w, sc, gs, 1, nt, O, kb, I, 0); hcg_fetch_w<WF>(rw1, w, sc, gs, 1, nt + 64, O, kb, I, 0);
    hcg_store_x(Xs, rx0); hcg_store_x(Xs + 64, rx1);
    hcg_store_w<WF>(Ws, rw0, 0); hcg_store_w<WF>(Ws + 64, rw1, 0);
    __syncthreads();
    for (int k0 = kb; k0 < ke; k0 += HCG_BK) {
        bool next = k0 + HCG_BK < ke;   /* block-uniform */
        if (next) {   /* in flight while the tensor cores work on this step */
            hcg_fetch_x(rx0, x, I, rows, M, k0 + HCG_BK); hcg_fetch_x(rx1, x, I, rows + 64, M1, k0 + HCG_BK);
            hcg_fetch_w<WF>(rw0, w, sc, gs, 1, nt, O, k0 + HCG_BK, I, 0); hcg_fetch_w<WF>(rw1, w, sc, gs, 1, nt + 64, O, k0 + HCG_BK, I, 0);
        }
        #pragma unroll
        for (int kk = 0; kk < HCG_BK / 16; kk++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
            #pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Ws[wc * 32 + j * 16][kk * 16], HCG_LDH);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, &Xs[wr * 64 + i * 16][kk * 16], HCG_LDH);
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
            }
        }
        __syncthreads();
        if (next) {
            hcg_store_x(Xs, rx0); hcg_store_x(Xs + 64, rx1);
            hcg_store_w<WF>(Ws, rw0, 0); hcg_store_w<WF>(Ws + 64, rw1, 0);
            __syncthreads();
        }
    }
    /* each fragment through the warp's own 16 x 20 floats of the staging (free after the last
     * barrier) to its rows, inside the matrix */
    float *P = reinterpret_cast<float *>(sm) + warp * 16 * 20;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(P, acc[i][j], 20, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int r = wr * 64 + i * 16 + (e >> 4), c = n0 + wc * 32 + j * 16 + (e & 15);
                if (r < M && c < O) y[(size_t)(m0 + r) * O + c] = P[(e >> 4) * 20 + (e & 15)];
            }
            __syncwarp();
        }
#else
    (void)y; (void)x; (void)w; (void)sc; (void)gs; (void)S; (void)I; (void)O; (void)kc;
#endif
}
/* two narrow matrices of one x (up to 32 outputs each, one format and width: DeltaNet's b and a) in one pass of x: a
 * block 64 rows by 64 weight rows (the first 32 the first matrix's, the next 32 the second's), eight warps of 16 rows by
 * 32 outputs. Each output's f16 operands (hcg_fetch_x / hcg_fetch_w's) and its 16-wide steps in hcg2_dense_k's order:
 * the same sums. hcg2_dense_k gave each of them 128-output tiles of which 32 were the matrix's, and read x twice: a
 * 10675-token prompt on a Radeon 8060S 4.30 -> 4.28 s */
template<int WF>
__global__ static void __launch_bounds__(256) hcg2p_k(float *__restrict__ y0, float *__restrict__ y1, const float *__restrict__ x,
                                                      const uint8_t *__restrict__ w0, const uint8_t *__restrict__ w1,
                                                      const float *__restrict__ sc, int gs, int S, int I, int O0, int O1) {
    COLI_PDL_WAIT();
#if HCG_BODY
    using namespace nvcuda;
    __shared__ __align__(32) unsigned char sm[2 * 64 * HCG_LDH * 2];
    __shared__ int rows[64];
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm + 64 * HCG_LDH * 2);
    const int m0 = blockIdx.x * 64, M = S - m0 < 64 ? S - m0 : 64;
    if (threadIdx.x < 64) rows[threadIdx.x] = m0 + ((int)threadIdx.x < M ? (int)threadIdx.x : 0);
    __syncthreads();
    const int warp = threadIdx.x >> 5, wr = warp & 3, wc = warp >> 2, wrow = threadIdx.x >> 2;
    const uint8_t *wt = wrow < 32 ? w0 : w1;
    const int wn = wrow & 31, wN = wrow < 32 ? O0 : O1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    #pragma unroll
    for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[j], 0.f);
    HcgW<WF> rw; float4 rx[4];
    hcg_fetch_x(rx, x, I, rows, M, 0);
    hcg_fetch_w<WF>(rw, wt, sc, gs, 1, wn, wN, 0, I, 0);
    hcg_store_x(Xs, rx);
    hcg_store_w<WF>(Ws, rw, 0);
    __syncthreads();
    for (int k0 = 0; k0 < I; k0 += HCG_BK) {
        const bool next = k0 + HCG_BK < I;   /* block-uniform */
        if (next) {
            hcg_fetch_x(rx, x, I, rows, M, k0 + HCG_BK);
            hcg_fetch_w<WF>(rw, wt, sc, gs, 1, wn, wN, k0 + HCG_BK, I, 0);
        }
        #pragma unroll
        for (int kk = 0; kk < HCG_BK / 16; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, &Xs[wr * 16][kk * 16], HCG_LDH);
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, &Ws[wc * 32 + j * 16][kk * 16], HCG_LDH);
                wmma::mma_sync(acc[j], a, b, acc[j]);
            }
        }
        __syncthreads();
        if (next) {
            hcg_store_x(Xs, rx);
            hcg_store_w<WF>(Ws, rw, 0);
            __syncthreads();
        }
    }
    float *P = reinterpret_cast<float *>(sm) + warp * 16 * 20;
    const int lane = threadIdx.x & 31, O = wc ? O1 : O0;
    float *Y = wc ? y1 : y0;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        wmma::store_matrix_sync(P, acc[j], 20, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int r = wr * 16 + (e >> 4), c = j * 16 + (e & 15);
            if (r < M && c < O) Y[(size_t)(m0 + r) * O + c] = P[(e >> 4) * 20 + (e & 15)];
        }
        __syncwarp();
    }
#else
    (void)y0; (void)y1; (void)x; (void)w0; (void)w1; (void)sc; (void)gs; (void)S; (void)I; (void)O0; (void)O1;
#endif
}
/* x in f16 for the prompt GEMMs (hcm_gemm): a buffer a stream and device that keeps the last conversion, used again
 * when the caller vouched that x is unchanged since (g_bd_x_same: the chain's q, k and v; DeltaNet's qkv, z, b and a;
 * a hyper-connection's down and inject), as bd_xq_scratch keeps the GEMVs' quantized x. A stream's kernels run in
 * order, so the next conversion waits for the GEMM before it. COLI_CUDA_HCM_XH=0: a conversion every GEMM. */
static std::mutex g_hcm_xh_mu;
static struct { cudaStream_t st; int dev; void *p; size_t cap; BdXqHeld h; } g_hcm_xh[16];
static int g_hcm_xh_n;
static void *hcm_xh_scratch(cudaStream_t st, size_t bytes, BdXqHeld **held) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_HCM_XH"); on = !(e && *e == '0'); }
    int dev = -1;
    if (!on || !bytes || cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lk(g_hcm_xh_mu);
    auto &c = g_hcm_xh;
    int i = 0;
    while (i < g_hcm_xh_n && !(c[i].st == st && c[i].dev == dev)) i++;
    if (i == g_hcm_xh_n) { if (g_hcm_xh_n == 16) return nullptr; c[g_hcm_xh_n++] = {st, dev, nullptr, 0, {nullptr, 0, 0}}; }
    if (c[i].cap < bytes) {
        if (c[i].p && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(c[i].p);
        c[i].p = nullptr; c[i].cap = 0; c[i].h = {nullptr, 0, 0};
        if (cudaMalloc(&c[i].p, bytes) != cudaSuccess) { (void)cudaGetLastError(); c[i].p = nullptr; return nullptr; }
        c[i].cap = bytes;
    }
    *held = &c[i].h;
    return c[i].p;
}
static inline void hcm_xh_forget(cudaStream_t st) {
    std::lock_guard<std::mutex> lk(g_hcm_xh_mu);
    for (int i = 0; i < g_hcm_xh_n; i++) if (g_hcm_xh[i].st == st) g_hcm_xh[i].h = {nullptr, 0, 0};
}
/* cuda_chain.cu's cc_norm_k line for line (its bits), then each block's segment of y quantized as bdx_quant_k quantizes it
 * into gq (S rows of I = y_row, the GEMV's layout): a decode step's hyper-connection norm and its quantization in one
 * launch (coli_cuda_norm_q_async) */
__global__ static void __launch_bounds__(256) cc_norm_q_k(const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
                                                          CcNorm p, uint4 *gq, int gS) {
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
    __syncthreads();   /* the segment written: its blocks of 32 read back as bdx_quant_k reads them */
    const int I = p.y_row, nb = I / 32, qr = bd_xq_row(I), bps = p.D / 32;
    float *gdx = reinterpret_cast<float *>(gq + (size_t)gS * qr);
    int *gxs = reinterpret_cast<int *>(gdx + (size_t)gS * nb);
    for (int b = tid; b < bps; b += 256) bdx_quant_block(y + p.y_off + (size_t)row * p.y_row, I, row, j * bps + b, gq, gdx, gxs);
}
/* cc_norm_q_k over the S rows of y (y whole from y_off: y_seg D, y_row per_row D), y's quantization recorded in the stream's
 * scratch as bd_xq_quant's of y for the next GEMV of it (the caller's word that it follows at once); 0 not taken */
extern "C" int coli_cuda_norm_q_async(const float *x, const float *w, float *y, const CcNorm *p, void *stream) {
    if (!x || !y || !p || p->nseg < 1 || p->per_row < 1 || p->nseg % p->per_row || p->D > 8 * 256 || p->D % 32 || p->y_off ||
        p->y_seg != p->D || p->y_row != p->per_row * p->D || (!(p->flags & 2) && !w) || p->eps < 0.f) return 0;
    const int S = p->nseg / p->per_row, I = p->y_row;
    if (S > BD_GEMV_MAX_S || I % 32) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    BdXqHeld *h = nullptr;
    uint4 *gq = (uint4 *)bd_xq_scratch(st, bd_x_bytes(I, S), &h);
    if (!gq || !h) return 0;
    coli_launch(cc_norm_q_k, dim3((unsigned)p->nseg), 256, 0, st, x, w, y, *p, gq, S);
    if (!cuda_ok(cudaGetLastError(), "norm and quantization launch")) { *h = {nullptr, 0, 0}; return 0; }
    *h = {y, S, I};
    return 1;
}
/* cc_norm_q_k with the hyper-connection apply before it: segment (row, k) of y (stream k of the row, D floats) becomes
 * cc_hcapply4_k's (pe op CC_EW_HC_APPLY) or cc_combapply4_k's (CC_EW_COMBINE_HC_APPLY) values, written back, and those
 * are the norm's x: each element the apply's expressions (the same contractions), the sum, the tree, the products and
 * the quantization cc_norm_q_k's, so the same bits as the apply then cc_norm_q_k (a decode step's two launches a site) */
__device__ static float cc_an_sig(float x) { return 1.f / (1.f + expf(-x)); }   /* cuda_chain.cu's cc_sig */
__global__ static void __launch_bounds__(256) cc_apply_norm_q_k(float *__restrict__ hy, const float *__restrict__ a, const float *__restrict__ b,
                                                                const float *__restrict__ cb, const float *__restrict__ e, CcEw pe,
                                                                const float *__restrict__ w, float *__restrict__ y, CcNorm p, uint4 *gq, int gS) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    __shared__ __align__(16) float ys[8 * 256];   /* the segment's outputs, quantized from here (not read back from y) */
    int g = blockIdx.x;
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    int tid = threadIdx.x;
    float acc = 0.f;
    const bool pre = (p.flags & 8) != 0, wt = pre || !(p.flags & 2);
    const float av = a[pe.a_off + row * pe.C + j];   /* the stream's inject */
    const bool comb = pe.op == CC_EW_COMBINE_HC_APPLY;
    const float gt = comb && (pe.flags & 2) ? ((pe.flags & 4) ? cc_an_sig(e[pe.e_off + row * pe.e_row]) : 1.f) : 0.f;
    float xv[8], wv8[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = tid + 256 * k;
        float v = 0.f;
        if (i < p.D) {
            float t;
            if (comb) {
                t = 0.f;
                if (pe.flags & 1) t = b[pe.b_off + row * pe.D + i];
                if (pe.flags & 2) t = t + gt * cb[pe.c_off + row * pe.D + i];
            } else t = b[pe.b_off + row * pe.D + i];
            v = hy[xb + i];
            v += av * t;
            hy[xb + i] = v;
        }
        xv[k] = v;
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
        const float o = xv[k] * (pre ? wv8[k] : wv) * r * p.post;
        y[yb + i] = o;
        ys[i] = o;
    }
    __syncthreads();
    const int I = p.y_row, nb = I / 32, qr = bd_xq_row(I), bps = p.D / 32;
    float *gdx = reinterpret_cast<float *>(gq + (size_t)gS * qr);
    int *gxs = reinterpret_cast<int *>(gdx + (size_t)gS * nb);
    for (int bb = tid; bb < bps; bb += 256) bdx_quant_block_at(ys + 32 * bb, I, row, j * bps + bb, gq, gdx, gxs);
}
/* the apply of pe into hy then coli_cuda_norm_q_async's norm of hy's streams into y, one launch: pe's rows the norm's
 * (a segment a stream, p->x_row the streams' width, x = hy); 0 not taken */
extern "C" int coli_cuda_apply_norm_q_async(float *hy, const float *a, const float *b, const float *cb, const float *e, const CcEw *pe,
                                            const float *w, float *y, const CcNorm *p, void *stream) {
    if (!hy || !a || !y || !p || !pe || p->nseg < 1 || p->per_row < 1 || p->nseg % p->per_row || p->D > 8 * 256 || p->D % 32 ||
        p->y_off || p->y_seg != p->D || p->y_row != p->per_row * p->D || (!(p->flags & 2) && !w) || p->eps < 0.f) return 0;
    if (pe->op != CC_EW_HC_APPLY && pe->op != CC_EW_COMBINE_HC_APPLY) return 0;
    if (pe->C != p->per_row || pe->D != p->D || p->x_seg != p->D || p->x_row != pe->C * pe->D || p->x_off != pe->y_off ||
        (long long)pe->n != (long long)(p->nseg / p->per_row) * p->x_row) return 0;
    if (pe->op == CC_EW_HC_APPLY ? !b : (((pe->flags & 1) && !b) || ((pe->flags & 2) && !cb) || ((pe->flags & 4) && (pe->flags & 2) && !e)))
        return 0;
    const int S = p->nseg / p->per_row, I = p->y_row;
    if (S > BD_GEMV_MAX_S || I % 32) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    BdXqHeld *h = nullptr;
    uint4 *gq = (uint4 *)bd_xq_scratch(st, bd_x_bytes(I, S), &h);
    if (!gq || !h) return 0;
    coli_launch(cc_apply_norm_q_k, dim3((unsigned)p->nseg), 256, 0, st, hy, a, b, cb, e, *pe, w, y, *p, gq, S);
    if (!cuda_ok(cudaGetLastError(), "apply, norm and quantization launch")) { *h = {nullptr, 0, 0}; return 0; }
    *h = {y, S, I};
    return 1;
}
/* the chain's norm_half: the stream's f16 scratch for S rows of I floats at x, recorded as x's copy for the next f16 GEMM
 * of x (the caller writes the copy before it, on the stream); NULL where there is none */
extern "C" void *coli_cuda_hcm_x_publish(void *stream, const float *x, int S, int I) {
    if (!x || S < 1 || I < 1) return nullptr;
    cudaStream_t st = (cudaStream_t)stream;
    bd_xq_forget(st);   /* x's new values: no quantization of the old ones stays */
    BdXqHeld *hh = nullptr;
    void *p = hcm_xh_scratch(st, (size_t)S * I * 2, &hh);
    if (!p || !hh) return nullptr;
    *hh = {x, S, I};
    return p;
}
/* the types hcm_dense_k takes, I a multiple of their block; 0 elsewhere (the other tiles) */
static int hcm_type(int fmt, int I) {
    int tt = fmt - 100;
    if (tt == 8 || tt == 1 || tt == 30) return I % 32 ? 0 : tt;   /* Q8_0, F16, BF16 */
    if (tt == 12 || tt == 13 || tt == 14 || tt == 21 || tt == 22 || tt == 23) return I % 256 ? 0 : tt;   /* 22 IQ2_S: the routed experts' only (hcm_moe) */
    if (tt == 16 || tt == 17 || tt == 18) return I % 256 ? 0 : tt;   /* IQ2_XXS, IQ2_XS, IQ3_XXS: the routed experts' only */
    if (tt == 20) return I % 32 ? 0 : tt;   /* IQ4_NL */
    if (tt == 6 || tt == 7) return I % 32 ? 0 : tt;   /* Q5_0, Q5_1: the routed experts' only */
    if (tt == 42) return I % 64 ? 0 : tt;   /* Q2_0: the routed experts' only */
    if (tt == 40) return I % 64 ? 0 : tt;   /* NVFP4 (Inkling-2-Mini's GGUFs): the routed experts' only */
    if (tt == 39) return I % 32 ? 0 : tt;   /* MXFP4 (DeepSeek V4 Flash's UD GGUFs, two layers' down): the routed experts' only */
    return 0;
}
/* A prompt chunk's rows of a Q8_0, Q4_K, Q5_K, Q6_K, F16 or BF16 tensor through f16 mma.sync, the weights'
 * loads apart from their decoding. hcg2_dense_k decoded a step's weights as their words came
 * in, so a warp sat on its loads before it reached the step's products, at one block a
 * multiprocessor (158 registers, 37 KB): an RTX PRO 4000 issued a slot in five, 39 TFLOP/s.
 * Here the inputs go to f16 once a call (hcm_half_k, hcg_h's rounding) and into shared memory
 * by cp.async, three or four steps deep; a thread's raw weight words for step k + 1 load while
 * the tensor cores work on step k and turn into f16 after them (bd_dec16h's arithmetic, the
 * same values, the same sums as hcg2's), into the stage nobody reads. K in steps of 32; a
 * warp's 64 rows and WN outputs are 4 x WN / 8 products of 16 x 8 a k16, the fragments by
 * ldmatrix from rows of 64 bytes whose 16-byte chunks are swizzled by row. Integer tensor
 * cores (the inputs to int8 a block of 32, every product scaled per block after it) measured
 * no faster on that card and ten times the error: the scales are per element there, here per
 * weight once a tile. */
#define HCM_BK 32
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
#define HCM_BODY 1
#else
#define HCM_BODY 0
#endif
__global__ static void hcm_half_k(const float4 *__restrict__ x, uint2 *__restrict__ xh, long long n4) {
    COLI_PDL_WAIT();
#if HCM_BODY
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i];
    xh[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
#else
    (void)x; (void)xh; (void)n4;
#endif
}
#if HCM_BODY
/* the byte offset of row r's 16-byte chunk c in a 128 x 32 f16 tile: the chunks of rows 2j and
 * 2j + 1 xor j & 3, so an ldmatrix's eight rows of one chunk fall on all 32 banks */
__device__ __forceinline__ unsigned hcm_swz(int r, int c) { return (unsigned)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }
__device__ __forceinline__ void hcm_cp16(unsigned dst, const void *src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void hcm_ldm4(bd_u32 (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void hcm_mma(float (&c)[4], const bd_u32 (&a)[4], bd_u32 b0, bd_u32 b1) {
    /* not volatile: the scheduler may put the weights' decoding between the products */
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/* a thread's raw words for 16 weights e0 .. e0 + 15 of a row: loaded here, used by hcm_dec a
 * step later. A field at an even byte offset comes as the aligned words around it, the word
 * past its end only when it runs into it (bd_ldu's rule: a read never leaves the row) */
struct HcmRaw { bd_u32 r[12]; };
__device__ __forceinline__ void hcm_ld5(const bd_u32 *__restrict__ W, bd_u32 off, bd_u32 *o) {
    bd_u32 a = off >> 2;
    #pragma unroll
    for (int k = 0; k < 4; k++) o[k] = __ldg(W + a + k);
    o[4] = (off & 2u) ? __ldg(W + a + 4) : 0u;
}
template<int T>
__device__ __forceinline__ void hcm_fetch(HcmRaw &w, const bd_u32 *__restrict__ W, bd_u32 e0) {
    if (T == 1 || T == 30) {   /* F16, BF16: the 16 values, bytes 2 e0 .. 2 e0 + 31 */
        uint4 a = bd_w4(W, e0 >> 3), b = bd_w4(W, (e0 >> 3) + 1u);
        w.r[0] = a.x; w.r[1] = a.y; w.r[2] = a.z; w.r[3] = a.w; w.r[4] = b.x; w.r[5] = b.y; w.r[6] = b.z; w.r[7] = b.w;
    } else if (T == 12 || T == 13) {
        bd_u32 b = e0 >> 8, e = e0 & 255u, c = e >> 6, p = e & 31u, base = b * (T == 12 ? 144u : 176u);
        uint4 hd = bd_w4(W, base >> 4), q = bd_w4(W, (base + (T == 12 ? 16u : 48u) + 32u * c + p) >> 4);
        w.r[0] = hd.x; w.r[1] = hd.y; w.r[2] = hd.z; w.r[3] = hd.w; w.r[4] = q.x; w.r[5] = q.y; w.r[6] = q.z; w.r[7] = q.w;
        if (T == 13) { uint4 h = bd_w4(W, (base + 16u + p) >> 4); w.r[8] = h.x; w.r[9] = h.y; w.r[10] = h.z; w.r[11] = h.w; }
    } else if (T == 14) {
        bd_u32 b = e0 >> 8, e = e0 & 255u, n = e >> 7, r = e & 127u, base = b * 210u;
        hcm_ld5(W, base + 64u * n + (r & 63u), w.r);
        hcm_ld5(W, base + 128u + 32u * n + (r & 31u), w.r + 5);
        w.r[10] = __ldg(W + ((base + 192u + (e >> 4)) >> 2)); w.r[11] = __ldg(W + ((base + 208u) >> 2));
    } else if (T == 22) {   /* IQ2_S: the scale, the two chunks' grid indices and signs, their high bits, their 4-bit scale */
        bd_u32 b = e0 >> 8, e = e0 & 255u, k0 = e >> 3, base = b * 82u;
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + ((base + 2u + k0) >> 2)); w.r[2] = __ldg(W + ((base + 34u + k0) >> 2));
        w.r[3] = __ldg(W + ((base + 66u + (k0 >> 2)) >> 2)); w.r[4] = __ldg(W + ((base + 74u + (e >> 5)) >> 2));
    } else if (T == 23) {   /* IQ4_XS: the scale and the scales' words, the group's 16 bytes of nibbles (8-byte aligned) */
        bd_u32 b = e0 >> 8, base = b * 136u, q = base + 8u + 16u * ((e0 & 255u) >> 5);
        uint2 h = __ldg(reinterpret_cast<const uint2 *>(W + (base >> 2)));
        uint2 a = __ldg(reinterpret_cast<const uint2 *>(W + (q >> 2))), c = __ldg(reinterpret_cast<const uint2 *>(W + (q >> 2) + 2u));
        w.r[0] = h.x; w.r[1] = h.y; w.r[2] = a.x; w.r[3] = a.y; w.r[4] = c.x; w.r[5] = c.y;
    } else if (T == 20) {   /* IQ4_NL: the group's 16 bytes of nibbles (words around them), its scale */
        bd_u32 b = e0 >> 5, base = b * 18u;
        hcm_ld5(W, base + 2u, w.r);
        w.r[5] = __ldg(W + (base >> 2));
    } else if (T == 21) {   /* IQ3_S: the scale, four grid indices, their high bits, the signs, the group's scale nibble */
        bd_u32 b = e0 >> 8, e = e0 & 255u, k0 = e >> 2, base = b * 110u, oi = base + 2u + k0;
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (oi >> 2)); w.r[2] = (oi & 2u) ? __ldg(W + (oi >> 2) + 1u) : 0u;
        w.r[3] = __ldg(W + ((base + 66u + (k0 >> 3)) >> 2)); w.r[4] = __ldg(W + ((base + 74u + (e >> 3)) >> 2));
        w.r[5] = __ldg(W + ((base + 106u + (e >> 6)) >> 2));
    } else if (T == 40) {   /* NVFP4: blocks of 64 in 36 bytes, the four E4M3 scale bytes first, then group g's 8 bytes */
        bd_u32 b = e0 >> 6, base = b * 36u, o = base + 4u + 8u * ((e0 & 63u) >> 4);
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (o >> 2)); w.r[2] = __ldg(W + (o >> 2) + 1u);
    } else if (T == 39) {   /* MXFP4: the block's 17 bytes (its E8M0 scale, 16 of nibbles) in the five words around them */
        bd_u32 a = ((e0 >> 5) * 17u) >> 2;
        #pragma unroll
        for (int k = 0; k < 5; k++) w.r[k] = __ldg(W + a + (bd_u32)k);
        w.r[5] = 0u;
    } else if (T == 42) {   /* Q2_0: the scale, the 16 weights' four bytes of 2-bit codes (two words where they straddle) */
        bd_u32 b = e0 >> 6, base = b * 18u, o = base + 2u + ((e0 & 63u) >> 2);
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (o >> 2)); w.r[2] = (o & 2u) ? __ldg(W + (o >> 2) + 1u) : 0u;
    } else if (T == 16) {   /* IQ2_XXS: the scale, the sub-block's 8 bytes (four grid indices, then four ksigns indices and its scale) */
        bd_u32 b = e0 >> 8, base = b * 66u, o = base + 2u + 8u * ((e0 & 255u) >> 5);
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (o >> 2)); w.r[2] = __ldg(W + (o >> 2) + 1u);
        w.r[3] = (o & 2u) ? __ldg(W + (o >> 2) + 2u) : 0u;
    } else if (T == 17) {   /* IQ2_XS: the scale, the two chunks' 16-bit grid and ksigns indices, their scale byte */
        bd_u32 b = e0 >> 8, e = e0 & 255u, base = b * 74u, o = base + 2u + 2u * (e >> 3), oc = base + 66u + (e >> 5);
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (o >> 2)); w.r[2] = (o & 2u) ? __ldg(W + (o >> 2) + 1u) : 0u;
        w.r[3] = __ldg(W + (oc >> 2));
    } else if (T == 18) {   /* IQ3_XXS: the scale, the chunks' four grid indices, the sub-block's word of ksigns indices and scale */
        bd_u32 b = e0 >> 8, e = e0 & 255u, ib = e >> 5, base = b * 98u, o = base + 2u + 8u * ib + 2u * ((e & 31u) >> 3), oa = base + 66u + 4u * ib;
        w.r[0] = __ldg(W + (base >> 2)); w.r[1] = __ldg(W + (o >> 2)); w.r[2] = (o & 2u) ? __ldg(W + (o >> 2) + 1u) : 0u;
        w.r[3] = __ldg(W + (oa >> 2)); w.r[4] = (oa & 2u) ? __ldg(W + (oa >> 2) + 1u) : 0u;
    } else if (T == 6 || T == 7) {   /* Q5_0, Q5_1: the block's 16 bytes of nibbles (words around them), its scale (and min), its high bits */
        bd_u32 b = e0 >> 5, base = b * (T == 6 ? 22u : 24u), oh = base + (T == 6 ? 2u : 4u);
        hcm_ld5(W, oh + 4u, w.r);
        w.r[5] = __ldg(W + (base >> 2)); w.r[6] = __ldg(W + (oh >> 2)); w.r[7] = (oh & 2u) ? __ldg(W + (oh >> 2) + 1u) : 0u;
    } else {   /* Q8_0 */
        bd_u32 b = e0 >> 5, base = b * 34u;
        hcm_ld5(W, base + 2u + 16u * ((e0 >> 4) & 1u), w.r);
        w.r[5] = __ldg(W + (base >> 2));
    }
}
/* hcm_fetch's words as bd_dec16h's eight half2 */
template<int T>
__device__ __forceinline__ void hcm_dec(const HcmRaw &w, bd_u32 e0, bd_u32 *out, const bd_u32 *__restrict__ tab = nullptr) {
    if (T == 22) {   /* IQ2_S: two chunks of 8, each a grid row (bytes 8, 25, 43) with its signs, times d (0.5 + s) / 4 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, k0 = e >> 3, base = b * 82u;
        bd_u32 oq = base + 2u + k0, os = base + 34u + k0, oh = base + 66u + (k0 >> 2), oc = base + 74u + (e >> 5);
        bd_u32 q2 = w.r[1] >> ((oq & 2u) * 8u), s2b = w.r[2] >> ((os & 2u) * 8u), qh = w.r[3] >> ((oh & 3u) * 8u), sc = w.r[4] >> ((oc & 3u) * 8u);
        float d = bd_h2f(w.r[0] >> ((base & 2u) * 8u)) * (0.5f + (float)((sc >> (4u * ((e >> 4) & 1u))) & 15u)) * 0.25f;
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int ll = 0; ll < 2; ll++) {
            bd_u32 k = k0 + (bd_u32)ll, idx = ((q2 >> (8 * ll)) & 255u) | (((qh >> (2u * (k & 3u))) & 3u) << 8), sg = s2b >> (8 * ll);
            const uint2 gr = __ldg(reinterpret_cast<const uint2 *>(tab + BDT_IQ2S) + idx);   /* the row in one load */
            bd_codes_h(bdi_neg(gr.x, sg) ^ 0x80808080u, off, s2, z2, out + 4 * ll);
            bd_codes_h(bdi_neg(gr.y, sg >> 4) ^ 0x80808080u, off, s2, z2, out + 4 * ll + 2);
        }
        return;
    }
    if (T == 23) {   /* IQ4_XS: the group's 6-bit scale less 32 times d, each nibble's kvalue (bdi_kv4) */
        bd_u32 e = e0 & 255u, ib = e >> 5, sh = 4u * ((e >> 4) & 1u);
        bd_u32 ls = ((((w.r[1] >> (8u * (ib >> 1))) & 255u) >> (4u * (ib & 1u))) & 15u) | (((w.r[0] >> (16u + 2u * ib)) & 3u) << 4);
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(bd_h2f(w.r[0]) * (float)((int)ls - 32)), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) bd_codes_h((bd_u32)bdi_kv4(w.r[2 + k], (int)sh) ^ 0x80808080u, off, s2, z2, out + 2 * k);
        return;
    }
    if (T == 20) {   /* IQ4_NL: each nibble's kvalue (bdi_kv4) times d */
        bd_u32 b = e0 >> 5, base = b * 18u, o = base + 2u, sh = 4u * ((e0 >> 4) & 1u);
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(bd_h2f(w.r[5] >> ((base & 2u) * 8u))), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++)
            bd_codes_h((bd_u32)bdi_kv4(__funnelshift_r(w.r[k], w.r[k + 1], (o & 2u) * 8u), (int)sh) ^ 0x80808080u, off, s2, z2, out + 2 * k);
        return;
    }
    if (T == 21) {   /* IQ3_S: four grid rows of 4 (bytes 1..15, odd) with their signs, times d (1 + 2 s) */
        bd_u32 b = e0 >> 8, e = e0 & 255u, k0 = e >> 2, base = b * 110u, oi = base + 2u + k0, oh = base + 66u + (k0 >> 3);
        bd_u32 os = base + 74u + (e >> 3), oc = base + 106u + (e >> 6);
        bd_u32 i4 = __funnelshift_r(w.r[1], w.r[2], (oi & 2u) * 8u), hb = ((w.r[3] >> ((oh & 3u) * 8u)) >> (k0 & 7u)) & 15u;
        bd_u32 sg = w.r[4] >> ((os & 2u) * 8u), sc = (w.r[5] >> ((oc & 3u) * 8u)) >> (4u * ((e >> 5) & 1u));
        float d = bd_h2f(w.r[0] >> ((base & 2u) * 8u)) * (float)(1u + 2u * (sc & 15u));
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            bd_u32 idx = ((i4 >> (8 * l)) & 255u) | (((hb >> l) & 1u) << 8);
            bd_codes_h(bdi_neg(__ldg(tab + BDT_IQ3S + idx), sg >> (4 * l)) ^ 0x80808080u, off, s2, z2, out + 2 * l);
        }
        return;
    }
    if (T == 16 || T == 17) {   /* IQ2_XXS, IQ2_XS: two chunks of 8, each a grid row with its ksigns, times d (0.5 + s) / 4 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, base = b * (T == 16 ? 66u : 74u), q, sc, l0;
        if (T == 16) {   /* the sub-block's grid indices (a byte each) and its word of four 7-bit ksigns indices, the scale on top */
            bd_u32 o = base + 2u + 8u * (e >> 5);
            q = __funnelshift_r(w.r[1], w.r[2], (o & 2u) * 8u); sc = __funnelshift_r(w.r[2], w.r[3], (o & 2u) * 8u);
            l0 = (e & 31u) >> 3;
        } else {         /* the two chunks' 16-bit words (a 9-bit grid index, a 7-bit ksigns index), the scale nibble */
            bd_u32 o = base + 2u + 2u * (e >> 3), oc = base + 66u + (e >> 5);
            q = __funnelshift_r(w.r[1], w.r[2], (o & 2u) * 8u); sc = w.r[3] >> ((oc & 3u) * 8u + 4u * ((e >> 4) & 1u));
            l0 = 0u;
        }
        float d = bd_h2f(w.r[0] >> ((base & 2u) * 8u)) * (0.5f + (float)(T == 16 ? sc >> 28 : sc & 15u)) * 0.25f;
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int ll = 0; ll < 2; ll++) {
            bd_u32 l = l0 + (bd_u32)ll, gi, si;
            if (T == 16) { gi = BDT_IQ2XXS / 2u + ((q >> (8u * l)) & 255u); si = (sc >> (7u * l)) & 127u; }
            else { bd_u32 qv = (q >> (16 * ll)) & 0xffffu; gi = BDT_IQ2XS / 2u + (qv & 511u); si = qv >> 9; }
            const uint2 gr = __ldg(reinterpret_cast<const uint2 *>(tab) + gi);   /* the row in one load */
            const bd_u32 sg = __ldg(tab + BDT_KSIGNS + si);
            bd_codes_h(bdi_neg(gr.x, sg) ^ 0x80808080u, off, s2, z2, out + 4 * ll);
            bd_codes_h(bdi_neg(gr.y, sg >> 4) ^ 0x80808080u, off, s2, z2, out + 4 * ll + 2);
        }
        return;
    }
    if (T == 18) {   /* IQ3_XXS: two chunks of 8, each two grid rows of 4 with its ksigns, times d (0.5 + s) / 2 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, ib = e >> 5, l0 = (e & 31u) >> 3, base = b * 98u;
        bd_u32 o = base + 2u + 8u * ib + 2u * l0, oa = base + 66u + 4u * ib;
        bd_u32 qw = __funnelshift_r(w.r[1], w.r[2], (o & 2u) * 8u), a = __funnelshift_r(w.r[3], w.r[4], (oa & 2u) * 8u);
        float d = bd_h2f(w.r[0] >> ((base & 2u) * 8u)) * (0.5f + (float)(a >> 28)) * 0.5f;
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int ll = 0; ll < 2; ll++) {
            const bd_u32 l = l0 + (bd_u32)ll, sg = __ldg(tab + BDT_KSIGNS + ((a >> (7u * l)) & 127u));
            const bd_u32 g0 = __ldg(tab + BDT_IQ3XXS + ((qw >> (16 * ll)) & 255u)), g1 = __ldg(tab + BDT_IQ3XXS + ((qw >> (16 * ll + 8)) & 255u));
            bd_codes_h(bdi_neg(g0, sg) ^ 0x80808080u, off, s2, z2, out + 4 * ll);
            bd_codes_h(bdi_neg(g1, sg >> 4) ^ 0x80808080u, off, s2, z2, out + 4 * ll + 2);
        }
        return;
    }
    if (T == 6 || T == 7) {   /* Q5_0, Q5_1: a nibble and a high bit each, less 16 then times d (Q5_0), times d plus m (Q5_1) */
        bd_u32 b = e0 >> 5, base = b * (T == 6 ? 22u : 24u), oh = base + (T == 6 ? 2u : 4u), o = oh + 4u, hf = (e0 >> 4) & 1u;
        bd_u32 qh = __funnelshift_r(w.r[6], w.r[7], (oh & 2u) * 8u) >> (16u * hf), dm = w.r[5] >> ((base & 2u) * 8u);
        __half2 off = __float2half2_rn(T == 6 ? 1040.f : 1024.f), s2 = __float2half2_rn(bd_h2f(dm)),
                m2 = __float2half2_rn(T == 6 ? 0.f : bd_h2f(dm >> 16));
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 h4 = (qh >> (4u * k)) & 15u, hb = ((h4 & 1u) << 4) | ((h4 & 2u) << 11) | ((h4 & 4u) << 18) | ((h4 & 8u) << 25);
            bd_codes_h(((__funnelshift_r(w.r[k], w.r[k + 1], (o & 2u) * 8u) >> (4u * hf)) & 0x0F0F0F0Fu) | hb, off, s2, m2, out + 2 * k);
        }
        return;
    }
    if (T == 39) {   /* MXFP4: each nibble's e2m1 value doubled (bdi_km4) times the E8M0 scale halved; byte j of the 16 holds
                      * weight j (low nibble) and 16 + j (high), cuda_bd.cuh's T == 39 step */
        const bd_u32 base = (e0 >> 5) * 17u, r0 = base & 3u, sh = 4u * ((e0 >> 4) & 1u), x8 = (w.r[0] >> (8u * r0)) & 255u;
        __half2 off = __float2half2_rn(1152.f), z2 = __float2half2_rn(0.f),
                s2 = __float2half2_rn(__uint_as_float(x8 < 2u ? (0x00200000u << x8) : ((x8 - 1u) << 23)));
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const bd_u32 r = r0 + 1u + 4u * (bd_u32)k, wd = __funnelshift_r(w.r[r >> 2], w.r[(r >> 2) + 1u], (r & 3u) * 8u);
            bd_codes_h((bd_u32)bdi_km4(wd, (int)sh) ^ 0x80808080u, off, s2, z2, out + 2 * k);
        }
        return;
    }
    if (T == 40) {   /* NVFP4: each nibble's e2m1 value doubled (bdi_km4) times its group's E4M3 scale halved; byte j of the
                      * group's 8 holds weight j (low nibble) and 8 + j (high), the GEMVs' order (cuda_bd.cuh's T == 40 step) */
        const bd_u32 g = (e0 & 63u) >> 4;
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(bdi_ue4m3h((w.r[0] >> (8u * g)) & 255u)), z2 = __float2half2_rn(0.f);
        bd_codes_h((bd_u32)bdi_km4(w.r[1], 0) ^ 0x80808080u, off, s2, z2, out);
        bd_codes_h((bd_u32)bdi_km4(w.r[2], 0) ^ 0x80808080u, off, s2, z2, out + 2);
        bd_codes_h((bd_u32)bdi_km4(w.r[1], 4) ^ 0x80808080u, off, s2, z2, out + 4);
        bd_codes_h((bd_u32)bdi_km4(w.r[2], 4) ^ 0x80808080u, off, s2, z2, out + 6);
        return;
    }
    if (T == 42) {   /* Q2_0: code - 1, times d; a byte's four codes to a word's four bytes */
        bd_u32 b = e0 >> 6, base = b * 18u, o = base + 2u + ((e0 & 63u) >> 2);
        bd_u32 q4 = __funnelshift_r(w.r[1], w.r[2], (o & 2u) * 8u);
        __half2 off = __float2half2_rn(1025.f), s2 = __float2half2_rn(bd_h2f(w.r[0] >> ((base & 2u) * 8u))), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 x = (q4 >> (8 * k)) & 255u;
            bd_codes_h((x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u, off, s2, z2, out + 2 * k);
        }
        return;
    }
    if (T == 1) {
        #pragma unroll
        for (int k = 0; k < 8; k++) out[k] = w.r[k];
    } else if (T == 30) {
        #pragma unroll
        for (int k = 0; k < 8; k++) out[k] = bd_bf2h2(w.r[k]);
    } else if (T == 12 || T == 13) {
        bd_u32 e = e0 & 255u, c = e >> 6, pos = e & 63u, hi = pos >= 32u, g = 2u * c + hi, sh = hi ? 4u : 0u;
        uint4 hd = make_uint4(w.r[0], w.r[1], w.r[2], w.r[3]);
        uint2 sm = bdi_k4sm(hd, g);
        float d = bd_h2f(hd.x) * (float)sm.x, m = bd_h2f(hd.x >> 16) * (float)sm.y;
        __half2 off = __float2half2_rn(1024.f), s2 = __float2half2_rn(d), m2 = __float2half2_rn(-m);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 v = (w.r[4 + k] >> sh) & 0x0F0F0F0Fu;
            if (T == 13) v |= ((w.r[8 + k] >> g) & 0x01010101u) << 4;
            bd_codes_h(v, off, s2, m2, out + 2 * k);
        }
    } else if (T == 14) {
        bd_u32 b = e0 >> 8, e = e0 & 255u, n = e >> 7, r = e & 127u, base = b * 210u;
        bd_u32 o1 = base + 64u * n + (r & 63u), o2 = base + 128u + 32u * n + (r & 31u), os = base + 192u + (e >> 4), od = base + 208u;
        bd_u32 ns = 4u * (r >> 6), hs = 2u * (r >> 5);
        float d = bd_h2f(w.r[11] >> ((od & 2u) * 8u)) * (float)(int)(signed char)((w.r[10] >> ((os & 3u) * 8u)) & 0xffu);
        __half2 off = __float2half2_rn(1056.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 ql = __funnelshift_r(w.r[k], w.r[k + 1], (o1 & 2u) * 8u), qh = __funnelshift_r(w.r[5 + k], w.r[6 + k], (o2 & 2u) * 8u);
            bd_codes_h(((ql >> ns) & 0x0F0F0F0Fu) | (((qh >> hs) & 0x03030303u) << 4), off, s2, z2, out + 2 * k);
        }
    } else {
        bd_u32 b = e0 >> 5, base = b * 34u, o1 = base + 2u + 16u * ((e0 >> 4) & 1u);
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(bd_h2f(w.r[5] >> ((base & 2u) * 8u))), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) bd_codes_h(__funnelshift_r(w.r[k], w.r[k + 1], (o1 & 2u) * 8u) ^ 0x80808080u, off, s2, z2, out + 2 * k);
    }
}
#endif
/* The tiles, BM x BN a block of eight warps of 64 rows x WN outputs: 128 x 128 (WN 32, two blocks
 * a multiprocessor, 40 KB), 128 x 256 and 256 x 128 (WN 64, one, 64 and 80 KB): a taller tile
 * decodes each weight fewer times (S / BM), a wider one loads each input fewer times (O / BN),
 * and a 64-wide warp takes twice the products a fragment load. A step's fragments load one
 * group of products ahead of the products that take them. blockIdx.z: the inputs kc * z .. of
 * a split K, its partial sums into its own S x O of y. */
template<int BM, int BN> struct HcmTile {   /* 40, 64 and 80 KB of shared memory */
    static constexpr int WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8, NW = BN / 128, NX = BM / 64;
    static constexpr int XS = BM == 128 && BN == 128 ? 3 : 4;                    /* the inputs' stages */
    static constexpr int XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2, SMEM = XS * XB + 2 * WB;
    static constexpr int MINB = (BM == 128 && BN == 128) || BM == 64 ? 2 : 1;
};
/* GLU: w the gate and wu the up projection, O their outputs; the block's weight rows alternate
 * eight of the gate's and the same eight of the up's, so a warp's n8 tiles j and j + 1 hold the
 * gate and the up of the same outputs, and y gets silu(gate) * up (cc_ew's CC_EW_SWIGLU). */
/* hcm_dense_k's body: rows m0 .. m0 + M - 1 of xh (or xrows[0 .. M), A.ldx halves apart) against the
 * weight rows from n0 (A.rw words a row), inputs kb0 .. + nk steps, into y's rows m0 .. (or yrows[]),
 * A.ldy floats apart */
struct HcmArgs {
    float *y; int ldy; const int *yrows;
    const __half *xh; int ldx; const int *xrows;
    int m0, M, n0, kb0, nk;
    const bd_u32 *w, *wu; int rw, O;
    const bd_u32 *tab;   /* the decoders' table (bd_table): IQ2_S's grid */
    const float *hn; float fc;   /* MIX: the hyper-connection read's normalized streams (rows of 4 O) and its divisor */
    HcgEpi ep;           /* a routed expert's activation and scales (hcm_moe; zero: silu(g) * u, no scale) */
    /* MIX with mr: hn not written, each value from the residual's streams as the norm makes it: hn points at them
     * (rows mrow floats apart), ((x wv) r) post, wv = 1 + w (madd1) or w (mw: the norm's weights, 4 O), r = mr[row 4 + b] */
    const float *mr, *mw; float mpost; int mrow, madd1;
};
/* MIX (BN 128): Qwen3.8's hyper-connection read's up projection and its mix in one pass. The block's
 * weight rows are four streams' 32 outputs from n0 (row b O + n0 + i, output i of stream b, O the
 * stream's width), and the epilogue gives y (rows of O) = sum over b of sigmoid(the product) times
 * hn's stream b at the output, divided by fc: cuda_chain.cu's CC_EW_HC_MIX of the products, in its order */
template<int T, int BM, int BN, bool GLU, bool MIX = false>
__device__ __forceinline__ void hcm_body(const HcmArgs &A) {
#if HCM_BODY
    using TL = HcmTile<BM, BN>;
    static_assert(!MIX || (BN == 128 && !GLU), "the mix takes four streams of 32 outputs a block");
    constexpr int XS = TL::XS, XB = TL::XB, WB = TL::WB, NJ = TL::NJ, NW = TL::NW, NX = TL::NX, WN = TL::WN, WR = TL::WR;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    unsigned char *Wsm = hcm_sm + XS * XB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm), ws0 = xs0 + XS * XB;
    const int m0 = A.m0, n0 = A.n0, M = A.M, kb0 = A.kb0, nk = A.nk, rw = A.rw, O = A.O;
    const bd_u32 *__restrict__ w = A.w, *__restrict__ wu = A.wu;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp % WR, wc = warp / WR;
    const int lr = t >> 1, lh = t & 1;   /* the thread's weights: outputs lr + 128 q, inputs 16 lh .. of a step */
    bool live_w[NW]; const bd_u32 *Wr[NW];
    #pragma unroll
    for (int q = 0; q < NW; q++) {
        const int c = lr + 128 * q;
        if (GLU) {   /* block row c: tile c >> 3, the gate's on even tiles, the up's on odd */
            const int orow = (n0 >> 1) + ((c >> 4) << 3) + (c & 7);
            live_w[q] = orow < O;
            Wr[q] = ((c >> 3) & 1 ? wu : w) + (size_t)(live_w[q] ? orow : 0) * rw;
        } else if (MIX) {   /* stream c >> 5's output n0 + (c & 31) */
            live_w[q] = n0 + (c & 31) < O;
            Wr[q] = w + (size_t)(live_w[q] ? (c >> 5) * O + n0 + (c & 31) : 0) * rw;
        } else { live_w[q] = n0 + c < O; Wr[q] = w + (size_t)(live_w[q] ? n0 + c : 0) * rw; }
    }
    /* the thread's NX of a step's 4 BM input chunks: rows (t >> 2) + 64 q, chunk t & 3 */
    const int xr = t >> 2, xc = t & 3;
    if constexpr (MIX) {   /* the epilogue's hn lines (a row's four streams at n0, 128 bytes each) asked into L2 now, under the products */
        for (int i = t; i < 4 * M; i += 256) {
            const int r = i >> 2;
            const size_t row = (size_t)(A.yrows ? A.yrows[r] : m0 + r);
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(A.hn + row * (size_t)(A.mr ? A.mrow : 4 * O) + (size_t)(i & 3) * O + n0));
        }
    }
    const __half *Xp[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = xr + 64 * q < M;
        const int rr = xl[q] ? xr + 64 * q : 0;
        Xp[q] = A.xh + (size_t)(A.xrows ? A.xrows[rr] : m0 + rr) * A.ldx + kb0 + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }
    #define HCM_LDX(st_, kb_) do { \
        _Pragma("unroll") for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (st_) * XB + xd[q], Xp[q] + (size_t)(kb_) * HCM_BK, xl[q]); \
    } while (0)
    float acc[4][NJ][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) {
        if (s < nk) HCM_LDX(s, s);
        asm volatile("cp.async.commit_group;\n");
    }
    HcmRaw raw[NW];
    #pragma unroll
    for (int q = 0; q < NW; q++) for (int k = 0; k < 12; k++) raw[q].r[k] = 0u;
    #define HCM_FETCH(kb_) do { \
        _Pragma("unroll") for (int q = 0; q < NW; q++) \
            if (live_w[q]) hcm_fetch<T>(raw[q], Wr[q], (bd_u32)(kb0 + (kb_) * HCM_BK + lh * 16)); \
    } while (0)
    #define HCM_STW(st_, kb_) do { \
        _Pragma("unroll") for (int q = 0; q < NW; q++) { \
            bd_u32 h_[8]; hcm_dec<T>(raw[q], (bd_u32)(kb0 + (kb_) * HCM_BK + lh * 16), h_, A.tab); \
            unsigned char *d_ = Wsm + (st_) * WB; \
            *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr + 128 * q, 2 * lh)) = make_uint4(h_[0], h_[1], h_[2], h_[3]); \
            *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr + 128 * q, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]); \
        } \
    } while (0)
    HCM_FETCH(0);
    HCM_STW(0, 0);
    if (nk > 1) HCM_FETCH(1);
    /* the lanes' ldmatrix rows: A's 16 rows and two chunks, B's 8 outputs of two tiles and two chunks */
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();   /* step kb's inputs and weights are in; step kb - 1's stages are free */
        {
            int nx = kb + XS - 1;
            if (nx < nk) HCM_LDX(nx % XS, nx);
            asm volatile("cp.async.commit_group;\n");
        }
        const unsigned xb = xs0 + (kb % XS) * XB, wb = ws0 + (kb & 1) * WB;
        bd_u32 a[2][4], b[2][NJ / 2][4];
        #pragma unroll
        for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
        hcm_ldm4(a[0], xb + hcm_swz(wr * 64 + ar, ac));
        #pragma unroll
        for (int q = 0; q < 8; q++) {   /* group q: k16 kk = q >> 2, rows i = q & 3 */
            const int kk = q >> 2, i = q & 3;
            if (q < 7) hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
            if (q == 0) {
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
            }
            #pragma unroll
            for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
            if (q == 2) {
                /* step kb + 1's words (loaded during step kb - 1) into the other stage, among the
                 * products; past the last step a stage nobody reads, the words still the last */
                HCM_STW((kb + 1) & 1, kb + 1);
                if (kb + 2 < nk) HCM_FETCH(kb + 2);
            }
        }
    }
    #undef HCM_LDX
    #undef HCM_STW
    #undef HCM_FETCH
    /* if constexpr: each instantiation keeps only its own store (a GLU or MIX one had the plain
     * store after its return, which nvcc warned unreachable, #128-D, once a GLU instantiation) */
    if constexpr (GLU) {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < NJ; j += 2)
                #pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8), c = (n0 >> 1) + (((wc * WN + j * 8) >> 4) << 3) + tig * 2;
                    if (r >= M) continue;
                    float *yr = A.y + (size_t)(A.yrows ? A.yrows[r] : m0 + r) * A.ldy + c;
                    float g0 = acc[i][j][e], g1 = acc[i][j][e + 1];
                    float v0 = hcg_epi_glu(A.ep, g0, acc[i][j + 1][e]), v1 = hcg_epi_glu(A.ep, g1, acc[i][j + 1][e + 1]);
                    if (c + 1 < O && !(O & 1)) *reinterpret_cast<float2 *>(yr) = make_float2(v0, v1);
                    else { if (c < O) yr[0] = v0; if (c + 1 < O) yr[1] = v1; }
                }
    } else if constexpr (MIX) {   /* the products' sigmoids through shared memory, 128 rows at a time, then each output's four streams in order */
        asm volatile("cp.async.wait_all;\n");
        float (*sg)[129] = reinterpret_cast<float (*)[129]>(hcm_sm);
        /* PR rows a pass: 64 for a 128-row tile, whose sigmoids then fit the main loop's 40 KB, two blocks a multiprocessor */
        constexpr int PR = BM == 128 ? 64 : 128;
        #pragma unroll
        for (int pass = 0; pass < (BM + PR - 1) / PR; pass++) {
            __syncthreads();   /* the main loop's stages, or the pass before, read */
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < NJ; j++)
                    #pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        const int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8) - PR * pass, cl = wc * WN + j * 8 + tig * 2;
                        if (r < 0 || r >= PR) continue;
                        sg[r][cl] = 1.f / (1.f + expf(-acc[i][j][e]));
                        sg[r][cl + 1] = 1.f / (1.f + expf(-acc[i][j][e + 1]));
                    }
            __syncthreads();
            const int dd = t & 31;
            for (int k = 0; k < PR / 8; k++) {
                const int rl = (t >> 5) + 8 * k, r = PR * pass + rl;
                if (r >= M || n0 + dd >= O) continue;
                const size_t row = (size_t)(A.yrows ? A.yrows[r] : m0 + r);
                const float *hr = A.hn + row * (size_t)(A.mr ? A.mrow : 4 * O) + n0 + dd;
                float v = 0.f;
                if (A.mr) {   /* the norm's own expression for each of the row's four values */
                    #pragma unroll
                    for (int b = 0; b < 4; b++) {
                        const float wk = A.mw[(size_t)b * O + n0 + dd], wv = A.madd1 ? 1.f + wk : wk;
                        const float hv = hr[(size_t)b * O] * wv * A.mr[row * 4 + b] * A.mpost;
                        v += sg[rl][b * 32 + dd] * hv;
                    }
                } else {
                    #pragma unroll
                    for (int b = 0; b < 4; b++) v += sg[rl][b * 32 + dd] * hr[(size_t)b * O];
                }
                A.y[row * A.ldy + n0 + dd] = v / A.fc;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < NJ; j++)
                #pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * WN + j * 8 + tig * 2;
                    if (r >= M) continue;
                    float *yr = A.y + (size_t)(A.yrows ? A.yrows[r] : m0 + r) * A.ldy + c;
                    float v0 = acc[i][j][e], v1 = acc[i][j][e + 1];
                    if (A.ep.osc != 0.f) { v0 *= A.ep.osc; v1 *= A.ep.osc; }   /* down's scale outside the matrix (hcm_moe) */
                    if (c + 1 < O && !(O & 1)) *reinterpret_cast<float2 *>(yr) = make_float2(v0, v1);
                    else { if (c < O) yr[0] = v0; if (c + 1 < O) yr[1] = v1; }
                }
    }
#else
    (void)A;
#endif
}
template<int T, int BM, int BN, bool GLU>
__global__ static void __launch_bounds__(256, (HcmTile<BM, BN>::MINB)) hcm_dense_k(float *__restrict__ y, const __half *__restrict__ xh,
                                                                             const bd_u32 *__restrict__ w, const bd_u32 *__restrict__ wu,
                                                                             int rw, int S, int I, int O, int kc, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
    const int m0 = blockIdx.y * BM, kb0 = blockIdx.z * kc;
    HcmArgs A = {y + (size_t)blockIdx.z * S * O, O, nullptr, xh, I, nullptr, m0, S - m0 < BM ? S - m0 : BM, (int)blockIdx.x * BN, kb0,
                 (I - kb0 < kc ? I - kb0 : kc) / HCM_BK, w, wu, rw, O, tab};
    hcm_body<T, BM, BN, GLU>(A);
}
/* hcm_body's MIX: a hyper-connection read's up projection of S rows and its mix (rows of O = H outputs); grid
 * x = H / 32, y = S / BM */
template<int T, int BM>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB)) hcm_mix_k(float *__restrict__ y, const __half *__restrict__ xh,
        const bd_u32 *__restrict__ w, int rw, int S, int I, int H, const float *__restrict__ hn, float fc, const bd_u32 *__restrict__ tab,
        const float *__restrict__ mr, const float *__restrict__ mw, float mpost, int mrow, int madd1) {
    COLI_PDL_WAIT();
    const int m0 = blockIdx.y * BM;
    HcmArgs A = {y, H, nullptr, xh, I, nullptr, m0, S - m0 < BM ? S - m0 : BM, (int)blockIdx.x * 32, 0, I / HCM_BK, w, nullptr, rw, H, tab, hn, fc};
    A.mr = mr; A.mw = mw; A.mpost = mpost; A.mrow = mrow; A.madd1 = madd1;
    hcm_body<T, BM, 128, false, true>(A);
}
/* a split K's partial sums, in the order of the splits */
__global__ static void hcm_sum_k(float *__restrict__ y, const float *__restrict__ p, long long n, int ns) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    for (int z = 1; z < ns; z++) v += p[(size_t)z * n + i];
    y[i] = v;
}
/* hcg_dense_k's and hcg2_dense_k's split K, as hcm_gemm's: a call with fewer blocks than the
 * multiprocessors take (per_sm each) splits its inputs up to a wave, 512 inputs a split at
 * least, at most 8, in whole blocks of 256 (a GGUF's super-block); the splits' partial sums
 * in scratch, then hcm_sum_k. A narrow output over long rows was a few blocks down every
 * input: Qwen3.8's hyper-connection read (10240 x 320, int8) at 235 rows, 20 blocks, 172 us
 * on an RTX PRO 4000. COLI_CUDA_HCG_SPLIT=n: n splits always (1 none). */
struct HcgPart { float *yp; void *scr; int ns, kc; cudaError_t scratch_error = cudaSuccess; };
static HcgPart hcg_part(const DeviceContext *ctx, float *y, long long blocks, int per_sm, int S, int I, int O, int can, cudaStream_t st,
                        int projections = 1) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)   /* the f16 tiles are off there (hcg_ok) */
    (void)ctx; (void)blocks; (void)per_sm; (void)S; (void)O; (void)can; (void)st; (void)projections;
    HcgPart h = {y, nullptr, 1, I};
    return h;
#else
    static int force = -1;
    if (force < 0) { const char *e = getenv("COLI_CUDA_HCG_SPLIT"); force = e && *e ? atoi(e) : 0; if (force < 0) force = 0; }
    HcgPart h = {y, nullptr, 1, I};
    const long long slots = (long long)ctx->sms * per_sm;
    int ns = 1;
    if (force > 0) ns = force;
    else if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 512 ? f : I / 512); }
    if (ns > 8) ns = 8;
    if (!can || ns <= 1 || I < 512) return h;
    int kc = ((I + ns - 1) / ns + 255) / 256 * 256;
    if (kc >= I) return h;
    ns = (I + kc - 1) / kc;
    h.scratch_error = cudaMallocAsync(&h.scr, (size_t)ns * S * O * projections * sizeof(float), st);
    if (h.scratch_error != cudaSuccess) {
        (void)cudaGetLastError(); h.scr = nullptr; return h;
    }
    h.yp = (float *)h.scr; h.ns = ns; h.kc = kc;
    return h;
#endif
}
static void hcg_part_sum(const HcgPart &h, float *y, int S, int O, cudaStream_t st) {
    if (h.ns <= 1) return;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && !defined(COLI_GPU_PORTABLE_ONLY)
    const long long ny = (long long)S * O;
    hcm_sum_k<<<(unsigned)((ny + 255) / 256), 256, 0, st>>>(y, h.yp, ny, h.ns);
    (void)cudaFreeAsync(h.scr, st);
#else
    (void)y; (void)S; (void)O; (void)st;
#endif
}
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && !defined(COLI_GPU_PORTABLE_ONLY)   /* HIP has no carveout attribute; hcm_gemm is off there */
template<int T, int BM, int BN, bool GLU = false>
static void hcm_launch(dim3 g, cudaStream_t st, float *y, const __half *xh, const bd_u32 *w, int rw, int S, int I, int O, int kc,
                       const bd_u32 *wu = nullptr, const bd_u32 *tab = nullptr) {
    constexpr int smem = HcmTile<BM, BN>::SMEM;
    static unsigned set = 0;   /* the devices this kernel's attributes are on */
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 32 && !(set & (1u << dev))) {   /* past 48 KB; 128 x 128's two blocks a multiprocessor */
        cudaFuncSetAttribute(hcm_dense_k<T, BM, BN, GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(hcm_dense_k<T, BM, BN, GLU>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        set |= 1u << dev;
    }
    hcm_dense_k<T, BM, BN, GLU><<<g, 256, smem, st>>>(y, xh, w, wu, rw, S, I, O, kc, tab);
}
#endif
/* hcm_dense_k for a block tensor's S rows: the inputs in f16 (and a split K's partial sums) in
 * scratch the stream allocates and frees in its own order. COLI_CUDA_HCM_TILE and
 * COLI_CUDA_HCM_SPLIT (2 ..) force a tile and a split K. 0: not taken. COLI_CUDA_BD_HCM=0 keeps
 * the other tiles. */
static thread_local int t_hcd_nomem;   /* hcm_gemm answered 0 for memory, not for the tensor's type */
static int hcm_gemm(DeviceContext *ctx, ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st,
                    ColiCudaTensor *tu = nullptr, bool pub = false, const __half *xg = nullptr) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; (void)t; (void)y; (void)x; (void)S; (void)st; (void)tu; (void)pub; (void)xg; return 0;
#else
    static int on = -1, ftile = 0, fsplit = 0;
    if (on < 0) {
        const char *e = getenv("COLI_CUDA_BD_HCM"); on = !(e && *e == '0');
        e = getenv("COLI_CUDA_HCM_TILE"); ftile = e ? atoi(e) : 0;      /* 1, 2, 3: this tile always */
        e = getenv("COLI_CUDA_HCM_SPLIT"); fsplit = e ? atoi(e) : 0;    /* this split always */
    }
    int tt = hcm_type(t->fmt, t->I);
    /* the routed experts' types (hcm_moe): hcm_launch has no dense tiles of them; Q2_0 has (Prism ML's ternary files are
     * all of it: Ternary-Bonsai-2-9B's 2670-token prompt 1196 -> 2704 tok/s on an RTX PRO 4000, the same tokens) */
    if (tt == 22 || tt == 40 || tt == 39 || tt == 16 || tt == 17 || tt == 18 || tt == 6 || tt == 7) tt = 0;
    if (tt == 21 && !bd_table(ctx)) tt = 0;   /* IQ3_S's grid: the decoders' table */
    if (!on || !tt || ctx->compute_major < 8 || S <= BD_GEMV_MAX_S) return 0;
    const int I = t->I, O = t->O, glu = tu != nullptr, OB = glu ? 2 * O : O;   /* OB: the blocks' weight rows */
    if (glu && (tu->fmt != t->fmt || tu->I != I || tu->O != O || tu->row_words != t->row_words || tu->device != t->device)) return 0;
    /* the tile: COLI_CUDA_HCM_TILE 1 (128 x 128), 2 (128 x 256), 3 (256 x 128), 4 (64 x 128, up to 64
     * rows: hcg_dense_k's 64 x 64 without a split took 1.5-1.7 times as long). Past 128 rows 256 x
     * 128: on an RTX PRO 4000 (70 W, its clock down to 1.4 GHz under these products) a 2048 x 7680
     * Q4_K at 512 rows 71 TFLOP/s against 61 for 128 x 128 and 67 for 128 x 256, Q6_K 61 against 44:
     * each weight decoded half as often. Its K split in two while that still makes one wave
     * (7680 x 2048: 229 us against 250; three splits, past a wave, 283) */
    int tile = ftile >= 1 && ftile <= 4 ? ftile : S <= 64 ? 4 : S > 128 ? 3 : 1;
    if ((tile == 2 || tile == 3) && ctx->smem_optin < (size_t)(tile == 2 ? HcmTile<128, 256>::SMEM : HcmTile<256, 128>::SMEM)) tile = 1;
    const int BMt = tile == 3 ? 256 : tile == 4 ? 64 : 128, BNt = tile == 2 ? 256 : 128;
    /* fewer blocks than the multiprocessors' slots: K split up to a wave, 512 inputs a split at
     * least (a 2048 x 40 heads' gate was one block down 64 steps, 44 us whatever the rows) */
    const long long blocks = (long long)((OB + BNt - 1) / BNt) * ((S + BMt - 1) / BMt), slots = (long long)ctx->sms * (tile == 1 || tile == 4 ? 2 : 1);
    int ns = 1;
    if (glu) ns = 1;   /* the epilogue's silu needs the whole sums */
    else if (fsplit > 0) ns = fsplit;
    else if (blocks < slots) {
        long long f = slots / blocks;
        ns = (int)(f < I / 512 ? f : I / 512);
        if (ns > 8) ns = 8;
        if (ns < 1) ns = 1;
    }
    int kc = ((I + ns - 1) / ns + 255) / 256 * 256;   /* a split: whole blocks of 256 */
    if (kc > I) kc = I;
    ns = (I + kc - 1) / kc;
    size_t n = (size_t)S * I, part = ns > 1 ? (size_t)ns * S * O * sizeof(float) : 0;
    BdXqHeld *hh = nullptr;
    /* xg: the caller's f16 rows (matmul_h), else the stream's f16 x, kept for the next GEMM of the same x */
    void *xs = xg ? (void *)xg : hcm_xh_scratch(st, n * 2, &hh);
    /* pub: x's published copy alone (x's floats never written: cc_norm_r), else not taken, nothing launched */
    if (pub && !xg && !(xs && hh && hh->x == x && hh->S == S && hh->I == I)) return 0;
    size_t sb = xs ? part : n * 2 + part;
    void *scr = NULL;
    if (sb && cudaMallocAsync(&scr, sb + 256, st) != cudaSuccess) {
        /* a full card: no splits (their partial sums are the larger part), and without x's bytes either the caller's
         * GEMV, whose kernels a decode step has loaded. Not the float tiles: their first launch on a card with 11 MiB
         * free was refused for memory and every launch after it failed (the chain called the device lost). */
        (void)cudaGetLastError(); scr = NULL;
        ns = 1; kc = I; part = 0; sb = xs ? 0 : n * 2;
        if (sb && cudaMallocAsync(&scr, sb + 256, st) != cudaSuccess) { (void)cudaGetLastError(); t_hcd_nomem = 1; return 0; }
    }
    long long n4 = (long long)(n / 4);
    void *xdst = xs ? xs : scr;
    if (!pub && !xg && !(xs && g_bd_x_same && hh->x == x && hh->S == S && hh->I == I)) {
        hcm_half_k<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(xdst), n4);
        if (xs) *hh = {x, S, I};
    }
    float *yp = ns > 1 ? (xs ? reinterpret_cast<float *>(scr) : reinterpret_cast<float *>((char *)scr + ((n * 2 + 255) / 256) * 256)) : y;
    dim3 gq((unsigned)((OB + BNt - 1) / BNt), (unsigned)((S + BMt - 1) / BMt), (unsigned)ns);
    const bd_u32 *wv = (const bd_u32 *)t->weights, *wuv = glu ? (const bd_u32 *)tu->weights : nullptr;
    const __half *xh = (const __half *)xdst;
    #define HCM_GO2(BM_, BN_, G_) do { switch (tt) { \
        case 1: hcm_launch<1, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 30: hcm_launch<30, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 8: hcm_launch<8, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 12: hcm_launch<12, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 13: hcm_launch<13, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 23: hcm_launch<23, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 20: hcm_launch<20, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        case 21: hcm_launch<21, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv, bd_table(ctx)); break; \
        case 42: hcm_launch<42, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; \
        default: hcm_launch<14, BM_, BN_, G_>(gq, st, yp, xh, wv, t->row_words, S, I, O, kc, wuv); break; } } while (0)
    #define HCM_GO(BM_, BN_) do { if (glu) HCM_GO2(BM_, BN_, true); else HCM_GO2(BM_, BN_, false); } while (0)
    if (tile == 3) HCM_GO(256, 128); else if (tile == 2) HCM_GO(128, 256); else if (tile == 4) HCM_GO(64, 128); else HCM_GO(128, 128);
    #undef HCM_GO
    #undef HCM_GO2
    if (ns > 1) {
        long long ny = (long long)S * O;
        hcm_sum_k<<<(unsigned)((ny + 255) / 256), 256, 0, st>>>(y, yp, ny, ns);
    }
    cudaError_t le = cudaGetLastError();
    if (scr) (void)cudaFreeAsync(scr, st);
    return cuda_ok(le, "f16 block gemm launch");
#endif
}
/* A hyper-connection read's up projection and mix in one pass (hcm_mix_k): mixed (S rows of H) =
 * sum over the 4 streams b of sigmoid(x t^T at output b H + d) times hn (S rows of 4 H) there, divided
 * by fc, cuda_chain.cu's matmul then CC_EW_HC_MIX with the same bits. The product's rows (t: 4 H
 * outputs of a block type hcm_dense_k takes) are never written: 84 MB a 2048-row chunk of Qwen3.8,
 * then read again. 1 done, -1 not taken (another type, few rows, a K the tiles would split), 0 a failure */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
static void *hcm_scr_get(DeviceContext *ctx, cudaStream_t st, size_t need) {
    if (ctx->hcm_lent.p && ctx->hcm_lent.st == st && ctx->hcm_lent.cap >= need) return ctx->hcm_lent.p;
    int k = -1;
    for (int i = 0; i < 4 && k < 0; i++) if (ctx->hcm_scr[i].p && ctx->hcm_scr[i].st == st) k = i;
    if (k >= 0 && ctx->hcm_scr[k].cap >= need) return ctx->hcm_scr[k].p;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return nullptr; }
    if (k >= 0) {
        /* a larger call than the stream's first (a prompt's chunks in one group after a chunk alone): the scratch grows.
         * It stayed at its first size and each larger call asked cudaMallocAsync, which a card full of experts refused:
         * the group then ran chunk by chunk (324 of 480 on 7.4 GiB of free VRAM, a 12564-token prompt). The stream's
         * kernels that read the old one end first. */
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
        (void)cudaFree(ctx->hcm_scr[k].p);
        ctx->hcm_scr[k].p = nullptr; ctx->hcm_scr[k].cap = 0;
    }
    for (int i = 0; i < 4 && k < 0; i++) if (!ctx->hcm_scr[i].p) k = i;
    if (k < 0) return nullptr;
    size_t cap = need < ((size_t)8 << 20) ? ((size_t)8 << 20) : need;
    void *p = nullptr;
    if (cudaMalloc(&p, cap) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    ctx->hcm_scr[k].st = st; ctx->hcm_scr[k].p = p; ctx->hcm_scr[k].cap = cap;
    return p;
}
#endif

/* the streams' scratch back to the card (hcm_scr_get grows it again at the next call that needs it), each stream's
 * kernels done first; the bytes freed */
/* A caller's device memory as the scratch of the stream's calls while it lends it (p NULL: no more), before the
 * stream's own: a chain's long prompt lends a part of what it borrows from its expert arena, where the card's free
 * memory is a few MiB short of a group's (an 8 GB card, 24 MiB asked and 19-27 free: 163-241 of 280 layer steps
 * chunk by chunk). The caller ends the stream's work before it takes the room back. */
extern "C" int coli_cuda_hcm_scratch_lend(int device, void *stream, void *p, size_t bytes) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx) return 0;
    ctx->hcm_lent.st = (cudaStream_t)stream; ctx->hcm_lent.p = p; ctx->hcm_lent.cap = p ? bytes : 0;
    return 1;
}
extern "C" size_t coli_cuda_hcm_scratch_trim(int device) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    size_t n = 0;
    for (int i = 0; i < 4; i++) {
        if (!ctx->hcm_scr[i].p) continue;
        if (cudaStreamSynchronize(ctx->hcm_scr[i].st) != cudaSuccess) { (void)cudaGetLastError(); continue; }
        (void)cudaFree(ctx->hcm_scr[i].p);
        n += ctx->hcm_scr[i].cap;
        ctx->hcm_scr[i].st = nullptr; ctx->hcm_scr[i].p = nullptr; ctx->hcm_scr[i].cap = 0;
    }
    return n;
}
static int hcmix_go(ColiCudaTensor *t, float *mixed, const float *x, const float *hn, int S, int H, int C, float fc, void *stream,
                    const float *mr, const float *mw, float mpost, int mrow, int madd1);
extern "C" int coli_cuda_tensor_gemm_hcmix_async(ColiCudaTensor *t, float *mixed, const float *x, const float *hn, int S, int H, int C,
                                                 float fc, void *stream) {
    return hcmix_go(t, mixed, x, hn, S, H, C, fc, stream, nullptr, nullptr, 1.f, 0, 0);
}
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
static int pfg_upmix(DeviceContext *ctx, ColiCudaTensor *t, float *mixed, const float *x, const void *R, int R_row, const float *r,
                     const float *w, float post, int add1, int S, int H, int C, float fc, cudaStream_t st, int rh);
#endif
/* the mix from the residual's streams R (rows R_row values apart: floats, or BF16 bits where rh) and the norm's r (4 a row)
 * and weights (4 H): hn never written (cc_norm_r), each of its values the norm's expression; a prompt chunk's rows only.
 * -1 not taken */
extern "C" int coli_cuda_tensor_gemm_hcmix_r_async(ColiCudaTensor *t, float *mixed, const float *x, const void *R, int R_row, const float *r,
                                                   const float *w, float post, int add1, int S, int H, int C, float fc, void *stream, int rh) {
#if defined(COLI_GPU_PORTABLE_ONLY)
    (void)t; (void)mixed; (void)x; (void)R; (void)R_row; (void)r; (void)w; (void)post; (void)add1; (void)S; (void)H; (void)C; (void)fc; (void)stream; (void)rh;
    return -1;
#elif defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#if HCG_BODY
    if (fault_injected()) return 0;
    if (!t || !mixed || !x || !R || !r || !w || R_row < C * H || S <= BD_GEMV_MAX_S) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return -1;
    return pfg_upmix(ctx, t, mixed, x, R, R_row, r, w, post, add1, S, H, C, fc, (cudaStream_t)stream, rh);
#else
    (void)t; (void)mixed; (void)x; (void)R; (void)R_row; (void)r; (void)w; (void)post; (void)add1; (void)S; (void)H; (void)C; (void)fc; (void)stream; (void)rh;
    return -1;
#endif
#else
    if ((rh & 3) || !R || !r || !w || R_row < C * H || S <= BD_GEMV_MAX_S) return -1;   /* 4 (a publish asked): none here */
    return hcmix_go(t, mixed, x, (const float *)R, S, H, C, fc, stream, r, w, post, R_row, add1);
#endif
}
static int hcmix_go(ColiCudaTensor *t, float *mixed, const float *x, const float *hn, int S, int H, int C, float fc, void *stream,
                    const float *mr, const float *mw, float mpost, int mrow, int madd1) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)t; (void)mixed; (void)x; (void)hn; (void)S; (void)H; (void)C; (void)fc; (void)stream; (void)mr; (void)mw; (void)mpost; (void)mrow; (void)madd1;
    return -1;
#else
    if (fault_injected()) return 0;
    if (!t || !mixed || !x || !hn || C != 4 || H < 32 || H % 32 || t->O != C * H || ((uintptr_t)x & 15)) return -1;
    static int on = -1;   /* COLI_CUDA_HCMIX=0: the matmul and the mix apart */
    if (on < 0) { const char *e = getenv("COLI_CUDA_HCMIX"); on = !(e && *e == '0'); }
    DeviceContext *ctx = find_ctx(t->device);
    if (!on || !select_ctx(ctx) || t->fmt < 100) return -1;
    if (S <= BD_GEMV_MAX_S && mr) return -1;
    if (S <= BD_GEMV_MAX_S) {   /* a decode step's or a verify's rows: the GEMV's products and the mix in one launch */
        /* COLI_CUDA_HCMIX_DEC=0: the GEMV and the ew apart (the same bits); never where bd_tensor_gemv takes the float
         * form (COLI_CUDA_BD_FLOAT=1, GQ_EXACT=1) */
        static int dec = -1;
        if (dec < 0) {
            const char *e = getenv("COLI_CUDA_HCMIX_DEC"), *f = getenv("COLI_CUDA_BD_FLOAT"), *q = getenv("GQ_EXACT");
            dec = !(e && *e == '0') && !(f && *f == '1') && !(q && *q == '1');
        }
        const int bt = t->fmt - 100;
        if (!dec || !bd_fmt_ok(t->fmt) || !bdi_has(bt) || t->I % 32 || t->I % BD_BLK[bt]) return -1;
        const bd_u32 *tab = bd_table(ctx), *wv = (const bd_u32 *)t->weights;
        if (!tab) return -1;   /* bd_tensor_gemv's own condition */
        cudaStream_t st = (cudaStream_t)stream;
        const size_t smax = ctx->smem_optin ? ctx->smem_optin : 48 * 1024;
        int r = -1;
        switch (bt) {
#define BD_HX_CASE(T_) case T_: r = bd_gemv_hcmix_launch<T_>(mixed, x, wv, tab, t->I, H, (int)t->row_words, S, hn, fc, smax, st); break;
            BD_HX_CASE(6) BD_HX_CASE(7) BD_HX_CASE(8) BD_HX_CASE(10) BD_HX_CASE(11) BD_HX_CASE(12) BD_HX_CASE(13) BD_HX_CASE(14)
            BD_HX_CASE(16) BD_HX_CASE(17) BD_HX_CASE(18) BD_HX_CASE(19) BD_HX_CASE(20) BD_HX_CASE(21) BD_HX_CASE(22) BD_HX_CASE(23)
            BD_HX_CASE(29) BD_HX_CASE(42)
#undef BD_HX_CASE
            default: break;
        }
        if (r < 0) return -1;
        return cuda_ok(cudaGetLastError(), "GEMV and mix launch") ? 1 : 0;
    }
    int tt = hcm_type(t->fmt, t->I);
    if (tt == 22 || tt == 42 || tt == 40 || tt == 39 || tt == 16 || tt == 17 || tt == 18 || tt == 6 || tt == 7) tt = 0;   /* hcm_gemm's dense types alone */
    if (tt == 21 && !bd_table(ctx)) tt = 0;
    if (!tt || ctx->compute_major < 8 || S <= BD_GEMV_MAX_S || t->I % HCM_BK) return -1;
    /* hcm_gemm's tile (256 rows past 128) and no K split: that is when it would split K, a block's
     * sums are the whole K */
    /* 128-row tiles past 128 rows too, two blocks a multiprocessor: the epilogue in 64-row passes fits the main loop's
     * 40 KB, and a block's mix runs under the other's products (Qwen4-35B-A3B on an RTX PRO 4000, an 88k-token prompt:
     * 1126 -> 948 ms of hcm_mix_k, the same bits). COLI_CUDA_HCMIX_BM=256: 256-row tiles past 128 rows, one a
     * multiprocessor */
    static int bm128 = -1;
    if (bm128 < 0) { const char *e = getenv("COLI_CUDA_HCMIX_BM"); bm128 = !(e && atoi(e) == 256); }
    const int big = !bm128 && S > 128 && ctx->smem_optin >= (size_t)HcmTile<256, 128>::SMEM, BMt = big ? 256 : 128;
    const long long blocks = (long long)(C * H / 128) * ((S + BMt - 1) / BMt), slots = (long long)ctx->sms * (big ? 1 : 2);
    if (blocks < slots && t->I / 512 >= 2) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t n = (size_t)S * t->I, need = n * 2 + 256;
    void *scr = hcm_scr_get(ctx, st, need);
    int scr_tmp = 0;
    if (!scr) {
        /* no memory for the scratch is not a lost device: not taken, the caller's matmul and mix apart (a 4 GB card full
         * to the last MiB answered 0 here, and the chain gave the prompt to the CPU) */
        if (cudaMallocAsync(&scr, need, st) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
        scr_tmp = 1;
    }
    long long n4 = (long long)(n / 4);
    hcm_half_k<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(scr), n4);
    dim3 g((unsigned)(H / 32), (unsigned)((S + BMt - 1) / BMt));
    const bd_u32 *wv = (const bd_u32 *)t->weights, *tab = bd_table(ctx);
    const __half *xh = (const __half *)scr;
    #define HCMIX_GO(T_, BM_) do { \
        constexpr size_t pr_ = BM_ == 128 ? 64 : 128, sm_ = HcmTile<BM_, 128>::SMEM > pr_ * 129 * 4 ? HcmTile<BM_, 128>::SMEM : pr_ * 129 * 4; \
        static unsigned set_ = 0; int dev_ = 0; (void)cudaGetDevice(&dev_); \
        if (dev_ < 32 && !(set_ & (1u << dev_))) { \
            cudaFuncSetAttribute(hcm_mix_k<T_, BM_>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_); \
            cudaFuncSetAttribute(hcm_mix_k<T_, BM_>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            (void)cudaGetLastError(); set_ |= 1u << dev_; } \
        hcm_mix_k<T_, BM_><<<g, 256, sm_, st>>>(mixed, xh, wv, t->row_words, S, t->I, H, hn, fc, tab, mr, mw, mpost, mrow, madd1); } while (0)
    #define HCMIX_T(BM_) do { switch (tt) { \
        case 1: HCMIX_GO(1, BM_); break;   case 30: HCMIX_GO(30, BM_); break; case 8: HCMIX_GO(8, BM_); break; \
        case 12: HCMIX_GO(12, BM_); break; case 13: HCMIX_GO(13, BM_); break; case 23: HCMIX_GO(23, BM_); break; \
        case 20: HCMIX_GO(20, BM_); break; case 21: HCMIX_GO(21, BM_); break; default: HCMIX_GO(14, BM_); break; } } while (0)
    if (big) HCMIX_T(256); else HCMIX_T(128);
    #undef HCMIX_T
    #undef HCMIX_GO
    cudaError_t le = cudaGetLastError();
    if (scr_tmp) (void)cudaFreeAsync(scr, st);
    return cuda_ok(le, "f16 block gemm and mix launch") ? 1 : 0;
#endif
}
static int hcg_ok(const DeviceContext *ctx);
/* a prompt chunk's rows of a block-format tensor: the f16 tiles (hcg_tile WF 100), I a
 * multiple of 64; 0 where the device has no f16 fragments (the GEMV takes them) */
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
/* A prompt chunk's rows of a GGUF block matrix on gfx11's matrix cores (RDNA3 / 3.5: gfx1100-1103, gfx1150, gfx1151):
 * the weights decoded to f16 (hcg_fetch_w<100>'s values: bd_dec16h, bd_dec16, bdf_decode) and x rounded to f16, each in
 * rows of I + 64 halves (a row of a multiple of 4 KB keeps landing on the same memory channels), then pfg's f16 GEMM:
 * 128 x 256 tiles (128 x 128 under 1024 outputs), eight waves of 64 x 64, the weights streamed from memory once a group
 * of 8 row tiles, FP32 sums. Radeon 8060S, 2048 rows: Q6_K 2560 x 6144 4.60 -> 1.42 ms of GEMM, 10240 x 2560 4.83 ->
 * 2.39, Q8_0 320 x 10240 2.05 -> 0.48 (128 x 128 tiles from 256 outputs). Rounding-level against the rocWMMA tiles (the same f16 operands, the k order
 * another). COLI_CUDA_PFG=0: those tiles. */
namespace pfg {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int BM = 128, BK = 32, LDK = BK + 8, GM = 8;
__device__ __forceinline__ h16 frag(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16, w);
}
template <int BN, int WN>
__global__ void __launch_bounds__(256) kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                              float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                              int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TN = WN / 16, NB = BN / 64;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    f8 acc[4][TN];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra0 = ldA(0, sr), ra1 = ldA(0, sr + 64), rb0 = ldB(0, sr), rb1 = ldB(0, sr + 64), rb2 = rb0, rb3 = rb0;
    if constexpr (NB > 2) { rb2 = ldB(0, sr + 128); rb3 = ldB(0, sr + 192); }
    int buf = 0;
    *reinterpret_cast<uint4*>(&sA[0][sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[0][sr + 64][8 * sq]) = ra1;
    *reinterpret_cast<uint4*>(&sB[0][sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[0][sr + 64][8 * sq]) = rb1;
    if constexpr (NB > 2) { *reinterpret_cast<uint4*>(&sB[0][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[0][sr + 192][8 * sq]) = rb3; }
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            ra0 = ldA(k0 + BK, sr); ra1 = ldA(k0 + BK, sr + 64); rb0 = ldB(k0 + BK, sr); rb1 = ldB(k0 + BK, sr + 64);
            if constexpr (NB > 2) { rb2 = ldB(k0 + BK, sr + 128); rb3 = ldB(k0 + BK, sr + 192); }
        }
        /* the next tile's loads kept above the WMMAs: scheduled freely, the compiler sinks them below and the store waits on
         * the whole memory latency (the order of the instructions only, the same sums) */
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 a[4], bb[TN];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = frag(&sA[buf][64 * wm + 16 * i + l16][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = frag(&sB[buf][WN * wn + 16 * j + l16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if (more) {
            const int nb = buf ^ 1;
            *reinterpret_cast<uint4*>(&sA[nb][sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[nb][sr + 64][8 * sq]) = ra1;
            *reinterpret_cast<uint4*>(&sB[nb][sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[nb][sr + 64][8 * sq]) = rb1;
            if constexpr (NB > 2) { *reinterpret_cast<uint4*>(&sB[nb][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[nb][sr + 192][8 * sq]) = rb3; }
            __syncthreads();
            buf = nb;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}
// The 128 x 256 kernel with a 64-k LDS tile (single buffer, the next tile in 12 named staging registers, 2 barriers
// per tile: half the loop trips and barriers per k of the BK 32 double buffer). Each accumulator takes the same
// WMMAs in the same k order as `kernel`: the same bits. K a multiple of 64.
__global__ void __launch_bounds__(256) kernel_bk64(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                   float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                   int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;            // 32 rows per pass, 8 x 8 halves per row
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
        __builtin_amdgcn_sched_barrier(0);   /* the loads above the WMMAs (kernel's fence) */
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = frag(&sA[ar][ks]), a1 = frag(&sA[ar + 16][ks]), a2 = frag(&sA[ar + 32][ks]),
                      a3 = frag(&sA[ar + 48][ks]);
            const h16 b0 = frag(&sB[br][ks]), b1 = frag(&sB[br + 16][ks]), b2 = frag(&sB[br + 32][ks]),
                      b3 = frag(&sB[br + 48][ks]);
#define PFG_ROW(i, a)                                                                                                 \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]);                                         \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]);                                         \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]);                                         \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if (more) {
            __syncthreads();   // every wave is done reading the tile
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}
/* A prompt chunk of fewer than 64 rows: each wave 16 outputs and every row (RT tiles of 16), its operands straight from the
 * f16 rows in memory, two waves a block, so a narrow matrix still spreads over the device (the 8192 x 256 hyper-connection
 * projection: 4 blocks of 64 x 64 before, 8 now) where kernel's and hcg_dense_k's tiles leave most of it idle. Each output's
 * sum kernel's: the same WMMAs over the same f16 operands in K order, from zero */
template <int RT>
__global__ void __launch_bounds__(64) narrow(const _Float16* __restrict__ X, const _Float16* __restrict__ W, float* __restrict__ Y,
                                             int M, int N, int K, int ldy, int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int n0 = ((int)blockIdx.x * 2 + (int)(threadIdx.x >> 5)) * 16;
    if (n0 >= N) return;
    const _Float16* wr = W + (size_t) min(n0 + l16, N - 1) * ldw;
    const _Float16* xr[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) xr[r] = X + (size_t) min(16 * r + l16, M - 1) * ldx;
    f8 acc[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < K; k += 32) {
        const h16 b0 = frag(wr + k), b1 = frag(wr + k + 16);
        h16 a0[RT], a1[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) { a0[r] = frag(xr[r] + k); a1[r] = frag(xr[r] + k + 16); }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[r], b0, acc[r]);
            acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1[r], b1, acc[r]);
        }
    }
    const int n = n0 + l16;
    if (n >= N) return;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = 16 * r + 2 * e + hi;
            if (m < M) Y[(size_t) m * ldy + n] = acc[r][e];
        }
#else
    (void) X; (void) W; (void) Y; (void) M; (void) N; (void) K; (void) ldy; (void) ldx; (void) ldw;
#endif
}
}   /* namespace pfg */

__global__ static void __launch_bounds__(256) pfg_wh_k(const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ tab, int fmt, int I, int O,
                                                      int rw, uint4 *__restrict__ wh, int ldw) {
    const long long u = (long long)blockIdx.x * 256 + threadIdx.x, per = I / 16;   /* 16 weights a thread */
    if (u >= (long long)O * per) return;
    const int n = (int)(u / per), k = (int)(u - (long long)n * per) * 16, t = fmt - 100;
    const bd_u32 *Wr = W + (size_t)n * rw;
    bd_u32 h[8];
    if (!bd_dec16h(t, Wr, (bd_u32)k, h)) {
        float f[16];
        if (!bd_dec16(t, Wr, (bd_u32)k, tab, f)) {
            int wv[32]; float sA, mA, sB, mB;
            bdf_decode(fmt, Wr, (bd_u32)(k >> 5), tab, wv, sA, mA, sB, mB);
            #pragma unroll
            for (int j = 0; j < 16; j++) f[j] = (k >> 4) & 1 ? sB * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1])));
    }
    uint4 *d = wh + ((size_t)n * ldw + k) / 8;
    d[0] = make_uint4(h[0], h[1], h[2], h[3]); d[1] = make_uint4(h[4], h[5], h[6], h[7]);
}
__global__ static void __launch_bounds__(256) pfg_xh_k(const float4 *__restrict__ x, int S, int I, uint2 *__restrict__ xh, int ldx) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x, per = I / 4;   /* 4 inputs a thread */
    if (i >= (long long)S * per) return;
    const int s = (int)(i / per), k = (int)(i - (long long)s * per) * 4;
    const float4 v = x[(size_t)s * per + k / 4];
    xh[((size_t)s * ldx + k) / 4] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
}
/* the device's gfx11 matrix cores: 1 yes, 0 no (cached a device) */
static int pfg_device(int dev) {
    static signed char known[64];
    if (dev < 0 || dev >= 64) return 0;
    if (!known[dev]) {
        cudaDeviceProp pr;
        int ok = cudaGetDeviceProperties(&pr, dev) == cudaSuccess;
        const char *a = ok ? pr.gcnArchName : "";
        ok = ok && (!strncmp(a, "gfx1100", 7) || !strncmp(a, "gfx1101", 7) || !strncmp(a, "gfx1102", 7) || !strncmp(a, "gfx1103", 7) ||
                    !strncmp(a, "gfx1150", 7) || !strncmp(a, "gfx1151", 7));
        known[dev] = ok ? 1 : -1;
    }
    return known[dev] > 0;
}
/* ---- a prompt chunk's Q8_0 products in int8 on gfx11's matrix cores: the rows' activations quantized as Q8_0 does it
 * (a scale a 32 inputs, absmax / 127) into tiles of 16 rows by one 32-input block (the codes in the order the WMMA reads
 * them, two 256-byte halves of 16 rows by 16 codes, then the 16 rows' scales), the weights' blocks as stored, int32 sums
 * of each block's 32 products, then dx * sum and one FMA with the weight's scale into the f32 sums. Twice the f16
 * WMMA's rate and no weight decoding; Radeon 8060S, Qwen4-35B-A3B's Q8_0 projections */
namespace w8a {
constexpr int TT = 16, TB = 576, SOFF = 512;
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8i wmma(v4i a, v4i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true); }
__device__ __forceinline__ float ld(const float *x) { return *x; }
__device__ __forceinline__ float ld(const _Float16 *x) { return (float)*x; }
/* 8 lanes a (row, block), 4 inputs a lane */
template<typename X>
__global__ static void __launch_bounds__(256) quant_k(const X *__restrict__ x, int8_t *__restrict__ y, long long S, int K, int ldx) {
    const int nb = K / 32;
    const long long b = ((long long)blockIdx.x * 256 + threadIdx.x) >> 3;
    const int l8 = threadIdx.x & 7;
    if (b >= S * nb) return;
    const long long tok = b / nb;
    const int blk = (int)(b - tok * nb);
    const X *xr = x + tok * ldx + blk * 32 + l8 * 4;
    const float v0 = ld(xr), v1 = ld(xr + 1), v2 = ld(xr + 2), v3 = ld(xr + 3);
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    const float d = mx / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    const uint32_t q0 = (uint8_t)(int8_t)roundf(v0 * id), q1 = (uint8_t)(int8_t)roundf(v1 * id), q2 = (uint8_t)(int8_t)roundf(v2 * id),
                   q3 = (uint8_t)(int8_t)roundf(v3 * id);
    int8_t *tile = y + ((tok / TT) * nb + blk) * (long long)TB;
    const int tl = (int)(tok % TT), pos = l8 * 4;
    *reinterpret_cast<uint32_t *>(tile + (pos >> 4) * 256 + tl * 16 + (pos & 15)) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (l8 == 0) *reinterpret_cast<float *>(tile + SOFF + tl * 4) = d;
}
/* token tiles in groups, each group sweeping every row tile before the next starts (its activations stay in the caches
 * while the weights stream past): 256-token groups for matrices up to 8 MiB, else 1024 from 4096 rows on */
__device__ __forceinline__ unsigned group_tokens(long long S, long long m, long long k) {
    if (m * (k / 32) * 34 <= (8ll << 20)) return 256u;
    return S >= 4096 ? 1024u : 4096u;
}
/* y (S rows of m) = x W^T, W m rows of K / 32 Q8_0 blocks, x's tiles: a block BM rows by BN tokens, BK blocks a stage,
 * the waves WM row groups by WN token groups; rows and blocks past the ends clamped, their scales zero */
template<int BM, int BN, int BK, int WM, int WN>
__global__ static void __launch_bounds__(256) gemm_k(const uint8_t *__restrict__ w, const int8_t *__restrict__ xt, float *__restrict__ y,
                                                     long long S, int m, int k) {
    static_assert(WM * WN == 8 && BM % (16 * WM) == 0 && BN % (16 * WN) == 0 && BN / 16 <= 8, "tiles");
    constexpr int RT = BM / 16, KT = BN / 16, WRT = RT / WM, WKT = KT / WN;
    constexpr int AB = BK * RT * 32 * 16, DWB = BK * RT * 16 * 4, BB = BK * KT * 32 * 16, DXB = BK * KT * 16 * 4;
    constexpr int LDS = AB + DWB + BB + DXB;
    static_assert(LDS >= 8 * 512 * 4 && WRT % 2 == 0, "epilogue");
    __shared__ __attribute__((aligned(16))) uint8_t lds[LDS];
    auto *s_a = reinterpret_cast<v4i (*)[RT][32]>(lds);
    auto *s_dw = reinterpret_cast<float (*)[RT][16]>(lds + AB);
    auto *s_b = reinterpret_cast<v4i (*)[KT][32]>(lds + AB + DWB);
    auto *s_dx = reinterpret_cast<float (*)[KT][16]>(lds + AB + DWB + BB);
    const int nb = k / 32;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sl = lane & 15, hf = lane >> 4, wr = wave / WN, wt = wave % WN;
    /* the grouped raster: grid.x token tiles, grid.y row tiles */
    const unsigned gt = max(1u, group_tokens(S, m, k) / BN), per = gt * gridDim.y, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned grp = lin / per, first = grp * gt, width = min(gt, gridDim.x - first), rem = lin - grp * per;
    const long long r_block = (long long)(rem / width) * BM, t_block = (long long)(first + rem % width) * BN;
    float acc[WRT][WKT][8];
    #pragma unroll
    for (int i = 0; i < WRT; ++i)
        #pragma unroll
        for (int j = 0; j < WKT; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[i][j][l] = 0.f;
    constexpr int PF = BM * BK / 256;
    v4i r_q0[PF], r_q1[PF], r_b[BK];
    float r_dw[PF], r_dx[BK], live[PF];
    const uint8_t *w_row[PF];
    #pragma unroll
    for (int p = 0; p < PF; ++p) {
        const int r = (int)r_block + (p * 256 + tid) / BK;
        w_row[p] = w + (size_t)(r < m ? r : m - 1) * nb * 34;
        live[p] = r < m ? 1.f : 0.f;
    }
    const int bt = wave;   /* a wave a token tile */
    const int8_t *b_base = xt + ((t_block / TT) + bt) * (long long)nb * TB;
    const bool b_live = bt < KT;
    const auto fetch = [&](int kb0) {
        #pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int kb = kb0 + (p * 256 + tid) % BK, kc = kb < nb ? kb : nb - 1;
            const uint8_t *blk = w_row[p] + (size_t)kc * 34;
            memcpy(&r_q0[p], blk + 2, 16);
            memcpy(&r_q1[p], blk + 18, 16);
            uint16_t dh;
            memcpy(&dh, blk, 2);
            r_dw[p] = __half2float(__ushort_as_half(dh)) * (kb < nb ? live[p] : 0.f);
        }
        if (b_live) {
            #pragma unroll
            for (int i = 0; i < BK; ++i) {
                const int kb = kb0 + i, kc = kb < nb ? kb : nb - 1;
                const int8_t *tile = b_base + (size_t)kc * TB;
                r_b[i] = reinterpret_cast<const v4i *>(tile)[lane];
                r_dx[i] = (kb < nb ? 1.f : 0.f) * reinterpret_cast<const float *>(tile + SOFF)[lane & 15];
            }
        }
    };
    const auto commit = [&]() {
        #pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int idx = p * 256 + tid, rr = idx / BK, kk = idx % BK, rs = rr / 16, rl = rr % 16;
            s_a[kk][rs][rl] = r_q0[p];
            s_a[kk][rs][16 + rl] = r_q1[p];
            s_dw[kk][rs][rl % 2 == 0 ? rl / 2 : 8 + rl / 2] = r_dw[p];
        }
        if (b_live) {
            #pragma unroll
            for (int i = 0; i < BK; ++i) {
                s_b[i][bt][lane] = r_b[i];
                if (lane < 16) s_dx[i][bt][lane] = r_dx[i];
            }
        }
    };
    fetch(0);
    for (int kb0 = 0; kb0 < nb; kb0 += BK) {
        commit();
        __syncthreads();
        if (kb0 + BK < nb) fetch(kb0 + BK);
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            v4i a0[WRT], a1[WRT];
            float dw[WRT][8];
            #pragma unroll
            for (int i = 0; i < WRT; ++i) {
                const int rs = wr * WRT + i;
                a0[i] = s_a[kb][rs][sl];
                a1[i] = s_a[kb][rs][16 + sl];
                const float4 lo = *reinterpret_cast<const float4 *>(&s_dw[kb][rs][hf * 8]);
                const float4 up = *reinterpret_cast<const float4 *>(&s_dw[kb][rs][hf * 8 + 4]);
                dw[i][0] = lo.x; dw[i][1] = lo.y; dw[i][2] = lo.z; dw[i][3] = lo.w;
                dw[i][4] = up.x; dw[i][5] = up.y; dw[i][6] = up.z; dw[i][7] = up.w;
            }
            #pragma unroll
            for (int j = 0; j < WKT; ++j) {
                const int ts = wt * WKT + j;
                const v4i b0 = s_b[kb][ts][sl], b1 = s_b[kb][ts][16 + sl];
                const float dx = s_dx[kb][ts][sl];
                #pragma unroll
                for (int i = 0; i < WRT; ++i) {
                    v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = wmma(a0[i], b0, c);
                    c = wmma(a1[i], b1, c);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, (float)c[l]), dw[i][l], acc[i][j][l]);
                }
            }
#if __clang_major__ >= 23
            /* LLVM 23 hoists the next block's operands above this one's WMMAs and spills registers on gfx1151: a fence
             * between the blocks (the order of the instructions only, the same sums) */
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        __syncthreads();
    }
    /* through shared memory two row tiles at a time: each store 32 consecutive outputs of one row */
    __syncthreads();
    float *sc = reinterpret_cast<float *>(lds) + wave * 16 * 32;
    #pragma unroll
    for (int i = 0; i < WRT; i += 2) {
        #pragma unroll
        for (int j = 0; j < WKT; ++j) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                sc[sl * 32 + 2 * l + hf] = acc[i][j][l];
                sc[sl * 32 + 16 + 2 * l + hf] = acc[i + 1][j][l];
            }
            __builtin_amdgcn_wave_barrier();
            const long long r0 = r_block + (wr * WRT + i) * 16, t0 = t_block + (wt * WKT + j) * 16;
            const int tl = lane >> 1, rl = (lane & 1) * 16;
            const long long tok = t0 + tl;
            const float4 *src = reinterpret_cast<const float4 *>(sc + tl * 32 + rl);
            if (tok < S && r0 + 32 <= m) {
                float4 *dst = reinterpret_cast<float4 *>(y + tok * m + r0 + rl);
                #pragma unroll
                for (int q = 0; q < 4; ++q) dst[q] = src[q];
            } else if (tok < S) {
                #pragma unroll
                for (int q = 0; q < 16; ++q)
                    if (r0 + rl + q < m) y[tok * m + r0 + rl + q] = sc[tl * 32 + rl + q];
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}
}   /* namespace w8a */
/* COLI_CUDA_W8A8: 1 (default) the Q8_0 products of a norm's f16 rows (a hyper-connection read's down and inject: rows
 * whose scale the norm settled; not the inject's few outputs, which set how the residual is rewritten), 2 every Q8_0 product of a prompt chunk (a question over a 10k-token text drifts by its
 * 40th word: int8 rows of the projections' raw inputs lose too much), 0 none: the f16 tiles (pfg_gemm's decoded weights) */
static int w8a_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_W8A8"); on = e && *e ? atoi(e) : 1; }
    return on;
}
/* y = x W^T for S >= 96 rows of a Q8_0 matrix, x f32 (x) or f16 (xg) rows of I: 1 done, 0 not taken */
static int w8a_gemm(ColiCudaTensor *t, float *y, const float *x, const _Float16 *xg, int S, int dev, cudaStream_t st) {
    const int I = t->I, O = t->O;
    if (!w8a_on() || (!xg && w8a_on() < 2) || t->fmt != 108 || S < 96 || I % 32 || O < (w8a_on() < 2 ? 64 : 1) || (size_t)t->row_words * 4 != (size_t)(I / 32) * 34 || dev < 0 || dev >= 64)
        return 0;
    static void *buf[64]; static size_t cap[64];
    const long long tiles = ((long long)S + 127) / 128 * 8;
    const size_t need = (size_t)tiles * (I / 32) * w8a::TB;
    if (cap[dev] < need) {
        if (buf[dev] && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(buf[dev]);
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc(&buf[dev], need) != cudaSuccess) { (void)cudaGetLastError(); buf[dev] = nullptr; return 0; }
        cap[dev] = need;
    }
    int8_t *xt = reinterpret_cast<int8_t *>(buf[dev]);
    const long long nq = (long long)S * (I / 32) * 8;
    if (xg) coli_launch(w8a::quant_k<_Float16>, dim3((unsigned)((nq + 255) / 256)), 256, 0, st, xg, xt, (long long)S, I, I);
    else coli_launch(w8a::quant_k<float>, dim3((unsigned)((nq + 255) / 256)), 256, 0, st, x, xt, (long long)S, I, I);
    const unsigned tt = (unsigned)((S + 127) / 128);
    if (O <= 512) coli_launch((w8a::gemm_k<64, 128, 4, 2, 4>), dim3(tt, (unsigned)((O + 63) / 64)), 256, 0, st, (const uint8_t *)t->weights, xt, y,
                              (long long)S, O, I);
    else coli_launch((w8a::gemm_k<128, 128, 2, 4, 2>), dim3(tt, (unsigned)((O + 127) / 128)), 256, 0, st, (const uint8_t *)t->weights, xt, y,
                     (long long)S, O, I);
    return cuda_ok(cudaGetLastError(), "int8 matrix-core gemm launch");
}
/* the f16 operands' scratch, a device's (the chain's one stream on it), grown seldom: freeing waits for the stream; the
 * rows its x holds (pfg_held: the conversion's, or a producer's copy, coli_cuda_pfg_x_publish) */
static void *pfg_buf[64]; static size_t pfg_cap[64];
static struct PfgHeld { const float *x; int S, I; cudaStream_t st; } pfg_held[64];
/* A matrix's f16 rows for pfg_gemm, kept: a device allocation of `bytes` while the device keeps a quarter of its memory and
 * 6 GiB at least free beside it, NULL past that. A prompt's products then read the weights' f16 rows instead of decoding
 * them into the scratch each time (the same values: pfg_wh_k's, once): a 1686-token prompt on a Radeon 8060S 0.855 -> 0.831 s,
 * the same tokens. COLI_CUDA_PFG_WKEEP=0: never */
static void *pfg_w_keep(size_t bytes) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_WKEEP"); on = !(e && *e == '0'); }
    size_t fr = 0, tot = 0;
    if (!on || cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    const size_t keep = tot / 4 > ((size_t)6 << 30) ? tot / 4 : ((size_t)6 << 30);
    if (fr < bytes + keep) return nullptr;
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    return p;
}
static int pfg_gemm(DeviceContext *ctx, ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st, const _Float16 *xg = nullptr) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG"); on = !(e && *e == '0'); }
    const int I = t->I, O = t->O;
    if (on && t->fmt == 108 && S >= 96 && !((uintptr_t)(xg ? (const void *)xg : (const void *)x) & 15)) {   /* Q8_0: int8 products */
        int d8 = -1;
        if (cudaGetDevice(&d8) == cudaSuccess && pfg_device(d8) && w8a_gemm(t, y, x, xg, S, d8, st)) return 1;
        (void)cudaGetLastError();
    }
    /* fewer than 64 rows (past the GEMV's): pfg::narrow over the kept f16 rows, and no product here where none are kept: a
     * 36-token request on a Radeon 8060S 0.190 -> 0.176 s. Their sums are kernel's, not hcg_dense_k's (other bits, the
     * same as a longer prompt's). COLI_CUDA_PFG_NARROW=0: hcg_dense_k's tiles */
    static int narrow = -1;
    if (narrow < 0) { const char *e = getenv("COLI_CUDA_PFG_NARROW"); narrow = !(e && *e == '0'); }
    const int small = S < 64;
    if (!on || t->fmt < 100 || (small ? !narrow || S <= BD_GEMV_MAX_S : O < 256) || I % 64 ||
        ((uintptr_t)(xg ? (const void *)xg : (const void *)x) & 15)) return 0;   /* 320 outputs: 2.05 -> 0.48 ms */
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !pfg_device(dev)) { (void)cudaGetLastError(); return 0; }
    void **buf = pfg_buf; size_t *cap = pfg_cap;
    PfgHeld *held = pfg_held;   /* the rows the scratch's x holds */
    const int ld = I + 64;
    const long long nw = (long long)O * (I / 16);
    /* the weights' f16 rows kept on the device where they fit (pfg_w_keep): converted once, the same values every product */
    if (!t->pfg_w_tried) {
        t->pfg_w_tried = 1;
        void *k = pfg_w_keep((size_t)O * ld * 2);
        if (k) {
            coli_launch(pfg_wh_k, dim3((unsigned)((nw + 255) / 256)), 256, 0, st, (const bd_u32 *)t->weights, bd_table(ctx), t->fmt, I, O,
                        t->row_words, reinterpret_cast<uint4 *>(k), ld);
            t->pfg_w = k; t->pfg_w_of = t->weights;
        }
    }
    const int kept = t->pfg_w && t->pfg_w_of == t->weights;
    if (small && !kept) return 0;
    const size_t xb = ((size_t)S * ld * 2 + 255) / 256 * 256, need = xb + (size_t)O * ld * 2;
    if (cap[dev] < need) {
        if (buf[dev] && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(buf[dev]);
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc(&buf[dev], need) != cudaSuccess) { (void)cudaGetLastError(); buf[dev] = nullptr; return 0; }
        cap[dev] = need;
        held[dev].x = nullptr;   /* a new scratch: no kept rows */
    }
    uint2 *xh = reinterpret_cast<uint2 *>(buf[dev]);
    uint4 *wh = reinterpret_cast<uint4 *>(reinterpret_cast<char *>(buf[dev]) + xb);
    const long long nx = (long long)S * (I / 4);
    /* x's f16 rows kept in the scratch: two products of one x in a row (the shared expert's gate and up) convert it once,
     * when the caller vouched x unchanged (g_bd_x_same); a 10675-token prompt on a Radeon 8060S 4.62 -> 4.58 s.
     * COLI_CUDA_PFG_XH_KEEP=0: a conversion each product */
    static int keep = -1;
    if (keep < 0) { const char *e = getenv("COLI_CUDA_PFG_XH_KEEP"); keep = !(e && *e == '0'); }
    if (!xg && !(keep && g_bd_x_same && held[dev].x == x && held[dev].S == S && held[dev].I == I && held[dev].st == st)) {
        coli_launch(pfg_xh_k, dim3((unsigned)((nx + 255) / 256)), 256, 0, st, reinterpret_cast<const float4 *>(x), S, I, xh, ld);
        held[dev] = {x, S, I, st};
    }
    if (kept) wh = reinterpret_cast<uint4 *>(t->pfg_w);
    else
        coli_launch(pfg_wh_k, dim3((unsigned)((nw + 255) / 256)), 256, 0, st, (const bd_u32 *)t->weights, bd_table(ctx), t->fmt, I, O,
                    t->row_words, wh, ld);
    /* xg: the caller's f16 rows (a norm's published copy), I halves a row */
    const _Float16 *X = xg ? xg : reinterpret_cast<const _Float16 *>(xh), *Wt = reinterpret_cast<const _Float16 *>(wh);
    const int ldx = xg ? I : ld;
    if (small) {
        const dim3 g((unsigned)((O + 31) / 32));
        switch ((S + 15) / 16) {
        case 1: coli_launch(pfg::narrow<1>, g, 64, 0, st, X, Wt, y, S, O, I, O, ldx, ld); break;
        case 2: coli_launch(pfg::narrow<2>, g, 64, 0, st, X, Wt, y, S, O, I, O, ldx, ld); break;
        case 3: coli_launch(pfg::narrow<3>, g, 64, 0, st, X, Wt, y, S, O, I, O, ldx, ld); break;
        default: coli_launch(pfg::narrow<4>, g, 64, 0, st, X, Wt, y, S, O, I, O, ldx, ld); break;
        }
        return cuda_ok(cudaGetLastError(), "f16 matrix-core gemm launch (few rows)");
    }
    const unsigned mt = (unsigned)((S + pfg::BM - 1) / pfg::BM);
    if (O >= 1024) coli_launch(pfg::kernel_bk64, dim3(mt * (unsigned)((O + 255) / 256)), 256, 0, st, X, Wt, y, S, O, I, O, 0, ldx, ld);
    else coli_launch((pfg::kernel<128, 32>), dim3(mt * (unsigned)((O + 127) / 128)), 256, 0, st, X, Wt, y, S, O, I, O, 0, ldx, ld);
    return cuda_ok(cudaGetLastError(), "f16 matrix-core gemm launch");
}
/* the scratch where pfg_gemm's f16 rows of x go (S rows of I halves, *ld halves apart: pfg_xh_k's layout), recorded as
 * x's: a producer that writes them there itself (hcg_h's rounding) and makes the next matmul of x one that vouches x
 * unchanged (g_bd_x_same) saves that GEMM the conversion. NULL where pfg_gemm would not keep them (the scratch smaller,
 * rows it does not take) */
extern "C" void *coli_cuda_pfg_x_publish(void *stream, const float *x, int S, int I, int *ld) {
    static int on = -1, keep = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG"); on = !(e && *e == '0'); }
    if (keep < 0) { const char *e = getenv("COLI_CUDA_PFG_XH_KEEP"); keep = !(e && *e == '0'); }
    int dev = -1;
    if (!on || !keep || !x || !ld || S < 96 || I % 64 || ((uintptr_t)x & 15) || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        !pfg_device(dev)) { (void)cudaGetLastError(); return nullptr; }
    cudaStream_t st = (cudaStream_t)stream;
    bd_xq_forget(st); hcm_xh_forget(st);   /* x's new values: no other copy of the old ones stays */
    const size_t xb = ((size_t)S * (I + 64) * 2 + 255) / 256 * 256;
    if (!pfg_buf[dev] || pfg_cap[dev] < xb) return nullptr;
    pfg_held[dev] = {x, S, I, st};
    *ld = I + 64;
    return pfg_buf[dev];
}
/* x's published f16 rows (coli_cuda_pfg_x_publish: S0 of them, still the scratch's) taken to S1 rows: the scratch, where a
 * producer writes rows S0 to S1 - 1 (a prompt chunk's rows written in two passes); NULL where the scratch holds other rows */
extern "C" void *coli_cuda_pfg_x_extend(void *stream, const float *x, int S0, int S1, int I, int *ld) {
    int dev = -1;
    if (!x || !ld || S1 < S0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return nullptr; }
    cudaStream_t st = (cudaStream_t)stream;
    const PfgHeld &h = pfg_held[dev];
    const size_t xb = ((size_t)S1 * (I + 64) * 2 + 255) / 256 * 256;
    if (!pfg_buf[dev] || pfg_cap[dev] < xb || h.x != x || h.S != S0 || h.I != I || h.st != st) return nullptr;
    pfg_held[dev].S = S1;
    *ld = I + 64;
    return pfg_buf[dev];
}
/* f32 rows split into f16 pairs (hi = the value rounded, lo = what that left, rounded) and laid out three times along
 * K: rows of x as hi, lo, hi (w 0), of a weight matrix as hi, hi, lo (w 1), so one f16 product over 3 K sums
 * x_hi w_hi + x_lo w_hi + x_hi w_lo: the f32 product to about 2^-21 of each term (x_lo w_lo left out). 4 values a thread */
__global__ static void __launch_bounds__(256) pfg_split_k(const float4 *__restrict__ x, long long rows, int I, uint2 *__restrict__ d, int ld, int w) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x, per = I / 4;
    if (i >= rows * per) return;
    const long long r = i / per;
    const int k = (int)(i - r * per) * 4;
    const float4 v = x[r * per + k / 4];
    const __half h0 = hcg_h(v.x), h1 = hcg_h(v.y), h2 = hcg_h(v.z), h3 = hcg_h(v.w);
    const uint2 hi = make_uint2(bd_h2u(__halves2half2(h0, h1)), bd_h2u(__halves2half2(h2, h3)));
    const uint2 lo = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x - __half2float(h0)), hcg_h(v.y - __half2float(h1)))),
                                bd_h2u(__halves2half2(hcg_h(v.z - __half2float(h2)), hcg_h(v.w - __half2float(h3)))));
    uint2 *row = d + (size_t)r * ld / 4 + k / 4;
    row[0] = hi;
    row[I / 4] = w ? hi : lo;
    row[2 * (I / 4)] = w ? lo : hi;
}
/* COLI_CUDA_PFG_F32W=0: a prompt chunk's float matrices (the router) on the f32 GEMM */
static int pfg_f32w_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_F32W"); on = !(e && *e == '0'); }
    return on;
}
/* y = x W^T for a prompt chunk's rows of a float matrix (the router: 256 outputs of 2048) on gfx11's f16 matrix cores
 * as three f16 products (pfg_split_k), f32 sums: 1 done, 0 not taken */
static int pfg_f32w(ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st) {
    const int I = t->I, O = t->O, K = 3 * I;
    int dev = -1;
    if (!pfg_f32w_on() || t->fmt != 0 || t->scales || S < 96 || O < 64 || I % 64 || ((uintptr_t)x & 15) || ((uintptr_t)t->weights & 15) ||
        cudaGetDevice(&dev) != cudaSuccess || !pfg_device(dev) || dev >= 64) { (void)cudaGetLastError(); return 0; }
    static void *buf[64]; static size_t cap[64];
    const int ld = K + 64;
    const size_t xb = ((size_t)S * ld * 2 + 255) / 256 * 256, need = xb + (size_t)O * ld * 2;
    if (cap[dev] < need) {
        if (buf[dev] && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(buf[dev]);
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc(&buf[dev], need) != cudaSuccess) { (void)cudaGetLastError(); buf[dev] = nullptr; return 0; }
        cap[dev] = need;
    }
    uint2 *xh = reinterpret_cast<uint2 *>(buf[dev]), *wh = reinterpret_cast<uint2 *>(reinterpret_cast<char *>(buf[dev]) + xb);
    const long long nx = (long long)S * (I / 4), nw = (long long)O * (I / 4);
    coli_launch(pfg_split_k, dim3((unsigned)((nx + 255) / 256)), 256, 0, st, reinterpret_cast<const float4 *>(x), (long long)S, I, xh, ld, 0);
    coli_launch(pfg_split_k, dim3((unsigned)((nw + 255) / 256)), 256, 0, st, reinterpret_cast<const float4 *>(t->weights), (long long)O, I, wh, ld, 1);
    const _Float16 *X = reinterpret_cast<const _Float16 *>(xh), *Wt = reinterpret_cast<const _Float16 *>(wh);
    const unsigned mt = (unsigned)((S + pfg::BM - 1) / pfg::BM);
    if (O >= 1024) coli_launch(pfg::kernel_bk64, dim3(mt * (unsigned)((O + 255) / 256)), 256, 0, st, X, Wt, y, S, O, K, O, 0, ld, ld);
    else coli_launch((pfg::kernel<128, 32>), dim3(mt * (unsigned)((O + 127) / 128)), 256, 0, st, X, Wt, y, S, O, K, O, 0, ld, ld);
    return cuda_ok(cudaGetLastError(), "f16 matrix-core gemm launch (float weights, three products)");
}
/* y (S rows of O <= 8) = xh W^T from f16 rows (xh, I halves a row) and float weights (fmt 0: a hyper-connection's
 * inject): a wave a row, a lane eight inputs a step, the sums down the wave */
__global__ static void __launch_bounds__(256) pfg_few_k(const _Float16 *__restrict__ xh, const float *__restrict__ W, float *__restrict__ y,
                                                       int S, int I, int O) {
    const int lane = threadIdx.x & 31, s = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (s >= S) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const _Float16 *xr = xh + (size_t)s * I;
    for (int k = 8 * lane; k < I; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4 *>(xr + k);
        typedef _Float16 h2v __attribute__((ext_vector_type(2)));
        const h2v p0 = __builtin_bit_cast(h2v, v.x), p1 = __builtin_bit_cast(h2v, v.y), p2 = __builtin_bit_cast(h2v, v.z), p3 = __builtin_bit_cast(h2v, v.w);
        const float xf[8] = {(float)p0.x, (float)p0.y, (float)p1.x, (float)p1.y, (float)p2.x, (float)p2.y, (float)p3.x, (float)p3.y};
        #pragma unroll
        for (int o = 0; o < 8; o++) {
            if (o >= O) break;
            const float4 w0 = *reinterpret_cast<const float4 *>(W + (size_t)o * I + k), w1 = *reinterpret_cast<const float4 *>(W + (size_t)o * I + k + 4);
            acc[o] += xf[0] * w0.x + xf[1] * w0.y + xf[2] * w0.z + xf[3] * w0.w + xf[4] * w1.x + xf[5] * w1.y + xf[6] * w1.z + xf[7] * w1.w;
        }
    }
    #pragma unroll
    for (int o = 0; o < 8; o++) {
        if (o >= O) break;
        float v = acc[o];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) y[(size_t)s * O + o] = v;
    }
}
/* pfg_few_k for a Q8_0 matrix (a hyper-connection's inject in a GGUF): a wave a row, a lane eight inputs a step (a
 * quarter of a block: its codes times the block's scale), the sums down the wave */
__global__ static void __launch_bounds__(256) pfg_few_q8_k(const _Float16 *__restrict__ xh, const uint8_t *__restrict__ W, float *__restrict__ y,
                                                          int S, int I, int O) {
    const int lane = threadIdx.x & 31, s = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (s >= S) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const _Float16 *xr = xh + (size_t)s * I;
    const size_t rb = (size_t)(I / 32) * 34;
    for (int k = 8 * lane; k < I; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4 *>(xr + k);
        typedef _Float16 h2v __attribute__((ext_vector_type(2)));
        const h2v p0 = __builtin_bit_cast(h2v, v.x), p1 = __builtin_bit_cast(h2v, v.y), p2 = __builtin_bit_cast(h2v, v.z), p3 = __builtin_bit_cast(h2v, v.w);
        const float xf[8] = {(float)p0.x, (float)p0.y, (float)p1.x, (float)p1.y, (float)p2.x, (float)p2.y, (float)p3.x, (float)p3.y};
        #pragma unroll
        for (int o = 0; o < 8; o++) {
            if (o >= O) break;
            const uint8_t *blk = W + (size_t)o * rb + (size_t)(k / 32) * 34;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            int8_t q[8];
            memcpy(q, blk + 2 + (k & 31), 8);
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; j++) dot += xf[j] * (float)q[j];
            acc[o] += __half2float(__ushort_as_half(dh)) * dot;
        }
    }
    #pragma unroll
    for (int o = 0; o < 8; o++) {
        if (o >= O) break;
        float v = acc[o];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) y[(size_t)s * O + o] = v;
    }
}
/* COLI_CUDA_PFG_FEW_Q8=0: a Q8_0 matrix of up to 8 outputs not taken from f16 rows (its read from the floats again) */
static int pfg_few_q8_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_FEW_Q8"); on = !(e && *e == '0'); }
    return on;
}
/* a prompt chunk's rows from f16 rows (xg: a norm's published copy or the caller's): the matrix cores' GEMM, a float
 * matrix of up to 8 outputs (an inject) on pfg_few_k. 1 done, 0 failed, -1 not taken */
static int pfg_from_h(DeviceContext *ctx, ColiCudaTensor *t, float *y, const _Float16 *xg, int S, cudaStream_t st) {
    static int on = -1;   /* COLI_CUDA_PFG_H=0: these rows' GEMMs from the floats */
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_H"); on = !(e && *e == '0'); }
    int dev = -1;
    if (!on || ((uintptr_t)xg & 15) || t->I % 8 || cudaGetDevice(&dev) != cudaSuccess || !pfg_device(dev)) { (void)cudaGetLastError(); return -1; }
    if (t->fmt == 0 && t->O <= 8 && t->weights && !t->scales && !((uintptr_t)t->weights & 15)) {
        coli_launch(pfg_few_k, dim3((unsigned)((S + 7) / 8)), 256, 0, st, xg, (const float *)t->weights, y, S, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "f16 rows' few-output gemm launch") ? 1 : 0;
    }
    if (t->fmt == 108 && t->O <= 8 && t->I % 32 == 0 && pfg_few_q8_on() && (size_t)t->row_words * 4 == (size_t)(t->I / 32) * 34) {
        coli_launch(pfg_few_q8_k, dim3((unsigned)((S + 7) / 8)), 256, 0, st, xg, (const uint8_t *)t->weights, y, S, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "f16 rows' few-output Q8_0 gemm launch") ? 1 : 0;
    }
    if (t->fmt < 100 || !bd_table(ctx)) return -1;
    return pfg_gemm(ctx, t, y, nullptr, S, st, xg) ? 1 : -1;
}
/* A hyper-connection read's up projection and its mix in one pass, on gfx11's matrix cores: a block 256 rows by 16
 * columns of each of the four streams, the up weights' 64 rows decoded to f16 into shared memory once (rows of I + 8
 * halves), each wave 16 rows of x from memory (rounded to f16 as pfg_xh_k rounds), FP32 sums, then
 * mixed = (sum over b of sigmoid(the product's column b H + d) (R's value b * (1 + w or w) * r * post)) / fc, the norm's
 * own expression for each value of the streams (hcm_mix_k's epilogue): the product's S rows of 4 H never written */
__global__ static void __launch_bounds__(512) pfg_upmix_k(const float *__restrict__ x, const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ tab,
                                                         int fmt, int rw, int I, int H, int S, const float *__restrict__ R, int R_row,
                                                         const float *__restrict__ r, const float *__restrict__ w, float post, int add1, float fc,
                                                         float *__restrict__ mixed) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    extern __shared__ __align__(16) _Float16 sB[];
    const int LD = I + 8, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int d0 = (int)blockIdx.x * 16, per = I / 16, t = fmt - 100;
    for (int u = tid; u < 64 * per; u += 512) {
        const int rr = u / per, k = (u - rr * per) * 16, c = rr >> 4, dd = rr & 15;
        const bd_u32 *Wr = W + (size_t)(c * H + d0 + dd) * rw;
        bd_u32 h[8];
        if (!bd_dec16h(t, Wr, (bd_u32)k, h)) {
            float f[16];
            if (!bd_dec16(t, Wr, (bd_u32)k, tab, f)) {
                int wv[32]; float sA, mA, sB2, mB;
                bdf_decode(fmt, Wr, (bd_u32)(k >> 5), tab, wv, sA, mA, sB2, mB);
                #pragma unroll
                for (int j = 0; j < 16; j++) f[j] = (k >> 4) & 1 ? sB2 * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1])));
        }
        uint4 *d = reinterpret_cast<uint4 *>(sB + (size_t)rr * LD + k);
        d[0] = make_uint4(h[0], h[1], h[2], h[3]); d[1] = make_uint4(h[4], h[5], h[6], h[7]);
    }
    __syncthreads();
    const long long t0 = (long long)blockIdx.y * 256 + 16 * wave;
    if (t0 >= S) return;
    const long long ta = t0 + l16 < S ? t0 + l16 : S - 1;
    const float *arow = x + ta * I;
    pfg::f8 acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = pfg::f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int ks = 0; ks < I; ks += 16) {
        const float4 *ap = reinterpret_cast<const float4 *>(arow + ks);
        const float4 v0 = ap[0], v1 = ap[1], v2 = ap[2], v3 = ap[3];
        const uint32_t aw[8] = {bd_h2u(__halves2half2(hcg_h(v0.x), hcg_h(v0.y))), bd_h2u(__halves2half2(hcg_h(v0.z), hcg_h(v0.w))),
                                bd_h2u(__halves2half2(hcg_h(v1.x), hcg_h(v1.y))), bd_h2u(__halves2half2(hcg_h(v1.z), hcg_h(v1.w))),
                                bd_h2u(__halves2half2(hcg_h(v2.x), hcg_h(v2.y))), bd_h2u(__halves2half2(hcg_h(v2.z), hcg_h(v2.w))),
                                bd_h2u(__halves2half2(hcg_h(v3.x), hcg_h(v3.y))), bd_h2u(__halves2half2(hcg_h(v3.z), hcg_h(v3.w)))};
        const pfg::h16 a = __builtin_bit_cast(pfg::h16, aw);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pfg::frag(sB + (size_t)(c * 16 + l16) * LD + ks), acc[c]);
    }
    const int d = d0 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const long long tt = t0 + 2 * i + hi;
        if (tt >= S) continue;
        float v = 0.f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float wk = w[(size_t)b * H + d], wv = add1 ? 1.f + wk : wk;
            const float hv = R[tt * R_row + (size_t)b * H + d] * wv * r[tt * 4 + b] * post;
            v += (1.f / (1.f + expf(-acc[b][i]))) * hv;
        }
        mixed[tt * H + d] = v / fc;
    }
#endif
}
/* pfg_upmix_k in blocks of 64 rows by 64 columns of each stream: the up weights' 256 rows decoded 64 of I at a time
 * (36 KiB of shared memory), each wave 16 rows by 16 columns (wave / 4 the rows, wave % 4 the columns). A block reads
 * 256 consecutive bytes of each row of R where pfg_upmix_k read 64 (a Radeon 8060S, 8190 rows: 3.19 -> 2.47 ms alone);
 * the same products in the same order and the same mix: the same bits */
__global__ static void __launch_bounds__(512) pfg_upmix64_k(const float *__restrict__ x, const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ tab,
                                                           int fmt, int rw, int I, int H, int S, const float *__restrict__ R, int R_row,
                                                           const float *__restrict__ r, const float *__restrict__ w, float post, int add1, float fc,
                                                           float *__restrict__ mixed) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int KC = 64, LD = KC + 8;
    __shared__ __align__(16) _Float16 sB[256 * LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4, ct = wave & 3, t = fmt - 100;
    const int d0 = (int)blockIdx.x * 64;
    const long long t0 = (long long)blockIdx.y * 64 + 16 * (wave >> 2);
    const bool live = t0 < S;
    const long long ta = live ? (t0 + l16 < S ? t0 + l16 : S - 1) : 0;
    const float *arow = x + ta * I;
    pfg::f8 acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = pfg::f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kc = 0; kc < I; kc += KC) {
        if (kc) __syncthreads();
        for (int u = tid; u < 256 * (KC / 16); u += 512) {
            const int rr = u / (KC / 16), k = kc + (u - rr * (KC / 16)) * 16, c = rr >> 6, dd = rr & 63;
            const bd_u32 *Wr = W + (size_t)(c * H + d0 + dd) * rw;
            bd_u32 h[8];
            if (!bd_dec16h(t, Wr, (bd_u32)k, h)) {
                float f[16];
                if (!bd_dec16(t, Wr, (bd_u32)k, tab, f)) {
                    int wv[32]; float sA, mA, sB2, mB;
                    bdf_decode(fmt, Wr, (bd_u32)(k >> 5), tab, wv, sA, mA, sB2, mB);
                    #pragma unroll
                    for (int j = 0; j < 16; j++) f[j] = (k >> 4) & 1 ? sB2 * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
                }
                #pragma unroll
                for (int j = 0; j < 8; j++) h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1])));
            }
            uint4 *d = reinterpret_cast<uint4 *>(sB + (size_t)rr * LD + (k - kc));
            d[0] = make_uint4(h[0], h[1], h[2], h[3]); d[1] = make_uint4(h[4], h[5], h[6], h[7]);
        }
        __syncthreads();
        if (live)
            #pragma unroll
            for (int ks = 0; ks < KC; ks += 16) {
                const float4 *ap = reinterpret_cast<const float4 *>(arow + kc + ks);
                const float4 v0 = ap[0], v1 = ap[1], v2 = ap[2], v3 = ap[3];
                const uint32_t aw[8] = {bd_h2u(__halves2half2(hcg_h(v0.x), hcg_h(v0.y))), bd_h2u(__halves2half2(hcg_h(v0.z), hcg_h(v0.w))),
                                        bd_h2u(__halves2half2(hcg_h(v1.x), hcg_h(v1.y))), bd_h2u(__halves2half2(hcg_h(v1.z), hcg_h(v1.w))),
                                        bd_h2u(__halves2half2(hcg_h(v2.x), hcg_h(v2.y))), bd_h2u(__halves2half2(hcg_h(v2.z), hcg_h(v2.w))),
                                        bd_h2u(__halves2half2(hcg_h(v3.x), hcg_h(v3.y))), bd_h2u(__halves2half2(hcg_h(v3.z), hcg_h(v3.w)))};
                const pfg::h16 a = __builtin_bit_cast(pfg::h16, aw);
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pfg::frag(sB + (size_t)(c * 64 + 16 * ct + l16) * LD + ks), acc[c]);
            }
    }
    if (!live) return;
    const int d = d0 + 16 * ct + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const long long tt = t0 + 2 * i + hi;
        if (tt >= S) continue;
        float v = 0.f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float wk = w[(size_t)b * H + d], wv = add1 ? 1.f + wk : wk;
            const float hv = R[tt * R_row + (size_t)b * H + d] * wv * r[tt * 4 + b] * post;
            v += (1.f / (1.f + expf(-acc[b][i]))) * hv;
        }
        mixed[tt * H + d] = v / fc;
    }
#endif
}
/* pfg_upmix64_k with its operands in f16 once a call: the up weights decoded into Wh (O rows of I, pfg_upw16_k: the same
 * 16-weight decodes) and x's rows into xh (hcg_h's rounding), where every block decoded the weights again (S / 64 times)
 * and every column block rounded x again; the same products in the same order and the same mix: the same bits */
__global__ static void __launch_bounds__(256) pfg_upw16_k(const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ tab, int fmt, int rw, int I,
                                                         int O, uint4 *__restrict__ Wh) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int per = I / 16;
    const long long u = (long long)blockIdx.x * 256 + threadIdx.x;
    if (u >= (long long)O * per) return;
    const int rr = (int)(u / per), k = (int)(u - (long long)rr * per) * 16, t = fmt - 100;
    const bd_u32 *Wr = W + (size_t)rr * rw;
    bd_u32 h[8];
    if (!bd_dec16h(t, Wr, (bd_u32)k, h)) {
        float f[16];
        if (!bd_dec16(t, Wr, (bd_u32)k, tab, f)) {
            int wv[32]; float sA, mA, sB2, mB;
            bdf_decode(fmt, Wr, (bd_u32)(k >> 5), tab, wv, sA, mA, sB2, mB);
            #pragma unroll
            for (int j = 0; j < 16; j++) f[j] = (k >> 4) & 1 ? sB2 * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) h[j] = bd_h2u(__halves2half2(hcg_h(f[2 * j]), hcg_h(f[2 * j + 1])));
    }
    uint4 *d = Wh + ((size_t)rr * I + k) / 8;
    d[0] = make_uint4(h[0], h[1], h[2], h[3]); d[1] = make_uint4(h[4], h[5], h[6], h[7]);
#endif
}
__global__ static void __launch_bounds__(256) pfg_xh16_k(const float4 *__restrict__ x, long long n4, uint2 *__restrict__ xh) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    xh[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
}
/* pfg_xh16_k of y = v sigmoid(v), v = x / fc (the chain's HC_LOW, cc_ew's op 3: the same floats), its rounding: the ew and
 * the conversion in one pass */
__global__ static void __launch_bounds__(256) pfg_xlo16_k(const float4 *__restrict__ x, long long n4, float fc, uint2 *__restrict__ xh) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 a = x[i];
    float v0 = a.x / fc, v1 = a.y / fc, v2 = a.z / fc, v3 = a.w / fc;
    v0 = v0 * (1.f / (1.f + expf(-v0))); v1 = v1 * (1.f / (1.f + expf(-v1)));
    v2 = v2 * (1.f / (1.f + expf(-v2))); v3 = v3 * (1.f / (1.f + expf(-v3)));
    xh[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1))), bd_h2u(__halves2half2(hcg_h(v2), hcg_h(v3))));
}
/* R floats, or BF16 bits (unsigned short: a prompt's streams the chain keeps so, read back exactly) */
__device__ __forceinline__ float pfg_rv(const float *R, size_t i) { return R[i]; }
__device__ __forceinline__ float pfg_rv(const unsigned short *R, size_t i) { return __uint_as_float((unsigned)R[i] << 16); }
template<typename RT>
__global__ static void __launch_bounds__(512) pfg_upmix64h_k(const _Float16 *__restrict__ xh, const uint4 *__restrict__ Wh, int I, int H, int S,
                                                            const RT *__restrict__ R, int R_row, const float *__restrict__ r,
                                                            const float *__restrict__ w, float post, int add1, float fc, float *__restrict__ mixed,
                                                            __half *__restrict__ mh = nullptr, int ldh = 0) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int KC = 64, LD = KC + 8;
    __shared__ __align__(16) _Float16 sB[256 * LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4, ct = wave & 3;
    const int d0 = (int)blockIdx.x * 64;
    const long long t0 = (long long)blockIdx.y * 64 + 16 * (wave >> 2);
    const bool live = t0 < S;
    const long long ta = live ? (t0 + l16 < S ? t0 + l16 : S - 1) : 0;
    const _Float16 *arow = xh + ta * I;
    pfg::f8 acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = pfg::f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kc = 0; kc < I; kc += KC) {
        if (kc) __syncthreads();
        for (int u = tid; u < 256 * (KC / 8); u += 512) {
            const int rr = u / (KC / 8), k = kc + (u - rr * (KC / 8)) * 8, c = rr >> 6, dd = rr & 63;
            *reinterpret_cast<uint4 *>(sB + (size_t)rr * LD + (k - kc)) = Wh[((size_t)(c * H + d0 + dd) * I + k) / 8];
        }
        __syncthreads();
        if (live)
            #pragma unroll
            for (int ks = 0; ks < KC; ks += 16) {
                const pfg::h16 a = pfg::frag(arow + kc + ks);
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pfg::frag(sB + (size_t)(c * 64 + 16 * ct + l16) * LD + ks), acc[c]);
            }
    }
    if (!live) return;
    const int d = d0 + 16 * ct + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const long long tt = t0 + 2 * i + hi;
        if (tt >= S) continue;
        float v = 0.f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float wk = w[(size_t)b * H + d], wv = add1 ? 1.f + wk : wk;
            const float hv = pfg_rv(R, (size_t)(tt * R_row + (size_t)b * H + d)) * wv * r[tt * 4 + b] * post;
            v += (1.f / (1.f + expf(-acc[b][i]))) * hv;
        }
        mixed[tt * H + d] = v / fc;
        if (mh) mh[tt * ldh + d] = hcg_h(v / fc);   /* pfg_xh_k's rounding, where the next f16 GEMM of mixed reads it */
    }
#endif
}
static int pfg_upmix(DeviceContext *ctx, ColiCudaTensor *t, float *mixed, const float *x, const void *Rv, int R_row, const float *r,
                     const float *w, float post, int add1, int S, int H, int C, float fc, cudaStream_t st, int rh) {
    const float *R = reinterpret_cast<const float *>(Rv);
    const int lo = rh & 2;   /* x before its HC_LOW (matmul_hcmix_lo): pfg_xlo16_k's path or none */
    const int pub = rh & 4;  /* mixed's f16 copy published for the next f16 GEMM (coli_cuda_pfg_x_publish): 2 returned where written */
    rh &= 1;
    static int on = -1;   /* COLI_CUDA_PFG_UPMIX=0: not taken (the up projection and the mix apart) */
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_UPMIX"); on = !(e && *e == '0'); }
    int dev = -1;
    const size_t sm = (size_t)64 * (t->I + 8) * 2;
    if (!on || C != 4 || H % 16 || t->I % 16 || t->O != C * H || t->fmt < 100 || sm > 64 * 1024 || ((uintptr_t)x & 15) || !bd_table(ctx) ||
        cudaGetDevice(&dev) != cudaSuccess || !pfg_device(dev)) { (void)cudaGetLastError(); return -1; }
    static int b64 = -1;   /* COLI_CUDA_PFG_UPMIX64=0: blocks of 256 rows by 16 columns (pfg_upmix_k) */
    if (b64 < 0) { const char *e = getenv("COLI_CUDA_PFG_UPMIX64"); b64 = !(e && *e == '0'); }
    static int h16 = -1;   /* COLI_CUDA_PFG_UPMIX_H16=0: each block decodes the weights and rounds x itself (pfg_upmix64_k) */
    if (h16 < 0) { const char *e = getenv("COLI_CUDA_PFG_UPMIX_H16"); h16 = !(e && *e == '0'); }
    if (b64 && h16 && H % 64 == 0 && t->I % 64 == 0 && dev >= 0 && dev < 64) {
        static void *buf[64]; static size_t cap[64];
        /* COLI_CUDA_PFG_UPW_CACHE (on): the weights' f16 copy kept per tensor (a 1686-token prompt's 80 decodes, Radeon 8060S) */
        static int wcache = -1;
        if (wcache < 0) { const char *e = getenv("COLI_CUDA_PFG_UPW_CACHE"); wcache = !(e && *e == '0'); }
        PfgWc *wc = nullptr;
        if (wcache) {
            for (auto &e : g_pfg_wc)
                if (e.buf && e.t == t && e.w == t->weights && e.fmt == t->fmt && e.I == t->I && e.H == H && e.dev == dev) { wc = &e; break; }
            if (!wc)
                for (auto &e : g_pfg_wc)
                    if (!e.buf) {
                        void *b = nullptr;
                        if (cudaMalloc(&b, (size_t)4 * H * t->I * 2) != cudaSuccess) { (void)cudaGetLastError(); break; }
                        coli_launch(pfg_upw16_k, (unsigned)(((long long)4 * H * (t->I / 16) + 255) / 256), 256, 0, st, (const bd_u32 *)t->weights,
                                    bd_table(ctx), t->fmt, t->row_words, t->I, 4 * H, reinterpret_cast<uint4 *>(b));
                        if (cudaGetLastError() != cudaSuccess) { cudaFree(b); break; }
                        e = PfgWc{t, t->weights, t->fmt, t->I, H, dev, b};
                        wc = &e;
                        break;
                    }
        }
        const size_t wb = wc ? 0 : (size_t)4 * H * t->I * 2, need = wb + (size_t)S * t->I * 2;
        if (cap[dev] < need) {
            if (buf[dev] && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(buf[dev]);
            buf[dev] = nullptr; cap[dev] = 0;
            if (cudaMalloc(&buf[dev], need) == cudaSuccess) cap[dev] = need;
            else { (void)cudaGetLastError(); buf[dev] = nullptr; }
        }
        if (buf[dev]) {
            uint4 *Wh = wc ? reinterpret_cast<uint4 *>(wc->buf) : reinterpret_cast<uint4 *>(buf[dev]);
            _Float16 *xh = reinterpret_cast<_Float16 *>(reinterpret_cast<char *>(buf[dev]) + wb);
            const long long nw = (long long)4 * H * (t->I / 16), n4 = (long long)S * t->I / 4;
            if (!wc)
                coli_launch(pfg_upw16_k, (unsigned)((nw + 255) / 256), 256, 0, st, (const bd_u32 *)t->weights, bd_table(ctx), t->fmt, t->row_words,
                            t->I, 4 * H, Wh);
            if (lo) coli_launch(pfg_xlo16_k, (unsigned)((n4 + 255) / 256), 256, 0, st, reinterpret_cast<const float4 *>(x), n4, fc,
                                reinterpret_cast<uint2 *>(xh));
            else coli_launch(pfg_xh16_k, (unsigned)((n4 + 255) / 256), 256, 0, st, reinterpret_cast<const float4 *>(x), n4, reinterpret_cast<uint2 *>(xh));
            int ldh = 0;
            __half *mh = pub ? reinterpret_cast<__half *>(coli_cuda_pfg_x_publish(st, mixed, S, H, &ldh)) : nullptr;
            if (rh) coli_launch(pfg_upmix64h_k<unsigned short>, dim3((unsigned)(H / 64), (unsigned)((S + 63) / 64)), 512, 0, st, (const _Float16 *)xh,
                                (const uint4 *)Wh, t->I, H, S, reinterpret_cast<const unsigned short *>(Rv), R_row, r, w, post, add1, fc, mixed, mh, ldh);
            else coli_launch(pfg_upmix64h_k<float>, dim3((unsigned)(H / 64), (unsigned)((S + 63) / 64)), 512, 0, st, (const _Float16 *)xh,
                             (const uint4 *)Wh, t->I, H, S, R, R_row, r, w, post, add1, fc, mixed, mh, ldh);
            return cuda_ok(cudaGetLastError(), "f16 up projection and mix launch (f16 operands)") ? (mh ? 2 : 1) : 0;
        }
    }
    if (rh || lo) return -1;   /* BF16 streams, x before its HC_LOW: pfg_upmix64h_k's or none */
    if (b64 && H % 64 == 0 && t->I % 64 == 0) {
        coli_launch(pfg_upmix64_k, dim3((unsigned)(H / 64), (unsigned)((S + 63) / 64)), 512, 0, st, x, (const bd_u32 *)t->weights, bd_table(ctx),
                    t->fmt, t->row_words, t->I, H, S, R, R_row, r, w, post, add1, fc, mixed);
        return cuda_ok(cudaGetLastError(), "f16 up projection and mix launch (64 x 64 blocks)") ? 1 : 0;
    }
    coli_launch(pfg_upmix_k, dim3((unsigned)(H / 16), (unsigned)((S + 255) / 256)), 512, sm, st, x, (const bd_u32 *)t->weights, bd_table(ctx),
                t->fmt, t->row_words, t->I, H, S, R, R_row, r, w, post, add1, fc, mixed);
    return cuda_ok(cudaGetLastError(), "f16 up projection and mix launch") ? 1 : 0;
}
#endif
static int bd_tensor_gemm(DeviceContext *ctx, ColiCudaTensor *t, float *y, const float *x, int S, cudaStream_t st) {
    const bd_u32 *tab = bd_table(ctx);
    static int tiles = -1;
    if (tiles < 0) { const char *e = getenv("COLI_CUDA_BD_TILES"); tiles = !(e && *e == '0'); }   /* 0: a prompt's rows on the GEMV too */
    if (!tiles || !tab || ((uintptr_t)x & 15)) return 0;
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if (pfg_gemm(ctx, t, y, x, S, st)) return 1;
#endif
    t_hcd_nomem = 0;
    if (hcm_gemm(ctx, t, y, x, S, st)) return 1;   /* Q8_0 and the K-quants: f16 mma.sync, loads apart from decoding */
    if (t_hcd_nomem) { t_hcd_nomem = 0; return 0; }   /* no memory for x's f16 copy: the GEMV (hcm_gemm) */
    if (!hcg_ok(ctx) || t->I % HCG_BK) return 0;
    dim3 g((unsigned)((t->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
    const float *bt = reinterpret_cast<const float *>(tab);
    const uint8_t *w = (const uint8_t *)t->weights;
    /* more rows than one of hcg_tile's: the 128 x 128 tiles (COLI_CUDA_BD_TILE2=0 keeps hcg_tile's) */
    static int big = -1;
    if (big < 0) { const char *e = getenv("COLI_CUDA_BD_TILE2"); big = !(e && *e == '0'); }
    if (big && S > TCG_BM) {
        dim3 g2((unsigned)((t->O + HCG2_BN - 1) / HCG2_BN), (unsigned)((S + HCG2_BM - 1) / HCG2_BM));
        HcgPart h = hcg_part(ctx, y, (long long)g2.x * g2.y, 1, S, t->I, t->O, 1, st);   /* one block a multiprocessor */
        g2.z = (unsigned)h.ns;
        HCG_BT_LAUNCH(hcg2_dense_k, t->fmt, g2, st, h.yp, x, w, bt, t->fmt, S, t->I, t->O, h.kc);
        hcg_part_sum(h, y, S, t->O, st);
        return cuda_ok(cudaGetLastError(), "block gemm launch");
    }
    HcgPart h = hcg_part(ctx, y, (long long)g.x * g.y, 2, S, t->I, t->O, 1, st);
    g.z = (unsigned)h.ns;
    HCG_BT_LAUNCH(hcg_dense_k, t->fmt, g, st, h.yp, x, w, bt, t->fmt, S, t->I, t->O, h.kc);   /* a type's own tiles where one is built */
    hcg_part_sum(h, y, S, t->O, st);
    return cuda_ok(cudaGetLastError(), "block gemm launch");
}
/* A prompt's rows of a GGUF block matrix outside this backend's tensors (the CUDA expert
 * tier's, cu_xb.cu, in the same layout: each row the file's blocks in row_words 32-bit
 * words) on bd_tensor_gemm's f16 tiles, on `stream` of `device`'s context; 0 where they do
 * not take it (no context, a format or width they decline, no f16 fragments), and the
 * caller's GEMV does. */
extern "C" int coli_cuda_bd_gemm_raw(int device, const void *w, int fmt, int I, int O, int row_words,
                                     const float *x, float *y, int S, void *stream) {   /* cu_xb.cu's, not exported */
    if (fmt < 100 || !w || !x || !y || S < 2 || I < 1 || O < 1) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    static ColiCudaTensor *t = nullptr;   /* the tier's thread only */
    if (!t && !(t = (ColiCudaTensor *)calloc(1, sizeof *t))) return 0;
    t->weights = const_cast<void *>(w); t->scales = nullptr; t->fmt = fmt; t->I = I; t->O = O; t->device = device;
    t->row_words = row_words; t->weight_bytes = (size_t)row_words * 4 * (size_t)O;
    t->pfg_w_tried = 1;   /* other rows each call: none kept */
    return bd_tensor_gemm(ctx, t, y, x, S, (cudaStream_t)stream);
}
extern "C" int coli_cuda_host_register(void *p, size_t bytes) {
    if (!p || !bytes) return 0;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return 1;
}
extern "C" void coli_cuda_host_unregister(void *p) {
    if (!p) return;
    if (cudaHostUnregister(p) != cudaSuccess) (void)cudaGetLastError();
}
/* the f16 GEMMs (sm_70 and later; not under HIP); COLI_CUDA_TC_F16=0 keeps TF32 where it runs */
static int hcg_ok(const DeviceContext *ctx) {
#if ((defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && !COLI_GPU_HAS_WMMA) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; return 0;
#elif defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    /* the tiles through rocWMMA (HCG_BODY); COLI_CUDA_TC_F16=0 the GEMV kernels as before */
    static int off = -1;
    if (off < 0) { const char *e = getenv("COLI_CUDA_TC_F16"); off = e && *e == '0'; }
    return ctx && !off;
#else
    static int off = -1;
    if (off < 0) { const char *e = getenv("COLI_CUDA_TC_F16"); const char *g = getenv("COLI_CUDA_TC_GEMM"); off = (e && *e == '0') || (g && *g == '0'); }
    return ctx && ctx->compute_major >= 7 && ctx->device_profile != Q36_GPU_TURING_GTX && !off;
#endif
}
extern "C" int coli_cuda_planar_rows(int device, int D, int I) {
    DeviceContext *ctx = find_ctx(device);
    return hcg_ok(ctx) && D > 0 && I > 0 && D % HCG_BK == 0 && I % HCG_BK == 0;
}
/* the dense chain's matmul for a prompt chunk: y[s][o] for S rows */
template<int WF>
__global__ static void __launch_bounds__(128) tcg_dense_k(float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ w,
                                                          const float *__restrict__ sc, int gs, int S, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ int rows[TCG_BM];
    int m0 = blockIdx.y * TCG_BM, M = S - m0 < TCG_BM ? S - m0 : TCG_BM;
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + (threadIdx.x < M ? threadIdx.x : 0);
    __syncthreads();
    const uint8_t *W[1] = {w}; const float *Sc[1] = {sc};
    tcg_tile<WF, 1>(y, O, rows, x, I, rows, M, W, Sc, gs, O, I, blockIdx.x * TCG_BN);
}
/* the device takes TF32 fragments (sm_80 and later; not under HIP); COLI_CUDA_TC_GEMM=0: the block kernel */
static int tcg_ok(const DeviceContext *ctx) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; return 0;
#else
    static int off = -1;
    if (off < 0) { const char *e = getenv("COLI_CUDA_TC_GEMM"); off = e && *e == '0'; }
    return ctx && ctx->compute_major >= 8 && !off;
#endif
}

/* A decode GEMV for int8 rows (fmt 1, one activation row): a warp per output row,
 * each lane 16 bytes of the row per step (I a multiple of 16), the activation in
 * shared memory, a shuffle reduction, the row's scale. quant_matmul above spends a
 * block of 256 threads on one row and reaches a quarter of the bus; this reads the
 * trunk at the bus's pace, which is what the dense chain's decode token is made of
 * (about 1.9 GB of rows on Qwen3.6-35B). The same sums as quant_matmul up to the
 * order of the float additions. */
#define GEMV_I8_ROWS 8   /* warps, and output rows, per block */
#define GEMV_I8_MAX_S 8  /* activation rows it takes: a verify's rows get a decode step's bits, as
                            the engines ask (q36_spec_step) */
#define GEMV_I8_NR 4     /* a verify's rows a block takes, every weight load shared among them */
/* NR 1: a decode step's row, a block a row as ever. NR GEMV_I8_NR: nr rows of x a block (from
 * the host: what 48 KiB of shared memory holds, up to NR), every 16-byte load of the weight
 * row shared among them; each row's sum is the NR 1 kernel's operations in their order, so
 * its bits are a decode step's (tests/test_gemv_rows_cuda.cu). Before, a verify's rows were
 * a block each and read every weight once a row. */
/* x in shared memory as float4s with one of padding after every eight (gx4): a lane's 16
 * values are four float4s and the next lane's start 72 bytes on, where 16 floats a lane apart
 * put the lanes of a load on the same banks. The values and the order of the sums are those
 * of plain floats: the layout moves no bit. A row past what 48 KiB holds padded keeps them
 * unpadded (PAD 0). */
__host__ __device__ static inline int gx4(int k) { return k + (k >> 3); }
template <int NR, int PAD>
__global__ static void __launch_bounds__(256) gemv_i8_rows(float *__restrict__ y, const float *__restrict__ x,
        const int8_t *__restrict__ w, const float *__restrict__ sc, int I, int O, int S, int nr) {
    COLI_PDL_WAIT();
    extern __shared__ float4 xs4[];
    int s0 = NR == 1 ? (int)blockIdx.y : (int)blockIdx.y * nr, nrow = NR == 1 ? 1 : min(nr, S - s0);
    int I4 = I / 4, XR = PAD ? gx4(I4) + 1 : I4;
    x += (size_t)s0 * I; y += (size_t)s0 * O;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int k = threadIdx.x; k < nrow * I4; k += 256) {
        int r = NR == 1 ? 0 : k / I4, kk = NR == 1 ? k : k - r * I4;
        xs4[r * XR + (PAD ? gx4(kk) : kk)] = x4[(size_t)r * I4 + kk];
    }
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int o = blockIdx.x * GEMV_I8_ROWS + warp;
    if (o >= O) return;
    const int8_t *row = w + (size_t)o * I;
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    for (int i0 = lane * 16; i0 < I; i0 += 32 * 16) {
        int4 v = *reinterpret_cast<const int4 *>(row + i0);
        const int8_t *b = reinterpret_cast<const int8_t *>(&v);
        float wf[16];
        #pragma unroll
        for (int k = 0; k < 16; k++) wf[k] = (float)b[k];
        int k4 = i0 / 4;
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            const float4 *xr = xs4 + r * XR;
            float4 q[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) q[j] = xr[PAD ? gx4(k4 + j) : k4 + j];
            const float *xv = reinterpret_cast<const float *>(q);
            #pragma unroll
            for (int k = 0; k < 16; k++) acc[r] += xv[k] * wf[k];
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += f8_shfl_down(a, off);
        if (lane == 0) y[(size_t)r * O + o] = a * sc[o];
    }
}
/* gemv_i8_rows' arithmetic, four outputs a warp: a lane's slice of each row of x (shared memory)
 * loaded once for the four weight rows it meets, where gemv_i8_rows loaded it again for every
 * output (at a verify's four rows the loads of x, not the weights, set the time: a 10240 x 320
 * matrix 15 us, 218 GB/s, on an RTX PRO 4000). Each output's sums in gemv_i8_rows' lanes and
 * order, so its bits. Optionally over a split of the inputs (kz splits of kc, blockIdx.y): the
 * partial sums into part[(z * S + s) * O + o], gemv_i8_sk_sum adding them in order and scaling;
 * kz 1: y scaled here. The split follows the matrix's shape alone (gemv_i8_sk_splits), so a
 * verify's rows keep a decode step's bits. */
#define GEMV_I8_OPW 4
template<int NR>
__global__ static void __launch_bounds__(256) gemv_i8_w4(float *__restrict__ y, float *__restrict__ part, const float *__restrict__ x,
        const int8_t *__restrict__ w, const float *__restrict__ sc, int I, int O, int S, int nr, int kc) {
    COLI_PDL_WAIT();
    extern __shared__ float4 xs4[];
    const int z = (int)blockIdx.y, k0 = z * kc, kn = min(kc, I - k0), s0 = (int)blockIdx.z * nr, nrow = min(nr, S - s0);
    const int K4 = kn / 4, XR = gx4(K4) + 1;
    for (int k = threadIdx.x; k < nrow * K4; k += 256) {
        int r = k / K4, kk = k - r * K4;
        xs4[r * XR + gx4(kk)] = reinterpret_cast<const float4 *>(x + (size_t)(s0 + r) * I + k0)[kk];
    }
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, o0 = ((int)blockIdx.x * GEMV_I8_ROWS + warp) * GEMV_I8_OPW;
    if (o0 >= O) return;
    const int8_t *row[GEMV_I8_OPW];
    #pragma unroll
    for (int q = 0; q < GEMV_I8_OPW; q++) row[q] = w + (size_t)(o0 + q < O ? o0 + q : o0) * I + k0;
    float acc[GEMV_I8_OPW][NR];
    #pragma unroll
    for (int q = 0; q < GEMV_I8_OPW; q++)
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[q][r] = 0.f;
    for (int i0 = lane * 16; i0 < kn; i0 += 32 * 16) {
        const int k4 = i0 / 4;
        float4 xq[NR][4];
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            #pragma unroll
            for (int j = 0; j < 4; j++) xq[r][j] = xs4[r * XR + gx4(k4 + j)];
        }
        #pragma unroll
        for (int q = 0; q < GEMV_I8_OPW; q++) {
            int4 v = *reinterpret_cast<const int4 *>(row[q] + i0);
            const int8_t *b = reinterpret_cast<const int8_t *>(&v);
            float wf[16];
            #pragma unroll
            for (int k = 0; k < 16; k++) wf[k] = (float)b[k];
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                const float *xv = reinterpret_cast<const float *>(xq[r]);
                #pragma unroll
                for (int k = 0; k < 16; k++) acc[q][r] += xv[k] * wf[k];
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < GEMV_I8_OPW; q++)
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float a = acc[q][r];
            for (int off = 16; off > 0; off >>= 1) a += f8_shfl_down(a, off);
            const int o = o0 + q;
            if (lane == 0 && o < O) {
                if (part) part[((size_t)z * S + s0 + r) * O + o] = a;
                else y[(size_t)(s0 + r) * O + o] = a * sc[o];
            }
        }
}
__global__ static void gemv_i8_sk_sum(float *__restrict__ y, const float *__restrict__ part, const float *__restrict__ sc, int O, int S, int ks) {
    COLI_PDL_WAIT();
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= S * O) return;
    float a = part[i];
    for (int z = 1; z < ks; z++) a += part[(size_t)z * S * O + i];
    y[i] = a * sc[i % O];
}
/* the splits of an int8 matrix's inputs (gemv_i8_w4): when its blocks (of 32 outputs) are fewer than
 * the multiprocessors, enough splits to fill them twice, whole steps of 512, from 2048 inputs (Qwen3.8's
 * hyper-connection read: 10240 inputs, 320 outputs, 10 blocks). COLI_CUDA_GEMV_SK=0: none. */
static int gemv_i8_sk_splits(const DeviceContext *ctx, int I, unsigned bx) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_GEMV_SK"); on = !(e && *e == '0'); }
    if (!on || bx >= (unsigned)ctx->sms || I < 2048 || I % 512) return 1;
    int ks = (int)((2u * (unsigned)ctx->sms + bx - 1) / bx);
    if (ks > I / 512) ks = I / 512;
    return ks < 2 ? 1 : ks;
}
/* COLI_CUDA_GEMV_W4=0: gemv_i8_rows, an output a warp */
static int gemv_i8_w4_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_GEMV_W4"); on = !(e && *e == '0'); }
    return on;
}
static bool gemv_i8_w4_shape(const ColiCudaTensor *t) {
    return gemv_i8_w4_on() && t->I > 4096 && (size_t)t->O * t->I >= ((size_t)1 << 21);
}
static unsigned gemv_i8_w4_blocks(int O) {
    return (unsigned)((O + GEMV_I8_ROWS * GEMV_I8_OPW - 1) / (GEMV_I8_ROWS * GEMV_I8_OPW));
}
/* COLI_CUDA_GEMV_NR=1: a verify's rows a block each, as before */
static int gemv_i8_nr_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_GEMV_NR"); on = !(e && *e == '1'); }
    return on;
}

/* The dense chain's matmul (cuda_chain.cu): the resident tensor's kernel on the
 * chain's own stream, device pointers in and out, nothing synchronized here. */
/* A prompt chunk's rows of an f32 matrix (fmt 0: a router, DeltaNet's b and a rows): quant_matmul
 * gives every (output, row) pair a block that reads the whole weight row, which took a GGUF's
 * router (256 x 2048) 6 ms a layer for 2781 rows on an RTX PRO 4000. Here a block computes a
 * BM x 64 tile of y, K in steps of 64 through shared memory, each thread BM/16 x 4 outputs, in
 * f32 fused multiply-adds: the same products as quant_matmul, summed in another order. BM 16
 * where tiles of 64 rows would leave the device's multiprocessors without two blocks each
 * (the router at 489 rows: 32 tiles). */
#define F32G_N 64
#define F32G_K 64
template<int BM>
__global__ static void __launch_bounds__(256) f32_gemm_k(float *__restrict__ y, const float *__restrict__ x,
                                                          const float *__restrict__ w, int S, int I, int O) {
    COLI_PDL_WAIT();
    constexpr int RT = BM / 16;   /* a thread's rows */
    __shared__ float xs[F32G_K][BM + 4], ws[F32G_K][F32G_N + 4];
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4, r0 = (int)blockIdx.y * BM, o0 = (int)blockIdx.x * F32G_N;
    float acc[RT][4];
    #pragma unroll
    for (int i = 0; i < RT; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < I; k0 += F32G_K) {
        for (int t = threadIdx.x; t < BM * F32G_K; t += 256) {   /* a row's 64 consecutive inputs, then the next row */
            int r = t / F32G_K, k = t % F32G_K, gk = k0 + k;
            xs[k][r] = r0 + r < S && gk < I ? x[(size_t)(r0 + r) * I + gk] : 0.f;
        }
        for (int t = threadIdx.x; t < F32G_N * F32G_K; t += 256) {
            int r = t / F32G_K, k = t % F32G_K, gk = k0 + k;
            ws[k][r] = o0 + r < O && gk < I ? w[(size_t)(o0 + r) * I + gk] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < F32G_K; k++) {
            float a[RT], b[4];
            #pragma unroll
            for (int i = 0; i < RT; i++) a[i] = xs[k][ty * RT + i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = ws[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < RT; i++) for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RT; i++) for (int j = 0; j < 4; j++) {
        int r = r0 + ty * RT + i, o = o0 + tx * 4 + j;
        if (r < S && o < O) y[(size_t)r * O + o] = acc[i][j];
    }
}
/* A decode step's rows (up to GEMV_I8_MAX_S) of an f32 matrix of few outputs and long rows
 * (Qwen3.8's hyper-connection injection, 4 x 10240; DeltaNet's b and a rows, 48 x 2560):
 * quant_matmul took the injection 18.8 us on an RTX PRO 4000, four blocks with one load at a
 * time in flight a thread (its loop reads through weight_at's format switch). This is its
 * arithmetic for fmt 0 in its order (each thread's fused multiply-adds at a stride of 256,
 * then the same tree), the bits it gives, with eight loads in flight a thread. */
__global__ static void __launch_bounds__(256) f32_gemv_k(float *__restrict__ y, const float *__restrict__ x,
                                                          const float *__restrict__ w, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ float partial[256];
    int o = (int)blockIdx.x, s = (int)blockIdx.y, i = threadIdx.x;
    const float *wr = w + (size_t)o * I, *xr = x + (size_t)s * I;
    float sum = 0.f;
    for (; i + 7 * 256 < I; i += 8 * 256) {
        float a[8], b[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = wr[i + k * 256]; }
        #pragma unroll
        for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
    }
    for (; i < I; i += 256) sum = fmaf(xr[i], wr[i], sum);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (threadIdx.x < n) partial[threadIdx.x] += partial[threadIdx.x + n];
        __syncthreads();
    }
    if (!threadIdx.x) y[(size_t)s * O + o] = partial[0];
}
/* A decode step's router and its routes in one launch (coli_cuda_router_route_async): block (o, s) the router's output o
 * of row s as f32_gemv_k computes it (its loads, its fused multiply-adds, its tree), and the block that finishes last the
 * routes (cr_route_256w: cuda_chain.cu's cc_route_256w_k's work, its copies of them, x's rows to the host and the word),
 * the logits read through the L2. With gxq the blocks o < I / 32 quantize x's block o of row s on the way, as bdx_quant
 * would (BdX's layout, bd_x_bytes(I, 1) a row: moe_bd_gu_k's gxq). The same bits as the router's launch then the
 * route's, one launch and its wait fewer; count: a word at 0 between launches (the last block puts it back) */
__global__ static void __launch_bounds__(256) router_route_k(const float *__restrict__ W, const float *__restrict__ x, int I,
        float *l, const float *__restrict__ bias, int *__restrict__ ids, float *__restrict__ w, CcRoute p,
        int *__restrict__ ids2, float *__restrict__ w2, float *xd, int nx, volatile unsigned *flag, unsigned v,
        uint4 *__restrict__ gxq, unsigned *count) {
    COLI_PDL_WAIT();
    __shared__ float partial[256];
    __shared__ unsigned last;
    const int o = (int)blockIdx.x, s = (int)blockIdx.y;
    {   /* f32_gemv_k's */
        int i = threadIdx.x;
        const float *wr = W + (size_t)o * I, *xr = x + (size_t)s * I;
        float sum = 0.f;
        for (; i + 7 * 256 < I; i += 8 * 256) {
            float a[8], b[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = wr[i + k * 256]; }
            #pragma unroll
            for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
        }
        for (; i < I; i += 256) sum = fmaf(xr[i], wr[i], sum);
        partial[threadIdx.x] = sum;
        __syncthreads();
        for (int n = 128; n; n >>= 1) {
            if (threadIdx.x < n) partial[threadIdx.x] += partial[threadIdx.x + n];
            __syncthreads();
        }
        if (!threadIdx.x) l[p.l_off + s * p.l_row + o] = partial[0];
    }
    if (gxq && o < I / 32 && threadIdx.x == 32) {
        uint4 *row = gxq + (size_t)s * (bd_x_bytes(I, 1) / 16);
        float *rdx = reinterpret_cast<float *>(row + bd_xq_row(I));
        bdx_quant_block(x + (size_t)s * I, I, 0, o, row, rdx, reinterpret_cast<int *>(rdx + I / 32));
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(count, 1u) == gridDim.x * gridDim.y - 1u;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *count = 0u;
    __threadfence();
    cr_route_256w(l, bias, ids, w, p, ids2, w2, x, xd, nx, flag, v, (int)(threadIdx.x >> 5));
}
/* router_route_k with a warp an output (COLI_CUDA_ROUTER_WARP, on): the warp's lane l plays f32_gemv_k's threads l, l + 32,
 * .. l + 224 (each its loads and fused multiply-adds in the same order), the tree's steps of 128 down to 32 in the lane's
 * registers and those of 16 down to 1 by shuffles, so each logit is f32_gemv_k's bit for bit; then the routes as there.
 * router_route_k spent a block of 256 threads and eight barriers on each of 256 outputs of each row: 15 us a layer for
 * Qwen4-35B-A3B's 256 x 2048 router on an RTX PRO 4000 Blackwell (the reference engine's routes 6 us) */
#define RRW_WARPS 8   /* 256 threads: cr_route_256w's 8 warps, a row each (S <= 8) */
__global__ static void __launch_bounds__(32 * RRW_WARPS) router_route_w(const float *__restrict__ W, const float *__restrict__ x, int I,
        float *l, const float *__restrict__ bias, int *__restrict__ ids, float *__restrict__ w, CcRoute p,
        int *__restrict__ ids2, float *__restrict__ w2, float *xd, int nx, volatile unsigned *flag, unsigned v,
        uint4 *__restrict__ gxq, unsigned *count) {
    COLI_PDL_WAIT();
    __shared__ unsigned last;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, o = blockIdx.x * RRW_WARPS + wp;
    if (o < p.E) {
        const float *wr = W + (size_t)o * I;
        for (int s = 0; s < p.S; s++) {
            const float *xr = x + (size_t)s * I;
            float part[8];
            #pragma unroll
            for (int j = 0; j < 8; j++) {   /* f32_gemv_k's thread lane + 32 j */
                int i = lane + 32 * j;
                float sum = 0.f;
                for (; i + 7 * 256 < I; i += 8 * 256) {
                    float a[8], b[8];
                    #pragma unroll
                    for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = wr[i + k * 256]; }
                    #pragma unroll
                    for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
                }
                for (; i < I; i += 256) sum = fmaf(xr[i], wr[i], sum);
                part[j] = sum;
            }
            /* the tree: n = 128, 64, 32 between a lane's own threads, then 16 .. 1 across the lanes */
            #pragma unroll
            for (int j = 0; j < 4; j++) part[j] += part[j + 4];
            #pragma unroll
            for (int j = 0; j < 2; j++) part[j] += part[j + 2];
            part[0] += part[1];
            float t = part[0];
            #pragma unroll
            for (int n = 16; n; n >>= 1) { const float u = __shfl_down_sync(0xffffffffu, t, n); if (lane < n) t += u; }
            if (lane == 0) l[p.l_off + s * p.l_row + o] = t;
        }
    }
    if (gxq && lane == 0) {   /* x's blocks of 32 quantized as router_route_k's blocks o < I / 32 did, a warp a block */
        for (int q = blockIdx.x * RRW_WARPS + wp; q < I / 32; q += gridDim.x * RRW_WARPS)
            for (int s = 0; s < p.S; s++) {
                uint4 *row = gxq + (size_t)s * (bd_x_bytes(I, 1) / 16);
                float *rdx = reinterpret_cast<float *>(row + bd_xq_row(I));
                bdx_quant_block(x + (size_t)s * I, I, 0, q, row, rdx, reinterpret_cast<int *>(rdx + I / 32));
            }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(count, 1u) == gridDim.x - 1u;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *count = 0u;
    __threadfence();
    cr_route_256w(l, bias, ids, w, p, ids2, w2, x, xd, nx, flag, v, (int)(threadIdx.x >> 5));   /* as router_route_k's 8 warps: a row each */
}
static int router_warp_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ROUTER_WARP"); on = !(e && *e == '0'); }
    return on;
}
/* router_route_k's launch: t an f32 matrix of p->E = 256 rows of I >= 1024 (tensor_gemm_async's f32_gemv_k), S of 1 to 8
 * rows of x (I floats each, packed), the logits at l as p says (l_off, l_row); ids2 and w2 (or none), xd with nx = I (or
 * none), flag's word v (or none), gxq (S rows of bd_x_bytes(I, 1), I a multiple of 128, or none) as router_route_k takes
 * them. 1 launched, 0 a failure, -1 not taken */
extern "C" int coli_cuda_router_route_async(const ColiCudaTensor *t, const float *x, float *l, const float *bias, int *ids, float *w,
                                            const CcRoute *p, int *ids2, float *w2, float *xd, int nx, volatile unsigned *flag, unsigned v,
                                            void *gxq, unsigned *count, void *stream) {
    if (fault_injected()) return 0;
    if (!t || !t->weights || t->fmt != 0 || !x || !l || !ids || !w || !p || !count || p->S < 1 || p->S > GEMV_I8_MAX_S || p->S > 8 ||
        p->E != 256 || t->O != p->E || t->I < 1024 || (!ids2) != (!w2) || (xd && nx != t->I) || (gxq && t->I % 128)) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return 0;
    if (router_warp_on())
        coli_launch(router_route_w, dim3((unsigned)((t->O + RRW_WARPS - 1) / RRW_WARPS)), 32 * RRW_WARPS, 0, (cudaStream_t)stream, (const float *)t->weights,
                    x, t->I, l, bias, ids, w, *p, ids2, w2, xd, xd ? nx : 0, flag, v, (uint4 *)gxq, count);
    else
    coli_launch(router_route_k, dim3((unsigned)t->O, (unsigned)p->S), 256, 0, (cudaStream_t)stream, (const float *)t->weights, x, t->I, l, bias,
                ids, w, *p, ids2, w2, xd, xd ? nx : 0, flag, v, (uint4 *)gxq, count);
    return cuda_ok(cudaGetLastError(), "chain router and routes launch");
}
/* f32_gemm_k's products on the tensor cores in three TF32 parts (sm_80 and later): x = xh + xl,
 * w = wh + wl, each part rounded to TF32, xh wh and the corrections xh wl + xl wh summed apart in
 * fp32 (xl wl, below f32's last bits, dropped): f32's precision within a few units, as a
 * router's top-k needs (one TF32 product, 10 bits, moves an expert's place in a near tie).
 * A block of 128 threads takes 64 rows x 64 outputs, K in steps of 16 through shared memory
 * (cp.async, three stages, rows of 64 bytes swizzled as hcm_dense_k's); warp w rows 32 (w & 1),
 * outputs 32 (w >> 1): 2 x 4 products of 16 x 8 a k8, the fragments by ldmatrix. blockIdx.z: a
 * split K's part, its partial sums into its own S x O of y. Qwen3.6's router (2048 x 257) at
 * 512 rows took f32_gemm_k 251 us, its DeltaNet b and a rows (2048 x 64, 32 blocks) 173. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
#define F32T_BODY 1
#else
#define F32T_BODY 0
#endif
#if F32T_BODY
__device__ __forceinline__ bd_u32 f32t_tf32(float f) { bd_u32 r; asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(f)); return r; }
__device__ __forceinline__ void f32t_mma(float (&c)[4], const bd_u32 (&a)[4], bd_u32 b0, bd_u32 b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__global__ static void __launch_bounds__(128) f32t_gemm_k(float *__restrict__ y, const float *__restrict__ x,
                                                           const float *__restrict__ w, int S, int I, int O, int kc) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, TB = 64 * 64;   /* stages; bytes a 64 x 16 tile */
    __shared__ __align__(128) unsigned char sm[XS * 2 * TB];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64, kb0 = blockIdx.z * kc, K = I - kb0 < kc ? I - kb0 : kc, nk = (K + 15) / 16;
    y += (size_t)blockIdx.z * S * O;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    /* a stage's 256 chunks of x and 256 of w: the thread's rows (t >> 2) + 32 q, chunk t & 3 */
    const int cr = t >> 2, cc = t & 3;
    #define F32T_LD(st_, kb_) do { \
        _Pragma("unroll") for (int q = 0; q < 2; q++) { \
            int r_ = cr + 32 * q, k_ = kb0 + (kb_) * 16 + cc * 4; bool kin_ = k_ < kb0 + K; \
            bool xo_ = m0 + r_ < S && kin_, wo_ = n0 + r_ < O && kin_; \
            hcm_cp16(s0 + (st_) * 2 * TB + hcm_swz(r_, cc), xo_ ? (const void *)(x + (size_t)(m0 + r_) * I + k_) : (const void *)x, xo_); \
            hcm_cp16(s0 + (st_) * 2 * TB + TB + hcm_swz(r_, cc), wo_ ? (const void *)(w + (size_t)(n0 + r_) * I + k_) : (const void *)w, wo_); \
        } \
    } while (0)
    /* tot: xh wh, a step's products (acc) added in fp32 after each step: the tensor cores' own
     * sum truncates, 2.7e-5 of the rms down 2048 inputs against 2.7e-6 so; cor: the corrections
     * xh wl + xl wh, apart (added to the large sum, they lost bits) */
    float tot[2][4][4], cor[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) {
        if (s < nk) F32T_LD(s, s);
        asm volatile("cp.async.commit_group;\n");
    }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        {
            int nx = kb + XS - 1;
            if (nx < nk) F32T_LD(nx % XS, nx);
            asm volatile("cp.async.commit_group;\n");
        }
        const unsigned xb = s0 + (kb % XS) * 2 * TB, wb = xb + TB;
        float acc[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            bd_u32 ah[2][4], al[2][4], bh[2][4], bl[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                bd_u32 r[4];
                hcm_ldm4(r, xb + hcm_swz(wr * 32 + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(r[e]); ah[i][e] = f32t_tf32(f); al[i][e] = f32t_tf32(f - __uint_as_float(ah[i][e])); }
            }
            #pragma unroll
            for (int jp = 0; jp < 2; jp++) {
                bd_u32 r[4];
                hcm_ldm4(r, wb + hcm_swz(wc * 32 + jp * 16 + bn, 2 * kk + bc));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(r[e]); bh[jp][e] = f32t_tf32(f); bl[jp][e] = f32t_tf32(f - __uint_as_float(bh[jp][e])); }
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int jp = j >> 1, o = 2 * (j & 1);
                    f32t_mma(cor[i][j], ah[i], bl[jp][o], bl[jp][o + 1]);
                    f32t_mma(cor[i][j], al[i], bh[jp][o], bh[jp][o + 1]);
                    f32t_mma(acc[i][j], ah[i], bh[jp][o], bh[jp][o + 1]);
                }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc[i][j][e];
    }
    #undef F32T_LD
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e += 2) {
                int r = m0 + wr * 32 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * 32 + j * 8 + tig * 2;
                if (r >= S) continue;
                float *yr = y + (size_t)r * O + c;
                if (c < O) yr[0] = tot[i][j][e] + cor[i][j][e];
                if (c + 1 < O) yr[1] = tot[i][j][e + 1] + cor[i][j][e + 1];
            }
#else
    (void)y; (void)x; (void)w; (void)S; (void)I; (void)O; (void)kc;
#endif
}
/* f32t_gemm_k where it runs (sm_80 and later, rows of 16-byte multiples, aligned): K split while
 * the blocks fill less than a wave, 256 inputs a split at least. 0: not taken. COLI_CUDA_F32T=0
 * keeps f32_gemm_k. */
static int f32t_gemm(DeviceContext *ctx, float *y, const float *x, const float *w, int S, int I, int O, cudaStream_t st) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; (void)y; (void)x; (void)w; (void)S; (void)I; (void)O; (void)st; return 0;
#else
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_F32T"); on = !(e && *e == '0'); }
    if (!on || ctx->compute_major < 8 || I % 4 || ((uintptr_t)x & 15) || ((uintptr_t)w & 15)) return 0;
    long long blocks = (long long)((O + 63) / 64) * ((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 256 ? f : I / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((I + ns - 1) / ns + 15) / 16 * 16;
    ns = (I + kc - 1) / kc;
    float *yp = y;
    void *scr = NULL;
    if (ns > 1) {
        if (cudaMallocAsync(&scr, (size_t)ns * S * O * sizeof(float), st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        yp = (float *)scr;
    }
    coli_launch(f32t_gemm_k, dim3((unsigned)((O + 63) / 64), (unsigned)((S + 63) / 64), (unsigned)ns), 128, 0, st, yp, x, w, S, I, O, kc);
    if (ns > 1) {
        long long ny = (long long)S * O;
        coli_launch(hcm_sum_k, dim3((unsigned)((ny + 255) / 256)), 256, 0, st, y, (const float *)yp, ny, ns);
    }
    cudaError_t le = cudaGetLastError();
    if (scr) (void)cudaFreeAsync(scr, st);
    return cuda_ok(le, "f32 tensor-core gemm launch");
#endif
}
static int f32_gemm_launch(DeviceContext *ctx, float *y, const float *x, const float *w, int S, int I, int O, cudaStream_t st) {
    if (f32t_gemm(ctx, y, x, w, S, I, O, st)) return 1;
    unsigned gx = (unsigned)((O + F32G_N - 1) / F32G_N), big = (unsigned)((S + 63) / 64);
    if ((long)gx * big >= 2L * (ctx->sms > 0 ? ctx->sms : 1)) coli_launch(f32_gemm_k<64>, dim3(gx, big), 256, 0, st, y, x, w, S, I, O);
    else coli_launch(f32_gemm_k<16>, dim3(gx, (unsigned)((S + 15) / 16)), 256, 0, st, y, x, w, S, I, O);
    return cuda_ok(cudaGetLastError(), "chain f32 gemm launch");
}

/* ---- a vision tower on the device (see backend_cuda.h) -------------------- */
/* The Qwen towers' matrices went through coli_cuda_matmul, a block per (output, row) pair reading
 * the whole weight row, and every activation crossed the bus both ways each matrix: Qwen4-35B-A3B's
 * tower took 12.4 s for a 1280 x 960 picture (4800 patches) on an RTX PRO 4000, 11.1 of them in
 * the matrices (350 GFLOP/s). Here the matrices are f32_gemm_launch's tiles and a call's blocks run
 * on the card one after the other, x crossing once each way. */

/* a row's LayerNorm, a block of 256 threads a row: mean and variance in double, then
 * (x - mean) * rsqrt(var + eps) * w + b, as qwen38_vision.h's q38v_layernorm */
__global__ static void __launch_bounds__(256) vis_ln_k(float *__restrict__ y, const float *__restrict__ x,
                                                        const float *__restrict__ w, const float *__restrict__ b,
                                                        int width, float eps) {
    __shared__ double red[256];
    const float *xr = x + (size_t)blockIdx.x * width;
    float *yr = y + (size_t)blockIdx.x * width;
    double s = 0.0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += xr[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    const double mean = red[0] / width;
    __syncthreads();
    double v = 0.0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { const double d = xr[i] - mean; v += d * d; }
    red[threadIdx.x] = v;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    const float inv = (float)(1.0 / sqrt(red[0] / width + (double)eps));
    for (int i = threadIdx.x; i < width; i += blockDim.x) yr[i] = (float)(xr[i] - mean) * inv * w[i] + b[i];
}

/* rotate_half on q and k of every row, head by head, by the 2D RoPE's tables ct / st [n][D];
 * qkv is [n][3][heads][D] */
__global__ static void vis_rope_k(float *__restrict__ qkv, const float *__restrict__ ct, const float *__restrict__ st,
                                  int n, int heads, int D) {
    const int half = D / 2;
    const size_t total = (size_t)n * 2 * heads * half;
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (size_t)gridDim.x * blockDim.x) {
        const int d = (int)(t % half);
        size_t r = t / half;
        const int h = (int)(r % heads); r /= heads;
        const int part = (int)(r % 2);
        const size_t i = r / 2;
        float *p = qkv + (i * 3 + part) * (size_t)heads * D + (size_t)h * D;
        const float *c = ct + i * D, *s = st + i * D;
        const float a = p[d], bb = p[d + half];
        p[d] = a * c[d] - bb * s[d];
        p[d + half] = bb * c[d + half] + a * s[d + half];
    }
}

/* y [rows][O] + b: kept (mode 0), through GELU-tanh (1, the blocks' MLP), or added to r (2, the residual) */
__global__ static void vis_bias_k(float *__restrict__ y, const float *__restrict__ b, float *__restrict__ r,
                                  long long total, int O, int mode) {
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long long)gridDim.x * blockDim.x) {
        const float v = y[t] + b[t % O];
        if (mode == 2) r[t] += v;
        else if (mode == 1) y[t] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        else y[t] = v;
    }
}
static unsigned vis_grid(long long total) {
    long long g = (total + 255) / 256;
    return (unsigned)(g < 65535 ? (g > 0 ? g : 1) : 65535);
}
static int vis_bias(float *y, const float *b, float *r, long long rows, int O, int mode, cudaStream_t st) {
    const long long total = rows * O;
    coli_launch(vis_bias_k, dim3(vis_grid(total)), 256, 0, st, y, b, r, total, O, mode);
    return cuda_ok(cudaGetLastError(), "vision bias launch");
}
static int vis_attn_launch(const float *qkv, float *out, int n, int heads, int D, float scale, cudaStream_t st) {
    dim3 grid((unsigned)((n + 127) / 128), (unsigned)heads);
    switch (D) {
    case 64: coli_launch(vis_attn_k<64>, grid, 128, 0, st, qkv, out, n, heads, scale); break;
    case 72: coli_launch(vis_attn_k<72>, grid, 128, 0, st, qkv, out, n, heads, scale); break;
    case 80: coli_launch(vis_attn_k<80>, grid, 128, 0, st, qkv, out, n, heads, scale); break;
    case 96: coli_launch(vis_attn_k<96>, grid, 128, 0, st, qkv, out, n, heads, scale); break;
    case 128: coli_launch(vis_attn_k<128>, grid, 128, 0, st, qkv, out, n, heads, scale); break;
    default: return 0;
    }
    return cuda_ok(cudaGetLastError(), "vision attention launch");
}

extern "C" int coli_cuda_vision_linear(int device, float *y, const float *x, const float *w, int S, int I, int O) {
    if (fault_injected()) return 0;
    if (S < 1 || I < 1 || O < 1 || !y || !x || !w) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    const size_t wb = (size_t)O * I, xb = (size_t)S * I, yb = (size_t)S * O, pad = 64;
    const size_t wo = 0, xo = (wb + pad - 1) / pad * pad, yo = xo + (xb + pad - 1) / pad * pad;
    float *dev = nullptr;
    if (cudaMalloc(&dev, (yo + yb) * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    cudaStream_t st = nullptr;
    int ok = cuda_ok(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "vision stream") &&
             cuda_ok(cudaMemcpyAsync(dev + wo, w, wb * sizeof(float), cudaMemcpyHostToDevice, st), "vision matrix upload") &&
             cuda_ok(cudaMemcpyAsync(dev + xo, x, xb * sizeof(float), cudaMemcpyHostToDevice, st), "vision input upload") &&
             f32_gemm_launch(ctx, dev + yo, dev + xo, dev + wo, S, I, O, st) &&
             cuda_ok(cudaMemcpyAsync(y, dev + yo, yb * sizeof(float), cudaMemcpyDeviceToHost, st), "vision output download") &&
             cuda_ok(cudaStreamSynchronize(st), "vision matrix");
    if (st) (void)cudaStreamDestroy(st);
    (void)cudaFree(dev);
    return ok;
}

/* a block's weights in one device buffer, each array at a 64-float boundary (f32_gemm_launch's
 * tensor-core path reads 16-byte aligned rows) */
struct VisBlockLayout { size_t n1w, n1b, n2w, n2b, qkvw, qkvb, projw, projb, fc1w, fc1b, fc2w, fc2b, total; };
static VisBlockLayout vis_block_layout(int H, int inter) {
    VisBlockLayout L;
    size_t at = 0;
    auto put = [&](size_t n) { const size_t o = at; at += (n + 63) / 64 * 64; return o; };
    L.n1w = put(H); L.n1b = put(H); L.n2w = put(H); L.n2b = put(H);
    L.qkvb = put((size_t)3 * H); L.projb = put(H); L.fc1b = put(inter); L.fc2b = put(H);
    L.qkvw = put((size_t)3 * H * H); L.projw = put((size_t)H * H); L.fc1w = put((size_t)inter * H); L.fc2w = put((size_t)H * inter);
    L.total = at;
    return L;
}
static int vis_block_upload(float *dst, const VisBlockLayout &L, const ColiCudaVisBlock *b, int H, int inter, cudaStream_t st) {
    const struct { size_t off; const float *src; size_t n; } parts[] = {
        {L.n1w, b->norm1_w, (size_t)H}, {L.n1b, b->norm1_b, (size_t)H}, {L.n2w, b->norm2_w, (size_t)H}, {L.n2b, b->norm2_b, (size_t)H},
        {L.qkvb, b->qkv_b, (size_t)3 * H}, {L.projb, b->proj_b, (size_t)H}, {L.fc1b, b->fc1_b, (size_t)inter}, {L.fc2b, b->fc2_b, (size_t)H},
        {L.qkvw, b->qkv_w, (size_t)3 * H * H}, {L.projw, b->proj_w, (size_t)H * H},
        {L.fc1w, b->fc1_w, (size_t)inter * H}, {L.fc2w, b->fc2_w, (size_t)H * inter},
    };
    for (const auto &p : parts) {
        if (!p.src) return 0;
        if (!cuda_ok(cudaMemcpyAsync(dst + p.off, p.src, p.n * sizeof(float), cudaMemcpyHostToDevice, st), "vision block upload")) return 0;
    }
    return 1;
}

extern "C" int coli_cuda_vision_blocks(int device, float *x, int n, int heads, int D, int inter, float eps,
                                       const float *cos_t, const float *sin_t, const ColiCudaVisBlock *blocks, int count) {
    if (fault_injected()) return 0;
    if (n < 1 || heads < 1 || inter < 1 || count < 1 || !x || !cos_t || !sin_t || !blocks) return 0;
    if (D != 64 && D != 72 && D != 80 && D != 96 && D != 128) return 0;   /* vis_attn_k's widths: the CPU's */
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    const int H = heads * D;
    const VisBlockLayout L = vis_block_layout(H, inter);
    const size_t nH = (size_t)n * H, pad = 64;
    auto up = [&](size_t v) { return (v + pad - 1) / pad * pad; };
    /* the MLP a slice of rows at a time: its hidden rows (inter wide) are the largest buffer. Where the card
     * (an expert tier fills it) refuses that, a light layout: slices of 1024 rows and one block's weights,
     * the next block's crossing after this one computes (a 1920 x 1080 picture's 8160 rows of Qwen4's tower
     * 488 -> 305 MB) */
    int MR = n < 8192 ? n : 8192, single = 0;
    size_t ox = 0, ot, oq, oa, om, oc, os, ow0, ow1, total;
    float *dev = nullptr;
    for (;;) {
        ot = ox + up(nH); oq = ot + up(nH); oa = oq + up(3 * nH); om = oa + up(nH);
        oc = om + up((size_t)MR * inter); os = oc + up((size_t)n * D); ow0 = os + up((size_t)n * D);
        ow1 = single ? ow0 : ow0 + L.total; total = ow1 + L.total;
        if (cudaMalloc(&dev, total * sizeof(float)) == cudaSuccess) {
            if (single) std::fprintf(stderr, "[CUDA] vision blocks: the light layout, %.0f MB on device %d (the full one refused)\n",
                                     total * 4.0 / 1048576.0, device);
            break;
        }
        (void)cudaGetLastError();
        dev = nullptr;
        if (single) {
            std::fprintf(stderr, "[CUDA] vision blocks: %.0f MB refused on device %d; the matrices one at a time\n",
                         total * 4.0 / 1048576.0, device);
            return 0;
        }
        single = 1;
        if (MR > 1024) MR = 1024;
    }
    float *dx = dev + ox, *dt = dev + ot, *dq = dev + oq, *da = dev + oa, *dm = dev + om, *dc = dev + oc, *ds = dev + os;
    float *dw[2] = {dev + ow0, dev + ow1};
    cudaStream_t cs = nullptr, us = nullptr;
    cudaEvent_t ev_up[2] = {nullptr, nullptr}, ev_used[2] = {nullptr, nullptr};
    int ok = cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "vision stream") &&
             cuda_ok(cudaStreamCreateWithFlags(&us, cudaStreamNonBlocking), "vision upload stream");
    for (int k = 0; k < 2 && ok; k++)
        ok = cuda_ok(cudaEventCreateWithFlags(&ev_up[k], cudaEventDisableTiming), "vision event") &&
             cuda_ok(cudaEventCreateWithFlags(&ev_used[k], cudaEventDisableTiming), "vision event");
    ok = ok && cuda_ok(cudaMemcpyAsync(dx, x, nH * sizeof(float), cudaMemcpyHostToDevice, cs), "vision rows upload") &&
         cuda_ok(cudaMemcpyAsync(dc, cos_t, (size_t)n * D * sizeof(float), cudaMemcpyHostToDevice, cs), "vision rope upload") &&
         cuda_ok(cudaMemcpyAsync(ds, sin_t, (size_t)n * D * sizeof(float), cudaMemcpyHostToDevice, cs), "vision rope upload") &&
         vis_block_upload(dw[0], L, &blocks[0], H, inter, us) && cuda_ok(cudaEventRecord(ev_up[0], us), "vision event");
    const float scale = 1.f / sqrtf((float)D);
    for (int l = 0; l < count && ok; l++) {
        const int k = single ? 0 : l & 1;
        if (single && l > 0)   /* one buffer: the block's weights after the one before is done with it */
            ok = vis_block_upload(dw[0], L, &blocks[l], H, inter, cs);
        else if (!single && l + 1 < count) {   /* the next block's weights while this one computes, into the buffer block l - 1 used */
            if (l >= 1) ok = cuda_ok(cudaStreamWaitEvent(us, ev_used[k ^ 1], 0), "vision wait");
            ok = ok && vis_block_upload(dw[k ^ 1], L, &blocks[l + 1], H, inter, us) && cuda_ok(cudaEventRecord(ev_up[k ^ 1], us), "vision event");
        }
        const float *w = dw[k];
        ok = ok && (l > 0 && single ? 1 : cuda_ok(cudaStreamWaitEvent(cs, ev_up[k], 0), "vision wait"));
        if (!ok) break;
        coli_launch(vis_ln_k, dim3((unsigned)n), 256, 0, cs, dt, (const float *)dx, w + L.n1w, w + L.n1b, H, eps);
        ok = cuda_ok(cudaGetLastError(), "vision layernorm launch") &&
             f32_gemm_launch(ctx, dq, dt, w + L.qkvw, n, H, 3 * H, cs) && vis_bias(dq, w + L.qkvb, nullptr, n, 3 * H, 0, cs);
        if (!ok) break;
        const long long rt = (long long)n * 2 * heads * (D / 2);
        coli_launch(vis_rope_k, dim3(vis_grid(rt)), 256, 0, cs, dq, (const float *)dc, (const float *)ds, n, heads, D);
        ok = cuda_ok(cudaGetLastError(), "vision rope launch") && vis_attn_launch(dq, da, n, heads, D, scale, cs) &&
             f32_gemm_launch(ctx, dt, da, w + L.projw, n, H, H, cs) && vis_bias(dt, w + L.projb, dx, n, H, 2, cs);
        if (!ok) break;
        coli_launch(vis_ln_k, dim3((unsigned)n), 256, 0, cs, dt, (const float *)dx, w + L.n2w, w + L.n2b, H, eps);
        ok = cuda_ok(cudaGetLastError(), "vision layernorm launch");
        for (int r0 = 0; r0 < n && ok; r0 += MR) {   /* fc2's rows into da (the attention's, read already) */
            const int m = n - r0 < MR ? n - r0 : MR;
            ok = f32_gemm_launch(ctx, dm, dt + (size_t)r0 * H, w + L.fc1w, m, H, inter, cs) && vis_bias(dm, w + L.fc1b, nullptr, m, inter, 1, cs) &&
                 f32_gemm_launch(ctx, da + (size_t)r0 * H, dm, w + L.fc2w, m, inter, H, cs) &&
                 vis_bias(da + (size_t)r0 * H, w + L.fc2b, dx + (size_t)r0 * H, m, H, 2, cs);
        }
        ok = ok && cuda_ok(cudaEventRecord(ev_used[k], cs), "vision event");
    }
    /* x comes down only whole: a failure leaves the caller's rows as they were */
    float *host = ok ? (float *)std::malloc(nH * sizeof(float)) : nullptr;
    ok = ok && host && cuda_ok(cudaMemcpyAsync(host, dx, nH * sizeof(float), cudaMemcpyDeviceToHost, cs), "vision rows download");
    if (cs) ok = cuda_ok(cudaStreamSynchronize(cs), "vision blocks") && ok;
    if (us) ok = cuda_ok(cudaStreamSynchronize(us), "vision uploads") && ok;
    if (ok) std::memcpy(x, host, nH * sizeof(float));
    std::free(host);
    for (int k = 0; k < 2; k++) { if (ev_up[k]) (void)cudaEventDestroy(ev_up[k]); if (ev_used[k]) (void)cudaEventDestroy(ev_used[k]); }
    if (cs) (void)cudaStreamDestroy(cs);
    if (us) (void)cudaStreamDestroy(us);
    (void)cudaFree(dev);
    return ok;
}
/* y[S, O] = silu(x Wg^T) * (x Wu^T) for two GGUF block tensors of one type and shape, in one
 * hcm_dense_k pass (a prompt chunk's rows of a SwiGLU MLP: the gate's and the up's outputs never
 * leave the multiprocessor); a decode step's rows (BD_GEMV_MAX_S at most) in one GEMV pass
 * (bd_gemv_i8_k's GLU: the bits of the two GEMVs and CC_EW_SWIGLU, three kernels into one).
 * 0: not taken here (another type, GQ_EXACT), the caller's two GEMMs and its CC_EW_SWIGLU do it.
 * COLI_CUDA_GLU=0 never. */
extern "C" int coli_cuda_tensor_glu_async(ColiCudaTensor *tg, ColiCudaTensor *tu, float *y_dev, const float *x_dev, int S, void *stream) {
    static int on = -1, dec = -1;
    if (on < 0) {
        const char *e = getenv("COLI_CUDA_GLU"), *f = getenv("COLI_CUDA_BD_FLOAT"), *q = getenv("GQ_EXACT"), *b = getenv("COLI_CUDA_BD_TILES");
        dec = !(e && *e == '0') && !(f && *f == '1') && !(q && *q == '1');
        on = dec && !(b && *b == '0');
    }
    if (fault_injected() || !tg || !tu || !y_dev || !x_dev || S < 1 || tg->fmt < 100 || ((uintptr_t)x_dev & 15)) return 0;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    /* rows bd_mmg_k takes: the two matmuls apart on it (the caller's), the bits of the GEMVs and the product */
    if (bd_mmq_takes(find_ctx(tg->device), tg, S) && bd_mmq_takes(find_ctx(tu->device), tu, S)) return 0;
#endif
    if (S <= BD_GEMV_MAX_S) {
        if (!dec || tu->fmt != tg->fmt || tu->I != tg->I || tu->O != tg->O || tu->row_words != tg->row_words || tu->device != tg->device) return 0;
        DeviceContext *bc = find_ctx(tg->device);
        const bd_u32 *tab = select_ctx(bc) ? bd_table(bc) : nullptr;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
        /* both in Volta's own form: two matmuls and the product (the caller's), the same bits */
        const bd_u32 *rg = tab ? bdrp_of(bc, tg, tu) : nullptr, *ru = tab ? bdrp_of(bc, tu, tg) : nullptr;
        if (rg && ru) return 0;
#endif
        if (!tab || !bd_glu_launch(y_dev, x_dev, (const bd_u32 *)tg->weights, (const bd_u32 *)tu->weights, tab, tg->fmt, tg->I, tg->O,
                                   tg->row_words, S, bc->smem_optin, (cudaStream_t)stream)) return 0;
        return cuda_ok(cudaGetLastError(), "block glu launch");
    }
    if (!on) return 0;
    DeviceContext *ctx = find_ctx(tg->device);
    if (!select_ctx(ctx) || !bd_table(ctx)) return 0;
    return hcm_gemm(ctx, tg, y_dev, x_dev, S, (cudaStream_t)stream, tu);
}
/* y[k] = x W[k]^T for n GGUF block tensors of one type, width and device that read the same S rows of x (a decode
 * step's or a verify's: BD_GEMV_NR rows at most), in one launch (bd_gemv_multi_launch: x quantized once, every
 * output the bits of its own GEMV). 0: not taken here (fewer than 2 tensors, another type or width, rows bd_mmg_k
 * takes, GQ_EXACT's float form, COLI_CUDA_MULTI=0): the caller's matmuls do them. */
static int coli_cuda_tensor_multi_impl(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *x_dev, const float *const *xs,
                                       int S, void *stream, const int *ep, const float *fc);
extern "C" int coli_cuda_tensor_multi_async(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *x_dev, int S, void *stream,
                                            const int *ep, const float *fc) {
    return coli_cuda_tensor_multi_impl(t, n, y_dev, x_dev, nullptr, S, stream, ep, fc);
}
/* the same for one row with each tensor's own x (xs[k]) */
extern "C" int coli_cuda_tensor_multi_xs_async(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *const *xs, void *stream) {
    if (!xs) return 0;
    for (int k = 0; k < n; k++) if (!xs[k] || ((uintptr_t)xs[k] & 15)) return 0;
    return coli_cuda_tensor_multi_impl(t, n, y_dev, xs[0], xs, 1, stream, nullptr, nullptr);
}
static int coli_cuda_tensor_multi_impl(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *x_dev, const float *const *xs,
                                       int S, void *stream, const int *ep, const float *fc) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("COLI_CUDA_MULTI"), *f = getenv("COLI_CUDA_BD_FLOAT"), *q = getenv("GQ_EXACT");
        on = !(e && *e == '0') && !(f && *f == '1') && !(q && *q == '1');
    }
    /* up to BD_GEMV_MAX_S rows: past BD_GEMV_NR only where the split form takes them (bd_gemv_multi_t), the GEMV's then */
    if (!on || fault_injected() || !t || !y_dev || !x_dev || n < 1 || (n < 2 && !(ep && ep[0])) || n > BD_MULTI_MAX || S < 1 || S > BD_GEMV_MAX_S ||
        ((uintptr_t)x_dev & 15)) return 0;
    BdMulti P = {};
    for (int k = 0; k < n; k++) {
        const ColiCudaTensor *a = t[k];
        if (!a || !y_dev[k] || a->fmt < 100 || a->fmt != t[0]->fmt || a->I != t[0]->I || a->row_words != t[0]->row_words ||
            a->device != t[0]->device) return 0;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
        /* a verify's rows in the one launch too, where bd_mmg_k would take each matrix (the same bits: bd_mmg_k gives
         * each row the GEMV's; Qwen4's decode with MTP +1.5%); COLI_CUDA_MULTI_MMQ=0 leaves them to bd_mmg_k */
        static int mmq_too = -1;
        if (mmq_too < 0) { const char *e = getenv("COLI_CUDA_MULTI_MMQ"); mmq_too = !(e && *e == '0'); }
        if (!mmq_too && bd_mmq_takes(find_ctx(a->device), a, S)) return 0;   /* its rows on the tensor cores, the caller's */
#endif
        P.W[k] = (const bd_u32 *)a->weights; P.y[k] = y_dev[k]; P.O[k] = a->O;
        P.ep[k] = ep ? ep[k] : 0; P.fc[k] = fc ? fc[k] : 1.f; P.xm[k] = xs ? xs[k] : nullptr;
    }
    P.n = n;
    DeviceContext *bc = find_ctx(t[0]->device);
    const bd_u32 *tab = select_ctx(bc) ? bd_table(bc) : nullptr;
    if (!tab || !bd_gemv_multi_launch(P, t[0]->fmt, tab, x_dev, t[0]->I, t[0]->row_words, S, bc->smem_optin, (cudaStream_t)stream))
        return 0;
    return cuda_ok(cudaGetLastError(), "block multi launch");
}
/* y[j] = row ids[j] of a block-format tensor against one row of x, each the bits the whole GEMV
 * gives that row (a draft's vocabulary, cuda_chain.cu's cc_matmul_rows); 0 where not taken (another
 * format, GQ_EXACT's float form) */
extern "C" int coli_cuda_tensor_gemv_rows_async(ColiCudaTensor *t, const int *ids_dev, float *y_dev, const float *x_dev, int n, void *stream) {
    if (fault_injected() || !t || !ids_dev || !y_dev || !x_dev || n < 1 || t->fmt < 100 || ((uintptr_t)x_dev & 15)) return 0;
    static int exact = -1;
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
    }
    if (exact) return 0;
    DeviceContext *ctx = find_ctx(t->device);
    const bd_u32 *tab = select_ctx(ctx) ? bd_table(ctx) : nullptr;
    if (!tab || !bd_gemv_rows_launch(y_dev, x_dev, (const bd_u32 *)t->weights, tab, ids_dev, t->fmt, t->I, t->O, t->row_words, n,
                                     ctx->smem_optin, (cudaStream_t)stream)) return 0;
    return cuda_ok(cudaGetLastError(), "block rows gemv launch");
}
/* f32 rows with few outputs for a prompt chunk's rows (Qwen3.8's gated residuals: inject, 4
 * outputs of 10,240 inputs): quant_matmul's grid read a row once for every output, 105 ms of a
 * 4180-token prompt on an RTX PRO 4000. A block a row reads it once for all of them, each output's
 * per-thread sum and tree quant_matmul's (fmt 0), so the same bits. */
#define F32_FEW_MAX 8
__global__ static void f32_few_k(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w, int I, int O) {
    COLI_PDL_WAIT();
    const int s = blockIdx.x;
    const float *xs = x + (size_t)s * I;
    float sum[F32_FEW_MAX];
    #pragma unroll
    for (int o = 0; o < F32_FEW_MAX; o++) sum[o] = 0.0f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        const float xv = xs[i];
        #pragma unroll
        for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) sum[o] += xv * w[(size_t)o * I + i];
    }
    __shared__ float partial[F32_FEW_MAX][256];
    #pragma unroll
    for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) partial[o][threadIdx.x] = sum[o];
    __syncthreads();
    for (int n = blockDim.x >> 1; n; n >>= 1) {
        if (threadIdx.x < n)
            #pragma unroll
            for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) partial[o][threadIdx.x] += partial[o][threadIdx.x + n];
        __syncthreads();
    }
    if ((int)threadIdx.x < O) y[(size_t)s * O + threadIdx.x] = partial[threadIdx.x][0];
}
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
/* f32_few_k with F32_FEW_ROWS rows a block (the last block's fewer): the weights read once for all of them, each row's
 * sums f32_few_k's (the same thread's inputs in the same order, the same tree), so the same bits. Radeon 8060S, 4 x
 * 10240 at 2048 rows: 1.57-1.67 -> 1.14-1.24 ms (on an RTX PRO 4000 0.24 -> 0.36: CUDA keeps a row a block) */
#define F32_FEW_ROWS 8
__global__ static void f32_few_rows_k(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w, int I, int O, int S) {
    COLI_PDL_WAIT();
    const int s0 = blockIdx.x * F32_FEW_ROWS, nr = min(F32_FEW_ROWS, S - s0);
    float sum[F32_FEW_ROWS][F32_FEW_MAX];
    #pragma unroll
    for (int r = 0; r < F32_FEW_ROWS; r++)
        #pragma unroll
        for (int o = 0; o < F32_FEW_MAX; o++) sum[r][o] = 0.0f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float wv[F32_FEW_MAX];
        #pragma unroll
        for (int o = 0; o < F32_FEW_MAX; o++) wv[o] = o < O ? w[(size_t)o * I + i] : 0.0f;
        #pragma unroll
        for (int r = 0; r < F32_FEW_ROWS; r++) if (r < nr) {
            const float xv = x[(size_t)(s0 + r) * I + i];
            #pragma unroll
            for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) sum[r][o] += xv * wv[o];
        }
    }
    __shared__ float partial[F32_FEW_MAX][256];
    for (int r = 0; r < nr; r++) {
        #pragma unroll
        for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) partial[o][threadIdx.x] = sum[r][o];
        __syncthreads();
        for (int n = blockDim.x >> 1; n; n >>= 1) {
            if (threadIdx.x < n)
                #pragma unroll
                for (int o = 0; o < F32_FEW_MAX; o++) if (o < O) partial[o][threadIdx.x] += partial[o][threadIdx.x + n];
            __syncthreads();
        }
        if ((int)threadIdx.x < O) y[(size_t)(s0 + r) * O + threadIdx.x] = partial[threadIdx.x][0];
        __syncthreads();
    }
}
/* f32_few_rows_k with the rows' trees at once: every (row, output) sum in shared memory, the steps across the waves
 * (128, 64, 32 apart) for all of them between three barriers, then a wave a row the steps within it by shuffles: each
 * sum the same partials added in the same pairs, so the same bits; f32_few_rows_k ran a row's tree after another's,
 * eight barriers each (O * F32_FEW_ROWS * 256 floats of shared memory: O <= 4) */
template<int R>
__global__ static void __launch_bounds__(256) f32_few_rows2_k(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w,
                                                             int I, int O, int S) {
    COLI_PDL_WAIT();
    extern __shared__ float part[];   /* [row * O + o][256] */
    const int s0 = blockIdx.x * R, nr = min(R, S - s0), t = threadIdx.x;
    float sum[R][4];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int o = 0; o < 4; o++) sum[r][o] = 0.0f;
    for (int i = t; i < I; i += 256) {
        float wv[4];
        #pragma unroll
        for (int o = 0; o < 4; o++) wv[o] = o < O ? w[(size_t)o * I + i] : 0.0f;
        #pragma unroll
        for (int r = 0; r < R; r++) if (r < nr) {
            const float xv = x[(size_t)(s0 + r) * I + i];
            #pragma unroll
            for (int o = 0; o < 4; o++) if (o < O) sum[r][o] += xv * wv[o];
        }
    }
    const int np = nr * O;
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int o = 0; o < 4; o++) if (r < nr && o < O) part[(r * O + o) * 256 + t] = sum[r][o];
    __syncthreads();
    for (int n = 128; n >= 32; n >>= 1) {
        if (t < n) for (int q = 0; q < np; q++) part[q * 256 + t] += part[q * 256 + t + n];
        __syncthreads();
    }
    const int lane = t & 31, r = t >> 5;
    if (r >= nr) return;
    for (int o = 0; o < O; o++) {
        float v = part[(r * O + o) * 256 + lane];
        #pragma unroll
        for (int n = 16; n; n >>= 1) v += __shfl_down(v, n, 32);
        if (lane == 0) y[(size_t)(s0 + r) * O + o] = v;
    }
}
#endif

/* gemv_i8_w4's split partials on HIP: a buffer a stream that stays for the process, grown (the stream
 * synchronized first) when a call needs more. The stream-ordered allocator gave each call its own
 * (hipMallocAsync, hipFreeAsync after the sum) and, without CUDA's release threshold, every
 * synchronization handed the memory back; an R9700 reported a memory fault in gemv_i8_w4<4> with
 * the splits on (#2758), which this takes the allocator out of. On a stream past the eight it
 * keeps, the allocator's as before (NULL). */
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
static void *gemv_sk_part(DeviceContext *ctx, cudaStream_t st, size_t bytes) {
    int k = -1;
    for (int i = 0; i < 8 && k < 0; i++) if (ctx->skp[i].p && ctx->skp[i].st == st) k = i;
    for (int i = 0; i < 8 && k < 0; i++) if (!ctx->skp[i].p) k = i;
    if (k < 0) return NULL;
    if (ctx->skp[k].p && ctx->skp[k].cap >= bytes) return ctx->skp[k].p;
    if (ctx->skp[k].p) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return NULL; }
        cudaFree(ctx->skp[k].p); ctx->skp[k].p = NULL; ctx->skp[k].cap = 0;
    }
    size_t cap = bytes < ((size_t)1 << 20) ? ((size_t)1 << 20) : bytes;
    void *p = NULL;
    if (cudaMalloc(&p, cap) != cudaSuccess) { (void)cudaGetLastError(); return NULL; }
    ctx->skp[k].st = st; ctx->skp[k].p = p; ctx->skp[k].cap = cap;
    return p;
}
#else
/* CUDA, COLI_CUDA_SK_PART=1 (default; 0 disables): the same buffer a stream, never regrown, so
 * a captured graph keeps its address; a call that needs more than the first allocation takes the
 * stream-ordered allocator as before (NULL). */
static int gemv_sk_part_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_SK_PART"); on = !(e && *e == '0'); }
    return on;
}
static void *gemv_sk_part(DeviceContext *ctx, cudaStream_t st, size_t bytes) {
    if (!gemv_sk_part_on()) return NULL;
    int k = -1;
    for (int i = 0; i < 8 && k < 0; i++) if (ctx->skp[i].p && ctx->skp[i].st == st) k = i;
    if (k >= 0) return ctx->skp[k].cap >= bytes ? ctx->skp[k].p : NULL;
    for (int i = 0; i < 8 && k < 0; i++) if (!ctx->skp[i].p) k = i;
    if (k < 0) return NULL;
    /* a stream being captured takes the allocator's nodes: a cudaMalloc there would end the capture */
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return NULL; }
    size_t cap = bytes < ((size_t)8 << 20) ? ((size_t)8 << 20) : bytes;   /* 8 MiB: 8 splits x 8 rows x 32768 outputs */
    void *p = NULL;
    if (cudaMalloc(&p, cap) != cudaSuccess) { (void)cudaGetLastError(); return NULL; }
    ctx->skp[k].st = st; ctx->skp[k].p = p; ctx->skp[k].cap = cap;
    return p;
}
#endif

/* bf16 rows (fmt 9) for up to GEMV_I8_MAX_S activation rows: the block's activation rows staged in shared memory
 * (up to GEMV_BF_XS floats; longer rows read through the cache), each warp RPW output rows, a lane 8 weights (16
 * bytes) of each a step, the steps two at a time so four loads are in flight a lane; each row's sum in the lanes'
 * order and then the warp's, so its bits do not depend on S. quant_matmul read bf16 two bytes a thread, a block a
 * row and the matrix once per activation row: 104 GB/s on an RTX PRO 4000 (Hy4-Flash's bf16 trunk). Needs
 * I % 8 == 0 and x 16-byte aligned. */
#define GEMV_BF_RPW 2
#define GEMV_BF_ROWS (8 * GEMV_BF_RPW)
#define GEMV_BF_XS 8192
template <int NR, int XS>
__global__ static void __launch_bounds__(256) gemv_bf16_k(float *__restrict__ y, const float *__restrict__ x,
        const uint16_t *__restrict__ w, int I, int O, int S) {
    COLI_PDL_WAIT();
    extern __shared__ float4 xs4[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, s0 = blockIdx.y * NR;
    const int nr = S - s0 < NR ? S - s0 : NR, I4 = I / 4;
    if (XS) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x + (size_t)s0 * I);
        for (int k = threadIdx.x; k < nr * I4; k += 256) xs4[k] = x4[k];
        __syncthreads();
    }
    const float *xb = XS ? reinterpret_cast<const float *>(xs4) : x + (size_t)s0 * I;
    const int o0 = blockIdx.x * GEMV_BF_ROWS + warp * GEMV_BF_RPW;
    float acc[GEMV_BF_RPW][NR];
    #pragma unroll
    for (int j = 0; j < GEMV_BF_RPW; j++)
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[j][r] = 0.f;
    for (int i0 = lane * 8; i0 < I; i0 += 512) {
        const int i1 = i0 + 256;
        uint4 v[GEMV_BF_RPW][2];
        #pragma unroll
        for (int j = 0; j < GEMV_BF_RPW; j++) {
            const int o = o0 + j < O ? o0 + j : O - 1;
            const uint16_t *row = w + (size_t)o * I;
            v[j][0] = __ldg(reinterpret_cast<const uint4 *>(row + i0));
            v[j][1] = i1 < I ? __ldg(reinterpret_cast<const uint4 *>(row + i1)) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int ii = h ? i1 : i0;
            if (ii >= I) break;
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nr) {
                const float4 *x4 = reinterpret_cast<const float4 *>(xb + (size_t)r * I + ii);
                const float4 a = x4[0], b = x4[1];
                #pragma unroll
                for (int j = 0; j < GEMV_BF_RPW; j++) {
                    const uint4 q = v[j][h];
                    acc[j][r] += a.x * __uint_as_float(q.x << 16) + a.y * __uint_as_float(q.x & 0xffff0000u) +
                                 a.z * __uint_as_float(q.y << 16) + a.w * __uint_as_float(q.y & 0xffff0000u) +
                                 b.x * __uint_as_float(q.z << 16) + b.y * __uint_as_float(q.z & 0xffff0000u) +
                                 b.z * __uint_as_float(q.w << 16) + b.w * __uint_as_float(q.w & 0xffff0000u);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < GEMV_BF_RPW; j++)
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nr) {
            float a = acc[j][r];
            for (int off = 16; off > 0; off >>= 1) a += f8_shfl_down(a, off);
            if (lane == 0 && o0 + j < O) y[(size_t)(s0 + r) * O + o0 + j] = a;
        }
}
/* fmt 9's products: the warp GEMV for a decode step's rows, TF32's tensor cores for a prompt chunk's (sm_80 on),
 * quant_matmul otherwise; 0 when the shapes do not take the first two (the caller's quant_matmul then) */
static int bf16_gemm_launch(DeviceContext *ctx, ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, cudaStream_t st) {
    const char *e = getenv("COLI_CUDA_BF16_GEMV");
    if ((e && *e == '0') || t->I % 8 || ((uintptr_t)x_dev & 15) || ((uintptr_t)t->weights & 15)) return 0;
    if (S <= GEMV_I8_MAX_S) {
        const int nr = S == 1 ? 1 : GEMV_I8_NR;
        const dim3 g((unsigned)((t->O + GEMV_BF_ROWS - 1) / GEMV_BF_ROWS), (unsigned)((S + nr - 1) / nr));
        const size_t xs = (size_t)nr * t->I * sizeof(float);
        const uint16_t *w = (const uint16_t *)t->weights;
        if (xs <= GEMV_BF_XS * sizeof(float)) {
            if (nr == 1) coli_launch(gemv_bf16_k<1, 1>, g, 256, xs, st, y_dev, x_dev, w, t->I, t->O, S);
            else coli_launch(gemv_bf16_k<GEMV_I8_NR, 1>, g, 256, xs, st, y_dev, x_dev, w, t->I, t->O, S);
        } else {
            if (nr == 1) coli_launch(gemv_bf16_k<1, 0>, g, 256, 0, st, y_dev, x_dev, w, t->I, t->O, S);
            else coli_launch(gemv_bf16_k<GEMV_I8_NR, 0>, g, 256, 0, st, y_dev, x_dev, w, t->I, t->O, S);
        }
        return cuda_ok(cudaGetLastError(), "bf16 gemv launch");
    }
    if (t->I % TCG_BK == 0 && tcg_ok(ctx)) {
        const dim3 g((unsigned)((t->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        coli_launch(tcg_dense_k<9>, g, 128, 0, st, y_dev, x_dev, (const uint8_t *)t->weights, (const float *)nullptr, 0, S, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "bf16 tensor-core gemm launch");
    }
    return 0;
}
static int tensor_gemm_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream) {
    if (!t || !y_dev || !x_dev || S < 1) return 0;
    if (t->fmt == 4 && t->gs <= 0) return 0;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (!g_bd_x_same) { bd_xq_forget(st); hcm_xh_forget(st); }   /* x may have changed since the stream's quantization */
    if (t->fmt >= 100) return bd_tensor_gemv(ctx, t, y_dev, x_dev, S, st);   /* a GGUF's blocks: cuda_bd.cuh */
    if (t->fmt == 9 && bf16_gemm_launch(ctx, t, y_dev, x_dev, S, st)) return 1;
    if (t->fmt == 1 && S <= GEMV_I8_MAX_S && t->I % 16 == 0 && t->I <= 12288 && ((uintptr_t)x_dev & 15) == 0) {   /* x in float4 loads */
        unsigned bx = (unsigned)((t->O + GEMV_I8_ROWS - 1) / GEMV_I8_ROWS);
        const int8_t *w = (const int8_t *)t->weights;
        size_t prow = (size_t)(gx4(t->I / 4) + 1) * 16;   /* a padded row's bytes */
        /* a verify's rows share each weight load where the matrix has the blocks to fill the
         * device without its rows and shared memory holds them padded */
        if (gemv_i8_w4_shape(t)) {   /* long rows: four outputs a warp
                                                                              * (gemv_i8_w4), the inputs split where the outputs are
                                                                              * few; a smaller matrix's blocks are too few for it
                                                                              * (512 x 2560: 3.1 -> 4.0 us), and up to 4096 inputs an
                                                                              * output a warp decodes faster (Qwen3.6-35B-A3B int4 on
                                                                              * an RTX PRO 4000, its 2048- and 4096-input matrices:
                                                                              * 107.6-107.9 -> 110.0-110.1 tok/s; Qwen3.8's 10240-input
                                                                              * read keeps it, Qwen3.8 IQ2_XS decodes as before) */
            const unsigned bw = gemv_i8_w4_blocks(t->O);
            const int ks = gemv_i8_sk_splits(ctx, t->I, bw);
            int kc = ks > 1 ? ((t->I + ks - 1) / ks + 511) / 512 * 512 : t->I, kz = (t->I + kc - 1) / kc;
            int sr = S < GEMV_I8_NR ? S : GEMV_I8_NR;
            size_t xrow = (size_t)(gx4(kc / 4) + 1) * 16;
            while (sr > 1 && sr * xrow > 48 * 1024) sr--;
            void *part = NULL; int own = 0;   /* own: the stream's buffer (gemv_sk_part), kept */
            const size_t pb = (size_t)kz * S * t->O * sizeof(float);
            if (sr * xrow <= 48 * 1024 && kz > 1) own = (part = gemv_sk_part(ctx, st, pb)) != NULL;
            if (sr * xrow <= 48 * 1024 && (kz == 1 || own || cudaMallocAsync(&part, pb, st) == cudaSuccess)) {
                dim3 g(bw, (unsigned)kz, (unsigned)((S + sr - 1) / sr));
                if (sr == 1) coli_launch(gemv_i8_w4<1>, g, 256, xrow, st, y_dev, (float *)part, x_dev, w, t->scales, t->I, t->O, S, 1, kc);
                else coli_launch(gemv_i8_w4<GEMV_I8_NR>, g, 256, sr * xrow, st, y_dev, (float *)part, x_dev, w, t->scales, t->I, t->O, S, sr, kc);
                if (part) {
                    coli_launch(gemv_i8_sk_sum, dim3((unsigned)((S * t->O + 255) / 256)), 256, 0, st, y_dev, (const float *)part, t->scales, t->O, S, kz);
                    if (!own) (void)cudaFreeAsync(part, st);
                }
                return cuda_ok(cudaGetLastError(), "chain gemv launch (four outputs a warp)");
            }
            (void)cudaGetLastError();
        }
        int nr = S > 1 && bx >= 64 && gemv_i8_nr_on() ? (S < GEMV_I8_NR ? S : GEMV_I8_NR) : 1;
        while (nr > 1 && nr * prow > 48 * 1024) nr--;
        if (nr > 1)
            coli_launch(gemv_i8_rows<GEMV_I8_NR, 1>, dim3(bx, (unsigned)((S + nr - 1) / nr)), 256, nr * prow, st, 
                y_dev, x_dev, w, t->scales, t->I, t->O, S, nr);
        else if (prow <= 48 * 1024)
            coli_launch(gemv_i8_rows<1, 1>, dim3(bx, (unsigned)S), 256, prow, st, y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
        else
            coli_launch(gemv_i8_rows<1, 0>, dim3(bx, (unsigned)S), 256, (size_t)t->I * sizeof(float), st, 
                y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
        return cuda_ok(cudaGetLastError(), "chain gemv launch");
    }
    /* a prompt chunk's rows: the tensor cores, f16 (sm_70 and later), int8 and int4 rows */
    if (S > GEMV_I8_MAX_S && t->I % HCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && hcg_ok(ctx) &&
        (t->fmt == 1 || t->fmt == 2 || (t->fmt == 4 && t->gs >= 16 && t->gs % 16 == 0))) {
        dim3 g((unsigned)((t->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        const uint8_t *w = (const uint8_t *)t->weights;
        /* split K where its splits keep whole groups: int8 and int4 rows' scale per row, int4's per gs inputs */
        HcgPart h = hcg_part(ctx, y_dev, (long long)g.x * g.y, 2, S, t->I, t->O, t->fmt != 4 || 256 % t->gs == 0, st);
        g.z = (unsigned)h.ns;
        if (t->fmt == 1) coli_launch(hcg_dense_k<1>, g, 256, 0, st, h.yp, x_dev, w, t->scales, 0, S, t->I, t->O, h.kc);
        else if (t->fmt == 2) coli_launch(hcg_dense_k<2>, g, 256, 0, st, h.yp, x_dev, w, t->scales, 0, S, t->I, t->O, h.kc);
        else coli_launch(hcg_dense_k<4>, g, 256, 0, st, h.yp, x_dev, w, t->scales, t->gs, S, t->I, t->O, h.kc);
        hcg_part_sum(h, y_dev, S, t->O, st);
        return cuda_ok(cudaGetLastError(), "chain tensor-core gemm launch");
    }
    /* TF32 (sm_80 and later), int8 and int4 rows */
    if (S > GEMV_I8_MAX_S && t->I % TCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && tcg_ok(ctx) &&
        (t->fmt == 1 ? t->I % 16 == 0 : t->fmt == 2 ? 1 : t->fmt == 4 ? t->gs >= TCG_BK && t->gs % TCG_BK == 0 : 0)) {
        dim3 g((unsigned)((t->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        const uint8_t *w = (const uint8_t *)t->weights;
        if (t->fmt == 1) coli_launch(tcg_dense_k<1>, g, 128, 0, st, y_dev, x_dev, w, t->scales, 0, S, t->I, t->O);
        else if (t->fmt == 2) coli_launch(tcg_dense_k<2>, g, 128, 0, st, y_dev, x_dev, w, t->scales, 0, S, t->I, t->O);
        else coli_launch(tcg_dense_k<4>, g, 128, 0, st, y_dev, x_dev, w, t->scales, t->gs, S, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "chain tensor-core gemm launch");
    }
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if (t->fmt == 0 && pfg_f32w(t, y_dev, x_dev, S, st)) return 1;
#endif
    if (t->fmt == 0 && S > GEMV_I8_MAX_S && t->O >= 16)   /* a decode step's rows keep quant_matmul's bits, as a single gate row does */
        return f32_gemm_launch(ctx, y_dev, x_dev, (const float *)t->weights, S, t->I, t->O, st);
    if (t->fmt == 0 && S <= GEMV_I8_MAX_S && t->O <= 512 && t->I >= 1024) {   /* few outputs, long rows: quant_matmul's bits */
        coli_launch(f32_gemv_k, dim3((unsigned)t->O, (unsigned)S), 256, 0, st, y_dev, x_dev, (const float *)t->weights, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "chain f32 gemv launch");
    }
    if (t->fmt == 0 && S > GEMV_I8_MAX_S && t->O <= F32_FEW_MAX) {   /* few outputs, a chunk's rows: a block a row */
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        static int tw = -1;   /* COLI_CUDA_F32_FEW_TREES=0: a row's tree after another's (f32_few_rows_k) */
        if (tw < 0) { const char *e = getenv("COLI_CUDA_F32_FEW_TREES"); tw = !(e && *e == '0'); }
        /* two rows a block: four times the blocks, each row's sums the same tree (the shared expert's gate, 2048 inputs, a
         * 1686-token prompt's 40 on a Radeon 8060S 14.5 -> 10.1 ms). COLI_CUDA_F32_FEW_R: 4 or 8 rows a block */
        static int fr = -1;
        if (fr < 0) { const char *e = getenv("COLI_CUDA_F32_FEW_R"); fr = e && *e ? atoi(e) : 2; }
        if (tw && t->O <= 4) {
            const size_t sh = (size_t)t->O * 256 * sizeof(float);
            if (fr == 2) coli_launch(f32_few_rows2_k<2>, dim3((unsigned)((S + 1) / 2)), 256, 2 * sh, st, y_dev, x_dev, (const float *)t->weights, t->I, t->O, S);
            else if (fr == 4) coli_launch(f32_few_rows2_k<4>, dim3((unsigned)((S + 3) / 4)), 256, 4 * sh, st, y_dev, x_dev, (const float *)t->weights, t->I, t->O, S);
            else coli_launch(f32_few_rows2_k<8>, dim3((unsigned)((S + 7) / 8)), 256, 8 * sh, st, y_dev, x_dev, (const float *)t->weights, t->I, t->O, S);
        } else
        coli_launch(f32_few_rows_k, dim3((unsigned)((S + F32_FEW_ROWS - 1) / F32_FEW_ROWS)), 256, 0, st, y_dev, x_dev,
                    (const float *)t->weights, t->I, t->O, S);
#else
        coli_launch(f32_few_k, dim3((unsigned)S), 256, 0, st, y_dev, x_dev, (const float *)t->weights, t->I, t->O);
#endif
        return cuda_ok(cudaGetLastError(), "chain f32 few-outputs launch");
    }
    /* COLI_CUDA_F8_TILES=1 (DeepSeek V4's checkpoint on its CUDA chain sets it): a prompt chunk's rows of an fp8 matrix
     * as its weights in f16 rows in a buffer of the stream's, then the f16 tiles a GGUF block matrix takes
     * (bd_tensor_gemm), the f16 rounding a GGUF's prompt has there; the per-(row, output) kernel below reads each weight
     * once per row (DeepSeek V4 Flash REAP on a GB10, a 20-token prompt 7.7 -> 1.7 s). Off by default: the other fp8
     * engines keep that kernel's bits, the CPU reference's order */
    static int f8_tiles = -1;
    if (f8_tiles < 0) { const char *e = std::getenv("COLI_CUDA_F8_TILES"); f8_tiles = e && *e == '1'; }
    if (t->fmt == 8 && f8_tiles && S > BD_GEMV_MAX_S && t->I % 32 == 0 && g_fp8_lut_ready && ((uintptr_t)x_dev & 15) == 0) {
        const size_t n = (size_t)t->I * t->O;
        __half *wh = nullptr;
        if (cudaMallocAsync((void **)&wh, n * sizeof(__half), st) == cudaSuccess) {
            const size_t want = (n / 4 + 255) / 256;
            coli_launch(f8_half_k, dim3((unsigned)(want < 8192 ? want : 8192)), 256, 0, st, wh, (const uint8_t *)t->weights,
                        (const float *)t->scales, t->I, n);
            ColiCudaTensor h;
            std::memset(&h, 0, sizeof h);
            h.weights = wh; h.fmt = 101; h.I = t->I; h.O = t->O; h.device = t->device; h.ng = 1;
            h.row_words = t->I / 2; h.weight_bytes = n * sizeof(__half); h.pfg_w_tried = 1;   /* a product's own rows: none kept */
            const int ok = cuda_ok(cudaGetLastError(), "fp8 rows to f16") && bd_tensor_gemm(ctx, &h, y_dev, x_dev, S, st);
            (void)cudaFreeAsync(wh, st);
            if (ok) return 1;
        }
        (void)cudaGetLastError();
    }
    dim3 grid((unsigned)t->O, (unsigned)S);
    if (t->fmt == 8 && f8_warp_mode())
        coli_launch(quant_matmul_f8w, grid, 256, 0, st, y_dev, x_dev, t->weights, t->scales, S, t->I, t->O);
    else
        coli_launch(quant_matmul, grid, 256, 0, st, y_dev, x_dev, t->weights, t->scales, t->fmt, S, t->I, t->O,
                                            row_bytes(t->fmt, t->I), t->gs, t->ng);
    return cuda_ok(cudaGetLastError(), "chain gemm launch");
}

extern "C" int coli_cuda_tensor_gemm_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream) {
    return !fault_injected() && tensor_gemm_async(t, y_dev, x_dev, S, stream);
}
/* y0 = x W0^T and y1 = x W1^T for a prompt chunk's S rows in one pass of x (hcg2p_k) where tensor_gemm_async would give
 * each hcg2_dense_k (gfx11, a GGUF format, up to 32 outputs, the same width): the same bits. y0 NULL: whether it would
 * take them, nothing launched. 1 done (or would be), 0 not taken, -1 a failure. COLI_CUDA_HCG_PAIR=0: never */
extern "C" int coli_cuda_tensor_pair_async(ColiCudaTensor *t0, ColiCudaTensor *t1, float *y0, float *y1, const float *x, int S, void *stream) {
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    static int on = -1, exact = 0, tiles = 1, big = 1;
    if (on < 0) {
        const char *e = getenv("COLI_CUDA_HCG_PAIR"); on = !(e && *e == '0');
        const char *f = getenv("COLI_CUDA_BD_FLOAT"), *q = getenv("GQ_EXACT"), *tl = getenv("COLI_CUDA_BD_TILES"), *b2 = getenv("COLI_CUDA_BD_TILE2");
        exact = (f && *f == '1') || (q && *q == '1'); tiles = !(tl && *tl == '0'); big = !(b2 && *b2 == '0');
    }
    if (!on || exact || !tiles || !big || fault_injected() || !t0 || !t1 || !x || t0->device != t1->device || t0->fmt < 100 || t1->fmt != t0->fmt ||
        t0->I != t1->I || t0->row_words != t1->row_words || t0->I % HCG_BK || t0->O < 1 || t0->O > 32 || t1->O < 1 || t1->O > 32 ||
        S <= TCG_BM || ((uintptr_t)x & 15) || (t0->fmt == 108 && w8a_on() >= 2)) return 0;   /* w8a_on 2: pfg_gemm's int8 takes them */
    DeviceContext *ctx = find_ctx(t0->device);
    if (!select_ctx(ctx) || !hcg_ok(ctx) || !bd_table(ctx)) return 0;
    if (!y0) return 1;
    if (!y1) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (!g_bd_x_same) { bd_xq_forget(st); hcm_xh_forget(st); }   /* as tensor_gemm_async */
    const float *bt = reinterpret_cast<const float *>(bd_table(ctx));
    HCG_BT_LAUNCH(hcg2p_k, t0->fmt, dim3((unsigned)((S + 63) / 64)), st, y0, y1, x, (const uint8_t *)t0->weights, (const uint8_t *)t1->weights,
                  bt, t0->fmt, S, t0->I, t0->O, t1->O);
    return cuda_ok(cudaGetLastError(), "paired block gemm launch") ? 1 : -1;
#else
    (void)t0; (void)t1; (void)y0; (void)y1; (void)x; (void)S; (void)stream; return 0;
#endif
}
/* y = x W^T for a prompt chunk's rows from x's published f16 copy (coli_cuda_hcm_x_publish; x's floats are not read, a
 * norm that wrote the copy alone: cc_norm_r): where tensor_gemm_async would take these rows to hcm_gemm. 1 done, -1 not
 * taken (nothing launched: the caller's floats then), 0 a failure */
extern "C" int coli_cuda_tensor_gemm_pub_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#if HCG_BODY
    if (fault_injected()) return 0;
    if (!t || !y_dev || !x_dev || S <= BD_GEMV_MAX_S) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return -1;
    BdXqHeld *hh = nullptr;
    void *xs = hcm_xh_scratch((cudaStream_t)stream, (size_t)S * t->I * 2, &hh);
    if (!xs || !hh || hh->x != x_dev || hh->S != S || hh->I != t->I) return -1;
    return pfg_from_h(ctx, t, y_dev, (const _Float16 *)xs, S, (cudaStream_t)stream);
#else
    (void)t; (void)y_dev; (void)x_dev; (void)S; (void)stream; return -1;
#endif
#else
    if (fault_injected()) return 0;
    if (!t || !y_dev || !x_dev || t->fmt < 100 || S <= BD_GEMV_MAX_S || ((uintptr_t)x_dev & 15)) return -1;
    static int exact = -1, tiles = -1;   /* bd_tensor_gemv's and bd_tensor_gemm's own switches */
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
        const char *tl = getenv("COLI_CUDA_BD_TILES"); tiles = !(tl && *tl == '0');
    }
    DeviceContext *ctx = find_ctx(t->device);
    if (exact || !tiles || !select_ctx(ctx) || !bd_table(ctx) || bd_mmq_takes(ctx, t, S)) return -1;
    if (!hcm_gemm(ctx, t, y_dev, x_dev, S, (cudaStream_t)stream, nullptr, true)) { t_hcd_nomem = 0; return -1; }
    return cuda_ok(cudaGetLastError(), "f16 block gemm launch (published rows)") ? 1 : 0;
#endif
}

/* a prompt chunk's S rows from f16 rows the caller made (xh_dev, I halves a row: cuda_chain.cu's matmul_h after
 * apply_norm_r), the f16 tiles of hcm_gemm with no conversion; -1 not taken (nothing launched) */
extern "C" int coli_cuda_tensor_gemm_h_async(ColiCudaTensor *t, float *y_dev, const void *xh_dev, int S, void *stream) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#if HCG_BODY
    if (fault_injected()) return 0;
    if (!t || !y_dev || !xh_dev || S <= BD_GEMV_MAX_S) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return -1;
    return pfg_from_h(ctx, t, y_dev, (const _Float16 *)xh_dev, S, (cudaStream_t)stream);
#else
    (void)t; (void)y_dev; (void)xh_dev; (void)S; (void)stream; return -1;
#endif
#else
    if (fault_injected()) return 0;
    if (!t || !y_dev || !xh_dev || t->fmt < 100 || S <= BD_GEMV_MAX_S || ((uintptr_t)xh_dev & 15)) return -1;
    static int exact = -1, tiles = -1;   /* bd_tensor_gemv's and bd_tensor_gemm's own switches, as the published rows' */
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
        const char *tl = getenv("COLI_CUDA_BD_TILES"); tiles = !(tl && *tl == '0');
    }
    DeviceContext *ctx = find_ctx(t->device);
    if (exact || !tiles || !select_ctx(ctx) || !bd_table(ctx) || bd_mmq_takes(ctx, t, S)) return -1;
    if (!hcm_gemm(ctx, t, y_dev, nullptr, S, (cudaStream_t)stream, nullptr, true, (const __half *)xh_dev)) { t_hcd_nomem = 0; return -1; }
    return cuda_ok(cudaGetLastError(), "f16 block gemm launch (the caller's rows)") ? 1 : 0;
#endif
}
/* y = x W^T for S rows of a Q8_0 matrix from int8 tiles the caller wrote (cuda_chain.cu's apply_norm_rq: the f16 rows
 * coli_cuda_tensor_gemm_h_async would take, quantized as w8a::quant_k does), the same products as that call: 1 done, 0
 * failed, -1 not taken (nothing launched). y NULL: whether it would take S rows (1) or not (-1) */
extern "C" int coli_cuda_tensor_gemm_q8t_async(ColiCudaTensor *t, float *y_dev, const void *xt_dev, int S, void *stream) {
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    static int on = -1, pfg = -1;   /* pfg_from_h's and pfg_gemm's own switches */
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_H"); on = !(e && *e == '0'); const char *f = getenv("COLI_CUDA_PFG"); pfg = !(f && *f == '0'); }
    if (fault_injected()) return 0;
    int dev = -1;
    if (!t || !on || !pfg || S <= BD_GEMV_MAX_S || S < 96 || t->fmt != 108 || t->I % 32 || t->I % 8 || t->O <= 8 || !w8a_on() || t->O < (w8a_on() < 2 ? 64 : 1) ||
        (size_t)t->row_words * 4 != (size_t)(t->I / 32) * 34 || cudaGetDevice(&dev) != cudaSuccess || !pfg_device(dev) || dev >= 64) { (void)cudaGetLastError(); return -1; }
    if (!y_dev) return 1;
    if (!xt_dev || ((uintptr_t)xt_dev & 15)) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!select_ctx(ctx)) return -1;
    const cudaStream_t st = (cudaStream_t)stream;
    const int8_t *xt = reinterpret_cast<const int8_t *>(xt_dev);
    const unsigned tt = (unsigned)((S + 127) / 128);
    if (t->O <= 512) coli_launch((w8a::gemm_k<64, 128, 4, 2, 4>), dim3(tt, (unsigned)((t->O + 63) / 64)), 256, 0, st, (const uint8_t *)t->weights, xt, y_dev,
                                 (long long)S, t->O, t->I);
    else coli_launch((w8a::gemm_k<128, 128, 2, 4, 2>), dim3(tt, (unsigned)((t->O + 127) / 128)), 256, 0, st, (const uint8_t *)t->weights, xt, y_dev,
                     (long long)S, t->O, t->I);
    return cuda_ok(cudaGetLastError(), "int8 matrix-core gemm launch (the caller's tiles)") ? 1 : 0;
#else
    (void)t; (void)y_dev; (void)xt_dev; (void)S; (void)stream; return -1;
#endif
}
/* a Q8_0 matrix of up to 8 outputs whose rows coli_cuda_tensor_gemm_h_async takes from f16 rows in pfg_few_q8_k (a wave
 * a row, a lane eight inputs a step): its weights' device address, or NULL */
extern "C" const void *coli_cuda_tensor_few_q8(ColiCudaTensor *t) {
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PFG_H"); on = !(e && *e == '0'); }
    if (!t || !on || t->fmt != 108 || t->O > 8 || t->O < 1 || t->I % 32 || !pfg_few_q8_on() || !t->weights ||
        (size_t)t->row_words * 4 != (size_t)(t->I / 32) * 34) return nullptr;
    return t->weights;
#else
    (void)t; return nullptr;
#endif
}
/* A resident tensor's device copy for the dense chain's routed experts (cuda_chain.cu's
 * table of CcExpert): its weights, its scales and the scales' group size (fmt 4). */
extern "C" int coli_cuda_tensor_dev(const ColiCudaTensor *t, const void **w, const float **sc, int *gs) {
    if (!t || !t->weights) return 0;
    if (w) *w = t->weights;
    if (sc) *sc = t->scales;
    if (gs) *gs = t->gs;
    return 1;
}

/* This file's kernels are one module, which the runtime loads at the first launch of any of
 * them (lazy loading, CUDA 11.7 on): for the dense chain that is a prompt's first tile, 17 ms
 * inside a server's first long prompt on an RTX PRO 4000. A kernel's attributes asked for on the
 * current device load the module there now (cuda_chain.cu's cc_preload, before the first request). */
extern "C" int coli_cuda_load_module(void) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(COLI_GPU_PORTABLE_ONLY)
    return 1;
#else
    cudaFuncAttributes fa;
    const int ok = cudaFuncGetAttributes(&fa, (const void *)hcm_half_k) == cudaSuccess;
    (void)cudaGetLastError();
    return ok;
#endif
}

/* The dense chain's routed experts (cuda_chain.cu: cc_moe; cuda_chain.h: CcMoe): every
 * (row, slot) pair of a decode step whose expert the table holds, gate and up, then down,
 * each a warp per output row (MOE_RPW rows a warp, eight warps a block, the pair's input
 * row in shared memory, a shuffle reduction), then each row's sum in rank order. The
 * formats are the CUDA tier's: 1 int8 rows and 2 int4 rows (a scale per row), 4 int4
 * with a scale per gs inputs (gs a multiple of 16: a lane's 16 weights sit in one
 * group), 8 fp8-e4m3 with a scale per 128 x 128 block (a warp's 128 weights a step sit
 * in one), its values from a shared copy of c_e4m3. The sums are the CPU's up to the
 * order of the float additions. */
#define MOE_RPW 2
#define MOE_ROWS (8 * MOE_RPW)
#define MOE_DIM_MAX CC_MOE_DIM_MAX
/* row o's dot with xs (n inputs), this lane's share; FMT 2/4 scaled by group here, 1/2/8
 * by row or block where noted */
template<int FMT>
__device__ __forceinline__ float moe_lane_dot(const uint8_t *__restrict__ row, const float *__restrict__ sc, int gs, int ng,
                                              int o, int n, const float *xs, const float *slut, unsigned nx = 0u) {
    int lane = threadIdx.x & 31;
    float acc = 0.f;
    if (FMT == 1) {
        for (int i0 = lane * 16; i0 < n; i0 += 512) {
            int4 v = *reinterpret_cast<const int4 *>(row + i0);
            const int8_t *b = reinterpret_cast<const int8_t *>(&v);
            #pragma unroll
            for (int k = 0; k < 16; k++) acc += xs[i0 + k] * (float)b[k];
        }
    } else if (FMT == 2 || FMT == 4) {
        for (int i0 = lane * 16; i0 < n; i0 += 512) {
            uint2 v = *reinterpret_cast<const uint2 *>(row + i0 / 2);
            v.x ^= nx; v.y ^= nx;   /* a CUDA tier's int4 (moe_nib_xor) */
            float part = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                unsigned bb = ((k < 4 ? v.x : v.y) >> (8 * (k & 3))) & 255u;
                int lo = (int)(bb & 15u), hi = (int)(bb >> 4);
                part += xs[i0 + 2 * k] * (float)(lo & 8 ? lo - 16 : lo) + xs[i0 + 2 * k + 1] * (float)(hi & 8 ? hi - 16 : hi);
            }
            acc += FMT == 4 ? part * sc[(size_t)o * ng + i0 / gs] : part;
        }
    } else if (FMT == 8) {
        int nb = (n + 127) >> 7;
        for (int b0 = 0; b0 < n; b0 += 128) {
            int i0 = b0 + lane * 4;
            float part = 0.f;
            if (i0 < n) {
                uchar4 q = *reinterpret_cast<const uchar4 *>(row + i0);
                part = xs[i0] * slut[q.x] + xs[i0 + 1] * slut[q.y] + xs[i0 + 2] * slut[q.z] + xs[i0 + 3] * slut[q.w];
            }
            acc += part * sc[(size_t)(o >> 7) * nb + (b0 >> 7)];
        }
    }
    return acc;
}
__device__ __forceinline__ float moe_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += f8_shfl_down(v, off);
    return v;
}
template<int FMT>
__device__ __forceinline__ size_t moe_row_bytes(int n) { return FMT == 2 || FMT == 4 ? (size_t)n / 2 : (size_t)n; }

/* the routed experts' activation (CcMoe.act): 0 silu(g) * u; 1 SiTU-GLU with the caps act_a, act_b
 * (Inkling-2's, situ_mul's expression); 2 silu(min(g, act_a)) * clamp(u, -act_a, act_a), the clamped
 * SwiGLU (GLM-5.3's swiglu_limit, glm53.c's swiglu_clamped) */
__device__ __forceinline__ float moe_glu(const CcMoe &p, float g, float u) {
    if (p.act == 1) return p.act_a * tanhf(g / p.act_a) * (1.f / (1.f + expf(-g))) * p.act_b * tanhf(u / p.act_b);
    if (p.act == 2) { g = fminf(g, p.act_a); u = fminf(fmaxf(u, -p.act_a), p.act_a); }
    return (g / (1.f + expf(-g))) * u;
}
/* entry t_off + e's scales outside its matrices (CcMoe.esc_off: gate's and up's, down's), 1 and 1 without */
__device__ __forceinline__ float2 moe_esc(const CcExpert *__restrict__ tab, const CcMoe &p, int e) {
    if (p.esc_off <= 0) return make_float2(1.f, 1.f);
    return reinterpret_cast<const float2 *>(reinterpret_cast<const char *>(tab) + p.esc_off)[p.t_off + e];
}
/* the xor that turns a CUDA tier's int4 word (CcExpert.planar 2: nibbles v + 8) into the signed nibbles the kernels read */
__device__ __forceinline__ unsigned moe_nib_xor(const CcExpert &ex) { return ex.planar == 2 ? 0x88888888u : 0u; }

/* gate and up for pair a = blockIdx.y (row a / K, slot a % K): hid[a][o] = silu(g) * u (moe_glu) */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p) {
    COLI_PDL_WAIT();
    extern __shared__ float sm[];
    int a = blockIdx.y, s = a / p.K, k = a - s * p.K;
    int e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    float *xs = sm, *slut = sm + p.D;
    for (int i = threadIdx.x; i < p.D; i += 256) xs[i] = x[p.x_off + (size_t)s * p.x_row + i];
    if (FMT == 8) slut[threadIdx.x] = c_e4m3[threadIdx.x];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ng = FMT == 4 ? (p.D + p.gs - 1) / p.gs : 1;
    size_t rb = moe_row_bytes<FMT>(p.D);
    for (int r = 0; r < MOE_RPW; r++) {
        int o = blockIdx.x * MOE_ROWS + r * 8 + warp;
        if (o >= p.I) break;
        const unsigned nx = moe_nib_xor(ex);
        float g = moe_warp_sum(moe_lane_dot<FMT>((const uint8_t *)ex.g + o * rb, ex.gs, p.gs, ng, o, p.D, xs, slut, nx));
        float u = moe_warp_sum(moe_lane_dot<FMT>((const uint8_t *)ex.u + o * rb, ex.us, p.gs, ng, o, p.D, xs, slut, nx));
        if (lane == 0) {
            if (FMT == 1 || FMT == 2) { g *= ex.gs[o]; u *= ex.us[o]; }
            const float es = moe_esc(tab, p, e).x;
            hid[(size_t)a * p.I + o] = moe_glu(p, g * es, u * es);
        }
    }
}
/* down for pair a: hid[S*K + a][o] (D outputs) from hid[a] (I inputs) */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p) {
    COLI_PDL_WAIT();
    extern __shared__ float sm[];
    int a = blockIdx.y, s = a / p.K, k = a - s * p.K;
    int e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    float *xs = sm, *slut = sm + p.I;
    for (int i = threadIdx.x; i < p.I; i += 256) xs[i] = hid[(size_t)a * p.I + i];
    if (FMT == 8) slut[threadIdx.x] = c_e4m3[threadIdx.x];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ng = FMT == 4 ? (p.I + p.gs - 1) / p.gs : 1;
    size_t rb = moe_row_bytes<FMT>(p.I), dn = (size_t)p.S * p.K * p.I;
    for (int r = 0; r < MOE_RPW; r++) {
        int o = blockIdx.x * MOE_ROWS + r * 8 + warp;
        if (o >= p.D) break;
        float v = moe_warp_sum(moe_lane_dot<FMT>((const uint8_t *)ex.d + o * rb, ex.ds, p.gs, ng, o, p.I, xs, slut, moe_nib_xor(ex)));
        if (lane == 0) {
            if (FMT == 1 || FMT == 2) v *= ex.ds[o];
            hid[dn + (size_t)a * p.D + o] = v;
        }
    }
}
/* y[s] = the host's row (or 0), then each held slot's w * down, in rank order */
__global__ static void moe_sum_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, const float *__restrict__ w,
        const float *__restrict__ hid, const float *__restrict__ hy, float *__restrict__ y, CcMoe p) {
    COLI_PDL_WAIT();
    int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    size_t dn = (size_t)(p.lay_S > 0 ? p.lay_S : p.S) * p.K * p.I;   /* the layout's: lay_S rows (CcMoe) */
    const int hs = p.lay_s0 + s;
    float v = p.h_off >= 0 ? hy[p.h_off + (size_t)s * p.D + d] : 0.f;
    /* eight slots a pass: their ids, then their table entries, then their rows, each a batch
     * of independent loads (slot by slot they were three dependent loads each); the sum keeps
     * the slots' order */
    for (int k0 = 0; k0 < p.K; k0 += 8) {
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
            if (p.esc_off > 0 && on[j]) wk[j] *= moe_esc(tab, p, e[j]).y;   /* down's scale outside its matrix */
            hk[j] = on[j] ? hid[dn + (size_t)(hs * p.K + k0 + j) * p.D + d] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) if (on[j]) v += wk[j] * hk[j];
    }
    y[p.y_off + (size_t)s * p.y_row + d] = v;
}
/* A prompt chunk's slots by expert (S > CC_MOE_FRAME_ROWS): counts, offsets and the
 * GEMMs' tiles (64 rows of one expert each), each slot's place. The integers sit in hid
 * after the floats: cnt[E] base[E + 1] cur[E] ntile[1] te[T] tr[T] order[A] posof[A]. */
struct MoeSort { int *cnt, *base, *cur, *ntile, *te, *tr, *order, *posof; int T, TR; };
/* the buffers (hid) whose down rows the last first part wrote as f16, for the second part's sum (a call with parts 1, then
 * one with parts 2 on the same hid, as the layer-major prompts' last chunk does) */
static const float *g_moe_h16[16];
static void moe_h16_mark(const float *hid, int on) {
    int i = 0;
    while (i < 16 && g_moe_h16[i] != hid) i++;
    if (on && i == 16) { for (i = 0; i < 16 && g_moe_h16[i]; i++) {} if (i < 16) g_moe_h16[i] = hid; }
    else if (!on && i < 16) g_moe_h16[i] = nullptr;
}
static int moe_h16_is(const float *hid) {
    for (int i = 0; i < 16; i++) if (g_moe_h16[i] == hid) return 1;
    return 0;
}   /* TR: a tile's rows, 64 or 128 (hcm_moe's) */
/* Blackwell's FP4 prompt experts (cuda_fp4.cu, its own translation unit built for sm_120a / sm_121a): its table
 * when it is linked in, else none */
static const ColiCudaFp4 *g_fp4;
extern "C" void coli_cuda_fp4_register(const ColiCudaFp4 *t) { g_fp4 = t && t->size >= (int)sizeof(ColiCudaFp4) ? t : nullptr; }
static MoeSort moe_sort_of(float *hid, const CcMoe *p) {
    size_t A = (size_t)(p->lay_S > 0 ? p->lay_S : p->S) * p->K;
    int *q = reinterpret_cast<int *>(hid + A * (size_t)(p->I + p->D));
    MoeSort m;
    m.T = (int)((A + 63) / 64 + (size_t)(p->E < (int)A ? p->E : (int)A)); m.TR = 64;
    m.cnt = q; m.base = q + p->E; m.cur = m.base + p->E + 1; m.ntile = m.cur + p->E;
    m.te = m.ntile + 1; m.tr = m.te + m.T; m.order = m.tr + m.T; m.posof = m.order + A;
    return m;
}
/* where moe_sort_of puts posof, in ints from hid's start: a prompt chunk's (more than CC_MOE_FRAME_ROWS rows) on every path
 * but the tiled int4 one (CcMoe.fmt 4, gs 64); -1 for a decode step's (each slot's row at its own place). A chain's other
 * card reads it (cuda_chain.cu's moe_rows_out, moe_join_peers) */
extern "C" long long coli_cuda_moe_posof(const CcMoe *p) {
    const int LS = p ? (p->lay_S > 0 ? p->lay_S : p->S) : 0;
    if (!p || LS <= CC_MOE_FRAME_ROWS || p->K < 1 || p->E < 1) return -1;
    const size_t A = (size_t)LS * p->K, T = (A + 63) / 64 + (size_t)(p->E < (int)A ? p->E : (int)A);
    return (long long)(A * (size_t)(p->I + p->D) + 3 * (size_t)p->E + 2 + 2 * T + A);
}
__device__ __forceinline__ int moe_slot_expert(const CcExpert *tab, const int *ids, const CcMoe &p, int a) {
    int s = a / p.K, k = a - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    return e >= 0 && e < p.E && tab[p.t_off + e].g ? e : -1;
}
__global__ static void moe_sort_count_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    int a = blockIdx.x * 256 + threadIdx.x;
    if (a >= p.S * p.K) return;
    int e = moe_slot_expert(tab, ids, p, a);
    if (e >= 0) atomicAdd(&m.cnt[e], 1);
}
__global__ static void moe_sort_scan_k(MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    if (threadIdx.x != 0) return;
    int b = 0, t = 0;
    for (int e = 0; e < p.E; e++) {
        m.base[e] = b; m.cur[e] = 0;
        for (int r = 0; r < m.cnt[e] && t < m.T; r += m.TR) { m.te[t] = e; m.tr[t] = r; t++; }
        b += m.cnt[e];
    }
    m.base[p.E] = b; *m.ntile = t;
}
__global__ static void moe_sort_place_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    int a = blockIdx.x * 256 + threadIdx.x;
    if (a >= p.S * p.K) return;
    int e = moe_slot_expert(tab, ids, p, a);
    if (e < 0) { m.posof[a] = -1; return; }
    int pos = m.base[e] + atomicAdd(&m.cur[e], 1);
    m.order[pos] = a; m.posof[a] = pos;
}
/* a tile's m.TR rows (xr and pr that many): x rows (the slots' tokens) and places, the expert's rows left */
__device__ __forceinline__ int moe_tile_rows(const MoeSort &m, const CcMoe &p, int t, int *xr, int *pr, int *e_out, int down) {
    int e = m.te[t], r0 = m.tr[t], M = m.cnt[e] - r0;
    if (M > m.TR) M = m.TR;
    if ((int)threadIdx.x < m.TR) {
        int pos = m.base[e] + r0 + (threadIdx.x < M ? threadIdx.x : 0);
        pr[threadIdx.x] = pos;
        xr[threadIdx.x] = down ? pos : m.order[pos] / p.K;
    }
    *e_out = e;
    return M;
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    tcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN);
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    tcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.gs, p.D, p.I, blockIdx.x * TCG_BN);
}
/* y[s] = the host's row (or 0), then each held slot's w * down, in rank order (its place) */
__global__ static void moe_rows_sum_k(const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy,
                                      float *__restrict__ y, MoeSort m, CcMoe p, int h16) {
    COLI_PDL_WAIT();
    int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const float *yd = hid + (size_t)(p.lay_S > 0 ? p.lay_S : p.S) * p.K * p.I;   /* the layout's (CcMoe.lay_S) */
    float v = p.h_off >= 0 ? hy[p.h_off + (size_t)s * p.D + d] : 0.f;
    for (int k = 0; k < p.K; k++) {
        int pos = m.posof[(p.lay_s0 + s) * p.K + k];
        if (pos >= 0)   /* h16: the rows as f16 (nhm_moe_k's down) */
            v += w[p.w_off + s * p.w_row + k] * (h16 ? __half2float(reinterpret_cast<const __half *>(yd)[(size_t)pos * p.D + d]) : yd[(size_t)pos * p.D + d]);
    }
    y[p.y_off + (size_t)s * p.y_row + d] = v;
}
/* int8, int4 or int2 experts; int4 planar 1 (expert_ffn.h's blocks) or 2 (a CUDA tier's nibbles v + 8), with
 * Inkling-2's epilogue (CcMoe.act, esc_off) as the GGUF tiles below have it */
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    HcgEpi ep = {p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};
    hcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN, WF == 4 ? ex.planar : 0,
                    0, -1, nullptr, ep);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    HcgEpi ep = {0, 0.f, 0.f, 0.f, p.esc_off > 0 ? moe_esc(tab, p, e).y : 0.f};   /* down's scale outside the matrix */
    hcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.gs, p.D, p.I, blockIdx.x * TCG_BN, WF == 4 ? ex.planar : 0,
                    0, -1, nullptr, ep);
}
/* a GGUF's experts (WF 100, or a type's own, hcg_bt_wf): gate and up of type fmt, down of fmt_d, the
 * decoders' table btab */
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_gu_bd_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid,
                                                              MoeSort m, CcMoe p, const bd_u32 *__restrict__ btab) {
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u};
    const float *Sc[2] = {reinterpret_cast<const float *>(btab), reinterpret_cast<const float *>(btab)};
    HcgEpi ep = {p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};   /* Inkling-2's (CcMoe.act, esc_off) */
    hcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.fmt, p.I, p.D, blockIdx.x * TCG_BN, 0, 0, -1, nullptr, ep);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_dn_bd_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p,
                                                              const bd_u32 *__restrict__ btab) {
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d};
    const float *Sc[1] = {reinterpret_cast<const float *>(btab)};
    size_t A = (size_t)p.S * p.K;
    HcgEpi ep = {0, 0.f, 0.f, 0.f, p.esc_off > 0 ? moe_esc(tab, p, e).y : 0.f};   /* down's scale outside the matrix */
    hcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.fmt_d ? p.fmt_d : p.fmt, p.D, p.I, blockIdx.x * TCG_BN, 0, 0, -1, nullptr, ep);
}
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
/* ---- a prompt chunk's GGUF experts on gfx11's matrix cores, the layout of a native f16 expert kernel: a block of 256
 * threads takes 128 weight rows (gate and up interleaved, row 2 j gate's output j and 2 j + 1 up's; down's 128 outputs) by
 * 128 routed rows of one expert, K 64 a step; the routed rows' inputs f16 rows read as they are (x converted once a
 * call, gate and up's outputs written as f16 for down). Waves 4 x 2: 32 weight rows by 64 routed rows each, 2 x 4
 * products of 16 x 16 a step of 16. Gate's and up's sums of a row meet through permlanex16. */
namespace nhm {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int HLD = 72, NWR = 128, TP = 128;
__device__ __forceinline__ f8 wmma(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ h16 ld(const _Float16 *p) {
    const uint4 *q = reinterpret_cast<const uint4 *>(p);
    struct { uint4 x, y; } t{q[0], q[1]};
    return __builtin_bit_cast(h16, t);
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
    return bd_h2u(__halves2half2(hcg_h(a), hcg_h(b)));
}
/* 16 weights of row n from k, f16 two a word: the decoders hcg_tile's WF picks */
template<int WF>
__device__ __forceinline__ void dec16(const uint8_t *__restrict__ W, const bd_u32 *__restrict__ tab, int fmt, int n, int K, int k, bd_u32 (&h)[8]) {
    const int t = WF == 100 ? fmt - 100 : WF - 200;
    const size_t rw = ((size_t)K / __ldg(tab + BDT_BLK + t) * __ldg(tab + BDT_BYTES + t) + 3) / 4;
    const bd_u32 *Wr = reinterpret_cast<const bd_u32 *>(W) + (size_t)n * rw;
    if (bd_dec16h(t, Wr, (bd_u32)k, h)) return;
    float f[16];
    if (!bd_dec16(t, Wr, (bd_u32)k, tab, f)) {
        int wv[32]; float sA, mA, sB, mB;
        bdf_decode(fmt, Wr, (bd_u32)(k >> 5), tab, wv, sA, mA, sB, mB);
        #pragma unroll
        for (int j = 0; j < 16; j++) f[j] = (k >> 4) & 1 ? sB * (float)wv[16 + j] - mB : sA * (float)wv[j] - mA;
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) h[j] = pack(f[2 * j], f[2 * j + 1]);
}
/* IQ3_XXS's 16 weights at k in f16 from the block's f16 tables (g16: a grid row's four values, s16: a ksigns entry's eight
 * sign bits in f16 places): the grid's values ^ their signs times the sub-block's scale as one f16, two at a time (the
 * float form's d (0.5 + ls) 0.5 v rounded once; here the scale rounded, then each product) */
__device__ __forceinline__ void dec16_iq3xxs(const bd_u32 *__restrict__ Wr, int k, const uint2 *__restrict__ g16,
                                             const uint4 *__restrict__ s16, bd_u32 (&h)[8]) {
    typedef _Float16 h2v __attribute__((ext_vector_type(2)));
    const bd_u32 b = (bd_u32)k >> 8, e = (bd_u32)k & 255u, ib = e >> 5, l0 = (e & 31u) >> 3, base = b * 98u;
    const float d = bd_f16at(Wr, base);
    const bd_u32 a = bd_ldu(Wr, base + 66u + 4u * ib), qw = bd_ldu(Wr, base + 2u + 8u * ib + 2u * l0);
    const _Float16 sc = (_Float16)(d * (0.5f + (float)(a >> 28)) * 0.5f);
    const h2v s2 = {sc, sc};
    #pragma unroll
    for (int ll = 0; ll < 2; ll++) {
        const uint2 g0 = g16[(qw >> (16 * ll)) & 255u], g1 = g16[(qw >> (16 * ll + 8)) & 255u];
        const uint4 sg = s16[(a >> (7u * (l0 + (bd_u32)ll))) & 127u];
        h[4 * ll + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g0.x ^ sg.x) * s2);
        h[4 * ll + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g0.y ^ sg.y) * s2);
        h[4 * ll + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g1.x ^ sg.z) * s2);
        h[4 * ll + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g1.y ^ sg.w) * s2);
    }
}
/* IQ4_NL's 16 weights at k in f16: the 16 values' table in four words (registers), each nibble's value picked by perm
 * (bits 0-2 a byte in a pair of words, bit 3 the pair), then the int8 value with 0x64 above it is 1024 + 128 + v in f16,
 * less 1152, times the block's f16 scale: d v rounded once, as the float decoder's product rounded to f16 */
__device__ __forceinline__ uint32_t t16_one(uint32_t x) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;   /* -127 .. 113 */
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p), b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void dec16_iq4nl(const bd_u32 *__restrict__ Wr, int k, bd_u32 (&h)[8]) {
    typedef _Float16 h2v __attribute__((ext_vector_type(2)));
    const bd_u32 base = ((bd_u32)k >> 5) * 18u, sh = (bd_u32)k & 16u ? 4u : 0u;
    const _Float16 d = (_Float16)bd_f16at(Wr, base);
    const h2v s2 = {d, d}, off = {(_Float16)-1152.0f, (_Float16)-1152.0f};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t u = t16_one((bd_ldu(Wr, base + 2u + 4u * (bd_u32)i) >> sh) & 0x0F0F0F0Fu) ^ 0x80808080u;
        const h2v a0 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off;
        const h2v a1 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off;
        h[2 * i] = __builtin_bit_cast(uint32_t, a0 * s2);
        h[2 * i + 1] = __builtin_bit_cast(uint32_t, a1 * s2);
    }
}
/* IQ2_S's 16 weights at k in f16: the sub-block of 32's two grid rows of 8 (g2: the 1024 rows as f16, 16 bytes each), their
 * sign bytes a nibble at a time (s2: a nibble's four sign bits in f16 places), times the half's 4-bit scale as one f16 */
__device__ __forceinline__ void dec16_iq2s(const bd_u32 *__restrict__ Wr, int k, const uint4 *__restrict__ g2,
                                           const uint2 *__restrict__ s2t, bd_u32 (&h)[8]) {
    typedef _Float16 h2v __attribute__((ext_vector_type(2)));
    const bd_u32 b = (bd_u32)k >> 8, e = (bd_u32)k & 255u, ib = e >> 5, hf = (e >> 4) & 1u, base = b * 82u;
    const float d = bd_f16at(Wr, base);
    const bd_u32 qs = bd_ldu(Wr, base + 2u + 4u * ib), sg = bd_ldu(Wr, base + 34u + 4u * ib);
    const bd_u32 qh = bd_u8at(Wr, base + 66u + ib), sc = bd_u8at(Wr, base + 74u + ib);
    const _Float16 s = (_Float16)(d * (float)(2u * ((sc >> (4u * hf)) & 15u) + 1u) * 0.125f);
    const h2v sv = {s, s};
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        const bd_u32 l = 2u * hf + (bd_u32)m;
        const uint4 g = g2[((qs >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u)];
        const bd_u32 sb = (sg >> (8u * l)) & 255u;
        const uint2 sa = s2t[sb & 15u], sz = s2t[sb >> 4];
        h[4 * m + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g.x ^ sa.x) * sv);
        h[4 * m + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g.y ^ sa.y) * sv);
        h[4 * m + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g.z ^ sz.x) * sv);
        h[4 * m + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, g.w ^ sz.y) * sv);
    }
}
}   /* namespace nhm */
/* COLI_CUDA_NHM_IQ2S=0: IQ2_S's weights through the float decoder (nhm::dec16) */
static int nhm_iq2s_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_NHM_IQ2S"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_NHM_H16=0: IQ3_XXS's weights through the float decoder (nhm::dec16) */
static int nhm_h16_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_NHM_H16"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_NHM_IQ4NL=0: IQ4_NL's weights through the float decoder (nhm::dec16) */
static int nhm_iq4nl_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_NHM_IQ4NL"); on = !(e && *e == '0'); }
    return on;
}
/* The expert tiles' barrier: on gfx11 the wait written out for the shared memory only, with release/acquire fences on it,
 * so the next step's input rows (global loads) stay in flight across it and the vector cache is not invalidated
 * (__syncthreads waits for every load and drops the L0 cache at each step). Radeon 8060S, a 10.7k-token prompt
 * of Qwen3.8 Flash Next UD-IQ3_XXS: the experts 2921/2992/2987 -> 2900/2933/2940 ms. Elsewhere __syncthreads */
__device__ __forceinline__ void nhm_bar() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#if __clang_major__ >= 20   /* the fence's address space argument (older compilers: the two-argument form, every space) */
    __builtin_amdgcn_fence(3 /* release */, "workgroup", "local");
#else
    __builtin_amdgcn_fence(3 /* release */, "workgroup");
#endif
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   /* gfx11 simm16: lgkmcnt(0) only */
    __builtin_amdgcn_s_barrier();
#if __clang_major__ >= 20
    __builtin_amdgcn_fence(2 /* acquire */, "workgroup", "local");
#else
    __builtin_amdgcn_fence(2 /* acquire */, "workgroup");
#endif
#else
    __syncthreads();
#endif
}
/* GU: gate and up (fmt) of x's f16 rows (xh, D a row) into hh's f16 rows (I a row, the routed rows' places); else down
 * (fmt_d) of hh's rows into hid + A I's float rows (D a row) */
template<int WF, bool GU, bool H16 = false>
__global__ static void __launch_bounds__(256) nhm_moe_k(const CcExpert *__restrict__ tab, const _Float16 *__restrict__ act,
                                                        _Float16 *__restrict__ hh, float *__restrict__ hid, MoeSort m, CcMoe p,
                                                        const bd_u32 *__restrict__ btab, int nhm_colskip, int dm16) {
    using namespace nhm;
    __shared__ __align__(32) _Float16 wt[NWR][HLD];
    __shared__ __align__(32) _Float16 bt[TP][HLD];
    __shared__ int srow[TP];
    constexpr bool X3 = H16 && WF == 218;   /* IQ3_XXS's f16 tables */
    __shared__ uint2 g16[X3 ? 256 : 1];
    __shared__ uint4 s16[X3 ? 128 : 1];
    constexpr bool X2 = H16 && WF == 222;   /* IQ2_S's f16 grid and sign nibbles */
    __shared__ uint4 g2s[X2 ? 1024 : 1];
    __shared__ uint2 s2s[X2 ? 16 : 1];
    if ((int)blockIdx.y >= *m.ntile) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (X3) {   /* IQ3_XXS's grid rows as f16 (values 4 .. 62, exact) and ksigns' sign masks */
        const bd_u32 gw = __ldg(btab + BDT_IQ3XXS + tid);
        typedef _Float16 h2v __attribute__((ext_vector_type(2)));
        const h2v lo = {(_Float16)(float)(gw & 255u), (_Float16)(float)((gw >> 8) & 255u)};
        const h2v hv = {(_Float16)(float)((gw >> 16) & 255u), (_Float16)(float)(gw >> 24)};
        g16[tid] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hv));
        if (tid < 128) {
            const bd_u32 sb = __ldg(btab + BDT_KSIGNS + tid);
            bd_u32 w4[4];
            #pragma unroll
            for (int q = 0; q < 4; q++) w4[q] = (((sb >> (2 * q)) & 1u) << 15) | (((sb >> (2 * q + 1)) & 1u) << 31);
            s16[tid] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        }
    }
    if constexpr (X2) {   /* the grid's bytes (8, 25, 43) as f16, exact */
        typedef _Float16 h2v __attribute__((ext_vector_type(2)));
        for (int i = tid; i < 1024; i += 256) {
            const bd_u32 w0 = __ldg(btab + BDT_IQ2S + 2 * i), w1 = __ldg(btab + BDT_IQ2S + 2 * i + 1);
            const h2v a = {(_Float16)(float)(w0 & 255u), (_Float16)(float)((w0 >> 8) & 255u)};
            const h2v c = {(_Float16)(float)((w0 >> 16) & 255u), (_Float16)(float)(w0 >> 24)};
            const h2v x = {(_Float16)(float)(w1 & 255u), (_Float16)(float)((w1 >> 8) & 255u)};
            const h2v y = {(_Float16)(float)((w1 >> 16) & 255u), (_Float16)(float)(w1 >> 24)};
            g2s[i] = make_uint4(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, c),
                                __builtin_bit_cast(uint32_t, x), __builtin_bit_cast(uint32_t, y));
        }
        if (tid < 16)
            s2s[tid] = make_uint2((tid & 1) * 0x8000u | ((tid >> 1) & 1) * 0x80000000u, ((tid >> 2) & 1) * 0x8000u | ((tid >> 3) & 1) * 0x80000000u);
    }
    const int tl = blockIdx.y, fb = blockIdx.x, e = m.te[tl], r0 = m.tr[tl];
    const int nrows = min(TP, m.cnt[e] - r0), pos0 = m.base[e] + r0;
    if (tid < TP) {
        const int pos = pos0 + min(tid, nrows - 1);
        srow[tid] = GU ? m.order[pos] / p.K : pos;
    }
    const CcExpert ex = tab[p.t_off + e];
    const int K = GU ? p.D : p.I, fmt = GU ? p.fmt : (p.fmt_d ? p.fmt_d : p.fmt);
    const int ur = tid >> 1, uj = tid & 1;
    const uint8_t *W = GU ? (const uint8_t *)((ur & 1) ? ex.u : ex.g) : (const uint8_t *)ex.d;
    const int wrow = GU ? fb * (NWR / 2) + (ur >> 1) : fb * NWR + ur;
    const int NS = K / 64;
    __syncthreads();
    const uint4 *bsrc = reinterpret_cast<const uint4 *>(act + (size_t)srow[ur] * K + 32 * uj);
    const bd_u32 *Wr16 = nullptr;
    if constexpr (H16) Wr16 = reinterpret_cast<const bd_u32 *>(W) + (size_t)wrow * (X3 ? ((size_t)K / 256 * 98 + 3) / 4 : X2 ? ((size_t)K / 256 * 82 + 3) / 4 : ((size_t)K / 32 * 18 + 3) / 4);
    auto dec = [&](int k, bd_u32 (&h)[8]) {
        if constexpr (X3) dec16_iq3xxs(Wr16, k, g16, s16, h);
        else if constexpr (H16 && WF == 220) dec16_iq4nl(Wr16, k, h);
        else if constexpr (X2) dec16_iq2s(Wr16, k, g2s, s2s, h);
        else dec16<WF>(W, btab, fmt, wrow, K, k, h);
    };
    bd_u32 wa[8], wb[8];
    dec(32 * uj, wa);
    dec(32 * uj + 16, wb);
    uint4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
    uint4 *wdst = reinterpret_cast<uint4 *>(&wt[ur][32 * uj]);
    uint4 *bdst = reinterpret_cast<uint4 *>(&bt[ur][32 * uj]);
    wdst[0] = make_uint4(wa[0], wa[1], wa[2], wa[3]); wdst[1] = make_uint4(wa[4], wa[5], wa[6], wa[7]);
    wdst[2] = make_uint4(wb[0], wb[1], wb[2], wb[3]); wdst[3] = make_uint4(wb[4], wb[5], wb[6], wb[7]);
    bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
    const bool on = 64 * wn < nrows;
    /* the wave's 16-row columns with rows in them (COLI_CUDA_NHM_COLSKIP=0: all four) */
    const int ncol = nhm_colskip ? min(4, (nrows - 64 * wn + 15) >> 4) : 4;
    f8 acc[2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const bool next = s + 1 < NS;
        if (next) {   /* the next step's weights and inputs in flight while this one's products run */
            dec(64 * (s + 1) + 32 * uj, wa);
            dec(64 * (s + 1) + 32 * uj + 16, wb);
            b0 = bsrc[8 * (s + 1)]; b1 = bsrc[8 * (s + 1) + 1]; b2 = bsrc[8 * (s + 1) + 2]; b3 = bsrc[8 * (s + 1) + 3];
        }
        nhm_bar();
        if (on && ncol == 4) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const h16 B0 = ld(&bt[64 * wn + l16][16 * q]), B1 = ld(&bt[64 * wn + 16 + l16][16 * q]);
                const h16 B2 = ld(&bt[64 * wn + 32 + l16][16 * q]), B3 = ld(&bt[64 * wn + 48 + l16][16 * q]);
                const h16 A0 = ld(&wt[32 * wm + l16][16 * q]), A1 = ld(&wt[32 * wm + 16 + l16][16 * q]);
                acc[0][0] = wmma(A0, B0, acc[0][0]); acc[0][1] = wmma(A0, B1, acc[0][1]);
                acc[0][2] = wmma(A0, B2, acc[0][2]); acc[0][3] = wmma(A0, B3, acc[0][3]);
                acc[1][0] = wmma(A1, B0, acc[1][0]); acc[1][1] = wmma(A1, B1, acc[1][1]);
                acc[1][2] = wmma(A1, B2, acc[1][2]); acc[1][3] = wmma(A1, B3, acc[1][3]);
            }
        } else if (on) {   /* a tile's last rows: only the 16-row columns that hold some */
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const h16 A0 = ld(&wt[32 * wm + l16][16 * q]), A1 = ld(&wt[32 * wm + 16 + l16][16 * q]);
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt)
                    if (nt < ncol) {
                        const h16 Bn = ld(&bt[64 * wn + 16 * nt + l16][16 * q]);
                        acc[0][nt] = wmma(A0, Bn, acc[0][nt]);
                        acc[1][nt] = wmma(A1, Bn, acc[1][nt]);
                    }
            }
        }
        if (next) {
            nhm_bar();
            wdst[0] = make_uint4(wa[0], wa[1], wa[2], wa[3]); wdst[1] = make_uint4(wa[4], wa[5], wa[6], wa[7]);
            wdst[2] = make_uint4(wb[0], wb[1], wb[2], wb[3]); wdst[3] = make_uint4(wb[4], wb[5], wb[6], wb[7]);
            bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        }
    }
    if (!on) return;
    if constexpr (GU) {
        const HcgEpi ep = {p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float hv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float up = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(acc[mt][nt][i]), __float_as_int(acc[mt][nt][i]),
                                                                                 0x76543210u, 0xfedcba98u, false, false));
                    hv[i] = hcg_epi_glu(ep, acc[mt][nt][i], up);
                }
                const int r = 64 * wn + 16 * nt + l16;
                if (hi == 0 && r < nrows)
                    *reinterpret_cast<uint4 *>(hh + (size_t)(pos0 + r) * p.I + fb * 64 + 16 * wm + 8 * mt) =
                        make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
            }
    } else {
        const float osc = p.esc_off > 0 ? moe_esc(tab, p, e).y : 0.f;
        float *Y = hid + (size_t)p.S * p.K * p.I;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = 64 * wn + 16 * nt + l16;
                if (r < nrows && dm16) {   /* the rows as f16 (moe_rows_sum_k reads them so), held to +-65504 */
                    _Float16 *d = reinterpret_cast<_Float16 *>(Y) + (size_t)(pos0 + r) * p.D + fb * NWR + 32 * wm + 16 * mt + hi;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float v = osc != 0.f ? acc[mt][nt][i] * osc : acc[mt][nt][i];
                        d[2 * i] = (_Float16)fminf(fmaxf(v, -65504.f), 65504.f);
                    }
                } else if (r < nrows) {
                    float *d = Y + (size_t)(pos0 + r) * p.D + fb * NWR + 32 * wm + 16 * mt + hi;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d[2 * i] = osc != 0.f ? acc[mt][nt][i] * osc : acc[mt][nt][i];
                }
            }
    }
}
/* x's S rows (x_row floats apart) as f16 rows of D */
__global__ static void __launch_bounds__(256) nhm_xh_k(const float *__restrict__ x, int x_row, int S, int D, uint2 *__restrict__ xh) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x, per = D / 4;
    if (i >= (long long)S * per) return;
    const int s = (int)(i / per), k = (int)(i - (long long)s * per) * 4;
    const float4 v = *reinterpret_cast<const float4 *>(x + (size_t)s * x_row + k);
    xh[((size_t)s * D + k) / 4] = make_uint2(nhm::pack(v.x, v.y), nhm::pack(v.z, v.w));
}
/* the experts through nhm_moe_k where the device has gfx11's matrix cores and the shapes fit (COLI_CUDA_NHMOE=0: never) */
static int nhm_moe_able(const CcMoe *p, const float *x) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_NHMOE"); on = !(e && *e == '0'); }
    int dev = -1;
    if (!on || p->fmt < 100 || p->planar || p->D % 128 || p->I % 64 || p->x_row % 4 || ((uintptr_t)(x + p->x_off) & 15)) return 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return pfg_device(dev);
}
/* COLI_CUDA_NHM_DM16=0: down's rows as floats (else f16, half the bytes written and summed) */
static int nhm_dm16_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_NHM_DM16"); on = !(e && *e == '0'); }
    return on;
}
/* ---- a prompt chunk's K-quant experts with the weights' codes in registers: Q4_K or Q5_K gate and up as one 16-row
 * matrix tile a wave (8 gate rows, their 8 up rows), Q8_0, Q5_K or Q6_K down 16 rows a wave, 128 routed rows a block; the
 * activations are the only shared-memory stage. A gfx11 WMMA reads row r's A operand from one lane only (r for even
 * rows, r + 16 for odd), so each lane decodes one K16 half of its row's K32 block and one permlanex16 a dword hands the
 * reading lane the other: every weight decoded once a wave. A weight is code * (d sc) - dmin mn rounded once to an f16
 * pair (a code's half from 1024 + q less 1024), two K16 WMMAs a K32 block in K order. Radeon 8060S, Qwen4-35B-A3B
 * UD-Q4_K_XL (Q4_K gate/up, Q5_K/Q6_K down) */
namespace gfm {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int Q4K_BYTES = 144, Q5K_BYTES = 176, Q6K_BYTES = 210;
__device__ __forceinline__ f8 wmma(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
/* bit s of each of w's four bytes, packed into bits 0-3 */
__device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) { return (((w >> s) & 0x01010101u) * 0x01020408u) >> 24u; }
/* bits 0-3 of `bits` to bit 4 of bytes 0-3 */
__device__ __forceinline__ uint32_t spread_high(uint32_t bits) { return (__umul24(bits, 0x00204081u) & 0x01010101u) << 4u; }
/* lane i gets lane i ^ 16's v */
__device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
    uint32_t old;
    asm("" : "=v"(old));
    return (uint32_t)__builtin_amdgcn_permlanex16((int)old, (int)v, 0x76543210, 0xfedcba98, false, false);
}
/* four code bytes as halves: 1024 + q, plus magic (-1024, or -1152 for a signed byte carried as q + 128), then the affine */
__device__ __forceinline__ void codes_h(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2, __half2 &lo, __half2 &hi) {
    const uint32_t p0 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}
/* the 16 codes (0-63, a byte each) of elements 16 part + 0..15 of K32 block b of a Q6_K superblock */
__device__ __forceinline__ void q6k_codes(const uint8_t *sb, int b, int part, uint32_t (&codes)[4]) {
    const int n = b / 4, q = b % 4;
    uint32_t ql[4], qh[4];
    memcpy(ql, sb + 64 * n + 32 * (q % 2) + 16 * part, 16);
    memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
    const unsigned lo = 4u * (unsigned)(q / 2), hs = 2u * (unsigned)q;
    #pragma unroll
    for (int i = 0; i < 4; ++i) codes[i] = ((ql[i] >> lo) & 0x0F0F0F0Fu) | (((qh[i] >> hs) & 0x03030303u) << 4u);
}
/* d * scale of 16-element group g of a Q6_K superblock */
__device__ __forceinline__ float q6k_scale(const uint8_t *sb, int g) {
    const int8_t sc = (int8_t)sb[192 + g];
    uint16_t d;
    memcpy(&d, sb + 208, 2);
    return __half2float(__ushort_as_half(d)) * (float)sc;
}
}   /* namespace gfm */
/* Q4_K (Q5K false) or Q5_K gate and up of x's f16 rows (act, D a row) into hh's f16 rows (I a row): grid (I / 64, tiles) */
template<bool Q5K>
__global__ static void __launch_bounds__(256) gfm_pair_k(const CcExpert *__restrict__ tab, const _Float16 *__restrict__ act,
                                                         _Float16 *__restrict__ hh, MoeSort ms, CcMoe p) {
    using namespace gfm;
    constexpr int BN = 128, BK = 2, TT = BN / 16, ROWS = 64;
    constexpr size_t BB = Q5K ? Q5K_BYTES : Q4K_BYTES;
    constexpr int AST = BN + 1, ACT_B = BK * 4 * AST * 16, PST = ROWS + 2, EPI_B = BN * PST * 2;
    constexpr int LDS_B = ACT_B > EPI_B ? ACT_B : EPI_B;
    __shared__ __attribute__((aligned(16))) uint8_t lds[LDS_B];
    uint4 *s_act = reinterpret_cast<uint4 *>(lds);
    if ((int)blockIdx.y >= *ms.ntile) return;
    const int tl = blockIdx.y, e = ms.te[tl], r0 = ms.tr[tl];
    const int nrows = min(BN, ms.cnt[e] - r0), pos0 = ms.base[e] + r0;
    const int live = min(TT, (nrows + 15) / 16);
    const int k = p.D, m_i = p.I, num_sb = k / 256;
    const size_t row_bytes = (size_t)(k / 256) * BB;
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31, sub_lane = lane_id & 15, half_id = lane_id >> 4;
    const int r_block = (int)blockIdx.x * ROWS;
    const int row = r_block + wave_id * 8 + (sub_lane % 8);
    const bool row_live = row < m_i;
    const int f_c = half_id ^ (sub_lane & 1);
    const CcExpert ex = tab[p.t_off + e];
    const uint8_t *w_row = (const uint8_t *)(sub_lane < 8 ? ex.g : ex.u) + (size_t)(row_live ? row : m_i - 1) * row_bytes;
    constexpr int AF = BN * BK * 4 / 256;
    const _Float16 *a_src[AF];
    int a_slot[AF];
    #pragma unroll
    for (int i = 0; i < AF; ++i) {
        const int chunk = tid + i * 256, t = chunk / (BK * 4), sub = chunk % (BK * 4);
        a_src[i] = t < nrows ? act + (size_t)(ms.order[pos0 + t] / p.K) * k + sub * 8 : nullptr;
        a_slot[i] = sub * AST + t;
    }
    uint4 raw_header, raw_codes[4], raw_qh[2];
    uint4 header = make_uint4(0u, 0u, 0u, 0u), codes[4], qh[2];
    uint4 a_data[AF];
    #pragma unroll
    for (int i = 0; i < AF; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    const auto fetch_stage = [&]<int G>(int sb) {
        if constexpr (G == 0) {
            const uint4 *chunks = reinterpret_cast<const uint4 *>(w_row + (size_t)sb * BB);
            constexpr int CC = Q5K ? 3 : 1;
            raw_header = chunks[0];
            if constexpr (Q5K) { raw_qh[0] = chunks[1]; raw_qh[1] = chunks[2]; }
            #pragma unroll
            for (int g = 0; g < 4; ++g) raw_codes[g] = chunks[CC + g * 2 + f_c];
        }
        const int kb0 = sb * 8 + G * 2;
        #pragma unroll
        for (int i = 0; i < AF; ++i)
            if (a_src[i] != nullptr) a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + kb0 * 32);
    };
    uint32_t own_scale = 0, own_high = 0;
    const auto commit_stage = [&]<int G>() {
        if constexpr (G == 0) {
            header = raw_header;
            #pragma unroll
            for (int g = 0; g < 4; ++g) codes[g] = raw_codes[g];
            if constexpr (Q5K) { qh[0] = raw_qh[0]; qh[1] = raw_qh[1]; }
        }
        const int sb32 = 2 * G + f_c;
        const unsigned shift = 8u * ((unsigned)sb32 & 3u);
        const uint32_t scale_byte = header.y >> shift, min_byte = header.z >> shift;
        uint32_t sc, mn;
        if (sb32 < 4) { sc = scale_byte & 0x3Fu; mn = min_byte & 0x3Fu; }
        else {
            const uint32_t packed = header.w >> shift;
            sc = (packed & 0x0Fu) | ((scale_byte & 0xC0u) >> 2u);
            mn = ((packed >> 4u) & 0x0Fu) | ((min_byte & 0xC0u) >> 2u);
        }
        const __half2 dm = __builtin_bit_cast(__half2, header.x);
        const float scale = row_live ? __low2float(dm) * (float)sc : 0.f, offset = row_live ? __high2float(dm) * (float)mn : 0.f;
        own_scale = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
        if constexpr (Q5K) {
            const uint32_t q[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w, qh[1].x, qh[1].y, qh[1].z, qh[1].w};
            uint32_t high = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) high |= gather_bit(q[i], sb32) << (4 * i);
            own_high = high;
        }
        #pragma unroll
        for (int i = 0; i < AF; ++i) s_act[a_slot[i]] = a_data[i];
    };
    f8 acc[TT];
    #pragma unroll
    for (int j = 0; j < TT; ++j) acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    const __half2 magic = __floats2half2_rn(-1024.f, -1024.f);
    const auto compute_stage = [&]<int G>() {
        const uint4 c = codes[G];
        const uint32_t words[4] = {c.x, c.y, c.z, c.w};
        const uint32_t peer_scale = swap_halves(own_scale), peer_high = Q5K ? swap_halves(own_high) : 0u;
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const __half2 sb = __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
            const __half2 scale2 = __low2half2(sb), bias2 = __high2half2(sb);
            const uint32_t high = Q5K ? ((f_c == kb ? own_high : peer_high) >> (16u * f_c)) : 0u;
            __half2 h[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib = (words[i] >> (4u * kb)) & 0x0F0F0F0Fu;
                if constexpr (Q5K) nib |= spread_high((high >> (4 * i)) & 0xFu);
                codes_h(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            typedef uint32_t v8u __attribute__((ext_vector_type(8)));
            v8u own, peer;
            memcpy(&own, &h[0], 32);
            #pragma unroll
            for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
            const h16 a_lo = __builtin_bit_cast(h16, own), a_hi = __builtin_bit_cast(h16, peer);
            #pragma unroll
            for (int j = 0; j < TT; ++j) {
                asm volatile("" ::: "memory");   /* one token tile's fragments live at a time */
                if (j >= live) continue;
                const uint4 *frag = s_act + (kb * 4) * AST + j * 16 + sub_lane;
                uint4 b[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * AST];
                h16 b_lo, b_hi;
                memcpy(&b_lo, &b[0], 32);
                memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma(a_lo, b_lo, acc[j]);
                acc[j] = wmma(a_hi, b_hi, acc[j]);
            }
        }
    };
    const auto run_stage = [&]<int G>(int sb) {
        commit_stage.template operator()<G>();
        __syncthreads();
        if constexpr (G < 3) fetch_stage.template operator()<G + 1>(sb);
        else if (sb + 1 < num_sb) fetch_stage.template operator()<0>(sb + 1);
        compute_stage.template operator()<G>();
        __syncthreads();
    };
    fetch_stage.template operator()<0>(0);
    for (int sb = 0; sb < num_sb; ++sb) {
        run_stage.template operator()<0>(sb);
        run_stage.template operator()<1>(sb);
        run_stage.template operator()<2>(sb);
        run_stage.template operator()<3>(sb);
    }
    /* lane (token n, rows 2 l + half) holds gate rows in acc[j][l], up rows in acc[j][l + 4]: the activation, then the
     * f16 results staged once so the stores cover the 64 outputs of a row */
    const HcgEpi ep = {p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};
    __half *scratch = reinterpret_cast<__half *>(lds);
    #pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= live) continue;
        #pragma unroll
        for (int l = 0; l < 4; ++l)
            scratch[(j * 16 + sub_lane) * PST + wave_id * 8 + 2 * l + half_id] = __float2half(hcg_epi_glu(ep, acc[j][l], acc[j][l + 4]));
    }
    __syncthreads();
    #pragma unroll
    for (int unit = 0; unit < BN * ROWS / (2 * 256); ++unit) {
        const int flat = (unit * 256 + tid) * 2, t = flat / ROWS, r = r_block + flat % ROWS;
        if (t < nrows && r < m_i)
            *reinterpret_cast<__half2 *>(hh + (size_t)(pos0 + t) * p.I + r) = *reinterpret_cast<const __half2 *>(scratch + t * PST + flat % ROWS);
    }
}
/* down of hh's f16 rows (I a row) into hid's second part (D a row; f16 when dm16): T 0 Q8_0, 2 Q5_K, 3 Q6_K; grid (D / 128, tiles) */
template<int T>
__global__ static void __launch_bounds__(256) gfm_down_k(const CcExpert *__restrict__ tab, const _Float16 *__restrict__ hh,
                                                         float *__restrict__ hid, MoeSort ms, CcMoe p, int dm16) {
    using namespace gfm;
    constexpr int BN = 128, BK = 2, TT = BN / 16;
    constexpr bool K5 = T == 2, K6 = T == 3;
    constexpr int BLK = 34;   /* Q8_0 */
    constexpr int AST = BN + 1, ACT_B = BK * 4 * AST * 16;
    constexpr int OST = 128 + 8, ET = 64, EPI_B = ET * OST * 2;   /* the f16 epilogue's half tile, rows padded */
    __shared__ __attribute__((aligned(16))) uint8_t lds[ACT_B > EPI_B ? ACT_B : EPI_B];
    uint4 *s_act = reinterpret_cast<uint4 *>(lds);
    if ((int)blockIdx.y >= *ms.ntile) return;
    const int tl = blockIdx.y, e = ms.te[tl], r0 = ms.tr[tl];
    const int nrows = min(BN, ms.cnt[e] - r0), pos0 = ms.base[e] + r0;
    const int live = min(TT, (nrows + 15) / 16);
    const int k = p.I, m_i = p.D, num_kb = k / 32;
    const size_t row_bytes = K5 ? (size_t)(k / 256) * Q5K_BYTES : K6 ? (size_t)(k / 256) * Q6K_BYTES : (size_t)(k / 32) * BLK;
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31, sub_lane = lane_id & 15, half_id = lane_id >> 4;
    const int r_block = (int)blockIdx.x * 128;
    const int f_c = half_id ^ (sub_lane & 1);
    const int row = r_block + wave_id * 16 + sub_lane;
    const bool row_live = row < m_i;
    const CcExpert ex = tab[p.t_off + e];
    const uint8_t *w_row = (const uint8_t *)ex.d + (size_t)(row_live ? row : m_i - 1) * row_bytes;
    constexpr int AF = BN * BK * 4 / 256;
    const _Float16 *a_src[AF];
    int a_slot[AF];
    #pragma unroll
    for (int i = 0; i < AF; ++i) {
        const int chunk = tid + i * 256, t = chunk / (BK * 4), sub = chunk % (BK * 4);
        a_src[i] = t < nrows ? hh + (size_t)(pos0 + t) * k + sub * 8 : nullptr;
        a_slot[i] = sub * AST + t;
    }
    uint4 w_codes[2][BK];
    uint32_t w_head[2][BK];
    uint4 q5k_h[K5 ? 2 : 1], q5k_qh[K5 ? 2 : 1], q5k_c[K5 ? 2 : 1];
    uint4 a_data[AF];
    #pragma unroll
    for (int i = 0; i < AF; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    const auto fetch_stage = [&]<int S>(int kb0) {
        if constexpr (K5) {
            const int sb32 = kb0 % 8;
            const uint4 *sb = reinterpret_cast<const uint4 *>(w_row + (size_t)(kb0 / 8) * Q5K_BYTES);
            q5k_h[S] = sb[0];
            q5k_qh[S] = sb[1 + f_c];
            q5k_c[S] = sb[3 + (sb32 / 2) * 2 + f_c];
        } else if constexpr (K6) {
            #pragma unroll
            for (int b = 0; b < BK; ++b) {
                const int blk = kb0 + b;
                const uint8_t *sb = w_row + (size_t)(blk / 8) * Q6K_BYTES;
                uint32_t cd[4];
                q6k_codes(sb, blk % 8, f_c, cd);
                w_codes[S][b] = make_uint4(cd[0], cd[1], cd[2], cd[3]);
                const float scale = q6k_scale(sb, 8 * ((blk % 8) / 4) + 2 * (blk % 4) + f_c);
                w_head[S][b] = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, 0.f));
            }
        } else {
            #pragma unroll
            for (int b = 0; b < BK; ++b) {
                const uint8_t *blk = w_row + (size_t)(kb0 + b) * BLK;
                w_head[S][b] = *reinterpret_cast<const uint16_t *>(blk);
                memcpy(&w_codes[S][b], blk + 2 + 16 * f_c, 16);
            }
        }
        #pragma unroll
        for (int i = 0; i < AF; ++i)
            if (a_src[i] != nullptr) a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + kb0 * 32);
    };
    f8 acc[TT];
    #pragma unroll
    for (int j = 0; j < TT; ++j) acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    constexpr float MAGIC = K5 ? -1024.f : K6 ? -1056.f : -1152.f;
    const __half2 magic = __floats2half2_rn(MAGIC, MAGIC);
    const auto compute_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            uint32_t scale_bias, q5k_high = 0;
            uint4 c;
            if constexpr (K5) {
                const int sb32 = (kb0 % 8) + kb;
                const uint4 h = q5k_h[S], qh = q5k_qh[S];
                const unsigned shift = 8u * ((unsigned)sb32 & 3u);
                const uint32_t scale_byte = h.y >> shift, min_byte = h.z >> shift;
                uint32_t sc, mn;
                if (sb32 < 4) { sc = scale_byte & 0x3Fu; mn = min_byte & 0x3Fu; }
                else {
                    const uint32_t packed = h.w >> shift;
                    sc = (packed & 0x0Fu) | ((scale_byte & 0xC0u) >> 2u);
                    mn = ((packed >> 4u) & 0x0Fu) | ((min_byte & 0xC0u) >> 2u);
                }
                const __half2 dm = __builtin_bit_cast(__half2, h.x);
                const float scale = row_live ? __low2float(dm) * (float)sc : 0.f, offset = row_live ? __high2float(dm) * (float)mn : 0.f;
                scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
                const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) q5k_high |= gather_bit(qhw[i], sb32) << (4 * i);
                const unsigned nib_shift = 4u * (unsigned)kb;
                const uint4 cd = q5k_c[S];
                c = make_uint4((cd.x >> nib_shift) & 0x0F0F0F0Fu, (cd.y >> nib_shift) & 0x0F0F0F0Fu, (cd.z >> nib_shift) & 0x0F0F0F0Fu,
                               (cd.w >> nib_shift) & 0x0F0F0F0Fu);
            } else {
                scale_bias = row_live ? w_head[S][kb] : 0u;
                c = w_codes[S][kb];
            }
            const __half2 sbh = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sbh), bias2 = __high2half2(sbh);
            const uint32_t words[4] = {c.x, c.y, c.z, c.w};
            __half2 h[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib;
                if constexpr (K5) nib = words[i] | spread_high((q5k_high >> (4 * i)) & 0xFu);
                else if constexpr (K6) nib = words[i];
                else nib = words[i] ^ 0x80808080u;
                codes_h(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            typedef uint32_t v8u __attribute__((ext_vector_type(8)));
            v8u own, peer;
            memcpy(&own, &h[0], 32);
            #pragma unroll
            for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
            const h16 a_lo = __builtin_bit_cast(h16, own), a_hi = __builtin_bit_cast(h16, peer);
            #pragma unroll
            for (int j = 0; j < TT; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live) continue;
                const uint4 *frag = s_act + (kb * 4) * AST + j * 16 + sub_lane;
                uint4 b[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * AST];
                h16 b_lo, b_hi;
                memcpy(&b_lo, &b[0], 32);
                memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma(a_lo, b_lo, acc[j]);
                acc[j] = wmma(a_hi, b_hi, acc[j]);
            }
        }
    };
    const auto run_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int i = 0; i < AF; ++i) s_act[a_slot[i]] = a_data[i];
        __syncthreads();
        if (kb0 + BK < num_kb) fetch_stage.template operator()<1 - S>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<S>(kb0);
        __syncthreads();
    };
    fetch_stage.template operator()<0>(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        run_stage.template operator()<0>(kb0);
        if (kb0 + BK < num_kb) run_stage.template operator()<1>(kb0 + BK);
    }
    /* lane (token j 16 + sub_lane, rows 2 i + half) holds acc[j][i] */
    const float osc = p.esc_off > 0 ? moe_esc(tab, p, e).y : 0.f;
    float *Y = hid + (size_t)p.S * p.K * p.I;
    /* f16 rows: half the tile's values staged in shared memory, then each token's 128 rows stored 16 bytes a lane (the
     * WMMA layout wrote 2 bytes a lane across 16 tokens' rows); the same values (on a Radeon 8060S 1686 tokens 0.814 -> 0.798 s,
     * 8190 3.12 -> 2.99 s). COLI_CUDA_GFM_EPI=0: those stores */
    if (dm16 == 2 && p.D % 8 == 0) {
        _Float16 *scratch = reinterpret_cast<_Float16 *>(lds), *Yh = reinterpret_cast<_Float16 *>(Y);
        #pragma unroll
        for (int part = 0; part < BN / ET; ++part) {
            if (part * (ET / 16) >= live) break;
            if (part > 0) __syncthreads();
            #pragma unroll
            for (int jj = 0; jj < ET / 16; ++jj) {
                const int j = part * (ET / 16) + jj;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float v = osc != 0.f ? acc[j][i] * osc : acc[j][i];
                    scratch[(jj * 16 + sub_lane) * OST + wave_id * 16 + 2 * i + half_id] = (_Float16)fminf(fmaxf(v, -65504.f), 65504.f);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int unit = 0; unit < ET * 16 / 256; ++unit) {
                const int flat = unit * 256 + tid, tr = flat / 16, chunk = flat % 16;
                const int t = part * ET + tr, r = r_block + chunk * 8;
                if (t >= nrows || r >= m_i) continue;
                const _Float16 *src = scratch + tr * OST + chunk * 8;
                _Float16 *o = Yh + (size_t)(pos0 + t) * p.D + r;
                if (r + 8 <= m_i) *reinterpret_cast<uint4 *>(o) = *reinterpret_cast<const uint4 *>(src);
                else for (int q = 0; q < 8 && r + q < m_i; ++q) o[q] = src[q];
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < TT; ++j) {
        const int t = j * 16 + sub_lane;
        if (j >= live || t >= nrows) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = r_block + wave_id * 16 + 2 * i + half_id;
            if (r >= m_i) continue;
            const float v = osc != 0.f ? acc[j][i] * osc : acc[j][i];
            if (dm16) reinterpret_cast<_Float16 *>(Y)[(size_t)(pos0 + t) * p.D + r] = (_Float16)fminf(fmaxf(v, -65504.f), 65504.f);
            else Y[(size_t)(pos0 + t) * p.D + r] = v;
        }
    }
}
/* COLI_CUDA_GFM=0: the K-quant experts through nhm_moe_k (the float decoder) */
static int gfm_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_GFM"); on = !(e && *e == '0'); }
    return on;
}
template<int WF, bool GU, bool H16 = false>
static void nhm_go(dim3 grid, cudaStream_t st, const CcExpert *tab, const _Float16 *act, _Float16 *hh, float *hid, MoeSort m, CcMoe p,
                   const bd_u32 *btab, int cs) {
    const int dm16 = !GU && nhm_dm16_on();
    nhm_moe_k<WF, GU, H16><<<grid, 256, 0, st>>>(tab, act, hh, hid, m, p, btab, cs, dm16);
}
#define NHM_LAUNCH(GU, fmt, grid, st, ...) do { \
    switch (hcg_bt_wf(fmt)) { \
    case 208: nhm_go<208, GU>(grid, st, __VA_ARGS__); break; case 210: nhm_go<210, GU>(grid, st, __VA_ARGS__); break; \
    case 211: nhm_go<211, GU>(grid, st, __VA_ARGS__); break; case 212: nhm_go<212, GU>(grid, st, __VA_ARGS__); break; \
    case 213: nhm_go<213, GU>(grid, st, __VA_ARGS__); break; case 214: nhm_go<214, GU>(grid, st, __VA_ARGS__); break; \
    case 216: nhm_go<216, GU>(grid, st, __VA_ARGS__); break; case 217: nhm_go<217, GU>(grid, st, __VA_ARGS__); break; \
    case 218: if (nhm_h16_on()) nhm_go<218, GU, true>(grid, st, __VA_ARGS__); \
              else nhm_go<218, GU>(grid, st, __VA_ARGS__); break; case 220: if (nhm_iq4nl_on()) nhm_go<220, GU, true>(grid, st, __VA_ARGS__); \
              else nhm_go<220, GU>(grid, st, __VA_ARGS__); break; \
    case 221: nhm_go<221, GU>(grid, st, __VA_ARGS__); break; case 222: if (nhm_iq2s_on()) nhm_go<222, GU, true>(grid, st, __VA_ARGS__); \
              else nhm_go<222, GU>(grid, st, __VA_ARGS__); break; \
    case 223: nhm_go<223, GU>(grid, st, __VA_ARGS__); break; default: nhm_go<100, GU>(grid, st, __VA_ARGS__); break; \
    } } while (0)
static int nhm_moe(const CcExpert *tab, const float *x, float *hid, MoeSort m, const CcMoe *p, const bd_u32 *btab, cudaStream_t st) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
    static void *buf[64]; static size_t cap[64];
    const size_t A = (size_t)p->S * p->K, xb = ((size_t)p->S * p->D * 2 + 255) / 256 * 256, need = xb + A * p->I * 2;
    if (cap[dev] < need) {
        if (buf[dev] && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(buf[dev]);
        buf[dev] = nullptr; cap[dev] = 0;
        if (cudaMalloc(&buf[dev], need) != cudaSuccess) { (void)cudaGetLastError(); buf[dev] = nullptr; return 0; }
        cap[dev] = need;
    }
    _Float16 *xh = reinterpret_cast<_Float16 *>(buf[dev]), *hh = reinterpret_cast<_Float16 *>(reinterpret_cast<char *>(buf[dev]) + xb);
    const long long nx = (long long)p->S * (p->D / 4);
    coli_launch(nhm_xh_k, dim3((unsigned)((nx + 255) / 256)), 256, 0, st, x + p->x_off, p->x_row, p->S, p->D, reinterpret_cast<uint2 *>(xh));
    dim3 gg((unsigned)(p->I / 64), (unsigned)m.T), gd((unsigned)(p->D / 128), (unsigned)m.T);
    static int cs = -1;
    if (cs < 0) { const char *e = getenv("COLI_CUDA_NHM_COLSKIP"); cs = !(e && *e == '0'); }
    const int fd = p->fmt_d ? p->fmt_d : p->fmt, gk = gfm_on() && p->D % 256 == 0 && p->I % 64 == 0;
    if (gk && (p->fmt == 112 || p->fmt == 113)) {   /* Q4_K / Q5_K gate and up with their codes in registers */
        if (p->fmt == 112) gfm_pair_k<false><<<gg, 256, 0, st>>>(tab, xh, hh, m, *p);
        else gfm_pair_k<true><<<gg, 256, 0, st>>>(tab, xh, hh, m, *p);
    } else NHM_LAUNCH(true, p->fmt, gg, st, tab, xh, hh, hid, m, *p, btab, cs);
    if (gk && p->I % 256 == 0 && (fd == 108 || fd == 113 || fd == 114)) {   /* Q8_0 / Q5_K / Q6_K down, the same */
        static int epi = -1;
        if (epi < 0) { const char *e = getenv("COLI_CUDA_GFM_EPI"); epi = !(e && *e == '0'); }
        const int dm16 = nhm_dm16_on() ? (epi ? 2 : 1) : 0;   /* 2: gfm_down_k's staged f16 stores */
        if (fd == 108) gfm_down_k<0><<<gd, 256, 0, st>>>(tab, hh, hid, m, *p, dm16);
        else if (fd == 113) gfm_down_k<2><<<gd, 256, 0, st>>>(tab, hh, hid, m, *p, dm16);
        else gfm_down_k<3><<<gd, 256, 0, st>>>(tab, hh, hid, m, *p, dm16);
    } else NHM_LAUNCH(false, fd, gd, st, tab, hh, hh, hid, m, *p, btab, cs);
    moe_h16_mark(hid, nhm_dm16_on());
    return cuda_ok(cudaGetLastError(), "f16 matrix-core experts launch");
}
#undef NHM_LAUNCH
#endif
/* A prompt chunk's GGUF experts of Q8_0, Q4_K, Q5_K or Q6_K through hcm_body (hcm_dense_k's
 * products: the weights' loads apart from their decoding) instead of hcg_tile's: a tile's up to 64
 * rows of one expert (moe_tile_rows), the gate and up in one pass (GLU) into hid's places, then the
 * down of the places' rows into hid's second part. The inputs in f16 (hcg_h's rounding): xh the
 * tokens' rows, hh hid's. */
template<int T, int BM = 64>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB)) hcm_moe_gu_k(const CcExpert *__restrict__ tab,
        const __half *__restrict__ xh, float *__restrict__ hid, MoeSort m, CcMoe p, int rw, const bd_u32 *__restrict__ btab) {
    COLI_PDL_WAIT();
    __shared__ int xr[BM], pr[BM];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    const CcExpert ex = tab[p.t_off + e];
    HcmArgs A = {hid, p.I, pr, xh, p.D, xr, 0, M, (int)blockIdx.x * 128, 0, p.D / HCM_BK,
                 (const bd_u32 *)ex.g, (const bd_u32 *)ex.u, rw, p.I, btab};
    if (p.act || p.esc_off > 0)   /* Inkling-2's SiTU-GLU and its NVFP4 layers' scales (CcMoe.act, esc_off) */
        A.ep = HcgEpi{p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};
    hcm_body<T, BM, 128, true>(A);
}
template<int T, int BM = 64>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB)) hcm_moe_dn_k(const CcExpert *__restrict__ tab,
        const __half *__restrict__ hh, float *__restrict__ hid, MoeSort m, CcMoe p, int rw, const bd_u32 *__restrict__ btab, int wrow0) {
    COLI_PDL_WAIT();
    __shared__ int xr[BM], pr[BM];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    const CcExpert ex = tab[p.t_off + e];
    /* p.D outputs a slot, down's rows from wrow0 (a slice of columns, hcm_moe's cols) */
    HcmArgs A = {hid + (size_t)p.S * p.K * p.I, p.D, pr, hh, p.I, xr, 0, M, (int)blockIdx.x * 128, 0, p.I / HCM_BK,
                 (const bd_u32 *)ex.d + (size_t)wrow0 * rw, nullptr, rw, p.D, btab};
    if (p.esc_off > 0) A.ep.osc = moe_esc(tab, p, e).y;   /* down's scale outside the matrix */
    hcm_body<T, BM, 128, false>(A);
}
/* rows of x (x_row floats apart) into f16, hcm_half_k's rounding */
__global__ static void hcm_half_rows_k(const float *__restrict__ x, int x_row, uint2 *__restrict__ xh, int S, int D) {
    COLI_PDL_WAIT();
#if HCM_BODY
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, n4 = (long long)S * (D / 4);
    if (i >= n4) return;
    const int s = (int)(i / (D / 4)), d4 = (int)(i % (D / 4));
    float4 v = reinterpret_cast<const float4 *>(x + (size_t)s * x_row)[d4];
    xh[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
#else
    (void)x; (void)x_row; (void)xh; (void)S; (void)D;
#endif
}
/* ---- A prompt chunk's i-quant experts on the int8 tensor cores (hcm_moe's i8 path). An activation block of 32 values is
 * x = d_x a, a = round(x / d_x) in -127..127, stored in natural order (per 64 values: 64 codes, then {d_0, d_1} and
 * {d_0 sum a, d_1 sum a} for a minimum's term (Q4_K's), NAT_AB = 80); a weight sub-block of 32 values is w = d_w q, q the codebook's int8 entry with its signs
 * (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S, ggml's grids). sum w x = d_w d_x sum q a, |sum q a| < 2^22: the mma
 * starts from C = the bits of 1.5 * 2^23, so as_float(D) - 1.5 * 2^23 is the int32 dot as a float. A block of 512
 * threads: 16 warps of 64 weight rows x 16 routed rows, WW of them along the weight rows; a tile is TR = 256 / WW rows
 * of one expert (hcm_moe's m.TR: 64 or 128) against WR = 64 WW weight rows. A stage is 64 values of K: each weight row
 * decoded by two threads (a 32-value sub-block each) into int8 and its scales in shared memory, double-buffered, the
 * activations by cp.async four stages deep, the fragments by ldmatrix, mma m16n8k32 (m16n8k16 for the formats with a
 * scale per 16 values). Gate/up: a tile row's gate and up rows of 8 features as an m16 tile, SwiGLU in the epilogue and
 * H to int8 per 32 features (the down product's activations); down: f32 into the places' rows. The int8 activations
 * round x and H as llama.cpp's MMQ does (q8_1 blocks of 32). COLI_CUDA_MOE_IQ8=0: the f16 tiles. */
#define NAT_AB 80
#define NAT_WLD 80
#define NAT_NT 512
#define NAT_AST 4
#define NAT_MAGIC 0x4B400000
#define NAT_MAGICF 12582912.0f
__host__ __device__ constexpr int nat_bs(int t) { return t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : t == 18 ? 98 : t == 12 ? 144 : t == 29 ? 56 : 110; }
__host__ __device__ constexpr bool nat_per16(int t) { return t == 17 || t == 22 || t == 29; }
__host__ __device__ constexpr bool nat_min(int t) { return t == 12; }   /* a minimum per sub-block: the activations' sums */
__host__ __device__ constexpr int nat_rw(int t) { return t == 12 ? 10 : 5; }   /* raw words a sub-block */
__host__ __device__ constexpr int nat_grid_bytes(int t) {
    return t == 16 ? 2048 : t == 17 ? 4096 : t == 22 ? 8192 : t == 18 ? 1024 : t == 29 ? 16384 : t == 12 ? 0 : 2048;
}
__host__ __device__ constexpr int nat_grid_off(int t) {
    return t == 16 ? BDT_IQ2XXS : t == 17 ? BDT_IQ2XS : t == 22 ? BDT_IQ2S : t == 18 ? BDT_IQ3XXS : t == 29 ? BDT_IQ1S : BDT_IQ3S;
}
static inline bool nat_type(int t) { return t == 16 || t == 17 || t == 22 || t == 18 || t == 21 || t == 12 || t == 29; }
static inline bool nat_on(void) {   /* COLI_CUDA_MOE_IQ8=0: the f16 tiles */
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_IQ8"); on = !(e && *e == '0'); }
    return on != 0;
}
/* types only the int8 tiles take (IQ1_M): hcm_moe takes the call for them, and gives it back where nat_moe does not */
static inline bool nat_only(const CcMoe *p, const bd_u32 *btab) {
    const int fd = p->fmt_d ? p->fmt_d : p->fmt;
    return nat_on() && btab && nat_type(p->fmt - 100) && nat_type(fd - 100) && p->D % 256 == 0 && p->I % 256 == 0 && !p->act && p->esc_off <= 0;
}
static constexpr size_t nat_smem(int t, int ww) {
    return (size_t)2 * (64 * ww) * NAT_WLD + (size_t)2 * (64 * ww) * 16 + (size_t)NAT_AST * (256 / ww) * NAT_AB + (size_t)2 * (256 / ww) * 4 +
           (size_t)nat_grid_bytes(t);
}
/* rows of x (x_row floats apart, from x_off) into the blocks above, a warp per 64 values */
__global__ static void nat_quant_k(const float *__restrict__ x, int x_off, int x_row, int S, int D, uint8_t *__restrict__ xa) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, nb = D / 64;
    const long long w = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (w >= (long long)S * nb) return;
    const int r = (int)(w / nb), b = (int)(w - (long long)r * nb);
    const float *xr = x + x_off + (size_t)r * x_row + 64 * b;
    const float r0 = xr[lane], r1 = xr[32 + lane];
    const float v0 = isfinite(r0) ? r0 : 0.0f, v1 = isfinite(r1) ? r1 : 0.0f;
    float a0 = fabsf(v0), a1 = fabsf(v1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o)); a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o)); }
    uint8_t *out = xa + (size_t)w * NAT_AB;
    const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
    const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
    out[lane] = (uint8_t)(int8_t)c0;
    out[32 + lane] = (uint8_t)(int8_t)c1;
    int s0 = c0, s1 = c1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { s0 += __shfl_xor_sync(0xffffffffu, s0, o); s1 += __shfl_xor_sync(0xffffffffu, s1, o); }
    const float d0 = isfinite(a0) ? a0 / 127.0f : 0.0f, d1 = isfinite(a1) ? a1 / 127.0f : 0.0f;
    if (lane == 0) *(float4 *)(out + 64) = make_float4(d0, d1, d0 * (float)s0, d1 * (float)s1);
}
#if HCM_BODY
__device__ __forceinline__ void nat_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void nat_pf_l2(const void *p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void nat_mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(NAT_MAGIC));
}
__device__ __forceinline__ void nat_mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(NAT_MAGIC));
}
__device__ __forceinline__ float nat_dotf(int d) { return __int_as_float(d) - NAT_MAGICF; }
__device__ __forceinline__ void nat_ldsm4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)) : "memory");
}
__device__ __forceinline__ uint32_t nat_ld16(const uint8_t *p) { return *(const uint16_t *)p; }
__device__ __forceinline__ uint32_t nat_ld32(const uint8_t *p) { return nat_ld16(p) | (nat_ld16(p + 2) << 16); }
__device__ __forceinline__ float nat_half(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)w)); }
/* ggml's sign unpacking: 7 bits of signs, the 8th their parity */
__device__ __forceinline__ uint32_t nat_ksigns(uint32_t v) {
    v &= 127;
    return (v | (__popc(v) & 1) << 7) * 0x01010101u;
}
/* 8 bytes of a codebook entry with the sign byte s (broadcast) applied: bits 0-3 to qx, 4-7 to qy */
__device__ __forceinline__ void nat_signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t &qx, uint32_t &qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
/* the raw words of sub-block ib (0..7) of the 256-value block at bp */
template <int T, int N> __device__ __forceinline__ void nat_load(const uint8_t *bp, int ib, uint32_t (&w)[N]) {
    static_assert(N >= nat_rw(T), "raw words");
    if constexpr (T == 12) {   /* Q4_K: the sub-block pair's 32 qs bytes (the nibble chosen in convert), d | dmin, the scale bytes, ib */
        const uint8_t *q = bp + 16 + 32 * (ib >> 1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = nat_ld32(q + 4 * k);
        w[8] = nat_ld32(bp);
        const uint8_t *sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t)sc[ib] | ((uint32_t)sc[ib + 4] << 8) : (uint32_t)sc[ib + 4] | ((uint32_t)sc[ib - 4] << 8) | ((uint32_t)sc[ib] << 16);
        w[9] |= (uint32_t)ib << 24;
    } else if constexpr (T == 29) {   /* IQ1_M: 4 qs bytes, 2 qh bytes, d (the scales' high nibbles) | the sub-block's 6 scale bits */
        w[0] = nat_ld32(bp + 4 * ib);
        w[1] = nat_ld16(bp + 32 + 2 * ib);
        const uint32_t sc0 = nat_ld16(bp + 48), sc1 = nat_ld16(bp + 50), sc2 = nat_ld16(bp + 52), sc3 = nat_ld16(bp + 54);
        const uint32_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const uint32_t tmp6 = (nat_ld16(bp + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1))) & 0x3Fu;
        w[2] = d16 | (tmp6 << 16);
    } else if constexpr (T == 16) {
        w[0] = nat_ld32(bp + 2 + 8 * ib); w[1] = nat_ld32(bp + 6 + 8 * ib); w[2] = nat_ld16(bp);
    } else if constexpr (T == 17) {
        w[0] = nat_ld32(bp + 2 + 8 * ib); w[1] = nat_ld32(bp + 6 + 8 * ib); w[2] = nat_ld16(bp) | ((uint32_t)bp[66 + ib] << 16);
    } else if constexpr (T == 22) {
        w[0] = nat_ld32(bp + 2 + 4 * ib); w[1] = nat_ld32(bp + 34 + 4 * ib);
        w[2] = nat_ld16(bp) | ((uint32_t)bp[66 + ib] << 16) | ((uint32_t)bp[74 + ib] << 24);
    } else if constexpr (T == 18) {
        w[0] = nat_ld32(bp + 2 + 8 * ib); w[1] = nat_ld32(bp + 6 + 8 * ib); w[2] = nat_ld32(bp + 66 + 4 * ib); w[3] = nat_ld16(bp);
    } else {   /* 21 IQ3_S */
        w[0] = nat_ld32(bp + 2 + 8 * ib); w[1] = nat_ld32(bp + 6 + 8 * ib); w[2] = nat_ld32(bp + 74 + 4 * ib);
        w[3] = nat_ld16(bp) | ((uint32_t)bp[66 + ib] << 16) | ((uint32_t)((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    }
}
/* the sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31) */
/* Q4_K: s0 = d sc, s1 = -dmin m (the minimum's factor, times the activations' sums); IQ1_M: q = 8 (grid +- 1/8), s = d / 8 (2 sc + 1) */
template <int T, int N> __device__ __forceinline__ void nat_convert(const uint32_t (&w)[N], const uint8_t *grid, uint32_t (&q)[8], float &s0, float &s1) {
    if constexpr (T == 12) {
        const int ib = (int)(w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else { sc = (w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2); mn = ((w[9] >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2); }
        #pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
        s0 = nat_half(w[8]) * (float)sc;
        s1 = -(nat_half(w[8] >> 16) * (float)mn);
    } else if constexpr (T == 29) {
        const uint2 *g = (const uint2 *)grid;   /* 2048 rows of 8 signed bytes (-1, 0, 1) */
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qh = (w[1] >> (4 * l)) & 0xFu;
            const uint2 e = g[((w[0] >> (8 * l)) & 0xFFu) | ((qh & 7u) << 8)];
            const uint32_t x8 = (e.x << 3) & 0xF8F8F8F8u, y8 = (e.y << 3) & 0xF8F8F8F8u;
            q[2 * l] = (qh & 8u) ? __vsub4(x8, 0x01010101u) : __vadd4(x8, 0x01010101u);
            q[2 * l + 1] = (qh & 8u) ? __vsub4(y8, 0x01010101u) : __vadd4(y8, 0x01010101u);
        }
        const float d = nat_half(w[2] & 0xFFFFu) * 0.125f;
        const uint32_t t6 = (w[2] >> 16) & 0x3Fu;
        s0 = d * (float)(2 * (t6 & 7u) + 1);
        s1 = d * (float)(2 * ((t6 >> 3) & 7u) + 1);
    } else if constexpr (T == 16) {
        const uint2 *g = (const uint2 *)grid;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            nat_signed8(e.x, e.y, nat_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = nat_half(w[2]) * (float)((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == 17) {
        const uint2 *g = (const uint2 *)grid;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            nat_signed8(e.x, e.y, nat_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
        }
        const float d = nat_half(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float)(2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float)(2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == 22) {
        const uint2 *g = (const uint2 *)grid;
        const uint32_t qh = (w[2] >> 16) & 255;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            nat_signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        const float d = nat_half(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float)(2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float)(2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == 18) {
        const uint32_t *g = (const uint32_t *)grid;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            nat_signed8(g[i0], g[i1], nat_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = nat_half(w[3]) * (float)(2 * (w[2] >> 28) + 1) * 0.25f;
    } else {
        const uint32_t *g = (const uint32_t *)grid;
        const uint32_t qh = (w[3] >> 16) & 255;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            nat_signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)], ((w[2] >> (8 * l)) & 255) * 0x01010101u,
                        q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = nat_half(w[3]) * (float)(1 + 2 * (w[3] >> 24));
    }
}
#endif
/* GU: a tile's rows of x (act: S rows of D / 64 blocks) against WR rows of gate and up (WR / 2 features from fb WR / 2),
 * SwiGLU, H to int8 into hq (a place's I / 64 blocks). !GU: the places' H rows (act = hq) against WR rows of down from
 * wrow0 + fb WR, f32 into yd (a place's ldy floats). blockIdx.x = fb, blockIdx.y = the sort's tile */
template <int WT, bool GU, int WW>
__global__ static void __launch_bounds__(NAT_NT, 1) nat_moe_k(const CcExpert *__restrict__ tab, const uint8_t *__restrict__ act,
        uint8_t *__restrict__ hq, float *__restrict__ yd, int ldy, int wrow0, MoeSort m, CcMoe p, const bd_u32 *__restrict__ btab) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int TR = 256 / WW, WR = 64 * WW, NT = NAT_NT, AB = NAT_AB, WLD = NAT_WLD, AST = NAT_AST;
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB, BS = nat_bs(WT);
    constexpr bool K16 = nat_per16(WT);
    extern __shared__ __align__(16) uint8_t nat_sm[];
    uint8_t *wt = nat_sm;                                          /* [2][WR][WLD] decoded int8 weights */
    float *ws = (float *)(nat_sm + 2 * WT_BYTES);                  /* [2][WR][4] their scales per 16 values */
    uint8_t *stages = (uint8_t *)(ws + 2 * WS_FLOATS);             /* [AST][TR][AB] activations */
    int *srow = (int *)(stages + AST * ACT_STAGE);                 /* [TR] the activation row of each tile row */
    int *prow = srow + TR;                                         /* [TR] its place */
    uint8_t *sgrid = (uint8_t *)(prow + TR);                       /* the codebook */
    if ((int)blockIdx.y >= *m.ntile) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    {
        const uint32_t *gs = btab + nat_grid_off(WT);
        for (int i = tid; i < nat_grid_bytes(WT) / 4; i += NT) ((uint32_t *)sgrid)[i] = __ldg(gs + i);
    }
    int e;
    const int nrows = moe_tile_rows(m, p, blockIdx.y, srow, prow, &e, GU ? 0 : 1);
    const CcExpert ex = tab[p.t_off + e];
    const int fb = blockIdx.x, rbase = fb * WR;
    const int K = GU ? p.D : p.I, NS = K / 64, ACT_LD = NS * AB, rb = (int)(K / 256) * BS;   /* a weight row's bytes */
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    const uint8_t *wrow = GU ? (const uint8_t *)((ur & 8) ? ex.u : ex.g) + (size_t)(fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * rb
                             : (const uint8_t *)ex.d + (size_t)(wrow0 + rbase + ur) * rb;
    auto unit = [&](int s) -> const uint8_t * { return wrow + (s >> 2) * BS; };
    auto sub = [&](int s) { return 2 * (s & 3) + uj; };
    if (GU) {
        if (dec) { nat_pf_l2(wrow + (uj ? BS - 1 : 0)); if (NS > 4) nat_pf_l2(wrow + BS + (uj ? BS - 1 : 0)); }
    } else if (dec) {
        for (int o = 128 * uj; o < rb + 127; o += 256) nat_pf_l2(wrow + min(o, rb - 1));
    }
    __syncthreads();   /* srow, prow, the grid */
    if (tid < TR && tid >= nrows) srow[tid] = -1;
    __syncthreads();
    auto load_act = [&](int s) {
        uint8_t *st = stages + (s % AST) * ACT_STAGE;
        for (int c = tid; c < TR * 5; c += NT) {
            const int r = c / 5, q = c % 5;
            if (r < nrows) nat_cp16(st + r * AB + q * 16, act + (size_t)srow[r] * ACT_LD + s * AB + q * 16);
        }
    };
    constexpr int RW = nat_rw(WT);
    auto put = [&](const uint32_t (&raw)[RW], int buf) {
        if (!dec) return;
        uint32_t q[8];
        float s0, s1;
        nat_convert<WT>(raw, sgrid, q, s0, s1);
        uint4 *d = (uint4 *)(wt + buf * WT_BYTES + ur * WLD + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        *(float2 *)(ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
    };
    #pragma unroll
    for (int s = 0; s < AST - 1; ++s) {
        if (s < NS) load_act(s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    uint32_t raw[RW] = {};
    if (dec) nat_load<WT>(unit(0), sub(0), raw);
    put(raw, 0);
    if (dec && NS > 1) nat_load<WT>(unit(1), sub(1), raw);
    const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
    float acc[4][2][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
    for (int s = 0; s < NS; ++s) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(AST - 2));
        __syncthreads();
        if (s + AST - 1 < NS) load_act(s + AST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        if (GU && (s & 3) == 0 && dec && (s >> 2) + 2 < NS / 4) nat_pf_l2(unit(s + 8) + (uj ? BS - 1 : 0));
        if (on0) {
            const uint8_t *W = wt + (s & 1) * WT_BYTES;
            const float *S = ws + (s & 1) * WS_FLOATS;
            const uint8_t *sa = stages + (s % AST) * ACT_STAGE;
            float2 dx[2][2], sx[2][2];   /* [n8 tile][column 2 tig + cc]: the scales, and (a minimum's) the scaled sums */
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    if constexpr (nat_min(WT)) {
                        const float4 v = *(const float4 *)(sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                        dx[n][cc] = make_float2(v.x, v.y); sx[n][cc] = make_float2(v.z, v.w);
                    } else dx[n][cc] = *(const float2 *)(sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {   /* the stage's two 32-value halves */
                uint32_t bq[4];
                nat_ldsm4(bq, sa + b_off + 32 * h);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    nat_ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                    const float2 swa = *(const float2 *)(S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                    const float2 swb = *(const float2 *)(S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !on1) break;
                        if constexpr (K16) {
                            int d0[4], d1[4];
                            nat_mma16(d0, a[0], a[1], bq[2 * n]);
                            nat_mma16(d1, a[2], a[3], bq[2 * n + 1]);
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float v = fmaf(q < 2 ? swa.y : swb.y, nat_dotf(d1[q]), (q < 2 ? swa.x : swb.x) * nat_dotf(d0[q]));
                                acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                            }
                        } else {
                            int d[4];
                            nat_mma32(d, a, bq[2 * n], bq[2 * n + 1]);
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float pp = (q < 2 ? swa.x : swb.x) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                acc[i][n][q] = fmaf(pp, nat_dotf(d[q]), acc[i][n][q]);
                                if constexpr (nat_min(WT)) acc[i][n][q] = fmaf(q < 2 ? swa.y : swb.y, h ? sx[n][q & 1].y : sx[n][q & 1].x, acc[i][n][q]);
                            }
                        }
                    }
                }
            }
        }
        /* the next stage's weights into the other buffer (read after the next barrier) */
        if (s + 1 < NS) {
            put(raw, (s + 1) & 1);
            if (dec && s + 2 < NS) nat_load<WT>(unit(s + 2), sub(s + 2), raw);
        }
    }
    if (!on0) return;
    if constexpr (GU) {
        /* SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g, tile rows nb0 + 8 n + 2 tig + c; H to int8 per row over the
         * warp's 32 features (one 32-value half-block of the down product's K) */
        const int blk = WW * fb + wf, HB = (p.I / 64) * AB;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (n == 1 && !on1) break;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float h[4], am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                    const float hv = (gt / (1.f + expf(-gt))) * up;
                    h[i] = isfinite(hv) ? hv : 0.0f;
                    am = fmaxf(am, fabsf(h[i]));
                }
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float inv = (am > 0.0f && isfinite(am)) ? 127.0f / am : 0.0f;
                const int r = nb0 + 8 * n + 2 * tig + c;
                int cd[4], cs = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { cd[i] = __float2int_rn(h[i] * inv); cs += cd[i]; }
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);   /* the 32 features' codes */
                if (r < nrows) {
                    uint8_t *o = hq + (size_t)prow[r] * HB + (blk >> 1) * AB;
                    const int hh = blk & 1;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t)(int8_t)cd[i];
                    if (g == 0) { *(float *)(o + 64 + 4 * hh) = am / 127.0f; *(float *)(o + 72 + 4 * hh) = am / 127.0f * (float)cs; }
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                    if (r < nrows) yd[(size_t)prow[r] * ldy + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                }
            }
    }
#else
    (void)tab; (void)act; (void)hq; (void)yd; (void)ldy; (void)wrow0; (void)m; (void)p; (void)btab;
#endif
}
/* the experts through hcm_moe_*_k where their types and rows let them; 0: not taken (hcg_tile's) */
/* whether hcm_moe takes this call's experts (their types and rows), before any allocation */
static int hcm_moe_able(DeviceContext *ctx, const CcMoe *p, const bd_u32 *btab) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; (void)p; (void)btab; return 0;
#else
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_HCM"); on = !(e && *e == '0'); }
    const int fd = p->fmt_d ? p->fmt_d : p->fmt, tg = hcm_type(p->fmt, p->D), td = hcm_type(fd, p->I);
    if (!on || !ctx || ctx->compute_major < 8 || p->D % 4 || p->I % 4 || p->x_row % 4) return 0;
    if (!tg || !td) {   /* the int8 tiles' alone (IQ1_M) */
        if (!nat_only(p, btab)) return 0;
        const size_t rbg = bd_file_row_bytes(p->fmt, p->D), rbd = bd_file_row_bytes(fd, p->I);
        return rbg && rbd && rbg % 4 == 0 && rbd % 4 == 0;
    }
    if (tg == 1 || tg == 30 || td == 1 || td == 30) return 0;   /* 16-bit experts: hcg's tiles (HCM_MOE's types below) */
    if ((tg == 22 || td == 22 || tg == 21 || td == 21 || tg == 16 || td == 16 || tg == 17 || td == 17 || tg == 18 || td == 18) && !btab)
        return 0;   /* IQ2_S, IQ3_S, IQ2_XXS, IQ2_XS and IQ3_XXS read their grids (and ksigns) from the decoders' table */
    const size_t rbg = bd_file_row_bytes(p->fmt, p->D), rbd = bd_file_row_bytes(fd, p->I);
    return rbg && rbd && rbg % 4 == 0 && rbd % 4 == 0;
#endif
}
/* cols > 0 (coli_cuda_moe_cols_async): down and the rows' sums a slice of cols outputs at a time, each
 * slice's down into hid after the gate's and up's (S*K rows of cols), then its sums into y's columns */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
template<typename F, int BM>
static inline void hcm_moe_attr_once(F fn) {
    constexpr int smem = HcmTile<BM, 128>::SMEM;
    static unsigned set = 0;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev >= 0 && dev < 32 && !(set & (1u << dev))) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        set |= 1u << dev;
    }
}
#endif
/* Q38_LM_PROF=1: hcm_moe's device time by part, each waited for, said once at the process's end */
static double g_hcm_prof[4]; static unsigned long long g_hcm_prof_n[3];
static void hcm_prof_say(void) {
    if (g_hcm_prof_n[0])
        fprintf(stderr, "[CUDA] Q38_LM_PROF: the f16 tiles of the routed experts, %llu calls (%llu rows, %llu tiles of the gate's and "
                        "up's): %.1f ms the rows' halves, %.1f ms the gate and up, %.1f ms the hidden rows' halves, %.1f ms down and the sums\n",
                g_hcm_prof_n[0], g_hcm_prof_n[1], g_hcm_prof_n[2], g_hcm_prof[0], g_hcm_prof[1], g_hcm_prof[2], g_hcm_prof[3]);
}
static int hcm_prof_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_PROF"); on = e && *e && *e != '0'; if (on) atexit(hcm_prof_say); }
    return on;
}
static double hcm_prof_now(cudaStream_t st) {
    (void)cudaStreamSynchronize(st);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();   /* MSVC has no clock_gettime */
}
/* hcm_moe found no memory for its scratch (the halves of the rows and of the hidden rows): none of its kernels
 * was launched, the sort's alone were. coli_cuda_moe_cols_async answers -1 then (not taken), not 0. */
static thread_local int t_hcm_nomem;
/* hcm_moe's i8 path (nat_moe_k): 1 launched, 0 not taken (the f16 tiles then). xa: the scratch, S rows of D / 64 blocks */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
template <int T, bool GU, int WW, typename F>   /* a flag a kernel: the instances share F, their function's type */
static inline void nat_attr_once(F fn, size_t smem) {
    static unsigned set = 0;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev >= 0 && dev < 32 && !(set & (1u << dev))) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        (void)cudaGetLastError();
        set |= 1u << dev;
    }
}
#endif
static int nat_moe(const CcExpert *tab, const float *x, float *hid, MoeSort m, const CcMoe *p, cudaStream_t st, const bd_u32 *btab, int tg, int td,
                   uint8_t *xa, int cols, const float *w, float *y) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)tab; (void)x; (void)hid; (void)m; (void)p; (void)st; (void)btab; (void)tg; (void)td; (void)xa; (void)cols; (void)w; (void)y; return 0;
#else
    const int WW = m.TR == 128 ? 2 : 4, WR = 64 * WW;
    if (!nat_on() || !btab || !nat_type(tg) || !nat_type(td) || p->act || p->esc_off > 0 || p->D % 256 || p->I % 256 || (2 * p->I) % WR ||
        p->I % (WR / 2) || p->D % WR || (cols > 0 && cols % WR) || p->x_row % 4 || p->x_off % 4 || (m.TR != 64 && m.TR != 128)) return 0;
    {
        static int dev_ok[32];   /* 0 not asked, 1 yes, 2 no: the opt-in shared memory the largest instance needs */
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void)cudaGetLastError(); return 0; }
        if (!dev_ok[dev]) {
            int smem = 0, major = 0;
            const bool ok = cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            major >= 8 && (size_t)smem >= nat_smem(29, 4) && (size_t)smem >= nat_smem(29, 2);
            if (!ok) (void)cudaGetLastError();
            dev_ok[dev] = ok ? 1 : 2;
        }
        if (dev_ok[dev] != 1) return 0;
    }
    const long long nw = (long long)p->S * (p->D / 64);
    coli_launch(nat_quant_k, (unsigned)((nw + 7) / 8), 256, 0, st, x, p->x_off, p->x_row, p->S, p->D, xa);
    uint8_t *hq = reinterpret_cast<uint8_t *>(hid);
    float *yd = hid + (size_t)p->S * p->K * p->I;
    #define NAT_GO(T_, GU_, WW_, GX_, ACT_, LDY_, W0_, Q_) do { \
        auto k_ = nat_moe_k<T_, GU_, WW_>; constexpr size_t sm_ = nat_smem(T_, WW_); nat_attr_once<T_, GU_, WW_>(k_, sm_); \
        coli_launch(k_, dim3((unsigned)(GX_), (unsigned)m.T), dim3(NAT_NT), sm_, st, tab, (const uint8_t *)(ACT_), hq, yd, (LDY_), (W0_), m, (Q_), btab); } while (0)
    #define NAT_T(T, GU_, GX_, ACT_, LDY_, W0_, Q_) do { if (WW == 2) { switch (T) { \
        case 16: NAT_GO(16, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; case 17: NAT_GO(17, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; \
        case 22: NAT_GO(22, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; case 18: NAT_GO(18, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; \
        case 12: NAT_GO(12, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; case 29: NAT_GO(29, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; \
        default: NAT_GO(21, GU_, 2, GX_, ACT_, LDY_, W0_, Q_); break; } } else { switch (T) { \
        case 16: NAT_GO(16, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; case 17: NAT_GO(17, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; \
        case 22: NAT_GO(22, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; case 18: NAT_GO(18, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; \
        case 12: NAT_GO(12, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; case 29: NAT_GO(29, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; \
        default: NAT_GO(21, GU_, 4, GX_, ACT_, LDY_, W0_, Q_); break; } } } while (0)
    NAT_T(tg, true, 2 * p->I / WR, xa, 0, 0, *p);
    for (int c0 = 0; c0 < p->D; c0 += cols > 0 ? cols : p->D) {
        CcMoe q = *p;   /* the slice: its outputs, down's rows from c0, its sums into y from column c0 */
        if (cols > 0) { q.D = p->D - c0 < cols ? p->D - c0 : cols; q.y_off = p->y_off + c0; }
        NAT_T(td, false, q.D / WR, hq, q.D, c0, q);
        if (cols > 0) coli_launch(moe_rows_sum_k, dim3((unsigned)((q.D + 255) / 256), (unsigned)p->S), 256, 0, st, w, (const float *)hid,
                                  (const float *)nullptr, y, m, q, 0);
    }
    #undef NAT_T
    #undef NAT_GO
    return 1;
#endif
}
static int hcm_moe(DeviceContext *ctx, const CcExpert *tab, const float *x, float *hid, MoeSort m, const CcMoe *p, cudaStream_t st,
                   const bd_u32 *btab, int cols = 0, const float *w = nullptr, float *y = nullptr) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(COLI_GPU_PORTABLE_ONLY)
    (void)ctx; (void)tab; (void)x; (void)hid; (void)m; (void)p; (void)st; (void)btab; (void)cols; (void)w; (void)y; return 0;
#else
    if (!hcm_moe_able(ctx, p, btab)) return 0;
    const int fd = p->fmt_d ? p->fmt_d : p->fmt, tg = hcm_type(p->fmt, p->D), td = hcm_type(fd, p->I);
    const size_t rbg = bd_file_row_bytes(p->fmt, p->D), rbd = bd_file_row_bytes(fd, p->I);
    const size_t A = (size_t)p->S * p->K, nx = (size_t)p->S * p->D, nh = A * p->I, need = (nx + nh) * sizeof(__half) + 256;
    const int ng = tg ? tg : p->fmt - 100, nd = td ? td : fd - 100;   /* the int8 tiles' types (IQ1_M theirs alone) */
    void *scr = hcm_scr_get(ctx, st, need);
    int scr_tmp = 0;
    if (!scr) {
        if (cudaMallocAsync(&scr, need, st) != cudaSuccess) {
            (void)cudaGetLastError(); t_hcm_nomem = 1;
            static int said;
            if (!said) {
                said = 1;
                size_t fr = 0, tot = 0;
                (void)cudaMemGetInfo(&fr, &tot); (void)cudaGetLastError();
                fprintf(stderr, "[CUDA] no memory for a call's routed experts' scratch (%.1f MiB for %d rows, %.1f MiB free on the card): "
                                "its rows go in smaller calls\n", need / 1048576.0, p->S, fr / 1048576.0);
            }
            return 0;
        }
        scr_tmp = 1;
    }
    __half *xh = (__half *)scr, *hh = xh + (nx + 63) / 64 * 64;
    long long n4 = (long long)(nx / 4);
    if (nat_moe(tab, x, hid, m, p, st, btab, ng, nd, (uint8_t *)scr, cols, w, y)) {   /* the i-quants on the int8 tensor cores */
        cudaError_t le = cudaGetLastError();
        if (scr_tmp) (void)cudaFreeAsync(scr, st);
        return cuda_ok(le, "int8 moe block rows launch");
    }
    if (!tg || !td) {   /* a type the f16 tiles do not decode: nothing launched, the caller's tiles (or smaller calls) */
        if (scr_tmp) (void)cudaFreeAsync(scr, st);
        t_hcm_nomem = 1;
        return 0;
    }
    const int prof = hcm_prof_on() && p->S >= 512;
    double tp = prof ? hcm_prof_now(st) : 0;
    #define HCM_PROF(k_) do { if (prof) { const double tn_ = hcm_prof_now(st); g_hcm_prof[k_] += tn_ - tp; tp = tn_; } } while (0)
    coli_launch(hcm_half_rows_k, (unsigned)((n4 + 255) / 256), 256, 0, st, x + p->x_off, p->x_row, reinterpret_cast<uint2 *>(xh), p->S, p->D);
    dim3 gg((unsigned)((2 * p->I + 127) / 128), (unsigned)m.T);
    const int rwg = (int)(rbg / 4), rwd = (int)(rbd / 4);
    HCM_PROF(0);
    if (prof) { g_hcm_prof_n[0]++; g_hcm_prof_n[1] += (unsigned long long)p->S; g_hcm_prof_n[2] += (unsigned long long)m.T; }
    #define HCM_MOE_C(K_, BM_, TT_, ...) case TT_: hcm_moe_attr_once<decltype(&K_<TT_, BM_>), BM_>(K_<TT_, BM_>); coli_launch(K_<TT_, BM_>, __VA_ARGS__); break
    #define HCM_MOE(K_, BM_, T_, ...) do { switch (T_) { \
        HCM_MOE_C(K_, BM_, 8, __VA_ARGS__);  HCM_MOE_C(K_, BM_, 12, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 13, __VA_ARGS__); HCM_MOE_C(K_, BM_, 22, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 23, __VA_ARGS__); HCM_MOE_C(K_, BM_, 20, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 21, __VA_ARGS__); HCM_MOE_C(K_, BM_, 16, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 17, __VA_ARGS__); HCM_MOE_C(K_, BM_, 6, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 7, __VA_ARGS__);  HCM_MOE_C(K_, BM_, 18, __VA_ARGS__); \
        HCM_MOE_C(K_, BM_, 42, __VA_ARGS__); HCM_MOE_C(K_, BM_, 40, __VA_ARGS__); HCM_MOE_C(K_, BM_, 39, __VA_ARGS__); \
        default: hcm_moe_attr_once<decltype(&K_<14, BM_>), BM_>(K_<14, BM_>); coli_launch(K_<14, BM_>, __VA_ARGS__); break; } } while (0)
    long long h4 = (long long)(nh / 4);
    if (m.TR == 128) {   /* tiles of 128 rows (moe_rows_bd_launch's choice): an expert's weights decoded once for twice the rows */
        HCM_MOE(hcm_moe_gu_k, 128, tg, gg, 256, HcmTile<128, 128>::SMEM, st, tab, (const __half *)xh, hid, m, *p, rwg, btab);
    } else {
        HCM_MOE(hcm_moe_gu_k, 64, tg, gg, 256, HcmTile<64, 128>::SMEM, st, tab, (const __half *)xh, hid, m, *p, rwg, btab);
    }
    HCM_PROF(1);
    coli_launch(hcm_half_k, (unsigned)((h4 + 255) / 256), 256, 0, st, reinterpret_cast<const float4 *>(hid), reinterpret_cast<uint2 *>(hh), h4);
    HCM_PROF(2);
    for (int c0 = 0; c0 < p->D; c0 += cols > 0 ? cols : p->D) {
        CcMoe q = *p;   /* the slice: its outputs, down's rows from c0, its sums into y from column c0 */
        if (cols > 0) { q.D = p->D - c0 < cols ? p->D - c0 : cols; q.y_off = p->y_off + c0; }
        dim3 gs((unsigned)((q.D + 127) / 128), (unsigned)m.T);
        if (m.TR == 128) HCM_MOE(hcm_moe_dn_k, 128, td, gs, 256, HcmTile<128, 128>::SMEM, st, tab, (const __half *)hh, hid, m, q, rwd, btab, c0);
        else HCM_MOE(hcm_moe_dn_k, 64, td, gs, 256, HcmTile<64, 128>::SMEM, st, tab, (const __half *)hh, hid, m, q, rwd, btab, c0);
        if (cols > 0) coli_launch(moe_rows_sum_k, dim3((unsigned)((q.D + 255) / 256), (unsigned)p->S), 256, 0, st, w, (const float *)hid,
                                  (const float *)nullptr, y, m, q, 0);
    }
    HCM_PROF(3);
    #undef HCM_PROF
    #undef HCM_MOE
    #undef HCM_MOE_C
    cudaError_t le = cudaGetLastError();
    if (scr_tmp) (void)cudaFreeAsync(scr, st);
    return cuda_ok(le, "f16 moe block rows launch");
#endif
}
static int moe_rows_bd_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, MoeSort m, const CcMoe *p,
                              const bd_u32 *btab, cudaStream_t st, int cols = 0, const float *w = nullptr, float *y = nullptr) {
    size_t A = (size_t)p->S * p->K;
    unsigned ga = (unsigned)((A + 255) / 256);
    /* tiles of 128 rows where the f16 tiles take the call and an expert has 32 rows or more on average
     * (COLI_CUDA_MOE_TILE128: 1 always there, 0 never). A tile decodes its expert's weights once for
     * its rows, which is most of its time: 64-row tiles left an expert of more rows decoding them
     * again (Qwen3.8's 512 experts, 10 a row: 4096 rows 26.5 -> 16.2 ms a call on an RTX PRO 4000,
     * and a 2048-row chunk's hot experts past 64 of its routes); at fewer rows the larger tile's
     * products go to empty rows (a 545-token prompt 5% slower with them) */
    static int t128 = -2;
    if (t128 == -2) { const char *e = getenv("COLI_CUDA_MOE_TILE128"); t128 = e && *e ? atoi(e) : -1; }
    /* NVFP4 experts with SiTU-GLU on Blackwell's FP4 tensor cores (cuda_fp4.cu): tiles of 128 rows */
    const int fp4 = cols == 0 && !w && g_fp4 && g_fp4->able(p);
    m.TR = fp4 || (t128 != 0 && (t128 == 1 || A >= (size_t)32 * (size_t)p->E) && hcm_moe_able(ctx, p, btab)) ? 128 : 64;
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    /* gfx11's f16 experts (nhm_moe): tiles of 128 rows */
    const int nhm = cols == 0 && !w && !fp4 && nhm_moe_able(p, x);
    if (nhm) m.TR = 128;
#endif
    if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain moe sort")) return 0;
    coli_launch(moe_sort_count_k, ga, 256, 0, st, tab, ids, m, *p);
    coli_launch(moe_sort_scan_k, 1, 32, 0, st, m, *p);
    coli_launch(moe_sort_place_k, ga, 256, 0, st, tab, ids, m, *p);
    if (fp4) {
        const CcFp4Sort fs = {m.cnt, m.base, m.ntile, m.te, m.tr, m.order, m.T};
        if (g_fp4->moe_rows(tab, x, hid, fs, p, st)) return cuda_ok(cudaGetLastError(), "chain moe fp4 rows launch");
    }
    if (hcm_moe(ctx, tab, x, hid, m, p, st, btab, cols, w, y)) return 1;
    if (cols > 0) return 0;   /* the slices are hcm_moe's alone (coli_cuda_moe_cols_async asked hcm_moe_able first) */
#if HCG_BODY && (defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if (nhm) {
        if (nhm_moe(tab, x, hid, m, p, btab, st)) return 1;
        m.TR = 64; coli_launch(moe_sort_scan_k, 1, 32, 0, st, m, *p);
    }
#endif
    if (m.TR != 64) { m.TR = 64; coli_launch(moe_sort_scan_k, 1, 32, 0, st, m, *p); }   /* hcg's tiles are of 64 rows */
    dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)m.T), gd((unsigned)((p->D + TCG_BN - 1) / TCG_BN), (unsigned)m.T);
    HCG_BT_LAUNCH(hcg_moe_gu_bd_k, p->fmt, gg, st, tab, x, hid, m, *p, btab);
    HCG_BT_LAUNCH(hcg_moe_dn_bd_k, p->fmt_d ? p->fmt_d : p->fmt, gd, st, tab, hid, m, *p, btab);
    return cuda_ok(cudaGetLastError(), "chain moe block rows launch");
}
template<int WF>
static int moe_rows_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, MoeSort m, const CcMoe *p, cudaStream_t st, int f16) {
    size_t A = (size_t)p->S * p->K;
    unsigned ga = (unsigned)((A + 255) / 256);
    if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain moe sort")) return 0;
    coli_launch(moe_sort_count_k, ga, 256, 0, st, tab, ids, m, *p);
    coli_launch(moe_sort_scan_k, 1, 32, 0, st, m, *p);
    coli_launch(moe_sort_place_k, ga, 256, 0, st, tab, ids, m, *p);
    dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)m.T), gd((unsigned)((p->D + TCG_BN - 1) / TCG_BN), (unsigned)m.T);
    if (f16) {
        coli_launch(hcg_moe_gu_k<WF>, gg, 256, 0, st, tab, x, hid, m, *p);
        coli_launch(hcg_moe_dn_k<WF>, gd, 256, 0, st, tab, hid, m, *p);
    } else {
        coli_launch(tcg_moe_gu_k<WF>, gg, 128, 0, st, tab, x, hid, m, *p);
        coli_launch(tcg_moe_dn_k<WF>, gd, 128, 0, st, tab, hid, m, *p);
    }
    return cuda_ok(cudaGetLastError(), "chain moe rows launch");
}

/* A decode step's routed experts in a dense GEMV's layout (vk_chain.c's chain_moe_gv.comp
 * on Vulkan): the input row staged once in shared memory with a float4 of pad every eight
 * (a lane's 16-byte step reads consecutive float4s, the next lane's start nine on: no bank
 * conflict), each output row lpr lanes of 16-byte weight steps, gate and up in the same loop,
 * the lanes joined by shuffles. moe_gu_k and moe_dn_k took a warp a row with 8-byte steps
 * and lanes 16 floats apart: GLM-5.2's eight int4-g64 experts (6144 x 2048) 537 us a step on
 * an RTX PRO 4000. Formats 1, 2 and 4 (the CUDA tier's signed nibbles, weight 2j low), rows
 * 16-byte aligned (cudaMalloc'd tensors), the staged row within 48 KiB; else moe_launch. */
#define MOE_GV_SMEM (49152 - 4096)   /* the staged row's dynamic shared memory: the slots' table beside it */
__host__ __device__ static inline int moe_gv_lanes(int fmt, int n) {   /* about four 16-byte steps a lane, 1 to 32 */
    int steps = n / (fmt == 1 ? 16 : 32), l = 1;
    while (l < 32 && l * 2 * 4 <= steps) l *= 2;
    return l;
}
static inline size_t moe_gv_smem(int n) { return ((size_t)n / 4 + (size_t)n / 32 + 1) * sizeof(float4); }
__device__ __forceinline__ int mgx(int k) { return k + (k >> 3); }
__device__ __forceinline__ float mg_s4(unsigned w, int i) { return (float)((int)(w << (28 - 4 * i)) >> 28); }
__device__ __forceinline__ float mg_s8(unsigned w, int i) { return (float)((int)(w << (24 - 8 * i)) >> 24); }
__device__ __forceinline__ float mg_dot4w(unsigned w, const float4 a, const float4 b) {
    return a.x * mg_s4(w, 0) + a.y * mg_s4(w, 1) + a.z * mg_s4(w, 2) + a.w * mg_s4(w, 3) +
           b.x * mg_s4(w, 4) + b.y * mg_s4(w, 5) + b.z * mg_s4(w, 6) + b.w * mg_s4(w, 7);
}
__device__ __forceinline__ float mg_dot8w(unsigned w, const float4 a) {
    return a.x * mg_s8(w, 0) + a.y * mg_s8(w, 1) + a.z * mg_s8(w, 2) + a.w * mg_s8(w, 3);
}
/* one 16-byte step q of a row against the staged row: 16 int8 or 32 int4 weights */
template<int FMT>
__device__ __forceinline__ float mg_step(uint4 v, int q, const float4 *xs) {
    if (FMT == 1) {
        int b = q * 4;
        return mg_dot8w(v.x, xs[mgx(b)]) + mg_dot8w(v.y, xs[mgx(b + 1)]) + mg_dot8w(v.z, xs[mgx(b + 2)]) + mg_dot8w(v.w, xs[mgx(b + 3)]);
    }
    int b = q * 8;
    return mg_dot4w(v.x, xs[mgx(b)], xs[mgx(b + 1)]) + mg_dot4w(v.y, xs[mgx(b + 2)], xs[mgx(b + 3)]) +
           mg_dot4w(v.z, xs[mgx(b + 4)], xs[mgx(b + 5)]) + mg_dot4w(v.w, xs[mgx(b + 6)], xs[mgx(b + 7)]);
}
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define mg_shfl_xor(v, o) __shfl_xor((v), (o), 32)   /* 32-lane groups on a wave64 device too */
#else
#define mg_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#endif
__device__ __forceinline__ float mg_lanes_sum(float v, int lpr) {
    for (int off = lpr >> 1; off > 0; off >>= 1) v += mg_shfl_xor(v, off);
    return v;
}
/* gate and up: block (b, s) stages row s once and takes units u = k * I + o (slot k's row o),
 * a unit lpr lanes; hid[s*K + k][o] = silu(gate . x) * (up . x) */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_gv_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr) {
    COLI_PDL_WAIT();
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    int s = blockIdx.y, tid = threadIdx.x;
    size_t xb = (size_t)p.x_off + (size_t)s * p.x_row;
    for (int i = tid; i < p.D / 4; i += 256) xs[mgx(i)] = make_float4(x[xb + 4 * i], x[xb + 4 * i + 1], x[xb + 4 * i + 2], x[xb + 4 * i + 3]);
    __shared__ float kg[CC_ROUTE_KMAX];
    __shared__ unsigned kx[CC_ROUTE_KMAX];
    if (tid < p.K) {
        int e = ids[p.i_off + s * p.i_row + tid];
        int on = e >= 0 && tab[p.t_off + e].g != nullptr;
        kl[tid] = on;
        if (on) { ke[tid] = tab[p.t_off + e]; kg[tid] = moe_esc(tab, p, e).x; kx[tid] = moe_nib_xor(ke[tid]); }
    }
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.D / per, ng = FMT == 4 ? (p.D + p.gs - 1) / p.gs : 1;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g = 0.f, uu = 0.f;
        if (live) {
            const uint4 *wg = (const uint4 *)ke[k].g + (size_t)o * nq, *wu = (const uint4 *)ke[k].u + (size_t)o * nq;
            const unsigned nx = kx[k];
            for (int q = ql; q < nq; q += lpr) {
                uint4 vg = wg[q], vu = wu[q];
                if (FMT == 2 || FMT == 4) { vg.x ^= nx; vg.y ^= nx; vg.z ^= nx; vg.w ^= nx; vu.x ^= nx; vu.y ^= nx; vu.z ^= nx; vu.w ^= nx; }
                if (FMT == 4) {
                    int gi = o * ng + (q * 32) / p.gs;
                    g += mg_step<FMT>(vg, q, xs) * ke[k].gs[gi]; uu += mg_step<FMT>(vu, q, xs) * ke[k].us[gi];
                } else { g += mg_step<FMT>(vg, q, xs); uu += mg_step<FMT>(vu, q, xs); }
            }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) {
            if (FMT != 4) { g *= ke[k].gs[o]; uu *= ke[k].us[o]; }
            hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * kg[k], uu * kg[k]);
        }
    }
}
/* down: block (pair j, tile) stages pair j's hidden row and takes the tile's rows, a row
 * lpr lanes: hid[S*K + j][o] = down_e[o] . hid[j] */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_gv_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles) {
    COLI_PDL_WAIT();
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    int tid = threadIdx.x;
    const float *hr = hid + (size_t)j * p.I;
    for (int i = tid; i < p.I / 4; i += 256) xs[mgx(i)] = make_float4(hr[4 * i], hr[4 * i + 1], hr[4 * i + 2], hr[4 * i + 3]);
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.I / per, ng = FMT == 4 ? (p.I + p.gs - 1) / p.gs : 1;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        int oc = min(o, p.D - 1);
        float v = 0.f;
        if (live) {
            const uint4 *wd = (const uint4 *)ex.d + (size_t)oc * nq;
            const unsigned nx = moe_nib_xor(ex);
            for (int q = ql; q < nq; q += lpr) {
                uint4 vd = wd[q];
                if (FMT == 2 || FMT == 4) { vd.x ^= nx; vd.y ^= nx; vd.z ^= nx; vd.w ^= nx; }
                float d = mg_step<FMT>(vd, q, xs);
                v += FMT == 4 ? d * ex.ds[oc * ng + (q * 32) / p.gs] : d;
            }
        }
        v = mg_lanes_sum(v, lpr);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = FMT != 4 ? v * ex.ds[oc] : v;
    }
}
template<int FMT>
static int moe_gv_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    int l0 = moe_gv_lanes(FMT, p->D), l1 = moe_gv_lanes(FMT, p->I);
    int upw = 8 * (32 / l0), nwg = (p->K * p->I + upw - 1) / upw;   /* units a block */
    if (nwg > 1024) nwg = 1024;
    coli_launch(moe_gv_gu_k<FMT>, dim3((unsigned)nwg, (unsigned)p->S), 256, moe_gv_smem(p->D), st, tab, x, ids, hid, *p, l0);
    int rpp = 8 * (32 / l1), tiles = (p->D + rpp - 1) / rpp;   /* a down tile: one pass of the block */
    uint64_t nb = (uint64_t)p->S * p->K * tiles;
    unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
    coli_launch(moe_gv_dn_k<FMT>, dim3(gx, gy), 256, moe_gv_smem(p->I), st, tab, ids, hid, *p, l1, tiles);
    return cuda_ok(cudaGetLastError(), "chain moe gv launch");
}
/* A GGUF's routed experts (CcMoe.fmt >= 100: gate and up of ggml type TG, down of type TD),
 * in the CPU's integer form (cuda_bd.cuh): gate and up as moe_gv_gu_k takes them, block
 * (b, s) quantizing row s of x once and taking units u = k * I + o (slot k's row o) over lpr
 * lanes; down as moe_gv_dn_k, block (pair j, tile) quantizing pair j's hidden row. A row of
 * the matrices is rw words (the file's row padded). */
/* A host pool's experts (CcExpert.host: page-locked host memory the device reads over the
 * bus) through these kernels' word loads came at a third of the bus's rate (Qwen3.8 IQ2_S
 * gate/up, an RTX PRO 4000 on PCIe 4.0 x8: 3.3 GB/s). With a staging (coli_cuda_moe_stage)
 * a decode step's distinct such experts, in slot order, are first copied there in 16-byte
 * loads (bd_stage_k), and the kernels read them there: the map at the staging's start says
 * slot j's place (-1: none, the entry as it is). Up to BD_STAGE_SLOTS slots (S * K) a step;
 * an expert's span (g to the end of down, rounded up to 16 bytes) must fit a place. */
#define BD_STAGE_SLOTS (CC_MOE_STAGE_MAP / 4)
__device__ static inline void bd_stage_at(CcExpert *x, const char *stg, size_t sslot, int pc) {
    const char *g0 = (const char *)x->g, *b = stg + CC_MOE_STAGE_MAP + (size_t)pc * sslot;
    x->g = b; x->u = b + ((const char *)x->u - g0); x->d = b + ((const char *)x->d - g0);
}
__global__ static void __launch_bounds__(256) bd_stage_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t sslot, int nslot, size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    __shared__ int eid[BD_STAGE_SLOTS], fo[BD_STAGE_SLOTS], pl[BD_STAGE_SLOTS];
    __shared__ const char *src[BD_STAGE_SLOTS];
    __shared__ size_t len[BD_STAGE_SLOTS];
    __shared__ int any_host;
    int n = p.S * p.K, j = threadIdx.x;
    if (j < n) {   /* each slot's expert, whether the bus serves it, its span */
        int s = j / p.K, e = ids[p.i_off + s * p.i_row + (j - s * p.K)];
        int h = 0;
        if (e >= 0) {
            CcExpert x = tab[p.t_off + e];
            const char *g = (const char *)x.g, *u = (const char *)x.u, *d = (const char *)x.d;
            size_t sp = 0;
            if (x.host && g && u >= g && d >= g) {
                size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
                sp = ((a > b ? a : b) + 15) / 16 * 16;
            }
            h = sp && sp <= sslot;
            src[j] = g; len[j] = sp;
        }
        eid[j] = h ? e : -1;
    }
    __syncthreads();
    if (j == 0) any_host = 0;
    __syncthreads();
    if (j < n && eid[j] >= 0) any_host = 1;
    __syncthreads();
    if (!any_host) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && j < n) ((int *)stg)[j] = -1;
        return;
    }
    if (j < n) {   /* the slot an expert first takes */
        int f = j;
        if (eid[j] >= 0) for (int q = 0; q < j; q++) if (eid[q] == eid[j]) { f = q; break; }
        fo[j] = f;
    }
    __syncthreads();
    if (j < n) {   /* the place: the distinct ones before it, in slot order */
        int r = -1;
        if (eid[j] >= 0) {
            int f = fo[j];
            r = 0;
            for (int q = 0; q < f; q++) r += eid[q] >= 0 && fo[q] == q;
            if (r >= nslot) r = -1;
        }
        pl[j] = r;
        if (blockIdx.x == 0 && blockIdx.y == 0) ((int *)stg)[j] = r;
    }
    __syncthreads();
    int place = (int)blockIdx.y, from = -1;
    for (int q = 0; q < n; q++) if (pl[q] == place && fo[q] == q) { from = q; break; }
    if (from < 0) return;
    const uint4 *a = (const uint4 *)src[from];
    uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + (size_t)place * sslot);
    size_t nv = len[from] / 16, step = (size_t)gridDim.x * blockDim.x;
    for (size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x; v < nv; v += 4 * step) {   /* four loads in flight a thread */
        uint4 r0 = a[v], r1, r2, r3;
        if (v + step < nv) r1 = a[v + step];
        if (v + 2 * step < nv) r2 = a[v + 2 * step];
        if (v + 3 * step < nv) r3 = a[v + 3 * step];
        b[v] = r0;
        if (v + step < nv) b[v + step] = r1;
        if (v + 2 * step < nv) b[v + 2 * step] = r2;
        if (v + 3 * step < nv) b[v + 3 * step] = r3;
    }
}
template<int TG>
__global__ static void __launch_bounds__(256) moe_bd_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, const uint4 *__restrict__ gxq) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    __shared__ float kg[CC_ROUTE_KMAX];
    constexpr int TW = bd_tab_words(TG);
    BdTabs tb = bd_tables_fill<TG>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    int s = blockIdx.y, tid = threadIdx.x, nb = p.D / 32, qr = bd_xq_row(p.D);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
    if (gxq) {   /* x's row quantized once already (bd_x_bytes(D, 1) a row, BdX's layout): the same codes and scales */
        const int n4 = (int)(bd_x_bytes(p.D, 1) / 16);
        const uint4 *src = gxq + (size_t)s * n4;
        for (int k = tid; k < n4; k += (int)blockDim.x) xq[k] = src[k];
    } else bdx_quant(x + p.x_off + (size_t)s * p.x_row, 1, p.D, xq, dx, xs);
    if (tid < p.K) {
        int e = ids[p.i_off + s * p.i_row + tid];
        int on = e >= 0 && tab[p.t_off + e].g != nullptr;
        kl[tid] = on;
        if (on) {
            CcExpert ex = tab[p.t_off + e];
            int pc = stg ? ((const int *)stg)[s * p.K + tid] : -1;
            if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
            ke[tid] = ex;
            kg[tid] = moe_esc(tab, p, e).x;
        }
    }
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.D / 32;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g = 0.f, uu = 0.f;
        if (live) {
            const bd_u32 *wg = (const bd_u32 *)ke[k].g + (size_t)o * rw, *wu = (const bd_u32 *)ke[k].u + (size_t)o * rw;
            BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
            for (int q = ql; q < nq; q += lpr) { bdi_step<TG, 1>(wg, (bd_u32)q, X, 1, tb, &g); bdi_step<TG, 1>(wu, (bd_u32)q, X, 1, tb, &uu); }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * kg[k], uu * kg[k]);
    }
}
template<int TD>
__global__ static void __launch_bounds__(256) moe_bd_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    int pc = stg ? ((const int *)stg)[j] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    constexpr int TW = bd_tab_words(TD);
    BdTabs tb = bd_tables_fill<TD>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    int nb = p.I / 32, qr = bd_xq_row(p.I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
    bdx_quant(hid + (size_t)j * p.I, 1, p.I, xq, dx, xs);
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.I / 32;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        float v = 0.f;
        if (live) {
            const bd_u32 *wd = (const bd_u32 *)ex.d + (size_t)o * rw;
            BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
            for (int q = ql; q < nq; q += lpr) bdi_step<TD, 1>(wd, (bd_u32)q, X, 1, tb, &v);
        }
        v = mg_lanes_sum(v, lpr);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = v;
    }
}
/* A verify's rows (2 to 4) with an expert in more than one of them: its weights read once. moe_bd_gu_k's blocks, a row's
 * blockIdx.y; a slot whose expert an earlier row routes to is that row's to compute, and a block computes its slots for
 * every later row that routes to the same expert too (the rows' x quantized each as alone, bdi_step's rows: each output
 * the bits moe_bd_gu_k gives it). COLI_CUDA_MOE_DEDUP=0: a row's slots each read alone */
template<int TG>
__global__ static void __launch_bounds__(256) moe_bd_gu_dk(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    __shared__ float kg[CC_ROUTE_KMAX];
    __shared__ int kr[CC_ROUTE_KMAX][4];   /* slot k's expert at row r: that row's slot (-1 none) */
    constexpr int TW = bd_tab_words(TG);
    BdTabs tb = bd_tables_fill<TG>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    const int s = blockIdx.y, tid = threadIdx.x, nb = p.D / 32, qr = bd_xq_row(p.D), S = p.S;
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + S * qr);
    int *xs = reinterpret_cast<int *>(dx + S * nb);
    for (int r = 0; r < S; r++) bdx_quant(x + p.x_off + (size_t)r * p.x_row, 1, p.D, xq + r * qr, dx + r * nb, xs + r * 2 * nb);
    if (tid < p.K) {
        const int e = ids[p.i_off + s * p.i_row + tid];
        const int on = e >= 0 && tab[p.t_off + e].g != nullptr;
        int dup = 0;
        for (int r = 0; r < s && !dup; r++) for (int k2 = 0; k2 < p.K; k2++) if (ids[p.i_off + r * p.i_row + k2] == e) { dup = 1; break; }
        kl[tid] = on && !dup;
        #pragma unroll
        for (int r = 0; r < 4; r++) kr[tid][r] = -1;
        if (on && !dup) {
            CcExpert ex = tab[p.t_off + e];
            int pc = stg ? ((const int *)stg)[s * p.K + tid] : -1;
            if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
            ke[tid] = ex;
            kg[tid] = moe_esc(tab, p, e).x;
            kr[tid][s] = tid;
            for (int r = s + 1; r < S; r++) for (int k2 = 0; k2 < p.K; k2++) if (ids[p.i_off + r * p.i_row + k2] == e) { kr[tid][r] = k2; break; }
        }
    }
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.D / 32;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g[4] = {0.f, 0.f, 0.f, 0.f}, uu[4] = {0.f, 0.f, 0.f, 0.f};
        if (live) {
            const bd_u32 *wg = (const bd_u32 *)ke[k].g + (size_t)o * rw, *wu = (const bd_u32 *)ke[k].u + (size_t)o * rw;
            BD_STEP_UNROLL
            for (int q = ql; q < nq; q += lpr) { bdi_step<TG, 4>(wg, (bd_u32)q, X, S, tb, g); bdi_step<TG, 4>(wu, (bd_u32)q, X, S, tb, uu); }
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) if (r < S) {
            const float gr = mg_lanes_sum(g[r], lpr), ur = mg_lanes_sum(uu[r], lpr);
            const int kk = live ? kr[k][r] : -1;
            if (ql == 0 && kk >= 0) hid[((size_t)r * p.K + kk) * p.I + o] = moe_glu(p, gr * kg[k], ur * kg[k]);
        }
    }
}
/* moe_bd_dn_k's form of moe_bd_gu_dk: a slot whose expert an earlier slot of an earlier row routes to returns, else its
 * tile for every row from its own on that routes to the expert, each row's hidden quantized as alone */
template<int TD>
__global__ static void __launch_bounds__(256) moe_bd_dn_dk(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    for (int r = 0; r < s; r++) for (int k2 = 0; k2 < p.K; k2++) if (ids[p.i_off + r * p.i_row + k2] == e) return;   /* an earlier row's */
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    int pc = stg ? ((const int *)stg)[j] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    int rs[4], ks[4], n = 0;
    rs[n] = s; ks[n] = k; n++;
    for (int r = s + 1; r < p.S && n < 4; r++) for (int k2 = 0; k2 < p.K; k2++) if (ids[p.i_off + r * p.i_row + k2] == e) { rs[n] = r; ks[n] = k2; n++; break; }
    constexpr int TW = bd_tab_words(TD);
    BdTabs tb = bd_tables_fill<TD>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    int nb = p.I / 32, qr = bd_xq_row(p.I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + 4 * qr);
    int *xs = reinterpret_cast<int *>(dx + 4 * nb);
    for (int i = 0; i < n; i++)
        bdx_quant(hid + ((size_t)rs[i] * p.K + ks[i]) * p.I, 1, p.I, xq + i * qr, dx + i * nb, xs + i * 2 * nb);
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.I / 32;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (live) {
            const bd_u32 *wd = (const bd_u32 *)ex.d + (size_t)o * rw;
            BD_STEP_UNROLL
            for (int q = ql; q < nq; q += lpr) bdi_step<TD, 4>(wd, (bd_u32)q, X, n, tb, v);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < n) {
            const float vi = mg_lanes_sum(v[i], lpr);
            if (ql == 0 && live) hid[dn + ((size_t)rs[i] * p.K + ks[i]) * p.D + o] = vi;
        }
    }
}
static int moe_dedup_on(int S) {
    /* COLI_CUDA_MOE_DEDUP=1 (off): Qwen4's 2-row verifies on an RTX PRO 4000 SFF went 1.21 -> 1.24 of a step with it (the
     * card's L2 already served a shared expert's second read; each block quantizes every row) */
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_DEDUP"); on = e && *e == '1'; }
    return on && S >= 2 && S <= 4;
}
template<int TG>
static int moe_bd_gu_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, const bd_u32 *btab,
                            size_t smem_max, const char *stg, size_t sslot, cudaStream_t st, const uint4 *gxq) {
    if (moe_dedup_on(p->S) && p->esc_off == 0 && (p->act == 0 || p->act == 2)) {   /* moe_glu's activations */
        const size_t sd = (size_t)bd_tab_words(TG) * 4 + bd_x_bytes(p->D, p->S);
        if (sd <= smem_max) {
            static unsigned raised_d;
            bd_smem_raise((const void *)moe_bd_gu_dk<TG>, sd, smem_max, &raised_d);
            int lpr = bd_lpr(p->D), upw = 8 * (32 / lpr), nwg = (p->K * p->I + upw - 1) / upw;
            if (nwg > 1024) nwg = 1024;
            int rw = (int)((size_t)p->D / BD_BLK[TG] * BD_BYTES[TG] + 3) / 4;
            coli_launch(moe_bd_gu_dk<TG>, dim3((unsigned)nwg, (unsigned)p->S), 256, sd, st, tab, x, ids, hid, *p, lpr, rw, btab, stg, sslot);
            return 1;
        }
    }
    size_t sm = (size_t)bd_tab_words(TG) * 4 + bd_x_bytes(p->D, 1);
    if (sm > smem_max) return 0;
    static unsigned raised;
    bd_smem_raise((const void *)moe_bd_gu_k<TG>, sm, smem_max, &raised);
    int lpr = bd_lpr(p->D), upw = 8 * (32 / lpr), nwg = (p->K * p->I + upw - 1) / upw;   /* units a block */
    if (nwg > 1024) nwg = 1024;
    int rw = (int)((size_t)p->D / BD_BLK[TG] * BD_BYTES[TG] + 3) / 4;
    coli_launch(moe_bd_gu_k<TG>, dim3((unsigned)nwg, (unsigned)p->S), 256, sm, st, tab, x, ids, hid, *p, lpr, rw, btab, stg, sslot, gxq);
    return 1;
}
template<int TD>
static int moe_bd_dn_launch(const CcExpert *tab, const int *ids, float *hid, const CcMoe *p, const bd_u32 *btab,
                            size_t smem_max, const char *stg, size_t sslot, cudaStream_t st) {
    if (moe_dedup_on(p->S) && p->esc_off == 0 && (p->act == 0 || p->act == 2)) {   /* moe_glu's activations */
        const size_t sd = (size_t)bd_tab_words(TD) * 4 + bd_x_bytes(p->I, 4);
        if (sd <= smem_max) {
            static unsigned raised_d;
            bd_smem_raise((const void *)moe_bd_dn_dk<TD>, sd, smem_max, &raised_d);
            int lpr = bd_lpr(p->I), rpp = 8 * (32 / lpr), tiles = (p->D + rpp - 1) / rpp;
            uint64_t nb = (uint64_t)p->S * p->K * tiles;
            unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
            int rw = (int)((size_t)p->I / BD_BLK[TD] * BD_BYTES[TD] + 3) / 4;
            coli_launch(moe_bd_dn_dk<TD>, dim3(gx, gy), 256, sd, st, tab, ids, hid, *p, lpr, tiles, rw, btab, stg, sslot);
            return 1;
        }
    }
    size_t sm = (size_t)bd_tab_words(TD) * 4 + bd_x_bytes(p->I, 1);
    if (sm > smem_max) return 0;
    static unsigned raised;
    bd_smem_raise((const void *)moe_bd_dn_k<TD>, sm, smem_max, &raised);
    int lpr = bd_lpr(p->I), rpp = 8 * (32 / lpr);   /* a down tile: one pass of the block (an AMD GPU: passes) */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    /* an AMD GPU: a tile of at least 64 rows, the block's passes over them (each row's sum as before), so a block's
     * quantized hid and its tables serve more rows. Radeon 8060S (gfx1151), Qwen3.8's routed downs (IQ4_NL 2560 x 640,
     * 10 experts a row, from memory): one row 115 -> 174 GB/s, three 124 -> 197 */
    if (rpp < 64) rpp = 64;
#endif
    int tiles = (p->D + rpp - 1) / rpp;
    uint64_t nb = (uint64_t)p->S * p->K * tiles;
    unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
    int rw = (int)((size_t)p->I / BD_BLK[TD] * BD_BYTES[TD] + 3) / 4;
    coli_launch(moe_bd_dn_k<TD>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, lpr, tiles, rw, btab, stg, sslot);
    return 1;
}
#define BD_MOE_TYPES(X) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(39) X(40) X(41) X(42)
/* 1 = both types have an integer step and the widths whole blocks of them */
static int moe_bd_ok(const CcMoe *p) {
    int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    return tg >= 0 && tg < 43 && td >= 0 && td < 43 && bd_fmt_ok(p->fmt) && bd_fmt_ok(td + 100) && bdi_moe_has(tg) && bdi_moe_has(td) &&
           p->D % BD_BLK[tg] == 0 && p->I % BD_BLK[td] == 0 && p->K <= CC_ROUTE_KMAX && !p->planar;
}
/* ---- a decode step's NVFP4 experts (a GGUF's blocks of 64: four UE4M3 scales, then four groups of 8 bytes, byte j
 * of group g weights 16 g + j (low nibble) and 16 g + 8 + j (high)) as the reference engine's k_ink_moe_gu_m1_l1 and
 * k_ink_moe_dn_m1_l1: 16 features (gate and up) or 16 row pairs (down) a block of 256, 16 lanes a row, x (hid) in
 * half2 in shared memory (in the blocks' nibble order, so a byte's two weights are a half2), the weights decoded to
 * half2 16 at a time, a half2 dot of 16 then float sums, a lane's units 32 weights (a row of 2304: 4.5 rounds of
 * 16 lanes, theirs); gate and up through moe_glu, the down's rows as moe_bd_dn_k's ---- */
/* a word of a group's bytes (byte k: weight j = k low nibble, 8 + k high) to four half2 of (w_j, w_8+j): the e2m1
 * magnitudes' half high bytes from a table of 8 by __byte_perm (two lookups the 8 weights), the signs moved to the
 * halves' sign bits; exact (each e2m1 value a half) */
__device__ __forceinline__ void nv4_dec8(unsigned a, __half2 *w) {
    const unsigned T0 = 0x3E3C3800u, T1 = 0x46444240u;   /* 0, 0.5, 1, 1.5 | 2, 3, 4, 6: their halves' high bytes */
    const unsigned M0 = __byte_perm(T0, T1, a & 0x7777u), M1 = __byte_perm(T0, T1, (a >> 16) & 0x7777u), a4 = a << 4;
    unsigned h[4];
    h[0] = __byte_perm(M0, 0u, 0x1404u) | (__byte_perm(a4, a, 0x4000u) & 0x80008000u);
    h[1] = __byte_perm(M0, 0u, 0x3424u) | (__byte_perm(a4, a, 0x5010u) & 0x80008000u);
    h[2] = __byte_perm(M1, 0u, 0x1404u) | (__byte_perm(a4, a, 0x6020u) & 0x80008000u);
    h[3] = __byte_perm(M1, 0u, 0x3424u) | (__byte_perm(a4, a, 0x7030u) & 0x80008000u);
#pragma unroll
    for (int i = 0; i < 4; i++) w[i] = *reinterpret_cast<const __half2 *>(&h[i]);
}
__device__ __forceinline__ float nv4_dot16(const __half2 (&w)[8], const __half2 *xh) {
    const uint4 v0 = *reinterpret_cast<const uint4 *>(xh), v1 = *reinterpret_cast<const uint4 *>(xh + 4);
    const __half2 *x0 = reinterpret_cast<const __half2 *>(&v0), *x1 = reinterpret_cast<const __half2 *>(&v1);
    __half2 a0 = __hmul2(w[0], x0[0]), a1 = __hmul2(w[1], x0[1]);
    a0 = __hfma2(w[2], x0[2], a0); a1 = __hfma2(w[3], x0[3], a1);
    a0 = __hfma2(w[4], x1[0], a0); a1 = __hfma2(w[5], x1[1], a1);
    a0 = __hfma2(w[6], x1[2], a0); a1 = __hfma2(w[7], x1[3], a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}
__device__ __forceinline__ float nv4_sc(unsigned b) {   /* the group's scale: UE4M3 (gq_ue4m3_half times the doubled table's 2) */
    b &= 255u;
    if (b == 0u || b == 0x7Fu) return 0.f;
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    return e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
}
/* half u of a row's blocks of 64 (32 weights: two groups of 16, their scales): its dot with xh, x's 16 half2 of
 * it in the groups' order (nv4_x) */
__device__ __forceinline__ float nv4_unit(const unsigned char *row, int u, const __half2 *xh) {
    const unsigned *q = reinterpret_cast<const unsigned *>(row + (size_t)(u >> 1) * 36);
    const int j = u & 1;
    const unsigned s = __ldg(q) >> (16 * j), a0 = __ldg(q + 1 + 4 * j), a1 = __ldg(q + 2 + 4 * j), a2 = __ldg(q + 3 + 4 * j), a3 = __ldg(q + 4 + 4 * j);
    __half2 w[8];
    nv4_dec8(a0, w); nv4_dec8(a1, w + 4);
    const float d0 = nv4_dot16(w, xh);
    nv4_dec8(a2, w); nv4_dec8(a3, w + 4);
    return fmaf(nv4_dot16(w, xh + 8), nv4_sc(s >> 8), d0 * nv4_sc(s));
}
/* x's n floats to half2 in a block's shared memory in the groups' order: half2 8 g + j = (x 16 g + j, x 16 g + 8 + j) */
__device__ __forceinline__ void nv4_x(const float *x, int n, __half2 *xs) {
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
        const int g = i >> 3, j = i & 7;
        xs[i] = __floats2half2_rn(x[16 * g + j], x[16 * g + 8 + j]);
    }
}
/* gate and up of slot blockIdx.y: x in half2 in shared memory (nv4_x), the hidden row out in half in the groups'
 * order (hh: slot k's I halves at k * I), which the down kernel reads where it is (L1) */
__global__ static void __launch_bounds__(256) moe_nv4_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, __half *__restrict__ hh, CcMoe p, const char *__restrict__ stg, size_t sslot) {
    COLI_PDL_WAIT();
    __shared__ __align__(16) __half2 xh[MOE_DIM_MAX / 2];
    const int k = (int)blockIdx.y, tid = (int)threadIdx.x, sub = tid >> 4, lg = tid & 15, feat = (int)blockIdx.x * 16 + sub;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    const int pc = stg ? ((const int *)stg)[k] : -1;   /* a host expert the staging holds (moe_bd_gu_k's) */
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    nv4_x(x + p.x_off, p.D, xh);
    __syncthreads();
    if (feat >= p.I) return;
    const int nu = p.D / 32;
    const size_t rb = (size_t)(p.D / 64) * 36;
    const unsigned char *rg = (const unsigned char *)ex.g + (size_t)feat * rb, *ru = (const unsigned char *)ex.u + (size_t)feat * rb;
    float ag = 0.f, au = 0.f;
#pragma unroll 2
    for (int u = lg; u < nu; u += 16) { ag += nv4_unit(rg, u, xh + u * 16); au += nv4_unit(ru, u, xh + u * 16); }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) { ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o); au += __shfl_xor_sync(0xFFFFFFFFu, au, o); }
    const float kg = moe_esc(tab, p, e).x;
    const int j = feat & 15;   /* feature 16 g + j: half 2 (8 g + j % 8) + j / 8 */
    if (lg == 0) hh[(size_t)k * p.I + 2 * ((feat & ~15) / 2 + (j & 7)) + (j >> 3)] = __float2half_rn(moe_glu(p, ag * kg, au * kg));
}
__global__ static void __launch_bounds__(256) moe_nv4_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        const __half2 *__restrict__ hh, float *__restrict__ hid, CcMoe p, const char *__restrict__ stg, size_t sslot) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y, tid = (int)threadIdx.x, sub = tid >> 4, lg = tid & 15, r0 = ((int)blockIdx.x * 16 + sub) * 2;
    const int e = ids[p.i_off + k];
    if (e < 0 || r0 >= p.D) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    const int pc = stg ? ((const int *)stg)[k] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    const __half2 *h = hh + (size_t)k * (p.I / 2);
    const int nu = p.I / 32;
    const size_t rb = (size_t)(p.I / 64) * 36;
    const unsigned char *d0 = (const unsigned char *)ex.d + (size_t)r0 * rb, *d1 = d0 + rb;
    const bool two = r0 + 1 < p.D;
    float y0 = 0.f, y1 = 0.f;
#pragma unroll 2
    for (int u = lg; u < nu; u += 16) { y0 += nv4_unit(d0, u, h + u * 16); if (two) y1 += nv4_unit(d1, u, h + u * 16); }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) { y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o); }
    if (lg == 0) {
        float *out = hid + (size_t)p.S * p.K * p.I + (size_t)k * p.D;
        out[r0] = y0;
        if (two) out[r0 + 1] = y1;
    }
}
/* COLI_CUDA_MOE_NV4 (on): a decode step's single row of NVFP4 experts on moe_nv4_gu_k / moe_nv4_dn_k, with SiTU-GLU
 * (CcMoe.act 1: its caps hold the hidden row to act_a * act_b, half's range); hid's gate and up part holds the
 * hidden rows in half (K * I / 2 floats) */
static int moe_nv4_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st,
                          const char *stg, size_t sslot) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_NV4"); on = !(e && *e == '0'); }
    const int td = p->fmt_d ? p->fmt_d : p->fmt;
    if (!on || p->fmt != 140 || td != 140 || p->S != 1 || p->act != 1 || p->planar || p->D % 64 || p->I % 64 ||
        p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX) return 0;
    __half *hh = reinterpret_cast<__half *>(hid);
    coli_launch(moe_nv4_gu_k, dim3((unsigned)(p->I / 16), (unsigned)p->K), 256, 0, st, tab, x, ids, hh, *p, stg, sslot);
    coli_launch(moe_nv4_dn_k, dim3((unsigned)((p->D + 31) / 32), (unsigned)p->K), 256, 0, st, tab, ids, (const __half2 *)hh, hid, *p, stg, sslot);
    return cuda_ok(cudaGetLastError(), "chain moe nvfp4 launch");
}
static int moe_bd_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st,
                         const uint4 *gxq = nullptr) {
    const bd_u32 *btab = bd_table(ctx);
    if (!btab || ((uintptr_t)(x + p->x_off) & 15) || p->x_row % 4) return 0;
    int ok = 0, tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    const char *stg = nullptr;
    size_t sslot = 0;
    if (ctx->moe_stage && p->S * p->K <= BD_STAGE_SLOTS) {   /* the step's host experts to the staging first */
        size_t gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
        size_t dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
        stg = ctx->moe_stage; sslot = ctx->moe_stage_slot;
        int sn = p->S * p->K < ctx->moe_stage_n ? p->S * p->K : ctx->moe_stage_n;
        if (sn < 1) sn = 1;
        coli_launch(bd_stage_k, dim3(48u, (unsigned)sn), 256, 0, st, tab, ids, *p, ctx->moe_stage, sslot, ctx->moe_stage_n, gub, dnb);
    }
    if (moe_nv4_launch(tab, x, ids, hid, p, st, stg, sslot)) return 1;
    switch (tg) {
#define BD_GU_CASE(t) case t: ok = moe_bd_gu_launch<t>(tab, x, ids, hid, p, btab, ctx->smem_optin, stg, sslot, st, gxq); break;
        BD_MOE_TYPES(BD_GU_CASE)
#undef BD_GU_CASE
        default: return 0;
    }
    if (!ok) return 0;
    switch (td) {
#define BD_DN_CASE(t) case t: ok = moe_bd_dn_launch<t>(tab, ids, hid, p, btab, ctx->smem_optin, stg, sslot, st); break;
        BD_MOE_TYPES(BD_DN_CASE)
#undef BD_DN_CASE
        default: return 0;
    }
    return ok && cuda_ok(cudaGetLastError(), "chain moe block launch");
}
static int moe_gv_ok(const CcMoe *p) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_GV"); on = !(e && *e == '0'); }
    return on && (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs % 32 == 0)) && p->K <= CC_ROUTE_KMAX &&
           moe_gv_smem(p->D) <= MOE_GV_SMEM && moe_gv_smem(p->I) <= MOE_GV_SMEM;
}

template<int FMT>
static int moe_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    size_t sg = ((size_t)p->D + (FMT == 8 ? 256 : 0)) * sizeof(float), sd = ((size_t)p->I + (FMT == 8 ? 256 : 0)) * sizeof(float);
    dim3 gg((unsigned)((p->I + MOE_ROWS - 1) / MOE_ROWS), (unsigned)(p->S * p->K)), gd((unsigned)((p->D + MOE_ROWS - 1) / MOE_ROWS), (unsigned)(p->S * p->K));
    coli_launch(moe_gu_k<FMT>, gg, 256, sg, st, tab, x, ids, hid, *p);
    coli_launch(moe_dn_k<FMT>, gd, 256, sd, st, tab, ids, hid, *p);
    return cuda_ok(cudaGetLastError(), "chain moe launch");
}
/* the staging a decode step's host experts go to (moe_bd_launch): stage NULL, none */
extern "C" int coli_cuda_moe_stage(int device, void *stage, size_t slot_bytes, int slots) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || (stage && (slots < 1 || slot_bytes % 16))) return 0;
    ctx->moe_stage = (char *)stage; ctx->moe_stage_slot = stage ? slot_bytes : 0;
    ctx->moe_stage_n = stage ? (slots < BD_STAGE_SLOTS ? slots : BD_STAGE_SLOTS) : 0;
    return 1;
}
/* coli_cuda_moe_async with gxq: x's rows already quantized (cuda_chain.h's cc_xq_row_bytes(D) a row, x's rows packed:
 * the chain's cc_router_route), which a decode step's GGUF experts' gate and up blocks copy instead of quantizing x each
 * (moe_bd_gu_k: the same codes, the same bits; 41.8 -> 41.0 us a layer of Qwen4's on an RTX PRO 4000) */
static int moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                     float *hid, float *y, const float *hy, const CcMoe *p, void *stream, const void *gxq);
extern "C" int coli_cuda_moe_xq_async(int device, const CcExpert *tab, const float *x, const void *gxq, const int *ids, const float *w,
                                      float *hid, float *y, const float *hy, const CcMoe *p, void *stream) {
    return moe_async(device, tab, x, ids, w, hid, y, hy, p, stream, gxq);
}
extern "C" int coli_cuda_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream) {
    return moe_async(device, tab, x, ids, w, hid, y, hy, p, stream, nullptr);
}
static int moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                     float *hid, float *y, const float *hy, const CcMoe *p, void *stream, const void *gxq) {
    if (fault_injected()) return 0;
    if (!tab || !ids || !hid || !p || p->S < 1 || p->K < 1 || p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->act < 0 || p->act > 2 ||
        (p->act == 2 && !(p->act_a > 0.f)) || p->esc_off < 0) return 0;
    const int LS = p->lay_S > 0 ? p->lay_S : p->S;   /* the rows hid's layout is for: a part 1's, its rows' sums' (CcMoe.lay_S) */
    /* SiTU-GLU and the scales outside the matrices (CcMoe.act 1, esc_off): a GGUF's experts (NVFP4 among them) and
     * int4 on the GEMV kernels and the f16 tiles of a prompt chunk's rows (hcg_epi_glu), the other formats a decode
     * step's only */
    const bool epi_rows = (p->act || p->esc_off) && LS > CC_MOE_FRAME_ROWS;
    if (epi_rows && p->fmt < 100 && p->fmt != 4) return 0;
    if (p->lay_S < 0 || p->lay_s0 < 0 || p->lay_s0 > LS - p->S || ((p->parts & 1) && (LS != p->S || p->lay_s0))) return 0;
    if (p->fmt >= 100) {   /* a GGUF's experts: a decode step's rows on the GEMV kernels, a prompt chunk's sorted through the f16 tiles */
        if (!moe_bd_ok(p) || p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX) return 0;
        DeviceContext *bc = find_ctx(device);
        if (!select_ctx(bc)) return 0;
        cudaStream_t bst = (cudaStream_t)stream;
        const bd_u32 *btab = bd_table(bc);
        static int tiles = -1;
        if (tiles < 0) { const char *e = getenv("COLI_CUDA_BD_TILES"); tiles = !(e && *e == '0'); }   /* 0: every row on the GEMV kernels */
        int brows = tiles && btab && LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && hcg_ok(bc) && p->D % HCG_BK == 0 && p->I % HCG_BK == 0 &&
                    (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0;
        MoeSort bm = moe_sort_of(hid, p);
        const uint4 *gq = gxq && p->x_off == 0 && p->x_row == p->D && p->D % 128 == 0 ? (const uint4 *)gxq : nullptr;
        if (p->parts & 1) moe_h16_mark(hid, 0);   /* nhm_moe marks it again where it writes f16 rows */
        if ((p->parts & 1) && (!x || !(brows ? moe_rows_bd_launch(bc, tab, x, ids, hid, bm, p, btab, bst) : moe_bd_launch(bc, tab, x, ids, hid, p, bst, gq))))
            return 0;
        if (p->parts & 2) {
            if (!w || !y || (p->h_off >= 0 && !hy)) return 0;
            dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
            if (brows) coli_launch(moe_rows_sum_k, g, 256, 0, bst, w, hid, hy, y, bm, *p, moe_h16_is(hid));
            else coli_launch(moe_sum_k, g, 256, 0, bst, tab, ids, w, hid, hy, y, *p);
            if (!cuda_ok(cudaGetLastError(), "chain moe sum launch")) return 0;
        }
        return 1;
    }
    if (p->fmt == 4 && (p->gs < 16 || p->gs % 16)) return 0;
    if (p->fmt != 1 && p->fmt != 2 && p->fmt != 4 && p->fmt != 8) return 0;
    if (p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX) return 0;   /* an input row in 48 KiB of shared memory, the fp8 table beside it */
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    /* a prompt chunk's rows through the tensor cores (sorted by expert), where the device and
     * the format have them; else, and for a decode step, the warp kernels per (row, slot) */
    /* f16 (sm_70 and later) where the widths are whole steps of 64, else TF32 (sm_80) */
    int f16 = LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && hcg_ok(ctx) && p->D % HCG_BK == 0 && p->I % HCG_BK == 0 &&
              (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs >= 16 && p->gs % 16 == 0)) &&
              (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0;
    int rows = f16 || (LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && tcg_ok(ctx) && p->D % TCG_BK == 0 && p->I % TCG_BK == 0 &&
               (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs >= TCG_BK && p->gs % TCG_BK == 0)) &&
               (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0);
    if (p->planar && !(f16 && p->fmt == 4 && p->gs == 64)) return 0;   /* planar entries: only the f16 GEMMs read them */
    if (epi_rows && !f16) return 0;   /* the epilogue is the f16 tiles' (TF32's has none) */
    MoeSort m = moe_sort_of(hid, p);
    if (p->parts & 1) {
        if (!x) return 0;
        int ok = rows ? (p->fmt == 1 ? moe_rows_launch<1>(tab, x, ids, hid, m, p, st, f16) : p->fmt == 2 ? moe_rows_launch<2>(tab, x, ids, hid, m, p, st, f16)
                                                     : moe_rows_launch<4>(tab, x, ids, hid, m, p, st, f16))
               : moe_gv_ok(p) ? (p->fmt == 1 ? moe_gv_launch<1>(tab, x, ids, hid, p, st) : p->fmt == 2 ? moe_gv_launch<2>(tab, x, ids, hid, p, st)
                                                : moe_gv_launch<4>(tab, x, ids, hid, p, st))
               : p->fmt == 1 ? moe_launch<1>(tab, x, ids, hid, p, st) : p->fmt == 2 ? moe_launch<2>(tab, x, ids, hid, p, st)
               : p->fmt == 4 ? moe_launch<4>(tab, x, ids, hid, p, st) : moe_launch<8>(tab, x, ids, hid, p, st);
        if (!ok) return 0;
    }
    if (p->parts & 2) {
        if (!w || !y || (p->h_off >= 0 && !hy)) return 0;
        dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
        if (rows) coli_launch(moe_rows_sum_k, g, 256, 0, st, w, hid, hy, y, m, *p, 0);
        else coli_launch(moe_sum_k, g, 256, 0, st, tab, ids, w, hid, hy, y, *p);
        if (!cuda_ok(cudaGetLastError(), "chain moe sum launch")) return 0;
    }
    return 1;
}

/* A prompt's rows of a layer's routed experts in one call, more than a chunk's: hid holds the gate's
 * and up's outputs of every slot and then down's for a slice of cols outputs (cc_moe_hid_floats with
 * cols for D), each slice's sums going into y before the next slice's down. Those of a GGUF's types
 * hcm_moe's f16 tiles take, parts 3, no host rows (h_off < 0), cols a multiple of 128; the sums
 * are moe_rows_sum_k's, so each row of y has the bits a call of all D outputs gives it. 1 done, -1 not
 * taken (another type, few rows: the caller's chunks), 0 a failure. */
extern "C" int coli_cuda_moe_cols_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                        float *hid, float *y, const CcMoe *p, int cols, void *stream) {
    if (fault_injected()) return 0;
    if (!tab || !x || !ids || !w || !hid || !y || !p || p->parts != 3 || p->h_off >= 0 || p->lay_S || p->lay_s0 || p->act || p->esc_off ||
        p->fmt < 100 || p->S <= CC_MOE_FRAME_ROWS || p->K < 1 || p->E < 1 || p->E > 4096 || cols < 128 || cols % 128 ||
        p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX || !moe_bd_ok(p))
        return -1;
    DeviceContext *bc = find_ctx(device);
    if (!select_ctx(bc)) return 0;
    const bd_u32 *btab = bd_table(bc);
    if (!btab || !hcg_ok(bc) || p->D % HCG_BK || p->I % HCG_BK || ((uintptr_t)(x + p->x_off) & 15) || p->x_row % 4 ||
        !hcm_moe_able(bc, p, btab)) return -1;
    CcMoe q = *p; q.D = cols < p->D ? cols : p->D;   /* the sort's integers after the slots' I and a slice's outputs */
    MoeSort m = moe_sort_of(hid, &q);
    /* No memory for the tiles' scratch is not a lost device: the sort wrote hid alone, which the caller's own calls
     * write again. A card full of experts refused the 40 MB a group of 1024 rows asks (the scratch held is a
     * chunk's), the chain called the device lost and the CPU read a 12564-token prompt (Qwen4-35B-A3B IQ3_XXS, 7.4
     * GiB free, every expert in the host pool, 512 rows a chunk: past 25 minutes against 10 s). */
    t_hcm_nomem = 0;
    const int r = moe_rows_bd_launch(bc, tab, x, ids, hid, m, p, btab, (cudaStream_t)stream, cols, w, y);
    if (!r && t_hcm_nomem) return -1;
    return r ? 1 : 0;
}

/* sm_89 Qwen3.6 native INT4-g64 experts and their INT8 and float projections.
 * The chain selects these entry points after identifying its model and device.
 * GGUF block formats and other chains use the general kernels above. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
namespace qwen36_cuda {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define Q36_MMA 1
#else
#define Q36_MMA 0
#endif
/* this namespace's f16 and int8 tiles (hcg_tile, hcg_quant_x_i8_k) have their bodies on sm_80 and later only (Q36_MMA):
 * below it a launch writes nothing and reports no error. hcg_ok takes sm_70 and sm_75 for the general kernels' tiles,
 * so a prompt chunk's rows there go to the general kernels (Turing and Volta: the prompt's products were never made) */
static int q36_hcg_ok(const DeviceContext *ctx) { return hcg_ok(ctx) && ctx->compute_major >= 8; }
#if Q36_MMA
__device__ __forceinline__ bd_u32 hcg_lop3_6a(bd_u32 a, bd_u32 b, bd_u32 c) {
    bd_u32 d;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
template<bool SCALE = true>
__device__ __forceinline__ bd_u32 hcg_nib4_h2(bd_u32 u, float sv, int hi) {
    float f0 = __fadd_rn(__uint_as_float(hcg_lop3_6a(u, hi ? 0x00000f00u : 0x0000000fu, hi ? 0x47000800u : 0x4b000008u)),
                         hi ? -32776.f : -8388616.f);
    float f1 = __fadd_rn(__uint_as_float(hcg_lop3_6a(u, hi ? 0x0000f000u : 0x000000f0u, hi ? 0x45008000u : 0x49000080u)),
                         hi ? -2056.f : -524296.f);
    if (SCALE) { f0 = __fmul_rn(f0, sv); f1 = __fmul_rn(f1, sv); }
    return bd_h2u(__float22half2_rn(make_float2(f0, f1)));
}
/* a thread's share of a step: row t >> 2 of the 64, inputs k0 + 16 (t & 3) .. + 15 */
__device__ __forceinline__ uint2 hcg_ldg_u2_l2(const void *p) {
#if Q36_MMA
    uint2 v;
    asm("ld.global.nc.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint2 *>(p);
#endif
}
__device__ __forceinline__ uint4 hcg_ldg_u4_l2(const void *p) {
#if Q36_MMA
    uint4 v;
    asm("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4 *>(p);
#endif
}
template<int WF> struct HcgW { int4 q; float sv; };
template<> struct HcgW<1> { uint4 q; };
/* planar: the row in expert_ffn.h's planar blocks (CcExpert.planar; int4 per 64 only): the
 * thread's 16 weights are 16 bytes of block k0 / 64, their low nibbles (kq < 32) or high */
template<int WF>
__device__ __forceinline__ void hcg_fetch_w(HcgW<WF> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                            int gs, int ng, int n, int N, int k0, int K, int planar) {
    int kq = (threadIdx.x & 3) * 16;
    if (n >= N) { r.q = make_int4(0, 0, 0, 0); r.sv = 0.f; return; }
    if (WF == 4 && planar) {
        r.q = *reinterpret_cast<const int4 *>(W + ((size_t)n * K + k0) / 2 + (kq & 31));
        r.sv = sc[(size_t)n * ng + (gs == 64 ? (k0 >> 6) : (k0 + kq) / gs)];
    } else {
        uint2 v = *reinterpret_cast<const uint2 *>(W + ((size_t)n * K + k0 + kq) / 2);
        r.q = make_int4((int)v.x, (int)v.y, 0, 0);
        r.sv = WF == 4 ? sc[(size_t)n * ng + (gs == 64 ? (k0 >> 6) : (k0 + kq) / gs)] : 1.f;
    }
}
template<int WF>
__device__ __forceinline__ void hcg_store_w(__half (*Ws)[HCG_LDH], const HcgW<WF> &r, int planar) {
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]);
    if (WF == 4 && planar) {   /* 16 bytes, a nibble each: v + 8 */
        __align__(16) __half v[16];
        const uint8_t *b = reinterpret_cast<const uint8_t *>(&r.q);
        int sh = kq < 32 ? 0 : 4;
        #pragma unroll
        for (int j = 0; j < 16; j++) v[j] = __float2half_rn((float)((int)((b[j] >> sh) & 15u) - 8) * r.sv);
        dst[0] = *reinterpret_cast<const uint4 *>(&v[0]); dst[1] = *reinterpret_cast<const uint4 *>(&v[8]);
    } else {
        bd_u32 x0 = (bd_u32)r.q.x, x1 = x0 >> 16, y0 = (bd_u32)r.q.y, y1 = y0 >> 16;
        dst[0] = make_uint4(hcg_nib4_h2<WF == 4>(x0, r.sv, 0), hcg_nib4_h2<WF == 4>(x0, r.sv, 1),
                            hcg_nib4_h2<WF == 4>(x1, r.sv, 0), hcg_nib4_h2<WF == 4>(x1, r.sv, 1));
        dst[1] = make_uint4(hcg_nib4_h2<WF == 4>(y0, r.sv, 0), hcg_nib4_h2<WF == 4>(y0, r.sv, 1),
                            hcg_nib4_h2<WF == 4>(y1, r.sv, 0), hcg_nib4_h2<WF == 4>(y1, r.sv, 1));
    }
}
template<>
__device__ __forceinline__ void hcg_fetch_w<1>(HcgW<1> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                               int gs, int ng, int n, int N, int k0, int K, int planar) {
    (void)sc; (void)gs; (void)ng; (void)planar;
    int kq = (threadIdx.x & 3) * 16;
    r.q = n < N ? hcg_ldg_u4_l2(W + (size_t)n * K + k0 + kq) : make_uint4(0u, 0u, 0u, 0u);
}
template<>
__device__ __forceinline__ void hcg_store_w<1>(__half (*Ws)[HCG_LDH], const HcgW<1> &r, int planar) {
    (void)planar;
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]);
    bd_u32 q0 = r.q.x ^ 0x80808080u, q1 = r.q.y ^ 0x80808080u, q2 = r.q.z ^ 0x80808080u, q3 = r.q.w ^ 0x80808080u;
    dst[0] = make_uint4(hcg_i8_h2(q0, 0x5150u), hcg_i8_h2(q0, 0x5352u), hcg_i8_h2(q1, 0x5150u), hcg_i8_h2(q1, 0x5352u));
    dst[1] = make_uint4(hcg_i8_h2(q2, 0x5150u), hcg_i8_h2(q2, 0x5352u), hcg_i8_h2(q3, 0x5150u), hcg_i8_h2(q3, 0x5352u));
}
template<int BM = 64, int NF = BM / 16>
__device__ __forceinline__ void hcg_fetch_x(float4 (&xr4)[NF], const float *__restrict__ X, int xld, const int *xr, int M, int k0) {
    int t = threadIdx.x, ty = t >> 4, kq = (t & 15) * 4;
    #pragma unroll
    for (int j = 0; j < NF; j++) {
        if (j * 16 >= M) break;
        int r = j * 16 + ty, row = xr ? xr[r < M ? r : 0] : r;
        xr4[j] = r < M ? *reinterpret_cast<const float4 *>(X + (size_t)row * xld + k0 + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}
__device__ __forceinline__ __half hcg_h(float f) { return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f)); }   /* a NaN stays one */
template<int BM = 64, int NF = BM / 16>
__device__ __forceinline__ void hcg_store_x(__half (*Xs)[HCG_LDH], const float4 (&xr4)[NF], int rlim = BM) {
    int t = threadIdx.x, ty = t >> 4, kq = (t & 15) * 4;
    #pragma unroll
    for (int j = 0; j < NF; j++) {
        if (j * 16 >= rlim) break;
        __align__(8) __half v[4] = {hcg_h(xr4[j].x), hcg_h(xr4[j].y), hcg_h(xr4[j].z), hcg_h(xr4[j].w)};
        *reinterpret_cast<uint2 *>(&Xs[j * 16 + ty][kq]) = *reinterpret_cast<const uint2 *>(v);
    }
}
template<int BM = 64, int NF = BM / 16, bool PACKED_HALF = false>
__device__ __forceinline__ void hcg_stage_x(__half (*Xs)[HCG_LDH], const float *__restrict__ X, int xld, const int *xr, int M, int k0) {
    int t = threadIdx.x, ty = t >> 4, kq = (t & 15) * 4;
    #pragma unroll
    for (int j = 0; j < NF; j++) {
        if (j * 16 >= M) break;
        int r = j * 16 + ty, row = xr ? xr[r < M ? r : 0] : r;
        if constexpr (PACKED_HALF) {
            const __half *src = reinterpret_cast<const __half *>(X) + (size_t)row * xld + k0 + kq;
            *reinterpret_cast<uint2 *>(&Xs[r][kq]) = r < M ? *reinterpret_cast<const uint2 *>(src) : make_uint2(0, 0);
        } else {
            float4 u = r < M ? *reinterpret_cast<const float4 *>(X + (size_t)row * xld + k0 + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
            __align__(8) __half v[4] = {hcg_h(u.x), hcg_h(u.y), hcg_h(u.z), hcg_h(u.w)};
            *reinterpret_cast<uint2 *>(&Xs[r][kq]) = *reinterpret_cast<const uint2 *>(v);
        }
    }
}
// The packed down tile covers consecutive sorted slots. Copy one aligned half8 per thread.
__device__ __forceinline__ void hcg_stage_down_async(__half (*Xs)[HCG_LDH], const float *X, int xld, int M, int k0) {
    static_assert((HCG_LDH * sizeof(__half)) % 16 == 0, "down tile row alignment");
    const int ty = threadIdx.x >> 3, kq = (threadIdx.x & 7) * 8;
    const __half *src = reinterpret_cast<const __half *>(X);
    #pragma unroll
    for (int group = 0; group < 64; group += 32) {
        if (group >= M) break;
        const int r = group + ty;
        const bool live = r < M;
        const __half *x = src + (size_t)(live ? r : 0) * xld + k0 + kq;
        unsigned dst = (unsigned)__cvta_generic_to_shared(&Xs[r][kq]);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                     "r"(dst), "l"(x), "r"(live ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void hcg_wait_down_async() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
/* WF 40: non-planar int4 with a scale per gs inputs (uint2 load, no runtime planar branch) */
template<> struct HcgW<40> { uint2 q; float sv; };
template<>
__device__ __forceinline__ void hcg_fetch_w<40>(HcgW<40> &r, const uint8_t *__restrict__ W, const float *__restrict__ sc,
                                                int gs, int ng, int n, int N, int k0, int K, int planar) {
    (void)planar;
    int kq = (threadIdx.x & 3) * 16;
    if (n >= N) { r.q = make_uint2(0u, 0u); r.sv = 0.f; return; }
    r.q = hcg_ldg_u2_l2(W + ((size_t)n * K + k0 + kq) / 2);
    r.sv = sc[(size_t)n * ng + (gs == 64 ? (k0 >> 6) : (k0 + kq) / gs)];
}
/* WF 40 gate+up (NW 2, gs 64): tid 0..1 load 32B of gate (uint4 each), tid 2..3 load 32B of up */
struct HcgW40Gu { uint4 q; float sv; };
__device__ __forceinline__ void hcg_fetch_w40_gu(HcgW40Gu &r, const uint8_t *w, const float *sc,
                                                 int ng, int n, int N, int k0, int K) {
    int sub = threadIdx.x & 1;
    if (n >= N) { r.q = make_uint4(0u, 0u, 0u, 0u); r.sv = 0.f; return; }
    r.q = hcg_ldg_u4_l2(w + ((size_t)n * K + k0) / 2 + sub * 16);
    r.sv = sc[(size_t)n * ng + (k0 >> 6)];
}
template<>
__device__ __forceinline__ void hcg_store_w<40>(__half (*Ws)[HCG_LDH], const HcgW<40> &r, int planar) {
    (void)planar;
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    bd_u32 x0 = r.q.x, x1 = x0 >> 16, y0 = r.q.y, y1 = y0 >> 16;
    uint4 *dst = reinterpret_cast<uint4 *>(&Ws[row][kq]);
    dst[0] = make_uint4(hcg_nib4_h2<true>(x0, r.sv, 0), hcg_nib4_h2<true>(x0, r.sv, 1),
                        hcg_nib4_h2<true>(x1, r.sv, 0), hcg_nib4_h2<true>(x1, r.sv, 1));
    dst[1] = make_uint4(hcg_nib4_h2<true>(y0, r.sv, 0), hcg_nib4_h2<true>(y0, r.sv, 1),
                        hcg_nib4_h2<true>(y1, r.sv, 0), hcg_nib4_h2<true>(y1, r.sv, 1));
}
#if Q36_MMA
#define HCG_LDI8 80   /* 64 + 16 bytes: 16B-aligned, 4-bank shift per row -> 0 bank conflicts in ldmatrix */
__device__ __forceinline__ bd_u32 hcg_f4_s8x4(float4 u, float inv_sx) {
    bd_u32 b0, b1, b2, b3;
    float x0 = u.x * inv_sx, x1 = u.y * inv_sx, x2 = u.z * inv_sx, x3 = u.w * inv_sx;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0) : "f"(x0));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1) : "f"(x1));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b2) : "f"(x2));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b3) : "f"(x3));
    bd_u32 p01 = __byte_perm(b0, b1, 0x1040u);
    bd_u32 p23 = __byte_perm(b2, b3, 0x1040u);
    return __byte_perm(p01, p23, 0x5410u);
}
template<int BM = TCG_BM>
__device__ __forceinline__ void hcg_stage_x_i8(int8_t (*Xs)[HCG_LDI8], float *sXs, const float *__restrict__ X, int xld, const int *xr, int M, int k0) {
    int ty = threadIdx.x >> 4, lane16 = threadIdx.x & 15, kq = lane16 * 4;
    #pragma unroll
    for (int r = ty; r < BM; r += 16) {
        if (r - ty >= M) break;
        int row = xr ? xr[r < M ? r : 0] : r;
        float4 u = r < M ? *reinterpret_cast<const float4 *>(X + (size_t)row * xld + k0 + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
        float amax = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_sx = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
        *reinterpret_cast<bd_u32 *>(&Xs[r][kq]) = hcg_f4_s8x4(u, inv_sx);
        if (lane16 == 0) sXs[r] = amax * (1.f / 127.f);
    }
}
template<int BM = TCG_BM>
__device__ __forceinline__ void hcg_store_x_i8(int8_t (*Xs)[HCG_LDI8], float *sXs, const float4 (&rx)[BM / 16], int rlim) {
    int ty = threadIdx.x >> 4, lane16 = threadIdx.x & 15, kq = lane16 * 4;
    #pragma unroll
    for (int i = 0; i < BM / 16; i++) {
        int r = ty + i * 16;
        if (BM > 16 && i * 16 >= rlim) break;
        float4 u = rx[i];
        float amax = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_sx = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
        *reinterpret_cast<bd_u32 *>(&Xs[r][kq]) = hcg_f4_s8x4(u, inv_sx);
        if (lane16 == 0) sXs[r] = amax * (1.f / 127.f);
    }
}
template<int BM = TCG_BM>
__device__ __forceinline__ void hcg_load_x_i8(int8_t (*Xs)[HCG_LDI8], float *sXs, const int8_t *__restrict__ xq,
                                              const float *__restrict__ xs, int xld, int M, int k0, const int *xr = nullptr) {
    int t = threadIdx.x, r = t >> 2, c16 = (t & 3) * 16;
    if (r < BM) {
        int row = xr ? xr[r < M ? r : 0] : r;
        size_t g_off = (size_t)row * (size_t)(xld >> 6) + (size_t)(k0 >> 6);
        *reinterpret_cast<uint4 *>(&Xs[r][c16]) = (r < M) ? *reinterpret_cast<const uint4 *>(xq + (g_off << 6) + c16) : make_uint4(0u, 0u, 0u, 0u);
        if ((t & 3) == 0)
            sXs[r] = (r < M) ? xs[g_off] : 0.f;
    }
}
template<int BM = TCG_BM>
__device__ __forceinline__ void hcg_fetch_x_i8_pre(uint4 &rxq, float &rxs, const int8_t *__restrict__ xq,
                                                   const float *__restrict__ xs, int xld, int M, int k0) {
    int t = threadIdx.x, r = t >> 2, c16 = (t & 3) * 16;
    rxq = (r < BM && r < M) ? *reinterpret_cast<const uint4 *>(xq + (size_t)r * xld + k0 + c16) : make_uint4(0u, 0u, 0u, 0u);
    rxs = (t < BM && t < M) ? xs[(size_t)t * (xld >> 6) + (k0 >> 6)] : 0.f;
}
template<int BM = TCG_BM>
__device__ __forceinline__ void hcg_store_x_i8_pre(int8_t (*Xs)[HCG_LDI8], float *sXs, const uint4 &rxq, float rxs) {
    int t = threadIdx.x, r = t >> 2, c16 = (t & 3) * 16;
    if (r < BM) *reinterpret_cast<uint4 *>(&Xs[r][c16]) = rxq;
    if (t < BM) sXs[t] = rxs;
}
__device__ __forceinline__ void hcg_store_w_i8(int8_t (*Ws)[HCG_LDI8], const HcgW<1> &r) {
    int t = threadIdx.x, row = t >> 2, kq = (t & 3) * 16;
    *reinterpret_cast<uint4 *>(&Ws[row][kq]) = r.q;
}
__device__ __forceinline__ void hcg_ld_x_i8(bd_u32 (&a)[4], const int8_t (*Xs)[HCG_LDI8], int r0, int k0) {
    int lane = threadIdx.x & 31;
    unsigned addr = (unsigned)__cvta_generic_to_shared(&Xs[r0 + (lane & 15)][k0 + ((lane >> 4) << 4)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void hcg_ld_w_i8(bd_u32 (&b)[4], const int8_t (*Ws)[HCG_LDI8], int c0, int k0) {
    int lane = threadIdx.x & 31;
    unsigned addr = (unsigned)__cvta_generic_to_shared(&Ws[c0 + (lane & 7) + ((lane >> 4) << 3)][k0 + (((lane >> 3) & 1) << 4)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}
__device__ __forceinline__ void hcg_mma_i8(int (&d)[4], const bd_u32 (&a)[4], bd_u32 b0, bd_u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/* 4 consecutive signed int4 nibbles (4*tid .. 4*tid+3) from 8B (qx, qy) -> signed int8x4 (-8..+7) */
__device__ __forceinline__ bd_u32 hcg_unpack_w4_s8(bd_u32 qx, bd_u32 qy, int tid) {
    bd_u32 u = __byte_perm(qx, qy, 0x10u + (bd_u32)tid * 0x22u);
    bd_u32 p = hcg_lop3_6a(__byte_perm(u, u >> 4, 0x5140u), 0x0f0f0f0fu, 0x08080808u);
    return (p + 0x78787878u) ^ 0x80808080u;
}
template<int NS, int NM_ACT, int NM>
__device__ __forceinline__ void hcg_mma_step_i8(float (&acc)[NS][NM][4], const int8_t (*Xs)[HCG_LDI8], const float *sXs, const HcgW<40> (&rw)[NS]) {
    int lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3, qbase = lane & ~3;
    #pragma unroll
    for (int w = 0; w < NS; w++) {
        float sv0 = __shfl_sync(0xffffffffu, rw[w].sv, 8 * tid);
        float sv1 = __shfl_sync(0xffffffffu, rw[w].sv, 8 * tid + 4);
        bd_u32 b0[2], b1[2];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int src0 = qbase | (2 * kk), src1 = src0 | 1;
            bd_u32 qx0 = __shfl_sync(0xffffffffu, (bd_u32)rw[w].q.x, src0);
            bd_u32 qy0 = __shfl_sync(0xffffffffu, (bd_u32)rw[w].q.y, src0);
            bd_u32 qx1 = __shfl_sync(0xffffffffu, (bd_u32)rw[w].q.x, src1);
            bd_u32 qy1 = __shfl_sync(0xffffffffu, (bd_u32)rw[w].q.y, src1);
            b0[kk] = hcg_unpack_w4_s8(qx0, qy0, tid);
            b1[kk] = hcg_unpack_w4_s8(qx1, qy1, tid);
        }
        #pragma unroll
        for (int m = 0; m < NM_ACT; m++) {
            int d[4] = {0, 0, 0, 0};
            bd_u32 a[4];
            hcg_ld_x_i8(a, Xs, m * 16, 0);
            hcg_mma_i8(d, a, b0[0], b1[0]);
            hcg_ld_x_i8(a, Xs, m * 16, 32);
            hcg_mma_i8(d, a, b0[1], b1[1]);
            float sx0 = sXs[m * 16 + gid], sx1 = sXs[m * 16 + gid + 8];
            /* explicit roundings: left to the compiler, some unrolled copies of m fused the update
             * (FFMA) and others did FMUL then FADD, so a row's sum depended on its place in the tile,
             * which the atomic sort changes at every run */
            acc[w][m][0] = __fmaf_rn((float)d[0], __fmul_rn(sx0, sv0), acc[w][m][0]);
            acc[w][m][1] = __fmaf_rn((float)d[1], __fmul_rn(sx0, sv1), acc[w][m][1]);
            acc[w][m][2] = __fmaf_rn((float)d[2], __fmul_rn(sx1, sv0), acc[w][m][2]);
            acc[w][m][3] = __fmaf_rn((float)d[3], __fmul_rn(sx1, sv1), acc[w][m][3]);
        }
    }
}
template<int NS, int NM_ACT, int NM>
__device__ __forceinline__ void hcg_mma_step40_gu_i8(float (&acc)[NS][NM][4], const int8_t (*Xs)[HCG_LDI8], const float *sXs, const HcgW40Gu &rw) {
    int lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3, qbase = lane & ~3;
    #pragma unroll
    for (int w = 0; w < NS; w++) {
        float sv0 = __shfl_sync(0xffffffffu, rw.sv, 8 * tid + 2 * w);
        float sv1 = __shfl_sync(0xffffffffu, rw.sv, 8 * tid + 4 + 2 * w);
        bd_u32 b0[2], b1[2];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int src = qbase | (w * 2 + kk);
            bd_u32 qx0 = __shfl_sync(0xffffffffu, rw.q.x, src), qy0 = __shfl_sync(0xffffffffu, rw.q.y, src);
            bd_u32 qx1 = __shfl_sync(0xffffffffu, rw.q.z, src), qy1 = __shfl_sync(0xffffffffu, rw.q.w, src);
            b0[kk] = hcg_unpack_w4_s8(qx0, qy0, tid);
            b1[kk] = hcg_unpack_w4_s8(qx1, qy1, tid);
        }
        #pragma unroll
        for (int m = 0; m < NM_ACT; m++) {
            int d[4] = {0, 0, 0, 0};
            bd_u32 a[4];
            hcg_ld_x_i8(a, Xs, m * 16, 0);
            hcg_mma_i8(d, a, b0[0], b1[0]);
            hcg_ld_x_i8(a, Xs, m * 16, 32);
            hcg_mma_i8(d, a, b0[1], b1[1]);
            float sx0 = sXs[m * 16 + gid], sx1 = sXs[m * 16 + gid + 8];
            /* explicit roundings, as in hcg_mma_step_i8 */
            acc[w][m][0] = __fmaf_rn((float)d[0], __fmul_rn(sx0, sv0), acc[w][m][0]);
            acc[w][m][1] = __fmaf_rn((float)d[1], __fmul_rn(sx0, sv1), acc[w][m][1]);
            acc[w][m][2] = __fmaf_rn((float)d[2], __fmul_rn(sx1, sv0), acc[w][m][2]);
            acc[w][m][3] = __fmaf_rn((float)d[3], __fmul_rn(sx1, sv1), acc[w][m][3]);
        }
    }
}
template<int NS, int NM, int DYN>
__device__ __forceinline__ void hcg_mma_dyn_i8(float (&acc)[NS][NM][4], const int8_t (*Xs)[HCG_LDI8], const float *sXs, const HcgW<40> (&rw)[NS], int M) {
    if (DYN && M <= 16) hcg_mma_step_i8<NS, 1, NM>(acc, Xs, sXs, rw);
    else if (DYN && M <= 32) hcg_mma_step_i8<NS, (NM < 2 ? NM : 2), NM>(acc, Xs, sXs, rw);
    else if (DYN && M <= 48) hcg_mma_step_i8<NS, (NM < 3 ? NM : 3), NM>(acc, Xs, sXs, rw);
    else hcg_mma_step_i8<NS, NM, NM>(acc, Xs, sXs, rw);
}
template<int NS, int NM, int DYN>
__device__ __forceinline__ void hcg_mma_dyn40_gu_i8(float (&acc)[NS][NM][4], const int8_t (*Xs)[HCG_LDI8], const float *sXs, const HcgW40Gu &rw, int M) {
    if (DYN && M <= 16) hcg_mma_step40_gu_i8<NS, 1, NM>(acc, Xs, sXs, rw);
    else if (DYN && M <= 32) hcg_mma_step40_gu_i8<NS, (NM < 2 ? NM : 2), NM>(acc, Xs, sXs, rw);
    else if (DYN && M <= 48) hcg_mma_step40_gu_i8<NS, (NM < 3 ? NM : 3), NM>(acc, Xs, sXs, rw);
    else hcg_mma_step40_gu_i8<NS, NM, NM>(acc, Xs, sXs, rw);
}
__device__ __forceinline__ void hcg_ld_x(bd_u32 (&a)[4], const __half (*Xs)[HCG_LDH], int r0, int k0) {
    int lane = threadIdx.x & 31;
    unsigned addr = (unsigned)__cvta_generic_to_shared(&Xs[r0 + (lane & 15)][k0 + ((lane & 16) >> 1)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void hcg_ld_w(bd_u32 (&b)[4], const __half (*Ws)[HCG_LDH], int c0, int k0) {
    int lane = threadIdx.x & 31;
    unsigned addr = (unsigned)__cvta_generic_to_shared(&Ws[c0 + ((lane & 16) >> 1) + (lane & 7)][k0 + (lane & 8)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}
__device__ __forceinline__ void hcg_mma(float (&d)[4], const bd_u32 (&a)[4], bd_u32 b0, bd_u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template<int WF>
__device__ __forceinline__ void hcg_b_frag(bd_u32 &b0, bd_u32 &b1, const HcgW<WF> &r, int kk, int pl, int gs) {
    int lane = threadIdx.x & 31, tid = lane & 3, src = (lane & ~3) | kk;
    if (WF == 4 && pl) {
        unsigned qx = __shfl_sync(0xffffffffu, (unsigned)r.q.x, src), qy = __shfl_sync(0xffffffffu, (unsigned)r.q.y, src);
        unsigned qz = __shfl_sync(0xffffffffu, (unsigned)r.q.z, src), qw = __shfl_sync(0xffffffffu, (unsigned)r.q.w, src);
        float sv = gs == 64 ? r.sv : __shfl_sync(0xffffffffu, r.sv, src);
        unsigned w0 = (tid < 2 ? qx : qy) >> (16 * (tid & 1)), w1 = (tid < 2 ? qz : qw) >> (16 * (tid & 1));
        int sh = kk < 2 ? 0 : 4;
        __half h0 = __float2half_rn((float)((int)((w0 >> sh) & 15u) - 8) * sv);
        __half h1 = __float2half_rn((float)((int)((w0 >> (8 + sh)) & 15u) - 8) * sv);
        __half h2 = __float2half_rn((float)((int)((w1 >> sh) & 15u) - 8) * sv);
        __half h3 = __float2half_rn((float)((int)((w1 >> (8 + sh)) & 15u) - 8) * sv);
        b0 = bd_h2u(__halves2half2(h0, h1)); b1 = bd_h2u(__halves2half2(h2, h3));
    } else {
        bd_u32 qx = __shfl_sync(0xffffffffu, (bd_u32)r.q.x, src), qy = __shfl_sync(0xffffffffu, (bd_u32)r.q.y, src);
        float sv = WF == 4 ? (gs == 64 ? r.sv : __shfl_sync(0xffffffffu, r.sv, src)) : 1.f;
        bd_u32 u = __byte_perm(qx, qy, 0x40u + (bd_u32)tid * 0x11u);
        b0 = hcg_nib4_h2<WF == 4>(u, sv, 0);
        b1 = hcg_nib4_h2<WF == 4>(u, sv, 1);
    }
}
template<>
__device__ __forceinline__ void hcg_b_frag<1>(bd_u32 &b0, bd_u32 &b1, const HcgW<1> &r, int kk, int pl, int gs) {
    (void)pl; (void)gs;
    int lane = threadIdx.x & 31, tid = lane & 3, src = (lane & ~3) | kk;
    bd_u32 qx = __shfl_sync(0xffffffffu, r.q.x, src), qy = __shfl_sync(0xffffffffu, r.q.y, src);
    bd_u32 qz = __shfl_sync(0xffffffffu, r.q.z, src), qw = __shfl_sync(0xffffffffu, r.q.w, src);
    bd_u32 w0 = (tid < 2 ? qx : qy) ^ 0x80808080u, w1 = (tid < 2 ? qz : qw) ^ 0x80808080u, sel = (tid & 1) ? 0x5352u : 0x5150u;
    b0 = hcg_i8_h2(w0, sel);
    b1 = hcg_i8_h2(w1, sel);
}
template<>
__device__ __forceinline__ void hcg_b_frag<40>(bd_u32 &b0, bd_u32 &b1, const HcgW<40> &r, int kk, int pl, int gs) {
    (void)pl;
    int lane = threadIdx.x & 31, tid = lane & 3, src = (lane & ~3) | kk;
    bd_u32 qx = __shfl_sync(0xffffffffu, r.q.x, src), qy = __shfl_sync(0xffffffffu, r.q.y, src);
    float sv = gs == 64 ? r.sv : __shfl_sync(0xffffffffu, r.sv, src);
    bd_u32 u = __byte_perm(qx, qy, 0x40u + (bd_u32)tid * 0x11u);
    b0 = hcg_nib4_h2<true>(u, sv, 0);
    b1 = hcg_nib4_h2<true>(u, sv, 1);
}
template<int WF, int NS, int NM_ACT, int NM>
__device__ __forceinline__ void hcg_mma_step(float (&acc)[NS][NM][4], const __half (*Xs)[HCG_LDH], const HcgW<WF> (&rw)[NS], int pl, int gs) {
    #pragma unroll
    for (int kk = 0; kk < HCG_BK / 16; kk++) {
        bd_u32 b0[NS], b1[NS], a[4];
        #pragma unroll
        for (int w = 0; w < NS; w++) hcg_b_frag<WF>(b0[w], b1[w], rw[w], kk, pl, gs);
        #pragma unroll
        for (int m = 0; m < NM_ACT; m++) {
            hcg_ld_x(a, Xs, m * 16, kk * 16);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_mma(acc[w][m], a, b0[w], b1[w]);
        }
    }
}
template<int NS, int NM_ACT, int NM>
__device__ __forceinline__ void hcg_mma_step40_gu(float (&acc)[NS][NM][4], const __half (*Xs)[HCG_LDH], const HcgW40Gu &rw) {
    int lane = threadIdx.x & 31, tid = lane & 3, qbase = lane & ~3;
    float sv[2] = {__shfl_sync(0xffffffffu, rw.sv, qbase), __shfl_sync(0xffffffffu, rw.sv, qbase | 2)};
    #pragma unroll
    for (int kk = 0; kk < HCG_BK / 16; kk++) {
        bd_u32 b0[NS], b1[NS], a[4];
        #pragma unroll
        for (int w = 0; w < NS; w++) {
            int src = qbase | (w * 2 + (kk >> 1));
            bd_u32 qx = __shfl_sync(0xffffffffu, (kk & 1) ? rw.q.z : rw.q.x, src);
            bd_u32 qy = __shfl_sync(0xffffffffu, (kk & 1) ? rw.q.w : rw.q.y, src);
            bd_u32 u = __byte_perm(qx, qy, 0x40u + (bd_u32)tid * 0x11u);
            b0[w] = hcg_nib4_h2<true>(u, sv[w], 0);
            b1[w] = hcg_nib4_h2<true>(u, sv[w], 1);
        }
        #pragma unroll
        for (int m = 0; m < NM_ACT; m++) {
            hcg_ld_x(a, Xs, m * 16, kk * 16);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_mma(acc[w][m], a, b0[w], b1[w]);
        }
    }
}
template<int WF, int NS, int NM, int DYN>
__device__ __forceinline__ void hcg_mma_dyn(float (&acc)[NS][NM][4], const __half (*Xs)[HCG_LDH], const HcgW<WF> (&rw)[NS], int M, int pl, int gs) {
    if (DYN && M <= 16) hcg_mma_step<WF, NS, 1, NM>(acc, Xs, rw, pl, gs);
    else if (DYN && M <= 32) hcg_mma_step<WF, NS, (NM < 2 ? NM : 2), NM>(acc, Xs, rw, pl, gs);
    else if (DYN && M <= 48) hcg_mma_step<WF, NS, (NM < 3 ? NM : 3), NM>(acc, Xs, rw, pl, gs);
    else if (DYN && NM > 4 && M <= 64) hcg_mma_step<WF, NS, (NM < 4 ? NM : 4), NM>(acc, Xs, rw, pl, gs);
    else if (DYN && NM > 5 && M <= 80) hcg_mma_step<WF, NS, (NM < 5 ? NM : 5), NM>(acc, Xs, rw, pl, gs);
    else if (DYN && NM > 6 && M <= 96) hcg_mma_step<WF, NS, (NM < 6 ? NM : 6), NM>(acc, Xs, rw, pl, gs);
    else if (DYN && NM > 7 && M <= 112) hcg_mma_step<WF, NS, (NM < 7 ? NM : 7), NM>(acc, Xs, rw, pl, gs);
    else hcg_mma_step<WF, NS, NM, NM>(acc, Xs, rw, pl, gs);
}
template<int NS, int NM, int DYN>
__device__ __forceinline__ void hcg_mma_dyn40_gu(float (&acc)[NS][NM][4], const __half (*Xs)[HCG_LDH], const HcgW40Gu &rw, int M) {
    if (DYN && M <= 16) hcg_mma_step40_gu<NS, 1, NM>(acc, Xs, rw);
    else if (DYN && M <= 32) hcg_mma_step40_gu<NS, (NM < 2 ? NM : 2), NM>(acc, Xs, rw);
    else if (DYN && M <= 48) hcg_mma_step40_gu<NS, (NM < 3 ? NM : 3), NM>(acc, Xs, rw);
    else if (DYN && NM > 4 && M <= 64) hcg_mma_step40_gu<NS, (NM < 4 ? NM : 4), NM>(acc, Xs, rw);
    else if (DYN && NM > 5 && M <= 80) hcg_mma_step40_gu<NS, (NM < 5 ? NM : 5), NM>(acc, Xs, rw);
    else if (DYN && NM > 6 && M <= 96) hcg_mma_step40_gu<NS, (NM < 6 ? NM : 6), NM>(acc, Xs, rw);
    else if (DYN && NM > 7 && M <= 112) hcg_mma_step40_gu<NS, (NM < 7 ? NM : 7), NM>(acc, Xs, rw);
    else hcg_mma_step40_gu<NS, NM, NM>(acc, Xs, rw);
}
#endif
#endif
template<int WF, int NW, int BM = TCG_BM, int BN2 = 0, int DYN = 1, int STG_X = 1, int MMA_1 = 1, int Q4_GU = 0, int ACCUM_Y = 0, int OUT_I8 = 0, bool PACK_HIDDEN = false, bool PACK_INPUT = false, bool ASYNC_DOWN = false>
__device__ __forceinline__ void hcg_tile(float *__restrict__ Y, int yld, const int *yr, const float *__restrict__ X, int xld, const int *xr,
                                         int M, const uint8_t *const *W, const float *const *sc, int gs, int N, int K, int n0,
                                         int planar = 0, const float *__restrict__ wr = nullptr, const float *__restrict__ xsp = nullptr) {
#if Q36_MMA
    using namespace nvcuda;
    constexpr int NS = BN2 ? 2 : NW, NM = BM / 16, NA = BM > 32 ? 2 : 1;
    constexpr int ER = BM < 32 ? BM : 32, CL = TCG_BN + 4;
    constexpr int STG = (BM + NS * TCG_BN) * HCG_LDH * 2, EPI = NS * ER * CL * 4;   /* bytes */
    // Column pairs start at even indices. The base and each row must also be float2-aligned.
    const bool y_al = ((uintptr_t)Y % alignof(float2)) == 0 && !(yld & 1);
    constexpr bool USE_MMA = Q36_MMA && ((WF == 1 && MMA_1 == 2) || WF == 4 || WF == 40);
    constexpr bool USE_MMA_I8_REGB = Q36_MMA && WF == 40 && MMA_1 == 5;
    constexpr bool USE_MMA_I8_PRE = Q36_MMA && WF == 1 && MMA_1 == 6 && !DYN;
    constexpr bool USE_MMA_I8 = Q36_MMA && WF == 1 && (MMA_1 == 4 || MMA_1 == 6) && !DYN;
    constexpr bool USE_MMA_WS = Q36_MMA && !USE_MMA && (USE_MMA_I8 || ((MMA_1 == 1 || MMA_1 == 3) && !DYN && (NW == 1 || BM >= 32)));
    constexpr int STG_I8 = (BM + NS * TCG_BN) * 80 + BM * 4;
    constexpr int SM_BYTES = USE_MMA_I8_REGB ? (2 * BM * (HCG_LDI8 + 4)) : (USE_MMA ? (2 * BM * HCG_LDH * 2) : (USE_MMA_I8 ? STG_I8 : (USE_MMA_WS ? STG : (STG > EPI ? STG : EPI))));
    __shared__ __align__(32) unsigned char sm[SM_BYTES];
    (void)wr; (void)xsp;
    if (USE_MMA) {
#if Q36_MMA
        __half (*Xs)[BM][HCG_LDH] = reinterpret_cast<__half (*)[BM][HCG_LDH]>(sm);
        int pl = planar, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
        float acc[NS][NM][4];
        #pragma unroll
        for (int w = 0; w < NS; w++) for (int m = 0; m < NM; m++) for (int i = 0; i < 4; i++) acc[w][m][i] = 0.f;
        int ng = (WF == 4 || WF == 40) ? (gs == 64 ? (K >> 6) : (K + gs - 1) / gs) : 1, n = n0 + (threadIdx.x >> 2);
        constexpr bool USE_GU4 = Q4_GU && WF == 40 && (NW == 2 || BN2);
        static_assert(!PACK_INPUT || (USE_GU4 && STG_X && NW == 2 && MMA_1 != 5 && !OUT_I8),
                      "packed MoE input requires the staged FP16 gate/up tile");
        static_assert(!ASYNC_DOWN || (USE_GU4 && NW == 1 && BN2 && BM == 64 && STG_X &&
                      MMA_1 != 5 && !ACCUM_Y && !OUT_I8 && PACK_HIDDEN && !PACK_INPUT),
                      "asynchronous down requires contiguous sorted FP16 input and FP32 output");
        if (USE_MMA_I8_REGB) {
            int8_t (*Xs8)[BM][HCG_LDI8] = reinterpret_cast<int8_t (*)[BM][HCG_LDI8]>(sm);
            float (*sXs)[BM] = reinterpret_cast<float (*)[BM]>(sm + 2 * BM * HCG_LDI8);
            const int8_t *xq_pre = reinterpret_cast<const int8_t *>(X);
            if (USE_GU4) {
                HcgW40Gu rw4;
                const uint8_t *my_w = BN2 ? W[0] : (((threadIdx.x >> 1) & 1) ? W[1] : W[0]);
                const float *my_sc = BN2 ? sc[0] : (((threadIdx.x >> 1) & 1) ? sc[1] : sc[0]);
                int my_n = n + (BN2 ? (((threadIdx.x >> 1) & 1) * TCG_BN) : 0);
                uint4 rxq = make_uint4(0u, 0u, 0u, 0u);
                float rxs = 0.f;
                if (!STG_X && NW == 1) {
                    hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, 0);
                    hcg_store_x_i8_pre<BM>(Xs8[0], sXs[0], rxq, rxs);
                } else {
                    hcg_load_x_i8<BM>(Xs8[0], sXs[0], xq_pre, xsp, xld, M, 0, xr);
                }
                hcg_fetch_w40_gu(rw4, my_w, my_sc, ng, my_n, N, 0, K);
                __syncthreads();
                for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                    bool next = k0 + HCG_BK < K;
                    HcgW40Gu nrw4;
                    if (!STG_X && next) {
                        if (NW == 1) hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, k0 + HCG_BK);
                        hcg_fetch_w40_gu(nrw4, my_w, my_sc, ng, my_n, N, k0 + HCG_BK, K);
                    }
                    hcg_mma_dyn40_gu_i8<NS, NM, DYN>(acc, Xs8[stg], sXs[stg], rw4, M);
                    if (next) {
                        if (!STG_X && NW == 1) hcg_store_x_i8_pre<BM>(Xs8[stg ^ 1], sXs[stg ^ 1], rxq, rxs);
                        else                   hcg_load_x_i8<BM>(Xs8[stg ^ 1], sXs[stg ^ 1], xq_pre, xsp, xld, M, k0 + HCG_BK, xr);
                        if (STG_X) hcg_fetch_w40_gu(rw4, my_w, my_sc, ng, my_n, N, k0 + HCG_BK, K);
                        else       rw4 = nrw4;
                        __syncthreads();
                    }
                }
            } else {
                HcgW<40> rw[NS];
                uint4 rxq = make_uint4(0u, 0u, 0u, 0u);
                float rxs = 0.f;
                if (!STG_X && NW == 1) {
                    hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, 0);
                    hcg_store_x_i8_pre<BM>(Xs8[0], sXs[0], rxq, rxs);
                } else {
                    hcg_load_x_i8<BM>(Xs8[0], sXs[0], xq_pre, xsp, xld, M, 0, xr);
                }
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_fetch_w<40>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
                __syncthreads();
                for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                    bool next = k0 + HCG_BK < K;
                    HcgW<40> nrw[NS];
                    if (!STG_X && next) {
                        if (NW == 1) hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, k0 + HCG_BK);
                        #pragma unroll
                        for (int w = 0; w < NS; w++) hcg_fetch_w<40>(nrw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                    }
                    hcg_mma_dyn_i8<NS, NM, DYN>(acc, Xs8[stg], sXs[stg], rw, M);
                    if (next) {
                        if (!STG_X && NW == 1) hcg_store_x_i8_pre<BM>(Xs8[stg ^ 1], sXs[stg ^ 1], rxq, rxs);
                        else                   hcg_load_x_i8<BM>(Xs8[stg ^ 1], sXs[stg ^ 1], xq_pre, xsp, xld, M, k0 + HCG_BK, xr);
                        if (STG_X) {
                            #pragma unroll
                            for (int w = 0; w < NS; w++) hcg_fetch_w<40>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                        } else {
                            #pragma unroll
                            for (int w = 0; w < NS; w++) rw[w] = nrw[w];
                        }
                        __syncthreads();
                    }
                }
            }
        } else if (USE_GU4) {
            HcgW40Gu rw4;
            const uint8_t *my_w = BN2 ? W[0] : (((threadIdx.x >> 1) & 1) ? W[1] : W[0]);
            const float *my_sc = BN2 ? sc[0] : (((threadIdx.x >> 1) & 1) ? sc[1] : sc[0]);
            int my_n = n + (BN2 ? (((threadIdx.x >> 1) & 1) * TCG_BN) : 0);
            if (STG_X) {
                if constexpr (ASYNC_DOWN) hcg_stage_down_async(Xs[0], X, xld, M, 0);
                else hcg_stage_x<BM, BM / 16, (PACK_INPUT || (PACK_HIDDEN && NW == 1))>(Xs[0], X, xld, xr, M, 0);
                hcg_fetch_w40_gu(rw4, my_w, my_sc, ng, my_n, N, 0, K);
                if constexpr (ASYNC_DOWN) hcg_wait_down_async();
                __syncthreads();
                for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                    bool next = k0 + HCG_BK < K;
                    if (BM < 128) {
                        HcgW40Gu nrw4;
                        if (next) {
                            if constexpr (ASYNC_DOWN) hcg_stage_down_async(Xs[stg ^ 1], X, xld, M, k0 + HCG_BK);
                            hcg_fetch_w40_gu(nrw4, my_w, my_sc, ng, my_n, N, k0 + HCG_BK, K);
                        }
                        hcg_mma_dyn40_gu<NS, NM, DYN>(acc, Xs[stg], rw4, M);
                        if (next) {
                            if constexpr (ASYNC_DOWN) hcg_wait_down_async();
                            else hcg_stage_x<BM, BM / 16, (PACK_INPUT || (PACK_HIDDEN && NW == 1))>(Xs[stg ^ 1], X, xld, xr, M, k0 + HCG_BK);
                            rw4 = nrw4;
                            __syncthreads();
                        }
                    } else {
                        hcg_mma_dyn40_gu<NS, NM, DYN>(acc, Xs[stg], rw4, M);
                        if (next) {
                            hcg_stage_x<BM, BM / 16, (PACK_INPUT || (PACK_HIDDEN && NW == 1))>(Xs[stg ^ 1], X, xld, xr, M, k0 + HCG_BK);
                            hcg_fetch_w40_gu(rw4, my_w, my_sc, ng, my_n, N, k0 + HCG_BK, K);
                            __syncthreads();
                        }
                    }
                }
            } else {
                float4 rx[NM];
                hcg_fetch_x<BM>(rx, X, xld, xr, M, 0);
                hcg_fetch_w40_gu(rw4, my_w, my_sc, ng, my_n, N, 0, K);
                hcg_store_x<BM>(Xs[0], rx, M);
                __syncthreads();
                for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                    bool next = k0 + HCG_BK < K;
                    HcgW40Gu nrw4;
                    if (next) {
                        hcg_fetch_x<BM>(rx, X, xld, xr, M, k0 + HCG_BK);
                        hcg_fetch_w40_gu(nrw4, my_w, my_sc, ng, my_n, N, k0 + HCG_BK, K);
                    }
                    hcg_mma_dyn40_gu<NS, NM, DYN>(acc, Xs[stg], rw4, M);
                    if (next) {
                        hcg_store_x<BM>(Xs[stg ^ 1], rx, M);
                        rw4 = nrw4;
                        __syncthreads();
                    }
                }
            }
        } else if (STG_X) {
            HcgW<WF> rw[NS];
            hcg_stage_x<BM>(Xs[0], X, xld, xr, M, 0);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
            __syncthreads();
            for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                bool next = k0 + HCG_BK < K;
                if (BM < 128) {
                    HcgW<WF> nrw[NS];
                    if (next) {
                        #pragma unroll
                        for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(nrw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                    }
                    hcg_mma_dyn<WF, NS, NM, DYN>(acc, Xs[stg], rw, M, pl, gs);
                    if (next) {
                        hcg_stage_x<BM>(Xs[stg ^ 1], X, xld, xr, M, k0 + HCG_BK);
                        #pragma unroll
                        for (int w = 0; w < NS; w++) rw[w] = nrw[w];
                        __syncthreads();
                    }
                } else {
                    hcg_mma_dyn<WF, NS, NM, DYN>(acc, Xs[stg], rw, M, pl, gs);
                    if (next) {
                        hcg_stage_x<BM>(Xs[stg ^ 1], X, xld, xr, M, k0 + HCG_BK);
                        #pragma unroll
                        for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                        __syncthreads();
                    }
                }
            }
        } else {
            HcgW<WF> rw[NS];
            float4 rx[NM];
            hcg_fetch_x<BM>(rx, X, xld, xr, M, 0);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
            hcg_store_x<BM>(Xs[0], rx, M);
            __syncthreads();
            for (int k0 = 0, stg = 0; k0 < K; k0 += HCG_BK, stg ^= 1) {
                bool next = k0 + HCG_BK < K;
                HcgW<WF> nrw[NS];
                if (next) {
                    hcg_fetch_x<BM>(rx, X, xld, xr, M, k0 + HCG_BK);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(nrw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                }
                hcg_mma_dyn<WF, NS, NM, DYN>(acc, Xs[stg], rw, M, pl, gs);
                if (next) {
                    hcg_store_x<BM>(Xs[stg ^ 1], rx, M);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) rw[w] = nrw[w];
                    __syncthreads();
                }
            }
        }
        int c0 = warp * 8 + tid * 2;
        if (OUT_I8) {
            float (*s_max)[8] = reinterpret_cast<float (*)[8]>(sm);
            __syncthreads();
            #pragma unroll
            for (int m = 0; m < NM; m++) {
                if (DYN && m > 0 && m * 16 >= M) break;
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int r = m * 16 + gid + p * 8, nn = n0 + c0;
                    float g0 = acc[0][m][2 * p], g1 = acc[0][m][2 * p + 1];
                    if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                    if (NW == 2) {
                        float u0 = acc[NS - 1][m][2 * p], u1 = acc[NS - 1][m][2 * p + 1];
                        if (WF != 4 && WF != 40) { u0 *= sc[NW - 1][nn]; u1 *= sc[NW - 1][nn + 1]; }
                        g0 = (g0 / (1.f + expf(-g0))) * u0;
                        g1 = (g1 / (1.f + expf(-g1))) * u1;
                    }
                    acc[0][m][2 * p] = g0;
                    acc[0][m][2 * p + 1] = g1;
                    float amax = fmaxf(fabsf(g0), fabsf(g1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (tid == 0) s_max[r][warp] = amax;
                }
            }
            __syncthreads();
            int8_t *xq_out = reinterpret_cast<int8_t *>(Y);
            float *xs_out = const_cast<float *>(wr);
            #pragma unroll
            for (int m = 0; m < NM; m++) {
                if (DYN && m > 0 && m * 16 >= M) break;
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int r = m * 16 + gid + p * 8;
                    float2 m2 = *reinterpret_cast<const float2 *>(&s_max[r][tid * 2]);
                    float rmax = fmaxf(m2.x, m2.y);
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                    if (r < M) {
                        int row = yr ? yr[r] : r;
                        size_t g_idx = (size_t)row * (size_t)(yld >> 6) + (size_t)(n0 >> 6);
                        if (warp == 0 && tid == 0) xs_out[g_idx] = rmax * (1.f / 127.f);
                        float inv_sx = rmax > 0.f ? __fdividef(127.f, rmax) : 0.f;
                        bd_u32 b0, b1;
                        float x0 = acc[0][m][2 * p] * inv_sx, x1 = acc[0][m][2 * p + 1] * inv_sx;
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0) : "f"(x0));
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1) : "f"(x1));
                        *reinterpret_cast<uint16_t *>(xq_out + (g_idx << 6) + c0) = (uint16_t)__byte_perm(b0, b1, 0x1040u);
                    }
                }
            }
            return;
        } else {
            #pragma unroll
            for (int m = 0; m < NM; m++) {
                if (DYN && m > 0 && m * 16 >= M) break;
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int r = m * 16 + gid + p * 8;
                    if (r >= M) continue;
                    float *yrp = Y + (size_t)(yr ? yr[r] : r) * yld;
                    if (ACCUM_Y) {
                        float w_slot = wr[r];
                        #pragma unroll
                        for (int w = 0; w < NS; w++) {
                            int nn = n0 + w * TCG_BN + c0;
                            #pragma unroll
                            for (int i = 0; i < 2; i++) if (nn + i < N) {
                                float g = acc[w][m][2 * p + i];
                                if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                atomicAdd(yrp + nn + i, g * w_slot);
                            }
                        }
                    } else if (BN2) {
                        #pragma unroll
                        for (int w = 0; w < NS; w++) {
                            int nn = n0 + w * TCG_BN + c0;
                            if (y_al && nn + 1 < N && WF < 100) {
                                float g0 = acc[w][m][2 * p], g1 = acc[w][m][2 * p + 1];
                                if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                                *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 2; i++) if (nn + i < N) {
                                    float g = acc[w][m][2 * p + i];
                                    if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                    yrp[nn + i] = g;
                                }
                            }
                        }
                    } else {
                        int nn = n0 + c0;
                        if (y_al && nn + 1 < N && WF < 100) {
                            float g0 = acc[0][m][2 * p], g1 = acc[0][m][2 * p + 1];
                            if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                            if (NW == 2) {
                                float u0 = acc[NS - 1][m][2 * p], u1 = acc[NS - 1][m][2 * p + 1];
                                if (WF != 4 && WF != 40) { u0 *= sc[NW - 1][nn]; u1 *= sc[NW - 1][nn + 1]; }
                                g0 = (g0 / (1.f + expf(-g0))) * u0;
                                g1 = (g1 / (1.f + expf(-g1))) * u1;
                            }
                            if constexpr (PACK_HIDDEN) {
                                __half *h = reinterpret_cast<__half *>(Y) + (size_t)yr[r] * yld + nn;
                                *reinterpret_cast<__half2 *>(h) = __halves2half2(hcg_h(g0), hcg_h(g1));
                            } else *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 2; i++) if (nn + i < N) {
                                float g = acc[0][m][2 * p + i];
                                if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                if (NW == 2) {
                                    float u = acc[NS - 1][m][2 * p + i];
                                    if (WF != 4 && WF != 40 && WF < 100) u *= sc[NW - 1][nn + i];
                                    g = (g / (1.f + expf(-g))) * u;
                                }
                                if constexpr (PACK_HIDDEN) reinterpret_cast<__half *>(Y)[(size_t)yr[r] * yld + nn + i] = hcg_h(g);
                                else yrp[nn + i] = g;
                            }
                        }
                    }
                }
            }
            return;
        }
#endif
    }
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[TCG_BN][HCG_LDH] = reinterpret_cast<__half (*)[TCG_BN][HCG_LDH]>(sm + BM * HCG_LDH * 2);
    int pl = planar;
    int warp = threadIdx.x >> 5, rt = warp & 3, ch = warp >> 2;
    int ng = (WF == 4 || WF == 40) ? (gs == 64 ? (K >> 6) : (K + gs - 1) / gs) : 1, n = n0 + (threadIdx.x >> 2);
    int rlim = !DYN || BM == 16 ? BM : (M <= 16 ? 16 : (BM == 32 || M <= 32 ? 32 : BM));
    int r0 = rlim == 16 ? 0 : (rlim == 32 ? (warp & 1) * 16 : rt * 16);
    int w0 = rlim == 16 ? (warp >> 2) : 0;
    int c0 = rlim == 16 ? (warp & 3) * 16 : (rlim == 32 ? (warp >> 1) * 16 : ch * 32);
    HcgW<WF> rw[NS]; float4 rx[BM / 16];
    if (USE_MMA_WS) {
#if Q36_MMA
        constexpr bool W2X4 = (MMA_1 == 1 || MMA_1 == 4 || MMA_1 == 6) && BM == 64 && BN2 == 1 && NW == 1 && !DYN;
        int r0w = (warp & 1) * 32, w0w = warp >> 2, c0w = ((warp >> 1) & 1) * 32;
        int lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
        float acc[NS][NA][2][4];
        #pragma unroll
        for (int w = 0; w < NS; w++) for (int j = 0; j < NA; j++) for (int s = 0; s < 2; s++) for (int i = 0; i < 4; i++) acc[w][j][s][i] = 0.f;
        if (USE_MMA_I8) {
            constexpr int W_OFF = USE_MMA_I8 ? BM * HCG_LDI8 : 0;
            constexpr int S_OFF = USE_MMA_I8 ? (BM + NS * TCG_BN) * HCG_LDI8 : 0;
            int8_t (*Xs8)[HCG_LDI8] = reinterpret_cast<int8_t (*)[HCG_LDI8]>(sm);
            int8_t (*Ws8)[TCG_BN][HCG_LDI8] = reinterpret_cast<int8_t (*)[TCG_BN][HCG_LDI8]>(sm + W_OFF);
            float *sXs = reinterpret_cast<float *>(sm + S_OFF);
            const int8_t *xq_pre = reinterpret_cast<const int8_t *>(X);
            HcgW<1> rw1[NS];
            uint4 rxq = make_uint4(0u, 0u, 0u, 0u);
            float rxs = 0.f;
            if (USE_MMA_I8_PRE) {
                if (STG_X) {
                    hcg_load_x_i8<BM>(Xs8, sXs, xq_pre, xsp, xld, M, 0);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_fetch_w<1>(rw1[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_store_w_i8(Ws8[w], rw1[w]);
                } else {
                    hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, 0);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_fetch_w<1>(rw1[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
                    hcg_store_x_i8_pre<BM>(Xs8, sXs, rxq, rxs);
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_store_w_i8(Ws8[w], rw1[w]);
                }
            } else if (STG_X) {
                hcg_stage_x_i8<BM>(Xs8, sXs, X, xld, xr, M, 0);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_fetch_w<1>(rw1[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_store_w_i8(Ws8[w], rw1[w]);
            } else {
                hcg_fetch_x<BM>(rx, X, xld, xr, M, 0);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_fetch_w<1>(rw1[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
                hcg_store_x_i8<BM>(Xs8, sXs, rx, M);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_store_w_i8(Ws8[w], rw1[w]);
            }
            __syncthreads();
            for (int k0 = 0; k0 < K; k0 += HCG_BK) {
                bool next = k0 + HCG_BK < K;
                if (next) {
                    if (USE_MMA_I8_PRE) {
                        if (!STG_X) hcg_fetch_x_i8_pre<BM>(rxq, rxs, xq_pre, xsp, xld, M, k0 + HCG_BK);
                    } else {
                        if (!STG_X) hcg_fetch_x<BM>(rx, X, xld, xr, M, k0 + HCG_BK);
                    }
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_fetch_w<1>(rw1[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
                }
                if (W2X4) {
                    if (r0w < M) {
                        #pragma unroll
                        for (int m = 0; m < NS; m++) {
                            float sx0 = sXs[r0w + m * 16 + gid], sx1 = sXs[r0w + m * 16 + gid + 8];
                            bd_u32 a0[4], a1[4];
                            hcg_ld_x_i8(a0, Xs8, r0w + m * 16, 0);
                            hcg_ld_x_i8(a1, Xs8, r0w + m * 16, 32);
                            #pragma unroll
                            for (int j = 0; j < NA; j++) {
                                bd_u32 b0[4], b1[4];
                                hcg_ld_w_i8(b0, Ws8[w0w], c0w + j * 16, 0);
                                hcg_ld_w_i8(b1, Ws8[w0w], c0w + j * 16, 32);
                                #pragma unroll
                                for (int s = 0; s < 2; s++) {
                                    int d[4] = {0, 0, 0, 0};
                                    hcg_mma_i8(d, a0, b0[2 * s], b0[2 * s + 1]);
                                    hcg_mma_i8(d, a1, b1[2 * s], b1[2 * s + 1]);
                                    acc[m][j][s][0] += (float)d[0] * sx0;
                                    acc[m][j][s][1] += (float)d[1] * sx0;
                                    acc[m][j][s][2] += (float)d[2] * sx1;
                                    acc[m][j][s][3] += (float)d[3] * sx1;
                                }
                            }
                        }
                    }
                } else if (r0 < M && (BN2 ? (w0 < NS) : (w0 == 0))) {
                    float sx0 = sXs[r0 + gid], sx1 = sXs[r0 + gid + 8];
                    bd_u32 a0[4], a1[4];
                    hcg_ld_x_i8(a0, Xs8, r0, 0);
                    hcg_ld_x_i8(a1, Xs8, r0, 32);
                    constexpr int NW_LOOP = (BM == 16 && BN2) ? 1 : NS;
                    #pragma unroll
                    for (int w = 0; w < NW_LOOP; w++) {
                        int ws = (BM == 16 && BN2) ? w0 : w;
                        #pragma unroll
                        for (int j = 0; j < NA; j++) {
                            bd_u32 b0[4], b1[4];
                            hcg_ld_w_i8(b0, Ws8[ws], c0 + j * 16, 0);
                            hcg_ld_w_i8(b1, Ws8[ws], c0 + j * 16, 32);
                            #pragma unroll
                            for (int s = 0; s < 2; s++) {
                                int d[4] = {0, 0, 0, 0};
                                hcg_mma_i8(d, a0, b0[2 * s], b0[2 * s + 1]);
                                hcg_mma_i8(d, a1, b1[2 * s], b1[2 * s + 1]);
                                acc[w][j][s][0] += (float)d[0] * sx0;
                                acc[w][j][s][1] += (float)d[1] * sx0;
                                acc[w][j][s][2] += (float)d[2] * sx1;
                                acc[w][j][s][3] += (float)d[3] * sx1;
                            }
                        }
                    }
                }
                __syncthreads();
                if (next) {
                    if (USE_MMA_I8_PRE) {
                        if (STG_X) hcg_load_x_i8<BM>(Xs8, sXs, xq_pre, xsp, xld, M, k0 + HCG_BK);
                        else hcg_store_x_i8_pre<BM>(Xs8, sXs, rxq, rxs);
                    } else {
                        if (STG_X) hcg_stage_x_i8<BM>(Xs8, sXs, X, xld, xr, M, k0 + HCG_BK);
                        else hcg_store_x_i8<BM>(Xs8, sXs, rx, M);
                    }
                    #pragma unroll
                    for (int w = 0; w < NS; w++) hcg_store_w_i8(Ws8[w], rw1[w]);
                    __syncthreads();
                }
            }
        } else {
        if (STG_X) {
            hcg_stage_x<BM>(Xs, X, xld, xr, M, 0);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_store_w<WF>(Ws[w], rw[w], pl);
        } else {
            hcg_fetch_x<BM>(rx, X, xld, xr, M, 0);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
            hcg_store_x<BM>(Xs, rx, M);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_store_w<WF>(Ws[w], rw[w], pl);
        }
        __syncthreads();
        for (int k0 = 0; k0 < K; k0 += HCG_BK) {
            bool next = k0 + HCG_BK < K;
            if (next) {
                if (!STG_X) hcg_fetch_x<BM>(rx, X, xld, xr, M, k0 + HCG_BK);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
            }
            if (W2X4) {
                if (r0w < M) {
                    #pragma unroll
                    for (int kk = 0; kk < HCG_BK / 16; kk++) {
                        bd_u32 a[4], b0[4], b1[4];
                        hcg_ld_x(a, Xs, r0w, kk * 16);
                        hcg_ld_w(b0, Ws[w0w], c0w, kk * 16);
                        hcg_ld_w(b1, Ws[w0w], c0w + 16, kk * 16);
                        hcg_mma(acc[0][0][0], a, b0[0], b0[1]);
                        hcg_mma(acc[0][0][1], a, b0[2], b0[3]);
                        hcg_mma(acc[0][1][0], a, b1[0], b1[1]);
                        hcg_mma(acc[0][1][1], a, b1[2], b1[3]);
                        hcg_ld_x(a, Xs, r0w + 16, kk * 16);
                        hcg_mma(acc[1][0][0], a, b0[0], b0[1]);
                        hcg_mma(acc[1][0][1], a, b0[2], b0[3]);
                        hcg_mma(acc[1][1][0], a, b1[0], b1[1]);
                        hcg_mma(acc[1][1][1], a, b1[2], b1[3]);
                    }
                }
            } else if (r0 < M && w0 < NS) {
                #pragma unroll
                for (int kk = 0; kk < HCG_BK / 16; kk++) {
                    bd_u32 a[4], b[4];
                    hcg_ld_x(a, Xs, r0, kk * 16);
                    hcg_ld_w(b, Ws[w0], c0, kk * 16);
                    hcg_mma(acc[0][0][0], a, b[0], b[1]);
                    hcg_mma(acc[0][0][1], a, b[2], b[3]);
                    if (NS == 2 && BM > 16) {
                        hcg_ld_w(b, Ws[1], c0, kk * 16);
                        hcg_mma(acc[1][0][0], a, b[0], b[1]);
                        hcg_mma(acc[1][0][1], a, b[2], b[3]);
                    }
                    if (BM > 32) {
                        #pragma unroll
                        for (int w = 0; w < NS; w++) {
                            hcg_ld_w(b, Ws[w], c0 + 16, kk * 16);
                            hcg_mma(acc[w][1][0], a, b[0], b[1]);
                            hcg_mma(acc[w][1][1], a, b[2], b[3]);
                        }
                    }
                }
            }
            __syncthreads();
            if (next) {
                if (STG_X) hcg_stage_x<BM>(Xs, X, xld, xr, M, k0 + HCG_BK);
                else hcg_store_x<BM>(Xs, rx, M);
                #pragma unroll
                for (int w = 0; w < NS; w++) hcg_store_w<WF>(Ws[w], rw[w], pl);
                __syncthreads();
            }
        }
        }
        if (W2X4) {
            if (r0w < M) {
                #pragma unroll
                for (int m = 0; m < NS; m++) {
                    #pragma unroll
                    for (int p = 0; p < 2; p++) {
                        int r = r0w + m * 16 + gid + p * 8;
                        if (r >= M) continue;
                        float *yrp = Y + (size_t)(yr ? yr[r] : r) * yld;
                        #pragma unroll
                        for (int j = 0; j < NA; j++) {
                            #pragma unroll
                            for (int s = 0; s < 2; s++) {
                                int nn = n0 + w0w * TCG_BN + c0w + j * 16 + s * 8 + tid * 2;
                                if (y_al && nn + 1 < N && WF < 100) {
                                    float g0 = acc[m][j][s][2 * p], g1 = acc[m][j][s][2 * p + 1];
                                    if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                                    *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 2; i++) if (nn + i < N) {
                                        float g = acc[m][j][s][2 * p + i];
                                        if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                        yrp[nn + i] = g;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if (r0 < M && (BN2 ? (w0 < NS) : (w0 == 0))) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                int r = r0 + gid + p * 8;
                if (r >= M) continue;
                float *yrp = Y + (size_t)(yr ? yr[r] : r) * yld;
                #pragma unroll
                for (int j = 0; j < NA; j++) {
                    #pragma unroll
                    for (int s = 0; s < 2; s++) {
                        int c = c0 + j * 16 + s * 8 + tid * 2;
                        if (BM == 16 && BN2) {
                            int nn = n0 + w0 * TCG_BN + c;
                            if (y_al && nn + 1 < N && WF < 100) {
                                float g0 = acc[0][0][s][2 * p], g1 = acc[0][0][s][2 * p + 1];
                                if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                                *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 2; i++) if (nn + i < N) {
                                    float g = acc[0][0][s][2 * p + i];
                                    if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                    yrp[nn + i] = g;
                                }
                            }
                        } else if (BN2) {
                            #pragma unroll
                            for (int w = 0; w < NS; w++) {
                                int nn = n0 + w * TCG_BN + c;
                                if (y_al && nn + 1 < N && WF < 100) {
                                    float g0 = acc[w][j][s][2 * p], g1 = acc[w][j][s][2 * p + 1];
                                    if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                                    *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 2; i++) if (nn + i < N) {
                                        float g = acc[w][j][s][2 * p + i];
                                        if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                        yrp[nn + i] = g;
                                    }
                                }
                            }
                        } else {
                            int nn = n0 + c;
                            if (y_al && nn + 1 < N && WF < 100) {
                                float g0 = acc[0][j][s][2 * p], g1 = acc[0][j][s][2 * p + 1];
                                if (WF != 4 && WF != 40) { g0 *= sc[0][nn]; g1 *= sc[0][nn + 1]; }
                                if (NW == 2) {
                                    float u0 = acc[NS - 1][j][s][2 * p], u1 = acc[NS - 1][j][s][2 * p + 1];
                                    if (WF != 4 && WF != 40) { u0 *= sc[NW - 1][nn]; u1 *= sc[NW - 1][nn + 1]; }
                                    g0 = (g0 / (1.f + expf(-g0))) * u0;
                                    g1 = (g1 / (1.f + expf(-g1))) * u1;
                                }
                                *reinterpret_cast<float2 *>(yrp + nn) = make_float2(g0, g1);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 2; i++) if (nn + i < N) {
                                    float g = acc[0][j][s][2 * p + i];
                                    if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn + i];
                                    if (NW == 2) {
                                        float u = acc[NS - 1][j][s][2 * p + i];
                                        if (WF != 4 && WF != 40 && WF < 100) u *= sc[NW - 1][nn + i];
                                        g = (g / (1.f + expf(-g))) * u;
                                    }
                                    yrp[nn + i] = g;
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
#endif
    } else {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NS][NA];
    #pragma unroll
    for (int w = 0; w < NS; w++) for (int j = 0; j < NA; j++) wmma::fill_fragment(acc[w][j], 0.f);
    hcg_fetch_x<BM>(rx, X, xld, xr, M, 0);
    #pragma unroll
    for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, 0, K, pl);
    hcg_store_x<BM>(Xs, rx, M);
    #pragma unroll
    for (int w = 0; w < NS; w++) hcg_store_w<WF>(Ws[w], rw[w], pl);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += HCG_BK) {
        bool next = k0 + HCG_BK < K;   /* block-uniform */
        if (next) {   /* in flight while the tensor cores work on this step */
            hcg_fetch_x<BM>(rx, X, xld, xr, M, k0 + HCG_BK);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_fetch_w<WF>(rw[w], W[BN2 ? 0 : w], sc[BN2 ? 0 : w], gs, ng, n + (BN2 ? w * TCG_BN : 0), N, k0 + HCG_BK, K, pl);
        }
        if (r0 < M && w0 < NS) {
            #pragma unroll
            for (int kk = 0; kk < HCG_BK / 16; kk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, &Xs[r0][kk * 16], HCG_LDH);
                wmma::load_matrix_sync(b, &Ws[w0][c0][kk * 16], HCG_LDH);
                wmma::mma_sync(acc[0][0], a, b, acc[0][0]);
                if (NS == 2 && BM > 16 && rlim > 16) {
                    wmma::load_matrix_sync(b, &Ws[1][c0][kk * 16], HCG_LDH);
                    wmma::mma_sync(acc[1][0], a, b, acc[1][0]);
                }
                if (BM > 32 && rlim > 32) {
                    #pragma unroll
                    for (int w = 0; w < NS; w++) {
                        wmma::load_matrix_sync(b, &Ws[w][c0 + 16][kk * 16], HCG_LDH);
                        wmma::mma_sync(acc[w][1], a, b, acc[w][1]);
                    }
                }
            }
        }
        __syncthreads();
        if (next) {
            hcg_store_x<BM>(Xs, rx, M);
            #pragma unroll
            for (int w = 0; w < NS; w++) hcg_store_w<WF>(Ws[w], rw[w], pl);
            __syncthreads();
        }
    }
    /* the fragments through shared memory (the staging, reused in halves of up to 32 rows) */
    float *Cs = reinterpret_cast<float *>(sm);   /* [NS][ER][TCG_BN + 4] */
    if (rlim == 16) {
        if (w0 < NS)
            wmma::store_matrix_sync(Cs + (size_t)w0 * ER * CL + c0, acc[0][0], CL, wmma::mem_row_major);
    } else if (rlim == 32) {
        #pragma unroll
        for (int w = 0; w < NS; w++)
            wmma::store_matrix_sync(Cs + (size_t)w * ER * CL + r0 * CL + c0, acc[w][0], CL, wmma::mem_row_major);
    } else if (rt < 2) {
        #pragma unroll
        for (int w = 0; w < NS; w++) for (int j = 0; j < NA; j++)
            wmma::store_matrix_sync(Cs + (size_t)w * ER * CL + r0 * CL + c0 + j * 16, acc[w][j], CL, wmma::mem_row_major);
    }
    __syncthreads();
    int m1 = M < ER ? M : ER;
    if (BN2) {
        for (int e = threadIdx.x; e < m1 * (2 * TCG_BN); e += 256) {
            int r = e / (2 * TCG_BN), c2 = e - r * (2 * TCG_BN), w = c2 >> 6, c = c2 & 63, nn = n0 + c2;
            if (nn >= N) continue;
            float g = Cs[(size_t)w * ER * CL + r * CL + c];
            if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn];
            Y[(size_t)(yr ? yr[r] : r) * yld + nn] = g;
        }
    } else {
        for (int e = threadIdx.x; e < m1 * TCG_BN; e += 256) {
            int r = e / TCG_BN, c = e - r * TCG_BN, nn = n0 + c;
            if (nn >= N) continue;
            float g = Cs[r * CL + c];
            if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn];   /* int8 and int4 rows: the codes went in exact, the row's scale here */
            if (NW == 2) {
                float u = Cs[ER * CL + r * CL + c];
                if (WF != 4 && WF != 40 && WF < 100) u *= sc[NW - 1][nn];
                g = (g / (1.f + expf(-g))) * u;
            }
            Y[(size_t)(yr ? yr[r] : r) * yld + nn] = g;
        }
    }
    if (BM > 32 && M > 32) {
        __syncthreads();
        if (rt >= 2 && rt * 16 < M) {
            #pragma unroll
            for (int w = 0; w < NS; w++) for (int j = 0; j < NA; j++)
                wmma::store_matrix_sync(Cs + (size_t)w * ER * CL + ((rt - 2) * 16) * CL + c0 + j * 16, acc[w][j], CL, wmma::mem_row_major);
        }
        __syncthreads();
        int m2 = M - 32;
        if (BN2) {
            for (int e = threadIdx.x; e < m2 * (2 * TCG_BN); e += 256) {
                int r = e / (2 * TCG_BN), c2 = e - r * (2 * TCG_BN), w = c2 >> 6, c = c2 & 63, nn = n0 + c2;
                if (nn >= N) continue;
                float g = Cs[(size_t)w * ER * CL + r * CL + c];
                if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn];
                Y[(size_t)(yr ? yr[32 + r] : (32 + r)) * yld + nn] = g;
            }
        } else {
            for (int e = threadIdx.x; e < m2 * TCG_BN; e += 256) {
                int r = e / TCG_BN, c = e - r * TCG_BN, nn = n0 + c;
                if (nn >= N) continue;
                float g = Cs[r * CL + c];
                if (WF != 4 && WF != 40 && WF < 100) g *= sc[0][nn];
                if (NW == 2) {
                    float u = Cs[ER * CL + r * CL + c];
                    if (WF != 4 && WF != 40 && WF < 100) u *= sc[NW - 1][nn];
                    g = (g / (1.f + expf(-g))) * u;
                }
                Y[(size_t)(yr ? yr[32 + r] : (32 + r)) * yld + nn] = g;
            }
        }
    }
    }
#else
    (void)Y; (void)yld; (void)yr; (void)X; (void)xld; (void)xr; (void)M; (void)W; (void)sc; (void)gs; (void)N; (void)K; (void)n0; (void)planar; (void)wr; (void)xsp;
#endif
}
__global__ static void __launch_bounds__(256) hcg_quant_x_i8_k(int8_t *__restrict__ xq, float *__restrict__ xs,
                                                               const float *__restrict__ x, int total_groups) {
#if Q36_MMA
    int gid = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
    if (gid >= total_groups) return;
    int lane16 = threadIdx.x & 15;
    float4 v = reinterpret_cast<const float4 *>(x)[(size_t)gid * 16 + lane16];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (lane16 == 0) xs[gid] = amax * (1.f / 127.f);
    float inv_sx = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
    reinterpret_cast<bd_u32 *>(xq)[(size_t)gid * 16 + lane16] = hcg_f4_s8x4(v, inv_sx);
#else
    (void)xq; (void)xs; (void)x; (void)total_groups;
#endif
}
static inline int qx_cache_on(const DeviceContext *ctx) {
    static int setting = -2; /* unread */
    if (setting == -2 || getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")) {
        const char *e = getenv("COLI_CUDA_QX_CACHE");
        setting = e ? *e != '0' : -1;
    }
    return setting >= 0 ? setting : (ctx->kernel_mask & Q36_ACTIVATION_CACHE) != 0;
}
static void qx_invalidate(DeviceContext *ctx, const float *y_dev, size_t n_floats) {
    if (!ctx) return;
    if (!y_dev || !n_floats || hcg_half_active(ctx).load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(hcg_half_mutex(ctx));
        HcgHalfCache &half = ctx->qx_half;
        if (!y_dev || !n_floats) {
            half.epoch++;
            half.source = nullptr;
            hcg_half_active(ctx).store(0, std::memory_order_release);
        } else if (half.source) {
            const uintptr_t dst = (uintptr_t)y_dev, src = (uintptr_t)half.source;
            if (dst < src + half.source_floats * sizeof(float) && src < dst + n_floats * sizeof(float)) {
                half.source = nullptr;
                hcg_half_active(ctx).store(0, std::memory_order_release);
            }
        }
    }
    if (!y_dev || !n_floats) {
        ctx->qx_epoch++;
        return;
    }
    uintptr_t y0 = (uintptr_t)y_dev, y1 = y0 + n_floats * sizeof(float);
    for (int s = 0; s < 2; s++) {
        if (ctx->qx_src[s] && ctx->qx_slot_epoch[s] == ctx->qx_epoch) {
            uintptr_t x0 = (uintptr_t)ctx->qx_src[s];
            uintptr_t x1 = x0 + (size_t)ctx->qx_S[s] * ctx->qx_I[s] * sizeof(float);
            if (y0 < x1 && x0 < y1) ctx->qx_src[s] = nullptr;
        }
    }
}
extern "C" void coli_cuda_qx_invalidate(int device, const float *y_dev, size_t n_floats) {
    qx_invalidate(find_ctx(device), y_dev, n_floats);
}
static int hcg_alloc_qx_i8(DeviceContext *ctx, int S, int I, int slot) {
    size_t qb = (size_t)S * I, sb = ((size_t)S * (I >> 6)) * sizeof(float);
    size_t qmin = qb > (16u << 20) ? qb : (16u << 20);
    size_t smin = sb > (1u << 20) ? sb : (1u << 20);
    ctx->qx_src[slot] = nullptr;
    if (ctx->qx_slot_cap[slot] < qmin &&
        !release_activation_storage(ctx->qx_slot[slot], ctx->qx_slot_cap[slot])) return 0;
    if (ctx->qscale_slot_cap[slot] < smin &&
        !release_activation_storage(ctx->qscale_slot[slot], ctx->qscale_slot_cap[slot])) return 0;
    if (!reserve_bytes((void **)&ctx->qx_slot[slot], &ctx->qx_slot_cap[slot], qmin) ||
        !reserve(&ctx->qscale_slot[slot], &ctx->qscale_slot_cap[slot], smin)) return 0;
    return 1;
}
static int hcg_quant_x_i8(DeviceContext *ctx, const float *x, int S, int I, cudaStream_t st, int slot = -1, const void *w_tag = nullptr) {
    if (slot < 0) slot = (I == 2048) ? 0 : 1;
    const bool cache = qx_cache_on(ctx) && w_tag != nullptr;
    if (cache && ctx->qx_epoch > 0 &&
        ctx->qx_slot_epoch[slot] == ctx->qx_epoch &&
        ctx->qx_src[slot] == x && ctx->qx_S[slot] == S && ctx->qx_I[slot] == I &&
        (ctx->qx_last_w[slot] != w_tag || ctx->qx_only_i8[slot])) {
        ctx->qx_last_w[slot] = w_tag;
        return 1;
    }
    if (!hcg_alloc_qx_i8(ctx, S, I, slot)) return 0;
    int ng_tot = S * (I >> 6);
    hcg_quant_x_i8_k<<<(unsigned)((ng_tot + 15) / 16), 256, 0, st>>>(reinterpret_cast<int8_t *>(ctx->qx_slot[slot]), ctx->qscale_slot[slot], x, ng_tot);
    if (!cache) return 1;
    if (ctx->qx_epoch == 0) ctx->qx_epoch = 1;
    ctx->qx_src[slot] = x;
    ctx->qx_S[slot] = S;
    ctx->qx_I[slot] = I;
    ctx->qx_last_w[slot] = w_tag;
    ctx->qx_slot_epoch[slot] = ctx->qx_epoch;
    ctx->qx_only_i8[slot] = 0;
    return 1;
}
template<int WF, int BM = TCG_BM, int BN2 = 0, int STG_X = (WF < 100 && BN2 ? 1 : 0), int MMA_1 = 1, int LB = (WF >= 100 ? 2 : 3)>
__global__ static void __launch_bounds__(256, LB) hcg_dense_k(float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ w,
                                                          const float *__restrict__ sc, int gs, int S, int I, int O, const float *__restrict__ xs = nullptr) {
    int m0 = blockIdx.y * BM, M = S - m0 < BM ? S - m0 : BM;
    const uint8_t *W[1] = {w}; const float *Sc[1] = {sc};
    const float *xp = MMA_1 == 6 ? reinterpret_cast<const float *>(reinterpret_cast<const int8_t *>(x) + (size_t)m0 * I) : (x + (size_t)m0 * I);
    const float *xsp = MMA_1 == 6 ? (xs + (size_t)m0 * (I >> 6)) : nullptr;
    hcg_tile<WF, 1, BM, BN2, 0, STG_X, MMA_1>(y + (size_t)m0 * O, O, nullptr, xp, I, nullptr, M, W, Sc, gs, O, I, blockIdx.x * (BN2 ? 2 * TCG_BN : TCG_BN), 0, nullptr, xsp);
}
static inline int dense_i8_on(const DeviceContext *ctx) {
    static int setting = -2; /* unread */
    if (setting == -2 || getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")) {
        const char *e = getenv("COLI_CUDA_DENSE_I8");
        if (e) setting = *e != '0';
        else setting = getenv("COLI_CUDA_CHAIN_TEST") && !getenv("COLI_CUDA_CHAIN_BENCH") ? 0 : -1;
    }
    return setting >= 0 ? setting : (ctx->kernel_mask & Q36_ACTIVATION_CACHE) != 0;
}
extern "C" int coli_cuda_qx_prepare(int device, const float *y_dev, int S, int I, int8_t **xq_out, float **xs_out, int s0 = 0, int only_i8 = 0) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !ctx->qwen36_active || !y_dev || !xq_out || !xs_out || S < 1 || I < 1 || s0 < 0 || !qx_cache_on(ctx) || !dense_i8_on(ctx) || !q36_hcg_ok(ctx) ||
        (s0 + S < 64 && getenv("COLI_CUDA_CHAIN_BENCH") == nullptr && getenv("COLI_CUDA_CHAIN_TEST") == nullptr) ||
        (I & 63) != 0) return 0;
    int slot = (I == 2048) ? 0 : 1;
    const float *prev_src = ctx->qx_src[slot];
    int prev_S = ctx->qx_S[slot], prev_I = ctx->qx_I[slot];
    uint64_t prev_ep = ctx->qx_slot_epoch[slot];
    if (s0 > 0 && (prev_src != y_dev || prev_S != s0 || prev_I != I || prev_ep != ctx->qx_epoch ||
        (size_t)(s0 + S) * I > ctx->qx_slot_cap[slot] ||
        (size_t)(s0 + S) * (I >> 6) * sizeof(float) > ctx->qscale_slot_cap[slot])) return 0;
    if (!select_ctx(ctx) || !hcg_alloc_qx_i8(ctx, s0 + S, I, slot)) return 0;
    if (ctx->qx_epoch == 0) ctx->qx_epoch = 1;
    ctx->qx_src[slot] = y_dev;
    ctx->qx_S[slot] = s0 + S;
    ctx->qx_I[slot] = I;
    ctx->qx_last_w[slot] = y_dev;
    ctx->qx_slot_epoch[slot] = ctx->qx_epoch;
    ctx->qx_only_i8[slot] = only_i8;
    *xq_out = reinterpret_cast<int8_t *>(ctx->qx_slot[slot]);
    *xs_out = ctx->qscale_slot[slot];
    return 1;
}
/* Only the chain can attest adjacent operations on the same device buffer. Keep one allocation
 * on its owning stream. The caller holds the cache mutex through enqueueing its consumer. */
static const void *hcg_half_input(HcgHalfCache &half, std::atomic<int> &active, const float *x, int S, int I, cudaStream_t st, uint64_t seq) {
    if (half.owner && half.owner != st) return nullptr;
    constexpr size_t max_bytes = 32u << 20;
    const size_t n = (size_t)S * I;
    if (n > max_bytes / sizeof(__half)) {
        half.source = nullptr;
        active.store(0, std::memory_order_relaxed);
        return nullptr;
    }
    if (half.source == x && half.rows == S && half.columns == I && half.source_epoch == half.epoch &&
        half.seq + 1 == seq) {
        half.seq = seq;
        return half.storage;
    }
    half.source = nullptr;
    active.store(0, std::memory_order_relaxed);
    const size_t bytes = n * sizeof(__half);
    if (half.capacity < bytes) {
        if (half.storage && cudaFree(half.storage) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        half.storage = nullptr;
        half.capacity = 0;
        if (cudaMalloc(&half.storage, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        half.capacity = bytes;
    }
    half.owner = st;
    const long long n4 = (long long)(n / 4);
    coli_launch(hcm_half_k, (unsigned)((n4 + 255) / 256), 256, 0, st,
                reinterpret_cast<const float4 *>(x), static_cast<uint2 *>(half.storage), n4);
    if (cudaGetLastError() != cudaSuccess) return nullptr;
    half.source = x;
    half.source_floats = n;
    half.rows = S;
    half.columns = I;
    half.source_epoch = half.epoch;
    half.seq = seq;
    active.store(1, std::memory_order_release);
    return half.storage;
}

template<int WF>
static bool hcg_dense_launch(DeviceContext *ctx, float *y, const float *x, const uint8_t *w, const float *sc, int gs, int S, int I, int O,
                             cudaStream_t st, uint64_t seq) {
    (void)ctx;
    constexpr int WNP = WF == 4 ? 40 : WF;
    int bm = S <= 16 ? 16 : (S <= 64 ? (O <= 2048 ? 16 : (O <= 4096 ? 32 : 64)) : (S <= 512 && O <= 256 ? 32 : 64));
    int bn2 = (S >= 256 && O >= (S <= 512 ? 512 : 128)) ? 1 : 0;   /* MMA_1=6 uses all 8 warps across 64 cols; keep bn2=0 for small tiles */
    int mode = 0;
    const char *ev = getenv("COLI_CUDA_DENSE_BM");
    if (ev && *ev) {
        int v = atoi(ev);
        mode = v;
        if (v == 16 || v == 32 || v == 64) { bm = v; bn2 = 0; }
        else if (v == 116 || v == 132 || v == 164) { bm = v - 100; bn2 = 1; }
        else if (v == 607) {
            bm = S <= 16 ? 16 : (S <= 64 ? (O <= 512 ? 16 : 32) : 64);
            bn2 = ((S >= 256 || bm == 16) && O >= 128) ? 1 : 0;
            mode = 605;
        }
    }
    int bn = bn2 ? 2 * TCG_BN : TCG_BN;
    dim3 g((unsigned)((O + bn - 1) / bn), (unsigned)((S + bm - 1) / bm));
    auto launch_ordered_split_k = [&]() {
        dim3 grid((unsigned)((O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        HcgPart h = hcg_part(ctx, y, (long long)grid.x * grid.y, 2, S, I, O, WF != 4 || 256 % gs == 0, st);
        if (h.ns == 1) return false;
        grid.z = (unsigned)h.ns;
        coli_launch(::hcg_dense_k<WF>, grid, 256, 0, st, h.yp, x, w, sc, gs, S, I, O, h.kc);
        hcg_part_sum(h, y, S, O, st);
        return true;
    };
    const bool dense_auto_i8 = WNP == 1 && mode == 0 &&
        (S >= 64 || getenv("COLI_CUDA_CHAIN_BENCH") || getenv("COLI_CUDA_CHAIN_TEST")) &&
        dense_i8_on(ctx) && ((I >= 512 && O >= 512) || (I >= 2048 && O >= 256));
    const int slot = I == 2048 ? 0 : 1;
    /* An INT8-only cache entry has no FP32 input available to pack. */
    const bool only_i8 = ctx->qx_only_i8[slot] && ctx->qx_slot_epoch[slot] == ctx->qx_epoch &&
        ctx->qx_src[slot] == x && ctx->qx_S[slot] == S && ctx->qx_I[slot] == I;
    if (dense_auto_i8 && (ctx->kernel_mask & Q36_ACTIVATION_CACHE) && !only_i8 && !use_dense_i8_schedule(ctx)) {
        dim3 grid((unsigned)((O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        HcgPart h = hcg_part(ctx, y, (long long)grid.x * grid.y, 2, S, I, O, 1, st);
        grid.z = (unsigned)h.ns;
        std::unique_lock<std::mutex> lock(hcg_half_mutex(ctx), std::defer_lock);
        const void *xh = nullptr;
        if (seq && st && qx_cache_on(ctx)) {
            lock.lock();
            xh = hcg_half_input(ctx->qx_half, hcg_half_active(ctx), x, S, I, st, seq);
        }
        if (xh)
            coli_launch(::hcg_dense_k<1, true>, grid, 256, 0, st, h.yp, xh, w, sc, gs, S, I, O, h.kc);
        else
            coli_launch(::hcg_dense_k<1>, grid, 256, 0, st, h.yp, x, w, sc, gs, S, I, O, h.kc);
        hcg_part_sum(h, y, S, O, st);
        return true;
    }
    if (mode == 200) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 0, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 0, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 0, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 0, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 0, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 0, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 300) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 2, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 2, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 2, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 302) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 1, 2, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 400) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 3, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 3, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 3, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 3, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 3, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 3, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 500) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 501) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 502) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 1, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 1, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 1, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 600) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 0, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if (mode == 602) {
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 1, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
            else hcg_dense_k<WNP, 64, 0, 1, 4, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        }
    } else if ((mode == 605 || dense_auto_i8) && WNP == 1 && hcg_quant_x_i8(ctx, x, S, I, st, slot, w)) {
        const float *xq = reinterpret_cast<const float *>(ctx->qx_slot[slot]), *xs = ctx->qscale_slot[slot];
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else hcg_dense_k<WNP, 64, 1, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else hcg_dense_k<WNP, 64, 0, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
        }
    } else if (mode == 606 && WNP == 1 && hcg_quant_x_i8(ctx, x, S, I, st, slot, w)) {
        const float *xq = reinterpret_cast<const float *>(ctx->qx_slot[slot]), *xs = ctx->qscale_slot[slot];
        if (bn2) {
            if (bm == 16) hcg_dense_k<WNP, 16, 1, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else if (bm == 32) hcg_dense_k<WNP, 32, 1, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else hcg_dense_k<WNP, 64, 1, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
        } else {
            if (bm == 16) hcg_dense_k<WNP, 16, 0, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else if (bm == 32) hcg_dense_k<WNP, 32, 0, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
            else hcg_dense_k<WNP, 64, 0, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, w, sc, gs, S, I, O, xs);
        }
    } else if (!(ctx->kernel_mask & Q36_TILED_MATMUL) && (mode == 0 || mode == 605 || mode == 606)) {
        /* A cached projection that cannot launch INT8 needs the ordinary dispatcher
         * when the FP16 tile is disabled. */
        return false;
    } else if (mode == 0 && launch_ordered_split_k()) {
        /* The ordinary split-K reduction has already written the full output. */
    } else if (bn2) {
        if (bm == 16) hcg_dense_k<WNP, 16, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        else if (bm == 32) hcg_dense_k<WNP, 32, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        else if (S <= 1024 && WNP < 100) hcg_dense_k<WNP, 64, 1, 1, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        else hcg_dense_k<WNP, 64, 1, 0, 1, 2><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
    } else {
        if (bm == 16) hcg_dense_k<WNP, 16, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        else if (bm == 32) hcg_dense_k<WNP, 32, 0, 0, 1, 3><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
        else hcg_dense_k<WNP, 64, 0><<<g, 256, 0, st>>>(y, x, w, sc, gs, S, I, O);
    }
    return true;
}
/* The gate and up projections share an input tile and accumulate K in the order
 * of the separate projections. */
template<int WF, bool PARTIAL_GLU, bool PAIR_CODES>
__global__ static void __launch_bounds__(256) hcg_swiglu_ordered_k(float *__restrict__ gate, float *__restrict__ up,
        const float *__restrict__ x, const uint8_t *__restrict__ wg, const float *__restrict__ scg,
        const uint8_t *__restrict__ wu, const float *__restrict__ scu, int gs, int S, int I, int O, int kc) {
    COLI_PDL_WAIT();
    __shared__ int rows[TCG_BM];
    const int m0 = blockIdx.y * TCG_BM, M = min(S - m0, TCG_BM);
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + (threadIdx.x < M ? threadIdx.x : 0);
    __syncthreads();
    const uint8_t *W[2] = {wg, wu};
    const float *Sc[2] = {scg, scu};
    const int kb = (int)blockIdx.z * kc, ke = min(I, kb + kc);
    const size_t off = (size_t)blockIdx.z * S * O;
    ::hcg_tile<WF, 2, false, PARTIAL_GLU, PAIR_CODES>(gate + off, O, rows, x, I, rows, M, W, Sc, gs, O, I, blockIdx.x * TCG_BN,
                                   0, kb, ke, PARTIAL_GLU ? up + off : nullptr);
}
__global__ static void hcg_swiglu_sum_k(float *__restrict__ y, const float *__restrict__ gate, const float *__restrict__ up,
                                       long long n, int ns) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], u = up[i];
    for (int z = 1; z < ns; z++) {
        const size_t offset = (size_t)z * n + i;
        g += gate[offset];
        u += up[offset];
    }
    y[i] = (g / (1.f + expf(-g))) * u;
}
template<int WF, bool PAIR_CODES = false>
static int hcg_swiglu_dev_launch(DeviceContext *ctx, float *y, const float *x, const uint8_t *wg, const float *scg,
                                  const uint8_t *wu, const float *scu, int gs, int S, int I, int O, cudaStream_t st) {
    dim3 grid((unsigned)((O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
    HcgPart h = hcg_part(ctx, y, (long long)grid.x * grid.y, 2, S, I, O, WF != 4 || 256 % gs == 0, st, 2);
    /* Separate projections need only one scratch buffer at a time. */
    if (h.scratch_error == cudaErrorMemoryAllocation || h.scratch_error == cudaErrorNotSupported) return -1;
    if (h.scratch_error != cudaSuccess) return cuda_ok(h.scratch_error, "chain swiglu scratch");
    grid.z = (unsigned)h.ns;
    if (h.ns == 1) {
        hcg_swiglu_ordered_k<WF, false, PAIR_CODES><<<grid, 256, 0, st>>>(y, nullptr, x, wg, scg, wu, scu, gs, S, I, O, h.kc);
        const cudaError_t err = cudaGetLastError();
        return err == cudaErrorLaunchOutOfResources ? -1 : cuda_ok(err, "chain swiglu launch");
    }
    const long long n = (long long)S * O;
    float *up = h.yp + (size_t)h.ns * n;
    hcg_swiglu_ordered_k<WF, true, PAIR_CODES><<<grid, 256, 0, st>>>(h.yp, up, x, wg, scg, wu, scu, gs, S, I, O, h.kc);
    const cudaError_t project_err = cudaGetLastError();
    if (project_err != cudaSuccess) {
        const cudaError_t free_err = cudaFreeAsync(h.scr, st);
        if (!cuda_ok(free_err, "chain swiglu free scratch")) return 0;
        return project_err == cudaErrorLaunchOutOfResources ? -1 : cuda_ok(project_err, "chain swiglu projections");
    }
    hcg_swiglu_sum_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(y, h.yp, up, n, h.ns);
    const cudaError_t sum_err = cudaGetLastError();
    const cudaError_t free_err = cudaFreeAsync(h.scr, st);
    return cuda_ok(sum_err, "chain swiglu sum") && cuda_ok(free_err, "chain swiglu free scratch");
}
/* gate, up and SwiGLU in one tile (NW 2): x staged once, silu(g) * u in the epilogue */
template<int WF, int BM = TCG_BM, int STG_X = (WF < 100 ? 1 : 0), int MMA_1 = 1, int LB = (WF >= 100 ? 2 : 3)>
__global__ static void __launch_bounds__(256, LB) hcg_dense_swiglu_k(float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ wg,
                                                                     const float *__restrict__ scg, const uint8_t *__restrict__ wu, const float *__restrict__ scu,
                                                                     int gs, int S, int I, int O, const float *__restrict__ xs = nullptr) {
    int m0 = blockIdx.y * BM, M = S - m0 < BM ? S - m0 : BM;
    const uint8_t *W[2] = {wg, wu}; const float *Sc[2] = {scg, scu};
    const float *xp = MMA_1 == 6 ? reinterpret_cast<const float *>(reinterpret_cast<const int8_t *>(x) + (size_t)m0 * I) : (x + (size_t)m0 * I);
    const float *xsp = MMA_1 == 6 ? (xs + (size_t)m0 * (I >> 6)) : nullptr;
    hcg_tile<WF, 2, BM, 0, 0, STG_X, MMA_1>(y + (size_t)m0 * O, O, nullptr, xp, I, nullptr, M, W, Sc, gs, O, I, blockIdx.x * TCG_BN, 0, nullptr, xsp);
}
template<int WF>
static int hcg_dense_swiglu_launch(DeviceContext *ctx, float *y, const float *x, const uint8_t *wg, const float *scg,
                                    const uint8_t *wu, const float *scu, int gs, int S, int I, int O, cudaStream_t st, bool pair_codes = false) {
    constexpr int WNP = WF == 4 ? 40 : WF;
    int bm = S <= 16 ? 16 : (S <= 64 ? (O <= 512 ? 16 : 32) : 64);
    const char *ev = getenv("COLI_CUDA_DENSE_BM");
    int mode = ev && *ev ? atoi(ev) : 0;
    const int slot = I == 2048 ? 0 : 1;
    const bool only_i8 = ctx->qx_only_i8[slot] && ctx->qx_slot_epoch[slot] == ctx->qx_epoch &&
        ctx->qx_src[slot] == x && ctx->qx_S[slot] == S && ctx->qx_I[slot] == I;
    const bool prefer_fp16_swiglu = (ctx->kernel_mask & Q36_ACTIVATION_CACHE) && !only_i8 &&
        !use_plain_swiglu_schedule(ctx) && !use_dense_i8_schedule(ctx);
    dim3 g((unsigned)((O + TCG_BN - 1) / TCG_BN), (unsigned)((S + bm - 1) / bm));
    if (mode == 500) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if (mode == 501) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 0, 1, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if (mode == 502) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 1, 1, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 1, 1, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if (mode == 600) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 0, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 0, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if (mode == 602) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 1, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 1, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 1, 4, 3><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if ((mode == 605 ||
                (mode == 0 &&
                 (S >= 64 || getenv("COLI_CUDA_CHAIN_BENCH") != nullptr ||
                             getenv("COLI_CUDA_CHAIN_TEST") != nullptr) &&
                 !prefer_fp16_swiglu && dense_i8_on(ctx) && I >= 512 && O >= 512)) &&
               WNP == 1 && hcg_quant_x_i8(ctx, x, S, I, st, I == 2048 ? 0 : 1, wg)) {
        int slot = I == 2048 ? 0 : 1;
        const float *xq = reinterpret_cast<const float *>(ctx->qx_slot[slot]), *xs = ctx->qscale_slot[slot];
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
        else hcg_dense_swiglu_k<WNP, 64, 0, 6, 3><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
    } else if (mode == 606 && WNP == 1 && hcg_quant_x_i8(ctx, x, S, I, st, I == 2048 ? 0 : 1, wg)) {
        int slot = I == 2048 ? 0 : 1;
        const float *xq = reinterpret_cast<const float *>(ctx->qx_slot[slot]), *xs = ctx->qscale_slot[slot];
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 1, 6, 3><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
        else hcg_dense_swiglu_k<WNP, 64, 1, 6, 2><<<g, 256, 0, st>>>(y, xq, wg, scg, wu, scu, gs, S, I, O, xs);
    } else if (mode == 302) {
        if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 1, 2, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 1, 2, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
        else hcg_dense_swiglu_k<WNP, 64, 1, 2, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    } else if (mode == 0 && !use_plain_swiglu_schedule(ctx)) {
        if constexpr (WF == 1) {
            if (pair_codes && is_qwen36_pro6000(ctx) &&
                (ctx->kernel_mask & Q36_SHARED_SWIGLU) && I == 2048 && O == 512 &&
                !ev && !getenv("COLI_CUDA_DENSE_I8") && !getenv("COLI_CUDA_HCG_SPLIT") &&
                !getenv("COLI_CUDA_FUSED_SWIGLU") && !getenv("COLI_CUDA_TC_F16") && !getenv("COLI_CUDA_TC_GEMM"))
                return hcg_swiglu_dev_launch<WF, true>(ctx, y, x, wg, scg, wu, scu, gs, S, I, O, st);
        }
        return hcg_swiglu_dev_launch<WF>(ctx, y, x, wg, scg, wu, scu, gs, S, I, O, st);
    } else if (bm == 16) hcg_dense_swiglu_k<WNP, 16, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    else if (bm == 32) hcg_dense_swiglu_k<WNP, 32, 0, 1, 2><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    else hcg_dense_swiglu_k<WNP, 64><<<g, 256, 0, st>>>(y, x, wg, scg, wu, scu, gs, S, I, O);
    return cuda_ok(cudaGetLastError(), "chain swiglu tensor-core gemm launch");
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_dense_swiglu_k(float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ wg,
                                                                 const float *__restrict__ scg, const uint8_t *__restrict__ wu, const float *__restrict__ scu,
                                                                 int gs, int S, int I, int O) {
    __shared__ int rows[TCG_BM];
    int m0 = blockIdx.y * TCG_BM, M = S - m0 < TCG_BM ? S - m0 : TCG_BM;
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + (threadIdx.x < M ? threadIdx.x : 0);
    __syncthreads();
    const uint8_t *W[2] = {wg, wu}; const float *Sc[2] = {scg, scu};
    tcg_tile<WF, 2>(y, O, rows, x, I, rows, M, W, Sc, gs, O, I, blockIdx.x * TCG_BN);
}
template <int FAST = 1>
__device__ __forceinline__ void gemv_i8_f16(float (&wf)[16], uint4 v) {
#if Q36_MMA
    if (FAST) {
        const unsigned u[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned w = u[j], h = w >> 16;
            wf[4 * j + 0] = __fadd_rn(__uint_as_float(hcg_lop3_6a(w, 0x000000ffu, 0x4b000080u)), -8388736.f);
            wf[4 * j + 1] = __fadd_rn(__uint_as_float(hcg_lop3_6a(w, 0x0000ff00u, 0x47008000u)), -32896.f);
            wf[4 * j + 2] = __fadd_rn(__uint_as_float(hcg_lop3_6a(h, 0x000000ffu, 0x4b000080u)), -8388736.f);
            wf[4 * j + 3] = __fadd_rn(__uint_as_float(hcg_lop3_6a(h, 0x0000ff00u, 0x47008000u)), -32896.f);
        }
        return;
    }
#endif
    const int8_t *b = reinterpret_cast<const int8_t *>(&v);
    #pragma unroll
    for (int k = 0; k < 16; k++) wf[k] = (float)b[k];
}
static int gemv_i2f_fast_on(void) {
    static int on = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (on < 0 || bench) { const char *e = getenv("COLI_CUDA_GEMV_I2F"); on = e && *e ? atoi(e) : 1; }
    return on;
}
template <int NR, int PAD, int FAST = 1>
__global__ static void __launch_bounds__(256) gemv_i8_rows(float *__restrict__ y, const float *__restrict__ x,
        const int8_t *__restrict__ w, const float *__restrict__ sc, int I, int O, int S, int nr) {
    extern __shared__ float4 xs4[];
    int s0 = NR == 1 ? (int)blockIdx.y : (int)blockIdx.y * nr, nrow = NR == 1 ? 1 : min(nr, S - s0);
    int I4 = I / 4, XR = PAD ? gx4(I4) + 1 : I4;
    x += (size_t)s0 * I; y += (size_t)s0 * O;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int k = threadIdx.x; k < nrow * I4; k += 256) {
        int r = NR == 1 ? 0 : k / I4, kk = NR == 1 ? k : k - r * I4;
        xs4[r * XR + (PAD ? gx4(kk) : kk)] = x4[(size_t)r * I4 + kk];
    }
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int o = blockIdx.x * GEMV_I8_ROWS + warp;
    if (o >= O) return;
    const int8_t *row = w + (size_t)o * I;
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    for (int i0 = lane * 16; i0 < I; i0 += 32 * 16) {
        float wf[16];
        gemv_i8_f16<FAST>(wf, *reinterpret_cast<const uint4 *>(row + i0));
        int k4 = i0 / 4;
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            const float4 *xr = xs4 + r * XR;
            float4 q[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) q[j] = xr[PAD ? gx4(k4 + j) : k4 + j];
            const float *xv = reinterpret_cast<const float *>(q);
            #pragma unroll
            for (int k = 0; k < 16; k++) acc[r] += xv[k] * wf[k];
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += f8_shfl_down(a, off);
        if (lane == 0) y[(size_t)r * O + o] = a * sc[o];
    }
}
/* gate, up and SwiGLU for up to GEMV_I8_MAX_S rows of int8 weights: x staged once in xs4,
 * each row's gate and up accumulated in gemv_i8_rows's order, then silu(g) * u */
template <int NR, int PAD, int FAST = 1>
__global__ static void __launch_bounds__(256) gemv_i8_swiglu_rows(float *__restrict__ y, const float *__restrict__ x,
        const int8_t *__restrict__ wg, const float *__restrict__ scg,
        const int8_t *__restrict__ wu, const float *__restrict__ scu, int I, int O, int S, int nr) {
    extern __shared__ float4 xs4[];
    int s0 = NR == 1 ? (int)blockIdx.y : (int)blockIdx.y * nr, nrow = NR == 1 ? 1 : min(nr, S - s0);
    int I4 = I / 4, XR = PAD ? gx4(I4) + 1 : I4;
    x += (size_t)s0 * I; y += (size_t)s0 * O;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int k = threadIdx.x; k < nrow * I4; k += 256) {
        int r = NR == 1 ? 0 : k / I4, kk = NR == 1 ? k : k - r * I4;
        xs4[r * XR + (PAD ? gx4(kk) : kk)] = x4[(size_t)r * I4 + kk];
    }
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int o = blockIdx.x * GEMV_I8_ROWS + warp;
    if (o >= O) return;
    const int8_t *rowg = wg + (size_t)o * I, *rowu = wu + (size_t)o * I;
    float accg[NR], accu[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { accg[r] = 0.f; accu[r] = 0.f; }
    for (int i0 = lane * 16; i0 < I; i0 += 32 * 16) {
        float wfg[16], wfu[16];
        gemv_i8_f16<FAST>(wfg, *reinterpret_cast<const uint4 *>(rowg + i0));
        gemv_i8_f16<FAST>(wfu, *reinterpret_cast<const uint4 *>(rowu + i0));
        int k4 = i0 / 4;
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            const float4 *xr = xs4 + r * XR;
            float4 q[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) q[j] = xr[PAD ? gx4(k4 + j) : k4 + j];
            const float *xv = reinterpret_cast<const float *>(q);
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                accg[r] += xv[k] * wfg[k];
                accu[r] += xv[k] * wfu[k];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float ag = accg[r], au = accu[r];
        for (int off = 16; off > 0; off >>= 1) {
            ag += f8_shfl_down(ag, off);
            au += f8_shfl_down(au, off);
        }
        if (lane == 0) {
            float g = ag * scg[o], u = au * scu[o];
            y[(size_t)r * O + o] = (g / (1.f + expf(-g))) * u;
        }
    }
}
__device__ __forceinline__ void f32g_cp16(void *dst, const void *src, bool valid) {
#if __CUDA_ARCH__ >= 800
    unsigned smem = (unsigned)__cvta_generic_to_shared(dst);
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(sz));
#else
    *reinterpret_cast<float4 *>(dst) = valid ? *reinterpret_cast<const float4 *>(src) : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}
template<int BM, int BN = F32G_N, int NTHR = 256>
__global__ static void __launch_bounds__(NTHR) f32_gemm_k(float *__restrict__ y, const float *__restrict__ x,
                                                          const float *__restrict__ w, int S, int I, int O) {
    constexpr int TX_DIM = NTHR == 64 ? 8 : 16, TY_DIM = NTHR / TX_DIM;
    constexpr int RT = BM / TY_DIM, CT = BN / TX_DIM, R_STEP = NTHR / 16;
    constexpr int STAGES = (BM + BN <= 64) ? 2 : 1;
    __shared__ __align__(16) float xs[STAGES][BM][F32G_K + 4], ws[STAGES][BN][F32G_K + 4];
    int tx = threadIdx.x & (TX_DIM - 1), ty = threadIdx.x / TX_DIM, r0 = (int)blockIdx.y * BM, o0 = (int)blockIdx.x * BN;
    int ld_r = threadIdx.x >> 4, ld_k = (threadIdx.x & 15) * 4;
    bool align4 = ((I & 3) == 0) && (((uintptr_t)x & 15) == 0) && (((uintptr_t)w & 15) == 0);
    float acc[RT][CT];
    #pragma unroll
    for (int i = 0; i < RT; i++) for (int j = 0; j < CT; j++) acc[i][j] = 0.f;
    if (STAGES == 2 && align4 && (I & 63) == 0) {
#if __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int r = ld_r; r < BM; r += R_STEP) {
            int sr = r0 + r < S ? r0 + r : 0;
            f32g_cp16(&xs[0][r][ld_k], x + (size_t)sr * I + ld_k, r0 + r < S);
        }
        #pragma unroll
        for (int r = ld_r; r < BN; r += R_STEP) {
            int so = o0 + r < O ? o0 + r : 0;
            f32g_cp16(&ws[0][r][ld_k], w + (size_t)so * I + ld_k, o0 + r < O);
        }
        asm volatile("cp.async.commit_group;");
        int stg = 0;
        for (int k0 = 0; k0 < I; k0 += F32G_K) {
            int nxt = stg ^ 1, nk0 = k0 + F32G_K;
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (nk0 < I) {
                #pragma unroll
                for (int r = ld_r; r < BM; r += R_STEP) {
                    int sr = r0 + r < S ? r0 + r : 0;
                    f32g_cp16(&xs[nxt][r][ld_k], x + (size_t)sr * I + nk0 + ld_k, r0 + r < S);
                }
                #pragma unroll
                for (int r = ld_r; r < BN; r += R_STEP) {
                    int so = o0 + r < O ? o0 + r : 0;
                    f32g_cp16(&ws[nxt][r][ld_k], w + (size_t)so * I + nk0 + ld_k, o0 + r < O);
                }
                asm volatile("cp.async.commit_group;");
            }
            #pragma unroll
            for (int k4 = 0; k4 < F32G_K; k4 += 4) {
                float4 a4[RT], b4[CT];
                #pragma unroll
                for (int i = 0; i < RT; i++) a4[i] = *reinterpret_cast<const float4 *>(&xs[stg][ty + i * TY_DIM][k4]);
                #pragma unroll
                for (int j = 0; j < CT; j++) b4[j] = *reinterpret_cast<const float4 *>(&ws[stg][tx + j * TX_DIM][k4]);
                #pragma unroll
                for (int i = 0; i < RT; i++) for (int j = 0; j < CT; j++) {
                    acc[i][j] = fmaf(a4[i].x, b4[j].x, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].y, b4[j].y, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].z, b4[j].z, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].w, b4[j].w, acc[i][j]);
                }
            }
            stg = nxt;
        }
#else
        for (int k0 = 0; k0 < I; k0 += F32G_K) {
            #pragma unroll
            for (int r = ld_r; r < BM; r += R_STEP)
                *reinterpret_cast<float4 *>(&xs[0][r][ld_k]) = r0 + r < S ? *reinterpret_cast<const float4 *>(x + (size_t)(r0 + r) * I + k0 + ld_k) : make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int r = ld_r; r < BN; r += R_STEP)
                *reinterpret_cast<float4 *>(&ws[0][r][ld_k]) = o0 + r < O ? *reinterpret_cast<const float4 *>(w + (size_t)(o0 + r) * I + k0 + ld_k) : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            #pragma unroll
            for (int k4 = 0; k4 < F32G_K; k4 += 4) {
                float4 a4[RT], b4[CT];
                #pragma unroll
                for (int i = 0; i < RT; i++) a4[i] = *reinterpret_cast<const float4 *>(&xs[0][ty + i * TY_DIM][k4]);
                #pragma unroll
                for (int j = 0; j < CT; j++) b4[j] = *reinterpret_cast<const float4 *>(&ws[0][tx + j * TX_DIM][k4]);
                #pragma unroll
                for (int i = 0; i < RT; i++) for (int j = 0; j < CT; j++) {
                    acc[i][j] = fmaf(a4[i].x, b4[j].x, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].y, b4[j].y, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].z, b4[j].z, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].w, b4[j].w, acc[i][j]);
                }
            }
            __syncthreads();
        }
#endif
    } else {
        for (int k0 = 0; k0 < I; k0 += F32G_K) {
            if (align4 && k0 + F32G_K <= I) {
                #pragma unroll
                for (int r = ld_r; r < BM; r += R_STEP)
                    *reinterpret_cast<float4 *>(&xs[0][r][ld_k]) = r0 + r < S ? *reinterpret_cast<const float4 *>(x + (size_t)(r0 + r) * I + k0 + ld_k) : make_float4(0.f, 0.f, 0.f, 0.f);
                #pragma unroll
                for (int r = ld_r; r < BN; r += R_STEP)
                    *reinterpret_cast<float4 *>(&ws[0][r][ld_k]) = o0 + r < O ? *reinterpret_cast<const float4 *>(w + (size_t)(o0 + r) * I + k0 + ld_k) : make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                for (int t = threadIdx.x; t < BM * F32G_K; t += NTHR) {   /* a row's 64 consecutive inputs, then the next row */
                    int r = t / F32G_K, k = t % F32G_K, gk = k0 + k;
                    xs[0][r][k] = r0 + r < S && gk < I ? x[(size_t)(r0 + r) * I + gk] : 0.f;
                }
                for (int t = threadIdx.x; t < BN * F32G_K; t += NTHR) {
                    int r = t / F32G_K, k = t % F32G_K, gk = k0 + k;
                    ws[0][r][k] = o0 + r < O && gk < I ? w[(size_t)(o0 + r) * I + gk] : 0.f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int k4 = 0; k4 < F32G_K; k4 += 4) {
                float4 a4[RT], b4[CT];
                #pragma unroll
                for (int i = 0; i < RT; i++) a4[i] = *reinterpret_cast<const float4 *>(&xs[0][ty + i * TY_DIM][k4]);
                #pragma unroll
                for (int j = 0; j < CT; j++) b4[j] = *reinterpret_cast<const float4 *>(&ws[0][tx + j * TX_DIM][k4]);
                #pragma unroll
                for (int i = 0; i < RT; i++) for (int j = 0; j < CT; j++) {
                    acc[i][j] = fmaf(a4[i].x, b4[j].x, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].y, b4[j].y, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].z, b4[j].z, acc[i][j]);
                    acc[i][j] = fmaf(a4[i].w, b4[j].w, acc[i][j]);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < RT; i++) for (int j = 0; j < CT; j++) {
        int r = r0 + ty + i * TY_DIM, o = o0 + tx + j * TX_DIM;
        if (r < S && o < O) y[(size_t)r * O + o] = acc[i][j];
    }
}
/* A decode step's rows (up to GEMV_I8_MAX_S) of an f32 matrix of few outputs and long rows
 * (Qwen3.8's hyper-connection injection, 4 x 10240; DeltaNet's b and a rows, 48 x 2560):
 * quant_matmul took the injection 18.8 us on an RTX PRO 4000, four blocks with one load at a
 * time in flight a thread (its loop reads through weight_at's format switch). This is its
 * arithmetic for fmt 0 in its order (each thread's fused multiply-adds at a stride of 256,
 * then the same tree), the bits it gives, with eight loads in flight a thread. */
template<int FAST = 1>
__global__ static void __launch_bounds__(256) f32_gemv_k(float *__restrict__ y, const float *__restrict__ x,
                                                          const float *__restrict__ w, int I, int O) {
    __shared__ float partial[256];
    int o = (int)blockIdx.x, s = (int)blockIdx.y, i = threadIdx.x;
    const float *wr = w + (size_t)o * I, *xr = x + (size_t)s * I;
    float sum = 0.f;
    for (; i + 7 * 256 < I; i += 8 * 256) {
        float a[8], b[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = wr[i + k * 256]; }
        #pragma unroll
        for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
    }
    for (; i < I; i += 256) sum = fmaf(xr[i], wr[i], sum);
    if (FAST) {
        int t = threadIdx.x;
        if (t >= 32) partial[t] = sum;
        __syncthreads();
        if (t < 32) {
            float s0 = (sum + partial[t + 128]) + (partial[t + 64] + partial[t + 192]);
            float s1 = (partial[t + 32] + partial[t + 160]) + (partial[t + 96] + partial[t + 224]);
            sum = s0 + s1;
            #pragma unroll
            for (int n = 16; n; n >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, n);
            if (!t) y[(size_t)s * O + o] = sum;
        }
        return;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (threadIdx.x < n) partial[threadIdx.x] += partial[threadIdx.x + n];
        __syncthreads();
    }
    if (!threadIdx.x) y[(size_t)s * O + o] = partial[0];
}
static int f32_gemm_fast_on(void) {
    static int on = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (on < 0 || bench) { const char *e = getenv("COLI_CUDA_F32G_FAST"); on = e && *e ? atoi(e) : 1; }
    return on;
}
static int f32_gemm_launch(DeviceContext *ctx, float *y, const float *x, const float *w, int S, int I, int O, cudaStream_t st) {
    if (!use_short_projection_kernels(ctx) && ::f32t_gemm(ctx, y, x, w, S, I, O, st)) return 1;
    int fast = f32_gemm_fast_on();
    unsigned gx = (unsigned)((O + F32G_N - 1) / F32G_N), big = (unsigned)((S + 63) / 64);
    long min_b = fast ? 1L : 2L;
    if (O <= 64 && S <= 64 && fast == 1)
        f32_gemm_k<8, 8, 64><<<dim3((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8)), 64, 0, st>>>(y, x, w, S, I, O);
    else if (O <= 64 && S <= 64 && fast == 2)
        f32_gemm_k<8, 16, 64><<<dim3((unsigned)((O + 15) / 16), (unsigned)((S + 7) / 8)), 64, 0, st>>>(y, x, w, S, I, O);
    else if (O <= 64 && S <= 64 && fast == 3)
        f32_gemm_k<16, 16><<<dim3((unsigned)((O + 15) / 16), (unsigned)((S + 15) / 16)), 256, 0, st>>>(y, x, w, S, I, O);
    else if (O <= 64 && ((fast == 1 && S >= 1024) || fast == 2))
        f32_gemm_k<16, 32, 64><<<dim3((unsigned)((O + 31) / 32), (unsigned)((S + 15) / 16)), 64, 0, st>>>(y, x, w, S, I, O);
    else if (O <= 64 && fast >= 1)
        f32_gemm_k<16, 16, 64><<<dim3((unsigned)((O + 15) / 16), (unsigned)((S + 15) / 16)), 64, 0, st>>>(y, x, w, S, I, O);
    else if ((long)gx * big >= min_b * (ctx->sms > 0 ? ctx->sms : 1))
        f32_gemm_k<64, 64><<<dim3(gx, big), 256, 0, st>>>(y, x, w, S, I, O);
    else
        f32_gemm_k<16, 64><<<dim3(gx, (unsigned)((S + 15) / 16)), 256, 0, st>>>(y, x, w, S, I, O);
    return cuda_ok(cudaGetLastError(), "chain f32 gemm launch");
}
extern "C" int coli_cuda_qwen36_gemm_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream) {
    return tensor_gemm_seq(t, y_dev, x_dev, S, stream, 0);
}
static int tensor_gemm_seq(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream, uint64_t seq) {
    if (fault_injected()) return 0;
    if (!t || !y_dev || !x_dev || S < 1) return 0;
    if (t->fmt == 4 && t->gs <= 0) return 0;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || !ctx->qwen36_active)
        return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
    qx_invalidate(ctx, y_dev, (size_t)S * t->O);
    if (!(t->fmt == 0 || t->fmt == 1 || (t->fmt == 4 && t->gs == 64)))
        return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
    if (S > GEMV_I8_MAX_S && (t->fmt == 1 || t->fmt == 4) && hcg_ok(ctx) && !q36_hcg_ok(ctx))   /* sm_70, sm_75: the general f16 tiles */
        return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
    const bool uses_short_projection_dispatch = t->fmt == 0 || (t->fmt == 1 && S <= GEMV_I8_MAX_S);
    if (uses_short_projection_dispatch && !(ctx->kernel_mask & Q36_SHORT_MATMUL)) {
        const char *mode = getenv(t->fmt == 0 ? "COLI_CUDA_F32G_FAST" : "COLI_CUDA_GEMV_I2F");
        if (!mode || !*mode) return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
    }
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (t->fmt == 1 && S <= GEMV_I8_MAX_S && t->I % 16 == 0 && t->I <= 12288 && ((uintptr_t)x_dev & 15) == 0) {   /* x in float4 loads */
        /* W1 and W4 take the same sums in each lane unless the standard dispatcher splits K.
         * Use its partial sums, ordered merge and allocation fallback in that case. */
        if (!use_short_projection_kernels(ctx) && gemv_i8_w4_shape(t) &&
            gemv_i8_sk_splits(ctx, t->I, gemv_i8_w4_blocks(t->O)) > 1)
            return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
        unsigned bx = (unsigned)((t->O + GEMV_I8_ROWS - 1) / GEMV_I8_ROWS);
        const int8_t *w = (const int8_t *)t->weights;
        size_t prow = (size_t)(gx4(t->I / 4) + 1) * 16;   /* a padded row's bytes */
        /* a verify's rows share each weight load where the matrix has the blocks to fill the
         * device without its rows and shared memory holds them padded */
        int nr = S > 1 && bx >= 64 && gemv_i8_nr_on() ? (S < GEMV_I8_NR ? S : GEMV_I8_NR) : 1, fast = gemv_i2f_fast_on() >= 2;
        while (nr > 1 && nr * prow > 48 * 1024) nr--;
        if (nr > 1) {
            if (fast) gemv_i8_rows<GEMV_I8_NR, 1, 1><<<dim3(bx, (unsigned)((S + nr - 1) / nr)), 256, nr * prow, st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, nr);
            else      gemv_i8_rows<GEMV_I8_NR, 1, 0><<<dim3(bx, (unsigned)((S + nr - 1) / nr)), 256, nr * prow, st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, nr);
        } else if (prow <= 48 * 1024) {
            if (fast) gemv_i8_rows<1, 1, 1><<<dim3(bx, (unsigned)S), 256, prow, st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
            else      gemv_i8_rows<1, 1, 0><<<dim3(bx, (unsigned)S), 256, prow, st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
        } else {
            if (fast) gemv_i8_rows<1, 0, 1><<<dim3(bx, (unsigned)S), 256, (size_t)t->I * sizeof(float), st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
            else      gemv_i8_rows<1, 0, 0><<<dim3(bx, (unsigned)S), 256, (size_t)t->I * sizeof(float), st>>>(y_dev, x_dev, w, t->scales, t->I, t->O, S, 1);
        }
        return cuda_ok(cudaGetLastError(), "chain gemv launch");
    }
    /* a prompt chunk's rows: the tensor cores, f16 (sm_80 and later, q36_hcg_ok), int8 and int4 rows */
    if (S > GEMV_I8_MAX_S && t->I % HCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && q36_hcg_ok(ctx) &&
        (t->fmt == 1 || t->fmt == 4)) {
        const uint8_t *w = (const uint8_t *)t->weights;
        const bool launched = t->fmt == 1 ?
            hcg_dense_launch<1>(ctx, y_dev, x_dev, w, t->scales, 0, S, t->I, t->O, st, seq) :
            hcg_dense_launch<4>(ctx, y_dev, x_dev, w, t->scales, t->gs, S, t->I, t->O, st, seq);
        if (launched) return cuda_ok(cudaGetLastError(), "chain tensor-core gemm launch");
    }
    if (!uses_short_projection_dispatch && !(ctx->kernel_mask & Q36_TILED_MATMUL))
        return ::tensor_gemm_async(t, y_dev, x_dev, S, stream);
    /* TF32 (sm_80 and later), int8 and int4 rows */
    if (S > GEMV_I8_MAX_S && t->I % TCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && tcg_ok(ctx) &&
        (t->fmt == 1 || t->fmt == 4)) {
        dim3 g((unsigned)((t->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        const uint8_t *w = (const uint8_t *)t->weights;
        if (t->fmt == 1) tcg_dense_k<1><<<g, 128, 0, st>>>(y_dev, x_dev, w, t->scales, 0, S, t->I, t->O);
        else tcg_dense_k<4><<<g, 128, 0, st>>>(y_dev, x_dev, w, t->scales, t->gs, S, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "chain tensor-core gemm launch");
    }
    if (t->fmt == 0 && S > GEMV_I8_MAX_S && t->O >= 16)   /* a decode step's rows keep quant_matmul's bits, as a single gate row does */
        return qwen36_cuda::f32_gemm_launch(ctx, y_dev, x_dev, (const float *)t->weights, S, t->I, t->O, st);
    if (t->fmt == 0 && (S <= GEMV_I8_MAX_S ? t->O <= 512 : t->O < 16) && t->I >= 1024) {   /* few outputs, long rows: quant_matmul's bits */
        if (f32_gemm_fast_on())
            f32_gemv_k<1><<<dim3((unsigned)t->O, (unsigned)S), 256, 0, st>>>(y_dev, x_dev, (const float *)t->weights, t->I, t->O);
        else
            f32_gemv_k<0><<<dim3((unsigned)t->O, (unsigned)S), 256, 0, st>>>(y_dev, x_dev, (const float *)t->weights, t->I, t->O);
        return cuda_ok(cudaGetLastError(), "chain f32 gemv launch");
    }
    dim3 grid((unsigned)t->O, (unsigned)S);
    quant_matmul<<<grid, 256, 0, st>>>(y_dev, x_dev, t->weights, t->scales, t->fmt, S, t->I, t->O,
                                            row_bytes(t->fmt, t->I), t->gs, t->ng);
    return cuda_ok(cudaGetLastError(), "chain gemm launch");
}
__global__ static void quant_matmul_swiglu(float *y, const float *x, const void *wg, const float *scg,
                                           const void *wu, const float *scu, int fmt, int S, int I, int O,
                                           size_t rb, int gs, int ng) {
    __shared__ float pg[256], pu[256];
    int o = blockIdx.x, s = blockIdx.y;
    float sumg = 0.0f, sumu = 0.0f;
    size_t row = (size_t)o * rb;
    const float *xs = x + (size_t)s * I;
    if (fmt == 4) {
        const float *sg = scg + (size_t)o * ng, *su = scu + (size_t)o * ng;
        for (int i = threadIdx.x; i < I; i += blockDim.x) {
            int g = i / gs;
            if (g >= ng) g = ng - 1;
            float xv = xs[i];
            sumg += xv * weight_at(wg, fmt, row, i) * sg[g];
            sumu += xv * weight_at(wu, fmt, row, i) * su[g];
        }
    } else {
        for (int i = threadIdx.x; i < I; i += blockDim.x) {
            float xv = xs[i];
            sumg += xv * weight_at(wg, fmt, row, i);
            sumu += xv * weight_at(wu, fmt, row, i);
        }
    }
    pg[threadIdx.x] = sumg; pu[threadIdx.x] = sumu;
    __syncthreads();
    for (int n = blockDim.x / 2; n > 0; n >>= 1) {
        if (threadIdx.x < n) {
            pg[threadIdx.x] += pg[threadIdx.x + n];
            pu[threadIdx.x] += pu[threadIdx.x + n];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float g = (fmt && fmt != 4) ? pg[0] * scg[o] : pg[0];
        float u = (fmt && fmt != 4) ? pu[0] * scu[o] : pu[0];
        y[(size_t)s * O + o] = (g / (1.0f + expf(-g))) * u;
    }
    (void)S;
}
/* Zero-smem S=1 fused SwiGLU int8 GEMV (2 warps / 2 outputs per block): saturates wide GPUs
 * on small-O shared experts (e.g. O=512 -> 256 blocks vs 64 in gemv_i8_swiglu_rows), 0-ULP bit-exact. */
__global__ static void __launch_bounds__(64) gemv_i8_swiglu_s1_ldg(float *__restrict__ y, const float *__restrict__ x,
        const int8_t *__restrict__ wg, const float *__restrict__ scg,
        const int8_t *__restrict__ wu, const float *__restrict__ scu, int I, int O) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int o = (int)blockIdx.x * 2 + warp;
    if (o >= O) return;
    const int8_t *rowg = wg + (size_t)o * I, *rowu = wu + (size_t)o * I;
    const float4 *__restrict__ x4 = reinterpret_cast<const float4 *>(x);
    float accg = 0.f, accu = 0.f;
    for (int i0 = lane * 16; i0 < I; i0 += 32 * 16) {
        float wfg[16], wfu[16];
        gemv_i8_f16<1>(wfg, *reinterpret_cast<const uint4 *>(rowg + i0));
        gemv_i8_f16<1>(wfu, *reinterpret_cast<const uint4 *>(rowu + i0));
        const int k4 = i0 >> 2;
        float4 q[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) q[j] = x4[k4 + j];
        const float *xv = reinterpret_cast<const float *>(q);
        #pragma unroll
        for (int k = 0; k < 16; k++) { accg += xv[k] * wfg[k]; accu += xv[k] * wfu[k]; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        accg += f8_shfl_down(accg, off);
        accu += f8_shfl_down(accu, off);
    }
    if (lane == 0) {
        float g = accg * scg[o], u = accu * scu[o];
        y[o] = (g / (1.f + expf(-g))) * u;
    }
}
extern "C" int coli_cuda_tensor_swiglu_weights_async(ColiCudaTensor *tg, ColiCudaTensor *tu,
        float *y_dev, const float *x_dev, int S, void *stream, int pair_codes) {
    if (fault_injected()) return 0;
    if (!tg || !tu || !y_dev || !x_dev || S < 1) return 0;
    if (tg->device != tu->device || tg->I != tu->I || tg->O != tu->O || !coli_cuda_swiglu_formats_supported(tg, tu)) return 0;
    DeviceContext *ctx = find_ctx(tg->device);
    if (!ctx || !ctx->qwen36_active || !select_ctx(ctx)) return 0;
    /* sm_70, sm_75: not taken (nothing enqueued); the caller's two products, on the general f16 tiles, and their SwiGLU */
    if (S > GEMV_I8_MAX_S && (tg->fmt == 1 || tg->fmt == 4) && hcg_ok(ctx) && !q36_hcg_ok(ctx)) return -1;
    qx_invalidate(ctx, y_dev, (size_t)S * tg->O);
    cudaStream_t st = (cudaStream_t)stream;
    if (tg->fmt == 1 && S <= GEMV_I8_MAX_S && tg->I % 16 == 0 && tg->I <= 12288 && ((uintptr_t)x_dev & 15) == 0) {
        const int8_t *wg = (const int8_t *)tg->weights, *wu = (const int8_t *)tu->weights;
        int fast = gemv_i2f_fast_on() >= 1;
        if (S == 1 && fast && tg->O <= 2048 && tg->I <= 4096) {
            unsigned bx2 = (unsigned)((tg->O + 1) / 2);
            gemv_i8_swiglu_s1_ldg<<<dim3(bx2, 1u), 64, 0, st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O);
            return cuda_ok(cudaGetLastError(), "chain swiglu s1 ldg launch");
        }
        unsigned bx = (unsigned)((tg->O + GEMV_I8_ROWS - 1) / GEMV_I8_ROWS);
        size_t prow = (size_t)(gx4(tg->I / 4) + 1) * 16;
        int nr = S > 1 && bx >= 64 && gemv_i8_nr_on() ? (S < GEMV_I8_NR ? S : GEMV_I8_NR) : 1;
        while (nr > 1 && nr * prow > 48 * 1024) nr--;
        if (nr > 1) {
            if (fast) gemv_i8_swiglu_rows<GEMV_I8_NR, 1, 1><<<dim3(bx, (unsigned)((S + nr - 1) / nr)), 256, nr * prow, st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, nr);
            else      gemv_i8_swiglu_rows<GEMV_I8_NR, 1, 0><<<dim3(bx, (unsigned)((S + nr - 1) / nr)), 256, nr * prow, st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, nr);
        } else if (prow <= 48 * 1024) {
            if (fast) gemv_i8_swiglu_rows<1, 1, 1><<<dim3(bx, (unsigned)S), 256, prow, st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, 1);
            else      gemv_i8_swiglu_rows<1, 1, 0><<<dim3(bx, (unsigned)S), 256, prow, st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, 1);
        } else {
            if (fast) gemv_i8_swiglu_rows<1, 0, 1><<<dim3(bx, (unsigned)S), 256, (size_t)tg->I * sizeof(float), st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, 1);
            else      gemv_i8_swiglu_rows<1, 0, 0><<<dim3(bx, (unsigned)S), 256, (size_t)tg->I * sizeof(float), st>>>(
                y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->I, tg->O, S, 1);
        }
        return cuda_ok(cudaGetLastError(), "chain swiglu gemv launch");
    }
    if (S > GEMV_I8_MAX_S && tg->I % HCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && q36_hcg_ok(ctx) &&
        (tg->fmt == 1 || tg->fmt == 4)) {
        const uint8_t *wg = (const uint8_t *)tg->weights, *wu = (const uint8_t *)tu->weights;
        if (tg->fmt == 1) return hcg_dense_swiglu_launch<1>(ctx, y_dev, x_dev, wg, tg->scales, wu, tu->scales, 0, S, tg->I, tg->O, st, pair_codes != 0);
        return hcg_dense_swiglu_launch<4>(ctx, y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->gs, S, tg->I, tg->O, st);
    }
    if (S > GEMV_I8_MAX_S && tg->I % TCG_BK == 0 && ((uintptr_t)x_dev & 15) == 0 && tcg_ok(ctx) &&
        (tg->fmt == 1 || tg->fmt == 4)) {
        dim3 g((unsigned)((tg->O + TCG_BN - 1) / TCG_BN), (unsigned)((S + TCG_BM - 1) / TCG_BM));
        const uint8_t *wg = (const uint8_t *)tg->weights, *wu = (const uint8_t *)tu->weights;
        if (tg->fmt == 1) tcg_dense_swiglu_k<1><<<g, 128, 0, st>>>(y_dev, x_dev, wg, tg->scales, wu, tu->scales, 0, S, tg->I, tg->O);
        else tcg_dense_swiglu_k<4><<<g, 128, 0, st>>>(y_dev, x_dev, wg, tg->scales, wu, tu->scales, tg->gs, S, tg->I, tg->O);
        return cuda_ok(cudaGetLastError(), "chain swiglu tensor-core gemm launch");
    }
    dim3 grid((unsigned)tg->O, (unsigned)S);
    quant_matmul_swiglu<<<grid, 256, 0, st>>>(y_dev, x_dev, tg->weights, tg->scales, tu->weights, tu->scales, tg->fmt, S, tg->I, tg->O,
                                              row_bytes(tg->fmt, tg->I), tg->gs, tg->ng);
    return cuda_ok(cudaGetLastError(), "chain swiglu gemm launch");
}
extern "C" int coli_cuda_tensor_swiglu_async(ColiCudaTensor *tg, ColiCudaTensor *tu,
        float *y_dev, const float *x_dev, int S, void *stream) {
    return coli_cuda_tensor_swiglu_weights_async(tg, tu, y_dev, x_dev, S, stream, 0);
}
__global__ static void __launch_bounds__(64) moe_sum4_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy, float *__restrict__ y, CcMoe p) {
    __shared__ int sv[32];
    __shared__ float sw[32];
    int s = blockIdx.y, t = threadIdx.x, d4 = blockIdx.x * 64 + t;
    if (t < p.K) {
        int e = ids[p.i_off + s * p.i_row + t];
        sv[t] = e >= 0 && tab[p.t_off + e].g != nullptr;
        sw[t] = w[p.w_off + s * p.w_row + t];
    }
    __syncthreads();
    if (d4 * 4 >= p.D) return;
    const float4 *yd4 = reinterpret_cast<const float4 *>(hid + (size_t)(p.lay_S ? p.lay_S : p.S) * p.K * p.I);
    int D4 = p.D >> 2;
    float4 v = p.h_off >= 0 ? reinterpret_cast<const float4 *>(hy + p.h_off)[(size_t)s * D4 + d4] : make_float4(0.f, 0.f, 0.f, 0.f);
    if (p.K == 8) {
        float4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; k++)
            u[k] = sv[k] ? yd4[(size_t)((p.lay_s0 + s) * 8 + k) * D4 + d4] : make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < 8; k++) if (sv[k]) {
            float wk = sw[k];
            v.x += wk * u[k].x; v.y += wk * u[k].y; v.z += wk * u[k].z; v.w += wk * u[k].w;
        }
    } else {
        for (int k = 0; k < p.K; k++) if (sv[k]) {
            float wk = sw[k];
            float4 u = yd4[(size_t)((p.lay_s0 + s) * p.K + k) * D4 + d4];
            v.x += wk * u.x; v.y += wk * u.y; v.z += wk * u.z; v.w += wk * u.w;
        }
    }
    reinterpret_cast<float4 *>(y + p.y_off + (size_t)s * p.y_row)[d4] = v;
}
/* A prompt chunk's slots by expert (S > CC_MOE_FRAME_ROWS): counts, offsets and the
 * GEMMs' tiles (16, 32 or 64 rows of one expert each), each slot's place. The integers sit in hid
 * before the floats: cnt[E] base[E + 1] cur[E] ntile[1] te[T] tr[T] order[A] posof[A]. */
struct MoeSort { int *cnt, *base, *cur, *ntile, *te, *tr, *order, *posof; int T; };
static MoeSort moe_sort_of(float *hid, const CcMoe *p) {
    size_t A = (size_t)(p->lay_S ? p->lay_S : p->S) * p->K;
    int *q = reinterpret_cast<int *>(hid);
    MoeSort m;
    m.T = (int)((A + 15) / 16 + (size_t)(p->E < (int)A ? p->E : (int)A));
    m.cnt = q; m.base = q + p->E; m.cur = m.base + p->E + 1; m.ntile = m.cur + p->E;
    m.te = m.ntile + 1; m.tr = m.te + m.T; m.order = m.tr + m.T; m.posof = m.order + A;
    return m;
}
/* one-block sort when E <= 256: counts, warp-scan of offsets and tile starts, and placement in shared memory */
__global__ static void __launch_bounds__(256) moe_sort_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, MoeSort m, CcMoe p, int bm) {
    __shared__ int scnt[256], sbase[256], scur[256], wsum[8], wtsum[8];
    int t = threadIdx.x, A = p.S * p.K, E = p.E;
    bool ok_t = t < E && tab[p.t_off + t].g != nullptr;
    scnt[t] = 0;
    sbase[t] = ok_t ? 0 : -1;
    __syncthreads();
    bool fast_ids = (p.i_row == p.K);
    if (fast_ids && ((p.i_off & 3) == 0) && ((A & 3) == 0)) {
        const int4 *ids4 = reinterpret_cast<const int4 *>(ids + p.i_off);
        int A4 = A >> 2;
        for (int a4 = t; a4 < A4; a4 += 256) {
            int4 v = ids4[a4];
            if ((unsigned)v.x < (unsigned)E && sbase[v.x] >= 0) atomicAdd(&scnt[v.x], 1);
            if ((unsigned)v.y < (unsigned)E && sbase[v.y] >= 0) atomicAdd(&scnt[v.y], 1);
            if ((unsigned)v.z < (unsigned)E && sbase[v.z] >= 0) atomicAdd(&scnt[v.z], 1);
            if ((unsigned)v.w < (unsigned)E && sbase[v.w] >= 0) atomicAdd(&scnt[v.w], 1);
        }
    } else {
        for (int a = t; a < A; a += 256) {
            int e = fast_ids ? ids[p.i_off + a] : ids[p.i_off + (a / p.K) * p.i_row + (a % p.K)];
            if ((unsigned)e < (unsigned)E && sbase[e] >= 0) atomicAdd(&scnt[e], 1);
        }
    }
    __syncthreads();
    int c = ok_t ? scnt[t] : 0, nt = (c + bm - 1) / bm;
    int lane = t & 31, warp = t >> 5, pc = c, pt = nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int nc = __shfl_up_sync(0xffffffffu, pc, d);
        int nt2 = __shfl_up_sync(0xffffffffu, pt, d);
        if (lane >= d) { pc += nc; pt += nt2; }
    }
    if (lane == 31) { wsum[warp] = pc; wtsum[warp] = pt; }
    __syncthreads();
    if (warp == 0) {
        int wc0 = lane < 8 ? wsum[lane] : 0, wt0 = lane < 8 ? wtsum[lane] : 0, wc = wc0, wt = wt0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int nc = __shfl_up_sync(0xffffffffu, wc, d);
            int nt2 = __shfl_up_sync(0xffffffffu, wt, d);
            if (lane >= d) { wc += nc; wt += nt2; }
        }
        if (lane < 8) { wsum[lane] = wc - wc0; wtsum[lane] = wt - wt0; }
    }
    __syncthreads();
    int b = wsum[warp] + pc - c, t0 = wtsum[warp] + pt - nt;
    sbase[t] = ok_t ? b : -1;
    scur[t] = 0;
    if (t < E) {
        m.cnt[t] = c; m.base[t] = b;
        for (int k = 0; k < nt && t0 + k < m.T; k++) { m.te[t0 + k] = t; m.tr[t0 + k] = k * bm; }
    }
    if (t == 255) {
        int tot_t = wtsum[7] + pt;
        m.base[E] = wsum[7] + pc;
        *m.ntile = tot_t < m.T ? tot_t : m.T;
    }
    __syncthreads();
    if (fast_ids && ((p.i_off & 3) == 0) && ((A & 3) == 0)) {
        const int4 *ids4 = reinterpret_cast<const int4 *>(ids + p.i_off);
        int A4 = A >> 2;
        for (int a4 = t; a4 < A4; a4 += 256) {
            int4 v = ids4[a4];
            int a = a4 << 2;
            int e0 = v.x, sb0 = (unsigned)e0 < (unsigned)E ? sbase[e0] : -1;
            if (sb0 < 0) m.posof[a] = -1; else { int p0 = sb0 + atomicAdd(&scur[e0], 1); m.order[p0] = a; m.posof[a] = p0; }
            int e1 = v.y, sb1 = (unsigned)e1 < (unsigned)E ? sbase[e1] : -1;
            if (sb1 < 0) m.posof[a + 1] = -1; else { int p1 = sb1 + atomicAdd(&scur[e1], 1); m.order[p1] = a + 1; m.posof[a + 1] = p1; }
            int e2 = v.z, sb2 = (unsigned)e2 < (unsigned)E ? sbase[e2] : -1;
            if (sb2 < 0) m.posof[a + 2] = -1; else { int p2 = sb2 + atomicAdd(&scur[e2], 1); m.order[p2] = a + 2; m.posof[a + 2] = p2; }
            int e3 = v.w, sb3 = (unsigned)e3 < (unsigned)E ? sbase[e3] : -1;
            if (sb3 < 0) m.posof[a + 3] = -1; else { int p3 = sb3 + atomicAdd(&scur[e3], 1); m.order[p3] = a + 3; m.posof[a + 3] = p3; }
        }
    } else {
        for (int a = t; a < A; a += 256) {
            int e = fast_ids ? ids[p.i_off + a] : ids[p.i_off + (a / p.K) * p.i_row + (a % p.K)];
            int sb = (unsigned)e < (unsigned)E ? sbase[e] : -1;
            if (sb < 0) { m.posof[a] = -1; continue; }
            int pos = sb + atomicAdd(&scur[e], 1);
            m.order[pos] = a; m.posof[a] = pos;
        }
    }
}
/* a tile's BM rows: x rows (the slots' tokens) and places, the expert's rows left */
template<int BM = 64, int ACCUM_Y = 0>
__device__ __forceinline__ int moe_tile_rows(const MoeSort &m, const CcMoe &p, int t, int *xr, int *pr, int *e_out, int down,
                                             const float *w = nullptr, float *wr = nullptr) {
    int e = m.te[t], r0 = m.tr[t], M = m.cnt[e] - r0;
    if (M > BM) M = BM;
    if (threadIdx.x < BM) {
        int pos = m.base[e] + r0 + (threadIdx.x < M ? threadIdx.x : 0);
        if (ACCUM_Y) {
            int a = m.order[pos], s = a / p.K, k = a - s * p.K;
            pr[threadIdx.x] = s;
            xr[threadIdx.x] = pos;
            wr[threadIdx.x] = threadIdx.x < M ? w[p.w_off + s * p.w_row + k] : 0.f;
        } else {
            pr[threadIdx.x] = pos;
            xr[threadIdx.x] = down ? pos : m.order[pos] / p.K;
        }
    }
    *e_out = e;
    return M;
}
__global__ static void __launch_bounds__(256) moe_init_y_k(const float *__restrict__ hy, float *__restrict__ y, CcMoe p) {
    int s = blockIdx.y, d4 = blockIdx.x * 256 + threadIdx.x;
    if (d4 * 4 >= p.D) return;
    int D4 = p.D >> 2;
    float4 v = p.h_off >= 0 ? reinterpret_cast<const float4 *>(hy + p.h_off)[(size_t)s * D4 + d4] : make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4 *>(y + p.y_off + (size_t)s * p.y_row)[d4] = v;
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p) {
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    tcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN);
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p) {
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    tcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.gs, p.D, p.I, blockIdx.x * TCG_BN);
}
/* y[s] = the host's row (or 0), then each held slot's w * down, in rank order (its place) */
__global__ static void moe_rows_sum_k(const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy,
                                      float *__restrict__ y, MoeSort m, CcMoe p) {
    int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const float *yd = hid + (size_t)(p.lay_S ? p.lay_S : p.S) * p.K * p.I;
    float v = p.h_off == -2 ? y[p.y_off + (size_t)s * p.y_row + d] : (p.h_off >= 0 ? hy[p.h_off + (size_t)s * p.D + d] : 0.f);
    for (int k = 0; k < p.K; k++) {
        int pos = m.posof[(p.lay_s0 + s) * p.K + k];
        if (pos >= 0) v += w[p.w_off + s * p.w_row + k] * yd[(size_t)pos * p.D + d];
    }
    y[p.y_off + (size_t)s * p.y_row + d] = v;
}
template<int BT = 256>
__global__ static void __launch_bounds__(BT) moe_rows_sum4_k(const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy,
                                                             float *__restrict__ y, MoeSort m, CcMoe p, int col0 = 0, int coln = 0) {
    __shared__ int sp[32];
    __shared__ float sw[32];
    int s = blockIdx.y, t = threadIdx.x, ds = coln ? coln : p.D, d4 = blockIdx.x * BT + t;
    if (t < p.K) {
        sp[t] = m.posof[(p.lay_s0 + s) * p.K + t];
        sw[t] = w[p.w_off + s * p.w_row + t];
    }
    __syncthreads();
    if (d4 * 4 >= ds) return;
    const float4 *yd4 = reinterpret_cast<const float4 *>(hid + (size_t)(p.lay_S ? p.lay_S : p.S) * p.K * p.I);
    int ds4 = ds >> 2, D4 = p.D >> 2, c4 = (col0 >> 2) + d4;
    float4 v = p.h_off == -2 ? reinterpret_cast<const float4 *>(y + p.y_off)[(size_t)s * (p.y_row >> 2) + c4]
                             : (p.h_off >= 0 ? reinterpret_cast<const float4 *>(hy + p.h_off)[(size_t)s * D4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f));
    if (p.K == 8) {
        float4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; k++)
            u[k] = sp[k] >= 0 ? yd4[(size_t)sp[k] * ds4 + d4] : make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < 8; k++) if (sp[k] >= 0) {
            float wk = sw[k];
            v.x += wk * u[k].x; v.y += wk * u[k].y; v.z += wk * u[k].z; v.w += wk * u[k].w;
        }
    } else {
        for (int k = 0; k < p.K; k++) {
            int pos = sp[k];
            if (pos >= 0) {
                float wk = sw[k];
                float4 u = yd4[(size_t)pos * ds4 + d4];
                v.x += wk * u.x; v.y += wk * u.y; v.z += wk * u.z; v.w += wk * u.w;
            }
        }
    }
    reinterpret_cast<float4 *>(y + p.y_off + (size_t)s * p.y_row)[c4] = v;
}
template<int WF, int BM = 64, int LB = (BM > 64 ? 2 : ((WF == 4 || WF == 40) ? 3 : 2)), int STG_X = 1, int Q4_GU = 0, int MMA_1 = 1, int OUT_I8 = 0, bool PACK_HIDDEN = false, bool PACK_INPUT = false>
__global__ static void __launch_bounds__(256, LB) hcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p,
                                                               const float *__restrict__ xs = nullptr, float *__restrict__ hs = nullptr) {
    __shared__ int xr[BM], pr[BM];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows<BM>(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    const float *xp = (xs || PACK_INPUT) ? x : (x + p.x_off);
    hcg_tile<WF, 2, BM, 0, 1, STG_X, MMA_1, Q4_GU, 0, OUT_I8, PACK_HIDDEN, PACK_INPUT>(
        hid, p.I, pr, xp, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN,
        WF == 4 ? ex.planar : 0, hs, xs);
}
template<int WF, int BM = 64, int LB = (BM > 64 ? 2 : ((WF == 4 || WF == 40) ? 3 : 2)), int STG_X = 1, int ACCUM_Y = 0, int MMA_1 = 1, int Q4_GU = 0, bool PACK_HIDDEN = false>
__global__ static void __launch_bounds__(256, LB) hcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p,
                                                               int col0 = 0, int coln = 0, const float *__restrict__ w = nullptr, float *__restrict__ y = nullptr,
                                                               const int8_t *__restrict__ xq = nullptr, const float *__restrict__ xs = nullptr) {
    __shared__ int xr[BM], pr[BM];
    __shared__ float wr[ACCUM_Y ? BM : 1];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows<BM, ACCUM_Y>(m, p, blockIdx.y, xr, pr, &e, 1, w, wr);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    int ds = coln ? coln : p.D;
    float *out = ACCUM_Y ? (y + p.y_off) : (hid + A * p.I - col0);
    int yld = ACCUM_Y ? p.y_row : ds;
    int pos0 = m.base[e] + m.tr[blockIdx.y];
    const float *xp = xs ? reinterpret_cast<const float *>(xq + (size_t)pos0 * p.I) : hid;
    const float *xsp = xs ? (xs + (size_t)pos0 * (p.I >> 6)) : nullptr;
    hcg_tile<WF, 1, BM, 1, 1, STG_X, MMA_1, Q4_GU, ACCUM_Y, 0, PACK_HIDDEN>(out, yld, pr, xp, p.I, xs ? nullptr : xr, M, W, Sc, p.gs, col0 + ds, p.I, col0 + blockIdx.x * (2 * TCG_BN), WF == 4 ? ex.planar : 0, ACCUM_Y ? wr : nullptr, xsp);
}
__global__ static void __launch_bounds__(256, 2) hcg_moe_dn_contig_k(const CcExpert *__restrict__ tab, float *__restrict__ hid,
                                                                   MoeSort m, CcMoe p) {
    const int tile = (int)blockIdx.y;
    if (tile >= *m.ntile) return;
    const int e = m.te[tile], first = m.tr[tile], pos = m.base[e] + first;
    const int M = min(m.cnt[e] - first, 64);
    const CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d};
    const float *Sc[1] = {ex.ds};
    const size_t A = (size_t)p.S * p.K;
    const __half *src = reinterpret_cast<const __half *>(hid) + (size_t)pos * p.I;
    float *dst = hid + A * p.I + (size_t)pos * p.D;
    hcg_tile<40, 1, 64, 1, 1, 1, 1, 1, 0, 0, true, false, true>(
        dst, p.D, nullptr, reinterpret_cast<const float *>(src), p.I, nullptr, M, W, Sc,
        p.gs, p.D, p.I, blockIdx.x * (2 * TCG_BN));
}
static inline int moe_fused_on(void) {
    const char *e = getenv("COLI_CUDA_MOE_FUSED");
    return e && !strcmp(e, "1");   /* atomic down sums can change the accumulation order */
}
static inline int moe_i8_on(void) {
    static int on = -1;
    if (on < 0 || getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")) {
        const char *e = getenv("COLI_CUDA_MOE_I8");
        on = e ? (*e != '0') : (getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") == nullptr);
    }
    return on;
}
static inline int moe_dn_i8_on(void) {
    static int on = -1;
    if (on < 0 || getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")) {
        const char *ed = getenv("COLI_CUDA_MOE_DN_I8");
        const char *e = getenv("COLI_CUDA_MOE_I8");
        if (ed && *ed) on = atoi(ed);
        else if (e && *e) on = (*e != '0') ? 1 : 0;
        else on = (getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") == nullptr) ? 1 : 0;
    }
    return on;
}
static bool moe_pack_prefill_input(const DeviceContext *ctx, const CcMoe *p, const float *x, const float *hid) {
    if (!is_qwen36_pro6000(ctx) ||
        p->parts != 3 || p->S < 512 || p->S > 16384 || p->D != 2048 || p->I != 512 ||
        p->K != 8 || p->E != 256 || p->x_off != 0 || p->x_row != p->D || p->h_off != -1 ||
        p->lay_S || p->lay_s0 || p->fmt_d || ((uintptr_t)x & 15) || ((uintptr_t)hid & 15)) return false;
    const uintptr_t xp = (uintptr_t)x;
    const uintptr_t hp = (uintptr_t)hid - cc_moe_sort_floats(p->S, p->K, p->E) * sizeof(float);
    const size_t x_bytes = (size_t)p->S * p->D * sizeof(float);
    const size_t hid_bytes = cc_moe_tiled_hid_floats(p->S, p->K, p->D, p->I, p->E) * sizeof(float);
    return xp < hp ? hp - xp >= x_bytes : xp - hp >= hid_bytes;
}
static bool moe_pack_short_hidden(const DeviceContext *ctx, const CcMoe *p) {
    // Pack the SwiGLU output for the down projection only when both features are enabled.
    constexpr unsigned pack_features = Q36_EXPERT_MATMUL | Q36_LONG_ATTN;
    if (!is_qwen36_pro6000(ctx) || (ctx->kernel_mask & pack_features) != pack_features ||
        p->S != 35 || p->parts != 3 || p->D != 2048 || p->I != 512 || p->K != 8 || p->E != 256 ||
        p->x_off || p->x_row != p->D || p->i_row != p->K || p->w_row != p->K || p->y_off || p->y_row != p->D ||
        p->h_off != -1 || p->lay_S || p->lay_s0 || p->fmt_d || p->esc_off) return false;
    // Multiplexed decode can inherit the last prompt's mask and batch 35 rows.
    const char *slots = getenv("KV_SLOTS");
    if (!slots || !*slots) return true;
    char *end;
    return strtol(slots, &end, 10) == 1 && !*end;
}
template<int WF>
static int moe_rows_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, const float *w, float *hid, float *y, const float *hy,
                           MoeSort m, const CcMoe *p, cudaStream_t st, int f16, int sum4_ok) {
    size_t A = (size_t)p->S * p->K;
    int bm = 64, mode = 0;
    if (f16) {
        const char *ev = getenv("COLI_CUDA_MOE_BM");
        mode = ev && *ev ? atoi(ev) : 0;
        if (mode == 16 || mode == 32) bm = mode;
    }
    int emax = p->E < (int)A ? p->E : (int)A;
    int tmax = emax + (int)((A - (size_t)emax) / (size_t)bm);
    if (tmax > m.T) tmax = m.T;
    if (p->E <= 256) {
        moe_sort_k<<<1, 256, 0, st>>>(tab, ids, m, *p, bm);
    } else {
        unsigned ga = (unsigned)((A + 255) / 256);
        if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain moe sort")) return 0;
        /* The tiled layout stores the sort arrays before the floats. Give the shared kernels those addresses and this tile size. */
        const ::MoeSort sort = {m.cnt, m.base, m.cur, m.ntile, m.te, m.tr, m.order, m.posof, m.T, bm};
        coli_launch(::moe_sort_count_k, ga, 256, 0, st, tab, ids, sort, *p);
        coli_launch(::moe_sort_scan_k, 1, 32, 0, st, sort, *p);
        coli_launch(::moe_sort_place_k, ga, 256, 0, st, tab, ids, sort, *p);
    }
    if (f16) {
        constexpr int WNP = WF == 4 ? 40 : WF;
        dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)tmax);
        dim3 gd((unsigned)((p->D + 2 * TCG_BN - 1) / (2 * TCG_BN)), (unsigned)tmax);
        const char *evs = getenv("COLI_CUDA_MOE_STRIP");
        int ds = evs && *evs ? atoi(evs) : 0;
        if (ds <= 0 || ds >= p->D || ds % 256 != 0 || (p->parts & 3) != 3 || !sum4_ok) ds = 0;
        int can_fuse = moe_fused_on() && sum4_ok && bm == 64 && ds == 0 &&
                       (mode == 0 || mode == 600 || mode == 700 || mode == 701 || mode == 702 || mode == 703 || mode == 704) &&
                       (p->parts & 3) == 3 && y != nullptr && (WNP == 40 || WNP == 4);
        // The ordinary down projects hcg_h(SwiGLU). Store that half once per sorted slot
        // inside hid; tile order, output slots and the caller's rank-ordered reduction stay the same.
        if (mode == 0 && WNP == 40 && !p->planar && p->gs == 64 &&
            (p->S >= 64 || (sum4_ok && moe_pack_short_hidden(ctx, p))) && !ds && !can_fuse &&
            ctx->compute_major >= 8 && !getenv("COLI_CUDA_MOE_I8") && !getenv("COLI_CUDA_MOE_DN_I8")) {
            const bool pack_input = sum4_ok && moe_pack_prefill_input(ctx, p, x, hid);
            if (pack_input) {
                // The first half of the gate/up workspace holds packed SwiGLU. Use its
                // second half for the input until gate/up finishes, ahead of the down slots.
                float *packed = hid + A * p->I / 2;
                const size_t n4 = (size_t)p->S * p->D / 4;
                hcm_half_k<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(
                    reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(packed), n4);
                hcg_moe_gu_k<40, 64, 3, 1, 1, 1, 0, true, true><<<gg, 256, 0, st>>>(tab, packed, hid, m, *p);
            } else if (p->S >= 256)
                hcg_moe_gu_k<40, 64, 3, 1, 1, 1, 0, true><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
            else
                hcg_moe_gu_k<40, 64, 2, 0, 1, 1, 0, true><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
            // Use contiguous down projection only for the profiled row counts with packed input.
            if (pack_input && (p->S == 2048 || p->S == 2262 || p->S == 4096))
                hcg_moe_dn_contig_k<<<gd, 256, 0, st>>>(tab, hid, m, *p);
            else
                hcg_moe_dn_k<40, 64, 2, 1, 0, 1, 1, true><<<gd, 256, 0, st>>>(tab, hid, m, *p);
            return cuda_ok(cudaGetLastError(), "chain moe packed half rows");
        }
        int slot_gu = p->D == 2048 ? 0 : 1;
        int use_gu_i8 = WNP == 40 && p->gs == 64 && !p->planar && p->x_row == p->D &&
                        (mode == 700 || mode == 701 || mode == 703 || mode == 704 || (mode == 0 && p->S >= 512 && moe_i8_on())) &&
                        hcg_quant_x_i8(ctx, x + p->x_off, p->S, p->D, st, slot_gu, tab);
        int use_dn_i8 = (!use_gu_i8 || slot_gu != 1) && WNP == 40 && p->gs == 64 && !p->planar && bm == 64 && ds == 0 && (p->parts & 3) == 3 && (p->I & 63) == 0 &&
                        (mode == 701 || mode == 702 || mode == 703 || mode == 704 || (mode == 0 && p->S >= 64 && moe_dn_i8_on())) &&
                        hcg_alloc_qx_i8(ctx, (int)A, p->I, 1);
        if (can_fuse && p->h_off != -2) {
            dim3 g4((unsigned)((p->D / 4 + 256 - 1) / 256), (unsigned)p->S);
            moe_init_y_k<<<g4, 256, 0, st>>>(hy, y, *p);
        }
        if (bm == 16) {
            if (!p->planar) { hcg_moe_gu_k<WNP, 16, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WNP, 16, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            else { hcg_moe_gu_k<WF, 16, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WF, 16, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            ds = 0;
        } else if (bm == 32) {
            if (!p->planar) { hcg_moe_gu_k<WNP, 32, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WNP, 32, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            else { hcg_moe_gu_k<WF, 32, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WF, 32, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            ds = 0;
        } else if (mode == 164) {
            if (!p->planar) { hcg_moe_gu_k<WNP, 64, 2, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WNP, 64, 2, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            else { hcg_moe_gu_k<WF, 64, 2, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WF, 64, 2, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            ds = 0;
        } else if (mode == 264) {
            if (!p->planar) { hcg_moe_gu_k<WNP, 64, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WNP, 64, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            else { hcg_moe_gu_k<WF, 64, 2, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WF, 64, 2, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            ds = 0;
        } else if (mode == 364) {
            if (!p->planar) { hcg_moe_gu_k<WNP, 64, 3, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WNP, 64, 3, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            else { hcg_moe_gu_k<WF, 64, 3, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p); hcg_moe_dn_k<WF, 64, 3, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p); }
            ds = 0;
        } else {
            if (!p->planar) {
                int8_t *dq = use_dn_i8 ? reinterpret_cast<int8_t *>(ctx->qx_slot[1]) : nullptr;
                float *ds_q = use_dn_i8 ? ctx->qscale_slot[1] : nullptr;
                float *gu_out = use_dn_i8 ? reinterpret_cast<float *>(dq) : hid;
                if (use_gu_i8) {
                    const float *xq = reinterpret_cast<const float *>(ctx->qx_slot[slot_gu]), *xs = ctx->qscale_slot[slot_gu];
                    if (use_dn_i8) hcg_moe_gu_k<WNP, 64, 3, 1, 1, 5, 1><<<gg, 256, 0, st>>>(tab, xq, gu_out, m, *p, xs, ds_q);
                    else           hcg_moe_gu_k<WNP, 64, 3, 1, 1, 5, 0><<<gg, 256, 0, st>>>(tab, xq, hid, m, *p, xs);
                } else if (WNP == 40 && p->gs == 64 && ((p->S >= 256 && mode != 500) || mode == 600)) {
                    if (use_dn_i8) hcg_moe_gu_k<WNP, 64, 3, 1, 1, 1, 1><<<gg, 256, 0, st>>>(tab, x, gu_out, m, *p, nullptr, ds_q);
                    else           hcg_moe_gu_k<WNP, 64, 3, 1, 1, 1, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                } else if (WNP == 40 && p->gs == 64 && mode != 500) {
                    if (use_dn_i8) hcg_moe_gu_k<WNP, 64, 2, 0, 1, 1, 1><<<gg, 256, 0, st>>>(tab, x, gu_out, m, *p, nullptr, ds_q);
                    else           hcg_moe_gu_k<WNP, 64, 2, 0, 1, 1, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                } else {
                    if (p->S >= 256) {
                        if (use_dn_i8) hcg_moe_gu_k<WNP, 64, 3, 1, 0, 1, 1><<<gg, 256, 0, st>>>(tab, x, gu_out, m, *p, nullptr, ds_q);
                        else           hcg_moe_gu_k<WNP, 64, 3, 1, 0, 1, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                    } else {
                        if (use_dn_i8) hcg_moe_gu_k<WNP, 64, 2, 0, 0, 1, 1><<<gg, 256, 0, st>>>(tab, x, gu_out, m, *p, nullptr, ds_q);
                        else           hcg_moe_gu_k<WNP, 64, 2, 0, 0, 1, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                    }
                }
                if (ds > 0) {
                    for (int col0 = 0; col0 < p->D; col0 += ds) {
                        int dsn = p->D - col0 < ds ? p->D - col0 : ds;
                        dim3 gds((unsigned)((dsn + 2 * TCG_BN - 1) / (2 * TCG_BN)), (unsigned)tmax);
                        hcg_moe_dn_k<WNP, 64, 2, 0><<<gds, 256, 0, st>>>(tab, hid, m, *p, col0, dsn);
                        if (dsn == 256) moe_rows_sum4_k<64><<<dim3(1u, (unsigned)p->S), 64, 0, st>>>(w, hid, hy, y, m, *p, col0, dsn);
                        else            moe_rows_sum4_k<256><<<dim3((unsigned)((dsn / 4 + 255) / 256), (unsigned)p->S), 256, 0, st>>>(w, hid, hy, y, m, *p, col0, dsn);
                    }
                } else if (can_fuse) {
                    if (use_dn_i8) {
                        if (mode == 704 || (mode == 0 && moe_dn_i8_on() == 3))
                            hcg_moe_dn_k<WNP, 64, 3, 0, 1, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, w, y, dq, ds_q);
                        else if (mode == 703 || (mode == 0 && moe_dn_i8_on() == 2))
                            hcg_moe_dn_k<WNP, 64, 3, 1, 1, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, w, y, dq, ds_q);
                        else
                            hcg_moe_dn_k<WNP, 64, 2, 0, 1, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, w, y, dq, ds_q);
                    } else hcg_moe_dn_k<WNP, 64, 2, 0, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, w, y);
                } else {
                    if (use_dn_i8) {
                        if (mode == 704 || (mode == 0 && moe_dn_i8_on() == 3))
                            hcg_moe_dn_k<WNP, 64, 3, 0, 0, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, nullptr, nullptr, dq, ds_q);
                        else if (mode == 703 || (mode == 0 && moe_dn_i8_on() == 2))
                            hcg_moe_dn_k<WNP, 64, 3, 1, 0, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, nullptr, nullptr, dq, ds_q);
                        else
                            hcg_moe_dn_k<WNP, 64, 2, 0, 0, 5, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, nullptr, nullptr, dq, ds_q);
                    } else hcg_moe_dn_k<WNP, 64, 2, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p);
                }
            } else {
                if (p->S >= 256) hcg_moe_gu_k<WF, 64, 3, 1><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                else hcg_moe_gu_k<WF, 64, 2, 0><<<gg, 256, 0, st>>>(tab, x, hid, m, *p);
                if (can_fuse) hcg_moe_dn_k<WF, 64, 2, 0, 1><<<gd, 256, 0, st>>>(tab, hid, m, *p, 0, 0, w, y);
                else hcg_moe_dn_k<WF, 64, 2, 0><<<gd, 256, 0, st>>>(tab, hid, m, *p);
                ds = 0;
            }
        }
        return cuda_ok(cudaGetLastError(), "chain moe rows launch") ? ((ds > 0 || can_fuse) ? 2 : 1) : 0;
    } else {
        dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)tmax), gd((unsigned)((p->D + TCG_BN - 1) / TCG_BN), (unsigned)tmax);
        tcg_moe_gu_k<WF><<<gg, 128, 0, st>>>(tab, x, hid, m, *p);
        tcg_moe_dn_k<WF><<<gd, 128, 0, st>>>(tab, hid, m, *p);
    }
    return cuda_ok(cudaGetLastError(), "chain moe rows launch");
}
template<int FAST = 1>
__device__ __forceinline__ float mg_s4(unsigned w, int i) {
#if Q36_MMA
    if (FAST) {
        unsigned u = i >= 4 ? (w >> 16) : w;
        int j = i & 3;
        unsigned m = j == 0 ? 0x0000000fu : j == 1 ? 0x000000f0u : j == 2 ? 0x00000f00u : 0x0000f000u;
        unsigned c = j == 0 ? 0x4b000008u : j == 1 ? 0x49000080u : j == 2 ? 0x47000800u : 0x45008000u;
        float b    = j == 0 ? -8388616.f  : j == 1 ? -524296.f   : j == 2 ? -32776.f    : -2056.f;
        return __fadd_rn(__uint_as_float(hcg_lop3_6a(u, m, c)), b);
    }
#endif
    return (float)((int)(w << (28 - 4 * i)) >> 28);
}
template<int FAST = 1>
__device__ __forceinline__ float mg_s8(unsigned w, int i) {
#if Q36_MMA
    if (FAST) {
        unsigned u = i >= 2 ? (w >> 16) : w;
        int hi = i & 1;
        return __fadd_rn(__uint_as_float(hcg_lop3_6a(u, hi ? 0x0000ff00u : 0x000000ffu, hi ? 0x47008000u : 0x4b000080u)),
                         hi ? -32896.f : -8388736.f);
    }
#endif
    return (float)((int)(w << (24 - 8 * i)) >> 24);
}
template<int FAST = 1>
__device__ __forceinline__ float mg_dot4w(unsigned w, const float4 a, const float4 b) {
    return a.x * mg_s4<FAST>(w, 0) + a.y * mg_s4<FAST>(w, 1) + a.z * mg_s4<FAST>(w, 2) + a.w * mg_s4<FAST>(w, 3) +
           b.x * mg_s4<FAST>(w, 4) + b.y * mg_s4<FAST>(w, 5) + b.z * mg_s4<FAST>(w, 6) + b.w * mg_s4<FAST>(w, 7);
}
template<int FAST = 1>
__device__ __forceinline__ float mg_dot8w(unsigned w, const float4 a) {
    return a.x * mg_s8<FAST>(w, 0) + a.y * mg_s8<FAST>(w, 1) + a.z * mg_s8<FAST>(w, 2) + a.w * mg_s8<FAST>(w, 3);
}
/* one 16-byte step q of a row against the staged row: 16 int8 or 32 int4 weights */
template<int FMT, int FAST = 1>
__device__ __forceinline__ float mg_step(uint4 v, int q, const float4 *xs) {
    if (FMT == 1) {
        int b = q * 4;
        return mg_dot8w<FAST>(v.x, xs[mgx(b)]) + mg_dot8w<FAST>(v.y, xs[mgx(b + 1)]) +
               mg_dot8w<FAST>(v.z, xs[mgx(b + 2)]) + mg_dot8w<FAST>(v.w, xs[mgx(b + 3)]);
    }
    if (FAST) {
        const float4 *xp = xs + q * 9;
        return mg_dot4w<1>(v.x, xp[0], xp[1]) + mg_dot4w<1>(v.y, xp[2], xp[3]) +
               mg_dot4w<1>(v.z, xp[4], xp[5]) + mg_dot4w<1>(v.w, xp[6], xp[7]);
    }
    int b = q * 8;
    return mg_dot4w<0>(v.x, xs[mgx(b)], xs[mgx(b + 1)]) + mg_dot4w<0>(v.y, xs[mgx(b + 2)], xs[mgx(b + 3)]) +
           mg_dot4w<0>(v.z, xs[mgx(b + 4)], xs[mgx(b + 5)]) + mg_dot4w<0>(v.w, xs[mgx(b + 6)], xs[mgx(b + 7)]);
}
/* gate and up: block (b, s) stages row s once and takes units u = k * I + o (slot k's row o),
 * a unit lpr lanes; hid[s*K + k][o] = silu(gate . x) * (up . x) */
template<int FMT, int FAST = 1>
__global__ static void __launch_bounds__(256) moe_gv_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr) {
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    int s = blockIdx.y, tid = threadIdx.x;
    size_t xb = (size_t)p.x_off + (size_t)s * p.x_row;
    for (int i = tid; i < p.D / 4; i += 256) xs[mgx(i)] = make_float4(x[xb + 4 * i], x[xb + 4 * i + 1], x[xb + 4 * i + 2], x[xb + 4 * i + 3]);
    if (tid < p.K) {
        int e = ids[p.i_off + s * p.i_row + tid];
        int on = e >= 0 && tab[p.t_off + e].g != nullptr;
        kl[tid] = on;
        if (on) ke[tid] = tab[p.t_off + e];
    }
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.D / per, ng = FMT == 4 ? (p.D + p.gs - 1) / p.gs : 1;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g = 0.f, uu = 0.f;
        if (live) {
            const uint4 *wg = (const uint4 *)ke[k].g + (size_t)o * nq, *wu = (const uint4 *)ke[k].u + (size_t)o * nq;
            for (int q = ql; q < nq; q += lpr) {
                uint4 vg = wg[q], vu = wu[q];
                if (FMT == 4) {
                    int gi = o * ng + (FAST && p.gs == 64 ? (q >> 1) : (q * 32) / p.gs);
                    g += mg_step<FMT, FAST>(vg, q, xs) * ke[k].gs[gi]; uu += mg_step<FMT, FAST>(vu, q, xs) * ke[k].us[gi];
                } else { g += mg_step<FMT, FAST>(vg, q, xs); uu += mg_step<FMT, FAST>(vu, q, xs); }
            }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) {
            if (FMT != 4) { g *= ke[k].gs[o]; uu *= ke[k].us[o]; }
            hid[((size_t)s * p.K + k) * p.I + o] = (g / (1.f + expf(-g))) * uu;
        }
    }
}
/* down: block (pair j, tile) stages pair j's hidden row and takes the tile's rows, a row
 * lpr lanes: hid[S*K + j][o] = down_e[o] . hid[j] */
template<int FMT, int FAST = 1>
__global__ static void __launch_bounds__(256) moe_gv_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles) {
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    int tid = threadIdx.x;
    const float *hr = hid + (size_t)j * p.I;
    for (int i = tid; i < p.I / 4; i += 256) xs[mgx(i)] = make_float4(hr[4 * i], hr[4 * i + 1], hr[4 * i + 2], hr[4 * i + 3]);
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.I / per, ng = FMT == 4 ? (p.I + p.gs - 1) / p.gs : 1;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        int oc = min(o, p.D - 1);
        float v = 0.f;
        if (live) {
            const uint4 *wd = (const uint4 *)ex.d + (size_t)oc * nq;
            for (int q = ql; q < nq; q += lpr) {
                float d = mg_step<FMT, FAST>(wd[q], q, xs);
                int gi = FAST && p.gs == 64 ? (q >> 1) : (q * 32) / p.gs;
                v += FMT == 4 ? d * ex.ds[oc * ng + gi] : d;
            }
        }
        v = mg_lanes_sum(v, lpr);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = FMT != 4 ? v * ex.ds[oc] : v;
    }
}
template<int FMT>
static int moe_gv_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    int l0 = moe_gv_lanes(FMT, p->D), l1 = moe_gv_lanes(FMT, p->I), fast = gemv_i2f_fast_on();
    int upw = 8 * (32 / l0), nwg = (p->K * p->I + upw - 1) / upw;   /* units a block */
    if (nwg > 1024) nwg = 1024;
    if (fast) moe_gv_gu_k<FMT, 1><<<dim3((unsigned)nwg, (unsigned)p->S), 256, moe_gv_smem(p->D), st>>>(tab, x, ids, hid, *p, l0);
    else      moe_gv_gu_k<FMT, 0><<<dim3((unsigned)nwg, (unsigned)p->S), 256, moe_gv_smem(p->D), st>>>(tab, x, ids, hid, *p, l0);
    int rpp = 8 * (32 / l1), tiles = (p->D + rpp - 1) / rpp;   /* a down tile: one pass of the block */
    uint64_t nb = (uint64_t)p->S * p->K * tiles;
    unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
    if (fast) moe_gv_dn_k<FMT, 1><<<dim3(gx, gy), 256, moe_gv_smem(p->I), st>>>(tab, ids, hid, *p, l1, tiles);
    else      moe_gv_dn_k<FMT, 0><<<dim3(gx, gy), 256, moe_gv_smem(p->I), st>>>(tab, ids, hid, *p, l1, tiles);
    return cuda_ok(cudaGetLastError(), "chain moe gv launch");
}
extern "C" int coli_cuda_qwen36_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream, size_t hid_floats) {
    if (fault_injected()) return 0;
    if (!tab || !ids || !hid || !p || p->S < 1 || p->K < 1 || p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->act) return 0;

    const int layout_rows = p->lay_S ? p->lay_S : p->S;
    if (p->lay_S < 0 || p->lay_s0 < 0 || p->lay_s0 > layout_rows - p->S ||
        ((p->parts & 1) && (p->S != layout_rows || p->lay_s0))) return 0;
    DeviceContext *ctx = find_ctx(device);
    const bool tiles = cc_moe_tiled_layout(layout_rows, p, x);
    /* sm_70, sm_75: a prompt chunk's experts on the general kernels' f16 tiles, planar rows too (tiles is the test the
     * choice below makes, so the parts of a call go the same way as before); a decode step's stay here */
    if (!ctx || !ctx->qwen36_active || p->fmt != 4 || p->gs != 64 || (tiles && hcg_ok(ctx) && !q36_hcg_ok(ctx)))
        return hid_floats >= cc_moe_hid_floats(layout_rows, p->K, p->D, p->I, p->E) &&
               coli_cuda_moe_async(device, tab, x, ids, w, hid, y, hy, p, stream);
    if (!cc_moe_tiled_hid_fits(layout_rows, p, hid_floats)) return 0;
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const bool f16 = tiles && q36_hcg_ok(ctx) && p->D % HCG_BK == 0 && p->I % HCG_BK == 0;
    const bool rows = f16 || (tiles && tcg_ok(ctx));
    if (p->planar && !f16) return 0;
    size_t sort_floats = rows ? cc_moe_sort_floats(layout_rows, p->K, p->E) : 0;
    MoeSort m = qwen36_cuda::moe_sort_of(hid, p);
    float *fhid = hid + sort_floats;
    int sum4_ok = (p->parts & 2) && w && y && (p->h_off < 0 || (p->h_off % 4 == 0 && hy && ((uintptr_t)hy & 15) == 0)) &&
                  p->K <= 32 && p->D % 4 == 0 && p->y_off % 4 == 0 && p->y_row % 4 == 0 &&
                  ((uintptr_t)y & 15) == 0 && ((uintptr_t)fhid & 15) == 0;
    int ok = 1;
    if (p->parts & 1) {
        if (!x) return 0;
        ok = rows ? qwen36_cuda::moe_rows_launch<4>(ctx, tab, x, ids, w, fhid, y, hy, m, p, st, f16, sum4_ok)
           : moe_gv_ok(p) ? qwen36_cuda::moe_gv_launch<4>(tab, x, ids, hid, p, st)
           : moe_launch<4>(tab, x, ids, hid, p, st);
        if (!ok) return 0;
    }
    if ((p->parts & 2) && ok != 2) {
        if (!w || !y || (p->h_off >= 0 && !hy)) return 0;
        if (rows && sum4_ok) {
            dim3 g4((unsigned)((p->D / 4 + 255) / 256), (unsigned)p->S);
            moe_rows_sum4_k<256><<<g4, 256, 0, st>>>(w, fhid, hy, y, m, *p);
        } else if (!rows && sum4_ok && gemv_i2f_fast_on()) {
            dim3 g4((unsigned)((p->D / 4 + 63) / 64), (unsigned)p->S);
            moe_sum4_k<<<g4, 64, 0, st>>>(tab, ids, w, hid, hy, y, *p);
        } else {
            dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
            if (rows) moe_rows_sum_k<<<g, 256, 0, st>>>(w, fhid, hy, y, m, *p);
            else moe_sum_k<<<g, 256, 0, st>>>(tab, ids, w, hid, hy, y, *p);
        }
        if (!cuda_ok(cudaGetLastError(), "chain moe sum launch")) return 0;
    }
    return 1;
}

#undef Q36_MMA
}  // namespace qwen36_cuda
#else
extern "C" void coli_cuda_qx_invalidate(int, const float *, size_t) {}
extern "C" int coli_cuda_qx_prepare(int, const float *, int, int, int8_t **, float **, int, int) { return 0; }
extern "C" int coli_cuda_tensor_swiglu_async(ColiCudaTensor *, ColiCudaTensor *, float *, const float *, int, void *) { return 0; }
extern "C" int coli_cuda_tensor_swiglu_weights_async(ColiCudaTensor *, ColiCudaTensor *, float *, const float *, int, void *, int) { return 0; }
extern "C" int coli_cuda_qwen36_gemm_async(ColiCudaTensor *t, float *y, const float *x, int S, void *stream) {
    return coli_cuda_tensor_gemm_async(t, y, x, S, stream);
}
extern "C" int coli_cuda_qwen36_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                         float *hid, float *y, const float *hy, const CcMoe *p, void *stream, size_t hid_floats) {
    return p && hid_floats >= cc_moe_hid_floats(p->lay_S ? p->lay_S : p->S, p->K, p->D, p->I, p->E) &&
           coli_cuda_moe_async(device, tab, x, ids, w, hid, y, hy, p, stream);
}
#endif

/* ==== resident-pipeline primitives (Inc.0, 2026-07-13) ====
 * Device-side building blocks so the residual stream can stay on the layer's
 * home device across a whole layer. Control flow stays on CPU; only the data
 * plane lives here. All entry points take DEVICE pointers (no transfers) —
 * the caller owns staging via the pipe buffer API below. */

__global__ static void pipe_rmsnorm_rows(float *y,const float *x,const float *w,
                                         int D,float eps,int xstride,int ystride){
    const float *xr=x+(size_t)blockIdx.x*xstride; float *yr=y+(size_t)blockIdx.x*ystride;
    __shared__ double sh[256];
    double a=0; for(int i=threadIdx.x;i<D;i+=blockDim.x){ double v=xr[i]; a+=v*v; }
    sh[threadIdx.x]=a; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
    float r=rsqrtf((float)(sh[0]/D)+eps);
    for(int i=threadIdx.x;i<D;i+=blockDim.x) yr[i]=xr[i]*r*w[i];
}

/* RoPE interleaved, identical math to glm.c rope_interleave. One block per row;
 * row layout: v + row*stride + offset holds R floats. pos index = row/heads
 * (heads=1 for k_rot rows, heads=H for [S,H,qh] query rows). */
__global__ static void pipe_rope_rows(float *v,const int *pos,int pos_base,int stride,
                                      int offset,int R,int heads,float theta){
    float *p=v+(size_t)blockIdx.x*stride+offset;
    int half=R/2, ps=pos?pos[blockIdx.x/heads]:pos_base+(int)(blockIdx.x/heads);
    __shared__ float in[256];
    for(int j=threadIdx.x;j<R;j+=blockDim.x) in[j]=p[j];
    __syncthreads();
    for(int j=threadIdx.x;j<half;j+=blockDim.x){
        float inv=__powf(theta,-2.0f*j/R);
        float ang=ps*inv, cs=__cosf(ang), sn=__sinf(ang);
        float a=in[2*j], b=in[2*j+1];
        p[j]=a*cs-b*sn; p[half+j]=b*cs+a*sn;
    }
}

__global__ static void pipe_add_n(float *x,const float *t,size_t n){
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]+=t[i];
}

/* Fixed-order partial merge: block b adds partial row b into x row rows[b].
 * Target rows are unique by construction (CPU pre-sums per token), so no
 * atomics — the 9.20.7 lesson. */
__global__ static void pipe_rows_add(float *x,const float *partial,const int *rows,
                                     int D){
    float *xr=x+(size_t)rows[blockIdx.x]*D;
    const float *pr=partial+(size_t)blockIdx.x*D;
    for(int i=threadIdx.x;i<D;i+=blockDim.x) xr[i]+=pr[i];
}

/* scratch persistente per (device,slot): cresce e resta — niente cudaMalloc/Free
 * per layer (78 x ~10 alloc/richiesta erano puro churn). */
extern "C" float *coli_cuda_pipe_scratch(int device,int slot,size_t bytes){
    DeviceContext *ctx=find_ctx(device);
    if(slot<0||slot>=27||!select_ctx(ctx)) return NULL;
    if(!reserve(&ctx->pipe_buf[slot],&ctx->pipe_cap[slot],bytes)) return NULL;
    return ctx->pipe_buf[slot];
}
/* Ledger (ledger_map.h): what the engine calls its next allocations on this thread
 * (kind "weight", "cache" or "buffer"; a NULL name: the backend's own), and the end of
 * a decode step, which writes the map and opens or closes COLI_LEDGER_WINDOW. */
extern "C" void coli_cuda_ledger_label(const char *kind,const char *name){coli_ledger::set_label(kind,name);}
extern "C" void coli_cuda_ledger_step(void){
    const int edge=coli_ledger::step("cuda");
    if(!edge) return;
    for(int i=0;i<g_nctx;i++) if(select_ctx(&g_ctx[i])) (void)cudaDeviceSynchronize();
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))   /* the map is off under HIP: no edge */
    (void)(edge>0?cudaProfilerStart():cudaProfilerStop());
#endif
    std::fprintf(stderr,"[LEDGER] window %s after decode step %lld\n",edge>0?"opened":"closed",coli_ledger::map().steps);
}
extern "C" void *coli_cuda_pipe_alloc(int device,size_t bytes){
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return NULL;
    void *p=NULL;
    if(!cuda_ok(cudaMalloc(&p,bytes),"pipe alloc")) return NULL;
    coli_ledger::add(p,bytes,coli_ledger::kind("buffer"),coli_ledger::name("pipe"),{(long long)bytes},"uint8");
    return p;
}
extern "C" void coli_cuda_pipe_free(int device,void *p){
    DeviceContext *ctx=find_ctx(device); if(!p||!select_ctx(ctx)) return;
    cudaFree(p);
}
extern "C" int coli_cuda_pipe_upload(int device,void *dst,const void *src,size_t bytes){
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    return cuda_ok(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice),"pipe upload");
}
extern "C" int coli_cuda_pipe_download(int device,const void *src,void *dst,size_t bytes){
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    return cuda_ok(cudaMemcpy(dst,src,bytes,cudaMemcpyDeviceToHost),"pipe download");
}
extern "C" int coli_cuda_pipe_rmsnorm(int device,float *y_dev,const float *x_dev,
                                      const float *w_dev,int S,int D,float eps){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device);
    if(S<1||D<1||!select_ctx(ctx)) return 0;
    pipe_rmsnorm_rows<<<S,256>>>(y_dev,x_dev,w_dev,D,eps,D,D);
    return cuda_ok(cudaGetLastError(),"pipe rmsnorm");
}
extern "C" int coli_cuda_pipe_rmsnorm_s(int device,float *y_dev,const float *x_dev,
                                        const float *w_dev,int S,int D,float eps,
                                        int xstride,int ystride){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device);
    if(S<1||D<1||xstride<D||ystride<D||!select_ctx(ctx)) return 0;
    pipe_rmsnorm_rows<<<S,256>>>(y_dev,x_dev,w_dev,D,eps,xstride,ystride);
    return cuda_ok(cudaGetLastError(),"pipe rmsnorm strided");
}
extern "C" int coli_cuda_pipe_rope(int device,float *v_dev,const int *pos_dev,
                                   int rows,int stride,int offset,int R,int heads,
                                   float theta){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device);
    if(rows<1||R<2||R>256||heads<1||!select_ctx(ctx)) return 0;
    pipe_rope_rows<<<rows,128>>>(v_dev,pos_dev,0,stride,offset,R,heads,theta);
    return cuda_ok(cudaGetLastError(),"pipe rope");
}
extern "C" int coli_cuda_pipe_rope_base(int device,float *v_dev,int pos_base,int rows,
                                        int stride,int offset,int R,int heads,float theta){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device);
    if(rows<1||R<2||R>256||heads<1||!select_ctx(ctx)) return 0;
    pipe_rope_rows<<<rows,128>>>(v_dev,NULL,pos_base,stride,offset,R,heads,theta);
    return cuda_ok(cudaGetLastError(),"pipe rope base");
}
/* ---- device router (#431 PR-A) -------------------------------------------
 * Router for one decode row, entirely on the layer's home device: logits GEMV
 * (E x D, tiny) + sigmoid, bias-augmented top-K selection, route-level TOPP
 * truncation, norm_topk and routed_scale — a float-faithful clone of moe()'s
 * plain routing path (colibri.c FASE A). Selection runs single-thread so the
 * argmax order, tie-breaking (strict >, lowest index wins) and weight math
 * match the CPU reference exactly; only the dot/expf rounding can differ,
 * which is the documented kernel-family divergence class (#100/#163).
 * Results are packed [idx[K] | w[K] | keff] in one scratch buffer and read
 * back with a single tiny D2H. */
__global__ void pipe_router_logits(const float *__restrict__ x,
                                   const float *__restrict__ W,
                                   const float *__restrict__ bias,
                                   int D, float *logit, float *choice){
    int e = blockIdx.x;
    const float *w = W + (size_t)e*D;
    float acc = 0.f;
    for(int i=threadIdx.x; i<D; i+=blockDim.x) acc += x[i]*w[i];
    __shared__ float sh[128];
    sh[threadIdx.x]=acc; __syncthreads();
    for(int s=blockDim.x>>1; s>0; s>>=1){
        if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s];
        __syncthreads();
    }
    if(!threadIdx.x){
        float lg = 1.f/(1.f+expf(-sh[0]));
        logit[e]=lg; choice[e]=lg+bias[e];
    }
}
__global__ void pipe_router_select(const float *__restrict__ logit,
                                   const float *__restrict__ choice, int E,
                                   int Ksel, float topp, int norm_topk,
                                   float routed_scale, char *out){
    if(threadIdx.x||blockIdx.x) return;
    int   *idx = (int*)out;
    float *w   = (float*)(out + Ksel*sizeof(int));
    int   *keff= (int*)(out + Ksel*(sizeof(int)+sizeof(float)));
    for(int kk=0;kk<Ksel;kk++){
        int best=-1; float bv=-1e30f;
        for(int e=0;e<E;e++){ int tk=0; for(int j=0;j<kk;j++) if(idx[j]==e){tk=1;break;}
            if(!tk && choice[e]>bv){bv=choice[e];best=e;} }
        idx[kk]=best; w[kk]=logit[best];
    }
    int Ke=Ksel;
    if(topp>0.f && topp<1.f){
        for(int a=1;a<Ksel;a++){ int ii=idx[a]; float ww=w[a]; int b=a-1;
            while(b>=0 && w[b]<ww){ w[b+1]=w[b]; idx[b+1]=idx[b]; b--; } w[b+1]=ww; idx[b+1]=ii; }
        float tot=1e-20f; for(int kk=0;kk<Ksel;kk++) tot+=w[kk];
        float cum=0.f; for(int kk=0;kk<Ksel;kk++){ cum+=w[kk]; if(cum>=topp*tot){ Ke=kk+1; break; } }
    }
    if(norm_topk){ float sm=0.f; for(int kk=0;kk<Ke;kk++) sm+=w[kk]; sm+=1e-20f;
                   for(int kk=0;kk<Ke;kk++) w[kk]/=sm; }
    for(int kk=0;kk<Ke;kk++) w[kk]*=routed_scale;
    *keff=Ke;
}
extern "C" int coli_cuda_pipe_router(int device,const float *x_dev,
        const void *rw_dev,const void *rb_dev,int D,int E,int Ksel,
        float topp,int norm_topk,float routed_scale,
        int *idx_host,float *w_host,int *keff_host){
    DeviceContext *ctx=find_ctx(device);
    if(!x_dev||!rw_dev||!rb_dev||D<1||E<1||E>4096||Ksel<1||Ksel>64||!select_ctx(ctx)) return 0;
    size_t pack=(size_t)Ksel*(sizeof(int)+sizeof(float))+sizeof(int);
    float *logit=coli_cuda_pipe_scratch(device,22,(size_t)E*sizeof(float));
    float *chc  =coli_cuda_pipe_scratch(device,23,(size_t)E*sizeof(float));
    char  *out  =(char*)coli_cuda_pipe_scratch(device,24,pack);
    if(!logit||!chc||!out) return 0;
    pipe_router_logits<<<E,128>>>(x_dev,(const float*)rw_dev,(const float*)rb_dev,D,logit,chc);
    pipe_router_select<<<1,1>>>(logit,chc,E,Ksel,topp,norm_topk,routed_scale,out);
    if(!cuda_ok(cudaGetLastError(),"pipe router launch")) return 0;
    char buf[64*(sizeof(int)+sizeof(float))+sizeof(int)];
    if(!cuda_ok(cudaMemcpy(buf,out,pack,cudaMemcpyDeviceToHost),"pipe router readback")) return 0;
    memcpy(idx_host,buf,(size_t)Ksel*sizeof(int));
    memcpy(w_host,buf+Ksel*sizeof(int),(size_t)Ksel*sizeof(float));
    memcpy(keff_host,buf+Ksel*(sizeof(int)+sizeof(float)),sizeof(int));
    return 1;
}
/* ---- resident expert-group accumulation (#431 PR-C0) ----------------------
 * Decode-time (S=1) expert groups without the host round-trip: the input row
 * is P2P'd from the layer's home device, the group runs through the grouped-W4
 * kernels on its own stream, the down-projection outputs are weighted and
 * reduced ON DEVICE (fixed expert order), and the device's partial sum is
 * peer-pushed into a per-issue slot on the home device. take() makes the home
 * legacy stream wait on every issue event and reduces the slots in issue order
 * — deterministic, no atomics, no host bytes. The CPU tier overlaps with all
 * of it exactly as before. */
__global__ static void bcast_row(float *dst,const float *src,int count,int D){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<D;i+=gridDim.x*blockDim.x){
        float v=src[i];
        for(int c=0;c<count;c++) dst[(size_t)c*D+i]=v;
    }
}
__global__ static void weighted_sum_rows(float *out,const float *y,const float *w,
                                         int count,int D){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<D;i+=gridDim.x*blockDim.x){
        float acc=0.f;
        for(int c=0;c<count;c++) acc+=w[c]*y[(size_t)c*D+i];   /* fixed order */
        out[i]=acc;
    }
}
__global__ static void sum_slots(float *dst,const float *slots,int n,int D){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<D;i+=gridDim.x*blockDim.x){
        float acc=0.f;
        for(int s=0;s<n;s++) acc+=slots[(size_t)s*D+i];        /* issue order */
        dst[i]=acc;
    }
}
extern "C" int coli_cuda_expert_group_resident_issue(ColiCudaTensor *const *gates,
        ColiCudaTensor *const *ups, ColiCudaTensor *const *downs,
        const float *weights, int count,
        int home_device, const float *x_src_dev, float *partial_slot_dev){
    if(!gates||!ups||!downs||!weights||count<1||count>64||!x_src_dev||!partial_slot_dev) return 0;
    ColiCudaTensor *first=gates[0]; if(!first) return 0;
    for(int i=0;i<count;i++)   /* the block formats: the chain's GEMVs only */
        if((gates[i]&&gates[i]->fmt>=100)||(ups[i]&&ups[i]->fmt>=100)||(downs[i]&&downs[i]->fmt>=100)) return 0;
    int device=first->device,D=first->I,I=first->O;
    GroupDesc host[64];
    int total=0,all_s4=1;
    for(int c=0;c<count;c++){
        ColiCudaTensor *g=gates[c],*u=ups[c],*d=downs[c];
        if(!g||!u||!d||g->device!=device||u->device!=device||d->device!=device||
           g->I!=D||u->I!=D||g->O!=I||u->O!=I||d->I!=I||d->O!=D) return 0;
        host[c]={g->weights,u->weights,d->weights,g->scales,u->scales,d->scales,
                 g->fmt,u->fmt,d->fmt,1,total,
                 g->gs,u->gs,d->gs};
        all_s4&=g->fmt==2&&u->fmt==2&&d->fmt==2;
        total++;
    }
    if(!all_s4) return 0;                       /* resident path: per-row int4 only */
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    if(!prepare_group_weights(ctx,gates,ups,downs,count,host)) return 0;
    if(!ctx->ev_done_ok){
        if(!cuda_ok(cudaEventCreateWithFlags(&ctx->ev_done,cudaEventDisableTiming),
                    "resident group event")) return 0;
        ctx->ev_done_ok=1;
    }
    /* size for the 64-expert cap, not for `count`: reserve() reallocs on growth,
     * and a realloc here could free a buffer the PREVIOUS layer's still-queued
     * async work on this stream reads. Fixed caps make re-issue realloc-free. */
    size_t xb=(size_t)64*D*sizeof(float), ib=(size_t)64*I*sizeof(float);
    if(!reserve(&ctx->x,&ctx->x_cap,xb)||!reserve(&ctx->y,&ctx->y_cap,xb)||
       !reserve(&ctx->gate,&ctx->gate_cap,ib)||!reserve(&ctx->up,&ctx->up_cap,ib)||
       !reserve(&ctx->ac,&ctx->ac_cap,(size_t)(D+64)*sizeof(float))||
       !reserve_bytes(&ctx->group_desc,&ctx->group_desc_cap,(size_t)64*sizeof(GroupDesc)))
        return 0;
    float *w_dev=ctx->ac+D, *partial_local=ctx->ac;
    if(!cuda_ok(cudaMemcpyAsync(ctx->group_desc,host,(size_t)count*sizeof(GroupDesc),
                                cudaMemcpyHostToDevice,ctx->stream),"resident group desc")||
       !cuda_ok(cudaMemcpyAsync(w_dev,weights,(size_t)count*sizeof(float),
                                cudaMemcpyHostToDevice,ctx->stream),"resident group weights"))
        return 0;
    /* input row: P2P from the home device. The caller guarantees x_src_dev is
     * materialized (the pre-moe nrm download already synced the home stream). */
    if(!cuda_ok(cudaMemcpyPeerAsync(ctx->x,device,x_src_dev,home_device,
                                    (size_t)D*sizeof(float),ctx->stream),"resident group x p2p"))
        return 0;
    bcast_row<<<64,256,0,ctx->stream>>>(ctx->x,ctx->x,count,D);   /* row 0 -> rows 1..count-1 (in-place safe: row 0 rewritten with itself) */
    GroupDesc *dev=(GroupDesc*)ctx->group_desc;
    dim3 hg((unsigned)I,1,(unsigned)count),og((unsigned)D,1,(unsigned)count);
    grouped_hidden_w4_dual<<<hg,256,0,ctx->stream>>>(ctx->gate,ctx->up,ctx->x,dev,I,D);  /* silu fused in epilogue */
    grouped_down_w4<<<og,256,0,ctx->stream>>>(ctx->y,ctx->gate,dev,D,I);
    weighted_sum_rows<<<48,256,0,ctx->stream>>>(partial_local,ctx->y,w_dev,count,D);
    if(!cuda_ok(cudaMemcpyPeerAsync(partial_slot_dev,home_device,partial_local,device,
                                    (size_t)D*sizeof(float),ctx->stream),"resident partial p2p"))
        return 0;
    if(!cuda_ok(cudaEventRecord(ctx->ev_done,ctx->stream),"resident event record")) return 0;
    return cuda_ok(cudaGetLastError(),"resident group launch");
}
extern "C" int coli_cuda_expert_group_resident_take(int home_device,const int *devices,int n_issued,
                                           float *slots_dev,float *acc_dev,int D){
    if(n_issued<1||!slots_dev||!acc_dev||D<1) return 0;
    DeviceContext *home=find_ctx(home_device); if(!select_ctx(home)) return 0;
    for(int i=0;i<n_issued;i++){
        DeviceContext *src=find_ctx(devices[i]);
        if(!src||!src->ev_done_ok) return 0;
        if(!cuda_ok(cudaStreamWaitEvent(0,src->ev_done,0),"resident take wait")) return 0;
    }
    sum_slots<<<48,256>>>(acc_dev,slots_dev,n_issued,D);          /* legacy stream: ordered with pipe_* */
    return cuda_ok(cudaGetLastError(),"resident take reduce");
}
extern "C" int coli_cuda_pipe_copy2d(int device,float *dst,int dpitch,const float *src,
                                     int spitch,int width,int height){
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    return cuda_ok(cudaMemcpy2D(dst,(size_t)dpitch*4,src,(size_t)spitch*4,
        (size_t)width*4,height,cudaMemcpyDeviceToDevice),"pipe copy2d");
}
/* attention batch + fused o_proj with DEVICE-resident q/latent/rope: the whole
 * upstream projection chain stayed on this device, so nothing is uploaded here.
 * Only the final [S,O] projection is downloaded to host. */
extern "C" int coli_cuda_attention_project_batch_dev(ColiCudaTensor *w,ColiCudaTensor *proj,
        float *out,const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale){
    if (fault_injected()) return 0;
    if(!absorb_fmt_ok(w)||!proj||!out||!q_dev||!latent_dev||!rope_dev||S<1||H<1||Q<1||R<1||V<1||
       K<1||K>512||T<S||T>8192||w->I!=K||w->O!=H*(Q+V)||
       proj->device!=w->device||proj->I!=H*V)return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t cb=(size_t)S*H*V*sizeof(float);
    if(!reserve(&dc->ac,&dc->ac_cap,cb))return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_batch_kernel<<<dim3(H,S),256,shared,dc->stream>>>(dc->ac,q_dev,latent_dev,
        rope_dev,w->weights,w->scales,w->fmt,S,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"pipe attention launch"))return 0;
    size_t ob=(size_t)S*proj->O*sizeof(float);
    if(!reserve(&dc->y,&dc->y_cap,ob))return 0;
    coli_launch(quant_matmul, dim3(proj->O,S),256,0,dc->stream, dc->y,dc->ac,proj->weights,
        proj->scales,proj->fmt,S,proj->I,proj->O,row_bytes(proj->fmt,proj->I),proj->gs,proj->ng);
    if(!cuda_ok(cudaGetLastError(),"pipe o_proj launch"))return 0;
    if(!cuda_ok(cudaMemcpyAsync(out,dc->y,ob,cudaMemcpyDeviceToHost,dc->stream),"pipe attention download")||
       !cuda_ok(cudaStreamSynchronize(dc->stream),"pipe attention sync"))return 0;
    return 1;
}
extern "C" int coli_cuda_pipe_silu_mul(int device,float *gate_dev,const float *up_dev,
                                       size_t n){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device); if(!n||!select_ctx(ctx)) return 0;
    silu_mul<<<(unsigned)((n+255)/256),256>>>(gate_dev,up_dev,n);
    return cuda_ok(cudaGetLastError(),"pipe silu mul");
}
extern "C" int coli_cuda_pipe_add(int device,float *x_dev,const float *t_dev,size_t n){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device); if(!n||!select_ctx(ctx)) return 0;
    pipe_add_n<<<(unsigned)((n+255)/256),256>>>(x_dev,t_dev,n);
    return cuda_ok(cudaGetLastError(),"pipe add");
}
extern "C" int coli_cuda_pipe_rows_add(int device,float *x_dev,const float *partial_dev,
                                       const int *rows_dev,int nrows,int D){
    if (fault_injected()) return 0;
    DeviceContext *ctx=find_ctx(device); if(nrows<1||D<1||!select_ctx(ctx)) return 0;
    pipe_rows_add<<<nrows,256>>>(x_dev,partial_dev,rows_dev,D);
    return cuda_ok(cudaGetLastError(),"pipe rows add");
}
/* GEMM with device-resident activations: same quant_matmul kernel as
 * coli_cuda_matmul, zero host transfers. */
extern "C" int coli_cuda_pipe_gemm(ColiCudaTensor *t,float *y_dev,const float *x_dev,
                                   int S){
    if (fault_injected()) return 0;
    if(!t||S<1) return 0;
    DeviceContext *ctx=find_ctx(t->device); if(!select_ctx(ctx)) return 0;
    if(t->fmt>=100) return bd_tensor_gemv(ctx,t,y_dev,x_dev,S,0);
    dim3 grid((unsigned)t->O,(unsigned)S);
    coli_launch(quant_matmul, grid, 256, 0, 0, y_dev,x_dev,t->weights,t->scales,t->fmt,S,t->I,t->O,
        row_bytes(t->fmt,t->I),t->gs,t->ng);
    return cuda_ok(cudaGetLastError(),"pipe gemm");
}
/* copia diretta scheda->scheda (P2P se disponibile, altrimenti staging driver) */
extern "C" int coli_cuda_pipe_peer_copy(int dst_dev,float *dst,int src_dev,
                                        const float *src,size_t bytes){
    if(!dst||!src) return 0;
    if(dst_dev==src_dev){ DeviceContext *c=find_ctx(dst_dev); if(!select_ctx(c)) return 0;
        return cuda_ok(cudaMemcpy(dst,src,bytes,cudaMemcpyDeviceToDevice),"pipe intra copy"); }
    return cuda_ok(cudaMemcpyPeer(dst,dst_dev,src,src_dev,bytes),"pipe peer copy");
}
/* come attention_project_batch_dev ma l'uscita di o_proj RESTA sul device (out_dev). */
extern "C" int coli_cuda_attention_project_batch_dev_out(ColiCudaTensor *w,ColiCudaTensor *proj,
        float *out_dev,const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale){
    if (fault_injected()) return 0;
    if(!absorb_fmt_ok(w)||!proj||!out_dev||!q_dev||!latent_dev||!rope_dev||S<1||H<1||Q<1||R<1||V<1||
       K<1||K>512||T<S||T>8192||w->I!=K||w->O!=H*(Q+V)||
       proj->device!=w->device||proj->I!=H*V)return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t cb=(size_t)S*H*V*sizeof(float);
    if(!reserve(&dc->ac,&dc->ac_cap,cb))return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_batch_kernel<<<dim3(H,S),256,shared,dc->stream>>>(dc->ac,q_dev,latent_dev,
        rope_dev,w->weights,w->scales,w->fmt,S,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"pipe attention launch (dev out)"))return 0;
    coli_launch(quant_matmul, dim3(proj->O,S),256,0,dc->stream, out_dev,dc->ac,proj->weights,
        proj->scales,proj->fmt,S,proj->I,proj->O,row_bytes(proj->fmt,proj->I),proj->gs,proj->ng);
    if(!cuda_ok(cudaGetLastError(),"pipe o_proj launch (dev out)"))return 0;
    return cuda_ok(cudaStreamSynchronize(dc->stream),"pipe attention sync (dev out)");
}
/* absorb batch con TUTTO su device (q/latent/rope gia' residenti sulla scheda
 * dello shard, ctx resta sul device): il cuore della attention head-shardata
 * dentro il pipeline. Nessun trasferimento host. */
extern "C" int coli_cuda_attention_absorb_batch_dev(ColiCudaTensor *w,float *ctx_dev,
        const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale){
    if (fault_injected()) return 0;
    if(!absorb_fmt_ok(w)||!ctx_dev||!q_dev||!latent_dev||!rope_dev||S<1||H<1||Q<1||R<1||V<1||
       K<1||K>512||T<S||T>8192||w->I!=K||w->O!=H*(Q+V))return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_batch_kernel<<<dim3(H,S),256,shared,dc->stream>>>(ctx_dev,q_dev,latent_dev,
        rope_dev,w->weights,w->scales,w->fmt,S,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"pipe shard attention launch"))return 0;
    return cuda_ok(cudaStreamSynchronize(dc->stream),"pipe shard attention sync");
}
/* absorb per il DECODE con KV gia' residente: carica solo q (poche KB),
 * latent/rope arrivano dall'ombra device. ctx torna a host (S piccolo). */
extern "C" int coli_cuda_attention_absorb_kvdev(ColiCudaTensor *w,float *ctx,const float *q,
        const float *latent_dev,const float *rope_dev,int H,int Q,int R,int V,int K,int T,
        float scale){
    if (fault_injected()) return 0;
    if(!absorb_fmt_ok(w)||!ctx||!q||!latent_dev||!rope_dev||H<1||Q<1||R<1||V<1||K<1||K>512||T<1||T>8192||
       w->I!=K||w->O!=H*(Q+V))return 0;
    DeviceContext *dc=find_ctx(w->device);if(!select_ctx(dc))return 0;
    size_t qb=(size_t)H*(Q+R)*sizeof(float),cb=(size_t)H*V*sizeof(float);
    if(!reserve(&dc->aq,&dc->aq_cap,qb)||!reserve(&dc->ac,&dc->ac_cap,cb))return 0;
    if(!cuda_ok(cudaMemcpyAsync(dc->aq,q,qb,cudaMemcpyHostToDevice,dc->stream),"kvdev q upload"))return 0;
    size_t shared=(size_t)(2*K+T+256)*sizeof(float);
    attention_absorb_batch_kernel<<<dim3(H,1),256,shared,dc->stream>>>(dc->ac,dc->aq,latent_dev,
        rope_dev,w->weights,w->scales,w->fmt,1,H,Q,R,V,K,T,scale,w->gs,w->ng);
    if(!cuda_ok(cudaGetLastError(),"kvdev absorb launch")||
       !cuda_ok(cudaMemcpyAsync(ctx,dc->ac,cb,cudaMemcpyDeviceToHost,dc->stream),"kvdev ctx download")||
       !cuda_ok(cudaStreamSynchronize(dc->stream),"kvdev absorb sync"))return 0;
    return 1;
}
extern "C" int coli_cuda_pipe_sync(int device){
    DeviceContext *ctx=find_ctx(device); if(!select_ctx(ctx)) return 0;
    return cuda_ok(cudaDeviceSynchronize(),"pipe sync");
}
