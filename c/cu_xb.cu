/* cu_xb.cu -- the routed-expert tier's device side on CUDA (cu_tier_ops.h).
 *
 * The CUDA twin of what vk_tier.c asks of backend_vulkan.c: the tier's tensors in pools of
 * device memory (vk_alloc.h's sub-allocator over cudaMalloc blocks), a host pool of mapped
 * page-locked RAM the card reads over the bus, and the expert batch: a layer step's
 * resident experts (gate and up, the activation, down) on a stream of its own, issued and
 * joined. The tensors keep backend_vulkan.c's format numbers and layouts (each row padded
 * to whole words, the scales after): a GGUF's blocks go through cuda_bd.cuh's GEMVs, the
 * same decoders as the dense chain's, and colibri's formats through cu_gemv_k below, which
 * decodes as vk_tier.c's float reference (dev_dequant) does. The activations are
 * expert_act.comp's and expert_act_v4.comp's.
 *
 * The dense chain's expert table (xb_expert_entry): the CUDA chain's CcExpert entries (cc_moe).
 * Not here yet, declined as a Vulkan device without them declines: a second device, streaming's
 * sub-batches and the grouped step (gemm_rows 0), the low-bit formats 200-203 (no device form). */
#include "backend_cuda.h"
#include "backend_gpu_compat.h"
#include "cuda_bd.cuh"
#include "cu_tier_ops.h"
#include "cuda_uma.h"
#include "vk_alloc.h"
#define COLI_CUDA_CHAIN_NO_WRAPPERS
#include "cuda_chain.h"   /* CcExpert: the dense chain's table entry (cu_xb_expert_entry) */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <vector>

/* ---------------------------------------------------------------- formats and sizes */
/* backend_vulkan.c's rules, so the tier's conversions and budgets are the same */
static int cu_bd_fmt(int fmt) { return bd_fmt_ok(fmt); }
static size_t cu_row_bytes(int fmt, int I) {
    if (cu_bd_fmt(fmt)) return (size_t)I / BD_BLK[fmt - 100] * BD_BYTES[fmt - 100];
    return fmt == 1 || fmt == 12 || fmt == 13 ? (size_t)I
         : fmt == 5  ? ((size_t)I + 63) / 64 * 24
         : fmt == 10 ? (size_t)I * 4
         : fmt == 11 ? (size_t)I * 2
         : (size_t)(I + 1) / 2;
}
static int cu_row_words(int fmt, int I) { return (int)((cu_row_bytes(fmt, I) + 3) / 4); }
static int cu_grouped(int fmt) { return fmt == 4 || fmt == 7 || fmt == 12 || fmt == 13; }
static size_t cu_scale_floats(int fmt, int I, int O, int gs) {
    if (fmt == 10 || fmt == 11 || cu_bd_fmt(fmt)) return 1;
    if (fmt == 5) return (size_t)O * (((size_t)I + 63) / 64);
    if (cu_grouped(fmt)) return (size_t)O * (((size_t)I + gs - 1) / gs);
    return (size_t)O;
}
/* a format this backend computes: colibri's (grouped ones with a group of whole words of
 * codes) and the block types cuda_bd.cuh decodes */
static int cu_fmt_ok(int fmt, int I, int gs) {
    if (cu_bd_fmt(fmt)) return I % 32 == 0 && I % BD_BLK[fmt - 100] == 0;
    switch (fmt) {
    case 1: case 2: case 10: case 11: return 1;
    case 5: return I % 64 == 0;
    case 4: case 7: case 12: case 13: return gs >= 8 && gs % 8 == 0;
    default: return 0;
    }
}

/* ---------------------------------------------------------------- the device */
#define CU_POOLS 6        /* backend_vulkan.h's numbers: 1 the tier, 3 its experts on the second device, 4 its extra layers, 5 the host pool */
#define CU_ALIGN 256
#define CU_BLOCK ((size_t)256 << 20)

struct CuPool {
    VkaPool p;
    std::vector<void *> mem;           /* by block index: device memory, or the host pool's mapping */
    int host, on;
    size_t tensors, payload;
};
struct ColiVkTensor {
    int fmt, I, O, gs, rowWords, pool;
    size_t wbytes, sbytes, wcap, scap;
    VkaRange wr, sr;
    uint8_t *w; float *s;              /* what the kernels read (the host pool's: device pointers of the mapping) */
    uint8_t *hw; float *hs;            /* the host pool's rows and scales as the CPU reads them */
    uint8_t *img;                      /* a device pool tensor's host image until it is committed */
    uint8_t *pimg; size_t pimg_cap;    /* a streaming slot's image page-locked, kept for its refills (COLI_CUDA_TIER_PIN_IMG) */
    int wrap;                          /* over the caller's host bytes (cu_tensor_wrap): no pool range, nothing to free but itself */
};
struct ColiVkExpert { ColiVkTensor *g, *u, *d; };

static struct {
    std::mutex mx;                     /* the pools, the pending frees */
    int tried, ready, dev, integrated, mapped;
    char name[256];
    size_t total, smem_max;
    cudaStream_t xs, cs;               /* the batch's stream, the copies' */
    cudaEvent_t e0, e1;
    bd_u32 *tab;                       /* blockdec_host.h's table */
    CuPool pool[CU_POOLS];
    /* the expert batch */
    int D, I, act, xb;
    float limit, a, b;
    size_t cap;                        /* rows the scratch holds */
    float *dX, *dG, *dU, *dY, *dW, *hX, *hY, *hW;
    int inflight, failed, nrows;
    std::vector<ColiVkTensor *> pending;   /* freed while a batch was in flight */
    ColiVkXbStats st;
    uint8_t *dS; size_t scap;          /* a split step's host pool parts, copied up (cu_issue_core) */
} C;

/* COLI_VK_DEV2: the tier's second device (vk_tier.c's d2: its own residents, its own batch beside
 * the primary's), pool 3 in its memory. Its device may be the primary's own (COLI_VK_DEV2 its
 * index: a second logical device on the same card, the test mode). */
static struct {
    int on, dev, integrated, xb;
    char name[256];
    size_t total, smem_max;
    cudaStream_t xs, cs;
    cudaEvent_t e0, e1;
    bd_u32 *tab;
    size_t cap;
    float *dX, *dG, *dU, *dY, *dW, *hX, *hY, *hW;
    int inflight, nrows, batches, fault;   /* fault: COLI_VK_DEV2_FAULT, the batch that fails (tests) */
} C2;
static int pool_dev(int k) { return k == 3 ? C2.dev : C.dev; }

#define CU_GEMM_ROWS 16          /* an expert's rows from which a sub-batch takes the tiles (streaming) */
/* backend_cuda.cu: a block matrix in this file's layout on the dense matrices' f16 tiles (0: not taken) */
extern "C" int coli_cuda_bd_gemm_raw(int device, const void *w, int fmt, int I, int O, int row_words,
                                     const float *x, float *y, int S, void *stream);
static int cu_sub_any(void);     /* a streaming sub-batch in flight (below) */
static int cu_stream_on(void);   /* COLI_CUDA_TIER_STREAM */
static int cu_set(void) { return C.ready && cudaSetDevice(C.dev) == cudaSuccess; }
static int cu_open(void) {
    if (C.tried) return C.ready;
    C.tried = 1;
    if (coli_cuda_device_count() < 1) return 0;
    C.dev = coli_cuda_device_at(0);
    cudaDeviceProp pr;
    if (cudaSetDevice(C.dev) != cudaSuccess || cudaGetDeviceProperties(&pr, C.dev) != cudaSuccess) return 0;
    snprintf(C.name, sizeof C.name, "%s", pr.name);
    C.integrated = pr.integrated;
    C.mapped = pr.canMapHostMemory && !pr.integrated;
    C.total = pr.totalGlobalMem;
    C.smem_max = pr.sharedMemPerBlockOptin > 48 * 1024 ? (size_t)pr.sharedMemPerBlockOptin : 48 * 1024;
    if (cudaStreamCreateWithFlags(&C.xs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&C.cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&C.e0) != cudaSuccess || cudaEventCreate(&C.e1) != cudaSuccess) return 0;
    std::vector<bd_u32> t(BDT_CU_WORDS);
    bd_cu_tab_fill(t.data());
    if (cudaMalloc(&C.tab, (size_t)BDT_CU_WORDS * 4) != cudaSuccess ||
        cudaMemcpy(C.tab, t.data(), (size_t)BDT_CU_WORDS * 4, cudaMemcpyHostToDevice) != cudaSuccess) return 0;
    for (int k = 0; k < CU_POOLS; k++) { vka_pool_init(&C.pool[k].p, CU_BLOCK, 0); C.pool[k].host = k == 5; }
    C.pool[1].on = C.pool[4].on = 1;
    C.pool[5].on = C.mapped;
    C.ready = 1;
    return 1;
}

static int cu_available(void) { return cu_open(); }
static const char *cu_device_name(void) { return C.ready ? C.name : "no CUDA device"; }
static int cu_device_shares_ram(void) { return C.ready && C.integrated; }
static size_t cu_device_local_bytes(void) { return C.ready ? C.total : 0; }
/* the device's memory in GB as VK_EXT_memory_budget reports it: what is used, what there is */
static int cu_mem_budget(double *used_gb, double *budget_gb) {
    size_t fr = 0, tot = 0;
    if (!cu_set() || cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    if (C.integrated) { fr = coli_uma_free(fr); if (fr > tot) fr = tot; }
    *used_gb = (double)(tot - fr) / 1e9; *budget_gb = (double)tot / 1e9;
    return 1;
}
static int cu_dev_info(int dev, ColiVkDevInfo *out) {
    if (!C.ready || (dev != 0 && !(dev == 1 && C2.on))) return 0;
    size_t fr = 0, tot = 0;
    memset(out, 0, sizeof *out);
    if (dev == 1) {
        out->name = C2.name; out->integrated = C2.integrated; out->shares_ram = C2.integrated;
        out->local_bytes = C2.total; out->buf_align = CU_ALIGN;
        if (cudaSetDevice(C2.dev) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess) { out->has_budget = 1; out->free_bytes = C2.integrated ? coli_uma_free(fr) : fr; }
        cudaSetDevice(C.dev);
        return 1;
    }
    out->name = C.name; out->integrated = C.integrated; out->shares_ram = C.integrated;
    out->local_bytes = C.total; out->buf_align = CU_ALIGN;
    if (cu_set() && cudaMemGetInfo(&fr, &tot) == cudaSuccess) { out->has_budget = 1; out->free_bytes = C.integrated ? coli_uma_free(fr) : fr; }
    return 1;
}
/* COLI_VK_DEV2=auto: the first CUDA device that is not the primary; =<index>: that CUDA device,
 * the primary's own a second logical device on it (tests). Its streams, events and block table. */
static int cu_dev2_open_env(void) {
    if (C2.on) return 1;
    const char *e = getenv("COLI_VK_DEV2");
    if (!e || !*e || !cu_open()) return 0;
    int n = 0, dev = -1;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    if (!strcmp(e, "auto")) { for (int i = 0; i < n && dev < 0; i++) if (i != C.dev) dev = i; }
    else { char *end = NULL; long v = strtol(e, &end, 10); if (end != e && *end == 0 && v >= 0 && v < n) dev = (int)v; }
    if (dev < 0) return 0;
    cudaDeviceProp pr;
    if (cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess) { cudaGetLastError(); cu_set(); return 0; }
    C2.dev = dev; C2.integrated = pr.integrated; C2.total = pr.totalGlobalMem;
    snprintf(C2.name, sizeof C2.name, "%.200s%s", pr.name, dev == C.dev ? " (the same card)" : "");
    C2.smem_max = pr.sharedMemPerBlockOptin > 48 * 1024 ? (size_t)pr.sharedMemPerBlockOptin : 48 * 1024;
    std::vector<bd_u32> t(BDT_CU_WORDS);
    bd_cu_tab_fill(t.data());
    const int ok = cudaStreamCreateWithFlags(&C2.xs, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaStreamCreateWithFlags(&C2.cs, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaEventCreate(&C2.e0) == cudaSuccess && cudaEventCreate(&C2.e1) == cudaSuccess &&
                   cudaMalloc(&C2.tab, (size_t)BDT_CU_WORDS * 4) == cudaSuccess &&
                   cudaMemcpy(C2.tab, t.data(), (size_t)BDT_CU_WORDS * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    cu_set();
    if (!ok) { cudaGetLastError(); return 0; }
    const char *f = getenv("COLI_VK_DEV2_FAULT");
    C2.fault = f && atoi(f) > 0 ? atoi(f) : 0;
    { std::lock_guard<std::mutex> lk(C.mx); C.pool[3].on = 1; }
    C2.on = 1;
    return 1;
}

/* the CUDA device of the tier's device dev: 0 the primary, 1 the second (COLI_VK_DEV2); -1 none */
static int cu_dev_cuda(int dev) { return dev == 0 && C.ready ? C.dev : dev == 1 && C2.on ? C2.dev : -1; }

/* ---------------------------------------------------------------- the pools */
static size_t cu_block_bytes(size_t def) { return def; }
static size_t cu_block_bytes_dev(int dev, size_t def) { (void)dev; return def; }
static size_t cu_buffer_alignment(void) { return CU_ALIGN; }
static int pool_of(int dev) { return dev == 0 ? 1 : dev == 1 ? (C2.on ? 3 : -1) : dev == 2 ? 5 : -1; }

/* a range of `bytes` in pool k, a block added when none holds it. C.mx held. */
static int pool_take(int k, size_t bytes, VkaRange *r) {
    CuPool *P = &C.pool[k];
    if (vka_alloc(&P->p, bytes, CU_ALIGN, r)) return 1;
    /* the usual size, or what is left under the limit when that is smaller but still holds
     * this request (a budget is rarely a block multiple): backend_vulkan.c's rule */
    uint64_t cap = vka_block_size_for(&P->p, bytes);
    if (P->p.limit && P->p.total + cap > P->p.limit && P->p.limit > P->p.total && P->p.limit - P->p.total >= bytes + CU_ALIGN)
        cap = (P->p.limit - P->p.total) & ~(uint64_t)4095;
    if (!vka_pool_can_grow(&P->p, cap) || cap < bytes) { P->p.refusals++; return 0; }
    void *m = NULL;
    int prev = 0;
    cudaGetDevice(&prev);
    if (!P->host && pool_dev(k) != prev) cudaSetDevice(pool_dev(k));   /* the second device's pool: its memory */
    const cudaError_t er = P->host ? cudaHostAlloc(&m, cap, cudaHostAllocMapped | cudaHostAllocPortable) : cudaMalloc(&m, cap);
    if (!P->host && pool_dev(k) != prev) cudaSetDevice(prev);
    if (er != cudaSuccess) {
        cudaGetLastError();
        P->p.refusals++;
        return 0;
    }
    int b = vka_pool_add_block(&P->p, cap, m);
    if (b < 0) { if (P->host) cudaFreeHost(m); else cudaFree(m); return 0; }
    if ((int)P->mem.size() <= b) P->mem.resize(b + 1, NULL);
    P->mem[b] = m;
    return vka_alloc(&P->p, bytes, CU_ALIGN, r);
}
static void pool_give(int k, VkaRange r) {
    CuPool *P = &C.pool[k];
    if (vka_free(&P->p, r)) {
        void *m = P->mem[r.block];
        int prev = 0;
        cudaGetDevice(&prev);
        if (!P->host && pool_dev(k) != prev) cudaSetDevice(pool_dev(k));
        if (P->host) cudaFreeHost(m); else cudaFree(m);
        if (!P->host && pool_dev(k) != prev) cudaSetDevice(prev);
        P->mem[r.block] = NULL;
        vka_pool_drop_block(&P->p, r.block);
    }
}
static uint8_t *pool_at(int k, VkaRange r) { return (uint8_t *)C.pool[k].mem[r.block] + r.off; }
/* the device's pointer to a host pool byte (the mapping's, the same with unified addressing) */
static uint8_t *host_dev_ptr(uint8_t *h) {
    void *d = NULL;
    return cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess ? (uint8_t *)d : NULL;
}

static void cu_pool_stats(int pool, ColiVkPoolStats *st) {
    memset(st, 0, sizeof *st);
    if (pool < 0 || pool >= CU_POOLS) return;
    std::lock_guard<std::mutex> lk(C.mx);
    CuPool *P = &C.pool[pool];
    VkaStats s; vka_stats(&P->p, &s);
    st->blocks = s.blocks; st->live = s.live; st->total = s.total; st->used = s.used; st->free = s.free;
    st->largest_free = s.largest_free; st->peak_used = s.peak_used; st->limit = P->p.limit;
    st->tensors = P->tensors; st->payload = P->payload;
    st->allocs = P->p.allocs; st->frees = P->p.frees; st->refusals = P->p.refusals; st->frag = s.frag;
}
static void cu_tier_pool_limit(size_t bytes) { std::lock_guard<std::mutex> lk(C.mx); C.pool[1].p.limit = bytes; }
static void cu_tier_pool_limit_dev(int dev, size_t bytes) {
    int k = pool_of(dev);
    if (k < 0) return;
    std::lock_guard<std::mutex> lk(C.mx);
    C.pool[k].p.limit = bytes;
}
static void cu_tier_extra_pool_limit(size_t bytes) { std::lock_guard<std::mutex> lk(C.mx); C.pool[4].p.limit = bytes; }
static int cu_tier_host_pool(void) { return C.ready && C.mapped; }

/* ---------------------------------------------------------------- the tensors */
static int cu_block_elems(int fmt) { return C.ready && cu_bd_fmt(fmt) ? (int)BD_BLK[fmt - 100] : 0; }
static size_t cu_tensor_row_bytes(int fmt, int I) { return cu_row_bytes(fmt, I); }
static size_t cu_tensor_scale_count(int fmt, int I, int O, int gs) { return cu_scale_floats(fmt, I, O, gs); }
static size_t cu_tensor_payload(int fmt, int I, int O, int gs) {
    if (cu_grouped(fmt)) { if (gs < 1) return 0; } else gs = 0;
    return (size_t)cu_row_words(fmt, I) * 4 * (size_t)O + cu_scale_floats(fmt, I, O, gs) * sizeof(float);
}
static size_t cu_tensor_alloc_bytes(int fmt, int I, int O, int gs, size_t *scale_bytes) {
    if (cu_grouped(fmt)) { if (gs < 1) return 0; } else gs = 0;
    if (scale_bytes) *scale_bytes = cu_scale_floats(fmt, I, O, gs) * sizeof(float);
    return (size_t)cu_row_words(fmt, I) * 4 * (size_t)O;
}

/* the rows and scales to fill: the host pool's mapping, else a host image (committed later) */
static int hand_out(ColiVkTensor *t, uint8_t **rows, size_t *stride, float **scales) {
    if (C.pool[t->pool].host) {
        memset(t->hw, 0, t->wbytes);
        *rows = t->hw; *scales = t->hs;
    } else {
        if (t->img != t->pimg) free(t->img);
        t->img = (uint8_t *)calloc(1, t->wbytes + t->sbytes);
        if (!t->img) return 0;
        *rows = t->img; *scales = (float *)(t->img + t->wbytes);
    }
    *stride = (size_t)t->rowWords * 4;
    return 1;
}
/* a tensor of fmt/I/O/gs in pool k with ranges of at least pad_w and pad_s bytes */
static ColiVkTensor *tensor_new(int k, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s) {
    if (k < 0 || !C.pool[k].on || !cu_fmt_ok(fmt, I, gs) || O < 1) return NULL;
    if (!cu_grouped(fmt)) gs = 0;
    ColiVkTensor *t = (ColiVkTensor *)calloc(1, sizeof *t);
    if (!t) return NULL;
    t->fmt = fmt; t->I = I; t->O = O; t->gs = gs; t->pool = k;
    t->rowWords = cu_row_words(fmt, I);
    t->wbytes = (size_t)t->rowWords * 4 * (size_t)O;
    t->sbytes = cu_scale_floats(fmt, I, O, gs) * sizeof(float);
    t->wcap = t->wbytes > pad_w ? t->wbytes : pad_w;
    t->scap = t->sbytes > pad_s ? t->sbytes : pad_s;
    std::lock_guard<std::mutex> lk(C.mx);
    if (!pool_take(k, t->wcap, &t->wr)) { free(t); return NULL; }
    if (!pool_take(k, t->scap, &t->sr)) { pool_give(k, t->wr); free(t); return NULL; }
    uint8_t *w = pool_at(k, t->wr), *s = pool_at(k, t->sr);
    if (C.pool[k].host) {
        t->hw = w; t->hs = (float *)s;
        t->w = host_dev_ptr(w); t->s = (float *)host_dev_ptr(s);
        if (!t->w || !t->s) { pool_give(k, t->wr); pool_give(k, t->sr); free(t); return NULL; }
    } else { t->w = w; t->s = (float *)s; }
    C.pool[k].tensors++; C.pool[k].payload += t->wbytes + t->sbytes;
    return t;
}
static void tensor_release(ColiVkTensor *t) {   /* C.mx held */
    if (t->wrap) { free(t); return; }
    pool_give(t->pool, t->wr); pool_give(t->pool, t->sr);
    C.pool[t->pool].tensors--; C.pool[t->pool].payload -= t->wbytes + t->sbytes;
    if (t->img != t->pimg) free(t->img);
    if (t->pimg) cudaFreeHost(t->pimg);
    free(t);
}
static int cu_tier_tensor_pad(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s,
                              uint8_t **rows, size_t *stride, float **scales) {
    if (!cu_set()) return 0;
    ColiVkTensor *n = tensor_new(pool_of(dev), fmt, I, O, gs, pad_w, pad_s);
    if (!n) return 0;
    if (!hand_out(n, rows, stride, scales)) { std::lock_guard<std::mutex> lk(C.mx); tensor_release(n); return 0; }
    *t = n;
    return 1;
}
static int cu_tier_tensor_bare(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s) {
    if (!cu_set()) return 0;
    ColiVkTensor *n = tensor_new(pool_of(dev), fmt, I, O, gs, pad_w, pad_s);
    if (!n) return 0;
    *t = n;
    return 1;
}
static int cu_tier_tensor_extra(ColiVkTensor **t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride, float **scales) {
    if (!cu_set()) return 0;
    ColiVkTensor *n = tensor_new(4, fmt, I, O, gs, 0, 0);
    if (!n) return 0;
    if (!hand_out(n, rows, stride, scales)) { std::lock_guard<std::mutex> lk(C.mx); tensor_release(n); return 0; }
    *t = n;
    return 1;
}
static int cu_tier_tensor_like(int dev, ColiVkTensor **t, const ColiVkTensor *src, size_t pad_w, size_t pad_s) {
    if (!cu_set() || !src) return 0;
    ColiVkTensor *n = tensor_new(pool_of(dev), src->fmt, src->I, src->O, src->gs, pad_w, pad_s);
    if (!n) return 0;
    *t = n;
    return 1;
}
/* the host images up, all n before it returns (each on its device's copy stream) */
static int cu_tensor_commit(ColiVkTensor *const *t, int n) {
    if (!cu_set()) return 0;
    int ok = 1, two = 0;
    for (int d = 0; d < 2; d++) {
        if (d && !two) break;
        if (d) cudaSetDevice(C2.dev);
        cudaStream_t cs = d ? C2.cs : C.cs;
        for (int i = 0; i < n; i++) {
            ColiVkTensor *x = t[i];
            if (!x || !x->img) continue;
            if ((x->pool == 3) != d) { two |= x->pool == 3; continue; }
            ok &= cudaMemcpyAsync(x->w, x->img, x->wbytes, cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                  cudaMemcpyAsync(x->s, x->img + x->wbytes, x->sbytes, cudaMemcpyHostToDevice, cs) == cudaSuccess;
        }
        ok &= cudaStreamSynchronize(cs) == cudaSuccess;
    }
    cu_set();
    for (int i = 0; i < n; i++) if (t[i]) { if (t[i]->img != t[i]->pimg) free(t[i]->img); t[i]->img = NULL; }   /* a kept image stays */
    if (!ok) cudaGetLastError();
    return ok;
}
/* A refilled tensor's image (a streaming slot's, refilled for every cold expert it takes): page-locked once at its
 * capacity and kept, where each refill took a fresh calloc (pages faulted in and zeroed by the kernel) and the commit
 * copied it through the driver's staging; zeroed as calloc's, the same bytes. COLI_CUDA_TIER_PIN_IMG=0: as before. */
static int pin_img_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_TIER_PIN_IMG"); on = !(e && *e == '0'); }
    return on;
}
static int hand_out_refill(ColiVkTensor *t, uint8_t **rows, size_t *stride, float **scales) {
    if (C.pool[t->pool].host || !pin_img_on()) return hand_out(t, rows, stride, scales);
    const size_t need = t->wcap + t->scap;
    if (!t->pimg || t->pimg_cap < need) {
        if (t->pimg) { cudaFreeHost(t->pimg); t->pimg = NULL; t->pimg_cap = 0; }
        void *m = NULL;
        if (cudaHostAlloc(&m, need, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); return hand_out(t, rows, stride, scales); }
        t->pimg = (uint8_t *)m; t->pimg_cap = need;
    }
    if (t->img && t->img != t->pimg) free(t->img);
    t->img = t->pimg;
    memset(t->img, 0, t->wbytes + t->sbytes);
    *rows = t->img; *scales = (float *)(t->img + t->wbytes);
    *stride = (size_t)t->rowWords * 4;
    return 1;
}
static int cu_tensor_refill(ColiVkTensor *t, uint8_t **rows, size_t *stride, float **scales) {
    return t && cu_set() && hand_out_refill(t, rows, stride, scales);
}
static int cu_tensor_refill_as(ColiVkTensor *t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride, float **scales) {
    if (!t || !cu_set() || !cu_fmt_ok(fmt, I, gs)) return 0;
    if (!cu_grouped(fmt)) gs = 0;
    int rw = cu_row_words(fmt, I);
    size_t wb = (size_t)rw * 4 * (size_t)O, sb = cu_scale_floats(fmt, I, O, gs) * sizeof(float);
    if (wb > t->wcap || sb > t->scap) return 0;
    {
        std::lock_guard<std::mutex> lk(C.mx);
        C.pool[t->pool].payload += wb + sb - t->wbytes - t->sbytes;
    }
    t->fmt = fmt; t->I = I; t->O = O; t->gs = gs; t->rowWords = rw; t->wbytes = wb; t->sbytes = sb;
    return hand_out_refill(t, rows, stride, scales);
}
/* t refilled as fmt/I/O/gs straight from rows in page-locked host memory (a RAM cache slot the engine registered): a
 * block format's O rows of cu_row_bytes each with no padding to a word, and its one scale (1, convert_par's), queued on
 * the copy stream the commit that follows waits for (its stream sync); the caller keeps the rows until then. The bytes
 * convert_par writes into a host image, by the copy engine. 0: not this way (a pageable source, which the driver stages:
 * t155 measured that no faster than the image; a host pool's or the second device's tensor, padded rows, other formats). */
static int cu_tensor_upload_rows(ColiVkTensor *t, int fmt, int I, int O, int gs, const uint8_t *rows) {
    static const float one = 1.0f;
    if (!t || !rows || fmt < 100 || !cu_set() || !cu_fmt_ok(fmt, I, gs) || t->pool == 3 || C.pool[t->pool].host) return 0;
    cudaPointerAttributes pa;
    if (cudaPointerGetAttributes(&pa, rows) != cudaSuccess) { cudaGetLastError(); return 0; }
    if (pa.type != cudaMemoryTypeHost) return 0;
    if (!cu_grouped(fmt)) gs = 0;
    const size_t rb = cu_row_bytes(fmt, I), sf = cu_scale_floats(fmt, I, O, gs);
    if (rb % 4 || sf != 1) return 0;
    const int rw = cu_row_words(fmt, I);
    const size_t wb = (size_t)rw * 4 * (size_t)O, sb = sf * sizeof(float);
    if (wb > t->wcap || sb > t->scap) return 0;
    {
        std::lock_guard<std::mutex> lk(C.mx);
        C.pool[t->pool].payload += wb + sb - t->wbytes - t->sbytes;
    }
    t->fmt = fmt; t->I = I; t->O = O; t->gs = gs; t->rowWords = rw; t->wbytes = wb; t->sbytes = sb;
    if (t->img != t->pimg) free(t->img);
    t->img = NULL;   /* an image from before would be committed over these bytes */
    const int ok = cudaMemcpyAsync(t->w, rows, wb, cudaMemcpyHostToDevice, C.cs) == cudaSuccess &&
                   cudaMemcpyAsync(t->s, &one, sb, cudaMemcpyHostToDevice, C.cs) == cudaSuccess;
    if (!ok) cudaGetLastError();
    return ok;
}
/* src (the host pool) into dst (device memory) by the copy engine, all n before it returns */
static int cu_tensor_copy(ColiVkTensor *const *dst, ColiVkTensor *const *src, int n) {
    if (!cu_set()) return 0;
    int ok = 1;
    for (int i = 0; i < n && ok; i++) {
        ColiVkTensor *d = dst[i]; const ColiVkTensor *s = src[i];
        if (!d || !s || d->wcap < s->wbytes || d->scap < s->sbytes) { ok = 0; break; }
        d->fmt = s->fmt; d->I = s->I; d->O = s->O; d->gs = s->gs; d->rowWords = s->rowWords;
        d->wbytes = s->wbytes; d->sbytes = s->sbytes;
        if (d->pool == 3) {   /* to the second device: from the host's rows, on its copy stream */
            cudaSetDevice(C2.dev);
            ok = cudaMemcpyAsync(d->w, s->hw ? (const void *)s->hw : (const void *)s->w, s->wbytes, cudaMemcpyDefault, C2.cs) == cudaSuccess &&
                 cudaMemcpyAsync(d->s, s->hs ? (const void *)s->hs : (const void *)s->s, s->sbytes, cudaMemcpyDefault, C2.cs) == cudaSuccess &&
                 cudaStreamSynchronize(C2.cs) == cudaSuccess;
            cu_set();
            continue;
        }
        ok = cudaMemcpyAsync(d->w, s->w, s->wbytes, cudaMemcpyDefault, C.cs) == cudaSuccess &&
             cudaMemcpyAsync(d->s, s->s, s->sbytes, cudaMemcpyDefault, C.cs) == cudaSuccess;
    }
    ok &= cudaStreamSynchronize(C.cs) == cudaSuccess;
    if (!ok) cudaGetLastError();
    return ok;
}
/* freed now, or when the batch in flight is joined */
static void cu_tensor_free(ColiVkTensor *t) {
    if (!t) return;
    std::lock_guard<std::mutex> lk(C.mx);
    if (C.inflight || C2.inflight || cu_sub_any()) { C.pending.push_back(t); return; }
    cudaSetDevice(C.dev);
    tensor_release(t);
}
static size_t cu_tensor_bytes(const ColiVkTensor *t) { return t ? t->wcap + t->scap : 0; }
static int cu_tensor_info(const ColiVkTensor *t, ColiVkTensorInfo *out) {
    if (!t) return 0;
    out->wbuf = t->w; out->sbuf = t->s; out->fmt = t->fmt; out->I = t->I; out->O = t->O;
    out->rowWords = t->rowWords; out->gs = t->gs;
    return 1;
}
static const void *cu_tensor_host_rows(const ColiVkTensor *t, const void **scales) {
    if (!t || !C.pool[t->pool].host) return NULL;
    if (scales) *scales = cu_bd_fmt(t->fmt) || t->fmt == 10 || t->fmt == 11 ? NULL : t->hs;
    return t->hw;
}

/* ---------------------------------------------------------------- colibri's formats */
#define CU_NR 8           /* activation rows one block of cu_gemv_k takes */
__constant__ float cu_e2m1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
__device__ __forceinline__ float cu_fp8(unsigned b) {   /* e4m3 as backend_vulkan.c's shaders decode it */
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? (float)m / 512.f : ldexpf(1.f + (float)m / 8.f, e - 7);
    return (b & 0x80u) ? -v : v;
}
template <int FMT> struct CuEpw { static const int v = FMT == 1 || FMT == 12 || FMT == 13 ? 4 : FMT == 10 ? 1 : FMT == 11 ? 2 : 8; };
/* a row's word as its values (before any scale): int8, e4m3, f32, bf16, e2m1, or int4 as v + 8;
 * element k of a 4-bit word is bits 4k..4k+3 (byte j's low nibble is element 2j) */
template <int FMT>
__device__ __forceinline__ void cu_word(unsigned v, float *w) {
    if (FMT == 1 || FMT == 13) {
        for (int k = 0; k < 4; k++) w[k] = (float)(int)(signed char)(v >> (8 * k));
    } else if (FMT == 12) {
        for (int k = 0; k < 4; k++) w[k] = cu_fp8((v >> (8 * k)) & 255u);
    } else if (FMT == 10) {
        w[0] = __uint_as_float(v);
    } else if (FMT == 11) {
        w[0] = __uint_as_float(v << 16); w[1] = __uint_as_float(v & 0xffff0000u);
    } else if (FMT == 7) {
        for (int k = 0; k < 8; k++) { unsigned n = (v >> (4 * k)) & 15u; w[k] = (n & 8u) ? -cu_e2m1[n & 7u] : cu_e2m1[n & 7u]; }
    } else {
        for (int k = 0; k < 8; k++) w[k] = (float)((int)((v >> (4 * k)) & 15u) - 8);
    }
}
/* y[s][o] = sum_i W[o][i] x[s][i], up to NR rows of x a block: a warp a row of W, its lanes on
 * whole words (int3-g64: on whole groups of 64), each value times its group's scale, the row's
 * scale at the end (fmt 1, 2) */
template <int FMT, int NR>
__global__ void __launch_bounds__(256) cu_gemv_k(float *__restrict__ y, const float *__restrict__ x, const unsigned *__restrict__ W,
                                                 const float *__restrict__ sc, int I, int O, int rowWords, int gs, int S) {
    const int lane = threadIdx.x & 31, o = blockIdx.x * 8 + (threadIdx.x >> 5), s0 = blockIdx.y * NR;
    if (o >= O) return;
    const int ns = S - s0 < NR ? S - s0 : NR;
    const unsigned *row = W + (size_t)o * rowWords;
    const float *xb = x + (size_t)s0 * I;
    float acc[NR];
#pragma unroll
    for (int s = 0; s < NR; s++) acc[s] = 0.f;
    if (FMT == 5) {
        const int ng = I / 64;
        const unsigned char *rb = (const unsigned char *)row;
        for (int g = lane; g < ng; g += 32) {
            const unsigned char *lo = rb + (size_t)g * 24, *hi = lo + 16;
            const float scl = sc[(size_t)o * ng + g];
            for (int j = 0; j < 64; j++) {
                const float w = (float)((int)(((lo[j >> 2] >> ((j & 3) * 2)) & 3u) | (((hi[j >> 3] >> (j & 7)) & 1u) << 2)) - 4) * scl;
#pragma unroll
                for (int s = 0; s < NR; s++) if (s < ns) acc[s] += w * xb[(size_t)s * I + g * 64 + j];
            }
        }
    } else {
        const int E = CuEpw<FMT>::v, nw = (I + E - 1) / E;
        const int ng = FMT == 4 || FMT == 7 || FMT == 12 || FMT == 13 ? (I + gs - 1) / gs : 1;
        for (int wi = lane; wi < nw; wi += 32) {
            float w[CuEpw<FMT>::v];
            cu_word<FMT>(__ldg(row + wi), w);
            const int i0 = wi * E;
            float scl = 1.f;
            if (FMT == 4 || FMT == 7 || FMT == 12 || FMT == 13) scl = sc[(size_t)o * ng + i0 / gs];
#pragma unroll
            for (int k = 0; k < CuEpw<FMT>::v; k++) {
                if (i0 + k >= I) break;
                const float wk = w[k] * scl;
#pragma unroll
                for (int s = 0; s < NR; s++) if (s < ns) acc[s] += wk * xb[(size_t)s * I + i0 + k];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < NR; s++)
        for (int off = 16; off > 0; off >>= 1) acc[s] += bd_shfl_xor(acc[s], off);
    if (lane == 0) {
        const float rs = FMT == 1 || FMT == 2 ? sc[o] : 1.f;
        for (int s = 0; s < ns; s++) y[(size_t)(s0 + s) * O + o] = acc[s] * rs;
    }
}
template <int FMT>
static void cu_gemv_t(float *y, const float *x, const ColiVkTensor *t, int S, cudaStream_t st) {
    const unsigned bx = (unsigned)((t->O + 7) / 8);
    if (S == 1) cu_gemv_k<FMT, 1><<<dim3(bx, 1), 256, 0, st>>>(y, x, (const unsigned *)t->w, t->s, t->I, t->O, t->rowWords, t->gs, 1);
    else cu_gemv_k<FMT, CU_NR><<<dim3(bx, (unsigned)((S + CU_NR - 1) / CU_NR)), 256, 0, st>>>(
             y, x, (const unsigned *)t->w, t->s, t->I, t->O, t->rowWords, t->gs, S);
}
static int g_exact;   /* GQ_EXACT=1: a GGUF's blocks in the float form, as the CPU's reference */
/* y [S x O] = x [S x I] W^T on the batch's stream (tab and smem: its device's block table and
 * shared memory); 0 = the format has no kernel here */
static int cu_gemv_on(const bd_u32 *tab, size_t smem, float *y, const float *x, const ColiVkTensor *t, int S, cudaStream_t st) {
    if (cu_bd_fmt(t->fmt))
        return bd_gemv_launch(y, x, (const bd_u32 *)t->w, tab, t->fmt, t->I, t->O, t->rowWords, S, smem, g_exact, st);
    switch (t->fmt) {
    case 1: cu_gemv_t<1>(y, x, t, S, st); break;
    case 2: cu_gemv_t<2>(y, x, t, S, st); break;
    case 4: cu_gemv_t<4>(y, x, t, S, st); break;
    case 5: cu_gemv_t<5>(y, x, t, S, st); break;
    case 7: cu_gemv_t<7>(y, x, t, S, st); break;
    case 10: cu_gemv_t<10>(y, x, t, S, st); break;
    case 11: cu_gemv_t<11>(y, x, t, S, st); break;
    case 12: cu_gemv_t<12>(y, x, t, S, st); break;
    case 13: cu_gemv_t<13>(y, x, t, S, st); break;
    default: return 0;
    }
    return cudaPeekAtLastError() == cudaSuccess;
}
static int cu_gemv(float *y, const float *x, const ColiVkTensor *t, int S, cudaStream_t st) { return cu_gemv_on(C.tab, C.smem_max, y, x, t, S, st); }

/* ---------------------------------------------------------------- the activations */
__device__ __forceinline__ float cu_bf16r(float v) {
    unsigned b = __float_as_uint(v);
    if ((b & 0x7f800000u) != 0x7f800000u) b += 0x7fffu + ((b >> 16) & 1u);
    return __uint_as_float(b & 0xffff0000u);
}
__device__ __forceinline__ float cu_situ_tanh(float x) { return fabsf(x) < 0.000244140625f ? x : tanhf(x); }
__device__ __forceinline__ float cu_pow2(int k) { return __uint_as_float((unsigned)(k + 127) << 23); }
/* |x| <= 448: the nearest E4M3 value, ties to even (expert_act_v4.comp's e4m3r) */
__device__ __forceinline__ float cu_e4m3r(float x) {
    float a = fabsf(x), r;
    if (a == 0.f) return x;
    if (a >= 448.f) r = 448.f;
    else if (a < 0.015625f) {
        float s = a * 512.f, f = floorf(s), fr = s - f;
        if (fr > 0.5f || (fr == 0.5f && ((int)f & 1) == 1)) f += 1.f;
        r = f * 0.001953125f;
    } else {
        unsigned b = __float_as_uint(a);
        int E = (int)((b >> 23) & 0xffu) - 127;
        unsigned sig = 0x800000u | (b & 0x7fffffu), q = sig >> 20, rem = sig & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) == 1u)) q++;
        r = (float)q * cu_pow2(E - 3);
    }
    return x < 0.f ? -r : r;
}
/* expert_act.comp: h = act(g, u) in place of g */
__global__ void cu_act_k(float *__restrict__ h, const float *__restrict__ u, long n, int act, float limit, float a, float b) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gt = h[i], ut = u[i], r;
    if (act == 1) {
        r = a * cu_situ_tanh(gt / a) * (1.f / (1.f + expf(-gt))) * (b * cu_situ_tanh(ut / b));
    } else if (act == 2) {
        gt = cu_bf16r(gt); ut = cu_bf16r(ut);
        if (limit > 0.f) { gt = fminf(gt, limit); ut = fmaxf(-limit, fminf(ut, limit)); }
        const float s = gt >= 0.f ? 1.f / (1.f + expf(-gt)) : expf(gt) / (1.f + expf(gt));
        r = gt * s * ut;
    } else {
        if (limit > 0.f) {
            if (gt > limit) gt = limit;
            if (ut > limit) ut = limit;
            if (ut < -limit) ut = -limit;
        }
        r = (gt / (1.f + expf(-gt))) * ut;
    }
    h[i] = r;
}
/* expert_act_v4.comp: each row times its route weight to bf16, then E4M3 and back with one
 * power-of-two scale per 128 values */
__global__ void __launch_bounds__(128) cu_act_v4_k(float *__restrict__ h, const float *__restrict__ rw, int rows, int n) {
    __shared__ float amax[128];
    const int t = threadIdx.x, r = blockIdx.y, i = blockIdx.x * 128 + t;
    const bool live = r < rows && i < n;
    const size_t at = (size_t)r * n + (size_t)(i > 0 ? i : 0);
    const float v = live ? cu_bf16r(h[at] * rw[r]) : 0.f;
    amax[t] = fabsf(v);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) amax[t] = fmaxf(amax[t], amax[t + s]);
        __syncthreads();
    }
    const float m = fmaxf(amax[0], 1e-4f);
    const unsigned mb = __float_as_uint(m);
    const int E = (int)((mb >> 23) & 0xffu) - 127;
    int e = (mb & 0x7fffffu) <= 0x600000u ? E - 8 : E - 7;
    e = e < -126 ? -126 : e > 126 ? 126 : e;
    const float x = fminf(fmaxf(v * cu_pow2(-e), -448.f), 448.f);
    if (live) h[at] = cu_e4m3r(x) * cu_pow2(e);
}

/* ---------------------------------------------------------------- the expert batch */
static int cu_xb_init(int D, int I, int act, float limit, float a, float b) {
    if (!cu_open() || D < 1 || I < 1 || C.inflight) return 0;
    if (C.xb && (D != C.D || I != C.I)) {   /* another geometry (a tier started again): the scratch anew */
        cudaSetDevice(C.dev);
        cudaFree(C.dX); cudaFree(C.dG); cudaFree(C.dU); cudaFree(C.dY); cudaFree(C.dW);
        cudaFreeHost(C.hX); cudaFreeHost(C.hY); cudaFreeHost(C.hW);
        C.dX = C.dG = C.dU = C.dY = C.dW = C.hX = C.hY = C.hW = NULL; C.cap = 0;
    }
    C.D = D; C.I = I; C.act = act; C.limit = limit; C.a = a; C.b = b; C.xb = 1;
    const char *e = getenv("GQ_EXACT");
    g_exact = e && *e == '1';
    return 1;
}
static int cu_xb_init_dev(int dev, int D, int I, int act, float limit, float a, float b) {
    if (dev == 0) return cu_xb_init(D, I, act, limit, a, b);
    if (dev != 1 || !C2.on || C2.inflight || !C.xb || D != C.D || I != C.I || act != C.act) return 0;   /* the primary's geometry */
    C2.xb = 1;
    return 1;
}
static int cu_xb_ready(void) { return C.xb; }
static int cu_xb_ready_dev(int dev) { return dev == 0 ? C.xb : dev == 1 && C2.on && C2.xb; }
static int cu_xb_queue_shared(void) { return 0; }
static ColiVkExpert *cu_xb_expert(ColiVkTensor *g, ColiVkTensor *u, ColiVkTensor *d) {
    if (!C.xb || !g || !u || !d || g->fmt != u->fmt) return NULL;
    if (g->I != C.D || g->O != C.I || u->I != C.D || u->O != C.I || d->I != C.I || d->O != C.D) return NULL;
    ColiVkExpert *e = (ColiVkExpert *)calloc(1, sizeof *e);
    if (e) { e->g = g; e->u = u; e->d = d; }
    return e;
}
static void cu_xb_expert_free(ColiVkExpert *e) {
    if (!e) return;
    cu_tensor_free(e->g); cu_tensor_free(e->u); cu_tensor_free(e->d);
    free(e);
}
static void cu_xb_expert_tensors(const ColiVkExpert *e, ColiVkTensor **g, ColiVkTensor **u, ColiVkTensor **d) {
    *g = e ? e->g : NULL; *u = e ? e->u : NULL; *d = e ? e->d : NULL;
}
/* Its entry in the CUDA dense chain's table (cuda_chain.h's cc_moe): a CcExpert in words 0..13, its
 * tensors by device address in the tier's own layouts (the host pool's by the device pointers of
 * their mapping, host 1; int4 rows planar 2: each nibble v + 8, as cu_word reads them), then words
 * 14..17 gate's and up's format and group size, down's, and 18 = 1, as backend_vulkan.h's
 * COLI_VK_XB_ENTRY words are laid out for Vulkan's. 0 for the formats the chain's kernels do not
 * take from here (fp8, int3, the low-bit forms). */
static_assert(sizeof(CcExpert) <= 14 * sizeof(uint32_t), "a CcExpert in an entry's first 14 words");
static int cu_xb_expert_entry(const ColiVkExpert *e, uint32_t *entry) {
    if (!e || !e->g || !e->u || !e->d || !entry) return 0;
    const ColiVkTensor *g = e->g, *u = e->u, *d = e->d;
    const int bd = cu_bd_fmt(g->fmt) && cu_bd_fmt(d->fmt);
    const int ints = (g->fmt == 1 || g->fmt == 2 || g->fmt == 4) && d->fmt == g->fmt && (g->fmt != 4 || g->gs == d->gs);
    if (g->fmt != u->fmt || g->gs != u->gs || !(bd || ints) || !g->w || !u->w || !d->w) return 0;
    if ((g->fmt == 1 || g->fmt == 2 || g->fmt == 4) && (!g->s || !u->s || !d->s)) return 0;
    const int host = C.pool[g->pool].host;
    if (C.pool[u->pool].host != host || C.pool[d->pool].host != host) return 0;
    CcExpert x;
    memset(&x, 0, sizeof x);
    x.g = g->w; x.u = u->w; x.d = d->w;
    if (!bd) { x.gs = g->s; x.us = u->s; x.ds = d->s; x.planar = g->fmt == 1 ? 0 : 2; }
    x.host = host;
    memset(entry, 0, 32 * sizeof *entry);
    memcpy(entry, &x, sizeof x);
    entry[14] = (uint32_t)g->fmt; entry[15] = (uint32_t)g->gs; entry[16] = (uint32_t)d->fmt; entry[17] = (uint32_t)d->gs; entry[18] = 1;
    return 1;
}

/* the scratch for `rows` rows: x, gate (then the activation), up, y and the route weights on
 * the device, x, y and the weights in page-locked RAM. Not while a batch is in flight. */
static int cu_grow(int rows) {
    if ((size_t)rows <= C.cap) return 1;
    size_t n = C.cap ? C.cap : 64;
    while (n < (size_t)rows) n *= 2;
    cudaFree(C.dX); cudaFree(C.dG); cudaFree(C.dU); cudaFree(C.dY); cudaFree(C.dW);
    cudaFreeHost(C.hX); cudaFreeHost(C.hY); cudaFreeHost(C.hW);
    C.dX = C.dG = C.dU = C.dY = C.dW = C.hX = C.hY = C.hW = NULL; C.cap = 0;
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    if (cudaMalloc(&C.dX, n * D * 4) != cudaSuccess || cudaMalloc(&C.dG, n * I * 4) != cudaSuccess ||
        cudaMalloc(&C.dU, n * I * 4) != cudaSuccess || cudaMalloc(&C.dY, n * D * 4) != cudaSuccess ||
        cudaMalloc(&C.dW, n * 4) != cudaSuccess || cudaHostAlloc(&C.hX, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&C.hY, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&C.hW, n * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    C.cap = n;
    C.st.scratch_bytes = n * (2 * D + 2 * I + 1) * 4;
    return 1;
}
/* A decode step's experts (one row each, one form: a layer's) in one launch a matrix (bd_gemv_batch_launch):
 * x quantized once for gate and up, the activations over every row at once, the hidden rows quantized
 * once for down. Each output the bits of the expert's own launches; the launches a step from 8 an
 * expert to 7 (DeepSeek V4.1: the step's issue on the CPU, before its own experts, from 75 us a layer).
 * COLI_CUDA_XB_BATCH=0: one expert at a time. 1 = launched (0: nothing the caller's loop needs undone,
 * it recomputes every output) */
static int cu_xb_batch_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_XB_BATCH"); on = !(e && *e == '0'); }
    return on;
}
static int cu_issue_batched(ColiVkExpert *const *ex, const int *rows, int count, int tot, cudaStream_t st) {
    if (g_exact || !cu_xb_batch_on() || tot < 2 || tot > BD_BATCH_MAX) return 0;
    const ColiVkExpert *e0 = NULL;
    for (int c = 0; c < count; c++) {
        if (rows[c] > 1) return 0;
        if (!rows[c]) continue;
        const ColiVkExpert *e = ex[c];
        if (!cu_bd_fmt(e->g->fmt) || !cu_bd_fmt(e->d->fmt)) return 0;
        if (!e0) { e0 = e; continue; }
        if (e->g->fmt != e0->g->fmt || e->u->fmt != e0->g->fmt || e->d->fmt != e0->d->fmt || e->g->I != e0->g->I || e->g->O != e0->g->O ||
            e->u->I != e0->g->I || e->u->O != e0->g->O || e->d->I != e0->d->I || e->d->O != e0->d->O ||
            e->g->rowWords != e0->g->rowWords || e->u->rowWords != e0->g->rowWords || e->d->rowWords != e0->d->rowWords) return 0;
    }
    if (!e0 || e0->u->fmt != e0->g->fmt || e0->u->rowWords != e0->g->rowWords) return 0;
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    BdBatch G = {}, U = {}, Dn = {};
    int n = 0;
    for (int c = 0, r0 = 0; c < count; r0 += rows[c], c++) {
        if (!rows[c]) continue;
        const ColiVkExpert *e = ex[c];
        G.W[n] = (const bd_u32 *)e->g->w; G.y[n] = C.dG + (size_t)r0 * I; G.r[n] = r0;
        U.W[n] = (const bd_u32 *)e->u->w; U.y[n] = C.dU + (size_t)r0 * I; U.r[n] = r0;
        Dn.W[n] = (const bd_u32 *)e->d->w; Dn.y[n] = C.dY + (size_t)r0 * D; Dn.r[n] = r0;
        n++;
    }
    const uint4 *gx = bd_xq_quant_rows(C.dX, tot, (int)D, st);
    if (!gx || !bd_gemv_batch_launch(G, n, e0->g->fmt, C.tab, e0->g->I, e0->g->O, e0->g->rowWords, gx, tot, C.smem_max, st) ||
        !bd_gemv_batch_launch(U, n, e0->g->fmt, C.tab, e0->g->I, e0->g->O, e0->g->rowWords, gx, tot, C.smem_max, st)) return 0;
    const long ne = (long)tot * (long)I;
    cu_act_k<<<(unsigned)((ne + 255) / 256), 256, 0, st>>>(C.dG, C.dU, ne, C.act, C.limit, C.a, C.b);
    if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((I + 127) / 128), (unsigned)tot), 128, 0, st>>>(C.dG, C.dW, tot, (int)I);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;
    const uint4 *gh = bd_xq_quant_rows(C.dG, tot, (int)I, st);
    return gh && bd_gemv_batch_launch(Dn, n, e0->d->fmt, C.tab, e0->d->I, e0->d->O, e0->d->rowWords, gh, tot, C.smem_max, st);
}
/* a split part's bytes: gate's and up's first cols rows, down's first cols columns (rows padded to words) */
static size_t cu_split_bytes(const ColiVkExpert *e, int cols, size_t *dcb) {
    *dcb = (cu_row_bytes(e->d->fmt, cols) + 3) / 4 * 4;
    const size_t a = ((size_t)cols * e->g->rowWords * 4 + 255) / 256 * 256, b = ((size_t)cols * e->u->rowWords * 4 + 255) / 256 * 256;
    return a + b + ((size_t)e->d->O * *dcb + 255) / 256 * 256;
}
static int cu_issue_core(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows,
                         ColiVkExpert *const *pex, const float *const *pxr, const float *pw, int pn, int cols);
static int cu_xb_issue_w(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows) {
    return cu_issue_core(ex, rows, count, xrows, wrows, NULL, NULL, NULL, 0, 0);
}
/* the batch and pn host pool experts over their first cols of the hidden dimension (the CPU the rest) */
static int cu_xb_issue_split(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows,
                             ColiVkExpert *const *pex, const float *const *pxr, const float *pw, int pn, int cols) {
    if (g_exact || pn < 1 || cols < 256 || cols % 256 || cols >= C.I) return 0;
    for (int q = 0; q < pn; q++) {
        const ColiVkExpert *e = pex[q];
        if (!e || !e->g->hw || !e->u->hw || !e->d->hw || !cu_bd_fmt(e->g->fmt) || !cu_bd_fmt(e->d->fmt) ||
            e->g->O != C.I || e->d->I != C.I || e->d->O != C.D) return 0;
    }
    return cu_issue_core(ex, rows, count, xrows, wrows, pex, pxr, pw, pn, cols);
}
static int cu_issue_core(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows,
                         ColiVkExpert *const *pex, const float *const *pxr, const float *pw, int pn, int cols) {
    if (!C.xb || C.inflight || cu_sub_any() || count < 0 || (count < 1 && pn < 1) || !cu_set()) return 0;
    int tot = 0;
    for (int c = 0; c < count; c++) tot += rows[c];
    if (tot + pn < 1 || !cu_grow(tot + pn)) return 0;
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    for (int j = 0; j < tot; j++) {
        memcpy(C.hX + (size_t)j * D, xrows[j], D * 4);
        C.hW[j] = wrows ? wrows[j] : 1.f;
    }
    for (int q = 0; q < pn; q++) {
        memcpy(C.hX + (size_t)(tot + q) * D, pxr[q], D * 4);
        C.hW[tot + q] = pw ? pw[q] : 1.f;
    }
    size_t need = 0, dcb = 0;
    for (int q = 0; q < pn; q++) need += cu_split_bytes(pex[q], cols, &dcb);
    if (need > C.scap) {
        cudaFree(C.dS); C.dS = NULL; C.scap = 0;
        if (cudaMalloc(&C.dS, need) != cudaSuccess) { cudaGetLastError(); return 0; }
        C.scap = need;
    }
    const int all = tot + pn;
    cudaStream_t st = C.xs;
    int ok = cudaEventRecord(C.e0, st) == cudaSuccess &&
             cudaMemcpyAsync(C.dX, C.hX, (size_t)all * D * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             (C.act != 2 || cudaMemcpyAsync(C.dW, C.hW, (size_t)all * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
    /* the split parts' bytes up first (the copy engine, the host pool's pinned rows), so their copies run under the
     * batch's kernels */
    for (size_t q = 0, off = 0; ok && q < (size_t)pn; q++) {
        const ColiVkExpert *e = pex[q];
        const size_t sz = cu_split_bytes(e, cols, &dcb);
        const size_t ga = ((size_t)cols * e->g->rowWords * 4 + 255) / 256 * 256, ua = ((size_t)cols * e->u->rowWords * 4 + 255) / 256 * 256;
        uint8_t *sg = C.dS + off, *su = sg + ga, *sd = su + ua;
        ok = cudaMemcpyAsync(sg, e->g->hw, (size_t)cols * e->g->rowWords * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(su, e->u->hw, (size_t)cols * e->u->rowWords * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemcpy2DAsync(sd, dcb, e->d->hw, (size_t)e->d->rowWords * 4, cu_row_bytes(e->d->fmt, cols), (size_t)e->d->O,
                               cudaMemcpyHostToDevice, st) == cudaSuccess;
        off += sz;
    }
    const int batched = ok && count > 0 && cu_issue_batched(ex, rows, count, tot, st);
    if (!batched) cudaGetLastError();   /* a declined batch's launch error, if any: the loop does it all */
    for (int c = 0, r0 = 0; c < count && ok && !batched; r0 += rows[c], c++) {
        const int n = rows[c];
        if (!n) continue;
        const ColiVkExpert *e = ex[c];
        float *g = C.dG + (size_t)r0 * I, *u = C.dU + (size_t)r0 * I;
        ok = cu_gemv(g, C.dX + (size_t)r0 * D, e->g, n, st) && cu_gemv(u, C.dX + (size_t)r0 * D, e->u, n, st);
        if (!ok) break;
        const long ne = (long)n * (long)I;
        cu_act_k<<<(unsigned)((ne + 255) / 256), 256, 0, st>>>(g, u, ne, C.act, C.limit, C.a, C.b);
        if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((I + 127) / 128), (unsigned)n), 128, 0, st>>>(g, C.dW + r0, n, (int)I);
        ok = cudaPeekAtLastError() == cudaSuccess && cu_gemv(C.dY + (size_t)r0 * D, g, e->d, n, st);
    }
    /* the split parts, one launch a matrix for all of them where their form is one (a layer's), as the batch */
    int pbat = ok && pn > 1 && pn <= BD_BATCH_MAX;
    for (int q = 1; pbat && q < pn; q++)
        pbat = pex[q]->g->fmt == pex[0]->g->fmt && pex[q]->u->fmt == pex[0]->g->fmt && pex[q]->d->fmt == pex[0]->d->fmt &&
               pex[q]->g->rowWords == pex[0]->g->rowWords && pex[q]->u->rowWords == pex[0]->g->rowWords &&
               pex[q]->d->rowWords == pex[0]->d->rowWords;
    pbat = pbat && pex[0]->u->fmt == pex[0]->g->fmt && pex[0]->u->rowWords == pex[0]->g->rowWords;
    if (pbat) {
        BdBatch G = {}, U = {}, Dn = {};
        const size_t ga = ((size_t)cols * pex[0]->g->rowWords * 4 + 255) / 256 * 256;
        for (int q = 0, off = 0; q < pn; q++) {
            const size_t sz = cu_split_bytes(pex[q], cols, &dcb);
            G.W[q] = (const bd_u32 *)(C.dS + off); G.y[q] = C.dG + (size_t)(tot + q) * I; G.r[q] = tot + q;
            U.W[q] = (const bd_u32 *)(C.dS + off + ga); U.y[q] = C.dU + (size_t)(tot + q) * I; U.r[q] = tot + q;
            Dn.W[q] = (const bd_u32 *)(C.dS + off + 2 * ga); Dn.y[q] = C.dY + (size_t)(tot + q) * D; Dn.r[q] = q;
            off += (int)sz;
        }
        const uint4 *gx = bd_xq_quant_rows(C.dX, all, (int)D, st);
        pbat = gx && bd_gemv_batch_launch(G, pn, pex[0]->g->fmt, C.tab, (int)D, cols, pex[0]->g->rowWords, gx, all, C.smem_max, st) &&
               bd_gemv_batch_launch(U, pn, pex[0]->g->fmt, C.tab, (int)D, cols, pex[0]->g->rowWords, gx, all, C.smem_max, st);
        if (pbat) {   /* the activations over the rows' first cols only (their blocks of 128 are the row's) */
            float *g = C.dG + (size_t)tot * I, *u = C.dU + (size_t)tot * I;
            cu_act_k<<<(unsigned)(((long)pn * (long)I + 255) / 256), 256, 0, st>>>(g, u, (long)pn * (long)I, C.act, C.limit, C.a, C.b);
            if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((cols + 127) / 128), (unsigned)pn), 128, 0, st>>>(g, C.dW + tot, pn, (int)I);
            const uint4 *gh = cudaPeekAtLastError() == cudaSuccess ? bd_xq_quant_rows(g, pn, cols, st, (int)I) : nullptr;
            pbat = gh && bd_gemv_batch_launch(Dn, pn, pex[0]->d->fmt, C.tab, cols, (int)D, (int)(dcb / 4), gh, pn, C.smem_max, st);
        }
        if (!pbat) cudaGetLastError();   /* the loop below does them one by one */
    }
    for (size_t q = 0, off = 0; ok && !pbat && q < (size_t)pn; q++) {   /* the split parts: views of the copies, cols wide */
        const ColiVkExpert *e = pex[q];
        const size_t sz = cu_split_bytes(e, cols, &dcb);
        const size_t ga = ((size_t)cols * e->g->rowWords * 4 + 255) / 256 * 256, ua = ((size_t)cols * e->u->rowWords * 4 + 255) / 256 * 256;
        ColiVkTensor tg = *e->g, tu = *e->u, td = *e->d;
        tg.w = C.dS + off; tg.O = cols; tu.w = C.dS + off + ga; tu.O = cols;
        td.w = C.dS + off + ga + ua; td.I = cols; td.rowWords = (int)(dcb / 4);
        const size_t r = (size_t)tot + q;
        float *g = C.dG + r * I, *u = C.dU + r * I;
        ok = cu_gemv(g, C.dX + r * D, &tg, 1, st) && cu_gemv(u, C.dX + r * D, &tu, 1, st);
        if (!ok) break;
        cu_act_k<<<(unsigned)((cols + 255) / 256), 256, 0, st>>>(g, u, (long)cols, C.act, C.limit, C.a, C.b);
        if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((cols + 127) / 128), 1u), 128, 0, st>>>(g, C.dW + r, 1, cols);
        ok = cudaPeekAtLastError() == cudaSuccess && cu_gemv(C.dY + r * D, g, &td, 1, st);
        off += sz;
    }
    ok = ok && cudaMemcpyAsync(C.hY, C.dY, (size_t)all * D * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaEventRecord(C.e1, st) == cudaSuccess;
    if (!ok) {   /* nothing to join: the caller computes these experts */
        cudaStreamSynchronize(st);
        cudaGetLastError();
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(C.mx);
        C.inflight = 1;
    }
    C.nrows = all;
    C.st.batches++; C.st.experts += (unsigned long long)count; C.st.rows += (unsigned long long)tot;
    C.st.gemv_batches++;
    return 1;
}
/* the second device's scratch for `rows` rows, as cu_grow's (its device current) */
static int cu_grow2(int rows) {
    if ((size_t)rows <= C2.cap) return 1;
    size_t n = C2.cap ? C2.cap : 64;
    while (n < (size_t)rows) n *= 2;
    cudaFree(C2.dX); cudaFree(C2.dG); cudaFree(C2.dU); cudaFree(C2.dY); cudaFree(C2.dW);
    cudaFreeHost(C2.hX); cudaFreeHost(C2.hY); cudaFreeHost(C2.hW);
    C2.dX = C2.dG = C2.dU = C2.dY = C2.dW = C2.hX = C2.hY = C2.hW = NULL; C2.cap = 0;
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    if (cudaMalloc(&C2.dX, n * D * 4) != cudaSuccess || cudaMalloc(&C2.dG, n * I * 4) != cudaSuccess ||
        cudaMalloc(&C2.dU, n * I * 4) != cudaSuccess || cudaMalloc(&C2.dY, n * D * 4) != cudaSuccess ||
        cudaMalloc(&C2.dW, n * 4) != cudaSuccess || cudaHostAlloc(&C2.hX, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&C2.hY, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&C2.hW, n * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    C2.cap = n;
    return 1;
}
/* the second device's batch: cu_xb_issue_w's on its stream, its residents (pool 3) only */
static int cu_xb_issue2(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows) {
    if (!C2.on || !C2.xb || C2.inflight || count < 1) return 0;
    for (int c = 0; c < count; c++)
        if (rows[c] && (!ex[c] || ex[c]->g->pool != 3 || ex[c]->u->pool != 3 || ex[c]->d->pool != 3)) return 0;
    if (C2.fault && ++C2.batches >= C2.fault) {   /* COLI_VK_DEV2_FAULT: this batch fails, the device stops answering */
        fprintf(stderr, "[CUDA] tier: COLI_VK_DEV2_FAULT=%d: the second device's batch %d fails\n", C2.fault, C2.batches);
        C2.xb = 0;
        return 0;
    }
    int tot = 0;
    for (int c = 0; c < count; c++) tot += rows[c];
    if (tot < 1 || cudaSetDevice(C2.dev) != cudaSuccess) { cu_set(); return 0; }
    if (!cu_grow2(tot)) { cu_set(); return 0; }
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    for (int j = 0; j < tot; j++) {
        memcpy(C2.hX + (size_t)j * D, xrows[j], D * 4);
        C2.hW[j] = wrows ? wrows[j] : 1.f;
    }
    cudaStream_t st = C2.xs;
    int ok = cudaEventRecord(C2.e0, st) == cudaSuccess &&
             cudaMemcpyAsync(C2.dX, C2.hX, (size_t)tot * D * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             (C.act != 2 || cudaMemcpyAsync(C2.dW, C2.hW, (size_t)tot * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
    for (int c = 0, r0 = 0; c < count && ok; r0 += rows[c], c++) {
        const int n = rows[c];
        if (!n) continue;
        const ColiVkExpert *e = ex[c];
        float *g = C2.dG + (size_t)r0 * I, *u = C2.dU + (size_t)r0 * I;
        ok = cu_gemv_on(C2.tab, C2.smem_max, g, C2.dX + (size_t)r0 * D, e->g, n, st) &&
             cu_gemv_on(C2.tab, C2.smem_max, u, C2.dX + (size_t)r0 * D, e->u, n, st);
        if (!ok) break;
        const long ne = (long)n * (long)I;
        cu_act_k<<<(unsigned)((ne + 255) / 256), 256, 0, st>>>(g, u, ne, C.act, C.limit, C.a, C.b);
        if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((I + 127) / 128), (unsigned)n), 128, 0, st>>>(g, C2.dW + r0, n, (int)I);
        ok = cudaPeekAtLastError() == cudaSuccess && cu_gemv_on(C2.tab, C2.smem_max, C2.dY + (size_t)r0 * D, g, e->d, n, st);
    }
    ok = ok && cudaMemcpyAsync(C2.hY, C2.dY, (size_t)tot * D * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaEventRecord(C2.e1, st) == cudaSuccess;
    if (!ok) {
        cudaStreamSynchronize(st);
        cudaGetLastError();
        cu_set();
        return 0;
    }
    cu_set();
    { std::lock_guard<std::mutex> lk(C.mx); C2.inflight = 1; }
    C2.nrows = tot;
    return 1;
}
static int cu_xb_issue_dev(int dev, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                           const float *wrows) {
    return dev == 0 ? cu_xb_issue_w(ex, rows, count, xrows, wrows) : dev == 1 ? cu_xb_issue2(ex, rows, count, xrows, wrows) : 0;
}
static int cu_xb_join(const float **yrows, double *device_ms) {
    if (!C.inflight) return 0;
    cudaSetDevice(C.dev);
    cudaError_t e = cudaEventSynchronize(C.e1);
    float ms = 0.f;
    if (e == cudaSuccess) cudaEventElapsedTime(&ms, C.e0, C.e1);
    else cudaGetLastError();
    {
        std::lock_guard<std::mutex> lk(C.mx);
        C.inflight = 0;
        if (!C2.inflight) {
            for (ColiVkTensor *t : C.pending) tensor_release(t);
            C.pending.clear();
        }
    }
    if (e != cudaSuccess) return 0;
    for (int j = 0; j < C.nrows; j++) yrows[j] = C.hY + (size_t)j * C.D;
    if (device_ms) *device_ms = ms;
    C.st.device_ms += ms;
    return 1;
}
static int cu_xb_join2(const float **yrows, double *device_ms) {
    if (!C2.inflight) return 0;
    cudaSetDevice(C2.dev);
    cudaError_t e = cudaEventSynchronize(C2.e1);
    float ms = 0.f;
    if (e == cudaSuccess) cudaEventElapsedTime(&ms, C2.e0, C2.e1);
    else { cudaGetLastError(); C2.xb = 0; }   /* the device stopped answering: the tier stops using it */
    cu_set();
    {
        std::lock_guard<std::mutex> lk(C.mx);
        C2.inflight = 0;
        if (!C.inflight && !cu_sub_any()) {
            for (ColiVkTensor *t : C.pending) tensor_release(t);
            C.pending.clear();
        }
    }
    if (e != cudaSuccess) return 0;
    for (int j = 0; j < C2.nrows; j++) yrows[j] = C2.hY + (size_t)j * C.D;
    if (device_ms) *device_ms = ms;
    return 1;
}
static int cu_xb_join_dev(int dev, const float **yrows, double *device_ms) {
    return dev == 0 ? cu_xb_join(yrows, device_ms) : dev == 1 ? cu_xb_join2(yrows, device_ms) : 0;
}
static int cu_xb_busy_dev(int dev) { return dev == 0 ? C.inflight : dev == 1 && C2.inflight; }
static void cu_xb_stats(ColiVkXbStats *st) {
    *st = C.st;
    st->timestamps = 1; st->queue_shared = 0;
    st->gemm_rows = cu_stream_on() ? CU_GEMM_ROWS : 0;   /* streaming's sub-batches: below */
}

/* ---------------------------------------------------------------- streaming's sub-batches */
/* A prefill step too big for one batch (vk_tier.c's streaming): batch k of the step in half
 * k % 2, each half with its own scratch, stream and events, so the host packs one while the
 * card runs the other; the host pool's experts copied into the streaming slots on the half's
 * stream ahead of its next batch (sub_copy). An expert's rows from CU_GEMM_ROWS on the f16
 * tiles where its blocks take them (coli_cuda_bd_gemm_raw: the dense matrices' prompt tiles,
 * each weight decoded once a tile of rows), the GEMV otherwise. The single batch and the
 * sub-batches do not overlap (cu_xb_issue_w and cu_xb_sub_issue refuse while the other is in
 * flight). COLI_CUDA_TIER_STREAM=0: no sub-batches (gemm_rows 0), the tier streams nothing. */
struct CuCopy { void *d; const void *s; size_t n; };
static struct CuSub {
    cudaStream_t st; cudaEvent_t e0, e1, ecp; int made, ecp_set;   /* ecp: after its copies into the slots */
    size_t cap; float *dX, *dG, *dU, *dY, *dW, *hX, *hY, *hW; int *dI, *hI;   /* dI, hI: the gathered rows' tokens */
    int inflight, nrows;
    float *out_next, *out;   /* cu_xb_sub_out: the next issue's rows straight into the caller's page-locked rows; out: this one's */
    std::vector<CuCopy> cp;
} g_sub[2];
static int cu_stream_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_TIER_STREAM"); on = !(e && *e == '0'); }
    return on;
}
static int cu_sub_any(void) { return g_sub[0].inflight || g_sub[1].inflight; }
static size_t cu_sub_dev_row(void) { return ((size_t)2 * C.D + (size_t)2 * C.I + 1) * 4; }
static size_t cu_sub_host_row(void) { return ((size_t)2 * C.D + 1) * 4; }
static void cu_sub_free(CuSub *b) {
    cudaFree(b->dX); cudaFree(b->dG); cudaFree(b->dU); cudaFree(b->dY); cudaFree(b->dW); cudaFree(b->dI);
    cudaFreeHost(b->hX); cudaFreeHost(b->hY); cudaFreeHost(b->hW); cudaFreeHost(b->hI);
    b->dX = b->dG = b->dU = b->dY = b->dW = b->hX = b->hY = b->hW = NULL; b->dI = b->hI = NULL; b->cap = 0;
}
static int cu_sub_grow(CuSub *b, int rows) {
    if (!b->made) {
        if (cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreate(&b->e0) != cudaSuccess ||
            cudaEventCreate(&b->e1) != cudaSuccess || cudaEventCreateWithFlags(&b->ecp, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError(); return 0;
        }
        b->made = 1;
    }
    if ((size_t)rows <= b->cap) return 1;
    cu_sub_free(b);
    const size_t n = (size_t)rows, D = (size_t)C.D, I = (size_t)C.I;
    if (cudaMalloc(&b->dX, n * D * 4) != cudaSuccess || cudaMalloc(&b->dG, n * I * 4) != cudaSuccess ||
        cudaMalloc(&b->dU, n * I * 4) != cudaSuccess || cudaMalloc(&b->dY, n * D * 4) != cudaSuccess ||
        cudaMalloc(&b->dW, n * 4) != cudaSuccess || cudaHostAlloc(&b->hX, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&b->hY, n * D * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&b->hW, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc(&b->dI, n * 4) != cudaSuccess || cudaHostAlloc(&b->hI, n * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        cu_sub_free(b);
        return 0;
    }
    b->cap = n;
    return 1;
}
/* A big step's token rows on the device (cu_xb_step_x): its sub-batches gather each pair's row there by its token
 * (cu_gather_rows_k) instead of the host packing it into hX and copying hX up, K copies of every row (a GLM-5.3
 * 9.6k-token prompt: 1.6 million rows, 25 GB packed and copied). The rows are copies: the same bits.
 * COLI_CUDA_TIER_GATHER=0: packed as before. */
static struct { float *d; size_t cap; const float *h; int S; cudaStream_t st; cudaEvent_t ev; int made, set; } g_xt;
static int cu_gather_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_TIER_GATHER"); on = !(e && *e == '0'); }
    return on;
}
static int cu_xb_step_x(int S, const float *x) {
    g_xt.h = NULL; g_xt.S = 0;
    if (!x || S < 1 || !cu_gather_on() || !C.xb || !cu_set()) return 0;
    if (!g_xt.made) {
        if (cudaStreamCreateWithFlags(&g_xt.st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_xt.ev, cudaEventDisableTiming) != cudaSuccess) { cudaGetLastError(); return 0; }
        g_xt.made = 1;
    }
    const size_t n = (size_t)S * C.D;
    if (n > g_xt.cap) {
        cudaFree(g_xt.d); g_xt.d = NULL; g_xt.cap = 0;
        if (cudaMalloc(&g_xt.d, n * 4) != cudaSuccess) { cudaGetLastError(); g_xt.d = NULL; return 0; }
        g_xt.cap = n;
    }
    if (cudaMemcpyAsync(g_xt.d, x, n * 4, cudaMemcpyHostToDevice, g_xt.st) != cudaSuccess ||
        cudaEventRecord(g_xt.ev, g_xt.st) != cudaSuccess) { cudaGetLastError(); return 0; }
    g_xt.h = x; g_xt.S = S; g_xt.set = 1;
    return 1;
}
__global__ static void cu_gather_rows_k(float *dst, const float *src, const int *idx, int D) {
    const int r = blockIdx.x;
    const float4 *s4 = reinterpret_cast<const float4 *>(src + (size_t)idx[r] * D);
    float4 *d4 = reinterpret_cast<float4 *>(dst + (size_t)r * D);
    for (int i = threadIdx.x; i < D / 4; i += blockDim.x) d4[i] = s4[i];
}
/* the largest sub-batch up to rows whose two halves fit half the card's free memory (what
 * the halves hold already counts as free) and extra_budget of page-locked RAM */
static int cu_xb_sub_fit(int rows, int experts, size_t extra) {
    (void)experts;
    if (!C.xb || !cu_stream_on() || rows < 1 || cu_sub_any() || C.inflight || !cu_set()) return 0;
    if (rows > 65535) rows = 65535;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); return 0; }
    if (C.integrated) fr = coli_uma_free(fr);
    const size_t held = (g_sub[0].cap + g_sub[1].cap) * cu_sub_dev_row();
    size_t by_dev = (fr / 2 + held) / (2 * cu_sub_dev_row()), by_host = extra / (2 * cu_sub_host_row());
    size_t r = (size_t)rows;
    if (r > by_dev) r = by_dev;
    if (r > by_host) r = by_host;
    return (int)r;
}
static int cu_xb_sub_reserve(int rows, int experts) {
    (void)experts;
    if (!C.xb || !cu_stream_on() || rows < 1 || cu_sub_any() || C.inflight || !cu_set()) return 0;
    return cu_sub_grow(&g_sub[0], rows) && cu_sub_grow(&g_sub[1], rows);
}
/* the host pool's experts into the streaming slots, at the head of half h's next batch: each
 * slot takes its source's format and shape (copy_as_prep's rule) */
static int cu_xb_sub_copy(int h, ColiVkTensor *const *dst, ColiVkTensor *const *src, int n) {
    if (h < 0 || h > 1 || !C.xb || n < 1) return 0;
    for (int k = 0; k < n; k++) {
        ColiVkTensor *t = dst[k]; const ColiVkTensor *f = src[k];
        if (!t || !f || !f->w || f->pool != 5 || t->pool == 5 || f->wbytes > t->wcap || f->sbytes > t->scap) return 0;
        if (cu_bd_fmt(f->fmt) != cu_bd_fmt(t->fmt)) return 0;
    }
    for (int k = 0; k < n; k++) {
        ColiVkTensor *t = dst[k]; const ColiVkTensor *f = src[k];
        t->fmt = f->fmt; t->I = f->I; t->O = f->O; t->gs = f->gs; t->rowWords = f->rowWords;
        t->wbytes = f->wbytes; t->sbytes = f->sbytes;
        g_sub[h].cp.push_back({t->w, f->w, f->wbytes});
        if (f->sbytes && f->s && t->s) g_sub[h].cp.push_back({t->s, f->s, f->sbytes});
    }
    return 1;
}
static void cu_xb_sub_copy_drop(void) { g_sub[0].cp.clear(); g_sub[1].cp.clear(); }
/* one expert's n rows of x: its weights' tiles where they take the rows, else the GEMV */
static int cu_mm(float *y, const float *x, const ColiVkTensor *t, int n, cudaStream_t st) {
    if (n >= CU_GEMM_ROWS && cu_bd_fmt(t->fmt) && !g_exact &&
        coli_cuda_bd_gemm_raw(C.dev, t->w, t->fmt, t->I, t->O, t->rowWords, x, y, n, (void *)st)) return 1;
    return cu_gemv(y, x, t, n, st);
}
static int cu_xb_sub_issue(int h, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows) {
    if (h < 0 || h > 1) return 0;
    float *const out_next = g_sub[h].out_next;   /* cu_xb_sub_out's, for this issue only: never one after */
    g_sub[h].out_next = NULL;
    if (!C.xb || C.inflight || g_sub[h].inflight || count < 1 || !cu_set()) return 0;
    CuSub *b = &g_sub[h];
    int tot = 0;
    for (int c = 0; c < count; c++) tot += rows[c];
    if (tot < 1 || (size_t)tot > b->cap) return 0;
    const size_t D = (size_t)C.D, I = (size_t)C.I;
    /* the rows by their token where the step's rows are on the device (cu_xb_step_x), else packed */
    int gather = g_xt.h && g_xt.d && D % 4 == 0;
    for (int j = 0; j < tot && gather; j++) {
        const ptrdiff_t off = xrows[j] - g_xt.h;
        if (off < 0 || off >= (ptrdiff_t)g_xt.S * (ptrdiff_t)D || off % (ptrdiff_t)D) gather = 0;
        else b->hI[j] = (int)(off / (ptrdiff_t)D);
    }
    for (int j = 0; j < tot; j++) {
        if (!gather) memcpy(b->hX + (size_t)j * D, xrows[j], D * 4);
        b->hW[j] = wrows ? wrows[j] : 1.f;
    }
    cudaStream_t st = b->st;
    /* A slot the other half's copies filled can serve this half first: the step adds an
     * expert's rows to a new sub-batch when the one its group's copies went with is full.
     * Those copies ran on the other half's stream, so this one waits for them. */
    const CuSub *o = &g_sub[!h];
    int ok = (!o->ecp_set || cudaStreamWaitEvent(st, o->ecp, 0) == cudaSuccess) && cudaEventRecord(b->e0, st) == cudaSuccess;
    for (size_t k = 0; k < b->cp.size() && ok; k++)   /* the host pool's experts into their slots first */
        ok = cudaMemcpyAsync(b->cp[k].d, b->cp[k].s, b->cp[k].n, cudaMemcpyDefault, st) == cudaSuccess;
    b->cp.clear();
    ok = ok && cudaEventRecord(b->ecp, st) == cudaSuccess;
    if (ok) b->ecp_set = 1;
    if (gather) {
        ok = ok && cudaStreamWaitEvent(st, g_xt.ev, 0) == cudaSuccess &&
             cudaMemcpyAsync(b->dI, b->hI, (size_t)tot * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
        if (ok) {
            cu_gather_rows_k<<<(unsigned)tot, 256, 0, st>>>(b->dX, g_xt.d, b->dI, (int)D);
            ok = cudaPeekAtLastError() == cudaSuccess;
            static int said;
            if (!said++) fprintf(stderr, "[CUDA] expert batch: a prompt step's rows up once and gathered on the device for its sub-batches "
                                         "(COLI_CUDA_TIER_GATHER=0: packed on the host)\n");
        }
    } else
        ok = ok && cudaMemcpyAsync(b->dX, b->hX, (size_t)tot * D * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    ok = ok && (C.act != 2 || cudaMemcpyAsync(b->dW, b->hW, (size_t)tot * 4, cudaMemcpyHostToDevice, st) == cudaSuccess);
    int gemm = 0;
    for (int c = 0, r0 = 0; c < count && ok; r0 += rows[c], c++) {
        const int n = rows[c];
        if (!n) continue;
        const ColiVkExpert *e = ex[c];
        float *g = b->dG + (size_t)r0 * I, *u = b->dU + (size_t)r0 * I;
        gemm += n >= CU_GEMM_ROWS;
        ok = cu_mm(g, b->dX + (size_t)r0 * D, e->g, n, st) && cu_mm(u, b->dX + (size_t)r0 * D, e->u, n, st);
        if (!ok) break;
        const long ne = (long)n * (long)I;
        cu_act_k<<<(unsigned)((ne + 255) / 256), 256, 0, st>>>(g, u, ne, C.act, C.limit, C.a, C.b);
        if (C.act == 2) cu_act_v4_k<<<dim3((unsigned)((I + 127) / 128), (unsigned)n), 128, 0, st>>>(g, b->dW + r0, n, (int)I);
        ok = cudaPeekAtLastError() == cudaSuccess && cu_mm(b->dY + (size_t)r0 * D, g, e->d, n, st);
    }
    b->out = out_next;
    ok = ok && cudaMemcpyAsync(b->out ? b->out : b->hY, b->dY, (size_t)tot * D * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaEventRecord(b->e1, st) == cudaSuccess;
    if (!ok) {   /* nothing to join: the caller computes these experts */
        cudaStreamSynchronize(st);
        cudaGetLastError();
        b->out = NULL;
        return 0;
    }
    b->inflight = 1; b->nrows = tot;
    C.st.sub_batches++; C.st.sub_experts += (unsigned long long)count; C.st.sub_rows += (unsigned long long)tot;
    C.st.sub_gemm += (unsigned long long)gemm;
    return 1;
}
static int cu_xb_sub_issue_step(int h, ColiVkExpert *const *ex, const int *rows, int count, const int *assign, const float *wrows) {
    (void)h; (void)ex; (void)rows; (void)count; (void)assign; (void)wrows; return 0;   /* no grouped step here */
}
static int cu_xb_sub_join(int h, float *const *yout, double *ms) {
    if (h < 0 || h > 1 || !g_sub[h].inflight) return 0;
    CuSub *b = &g_sub[h];
    cudaSetDevice(C.dev);
    cudaError_t e = cudaEventSynchronize(b->e1);
    float t = 0.f;
    if (e == cudaSuccess) cudaEventElapsedTime(&t, b->e0, b->e1);
    else cudaGetLastError();
    b->inflight = 0;
    if (!cu_sub_any() && !C.inflight && !C2.inflight) {   /* the tensors freed meanwhile */
        std::lock_guard<std::mutex> lk(C.mx);
        for (ColiVkTensor *x : C.pending) tensor_release(x);
        C.pending.clear();
    }
    float *const src = b->out ? b->out : b->hY;
    b->out = NULL;
    if (e != cudaSuccess) return 0;
    for (int j = 0; j < b->nrows; j++)   /* rows that came down where they belong are not copied */
        if (yout[j] != src + (size_t)j * C.D) memmove(yout[j], src + (size_t)j * C.D, (size_t)C.D * 4);
    if (ms) *ms = t;
    C.st.sub_ms += t;
    return 1;
}
static int cu_host_pin(void *p, size_t bytes) {
    if (!p || !bytes || !cu_set()) return 0;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) != cudaSuccess) { cudaGetLastError(); return 0; }
    return 1;
}
static void cu_host_unpin(void *p) { if (p && cu_set() && cudaHostUnregister(p) != cudaSuccess) cudaGetLastError(); }
/* the next sub-batch issued on half h: its output rows straight into dst (page-locked; the caller's yout rows from dst on,
 * one after another), where they were copied out of the half's own host rows at its join. 0: not (pageable memory, the
 * half busy), and the join copies as before. The same bytes. */
static int cu_xb_sub_out(int h, float *dst) {
    if (h < 0 || h > 1 || !dst || g_sub[h].inflight) return 0;
    cudaPointerAttributes pa;
    if (cudaPointerGetAttributes(&pa, dst) != cudaSuccess) { cudaGetLastError(); return 0; }
    if (pa.type != cudaMemoryTypeHost) return 0;
    g_sub[h].out_next = dst;
    return 1;
}
static int cu_xb_sub_busy(int h) { return h >= 0 && h <= 1 && g_sub[h].inflight; }
static int cu_xb_sub_ready(int h) {   /* its event recorded after the copy down has completed (no wait) */
    if (h < 0 || h > 1 || !g_sub[h].inflight) return 1;
    cudaSetDevice(C.dev);
    const cudaError_t e = cudaEventQuery(g_sub[h].e1);
    if (e == cudaSuccess) return 1;
    if (e != cudaErrorNotReady) { cudaGetLastError(); return 1; }   /* the join reports it */
    return 0;
}

/* the grouped step: not here (the tier then packs each sub-batch's rows) */
static float *cu_xb_step_begin(int S, int K, const float *x) { (void)S; (void)K; (void)x; return NULL; }
static const float *cu_xb_step_sum(const float *w, const uint8_t *use, double *ms) { (void)w; (void)use; (void)ms; return NULL; }
static void cu_xb_step_end(void) {}

/* a device that reads host memory as it is (cudaDevAttrPageableMemoryAccess through the host's page tables: a GB10) */
static int cu_ats(void) {
    static int v = -1;
    if (v < 0) {
        int p = 0, t = 0;
        v = C.ready && C.integrated && cudaDeviceGetAttribute(&p, cudaDevAttrPageableMemoryAccess, C.dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&t, cudaDevAttrPageableMemoryAccessUsesHostPageTables, C.dev) == cudaSuccess && p && t;
        (void)cudaGetLastError();
    }
    return v;
}
/* a tensor over the caller's host bytes, read by the device where they are (cu_ats): rows of whole 4-byte words as
 * the device holds them (a GGUF's blocks, the per-row and grouped formats whose codes the tier keeps as they come),
 * and the scales as the device reads them where the format has any (s); the host pool's flag (pool 5), so an expert
 * of them is a host one where an entry tells; freed as a struct alone (tensor_release) */
static int cu_tensor_wrap(ColiVkTensor **t, int fmt, int I, int O, int gs, const void *w, const void *s) {
    if (!t || !w || !cu_ats() || !cu_fmt_ok(fmt, I, gs) || O < 1 || ((uintptr_t)w & 3) || ((uintptr_t)s & 3)) return 0;
    const int rw = cu_row_words(fmt, I);
    if ((size_t)rw * 4 != cu_tensor_row_bytes(fmt, I)) return 0;   /* rows padded on the device: not the caller's bytes */
    if (!cu_grouped(fmt)) gs = 0;
    const size_t sf = cu_scale_floats(fmt, I, O, gs);
    static float one_scale[1] = {1.0f};   /* a format with no scales of its own reads one (the uploader's sc[0] = 1) */
    if (sf && !s) { if (sf != 1) return 0; s = one_scale; }
    ColiVkTensor *n = (ColiVkTensor *)calloc(1, sizeof *n);
    if (!n) return 0;
    n->fmt = fmt; n->I = I; n->O = O; n->gs = gs; n->pool = 5; n->wrap = 1;
    n->rowWords = rw; n->wbytes = n->wcap = (size_t)rw * 4 * (size_t)O;
    n->sbytes = n->scap = sf * sizeof(float);
    n->w = n->hw = (uint8_t *)w;
    n->s = n->hs = sf ? (float *)s : NULL;
    *t = n;
    return 1;
}

/* ---------------------------------------------------------------- the table */
static const CuTierOps g_ops = {
    CU_TIER_OPS_VERSION,
    cu_available, cu_device_name, cu_device_shares_ram, cu_device_local_bytes, cu_mem_budget, cu_dev_info, cu_dev2_open_env,
    cu_block_bytes, cu_block_bytes_dev, cu_buffer_alignment, cu_pool_stats, cu_tier_pool_limit, cu_tier_pool_limit_dev,
    cu_tier_extra_pool_limit, cu_tier_host_pool,
    cu_block_elems, cu_tensor_row_bytes, cu_tensor_scale_count, cu_tensor_payload, cu_tensor_alloc_bytes,
    cu_tier_tensor_pad, cu_tier_tensor_extra, cu_tier_tensor_like, cu_tensor_commit, cu_tensor_refill, cu_tensor_refill_as,
    cu_tensor_copy, cu_tensor_free, cu_tensor_bytes, cu_tensor_info, cu_tensor_host_rows,
    cu_xb_init, cu_xb_init_dev, cu_xb_ready, cu_xb_ready_dev, cu_xb_queue_shared, cu_xb_expert, cu_xb_expert_free,
    cu_xb_expert_tensors, cu_xb_expert_entry, cu_xb_issue_w, cu_xb_issue_dev, cu_xb_join, cu_xb_join_dev, cu_xb_busy_dev,
    cu_xb_stats,
    cu_xb_step_begin, cu_xb_step_sum, cu_xb_step_end, cu_xb_sub_fit, cu_xb_sub_reserve, cu_xb_sub_issue, cu_xb_sub_issue_step,
    cu_xb_sub_join, cu_xb_sub_busy, cu_xb_sub_copy, cu_xb_sub_copy_drop, cu_xb_issue_split,
    cu_xb_step_x, cu_tensor_upload_rows, cu_xb_sub_out, cu_host_pin, cu_host_unpin, cu_xb_sub_ready,
    cu_ats, cu_tensor_wrap, cu_dev_cuda, cu_tier_tensor_bare,
};
extern "C" COLI_CUDA_DLLEXPORT const CuTierOps *coli_cuda_tier_ops(void) { return &g_ops; }
