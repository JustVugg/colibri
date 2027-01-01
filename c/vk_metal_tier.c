/* vk_metal_tier.c -- the routed-expert tier's device side on Metal: the backend_vulkan.h calls vk_tier.c makes
 * (compiled as it is for the Metal build, METAL=1), so its whole logic (the warm start from the history, the
 * promotions and evictions under the budget, the report) runs the experts the GPU holds.
 *
 *   - the tier's tensors are Metal buffers in the memory the CPU shares: coli_vk_tier_tensor_pad hands their rows
 *     and scales out to be filled in place, coli_vk_tensor_commit has nothing to copy, and the CPU can read them
 *     where they are (coli_vk_tensor_host_rows);
 *   - the pools (1 the tier's, 4 its extra layers') count their bytes against the limits vk_tier.c sets;
 *   - the expert batch packs the rows given into one buffer, then for each expert its gate and up products (the
 *     chain's matmul: q36_dot_gq for a GGUF's blocks, vkc_qmv for the per-row formats), one activation over every
 *     row (chain.metal's vkc_xb_act, expert_act.comp's arithmetic) and its down product, as one batch of the serial
 *     encoder, committed without a wait; the join waits for it and hands the rows back in the order given.
 *
 * A GGUF's experts (each in one slot buffer, gate, up, down) run on the Qwen3.6 graph's fused kernels, two dispatches
 * for up to 8 experts (COLI_METAL_XB_FUSED=0: four an expert, the chain's products and vkc_xb_act).
 * A prompt step's cold experts stream through two halves of sub-batch buffers (vk_tier.c's streaming), from 9 rows
 * an expert (COLI_VK_TIER_GEMM_ROWS). What it declines the way a Vulkan device without it declines, and vk_tier.c
 * then does without: the second device, the host pool and the grouped step. Fully resident GGUF SwiGLU layers can
 * run in the chain by address. DeepSeek V4's activation runs an expert at a time (vkc_xb_act's act 2, then vkc_xb_v4q). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include "backend_vulkan.h"
#include "vk_chain.h"
#include "vk_tier.h"
#include "qwen36_gpu.h"
#include "vk_metal_int.h"

/* ---- the device, as the tier sizes itself by it ---------------------------------------------------------------- */

int coli_vk_available(void) { return vkm_open(); }
int coli_vk_dev2_open_env(void) { return 0; }
int coli_vk_dev_info(int dev, ColiVkDevInfo *out) {
    if (dev != 0 || !out || !vkm_open()) return 0;
    double used = 0, bud = 0;
    coli_vk_mem_budget(&used, &bud);
    memset(out, 0, sizeof *out);
    out->name = coli_vk_device_name();
    out->integrated = 1; out->shares_ram = 1;
    out->local_bytes = coli_vk_device_local_bytes();
    out->has_budget = 1;
    out->free_bytes = bud > used ? (size_t)((bud - used) * 1e9) : 0;
    out->buf_align = 256;
    return 1;
}
size_t coli_vk_buffer_alignment(void) { return 256; }
size_t coli_vk_block_bytes(size_t def) { return def; }   /* each tensor its own buffer: a "block" is the tier's count */
size_t coli_vk_block_bytes_dev(int dev, size_t def) { return dev == 0 ? def : 0; }
int coli_vk_window_trunk_first_on(void) { return 0; }
int coli_vk_tier_host_pool(void) { return 0; }   /* no bus between the CPU's RAM and the GPU's: no host pool */
size_t coli_vk_tier_host_heap_room(void) { return 0; }
int coli_vk_tier_copies_down(void) { return 0; }

/* ---- the pools -------------------------------------------------------------------------------------------------- */

#define VKM_POOLS 6
static pthread_mutex_t g_pmx = PTHREAD_MUTEX_INITIALIZER;
static struct {
    size_t limit, used, peak, tensors, payload;
    unsigned long long allocs, frees, refusals;
} g_pool[VKM_POOLS];

void coli_vk_tier_pool_limit(size_t bytes) { pthread_mutex_lock(&g_pmx); g_pool[1].limit = bytes; pthread_mutex_unlock(&g_pmx); }
void coli_vk_tier_pool_limit_dev(int dev, size_t bytes) { if (dev == 0) coli_vk_tier_pool_limit(bytes); }
void coli_vk_tier_extra_pool_limit(size_t bytes) { pthread_mutex_lock(&g_pmx); g_pool[4].limit = bytes; pthread_mutex_unlock(&g_pmx); }
void coli_vk_pool_stats(int pool, ColiVkPoolStats *st) {
    if (!st) return;
    memset(st, 0, sizeof *st);
    if (pool < 1 || pool >= VKM_POOLS) return;
    pthread_mutex_lock(&g_pmx);
    st->blocks = g_pool[pool].tensors ? 1 : 0;
    st->live = (int)g_pool[pool].tensors;
    st->total = st->used = g_pool[pool].used;
    st->peak_used = g_pool[pool].peak;
    st->limit = g_pool[pool].limit;
    st->tensors = g_pool[pool].tensors; st->payload = g_pool[pool].payload;
    st->allocs = g_pool[pool].allocs; st->frees = g_pool[pool].frees; st->refusals = g_pool[pool].refusals;
    pthread_mutex_unlock(&g_pmx);
}
struct VkmSlot { q36_tensor *buf; ColiVkTensor *m[3]; size_t cap; };
void vkm_pool_release(ColiVkTensor *t) {
    VkmSlot *s = t->slot;
    if (s) {   /* the slot goes with its last matrix (each matrix's view holds the buffer until it is freed) */
        s->m[t->role] = NULL; t->slot = NULL;
        if (!s->m[0] && !s->m[1] && !s->m[2]) { q36_tensor_free(s->buf); free(s); }
    }
    int p = t->pool;
    if (p < 1 || p >= VKM_POOLS) return;
    pthread_mutex_lock(&g_pmx);
    g_pool[p].used -= t->wcap + t->scap;
    g_pool[p].payload -= t->bytes;
    g_pool[p].tensors--; g_pool[p].frees++;
    pthread_mutex_unlock(&g_pmx);
}

/* ---- the tier's tensors ------------------------------------------------------------------------------------------ */

/* scales as backend_vulkan.c counts them: one (unused, set to 1) for the float and block formats, one a row for
 * int8 and int4 a row, one a group for the grouped formats */
size_t coli_vk_tensor_scale_count(int fmt, int I, int O, int gs) {
    if (fmt == 10 || fmt == 11 || fmt == 14 || (fmt >= 100 && fmt < 200)) return 1;
    if (fmt == 4 || fmt == 7 || fmt == 12 || fmt == 13) return gs > 0 ? (size_t)O * (((size_t)I + gs - 1) / gs) : 0;
    return (size_t)O;
}
size_t coli_vk_tensor_alloc_bytes(int fmt, int I, int O, int gs, size_t *scale_bytes) {
    if ((fmt == 4 || fmt == 7 || fmt == 12 || fmt == 13) && gs < 1) { if (scale_bytes) *scale_bytes = 0; return 0; }
    if (scale_bytes) *scale_bytes = coli_vk_tensor_scale_count(fmt, I, O, gs) * sizeof(float);
    return coli_vk_tensor_row_bytes(fmt, I) * (size_t)O;
}
size_t coli_vk_tensor_bytes(const ColiVkTensor *t) { return t ? t->bytes : 0; }

static int tier_alloc(int pool, ColiVkTensor **out, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s,
                      uint8_t **rows, size_t *stride, float **scales) {
    if (!out || I < 1 || O < 1 || !vkm_open()) return 0;
    if (fmt != 4 && fmt != 7 && fmt != 12 && fmt != 13) gs = 0;
    if (!vkm_fmt_ok(fmt, gs)) return 0;
    size_t sb = 0, wb = coli_vk_tensor_alloc_bytes(fmt, I, O, gs, &sb);
    if (!wb) return 0;
    size_t wcap = wb > pad_w ? wb : pad_w, scap = sb > pad_s ? sb : pad_s;
    pthread_mutex_lock(&g_pmx);
    if (g_pool[pool].limit && g_pool[pool].used + wcap + scap > g_pool[pool].limit) {
        g_pool[pool].refusals++;
        pthread_mutex_unlock(&g_pmx);
        return 0;
    }
    g_pool[pool].used += wcap + scap;
    pthread_mutex_unlock(&g_pmx);
    ColiVkTensor *t = calloc(1, sizeof *t);
    if (t) {
        t->w = q36_tensor_new(wcap);
        t->sc = scap ? q36_tensor_new(scap) : NULL;
    }
    if (!t || !t->w || (scap && !t->sc)) {
        if (t) { q36_tensor_free(t->w); q36_tensor_free(t->sc); free(t); }
        pthread_mutex_lock(&g_pmx); g_pool[pool].used -= wcap + scap; pthread_mutex_unlock(&g_pmx);
        return 0;
    }
    t->fmt = fmt; t->I = I; t->O = O; t->gs = gs; t->pool = pool;
    t->wcap = wcap; t->scap = scap; t->bytes = wb + sb;
    pthread_mutex_lock(&g_pmx);
    if (g_pool[pool].used > g_pool[pool].peak) g_pool[pool].peak = g_pool[pool].used;
    g_pool[pool].tensors++; g_pool[pool].allocs++; g_pool[pool].payload += t->bytes;
    pthread_mutex_unlock(&g_pmx);
    *out = t;
    if (rows) *rows = q36_tensor_data(t->w);
    if (stride) *stride = coli_vk_tensor_row_bytes(fmt, I);
    if (scales) *scales = t->sc ? q36_tensor_data(t->sc) : NULL;
    if (t->sc && coli_vk_tensor_scale_count(fmt, I, O, gs) == 1 && (fmt == 10 || fmt == 11 || fmt == 14 || fmt >= 100))
        *(float *)q36_tensor_data(t->sc) = 1.f;
    return 1;
}
int coli_vk_tier_tensor_pad(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s,
                            uint8_t **rows, size_t *stride, float **scales) {
    if (dev != 0) return 0;   /* 1 the second device, 2 the host pool: neither here */
    return tier_alloc(1, t, fmt, I, O, gs, pad_w, pad_s, rows, stride, scales);
}
int coli_vk_tier_tensor_dev(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride,
                            float **scales) {
    return coli_vk_tier_tensor_pad(dev, t, fmt, I, O, gs, 0, 0, rows, stride, scales);
}
int coli_vk_tier_tensor(ColiVkTensor **t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride, float **scales) {
    return coli_vk_tier_tensor_pad(0, t, fmt, I, O, gs, 0, 0, rows, stride, scales);
}
int coli_vk_tier_tensor_extra(ColiVkTensor **t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride,
                              float **scales) {
    return tier_alloc(4, t, fmt, I, O, gs, 0, 0, rows, stride, scales);
}
/* the CPU wrote them where the GPU reads them: nothing to copy */
int coli_vk_tensor_commit(ColiVkTensor *const *t, int n) { (void)t; (void)n; return vkm_open(); }
int coli_vk_tensor_refill(ColiVkTensor *t, uint8_t **rows, size_t *stride, float **scales) {
    if (!t || !t->pool) return 0;
    *rows = q36_tensor_data(t->w);
    *stride = coli_vk_tensor_row_bytes(t->fmt, t->I);
    *scales = t->sc ? q36_tensor_data(t->sc) : NULL;
    return 1;
}
/* A slot's matrices one after the other at their rows' bytes, gate, up, down: a matrix's place is the bytes of the
 * ones before it. A streaming slot refilled in another format (vk_tier.c refills its three in that order) moves each
 * to its new place, the one before it already in its new format. */
static size_t slot_off(const VkmSlot *s, int role) {
    size_t off = 0;
    for (int k = 0; k < role; k++)
        if (s->m[k]) off += coli_vk_tensor_row_bytes(s->m[k]->fmt, s->m[k]->I) * (size_t)s->m[k]->O;
    return off;
}
static int slot_place(ColiVkTensor *t) {
    VkmSlot *s = t->slot;
    size_t off = slot_off(s, t->role), need = coli_vk_tensor_row_bytes(t->fmt, t->I) * (size_t)t->O;
    if (off + need > s->cap) return 0;
    q36_tensor *v = q36_tensor_view(s->buf, off, s->cap - off);
    if (!v) return 0;
    q36_tensor_free(t->w);
    t->w = v;
    return 1;
}
int coli_vk_tensor_refill_as(ColiVkTensor *t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride,
                             float **scales) {
    if (!t || !t->pool) return 0;
    if (fmt != 4 && fmt != 7 && fmt != 12 && fmt != 13) gs = 0;
    if (t->fmt != fmt || t->I != I || t->O != O || t->gs != gs) {
        size_t sb = 0, wb = coli_vk_tensor_alloc_bytes(fmt, I, O, gs, &sb);
        if (!vkm_fmt_ok(fmt, gs) || !wb || wb > t->wcap || sb > t->scap) return 0;
        pthread_mutex_lock(&g_pmx);
        g_pool[t->pool].payload += wb + sb - t->bytes;
        pthread_mutex_unlock(&g_pmx);
        t->fmt = fmt; t->I = I; t->O = O; t->gs = gs; t->bytes = wb + sb;
        if (t->sc && coli_vk_tensor_scale_count(fmt, I, O, gs) == 1 && (fmt == 10 || fmt == 11 || fmt == 14 || fmt >= 100))
            *(float *)q36_tensor_data(t->sc) = 1.f;
    }
    if (t->slot && !slot_place(t)) return 0;
    return coli_vk_tensor_refill(t, rows, stride, scales);
}
int coli_vk_tier_tensor_like(int dev, ColiVkTensor **t, const ColiVkTensor *src, size_t pad_w, size_t pad_s) {
    uint8_t *rows; size_t stride; float *sc;
    if (dev != 0 || !src || !tier_alloc(1, t, src->fmt, src->I, src->O, src->gs, pad_w, pad_s, &rows, &stride, &sc))
        return 0;
    memcpy(rows, q36_tensor_data(src->w), coli_vk_tensor_row_bytes(src->fmt, src->I) * (size_t)src->O);
    if (sc && src->sc) {
        size_t ns = coli_vk_tensor_scale_count(src->fmt, src->I, src->O, src->gs) * sizeof(float);
        memcpy(sc, q36_tensor_data(src->sc), ns <= src->scap ? ns : src->scap);
    }
    return 1;
}
int coli_vk_tensor_copy(ColiVkTensor *const *dst, ColiVkTensor *const *src, int n) {
    for (int i = 0; i < n; i++) {
        if (!dst[i] || !src[i]) return 0;
        size_t wb = coli_vk_tensor_row_bytes(src[i]->fmt, src[i]->I) * (size_t)src[i]->O;
        if (wb > dst[i]->wcap) return 0;
        memcpy(q36_tensor_data(dst[i]->w), q36_tensor_data(src[i]->w), wb);
        if (dst[i]->sc && src[i]->sc) {
            size_t sb = src[i]->scap < dst[i]->scap ? src[i]->scap : dst[i]->scap;
            memcpy(q36_tensor_data(dst[i]->sc), q36_tensor_data(src[i]->sc), sb);
        }
    }
    return 1;
}
int coli_vk_tensor_info(const ColiVkTensor *t, ColiVkTensorInfo *o) {
    if (!t || !o) return 0;
    o->wbuf = t->w; o->sbuf = t->sc;
    o->fmt = t->fmt; o->I = t->I; o->O = t->O; o->gs = t->gs; o->wide = 0;
    o->rowWords = (int)((coli_vk_tensor_row_bytes(t->fmt, t->I) + 3) / 4);
    return 1;
}
/* the host pool's tensors the CPU computes in place; here no tensor is one */
const void *coli_vk_tensor_host_rows(const ColiVkTensor *t, const void **scales) {
    (void)t;
    if (scales) *scales = NULL;
    return NULL;
}

/* ---- the expert batch --------------------------------------------------------------------------------------------- */

struct ColiVkExpert { ColiVkTensor *g, *u, *d; };
typedef struct {
    q36_tensor *x, *gt, *ut, *y;     /* rows x D, rows x I (gate, then the activation), rows x I (up), rows x D */
    q36_tensor *pairs;               /* the fused kernels' (slot, row) entries, one a row */
    size_t cap;                      /* the rows they hold */
} XbBufs;
static struct {
    int on, D, I, act;
    float limit, a, b;
    XbBufs main;                     /* coli_vk_xb_issue_w's */
    q36_tensor *cpu;                 /* mixed decode, CPU results in router order */
    int cpu_rows;
    int inflight, rows;
    double ms;                       /* the batch's device time (q36_gpu_flush_timed, filled at the sync) */
    struct { XbBufs b; int busy, rows, mark; } half[2];   /* a prompt step's sub-batches (vk_tier.c's streaming) */
    ColiVkXbStats st;
} XB;

/* the rows from which a cold expert of a prompt step goes to the GPU (vk_tier.c's G): q36_dot_gq takes more than 8
 * rows on the matrix units; COLI_VK_TIER_GEMM_ROWS sets it, 0 keeps every cold expert on the CPU (no streaming) */
static int xb_gemm_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_VK_TIER_GEMM_ROWS"); r = e && *e ? atoi(e) : 9; if (r < 0) r = 0; }
    return r;
}
int coli_vk_xb_init(int D, int I, int act, float limit, float a, float b) {
    if (!vkm_open() || D < 1 || I < 1 || !q36_chain_ready("vkc_xb_act")) return 0;
    if (act != COLI_VK_ACT_SWIGLU && act != COLI_VK_ACT_SITU && act != COLI_VK_ACT_SWIGLU_V4) return 0;
    if (act == COLI_VK_ACT_SWIGLU_V4 && !q36_chain_ready("vkc_xb_v4q")) return 0;   /* V4's weighs and requantizes */
    if (XB.on && (XB.D != D || XB.I != I)) return 0;   /* one geometry a process */
    XB.on = 1; XB.D = D; XB.I = I; XB.act = act; XB.limit = limit; XB.a = a; XB.b = b;
    XB.st.queue_shared = 1;
    return 1;
}
int coli_vk_xb_init_dev(int dev, int D, int I, int act, float limit, float a, float b) {
    return dev == 0 ? coli_vk_xb_init(D, I, act, limit, a, b) : 0;
}
int coli_vk_xb_ready(void) { return XB.on; }
int coli_vk_xb_ready_dev(int dev) { return dev == 0 && XB.on; }
int coli_vk_xb_queue_shared(void) { return 1; }
/* An expert of a GGUF's blocks in the tier's pool: its three matrices into one slot buffer (gate, up, down at their
 * rows' bytes), each matrix a view of it, so a batch of them runs on the Qwen3.6 graph's fused kernels (two dispatches
 * for up to 8 experts instead of four an expert). The bytes the matrices held stay counted, now in the slot. */
static void xb_combine(ColiVkExpert *e) {
    ColiVkTensor *m[3] = {e->g, e->u, e->d};
    size_t cap = 0;
    for (int k = 0; k < 3; k++) {
        if (m[k]->slot || !m[k]->pool || m[k]->fmt < 100) return;
        cap += m[k]->wcap;
    }
    VkmSlot *s = calloc(1, sizeof *s);
    if (!s || !(s->buf = q36_tensor_new(cap))) { free(s); return; }
    s->cap = cap;
    size_t off = 0;
    for (int k = 0; k < 3; k++) {
        size_t b = coli_vk_tensor_row_bytes(m[k]->fmt, m[k]->I) * (size_t)m[k]->O;
        memcpy((uint8_t *)q36_tensor_data(s->buf) + off, q36_tensor_data(m[k]->w), b);
        off += b;
        s->m[k] = m[k]; m[k]->slot = s; m[k]->role = k;
    }
    for (int k = 0; k < 3; k++) slot_place(m[k]);
}
ColiVkExpert *coli_vk_xb_expert(ColiVkTensor *gate, ColiVkTensor *up, ColiVkTensor *down) {
    if (!XB.on || !gate || !up || !down || gate->I != XB.D || gate->O != XB.I || up->I != XB.D || up->O != XB.I ||
        down->I != XB.I || down->O != XB.D)
        return NULL;
    ColiVkExpert *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->g = gate; e->u = up; e->d = down;
    xb_combine(e);
    return e;
}
void coli_vk_xb_expert_free(ColiVkExpert *e) {
    if (!e) return;
    coli_vk_tensor_free(e->g); coli_vk_tensor_free(e->u); coli_vk_tensor_free(e->d);
    free(e);
}
void coli_vk_xb_expert_tensors(const ColiVkExpert *e, ColiVkTensor **g, ColiVkTensor **u, ColiVkTensor **d) {
    if (g) *g = e ? e->g : NULL;
    if (u) *u = e ? e->u : NULL;
    if (d) *d = e ? e->d : NULL;
}

static size_t xb_row_bytes(void) { return (size_t)(2 * XB.D + 2 * XB.I) * 4; }
static int bufs_grow(XbBufs *b, size_t rows) {
    if (rows <= b->cap) return 1;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < rows) cap *= 2;
    q36_tensor *x = q36_tensor_new(cap * XB.D * 4), *g = q36_tensor_new(cap * XB.I * 4),
               *u = q36_tensor_new(cap * XB.I * 4), *y = q36_tensor_new(cap * XB.D * 4), *p = q36_tensor_new(cap * 4);
    if (!x || !g || !u || !y || !p) {
        q36_tensor_free(x); q36_tensor_free(g); q36_tensor_free(u); q36_tensor_free(y); q36_tensor_free(p);
        return 0;
    }
    q36_tensor_free(b->x); q36_tensor_free(b->gt); q36_tensor_free(b->ut); q36_tensor_free(b->y); q36_tensor_free(b->pairs);
    b->x = x; b->gt = g; b->ut = u; b->y = y; b->pairs = p; b->cap = cap;
    XB.st.scratch_bytes = (XB.main.cap + XB.half[0].b.cap + XB.half[1].b.cap) * xb_row_bytes();
    return 1;
}
/* one product of an expert over its rows [r0, r0 + n) of the packed buffers */
static int xb_proj(const ColiVkTensor *t, q36_tensor *in, int in_w, q36_tensor *out, int out_w, size_t r0, int n) {
    q36_tensor *xv = q36_tensor_view(in, r0 * (size_t)in_w * 4, (size_t)n * in_w * 4);
    q36_tensor *yv = q36_tensor_view(out, r0 * (size_t)out_w * 4, (size_t)n * out_w * 4);
    int ok = xv && yv && vkm_mm(t, xv, yv, n);
    q36_tensor_free(xv); q36_tensor_free(yv);
    return ok;
}
/* COLI_METAL_XB_FUSED (on): a batch whose experts are all slots of one layer's GGUF types, with SwiGLU and no clamp,
 * on the fused kernels; 0 runs every batch an expert at a time */
static int xb_fused_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_METAL_XB_FUSED"); on = !(e && *e == '0'); }
    return on;
}
/* Only the resident decode path may bypass vkt_issue. Respect its CPU decision and the switches that
 * ask for individual products or exact arithmetic. The prompt still uses the streaming tier. */
int vkc_moe_ready(void) {
    int supported = XB.act == COLI_VK_ACT_SWIGLU || (XB.act == COLI_VK_ACT_SITU && XB.a > 0 && XB.b > 0);
    return XB.on && supported && xb_fused_on() && !q36_gpu_is_exact() &&
           (!vkt_ready() || (vkt_takes(1) && vkt_holds_all())) && q36_chain_moe_ready();
}

int coli_vk_xb_expert_entry(const ColiVkExpert *e, uint32_t *entry) {
    _Static_assert(COLI_VK_XB_ENTRY == 32, "must match q36_chain_slot in metal/qwen36.metal");
    if (!e || !entry || !e->g->slot || e->g->slot != e->u->slot || e->g->slot != e->d->slot ||
        e->g->fmt != e->u->fmt || e->g->fmt < 100 || e->d->fmt < 100) return 0;
    uint64_t addr = q36_chain_expert_address(e->g->slot->buf);
    if (!addr) return 0;
    /* Metal reads one address: the slot packs gate, up and down. vk_dmoe.h also reads the layer's
     * two format words and the resident bit to choose the kernels. */
    memset(entry, 0, COLI_VK_XB_ENTRY * sizeof *entry);
    memcpy(entry, &addr, sizeof addr);
    entry[12] = e->g->fmt;
    entry[15] = e->d->fmt;
    entry[18] = 1;
    return 1;
}
static int xb_fused(ColiVkExpert *const *ex, int count, q36_gq_experts *t) {
    if (!xb_fused_on() || XB.act != COLI_VK_ACT_SWIGLU || XB.limit > 0) return 0;
    const ColiVkExpert *e0 = ex[0];
    for (int c = 0; c < count; c++) {
        const ColiVkExpert *e = ex[c];
        if (!e->g->slot || e->g->slot != e->u->slot || e->g->slot != e->d->slot || e->g->fmt != e0->g->fmt ||
            e->u->fmt != e0->u->fmt || e->d->fmt != e0->d->fmt)
            return 0;
    }
    memset(t, 0, sizeof *t);
    t->gate = e0->g->fmt - 100; t->up = e0->u->fmt - 100; t->down = e0->d->fmt - 100;
    for (int k = 0; k < 8; k++) t->sg[k] = t->su[k] = t->sd[k] = 1.f;
    return 1;
}
/* the fused kernels over the packed rows: up to 8 experts a call, each row a (slot, row) pair, topk 1 */
static int xb_encode_fused(XbBufs *b, ColiVkExpert *const *ex, const int *rows, int count, size_t total,
                           const q36_gq_experts *t) {
    uint32_t *pp = q36_tensor_data(b->pairs);
    for (size_t j = 0, c = 0; c < (size_t)count; c++)
        for (int r = 0; r < rows[c]; r++, j++) pp[j] = ((uint32_t)(c % 8) << 28) | (uint32_t)j;
    for (int pass = 0; pass < 2; pass++) {
        int first = 0;
        for (int c0 = 0; c0 < count; c0 += 8) {
            q36_tensor *slots[8] = {0};
            int n = 0;
            for (int k = 0; k < 8 && c0 + k < count; k++) { slots[k] = ex[c0 + k]->g->slot->buf; n += rows[c0 + k]; }
            int ok = pass == 0 ? q36_expert_gate_up_gq(b->gt, b->x, b->pairs, first, n, slots, (int)total, XB.D, XB.I, 1, t)
                               : q36_expert_down_gq(b->y, b->gt, b->pairs, first, n, slots, (int)total, XB.D, XB.I, 1, t);
            if (!ok) return 0;
            first += n;
        }
    }
    return 1;
}
/* the rows packed, every expert's gate and up, the activation over all of them, every expert's down: encoded on the
 * current batch, not yet committed. *total: the rows. 0 when a buffer could not grow or a product was declined. */
static int xb_encode(XbBufs *b, int grow, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                     const float *wrows, size_t *total) {
    if (!XB.on || count < 1 || !ex || !rows || !xrows) return 0;
    size_t n = 0;
    for (int c = 0; c < count; c++) {
        if (!ex[c] || rows[c] < 1) return 0;
        n += (size_t)rows[c];
    }
    if (grow ? !bufs_grow(b, n) : n > b->cap) return 0;
    const int D = XB.D, I = XB.I;
    float *x = q36_tensor_data(b->x);
    for (size_t j = 0; j < n; j++) memcpy(x + j * D, xrows[j], (size_t)D * 4);
    *total = n;
    q36_gq_experts ft;
    if (xb_fused(ex, count, &ft) && xb_encode_fused(b, ex, rows, count, n, &ft)) {
        XB.st.batches++; XB.st.experts += (unsigned long long)count; XB.st.rows += n; XB.st.grouped_batches++;
        return 1;
    }
    int ok = 1;
    size_t r0 = 0;
    for (int c = 0; ok && c < count; r0 += (size_t)rows[c], c++)
        ok = xb_proj(ex[c]->g, b->x, D, b->gt, I, r0, rows[c]) && xb_proj(ex[c]->u, b->x, D, b->ut, I, r0, rows[c]);
    if (ok) {
        struct { int n, act; float limit, a, b; } ap = {(int)(n * (size_t)I), XB.act, XB.limit, XB.a, XB.b};
        q36_tensor *bufs[2] = {b->gt, b->ut};
        ok = q36_chain_run("vkc_xb_act", bufs, 2, &ap, sizeof ap, (uint32_t)((n * (size_t)I + 255) / 256), 1, 1,
                           256, 1, 1);
    }
    if (ok && XB.act == COLI_VK_ACT_SWIGLU_V4) {   /* each row times its route weight, bf16, E4M3 in blocks of 128 */
        float *w = q36_tensor_data(b->pairs);      /* the fused kernels' entries, unused on this path: the weights */
        for (size_t j = 0; j < n; j++) w[j] = wrows ? wrows[j] : 1.f;
        struct { int rows, n; } vp = {(int)n, I};
        q36_tensor *bufs[2] = {b->gt, b->pairs};
        ok = q36_chain_run("vkc_xb_v4q", bufs, 2, &vp, sizeof vp, (uint32_t)((I + 127) / 128), (uint32_t)n, 1,
                           128, 1, 1);
    }
    r0 = 0;
    for (int c = 0; ok && c < count; r0 += (size_t)rows[c], c++) ok = xb_proj(ex[c]->d, b->gt, I, b->y, D, r0, rows[c]);
    *total = n;
    if (ok) { XB.st.batches++; XB.st.experts += (unsigned long long)count; XB.st.rows += n; }
    return ok;
}
int coli_vk_xb_issue_w(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                       const float *wrows) {
    if (!XB.on || XB.inflight) return 0;
    size_t total = 0;
    int ok = xb_encode(&XB.main, 1, ex, rows, count, xrows, wrows, &total);   /* wrows: V4's activation weighs them */
    XB.ms = 0;
    ok = q36_gpu_flush_timed(&XB.ms) && ok;
    if (!ok) { q36_gpu_sync(); return 0; }   /* nothing half done stays in flight: the CPU computes them */
    XB.inflight = 1; XB.rows = (int)total;
    XB.st.gemv_batches++;
    return 1;
}
int coli_vk_xb_issue(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows) {
    return coli_vk_xb_issue_w(ex, rows, count, xrows, NULL);
}
int coli_vk_xb_issue_dev(int dev, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                         const float *wrows) {
    return dev == 0 ? coli_vk_xb_issue_w(ex, rows, count, xrows, wrows) : 0;
}
int coli_vk_xb_join(const float **yrows, double *device_ms) {
    if (!XB.inflight) { if (device_ms) *device_ms = 0; return 0; }
    int ok = vkm_sync();
    XB.inflight = 0;
    if (device_ms) *device_ms = ok ? XB.ms : 0;
    if (ok) XB.st.device_ms += XB.ms;
    if (ok && yrows) {
        const float *y = q36_tensor_data(XB.main.y);
        for (int j = 0; j < XB.rows; j++) yrows[j] = y + (size_t)j * XB.D;
    }
    return ok;
}
int coli_vk_xb_join_dev(int dev, const float **yrows, double *device_ms) {
    return dev == 0 ? coli_vk_xb_join(yrows, device_ms) : 0;
}
int vkm_xb_mix(VkcBuf *out, const int *map, const float *weights, const float *cpu, int k) {
    if (!XB.inflight || k < 1 || k > 32 || out->bytes < (size_t)XB.D * sizeof(float)) return 0;
    const size_t bytes = (size_t)XB.D * sizeof(float);
    if (XB.cpu_rows < k) {
        q36_tensor *buf = q36_tensor_new(bytes * k);
        if (!buf) return 0;
        q36_tensor_free(XB.cpu);
        XB.cpu = buf;
        XB.cpu_rows = k;
    }
    struct { int d, k, row[32]; float w[32]; } p = {.d = XB.D, .k = k};
    float *host = q36_tensor_data(XB.cpu);
    for (int i = 0; i < k; i++) {
        if (map[i] >= XB.rows) return 0;
        p.row[i] = map[i]; p.w[i] = weights[i];
        if (map[i] < 0) memcpy(host + (size_t)i * XB.D, cpu + (size_t)i * XB.D, bytes);
    }
    q36_tensor *bufs[] = {out->t, XB.main.y, XB.cpu};
    return q36_chain_run("vkc_xb_mix", bufs, 3, &p, sizeof p, (XB.D + 255) / 256, 1, 1, 256, 1, 1);
}
double vkm_xb_retire(void) {
    XB.inflight = 0;
    XB.st.device_ms += XB.ms;
    return XB.ms;
}
int coli_vk_xb_busy_dev(int dev) { return dev == 0 && (XB.inflight || XB.half[0].busy || XB.half[1].busy); }
void coli_vk_xb_stats(ColiVkXbStats *st) {
    if (!st) return;
    *st = XB.st;
    st->timestamps = 1; st->queue_shared = 1; st->gemm_rows = xb_gemm_rows();
}

/* the grouped step: declined, vk_tier.c packs each sub-batch's rows */
float *coli_vk_xb_step_begin(int S, int K, const float *x) { (void)S; (void)K; (void)x; return NULL; }
const float *coli_vk_xb_step_sum(const float *w, const uint8_t *use, double *device_ms) {
    (void)w; (void)use; if (device_ms) *device_ms = 0; return NULL;
}
void coli_vk_xb_step_end(void) {}
int coli_vk_xb_sub_issue_step(int h, ColiVkExpert *const *ex, const int *rows, int count, const int *assign,
                              const float *wrows) {
    (void)h; (void)ex; (void)rows; (void)count; (void)assign; (void)wrows; return 0;
}

/* A prompt step's sub-batches (vk_tier.c's streaming): two halves of buffers, half h's batch committed with a mark
 * of its own, so the engine fills one half (and the streaming slots) while the GPU computes the other. One queue:
 * a half's batch runs after everything committed before it. */
int coli_vk_xb_sub_fit(int rows, int experts, size_t extra_budget) {
    (void)experts;
    if (!XB.on || rows < 1) return 0;
    size_t per = 2 * xb_row_bytes(), have = XB.half[0].b.cap < XB.half[1].b.cap ? XB.half[0].b.cap : XB.half[1].b.cap;
    if ((size_t)rows <= have) return rows;
    size_t fit = per ? extra_budget / per : 0;
    if (fit < have) fit = have;
    return (int)((size_t)rows < fit ? (size_t)rows : fit);
}
int coli_vk_xb_sub_reserve(int rows, int experts) {
    (void)experts;
    if (!XB.on || rows < 1 || XB.half[0].busy || XB.half[1].busy) return 0;
    return bufs_grow(&XB.half[0].b, (size_t)rows) && bufs_grow(&XB.half[1].b, (size_t)rows);
}
int coli_vk_xb_sub_issue(int h, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                         const float *wrows) {
    if (!XB.on || h < 0 || h > 1 || XB.half[h].busy) return 0;
    size_t total = 0;
    int ok = xb_encode(&XB.half[h].b, 0, ex, rows, count, xrows, wrows, &total), mark = q36_gpu_mark();
    if (!ok || !mark) { q36_gpu_sync(); return 0; }
    XB.half[h].busy = 1; XB.half[h].rows = (int)total; XB.half[h].mark = mark;
    XB.st.sub_batches++; XB.st.sub_experts += (unsigned long long)count; XB.st.sub_rows += total;
    return 1;
}
int coli_vk_xb_sub_join(int h, float *const *yout, double *device_ms) {
    if (device_ms) *device_ms = 0;
    if (h < 0 || h > 1 || !XB.half[h].busy) return 0;
    int ok = q36_gpu_wait_mark(XB.half[h].mark);
    XB.half[h].busy = 0;
    if (ok && yout) {
        const float *y = q36_tensor_data(XB.half[h].b.y);
        for (int j = 0; j < XB.half[h].rows; j++) memcpy(yout[j], y + (size_t)j * XB.D, (size_t)XB.D * 4);
    }
    return ok;
}
int coli_vk_xb_sub_busy(int h) { return h >= 0 && h < 2 && XB.half[h].busy; }
int coli_vk_xb_sub_copy(int h, ColiVkTensor *const *dst, ColiVkTensor *const *src, int n) {
    (void)h; return coli_vk_tensor_copy(dst, src, n);   /* shared memory: the CPU copies now */
}
void coli_vk_xb_sub_copy_drop(void) {}
