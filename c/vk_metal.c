/* vk_metal.c -- the Vulkan backend's chain API (vk_chain.h) and the parts of backend_vulkan.h the chain engines
 * call, on Metal, for macOS (METAL=1 builds the chain engines with it in place of backend_vulkan.c, vk_chain.c and
 * vk_tier.c). An engine's chain (qwen38_chain.h and the others) runs unchanged: its buffers are Metal buffers in
 * memory the CPU and the GPU share, its frames the Qwen3.6 graph's command batches (qwen36_metal.m: one serial
 * encoder a batch, so each op sees the ones recorded before it, the order vk_chain.h's barriers give), its ops
 * shaders/chain_*.comp in the Metal Shading Language (metal/chain.metal) and the Qwen3.6 graph's kernels for a
 * GGUF's blocks.
 *
 * The routed experts' tier is vk_tier.c itself, on the device side in vk_metal_tier.c. What is in neither answers
 * as a device that cannot (vk_metal_stubs.c, made by tools/vk_metal_stubs.py): the second device, the split KV
 * cache, grouped prompt MoE in the frame. An op the chain records and this file does not run returns 0, and the
 * engine's chain stops for the CPU, as on a device that lost a frame. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <sys/sysctl.h>
#include "backend_vulkan.h"
#include "vk_chain.h"
#include "qwen36_gpu.h"
#include "vk_metal_int.h"

/* ---- the device ---------------------------------------------------------------------------------------------- */

static int g_on, g_tried, g_lost;
static unsigned long long g_serial, g_matmuls;
static size_t g_tensor_bytes, g_tensor_count;
static int g_gemm_rows = -1;
static VkcStats g_st;

int vkm_open(void) {
    if (g_tried) return g_on;
    g_tried = 1;
    g_on = q36_gpu_init() && q36_chain_ready("vkc_ew");
    return g_on;
}

static uint64_t vkm_ram(void) {
    uint64_t ram = 0; size_t len = sizeof ram;
    if (sysctlbyname("hw.memsize", &ram, &len, NULL, 0) || !ram) ram = (uint64_t)8 << 30;
    return ram;
}

int coli_vk_init(const char *spv_path) { (void)spv_path; return vkm_open(); }
void coli_vk_shutdown(void) {}
const char *coli_vk_device_name(void) { return q36_gpu_device_name(); }
int coli_vk_device_shares_ram(void) { return 1; }    /* Apple silicon: the GPU's memory is the CPU's RAM */
int coli_vk_device_igpu_many_cu(void) { return 0; }
int coli_vk_device_integrated(void) { return 1; }
int coli_vk_device_metal(void) { return 1; }
static double vkm_now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
/* a frame of one small clear, submitted and waited for nine times (vkc_submit's spin first): the median */
double coli_vk_device_wait_us(void) {
    static double us = -1;
    if (us >= 0) return us;
    us = 0;
    VkcBuf *b = vkm_open() ? vkc_buf(256, VKC_DEV) : NULL;
    if (!b) return 0;
    double t[9];
    int n = 0;
    for (int i = 0; i < 9; i++) {
        const double t0 = vkm_now_us();
        if (!vkc_begin() || !vkc_zero(b, 0, 64) || !vkc_submit(1)) break;
        t[n++] = vkm_now_us() - t0;
    }
    vkc_free(b);
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && t[j - 1] > t[j]; j--) { double x = t[j]; t[j] = t[j - 1]; t[j - 1] = x; }
    us = n ? t[n / 2] : 0;
    return us;
}
size_t coli_vk_device_local_bytes(void) { return (size_t)(vkm_ram() / 4 * 3); }
size_t coli_vk_device_local_bytes_dev(int d) { return d ? 0 : coli_vk_device_local_bytes(); }
size_t coli_vk_import_alignment(void) { return 0; }
void coli_vk_mem_info(size_t *used_bytes, size_t *tensor_count) {
    if (used_bytes) *used_bytes = g_tensor_bytes;
    if (tensor_count) *tensor_count = g_tensor_count;
}
int coli_vk_mem_budget(double *used_gb, double *budget_gb) {
    if (used_gb) *used_gb = (double)g_tensor_bytes / 1e9;
    if (budget_gb) *budget_gb = (double)coli_vk_device_local_bytes() / 1e9;
    return 1;
}
int coli_vk_mem_budget_dev(int d, double *used_gb, double *budget_gb) { return d ? 0 : coli_vk_mem_budget(used_gb, budget_gb); }
const char *coli_vk_shader_path(char *buf, size_t n) { if (buf && n) buf[0] = '\0'; return "metal"; }
unsigned long long coli_vk_matmul_calls(void) { return g_matmuls; }

int coli_vk_init_env_tier(const char *engine, int tier_on) {
    const char *e = getenv("COLI_VULKAN");
    if (!(e && *e && strcmp(e, "0"))) return 0;
    if (!vkm_open()) {
        fprintf(stderr, "[VK] %s: no usable Metal device; the engine stays on the CPU\n", engine ? engine : "engine");
        return 0;
    }
    fprintf(stderr, "[VK] %s: the chain on Metal, %s (memory the CPU shares%s)\n", engine ? engine : "engine",
            q36_gpu_device_name(), tier_on ? "; the routed experts' tier on it" : "; the routed experts on the CPU");
    return 1;
}
int coli_vk_init_env(const char *engine) { return coli_vk_init_env_tier(engine, 0); }

static int env_int(const char *name, int def) {
    const char *e = getenv(name);
    return e && *e ? atoi(e) : def;
}
/* The dense matrices the CPU's own steps multiply (the per-matrix path, coli_vk_matmul): on Metal each is a batch the
 * CPU waits for (0.4 to 0.7 ms a round trip on the instabox VM), so only where the chain runs the decode and the CPU
 * has few such steps left (COLI_VK_CHAIN on, its default); with the chain for prompts only (COLI_VK_CHAIN=2) or off the
 * CPU multiplies its own copies. COLI_VK_DENSE decides when set. */
static int vkm_chain_env(void) { return env_int("COLI_VK_CHAIN", 1); }   /* 0 off, 2 prompts only, else on */
static int vkm_dense_default(void) {
    const char *e = getenv("COLI_VK_DENSE");
    if (e && *e) return atoi(e) != 0;
    int c = vkm_chain_env();
    return c != 0 && c != 2;
}
static int g_dense = -1;
int coli_vk_dense_decide(const char *engine, int tier_on, int def) {
    (void)engine; (void)tier_on; (void)def;
    g_dense = vkm_dense_default();
    return g_dense;
}
int coli_vk_dense(void) { if (g_dense < 0) g_dense = vkm_dense_default(); return g_dense; }
/* The dense weights the chain holds on Metal are in the same RAM as the host's copies of them: where the chain runs
 * the decode, as on an integrated GPU under Vulkan, the engine drops its copies (and reads one back from the disk if
 * the CPU ever needs it), which leaves that RAM to the routed experts' cache. With the chain for prompts only the CPU
 * runs the decode from them: they stay. COLI_VK_DENSE_HOST=1 keeps them, 0 drops them. */
static int g_dho;
static unsigned long long g_dho_drop_n, g_dho_drop_b, g_dho_load_n, g_dho_load_b;
int coli_vk_dense_host_decide(const char *engine, int dense_on_device, size_t dense_bytes) {
    (void)dense_bytes;
    const char *e = getenv("COLI_VK_DENSE_HOST");
    int c = vkm_chain_env();
    g_dho = dense_on_device && vkc_ready() && (e && *e ? atoi(e) == 0 : c != 0 && c != 2);
    if (engine) fprintf(stderr, "[VK] %s: dense weights %s\n", engine,
                        g_dho ? "on Metal only (the same RAM as the host's copies; COLI_VK_DENSE_HOST=1 keeps them)"
                              : "on Metal and in host RAM");
    return g_dho;
}
int coli_vk_dense_device_only(void) { return g_dho; }
void coli_vk_dense_host_dropped(size_t bytes) {
    __atomic_add_fetch(&g_dho_drop_n, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_dho_drop_b, (unsigned long long)bytes, __ATOMIC_RELAXED);
}
void coli_vk_dense_host_reloaded(size_t bytes) {
    __atomic_add_fetch(&g_dho_load_n, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_dho_load_b, (unsigned long long)bytes, __ATOMIC_RELAXED);
}
void coli_vk_dense_host_placed(const char *engine, const char *kept) {
    if (!g_dho) return;
    fprintf(stderr, "[VK] %s: %llu dense matrices on Metal only, %.1f MiB of host RAM given back%s%s\n",
            engine ? engine : "engine", __atomic_load_n(&g_dho_drop_n, __ATOMIC_RELAXED),
            (double)__atomic_load_n(&g_dho_drop_b, __ATOMIC_RELAXED) / 1048576.0,
            kept && *kept ? "; kept on the host: " : "", kept && *kept ? kept : "");
}
unsigned long long coli_vk_dense_host_dropped_bytes(void) { return __atomic_load_n(&g_dho_drop_b, __ATOMIC_RELAXED); }
void coli_vk_dense_host_layers(int on_device, int layers) { (void)on_device; (void)layers; }

int coli_vk_chain_decide(const char *engine, int tier_on, int igpu) {
    (void)tier_on; (void)igpu;
    int v = env_int("COLI_VK_CHAIN", COLI_VK_CHAIN_ON);
    int mode = v == 0 ? COLI_VK_CHAIN_OFF : v == 2 ? COLI_VK_CHAIN_PREFILL : COLI_VK_CHAIN_ON;
    if (engine) fprintf(stderr, "[VK] %s: dense chain %s on Metal\n", engine, mode == COLI_VK_CHAIN_OFF ? "off" : "on");
    return mode;
}

/* ---- resident tensors (coli_vk_tensor_ensure): the weights copied into a Metal buffer once ---------------------- */


int coli_vk_block_elems(int fmt) {
    if (fmt >= 100 && fmt < 200) {
        int t = fmt - 100;
        return t == 8 || t == 20 || t == 39 ? 32 : t == 40 ? 64 : (t >= 10 && t <= 14) || t == 23 ? 256 : 0;   /* Q8_0, IQ4_NL, MXFP4, NVFP4, K, IQ4_XS */
    }
    return 0;
}

size_t coli_vk_tensor_row_bytes(int fmt, int I) {
    switch (fmt) {
    case 10: return (size_t)I * 4;
    case 11: case 14: return (size_t)I * 2;
    case 1: case 12: case 13: return (size_t)I;
    case 2: case 4: case 7: return (size_t)(I + 1) / 2;
    default: return fmt >= 100 && fmt < 200 ? (size_t)q36_gq_row_bytes(fmt - 100, I) : 0;
    }
}
/* fmt 1 and 2 a scale a row (qmatmul.comp), 4, 7 (MXFP4, its scales expanded to f32), 12 (FP8 E4M3) and 13 one a
 * group of gs inputs, the float formats none */
static size_t vkm_scales(int fmt, int I, int O, int gs) {
    if (fmt == 1 || fmt == 2) return (size_t)O;
    if (fmt != 4 && fmt != 7 && fmt != 12 && fmt != 13) return 0;
    int g = gs > 0 ? gs : I;
    return (size_t)O * (size_t)((I + g - 1) / g);
}
size_t coli_vk_tensor_payload(int fmt, int I, int O, int gs) {
    return coli_vk_tensor_row_bytes(fmt, I) * (size_t)O + vkm_scales(fmt, I, O, gs) * 4;
}

int coli_vk_tensor_ensure(ColiVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O,
                          int grp) {
    if (!tensor || !weights || I < 1 || O < 1) return 0;
    if (*tensor) return (*tensor)->fmt == fmt && (*tensor)->I == I && (*tensor)->O == O;
    size_t rb = coli_vk_tensor_row_bytes(fmt, I), ns = vkm_scales(fmt, I, O, grp);
    if (!rb || (ns && !scales)) return 0;
    if (!vkm_open()) return 0;
    ColiVkTensor *t = calloc(1, sizeof *t);
    if (!t) return 0;
    t->fmt = fmt; t->I = I; t->O = O; t->gs = grp;
    t->w = q36_tensor_upload(weights, rb * (size_t)O);
    t->sc = ns ? q36_tensor_upload(scales, ns * 4) : NULL;
    if (!t->w || (ns && !t->sc)) { q36_tensor_free(t->w); q36_tensor_free(t->sc); free(t); return 0; }
    t->bytes = t->wcap = rb * (size_t)O; t->scap = ns * 4; t->bytes += t->scap;
    g_tensor_bytes += t->bytes; g_tensor_count++;
    *tensor = t;
    return 1;
}
int coli_vk_tensor_ensure2(ColiVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O,
                           int grp) {
    return coli_vk_tensor_ensure(tensor, weights, scales, fmt, I, O, grp);
}
int coli_vk_tensor_dev(const ColiVkTensor *t) { (void)t; return 0; }
/* an f32 matrix in 2 bytes a value when they hold it exactly: bf16 (fmt 11), f16 (14), else f32 (10) */
static int f32_is_f16(float f) {
    _Float16 h = (_Float16)f;
    float back = (float)h;
    return memcmp(&back, &f, 4) == 0;
}
int coli_vk_f32_fmt(const float *w, size_t n) {
    const uint32_t *u = (const uint32_t *)w;
    int bf16 = 1, f16 = 1;
    for (size_t i = 0; i < n && (bf16 || f16); i++) {
        if (u[i] & 0xffffu) bf16 = 0;
        if (f16 && !f32_is_f16(w[i])) f16 = 0;
    }
    return bf16 ? 11 : f16 ? 14 : 10;
}
int coli_vk_tensor_ensure_f32(ColiVkTensor **tensor, const float *w, int I, int O, int dev2) {
    if (*tensor) {
        const int f = (*tensor)->fmt;
        return (f == 10 || f == 11 || f == 14) && (*tensor)->I == I && (*tensor)->O == O;
    }
    if (!w || dev2) return 0;
    size_t n = (size_t)I * O;
    const int fmt = coli_vk_f32_fmt(w, n);
    if (fmt == 10) return coli_vk_tensor_ensure(tensor, w, NULL, 10, I, O, 0);
    uint16_t *h = malloc(n * sizeof *h);
    if (!h) return 0;
    const uint32_t *u = (const uint32_t *)w;
    if (fmt == 11) for (size_t i = 0; i < n; i++) h[i] = (uint16_t)(u[i] >> 16);
    else for (size_t i = 0; i < n; i++) { _Float16 v = (_Float16)w[i]; memcpy(&h[i], &v, 2); }
    int ok = coli_vk_tensor_ensure(tensor, h, NULL, fmt, I, O, 0);
    free(h);
    return ok;
}
void coli_vk_tensor_free(ColiVkTensor *t) {
    if (!t) return;
    if (t->pool) vkm_pool_release(t);
    else { g_tensor_bytes -= t->bytes; g_tensor_count--; }
    q36_tensor_free(t->w); q36_tensor_free(t->sc);
    free(t);
}

/* ---- the chain's buffers ------------------------------------------------------------------------------------- */


int vkc_init(void) { return vkm_open(); }
int vkc_ready(void) { return g_on && !g_lost; }
int vkc_lost(void) { return g_lost; }
int vkc_lost_any(void) { return g_lost; }
void vkc_shutdown(void) { if (g_on) q36_gpu_sync(); }
void vkc_shutdown_all(void) { vkc_shutdown(); }
int vkc_device(int d) { (void)d; return 0; }
int vkc_device_now(void) { return 0; }

VkcBuf *vkc_buf(size_t bytes, int kind) {
    if (!vkm_open()) return NULL;
    VkcBuf *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->t = q36_tensor_new(bytes ? (bytes + 15) / 16 * 16 : 16);
    if (!b->t) { free(b); return NULL; }
    b->bytes = bytes; b->kind = kind;
    return b;
}
void vkc_free(VkcBuf *b) {
    if (!b) return;
    q36_tensor_free(b->t);   /* a batch in flight keeps its own reference to the buffer */
    free(b);
}
int vkc_reserve(VkcBuf **b, size_t bytes, int kind) {
    if (*b && (*b)->bytes >= bytes && (*b)->kind == kind) return 1;
    size_t want = bytes;
    if (*b) { want = (*b)->bytes + (*b)->bytes / 2; if (want < bytes) want = bytes; vkc_free(*b); }
    *b = vkc_buf(want, kind);
    return *b != NULL;
}
void *vkc_ptr(const VkcBuf *b) { return b ? q36_tensor_data(b->t) : NULL; }
size_t vkc_bytes(const VkcBuf *b) { return b ? b->bytes : 0; }
VkcBuf *vkc_host(const void *ptr, size_t bytes, size_t *off) { (void)ptr; (void)bytes; (void)off; return NULL; }

/* ---- frames -------------------------------------------------------------------------------------------------- */

/* A frame's wait spins on its status for up to COLI_METAL_SPIN_MS (2; 0 sleeps at once), and every frame keeps the
 * GPU's clocks up for a quarter of a second (the Qwen3.6 graph's keep-alive, QWEN36_METAL_KEEPALIVE=0 off): between
 * two frames the CPU computes a layer's routed experts, and a batch after 2 ms of that took 0.72 ms against 0.42 back
 * to back on the instabox VM. */
static double vkm_spin_ms(void) {
    static double v = -1;
    if (v < 0) { const char *e = getenv("COLI_METAL_SPIN_MS"); v = e && *e ? atof(e) : 2.0; if (v < 0) v = 0; }
    return v;
}
int vkm_sync(void) {
    double start = vkm_now_us();
    int ok = q36_gpu_sync_spin(vkm_spin_ms());
    vkt_metal_drained();
    g_st.wait_ms += (vkm_now_us() - start) * 1e-3;
    g_st.waits++;
    return ok;
}
int vkc_begin(void) {
    if (!vkc_ready()) return 0;
    q36_gpu_keepalive(0.25);
    return 1;
}
int vkc_submit(int wait) {
    if (!vkc_ready()) return 0;
    int ok = q36_gpu_flush();
    if (ok && wait) ok = vkm_sync();
    if (!ok) g_lost = 1;
    g_serial++; g_st.frames++;
    return ok;
}
int vkc_finish(void) {
    if (!vkc_ready()) return 0;
    int ok = q36_gpu_flush() && vkm_sync();
    if (!ok) g_lost = 1;
    return ok;
}
void vkc_frame_failed(const char *engine, int pos, int rows) {
    /* An encoding failure may skip submit. Fence earlier expert reads and
     * release their leases before CPU fallback reuses the tier. */
    if (!vkm_sync()) g_lost = 1;
}
unsigned long long vkc_serial(void) { return g_serial; }
int vkc_wait_serial(unsigned long long serial) { (void)serial; return vkc_finish(); }
int vkc_barrier(void) { return vkc_ready(); }
int vkc_split_layers(void) { return env_int("COLI_VK_CHAIN_SPLIT", 4); }
int vkc_layer_recorded(int *layers) {
    int every = vkc_split_layers();
    if (every < 1 || ++*layers < every) return 1;
    *layers = 0;
    return vkc_submit(0) && vkc_begin();
}
void vkc_stats(VkcStats *st) { if (st) *st = g_st; }
void vkc_gemm_rows(int rows) { g_gemm_rows = rows; }
/* a GGUF's block formats take a prompt's rows: q36_dot_gq runs more than 8 rows on the matrix units (fast mode), and
 * its exact mode a thread an output with the CPU's sums, both a prompt chunk's whole rows */
int vkc_gemm_bd_ready(void) { return vkc_ready(); }

/* ---- transfers (offsets and counts in floats) ---------------------------------------------------------------- */

int vkc_copy(VkcBuf *dst, size_t doff, VkcBuf *src, size_t soff, size_t n) {
    if (!vkc_ready() || !dst || !src || (doff + n) * 4 > dst->bytes || (soff + n) * 4 > src->bytes) return 0;
    return q36_chain_copy(dst->t, doff * 4, src->t, soff * 4, n * 4);
}
int vkc_zero(VkcBuf *dst, size_t off, size_t n) {
    if (!vkc_ready() || !dst || (off + n) * 4 > dst->bytes) return 0;
    return q36_chain_fill(dst->t, off * 4, n * 4, 0);
}
int vkc_copy_regions(VkcBuf *dst, VkcBuf *src, const VkcRegion *r, int n) {
    for (int i = 0; i < n; i++) if (!vkc_copy(dst, r[i].dst, src, r[i].src, r[i].n)) return 0;
    return vkc_ready();
}
/* in the frame's order: the bytes go up in a buffer of their own and are copied there by the batch */
int vkc_write(VkcBuf *dst, size_t off, const void *src, size_t bytes) {
    if (!vkc_ready() || !dst || off * 4 + bytes > dst->bytes) return 0;
    if (!bytes) return 1;
    q36_tensor *up = q36_tensor_upload(src, bytes);
    if (!up) return 0;
    int ok = q36_chain_copy(dst->t, off * 4, up, 0, bytes);
    q36_tensor_free(up);
    g_st.bytes_up += bytes;
    return ok;
}
int vkc_read(VkcBuf *src, size_t off, void *dst, size_t bytes) {
    if (!vkc_ready() || !src || off * 4 + bytes > src->bytes) return 0;
    if (!bytes) return 1;
    if (!vkc_finish()) return 0;
    memcpy(dst, (const char *)q36_tensor_data(src->t) + off * 4, bytes);
    g_st.bytes_down += bytes;
    return 1;
}

/* ---- ops ----------------------------------------------------------------------------------------------------- */

static uint32_t groups(uint64_t n, uint32_t per) { return (uint32_t)((n + per - 1) / per); }

int vkc_ew(VkcBuf *y, VkcBuf *a, VkcBuf *b, VkcBuf *c, VkcBuf *e, const VkcEw *p) {
    if (!vkc_ready() || !y || p->n < 1) return p->n == 0 && vkc_ready();
    q36_tensor *bufs[5] = {y->t, a ? a->t : NULL, b ? b->t : NULL, c ? c->t : NULL, e ? e->t : NULL};
    g_st.ops++;
    return q36_chain_run("vkc_ew", bufs, 5, p, sizeof *p, groups((uint64_t)p->n, 256), 1, 1, 256, 1, 1);
}
int vkc_norm(VkcBuf *x, VkcBuf *w, VkcBuf *y, const VkcNorm *p) {
    if (!vkc_ready() || !x || !y || p->nseg < 1) return p->nseg == 0 && vkc_ready();
    q36_tensor *bufs[3] = {x->t, w ? w->t : NULL, y->t};
    g_st.ops++;
    return q36_chain_run("vkc_norm", bufs, 3, p, sizeof *p, (uint32_t)p->nseg, 1, 1, 256, 1, 1);
}
int vkc_rope(VkcBuf *x, VkcBuf *cs, const VkcRope *p) {
    if (!vkc_ready() || !x || !cs) return 0;
    uint64_t n = (uint64_t)p->nseg * (uint64_t)p->half_;
    if (!n) return 1;
    q36_tensor *bufs[2] = {x->t, cs->t};
    g_st.ops++;
    return q36_chain_run("vkc_rope", bufs, 2, p, sizeof *p, groups(n, 64), 1, 1, 64, 1, 1);
}

/* y[S][O] = x[S][I] W^T: a GGUF's blocks on the Qwen3.6 graph's kernels, float weights on its float kernel */
int vkm_fmt_ok(int fmt, int gs) {
    if (fmt == 1 || fmt == 2 || fmt == 10 || fmt == 11 || fmt == 14) return 1;
    if (fmt == 4 || fmt == 7 || fmt == 12 || fmt == 13) return gs > 0;
    return fmt >= 100 && fmt < 200 && q36_gq_row_bytes(fmt - 100, 256) > 0;   /* the block types q36_dot_gq takes */
}
int vkm_mm(const ColiVkTensor *t, q36_tensor *x, q36_tensor *y, int S) {
    if (!t || !x || !y || S < 1 || !vkm_fmt_ok(t->fmt, t->gs)) return 0;
    if (t->fmt >= 100) return q36_dot_gq(y, x, t->w, t->fmt - 100, 1.f, S, t->I, t->O);
    struct { int fmt, S, I, O, rb, gs, x_off, y_off; } a = {t->fmt, S, t->I, t->O,
        (int)coli_vk_tensor_row_bytes(t->fmt, t->I), t->gs, 0, 0};
    q36_tensor *bufs[4] = {x, t->w, t->sc, y};
    return q36_chain_run("vkc_qmv", bufs, 4, &a, sizeof a, groups((uint64_t)t->O, 8), (uint32_t)S, 1, 256, 1, 1);
}
int vkc_matmul(ColiVkTensor *t, VkcBuf *x, size_t xo, VkcBuf *y, size_t yo, int S);
int vkc_matmul_epi(ColiVkTensor *t, VkcBuf *x, size_t xo, VkcBuf *y, size_t yo, int S, int epi, float fc) {
    (void)epi; (void)fc;
    return vkc_matmul(t, x, xo, y, yo, S) ? -1 : 0;   /* the caller's element-wise step follows */
}
int vkc_matmul(ColiVkTensor *t, VkcBuf *x, size_t xo, VkcBuf *y, size_t yo, int S) {
    if (!vkc_ready() || !t || !x || !y || S < 1) return 0;
    size_t xb = (size_t)S * t->I * 4, yb = (size_t)S * t->O * 4;
    if (xo * 4 + xb > x->bytes || yo * 4 + yb > y->bytes) return 0;
    q36_tensor *xv = q36_tensor_view(x->t, xo * 4, xb), *yv = q36_tensor_view(y->t, yo * 4, yb);
    int ok = xv && yv && vkm_mm(t, xv, yv, S);
    q36_tensor_free(xv); q36_tensor_free(yv);
    if (ok) { g_st.ops++; g_st.matmuls++; g_matmuls++; }
    return ok;
}

/* The per-matrix path: one product, synchronous */
int coli_vk_matmul(ColiVkTensor **tensor, float *y, const float *x, const void *weights, const float *scales, int fmt,
                   int S, int I, int O, int gs) {
    if (!coli_vk_tensor_ensure(tensor, weights, scales, fmt, I, O, gs)) return 0;
    VkcBuf *xb = vkc_buf((size_t)S * I * 4, VKC_UP), *yb = vkc_buf((size_t)S * O * 4, VKC_DOWN);
    int ok = xb && yb;
    if (ok) {
        memcpy(vkc_ptr(xb), x, (size_t)S * I * 4);
        ok = vkc_matmul(*tensor, xb, 0, yb, 0, S) && vkc_finish();
        if (ok) memcpy(y, vkc_ptr(yb), (size_t)S * O * 4);
    }
    vkc_free(xb); vkc_free(yb);
    return ok;
}

/* ---- planning: memory the CPU shares, so the chain's whole -------------------------------------------------- */

int vkc_chunk_rows(const char *engine, size_t row_bytes) {
    (void)row_bytes;
    int v = env_int("COLI_VK_CHAIN_ROWS", 0);
    if (v > 0) return v > 65535 ? 65535 : v;
    static int said;
    int rows = env_int("COLI_VK_CHAIN_ROWS_MAX", 2048);
    if (rows < 1) rows = 1;
    if (!said++) fprintf(stderr, "[VK] %s chain: prompt chunks of up to %d rows on Metal\n", engine ? engine : "engine", rows);
    return rows;
}
size_t vkc_dev_avail(void) {
    size_t total = coli_vk_device_local_bytes();
    return total > g_tensor_bytes ? total - g_tensor_bytes : 0;
}
size_t vkc_fit_buf(size_t bytes) { return (bytes + 15) / 16 * 16; }
size_t vkc_fit_tensor(int fmt, int I, int O, int gs) { return coli_vk_tensor_payload(fmt, I, O, gs); }

/* vkc_fit: every layer and the tail on the device, whose memory is the RAM the CPU shares */
int vkc_fit(const char *engine, int L, const size_t *layer_bytes, const size_t *matrix_bytes, size_t fixed_bytes,
            size_t tail_bytes, VkcFit *fit) {
    memset(fit, 0, sizeof *fit);
    fit->L = L;
    int forced = env_int("COLI_VK_CHAIN_LAYERS", -1);
    fit->n = forced >= 0 ? (forced < L ? forced : L) : L;
    fit->forced = forced >= 0;
    fit->tail = fit->n == L;
    fit->fixed = fit->engine_fixed = fixed_bytes;
    fit->tail_b = tail_bytes;
    fit->per = calloc((size_t)(L > 0 ? L : 1), sizeof(size_t));
    fit->mat = calloc((size_t)(L > 0 ? L : 1), sizeof(size_t));
    for (int i = 0; i < L; i++) {
        if (fit->per && layer_bytes) fit->per[i] = layer_bytes[i];
        if (fit->mat && matrix_bytes) fit->mat[i] = matrix_bytes[i];
        if (i < fit->n && layer_bytes) fit->used_b += layer_bytes[i];
    }
    fit->free_b = vkc_dev_avail();
    fprintf(stderr, "[VK] %s chain: %d of %d layers on Metal (%.2f GiB of matrices and state)\n", engine ? engine : "engine",
            fit->n, L, (double)fit->used_b / 1073741824.0);
    return fit->n;
}
void vkc_fit_shrink(const char *engine, VkcFit *fit, int n, const char *why) {
    fprintf(stderr, "[VK] %s chain: %d of %d layers on Metal (layer %d did not reach it: %s)\n", engine ? engine : "engine",
            n, fit->L, n, why ? why : "?");
    fit->n = n; fit->tail = 0;
}
void vkc_fit_mark(VkcFit *fit, int layer) { (void)fit; (void)layer; }
void vkc_fit_placed(const char *engine, const VkcFit *fit) {
    fprintf(stderr, "[VK] %s chain: %d of %d layers placed, %.2f GiB of matrices on Metal\n", engine ? engine : "engine",
            fit->n, fit->L, (double)g_tensor_bytes / 1073741824.0);
}
int vkc_fit_partial(const VkcFit *fit) { return fit->n < fit->L || !fit->tail; }
int vkc_fit_rows(int def) { int v = env_int("COLI_VK_CHAIN_ROWS", 0); return v > 0 ? v : def; }

/* ---- attention, DeltaNet, QSA, PLE: shaders/chain_*.comp's arithmetic (metal/chain.metal) --------------------- */

static q36_tensor *T(VkcBuf *b) { return b ? b->t : NULL; }

static int attn_run(const char *k, VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *gate, VkcBuf *sel, VkcBuf *snk,
                    const VkcAttnW *pw) {
    VkcAttnW w = *pw;
    if (w.vd <= 0) w.vd = w.a.hd;
    if (!vkc_ready() || w.a.hd > 256 || w.vd > 256 || w.a.KVH < 1 || w.a.H % w.a.KVH || w.win < 0 || w.ring < 0 ||
        (w.sink && !snk) || !q || !kc || !vc || !o)
        return 0;
    if (w.a.S < 1 || w.a.H < 1) return 1;
    q36_tensor *bufs[7] = {T(q), T(kc), T(vc), T(o), T(gate), T(sel), T(snk)};
    g_st.ops++;
    return q36_chain_run(k, bufs, 7, &w, sizeof w, (uint32_t)w.a.H, (uint32_t)w.a.S, 1, 128, 1, 1);
}
int vkc_attn_w(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *gate, VkcBuf *sel, VkcBuf *snk, const VkcAttnW *p) {
    return attn_run("vkc_attn", q, kc, vc, o, gate, sel, snk, p);
}
int vkc_attn_wh(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *gate, VkcBuf *sel, VkcBuf *snk, const VkcAttnW *p) {
    return attn_run("vkc_attn_h", q, kc, vc, o, gate, sel, snk, p);
}
int vkc_attn(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *gate, VkcBuf *sel, const VkcAttn *p) {
    VkcAttnW w; memset(&w, 0, sizeof w); w.a = *p;
    return vkc_attn_w(q, kc, vc, o, gate, sel, NULL, &w);
}
int vkc_attn_h(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *gate, VkcBuf *sel, const VkcAttn *p) {
    VkcAttnW w; memset(&w, 0, sizeof w); w.a = *p;
    return vkc_attn_wh(q, kc, vc, o, gate, sel, NULL, &w);
}
int vkc_kvh_ready(void) { return vkc_ready() && q36_chain_ready("vkc_attn_h") && q36_chain_ready("vkc_copy_h"); }

/* float32 regions of src into a float16 cache (dst's offsets and lengths in halves) */
int vkc_copy_regions_h(VkcBuf *dst, VkcBuf *src, const VkcRegion *r, int n) {
    if (!vkc_ready() || !dst || !src || dst == src) return 0;
    if (n < 1) return 1;
    uint32_t *reg = malloc((size_t)n * 3 * sizeof *reg), most = 0;
    if (!reg) return 0;
    for (int i = 0; i < n; i++) {
        if ((r[i].dst + r[i].n) * 2 > dst->bytes || (r[i].src + r[i].n) * 4 > src->bytes || r[i].n > UINT32_MAX ||
            r[i].dst > UINT32_MAX || r[i].src > UINT32_MAX) { free(reg); return 0; }
        reg[3 * i] = (uint32_t)r[i].dst; reg[3 * i + 1] = (uint32_t)r[i].src; reg[3 * i + 2] = (uint32_t)r[i].n;
        if (r[i].n > most) most = (uint32_t)r[i].n;
    }
    q36_tensor *rt = q36_tensor_upload(reg, (size_t)n * 3 * sizeof *reg);
    free(reg);
    if (!rt) return 0;
    uint32_t nreg = (uint32_t)n;
    q36_tensor *bufs[3] = {dst->t, src->t, rt};
    int ok = !most || q36_chain_run("vkc_copy_h", bufs, 3, &nreg, sizeof nreg, groups(most, 64), (uint32_t)n, 1, 64, 1, 1);
    q36_tensor_free(rt);
    return ok;
}

int vkc_dnconv(VkcBuf *in, VkcBuf *w, VkcBuf *ring, VkcBuf *out, VkcBuf *snap, const VkcDnConv *p) {
    if (!vkc_ready() || p->CK < 1 || p->CK > 9 || !in || !w || !ring || !out) return 0;
    if (p->CD < 1 || p->S < 1) return 1;
    q36_tensor *bufs[5] = {in->t, w->t, ring->t, out->t, T(snap)};
    g_st.ops++;
    return q36_chain_run("vkc_dnconv", bufs, 5, p, sizeof *p, groups((uint64_t)p->CD, 64), 1, 1, 64, 1, 1);
}

int vkc_dnrec(int KD, VkcBuf *cv, VkcBuf *ab, VkcBuf *z, VkcBuf *st, VkcBuf *prm, VkcBuf *y, VkcBuf *snap,
              const VkcDnRec *p) {
    if (!vkc_ready() || p->VD > 128 || p->KH < 1 || p->VH % p->KH || !cv || !ab || !z || !st || !prm || !y) return 0;
    if (p->VH < 1 || p->S < 1) return 1;
    static const int nspl[4] = {8, 4, 2, 1};
    q36_tensor *bufs[7] = {cv->t, ab->t, z->t, st->t, prm->t, y->t, T(snap)};
    for (int i = 0; i < 4; i++) {   /* the most lanes a column the pipeline takes */
        char name[48];
        snprintf(name, sizeof name, "vkc_dnrec_%d_%d", KD, nspl[i]);
        if (KD < nspl[i] || !q36_chain_ready(name)) continue;
        if (q36_chain_run(name, bufs, 7, p, sizeof *p, (uint32_t)p->VH, 1, 1, (uint32_t)(128 * nspl[i]), 1, 1)) {
            g_st.ops++;
            return 1;
        }
    }
    return 0;
}

int vkc_qsa(VkcBuf *src, VkcBuf *w, VkcBuf *pk, VkcBuf *cs, VkcBuf *sc, VkcBuf *sel, const VkcQsa *p) {
    if (!vkc_ready() || p->ID > 256 || p->R < 1) return 0;
    q36_tensor *bufs[6] = {T(src), T(w), T(pk), T(cs), T(sc), T(sel)};
    g_st.ops++;
    if (p->mode == 0) return p->nb < 1 || q36_chain_run("vkc_qsa", bufs, 6, p, sizeof *p, (uint32_t)p->nb, 1, 1, 128, 1, 1);
    if (p->S < 1) return 1;
    int blocks = (p->pos_base + p->S) / p->R;
    VkcQsa pass = *p;
    pass.mode = 1;
    if (blocks > 0 && !q36_chain_run("vkc_qsa", bufs, 6, &pass, sizeof pass, (uint32_t)p->S, groups((uint64_t)blocks, 128),
                                     1, 128, 1, 1))
        return 0;
    pass.mode = 2;
    return q36_chain_run("vkc_qsa", bufs, 6, &pass, sizeof pass, (uint32_t)p->S, 1, 1, 128, 1, 1);
}

int vkc_ple(VkcBuf *keys, VkcBuf *hyp, VkcBuf *val, VkcBuf *prm, VkcBuf *gated, VkcBuf *normv, VkcBuf *conv,
            VkcBuf *ring, const VkcPle *p) {
    if (!vkc_ready() || !hyp || !gated || !normv) return 0;
    q36_tensor *bufs[8] = {T(keys), hyp->t, T(val), T(prm), gated->t, normv->t, T(conv), T(ring)};
    g_st.ops++;
    if (p->mode == 0) return p->S * p->C < 1 ||
        q36_chain_run("vkc_ple", bufs, 8, p, sizeof *p, (uint32_t)(p->S * p->C), 1, 1, 256, 1, 1);
    if ((p->CK - 1) * p->NG > 32) return 0;
    uint64_t W = (uint64_t)p->C * p->H;
    return !W || q36_chain_run("vkc_ple", bufs, 8, p, sizeof *p, groups(W, 256), 1, 1, 256, 1, 1);
}

/* ---- Inkling's ops: chain_sconv.comp, chain_relattn.comp, chain_relattn_tile.comp, chain_ink2.comp's arithmetic,
 * with vk_chain.c's choices (the tiles from COLI_VK_RELATTN_TILE rows, the split decode, its tiles with
 * COLI_VK_RELATTN_TILE_DEC=1). A long prompt chunk is one dispatch: Metal has no frame to cut. ----------------- */

int vkc_sconv_ready(void) { return vkc_ready() && q36_chain_ready("vkc_sconv"); }
int vkc_relattn_ready(void) { return vkc_ready() && q36_chain_ready("vkc_relattn"); }
int vkc_ink2_ready(void) { return vkc_ready() && q36_chain_ready("vkc_ink2"); }

int vkc_sconv(VkcBuf *x, VkcBuf *w, VkcBuf *ring, const VkcSconv *p) {
    if (!vkc_ready() || !x || (p->mode == 0 && (p->CK < 1 || p->CK > 9 || !w || !ring))) return 0;
    int n = p->mode == 0 ? p->C : p->n;
    if (n < 1) return 1;
    q36_tensor *bufs[3] = {x->t, p->mode == 0 ? w->t : NULL, p->mode == 0 ? ring->t : NULL};
    g_st.ops++;
    return q36_chain_run("vkc_sconv", bufs, 3, p, sizeof *p, groups((uint64_t)n, 64), 1, 1, 64, 1, 1);
}

int vkc_ink2_mix(VkcBuf *x, VkcBuf *blk, VkcBuf *prm, VkcBuf *y, const VkcInk2Mix *p) {
    if (!vkc_ready() || !x || !prm || !y || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 || (p->nb > 0 && !blk) ||
        y == x || y == blk)
        return 0;
    if (p->S == 0) return 1;
    int32_t pc[13] = {0, p->S, p->D, p->nb, p->x_off, p->x_row, p->b_off, p->b_row, p->w_off, p->y_off, p->y_row, 0, 0};
    memcpy(&pc[11], &p->eps, 4); memcpy(&pc[12], &p->scale, 4);
    q36_tensor *bufs[4] = {x->t, p->nb > 0 ? blk->t : NULL, prm->t, y->t};
    g_st.ops++;
    return q36_chain_run("vkc_ink2", bufs, 4, pc, sizeof pc, (uint32_t)p->S, 1, 1, 256, 1, 1);
}
int vkc_ink2_clip(VkcBuf *x, VkcBuf *prm, const VkcInk2Clip *p) {
    if (!vkc_ready() || !x || p->nseg < 0 || p->n < 1 || p->per_row < 1 || (p->has_w && !prm)) return 0;
    if (p->nseg == 0) return 1;
    int32_t pc[13] = {1, p->nseg, p->n, p->per_row, p->x_off, p->x_row, p->has_w, 0, p->w_off, 0, 0, 0, 0};
    memcpy(&pc[11], &p->thr, 4);
    q36_tensor *bufs[4] = {x->t, NULL, p->has_w ? prm->t : NULL, NULL};
    g_st.ops++;
    return q36_chain_run("vkc_ink2", bufs, 4, pc, sizeof pc, (uint32_t)p->nseg, 1, 1, 256, 1, 1);
}
int vkc_ink2_dconv(VkcBuf *x, VkcBuf *dyn, VkcBuf *prm, VkcBuf *ring, const VkcInk2Dconv *p) {
    if (!vkc_ready() || !x || !dyn || !prm || !ring || p->S < 0 || p->C < 1 || p->K < 1 || p->K > 9 || p->hd < 1 ||
        p->C % p->hd)
        return 0;
    if (p->S == 0) return 1;
    int32_t pc[13] = {2, p->S, p->C, p->K, p->x_off, p->x_row, p->d_off, p->d_row, p->st_off, p->ring_off, p->hd, 0,
                      p->snap};
    memcpy(&pc[11], &p->fc, 4);
    q36_tensor *bufs[4] = {x->t, dyn->t, prm->t, ring->t};
    g_st.ops++;
    return q36_chain_run("vkc_ink2", bufs, 4, pc, sizeof pc, groups((uint64_t)p->C, 256), 1, 1, 256, 1, 1);
}

static int g_relattn_kv16;   /* vkc_relattn_kv16: the rings' K and V float16 */
int vkc_relattn_kv16(int on) {
    int was = g_relattn_kv16;
    if (on >= 0) g_relattn_kv16 = on != 0;
    return was;
}
int vkc_relattn_kv16_ready(void) { return vkc_ready() && q36_chain_ready("vkc_relattn_h") && vkc_kvh_ready(); }
static VkcBuf *g_relattn_part;   /* the split decode's partials, the engine's buffer; NULL: no split */
void vkc_relattn_part(VkcBuf *part) { g_relattn_part = part; }
static int g_relattn_tile = -1, g_relattn_tile_dec = -1;
int vkc_relattn_tile_rows(int rows) {
    if (g_relattn_tile < 0) g_relattn_tile = env_int("COLI_VK_RELATTN_TILE", 9);
    int was = g_relattn_tile;
    if (rows >= 0) g_relattn_tile = rows;
    return was;
}
int vkc_relattn_tile_dec(int on) {
    if (g_relattn_tile_dec < 0) { const char *e = getenv("COLI_VK_RELATTN_TILE_DEC"); g_relattn_tile_dec = e && *e == '1'; }
    int was = g_relattn_tile_dec;
    if (on >= 0) g_relattn_tile_dec = on;
    return was;
}
static int relattn_split_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_RELATTN_SPLIT"); on = !(e && *e == '0'); }
    return on;
}
/* chain_relattn_tile.comp's kernel for (G, ND, SPLIT) and the rings' form, NULL when it is not there */
static const char *rtile_kernel(int G, int nd, int split) {
    static char names[4][2][2][2][32];
    if (G < 1 || G > 4 || nd < 1 || nd > 2 || split < 0 || split > 1) return NULL;
    char *k = names[G - 1][nd - 1][split][g_relattn_kv16];
    snprintf(k, 32, "vkc_rtile_%d_%d_%d_%d", G, nd, split, g_relattn_kv16);
    return q36_chain_ready(k) ? k : NULL;
}
/* rb and jc for the tiles: rb rows a block (24 / G at most), jc V rows a pass, (jc + rb - 1) * hd within 4096 floats */
static void kt_block(int G, int hd, int *rb, int *jc) {
    int b = 24 / G;
    while (b > 1 && 4096 / hd - b + 1 < 4) b--;
    int j = 4096 / hd - b + 1;
    *rb = b; *jc = j > 32 ? 32 : j;
}
int vkc_relattn(VkcBuf *q, VkcBuf *kc, VkcBuf *vc, VkcBuf *o, VkcBuf *kvs, VkcBuf *r, VkcBuf *relp, VkcBuf *tau,
                const VkcRelAttn *p) {
    const char *k0 = g_relattn_kv16 ? "vkc_relattn_h" : "vkc_relattn";
    if (!vkc_ready() || !q36_chain_ready(k0) || p->hd > 256 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 ||
        p->H % p->KVH || p->cap < 1 || !q || !kc || !vc || !o || !kvs || !tau)
        return 0;
    if (p->S < 1 || p->H < 1) return 1;
    const int G = p->H / p->KVH, nd = p->hd > 128 ? 2 : 1;
    g_st.ops++;
    /* a decode step over many positions: its positions over threadgroups, then their join */
    int nmax = p->pos_base + p->S;
    if (p->window > 0 && nmax > p->window) nmax = p->window;
    const int nc = (nmax + 127) / 128;
    const size_t need = (size_t)p->S * p->H * nc * (p->hd + 2) * sizeof(float);
    if (p->S <= 8 && nc >= 2 && g_relattn_part && need <= g_relattn_part->bytes && relattn_split_wanted()) {
        struct { VkcRelAttn a; int s0, mode, nc; } x = {*p, 0, 1, nc};
        q36_tensor *b1[8] = {q->t, kc->t, vc->t, g_relattn_part->t, kvs->t, T(r), T(relp), tau->t};
        q36_tensor *b2[8] = {q->t, kc->t, vc->t, o->t, g_relattn_part->t, T(r), T(relp), tau->t};
        const char *sp = G <= 4 && vkc_relattn_tile_dec(-1) ? rtile_kernel(G, nd, 1) : NULL;
        if (sp) {
            int rb, jc;
            kt_block(G, p->hd, &rb, &jc);
            struct { VkcRelAttn a; int s0, rb, jc, nc; } xs = {*p, 0, rb, jc, nc};
            if (!q36_chain_run(sp, b1, 8, &xs, sizeof xs, (uint32_t)p->KVH, (uint32_t)((p->S + rb - 1) / rb),
                               (uint32_t)nc, 256, 1, 1))
                return 0;
            g_st.relattn_tile++;
        } else if (!q36_chain_run(k0, b1, 8, &x, sizeof x, (uint32_t)p->H, (uint32_t)p->S, (uint32_t)nc, 128, 1, 1))
            return 0;
        x.mode = 2;
        return q36_chain_run(k0, b2, 8, &x, sizeof x, (uint32_t)p->H, (uint32_t)p->S, 1, 128, 1, 1);
    }
    q36_tensor *bd[8] = {q->t, kc->t, vc->t, o->t, kvs->t, T(r), T(relp), tau->t};
    /* a prompt chunk's rows: the tiles, rb rows of a KV head's G heads a threadgroup */
    const int tile_rows = vkc_relattn_tile_rows(-1);
    const char *tk = tile_rows > 0 && p->S >= tile_rows && G <= 4 ? rtile_kernel(G, nd, 0) : NULL;
    if (tk) {
        int rb, jc;
        kt_block(G, p->hd, &rb, &jc);
        struct { VkcRelAttn a; int s0, rb, jc, nc; } x = {*p, 0, rb, jc, 0};
        if (!q36_chain_run(tk, bd, 8, &x, sizeof x, (uint32_t)p->KVH, (uint32_t)((p->S + rb - 1) / rb), 1, 256, 1, 1))
            return 0;
        g_st.relattn_tile++;
        return 1;
    }
    struct { VkcRelAttn a; int s0, mode, nc; } x = {*p, 0, 0, 0};
    return q36_chain_run(k0, bd, 8, &x, sizeof x, (uint32_t)p->H, (uint32_t)p->S, 1, 128, 1, 1);
}

/* ---- multi-head latent attention (chain_mla.comp, chain_hgemv.comp): the core over the latent and rope caches, RoPE
 * and LayerNorm over segments, the per-head block matmuls; the layer ops on them are vk_mla_layer.h's, as Vulkan's.
 * A long prompt chunk is one dispatch (no frame to cut); a decode's rows take the core too (no blocks of positions). */
int vkc_mla_ready(void) { return vkc_ready() && q36_chain_ready("vkc_mla") && q36_chain_ready("vkc_hgemv"); }
int vkc_mla_lat16_ready(void) { return vkc_mla_ready() && q36_chain_ready("vkc_mla_h") && vkc_kvh_ready(); }
int vkc_mla_core_h(VkcBuf *qabs, VkcBuf *qr, VkcBuf *lat, VkcBuf *rope, VkcBuf *sel, VkcBuf *clat, const VkcMlaCore *p, int h) {
    if (!vkc_mla_ready() || !qabs || !lat || !clat || p->S < 1 || p->H < 1 || p->K < 1 || p->K > 1024 || p->R < 0 ||
        p->R > 128 || (p->R > 0 && (!rope || !qr)) || p->pos_base < 0 || p->kv_start < 0 || p->kv_start > p->pos_base)
        return 0;
    if (h && !vkc_mla_lat16_ready()) return 0;
    int32_t pc[32] = {0};
    memcpy(&pc[1], p, sizeof *p);   /* VkcMlaCore: 21 ints and the scale, words 1-22 */
    if (!sel) pc[18] = 0;           /* sel_row */
    q36_tensor *bufs[6] = {qabs->t, p->R > 0 ? qr->t : NULL, lat->t, p->R > 0 ? rope->t : NULL, pc[18] > 0 ? sel->t : NULL,
                           clat->t};
    g_st.ops++;
    return q36_chain_run(h ? "vkc_mla_h" : "vkc_mla", bufs, 6, pc, sizeof pc, (uint32_t)p->H, (uint32_t)p->S, 1, 256, 1, 1);
}
int vkc_mla_core(VkcBuf *qabs, VkcBuf *qr, VkcBuf *lat, VkcBuf *rope, VkcBuf *sel, VkcBuf *clat, const VkcMlaCore *p) {
    return vkc_mla_core_h(qabs, qr, lat, rope, sel, clat, p, 0);
}
static int vkm_mla_rowop(int mode, VkcBuf *x, VkcBuf *aux, VkcBuf *y, const VkcMlaRow *p) {
    if (!vkc_mla_ready() || !x || !aux || !y || p->nseg < 0) return 0;
    if (p->nseg == 0) return 1;
    if (mode == 1 && (p->rd < 2 || p->rd > 256 || (p->rd & 1) || p->rd > p->seg_len)) return 0;
    if (mode == 2 && p->seg_len < 1) return 0;
    int32_t pc[32] = {0};
    pc[0] = mode;
    memcpy(&pc[1], p, sizeof *p);   /* VkcMlaRow: 16 ints and eps, words 1-17 */
    pc[18] = x != y;                /* copy_rest */
    q36_tensor *bufs[6] = {x->t, aux->t, NULL, NULL, NULL, y->t};
    g_st.ops++;
    return q36_chain_run("vkc_mla", bufs, 6, pc, sizeof pc, (uint32_t)p->nseg, 1, 1, 256, 1, 1);
}
int vkc_mla_rope(VkcBuf *x, VkcBuf *cs, VkcBuf *y, const VkcMlaRow *p) { return vkm_mla_rowop(1, x, cs, y, p); }
int vkc_mla_lnorm(VkcBuf *x, VkcBuf *prm, VkcBuf *y, const VkcMlaRow *p) { return vkm_mla_rowop(2, x, prm, y, p); }
int vkc_mla_hgemv(ColiVkTensor *t, VkcBuf *x, VkcBuf *y, VkcBuf *gate, const VkcHgemv *p) {
    if (!vkc_mla_ready() || !t || !x || !y || p->S < 1 || p->S > 65535 || p->H < 1 || p->H > 65535 || p->n < 1 ||
        (p->trans && p->n > 1024)) return 0;
    const int f = t->fmt;
    if (!(f == 1 || f == 2 || f == 4 || f == 10 || f == 11 || f == 12 || f == 13 || f == 14)) return 0;
    if ((f == 4 || f == 12 || f == 13) && t->gs < 1) return 0;
    if ((int64_t)(p->H - 1) * p->hstride + p->hoff + p->n > (int64_t)t->O) return 0;   /* the rows exist */
    struct { int mode, fmt, I, rb, gs, S, H, n, hstride, hoff, x_off, x_row, x_seg, y_off, y_row, y_seg, g_off, g_row, has_gate; } a =
        {p->trans, f, t->I, (int)coli_vk_tensor_row_bytes(f, t->I), t->gs, p->S, p->H, p->n, p->hstride, p->hoff,
         p->x_off, p->x_row, p->x_seg, p->y_off, p->y_row, p->y_seg, p->g_off, p->g_row, gate && p->has_gate};
    q36_tensor *bufs[5] = {x->t, t->w, t->sc, y->t, a.has_gate ? gate->t : NULL};
    g_st.ops++;
    if (p->trans) return q36_chain_run("vkc_hgemv", bufs, 5, &a, sizeof a, (uint32_t)p->H, (uint32_t)p->S, 1, 256, 1, 1);
    int64_t rows = (int64_t)p->H * p->n, wg = (rows + 7) / 8;
    if (wg > 4096) wg = 4096;
    return q36_chain_run("vkc_hgemv", bufs, 5, &a, sizeof a, (uint32_t)wg, (uint32_t)p->S, 1, 256, 1, 1);
}
#define VKC_MLA_OK() vkc_mla_ready()
#define VKC_MLA_TENSOR_INFO(t, ti) coli_vk_tensor_info((t), (ti))   /* one device on Metal */
#include "vk_mla_layer.h"

/* ---- a DSA lightning indexer's selection (chain_dsa.comp): past 32 positions (pools) the scores on a grid first, as
 * Vulkan's (the same bits) ----------------------------------------------------------------------------------- */
int vkc_dsa_select(VkcBuf *iq, VkcBuf *hw, VkcBuf *keys, VkcBuf *sc, VkcBuf *sel, const VkcDsa *p) {
    if (!vkc_mla_ready() || !q36_chain_ready("vkc_dsa") || !iq || !hw || !keys || !sc || !sel || p->S < 1 || p->S > 65535 ||
        p->IH < 1 || p->IH > 64 || p->ID < 1 || p->IH * p->ID > 4096 || p->topk < 1 || p->pos_base < 0 ||
        p->sc_row < p->pos_base + p->S || p->sel_row < 1 + (p->topk < p->pos_base + p->S ? p->topk : p->pos_base + p->S))
        return 0;
    int32_t pc[32] = {0};
    memcpy(&pc[1], p, sizeof *p);   /* VkcDsa: words 1-16, scored at 17 */
    q36_tensor *bufs[5] = {iq->t, hw->t, keys->t, sc->t, sel->t};
    int nk = p->pos_base + p->S;
    g_st.ops++;
    if (nk > p->topk && nk >= 32) {
        pc[0] = 3;
        int P = 256 / p->IH > 0 ? 256 / p->IH : 1;
        if (!q36_chain_run("vkc_dsa", bufs, 5, pc, sizeof pc, (uint32_t)((nk + P - 1) / P), (uint32_t)p->S, 1, 256, 1, 1)) return 0;
        pc[0] = 0; pc[17] = 1;
    }
    return q36_chain_run("vkc_dsa", bufs, 5, pc, sizeof pc, (uint32_t)p->S, 1, 1, 256, 1, 1);
}
int vkc_dsa_pool_keys(VkcBuf *keys, VkcBuf *gates, VkcBuf *prm, VkcBuf *pk, const VkcDsaPool *p) {
    if (!vkc_mla_ready() || !q36_chain_ready("vkc_dsa") || p->np < 0 || p->pool < 1 || p->p0 < 0 || p->ID < 1) return 0;
    if (p->np == 0) return 1;
    if (!keys || !gates || !prm || !pk) return 0;
    int32_t pc[32] = {1};
    memcpy(&pc[1], p, sizeof *p);
    q36_tensor *bufs[8] = {NULL, NULL, keys->t, NULL, NULL, pk->t, gates->t, prm->t};
    g_st.ops++;
    return q36_chain_run("vkc_dsa", bufs, 8, pc, sizeof pc, (uint32_t)p->np, 1, 1, 256, 1, 1);
}
int vkc_dsa_pool_select(VkcBuf *iq, VkcBuf *hw, VkcBuf *pk, VkcBuf *sc, VkcBuf *sel, const VkcDsaPick *p) {
    if (!vkc_mla_ready() || !q36_chain_ready("vkc_dsa") || !iq || !hw || !pk || !sc || !sel || p->S < 1 || p->S > 65535 ||
        p->IH < 1 || p->IH > 64 || p->ID < 1 || p->IH * p->ID > 4096 || p->pool < 1 || p->topk < p->pool ||
        p->topk % p->pool || p->topk / p->pool > 1024 || p->pos_base < 0 || p->sc_row < (p->pos_base + p->S) / p->pool ||
        p->sel_row < 1 + p->topk + (p->tail ? p->pool - 1 : 0))
        return 0;
    int32_t pc[32] = {2};
    memcpy(&pc[1], p, sizeof *p);   /* VkcDsaPick: words 1-16, scored at 17 */
    q36_tensor *bufs[6] = {iq->t, hw->t, NULL, sc->t, sel->t, pk->t};
    int np = (p->pos_base + p->S) / p->pool;
    g_st.ops++;
    if (np >= 32) {
        pc[0] = 4;
        int P = 256 / p->IH > 0 ? 256 / p->IH : 1;
        if (!q36_chain_run("vkc_dsa", bufs, 6, pc, sizeof pc, (uint32_t)((np + P - 1) / P), (uint32_t)p->S, 1, 256, 1, 1)) return 0;
        pc[0] = 2; pc[17] = 1;
    }
    return q36_chain_run("vkc_dsa", bufs, 6, pc, sizeof pc, (uint32_t)p->S, 1, 1, 256, 1, 1);
}

/* ---- Kimi Delta Attention (chain_kda.comp) and the manifold-constrained hyper-connections (chain_mhc.comp) ----- */
int vkc_kda_ready(void) { return vkc_ready() && q36_chain_ready("vkc_kda_128"); }
int vkc_kda_conv(VkcBuf *in, VkcBuf *w, VkcBuf *win, VkcBuf *out, const VkcKdaConv *p) {
    if (!vkc_kda_ready() || !in || !w || !win || !out || p->K < 1 || p->K > 8 || p->P < 1 || p->C < 1 || p->S < 1) return 0;
    int32_t pc[32] = {0};
    memcpy(&pc[1], p, sizeof *p);
    q36_tensor *bufs[4] = {in->t, w->t, win->t, out->t};
    g_st.ops++;
    return q36_chain_run("vkc_kda_128", bufs, 4, pc, sizeof pc, groups((uint64_t)p->C, 128), 1, 1, 128, 1, 1);
}
int vkc_kda_rec_flags(int KD, VkcBuf *m, VkcBuf *f, VkcBuf *b, VkcBuf *g, VkcBuf *prm, VkcBuf *st, VkcBuf *y,
                      const VkcKdaRec *p, int flags) {
    if (!vkc_kda_ready() || !m || !f || !b || !g || !prm || !st || !y || p->VD < 1 || p->VD > 128 || p->H < 1 || p->S < 1 ||
        (flags & ~(VKC_KDA_EXP_A | VKC_KDA_K3))) return 0;
    if (KD != 16 && KD != 32 && KD != 64 && KD != 128 && KD != 256) return 0;
    char name[24];
    snprintf(name, sizeof name, "vkc_kda_%d", KD);
    int32_t pc[32] = {1};
    memcpy(&pc[1], p, sizeof *p);   /* VkcKdaRec: words 1-19, flags at 20 */
    pc[20] = flags;
    q36_tensor *bufs[7] = {m->t, prm->t, st->t, y->t, f->t, b->t, g->t};
    g_st.ops++;
    return q36_chain_run(name, bufs, 7, pc, sizeof pc, (uint32_t)p->H, 1, 1, 128, 1, 1);
}
int vkc_kda_rec(int KD, VkcBuf *m, VkcBuf *f, VkcBuf *b, VkcBuf *g, VkcBuf *prm, VkcBuf *st, VkcBuf *y, const VkcKdaRec *p) {
    return vkc_kda_rec_flags(KD, m, f, b, g, prm, st, y, p, 0);
}
int vkc_mhc_ready(void) { return vkc_ready() && q36_chain_ready("vkc_mhc"); }
int vkc_mhc(int mode, VkcBuf *x, VkcBuf *m, VkcBuf *hp, VkcBuf *prm, VkcBuf *y, const VkcMhc *p) {
    if (!vkc_mhc_ready() || mode < 0 || mode > 4 || p->S < 0 || (mode != 4 && (p->H < 1 || p->H > 8 || p->D < 1))) return 0;
    if (mode == 0 && p->iters < 1) return 0;
    struct { int mode; VkcMhc b; } pc = {mode, *p};
    q36_tensor *bufs[5] = {x ? x->t : NULL, m ? m->t : NULL, hp ? hp->t : NULL, prm ? prm->t : NULL, y ? y->t : NULL};
    uint64_t n = mode == 4 ? (uint64_t)p->n : mode == 2 ? (uint64_t)p->S * p->H * p->D : (uint64_t)p->S * p->D;
    g_st.ops++;
    if (mode == 0) return p->S == 0 || q36_chain_run("vkc_mhc", bufs, 5, &pc, sizeof pc, (uint32_t)p->S, 1, 1, 256, 1, 1);
    return n == 0 || q36_chain_run("vkc_mhc", bufs, 5, &pc, sizeof pc, groups(n, 256), 1, 1, 256, 1, 1);
}

/* ---- Kimi K3's AttnRes mix and SiTU (chain_ares.comp) ------------------------------------------------------------ */
int vkc_ares_ready(void) { return vkc_ready() && q36_chain_ready("vkc_ares"); }
int vkc_ares_mix(VkcBuf *x, VkcBuf *blk, VkcBuf *prm, VkcBuf *y, const VkcAres *p) {
    if (!vkc_ares_ready() || !x || !prm || !y || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 || (p->nb > 0 && !blk) ||
        y == x || y == blk) return 0;
    if (p->S == 0) return 1;
    int32_t pc[32] = {0};
    memcpy(&pc[1], p, sizeof *p);
    q36_tensor *bufs[4] = {x->t, p->nb > 0 ? blk->t : NULL, prm->t, y->t};
    g_st.ops++;
    return q36_chain_run("vkc_ares", bufs, 4, pc, sizeof pc, (uint32_t)p->S, 1, 1, 256, 1, 1);
}
int vkc_situ(VkcBuf *g, VkcBuf *u, VkcBuf *y, const VkcSitu *p) {
    if (!vkc_ares_ready() || !g || !u || !y || p->n < 0) return 0;
    if (p->n == 0) return 1;
    int32_t pc[32] = {1, p->n, 0, 0, p->g_off, 0, p->u_off, 0, 0, p->y_off, 0, 0, 0};
    memcpy(&pc[11], &p->b1, 4); memcpy(&pc[12], &p->b2, 4);
    q36_tensor *bufs[4] = {g->t, u->t, NULL, y->t};
    g_st.ops++;
    return q36_chain_run("vkc_ares", bufs, 4, pc, sizeof pc, groups((uint64_t)p->n, 256), 1, 1, 256, 1, 1);
}

/* ---- DeepSeek V4.1 Flash's and V4's attention ops (chain_dsv4.comp's modes 0-10; Vulkan's split attention and its
 * tiled indexer, chain_dsv4_pa and chain_dsv4_idx, are not on Metal: their arithmetic is modes 0 and 10's) -------- */
int vkc_dsv4_ready(void) { return vkc_ready() && q36_chain_ready("vkc_dsv4"); }
static int vkm_dsv4(int mode, const void *b, size_t bytes, q36_tensor *const *bufs, uint32_t gx, uint32_t gy) {
    if (!vkc_dsv4_ready() || bytes > sizeof(int32_t) * 31) return 0;
    int32_t pc[32] = {0};
    pc[0] = mode;
    memcpy(&pc[1], b, bytes);
    g_st.ops++;
    return q36_chain_run("vkc_dsv4", bufs, 8, pc, sizeof pc, gx, gy, 1, 256, 1, 1);
}
#define VKM_T(b) ((b) ? (b)->t : NULL)
int vkc_dsv4_attn(VkcBuf *q, VkcBuf *win, VkcBuf *cmp, VkcBuf *list, VkcBuf *prm, VkcBuf *out, const VkcDsAttn *p) {
    if (p->S < 1 || p->S > 65535 || p->H < 1 || p->H > 65535 || p->hd < 1 || p->hd > 1024 || p->cnt < 1 || p->cnt > 3072)
        return 0;
    q36_tensor *bufs[8] = {VKM_T(q), VKM_T(win), VKM_T(cmp ? cmp : win), VKM_T(list), VKM_T(prm), VKM_T(out), NULL, NULL};
    return vkm_dsv4(0, p, sizeof *p, bufs, (uint32_t)p->H, (uint32_t)p->S);
}
int vkc_dsv4_rope(VkcBuf *x, VkcBuf *cs, const VkcDsRope *p) {
    if (p->nseg < 0 || p->per_row < 1 || p->rd < 2 || (p->rd & 1)) return 0;
    if (p->nseg == 0) return vkc_dsv4_ready();
    q36_tensor *bufs[8] = {NULL, NULL, NULL, NULL, VKM_T(cs), VKM_T(x), NULL, NULL};
    return vkm_dsv4(1, p, sizeof *p, bufs, groups((uint64_t)p->nseg * (p->rd / 2), 256), 1);
}
int vkc_dsv4_compress(VkcBuf *kv, VkcBuf *sc, VkcBuf *ring, VkcBuf *prm, VkcBuf *out, const VkcDsComp *p) {
    if (p->S < 0 || p->ratio < 1 || p->P < 1 || p->D < 1 || p->D > p->P || (p->overlap && p->P < 2 * p->D)) return 0;
    if (p->S == 0) return vkc_dsv4_ready();
    q36_tensor *bufs[8] = {VKM_T(kv), VKM_T(sc), NULL, NULL, p->ape_off >= 0 ? VKM_T(prm) : NULL, VKM_T(out), NULL, VKM_T(ring)};
    return vkm_dsv4(2, p, sizeof *p, bufs, 1, 1);
}
int vkc_dsv4_score(VkcBuf *iq, VkcBuf *hw, VkcBuf *keys, VkcBuf *mask, VkcBuf *sc, const VkcDsScore *p) {
    int wide = p->IH > 64 || p->IH * p->ID > 4096;
    if (p->S < 1 || p->S > 65535 || p->IH < 1 || p->IH > 4096 || p->ID < 1 || p->ratio < 1 || p->width < 0 ||
        p->sc_row < p->width || (p->mask_row > 0 && !mask)) return 0;
    if (p->width == 0) return vkc_dsv4_ready();
    q36_tensor *bufs[8] = {VKM_T(iq), VKM_T(hw), VKM_T(keys), p->mask_row > 0 ? VKM_T(mask) : NULL, NULL, VKM_T(sc), NULL, NULL};
    if (p->IH <= 256 && p->width >= 32) {   /* on a grid (mode 10, modes 3's and 9's bits) */
        int P = 256 / p->IH;
        return vkm_dsv4(10, p, sizeof *p, bufs, (uint32_t)((p->width + P - 1) / P), (uint32_t)p->S);
    }
    return vkm_dsv4(wide ? 9 : 3, p, sizeof *p, bufs, (uint32_t)p->S, 1);
}
int vkc_dsv4_cand(VkcBuf *sc, VkcBuf *mask, const VkcDsCand *p) {
    if (p->S < 1 || p->S > 65535 || p->block < 1 || p->ratio < 1 || p->width < 0 ||
        (p->width + p->block - 1) / p->block > 4096 || p->mask_row < p->width) return 0;
    q36_tensor *bufs[8] = {VKM_T(sc), NULL, NULL, NULL, NULL, NULL, VKM_T(mask), NULL};
    return vkm_dsv4(4, p, sizeof *p, bufs, (uint32_t)p->S, 1);
}
int vkc_dsv4_topk(VkcBuf *sc, VkcBuf *list, const VkcDsTopk *p) {
    if (p->S < 1 || p->S > 65535 || p->topk < 0 || p->width < 0 || (p->order && p->topk > 4096)) return 0;
    if (p->topk == 0) return vkc_dsv4_ready();
    q36_tensor *bufs[8] = {VKM_T(sc), NULL, NULL, NULL, NULL, NULL, VKM_T(list), NULL};
    return vkm_dsv4(5, p, sizeof *p, bufs, (uint32_t)p->S, 1);
}
int vkc_dsv4_engram(VkcBuf *kv, VkcBuf *prm, VkcBuf *x, const VkcDsEngram *p) {
    if (p->S < 1 || p->S > 65535 || p->H < 1 || p->D < 1) return 0;
    q36_tensor *bufs[8] = {VKM_T(kv), VKM_T(prm), NULL, NULL, NULL, VKM_T(x), NULL, NULL};
    return vkm_dsv4(6, p, sizeof *p, bufs, (uint32_t)p->H, (uint32_t)p->S);
}
int vkc_dsv4_round(VkcBuf *x, VkcBuf *y, const VkcDsRound *p) {
    if (!x || !y || p->kind < VKC_DS_BF16 || p->kind > VKC_DS_HADAMARD || p->nseg < 0 || p->per_row < 1 || p->len < 1)
        return 0;
    if ((p->kind == VKC_DS_E4M3 || p->kind == VKC_DS_E2M1) && (p->block < 1 || p->block > 256)) return 0;
    if (p->kind == VKC_DS_HADAMARD && (p->len > 4096 || (p->len & (p->len - 1)))) return 0;
    if (p->nseg == 0) return vkc_dsv4_ready();
    int w[14];
    memcpy(w, p, 12 * sizeof(int));
    w[12] = x == y;
    memcpy(&w[13], &p->hscale, sizeof(float));
    uint64_t ng = p->kind == VKC_DS_BF16 ? ((uint64_t)p->nseg * p->len + 255) / 256
                : p->kind == VKC_DS_HADAMARD ? (uint64_t)p->nseg
                : (uint64_t)p->nseg * ((p->len + p->block - 1) / p->block);
    q36_tensor *bufs[8] = {x == y ? NULL : x->t, NULL, NULL, NULL, NULL, y->t, NULL, NULL};
    return vkm_dsv4(7, w, sizeof w, bufs, (uint32_t)ng, 1);
}
int vkc_dsv4_swiglu(VkcBuf *a, VkcBuf *b, VkcBuf *y, const VkcDsSwiglu *p) {
    if (!a || !b || !y || p->n < 0) return 0;
    if (p->n == 0) return vkc_dsv4_ready();
    q36_tensor *bufs[8] = {a->t, b->t, NULL, NULL, NULL, y->t, NULL, NULL};
    return vkm_dsv4(8, p, sizeof *p, bufs, groups((uint64_t)p->n, 256), 1);
}
#undef VKM_T

/* ---- full attention (chain_attn_full.comp: Qwen-Image's blocks); the cooperative-matrix form is Vulkan's alone ---- */
int vkc_attn_full(VkcBuf *qkv, VkcBuf *o, const VkcAttnFull *p) {
    if (!vkc_ready() || !qkv || !o || p->S < 1 || p->T < 1 || p->H < 1 || (p->hd != 32 && p->hd != 64 && p->hd != 128) ||
        (int64_t)p->S > 65535LL * 64 || p->H > 65535) return 0;
    const char *k = p->hd == 32 ? "vkc_attn_full_32" : p->hd == 64 ? "vkc_attn_full_64" : "vkc_attn_full_128";
    if (!q36_chain_ready(k)) return 0;
    q36_tensor *bufs[2] = {qkv->t, o->t};
    g_st.ops++;
    return q36_chain_run(k, bufs, 2, p, sizeof *p, (uint32_t)((p->S + 63) / 64), (uint32_t)p->H, 1, 256, 1, 1);
}

/* ---- Hy4-Flash's layer ops (chain_hy4.comp's modes 0-15), the grids Vulkan's -------------------------------------- */
int vkc_hy4_ready(void) { return vkc_ready() && q36_chain_ready("vkc_hy4"); }
static int vkm_hy4(int mode, const void *b, size_t bytes, q36_tensor *const *bufs, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!vkc_hy4_ready() || bytes > sizeof(int32_t) * 31) return 0;
    int32_t pc[32] = {0};
    pc[0] = mode;
    memcpy(&pc[1], b, bytes);
    g_st.ops++;
    return q36_chain_run("vkc_hy4", bufs, 8, pc, sizeof pc, gx, gy, gz, 256, 1, 1);
}
#define VKM_T(b) ((b) ? (b)->t : NULL)
int vkc_hy4_hc(VkcBuf *x, VkcBuf *prm, VkcBuf *y, VkcBuf *w, VkcBuf *part, const VkcHy4Hc *p) {
    if (!x || !prm || !y || !part || (!p->mode && !w) || p->S < 1 || p->S > 65535 || p->H < 1 || p->H > 16 || p->D < 1 ||
        vkc_hy4_hc_floats(p->S, p->H, p->D) * sizeof(float) > vkc_bytes(part)) return 0;
    const uint32_t nb = (uint32_t)((p->H * p->D + 1535) / 1536);
    q36_tensor *b0[8] = {x->t, prm->t, NULL, NULL, NULL, part->t, NULL, NULL};
    q36_tensor *b1[8] = {x->t, prm->t, part->t, NULL, NULL, y->t, NULL, p->mode ? NULL : VKM_T(w)};
    return vkm_hy4(15, p, sizeof *p, b0, (uint32_t)p->S, nb, 1) && vkm_hy4(0, p, sizeof *p, b1, (uint32_t)p->S, 1, 1);
}
int vkc_hy4_engram(VkcBuf *kv, VkcBuf *prm, VkcBuf *st, VkcBuf *x, const VkcHy4Engram *p) {
    if (!kv || !prm || !st || !x || p->S < 1 || p->S > 65535 || p->H < 1 || p->D < 1 || p->D > 4608) return 0;
    q36_tensor *bufs[8] = {kv->t, prm->t, NULL, st->t, NULL, x->t, NULL, NULL};
    return vkm_hy4(1, p, sizeof *p, bufs, (uint32_t)p->S, 1, 1);
}
int vkc_hy4_rope(VkcBuf *x, VkcBuf *prm, VkcBuf *st, const VkcHy4Rope *p) {
    if (!x || !prm || !st || p->S < 1 || p->S > 65535 || p->nseg < 1 || p->nseg > 65535 || p->R < 2 || (p->R & 1)) return 0;
    q36_tensor *bufs[8] = {NULL, prm->t, NULL, st->t, NULL, x->t, NULL, NULL};
    return vkm_hy4(2, p, sizeof *p, bufs, (uint32_t)p->nseg, (uint32_t)p->S, 1);
}
int vkc_hy4_kv(VkcBuf *x, VkcBuf *prm, VkcBuf *st, VkcBuf *kv, VkcBuf *down, const VkcHy4Kv *p) {
    if (!x || !prm || !st || !kv || (p->d_row > 0 && !down) || p->S < 1 || p->S > 65535 || p->K < 1 || p->R < 0 || (p->R & 1)) return 0;
    q36_tensor *bufs[8] = {x->t, prm->t, NULL, st->t, NULL, kv->t, NULL, p->d_row > 0 ? down->t : NULL};
    return vkm_hy4(3, p, sizeof *p, bufs, (uint32_t)p->S, 1, 1);
}
int vkc_hy4_put(VkcBuf *x, VkcBuf *st, VkcBuf *y, const VkcHy4Put *p, int ints) {
    if (!st || !y || (!ints && !x) || p->S < 1 || p->S > 65535 || p->W < 1) return 0;
    q36_tensor *bufs[8] = {ints ? NULL : x->t, NULL, NULL, st->t, NULL, ints ? NULL : y->t, ints ? y->t : NULL, NULL};
    return vkm_hy4(ints ? 5 : 4, p, sizeof *p, bufs, (uint32_t)p->S, 1, 1);
}
int vkc_hy4_pool(VkcBuf *vg, VkcBuf *prm, VkcBuf *st, VkcBuf *rp, VkcBuf *pk, const VkcHy4Pool *p) {
    if (!vg || !prm || !st || !rp || !pk || p->maxg < 1 || p->maxg > 65535 || p->ID < 2 || p->ID > 4608 || p->kpool < 1 ||
        p->kpool > 16 || p->R > p->ID) return 0;
    q36_tensor *bufs[8] = {vg->t, prm->t, NULL, st->t, rp->t, pk->t, NULL, NULL};
    return vkm_hy4(6, p, sizeof *p, bufs, (uint32_t)p->maxg, 1, 1);
}
int vkc_hy4_sel(VkcBuf *q, VkcBuf *w, VkcBuf *pk, VkcBuf *st, VkcBuf *sc, VkcBuf *list, const VkcHy4Sel *p) {
    if (!q || !w || !pk || !st || !sc || !list || p->S < 1 || p->S > 65535 || p->IH < 1 || p->ID < 1 ||
        p->IH * p->ID + p->IH > 4608 || p->kpool < 1 || p->keep < 0 || p->gmax < 1 || p->sc_row < p->gmax) return 0;
    q36_tensor *b0[8] = {q->t, w->t, pk->t, st->t, NULL, NULL, NULL, sc->t};
    q36_tensor *b1[8] = {NULL, NULL, NULL, st->t, NULL, NULL, list->t, sc->t};
    return vkm_hy4(7, p, sizeof *p, b0, (uint32_t)((p->gmax + 63) / 64), (uint32_t)p->S, 1) &&
           vkm_hy4(8, p, sizeof *p, b1, (uint32_t)p->S, 1, 1);
}
int vkc_hy4_attn(VkcBuf *q, VkcBuf *w, VkcBuf *kv, VkcBuf *prm, VkcBuf *st, VkcBuf *list, VkcBuf *scr, VkcBuf *o, const VkcHy4Attn *p) {
    if (!q || !w || !kv || !prm || !st || !scr || !o || (!p->win && !list) || p->S < 1 || p->S > 65535 || p->G < 1 || p->H < 1 ||
        p->H > 65535 || p->K < 1 || p->K > 4608 || p->Q < 1 || p->V < 1 || p->R < 0 || p->lcap < 1 ||
        8 * (p->K + p->R) > 4608 || vkc_hy4_attn_floats(p) * sizeof(float) > vkc_bytes(scr)) return 0;
    const int nz = (p->lcap + 255) / 256;
    int ok = 1;
    for (int r0 = 0; ok && r0 < p->S; r0 += p->G) {
        const int gn = p->S - r0 < p->G ? p->S - r0 : p->G;
        int v[19];
        memcpy(v, p, 17 * sizeof(int));
        v[17] = r0; v[18] = gn;
        q36_tensor *ba[8] = {q->t, NULL, NULL, NULL, NULL, NULL, w->t, scr->t};
        q36_tensor *bs[8] = {NULL, prm->t, kv->t, st->t, p->win ? NULL : VKM_T(list), NULL, NULL, scr->t};
        q36_tensor *bo[8] = {NULL, NULL, NULL, NULL, NULL, o->t, w->t, scr->t};
        ok = vkm_hy4(9, v, sizeof v, ba, (uint32_t)p->H, (uint32_t)gn, (uint32_t)((p->K + 255) / 256)) &&
             vkm_hy4(10, v, sizeof v, bs, (uint32_t)((p->lcap + 7) / 8), (uint32_t)gn, (uint32_t)((p->H + 7) / 8)) &&
             vkm_hy4(11, v, sizeof v, bs, (uint32_t)p->H, (uint32_t)gn, 1) &&
             vkm_hy4(12, v, sizeof v, bs, (uint32_t)((p->K + 63) / 64), (uint32_t)gn, (uint32_t)nz) &&
             vkm_hy4(13, v, sizeof v, bs, (uint32_t)((p->H * p->K + 255) / 256), (uint32_t)gn, 1) &&
             vkm_hy4(14, v, sizeof v, bo, (uint32_t)p->H, (uint32_t)gn, (uint32_t)((p->V + 255) / 256));
    }
    return ok;
}
#undef VKM_T

/* ---- the router's pick (chain_route.comp) ----------------------------------------------------------------------- */
int vkc_route_ready(void) { return vkc_ready() && q36_chain_ready("vkc_route"); }
int vkc_route(VkcBuf *logits, VkcBuf *bias, VkcBuf *ids, VkcBuf *w, const VkcRoute *p) {
    if (!vkc_route_ready() || !logits || !ids || !w || p->S < 1 || p->E < 1 || p->E > VKC_ROUTE_EMAX || p->K < 1 ||
        p->K > VKC_ROUTE_KMAX || p->K > p->E || p->kind < 0 || p->kind > 2 || p->has_bias < 0 || p->has_bias > 2 ||
        (p->has_bias && !bias) || !(p->temp > 0.0f) ||
        (p->n_group > 1 && (p->n_group > 64 || p->E % p->n_group || p->topk_group < 1 || p->topk_group > p->n_group)))
        return 0;
    VkcRoute q = *p;
    if (!q.has_bias) q.b_off = q.l_off;
    q36_tensor *bufs[4] = {logits->t, q.has_bias ? bias->t : logits->t, ids->t, w->t};
    g_st.ops++;
    return q36_chain_run("vkc_route", bufs, 4, &q, sizeof q, (uint32_t)q.S, 1, 1, 256, 1, 1);
}

/* vk_dmoe.h records these packed rows immediately after the router. Only the ids have a per-layer
 * offset: the CPU reads every layer's choices once the final batch completes. */
int vkc_moe(VkcBuf *x, VkcBuf *ids, VkcBuf *w, VkcBuf *table, VkcBuf *hid, VkcBuf *y, const VkcMoe *p) {
    if (!vkc_ready() || !x || !ids || !w || !table || !hid || !y || !p ||
        (p->act != 0 && (p->act != 1 || !(p->a > 0 && p->b > 0))) ||
        p->x_off || p->w_off || p->y_off || p->x_row != p->D || p->y_row != p->D ||
        p->i_row != p->K || p->w_row != p->K || p->gfmt < 100 || p->dfmt < 100) return 0;
    g_st.ops += 3;
    return q36_chain_moe(x->t, ids->t, w->t, table->t, hid->t, y->t, p->S, p->D, p->I, p->K, p->E,
                         p->i_off, p->t_off, p->gfmt - 100, p->dfmt - 100, p->limit,
                         p->act == 1 ? p->a : 0.f, p->act == 1 ? p->b : 0.f);
}
