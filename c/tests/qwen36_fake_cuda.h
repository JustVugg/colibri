/* qwen36_fake_cuda.h -- fake CUDA backend shared by the qwen36 tier tests.
 *
 * Defines every coli_cuda_* symbol qwen36_tier.c links against (its
 * signatures come from backend_cuda.h, which the tier includes on its own)
 * and RECORDS what it receives, so a test can assert on real upload/issue
 * traffic without a GPU or the CUDA toolkit. A test that only checked
 * "qt_init returns 1" would pass even with the tier fully broken.
 *
 * Three settable hooks beyond plain recording:
 *   fake_ndev        - device count returned by coli_cuda_available_device_count
 *                       and coli_cuda_device_count (default 1).
 *   fake_issue_hook   - called by coli_cuda_expert_group_issue with the issuing
 *                       device (taken from g[0]->device), the row count and the
 *                       input pointer; its return value is what issue returns.
 *                       NULL (the default) reproduces the old always-0 stub.
 *   fake_upload_hook  - called at the start of every tensor upload, on the
 *                       uploader thread, with the tensor's fmt. A test that
 *                       needs an upload to take TIME (a real cudaMemcpy does)
 *                       sleeps here; NULL (the default) uploads instantly. */
#ifndef QWEN36_FAKE_CUDA_H
#define QWEN36_FAKE_CUDA_H
#include <math.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "../backend_cuda.h"

struct ColiCudaTensor { int fmt, I, O, device, gs; const void *w; const float *sc; int kept;
                        int view; /* over memory the caller owns (an arena's slot: tensor_at_g, tensor_at_f8) */ };

static int fake_uploads;
static int fake_overwrites;      /* coli_cuda_tensor_overwrite calls (in-place swaps) */
static int fake_overwrite_fail;  /* 1: refuse overwrites, as a backend without the symbol */
static int last_fmt = -1;
static size_t last_bytes;
static unsigned char captured[4096];
static size_t captured_len;

static int fake_ndev = 1;
static size_t fake_free_bytes = 2ull << 30;    /* what coli_cuda_mem_info reports as free */
static int (*fake_issue_hook)(int device, int count, const float *x) = NULL;
static void (*fake_upload_hook)(int fmt) = NULL;
/* every block-format matrix's rows as they arrive (fmt >= 100: n rows from row0, whole or a range
 * of coli_cuda_tensor_upload_rows), for a test that checks the bytes the device would hold */
static void (*fake_rows_hook)(int fmt, int I, int row0, int n, const void *rows) = NULL;
/* fake_keep_f8=1: an fmt 8 upload keeps a copy of its matrix and block scales (a test reads back what the
 * device was given once the tier has freed its staging); fake_tensor_frees counts coli_cuda_tensor_free */
static int fake_keep_f8, fake_tensor_frees;

/* fake_dense_compute=1: coli_cuda_matmul really computes fmt 1 (int8 per
 * row) from the uploaded bytes, so an engine test can put a trunk on the fake
 * tier and demand the same tokens as the CPU int8 reference. The engine
 * frees its int8 rows right after qt_dense_init, so the upload keeps a copy. */
static int fake_dense_compute;
static int upload_common(ColiCudaTensor **t, const void *w, const float *sc, int fmt,
                         int I, int O, int device, int gs) {
    if (fake_upload_hook) fake_upload_hook(fmt);
    ColiCudaTensor *n = (ColiCudaTensor *)calloc(1, sizeof *n);
    n->fmt = fmt; n->I = I; n->O = O; n->device = device; n->gs = gs; n->w = w; n->sc = sc;
    if (fake_dense_compute && fmt == 1 && w && sc) {
        int8_t *q = (int8_t *)malloc((size_t)I * O); float *s = (float *)malloc((size_t)O * sizeof(float));
        if (q && s) { memcpy(q, w, (size_t)I * O); memcpy(s, sc, (size_t)O * sizeof(float)); n->w = q; n->sc = s; }
        else { free(q); free(s); n->w = NULL; n->sc = NULL; }
    }
    if (fake_dense_compute && fmt == 0 && w) {   /* f32 rows (the chain's b|a, gate rows): the caller frees its copy */
        float *f = (float *)malloc((size_t)I * O * sizeof(float));
        if (f) { memcpy(f, w, (size_t)I * O * sizeof(float)); n->w = f; n->sc = NULL; } else n->w = NULL;
    }
    if (fake_keep_f8 && fmt == 8 && w && sc) {
        const size_t nb = (size_t)I * O, ns = (size_t)((O + 127) / 128) * (size_t)((I + 127) / 128);
        unsigned char *q = (unsigned char *)malloc(nb); float *s = (float *)malloc(ns * sizeof(float));
        if (q && s) { memcpy(q, w, nb); memcpy(s, sc, ns * sizeof(float)); n->w = q; n->sc = s; n->kept = 1; }
        else { free(q); free(s); }
    }
    *t = n;
    if (fake_rows_hook && fmt >= 100 && w) fake_rows_hook(fmt, I, 0, O, w);
    fake_uploads++;
    last_fmt = fmt;
    last_bytes = (size_t)I * O / ((fmt == 1 || fmt == 8) ? 1 : 2);
    if (fake_uploads == 1) {
        captured_len = last_bytes < sizeof captured ? last_bytes : sizeof captured;
        memcpy(captured, w, captured_len);
    }
    return 1;
}
int coli_cuda_tensor_upload(ColiCudaTensor **t, const void *w, const float *s,
                            int fmt, int I, int O, int device) {
    return upload_common(t, w, s, fmt, I, O, device, 0);
}
int coli_cuda_tensor_upload_g(ColiCudaTensor **t, const void *w, const float *s,
                              int fmt, int I, int O, int device, int gs) {
    return upload_common(t, w, s, fmt, I, O, device, gs);
}
void coli_cuda_tensor_free(ColiCudaTensor *t) {
    if (t) fake_tensor_frees++;
    if (t && t->kept) { free((void *)t->w); free((void *)t->sc); }
    if (t && fake_dense_compute && t->fmt == 1) { free((void *)t->w); free((void *)t->sc); }
    free(t);
}
/* no bus to copy host memory over: the tier keeps the host's step for those experts. A test of
 * the host pool sets fake_host_reg_ok and fake_planar_rows, and fake_host_reg_bytes to lock only
 * ranges of that size, and fake_host_reg_max to refuse a page-lock once that many are held
 * (the driver's limit, 0: none); the page-locks taken and the releases are counted. */
static int fake_host_reg_ok, fake_planar_rows, fake_host_regs, fake_host_unregs, fake_host_reg_max;
static size_t fake_host_reg_bytes;
int coli_cuda_host_register(void *p, size_t bytes) {
    (void)p;
    int ok = fake_host_reg_ok && (!fake_host_reg_bytes || bytes == fake_host_reg_bytes) &&
             (!fake_host_reg_max || fake_host_regs - fake_host_unregs < fake_host_reg_max);
    fake_host_regs += ok;
    return ok;
}
void coli_cuda_host_unregister(void *p) { (void)p; fake_host_unregs++; }
int coli_cuda_planar_rows(int device, int D, int I) { (void)device; (void)D; (void)I; return fake_planar_rows; }
/* a GGUF's block formats: fake_block_elems for every fmt >= 100 (0: the backend takes none) */
static int fake_block_elems;
int coli_cuda_block_elems(int fmt) { return fmt >= 100 ? fake_block_elems : 0; }
/* device memory (the tier's arena): host memory here; fake_alloc_fail refuses it */
static int fake_alloc_fail;
void coli_cuda_ledger_label(const char *kind, const char *name) { (void)kind; (void)name; }
void coli_cuda_ledger_step(void) {}
static int fake_pipe_allocs, fake_pipe_frees;
void *coli_cuda_pipe_alloc(int device, size_t bytes) { (void)device; if (fake_alloc_fail) return NULL; fake_pipe_allocs++; return calloc(1, bytes ? bytes : 1); }
void coli_cuda_pipe_free(int device, void *p) { (void)device; if (p) fake_pipe_frees++; free(p); }
/* an arena's slot: the fake keeps the host bytes as an upload would */
static int fake_upload_at;
int coli_cuda_tensor_upload_at(ColiCudaTensor **t, void *dev, size_t cap, const void *w, int fmt, int I, int O, int device) {
    (void)dev; (void)cap; fake_upload_at++;
    return upload_common(t, w, NULL, fmt, I, O, device, 0);
}
/* an int4 matrix with group scales in an arena's slot (coli_cuda_tensor_upload_g_at): the fake keeps what an upload
 * would and counts it. fake_g_at_absent (1 by default): a backend without it, the tier's int4 experts in allocations of
 * their own as the tests of that path count them; tests/test_qwen36_tier_int4_arena.c turns the arena on */
static int fake_upload_g_at, fake_g_at_absent = 1;
int coli_cuda_upload_g_at_ok(void) { return !fake_g_at_absent; }
int coli_cuda_tensor_upload_g_at(ColiCudaTensor **t, void *dev, size_t cap, const void *w, const float *s,
                                 int fmt, int I, int O, int device, int gs) {
    if (fake_g_at_absent || !dev || fmt != 4 || gs <= 0) return 0;
    const size_t wb = (size_t)O * (size_t)(I / 2), need = (wb + 255) / 256 * 256 + (size_t)O * (size_t)((I + gs - 1) / gs) * sizeof(float);
    if (need > cap) return 0;
    fake_upload_g_at++;
    return upload_common(t, w, s, fmt, I, O, device, gs);
}
/* a card of its own (0) or one that shares the host's memory (1) */
static int fake_integrated;
int coli_cuda_device_integrated(int device) { (void)device; return fake_integrated; }
/* a block-format matrix a range of rows at a time: the first range makes the tensor (one upload),
 * the rest go to it; nothing is kept (the fake computes no block format). _absent: an older
 * backend (probe 0); fake_upload_ranges counts the ranges */
static int fake_upload_rows_absent, fake_upload_ranges;
int coli_cuda_tensor_upload_rows(ColiCudaTensor **t, const void *w, int fmt, int I, int O, int device, int row0, int n) {
    if (!t) return !fake_upload_rows_absent;
    if (fake_upload_rows_absent || !w || fmt < 100 || n < 1 || row0 < 0 || n > O - row0) return 0;
    if (!*t) {
        if (row0 || !(*t = (ColiCudaTensor *)calloc(1, sizeof **t))) return 0;
        if (fake_upload_hook) fake_upload_hook(fmt);
        (*t)->fmt = fmt; (*t)->I = I; (*t)->O = O; (*t)->device = device;
        fake_uploads++; last_fmt = fmt;
    } else if ((*t)->fmt != fmt || (*t)->I != I || (*t)->O != O || (*t)->device != device) return 0;
    if (fake_rows_hook) fake_rows_hook(fmt, I, row0, n, w);
    fake_upload_ranges++;
    return 1;
}
/* page-locked staging: plain host memory here; fake_host_alloc_fail refuses it, fake_host_allocs and
 * fake_host_frees count the blocks */
static int fake_host_alloc_fail, fake_host_allocs, fake_host_frees;
void *coli_cuda_host_alloc(int device, size_t bytes) {
    (void)device;
    if (fake_host_alloc_fail || !bytes) return NULL;
    fake_host_allocs++;
    return calloc(1, bytes);
}
void coli_cuda_host_free(int device, void *p) { (void)device; fake_host_frees += p != NULL; free(p); }
/* a native int4 expert in an arena's slot: the fake's arena is host memory, so the copies are real and
 * the tensors point into the slot; fake_slot_fills counts the experts filled that way */
static int fake_slot_fills;
int coli_cuda_slot_fill_s4(int device, void *dev_w, const void *w, size_t nw, float *dev_s, const float *s, size_t ns) {
    (void)device;
    if (!dev_w || !w || !nw || !dev_s || !s || !ns) return 0;
    memcpy(dev_w, w, nw); memcpy(dev_s, s, ns * sizeof(float));
    fake_slot_fills++;
    return 1;
}
int coli_cuda_tensor_at_g(ColiCudaTensor **t, void *dev_w, float *dev_s, int I, int O, int device, int gs) {
    if (!t || *t || !dev_w || !dev_s) return 0;
    if (!upload_common(t, dev_w, dev_s, 4, I, O, device, gs)) return 0;
    (*t)->view = 1;
    return 1;
}
/* an fp8 expert in an arena's slot: ONE copy of the slot (the fake's arena is host memory, so the copy is
 * real), then a view a matrix that owns nothing. fake_f8_view_fail: a backend without the view */
static int fake_pipe_uploads, fake_f8_views, fake_f8_view_fail;
static size_t fake_pipe_upload_bytes;
int coli_cuda_pipe_upload(int device, void *dst, const void *src, size_t bytes) {
    (void)device;
    if (!dst || !src || !bytes) return 0;
    if (fake_upload_hook) fake_upload_hook(8);
    memcpy(dst, src, bytes);
    fake_pipe_uploads++; fake_pipe_upload_bytes += bytes;
    return 1;
}
int coli_cuda_tensor_at_f8(ColiCudaTensor **t, void *dev_w, float *dev_s, int I, int O, int device) {
    if (!t || *t || !dev_w || !dev_s || fake_f8_view_fail) return 0;
    ColiCudaTensor *n = (ColiCudaTensor *)calloc(1, sizeof *n);
    if (!n) return 0;
    n->fmt = 8; n->I = I; n->O = O; n->device = device; n->w = dev_w; n->sc = dev_s; n->view = 1;
    *t = n; fake_f8_views++;
    return 1;
}
size_t coli_cuda_tensor_bytes(const ColiCudaTensor *t) { return t ? (size_t)t->I * (size_t)t->O : 0; }
int coli_cuda_tensor_overwrite(ColiCudaTensor *t, const void *w, const float *sc) {
    if (!t || !w || fake_overwrite_fail) return 0;
    /* as the SYCL backend: a view of memory the caller owns (weights_owned 0) is not overwritten through --
     * the tier then refills the arena's slot and makes new views */
    if (t->view) return 0;
    if (fake_upload_hook) fake_upload_hook(t->fmt);
    if (fake_dense_compute && t->fmt == 1 && t->w && t->sc) {
        memcpy((void *)t->w, w, (size_t)t->I * t->O); memcpy((void *)t->sc, sc, (size_t)t->O * sizeof(float));
    } else if (t->kept) {
        memcpy((void *)t->w, w, (size_t)t->I * t->O);
        memcpy((void *)t->sc, sc, (size_t)((t->O + 127) / 128) * (size_t)((t->I + 127) / 128) * sizeof(float));
    } else { t->w = w; t->sc = sc; }
    fake_overwrites++;
    return 1;
}
int coli_cuda_available_device_count(void) { return fake_ndev; }
int coli_cuda_device_count(void) { return fake_ndev; }
int coli_cuda_init(const int *d, int n) { (void)d; (void)n; return 1; }
static int fake_lut_published;
int coli_cuda_fp8_set_lut(const float *lut) { fake_lut_published = lut != NULL; return lut != NULL; }
void coli_cuda_shutdown(void) {}
int coli_cuda_mem_info(int device, size_t *freeb, size_t *total) {
    (void)device;
    *freeb = fake_free_bytes; *total = 4ull << 30;   /* 2 GiB liberi by default */
    return 1;
}
int coli_cuda_expert_group_issue(ColiCudaTensor *const *g, ColiCudaTensor *const *u,
                                 ColiCudaTensor *const *d, const int *rows,
                                 int count, const float *x) {
    (void)u; (void)d; (void)rows;
    if (fake_issue_hook) return fake_issue_hook(count > 0 ? g[0]->device : -1, count, x);
    return 0;
}
const float *coli_cuda_expert_group_take(int device) { (void)device; return NULL; }
/* the synchronous group (qt_prefill_group): recorded; y[row][d] = 1000*(expert index in the call) + row + d/1e4, so a
 * test can see which rows came from which expert; fake_group_fail refuses */
static int fake_group_calls, fake_group_experts, fake_group_rows, fake_group_fail;
int coli_cuda_expert_group(ColiCudaTensor *const *g, ColiCudaTensor *const *u, ColiCudaTensor *const *d,
                           const int *rows, int count, float *y, const float *x) {
    (void)u; (void)d; (void)x;
    if (fake_group_fail || count < 1) return 0;
    fake_group_calls++; fake_group_experts += count;
    int r = 0;
    for (int c = 0; c < count; c++)
        for (int j = 0; j < rows[c]; j++, r++)
            for (int k = 0; k < g[c]->I; k++) y[(size_t)r * g[c]->I + k] = 1000.f * c + j + k / 1e4f;
    fake_group_rows += r;
    return 1;
}
void coli_cuda_group_stats(uint64_t *calls, uint64_t *experts, uint64_t *rows,
                           double *h2d, double *kernel, double *d2h) {
    if (calls) *calls = 0; if (experts) *experts = 0; if (rows) *rows = 0;
    if (h2d) *h2d = 0; if (kernel) *kernel = 0; if (d2h) *d2h = 0;
}
void coli_cuda_stats(int device, size_t *count, size_t *bytes) {
    (void)device; if (count) *count = 0; if (bytes) *bytes = 0;
}

/* the vision tower's attention (qwen38_vision.h): refused, so the tower takes the CPU's,
 * as a card without the kernel would. */
int coli_cuda_vision_attention(int device, float *out, const float *qkv, int n, int heads, int D, float scale) {
    (void)device; (void)out; (void)qkv; (void)n; (void)heads; (void)D; (void)scale;
    return 0;
}
int coli_cuda_vision_linear(int device, float *y, const float *x, const float *w, int S, int I, int O) {
    (void)device; (void)y; (void)x; (void)w; (void)S; (void)I; (void)O;
    return 0;
}
int coli_cuda_vision_blocks(int device, float *x, int n, int heads, int D, int inter, float eps,
                            const float *cos_t, const float *sin_t, const ColiCudaVisBlock *blocks, int count) {
    (void)device; (void)x; (void)n; (void)heads; (void)D; (void)inter; (void)eps; (void)cos_t; (void)sin_t; (void)blocks; (void)count;
    return 0;
}

/* dense GEMV on a resident tensor (lm_head / DeltaNet projections placed on a
 * device). Counted, never computed: the placement tests check WHERE work
 * went; the arithmetic has its own oracle in the CUDA build. Parameters are
 * unused on purpose (CFLAGS carry -Wno-unused-parameter). */
static int fake_matmuls, fake_matmul_fail, fake_matmul_rows, fake_matmul_fail_at;
static void (*fake_matmul_hook)(void);   /* called at every coli_cuda_matmul, before anything else */
/* the exact int8 product (qt_dense_matmul_i8act): computed from the host rows the tensor was uploaded from, the CPU's
 * matmul_q_idot formula; fake_i8act_calls counts it */
static int fake_i8act_calls;
int coli_cuda_matmul_i8act(ColiCudaTensor *t, float *y, const signed char *xq, const float *sx, int S, int I, int O) {
    if (!t || t->fmt != 1 || t->I != I || t->O != O || !t->w || !t->sc || S < 1) return 0;
    const signed char *w = (const signed char *)t->w;
    for (int s = 0; s < S; s++)
        for (int o = 0; o < O; o++) {
            int d = 0;
            for (int i = 0; i < I; i++) d += (int)w[(size_t)o * I + i] * (int)xq[(size_t)s * I + i];
            y[(size_t)s * O + o] = (float)d * t->sc[o] * sx[s];
        }
    fake_i8act_calls++;
    return 1;
}
/* a platform's measured defaults: the fake device has no table, every switch keeps the code's own (as CUDA) */
int coli_cuda_tuned_default(const char *knob, int generic) {
    (void)knob;
    return generic;
}
int coli_cuda_matmul(ColiCudaTensor **tensor, float *y, const float *x, const void *weights, const float *scales, int fmt, int S, int I, int O, int device, int gs) {
    if (fake_matmul_hook) fake_matmul_hook();
    fake_matmuls++;
    fake_matmul_rows = S;
    if (fake_matmul_fail || fake_matmuls == fake_matmul_fail_at) {
        for(int i=0;i<S*O;i++) y[i]=NAN;
        return 0;
    }
    ColiCudaTensor *t = tensor ? *tensor : NULL;
    if (fake_dense_compute && t && t->fmt == 1 && t->w && t->sc && t->I == I && t->O == O) {
        const int8_t *q = (const int8_t *)t->w;
        for (int s = 0; s < S; s++) for (int o = 0; o < O; o++) {
            const int8_t *w = q + (size_t)o * I; const float *xs = x + (size_t)s * I; float a = 0.f;
            for (int i = 0; i < I; i++) a += xs[i] * (float)w[i];
            y[(size_t)s * O + o] = a * t->sc[o];
        }
    }
    return 1;
}


/* Gated delta layer, host-side reference: the same arithmetic as the CUDA
 * kernels (and as qwen36.c's deltanet()), so an engine test can put the layer
 * on the fake tier and demand the same tokens as the CPU path. Matmuls go
 * through the fake's fmt=1 compute when fake_dense_compute is on. */
struct ColiCudaDn { int device, vh, vk, kdim, vdim, conv_dim, convk, hidden; float eps; int gate_sigmoid;
                    float *ring, *rec, *conv_w, *norm_w; };
static int fake_dn_steps, fake_dn_fail;
static int fake_dn_snapshots; /* chain MTP tests: prove verify snapshots were written */
static void fake_gemv_i8(float *y, const float *x, const ColiCudaTensor *t) {
    const int8_t *q = (const int8_t *)t->w;
    for (int o = 0; o < t->O; o++) { float a = 0.f; const int8_t *w = q + (size_t)o * t->I;
        for (int i = 0; i < t->I; i++) a += x[i] * (float)w[i]; y[o] = a * t->sc[o]; }
}
ColiCudaDn *coli_cuda_dn_create(int device, int vh, int vk, int kdim, int vdim, int conv_dim, int convk, int hidden,
                                const float *conv_w, const float *norm_w, float eps, int gate_sigmoid) {
    if (fake_dn_fail || vh < 1 || vk < 1 || vh % vk || convk < 2 || conv_dim != 2 * vk * kdim + vh * vdim || !conv_w || !norm_w) return NULL;
    ColiCudaDn *d = (ColiCudaDn *)calloc(1, sizeof *d);
    d->device = device; d->vh = vh; d->vk = vk; d->kdim = kdim; d->vdim = vdim; d->conv_dim = conv_dim; d->convk = convk; d->hidden = hidden; d->eps = eps; d->gate_sigmoid = gate_sigmoid;
    d->ring = (float *)calloc((size_t)conv_dim * (convk - 1), sizeof(float));
    d->rec = (float *)calloc((size_t)vh * kdim * vdim, sizeof(float));
    d->conv_w = (float *)malloc((size_t)conv_dim * convk * sizeof(float)); memcpy(d->conv_w, conv_w, (size_t)conv_dim * convk * sizeof(float));
    d->norm_w = (float *)malloc((size_t)vdim * sizeof(float)); memcpy(d->norm_w, norm_w, (size_t)vdim * sizeof(float));
    return d;
}
void coli_cuda_dn_free(ColiCudaDn *d) { if (!d) return; free(d->ring); free(d->rec); free(d->conv_w); free(d->norm_w); free(d); }
int coli_cuda_dn_set_state(ColiCudaDn *d, const float *ring, const float *rec) {
    if (!d) return 0;
    size_t rn = (size_t)d->conv_dim * (d->convk - 1), sn = (size_t)d->vh * d->kdim * d->vdim;
    if (ring) memcpy(d->ring, ring, rn * sizeof(float)); else memset(d->ring, 0, rn * sizeof(float));
    if (rec) memcpy(d->rec, rec, sn * sizeof(float)); else memset(d->rec, 0, sn * sizeof(float));
    return 1;
}
int coli_cuda_dn_get_state(ColiCudaDn *d, float *ring, float *rec) {
    if (!d || !ring || !rec) return 0;
    memcpy(ring, d->ring, (size_t)d->conv_dim * (d->convk - 1) * sizeof(float));
    memcpy(rec, d->rec, (size_t)d->vh * d->kdim * d->vdim * sizeof(float));
    return 1;
}
int coli_cuda_dn_step(ColiCudaDn *d, ColiCudaTensor *proj, ColiCudaTensor *projz, ColiCudaTensor *outp, const float *x, float *out, const float *egh, const float *beta) {
    if (!d || !proj || !outp || !x || !out || fake_dn_fail) return 0;
    if (!fake_dense_compute || !proj->w || !outp->w || (projz && !projz->w)) return 0;      /* nothing to compute with: the engine keeps the CPU path */
    int vh = d->vh, kdim = d->kdim, vdim = d->vdim, rep = vh / d->vk, key_dim_tot = d->vk * kdim, conv_dim = d->conv_dim, convk = d->convk;
    size_t proj_dim = (size_t)conv_dim + (size_t)vh * vdim, want_o = projz ? (size_t)conv_dim : proj_dim;
    if (proj->fmt != 1 || proj->I != d->hidden || (size_t)proj->O != want_o || outp->fmt != 1 || (size_t)outp->I != (size_t)vh * vdim || outp->O != d->hidden) return 0;
    if (projz && (projz->fmt != 1 || projz->I != d->hidden || (size_t)projz->O != (size_t)vh * vdim)) return 0;
    float *qkvz = (float *)malloc(proj_dim * sizeof(float)), *conv_out = (float *)malloc((size_t)conv_dim * sizeof(float));
    float *outr = (float *)malloc((size_t)vh * vdim * sizeof(float));
    fake_gemv_i8(qkvz, x, proj);
    if (projz) fake_gemv_i8(qkvz + conv_dim, x, projz);
    const float *z = qkvz + conv_dim;
    for (int cc = 0; cc < conv_dim; cc++) {
        const float *w = d->conv_w + (size_t)cc * convk; float *rg = d->ring + (size_t)cc * (convk - 1);
        float acc = 0.f; for (int kk = 0; kk < convk - 1; kk++) acc += w[kk] * rg[kk];
        acc += w[convk - 1] * qkvz[cc]; conv_out[cc] = acc / (1.f + expf(-acc));
        for (int kk = 0; kk < convk - 2; kk++) rg[kk] = rg[kk + 1];
        rg[convk - 2] = qkvz[cc];
    }
    float scale = 1.f / sqrtf((float)kdim);
    for (int h = 0; h < vh; h++) {
        const float *qs = conv_out + (size_t)(h / rep) * kdim, *ks = conv_out + key_dim_tot + (size_t)(h / rep) * kdim, *vs = conv_out + 2 * (size_t)key_dim_tot + (size_t)h * vdim;
        float q[256], k[256], delta[256], o[256];
        double sq = 1e-6, sk = 1e-6;
        for (int t = 0; t < kdim; t++) { sq += (double)qs[t] * qs[t]; sk += (double)ks[t] * ks[t]; }
        double nq = sqrt(sq), nk = sqrt(sk);
        for (int t = 0; t < kdim; t++) { q[t] = (float)((double)qs[t] / nq * scale); k[t] = (float)((double)ks[t] / nk); }
        float *Sh = d->rec + (size_t)h * kdim * vdim;
        for (int t = 0; t < vdim; t++) { float kvsum = 0.f; for (int kk = 0; kk < kdim; kk++) kvsum += k[kk] * (Sh[(size_t)kk * vdim + t] * egh[h]); delta[t] = (vs[t] - kvsum) * beta[h]; }
        for (int t = 0; t < vdim; t++) { float acc = 0.f; for (int kk = 0; kk < kdim; kk++) { float s = Sh[(size_t)kk * vdim + t] * egh[h] + k[kk] * delta[t]; Sh[(size_t)kk * vdim + t] = s; acc += q[kk] * s; } o[t] = acc; }
        double ms = 0; for (int t = 0; t < vdim; t++) ms += (double)o[t] * o[t];
        float r = 1.f / sqrtf((float)(ms / vdim) + d->eps);
        for (int t = 0; t < vdim; t++) { float zz = z[(size_t)h * vdim + t]; float gate = d->gate_sigmoid ? 1.f / (1.f + expf(-zz)) : zz / (1.f + expf(-zz)); outr[(size_t)h * vdim + t] = (o[t] * r * d->norm_w[t]) * gate; }
    }
    fake_gemv_i8(out, outr, outp);
    free(qkvz); free(conv_out); free(outr);
    fake_dn_steps++;
    return 1;
}

/* ---- the dense chain's table, host-side (cuda_chain.h) ------------------------
 * The same ops as cuda_chain.cu's kernels, in plain C in the kernels' order of sums,
 * so an engine test can run qwen36's CUDA chain (qwen36_cuda_chain.h) on the fake and
 * demand the CPU path's tokens. Buffers are plain memory (every kind), a frame is
 * nothing (every op runs when called), the matmul is the fake's fmt 1 compute or the
 * f32 rows of a fmt 0 tensor. fake_chain_fail_at: the n-th cc_submit fails (a lost
 * device); fake_chain_frames counts the submits. */
#include "../cuda_chain.h"
#include "../qwen36_cuda_profile.h"
struct CcBuf { int kind; size_t bytes; float *d; };
static int fake_chain_up, fake_chain_lost, fake_chain_dev = -1, fake_chain_frames, fake_chain_fail_at, fake_chain_ops, fake_chain_down_copies;
static int fake_chain_soft_at;   /* the n-th cc_submit fails and the device stays (an op the card refused without an error) */
static int fake_active_profile;
static int fake_device_profile = Q36_GPU_L4;
static unsigned fake_kernel_mask;
static void fcc_set_kernel_mask(unsigned mask) { fake_kernel_mask = mask; }
static int fake_chain_host_stores;   /* matmuls whose output is host memory: stored over the bus on a real card */
static size_t fake_chain_dev_bytes;
static size_t fake_chain_dev_cap;   /* 0: no limit; else the most CC_DEV bytes the card holds: cc_buf fails past it */
static int fcc_init(int device) { fake_chain_up = 1; fake_chain_lost = 0; fake_chain_dev = device; fake_active_profile = 0; fake_kernel_mask = 0; return 1; }
static int fcc_ready(void) { return fake_chain_up && !fake_chain_lost; }
static int fcc_lost(void) { return !fake_chain_up || fake_chain_lost; }
static void fcc_shutdown(void) { fake_chain_up = 0; fake_active_profile = 0; fake_kernel_mask = 0; }
static int fcc_probe_qwen36_profile(void) {
    return fcc_ready() ? fake_device_profile : Q36_GPU_NONE;
}
static int fcc_select_qwen36_profile(int enable) {

    fake_active_profile = enable && fcc_ready() ? fake_device_profile : Q36_GPU_NONE;
    fake_kernel_mask = fake_active_profile ? q36_default_features(fake_active_profile) : 0;
    return fake_active_profile;
}
static int fcc_device(int d) { int was = fake_chain_dev; fake_chain_dev = d; return was; }
static int fcc_device_now(void) { return fake_chain_dev; }
static CcBuf *fcc_buf(size_t bytes, int kind) {
    if (!bytes) bytes = 4;
    if (kind == CC_DEV && fake_chain_dev_cap && fake_chain_dev_bytes + bytes > fake_chain_dev_cap) return NULL;
    CcBuf *b = (CcBuf *)calloc(1, sizeof *b);
    b->kind = kind; b->bytes = bytes; b->d = (float *)calloc(bytes, 1);
    if (kind == CC_DEV) fake_chain_dev_bytes += bytes;
    return b;
}
static void fcc_free(CcBuf *b) { if (!b) return; if (b->kind == CC_DEV) fake_chain_dev_bytes -= b->bytes; free(b->d); free(b); }
static int fcc_reserve(CcBuf **b, size_t bytes, int kind) {
    if (*b && (*b)->bytes >= bytes && (*b)->kind == kind) return 1;
    CcBuf *n = fcc_buf(bytes, kind);
    if (!n) return 0;
    fcc_free(*b); *b = n; return 1;
}
static void *fcc_ptr(const CcBuf *b) { return b ? b->d : NULL; }
static size_t fcc_bytes(const CcBuf *b) { return b ? b->bytes : 0; }
static int fcc_begin(void) { return fcc_ready(); }
static int fcc_submit(int wait) {
    (void)wait;
    if (!fcc_ready()) return 0;
    fake_chain_frames++;
    if (fake_chain_fail_at && fake_chain_frames == fake_chain_fail_at) { fake_chain_lost = 1; return 0; }
    if (fake_chain_soft_at && fake_chain_frames == fake_chain_soft_at) return 0;
    return 1;
}
static int fcc_finish(void) { return fcc_ready(); }
static int fcc_copy(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n) {
    if (!fcc_ready() || !dst || !src || (doff + n) * 4 > dst->bytes || (soff + n) * 4 > src->bytes) return 0;
    memmove(dst->d + doff, src->d + soff, n * 4); fake_chain_ops++;
    if (dst->kind == CC_DOWN) fake_chain_down_copies++;
    return 1;
}
static int fcc_zero(CcBuf *dst, size_t off, size_t n) {
    if (!fcc_ready() || !dst || (off + n) * 4 > dst->bytes) return 0;
    memset(dst->d + off, 0, n * 4); return 1;
}
static int fcc_copy_regions(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    for (int i = 0; i < n; i++) if (!fcc_copy(dst, r[i].dst, src, r[i].src, r[i].n)) return 0;
    return 1;
}
static int fcc_write(CcBuf *dst, size_t off, const void *src, size_t bytes) {
    if (!fcc_ready() || !dst || off * 4 + bytes > dst->bytes) return 0;
    memcpy((char *)dst->d + off * 4, src, bytes); return 1;
}
static int fcc_read(CcBuf *src, size_t off, void *dst, size_t bytes) {
    if (!fcc_ready() || !src || off * 4 + bytes > src->bytes) return 0;
    memcpy(dst, (const char *)src->d + off * 4, bytes); return 1;
}
static int fcc_matmul(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    if (!fcc_ready() || !t || !x || !y || S < 1 || !t->w) return 0;
    size_t x_floats = x->bytes / sizeof(float), y_floats = y->bytes / sizeof(float);
    if (xo > x_floats || (size_t)S * t->I > x_floats - xo ||
        yo > y_floats || (size_t)S * t->O > y_floats - yo) return 0;
    fake_chain_ops++;
    if (y->kind != CC_DEV) fake_chain_host_stores++;
    for (int s = 0; s < S; s++) {
        const float *xs = x->d + xo + (size_t)s * t->I; float *ys = y->d + yo + (size_t)s * t->O;
        if (t->fmt == 1 && t->sc) {
            const int8_t *q = (const int8_t *)t->w;
            for (int o = 0; o < t->O; o++) { const int8_t *w = q + (size_t)o * t->I; float a = 0.f;
                for (int i = 0; i < t->I; i++) a += xs[i] * (float)w[i]; ys[o] = a * t->sc[o]; }
        } else if (t->fmt == 0) {
            const float *w = (const float *)t->w;
            for (int o = 0; o < t->O; o++) { const float *wr = w + (size_t)o * t->I; float a = 0.f;
                for (int i = 0; i < t->I; i++) a += xs[i] * wr[i]; ys[o] = a; }
        } else return 0;
    }
    return 1;
}
static int fcc_norm(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    if (!fcc_ready() || !x || !y || !p) return 0;
    fake_chain_ops++;
    for (int g = 0; g < p->nseg; g++) {
        int row = g / p->per_row, j = g - row * p->per_row;
        const float *xb = x->d + p->x_off + row * p->x_row + j * p->x_seg;
        float *yb = y->d + p->y_off + row * p->y_row + j * p->y_seg;
        const float *wb = w ? w->d + p->w_off + (p->w_mod > 0 ? (j % p->w_mod) * p->D : 0) : NULL;
        float acc = 0.f, eps = fabsf(p->eps); for (int i = 0; i < p->D; i++) acc += xb[i] * xb[i];
        float r = (p->flags & 4) ? 1.f / sqrtf(acc + eps) : 1.f / sqrtf(acc / (float)p->D + eps);
        for (int i = 0; i < p->D; i++) {
            float wv = (p->flags & 2) ? 1.f : ((p->flags & 1) ? 1.f + wb[i] : wb[i]);
            yb[i] = xb[i] * r * wv * p->post;
        }
    }
    return 1;
}
static int fcc_rope(CcBuf *x, CcBuf *cs, const CcRope *p) {
    if (!fcc_ready() || !x || !cs || !p) return 0;
    fake_chain_ops++;
    for (int seg = 0; seg < p->nseg; seg++) {
        int row = seg / p->per_row, hh = seg - row * p->per_row;
        float *base = x->d + p->x_off + row * p->x_row + hh * p->x_seg;
        const float *cb = cs->d + p->cs_off + row * p->cs_row;
        for (int j = 0; j < p->half_; j++) {
            float c = cb[2 * j], s = cb[2 * j + 1], a = base[j], b = base[j + p->half_];
            base[j] = a * c - b * s; base[j + p->half_] = b * c + a * s;
        }
    }
    return 1;
}
static int fcc_attn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    if (!fcc_ready() || !q || !kc || !vc || !o || !p || (p->has_gate && !gate)) return 0;
    fake_chain_ops++;
    int rep = p->H / p->KVH;
    for (int s = 0; s < p->S; s++) for (int h = 0; h < p->H; h++) {
        int kvh = h / rep, kbase = kvh * p->cap;
        const float *qs = q->d + p->q_off + s * p->q_row + h * p->q_seg;
        int n = p->pos_base + s + 1, list = 0, lb = 0;
        if (p->sel_row > 0 && sel) { lb = p->sel_off + s * p->sel_row; int c = ((const int *)sel->d)[lb]; if (c >= 0) { n = c; list = 1; } }
        float m = -3.0e38f, l = 0.f, acc[256]; for (int d = 0; d < p->hd; d++) acc[d] = 0.f;
        for (int t0 = 0; t0 < n; t0 += 128) {
            int cnt = n - t0 < 128 ? n - t0 : 128; float sv[128], pe[128]; int pt[128];
            float mx = -3.0e38f;
            for (int i = 0; i < cnt; i++) {
                int t = list ? ((const int *)sel->d)[lb + 1 + t0 + i] : t0 + i;
                pt[i] = t;
                const float *kb = kc->d + p->k_off + (kbase + t) * p->hd;
                float a = 0.f; for (int d = 0; d < p->hd; d++) a += qs[d] * kb[d];
                sv[i] = a * p->scale; if (sv[i] > mx) mx = sv[i];
            }
            float mn = m > mx ? m : mx, sum = 0.f;
            for (int i = 0; i < cnt; i++) { pe[i] = expf(sv[i] - mn); sum += pe[i]; }
            float corr = expf(m - mn);
            l = l * corr + sum;
            for (int d = 0; d < p->hd; d++) acc[d] *= corr;
            for (int i = 0; i < cnt; i++) { const float *vb = vc->d + p->v_off + (kbase + pt[i]) * p->hd; for (int d = 0; d < p->hd; d++) acc[d] += pe[i] * vb[d]; }
            m = mn;
        }
        float inv = l > 0.f ? 1.f / l : 0.f;
        float *ob = o->d + p->o_off + s * p->o_row + h * p->hd;
        const float *gb = p->has_gate ? gate->d + p->g_off + s * p->g_row + h * p->g_seg : NULL;
        for (int d = 0; d < p->hd; d++) { float v = acc[d] * inv; if (gb) v *= 1.f / (1.f + expf(-gb[d])); ob[d] = v; }
    }
    return 1;
}
/* snap_n > 0: snap holds a table of snap_n addresses (here the host's), row s's copy at address s */
static float *fcc_snap_at(CcBuf *snap, int off, int s) { unsigned long long a; memcpy(&a, snap->d + off + 2 * s, 8); return (float *)(uintptr_t)a; }
static int fcc_dnconv(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p) {
    if (!fcc_ready() || !in || !w || !ring || !out || !p || ((p->snap_row >= 0 || p->snap_n > 0) && !snap)) return 0;
    fake_chain_ops++;
    if (p->snap_row >= 0 || p->snap_n > 0) fake_dn_snapshots++;
    int nh = p->CK - 1;
    for (int c = 0; c < p->CD; c++) {
        float hist[8] = {0};
        for (int k = 0; k < nh; k++) hist[k] = ring->d[p->ring_off + c * nh + k];
        const float *wb = w->d + p->w_off + c * p->CK; float wl = wb[p->CK - 1];
        for (int s = 0; s < p->S; s++) {
            const float *r = in->d + p->in_off + s * p->in_row;   /* order 2 (LFM3): B | C | x */
            float cur = p->order == 2 ? r[c] * r[c + 2 * p->CD] : r[c], acc;
            if (p->order != 1) { acc = 0.f; for (int k = 0; k < nh; k++) acc += wb[k] * hist[k]; acc += wl * cur; }
            else { acc = wl * cur; for (int k = 0; k < nh; k++) acc += wb[k] * hist[k]; }
            out->d[p->out_off + s * p->out_row + c] = p->order == 2 ? r[c + p->CD] * acc : acc / (1.f + expf(-acc));
            for (int k = 0; k + 1 < nh; k++) hist[k] = hist[k + 1];
            if (nh > 0) hist[nh - 1] = cur;
            if (s == p->snap_row) for (int k = 0; k < nh; k++) snap->d[p->snap_off + c * nh + k] = hist[k];
            if (s < p->snap_n) for (int k = 0; k < nh; k++) fcc_snap_at(snap, p->snap_off, s)[c * nh + k] = hist[k];
        }
        for (int k = 0; k < nh; k++) ring->d[p->ring_off + c * nh + k] = hist[k];
    }
    return 1;
}
static float fcc_softplus(float x) { if (x > 20.f) return x; float e = expf(x); return e < 1e-4f ? e - 0.5f * e * e : logf(1.f + e); }
static int fcc_dnrec(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p) {
    if (!fcc_ready() || !cv || !ab || !z || !st || !prm || !y || !p || ((p->snap_row >= 0 || p->snap_n > 0) && !snap) || KD > 256 || p->VD > 128) return 0;
    fake_chain_ops++;
    if (p->snap_row >= 0 || p->snap_n > 0) fake_dn_snapshots++;
    for (int h = 0; h < p->VH; h++) {
        int kh = h / (p->VH / p->KH);
        float *S = st->d + p->st_off + h * KD * p->VD;
        float alog = prm->d[p->prm_off + h], dtb = prm->d[p->prm_off + p->VH + h];
        const float *nw = prm->d + p->prm_off + 2 * p->VH;
        for (int s = 0; s < p->S; s++) {
            const float *cb = cv->d + p->cv_off + s * p->cv_row;
            float qn[256], kn[256], qa = 0.f, ka = 0.f;
            for (int k = 0; k < KD; k++) { qn[k] = cb[kh * KD + k]; kn[k] = cb[p->Ktot + kh * KD + k]; qa += qn[k] * qn[k]; ka += kn[k] * kn[k]; }
            float qsc = 1.f / sqrtf(qa + 1e-6f) * p->qscale, ksc = 1.f / sqrtf(ka + 1e-6f);
            for (int k = 0; k < KD; k++) { qn[k] *= qsc; kn[k] *= ksc; }
            float bv = ab->d[p->b_off + s * p->b_row + h], av = ab->d[p->a_off + s * p->a_row + h];
            float beta = 1.f / (1.f + expf(-bv)), decay = expf(-expf(alog) * fcc_softplus(av + dtb));
            float o[128], ms = 0.f;
            for (int v = 0; v < p->VD; v++) {
                float vin = cb[2 * p->Ktot + h * p->VD + v], kvs = 0.f;
                for (int k = 0; k < KD; k++) { S[k * p->VD + v] *= decay; kvs += kn[k] * S[k * p->VD + v]; }
                float delta = (vin - kvs) * beta;
                for (int k = 0; k < KD; k++) S[k * p->VD + v] += kn[k] * delta;
                float ov = 0.f; for (int k = 0; k < KD; k++) ov += qn[k] * S[k * p->VD + v];
                o[v] = ov; ms += ov * ov;
            }
            float r = 1.f / sqrtf(ms / (float)p->VD + p->eps);
            for (int v = 0; v < p->VD; v++) {
                float zv = z->d[p->z_off + s * p->z_row + h * p->VD + v];
                float g = (p->flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
                y->d[p->y_off + s * p->y_row + h * p->VD + v] = o[v] * r * nw[v] * g;
            }
            if (s == p->snap_row) memcpy(snap->d + p->snap_off + h * KD * p->VD, S, (size_t)KD * p->VD * sizeof(float));
            if (s < p->snap_n) memcpy(fcc_snap_at(snap, p->snap_off, s) + h * KD * p->VD, S, (size_t)KD * p->VD * sizeof(float));
        }
    }
    return 1;
}
static float fcc_sig(float x) { return 1.f / (1.f + expf(-x)); }
static int fcc_ew(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *p) {
    if (!fcc_ready() || !y || !p) return 0;
    fake_chain_ops++;
    float *Y = y->d; const float *A = a ? a->d : NULL, *B = b ? b->d : NULL, *Cc = c ? c->d : NULL, *E = e ? e->d : NULL;
    for (int i = 0; i < p->n; i++) {
        if (p->op == 0) Y[p->y_off + i] = A[p->a_off + i] + B[p->b_off + i];
        else if (p->op == 1) {
            int r = i / p->D, d = i - r * p->D;
            float t = (p->flags & 1) ? B[p->b_off + r * p->D + d] : 0.f;
            if (p->flags & 2) { float g = (p->flags & 4) ? fcc_sig(E[p->e_off + r * p->e_row]) : 1.f; t = t + g * Cc[p->c_off + r * p->D + d]; }
            Y[p->y_off + i] = (p->flags & 8) ? t : A[p->a_off + i] + t;
        } else if (p->op == 2) { float g = A[p->a_off + i]; Y[p->y_off + i] = (g / (1.f + expf(-g))) * B[p->b_off + i]; }
        else if (p->op == 3) { float v = A[p->a_off + i] / p->fc; Y[p->y_off + i] = v * fcc_sig(v); }
        else if (p->op == 4) { int r = i / p->D, d = i - r * p->D, W = p->C * p->D; float v = 0.f;
            for (int k = 0; k < p->C; k++) { int j = r * W + k * p->D + d; v += fcc_sig(A[p->a_off + j]) * B[p->b_off + j]; }
            Y[p->y_off + i] = v / p->fc; }
        else if (p->op == 5) Y[p->y_off + i] = 2.f * fcc_sig(A[p->a_off + i] / p->fc);
        else if (p->op == 6) { int W = p->C * p->D, r = i / W, rem = i - r * W, k = rem / p->D, d = rem - k * p->D;
            Y[p->y_off + i] += A[p->a_off + r * p->C + k] * B[p->b_off + r * p->D + d]; }
        else if (p->op == 7) Y[p->y_off + i] = A[p->a_off + i] * p->fc;
        else if (p->op == 8) Y[p->y_off + i] = A[p->a_off + i] + E[p->e_off + i % p->D] * B[p->b_off + i];
        else if (p->op == 12) Y[p->y_off + i] = A[p->a_off + i] * fcc_sig(B[p->b_off + i / p->D]);
        else if (p->op == 14) {
            int W = p->C * p->D, r = i / W, rem = i - r * W, k = rem / p->D, d = rem - k * p->D;
            float t = (p->flags & 1) ? B[p->b_off + r * p->D + d] : 0.f;
            if (p->flags & 2) { float g = (p->flags & 4) ? fcc_sig(E[p->e_off + r * p->e_row]) : 1.f; t = t + g * Cc[p->c_off + r * p->D + d]; }
            Y[p->y_off + i] += A[p->a_off + r * p->C + k] * t;
        }
        else return 0;
    }
    return 1;
}
static int fcc_qsa(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, const CcQsa *p) {
    if (!fcc_ready() || !src || !pk || !p || p->ID > 256) return 0;
    fake_chain_ops++;
    if (p->mode == 0) {
        if (!w || !cs) return 0;
        for (int bi = 0; bi < p->nb; bi++) {
            int b = p->b0 + bi; float pool[256], ss = 0.f;
            for (int d = 0; d < p->ID; d++) { float v = 0.f; for (int r = 0; r < p->R; r++) v += src->d[p->src_off + (b * p->R + r) * p->ID + d] / (float)p->R; pool[d] = v; ss += v * v; }
            float rr = 1.f / sqrtf(ss / (float)p->ID + p->eps);
            for (int d = 0; d < p->ID; d++) pool[d] = pool[d] * rr * (1.f + w->d[p->w_off + d]);
            int cb = bi * 2 * p->half_;
            for (int d = 0; d < p->ID; d++) {
                float v = pool[d];
                if (d < p->half_) { float c = cs->d[cb + 2 * d], sn = cs->d[cb + 2 * d + 1]; v = pool[d] * c - pool[d + p->half_] * sn; }
                else if (d < 2 * p->half_) { int j = d - p->half_; float c = cs->d[cb + 2 * j], sn = cs->d[cb + 2 * j + 1]; v = pool[d] * c + pool[j] * sn; }
                pk->d[p->pk_off + b * p->ID + d] = v;
            }
        }
        return 1;
    }
    if (p->mode != 1 || !sc || !sel) return 0;
    int *S = (int *)sel->d;
    for (int s = 0; s < p->S; s++) {
        int visible = p->pos_base + s + 1, blocks = visible / p->R, take = blocks < p->budget / p->R ? blocks : p->budget / p->R;
        int lb = s * p->sel_row;
        if (take >= blocks) { S[lb] = -1; continue; }
        int sb = s * 2 * p->nbmax, qb = p->q_off + s * p->q_row;
        for (int b = 0; b < blocks; b++) {
            float score = 0.f;
            for (int h = 0; h < p->IQ; h++) { float a = 0.f; for (int d = 0; d < p->ID; d++) a += src->d[qb + h * p->ID + d] * pk->d[p->pk_off + b * p->ID + d]; if (a > 0.f) score += a; }
            sc->d[sb + b] = score / sqrtf((float)p->ID);
        }
        for (int b = 0; b < blocks; b++) {
            float v = sc->d[sb + b]; int rank = 0;
            for (int b2 = 0; b2 < blocks; b2++) { float v2 = sc->d[sb + b2]; if (v2 > v || (v2 == v && b2 < b)) rank++; }
            sc->d[sb + p->nbmax + b] = rank < take ? 1.f : 0.f;
        }
        int n = 0;
        for (int b = 0; b < blocks; b++) if (sc->d[sb + p->nbmax + b] != 0.f) for (int r = 0; r < p->R; r++) S[lb + 1 + n++] = b * p->R + r;
        for (int t = blocks * p->R; t < visible; t++) S[lb + 1 + n++] = t;
        S[lb] = n;
    }
    return 1;
}
static int fcc_ple(CcBuf *keys, CcBuf *hyp, CcBuf *val, CcBuf *prm, CcBuf *gated, CcBuf *normv, CcBuf *conv, CcBuf *ring, const CcPle *p) {
    if (!fcc_ready() || !hyp || !gated || !normv || !p) return 0;
    fake_chain_ops++;
    int W = p->C * p->H;
    if (p->mode == 0) {
        if (!keys || !val || !prm) return 0;
        for (int g = 0; g < p->S * p->C; g++) {
            int s = g / p->C, k = g - s * p->C;
            int kb = p->keys_off + s * W + k * p->H, hb = p->hyp_off + s * W + k * p->H, vb = p->val_off + s * p->H;
            int wk = p->prm_off + k * p->H, wq = p->prm_off + W + k * p->H, wc = p->prm_off + 2 * W + k * p->H;
            float a = 0.f, b = 0.f;
            for (int d = 0; d < p->H; d++) { float u = keys->d[kb + d], v = hyp->d[hb + d]; a += u * u; b += v * v; }
            float rk = 1.f / sqrtf(a / (float)p->H + p->eps), rq = 1.f / sqrtf(b / (float)p->H + p->eps), dt = 0.f;
            for (int d = 0; d < p->H; d++) dt += (keys->d[kb + d] * rk * (1.f + prm->d[wk + d])) * (hyp->d[hb + d] * rq * (1.f + prm->d[wq + d]));
            float dot = dt / sqrtf((float)p->H);
            float shaped = (dot > 0.f ? 1.f : dot < 0.f ? -1.f : 0.f) * sqrtf(fmaxf(fabsf(dot), 1e-6f));
            float gt = fcc_sig(shaped), c3 = 0.f;
            for (int d = 0; d < p->H; d++) { float u = gt * val->d[vb + d]; gated->d[s * W + k * p->H + d] = u; c3 += u * u; }
            float rc = 1.f / sqrtf(c3 / (float)p->H + p->eps);
            for (int d = 0; d < p->H; d++) normv->d[s * W + k * p->H + d] = gated->d[s * W + k * p->H + d] * rc * (1.f + prm->d[wc + d]);
        }
        return 1;
    }
    if (p->mode != 1 || !conv || !ring || (p->CK - 1) * p->NG > 32) return 0;
    int SL = (p->CK - 1) * p->NG;
    for (int d = 0; d < W; d++) {
        float rg[32] = {0};
        for (int t = 0; t < SL; t++) rg[t] = ring->d[p->ring_off + d * SL + t];
        int cw = p->conv_off + d * p->CK; float wl = conv->d[cw + p->CK - 1];
        for (int s = 0; s < p->S; s++) {
            float nv = normv->d[s * W + d], a = wl * nv;
            for (int t = 0; t < p->CK - 1; t++) a += conv->d[cw + t] * rg[t * p->NG < 32 ? t * p->NG : 0];
            hyp->d[p->hyp_off + s * W + d] += gated->d[s * W + d] + a * fcc_sig(a);
            for (int t = 0; t + 1 < SL; t++) rg[t] = rg[t + 1];
            if (SL > 0) rg[SL - 1] = nv;
            if (s == p->snap_row) for (int t = 0; t < SL; t++) ring->d[p->snap_off + d * SL + t] = rg[t];
        }
        for (int t = 0; t < SL; t++) ring->d[p->ring_off + d * SL + t] = rg[t];
    }
    return 1;
}
static int fcc_route(CcBuf *logits, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p) {
    if (!fcc_ready() || !logits || !ids || !w || !p || p->E > CC_ROUTE_EMAX || p->K > CC_ROUTE_KMAX) return 0;
    fake_chain_ops++;
    float sc[CC_ROUTE_EMAX];
    for (int s = 0; s < p->S; s++) {
        const float *lr = logits->d + p->l_off + s * p->l_row;
        float m = -3.4e38f, sum = 0.f;
        for (int e = 0; e < p->E; e++) {
            float v = (lr[e] + (p->has_bias == 2 && bias ? bias->d[p->b_off + e] : 0.f)) / p->temp;
            sc[e] = v; if (v > m) m = v;
        }
        if (p->kind == 0) {
            double ds = 0;
            for (int e = 0; e < p->E; e++) { sc[e] = expf(sc[e] - m); ds += sc[e]; }
            for (int e = 0; e < p->E; e++) sc[e] = (float)(sc[e] / ds);
        } else for (int e = 0; e < p->E; e++) sc[e] = fcc_sig(sc[e]);
        int *ir = (int *)ids->d + p->i_off + s * p->i_row;
        float *wr = w->d + p->w_off + s * p->w_row;
        for (int k = 0; k < p->K; k++) {
            int be = -1; float bv = -3.4e38f;
            for (int e = 0; e < p->E; e++) {
                int used = 0; for (int j = 0; j < k; j++) used |= ir[j] == e;
                float pk = sc[e] + (p->has_bias == 1 && bias ? bias->d[p->b_off + e] : 0.f);
                if (!used && pk > bv) { bv = pk; be = e; }
            }
            ir[k] = be; sum += be >= 0 ? sc[be] : 0.f;
        }
        float div = sum + p->norm_eps; int nrm = (p->norm == 1 || (p->norm == 2 && p->K > 1)) && div > 0.f;
        for (int k = 0; k < p->K; k++) wr[k] = (ir[k] >= 0 ? (nrm ? sc[ir[k]] / div : sc[ir[k]]) : 0.f) * p->scale;
    }
    return 1;
}
static int fcc_moe(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    if (!fcc_ready() || !tab || !ids || !w || !hid || !y || !p || p->fmt != 1) return 0;
    fake_chain_ops++;
    const CcExpert *tb = (const CcExpert *)tab->d + p->t_off;
    const int *id = (const int *)ids->d;
    const int LS = p->lay_S > 0 ? p->lay_S : p->S;   /* hid's layout's rows (CcMoe.lay_S) */
    if (p->lay_s0 < 0 || p->lay_s0 > LS - p->S || ((p->parts & 1) && (LS != p->S || p->lay_s0))) return 0;
    float *hd = hid->d + (size_t)LS * p->K * p->I;
    if (p->parts & 1) {
        if (!x) return 0;
        for (int s = 0; s < p->S; s++) {
            const float *xr = x->d + p->x_off + s * p->x_row;
            for (int k = 0; k < p->K; k++) {
                int e = id[p->i_off + s * p->i_row + k];
                float *h = hid->d + ((size_t)s * p->K + k) * p->I, *dn = hd + ((size_t)s * p->K + k) * p->D;
                if (e < 0 || e >= p->E || !tb[e].g) { memset(dn, 0, (size_t)p->D * 4); continue; }
                const int8_t *gw = (const int8_t *)tb[e].g, *uw = (const int8_t *)tb[e].u, *dw = (const int8_t *)tb[e].d;
                for (int o = 0; o < p->I; o++) {
                    float ga = 0.f, ua = 0.f;
                    for (int i = 0; i < p->D; i++) { ga += xr[i] * gw[(size_t)o * p->D + i]; ua += xr[i] * uw[(size_t)o * p->D + i]; }
                    ga *= tb[e].gs[o]; ua *= tb[e].us[o]; h[o] = ga * fcc_sig(ga) * ua;
                }
                for (int o = 0; o < p->D; o++) {
                    float a = 0.f; for (int i = 0; i < p->I; i++) a += h[i] * dw[(size_t)o * p->I + i];
                    dn[o] = a * tb[e].ds[o];
                }
            }
        }
    }
    if (p->parts & 2) {
        for (int s = 0; s < p->S; s++) {
            float *yr = y->d + p->y_off + s * p->y_row;
            if (p->h_off >= 0 && hy) memcpy(yr, hy->d + p->h_off + s * p->D, (size_t)p->D * 4);
            else memset(yr, 0, (size_t)p->D * 4);
            for (int k = 0; k < p->K; k++) {
                int e = id[p->i_off + s * p->i_row + k];
                if (e < 0 || e >= p->E || !tb[e].g) continue;
                float wk = w->d[p->w_off + s * p->w_row + k];
                const float *dn = hd + ((size_t)(p->lay_s0 + s) * p->K + k) * p->D;
                for (int d = 0; d < p->D; d++) yr[d] += wk * dn[d];
            }
        }
    }
    return 1;
}
static int fcc_signal(CcBuf *flag, size_t word, unsigned v) {
    if (!fcc_ready() || !flag || (word + 1) * 4 > flag->bytes) return 0;
    ((unsigned *)flag->d)[word] = v; fake_chain_ops++; return 1;
}
static int (*fake_wait_hook)(unsigned v);   /* the host's answer, where a device would wait for it */
static int fcc_wait_host(CcBuf *flag, size_t word, unsigned v) {
    if (!fcc_ready() || !flag || (word + 1) * 4 > flag->bytes) return 0;
    if (fake_wait_hook && !fake_wait_hook(v)) return 0;
    fake_chain_ops++; return 1;
}
static int fcc_tensor_dev(const ColiCudaTensor *t, const void **w, const float **sc, int *gs) {
    if (!t || !t->w || !t->sc) return 0;
    *w = t->w; *sc = t->sc; if (gs) *gs = t->gs; return 1;
}
static int fcc_pick(CcBuf *logits, CcBuf *out, int n) {
    if (!fcc_ready() || !logits || !out || n < 1 || (size_t)n * 4 > logits->bytes || out->bytes < 8) return 0;
    fake_chain_ops++;
    const float *lg = logits->d;
    int best = 0;
    for (int i = 1; i < n; i++) if (lg[i] > lg[best]) best = i;
    float z = 0.f, mx = lg[best];
    for (int i = 0; i < n; i++) if (lg[i] - mx > -20.f) z += expf(lg[i] - mx);
    ((int *)out->d)[0] = best;
    out->d[1] = z > 0.f ? 1.f / z : 0.f;
    return 1;
}
static int fake_pick_rows;   /* rows pick_rows answered */
static int fcc_pick_rows(CcBuf *logits, size_t off, CcBuf *out, int n, int rows) {
    if (!fcc_ready() || !logits || !out || n < 1 || rows < 1 || (off + (size_t)rows * n) * 4 > logits->bytes ||
        out->bytes < (size_t)rows * 8) return 0;
    fake_chain_ops++;
    for (int r = 0; r < rows; r++) {
        const float *lg = logits->d + off + (size_t)r * n;
        int best = 0;
        for (int i = 1; i < n; i++) if (lg[i] > lg[best]) best = i;
        float z = 0.f, mx = lg[best];
        for (int i = 0; i < n; i++) if (lg[i] - mx > -20.f) z += expf(lg[i] - mx);
        ((int *)out->d)[2 * r] = best;
        out->d[2 * r + 1] = z > 0.f ? 1.f / z : 0.f;
    }
    fake_pick_rows += rows;
    return 1;
}
static int fcc_matmul_rows(ColiCudaTensor *t, CcBuf *ids, CcBuf *x, CcBuf *y, int n) {
    if (!fcc_ready() || !t || !ids || !x || !y || n < 1 || !t->w || (t->fmt != 0 && t->fmt != 1)) return 0;
    if ((size_t)t->I * 4 > x->bytes || (size_t)n * 4 > ids->bytes || (size_t)n * 4 > y->bytes) return 0;
    fake_chain_ops++;
    const int *id = (const int *)ids->d;
    for (int j = 0; j < n; j++) {
        int o = id[j];
        if (o < 0 || o >= t->O) { y->d[j] = -INFINITY; continue; }
        float a = 0.f;
        if (t->fmt == 1 && t->sc) {
            const int8_t *w = (const int8_t *)t->w + (size_t)o * t->I;
            for (int i = 0; i < t->I; i++) a += x->d[i] * (float)w[i];
            y->d[j] = a * t->sc[o];
        } else if (t->fmt == 0) {
            const float *w = (const float *)t->w + (size_t)o * t->I;
            for (int i = 0; i < t->I; i++) a += x->d[i] * w[i];
            y->d[j] = a;
        } else return 0;
    }
    return 1;
}
/* the backend's ew_norm: its layout checks, then ew and norm (one op, as one launch) */
static int fake_ew_norms;
static int fcc_ew_norm(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *pn) {
    if (!pe || !pn || pn->per_row != 1 || pn->x_off != pe->y_off || pn->x_row != pn->D || pe->D != pn->D ||
        pe->n != pn->nseg * pn->D || (pn->flags & CC_NORM_PRESCALE) || (pe->op != CC_EW_ADD && pe->op != CC_EW_COMBINE)) return 0;
    int ok = fcc_ew(y, a, b, c, e, pe) && fcc_norm(y, w, yn, pn);
    if (ok && pe->op == CC_EW_ADD && (pe->flags & 4) && e && w) {
        const float *sg = w->d + pn->w_off + pn->D;
        for (int r = 0; r < pn->nseg; r++) {
            const float *yb = yn->d + pn->y_off + r * pn->y_row;
            float acc = 0.f;
            for (int i = 0; i < pn->D; i++) acc += yb[i] * sg[i];
            e->d[pe->e_off + r * pe->e_row] = acc;
        }
    }
    fake_chain_ops--; fake_ew_norms += ok;
    return ok;
}
static int fake_matmul_swiglus;
static int fcc_matmul_swiglu(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    if (!fcc_ready() || !tg || !tu || !x || !y || S < 1 || !tg->w || !tu->w) return 0;
    if (tg->fmt != tu->fmt || tg->I != tu->I || tg->O != tu->O) return 0;
    if ((xo + (size_t)S * tg->I) * 4 > x->bytes || (yo + (size_t)S * tg->O) * 4 > y->bytes) return 0;
    fake_chain_ops++; fake_matmul_swiglus++;
    if (y->kind != CC_DEV) fake_chain_host_stores++;
    for (int s = 0; s < S; s++) {
        const float *xs = x->d + xo + (size_t)s * tg->I; float *ys = y->d + yo + (size_t)s * tg->O;
        if (tg->fmt == 1 && tg->sc && tu->sc) {
            const int8_t *qg = (const int8_t *)tg->w, *qu = (const int8_t *)tu->w;
            for (int o = 0; o < tg->O; o++) {
                const int8_t *wg = qg + (size_t)o * tg->I, *wu = qu + (size_t)o * tg->I;
                float ag = 0.f, au = 0.f;
                for (int i = 0; i < tg->I; i++) { ag += xs[i] * (float)wg[i]; au += xs[i] * (float)wu[i]; }
                float g = ag * tg->sc[o], u = au * tu->sc[o];
                ys[o] = (g / (1.f + expf(-g))) * u;
            }
        } else if (tg->fmt == 0) {
            const float *wg0 = (const float *)tg->w, *wu0 = (const float *)tu->w;
            for (int o = 0; o < tg->O; o++) {
                const float *wg = wg0 + (size_t)o * tg->I, *wu = wu0 + (size_t)o * tg->I;
                float g = 0.f, u = 0.f;
                for (int i = 0; i < tg->I; i++) { g += xs[i] * wg[i]; u += xs[i] * wu[i]; }
                ys[o] = (g / (1.f + expf(-g))) * u;
            }
        } else return 0;
    }
    return 1;
}
static const void *fcc_dev_addr(const CcBuf *b) { return b ? b->d : NULL; }   /* the host's: the fake's ops read it */
static void fcc_stats(CcStats *st) { memset(st, 0, sizeof *st); st->frames = (unsigned long long)fake_chain_frames; st->ops = (unsigned long long)fake_chain_ops; st->dev_bytes = fake_chain_dev_bytes; }
static ColiCudaChainOps fake_chain_table = {
    CC_OPS_BASE_SIZE /* no routed experts in the frame by default: the engines' host step */, fcc_init, fcc_ready, fcc_lost, fcc_shutdown, fcc_device, fcc_device_now,
    fcc_buf, fcc_free, fcc_reserve, fcc_ptr, fcc_bytes, fcc_begin, fcc_submit, fcc_finish,
    fcc_copy, fcc_zero, fcc_copy_regions, fcc_write, fcc_read,
    fcc_matmul, fcc_norm, fcc_rope, fcc_attn, fcc_dnconv, fcc_dnrec, fcc_ew, fcc_stats,
    fcc_qsa, fcc_ple,
    fcc_route, fcc_moe, fcc_signal, fcc_wait_host, fcc_tensor_dev,   /* past CC_OPS_BASE_SIZE unless a test raises size */
    NULL, NULL, NULL, fcc_dev_addr, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,   /* fetch .. rope_f16 */
    fcc_pick, fcc_matmul_rows,
    NULL, NULL, NULL, NULL,                          /* kvh .. copy_regions_h */
    NULL, NULL, NULL, NULL, NULL, NULL, NULL,        /* the encoders' */
    NULL, NULL, NULL,                                /* lfm3, matmul_glu, addnorm */
    fcc_pick_rows,
    .ew_norm = fcc_ew_norm, .matmul_swiglu = fcc_matmul_swiglu, .select_qwen36_profile = fcc_select_qwen36_profile,
    .set_kernel_mask = fcc_set_kernel_mask,
    .probe_qwen36_profile = fcc_probe_qwen36_profile,
};
static int fake_chain_absent;   /* 1: a backend without the chain (an older DLL) */
const ColiCudaChainOps *coli_cuda_chain_ops(void) { return fake_chain_absent ? NULL : &fake_chain_table; }

#endif /* QWEN36_FAKE_CUDA_H */
