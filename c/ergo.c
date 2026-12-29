/* ergo.c -- Amazon Ergo (1.1T parameters, 55B active) on a machine that cannot
 * hold it.
 *
 * The released MXFP4 checkpoint (Amazon-FMR/Ergo) is read as it is, no
 * conversion step:
 *
 *   experts   MXFP4 g32, ONE tensor per projection a layer: up_proj U8
 *             [E, moe_inter, hidden/2] with up_proj_scale [E, moe_inter,
 *             hidden/32], down_proj [E, hidden, moe_inter/2] with its scale;
 *             rows are outputs, the low nibble the even input, one e8m0 byte
 *             per 32 inputs (checked against Ergo-bf16, tools/make_ergo_ref.py).
 *             An expert is four reads, 34 MiB on the release.
 *   dense     wqkv, wo, the layer-0 MLP and the head BF16; the router
 *             (gate_kernel) and the shared expert stored (in, out); the
 *             embedding, the norms and the residual gates F32. The embedding
 *             (8 GiB at F32) stays on disk, a row read a token.
 *
 * What makes Ergo Ergo, each mirroring transformers' modeling_ergo.py:
 *   attention   GQA, a fused [Q | K | V] projection, an RMSNorm per head on q
 *               and k; every 4th layer global with NO position embedding, the
 *               others a sliding window (512 keys, itself included) with RoPE
 *               on interleaved pairs (x[2i], x[2i+1]), angles in double
 *   sandwich    four RMSNorms a layer (before and after each branch) and a
 *               residual gate per channel: sig(w) * branch + sqrt(1 + sig(w))
 *               * exp(-softplus(w) / 2) * residual
 *   MLP         relu(x)^2, not gated: the dense layer 0, 256 routed experts
 *               (top 8) and a shared expert; each expert's output and the
 *               shared one through an RMSNorm of their own before the sum
 *   router      sigmoid scores, the bias picks but does not weigh, top-k
 *               renormalised and scaled by moe_routed_scaling_factor (sqrt 8)
 *
 * Held to transformers' code through tools/make_ergo_ref.py (the modeling file
 * pinned by SHA-256) on the tiny fixture of tools/make_ergo_tiny.py.
 */
#define _GNU_SOURCE
#define TOK_NFC   /* tok.h applies tokenizer.json's normalizer, as HF does */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdarg.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "cli_args.h"
#include "compat.h"
#include "coli_env.h"
#include "json.h"
#define ST_GGUF   /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"
#include "quant.h"
#include "ggml_quants.h"   /* a GGUF's blocks (gq_matmul, gq_dequant_row) */
#include "omp_tune.h"
#include "kv_prefix.h"
#include "park.h"          /* a short request keeps the conversation aside (COLI_PARK) */
#include "prompt_break.h"  /* a served prompt that a STOP or CANCEL stops between two blocks */
#include "pin_pool.h"
#include "tok.h"
#include "serve_codec.h"
#include <pthread.h>
#include <sched.h>
#ifdef COLI_CUDA
#include "backend_cuda.h"   /* the dense matrices and the expert tier on the card (COLI_CUDA=1) */
#endif
#ifdef COLI_VULKAN
#include "backend_vulkan.h" /* the dense matrices on the device (COLI_VULKAN=1) */
#endif
#if defined(COLI_CUDA) || defined(COLI_VULKAN)
#define ERGO_GPU 1
#endif
#include "serve_poll.h"
#include "stop_ids.h"
#include "route_trace.h"   /* the routing history (.coli_usage) */

#define ERGO_MAX_LAYERS 128
#define ERGO_MAX_TOPK 16

/* ------------------------------------------------------------------ utils ---- */

static double now_s(void) { return compat_now_s(); }
static double rss_gb(void) { return compat_rss_gb(); }

static void *xmalloc(size_t bytes, const char *what) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "[ergo] out of memory allocating %s (%zu bytes)\n", what, bytes); exit(1); }
    return p;
}
static void *xcalloc(size_t n, size_t size, const char *what) {
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) { fprintf(stderr, "[ergo] out of memory allocating %s\n", what); exit(1); }
    return p;
}
static int env_int(const char *name, int fallback) {
    const char *v = getenv(name);
    return (v && *v) ? atoi(v) : fallback;
}
/* ERGO_PROF=1: where a decode step's time goes, by piece (one-row forwards only), printed at the end */
enum { PF_EMBED, PF_NORM, PF_QKV, PF_QKNR, PF_ATT, PF_O, PF_GATE, PF_ROUTER, PF_ROUTE, PF_PREF, PF_EXPERTS,
       PF_SHARED, PF_COMBINE, PF_HEAD, PF_N };
static const char *const g_pf_names[PF_N] = {"embedding", "norms", "qkv", "q/k norms+rope", "attention core", "o",
    "residual gates", "router", "routing", "read-ahead", "routed experts", "shared expert", "combine", "head"};
static int g_prof = -1, g_prof_on;
static double g_pt[PF_N], g_pt_fw; static unsigned long long g_pc[PF_N], g_pc_fw;
#define PROF0 double _pt0 = g_prof_on ? now_s() : 0
#define PROF(k) do { if (g_prof_on) { double _t = now_s(); g_pt[k] += _t - _pt0; g_pc[k]++; _pt0 = _t; } } while (0)
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float relu2(float x) { return x > 0 ? x * x : 0.0f; }

/* ---------------------------------------------------------------- config ---- */

typedef struct {
    int vocab, hidden, n_layers, heads, kv_heads, head_dim;
    int dense_inter, moe_inter, shared_inter, n_experts, topk;
    int window, global_every;
    int global[ERGO_MAX_LAYERS];   /* 1: full attention, no RoPE; 0: sliding window with RoPE */
    int moe[ERGO_MAX_LAYERS];      /* 0: the dense MLP (the first num_dense_blocks layers) */
    float theta, eps, route_scale;
    float qk_scale;                /* global_attention_scale^0.5 on the global layers' q and k, 0 for none */
    int gates_folded;              /* "residual_gates": "folded" (a GGUF): the norm after a branch already times
                                    * sig(w), and the scale is the residual's gate itself */
    int max_positions;
    int *preload, npreload;        /* "expert_preload_order" (antirez's DwarfStar GGUF): layer * experts + expert,
                                    * the calibrated hottest first, read into the caches before the first request */
} Cfg;

static double jnum(jval *o, const char *key, double fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_NUM) ? v->num : fallback;
}
static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    if (size < 0 || size > (64l << 20)) { fclose(f); return NULL; }
    char *text = xmalloc((size_t)size + 1, path);
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { fclose(f); free(text); return NULL; }
    text[size] = 0; fclose(f);
    return text;
}
static void die_cfg(const char *what) {
    fprintf(stderr, "[ergo] config.json: %s -- refusing\n", what);
    exit(1);
}

static void load_cfg(Cfg *c, const char *dir) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    char *text = read_text(path);
    if (!text) { fprintf(stderr, "[ergo] cannot read %s\n", path); exit(1); }
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    if (!root) die_cfg("not JSON");
    jval *mt = json_get(root, "model_type");
    if (!mt || mt->t != J_STR || strcmp(mt->str, "ergo")) die_cfg("model_type is not ergo");
    memset(c, 0, sizeof(*c));
    c->vocab = (int)jnum(root, "vocab_size", 0);
    c->hidden = (int)jnum(root, "hidden_size", 0);
    c->n_layers = (int)jnum(root, "num_hidden_layers", 0);
    c->heads = (int)jnum(root, "num_attention_heads", 0);
    c->kv_heads = (int)jnum(root, "num_key_value_heads", 0);
    c->dense_inter = (int)jnum(root, "first_dense_intermediate_size", 0);
    c->moe_inter = (int)jnum(root, "moe_intermediate_size", 0);
    c->shared_inter = (int)jnum(root, "shared_intermediate_size", 0);
    c->n_experts = (int)jnum(root, "num_experts", 0);
    c->topk = (int)jnum(root, "num_experts_per_tok", 0);
    /* the released configs name the window local_attention_window (transformers maps it) */
    c->window = (int)jnum(root, "local_attention_window", jnum(root, "sliding_window", 512));
    c->global_every = (int)jnum(root, "global_attention_every_n_layers", 4);
    c->eps = (float)jnum(root, "rms_norm_eps", 1e-12);
    c->route_scale = (float)jnum(root, "moe_routed_scaling_factor", sqrt(8.0));
    c->max_positions = (int)jnum(root, "max_position_embeddings", 524288);
    /* the flat rope_theta describes the sliding layers; rope_parameters, when a config
     * carries them, per layer type */
    c->theta = (float)jnum(root, "rope_theta", 1000000.0);
    jval *rp = json_get(root, "rope_parameters");
    if (rp && rp->t == J_OBJ) {
        jval *sw = json_get(rp, "sliding_attention");
        if (sw && sw->t == J_OBJ) c->theta = (float)jnum(sw, "rope_theta", c->theta);
        else c->theta = (float)jnum(rp, "rope_theta", c->theta);
    }
    jval *rg = json_get(root, "residual_gates");
    c->gates_folded = rg && rg->t == J_STR && !strcmp(rg->str, "folded");
    jval *gs = json_get(root, "global_attention_scale");
    c->qk_scale = gs && gs->t == J_NUM && gs->num > 0 ? (float)sqrt(gs->num) : 0.0f;
    if (c->heads > 0) c->head_dim = c->hidden / c->heads;   /* modeling_ergo: hidden / heads */
    int hd_cfg = (int)jnum(root, "head_dim", c->head_dim);
    if (hd_cfg != c->head_dim) die_cfg("head_dim is not hidden_size / num_attention_heads");
    int dense_blocks = (int)jnum(root, "num_dense_blocks", 1);
    /* ERGO_LAYERS=N: only the first N layers, then the final norm and head. A checking
     * aid (the real weights against transformers on a truncated model), never an answer. */
    int keep = env_int("ERGO_LAYERS", 0);
    if (c->n_layers < 1 || c->n_layers > ERGO_MAX_LAYERS) die_cfg("num_hidden_layers out of range");
    if (c->global_every < 1) die_cfg("global_attention_every_n_layers out of range");
    jval *lt = json_get(root, "layer_types"), *mlt = json_get(root, "mlp_layer_types");
    for (int i = 0; i < c->n_layers; i++) {
        c->global[i] = (i + 1) % c->global_every == 0;
        c->moe[i] = i >= dense_blocks;
    }
    if (lt && lt->t == J_ARR) {
        if (lt->len != c->n_layers) die_cfg("layer_types must list every layer");
        for (int i = 0; i < c->n_layers; i++) {
            jval *v = lt->kids[i];
            if (!v || v->t != J_STR) die_cfg("layer_types holds a non-string");
            if (!strcmp(v->str, "full_attention")) c->global[i] = 1;
            else if (!strcmp(v->str, "sliding_attention")) c->global[i] = 0;
            else die_cfg("layer_types: unknown attention");
        }
    }
    if (mlt && mlt->t == J_ARR) {
        if (mlt->len != c->n_layers) die_cfg("mlp_layer_types must list every layer");
        for (int i = 0; i < c->n_layers; i++) {
            jval *v = mlt->kids[i];
            if (!v || v->t != J_STR) die_cfg("mlp_layer_types holds a non-string");
            if (!strcmp(v->str, "dense")) c->moe[i] = 0;
            else if (!strcmp(v->str, "sparse")) c->moe[i] = 1;
            else die_cfg("mlp_layer_types: unknown MLP");
        }
    }
    if (keep > 0 && keep < c->n_layers) {
        fprintf(stderr, "[ergo] ERGO_LAYERS=%d: a truncated model for checking, not for answers\n", keep);
        c->n_layers = keep;
    }
    /* Everything below sizes a buffer or indexes one: refuse a config that would make
     * any of it overflow or divide by zero, before reading a byte. */
    if (c->vocab < 2 || c->vocab > (1 << 22)) die_cfg("vocab_size out of range");
    if (c->hidden < 32 || c->hidden > 65536 || c->hidden % 32) die_cfg("hidden_size must be a positive multiple of 32");
    if (c->heads < 1 || c->kv_heads < 1 || c->heads % c->kv_heads || c->heads > 1024) die_cfg("attention heads must be a multiple of kv heads");
    if (c->heads / c->kv_heads > 64) die_cfg("more than 64 query heads a KV head");
    if (c->head_dim < 2 || c->head_dim % 2 || c->head_dim * c->heads != c->hidden) die_cfg("head dim out of range");
    int any_moe = 0, any_dense = 0, any_swa = 0;
    for (int i = 0; i < c->n_layers; i++) { any_moe |= c->moe[i]; any_dense |= !c->moe[i]; any_swa |= !c->global[i]; }
    if (any_moe) {
        if (c->moe_inter < 32 || c->moe_inter % 32 || c->moe_inter > 65536) die_cfg("moe_intermediate_size must be a positive multiple of 32");
        if (c->n_experts < 1 || c->n_experts > 4096) die_cfg("num_experts out of range");
        if (c->topk < 1 || c->topk > ERGO_MAX_TOPK || c->topk > c->n_experts) die_cfg("num_experts_per_tok out of range");
        if (c->shared_inter < 1 || c->shared_inter > (1 << 20)) die_cfg("shared_intermediate_size out of range");
    }
    if (any_dense && (c->dense_inter < 1 || c->dense_inter > (1 << 20))) die_cfg("first_dense_intermediate_size out of range");
    if (any_swa && (c->window < 1 || c->window > (1 << 20))) die_cfg("the sliding window out of range");
    if (!(c->eps > 0) || !(c->eps < 1)) die_cfg("rms_norm_eps out of range");
    if (!(c->theta > 0)) die_cfg("rope_theta out of range");
    if (c->max_positions < 1) c->max_positions = 524288;
    jval *po = json_get(root, "expert_preload_order");
    if (po && po->t == J_ARR && po->len > 0 && any_moe) {
        c->preload = xmalloc((size_t)po->len * sizeof(int), "expert preload order");
        for (int i = 0; i < po->len; i++) {
            jval *v = po->kids[i];
            int id = v && v->t == J_NUM ? (int)v->num : -1;
            if (id >= 0 && id < c->n_layers * c->n_experts && c->moe[id / c->n_experts]) c->preload[c->npreload++] = id;
        }
    }
    json_free(root); free(arena); free(text);
}

/* ----------------------------------------------------------- dense weights ---- */

/* A dense matrix [O, I]: the checkpoint's BF16 (ERGO_DENSE_BITS=0), int8 per row (8,
 * the default: Ergo's dense part is 37 GiB at BF16), or f32 (32, the oracle's). */
enum { DW_F32 = 0, DW_BF16 = 1, DW_I8 = 3, DW_GQ = 4 };
typedef struct {
    int fmt, O, I, gqt;   /* gqt: a GGUF's ggml type (DW_GQ), its blocks as the file has them */
    void *w;     /* f32 / bf16 / int8; NULL once the card holds the only copy (dense_to_gpu) */
    float *s;    /* I8: [O] */
    void *gt;    /* its copy on the card (a ColiCudaTensor or a ColiVkTensor, g_gpu says which), NULL on the CPU */
    int gfmt;    /* the card copy's format (dw_gpu_fmt's, or Q8_0 blocks for int8 rows on CUDA) */
} DW;
static int g_dense_bits = 8;
#ifdef ERGO_GPU
static int g_gpu;           /* where dense_to_gpu put the dense matrices: 0 the CPU, 1 CUDA, 2 Vulkan */
#endif
#ifdef COLI_CUDA
static int g_cu_dev = -1;   /* the CUDA card (COLI_CUDA=1), -1 for none */
static int g_cu_dev2 = -1;   /* COLI_GPUS' second card: routed experts only (-1: none) */
#endif

/* q.k a key (attention): the same sum for a row whatever block it is in; AVX2 in four lanes (the
 * scalar loop did not vectorize, its sum has an order: 801 prompt tokens' attention took 59 s) */
static inline float dotf(const float *a, const float *b, int n) {
    int i = 0; float s = 0;
#ifdef __AVX2__
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
#endif
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void matmul_bf16(float *y, const float *x, const uint16_t *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float a = 0; int i = 0;
#ifdef __AVX2__
            __m256 acc = _mm256_setzero_ps();
            for (; i + 8 <= I; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(xs + i), bf16_decode8(w + i), acc);
            a = hsum256(acc);
#endif
            for (; i < I; i++) a += xs[i] * bf16_to_f32(w[i]);
            y[(int64_t)s * O + o] = a;
        }
    }
}

#ifdef ERGO_GPU
/* The card's calls, whichever backend dense_to_gpu opened. */
static const char *gpu_name(void) { return g_gpu == 1 ? "CUDA" : "Vulkan"; }
/* a dense matrix's format there: int8 rows with a scale each (1), bf16 (CUDA 9, Vulkan 11), f32
 * (CUDA 0, Vulkan 10), a GGUF's blocks (100 + its type: CUDA's per-matrix kernels; Vulkan has none
 * outside its expert batch and chain); -1 for none */
static int dw_gpu_fmt(const DW *d) {
    switch (d->fmt) {
    case DW_I8: return 1;
    case DW_BF16: return g_gpu == 1 ? 9 : 11;
    case DW_F32: return g_gpu == 1 ? 0 : 10;
#ifdef COLI_CUDA
    case DW_GQ: return g_gpu == 1 && coli_cuda_block_elems(100 + d->gqt) > 0 && d->I % 32 == 0 ? 100 + d->gqt : -1;
#endif
    }
    return -1;
}
static int gpu_upload(void **t, const void *w, const float *s, int fmt, int I, int O) {
#ifdef COLI_CUDA
    if (g_gpu == 1) { ColiCudaTensor *c = NULL; if (!coli_cuda_tensor_upload_g(&c, w, s, fmt, I, O, g_cu_dev, 0)) return 0; *t = c; return 1; }
#endif
#ifdef COLI_VULKAN
    if (g_gpu == 2) { ColiVkTensor *v = NULL; if (!coli_vk_tensor_ensure(&v, w, s, fmt, I, O, 0)) return 0; *t = v; return 1; }
#endif
    return 0;
}
static int gpu_matmul(void *t, float *y, const float *x, const void *w, const float *s, int fmt, int S, int I, int O) {
#ifdef COLI_CUDA
    if (g_gpu == 1) { ColiCudaTensor *c = (ColiCudaTensor *)t; return coli_cuda_matmul(&c, y, x, w, s, fmt, S, I, O, g_cu_dev, 0); }
#endif
#ifdef COLI_VULKAN
    if (g_gpu == 2) { ColiVkTensor *v = (ColiVkTensor *)t; return coli_vk_matmul(&v, y, x, w, s, fmt, S, I, O, 0); }
#endif
    return 0;
}
static size_t gpu_free_bytes(void) {
#ifdef COLI_CUDA
    if (g_gpu == 1) { size_t fb = 0, tb = 0; coli_cuda_mem_info(g_cu_dev, &fb, &tb); return fb; }
#endif
#ifdef COLI_VULKAN
    if (g_gpu == 2) return coli_vk_free_bytes();
#endif
    return 0;
}
#endif
#ifdef COLI_CUDA
/* f32 to f16, round to nearest even (a Q8_0 block's scale) */
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u; int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0));
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {   /* subnormal or zero */
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(sign | h);
}
/* int8 rows with a scale each as Q8_0 blocks: the same codes, the row's scale in each block of 32.
 * CUDA's per-matrix int8 kernel runs a block per (output row, input row), so a prompt block of 512
 * rows read each matrix 512 times; its block formats have a tiled GEMM (bd_tensor_gemm) */
static uint8_t *i8_rows_q8_0(const DW *d, size_t *bytes) {
    if (d->fmt != DW_I8 || d->I % 32 || !d->w || !d->s) return NULL;
    const int nb = d->I / 32;
    const size_t rb = (size_t)nb * 34;
    uint8_t *q = (uint8_t *)malloc(rb * (size_t)d->O);
    if (!q) return NULL;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < d->O; o++) {
        const uint16_t h = f32_to_f16(d->s[o]);
        const int8_t *src = (const int8_t *)d->w + (size_t)o * d->I;
        uint8_t *dst = q + (size_t)o * rb;
        for (int b = 0; b < nb; b++) { memcpy(dst + (size_t)b * 34, &h, 2); memcpy(dst + (size_t)b * 34 + 2, src + (size_t)b * 32, 32); }
    }
    *bytes = rb * (size_t)d->O;
    return q;
}
#endif
static void dw_matmul(float *y, const float *x, int S, const DW *d) {
#ifdef ERGO_GPU
    if (d->gt) {
        if (gpu_matmul(d->gt, y, x, d->w, d->s, d->gfmt, S, d->I, d->O)) return;
        if (!d->w) {   /* the card held the only copy */
            fprintf(stderr, "[ergo] %s: a dense matmul failed on the card and its host copy was dropped -- stopping\n", gpu_name());
            exit(1);
        }
    }
#endif
    switch (d->fmt) {
    case DW_F32:  matmul(y, x, (const float *)d->w, S, d->I, d->O); break;
    case DW_BF16: matmul_bf16(y, x, (const uint16_t *)d->w, S, d->I, d->O); break;
    case DW_I8:   matmul_q(y, x, (const int8_t *)d->w, d->s, S, d->I, d->O); break;
    case DW_GQ:
        if (gq_matmul(y, x, (const uint8_t *)d->w, d->gqt, S, d->I, d->O) < 0) {
            fprintf(stderr, "[ergo] a %s matrix has no CPU form here\n", gq_type_name(d->gqt)); exit(1);
        }
        break;
    }
}

static st_tensor *need(shards *S, const char *name, int dtype, int rank, const int64_t *shape) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    int64_t numel = 1;
    int ok = t->dtype == dtype && t->rank == rank;
    for (int k = 0; k < rank; k++) { numel *= shape[k]; ok &= ok && t->shape[k] == shape[k]; }
    if (!ok || t->nbytes != numel * st_dtype_esz(dtype)) {
        fprintf(stderr, "[ergo] %s: %s rank %d, %lld bytes, expected %s [", name, st_dtype_name(t->dtype), t->rank,
                (long long)t->nbytes, st_dtype_name(dtype));
        for (int k = 0; k < rank; k++) fprintf(stderr, "%s%lld", k ? ", " : "", (long long)shape[k]);
        fprintf(stderr, "] -- refusing (untrusted container)\n");
        exit(1);
    }
    return t;
}

/* an F32 vector (the norms, the gates' scales, the bias) */
static float *load_vec(shards *S, const char *name, int n) {
    int64_t sh[1] = {n};
    need(S, name, 2, 1, sh);
    float *out = xmalloc((size_t)n * sizeof(float), name);
    st_read_f32(S, name, out, 1);
    return out;
}

/* f32 rows [O, I] into the configured dense form; takes ownership */
static void dw_from_f32(DW *d, float *w, int O, int I) {
    d->O = O; d->I = I;
    if (g_dense_bits == 8) {
        d->fmt = DW_I8;
        d->w = xmalloc((size_t)O * I, "int8 weights");
        d->s = xmalloc((size_t)O * sizeof(float), "int8 scales");
        quantize_rows(w, (int8_t *)d->w, d->s, O, I, 8);
        free(w);
    } else { d->fmt = DW_F32; d->w = w; d->s = NULL; }
}

/* A BF16 matrix [O, I]; `transposed`: stored (in, out), [I, O], as the release keeps the
 * router and the shared expert (transformers' conversion transposes them back) */
static void dw_load_bf16(DW *d, shards *S, const char *name, int O, int I, int transposed) {
    st_tensor *t0 = st_find(S, name);
    if (t0 && st_is_ggml(t0->dtype) && !transposed) {   /* a GGUF's blocks, kept as the file has them */
        const int gt = st_ggml_type(t0->dtype);
        const int64_t rb = gq_row_bytes(gt, I);
        if (rb <= 0 || t0->rank != 2 || t0->shape[0] != O || t0->shape[1] != I || t0->nbytes != rb * O) {
            fprintf(stderr, "[ergo] %s: %s %lld bytes, expected [%d, %d] -- refusing (untrusted container)\n",
                    name, gq_type_name(gt), (long long)t0->nbytes, O, I);
            exit(1);
        }
        d->fmt = DW_GQ; d->gqt = gt; d->O = O; d->I = I; d->s = NULL;
        d->w = xmalloc((size_t)t0->nbytes, name);
        st_read_raw_cap(S, name, d->w, t0->nbytes, 1);
        return;
    }
    if (t0 && t0->dtype == 2 && !transposed) {   /* F32 (a GGUF's float matrices): into the configured form */
        int64_t shf[2] = {O, I};
        need(S, name, 2, 2, shf);
        float *w = xmalloc((size_t)O * I * sizeof(float), name);
        st_read_f32(S, name, w, 1);
        if (g_dense_bits == 0) { d->fmt = DW_F32; d->O = O; d->I = I; d->w = w; d->s = NULL; return; }
        dw_from_f32(d, w, O, I);
        return;
    }
    int64_t sh[2] = {transposed ? I : O, transposed ? O : I};
    st_tensor *t = need(S, name, 0, 2, sh);
    uint16_t *raw = xmalloc((size_t)t->nbytes, name);
    st_read_raw_cap(S, name, raw, t->nbytes, 1);
    if (transposed) {
        uint16_t *tr = xmalloc((size_t)t->nbytes, name);
        #pragma omp parallel for schedule(static)
        for (int64_t o = 0; o < O; o++)
            for (int64_t i = 0; i < I; i++) tr[o * I + i] = raw[i * O + o];
        free(raw); raw = tr;
    }
    if (g_dense_bits == 0) { d->fmt = DW_BF16; d->O = O; d->I = I; d->w = raw; d->s = NULL; return; }
    float *w = xmalloc((size_t)O * I * sizeof(float), name);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)O * I; i++) w[i] = bf16_to_f32(raw[i]);
    free(raw);
    dw_from_f32(d, w, O, I);
}

/* ------------------------------------------------------------------ model ---- */

typedef struct { int eid; uint64_t used; uint8_t *buf; const uint8_t *part[4]; int pinned; int loading, pf; float heat; int last; } Slot;   /* pf: read ahead, not routed yet */   /* part: each matrix's bytes in buf;
                                                                                                    * pinned: buf page-locked for the card's copies */
typedef struct { Slot *s; int n, cap; int *by_expert; int step; } LCache;   /* step: the layer's lookups so far (the heat's clock) */
typedef struct { int fd[4]; int64_t off[4]; } ERef;   /* up codes, up scales, down codes, down scales;
                                                         * a GGUF's: up blocks, down blocks in [0], [1] */

typedef struct {
    float *ln_in, *ln_post_attn, *ln_ffn, *ln_post_ffn;
    float *ga_branch, *ga_resid, *gf_branch, *gf_resid;   /* the residual gates, per channel */
    float *qn, *kn;               /* [head_dim] */
    DW qkv, o;
    DW up, down;                  /* the dense MLP */
    float *router, *bias;         /* [E, H], [E] */
    DW rdw;                       /* the router as a dense f32 matrix, for the card (its rows are router's) */
    float *enorm;                 /* [E, H]: each expert's output norm */
    DW sup, sdown;                /* the shared expert */
    float *snorm;
    /* KV: a global layer [ctx][kvh][hd]; a sliding one a ring of `window` rows */
    float *K, *V;
    int *ring_pos;
    int rows;
} Layer;

typedef struct {
    Cfg c;
    shards S;
    Layer L[ERGO_MAX_LAYERS];
    int embed_fd; int64_t embed_off;   /* [V, H] on disk, a row read a token: F32, or a GGUF's blocks */
    int embed_gqt; int64_t embed_rb;   /* the blocks' ggml type and row bytes; -1 for F32 */
    int gx;                            /* the routed experts are a GGUF's ggml blocks, any type per layer:
                                        * gx_t / gx_len [layer][2] up, down; a slot [up | down] */
    int *gx_t; int64_t *gx_len;
    DW head;
    float *norm;
    ERef *eref;
    int64_t part[4], e_bytes;
    LCache cache[ERGO_MAX_LAYERS];
    int ctx, pos;
    kv_prefix kvp;
    uint64_t clock, hits, miss, bytes_read, forwards;
    uint64_t pf_issued, pf_used, pf_waits;   /* the next layer's experts read ahead (ERGO_PREFETCH) */
    uint8_t *arena; size_t arena_slot; int arena_pinned;   /* every RAM slot in one allocation, page-locked once for the card */
    int moe_rank[ERGO_MAX_LAYERS];                         /* a MoE layer's place among them (the arena's rows) */
    double t_pf_wait;
    double t_disk, t_expert, t_attn;
    int direct;                   /* ERGO_DIRECT (1): the experts read with O_DIRECT, past the page cache */
    uint8_t **ehit;               /* [layer][expert] routed this turn, for HITS */
} Model;

/* The release keeps a layer's experts as one tensor per projection: expert e's part k
 * is at e * part[k] in that tensor */
/* A GGUF's experts (st_gguf.h splits each layer's [E][rows][cols] tensor into one per expert):
 * every layer its own types, as published files mix them (IQ2_XXS beside IQ1_M) */
static void gx_table_init(Model *m) {
    Cfg *c = &m->c;
    const int H = c->hidden, MI = c->moe_inter, L = c->n_layers, E = c->n_experts;
    m->gx = 1;
    m->gx_t = xcalloc((size_t)2 * L, sizeof(int), "expert types");
    m->gx_len = xcalloc((size_t)2 * L, sizeof(int64_t), "expert sizes");
    m->eref = xcalloc((size_t)L * E, sizeof(ERef), "expert table");
    m->e_bytes = 0;
    static const char *part[2] = {"up", "down"};
    for (int li = 0; li < L; li++) {
        if (!c->moe[li]) continue;
        int64_t sum = 0; int dt[2];
        for (int k = 0; k < 2; k++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "layers.%d.feed_forward.experts.0.%s", li, part[k]);
            st_tensor *t = st_find(&m->S, nm);
            const int I = k ? MI : H, O = k ? H : MI, ty = t && st_is_ggml(t->dtype) ? st_ggml_type(t->dtype) : -1;
            const int64_t rb = ty >= 0 ? gq_row_bytes(ty, I) : -1;
            if (rb <= 0 || t->shape[0] != O || t->shape[1] != I) { fprintf(stderr, "[ergo] %s: not ggml blocks [%d, %d] -- refusing\n", nm, O, I); exit(1); }
            m->gx_t[2 * li + k] = ty; m->gx_len[2 * li + k] = rb * O; dt[k] = t->dtype; sum += rb * O;
        }
        if (sum > m->e_bytes) m->e_bytes = sum;
        for (int e = 0; e < E; e++) {
            ERef *er = &m->eref[(int64_t)li * E + e];
            for (int k = 0; k < 2; k++) {
                char nm[256];
                snprintf(nm, sizeof(nm), "layers.%d.feed_forward.experts.%d.%s", li, e, part[k]);
                st_tensor *t = st_find(&m->S, nm);
                if (!t || t->dtype != dt[k] || t->nbytes != m->gx_len[2 * li + k]) {
                    fprintf(stderr, "[ergo] %s: not the layer's first expert's %s blocks -- refusing\n", nm, gq_type_name(m->gx_t[2 * li + k]));
                    exit(1);
                }
                er->fd[k] = t->fd; er->off[k] = t->off;
                if (e == 0) st_no_readahead(&m->S, t->fd);
            }
        }
    }
    int first = -1;
    for (int li = 0; li < L && first < 0; li++) if (c->moe[li]) first = li;
    if (first >= 0)
        fprintf(stderr, "[ergo] GGUF experts: %s up, %s down from layer %d (each layer its own), read as the file has them\n",
                gq_type_name(m->gx_t[2 * first]), gq_type_name(m->gx_t[2 * first + 1]), first);
}

static void expert_table_init(Model *m) {
    Cfg *c = &m->c;
    const int64_t H = c->hidden, MI = c->moe_inter, E = c->n_experts;
    for (int li = 0; li < c->n_layers; li++) if (c->moe[li]) {
        char nm[256]; snprintf(nm, sizeof(nm), "layers.%d.feed_forward.experts.0.up", li);
        if (st_find(&m->S, nm)) { gx_table_init(m); return; }
        break;
    }
    m->part[0] = MI * (H / 2); m->part[1] = MI * (H / 32);
    m->part[2] = H * (MI / 2); m->part[3] = H * (MI / 32);
    m->e_bytes = m->part[0] + m->part[1] + m->part[2] + m->part[3];
    m->eref = xcalloc((size_t)c->n_layers * E, sizeof(ERef), "expert table");
    static const char *nm[4] = {"up_proj", "up_proj_scale", "down_proj", "down_proj_scale"};
    const int64_t shape[4][3] = {{E, MI, H / 2}, {E, MI, H / 32}, {E, H, MI / 2}, {E, H, MI / 32}};
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        for (int k = 0; k < 4; k++) {
            char name[256];
            snprintf(name, sizeof(name), "layers.%d.feed_forward.%s", li, nm[k]);
            st_tensor *t = need(&m->S, name, 3, 3, shape[k]);
            st_no_readahead(&m->S, t->fd);   /* four slices an expert: no readahead */
            for (int64_t e = 0; e < E; e++) {
                ERef *er = &m->eref[(int64_t)li * E + e];
                er->fd[k] = t->fd; er->off[k] = t->off + e * m->part[k];
            }
        }
    }
}

static size_t ergo_slot_bytes(const Model *m);
static void cache_init(Model *m, int cap) {
    Cfg *c = &m->c;
    if (cap < c->topk) cap = c->topk;
    if (cap > c->n_experts) cap = c->n_experts;
#if defined(COLI_CUDA) || defined(COLI_VULKAN)
    /* with the card: every slot in one allocation, page-locked once (CUDA: ERGO_CUDA_PIN) or imported once
     * a layer at a time (Vulkan's staged uploads: coli_vk_host_keep), so the card copies a streamed expert at
     * the bus's rate with no registration or import in the middle of a token */
    int arena = 0;
#ifdef COLI_CUDA
    arena |= g_gpu == 1 && env_int("ERGO_CUDA_PIN", 1);
#endif
#ifdef COLI_VULKAN
    arena |= g_gpu == 2 && env_int("ERGO_GPU_EXPERTS", 1) != 0 && coli_vk_staged();
#endif
    if (arena) {
        m->arena_slot = ergo_slot_bytes(m);
        int nmoe = 0;
        for (int li = 0; li < c->n_layers; li++) m->moe_rank[li] = c->moe[li] ? nmoe++ : -1;
        const size_t bytes = (size_t)nmoe * (size_t)cap * m->arena_slot;
        const double t0 = now_s();
        if (posix_memalign((void **)&m->arena, 4096, bytes) == 0) {
#ifdef COLI_CUDA
            if (g_gpu == 1) m->arena_pinned = coli_cuda_host_register(m->arena, bytes) ? 1 : -1;
#endif
#ifdef COLI_VULKAN
            int kept = 0;
            if (g_gpu == 2) {   /* as many layers as the driver takes (NVIDIA's stops short of 54 GB on 62 GB of RAM) */
                const size_t block = (size_t)cap * m->arena_slot;
                for (int r = 0; r < nmoe; r++) kept += coli_vk_host_keep(m->arena + (size_t)r * block, block);
                m->arena_pinned = kept == nmoe ? 1 : -1;
                if (kept && kept < nmoe)
                    fprintf(stderr, "[ergo] the experts' RAM slots: %d of %d layers' imported by the device once, the others "
                                    "imported at each copy\n", kept, nmoe);
            }
#endif
            fprintf(stderr, "[ergo] the experts' RAM slots: %.1f GB in one allocation, %s in %.1f s\n", bytes / 1e9,
                    m->arena_pinned > 0 ? (g_gpu == 1 ? "page-locked for the card" : "imported by the device once")
                                        : g_gpu == 1 ? "not page-locked (the card copies them slower)"
                                                     : "not all imported by the device", now_s() - t0);
        } else m->arena = NULL;
    }
#endif
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        LCache *lc = &m->cache[li];
        lc->cap = cap; lc->n = 0;
        lc->s = xcalloc((size_t)cap, sizeof(Slot), "expert slots");
        lc->by_expert = xmalloc((size_t)c->n_experts * sizeof(int), "expert index");
        for (int e = 0; e < c->n_experts; e++) lc->by_expert[e] = -1;
        for (int k = 0; k < cap; k++) lc->s[k].eid = -1;
    }
}

/* An expert into its slot, each matrix where part[] says: the release's four (up codes, up scales,
 * down codes, down scales), a GGUF's two (up, down). With ERGO_DIRECT (on) each is read with
 * O_DIRECT, its 4 KiB-aligned range into an aligned place of the slot and part[] past the
 * padding: the page cache keeps no second copy of what the slot holds (a 1.1T model's experts
 * through the page cache filled the RAM the cache was sized for twice). */
static int ergo_nparts(const Model *m) { return m->gx ? 2 : 4; }
static int64_t ergo_part_len(const Model *m, int li, int k) { return m->gx ? m->gx_len[2 * li + k] : m->part[k]; }
static size_t ergo_slot_bytes(const Model *m) {
    size_t b = 0;
    for (int k = 0; k < 4; k++) {
        int64_t mx = 0;
        if (m->gx) { for (int li = 0; li < m->c.n_layers && k < 2; li++) if (m->gx_len[2 * li + k] > mx) mx = m->gx_len[2 * li + k]; }
        else mx = m->part[k];
        b += ((size_t)mx + 2 * 4096 + 4095) & ~(size_t)4095;
    }
    return b;
}
static void expert_read(Model *m, int li, int eid, Slot *s) {
    LCache *lc = &m->cache[li];
    if (!s->buf && m->arena && lc->s && s >= lc->s && s < lc->s + lc->cap) {   /* a cache slot: its place in the arena */
        s->buf = m->arena + ((size_t)m->moe_rank[li] * (size_t)lc->cap + (size_t)(s - lc->s)) * m->arena_slot;
        s->pinned = m->arena_pinned;
    }
    if (!s->buf && posix_memalign((void **)&s->buf, 4096, ergo_slot_bytes(m))) {
        fprintf(stderr, "[ergo] out of memory for an expert slot\n"); exit(1);
    }
    const ERef *er = &m->eref[(int64_t)li * m->c.n_experts + eid];
    uint8_t *dst = s->buf;
    for (int k = 0; k < ergo_nparts(m); k++) {
        const int64_t n = ergo_part_len(m, li, k), off = er->off[k];
        const int dfd = m->direct ? st_direct_fd(&m->S, er->fd[k]) : -1;
        if (dfd >= 0) {
            const int64_t a0 = off & ~4095LL, pad = off - a0, want = pad + n;
            int64_t dlen = (want + 4095) & ~4095LL;
            struct stat sb;
            if (fstat(dfd, &sb) == 0 && a0 + dlen > sb.st_size) dlen = (sb.st_size - a0) & ~4095LL;
            if (dlen > 0) st_pread_full(dfd, dst, dlen, a0, "pread expert direct");
            if (dlen < want) st_pread_full(er->fd[k], dst + dlen, want - dlen, a0 + dlen, "pread expert tail");
            s->part[k] = dst + pad;
            dst += (want + 4095) & ~4095LL;
        } else {
            st_pread_full(er->fd[k], dst, n, off, "pread expert");
            s->part[k] = dst;
            dst += (n + 4095) & ~4095LL;
        }
    }
}

/* Which slot gives way (ERGO_EVICT): the least recently used (lru, the default), or the coldest (heat:
 * each use adds 1 to a slot's heat, which halves every ERGO_HEAT_HALF lookups of its layer, 32), so
 * an expert a conversation keeps coming back to outlives one it met once. Never a slot this lookup
 * uses or one still being read ahead. */
static int g_evict_heat = -1; static float g_heat_decay;
static inline float slot_heat(const LCache *lc, const Slot *s) {
    return s->heat * powf(g_heat_decay, (float)(lc->step - s->last));
}
static void evict_init(void) {
    if (g_evict_heat >= 0) return;
    const char *ev = getenv("ERGO_EVICT");
    const int half = env_int("ERGO_HEAT_HALF", 32);
    g_heat_decay = powf(0.5f, 1.0f / (float)(half > 0 ? half : 32));
    g_evict_heat = ev && !strcmp(ev, "heat");
}
static int slot_victim(const LCache *lc, uint64_t stamp) {
    evict_init();
    int best = -1; uint64_t oldest = UINT64_MAX; float coldest = INFINITY;
    for (int s = 0; s < lc->n; s++) {
        const Slot *x = &lc->s[s];
        if (x->used >= stamp || __atomic_load_n(&x->loading, __ATOMIC_ACQUIRE)) continue;
        if (g_evict_heat) { float h = slot_heat(lc, x); if (h < coldest || (h == coldest && x->used < oldest)) { coldest = h; oldest = x->used; best = s; } }
        else if (x->used < oldest) { oldest = x->used; best = s; }
    }
    return best;
}
static inline void slot_touch(LCache *lc, Slot *s) {
    s->heat = slot_heat(lc, s) + 1.0f; s->last = lc->step;
}

/* Make the experts want[0..n) of layer li resident (n <= cap), their slots in out.
 * Hits keep their slot; misses take the least recently used slots not in want, read
 * in parallel. */
static void experts_ensure(Model *m, int li, const int *want, int n, Slot **out) {
    LCache *lc = &m->cache[li];
    int miss_idx[4096], nmiss = 0;
    uint64_t stamp = ++m->clock;
    evict_init();
    lc->step++;
    for (int j = 0; j < n; j++) {
        int si = lc->by_expert[want[j]];
        if (si >= 0) {
            out[j] = &lc->s[si]; out[j]->used = stamp; m->hits++;
            slot_touch(lc, out[j]);
            if (__atomic_load_n(&out[j]->loading, __ATOMIC_ACQUIRE)) {   /* read ahead, still in flight */
                const double tw = now_s();
                while (__atomic_load_n(&out[j]->loading, __ATOMIC_ACQUIRE)) sched_yield();
                m->pf_waits++; m->t_pf_wait += now_s() - tw;
            }
            if (out[j]->pf) { out[j]->pf = 0; m->pf_used++; }
        }
        else { out[j] = NULL; miss_idx[nmiss++] = j; }
    }
    for (int k = 0; k < nmiss; k++) {
        int best = -1;
        if (lc->n < lc->cap) best = lc->n++;
        else best = slot_victim(lc, stamp);
        if (best < 0) {   /* every slot this step does not use was being read ahead: wait for one (it may have
                           * landed since slot_victim looked: then it is free, and taken as it is) */
            for (int s = 0; s < lc->n && best < 0; s++)
                if (lc->s[s].used < stamp) {
                    while (__atomic_load_n(&lc->s[s].loading, __ATOMIC_ACQUIRE)) sched_yield();
                    best = s;
                }
        }
        if (best < 0) { fprintf(stderr, "[ergo] expert cache smaller than one routing step\n"); exit(1); }
        Slot *s = &lc->s[best];
        if (s->eid >= 0) lc->by_expert[s->eid] = -1;
        s->pf = 0; s->heat = 0; s->last = lc->step; slot_touch(lc, s);
        s->eid = want[miss_idx[k]];
        s->used = stamp;
        lc->by_expert[s->eid] = best;
        out[miss_idx[k]] = s;
    }
    if (!nmiss) return;
    double t0 = now_s();
    int threads = env_int("ERGO_READ_THREADS", 8);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int k = 0; k < nmiss; k++) {
        Slot *s = out[miss_idx[k]];
        expert_read(m, li, s->eid, s);
    }
    m->miss += (uint64_t)nmiss;
    m->bytes_read += (uint64_t)nmiss * (uint64_t)m->e_bytes;
    m->t_disk += now_s() - t0;
}

/* The calibrated hottest experts (the config's expert_preload_order, antirez's DwarfStar GGUF) into
 * the caches before the first request, in its order, up to each layer's slots: the first tokens
 * find them there instead of reading them one routing step at a time. ERGO_PRELOAD=0: cold. */
static void experts_preload(Model *m) {
    Cfg *c = &m->c;
    if (!c->npreload || env_int("ERGO_PRELOAD", 1) == 0) return;
    const double t0 = now_s();
    typedef struct { int li; Slot *s; } Pre;
    Pre *todo = xmalloc((size_t)c->npreload * sizeof(Pre), "expert preload");
    int n = 0;
    for (int i = 0; i < c->npreload; i++) {
        const int li = c->preload[i] / c->n_experts, e = c->preload[i] % c->n_experts;
        LCache *lc = &m->cache[li];
        if (li >= c->n_layers || !c->moe[li] || !lc->s || lc->n >= lc->cap || lc->by_expert[e] >= 0) continue;
        Slot *s = &lc->s[lc->n];
        s->eid = e; s->used = 0; lc->by_expert[e] = lc->n++;
        todo[n].li = li; todo[n].s = s; n++;
    }
    int threads = env_int("ERGO_READ_THREADS", 8);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int k = 0; k < n; k++) expert_read(m, todo[k].li, todo[k].s->eid, todo[k].s);
    m->bytes_read += (uint64_t)n * (uint64_t)m->e_bytes;
    free(todo);
    const double dt = now_s() - t0;
    fprintf(stderr, "[ergo] preloaded %d experts of the GGUF's calibrated order (%d listed) in %.1f s, %.1f GB/s "
                    "(ERGO_PRELOAD=0: cold)\n", n, c->npreload, dt, dt > 0 ? (double)n * (double)m->e_bytes / dt / 1e9 : 0.0);
}

/* Read ahead (ERGO_PREFETCH, on): during a decode step, once a layer's attention is done, the
 * next MoE layer's router scores the residual (under that layer's FFN norm) and its likely
 * experts that are in neither the card's slots nor RAM start reading into that layer's cache, on
 * threads of their own, while this layer's experts compute; the next layer's lookup waits for one
 * still in flight. The next layer's real input differs by its attention, so some reads go unused
 * (the line at the end counts them): ERGO_PREFETCH_K experts a row (8). */
typedef struct { Model *m; int li; Slot *s; } PfJob;
static struct { pthread_mutex_t mu; pthread_cond_t cv; PfJob *q; int head, tail, cap, started; } g_pf = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, 0, 0, 0, 0};
static void *pf_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_pf.mu);
        while (g_pf.head == g_pf.tail) pthread_cond_wait(&g_pf.cv, &g_pf.mu);
        PfJob j = g_pf.q[g_pf.head % g_pf.cap]; g_pf.head++;
        pthread_mutex_unlock(&g_pf.mu);
        expert_read(j.m, j.li, j.s->eid, j.s);
        __atomic_store_n(&j.s->loading, 0, __ATOMIC_RELEASE);
    }
    return NULL;
}
static void pf_start(int threads) {
    g_pf.cap = 4096; g_pf.q = xmalloc((size_t)g_pf.cap * sizeof(PfJob), "read-ahead queue");
    for (int i = 0; i < threads; i++) { pthread_t t; if (pthread_create(&t, NULL, pf_worker, NULL) == 0) { pthread_detach(t); g_pf.started++; } }
}
static int g_pf_k = -1;
static const float *g_pf_h;   /* the residual of the layer being computed (layers_cpu) */
static const float *g_pf_lg;  /* or the next MoE layer's router logits over it, the CUDA chain's (ergo_cuchain.h) */
static int expert_on_card(int li, int e, int E);
#ifdef COLI_VULKAN
static int vt_has(int li, int e, int E);   /* ergo_vktier.h */
static void vt_init(Model *m);
static void vt_report(void);
#endif
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps);
static void prefetch_next(Model *m, int li, const float *h, const float *lg, int n) {
    Cfg *c = &m->c;
    if (g_pf_k < 0) {
        g_pf_k = env_int("ERGO_PREFETCH", 1) ? env_int("ERGO_PREFETCH_K", 8) : 0;
        if (g_pf_k > c->n_experts) g_pf_k = c->n_experts;
        if (g_pf_k > 0) pf_start(env_int("ERGO_PREFETCH_THREADS", 4));
    }
    if (g_pf_k <= 0 || !g_pf.started || n != 1) return;
    int nl = li + 1;
    while (nl < c->n_layers && !c->moe[nl]) nl++;
    if (nl >= c->n_layers) return;
    Layer *l = &m->L[nl];
    LCache *lc = &m->cache[nl];
    const int H = c->hidden, E = c->n_experts;
    float *xp = xmalloc((size_t)H * sizeof(float), "read-ahead row"), *sc = xmalloc((size_t)E * sizeof(float), "read-ahead scores");
    if (lg) memcpy(sc, lg, (size_t)E * sizeof(float));
    else { rmsnorm(xp, h, l->ln_ffn, H, c->eps); matmul(sc, xp, l->router, 1, H, E); }
    for (int e = 0; e < E; e++) sc[e] = sigmoidf(sc[e]) + l->bias[e];
    const uint64_t stamp = ++m->clock;
    const int most = g_pf_k < lc->cap / 2 ? g_pf_k : lc->cap / 2;   /* half the layer's slots at most */
    for (int k = 0; k < most; k++) {
        int best = -1; float bv = -INFINITY;
        for (int e = 0; e < E; e++) if (sc[e] > bv) { bv = sc[e]; best = e; }
        if (best < 0) break;
        sc[best] = -INFINITY;
        if (lc->by_expert[best] >= 0 || expert_on_card(nl, best, E)) continue;
        int slot = -1;
        if (lc->n < lc->cap) slot = lc->n++;
        else slot = slot_victim(lc, stamp);
        if (slot < 0) break;
        Slot *s = &lc->s[slot];
        if (s->eid >= 0) lc->by_expert[s->eid] = -1;
        s->eid = best; s->used = stamp; s->pf = 1; s->heat = 0.5f; s->last = lc->step; lc->by_expert[best] = slot;
        __atomic_store_n(&s->loading, 1, __ATOMIC_RELEASE);
        pthread_mutex_lock(&g_pf.mu);
        g_pf.q[g_pf.tail % g_pf.cap] = (PfJob){m, nl, s}; g_pf.tail++;
        pthread_cond_signal(&g_pf.cv);
        pthread_mutex_unlock(&g_pf.mu);
        m->pf_issued++;
        m->bytes_read += (uint64_t)m->e_bytes;
    }
    free(xp); free(sc);
}

#define ERGO_RING_SPARE 16   /* SPEC_KMAX + 1 */
static void kv_alloc(Model *m, int ctx) {
    Cfg *c = &m->c;
    m->ctx = ctx;
    const size_t kd = (size_t)c->kv_heads * c->head_dim;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        /* a sliding layer's ring: the window and ERGO_RING_SPARE rows past it, the most a speculative
         * verify writes and then gives back (spec_step), so none it overwrites is one the window reads */
        l->rows = c->global[li] ? ctx : (c->window + ERGO_RING_SPARE < ctx ? c->window + ERGO_RING_SPARE : ctx);
        free(l->K); free(l->V); free(l->ring_pos);
        l->K = xmalloc((size_t)l->rows * kd * sizeof(float), "K cache");
        l->V = xmalloc((size_t)l->rows * kd * sizeof(float), "V cache");
        l->ring_pos = xmalloc((size_t)l->rows * sizeof(int), "ring positions");
        for (int r = 0; r < l->rows; r++) l->ring_pos[r] = -1;
    }
    kv_prefix_alloc(&m->kvp, ctx);
}

/* The state from nothing. n >= 0: only the rows positions [0, n) reach (a short request beside a
 * parked conversation, park.h): a query reads the rows of its own positions, a window's by the
 * position its slot holds, so the conversation's further rows wait untouched. */
static void model_reset_rows(Model *m, int n) {
    for (int li = 0; li < m->c.n_layers; li++) {
        int r0 = n >= 0 && n < m->L[li].rows ? n : m->L[li].rows;
        for (int r = 0; r < r0; r++) m->L[li].ring_pos[r] = -1;
    }
    m->pos = 0;
    kv_prefix_clear(&m->kvp);
}

/* sig(w) on the branch and sqrt(1 + sig(w)) * exp(-softplus(w) / 2) on the residual,
 * as ErgoResidualGate computes them in float32 (softplus: torch's, linear past 20) */
static void residual_gate(shards *S, const char *name, int H, int folded, float **branch, float **resid) {
    float *w = load_vec(S, name, H);
    *branch = xmalloc((size_t)H * sizeof(float), name);
    *resid = xmalloc((size_t)H * sizeof(float), name);
    if (folded) {   /* a GGUF's: sig(w) already in the norm, the residual's gate as the tensor */
        for (int i = 0; i < H; i++) { (*branch)[i] = 1.0f; (*resid)[i] = w[i]; }
        free(w);
        return;
    }
    for (int i = 0; i < H; i++) {
        float b = sigmoidf(w[i]);
        float sp = w[i] > 20.0f ? w[i] : log1pf(expf(w[i]));
        (*branch)[i] = b;
        (*resid)[i] = sqrtf(1.0f + b) * expf(-0.5f * sp);
    }
    free(w);
}

/* COLI_CUDA=1 (COLI_GPUS picks the card), else COLI_VULKAN=1: the dense matrices on the card, each
 * layer's attention and shared expert first, then the dense layer's MLP and the head, while it keeps
 * ERGO_GPU_RESERVE_MB (1024) free for the calls' scratch; their host copies are dropped
 * (ERGO_GPU_HOST=1 keeps them), so the RAM they held goes to the experts' cache. Ergo's dense part is
 * about 21 GB at int8 with the head: the CPU read it from RAM at every token. The routed experts (on
 * CUDA, the expert tier's share), the router and the attention's softmax stay on the CPU. */
static void dense_to_gpu(Model *m) {
#ifdef ERGO_GPU
    const char *ce = getenv("COLI_CUDA"), *ve = getenv("COLI_VULKAN");
#ifdef COLI_CUDA
    if (ce && atoi(ce) != 0) {
        /* COLI_GPUS=a or a,b: the first card takes the dense part and the chain; a second one the
         * routed experts only (its residents and its ring, gt_init) */
        int devs[2] = {0, -1}, ndev = 1;
        const char *g = getenv("COLI_GPUS");
        if (g && *g) {
            devs[0] = atoi(g);
            const char *comma = strchr(g, ',');
            if (comma && comma[1]) { devs[1] = atoi(comma + 1); ndev = devs[1] != devs[0] ? 2 : 1; }
        }
        if (coli_cuda_init(devs, ndev)) {
            g_gpu = 1; g_cu_dev = coli_cuda_device_at(0);
            if (ndev > 1) g_cu_dev2 = coli_cuda_device_at(1);
        }
        else fprintf(stderr, "[ergo] COLI_CUDA=1 but CUDA did not start: the CPU runs everything\n");
    }
#endif
#ifdef COLI_VULKAN
    if (!g_gpu && ve && atoi(ve) != 0 && coli_vk_init_env("ergo")) g_gpu = 2;
#endif
    (void)ce; (void)ve;
    if (!g_gpu) return;
    Cfg *c = &m->c;
    DW *list[ERGO_MAX_LAYERS * 6 + 1]; int n = 0;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        list[n++] = &l->qkv; list[n++] = &l->o;
        if (c->moe[li]) { list[n++] = &l->sup; list[n++] = &l->sdown; }
    }
    for (int li = 0; li < c->n_layers; li++) if (!c->moe[li]) { list[n++] = &m->L[li].up; list[n++] = &m->L[li].down; }
    list[n++] = &m->head;
    const size_t reserve = (size_t)env_int("ERGO_GPU_RESERVE_MB", 1024) << 20;
    const int keep_host = env_int("ERGO_GPU_HOST", 0);
#ifdef COLI_CUDA
    const int q8 = env_int("ERGO_CUDA_Q8", 1);   /* int8 rows as Q8_0 blocks on CUDA (0: the int8 kernel) */
#endif
    size_t on = 0, all = 0, freed = 0; int placed = 0;
    const double t0 = now_s();
    for (int i = 0; i < n; i++) {
        DW *d = list[i];
        const int fmt = dw_gpu_fmt(d);
        const size_t bytes = d->fmt == DW_I8 ? (size_t)d->O * d->I + (size_t)d->O * sizeof(float)
                           : d->fmt == DW_BF16 ? (size_t)d->O * d->I * 2
                           : d->fmt == DW_F32 ? (size_t)d->O * d->I * 4 : (size_t)gq_row_bytes(d->gqt, d->I) * d->O;
        all += bytes;
        if (fmt < 0 || !d->w) continue;
#ifdef COLI_CUDA
        if (g_gpu == 1 && d->fmt == DW_I8 && q8) {   /* Q8_0 blocks: the prompt's rows through a tiled GEMM */
            size_t qb = 0;
            uint8_t *qr = gpu_free_bytes() >= reserve + bytes + bytes / 16 ? i8_rows_q8_0(d, &qb) : NULL;
            if (qr && gpu_upload(&d->gt, qr, NULL, 100 + GQ_Q8_0, d->I, d->O)) {
                free(qr); d->gfmt = 100 + GQ_Q8_0; placed++; on += qb;
                if (!keep_host) { free(d->w); d->w = NULL; free(d->s); d->s = NULL; freed += bytes; }
                continue;
            }
            free(qr); d->gt = NULL;
        }
#endif
        if (gpu_free_bytes() < reserve + bytes) continue;
        if (!gpu_upload(&d->gt, d->w, d->s, fmt, d->I, d->O)) { d->gt = NULL; continue; }
        d->gfmt = fmt;
        placed++; on += bytes;
        /* the scales went up with the rows: with the host copy dropped, a call passes none */
        if (!keep_host) { free(d->w); d->w = NULL; free(d->s); d->s = NULL; freed += bytes; }
    }
    /* the routers (f32, 8 MB a layer) after them: a prompt block's 512 rows scored on the CPU took
     * most of "the rest"; their host copies stay (the read-ahead scores one row on the CPU) */
    int routers = 0;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        if (!c->moe[li] || !l->router) continue;
        l->rdw = (DW){.fmt = DW_F32, .O = c->n_experts, .I = c->hidden, .w = l->router};
        const size_t bytes = (size_t)c->n_experts * c->hidden * sizeof(float);
        if (gpu_free_bytes() < reserve + bytes || !gpu_upload(&l->rdw.gt, l->router, NULL, dw_gpu_fmt(&l->rdw), c->hidden, c->n_experts)) {
            l->rdw.gt = NULL; continue;
        }
        l->rdw.gfmt = dw_gpu_fmt(&l->rdw);
        routers++; on += bytes;
    }
    fprintf(stderr, "[ergo] %s: %d of %d dense matrices on the card and %d routers (%.2f of %.2f GB) in %.1f s, %.2f GB of RAM "
                    "back (ERGO_GPU_HOST=1 keeps it); %.2f GB free on the card\n",
            gpu_name(), placed, n, routers, on / 1e9, all / 1e9, now_s() - t0, freed / 1e9, gpu_free_bytes() / 1e9);
#else
    (void)m;
#endif
}

#ifdef COLI_CUDA
#include <pthread.h>
/* The CUDA expert tier: slots on the card for whole experts (up and down in the GGUF's blocks), what
 * the dense matrices leave of it. A step's experts the card holds are its (no RAM, no disk); of the
 * others, a share is copied over the bus into the least recently used slots and computed there, by a
 * thread of its own, while the CPU computes the rest: on an RTX PRO 4000 at PCIe 4.0 x8 an expert of
 * antirez's GGUF (19.7 MB) crosses in about 1.6 ms, where the CPU computes it in about 2.1. The share
 * follows which side waited, apart for the decode (one row) and the prompt (rows a group). */
typedef struct { ColiCudaTensor *up, *down; int key; uint64_t used; int dev, ring; } GSlot;   /* key: layer * experts + expert, -1; dev: its card; ring: a streamed slot */
typedef struct {
    GSlot *s; int n;
    int *map;                    /* [layers * experts]: the slot, -1 */
    int fmt[2];                  /* the slots' formats, up and down: 100 + the ggml type */
    float share[2];              /* of a group's non-resident experts the card streams: decode, prompt */
    int pin;                     /* page-lock a RAM slot before its first copy (ERGO_CUDA_PIN) */
    int nfix;                    /* slots keeping their residents, on every card (GSlot.ring 0); the others take the streamed experts */
    int ndev, dev[2];            /* the cards the slots are on: dev[0] the dense part's, dev[1] experts only */
    int nres_d[2], nring_d[2];   /* each card's residents and ring slots */
    int cpu_threads;             /* the CPU's team while the card's thread runs: one fewer (its sync spins) */
    uint64_t clock, res_hits, streamed, stream_bytes, fails;
    double gpu_ms, cpu_ms, wait_ms;
} GTier;
static GTier g_gt;
static void gt_init(Model *m) {
    Cfg *c = &m->c;
    if (g_gpu != 1 || !m->gx || env_int("ERGO_GPU_EXPERTS", 1) == 0) return;
    int tu = -1, td = -1;
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        if (tu < 0) { tu = m->gx_t[2 * li]; td = m->gx_t[2 * li + 1]; }
        else if (tu != m->gx_t[2 * li] || td != m->gx_t[2 * li + 1]) {
            fprintf(stderr, "[ergo] CUDA expert tier off: the layers' experts are of more than one type\n"); return;
        }
    }
    if (tu < 0 || coli_cuda_block_elems(100 + tu) <= 0 || coli_cuda_block_elems(100 + td) <= 0) {
        fprintf(stderr, "[ergo] CUDA expert tier off: no card kernels for %s / %s\n", gq_type_name(tu), gq_type_name(td)); return;
    }
    int first = -1;
    for (int li = 0; li < c->n_layers && first < 0; li++) if (c->moe[li]) first = li;
    const size_t eb = coli_cuda_alloc_footprint((size_t)m->gx_len[2 * first]) + coli_cuda_alloc_footprint((size_t)m->gx_len[2 * first + 1]);
    size_t fb = 0, tb = 0;
    const size_t reserve = (size_t)env_int("ERGO_GPU_RESERVE_MB", 1024) << 20;
    const char *gb = getenv("ERGO_GPU_EXPERT_GB");   /* a cap on each card */
    g_gt.ndev = g_cu_dev2 >= 0 ? 2 : 1;
    g_gt.dev[0] = g_cu_dev; g_gt.dev[1] = g_cu_dev2;
    int wantd[2] = {0, 0}, want = 0;
    for (int dv = 0; dv < g_gt.ndev; dv++) {
        coli_cuda_mem_info(g_gt.dev[dv], &fb, &tb);
        wantd[dv] = fb > reserve ? (int)((fb - reserve) / eb) : 0;
        if (gb && *gb) { int cap = (int)(atof(gb) * 1e9 / (double)eb); if (cap < wantd[dv]) wantd[dv] = cap; }
        want += wantd[dv];
    }
    if (want < 1) { fprintf(stderr, "[ergo] CUDA expert tier off: no room on the card past the dense matrices\n"); return; }
    g_gt.fmt[0] = 100 + tu; g_gt.fmt[1] = 100 + td;
    g_gt.map = xmalloc((size_t)c->n_layers * c->n_experts * sizeof(int), "card expert map");
    for (int i = 0; i < c->n_layers * c->n_experts; i++) g_gt.map[i] = -1;
    g_gt.s = xcalloc((size_t)want, sizeof(GSlot), "card expert slots");
    g_gt.share[0] = 0.5f; g_gt.share[1] = 0.8f;
    g_gt.pin = env_int("ERGO_CUDA_PIN", 1);
    /* the slots filled with the GGUF's calibrated order (then the first experts), hottest first */
    const double t0 = now_s();
    Slot tmp = {0};
    int n = 0, next = 0, ring = env_int("ERGO_CUDA_STREAM_SLOTS", 16);
    if (ring < 1) ring = 1;
    for (int dv = 0; dv < g_gt.ndev; dv++) {
    const int start = n;
    while (n - start < wantd[dv]) {
        int key = -1;
        if (next < c->npreload) key = c->preload[next++];
        else {
            static int scan = 0;
            while (scan < c->n_layers * c->n_experts && (!c->moe[scan / c->n_experts] || g_gt.map[scan] >= 0)) scan++;
            if (scan >= c->n_layers * c->n_experts) break;
            key = scan++;
        }
        if (g_gt.map[key] >= 0) continue;
        const int li = key / c->n_experts, e = key % c->n_experts;
        const int si = m->cache[li].by_expert ? m->cache[li].by_expert[e] : -1;
        const Slot *src = si >= 0 ? &m->cache[li].s[si] : (expert_read(m, li, e, &tmp), &tmp);
        GSlot *g = &g_gt.s[n];
        if (!coli_cuda_tensor_upload(&g->up, src->part[0], NULL, g_gt.fmt[0], c->hidden, c->moe_inter, g_gt.dev[dv]) ||
            !coli_cuda_tensor_upload(&g->down, src->part[1], NULL, g_gt.fmt[1], c->moe_inter, c->hidden, g_gt.dev[dv])) {
            if (g->up) coli_cuda_tensor_free(g->up);
            g->up = NULL;
            break;
        }
        g->key = key; g->used = 0; g->dev = g_gt.dev[dv]; g->ring = 0; g_gt.map[key] = n++;
    }
    /* a ring for the streamed experts on each card (ERGO_CUDA_STREAM_SLOTS, 16): every other slot keeps its
     * resident, which an LRU over all of them lost to the stream within a token (1 hit in 40,875 copies) */
    const int rd = ring < n - start ? ring : n - start;
    for (int si = n - rd; si < n; si++) {
        if (g_gt.s[si].key >= 0) g_gt.map[g_gt.s[si].key] = -1;
        g_gt.s[si].key = -1; g_gt.s[si].ring = 1;
    }
    g_gt.nres_d[dv] = n - start - rd; g_gt.nring_d[dv] = rd;
    }
    compat_aligned_free(tmp.buf);
    g_gt.n = n;
    g_gt.nfix = g_gt.nres_d[0] + g_gt.nres_d[1];
    /* the CPU's team while the cards' threads run: one fewer a card (their syncs spin) */
    g_gt.cpu_threads = omp_get_max_threads() - g_gt.ndev;
    if (g_gt.cpu_threads < 1) g_gt.cpu_threads = 1;
    for (int dv = 0; dv < g_gt.ndev; dv++) {
        coli_cuda_mem_info(g_gt.dev[dv], &fb, &tb);
        fprintf(stderr, "[ergo] CUDA expert tier, card %d: %d experts on it (%.2f GB) and %d slots the others stream through; "
                        "%.2f GB free on it\n",
                g_gt.dev[dv], g_gt.nres_d[dv], (g_gt.nres_d[dv] + g_gt.nring_d[dv]) * (double)eb / 1e9, g_gt.nring_d[dv], fb / 1e9);
    }
    fprintf(stderr, "[ergo] CUDA expert tier: %d experts on %d card%s in %.1f s, the GGUF's calibrated order first, "
                    "the others streamed beside the CPU's (%d threads then) (ERGO_GPU_EXPERTS=0: off)\n",
            g_gt.nfix, g_gt.ndev, g_gt.ndev > 1 ? "s" : "", now_s() - t0, g_gt.cpu_threads);
}
#endif

static int expert_on_card(int li, int e, int E) {
#ifdef COLI_CUDA
    if (g_gt.n) return g_gt.map[li * E + e] >= 0;
#endif
#ifdef COLI_VULKAN
    if (vt_has(li, e, E)) return 1;
#endif
    (void)li; (void)e; (void)E; return 0;
}

#ifdef COLI_CUDA
static int ecc_init(Model *m);   /* ergo_cuchain.h */
#endif
#ifdef COLI_VULKAN
static int evc_init(Model *m);   /* ergo_vkchain.h */
#endif
static void model_load(Model *m, const char *dir, int cap) {
    Cfg *c = &m->c;
    load_cfg(c, dir);
    st_init_multi(&m->S, dir, getenv("ERGO_DIRS"));
    g_dense_bits = env_int("ERGO_DENSE_BITS", 8);
    m->direct = env_int("ERGO_DIRECT", 1);
    if (g_dense_bits != 0 && g_dense_bits != 8 && g_dense_bits != 32) {
        fprintf(stderr, "[ergo] ERGO_DENSE_BITS must be 0 (native BF16), 8 or 32\n"); exit(1);
    }
    const int H = c->hidden, hd = c->head_dim, E = c->n_experts;
    {
        st_tensor *t = st_find(&m->S, "tok_embeddings.weight");
        m->embed_gqt = -1;
        if (t && st_is_ggml(t->dtype)) {   /* a GGUF's blocks: a row dequantized as it is read */
            m->embed_gqt = st_ggml_type(t->dtype);
            m->embed_rb = gq_row_bytes(m->embed_gqt, H);
            if (m->embed_rb <= 0 || t->rank != 2 || t->shape[0] != c->vocab || t->shape[1] != H || t->nbytes != m->embed_rb * c->vocab) {
                fprintf(stderr, "[ergo] tok_embeddings.weight: not [%d, %d] ggml blocks -- refusing\n", c->vocab, H); exit(1);
            }
        } else {
            int64_t sh[2] = {c->vocab, H};
            t = need(&m->S, "tok_embeddings.weight", 2, 2, sh);
        }
        m->embed_fd = t->fd; m->embed_off = t->off;
    }
    m->norm = load_vec(&m->S, "norm.weight", H);
    dw_load_bf16(&m->head, &m->S, "output.weight", c->vocab, H, 0);
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        char nm[256];
#define LNAME(fmt) (snprintf(nm, sizeof(nm), "layers.%d." fmt, li), nm)
        l->ln_in = load_vec(&m->S, LNAME("attention_norm.weight"), H);
        l->ln_post_attn = load_vec(&m->S, LNAME("post_attention_norm.weight"), H);
        l->ln_ffn = load_vec(&m->S, LNAME("ffn_norm.weight"), H);
        l->ln_post_ffn = load_vec(&m->S, LNAME("post_ffn_norm.weight"), H);
        residual_gate(&m->S, LNAME("post_attention_residual.scale"), H, c->gates_folded, &l->ga_branch, &l->ga_resid);
        residual_gate(&m->S, LNAME("post_ffn_residual.scale"), H, c->gates_folded, &l->gf_branch, &l->gf_resid);
        l->qn = load_vec(&m->S, LNAME("attention.q_norm.weight"), hd);
        l->kn = load_vec(&m->S, LNAME("attention.k_norm.weight"), hd);
        dw_load_bf16(&l->qkv, &m->S, LNAME("attention.wqkv.weight"), (c->heads + 2 * c->kv_heads) * hd, H, 0);
        dw_load_bf16(&l->o, &m->S, LNAME("attention.wo.weight"), H, c->heads * hd, 0);
        if (!c->moe[li]) {
            dw_load_bf16(&l->up, &m->S, LNAME("feed_forward.up.weight"), c->dense_inter, H, 0);
            dw_load_bf16(&l->down, &m->S, LNAME("feed_forward.down.weight"), H, c->dense_inter, 0);
            continue;
        }
        if (st_find(&m->S, LNAME("feed_forward.router.weight"))) {   /* a GGUF's: already [E, H] */
            DW r = {0};
            int saved = g_dense_bits; g_dense_bits = 32;
            dw_load_bf16(&r, &m->S, nm, E, H, 0);
            g_dense_bits = saved;
            if (r.fmt == DW_F32) l->router = (float *)r.w;
            else {   /* blocks: the rows dequantized */
                l->router = xmalloc((size_t)E * H * sizeof(float), nm);
                const int64_t rb = gq_row_bytes(r.gqt, H);
                for (int e = 0; e < E; e++) gq_dequant_row(r.gqt, (const uint8_t *)r.w + e * rb, l->router + (size_t)e * H, H);
                free(r.w);
            }
        } else {   /* the router in f32, as ErgoTopkRouter keeps it, transposed from (in, out) */
            int64_t sh[2] = {H, E};
            need(&m->S, LNAME("feed_forward.gate_kernel"), 0, 2, sh);
            float *kin = xmalloc((size_t)H * E * sizeof(float), nm);
            st_read_f32(&m->S, nm, kin, 1);
            l->router = xmalloc((size_t)E * H * sizeof(float), nm);
            for (int64_t h = 0; h < H; h++)
                for (int64_t e = 0; e < E; e++) l->router[e * H + h] = kin[h * E + e];
            free(kin);
        }
        l->bias = load_vec(&m->S, LNAME("feed_forward.router_bias"), E);
        {
            int64_t sh[2] = {E, H};
            need(&m->S, LNAME("feed_forward.expert_output_norm.scale"), 2, 2, sh);
            l->enorm = xmalloc((size_t)E * H * sizeof(float), nm);
            st_read_f32(&m->S, nm, l->enorm, 1);
        }
        if (st_find(&m->S, LNAME("feed_forward.shared_up.weight"))) {   /* a GGUF's: [out, in] */
            dw_load_bf16(&l->sup, &m->S, nm, c->shared_inter, H, 0);
            dw_load_bf16(&l->sdown, &m->S, LNAME("feed_forward.shared_down.weight"), H, c->shared_inter, 0);
        } else {
            dw_load_bf16(&l->sup, &m->S, LNAME("feed_forward.shared_up_proj"), c->shared_inter, H, 1);
            dw_load_bf16(&l->sdown, &m->S, LNAME("feed_forward.shared_down_proj"), H, c->shared_inter, 1);
        }
        l->snorm = load_vec(&m->S, LNAME("feed_forward.shared_expert_output_norm.scale"), H);
#undef LNAME
    }
    dense_to_gpu(m);
#ifdef COLI_CUDA
    ecc_init(m);   /* the CUDA chain's buffers before the expert tier takes what the card has free */
#endif
#ifdef COLI_VULKAN
    evc_init(m);   /* the Vulkan chain's, likewise */
#endif
    int any_moe = 0;
    for (int li = 0; li < c->n_layers; li++) any_moe |= c->moe[li];
    /* coli --ctx arrives as CTX; ERGO_CTX wins over it */
    const char *ctx_text = getenv("ERGO_CTX");
    if (!ctx_text || !*ctx_text) ctx_text = getenv("CTX");
    int ctx = (ctx_text && *ctx_text) ? atoi(ctx_text) : 8192;
    if (ctx > c->max_positions) ctx = c->max_positions;
    if (ctx < 16) ctx = 16;
    if (any_moe) {
        expert_table_init(m);
        if (cap <= 0) {   /* no cap given: what RAM has free now (the dense part loaded, on the card if it went there)
                           * less the KV cache to come and 6 GB (the process's own, the gateway, the prefix store a
                           * quarter of what is free at the first request), in slots of every MoE layer */
            int moe_layers = 0, glob = 0;
            for (int li = 0; li < c->n_layers; li++) { moe_layers += c->moe[li]; glob += c->global[li]; }
            const double kv = (double)c->kv_heads * c->head_dim * 2 * sizeof(float) *
                              ((double)glob * ctx + (double)(c->n_layers - glob) * (c->window < ctx ? c->window : ctx));
            const double room = compat_mem_available_gb() * 1e9 - kv - 6e9;
            cap = room > 0 ? (int)(room / ((double)moe_layers * (double)ergo_slot_bytes(m))) : 0;
            if (cap > 64) cap = 64;
            fprintf(stderr, "[ergo] cache %d/layer from %.1f GB of free RAM (the KV cache %.1f GB and 6 GB aside; ERGO_CAP sets it)\n",
                    cap < c->topk ? c->topk : cap, compat_mem_available_gb(), kv / 1e9);
        }
        cache_init(m, cap); experts_preload(m);
#ifdef COLI_CUDA
        gt_init(m);
#endif
#ifdef COLI_VULKAN
        vt_init(m);
#endif
    }
    kv_alloc(m, ctx);
    m->ehit = xmalloc((size_t)c->n_layers * sizeof(uint8_t *), "hits");
    for (int li = 0; li < c->n_layers; li++) m->ehit[li] = xcalloc((size_t)(c->n_experts > 0 ? c->n_experts : 1), 1, "hits row");
}

/* The routing history: every routed choice counted, read at start from COLI_USAGE or
 * <model>/.coli_usage and written back at exit (the tier's warm start, the planner's pins) */
static char g_ergo_usage[2100];
static void ergo_telemetry_save(void) { if (g_ergo_usage[0]) rt_save(g_ergo_usage, 0); }
static void ergo_telemetry_init(const char *snap, const Cfg *c) {
    rt_init("ergo", c->n_layers, c->n_experts);
    for (int i = 0; i < c->n_layers; i++) if (!c->moe[i]) rt_drop_row(i);
    rt_drop_row(c->n_layers);   /* the inclusive extra row: no routed MTP here */
    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_ergo_usage, sizeof g_ergo_usage, "%s", up);
    else snprintf(g_ergo_usage, sizeof g_ergo_usage, "%s/.coli_usage", snap);
    int64_t history = rt_load(g_ergo_usage);
    if (history > 0) fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n", (long long)history, g_ergo_usage);
    atexit(ergo_telemetry_save);
}

/* ------------------------------------------------------------ the forward ---- */

/* F.rms_norm in float32 times the weight (w NULL: no weight) */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = (float)(1.0 / sqrt(ss / n + eps));
    if (w) for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * r);
    else for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

/* RoPE on interleaved pairs (x[2i], x[2i+1]), as ErgoRotaryEmbedding builds it:
 * inv_freq in float32, the angle and its cos/sin in double, rounded to float */
static float *g_inv_freq;
static void rope_init(const Cfg *c) {
    const int hd = c->head_dim;
    g_inv_freq = xmalloc((size_t)(hd / 2) * sizeof(float), "inv_freq");
    for (int i = 0; i < hd / 2; i++) g_inv_freq[i] = 1.0f / powf(c->theta, (float)(2 * i) / (float)hd);
}
/* a position's cos and sin, cs[2i] and cs[2i + 1] for the pair i: every head of the row reads the same */
static void rope_table(float *cs, int hd, int pos) {
    for (int i = 0; i < hd / 2; i++) {
        double ang = (double)pos * (double)g_inv_freq[i];
        cs[2 * i] = (float)cos(ang); cs[2 * i + 1] = (float)sin(ang);
    }
}
static void rope(float *v, int hd, const float *cs) {
    for (int i = 0; i < hd / 2; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cs[2 * i] - b * cs[2 * i + 1];
        v[2 * i + 1] = b * cs[2 * i] + a * cs[2 * i + 1];
    }
}

/* Attention of n rows at positions p0.. of layer li: xn the normed input [n, H], out
 * wo's output [n, H]. A sliding layer sees its last `window` positions (itself
 * included), a global one everything. */
/* The attention of n rows from their q/k/v projections (qkv [n, qd + 2 kd], normed and rotated here in
 * place): the new K/V rows into the layer's cache, the softmax over the keys each row sees, the heads'
 * outputs into ctxv [n, qd] (the input of o). attention() and the CUDA chain's step (ergo_cuchain.h). */
static void attention_core(Model *m, int li, float *qkv, int n, int p0, float *ctxv) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int nh = c->heads, kvh = c->kv_heads, hd = c->head_dim, glob = c->global[li];
    const int qd = nh * hd, kd = kvh * hd, rows = qd + 2 * kd;
    PROF0;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++) {
        float *q = qkv + (size_t)t * rows, *kk = q + qd;
        for (int h = 0; h < nh; h++) rmsnorm(q + h * hd, q + h * hd, l->qn, hd, c->eps);
        for (int h = 0; h < kvh; h++) rmsnorm(kk + h * hd, kk + h * hd, l->kn, hd, c->eps);
        if (!glob) {
            float cs[2 * 256];   /* head_dim <= 256 (load_cfg) */
            rope_table(cs, hd, p0 + t);
            for (int h = 0; h < nh; h++) rope(q + h * hd, hd, cs);
            for (int h = 0; h < kvh; h++) rope(kk + h * hd, hd, cs);
        } else if (c->qk_scale > 0) {
            for (int i = 0; i < qd; i++) q[i] *= c->qk_scale;
            for (int i = 0; i < kd; i++) kk[i] *= c->qk_scale;
        }
    }
    PROF(PF_QKNR);
    /* Keys this block can see: [lo, p0 + n). A sliding layer's ring still holds the
     * ones before p0; a global layer's cache holds everything, the block written first. */
    const int window = glob ? 0 : c->window;
    const int lo = glob ? 0 : (p0 - (window - 1) > 0 ? p0 - (window - 1) : 0);
    const int nkeys = p0 + n - lo;
    float *Kc, *Vc;
    /* a short block (a decode token, a verify) writes its rows into a sliding layer's ring first and reads
     * every key there (slot p % rows): the slots it takes held positions its window no longer reads. A longer
     * one would overwrite keys its first rows read: those are copied out first. */
    const int ring = !glob && (l->rows >= m->ctx || n <= l->rows - c->window + 1) ? l->rows : 0;
    if (ring) {
        for (int p = lo; p < p0; p++)
            if (l->ring_pos[p % ring] != p) { fprintf(stderr, "[ergo] window ring lost position %d\n", p); exit(1); }
        for (int t = 0; t < n; t++) {
            const int p = p0 + t, slot = p % ring;
            const float *src = qkv + (size_t)t * rows + qd;
            memcpy(l->K + (size_t)slot * kd, src, (size_t)kd * sizeof(float));
            memcpy(l->V + (size_t)slot * kd, src + kd, (size_t)kd * sizeof(float));
            l->ring_pos[slot] = p;
        }
        Kc = l->K; Vc = l->V;
    } else if (!glob) {
        Kc = xmalloc((size_t)nkeys * kd * sizeof(float), "window keys");
        Vc = xmalloc((size_t)nkeys * kd * sizeof(float), "window values");
        for (int p = lo; p < p0; p++) {
            int slot = p % l->rows;
            if (l->ring_pos[slot] != p) { fprintf(stderr, "[ergo] window ring lost position %d\n", p); exit(1); }
            memcpy(Kc + (size_t)(p - lo) * kd, l->K + (size_t)slot * kd, (size_t)kd * sizeof(float));
            memcpy(Vc + (size_t)(p - lo) * kd, l->V + (size_t)slot * kd, (size_t)kd * sizeof(float));
        }
        for (int t = 0; t < n; t++) {
            const float *src = qkv + (size_t)t * rows + qd;
            memcpy(Kc + (size_t)(p0 + t - lo) * kd, src, (size_t)kd * sizeof(float));
            memcpy(Vc + (size_t)(p0 + t - lo) * kd, src + kd, (size_t)kd * sizeof(float));
        }
    } else {
        for (int t = 0; t < n; t++) {
            const float *src = qkv + (size_t)t * rows + qd;
            memcpy(l->K + (size_t)(p0 + t) * kd, src, (size_t)kd * sizeof(float));
            memcpy(l->V + (size_t)(p0 + t) * kd, src + kd, (size_t)kd * sizeof(float));
        }
        Kc = l->K; Vc = l->V;
    }
    const float scale = 1.0f / sqrtf((float)hd);
    const int group = nh / kvh;
    /* a row's query heads of one KV head together: each key and value row read once for the group
     * (the loop over heads read them `group` times, 8 on Ergo), the same sums in the same order a head */
    #pragma omp parallel
    {
        float *score = xmalloc((size_t)group * nkeys * sizeof(float), "scores");
        #pragma omp for collapse(2) schedule(static)
        for (int t = 0; t < n; t++) {
            for (int kh = 0; kh < kvh; kh++) {
                const int p = p0 + t;
                const int first = window ? (p - (window - 1) > lo ? p - (window - 1) : lo) : 0;
                const int cnt = p - first + 1, G = group;   /* at most 64 (load_cfg) */
                float best[64], den[64];
                for (int g = 0; g < G; g++) best[g] = -INFINITY;
                for (int j = first; j <= p; j++) {
                    const float *kr = Kc + (size_t)(ring ? j % ring : j - lo) * kd + (size_t)kh * hd;
                    for (int g = 0; g < G; g++) {
                        const float *q = qkv + (size_t)t * rows + (size_t)(kh * group + g) * hd;
                        const float s = dotf(q, kr, hd) * scale;
                        score[(size_t)g * cnt + (j - first)] = s;
                        if (s > best[g]) best[g] = s;
                    }
                }
                for (int g = 0; g < G; g++) {
                    float *sc = score + (size_t)g * cnt, d = 0;
                    for (int j = 0; j < cnt; j++) { sc[j] = expf(sc[j] - best[g]); d += sc[j]; }
                    den[g] = d;
                    float *o = ctxv + (size_t)t * qd + (size_t)(kh * group + g) * hd;
                    for (int i = 0; i < hd; i++) o[i] = 0;
                }
                for (int j = first; j <= p; j++) {
                    const float *vr = Vc + (size_t)(ring ? j % ring : j - lo) * kd + (size_t)kh * hd;
                    for (int g = 0; g < G; g++) {
                        const float w = score[(size_t)g * cnt + (j - first)] / den[g];
                        float *o = ctxv + (size_t)t * qd + (size_t)(kh * group + g) * hd;
                        for (int i = 0; i < hd; i++) o[i] += w * vr[i];
                    }
                }
            }
        }
        free(score);
    }
    if (!glob && !ring) {   /* the ring keeps the block's last `rows` positions */
        int from = n > l->rows ? n - l->rows : 0;
        for (int t = from; t < n; t++) {
            int p = p0 + t, slot = p % l->rows;
            const float *src = qkv + (size_t)t * rows + qd;
            memcpy(l->K + (size_t)slot * kd, src, (size_t)kd * sizeof(float));
            memcpy(l->V + (size_t)slot * kd, src + kd, (size_t)kd * sizeof(float));
            l->ring_pos[slot] = p;
        }
        free(Kc); free(Vc);
    }
    PROF(PF_ATT);
}
static void attention(Model *m, int li, const float *xn, int n, int p0, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int qd = c->heads * c->head_dim, rows = qd + 2 * c->kv_heads * c->head_dim;
    double t0 = now_s();
    PROF0;
    float *qkv = xmalloc((size_t)n * rows * sizeof(float), "qkv");
    dw_matmul(qkv, xn, n, &l->qkv);
    PROF(PF_QKV);
    float *ctxv = xmalloc((size_t)n * qd * sizeof(float), "attention output");
    attention_core(m, li, qkv, n, p0, ctxv);
    _pt0 = g_prof_on ? now_s() : 0;
    dw_matmul(out, ctxv, n, &l->o);
    PROF(PF_O);
    free(ctxv); free(qkv);
    m->t_attn += now_s() - t0;
}

/* relu(x)^2 through up and down: the dense layer 0, and the shared expert */
static void mlp_relu2(const DW *up, const DW *down, const float *xn, int n, float *out) {
    const int F = up->O;
    float *u = xmalloc((size_t)n * F * sizeof(float), "mlp up");
    dw_matmul(u, xn, n, up);
    for (size_t i = 0; i < (size_t)n * F; i++) u[i] = relu2(u[i]);
    dw_matmul(out, u, n, down);
    free(u);
}

/* The experts which[0..nw) of a group (all nw of them when which is NULL) on the CPU: slots[j]
 * holds expert j's bytes, its pairs are first[j] .. first[j + 1] of xg, u and d; up, relu^2 into
 * u, down into d, in two parallel passes split in row blocks. */
static void cpu_experts(Model *m, int li, Slot *const *slots, const int *which, int nw, const int *first,
                        const float *xg, float *u, float *d, int nt) {
    if (nt < 1) nt = omp_get_max_threads();
    const int H = m->c.hidden, MI = m->c.moe_inter, BLOCK_ROWS = 256;
    const int gx = m->gx, *gxt = gx ? m->gx_t + 2 * li : NULL;
    const int up_blocks = (MI + BLOCK_ROWS - 1) / BLOCK_ROWS, down_blocks = (H + BLOCK_ROWS - 1) / BLOCK_ROWS;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int task = 0; task < nw * up_blocks; task++) {
        const int j = which ? which[task / up_blocks] : task / up_blocks, blk = task % up_blocks, r = first[j + 1] - first[j];
        if (!r) continue;
        const int o0 = blk * BLOCK_ROWS, rows = MI - o0 < BLOCK_ROWS ? MI - o0 : BLOCK_ROWS;
        const uint8_t *q = slots[j]->part[0], *s = slots[j]->part[1];
        float tmp[4 * 256];
        float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
        if (gx) gq_matmul(scratch, xg + (size_t)first[j] * H, q + (size_t)o0 * gq_row_bytes(gxt[0], H), gxt[0], r, H, rows);
        else matmul_mxfp4(scratch, xg + (size_t)first[j] * H, q + (size_t)o0 * (H / 2), s + (size_t)o0 * (H / 32), r, H, rows);
        for (int i = 0; i < r; i++) {
            float *dst = u + (size_t)(first[j] + i) * MI + o0;
            for (int o = 0; o < rows; o++) dst[o] = relu2(scratch[(size_t)i * rows + o]);
        }
        if (scratch != tmp) free(scratch);
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int task = 0; task < nw * down_blocks; task++) {
        const int j = which ? which[task / down_blocks] : task / down_blocks, blk = task % down_blocks, r = first[j + 1] - first[j];
        if (!r) continue;
        const int o0 = blk * BLOCK_ROWS, rows = H - o0 < BLOCK_ROWS ? H - o0 : BLOCK_ROWS;
        const uint8_t *q = gx ? slots[j]->part[1] : slots[j]->part[2], *s = gx ? NULL : slots[j]->part[3];
        float tmp[4 * 256];
        float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
        if (gx) gq_matmul(scratch, u + (size_t)first[j] * MI, q + (size_t)o0 * gq_row_bytes(gxt[1], MI), gxt[1], r, MI, rows);
        else matmul_mxfp4(scratch, u + (size_t)first[j] * MI, q + (size_t)o0 * (MI / 2), s + (size_t)o0 * (MI / 32), r, MI, rows);
        for (int i = 0; i < r; i++)
            memcpy(d + (size_t)(first[j] + i) * H + o0, scratch + (size_t)i * rows, (size_t)rows * sizeof(float));
        if (scratch != tmp) free(scratch);
    }
}

#ifdef COLI_CUDA
/* the card's half of a group: jobs[] index the group's lists (ids, slots, first); a resident's slot
 * is the card's already, a streamed one's took the least recently used slot of the step's
 * (gslot), its RAM bytes copied there first */
typedef struct {
    Model *m; const int *jobs; int nj; Slot *const *slots; const int *gslot; const int *first;
    const float *xg; float *u; float *d; int *failed; double ms;
} GWork;
static void *gt_work(void *arg) {
    GWork *w = (GWork *)arg;
    const double t0 = now_s();
    const int H = w->m->c.hidden, MI = w->m->c.moe_inter;
    for (int k = 0; k < w->nj; k++) {
        const int j = w->jobs[k];
        GSlot *g = &g_gt.s[w->gslot[j]];
        const Slot *src = w->slots[j];
        if (src) {   /* streamed: its bytes from the RAM slot to the card's */
            Slot *ps = (Slot *)src;
            if (g_gt.pin && !ps->pinned) ps->pinned = coli_cuda_host_register(ps->buf, ergo_slot_bytes(w->m)) ? 1 : -1;
            if (!coli_cuda_tensor_overwrite(g->up, src->part[0], NULL) || !coli_cuda_tensor_overwrite(g->down, src->part[1], NULL)) {
                w->failed[j] = 1; continue;
            }
            __atomic_fetch_add(&g_gt.streamed, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_gt.stream_bytes, (uint64_t)coli_cuda_tensor_bytes(g->up) + coli_cuda_tensor_bytes(g->down), __ATOMIC_RELAXED);
        } else __atomic_fetch_add(&g_gt.res_hits, 1, __ATOMIC_RELAXED);
        const int r = w->first[j + 1] - w->first[j];
        if (!r) continue;
        float *u = w->u + (size_t)w->first[j] * MI, *d = w->d + (size_t)w->first[j] * H;
        ColiCudaTensor *tu = g->up, *td = g->down;
        if (!coli_cuda_matmul(&tu, u, w->xg + (size_t)w->first[j] * H, NULL, NULL, g_gt.fmt[0], r, H, MI, g->dev, 0)) { w->failed[j] = 1; continue; }
        for (size_t i = 0; i < (size_t)r * MI; i++) u[i] = relu2(u[i]);
        if (!coli_cuda_matmul(&td, d, u, NULL, NULL, g_gt.fmt[1], r, MI, H, g->dev, 0)) w->failed[j] = 1;
    }
    w->ms = (now_s() - t0) * 1e3;
    return NULL;
}
/* A group on the card and the CPU together: ids[0..nr) the card's residents (slots NULL), then nb
 * experts with their bytes in RAM; of those the share the card streams goes to it, the busiest
 * first in a prompt (the card's GEMM takes rows the CPU's GEMV does not), the rest to the CPU. */
static void gt_split(Model *m, int li, const int *ids, Slot **slots, int nr, int nb, int n, const int *first,
                     const float *xg, float *u, float *d) {
    /* the decode share for a verify of a draft too (up to 16 rows: an expert has a row or two of them), the
     * prompt share for a prompt block, whose experts take many rows each */
    const int E = m->c.n_experts, all = nr + nb, phase = n > 16, nd = g_gt.ndev;
    int gslot[4096 + 256], jobs[2][4096 + 256], cpu[4096 + 256], failed[4096 + 256];
    int nj[2] = {0, 0}, nc = 0;
    const uint64_t stamp = ++g_gt.clock;
    for (int j = 0; j < nr; j++) {   /* a resident goes to the card it is on */
        gslot[j] = g_gt.map[li * E + ids[j]];
        GSlot *g = &g_gt.s[gslot[j]];
        g->used = stamp;
        const int dv = nd > 1 && g->dev == g_gt.dev[1];
        jobs[dv][nj[dv]++] = j;
    }
    int ns = (int)(g_gt.share[phase] * (float)nb + 0.5f);
    /* each card's ring slots, least recently used first: a card's thread takes its jobs one after another,
     * so a slot takes a second streamed expert once its first is done (the ring capped a prompt
     * group's share at its 16 slots, and the CPU computed the rest: 74 s against the card's 35) */
    int ring[2][4096 + 256], nring[2] = {0, 0};
    for (int si = 0; si < g_gt.n; si++) {
        const GSlot *g = &g_gt.s[si];
        if (!g->ring || g->used >= stamp) continue;
        const int dv = nd > 1 && g->dev == g_gt.dev[1];
        ring[dv][nring[dv]++] = si;
    }
    for (int dv = 0; dv < nd; dv++)
        for (int a = 1; a < nring[dv]; a++) {
            int v = ring[dv][a], q = a - 1;
            while (q >= 0 && g_gt.s[ring[dv][q]].used > g_gt.s[v].used) { ring[dv][q + 1] = ring[dv][q]; q--; }
            ring[dv][q + 1] = v;
        }
    if (!nring[0] && !nring[1]) ns = 0;
    /* which of the RAM experts: in a prompt the ones with the most rows */
    int order[4096 + 256];
    for (int j = 0; j < nb; j++) order[j] = nr + j;
    if (phase)
        for (int a = 1; a < nb; a++) {
            int v = order[a], rv = first[v + 1] - first[v], q = a - 1;
            while (q >= 0 && first[order[q] + 1] - first[order[q]] < rv) { order[q + 1] = order[q]; q--; }
            order[q + 1] = v;
        }
    int taken[2] = {0, 0};
    for (int k = 0; k < nb; k++) {
        const int j = order[k];
        if (k < ns) {   /* the streamed share: to the card with the fewer jobs so far, its ring's slots in turn */
            int dv = 0;
            if (nd > 1 && nring[1] && (!nring[0] || nj[1] < nj[0])) dv = 1;
            const int best = ring[dv][taken[dv]++ % nring[dv]];
            GSlot *g = &g_gt.s[best];
            if (g->key >= 0) g_gt.map[g->key] = -1;
            g->key = li * E + ids[j]; g->used = stamp; g_gt.map[g->key] = best;
            gslot[j] = best; jobs[dv][nj[dv]++] = j;
            continue;
        }
        cpu[nc++] = j;
    }
    memset(failed, 0, sizeof(int) * (size_t)all);
    GWork w[2] = {{m, jobs[0], nj[0], slots, gslot, first, xg, u, d, failed, 0},
                  {m, jobs[1], nj[1], slots, gslot, first, xg, u, d, failed, 0}};
    /* a thread a card with jobs, beside the CPU's experts; inline when it is the only party */
    const int parties = (nj[0] > 0) + (nj[1] > 0) + (nc > 0);
    pthread_t th[2];
    int threaded[2] = {0, 0};
    for (int dv = 0; dv < nd; dv++) {
        if (!nj[dv]) continue;
        threaded[dv] = parties > 1 && pthread_create(&th[dv], NULL, gt_work, &w[dv]) == 0;
        if (!threaded[dv]) gt_work(&w[dv]);
    }
    const double t0 = now_s();
    if (nc) cpu_experts(m, li, slots, cpu, nc, first, xg, u, d, threaded[0] || threaded[1] ? g_gt.cpu_threads : 0);
    const double tc = (now_s() - t0) * 1e3;
    for (int dv = 0; dv < nd; dv++) if (threaded[dv]) pthread_join(th[dv], NULL);
    const double tw = (now_s() - t0) * 1e3 - tc;
    const double gms = w[0].ms > w[1].ms ? w[0].ms : w[1].ms;
    g_gt.gpu_ms += gms; g_gt.cpu_ms += tc; g_gt.wait_ms += tw > 0 ? tw : 0;
    /* the share: more to the cards when they waited for the CPU, less when the CPU waited for them */
    if (nj[0] + nj[1] > nr && nc > 0) {
        float *sh = &g_gt.share[phase];
        if (gms < 0.85 * tc) *sh += 0.04f; else if (gms > 1.15 * tc) *sh -= 0.04f;
        if (*sh < 0.f) *sh = 0.f;
        if (*sh > 1.f) *sh = 1.f;
    }
    /* what a card could not do: the CPU, its bytes into RAM first for a resident */
    int nf = 0, fj[4096 + 256];
    for (int dv = 0; dv < nd; dv++)
        for (int k = 0; k < nj[dv]; k++) {
            const int j = jobs[dv][k];
            if (!failed[j]) continue;
            GSlot *g = &g_gt.s[gslot[j]];
            if (g->key >= 0) g_gt.map[g->key] = -1;
            g->key = -1; g->used = 0;
            g_gt.fails++;
            if (!slots[j]) { Slot *one[1]; experts_ensure(m, li, &ids[j], 1, one); slots[j] = one[0]; }
            fj[nf++] = j;
        }
    if (nf) cpu_experts(m, li, slots, fj, nf, first, xg, u, d, 0);
}
#endif

#include "ergo_vktier.h"   /* the routed experts on a Vulkan device */

/* The CPU's routed experts: every (row, choice) pair of sel runs its expert, up,
 * relu^2, down, then the expert's own RMSNorm; pair i's output lands in y at row i.
 * Each group of resident experts runs in two parallel passes (up of every expert,
 * then down), split in row blocks. */
static void moe_cpu(Model *m, int li, const float *xn, int n, const int *sel, float *y) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int H = c->hidden, E = c->n_experts, K = c->topk, MI = c->moe_inter;
    int *uni = xmalloc((size_t)E * sizeof(int), "expert union");
    int *seen = xcalloc((size_t)E, sizeof(int), "expert seen");
    int nu = 0;
    for (int i = 0; i < n * K; i++) if (!seen[sel[i]]) { seen[sel[i]] = 1; uni[nu++] = sel[i]; }
    free(seen);
    const int cap = m->cache[li].cap;
    int *pair = xmalloc((size_t)n * K * sizeof(int), "pairs");       /* group order -> (row, choice) */
    float *xg = xmalloc((size_t)n * K * H * sizeof(float), "expert inputs");
    float *u = xmalloc((size_t)n * K * MI * sizeof(float), "expert up");
    float *d = xmalloc((size_t)n * K * H * sizeof(float), "expert down");
    /* the card's residents (the CUDA or Vulkan expert tier) come out of the union: no RAM, no disk */
    int nres = 0;
    int *res = xmalloc((size_t)E * sizeof(int), "experts on the card");
    {
        int k = 0;
        for (int j = 0; j < nu; j++) {
            if (expert_on_card(li, uni[j], E)) res[nres++] = uni[j]; else uni[k++] = uni[j];
        }
        nu = k;
    }
    int *first = xmalloc((size_t)(cap + nres + 1) * sizeof(int), "expert pair offsets");
    Slot *slots[4096 + 256];
    for (int b = 0; b < nu || (b == 0 && nres); b += cap) {
        const int nb = nu - b < cap ? nu - b : cap, nr = b == 0 ? nres : 0;   /* the residents with the first group */
        if (nb > 0) experts_ensure(m, li, uni + b, nb, slots + nr);
        /* the next layer's guesses start reading once this layer's own reads are done: issued before them,
         * they took the disk from the reads the layer waits for (11 -> 7 GB/s, no gain at 71% of them used) */
        if (b == 0 && (g_pf_h || g_pf_lg)) {
            const double tp = g_prof_on ? now_s() : 0;
            prefetch_next(m, li, g_pf_h, g_pf_lg, n); g_pf_h = NULL; g_pf_lg = NULL;
            if (g_prof_on) { const double d = now_s() - tp; g_pt[PF_PREF] += d; g_pc[PF_PREF]++; g_pt[PF_EXPERTS] -= d; }
        }
        double t0 = now_s();
        int total = 0;
        for (int j = 0; j < nr + nb; j++) {
            const int e = j < nr ? res[j] : uni[b + j - nr];
            if (j < nr) slots[j] = NULL;
            first[j] = total;
            for (int i = 0; i < n * K; i++) if (sel[i] == e) pair[total++] = i;
        }
        first[nr + nb] = total;
        for (int i = 0; i < total; i++)
            memcpy(xg + (size_t)i * H, xn + (size_t)(pair[i] / K) * H, (size_t)H * sizeof(float));
#if defined(COLI_CUDA) || defined(COLI_VULKAN)
        int ids[4096 + 256];
        for (int j = 0; j < nr + nb; j++) ids[j] = j < nr ? res[j] : uni[b + j - nr];
#endif
#ifdef COLI_CUDA
        if (g_gt.n) gt_split(m, li, ids, slots, nr, nb, n, first, xg, u, d);
        else
#endif
#ifdef COLI_VULKAN
        if (g_vt.n) vt_split(m, li, ids, slots, nr, nb, n, first, xg, u, d);
        else
#endif
        cpu_experts(m, li, slots, NULL, nb, first, xg, u, d, 0);
        /* each pair's output through its expert's RMSNorm, into its (row, choice) place */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < total; i++) {
            const int e = sel[pair[i]];
            rmsnorm(y + (size_t)pair[i] * H, d + (size_t)i * H, l->enorm + (size_t)e * H, H, c->eps);
        }
        m->t_expert += now_s() - t0;
    }
    free(first); free(xg); free(u); free(d); free(pair); free(uni); free(res);
}

/* Route every row, run the chosen experts, add each row's in its own routing order,
 * then the shared expert. out [n, H]. */
/* n rows' router logits [n, E] (scored in place) to their K experts sel and weights wt [n, K] */
static void route_rows(Model *m, int li, float *logits, int n, int *sel, float *wt) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int E = c->n_experts, K = c->topk;
    for (int t = 0; t < n; t++) {
        float *score = logits + (size_t)t * E;
        for (int e = 0; e < E; e++) score[e] = sigmoidf(score[e]);
        int *s = sel + (size_t)t * K;
        float *w = wt + (size_t)t * K;
        for (int j = 0; j < K; j++) {
            int best = -1; float bv = -INFINITY;
            for (int e = 0; e < E; e++) {
                int taken = 0;
                for (int q = 0; q < j; q++) if (s[q] == e) { taken = 1; break; }
                if (taken) continue;
                float v = score[e] + l->bias[e];
                if (v > bv) { bv = v; best = e; }
            }
            s[j] = rt_router_pick(best, j, E, li);
            w[j] = score[s[j]];
        }
        float sum = 0;
        for (int j = 0; j < K; j++) sum += w[j];
        for (int j = 0; j < K; j++) w[j] = w[j] / (sum + 1e-20f) * c->route_scale;
        for (int j = 0; j < K; j++) m->ehit[li][s[j]] = 1;
        rt_route(li, t, s, w, K);
    }
}
/* The routed experts' weighted sum of n rows into r [n, H] (the shared expert apart) */
static void routed_sum(Model *m, int li, const float *xn, int n, const int *sel, const float *wt, float *r) {
    const int H = m->c.hidden, K = m->c.topk;
    float *y = xmalloc((size_t)n * K * H * sizeof(float), "expert out");
    moe_cpu(m, li, xn, n, sel, y);
    for (int t = 0; t < n; t++) {
        float *o = r + (size_t)t * H;
        memset(o, 0, (size_t)H * sizeof(float));
        for (int q = 0; q < K; q++) {
            const size_t i = (size_t)t * K + q;
            const float *yy = y + i * H, w = wt[i];
            for (int d = 0; d < H; d++) o[d] += w * yy[d];
        }
    }
    free(y);
}
static void moe(Model *m, int li, const float *xn, int n, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int H = c->hidden, E = c->n_experts, K = c->topk;
    int *sel = xmalloc((size_t)n * K * sizeof(int), "routing");
    float *wt = xmalloc((size_t)n * K * sizeof(float), "routing weights");
    float *logits = xmalloc((size_t)n * E * sizeof(float), "router logits");
    PROF0;
    if (l->rdw.gt) dw_matmul(logits, xn, n, &l->rdw);   /* on the card */
    else matmul(logits, xn, l->router, n, H, E);
    PROF(PF_ROUTER);
    route_rows(m, li, logits, n, sel, wt);
    free(logits);
    PROF(PF_ROUTE);
    float *y = xmalloc((size_t)n * K * H * sizeof(float), "expert out");
    moe_cpu(m, li, xn, n, sel, y);
    PROF(PF_EXPERTS);
    float *sh = xmalloc((size_t)n * H * sizeof(float), "shared expert");
    mlp_relu2(&l->sup, &l->sdown, xn, n, sh);
    PROF(PF_SHARED);
    double t1 = now_s();
    for (int t = 0; t < n; t++) {
        float *o = out + (size_t)t * H;
        rmsnorm(sh + (size_t)t * H, sh + (size_t)t * H, l->snorm, H, c->eps);
        memset(o, 0, (size_t)H * sizeof(float));
        for (int q = 0; q < K; q++) {
            const size_t i = (size_t)t * K + q;
            const float *yy = y + i * H, w = wt[i];
            for (int d = 0; d < H; d++) o[d] += w * yy[d];
        }
        for (int d = 0; d < H; d++) o[d] += sh[(size_t)t * H + d];
    }
    m->t_expert += now_s() - t1;
    PROF(PF_COMBINE);
    free(y); free(sh); free(sel); free(wt);
}

static void embed_rows(Model *m, const int *ids, int n, float *h) {
    const int H = m->c.hidden;
    for (int t = 0; t < n; t++) {
        const int id = ids[t];
        if (id < 0 || id >= m->c.vocab) { fprintf(stderr, "[ergo] token id %d out of range\n", id); exit(1); }
        if (m->embed_gqt >= 0) {
            uint8_t *row = xmalloc((size_t)m->embed_rb, "embedding row");
            st_pread_full(m->embed_fd, row, m->embed_rb, m->embed_off + (int64_t)id * m->embed_rb, "pread embedding");
            gq_dequant_row(m->embed_gqt, row, h + (size_t)t * H, H);
            free(row);
        } else
            st_pread_full(m->embed_fd, h + (size_t)t * H, (int64_t)H * 4, m->embed_off + (int64_t)id * H * 4, "pread embedding");
    }
}

/* h = gate(norm(branch), h): the sandwich's second norm and the residual gate */
static void gate_in(float *h, float *branch, int n, int H, const float *ln, const float *gb, const float *gr, float eps) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++) {
        float *b = branch + (size_t)t * H, *x = h + (size_t)t * H;
        rmsnorm(b, b, ln, H, eps);
        for (int i = 0; i < H; i++) x[i] = gb[i] * b[i] + gr[i] * x[i];
    }
}

/* Layers [l0, L) for the n rows h at position p0 (in place; xn and tmp hold n rows
 * each). trace: ERGO_TRACE's file, the residual after every block. */
static void layers_cpu(Model *m, float *h, int n, int p0, int l0, float *xn, float *tmp, FILE *trace) {
    Cfg *c = &m->c;
    const int H = c->hidden;
    for (int li = l0; li < c->n_layers && n > 0; li++) {
        Layer *l = &m->L[li];
        PROF0;
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_in, H, c->eps);
        PROF(PF_NORM);
        attention(m, li, xn, n, p0, tmp);
        _pt0 = g_prof_on ? now_s() : 0;
        gate_in(h, tmp, n, H, l->ln_post_attn, l->ga_branch, l->ga_resid, c->eps);
        PROF(PF_GATE);
        if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
        g_pf_h = h;   /* the residual the next layer's experts are guessed from (prefetch_next, in moe_cpu) */
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_ffn, H, c->eps);
        PROF(PF_NORM);
        if (c->moe[li]) moe(m, li, xn, n, tmp);
        else { mlp_relu2(&l->up, &l->down, xn, n, tmp); PROF(PF_SHARED); }
        _pt0 = g_prof_on ? now_s() : 0;
        gate_in(h, tmp, n, H, l->ln_post_ffn, l->gf_branch, l->gf_resid, c->eps);
        PROF(PF_GATE);
        if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
    }
}

#ifdef COLI_CUDA
#include "ergo_cuchain.h"
#endif
#ifdef COLI_VULKAN
#include "ergo_vkchain.h"
#endif

/* One block of n tokens at m->pos. logits: NULL, or [n, V] when all_rows, else [V] for
 * the last row. */
static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    Cfg *c = &m->c;
    const int H = c->hidden;
    if (m->pos + n > m->ctx) { fprintf(stderr, "[ergo] context full (%d + %d > %d)\n", m->pos, n, m->ctx); exit(1); }
    if (g_prof < 0) g_prof = env_int("ERGO_PROF", 0);
    g_prof_on = g_prof > 0 && n == 1;
    const double tfw = g_prof_on ? now_s() : 0;
    int chained = 0;
#ifdef COLI_CUDA
    chained = ecc_forward(m, ids, n, logits, all_rows);
#endif
#ifdef COLI_VULKAN
    if (!chained) chained = evc_forward(m, ids, n, logits, all_rows);
#endif
    if (chained) {
        if (g_prof_on) { g_pt_fw += now_s() - tfw; g_pc_fw++; }
        kv_prefix_record(&m->kvp, ids, m->pos, n);
        m->pos += n;
        m->forwards++;
        return;
    }
    float *h = xmalloc((size_t)n * H * sizeof(float), "residual");
    float *xn = xmalloc((size_t)n * H * sizeof(float), "normed");
    float *tmp = xmalloc((size_t)n * H * sizeof(float), "block out");
    PROF0;
    embed_rows(m, ids, n, h);
    PROF(PF_EMBED);
    /* ERGO_TRACE=<file>: the residual after the embedding and after every attention and
     * every MLP of the first block, f32 [2L+1][n][H] */
    static FILE *trace;
    static int traced;
    if (!traced && getenv("ERGO_TRACE")) trace = fopen(getenv("ERGO_TRACE"), "wb");
    if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
    layers_cpu(m, h, n, m->pos, 0, xn, tmp, trace);
    if (trace) { fclose(trace); trace = NULL; }
    traced = 1;
    if (logits) {
        const int from = all_rows ? 0 : n - 1, rows = n - from;
        _pt0 = g_prof_on ? now_s() : 0;
        for (int t = from; t < n; t++) rmsnorm(xn + (size_t)(t - from) * H, h + (size_t)t * H, m->norm, H, c->eps);
        dw_matmul(logits, xn, rows, &m->head);
        PROF(PF_HEAD);
    }
    if (g_prof_on) { g_pt_fw += now_s() - tfw; g_pc_fw++; }
    kv_prefix_record(&m->kvp, ids, m->pos, n);
    m->pos += n;
    m->forwards++;
    free(h); free(xn); free(tmp);
}

/* The read-out of a prefill, for the logprobs channel (SUBMIT logprobs=k): one ECHO frame per
 * prompt position this prefill feeds, in position order, before any DATA. The logits at position
 * p predict the token at p + 1, so a position's frame carries the log-probability of the token
 * actually there. The first position fed has no predictor among the rows computed here: on a cold
 * prompt it is position 0 (" nan 0"), resumed from a photo `first` is the photo's last logits. */
typedef struct { const char *id; int k; Tok *tok; const float *first; } Echo;
static void echo_frame(const Echo *e, int pos, int token, const float *lo, int vocab) {
    char tail[1024], piece[512];
    coli_logprob_tail(tail, sizeof(tail), lo, vocab, token, e->k);
    int n = tok_decode(e->tok, &token, 1, piece, (int)sizeof(piece));
    if (n < 0) n = 0;
    printf("ECHO %s %d %d%s\n", e->id, n, pos, tail);
    if (n > 0) fwrite(piece, 1, (size_t)n, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

/* A prompt in blocks of ERGO_CHUNK rows (default 2048): the last row's logits, or every row's into
 * all_logits (the teacher-forcing dump). With `echo`, every row goes through the head and is read
 * out as it comes. 0 when a served prompt's STOP or CANCEL stopped it before a block. */
static int prefill(Model *m, const int *ids, int n, float *logits, float *all_logits, const Echo *echo) {
    int chunk = env_int("ERGO_CHUNK", 2048);   /* each block reads nearly every routed expert of a layer once (antirez's
                                                 * GGUF: about 318 GB a block): 801 tokens took 404 s in blocks of 64,
                                                 * 223 s in 512 (CUDA); a block's MoE buffers are 1.4 GB at 2048 */
    if (chunk < 1) chunk = 1;
    const int V = m->c.vocab;
    float *rows = NULL;
    if (echo && !all_logits) {
        rows = xmalloc((size_t)(n < chunk ? n : chunk) * V * sizeof(float), "read-out logits");
        echo_frame(echo, m->pos, ids[0], echo->first, V);
    }
    for (int b = 0; b < n; b += chunk) {
        if (coli_prompt_break()) { free(rows); return 0; }
        const int nb = n - b < chunk ? n - b : chunk;
        if (all_logits) forward(m, ids + b, nb, all_logits + (size_t)b * V, 1);
        else if (rows) {
            const int p0 = m->pos;
            forward(m, ids + b, nb, rows, 1);
            for (int t = 0; t < nb; t++) {
                if (b + t + 1 < n) echo_frame(echo, p0 + t + 1, ids[b + t + 1], rows + (size_t)t * V, V);
                else if (logits) memcpy(logits, rows + (size_t)t * V, (size_t)V * sizeof(float));
            }
        }
        else forward(m, ids + b, nb, b + nb == n ? logits : NULL, 0);
    }
    free(rows);
    if (all_logits && logits) memcpy(logits, all_logits + (size_t)(n - 1) * V, (size_t)V * sizeof(float));
    return 1;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}
typedef struct { float p; int id; } SampleProb;
static int sample_desc(const void *a, const void *b) {
    float pa = ((const SampleProb *)a)->p, pb = ((const SampleProb *)b)->p;
    return (pb > pa) - (pa > pb);
}
static int sample(const float *logits, int vocab, float temperature, float top_p) {
    coli_logit_dump(logits, vocab);
    if (temperature <= 0.0f) return argmax(logits, vocab);
    SampleProb *rank = xmalloc((size_t)vocab * sizeof(SampleProb), "sampling");
    const float top = logits[argmax(logits, vocab)];
    double total = 0.0;
    for (int i = 0; i < vocab; i++) {
        float p = expf((logits[i] - top) / temperature);
        total += p; rank[i].p = p; rank[i].id = i;
    }
    qsort(rank, (size_t)vocab, sizeof(SampleProb), sample_desc);
    double cut = (top_p > 0.0f && top_p < 1.0f) ? top_p * total : total, kept = 0.0;
    int n = 0;
    while (n < vocab && kept < cut) kept += rank[n++].p;
    double draw = ((double)rand() / RAND_MAX) * kept, acc = 0.0;
    int pick = rank[0].id;
    for (int i = 0; i < n; i++) { acc += rank[i].p; if (acc >= draw) { pick = rank[i].id; break; } }
    free(rank);
    return pick;
}

/* ERGO_SPEC (1): drafts from the context itself (n-gram lookup). The token about to be fed and the ones
 * before it end in a run of tokens that occurred earlier; what followed that occurrence is the draft, and
 * one forward of the token and the draft's first k tokens verifies them: each draft token the logits at
 * its place would have produced (greedy: the argmax; sampled: drawn with the target's probability, the
 * next token from the rest of it on a refusal, so the text is drawn from the model's own distribution)
 * is taken, the first one that is not ends the step, and the state is wound back to the taken ones
 * (the KV rows after them are written again later; a sliding layer's ring keeps ERGO_RING_SPARE rows past
 * the window so a refused row never overwrites one the window still reads).
 * A verify of r rows costs more than one row (each row brings experts of its own to read, carry and
 * compute: nearly linear on Ergo), so k is chosen per step for the most positions a second: the expected
 * positions (1 + a + a^2 + ... + a^k, a the measured share of draft tokens taken after a match of that
 * length) over the cost (1 + beta k, beta the measured cost of a row more against a one-row step). No
 * draft is worth it on prose; a reply that copies its context (code edited, a document quoted, a tool
 * call's arguments) takes long runs. */
#define SPEC_KMAX 15
#define SPEC_NMAX 8
typedef struct {
    int on, kmax, nmin;
    double a[SPEC_NMAX + 1];   /* draft tokens taken, by the matched run's length (SPEC_NMAX: that or more) */
    double c1, beta;           /* a one-row step's seconds; a row more's cost as a share of it */
    int *hist; int hcap;
    unsigned long long steps, verifies, drafted, taken, rows;
} Spec;
static Spec g_spec = {.on = -1};
static void spec_init(int vocab_rows_max) {
    if (g_spec.on >= 0) return;
    g_spec.on = env_int("ERGO_SPEC", 1);   /* 2: every draft verified whole (the tests' way to reach the verify) */
    if (g_spec.on < 0) g_spec.on = 0;
    g_spec.kmax = env_int("ERGO_SPEC_K", 8);
    if (g_spec.kmax > SPEC_KMAX) g_spec.kmax = SPEC_KMAX;
    if (g_spec.kmax > vocab_rows_max - 1) g_spec.kmax = vocab_rows_max - 1;
    if (g_spec.kmax < 1) g_spec.on = 0;
    g_spec.nmin = env_int("ERGO_SPEC_MIN", 3);
    if (g_spec.nmin < 1) g_spec.nmin = 1;
    if (g_spec.nmin > SPEC_NMAX) g_spec.nmin = SPEC_NMAX;
    /* priors until measured: a longer matched run is likelier copied on */
    for (int n = 0; n <= SPEC_NMAX; n++) g_spec.a[n] = n < 3 ? 0.3 : n >= SPEC_NMAX ? 0.9 : 0.5 + 0.08 * (n - 3);
    g_spec.beta = 0.8;
}
/* The draft after hist[0..len): the longest run ending hist that occurred before (nmin..SPEC_NMAX tokens),
 * its latest occurrence's continuation, up to kmax tokens and never a stop id; *matched its length. */
static int spec_find(const int *hist, int len, int kmax, int nmin, const int *eos, int n_eos, int *draft, int *matched) {
    *matched = 0;
    if (len < nmin + 1) return 0;
    int best = -1, bestn = 0;
    for (int s = len - 2; s >= nmin - 1 && bestn < SPEC_NMAX; s--) {   /* an earlier run ending at s */
        if (hist[s] != hist[len - 1]) continue;
        int nm = 1;
        while (nm < SPEC_NMAX && s - nm >= 0 && hist[s - nm] == hist[len - 1 - nm]) nm++;
        if (nm > bestn) { bestn = nm; best = s; }
    }
    if (bestn < nmin) return 0;
    int k = 0;
    for (int j = best + 1; j < len && k < kmax; j++) {
        int stop = 0;
        for (int i = 0; i < n_eos; i++) stop |= hist[j] == eos[i];
        if (stop) break;
        draft[k++] = hist[j];
    }
    *matched = bestn;
    return k;
}
/* how many of a k-token draft to verify: the k with the most expected positions a unit of time, 0 for none */
static int spec_choose(int k, int matched) {
    const double a = g_spec.a[matched < SPEC_NMAX ? matched : SPEC_NMAX];
    double best = 1.02, e = 1, p = 1;   /* a draft must beat a plain step by 2% */
    int pick = 0;
    for (int j = 1; j <= k; j++) {
        p *= a; e += p;
        const double v = e / (1 + g_spec.beta * j);
        if (v > best) { best = v; pick = j; }
    }
    return pick;
}
/* the sampling distribution's probability of token d (sample's temperature and top_p) */
static double sample_prob(const float *logits, int vocab, float temperature, float top_p, int d) {
    SampleProb *rank = xmalloc((size_t)vocab * sizeof(SampleProb), "sampling");
    const float top = logits[argmax(logits, vocab)];
    double total = 0.0, pd = 0.0;
    for (int i = 0; i < vocab; i++) { float p = expf((logits[i] - top) / temperature); total += p; rank[i].p = p; rank[i].id = i; }
    qsort(rank, (size_t)vocab, sizeof(SampleProb), sample_desc);
    double cut = (top_p > 0.0f && top_p < 1.0f) ? top_p * total : total, kept = 0.0;
    int n = 0;
    while (n < vocab && kept < cut) kept += rank[n++].p;
    for (int i = 0; i < n; i++) if (rank[i].id == d) { pd = rank[i].p / kept; break; }
    free(rank);
    return pd;
}
/* sample's draw without token x (a refused draft token: the rest of the target's distribution) */
static int sample_without(float *logits, int vocab, float temperature, float top_p, int x) {
    if (x < 0 || temperature <= 0.0f) return sample(logits, vocab, temperature, top_p);
    const float keep = logits[x];
    logits[x] = -INFINITY;
    const int t = sample(logits, vocab, temperature, top_p);
    logits[x] = keep;
    return t;
}
/* Feed token t (drawn from *logits) and refill *logits for the position after: one row, or t and a draft
 * verified (above). The draft tokens taken go to out (each one's logits dumped as sample dumps them),
 * at most room of them; returns their count. *refused: a sampled draft token the next draw leaves out, -1. */
static int spec_step(Model *m, int t, float *logits, float temperature, float top_p, const int *eos, int n_eos,
                     int room, int *out, int *refused) {
    *refused = -1;
    const int V = m->c.vocab, p0 = m->pos;
    int draft[SPEC_KMAX], k = 0, matched = 0;
    if (g_spec.on > 0 && room > 0 && m->kvp.fed && m->kvp.len == p0) {
        if (g_spec.hcap < p0 + 1) { free(g_spec.hist); g_spec.hcap = m->ctx + 1; g_spec.hist = xmalloc((size_t)g_spec.hcap * sizeof(int), "spec history"); }
        memcpy(g_spec.hist, m->kvp.fed, (size_t)p0 * sizeof(int));
        g_spec.hist[p0] = t;
        const int kmax = room < g_spec.kmax ? room : g_spec.kmax;
        k = spec_find(g_spec.hist, p0 + 1, kmax, g_spec.nmin, eos, n_eos, draft, &matched);
        if (p0 + 1 + k > m->ctx) k = m->ctx - p0 - 1;
        if (k > 0 && g_spec.on == 1) k = spec_choose(k, matched);
    }
    g_spec.steps++;
    const double t0 = now_s();
    if (!k) {
        prefill(m, &t, 1, logits, NULL, NULL);
        const double dt = now_s() - t0;
        g_spec.c1 = g_spec.c1 > 0 ? 0.9 * g_spec.c1 + 0.1 * dt : dt;
        return 0;
    }
    int rows[SPEC_KMAX + 1];
    rows[0] = t;
    memcpy(rows + 1, draft, (size_t)k * sizeof(int));
    float *L = xmalloc((size_t)(k + 1) * V * sizeof(float), "verify logits");
    forward(m, rows, k + 1, L, 1);
    int got = 0;
    for (; got < k; got++) {
        float *li = L + (size_t)got * V;
        const int d = draft[got];
        int ok;
        if (temperature <= 0.0f) ok = argmax(li, V) == d;
        else ok = (double)rand() / RAND_MAX < sample_prob(li, V, temperature, top_p, d);
        if (!ok) { if (temperature > 0.0f) *refused = d; break; }
        coli_logit_dump(li, V);
        out[got] = d;
    }
    memcpy(logits, L + (size_t)got * V, (size_t)V * sizeof(float));
    free(L);
    /* the state wound back to t and the taken tokens */
    m->pos = p0 + 1 + got;
    if (m->kvp.len > m->pos) m->kvp.len = m->pos;
    const double dt = now_s() - t0;
    if (g_spec.c1 > 0) {
        const double b = (dt / g_spec.c1 - 1) / k;
        g_spec.beta = 0.8 * g_spec.beta + 0.2 * (b > 0 ? b : 0);
    }
    double *a = &g_spec.a[matched < SPEC_NMAX ? matched : SPEC_NMAX];
    for (int j = 0; j < (got < k ? got + 1 : k); j++) *a = 0.9 * *a + 0.1 * (j < got ? 1.0 : 0.0);
    g_spec.verifies++; g_spec.drafted += (unsigned long long)k; g_spec.taken += (unsigned long long)got;
    g_spec.rows += (unsigned long long)(k + 1);
    return got;
}

/* ---------------------------------------------------------------- photos ---- */

/* SUBMIT pin=1: a photo of the state at the end of this prompt, so that the prompts that begin
 * with it (the options of a closed question) resume from there (pin_pool.h). A global layer keeps
 * K/V rows by position, which nothing after the photo writes below it: the photo holds only the
 * ids, and kv_prefix_holds() says the rows are still the photo's. A sliding layer keeps a RING,
 * which every option overwrites: its keys, values and positions are copied in and back. */
typedef struct {
    int n_layers;
    int rows[ERGO_MAX_LAYERS];               /* 0: a global layer */
    size_t kd[ERGO_MAX_LAYERS];
    float *K[ERGO_MAX_LAYERS], *V[ERGO_MAX_LAYERS];
    int *ring_pos[ERGO_MAX_LAYERS];
} PinState;

static ColiPinPool g_pins;

static void pin_state_free(void *v) {
    PinState *st = (PinState *)v;
    if (!st) return;
    for (int li = 0; li < st->n_layers; li++) { free(st->K[li]); free(st->V[li]); free(st->ring_pos[li]); }
    free(st);
}
/* the rings into `st` (allocated on first use); NULL when memory runs out: a photo is an
 * optimisation, never the reason a request fails */
static PinState *pin_state_save(Model *m, PinState *st) {
    Cfg *c = &m->c;
    if (st && st->n_layers != c->n_layers) { pin_state_free(st); st = NULL; }
    if (!st) {
        st = calloc(1, sizeof(*st));
        if (!st) return NULL;
        st->n_layers = c->n_layers;
        for (int li = 0; li < c->n_layers; li++) {
            if (c->global[li]) continue;
            Layer *l = &m->L[li];
            st->rows[li] = l->rows;
            st->kd[li] = (size_t)l->rows * c->kv_heads * c->head_dim;
            st->K[li] = malloc(st->kd[li] * sizeof(float));
            st->V[li] = malloc(st->kd[li] * sizeof(float));
            st->ring_pos[li] = malloc((size_t)l->rows * sizeof(int));
            if (!st->K[li] || !st->V[li] || !st->ring_pos[li]) { pin_state_free(st); return NULL; }
        }
    }
    for (int li = 0; li < c->n_layers; li++) {
        if (!st->rows[li]) continue;
        Layer *l = &m->L[li];
        memcpy(st->K[li], l->K, st->kd[li] * sizeof(float));
        memcpy(st->V[li], l->V, st->kd[li] * sizeof(float));
        memcpy(st->ring_pos[li], l->ring_pos, (size_t)l->rows * sizeof(int));
    }
    return st;
}
static int pin_state_load(Model *m, const PinState *st) {
    Cfg *c = &m->c;
    if (!st || st->n_layers != c->n_layers) return 0;
    for (int li = 0; li < c->n_layers; li++)
        if (st->rows[li] != (c->global[li] ? 0 : m->L[li].rows)) return 0;
    for (int li = 0; li < c->n_layers; li++) {
        if (!st->rows[li]) continue;
        Layer *l = &m->L[li];
        memcpy(l->K, st->K[li], st->kd[li] * sizeof(float));
        memcpy(l->V, st->V[li], st->kd[li] * sizeof(float));
        memcpy(l->ring_pos, st->ring_pos[li], (size_t)l->rows * sizeof(int));
    }
    return 1;
}
static void pin_save(Model *m, const int *ids, int n, const float *logits) {
    coli_pin_pool_init(&g_pins, m->c.vocab);
    ColiPin *k = coli_pin_store(&g_pins, ids, n, logits);
    if (!k) return;
    PinState *st = pin_state_save(m, (PinState *)k->state);
    if (!st) { k->state = NULL; k->len = 0; return; }   /* without its rings it would lie */
    k->state = st;
    fprintf(stderr, "[PIN] photo of %d tokens\n", n);
    fflush(stderr);
}
/* The deepest photo that is a strict prefix of this prompt and whose rows the state still holds,
 * put back; its length and its logits (the predictor of the first fresh token), or 0. A photo
 * whose rows are gone is released and the next deepest tried. */
static int pin_restore(Model *m, const int *ids, int n, const float **logit) {
    *logit = NULL;
    int s = coli_pin_best(&g_pins, ids, n);
    while (s >= 0) {
        ColiPin *k = &g_pins.slot[s];
        if (k->logit && kv_prefix_holds(&m->kvp, k->ids, k->len) && pin_state_load(m, (const PinState *)k->state)) {
            m->pos = k->len;
            kv_prefix_clear(&m->kvp);
            kv_prefix_record(&m->kvp, k->ids, 0, k->len);
            *logit = k->logit;
            coli_pin_touch(&g_pins, s);
            return k->len;
        }
        fprintf(stderr, "[PIN] released the photo of %d tokens: the state no longer holds it\n", k->len);
        k->len = 0;
        pin_state_free(k->state);
        k->state = NULL;
        s = coli_pin_best(&g_pins, ids, n);
    }
    return 0;
}

/* ------------------------------------------------------------------ serve ---- */

static const ColiServeWireProfile ergo_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,
    .max_extension_bytes = 0,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
    .allow_extension_bytes = 1,
};

static void serve_line(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stdout, format, args);
    va_end(args);
    fflush(stdout);
}
/* the dashboard's grid: rows are the MoE layers, columns the routed experts */
static void serve_emap(Model *m) {
    Cfg *c = &m->c;
    int rows = 0;
    for (int li = 0; li < c->n_layers; li++) rows += c->moe[li];
    const int cols = c->n_experts;
    if (!rows || cols < 1) { serve_line("EMAP 0 0 \n"); return; }
    char *hex = xmalloc((size_t)rows * cols * 2 + 1, "emap");
    int w = 0;
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        for (int e = 0; e < cols; e++) {
            int byte = (m->cache[li].by_expert[e] >= 0) << 6;
            hex[w++] = "0123456789abcdef"[byte >> 4];
            hex[w++] = "0123456789abcdef"[byte & 15];
        }
    }
    hex[w] = 0;
    serve_line("EMAP %d %d %s\n", rows, cols, hex);
    free(hex);
}
static void serve_hits(Model *m) {
    Cfg *c = &m->c;
    int rows = 0;
    for (int li = 0; li < c->n_layers; li++) rows += c->moe[li];
    const int cols = c->n_experts > 0 ? c->n_experts : 1, nb = (rows * cols + 7) / 8;
    int bit = 0;
    uint8_t *bitmap = xcalloc((size_t)nb, 1, "hits bitmap");
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        for (int e = 0; e < cols; e++, bit++)
            if (m->ehit[li][e]) { bitmap[bit >> 3] |= (uint8_t)(1 << (bit & 7)); m->ehit[li][e] = 0; }
    }
    char *hex = xmalloc((size_t)nb * 2 + 1, "hits hex");
    for (int b = 0; b < nb; b++) {
        hex[2 * b] = "0123456789abcdef"[bitmap[b] >> 4];
        hex[2 * b + 1] = "0123456789abcdef"[bitmap[b] & 15];
    }
    hex[2 * nb] = 0;
    serve_line("HITS %d %d %s\n", rows, cols, hex);
    free(hex); free(bitmap);
}
/* max_tokens is a ceiling; generation needs at least one free position. A read-only request
 * (max_tokens=0, legal only with logprobs) generates nothing, so its prompt may fill the context. */
static int serve_budget(int prompt, int requested, int context, int logprobs) {
    if (prompt < 1 || prompt > context) return -1;
    int budget = requested > 0 ? requested : (logprobs > 0 ? 0 : 256);
    int room = context - prompt;
    if (budget > 0 && room == 0) return -1;
    return budget < room ? budget : room;
}
/* decode0: when the request's decode began, DONE's tok_s being the decode rate */
typedef struct { double started, decode0, disk0, expert0, attn0; uint64_t hits0, miss0, fw0; int n_prompt, budget; } ErgoReq;

/* a served prompt reads its STOP or CANCEL between two blocks: control 1 CANCEL, 2 STOP */
static int ergo_prompt_poll(ColiPromptBreak *b) {
    while (!b->control && !b->eof && coli_serve_stdin_ready()) {
        ColiServeCommand control;
        ColiServeReadResult inner = coli_serve_read_command(stdin, &ergo_wire, &control);
        if (inner == COLI_SERVE_READ_EOF) { b->eof = 1; break; }
        if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, b->id)) b->control = 1;
        else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, b->id)) b->control = 2;
        else if (control.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
        coli_serve_command_dispose(&control);
    }
    return b->control;
}

/* A short request between two turns of the conversation (park.h): every layer's first K and V
 * rows (a sliding layer's ring rows) and their positions kept apart; the next request brings them
 * back, keeps them parked or drops them. */
static ColiPark g_ergo_park;
static ColiParkPart *ergo_park_parts(Model *m, int *n_out) {
    Cfg *c = &m->c; int n = 0;
    const size_t row = (size_t)c->kv_heads * c->head_dim * sizeof(float);
    ColiParkPart *p = malloc(sizeof *p * ((size_t)c->n_layers * 3));
    if (!p) { *n_out = 0; return NULL; }
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        p[n++] = coli_park_rows(l->K, row, l->rows);
        p[n++] = coli_park_rows(l->V, row, l->rows);
        p[n++] = coli_park_rows(l->ring_pos, sizeof(int), l->rows);
    }
    *n_out = n;
    return p;
}
static int ergo_park(Model *m, int np, int max_tok) {
    int n = coli_park_rows_for(&g_ergo_park, &m->kvp, m->pos, np, max_tok, 16), k = 0;
    if (!n) return 0;
    ColiParkPart *p = ergo_park_parts(m, &k);
    int ok = p && coli_park_save(&g_ergo_park, &m->kvp, m->pos, p, k, n);
    free(p);
    return ok ? n : 0;
}
static void ergo_unpark(Model *m) {
    if (!g_ergo_park.on) return;
    int k = 0;
    ColiParkPart *p = ergo_park_parts(m, &k);
    if (!(p && coli_park_restore(&g_ergo_park, &m->kvp, &m->pos, m->pos, 16, p, k))) coli_park_free(&g_ergo_park);
    free(p);
}
static void ergo_park_decide(Model *m, const int *ids, int np, int max_tok) {
    int d = coli_park_decide(&g_ergo_park, &m->kvp, ids, np, max_tok, 16);
    if (d > 0) ergo_unpark(m);
    else if (d < 0) coli_park_free(&g_ergo_park);
}

/* ---- every prompt read, kept by content for later requests (prefix_store.h) -----------------
 * Three of four layers attend a sliding window kept as a ring, which cannot be wound back: the
 * slot resumes only from the end of what it holds. The store keeps the global layers' K/V rows and
 * positions in blocks named by their tokens, shared by every prompt that starts with them, and
 * checkpoints of the sliding layers' rings where a turn ends (right after its <ctrl100>): an
 * agent's new conversation on the same system prompt, or one back after another took the slot,
 * takes the deepest checkpoint its prompt starts with. COLI_PREFIX_STORE=0 or COLI_KV_PREFIX=0 off.
 * Not for a read-out (logprobs). */
#include "prefix_store.h"
static ColiPrefixStore g_ergo_ps;
static int g_ergo_ps_init;
static int ergo_ps_on(void) {
    if (!g_ergo_ps_init) {
        const char *e = getenv("COLI_KV_PREFIX");
        g_ergo_ps_init = 1;
        /* blocks of 32 tokens unless COLI_PREFIX_STORE_BLOCK says otherwise: a prompt token costs Ergo a
         * third of a second, and with the engines' 256 a conversation under 256 tokens kept no checkpoint
         * (a tool call's next turn read its 156 tokens again: 86.8 s) */
        if (!getenv("COLI_PREFIX_STORE_BLOCK")) setenv("COLI_PREFIX_STORE_BLOCK", "32", 0);
        coli_ps_init_env(&g_ergo_ps, e && *e == '0', compat_mem_available_gb() * 1024.0);
    }
    return g_ergo_ps.on;
}
static int ergo_ps_parts(Model *m, ColiPsPart *parts) {
    Cfg *c = &m->c; int n = 0;
    const size_t row = (size_t)c->kv_heads * c->head_dim * sizeof(float);
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        if (!c->global[li]) continue;
        parts[n++] = (ColiPsPart){l->K, row, l->rows, 1, 0, 1};
        parts[n++] = (ColiPsPart){l->V, row, l->rows, 1, 0, 1};
        parts[n++] = (ColiPsPart){l->ring_pos, sizeof(int), l->rows, 1, 0, 1};
    }
    return n;
}
typedef struct { float **K, **V; int **rp; int n_layers, rows; } ErgoPsState;   /* rows: the ring rows kept, min(P, window) */
static void ergo_ps_state_free(void *v) {
    ErgoPsState *x = (ErgoPsState *)v;
    if (!x) return;
    for (int i = 0; i < x->n_layers; i++) { if (x->K) free(x->K[i]); if (x->V) free(x->V[i]); if (x->rp) free(x->rp[i]); }
    free(x->K); free(x->V); free(x->rp); free(x);
}
static ErgoPsState *ergo_ps_state_save(Model *m, size_t *bytes) {
    Cfg *c = &m->c; const int L = c->n_layers;
    ErgoPsState *x = (ErgoPsState *)calloc(1, sizeof *x);
    if (!x) return NULL;
    x->n_layers = L;
    /* a prompt shorter than the window wrote its first P slots only: those are the checkpoint (a full
     * ring is 201 MB on Ergo's 48 sliding layers) */
    x->rows = c->window;
    for (int li = 0; li < L; li++) if (!c->global[li]) { x->rows = m->pos < m->L[li].rows ? m->pos : m->L[li].rows; break; }
    int ok = (x->K = (float **)calloc((size_t)L, sizeof(float *))) && (x->V = (float **)calloc((size_t)L, sizeof(float *))) &&
             (x->rp = (int **)calloc((size_t)L, sizeof(int *)));
    *bytes = sizeof *x;
    for (int li = 0; ok && li < L; li++) {
        Layer *l = &m->L[li];
        if (c->global[li]) continue;
        const int R = x->rows < l->rows ? x->rows : l->rows;
        const size_t kb = (size_t)R * c->kv_heads * c->head_dim * sizeof(float), rb = (size_t)R * sizeof(int);
        ok = (x->K[li] = (float *)malloc(kb ? kb : 1)) && (x->V[li] = (float *)malloc(kb ? kb : 1)) && (x->rp[li] = (int *)malloc(rb ? rb : 1));
        if (!ok) break;
        memcpy(x->K[li], l->K, kb); memcpy(x->V[li], l->V, kb); memcpy(x->rp[li], l->ring_pos, rb);
        *bytes += 2 * kb + rb;
    }
    if (!ok) { ergo_ps_state_free(x); return NULL; }
    return x;
}
static void ergo_ps_save(Model *m, const int *ids, int P) {
    if (!ergo_ps_on() || P < g_ergo_ps.B || m->kvp.tainted || m->pos != P) return;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)3 * m->c.n_layers * sizeof *parts + 1);
    if (!parts) return;
    const int np = ergo_ps_parts(m, parts);
    size_t sb = 0;
    ErgoPsState *st = ergo_ps_state_save(m, &sb);
    if (st) coli_ps_save(&g_ergo_ps, ids, P, parts, np, st, sb, ergo_ps_state_free, compat_mem_available_gb() * 1024.0);
    free(parts);
}
static int ergo_ps_take(Model *m, const int *ids, int np, int held) {
    if (!ergo_ps_on() || np < 2) return 0;
    Cfg *c = &m->c;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)3 * c->n_layers * sizeof *parts + 1);
    if (!parts) return 0;
    const int nparts = ergo_ps_parts(m, parts);
    if (!coli_ps_layout(&g_ergo_ps, parts, nparts)) { free(parts); return 0; }
    ColiPsHit h;
    const int P = coli_ps_lookup(&g_ergo_ps, ids, np, np - 1, 1, &h);
    const ErgoPsState *x = P > 0 && h.ck >= 0 ? (const ErgoPsState *)g_ergo_ps.ck[h.ck].state : NULL;
    if (P <= held + coli_ps_min_gain(&g_ergo_ps) || !x || x->n_layers != c->n_layers || !coli_ps_parts_hold(parts, nparts, P)) {
        coli_ps_hit_free(&h); free(parts); return 0;
    }
    coli_ps_load(&g_ergo_ps, &h, parts, nparts);
    free(parts);
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        if (c->global[li] || !x->K[li]) continue;
        const int R = x->rows < l->rows ? x->rows : l->rows;
        const size_t kb = (size_t)R * c->kv_heads * c->head_dim * sizeof(float);
        memcpy(l->K, x->K[li], kb); memcpy(l->V, x->V[li], kb);
        memcpy(l->ring_pos, x->rp[li], (size_t)R * sizeof(int));
        for (int r = R; r < l->rows; r++) l->ring_pos[r] = -1;   /* slots the checkpoint's prompt never wrote */
    }
    m->pos = P;
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp, ids, 0, P);
    if (getenv("COLI_PREFIX_LOG")) {
        fprintf(stderr, "[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d and a checkpoint; the slot held %d)\n",
                P, np, h.depth, g_ergo_ps.B, held);
        fflush(stderr);
    }
    coli_ps_hit_free(&h);
    return P;
}
/* where a prompt read from `from` keeps checkpoints: right after a turn's <ctrl100> */
static int ergo_ps_marks(Tok *T, const int *ids, int np, int from, int *marks) {
    static int close = -2;
    if (close == -2) close = tok_id_of(T, "<ctrl100>");
    if (close < 0 || !ergo_ps_on()) return 0;
    return coli_ps_marks_ex(ids, np, from, g_ergo_ps.B, &close, 1, 1, marks);
}

/* A request's prompt into the caches: its tokens, the budget, the prefix reuse and the photos,
 * ACCEPT, the prefill and its read-out. 1 with the logits after the prompt; 0 when the request
 * ended here, its ERROR written and its command disposed. */
static int ergo_serve_start(Model *m, Tok *tokenizer, ColiServeCommand *cmd, int *ids, float *logits, ErgoReq *rq) {
    double started = now_s();
    double disk0 = m->t_disk, expert0 = m->t_expert, attn0 = m->t_attn;
    uint64_t hits0 = m->hits, miss0 = m->miss, fw0 = m->forwards;
    int n_prompt = tok_encode(tokenizer, (const char *)cmd->payload, (int)cmd->payload_bytes, ids, m->ctx + 1);
    int budget = serve_budget(n_prompt, cmd->max_tokens, m->ctx, cmd->logprobs);
    if (budget < 0) {
        char message[160];
        snprintf(message, sizeof(message), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                 n_prompt, cmd->max_tokens, m->ctx);
        coli_serve_write_error(stdout, cmd->id, n_prompt < 1 ? "EMPTY_PROMPT" : message);
        coli_serve_command_dispose(cmd);
        return 0;
    }
    /* Where this prompt starts. A chat client resends the whole transcript: when it begins with
     * the ids the state was built from, only the tail is fed (COLI_KV_PREFIX=0 off). A photo
     * (pin=1 earlier) resumes a prompt that begins with it. With the read-out on (logprobs=k)
     * only a photo will do: a live prefix comes with no predictor for its positions. */
    ergo_park_decide(m, ids, n_prompt, cmd->max_tokens);
    const int prefix_on = env_int("COLI_KV_PREFIX", 1) != 0;
    int reuse = 0;
    const float *pin_logit = NULL;
    if (cmd->logprobs > 0) reuse = pin_restore(m, ids, n_prompt, &pin_logit);
    else {
        reuse = prefix_on ? kv_prefix_reuse(&m->kvp, ids, n_prompt) : 0;
        if (!reuse) reuse = pin_restore(m, ids, n_prompt, &pin_logit);
        int got = ergo_ps_take(m, ids, n_prompt, reuse);
        if (got) { reuse = got; pin_logit = NULL; }
    }
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] %s %d of %d prompt tokens%s\n", reuse ? "reusing" : "no reuse,", reuse, n_prompt,
                pin_logit ? " (photo)" : "");
    if (!reuse) {
        int parked = ergo_park(m, n_prompt, cmd->max_tokens);
        model_reset_rows(m, parked ? parked : g_ergo_park.on ? g_ergo_park.n : -1);
    }
    coli_serve_write_accept(stdout, cmd->id, n_prompt);
    Echo echo = { cmd->id, cmd->logprobs, tokenizer, pin_logit };
    ColiPromptBreak brk = { .poll = ergo_prompt_poll, .id = cmd->id };
    if (cmd->logprobs == 0) g_coli_prompt_break = &brk;
    int read = 1, at = reuse;
    if (cmd->logprobs == 0) {   /* in pieces where its turns end, each kept (ergo_ps_save) */
        int marks[2], nm = ergo_ps_marks(tokenizer, ids, n_prompt, reuse, marks);
        for (int k = 0; k < nm && read; k++) {
            read = prefill(m, ids + at, marks[k] - at, logits, NULL, NULL);
            if (read) { at = marks[k]; ergo_ps_save(m, ids, at); }
        }
    }
    if (read) read = prefill(m, ids + at, n_prompt - at, logits, NULL, cmd->logprobs > 0 ? &echo : NULL);
    g_coli_prompt_break = NULL;
    if (!read) {
        /* what was read stays the conversation's state: a request that sends it again reuses it */
        coli_prompt_break_log(brk.control == 1, m->kvp.len, n_prompt);
        if (brk.control == 1) coli_serve_write_error(stdout, cmd->id, "CANCELLED");
        else {
            ColiServeDone done = { 0, 0.0, 0.0, rss_gb(), n_prompt, 0 };
            coli_serve_write_done(stdout, cmd->id, &done);
        }
        fflush(stdout);
        coli_serve_command_dispose(cmd);
        return 0;
    }
    if (cmd->pin) pin_save(m, ids, n_prompt, logits);
    rq->started = started; rq->decode0 = now_s(); rq->disk0 = disk0; rq->expert0 = expert0; rq->attn0 = attn0;
    rq->hits0 = hits0; rq->miss0 = miss0; rq->fw0 = fw0; rq->n_prompt = n_prompt; rq->budget = budget;
    return 1;
}

static void serve_loop(Model *m, Tok *tokenizer, const char *dir) {
    Cfg *c = &m->c;
    coli_serve_stdio_init();
    int eos[8];
    int n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    coli_serve_write_ready_caps(stdout, rss_gb(), "vision=0");
    serve_emap(m);
    float *logits = xmalloc((size_t)c->vocab * sizeof(float), "logits");
    int *ids = xmalloc(((size_t)m->ctx + 1) * sizeof(int), "prompt ids");
    for (;;) {
        ColiServeCommand command;
        ColiServeReadResult result = coli_serve_read_command(stdin, &ergo_wire, &command);
        if (result == COLI_SERVE_READ_EOF || result == COLI_SERVE_READ_BAD_FRAME) break;
        if (result == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, command.id, "out of memory"); break; }
        if (result == COLI_SERVE_READ_BAD_REQUEST) {
            if (command.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, command.id, "bad submit header");
            coli_serve_command_dispose(&command);
            continue;
        }
        if (command.kind == COLI_SERVE_COMMAND_IMAGE) {
            coli_serve_write_error(stdout, command.id, "Ergo reads text only");
            coli_serve_command_dispose(&command);
            continue;
        }
        if (command.kind != COLI_SERVE_COMMAND_SUBMIT) {
            if (command.kind == COLI_SERVE_COMMAND_CANCEL) coli_serve_write_error(stdout, command.id, "NOT_FOUND");
            coli_serve_command_dispose(&command);
            continue;
        }
        ErgoReq rq;
        if (!ergo_serve_start(m, tokenizer, &command, ids, logits, &rq)) continue;
        int emitted = 0, limited = 1, cancelled = 0, done_early = 0, refused = -1;
        char piece[512];
        spec_init(SPEC_KMAX + 1);
        const unsigned long long sv0 = g_spec.verifies, st0 = g_spec.taken, sd0 = g_spec.drafted;
        while (emitted < rq.budget && !cancelled && !done_early) {
            int token = sample_without(logits, c->vocab, command.temperature, command.top_p, refused);
            int stop = 0;
            for (int i = 0; i < n_eos; i++) if (token == eos[i]) stop = 1;
            if (stop) { limited = 0; break; }
            int written = tok_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
            if (written > 0) {
                if (command.logprobs > 0) {
                    char tail[1024];
                    coli_logprob_tail(tail, sizeof(tail), logits, c->vocab, token, command.logprobs);
                    coli_serve_write_data_lp(stdout, command.id, piece, (size_t)written, tail);
                } else coli_serve_write_data(stdout, command.id, piece, (size_t)written);
            }
            emitted++;
            while (coli_serve_stdin_ready()) {
                ColiServeCommand control;
                ColiServeReadResult inner = coli_serve_read_command(stdin, &ergo_wire, &control);
                if (inner == COLI_SERVE_READ_EOF) { done_early = 1; break; }
                if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, command.id)) cancelled = 1;
                else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, command.id)) { limited = 0; done_early = 1; }
                else if (control.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
                coli_serve_command_dispose(&control);
            }
            if (cancelled || done_early || emitted >= rq.budget) break;
            if (command.logprobs > 0) { prefill(m, &token, 1, logits, NULL, NULL); continue; }   /* a logprob tail a token */
            int out[SPEC_KMAX];
            const int got = spec_step(m, token, logits, command.temperature, command.top_p, eos, n_eos, rq.budget - emitted, out, &refused);
            for (int j = 0; j < got; j++) {   /* the draft tokens the step took (never a stop id) */
                written = tok_decode(tokenizer, &out[j], 1, piece, (int)sizeof(piece));
                if (written > 0) coli_serve_write_data(stdout, command.id, piece, (size_t)written);
                emitted++;
            }
        }
        if (cancelled) {
            coli_serve_write_error(stdout, command.id, "CANCELLED");
            coli_serve_command_dispose(&command);
            continue;
        }
        const double now = now_s(), wall = now - rq.started, dec = now - rq.decode0;   /* the turn; its decode, for tok_s */
        uint64_t th = m->hits - rq.hits0, tm = m->miss - rq.miss0;
        ColiServeDone done = { emitted, dec > 0 ? emitted / dec : 0.0,
                               (th + tm) ? 100.0 * th / (double)(th + tm) : 0.0, rss_gb(), rq.n_prompt, limited };
        coli_serve_write_done(stdout, command.id, &done);
        if (g_spec.verifies > sv0)
            fprintf(stderr, "[ergo] drafts: %llu verified, %llu of %llu draft tokens taken, %d tokens\n",
                    g_spec.verifies - sv0, g_spec.taken - st0, g_spec.drafted - sd0, emitted);
        serve_line("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %llu\n", wall, rq.n_prompt, emitted,
                   m->t_disk - rq.disk0, 0.0, m->t_expert - rq.expert0, m->t_attn - rq.attn0, 0.0,
                   (unsigned long long)(m->forwards - rq.fw0));
        /* the conversation as the turn left it, for its next turn after another took the slot */
        if (command.logprobs == 0) {
            const char *mn = getenv("COLI_PARK_MIN");
            const int least = mn && atoi(mn) > 0 ? atoi(mn) : 1024;
            if (m->pos >= least && m->kvp.len == m->pos) ergo_ps_save(m, m->kvp.fed, m->pos);
        }
        serve_hits(m);
        serve_emap(m);
        coli_serve_command_dispose(&command);
    }
    coli_ps_report(&g_ergo_ps);
    free(ids); free(logits);
}

static int parse_ids(const char *text, int *out, int cap) {
    int n = 0;
    const char *p = text;
    while (*p && n < cap) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n') p++;
        if (!*p) break;
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int)v;
        p = end;
    }
    return n;
}
static int is_dir(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 && S_ISDIR(sb.st_mode);
}

int main(int argc, char **argv) {
    coli_env_sycl_aliases();   /* a SYCL build: COLI_SYCL<x> is read as COLI_CUDA<x>; first, before the OpenMP re-exec */
    coli_omp_tune_threads("ergo");
    coli_env_check(CE_ERGO, "ergo");
    coli_env_dump(CE_ERGO, "ergo");
    /* By hand and in the tests: ergo <dir> [--ids "..." | --prompt "..."] [--ngen N] [--cap N] */
    const char *dir = getenv("SNAP");
    int cap = env_int("ERGO_CAP", 0);
    const char *ids_text = NULL, *prompt = NULL;
    int ngen = 32;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_text = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--ngen") && i + 1 < argc) ngen = coli_arg_int(argv[++i], "--ngen");
        else if (!strcmp(argv[i], "--cap") && i + 1 < argc) cap = coli_arg_int(argv[++i], "--cap");
        else if (is_dir(argv[i])) dir = argv[i];
        else cap = coli_arg_int(argv[i], "cache/layer");
    }
    if (!dir) {
        fprintf(stderr, "usage: %s <model dir> [--ids \"1 2 3\" | --prompt TEXT] [--ngen N] [--cap N]\n", argv[0]);
        return 2;
    }
    Model *m = xcalloc(1, sizeof(Model), "model");
    double t0 = now_s();
    model_load(m, dir, cap);   /* cap <= 0: sized from the RAM the dense part leaves (model_load) */
    Cfg *c = &m->c;
    rope_init(c);
    ergo_telemetry_init(dir, c);
    int glob = 0, shown_cap = 0;
    for (int i = 0; i < c->n_layers; i++) { glob += c->global[i]; if (c->moe[i] && !shown_cap) shown_cap = m->cache[i].cap; }
    fprintf(stderr, "[ergo] %d layers (%d sliding window %d, %d global), %d experts top-%d, cache %d/layer, "
                    "dense %s, ctx %d -- loaded in %.2fs\n",
            c->n_layers, c->n_layers - glob, c->window, glob, c->n_experts, c->topk, shown_cap,
            g_dense_bits == 0 ? "bf16" : g_dense_bits == 8 ? "int8" : "f32", m->ctx, now_s() - t0);

    char tok_path[4096];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", dir);
    const int have_tok = access(tok_path, R_OK) == 0;
    Tok tokenizer;
    if (have_tok) tok_load(&tokenizer, tok_path);
    const char *seed = getenv("SEED");
    srand(seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)time(NULL));

    if (env_int("SERVE", 0)) {
        if (!have_tok) { fprintf(stderr, "[ergo] SERVE needs %s\n", tok_path); return 1; }
        const char *ks = getenv("KV_SLOTS");
        if (ks && *ks && atoi(ks) > 1)
            fprintf(stderr, "[ergo] KV_SLOTS=%s: this engine serves one conversation at a time; the others wait\n", ks);
        serve_loop(m, &tokenizer, dir);
        return 0;
    }
    int *ids = xmalloc(((size_t)m->ctx + 1) * sizeof(int), "ids");
    int n = 0;
    if (ids_text) n = parse_ids(ids_text, ids, m->ctx);
    else if (prompt && have_tok) n = tok_encode(&tokenizer, prompt, (int)strlen(prompt), ids, m->ctx);
    else { fprintf(stderr, "[ergo] give --ids, or --prompt with a tokenizer.json in the model dir\n"); return 2; }
    if (n < 1) { fprintf(stderr, "[ergo] empty prompt\n"); return 2; }
    if (n + ngen > m->ctx) { fprintf(stderr, "[ergo] prompt + ngen exceed the context %d\n", m->ctx); return 2; }
    float *logits = xmalloc((size_t)c->vocab * sizeof(float), "logits");
    const char *dump = getenv("ERGO_LOGITS");
    float *all = dump ? xmalloc((size_t)n * c->vocab * sizeof(float), "all logits") : NULL;
    double tp = now_s();
    prefill(m, ids, n, logits, all, NULL);
    double prefill_s = now_s() - tp;
    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f || fwrite(all, sizeof(float), (size_t)n * c->vocab, f) != (size_t)n * c->vocab) {
            fprintf(stderr, "[ergo] cannot write %s\n", dump); return 1;
        }
        fclose(f);
    }
    float temperature = getenv("COLI_TEMP") ? (float)atof(getenv("COLI_TEMP")) : 0.0f;
    int eos[8], n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    double td = now_s();
    int produced = 0, refused = -1;
    char piece[512];
    spec_init(SPEC_KMAX + 1);
    for (int g = 0; g < ngen;) {
        int token = sample_without(logits, c->vocab, temperature, 1.0f, refused);
        int stop = 0, out[SPEC_KMAX], got = 0;
        for (int i = 0; i < n_eos; i++) stop |= token == eos[i];
        for (int j = -1; j < got; j++) {   /* the token, then the draft tokens the step took */
            const int tk = j < 0 ? token : out[j];
            if (have_tok && !ids_text) {
                int w = tok_decode(&tokenizer, &tk, 1, piece, (int)sizeof(piece));
                fwrite(piece, 1, (size_t)(w > 0 ? w : 0), stdout);
            } else printf("%d ", tk);
            fflush(stdout);
            produced++; g++;
            if (j < 0) {
                if (stop && have_tok && !ids_text) break;
                if (g < ngen) got = spec_step(m, token, logits, temperature, 1.0f, eos, n_eos, ngen - g, out, &refused);
            }
        }
        if (stop && have_tok && !ids_text) break;
    }
    printf("\n");
    fflush(stdout);
    double decode_s = now_s() - td;
    double total = prefill_s + decode_s;
    fprintf(stderr, "[ergo] prefill %d tokens %.2fs, decode %d tokens %.2fs (%.2f tok/s), experts %llu hits "
                    "%llu misses %.1f MB read, rss %.2f GB\n"
                    "[ergo] time: expert reads %.2fs (%.2f GB/s), expert matmuls %.2fs, attention %.2fs, "
                    "the rest (dense MLP, router, head) %.2fs\n",
            n, prefill_s, produced, decode_s, decode_s > 0 ? produced / decode_s : 0.0,
            (unsigned long long)m->hits, (unsigned long long)m->miss, m->bytes_read / 1e6, rss_gb(),
            m->t_disk, m->t_disk > 0 ? m->bytes_read / 1e9 / m->t_disk : 0.0, m->t_expert, m->t_attn,
            total - m->t_disk - m->t_expert - m->t_attn);
    if (g_spec.verifies)
        fprintf(stderr, "[ergo] drafts: %llu of %llu steps verified one (%llu rows), %llu of %llu draft tokens taken (%.0f%%); "
                        "a row more cost %.2f of a one-row step\n",
                g_spec.verifies, g_spec.steps, g_spec.rows, g_spec.taken, g_spec.drafted,
                g_spec.drafted ? 100.0 * (double)g_spec.taken / (double)g_spec.drafted : 0.0, g_spec.beta);
    if (m->pf_issued)
        fprintf(stderr, "[ergo] read-ahead: %llu experts of the next layer read during this one's, %llu of them routed "
                        "(%.0f%%), %llu waited for (%.2fs)\n",
                (unsigned long long)m->pf_issued, (unsigned long long)m->pf_used,
                100.0 * (double)m->pf_used / (double)m->pf_issued, (unsigned long long)m->pf_waits, m->t_pf_wait);
    if (g_prof > 0 && g_pc_fw) {
        double sum = 0;
        fprintf(stderr, "[ergo] profile of %llu one-row forwards, ms a forward:", g_pc_fw);
        for (int k = 0; k < PF_N; k++) { sum += g_pt[k]; fprintf(stderr, " %s %.2f (%llu)", g_pf_names[k], g_pt[k] * 1e3 / g_pc_fw, g_pc[k] / g_pc_fw); }
        fprintf(stderr, "; unaccounted %.2f; forward %.2f\n", (g_pt_fw - sum) * 1e3 / g_pc_fw, g_pt_fw * 1e3 / g_pc_fw);
    }
#ifdef COLI_CUDA
    if (g_gt.n)
        fprintf(stderr, "[ergo] CUDA expert tier: %d slots, %llu resident hits, %llu streamed (%.1f GB over the bus), "
                        "%llu failed; card %.2fs, CPU %.2fs, waited %.2fs for the card; share decode %.2f, prompt %.2f\n",
                g_gt.n, (unsigned long long)g_gt.res_hits, (unsigned long long)g_gt.streamed, g_gt.stream_bytes / 1e9,
                (unsigned long long)g_gt.fails, g_gt.gpu_ms / 1e3, g_gt.cpu_ms / 1e3, g_gt.wait_ms / 1e3,
                g_gt.share[0], g_gt.share[1]);
#endif
#ifdef COLI_VULKAN
    vt_report();
#endif
    return 0;
}
