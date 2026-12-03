/* ergo.c -- Amazon Ergo (1.1T parameters, ~55B active) on a machine that cannot
 * hold it.
 *
 * The released checkpoint (Amazon-FMR/Ergo) is read as it is, no conversion:
 *
 *   experts   MXFP4 g32, stacked per layer: up_proj [E, MI, H/2] and
 *             down_proj [E, H, MI/2] e2m1 nibble pairs (low nibble = even
 *             column) with one e8m0 byte per 32 columns in up_proj_scale /
 *             down_proj_scale. An expert is four contiguous slices, ~34 MB on
 *             the full model; 256 per layer, 8 routed per token, cached in RAM
 *             by a per-layer LRU and read from disk on a miss.
 *   dense     BF16: the fused wqkv and wo, the layer-0 MLP, the shared expert,
 *             the router and the head. Norms, residual gates and the per-expert
 *             output norms F32. The F32 embedding table (8.6 GB on the full
 *             model) is never loaded: a token's row is read when it is needed.
 *
 * What makes Ergo Ergo, each mirroring transformers' models/ergo/modular_ergo.py:
 *   attention      GQA with a per-head RMSNorm on q and k; three of every four
 *                  layers attend to the last `local_attention_window` keys
 *                  (itself included) with interleaved RoPE (pairs 2i, 2i+1),
 *                  every fourth attends to everything with NO position
 *                  embedding
 *   sandwich       an RMSNorm before AND after each branch, and the branch
 *                  joins the residual through a learned gate per channel:
 *                  h = s(w)*branch + sqrt(1 + s(w)) * exp(-softplus(w)/2) * h
 *   MLPs           relu^2, two matrices (up, down), no gate: the layer-0 dense
 *                  MLP, the shared expert and every routed expert
 *   router         sigmoid scores; router_bias picks but does not weigh; the
 *                  top-k renormalised and scaled by moe_routed_scaling_factor
 *   expert norm    every route's output is RMS-normalised with ITS expert's
 *                  own scale before the weighted sum; the shared expert has
 *                  its own norm too
 *
 * Storage details the modeling code leaves to conversion_mapping.py ("ergo"):
 * the router (gate_kernel) and the shared expert's two matrices are stored
 * (in_features, out_features) and are transposed here at load.
 *
 * Held to transformers' own Ergo code through tools/make_ergo_ref.py on the
 * tiny fixture of tools/make_ergo_tiny.py; the MXFP4 reading is held to the
 * BF16 release by tools/ergo_real_check.py.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <pthread.h>   /* the expert reader pool (ERGO_OVERLAP) */
#if defined(__linux__)
#include <malloc.h>   /* malloc_trim: the dropped host copies back to the system */
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli_args.h"
#include "compat.h"
#include "json.h"
#include "st.h"
#include "mirror_policy.h"
#include "quant.h"
#include "omp_tune.h"
#include "kv_prefix.h"
#include "tok_spm.h"
#include "serve_codec.h"
#include "serve_poll.h"
#include "stop_ids.h"
#include "route_trace.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef COLI_CUDA
#include "backend_cuda.h"
#include "cu_dense.h"      /* the dense matrices on the CUDA device, a matrix at a time */
#endif

#define ERGO_MAX_LAYERS 256
#define ERGO_MAX_TOPK 32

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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float relu2(float x) { return x > 0 ? x * x : 0.0f; }

/* ---------------------------------------------------------------- config ---- */

typedef struct {
    int vocab, hidden, n_layers, heads, kv_heads, head_dim;
    int dense_inter, moe_inter, shared_inter, n_experts, topk;
    int window;
    float theta, eps, route_scale, gscale;   /* gscale 0: no global_attention_scale */
    int swa[ERGO_MAX_LAYERS], moe[ERGO_MAX_LAYERS];
    int max_positions;
} Cfg;

static double jnum(jval *o, const char *key, double fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_NUM) ? v->num : fallback;
}

static const char *jstr(jval *o, const char *key) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_STR) ? v->str : NULL;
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
    const char *mt = jstr(root, "model_type");
    if (!mt || strcmp(mt, "ergo")) die_cfg("model_type is not ergo");
    memset(c, 0, sizeof(*c));
    c->vocab = (int)jnum(root, "vocab_size", 0);
    c->hidden = (int)jnum(root, "hidden_size", 0);
    c->n_layers = (int)jnum(root, "num_hidden_layers", 0);
    c->heads = (int)jnum(root, "num_attention_heads", 0);
    c->kv_heads = (int)jnum(root, "num_key_value_heads", 0);
    c->head_dim = c->heads > 0 ? c->hidden / c->heads : 0;   /* the modeling code's definition */
    c->dense_inter = (int)jnum(root, "first_dense_intermediate_size", 0);
    c->moe_inter = (int)jnum(root, "moe_intermediate_size", 0);
    c->shared_inter = (int)jnum(root, "shared_intermediate_size", 0);
    c->n_experts = (int)jnum(root, "num_experts", 0);
    c->topk = (int)jnum(root, "num_experts_per_tok", 0);
    c->route_scale = (float)jnum(root, "moe_routed_scaling_factor", sqrt(8.0));
    c->window = (int)jnum(root, "local_attention_window", jnum(root, "sliding_window", 512));
    c->eps = (float)jnum(root, "rms_norm_eps", 1e-12);
    c->max_positions = (int)jnum(root, "max_position_embeddings", 524288);
    c->gscale = (float)jnum(root, "global_attention_scale", 0.0);   /* null -> 0: none */
    c->theta = (float)jnum(root, "rope_theta", 1e6);
    jval *rp = json_get(root, "rope_parameters");
    if (rp && rp->t == J_OBJ) {
        const char *rt = jstr(rp, "rope_type");
        if (rt && strcmp(rt, "default")) die_cfg("rope_parameters.rope_type other than default");
        c->theta = (float)jnum(rp, "rope_theta", c->theta);
    }
    int n_dense = (int)jnum(root, "num_dense_blocks", 1);
    int every = (int)jnum(root, "global_attention_every_n_layers", 4);
    /* What this engine implements, refused by name when a config asks for more */
    const char *rm = jstr(root, "moe_routing_method");
    if (rm && strcmp(rm, "sigmoid_topk")) die_cfg("moe_routing_method other than sigmoid_topk");
    jval *eon = json_get(root, "moe_expert_output_rms_norm");
    if (eon && eon->t == J_BOOL && !eon->boolean) die_cfg("moe_expert_output_rms_norm=false");
    if ((int)jnum(root, "moe_latent_size", 0) != 0) die_cfg("moe_latent_size != 0");
    if ((int)jnum(root, "head_dim", c->head_dim) != c->head_dim) die_cfg("head_dim is not hidden_size / num_attention_heads");
    if (c->n_layers < 1 || c->n_layers > ERGO_MAX_LAYERS) die_cfg("num_hidden_layers out of range");
    if (every < 1) die_cfg("global_attention_every_n_layers out of range");
    jval *lt = json_get(root, "layer_types");
    for (int i = 0; i < c->n_layers; i++) {
        c->swa[i] = (i + 1) % every != 0;
        c->moe[i] = i >= n_dense;
    }
    if (lt && lt->t == J_ARR) {
        if (lt->len != c->n_layers) die_cfg("layer_types must list every layer");
        for (int i = 0; i < c->n_layers; i++) {
            jval *v = lt->kids[i];
            if (!v || v->t != J_STR) die_cfg("layer_types entries must be strings");
            if (!strcmp(v->str, "sliding_attention")) c->swa[i] = 1;
            else if (!strcmp(v->str, "full_attention")) c->swa[i] = 0;
            else die_cfg("layer_types: unknown attention kind");
        }
    }
    /* ERGO_LAYERS=N: only the first N layers, then the final norm and head. A
     * checking aid (tools/ergo_real_check.py compares it with transformers on
     * the real weights), never an answer anyone should read. */
    int keep = env_int("ERGO_LAYERS", 0);
    if (keep > 0 && keep < c->n_layers) {
        fprintf(stderr, "[ergo] ERGO_LAYERS=%d: a truncated model for checking, not for answers\n", keep);
        c->n_layers = keep;
    }
    /* Everything below sizes a buffer or indexes one: refuse a config that would
     * make any of it overflow or divide by zero, before reading a byte. */
    if (c->vocab < 2 || c->vocab > (1 << 22)) die_cfg("vocab_size out of range");
    if (c->hidden < 32 || c->hidden > 65536 || c->hidden % 32) die_cfg("hidden_size must be a positive multiple of 32");
    if (c->moe_inter < 32 || c->moe_inter % 32 || c->moe_inter > 65536) die_cfg("moe_intermediate_size must be a positive multiple of 32");
    if (c->shared_inter < 1 || c->shared_inter > (1 << 20)) die_cfg("shared_intermediate_size out of range");
    if (c->n_experts < 1 || c->n_experts > 4096) die_cfg("num_experts out of range");
    if (c->topk < 1 || c->topk > ERGO_MAX_TOPK || c->topk > c->n_experts) die_cfg("num_experts_per_tok out of range");
    if (c->heads < 1 || c->kv_heads < 1 || c->heads % c->kv_heads || c->heads > 1024) die_cfg("attention heads must be a multiple of kv heads");
    if (c->head_dim < 2 || c->head_dim % 2 || c->head_dim > 1024 || c->head_dim * c->heads != c->hidden) die_cfg("head dim out of range");
    if (c->window < 1 || c->window > (1 << 22)) die_cfg("local_attention_window out of range");
    if (n_dense < 0 || n_dense > c->n_layers) die_cfg("num_dense_blocks out of range");
    if (n_dense > 0 && (c->dense_inter < 1 || c->dense_inter > (1 << 20))) die_cfg("first_dense_intermediate_size out of range");
    if (!(c->eps > 0) || !(c->eps < 1)) die_cfg("rms_norm_eps out of range");
    if (!(c->theta > 0)) die_cfg("rope_theta out of range");
    if (c->gscale < 0) die_cfg("global_attention_scale negative");
    if (c->max_positions < 1) c->max_positions = 524288;
    json_free(root); free(arena); free(text);
}

/* ----------------------------------------------------------- dense weights ---- */

/* A dense matrix [O, I]: the checkpoint's BF16 (exact), int8 per row, or f32. */
enum { DW_F32 = 0, DW_BF16 = 1, DW_I8 = 3 };
typedef struct {
    int fmt, O, I;
    void *w;           /* f32 / bf16 / int8 */
    float *s;          /* I8: [O] */
    void *cu; int cu_no;   /* COLI_CUDA: the device's copy (cu_dense.h), NULL before its first use;
                            * cu_no once the matrix stays the CPU's */
    char *name; int tr;    /* the checkpoint tensor and whether it is stored (in, out): dw_reload */
} DW;

/* ERGO_DENSE_BITS. 0 (default): the checkpoint's BF16, exact, ~43 GB on the full
 * model. 8: int8 per row, half of that, not exact -- what lets the trunk and an
 * expert cache share 64 GB. 32: f32, exact, the oracle's configuration. */
static int g_dense_bits;

/* ERGO_PREDICT=1, a measurement: before a MoE layer runs, its router is applied to the
 * residual the layer RECEIVES (before its attention), and that guess is scored against the
 * experts the layer then picks -- recall at 8, 16 and 24 candidates. High recall means the
 * next layer's experts can be read while this layer computes. Changes no output. */
#define PRED_MAX 24
static int g_predict;
/* lag 0: a layer's guesses from the residual it receives (lead: its attention);
 * lag 1: the next MoE layer's guesses from that same residual (lead: a whole layer) */
static int *g_pred[2];                    /* [rows][PRED_MAX], best first */
static int *g_pred_next;                  /* lag-1 guesses made for the layer after this one */
static int g_pred_rows, g_pred_have1, g_pred_have_next;   /* lag-1 guesses exist for this / the next layer */
static uint64_t g_pred_hit[2][3], g_pred_n[2];   /* actual picks in the top 8 / 16 / 24 guesses */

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

static void *dw_reload(DW *d);

static void dw_matmul(float *y, const float *x, int S, const DW *d) {
#ifdef COLI_CUDA
    /* f32 and int8 go to the card (cu_dense.h formats 0 and 1); bf16 stays on the CPU */
    if (g_cud.on && d->fmt != DW_BF16 &&
        cud_mm(&((DW *)d)->cu, &((DW *)d)->cu_no, y, x, S, d->fmt == DW_I8 ? 1 : 0, d->w, d->s, d->O, d->I, 0)) return;
#endif
    /* NULL: ERGO_CUDA_DROP_HOST freed the host copy and the card has just turned this call down */
    const void *w = __atomic_load_n(&d->w, __ATOMIC_ACQUIRE);
    if (!w) w = dw_reload((DW *)d);
    switch (d->fmt) {
    case DW_F32:  matmul(y, x, (const float *)w, S, d->I, d->O); break;
    case DW_BF16: matmul_bf16(y, x, (const uint16_t *)w, S, d->I, d->O); break;
    case DW_I8:   matmul_q(y, x, (const int8_t *)w, d->s, S, d->I, d->O); break;
    }
}

static size_t dw_bytes(const DW *d) {
    size_t n = (size_t)d->O * d->I;
    return d->fmt == DW_F32 ? n * 4 : d->fmt == DW_BF16 ? n * 2 : n + (size_t)d->O * 4;
}

static void refuse_shape(const char *name, const st_tensor *t, const char *want) {
    fprintf(stderr, "[ergo] %s: %s rank %d %lld bytes, expected %s -- refusing (untrusted container)\n",
            name, st_dtype_name(t->dtype), t->rank, (long long)t->nbytes, want);
    exit(1);
}

/* the tensor `name`, of dtype and shape [d0, d1, d2] (0 = absent dim) */
static st_tensor *need(shards *S, const char *name, int dtype, int64_t d0, int64_t d1, int64_t d2) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    int rank = d2 ? 3 : d1 ? 2 : 1;
    int64_t dims[3] = { d0, d1, d2 }, numel = 1;
    int ok = t->dtype == dtype && t->rank == rank;
    for (int k = 0; k < rank; k++) { numel *= dims[k]; if (ok && t->shape[k] != dims[k]) ok = 0; }
    if (!ok || t->nbytes != numel * st_dtype_esz(dtype)) {
        char want[160];
        snprintf(want, sizeof(want), "%s [%lld%s%lld%s%lld]", st_dtype_name(dtype), (long long)d0,
                 rank > 1 ? ", " : "", rank > 1 ? (long long)d1 : 0LL, rank > 2 ? ", " : "", rank > 2 ? (long long)d2 : 0LL);
        refuse_shape(name, t, want);
    }
    return t;
}

/* f32 copy of an F32 (or BF16) tensor of `n` elements */
static float *load_f32(shards *S, const char *name, int64_t n) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    if ((t->dtype != 0 && t->dtype != 2) || t->numel != n) {
        char want[64]; snprintf(want, sizeof(want), "F32 or BF16 of %lld elements", (long long)n);
        refuse_shape(name, t, want);
    }
    float *out = xmalloc((size_t)n * sizeof(float), name);
    st_read_f32(S, name, out, 1);
    return out;
}

/* f32 [O, I] into the configured form. Takes ownership. */
static void dw_from_f32(DW *d, float *w, int O, int I) {
    d->O = O; d->I = I;
    if (g_dense_bits == 8) {
        d->fmt = DW_I8;
        d->w = xmalloc((size_t)O * I, "int8 weights");
        d->s = xmalloc((size_t)O * sizeof(float), "int8 scales");
        quantize_rows(w, (int8_t *)d->w, d->s, O, I, 8);
        free(w);
    } else if (g_dense_bits == 0) {   /* back to bf16: only reached by transposed loads, exact */
        d->fmt = DW_BF16;
        uint16_t *b = xmalloc((size_t)O * I * sizeof(uint16_t), "bf16 weights");
        for (int64_t i = 0; i < (int64_t)O * I; i++) { uint32_t u; memcpy(&u, &w[i], 4); b[i] = (uint16_t)(u >> 16); }
        d->w = b; d->s = NULL;
        free(w);
    } else {
        d->fmt = DW_F32; d->w = w; d->s = NULL;
    }
}

/* A BF16 [O, I] as stored (nn.Linear's (out, in)). */
static void dw_load(DW *d, shards *S, const char *name, int O, int I) {
    st_tensor *t = need(S, name, 0, O, I, 0);
    d->name = strdup(name); d->tr = 0;
    if (g_dense_bits == 0) {
        d->fmt = DW_BF16; d->O = O; d->I = I; d->s = NULL;
        d->w = xmalloc((size_t)t->nbytes, name);
        st_read_raw_cap(S, name, d->w, t->nbytes, 1);
        return;
    }
    float *w = xmalloc((size_t)O * I * sizeof(float), name);
    st_read_f32(S, name, w, 1);
    dw_from_f32(d, w, O, I);
}

/* A BF16 stored (in, out) = [I, O], handed back as [O, I]. The bf16 -> f32 -> bf16
 * round trip is exact, so the native form stays the checkpoint's bytes. */
static float *read_transposed(shards *S, const char *name, int O, int I) {
    need(S, name, 0, I, O, 0);
    float *raw = xmalloc((size_t)O * I * sizeof(float), name);
    st_read_f32(S, name, raw, 1);
    float *w = xmalloc((size_t)O * I * sizeof(float), name);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++)
        for (int i = 0; i < I; i++) w[(int64_t)o * I + i] = raw[(int64_t)i * O + o];
    free(raw);
    return w;
}

static void dw_load_t(DW *d, shards *S, const char *name, int O, int I) {
    dw_from_f32(d, read_transposed(S, name, O, I), O, I);
    d->name = strdup(name); d->tr = 1;
}

/* The CPU needs a matrix whose host copy ERGO_CUDA_DROP_HOST freed: the card turned a call
 * down (cu_dense.h: a failed launch, a call from another thread). Read it back from the
 * checkpoint exactly as it was loaded -- the same bytes, so the same result -- and keep it. */
static shards *g_dw_shards;
static pthread_mutex_t g_dw_mx = PTHREAD_MUTEX_INITIALIZER;
static void *dw_reload(DW *d) {
    pthread_mutex_lock(&g_dw_mx);
    void *w = d->w;
    if (!w) {
        DW t; memset(&t, 0, sizeof t);
        if (d->tr) dw_load_t(&t, g_dw_shards, d->name, d->O, d->I);
        else dw_load(&t, g_dw_shards, d->name, d->O, d->I);
        if (t.fmt != d->fmt) { fprintf(stderr, "[ergo] %s: read back in another format\n", d->name); exit(1); }
        free(t.s); free(t.name);   /* the scales were never freed */
        w = t.w;
        __atomic_store_n(&d->w, w, __ATOMIC_RELEASE);
        fprintf(stderr, "[ergo] %s: the card turned a call down, read back from disk for the CPU\n", d->name);
    }
    pthread_mutex_unlock(&g_dw_mx);
    return w;
}

/* ------------------------------------------------------------------ model ---- */

/* An expert's four slices in one slot: up, up scale, down, down scale. Each has
 * its own aligned region so an O_DIRECT read can land with its page padding. */
enum { P_UP = 0, P_UPS, P_DN, P_DNS, NPART };
typedef struct { int eid; uint64_t used; uint8_t *base; uint8_t *p[NPART]; } Slot;
typedef struct { Slot *s; int n, cap; int *by_expert; float *score; } LCache;   /* score: ERGO_EVICT=lfu (default) */

typedef struct {
    float *ln_attn, *ln_post_attn, *ln_ffn, *ln_post_ffn;
    float *ga_branch, *ga_resid, *gf_branch, *gf_resid;   /* the residual gates, precomputed */
    float *qn, *kn;                                        /* per-head q/k norm [hd] */
    DW qkv, o;
    DW up, down;                 /* dense MLP (leading layers) */
    DW sup, sdown;               /* shared expert */
    float *snorm;                /* shared expert's output norm [H] */
    float *router, *bias;        /* [E, H], [E] */
    float *enorm;                /* per-expert output norm [E, H] */
    int fd[NPART]; int64_t off[NPART];   /* where expert 0's slices start */
    int64_t fsize[NPART];                /* the size of the shard each slice is in */
    /* KV: full layers [ctx][kvh][hd]; sliding layers a ring of `window` rows */
    float *K, *V;
    int *ring_pos;
    int rows;
} Layer;

typedef struct {
    Cfg c;
    shards S;
    Layer L[ERGO_MAX_LAYERS];
    int embed_fd; int64_t embed_off; int embed_dtype;   /* rows read on demand */
    DW head;
    float *norm;
    int64_t part[NPART], e_bytes;
    LCache cache[ERGO_MAX_LAYERS];
    int ctx, pos;
    kv_prefix kvp;
    uint64_t clock, hits, miss, bytes_read, forwards;
    double t_disk, t_expert, t_shared, t_router, t_attn, t_dense, t_head;
    int idot, direct, overlap;
    int evict_lfu; float evict_decay;   /* ERGO_EVICT=lfu, ERGO_EVICT_DECAY */
    MirrorPolicy mir;            /* COLI_MODEL_MIRROR: copies on other drives, zeroed = off */
    uint8_t **ehit;              /* [layer][expert] routed this request, for the gateway's HITS */
} Model;

static void cache_init(Model *m, int cap) {
    Cfg *c = &m->c;
    if (cap < c->topk) cap = c->topk;
    if (cap > c->n_experts) cap = c->n_experts;
    for (int li = 0; li < c->n_layers; li++) {
        if (!c->moe[li]) continue;
        LCache *lc = &m->cache[li];
        lc->cap = cap; lc->n = 0;
        lc->s = xcalloc((size_t)cap, sizeof(Slot), "expert slots");
        lc->by_expert = xmalloc((size_t)c->n_experts * sizeof(int), "expert index");
        lc->score = xcalloc((size_t)c->n_experts, sizeof(float), "expert scores");
        for (int e = 0; e < c->n_experts; e++) lc->by_expert[e] = -1;
        for (int k = 0; k < cap; k++) lc->s[k].eid = -1;
    }
}

/* a slice of len bytes and the page of padding either side an O_DIRECT read needs */
static int64_t region_bytes(int64_t len) { return (len + 8192 + 4095) & ~4095LL; }

static void slot_alloc(Model *m, Slot *s) {
    if (s->base) return;
    size_t total = 0;
    for (int k = 0; k < NPART; k++) total += (size_t)region_bytes(m->part[k]);
    if (posix_memalign((void **)&s->base, 4096, total)) { fprintf(stderr, "[ergo] out of memory for an expert slot\n"); exit(1); }
}

/* The descriptor one O_DIRECT read of the shard behind primary fd pfd goes through: the
 * next turn of COLI_MODEL_MIRROR's weighted round-robin over the drives (mirror_policy.h),
 * or the primary when that drive holds no copy of the shard. st_mirror_add accepts only
 * byte-identical copies, so the bytes never depend on the drive. */
static int direct_fd_for(Model *m, int pfd, int64_t len) {
    int rep = mirror_pick(&m->mir, mirror_take(&m->mir, 1), 0);
    int fd = rep ? st_direct_fd_rep(&m->S, pfd, rep) : -1;
    if (fd < 0) { rep = 0; fd = st_direct_fd(&m->S, pfd); }
    mirror_count(&m->mir, rep, len);
    return fd;
}

/* The reads that fill slot s with its expert (s->eid) of layer li, each handed to
 * emit(ctx, pfd, direct, off, len, dst): per slice, an O_DIRECT window from the page below
 * it to the page above it, clamped to the file, with any sub-page rest read buffered -- or
 * one buffered read (ERGO_DIRECT=0). Sets s->p[]. Buffered reads stay on the primary drive. */
typedef void (*ReadEmit)(void *ctx, int pfd, int direct, int64_t off, int64_t len, uint8_t *dst);
static void slot_plan(Model *m, int li, Slot *s, ReadEmit emit, void *ctx) {
    Layer *l = &m->L[li];
    uint8_t *region = s->base;
    for (int q = 0; q < NPART; q++) {
        int64_t len = m->part[q], off = l->off[q] + (int64_t)s->eid * len;
        if (m->direct && st_direct_fd(&m->S, l->fd[q]) >= 0) {
            int64_t a0 = off & ~4095LL, pad = off - a0, want = pad + len;
            int64_t dlen = (want + 4095) & ~4095LL;
            if (a0 + dlen > l->fsize[q]) dlen = (l->fsize[q] - a0) & ~4095LL;
            if (dlen > 0) emit(ctx, l->fd[q], 1, a0, dlen, region);
            if (dlen < want) emit(ctx, l->fd[q], 0, a0 + dlen, want - dlen, region + dlen);
            s->p[q] = region + pad;
        } else {
            emit(ctx, l->fd[q], 0, off, len, region);
            s->p[q] = region;
        }
        region += region_bytes(len);   /* the next region page-aligned */
    }
}

static void emit_read(void *ctx, int pfd, int direct, int64_t off, int64_t len, uint8_t *dst) {
    Model *m = ctx;
    if (direct) st_pread_full(direct_fd_for(m, pfd, len), dst, len, off, "pread expert direct");
    else st_pread_full(pfd, dst, len, off, "pread expert");
}

/* read slot s's expert in the calling thread */
static void expert_read(Model *m, int li, Slot *s) {
    slot_alloc(m, s);
    slot_plan(m, li, s, emit_read, m);
}

/* ---- the expert reader pool (ERGO_OVERLAP=1, the default). A layer's misses are
 * read by these threads while the experts already resident compute, and each one
 * computes as soon as it lands: the disk and the matmuls run together instead of
 * one after the other. Every expert's arithmetic is unchanged and the weighted sum
 * keeps its order, so the output is bit-identical to ERGO_OVERLAP=0. */
/* The misses are cut into chunks (ERGO_READ_CHUNK_KB, default 4096) queued expert by
 * expert, and every thread takes the next chunk: the first miss lands after ~1/n
 * of the layer's reads and computes while the rest arrive. Whole experts per
 * thread (ERGO_READ_CHUNK_KB=0) would land them all together at the end. */
typedef struct { int k, fd; int64_t off, len; uint8_t *dst; } RdJob;
static struct {
    pthread_mutex_t mx; pthread_cond_t cv, done;
    RdJob *job; int *left, *ready;
    int njobs, next, nready, threads, jcap;
} g_rp = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, NULL, NULL, 0, 0, 0, 0, 0 };

static void *rp_main(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_rp.mx);
    for (;;) {
        while (g_rp.next >= g_rp.njobs) pthread_cond_wait(&g_rp.cv, &g_rp.mx);
        RdJob j = g_rp.job[g_rp.next++];
        pthread_mutex_unlock(&g_rp.mx);
        st_pread_full(j.fd, j.dst, j.len, j.off, "pread expert");
        pthread_mutex_lock(&g_rp.mx);
        if (--g_rp.left[j.k] == 0) { g_rp.ready[j.k] = 1; g_rp.nready++; pthread_cond_broadcast(&g_rp.done); }
    }
    return NULL;
}

static void rp_job(int k, int fd, int64_t off, int64_t len, uint8_t *dst) {
    if (g_rp.njobs == g_rp.jcap) {
        g_rp.jcap = g_rp.jcap ? 2 * g_rp.jcap : 256;
        g_rp.job = realloc(g_rp.job, (size_t)g_rp.jcap * sizeof(RdJob));
        if (!g_rp.job) { fprintf(stderr, "[ergo] out of memory for read jobs\n"); exit(1); }
    }
    g_rp.job[g_rp.njobs++] = (RdJob){ k, fd, off, len, dst };
    g_rp.left[k]++;
}

/* slot_plan's reads for the pool: cut into chunks, each O_DIRECT chunk on its own drive */
typedef struct { Model *m; int k; int64_t chunk; } RpPlan;
static void emit_pool(void *ctx, int pfd, int direct, int64_t off, int64_t len, uint8_t *dst) {
    RpPlan *p = ctx;
    for (int64_t at = 0; at < len; at += p->chunk) {
        int64_t n = len - at < p->chunk ? len - at : p->chunk;
        rp_job(p->k, direct ? direct_fd_for(p->m, pfd, n) : pfd, off + at, n, dst + at);
    }
}

/* 1 when the pool runs (started on first use), 0 to read in the caller */
static int rp_ready(void) {
    if (g_rp.threads) return 1;
    int want = env_int("ERGO_READ_THREADS", 8);
    if (want < 1) want = 1;
    for (int i = 0; i < want; i++) {
        pthread_t th;
        if (pthread_create(&th, NULL, rp_main, NULL) != 0) break;
        pthread_detach(th);
        g_rp.threads++;
    }
    return g_rp.threads > 0;
}

/* hand the pool slot[0..n) of layer li: ready[k] turns 1 as slot k lands. The
 * reads are slot_plan's, the same as expert_read's, cut into chunks of a multiple
 * of the page so every direct read stays aligned. */
static void rp_submit(Model *m, int li, Slot **slot, int *ready, int *left, int n) {
    static int64_t chunk;
    if (!chunk) {
        int kb = env_int("ERGO_READ_CHUNK_KB", 4096);
        if (kb % 4) { fprintf(stderr, "[ergo] ERGO_READ_CHUNK_KB must be a multiple of 4 (the page)\n"); exit(1); }
        chunk = kb > 0 ? (int64_t)kb << 10 : INT64_MAX / 4;
    }
    for (int k = 0; k < n; k++) slot_alloc(m, slot[k]);
    pthread_mutex_lock(&g_rp.mx);
    g_rp.njobs = 0; g_rp.next = 0; g_rp.nready = 0; g_rp.ready = ready; g_rp.left = left;
    for (int k = 0; k < n; k++) { ready[k] = 0; left[k] = 0; }
    for (int k = 0; k < n; k++) {
        RpPlan p = { m, k, chunk };
        slot_plan(m, li, slot[k], emit_pool, &p);
    }
    pthread_cond_broadcast(&g_rp.cv);
    pthread_mutex_unlock(&g_rp.mx);
}

/* block until more than `seen` reads have landed; copy the ready flags; return the count */
static int rp_wait(int seen, int *flags, int n) {
    pthread_mutex_lock(&g_rp.mx);
    while (g_rp.nready <= seen && g_rp.nready < n) pthread_cond_wait(&g_rp.done, &g_rp.mx);
    int got = g_rp.nready;
    memcpy(flags, g_rp.ready, (size_t)n * sizeof(int));
    pthread_mutex_unlock(&g_rp.mx);
    return got;
}

/* Make the experts want[0..n) of layer li resident (n <= cap) and return their
 * slots in out. Hits keep their slot; misses take the least recently used slots
 * not in want, and are read in parallel -- or, given miss_out, only assigned: the
 * caller gets their indices in want and reads them itself (the overlap path). */
static int experts_assign(Model *m, int li, const int *want, int n, Slot **out, int *miss_out);
static void experts_ensure(Model *m, int li, const int *want, int n, Slot **out) {
    experts_assign(m, li, want, n, out, NULL);
}
static int experts_assign(Model *m, int li, const int *want, int n, Slot **out, int *miss_out) {
    LCache *lc = &m->cache[li];
    int miss_idx[ERGO_MAX_TOPK * 64 > 4096 ? ERGO_MAX_TOPK * 64 : 4096], nmiss = 0;
    uint64_t stamp = ++m->clock;
    if (m->evict_lfu) {   /* every expert's score decays a step, and each one routed now gains 1 */
        for (int e = 0; e < m->c.n_experts; e++) lc->score[e] *= m->evict_decay;
        for (int j = 0; j < n; j++) lc->score[want[j]] += 1.0f;
    }
    for (int j = 0; j < n; j++) {
        int si = lc->by_expert[want[j]];
        if (si >= 0) { out[j] = &lc->s[si]; out[j]->used = stamp; m->hits++; }
        else { out[j] = NULL; miss_idx[nmiss++] = j; }
    }
    for (int k = 0; k < nmiss; k++) {
        int best = -1;
        if (lc->n < lc->cap) best = lc->n++;
        else if (m->evict_lfu) {   /* the lowest score not routed now; the least recently used of a tie */
            float low = INFINITY; uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < lc->n; s++) {
                if (lc->s[s].used >= stamp) continue;
                float sc = lc->score[lc->s[s].eid];
                if (sc < low || (sc == low && lc->s[s].used < oldest)) { low = sc; oldest = lc->s[s].used; best = s; }
            }
        } else {
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < lc->n; s++)
                if (lc->s[s].used < stamp && lc->s[s].used < oldest) { oldest = lc->s[s].used; best = s; }
        }
        if (best < 0) { fprintf(stderr, "[ergo] expert cache smaller than one routing step\n"); exit(1); }
        Slot *s = &lc->s[best];
        if (s->eid >= 0) lc->by_expert[s->eid] = -1;
        s->eid = want[miss_idx[k]];
        s->used = stamp;
        lc->by_expert[s->eid] = best;
        out[miss_idx[k]] = s;
    }
    m->miss += (uint64_t)nmiss;
    m->bytes_read += (uint64_t)nmiss * (uint64_t)m->e_bytes;
    if (miss_out) { memcpy(miss_out, miss_idx, (size_t)nmiss * sizeof(int)); return nmiss; }
    if (!nmiss) return 0;
    double t0 = now_s();
    int threads = env_int("ERGO_READ_THREADS", 8);
    if (threads < 1) threads = 1;
    (void)threads;   /* a build without OpenMP reads one expert at a time */
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int k = 0; k < nmiss; k++) {
        Slot *s = out[miss_idx[k]];
        expert_read(m, li, s);
    }
    m->t_disk += now_s() - t0;
    return nmiss;
}

static void kv_alloc(Model *m, int ctx) {
    Cfg *c = &m->c;
    m->ctx = ctx;
    int kd = c->kv_heads * c->head_dim;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        l->rows = c->swa[li] ? (c->window < ctx ? c->window : ctx) : ctx;
        free(l->K); free(l->V); free(l->ring_pos);
        l->K = xmalloc((size_t)l->rows * kd * sizeof(float), "K cache");
        l->V = xmalloc((size_t)l->rows * kd * sizeof(float), "V cache");
        l->ring_pos = xmalloc((size_t)l->rows * sizeof(int), "ring positions");
        for (int r = 0; r < l->rows; r++) l->ring_pos[r] = -1;
    }
    kv_prefix_alloc(&m->kvp, ctx);
}

static void model_reset(Model *m) {
    for (int li = 0; li < m->c.n_layers; li++)
        for (int r = 0; r < m->L[li].rows; r++) m->L[li].ring_pos[r] = -1;
    m->pos = 0;
    kv_prefix_clear(&m->kvp);
}

/* the residual gate of modular_ergo.py's ErgoResidualGate, per channel */
static void gate_vectors(const float *w, int n, float **branch, float **resid) {
    *branch = xmalloc((size_t)n * sizeof(float), "gate");
    *resid = xmalloc((size_t)n * sizeof(float), "gate");
    for (int i = 0; i < n; i++) {
        float bg = sigmoidf(w[i]);
        float sp = w[i] > 20.0f ? w[i] : log1pf(expf(w[i]));   /* torch's softplus, threshold 20 */
        (*branch)[i] = bg;
        (*resid)[i] = sqrtf(1.0f + bg) * expf(-0.5f * sp);
    }
}

static void model_load(Model *m, const char *dir, int cap) {
    Cfg *c = &m->c;
    load_cfg(c, dir);
    st_init_multi(&m->S, dir, getenv("ERGO_DIRS"));
    g_dw_shards = &m->S;
    g_dense_bits = env_int("ERGO_DENSE_BITS", 0);
    if (g_dense_bits != 0 && g_dense_bits != 8 && g_dense_bits != 32) {
        fprintf(stderr, "[ergo] ERGO_DENSE_BITS must be 0 (native BF16), 8 or 32\n"); exit(1);
    }
    m->idot = env_int("ERGO_IDOT", 0);
    g_predict = env_int("ERGO_PREDICT", 0);
    m->direct = env_int("ERGO_DIRECT", 1);
    m->overlap = env_int("ERGO_OVERLAP", 1);
    const char *ev = getenv("ERGO_EVICT");
    if (ev && *ev && strcmp(ev, "lru") && strcmp(ev, "lfu")) { fprintf(stderr, "[ergo] ERGO_EVICT must be lru or lfu\n"); exit(1); }
    m->evict_lfu = !(ev && !strcmp(ev, "lru"));   /* lfu by default: +2..8% tok/s on node1, same bits */
    const char *dc = getenv("ERGO_EVICT_DECAY");
    m->evict_decay = dc && *dc ? (float)atof(dc) : 0.95f;
    if (!(m->evict_decay > 0.0f && m->evict_decay < 1.0f)) { fprintf(stderr, "[ergo] ERGO_EVICT_DECAY must be between 0 and 1\n"); exit(1); }
    int H = c->hidden, E = c->n_experts, MI = c->moe_inter, hd = c->head_dim;
    st_tensor *emb = st_find(&m->S, "tok_embeddings.weight");
    if (!emb) st_die_missing(&m->S, "tok_embeddings.weight");
    if (emb->dtype != 0 && emb->dtype != 2) refuse_shape("tok_embeddings.weight", emb, "F32 or BF16");
    need(&m->S, "tok_embeddings.weight", emb->dtype, c->vocab, H, 0);
    m->embed_fd = emb->fd; m->embed_off = emb->off; m->embed_dtype = emb->dtype;
    m->norm = load_f32(&m->S, "norm.weight", H);
    dw_load(&m->head, &m->S, "output.weight", c->vocab, H);
    m->part[P_UP] = (int64_t)MI * (H / 2);  m->part[P_UPS] = (int64_t)MI * (H / 32);
    m->part[P_DN] = (int64_t)H * (MI / 2);  m->part[P_DNS] = (int64_t)H * (MI / 32);
    m->e_bytes = 0;
    for (int k = 0; k < NPART; k++) m->e_bytes += m->part[k];
    size_t dense_bytes = dw_bytes(&m->head);
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        char nm[512], *p = nm;
        int np = sizeof(nm);
#define NAME(fmt, ...) (snprintf(p, np, "layers.%d." fmt, li, ##__VA_ARGS__), nm)
        l->ln_attn = load_f32(&m->S, NAME("attention_norm.weight"), H);
        l->ln_post_attn = load_f32(&m->S, NAME("post_attention_norm.weight"), H);
        l->ln_ffn = load_f32(&m->S, NAME("ffn_norm.weight"), H);
        l->ln_post_ffn = load_f32(&m->S, NAME("post_ffn_norm.weight"), H);
        float *ga = load_f32(&m->S, NAME("post_attention_residual.scale"), H);
        float *gf = load_f32(&m->S, NAME("post_ffn_residual.scale"), H);
        gate_vectors(ga, H, &l->ga_branch, &l->ga_resid);
        gate_vectors(gf, H, &l->gf_branch, &l->gf_resid);
        free(ga); free(gf);
        l->qn = load_f32(&m->S, NAME("attention.q_norm.weight"), hd);
        l->kn = load_f32(&m->S, NAME("attention.k_norm.weight"), hd);
        dw_load(&l->qkv, &m->S, NAME("attention.wqkv.weight"), (c->heads + 2 * c->kv_heads) * hd, H);
        dw_load(&l->o, &m->S, NAME("attention.wo.weight"), H, c->heads * hd);
        dense_bytes += dw_bytes(&l->qkv) + dw_bytes(&l->o);
        if (!c->moe[li]) {
            dw_load(&l->up, &m->S, NAME("feed_forward.up.weight"), c->dense_inter, H);
            dw_load(&l->down, &m->S, NAME("feed_forward.down.weight"), H, c->dense_inter);
            dense_bytes += dw_bytes(&l->up) + dw_bytes(&l->down);
            continue;
        }
        /* router stored (hidden, experts): read in f32 and transposed to [E, H] */
        l->router = read_transposed(&m->S, NAME("feed_forward.gate_kernel"), E, H);
        l->bias = load_f32(&m->S, NAME("feed_forward.router_bias"), E);
        l->enorm = load_f32(&m->S, NAME("feed_forward.expert_output_norm.scale"), (int64_t)E * H);
        dw_load_t(&l->sup, &m->S, NAME("feed_forward.shared_up_proj"), c->shared_inter, H);
        dw_load_t(&l->sdown, &m->S, NAME("feed_forward.shared_down_proj"), H, c->shared_inter);
        l->snorm = load_f32(&m->S, NAME("feed_forward.shared_expert_output_norm.scale"), H);
        dense_bytes += dw_bytes(&l->sup) + dw_bytes(&l->sdown) + (size_t)E * H * 8;
        /* the routed experts stay on disk; only where they start is kept */
        static const char *pname[NPART] = { "up_proj", "up_proj_scale", "down_proj", "down_proj_scale" };
        static const int prow[NPART] = { 0, 0, 1, 1 };   /* 0: [E, MI, H/..]  1: [E, H, MI/..] */
        for (int k = 0; k < NPART; k++) {
            int rows = prow[k] ? H : MI, in = prow[k] ? MI : H, div = (k & 1) ? 32 : 2;
            st_tensor *t = need(&m->S, NAME("feed_forward.%s", pname[k]), 3, E, rows, in / div);
            l->fd[k] = t->fd; l->off[k] = t->off;
            l->fsize[k] = m->S.sizes[st_fidx(&m->S, t->fd)];
            st_no_readahead(&m->S, t->fd);
        }
#undef NAME
    }
    mirror_setup(&m->mir, &m->S, getenv("COLI_MODEL_MIRROR"), dir, "[ergo MIRROR]");
    cache_init(m, cap);
    /* coli --ctx arrives as CTX (the family's context_env); ERGO_CTX wins over it */
    const char *ctx_text = getenv("ERGO_CTX");
    if (!ctx_text || !*ctx_text) ctx_text = getenv("CTX");
    int ctx = (ctx_text && *ctx_text) ? atoi(ctx_text) : 8192;
    if (ctx > c->max_positions) ctx = c->max_positions;
    if (ctx < 16) ctx = 16;
    kv_alloc(m, ctx);
    m->ehit = xmalloc((size_t)c->n_layers * sizeof(uint8_t *), "hits");
    for (int li = 0; li < c->n_layers; li++) m->ehit[li] = xcalloc((size_t)c->n_experts, 1, "hits row");
    fprintf(stderr, "[ergo] dense trunk %.2f GB (%s), expert %.1f MB, cache %d/layer = %.2f GB at most\n",
                dense_bytes / 1e9, g_dense_bits == 0 ? "bf16" : g_dense_bits == 8 ? "int8" : "f32",
                m->e_bytes / 1e6, m->cache[c->n_layers > 1 ? c->n_layers - 1 : 0].cap,
                (double)m->e_bytes * m->cache[c->n_layers > 1 ? c->n_layers - 1 : 0].cap * (c->n_layers - 1) / 1e9);
}

/* ------------------------------------------------------------ the forward ---- */

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(ss / n) + eps);
    if (w) for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * r);
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

/* interleaved RoPE (pairs 2i, 2i+1), as ErgoRotaryEmbedding builds it: inv_freq in
 * float32, the angle in double, cos/sin rounded to float */
static void rope_table(float *cs, float *sn, int hd, float theta, int pos) {
    for (int i = 0; i < hd / 2; i++) {
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
        double ang = (double)pos * (double)inv;
        cs[i] = (float)cos(ang); sn[i] = (float)sin(ang);
    }
}

static void rope_apply(float *v, const float *cs, const float *sn, int hd) {
    for (int i = 0; i < hd / 2; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cs[i] - b * sn[i];
        v[2 * i + 1] = b * cs[i] + a * sn[i];
    }
}

/* Attention of n rows at positions p0.. of layer li. xn is the normed input
 * [n, H]; out receives wo's output [n, H]. */
static void attention(Model *m, int li, const float *xn, int n, int p0, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    int swa = c->swa[li];
    int nh = c->heads, kvh = c->kv_heads, hd = c->head_dim;
    int qd = nh * hd, kd = kvh * hd, rows = qd + 2 * kd;
    double t0 = now_s();
    float *qkv = xmalloc((size_t)n * rows * sizeof(float), "qkv");
    dw_matmul(qkv, xn, n, &l->qkv);
    float *cs = xmalloc((size_t)hd * sizeof(float), "rope");
    float *sn = cs + hd / 2;
    for (int t = 0; t < n; t++) {
        float *q = qkv + (size_t)t * rows, *kk = q + qd;
        for (int h = 0; h < nh; h++) rmsnorm(q + h * hd, q + h * hd, l->qn, hd, c->eps);
        for (int h = 0; h < kvh; h++) rmsnorm(kk + h * hd, kk + h * hd, l->kn, hd, c->eps);
        if (swa) {
            rope_table(cs, sn, hd, c->theta, p0 + t);
            for (int h = 0; h < nh; h++) rope_apply(q + h * hd, cs, sn, hd);
            for (int h = 0; h < kvh; h++) rope_apply(kk + h * hd, cs, sn, hd);
        }
    }
    free(cs);
    /* Keys this block can see: [lo, p0 + n). For a sliding window the ring holds
     * the ones before p0; for full attention the cache holds everything and the
     * block is written in first. */
    int window = swa ? c->window : 0;
    int lo = swa ? (p0 - (window - 1) > 0 ? p0 - (window - 1) : 0) : 0;
    int nkeys = p0 + n - lo;
    float *Kc, *Vc;
    if (swa) {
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
    float *ctxv = xmalloc((size_t)n * qd * sizeof(float), "attention output");
    float scale = 1.0f / sqrtf((float)hd);
    if (!swa && c->gscale > 0) scale *= c->gscale;   /* sqrt(gscale) on q and on k */
    int group = nh / kvh;
    #pragma omp parallel
    {
        float *score = xmalloc((size_t)nkeys * sizeof(float), "scores");
        #pragma omp for collapse(2) schedule(static)
        for (int t = 0; t < n; t++) {
            for (int h = 0; h < nh; h++) {
                int p = p0 + t, kh = h / group;
                int first = window ? (p - (window - 1) > lo ? p - (window - 1) : lo) : 0;
                const float *q = qkv + (size_t)t * rows + (size_t)h * hd;
                float best = -INFINITY;
                for (int j = first; j <= p; j++) {
                    const float *kr = Kc + (size_t)(j - lo) * kd + (size_t)kh * hd;
                    float s = 0;
                    for (int i = 0; i < hd; i++) s += q[i] * kr[i];
                    s *= scale;
                    score[j - first] = s;
                    if (s > best) best = s;
                }
                float den = 0;
                for (int j = first; j <= p; j++) { score[j - first] = expf(score[j - first] - best); den += score[j - first]; }
                float *o = ctxv + (size_t)t * qd + (size_t)h * hd;
                for (int i = 0; i < hd; i++) o[i] = 0;
                for (int j = first; j <= p; j++) {
                    const float *vr = Vc + (size_t)(j - lo) * kd + (size_t)kh * hd;
                    float w = score[j - first] / den;
                    for (int i = 0; i < hd; i++) o[i] += w * vr[i];
                }
            }
        }
        free(score);
    }
    if (swa) {
        int from = n > l->rows ? n - l->rows : 0;   /* the ring keeps the block's last `window` */
        for (int t = from; t < n; t++) {
            int p = p0 + t, slot = p % l->rows;
            const float *src = qkv + (size_t)t * rows + qd;
            memcpy(l->K + (size_t)slot * kd, src, (size_t)kd * sizeof(float));
            memcpy(l->V + (size_t)slot * kd, src + kd, (size_t)kd * sizeof(float));
            l->ring_pos[slot] = p;
        }
        free(Kc); free(Vc);
    }
    dw_matmul(out, ctxv, n, &l->o);
    free(ctxv); free(qkv);
    m->t_attn += now_s() - t0;
}

/* relu^2 MLP of two matrices: down(relu(up x)^2) */
static void mlp2(const DW *up, const DW *down, const float *xn, int n, float *out) {
    int F = up->O;
    float *u = xmalloc((size_t)n * F * sizeof(float), "mlp up");
    dw_matmul(u, xn, n, up);
    for (size_t i = 0; i < (size_t)n * F; i++) u[i] = relu2(u[i]);
    dw_matmul(out, u, n, down);
    free(u);
}

/* The up then the down pass of experts js[0..nj) (local indices into slots/first),
 * split in row blocks across the threads -- two parallel regions for the group
 * rather than two per expert. xg holds each route's input, u and y its outputs. */
static void experts_run(Model *m, Slot **slots, const int *js, int nj, const int *first,
                        const float *xg, float *u, float *y) {
    int H = m->c.hidden, MI = m->c.moe_inter;
    void (*mm)(float *, const float *, const uint8_t *, const uint8_t *, int, int, int)
        = m->idot ? matmul_mxfp4_i8 : matmul_mxfp4;
    enum { BLOCK_ROWS = 256 };
    int up_blocks = (MI + BLOCK_ROWS - 1) / BLOCK_ROWS, down_blocks = (H + BLOCK_ROWS - 1) / BLOCK_ROWS;
    int rb_h = H / 2, gb_h = H / 32, rb_mi = MI / 2, gb_mi = MI / 32;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < nj * up_blocks; task++) {
        int j = js[task / up_blocks], blk = task % up_blocks;
        int r = first[j + 1] - first[j];
        if (!r) continue;
        int o0 = blk * BLOCK_ROWS, rows = MI - o0 < BLOCK_ROWS ? MI - o0 : BLOCK_ROWS;
        float tmp[4 * 256];
        float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp
                       : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
        mm(scratch, xg + (size_t)first[j] * H, slots[j]->p[P_UP] + (size_t)o0 * rb_h,
           slots[j]->p[P_UPS] + (size_t)o0 * gb_h, r, H, rows);
        float *dst = u + (size_t)first[j] * MI;
        for (int i = 0; i < r; i++)
            for (int o = 0; o < rows; o++) dst[(size_t)i * MI + o0 + o] = relu2(scratch[(size_t)i * rows + o]);
        if (scratch != tmp) free(scratch);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < nj * down_blocks; task++) {
        int j = js[task / down_blocks], blk = task % down_blocks;
        int r = first[j + 1] - first[j];
        if (!r) continue;
        int o0 = blk * BLOCK_ROWS, rows = H - o0 < BLOCK_ROWS ? H - o0 : BLOCK_ROWS;
        float tmp[4 * 256];
        float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp
                       : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
        mm(scratch, u + (size_t)first[j] * MI, slots[j]->p[P_DN] + (size_t)o0 * rb_mi,
           slots[j]->p[P_DNS] + (size_t)o0 * gb_mi, r, MI, rows);
        float *dst = y + (size_t)first[j] * H;
        for (int i = 0; i < r; i++)
            memcpy(dst + (size_t)i * H + o0, scratch + (size_t)i * rows, (size_t)rows * sizeof(float));
        if (scratch != tmp) free(scratch);
    }
}

/* Route every row, run each chosen expert once over the rows that chose it,
 * normalise every route with its expert's scale, sum with the routing weights,
 * add the shared expert. out [n, H]. */
static void moe(Model *m, int li, const float *xn, int n, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    int H = c->hidden, E = c->n_experts, K = c->topk, MI = c->moe_inter;
    double t0 = now_s();
    int *sel = xmalloc((size_t)n * K * sizeof(int), "routing");
    float *wt = xmalloc((size_t)n * K * sizeof(float), "routing weights");
    float *logits = xmalloc((size_t)n * E * sizeof(float), "router logits");
    matmul(logits, xn, l->router, n, H, E);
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
            if (best < 0) {   /* every score NaN: a damaged weight or an overflow before the router */
                fprintf(stderr, "[ergo] layer %d: the router's scores are not numbers (token %d)\n", li, t);
                exit(1);
            }
            s[j] = best; w[j] = score[best];
        }
        float sum = 0;
        for (int j = 0; j < K; j++) sum += w[j];
        for (int j = 0; j < K; j++) w[j] = w[j] / (sum + 1e-20f) * c->route_scale;
        rt_count(li, s, K);
        rt_route(li, t, s, w, K);
        for (int j = 0; j < K; j++) m->ehit[li][s[j]] = 1;
        for (int lag = 0; g_predict && lag < 2; lag++) {
            if (!g_pred[lag] || (lag == 1 && !g_pred_have1)) continue;
            const int *g = g_pred[lag] + (size_t)t * PRED_MAX, cut[3] = { 8, 16, 24 };
            for (int j = 0; j < K; j++) {
                int at = PRED_MAX;
                for (int q = 0; q < PRED_MAX && q < E; q++) if (g[q] == s[j]) { at = q; break; }
                for (int k = 0; k < 3; k++) g_pred_hit[lag][k] += at < cut[k];
                g_pred_n[lag]++;
            }
        }
    }
    rt_trace_end();
    free(logits);
    m->t_router += now_s() - t0;
    /* the union of chosen experts, in first-use order */
    int *uni = xmalloc((size_t)E * sizeof(int), "expert union");
    int *seen = xcalloc((size_t)E, sizeof(int), "expert seen");
    int nu = 0;
    for (int i = 0; i < n * K; i++) if (!seen[sel[i]]) { seen[sel[i]] = 1; uni[nu++] = sel[i]; }
    free(seen);
    memset(out, 0, (size_t)n * H * sizeof(float));
    /* Each group of resident experts runs in two parallel passes -- up of every
     * expert, then down of every expert -- split in row blocks, rather than two
     * OpenMP regions per expert. */
    int cap = m->cache[li].cap;
    int *row = xmalloc((size_t)n * K * sizeof(int), "expert rows index");
    float *rw = xmalloc((size_t)n * K * sizeof(float), "expert row weights");
    int *first = xmalloc((size_t)(cap + 1) * sizeof(int), "expert row offsets");
    float *xg = xmalloc((size_t)n * K * H * sizeof(float), "expert inputs");
    float *u = xmalloc((size_t)n * K * MI * sizeof(float), "expert up");
    float *y = xmalloc((size_t)n * K * H * sizeof(float), "expert out");
    Slot **slots = xmalloc((size_t)cap * sizeof(Slot *), "slots");
    int overlap = m->overlap && rp_ready();
    int *miss = xmalloc((size_t)cap * sizeof(int), "expert misses");
    int *landed = xmalloc((size_t)cap * sizeof(int), "expert landed");
    int *left = xmalloc((size_t)cap * sizeof(int), "expert chunks left");
    int *flags = xmalloc((size_t)cap * sizeof(int), "expert flags");
    int *todo = xmalloc((size_t)cap * sizeof(int), "expert group");
    unsigned char *done = xmalloc((size_t)cap, "expert done");
    Slot **mslots = xmalloc((size_t)cap * sizeof(Slot *), "miss slots");
    for (int b = 0; b < nu; b += cap) {
        int nb = nu - b < cap ? nu - b : cap;
        int nmiss = 0;
        if (overlap) {   /* assign, start the misses' reads, then compute around them */
            nmiss = experts_assign(m, li, uni + b, nb, slots, miss);
            for (int k = 0; k < nmiss; k++) mslots[k] = slots[miss[k]];
            if (nmiss) rp_submit(m, li, mslots, landed, left, nmiss);
        } else experts_ensure(m, li, uni + b, nb, slots);
        int total = 0;
        for (int j = 0; j < nb; j++) {
            int e = uni[b + j];
            first[j] = total;
            for (int t = 0; t < n; t++)
                for (int q = 0; q < K; q++)
                    if (sel[(size_t)t * K + q] == e) { row[total] = t; rw[total] = wt[(size_t)t * K + q]; total++; }
        }
        first[nb] = total;
        for (int i = 0; i < total; i++) memcpy(xg + (size_t)i * H, xn + (size_t)row[i] * H, (size_t)H * sizeof(float));
        /* groups of resident experts: every hit first, then each miss as it lands */
        for (int j = 0; j < nb; j++) done[j] = 0;
        for (int k = 0; k < nmiss; k++) done[miss[k]] = 2;   /* 2 = still on its way */
        int finished = 0, seen = 0;
        while (finished < nb) {
            int nt = 0;
            for (int j = 0; j < nb; j++) if (!done[j]) todo[nt++] = j;
            if (!nt) {
                double tw = now_s();
                seen = rp_wait(seen, flags, nmiss);
                m->t_disk += now_s() - tw;
                for (int k = 0; k < nmiss; k++) if (flags[k] && done[miss[k]] == 2) done[miss[k]] = 0;
                continue;
            }
            double t1 = now_s();
            experts_run(m, slots, todo, nt, first, xg, u, y);
            for (int i = 0; i < nt; i++) done[todo[i]] = 1;
            finished += nt;
            m->t_expert += now_s() - t1;
        }
        double t1 = now_s();
        /* each route normalised by its own expert's scale, then the weighted sum -- in
         * union order whatever order the experts ran in */
        for (int j = 0; j < nb; j++) {
            const float *nw = l->enorm + (size_t)uni[b + j] * H;
            for (int i = first[j]; i < first[j + 1]; i++) {
                float *yy = y + (size_t)i * H;
                rmsnorm(yy, yy, nw, H, c->eps);
                float *o = out + (size_t)row[i] * H;
                for (int d = 0; d < H; d++) o[d] += rw[i] * yy[d];
            }
        }
        m->t_expert += now_s() - t1;
    }
    free(miss); free(landed); free(left); free(flags); free(todo); free(done); free(mslots);
    free(slots); free(first);
    free(xg); free(u); free(y); free(row); free(rw); free(uni); free(sel); free(wt);
    /* the shared expert, every row, with its own norm */
    double t2 = now_s();
    float *sh = xmalloc((size_t)n * H * sizeof(float), "shared expert");
    mlp2(&l->sup, &l->sdown, xn, n, sh);
    for (int t = 0; t < n; t++) {
        float *s = sh + (size_t)t * H, *o = out + (size_t)t * H;
        rmsnorm(s, s, l->snorm, H, c->eps);
        for (int d = 0; d < H; d++) o[d] += s[d];
    }
    free(sh);
    m->t_shared += now_s() - t2;
}

static void embed_rows(Model *m, const int *ids, int n, float *h) {
    int H = m->c.hidden;
    int esz = m->embed_dtype == 2 ? 4 : 2;
    uint16_t *b16 = esz == 2 ? xmalloc((size_t)H * 2, "embed row") : NULL;
    for (int t = 0; t < n; t++) {
        int id = ids[t];
        if (id < 0 || id >= m->c.vocab) { fprintf(stderr, "[ergo] token id %d out of range\n", id); exit(1); }
        int64_t off = m->embed_off + (int64_t)id * H * esz;
        if (esz == 4) st_pread_full(m->embed_fd, h + (size_t)t * H, (int64_t)H * 4, off, "pread embedding");
        else {
            st_pread_full(m->embed_fd, b16, (int64_t)H * 2, off, "pread embedding");
            for (int i = 0; i < H; i++) h[(size_t)t * H + i] = bf16_to_f32(b16[i]);
        }
    }
    free(b16);
}

/* h = branch_gate * branch + resid_gate * h, the branch normed first */
static void join(float *h, float *branch, const float *post, const float *gb, const float *gr, int n, int H, float eps) {
    for (int t = 0; t < n; t++) {
        float *b = branch + (size_t)t * H, *r = h + (size_t)t * H;
        rmsnorm(b, b, post, H, eps);
        for (int d = 0; d < H; d++) r[d] = gb[d] * b[d] + gr[d] * r[d];
    }
}

/* ERGO_PREDICT: layer li's router applied to the residual h (normed with li's
 * ffn norm) -- the top PRED_MAX experts by biased score, best first, per row. */
static void predict_guess(Model *m, int li, const float *h, int n, int *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    int H = c->hidden, E = c->n_experts, want = E < PRED_MAX ? E : PRED_MAX;
    float *xn = xmalloc((size_t)n * H * sizeof(float), "pred normed");
    float *lg = xmalloc((size_t)n * E * sizeof(float), "pred logits");
    for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_ffn, H, c->eps);
    matmul(lg, xn, l->router, n, H, E);
    for (int t = 0; t < n; t++) {
        float *sc = lg + (size_t)t * E;
        for (int e = 0; e < E; e++) sc[e] = sigmoidf(sc[e]) + l->bias[e];
        for (int j = 0; j < want; j++) {
            int b = 0;
            for (int e = 1; e < E; e++) if (sc[e] > sc[b]) b = e;
            out[(size_t)t * PRED_MAX + j] = b; sc[b] = -INFINITY;
        }
    }
    free(xn); free(lg);
}

/* One block of n tokens at m->pos. logits: NULL, or [n, V] (all rows) when
 * all_rows, else [V] for the last row. */
static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    Cfg *c = &m->c;
    int H = c->hidden;
    if (m->pos + n > m->ctx) { fprintf(stderr, "[ergo] context full (%d + %d > %d)\n", m->pos, n, m->ctx); exit(1); }
    float *h = xmalloc((size_t)n * H * sizeof(float), "residual");
    float *xn = xmalloc((size_t)n * H * sizeof(float), "normed");
    float *tmp = xmalloc((size_t)n * H * sizeof(float), "block out");
    embed_rows(m, ids, n, h);
    /* ERGO_TRACE=<file>: the residual after the embedding and after every layer
     * of the first block, f32 [L+1][n][H] -- what make_ergo_ref.py --trace and
     * ergo_real_check.py compare against. */
    static FILE *trace;
    static int traced;
    if (!traced && getenv("ERGO_TRACE")) trace = fopen(getenv("ERGO_TRACE"), "wb");
    if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        if (g_predict && c->moe[li]) {   /* the guesses, from the residual this layer receives */
            if (g_pred_rows < n) {
                for (int k = 0; k < 2; k++) { free(g_pred[k]); g_pred[k] = xmalloc((size_t)n * PRED_MAX * sizeof(int), "pred"); }
                free(g_pred_next); g_pred_next = xmalloc((size_t)n * PRED_MAX * sizeof(int), "pred");
                g_pred_rows = n; g_pred_have1 = g_pred_have_next = 0;
            }
            /* lag 1 for this layer was guessed one MoE layer ago */
            int *sw = g_pred[1]; g_pred[1] = g_pred_next; g_pred_next = sw;
            g_pred_have1 = g_pred_have_next;
            predict_guess(m, li, h, n, g_pred[0]);
            int nx = li + 1;
            while (nx < c->n_layers && !c->moe[nx]) nx++;
            g_pred_have_next = nx < c->n_layers;
            if (g_pred_have_next) predict_guess(m, nx, h, n, g_pred_next);
        }
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_attn, H, c->eps);
        attention(m, li, xn, n, m->pos, tmp);
        join(h, tmp, l->ln_post_attn, l->ga_branch, l->ga_resid, n, H, c->eps);
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_ffn, H, c->eps);
        if (c->moe[li]) moe(m, li, xn, n, tmp);
        else { double t0 = now_s(); mlp2(&l->up, &l->down, xn, n, tmp); m->t_dense += now_s() - t0; }
        join(h, tmp, l->ln_post_ffn, l->gf_branch, l->gf_resid, n, H, c->eps);
        if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
    }
    if (trace) { fclose(trace); trace = NULL; }
    traced = 1;
    if (logits) {
        double t0 = now_s();
        int from = all_rows ? 0 : n - 1, rows = n - from;
        for (int t = from; t < n; t++) rmsnorm(xn + (size_t)(t - from) * H, h + (size_t)t * H, m->norm, H, c->eps);
        dw_matmul(logits, xn, rows, &m->head);
        m->t_head += now_s() - t0;
    }
    kv_prefix_record(&m->kvp, ids, m->pos, n);
    m->pos += n;
    m->forwards++;
    free(h); free(xn); free(tmp);
}

/* A prompt in blocks of ERGO_CHUNK rows (default 64): the last block's last row
 * (or every row, for the teacher-forcing dump) comes back in logits. */
static void prefill(Model *m, const int *ids, int n, float *logits, float *all_logits) {
    int chunk = env_int("ERGO_CHUNK", 64);
    if (chunk < 1) chunk = 1;
    for (int b = 0; b < n; b += chunk) {
        int nb = n - b < chunk ? n - b : chunk;
        if (all_logits) forward(m, ids + b, nb, all_logits + (size_t)b * m->c.vocab, 1);
        else forward(m, ids + b, nb, b + nb == n ? logits : NULL, 0);
    }
    if (all_logits && logits) memcpy(logits, all_logits + (size_t)(n - 1) * m->c.vocab, (size_t)m->c.vocab * sizeof(float));
}

/* --------------------------------------------------------------- sampling ---- */

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

/* Temperature + top-p without sorting the vocabulary: the nucleus is found by
 * bisecting on a probability threshold (each pass is one linear scan), then only
 * the tokens above it are drawn from. Same distribution as sort-then-cut. */
static int sample(const float *logits, int vocab, float temperature, float top_p) {
    if (temperature <= 0.0f) return argmax(logits, vocab);
    float top = logits[0];
    for (int i = 1; i < vocab; i++) if (logits[i] > top) top = logits[i];
    float *p = xmalloc((size_t)vocab * sizeof(float), "sampling");
    double total = 0.0;
    for (int i = 0; i < vocab; i++) { p[i] = expf((logits[i] - top) / temperature); total += p[i]; }
    float thr = 0.0f;
    if (top_p > 0.0f && top_p < 1.0f) {
        float lo = 0.0f, hi = 1.0f;   /* the largest threshold whose mass above still reaches top_p */
        for (int it = 0; it < 40; it++) {
            float mid = 0.5f * (lo + hi);
            double mass = 0;
            for (int i = 0; i < vocab; i++) if (p[i] >= mid) mass += p[i];
            if (mass >= top_p * total) lo = mid; else hi = mid;
        }
        thr = lo;
    }
    double kept = 0;
    for (int i = 0; i < vocab; i++) if (p[i] >= thr) kept += p[i];
    double draw = ((double)rand() / RAND_MAX) * kept, acc = 0.0;
    int pick = argmax(logits, vocab);
    for (int i = 0; i < vocab; i++) if (p[i] >= thr) { acc += p[i]; if (acc >= draw) { pick = i; break; } }
    free(p);
    return pick;
}

/* ------------------------------------------------------------------ serve ---- */

/* SERVE=1: the gateway's protocol (serve_codec.h), as mimo.c speaks it, text only. The
 * payload is the prompt already rendered in Ergo's chat format by openai_server.py. */
static const ColiServeWireProfile ergo_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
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
    int cols = c->n_experts, w = 0;
    char *hex = xmalloc((size_t)rows * cols * 2 + 1, "emap");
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
    int cols = c->n_experts, nb = (rows * cols + 7) / 8, bit = 0;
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

/* max_tokens is a ceiling; generation needs at least one free position */
static int serve_budget(int prompt, int requested, int context) {
    if (prompt < 1 || prompt > context) return -1;
    int budget = requested > 0 ? requested : 256;
    int room = context - prompt;
    if (room == 0) return -1;
    return budget < room ? budget : room;
}

static void serve_loop(Model *m, SpmTok *tokenizer, const char *dir) {
    Cfg *c = &m->c;
    coli_serve_stdio_init();
    int eos[8];
    int n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    coli_serve_write_ready(stdout, rss_gb());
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
        if (command.kind != COLI_SERVE_COMMAND_SUBMIT) {
            if (command.kind == COLI_SERVE_COMMAND_IMAGE) coli_serve_write_error(stdout, command.id, "Ergo is text only");
            else if (command.kind == COLI_SERVE_COMMAND_CANCEL) coli_serve_write_error(stdout, command.id, "NOT_FOUND");
            coli_serve_command_dispose(&command);
            continue;
        }
        if (command.has_seed) srand((unsigned)command.seed);
        double started = now_s();
        double disk0 = m->t_disk, expert0 = m->t_expert, attn0 = m->t_attn;
        uint64_t hits0 = m->hits, miss0 = m->miss, fw0 = m->forwards;
        int n_prompt = spm_encode(tokenizer, (const char *)command.payload, (int)command.payload_bytes, ids, m->ctx + 1);
        int budget = serve_budget(n_prompt, command.max_tokens, m->ctx);
        if (budget < 0) {
            char message[160];
            snprintf(message, sizeof(message), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                     n_prompt, command.max_tokens, m->ctx);
            coli_serve_write_error(stdout, command.id, n_prompt < 1 ? "EMPTY_PROMPT" : message);
            coli_serve_command_dispose(&command);
            continue;
        }
        /* A chat client resends the whole transcript: if this prompt begins with the ids the
         * state was built from, only the tail is fed. */
        int reuse = env_int("COLI_KV_PREFIX", 1) ? kv_prefix_reuse(&m->kvp, ids, n_prompt) : 0;
        if (getenv("COLI_PREFIX_LOG"))
            fprintf(stderr, "[PREFIX] %s %d of %d prompt tokens\n", reuse ? "reusing" : "no reuse,", reuse, n_prompt);
        if (!reuse) model_reset(m);
        coli_serve_write_accept(stdout, command.id, n_prompt);
        prefill(m, ids + reuse, n_prompt - reuse, logits, NULL);
        int emitted = 0, limited = 1, cancelled = 0, done_early = 0;
        char piece[1024];
        while (emitted < budget && !cancelled && !done_early) {
            int token = sample(logits, c->vocab, command.temperature, command.top_p);
            int stop = 0;
            for (int i = 0; i < n_eos; i++) if (token == eos[i]) stop = 1;
            if (stop) { limited = 0; break; }
            int written = spm_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
            if (written > 0) coli_serve_write_data(stdout, command.id, piece, (size_t)written);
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
            if (cancelled || done_early || emitted >= budget) break;
            prefill(m, &token, 1, logits, NULL);
        }
        if (cancelled) {
            coli_serve_write_error(stdout, command.id, "CANCELLED");
            coli_serve_command_dispose(&command);
            continue;
        }
        double wall = now_s() - started;
        uint64_t th = m->hits - hits0, tm = m->miss - miss0;
        ColiServeDone done = { emitted, wall > 0 ? emitted / wall : 0.0,
                               (th + tm) ? 100.0 * th / (double)(th + tm) : 0.0, rss_gb(), n_prompt, limited };
        coli_serve_write_done(stdout, command.id, &done);
        serve_line("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %llu\n", wall, n_prompt, emitted,
                   m->t_disk - disk0, 0.0, m->t_expert - expert0, m->t_attn - attn0, 0.0,
                   (unsigned long long)(m->forwards - fw0));
        serve_hits(m);
        serve_emap(m);
        coli_serve_command_dispose(&command);
    }
    free(ids); free(logits);
}

/* ------------------------------------------------------------------- main ---- */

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
    coli_omp_tune_threads("ergo");
    /* Two ways in. The gateway: SNAP=<dir> SERVE=1 ergo <cap>. By hand and in the tests:
     * ergo <dir> [--ids "..." | --prompt "..."] [--ngen N] [--cap N]. */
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
    if (cap <= 0) cap = 64;
    model_load(m, dir, cap);
    Cfg *c = &m->c;
    rt_init("ergo", c->n_layers, c->n_experts);
#ifdef COLI_CUDA
    {   /* COLI_CUDA=1: the dense trunk to the card as far as cu_dense.h's budget goes, in the
         * order of first use (the layers' order); the routed experts stay in RAM and on disk.
         * Only f32 and int8 matrices go up: ERGO_DENSE_BITS=8 is the form that fits a 24 GB card. */
        const char *cu = getenv("COLI_CUDA");
        int dev = 0;
        if (cu && atoi(cu)) {
            if (!coli_cuda_init(&dev, 1)) fprintf(stderr, "[CUDA] ergo: no CUDA device, everything stays on the CPU\n");
            else {
                size_t bytes = 0;
                const DW *all[ERGO_MAX_LAYERS * 6 + 1]; int na = 0;
                all[na++] = &m->head;
                for (int i = 0; i < c->n_layers; i++) {
                    Layer *l = &m->L[i];
                    const DW *mats[6] = { &l->qkv, &l->o, &l->up, &l->down, &l->sup, &l->sdown };
                    for (int k = 0; k < 6; k++) if (mats[k]->w) all[na++] = mats[k];
                }
                for (int k = 0; k < na; k++)
                    if (all[k]->fmt != DW_BF16) bytes += cud_bytes(all[k]->fmt == DW_I8 ? 1 : 0, all[k]->O, all[k]->I, 0);
                if (!bytes) fprintf(stderr, "[CUDA] ergo: the dense matrices are bf16, which the card's path does not take "
                                            "(ERGO_DENSE_BITS=8 sends them up)\n");
                else if (cud_open("ergo", coli_cuda_device_at(0), bytes) && env_int("ERGO_CUDA_DROP_HOST", 0)) {
                    /* ERGO_CUDA_DROP_HOST=1: every matrix up now, and the host copy of each one the
                     * card took freed -- the RAM it held goes to the expert cache, whose slots are
                     * allocated as they first fill. A matrix past the budget keeps its host copy. */
                    int maxi = 1, maxo = 1;
                    for (int k = 0; k < na; k++) { if (all[k]->I > maxi) maxi = all[k]->I; if (all[k]->O > maxo) maxo = all[k]->O; }
                    float *x = xcalloc((size_t)maxi, sizeof(float), "upload row"), *y = xmalloc((size_t)maxo * sizeof(float), "upload out");
                    size_t freed = 0; int dropped = 0;
                    for (int k = 0; k < na; k++) {
                        DW *d = (DW *)all[k];
                        if (d->fmt == DW_BF16) continue;
                        cud_mm(&d->cu, &d->cu_no, y, x, 1, d->fmt == DW_I8 ? 1 : 0, d->w, d->s, d->O, d->I, 0);
                        if (d->cu && !d->cu_no) { freed += dw_bytes(d); free(d->w); d->w = NULL; dropped++; }
                    }
                    free(x); free(y);
#if defined(__linux__)
                    malloc_trim(0);
#endif
                    fprintf(stderr, "[CUDA] ergo: %d dense matrices held by the card alone, %.2f GB of host memory freed, rss %.2f GB\n",
                            dropped, freed / 1e9, rss_gb());
                }
            }
        }
    }
#endif
    int swa = 0, shown_cap = 0;
    for (int i = 0; i < c->n_layers; i++) { swa += c->swa[i]; if (c->moe[i] && !shown_cap) shown_cap = m->cache[i].cap; }
    fprintf(stderr, "[ergo] %d layers (%d sliding window %d, %d global), %d experts top-%d, cache %d/layer, "
                    "ctx %d -- loaded in %.2fs, rss %.2f GB\n",
            c->n_layers, swa, c->window, c->n_layers - swa, c->n_experts, c->topk, shown_cap,
            m->ctx, now_s() - t0, rss_gb());

    char tok_path[4096];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", dir);
    int have_tok = access(tok_path, R_OK) == 0;
    SpmTok tokenizer;
    if (have_tok && spm_load(&tokenizer, tok_path) != 0) have_tok = 0;
    const char *seed = getenv("SEED");
    srand(seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)time(NULL));

    if (env_int("SERVE", 0)) {
        if (!have_tok) { fprintf(stderr, "[ergo] SERVE needs a tokenizer.json this engine reads in %s\n", dir); return 1; }
        serve_loop(m, &tokenizer, dir);
        return 0;
    }
    int *ids = xmalloc(((size_t)m->ctx + 1) * sizeof(int), "ids");
    int n = 0;
    if (ids_text) n = parse_ids(ids_text, ids, m->ctx);
    else if (prompt && have_tok) {
        int bos = env_int("ERGO_BOS", 0);   /* add_bos_token is false in tokenizer_config.json */
        if (bos) ids[n++] = spm_token_id(&tokenizer, "<bos>");
        n += spm_encode(&tokenizer, prompt, (int)strlen(prompt), ids + n, m->ctx - n);
    }
    else { fprintf(stderr, "[ergo] give --ids, or --prompt with a tokenizer.json in the model dir\n"); return 2; }
    if (n < 1 || ids[0] < 0) { fprintf(stderr, "[ergo] empty prompt\n"); return 2; }
    if (n + ngen > m->ctx) { fprintf(stderr, "[ergo] prompt + ngen exceed the context %d\n", m->ctx); return 2; }
    float *logits = xmalloc((size_t)c->vocab * sizeof(float), "logits");
    const char *dump = getenv("ERGO_LOGITS");
    int want_ppl = env_int("ERGO_PPL", 0);   /* teacher-forced perplexity of the prompt: quality beside every speed number */
    float *all = (dump || want_ppl) ? xmalloc((size_t)n * c->vocab * sizeof(float), "all logits") : NULL;
    double tp = now_s();
    prefill(m, ids, n, logits, all);
    double prefill_s = now_s() - tp;
    if (want_ppl && n > 1) {
        double nll = 0;
        for (int t = 0; t + 1 < n; t++) {
            const float *row = all + (size_t)t * c->vocab;
            float top = row[0];
            for (int v = 1; v < c->vocab; v++) if (row[v] > top) top = row[v];
            double z = 0;
            for (int v = 0; v < c->vocab; v++) z += exp((double)row[v] - top);
            nll += log(z) + top - row[ids[t + 1]];
        }
        fprintf(stderr, "[ergo] ppl %.4f over %d predicted tokens (nll %.5f)\n", exp(nll / (n - 1)), n - 1, nll / (n - 1));
    }
    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f || fwrite(all, sizeof(float), (size_t)n * c->vocab, f) != (size_t)n * c->vocab) {
            fprintf(stderr, "[ergo] cannot write %s\n", dump); return 1;
        }
        fclose(f);
    }
    float temperature = getenv("COLI_TEMP") ? (float)atof(getenv("COLI_TEMP")) : 0.0f;
    float top_p = 1.0f;   /* the CLI samples the whole distribution; SERVE=1 takes top_p per request */
    int eos[8], n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    /* phase times of the decode alone: what a profile of the streaming regime wants */
    double d_disk = m->t_disk, d_exp = m->t_expert, d_sh = m->t_shared, d_rt = m->t_router,
           d_attn = m->t_attn, d_dense = m->t_dense, d_head = m->t_head;
    uint64_t h0 = m->hits, m0 = m->miss, b0 = m->bytes_read;
    double td = now_s();
    int produced = 0;
    char piece[1024];
    for (int g = 0; g < ngen; g++) {
        int token = sample(logits, c->vocab, temperature, top_p);
        int stop = 0;
        for (int i = 0; i < n_eos; i++) stop |= token == eos[i];
        if (have_tok && !ids_text) {
            int w = spm_decode(&tokenizer, &token, 1, piece, (int)sizeof(piece));
            fwrite(piece, 1, (size_t)(w > 0 ? w : 0), stdout);
        } else printf("%d ", token);
        fflush(stdout);
        produced++;
        if (stop && have_tok && !ids_text) break;
        if (g + 1 < ngen) prefill(m, &token, 1, logits, NULL);
    }
    printf("\n");
    fflush(stdout);
    double decode_s = now_s() - td;
    uint64_t dh = m->hits - h0, dm = m->miss - m0;
    double dd = m->t_disk - d_disk, de = m->t_expert - d_exp, ds = m->t_shared - d_sh, dr = m->t_router - d_rt,
           da = m->t_attn - d_attn, dn = m->t_dense - d_dense, dhd = m->t_head - d_head;
    fprintf(stderr, "[ergo] prefill %d tokens %.2fs, decode %d tokens %.2fs (%.3f tok/s), rss %.2f GB\n",
            n, prefill_s, produced, decode_s, decode_s > 0 ? produced / decode_s : 0.0, rss_gb());
    fprintf(stderr, "[ergo] decode experts: %llu hits %llu misses (%.1f%% hit), %.2f GB read at %.2f GB/s\n",
            (unsigned long long)dh, (unsigned long long)dm, dh + dm ? 100.0 * dh / (dh + dm) : 0.0,
            (m->bytes_read - b0) / 1e9, dd > 0 ? (m->bytes_read - b0) / 1e9 / dd : 0.0);
    fprintf(stderr, "[ergo] decode time: expert reads %.2fs, expert matmuls %.2fs, shared expert %.2fs, router %.2fs, "
                    "attention %.2fs, dense MLP %.2fs, head %.2fs, other %.2fs\n",
            dd, de, ds, dr, da, dn, dhd, decode_s - dd - de - ds - dr - da - dn - dhd);
    for (int lag = 0; g_predict && lag < 2; lag++)
        if (g_pred_n[lag])
            fprintf(stderr, "[ergo] predict lag %d: of %llu routed picks, %.1f%% were in the top 8 guesses from the residual %s, "
                            "%.1f%% in the top 16, %.1f%% in the top 24\n", lag, (unsigned long long)g_pred_n[lag],
                    100.0 * g_pred_hit[lag][0] / g_pred_n[lag],
                    lag ? "the previous MoE layer received" : "the layer received", 100.0 * g_pred_hit[lag][1] / g_pred_n[lag],
                    100.0 * g_pred_hit[lag][2] / g_pred_n[lag]);
    mirror_report(&m->mir, "[ergo MIRROR]");
#ifdef COLI_CUDA
    if (g_cud.on) cud_report("ergo");
#endif
    rt_destroy();
    return 0;
}
