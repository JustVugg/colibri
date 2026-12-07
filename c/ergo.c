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
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "cli_args.h"
#include "compat.h"
#include "coli_env.h"
#include "json.h"
#include "st.h"
#include "quant.h"
#include "omp_tune.h"
#include "tok.h"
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
    int max_positions;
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
    json_free(root); free(arena); free(text);
}

/* ----------------------------------------------------------- dense weights ---- */

/* A dense matrix [O, I]: the checkpoint's BF16 (ERGO_DENSE_BITS=0), int8 per row (8,
 * the default: Ergo's dense part is 37 GiB at BF16), or f32 (32, the oracle's). */
enum { DW_F32 = 0, DW_BF16 = 1, DW_I8 = 3 };
typedef struct {
    int fmt, O, I;
    void *w;     /* f32 / bf16 / int8 */
    float *s;    /* I8: [O] */
} DW;
static int g_dense_bits = 8;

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

static void dw_matmul(float *y, const float *x, int S, const DW *d) {
    switch (d->fmt) {
    case DW_F32:  matmul(y, x, (const float *)d->w, S, d->I, d->O); break;
    case DW_BF16: matmul_bf16(y, x, (const uint16_t *)d->w, S, d->I, d->O); break;
    case DW_I8:   matmul_q(y, x, (const int8_t *)d->w, d->s, S, d->I, d->O); break;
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

typedef struct { int eid; uint64_t used; uint8_t *buf; } Slot;
typedef struct { Slot *s; int n, cap; int *by_expert; } LCache;
typedef struct { int fd[4]; int64_t off[4]; } ERef;   /* up codes, up scales, down codes, down scales */

typedef struct {
    float *ln_in, *ln_post_attn, *ln_ffn, *ln_post_ffn;
    float *ga_branch, *ga_resid, *gf_branch, *gf_resid;   /* the residual gates, per channel */
    float *qn, *kn;               /* [head_dim] */
    DW qkv, o;
    DW up, down;                  /* the dense MLP */
    float *router, *bias;         /* [E, H], [E] */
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
    int embed_fd; int64_t embed_off;   /* F32 [V, H] on disk, a row read a token */
    DW head;
    float *norm;
    ERef *eref;
    int64_t part[4], e_bytes;
    LCache cache[ERGO_MAX_LAYERS];
    int ctx, pos;
    uint64_t clock, hits, miss, bytes_read, forwards;
    double t_disk, t_expert, t_attn;
} Model;

/* The release keeps a layer's experts as one tensor per projection: expert e's part k
 * is at e * part[k] in that tensor */
static void expert_table_init(Model *m) {
    Cfg *c = &m->c;
    const int64_t H = c->hidden, MI = c->moe_inter, E = c->n_experts;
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
        for (int e = 0; e < c->n_experts; e++) lc->by_expert[e] = -1;
        for (int k = 0; k < cap; k++) lc->s[k].eid = -1;
    }
}

/* an expert into its slot: [up codes | up scales | down codes | down scales] */
static void expert_read(Model *m, int li, int eid, Slot *s) {
    if (!s->buf && posix_memalign((void **)&s->buf, 4096, (size_t)m->e_bytes + 4096)) {
        fprintf(stderr, "[ergo] out of memory for an expert slot\n"); exit(1);
    }
    const ERef *er = &m->eref[(int64_t)li * m->c.n_experts + eid];
    uint8_t *dst = s->buf;
    for (int k = 0; k < 4; k++) {
        st_pread_full(er->fd[k], dst, m->part[k], er->off[k], "pread expert");
        dst += m->part[k];
    }
}

/* Make the experts want[0..n) of layer li resident (n <= cap), their slots in out.
 * Hits keep their slot; misses take the least recently used slots not in want, read
 * in parallel. */
static void experts_ensure(Model *m, int li, const int *want, int n, Slot **out) {
    LCache *lc = &m->cache[li];
    int miss_idx[4096], nmiss = 0;
    uint64_t stamp = ++m->clock;
    for (int j = 0; j < n; j++) {
        int si = lc->by_expert[want[j]];
        if (si >= 0) { out[j] = &lc->s[si]; out[j]->used = stamp; m->hits++; }
        else { out[j] = NULL; miss_idx[nmiss++] = j; }
    }
    for (int k = 0; k < nmiss; k++) {
        int best = -1;
        if (lc->n < lc->cap) best = lc->n++;
        else {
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

static void kv_alloc(Model *m, int ctx) {
    Cfg *c = &m->c;
    m->ctx = ctx;
    const size_t kd = (size_t)c->kv_heads * c->head_dim;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        l->rows = c->global[li] ? ctx : (c->window < ctx ? c->window : ctx);
        free(l->K); free(l->V); free(l->ring_pos);
        l->K = xmalloc((size_t)l->rows * kd * sizeof(float), "K cache");
        l->V = xmalloc((size_t)l->rows * kd * sizeof(float), "V cache");
        l->ring_pos = xmalloc((size_t)l->rows * sizeof(int), "ring positions");
        for (int r = 0; r < l->rows; r++) l->ring_pos[r] = -1;
    }
}

static void model_reset(Model *m) {
    for (int li = 0; li < m->c.n_layers; li++)
        for (int r = 0; r < m->L[li].rows; r++) m->L[li].ring_pos[r] = -1;
    m->pos = 0;
}

/* sig(w) on the branch and sqrt(1 + sig(w)) * exp(-softplus(w) / 2) on the residual,
 * as ErgoResidualGate computes them in float32 (softplus: torch's, linear past 20) */
static void residual_gate(shards *S, const char *name, int H, float **branch, float **resid) {
    float *w = load_vec(S, name, H);
    *branch = xmalloc((size_t)H * sizeof(float), name);
    *resid = xmalloc((size_t)H * sizeof(float), name);
    for (int i = 0; i < H; i++) {
        float b = sigmoidf(w[i]);
        float sp = w[i] > 20.0f ? w[i] : log1pf(expf(w[i]));
        (*branch)[i] = b;
        (*resid)[i] = sqrtf(1.0f + b) * expf(-0.5f * sp);
    }
    free(w);
}

static void model_load(Model *m, const char *dir, int cap) {
    Cfg *c = &m->c;
    load_cfg(c, dir);
    st_init_multi(&m->S, dir, getenv("ERGO_DIRS"));
    g_dense_bits = env_int("ERGO_DENSE_BITS", 8);
    if (g_dense_bits != 0 && g_dense_bits != 8 && g_dense_bits != 32) {
        fprintf(stderr, "[ergo] ERGO_DENSE_BITS must be 0 (native BF16), 8 or 32\n"); exit(1);
    }
    const int H = c->hidden, hd = c->head_dim, E = c->n_experts;
    {
        int64_t sh[2] = {c->vocab, H};
        st_tensor *t = need(&m->S, "tok_embeddings.weight", 2, 2, sh);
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
        residual_gate(&m->S, LNAME("post_attention_residual.scale"), H, &l->ga_branch, &l->ga_resid);
        residual_gate(&m->S, LNAME("post_ffn_residual.scale"), H, &l->gf_branch, &l->gf_resid);
        l->qn = load_vec(&m->S, LNAME("attention.q_norm.weight"), hd);
        l->kn = load_vec(&m->S, LNAME("attention.k_norm.weight"), hd);
        dw_load_bf16(&l->qkv, &m->S, LNAME("attention.wqkv.weight"), (c->heads + 2 * c->kv_heads) * hd, H, 0);
        dw_load_bf16(&l->o, &m->S, LNAME("attention.wo.weight"), H, c->heads * hd, 0);
        if (!c->moe[li]) {
            dw_load_bf16(&l->up, &m->S, LNAME("feed_forward.up.weight"), c->dense_inter, H, 0);
            dw_load_bf16(&l->down, &m->S, LNAME("feed_forward.down.weight"), H, c->dense_inter, 0);
            continue;
        }
        {   /* the router in f32, as ErgoTopkRouter keeps it, transposed from (in, out) */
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
        dw_load_bf16(&l->sup, &m->S, LNAME("feed_forward.shared_up_proj"), c->shared_inter, H, 1);
        dw_load_bf16(&l->sdown, &m->S, LNAME("feed_forward.shared_down_proj"), H, c->shared_inter, 1);
        l->snorm = load_vec(&m->S, LNAME("feed_forward.shared_expert_output_norm.scale"), H);
#undef LNAME
    }
    int any_moe = 0;
    for (int li = 0; li < c->n_layers; li++) any_moe |= c->moe[li];
    if (any_moe) { expert_table_init(m); cache_init(m, cap); }
    /* coli --ctx arrives as CTX; ERGO_CTX wins over it */
    const char *ctx_text = getenv("ERGO_CTX");
    if (!ctx_text || !*ctx_text) ctx_text = getenv("CTX");
    int ctx = (ctx_text && *ctx_text) ? atoi(ctx_text) : 8192;
    if (ctx > c->max_positions) ctx = c->max_positions;
    if (ctx < 16) ctx = 16;
    kv_alloc(m, ctx);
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
static void rope(float *v, int hd, int pos) {
    for (int i = 0; i < hd / 2; i++) {
        double ang = (double)pos * (double)g_inv_freq[i];
        float cs = (float)cos(ang), sn = (float)sin(ang);
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cs - b * sn;
        v[2 * i + 1] = b * cs + a * sn;
    }
}

/* Attention of n rows at positions p0.. of layer li: xn the normed input [n, H], out
 * wo's output [n, H]. A sliding layer sees its last `window` positions (itself
 * included), a global one everything. */
static void attention(Model *m, int li, const float *xn, int n, int p0, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int nh = c->heads, kvh = c->kv_heads, hd = c->head_dim, glob = c->global[li];
    const int qd = nh * hd, kd = kvh * hd, rows = qd + 2 * kd;
    double t0 = now_s();
    float *qkv = xmalloc((size_t)n * rows * sizeof(float), "qkv");
    dw_matmul(qkv, xn, n, &l->qkv);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++) {
        float *q = qkv + (size_t)t * rows, *kk = q + qd;
        for (int h = 0; h < nh; h++) rmsnorm(q + h * hd, q + h * hd, l->qn, hd, c->eps);
        for (int h = 0; h < kvh; h++) rmsnorm(kk + h * hd, kk + h * hd, l->kn, hd, c->eps);
        if (!glob) {
            for (int h = 0; h < nh; h++) rope(q + h * hd, hd, p0 + t);
            for (int h = 0; h < kvh; h++) rope(kk + h * hd, hd, p0 + t);
        } else if (c->qk_scale > 0) {
            for (int i = 0; i < qd; i++) q[i] *= c->qk_scale;
            for (int i = 0; i < kd; i++) kk[i] *= c->qk_scale;
        }
    }
    /* Keys this block can see: [lo, p0 + n). A sliding layer's ring still holds the
     * ones before p0; a global layer's cache holds everything, the block written first. */
    const int window = glob ? 0 : c->window;
    const int lo = glob ? 0 : (p0 - (window - 1) > 0 ? p0 - (window - 1) : 0);
    const int nkeys = p0 + n - lo;
    float *Kc, *Vc;
    if (!glob) {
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
    const float scale = 1.0f / sqrtf((float)hd);
    const int group = nh / kvh;
    #pragma omp parallel
    {
        float *score = xmalloc((size_t)nkeys * sizeof(float), "scores");
        #pragma omp for collapse(2) schedule(static)
        for (int t = 0; t < n; t++) {
            for (int h = 0; h < nh; h++) {
                const int p = p0 + t, kh = h / group;
                const int first = window ? (p - (window - 1) > lo ? p - (window - 1) : lo) : 0;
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
                    const float w = score[j - first] / den;
                    for (int i = 0; i < hd; i++) o[i] += w * vr[i];
                }
            }
        }
        free(score);
    }
    if (!glob) {   /* the ring keeps the block's last `window` positions */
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
    dw_matmul(out, ctxv, n, &l->o);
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
    int *first = xmalloc((size_t)(cap + 1) * sizeof(int), "expert pair offsets");
    float *xg = xmalloc((size_t)n * K * H * sizeof(float), "expert inputs");
    float *u = xmalloc((size_t)n * K * MI * sizeof(float), "expert up");
    float *d = xmalloc((size_t)n * K * H * sizeof(float), "expert down");
    const int BLOCK_ROWS = 256;
    Slot *slots[4096];
    for (int b = 0; b < nu; b += cap) {
        const int nb = nu - b < cap ? nu - b : cap;
        experts_ensure(m, li, uni + b, nb, slots);
        double t0 = now_s();
        int total = 0;
        for (int j = 0; j < nb; j++) {
            const int e = uni[b + j];
            first[j] = total;
            for (int i = 0; i < n * K; i++) if (sel[i] == e) pair[total++] = i;
        }
        first[nb] = total;
        for (int i = 0; i < total; i++)
            memcpy(xg + (size_t)i * H, xn + (size_t)(pair[i] / K) * H, (size_t)H * sizeof(float));
        const int up_blocks = (MI + BLOCK_ROWS - 1) / BLOCK_ROWS, down_blocks = (H + BLOCK_ROWS - 1) / BLOCK_ROWS;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < nb * up_blocks; task++) {
            const int j = task / up_blocks, blk = task % up_blocks, r = first[j + 1] - first[j];
            if (!r) continue;
            const int o0 = blk * BLOCK_ROWS, rows = MI - o0 < BLOCK_ROWS ? MI - o0 : BLOCK_ROWS;
            const uint8_t *q = slots[j]->buf, *s = q + m->part[0];
            float tmp[4 * 256];
            float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
            matmul_mxfp4(scratch, xg + (size_t)first[j] * H, q + (size_t)o0 * (H / 2), s + (size_t)o0 * (H / 32), r, H, rows);
            for (int i = 0; i < r; i++) {
                float *dst = u + (size_t)(first[j] + i) * MI + o0;
                for (int o = 0; o < rows; o++) dst[o] = relu2(scratch[(size_t)i * rows + o]);
            }
            if (scratch != tmp) free(scratch);
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < nb * down_blocks; task++) {
            const int j = task / down_blocks, blk = task % down_blocks, r = first[j + 1] - first[j];
            if (!r) continue;
            const int o0 = blk * BLOCK_ROWS, rows = H - o0 < BLOCK_ROWS ? H - o0 : BLOCK_ROWS;
            const uint8_t *q = slots[j]->buf + m->part[0] + m->part[1], *s = q + m->part[2];
            float tmp[4 * 256];
            float *scratch = r * rows <= (int)(sizeof(tmp) / sizeof(tmp[0])) ? tmp : xmalloc((size_t)r * rows * sizeof(float), "expert scratch");
            matmul_mxfp4(scratch, u + (size_t)first[j] * MI, q + (size_t)o0 * (MI / 2), s + (size_t)o0 * (MI / 32), r, MI, rows);
            for (int i = 0; i < r; i++)
                memcpy(d + (size_t)(first[j] + i) * H + o0, scratch + (size_t)i * rows, (size_t)rows * sizeof(float));
            if (scratch != tmp) free(scratch);
        }
        /* each pair's output through its expert's RMSNorm, into its (row, choice) place */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < total; i++) {
            const int e = sel[pair[i]];
            rmsnorm(y + (size_t)pair[i] * H, d + (size_t)i * H, l->enorm + (size_t)e * H, H, c->eps);
        }
        m->t_expert += now_s() - t0;
    }
    free(first); free(xg); free(u); free(d); free(pair); free(uni);
}

/* Route every row, run the chosen experts, add each row's in its own routing order,
 * then the shared expert. out [n, H]. */
static void moe(Model *m, int li, const float *xn, int n, float *out) {
    Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int H = c->hidden, E = c->n_experts, K = c->topk;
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
            s[j] = rt_router_pick(best, j, E, li);
            w[j] = score[s[j]];
        }
        float sum = 0;
        for (int j = 0; j < K; j++) sum += w[j];
        for (int j = 0; j < K; j++) w[j] = w[j] / (sum + 1e-20f) * c->route_scale;
        rt_route(li, t, s, w, K);
    }
    free(logits);
    float *y = xmalloc((size_t)n * K * H * sizeof(float), "expert out");
    moe_cpu(m, li, xn, n, sel, y);
    float *sh = xmalloc((size_t)n * H * sizeof(float), "shared expert");
    mlp_relu2(&l->sup, &l->sdown, xn, n, sh);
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
    free(y); free(sh); free(sel); free(wt);
}

static void embed_rows(Model *m, const int *ids, int n, float *h) {
    const int H = m->c.hidden;
    for (int t = 0; t < n; t++) {
        const int id = ids[t];
        if (id < 0 || id >= m->c.vocab) { fprintf(stderr, "[ergo] token id %d out of range\n", id); exit(1); }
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
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_in, H, c->eps);
        attention(m, li, xn, n, p0, tmp);
        gate_in(h, tmp, n, H, l->ln_post_attn, l->ga_branch, l->ga_resid, c->eps);
        if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_ffn, H, c->eps);
        if (c->moe[li]) moe(m, li, xn, n, tmp);
        else mlp_relu2(&l->up, &l->down, xn, n, tmp);
        gate_in(h, tmp, n, H, l->ln_post_ffn, l->gf_branch, l->gf_resid, c->eps);
        if (trace) fwrite(h, sizeof(float), (size_t)n * H, trace);
    }
}

/* One block of n tokens at m->pos. logits: NULL, or [n, V] when all_rows, else [V] for
 * the last row. */
static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    Cfg *c = &m->c;
    const int H = c->hidden;
    if (m->pos + n > m->ctx) { fprintf(stderr, "[ergo] context full (%d + %d > %d)\n", m->pos, n, m->ctx); exit(1); }
    float *h = xmalloc((size_t)n * H * sizeof(float), "residual");
    float *xn = xmalloc((size_t)n * H * sizeof(float), "normed");
    float *tmp = xmalloc((size_t)n * H * sizeof(float), "block out");
    embed_rows(m, ids, n, h);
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
        for (int t = from; t < n; t++) rmsnorm(xn + (size_t)(t - from) * H, h + (size_t)t * H, m->norm, H, c->eps);
        dw_matmul(logits, xn, rows, &m->head);
    }
    m->pos += n;
    m->forwards++;
    free(h); free(xn); free(tmp);
}

/* A prompt in blocks of ERGO_CHUNK rows (default 64): the last row's logits, or every
 * row's into all_logits (the teacher-forcing dump). */
static void prefill(Model *m, const int *ids, int n, float *logits, float *all_logits) {
    int chunk = env_int("ERGO_CHUNK", 64);
    if (chunk < 1) chunk = 1;
    const int V = m->c.vocab;
    for (int b = 0; b < n; b += chunk) {
        const int nb = n - b < chunk ? n - b : chunk;
        if (all_logits) forward(m, ids + b, nb, all_logits + (size_t)b * V, 1);
        else forward(m, ids + b, nb, b + nb == n ? logits : NULL, 0);
    }
    if (all_logits && logits) memcpy(logits, all_logits + (size_t)(n - 1) * V, (size_t)V * sizeof(float));
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}
static int sample(const float *logits, int vocab, float temperature) {
    if (temperature <= 0) return argmax(logits, vocab);
    const float mx = logits[argmax(logits, vocab)];
    double sum = 0;
    for (int i = 0; i < vocab; i++) sum += exp((logits[i] - mx) / temperature);
    double r = (double)rand() / ((double)RAND_MAX + 1.0) * sum, acc = 0;
    for (int i = 0; i < vocab; i++) { acc += exp((logits[i] - mx) / temperature); if (acc >= r) return i; }
    return vocab - 1;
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
    if (cap <= 0) cap = 64;
    model_load(m, dir, cap);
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
    prefill(m, ids, n, logits, all);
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
    int produced = 0;
    char piece[512];
    for (int g = 0; g < ngen; g++) {
        int token = sample(logits, c->vocab, temperature);
        int stop = 0;
        for (int i = 0; i < n_eos; i++) stop |= token == eos[i];
        if (have_tok && !ids_text) {
            int w = tok_decode(&tokenizer, &token, 1, piece, (int)sizeof(piece));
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
    double total = prefill_s + decode_s;
    fprintf(stderr, "[ergo] prefill %d tokens %.2fs, decode %d tokens %.2fs (%.2f tok/s), experts %llu hits "
                    "%llu misses %.1f MB read, rss %.2f GB\n"
                    "[ergo] time: expert reads %.2fs (%.2f GB/s), expert matmuls %.2fs, attention %.2fs, "
                    "the rest (dense MLP, router, head) %.2fs\n",
            n, prefill_s, produced, decode_s, decode_s > 0 ? produced / decode_s : 0.0,
            (unsigned long long)m->hits, (unsigned long long)m->miss, m->bytes_read / 1e6, rss_gb(),
            m->t_disk, m->t_disk > 0 ? m->bytes_read / 1e9 / m->t_disk : 0.0, m->t_expert, m->t_attn,
            total - m->t_disk - m->t_expert - m->t_attn);
    (void)model_reset;
    return 0;
}
