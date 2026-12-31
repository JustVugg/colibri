/* ministral.c -- Ministral 3 (model_type ministral3, GGUF arch mistral3), text only, CPU.
 *
 * A dense decoder: RMSNorm, grouped-query attention with YaRN RoPE, a SiLU-gated MLP.
 * Its own engine: colibri.c (MLA + experts) and qwen36.c are not involved.
 *
 * On the CPU; on a Vulkan GPU with make VK=1 and COLI_VULKAN=1 (ministral_vk.h).
 *
 * Loads either
 *   - a Hugging Face folder (config.json, *.safetensors, tokenizer.json): BF16, F16 or F32;
 *   - a llama.cpp GGUF (tokenizer.json beside it for text), any type ggml_quants.h decodes.
 * The matrices stay in the file's own format, memory-mapped read-only.
 *
 * Two layouts of the rotary pairs: HF rotates (j, j + d/2); llama.cpp's converter reorders
 * the q/k rows and rotates (2j, 2j + 1). `pairwise` selects the second for a GGUF.
 *
 *   ./ministral MODEL [-p TEXT | --ids "1 2 3"] [-n N] [--ctx N] [--temp T] [--seed S]
 *   ./ministral MODEL --chat
 *   SERVE=1 SNAP=MODEL ./ministral [cap]   the gateway's protocol (coli chat/serve/web);
 *                                          CTX sets the context, the cap is ignored
 *   --print-ids            generated token ids instead of text
 *   --dump-logits FILE     the prompt's logits, float32 [prompt_len, vocab], then exit
 *   --chunk N              prompt tokens per forward (default 32)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dirent.h>
#include <time.h>
#include "cpu_check.h"
#include "st.h"
#include "gguf.h"
#include "tok.h"
#include "serve_codec.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "omp_tune.h"

#define DIE(...) do { fprintf(stderr, "ministral: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

typedef struct { const uint8_t *w; int type, in, out; } Mat;
typedef struct {
    Mat q, k, v, o, gate, up, down;
    float *norm_in, *norm_post;
    float *K, *V;              /* [ctx][kv_heads * head_dim] */
} Layer;
typedef struct {
    int hidden, layers, heads, kv_heads, hd, inter, vocab, max_pos;
    float eps, theta, yarn_factor, beta_fast, beta_slow, mscale, mscale_all, attn_factor, temp_beta;
    int yarn_orig;             /* 0: plain RoPE */
    int pairwise;
    int n_stop, stop[8];
} Cfg;
typedef struct {
    Cfg c;
    Mat embed, head;
    float *norm;
    Layer *L;
    float *inv_freq, rope_scale;
    int ctx, pos;              /* cache capacity, positions filled */
    shards st;                 /* safetensors */
    gguf_ctx gg;               /* or a GGUF */
    int is_gguf;
} Model;

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) DIE("out of memory (%zu bytes)", n); return p; }

static char *slurp(const char *path, int required) {
    FILE *f = fopen(path, "rb");
    if (!f) { if (required) DIE("cannot open %s", path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < 0 || n > (256L << 20)) DIE("%s: larger than 256 MB", path);
    char *b = xmalloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) DIE("%s: short read", path);
    b[n] = 0; fclose(f);
    return b;
}

/* ---------------- configuration ---------------- */
static double jnum(jval *o, const char *k, double def) {
    jval *v = json_get(o, k);
    return v && v->t == J_NUM ? v->num : def;
}
static void add_stop(Cfg *c, int id) {
    for (int i = 0; i < c->n_stop; i++) if (c->stop[i] == id) return;
    if (c->n_stop < 8) c->stop[c->n_stop++] = id;
}
static void add_stops(Cfg *c, jval *e) {
    if (!e) return;
    if (e->t == J_NUM) add_stop(c, (int)e->num);
    else if (e->t == J_ARR) for (int i = 0; i < e->len; i++) if (e->kids[i]->t == J_NUM) add_stop(c, (int)e->kids[i]->num);
}
static void cfg_hf(Cfg *c, const char *dir) {
    char path[4096]; snprintf(path, sizeof path, "%s/config.json", dir);
    char *text = slurp(path, 1);
    jval *root = json_parse_checked(text);
    if (!root) DIE("%s: malformed JSON", path);
    jval *t = json_get(root, "text_config");
    if (!t) t = root;
    jval *mt = json_get(t, "model_type");
    if (!mt || mt->t != J_STR || strcmp(mt->str, "ministral3"))
        DIE("%s: model_type %s is not ministral3", path, mt && mt->t == J_STR ? mt->str : "(none)");
    jval *sw = json_get(t, "sliding_window");
    if (sw && sw->t != J_NULL) DIE("sliding_window is set: not implemented");
    jval *act = json_get(t, "hidden_act");
    if (act && act->t == J_STR && strcmp(act->str, "silu")) DIE("hidden_act %s: only silu", act->str);
    c->hidden = (int)jnum(t, "hidden_size", 0);
    c->layers = (int)jnum(t, "num_hidden_layers", 0);
    c->heads = (int)jnum(t, "num_attention_heads", 0);
    c->kv_heads = (int)jnum(t, "num_key_value_heads", 0);
    c->hd = (int)jnum(t, "head_dim", c->heads > 0 ? c->hidden / c->heads : 0);
    c->inter = (int)jnum(t, "intermediate_size", 0);
    c->vocab = (int)jnum(t, "vocab_size", 0);
    c->max_pos = (int)jnum(t, "max_position_embeddings", 4096);
    c->eps = (float)jnum(t, "rms_norm_eps", 1e-5);

    jval *rp = json_get(t, "rope_parameters");
    if (!rp) rp = json_get(t, "rope_scaling");
    c->theta = (float)jnum(rp, "rope_theta", jnum(t, "rope_theta", 10000.0));
    jval *type = rp ? json_get(rp, "rope_type") : NULL;
    if (type && type->t == J_STR && !strcmp(type->str, "yarn")) {
        c->yarn_orig = (int)jnum(rp, "original_max_position_embeddings", 0);
        if (c->yarn_orig <= 0) DIE("yarn without original_max_position_embeddings");
        c->yarn_factor = (float)jnum(rp, "factor", (double)c->max_pos / c->yarn_orig);
        c->beta_fast = (float)jnum(rp, "beta_fast", 32); if (c->beta_fast == 0) c->beta_fast = 32;
        c->beta_slow = (float)jnum(rp, "beta_slow", 1);  if (c->beta_slow == 0) c->beta_slow = 1;
        c->mscale = (float)jnum(rp, "mscale", 0);
        c->mscale_all = (float)jnum(rp, "mscale_all_dim", 0);
        c->attn_factor = (float)jnum(rp, "attention_factor", 0);
        c->temp_beta = (float)jnum(rp, "llama_4_scaling_beta", 0);
        jval *tr = json_get(rp, "truncate");
        if (tr && tr->t == J_BOOL && !tr->boolean) DIE("rope truncate=false: not implemented");
    } else if (type && type->t == J_STR && strcmp(type->str, "default")) {
        DIE("rope_type %s: not implemented", type->str);
    }
    add_stops(c, json_get(root, "eos_token_id"));
    add_stops(c, json_get(t, "eos_token_id"));
    snprintf(path, sizeof path, "%s/generation_config.json", dir);
    char *gen = slurp(path, 0);
    if (gen) { jval *g = json_parse_checked(gen); if (g) add_stops(c, json_get(g, "eos_token_id")); json_free(g); free(gen); }
    json_free(root); free(text);
}
/* A folder holding a GGUF and no safetensors (what coli passes): the path of the GGUF in it.
 * The vision projector (mmproj-*) is not the model. */
static void folder_gguf(const char *dir, char *out, size_t cap) {
    snprintf(out, cap, "%s", dir);
    DIR *d = opendir(dir);
    if (!d) return;                              /* a file, or nothing: the loader says which */
    char found[1024] = "";
    int n = 0, st = 0;
    for (struct dirent *e; (e = readdir(d));) {
        size_t len = strlen(e->d_name);
        if (len > 12 && !strcmp(e->d_name + len - 12, ".safetensors")) st = 1;
        if (len > 5 && !strcmp(e->d_name + len - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)
            && !strstr(e->d_name, "-mmproj")) {
            n++;
            snprintf(found, sizeof found, "%s", e->d_name);
        }
    }
    closedir(d);
    if (st || !n) return;
    if (n > 1) DIE("%s holds %d GGUF files: keep one, or pass the file itself", dir, n);
    snprintf(out, cap, "%s/%s", dir, found);
}
static void cfg_gguf(Cfg *c, const gguf_ctx *g) {
    const char *arch = gguf_get_str(g, "general.architecture");
    if (!arch || strcmp(arch, "mistral3")) DIE("GGUF architecture %s is not mistral3", arch ? arch : "(none)");
    char k[128];
    #define KEY(s) (snprintf(k, sizeof k, "mistral3.%s", s), k)
    if (gguf_get_int(g, KEY("expert_count"), 0) > 0) DIE("GGUF has experts: not a Ministral 3");
    if (gguf_get_int(g, KEY("attention.sliding_window"), 0) > 0) DIE("sliding window: not implemented");
    c->hidden = (int)gguf_get_int(g, KEY("embedding_length"), 0);
    c->layers = (int)gguf_get_int(g, KEY("block_count"), 0);
    c->heads = (int)gguf_get_int(g, KEY("attention.head_count"), 0);
    c->kv_heads = (int)gguf_get_int(g, KEY("attention.head_count_kv"), 0);
    c->hd = (int)gguf_get_int(g, KEY("attention.key_length"), c->heads > 0 ? c->hidden / c->heads : 0);
    c->inter = (int)gguf_get_int(g, KEY("feed_forward_length"), 0);
    c->max_pos = (int)gguf_get_int(g, KEY("context_length"), 4096);
    c->eps = (float)gguf_get_float(g, KEY("attention.layer_norm_rms_epsilon"), 1e-5);
    c->theta = (float)gguf_get_float(g, KEY("rope.freq_base"), 10000.0);
    const char *sc = gguf_get_str(g, KEY("rope.scaling.type"));
    if (sc && !strcmp(sc, "yarn")) {
        c->yarn_factor = (float)gguf_get_float(g, KEY("rope.scaling.factor"), 1.0);
        c->yarn_orig = (int)gguf_get_int(g, KEY("rope.scaling.original_context_length"), 0);
        if (c->yarn_orig <= 0) DIE("GGUF yarn without original_context_length");
        c->beta_fast = (float)gguf_get_float(g, KEY("rope.scaling.yarn_beta_fast"), 32);
        c->beta_slow = (float)gguf_get_float(g, KEY("rope.scaling.yarn_beta_slow"), 1);
        /* llama.cpp's yarn_log_multiplier is HF's mscale_all_dim, with mscale 1 */
        c->mscale_all = (float)gguf_get_float(g, KEY("rope.scaling.yarn_log_multiplier"), 0);
        c->mscale = c->mscale_all != 0 ? 1.f : 0.f;
        c->attn_factor = (float)gguf_get_float(g, KEY("rope.scaling.attn_factor"), 0);
    } else if (sc && strcmp(sc, "none")) DIE("GGUF rope scaling %s: not implemented", sc);
    c->temp_beta = (float)gguf_get_float(g, KEY("attention.temperature_scale"), 0);
    #undef KEY
    c->pairwise = 1;
    int64_t eos = gguf_get_int(g, "tokenizer.ggml.eos_token_id", -1);
    if (eos >= 0) add_stop(c, (int)eos);
}
static void cfg_check(const Cfg *c) {
    #define RANGE(f, lo, hi) if (!(c->f >= (lo) && c->f <= (hi))) DIE("config: " #f " out of range")
    RANGE(hidden, 1, 1 << 16); RANGE(layers, 1, 256); RANGE(heads, 1, 512); RANGE(kv_heads, 1, 512);
    RANGE(hd, 2, 4096); RANGE(inter, 1, 1 << 20); RANGE(max_pos, 1, 1 << 24);
    RANGE(eps, 0.f, 1.f); RANGE(theta, 1.001f, 1e9f); RANGE(temp_beta, 0.f, 10.f);
    #undef RANGE
    if (c->heads % c->kv_heads) DIE("config: heads %d not a multiple of kv_heads %d", c->heads, c->kv_heads);
    if (c->hd % 2) DIE("config: odd head_dim %d", c->hd);
    if ((int64_t)c->heads * c->hd > (1 << 18)) DIE("config: heads * head_dim too large");
    if (c->yarn_orig && !(c->yarn_factor >= 1.f && c->yarn_factor < 1e6f)) DIE("config: yarn factor out of range");
}

/* ---------------- weights ---------------- */
/* A tensor's bytes, mapped, with its row length and row count checked against the config. */
static const uint8_t *tensor(Model *m, const char *name, int in, int out, int *type) {
    int fd; int64_t off, nbytes;
    if (m->is_gguf) {
        const gguf_tensor *t = gguf_find(&m->gg, name);
        if (!t) DIE("missing tensor %s", name);
        int64_t rows = t->n_dims > 1 ? t->ne[1] : 1;
        if (t->n_dims > 2 || t->ne[0] != in || rows != out) DIE("tensor %s: unexpected shape", name);
        *type = t->type; fd = m->gg.fds[t->file]; off = (int64_t)t->off; nbytes = t->nbytes;
    } else {
        st_tensor *t = st_find(&m->st, name);
        if (!t) DIE("missing tensor %s", name);
        int ok = out == 1 ? t->rank == 1 && t->shape[0] == in
                          : t->rank == 2 && t->shape[0] == out && t->shape[1] == in;
        if (!ok) DIE("tensor %s: unexpected shape", name);
        if (t->dtype > 2) DIE("tensor %s: %s weights are not supported (BF16, F16, F32)", name, st_dtype_name(t->dtype));
        *type = t->dtype == 0 ? GQ_BF16 : t->dtype == 1 ? GQ_F16 : GQ_F32;
        fd = t->fd; off = t->off; nbytes = t->nbytes;
    }
    int64_t rb = gq_row_bytes(*type, in);
    if (rb <= 0 || nbytes != rb * out) DIE("tensor %s: %lld bytes do not match its shape", name, (long long)nbytes);
    compat_ro_map map; const void *data;
    if (compat_map_readonly(fd, off, (size_t)nbytes, &map, &data)) DIE("tensor %s: mmap failed", name);
    return data;       /* mapped for the life of the process */
}
static Mat mat(Model *m, const char *name, int in, int out) {
    Mat a = { .in = in, .out = out };
    a.w = tensor(m, name, in, out, &a.type);
    return a;
}
static float *vec(Model *m, const char *name, int n) {
    int type; const uint8_t *w = tensor(m, name, n, 1, &type);
    float *v = xmalloc((size_t)n * sizeof(float));
    if (gq_dequant_row(type, w, v, n)) DIE("tensor %s: cannot decode type %d", name, type);
    return v;
}
static void mul(float *y, const float *x, const Mat *a, int S) {
    if (gq_matmul_f32(y, x, a->w, a->type, S, a->in, a->out)) DIE("unsupported weight type %d", a->type);
}

static void load_weights(Model *m) {
    Cfg *c = &m->c;
    const int D = c->hidden, Q = c->heads * c->hd, KV = c->kv_heads * c->hd, F = c->inter;
    const int g = m->is_gguf;
    const char *pre = "";
    if (!g) {
        if (st_has(&m->st, "language_model.model.norm.weight")) pre = "language_model.model.";
        else if (st_has(&m->st, "model.language_model.norm.weight")) pre = "model.language_model.";
        else pre = "model.";
    }
    char nm[256];
    #define N(hf, gg) (g ? snprintf(nm, sizeof nm, "%s", gg) : snprintf(nm, sizeof nm, "%s%s", pre, hf), nm)
    #define NL(hf, gg) (g ? snprintf(nm, sizeof nm, "blk.%d." gg, i) : snprintf(nm, sizeof nm, "%slayers.%d." hf, pre, i), nm)
    m->embed = mat(m, N("embed_tokens.weight", "token_embd.weight"), D, c->vocab);
    m->norm = vec(m, N("norm.weight", "output_norm.weight"), D);
    const char *head = g ? "output.weight"
        : st_has(&m->st, "language_model.lm_head.weight") ? "language_model.lm_head.weight" : "lm_head.weight";
    int has_head = g ? gguf_find(&m->gg, head) != NULL : st_has(&m->st, head);
    m->head = has_head ? mat(m, head, D, c->vocab) : m->embed;   /* tied */
    m->L = calloc((size_t)c->layers, sizeof *m->L);
    if (!m->L) DIE("out of memory");
    for (int i = 0; i < c->layers; i++) {
        Layer *l = &m->L[i];
        l->norm_in = vec(m, NL("input_layernorm.weight", "attn_norm.weight"), D);
        l->norm_post = vec(m, NL("post_attention_layernorm.weight", "ffn_norm.weight"), D);
        l->q = mat(m, NL("self_attn.q_proj.weight", "attn_q.weight"), D, Q);
        l->k = mat(m, NL("self_attn.k_proj.weight", "attn_k.weight"), D, KV);
        l->v = mat(m, NL("self_attn.v_proj.weight", "attn_v.weight"), D, KV);
        l->o = mat(m, NL("self_attn.o_proj.weight", "attn_output.weight"), Q, D);
        l->gate = mat(m, NL("mlp.gate_proj.weight", "ffn_gate.weight"), D, F);
        l->up = mat(m, NL("mlp.up_proj.weight", "ffn_up.weight"), D, F);
        l->down = mat(m, NL("mlp.down_proj.weight", "ffn_down.weight"), F, D);
        l->K = xmalloc((size_t)m->ctx * KV * sizeof(float));
        l->V = xmalloc((size_t)m->ctx * KV * sizeof(float));
    }
    #undef N
    #undef NL
}

/* ---------------- RoPE (transformers' _compute_yarn_parameters) ---------------- */
static double yarn_mscale(double scale, double mscale) { return scale <= 1 ? 1.0 : 0.1 * mscale * log(scale) + 1.0; }
static void rope_init(Model *m) {
    Cfg *c = &m->c;
    const int d = c->hd, h = d / 2;
    m->inv_freq = xmalloc((size_t)h * sizeof(float));
    m->rope_scale = 1.f;
    double low = 0, high = 0;
    if (c->yarn_orig) {
        double lt = 2 * log(c->theta);
        low = floor(d * log(c->yarn_orig / (c->beta_fast * 2 * M_PI)) / lt);
        high = ceil(d * log(c->yarn_orig / (c->beta_slow * 2 * M_PI)) / lt);
        if (low < 0) low = 0;
        if (high > d - 1) high = d - 1;
        if (low == high) high += 0.001;
        double f = c->yarn_factor;
        m->rope_scale = (float)(c->attn_factor != 0 ? c->attn_factor
                      : c->mscale != 0 && c->mscale_all != 0 ? yarn_mscale(f, c->mscale) / yarn_mscale(f, c->mscale_all)
                      : yarn_mscale(f, 1.0));
    }
    for (int j = 0; j < h; j++) {
        double base = pow(c->theta, (double)(2 * j) / d), v = 1.0 / base;
        if (c->yarn_orig) {
            double ramp = (j - low) / (high - low);
            ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
            double keep = 1 - ramp;                      /* 1: the original frequency */
            v = (1.0 / (c->yarn_factor * base)) * (1 - keep) + v * keep;
        }
        m->inv_freq[j] = (float)v;
    }
}
static void rope_apply(const Model *m, float *x, const float *cs, const float *sn) {
    const int h = m->c.hd / 2, pair = m->c.pairwise;
    for (int j = 0; j < h; j++) {
        int i0 = pair ? 2 * j : j, i1 = pair ? 2 * j + 1 : j + h;
        float a = x[i0], b = x[i1];
        x[i0] = a * cs[j] - b * sn[j];
        x[i1] = b * cs[j] + a * sn[j];
    }
}

/* ---------------- forward ---------------- */
static void rmsnorm(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0;
    for (int i = 0; i < D; i++) ms += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * w[i];
}

/* Layers `from` onwards on the CPU: x [S][hidden] at positions m->pos.., in place. */
static void cpu_layers(Model *m, int from, float *x, int S) {
    Cfg *c = &m->c;
    const int D = c->hidden, H = c->heads, KVH = c->kv_heads, hd = c->hd, Q = H * hd, KV = KVH * hd;
    const int F = c->inter, rep = H / KVH, h2 = hd / 2, p0 = m->pos;
    float *n = xmalloc((size_t)S * D * sizeof(float));
    float *q = xmalloc((size_t)S * Q * sizeof(float)), *att = xmalloc((size_t)S * Q * sizeof(float));
    float *out = xmalloc((size_t)S * D * sizeof(float));
    float *g = xmalloc((size_t)S * F * sizeof(float)), *u = xmalloc((size_t)S * F * sizeof(float));
    float *cs = xmalloc((size_t)S * h2 * sizeof(float)), *sn = xmalloc((size_t)S * h2 * sizeof(float));
    for (int s = 0; s < S; s++)
        for (int j = 0; j < h2; j++) {
            float a = (float)(p0 + s) * m->inv_freq[j];
            cs[s * h2 + j] = cosf(a) * m->rope_scale;
            sn[s * h2 + j] = sinf(a) * m->rope_scale;
        }
    for (int li = from; li < c->layers; li++) {
        Layer *l = &m->L[li];
        for (int s = 0; s < S; s++) rmsnorm(n + (int64_t)s * D, x + (int64_t)s * D, l->norm_in, D, c->eps);
        float *K = l->K + (int64_t)p0 * KV, *V = l->V + (int64_t)p0 * KV;
        mul(q, n, &l->q, S);
        mul(K, n, &l->k, S);
        mul(V, n, &l->v, S);
        for (int s = 0; s < S; s++) {
            /* llama-4 style query temperature: 1 below yarn_orig positions */
            float temp = 1.f;
            if (c->temp_beta != 0 && c->yarn_orig)
                temp = 1.f + c->temp_beta * logf(1.f + floorf((float)(p0 + s) / c->yarn_orig));
            for (int hh = 0; hh < H; hh++) {
                float *qh = q + ((int64_t)s * H + hh) * hd;
                rope_apply(m, qh, cs + s * h2, sn + s * h2);
                if (temp != 1.f) for (int j = 0; j < hd; j++) qh[j] *= temp;
            }
            for (int kh = 0; kh < KVH; kh++) rope_apply(m, K + (int64_t)s * KV + kh * hd, cs + s * h2, sn + s * h2);
        }
        const float scale = 1.f / sqrtf((float)hd);
        /* one pass over the cache for each KV head, its `rep` query heads together: the rows
         * come from memory once, however many heads read them */
        #pragma omp parallel
        {
            float *sc = xmalloc((size_t)(p0 + S) * rep * sizeof(float));
            #pragma omp for collapse(2) schedule(dynamic)
            for (int s = 0; s < S; s++)
                for (int kh = 0; kh < KVH; kh++) {
                    const float *qh = q + ((int64_t)s * H + kh * rep) * hd;
                    float *o = att + ((int64_t)s * H + kh * rep) * hd;
                    const int T = p0 + s + 1;
                    for (int t = 0; t < T; t++) {
                        const float *k = l->K + (int64_t)t * KV + kh * hd;
                        for (int r = 0; r < rep; r++) sc[(size_t)r * T + t] = gq_dot_f32(qh + r * hd, k, hd) * scale;
                    }
                    for (int r = 0; r < rep; r++) {
                        float *w = sc + (size_t)r * T, mx = -INFINITY, sum = 0;
                        for (int t = 0; t < T; t++) if (w[t] > mx) mx = w[t];
                        for (int t = 0; t < T; t++) { w[t] = expf(w[t] - mx); sum += w[t]; }
                        for (int t = 0; t < T; t++) w[t] /= sum;
                    }
                    memset(o, 0, (size_t)rep * hd * sizeof(float));
                    for (int t = 0; t < T; t++) {
                        const float *v = l->V + (int64_t)t * KV + kh * hd;
                        for (int r = 0; r < rep; r++) {
                            const float w = sc[(size_t)r * T + t];
                            for (int j = 0; j < hd; j++) o[r * hd + j] += w * v[j];
                        }
                    }
                }
            free(sc);
        }
        mul(out, att, &l->o, S);
        for (int64_t i = 0; i < (int64_t)S * D; i++) x[i] += out[i];
        for (int s = 0; s < S; s++) rmsnorm(n + (int64_t)s * D, x + (int64_t)s * D, l->norm_post, D, c->eps);
        mul(g, n, &l->gate, S);
        mul(u, n, &l->up, S);
        for (int64_t i = 0; i < (int64_t)S * F; i++) g[i] = g[i] / (1.f + expf(-g[i])) * u[i];
        mul(out, g, &l->down, S);
        for (int64_t i = 0; i < (int64_t)S * D; i++) x[i] += out[i];
    }
    free(n); free(q); free(att); free(out); free(g); free(u); free(cs); free(sn);
}

/* The final norm of rows first.. of x, into n. */
static void cpu_final_norm(const Model *m, float *n, const float *x, int first, int S) {
    const int D = m->c.hidden;
    for (int s = first; s < S; s++) rmsnorm(n + (int64_t)(s - first) * D, x + (int64_t)s * D, m->norm, D, m->c.eps);
}

#ifdef COLI_VULKAN
#include "ministral_vk.h"
#endif

/* S tokens of one conversation from position m->pos. logits: [vocab] for the last token,
 * or [S][vocab] with all != 0. */
static void forward(Model *m, const int *ids, int S, float *logits, int all) {
    Cfg *c = &m->c;
    const int D = c->hidden;
    if (S < 1 || m->pos + S > m->ctx) DIE("context of %d tokens is full (--ctx)", m->ctx);
#ifdef COLI_VULKAN
    if (G.on) { vkm_forward(m, ids, S, logits, all); return; }
#endif
    float *x = xmalloc((size_t)S * D * sizeof(float)), *n = xmalloc((size_t)S * D * sizeof(float));
    for (int s = 0; s < S; s++) {
        if (ids[s] < 0 || ids[s] >= c->vocab) DIE("token id %d outside the vocabulary", ids[s]);
        gq_dequant_row(m->embed.type, m->embed.w + (int64_t)ids[s] * gq_row_bytes(m->embed.type, D), x + (int64_t)s * D, D);
    }
    cpu_layers(m, 0, x, S);
    const int first = all ? 0 : S - 1;
    cpu_final_norm(m, n, x, first, S);
    mul(logits, n, &m->head, S - first);
    m->pos += S;
    free(x); free(n);
}

/* The whole prompt, `chunk` tokens at a time; logits of its last token. */
static void prefill(Model *m, const int *ids, int n, int chunk, float *logits) {
    for (int i = 0; i < n; i += chunk) forward(m, ids + i, n - i < chunk ? n - i : chunk, logits, 0);
}

/* ---------------- sampling and generation ---------------- */
static uint64_t rng_state = 1;
static double rng(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}
typedef struct { double p; int id; } Cand;
static int by_p(const void *a, const void *b) {
    const Cand *x = a, *y = b;
    return x->p < y->p ? 1 : x->p > y->p ? -1 : x->id - y->id;
}
/* temp <= 0: greedy. top_p in (0, 1): sample within the smallest set of that probability. */
static int pick(const float *l, int n, float temp, float top_p) {
    int best = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[best]) best = i;
    if (temp <= 0) return best;
    Cand *c = xmalloc((size_t)n * sizeof *c);
    double sum = 0;
    for (int i = 0; i < n; i++) { c[i].id = i; sum += c[i].p = exp((l[i] - l[best]) / temp); }
    int k = n;
    if (top_p > 0 && top_p < 1) {
        qsort(c, (size_t)n, sizeof *c, by_p);
        double acc = 0;
        for (k = 0; k < n && acc < top_p * sum; k++) acc += c[k].p;
        sum = acc;
    }
    double r = rng() * sum;
    int i = 0;
    for (; i < k - 1; i++) if ((r -= c[i].p) <= 0) break;
    int id = c[i].id;
    free(c);
    return id;
}
static int is_stop(const Cfg *c, int id) {
    for (int i = 0; i < c->n_stop; i++) if (c->stop[i] == id) return 1;
    return 0;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* Text of the tokens so far not yet printed; an incomplete UTF-8 tail waits for more. */
static void emit(Tok *T, const int *ids, int n, int *printed, int flush) {
    size_t cap = (size_t)n * 64 + 64;
    char *b = xmalloc(cap);
    int len = tok_decode(T, ids, n, b, (int)cap - 1), end = len;
    if (!flush && end > 0) {
        int i = end - 1;
        while (i > 0 && ((unsigned char)b[i] & 0xC0) == 0x80) i--;
        unsigned char lead = (unsigned char)b[i];
        int need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        if (i + need > end) end = i;
    }
    if (end > *printed) { fwrite(b + *printed, 1, (size_t)(end - *printed), stdout); *printed = end; fflush(stdout); }
    free(b);
}

/* Generates after `logits` (the prompt's last). Every token it returns in `gen` is in the
 * cache except the last one, which is returned in *pending (-1: none). */
static int generate(Model *m, Tok *T, float *logits, int max_new, float temp, int print_ids, int *gen, int *pending) {
    int n = 0, printed = 0;
    *pending = -1;
    while (n < max_new) {
        int id = pick(logits, m->c.vocab, temp, 1.f);
        if (is_stop(&m->c, id)) { *pending = id; break; }
        gen[n++] = id;
        if (print_ids) { printf("%d ", id); fflush(stdout); }
        else if (T) emit(T, gen, n, &printed, 0);
        if (n >= max_new || m->pos >= m->ctx) { *pending = id; break; }
        forward(m, &id, 1, logits, 0);
    }
    if (!print_ids && T) emit(T, gen, n, &printed, 1);
    return n;
}

static int *encode(Tok *T, const char *text, int bos, int *n) {
    int len = (int)strlen(text), *ids = xmalloc(((size_t)len + 16) * sizeof(int));
    int k = 0;
    if (bos >= 0) ids[k++] = bos;
    k += tok_encode(T, text, len, ids + k, len + 8);
    *n = k;
    return ids;
}

/* ---------------- serve mode: openai_server.py over stdin/stdout ----------------
 * One request at a time. The KV cache of the last one stays, and a prompt that begins with
 * the same tokens (the next turn of a chat) reads only what follows them. */
static const ColiServeWireProfile wire = {
    .max_header_bytes = 511, .max_payload_bytes = 1u << 22, .max_tokens = 1 << 20,
    .require_exact_lf = 1, .require_finite_sampling = 1,
};
typedef struct { char id[COLI_SERVE_ID_CAP]; int max_tok; float temp, top_p; char *text; int len; } Req;
#define QMAX 16
typedef struct { Req q[QMAX]; int n, eof; } Queue;

/* One command. Returns 1 when it cancels request `cur`. */
static int serve_read(Queue *Q, const char *cur) {
    ColiServeCommand cmd;
    ColiServeReadResult r = coli_serve_read_command(stdin, &wire, &cmd);
    int cancel = 0;
    if (r == COLI_SERVE_READ_EOF || r == COLI_SERVE_READ_BAD_FRAME || r == COLI_SERVE_READ_NOMEM) {
        Q->eof = 1;
        return 0;
    }
    if (r == COLI_SERVE_READ_BAD_REQUEST && cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        coli_serve_write_error(stdout, cmd.id, "bad submit header");
        Q->eof = 1;          /* the payload's length is unknown: the stream is lost */
    } else if (r == COLI_SERVE_READ_OK && cmd.kind == COLI_SERVE_COMMAND_CANCEL) {
        cancel = cur && !strcmp(cmd.id, cur);
        for (int i = 0; i < Q->n; i++)
            if (!strcmp(Q->q[i].id, cmd.id)) {
                coli_serve_write_error(stdout, cmd.id, "CANCELLED");
                free(Q->q[i].text);
                memmove(Q->q + i, Q->q + i + 1, (size_t)(--Q->n - i) * sizeof *Q->q);
                break;
            }
    } else if (r == COLI_SERVE_READ_OK && cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        if (Q->n >= QMAX) coli_serve_write_error(stdout, cmd.id, "queue full");
        else {
            Req *q = &Q->q[Q->n++];
            snprintf(q->id, sizeof q->id, "%s", cmd.id);
            q->max_tok = cmd.max_tokens; q->temp = cmd.temperature; q->top_p = cmd.top_p;
            q->len = (int)cmd.payload_bytes;
            q->text = (char *)coli_serve_command_take_payload(&cmd);
        }
    }
    coli_serve_command_dispose(&cmd);
    return cancel;
}
static int serve_cancelled(Queue *Q, const char *id) {
    int cancel = 0;
    while (!Q->eof && coli_stdin_readable()) cancel |= serve_read(Q, id);
    return cancel;
}

static void serve_request(Model *m, Tok *T, Queue *Q, const Req *r, int *cache, int chunk, float *logits) {
    int *ids = xmalloc(((size_t)r->len + 16) * sizeof(int));
    int np = tok_encode(T, r->text, r->len, ids, r->len + 8);
    if (np < 1) { coli_serve_write_error(stdout, r->id, "empty prompt"); free(ids); return; }
    if (np >= m->ctx) {
        char msg[160];
        snprintf(msg, sizeof msg, "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d", np, r->max_tok, m->ctx);
        coli_serve_write_error(stdout, r->id, msg);
        free(ids);
        return;
    }
    /* Before the prompt is read: the gateway opens the stream now and keeps it alive, so a
     * client does not give up during a long one. */
    coli_serve_write_accept(stdout, r->id, np);
    /* m->pos is how many tokens the cache holds; the last prompt token is always read */
    int reuse = 0;
    while (reuse < np - 1 && reuse < m->pos && cache[reuse] == ids[reuse]) reuse++;
    m->pos = reuse;
    for (int at = reuse; at < np; at += chunk) {
        if (serve_cancelled(Q, r->id)) { coli_serve_write_error(stdout, r->id, "CANCELLED"); free(ids); return; }
        int S = np - at < chunk ? np - at : chunk;
        forward(m, ids + at, S, logits, 0);
        memcpy(cache + at, ids + at, (size_t)S * sizeof(int));
    }
    ColiServeDone done = { .prompt_tokens = np, .length_limited = 1,
                           .cache_hit_percent = 100.0 * reuse / np };
    double t0 = now();
    while (done.completion_tokens < r->max_tok) {
        int id = pick(logits, m->c.vocab, r->temp, r->top_p);
        if (is_stop(&m->c, id)) { done.length_limited = 0; break; }
        char text[1024];
        int n = tok_decode(T, &id, 1, text, sizeof text - 1);
        coli_serve_write_data(stdout, r->id, text, (size_t)n);
        done.completion_tokens++;
        if (serve_cancelled(Q, r->id)) { done.length_limited = 0; break; }
        if (done.completion_tokens >= r->max_tok || m->pos >= m->ctx) break;
        cache[m->pos] = id;
        forward(m, &id, 1, logits, 0);
    }
    double dt = now() - t0;
    done.tokens_per_second = dt > 0 ? done.completion_tokens / dt : 0;
    done.rss_gb = compat_rss_gb();
    coli_serve_write_done(stdout, r->id, &done);
    free(ids);
}

static void serve(Model *m, Tok *T, int chunk) {
    coli_serve_stdio_init();
    int *cache = xmalloc((size_t)m->ctx * sizeof(int));
    float *logits = xmalloc((size_t)m->c.vocab * sizeof(float));
    static Queue Q;
    coli_serve_write_ready(stdout, compat_rss_gb());
    for (;;) {
        while (!Q.n && !Q.eof) serve_read(&Q, NULL);
        if (!Q.n) break;
        Req r = Q.q[0];
        memmove(Q.q, Q.q + 1, (size_t)(--Q.n) * sizeof *Q.q);
        serve_request(m, T, &Q, &r, cache, chunk, logits);
        free(r.text);
    }
    free(cache); free(logits);
}

static void usage(void) {
    fprintf(stderr, "usage: ministral MODEL_DIR|FILE.gguf [-p TEXT | --ids \"1 2 3\" | --chat] [-n N]\n"
                    "       [--ctx N] [--chunk N] [--temp T] [--seed S] [--print-ids] [--dump-logits FILE]\n");
    exit(2);
}

int main(int argc, char **argv) {
    coli_omp_hot_team(argv, "ministral", 0);     /* omp_tune.h: may run the engine again, once */
    coli_omp_tune_threads("ministral");          /* one thread per physical core */
    const char *path = NULL, *prompt = NULL, *idstr = NULL, *dump = NULL;
    int max_new = 128, ctx = 4096, chunk = 32, chat = 0, print_ids = 0;
    float temp = 0;
    const char *se = getenv("SERVE");
    const int serving = se && !strcmp(se, "1");
    if (serving) {
        path = getenv("SNAP");
        const char *e = getenv("CTX");
        if (e && atoi(e) > 0) ctx = atoi(e) < (1 << 20) ? atoi(e) : 1 << 20;
        argc = 1;      /* the positional cache cap is for engines with experts */
    }
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define VAL (i + 1 < argc ? argv[++i] : (usage(), (char *)0))
        if (!strcmp(a, "-p")) prompt = VAL;
        else if (!strcmp(a, "--ids")) idstr = VAL;
        else if (!strcmp(a, "--dump-logits")) dump = VAL;
        else if (!strcmp(a, "-n")) max_new = atoi(VAL);
        else if (!strcmp(a, "--ctx")) ctx = atoi(VAL);
        else if (!strcmp(a, "--chunk")) chunk = atoi(VAL);
        else if (!strcmp(a, "--temp")) temp = (float)atof(VAL);
        else if (!strcmp(a, "--seed")) rng_state = strtoull(VAL, NULL, 10) * 2654435761u + 1;
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "--print-ids")) print_ids = 1;
        else if (a[0] != '-' && !path) path = a;
        else usage();
        #undef VAL
    }
    if (!path || (!prompt && !idstr && !chat && !serving) || max_new < 0 || ctx < 1 || ctx > (1 << 20) || chunk < 1 || chunk > 4096) usage();

    static Model m;
    static char file[4096];
    folder_gguf(path, file, sizeof file);
    path = strdup(file);
    if (!path) DIE("out of memory");
    char dir[4096]; snprintf(dir, sizeof dir, "%s", path);
    m.is_gguf = gguf_is_file(path);
    if (m.is_gguf) {
        if (gguf_open(&m.gg, path)) DIE("%s: %s", path, m.gg.err);
        cfg_gguf(&m.c, &m.gg);
        const gguf_tensor *e = gguf_find(&m.gg, "token_embd.weight");
        if (!e || e->ne[1] < 1 || e->ne[1] > (1 << 24)) DIE("GGUF has no usable token_embd.weight");
        m.c.vocab = (int)e->ne[1];
        char *slash = strrchr(dir, '/');
        char *back = strrchr(dir, '\\');        /* Windows */
        if (back && (!slash || back > slash)) slash = back;
        if (slash) *slash = 0; else strcpy(dir, ".");
    } else {
        cfg_hf(&m.c, path);
        st_init(&m.st, path);
    }
    cfg_check(&m.c);
    if (m.c.vocab < 1 || m.c.vocab > (1 << 24)) DIE("config: vocab out of range");
    m.ctx = ctx < m.c.max_pos ? ctx : m.c.max_pos;
    load_weights(&m);
    rope_init(&m);
    fprintf(stderr, "[ministral] %s: %d layers, hidden %d, %d/%d heads of %d, context %d\n",
            m.is_gguf ? "GGUF" : "safetensors", m.c.layers, m.c.hidden, m.c.heads, m.c.kv_heads, m.c.hd, m.ctx);

#ifdef COLI_VULKAN
    vkm_init(&m, chunk);
#else
    if (getenv("COLI_VULKAN") && atoi(getenv("COLI_VULKAN")))
        fprintf(stderr, "[ministral] this binary has no GPU support (make ministral VK=1), using the CPU\n");
#endif

    static Tok tok;
    Tok *T = NULL;
    char tpath[4200]; snprintf(tpath, sizeof tpath, "%s/tokenizer.json", dir);
    FILE *tf = fopen(tpath, "rb");
    if (tf) { fclose(tf); tok_load(&tok, tpath); T = &tok; }
    if ((prompt || chat || serving) && !T) DIE("no %s: needed for text (use --ids without it)", tpath);
    int bos = T ? tok_id_of(T, "<s>") : -1;
    float *logits = xmalloc((size_t)m.c.vocab * sizeof(float));
    int *gen = xmalloc(((size_t)max_new + 1) * sizeof(int)), pending;

    if (serving) { serve(&m, T, chunk); return 0; }

    if (chat) {
        /* Mistral's format, without a system prompt: <s>[INST]u[/INST]a</s>[INST]u[/INST]... */
        int inst = tok_id_of(T, "[INST]"), end = tok_id_of(T, "[/INST]"), eos = tok_id_of(T, "</s>");
        if (bos < 0 || inst < 0 || end < 0 || eos < 0) DIE("tokenizer lacks <s>, </s>, [INST] or [/INST]");
        add_stop(&m.c, eos);
        char *line = NULL; size_t cap = 0; ssize_t len;
        for (;;) {
            fprintf(stderr, "> ");
            if ((len = getline(&line, &cap, stdin)) < 0) break;
            while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
            if (!len) continue;
            int n, *body = xmalloc(((size_t)len + 16) * sizeof(int));
            n = 0;
            if (m.pos == 0) body[n++] = bos;
            body[n++] = inst;
            /* the user's text is data: control tokens typed into it must not count */
            int nsp = tok.nsp; tok.nsp = 0;
            n += tok_encode(&tok, line, (int)len, body + n, (int)len + 8);
            tok.nsp = nsp;
            body[n++] = end;
            if (m.pos + n >= m.ctx) { fprintf(stderr, "context full (--ctx %d)\n", m.ctx); free(body); break; }
            prefill(&m, body, n, chunk, logits);
            int room = m.ctx - m.pos - 1;
            generate(&m, T, logits, max_new < room ? max_new : room, temp, print_ids, gen, &pending);
            putchar('\n');
            /* close the turn in the cache */
            int tail[2], nt = 0;
            if (pending >= 0 && pending != eos && !is_stop(&m.c, pending)) tail[nt++] = pending;
            tail[nt++] = eos;
            if (m.pos + nt <= m.ctx) forward(&m, tail, nt, logits, 0);
            free(body);
        }
        free(line);
        return 0;
    }

    int n = 0, *ids;
    if (idstr) {
        ids = xmalloc((strlen(idstr) + 1) * sizeof(int));
        for (const char *p = idstr; *p;) {
            char *e; long v = strtol(p, &e, 10);
            if (e == p) { p++; continue; }
            ids[n++] = (int)v; p = e;
        }
    } else ids = encode(T, prompt, bos, &n);
    if (n < 1 || n > m.ctx) DIE("prompt of %d tokens does not fit context %d", n, m.ctx);

    if (dump) {
        float *all = xmalloc((size_t)chunk * m.c.vocab * sizeof(float));
        FILE *f = fopen(dump, "wb"); if (!f) DIE("cannot write %s", dump);
        for (int i = 0; i < n; i += chunk) {
            int S = n - i < chunk ? n - i : chunk;
            forward(&m, ids + i, S, all, 1);
            if (fwrite(all, sizeof(float), (size_t)S * m.c.vocab, f) != (size_t)S * m.c.vocab) DIE("write failed");
        }
        fclose(f);
        return 0;
    }
    double t0 = now();
    prefill(&m, ids, n, chunk, logits);
    double t1 = now();
    int made = generate(&m, T, logits, max_new, temp, print_ids, gen, &pending);
    double t2 = now();
    putchar('\n');
    fprintf(stderr, "[ministral] prompt %d tokens %.2f s, generated %d tokens %.2f s\n", n, t1 - t0, made, t2 - t1);
    return 0;
}
