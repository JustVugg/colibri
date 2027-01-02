/* Muse Glimmer 1.5 30B inference engine in pure C — sibling of kimi_k3.c /
 * mimo.c / qwen36.c, sharing st.h / json.h / tok.h / quant.h / gguf.h.
 *
 * Architecture (DENSE 29.6B, 52 layers, hidden 6656, intermediate 19968):
 *   - No MoE, no experts, no DeltaNet: every layer is attention + SwiGLU FFN.
 *   - GQA: 32 query heads, 2 KV heads, head_dim 128 (q/k/v rows 4096 wide,
 *     kv rows 256 wide).
 *   - Hybrid sliding window: layer_types[52] from the GGUF's
 *     attention.sliding_window_pattern — [L,L,L,G] x 13, i.e. 39 SWA layers
 *     (window 2048) and 13 global layers. RoPE runs on the SWA layers only,
 *     with a per-layer theta (layer_rope_theta[52]; theta 0 on the global
 *     layers, base 500000.0 elsewhere).
 *   - Pre- AND post-norms: each layer is
 *       x += post_attn_norm( attn( pre_norm(x) ) )
 *       x += post_ffw_norm ( ffn(  ffn_norm(x) ) )
 *     with an RMSNorm (eps 1e-5) after the token embeddings and a final
 *     output_norm (eps 1e-5) before the head.
 *   - Gated attention: sigmoid(W_gate x) multiplies the attention output
 *     BEFORE o_proj (attn_gate is [hidden, heads*head_dim], not [hidden,hidden]).
 *   - QK-norm: per-head RMSNorm on q and k (attn_q_norm/attn_k_norm, [head_dim]);
 *     the qk_scale_factor is carried by the loaded q_norm weight (synthesized at
 *     conversion, llama.cpp convention), so the engine applies a PLAIN RMSNorm.
 *   - Logits: the output multiplier (0.19611613513818404) FIRST, then the
 *     final_logit_softcapping tanh(x/20)*20 (llama.cpp muse-glimmer.cpp order).
 *
 * Weights: the GGUF (Muse-Glimmer-1.5-30B-INT4-Q4_K, 731 tensors = 3 global +
 * 52 blocks x 14) is read in place via gguf.h; the Q4_K matrices stay in the
 * file's ggml type, the norms are F32. KV keys are namespaced muse-glimmer.*
 * (never llama.*).
 *
 * Max-ctx policy: the model's context_length is 1048576, but KV for the 13
 * global layers alone is ~3.4 GB at 1M tokens (f16), so the default stays
 * conservative like qwen36's: MG_MAXT (default 8192) caps prompt+output; the
 * hard ceiling MG_MAXT may not exceed is 131072 (1.5's gated budget).
 *
 * Env vars (the rows already live in coli_env.h — check-env refuses a getenv
 * with no row, so every knob below is registered and read at startup):
 *   MG_MAXT=N     KV/context capacity (default 8192, ceiling 131072)
 *   MG_ILV16=0|1  interleave the Q4_K rows in groups of 16 for the AVX2
 *                 kernels (default 0)
 *   MG_THREADS=N  OpenMP team size (default omp_tune's choice)
 *   MG_MMPROJ=P   the vision tower's GGUF (mmproj-*.gguf); unset (or 0): text only
 *   MG_MAX_IMAGE_TOKENS=N  cap on the image's patch-token rows (default 1024,
 *                 ceiling 4096); an image over the cap is refused, never truncated
 *   MG_DFLASH=P   DFlash-2 drafter directory (planned; GPU-only, not yet
 *                 functional — parsed and refused gracefully when set)
 *
 * Include graph: st.h (ST_GGUF: a gguf_import folder reads as the checkpoint),
 * gguf.h (SNAP=model.gguf), tok.h/json.h (tokenizer), quant.h (Q4_K kernels),
 * kv_prefix.h (prefix reuse), serve_codec.h + decode_batch.h (SUBMIT frames),
 * cli_args.h, omp_tune.h, sample.h, stop_ids.h (200001/200008, never <|eom|>),
 * coli_env.h.
 *
 * Micro-slice 2b: the tensor map and the loader (mg_load) — every tensor
 * marked and dimension-checked against the config, the KV allocated.
 * Micro-slice 2d: the attention forward pass (mg_attn_block) — pre-norm,
 * QKV projections, per-head QK-norm, per-layer RoPE (SWA layers only),
 * sliding-window ring KV, windowed softmax scores, the sigmoid gate
 * (sigmoid(W_gate h) * ctx, pre-o_proj) and the post-norm residual.
 * Micro-slice 2e: the SwiGLU FFN (mg_ffn_block) — ffn_norm pre-norm, gate/up
 * projections, silu(gate) * up, down projection and the post_ffw_norm
 * residual.
 * Micro-slice 2f: the final norm (mg_final_norm), the logits with softcap and
 * output multiplier (mg_logits) and the forward orchestrator (mg_forward).
 * Micro-slice 2g: the serve loop (mg_serve) — the gateway's SUBMIT/DATA/DONE
 * frames over serve_codec.h, prefix reuse over kv_prefix.h, sampling over
 * sample.h (temperature 1.0, top-p 0.95, top-k 64) and the stop set
 * (200001/200008, never <|eom|>); plus the one-shot generation path (mg_gen)
 * and the CLI in main.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli_args.h"
#include "compat.h" /* coli_falloc: sample.h's falloc() wrapper */
#define ST_GGUF     /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"
#include "gguf.h" /* SNAP=model.gguf: read a GGUF in place, ggml weight types natively */
#include "tok.h"
#include "quant.h"
#include "json.h"
#include "kv_prefix.h"
#include "serve_codec.h"
#include "serve_poll.h" /* coli_serve_stdin_ready: a CANCEL between two tokens */
#include "decode_batch.h"
#include "omp_tune.h"
#include "cpu_check.h" /* the processor runs what this build assumes, or it says so (#1979) */
#include "muse_glimmer_vision.h" /* the vision tower (V2b-2b): mg_vision_load / mg_vision_forward */

/* ---------- constants ---------- */

#define MG_N_LAYERS 52
#define MG_WINDOW 2048          /* the SWA layers' sliding window (itself included) */
#define MG_DEFAULT_MAX_CTX 8192 /* conservative default, like qwen36's */
#define MG_HARD_MAX_CTX 131072  /* MG_MAXT may never exceed this */
#define MG_DEFAULT_MAX_IMG_TOKENS 1024  /* MG_MAX_IMAGE_TOKENS default */
#define MG_HARD_MAX_IMG_TOKENS 4096     /* MG_MAX_IMAGE_TOKENS may never exceed this */
static int g_mg_max_image_tokens = MG_DEFAULT_MAX_IMG_TOKENS; /* MG_MAX_IMAGE_TOKENS: the image-row cap */
static int g_mg_ilv16;          /* MG_ILV16: interleave Q4_K rows in groups of 16 (planned) */
static int g_mg_threads;        /* MG_THREADS: OpenMP team size, 0 = omp_tune's choice */
static char g_mg_mmproj[4096];  /* gguf.json's "mmproj", MG_MMPROJ over it (V2b-2b) */
static const char *g_mg_dflash; /* MG_DFLASH: DFlash-2 drafter dir (planned; GPU-only, not yet functional) */
#define MG_UNUSED_DFLASH (void)g_mg_dflash /* stored for the D4-GPU verify path; nothing reads it yet */
#define MG_IMAGE_TOKEN 200092   /* <|patch|>: the prompt's image placeholder (V5) */
/* An IMAGE frame's patches: they wait for the SUBMIT they belong to. */
static struct { unsigned char *patches; uint64_t bytes; int grid_h, grid_w; int present; } g_pending_image;

/* ---------- config ---------- */

typedef struct {
    int n_layers;                        /* 52 (muse-glimmer.block_count) */
    int hidden;                          /* 6656 (embedding_length) */
    int inter;                           /* 19968 (feed_forward_length) */
    int heads;                           /* 32 (attention.head_count) */
    int kv_heads;                        /* 2 (attention.head_count_kv) */
    int head_dim;                        /* 128 (attention.key_length == value_length) */
    int vocab;                           /* 202048 */
    int window;                          /* 2048 (attention.sliding_window) */
    int max_positions;                   /* 1048576 (context_length) */
    float eps;                           /* 1e-5 (attention.layer_norm_rms_epsilon) */
    float post_eps;                      /* 1e-8: the post-norms' epsilon */
    float rope_theta;                    /* 500000.0 (rope.freq_base) */
    float softcap;                       /* 20.0 (final_logit_softcapping) */
    float out_mult;                      /* 0.19611613513818404 (logit_scale) */
    float qk_scale;                      /* 3.87 (qk_scale_factor) */
    int bos, eos, eot, pad;              /* 200000, 200001, 200008, 200018 */
    int stop_ids[8], n_stop;             /* the end-of-generation set (200001/200008, never <|eom|>) */
    int swa[MG_N_LAYERS];                /* 1 = sliding window, 0 = global ([L,L,L,G] x 13) */
    float layer_rope_theta[MG_N_LAYERS]; /* per-layer RoPE theta; 0 on the global layers */
} mg_config;

/* sample.h reads g_temp, g_nuc, falloc() and the stop set (`const Cfg *`,
 * colibri.c's name for the config struct) from the main engine file, so they
 * are declared before the include; the Cfg alias keeps that contract without
 * renaming mg_config. */
typedef mg_config Cfg;
static float g_temp = 1.0f; /* COLI_TEMP: sampling temperature (model default 1.0) */
static float g_nuc = 0.95f; /* top-p (model default 0.95) */
static inline float *falloc(int64_t n) { return coli_falloc(n); }
#include "sample.h"
#include "stop_ids.h"
#include "coli_env.h"

/* ---------- weights ---------- */

/* One matrix, read in place from the GGUF: fmt is the ggml type (GQ_*, e.g.
 * GQ_Q4_K for the Q4_K projections), O x I rows x cols (O = ne[1], the output
 * dim; I = ne[0], the contiguous one), gs the quantisation block size (0 for
 * F32). gg == NULL: the blocks stay in the file, read through tidx (the
 * tensor's index in ctx->g->t) by the forward pass's gguf_read. */
typedef struct {
    int fmt;
    int O, I, gs;
    uint8_t *gg;
    int tidx;
} mg_w;

typedef struct {
    mg_w attn_q;           /* [hidden, heads*head_dim] Q4_K */
    mg_w attn_k;           /* [hidden, kv_heads*head_dim] Q4_K */
    mg_w attn_v;           /* [hidden, kv_heads*head_dim] Q4_K */
    mg_w attn_output;      /* [heads*head_dim, hidden] Q4_K */
    mg_w attn_gate;        /* [hidden, heads*head_dim] Q4_K: sigmoid gate, pre-o_proj */
    float *attn_norm;      /* pre-attention RMSNorm [hidden] F32 */
    float *post_attn_norm; /* post-attention RMSNorm [hidden] F32 */
    float *post_ffw_norm;  /* post-FFN RMSNorm [hidden] F32 */
    float *ffn_norm;       /* pre-FFN RMSNorm [hidden] F32 */
    float *attn_q_norm;    /* per-head QK-norm on q [head_dim] F32 */
    float *attn_k_norm;    /* per-head QK-norm on k [head_dim] F32 */
    mg_w ffn_up;           /* [hidden, inter] Q4_K */
    mg_w ffn_gate;         /* [hidden, inter] Q4_K */
    mg_w ffn_down;         /* [inter, hidden] Q4_K */
} mg_layer;

/* ---------- KV cache ---------- */

/* Per layer: the SWA layers keep a ring of `window` rows (the oldest row is
 * overwritten once the window is full); the 13 global layers keep the full
 * cache up to max_t. K and V are [kv_heads * head_dim] f32 rows per position. */
typedef struct {
    float *k, *v; /* rows of kv_heads*head_dim; ring or full */
    int ring;     /* 1 = sliding-window ring, 0 = full cache */
    int cap;      /* rows allocated: window (ring) or max_t (full) */
    int n;        /* rows written so far (ring: capped at cap) */
    int head;     /* ring write position (ring layers only) */
} mg_kv;

/* ---------- context ---------- */

typedef struct {
    gguf_ctx *g; /* the open GGUF (SNAP=model.gguf) */
    mg_config cfg;
    mg_layer *L;       /* [n_layers] */
    mg_kv *kv;         /* [n_layers] */
    mg_w embed;        /* token_embd.weight [hidden, vocab] Q4_K */
    mg_w output;       /* output.weight [hidden, vocab] Q4_K */
    float *final_norm; /* output_norm.weight [hidden] F32 */
    int current_layer; /* the layer the forward pass is on */
    int max_t;         /* the context ceiling in force (MG_MAXT) */
    float *xb;         /* the residual stream: [max_t, hidden] rows, one per position */
    kv_prefix kvp;     /* prefix reuse (kv_prefix.h) */
    /* vision (V2b-2b): the mmproj tower and the picture's rows in the sequence */
    MgVisionTower vis;
    int vis_ready;     /* 1 once mg_vision_load accepted the mmproj */
    float *vis_rows;   /* [vis_rows_n, hidden]: the projected picture features */
    int *vis_map;      /* [vis_map_len]: absolute position -> vis_rows row, or -1 */
    int vis_map_len, vis_rows_n;
} mg_ctx;

#ifdef COLI_CUDA
#include "muse_glimmer_cuchain.h" /* COLI_CUDA_CHAIN: the layers on the CUDA chain (D1d) */
#endif

/* ---------- tensor map + loader (micro-slice 2b) ---------- */

/* The 14 per-block tensors, in load order. The names are identical across all
 * 52 blocks (verified against the full header dump); "blk.%d." is prefixed per
 * layer. Dims are the file's [ne[0], ne[1]] = [in, out]: the projections are
 *   attn_q / attn_gate  [hidden, heads*head_dim]   (4096 wide, NOT hidden)
 *   attn_k / attn_v     [hidden, kv_heads*head_dim] (256 wide: 2 KV heads x 128)
 *   attn_output         [heads*head_dim, hidden]
 *   ffn_up / ffn_gate   [hidden, inter]
 *   ffn_down            [inter, hidden]
 * and the seven norms are [hidden] (the QK-norms [head_dim]), all F32. */
static const char *const mg_blk_names[14] __attribute__((unused)) = {
    "attn_norm.weight",     "post_attention_norm.weight",
    "post_ffw_norm.weight", "ffn_norm.weight",
    "attn_q.weight",        "attn_k.weight",
    "attn_v.weight",        "attn_output.weight",
    "attn_gate.weight",     "attn_q_norm.weight",
    "attn_k_norm.weight",   "ffn_up.weight",
    "ffn_gate.weight",      "ffn_down.weight",
};

/* GGUF_CHECK: the header was read alone (an HTTP range fetch), so there are no
 * tensor bytes to read: vectors come back zeroed, matrices stay descriptors. */
static int g_mg_dry;

static void mg_die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
static void mg_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "muse_glimmer: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static const char *mg_jstr(jval *o, const char *k) {
    jval *v = json_get(o, k);
    return (v && v->t == J_STR) ? v->str : NULL;
}

/* Mark and return a tensor, or refuse: every tensor the engine needs must be
 * present — a missing one is a refusal, never a silent zero. */
static const gguf_tensor *mg_need(gguf_ctx *g, const char *name) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) mg_die("GGUF: missing required tensor %s", name);
    return t;
}

/* A 2-D tensor of the expected [I, O] (ne[0] = I contiguous, ne[1] = O). */
static const gguf_tensor *mg_need2(gguf_ctx *g, const char *name, int64_t I, int64_t O) {
    const gguf_tensor *t = mg_need(g, name);
    if (t->n_dims != 2 || t->ne[0] != I || t->ne[1] != O)
        mg_die("GGUF %s: expected [%lld, %lld], found [%lld, %lld] (%d dims)", name, (long long)I, (long long)O,
               t->n_dims > 0 ? (long long)t->ne[0] : -1, t->n_dims > 1 ? (long long)t->ne[1] : -1, t->n_dims);
    return t;
}

static void mg_type_ok(const gguf_tensor *t) {
    if (t->type != GQ_F32 && t->type != GQ_F16 && t->type != GQ_BF16 && !gq_blk_decoder(t->type))
        mg_die("GGUF %s: type %s is not supported", t->name, gq_type_name(t->type));
}

/* A matrix descriptor over an already-marked tensor: the blocks stay in the
 * file (gg == NULL), read through tidx by the forward pass's gguf_read. */
static mg_w mg_w_of(const gguf_ctx *g, const gguf_tensor *t) {
    mg_w w;
    w.fmt = t->type;
    w.O = (int)t->ne[1];
    w.I = (int)t->ne[0];
    w.gs = GQ_TYPES[t->type].blck > 1 ? GQ_TYPES[t->type].blck : 0;
    w.gg = NULL;
    w.tidx = gguf_find_idx(g, t->name);
    return w;
}

static mg_w mg_need_mat(gguf_ctx *g, const char *name, int64_t I, int64_t O) {
    const gguf_tensor *t = mg_need2(g, name, I, O);
    mg_type_ok(t);
    return mg_w_of(g, t);
}

/* A 1-D vector of n values, read to f32 (the norms are F32; F16/BF16 files
 * convert on the way in). */
static float *mg_need_vec(gguf_ctx *g, const char *name, int64_t n) {
    const gguf_tensor *t = mg_need(g, name);
    if (t->n_dims != 1 || t->ne[0] != n)
        mg_die("GGUF %s: expected [%lld], found [%lld] (%d dims)", name, (long long)n,
               t->n_dims > 0 ? (long long)t->ne[0] : -1, t->n_dims);
    if (g_mg_dry) return (float *)calloc((size_t)n, sizeof(float)); /* header check: no bytes to read */
    float *v = coli_falloc(n);
    if (gguf_read_f32(g, t, v)) mg_die("GGUF %s: read failed", name);
    return v;
}

/* The config from the GGUF's own metadata (the authoritative source: the
 * muse-glimmer.* namespace, never llama.*). */
static void mg_cfg(gguf_ctx *g, mg_config *c) {
    memset(c, 0, sizeof *c);
    const char *arch = gguf_get_str(g, "general.architecture");
    if (!arch || strcmp(arch, "muse-glimmer"))
        mg_die("GGUF: architecture \"%s\" is not muse-glimmer", arch ? arch : "(none)");
    int64_t nl = gguf_get_int(g, "muse-glimmer.block_count", 0);
    if (nl != MG_N_LAYERS)
        mg_die("GGUF: block_count %lld, this engine is built for %d layers", (long long)nl, MG_N_LAYERS);
    c->n_layers = MG_N_LAYERS;
    const int64_t hidden = gguf_get_int(g, "muse-glimmer.embedding_length", 0);
    const int64_t inter = gguf_get_int(g, "muse-glimmer.feed_forward_length", 0);
    const int64_t heads = gguf_get_int(g, "muse-glimmer.attention.head_count", 0);
    const int64_t kv_heads = gguf_get_int(g, "muse-glimmer.attention.head_count_kv", 0);
    const int64_t head_dim = gguf_get_int(g, "muse-glimmer.attention.key_length", 0);
    if (hidden <= 0 || inter <= 0 || heads <= 0 || kv_heads <= 0 || head_dim <= 0)
        mg_die("GGUF: muse-glimmer.* geometry keys are missing");
    /* Sanity bounds (audit M1): a crafted GGUF must not overflow the int casts
     * or the int products qd = heads*head_dim / kd = kv_heads*head_dim. */
    if (hidden > (1 << 21) || inter > (1 << 21) || heads > 4096 || head_dim > 1024 || kv_heads > heads ||
        heads * head_dim > (1 << 24))
        mg_die("GGUF: muse-glimmer.* geometry out of sane bounds (hidden %lld inter %lld heads %lld kv_heads %lld "
               "head_dim %lld)",
               (long long)hidden, (long long)inter, (long long)heads, (long long)kv_heads, (long long)head_dim);
    c->hidden = (int)hidden;
    c->inter = (int)inter;
    c->heads = (int)heads;
    c->kv_heads = (int)kv_heads;
    c->head_dim = (int)head_dim;
    if (c->hidden % c->heads) mg_die("GGUF: hidden %d is not a multiple of head_count %d", c->hidden, c->heads);
    if (gguf_get_int(g, "muse-glimmer.attention.value_length", c->head_dim) != c->head_dim)
        mg_die("GGUF: attention.value_length differs from key_length");
    c->window = (int)gguf_get_int(g, "muse-glimmer.attention.sliding_window", MG_WINDOW);
    if (c->window <= 0 || c->window > (1 << 20)) c->window = MG_WINDOW;
    c->max_positions = (int)gguf_get_int(g, "muse-glimmer.context_length", 1048576);
    c->eps = (float)gguf_get_float(g, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    c->post_eps = (float)gguf_get_float(g, "muse-glimmer.post_norm_eps", 1e-8);
    c->rope_theta = (float)gguf_get_float(g, "muse-glimmer.rope.freq_base", 500000.0);
    c->softcap = (float)gguf_get_float(g, "muse-glimmer.final_logit_softcapping", 20.0);
    if (!(c->softcap > 0.0f)) mg_die("GGUF: final_logit_softcapping must be > 0"); /* also rejects NaN */
    c->out_mult = (float)gguf_get_float(g, "muse-glimmer.logit_scale", 0.1961161345243454);
    c->qk_scale = 3.87f; /* qk_scale_factor: not in the GGUF header; pinned by the oracle test */
    c->bos = (int)gguf_get_int(g, "tokenizer.ggml.bos_token_id", 200000);
    c->eos = (int)gguf_get_int(g, "tokenizer.ggml.eos_token_id", 200001);
    c->eot = (int)gguf_get_int(g, "tokenizer.ggml.eot_token_id", 200008);
    c->pad = (int)gguf_get_int(g, "tokenizer.ggml.padding_token_id", 200018);
    /* The sliding-window pattern: [L,L,L,G] x 13. RoPE runs on the SWA layers
     * only, with the model's theta; the global layers get theta 0. */
    const gguf_kv *sw = gguf_get(g, "muse-glimmer.attention.sliding_window_pattern");
    if (!sw || sw->type != GGUF_T_ARRAY || sw->n != (uint64_t)MG_N_LAYERS ||
        (sw->atype != GGUF_T_BOOL && sw->atype != GGUF_T_U8) || !sw->arr)
        mg_die("GGUF: muse-glimmer.attention.sliding_window_pattern missing or malformed");
    const uint8_t *pat = (const uint8_t *)sw->arr;
    for (int i = 0; i < MG_N_LAYERS; i++) {
        c->swa[i] = pat[i] != 0;
        c->layer_rope_theta[i] = c->swa[i] ? c->rope_theta : 0.0f;
    }
}

/* config.json (the importer's, beside gguf.json) when present: its geometry
 * must agree with the GGUF's — a mismatch means the wrong file was linked. */
static void mg_cfg_json(const char *snap, const mg_config *c) {
    char path[2048];
    snprintf(path, sizeof path, "%s/config.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > (16L << 20)) {
        fclose(f);
        return;
    }
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return;
    }
    buf[n] = 0;
    fclose(f);
    char *arena = NULL;
    jval *r = json_parse(buf, &arena);
    if (r) {
        jval *v;
        v = json_get(r, "hidden_size");
        if (v && v->t == J_NUM && (int)v->num != c->hidden)
            mg_die("config.json: hidden_size %d, the GGUF says %d", (int)v->num, c->hidden);
        v = json_get(r, "num_hidden_layers");
        if (v && v->t == J_NUM && (int)v->num != c->n_layers)
            mg_die("config.json: num_hidden_layers %d, the GGUF says %d", (int)v->num, c->n_layers);
        v = json_get(r, "vocab_size");
        if (v && v->t == J_NUM && (int)v->num != c->vocab)
            mg_die("config.json: vocab_size %d, the GGUF says %d", (int)v->num, c->vocab);
        json_free(r);
    }
    free(buf);
    free(arena);
}

/* The end-of-generation set: config.json / generation_config.json when the
 * model directory declares them, else the GGUF's eos/eot (200001/200008,
 * never <|eom|>). */
static void mg_stops(mg_config *c, const char *snap) {
    const char *src = NULL;
    int n = coli_load_stop_ids(snap, c->stop_ids, 8, &src);
    if (n > 0) {
        c->n_stop = n;
        return;
    }
    c->n_stop = 0;
    if (c->eos >= 0) c->stop_ids[c->n_stop++] = c->eos;
    if (c->eot >= 0 && c->eot != c->eos) c->stop_ids[c->n_stop++] = c->eot;
}

/* Tensors the engine did not mark: a warning, not a refusal (a file may carry
 * an mmproj or a head this engine does not read). */
static int mg_report_unused(gguf_ctx *g) {
    int n = 0;
    for (int i = 0; i < g->n_tensors; i++)
        if (!g->t[i].used) n++;
    if (n) fprintf(stderr, "GGUF: %d tensor(s) of this file are not used by the muse_glimmer engine\n", n);
    return n;
}

/* The KV: a ring of `window` rows on the 39 SWA layers, the full cache up to
 * max_t on the 13 global ones; K and V are kv_heads*head_dim f32 rows. */
static void mg_kv_alloc(mg_ctx *x) {
    const int kv_dim = x->cfg.kv_heads * x->cfg.head_dim;
    for (int i = 0; i < x->cfg.n_layers; i++) {
        mg_kv *k = &x->kv[i];
        k->ring = x->cfg.swa[i];
        k->cap = k->ring ? x->cfg.window : x->max_t;
        k->n = 0;
        k->head = 0;
        k->k = (float *)calloc((size_t)k->cap * (size_t)kv_dim, sizeof(float));
        k->v = (float *)calloc((size_t)k->cap * (size_t)kv_dim, sizeof(float));
        if (!k->k || !k->v) mg_die("out of memory allocating the KV of layer %d", i);
    }
    kv_prefix_alloc(&x->kvp, x->max_t);
}

/* Load a model: SNAP names a model directory (config.json + gguf.json, as
 * tools/gguf_import.py writes) or the GGUF file itself. Every tensor is
 * marked and dimension-checked against the config; the KV is allocated. The
 * forward pass comes in the next slice. */
static mg_ctx *mg_load(const char *snap) {
    /* gguf.json names the GGUF beside config.json; SNAP may also name the file. */
    char gguf_path[4096];
    int have = 0;
    char gj[2048];
    snprintf(gj, sizeof gj, "%s/gguf.json", snap);
    FILE *f = fopen(gj, "rb");
    if (f) {
        char buf[65536];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        const int truncated = n == sizeof buf - 1 && fgetc(f) != EOF;
        fclose(f);
        if (truncated) mg_die("%s: larger than %d bytes", gj, (int)sizeof buf - 1);
        buf[n] = 0;
        char *arena = NULL;
        jval *r = json_parse(buf, &arena);
        const char *g = r ? mg_jstr(r, "gguf") : NULL;
        if (!g || !*g) mg_die("%s: no \"gguf\" path", gj);
        gguf_path_join(gguf_path, sizeof gguf_path, snap, g);
        const char *mp = r ? mg_jstr(r, "mmproj") : NULL; /* the vision tower's GGUF, optional */
        if (mp && *mp) gguf_path_join(g_mg_mmproj, sizeof g_mg_mmproj, snap, mp);
        free(arena);
        json_free(r);
        have = 1;
    }
    if (!have && gguf_is_file(snap)) {
        snprintf(gguf_path, sizeof gguf_path, "%s", snap);
        have = 1;
    }
    if (!have) mg_die("SNAP=%s: no gguf.json \"gguf\" and not a GGUF file", snap);

    if (getenv("GGUF_CHECK")) gguf_header_only = 1;
    gguf_ctx *g = (gguf_ctx *)calloc(1, sizeof *g);
    if (!g) mg_die("out of memory");
    if (gguf_open(g, gguf_path)) mg_die("GGUF: %s", g->err);
    g_mg_dry = gguf_header_only;

    mg_ctx *x = (mg_ctx *)calloc(1, sizeof *x);
    if (!x) mg_die("out of memory");
    x->g = g;
    mg_cfg(g, &x->cfg);

    /* The embeddings: [hidden, vocab]. The head is output.weight; a tied file
     * (no output.weight) reads the head from token_embd. */
    const gguf_tensor *te = mg_need(g, "token_embd.weight");
    if (te->n_dims != 2 || te->ne[0] != x->cfg.hidden)
        mg_die("GGUF token_embd.weight: expected [%d, vocab], found [%lld, %lld]", x->cfg.hidden, (long long)te->ne[0],
               (long long)(te->n_dims > 1 ? te->ne[1] : -1));
    if (te->ne[1] <= 0 || te->ne[1] > (1 << 22))
        mg_die("GGUF token_embd.weight: vocab %lld out of sane bounds", (long long)te->ne[1]);
    x->cfg.vocab = (int)te->ne[1];
    mg_type_ok(te);
    x->embed = mg_w_of(g, te);
    const gguf_tensor *to = gguf_find(g, "output.weight");
    if (to) {
        if (to->n_dims != 2 || to->ne[0] != x->cfg.hidden || to->ne[1] != (int64_t)x->cfg.vocab)
            mg_die("GGUF output.weight: expected [%d, %d], found [%lld, %lld]", x->cfg.hidden, x->cfg.vocab,
                   (long long)to->ne[0], (long long)(to->n_dims > 1 ? to->ne[1] : -1));
        mg_type_ok(to);
        gguf_mark(g, "output.weight");
        x->output = mg_w_of(g, to);
    } else {
        x->output = x->embed; /* tied embeddings */
    }
    mg_cfg_json(snap, &x->cfg);

    /* The tensor map: 14 tensors per block, every one marked and checked. */
    const int qd = x->cfg.heads * x->cfg.head_dim;    /* 4096: NOT hidden */
    const int kd = x->cfg.kv_heads * x->cfg.head_dim; /* 256: 2 KV heads x 128 */
    x->L = (mg_layer *)calloc((size_t)x->cfg.n_layers, sizeof(mg_layer));
    if (!x->L) mg_die("out of memory");
    for (int i = 0; i < x->cfg.n_layers; i++) {
        char nm[128];
        mg_layer *L = &x->L[i];
#define MG_T(suf) (snprintf(nm, sizeof nm, "blk.%d." suf, i), nm)
        L->attn_norm = mg_need_vec(g, MG_T("attn_norm.weight"), x->cfg.hidden);
        L->post_attn_norm = mg_need_vec(g, MG_T("post_attention_norm.weight"), x->cfg.hidden);
        L->post_ffw_norm = mg_need_vec(g, MG_T("post_ffw_norm.weight"), x->cfg.hidden);
        L->ffn_norm = mg_need_vec(g, MG_T("ffn_norm.weight"), x->cfg.hidden);
        L->attn_q = mg_need_mat(g, MG_T("attn_q.weight"), x->cfg.hidden, qd);
        L->attn_k = mg_need_mat(g, MG_T("attn_k.weight"), x->cfg.hidden, kd);
        L->attn_v = mg_need_mat(g, MG_T("attn_v.weight"), x->cfg.hidden, kd);
        L->attn_output = mg_need_mat(g, MG_T("attn_output.weight"), qd, x->cfg.hidden);
        L->attn_gate = mg_need_mat(g, MG_T("attn_gate.weight"), x->cfg.hidden, qd);
        L->attn_q_norm = mg_need_vec(g, MG_T("attn_q_norm.weight"), x->cfg.head_dim);
        L->attn_k_norm = mg_need_vec(g, MG_T("attn_k_norm.weight"), x->cfg.head_dim);
        L->ffn_up = mg_need_mat(g, MG_T("ffn_up.weight"), x->cfg.hidden, x->cfg.inter);
        L->ffn_gate = mg_need_mat(g, MG_T("ffn_gate.weight"), x->cfg.hidden, x->cfg.inter);
        L->ffn_down = mg_need_mat(g, MG_T("ffn_down.weight"), x->cfg.inter, x->cfg.hidden);
#undef MG_T
    }
    const gguf_tensor *tn = mg_need(g, "output_norm.weight");
    if (tn->n_dims != 1 || tn->ne[0] != x->cfg.hidden)
        mg_die("GGUF output_norm.weight: expected [%d], found [%lld]", x->cfg.hidden, (long long)tn->ne[0]);
    x->final_norm = g_mg_dry ? (float *)calloc((size_t)x->cfg.hidden, sizeof(float)) : coli_falloc(x->cfg.hidden);
    if (!g_mg_dry && gguf_read_f32(g, tn, x->final_norm)) mg_die("GGUF output_norm.weight: read failed");

    /* The context ceiling: MG_MAXT (default 8192, clamped 512..131072), never
     * above the hard ceiling. */
    const char *maxt = getenv("MG_MAXT");
    x->max_t = MG_DEFAULT_MAX_CTX;
    if (maxt && *maxt) {
        char *end = NULL;
        const long v = strtol(maxt, &end, 10);
        if (end != maxt && *end == 0) x->max_t = (int)v;
    }
    if (x->max_t < 512) x->max_t = 512;
    if (x->max_t > MG_HARD_MAX_CTX) x->max_t = MG_HARD_MAX_CTX;
    x->kv = (mg_kv *)calloc((size_t)x->cfg.n_layers, sizeof(mg_kv));
    if (!x->kv) mg_die("out of memory");
    if (!g_mg_dry) mg_kv_alloc(x);
    x->xb = coli_falloc((int64_t)x->max_t * x->cfg.hidden);

    mg_stops(&x->cfg, snap);
    mg_report_unused(g);
    int n_swa = 0;
    for (int i = 0; i < x->cfg.n_layers; i++) n_swa += x->cfg.swa[i];
    fprintf(stderr,
            "[muse_glimmer] %s: %d layers (%d SWA + %d global), hidden %d, inter %d, "
            "%d heads x %d (%d KV), vocab %d, max_t %d%s\n",
            gguf_path, x->cfg.n_layers, n_swa, x->cfg.n_layers - n_swa, x->cfg.hidden, x->cfg.inter, x->cfg.heads,
            x->cfg.head_dim, x->cfg.kv_heads, x->cfg.vocab, x->max_t,
            g_mg_dry ? " (header check: no weights read)" : "");
    return x;
}

/* ---------- forward pass: attention (micro-slice 2d) ---------- */

/* softmax in place: exp(x - max), normalised. */
static void mg_softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > m) m = x[i];
    float s = 0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - m);
        s += x[i];
    }
    const float inv = 1.0f / s;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* RMSNorm: out[i] = in[i] * w[i] / sqrt(mean(in^2) + eps). The engine's one
 * norm kernel: the pre/post norms, the QK-norms and the final norm all use it. */
static void mg_rmsnorm(float *out, const float *in, const float *w, int D, float eps) {
    float ss = 0;
    for (int i = 0; i < D; i++) ss += in[i] * in[i];
    const float r = 1.0f / sqrtf(ss / (float)D + eps);
    for (int i = 0; i < D; i++) out[i] = in[i] * r * w[i];
}

/* y[S,O] = x[S,I] @ W^T for a matrix that lives in the GGUF: the rows are
 * read into a scratch buffer and gq_matmul runs on them (the Q4_K blocks
 * decode through ggml_quants.h's integer path). The read is the whole matrix
 * per call — correct, if not yet the fastest: the row-cache / interleave
 * optimisation (MG_ILV16) lands with the serve loop. */
static void mg_wmat(mg_ctx *x, const mg_w *w, const float *in, int S, float *out) {
    const gguf_tensor *t = &x->g->t[w->tidx];
    uint8_t *buf = (uint8_t *)malloc((size_t)t->nbytes);
    if (!buf) mg_die("out of memory reading %s", t->name);
    if (gguf_read(x->g, t, buf, 0, t->nbytes)) mg_die("GGUF %s: read failed", t->name);
    if (gq_matmul(out, in, buf, w->fmt, S, w->I, w->O)) mg_die("GGUF %s: matmul failed", t->name);
    free(buf);
}

/* The pre-attention norm: h = attn_norm(x). The residual stream x is NOT
 * touched here — the layer's residual add is the post-norm at the end of
 * mg_attn_block (x += post_attn_norm(attn_out)), per the architecture note
 * at the top of this file. */
static void mg_attn_pre_norm(const mg_config *c, const mg_layer *L, const float *x, float *h) {
    mg_rmsnorm(h, x, L->attn_norm, c->hidden, c->eps);
}

/* Q = h @ attn_q, K = h @ attn_k, V = h @ attn_v (GQA: q is heads*head_dim
 * wide, k/v only kv_heads*head_dim). */
static void mg_qkv_proj(mg_ctx *x, const mg_layer *L, const float *h, float *q, float *k, float *v) {
    mg_wmat(x, &L->attn_q, h, 1, q);
    mg_wmat(x, &L->attn_k, h, 1, k);
    mg_wmat(x, &L->attn_v, h, 1, v);
}

/* QK-norm: a per-head RMSNorm (weights attn_q_norm / attn_k_norm, [head_dim])
 * on every q and k head, eps 1e-5. The qk_scale_factor is carried by the
 * loaded weights (the GGUF's q_norm is the synthesized qk_scale_factor
 * constant, k_norm ones — the llama.cpp conversion convention), so the engine
 * applies a PLAIN RMSNorm: no extra scale here. Scaling k as well would be
 * wrong under either upstream convention (llama.cpp: absorbed in q_norm;
 * vLLM: q_scale on Q heads only). */
static void mg_qk_norm(const mg_config *c, float *q, float *k, const float *qw, const float *kw) {
    for (int h = 0; h < c->heads; h++)
        mg_rmsnorm(q + (size_t)h * c->head_dim, q + (size_t)h * c->head_dim, qw, c->head_dim, c->eps);
    for (int h = 0; h < c->kv_heads; h++)
        mg_rmsnorm(k + (size_t)h * c->head_dim, k + (size_t)h * c->head_dim, kw, c->head_dim, c->eps);
}

/* Rotary position embeddings, rotate-half style (pairs (i, i + head_dim/2)):
 * angle = pos / theta^(2i/head_dim). theta 0 (the 13 global layers) means no
 * rotary at all — the per-layer layer_rope_theta array carries that. */
static void mg_rope(float *q, float *k, int pos, float theta, int hd, int nq, int nk) {
    if (theta <= 0.0f) return;
    const int half = hd / 2;
    for (int i = 0; i < half; i++) {
        const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
        const float a = (float)pos * inv;
        const float cs = cosf(a), sn = sinf(a);
        for (int h = 0; h < nq; h++) {
            float *p = q + (size_t)h * hd + i;
            const float x0 = p[0], x1 = p[half];
            p[0] = x0 * cs - x1 * sn;
            p[half] = x0 * sn + x1 * cs;
        }
        for (int h = 0; h < nk; h++) {
            float *p = k + (size_t)h * hd + i;
            const float x0 = p[0], x1 = p[half];
            p[0] = x0 * cs - x1 * sn;
            p[half] = x0 * sn + x1 * cs;
        }
    }
}

/* Sliding-window KV write: the row for absolute position `pos` goes to the
 * layer's ring slot (pos % cap, overwriting the oldest once the window is
 * full) on the 39 SWA layers, or straight to pos on the 13 global ones. */
static void mg_kv_put(mg_kv *kv, int pos, const float *k, const float *v, int dim) {
    const int slot = kv->ring ? pos % kv->cap : pos;
    memcpy(kv->k + (size_t)slot * dim, k, (size_t)dim * sizeof(float));
    memcpy(kv->v + (size_t)slot * dim, v, (size_t)dim * sizeof(float));
    if (kv->n < kv->cap) kv->n++;
}

/* Attention scores over the visible window, softmax, and the weighted V sum:
 * ctx[h] = softmax_j(q[h] . k[h/g] / sqrt(head_dim)) @ v[h/g], GQA group
 * g = heads/kv_heads. A SWA (ring) layer sees only the last `window` rows;
 * a global layer sees every cached row. */
static void mg_attention_scores(const mg_config *c, const float *q, const mg_kv *kv, int pos, float *ctx) {
    const int hd = c->head_dim, kd = c->kv_heads * hd;
    const int grp = c->heads / c->kv_heads;
    const float inv = 1.0f / sqrtf((float)hd);
    const int first = kv->ring && pos + 1 > kv->cap ? pos + 1 - kv->cap : 0; /* the ring holds the last cap rows */
    const int nvis = pos + 1 - first;
    /* Zero-init (review M1): coli_falloc is malloc-backed, and a caller that
     * hands in a q whose ring slots were never written (the ring-KV test's
     * hand-built q) would otherwise feed uninitialised bytes into mg_softmax
     * -> expf. Zeroing keeps the scratch deterministic before first write;
     * every sc[j] is overwritten below anyway, so production is unaffected. */
    float *sc = (float *)calloc((size_t)nvis, sizeof(float));
    if (!sc && nvis) mg_die("out of memory");
    for (int h = 0; h < c->heads; h++) {
        const float *qh = q + (size_t)h * hd;
        const float *kh = kv->k + (size_t)(h / grp) * hd;
        const float *vh = kv->v + (size_t)(h / grp) * hd;
        for (int j = 0; j < nvis; j++) {
            const float *kj = kh + (size_t)((first + j) % kv->cap) * kd;
            float s = 0;
            for (int i = 0; i < hd; i++) s += qh[i] * kj[i];
            sc[j] = s * inv;
        }
        mg_softmax(sc, nvis);
        float *ch = ctx + (size_t)h * hd;
        memset(ch, 0, (size_t)hd * sizeof(float));
        for (int j = 0; j < nvis; j++) {
            const float *vj = vh + (size_t)((first + j) % kv->cap) * kd;
            for (int i = 0; i < hd; i++) ch[i] += sc[j] * vj[i];
        }
    }
    free(sc);
}

/* Gated attention: sigmoid(W_gate h) multiplies the attention context
 * elementwise, BEFORE o_proj. The gate reads the pre-norm layer input h
 * (attn_gate is [hidden, heads*head_dim], so its input is h, not ctx). */
static void mg_gated_attention(const float *gate, const float *ctx, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = ctx[i] / (1.0f + expf(-gate[i]));
}

/* The post-attention residual: x += post_attn_norm(attn_out), with the
 * post-norms' own epsilon (post_eps, 1e-8 — not the pre-norm's). nrm is a
 * [hidden] scratch buffer. */
static void mg_attention_post_norm(const mg_config *c, const mg_layer *L, float *x, const float *attn_out, float *nrm) {
    mg_rmsnorm(nrm, attn_out, L->post_attn_norm, c->hidden, c->post_eps);
    for (int i = 0; i < c->hidden; i++) x[i] += nrm[i];
}

/* One layer's attention block, for the single token at absolute position
 * `pos` (decode step; prefill reuses it per token):
 *   h    = attn_norm(x)                       (pre-norm)
 *   q,k,v = h @ W_q, W_k, W_v                 (GQA projections)
 *   q,k  = qk_norm(q), qk_norm(k)             (per-head plain RMS, eps 1e-5)
 *   q,k  = rope(q, k, pos, layer_rope_theta)  (SWA layers only; theta 0 = none)
 *   kv   <- (k, v)                            (ring on SWA, full on global)
 *   ctx  = softmax(q k^T / sqrt(hd)) v        (windowed on SWA layers)
 *   g    = sigmoid(h @ W_gate) * ctx          (gate BEFORE o_proj)
 *   x   += post_attn_norm(g @ W_o)            (post-norm residual)
 * The FFN hangs off the same x in mg_ffn_block (micro-slice 2e). */
static void mg_attn_block(mg_ctx *x, int li, int pos) {
    const mg_config *c = &x->cfg;
    const mg_layer *L = &x->L[li];
    const int hd = c->head_dim, qd = c->heads * hd, kd = c->kv_heads * hd;
    float *h = coli_falloc(c->hidden);
    float *q = coli_falloc(qd), *k = coli_falloc(kd), *v = coli_falloc(kd);
    float *gate = coli_falloc(qd), *ctx = coli_falloc(qd);
    float *o = coli_falloc(c->hidden), *nrm = coli_falloc(c->hidden);
    float *xb = coli_falloc(c->hidden);
    memcpy(xb, x->xb + (size_t)pos * c->hidden, (size_t)c->hidden * sizeof(float));

    mg_attn_pre_norm(c, L, xb, h);
    mg_qkv_proj(x, L, h, q, k, v);
    mg_qk_norm(c, q, k, L->attn_q_norm, L->attn_k_norm);
    mg_rope(q, k, pos, c->layer_rope_theta[li], hd, c->heads, c->kv_heads);
    mg_kv_put(&x->kv[li], pos, k, v, kd);
    mg_attention_scores(c, q, &x->kv[li], pos, ctx);
    mg_wmat(x, &L->attn_gate, h, 1, gate);
    mg_gated_attention(gate, ctx, ctx, qd);
    mg_wmat(x, &L->attn_output, ctx, 1, o);
    mg_attention_post_norm(c, L, xb, o, nrm);

    memcpy(x->xb + (size_t)pos * c->hidden, xb, (size_t)c->hidden * sizeof(float));
    free(h);
    free(q);
    free(k);
    free(v);
    free(gate);
    free(ctx);
    free(o);
    free(nrm);
    free(xb);
}

/* ---------- forward pass: SwiGLU FFN (micro-slice 2e) ---------- */

/* SiLU (Swish), in place: silu(x) = x * sigmoid(x) — the plain form, as in
 * llama.cpp's LLM_FFN_SILU and vLLM's SwiGLU FFN (no extra factor). */
static void mg_silu(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* The SwiGLU FFN, for the single token at position `pos`:
 *   h       = ffn_norm(x)                     (pre-norm, eps 1e-5)
 *   g       = h @ W_gate                      ([hidden, inter])
 *   u       = h @ W_up                        ([hidden, inter])
 *   ffn_out = silu(g) * u                     (elementwise)
 *   out     = ffn_out @ W_down                ([inter, hidden])
 * The post-norm residual (x += post_ffw_norm(out), eps 1e-8) is applied by
 * mg_ffn_block, mirroring mg_attn_block's split. */
static void mg_swi_glu_ffn(mg_ctx *x, const mg_layer *L, const float *h, float *out) {
    const int inter = x->cfg.inter;
    float *g = coli_falloc(inter), *u = coli_falloc(inter);
    mg_wmat(x, &L->ffn_gate, h, 1, g);
    mg_wmat(x, &L->ffn_up, h, 1, u);
    mg_silu(g, inter);
    for (int i = 0; i < inter; i++) g[i] *= u[i];
    mg_wmat(x, &L->ffn_down, g, 1, out);
    free(g);
    free(u);
}

/* The post-FFN residual: x += post_ffw_norm(ffn_out), with the post-norms'
 * own epsilon (post_eps, 1e-8 — not the pre-norm's). nrm is a [hidden]
 * scratch buffer. */
static void mg_ffn_post_norm(const mg_config *c, const mg_layer *L, float *x, const float *ffn_out, float *nrm) {
    mg_rmsnorm(nrm, ffn_out, L->post_ffw_norm, c->hidden, c->post_eps);
    for (int i = 0; i < c->hidden; i++) x[i] += nrm[i];
}

/* One layer's FFN block, for the single token at absolute position `pos`
 * (decode step; prefill reuses it per token), hanging off the same residual
 * stream x the attention block just updated:
 *   h     = ffn_norm(x)                       (pre-norm)
 *   ffn   = swi_glu_ffn(h)                    (gate/up, silu, down)
 *   x    += post_ffw_norm(ffn)                (post-norm residual) */
static void mg_ffn_block(mg_ctx *x, int li, int pos) {
    const mg_config *c = &x->cfg;
    const mg_layer *L = &x->L[li];
    float *h = coli_falloc(c->hidden);
    float *ffn_out = coli_falloc(c->hidden);
    float *nrm = coli_falloc(c->hidden);
    float *xb = coli_falloc(c->hidden);
    memcpy(xb, x->xb + (size_t)pos * c->hidden, (size_t)c->hidden * sizeof(float));

    mg_rmsnorm(h, xb, L->ffn_norm, c->hidden, c->eps);
    mg_swi_glu_ffn(x, L, h, ffn_out);
    mg_ffn_post_norm(c, L, xb, ffn_out, nrm);

    memcpy(x->xb + (size_t)pos * c->hidden, xb, (size_t)c->hidden * sizeof(float));
    free(h);
    free(ffn_out);
    free(nrm);
    free(xb);
}

/* ---------- forward pass: final norm, logits, orchestrator (micro-slice 2f) ---------- */

/* The final norm: out = output_norm(x), the RMSNorm before the head (eps
 * 1e-5, the pre-norms' epsilon — the post-norms' 1e-8 is only for the
 * per-layer residuals). */
static void mg_final_norm(mg_ctx *x, float *out, const float *in) {
    mg_rmsnorm(out, in, x->final_norm, x->cfg.hidden, x->cfg.eps);
}

/* The logits: logits = x @ output.weight (the tied head when the file has no
 * output.weight — mg_load aliases it to token_embd), then the output
 * multiplier FIRST and the softcap tanh(l*mult/softcap)*softcap AFTER it —
 * the llama.cpp muse-glimmer.cpp order (ggml_scale(f_logit_scale) then the
 * gemma3-style softcap block). The reverse order is wrong. */
static void mg_logits(mg_ctx *x, const float *h, float *logits) {
    mg_wmat(x, &x->output, h, 1, logits);
    const float cap = x->cfg.softcap;
    const float m = x->cfg.out_mult;
    for (int i = 0; i < x->cfg.vocab; i++) logits[i] = tanhf(logits[i] * m / cap) * cap;
}

/* The forward orchestrator: all 52 layers in order, each the attention block
 * then the FFN block, on the residual-stream row at absolute position `pos`
 * (the decode step; prefill reuses it per token). The embedding and the final
 * norm + logits are the caller's: the serve loop (next slice) embeds the
 * token into x->xb[pos], calls this, then mg_final_norm + mg_logits. */
static void mg_forward(mg_ctx *x, int pos) {
#ifdef COLI_CUDA
    /* D1d: the CUDA chain's per-layer forward when it is up (COLI_CUDA_CHAIN=1);
     * a device lost turns the chain off and the CPU path below runs the row. */
    if (g_mgcc_chain && mgcc_forward(x, pos)) {
        x->current_layer = MG_N_LAYERS;
        return;
    }
    if (g_mgcc_chain) mgcc_recover(x);
#endif
    x->current_layer = 0;
    for (int i = 0; i < x->cfg.n_layers; i++) {
        mg_attn_block(x, i, pos);
        mg_ffn_block(x, i, pos);
        x->current_layer = i + 1;
    }
}

/* ---------- serve loop (micro-slice 2g) ---------- */

/* The gateway's wire profile: a text-only engine, so no grammar extension
 * bytes and no prefix hint field; the logprobs=/pin=/seed= keys ride in the
 * SUBMIT header's key=value tail (decode_batch.h's dialect). */
static const ColiServeWireProfile mg_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,
    .max_extension_bytes = 0,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
    .allow_extension_bytes = 1,
};

/* The top-k of the sampling defaults (temperature 1.0, top-p 0.95): the k
 * largest logits survive, the rest are zeroed before the softmax, so the
 * nucleus then truncates an already-k-truncated row. */
#define MG_TOP_K 64

static double mg_now(void) { return compat_now_s(); }
static double mg_rss(void) { return compat_rss_gb(); }

/* The embedding row of one token, dequantised to f32: token_embd.weight is
 * [hidden, vocab], so the row is one column — read the column's quantised
 * blocks straight out of the file and decode them (the same exactness
 * contract as gq_dequant_row, which mg_wmat's gq_matmul relies on). */
static void mg_embed_row(mg_ctx *x, int token, float *out) {
    const mg_config *c = &x->cfg;
    const gguf_tensor *t = &x->g->t[x->embed.tidx];
    if (token < 0 || token >= c->vocab) mg_die("token %d is outside the vocabulary (%d)", token, c->vocab);
    const int64_t rb = gq_row_bytes(t->type, (int64_t)c->hidden); /* the row is the contiguous dim */
    if (rb < 0) mg_die("GGUF token_embd.weight: row size unknown for type %s", gq_type_name(t->type));
    uint8_t *blk = (uint8_t *)malloc((size_t)rb);
    if (!blk) mg_die("out of memory reading the embedding row");
    if (gguf_read(x->g, t, blk, (int64_t)token * rb, rb)) mg_die("GGUF token_embd.weight: read failed");
    if (gq_dequant_row(t->type, blk, out, (int64_t)c->hidden)) mg_die("GGUF token_embd.weight: decode failed");
    free(blk);
    /* The scaleless RMSNorm after the token embeddings (llama.cpp:
     * build_norm(inpL, nullptr, ...) with eps 1e-5): the residual stream
     * starts normed, before the first layer. */
    float ss = 0;
    for (int i = 0; i < c->hidden; i++) ss += out[i] * out[i];
    const float r = 1.0f / sqrtf(ss / (float)c->hidden + c->eps);
    for (int i = 0; i < c->hidden; i++) out[i] *= r;
}

/* ---------- vision (V2b-2b) ---------- */

static void mg_pending_image_clear(void) {
    free(g_pending_image.patches);
    memset(&g_pending_image, 0, sizeof g_pending_image);
}

static void mg_vision_detach(mg_ctx *x) {
    free(x->vis_rows);
    free(x->vis_map);
    x->vis_rows = NULL;
    x->vis_map = NULL;
    x->vis_map_len = 0;
    x->vis_rows_n = 0;
}

/* The projector MLP on the merged tower features (the tower ends at the merge;
 * V5 wires the adapter on top). Shapes exactly as the mmproj dumps them
 * (muse_glimmer_vision.h's header comment): mm.0 is stored transposed
 * ([in out_hidden, out proj_hidden] row-major), mm.1 is square and likewise
 * [in, out], mm.2 is the usual [out text_hidden, in proj_hidden] (matmul's
 * W[O, I] contract). GELU between the layers (projector hidden_act = gelu). */
static void mg_project(MgVisionTower *v, const float *feat, int rows, float *out) {
    const MgVisionCfg *c = &v->cfg;
    float *h = (float *)malloc((size_t)rows * c->proj_hidden * sizeof(float));
    if (!h) mg_die("out of memory projecting the image");
    for (int s = 0; s < rows; s++)
        for (int o = 0; o < c->proj_hidden; o++) {
            float acc = 0;
            for (int i = 0; i < c->out_hidden; i++)
                acc += feat[(size_t)s * c->out_hidden + i] * v->mm0_w[(size_t)i * c->proj_hidden + o];
            h[(size_t)s * c->proj_hidden + o] = mgv_gelu(acc);
        }
    for (int s = 0; s < rows; s++)
        for (int o = 0; o < c->proj_hidden; o++) {
            float acc = 0;
            for (int i = 0; i < c->proj_hidden; i++)
                acc += h[(size_t)s * c->proj_hidden + i] * v->mm1_w[(size_t)i * c->proj_hidden + o];
            h[(size_t)s * c->proj_hidden + o] = mgv_gelu(acc);
        }
    matmul(out, h, v->mm2_w, rows, c->proj_hidden, c->text_hidden);
    free(h);
}

/* One picture into the sequence: the patches through the tower + projector
 * become vis_rows, and the prompt's MG_IMAGE_TOKEN placeholders map to their
 * rows (vis_map). The placeholder count MUST be the grid's, in one contiguous
 * run (one image per prompt) — the sibling contract q38_vision_attach keeps. */
static int mg_vision_attach(mg_ctx *x, const float *patches, int grid_h, int grid_w, const int *ids, int n) {
    MgVisionTower *v = &x->vis;
    const MgVisionCfg *vc = &v->cfg;
    if (!x->vis_ready) return -1;
    if (grid_h % vc->merge || grid_w % vc->merge) return -1;
    const int tokens = (grid_h * grid_w) / (vc->merge * vc->merge);
    int slots = 0;
    for (int i = 0; i < n; i++)
        if (ids[i] == MG_IMAGE_TOKEN) slots++;
    if (slots != tokens) {
        fprintf(stderr, "[muse_glimmer] prompt has %d image placeholders but the grid gives %d tokens\n", slots, tokens);
        return -1;
    }
    if (tokens > g_mg_max_image_tokens) {
        fprintf(stderr, "[muse_glimmer] the %dx%d grid gives %d image tokens, over the cap %d (MG_MAX_IMAGE_TOKENS); refusing — no silent truncation\n",
                grid_h, grid_w, tokens, g_mg_max_image_tokens);
        return -1;
    }
    int first = 0;
    while (first < n && ids[first] != MG_IMAGE_TOKEN) first++;
    for (int i = first; i < first + tokens; i++)
        if (i >= n || ids[i] != MG_IMAGE_TOKEN) {
            fprintf(stderr, "[muse_glimmer] the image placeholders are not one contiguous run (one image per prompt)\n");
            return -1;
        }
    mg_vision_detach(x);
    x->vis_rows = (float *)calloc((size_t)tokens * x->cfg.hidden, sizeof(float));
    x->vis_map = (int *)malloc((size_t)n * sizeof(int));
    if (!x->vis_rows || !x->vis_map) { mg_vision_detach(x); return -1; }
    float *feat = (float *)malloc((size_t)tokens * vc->out_hidden * sizeof(float));
    if (!feat) { mg_vision_detach(x); return -1; }
    const double tv = mg_now();
    if (mg_vision_forward(v, patches, grid_h * grid_w, grid_h, grid_w, feat, NULL) != 0) {
        fprintf(stderr, "[muse_glimmer] the tower refused the %dx%d grid\n", grid_h, grid_w);
        free(feat);
        mg_vision_detach(x);
        return -1;
    }
    mg_project(v, feat, tokens, x->vis_rows);
    free(feat);
    for (int i = 0; i < n; i++) x->vis_map[i] = -1;
    for (int k = 0; k < tokens; k++) x->vis_map[first + k] = k;
    x->vis_map_len = n;
    x->vis_rows_n = tokens;
    /* Image embeddings are not described by token identity: the prefix record
     * must not hand these positions to a later text-only request. */
    kv_prefix_taint(&x->kvp);
    fprintf(stderr, "[muse_glimmer] picture: %d x %d patches, %d rows, the tower %.2f s\n",
            grid_h, grid_w, tokens, mg_now() - tv);
    return tokens;
}

/* IMAGE: the patches wait for the SUBMIT they belong to (the qwen38 pattern). */
static void mg_serve_take_image(mg_ctx *x, ColiServeCommand *cmd) {
    if (!x->vis_ready)
        coli_serve_write_error(stdout, cmd->id, "this engine has no vision tower; images are not supported");
    if (g_pending_image.present)
        fprintf(stderr, "[muse_glimmer] a second image arrived before its SUBMIT; dropping the first\n");
    mg_pending_image_clear();
    g_pending_image.patches = coli_serve_command_take_payload(cmd);
    g_pending_image.bytes = cmd->payload_bytes;
    g_pending_image.grid_h = cmd->grid_h;
    g_pending_image.grid_w = cmd->grid_w;
    g_pending_image.present = 1;
}

/* Forget the state: every KV row zeroed and the prefix record dropped, the
 * two never disagreeing (kv_prefix.h's contract). */
static void mg_reset(mg_ctx *x) {
    const int kd = x->cfg.kv_heads * x->cfg.head_dim;
    for (int i = 0; i < x->cfg.n_layers; i++) {
        mg_kv *k = &x->kv[i];
        memset(k->k, 0, (size_t)k->cap * (size_t)kd * sizeof(float));
        memset(k->v, 0, (size_t)k->cap * (size_t)kd * sizeof(float));
        k->n = 0;
        k->head = 0;
    }
    kv_prefix_clear(&x->kvp);
}

/* Prefill ids[at, n): embed each token into its residual row, run the 52
 * layers, record the position in the prefix record. The logits of the LAST
 * position land in `logits` (the caller samples from them); NULL leaves them
 * uncomputed. Returns 0 when a position ran past the context ceiling. */
static int mg_prefill(mg_ctx *x, const int *ids, int at, int n, float *logits) {
    const mg_config *c = &x->cfg;
    for (int pos = at; pos < n; pos++) {
        if (pos >= x->max_t) return 0;
        if (x->vis_map && pos < x->vis_map_len && x->vis_map[pos] >= 0 && x->vis_map[pos] < x->vis_rows_n)
            memcpy(x->xb + (size_t)pos * c->hidden, x->vis_rows + (size_t)x->vis_map[pos] * c->hidden,
                   (size_t)c->hidden * sizeof(float));
        else
            mg_embed_row(x, ids[pos], x->xb + (size_t)pos * c->hidden);
        mg_forward(x, pos);
        kv_prefix_record(&x->kvp, ids, pos, 1);
    }
    if (logits && n > 0 && n - 1 < x->max_t) {
#ifdef COLI_CUDA
        if (g_mgcc_chain && mgcc_logits(x, n - 1, logits)) return 1;
        if (g_mgcc_chain) mgcc_recover(x);
#endif
        float h[c->hidden];
        mg_final_norm(x, h, x->xb + (size_t)(n - 1) * c->hidden);
        mg_logits(x, h, logits);
    }
    return 1;
}

/* The top-k truncation of the sampling defaults: keep the k largest logits,
 * zero the rest, in place. Ties break towards the lower id (a strict > keeps
 * the earlier slot), so the pick is deterministic. */
static void mg_topk(float *lo, int V, int k) {
    if (k <= 0 || k >= V) return;
    if (k > MG_TOP_K) k = MG_TOP_K; /* the arrays below are fixed-size */
    int idx[MG_TOP_K];
    float val[MG_TOP_K];
    for (int i = 0; i < k; i++) {
        idx[i] = -1;
        val[i] = -INFINITY;
    }
    for (int i = 0; i < V; i++) {
        int mn = 0;
        for (int j = 1; j < k; j++)
            if (val[j] < val[mn]) mn = j;
        if (lo[i] > val[mn]) {
            val[mn] = lo[i];
            idx[mn] = i;
        }
    }
    for (int i = 0; i < V; i++) lo[i] = 0.f;
    for (int i = 0; i < k; i++)
        if (idx[i] >= 0) lo[idx[i]] = val[i];
}

/* One generation step from the logits in hand: top-k, then sample.h's
 * temperature + nucleus pick (g_temp/g_nuc are the engine's globals). */
static int mg_sample(mg_ctx *x, float *logits) {
    mg_topk(logits, x->cfg.vocab, MG_TOP_K);
    return pick_tok(logits, x->cfg.vocab, -1);
}

/* The decode loop shared by the serve path and the one-shot path: sample,
 * stop-check (the armed stop set — 200001/200008 and the tokenizer's special
 * set, never <|eom|>), budget. `emit` writes one token's bytes (the serve
 * path's DATA frame, the one-shot path's stdout); `poll` reads the control
 * stream between two tokens and returns 1 CANCEL, 2 STOP, 0 keep going (the
 * serve path's stdin; NULL for the one-shot path). Returns the number of
 * tokens generated; *length_limited is set when the budget ran out. */
typedef void (*mg_emit_fn)(void *ud, const char *bytes, int n);
typedef int (*mg_poll_fn)(void *ud);
static int mg_generate(mg_ctx *x, Tok *T, float *logits, int budget, mg_emit_fn emit, void *ud, mg_poll_fn poll) {
    int n = 0;
    for (; n < budget; n++) {
        int tok = mg_sample(x, logits);
        if (is_stop(tok)) break;
        char text[512];
        int tn = T ? tok_decode(T, &tok, 1, text, (int)sizeof text - 1) : 0;
        text[tn] = 0;
        if (emit) emit(ud, text, tn);
        if (poll && poll(ud)) break;
        /* Feed the token back: embed, forward, the next position's logits. */
        const int pos = x->kvp.len;
        if (pos >= x->max_t) break;
        mg_embed_row(x, tok, x->xb + (size_t)pos * x->cfg.hidden);
        mg_forward(x, pos);
        kv_prefix_record(&x->kvp, &tok, pos, 1);
#ifdef COLI_CUDA
        if (g_mgcc_chain && mgcc_logits(x, pos, logits)) {
            coli_logit_dump(logits, x->cfg.vocab);
            continue;
        }
        if (g_mgcc_chain) mgcc_recover(x);
#endif
        float h[x->cfg.hidden];
        mg_final_norm(x, h, x->xb + (size_t)pos * x->cfg.hidden);
        mg_logits(x, h, logits);
        coli_logit_dump(logits, x->cfg.vocab); /* COLI_LOGIT_DUMP: before mg_topk zeroes them */
    }
    return n;
}

/* The one-shot path's emit: the token's bytes, straight to stdout. */
static void mg_oneshot_emit(void *ud, const char *bytes, int n) {
    (void)ud;
    fwrite(bytes, 1, (size_t)n, stdout);
    fflush(stdout);
}

/* One-shot generation (no SERVE): the prompt on the command line, the
 * completion on stdout. The stop set is armed from the config and the
 * tokenizer's special set, exactly as the serve path arms it. */
static int mg_oneshot(mg_ctx *x, Tok *T, const char *prompt, int ngen) {
    stops_arm_tok(&x->cfg, x->cfg.eos, T);
    int *ids = (int *)calloc((size_t)x->max_t + 1, sizeof(int));
    if (!ids) mg_die("out of memory");
    int n_prompt = tok_encode(T, prompt, (int)strlen(prompt), ids, x->max_t);
    if (n_prompt < 1) {
        fprintf(stderr, "muse_glimmer: the prompt tokenised to nothing\n");
        return 1;
    }
    float *logits = coli_falloc(x->cfg.vocab);
    mg_reset(x);
    if (!mg_prefill(x, ids, 0, n_prompt, logits)) {
        fprintf(stderr, "muse_glimmer: prompt too long\n");
        return 1;
    }
    mg_generate(x, T, logits, ngen, mg_oneshot_emit, NULL, NULL);
    fputc('\n', stdout);
    free(ids);
    free(logits);
    return 0;
}

/* The serve path's poll: read the control stream between two tokens, the way
 * mimo.c's prompt poll does — a CANCEL or STOP for THIS request ends it, a
 * SUBMIT arriving mid-turn is refused (the engine holds one conversation).
 * The struct is the decode loop's single `ud`: the emit half reads the id,
 * the poll half the control flags. */
typedef struct {
    const char *id;
    int control;
    int eof;
} mg_req;
static int mg_serve_poll(void *ud) {
    mg_req *p = (mg_req *)ud;
    while (!p->control && !p->eof && coli_serve_stdin_ready()) {
        ColiServeCommand control;
        ColiServeReadResult inner = coli_serve_read_command(stdin, &mg_wire, &control);
        if (inner == COLI_SERVE_READ_EOF) {
            p->eof = 1;
            break;
        }
        if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, p->id)) p->control = 1;
        else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, p->id)) p->control = 2;
        else if (control.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
        coli_serve_command_dispose(&control);
    }
    return p->control;
}

/* The serve path's emit: one DATA frame per token (the logprobs channel is
 * off for this engine — the wire profile carries no extension bytes). */
static void mg_serve_emit(void *ud, const char *bytes, int n) {
    coli_serve_write_data(stdout, ((const mg_req *)ud)->id, bytes, (size_t)n);
}

/* max_tokens is a ceiling; generation needs at least one free position. */
static int mg_budget(int prompt, int requested, int context) {
    if (prompt < 1 || prompt > context) return -1;
    int budget = requested > 0 ? requested : 256;
    int room = context - prompt;
    if (budget > 0 && room == 0) return -1;
    return budget < room ? budget : room;
}

/* One SUBMIT: tokenize, prefix-reuse or reset, ACCEPT, prefill, generate.
 * Returns 0 when the request ended here (its ERROR or DONE written). */
static int mg_serve_start(mg_ctx *x, Tok *T, ColiServeCommand *cmd) {
    const mg_config *c = &x->cfg;
    const double started = mg_now();
    int *ids = (int *)calloc((size_t)x->max_t + 1, sizeof(int));
    if (!ids) mg_die("out of memory");
    int n_prompt = tok_encode(T, (const char *)cmd->payload, (int)cmd->payload_bytes, ids, x->max_t);
    int budget = mg_budget(n_prompt, cmd->max_tokens, x->max_t);
    if (budget < 0) {
        char message[160];
        snprintf(message, sizeof(message), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d", n_prompt,
                 cmd->max_tokens, x->max_t);
        coli_serve_write_error(stdout, cmd->id, n_prompt < 1 ? "EMPTY_PROMPT" : message);
        free(ids);
        coli_serve_command_dispose(cmd);
        return 0;
    }
    /* A chat client resends the whole transcript every turn: when this prompt
     * begins with the ids the state was built from, only the tail is fed
     * (kv_prefix.h; COLI_KV_PREFIX=0 turns that off). */
    const char *pe = getenv("COLI_KV_PREFIX");
    int prefix_on = !pe || *pe != '0';
    int reuse = (prefix_on && !g_pending_image.present) ? kv_prefix_reuse(&x->kvp, ids, n_prompt) : 0;
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] %s %d of %d prompt tokens\n", reuse ? "reusing" : "no reuse,", reuse, n_prompt);
    if (!reuse) mg_reset(x);
    if (g_pending_image.present) {
        /* Le patch arrivano gia' float32 dal gateway: qui si controlla solo che
         * ce ne sia un numero intero e che la griglia le giustifichi. */
        const MgVisionCfg *vc = &x->vis.cfg;
        const uint64_t want = (uint64_t)g_pending_image.grid_h * g_pending_image.grid_w *
                              (uint64_t)vc->temporal * 3u * vc->patch * vc->patch * sizeof(float);
        if (!x->vis_ready || g_pending_image.bytes != want) {
            char message[160];
            snprintf(message, sizeof message, "BAD_IMAGE bytes=%llu expected=%llu",
                     (unsigned long long)g_pending_image.bytes, (unsigned long long)want);
            coli_serve_write_error(stdout, cmd->id, message);
            mg_pending_image_clear();
            free(ids);
            coli_serve_command_dispose(cmd);
            return 0;
        }
        if (mg_vision_attach(x, (const float *)g_pending_image.patches, g_pending_image.grid_h,
                             g_pending_image.grid_w, ids, n_prompt) < 0) {
            coli_serve_write_error(stdout, cmd->id, "BAD_IMAGE the prompt, the grid and the token cap disagree");
            mg_pending_image_clear();
            free(ids);
            coli_serve_command_dispose(cmd);
            return 0;
        }
        mg_pending_image_clear();
    } else {
        mg_vision_detach(x); /* a text-only request: no picture rows at these positions */
    }
    coli_serve_write_accept(stdout, cmd->id, n_prompt);

    float *logits = coli_falloc(c->vocab);
    if (!mg_prefill(x, ids, reuse, n_prompt, logits)) {
        coli_serve_write_error(stdout, cmd->id, "CONTEXT_EXCEEDED");
        free(ids);
        free(logits);
        coli_serve_command_dispose(cmd);
        return 0;
    }

    /* The request's own sampling overrides: temperature and top-p from the
     * SUBMIT header, the seed when it carries one. */
    const float saved_temp = g_temp, saved_nuc = g_nuc;
    if (isfinite(cmd->temperature) && cmd->temperature > 0) g_temp = cmd->temperature;
    if (isfinite(cmd->top_p) && cmd->top_p > 0) g_nuc = cmd->top_p;
    if (cmd->has_seed) g_rng = cmd->seed ? cmd->seed : 0x9E3779B97F4A7C15ULL;

    mg_req req = {.id = cmd->id};
    int n_gen = mg_generate(x, T, logits, budget, mg_serve_emit, &req, mg_serve_poll);
    g_temp = saved_temp;
    g_nuc = saved_nuc;

    const double elapsed = mg_now() - started;
    ColiServeDone done = {
        n_gen,    elapsed > 0 ? n_gen / elapsed : 0.0, n_prompt > 0 ? 100.0 * reuse / n_prompt : 0.0, mg_rss(),
        n_prompt, n_gen >= budget && budget > 0};
    coli_serve_write_done_cached(stdout, cmd->id, &done, reuse);
    fflush(stdout);
    free(ids);
    free(logits);
    coli_serve_command_dispose(cmd);
    return 0;
}

/* The serve loop: READY (with the CAPS line — text-only, no vision), then
 * SUBMIT after SUBMIT until stdin closes. The stop set is armed once, from
 * the config and the tokenizer's special set. */
static void mg_serve(mg_ctx *x, Tok *T) {
    coli_serve_stdio_init();
    coli_serve_write_ready_caps(stdout, mg_rss(), x->vis_ready ? "vision=1" : "vision=0");
    stops_arm_tok(&x->cfg, x->cfg.eos, T);
    for (;;) {
        ColiServeCommand cmd;
        ColiServeReadResult r = coli_serve_read_command(stdin, &mg_wire, &cmd);
        if (r == COLI_SERVE_READ_EOF) break;
        if (r == COLI_SERVE_READ_BAD_FRAME) {
            coli_serve_write_error(stdout, cmd.id, "BAD_FRAME");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (r == COLI_SERVE_READ_BAD_REQUEST) {
            coli_serve_write_error(stdout, cmd.id, "BAD_REQUEST");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (r != COLI_SERVE_READ_OK) {
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) {
            mg_serve_take_image(x, &cmd);
            coli_serve_command_dispose(&cmd); /* the payload moved to g_pending_image */
        } else if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
            mg_serve_start(x, T, &cmd);
        } else if (cmd.kind == COLI_SERVE_COMMAND_STOP || cmd.kind == COLI_SERVE_COMMAND_CANCEL) {
            coli_serve_command_dispose(&cmd); /* between requests there is nothing to stop */
        } else {
            coli_serve_write_error(stdout, cmd.id, "UNSUPPORTED");
            coli_serve_command_dispose(&cmd);
        }
    }
}

/* The tokenizer beside the model: tokenizer.json in the snapshot directory
 * (what tools/gguf_import.py writes). A GGUF file alone has no tokenizer. */
static Tok *mg_tokenizer(const char *snap) {
    char tp[2048];
    snprintf(tp, sizeof tp, "%s/tokenizer.json", snap);
    FILE *f = fopen(tp, "rb");
    if (!f) return NULL;
    fclose(f);
    Tok *T = (Tok *)calloc(1, sizeof *T);
    if (!T) return NULL;
    tok_load(T, tp);
    return T;
}

int main(int argc, char **argv) {
    coli_omp_tune_threads("muse_glimmer");
    /* The remaining MG_ knobs (coli_env.h rows): read now, consumed when the
     * Q4_K interleave / serve-loop work lands. */
    if (getenv("MG_ILV16")) g_mg_ilv16 = getenv("MG_ILV16")[0] == '1';
    /* MG_MAX_IMAGE_TOKENS: the image-row cap (default 1024, clamped 1..4096).
     * Only the vision path reads it; text-only runs never touch it. */
    if (getenv("MG_MAX_IMAGE_TOKENS")) {
        const char *mit = getenv("MG_MAX_IMAGE_TOKENS");
        char *end = NULL;
        const long v = strtol(mit, &end, 10);
        if (end != mit && *end == 0) g_mg_max_image_tokens = (int)v;
    }
    if (g_mg_max_image_tokens < 1) g_mg_max_image_tokens = 1;
    if (g_mg_max_image_tokens > MG_HARD_MAX_IMG_TOKENS) g_mg_max_image_tokens = MG_HARD_MAX_IMG_TOKENS;
    if (getenv("MG_THREADS")) {
        const char *thr = getenv("MG_THREADS");
        char *end = NULL;
        const long v = strtol(thr, &end, 10);
        if (end != thr && *end == 0) g_mg_threads = (int)v;
    }
    (void)g_mg_ilv16;
    MG_UNUSED_DFLASH;
    /* MG_DFLASH (planned): the DFlash-2 drafter dir. Speculative decoding is
     * GPU-only (df_load/df_draft/df_note live in dflash_cuda.h) and the verify
     * path does not exist yet, so a set value is stored for future use and
     * refused with a diagnostic — the run continues text-only. */
    g_mg_dflash = getenv("MG_DFLASH");
    if (g_mg_dflash && *g_mg_dflash) {
        fprintf(stderr, "[muse_glimmer] MG_DFLASH set but speculative decoding requires a CUDA host; running without drafts\n");
        g_mg_dflash = NULL; /* honest state: nothing loads it yet (planned) */
    }
#ifdef _OPENMP
    if (g_mg_threads > 0) omp_set_num_threads(g_mg_threads); /* MG_THREADS: the user chose the team */
#endif
    const int serving = getenv("SERVE") && getenv("SERVE")[0] == '1';
    const char *snap = serving ? getenv("SNAP") : NULL;
    if (!snap || !*snap) snap = getenv("COLI_MODEL"); /* the launcher's name for it */
    if ((!snap || !*snap) && argc > 1 && strcmp(argv[1], "--help") && strcmp(argv[1], "-h")) snap = argv[1];
    if (!snap || !*snap || (argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")))) {
        fprintf(stderr, "usage: muse_glimmer [model dir | model.gguf] [prompt]   (SNAP=<...>)\n"
                        "       SERVE=1 SNAP=<dir> serves the gateway's byte protocol\n"
                        "       GGUF_CHECK=1 checks the header alone\n");
        return argc > 1 ? 0 : 1;
    }
    mg_ctx *x = mg_load(snap);
    if (getenv("GGUF_CHECK")) return 0; /* the header check is the whole run */
    /* The vision tower (V2b-2b): MG_MMPROJ names the mmproj GGUF, else gguf.json's
     * "mmproj" when the importer linked one. Unset (or 0): the engine stays text-only. */
    {
        const char *mp = getenv("MG_MMPROJ");
        if (mp && !strcmp(mp, "0")) mp = NULL;
        if (!mp && g_mg_mmproj[0]) mp = g_mg_mmproj;
        if (mp && *mp) {
            if (mg_vision_load(&x->vis, mp))
                fprintf(stderr, "[muse_glimmer] mmproj %s: refused; text only\n", mp);
            else
                x->vis_ready = 1;
        }
    }
#ifdef COLI_CUDA
    mgcc_startup(x); /* COLI_CUDA_CHAIN=1: the CUDA chain's decision (muse_glimmer_cuchain.h) */
#endif

    /* The sampling defaults: the model's own (temperature 1.0, top-p 0.95),
     * COLI_TEMP overriding the temperature for probes. */
    if (getenv("COLI_TEMP")) g_temp = (float)atof(getenv("COLI_TEMP"));

    Tok *T = mg_tokenizer(snap);
    if (!T) mg_die("%s: no tokenizer.json beside the model", snap);

    if (serving) {
        mg_serve(x, T);
        return 0;
    }

    /* One-shot: the prompt is the remaining arguments, joined with spaces. */
    int ngen = 256;
    const char *prompt = NULL;
    char prompt_buf[1 << 20];
    size_t plen = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ngen") && i + 1 < argc) {
            ngen = coli_arg_int(argv[++i], "--ngen");
        } else {
            size_t al = strlen(argv[i]);
            if (plen + al + 2 > sizeof prompt_buf) mg_die("prompt too long");
            if (plen) prompt_buf[plen++] = ' ';
            memcpy(prompt_buf + plen, argv[i], al);
            plen += al;
            prompt_buf[plen] = 0;
        }
    }
    prompt = plen ? prompt_buf : "";
    if (!plen) {
        fprintf(stderr, "usage: muse_glimmer <model dir> <prompt> [--ngen N]\n");
        return 1;
    }
    int rc = mg_oneshot(x, T, prompt, ngen);
    tok_free(T);
    return rc;
}
