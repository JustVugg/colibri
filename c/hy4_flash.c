/* hy4_flash.c -- Tencent Hy4-Flash (hy_v4_flash, 220B-A12B) native C99 engine.
 *
 * Architecture (the forward pass of Tencent's reference, transformers' modeling_hy_v4_flash.py):
 *   - iHC (Identity Hyper-Connections): hc_mult=4 parallel residual streams,
 *     per-sublayer pre/post gating + final hc_head reduction, sandwich RMSNorms
 *     (post_proj_norm, post_fc2_norm).
 *   - Hybrid Gated MLA + SWA: BOTH sparse (swa_pattern==0) and sliding-window
 *     (swa_pattern==1) layers share one MLA latent geometry (q_lora, kv_lora,
 *     absorbed k_b/v_b, learnable_sink_param, elementwise sigmoid output gate),
 *     differing in head count, RoPE base, and attention window.
 *   - Compressed DSA Indexer: on sparse layers, gated key pooling over groups of
 *     compress_ratio tokens + ReLU-weighted top-k group selection + forced tail.
 *   - Engram: multi-head N-gram hash lookup streamed row-by-row from disk (never
 *     loading the full 64B table into RAM), per-head RMSNorm, fused KV+bias
 *     projection, copysign-sqrt-gated fusion into all hc_mult streams.
 *   - LatentMoE: optional latent down/up projection around routed experts
 *     (sigmoid router + expert bias + norm_topk_prob + routed_scaling_factor,
 *     clamped SwiGLU on routed experts only) + full-width shared expert, with a
 *     RAM LRU expert cache.
 *
 * Weight formats supported seamlessly:
 *   1. Native Colibri int4g64 safetensors (quant.h matmul_i4_grouped + BF16/F32)
 *   2. Standard GGUFs (Q4_K_M, Q3_K, Q6_K, Q8_0, etc.) via st_gguf.h + ggml_quants.h
 *   3. AngelSlim GGUFs (IQ2_AH = IQ2_XXS+Q4_K+BF16, SPARK-4Bit / SPARK-4Bit-Fast =
 *      NVFP4/MXFP4, Prune25, MTP_Q8_0) via st_gguf.h + ggml_quants.h
 */
#define _GNU_SOURCE
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "hy4_pool.h"
#include <errno.h>
#include <time.h>

#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <sys/stat.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"
#include "compat.h"
#include "json.h"
#define ST_GGUF
#include "st.h"
#include "ggml_view.h"
#include "coli_env.h"
#include "quant.h"
#include "matmul_f16.h"   /* matmul_bf16w: a bf16 matrix as is, the bits of matmul on it widened */
#include "hy4_warmstart.h" /* the warm start's plan: the history's hottest experts, the card's and then the RAM's */
#include "hy4_dfly.h"      /* the DFly drafter (COLI_DFLASH): a block of draft tokens from the target's state */
#include "hy4_vision.h"    /* the vision tower (the mmproj): a picture's rows for its tokens */
#define HY4_DFLY_W 8              /* the rows of a verify step a drafter round reads: the drafts and the token before them */
#include "tok.h"
#include "serve_codec.h"
#include "serve_poll.h"
#include "route_trace.h"   /* the routing history (.coli_usage): the expert tier's warm start */
#ifdef COLI_CUDA
#include "backend_cuda.h"
#endif
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
#include "vk_chain.h"
static int g_hy4_vk;    /* COLI_VULKAN=1 and the device opened: the trunk's matrices there (coli_vk_dense) */
static int g_hy4_vkc;   /* the dense chain (hy4_chain.h, COLI_VK_CHAIN): 1 every step, 2 prompts only */
#endif
#if defined(COLI_CUDA) || defined(COLI_VULKAN)
#include "xtier.h"     /* the routed experts on the device: the shared tier, Vulkan's (vk_tier.h) or CUDA's (cu_tier.h) */
#define HY4_XT 1
#endif

#define HY4_MAX_LAYERS 128
#define HY4_MAX_HC 16
#define HY4_MAX_ENGRAM 16
#define HY4_MAX_NGRAM 8
#define HY4_MAX_EHEADS 32
#define HY4_ENGRAM_EPS 1.1920929e-07f
#define HY4_ENGRAM_CACHE_SLOTS 4096

/* ---------------------------------------------------------------- helpers ---- */

static void *xmalloc(size_t n, const char *what) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "[hy4] out of memory (%s: %zu bytes)\n", what, n); exit(1); }
    return p;
}

static void *xcalloc(size_t n, size_t sz, const char *what) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "[hy4] out of memory (%s: %zu x %zu)\n", what, n, sz); exit(1); }
    return p;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}


static double rss_gb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#ifdef __APPLE__
    return (double)ru.ru_maxrss / (1024.0 * 1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#endif
}

static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float siluf(float x) {
    return x / (1.0f + expf(-x));
}

static void rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

/* Interleaved RoPE: rotates adjacent pairs (2*j, 2*j + 1). */
/* The interleaved 3D M-RoPE of Tencent's reference (HYV4FlashRotaryEmbedding.recomposition_frequencies):
 * pair j turns by the height position when j % 3 == 1 and j < 3 * sec[1], by the width position when
 * j % 3 == 2 and j < 3 * sec[2], else by the temporal one. A text token's three positions are equal,
 * and then this is the 1D RoPE (adjacent pairs) bit for bit. */
static void rope_3d(float *x, int rope_dim, const int *p, float theta, const int *sec) {
    int half = rope_dim / 2;
    for (int j = 0; j < half; j++) {
        const int pos = (j % 3 == 1 && j < 3 * sec[1]) ? p[1] : (j % 3 == 2 && j < 3 * sec[2]) ? p[2] : p[0];
        float freq = 1.0f / powf(theta, (float)(2 * j) / (float)rope_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float a = x[2 * j], b = x[2 * j + 1];
        x[2 * j]     = a * c - b * s;
        x[2 * j + 1] = a * s + b * c;
    }
}

/* ---------------------------------------------------------------- config ---- */

typedef struct {
    int vocab, dim, n_layers, first_k_dense;
    int inter, moe_inter;
    int n_heads, swa_n_heads;
    int q_lora, kv_lora, qk_nope, qk_rope, v_dim, qk_dim;
    int sliding_window;
    int swa_pattern[HY4_MAX_LAYERS];
    float rope_theta_sparse, rope_theta_swa;
    float rms_norm_eps;
    int hc_mult;
    float hc_eps, hc_magnitude;
    int image_token_id;   /* a picture's tokens (config image_token_id): the tower's rows, no Engram */
    int mrope[3];         /* the 3D RoPE's sections (rope_parameters' mrope_section, [12, 10, 10]) */
    int64_t engram_pad_token;   /* the raw id that owns no n-gram (config engram_pad_id), -1 for none */
    int n_routed, n_activated, n_shared;
    int routed_latent;
    int norm_topk_prob;
    float routed_scale, swiglu_limit;
    int use_indexer, idx_n_heads, idx_head_dim, idx_topk, idx_kpool, idx_select_tail;
    int max_positions, ctx;
    int bos_id, eos_id;
    int tie_embeddings;
} Cfg;

static double jnum(jval *o, const char *key, double fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_NUM) ? v->num : fallback;
}

static int jbool(jval *o, const char *key, int fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    if (!v) return fallback;
    if (v->t == J_BOOL) return v->boolean != 0;
    if (v->t == J_NUM) return v->num != 0.0;
    return fallback;
}

static void cfg_load(Cfg *c, const char *snap) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[hy4] cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *txt = (char *)xmalloc((size_t)sz + 1, "config.json");
    if ((long)fread(txt, 1, (size_t)sz, f) != sz) { fprintf(stderr, "[hy4] short read on %s\n", path); exit(1); }
    txt[sz] = 0; fclose(f);

    char *arena = NULL;
    jval *root = json_parse(txt, &arena);
    if (!root) { fprintf(stderr, "[hy4] invalid JSON in %s\n", path); exit(1); }
    jval *t = json_get(root, "text_config");
    if (!t) t = root;

    memset(c, 0, sizeof(*c));
    c->vocab           = (int)jnum(t, "vocab_size", 0);
    c->dim             = (int)jnum(t, "hidden_size", 0);
    c->n_layers        = (int)jnum(t, "num_hidden_layers", 0);
    c->first_k_dense   = (int)jnum(t, "first_k_dense_replace", 1);
    c->inter           = (int)jnum(t, "intermediate_size", 0);
    c->moe_inter       = (int)jnum(t, "moe_intermediate_size", 0);
    c->n_heads         = (int)jnum(t, "num_attention_heads", 0);
    c->swa_n_heads     = (int)jnum(t, "swa_num_attention_heads", c->n_heads);
    c->q_lora          = (int)jnum(t, "q_lora_rank", 0);
    c->kv_lora         = (int)jnum(t, "kv_lora_rank", 0);
    c->qk_nope         = (int)jnum(t, "qk_nope_head_dim", 0);
    c->qk_rope         = (int)jnum(t, "qk_rope_head_dim", 0);
    c->v_dim           = (int)jnum(t, "v_head_dim", 0);
    c->qk_dim          = c->qk_nope + c->qk_rope;
    c->sliding_window  = (int)jnum(t, "sliding_window", 512);
    c->rms_norm_eps    = (float)jnum(t, "rms_norm_eps", 1e-5);
    c->hc_mult         = (int)jnum(t, "hc_mult", 4);
    c->hc_eps          = (float)jnum(t, "hc_eps", 1e-6);
    c->hc_magnitude    = (float)jnum(t, "hc_magnitude", 2.0);
    c->engram_pad_token = (int64_t)jnum(t, "engram_pad_id", -1);
    c->n_routed        = (int)jnum(t, "n_routed_experts", 0);
    c->n_activated     = (int)jnum(t, "num_experts_per_tok", 0);
    c->n_shared        = (int)jnum(t, "n_shared_experts", 1);
    c->routed_latent   = (int)jnum(t, "routed_expert_hidden_size", 0);
    c->norm_topk_prob  = jbool(t, "norm_topk_prob", 1);
    c->routed_scale    = (float)jnum(t, "routed_scaling_factor", 1.0);
    c->swiglu_limit    = (float)jnum(t, "swiglu_limit", 10.0);
    c->max_positions   = (int)jnum(t, "max_position_embeddings", 4096);
    c->tie_embeddings  = jbool(t, "tie_word_embeddings", 0);
    c->bos_id          = (int)jnum(t, "bos_token_id", jnum(root, "bos_token_id", 120000));
    c->eos_id          = (int)jnum(t, "eos_token_id", jnum(root, "eos_token_id", 120025));
    c->image_token_id  = (int)jnum(root, "image_token_id", jnum(t, "image_token_id", 120120));
    c->mrope[0] = 12; c->mrope[1] = 10; c->mrope[2] = 10;

    c->rope_theta_sparse = 10000000.0f;
    c->rope_theta_swa    = 10000.0f;
    jval *rp = json_get(t, "rope_parameters");
    if (rp && rp->t == J_OBJ) {
        jval *sp = json_get(rp, "deepseek_sparse_attention");
        if (!sp) sp = json_get(rp, "sparse_attention");
        jval *sw = json_get(rp, "sliding_attention");
        if (sp) c->rope_theta_sparse = (float)jnum(sp, "rope_theta", c->rope_theta_sparse);
        if (sw) c->rope_theta_swa    = (float)jnum(sw, "rope_theta", c->rope_theta_swa);
        jval *ms = json_get(sp ? sp : sw, "mrope_section");
        if (ms && ms->t == J_ARR && ms->len == 3)
            for (int i = 0; i < 3; i++) c->mrope[i] = (int)ms->kids[i]->num;
    }

    /* before the loops below: they fill swa_pattern[HY4_MAX_LAYERS] up to n_layers */
    if (c->n_layers < 1 || c->n_layers > HY4_MAX_LAYERS || c->dim < 1 || c->vocab < 1 ||
        c->hc_mult < 1 || c->hc_mult > HY4_MAX_HC) {
        fprintf(stderr, "[hy4] invalid model geometry (layers=%d dim=%d vocab=%d hc=%d)\n",
                c->n_layers, c->dim, c->vocab, c->hc_mult);
        exit(1);
    }
    jval *sp_arr = json_get(t, "swa_pattern");
    jval *lt_arr = json_get(t, "layer_types");
    if (sp_arr && sp_arr->t == J_ARR) {
        for (int i = 0; i < c->n_layers && i < sp_arr->len; i++)
            c->swa_pattern[i] = (int)sp_arr->kids[i]->num != 0;
    } else if (lt_arr && lt_arr->t == J_ARR) {
        for (int i = 0; i < c->n_layers && i < lt_arr->len; i++)
            c->swa_pattern[i] = (lt_arr->kids[i]->t == J_STR && strcmp(lt_arr->kids[i]->str, "sliding_attention") == 0);
    }

    int use_dsa = jbool(t, "use_dsa", 0);
    int use_ci  = jbool(t, "use_compressed_indexer", 0);
    c->idx_topk        = (int)jnum(t, "index_topk", 0);
    c->idx_n_heads     = (int)jnum(t, "index_n_heads", jnum(t, "compressed_indexer_num_attention_heads", 16));
    c->idx_head_dim    = (int)jnum(t, "index_head_dim", jnum(t, "compressed_indexer_head_dim", 128));
    c->idx_kpool       = (int)jnum(t, "compressed_indexer_compress_ratio", 4);
    c->idx_select_tail = jbool(t, "compressed_indexer_select_tail", 1);
    c->use_indexer     = (use_dsa && use_ci && c->idx_topk > 0 && c->idx_kpool >= 2);

    free(arena);
    free(txt);
}

/* ------------------------------------------------------- unified matrices ---- */

typedef enum { MAT_NONE = 0, MAT_F32 = 1, MAT_I4G = 2, MAT_GGML = 3, MAT_BF16 = 4 } MatKind;

typedef struct {
    MatKind kind;
    int rows, cols;
    float *f32;
    uint16_t *bf;       /* MAT_BF16: the file's bf16 as it is (half the bytes of f32, the same values) */
    uint8_t *q4;
    float *qs;
    int gs;
    ColiTensorView gg;
    void *gg_buf;
    size_t nbytes;
#ifdef COLI_CUDA
    ColiCudaTensor *cu;
#endif
#ifdef COLI_VULKAN
    ColiVkTensor *vk;   /* its copy on the Vulkan device, made at its first product there */
    int vk_try;         /* a trunk matrix: its products on the Vulkan device (coli_vk_dense) */
#endif
} Mat;

#ifdef COLI_CUDA
static int g_hy4_cu_dev = 0;

static int mat_cu_params(const Mat *m, int *fmt_out, const void **w_out, const float **s_out, int *gs_out) {
    if (!m || m->rows < 1 || m->cols < 1) return 0;
    if (m->kind == MAT_F32) {
        *fmt_out = 0; *w_out = m->f32; *s_out = NULL; *gs_out = 0;
        return 1;
    }
    if (m->kind == MAT_BF16) {   /* the backend's bf16 (fmt 9): two bytes a weight on the card too */
        *fmt_out = 9; *w_out = m->bf; *s_out = NULL; *gs_out = 0;
        return 1;
    }
    if (m->kind == MAT_I4G) {
        *fmt_out = (m->gs > 0) ? 4 : 2;
        *w_out = m->q4; *s_out = m->qs; *gs_out = m->gs;
        return 1;
    }
    if (m->kind == MAT_GGML) {
        int gtype = coli_ggml_view_type(&m->gg);
        int fmt = 100 + gtype;
        int blk = coli_cuda_block_elems(fmt);
        if (blk > 0 && m->cols >= 32 && (m->cols % 32) == 0 && (m->cols % blk) == 0) {
            *fmt_out = fmt; *w_out = m->gg.data; *s_out = NULL; *gs_out = 0;
            return 1;
        }
    }
    return 0;
}
#endif

static void mat_free(Mat *m) {
    if (!m) return;
#ifdef COLI_CUDA
    if (m->cu) { coli_cuda_tensor_free(m->cu); m->cu = NULL; }
#endif
#ifdef COLI_VULKAN
    if (m->vk) { coli_vk_tensor_free(m->vk); m->vk = NULL; }
#endif
    free(m->f32);
    free(m->bf);
    free(m->q4);
    free(m->qs);
    free(m->gg_buf);
    memset(m, 0, sizeof(*m));
}

static int mat_load(shards *S, const char *name, Mat *m, int required) {
    memset(m, 0, sizeof(*m));
    st_tensor *t = st_find(S, name);
    if (!t) {
        if (required) { fprintf(stderr, "[hy4] missing required tensor: %s\n", name); exit(1); }
        return 0;
    }
    int rows = 1, cols = 1;
    if (t->rank == 1) { rows = 1; cols = (int)t->shape[0]; }
    else if (t->rank == 2) { rows = (int)t->shape[0]; cols = (int)t->shape[1]; }
    else if (t->rank == 3) { rows = (int)(t->shape[0] * t->shape[1]); cols = (int)t->shape[2]; }
    else { fprintf(stderr, "[hy4] unsupported rank %d for %s\n", t->rank, name); exit(1); }

    /* Check for native Colibri int4g64 (U8 + .qs sidecar) */
    char qs_name[512];
    snprintf(qs_name, sizeof(qs_name), "%s.qs", name);
    st_tensor *qs_t = (t->dtype == 3 /* U8 */) ? st_find(S, qs_name) : NULL;
    if (qs_t) {
        int real_cols = cols * 2;
        m->kind = MAT_I4G;
        m->rows = rows;
        m->cols = real_cols;
        m->q4 = (uint8_t *)xmalloc((size_t)t->nbytes, name);
        st_read_raw(S, name, m->q4, 0);
        m->qs = (float *)xmalloc((size_t)qs_t->numel * sizeof(float), qs_name);
        st_read_f32(S, qs_name, m->qs, 0);
        int ng = (int)(qs_t->numel / rows);
        m->gs = (ng > 1) ? ((real_cols + ng - 1) / ng) : 0;
        m->nbytes = (size_t)t->nbytes + (size_t)qs_t->numel * sizeof(float);
        return 1;
    }

    /* Check for GGUF block-quantized tensor (Q4_K, Q3_K, IQ2_XXS, NVFP4, MXFP4, Q8_0, ...) */
    if (st_is_ggml(t->dtype)) {
        int gtype = st_ggml_type(t->dtype);
        if (gtype < 0 || gtype >= GQ_TYPE_MAX || !GQ_TYPES[gtype].supported) {
            fprintf(stderr, "[hy4] unsupported ggml quant type %d for %s\n", gtype, name);
            exit(1);
        }
        m->kind = MAT_GGML;
        m->rows = rows;
        m->cols = cols;
        m->gg_buf = xmalloc((size_t)t->nbytes, name);
        st_read_raw(S, name, m->gg_buf, 0);
        m->gg.data = m->gg_buf;
        m->gg.format = COLI_TENSOR_GGML;
        m->gg.rows = rows;
        m->gg.columns = cols;
        m->gg.block_columns = (uint32_t)gtype;
        m->nbytes = (size_t)t->nbytes;
        return 1;
    }

    /* BF16 kept as it is: matmul_bf16w gives matmul's bits on it widened, for half the bytes in
     * RAM, on the card and read each token */
    if (t->dtype == 0) {
        m->kind = MAT_BF16;
        m->rows = rows;
        m->cols = cols;
        m->bf = (uint16_t *)xmalloc((size_t)t->numel * sizeof(uint16_t), name);
        st_read_raw_cap(S, name, m->bf, (int64_t)t->numel * (int64_t)sizeof(uint16_t), 0);
        m->nbytes = (size_t)t->numel * sizeof(uint16_t);
        return 1;
    }

    /* Dense float (F32 / F16) -> F32 */
    m->kind = MAT_F32;
    m->rows = rows;
    m->cols = cols;
    m->f32 = (float *)xmalloc((size_t)t->numel * sizeof(float), name);
    st_read_f32(S, name, m->f32, 0);
    m->nbytes = (size_t)t->numel * sizeof(float);
    return 1;
}

static float *load_vec_f32(shards *S, const char *name, int64_t expected, int required) {
    st_tensor *t = st_find(S, name);
    if (!t) {
        if (required) { fprintf(stderr, "[hy4] missing required tensor: %s\n", name); exit(1); }
        return NULL;
    }
    if (expected > 0 && t->numel != expected) {
        fprintf(stderr, "[hy4] tensor %s has %lld elems, expected %lld\n",
                name, (long long)t->numel, (long long)expected);
        exit(1);
    }
    float *out = (float *)xmalloc((size_t)t->numel * sizeof(float), name);
    st_read_f32(S, name, out, 0);
    return out;
}

#ifdef COLI_VULKAN
/* w's form for the Vulkan device (coli_vk_matmul's fmt: 10 f32, 11 bf16, 2 and 4 colibri's int4, 100 + a GGUF
 * block type it decodes); 0 when it has none */
static int mat_vk_params(const Mat *m, int *fmt_out, const void **w_out, const float **s_out, int *gs_out) {
    *s_out = NULL; *gs_out = 0;
    switch (m->kind) {
    case MAT_F32:  *fmt_out = 10; *w_out = m->f32; return 1;
    case MAT_BF16: *fmt_out = 11; *w_out = m->bf; return !(m->cols & 1);
    case MAT_I4G:  *fmt_out = m->gs > 0 ? 4 : 2; *w_out = m->q4; *s_out = m->qs; *gs_out = m->gs; return 1;
    case MAT_GGML: {
        const int fmt = 100 + coli_ggml_view_type(&m->gg), blk = coli_vk_block_elems(fmt);
        *fmt_out = fmt; *w_out = m->gg.data;
        return blk > 0 && m->cols % blk == 0;
    }
    default: return 0;
    }
}
#endif

/* y[S, rows] = x[S, cols] @ W^T */
static void mat_mul(float *y, const Mat *w, const float *x, int S) {
#ifdef COLI_VULKAN
    if (w->vk_try && g_hy4_vk) {   /* a trunk matrix: the device's, uploaded at its first product */
        int fmt = 0, gs = 0;
        const void *wp = NULL;
        const float *sp = NULL;
        Mat *mw = (Mat *)w;
        if (mat_vk_params(w, &fmt, &wp, &sp, &gs) && coli_vk_matmul(&mw->vk, y, x, wp, sp, fmt, S, w->cols, w->rows, gs)) return;
        if (!mw->vk) mw->vk_try = 0;   /* the device refused it: the CPU's from now on */
    }
#endif
#ifdef COLI_CUDA
    if (w->cu) {
        int fmt = 0, gs = 0;
        const void *wp = NULL;
        const float *sp = NULL;
        if (mat_cu_params(w, &fmt, &wp, &sp, &gs)) {
            ColiCudaTensor *t = w->cu;
            if (coli_cuda_matmul(&t, y, x, wp, sp, fmt, S, w->cols, w->rows, g_hy4_cu_dev, gs))
                return;
        }
    }
#endif
    if (w->kind == MAT_F32) {
        matmul(y, x, w->f32, S, w->cols, w->rows);
    } else if (w->kind == MAT_BF16) {
        matmul_bf16w(y, x, w->bf, S, w->cols, w->rows);
    } else if (w->kind == MAT_I4G) {
        if (w->gs > 0) matmul_i4_grouped(y, x, w->q4, w->qs, S, w->cols, w->rows, w->gs);
        else           matmul_i4(y, x, w->q4, w->qs, S, w->cols, w->rows);
    } else if (w->kind == MAT_GGML) {
        if (coli_ggml_matmul(y, &w->gg, x, S) != 0) {
            fprintf(stderr, "[hy4] coli_ggml_matmul failed (type=%d rows=%d cols=%d)\n",
                    coli_ggml_view_type(&w->gg), w->rows, w->cols);
            exit(1);
        }
    } else {
        fprintf(stderr, "[hy4] mat_mul on uninitialized matrix\n");
        exit(1);
    }
}

/* Dequantize a single row `r` of Mat `w` into `out[cols]`. */
static void mat_get_row(float *out, const Mat *w, int r) {
    if (w->kind == MAT_F32) {
        memcpy(out, w->f32 + (size_t)r * (size_t)w->cols, (size_t)w->cols * sizeof(float));
    } else if (w->kind == MAT_BF16) {
        const uint16_t *b = w->bf + (size_t)r * (size_t)w->cols;
        for (int c = 0; c < w->cols; c++) out[c] = bf16w_to_f32(b[c]);
    } else if (w->kind == MAT_I4G) {
        int rb = (w->cols + 1) / 2;
        const uint8_t *qrow = w->q4 + (size_t)r * (size_t)rb;
        int ng = w->gs > 0 ? ((w->cols + w->gs - 1) / w->gs) : 1;
        const float *srow = w->qs + (size_t)r * (size_t)ng;
        for (int c = 0; c < w->cols; c++) {
            uint8_t b = qrow[c >> 1];
            int q = ((c & 1) ? (b >> 4) : (b & 0xF)) - 8;
            float sc = w->gs > 0 ? srow[c / w->gs] : srow[0];
            out[c] = (float)q * sc;
        }
    } else if (w->kind == MAT_GGML) {
        int gtype = coli_ggml_view_type(&w->gg);
        int64_t rb = gq_row_bytes(gtype, w->cols);
        gq_dequant_row(gtype, (const uint8_t *)w->gg.data + (size_t)r * (size_t)rb, out, w->cols);
    }
}

/* Row r of a BF16 GGUF matrix as stored, or NULL when w is not one: the absorbed attention
 * reads wk_b and wv_b in place instead of converting every row of every head each token. */
static const uint16_t *mat_bf16_row(const Mat *w, int r) {
    if (w->kind == MAT_BF16) return w->bf + (size_t)r * (size_t)w->cols;
    if (w->kind != MAT_GGML || coli_ggml_view_type(&w->gg) != GQ_BF16) return NULL;
    return (const uint16_t *)w->gg.data + (size_t)r * (size_t)w->cols;
}

/* sum w[i] * x[i] over n BF16 weights: the bits shifted into an f32, eight at a time. */
static inline float dot_bf16(const uint16_t *w, const float *x, int n) {
    int i = 0;
    float a = 0.0f;
#ifdef __AVX2__
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256i b = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16);
        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(b), _mm256_loadu_ps(x + i), acc);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    a = _mm_cvtss_f32(h);
#endif
    for (; i < n; i++) {
        uint32_t u = (uint32_t)w[i] << 16;
        float f; memcpy(&f, &u, sizeof f);
        a += f * x[i];
    }
    return a;
}

/* ----------------------------------------------------- LRU expert cache ---- */

typedef struct {
    int layer, expert;
    uint64_t tick;
    int pin;            /* the tier is reading it (a streamed expert): not a victim until released */
    Mat gate, up, down;
    int locked;         /* g_hy4_pin: its three matrices page-locked (the device copies them at the bus's rate) */
    int tref;           /* the tier's uploader reads its bytes in place (hy4_tier_note): not a victim until it is done */
    int arena;          /* its three matrices in the warm start's one block (hy4_warm_ram): neither freed nor unlocked alone */
} ExpSlot;

typedef struct {
    ExpSlot *slots;
    int cap;
    uint64_t clock;
    uint64_t hits, misses, bytes_read;
    int *where;          /* the slot of (layer, expert) at layer * n_routed + expert, -1 when none */
    int n_layers, n_routed;
} ExpCache;

/* The CUDA chain's routed experts in the frame copy a share of the experts the card lacks from the RAM cache
 * (hy4_cuchain.h, hy4u_dm_share): each slot's matrices page-locked where they were read, for the copy engine's rate.
 * Set before the RAM cache fills; COLI_HY4_MISS_GPU_SHARE=0 keeps it off. Locking and unlocking wait for the device
 * to be idle, and a decode step's device waits for the host: while g_hy4_busy (the chain's frames in flight) a fill
 * leaves its new slot unlocked and the matrices it replaces locked aside, and hy4_pin_settle does both after the
 * step. */
static int g_hy4_pin __attribute__((unused)), g_hy4_busy __attribute__((unused));
/* the routed experts of a CUDA chain's step in its frames (COLI_CUDA_CHAIN_MOE): 0 every layer the host's step. A Radeon
 * under Windows takes the host's step unless COLI_CUDA_CHAIN_MOE=1: a kernel that spins on the host's word past the
 * driver's 2 s (a cold step's experts read from the drive) has the card reset (an RX 6700 XT, the first decode step) */
static int __attribute__((unused)) hy4_chain_moe_on(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_MOE");
#if defined(_WIN32) && defined(COLI_HIP_DLL)
    return e && *e == '1';
#else
    return !(e && *e == '0');
#endif
}
#ifdef COLI_CUDA
typedef struct { Mat w[3]; } Hy4Aside;
static Hy4Aside *g_hy4_aside;
static ExpSlot **g_hy4_later;
static int g_hy4_naside, g_hy4_nlater, g_hy4_caside, g_hy4_clater;
#endif
static void hy4_slot_lock(ExpSlot *sl) {
#ifdef COLI_CUDA
    Mat *w[3] = {&sl->gate, &sl->up, &sl->down};
    for (int i = 0; i < 3; i++)
        if (w[i]->kind != MAT_GGML || !w[i]->gg_buf || !coli_cuda_host_register(w[i]->gg_buf, w[i]->nbytes)) {
            for (int j = 0; j < i; j++) coli_cuda_host_unregister(w[j]->gg_buf);
            return;
        }
    sl->locked = 1;
#else
    (void)sl;
#endif
}
static void hy4_slot_pin(ExpSlot *sl) {
#ifdef COLI_CUDA
    if (!g_hy4_pin) return;
    if (!g_hy4_busy) { hy4_slot_lock(sl); return; }
    #pragma omp critical(hy4_pin)
    {
        if (g_hy4_nlater == g_hy4_clater) {
            ExpSlot **n = (ExpSlot **)realloc(g_hy4_later, (size_t)(g_hy4_clater ? 2 * g_hy4_clater : 64) * sizeof *n);
            if (n) { g_hy4_later = n; g_hy4_clater = g_hy4_clater ? 2 * g_hy4_clater : 64; }
        }
        if (g_hy4_nlater < g_hy4_clater) g_hy4_later[g_hy4_nlater++] = sl;   /* else the slot stays unlocked: the CPU's */
    }
#else
    (void)sl;
#endif
}
/* the slot's matrices freed (unlocked first), or set aside locked while the device runs: the slot's Mats emptied */
static void hy4_slot_release(ExpSlot *sl) {
    if (sl->arena) {   /* the block's bytes stay where they are (hy4_arena_free at the end) */
        sl->gate.gg_buf = sl->up.gg_buf = sl->down.gg_buf = NULL;
        mat_free(&sl->gate); mat_free(&sl->up); mat_free(&sl->down);
        sl->arena = sl->locked = 0;
        return;
    }
#ifdef COLI_CUDA
    if (sl->locked && g_hy4_busy) {
        int put = 0;
        #pragma omp critical(hy4_pin)
        {
            if (g_hy4_naside == g_hy4_caside) {
                Hy4Aside *n = (Hy4Aside *)realloc(g_hy4_aside, (size_t)(g_hy4_caside ? 2 * g_hy4_caside : 64) * sizeof *n);
                if (n) { g_hy4_aside = n; g_hy4_caside = g_hy4_caside ? 2 * g_hy4_caside : 64; }
            }
            if (g_hy4_naside < g_hy4_caside) {
                Hy4Aside *a = &g_hy4_aside[g_hy4_naside++];
                a->w[0] = sl->gate; a->w[1] = sl->up; a->w[2] = sl->down;
                put = 1;
            }
        }
        if (!put) { fprintf(stderr, "[hy4] out of memory setting a locked expert aside\n"); exit(1); }
        memset(&sl->gate, 0, sizeof sl->gate); memset(&sl->up, 0, sizeof sl->up); memset(&sl->down, 0, sizeof sl->down);
        sl->locked = 0;
        return;
    }
    if (sl->locked) {
        coli_cuda_host_unregister(sl->gate.gg_buf); coli_cuda_host_unregister(sl->up.gg_buf); coli_cuda_host_unregister(sl->down.gg_buf);
    }
#endif
    sl->locked = 0;
    mat_free(&sl->gate); mat_free(&sl->up); mat_free(&sl->down);
}
/* after a step, the device idle: the matrices set aside unlocked and freed, the slots filled meanwhile locked */
static void hy4_pin_settle(void) {
#ifdef COLI_CUDA
    for (int i = 0; i < g_hy4_naside; i++)
        for (int k = 0; k < 3; k++) { coli_cuda_host_unregister(g_hy4_aside[i].w[k].gg_buf); mat_free(&g_hy4_aside[i].w[k]); }
    g_hy4_naside = 0;
    for (int i = 0; i < g_hy4_nlater; i++) {
        ExpSlot *sl = g_hy4_later[i];
        if (!sl->locked && sl->layer >= 0) hy4_slot_lock(sl);
    }
    g_hy4_nlater = 0;
#endif
}

static void ecache_init(ExpCache *ec, int cap, int n_layers, int n_routed) {
    ec->cap = cap < 1 ? 1 : cap;
    ec->slots = (ExpSlot *)xcalloc((size_t)ec->cap, sizeof(ExpSlot), "ExpCache");
    for (int i = 0; i < ec->cap; i++) { ec->slots[i].layer = -1; ec->slots[i].expert = -1; }
    ec->clock = 0; ec->hits = 0; ec->misses = 0; ec->bytes_read = 0;
    ec->n_layers = n_layers > 0 ? n_layers : 1; ec->n_routed = n_routed > 0 ? n_routed : 1;
    ec->where = (int *)xmalloc((size_t)ec->n_layers * (size_t)ec->n_routed * sizeof(int), "ExpCache index");
    for (size_t i = 0; i < (size_t)ec->n_layers * (size_t)ec->n_routed; i++) ec->where[i] = -1;
}

static int *ecache_key(ExpCache *ec, int layer, int expert) {
    if (layer < 0 || layer >= ec->n_layers || expert < 0 || expert >= ec->n_routed) return NULL;
    return &ec->where[(size_t)layer * (size_t)ec->n_routed + (size_t)expert];
}

/* The warm start's one block for every expert of the RAM cache when the cache holds them all (hy4_warm_ram): the
 * file's matrices copied in, page-locked for the device in spans of about 512 MB cut between experts, a few dozen
 * locks where there were three an expert (those took 12 of the 18 s of the start on Hy4.1 ISTA's 21k experts). */
static char *g_hy4_arena;
static double g_hy4_arena_s[2];   /* the block's read and its locks, seconds */
static void **g_hy4_span;
static int g_hy4_nspan;
static void hy4_arena_free(void) {
#ifdef COLI_CUDA
    for (int i = 0; i < g_hy4_nspan; i++) coli_cuda_host_unregister(g_hy4_span[i]);
#endif
    free(g_hy4_span); g_hy4_span = NULL; g_hy4_nspan = 0;
    free(g_hy4_arena); g_hy4_arena = NULL;
}
static void ecache_free(ExpCache *ec) {
    if (!ec || !ec->slots) return;
    for (int i = 0; i < ec->cap; i++) {
        hy4_slot_release(&ec->slots[i]);
    }
    hy4_arena_free();
    free(ec->slots);
    free(ec->where);
    memset(ec, 0, sizeof(*ec));
}

/* A slot's three matrices from the file: the slot is the caller's alone (a parallel fill). */
static void ecache_fill(ExpSlot *sl, shards *S, int layer, int expert) {
    char nm[256];
    hy4_slot_release(sl);
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.gate_proj.weight", layer, expert);
    mat_load(S, nm, &sl->gate, 1);
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.up_proj.weight", layer, expert);
    mat_load(S, nm, &sl->up, 1);
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.down_proj.weight", layer, expert);
    mat_load(S, nm, &sl->down, 1);
    hy4_slot_pin(sl);
}

/* The least recently used slot no lookup of this step has touched (tick < clock), -1 when
 * every slot was. */
static int ecache_victim(const ExpCache *ec) {
    int victim = -1;
    uint64_t best = UINT64_MAX;
    for (int i = 0; i < ec->cap; i++) {
        if (ec->slots[i].layer < 0) return i;
        if (ec->slots[i].pin || __atomic_load_n(&ec->slots[i].tref, __ATOMIC_ACQUIRE)) continue;
        if (ec->slots[i].tick < ec->clock && ec->slots[i].tick < best) { best = ec->slots[i].tick; victim = i; }
    }
    return victim;
}

/* Bookkeeping for one slot taking (layer, expert): the index moves, the read is the caller's. */
static ExpSlot *ecache_claim(ExpCache *ec, int slot, int layer, int expert) {
    ExpSlot *sl = &ec->slots[slot];
    int *old = ecache_key(ec, sl->layer, sl->expert);
    if (old && *old == slot) *old = -1;
    int *key = ecache_key(ec, layer, expert);
    if (key) *key = slot;
    sl->layer = layer; sl->expert = expert; sl->tick = ec->clock;
    ec->misses++;
    return sl;
}

static ExpSlot *ecache_get(ExpCache *ec, shards *S, int layer, int expert) {
    ec->clock++;
    int *key = ecache_key(ec, layer, expert);
    if (key && *key >= 0) {
        ExpSlot *sl = &ec->slots[*key];
        sl->tick = ec->clock;
        ec->hits++;
        return sl;
    }
    int victim = ecache_victim(ec);
    if (victim < 0) victim = 0;
    ExpSlot *sl = ecache_claim(ec, victim, layer, expert);
    ecache_fill(sl, S, layer, expert);
    ec->bytes_read += sl->gate.nbytes + sl->up.nbytes + sl->down.nbytes;
    return sl;
}

/* The RAM slot holding (layer, expert), or NULL; loads nothing. */
static ExpSlot *ecache_find(ExpCache *ec, int layer, int expert) {
    int *key = ecache_key(ec, layer, expert);
    return key && *key >= 0 ? &ec->slots[*key] : NULL;
}

/* The experts a layer step computes on the CPU, read before it computes: the bookkeeping
 * one at a time (hits marked as this step's, a victim for each miss that no expert of this
 * step holds), then the misses' reads in parallel, each into its own slot. A miss read
 * alone waited for the drive once per expert; together they overlap. */
static void ecache_prefetch(ExpCache *ec, shards *S, int layer, const int *experts, int n) {
    ec->clock++;
    int miss_slot[64], miss_exp[64], nm = 0;
    for (int i = 0; i < n; i++) {
        int *key = ecache_key(ec, layer, experts[i]);
        if (key && *key >= 0) { ec->slots[*key].tick = ec->clock; continue; }
        int dup = 0;
        for (int j = 0; j < nm; j++) dup |= miss_exp[j] == experts[i];
        if (dup || nm == 64) continue;
        int victim = ecache_victim(ec);
        if (victim < 0) break;                      /* every slot is this step's: ecache_get reads it */
        ecache_claim(ec, victim, layer, experts[i]);
        miss_slot[nm] = victim; miss_exp[nm] = experts[i]; nm++;
    }
    #pragma omp parallel for schedule(dynamic, 1) if (nm > 1)
    for (int j = 0; j < nm; j++) ecache_fill(&ec->slots[miss_slot[j]], S, layer, miss_exp[j]);
    for (int j = 0; j < nm; j++) {
        const ExpSlot *sl = &ec->slots[miss_slot[j]];
        ec->bytes_read += sl->gate.nbytes + sl->up.nbytes + sl->down.nbytes;
    }
}

#ifdef HY4_XT
/* The tier's form of layer l's routed experts as the RAM cache holds them (mat_load): a GGUF
 * block type as the file has it, colibri's int4 (v+8 pairs, f32 per row or group), else f32.
 * 0 when the tier has no such form. */
static int hy4_tier_form(shards *S, int l, const char *proj, VktFmt *f) {
    char nm[256], qn[280];
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.0.%s.weight", l, proj);
    st_tensor *t = st_find(S, nm);
    if (!t) return 0;
    f->gs = 0;
    if (st_is_ggml(t->dtype)) {
        const int g = st_ggml_type(t->dtype);
        if (g < 0 || g >= 43) return 0;
        f->kind = (VktSrc)(VKT_SRC_GGML + g);
        return 1;
    }
    snprintf(qn, sizeof(qn), "%s.qs", nm);
    st_tensor *q = t->dtype == 3 ? st_find(S, qn) : NULL;
    if (q) {
        const int64_t rows = t->rank == 2 ? t->shape[0] : 1, cols = (t->rank == 2 ? t->shape[1] : t->shape[0]) * 2;
        const int64_t ng = q->numel / (rows > 0 ? rows : 1);
        f->gs = ng > 1 ? (int)((cols + ng - 1) / ng) : 0;
        f->kind = f->gs ? VKT_SRC_I4U_PAIRS_GS : VKT_SRC_I4U_PAIRS_ROW;
        return 1;
    }
    f->kind = VKT_SRC_F32;
    return 1;
}

/* An expert in the RAM cache as the tier reads it (the form hy4_tier_form names) */
static const void *hy4_mat_codes(const Mat *w) { return w->kind == MAT_GGML ? w->gg.data : w->kind == MAT_I4G ? (const void *)w->q4 : w->kind == MAT_BF16 ? (const void *)w->bf : (const void *)w->f32; }
static VktExpertSrc hy4_tier_src(const ExpSlot *ex) {
    VktExpertSrc v = {hy4_mat_codes(&ex->gate), hy4_mat_codes(&ex->up), hy4_mat_codes(&ex->down),
                      ex->gate.kind == MAT_I4G ? ex->gate.qs : NULL, ex->up.kind == MAT_I4G ? ex->up.qs : NULL,
                      ex->down.kind == MAT_I4G ? ex->down.qs : NULL};
    return v;
}
static void hy4_tier_unref(void *p) { __atomic_fetch_sub(&((ExpSlot *)p)->tref, 1, __ATOMIC_RELEASE); }
/* An expert in the RAM cache offered to the tier: its bytes read where they are, the slot held until they are up, as
 * the CUDA engines of GGUF files upload their experts from page-locked RAM: no staging copy of the tier's, and from a
 * locked slot (g_hy4_pin) straight to the device by the copy engine; every copy in RAM took the memory bandwidth the
 * CPU's experts computed beside it need. COLI_HY4_NOTE_REF=0: the tier's copy first, as before. */
static void hy4_tier_note(int layer, int eid, ExpSlot *ex) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_HY4_NOTE_REF"); on = !(e && *e == '0'); }
    VktExpertSrc vs = hy4_tier_src(ex);
    if (on) {
        __atomic_fetch_add(&ex->tref, 1, __ATOMIC_ACQ_REL);
        if (!XT(note_ref)(layer, eid, &vs, hy4_tier_unref, ex)) hy4_tier_unref(ex);
    } else XT(note)(layer, eid, &vs);
}
#endif

/* --------------------------------------------------------- streamed Engram --- */

typedef struct {
    int64_t row_id;
    float *vals;
} EngramCacheEntry;

typedef struct {
    int active;
    int n_modules;
    int layer_ids[HY4_MAX_ENGRAM];
    int max_ngram, n_heads, head_dim, n_cols;
    int64_t pad_id;
    int64_t *token_map;
    int token_map_len;
    uint64_t mult[HY4_MAX_ENGRAM][HY4_MAX_NGRAM];
    uint32_t primes[HY4_MAX_ENGRAM][HY4_MAX_EHEADS];
    uint32_t offsets[HY4_MAX_ENGRAM][HY4_MAX_EHEADS];
    /* Streamed table handle (never loaded whole into RAM) */
    st_tensor *table;
    int table_gtype;
    int64_t row_bytes;
    uint8_t *row_raw;
    EngramCacheEntry cache[HY4_ENGRAM_CACHE_SLOTS];
    uint64_t cache_hits, cache_misses;
} Engram;

static int engram_module_of(const Engram *eg, int layer) {
    if (!eg->active) return -1;
    for (int e = 0; e < eg->n_modules; e++)
        if (eg->layer_ids[e] == layer) return e;
    return -1;
}

static void engram_load(Engram *eg, shards *S, const char *snap) {
    memset(eg, 0, sizeof(*eg));
    char path[4096];
    snprintf(path, sizeof(path), "%s/hy4_engram.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *txt = (char *)xmalloc((size_t)sz + 1, "hy4_engram.json");
    if ((long)fread(txt, 1, (size_t)sz, f) != sz) { fprintf(stderr, "[hy4] short read on %s\n", path); exit(1); }
    txt[sz] = 0; fclose(f);

    char *arena = NULL;
    jval *root = json_parse(txt, &arena);
    if (!root) { fprintf(stderr, "[hy4] invalid JSON in %s\n", path); exit(1); }

    eg->max_ngram = (int)jnum(root, "max_ngram_size", 3);
    eg->n_heads   = (int)jnum(root, "n_heads", 8);
    eg->head_dim  = (int)jnum(root, "head_dim", 96);
    eg->n_cols    = (eg->max_ngram - 1) * eg->n_heads;
    eg->pad_id    = (int64_t)jnum(root, "pad_id", 0);
    /* SEC: hy4_engram.json is written from the GGUF's metadata, so every size below
     * bounds a fixed array or a modulo: checked before anything is read into them. */
    if (eg->max_ngram < 2 || eg->max_ngram > HY4_MAX_NGRAM || eg->n_heads < 1 ||
        eg->n_cols > HY4_MAX_EHEADS || eg->head_dim < 1 || eg->pad_id < 0) {
        fprintf(stderr, "[hy4] hy4_engram.json: max_ngram_size %d, n_heads %d, head_dim %d, pad_id %lld "
                        "are outside what this engine holds\n", eg->max_ngram, eg->n_heads, eg->head_dim,
                (long long)eg->pad_id);
        exit(1);
    }

    jval *lids = json_get(root, "layer_ids");
    if (!lids || lids->t != J_ARR || lids->len < 1 || lids->len > HY4_MAX_ENGRAM) {
        free(arena); free(txt); return;
    }
    eg->n_modules = lids->len;
    for (int e = 0; e < eg->n_modules; e++) eg->layer_ids[e] = (int)lids->kids[e]->num;

    jval *tmap = json_get(root, "token_map");
    if (tmap && tmap->t == J_ARR) {
        eg->token_map_len = tmap->len;
        eg->token_map = (int64_t *)xmalloc((size_t)tmap->len * sizeof(int64_t), "engram token_map");
        for (int i = 0; i < tmap->len; i++) eg->token_map[i] = (int64_t)tmap->kids[i]->num;
    }

    jval *pm = json_get(root, "primes");
    jval *of = json_get(root, "offsets");
    jval *mu = json_get(root, "multipliers");
    if (!pm || !of || !mu || pm->t != J_ARR || of->t != J_ARR || mu->t != J_ARR ||
        pm->len < eg->n_modules || of->len < eg->n_modules || mu->len < eg->n_modules) {
        fprintf(stderr, "[hy4] hy4_engram.json: primes, offsets and multipliers must list all %d modules\n",
                eg->n_modules);
        exit(1);
    }
    for (int i = 0; i < eg->token_map_len; i++)
        if (eg->token_map[i] < 0) { fprintf(stderr, "[hy4] hy4_engram.json: token_map[%d] is negative\n", i); exit(1); }
    for (int e = 0; e < eg->n_modules; e++) {
        int col = 0;
        jval *pe = pm->kids[e], *oe = of->kids[e], *me = mu->kids[e];
        int ok = pe->t == J_ARR && pe->len == eg->max_ngram - 1 && oe->t == J_ARR && oe->len == eg->n_cols &&
                 me->t == J_ARR && me->len == eg->max_ngram;
        for (int o = 0; ok && o < pe->len; o++) {
            jval *pg = pe->kids[o];
            ok = pg->t == J_ARR && pg->len == eg->n_heads;
            for (int h = 0; ok && h < pg->len; h++) {
                ok = pg->kids[h]->num >= 2 && pg->kids[h]->num <= 4294967295.0;
                if (ok) eg->primes[e][col++] = (uint32_t)pg->kids[h]->num;
            }
        }
        for (int c = 0; ok && c < oe->len; c++) {
            ok = oe->kids[c]->num >= 0 && oe->kids[c]->num <= 4294967295.0;
            if (ok) eg->offsets[e][c] = (uint32_t)oe->kids[c]->num;
        }
        if (!ok) {
            fprintf(stderr, "[hy4] hy4_engram.json: module %d's primes, offsets or multipliers do not match "
                            "%d orders of %d heads\n", e, eg->max_ngram - 1, eg->n_heads);
            exit(1);
        }
        for (int k = 0; k < me->len; k++) {
            if (me->kids[k]->t == J_STR)
                eg->mult[e][k] = strtoull(me->kids[k]->str, NULL, 10);
            else
                eg->mult[e][k] = (uint64_t)me->kids[k]->num;
        }
    }

    eg->table = st_find(S, "engram.embed.weight");
    if (!eg->table) {
        fprintf(stderr, "[hy4] hy4_engram.json present but engram.embed.weight missing\n");
        exit(1);
    }
    eg->table_gtype = st_ggml_type_any(eg->table->dtype);
    if (eg->table_gtype < 0) {
        fprintf(stderr, "[hy4] unsupported engram.embed.weight dtype %d\n", eg->table->dtype);
        exit(1);
    }
    eg->row_bytes = gq_row_bytes(eg->table_gtype, eg->head_dim);
    if (eg->row_bytes <= 0) {
        fprintf(stderr, "[hy4] invalid engram row_bytes for type %d head_dim %d\n",
                eg->table_gtype, eg->head_dim);
        exit(1);
    }
    eg->row_raw = (uint8_t *)xmalloc((size_t)eg->row_bytes, "engram row_raw");
    for (int i = 0; i < HY4_ENGRAM_CACHE_SLOTS; i++) {
        eg->cache[i].row_id = -1;
        eg->cache[i].vals = (float *)xmalloc((size_t)eg->head_dim * sizeof(float), "engram cache");
    }
    eg->active = 1;
    free(arena);
    free(txt);
}

static void engram_free(Engram *eg) {
    if (!eg) return;
    free(eg->token_map);
    free(eg->row_raw);
    for (int i = 0; i < HY4_ENGRAM_CACHE_SLOTS; i++) free(eg->cache[i].vals);
    memset(eg, 0, sizeof(*eg));
}

static void engram_read_row(Engram *eg, int64_t row_id, float *out) {
    uint32_t slot = (uint32_t)((uint64_t)row_id * 2654435761ULL) & (HY4_ENGRAM_CACHE_SLOTS - 1);
    if (eg->cache[slot].row_id == row_id) {
        memcpy(out, eg->cache[slot].vals, (size_t)eg->head_dim * sizeof(float));
        eg->cache_hits++;
        return;
    }
    eg->cache_misses++;
    int64_t boff = eg->table->off + row_id * eg->row_bytes;
    st_pread_full(eg->table->fd, eg->row_raw, eg->row_bytes, boff, "engram row");
    gq_dequant_row(eg->table_gtype, eg->row_raw, eg->cache[slot].vals, eg->head_dim);
    eg->cache[slot].row_id = row_id;
    memcpy(out, eg->cache[slot].vals, (size_t)eg->head_dim * sizeof(float));
}

/* ----------------------------------------------------------- layer & model --- */

typedef struct {
    int is_swa;
    int n_head;
    int has_indexer;
    int engram_idx;
    int is_dense;

    /* Norms & sinks */
    float *attn_norm, *attn_post_norm, *attn_sinks;
    float *ffn_norm, *ffn_post_norm;

    /* iHC */
    Mat hc_attn_fn, hc_ffn_fn;
    float *hc_attn_base, *hc_attn_scale;
    float *hc_ffn_base, *hc_ffn_scale;

    /* Gated MLA */
    Mat wq_a, wq_b, wkv_a_mqa, wk_b, wv_b, wo, wgate;
    float *q_a_norm, *kv_a_norm;

    /* Compressed DSA Indexer (sparse layers) */
    Mat idx_k, idx_v, idx_g, idx_q, idx_proj;
    float *idx_k_norm, *idx_ape, *idx_pool_norm;

    /* Engram (engram layers) */
    Mat eng_kv;
    float *eng_kv_b, *eng_gate, *eng_lookup_norm, *eng_pre_gamma, *eng_hc_scale;

    /* Dense FFN or LatentMoE */
    Mat ffn_gate, ffn_up, ffn_down;
    Mat router, routed_down, routed_up;
    float *router_bias;
    Mat sh_gate, sh_up, sh_down;

    /* KV cache: latent [cap, kv_lora + qk_rope] */
    float *kv_cache;
    int kv_cap;

    /* Indexer caches (sparse layers with indexer):
     * idx_vg: [ctx, 2 * idx_head_dim] (iv | ig per token)
     * idx_pooled: [ctx / kpool, idx_head_dim] */
    float *idx_vg;
    float *idx_pooled;
    int idx_n_pooled;
#ifdef COLI_CUDA
    /* the decode attention on the card (coli_cuda_hy4_attention): wk_b and wv_b as one bf16
     * [n_head][qk_nope + v_dim][kv_lora], a copy of kv_cache's rows, the sinks */
    void *cu_attn_w;
    float *cu_attn_kv, *cu_attn_sinks;
    /* the CUDA chain's instead (m->cu_q8): the KV rows as Q8_0 (rows of 512 int8 and 16 f16 scales, 544 bytes; the
     * RoPE parts as 64 f16 a slot; a window layer's slots' positions), wk_b and wv_b as Q8_0 (hy4_cuchain.h) */
    void *cu_kq, *cu_kpe, *cu_wq;
    int *cu_kpos;
#endif
} Layer;

typedef struct {
    Cfg c;
    shards S;
    Mat tok_embd, lm_head;
    Mat hc_head_fn;
    float *hc_head_base, *hc_head_scale;
    float *output_norm;
    Layer layers[HY4_MAX_LAYERS];
    Engram engram;
    ExpCache ecache;
    int xt_on;          /* the routed experts on a device tier (xtier.h: Vulkan's or CUDA's) */
    int xt_warm;        /* experts the tier's warm start put on the device */
    int xt_defer;       /* the warm start after the RAM cache's block (hy4_warm_all on a thread of its own) */
    int uma_whole;      /* a CUDA card that shares the RAM holds every expert: the tier takes them all, the RAM cache small */
#ifdef COLI_CUDA
    int cu_on;
    int cu_dev;
    size_t cu_trunk_count;
    int cu_trunk_q8;          /* of them bf16 matrices sent as Q8_0 (COLI_HY4_TRUNK_Q8) */
    size_t cu_trunk_bytes;
    int cu_attn;        /* the decode attention on the card; 0 for good once a row has missed it */
    int cu_q8;          /* the CUDA chain's attention over Q8_0 KV rows and Q8_0 wk_b, wv_b (no cu_attn) */
    int *cu_idx;        /* the KV rows a row attends, as cache slots */
#endif
    /* a chunk's rows: their KV slot, the rows each attends (a range from att_t0, or the indexer's
     * list in att_pos), att_cap list entries a row */
    int *att_slot, *att_t0, *att_n, *att_pos, att_cap;
    const int **att_list;
#ifdef COLI_CUDA
    int *cu_offs;
#endif
    /* the DFly drafter: drafts a round, each row's final hidden state and logits in a verify step,
     * the choices the drafter's target layers made for the rows from dfly_from (the verify's, or a
     * prompt's last), gathered into contiguous rows for it */
    Hy4DflyModel *dfly;
    int dfly_k, dfly_from, dfly_post;
    int dfly_dev;   /* the CUDA chain gave the rows' hidden states, logits and choices (forward_verify leaves them) */
    int dfly_layer_of[HY4_MAX_LAYERS];
    float *dfly_hidden, *dfly_logits, *dfly_krows, *dfly_prob;
    int *dfly_sel, *dfly_sel_n;
    long dfly_rounds, dfly_drafted, dfly_accepted;
    double dfly_draft_s, dfly_verify_s;
    /* each slot's three RoPE positions (t, h, w; a text token's are equal) and the next text position:
     * a picture's tokens take 3D positions and the text after it goes on from their largest + 1,
     * so a position is not its slot past a picture */
    int (*rpos)[3];
    int rnext, rpos_preset;
    /* the vision tower (gguf.json's "mmproj", HY4_MMPROJ over it) and this request's picture: its
     * rows replace the embeddings of its tokens from slot img_slot0 */
    Hy4VisionTower *vis;
    float *img_emb, *img_pix;
    int img_slot0, img_n, img_h, img_w, img_pending;
    int *tok_history;
    int pos;
    /* Scratch buffers */
    float *x_hc;        /* [hc, dim]: the row the hc/Engram steps work on, one of hc_rows */
    /* A prompt chunk's rows (forward_rows): rows_cap rows of each per-token state; the
     * attention and FFN buffers below hold rows_cap rows too */
    int rows_cap;
    float *hc_rows;     /* [rows_cap][hc * dim] */
    float *rows_cur, *rows_sub;   /* [rows_cap][dim] */
    float *rows_post;   /* [rows_cap][HY4_MAX_HC] */
    int *top_id; float *top_w;    /* [rows_cap][k]: each row's routing */
    uint8_t *pair_done; int *pair_ix;   /* the (row, rank) pairs an expert takes */
    float *ex_x, *ex_y;           /* one expert's rows in and out: [rows_cap][latent] */
    float *pair_out;              /* [rows_cap * k][latent]: each pair's expert output */
    uint8_t *taken; const float **dev_rows;   /* [rows_cap * k]: the pairs the device took, its rows */
    float *x_cur;       /* [dim] */
    float *x_sub;       /* [dim] */
    float *hc_flat;     /* [hc * dim] */
    float *hc_mix;      /* [2 * hc] */
    float *qr;          /* [q_lora] */
    float *q_all;       /* [max_heads * qk_dim] */
    float *q_abs;       /* [max_heads * kv_lora] */
    float *kv_a;        /* [kv_lora + qk_rope] */
    float *attn_out;    /* [max_heads * v_dim] */
    float *attn_gate;   /* [max_heads * v_dim] */
    float *scores;      /* [ctx] */
    float *ffn_g, *ffn_u, *ffn_h;
    float *router_logits;
    float *latent_in, *latent_acc;
    float *eng_r, *eng_kv_out;
    float *idx_q_buf, *idx_k_buf, *idx_w_buf, *idx_scores, *idx_tmp;
    int *sel_toks;
} Model;

static void model_reset(Model *m) {
    m->pos = 0;
    m->rnext = 0;
    m->rpos_preset = 0;
    m->img_n = 0;
    for (int l = 0; l < m->c.n_layers; l++)
        m->layers[l].idx_n_pooled = 0;
}

/* The routing history: every routed choice counted (rt_route in apply_ffn), read at start
 * from COLI_USAGE or <model>/.coli_usage and written back at exit (USAGE_SAVE=0: read only),
 * so the CUDA tier starts with the experts this machine's use routes most. */
static char g_hy4_usage[2100];
static void hy4_history_save(void) { if (g_hy4_usage[0]) rt_save(g_hy4_usage, 0); }
static void hy4_history_init(const Model *m, const char *snap) {
    const Cfg *c = &m->c;
    if (c->n_routed < 1) return;
    rt_init("hy4_flash", c->n_layers, c->n_routed);
    for (int l = 0; l < c->first_k_dense && l < c->n_layers; l++) rt_drop_row(l);
    rt_drop_row(c->n_layers);   /* the inclusive extra row: no routed MTP layer here */
    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_hy4_usage, sizeof g_hy4_usage, "%s", up);
    else snprintf(g_hy4_usage, sizeof g_hy4_usage, "%s/.coli_usage", snap);
    int64_t history = rt_load(g_hy4_usage);
    if (history > 0) fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n", (long long)history, g_hy4_usage);
    atexit(hy4_history_save);
}

/* The RAM cache warmed from the history before the first prompt (hy4_warmstart.h's plan): the
 * hottest experts after the `on_card` the card's tier took, as many as the cache holds and the
 * history names (none without a history), each claimed one at a time and read in parallel.
 * COLI_VK_TIER_WARM=0 skips it, as it skips the tier's. */
/* every expert of the warm start into one block (g_hy4_arena) when the RAM cache holds all of the file's, so that no
 * slot is ever refilled; 0 when not (a smaller cache, a matrix not a GGUF block type, no memory): the caller fills
 * the slots one by one. COLI_HY4_RAM_ARENA=0 keeps that. */
typedef struct {
    Model *m; char *base; const size_t *off; const int *slot, *sp; int nsp;
    volatile int ready;   /* spans read */
    void **span; int nlocked;
} Hy4Locker;
#ifdef COLI_CUDA
/* hy4_warm_arena's locks: each span as soon as it is read (a span the system refuses leaves its slots unlocked) */
static void *hy4_arena_locker(void *arg) {
    Hy4Locker *k = (Hy4Locker *)arg;
    for (int s = 0; s < k->nsp; s++) {
        while (__atomic_load_n(&k->ready, __ATOMIC_ACQUIRE) <= s) {
            struct timespec ts = {0, 200000};
            nanosleep(&ts, NULL);
        }
        const int i0 = k->sp[s], i1 = k->sp[s + 1];
        void *p = k->base + k->off[4 * i0];
        if (coli_cuda_host_register(p, k->off[4 * (i1 - 1) + 3] - k->off[4 * i0])) {
            k->span[k->nlocked++] = p;
            for (int i = i0; i < i1; i++) k->m->ecache.slots[k->slot[i]].locked = 1;
        }
    }
    return NULL;
}
#endif
static int hy4_warm_arena(Model *m, const Hy4WarmstartItem *items, const int *slot, int nw) {
    const Cfg *c = &m->c;
    const char *ev = getenv("COLI_HY4_RAM_ARENA");
    if ((ev && *ev == '0') || g_hy4_arena || nw < 1 || m->ecache.cap < (c->n_layers - c->first_k_dense) * c->n_routed) return 0;
    static const char *proj[3] = {"gate_proj", "up_proj", "down_proj"};
    size_t *off = (size_t *)malloc((size_t)nw * 4 * sizeof(size_t));   /* the three matrices' places, then the end */
    if (!off) return 0;
    size_t tot = 0;
    for (int i = 0; i < nw; i++) {
        for (int k = 0; k < 3; k++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.%s.weight", items[i].layer, items[i].expert, proj[k]);
            st_tensor *t = st_find(&m->S, nm);
            if (!t || !st_is_ggml(t->dtype) || st_ggml_type(t->dtype) < 0 || st_ggml_type(t->dtype) >= GQ_TYPE_MAX ||
                !GQ_TYPES[st_ggml_type(t->dtype)].supported || t->rank < 2 || t->rank > 3) { free(off); return 0; }
            off[4 * i + k] = tot;
            tot += ((size_t)t->nbytes + 4095) & ~(size_t)4095;
        }
        off[4 * i + 3] = tot;
    }
    char *raw = (char *)malloc(tot + 4096);
    if (!raw) { free(off); return 0; }
    char *base = (char *)(((uintptr_t)raw + 4095) & ~(uintptr_t)4095);
    /* spans of whole experts of about 512 MB, read one after the other by every thread; with the device's copies from
     * the block (g_hy4_pin), a thread of its own locks each span once it is read, while the next ones are */
    int *sp = (int *)malloc((size_t)(nw + 1) * sizeof(int)), nsp = 0;
    if (!sp) { free(off); free(raw); return 0; }
    for (int i0 = 0; i0 < nw;) {
        int i1 = i0 + 1;
        while (i1 < nw && off[4 * i1 + 3] - off[4 * i0] <= (512u << 20)) i1++;
        sp[nsp++] = i0;
        i0 = i1;
    }
    sp[nsp] = nw;
    Hy4Locker lk = {m, base, off, slot, sp, nsp, 0, NULL, 0};
    pthread_t lt;
    int locker = 0;
#ifdef COLI_CUDA
    lk.span = g_hy4_pin ? (void **)malloc((size_t)nsp * sizeof(void *)) : NULL;
    locker = lk.span && pthread_create(&lt, NULL, hy4_arena_locker, &lk) == 0;
#endif
    const double ta = now_s();
    for (int k = 0; k < nsp; k++) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = sp[k]; i < sp[k + 1]; i++) {
            ExpSlot *sl = &m->ecache.slots[slot[i]];
            Mat *w[3] = {&sl->gate, &sl->up, &sl->down};
            for (int q = 0; q < 3; q++) {
                char nm[256];
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.%s.weight", items[i].layer, items[i].expert, proj[q]);
                st_tensor *t = st_find(&m->S, nm);
                Mat *x = w[q];
                memset(x, 0, sizeof *x);
                x->kind = MAT_GGML;
                x->rows = t->rank == 2 ? (int)t->shape[0] : (int)(t->shape[0] * t->shape[1]);
                x->cols = (int)t->shape[t->rank - 1];
                x->gg_buf = base + off[4 * i + q];
                st_read_raw(&m->S, nm, x->gg_buf, 0);
                x->gg.data = x->gg_buf;
                x->gg.format = COLI_TENSOR_GGML;
                x->gg.rows = x->rows;
                x->gg.columns = x->cols;
                x->gg.block_columns = (uint32_t)st_ggml_type(t->dtype);
                x->nbytes = (size_t)t->nbytes;
            }
            sl->arena = 1;
        }
        __atomic_store_n(&lk.ready, k + 1, __ATOMIC_RELEASE);
    }
    g_hy4_arena = raw;
    g_hy4_arena_s[0] = now_s() - ta;
    if (locker) pthread_join(lt, NULL);
    else free(lk.span);
    if (locker) { g_hy4_span = lk.span; g_hy4_nspan = lk.nlocked; }
    free(sp);
    g_hy4_arena_s[1] = now_s() - ta - g_hy4_arena_s[0];
    free(off);
    return 1;
}
/* When the RAM cache holds every expert of the file (and COLI_HY4_RAM_FILL is not 0): all of them into the one block
 * (hy4_warm_arena) in the file's order, with no history needed, before the device's tier starts, so that its warm
 * start takes its experts from the page-locked block at the bus's rate instead of reading the drive a second time.
 * 1 when the cache is full (now or before); 0: hy4_warm_ram's plan. */
static int hy4_warm_all_ok(const Model *m) {
    const Cfg *c = &m->c;
    const char *fill = getenv("COLI_HY4_RAM_FILL");
    const int all = (c->n_layers - c->first_k_dense) * c->n_routed;
    return !(fill && *fill == '0') && all > 0 && m->ecache.cap >= all;
}
static int hy4_warm_all(Model *m) {
    if (g_hy4_arena) return 1;
    const Cfg *c = &m->c;
    const int all = (c->n_layers - c->first_k_dense) * c->n_routed;
    if (!hy4_warm_all_ok(m)) return 0;
    Hy4WarmstartItem *items = (Hy4WarmstartItem *)malloc((size_t)all * sizeof *items);
    int *slot = (int *)malloc((size_t)all * sizeof(int));
    if (!items || !slot) { free(items); free(slot); return 0; }
    int nw = 0;
    m->ecache.clock++;
    for (int l = c->first_k_dense; l < c->n_layers; l++)
        for (int e = 0; e < c->n_routed; e++) {
            if (ecache_find(&m->ecache, l, e)) continue;
            const int v = ecache_victim(&m->ecache);
            if (v < 0 || m->ecache.slots[v].layer >= 0) break;
            ecache_claim(&m->ecache, v, l, e);
            items[nw].layer = l; items[nw].expert = e; items[nw].hits = 0; items[nw].to_vram = 0;
            slot[nw++] = v;
        }
    const double t0 = now_s();
    const int arena = hy4_warm_arena(m, items, slot, nw);
    if (!arena) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nw; i++) ecache_fill(&m->ecache.slots[slot[i]], &m->S, items[i].layer, items[i].expert);
    }
    m->ecache.misses -= (uint64_t)nw;
    fprintf(stderr, "[hy4] RAM warm start: every expert of the file, %d, in %.1fs%s (%.1fs the reads, %.1fs the locks)\n", nw,
            now_s() - t0, arena ? (g_hy4_nspan ? ", one block page-locked" : ", one block") : "", g_hy4_arena_s[0], g_hy4_arena_s[1]);
    free(items); free(slot);
    return 1;
}
static void *hy4_warm_all_th(void *m) { hy4_warm_all((Model *)m); return NULL; }
static void hy4_warm_ram(Model *m, int on_card) {
    const char *warm = getenv("COLI_VK_TIER_WARM");
    if (warm && *warm == '0') return;
    if (hy4_warm_all(m)) return;
    const Cfg *c = &m->c;
    uint32_t **rc = rt_counts_all();
    if (!rc || c->n_routed < 1) return;
    Hy4UsageTable u;
    if (hy4_usage_init(&u, c->n_layers, c->n_routed) != 0) return;
    for (int l = 0; l < c->n_layers; l++) {
        hy4_usage_set_layer_active(&u, l, rc[l] != NULL);
        for (int e = 0; rc[l] && e < c->n_routed; e++) {
            u.counts[(size_t)l * (size_t)c->n_routed + (size_t)e] = rc[l][e];
            u.total_hits += rc[l][e];
        }
    }
    if (!u.total_hits) { hy4_usage_free(&u); return; }
    const int ram = m->ecache.cap, room = on_card + ram;
    Hy4WarmstartItem *items = (Hy4WarmstartItem *)xmalloc((size_t)room * sizeof(Hy4WarmstartItem), "warm plan");
    const int n = hy4_warmstart_partition(&u, on_card, ram, items, room);
    int *slot = (int *)xmalloc((size_t)(n > 0 ? n : 1) * sizeof(int), "warm slots");
    int nw = 0;
    const char *fill = getenv("COLI_HY4_RAM_FILL");   /* the card's experts marked before the plan is compacted below */
    uint8_t *card = fill && *fill == '0' ? NULL : (uint8_t *)calloc((size_t)c->n_layers * (size_t)c->n_routed, 1);
    for (int i = 0; card && i < n; i++) if (items[i].to_vram) card[(size_t)items[i].layer * c->n_routed + items[i].expert] = 1;
    m->ecache.clock++;
    for (int i = 0; i < n; i++) {
        if (items[i].to_vram || !items[i].hits || ecache_find(&m->ecache, items[i].layer, items[i].expert)) continue;
        const int v = ecache_victim(&m->ecache);
        if (v < 0 || m->ecache.slots[v].layer >= 0) break;   /* only empty slots: the cache starts empty */
        ecache_claim(&m->ecache, v, items[i].layer, items[i].expert);
        items[nw] = items[i];
        slot[nw++] = v;
    }
    /* then, as the CUDA engines of GGUF files keep the experts their card does not hold, every other expert into the
     * slots still empty (layer by layer), so that a step never waits on the drive while the RAM holds them all: those
     * the history never saw are read at the start, not in a token's critical path; then, while slots are left, the
     * card's own, for the step after the card drops one. COLI_HY4_RAM_FILL=0: the history's alone. */
    const int hist = nw;
    int *all = card ? (int *)realloc(slot, (size_t)ram * sizeof(int)) : NULL;   /* nw never passes the cache's slots */
    if (all) {
        slot = all;
        for (int pass = 0, full = 0; pass < 2 && !full; pass++)   /* the card's own last: a copy for when it drops one */
        for (int l = c->first_k_dense; l < c->n_layers && !full; l++)
            for (int e = 0; e < c->n_routed; e++) {
                if (card[(size_t)l * c->n_routed + e] != pass || ecache_find(&m->ecache, l, e)) continue;
                const int v = ecache_victim(&m->ecache);
                if (v < 0 || m->ecache.slots[v].layer >= 0 || nw >= ram) { full = 1; break; }
                ecache_claim(&m->ecache, v, l, e);
                items[nw].layer = l; items[nw].expert = e; items[nw].hits = 0; items[nw].to_vram = 0;
                slot[nw++] = v;
            }
    }
    free(card);
    const double t0 = now_s();
    const int arena = hy4_warm_arena(m, items, slot, nw);
    if (!arena) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nw; i++) ecache_fill(&m->ecache.slots[slot[i]], &m->S, items[i].layer, items[i].expert);
    }
    m->ecache.misses -= (uint64_t)nw;   /* reads before the first prompt are not its misses */
    if (nw) fprintf(stderr, "[hy4] RAM warm start: %d experts from the history and %d more (the card's last), in %.1fs%s\n",
                    hist, nw - hist, now_s() - t0, arena ? ", one block" : "");
    free(slot); free(items); hy4_usage_free(&u);
}

#ifdef HY4_XT
/* The tier's streaming (vk_tier.h, "streaming"): the cold experts of a big prompt step read
 * through the RAM cache as the CPU path reads them (a step's misses together), each held until
 * the tier has put it on the card, so the tier computes them there instead of the CPU. */
/* The Vulkan chain's routed experts in the frame (vk_dmoe.h's hybrid steps): an expert the device and the host pool
 * lack, on the CPU from the engine's RAM cache (else the disk), on n rows of the latent */
static void expert_rows(Model *m, int layer, int e, const float *x, int n, float *y);
static int hy4_tier_cold_rows(void *ctx, int layer, int eid, const float *const *x, int n, float *out) {
    Model *m = (Model *)ctx;
    const int lat_w = m->c.routed_latent > 0 ? m->c.routed_latent : m->c.dim;
    static float *xb; static int cap;
    if (n < 1 || n > m->rows_cap) return 0;
    if (cap < n) { free(xb); xb = (float *)malloc((size_t)n * lat_w * sizeof(float)); cap = xb ? n : 0; if (!xb) return 0; }
    for (int r = 0; r < n; r++) memcpy(xb + (size_t)r * lat_w, x[r], (size_t)lat_w * sizeof(float));
    expert_rows(m, layer, eid, xb, n, out);
    return 1;
}
static int hy4_tier_load_batch(void *ctx, int layer, const int *eids, int n, VktExpertSrc *srcs, void **h) {
    Model *m = (Model *)ctx;
    if (n > 64) n = 64;
    if (n < 1) return 0;
    ecache_prefetch(&m->ecache, &m->S, layer, eids, n);
    int got = 0;
    for (int u = 0; u < n; u++) {
        ExpSlot *sl = ecache_find(&m->ecache, layer, eids[u]);
        if (!sl) break;                     /* no slot to read it into: the CPU's */
        sl->pin++;
        srcs[u] = hy4_tier_src(sl);
        h[u] = sl;
        got++;
    }
    return got;
}
static int hy4_tier_load(void *ctx, int layer, int eid, VktExpertSrc *src, void **h) {
    return hy4_tier_load_batch(ctx, layer, &eid, 1, src, h) == 1;
}
static void hy4_tier_release(void *ctx, void *h) {
    (void)ctx;
    ExpSlot *sl = (ExpSlot *)h;
    if (sl && sl->pin > 0) sl->pin--;
}
#endif

#ifdef COLI_CUDA
/* f32 to f16, round to nearest even (a Q8_0 block's scale) */
static uint16_t hy4_f32_f16(float f) {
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
/* COLI_HY4_TRUNK_Q8 (unset: on): a bf16 trunk matrix goes to the card as Q8_0 blocks (32 weights and
 * their f16 scale, 34 bytes): about half the bytes each decode step reads. The ISTA GSQ-RCO GGUFs keep
 * 306 tensors in bf16, 2.6 GB of the 5.8 GB trunk; the CPU keeps its bf16. */
static int hy4_trunk_q8(void) {
    const char *e = getenv("COLI_HY4_TRUNK_Q8");
    return !(e && *e == '0');
}
static int hy4_q8_ok(const Mat *w) { return w->kind == MAT_BF16 && w->cols % 32 == 0 && hy4_trunk_q8(); }
static size_t hy4_q8_bytes(const Mat *w) { return (size_t)w->rows * (size_t)(w->cols / 32) * 34; }
/* w's bf16 rows as Q8_0 blocks (malloc'd, hy4_q8_bytes long), NULL out of memory */
static uint8_t *hy4_bf16_q8_0(const Mat *w) {
    uint8_t *q = (uint8_t *)malloc(hy4_q8_bytes(w));
    if (!q) return NULL;
    const int nb = w->cols / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < w->rows; r++) {
        const uint16_t *src = w->bf + (size_t)r * (size_t)w->cols;
        uint8_t *dst = q + (size_t)r * (size_t)nb * 34;
        for (int b = 0; b < nb; b++, dst += 34) {
            float x[32], amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                const uint32_t u = (uint32_t)src[b * 32 + j] << 16;
                memcpy(&x[j], &u, 4);
                const float a = fabsf(x[j]);
                if (a > amax) amax = a;
            }
            const uint16_t dh = hy4_f32_f16(amax / 127.0f);
            const float d = gq_f16(dh), id = d > 0.0f ? 1.0f / d : 0.0f;
            memcpy(dst, &dh, 2);
            for (int j = 0; j < 32; j++) {
                int v = (int)lrintf(x[j] * id);
                dst[2 + j] = (uint8_t)(int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
            }
        }
    }
    return q;
}
#endif

#ifdef HY4_XT
static uint16_t hy4_f32_bf16(float f) {   /* round to nearest even; a bf16 source comes back exact */
    uint32_t u; memcpy(&u, &f, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
/* A layer's absorbed attention matrix as a device takes it: wk_b ([n_head][kv_lora] rows of qk_nope) turned to
 * [n_head][qk_nope] rows of kv_lora, wv_b's [n_head][v_dim] rows of kv_lora after them, both in bf16 (the GGUF's
 * own bits when it holds them so); row: max(kv_lora, qk_nope) floats of scratch. 0 when the shapes are not those. */
static int hy4_attn_bf16(const Cfg *c, const Layer *ly, uint16_t *w, float *row) {
    const int K = c->kv_lora, Q = c->qk_nope, V = c->v_dim, H = ly->n_head;
    if (ly->wk_b.rows != H * K || ly->wk_b.cols != Q || ly->wv_b.rows != H * V || ly->wv_b.cols != K) return 0;
    for (int h = 0; h < H; h++) {
        uint16_t *wh = w + (size_t)h * (size_t)(Q + V) * (size_t)K;
        for (int k = 0; k < K; k++) {
            mat_get_row(row, &ly->wk_b, h * K + k);
            for (int d = 0; d < Q; d++) wh[(size_t)d * K + k] = hy4_f32_bf16(row[d]);
        }
        for (int v = 0; v < V; v++) {
            mat_get_row(row, &ly->wv_b, h * V + v);
            for (int k = 0; k < K; k++) wh[(size_t)(Q + v) * K + k] = hy4_f32_bf16(row[k]);
        }
    }
    return 1;
}
#endif

/* The rows of a prompt chunk: COLI_PREFILL_CHUNK, else 512 (each routed expert meets enough of a
 * chunk's rows that the card's tier takes it whole, streamed when it does not hold it), at most the
 * context. */
static int hy4_chunk_rows(const Cfg *c) {
    const char *pc = getenv("COLI_PREFILL_CHUNK");
    return pc && atoi(pc) > 0 ? (atoi(pc) < c->ctx ? atoi(pc) : c->ctx) : (c->ctx < 512 ? c->ctx : 512);
}

#ifdef COLI_CUDA
#define HY4_CU_ATTN_MAX 4096   /* rows a row may attend on the card (coli_cuda_hy4_attention) */
#define HY4_CU_ATTN_ROWS 64    /* a chunk's rows a call takes */

static int hy4_cu_q8_want(const Model *m);   /* after hy4_cuchain.h */
#define HY4_Q8_ROWB 544   /* a Q8_0 latent row of 512 */
/* the bytes of a layer's Q8_0 wk_b (turned) and wv_b: the int8 values, then their f16 scales */
static size_t hy4_cu_wq_bytes(const Cfg *c, const Layer *ly) {
    const size_t nk = (size_t)ly->n_head * c->kv_lora * c->qk_nope, nv = (size_t)ly->n_head * c->v_dim * c->kv_lora;
    return (nk + nv + 2 * (nk / 32 + nv / 32) + 3) / 4 * 4;
}
/* The card's bytes for one layer's decode attention: its bf16 matrices, its KV rows, its sinks (q8: the chain's). */
static size_t hy4_cu_attn_bytes(const Cfg *c, const Layer *ly, int q8) {
    if (q8)
        return coli_cuda_alloc_footprint(hy4_cu_wq_bytes(c, ly)) + coli_cuda_alloc_footprint((size_t)ly->kv_cap * HY4_Q8_ROWB) +
               coli_cuda_alloc_footprint((size_t)ly->kv_cap * (size_t)c->qk_rope * 2) +
               (ly->is_swa ? coli_cuda_alloc_footprint((size_t)ly->kv_cap * sizeof(int)) : 0) +
               coli_cuda_alloc_footprint((size_t)ly->n_head * sizeof(float));
    return coli_cuda_alloc_footprint((size_t)ly->n_head * (size_t)(c->qk_nope + c->v_dim) * (size_t)c->kv_lora * 2)
         + coli_cuda_alloc_footprint((size_t)ly->kv_cap * (size_t)(c->kv_lora + c->qk_rope) * sizeof(float))
         + coli_cuda_alloc_footprint((size_t)ly->n_head * sizeof(float));
}

static void hy4_cu_attn_free(Model *m) {
    for (int l = 0; l < m->c.n_layers; l++) {
        Layer *ly = &m->layers[l];
        if (ly->cu_attn_w) coli_cuda_pipe_free(m->cu_dev, ly->cu_attn_w);
        if (ly->cu_attn_kv) coli_cuda_pipe_free(m->cu_dev, ly->cu_attn_kv);
        if (ly->cu_attn_sinks) coli_cuda_pipe_free(m->cu_dev, ly->cu_attn_sinks);
        ly->cu_attn_w = NULL; ly->cu_attn_kv = NULL; ly->cu_attn_sinks = NULL;
        if (ly->cu_kq) coli_cuda_pipe_free(m->cu_dev, ly->cu_kq);
        if (ly->cu_kpe) coli_cuda_pipe_free(m->cu_dev, ly->cu_kpe);
        if (ly->cu_wq) coli_cuda_pipe_free(m->cu_dev, ly->cu_wq);
        if (ly->cu_kpos) coli_cuda_pipe_free(m->cu_dev, ly->cu_kpos);
        ly->cu_kq = ly->cu_kpe = ly->cu_wq = NULL; ly->cu_kpos = NULL;
    }
    free(m->cu_idx); m->cu_idx = NULL;
    free(m->cu_offs); m->cu_offs = NULL;
    m->cu_attn = 0;
    m->cu_q8 = 0;
}

/* n values of x as Q8_0: int8 into q, an f16 scale a 32 into d (max |x| / 127, the values rounded to nearest) */
static void hy4_q8_put(const float *x, int n, int8_t *q, uint16_t *d) {
    for (int b = 0; b < n / 32; b++) {
        float am = 0.f;
        for (int i = 0; i < 32; i++) { const float a = fabsf(x[b * 32 + i]); if (a > am) am = a; }
        const float dd = am / 127.f, id = dd > 0.f ? 1.f / dd : 0.f;
        for (int i = 0; i < 32; i++) q[b * 32 + i] = (int8_t)lrintf(x[b * 32 + i] * id);
        d[b] = hy4_f32_f16(dd);
    }
}
/* the same as blocks of 34 bytes into o: the f16 scale, then the 32 values */
static void hy4_q8_blk(const float *x, int n, uint8_t *o) {
    for (int b = 0; b < n / 32; b++, o += 34) {
        uint16_t d;
        hy4_q8_put(x + b * 32, 32, (int8_t *)(o + 2), &d);
        memcpy(o, &d, 2);
    }
}
/* the chain's attention on the card (m->cu_q8), the layout of the CUDA engines of GGUF files: every layer's Q8_0 KV
 * rows (empty; a ring's positions none yet), its wk_b turned to [n_head][kv_lora] rows of qk_nope and its wv_b's
 * [n_head][v_dim] rows of kv_lora as Q8_0 blocks of 34 bytes, its sinks. 1 when every layer has them; otherwise nothing is left. */
static int hy4_cu_q8_init(Model *m) {
    const Cfg *c = &m->c;
    const int K = c->kv_lora, Q = c->qk_nope, V = c->v_dim, R = c->qk_rope;
    float *row = (float *)xmalloc((size_t)(K > Q ? K : Q) * sizeof(float), "attention row");
    uint8_t *w = NULL;
    int *kp = NULL;
    size_t w_cap = 0, kp_cap = 0;
    int ok = 1;
    for (int l = 0; ok && l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        const int H = ly->n_head, cap = ly->kv_cap;
        ok = ly->attn_sinks && ly->kv_cache && cap > 0 && ly->wk_b.rows == H * K && ly->wk_b.cols == Q &&
             ly->wv_b.rows == H * V && ly->wv_b.cols == K;
        if (!ok) break;
        const size_t nk = (size_t)H * K * Q, wb = hy4_cu_wq_bytes(c, ly);
        if (wb > w_cap) { free(w); w = (uint8_t *)xmalloc(wb, "attention q8"); w_cap = wb; }
        memset(w, 0, wb);
        uint8_t *wk = w, *wv = wk + nk / 32 * 34;
        for (int h = 0; h < H; h++) {
            for (int k = 0; k < K; k++) {
                mat_get_row(row, &ly->wk_b, h * K + k);
                hy4_q8_blk(row, Q, wk + ((size_t)h * K + k) * (Q / 32) * 34);
            }
            for (int v = 0; v < V; v++) {
                mat_get_row(row, &ly->wv_b, h * V + v);
                hy4_q8_blk(row, K, wv + ((size_t)h * V + v) * (K / 32) * 34);
            }
        }
        ly->cu_wq = coli_cuda_pipe_alloc(m->cu_dev, wb);
        ly->cu_kq = coli_cuda_pipe_alloc(m->cu_dev, (size_t)cap * HY4_Q8_ROWB);
        ly->cu_kpe = coli_cuda_pipe_alloc(m->cu_dev, (size_t)cap * R * 2);
        ly->cu_attn_sinks = (float *)coli_cuda_pipe_alloc(m->cu_dev, (size_t)H * sizeof(float));
        ok = ly->cu_wq && ly->cu_kq && ly->cu_kpe && ly->cu_attn_sinks &&
             coli_cuda_pipe_upload(m->cu_dev, ly->cu_wq, w, wb) &&
             coli_cuda_pipe_upload(m->cu_dev, ly->cu_attn_sinks, ly->attn_sinks, (size_t)H * sizeof(float));
        if (ok && ly->is_swa) {
            if ((size_t)cap > kp_cap) { free(kp); kp = (int *)xmalloc((size_t)cap * sizeof(int), "attention slots"); kp_cap = (size_t)cap; }
            for (int i = 0; i < cap; i++) kp[i] = 0x7fffffff;   /* not written: after every row */
            ly->cu_kpos = (int *)coli_cuda_pipe_alloc(m->cu_dev, (size_t)cap * sizeof(int));
            ok = ly->cu_kpos && coli_cuda_pipe_upload(m->cu_dev, ly->cu_kpos, kp, (size_t)cap * sizeof(int));
        }
    }
    free(w); free(kp); free(row);
    if (ok) m->cu_q8 = 1;
    else hy4_cu_attn_free(m);
    return ok;
}


/* Each layer's decode attention put on the card before the first row: wk_b ([n_head][kv_lora]
 * rows of qk_nope) turned to [n_head][qk_nope] rows of kv_lora, wv_b's [n_head][v_dim] rows of
 * kv_lora after them, both in bf16 (the GGUF's own bits when it holds them so); the KV rows
 * start empty and fill as rows are read, every row through the card. 1 when every layer has its
 * buffers; otherwise nothing is left on the card and the attention stays on the CPU. */
static int hy4_cu_attn_init(Model *m) {
    const Cfg *c = &m->c;
    const int K = c->kv_lora, Q = c->qk_nope, V = c->v_dim, R = c->qk_rope;
    if (K < 1 || K > 1024 || Q < 1 || V < 1 || R < 0) return 0;
    float *row = (float *)xmalloc((size_t)(K > Q ? K : Q) * sizeof(float), "attention row");
    uint16_t *w = NULL;
    size_t w_cap = 0;
    int ok = 1;
    for (int l = 0; ok && l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        const int H = ly->n_head;
        ok = ly->attn_sinks && ly->kv_cache && ly->kv_cap > 0;
        if (!ok) break;
        const size_t wn = (size_t)H * (size_t)(Q + V) * (size_t)K;
        if (wn > w_cap) { free(w); w = (uint16_t *)xmalloc(wn * sizeof(uint16_t), "attention bf16"); w_cap = wn; }
        if (!(ok = hy4_attn_bf16(c, ly, w, row))) break;
        const size_t kvb = (size_t)ly->kv_cap * (size_t)(K + R) * sizeof(float);
        ly->cu_attn_w = coli_cuda_pipe_alloc(m->cu_dev, wn * sizeof(uint16_t));
        ly->cu_attn_kv = (float *)coli_cuda_pipe_alloc(m->cu_dev, kvb);
        ly->cu_attn_sinks = (float *)coli_cuda_pipe_alloc(m->cu_dev, (size_t)H * sizeof(float));
        ok = ly->cu_attn_w && ly->cu_attn_kv && ly->cu_attn_sinks &&
             coli_cuda_pipe_upload(m->cu_dev, ly->cu_attn_w, w, wn * sizeof(uint16_t)) &&
             coli_cuda_pipe_upload(m->cu_dev, ly->cu_attn_sinks, ly->attn_sinks, (size_t)H * sizeof(float));
    }
    free(w); free(row);
    if (ok) {
        m->cu_idx = (int *)xmalloc((size_t)HY4_CU_ATTN_ROWS * HY4_CU_ATTN_MAX * sizeof(int), "attention rows");
        m->cu_offs = (int *)xmalloc((size_t)(HY4_CU_ATTN_ROWS + 1) * sizeof(int), "attention offsets");
        m->cu_attn = 1;
    } else {
        hy4_cu_attn_free(m);
    }
    return ok;
}
#endif

/* The trunk's matrices a device takes, lm_head first: every layer's attention, indexer, Engram projection and
 * dense FFN or router, latent projections and shared expert. out holds HY4_MAX_LAYERS * 24 + 4. */
static int hy4_trunk_mats(Model *m, Mat **trunk_mats) {
    const Cfg *c = &m->c;
    int n_tm = 0;
    trunk_mats[n_tm++] = &m->lm_head;
    trunk_mats[n_tm++] = &m->hc_head_fn;
    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        trunk_mats[n_tm++] = &ly->wq_a;
        trunk_mats[n_tm++] = &ly->wq_b;
        trunk_mats[n_tm++] = &ly->wkv_a_mqa;
        trunk_mats[n_tm++] = &ly->wo;
        trunk_mats[n_tm++] = &ly->wgate;
        trunk_mats[n_tm++] = &ly->hc_attn_fn;
        trunk_mats[n_tm++] = &ly->hc_ffn_fn;
        if (ly->has_indexer) {
            trunk_mats[n_tm++] = &ly->idx_q;
            trunk_mats[n_tm++] = &ly->idx_k;
            trunk_mats[n_tm++] = &ly->idx_v;
            trunk_mats[n_tm++] = &ly->idx_g;
            trunk_mats[n_tm++] = &ly->idx_proj;
        }
        if (ly->engram_idx >= 0) trunk_mats[n_tm++] = &ly->eng_kv;
        if (ly->is_dense) {
            trunk_mats[n_tm++] = &ly->ffn_gate;
            trunk_mats[n_tm++] = &ly->ffn_up;
            trunk_mats[n_tm++] = &ly->ffn_down;
        } else {
            trunk_mats[n_tm++] = &ly->router;
            if (c->routed_latent > 0) {
                trunk_mats[n_tm++] = &ly->routed_down;
                trunk_mats[n_tm++] = &ly->routed_up;
            }
            trunk_mats[n_tm++] = &ly->sh_gate;
            trunk_mats[n_tm++] = &ly->sh_up;
            trunk_mats[n_tm++] = &ly->sh_down;
        }
    }
    return n_tm;
}

#ifdef HY4_XT
/* The routed experts on the device's tier (xtier.h, Vulkan's or CUDA's as xt_use_cuda chose), told how much the
 * trunk will take after it, so it sizes itself from what is left and never has the trunk run the device out of
 * memory. It holds the experts in their file form, runs every resident expert of a layer step (all of a prompt
 * chunk's rows) in one batch with the clamped SwiGLU, and takes the experts the CPU computes as they pass. Its
 * host pool is off unless asked for (COLI_VK_TIER_HOST): the experts it leaves come from the engine's RAM cache.
 * Then the warm start: the history's experts (and, with COLI_VK_TIER_FILL, more) read in parallel and put before
 * the first prompt; COLI_VK_TIER_WARM=0 lets the tier fill as experts pass by. */
static void hy4_xt_warm(Model *m);
static void hy4_xt_start(Model *m, size_t dense_bytes, size_t chain_bytes, size_t est_exp_bytes) {
    const Cfg *c = &m->c;
    VktFmt *lgu = NULL, *ldn = NULL;
    int moe_l = -1, forms_ok = c->n_routed > 0;
    if (forms_ok) {
        lgu = (VktFmt *)xcalloc((size_t)c->n_layers, sizeof(VktFmt), "tier forms");
        ldn = (VktFmt *)xcalloc((size_t)c->n_layers, sizeof(VktFmt), "tier forms");
        for (int l = c->first_k_dense; l < c->n_layers && forms_ok; l++) {
            forms_ok = hy4_tier_form(&m->S, l, "gate_proj", &lgu[l]) && hy4_tier_form(&m->S, l, "down_proj", &ldn[l]);
            if (moe_l < 0) moe_l = l;
        }
        for (int l = 0; forms_ok && l < c->first_k_dense; l++) { lgu[l] = lgu[moe_l]; ldn[l] = ldn[moe_l]; }
    }
    if (forms_ok && moe_l >= 0 && XT(wanted)()) {
        if (!getenv("COLI_VK_TIER_HOST")) setenv("COLI_VK_TIER_HOST", "0", 1);
        const int k_cap = c->n_activated > 64 ? 64 : c->n_activated;
        const int lat_w = c->routed_latent > 0 ? c->routed_latent : c->dim;
        VktConfig vc = {.engine = "hy4_flash", .layers = c->n_layers, .experts = c->n_routed,
                        .hidden = lat_w, .inter = c->moe_inter, .topk = k_cap,
                        .gate_up = lgu[moe_l], .down = ldn[moe_l], .layer_gate_up = lgu, .layer_down = ldn,
                        .act = VKT_ACT_SWIGLU, .act_limit = c->swiglu_limit,
                        .max_rows = m->rows_cap * k_cap,
                        .ram_reserve = (size_t)m->ecache.cap * est_exp_bytes,
                        .dense_bytes = dense_bytes, .chain_bytes = chain_bytes,
                        .load = hy4_tier_load, .release = hy4_tier_release, .load_ctx = m,
                        .load_batch = hy4_tier_load_batch, .cold_rows = xt_cuda() ? NULL : hy4_tier_cold_rows,
                        .whole = m->uma_whole};
        m->xt_on = XT(init)(&vc, rt_counts_all());
    }
    free(lgu); free(ldn);   /* read during XT(init) only */
    if (!m->xt_defer) hy4_xt_warm(m);
}
/* the tier's warm start: the history's experts on the device, from the RAM cache's block when it holds them
 * (hy4_warm_all), else from the file; after hy4_xt_start, or later when the block is filled meanwhile (xt_defer) */
static void hy4_xt_warm(Model *m) {
    const Cfg *c = &m->c;
    const char *warm = getenv("COLI_VK_TIER_WARM");
    if (m->xt_on && !(warm && *warm == '0')) {
        const int all = c->n_layers * c->n_routed;
        int *pl = (int *)xmalloc((size_t)all * sizeof(int), "warm layers");
        int *pe = (int *)xmalloc((size_t)all * sizeof(int), "warm experts");
        const int n = XT(plan)(pl, pe, all);
        const double t0 = now_s();
        int from_ram = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:from_ram)
        for (int i = 0; i < n; i++) {
            const ExpSlot *in = g_hy4_arena ? ecache_find(&m->ecache, pl[i], pe[i]) : NULL;
            if (in && in->arena) {   /* the RAM cache's block (hy4_warm_all): the bytes already in, page-locked */
                VktExpertSrc vs = hy4_tier_src(in);
                XT(put)(pl[i], pe[i], &vs);
                from_ram++;
                continue;
            }
            ExpSlot tmp;
            memset(&tmp, 0, sizeof tmp);
            char nm[256];
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.gate_proj.weight", pl[i], pe[i]);
            mat_load(&m->S, nm, &tmp.gate, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.up_proj.weight", pl[i], pe[i]);
            mat_load(&m->S, nm, &tmp.up, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.down_proj.weight", pl[i], pe[i]);
            mat_load(&m->S, nm, &tmp.down, 1);
            VktExpertSrc vs = hy4_tier_src(&tmp);
            XT(put)(pl[i], pe[i], &vs);
            mat_free(&tmp.gate); mat_free(&tmp.up); mat_free(&tmp.down);
        }
        if (n > 0) {
            XT(put_done)();
            XT(warm_report)("hy4_flash", n, now_s() - t0);
            if (from_ram) fprintf(stderr, "[hy4] the tier's warm start: %d of its %d experts from the RAM cache's block\n", from_ram, n);
        }
        m->xt_warm = n;
        free(pl); free(pe);
    }
}
#endif

#ifdef COLI_CUDA
/* The card's bytes the CUDA chain (hy4_cuchain.h) will take at its first step: its scratch for a prompt chunk's
 * rows, its parameters and each sparse layer's index keys and pooled keys, counted with the trunk so the expert
 * tier leaves them room (its pinned host buffers are not the card's). 0 when the chain will not run. */
static size_t hy4_chain_plan_bytes(const Model *m) {
    const Cfg *c = &m->c;
    const char *e = getenv("COLI_CUDA_CHAIN");
    const char *df = getenv("COLI_DFLASH");
    const int dfw = df && *df && strcmp(df, "0") ? HY4_DFLY_W : 1;   /* a drafter's verify: every row's head */
    if (e && *e == '0') return 0;
    int maxh = 1, nsp = 0;
    for (int l = 0; l < c->n_layers; l++) { if (m->layers[l].n_head > maxh) maxh = m->layers[l].n_head; nsp += m->layers[l].has_indexer; }
    const size_t rows = (size_t)m->rows_cap, H = (size_t)c->hc_mult, D = (size_t)c->dim, R = (size_t)c->qk_rope, K = (size_t)c->kv_lora;
    const size_t IH = (size_t)c->idx_n_heads, ID = (size_t)c->idx_head_dim, lcap = (size_t)m->att_cap;
    const size_t gmax = (size_t)(c->ctx / (c->idx_kpool > 0 ? c->idx_kpool : 1) + 1);
    const size_t sh = (size_t)c->moe_inter * (size_t)(c->n_shared > 0 ? c->n_shared : 1), ff = (size_t)c->inter > sh ? (size_t)c->inter : sh;
    const size_t G = rows < 32 ? rows : 32, nz = (lcap + 255) / 256;
    size_t f = rows * (H * D + 4 * D + 2 * H + (size_t)c->q_lora + (size_t)maxh * (c->qk_nope + R) + K + R + IH * ID + 3 * ID + IH + gmax +
                       (lcap + 1) + 2 * (size_t)maxh * c->v_dim + 3 * ff + (size_t)c->n_routed + 2 * (size_t)c->n_activated +
                       (size_t)c->routed_latent + (H + 1) * D);
    f += G * (size_t)maxh * (K + R + lcap + K + nz * K) + (size_t)dfw * (size_t)c->vocab + rows * (size_t)((H * D + 1535) / 1536) * (2 * H + 1);
    f += (size_t)c->n_layers * (4 * H * H * D + 8 * D + 2 * (size_t)c->n_routed) + 4 * (size_t)c->ctx + (size_t)nsp * ((size_t)c->ctx * 2 * ID + gmax * ID);
    /* a drafter's weights on the card beside the chain (hy4u_dd_up): its file (56% of it, IQ4_NL from Q8_0, as the CUDA
     * engines of GGUF files reserve it; all of it with COLI_DFLY_SLIM=0), and its rows' buffers */
    size_t dfb = 0;
    struct stat dst;
    if (dfw > 1 && stat(df, &dst) == 0) {
        const char *se = getenv("COLI_DFLY_SLIM");
        const size_t wb = se && *se == '0' ? (size_t)dst.st_size : (size_t)dst.st_size / 100 * 56 + ((size_t)16 << 20);
        dfb = wb + (size_t)HY4_DFLY_W * (size_t)c->vocab * 2 * sizeof(float) + ((size_t)64 << 20);
    }
    return f * sizeof(float) + dfb;
}
#endif

static void model_load(Model *m, const char *snap, int ctx_override, double ram_gb) {
    memset(m, 0, sizeof(*m));
    cfg_load(&m->c, snap);
    Cfg *c = &m->c;
    c->ctx = ctx_override > 0 ? ctx_override : (c->max_positions < 4096 ? c->max_positions : 4096);
    if (c->ctx > c->max_positions) c->ctx = c->max_positions;

    st_init(&m->S, snap);
    engram_load(&m->engram, &m->S, snap);

    mat_load(&m->S, "model.embed_tokens.weight", &m->tok_embd, 1);
    m->output_norm   = load_vec_f32(&m->S, "model.norm.weight", c->dim, 1);
    if (c->tie_embeddings || !st_has(&m->S, "lm_head.weight")) {
        m->lm_head = m->tok_embd; /* shared */
        c->tie_embeddings = 1;
    } else {
        mat_load(&m->S, "lm_head.weight", &m->lm_head, 1);
    }
    mat_load(&m->S, "model.hc_head_fn", &m->hc_head_fn, 1);
    m->hc_head_base  = load_vec_f32(&m->S, "model.hc_head_base", c->hc_mult, 1);
    m->hc_head_scale = load_vec_f32(&m->S, "model.hc_head_scale", 1, 1);

    char nm[256];
    int max_heads = c->n_heads > c->swa_n_heads ? c->n_heads : c->swa_n_heads;

    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        ly->is_swa = c->swa_pattern[l];
        ly->n_head = ly->is_swa ? c->swa_n_heads : c->n_heads;
        ly->is_dense = (l < c->first_k_dense);
        ly->engram_idx = engram_module_of(&m->engram, l);

        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        ly->attn_norm = load_vec_f32(&m->S, nm, c->dim, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_proj_norm.weight", l);
        ly->attn_post_norm = load_vec_f32(&m->S, nm, c->dim, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.learnable_sink_param", l);
        ly->attn_sinks = load_vec_f32(&m->S, nm, ly->n_head, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        ly->ffn_norm = load_vec_f32(&m->S, nm, c->dim, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_fc2_norm.weight", l);
        ly->ffn_post_norm = load_vec_f32(&m->S, nm, c->dim, 1);

        snprintf(nm, sizeof(nm), "model.layers.%d.hc_attn_fn", l); mat_load(&m->S, nm, &ly->hc_attn_fn, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.hc_attn_base", l); ly->hc_attn_base = load_vec_f32(&m->S, nm, 2 * c->hc_mult, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.hc_attn_scale", l); ly->hc_attn_scale = load_vec_f32(&m->S, nm, 2, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.hc_ffn_fn", l); mat_load(&m->S, nm, &ly->hc_ffn_fn, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.hc_ffn_base", l); ly->hc_ffn_base = load_vec_f32(&m->S, nm, 2 * c->hc_mult, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.hc_ffn_scale", l); ly->hc_ffn_scale = load_vec_f32(&m->S, nm, 2, 1);

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_a_proj.weight", l); mat_load(&m->S, nm, &ly->wq_a, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_a_layernorm.weight", l); ly->q_a_norm = load_vec_f32(&m->S, nm, c->q_lora, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_b_proj.weight", l); mat_load(&m->S, nm, &ly->wq_b, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.kv_a_proj_with_mqa.weight", l); mat_load(&m->S, nm, &ly->wkv_a_mqa, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.kv_a_layernorm.weight", l); ly->kv_a_norm = load_vec_f32(&m->S, nm, c->kv_lora, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_b_proj.weight", l); mat_load(&m->S, nm, &ly->wk_b, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_b_proj.weight", l); mat_load(&m->S, nm, &ly->wv_b, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l); mat_load(&m->S, nm, &ly->wo, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.linear_gate.weight", l); mat_load(&m->S, nm, &ly->wgate, 1);

        /* Compressed DSA Indexer on sparse layers */
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.token_key_projection.weight", l);
        if (c->use_indexer && !ly->is_swa && st_has(&m->S, nm)) {
            ly->has_indexer = 1;
            mat_load(&m->S, nm, &ly->idx_k, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.token_key_norm.weight", l);
            ly->idx_k_norm = load_vec_f32(&m->S, nm, c->idx_head_dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.key_value_projection.weight", l);
            mat_load(&m->S, nm, &ly->idx_v, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.key_gate_projection.weight", l);
            mat_load(&m->S, nm, &ly->idx_g, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.intra_group_ape", l);
            ly->idx_ape = load_vec_f32(&m->S, nm, (int64_t)c->idx_kpool * c->idx_head_dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.key_norm.weight", l);
            ly->idx_pool_norm = load_vec_f32(&m->S, nm, c->idx_head_dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.query_projection.weight", l);
            mat_load(&m->S, nm, &ly->idx_q, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.compressed_indexer.head_weight_projection.weight", l);
            mat_load(&m->S, nm, &ly->idx_proj, 1);

            ly->idx_vg = (float *)xcalloc((size_t)c->ctx * (size_t)(2 * c->idx_head_dim), sizeof(float), "idx_vg");
            int max_pools = (c->ctx + c->idx_kpool - 1) / c->idx_kpool + 1;
            ly->idx_pooled = (float *)xcalloc((size_t)max_pools * (size_t)c->idx_head_dim, sizeof(float), "idx_pooled");
        }

        /* Engram layer weights */
        if (ly->engram_idx >= 0) {
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.kv.weight", l); mat_load(&m->S, nm, &ly->eng_kv, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.kv_b.weight", l);
            ly->eng_kv_b = load_vec_f32(&m->S, nm, (int64_t)(c->hc_mult + 1) * c->dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.gate.weight", l);
            ly->eng_gate = load_vec_f32(&m->S, nm, (int64_t)c->hc_mult * c->dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.lookup_norm.weight", l);
            ly->eng_lookup_norm = load_vec_f32(&m->S, nm, (int64_t)m->engram.n_cols * m->engram.head_dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.pre_gamma.weight", l);
            ly->eng_pre_gamma = load_vec_f32(&m->S, nm, c->dim, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.engram.hc_scale.weight", l);
            ly->eng_hc_scale = load_vec_f32(&m->S, nm, (int64_t)c->hc_mult * c->dim, 1);
        }

        /* Dense FFN vs LatentMoE */
        if (ly->is_dense) {
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l); mat_load(&m->S, nm, &ly->ffn_gate, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);   mat_load(&m->S, nm, &ly->ffn_up, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l); mat_load(&m->S, nm, &ly->ffn_down, 1);
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate.weight", l); mat_load(&m->S, nm, &ly->router, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate.e_score_correction_bias", l);
            ly->router_bias = load_vec_f32(&m->S, nm, c->n_routed, 0);
            if (c->routed_latent > 0) {
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.routed_expert_down_proj.weight", l);
                mat_load(&m->S, nm, &ly->routed_down, 1);
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.routed_expert_up_proj.weight", l);
                mat_load(&m->S, nm, &ly->routed_up, 1);
            }
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.gate_proj.weight", l); mat_load(&m->S, nm, &ly->sh_gate, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.up_proj.weight", l);   mat_load(&m->S, nm, &ly->sh_up, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_experts.down_proj.weight", l); mat_load(&m->S, nm, &ly->sh_down, 1);
        }

        /* Latent KV cache: ring buffer of sliding_window for SWA, full ctx for sparse */
        /* a window layer's ring holds its window and one prompt chunk more: a chunk writes all its
         * KV rows before its attention reads them, and its last row must not overwrite a row its
         * first row still attends */
        ly->kv_cap = ly->is_swa ? (c->sliding_window + hy4_chunk_rows(c) < c->ctx ? c->sliding_window + hy4_chunk_rows(c) : c->ctx) : c->ctx;
        if (ly->kv_cap < 1) ly->kv_cap = 1;
        ly->kv_cache = (float *)xcalloc((size_t)ly->kv_cap * (size_t)(c->kv_lora + c->qk_rope), sizeof(float), "kv_cache");
    }

    /* Size LRU expert cache from RAM budget (default 8 GiB, min 2 * n_activated) */
    int min_slots = c->n_activated > 0 ? c->n_activated * 2 : 16;
    int max_total_exps = (c->n_layers - c->first_k_dense) * c->n_routed;
    if (max_total_exps < 1) max_total_exps = 1;
    int latent_w = c->routed_latent > 0 ? c->routed_latent : c->dim;
    size_t est_exp_bytes = (size_t)3 * (size_t)latent_w * (size_t)c->moe_inter;
    {   /* an expert as the file holds it (a GGUF's 2-bit expert is a third of a byte a weight), the mean of the MoE
         * layers': a file that mixes its types layer by layer (Hy4.1 ISTA's experts are 0.9 to 2.5 MiB) would be
         * sized by its first layer alone */
        char nm[256]; size_t fb = 0; int nl = 0;
        const char *proj[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int l = c->first_k_dense; l < c->n_layers; l++) {
            size_t lb = 0; int ok = 1;
            for (int k = 0; k < 3 && ok; k++) {
                snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.0.%s.weight", l, proj[k]);
                st_tensor *t = st_find(&m->S, nm);
                ok = t != NULL;
                if (ok) lb += (size_t)t->nbytes;
            }
            if (ok && lb > 0) { fb += lb; nl++; }
        }
        if (nl > 0) est_exp_bytes = fb / (size_t)nl;
    }
    if (est_exp_bytes < 4096) est_exp_bytes = 4096;
    /* RAM_GB, or by default most of the RAM still available once the trunk is read: the
     * experts the card does not hold are read from the drive for every miss. */
    double budget_bytes = ram_gb > 0.0 ? ram_gb * 1e9 : 0.0;
#ifdef COLI_CUDA
    /* a card that shares the host's memory (cudaDevAttrIntegrated: a GB10) where every expert fits beside the trunk's
     * copy on it: as the CUDA engines of GGUF files run there, every expert in the card's pool (the tier's whole
     * budget, VktConfig.whole) and no second copy of them in a RAM cache, which takes its least; RAM_GB, COLI_VK_TIER_GB
     * or CUDA_EXPERT_GB keep the split of a card with memory of its own. COLI_HY4_UMA_WHOLE=0 keeps it too. */
    {
        const char *cu = getenv("COLI_CUDA"), *vg = getenv("COLI_VK_TIER_GB"), *pg = getenv("CUDA_EXPERT_GB"),
                   *uw = getenv("COLI_HY4_UMA_WHOLE"), *gp = getenv("COLI_GPUS");
        const double all_b = (double)max_total_exps * (double)est_exp_bytes;
        if (budget_bytes <= 0.0 && cu && atoi(cu) && !(vg && *vg) && !(pg && *pg) && !(uw && *uw == '0') &&
            coli_cuda_device_integrated(gp && *gp ? atoi(gp) : 0) &&
            compat_mem_available_gb() * 1e9 >= all_b * 1.1 + 10e9) {
            m->uma_whole = 1;
            budget_bytes = 1.0;   /* the least below */
        }
    }
#endif
    if (budget_bytes <= 0.0) {
        double avail = compat_mem_available_gb() * 1e9;
        budget_bytes = avail > 0.0 ? avail * 0.85 - 3e9 : 8e9;
        if (budget_bytes < 2e9) budget_bytes = 2e9;
    }
    int slots = (int)(budget_bytes / (double)est_exp_bytes);
    if (slots < min_slots) slots = min_slots;
    if (slots > max_total_exps) slots = max_total_exps;
    ecache_init(&m->ecache, slots, c->n_layers, c->n_routed);
    /* an expert is three slices read apart (a GGUF's per-expert views of a layer's fused tensors): no
     * readahead past each, which reads megabytes no expert asked for (glm53.c, mimo.c) */
    for (int l = c->first_k_dense; l < c->n_layers; l++) {
        static const char *proj[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int k = 0; k < 3; k++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.0.%s.weight", l, proj[k]);
            st_tensor *t = st_find(&m->S, nm);
            if (t) st_no_readahead(&m->S, t->fd);
        }
    }
    fprintf(stderr, "[hy4] RAM expert cache: %d experts of %.1f MiB (%.1f GB%s)\n", slots,
            est_exp_bytes / 1048576.0, slots * (double)est_exp_bytes / 1e9, ram_gb > 0.0 ? ", RAM_GB"
            : m->uma_whole ? ", its least: the card shares the RAM and takes every expert" : ", from the RAM available");

    /* Allocate scratch buffers */
    int max_ff = c->inter > c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1)
                 ? c->inter : c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1);
    if (max_ff < c->dim) max_ff = c->dim;
    m->tok_history   = (int *)xcalloc((size_t)c->ctx, sizeof(int), "tok_history");
    m->rpos          = (int (*)[3])xcalloc((size_t)c->ctx, sizeof *m->rpos, "rope positions");
    /* COLI_PREFILL_CHUNK: prompt tokens read together, layer by layer (1 = a token at a time) */
    const int P = m->rows_cap = hy4_chunk_rows(c);
    const int k_cap = c->n_activated > 64 ? 64 : (c->n_activated > 0 ? c->n_activated : 1);
    m->hc_rows       = (float *)xmalloc((size_t)P * (size_t)c->hc_mult * (size_t)c->dim * sizeof(float), "hc_rows");
    m->x_hc          = m->hc_rows;
    m->rows_cur      = (float *)xmalloc((size_t)P * (size_t)c->dim * sizeof(float), "rows_cur");
    m->rows_sub      = (float *)xmalloc((size_t)P * (size_t)c->dim * sizeof(float), "rows_sub");
    m->rows_post     = (float *)xmalloc((size_t)P * HY4_MAX_HC * sizeof(float), "rows_post");
    m->top_id        = (int *)xmalloc((size_t)P * (size_t)k_cap * sizeof(int), "top_id");
    m->top_w         = (float *)xmalloc((size_t)P * (size_t)k_cap * sizeof(float), "top_w");
    m->pair_done     = (uint8_t *)xmalloc((size_t)P * (size_t)k_cap, "pair_done");
    m->pair_ix       = (int *)xmalloc((size_t)P * sizeof(int), "pair_ix");
    m->ex_x          = (float *)xmalloc((size_t)P * (size_t)latent_w * sizeof(float), "ex_x");
    m->ex_y          = (float *)xmalloc((size_t)P * (size_t)latent_w * sizeof(float), "ex_y");
    m->pair_out      = (float *)xmalloc((size_t)P * (size_t)k_cap * (size_t)latent_w * sizeof(float), "pair_out");
    m->taken         = (uint8_t *)xcalloc((size_t)P * (size_t)k_cap, 1, "taken");
    m->dev_rows      = (const float **)xcalloc((size_t)P * (size_t)k_cap, sizeof(float *), "dev_rows");
    m->x_cur         = (float *)xmalloc((size_t)c->dim * sizeof(float), "x_cur");
    m->x_sub         = (float *)xmalloc((size_t)c->dim * sizeof(float), "x_sub");
    m->hc_flat       = (float *)xmalloc((size_t)c->hc_mult * (size_t)c->dim * sizeof(float), "hc_flat");
    m->hc_mix        = (float *)xmalloc((size_t)(2 * c->hc_mult) * sizeof(float), "hc_mix");
    m->qr            = (float *)xmalloc((size_t)P * (size_t)c->q_lora * sizeof(float), "qr");
    m->q_all         = (float *)xmalloc((size_t)P * (size_t)max_heads * (size_t)c->qk_dim * sizeof(float), "q_all");
    m->q_abs         = (float *)xmalloc((size_t)max_heads * (size_t)c->kv_lora * sizeof(float), "q_abs");
    m->kv_a          = (float *)xmalloc((size_t)P * (size_t)(c->kv_lora + c->qk_rope) * sizeof(float), "kv_a");
    m->attn_out      = (float *)xmalloc((size_t)P * (size_t)max_heads * (size_t)c->v_dim * sizeof(float), "attn_out");
    m->att_cap       = c->idx_topk + c->idx_kpool > 0 ? c->idx_topk + c->idx_kpool : 1;
    m->att_slot      = (int *)xmalloc((size_t)P * sizeof(int), "att_slot");
    m->att_t0        = (int *)xmalloc((size_t)P * sizeof(int), "att_t0");
    m->att_n         = (int *)xmalloc((size_t)P * sizeof(int), "att_n");
    m->att_list      = (const int **)xmalloc((size_t)P * sizeof(int *), "att_list");
    m->att_pos       = (int *)xmalloc((size_t)P * (size_t)m->att_cap * sizeof(int), "att_pos");
    m->attn_gate     = (float *)xmalloc((size_t)P * (size_t)max_heads * (size_t)c->v_dim * sizeof(float), "attn_gate");
    m->scores        = (float *)xmalloc((size_t)c->ctx * sizeof(float), "scores");
    m->ffn_g         = (float *)xmalloc((size_t)P * (size_t)max_ff * sizeof(float), "ffn_g");
    m->ffn_u         = (float *)xmalloc((size_t)P * (size_t)max_ff * sizeof(float), "ffn_u");
    m->ffn_h         = (float *)xmalloc((size_t)P * (size_t)max_ff * sizeof(float), "ffn_h");
    m->router_logits = (float *)xmalloc((size_t)P * (size_t)(c->n_routed > 0 ? c->n_routed : 1) * sizeof(float), "router_logits");
    m->latent_in     = (float *)xmalloc((size_t)P * (size_t)latent_w * sizeof(float), "latent_in");
    m->latent_acc    = (float *)xmalloc((size_t)P * (size_t)latent_w * sizeof(float), "latent_acc");
    if (m->engram.active) {
        m->eng_r      = (float *)xmalloc((size_t)m->engram.n_cols * (size_t)m->engram.head_dim * sizeof(float), "eng_r");
        m->eng_kv_out = (float *)xmalloc((size_t)(c->hc_mult + 1) * (size_t)c->dim * sizeof(float), "eng_kv_out");
    }
    if (c->use_indexer) {
        m->idx_q_buf  = (float *)xmalloc((size_t)c->idx_n_heads * (size_t)c->idx_head_dim * sizeof(float), "idx_q");
        m->idx_k_buf  = (float *)xmalloc((size_t)c->idx_head_dim * sizeof(float), "idx_k");
        m->idx_w_buf  = (float *)xmalloc((size_t)c->idx_n_heads * sizeof(float), "idx_w");
        int max_pools = (c->ctx + c->idx_kpool - 1) / c->idx_kpool + 1;
        m->idx_scores = (float *)xmalloc((size_t)max_pools * sizeof(float), "idx_scores");
        m->idx_tmp    = (float *)xmalloc((size_t)max_pools * sizeof(float), "idx_tmp");
        m->sel_toks   = (int *)xmalloc((size_t)c->ctx * sizeof(int), "sel_toks");
    }

    hy4_history_init(m, snap);

#ifdef COLI_VULKAN
    /* COLI_VULKAN=1: the routed experts on the Vulkan device's tier and the trunk's matrices there where
     * coli_vk_dense puts them (a device that shares the CPU's RAM keeps them on the CPU while the tier is on;
     * COLI_VK_DENSE decides when set), each uploaded at its first product; the attention's core on the CPU */
    {
        const char *ve = getenv("COLI_VULKAN");
        if (ve && atoi(ve)) {
            const int tier = vkt_wanted() && c->n_routed > 0;
            g_hy4_vk = coli_vk_init_env_tier("hy4_flash", tier);
            if (g_hy4_vk) {
                Mat *tm[HY4_MAX_LAYERS * 24 + 4];
                const int n = hy4_trunk_mats(m, tm);
                size_t dense_b = 0;
                for (int i = 0; i < n; i++) dense_b += tm[i]->nbytes;
                /* the dense chain, decided before the tier so the tier's budget leaves its matrices and caches room */
                g_hy4_vkc = m->dfly ? 0 : coli_vk_chain_decide("hy4_flash", tier, COLI_VK_CHAIN_UNMEASURED);
                if (g_hy4_vkc && !vkc_init()) g_hy4_vkc = 0;
                if (g_hy4_vkc) {   /* its caches: every layer's KV rows and attention matrix, the indexer's keys */
                    for (int l = 0; l < c->n_layers; l++) {
                        const Layer *ly = &m->layers[l];
                        dense_b += (size_t)ly->kv_cap * (c->kv_lora + c->qk_rope) * sizeof(float) +
                                   (size_t)ly->n_head * (c->qk_nope + c->v_dim) * c->kv_lora * 2;
                        if (ly->has_indexer) dense_b += (size_t)c->ctx * 2 * c->idx_head_dim * sizeof(float);
                    }
                }
                if (tier) {
                    xt_use_cuda(0);
                    hy4_xt_start(m, coli_vk_dense() || g_hy4_vkc ? dense_b : 0, 0, est_exp_bytes);
                }
                if (!m->xt_on && !coli_vk_dense()) coli_vk_dense_decide("hy4_flash", 0, 1);   /* no tier after all */
                const int dense = coli_vk_dense();
                for (int i = 0; dense && i < n; i++) tm[i]->vk_try = 1;
                fprintf(stderr, "[VK] hy4_flash: routed experts %s, the trunk's %d matrices %s (%.2f GB)\n",
                        m->xt_on ? "on the Vulkan tier" : "on the CPU", n, dense ? "on the device" : "on the CPU", dense_b / 1e9);
            }
        }
    }
#endif
#ifdef COLI_CUDA
    {
        const char *cu_env = getenv("COLI_CUDA");
        if (cu_env && atoi(cu_env) != 0) {
            int dev = 0;
            const char *gpus = getenv("COLI_GPUS");
            if (gpus && *gpus) dev = atoi(gpus);
            if (coli_cuda_init(&dev, 1)) {
                m->cu_on = 1;
                m->cu_dev = coli_cuda_device_at(0);
                g_hy4_cu_dev = m->cu_dev;
                pthread_t warm_th;   /* hy4_warm_all's, while the trunk goes up (m->xt_defer) */

                size_t free_b = 0, total_b = 0;
                coli_cuda_mem_info(m->cu_dev, &free_b, &total_b);
                /* the CUDA chain's own bytes counted (hy4_chain_plan_bytes, the tier's chain_bytes) and the tier's own reserve
                 * (COLI_VK_TIER_RESERVE_GB) beside them: a small one here for the per-matrix calls' scratch (with 2 GiB and
                 * the chain's 0.6 GB uncounted, 2.7 GB of an RTX PRO 4000 stayed unused, about 1,100 experts) */
                const size_t chain_b = hy4_chain_plan_bytes(m);
                size_t reserve_b = chain_b ? (256ULL << 20) : (2ULL << 30);
                if (total_b > 0 && total_b < (4ULL << 30)) reserve_b = total_b / 4;

                /* Upload resident trunk matrices while free VRAM > reserve */
                Mat *trunk_mats[HY4_MAX_LAYERS * 24 + 4];
                const int n_tm = hy4_trunk_mats(m, trunk_mats);
                /* each trunk matrix's device footprint, its allocations rounded as the allocator rounds them */
                size_t need[HY4_MAX_LAYERS * 24 + 4], dense_b = 0;
                for (int i = 0; i < n_tm; i++) {
                    const Mat *w = trunk_mats[i];
                    const size_t q4 = (size_t)w->rows * (size_t)((w->cols + 1) / 2);
                    need[i] = w->kind == MAT_I4G ? coli_cuda_alloc_footprint(q4) + coli_cuda_alloc_footprint(w->nbytes - q4)
                            : hy4_q8_ok(w)       ? coli_cuda_alloc_footprint(hy4_q8_bytes(w))
                                                 : coli_cuda_alloc_footprint(w->nbytes);
                    dense_b += need[i];
                }
                /* the decode attention on the card (COLI_HY4_CU_ATTN=0 keeps it on the CPU), counted
                 * with the trunk so the tier leaves it room */
                const char *ca = getenv("COLI_HY4_CU_ATTN");
                const int want_attn = !(ca && *ca == '0');
                const int want_q8 = want_attn && hy4_cu_q8_want(m);
                size_t attn_b = 0;
                for (int l = 0; want_attn && l < c->n_layers; l++) attn_b += hy4_cu_attn_bytes(c, &m->layers[l], want_q8);

                if (!m->xt_on) {   /* not Vulkan's already */
                    {   /* the RAM cache's block first, when it holds every expert: the tier's warm start from it */
                        const char *mg = getenv("COLI_HY4_MISS_GPU_SHARE"), *cch = getenv("COLI_CUDA_CHAIN");
                        g_hy4_pin = g_hy4_cu_dev >= 0 && m->cu_on && !(mg && *mg && !(atof(mg) > 0.0)) && !(cch && *cch == '0') &&
                                    hy4_chain_moe_on() && !m->dfly;
                        /* on a thread of its own while the trunk goes up; the tier's warm start after it */
                        m->xt_defer = hy4_warm_all_ok(m) && pthread_create(&warm_th, NULL, hy4_warm_all_th, m) == 0;
                        if (!m->xt_defer) hy4_warm_all(m);
                    }
                    xt_use_cuda(1);
                    hy4_xt_start(m, dense_b + attn_b + reserve_b, chain_b, est_exp_bytes);
                }

                size_t fb = 0, tb = 0;
                for (int i = 0; i < n_tm; i++) {
                    Mat *w = trunk_mats[i];
                    int fmt = 0, gs = 0;
                    const void *wp = NULL;
                    const float *sp = NULL;
                    if (w->cu || !mat_cu_params(w, &fmt, &wp, &sp, &gs)) continue;
                    if (!coli_cuda_mem_info(m->cu_dev, &fb, &tb) || fb <= reserve_b + need[i])
                        continue;
                    uint8_t *q8 = hy4_q8_ok(w) ? hy4_bf16_q8_0(w) : NULL;
                    if (q8) { fmt = 100 + GQ_Q8_0; wp = q8; sp = NULL; gs = 0; }
                    if (coli_cuda_tensor_upload_g(&w->cu, wp, sp, fmt, w->cols, w->rows, m->cu_dev, gs)) {
                        m->cu_trunk_count++;
                        m->cu_trunk_bytes += coli_cuda_tensor_bytes(w->cu);
                        m->cu_trunk_q8 += q8 != NULL;
                    }
                    free(q8);
                }
                if (want_attn) {
                    const double ta = now_s();
                    if (want_q8 ? hy4_cu_q8_init(m) : hy4_cu_attn_init(m))
                        fprintf(stderr, "[hy4] CUDA: the attention on the card%s, %.2f GB (%.1fs)\n",
                                want_q8 ? " (the chain's: Q8_0 KV rows, wk_b and wv_b)" : "", attn_b / 1e9, now_s() - ta);
                    else
                        fprintf(stderr, "[hy4] CUDA: the attention stays on the CPU (its buffers did not fit)\n");
                }
                if (m->xt_defer) {
                    pthread_join(warm_th, NULL);
                    m->xt_defer = 0;
                    hy4_xt_warm(m);
                }
                coli_cuda_mem_info(m->cu_dev, &fb, &tb);
                fprintf(stderr, "[hy4] CUDA: trunk %zu of %d matrices (%.2f of %.2f GB, %d of them bf16 as Q8_0), routed experts %s; "
                        "%.2f GB free\n", m->cu_trunk_count, n_tm, m->cu_trunk_bytes / 1e9, dense_b / 1e9, m->cu_trunk_q8,
                        m->xt_on ? "on the CUDA tier" : "on the CPU", fb / 1e9);
            } else {
                fprintf(stderr, "[hy4] COLI_CUDA=1 requested but CUDA init failed; falling back to CPU\n");
            }
        }
    }
#endif
#ifdef COLI_CUDA
    {   /* the RAM cache page-locked for the CUDA chain's share of the misses (hy4_cuchain.h), on a card with the chain */
        const char *mg = getenv("COLI_HY4_MISS_GPU_SHARE"), *cch = getenv("COLI_CUDA_CHAIN");
        g_hy4_pin = g_hy4_cu_dev >= 0 && m->cu_on && !(mg && *mg && !(atof(mg) > 0.0)) && !(cch && *cch == '0') && hy4_chain_moe_on() && !m->dfly;
    }
#endif
    /* the RAM cache: the history's hottest experts after the card's */
#ifdef COLI_CUDA
    hy4_warm_ram(m, m->xt_warm);
#else
    hy4_warm_ram(m, 0);
#endif
}

#ifdef COLI_CUDA
static void hy4u_release(Model *m);   /* hy4_cuchain.h: the chain's buffers */
#endif
#ifdef COLI_VULKAN
static void hy4v_release(Model *m);   /* hy4_chain.h: the chain's buffers */
#endif
static void model_free(Model *m) {
    if (!m) return;
    Cfg *c = &m->c;
#ifdef COLI_CUDA
    hy4u_release(m);
#endif
#ifdef COLI_VULKAN
    hy4v_release(m);
#endif
#ifdef HY4_XT
    if (m->xt_on) XT(shutdown)();   /* before the device goes (model_free's end) */
#endif
#ifdef COLI_CUDA
    if (m->cu_on) hy4_cu_attn_free(m);
#endif
    if (c->tie_embeddings) {
#ifdef COLI_CUDA
        if (m->lm_head.cu) { coli_cuda_tensor_free(m->lm_head.cu); m->lm_head.cu = NULL; }
#endif
        memset(&m->lm_head, 0, sizeof(m->lm_head));
    } else {
        mat_free(&m->lm_head);
    }
    mat_free(&m->tok_embd);
    mat_free(&m->hc_head_fn);
    free(m->hc_head_base);
    free(m->hc_head_scale);
    free(m->output_norm);
    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        free(ly->attn_norm); free(ly->attn_post_norm); free(ly->attn_sinks);
        free(ly->ffn_norm); free(ly->ffn_post_norm);
        mat_free(&ly->hc_attn_fn); free(ly->hc_attn_base); free(ly->hc_attn_scale);
        mat_free(&ly->hc_ffn_fn);  free(ly->hc_ffn_base);  free(ly->hc_ffn_scale);
        mat_free(&ly->wq_a); free(ly->q_a_norm); mat_free(&ly->wq_b);
        mat_free(&ly->wkv_a_mqa); free(ly->kv_a_norm);
        mat_free(&ly->wk_b); mat_free(&ly->wv_b); mat_free(&ly->wo); mat_free(&ly->wgate);
        mat_free(&ly->idx_k); free(ly->idx_k_norm); mat_free(&ly->idx_v); mat_free(&ly->idx_g);
        free(ly->idx_ape); free(ly->idx_pool_norm); mat_free(&ly->idx_q); mat_free(&ly->idx_proj);
        free(ly->idx_vg); free(ly->idx_pooled);
        mat_free(&ly->eng_kv); free(ly->eng_kv_b); free(ly->eng_gate);
        free(ly->eng_lookup_norm); free(ly->eng_pre_gamma); free(ly->eng_hc_scale);
        mat_free(&ly->ffn_gate); mat_free(&ly->ffn_up); mat_free(&ly->ffn_down);
        mat_free(&ly->router); free(ly->router_bias);
        mat_free(&ly->routed_down); mat_free(&ly->routed_up);
        mat_free(&ly->sh_gate); mat_free(&ly->sh_up); mat_free(&ly->sh_down);
        free(ly->kv_cache);
    }
    ecache_free(&m->ecache);
    engram_free(&m->engram);
    st_destroy(&m->S);
    free(m->tok_history);
    free(m->hc_rows); free(m->rows_cur); free(m->rows_sub); free(m->rows_post);
    free(m->top_id); free(m->top_w); free(m->pair_done); free(m->pair_ix);
    free(m->ex_x); free(m->ex_y); free(m->pair_out); free(m->taken); free((void *)m->dev_rows);
    free(m->x_cur); free(m->x_sub); free(m->hc_flat); free(m->hc_mix);
    free(m->qr); free(m->q_all); free(m->q_abs); free(m->kv_a);
    free(m->attn_out); free(m->attn_gate); free(m->scores);
    free(m->ffn_g); free(m->ffn_u); free(m->ffn_h);
    free(m->router_logits); free(m->latent_in); free(m->latent_acc);
    free(m->eng_r); free(m->eng_kv_out);
    free(m->idx_q_buf); free(m->idx_k_buf); free(m->idx_w_buf); free(m->idx_scores); free(m->idx_tmp); free(m->sel_toks);
    free(m->att_slot); free(m->att_t0); free(m->att_n); free((void *)m->att_list); free(m->att_pos);
#ifdef COLI_CUDA
    if (m->cu_on) coli_cuda_shutdown();
#endif
#ifdef COLI_VULKAN
    if (g_hy4_vk) {   /* the device after its tensors (mat_free), its tier and its chain */
        if (g_hy4_vkc) vkc_shutdown();
        coli_vk_shutdown();
        g_hy4_vk = g_hy4_vkc = 0;
    }
#endif
}

/* ----------------------------------------------------------- forward pass ---- */

static void apply_hc_pre(Model *m, const Mat *fn, const float *scale, const float *base,
                         float *cur_out, float *post_out) {
    const Cfg *c = &m->c;
    const int hc = c->hc_mult, D = c->dim;
    rms_norm(m->hc_flat, m->x_hc, NULL, hc * D, c->rms_norm_eps);
    mat_mul(m->hc_mix, fn, m->hc_flat, 1);
    float pre[HY4_MAX_HC];
    for (int h = 0; h < hc; h++) {
        pre[h]      = sigmoidf(m->hc_mix[h]      * scale[0] + base[h])      + c->hc_eps;
        post_out[h] = sigmoidf(m->hc_mix[hc + h] * scale[1] + base[hc + h]) * c->hc_magnitude + c->hc_eps;
    }
    memset(cur_out, 0, (size_t)D * sizeof(float));
    for (int h = 0; h < hc; h++) {
        const float *xh = m->x_hc + (size_t)h * (size_t)D;
        float w = pre[h];
        for (int d = 0; d < D; d++) cur_out[d] += xh[d] * w;
    }
}

static void apply_hc_post(Model *m, const float *y, const float *post) {
    const int hc = m->c.hc_mult, D = m->c.dim;
    for (int h = 0; h < hc; h++) {
        float *xh = m->x_hc + (size_t)h * (size_t)D;
        float w = post[h];
        for (int d = 0; d < D; d++) xh[d] += y[d] * w;
    }
}

static void apply_hc_head(Model *m, float *cur_out) {
    const Cfg *c = &m->c;
    const int hc = c->hc_mult, D = c->dim;
    rms_norm(m->hc_flat, m->x_hc, NULL, hc * D, c->rms_norm_eps);
    mat_mul(m->hc_mix, &m->hc_head_fn, m->hc_flat, 1);
    memset(cur_out, 0, (size_t)D * sizeof(float));
    for (int h = 0; h < hc; h++) {
        float w = sigmoidf(m->hc_mix[h] * m->hc_head_scale[0] + m->hc_head_base[h]) + c->hc_eps;
        const float *xh = m->x_hc + (size_t)h * (size_t)D;
        for (int d = 0; d < D; d++) cur_out[d] += xh[d] * w;
    }
}

/* The table rows one Engram module reads for the token at `pos`, as Tencent's reference
 * builds them (HYV4FlashEngramLayer.hash_ngrams over build_ngram_tokens). The window is
 * the token and the max_ngram-1 tokens before it, each through the normalizing token map:
 * a position before the first, or an id the map does not cover, reads as the pad token's
 * normalized id. Order k (2..max_ngram) XORs the first k normalized ids, each times its odd
 * multiplier, and every head of that order takes the result modulo its prime, offset to its
 * slice of the one table. The multipliers are drawn so that no product leaves int64, so the
 * mix stays non-negative and the modulo needs no sign fix. `rows` gets n_cols ids. */
static void hy4_engram_rows(const Engram *eg, int module, const int *history, int pos, int64_t *rows) {
    uint64_t norm[HY4_MAX_NGRAM];
    for (int back = 0; back < eg->max_ngram; back++) {
        const int at = pos - back;
        const int id = at >= 0 ? history[at] : -1;
        norm[back] = (uint64_t)(id >= 0 && id < eg->token_map_len ? eg->token_map[id] : eg->pad_id);
    }
    uint64_t mix = norm[0] * eg->mult[module][0];
    int col = 0;
    for (int order = 2; order <= eg->max_ngram; order++) {
        mix ^= norm[order - 1] * eg->mult[module][order - 1];
        for (int head = 0; head < eg->n_heads; head++, col++)
            rows[col] = (int64_t)(mix % eg->primes[module][col]) + (int64_t)eg->offsets[module][col];
    }
}

static void apply_engram(Model *m, Layer *ly, int pos) {
    Engram *eg = &m->engram;
    const Cfg *c = &m->c;
    const int e = ly->engram_idx;
    const int hdim = eg->head_dim;
    const int hc = c->hc_mult, D = c->dim;

    /* The reference masks the Engram output where the token is the pad token (and a
     * picture's position, which this engine does not feed): nothing is added there. */
    if (c->engram_pad_token >= 0 && m->tok_history[pos] == c->engram_pad_token) return;
    if (m->tok_history[pos] == c->image_token_id) return;   /* a picture's token owns no n-gram either */

    int64_t rows[HY4_MAX_EHEADS];
    hy4_engram_rows(eg, e, m->tok_history, pos, rows);
    const int64_t table_rows = eg->table->nbytes / eg->row_bytes;
    for (int col = 0; col < eg->n_cols; col++) {
        /* SEC: primes and offsets come from hy4_engram.json; a row past the table would
         * read whatever the file holds there. */
        if (rows[col] < 0 || rows[col] >= table_rows) {
            fprintf(stderr, "[hy4] engram row %lld is outside the table (%lld rows): "
                            "hy4_engram.json does not describe this checkpoint\n",
                    (long long)rows[col], (long long)table_rows);
            exit(1);
        }
        float *dst = m->eng_r + (size_t)col * (size_t)hdim;
        engram_read_row(eg, rows[col], dst);
        rms_norm(dst, dst, ly->eng_lookup_norm + (size_t)col * (size_t)hdim, hdim, HY4_ENGRAM_EPS);
    }

    /* Fused key/value projection + bias */
    mat_mul(m->eng_kv_out, &ly->eng_kv, m->eng_r, 1);
    for (int i = 0; i < (hc + 1) * D; i++) m->eng_kv_out[i] += ly->eng_kv_b[i];

    const float *val = m->eng_kv_out + (size_t)hc * (size_t)D;
    float *signal = m->x_sub; /* reuse scratch [D] */
    rms_norm(signal, val, ly->eng_pre_gamma, D, HY4_ENGRAM_EPS);

    float inv_sqrt_d = 1.0f / sqrtf((float)D);
    float *nx = m->x_cur; /* scratch [D] */
    float *nk = m->ffn_h; /* scratch [D] */
    for (int h = 0; h < hc; h++) {
        float *xh = m->x_hc + (size_t)h * (size_t)D;
        const float *kh = m->eng_kv_out + (size_t)h * (size_t)D;
        const float *egw = ly->eng_gate + (size_t)h * (size_t)D;
        const float *hsc = ly->eng_hc_scale + (size_t)h * (size_t)D;
        rms_norm(nx, xh, NULL, D, HY4_ENGRAM_EPS);
        rms_norm(nk, kh, NULL, D, HY4_ENGRAM_EPS);
        double dot = 0.0;
        for (int d = 0; d < D; d++) dot += (double)nx[d] * (double)nk[d] * (double)egw[d];
        float fd = (float)dot * inv_sqrt_d;
        float mag = sqrtf(fabsf(fd) > 1e-6f ? fabsf(fd) : 1e-6f);
        float gate = sigmoidf(fd < 0.0f ? -mag : mag);
        for (int d = 0; d < D; d++) xh[d] += signal[d] * (gate + hsc[d]);
    }
}

/* Compressed DSA Indexer: updates pooled keys and fills sel_toks[0..n_sel-1]. */
static int run_compressed_indexer(Model *m, Layer *ly, const float *cur, const float *qr,
                                  int pos, float freq_base) {
    const Cfg *c = &m->c;
    const int n_idx = c->idx_head_dim, n_ih = c->idx_n_heads, kpool = c->idx_kpool;
    const int n_nope = n_idx - c->qk_rope;

    /* iq = qr @ idx_q^T -> [n_ih, n_idx], rotate trailing qk_rope dims */
    mat_mul(m->idx_q_buf, &ly->idx_q, qr, 1);
    for (int h = 0; h < n_ih; h++)
        rope_3d(m->idx_q_buf + (size_t)h * (size_t)n_idx + n_nope, c->qk_rope, m->rpos[pos], freq_base, c->mrope);

    /* ik = rms_norm(cur @ idx_k^T, idx_k_norm) */
    mat_mul(m->idx_k_buf, &ly->idx_k, cur, 1);
    rms_norm(m->idx_k_buf, m->idx_k_buf, ly->idx_k_norm, n_idx, c->rms_norm_eps);

    /* iv, ig stored at idx_vg[pos] */
    float *vg = ly->idx_vg + (size_t)pos * (size_t)(2 * n_idx);
    mat_mul(vg,         &ly->idx_v, m->idx_k_buf, 1);
    mat_mul(vg + n_idx, &ly->idx_g, m->idx_k_buf, 1);

    /* Pool any newly completed group of kpool tokens */
    int n_complete = (pos + 1) / kpool;
    while (ly->idx_n_pooled < n_complete) {
        int g = ly->idx_n_pooled;
        float *dst = ly->idx_pooled + (size_t)g * (size_t)n_idx;
        for (int d = 0; d < n_idx; d++) {
            float lmax = -1e30f;
            float lg[16];
            for (int k = 0; k < kpool; k++) {
                const float *vgt = ly->idx_vg + (size_t)(g * kpool + k) * (size_t)(2 * n_idx);
                lg[k] = vgt[n_idx + d] + ly->idx_ape[k * n_idx + d];
                if (lg[k] > lmax) lmax = lg[k];
            }
            float denom = 0.0f;
            for (int k = 0; k < kpool; k++) { lg[k] = expf(lg[k] - lmax); denom += lg[k]; }
            float acc = 0.0f;
            for (int k = 0; k < kpool; k++) {
                const float *vgt = ly->idx_vg + (size_t)(g * kpool + k) * (size_t)(2 * n_idx);
                acc += (lg[k] / denom) * vgt[d];
            }
            dst[d] = acc;
        }
        rms_norm(dst, dst, ly->idx_pool_norm, n_idx, c->rms_norm_eps);
        rope_3d(dst + n_nope, c->qk_rope, m->rpos[g * kpool], freq_base, c->mrope);   /* its first slot's position */
        ly->idx_n_pooled++;
    }

    /* History groups strictly before current group */
    int cur_g = pos / kpool;
    int n_hist = cur_g;
    int max_hist_keep = c->idx_topk / kpool - (c->idx_select_tail ? 1 : 0);
    if (max_hist_keep < 0) max_hist_keep = 0;

    if (n_hist <= max_hist_keep) {
        /* Every causal token fits in the budget */
        for (int t = 0; t <= pos; t++) m->sel_toks[t] = t;
        return pos + 1;
    }

    /* Score each history group */
    mat_mul(m->idx_w_buf, &ly->idx_proj, cur, 1);
    float w_scale = 1.0f / sqrtf((float)(n_idx * n_ih));
    for (int h = 0; h < n_ih; h++) m->idx_w_buf[h] *= w_scale;

    #pragma omp parallel for schedule(static) if (n_hist > 256)
    for (int g = 0; g < n_hist; g++) {
        const float *pk = ly->idx_pooled + (size_t)g * (size_t)n_idx;
        float sc = 0.0f;
        for (int h = 0; h < n_ih; h++) {
            const float *qh = m->idx_q_buf + (size_t)h * (size_t)n_idx;
            float dot = 0.0f;
            for (int d = 0; d < n_idx; d++) dot += qh[d] * pk[d];
            if (dot > 0.0f) sc += dot * m->idx_w_buf[h];
        }
        m->idx_scores[g] = sc;
    }

    /* The max_hist_keep best groups, a higher score first and the earlier group on a tie (what
     * picking the best one at a time gives): the k-th best score by selection, then every group
     * above it and the earliest of those equal to it. Linear in the groups, not k times them. */
    int n_sel = 0;
    const int keep = max_hist_keep < n_hist ? max_hist_keep : n_hist;
    float thr = -INFINITY;
    if (keep > 0) {
        float *v = m->idx_tmp;
        memcpy(v, m->idx_scores, (size_t)n_hist * sizeof(float));
        int lo = 0, hi = n_hist - 1;
        const int want = keep - 1;            /* the index of the k-th largest, descending */
        while (lo < hi) {
            const float pv = v[lo + (hi - lo) / 2];
            int i = lo, j = hi;
            while (i <= j) {
                while (v[i] > pv) i++;
                while (v[j] < pv) j--;
                if (i <= j) { float t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; }
            }
            if (want <= j) hi = j; else if (want >= i) lo = i; else break;
        }
        thr = v[want];
    }
    int above = 0;
    for (int g = 0; g < n_hist; g++) above += m->idx_scores[g] > thr;
    int ties = keep - above;
    for (int g = 0; g < n_hist && keep > 0; g++) {
        const float sc = m->idx_scores[g];
        if (sc > thr || (sc == thr && ties-- > 0))
            for (int k = 0; k < kpool; k++) m->sel_toks[n_sel++] = g * kpool + k;
    }

    /* Force current group tail */
    if (c->idx_select_tail) {
        for (int t = cur_g * kpool; t <= pos; t++) m->sel_toks[n_sel++] = t;
    }
    return n_sel;
}

/* Attention for S consecutive rows at positions pos0.. (cur, out: [S][dim]). The projections
 * run over all S rows at once; then row by row, in order, the RoPE, the KV write and the rows
 * each attends (the indexer), so row s sees the KV of rows < s exactly as a token-by-token pass
 * would; then the attention itself, all S rows in one call on the card (COLI_CUDA, the same bits
 * whatever S) or row by row on the CPU. Each projection row is its own dot (the CPU kernels
 * quantize and reduce a row on its own), so S rows give the bits of S single-row calls on the CPU. */
static void apply_attention(Model *m, Layer *ly, const float *cur, float *out, int pos0, int S) {
    const Cfg *c = &m->c;
    const int nh = ly->n_head;
    const int kv_lora = c->kv_lora, qk_nope = c->qk_nope, qk_rope = c->qk_rope;
    const int qk_dim = c->qk_dim, v_dim = c->v_dim;
    const int kv_stride = kv_lora + qk_rope;
    const float freq_base = ly->is_swa ? c->rope_theta_swa : c->rope_theta_sparse;
    const float kq_scale = 1.0f / sqrtf((float)qk_dim);
    const int attn_w = nh * v_dim;

    /* 1. Q projections + norm, 2. KV latent: every row */
    mat_mul(m->qr, &ly->wq_a, cur, S);
    for (int s = 0; s < S; s++)
        rms_norm(m->qr + (size_t)s * c->q_lora, m->qr + (size_t)s * c->q_lora, ly->q_a_norm, c->q_lora, c->rms_norm_eps);
    mat_mul(m->q_all, &ly->wq_b, m->qr, S);
    mat_mul(m->kv_a, &ly->wkv_a_mqa, cur, S);

    /* Per row, in order: its KV row written, q's RoPE and the rows it attends (the indexer pools
     * and scores the rows before it, so row s sees the cache as a token-by-token pass would). */
    for (int s = 0; s < S; s++) {
        const int pos = pos0 + s;
        const float *cur_s = cur + (size_t)s * c->dim;
        float *qr = m->qr + (size_t)s * c->q_lora;
        float *q_all = m->q_all + (size_t)s * (size_t)nh * (size_t)qk_dim;
        float *kv_a = m->kv_a + (size_t)s * (size_t)kv_stride;
        rms_norm(kv_a, kv_a, ly->kv_a_norm, kv_lora, c->rms_norm_eps);
        rope_3d(kv_a + kv_lora, qk_rope, m->rpos[pos], freq_base, c->mrope);
        const int slot = ly->is_swa ? (pos % ly->kv_cap) : pos;
        m->att_slot[s] = slot;
        memcpy(ly->kv_cache + (size_t)slot * (size_t)kv_stride, kv_a, (size_t)kv_stride * sizeof(float));
        for (int h = 0; h < nh; h++) rope_3d(q_all + (size_t)h * (size_t)qk_dim + qk_nope, qk_rope, m->rpos[pos], freq_base, c->mrope);
        if (ly->is_swa) {
            const int t0 = pos - c->sliding_window + 1 > 0 ? pos - c->sliding_window + 1 : 0;
            m->att_t0[s] = t0; m->att_n[s] = pos - t0 + 1; m->att_list[s] = NULL;
        } else if (ly->has_indexer) {
            const int n = run_compressed_indexer(m, ly, cur_s, qr, pos, freq_base);
            int *dst = m->att_pos + (size_t)s * (size_t)m->att_cap;
            if (n > m->att_cap) { fprintf(stderr, "[hy4] the indexer chose %d rows, past %d\n", n, m->att_cap); exit(1); }
            memcpy(dst, m->sel_toks, (size_t)n * sizeof(int));
            m->att_t0[s] = 0; m->att_n[s] = n; m->att_list[s] = dst;
        } else {
            m->att_t0[s] = 0; m->att_n[s] = pos + 1; m->att_list[s] = NULL;
        }
        const int di = m->dfly ? m->dfly_layer_of[ly - m->layers] : -1;
        if (di >= 0 && m->dfly_from >= 0 && s >= m->dfly_from && s - m->dfly_from < HY4_DFLY_W) {
            /* the drafter reads this layer's rows as this row chose them */
            const int r = s - m->dfly_from, n = m->att_n[s] < m->att_cap ? m->att_n[s] : m->att_cap;
            int *dst = m->dfly_sel + ((size_t)di * HY4_DFLY_W + (size_t)r) * (size_t)m->att_cap;
            for (int i = 0; i < n; i++) dst[i] = m->att_list[s] ? m->att_list[s][m->att_n[s] - n + i] : m->att_t0[s] + m->att_n[s] - n + i;
            m->dfly_sel_n[(size_t)di * HY4_DFLY_W + (size_t)r] = n;
        }
    }

    int done = 0;   /* the card computed every row's attention */
#ifdef COLI_CUDA
    if (m->cu_attn) {
        int fits = 1;
        for (int s = 0; s < S && fits; s++) fits = m->att_n[s] <= HY4_CU_ATTN_MAX;
        if (fits) {   /* 64 rows a call: the card's scratch holds a group's scores, not a chunk's */
            done = 1;
            for (int g0 = 0; g0 < S && done; g0 += HY4_CU_ATTN_ROWS) {
                const int gn = S - g0 < HY4_CU_ATTN_ROWS ? S - g0 : HY4_CU_ATTN_ROWS;
                int o = 0;
                m->cu_offs[0] = 0;
                for (int s = 0; s < gn; s++) {
                    const int *lst = m->att_list[g0 + s];
                    for (int i = 0; i < m->att_n[g0 + s]; i++) {
                        const int t = lst ? lst[i] : m->att_t0[g0 + s] + i;
                        m->cu_idx[o++] = ly->is_swa ? (t % ly->kv_cap) : t;
                    }
                    m->cu_offs[s + 1] = o;
                }
                done = coli_cuda_hy4_attention(m->cu_dev, m->attn_out + (size_t)g0 * (size_t)attn_w,
                                               m->q_all + (size_t)g0 * (size_t)nh * (size_t)qk_dim, gn,
                                               m->kv_a + (size_t)g0 * (size_t)kv_stride, m->att_slot + g0, gn,
                                               m->cu_idx, m->cu_offs, ly->cu_attn_w, ly->cu_attn_kv, ly->cu_attn_sinks,
                                               nh, qk_nope, qk_rope, v_dim, kv_lora, kq_scale);
            }
            if (!done) {
                fprintf(stderr, "[hy4] CUDA attention failed at position %d: the CPU's from here on\n", pos0);
                m->cu_attn = 0;
            }
        } else {   /* a row attends more than the card takes: the CPU's, the card's KV rows kept whole */
            for (int s = 0; s < S && m->cu_attn; s++)
                if (!coli_cuda_pipe_upload(m->cu_dev, ly->cu_attn_kv + (size_t)m->att_slot[s] * (size_t)kv_stride,
                                           m->kv_a + (size_t)s * (size_t)kv_stride, (size_t)kv_stride * sizeof(float))) {
                    fprintf(stderr, "[hy4] CUDA attention: a KV row did not reach the card: the CPU's from here on\n");
                    m->cu_attn = 0;
                }
        }
    }
#endif

    for (int s = 0; !done && s < S; s++) {
    const float *q_all = m->q_all + (size_t)s * (size_t)nh * (size_t)qk_dim;
    float *attn_out = m->attn_out + (size_t)s * (size_t)attn_w;
    const int n_att = m->att_n[s], t_start = m->att_t0[s];
    const int *att_list = m->att_list[s];
    /* Dequant/multiply wk_b per head: q_abs[h, r] = dot(wk_b[h, r, :], q_nope[h, :]) */
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) {
        const float *qn = q_all + (size_t)h * (size_t)qk_dim;
        float *qa = m->q_abs + (size_t)h * (size_t)kv_lora;
        if (ly->wk_b.kind == MAT_F32) {
            const float *wb = ly->wk_b.f32 + (size_t)h * (size_t)kv_lora * (size_t)qk_nope;
            for (int r = 0; r < kv_lora; r++) {
                const float *row = wb + (size_t)r * (size_t)qk_nope;
                float a = 0.0f;
                for (int d = 0; d < qk_nope; d++) a += row[d] * qn[d];
                qa[r] = a;
            }
        } else if (mat_bf16_row(&ly->wk_b, 0)) {
            for (int r = 0; r < kv_lora; r++) qa[r] = dot_bf16(mat_bf16_row(&ly->wk_b, h * kv_lora + r), qn, qk_nope);
        } else {
            float row_buf[512];
            for (int r = 0; r < kv_lora; r++) {
                mat_get_row(row_buf, &ly->wk_b, h * kv_lora + r);
                float a = 0.0f;
                for (int d = 0; d < qk_nope; d++) a += row_buf[d] * qn[d];
                qa[r] = a;
            }
        }
    }

    /* 5. Multi-head absorbed MLA attention with learnable sink + v_b projection */
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) {
        const float *qa  = m->q_abs + (size_t)h * (size_t)kv_lora;
        const float *qpe = q_all + (size_t)h * (size_t)qk_dim + qk_nope;
        float sink = ly->attn_sinks[h];
        float lmax = sink;

        float *sc_loc = (float *)xmalloc((size_t)(n_att > 0 ? n_att : 1) * sizeof(float), "sc_loc");
        for (int i = 0; i < n_att; i++) {
            int t = att_list ? att_list[i] : (t_start + i);
            int ts = ly->is_swa ? (t % ly->kv_cap) : t;
            const float *kc = ly->kv_cache + (size_t)ts * (size_t)kv_stride;
            const float *kp = kc + kv_lora;
            float dot = 0.0f;
            for (int r = 0; r < kv_lora; r++) dot += qa[r] * kc[r];
            for (int r = 0; r < qk_rope; r++) dot += qpe[r] * kp[r];
            float sv = dot * kq_scale;
            sc_loc[i] = sv;
            if (sv > lmax) lmax = sv;
        }

        double denom = exp((double)(sink - lmax));
        for (int i = 0; i < n_att; i++) {
            float e = expf(sc_loc[i] - lmax);
            sc_loc[i] = e;
            denom += (double)e;
        }
        float inv_d = (float)(1.0 / denom);

        float o_lat[1024];
        memset(o_lat, 0, (size_t)kv_lora * sizeof(float));
        for (int i = 0; i < n_att; i++) {
            float p = sc_loc[i] * inv_d;
            int t = att_list ? att_list[i] : (t_start + i);
            int ts = ly->is_swa ? (t % ly->kv_cap) : t;
            const float *kc = ly->kv_cache + (size_t)ts * (size_t)kv_stride;
            for (int r = 0; r < kv_lora; r++) o_lat[r] += p * kc[r];
        }
        free(sc_loc);

        /* Project o_lat through wv_b[h]: [v_dim, kv_lora] */
        float *ah = attn_out + (size_t)h * (size_t)v_dim;
        if (ly->wv_b.kind == MAT_F32) {
            const float *vb = ly->wv_b.f32 + (size_t)h * (size_t)v_dim * (size_t)kv_lora;
            for (int v = 0; v < v_dim; v++) {
                const float *row = vb + (size_t)v * (size_t)kv_lora;
                float a = 0.0f;
                for (int r = 0; r < kv_lora; r++) a += row[r] * o_lat[r];
                ah[v] = a;
            }
        } else if (mat_bf16_row(&ly->wv_b, 0)) {
            for (int v = 0; v < v_dim; v++) ah[v] = dot_bf16(mat_bf16_row(&ly->wv_b, h * v_dim + v), o_lat, kv_lora);
        } else {
            float row_buf[1024];
            for (int v = 0; v < v_dim; v++) {
                mat_get_row(row_buf, &ly->wv_b, h * v_dim + v);
                float a = 0.0f;
                for (int r = 0; r < kv_lora; r++) a += row_buf[r] * o_lat[r];
                ah[v] = a;
            }
        }
    }
    }
    /* 6. Elementwise sigmoid output gate */
    mat_mul(m->attn_gate, &ly->wgate, cur, S);
    for (size_t i = 0; i < (size_t)S * (size_t)attn_w; i++) m->attn_out[i] *= sigmoidf(m->attn_gate[i]);

    /* 7. Output projection + sandwich post-norm */
    mat_mul(out, &ly->wo, m->attn_out, S);
    for (int s = 0; s < S; s++)
        rms_norm(out + (size_t)s * c->dim, out + (size_t)s * c->dim, ly->attn_post_norm, c->dim, c->rms_norm_eps);
}

/* h = silu(g) * u over n values, the gate clamped from above and up to [-limit, limit] first
 * when limit > 0 (Hy4's routed experts) */
static void swiglu_clamped(float *h, const float *g, const float *u, size_t n, float limit) {
    for (size_t i = 0; i < n; i++) {
        float gv = g[i], uv = u[i];
        if (limit > 0.0f) {
            if (gv >  limit) gv =  limit;
            if (uv >  limit) uv =  limit;
            if (uv < -limit) uv = -limit;
        }
        h[i] = siluf(gv) * uv;
    }
}

/* One routed expert on n rows x[n][lat] -> y[n][lat] on the CPU, from the RAM LRU. */
static void expert_rows(Model *m, int layer, int e, const float *x, int n, float *y) {
    const Cfg *c = &m->c;
    ExpSlot *ex = ecache_get(&m->ecache, &m->S, layer, e);
    mat_mul(m->ffn_g, &ex->gate, x, n);
    mat_mul(m->ffn_u, &ex->up,   x, n);
    swiglu_clamped(m->ffn_h, m->ffn_g, m->ffn_u, (size_t)n * (size_t)c->moe_inter, c->swiglu_limit);
    mat_mul(y, &ex->down, m->ffn_h, n);
}

/* A decode step's CPU experts, nu of them all reading the one row x: every gate and up row of all of them in one
 * parallel region and every down row in a second, a row's dot through gq_row_all on the file's blocks (glm53.c's
 * decode), one expert alone too (expert_rows took 178 us where this takes 90 on Hy4.1 ISTA). Before, each
 * expert's three products were three parallel regions of their own, about a thousand a
 * token of 1536-row matrices with one input row each: their start and join outweighed the work. out[u] gets expert
 * eids[u]'s latent row, the bits of expert_rows (each output row the same dot). 0 when an expert is not a GGUF's in
 * a type the integer kernels take: nothing written, the caller's loop runs. */
#if HY4P_ON
/* hy4_cpu_experts_row's three phases on the pool (hy4_pool.h): gate and up rows, an expert's SwiGLU and its rows'
 * quantization, down rows; HY4_ROW_CHUNK rows a task, as OpenMP's schedule took them */
#define HY4_ROW_CHUNK 16
static Hy4Pool *g_hy4_pool;
static int g_hy4_pool_state;   /* 0 not yet, 1 on, -1 off */
typedef struct {
    Model *m; ExpSlot **ex; int nu, D, F; gq_act *ax, *ad; float *sg, *su, *h, *out; volatile int bad;
} Hy4RowJob;
static void hy4_rows_gu(void *ctx, int task) {
    Hy4RowJob *j = (Hy4RowJob *)ctx;
    const int F = j->F, D = j->D;
    const long r0 = (long)task * HY4_ROW_CHUNK, r1 = r0 + HY4_ROW_CHUNK < (long)j->nu * 2 * F ? r0 + HY4_ROW_CHUNK : (long)j->nu * 2 * F;
    for (long r = r0; r < r1; r++) {
        const int u = (int)(r / (2 * F)), rr = (int)(r % (2 * F)), k = rr >= F, o = k ? rr - F : rr;
        const Mat *w = k ? &j->ex[u]->up : &j->ex[u]->gate;
        const int t = coli_ggml_view_type(&w->gg);
        gq_row_all((k ? j->su : j->sg) + (size_t)u * F + o, F, j->ax, (const uint8_t *)w->gg.data + (size_t)o * (size_t)gq_row_bytes(t, D), t, D);
    }
}
static void hy4_rows_act(void *ctx, int u) {
    Hy4RowJob *j = (Hy4RowJob *)ctx;
    const size_t F = (size_t)j->F;
    swiglu_clamped(j->h + (size_t)u * F, j->sg + (size_t)u * F, j->su + (size_t)u * F, F, j->m->c.swiglu_limit);
    if (gq_act_set(&j->ad[u], j->h + (size_t)u * F, 1, j->F)) j->bad = 1;
}
static void hy4_rows_dn(void *ctx, int task) {
    Hy4RowJob *j = (Hy4RowJob *)ctx;
    const int F = j->F, D = j->D;
    const long r0 = (long)task * HY4_ROW_CHUNK, r1 = r0 + HY4_ROW_CHUNK < (long)j->nu * D ? r0 + HY4_ROW_CHUNK : (long)j->nu * D;
    for (long r = r0; r < r1; r++) {
        const int u = (int)(r / D), o = (int)(r % D);
        const int t = coli_ggml_view_type(&j->ex[u]->down.gg);
        gq_row_all(j->out + (size_t)u * D + o, D, &j->ad[u], (const uint8_t *)j->ex[u]->down.gg.data + (size_t)o * (size_t)gq_row_bytes(t, F), t, F);
    }
}
#endif
/* the decode steps' CPU experts alone (hy4_cpu_experts_row, the chains' report): calls, experts, ms in all, ms of the
 * gate and up rows, of the SwiGLU and its quantization, of the down rows */
static double g_hy4_cx[6];
static int hy4_cpu_experts_row(Model *m, int layer_idx, const float *x, const int *eids, int nu, float *out) {
    const Cfg *c = &m->c;
    const double tx0 = now_s();
    const int D = c->routed_latent > 0 ? c->routed_latent : c->dim, F = c->moe_inter;
    if (nu < 1 || nu > 64 || (size_t)nu * F > (size_t)m->rows_cap * (size_t)(c->inter > F ? c->inter : F)) return 0;
    ExpSlot *ex[64];
    int ok = 1, n = 0;
    for (; n < nu && ok; n++) {
        ex[n] = ecache_get(&m->ecache, &m->S, layer_idx, eids[n]);
        ok = ex[n] && ex[n]->gate.kind == MAT_GGML && ex[n]->up.kind == MAT_GGML && ex[n]->down.kind == MAT_GGML &&
             ex[n]->gate.rows == F && ex[n]->gate.cols == D && ex[n]->up.rows == F && ex[n]->up.cols == D &&
             ex[n]->down.rows == D && ex[n]->down.cols == F &&
             gq_int_ok(coli_ggml_view_type(&ex[n]->gate.gg), D) && gq_int_ok(coli_ggml_view_type(&ex[n]->up.gg), D) &&
             gq_int_ok(coli_ggml_view_type(&ex[n]->down.gg), F);
        if (ex[n]) ex[n]->pin++;   /* no eviction while the others are read */
    }
    gq_act ax, ad[64];
    memset(&ax, 0, sizeof ax);
    memset(ad, 0, sizeof ad);
    ok = ok && !gq_act_set(&ax, x, 1, D);
    float *sg = m->ffn_g, *su = m->ffn_u, *h = m->ffn_h;
#if HY4P_ON
    if (ok && g_hy4_pool_state == 0) { g_hy4_pool = hy4p_new(); g_hy4_pool_state = g_hy4_pool ? 1 : -1;
        if (g_hy4_pool) fprintf(stderr, "[hy4] CPU experts: %d workers, one a physical core (the step's thread on CPU %d too; "
                                        "COLI_HY4_CPU_POOL=0: OpenMP)\n", g_hy4_pool->n, g_hy4_pool->host_cpu); }
    if (ok && g_hy4_pool) {
        Hy4RowJob j = {m, ex, nu, D, F, &ax, ad, sg, su, h, out, 0};
        const double tg = now_s();
        hy4p_run(g_hy4_pool, hy4_rows_gu, &j, (int)(((long)nu * 2 * F + HY4_ROW_CHUNK - 1) / HY4_ROW_CHUNK));
        const double ta = now_s();
        hy4p_run(g_hy4_pool, hy4_rows_act, &j, nu);
        ok = !j.bad;
        const double td = now_s();
        if (ok) hy4p_run(g_hy4_pool, hy4_rows_dn, &j, (int)(((long)nu * D + HY4_ROW_CHUNK - 1) / HY4_ROW_CHUNK));
        const double te = now_s();
        gq_act_free(&ax);
        for (int u = 0; u < nu; u++) gq_act_free(&ad[u]);
        for (int u = 0; u < n; u++) if (ex[u] && ex[u]->pin > 0) ex[u]->pin--;
        g_hy4_cx[0] += 1; g_hy4_cx[1] += nu; g_hy4_cx[2] += (now_s() - tx0) * 1e3;
        g_hy4_cx[3] += (ta - tg) * 1e3; g_hy4_cx[4] += (td - ta) * 1e3; g_hy4_cx[5] += (te - td) * 1e3;
        return ok;
    }
#endif
    if (ok) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (long r = 0; r < (long)nu * 2 * F; r++) {
            const int u = (int)(r / (2 * F)), rr = (int)(r % (2 * F)), k = rr >= F, o = k ? rr - F : rr;
            const Mat *w = k ? &ex[u]->up : &ex[u]->gate;
            const int t = coli_ggml_view_type(&w->gg);
            gq_row_all((k ? su : sg) + (size_t)u * F + o, F, &ax, (const uint8_t *)w->gg.data + (size_t)o * (size_t)gq_row_bytes(t, D), t, D);
        }
        for (int u = 0; u < nu; u++) swiglu_clamped(h + (size_t)u * F, sg + (size_t)u * F, su + (size_t)u * F, (size_t)F, c->swiglu_limit);
        for (int u = 0; u < nu && ok; u++) ok = !gq_act_set(&ad[u], h + (size_t)u * F, 1, F);
    }
    if (ok) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (long r = 0; r < (long)nu * D; r++) {
            const int u = (int)(r / D), o = (int)(r % D);
            const int t = coli_ggml_view_type(&ex[u]->down.gg);
            gq_row_all(out + (size_t)u * D + o, D, &ad[u], (const uint8_t *)ex[u]->down.gg.data + (size_t)o * (size_t)gq_row_bytes(t, F), t, F);
        }
    }
    gq_act_free(&ax);
    for (int u = 0; u < nu; u++) gq_act_free(&ad[u]);
    for (int u = 0; u < n; u++) if (ex[u] && ex[u]->pin > 0) ex[u]->pin--;
    return ok;
}

/* The routed experts of S rows of rin (latent rows) as m->top_id and m->top_w route them, into
 * m->latent_acc. */
/* where a step's routed experts spend the host's time (the chains' report): the tier's issue, the RAM cache's misses
 * read, the CPU's experts, the wait for the tier's batch, the experts offered to the tier after */
static double g_hy4_rt[5];
static void hy4_routed(Model *m, int layer_idx, const float *rin, int S, int k_act) {
    const Cfg *c = &m->c;
    double tr = now_s(), tn;
    const int lat_w = c->routed_latent > 0 ? c->routed_latent : c->dim;
    /* Routed experts, grouped: each expert the S rows picked runs once on all its rows (its
     * weights read once a chunk, not once a row), in the order the pairs first name it (a
     * single row: its routing order, as before). Each (row, rank) keeps its own output. */
    const int np = S * k_act;
    int ndev = 0;
#ifdef HY4_XT
    /* the tier's resident experts: one batch for the whole step, on the device while the
     * CPU computes the rest (one step in flight: joined before the next layer's issue) */
    if (m->xt_on) ndev = XT(issue)(layer_idx, rin, S, k_act, m->top_id, m->taken);
#endif
    tn = now_s(); g_hy4_rt[0] += tn - tr; tr = tn;
    for (int p = 0; p < np; p++) m->pair_done[p] = ndev ? m->taken[p] : 0;
    {   /* the CPU's experts of this step, their misses read together */
        int want[64], nw = 0;
        for (int p = 0; p < np && nw < 64; p++) if (!m->pair_done[p]) want[nw++] = m->top_id[p];
        if (nw) ecache_prefetch(&m->ecache, &m->S, layer_idx, want, nw);
    }
    tn = now_s(); g_hy4_rt[1] += tn - tr; tr = tn;
    if (S == 1) {   /* a decode step: its CPU experts at once (hy4_cpu_experts_row), when the forms allow */
        int eids[64], nu = 0;
        for (int p = 0; p < np && nu < 64; p++) if (!m->pair_done[p]) eids[nu++] = m->top_id[p];
        if (nu > 0 && hy4_cpu_experts_row(m, layer_idx, rin, eids, nu, m->ex_y)) {
            for (int p = 0; p < np; p++) {
                if (m->pair_done[p]) continue;
                int u = 0;
                while (eids[u] != m->top_id[p]) u++;
                memcpy(m->pair_out + (size_t)p * (size_t)lat_w, m->ex_y + (size_t)u * (size_t)lat_w, (size_t)lat_w * sizeof(float));
                m->pair_done[p] = 1;
            }
        }
    }
    for (int p = 0; p < np; p++) {
        if (m->pair_done[p]) continue;
        const int e = m->top_id[p];
        int ne = 0;
        for (int q = p; q < np; q++) {
            if (m->pair_done[q] || m->top_id[q] != e) continue;
            m->pair_done[q] = 1;
            m->pair_ix[ne] = q;
            memcpy(m->ex_x + (size_t)ne * (size_t)lat_w, rin + (size_t)(q / k_act) * (size_t)lat_w, (size_t)lat_w * sizeof(float));
            ne++;
        }
        expert_rows(m, layer_idx, e, m->ex_x, ne, m->ex_y);
        for (int j = 0; j < ne; j++)
            memcpy(m->pair_out + (size_t)m->pair_ix[j] * (size_t)lat_w, m->ex_y + (size_t)j * (size_t)lat_w, (size_t)lat_w * sizeof(float));
    }
    tn = now_s(); g_hy4_rt[2] += tn - tr; tr = tn;
#ifdef HY4_XT
    if (ndev && !XT(join)(m->dev_rows)) {   /* the batch failed (the tier stops): those pairs on the CPU */
        for (int p = 0; p < np; p++) m->pair_done[p] = !m->taken[p];
        for (int p = 0; p < np; p++) {
            if (m->pair_done[p]) continue;
            m->pair_done[p] = 1;
            memcpy(m->ex_x, rin + (size_t)(p / k_act) * (size_t)lat_w, (size_t)lat_w * sizeof(float));
            expert_rows(m, layer_idx, m->top_id[p], m->ex_x, 1, m->pair_out + (size_t)p * (size_t)lat_w);
        }
        ndev = 0;
    }
    tn = now_s(); g_hy4_rt[3] += tn - tr; tr = tn;
    for (int p = 0; ndev && p < np; p++)
        if (m->taken[p]) memcpy(m->pair_out + (size_t)p * (size_t)lat_w, m->dev_rows[p], (size_t)lat_w * sizeof(float));
    /* the CPU's experts still in RAM, offered to the tier now that nothing is in flight */
    for (int p = 0; m->xt_on && p < np; p++) {
        if (ndev && m->taken[p]) continue;
        int first = 1;
        for (int q = 0; q < p && first; q++) first = m->top_id[q] != m->top_id[p] || (ndev && m->taken[q]);
        ExpSlot *ex = first ? ecache_find(&m->ecache, layer_idx, m->top_id[p]) : NULL;
        if (ex) hy4_tier_note(layer_idx, m->top_id[p], ex);
    }
#endif
    /* each row's sum in its own routing order: a row's bits never depend on its chunk */
    for (int s = 0; s < S; s++) {
        float *acc = m->latent_acc + (size_t)s * (size_t)lat_w;
        memset(acc, 0, (size_t)lat_w * sizeof(float));
        for (int k = 0; k < k_act; k++) {
            const float w = m->top_w[(size_t)s * k_act + k];
            const float *y = m->pair_out + ((size_t)s * k_act + k) * (size_t)lat_w;
            for (int d = 0; d < lat_w; d++) acc[d] += w * y[d];
        }
    }
    g_hy4_rt[4] += now_s() - tr;
}

/* The CUDA chain's routed experts in the frame (hy4_cuchain.h, hy4u_dm_serve): the pairs the device does not hold
 * (dev[p] 0) computed as hy4_routed's CPU share, while the device computes the rest; each row's weighted sum of them in
 * routing order into m->latent_acc (S rows of the latent: zero where every pair is the device's). */
static void hy4_host_misses(Model *m, int layer_idx, const float *rin, int S, int k_act, const uint8_t *dev) {
    const Cfg *c = &m->c;
    double tr = now_s(), tn;
    const int lat_w = c->routed_latent > 0 ? c->routed_latent : c->dim, np = S * k_act;
    int nmiss = 0;
    for (int p = 0; p < np; p++) { m->pair_done[p] = dev[p]; nmiss += !dev[p]; }
    if (nmiss) {
        int want[64], nw = 0;
        for (int p = 0; p < np && nw < 64; p++) if (!m->pair_done[p]) want[nw++] = m->top_id[p];
        ecache_prefetch(&m->ecache, &m->S, layer_idx, want, nw);
    }
    tn = now_s(); g_hy4_rt[1] += tn - tr; tr = tn;
    if (nmiss && S == 1) {
        int eids[64], nu = 0;
        for (int p = 0; p < np && nu < 64; p++) if (!m->pair_done[p]) eids[nu++] = m->top_id[p];
        if (hy4_cpu_experts_row(m, layer_idx, rin, eids, nu, m->ex_y))
            for (int p = 0; p < np; p++) {
                if (m->pair_done[p]) continue;
                int u = 0;
                while (eids[u] != m->top_id[p]) u++;
                memcpy(m->pair_out + (size_t)p * (size_t)lat_w, m->ex_y + (size_t)u * (size_t)lat_w, (size_t)lat_w * sizeof(float));
                m->pair_done[p] = 1;
            }
    }
    for (int p = 0; p < np; p++) {
        if (m->pair_done[p]) continue;
        const int e = m->top_id[p];
        int ne = 0;
        for (int q = p; q < np; q++) {
            if (m->pair_done[q] || m->top_id[q] != e) continue;
            m->pair_done[q] = 1;
            m->pair_ix[ne] = q;
            memcpy(m->ex_x + (size_t)ne * (size_t)lat_w, rin + (size_t)(q / k_act) * (size_t)lat_w, (size_t)lat_w * sizeof(float));
            ne++;
        }
        expert_rows(m, layer_idx, e, m->ex_x, ne, m->ex_y);
        for (int j = 0; j < ne; j++)
            memcpy(m->pair_out + (size_t)m->pair_ix[j] * (size_t)lat_w, m->ex_y + (size_t)j * (size_t)lat_w, (size_t)lat_w * sizeof(float));
    }
    tn = now_s(); g_hy4_rt[2] += tn - tr; tr = tn;
    for (int s = 0; s < S; s++) {
        float *acc = m->latent_acc + (size_t)s * (size_t)lat_w;
        memset(acc, 0, (size_t)lat_w * sizeof(float));
        for (int k = 0; k < k_act; k++) {
            if (dev[(size_t)s * k_act + k]) continue;
            const float w = m->top_w[(size_t)s * k_act + k];
            const float *y = m->pair_out + ((size_t)s * k_act + k) * (size_t)lat_w;
            for (int d = 0; d < lat_w; d++) acc[d] += w * y[d];
        }
    }
    g_hy4_rt[4] += now_s() - tr;
}

static void apply_ffn(Model *m, Layer *ly, const float *cur, float *out, int layer_idx, int S) {
    const Cfg *c = &m->c;
    const int D = c->dim;
    if (ly->is_dense) {
        mat_mul(m->ffn_g, &ly->ffn_gate, cur, S);
        mat_mul(m->ffn_u, &ly->ffn_up,   cur, S);
        for (size_t i = 0; i < (size_t)S * (size_t)c->inter; i++) m->ffn_h[i] = siluf(m->ffn_g[i]) * m->ffn_u[i];
        mat_mul(out, &ly->ffn_down, m->ffn_h, S);
        return;
    }
    /* Router: sigmoid scores + optional bias for top-k selection, unbiased probs for weights */
    mat_mul(m->router_logits, &ly->router, cur, S);
    int k_act = c->n_activated;
    if (k_act > 64) k_act = 64;
    for (int s = 0; s < S; s++) {
        const float *lg = m->router_logits + (size_t)s * (size_t)c->n_routed;
        int *top_id = m->top_id + (size_t)s * (size_t)k_act;
        float *top_w = m->top_w + (size_t)s * (size_t)k_act;
        uint8_t used[1024];
        memset(used, 0, (size_t)c->n_routed);
        for (int k = 0; k < k_act; k++) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < c->n_routed; e++) {
                if (used[e]) continue;
                float p = sigmoidf(lg[e]);
                float sc = p + (ly->router_bias ? ly->router_bias[e] : 0.0f);
                if (sc > best_s) { best_s = sc; best_e = e; }
            }
            used[best_e] = 1;
            top_id[k] = best_e;
            top_w[k]  = sigmoidf(lg[best_e]);
        }
        if (c->norm_topk_prob) {
            float sum = 0.0f;
            for (int k = 0; k < k_act; k++) sum += top_w[k];
            float inv = 1.0f / (sum + 1e-20f);
            for (int k = 0; k < k_act; k++) top_w[k] *= inv;
        }
        for (int k = 0; k < k_act; k++) top_w[k] *= c->routed_scale;
        rt_route(layer_idx, s, top_id, top_w, k_act);
    }

    /* Optional latent down-projection */
    const float *rin = cur;
    if (c->routed_latent > 0) {
        mat_mul(m->latent_in, &ly->routed_down, cur, S);
        rin = m->latent_in;
    }

    hy4_routed(m, layer_idx, rin, S, k_act);

    /* Optional latent up-projection */
    if (c->routed_latent > 0) {
        mat_mul(out, &ly->routed_up, m->latent_acc, S);
    } else {
        memcpy(out, m->latent_acc, (size_t)S * (size_t)D * sizeof(float));
    }

    /* Shared expert (full width, unclamped SwiGLU) â€” write into m->ffn_g so out (m->x_sub) is not aliased */
    int sh_inter = c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1);
    mat_mul(m->ffn_g, &ly->sh_gate, cur, S);
    mat_mul(m->ffn_u, &ly->sh_up,   cur, S);
    for (size_t i = 0; i < (size_t)S * (size_t)sh_inter; i++) m->ffn_h[i] = siluf(m->ffn_g[i]) * m->ffn_u[i];
    mat_mul(m->ffn_g, &ly->sh_down, m->ffn_h, S);
    for (size_t d = 0; d < (size_t)S * (size_t)D; d++) out[d] += m->ffn_g[d];
}

#if defined(COLI_CUDA) || defined(COLI_VULKAN)
/* The chains' Engram rows for a step: every Engram layer's table rows for the step's S rows (module e's rows
 * at up + (e * rows + s) * n_cols * head_dim), each column through its lookup norm, as apply_engram reads them;
 * a masked row (mask[4 s + 3], the step buffer's) zeros. The reads go in parallel past the row cache: a
 * prompt chunk's are thousands of small preads (2.5 s a 512-row chunk one after the other), a decode step's
 * 64 rows of n-grams the history has mostly not seen (4.5 ms one after the other through the cache). */
static void hy4_engram_step(Model *m, int S, int rows, const int *mask, float *up) {
    Engram *eg = &m->engram;
    if (!eg->active) return;
    const int hd = eg->head_dim, ecols = eg->n_cols * hd;
    const int64_t table_rows = eg->table->nbytes / eg->row_bytes;
    int ls[HY4_MAX_ENGRAM], nl = 0;
    for (int l = 0; l < m->c.n_layers && nl < HY4_MAX_ENGRAM; l++) if (m->layers[l].engram_idx >= 0) ls[nl++] = l;
    /* a task a row (module, row, column): a step's reads of a table bigger than the RAM all issued at once, as many in
     * flight as threads, where a task a module read its columns one after the other (a drive's latency each: 3-5 ms a
     * token on a GB10 whose page cache cannot hold the table) */
    const int nc = eg->n_cols;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < nl * S * nc; t++) {
        const Layer *ly = &m->layers[ls[t / (S * nc)]];
        const int s = t / nc % S, c0 = t % nc;
        float *dst = up + ((size_t)ly->engram_idx * rows + s) * ecols;
        if (mask[4 * s + 3]) { memset(dst + (size_t)c0 * hd, 0, (size_t)hd * sizeof(float)); continue; }
        int64_t rr[HY4_MAX_EHEADS];
        hy4_engram_rows(eg, ly->engram_idx, m->tok_history, m->pos + s, rr);
        uint8_t raw[4096];
        for (int col = c0; col < c0 + 1; col++) {
            if (rr[col] < 0 || rr[col] >= table_rows) {
                fprintf(stderr, "[hy4] engram row %lld is outside the table (%lld rows): "
                                "hy4_engram.json does not describe this checkpoint\n", (long long)rr[col], (long long)table_rows);
                exit(1);
            }
            float *v = dst + (size_t)col * hd;
            if (eg->row_bytes <= (int64_t)sizeof raw) {   /* a thread's own read, past the shared cache */
                st_pread_full(eg->table->fd, raw, eg->row_bytes, eg->table->off + rr[col] * eg->row_bytes, "engram row");
                gq_dequant_row(eg->table_gtype, raw, v, hd);
            } else {
                #pragma omp critical(hy4_engram_cache)
                engram_read_row(eg, rr[col], v);
            }
            rms_norm(v, v, ly->eng_lookup_norm + (size_t)col * hd, hd, HY4_ENGRAM_EPS);
        }
    }
}
#endif

#ifdef COLI_CUDA
#include "hy4_cuchain.h"   /* every layer on the CUDA chain, a host trip a MoE layer (COLI_CUDA_CHAIN) */
/* the attention as the chain's (Q8_0 KV rows and matrices) when the chain will take the layers: its ops in the
 * backend, the geometry its kernels take; COLI_HY4_ATTN_Q8=0 keeps the fp32 rows and bf16 matrices */
static int hy4_cu_q8_want(const Model *m) {
    const Cfg *c = &m->c;
    const char *e = getenv("COLI_HY4_ATTN_Q8"), *ch = getenv("COLI_CUDA_CHAIN");
    return !(e && *e == '0') && !(ch && *ch == '0') && cc_available() && cc_hy4q_ready() && c->kv_lora == 512 &&
           c->qk_rope == 64 && c->qk_nope % 32 == 0 && c->qk_nope <= 256;
}
#endif
#ifdef COLI_VULKAN
#include "hy4_chain.h"     /* every layer on the Vulkan chain, the same frames (COLI_VK_CHAIN) */
#endif

/* S tokens at positions m->pos.. through every layer, layer by layer (the batched prompt
 * read: chunks of m->rows_cap). The logits of the last row when logits_out. On the CPU a
 * chunk of up to 8 rows gives the bits of the same tokens read one at a time; from 9 rows a
 * GGUF's matrices take the shared batched kernel, whose sums round differently. */
static void forward_rows(Model *m, const int *toks, int S, float *logits_out) {
    const Cfg *c = &m->c;
    const int pos0 = m->pos, D = c->dim, HC = c->hc_mult;
    const size_t hcD = (size_t)HC * (size_t)D;
    if (pos0 + S > c->ctx) {
        fprintf(stderr, "[hy4] position %d reached context limit %d\n", pos0 + S, c->ctx);
        S = c->ctx - pos0;
        if (S <= 0) return;
        logits_out = NULL;
    }
    for (int s = 0; s < S; s++) {
        const int slot = pos0 + s;
        m->tok_history[slot] = toks[s];
        if (slot >= m->rpos_preset) {   /* a text token: the next position on all three axes */
            m->rpos[slot][0] = m->rpos[slot][1] = m->rpos[slot][2] = m->rnext;
            m->rnext++;
        }
        /* Embed token (a picture's token: the tower's row) and replicate across hc_mult streams */
        float *xh = m->hc_rows + (size_t)s * hcD;
        if (m->img_n && slot >= m->img_slot0 && slot < m->img_slot0 + m->img_n)
            memcpy(xh, m->img_emb + (size_t)(slot - m->img_slot0) * (size_t)D, (size_t)D * sizeof(float));
        else
            mat_get_row(xh, &m->tok_embd, toks[s]);
        for (int h = 1; h < HC; h++) memcpy(xh + (size_t)h * (size_t)D, xh, (size_t)D * sizeof(float));
    }
#ifdef COLI_CUDA
    if (hy4u_forward(m, S, logits_out)) { m->pos += S; return; }   /* the chain took the rows */
#endif
#ifdef COLI_VULKAN
    if ((g_hy4_vkc == 1 || (g_hy4_vkc && S > 2)) && hy4v_forward(m, S, logits_out)) { m->pos += S; return; }
#endif

    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        for (int s = 0; s < S; s++) {
            m->x_hc = m->hc_rows + (size_t)s * hcD;
            if (ly->engram_idx >= 0) apply_engram(m, ly, pos0 + s);
            float *cur = m->rows_cur + (size_t)s * (size_t)D;
            apply_hc_pre(m, &ly->hc_attn_fn, ly->hc_attn_scale, ly->hc_attn_base, cur, m->rows_post + (size_t)s * HY4_MAX_HC);
            rms_norm(cur, cur, ly->attn_norm, D, c->rms_norm_eps);
        }
        apply_attention(m, ly, m->rows_cur, m->rows_sub, pos0, S);
        for (int s = 0; s < S; s++) {
            m->x_hc = m->hc_rows + (size_t)s * hcD;
            apply_hc_post(m, m->rows_sub + (size_t)s * (size_t)D, m->rows_post + (size_t)s * HY4_MAX_HC);
            float *cur = m->rows_cur + (size_t)s * (size_t)D;
            apply_hc_pre(m, &ly->hc_ffn_fn, ly->hc_ffn_scale, ly->hc_ffn_base, cur, m->rows_post + (size_t)s * HY4_MAX_HC);
            rms_norm(cur, cur, ly->ffn_norm, D, c->rms_norm_eps);
        }
        apply_ffn(m, ly, m->rows_cur, m->rows_sub, l, S);
        for (int s = 0; s < S; s++) {
            float *y = m->rows_sub + (size_t)s * (size_t)D;
            rms_norm(y, y, ly->ffn_post_norm, D, c->rms_norm_eps);   /* the FFN's sandwich post-norm */
            m->x_hc = m->hc_rows + (size_t)s * hcD;
            apply_hc_post(m, y, m->rows_post + (size_t)s * HY4_MAX_HC);
        }
    }

    m->pos += S;

    if (logits_out) {
        m->x_hc = m->hc_rows + (size_t)(S - 1) * hcD;
        apply_hc_head(m, m->x_cur);
        if (m->dfly && m->dfly_from >= 0)   /* the prompt's last row: the drafter's first hidden state */
            memcpy(m->dfly_hidden, m->x_cur, (size_t)D * sizeof(float));
        rms_norm(m->x_cur, m->x_cur, m->output_norm, D, c->rms_norm_eps);
        if (m->dfly && m->dfly_from >= 0 && m->dfly_post) memcpy(m->dfly_hidden, m->x_cur, (size_t)D * sizeof(float));
        mat_mul(logits_out, &m->lm_head, m->x_cur, 1);
    }
}

/* A verify step: every row's final hidden state (dfly_hidden) and logits (dfly_logits), the
 * rows' norms gathered so the LM head runs them in one call. */
static void forward_verify(Model *m, const int *toks, int S) {
    const Cfg *c = &m->c;
    const int D = c->dim;
    const size_t hcD = (size_t)c->hc_mult * (size_t)D;
    m->dfly_from = 0;
    m->dfly_dev = 0;
    forward_rows(m, toks, S, NULL);
    if (m->dfly_dev) return;
    for (int s = 0; s < S; s++) {
        float *h = m->dfly_hidden + (size_t)s * (size_t)D, *nrm = m->rows_cur + (size_t)s * (size_t)D;
        m->x_hc = m->hc_rows + (size_t)s * hcD;
        apply_hc_head(m, h);
        rms_norm(nrm, h, m->output_norm, D, c->rms_norm_eps);
        if (m->dfly_post) memcpy(h, nrm, (size_t)D * sizeof(float));
    }
    mat_mul(m->dfly_logits, &m->lm_head, m->rows_cur, S);
}

/* Back to `pos` after a verify step's rejected drafts: the positions past it are rewritten before
 * anything reads them (the KV rows, their copy on the card, the history), except the indexer's
 * pooled groups, which count from the rows behind them. */
static void hy4_rollback(Model *m, int pos) {
    if (pos >= m->pos) return;
    m->pos = pos;
    if (pos > 0) {
        const int *p = m->rpos[pos - 1];
        m->rnext = (p[0] > p[1] ? (p[0] > p[2] ? p[0] : p[2]) : (p[1] > p[2] ? p[1] : p[2])) + 1;
    } else {
        m->rnext = 0;
    }
    for (int l = 0; l < m->c.n_layers; l++) {
        Layer *ly = &m->layers[l];
        if (ly->has_indexer && m->c.idx_kpool > 0 && ly->idx_n_pooled > pos / m->c.idx_kpool)
            ly->idx_n_pooled = pos / m->c.idx_kpool;
    }
}

static void forward_one(Model *m, int tok, float *logits_out) { forward_rows(m, &tok, 1, logits_out); }

/* A prompt ids[0..n) in chunks of m->rows_cap rows, the logits of its last token. */
static void prefill(Model *m, const int *ids, int n, float *logits) {
    for (int i = 0; i < n; i += m->rows_cap) {
        const int k = n - i < m->rows_cap ? n - i : m->rows_cap;
        forward_rows(m, ids + i, k, i + k == n ? logits : NULL);
    }
}

/* --------------------------------------------------------------- sampling ---- */

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float rand_f32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

static void hy4_probs(const float *lg, int V, float temp, float top_p, float *p);
static int hy4_sample_from(const float *p, int V, int skip);

static int sample_token(const float *logits, int vocab, float temp, float top_p) {
    if (temp <= 1e-6f) {
        int best = 0; float bv = logits[0];
        for (int i = 1; i < vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    float *probs = (float *)xmalloc((size_t)vocab * sizeof(float), "probs");
    hy4_probs(logits, vocab, temp, top_p, probs);
    int picked = hy4_sample_from(probs, vocab, -1);
    free(probs);
    return picked;
}

/* ------------------------------------------------------------ the DFly drafter ---- */

/* a matrix's bytes as the file has them */
static const void *hy4_mat_raw(const Mat *w) {
    return w->kind == MAT_GGML ? w->gg.data : w->kind == MAT_I4G ? (const void *)w->q4 :
           w->kind == MAT_BF16 ? (const void *)w->bf : (const void *)w->f32;
}

#ifdef COLI_CUDA
/* The drafter's matrices on the card as the trunk's run (coli_cuda_matmul, uploaded at their first
 * use), the target's LM head as the target's own: a draft slot's argmax reads the whole vocabulary. */
static Model *g_hy4_dfly_model;
typedef struct { const void *data; ColiCudaTensor *cu; int bad; } Hy4DflyCu;
static Hy4DflyCu g_hy4_dfly_cu[192];
static int g_hy4_dfly_ncu;
static int hy4_dfly_gpu_mm(float *y, const float *x, const Hy4DflyMat *w, int S, int I, int O) {
    Model *m = g_hy4_dfly_model;
    if (!m || !m->cu_on || !w || !w->data) return -1;
    if ((const void *)w->data == hy4_mat_raw(&m->lm_head) && m->lm_head.cu) { mat_mul(y, &m->lm_head, x, S); return 0; }
    Hy4DflyCu *e = NULL;
    for (int i = 0; i < g_hy4_dfly_ncu && !e; i++) if (g_hy4_dfly_cu[i].data == (const void *)w->data) e = &g_hy4_dfly_cu[i];
    if (!e) {
        if (g_hy4_dfly_ncu == (int)(sizeof g_hy4_dfly_cu / sizeof g_hy4_dfly_cu[0])) return -1;
        e = &g_hy4_dfly_cu[g_hy4_dfly_ncu++];
        e->data = w->data; e->cu = NULL; e->bad = 0;
    }
    if (e->bad) return -1;
    const int fmt = w->type == GQ_F32 ? 0 : w->type == GQ_BF16 ? 9 : 100 + w->type;
    if (fmt >= 100) {
        const int blk = coli_cuda_block_elems(fmt);
        if (blk <= 0 || I % blk || I % 32) { e->bad = 1; return -1; }
    }
    if (!coli_cuda_matmul(&e->cu, y, x, w->data, NULL, fmt, S, I, O, m->cu_dev, 0)) { e->bad = 1; return -1; }
    return 0;
}
#endif

/* COLI_DFLASH: a hy_v4_next_dfly GGUF (AngelSlim's hy4-flash_dfly) drafting COLI_DFLY_K tokens a
 * round (2, at most its block less one) from the target's final hidden state and the rows its target
 * layers chose; the target verifies them in one step. Without it, or when it does not fit this
 * target, decoding is a token at a time. */
static void hy4_dfly_open(Model *m) {
    const char *path = getenv("COLI_DFLASH");
    const Cfg *c = &m->c;
    for (int l = 0; l < HY4_MAX_LAYERS; l++) m->dfly_layer_of[l] = -1;
    m->dfly_from = -1;
    if (!path || !*path || !strcmp(path, "0")) return;
    Hy4DflyModel *d = (Hy4DflyModel *)xcalloc(1, sizeof *d, "dfly");
    if (hy4_dfly_load_gguf(d, path, 0) != 0) {
        fprintf(stderr, "[hy4] DFly drafter %s: %s; decoding a token at a time\n", path, d->err);
        hy4_dfly_free(d); free(d); return;
    }
    const Mat *te = &m->tok_embd, *lh = &m->lm_head;
    const int tt = te->kind == MAT_BF16 ? GQ_BF16 : te->kind == MAT_GGML ? coli_ggml_view_type(&te->gg) : GQ_F32;
    const int lt = lh->kind == MAT_BF16 ? GQ_BF16 : lh->kind == MAT_GGML ? coli_ggml_view_type(&lh->gg) : GQ_F32;
    const char *why = NULL;
    if (!(te->kind == MAT_BF16 || te->kind == MAT_GGML || te->kind == MAT_F32) || !(lh->kind == MAT_BF16 || lh->kind == MAT_GGML || lh->kind == MAT_F32))
        why = "the embedding or the LM head in a form it cannot read";
    else if (d->cfg.n_embd != c->dim || d->cfg.n_lora_kv != c->kv_lora || d->cfg.n_rot != c->qk_rope)
        why = "another width, KV rank or RoPE width";
    else if (d->cfg.n_layer < 1 || d->cfg.n_layer > HY4_MAX_LAYERS) why = "its layer count";
    else if (hy4_dfly_bind_target(d, hy4_mat_raw(te), tt, hy4_mat_raw(lh), lt, c->vocab) != 0) why = "the embedding's or the LM head's type";
    else if (d->cfg.lc_rank > 0 && d->dfly_lc_out.ne[1] != c->vocab) why = "a logit correction over another vocabulary";
    for (int il = 0; !why && il < d->cfg.n_layer; il++) {
        const int L = d->cfg.target_kv_layers[il];
        if (L < 0 || L >= c->n_layers || m->layers[L].is_swa || m->dfly_layer_of[L] >= 0) why = "a target layer that is not a full-attention one";
        else m->dfly_layer_of[L] = il;
    }
    const int ok = !why;
    if (!ok) {
        fprintf(stderr, "[hy4] DFly drafter %s does not fit this model (%s); decoding a token at a time\n", path, why);
        for (int l = 0; l < HY4_MAX_LAYERS; l++) m->dfly_layer_of[l] = -1;
        hy4_dfly_free(d); free(d); return;
    }
    const char *ke = getenv("COLI_DFLY_K");
    /* 2: a verify step of 3 rows is the cheapest that pays (t435); DFly2.1: 3 drafted, the window choosing (as the
     * CUDA engines of GGUF files) */
    int k = ke && *ke ? atoi(ke) : d->cfg.lc_rank > 0 ? 3 : 2;
    const int kmax = (int)d->cfg.block_size - 1 < HY4_DFLY_W - 1 ? (int)d->cfg.block_size - 1 : HY4_DFLY_W - 1;
    if (k > kmax) k = kmax;
    if (k < 1) { hy4_dfly_free(d); free(d); for (int l = 0; l < HY4_MAX_LAYERS; l++) m->dfly_layer_of[l] = -1; return; }
    const int KR = c->kv_lora + c->qk_rope, nl = d->cfg.n_layer;
    m->dfly_k = k;
    m->dfly_hidden = (float *)xmalloc((size_t)HY4_DFLY_W * (size_t)c->dim * sizeof(float), "dfly hidden");
    m->dfly_logits = (float *)xmalloc((size_t)HY4_DFLY_W * (size_t)c->vocab * sizeof(float), "dfly logits");
    m->dfly_prob   = (float *)xmalloc((size_t)c->vocab * sizeof(float), "dfly probs");
    m->dfly_sel    = (int *)xcalloc((size_t)nl * HY4_DFLY_W * (size_t)m->att_cap, sizeof(int), "dfly choices");
    m->dfly_sel_n  = (int *)xcalloc((size_t)nl * HY4_DFLY_W, sizeof(int), "dfly choice counts");
    m->dfly_krows  = (float *)xmalloc((size_t)nl * (size_t)m->att_cap * (size_t)KR * sizeof(float), "dfly rows");
    m->dfly_post = 1;   /* the target's hidden state after its output norm (the same acceptance as before it, t434) */
#ifdef COLI_CUDA
    g_hy4_dfly_model = m;
    if (m->cu_on) hy4_dfly_mm_hook = hy4_dfly_gpu_mm;
#endif
    m->dfly = d;
    fprintf(stderr, "[hy4] DFly drafter: %s, %d layers reading target layers", path, nl);
    for (int il = 0; il < nl; il++) fprintf(stderr, " %d", d->cfg.target_kv_layers[il]);
#ifdef COLI_CUDA
    fprintf(stderr, ", %d drafts a round%s\n", k, m->cu_on ? ", its matrices on the card" : "");
#else
    fprintf(stderr, ", %d drafts a round\n", k);
#endif
}

/* One round: the rows each drafter layer reads (the target layer's choice for the verify row
 * `row`, gathered), then drafts after `last` at the next position. How many, or 0. */
static int hy4_dfly_round(Model *m, int last, int row, int k, int32_t *out, float *conf) {
    Hy4DflyModel *d = m->dfly;
    const Cfg *c = &m->c;
    const int KR = c->kv_lora + c->qk_rope;
#ifdef COLI_CUDA
    {   /* DFly2.1 on the chain: the round on the card, the target's KV rows read where they are */
        const int nc = hy4u_draft(m, last, row, k, out, conf);
        if (nc >= 0) return nc < k ? nc : k;
    }
#endif
    Hy4DflyTargetKCtx tc;
    memset(&tc, 0, sizeof tc);
    for (int il = 0; il < d->cfg.n_layer; il++) {
        const Layer *ly = &m->layers[d->cfg.target_kv_layers[il]];
        const int n = m->dfly_sel_n[(size_t)il * HY4_DFLY_W + (size_t)row];
        const int *pl = m->dfly_sel + ((size_t)il * HY4_DFLY_W + (size_t)row) * (size_t)m->att_cap;
        float *dst = m->dfly_krows + (size_t)il * (size_t)m->att_cap * (size_t)KR;
        for (int i = 0; i < n; i++)
            memcpy(dst + (size_t)i * KR, ly->kv_cache + (size_t)pl[i] * (size_t)KR, (size_t)KR * sizeof(float));
        tc.k_rows[il] = dst;
        tc.n_ctx[il] = n;
    }
    const int nd = hy4_dfly_draft_with_ctx(d, m->dfly_hidden + (size_t)row * (size_t)c->dim, last, m->rnext, k, &tc, out, conf);
    return nd > 0 ? (nd < k ? nd : k) : 0;
}

typedef struct { float p; int id; } Hy4ProbPair;

static int cmp_hy4_prob_desc(const void *a, const void *b) {
    const Hy4ProbPair *pa = (const Hy4ProbPair *)a, *pb = (const Hy4ProbPair *)b;
    if (pb->p > pa->p) return 1;
    if (pb->p < pa->p) return -1;
    return pa->id - pb->id;
}

/* p = softmax(logits / temp), truncated to nucleus top_p and renormalized when 0 < top_p < 1 */
static void hy4_probs(const float *lg, int V, float temp, float top_p, float *p) {
    float mx = lg[0];
    int best = 0;
    for (int i = 1; i < V; i++) if (lg[i] > mx) { mx = lg[i]; best = i; }
    double z = 0.0;
    for (int i = 0; i < V; i++) { p[i] = expf((lg[i] - mx) / temp); z += p[i]; }
    const float inv = (float)(1.0 / z);
    for (int i = 0; i < V; i++) p[i] *= inv;
    if (top_p > 0.0f && top_p < 1.0f) {
        if (p[best] >= top_p) {
            memset(p, 0, (size_t)V * sizeof(float));
            p[best] = 1.0f;
            return;
        }
        const float thresh = 1e-6f;
        int nc = 0;
        double sum_hi = 0.0;
        for (int i = 0; i < V; i++) if (p[i] >= thresh) { nc++; sum_hi += p[i]; }
        int use_thresh = (nc > 0 && sum_hi >= (double)top_p);
        int count = use_thresh ? nc : V;
        Hy4ProbPair *cand = (Hy4ProbPair *)xmalloc((size_t)count * sizeof(*cand), "topp cand");
        int w = 0;
        for (int i = 0; i < V; i++) {
            if (!use_thresh || p[i] >= thresh) cand[w++] = (Hy4ProbPair){p[i], i};
        }
        qsort(cand, (size_t)count, sizeof(*cand), cmp_hy4_prob_desc);
        double kept = 0.0;
        int n = 0;
        while (n < count && (n == 0 || kept < (double)top_p)) kept += cand[n++].p;
        memset(p, 0, (size_t)V * sizeof(float));
        const float inv_kept = kept > 0.0 ? (float)(1.0 / kept) : 1.0f;
        for (int i = 0; i < n; i++) p[cand[i].id] = cand[i].p * inv_kept;
        free(cand);
    }
}

/* A token from p with `skip` (-1: none) left out and the rest renormalized. */
static int hy4_sample_from(const float *p, int V, int skip) {
    const float rem = 1.0f - (skip >= 0 ? p[skip] : 0.0f);
    if (rem <= 0.0f) return skip >= 0 ? skip : 0;
    const float r = rand_f32() * rem;
    float cdf = 0.0f;
    int last = -1;
    for (int i = 0; i < V; i++) {
        if (i == skip || p[i] <= 0.0f) continue;
        cdf += p[i]; last = i;
        if (r <= cdf) return i;
    }
    return last < 0 ? (skip >= 0 ? skip : 0) : last;
}

static int hy4_argmax(const float *lg, int V) {
    int best = 0;
    for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
    return best;
}

/* ---- a DFly round's window: how many of its drafts the verify takes, as the CUDA engines of GGUF files choose it
 * (their confidence gate): each slot's confidence calibrated (a per-slot Platt fit on its logit, plus a bias the
 * request learns), the expected tokens of each width against its measured cost at the request's rate; the costs
 * by width kept across requests (they describe the machine). COLI_DFLY_WINDOW=fixed: every draft. */
#define HY4G_SLOTS 8
typedef struct {
    double ratio[HY4G_SLOTS + 1], ema[HY4G_SLOTS + 1], scale;
    long n[HY4G_SLOTS + 1], n_scale;
} Hy4DCosts;
typedef struct {
    double a[HY4G_SLOTS], b[HY4G_SLOTS], bias, tok, ms;
    int first_cap;
    Hy4DCosts *costs;
} Hy4DGate;
static Hy4DCosts g_hy4_dcosts;
static double g_hy4_dk_ms[HY4G_SLOTS + 1];   /* COLI_DFLY_LOG: a verify's time and tokens by width */
static long g_hy4_dk_n[HY4G_SLOTS + 1], g_hy4_dk_acc[HY4G_SLOTS + 1];
/* the priors by width: every expert on the card; some on the host; some read from the drive for each step (each
 * drafted row more of them) */
static void hy4dc_init(Hy4DCosts *c, int offload, int ssd) {
    static const double full[HY4G_SLOTS + 1] = {1.0, 1.36, 1.59, 1.88, 2.17, 2.46, 2.75, 3.04, 3.33};
    static const double off[HY4G_SLOTS + 1] = {1.0, 1.60, 2.18, 2.74, 3.30, 3.85, 4.40, 4.95, 5.50};
    static const double drv[HY4G_SLOTS + 1] = {1.0, 2.25, 3.50, 4.75, 6.00, 7.25, 8.50, 9.75, 11.00};
    memcpy(c->ratio, ssd ? drv : offload ? off : full, sizeof c->ratio);
}

static double hy4_clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
static void hy4dc_observe(Hy4DCosts *c, int kv, double ms) {
    if (kv < 0 || kv > HY4G_SLOTS || !(ms > 0.0)) return;
    const double ratio = c->ratio[kv], norm = ms / ratio;
    if (c->n_scale == 0) c->scale = norm;
    else if (norm < 0.5 * c->scale && (c->n_scale <= 4 || norm < 0.25 * c->scale)) {
        c->scale = c->n_scale <= 4 ? norm : 0.5 * c->scale + 0.5 * norm;
        for (int j = 0; j <= HY4G_SLOTS; j++)
            if (c->n[j] > 0 && c->n[j] <= 2 && c->ema[j] > 2.0 * c->ratio[j] * c->scale) { c->ema[j] = 0.0; c->n[j] = 0; }
    } else {
        const double v = hy4_clampd(norm, 0.67 * c->scale, 1.5 * c->scale);
        c->scale += (v > c->scale ? 0.05 : 0.2) * (v - c->scale);
    }
    c->n_scale++;
    double *e = &c->ema[kv];
    if (c->n[kv] == 0) *e = ratio * c->scale;
    else if (ms < 0.5 * *e && (c->n[kv] <= 2 || ms < 0.25 * *e)) { *e = c->n[kv] <= 2 ? ms : 0.5 * *e + 0.5 * ms; c->n[kv]++; return; }
    const double v = hy4_clampd(ms, 0.67 * *e, 1.5 * *e);
    *e += (v > *e ? 0.05 : 0.2) * (v - *e);
    c->n[kv]++;
}
static double hy4dc_estimate(const Hy4DCosts *c, int kv) {
    const double prior = c->n_scale > 0 ? c->ratio[kv] * c->scale : c->ratio[kv];
    if (c->n[kv] > 0) return c->n_scale >= 4 && c->n[kv] <= 2 && c->ema[kv] > 2.0 * prior ? prior : c->ema[kv];
    return prior;
}
static void hy4dg_init(Hy4DGate *g, Hy4DCosts *costs, int offload, int ssd, float temp) {
    static const double a[HY4G_SLOTS] = {0.896, 0.857, 0.776, 0.776, 0.776, 0.776, 0.776, 0.776};
    static const double b[HY4G_SLOTS] = {-0.655, -0.553, -0.224, -0.224, -0.224, -0.224, -0.224, -0.224};
    memset(g, 0, sizeof *g);
    memcpy(g->a, a, sizeof a); memcpy(g->b, b, sizeof b);
    g->costs = costs;
    g->first_cap = ssd ? 1 : offload ? 2 : HY4G_SLOTS;
    if (temp > 0.f) g->bias = -0.12 * hy4_clampd(0.85 * (double)temp, 0.10, 1.50);   /* sampling: a mild survival prior */
}
static double hy4dg_p(const Hy4DGate *g, int slot, float conf) {
    const double x = hy4_clampd((double)conf, 1e-6, 1.0 - 1e-6);
    return 1.0 / (1.0 + exp(-(g->a[slot] * log(x / (1.0 - x)) + g->b[slot] + g->bias)));
}
static int hy4dg_choose(const Hy4DGate *g, const float *conf, int k) {
    k = k < 0 ? 0 : k > HY4G_SLOTS ? HY4G_SLOTS : k;
    const double lambda = g->ms > 0.0 ? g->tok / g->ms : 0.0;
    if (k == 0 || !(lambda > 0.0)) return k < g->first_cap ? k : g->first_cap;   /* the first round sets lambda */
    int best = 0;
    double tau = 1.0, sv = 1.0, best_v = tau - lambda * hy4dc_estimate(g->costs, 0);
    for (int j = 1; j <= k; j++) {
        sv *= hy4dg_p(g, j - 1, conf[j - 1]);
        tau += sv;
        const double v = tau - lambda * hy4dc_estimate(g->costs, j);
        if (v > best_v) { best = j; best_v = v; }
    }
    return best;
}
static void hy4dg_observe(Hy4DGate *g, const float *conf, int kv, int mo, int r, double rest_ms, double round_ms, float temp) {
    const int cmp = kv < mo ? kv : mo;
    const double eta = temp > 0.f ? 0.12 : 0.05;
    for (int i = 0; i < cmp; i++) g->bias = hy4_clampd(g->bias + eta * ((i < r ? 1.0 : 0.0) - hy4dg_p(g, i, conf[i])), -2.0, 2.0);
    g->tok = 0.9 * g->tok + (double)mo;
    g->ms = 0.9 * g->ms + round_ms;
    hy4dc_observe(g->costs, kv, rest_ms);
}

/* ------------------------------------------------------------------ pictures ---- */

#ifdef COLI_CUDA
/* The tower's blocks on the card (coli_cuda_vision_blocks, the Qwen towers' path): q, k and v joined
 * into one qkv once, the RoPE tables the identity (this tower has none), a block's weights crossing
 * while the one before computes. */
static Model *g_hy4_vis_model;
static ColiCudaVisBlock *g_hy4_vis_blocks;
static int hy4_vis_gpu_blocks(const Hy4VisionTower *vt, float *x, int n) {
    Model *m = g_hy4_vis_model;
    const Hy4VisionCfg *c = &vt->cfg;
    const int Hd = c->hidden;
    if (!m || !m->cu_on || !vt->blocks || c->depth < 1) return -1;
    if (!g_hy4_vis_blocks) {
        g_hy4_vis_blocks = (ColiCudaVisBlock *)xcalloc((size_t)c->depth, sizeof *g_hy4_vis_blocks, "vision blocks");
        for (int b = 0; b < c->depth; b++) {
            const Hy4VisionBlock *k = &vt->blocks[b];
            ColiCudaVisBlock *o = &g_hy4_vis_blocks[b];
            float *qkv_w = (float *)k->qkv_w, *qkv_b = (float *)k->qkv_b;
            if (!qkv_w) {
                if (!k->q_w || !k->k_w || !k->v_w) { free(g_hy4_vis_blocks); g_hy4_vis_blocks = NULL; return -1; }
                qkv_w = (float *)xmalloc((size_t)3 * Hd * Hd * sizeof(float), "vision qkv");
                qkv_b = (float *)xcalloc((size_t)3 * Hd, sizeof(float), "vision qkv bias");
                memcpy(qkv_w, k->q_w, (size_t)Hd * Hd * sizeof(float));
                memcpy(qkv_w + (size_t)Hd * Hd, k->k_w, (size_t)Hd * Hd * sizeof(float));
                memcpy(qkv_w + (size_t)2 * Hd * Hd, k->v_w, (size_t)Hd * Hd * sizeof(float));
                if (k->q_b) memcpy(qkv_b, k->q_b, (size_t)Hd * sizeof(float));
                if (k->k_b) memcpy(qkv_b + Hd, k->k_b, (size_t)Hd * sizeof(float));
                if (k->v_b) memcpy(qkv_b + 2 * Hd, k->v_b, (size_t)Hd * sizeof(float));
            }
            *o = (ColiCudaVisBlock){k->ln1_w, k->ln1_b, k->ln2_w, k->ln2_b, qkv_w, qkv_b, k->out_w, k->out_b,
                                    k->fc1_w, k->fc1_b, k->fc2_w, k->fc2_b};
        }
    }
    const int D = c->head_dim;
    float *cs = (float *)xmalloc((size_t)n * (size_t)D * sizeof(float), "vision cos");
    float *sn = (float *)xcalloc((size_t)n * (size_t)D, sizeof(float), "vision sin");
    for (size_t i = 0; i < (size_t)n * (size_t)D; i++) cs[i] = 1.0f;
    const int ok = coli_cuda_vision_blocks(m->cu_dev, x, n, c->heads, D, c->inter, c->eps, cs, sn,
                                           g_hy4_vis_blocks, c->depth);
    free(cs); free(sn);
    return ok ? 0 : -1;
}
#endif

/* The vision tower: HY4_MMPROJ ("0": none), else gguf.json's "mmproj" (coli import links the
 * mmproj-*.gguf next to the model). Without it the engine serves text and says vision=0. */
static void hy4_vision_open(Model *m, const char *snap) {
    const char *e = getenv("HY4_MMPROJ");
    char path[4096] = "";
    if (e && *e) {
        if (!strcmp(e, "0")) return;
        snprintf(path, sizeof path, "%s", e);
    } else {
        char gj[4096];
        snprintf(gj, sizeof gj, "%s/gguf.json", snap);
        FILE *f = fopen(gj, "rb");
        if (!f) return;
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        if (n <= 0 || n > (1 << 20)) { fclose(f); return; }
        char *txt = (char *)xmalloc((size_t)n + 1, "gguf.json");
        if ((long)fread(txt, 1, (size_t)n, f) != n) { fclose(f); free(txt); return; }
        txt[n] = 0; fclose(f);
        char *arena = NULL;
        jval *root = json_parse(txt, &arena);
        jval *mm = root ? json_get(root, "mmproj") : NULL;
        if (mm && mm->t == J_STR && mm->str[0]) {
            if (mm->str[0] == '/') snprintf(path, sizeof path, "%s", mm->str);
            else snprintf(path, sizeof path, "%s/%s", snap, mm->str);
        }
        free(arena); free(txt);
    }
    if (!path[0]) return;
    Hy4VisionTower *vt = (Hy4VisionTower *)xcalloc(1, sizeof *vt, "vision tower");
    const double t0 = now_s();
    if (hy4_vision_load_gguf(vt, path) != 0) {
        fprintf(stderr, "[hy4] vision tower %s could not be read; text only\n", path);
        free(vt); return;
    }
    if (vt->cfg.out_hidden != m->c.dim) {
        fprintf(stderr, "[hy4] vision tower %s gives rows of %d, the model takes %d; text only\n",
                path, vt->cfg.out_hidden, m->c.dim);
        hy4_vision_free(vt); free(vt); return;
    }
    if (!vt->cfg.append_newline) {   /* the gateway and hy4_place_picture lay a picture out as oh x (ow + 1) */
        fprintf(stderr, "[hy4] vision tower %s has no image_newline tensor (mm.image_newline or v.image_newline); text only\n",
                path);
        hy4_vision_free(vt); free(vt); return;
    }
    m->vis = vt;
#ifdef COLI_CUDA
    g_hy4_vis_model = m;
    if (m->cu_on) hy4v_blocks_hook = hy4_vis_gpu_blocks;
#endif
    fprintf(stderr, "[hy4] vision tower: %s (%d blocks, patches of %d, merged %dx%d%s) in %.1fs\n", path,
            vt->cfg.depth, vt->cfg.patch_size, vt->cfg.merge_size, vt->cfg.merge_size,
#ifdef COLI_CUDA
            m->cu_on ? ", its blocks on the card" : "",
#else
            "",
#endif
            now_s() - t0);
}


/* A request's picture (the IMAGE frame before its SUBMIT: H x W x 3 f32, normalized as the
 * processor does) through the tower, its rows placed on the prompt's run of picture tokens, and
 * every prompt slot's 3D position as the reference's get_rope_index gives it: text on all three
 * axes, the picture's rows h and columns w (its newline column last) from where the text left off,
 * the text after it from their largest + 1. 0, or an error for the client. */
static const char *hy4_place_picture(Model *m, const int *ids, int n) {
    const Cfg *c = &m->c;
    const int P = m->vis->cfg.patch_size, M = m->vis->cfg.merge_size;
    const int H = m->img_h * P, W = m->img_w * P;
    if (m->img_h % M || m->img_w % M) return "IMAGE_GRID the picture's grid is not a multiple of the merge";
    const int want = hy4_vision_n_output_tokens(&m->vis->cfg, H, W);
    const int oh = m->img_h / M, ow = m->img_w / M;
    int at = -1, run = 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] != c->image_token_id) continue;
        if (at < 0) at = i;
        else if (ids[i - 1] != c->image_token_id) return "IMAGE_TOKENS the prompt has more than one picture";
        run++;
    }
    if (at < 0) return "IMAGE_TOKENS the prompt has no picture tokens for its IMAGE";
    /* the rope rows below fill oh x (ow + 1) slots from `at`: they must be the run, inside rpos */
    if (run != want || want != oh * (ow + 1)) return "IMAGE_TOKENS the picture's tokens do not match its grid";
    free(m->img_emb);
    m->img_emb = (float *)xmalloc((size_t)want * (size_t)c->dim * sizeof(float), "picture rows");
    int got = 0;
    const double t0 = now_s();
    if (hy4_vision_encode_rgb(m->vis, m->img_pix, H, W, m->img_emb, &got) != 0 || got != want)
        return "IMAGE_ENCODE the vision tower refused the picture";
    fprintf(stderr, "[hy4] picture %dx%d: %d tokens in %.1fs\n", W, H, want, now_s() - t0);
    int p = 0;
    for (int i = 0; i < n; i++) {
        if (i == at) {
            for (int r = 0; r < oh; r++)
                for (int col = 0; col <= ow; col++) {
                    int *q = m->rpos[at + r * (ow + 1) + col];
                    q[0] = p; q[1] = p + r; q[2] = p + col;
                }
            p += (oh - 1 > ow ? oh - 1 : ow) + 1;
            i += want - 1;
            continue;
        }
        m->rpos[i][0] = m->rpos[i][1] = m->rpos[i][2] = p++;
    }
    m->rpos_preset = n;
    m->rnext = p;
    m->img_slot0 = at;
    m->img_n = want;
    return NULL;
}

/* A refused SUBMIT takes its picture with it: left pending, the next request would get it. */
static void hy4_drop_picture(Model *m) {
    m->img_pending = 0;
    free(m->img_pix); m->img_pix = NULL;
}

/* ----------------------------------------------------------- SERVE=1 loop ---- */

/* A CANCEL or STOP for request id (1) waiting on stdin, else 0; never blocks. */
static int serve_poll_cancel(ColiServeWireProfile *prof, const char *id) {
    int r = 0;
    while (!r && coli_serve_stdin_ready()) {
        ColiServeCommand ctl;
        memset(&ctl, 0, sizeof(ctl));
        ColiServeReadResult rr = coli_serve_read_command(stdin, prof, &ctl);
        if (rr == COLI_SERVE_READ_OK) {
            if ((ctl.kind == COLI_SERVE_COMMAND_CANCEL || ctl.kind == COLI_SERVE_COMMAND_STOP) &&
                strcmp(ctl.id, id) == 0)
                r = 1;
            coli_serve_command_dispose(&ctl);
        } else {
            coli_serve_command_dispose(&ctl);
            if (rr == COLI_SERVE_READ_EOF || rr == COLI_SERVE_READ_BAD_FRAME) break;
        }
    }
    return r;
}

static int run_serve(Model *m, Tok *tok) {
    Cfg *c = &m->c;
    coli_serve_stdio_init();
    if (!coli_serve_write_ready_caps(stdout, rss_gb(), m->vis ? "vision=1 score=0" : "vision=0 score=0")) return 1;

    ColiServeWireProfile prof;
    memset(&prof, 0, sizeof(prof));
    prof.max_header_bytes = 4096;
    prof.max_payload_bytes = 64ULL * 1024ULL * 1024ULL;
    prof.max_extension_bytes = 0;
    prof.max_tokens = 0;
    prof.require_exact_lf = 1;
    prof.require_finite_sampling = 1;

    int *ids = (int *)xmalloc((size_t)(c->ctx + 16) * sizeof(int), "serve ids");
    float *logits = (float *)xmalloc((size_t)c->vocab * sizeof(float), "serve logits");
    char outbuf[512];

    for (;;) {
        ColiServeCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        ColiServeReadResult rr = coli_serve_read_command(stdin, &prof, &cmd);
        if (rr == COLI_SERVE_READ_EOF) break;
        if (rr == COLI_SERVE_READ_IGNORED) continue;
        if (rr != COLI_SERVE_READ_OK) {
            coli_serve_write_error(stdout, cmd.id[0] ? cmd.id : "0", "BAD_REQUEST");
            if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) hy4_drop_picture(m);
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind == COLI_SERVE_COMMAND_STOP || cmd.kind == COLI_SERVE_COMMAND_CANCEL) {
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) {   /* the picture waits for its SUBMIT */
            const size_t want = (size_t)cmd.grid_h * (size_t)cmd.grid_w * (size_t)(m->vis ? m->vis->cfg.patch_size : 0) *
                                (size_t)(m->vis ? m->vis->cfg.patch_size : 0) * 3u * sizeof(float);
            if (!m->vis) coli_serve_write_error(stdout, cmd.id, "this engine has no vision tower; images are not supported");
            else if (cmd.payload_bytes != want) coli_serve_write_error(stdout, cmd.id, "IMAGE_BYTES the picture's bytes do not match its grid");
            else {
                if (m->img_pending) fprintf(stderr, "[hy4] a second picture arrived before its SUBMIT; dropping the first\n");
                free(m->img_pix);
                m->img_pix = (float *)coli_serve_command_take_payload(&cmd);
                m->img_h = cmd.grid_h; m->img_w = cmd.grid_w; m->img_pending = 1;
            }
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind != COLI_SERVE_COMMAND_SUBMIT) {
            coli_serve_write_error(stdout, cmd.id[0] ? cmd.id : "0", "UNSUPPORTED_COMMAND");
            coli_serve_command_dispose(&cmd);
            continue;
        }

        int n_prompt = tok_encode(tok, (const char *)cmd.payload, (int)cmd.payload_bytes, ids, c->ctx + 1);
        if (n_prompt < 1) {
            coli_serve_write_error(stdout, cmd.id, "EMPTY_PROMPT");
            hy4_drop_picture(m);
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (n_prompt >= c->ctx) {
            char msg[128];
            snprintf(msg, sizeof(msg), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                     n_prompt, cmd.max_tokens, c->ctx);
            coli_serve_write_error(stdout, cmd.id, msg);
            hy4_drop_picture(m);
            coli_serve_command_dispose(&cmd);
            continue;
        }

        int budget = cmd.max_tokens;
        int avail = c->ctx - n_prompt;
        if (budget > avail) budget = avail;
        if (budget < 0) budget = 0;

        model_reset(m);
        if (m->img_pending) {
            m->img_pending = 0;
            const char *why = hy4_place_picture(m, ids, n_prompt);
            free(m->img_pix); m->img_pix = NULL;
            if (why) {
                model_reset(m);
                coli_serve_write_error(stdout, cmd.id, why);
                coli_serve_command_dispose(&cmd);
                continue;
            }
        }
        coli_serve_write_accept(stdout, cmd.id, n_prompt);

        uint64_t hits0 = m->ecache.hits, miss0 = m->ecache.misses;
        double t0 = now_s();
        int gen = 0, cancelled = 0, stopped_eos = 0;
        /* polled before every prompt chunk too: a long prompt takes minutes, and a CANCEL that
         * waited for its end held the one slot (every other request a 429) that long */
        for (int i = 0; i < n_prompt && !cancelled; i += m->rows_cap) {
            const int k = n_prompt - i < m->rows_cap ? n_prompt - i : m->rows_cap;
            cancelled = serve_poll_cancel(&prof, cmd.id);
            m->dfly_from = m->dfly && i + k == n_prompt ? k - 1 : -1;   /* the drafter starts from the prompt's last row */
            if (!cancelled) forward_rows(m, ids + i, k, i + k == n_prompt ? logits : NULL);
            m->dfly_from = -1;
        }

        double td0 = now_s();
        if (m->dfly && budget > 0 && !cancelled) {
            /* DFly: the token in hand, drafts after it, one verify step for all of them; each
             * draft is kept as the target would have chosen it (greedy: its argmax; sampling: with
             * the target's probability of it, a rejected one resampled without it), so the text
             * is the target's own, and the step's next token comes with the verify */
            const float temp = cmd.temperature;
            int pending = sample_token(logits, c->vocab, temp, cmd.top_p), row = 0, done_gen = 0;
            int32_t drafts[HY4_DFLY_W];
            int toks[HY4_DFLY_W];
            float conf[HY4_DFLY_W];
            /* the round's window and the pauses, as the CUDA engines of GGUF files run them: the confidence gate (a
             * fixed window with COLI_DFLY_WINDOW=fixed); a plain step's time measured when the drafts keep failing,
             * and the drafter paused (16 rounds, doubling to 48) when its rounds make fewer tokens a ms than plain
             * steps, or when the gate takes none six times running */
            const char *we = getenv("COLI_DFLY_WINDOW");
            const int gated = !(we && !strcmp(we, "fixed"));
            const char *pe = getenv("COLI_DFLY_PAUSE");   /* 0: never paused (measures) */
            const int pauses = !(pe && *pe == '0');
#ifdef COLI_CUDA
            const int offload = !hy4u_all_resident();
#else
            const int offload = 1;
#endif
            /* experts the card and the RAM cache cannot hold, read from the drive: at most 2 drafts a round, 1 the first,
             * and their priors, as the CUDA engines of GGUF files run an SSD's experts */
            const int ssd = offload && m->ecache.cap < m->c.n_layers * m->c.n_routed;
            if (!g_hy4_dcosts.ratio[0]) hy4dc_init(&g_hy4_dcosts, offload, ssd);
            Hy4DGate gate;
            hy4dg_init(&gate, &g_hy4_dcosts, offload, ssd, temp);
            double ema_accept = 1.0, plain_ms = 0.0, rate_ema = 0.0;
            long plain_n = 0, rate_n = 0, round_i = 0;
            int pause_left = 0, pause_len = 16, low_streak = 0, slow_streak = 0, probe_done = 0;
            long n_paused = 0, n_slow = 0, n_low = 0;
            double sum_round = 0.0, sum_prop = 0.0;
            memset(g_hy4_dk_ms, 0, sizeof g_hy4_dk_ms); memset(g_hy4_dk_n, 0, sizeof g_hy4_dk_n); memset(g_hy4_dk_acc, 0, sizeof g_hy4_dk_acc);
            while (!cancelled && !done_gen) {
                if (pending == c->eos_id) { stopped_eos = 1; break; }
                int nbytes = tok_decode(tok, &pending, 1, outbuf, (int)sizeof(outbuf));
                if (nbytes > 0) coli_serve_write_data(stdout, cmd.id, outbuf, (size_t)nbytes);
                gen++;
                if (gen >= budget || m->pos >= c->ctx) break;
                if ((cancelled = serve_poll_cancel(&prof, cmd.id))) break;
                const double tr0 = now_s();
                int k = m->dfly_k;
                if (ssd && k > 2) k = 2;
                if (k > budget - gen) k = budget - gen;
                if (k > c->ctx - m->pos - 1) k = c->ctx - m->pos - 1;
                const int remaining = budget - gen;
                if (!probe_done && plain_n == 0 && pause_left == 0 &&
                    (offload ? round_i >= 6 && ema_accept < 0.45 && remaining >= 12 : round_i >= 8 && ema_accept < 0.30 && remaining >= 16)) {
                    probe_done = 1;
                    pause_left = 2;   /* a plain step's time */
                }
                if (!pauses) { pause_left = 0; probe_done = 1; }
                const int paused = pause_left > 0;
                if (paused) { k = 0; pause_left--; n_paused++; }
                const int nd = k > 0 ? hy4_dfly_round(m, pending, row, k, drafts, conf) : 0;
                const double tr1 = now_s();
                int kv = nd;
                if (gated && nd > 0) {
                    kv = hy4dg_choose(&gate, conf, nd);
                    if (kv == 0 && ++low_streak >= 6) { n_low++; pause_left = pause_len; pause_len = pause_len * 2 < 48 ? pause_len * 2 : 48; low_streak = 0; }
                    else if (kv > 0) low_streak = 0;
                }
                round_i++;
                toks[0] = pending;
                for (int i = 0; i < kv; i++) toks[i + 1] = drafts[i];
                const int pos0 = m->pos;
                forward_verify(m, toks, kv + 1);
                m->dfly_draft_s += tr1 - tr0; m->dfly_verify_s += now_s() - tr1;
                int acc = 0, next = -1;
                for (; acc < kv; acc++) {
                    const float *lg = m->dfly_logits + (size_t)acc * (size_t)c->vocab;
                    if (temp <= 1e-6f) {
                        const int a = hy4_argmax(lg, c->vocab);
                        if (a != drafts[acc]) { next = a; break; }
                    } else {
                        hy4_probs(lg, c->vocab, temp, cmd.top_p, m->dfly_prob);
                        if (!(rand_f32() < m->dfly_prob[drafts[acc]])) { next = hy4_sample_from(m->dfly_prob, c->vocab, drafts[acc]); break; }
                    }
                }
                if (next < 0) {
                    const float *lg = m->dfly_logits + (size_t)kv * (size_t)c->vocab;
                    if (temp <= 1e-6f) next = hy4_argmax(lg, c->vocab);
                    else { hy4_probs(lg, c->vocab, temp, cmd.top_p, m->dfly_prob); next = hy4_sample_from(m->dfly_prob, c->vocab, -1); }
                }
                m->dfly_rounds++; m->dfly_drafted += kv; m->dfly_accepted += acc;
                {   /* the round's books: a plain step's time, the drafter's rate against it, the gate's lesson */
                    const double round_ms = (now_s() - tr0) * 1e3, verify_ms = (now_s() - tr1) * 1e3, propose_ms = (tr1 - tr0) * 1e3;
                    if (paused) {
                        if (plain_n == 0 || (verify_ms < 0.5 * plain_ms && plain_n <= 4)) plain_ms = verify_ms;
                        else { const double v = hy4_clampd(verify_ms, 0.67 * plain_ms, 1.5 * plain_ms); plain_ms += (v > plain_ms ? 0.05 : 0.2) * (v - plain_ms); }
                        plain_n++;
                        hy4dc_observe(&g_hy4_dcosts, 0, plain_ms);
                    }
                    /* the drafter's rate over the rounds that verified drafts (COLI_DFLY_RATE_ALL=1: every drafted
                     * round, those the gate took none of too) */
                    static int rate_all = -1;
                    if (rate_all < 0) { const char *e = getenv("COLI_DFLY_RATE_ALL"); rate_all = e && *e == '1'; }
                    if ((kv > 0 || (rate_all && nd > 0)) && round_ms > 0.0) {
                        const double r = (double)(acc + 1) / round_ms;
                        rate_ema = rate_n == 0 ? r : 0.85 * rate_ema + 0.15 * hy4_clampd(r, 0.5 * rate_ema, 2.0 * rate_ema);
                        rate_n++;
                        if (plain_ms > 0.0 && rate_n >= 6) {
                            if (rate_ema < 0.97 / plain_ms) {
                                if (++slow_streak >= 3) { n_slow++; pause_left = pause_len; pause_len = pause_len * 2 < 48 ? pause_len * 2 : 48; slow_streak = 0; }
                            } else { slow_streak = 0; if (rate_ema >= 1.03 / plain_ms) pause_len = 16; }
                        }
                        if (kv > 0) ema_accept = 0.85 * ema_accept + 0.15 * (double)acc / (double)kv;
                    }
                    sum_round += round_ms; sum_prop += propose_ms;
                    if (kv <= HY4G_SLOTS) { g_hy4_dk_ms[kv] += verify_ms; g_hy4_dk_n[kv]++; g_hy4_dk_acc[kv] += acc; }
                    if (gated && nd > 0) hy4dg_observe(&gate, conf, kv, acc + 1, acc, round_ms - propose_ms, round_ms, temp);
                }
                for (int i = 0; i < acc; i++) {
                    if (drafts[i] == c->eos_id) { stopped_eos = 1; done_gen = 1; break; }
                    int tb = drafts[i];
                    nbytes = tok_decode(tok, &tb, 1, outbuf, (int)sizeof(outbuf));
                    if (nbytes > 0) coli_serve_write_data(stdout, cmd.id, outbuf, (size_t)nbytes);
                    gen++;
                    if (gen >= budget) { done_gen = 1; break; }
                }
                hy4_rollback(m, pos0 + acc + 1);
                row = acc;
                pending = next;
            }
            m->dfly_from = -1;
            if (getenv("COLI_DFLY_LOG"))
                fprintf(stderr, "[hy4] DFly request: %ld rounds paused (%ld pauses for the rate, %ld for the gate), plain %.1f ms, "
                                "rate %.4f tok/ms, accept %.2f, bias %.2f; %ld rounds: %.0f ms of rounds (%.0f drafting) in %.0f ms\n", n_paused, n_slow, n_low,
                        plain_ms, rate_ema, ema_accept, gate.bias, round_i, sum_round, sum_prop, (now_s() - td0) * 1e3);
        }
        for (int step = 0; !m->dfly && step < budget && !cancelled; step++) {
            if ((cancelled = serve_poll_cancel(&prof, cmd.id))) break;
            int next = sample_token(logits, c->vocab, cmd.temperature, cmd.top_p);
            if (next == c->eos_id) { stopped_eos = 1; break; }
            int nbytes = tok_decode(tok, &next, 1, outbuf, (int)sizeof(outbuf));
            if (nbytes > 0) coli_serve_write_data(stdout, cmd.id, outbuf, (size_t)nbytes);
            gen++;
            if (step + 1 < budget && m->pos < c->ctx)
                forward_one(m, next, logits);
        }
        double elapsed = now_s() - td0;
        (void)t0;
        uint64_t dh = m->ecache.hits - hits0, dm = m->ecache.misses - miss0;
        ColiServeDone done;
        done.completion_tokens = gen;
        done.tokens_per_second = (gen > 0 && elapsed > 0.0) ? ((double)gen / elapsed) : 0.0;
        done.cache_hit_percent = (dh + dm) > 0 ? (100.0 * (double)dh / (double)(dh + dm)) : 100.0;
        done.rss_gb = rss_gb();
        done.prompt_tokens = n_prompt;
        done.length_limited = (!stopped_eos && !cancelled && gen >= budget && budget > 0) ? 1 : 0;
        coli_serve_write_done_cached(stdout, cmd.id, &done, 0);
        if (g_hy4_usage[0]) rt_save(g_hy4_usage, 1);   /* each turn: a server is stopped, not left to exit (USAGE_SAVE=0 skips it) */
#ifdef COLI_CUDA
        hy4u_report();
#endif
#ifdef COLI_VULKAN
        hy4v_report();
#endif
        if (m->dfly && m->dfly_rounds)
            fprintf(stderr, "[hy4] DFly: %ld rounds, %ld drafted, %ld kept: %.2f tokens a verify step; a round drafts in %.1f ms, "
                            "verifies in %.1f ms\n", m->dfly_rounds, m->dfly_drafted, m->dfly_accepted,
                    (double)(m->dfly_rounds + m->dfly_accepted) / (double)m->dfly_rounds,
                    1e3 * m->dfly_draft_s / (double)m->dfly_rounds, 1e3 * m->dfly_verify_s / (double)m->dfly_rounds);
        if (m->dfly && getenv("COLI_DFLY_LOG"))
            for (int j = 0; j <= HY4G_SLOTS; j++)
                if (g_hy4_dk_n[j]) fprintf(stderr, "[hy4] DFly width %d: %ld rounds, %.1f ms a verify, %.2f kept\n", j, g_hy4_dk_n[j],
                                           g_hy4_dk_ms[j] / (double)g_hy4_dk_n[j], (double)g_hy4_dk_acc[j] / (double)g_hy4_dk_n[j]);
        coli_serve_command_dispose(&cmd);
    }

    free(ids);
    free(logits);
    return 0;
}

/* ------------------------------------------------------------------- main ---- */

int main(int argc, char **argv) {
    coli_env_sycl_aliases();   /* a SYCL build: COLI_SYCL<x> is read as COLI_CUDA<x>; first, before the OpenMP re-exec */
    coli_env_check(CE_HY4, "hy4_flash");
#ifdef COLI_CUDA
    {   /* every kernel loaded when CUDA starts: the runtime loads one at its first launch otherwise, and waits for the
         * device to be idle to do it, while a decode step's device waits for the host (hy4_cuchain.h's routed experts in
         * the frame: a kernel first met by a frame stopped both until the wait gave up). About 90 MB of VRAM. */
        const char *cch = getenv("COLI_CUDA_CHAIN");
        if (hy4_chain_moe_on() && !(cch && *cch == '0')) setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    }
#endif

    const char *snap = getenv("SNAP");
    const char *prompt = getenv("PROMPT");
    const char *prompt_ids_str = NULL;
    const char *dump_logits_path = NULL;
    int chat_mode = 0;
    int ctx = getenv("CTX") ? atoi(getenv("CTX")) : 0;
    int max_tokens = getenv("NGEN") ? atoi(getenv("NGEN")) : 64;
    float temp = getenv("COLI_TEMP") ? (float)atof(getenv("COLI_TEMP")) : 0.0f;
    float top_p = 1.0f;
    double ram_gb = getenv("RAM_GB") ? atof(getenv("RAM_GB")) : 0.0;   /* 0: from the RAM available */
    int serve = getenv("SERVE") && atoi(getenv("SERVE")) != 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) snap = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--prompt-ids") && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump_logits_path = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
        else if (!strcmp(argv[i], "--serve")) serve = 1;
        else if (argv[i][0] != '-' && !snap) snap = argv[i];
    }

    if (!snap || !*snap) {
        fprintf(stderr, "Usage: SNAP=/path/to/model %s [--prompt TEXT | --prompt-ids 1,2,3 | --chat | --serve]\n", argv[0]);
        return 1;
    }

    Model m;
    model_load(&m, snap, ctx, ram_gb);
    hy4_dfly_open(&m);
    hy4_vision_open(&m, snap);

    Tok tok;
    memset(&tok, 0, sizeof(tok));
    char tpath[4096];
    snprintf(tpath, sizeof(tpath), "%s/tokenizer.json", snap);
    FILE *tf = fopen(tpath, "rb");
    int has_tok = 0;
    if (tf) { fclose(tf); tok_load(&tok, tpath); has_tok = 1; }

    if (serve) {
        if (!has_tok) { fprintf(stderr, "[hy4] SERVE=1 requires %s\n", tpath); model_free(&m); return 1; }
        int rc = run_serve(&m, &tok);
        tok_free(&tok);
        model_free(&m);
        return rc;
    }

    float *logits = (float *)xmalloc((size_t)m.c.vocab * sizeof(float), "logits");
    int *ids = (int *)xmalloc((size_t)m.c.ctx * sizeof(int), "ids");

    if (chat_mode) {
        if (!has_tok) { fprintf(stderr, "[hy4] --chat requires %s\n", tpath); return 1; }
        char line[4096], outbuf[512];
        fprintf(stderr, "[hy4] interactive chat ready (ctx=%d, layers=%d). Ctrl-D to exit.\n", m.c.ctx, m.c.n_layers);
        while (fprintf(stderr, "\n> "), fflush(stderr), fgets(line, sizeof(line), stdin)) {
            int n = tok_encode(&tok, line, (int)strlen(line), ids, m.c.ctx);
            if (n < 1) continue;
            model_reset(&m);
            prefill(&m, ids, n, logits);
            int budget = max_tokens;
            if (budget > m.c.ctx - n) budget = m.c.ctx - n;
            for (int step = 0; step < budget; step++) {
                int next = sample_token(logits, m.c.vocab, temp, top_p);
                if (next == m.c.eos_id) break;
                int nb = tok_decode(&tok, &next, 1, outbuf, (int)sizeof(outbuf));
                if (nb > 0) { fwrite(outbuf, 1, (size_t)nb, stdout); fflush(stdout); }
                if (step + 1 < budget && m.pos < m.c.ctx) forward_one(&m, next, logits);
            }
            putchar('\n');
        }
    } else {
        int n = 0;
        if (prompt_ids_str) {
            const char *p = prompt_ids_str;
            while (*p && n < m.c.ctx) {
                char *end = NULL;
                long v = strtol(p, &end, 10);
                if (end == p) break;
                ids[n++] = (int)v;
                p = end;
                while (*p == ',' || *p == ' ') p++;
            }
        } else if (prompt && has_tok) {
            n = tok_encode(&tok, prompt, (int)strlen(prompt), ids, m.c.ctx);
        } else {
            ids[0] = m.c.bos_id < m.c.vocab ? m.c.bos_id : 0;
            n = 1;
        }

        model_reset(&m);
        double tp0 = now_s();
        prefill(&m, ids, n, logits);
        double tp_s = now_s() - tp0;

        if (dump_logits_path) {
            FILE *df = fopen(dump_logits_path, "wb");
            if (!df) { fprintf(stderr, "[hy4] cannot open %s for writing\n", dump_logits_path); return 1; }
            fwrite(logits, sizeof(float), (size_t)m.c.vocab, df);
            fclose(df);
        }

        int gen = 0;
        double td_s = 0.0;
        if (max_tokens > 0) {
            char outbuf[512];
            int budget = max_tokens;
            if (budget > m.c.ctx - n) budget = m.c.ctx - n;
            double td0 = now_s();
            for (int step = 0; step < budget; step++) {
                int next = sample_token(logits, m.c.vocab, temp, top_p);
                if (prompt_ids_str) printf("%s%d", step ? " " : "", next);
                else if (has_tok) {
                    int nb = tok_decode(&tok, &next, 1, outbuf, (int)sizeof(outbuf));
                    if (nb > 0) fwrite(outbuf, 1, (size_t)nb, stdout);
                }
                gen++;
                if (next == m.c.eos_id) break;
                if (step + 1 < budget && m.pos < m.c.ctx) forward_one(&m, next, logits);
            }
            td_s = now_s() - td0;
            putchar('\n');
        }
        double pf_tps = (n > 0 && tp_s > 0.0) ? ((double)n / tp_s) : 0.0;
        double dc_tps = (gen > 0 && td_s > 0.0) ? ((double)gen / td_s) : 0.0;
#ifdef COLI_CUDA
        if (m.xt_on) XT(report)("run", m.ecache.hits, m.ecache.misses);
        hy4u_report();
#endif
        {
            fprintf(stderr,
                    "[hy4] prefill %d tok in %.2fs (%.1f tok/s) | decode %d tok in %.2fs (%.2f tok/s)\n",
                    n, tp_s, pf_tps, gen, td_s, dc_tps);
        }
    }

    free(logits);
    free(ids);
    if (has_tok) tok_free(&tok);
    model_free(&m);
    return 0;
}
