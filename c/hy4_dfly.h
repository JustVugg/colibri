/* hy4_dfly.h -- Tencent Hy4-Flash DFly2 Speculative Drafter (hy_v4_next_dfly, schema v1 and v2).
 *
 * Schema v2 (DFly2.1, Hy4.1-flash): block of 8, fusion into slots 0, 1 and 2 (dfly_fusion_gate,
 * gate1, gate2), slot j predicting draft j (the anchor's slot samples), and a rank-R logit
 * correction in place of the hidden one: lc = down(silu(gate c) * up c), c = [hnorm(h_j);
 * enorm(e_prev)], lc *= slot_scale[j], logits = LM(h_j) + out @ lc; confidence
 * sigmoid(w . [h_j; lc] + b). The tensors as dfly_logit_correction_* or dfly_correction_*
 * (out, scale), as the CUDA engines of GGUF files read them.
 *
 * Self-contained C99 header implementing the official DFly2 drafter architecture
 * (Tencent's hy4-flash_dfly checkpoint and its config):
 *   - GGUF loader (hy4-flash_dfly_Q8_0.gguf, 92 tensors: 16/layer x 5 + 12 global) via
 *     gguf.h + ggml_quants.h (supports F32, F16, BF16, Q8_0, and all ggml quant types).
 *   - Borrows token_embd and output (LM head) from the bound hy_v4_flash target model.
 *   - Slot-0 MTP fusion: x[0] = e0 + (dfly_fusion_eh @ concat(enorm(e0), hnorm(h_t))) * dfly_fusion_gate;
 *     slots 1..K use token_embd[mask_token_id].
 *   - 5 MLA transformer layers with absorbed k_b / v_b, norm_adjacent interleaved RoPE,
 *     unscaled per-head attention sinks, sigmoid output gate (reading pre-attn norm u,
 *     applied after v_b before o_proj), post_attention_norm, and SwiGLU FFN.
 *   - Supports both borrowed target latent K-storage (zero draft KV cache, exact production
 *     mode) and an optional standalone internal latent KV cache with O(1) rollback.
 *   - Serial correction head for slots j = 1..K:
 *       corr_in = concat(hnorm(h_d[j]), enorm(e_prev))  [H first, E second]
 *       h_corr  = h_d[j] + SwiGLU_corr(corr_in)
 *     followed by optional confidence head early-stop:
 *       conf = sigmoid(dot(dfly_confidence, h_corr) + dfly_confidence_b)
 *     and target LM head greedy argmax chaining e_prev = token_embd[draft_tok].
 *   - Lossless greedy speculative verification + O(1) KV position rollback guaranteeing
 *     100% greedy-identical token output across 0, partial, and full acceptance.
 */
#ifndef HY4_DFLY_H
#define HY4_DFLY_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "gguf.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#define HY4_DFLY_K              5
#define HY4_DFLY_PROD_LAYERS    5
#define HY4_DFLY_MAX_LAYERS     16
#define HY4_DFLY_GROUP_SIZE     4
#define HY4_DFLY_MAX_TOP_K      2048

/* ------------------------------------------------------------------ types --- */

typedef struct {
    uint8_t *data;
    int      type;      /* GQ_* from ggml_quants.h */
    int64_t  ne[4];     /* ggml order: ne[0] = row width (in_dim), ne[1] = rows (out_dim) */
    int64_t  nbytes;
    int      owned;     /* 1 = freed by hy4_dfly_free, 0 = borrowed from target */
} Hy4DflyMat;

typedef struct {
    uint32_t schema_version;
    uint32_t block_size;                /* W = K + 1 (default 6 -> K = 5) */
    int      causal_attn;
    int      n_layer;                   /* production: 5 */
    int      n_ctx_train;
    int      n_embd;                    /* D, production: 3072 */
    int      n_ff;                      /* F, production: 9216 */
    int      n_head;                    /* H, production: 32 */
    int      n_head_kv;                 /* 1 */
    int      n_lora_q;                  /* Rq, production: 1024 */
    int      n_lora_kv;                 /* Rkv, production: 512 */
    int      n_embd_head_k;             /* Rkv + Dr, production: 576 */
    int      n_embd_head_v;             /* Rkv, production: 512 */
    int      n_embd_head_k_mla;         /* Dn + Dr, production: 256 */
    int      n_embd_head_v_mla;         /* Dv, production: 256 */
    int      n_nope;                    /* Dn = n_embd_head_k_mla - n_rot, production: 192 */
    int      n_rot;                     /* Dr, production: 64 */
    float    rope_freq_base;
    float    norm_rms_eps;
    int      target_kv_layers[HY4_DFLY_MAX_LAYERS];
    int      target_index_layers[HY4_DFLY_MAX_LAYERS];
    int      target_index_top_k;        /* S, production: 2048 */
    int      hidden_correction_length;  /* C */
    int      has_confidence_head;
    int      mask_token_id;             /* production: 120009 */
    int      n_vocab;                   /* production: 120832 */
    int      source_mrope_sections[3];
    int      lc_rank;                   /* v2: the logit correction's rank (0: v1's hidden correction) */
    int      lc_slots;                  /* v2: its slot scales */
    int      conf_dim;                  /* the confidence head's width: D, or D + lc_rank */
    int      fuse012;                   /* v2: the fusion into slots 0, 1 and 2 */
    int      sample_from_anchor;        /* v2: slot j predicts draft j (v1: slot j + 1) */
} Hy4DflyConfig;

typedef struct {
    float     *attn_norm;       /* F32 [D] */
    Hy4DflyMat wq_a;            /* mat [D, Rq] */
    float     *attn_q_a_norm;   /* F32 [Rq] */
    Hy4DflyMat wq_b;            /* mat [Rq, H * (Dn + Dr)] */
    Hy4DflyMat wkv_a_mqa;       /* mat [D, Rkv + Dr] */
    float     *attn_kv_a_norm;  /* F32 [Rkv] */
    Hy4DflyMat wk_b;            /* mat [Dn, Rkv, H] */
    Hy4DflyMat wv_b;            /* mat [Rkv, Dv, H] */
    float     *attn_sinks;      /* F32 [H] */
    Hy4DflyMat wqkv_gate;       /* mat [D, H * Dv] */
    Hy4DflyMat wo;              /* mat [H * Dv, D] */
    float     *attn_post_norm;  /* F32 [D] */
    float     *ffn_norm;        /* F32 [D] */
    Hy4DflyMat ffn_gate;        /* mat [D, F] */
    Hy4DflyMat ffn_up;          /* mat [D, F] */
    Hy4DflyMat ffn_down;        /* mat [F, D] */
} Hy4DflyLayer;

/* Optional external target latent K-storage passed per draft call (exact production mode).
 * Each k_rows[il] points to n_ctx[il] contiguous F32 rows of width (n_lora_kv + n_rot),
 * already normed and rotated by the corresponding target layer target_kv_layers[il]. */
typedef struct {
    const float *k_rows[HY4_DFLY_MAX_LAYERS];
    int          n_ctx[HY4_DFLY_MAX_LAYERS];
} Hy4DflyTargetKCtx;

typedef struct {
    Hy4DflyConfig cfg;
    Hy4DflyLayer  layers[HY4_DFLY_MAX_LAYERS];

    /* Global DFly2 weights */
    float     *output_norm;             /* F32 [D] */
    float     *dfly_fusion_enorm;       /* F32 [D] */
    float     *dfly_fusion_hnorm;       /* F32 [D] */
    Hy4DflyMat dfly_fusion_eh;          /* mat [2*D, D] */
    float     *dfly_fusion_gate;        /* F32 [D] */
    float     *dfly_fusion_gate1;       /* v2: F32 [D], slot 1 */
    float     *dfly_fusion_gate2;       /* v2: F32 [D], slot 2 */
    Hy4DflyMat dfly_lc_out;             /* v2: mat [R, V] */
    float     *dfly_lc_scale;           /* v2: F32 [lc_slots] */

    float     *dfly_correction_hnorm;   /* F32 [D] */
    float     *dfly_correction_enorm;   /* F32 [D] */
    Hy4DflyMat dfly_correction_gate;    /* mat [2*D, C] */
    Hy4DflyMat dfly_correction_up;      /* mat [2*D, C] */
    Hy4DflyMat dfly_correction_down;    /* mat [C, D] */

    float     *dfly_confidence;         /* F32 [D] */
    float      dfly_confidence_b;       /* F32 scalar */

    /* Borrowed target embedding & LM head matrices ([D, V]) */
    Hy4DflyMat target_tok_embd;
    Hy4DflyMat target_lm_head;

    /* Optional standalone internal latent KV cache: [n_layer][kv_cap][Rkv + Dr] */
    float     *kv_cache;
    int        kv_cap;
    int        kv_len;

    /* Optional confidence early-stop threshold in (0, 1); 0.0f disables early-stop */
    float      conf_threshold;

    char       err[512];
} Hy4DflyModel;

/* --------------------------------------------------------------- helpers ---- */

static inline float hy4_dfly_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float hy4_dfly_siluf(float x) {
    return x / (1.0f + expf(-x));
}

static inline void hy4_dfly_rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

/* Interleaved RoPE (norm_adjacent): pairs (2j, 2j+1). */
static inline void hy4_dfly_rope_adjacent(float *x, int rope_dim, int pos, float theta) {
    int half = rope_dim / 2;
    for (int j = 0; j < half; j++) {
        float freq = 1.0f / powf(theta, (float)(2 * j) / (float)rope_dim);
        float ang  = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float a = x[2 * j], b = x[2 * j + 1];
        x[2 * j]     = a * c - b * s;
        x[2 * j + 1] = a * s + b * c;
    }
}

/* An engine may run the drafter's matrices somewhere else (hy4_flash.c: on its CUDA card, the target's
 * LM head included): the hook returns 0 when it did, anything else leaves the matrix to the CPU. */
static int (*hy4_dfly_mm_hook)(float *y, const float *x, const Hy4DflyMat *w, int S, int I, int O);

static inline int hy4_dfly_mat_mul(float *y, const float *x, const Hy4DflyMat *w, int S, int I, int O) {
    if (!w || !w->data) return -1;
    if (hy4_dfly_mm_hook && hy4_dfly_mm_hook(y, x, w, S, I, O) == 0) return 0;
    return gq_matmul(y, x, w->data, w->type, S, I, O);
}

static inline int hy4_dfly_mat_mul_slice(float *y, const float *x, const Hy4DflyMat *w,
                                         int64_t slice_idx, int S, int I, int O) {
    if (!w || !w->data) return -1;
    int64_t rb = gq_row_bytes(w->type, I);
    if (rb < 0) return -1;
    const uint8_t *base = w->data + slice_idx * (int64_t)O * rb;
    return gq_matmul(y, x, base, w->type, S, I, O);
}

static inline int hy4_dfly_mat_get_row(float *out, const Hy4DflyMat *w, int64_t row, int I) {
    if (!w || !w->data || row < 0 || row >= w->ne[1]) return -1;
    if (w->type == GQ_F32) {
        memcpy(out, (const float *)w->data + row * (int64_t)I, (size_t)I * sizeof(float));
        return 0;
    }
    int64_t rb = gq_row_bytes(w->type, I);
    if (rb < 0) return -1;
    return gq_dequant_row(w->type, w->data + row * rb, out, I);
}

static inline int32_t hy4_dfly_argmax_f32(const float *logits, int vocab, int *out_finite) {
    int32_t best_id = 0;
    float best_val = -INFINITY;
    int finite = 1;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (!isfinite(v)) {
            finite = 0;
        } else if (v > best_val) {
            best_val = v;
            best_id  = (int32_t)i;
        }
    }
    if (out_finite) *out_finite = finite;
    return best_id;
}

/* ----------------------------------------------------------- memory / free --- */

static inline void hy4_dfly_mat_free(Hy4DflyMat *w) {
    if (w && w->owned && w->data) free(w->data);
    if (w) memset(w, 0, sizeof(*w));
}

static inline void hy4_dfly_free(Hy4DflyModel *m) {
    if (!m) return;
    for (int i = 0; i < HY4_DFLY_MAX_LAYERS; i++) {
        Hy4DflyLayer *l = &m->layers[i];
        free(l->attn_norm);
        hy4_dfly_mat_free(&l->wq_a);
        free(l->attn_q_a_norm);
        hy4_dfly_mat_free(&l->wq_b);
        hy4_dfly_mat_free(&l->wkv_a_mqa);
        free(l->attn_kv_a_norm);
        hy4_dfly_mat_free(&l->wk_b);
        hy4_dfly_mat_free(&l->wv_b);
        free(l->attn_sinks);
        hy4_dfly_mat_free(&l->wqkv_gate);
        hy4_dfly_mat_free(&l->wo);
        free(l->attn_post_norm);
        free(l->ffn_norm);
        hy4_dfly_mat_free(&l->ffn_gate);
        hy4_dfly_mat_free(&l->ffn_up);
        hy4_dfly_mat_free(&l->ffn_down);
    }
    free(m->output_norm);
    free(m->dfly_fusion_enorm);
    free(m->dfly_fusion_hnorm);
    hy4_dfly_mat_free(&m->dfly_fusion_eh);
    free(m->dfly_fusion_gate);
    free(m->dfly_fusion_gate1);
    free(m->dfly_fusion_gate2);
    hy4_dfly_mat_free(&m->dfly_lc_out);
    free(m->dfly_lc_scale);
    free(m->dfly_correction_hnorm);
    free(m->dfly_correction_enorm);
    hy4_dfly_mat_free(&m->dfly_correction_gate);
    hy4_dfly_mat_free(&m->dfly_correction_up);
    hy4_dfly_mat_free(&m->dfly_correction_down);
    free(m->dfly_confidence);
    hy4_dfly_mat_free(&m->target_tok_embd);
    hy4_dfly_mat_free(&m->target_lm_head);
    free(m->kv_cache);
    memset(m, 0, sizeof(*m));
}

static inline int hy4_dfly_kv_alloc(Hy4DflyModel *m, int kv_cap) {
    if (!m || kv_cap < 0) return -1;
    free(m->kv_cache);
    m->kv_cache = NULL;
    m->kv_cap   = 0;
    m->kv_len   = 0;
    if (kv_cap == 0) return 0;
    int n_kv_row = m->cfg.n_lora_kv + m->cfg.n_rot;
    if (m->cfg.n_layer <= 0 || n_kv_row <= 0) return -1;
    size_t total = (size_t)m->cfg.n_layer * (size_t)kv_cap * (size_t)n_kv_row;
    m->kv_cache = (float *)calloc(total, sizeof(float));
    if (!m->kv_cache) return -1;
    m->kv_cap = kv_cap;
    return 0;
}

/* O(1) KV cache rollback to new_kv_len valid positions. */
static inline void hy4_dfly_kv_rollback(Hy4DflyModel *m, int new_kv_len) {
    if (!m) return;
    if (new_kv_len < 0) new_kv_len = 0;
    if (new_kv_len > m->kv_cap) new_kv_len = m->kv_cap;
    m->kv_len = new_kv_len;
}

/* Bind borrowed target token_embd.weight and output.weight ([D, V] in any ggml type). */
static inline int hy4_dfly_bind_target(Hy4DflyModel *m,
                                       const void *tok_embd, int tok_type,
                                       const void *lm_head, int lm_type,
                                       int n_vocab) {
    if (!m || !tok_embd || !lm_head || n_vocab <= 0 || m->cfg.n_embd <= 0) return -1;
    int64_t rb_e = gq_row_bytes(tok_type, m->cfg.n_embd);
    int64_t rb_o = gq_row_bytes(lm_type, m->cfg.n_embd);
    if (rb_e < 0 || rb_o < 0) return -1;

    hy4_dfly_mat_free(&m->target_tok_embd);
    m->target_tok_embd.data   = (uint8_t *)(uintptr_t)tok_embd;
    m->target_tok_embd.type   = tok_type;
    m->target_tok_embd.ne[0]  = m->cfg.n_embd;
    m->target_tok_embd.ne[1]  = n_vocab;
    m->target_tok_embd.ne[2]  = 1;
    m->target_tok_embd.ne[3]  = 1;
    m->target_tok_embd.nbytes = rb_e * (int64_t)n_vocab;
    m->target_tok_embd.owned  = 0;

    hy4_dfly_mat_free(&m->target_lm_head);
    m->target_lm_head.data   = (uint8_t *)(uintptr_t)lm_head;
    m->target_lm_head.type   = lm_type;
    m->target_lm_head.ne[0]  = m->cfg.n_embd;
    m->target_lm_head.ne[1]  = n_vocab;
    m->target_lm_head.ne[2]  = 1;
    m->target_lm_head.ne[3]  = 1;
    m->target_lm_head.nbytes = rb_o * (int64_t)n_vocab;
    m->target_lm_head.owned  = 0;

    m->cfg.n_vocab = n_vocab;
    return 0;
}

/* ----------------------------------------------------------- GGUF loader ---- */

static inline int hy4_dfly_read_f32_tensor(const gguf_ctx *g, const char *name,
                                           int64_t expected_numel, float **out, char *err) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) {
        snprintf(err, 512, "hy4_dfly: missing tensor %s", name);
        return -1;
    }
    int64_t numel = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (numel != expected_numel) {
        snprintf(err, 512, "hy4_dfly: tensor %s has %lld elements, expected %lld",
                 name, (long long)numel, (long long)expected_numel);
        return -1;
    }
    float *buf = (float *)malloc((size_t)numel * sizeof(float));
    if (!buf) {
        snprintf(err, 512, "hy4_dfly: out of memory allocating %s", name);
        return -1;
    }
    if (gguf_read_f32(g, t, buf) != 0) {
        free(buf);
        snprintf(err, 512, "hy4_dfly: failed reading tensor %s", name);
        return -1;
    }
    *out = buf;
    return 0;
}

static inline int hy4_dfly_read_mat_tensor(const gguf_ctx *g, const char *name,
                                           int64_t e0, int64_t e1, int64_t e2,
                                           Hy4DflyMat *out, char *err) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) {
        snprintf(err, 512, "hy4_dfly: missing tensor %s", name);
        return -1;
    }
    if (t->ne[0] != e0 || t->ne[1] != e1 || t->ne[2] != e2 || t->ne[3] != 1) {
        snprintf(err, 512, "hy4_dfly: tensor %s has shape [%lld,%lld,%lld], expected [%lld,%lld,%lld]",
                 name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                 (long long)e0, (long long)e1, (long long)e2);
        return -1;
    }
    uint8_t *raw = (uint8_t *)malloc((size_t)(t->nbytes > 0 ? t->nbytes : 1));
    if (!raw) {
        snprintf(err, 512, "hy4_dfly: out of memory allocating %s", name);
        return -1;
    }
    if (gguf_read(g, t, raw, 0, t->nbytes) != 0) {
        free(raw);
        snprintf(err, 512, "hy4_dfly: failed reading tensor %s", name);
        return -1;
    }
    out->data   = raw;
    out->type   = t->type;
    out->ne[0]  = t->ne[0];
    out->ne[1]  = t->ne[1];
    out->ne[2]  = t->ne[2];
    out->ne[3]  = t->ne[3];
    out->nbytes = t->nbytes;
    out->owned  = 1;
    return 0;
}

static inline int hy4_dfly_read_u32_array(const gguf_ctx *g, const char *key,
                                          int *dst, int max_n, int *out_n) {
    const gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_T_ARRAY || (int)kv->n > max_n) return -1;
    for (uint64_t i = 0; i < kv->n; i++) {   /* any integer type: DFly2.1's files keep them as i32 */
        switch (kv->atype) {
        case GGUF_T_U8:  dst[i] = ((const uint8_t *)kv->arr)[i]; break;
        case GGUF_T_I8:  dst[i] = ((const int8_t *)kv->arr)[i]; break;
        case GGUF_T_U16: dst[i] = ((const uint16_t *)kv->arr)[i]; break;
        case GGUF_T_I16: dst[i] = ((const int16_t *)kv->arr)[i]; break;
        case GGUF_T_U32: dst[i] = (int)((const uint32_t *)kv->arr)[i]; break;
        case GGUF_T_I32: dst[i] = ((const int32_t *)kv->arr)[i]; break;
        case GGUF_T_U64: dst[i] = (int)((const uint64_t *)kv->arr)[i]; break;
        case GGUF_T_I64: dst[i] = (int)((const int64_t *)kv->arr)[i]; break;
        default: return -1;
        }
    }
    if (out_n) *out_n = (int)kv->n;
    return 0;
}

/* Load a hy_v4_next_dfly GGUF file (e.g. hy4-flash_dfly_Q8_0.gguf).
 * Pass kv_cap > 0 to allocate an internal standalone latent KV cache, or 0 for zero-KV
 * production mode (where target K-storage is supplied to hy4_dfly_draft_with_ctx). */
static inline int hy4_dfly_load_gguf(Hy4DflyModel *m, const char *gguf_path, int kv_cap) {
    if (!m || !gguf_path) return -1;
    memset(m, 0, sizeof(*m));

    gguf_ctx g;
    if (gguf_open(&g, gguf_path) != 0) {
        snprintf(m->err, sizeof(m->err), "hy4_dfly: %.490s", g.err);
        return -1;
    }

    const char *arch = gguf_get_str(&g, "general.architecture");
    if (!arch || strcmp(arch, "hy_v4_next_dfly") != 0) {
        snprintf(m->err, sizeof(m->err), "hy4_dfly: general.architecture='%s', expected 'hy_v4_next_dfly'",
                 arch ? arch : "(null)");
        gguf_close(&g);
        return -1;
    }

    Hy4DflyConfig *c = &m->cfg;
    c->schema_version           = (uint32_t)gguf_get_int(&g, "hy_v4_next_dfly.schema_version", 1);
    const int v2 = c->schema_version == 2;
    c->block_size               = (uint32_t)gguf_get_int(&g, "hy_v4_next_dfly.block_size",
                                                         gguf_get_int(&g, "hy_v4_next_dfly.dflash_block_size", v2 ? 8 : HY4_DFLY_K + 1));
    c->causal_attn              = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.causal", 1);
    c->n_layer                  = (int)gguf_get_int(&g, "hy_v4_next_dfly.block_count", 0);
    c->n_ctx_train              = (int)gguf_get_int(&g, "hy_v4_next_dfly.context_length", 0);
    c->n_embd                   = (int)gguf_get_int(&g, "hy_v4_next_dfly.embedding_length", 0);
    c->n_ff                     = (int)gguf_get_int(&g, "hy_v4_next_dfly.feed_forward_length", 0);
    c->n_head                   = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.head_count", 0);
    c->n_head_kv                = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.head_count_kv", 1);
    c->n_lora_q                 = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.q_lora_rank", 0);
    c->n_lora_kv                = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.kv_lora_rank", 0);
    c->n_embd_head_k            = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.key_length", 0);
    c->n_embd_head_v            = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.value_length", 0);
    c->n_embd_head_k_mla        = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.key_length_mla", 0);
    c->n_embd_head_v_mla        = (int)gguf_get_int(&g, "hy_v4_next_dfly.attention.value_length_mla", 0);
    c->n_rot                    = (int)gguf_get_int(&g, "hy_v4_next_dfly.rope.dimension_count", 0);
    c->rope_freq_base           = (float)gguf_get_float(&g, "hy_v4_next_dfly.rope.freq_base", 10000.0);
    c->norm_rms_eps             = (float)gguf_get_float(&g, "hy_v4_next_dfly.attention.layer_norm_rms_epsilon", 1e-5);
    c->target_index_top_k       = (int)gguf_get_int(&g, "hy_v4_next_dfly.target_index_top_k", HY4_DFLY_MAX_TOP_K);
    c->hidden_correction_length = (int)gguf_get_int(&g, "hy_v4_next_dfly.hidden_correction_length", 0);
    c->has_confidence_head      = (int)gguf_get_int(&g, "hy_v4_next_dfly.has_confidence_head", 1);
    c->mask_token_id            = (int)gguf_get_int(&g, "tokenizer.ggml.mask_token_id", 120009);
    c->n_nope                   = c->n_embd_head_k_mla - c->n_rot;
    /* v2's global tensors: dfly_logit_correction_* or the compact dfly_correction_* with out and scale */
    const int lc_long = v2 && gguf_find(&g, "dfly_logit_correction_out.weight");
    const char *n_hn = lc_long ? "dfly_logit_correction_hnorm.weight" : "dfly_correction_hnorm.weight";
    const char *n_en = lc_long ? "dfly_logit_correction_enorm.weight" : "dfly_correction_enorm.weight";
    const char *n_ga = lc_long ? "dfly_logit_correction_gate.weight" : "dfly_correction_gate.weight";
    const char *n_up = lc_long ? "dfly_logit_correction_up.weight" : "dfly_correction_up.weight";
    const char *n_dn = lc_long ? "dfly_logit_correction_down.weight" : "dfly_correction_down.weight";
    const char *n_ou = lc_long ? "dfly_logit_correction_out.weight" : "dfly_correction_out.weight";
    const char *n_sc = lc_long ? "dfly_logit_correction_slot_scale.weight" : "dfly_correction_scale.weight";
    if (v2) {
        const gguf_tensor *tg = gguf_find(&g, n_ga), *to = gguf_find(&g, n_ou), *ts = gguf_find(&g, n_sc), *tc = gguf_find(&g, "dfly_confidence.weight");
        c->hidden_correction_length = (int)gguf_get_int(&g, "hy_v4_next_dfly.logit_correction_length", tg ? tg->ne[1] : 0);
        c->lc_rank  = (int)gguf_get_int(&g, "hy_v4_next_dfly.logit_correction_rank", to ? to->ne[0] : 0);
        c->lc_slots = (int)gguf_get_int(&g, "hy_v4_next_dfly.logit_correction_num_slots", ts ? ts->ne[0] : 0);
        c->conf_dim = tc && tc->ne[0] * tc->ne[1] == (int64_t)c->n_embd + c->lc_rank ? c->n_embd + c->lc_rank : c->n_embd;
        c->sample_from_anchor = (int)gguf_get_int(&g, "hy_v4_next_dfly.sample_from_anchor", 1);
    } else {
        c->conf_dim = c->n_embd;
    }

    const gguf_kv *tok_list = gguf_get(&g, "tokenizer.ggml.tokens");
    if (tok_list && tok_list->type == GGUF_T_ARRAY) {
        c->n_vocab = (int)tok_list->n;
    }

    int n_kv_l = 0, n_idx_l = 0, n_mr = 0;
    if (hy4_dfly_read_u32_array(&g, "hy_v4_next_dfly.target_kv_layers", c->target_kv_layers, HY4_DFLY_MAX_LAYERS, &n_kv_l) != 0) {
        for (int i = 0; i < c->n_layer && i < HY4_DFLY_MAX_LAYERS; i++) c->target_kv_layers[i] = i;
        n_kv_l = c->n_layer;
    }
    if (hy4_dfly_read_u32_array(&g, "hy_v4_next_dfly.target_index_layers", c->target_index_layers, HY4_DFLY_MAX_LAYERS, &n_idx_l) != 0) {
        for (int i = 0; i < n_kv_l; i++) c->target_index_layers[i] = c->target_kv_layers[i];
        n_idx_l = n_kv_l;
    }
    if (hy4_dfly_read_u32_array(&g, "hy_v4_next_dfly.source_mrope_sections", c->source_mrope_sections, 3, &n_mr) != 0) {
        c->source_mrope_sections[0] = c->n_rot / 2;
        c->source_mrope_sections[1] = 0;
        c->source_mrope_sections[2] = 0;
    }

    /* Validate core schema v1 invariants */
    if ((c->schema_version != 1 && c->schema_version != 2) || c->block_size < 2 || !c->causal_attn ||
        c->n_layer < 1 || c->n_layer > HY4_DFLY_MAX_LAYERS ||
        c->n_embd <= 0 || c->n_ff <= 0 || c->n_head <= 0 || c->n_head_kv != 1 ||
        c->n_lora_q <= 0 || c->n_lora_kv <= 0 || c->n_rot <= 0 || (c->n_rot % 2) != 0 ||
        c->n_nope <= 0 || c->n_embd_head_v_mla <= 0 || c->hidden_correction_length <= 0 ||
        n_kv_l != c->n_layer || n_idx_l != c->n_layer ||
        (v2 && (c->lc_rank <= 0 || c->lc_slots < 1 || !c->sample_from_anchor))) {
        snprintf(m->err, sizeof(m->err), "hy4_dfly: invalid schema v%u hyperparameters", c->schema_version);
        gguf_close(&g);
        return -1;
    }

    const char *mtp_fusion = gguf_get_str(&g, "hy_v4_next_dfly.mtp_fusion");
    if (mtp_fusion && strcmp(mtp_fusion, v2 ? "fuse012" : "slot0") != 0) {
        snprintf(m->err, sizeof(m->err), "hy4_dfly: mtp_fusion='%s', expected '%s'", mtp_fusion, v2 ? "fuse012" : "slot0");
        gguf_close(&g);
        return -1;
    }
    c->fuse012 = v2;
    const char *rope_layout = gguf_get_str(&g, "hy_v4_next_dfly.rope_layout");
    if (rope_layout && strcmp(rope_layout, "norm_adjacent") != 0) {
        snprintf(m->err, sizeof(m->err), "hy4_dfly: rope_layout='%s', expected 'norm_adjacent'", rope_layout);
        gguf_close(&g);
        return -1;
    }

    const int64_t D    = c->n_embd;
    const int64_t F    = c->n_ff;
    const int64_t H    = c->n_head;
    const int64_t Rq   = c->n_lora_q;
    const int64_t Rkv  = c->n_lora_kv;
    const int64_t Dr   = c->n_rot;
    const int64_t Dn   = c->n_nope;
    const int64_t Dqk  = c->n_embd_head_k_mla;
    const int64_t Dv   = c->n_embd_head_v_mla;
    const int64_t C    = c->hidden_correction_length;

    char name[128];
    int rc = 0;

    for (int i = 0; i < c->n_layer && rc == 0; i++) {
        Hy4DflyLayer *l = &m->layers[i];

        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        rc |= hy4_dfly_read_f32_tensor(&g, name, D, &l->attn_norm, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_q_a.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, D, Rq, 1, &l->wq_a, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_q_a_norm.weight", i);
        rc |= hy4_dfly_read_f32_tensor(&g, name, Rq, &l->attn_q_a_norm, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_q_b.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, Rq, H * Dqk, 1, &l->wq_b, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_kv_a_mqa.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, D, Rkv + Dr, 1, &l->wkv_a_mqa, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_kv_a_norm.weight", i);
        rc |= hy4_dfly_read_f32_tensor(&g, name, Rkv, &l->attn_kv_a_norm, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_k_b.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, Dn, Rkv, H, &l->wk_b, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_v_b.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, Rkv, Dv, H, &l->wv_b, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_sinks.weight", i);
        rc |= hy4_dfly_read_f32_tensor(&g, name, H, &l->attn_sinks, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_gate.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, D, H * Dv, 1, &l->wqkv_gate, m->err);

        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, H * Dv, D, 1, &l->wo, m->err);

        snprintf(name, sizeof(name), "blk.%d.post_attention_norm.weight", i);
        if (!gguf_find(&g, name)) {
            snprintf(name, sizeof(name), "blk.%d.attn_post_norm.weight", i);
        }
        rc |= hy4_dfly_read_f32_tensor(&g, name, D, &l->attn_post_norm, m->err);

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        rc |= hy4_dfly_read_f32_tensor(&g, name, D, &l->ffn_norm, m->err);

        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, D, F, 1, &l->ffn_gate, m->err);

        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, D, F, 1, &l->ffn_up, m->err);

        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", i);
        rc |= hy4_dfly_read_mat_tensor(&g, name, F, D, 1, &l->ffn_down, m->err);
    }

    if (rc == 0) {
        rc |= hy4_dfly_read_f32_tensor(&g, "output_norm.weight", D, &m->output_norm, m->err);

        rc |= hy4_dfly_read_f32_tensor(&g, "dfly_fusion_enorm.weight", D, &m->dfly_fusion_enorm, m->err);
        rc |= hy4_dfly_read_f32_tensor(&g, "dfly_fusion_hnorm.weight", D, &m->dfly_fusion_hnorm, m->err);
        rc |= hy4_dfly_read_mat_tensor(&g, "dfly_fusion_eh.weight", 2 * D, D, 1, &m->dfly_fusion_eh, m->err);
        rc |= hy4_dfly_read_f32_tensor(&g, "dfly_fusion_gate.weight", D, &m->dfly_fusion_gate, m->err);

        rc |= hy4_dfly_read_f32_tensor(&g, n_hn, D, &m->dfly_correction_hnorm, m->err);
        rc |= hy4_dfly_read_f32_tensor(&g, n_en, D, &m->dfly_correction_enorm, m->err);
        rc |= hy4_dfly_read_mat_tensor(&g, n_ga, 2 * D, C, 1, &m->dfly_correction_gate, m->err);
        rc |= hy4_dfly_read_mat_tensor(&g, n_up, 2 * D, C, 1, &m->dfly_correction_up, m->err);
        rc |= hy4_dfly_read_mat_tensor(&g, n_dn, C, v2 ? c->lc_rank : D, 1, &m->dfly_correction_down, m->err);
        if (v2) {
            rc |= hy4_dfly_read_f32_tensor(&g, "dfly_fusion_gate1.weight", D, &m->dfly_fusion_gate1, m->err);
            rc |= hy4_dfly_read_f32_tensor(&g, "dfly_fusion_gate2.weight", D, &m->dfly_fusion_gate2, m->err);
            const gguf_tensor *to = gguf_find(&g, n_ou);
            rc |= hy4_dfly_read_mat_tensor(&g, n_ou, c->lc_rank, to ? to->ne[1] : 0, 1, &m->dfly_lc_out, m->err);
            rc |= hy4_dfly_read_f32_tensor(&g, n_sc, c->lc_slots, &m->dfly_lc_scale, m->err);
        }

        rc |= hy4_dfly_read_f32_tensor(&g, "dfly_confidence.weight", c->conf_dim, &m->dfly_confidence, m->err);
        float *conf_b = NULL;
        rc |= hy4_dfly_read_f32_tensor(&g, "dfly_confidence.bias", 1, &conf_b, m->err);
        if (conf_b) {
            m->dfly_confidence_b = conf_b[0];
            free(conf_b);
        }
    }

    gguf_close(&g);

    if (rc != 0) {
        char saved_err[512];
        memcpy(saved_err, m->err, sizeof(saved_err));
        hy4_dfly_free(m);
        memcpy(m->err, saved_err, sizeof(saved_err));
        return -1;
    }

    if (kv_cap > 0 && hy4_dfly_kv_alloc(m, kv_cap) != 0) {
        hy4_dfly_free(m);
        snprintf(m->err, sizeof(m->err), "hy4_dfly: failed to allocate KV cache (%d tokens)", kv_cap);
        return -1;
    }
    return 0;
}

/* ------------------------------------------- fusion / correction / conf ----- */

/* Slot-0 fusion head:
 *   fusion_in    = concat(rms_norm(e0, dfly_fusion_enorm), rms_norm(h_t, dfly_fusion_hnorm))  [E, H]
 *   fusion_delta = dfly_fusion_eh @ fusion_in
 *   out_x0       = e0 + fusion_delta * dfly_fusion_gate  (raw gate vector, no sigmoid) */
static inline int hy4_dfly_fusion_slot0(const Hy4DflyModel *m,
                                        const float *e0, const float *h_t,
                                        float *out_x0, float *out_delta) {
    if (!m || !e0 || !h_t || !out_x0) return -1;
    const int D = m->cfg.n_embd;
    const float eps = m->cfg.norm_rms_eps;

    float *buf = (float *)malloc((size_t)(3 * D) * sizeof(float));
    if (!buf) return -1;
    float *fusion_in = buf;             /* [2*D] */
    float *delta     = buf + 2 * D;     /* [D]   */

    hy4_dfly_rms_norm(fusion_in,     e0,  m->dfly_fusion_enorm, D, eps);
    hy4_dfly_rms_norm(fusion_in + D, h_t, m->dfly_fusion_hnorm, D, eps);

    int rc = hy4_dfly_mat_mul(delta, fusion_in, &m->dfly_fusion_eh, 1, 2 * D, D);
    if (rc == 0) {
        for (int i = 0; i < D; i++) {
            out_x0[i] = e0[i] + delta[i] * m->dfly_fusion_gate[i];
        }
        if (out_delta) memcpy(out_delta, delta, (size_t)D * sizeof(float));
    }
    free(buf);
    return rc;
}

/* Serial correction block (slot j = 1..K):
 *   corr_in    = concat(rms_norm(h, dfly_correction_hnorm), rms_norm(e_prev, dfly_correction_enorm)) [H, E]
 *   corr_delta = dfly_correction_down @ (silu(dfly_correction_gate @ corr_in) * (dfly_correction_up @ corr_in))
 *   out_h_corr = h + corr_delta */
static inline int hy4_dfly_correction_step(const Hy4DflyModel *m,
                                           const float *h, const float *e_prev,
                                           float *out_h_corr) {
    if (!m || !h || !e_prev || !out_h_corr) return -1;
    const int D = m->cfg.n_embd;
    const int C = m->cfg.hidden_correction_length;
    const float eps = m->cfg.norm_rms_eps;

    float *buf = (float *)malloc((size_t)(3 * D + 2 * C) * sizeof(float));
    if (!buf) return -1;
    float *corr_in = buf;                 /* [2*D] */
    float *gate    = corr_in + 2 * D;     /* [C]   */
    float *up      = gate + C;            /* [C]   */
    float *delta   = up + C;              /* [D]   */

    /* Note order: H first, E second (opposite of fusion's [E, H]) */
    hy4_dfly_rms_norm(corr_in,     h,      m->dfly_correction_hnorm, D, eps);
    hy4_dfly_rms_norm(corr_in + D, e_prev, m->dfly_correction_enorm, D, eps);

    int rc = hy4_dfly_mat_mul(gate, corr_in, &m->dfly_correction_gate, 1, 2 * D, C);
    if (rc == 0) rc = hy4_dfly_mat_mul(up, corr_in, &m->dfly_correction_up, 1, 2 * D, C);
    if (rc == 0) {
        for (int i = 0; i < C; i++) gate[i] = hy4_dfly_siluf(gate[i]) * up[i];
        rc = hy4_dfly_mat_mul(delta, gate, &m->dfly_correction_down, 1, C, D);
    }
    if (rc == 0) {
        for (int i = 0; i < D; i++) out_h_corr[i] = h[i] + delta[i];
    }
    free(buf);
    return rc;
}

/* v2's logit correction for one slot: lc = down(silu(gate c) * up c), c = [hnorm(h); enorm(e_prev)],
 * scaled by the slot's scale; logits (the LM head's row of h already in them) += out @ lc; the
 * confidence from [h; lc]. */
static inline int hy4_dfly_logit_correction(const Hy4DflyModel *m, const float *h, const float *e_prev, int slot,
                                            float *logits, float *conf) {
    const int D = m->cfg.n_embd, C = m->cfg.hidden_correction_length, R = m->cfg.lc_rank, V = m->cfg.n_vocab;
    const float eps = m->cfg.norm_rms_eps;
    float *buf = (float *)malloc((size_t)(2 * D + 2 * C + R) * sizeof(float) + (size_t)V * sizeof(float));
    if (!buf) return -1;
    float *cin = buf, *gate = cin + 2 * D, *up = gate + C, *lc = up + C, *lo = lc + R;
    hy4_dfly_rms_norm(cin, h, m->dfly_correction_hnorm, D, eps);
    hy4_dfly_rms_norm(cin + D, e_prev, m->dfly_correction_enorm, D, eps);
    int rc = hy4_dfly_mat_mul(gate, cin, &m->dfly_correction_gate, 1, 2 * D, C);
    if (rc == 0) rc = hy4_dfly_mat_mul(up, cin, &m->dfly_correction_up, 1, 2 * D, C);
    if (rc == 0) {
        for (int i = 0; i < C; i++) gate[i] = hy4_dfly_siluf(gate[i]) * up[i];
        rc = hy4_dfly_mat_mul(lc, gate, &m->dfly_correction_down, 1, C, R);
    }
    if (rc == 0) {
        const float sc = m->dfly_lc_scale[slot < m->cfg.lc_slots ? slot : m->cfg.lc_slots - 1];
        for (int i = 0; i < R; i++) lc[i] *= sc;
        rc = hy4_dfly_mat_mul(lo, lc, &m->dfly_lc_out, 1, R, V);
    }
    if (rc == 0) {
        for (int i = 0; i < V; i++) logits[i] += lo[i];
        if (conf) {
            double acc = (double)m->dfly_confidence_b;
            for (int i = 0; i < D; i++) acc += (double)m->dfly_confidence[i] * (double)h[i];
            if (m->cfg.conf_dim > D) for (int i = 0; i < R; i++) acc += (double)m->dfly_confidence[D + i] * (double)lc[i];
            *conf = hy4_dfly_sigmoidf((float)acc);
        }
    }
    free(buf);
    return rc;
}

/* Confidence head: sigmoid(dot(dfly_confidence, h_corr) + dfly_confidence_b). */
static inline float hy4_dfly_confidence_score(const Hy4DflyModel *m, const float *h_corr) {
    if (!m || !h_corr || !m->dfly_confidence) return 1.0f;
    double acc = (double)m->dfly_confidence_b;
    for (int i = 0; i < m->cfg.n_embd; i++) {
        acc += (double)m->dfly_confidence[i] * (double)h_corr[i];
    }
    return hy4_dfly_sigmoidf((float)acc);
}

/* ------------------------------------------------- DFly2 forward & draft ---- */

/* Exact DFly2 forward & draft loop with optional external target K-storage (tctx).
 * Generates up to k_drafts tokens (if k_drafts <= 0, defaults to HY4_DFLY_K).
 * - target_hidden: [n_embd] target final-normed hidden state at position `pos`
 * - last_tok:      anchor token id at position `pos`
 * - pos:           sequence position of anchor token (drafts predict pos+1 .. pos+k_drafts)
 * - tctx:          NULL to use dfly's internal latent KV cache, or target K-storage per layer
 * - out_draft_ids: output array of length >= k_drafts
 * - out_conf:      optional output array of length >= k_drafts (sigmoid confidence per draft)
 * Returns the number of drafted tokens (0..k_drafts), or -1 on error. */
static inline int hy4_dfly_draft_with_ctx(Hy4DflyModel *dfly,
                                          const float *target_hidden,
                                          int32_t last_tok,
                                          int pos,
                                          int k_drafts,
                                          const Hy4DflyTargetKCtx *tctx,
                                          int32_t *out_draft_ids,
                                          float *out_conf) {
    if (!dfly || !target_hidden || !out_draft_ids || pos < 0) return -1;
    if (!dfly->target_tok_embd.data || !dfly->target_lm_head.data) return -1;
    if (k_drafts <= 0) k_drafts = HY4_DFLY_K;

    const Hy4DflyConfig *c = &dfly->cfg;
    const int D     = c->n_embd;
    const int F     = c->n_ff;
    const int H     = c->n_head;
    const int Rq    = c->n_lora_q;
    const int Rkv   = c->n_lora_kv;
    const int Dr    = c->n_rot;
    const int Dn    = c->n_nope;
    const int Dqk   = c->n_embd_head_k_mla;
    const int Dv    = c->n_embd_head_v_mla;
    const int Krow  = Rkv + Dr;
    const int V     = c->n_vocab;
    const int v2    = c->lc_rank > 0;
    if (v2 && k_drafts > c->lc_slots) k_drafts = c->lc_slots;
    const int W     = c->sample_from_anchor ? k_drafts : k_drafts + 1;   /* v2: the anchor's slot predicts draft 0 */
    const float eps = c->norm_rms_eps;
    const float kq_scale = 1.0f / sqrtf((float)Dqk);

    if (last_tok < 0 || last_tok >= V || c->mask_token_id < 0 || c->mask_token_id >= V) return -1;

    /* Determine max context length across layers for score buffer sizing */
    int max_n_ctx = 0;
    if (tctx) {
        for (int il = 0; il < c->n_layer; il++) {
            if (tctx->n_ctx[il] > max_n_ctx) max_n_ctx = tctx->n_ctx[il];
        }
    } else if (dfly->kv_cache && dfly->kv_cap > 0) {
        max_n_ctx = pos < dfly->kv_len ? pos : dfly->kv_len;
        if (max_n_ctx > dfly->kv_cap) max_n_ctx = dfly->kv_cap;
    }

    /* Allocate working buffers */
    float *x        = (float *)malloc((size_t)W * (size_t)D * sizeof(float));
    float *e0       = (float *)malloc((size_t)D * sizeof(float));
    float *u        = (float *)malloc((size_t)W * (size_t)D * sizeof(float));
    float *qr       = (float *)malloc((size_t)W * (size_t)Rq * sizeof(float));
    float *q_raw    = (float *)malloc((size_t)W * (size_t)(H * Dqk) * sizeof(float));
    float *q_all    = (float *)malloc((size_t)W * (size_t)(H * Krow) * sizeof(float));
    float *k_blk    = (float *)malloc((size_t)W * (size_t)Krow * sizeof(float));
    float *scores   = (float *)malloc((size_t)(max_n_ctx + W) * sizeof(float));
    float *o_lat    = (float *)malloc((size_t)Rkv * sizeof(float));
    float *attn_buf = (float *)malloc((size_t)W * (size_t)(H * Dv) * sizeof(float));
    float *gate_buf = (float *)malloc((size_t)W * (size_t)(H * Dv) * sizeof(float));
    float *proj_buf = (float *)malloc((size_t)W * (size_t)D * sizeof(float));
    float *ffn_g    = (float *)malloc((size_t)W * (size_t)F * sizeof(float));
    float *ffn_u    = (float *)malloc((size_t)W * (size_t)F * sizeof(float));
    float *h_d      = (float *)malloc((size_t)W * (size_t)D * sizeof(float));
    float *e_prev   = (float *)malloc((size_t)D * sizeof(float));
    float *h_corr   = (float *)malloc((size_t)D * sizeof(float));
    float *logits   = (float *)malloc((size_t)(v2 ? W : 1) * (size_t)V * sizeof(float));
    float *delta    = (float *)malloc((size_t)D * sizeof(float));

    int ok = (x && e0 && u && qr && q_raw && q_all && k_blk && scores && o_lat &&
              attn_buf && gate_buf && proj_buf && ffn_g && ffn_u && h_d &&
              e_prev && h_corr && logits && delta);
    int n_drafted = -1;

    if (ok) {
        int rc = 0;
        /* 1. Embed anchor (slot 0) and MASK tokens (slots 1..W-1) */
        rc |= hy4_dfly_mat_get_row(e0, &dfly->target_tok_embd, last_tok, D);
        if (rc == 0) {
            rc |= hy4_dfly_fusion_slot0(dfly, e0, target_hidden, x, delta);
        }
        if (rc == 0 && W > 1) {
            rc |= hy4_dfly_mat_get_row(x + D, &dfly->target_tok_embd, c->mask_token_id, D);
            for (int s = 2; s < W; s++) {
                memcpy(x + (size_t)s * (size_t)D, x + D, (size_t)D * sizeof(float));
            }
        }
        if (rc == 0 && c->fuse012) {   /* v2: the fusion's delta into slots 1 and 2 too, each its own gate */
            for (int s = 1; s < W && s < 3; s++) {
                const float *gt = s == 1 ? dfly->dfly_fusion_gate1 : dfly->dfly_fusion_gate2;
                float *xs = x + (size_t)s * (size_t)D;
                for (int i = 0; i < D; i++) xs[i] += delta[i] * gt[i];
            }
        }

        /* 2. Run DFly2's 5 MLA transformer layers */
        for (int il = 0; il < c->n_layer && rc == 0; il++) {
            const Hy4DflyLayer *l = &dfly->layers[il];

            for (int s = 0; s < W; s++) {
                hy4_dfly_rms_norm(u + (size_t)s * (size_t)D, x + (size_t)s * (size_t)D, l->attn_norm, D, eps);
            }

            /* Query projection: u -> wq_a -> q_a_norm -> wq_b -> split(nope, pe) -> RoPE(pe) -> wk_b(nope) */
            rc |= hy4_dfly_mat_mul(qr, u, &l->wq_a, W, D, Rq);
            if (rc != 0) break;
            for (int s = 0; s < W; s++) {
                hy4_dfly_rms_norm(qr + (size_t)s * (size_t)Rq, qr + (size_t)s * (size_t)Rq, l->attn_q_a_norm, Rq, eps);
            }
            rc |= hy4_dfly_mat_mul(q_raw, qr, &l->wq_b, W, Rq, H * Dqk);
            if (rc != 0) break;

            for (int s = 0; s < W && rc == 0; s++) {
                for (int h = 0; h < H && rc == 0; h++) {
                    float *qh_raw  = q_raw + ((size_t)s * (size_t)H + (size_t)h) * (size_t)Dqk;
                    float *qh_nope = qh_raw;
                    float *qh_pe   = qh_raw + Dn;
                    hy4_dfly_rope_adjacent(qh_pe, Dr, pos + s, c->rope_freq_base);

                    float *qh_all = q_all + ((size_t)s * (size_t)H + (size_t)h) * (size_t)Krow;
                    rc |= hy4_dfly_mat_mul_slice(qh_all, qh_nope, &l->wk_b, h, 1, Dn, Rkv);
                    memcpy(qh_all + Rkv, qh_pe, (size_t)Dr * sizeof(float));
                }
            }
            if (rc != 0) break;

            /* Private block latent KV: u -> wkv_a_mqa -> [rms_norm(c_blk), rope(kp_blk)] */
            rc |= hy4_dfly_mat_mul(k_blk, u, &l->wkv_a_mqa, W, D, Krow);
            if (rc != 0) break;
            for (int s = 0; s < W; s++) {
                float *ks = k_blk + (size_t)s * (size_t)Krow;
                hy4_dfly_rms_norm(ks, ks, l->attn_kv_a_norm, Rkv, eps);
                hy4_dfly_rope_adjacent(ks + Rkv, Dr, pos + s, c->rope_freq_base);
            }

            /* Resolve context K rows for this layer */
            const float *k_ctx = NULL;
            int n_ctx = 0;
            if (tctx) {
                k_ctx = tctx->k_rows[il];
                n_ctx = tctx->n_ctx[il];
            } else if (dfly->kv_cache && dfly->kv_cap > 0) {
                float *layer_kv = dfly->kv_cache + (size_t)il * (size_t)dfly->kv_cap * (size_t)Krow;
                n_ctx = pos < dfly->kv_len ? pos : dfly->kv_len;
                if (n_ctx > dfly->kv_cap) n_ctx = dfly->kv_cap;
                k_ctx = layer_kv;
                /* Persist anchor slot 0 latent K into standalone cache at `pos` */
                if (pos < dfly->kv_cap) {
                    memcpy(layer_kv + (size_t)pos * (size_t)Krow, k_blk, (size_t)Krow * sizeof(float));
                }
            }

            /* Causal MLA attention with unscaled per-head attention sinks */
            for (int s = 0; s < W && rc == 0; s++) {
                const int n_vis = n_ctx + s + 1;
                for (int h = 0; h < H && rc == 0; h++) {
                    const float *qh = q_all + ((size_t)s * (size_t)H + (size_t)h) * (size_t)Krow;
                    float max_s = l->attn_sinks[h];

                    for (int t = 0; t < n_ctx; t++) {
                        const float *kt = k_ctx + (size_t)t * (size_t)Krow;
                        float dot = gq_dot_f32(qh, kt, Krow) * kq_scale;
                        scores[t] = dot;
                        if (dot > max_s) max_s = dot;
                    }
                    for (int t = 0; t <= s; t++) {
                        const float *kt = k_blk + (size_t)t * (size_t)Krow;
                        float dot = gq_dot_f32(qh, kt, Krow) * kq_scale;
                        scores[n_ctx + t] = dot;
                        if (dot > max_s) max_s = dot;
                    }

                    double denom = exp((double)(l->attn_sinks[h] - max_s));
                    for (int t = 0; t < n_vis; t++) {
                        float e = expf(scores[t] - max_s);
                        scores[t] = e;
                        denom += (double)e;
                    }
                    float inv_denom = (float)(1.0 / denom);

                    memset(o_lat, 0, (size_t)Rkv * sizeof(float));
                    for (int t = 0; t < n_ctx; t++) {
                        float p = scores[t] * inv_denom;
                        const float *vt = k_ctx + (size_t)t * (size_t)Krow;
                        for (int d = 0; d < Rkv; d++) o_lat[d] += p * vt[d];
                    }
                    for (int t = 0; t <= s; t++) {
                        float p = scores[n_ctx + t] * inv_denom;
                        const float *vt = k_blk + (size_t)t * (size_t)Krow;
                        for (int d = 0; d < Rkv; d++) o_lat[d] += p * vt[d];
                    }

                    float *oh = attn_buf + ((size_t)s * (size_t)H + (size_t)h) * (size_t)Dv;
                    rc |= hy4_dfly_mat_mul_slice(oh, o_lat, &l->wv_b, h, 1, Rkv, Dv);
                }
            }
            if (rc != 0) break;

            /* Output gate (reads u, sits after v_b, before wo) */
            rc |= hy4_dfly_mat_mul(gate_buf, u, &l->wqkv_gate, W, D, H * Dv);
            if (rc != 0) break;
            for (size_t idx = 0; idx < (size_t)W * (size_t)(H * Dv); idx++) {
                attn_buf[idx] *= hy4_dfly_sigmoidf(gate_buf[idx]);
            }

            rc |= hy4_dfly_mat_mul(proj_buf, attn_buf, &l->wo, W, H * Dv, D);
            if (rc != 0) break;

            /* Post-attention norm + residual 1 */
            for (int s = 0; s < W; s++) {
                float *ps = proj_buf + (size_t)s * (size_t)D;
                float *xs = x        + (size_t)s * (size_t)D;
                hy4_dfly_rms_norm(ps, ps, l->attn_post_norm, D, eps);
                for (int i = 0; i < D; i++) xs[i] += ps[i];
            }

            /* SwiGLU FFN + residual 2 */
            for (int s = 0; s < W; s++) {
                hy4_dfly_rms_norm(u + (size_t)s * (size_t)D, x + (size_t)s * (size_t)D, l->ffn_norm, D, eps);
            }
            rc |= hy4_dfly_mat_mul(ffn_g, u, &l->ffn_gate, W, D, F);
            rc |= hy4_dfly_mat_mul(ffn_u, u, &l->ffn_up,   W, D, F);
            if (rc != 0) break;
            for (size_t idx = 0; idx < (size_t)W * (size_t)F; idx++) {
                ffn_g[idx] = hy4_dfly_siluf(ffn_g[idx]) * ffn_u[idx];
            }
            rc |= hy4_dfly_mat_mul(proj_buf, ffn_g, &l->ffn_down, W, F, D);
            if (rc != 0) break;
            for (size_t idx = 0; idx < (size_t)W * (size_t)D; idx++) {
                x[idx] += proj_buf[idx];
            }
        }

        if (rc == 0 && !tctx && dfly->kv_cache && dfly->kv_cap > 0) {
            if (pos + 1 > dfly->kv_len && pos + 1 <= dfly->kv_cap) {
                dfly->kv_len = pos + 1;
            }
        }

        /* 3. Final output norm */
        if (rc == 0) {
            for (int s = 0; s < W; s++) {
                hy4_dfly_rms_norm(h_d + (size_t)s * (size_t)D, x + (size_t)s * (size_t)D, dfly->output_norm, D, eps);
            }
        }

        /* 4 (v2). The LM head on every slot at once, then each slot's logit correction in turn (it reads the
         * draft before it), the confidence, the argmax */
        if (rc == 0 && v2) {
            memcpy(e_prev, e0, (size_t)D * sizeof(float));
            n_drafted = 0;
            if (hy4_dfly_mat_mul(logits, h_d, &dfly->target_lm_head, W, D, V) != 0) n_drafted = -1;
            for (int j = 0; j < k_drafts && n_drafted >= 0; j++) {
                float *lg = logits + (size_t)j * (size_t)V, conf = 1.0f;
                if (hy4_dfly_logit_correction(dfly, h_d + (size_t)j * (size_t)D, e_prev, j, lg, &conf) != 0) { n_drafted = -1; break; }
                if (out_conf) out_conf[j] = conf;
                if (dfly->conf_threshold > 0.0f && conf < dfly->conf_threshold) break;
                int finite = 1;
                const int32_t tok = hy4_dfly_argmax_f32(lg, V, &finite);
                if (!finite || tok < 0 || tok >= V) break;
                out_draft_ids[n_drafted++] = tok;
                if (j + 1 < k_drafts && hy4_dfly_mat_get_row(e_prev, &dfly->target_tok_embd, tok, D) != 0) { n_drafted = -1; break; }
            }
        }

        /* 4. Serial correction heads j = 1..k_drafts + confidence early-stop + target LM head */
        if (rc == 0 && !v2) {
            memcpy(e_prev, e0, (size_t)D * sizeof(float));
            n_drafted = 0;
            for (int j = 1; j <= k_drafts; j++) {
                const float *hj = h_d + (size_t)j * (size_t)D;
                if (hy4_dfly_correction_step(dfly, hj, e_prev, h_corr) != 0) {
                    n_drafted = -1;
                    break;
                }

                float conf = 1.0f;
                if (c->has_confidence_head && dfly->dfly_confidence) {
                    conf = hy4_dfly_confidence_score(dfly, h_corr);
                }
                if (out_conf) out_conf[j - 1] = conf;

                if (dfly->conf_threshold > 0.0f && conf < dfly->conf_threshold) {
                    break;
                }

                if (hy4_dfly_mat_mul(logits, h_corr, &dfly->target_lm_head, 1, D, V) != 0) {
                    n_drafted = -1;
                    break;
                }

                int finite = 1;
                int32_t tok = hy4_dfly_argmax_f32(logits, V, &finite);
                if (!finite || tok < 0 || tok >= V) {
                    break;
                }

                out_draft_ids[n_drafted++] = tok;

                if (j < k_drafts) {
                    if (hy4_dfly_mat_get_row(e_prev, &dfly->target_tok_embd, tok, D) != 0) {
                        n_drafted = -1;
                        break;
                    }
                }
            }
        }
    }

    free(x); free(e0); free(u); free(qr); free(q_raw); free(q_all);
    free(k_blk); free(scores); free(o_lat); free(attn_buf); free(gate_buf);
    free(proj_buf); free(ffn_g); free(ffn_u); free(h_d);
    free(e_prev); free(h_corr); free(logits); free(delta);
    return n_drafted;
}

/* Convenience wrapper matching the canonical DFly2 draft signature (uses internal KV cache). */
static inline int hy4_dfly_draft(Hy4DflyModel *dfly,
                                 const float *target_hidden,
                                 int32_t last_tok,
                                 int pos,
                                 int k_drafts,
                                 int32_t *out_draft_ids,
                                 float *out_conf) {
    return hy4_dfly_draft_with_ctx(dfly, target_hidden, last_tok, pos, k_drafts,
                                   NULL, out_draft_ids, out_conf);
}

/* ---------------------------------- lossless greedy verify & O(1) rollback -- */

/* Lossless speculative greedy verification.
 *
 * The target model ran a single forward pass on [last_tok, draft_ids[0], ..., draft_ids[k-1]]
 * at positions [pos .. pos+k], yielding (k+1) logit rows in target_logits_rows[0..k][0..vocab-1].
 * Row i predicts the greedy token at position pos + 1 + i.
 *
 * Guarantees 100% bit-exact equivalence to plain autoregressive greedy decoding:
 *   - Finds the first mismatch i in [0, k-1]: sets *n_accepted = i, *bonus_tok = argmax(row i).
 *   - If all k drafts match: sets *n_accepted = k, *bonus_tok = argmax(row k).
 * Returns total committed tokens = (*n_accepted + 1) in [1, k + 1], or -1 on bad args. */
static inline int hy4_dfly_verify(const int32_t *draft_ids,
                                  int k,
                                  const float *target_logits_rows,
                                  int vocab,
                                  int *n_accepted,
                                  int32_t *bonus_tok) {
    if (!target_logits_rows || vocab <= 0 || k < 0 || !n_accepted || !bonus_tok) return -1;
    if (k > 0 && !draft_ids) return -1;

    for (int i = 0; i < k; i++) {
        int32_t target_tok = hy4_dfly_argmax_f32(target_logits_rows + (size_t)i * (size_t)vocab, vocab, NULL);
        if (target_tok != draft_ids[i]) {
            *n_accepted = i;
            *bonus_tok  = target_tok;
            return i + 1;
        }
    }

    *n_accepted = k;
    *bonus_tok  = hy4_dfly_argmax_f32(target_logits_rows + (size_t)k * (size_t)vocab, vocab, NULL);
    return k + 1;
}

/* Compute exact valid KV cache length after verifying at anchor position `pos`
 * with `n_accepted` accepted drafts (positions [0 .. pos + n_accepted] remain valid;
 * rejected draft positions [pos + n_accepted + 1 .. pos + k] are discarded in O(1)). */
static inline int hy4_dfly_verify_kv_len(int pos, int n_accepted) {
    return pos + n_accepted + 1;
}

/* ------------------------------------ target indexer selection normalizer --- */

typedef struct {
    float   score;
    int64_t group;
} Hy4DflyGroupCand;

static inline int hy4_dfly_cmp_cand_score(const void *a, const void *b) {
    const Hy4DflyGroupCand *ca = (const Hy4DflyGroupCand *)a;
    const Hy4DflyGroupCand *cb = (const Hy4DflyGroupCand *)b;
    if (ca->score > cb->score) return -1;
    if (ca->score < cb->score) return  1;
    if (ca->group < cb->group) return -1;
    if (ca->group > cb->group) return  1;
    return 0;
}

static inline int hy4_dfly_cmp_cand_group(const void *a, const void *b) {
    const Hy4DflyGroupCand *ca = (const Hy4DflyGroupCand *)a;
    const Hy4DflyGroupCand *cb = (const Hy4DflyGroupCand *)b;
    return (ca->group > cb->group) - (ca->group < cb->group);
}

/* Normalize compressed DSA indexer (kpool=4) group selection for query position `p`
 * and DFly top-k budget `dfly_top_k` (S, multiple of 4 in [4, 2048]):
 * keeps the S/4 - 1 highest-scoring history groups (ties -> lower group id) sorted
 * by ascending position, plus all members 4*g .. p of p's own group.
 * Writes strictly increasing positions into out_pos (capacity >= S) and returns count, or -1. */
static inline int hy4_dfly_normalize_selection(const int32_t *group_ids,
                                               const float *group_scores,
                                               int n_groups,
                                               int p,
                                               int dfly_top_k,
                                               int32_t *out_pos) {
    const int G = HY4_DFLY_GROUP_SIZE;
    if (dfly_top_k < G || dfly_top_k > HY4_DFLY_MAX_TOP_K || (dfly_top_k % G) != 0 || p < 0 || !out_pos) {
        return -1;
    }
    if (n_groups > 0 && (!group_ids || !group_scores)) return -1;

    const int g = p / G;
    const int H = dfly_top_k / G - 1;

    Hy4DflyGroupCand *hist = NULL;
    int n_hist = 0;
    if (n_groups > 0) {
        hist = (Hy4DflyGroupCand *)malloc((size_t)n_groups * sizeof(Hy4DflyGroupCand));
        if (!hist) return -1;
    }

    for (int i = 0; i < n_groups; i++) {
        float s = group_scores[i];
        if (s == -INFINITY) continue;
        if (!isfinite(s)) { free(hist); return -1; }
        int64_t h = group_ids[i];
        if (h < 0 || (int64_t)G * h + G - 1 > p) { free(hist); return -1; }
        /* Reject duplicates */
        for (int j = 0; j < n_hist; j++) {
            if (hist[j].group == h) { free(hist); return -1; }
        }
        if (h < g) {
            hist[n_hist].score = s;
            hist[n_hist].group = h;
            n_hist++;
        }
    }

    int min_req = H < g ? H : g;
    if (n_hist < min_req) { free(hist); return -1; }

    if (n_hist > H) {
        qsort(hist, (size_t)n_hist, sizeof(Hy4DflyGroupCand), hy4_dfly_cmp_cand_score);
        n_hist = H;
    }
    if (n_hist > 1) {
        qsort(hist, (size_t)n_hist, sizeof(Hy4DflyGroupCand), hy4_dfly_cmp_cand_group);
    }

    int out_n = 0;
    for (int i = 0; i < n_hist; i++) {
        int base = (int)(hist[i].group * G);
        for (int k = 0; k < G; k++) out_pos[out_n++] = base + k;
    }
    for (int pos_i = G * g; pos_i <= p; pos_i++) {
        out_pos[out_n++] = pos_i;
    }

    free(hist);
    return out_n;
}

#endif /* HY4_DFLY_H */
