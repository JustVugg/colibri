/* muse_glimmer_vision.h -- Muse Glimmer 1.5 vision tower (V2a: config + mmproj loader only).
 *
 * Ground truth: mmproj-Muse-Glimmer-1.5-30B-{BF16,Q8_0,Q4_K_M}.gguf header dump
 * (general.architecture = clip, general.type = mmproj, projector_type = muse-glimmer-1.5)
 * and the HF MuseGlimmer vision config cached in sprint:colibri-muse-glimmer:raw:muse_glimmer_specs.
 *
 *   Encoder (50-layer ViT, hidden 1536, heads 16, inter 8960, patch 14, temporal 2):
 *     1. Patch embedding: Conv3d(3 -> 1536, k = stride, temporal slabs pt = 2) -- the GGUF
 *        ships the two temporal slabs as v.patch_embd.weight and v.patch_embd.weight.1
 *        (each [14, 14, 3, 1536]); the forward sums them into one conv2d weight.
 *     2. Learned 2D position embeddings: v.position_embd.weight [1536, 1024] = 32x32 grid,
 *        bilinearly resampled (align_corners = true, block-major token order), use_ij_pos_encoding.
 *     3. 2D RoPE, theta 10000 (rope_theta from the HF config; the mmproj KV has no rope key).
 *     4. 50 pre-norm blocks, GELU (config hidden_act = gelu -- NOT SwiGLU in the blocks):
 *          ln1 -> attn_q/k/v/out (+bias) -> residual
 *          ln2 -> ffn_up (+bias) -> GELU -> ffn_down (+bias) -> residual
 *        eps = clip.vision.attention.layer_norm_epsilon (1e-5).
 *     5. Post-LayerNorm v.post_ln (weight + bias).
 *
 *   Projector (3-layer MLP, gelu, out_hidden 6144):
 *     mm.0.weight [6144, 4096] (vision_adapter.fc1), mm.1.weight [4096, 4096]
 *     (vision_adapter.fc2), mm.2.weight [4096, 6656] (vision_projection -> text hidden).
 *     NOTE the GGUF stores the MLP transposed relative to the usual [out, in] convention:
 *     mm.0 is [out_hidden, proj_hidden] but mm.1/mm.2 read [in, out] on their first axis
 *     (mm.2 is [proj_hidden, text_hidden]); the V2b forward must honour the dumped shapes.
 *
 *   Special tokens (text side, V5): image_token_id 200092 (<|patch|> placeholder),
 *   video_token_id 200091 (video OUT of MVP scope).
 *
 * This slice (V2a) carries ONLY the config struct, the bounds-checked mmproj GGUF loader
 * and the interface stubs. The forward-pass math lands in V2b (mg_vision_forward is a
 * declaration here, never a definition -- a definition without a body would not link).
 *
 * Standalone-compilable: cc -fsyntax-only -I. -x c muse_glimmer_vision.h
 */
#ifndef MUSE_GLIMMER_VISION_H
#define MUSE_GLIMMER_VISION_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"

/* ---- config ---------------------------------------------------------------- */

typedef struct {
    int depth;          /* 50 blocks (clip.vision.block_count) */
    int hidden;         /* 1536 (clip.vision.embedding_length) */
    int heads;          /* 16 (clip.vision.attention.head_count) */
    int head_dim;       /* hidden / heads = 96 */
    int inter;          /* 8960 (clip.vision.feed_forward_length) */
    int patch;          /* 14 (clip.vision.patch_size) */
    int temporal;       /* 2 temporal slabs summed into the conv weight */
    int merge;          /* 2 (clip.vision.spatial_merge_size) */
    int pos_side;       /* 32: learned pos_emb is a 32x32 grid (1024 rows) */
    int out_hidden;     /* 6144 (mm.0 output rows) */
    int proj_hidden;    /* 4096 (mm.1 / mm.2 inner dim) */
    int text_hidden;    /* 6656 (mm.2 output rows = text embedding_length) */
    float eps;          /* clip.vision.attention.layer_norm_epsilon */
    float rope_theta;   /* 10000 (HF config; no mmproj KV key) */
    float mean[3];      /* clip.vision.image_mean */
    float std[3];       /* clip.vision.image_std */
} MgVisionCfg;

/* One pre-norm block. Every tensor is F32 or BF16 in the mmproj; the loader
 * dequantises to f32 via gguf_read_f32, so the forward only ever sees float. */
typedef struct {
    float *ln1_w, *ln1_b;
    float *ln2_w, *ln2_b;
    float *q_w, *q_b;
    float *k_w, *k_b;
    float *v_w, *v_b;
    float *out_w, *out_b;
    float *ffn_up_w, *ffn_up_b;
    float *ffn_down_w, *ffn_down_b;
} MgVisionLayer;

/* The whole tower + projector. owns_weights tracks every buffer malloc'd by the
 * loader so mg_vision_free can release them in one pass. */
typedef struct {
    MgVisionCfg cfg;
    MgVisionLayer *layers;      /* cfg.depth entries */
    float *pre_ln_w, *pre_ln_b; /* v.pre_ln */
    float *post_ln_w, *post_ln_b; /* v.post_ln */
    float *patch_embd;          /* [patch, patch, 3, hidden]: temporal slabs summed */
    float *pos_embd;            /* [hidden, pos_side * pos_side] */
    float *mm0_w, *mm1_w, *mm2_w; /* projector MLP, shapes as dumped above */
    int owns_weights;           /* 1 once the loader has malloc'd anything */
    int bad_shape;              /* 1 if a tensor's element count disagreed with the config */
    float **owned;              /* every malloc'd buffer, for mg_vision_free */
    int n_owned, cap_owned;
} MgVisionTower;

/* ---- interface stubs (implemented in V2b) ---------------------------------- */

/* patches: [n_tokens, 3 * temporal * patch * patch] block-major, mean/std already applied
 * by the preprocessor (c/tools/muse_glimmer_image.py). out: [n_tokens / (merge*merge),
 * out_hidden]. Returns 0 on success, -1 on geometry refusal. NOT DEFINED IN V2a. */
static int mg_vision_forward(MgVisionTower *v, const float *patches, int n_tokens, float *out);

/* ---- loader ---------------------------------------------------------------- */

static void mg_vision_free(MgVisionTower *v) {
    if (!v) return;
    if (v->owns_weights) {
        for (int i = 0; i < v->n_owned; i++) free(v->owned[i]);
        free(v->owned);
        free(v->layers);
    }
    memset(v, 0, sizeof *v);
}

/* One f32 tensor of exactly `want` elements, bounds-checked mg-style: a missing name,
 * a wrong element count or a failed read refuses the whole load (v->bad_shape) rather
 * than reading past the tensor. Buffers are tracked for mg_vision_free. */
static const float *mgv_read_f32(MgVisionTower *v, const gguf_ctx *g,
                                 const char *name, int64_t want, float **dst) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) { fprintf(stderr, "[mg-vision] mmproj: missing %s\n", name); v->bad_shape = 1; return NULL; }
    int64_t numel = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (numel != want) {
        fprintf(stderr, "[mg-vision] mmproj tensor %s has %lld elements, config gives %lld\n",
                name, (long long)numel, (long long)want);
        v->bad_shape = 1; return NULL;
    }
    if (numel <= 0) { v->bad_shape = 1; return NULL; }
    float *buf = (float *)malloc((size_t)numel * sizeof(float));
    if (!buf) { fprintf(stderr, "[mg-vision] mmproj %s: out of memory\n", name); return NULL; }
    if (gguf_read_f32(g, t, buf) != 0) {
        fprintf(stderr, "[mg-vision] mmproj %s: read failed\n", name);
        free(buf); return NULL;
    }
    if (v->n_owned >= v->cap_owned) {
        int cap = v->cap_owned ? v->cap_owned * 2 : 64;
        float **np = (float **)realloc(v->owned, (size_t)cap * sizeof(float *));
        if (!np) { free(buf); return NULL; }
        v->owned = np; v->cap_owned = cap;
    }
    v->owned[v->n_owned++] = buf;
    *dst = buf;
    return buf;
}

/* A 2-D matrix of exactly [rows x cols], shape-checked against the dumped dims. */
static const float *mgv_read_mat(MgVisionTower *v, const gguf_ctx *g,
                                 const char *name, int64_t rows, int64_t cols, float **dst) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) { fprintf(stderr, "[mg-vision] mmproj: missing %s\n", name); v->bad_shape = 1; return NULL; }
    if (t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1) {
        fprintf(stderr, "[mg-vision] mmproj %s: [%lld x %lld], [%lld x %lld] expected\n",
                name, (long long)t->ne[1], (long long)t->ne[0], (long long)rows, (long long)cols);
        v->bad_shape = 1; return NULL;
    }
    return mgv_read_f32(v, g, name, rows * cols, dst);
}

/* Load the tower of the mmproj GGUF at path. The KV geometry is read from the file
 * (clip.vision.* keys) and cross-checked against the Muse Glimmer 1.5 shape; a file
 * that is not this tower is refused. Returns 0 on success, -1 on any refusal. */
static int mg_vision_load(MgVisionTower *v, const char *path) {
    if (!v || !path) return -1;
    memset(v, 0, sizeof *v);
    v->owns_weights = 1;

    gguf_ctx g;
    if (gguf_open(&g, path)) { fprintf(stderr, "[mg-vision] %s: cannot open\n", path); return -1; }

    /* geometry from the mmproj KV, with the Muse Glimmer 1.5 defaults */
    v->cfg.depth      = (int)gguf_get_int(&g, "clip.vision.block_count", 50);
    v->cfg.hidden     = (int)gguf_get_int(&g, "clip.vision.embedding_length", 1536);
    v->cfg.heads      = (int)gguf_get_int(&g, "clip.vision.attention.head_count", 16);
    v->cfg.inter      = (int)gguf_get_int(&g, "clip.vision.feed_forward_length", 8960);
    v->cfg.patch      = (int)gguf_get_int(&g, "clip.vision.patch_size", 14);
    v->cfg.merge      = (int)gguf_get_int(&g, "clip.vision.spatial_merge_size", 2);
    v->cfg.eps        = (float)gguf_get_float(&g, "clip.vision.attention.layer_norm_epsilon", 1e-5);
    v->cfg.temporal   = 2;      /* patch_temporal: two slabs, summed below */
    v->cfg.pos_side   = 32;     /* pos_emb 32x32 (HF config; no mmproj KV key) */
    v->cfg.out_hidden = 6144;   /* mm.0 rows (HF out_hidden_size) */
    v->cfg.proj_hidden = 4096;  /* mm.1 inner dim (HF projector_hidden_size) */
    v->cfg.text_hidden = (int)gguf_get_int(&g, "clip.vision.projection_dim", 6656);
    v->cfg.rope_theta = 10000.0f; /* HF config rope_theta; the mmproj KV carries none */
    v->cfg.mean[0] = v->cfg.mean[1] = v->cfg.mean[2] = 0.5f;
    v->cfg.std[0]  = v->cfg.std[1]  = v->cfg.std[2]  = 0.5f;
    v->cfg.head_dim = v->cfg.heads > 0 ? v->cfg.hidden / v->cfg.heads : 0;

    if (v->cfg.depth < 1 || v->cfg.hidden < 8 || v->cfg.heads < 1 ||
        v->cfg.hidden % v->cfg.heads || v->cfg.inter < 1 || v->cfg.patch < 1 ||
        v->cfg.merge < 1 || v->cfg.out_hidden < 1 || v->cfg.proj_hidden < 1) {
        fprintf(stderr, "[mg-vision] %s: not a Muse Glimmer tower this engine reads\n", path);
        gguf_close(&g); return -1;
    }

    const MgVisionCfg *c = &v->cfg;
    const int64_t D = c->hidden, F = c->inter, P = c->patch;
    const int64_t PD = 3 * P * P;                 /* one temporal slab, flattened */
    int bad = 0;

    bad |= !mgv_read_f32(v, &g, "v.pre_ln.weight", D, &v->pre_ln_w);
    bad |= !mgv_read_f32(v, &g, "v.pre_ln.bias",   D, &v->pre_ln_b);
    bad |= !mgv_read_f32(v, &g, "v.post_ln.weight", D, &v->post_ln_w);
    bad |= !mgv_read_f32(v, &g, "v.post_ln.bias",   D, &v->post_ln_b);

    /* patch embedding: two temporal slabs [P, P, 3, D], summed into one conv2d weight */
    float *slab0 = NULL, *slab1 = NULL;
    bad |= !mgv_read_f32(v, &g, "v.patch_embd.weight",    D * PD, &slab0);
    bad |= !mgv_read_f32(v, &g, "v.patch_embd.weight.1", D * PD, &slab1);
    if (slab0 && slab1) {
        v->patch_embd = (float *)malloc((size_t)D * PD * sizeof(float));
        if (!v->patch_embd) { bad = 1; }
        else {
            for (int64_t i = 0; i < D * PD; i++) v->patch_embd[i] = slab0[i] + slab1[i];
            if (v->n_owned >= v->cap_owned) {
                int cap = v->cap_owned ? v->cap_owned * 2 : 64;
                float **np = (float **)realloc(v->owned, (size_t)cap * sizeof(float *));
                if (!np) { free(v->patch_embd); v->patch_embd = NULL; bad = 1; }
                else { v->owned = np; v->cap_owned = cap; v->owned[v->n_owned++] = v->patch_embd; }
            }
        }
    } else bad = 1;

    /* learned position embeddings [D, pos_side * pos_side] */
    bad |= !mgv_read_mat(v, &g, "v.position_embd.weight", D, (int64_t)c->pos_side * c->pos_side,
                         &v->pos_embd);

    /* projector MLP, shapes exactly as dumped (see header comment on the transpose) */
    bad |= !mgv_read_mat(v, &g, "mm.0.weight", c->out_hidden,  c->proj_hidden, &v->mm0_w);
    bad |= !mgv_read_mat(v, &g, "mm.1.weight", c->proj_hidden, c->proj_hidden, &v->mm1_w);
    bad |= !mgv_read_mat(v, &g, "mm.2.weight", c->text_hidden, c->proj_hidden, &v->mm2_w);

    /* 50 blocks */
    v->layers = (MgVisionLayer *)calloc((size_t)c->depth, sizeof *v->layers);
    if (!v->layers) { bad = 1; }
    for (int l = 0; !bad && v->layers && l < c->depth; l++) {
        MgVisionLayer *L = &v->layers[l];
        char nm[96];
        #define MGV(suf) (snprintf(nm, sizeof nm, "v.blk.%d.%s", l, suf), nm)
        bad |= !mgv_read_f32(v, &g, MGV("ln1.weight"),      D, &L->ln1_w);
        bad |= !mgv_read_f32(v, &g, MGV("ln1.bias"),        D, &L->ln1_b);
        bad |= !mgv_read_f32(v, &g, MGV("ln2.weight"),      D, &L->ln2_w);
        bad |= !mgv_read_f32(v, &g, MGV("ln2.bias"),        D, &L->ln2_b);
        bad |= !mgv_read_mat(v, &g, MGV("attn_q.weight"), D, D, &L->q_w);
        bad |= !mgv_read_f32(v, &g, MGV("attn_q.bias"),   D, &L->q_b);
        bad |= !mgv_read_mat(v, &g, MGV("attn_k.weight"), D, D, &L->k_w);
        bad |= !mgv_read_f32(v, &g, MGV("attn_k.bias"),   D, &L->k_b);
        bad |= !mgv_read_mat(v, &g, MGV("attn_v.weight"), D, D, &L->v_w);
        bad |= !mgv_read_f32(v, &g, MGV("attn_v.bias"),   D, &L->v_b);
        bad |= !mgv_read_mat(v, &g, MGV("attn_out.weight"), D, D, &L->out_w);
        bad |= !mgv_read_f32(v, &g, MGV("attn_out.bias"),   D, &L->out_b);
        bad |= !mgv_read_mat(v, &g, MGV("ffn_up.weight"),   F, D, &L->ffn_up_w);
        bad |= !mgv_read_f32(v, &g, MGV("ffn_up.bias"),     F, &L->ffn_up_b);
        bad |= !mgv_read_mat(v, &g, MGV("ffn_down.weight"), D, F, &L->ffn_down_w);
        bad |= !mgv_read_f32(v, &g, MGV("ffn_down.bias"),   D, &L->ffn_down_b);
        #undef MGV
    }

    gguf_close(&g);
    if (bad || v->bad_shape) {
        fprintf(stderr, "[mg-vision] %s: load refused\n", path);
        mg_vision_free(v);
        return -1;
    }
    return 0;
}

#endif /* MUSE_GLIMMER_VISION_H */