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
#include "matmul_f32.h"   /* dot_f32_lanes / matmul: y[S,O] = x[S,I] @ W^T, W[O,I] f32 */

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

/* ---- interface (implemented below in V2b) ---------------------------------- */

/* patches: [n_tokens, temporal * 3 * patch * patch], inner layout (temporal, channel, row,
 * col), mean/std already applied by the preprocessor (c/tools/muse_glimmer_image.py).
 * grid_h/grid_w: the patch grid of the single image. out: [n_tokens / (merge*merge),
 * hidden * merge * merge] (the pixel_shuffle / post-merge features). pre_merge (optional):
 * [n_tokens, hidden], the ln_post output in raster order BEFORE the merge -- the fixture
 * records it so a merge-only defect is separable from a block defect. Returns 0 on success,
 * -1 on geometry refusal. The projector MLP (mm.0/mm.1/mm.2) is NOT applied here: the tower
 * ends at the merge; V5 wires the adapter on top. */
static int mg_vision_forward(MgVisionTower *v, const float *patches, int n_tokens,
                             int grid_h, int grid_w, float *out, float *pre_merge);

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

    /* patch embedding: the GGUF ships the two temporal slabs as v.patch_embd.weight and
     * v.patch_embd.weight.1, each [P, P, 3, D] flat with D contiguous (the V2a dump order).
     * V2b interleaves them -- NOT summed -- into the HF Linear layout the forward consumes:
     *   W[d][ t*(3*P*P) + ch*(P*P) + r*P + col ]  =  slab_t[ ((r*P + col)*3 + ch)*D + d ]
     * so patch_embd is [hidden][temporal*3*patch*patch] row-major, j = (temporal, channel,
     * row, col). NOTE the per-slab flat order (r, col, ch, d) is assumed from the V2a dump
     * comment and is verified against the real mmproj GGUF in V5 (the fixture uses the HF
     * safetensors names and fills this layout directly). */
    float *slab0 = NULL, *slab1 = NULL;
    bad |= !mgv_read_f32(v, &g, "v.patch_embd.weight",    D * PD, &slab0);
    bad |= !mgv_read_f32(v, &g, "v.patch_embd.weight.1", D * PD, &slab1);
    if (slab0 && slab1) {
        const int64_t TP = (int64_t)c->temporal * PD;   /* features per patch */
        v->patch_embd = (float *)malloc((size_t)D * TP * sizeof(float));
        if (!v->patch_embd) { bad = 1; }
        else {
            for (int t = 0; t < c->temporal; t++) {
                const float *slab = t ? slab1 : slab0;
                for (int64_t d = 0; d < D; d++)
                    for (int64_t r = 0; r < P; r++)
                        for (int64_t col = 0; col < P; col++)
                            for (int64_t ch = 0; ch < 3; ch++)
                                v->patch_embd[d * TP + (int64_t)t * PD + ch * (PD / 3) + r * P + col] =
                                    slab[((r * P + col) * 3 + ch) * D + d];
            }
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

/* ---- V2b forward ----------------------------------------------------------- */

/* exact (erf) GELU -- config hidden_act = "gelu" (ACT2FN["gelu"], approximate="none").
 * The blocks are NOT tanh-gelu; the qwen38 dual-gelu lesson does not apply here. */
static float mgv_gelu(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));   /* 1/sqrt(2) */
}

/* LayerNorm over `width` rows of `width`, affine w/b, eps -- matches torch nn.LayerNorm
 * (double-precision mean/var, then float affine), the q38v_layernorm shape. */
static void mgv_layernorm(float *out, const float *in, const float *w, const float *b,
                          int rows, int width, float eps)
{
    for (int r = 0; r < rows; r++) {
        const float *x = in + (size_t)r * width;
        float *y = out + (size_t)r * width;
        double mean = 0.0;
        for (int i = 0; i < width; i++) mean += x[i];
        mean /= width;
        double var = 0.0;
        for (int i = 0; i < width; i++) { double d = x[i] - mean; var += d * d; }
        var /= width;
        float inv = (float)(1.0 / sqrt(var + eps));
        for (int i = 0; i < width; i++) y[i] = (float)(x[i] - mean) * inv * w[i] + b[i];
    }
}

/* y[S,O] = x[S,I] @ W^T + b[O], W row-major [O,I]. */
static void mgv_linear(float *y, const float *x, const float *W, const float *b,
                       int S, int I, int O)
{
    matmul(y, x, W, S, I, O);
    if (b)
        for (int s = 0; s < S; s++)
            for (int o = 0; o < O; o++) y[(size_t)s * O + o] += b[o];
}

/* Per-axis bilinear taps into a `side`-length source table for target `index` on an axis of
 * length `size`: align_corners=false (half-pixel centres, src = (index+0.5)*side/size - 0.5)
 * with zeros padding -- out-of-range taps get zero weight (F.grid_sample padding_mode="zeros").
 * This is the Muse Glimmer rule; qwen38's align_corners=true is NOT it. */
static void mgv_taps(int index, int size, int side, int *tap, float *weight)
{
    float src = ((float)index + 0.5f) * (float)side / (float)size - 0.5f;
    float floored = floorf(src);
    for (int t = 0; t < 2; t++) {
        int raw = (int)floored + t;
        tap[t] = raw < 0 ? 0 : (raw > side - 1 ? side - 1 : raw);
        float distance = fabsf(src - floored - (float)t);
        float w = 1.0f - distance;
        if (w < 0.0f) w = 0.0f;
        if (raw < 0 || raw > side - 1) w = 0.0f;   /* zeros padding */
        weight[t] = w;
    }
}

/* Alternating window/full layers, the LAST layer always full (the checkpoint rule and the
 * fixture's layer_types [window_attention, full_attention] at depth 2). Window when the layer
 * index is even and not the final layer. */
static int mgv_is_window(const MgVisionCfg *c, int l)
{
    return (l % 2 == 0) && (l < c->depth - 1);
}

/* One pre-norm ViT block over n tokens already in window order (V2b-1 micro-slice).
 * ln1 -> QKV -> axial-2D RoPE (rotate_half) -> eager attention chunked by cu_seqlens
 * (window boundaries for window layers, per-frame raster for full layers) -> out proj
 * -> residual -> ln2 -> GELU FFN up/down -> residual. x is the in/out residual stream
 * [n, H]; every scratch buffer is caller-owned. */
static void mgv_layer_forward(MgVisionLayer *L, float *x, int n, int H, int nh, int Dh,
                              int inter, float eps, const int *cu, int ncu,
                              const float *cos_t, const float *sin_t,
                              float *tmp, float *q, float *k, float *val,
                              float *att, float *mlp, float *score, float *p)
{
    const float scale = 1.0f / sqrtf((float)Dh);
    mgv_layernorm(tmp, x, L->ln1_w, L->ln1_b, n, H, eps);
    mgv_linear(q, tmp, L->q_w, L->q_b, n, H, H);
    mgv_linear(k, tmp, L->k_w, L->k_b, n, H, H);
    mgv_linear(val, tmp, L->v_w, L->v_b, n, H, H);

    /* rotate_half on q and k, head by head (layout [token][heads][head_dim]). */
    for (int j = 0; j < n; j++) {
        const float *ct = cos_t + (size_t)j * Dh, *st = sin_t + (size_t)j * Dh;
        for (int h = 0; h < nh; h++) {
            float *qp = q + (size_t)j * H + (size_t)h * Dh;
            float *kp = k + (size_t)j * H + (size_t)h * Dh;
            for (int d = 0; d < Dh / 2; d++) {
                float a = qp[d], b = qp[d + Dh / 2];
                qp[d]           = a * ct[d]           - b * st[d];
                qp[d + Dh / 2]  = b * ct[d + Dh / 2] + a * st[d + Dh / 2];
                a = kp[d]; b = kp[d + Dh / 2];
                kp[d]           = a * ct[d]           - b * st[d];
                kp[d + Dh / 2]  = b * ct[d + Dh / 2] + a * st[d + Dh / 2];
            }
        }
    }

    /* eager attention, chunked by the layer's cu_seqlens (window layers use the window
     * boundaries, full layers the per-frame raster boundaries). */
    memset(att, 0, (size_t)n * H * sizeof(float));
    for (int ci = 0; ci < ncu; ci++) {
        int s0 = cu[ci], s1 = cu[ci + 1];
        for (int h = 0; h < nh; h++) {
            for (int i = s0; i < s1; i++) {
                const float *qi = q + (size_t)i * H + (size_t)h * Dh;
                float maxs = -1e30f, sum = 0.0f;
                for (int j = s0; j < s1; j++) {
                    const float *kj = k + (size_t)j * H + (size_t)h * Dh;
                    float s = 0.0f;
                    for (int d = 0; d < Dh; d++) s += qi[d] * kj[d];
                    s *= scale;
                    score[j - s0] = s;
                    if (s > maxs) maxs = s;
                }
                for (int j = s0; j < s1; j++) { float e = expf(score[j - s0] - maxs); p[j - s0] = e; sum += e; }
                float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float *oi = att + (size_t)i * H + (size_t)h * Dh;
                for (int d = 0; d < Dh; d++) oi[d] = 0.0f;
                for (int j = s0; j < s1; j++) {
                    float pj = p[j - s0] * inv;
                    const float *vj = val + (size_t)j * H + (size_t)h * Dh;
                    for (int d = 0; d < Dh; d++) oi[d] += pj * vj[d];
                }
            }
        }
    }
    mgv_linear(tmp, att, L->out_w, L->out_b, n, H, H);
    for (int i = 0; i < n * H; i++) x[i] += tmp[i];

    mgv_layernorm(tmp, x, L->ln2_w, L->ln2_b, n, H, eps);
    mgv_linear(mlp, tmp, L->ffn_up_w, L->ffn_up_b, n, H, inter);
    for (int i = 0; i < n * inter; i++) mlp[i] = mgv_gelu(mlp[i]);
    mgv_linear(tmp, mlp, L->ffn_down_w, L->ffn_down_b, n, inter, H);
    for (int i = 0; i < n * H; i++) x[i] += tmp[i];
}

static int mg_vision_forward(MgVisionTower *v, const float *patches, int n_tokens,
                             int grid_h, int grid_w, float *out, float *pre_merge)
{
    if (!v || !patches || !out || grid_h <= 0 || grid_w <= 0) return -1;
    const MgVisionCfg *c = &v->cfg;
    const int H = c->hidden, nh = c->heads, Dh = c->head_dim;
    const int merge = c->merge, unit = merge * merge;
    const int P = c->patch, T = c->temporal;
    const int npos = c->pos_side * c->pos_side;
    const int64_t feat = (int64_t)T * 3 * P * P;          /* features per patch */
    if (n_tokens <= 0 || grid_h % merge || grid_w % merge) return -1;
    const int hw = grid_h * grid_w;
    if (n_tokens % hw) return -1;
    const int frames = n_tokens / hw;
    const int n = n_tokens;

    int *window_index = NULL, *reverse = NULL, *cu_full = NULL, *cu_win = NULL;
    float *x = NULL, *xw = NULL, *xr = NULL, *tmp = NULL, *q = NULL, *k = NULL, *val = NULL;
    float *att = NULL, *mlp = NULL, *cos_t = NULL, *sin_t = NULL, *score = NULL, *p = NULL;
    int rc = -1;

    window_index = (int *)malloc((size_t)n * sizeof(int));
    reverse      = (int *)malloc((size_t)n * sizeof(int));
    cu_full      = (int *)malloc((size_t)(frames + 1) * sizeof(int));
    cu_win       = (int *)malloc((size_t)(n + 2) * sizeof(int));
    x            = (float *)calloc((size_t)n * H, sizeof(float));
    xw           = (float *)calloc((size_t)n * H, sizeof(float));
    xr           = (float *)calloc((size_t)n * H, sizeof(float));
    tmp          = (float *)calloc((size_t)n * H, sizeof(float));
    q            = (float *)calloc((size_t)n * H, sizeof(float));
    k            = (float *)calloc((size_t)n * H, sizeof(float));
    val          = (float *)calloc((size_t)n * H, sizeof(float));
    att          = (float *)calloc((size_t)n * H, sizeof(float));
    mlp          = (float *)calloc((size_t)n * c->inter, sizeof(float));
    cos_t        = (float *)calloc((size_t)n * Dh, sizeof(float));
    sin_t        = (float *)calloc((size_t)n * Dh, sizeof(float));
    score        = (float *)malloc((size_t)n * sizeof(float));
    p            = (float *)malloc((size_t)n * sizeof(float));
    if (!window_index || !reverse || !cu_full || !cu_win || !x || !xw || !xr || !tmp ||
        !q || !k || !val || !att || !mlp || !cos_t || !sin_t || !score || !p) goto done;

    /* 1. patch embedding: y[n,H] = patches[n,feat] @ patch_embd[H,feat]^T. */
    mgv_linear(x, patches, v->patch_embd, NULL, n, (int)feat, H);

    /* 2. learned position embeddings, raster order, align_corners=false + zeros padding.
     *    pos_embd is [hidden][npos] row-major (GGUF v.position_embd.weight layout). */
    for (int i = 0; i < n; i++) {
        int rem = i % hw;
        int row = rem / grid_w, col = rem % grid_w;
        int ht[2], wt[2]; float hwg[2], wg[2];
        mgv_taps(row, grid_h, c->pos_side, ht, hwg);
        mgv_taps(col, grid_w, c->pos_side, wt, wg);
        float *dst = x + (size_t)i * H;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                float wgt = hwg[a] * wg[b];
                if (wgt == 0.0f) continue;
                int tbl = ht[a] * c->pos_side + wt[b];
                for (int d = 0; d < H; d++) dst[d] += wgt * v->pos_embd[(size_t)d * npos + tbl];
            }
    }

    /* 3. ln_pre, then reorder into window order (hidden = hidden[window_index]). */
    mgv_layernorm(tmp, x, v->pre_ln_w, v->pre_ln_b, n, H, c->eps);

    /* 4. window index + cu_window_seqlens (get_vision_window_index, spatial_merge_size=1).
     *    vit_merger_window_size = window_size // 1 // patch = pos_side. Windows ordered
     *    (wh, ww), within a window (i, j) row-major; empty windows contribute zero length. */
    const int win_side = c->pos_side;
    int nwin = 0, wi = 0;
    cu_win[0] = 0;
    for (int f = 0; f < frames; f++) {
        int pad_h = win_side - grid_h % win_side;
        int pad_w = win_side - grid_w % win_side;
        int nwh = (grid_h + pad_h) / win_side;
        int nww = (grid_w + pad_w) / win_side;
        for (int wh = 0; wh < nwh; wh++)
            for (int ww = 0; ww < nww; ww++) {
                int count = 0;
                for (int i = 0; i < win_side; i++)
                    for (int j = 0; j < win_side; j++) {
                        int r = wh * win_side + i, col = ww * win_side + j;
                        if (r < grid_h && col < grid_w) {
                            window_index[wi++] = f * hw + r * grid_w + col;
                            count++;
                        }
                    }
                cu_win[nwin + 1] = cu_win[nwin] + count;
                nwin++;
            }
    }
    /* unique_consecutive on cu_window_seqlens (drops empty-window duplicates). */
    int ncuw = 0;
    cu_win[0] = 0; ncuw = 1;
    for (int i = 1; i <= nwin; i++)
        if (cu_win[i] != cu_win[ncuw - 1]) cu_win[ncuw++] = cu_win[i];
    /* full-attention cu_seqlens: one segment of hw per frame (raster order). */
    for (int f = 0; f <= frames; f++) cu_full[f] = f * hw;

    for (int j = 0; j < n; j++) memcpy(xw + (size_t)j * H, tmp + (size_t)window_index[j] * H, (size_t)H * sizeof(float));

    /* 5. axial 2D RoPE. position_ids (after flip(-1)+1) = (col+1, row+1); spatial_dim = Dh/2,
     *    sf = Dh/4 freqs; cos/sin = cat([A, A]) with A = [w-freqs, h-freqs] of length Dh/2. */
    {
        const int spatial_dim = Dh / 2, sf = spatial_dim / 2;
        for (int j = 0; j < n; j++) {
            int tok = window_index[j];
            int rem = tok % hw;
            int row = rem / grid_w, col = rem % grid_w;
            float pos0 = (float)(col + 1), pos1 = (float)(row + 1);
            float *ct = cos_t + (size_t)j * Dh, *st = sin_t + (size_t)j * Dh;
            for (int f = 0; f < sf; f++) {
                float inv = 1.0f / powf(c->rope_theta, (float)(2 * f) / (float)spatial_dim);
                ct[f]      = cosf(pos0 * inv);  st[f]      = sinf(pos0 * inv);
                ct[sf + f] = cosf(pos1 * inv);  st[sf + f] = sinf(pos1 * inv);   /* A = [pos0|pos1], torch flatten order */
            }
            for (int m = 0; m < spatial_dim; m++) {   /* cat([A, A]) over the head dim */
                ct[Dh / 2 + m] = ct[m];
                st[Dh / 2 + m] = st[m];
            }
        }
    }

    /* 6. the blocks (window order): one mgv_layer_forward per layer. */
    for (int l = 0; l < c->depth; l++) {
        const int *cu = mgv_is_window(c, l) ? cu_win : cu_full;
        const int ncu = mgv_is_window(c, l) ? ncuw : frames;
        mgv_layer_forward(&v->layers[l], xw, n, H, nh, Dh, c->inter, c->eps, cu, ncu,
                          cos_t, sin_t, tmp, q, k, val, att, mlp, score, p);
    }

    /* 7. reverse the window order, ln_post, pixel_shuffle merge. */
    for (int j = 0; j < n; j++) reverse[window_index[j]] = j;
    for (int j = 0; j < n; j++) memcpy(xr + (size_t)j * H, xw + (size_t)reverse[j] * H, (size_t)H * sizeof(float));
    mgv_layernorm(tmp, xr, v->post_ln_w, v->post_ln_b, n, H, c->eps);
    if (pre_merge) memcpy(pre_merge, tmp, (size_t)n * H * sizeof(float));

    /* pixel_shuffle: gather index view(gh/m, m, gw/m, m).permute(0,2,1,3), then
     * view(-1, m*m, H).permute(0, 2, 1) -- the output layout is CHANNEL-MAJOR:
     * out[m, d*unit + s] = pre[gather[s], d], NOT out[m, s*H + d]. The gather
     * index (br, bc) outer, (sr, sc) inner is correct; the fold order was not. */
    const int mh = grid_h / merge, mw = grid_w / merge;
    for (int f = 0; f < frames; f++)
        for (int br = 0; br < mh; br++)
            for (int bc = 0; bc < mw; bc++) {
                int m = f * mh * mw + br * mw + bc;
                float *o = out + (size_t)m * H * unit;
                for (int sr = 0; sr < merge; sr++)
                    for (int sc = 0; sc < merge; sc++) {
                        int s = sr * merge + sc;
                        int src = f * hw + (br * merge + sr) * grid_w + (bc * merge + sc);
                        const float *srcp = tmp + (size_t)src * H;
                        for (int d = 0; d < H; d++) o[(size_t)d * unit + s] = srcp[d];
                    }
            }
    rc = 0;
done:
    free(window_index); free(reverse); free(cu_full); free(cu_win);
    free(x); free(xw); free(xr); free(tmp); free(q); free(k); free(val);
    free(att); free(mlp); free(cos_t); free(sin_t); free(score); free(p);
    return rc;
}

#endif /* MUSE_GLIMMER_VISION_H */