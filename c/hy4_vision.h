/* hy4_vision.h -- Hy4-Flash Vision Tower (SigLIP2-shaped ViT + rmsnorm_mlp_adapter 2x2 merger).
 *
 * Ground-truth specification from tencent/Hy4-Flash config.json and Tencent's reference
 * vision tower (transformers' hy_v4_flash):
 *
 *   Encoder (SigLIP2-shaped ViT, 27 blocks, hidden=1152, heads=16, inter=4304, patch=16):
 *     1. Patch embedding: Conv2d(3 -> 1152, k=16, s=16) + bias.
 *     2. Learned 2D position embeddings: 128x128 grid (max_image_size / patch_size),
 *        bilinearly resampled to (ph, pw) using HunyuanVL scale factor
 *        sf = (target + 0.1) / grid_size (align_corners=false).
 *     3. Optional 2D RoPE (disabled by default in the reference;
 *        supported when cfg.use_rope_2d != 0 with rope_2d_theta=10000, rope_2d_percent=1.0).
 *     4. Pre-norm Transformer blocks:
 *          LayerNorm(eps=1e-5) -> Biased Multi-Head Bidirectional Self-Attention -> Residual
 *          LayerNorm(eps=1e-5) -> FC1 + GELU(tanh) + FC2                         -> Residual
 *     5. Optional ViT post-LayerNorm (applied if post_ln_w != NULL).
 *
 *   Projector (rmsnorm_mlp_adapter, spatial_merge_size=2, out_hidden=3072):
 *     1. Pre-RMSNorm(eps=1e-5) over each patch token [ph*pw, 1152].
 *     2. 2x2 Spatial Merger: Conv2d(1152 -> 4608, k=2, s=2) + bias.
 *     3. Exact GELU (erf) -- nn.GELU(), distinct from encoder tanh GELU.
 *     4. 1x1 Projection: Conv2d(4608 -> 3072, k=1, s=1) + bias.
 *     5. Optional per-row learned image_newline embedding appended along W:
 *        - append_newline=0 -> (H/patch/2) * (W/patch/2) tokens
 *        - append_newline=1 -> (H/patch/2) * ((W/patch/2) + 1) tokens
 *
 * Special token IDs (config.json):
 *   image_start_token_id   = 120118
 *   image_end_token_id     = 120119
 *   image_token_id         = 120120
 *   image_newline_token_id = 120121
 */
#ifndef HY4_VISION_H
#define HY4_VISION_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "gguf.h"
#include "matmul_f32.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#define HY4_IMAGE_START_TOKEN_ID   120118
#define HY4_IMAGE_END_TOKEN_ID     120119
#define HY4_IMAGE_TOKEN_ID         120120
#define HY4_IMAGE_NEWLINE_TOKEN_ID 120121

typedef struct {
    int depth;              /* 27 */
    int hidden;             /* 1152 */
    int heads;              /* 16 */
    int head_dim;           /* 72 (hidden / heads) */
    int inter;              /* 4304 */
    int patch_size;         /* 16 */
    int in_channels;        /* 3 */
    int merge_size;         /* 2 (spatial_merge_size) */
    int proj_inter;         /* 4608 (hidden * merge_size * merge_size) */
    int out_hidden;         /* 3072 (text_hidden_size) */
    int pos_grid_size;      /* 128 (max_image_size / patch_size) */
    float eps;              /* 1e-5f */
    int use_rope_2d;        /* 0: official hy-v4-flash (no RoPE); 1: 2D RoPE on Q/K */
    float rope_2d_theta;    /* 10000.0f */
    float rope_2d_percent;  /* 1.0f */
    int append_newline;     /* 1: append learned image_newline per row; 0: pure merged tokens */
    int image_start_token_id;
    int image_end_token_id;
    int image_token_id;
    int image_newline_token_id;
} Hy4VisionCfg;

typedef struct {
    const float *ln1_w, *ln1_b;         /* [hidden] */
    const float *qkv_w, *qkv_b;         /* optional fused [3*hidden, hidden], [3*hidden] */
    const float *q_w, *q_b;             /* separate [hidden, hidden], [hidden] */
    const float *k_w, *k_b;             /* separate [hidden, hidden], [hidden] */
    const float *v_w, *v_b;             /* separate [hidden, hidden], [hidden] */
    const float *out_w, *out_b;         /* [hidden, hidden], [hidden] */
    const float *ln2_w, *ln2_b;         /* [hidden] */
    const float *fc1_w, *fc1_b;         /* [inter, hidden], [inter] */
    const float *fc2_w, *fc2_b;         /* [hidden, inter], [hidden] */
} Hy4VisionBlock;

typedef struct {
    Hy4VisionCfg cfg;
    const float *patch_w;               /* [hidden, in_channels, patch_size, patch_size] */
    const float *patch_b;               /* [hidden] (optional) */
    const float *pos_embd;              /* [pos_grid_size * pos_grid_size, hidden] (optional) */
    Hy4VisionBlock *blocks;             /* [depth] */
    const float *post_ln_w, *post_ln_b; /* [hidden] (optional) */
    /* Projector: rmsnorm_mlp_adapter */
    const float *mm_pre_norm_w;         /* [hidden] RMSNorm */
    const float *mm_0_w, *mm_0_b;       /* [proj_inter, hidden, merge_size, merge_size], [proj_inter] */
    const float *mm_1_w, *mm_1_b;       /* [out_hidden, proj_inter], [out_hidden] */
    const float *image_newline;         /* [out_hidden] (optional) */
    /* Internal memory management for GGUF-loaded towers */
    int owns_weights;
    float **owned_ptrs;
    int n_owned;
    int cap_owned;
    int bad_shape;                      /* hy4_vision_load_gguf: a tensor not the size its config gives */
} Hy4VisionTower;

static inline Hy4VisionCfg hy4_vision_cfg_default(void) {
    Hy4VisionCfg c;
    c.depth                  = 27;
    c.hidden                 = 1152;
    c.heads                  = 16;
    c.head_dim               = 72;
    c.inter                  = 4304;
    c.patch_size             = 16;
    c.in_channels            = 3;
    c.merge_size             = 2;
    c.proj_inter             = 4608;
    c.out_hidden             = 3072;
    c.pos_grid_size          = 128;
    c.eps                    = 1e-5f;
    c.use_rope_2d            = 0;
    c.rope_2d_theta          = 10000.0f;
    c.rope_2d_percent        = 1.0f;
    c.append_newline         = 0;
    c.image_start_token_id   = HY4_IMAGE_START_TOKEN_ID;
    c.image_end_token_id     = HY4_IMAGE_END_TOKEN_ID;
    c.image_token_id         = HY4_IMAGE_TOKEN_ID;
    c.image_newline_token_id = HY4_IMAGE_NEWLINE_TOKEN_ID;
    return c;
}

static inline int hy4_vision_n_output_tokens(const Hy4VisionCfg *cfg, int H, int W) {
    if (!cfg || cfg->patch_size <= 0 || cfg->merge_size <= 0) return -1;
    if (H <= 0 || W <= 0 || (H % cfg->patch_size) != 0 || (W % cfg->patch_size) != 0) return -1;
    int ph = H / cfg->patch_size;
    int pw = W / cfg->patch_size;
    if ((ph % cfg->merge_size) != 0 || (pw % cfg->merge_size) != 0) return -1;
    int oh = ph / cfg->merge_size;
    int ow = pw / cfg->merge_size;
    return cfg->append_newline ? (oh * (ow + 1)) : (oh * ow);
}

/* ---- Primitives --------------------------------------------------------- */

static inline float hy4v_gelu_tanh(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

static inline float hy4v_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); /* 1/sqrt(2) */
}

static void hy4v_linear(float *out, const float *in, const float *w, const float *b,
                        int rows, int in_dim, int out_dim) {
    matmul(out, in, w, rows, in_dim, out_dim);
    if (b) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++) {
            float *o = out + (size_t)r * out_dim;
            for (int j = 0; j < out_dim; j++) o[j] += b[j];
        }
    }
}

static void hy4v_layernorm(float *out, const float *in, const float *w, const float *b,
                           int rows, int width, float eps) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float *x = in + (size_t)r * width;
        float *y = out + (size_t)r * width;
        double mean = 0.0;
        for (int i = 0; i < width; i++) mean += (double)x[i];
        mean /= (double)width;
        double var = 0.0;
        for (int i = 0; i < width; i++) {
            double d = (double)x[i] - mean;
            var += d * d;
        }
        var /= (double)width;
        float inv = (float)(1.0 / sqrt(var + (double)eps));
        for (int i = 0; i < width; i++) {
            float v = (float)((double)x[i] - mean) * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            y[i] = v;
        }
    }
}

static void hy4v_rmsnorm(float *out, const float *in, const float *w,
                         int rows, int width, float eps) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float *x = in + (size_t)r * width;
        float *y = out + (size_t)r * width;
        double ss = 0.0;
        for (int i = 0; i < width; i++) ss += (double)x[i] * (double)x[i];
        float inv = (float)(1.0 / sqrt(ss / (double)width + (double)eps));
        for (int i = 0; i < width; i++) {
            float v = x[i] * inv;
            if (w) v *= w[i];
            y[i] = v;
        }
    }
}

/* HunyuanVL / Hy4-Flash 2D bilinear position embedding resampling:
 *   When (ph, pw) == (S, S), direct copy; otherwise bilinear interpolation with
 *   scale factor sf = (target + 0.1) / S and align_corners = false. */
static void hy4v_add_pos_embd(float *x, const float *pos_embd, int S, int ph, int pw, int hidden) {
    if (!pos_embd || S <= 0) return;
    if (ph == S && pw == S) {
        size_t total = (size_t)ph * pw * hidden;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total; i++) x[i] += pos_embd[i];
        return;
    }
    const float sf_y = ((float)ph + 0.1f) / (float)S;
    const float sf_x = ((float)pw + 0.1f) / (float)S;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            float sy = ((float)py + 0.5f) / sf_y - 0.5f;
            float sx = ((float)px + 0.5f) / sf_x - 0.5f;
            if (sy < 0.0f) sy = 0.0f;
            if (sy > (float)(S - 1)) sy = (float)(S - 1);
            if (sx < 0.0f) sx = 0.0f;
            if (sx > (float)(S - 1)) sx = (float)(S - 1);
            int y0 = (int)floorf(sy);
            int x0 = (int)floorf(sx);
            int y1 = (y0 + 1 < S) ? (y0 + 1) : (S - 1);
            int x1 = (x0 + 1 < S) ? (x0 + 1) : (S - 1);
            float wy = sy - (float)y0;
            float wx = sx - (float)x0;
            float w00 = (1.0f - wy) * (1.0f - wx);
            float w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx);
            float w11 = wy * wx;
            const float *p00 = pos_embd + (size_t)(y0 * S + x0) * hidden;
            const float *p01 = pos_embd + (size_t)(y0 * S + x1) * hidden;
            const float *p10 = pos_embd + (size_t)(y1 * S + x0) * hidden;
            const float *p11 = pos_embd + (size_t)(y1 * S + x1) * hidden;
            float *dst = x + (size_t)(py * pw + px) * hidden;
            for (int c = 0; c < hidden; c++) {
                dst[c] += w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

/* Optional 2D RoPE (rotate_half over first rot_dim dims of each head). */
static void hy4v_build_rope_2d(float *cos_t, float *sin_t, int ph, int pw,
                               int rot_dim, float theta) {
    int half  = rot_dim / 2;
    int freqs = half / 2;
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            int idx = py * pw + px;
            float *c = cos_t + (size_t)idx * rot_dim;
            float *s = sin_t + (size_t)idx * rot_dim;
            for (int f = 0; f < freqs; f++) {
                float inv = 1.0f / powf(theta, (float)(2 * f) / (float)half);
                float ay = (float)py * inv;
                float ax = (float)px * inv;
                c[f]         = cosf(ay); s[f]         = sinf(ay);
                c[freqs + f] = cosf(ax); s[freqs + f] = sinf(ax);
            }
            for (int k = 0; k < half; k++) {
                c[half + k] = c[k];
                s[half + k] = s[k];
            }
        }
    }
}

static void hy4v_apply_rope_2d(float *vec, const float *cos_t, const float *sin_t,
                               int n, int heads, int head_dim, int rot_dim) {
    int half = rot_dim / 2;
    int hidden = heads * head_dim;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const float *c = cos_t + (size_t)i * rot_dim;
        const float *s = sin_t + (size_t)i * rot_dim;
        for (int h = 0; h < heads; h++) {
            float *p = vec + (size_t)i * hidden + (size_t)h * head_dim;
            for (int d = 0; d < half; d++) {
                float a = p[d];
                float b = p[d + half];
                p[d]        = a * c[d]        - b * s[d];
                p[d + half] = b * c[d + half] + a * s[d + half];
            }
        }
    }
}

/* An engine may run the transformer blocks somewhere else (hy4_flash.c: on its CUDA card): the hook
 * takes x [n][hidden] after the patch and position embeddings and returns 0 when x holds the blocks'
 * output; anything else leaves the blocks to the CPU loop below. */
static int (*hy4v_blocks_hook)(const Hy4VisionTower *vt, float *x, int n);

/* ---- Forward Pass ------------------------------------------------------- */

/* Encode an HWC float32 RGB image [H, W, in_channels] into LLM-space embeddings.
 *
 * out_embeds must hold at least hy4_vision_n_output_tokens(&vt->cfg, H, W) * cfg.out_hidden floats.
 * On success, writes token count to *n_tokens (if non-NULL) and returns 0.
 * Returns -1 on invalid arguments or OOM. */
static int hy4_vision_encode_rgb(const Hy4VisionTower *vt, const float *rgb_f32,
                                 int H, int W, float *out_embeds, int *n_tokens) {
    if (!vt || !rgb_f32 || !out_embeds) return -1;
    const Hy4VisionCfg *cfg = &vt->cfg;
    const int P = cfg->patch_size;
    const int C = cfg->in_channels;
    const int M = cfg->merge_size;
    const int hidden = cfg->hidden;
    const int heads  = cfg->heads;
    const int D      = cfg->head_dim;
    const int inter  = cfg->inter;
    const int proj_inter = cfg->proj_inter;
    const int out_hidden = cfg->out_hidden;

    if (P <= 0 || C <= 0 || M <= 0 || hidden <= 0 || heads <= 0 || D <= 0 ||
        heads * D != hidden || inter <= 0 || proj_inter <= 0 || out_hidden <= 0)
        return -1;
    if (H <= 0 || W <= 0 || (H % P) != 0 || (W % P) != 0) return -1;

    const int ph = H / P;
    const int pw = W / P;
    if ((ph % M) != 0 || (pw % M) != 0) return -1;

    const int n  = ph * pw;
    const int oh = ph / M;
    const int ow = pw / M;
    const int n_merged = oh * ow;
    const int use_nl = (cfg->append_newline && vt->image_newline != NULL) ? 1 : 0;
    const int out_n  = use_nl ? (oh * (ow + 1)) : n_merged;
    const int patch_dim    = C * P * P;
    const int merge_in_dim = hidden * M * M;

    if (!vt->patch_w || !vt->mm_0_w || !vt->mm_1_w) return -1;
    if (cfg->depth > 0 && !vt->blocks) return -1;

    int rot_dim = 0;
    if (cfg->use_rope_2d) {
        rot_dim = (int)((float)D * cfg->rope_2d_percent);
        rot_dim = (rot_dim / 4) * 4;
        if (rot_dim > D) rot_dim = (D / 4) * 4;
    }

    float *patches    = (float *)malloc((size_t)n * patch_dim * sizeof(float));
    float *x          = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *tmp        = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *q_buf      = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *k_buf      = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *v_buf      = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *qkv_buf    = (float *)malloc((size_t)n * 3 * hidden * sizeof(float));
    float *att        = (float *)malloc((size_t)n * hidden * sizeof(float));
    float *mlp        = (float *)malloc((size_t)n * inter * sizeof(float));
    float *merged_in  = (float *)malloc((size_t)n_merged * merge_in_dim * sizeof(float));
    float *merged_hid = (float *)malloc((size_t)n_merged * proj_inter * sizeof(float));
    float *proj_out   = use_nl ? (float *)malloc((size_t)n_merged * out_hidden * sizeof(float)) : NULL;
    float *cos_t      = (rot_dim > 0) ? (float *)malloc((size_t)n * rot_dim * sizeof(float)) : NULL;
    float *sin_t      = (rot_dim > 0) ? (float *)malloc((size_t)n * rot_dim * sizeof(float)) : NULL;

    if (!patches || !x || !tmp || !q_buf || !k_buf || !v_buf || !qkv_buf || !att || !mlp ||
        !merged_in || !merged_hid || (use_nl && !proj_out) ||
        (rot_dim > 0 && (!cos_t || !sin_t))) {
        free(patches); free(x); free(tmp); free(q_buf); free(k_buf); free(v_buf);
        free(qkv_buf); free(att); free(mlp); free(merged_in); free(merged_hid);
        free(proj_out); free(cos_t); free(sin_t);
        return -1;
    }

    /* 1. Extract patches in [C, P, P] order per patch (matches Conv2d [OC, C, P, P]) */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            float *dst = patches + (size_t)(py * pw + px) * patch_dim;
            for (int c = 0; c < C; c++) {
                for (int ky = 0; ky < P; ky++) {
                    int iy = py * P + ky;
                    for (int kx = 0; kx < P; kx++) {
                        int ix = px * P + kx;
                        dst[(c * P + ky) * P + kx] = rgb_f32[((size_t)iy * W + ix) * C + c];
                    }
                }
            }
        }
    }

    hy4v_linear(x, patches, vt->patch_w, vt->patch_b, n, patch_dim, hidden);

    /* 2. Add 2D learned / bilinearly interpolated position embeddings */
    if (vt->pos_embd) {
        hy4v_add_pos_embd(x, vt->pos_embd, cfg->pos_grid_size, ph, pw, hidden);
    }

    /* 3. Precompute optional 2D RoPE tables */
    if (rot_dim > 0) {
        hy4v_build_rope_2d(cos_t, sin_t, ph, pw, rot_dim, cfg->rope_2d_theta);
    }

    /* 4. ViT Transformer blocks */
    const float scale = 1.0f / sqrtf((float)D);
    const int blocks_done = rot_dim == 0 && hy4v_blocks_hook && hy4v_blocks_hook(vt, x, n) == 0;
    for (int layer = 0; layer < cfg->depth && !blocks_done; layer++) {
        const Hy4VisionBlock *blk = &vt->blocks[layer];

        /* Pre-LayerNorm 1 */
        hy4v_layernorm(tmp, x, blk->ln1_w, blk->ln1_b, n, hidden, cfg->eps);

        /* Q, K, V projections (fused or separate) */
        if (blk->qkv_w) {
            hy4v_linear(qkv_buf, tmp, blk->qkv_w, blk->qkv_b, n, hidden, 3 * hidden);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) {
                const float *src = qkv_buf + (size_t)i * 3 * hidden;
                memcpy(q_buf + (size_t)i * hidden, src,              (size_t)hidden * sizeof(float));
                memcpy(k_buf + (size_t)i * hidden, src + hidden,     (size_t)hidden * sizeof(float));
                memcpy(v_buf + (size_t)i * hidden, src + 2 * hidden, (size_t)hidden * sizeof(float));
            }
        } else {
            hy4v_linear(q_buf, tmp, blk->q_w, blk->q_b, n, hidden, hidden);
            hy4v_linear(k_buf, tmp, blk->k_w, blk->k_b, n, hidden, hidden);
            hy4v_linear(v_buf, tmp, blk->v_w, blk->v_b, n, hidden, hidden);
        }

        if (rot_dim > 0) {
            hy4v_apply_rope_2d(q_buf, cos_t, sin_t, n, heads, D, rot_dim);
            hy4v_apply_rope_2d(k_buf, cos_t, sin_t, n, heads, D, rot_dim);
        }

        /* Full bidirectional multi-head self-attention */
        memset(att, 0, (size_t)n * hidden * sizeof(float));
        #pragma omp parallel
        {
            float *scores = (float *)malloc((size_t)n * sizeof(float));
            #pragma omp for collapse(2) schedule(static)
            for (int h = 0; h < heads; h++) {
                for (int i = 0; i < n; i++) {
                    const float *q = q_buf + (size_t)i * hidden + (size_t)h * D;
                    float best = -INFINITY;
                    for (int j = 0; j < n; j++) {
                        const float *k = k_buf + (size_t)j * hidden + (size_t)h * D;
                        float s = dot_f32_lanes(q, k, D) * scale;
                        scores[j] = s;
                        if (s > best) best = s;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j < n; j++) {
                        scores[j] = expf(scores[j] - best);
                        sum += scores[j];
                    }
                    float inv = 1.0f / sum;
                    float *dst = att + (size_t)i * hidden + (size_t)h * D;
                    for (int j = 0; j < n; j++) {
                        float w = scores[j] * inv;
                        const float *val = v_buf + (size_t)j * hidden + (size_t)h * D;
                        for (int d = 0; d < D; d++) dst[d] += w * val[d];
                    }
                }
            }
            free(scores);
        }

        /* Output projection + residual */
        hy4v_linear(tmp, att, blk->out_w, blk->out_b, n, hidden, hidden);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)n * hidden; i++) x[i] += tmp[i];

        /* Pre-LayerNorm 2 + FFN (GELU tanh) + residual */
        hy4v_layernorm(tmp, x, blk->ln2_w, blk->ln2_b, n, hidden, cfg->eps);
        hy4v_linear(mlp, tmp, blk->fc1_w, blk->fc1_b, n, hidden, inter);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)n * inter; i++) mlp[i] = hy4v_gelu_tanh(mlp[i]);
        hy4v_linear(tmp, mlp, blk->fc2_w, blk->fc2_b, n, inter, hidden);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)n * hidden; i++) x[i] += tmp[i];
    }

    /* 5. Optional ViT post-LayerNorm */
    if (vt->post_ln_w) {
        hy4v_layernorm(x, x, vt->post_ln_w, vt->post_ln_b, n, hidden, cfg->eps);
    }

    /* 6. Projector: rmsnorm_mlp_adapter
     *    a) Pre-RMSNorm over each patch token */
    if (vt->mm_pre_norm_w) {
        hy4v_rmsnorm(tmp, x, vt->mm_pre_norm_w, n, hidden, cfg->eps);
    } else {
        memcpy(tmp, x, (size_t)n * hidden * sizeof(float));
    }

    /*    b) Pack M x M spatial tiles in [IC, KH, KW] order for Conv2d(k=M, s=M) */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            float *tile = merged_in + (size_t)(oy * ow + ox) * merge_in_dim;
            for (int c = 0; c < hidden; c++) {
                for (int ky = 0; ky < M; ky++) {
                    int py = oy * M + ky;
                    for (int kx = 0; kx < M; kx++) {
                        int px = ox * M + kx;
                        tile[(c * M + ky) * M + kx] =
                            tmp[(size_t)(py * pw + px) * hidden + c];
                    }
                }
            }
        }
    }

    /*    c) Conv2d(hidden -> proj_inter, k=M, s=M) + bias + exact GELU(erf) */
    hy4v_linear(merged_hid, merged_in, vt->mm_0_w, vt->mm_0_b, n_merged, merge_in_dim, proj_inter);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)n_merged * proj_inter; i++) {
        merged_hid[i] = hy4v_gelu_erf(merged_hid[i]);
    }

    /*    d) Conv2d(proj_inter -> out_hidden, k=1, s=1) + bias */
    float *proj_dst = use_nl ? proj_out : out_embeds;
    hy4v_linear(proj_dst, merged_hid, vt->mm_1_w, vt->mm_1_b, n_merged, proj_inter, out_hidden);

    /*    e) Append learned image_newline embedding at end of each row when enabled */
    if (use_nl) {
        for (int oy = 0; oy < oh; oy++) {
            float *row_dst = out_embeds + (size_t)oy * (ow + 1) * out_hidden;
            const float *row_src = proj_out + (size_t)oy * ow * out_hidden;
            memcpy(row_dst, row_src, (size_t)ow * out_hidden * sizeof(float));
            memcpy(row_dst + (size_t)ow * out_hidden, vt->image_newline,
                   (size_t)out_hidden * sizeof(float));
        }
    }

    if (n_tokens) *n_tokens = out_n;

    free(patches); free(x); free(tmp); free(q_buf); free(k_buf); free(v_buf);
    free(qkv_buf); free(att); free(mlp); free(merged_in); free(merged_hid);
    free(proj_out); free(cos_t); free(sin_t);
    return 0;
}

/* ---- GGUF Loader (mmproj-Hy4-flash-bf16.gguf) --------------------------- */

static void hy4_vision_free(Hy4VisionTower *vt) {
    if (!vt) return;
    if (vt->owns_weights) {
        for (int i = 0; i < vt->n_owned; i++) free(vt->owned_ptrs[i]);
        free(vt->owned_ptrs);
        free(vt->blocks);
    }
    memset(vt, 0, sizeof(*vt));
}

/* want: the element count the config gives the tensor; the forward pass reads that many, so a
 * tensor of another size is refused (vt->bad_shape) rather than read past */
static const float *hy4v_gguf_load_tensor(Hy4VisionTower *vt, const gguf_ctx *g,
                                          const char *name, int64_t want) {
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) return NULL;
    int64_t numel = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (numel != want) {
        fprintf(stderr, "[hy4] mmproj tensor %s has %lld elements, its config gives %lld\n",
                name, (long long)numel, (long long)want);
        vt->bad_shape = 1;
        return NULL;
    }
    if (numel <= 0) return NULL;
    float *buf = (float *)malloc((size_t)numel * sizeof(float));
    if (!buf) return NULL;
    if (gguf_read_f32(g, t, buf) != 0) {
        free(buf);
        return NULL;
    }
    if (vt->n_owned >= vt->cap_owned) {
        int new_cap = vt->cap_owned ? vt->cap_owned * 2 : 64;
        float **np = (float **)realloc(vt->owned_ptrs, (size_t)new_cap * sizeof(float *));
        if (!np) {
            free(buf);
            return NULL;
        }
        vt->owned_ptrs = np;
        vt->cap_owned  = new_cap;
    }
    vt->owned_ptrs[vt->n_owned++] = buf;
    return buf;
}

static int hy4_vision_load_gguf(Hy4VisionTower *vt, const char *gguf_path) {
    if (!vt || !gguf_path) return -1;
    memset(vt, 0, sizeof(*vt));
    vt->cfg = hy4_vision_cfg_default();
    vt->owns_weights = 1;

    gguf_ctx g;
    if (gguf_open(&g, gguf_path) != 0) {
        return -1;
    }

    Hy4VisionCfg *c = &vt->cfg;
    c->depth      = (int)gguf_get_int(&g, "clip.vision.block_count", c->depth);
    c->hidden     = (int)gguf_get_int(&g, "clip.vision.embedding_length", c->hidden);
    c->heads      = (int)gguf_get_int(&g, "clip.vision.attention.head_count", c->heads);
    c->inter      = (int)gguf_get_int(&g, "clip.vision.feed_forward_length", c->inter);
    c->patch_size = (int)gguf_get_int(&g, "clip.vision.patch_size", c->patch_size);
    c->merge_size = (int)gguf_get_int(&g, "clip.vision.spatial_merge_size", c->merge_size);
    c->out_hidden = (int)gguf_get_int(&g, "clip.vision.projection_dim", c->out_hidden);
    c->eps        = (float)gguf_get_float(&g, "clip.vision.attention.layer_norm_epsilon", c->eps);

    if (c->heads <= 0 || c->hidden <= 0 || (c->hidden % c->heads) != 0 ||
        c->depth < 0 || c->inter <= 0 || c->patch_size <= 0 || c->merge_size <= 0) {
        gguf_close(&g);
        hy4_vision_free(vt);
        return -1;
    }
    c->head_dim = c->hidden / c->heads;

    int image_size = (int)gguf_get_int(&g, "clip.vision.image_size", 0);
    if (image_size > 0 && c->patch_size > 0) {
        c->pos_grid_size = image_size / c->patch_size;
    }

    const gguf_tensor *t_pos = gguf_find(&g, "v.position_embd.weight");
    if (t_pos && t_pos->ne[1] > 0) {
        int side = (int)llround(sqrt((double)t_pos->ne[1]));
        if ((int64_t)side * side == t_pos->ne[1]) c->pos_grid_size = side;
    }

    const gguf_tensor *t_mm0 = gguf_find(&g, "mm.0.weight");
    if (t_mm0) {
        c->proj_inter = (int)(t_mm0->n_dims >= 4 ? t_mm0->ne[3] : t_mm0->ne[1]);
    } else {
        c->proj_inter = c->hidden * c->merge_size * c->merge_size;
    }

    const gguf_tensor *t_mm2 = gguf_find(&g, "mm.2.weight");
    if (t_mm2) {
        c->out_hidden = (int)(t_mm2->n_dims >= 4 ? t_mm2->ne[3] : t_mm2->ne[1]);
    }

    const int64_t hid = c->hidden, inter = c->inter, pi = c->proj_inter, out = c->out_hidden;
    const int64_t mm = (int64_t)c->merge_size * c->merge_size, pp = (int64_t)c->patch_size * c->patch_size;
    vt->patch_w   = hy4v_gguf_load_tensor(vt, &g, "v.patch_embd.weight", hid * c->in_channels * pp);
    vt->patch_b   = hy4v_gguf_load_tensor(vt, &g, "v.patch_embd.bias", hid);
    vt->pos_embd  = hy4v_gguf_load_tensor(vt, &g, "v.position_embd.weight",
                                          (int64_t)c->pos_grid_size * c->pos_grid_size * hid);
    vt->post_ln_w = hy4v_gguf_load_tensor(vt, &g, "v.post_ln.weight", hid);
    vt->post_ln_b = hy4v_gguf_load_tensor(vt, &g, "v.post_ln.bias", hid);

    vt->mm_pre_norm_w = hy4v_gguf_load_tensor(vt, &g, "mm.pre_norm.weight", hid);
    vt->mm_0_w        = hy4v_gguf_load_tensor(vt, &g, "mm.0.weight", pi * hid * mm);
    vt->mm_0_b        = hy4v_gguf_load_tensor(vt, &g, "mm.0.bias", pi);
    vt->mm_1_w        = hy4v_gguf_load_tensor(vt, &g, "mm.2.weight", out * pi);
    vt->mm_1_b        = hy4v_gguf_load_tensor(vt, &g, "mm.2.bias", out);
    vt->image_newline = hy4v_gguf_load_tensor(vt, &g, "mm.image_newline", out);
    if (!vt->image_newline) {
        vt->image_newline = hy4v_gguf_load_tensor(vt, &g, "v.image_newline", out);
    }
    c->append_newline = (vt->image_newline != NULL) ? 1 : 0;

    if (vt->bad_shape || !vt->patch_w || !vt->mm_0_w || !vt->mm_1_w) {
        gguf_close(&g);
        hy4_vision_free(vt);
        return -1;
    }

    if (c->depth > 0) {
        vt->blocks = (Hy4VisionBlock *)calloc((size_t)c->depth, sizeof(Hy4VisionBlock));
        if (!vt->blocks) {
            gguf_close(&g);
            hy4_vision_free(vt);
            return -1;
        }
        char name[128];
        for (int b = 0; b < c->depth; b++) {
            Hy4VisionBlock *blk = &vt->blocks[b];
            snprintf(name, sizeof(name), "v.blk.%d.ln1.weight", b);
            blk->ln1_w = hy4v_gguf_load_tensor(vt, &g, name, hid);
            snprintf(name, sizeof(name), "v.blk.%d.ln1.bias", b);
            blk->ln1_b = hy4v_gguf_load_tensor(vt, &g, name, hid);

            snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.weight", b);
            blk->qkv_w = hy4v_gguf_load_tensor(vt, &g, name, 3 * hid * hid);
            snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.bias", b);
            blk->qkv_b = hy4v_gguf_load_tensor(vt, &g, name, 3 * hid);

            if (!blk->qkv_w) {
                snprintf(name, sizeof(name), "v.blk.%d.attn_q.weight", b);
                blk->q_w = hy4v_gguf_load_tensor(vt, &g, name, hid * hid);
                snprintf(name, sizeof(name), "v.blk.%d.attn_q.bias", b);
                blk->q_b = hy4v_gguf_load_tensor(vt, &g, name, hid);
                snprintf(name, sizeof(name), "v.blk.%d.attn_k.weight", b);
                blk->k_w = hy4v_gguf_load_tensor(vt, &g, name, hid * hid);
                snprintf(name, sizeof(name), "v.blk.%d.attn_k.bias", b);
                blk->k_b = hy4v_gguf_load_tensor(vt, &g, name, hid);
                snprintf(name, sizeof(name), "v.blk.%d.attn_v.weight", b);
                blk->v_w = hy4v_gguf_load_tensor(vt, &g, name, hid * hid);
                snprintf(name, sizeof(name), "v.blk.%d.attn_v.bias", b);
                blk->v_b = hy4v_gguf_load_tensor(vt, &g, name, hid);
            }

            snprintf(name, sizeof(name), "v.blk.%d.attn_out.weight", b);
            blk->out_w = hy4v_gguf_load_tensor(vt, &g, name, hid * hid);
            snprintf(name, sizeof(name), "v.blk.%d.attn_out.bias", b);
            blk->out_b = hy4v_gguf_load_tensor(vt, &g, name, hid);

            snprintf(name, sizeof(name), "v.blk.%d.ln2.weight", b);
            blk->ln2_w = hy4v_gguf_load_tensor(vt, &g, name, hid);
            snprintf(name, sizeof(name), "v.blk.%d.ln2.bias", b);
            blk->ln2_b = hy4v_gguf_load_tensor(vt, &g, name, hid);

            snprintf(name, sizeof(name), "v.blk.%d.ffn_up.weight", b);
            blk->fc1_w = hy4v_gguf_load_tensor(vt, &g, name, inter * hid);
            snprintf(name, sizeof(name), "v.blk.%d.ffn_up.bias", b);
            blk->fc1_b = hy4v_gguf_load_tensor(vt, &g, name, inter);

            snprintf(name, sizeof(name), "v.blk.%d.ffn_down.weight", b);
            blk->fc2_w = hy4v_gguf_load_tensor(vt, &g, name, hid * inter);
            snprintf(name, sizeof(name), "v.blk.%d.ffn_down.bias", b);
            blk->fc2_b = hy4v_gguf_load_tensor(vt, &g, name, hid);

            if (vt->bad_shape || !blk->ln1_w || (!blk->qkv_w && (!blk->q_w || !blk->k_w || !blk->v_w)) ||
                !blk->out_w || !blk->ln2_w || !blk->fc1_w || !blk->fc2_w) {
                gguf_close(&g);
                hy4_vision_free(vt);
                return -1;
            }
        }
    }

    gguf_close(&g);
    return 0;
}

#endif /* HY4_VISION_H */
