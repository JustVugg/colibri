/* test_hy4_vision.c -- Unit tests for c/hy4_vision.h (Hy4-Flash SigLIP2 ViT + 2x2 merger).
 *
 * Verifies:
 *   1. Official Hy4-Flash default config parameters & special token IDs.
 *   2. Exact forward-pass numerical accuracy against an independent double-precision
 *      reference (non-square HxW, Conv2d patch embed, bilinear 2D pos_embd, fused &
 *      separate QKV bidirectional attention, GELU-tanh MLP, RMSNorm, 2x2 Conv2d spatial
 *      merge order, exact GELU-erf, 1x1 projection, token count (H/patch/2)*(W/patch/2)).
 *   3. Spatial merge order sensitivity check (single-subpatch perturbation).
 *   4. Per-row learned image_newline embedding ((ow+1)*oh tokens).
 *   5. Optional 2D RoPE mode against independent reference.
 *   6. GGUF v3 round-trip load via hy4_vision_load_gguf() + bit-exact match.
 *   7. Invalid input rejection.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hy4_vision.h"

/* Deterministic PRNG (xorshift64*) */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float randf(float scale) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return (((float)u / (float)(1U << 24)) * 2.0f - 1.0f) * scale;
}

static float *alloc_rand(size_t n, float scale) {
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) { fprintf(stderr, "OOM\n"); exit(1); }
    for (size_t i = 0; i < n; i++) p[i] = randf(scale);
    return p;
}

/* ---- Independent double-precision reference implementation -------------- */

static double ref_gelu_tanh(double x) {
    const double k = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

static double ref_gelu_erf(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752));
}

static void ref_layernorm(double *out, const double *in, const float *w, const float *b,
                          int n, int d, double eps) {
    for (int i = 0; i < n; i++) {
        double mean = 0.0;
        for (int c = 0; c < d; c++) mean += in[i * d + c];
        mean /= (double)d;
        double var = 0.0;
        for (int c = 0; c < d; c++) {
            double diff = in[i * d + c] - mean;
            var += diff * diff;
        }
        var /= (double)d;
        double inv = 1.0 / sqrt(var + eps);
        for (int c = 0; c < d; c++) {
            double v = (in[i * d + c] - mean) * inv;
            if (w) v *= (double)w[c];
            if (b) v += (double)b[c];
            out[i * d + c] = v;
        }
    }
}

static void ref_rmsnorm(double *out, const double *in, const float *w, int n, int d, double eps) {
    for (int i = 0; i < n; i++) {
        double ss = 0.0;
        for (int c = 0; c < d; c++) ss += in[i * d + c] * in[i * d + c];
        double inv = 1.0 / sqrt(ss / (double)d + eps);
        for (int c = 0; c < d; c++) {
            double v = in[i * d + c] * inv;
            if (w) v *= (double)w[c];
            out[i * d + c] = v;
        }
    }
}

static void ref_linear(double *out, const double *in, const float *w, const float *b,
                       int rows, int in_d, int out_d) {
    for (int r = 0; r < rows; r++) {
        for (int o = 0; o < out_d; o++) {
            double acc = b ? (double)b[o] : 0.0;
            for (int i = 0; i < in_d; i++) {
                acc += in[r * in_d + i] * (double)w[o * in_d + i];
            }
            out[r * out_d + o] = acc;
        }
    }
}

static void ref_forward(const Hy4VisionTower *vt, const float *rgb, int H, int W, double *out) {
    const Hy4VisionCfg *c = &vt->cfg;
    const int P = c->patch_size, C = c->in_channels, M = c->merge_size;
    const int ph = H / P, pw = W / P, n = ph * pw;
    const int oh = ph / M, ow = pw / M, n_m = oh * ow;
    const int hid = c->hidden, nh = c->heads, D = c->head_dim, inter = c->inter;

    double *x   = (double *)calloc((size_t)n * hid, sizeof(double));
    double *tmp = (double *)calloc((size_t)n * hid, sizeof(double));
    double *q   = (double *)calloc((size_t)n * hid, sizeof(double));
    double *k   = (double *)calloc((size_t)n * hid, sizeof(double));
    double *v   = (double *)calloc((size_t)n * hid, sizeof(double));
    double *att = (double *)calloc((size_t)n * hid, sizeof(double));
    double *mlp = (double *)calloc((size_t)n * inter, sizeof(double));

    /* 1. Direct Conv2d patch embedding */
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            int p = py * pw + px;
            for (int oc = 0; oc < hid; oc++) {
                double acc = vt->patch_b ? (double)vt->patch_b[oc] : 0.0;
                for (int ic = 0; ic < C; ic++) {
                    for (int ky = 0; ky < P; ky++) {
                        for (int kx = 0; kx < P; kx++) {
                            double pix = (double)rgb[((py * P + ky) * W + (px * P + kx)) * C + ic];
                            double wv  = (double)vt->patch_w[(((oc * C + ic) * P + ky) * P) + kx];
                            acc += pix * wv;
                        }
                    }
                }
                x[p * hid + oc] = acc;
            }
        }
    }

    /* 2. Bilinear 2D position embedding */
    if (vt->pos_embd) {
        int S = c->pos_grid_size;
        double sf_y = ((double)ph + 0.1) / (double)S;
        double sf_x = ((double)pw + 0.1) / (double)S;
        for (int py = 0; py < ph; py++) {
            for (int px = 0; px < pw; px++) {
                int p = py * pw + px;
                if (ph == S && pw == S) {
                    for (int d = 0; d < hid; d++) x[p * hid + d] += (double)vt->pos_embd[p * hid + d];
                } else {
                    double sy = ((double)py + 0.5) / sf_y - 0.5;
                    double sx = ((double)px + 0.5) / sf_x - 0.5;
                    if (sy < 0.0) sy = 0.0;
                    if (sy > (double)(S - 1)) sy = (double)(S - 1);
                    if (sx < 0.0) sx = 0.0;
                    if (sx > (double)(S - 1)) sx = (double)(S - 1);
                    int y0 = (int)floor(sy), x0 = (int)floor(sx);
                    int y1 = (y0 + 1 < S) ? (y0 + 1) : (S - 1);
                    int x1 = (x0 + 1 < S) ? (x0 + 1) : (S - 1);
                    double wy = sy - (double)y0, wx = sx - (double)x0;
                    for (int d = 0; d < hid; d++) {
                        double v00 = (double)vt->pos_embd[(y0 * S + x0) * hid + d];
                        double v01 = (double)vt->pos_embd[(y0 * S + x1) * hid + d];
                        double v10 = (double)vt->pos_embd[(y1 * S + x0) * hid + d];
                        double v11 = (double)vt->pos_embd[(y1 * S + x1) * hid + d];
                        x[p * hid + d] += (1.0 - wy) * (1.0 - wx) * v00
                                        + (1.0 - wy) * wx * v01
                                        + wy * (1.0 - wx) * v10
                                        + wy * wx * v11;
                    }
                }
            }
        }
    }

    /* 3. Optional 2D RoPE */
    int rot_dim = 0;
    if (c->use_rope_2d) {
        rot_dim = ((int)((double)D * (double)c->rope_2d_percent) / 4) * 4;
        if (rot_dim > D) rot_dim = (D / 4) * 4;
    }

    /* 4. Transformer blocks */
    double scale = 1.0 / sqrt((double)D);
    for (int l = 0; l < c->depth; l++) {
        const Hy4VisionBlock *blk = &vt->blocks[l];
        ref_layernorm(tmp, x, blk->ln1_w, blk->ln1_b, n, hid, (double)c->eps);
        if (blk->qkv_w) {
            double *qkv = (double *)malloc((size_t)n * 3 * hid * sizeof(double));
            ref_linear(qkv, tmp, blk->qkv_w, blk->qkv_b, n, hid, 3 * hid);
            for (int i = 0; i < n; i++) {
                memcpy(q + i * hid, qkv + i * 3 * hid,           (size_t)hid * sizeof(double));
                memcpy(k + i * hid, qkv + i * 3 * hid + hid,     (size_t)hid * sizeof(double));
                memcpy(v + i * hid, qkv + i * 3 * hid + 2 * hid, (size_t)hid * sizeof(double));
            }
            free(qkv);
        } else {
            ref_linear(q, tmp, blk->q_w, blk->q_b, n, hid, hid);
            ref_linear(k, tmp, blk->k_w, blk->k_b, n, hid, hid);
            ref_linear(v, tmp, blk->v_w, blk->v_b, n, hid, hid);
        }

        if (rot_dim > 0) {
            int half = rot_dim / 2, freqs = half / 2;
            for (int py = 0; py < ph; py++) {
                for (int px = 0; px < pw; px++) {
                    int idx = py * pw + px;
                    for (int h = 0; h < nh; h++) {
                        double *pq = q + idx * hid + h * D;
                        double *pk = k + idx * hid + h * D;
                        for (int f = 0; f < freqs; f++) {
                            double inv = 1.0 / pow((double)c->rope_2d_theta, (double)(2 * f) / (double)half);
                            double cy = cos((double)py * inv), sy = sin((double)py * inv);
                            double cx = cos((double)px * inv), sx = sin((double)px * inv);
                            double qa = pq[f], qb = pq[f + half];
                            pq[f] = qa * cy - qb * sy; pq[f + half] = qb * cy + qa * sy;
                            double ka = pk[f], kb = pk[f + half];
                            pk[f] = ka * cy - kb * sy; pk[f + half] = kb * cy + ka * sy;

                            int fx = freqs + f;
                            qa = pq[fx]; qb = pq[fx + half];
                            pq[fx] = qa * cx - qb * sx; pq[fx + half] = qb * cx + qa * sx;
                            ka = pk[fx]; kb = pk[fx + half];
                            pk[fx] = ka * cx - kb * sx; pk[fx + half] = kb * cx + ka * sx;
                        }
                    }
                }
            }
        }

        memset(att, 0, (size_t)n * hid * sizeof(double));
        double *sc = (double *)malloc((size_t)n * sizeof(double));
        for (int h = 0; h < nh; h++) {
            for (int i = 0; i < n; i++) {
                double mx = -1e300;
                for (int j = 0; j < n; j++) {
                    double dot = 0.0;
                    for (int d = 0; d < D; d++) {
                        dot += q[i * hid + h * D + d] * k[j * hid + h * D + d];
                    }
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < n; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
                for (int j = 0; j < n; j++) {
                    double wj = sc[j] / sum;
                    for (int d = 0; d < D; d++) {
                        att[i * hid + h * D + d] += wj * v[j * hid + h * D + d];
                    }
                }
            }
        }
        free(sc);

        ref_linear(tmp, att, blk->out_w, blk->out_b, n, hid, hid);
        for (int i = 0; i < n * hid; i++) x[i] += tmp[i];

        ref_layernorm(tmp, x, blk->ln2_w, blk->ln2_b, n, hid, (double)c->eps);
        ref_linear(mlp, tmp, blk->fc1_w, blk->fc1_b, n, hid, inter);
        for (int i = 0; i < n * inter; i++) mlp[i] = ref_gelu_tanh(mlp[i]);
        ref_linear(tmp, mlp, blk->fc2_w, blk->fc2_b, n, inter, hid);
        for (int i = 0; i < n * hid; i++) x[i] += tmp[i];
    }

    if (vt->post_ln_w) {
        ref_layernorm(x, x, vt->post_ln_w, vt->post_ln_b, n, hid, (double)c->eps);
    }

    /* 5. Projector: Pre-RMSNorm -> Direct Conv2d(k=M,s=M) -> GELU(erf) -> Conv2d(k=1,s=1) */
    if (vt->mm_pre_norm_w) {
        ref_rmsnorm(tmp, x, vt->mm_pre_norm_w, n, hid, (double)c->eps);
    } else {
        memcpy(tmp, x, (size_t)n * hid * sizeof(double));
    }

    double *mhid = (double *)calloc((size_t)n_m * c->proj_inter, sizeof(double));
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            int idx = oy * ow + ox;
            for (int oc = 0; oc < c->proj_inter; oc++) {
                double acc = vt->mm_0_b ? (double)vt->mm_0_b[oc] : 0.0;
                for (int ic = 0; ic < hid; ic++) {
                    for (int ky = 0; ky < M; ky++) {
                        for (int kx = 0; kx < M; kx++) {
                            double xv = tmp[((oy * M + ky) * pw + (ox * M + kx)) * hid + ic];
                            double wv = (double)vt->mm_0_w[(((oc * hid + ic) * M + ky) * M) + kx];
                            acc += xv * wv;
                        }
                    }
                }
                mhid[idx * c->proj_inter + oc] = ref_gelu_erf(acc);
            }
        }
    }

    double *pout = (double *)calloc((size_t)n_m * c->out_hidden, sizeof(double));
    ref_linear(pout, mhid, vt->mm_1_w, vt->mm_1_b, n_m, c->proj_inter, c->out_hidden);

    if (c->append_newline && vt->image_newline) {
        for (int oy = 0; oy < oh; oy++) {
            for (int ox = 0; ox < ow; ox++) {
                for (int d = 0; d < c->out_hidden; d++) {
                    out[(oy * (ow + 1) + ox) * c->out_hidden + d] =
                        pout[(oy * ow + ox) * c->out_hidden + d];
                }
            }
            for (int d = 0; d < c->out_hidden; d++) {
                out[(oy * (ow + 1) + ow) * c->out_hidden + d] = (double)vt->image_newline[d];
            }
        }
    } else {
        memcpy(out, pout, (size_t)n_m * c->out_hidden * sizeof(double));
    }

    free(x); free(tmp); free(q); free(k); free(v); free(att); free(mlp);
    free(mhid); free(pout);
}

/* ---- Minimal GGUF v3 writer for round-trip loader test ------------------ */

typedef struct {
    const char *name;
    int n_dims;
    uint64_t ne[4];
    const float *data;
    size_t nbytes;
    uint64_t rel_off;
} TestGgufTensor;

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void wr_str(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wr_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}
static void wr_kv_u32(FILE *f, const char *k, uint32_t v) {
    wr_str(f, k); wr_u32(f, GGUF_T_U32); wr_u32(f, v);
}
static void wr_kv_f32(FILE *f, const char *k, float v) {
    wr_str(f, k); wr_u32(f, GGUF_T_F32); wr_f32(f, v);
}

static void write_test_gguf(const char *path, const Hy4VisionTower *vt) {
    const Hy4VisionCfg *c = &vt->cfg;
    TestGgufTensor ts[64];
    int nt = 0;

#define ADD_T(nm, nd, d0, d1, d2, d3, ptr) do { \
    ts[nt].name = (nm); ts[nt].n_dims = (nd); \
    ts[nt].ne[0] = (uint64_t)(d0); ts[nt].ne[1] = (uint64_t)(d1); \
    ts[nt].ne[2] = (uint64_t)(d2); ts[nt].ne[3] = (uint64_t)(d3); \
    ts[nt].data = (ptr); \
    ts[nt].nbytes = (size_t)(d0) * (size_t)(d1) * (size_t)(d2) * (size_t)(d3) * sizeof(float); \
    nt++; \
} while (0)

    ADD_T("v.patch_embd.weight", 4, c->patch_size, c->patch_size, c->in_channels, c->hidden, vt->patch_w);
    ADD_T("v.patch_embd.bias",   1, c->hidden, 1, 1, 1, vt->patch_b);
    ADD_T("v.position_embd.weight", 2, c->hidden, c->pos_grid_size * c->pos_grid_size, 1, 1, vt->pos_embd);
    ADD_T("mm.pre_norm.weight", 1, c->hidden, 1, 1, 1, vt->mm_pre_norm_w);
    ADD_T("mm.0.weight", 4, c->merge_size, c->merge_size, c->hidden, c->proj_inter, vt->mm_0_w);
    ADD_T("mm.0.bias",   1, c->proj_inter, 1, 1, 1, vt->mm_0_b);
    ADD_T("mm.2.weight", 4, 1, 1, c->proj_inter, c->out_hidden, vt->mm_1_w);
    ADD_T("mm.2.bias",   1, c->out_hidden, 1, 1, 1, vt->mm_1_b);
    if (vt->image_newline) {
        ADD_T("mm.image_newline", 1, c->out_hidden, 1, 1, 1, vt->image_newline);
    }

    char names[32][64];
    int ni = 0;
    for (int b = 0; b < c->depth; b++) {
        const Hy4VisionBlock *blk = &vt->blocks[b];
#define BNAME(fmt) (snprintf(names[ni], sizeof(names[ni]), fmt, b), names[ni++])
        ADD_T(BNAME("v.blk.%d.ln1.weight"), 1, c->hidden, 1, 1, 1, blk->ln1_w);
        ADD_T(BNAME("v.blk.%d.ln1.bias"),   1, c->hidden, 1, 1, 1, blk->ln1_b);
        if (blk->qkv_w) {
            ADD_T(BNAME("v.blk.%d.attn_qkv.weight"), 2, c->hidden, 3 * c->hidden, 1, 1, blk->qkv_w);
            ADD_T(BNAME("v.blk.%d.attn_qkv.bias"),   1, 3 * c->hidden, 1, 1, 1, blk->qkv_b);
        } else {
            ADD_T(BNAME("v.blk.%d.attn_q.weight"), 2, c->hidden, c->hidden, 1, 1, blk->q_w);
            ADD_T(BNAME("v.blk.%d.attn_q.bias"),   1, c->hidden, 1, 1, 1, blk->q_b);
            ADD_T(BNAME("v.blk.%d.attn_k.weight"), 2, c->hidden, c->hidden, 1, 1, blk->k_w);
            ADD_T(BNAME("v.blk.%d.attn_k.bias"),   1, c->hidden, 1, 1, 1, blk->k_b);
            ADD_T(BNAME("v.blk.%d.attn_v.weight"), 2, c->hidden, c->hidden, 1, 1, blk->v_w);
            ADD_T(BNAME("v.blk.%d.attn_v.bias"),   1, c->hidden, 1, 1, 1, blk->v_b);
        }
        ADD_T(BNAME("v.blk.%d.attn_out.weight"), 2, c->hidden, c->hidden, 1, 1, blk->out_w);
        ADD_T(BNAME("v.blk.%d.attn_out.bias"),   1, c->hidden, 1, 1, 1, blk->out_b);
        ADD_T(BNAME("v.blk.%d.ln2.weight"),      1, c->hidden, 1, 1, 1, blk->ln2_w);
        ADD_T(BNAME("v.blk.%d.ln2.bias"),        1, c->hidden, 1, 1, 1, blk->ln2_b);
        ADD_T(BNAME("v.blk.%d.ffn_up.weight"),   2, c->hidden, c->inter, 1, 1, blk->fc1_w);
        ADD_T(BNAME("v.blk.%d.ffn_up.bias"),     1, c->inter, 1, 1, 1, blk->fc1_b);
        ADD_T(BNAME("v.blk.%d.ffn_down.weight"), 2, c->inter, c->hidden, 1, 1, blk->fc2_w);
        ADD_T(BNAME("v.blk.%d.ffn_down.bias"),   1, c->hidden, 1, 1, 1, blk->fc2_b);
#undef BNAME
    }
#undef ADD_T

    uint64_t align = 32, cur_off = 0;
    for (int i = 0; i < nt; i++) {
        ts[i].rel_off = cur_off;
        cur_off += ((ts[i].nbytes + align - 1) / align) * align;
    }

    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot open %s for write\n", path); exit(1); }
    fwrite("GGUF", 1, 4, f);
    wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt);
    wr_u64(f, 9); /* n_kv */
    wr_kv_u32(f, "general.alignment", (uint32_t)align);
    wr_kv_u32(f, "clip.vision.block_count", (uint32_t)c->depth);
    wr_kv_u32(f, "clip.vision.embedding_length", (uint32_t)c->hidden);
    wr_kv_u32(f, "clip.vision.attention.head_count", (uint32_t)c->heads);
    wr_kv_u32(f, "clip.vision.feed_forward_length", (uint32_t)c->inter);
    wr_kv_u32(f, "clip.vision.patch_size", (uint32_t)c->patch_size);
    wr_kv_u32(f, "clip.vision.spatial_merge_size", (uint32_t)c->merge_size);
    wr_kv_u32(f, "clip.vision.projection_dim", (uint32_t)c->out_hidden);
    wr_kv_f32(f, "clip.vision.attention.layer_norm_epsilon", c->eps);

    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name);
        wr_u32(f, (uint32_t)ts[i].n_dims);
        for (int d = 0; d < ts[i].n_dims; d++) wr_u64(f, ts[i].ne[d]);
        wr_u32(f, GQ_F32);
        wr_u64(f, ts[i].rel_off);
    }

    long pos = ftell(f);
    long pad = (long)((((uint64_t)pos + align - 1) / align) * align) - pos;
    uint8_t z = 0;
    for (long p = 0; p < pad; p++) fwrite(&z, 1, 1, f);

    for (int i = 0; i < nt; i++) {
        fwrite(ts[i].data, 1, ts[i].nbytes, f);
        size_t rem = (((ts[i].nbytes + align - 1) / align) * align) - ts[i].nbytes;
        for (size_t p = 0; p < rem; p++) fwrite(&z, 1, 1, f);
    }
    fclose(f);
}

int main(void) {
    /* 1. Verify official Hy4-Flash config defaults */
    {
        Hy4VisionCfg d = hy4_vision_cfg_default();
        if (d.depth != 27 || d.hidden != 1152 || d.heads != 16 || d.head_dim != 72 ||
            d.inter != 4304 || d.patch_size != 16 || d.in_channels != 3 ||
            d.merge_size != 2 || d.proj_inter != 4608 || d.out_hidden != 3072 ||
            d.pos_grid_size != 128 || fabsf(d.eps - 1e-5f) > 1e-9f ||
            d.image_start_token_id != 120118 || d.image_end_token_id != 120119 ||
            d.image_token_id != 120120 || d.image_newline_token_id != 120121) {
            fprintf(stderr, "FAIL: default Hy4VisionCfg mismatch\n");
            return 1;
        }
        printf("[PASS] 1. Official Hy4-Flash config defaults & special token IDs\n");
    }

    /* Build tiny deterministic Hy4-Flash ViT + 2x2 merger:
     *   H=16, W=24, patch=4 -> ph=4, pw=6 (24 patches)
     *   merge=2             -> oh=2, ow=3 (6 merged tokens, or 8 with newline)
     *   pos_grid_size=5     -> exercises bilinear resampling (5x5 -> 4x6) */
    const int H = 16, W = 24;
    Hy4VisionCfg cfg = hy4_vision_cfg_default();
    cfg.depth         = 2;
    cfg.hidden        = 16;
    cfg.heads         = 4;
    cfg.head_dim      = 4;
    cfg.inter         = 24;
    cfg.patch_size    = 4;
    cfg.in_channels   = 3;
    cfg.merge_size    = 2;
    cfg.proj_inter    = 64; /* hidden * merge * merge */
    cfg.out_hidden    = 12;
    cfg.pos_grid_size = 5;
    cfg.eps           = 1e-5f;
    cfg.use_rope_2d   = 0;
    cfg.append_newline = 0;

    Hy4VisionBlock blocks[2];
    memset(blocks, 0, sizeof(blocks));

    /* Block 0: fused QKV */
    blocks[0].ln1_w = alloc_rand(cfg.hidden, 0.5f);
    blocks[0].ln1_b = alloc_rand(cfg.hidden, 0.2f);
    blocks[0].qkv_w = alloc_rand((size_t)3 * cfg.hidden * cfg.hidden, 0.3f);
    blocks[0].qkv_b = alloc_rand((size_t)3 * cfg.hidden, 0.1f);
    blocks[0].out_w = alloc_rand((size_t)cfg.hidden * cfg.hidden, 0.3f);
    blocks[0].out_b = alloc_rand(cfg.hidden, 0.1f);
    blocks[0].ln2_w = alloc_rand(cfg.hidden, 0.5f);
    blocks[0].ln2_b = alloc_rand(cfg.hidden, 0.2f);
    blocks[0].fc1_w = alloc_rand((size_t)cfg.inter * cfg.hidden, 0.3f);
    blocks[0].fc1_b = alloc_rand(cfg.inter, 0.1f);
    blocks[0].fc2_w = alloc_rand((size_t)cfg.hidden * cfg.inter, 0.3f);
    blocks[0].fc2_b = alloc_rand(cfg.hidden, 0.1f);

    /* Block 1: separate Q, K, V */
    blocks[1].ln1_w = alloc_rand(cfg.hidden, 0.5f);
    blocks[1].ln1_b = alloc_rand(cfg.hidden, 0.2f);
    blocks[1].q_w   = alloc_rand((size_t)cfg.hidden * cfg.hidden, 0.3f);
    blocks[1].q_b   = alloc_rand(cfg.hidden, 0.1f);
    blocks[1].k_w   = alloc_rand((size_t)cfg.hidden * cfg.hidden, 0.3f);
    blocks[1].k_b   = alloc_rand(cfg.hidden, 0.1f);
    blocks[1].v_w   = alloc_rand((size_t)cfg.hidden * cfg.hidden, 0.3f);
    blocks[1].v_b   = alloc_rand(cfg.hidden, 0.1f);
    blocks[1].out_w = alloc_rand((size_t)cfg.hidden * cfg.hidden, 0.3f);
    blocks[1].out_b = alloc_rand(cfg.hidden, 0.1f);
    blocks[1].ln2_w = alloc_rand(cfg.hidden, 0.5f);
    blocks[1].ln2_b = alloc_rand(cfg.hidden, 0.2f);
    blocks[1].fc1_w = alloc_rand((size_t)cfg.inter * cfg.hidden, 0.3f);
    blocks[1].fc1_b = alloc_rand(cfg.inter, 0.1f);
    blocks[1].fc2_w = alloc_rand((size_t)cfg.hidden * cfg.inter, 0.3f);
    blocks[1].fc2_b = alloc_rand(cfg.hidden, 0.1f);

    Hy4VisionTower vt;
    memset(&vt, 0, sizeof(vt));
    vt.cfg           = cfg;
    vt.patch_w       = alloc_rand((size_t)cfg.hidden * cfg.in_channels * cfg.patch_size * cfg.patch_size, 0.25f);
    vt.patch_b       = alloc_rand(cfg.hidden, 0.1f);
    vt.pos_embd      = alloc_rand((size_t)cfg.pos_grid_size * cfg.pos_grid_size * cfg.hidden, 0.2f);
    vt.blocks        = blocks;
    vt.mm_pre_norm_w = alloc_rand(cfg.hidden, 0.5f);
    vt.mm_0_w        = alloc_rand((size_t)cfg.proj_inter * cfg.hidden * cfg.merge_size * cfg.merge_size, 0.2f);
    vt.mm_0_b        = alloc_rand(cfg.proj_inter, 0.1f);
    vt.mm_1_w        = alloc_rand((size_t)cfg.out_hidden * cfg.proj_inter, 0.2f);
    vt.mm_1_b        = alloc_rand(cfg.out_hidden, 0.1f);
    float *nl_vec    = alloc_rand(cfg.out_hidden, 0.5f);

    float *rgb = alloc_rand((size_t)H * W * cfg.in_channels, 1.0f);

    /* 2. Forward pass (append_newline=0) vs double-precision reference */
    const int expected_tokens = (H / cfg.patch_size / 2) * (W / cfg.patch_size / 2);
    if (hy4_vision_n_output_tokens(&vt.cfg, H, W) != expected_tokens) {
        fprintf(stderr, "FAIL: hy4_vision_n_output_tokens=%d expected=%d\n",
                hy4_vision_n_output_tokens(&vt.cfg, H, W), expected_tokens);
        return 1;
    }

    float *out_no_nl  = (float *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(float));
    double *ref_no_nl = (double *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(double));
    int n_tokens = 0;
    if (hy4_vision_encode_rgb(&vt, rgb, H, W, out_no_nl, &n_tokens) != 0) {
        fprintf(stderr, "FAIL: hy4_vision_encode_rgb returned error\n");
        return 1;
    }
    if (n_tokens != expected_tokens) {
        fprintf(stderr, "FAIL: n_tokens=%d expected=%d\n", n_tokens, expected_tokens);
        return 1;
    }
    ref_forward(&vt, rgb, H, W, ref_no_nl);

    float max_err = 0.0f;
    for (int i = 0; i < expected_tokens * cfg.out_hidden; i++) {
        float err = fabsf(out_no_nl[i] - (float)ref_no_nl[i]);
        if (err > max_err) max_err = err;
    }
    if (max_err > 1e-5f) {
        fprintf(stderr, "FAIL: forward max_err=%.3e > 1e-5\n", max_err);
        return 1;
    }
    printf("[PASS] 2. Forward pass (no newline): n_tokens=%d == (%d/%d/2)*(%d/%d/2), max_err=%.3e\n",
           n_tokens, H, cfg.patch_size, W, cfg.patch_size, max_err);

    /* 3. Spatial merge order sensitivity check: perturb pixel in patch (py=3, px=4)
     *    which belongs to merged tile (oy=1, ox=2), sub-patch (ky=1, kx=0) */
    {
        float *rgb_p = (float *)malloc((size_t)H * W * cfg.in_channels * sizeof(float));
        memcpy(rgb_p, rgb, (size_t)H * W * cfg.in_channels * sizeof(float));
        /* py=3 -> iy=13, px=4 -> ix=17, channel=1 */
        rgb_p[((size_t)13 * W + 17) * cfg.in_channels + 1] += 2.5f;

        float *out_p  = (float *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(float));
        double *ref_p = (double *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(double));
        int nt_p = 0;
        if (hy4_vision_encode_rgb(&vt, rgb_p, H, W, out_p, &nt_p) != 0) {
            fprintf(stderr, "FAIL: perturbed encode failed\n");
            return 1;
        }
        ref_forward(&vt, rgb_p, H, W, ref_p);

        float perr = 0.0f, diff_from_base = 0.0f;
        for (int i = 0; i < expected_tokens * cfg.out_hidden; i++) {
            float e = fabsf(out_p[i] - (float)ref_p[i]);
            if (e > perr) perr = e;
            float d = fabsf(out_p[i] - out_no_nl[i]);
            if (d > diff_from_base) diff_from_base = d;
        }
        if (perr > 1e-5f || diff_from_base < 1e-4f) {
            fprintf(stderr, "FAIL: merge order check perr=%.3e diff=%.3e\n", perr, diff_from_base);
            return 1;
        }
        printf("[PASS] 3. Spatial 2x2 merge order sensitivity: perr=%.3e, delta=%.3e\n",
               perr, diff_from_base);
        free(rgb_p); free(out_p); free(ref_p);
    }

    /* 4. Per-row learned image_newline (append_newline=1) */
    const int oh = (H / cfg.patch_size) / cfg.merge_size;
    const int ow = (W / cfg.patch_size) / cfg.merge_size;
    const int expected_nl_tokens = oh * (ow + 1);
    vt.image_newline = nl_vec;
    vt.cfg.append_newline = 1;
    float *out_nl  = (float *)calloc((size_t)expected_nl_tokens * cfg.out_hidden, sizeof(float));
    double *ref_nl = (double *)calloc((size_t)expected_nl_tokens * cfg.out_hidden, sizeof(double));
    int nt_nl = 0;
    if (hy4_vision_encode_rgb(&vt, rgb, H, W, out_nl, &nt_nl) != 0 || nt_nl != expected_nl_tokens) {
        fprintf(stderr, "FAIL: newline encode nt=%d expected=%d\n", nt_nl, expected_nl_tokens);
        return 1;
    }
    ref_forward(&vt, rgb, H, W, ref_nl);
    float nl_err = 0.0f;
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            for (int d = 0; d < cfg.out_hidden; d++) {
                float a = out_nl[(oy * (ow + 1) + ox) * cfg.out_hidden + d];
                float b = out_no_nl[(oy * ow + ox) * cfg.out_hidden + d];
                if (a != b) {
                    fprintf(stderr, "FAIL: non-newline token mismatch at (%d,%d,%d)\n", oy, ox, d);
                    return 1;
                }
            }
        }
        for (int d = 0; d < cfg.out_hidden; d++) {
            float got = out_nl[(oy * (ow + 1) + ow) * cfg.out_hidden + d];
            if (got != nl_vec[d]) {
                fprintf(stderr, "FAIL: newline embedding mismatch at row %d dim %d\n", oy, d);
                return 1;
            }
        }
    }
    for (int i = 0; i < expected_nl_tokens * cfg.out_hidden; i++) {
        float e = fabsf(out_nl[i] - (float)ref_nl[i]);
        if (e > nl_err) nl_err = e;
    }
    if (nl_err > 1e-5f) {
        fprintf(stderr, "FAIL: newline max_err=%.3e\n", nl_err);
        return 1;
    }
    printf("[PASS] 4. Per-row image_newline: n_tokens=%d == %d*(%d+1), max_err=%.3e\n",
           nt_nl, oh, ow, nl_err);

    /* 5. Optional 2D RoPE mode */
    {
        vt.cfg.append_newline = 0;
        vt.cfg.use_rope_2d    = 1;
        float *out_rope  = (float *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(float));
        double *ref_rope = (double *)calloc((size_t)expected_tokens * cfg.out_hidden, sizeof(double));
        int nt_r = 0;
        if (hy4_vision_encode_rgb(&vt, rgb, H, W, out_rope, &nt_r) != 0 || nt_r != expected_tokens) {
            fprintf(stderr, "FAIL: 2D RoPE encode failed\n");
            return 1;
        }
        ref_forward(&vt, rgb, H, W, ref_rope);
        float r_err = 0.0f, r_diff = 0.0f;
        for (int i = 0; i < expected_tokens * cfg.out_hidden; i++) {
            float e = fabsf(out_rope[i] - (float)ref_rope[i]);
            if (e > r_err) r_err = e;
            float d = fabsf(out_rope[i] - out_no_nl[i]);
            if (d > r_diff) r_diff = d;
        }
        if (r_err > 1e-5f || r_diff < 1e-4f) {
            fprintf(stderr, "FAIL: 2D RoPE r_err=%.3e r_diff=%.3e\n", r_err, r_diff);
            return 1;
        }
        printf("[PASS] 5. Optional 2D RoPE mode: max_err=%.3e, diff_vs_norope=%.3e\n", r_err, r_diff);
        free(out_rope); free(ref_rope);
        vt.cfg.use_rope_2d = 0;
    }

    /* 6. GGUF v3 round-trip load & bit-exact match */
    {
        const char *tmp_path = "test_hy4_vision_tmp.gguf";
        vt.cfg.append_newline = 1;
        write_test_gguf(tmp_path, &vt);

        Hy4VisionTower loaded;
        if (hy4_vision_load_gguf(&loaded, tmp_path) != 0) {
            remove(tmp_path);
            fprintf(stderr, "FAIL: hy4_vision_load_gguf failed\n");
            return 1;
        }
        float *out_gguf = (float *)calloc((size_t)expected_nl_tokens * cfg.out_hidden, sizeof(float));
        int nt_g = 0;
        if (hy4_vision_encode_rgb(&loaded, rgb, H, W, out_gguf, &nt_g) != 0 ||
            nt_g != expected_nl_tokens) {
            hy4_vision_free(&loaded);
            remove(tmp_path);
            fprintf(stderr, "FAIL: GGUF-loaded encode failed\n");
            return 1;
        }
        float g_err = 0.0f;
        for (int i = 0; i < expected_nl_tokens * cfg.out_hidden; i++) {
            float e = fabsf(out_gguf[i] - out_nl[i]);
            if (e > g_err) g_err = e;
        }
        hy4_vision_free(&loaded);
        remove(tmp_path);
        free(out_gguf);
        if (g_err != 0.0f) {
            fprintf(stderr, "FAIL: GGUF round-trip g_err=%.3e != 0\n", g_err);
            return 1;
        }
        printf("[PASS] 6. GGUF v3 round-trip load: bit-exact match (max_err=0)\n");
    }

    /* 7. Invalid dimensions rejected */
    {
        int bad_n = 0;
        if (hy4_vision_encode_rgb(&vt, rgb, 14, 24, out_no_nl, &bad_n) == 0 ||
            hy4_vision_encode_rgb(&vt, rgb, 12, 24, out_no_nl, &bad_n) == 0 ||
            hy4_vision_n_output_tokens(&vt.cfg, 12, 24) != -1) {
            fprintf(stderr, "FAIL: invalid dimensions were not rejected\n");
            return 1;
        }
        printf("[PASS] 7. Invalid image dimensions rejected cleanly\n");
    }

    /* Cleanup */
    for (int b = 0; b < 2; b++) {
        free((void *)blocks[b].ln1_w); free((void *)blocks[b].ln1_b);
        free((void *)blocks[b].qkv_w); free((void *)blocks[b].qkv_b);
        free((void *)blocks[b].q_w);   free((void *)blocks[b].q_b);
        free((void *)blocks[b].k_w);   free((void *)blocks[b].k_b);
        free((void *)blocks[b].v_w);   free((void *)blocks[b].v_b);
        free((void *)blocks[b].out_w); free((void *)blocks[b].out_b);
        free((void *)blocks[b].ln2_w); free((void *)blocks[b].ln2_b);
        free((void *)blocks[b].fc1_w); free((void *)blocks[b].fc1_b);
        free((void *)blocks[b].fc2_w); free((void *)blocks[b].fc2_b);
    }
    free((void *)vt.patch_w); free((void *)vt.patch_b); free((void *)vt.pos_embd);
    free((void *)vt.mm_pre_norm_w);
    free((void *)vt.mm_0_w); free((void *)vt.mm_0_b);
    free((void *)vt.mm_1_w); free((void *)vt.mm_1_b);
    free(nl_vec); free(rgb);
    free(out_no_nl); free(ref_no_nl); free(out_nl); free(ref_nl);

    printf("ALL HY4 VISION TESTS PASSED (7/7)\n");
    return 0;
}
