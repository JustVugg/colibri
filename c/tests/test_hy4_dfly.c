/* test_hy4_dfly.c -- Unit tests for Hy4-Flash DFly2 Speculative Drafter (c/hy4_dfly.h).
 *
 * Verifies:
 *   1. Fusion head (enorm/hnorm/eh/gate) exact numerical output vs double-precision reference.
 *   2. Correction block (hnorm/enorm/gate/up/down) + confidence head exact numerical output.
 *   3. End-to-end hy_v4_next_dfly GGUF v3 loader (92 tensors, Q8_0 matrices + F32 norms/sinks/conf),
 *      5-layer MLA forward + multi-step draft + confidence early-stop + external/internal KV modes.
 *   4. Lossless greedy verify + O(1) KV rollback invariance across 0 / partial / full acceptance
 *      and a 20-token speculative vs plain greedy equivalence simulation.
 *   5. Compressed DSA indexer (kpool=4) selection normalizer.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "../hy4_dfly.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); g_fail++; } \
} while (0)

/* Deterministic PRNG (xorshift32) */
static uint32_t rng_state = 0x12345678u;
static float rng_f32(float scale) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static void fill_rand(float *p, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f32(scale);
}

/* F32 -> F16 encoder for Q8_0 block scales in synthetic GGUF fixture */
static uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

/* Quantize float rows [rows, cols] (cols % 32 == 0) into Q8_0 blocks (34 bytes per 32 floats) */
static uint8_t *quantize_q8_0(const float *src, int rows, int cols, size_t *out_bytes) {
    int nb = cols / 32;
    size_t rb = (size_t)nb * 34u;
    size_t total = (size_t)rows * rb;
    uint8_t *dst = (uint8_t *)calloc(total, 1);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            const float *x = src + (size_t)r * (size_t)cols + (size_t)b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(x[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            uint16_t d16 = f32_to_f16(d);
            float d_eff = gq_f16(d16);
            float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            uint8_t *blk = dst + (size_t)r * rb + (size_t)b * 34u;
            memcpy(blk, &d16, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(x[i] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qs[i] = (int8_t)v;
            }
        }
    }
    *out_bytes = total;
    return dst;
}

/* --------------------------------------------------- Reference math helpers -- */

static void ref_rms_norm(double *out, const float *x, const float *w, int n, double eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; i++) out[i] = (double)x[i] * inv * (double)w[i];
}

/* ------------------------------------------- Test 1: Fusion Head exactness --- */

static void test_fusion_head(void) {
    const int D = 64;
    const float eps = 1e-5f;
    rng_state = 0x11112222u;

    Hy4DflyModel m;
    memset(&m, 0, sizeof(m));
    m.cfg.n_embd = D;
    m.cfg.norm_rms_eps = eps;

    float *e0    = (float *)malloc((size_t)D * sizeof(float));
    float *h_t   = (float *)malloc((size_t)D * sizeof(float));
    float *enorm = (float *)malloc((size_t)D * sizeof(float));
    float *hnorm = (float *)malloc((size_t)D * sizeof(float));
    float *eh    = (float *)malloc((size_t)(2 * D * D) * sizeof(float));
    float *gate  = (float *)malloc((size_t)D * sizeof(float));
    float *out   = (float *)malloc((size_t)D * sizeof(float));

    fill_rand(e0,    (size_t)D, 1.0f);
    fill_rand(h_t,   (size_t)D, 1.0f);
    fill_rand(enorm, (size_t)D, 0.5f);
    fill_rand(hnorm, (size_t)D, 0.5f);
    fill_rand(eh,    (size_t)(2 * D * D), 0.2f);
    fill_rand(gate,  (size_t)D, 0.8f);

    m.dfly_fusion_enorm = enorm;
    m.dfly_fusion_hnorm = hnorm;
    m.dfly_fusion_eh.data = (uint8_t *)eh;
    m.dfly_fusion_eh.type = GQ_F32;
    m.dfly_fusion_eh.ne[0] = 2 * D;
    m.dfly_fusion_eh.ne[1] = D;
    m.dfly_fusion_gate  = gate;

    int rc = hy4_dfly_fusion_slot0(&m, e0, h_t, out, NULL);
    CHECK(rc == 0, "fusion_slot0 returns 0");

    /* Double-precision reference: [E, H] order, raw gate vector */
    double ref_in[128];
    ref_rms_norm(ref_in,     e0,  enorm, D, (double)eps);
    ref_rms_norm(ref_in + D, h_t, hnorm, D, (double)eps);

    double max_err = 0.0;
    for (int o = 0; o < D; o++) {
        double dot = 0.0;
        for (int i = 0; i < 2 * D; i++) {
            dot += (double)eh[(size_t)o * (size_t)(2 * D) + (size_t)i] * ref_in[i];
        }
        double ref_y = (double)e0[o] + dot * (double)gate[o];
        double err = fabs((double)out[o] - ref_y);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-5, "fusion_slot0 exact match vs double-precision reference");

    free(e0); free(h_t); free(enorm); free(hnorm); free(eh); free(gate); free(out);
}

/* --------------------------------- Test 2: Correction + Confidence exactness - */

static void test_correction_and_confidence(void) {
    const int D = 64;
    const int C = 96;
    const float eps = 1e-5f;
    rng_state = 0x33334444u;

    Hy4DflyModel m;
    memset(&m, 0, sizeof(m));
    m.cfg.n_embd = D;
    m.cfg.hidden_correction_length = C;
    m.cfg.norm_rms_eps = eps;

    float *h      = (float *)malloc((size_t)D * sizeof(float));
    float *e_prev = (float *)malloc((size_t)D * sizeof(float));
    float *hnorm  = (float *)malloc((size_t)D * sizeof(float));
    float *enorm  = (float *)malloc((size_t)D * sizeof(float));
    float *w_gate = (float *)malloc((size_t)(2 * D * C) * sizeof(float));
    float *w_up   = (float *)malloc((size_t)(2 * D * C) * sizeof(float));
    float *w_down = (float *)malloc((size_t)(C * D) * sizeof(float));
    float *w_conf = (float *)malloc((size_t)D * sizeof(float));
    float *out    = (float *)malloc((size_t)D * sizeof(float));

    fill_rand(h,      (size_t)D, 1.0f);
    fill_rand(e_prev, (size_t)D, 1.0f);
    fill_rand(hnorm,  (size_t)D, 0.5f);
    fill_rand(enorm,  (size_t)D, 0.5f);
    fill_rand(w_gate, (size_t)(2 * D * C), 0.15f);
    fill_rand(w_up,   (size_t)(2 * D * C), 0.15f);
    fill_rand(w_down, (size_t)(C * D), 0.15f);
    fill_rand(w_conf, (size_t)D, 0.3f);
    float b_conf = 0.275f;

    m.dfly_correction_hnorm = hnorm;
    m.dfly_correction_enorm = enorm;
    m.dfly_correction_gate.data = (uint8_t *)w_gate; m.dfly_correction_gate.type = GQ_F32;
    m.dfly_correction_up.data   = (uint8_t *)w_up;   m.dfly_correction_up.type   = GQ_F32;
    m.dfly_correction_down.data = (uint8_t *)w_down; m.dfly_correction_down.type = GQ_F32;
    m.dfly_confidence   = w_conf;
    m.dfly_confidence_b = b_conf;

    int rc = hy4_dfly_correction_step(&m, h, e_prev, out);
    CHECK(rc == 0, "correction_step returns 0");

    /* Double-precision reference: [H, E] order + SwiGLU + residual */
    double corr_in[128];
    ref_rms_norm(corr_in,     h,      hnorm, D, (double)eps);
    ref_rms_norm(corr_in + D, e_prev, enorm, D, (double)eps);

    double mid[96];
    for (int c = 0; c < C; c++) {
        double g = 0.0, u = 0.0;
        for (int i = 0; i < 2 * D; i++) {
            g += (double)w_gate[(size_t)c * (size_t)(2 * D) + (size_t)i] * corr_in[i];
            u += (double)w_up  [(size_t)c * (size_t)(2 * D) + (size_t)i] * corr_in[i];
        }
        double silu_g = g / (1.0 + exp(-g));
        mid[c] = silu_g * u;
    }

    double max_err = 0.0;
    double ref_h_corr[64];
    for (int o = 0; o < D; o++) {
        double d = 0.0;
        for (int c = 0; c < C; c++) {
            d += (double)w_down[(size_t)o * (size_t)C + (size_t)c] * mid[c];
        }
        ref_h_corr[o] = (double)h[o] + d;
        double err = fabs((double)out[o] - ref_h_corr[o]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-5, "correction_step exact match vs double-precision reference");

    /* Confidence head */
    float conf = hy4_dfly_confidence_score(&m, out);
    double acc = (double)b_conf;
    for (int i = 0; i < D; i++) acc += (double)w_conf[i] * ref_h_corr[i];
    double ref_conf = 1.0 / (1.0 + exp(-acc));
    CHECK(fabs((double)conf - ref_conf) < 1e-5, "confidence_score exact match vs reference");

    free(h); free(e_prev); free(hnorm); free(enorm);
    free(w_gate); free(w_up); free(w_down); free(w_conf); free(out);
}

/* ---------------------------------- Minimal GGUF v3 writer for Test 3 ------- */

typedef struct {
    char     name[96];
    int      type;
    int      ndims;
    uint64_t ne[3];
    uint8_t *bytes;
    size_t   nbytes;
    uint64_t rel_off;
} SynthTensor;

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void wr_u8(FILE *f, uint8_t v)   { fwrite(&v, 1, 1, f); }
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
static void wr_kv_bool(FILE *f, const char *k, uint8_t v) {
    wr_str(f, k); wr_u32(f, GGUF_T_BOOL); wr_u8(f, v);
}
static void wr_kv_str(FILE *f, const char *k, const char *v) {
    wr_str(f, k); wr_u32(f, GGUF_T_STRING); wr_str(f, v);
}
static void wr_kv_u32_arr(FILE *f, const char *k, const uint32_t *a, uint64_t n) {
    wr_str(f, k); wr_u32(f, GGUF_T_ARRAY); wr_u32(f, GGUF_T_U32); wr_u64(f, n);
    for (uint64_t i = 0; i < n; i++) wr_u32(f, a[i]);
}

static void add_f32_tensor(SynthTensor *arr, int *cnt, const char *name,
                           int ndims, uint64_t n0, uint64_t n1, float scale, float bias) {
    SynthTensor *t = &arr[(*cnt)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type   = GQ_F32;
    t->ndims  = ndims;
    t->ne[0]  = n0; t->ne[1] = n1; t->ne[2] = 1;
    size_t numel = (size_t)(n0 * n1);
    float *buf = (float *)malloc(numel * sizeof(float));
    for (size_t i = 0; i < numel; i++) buf[i] = bias + rng_f32(scale);
    t->bytes  = (uint8_t *)buf;
    t->nbytes = numel * sizeof(float);
}

static void add_q8_tensor(SynthTensor *arr, int *cnt, const char *name,
                          int ndims, uint64_t n0, uint64_t n1, uint64_t n2, float scale) {
    SynthTensor *t = &arr[(*cnt)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type   = GQ_Q8_0;
    t->ndims  = ndims;
    t->ne[0]  = n0; t->ne[1] = n1; t->ne[2] = n2;
    int rows = (int)(n1 * n2);
    int cols = (int)n0;
    float *tmp = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    fill_rand(tmp, (size_t)rows * (size_t)cols, scale);
    t->bytes = quantize_q8_0(tmp, rows, cols, &t->nbytes);
    free(tmp);
}

static int write_synth_dfly_gguf(const char *path, int n_layer, int D, int F, int H,
                                 int Rq, int Rkv, int Dn, int Dr, int Dv, int C,
                                 int mask_id) {
    const int Dqk = Dn + Dr;
    SynthTensor tensors[128];
    int nt = 0;
    char name[96];

    for (int i = 0; i < n_layer; i++) {
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)D, 1, 0.05f, 1.0f);
        snprintf(name, sizeof(name), "blk.%d.attn_q_a.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)D, (uint64_t)Rq, 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_q_a_norm.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)Rq, 1, 0.05f, 1.0f);
        snprintf(name, sizeof(name), "blk.%d.attn_q_b.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)Rq, (uint64_t)(H * Dqk), 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_kv_a_mqa.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)D, (uint64_t)(Rkv + Dr), 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_kv_a_norm.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)Rkv, 1, 0.05f, 1.0f);
        snprintf(name, sizeof(name), "blk.%d.attn_k_b.weight", i);
        add_q8_tensor(tensors, &nt, name, 3, (uint64_t)Dn, (uint64_t)Rkv, (uint64_t)H, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_v_b.weight", i);
        add_q8_tensor(tensors, &nt, name, 3, (uint64_t)Rkv, (uint64_t)Dv, (uint64_t)H, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_sinks.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)H, 1, 0.2f, 0.0f);
        snprintf(name, sizeof(name), "blk.%d.attn_gate.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)D, (uint64_t)(H * Dv), 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)(H * Dv), (uint64_t)D, 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.post_attention_norm.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)D, 1, 0.05f, 1.0f);
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        add_f32_tensor(tensors, &nt, name, 1, (uint64_t)D, 1, 0.05f, 1.0f);
        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)D, (uint64_t)F, 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)D, (uint64_t)F, 1, 0.1f);
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", i);
        add_q8_tensor(tensors, &nt, name, 2, (uint64_t)F, (uint64_t)D, 1, 0.1f);
    }

    add_f32_tensor(tensors, &nt, "output_norm.weight",           1, (uint64_t)D, 1, 0.05f, 1.0f);
    add_f32_tensor(tensors, &nt, "dfly_fusion_enorm.weight",     1, (uint64_t)D, 1, 0.05f, 1.0f);
    add_f32_tensor(tensors, &nt, "dfly_fusion_hnorm.weight",     1, (uint64_t)D, 1, 0.05f, 1.0f);
    add_q8_tensor (tensors, &nt, "dfly_fusion_eh.weight",        2, (uint64_t)(2 * D), (uint64_t)D, 1, 0.1f);
    add_f32_tensor(tensors, &nt, "dfly_fusion_gate.weight",      1, (uint64_t)D, 1, 0.1f, 0.5f);
    add_f32_tensor(tensors, &nt, "dfly_correction_hnorm.weight", 1, (uint64_t)D, 1, 0.05f, 1.0f);
    add_f32_tensor(tensors, &nt, "dfly_correction_enorm.weight", 1, (uint64_t)D, 1, 0.05f, 1.0f);
    add_q8_tensor (tensors, &nt, "dfly_correction_gate.weight",  2, (uint64_t)(2 * D), (uint64_t)C, 1, 0.1f);
    add_q8_tensor (tensors, &nt, "dfly_correction_up.weight",    2, (uint64_t)(2 * D), (uint64_t)C, 1, 0.1f);
    add_q8_tensor (tensors, &nt, "dfly_correction_down.weight",  2, (uint64_t)C, (uint64_t)D, 1, 0.1f);
    add_f32_tensor(tensors, &nt, "dfly_confidence.weight",       2, (uint64_t)D, 1, 0.1f, 0.0f);
    add_f32_tensor(tensors, &nt, "dfly_confidence.bias",         1, 1, 1, 0.0f, 0.25f);

    /* Compute 32-byte aligned offsets */
    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        off = (off + 31ull) & ~31ull;
        tensors[i].rel_off = off;
        off += (uint64_t)tensors[i].nbytes;
    }

    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    const uint32_t kv_layers[5] = { 25, 29, 33, 37, 41 };
    const uint32_t mrope[3]     = { (uint32_t)(Dr / 2), 0, 0 };

    fwrite("GGUF", 1, 4, f);
    wr_u32(f, 3);               /* version 3 */
    wr_u64(f, (uint64_t)nt);    /* 92 tensors for n_layer=5 */
    wr_u64(f, 28);              /* 28 KV entries */

    wr_kv_str (f, "general.architecture", "hy_v4_next_dfly");
    wr_kv_u32 (f, "hy_v4_next_dfly.schema_version", 1);
    wr_kv_u32 (f, "hy_v4_next_dfly.dflash_block_size", HY4_DFLY_K + 1);
    wr_kv_bool(f, "hy_v4_next_dfly.attention.causal", 1);
    wr_kv_u32 (f, "hy_v4_next_dfly.block_count", (uint32_t)n_layer);
    wr_kv_u32 (f, "hy_v4_next_dfly.context_length", 4096);
    wr_kv_u32 (f, "hy_v4_next_dfly.embedding_length", (uint32_t)D);
    wr_kv_u32 (f, "hy_v4_next_dfly.feed_forward_length", (uint32_t)F);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.head_count", (uint32_t)H);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.head_count_kv", 1);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.q_lora_rank", (uint32_t)Rq);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.kv_lora_rank", (uint32_t)Rkv);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.key_length", (uint32_t)(Rkv + Dr));
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.value_length", (uint32_t)Rkv);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.key_length_mla", (uint32_t)Dqk);
    wr_kv_u32 (f, "hy_v4_next_dfly.attention.value_length_mla", (uint32_t)Dv);
    wr_kv_u32 (f, "hy_v4_next_dfly.rope.dimension_count", (uint32_t)Dr);
    wr_kv_f32 (f, "hy_v4_next_dfly.rope.freq_base", 10000.0f);
    wr_kv_f32 (f, "hy_v4_next_dfly.attention.layer_norm_rms_epsilon", 1e-5f);
    wr_kv_u32_arr(f, "hy_v4_next_dfly.target_kv_layers", kv_layers, (uint64_t)n_layer);
    wr_kv_u32_arr(f, "hy_v4_next_dfly.target_index_layers", kv_layers, (uint64_t)n_layer);
    wr_kv_u32 (f, "hy_v4_next_dfly.target_index_top_k", 16);
    wr_kv_u32 (f, "hy_v4_next_dfly.hidden_correction_length", (uint32_t)C);
    wr_kv_bool(f, "hy_v4_next_dfly.has_confidence_head", 1);
    wr_kv_str (f, "hy_v4_next_dfly.mtp_fusion", "slot0");
    wr_kv_str (f, "hy_v4_next_dfly.rope_layout", "norm_adjacent");
    wr_kv_u32_arr(f, "hy_v4_next_dfly.source_mrope_sections", mrope, 3);
    wr_kv_u32 (f, "tokenizer.ggml.mask_token_id", (uint32_t)mask_id);

    for (int i = 0; i < nt; i++) {
        wr_str(f, tensors[i].name);
        wr_u32(f, (uint32_t)tensors[i].ndims);
        for (int d = 0; d < tensors[i].ndims; d++) wr_u64(f, tensors[i].ne[d]);
        wr_u32(f, (uint32_t)tensors[i].type);
        wr_u64(f, tensors[i].rel_off);
    }

    long cur = ftell(f);
    long data_start = (cur + 31L) & ~31L;
    for (long p = cur; p < data_start; p++) wr_u8(f, 0);

    uint64_t written = 0;
    for (int i = 0; i < nt; i++) {
        while (written < tensors[i].rel_off) { wr_u8(f, 0); written++; }
        fwrite(tensors[i].bytes, 1, tensors[i].nbytes, f);
        written += (uint64_t)tensors[i].nbytes;
        free(tensors[i].bytes);
    }
    fclose(f);
    return nt;
}

/* --------------------- Test 3: GGUF loader + multi-step draft + early-stop --- */

static void test_gguf_and_draft_loop(void) {
    const int n_layer = 5;
    const int D = 64, F = 96, H = 2, Rq = 32, Rkv = 32, Dn = 32, Dr = 32, Dv = 32, C = 64;
    const int V = 128, mask_id = 127;
    const char *tmp_path = "tmp_test_hy4_dfly_q8.gguf";
    rng_state = 0x55556666u;

    int nt = write_synth_dfly_gguf(tmp_path, n_layer, D, F, H, Rq, Rkv, Dn, Dr, Dv, C, mask_id);
    CHECK(nt == 92, "synthetic GGUF wrote all 92 schema v1 tensors (5x16 + 12)");

    Hy4DflyModel m;
    int rc = hy4_dfly_load_gguf(&m, tmp_path, 32);
    remove(tmp_path);
    if (rc != 0) fprintf(stderr, "load_gguf err: %s\n", m.err);
    CHECK(rc == 0, "hy4_dfly_load_gguf loaded Q8_0+F32 GGUF cleanly");
    CHECK(m.cfg.n_layer == 5 && m.cfg.n_embd == D && m.cfg.n_head == H && m.cfg.mask_token_id == mask_id,
          "hy4_dfly_load_gguf parsed all hyperparameters");
    CHECK(m.cfg.target_kv_layers[0] == 25 && m.cfg.target_kv_layers[4] == 41,
          "hy4_dfly_load_gguf parsed target_kv_layers {25,29,33,37,41}");

    /* Bind borrowed target tok_embd & lm_head */
    float *tok_embd = (float *)malloc((size_t)(V * D) * sizeof(float));
    float *lm_head  = (float *)malloc((size_t)(V * D) * sizeof(float));
    float *h_target = (float *)malloc((size_t)D * sizeof(float));
    fill_rand(tok_embd, (size_t)(V * D), 0.5f);
    fill_rand(lm_head,  (size_t)(V * D), 0.5f);
    fill_rand(h_target, (size_t)D, 0.8f);

    CHECK(hy4_dfly_bind_target(&m, tok_embd, GQ_F32, lm_head, GQ_F32, V) == 0,
          "hy4_dfly_bind_target succeeded");

    /* Run 5-token draft at pos=0 (standalone internal KV cache) */
    int32_t drafts0[HY4_DFLY_K];
    float   confs0[HY4_DFLY_K];
    int nd0 = hy4_dfly_draft(&m, h_target, 7, 0, HY4_DFLY_K, drafts0, confs0);
    CHECK(nd0 == HY4_DFLY_K, "hy4_dfly_draft produced K=5 draft tokens at pos=0");
    CHECK(m.kv_len == 1, "standalone KV cache advanced to len=1");
    for (int i = 0; i < HY4_DFLY_K; i++) {
        CHECK(drafts0[i] >= 0 && drafts0[i] < V, "draft token in [0, V)");
        CHECK(isfinite(confs0[i]) && confs0[i] > 0.0f && confs0[i] < 1.0f, "confidence in (0, 1)");
    }

    /* Determinism check after O(1) rollback to pos=0 */
    hy4_dfly_kv_rollback(&m, 0);
    CHECK(m.kv_len == 0, "hy4_dfly_kv_rollback reset kv_len to 0");
    int32_t drafts0_rep[HY4_DFLY_K];
    float   confs0_rep[HY4_DFLY_K];
    int nd0_rep = hy4_dfly_draft(&m, h_target, 7, 0, HY4_DFLY_K, drafts0_rep, confs0_rep);
    CHECK(nd0_rep == HY4_DFLY_K, "re-draft after rollback produced K=5 tokens");
    int same = 1;
    for (int i = 0; i < HY4_DFLY_K; i++) {
        if (drafts0[i] != drafts0_rep[i] || fabsf(confs0[i] - confs0_rep[i]) > 1e-6f) same = 0;
    }
    CHECK(same, "draft output is 100% deterministic after O(1) KV rollback");

    /* Test external target K-storage mode (zero draft KV cache) */
    float *ext_k = (float *)malloc((size_t)(4 * (Rkv + Dr)) * sizeof(float));
    fill_rand(ext_k, (size_t)(4 * (Rkv + Dr)), 0.3f);
    Hy4DflyTargetKCtx tctx;
    memset(&tctx, 0, sizeof(tctx));
    for (int il = 0; il < n_layer; il++) {
        tctx.k_rows[il] = ext_k;
        tctx.n_ctx[il]  = 4;
    }
    int32_t drafts_ext[HY4_DFLY_K];
    float   confs_ext[HY4_DFLY_K];
    int nd_ext = hy4_dfly_draft_with_ctx(&m, h_target, 11, 4, HY4_DFLY_K, &tctx, drafts_ext, confs_ext);
    CHECK(nd_ext == HY4_DFLY_K, "hy4_dfly_draft_with_ctx produced K=5 tokens with external target K-storage");

    /* Test confidence early-stop */
    m.conf_threshold = 0.9999f;
    int nd_stop = hy4_dfly_draft(&m, h_target, 7, 1, HY4_DFLY_K, drafts0, confs0);
    CHECK(nd_stop < HY4_DFLY_K, "confidence early-stop halted drafting when conf < threshold");
    m.conf_threshold = 0.0f;

    free(ext_k);
    free(tok_embd); free(lm_head); free(h_target);
    hy4_dfly_free(&m);
}

/* --------- Test 4: Lossless greedy verify + O(1) rollback invariance -------- */

static void make_target_logits_row(float *row, int vocab, int32_t winner, uint32_t seed) {
    rng_state = seed;
    for (int i = 0; i < vocab; i++) row[i] = rng_f32(1.0f);
    row[winner] = 5.0f; /* strict unique argmax */
}

static void test_verify_and_rollback(void) {
    const int vocab = 64;
    const int k = HY4_DFLY_K;
    float logits[(HY4_DFLY_K + 1) * 64];
    int32_t drafts[HY4_DFLY_K] = { 10, 20, 30, 40, 50 };

    /* Case A: 0 acceptance (mismatch at slot 0) */
    make_target_logits_row(logits + 0 * vocab, vocab, 11, 0xA01u);
    make_target_logits_row(logits + 1 * vocab, vocab, 20, 0xA02u);
    make_target_logits_row(logits + 2 * vocab, vocab, 30, 0xA03u);
    make_target_logits_row(logits + 3 * vocab, vocab, 40, 0xA04u);
    make_target_logits_row(logits + 4 * vocab, vocab, 50, 0xA05u);
    make_target_logits_row(logits + 5 * vocab, vocab, 60, 0xA06u);
    int n_acc = -1; int32_t bonus = -1;
    int committed = hy4_dfly_verify(drafts, k, logits, vocab, &n_acc, &bonus);
    CHECK(committed == 1 && n_acc == 0 && bonus == 11, "verify 0-accept: n_acc=0, bonus=11, committed=1");
    CHECK(hy4_dfly_verify_kv_len(12, n_acc) == 13, "verify 0-accept rollback KV len = pos + 1");

    /* Case B: partial acceptance at every index j = 1..k-1 */
    for (int j = 1; j < k; j++) {
        for (int i = 0; i <= k; i++) {
            int32_t want = (i < j) ? drafts[i] : (i == j ? (int32_t)(drafts[i] + 3) : 61);
            make_target_logits_row(logits + i * vocab, vocab, want, (uint32_t)(0xB00u + j * 16 + i));
        }
        n_acc = -1; bonus = -1;
        committed = hy4_dfly_verify(drafts, k, logits, vocab, &n_acc, &bonus);
        CHECK(committed == j + 1 && n_acc == j && bonus == drafts[j] + 3,
              "verify partial-accept: exact n_acc, bonus_tok, committed");
        CHECK(hy4_dfly_verify_kv_len(12, n_acc) == 12 + j + 1,
              "verify partial-accept rollback KV len = pos + n_acc + 1");
    }

    /* Case C: full acceptance (all k=5 match + free bonus token from row k) */
    for (int i = 0; i < k; i++) {
        make_target_logits_row(logits + i * vocab, vocab, drafts[i], (uint32_t)(0xC00u + i));
    }
    make_target_logits_row(logits + k * vocab, vocab, 63, 0xC99u);
    n_acc = -1; bonus = -1;
    committed = hy4_dfly_verify(drafts, k, logits, vocab, &n_acc, &bonus);
    CHECK(committed == k + 1 && n_acc == k && bonus == 63,
          "verify full-accept: n_acc=5, bonus=63, committed=6");
    CHECK(hy4_dfly_verify_kv_len(12, n_acc) == 18,
          "verify full-accept rollback KV len = pos + 6");

    /* Case D: k=0 plain decode step */
    make_target_logits_row(logits, vocab, 42, 0xD00u);
    n_acc = -1; bonus = -1;
    committed = hy4_dfly_verify(NULL, 0, logits, vocab, &n_acc, &bonus);
    CHECK(committed == 1 && n_acc == 0 && bonus == 42, "verify k=0 plain step: n_acc=0, bonus=42");

    /* Case E: 20-token speculative vs plain greedy autoregressive equivalence */
    int32_t ground_truth[24];
    for (int t = 0; t < 24; t++) ground_truth[t] = (int32_t)((t * 17 + 5) % vocab);

    int32_t spec_out[24];
    int pos = 0;
    int step = 0;
    while (pos < 20) {
        int rem = 20 - pos;
        int cur_k = rem - 1 < k ? rem - 1 : k;
        /* Mix 0-accept, partial-accept, and full-accept drafts across steps */
        int match_len = (step % 3 == 0) ? 0 : (step % 3 == 1 ? (cur_k > 2 ? 2 : cur_k) : cur_k);
        int32_t prop[HY4_DFLY_K];
        for (int i = 0; i < cur_k; i++) {
            prop[i] = (i < match_len) ? ground_truth[pos + i] : (int32_t)((ground_truth[pos + i] + 1) % vocab);
        }
        for (int i = 0; i <= cur_k; i++) {
            make_target_logits_row(logits + i * vocab, vocab, ground_truth[pos + i], (uint32_t)(0xE000u + pos * 8 + i));
        }
        int na = 0; int32_t bt = 0;
        int c = hy4_dfly_verify(prop, cur_k, logits, vocab, &na, &bt);
        for (int i = 0; i < na; i++) spec_out[pos + i] = prop[i];
        spec_out[pos + na] = bt;
        pos = hy4_dfly_verify_kv_len(pos, na);
        CHECK(c == na + 1, "spec simulation committed == n_accepted + 1");
        step++;
    }
    int eq = 1;
    for (int t = 0; t < 20; t++) {
        if (spec_out[t] != ground_truth[t]) eq = 0;
    }
    CHECK(eq, "20-token speculative loop is 100% greedy-identical to plain decoding");
}

/* --------------------- Test 5: DSA indexer selection normalizer -------------- */

static void test_normalize_selection(void) {
    /* p = 18 -> g = 4 (own group covers 16, 17, 18); S = 12 -> H = 12/4 - 1 = 2 history groups */
    int32_t gids[4]    = { 3, 1, 2, 0 };
    float   gscores[4] = { 0.5f, 0.9f, 0.9f, 0.1f }; /* tie between group 1 and 2 -> group 1 wins */
    int32_t out_pos[16];
    int n = hy4_dfly_normalize_selection(gids, gscores, 4, 18, 12, out_pos);
    /* Top 2 history groups: 1 and 2 (both score 0.9), sorted ascending -> [4,5,6,7, 8,9,10,11, 16,17,18] */
    const int32_t expect[11] = { 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18 };
    CHECK(n == 11, "normalize_selection returned 11 positions (2x4 history + 3 current)");
    int ok = (n == 11);
    for (int i = 0; ok && i < 11; i++) {
        if (out_pos[i] != expect[i]) ok = 0;
    }
    CHECK(ok, "normalize_selection kept exact top history groups + current partial group in ascending order");

    /* Tie-break test: S = 8 -> H = 1 history group; group 1 and group 2 tie at 0.9 -> lower group 1 wins */
    n = hy4_dfly_normalize_selection(gids, gscores, 4, 18, 8, out_pos);
    const int32_t expect_tie[7] = { 4, 5, 6, 7, 16, 17, 18 };
    ok = (n == 7);
    for (int i = 0; ok && i < 7; i++) {
        if (out_pos[i] != expect_tie[i]) ok = 0;
    }
    CHECK(ok, "normalize_selection breaks equal-score ties in favor of lower group id");
}

int main(void) {
    test_fusion_head();
    test_correction_and_confidence();
    test_gguf_and_draft_loop();
    test_verify_and_rollback();
    test_normalize_selection();

    printf("test_hy4_dfly: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
