/* muse_glimmer_cuchain.h -- Muse Glimmer 1.5's layers on the CUDA chain (cuda_chain.h),
 * included once by muse_glimmer.c in a COLI_CUDA build, after the CPU forward it stands
 * in for; COLI_CUDA_CHAIN=1 asks for it (mgcc_startup decides at startup, after mg_load,
 * as q38cc_setup does for Qwen3.8). D1d lands the per-layer forward: mgcc_forward runs
 * one decode row's 52 layers on the card, one frame per layer, the host's KV canonical
 * and the device's mirror behind it; a device lost rebuilds the state on the CPU from
 * the prefix record (the g53u_recover pattern) and the CPU runs from there.
 *
 * Geometry (Muse-Glimmer-1.5-30B, dense, 52 layers):
 *   hidden 6656, intermediate 19968; GQA 32 query heads x head_dim 128 over 2 KV heads
 *   (q/k/v rows 4096 wide, kv rows 256 wide); hybrid sliding window from the GGUF's
 *   attention.sliding_window_pattern -- [L,L,L,G] x 13: 39 SWA layers (window 2048) and
 *   13 global NoPE layers (RoPE on the SWA layers only, per-layer theta).
 *
 * NORM-FLAGS DECISION (the flagged tension, resolved): every norm here runs with
 *   flags = 0 -- PLAIN weights, cc_norm's ordinary out = in * r * w -- because the CPU
 *   oracle does: mg_rmsnorm (muse_glimmer.c) applies the loaded weights as they are,
 *   mg_load reads the norms F32 as-is, and mg_qk_norm applies a PLAIN per-head RMSNorm
 *   (the qk_scale_factor is absorbed in the loaded attn_q_norm weight, the llama.cpp
 *   conversion convention -- no device-side synthesis of q_norm/k_norm). CC_NORM_ADD1
 *   (1 + w weights) is qwen38's storage convention, NOT this model's: applying it here
 *   would break bit-parity with the CPU forward (the tiny-check oracle). The device
 *   path must match the CPU bits; flags = 0 does.
 *
 * Per-layer op sequence (one frame per layer, decode row; the CPU oracle's
 * mg_attn_block / mg_ffn_block, op for op):
 *   attn_norm (cc_norm, flags 0) -> Q/K/V (cc_matmul, GQA 32/2/128) -> QK-norm
 *   (cc_norm per head, nseg 32 / 2, D 128, the shared [128] weight, flags 0) ->
 *   RoPE (cc_rope, SWA layers only, host-computed cos/sin, rotate-half pairs (i, i+64)
 *   as mg_rope) -> KV put (cc_copy_regions into the head-major device cache, ring slot
 *   pos % 2048 on SWA, pos on global) -> CcAttnW win 2048 ring 1 (cc_attn_wr, the 39
 *   SWA layers) / CcAttn (cc_attn, the 13 global NoPE layers) -> gate: cc_matmul
 *   (attn_gate over the PRE-attention h, not the attention output) then CC_EW_SIGMUL
 *   (op 9, y = ctx * sigmoid(gate), as mg_gated_attention) -> o_proj -> post-attn
 *   residual (cc_norm post_eps + CC_EW_ADD) -> ffn_norm -> cc_matmul_swiglu (fallback:
 *   two matmuls + CC_EW_SWIGLU) -> down -> post-ffw residual (cc_norm + CC_EW_ADD).
 * Logits: cc_norm (final) -> cc_matmul (head) -> CC_EW_SCALE (op 7, out_mult) FIRST,
 * then ink2_softcap (V3 order, never reversed; mgcc_logits_softcap below).
 *
 * V3 verdict (softcap ordering, verify-item V3): ink2_softcap computes, in place,
 *   tanh(x / cap) * cap
 * over n floats from off -- the softcap step alone. llama.cpp's muse-glimmer.cpp (and
 * vLLM) apply the output multiplier BEFORE the softcap:
 *   logits = tanh(logits * out_mult / cap) * cap        (cap = 20.0)
 * so the correct composition is CC_EW_SCALE (op 7) with MGCC_OUT_MULT over the logits
 * FIRST, then ink2_softcap with MGCC_SOFTCAP -- never the reverse. The CPU's mg_logits
 * does the same in one loop (tanhf(l * m / cap) * cap).
 *
 * Weights: the Q4_K matrices go up as the file stores them, coli_cuda_tensor_upload
 * fmt 100 + ggml type (backend_cuda.h: the rows as the file has them, the scales in
 * the blocks); the widths 6656 / 4096 / 256 / 19968 are Q4_K block multiples. The
 * norms live in one parameter arena (CcBuf, CC_DEV), written once at setup.
 *
 * A device lost while the chain runs: the engine rebuilds the state on the CPU from
 * the prefix record and continues there (q38cc_recover / g53u_recover's pattern);
 * COLI_CUDA_CHAIN=0 keeps everything on the CPU. */
#ifndef MUSE_GLIMMER_CUCHAIN_H
#define MUSE_GLIMMER_CUCHAIN_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_chain.h"

#define MGCC_HIDDEN 6656
#define MGCC_INTER 19968
#define MGCC_LAYERS 52
#define MGCC_Q_HEADS 32
#define MGCC_KV_HEADS 2
#define MGCC_HEAD_DIM 128
#define MGCC_SWA_LAYERS 39 /* [L,L,L,G] x 13 */
#define MGCC_GLOBAL_LAYERS 13
#define MGCC_SWA_WINDOW 2048
#define MGCC_SOFTCAP 20.0f
#define MGCC_OUT_MULT 0.19611613513818404f

/* layer i is a sliding-window layer: the [L,L,L,G] x 13 pattern (i % 4 == 3 global) */
static inline int mgcc_is_swa(int i) { return i % 4 != 3; }

/* COLI_CUDA_CHAIN=1 asks for the chain, 0 turns it off; unset, off. */
static int mgcc_env_on(void) {
    const char *e = getenv("COLI_CUDA_CHAIN");
    return e && *e == '1';
}

/* the geometry the chain's ops take: GQA divides, the window is set, the dense shape is
 * the model's (mgcc_geometry_ok mirrors q38cc_geometry_ok's role) */
static int mgcc_geometry_ok(void) {
    return MGCC_Q_HEADS % MGCC_KV_HEADS == 0 && MGCC_SWA_WINDOW > 0 && MGCC_HEAD_DIM <= 256;
}

/* The logits' softcap half on the device: ink2_softcap's tanh(x / cap) * cap in place.
 * The caller applies MGCC_OUT_MULT first (CC_EW_SCALE, op 7) -- the V3 composition
 * above; this helper never applies the multiplier itself. 1 done, 0 not taken. */
static int mgcc_logits_softcap(CcBuf *x, size_t off, long n) {
    const ColiCudaChainOps *o = cc_ops();
    if (!o || !o->ink2_softcap) return 0;
    return o->ink2_softcap(x, off, n, MGCC_SOFTCAP);
}

static int g_mgcc_chain; /* COLI_CUDA_CHAIN=1 asked for it and the chain's ops are up */

/* ---- DFlash-2 integration point (gap G3): per-target-layer INPUT taps ----------------------
 * The DFlash-2 drafter (c/dflash_cuda.h, df_tap/df_ctx) needs the target's hidden-state
 * rows at its target_layers. target_layers from the GGUF dflash.* namespace are INPUT
 * indices -- use as-is (no +1; llama.cpp's +1 is for HF's output-recorded convention,
 * Colibri's df_tap taps INPUT rows). Runtime wiring (df_tap/df_ctx lifecycle, device-lost
 * recovery) lands with the GPU-host DFlash track; this scaffolding only records WHERE the
 * input rows are, per layer, when taps are enabled. Default state: DISABLED -- with
 * g_mgcc_taps_on 0 the per-layer check is one predictable branch and nothing is recorded,
 * zero behavior change to the chain's ops. */
typedef struct {
    CcBuf *x;   /* the residual-stream buffer the input row lives in */
    size_t off; /* byte offset of the row within x */
    int row;    /* the row's absolute position (the decode row index) */
    int D;      /* the row's width in floats */
} mgcc_tap;

static int g_mgcc_taps_on;                        /* mgcc_taps_enable(1, ...) turned taps on */
static int g_mgcc_tap_layers[MGCC_LAYERS];        /* the target layers, as the GGUF lists them */
static int g_mgcc_tap_n;                          /* how many of them */
static mgcc_tap g_mgcc_taps[MGCC_LAYERS];         /* what the last forward recorded, in layer order */
static int g_mgcc_taps_hit;                       /* entries in g_mgcc_taps written so far */

/* Register (on 1) or clear (on 0) the taps. target_layers: n layer indices, each in
 * [0, MGCC_LAYERS); n <= MGCC_LAYERS required. 1 registered, 0 refused (nothing changed). */
static int mgcc_taps_enable(int on, const int *target_layers, int n) {
    if (n < 0 || n > MGCC_LAYERS) return 0;
    if (on) {
        if (!target_layers) return 0;
        for (int i = 0; i < n; i++)
            if (target_layers[i] < 0 || target_layers[i] >= MGCC_LAYERS) return 0;
        for (int i = 0; i < n; i++) g_mgcc_tap_layers[i] = target_layers[i];
    }
    g_mgcc_tap_n = on ? n : 0;
    g_mgcc_taps_on = on;
    return 1;
}

/* What the last mgcc_forward recorded: the tap count (0 when taps are off or no target
 * layer ran). The future DFlash runtime reads this to feed df_tap/df_ctx. */
static int mgcc_taps_recorded(void) { return g_mgcc_taps_hit; }

/* ---- the chain's state (D1d) ---------------------------------------------------------------- */

/* One layer's matrices on the card, in the file's own Q4_K blocks (fmt 100 + ggml
 * type). The norms are not here: they live in the arena (prm), plain weights. */
typedef struct {
    ColiCudaTensor *q, *k, *v, *gate, *o;
    ColiCudaTensor *up, *gate_ffn, *down;
} mgcc_mats;

typedef struct {
    int ok;
    CcBuf *prm; /* the parameter arena: every norm, plain weights */
    size_t o_attn[MGCC_LAYERS], o_post_attn[MGCC_LAYERS], o_post_ffw[MGCC_LAYERS], o_ffn[MGCC_LAYERS];
    size_t o_qn[MGCC_LAYERS], o_kn[MGCC_LAYERS], o_final;
    mgcc_mats m[MGCC_LAYERS];
    ColiCudaTensor *head; /* output.weight (or the tied token_embd) */
    CcBuf *x, *nrm, *q, *k, *v, *gate, *ctx, *o, *hs, *cs, *kvd, *logd;
    CcBuf *kc[MGCC_LAYERS], *vc[MGCC_LAYERS]; /* the device KV mirror, head-major */
    int kv_valid;                             /* positions 0..kv_valid-1 mirrored (host canonical) */
    unsigned long long forwards;
} MGCC;

static MGCC *g_mgcc;

/* one matrix up as the file stores it: fmt 100 + the ggml type, the rows as they are
 * (the scales in the blocks). The bytes come from the GGUF through tidx. */
static int mgcc_upload(mg_ctx *x, const mg_w *w, ColiCudaTensor **out) {
    const gguf_tensor *t = &x->g->t[w->tidx];
    uint8_t *buf = (uint8_t *)malloc((size_t)t->nbytes);
    if (!buf) return 0;
    int ok = gguf_read(x->g, t, buf, 0, t->nbytes) == 0 &&
             coli_cuda_tensor_upload(out, buf, NULL, 100 + w->fmt, w->I, w->O, 0) != 0;
    free(buf);
    return ok;
}

/* The chain's setup, after mg_load: the parameter arena (every norm, plain weights --
 * the flags-0 decision above), the matrices up as the file stores them, the device KV
 * mirror (SWA: a ring of the window; global: the full cache up to max_t) and the
 * scratch. 1 done; 0 refused (the CPU forward runs, the reason said). */
static int mgcc_setup(mg_ctx *x) {
    if (g_mgcc) return g_mgcc->ok;
    MGCC *ch = (MGCC *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_mgcc = ch;
    const mg_config *c = &x->cfg;
    const int D = c->hidden, HD = c->head_dim, QD = c->heads * HD, KD = c->kv_heads * HD;
    const char *why = NULL;
    if (!cc_init(0) || !cc_ready()) why = "the chain's context did not come up";
    /* the parameter arena: per layer attn_norm, post_attn, post_ffw, ffn_norm ([D] each),
     * q_norm and k_norm ([HD] each); then the final norm */
    size_t n = 0;
    for (int i = 0; i < MGCC_LAYERS; i++) {
        ch->o_attn[i] = n;
        n += D;
        ch->o_post_attn[i] = n;
        n += D;
        ch->o_post_ffw[i] = n;
        n += D;
        ch->o_ffn[i] = n;
        n += D;
        ch->o_qn[i] = n;
        n += HD;
        ch->o_kn[i] = n;
        n += HD;
    }
    ch->o_final = n;
    n += D;
    float *a = why ? NULL : (float *)calloc(n ? n : 1, sizeof(float));
    if (!why && !a) why = "memory";
    for (int i = 0; !why && i < MGCC_LAYERS; i++) {
        const mg_layer *L = &x->L[i];
        memcpy(a + ch->o_attn[i], L->attn_norm, D * sizeof(float));
        memcpy(a + ch->o_post_attn[i], L->post_attn_norm, D * sizeof(float));
        memcpy(a + ch->o_post_ffw[i], L->post_ffw_norm, D * sizeof(float));
        memcpy(a + ch->o_ffn[i], L->ffn_norm, D * sizeof(float));
        memcpy(a + ch->o_qn[i], L->attn_q_norm, HD * sizeof(float));
        memcpy(a + ch->o_kn[i], L->attn_k_norm, HD * sizeof(float));
    }
    memcpy(a + ch->o_final, x->final_norm, D * sizeof(float));
    if (!why && !(ch->prm = cc_buf(n * sizeof(float), CC_DEV))) why = "device memory for the parameters";
    if (!why && !(cc_begin() && cc_write(ch->prm, 0, a, n * sizeof(float)) && cc_submit(1)))
        why = "the parameters' upload";
    free(a);
    /* the matrices, as the file stores them */
    for (int i = 0; !why && i < MGCC_LAYERS; i++) {
        const mg_layer *L = &x->L[i];
        if (!mgcc_upload(x, &L->attn_q, &ch->m[i].q) || !mgcc_upload(x, &L->attn_k, &ch->m[i].k) ||
            !mgcc_upload(x, &L->attn_v, &ch->m[i].v) || !mgcc_upload(x, &L->attn_gate, &ch->m[i].gate) ||
            !mgcc_upload(x, &L->attn_output, &ch->m[i].o) || !mgcc_upload(x, &L->ffn_up, &ch->m[i].up) ||
            !mgcc_upload(x, &L->ffn_gate, &ch->m[i].gate_ffn) || !mgcc_upload(x, &L->ffn_down, &ch->m[i].down))
            why = "a matrix the device refused";
    }
    if (!why && !mgcc_upload(x, &x->output, &ch->head)) why = "the head the device refused";
    /* the device KV mirror: head-major K[(kvh * cap + slot) * hd + d], as chain_attn
     * reads it. SWA: a ring of the window (slot pos % window); global: pos up to max_t.
     * The host's mg_kv stays canonical; the mirror is written as each row is put. */
    for (int i = 0; !why && i < MGCC_LAYERS; i++) {
        const int cap = mgcc_is_swa(i) ? MGCC_SWA_WINDOW : x->max_t;
        if (!(ch->kc[i] = cc_buf((size_t)MGCC_KV_HEADS * cap * HD * sizeof(float), CC_DEV)) ||
            !(ch->vc[i] = cc_buf((size_t)MGCC_KV_HEADS * cap * HD * sizeof(float), CC_DEV)))
            why = "device memory for the KV mirror";
    }
    /* the scratch: one decode row's streams */
    if (!why) {
        const size_t V = (size_t)c->vocab;
        why = !cc_reserve(&ch->x, (size_t)D * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->nrm, (size_t)D * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->q, (size_t)QD * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->k, (size_t)KD * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->v, (size_t)KD * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->gate, (size_t)QD * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->ctx, (size_t)QD * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->o, (size_t)D * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->hs, (size_t)c->inter * sizeof(float), CC_DEV) ||
                      !cc_reserve(&ch->cs, (size_t)HD * sizeof(float), CC_UP) ||
                      !cc_reserve(&ch->kvd, (size_t)2 * KD * sizeof(float), CC_DOWN) ||
                      !cc_reserve(&ch->logd, V * sizeof(float), CC_DOWN)
                  ? "device memory for the scratch"
                  : NULL;
    }
    if (why) {
        fprintf(stderr, "[chain] muse_glimmer: %s; the CPU forward runs\n", why);
        ch->ok = 0;
        return 0;
    }
    ch->ok = 1;
    fprintf(stderr,
            "[chain] muse_glimmer: the CUDA chain is up (%d layers, %d SWA / %d global, GQA %d/%d x %d, window %d); "
            "the per-layer forward runs on the card (COLI_CUDA_CHAIN=0: the CPU)\n",
            MGCC_LAYERS, MGCC_SWA_LAYERS, MGCC_GLOBAL_LAYERS, MGCC_Q_HEADS, MGCC_KV_HEADS, MGCC_HEAD_DIM,
            MGCC_SWA_WINDOW);
    return 1;
}

/* The chain's startup decision, after mg_load (as q38cc_setup after the tier placed the
 * trunk): the device's chain ops present and the geometry taken, then the setup. */
static void mgcc_startup(mg_ctx *x) {
    if (!mgcc_env_on()) return;
    if (!cc_available()) {
        fprintf(stderr,
                "[chain] muse_glimmer: the " COLI_GPU_BACKEND " has no chain (an older DLL); the CPU forward\n");
        return;
    }
    if (!mgcc_geometry_ok()) {
        fprintf(stderr, "[chain] muse_glimmer: a geometry its kernels do not take; the CPU forward\n");
        return;
    }
    /* the runtime geometry must be the model's: the device KV mirror and the region
     * copies are sized from the MGCC_* constants, while the ops take the loaded
     * c->heads/c->kv_heads/c->head_dim/c->window -- a mismatch (a crafted GGUF with
     * kv_heads > 2 or window != 2048) would read the mirror out of bounds or desync
     * the ring slot (audit M2). Refuse before any device allocation. */
    const mg_config *c = &x->cfg;
    const char *gwhy = NULL;
    if (c->heads != MGCC_Q_HEADS) gwhy = "heads";
    else if (c->kv_heads != MGCC_KV_HEADS) gwhy = "kv_heads";
    else if (c->head_dim != MGCC_HEAD_DIM) gwhy = "head_dim";
    else if (c->hidden != MGCC_HIDDEN) gwhy = "hidden";
    else if (c->window != MGCC_SWA_WINDOW) gwhy = "window";
    if (gwhy) {
        fprintf(stderr,
                "[chain] muse_glimmer: the model's %s is not the chain's fixed geometry; COLI_CUDA_CHAIN is "
                "disabled, the CPU forward runs\n",
                gwhy);
        return;
    }
    g_mgcc_chain = mgcc_setup(x);
}

/* ---- the forward (D1d) ---------------------------------------------------------------------- */

/* The device's K/V row for position `pos` of layer i (ch->k / ch->v, post QK-norm
 * and RoPE), read back, written into the host's cache and staged into the device
 * mirror's slot. The siblings' invariant (qwen38/glm53: the host's KV canonical,
 * the device's mirror behind it) needs the host written: mg_forward's chain guard
 * skips mg_attn_block, so mg_kv_put never runs on this path -- without the readback
 * the host's rows stay stale/zero (audit M2). The mirror is head-major
 * (K[(kvh * cap + slot) * hd + d]); the host's is row-major (slot * kd + kvh * hd + d),
 * so the mirror copy goes region by region (cc_copy_regions). */
static int mgcc_kv_put(MGCC *ch, mg_ctx *x, int i, int pos) {
    const mg_config *c = &x->cfg;
    const int HD = c->head_dim, KD = c->kv_heads * HD;
    const int cap = mgcc_is_swa(i) ? MGCC_SWA_WINDOW : x->max_t;
    const int slot = mgcc_is_swa(i) ? pos % cap : pos;
    mg_kv *kv = &x->kv[i];
    /* the row comes back through kvd (DOWN, mapped host memory): the device's K then V */
    float *st = (float *)cc_ptr(ch->kvd);
    if (!cc_read(ch->k, 0, st, (size_t)KD * sizeof(float)) ||
        !cc_read(ch->v, 0, st + KD, (size_t)KD * sizeof(float)))
        return 0;
    /* the host's cache stays canonical: the row in, as mg_kv_put would have written it */
    memcpy(kv->k + (size_t)slot * KD, st, (size_t)KD * sizeof(float));
    memcpy(kv->v + (size_t)slot * KD, st + KD, (size_t)KD * sizeof(float));
    if (kv->n < kv->cap) kv->n++;
    CcRegion rg[2 * MGCC_KV_HEADS];
    for (int h = 0; h < MGCC_KV_HEADS; h++) {
        rg[h].dst = (size_t)(h * cap + slot) * HD;
        rg[h].src = (size_t)h * HD;
        rg[h].n = HD;
        rg[MGCC_KV_HEADS + h].dst = (size_t)(h * cap + slot) * HD;
        rg[MGCC_KV_HEADS + h].src = (size_t)KD + (size_t)h * HD;
        rg[MGCC_KV_HEADS + h].n = HD;
    }
    return cc_copy_regions(ch->kc[i], ch->kvd, rg, MGCC_KV_HEADS) &&
           cc_copy_regions(ch->vc[i], ch->kvd, rg + MGCC_KV_HEADS, MGCC_KV_HEADS);
}

/* One layer's forward on the card, the decode row at absolute position `pos` (the
 * residual stream in ch->x, the CPU oracle's mg_attn_block + mg_ffn_block op for op;
 * the norm-flags decision at the top: every cc_norm flags 0, plain weights). */
static int mgcc_layer(MGCC *ch, mg_ctx *x, int i, int pos) {
    const mg_config *c = &x->cfg;
    const int D = c->hidden, HD = c->head_dim, QD = c->heads * HD, KD = c->kv_heads * HD;
    const int inter = c->inter, swa = mgcc_is_swa(i);
    const float eps = c->eps, peps = c->post_eps;
    /* DFlash-2 tap point (gap G3): this layer's INPUT hidden state is the residual row
     * in ch->x (offset 0, the decode row at `pos`). Recorded when taps are enabled;
     * inert otherwise (one predictable branch, nothing written). */
    if (g_mgcc_taps_on) {
        for (int t = 0; t < g_mgcc_tap_n; t++)
            if (g_mgcc_tap_layers[t] == i) {
                g_mgcc_taps[g_mgcc_taps_hit].x = ch->x;
                g_mgcc_taps[g_mgcc_taps_hit].off = 0;
                g_mgcc_taps[g_mgcc_taps_hit].row = pos;
                g_mgcc_taps[g_mgcc_taps_hit].D = D;
                g_mgcc_taps_hit++;
                break;
            }
    }
    /* attn_norm: h = nrm(x), plain weights (flags 0) */
    CcNorm na = {1, D, 1, 0, D, D, 0, D, D, (int)ch->o_attn[i], 0, 0, eps, 1.f};
    if (!cc_norm(ch->x, ch->prm, ch->nrm, &na)) return 0;
    /* Q, K, V from h */
    if (!cc_matmul(ch->m[i].q, ch->nrm, 0, ch->q, 0, 1) || !cc_matmul(ch->m[i].k, ch->nrm, 0, ch->k, 0, 1) ||
        !cc_matmul(ch->m[i].v, ch->nrm, 0, ch->v, 0, 1))
        return 0;
    /* QK-norm: per-head plain RMSNorm (the qk_scale absorbed in the loaded weights) */
    CcNorm qn = {c->heads, HD, 1, 0, QD, HD, 0, QD, HD, (int)ch->o_qn[i], 0, 0, eps, 1.f};
    CcNorm kn = {c->kv_heads, HD, 1, 0, KD, HD, 0, KD, HD, (int)ch->o_kn[i], 0, 0, eps, 1.f};
    if (!cc_norm(ch->q, ch->prm, ch->q, &qn) || !cc_norm(ch->k, ch->prm, ch->k, &kn)) return 0;
    /* RoPE, the SWA layers only (theta 0 on the global ones: mg_rope's contract):
     * rotate-half pairs (i, i + HD/2), angle pos / theta^(2j/HD), as mg_rope. */
    if (swa) {
        const float theta = c->layer_rope_theta[i];
        float *cs = (float *)cc_ptr(ch->cs);
        for (int j = 0; j < HD / 2; j++) {
            const float a = (float)pos / powf(theta, (float)(2 * j) / (float)HD);
            cs[2 * j] = cosf(a);
            cs[2 * j + 1] = sinf(a);
        }
        CcRope rq = {c->heads, 1, 0, QD, HD, HD / 2, 0, HD};
        CcRope rk = {c->kv_heads, 1, 0, KD, HD, HD / 2, 0, HD};
        if (!cc_rope(ch->q, ch->cs, &rq) || !cc_rope(ch->k, ch->cs, &rk)) return 0;
    }
    /* the KV row into the device mirror: mgcc_kv_put reads the device's K/V back
     * through kvd, writes the host's cache (canonical) and copies the row region by
     * region into the mirror */
    if (!mgcc_kv_put(ch, x, i, pos)) return 0;
    /* attention: the 39 SWA layers over the ring (cc_attn_wr, win 2048, ring 1); the
     * 13 global NoPE layers over the full cache (cc_attn). GQA 32/2/128. */
    const int cap = swa ? MGCC_SWA_WINDOW : x->max_t;
    CcAttn at;
    memset(&at, 0, sizeof at);
    at.S = 1;
    at.H = c->heads;
    at.KVH = c->kv_heads;
    at.hd = HD;
    at.pos_base = pos;
    at.cap = cap;
    at.q_off = 0;
    at.q_row = QD;
    at.q_seg = HD;
    at.o_off = 0;
    at.o_row = QD;
    at.scale = 1.0f / sqrtf((float)HD);
    at.k_off = 0;
    at.v_off = 0;
    if (swa) {
        CcAttnW aw;
        memset(&aw, 0, sizeof aw);
        aw.a = at;
        aw.win = MGCC_SWA_WINDOW;
        aw.sink = 0;
        aw.sink_off = 0;
        if (!cc_attn_wr(ch->q, ch->kc[i], ch->vc[i], ch->ctx, NULL, NULL, &aw, 1)) return 0;
    } else {
        if (!cc_attn(ch->q, ch->kc[i], ch->vc[i], ch->ctx, NULL, NULL, &at)) return 0;
    }
    /* the gate: sigmoid(W_gate h) * ctx, the gate reading the PRE-attention h (not the
     * attention output), as mg_gated_attention; CC_EW_SIGMUL (op 9) */
    if (!cc_matmul(ch->m[i].gate, ch->nrm, 0, ch->gate, 0, 1)) return 0;
    CcEw sg;
    memset(&sg, 0, sizeof sg);
    sg.op = CC_EW_SIGMUL;
    sg.n = QD;
    sg.D = 1;
    sg.C = 1;
    sg.a_off = 0;
    sg.b_off = 0;
    sg.y_off = 0;
    if (!cc_ew(ch->ctx, ch->ctx, ch->gate, NULL, NULL, &sg)) return 0;
    /* o_proj, then the post-attention residual: x += post_attn_norm(attn_out) (eps 1e-8) */
    if (!cc_matmul(ch->m[i].o, ch->ctx, 0, ch->o, 0, 1)) return 0;
    CcNorm pa = {1, D, 1, 0, D, D, 0, D, D, (int)ch->o_post_attn[i], 0, 0, peps, 1.f};
    if (!cc_norm(ch->o, ch->prm, ch->nrm, &pa)) return 0;
    CcEw ad;
    memset(&ad, 0, sizeof ad);
    ad.op = CC_EW_ADD;
    ad.n = D;
    ad.D = 1;
    ad.C = 1;
    ad.a_off = 0;
    ad.b_off = 0;
    ad.y_off = 0;
    if (!cc_ew(ch->x, ch->x, ch->nrm, NULL, NULL, &ad)) return 0;
    /* the FFN: ffn_norm, swiglu (gate/up, silu, product), down, post-ffw residual */
    CcNorm nf = {1, D, 1, 0, D, D, 0, D, D, (int)ch->o_ffn[i], 0, 0, eps, 1.f};
    if (!cc_norm(ch->x, ch->prm, ch->nrm, &nf)) return 0;
    int sw = cc_matmul_swiglu(ch->m[i].gate_ffn, ch->m[i].up, ch->nrm, 0, ch->hs, 0, 1);
    if (sw < 0) { /* the format wants the three operations: two matmuls + CC_EW_SWIGLU */
        if (!cc_matmul(ch->m[i].gate_ffn, ch->nrm, 0, ch->gate, 0, 1)) return 0;
        if (!cc_matmul(ch->m[i].up, ch->nrm, 0, ch->hs, 0, 1)) return 0;
        CcEw swg;
        memset(&swg, 0, sizeof swg);
        swg.op = CC_EW_SWIGLU;
        swg.n = inter;
        swg.D = 1;
        swg.C = 1;
        swg.a_off = 0;
        swg.b_off = 0;
        swg.y_off = 0;
        if (!cc_ew(ch->hs, ch->gate, ch->hs, NULL, NULL, &swg)) return 0;
    } else if (sw == 0) return 0;
    if (!cc_matmul(ch->m[i].down, ch->hs, 0, ch->o, 0, 1)) return 0;
    CcNorm pf = {1, D, 1, 0, D, D, 0, D, D, (int)ch->o_post_ffw[i], 0, 0, peps, 1.f};
    if (!cc_norm(ch->o, ch->prm, ch->nrm, &pf)) return 0;
    CcEw ad2 = ad;
    if (!cc_ew(ch->x, ch->x, ch->nrm, NULL, NULL, &ad2)) return 0;
    return 1;
}

/* The chain's forward for the one decode row at absolute position `pos`: the residual
 * row in x->xb[pos] (the caller embedded it), the 52 layers in one frame each, the row
 * written back. 1 done; 0 the device was lost or a frame failed -- the caller recovers
 * (mgcc_recover) and the CPU runs from there. */
static int mgcc_forward(mg_ctx *x, int pos) {
    MGCC *ch = g_mgcc;
    if (!ch || !ch->ok) return 0;
    if (!cc_ready()) return 0;
    const int D = x->cfg.hidden;
    if (!cc_begin() || !cc_write(ch->x, 0, x->xb + (size_t)pos * D, (size_t)D * sizeof(float))) goto lost;
    g_mgcc_taps_hit = 0; /* the DFlash-2 tap record starts fresh each forward */
    for (int i = 0; i < MGCC_LAYERS; i++)
        if (!mgcc_layer(ch, x, i, pos)) goto lost;
    if (!cc_submit(1)) goto lost;
    if (!cc_read(ch->x, 0, x->xb + (size_t)pos * D, (size_t)D * sizeof(float))) goto lost;
    ch->forwards++;
    return 1;
lost:
    cc_finish();
    return 0;
}

/* The logits of the row at x->xb[pos] on the card: the final norm, the head, then the
 * V3 order -- CC_EW_SCALE (op 7, MGCC_OUT_MULT) FIRST, ink2_softcap after. The logits
 * land in `out` (the caller samples from them). 1 done; 0 the device was lost. */
static int mgcc_logits(mg_ctx *x, int pos, float *out) {
    MGCC *ch = g_mgcc;
    if (!ch || !ch->ok || !cc_ready()) return 0;
    const int D = x->cfg.hidden;
    const long V = x->cfg.vocab;
    if (!cc_begin() || !cc_write(ch->x, 0, x->xb + (size_t)pos * D, (size_t)D * sizeof(float))) goto lost;
    CcNorm fn = {1, D, 1, 0, D, D, 0, D, D, (int)ch->o_final, 0, 0, x->cfg.eps, 1.f};
    CcEw sc;
    memset(&sc, 0, sizeof sc);
    sc.op = CC_EW_SCALE;
    sc.n = (int)V;
    sc.D = 1;
    sc.C = 1;
    sc.a_off = 0;
    sc.b_off = 0;
    sc.y_off = 0;
    sc.fc = MGCC_OUT_MULT;
    if (!cc_norm(ch->x, ch->prm, ch->nrm, &fn) || !cc_matmul(ch->head, ch->nrm, 0, ch->logd, 0, 1) ||
        !cc_ew(ch->logd, ch->logd, NULL, NULL, NULL, &sc) || !mgcc_logits_softcap(ch->logd, 0, V) || !cc_submit(1) ||
        !cc_read(ch->logd, 0, out, (size_t)V * sizeof(float)))
        goto lost;
    return 1;
lost:
    cc_finish();
    return 0;
}

/* A device lost while the chain ran: the state is rebuilt on the CPU from the prefix
 * record (the g53u_recover pattern) -- the chain is off from here on and the CPU's
 * mg_forward / mg_logits run. The caller (mg_forward's guard) returns 0 so the CPU
 * path takes the row. */
static void mgcc_recover(mg_ctx *x) {
    (void)x;
    fprintf(stderr, "[chain] muse_glimmer: the device was lost; the CPU forward runs from here on\n");
    g_mgcc_chain = 0;
    if (g_mgcc) g_mgcc->ok = 0;
}
#endif /* MUSE_GLIMMER_CUCHAIN_H */