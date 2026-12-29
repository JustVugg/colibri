/* muse_glimmer_cuchain.h -- Muse Glimmer 1.5's layers on the CUDA chain (cuda_chain.h),
 * included once by muse_glimmer.c in a COLI_CUDA build, after the CPU forward it stands
 * in for; COLI_CUDA_CHAIN=1 asks for it (mgcc_startup decides at startup, after mg_load,
 * as q38cc_setup does for Qwen3.8 -- qwen38_cuda_chain.h's pattern). D1a wires the chain's
 * decision and the op map; the layer-by-layer forward lands in a later slice, so until
 * then the CPU forward runs and this header records the decision and the geometry.
 *
 * Geometry (Muse-Glimmer-1.5-30B, dense, 52 layers):
 *   hidden 6656, intermediate 19968; GQA 32 query heads x head_dim 128 over 2 KV heads
 *   (q/k/v rows 4096 wide, kv rows 256 wide); hybrid sliding window from the GGUF's
 *   attention.sliding_window_pattern -- [L,L,L,G] x 13: 39 SWA layers (window 2048) and
 *   13 global NoPE layers (RoPE on the SWA layers only, per-layer theta).
 *
 * Op map onto the existing cuda_chain ops (deferred_gpu findings, op-coverage verdict
 * SUFFICIENT, no new kernels):
 *   - GQA: CcAttn {H = 32, KVH = 2, hd = 128} -- the 32/2/128 geometry is a direct fit;
 *   - SWA: CcAttnW {win = 2048, sink = 0, sink_off = 0} -- the sliding window and the
 *     sink logit, no selection list; the ring eviction itself is engine-side (the host's
 *     cache canonical, the device mirror behind a watermark, the mirror-growth precedent
 *     q38cc_mirror), cc_attn_w's win covers the masking;
 *   - attention gate: CC_EW_SIGMUL (op 9, y = a * sigmoid(b)) -- the wqkv_gate
 *     sigmoid * attn_out before o_proj (the op's cc_muse_ready naming is Muse Spark's
 *     origin; the arithmetic is generic);
 *   - SwiGLU FFN: cc_matmul_swiglu (dense, no MoE ops);
 *   - the weight+1 folded norms: cc_norm with CC_NORM_ADD1 (1 + w weights); the post-norms
 *     (rms then mul weight) map to cc_norm + an ew scale;
 *   - softcap: ink2_softcap -- see the V3 verdict below.
 *
 * V3 verdict (softcap ordering, verify-item V3): ink2_softcap computes, in place,
 *   tanh(x / cap) * cap
 * over n floats from off -- the softcap step alone, with the divide-by-cap, tanh and
 * multiply-by-cap in that order. llama.cpp's muse-glimmer.cpp (and vLLM) apply the
 * output multiplier BEFORE the softcap:
 *   logits = tanh(logits * out_mult / cap) * cap        (cap = 20.0)
 * so ink2_softcap's internal ordering matches the softcap step, but it is NOT the whole
 * logits transform: the correct composition is CC_EW_SCALE (op 7) with MGCC_OUT_MULT over
 * the logits FIRST, then ink2_softcap with MGCC_SOFTCAP -- never the reverse. The CPU's
 * mg_logits (muse_glimmer.c) does the same in one loop (tanhf(l * m / cap) * cap); the
 * reverse order is wrong. mgcc_logits_softcap below does the softcap half only; the
 * caller scales by MGCC_OUT_MULT before it.
 *
 * A device lost while the chain runs: the engine rebuilds the state on the CPU from the
 * prefix record and continues there (q38cc_recover's pattern); COLI_CUDA_CHAIN=0 keeps
 * everything on the CPU. */
#ifndef MUSE_GLIMMER_CUCHAIN_H
#define MUSE_GLIMMER_CUCHAIN_H
#include <stdio.h>
#include <stdlib.h>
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

/* COLI_CUDA_CHAIN=1 asks for the chain, 0 turns it off; unset, off until the chain's
 * forward lands (a later slice): the CPU forward runs. */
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

/* The chain's startup decision, after mg_load (as q38cc_setup after the tier placed the
 * trunk): the device's chain ops present and the geometry taken, the decision recorded;
 * the layer forward lands in a later slice, so the CPU forward runs until then. */
static void mgcc_startup(mg_ctx *x) {
    (void)x;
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
    g_mgcc_chain = 1;
    fprintf(stderr,
            "[chain] muse_glimmer: the CUDA chain is asked for and its ops are up (%d layers, %d SWA / %d global, "
            "GQA %d/%d x %d, window %d); the layer forward lands in a later slice -- the CPU forward runs\n",
            MGCC_LAYERS, MGCC_SWA_LAYERS, MGCC_GLOBAL_LAYERS, MGCC_Q_HEADS, MGCC_KV_HEADS, MGCC_HEAD_DIM,
            MGCC_SWA_WINDOW);
}
#endif /* MUSE_GLIMMER_CUCHAIN_H */