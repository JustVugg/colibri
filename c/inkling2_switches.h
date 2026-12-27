/* inkling2_switches.h -- the switches of Inkling-2's prompt on a CUDA device, one reader each. The host's chain
 * (inkling2_cuchain.h), the device chain (cuda_ink2c_common.cuh) and the backend (backend_cuda_ink2_common.cuh)
 * all include it, so that a variable is read in one place whichever side asks.
 *
 * Most prompt switches default to on; scatter_sconv also depends on the routing and output layout.
 * Switches are cached unless CHAIN_TEST or CHAIN_BENCH (both COLI_CUDA_) starts with a nonzero character.
 * docs/ENVIRONMENT.md says what each one does; c/coli_env.h registers them. */
#ifndef INKLING2_SWITCHES_H
#define INKLING2_SWITCHES_H

#include <stdlib.h>

/* the CUDA tests: every switch read at each call */
static inline int ink2_sw_test(void) {
    static int t = -1;
    if (t < 0) {
        const char *a = getenv("COLI_CUDA_CHAIN_TEST"), *b = getenv("COLI_CUDA_CHAIN_BENCH");
        t = ((a && *a && *a != '0') || (b && *b && *b != '0')) ? 1 : 0;
    }
    return t;
}
static inline int ink2_sw_on(const char *e) { return !(e && *e == '0'); }

/* GQ_EXACT=1 (the maintainer's): the float reference, which none of the fast paths below may change */
static inline int ink2_gq_exact(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) { const char *e = getenv("GQ_EXACT"); v = (e && *e == '1') ? 1 : 0; }
    return v;
}

/* ---- where the prompt runs ----------------------------------------------------------------------- */

/* COLI_CUDA_INK2_PREFILL_MOE=0: a prompt's routed experts on the host, layer by layer, even where the device
 * holds them */
static inline int ink2_prefill_moe_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_MOE"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_DEV_ROUTE=0: the prompt's routing on the host, from the router's logits read back */
static inline int ink2_prefill_dev_route_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_DEV_ROUTE"));
    return v;
}

/* Shared prefill and decode must agree on the expert layout for the life of the table. */
static inline int ink2_shared_tiles_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) {
        const char *e = getenv("COLI_CUDA_INK2_SHARED_TILES"), *legacy = getenv("COLI_CUDA_INK2_LEGACY");
        v = ink2_sw_on(e) && !(legacy && *legacy == '1') && ink2_sw_on(getenv("COLI_CUDA_MOE_NV4"));
    }
    return v;
}

/* ---- the projections and the convolutions -------------------------------------------------------- */

/* COLI_CUDA_INK2_PREFILL_BF16=0: the chain's f32 matrices (router, sinks, dynamic taps, loop gates) without
 * their BF16 copies and the split-K partials in L2, and the prompt's embedding rows from the host */
static inline int ink2_prefill_bf16_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_BF16"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_CONV_KV=0: the prompt's convolution, K/V preparation and ring scatter in launches of
 * their own, and its attention without the tensor-core kernels */
static inline int ink2_prefill_conv_kv_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_CONV_KV"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_GEMM_TILES=0: the f32 GEMMs without their 32-row tiles and split partials, the INT8
 * GEMMs without their 128-row tiles, the partials and the attention's inputs kept in L2 after use */
static inline int ink2_prefill_gemm_tiles_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_GEMM_TILES"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_NORM_FUSE=0: the prompt's norms and mixes apart from the GEMMs and the router that read
 * them, and the f32 GEMMs without BF16 micro-tiles */
static inline int ink2_prefill_norm_fuse_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_SCONV_ROUTE=0: the short convolution without its one-launch kernel, the routing
 * without the per-window placement, and no L2 discards after the attention */
static inline int ink2_prefill_sconv_route_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE"));
    return v;
}

/* ---- the attention -------------------------------------------------------------------------------- */

/* COLI_CUDA_INK2_PREFILL_FP16_STAGE=0: the attention's tiles staged in f32, not FP16 */
static inline int ink2_prefill_fp16_stage_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_FP16_STAGE"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_F16_OPROJ=0: the output projection reads the attention in f32, not FP16 */
static inline int ink2_prefill_f16_oproj_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_KV16_DIRECT=0: the prompt's K/V through the f32 ring before the FP16 cache, the slower
 * embedding kernel, the experts' window plans built again each time */
static inline int ink2_prefill_kv16_direct_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_COAL_I8=0: the attention's INT8 output without coalesced stores, the experts' tiles of
 * the variant before (spills), the loop gate's down projection of the version before */
static inline int ink2_prefill_coal_i8_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_COAL_I8"));
    return v;
}

/* ---- the experts ---------------------------------------------------------------------------------- */

/* COLI_CUDA_INK2_PREFILL_MOE_TILES=0: the prompt's experts without the 16x128 micro-tiles (Simt8 and mixed_mt16
 * kernels), the part of L2 kept for them and the L2 discards */
static inline int ink2_prefill_moe_tiles_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_MOE_TILES"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_VISIT_MAJOR=0: the prompt's experts window by window, not each expert once for several
 * windows in L2 super-waves */
static inline int ink2_prefill_visit_major_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_VISIT_MAJOR"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_SUPER_BATCH=0: the visit-major prompt over one window at a time, without the
 * super-batch of several and the dense Q8_0 weights repacked in 16-row tiles */
static inline int ink2_prefill_super_batch_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_SUPER_BATCH"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_MOE_CPASYNC=0: the experts' tiles without the 4-stage cp.async pipeline, the token rows
 * kept in L2 and the streamed outputs */
static inline int ink2_prefill_moe_cpasync_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC"));
    return v;
}
/* COLI_CUDA_INK2_PREFILL_SCATTER_SCONV=1: the super-batch's scatter and short convolution in one launch. Unset,
 * it is on only with COLI_CUDA_INK2_PREFILL_SCONV_ROUTE and without COLI_CUDA_INK2_PREFILL_COAL_I8, whose
 * path replaced it */
static inline int ink2_prefill_scatter_sconv_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) {
        const char *e = getenv("COLI_CUDA_INK2_PREFILL_SCATTER_SCONV");
        v = (e && *e) ? (*e != '0') : (ink2_prefill_sconv_route_on() && !ink2_prefill_coal_i8_on());
    }
    return v;
}
/* COLI_CUDA_INK2_GLU_FUSE=0: the prompt's experts without the tiles that fuse the gate and up projections with
 * the SwiGLU, and without their down projection's tiles */
static inline int ink2_glu_fuse_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_GLU_FUSE"));
    return v;
}
/* COLI_CUDA_INK2_Q8_GRP=0: the prompt's Q8_0 experts without the grouped tiles, all the experts in one launch */
static inline int ink2_q8_grp_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_Q8_GRP"));
    return v;
}

#endif
