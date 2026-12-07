/* inkling2_switches.h -- the switches of Inkling-2's prompt on a CUDA device, one reader each. The host's chain
 * (inkling2_cuchain.h), the device chain (cuda_ink2c_common.cuh) and the backend (backend_cuda_ink2_common.cuh)
 * all include it, so that a variable is read in one place whichever side asks.
 *
 * Most prompt switches default to on; scatter_sconv also depends on the routing and output layout.
 * FLASH_ATTN and IMMA trade numerical precision for speed. The other paths have their own test references.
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

#endif
