#ifndef COLIBRI_BACKEND_METAL_H
#define COLIBRI_BACKEND_METAL_H

#include <stddef.h>
#include <stdint.h>

#include "affine_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Apple-GPU (Metal) backend for colibrì. Apple Silicon has one GPU and unified
 * memory, so there is no device list and no host<->device copy: resident weights
 * are read zero-copy from the RAM they already occupy. The shader is compiled at
 * runtime (newLibraryWithSource:), so no Xcode / offline metal compiler is needed.
 */

/* Opaque, persistent GPU handle for one resident quantized tensor. */
typedef struct ColiMetalTensor ColiMetalTensor;
/* Opaque caller-held owner lease on a registered host mapping. Acquire with
 * coli_metal_owner_hold, release exactly once with coli_metal_owner_release.
 * While held, unregister cannot drain, so the mapping may not be freed. */
typedef struct ColiMetalOwnerHold ColiMetalOwnerHold;

/* Returns 1 if a Metal device is available and pipelines compiled, else 0. */
int  coli_metal_init(void);
void coli_metal_shutdown(void);
int  coli_metal_available(void);
/* Coherent paired snapshot of counted handles and bytes. Existing QT handles
 * retain weight-only byte accounting; affine handles include weight, scale,
 * and bias, and refillable slots count their full buffer. Shutdown resets
 * the generation's metadata to zero. A still-live old handle cannot be used
 * after shutdown; its owner must free it before releasing backing storage.
 */
void coli_metal_stats(size_t *tensor_count, size_t *tensor_bytes);
int  coli_metal_mem_info(size_t *used_bytes, size_t *total_bytes);

/* ---- Standalone elementwise / normalization ops ---------------------------------- */
/*
 * RMSNorm: out[nrows*D] = rmsnorm(x[nrows*D], w[D], eps).
 * Each of nrows independent rows of width D. w is shared (1 copy, [D]).
 * Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_rmsnorm(float *x, const float *w, int nrows, int D, float eps);

/*
 * Residual add: y[i] += a[i] for i in [0, n).
 * Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_add(float *y, const float *a, size_t n);

/*
 * SiLU gate-multiply: g[i] = silu(g[i]) * u[i] for i in [0, n).
 * Destroy-u variant: u is consumed (gate * up fusion for SwiGLU).
 * Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_silu_mul(float *g, const float *u, size_t n);
/* Numerical-oracle hook for GLM-5.3 clamped SwiGLU. */
int coli_metal_silu_mul_clamped(float *g, const float *u, size_t n, float limit);

/*
 * y[S,O] = (x[S,I] @ W[O,I]^T) * scale[o]. fmt=4 (grouped int4) instead folds a
 * PER-GROUP scale into the accumulation -- see the shader comment in backend_metal.mm.
 * fmt=8 (fp8 passthrough -- see colibri.c) likewise folds its per-128x128-block
 * scale into the accumulation.
 * fmt matches QT in colibri.c: 0=f32, 1=int8, 2=int4(packed), 3=int2(packed),
 * 4=int4(packed, same layout as 2)+per-group scale (gs = group size along I; scale
 * array is [O, ceil(I/gs)] floats instead of [O]),
 * 8=fp8-e4m3 (one raw byte/element, same layout as fmt=1) + per-128x128-
 * block scale (scale array is [ceil(O/128),ceil(I/128)] floats; no group-size
 * parameter needed -- the block is a fixed 128x128, not caller-configurable).
 * gs is ignored for fmt!=4 (pass 0).
 * The first successful call wraps W and its scales in GPU-visible buffers (sized from
 * fmt+gs); later calls reuse them (weights are assumed stable at the same address).
 * Returns 1 on success, 0 if Metal is unavailable or fmt is invalid.
 */
int coli_metal_matmul(ColiMetalTensor **tensor,
                      float *y, const float *x,
                      const void *weights, const float *scales,
                      int fmt, int S, int I, int O, int gs);

/* Native GGUF IQ2_XXS decode GEMV. `xq` and `dx` are Colibri's already-quantized
 * activation codes and 32-element scales; the weight bytes remain the native
 * 66-byte-per-256-element GGUF blocks. Returns 0 for safe CPU fallback. */
int coli_metal_iq2_xxs_gemv(ColiMetalTensor **tensor, float *y,
                            const int8_t *xq, const float *dx,
                            const void *weights, int I, int O);
typedef struct {
  uint64_t total_ns;
  uint64_t weight_resolve_ns;
  uint64_t weight_copy_ns;
  uint64_t scratch_allocation_ns;
  uint64_t activation_copy_ns;
  uint64_t encode_submit_wait_ns;
  uint64_t gpu_execution_ns;
  uint64_t output_copy_ns;
} ColiMetalIq2Timing;
/* Profiling variant of the same synchronous call. Timing fields are nanoseconds;
 * gpu_execution_ns is Metal's GPUStartTime..GPUEndTime interval. */
int coli_metal_iq2_xxs_gemv_profile(ColiMetalTensor **tensor, float *y,
                                    const int8_t *xq, const float *dx,
                                    const void *weights, int I, int O,
                                    ColiMetalIq2Timing *timing);

/* C30e D2: multi-row native IQ2_XXS GEMV. `batch` independent rows share one
 * weight matrix: xq is batch*I bytes, dx batch*(I/32) floats, y batch*O floats.
 * The rows are dispatched in one command buffer and waited once. `batch==1`
 * must produce byte-identical output to coli_metal_iq2_xxs_gemv. Returns 0 for
 * safe CPU fallback. */
int coli_metal_iq2_xxs_gemm(ColiMetalTensor **tensor, float *y,
                            const int8_t *xq, const float *dx,
                            const void *weights, int batch, int I, int O);

/* C30e D3: encode `count` IQ2_XXS GEMV dispatches (each `batch` rows of the
 * same shared activation) in ONE command buffer, then wait once and scatter
 * each result to out[i] (batch*O floats). Every weight must resolve inside a
 * registered slab; if any does not, nothing is committed and the call returns
 * 0 so the caller can fall back to the CPU as a unit. Each output must be
 * non-null and its batch*O-float range must not overlap any other output;
 * invalid destinations are rejected before submission or output writes. */
int coli_metal_iq2_xxs_multi(const int8_t *xq, const float *dx, int batch,
                             const void *const *weights, float *const *out,
                             int count, int I, int O);

/* C30e D1: device facts and status-returning registration. `coli_metal_register`
 * keeps its void signature for existing callers; the checked form returns 1 on
 * success and 0 on every refusal (unavailable device, unaligned range, too
 * large, or newBufferWithBytesNoCopy refused). max_buffer_length returns 0 when
 * no device is initialised. */
size_t coli_metal_max_buffer_length(void);
int    coli_metal_register_checked(void *base, size_t len);
typedef struct { void *base; size_t len; } ColiMetalRange;
/* One mapping owner's ranges. On refusal no new interval is published.
 * An exact active duplicate is idempotent, as for register_checked. */
int coli_metal_register_ranges(const ColiMetalRange *ranges, size_t count);
ColiMetalOwnerHold *coli_metal_owner_hold(void *base, size_t len);
void coli_metal_owner_release(ColiMetalOwnerHold *hold);

/* Focused C30e lifetime harness hooks. They pause exactly one registered-memory
 * dispatch after resolve/acquire and before commit; production callers never
 * enable them. `wait_paused` uses a bounded condition wait (milliseconds). */
void coli_metal_test_pause_before_commit(int enable);
#ifdef COLI_METAL_LIFETIME_TEST
/* Focused metadata regression counter; never used by production callers. */
unsigned coli_metal_test_tensor_meta_invalid(void);
/* Fail one registered IQ2 GEMV after resolving its slab; returns consumed count. */
void coli_metal_test_fail_next_iq2_dispatch(void);
/* Fail the Nth subsequent registered IQ2 operation after resolve, pre-submit. */
void coli_metal_test_fail_iq2_dispatch_after(unsigned nth);
void coli_metal_test_fail_iq2_multi_after(unsigned nth);
int coli_metal_test_iq2_dispatch_failures(void);
void coli_metal_test_watch_registration_overlap(void *base, void *existing);
int coli_metal_test_registration_overlap_seen(void);
void coli_metal_test_watch_drain(void *base);
int coli_metal_test_wait_drain_leases(unsigned timeout_ms);
/* Hold the Nth synchronous IQ2 command pending, then simulate a caller-visible
 * error only after an actual completed terminal. Single fixture at a time. */
typedef struct {
    unsigned submitted_pending, completed, device_errors, releases, simulated;
} ColiMetalIq2TerminalTest;
void coli_metal_test_iq2_terminal_arm(unsigned nth);
int coli_metal_test_iq2_terminal_wait_pending(unsigned timeout_ms);
void coli_metal_test_iq2_terminal_resume(void);
ColiMetalIq2TerminalTest coli_metal_test_iq2_terminal_result(void);
#endif
int  coli_metal_test_wait_paused(unsigned timeout_ms);
int  coli_metal_test_wait_retired(unsigned timeout_ms);
int  coli_metal_test_wait_retirement_joiner(unsigned timeout_ms);
int  coli_metal_test_wait_registry_closed(unsigned timeout_ms);
void coli_metal_test_resume_before_commit(void);
void coli_metal_test_inject_moe_fault(int enable);  /* harness-only fault terminal */

/* Returns whether a validated MLX affine descriptor and batch fit the Metal
 * shader's uint32 indexing ABI.  This predicate is portable and does not query
 * hardware; coli_metal_affine_available() additionally requires initialized
 * Q4/Q8 pipelines on a device with 32-lane simdgroups.
 */
static inline int
coli_metal_affine_dispatch_supported(const ColiAffineQuantizedView *view,
                                     int batch) {
    size_t elements, groups;
    if (batch <= 0 || coli_affine_validate(view) != COLI_AFFINE_OK)
        return 0;
    if (view->output_dim > UINT32_MAX || view->input_dim > UINT32_MAX ||
        view->group_size > UINT32_MAX)
        return 0;
    groups = view->input_dim / view->group_size;
    if (!coli_affine_size_mul(view->output_dim, groups, &elements) ||
        elements > UINT32_MAX)
        return 0;
    if (!coli_affine_size_mul((size_t)batch, view->input_dim, &elements) ||
        elements > UINT32_MAX)
        return 0;
    if (!coli_affine_size_mul((size_t)batch, view->output_dim, &elements) ||
        elements > UINT32_MAX)
        return 0;
    return 1;
}

/* Dedicated MLX affine path.  This does not use or extend Colibri's QT fmt
 * namespace: `view` names unsigned uint32-packed Q4/Q8 plus scale and bias.
 * The first successful call wraps the three stable buffers in `tensor`, as
 * coli_metal_matmul does for its existing weight formats.  Returns 0 for CPU
 * fallback when validation, capability, allocation, or execution fails.
 */
typedef enum {
    COLI_METAL_AFFINE_CAP_NOT_INITIALIZED = 0,
    COLI_METAL_AFFINE_CAP_PIPELINE_UNAVAILABLE = 1,
    COLI_METAL_AFFINE_CAP_SIMD_WIDTH_UNSUPPORTED = 2,
    COLI_METAL_AFFINE_CAP_READY = 3
} ColiMetalAffineCapability;

/* Reports why the runtime affine path is unavailable so tests and callers can
 * distinguish an optional hardware-width fallback from a pipeline failure.
 */
ColiMetalAffineCapability coli_metal_affine_capability(void);
int coli_metal_affine_available(void);
int coli_metal_matmul_affine(ColiMetalTensor **tensor,
                             float *y, const float *x, int batch,
                             const ColiAffineQuantizedView *view);

/* Whole-slot buffers for bounded, refillable qpack expert slots.  A slot
 * buffer wraps one page-aligned host slot in an MTLBuffer exactly ONCE
 * (zero-copy); the pool refills the same memory with different experts, and
 * every dispatch addresses the projection weight, scale, and bias sections
 * by BYTE OFFSET inside that one registered buffer.  Nothing is keyed on the
 * refillable host pointers and no bytes are copied at registration, so a
 * refill cannot leave a stale GPU-side snapshot behind -- the exact hazard
 * that makes the resident-handle path above (which caches by stable host
 * pointer) unusable for reused memory.
 *
 * Registration requires base aligned to 16384 (the Apple page) and len a
 * multiple of it and REFUSES anything else (returns NULL): the copying wrap
 * fallback used elsewhere would silently detach the GPU from later refills.
 * qpack expert strides already satisfy this (COLI_QPACK_PAGE_ALIGNMENT).
 * Slot buffers count in coli_metal_stats() like resident tensor handles.
 *
 * coli_metal_matmul_affine_slot runs the same Q4/Q8 affine kernels as
 * coli_metal_matmul_affine but takes the registered slot plus section byte
 * offsets instead of a cached per-projection handle.  The checked view must
 * describe the slot's CURRENT fill: every section must lie inside the
 * registered range, the weights offset must be 4-byte aligned (the kernel
 * reads uint32 words), and the view's host pointers must equal base+offset.
 * A descriptor from a previous fill or the wrong slot is refused (returns 0,
 * CPU fallback), never dispatched.  Synchronous like the rest of this API:
 * when it returns, the GPU is done reading the slot and the caller may
 * refill it. */
typedef struct ColiMetalSlotBuffer ColiMetalSlotBuffer;
ColiMetalSlotBuffer *coli_metal_slot_register(void *base, size_t len);
void coli_metal_slot_unregister(ColiMetalSlotBuffer *slot);
int coli_metal_matmul_affine_slot(ColiMetalSlotBuffer *slot,
                                  size_t weights_offset,
                                  size_t scales_offset,
                                  size_t biases_offset,
                                  float *y, const float *x, int batch,
                                  const ColiAffineQuantizedView *view);

void   coli_metal_tensor_free(ColiMetalTensor *tensor);
/* Weight payload bytes only, preserving the established QT API contract. */
size_t coli_metal_tensor_bytes(const ColiMetalTensor *tensor);

/*
 * Register a page-aligned host allocation (expert slab / scale slab) so the batched
 * MoE path can read it zero-copy: the backend wraps it once in an MTLBuffer
 * (newBufferWithBytesNoCopy) and resolves any pointer inside [base,base+len) to a GPU
 * address. Call after (re)allocating a slab; call unregister before freeing it.
 * base must be aligned to 16384 (Apple page) and len a multiple of it.
 */
void coli_metal_spin_start(void);   /* COLI_METAL_SPIN=1 keep-alive experiment */
void coli_metal_spin_stop(void);
void coli_metal_register(void *base, size_t len);
void coli_metal_unregister(void *base);

/*
 * Fused decode (S=1) attention for one layer, entirely on the GPU in one command buffer:
 * q_a -> rmsnorm -> q_b -> RoPE ; kv_a -> latent rmsnorm@pos + krot RoPE@pos (cache write) ;
 * MLA absorption core ; o_proj. Weights (q_a/q_b/kv_a/kv_b/o) and the Lc/Rc caches must be
 * registered (page-aligned) for zero-copy resolve. GLM-5.2 dims compiled in. Handles st0==0
 * full-range only. Returns 1 on success, 0 to signal CPU fallback.
 */
/*
 * Full decode layer in ONE command buffer: in_ln -> attention -> residual -> post_ln ->
 * shared expert -> router+top-K (exact phase-A semantics). x updated in place; nrm_out
 * is the expert input; sh_out the shared-expert output; idx/w/keff the routing.
 * Returns 0 -> caller runs the whole layer on the CPU path.
 */
int coli_metal_layer_decode(float *x,
    const float *in_ln, const float *post_ln,
    const void *qa_w, const float *qa_s, int qa_fmt, int qa_gs, const float *qa_ln,
    const void *qb_w, const float *qb_s, int qb_fmt, int qb_gs,
    const void *kva_w, const float *kva_s, int kva_fmt, int kva_gs, const float *kva_ln,
    const void *kvb_w, const float *kvb_s, int kvb_fmt, int kvb_gs,
    const void *o_w, const float *o_s, int o_fmt, int o_gs,
    const void *shg_w, const float *shg_s, int shg_fmt, int shg_gs,
    const void *shu_w, const float *shu_s, int shu_fmt, int shu_gs,
    const void *shd_w, const float *shd_s, int shd_fmt, int shd_gs,
    const float *router_w, const float *router_bias,
    int E, int K, int Ksel, float topp, int normk, float rscale,
    float *Lc, float *Rc, int S, int pos_base, int st0,
    float eps, float theta, float ascale,
    float *inrm_out, float *nrm_out, float *sh_out, int *idx_out, float *w_out, int *keff_out);

int coli_metal_gemm(float *y, const float *x, const void *weights, const float *scales,
                    int fmt, int S, int I, int O, int gs);   /* large-batch sync GEMM; 0 -> CPU. gs: fmt=4 group size (0 otherwise) */
/* Parallel top-8 expert selection (r_top8_par): run ONE top-8 selection kernel standalone
 * on host arrays — par=0 the serial r_top8, par=1 the parallel exact-match replica gated
 * in the engine by COLI_RTOP8 (default ON; COLI_RTOP8=0 opts out to the serial kernel).
 * Exists so the metal-test suite (and any battery probe) can prove serial/parallel
 * equivalence on the ENGINE build's own compiled shaders, not just in the bench tool.
 * sig[S*E], bias[E], idx[S*K], w[S*K], keff[S].
 * Expert-count generality: the parallel kernel's blocked-lane design (ch[8]/32-lane
 * threadgroup) is validated correct for arbitrary E<=256, including non-multiples of the
 * 32-lane width and small E (see metal-test's E=24/E=168/E=256 cases — 168 is the REAP
 * expert-pruned package width from #428/#426). For E>256 (out of contract) this function
 * transparently falls back to the serial kernel even when par=1 is requested, and the
 * same automatic fallback is wired into the engine dispatch site — "par" is a request,
 * never a guarantee, so no caller can reach the unguarded parallel path out of contract.
 * Returns 1 on success, 0 if Metal is unavailable. */
int coli_metal_rtop8(int par, const float *sig, const float *bias, int S, int E, int K,
                     int Ksel, float topp, int normk, float rscale,
                     int *idx, float *w, int *keff);

/*
 * Training kernels (QLoRA, M6). Synchronous, correctness-first; each has a CPU
 * reference in train/qlora_ops.h and a parity test in metal-test. Returns 1 on
 * success, 0 -> caller must run the CPU path.
 *
 *   train_tmul:      dx[S,I] += dequant(W[O,I])^T dy[S,O]  (fmt 0=f32 no-scale,
 *                    1=int8, 2=int4 per-row scale, 4=int4 grouped — gs columns
 *                    per scale, scale[o*ng+i/gs]; the dequantized matrix is
 *                    never materialized. gs ignored unless fmt=4)
 *   train_lora_fwd:  z = x A^T ; y += scale * z B^T        (f32, z cached for bwd)
 *   train_lora_bwd:  dz = scale * dy B ; dB += scale * dy^T z ; dA += dz^T x ;
 *                    dx += dz A  (dx may be NULL to skip)
 */
int coli_metal_train_tmul(float *dx, const float *dy, const void *weights, const float *scales,
                          int fmt, int gs, int S, int I, int O);
int coli_metal_train_lora_fwd(float *y, float *z, const float *x,
                              const float *A, const float *B, float scale,
                              int S, int I, int O, int rank);
int coli_metal_train_lora_bwd(float *dA, float *dB, float *dx,
                              const float *x, const float *z, const float *dy,
                              const float *A, const float *B, float scale,
                              int S, int I, int O, int rank);

void coli_metal_attn_counts(uint64_t *ok, double *wall, double *kernel);
void coli_metal_attn_lat(double *ksched, double *gsched);
int coli_metal_attn_decode(const float *x,
    const void *qa_w, const float *qa_s, int qa_fmt, int qa_gs, const float *qa_ln,
    const void *qb_w, const float *qb_s, int qb_fmt, int qb_gs,
    const void *kva_w, const float *kva_s, int kva_fmt, int kva_gs, const float *kva_ln,
    const void *kvb_w, const float *kvb_s, int kvb_fmt, int kvb_gs,
    const void *o_w, const float *o_s, int o_fmt, int o_gs,
    float *Lc, float *Rc, int S, int pos_base, int st0, float eps, float theta, float ascale, float *out);

/*
 * Standalone GPU KV write is disabled. Always returns 0 without accessing
 * inputs, modifying host state, or submitting work. Caller performs the CPU write. */
int coli_metal_kv_write(float *Lc, float *Rc, const float *L_raw, const float *R_raw,
    const float *kv_a_ln, int S, int pos_base, int kv_lora, int qk_rope, float eps, float theta);

/*
 * Standalone GPU KV clear is disabled. Same refusal contract as kv_write;
 * caller clears [from,to) on the CPU. */
int coli_metal_kv_clear(float *Lc, float *Rc, int from, int to, int kv_lora, int qk_rope);

/* Diagnostics: GPU blocks executed, CPU-fallback blocks, experts run on GPU. */
void coli_metal_moe_counts(uint64_t *ok, uint64_t *fb, uint64_t *experts);
void coli_metal_moe_times(double *setup, double *gpu, double *scatter);
double coli_metal_moe_kernel_time(void);
/* E5 (COLI_METAL_RESSET=1): returns 1 when the queue-attached residency set is active and
 * writes the cumulative seconds moe_submit spent committing pending set adds -- a cost that
 * sits OUTSIDE the setup/gpu/scatter breakdown above. Returns 0 (and writes 0) when off. */
int coli_metal_resset_stats(double *flush_s);

/*
 * Batched routed-expert SwiGLU for one MoE block, in ONE command buffer.
 * For each expert e in [0,nb): computes hh_e[nr_e, D] = down( silu(gate(xg_e)) * up(xg_e) )
 * and scatter-adds rw * hh_e into out. All experts share the command buffer so the
 * ~150us Metal launch latency is paid once per block, not per matmul.
 *
 *  D           = hidden size, Iinter = moe intermediate size
 *  g/u/d[e]    = pointers to expert e's gate/up/down quantized weights (in RAM slabs)
 *  gs/us/ds[e] = pointers to expert e's per-row (fmt=1/2) or per-group (fmt=4) scales
 *  fmt         = quant format (shared across experts): 1=int8, 2=int4 per-row, 4=int4
 *                grouped. qgs is the fmt=4 group size (ignored, pass 0, for fmt!=4).
 *  qgs         = fmt=4 group size shared across experts in this block (0 for fmt!=4)
 *  xg          = packed activations [total_rows, D]; xoff[e] = row offset of expert e
 *  nr[e]       = rows for expert e; rows[]/rw[] map packed rows back to out positions
 *  out         = [S, D] accumulate target
 * Returns 1 on success, 0 to signal the caller to fall back to the CPU path.
 */
int coli_metal_moe_block(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                         const int *rows, const float *rw,
                         float *out, int S);

/* GLM-5.3 routed experts: same batched path, but with its clamped SwiGLU semantics.
 * gate is upper-clamped to +limit; up is clamped to [-limit,+limit]. */
int coli_metal_moe_block_clamped(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                         const int *rows, const float *rw,
                         float *out, int S, float swiglu_limit);

/*
 * Async two-phase variant: begin encodes+commits the block (own scratch, no wait) and
 * returns a handle, so the CPU can load missed experts from disk WHILE the GPU computes
 * the resident ones; end waits, checks for GPU faults, scatter-adds into out, and frees
 * the handle. begin returns NULL (nothing submitted) on unresolved slab / bad fmt / R==0;
 * end returns 0 on GPU fault (caller redoes those experts on CPU).
 */
typedef struct ColiMetalMoeHandle ColiMetalMoeHandle;
ColiMetalMoeHandle* coli_metal_moe_block_begin(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                         const int *rows, const float *rw);
int coli_metal_moe_block_end(ColiMetalMoeHandle *h, float *out);
/* Abandon a submitted handle without consuming its output. The command buffer
 * still runs to completion (its completion handler releases any slab leases).
 * Shutdown closes admission and waits for exactly-one end/abandon ownership
 * transfer before shared device state is cleared. The caller must invoke exactly
 * one terminal, end or abandon, and must not use the handle afterwards or call
 * either terminal concurrently. */
void coli_metal_moe_block_abandon(ColiMetalMoeHandle *h);

/*
 * KDA state recurrence for one token (decode: C=1). Replaces the serial per-head
 * sweep in kda_forward(): decay state by alpha, accumulate kS, expand by kn*vt,
 * merge output with qn. Each thread handles one element of [H * hd] output space;
 * alpha/kn/qn/alpha are precomputed per-head arrays.
 *   S          — in-place state `[H * hd * hd]` (row-major: [h][kk][vv])
 *   qn         — L2-normalized, gated Q        `[H * hd]`
 *   kn         — L2-normalized K               `[H * hd]`
 *   vh         — gated V                        `[H * hd]`
 *   alpha      — decay factors                  `[H * hd]`
 *   beta       — mixing factor                  `[H]`
 *   oh         — output accumulator             `[H * hd]` (initialized to 0 by kernel)
 *   H, hd     — number of heads, head dimension
 * Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_kda_state(float *S, const float *qn, const float *kn, const float *vh,
                           const float *alpha, const float *beta, float *oh,
                           int H, int hd);

/*
 * KDA Conv1d + SiLU gate for one projection (q, k, or v). Replaces the OMP-parallel
 * depthwise conv loop in kda_forward(). The conv window is stateful across tokens:
 *   conv_win[d*K]   — [P, K] shift register, oldest first, newest at K-1
 *   vec[d]          — [P] raw projected value (saved to window[K-1], overwritten with gated result)
 *   taps[d*K]       — [P, K] depthwise convolution taps (constant weights)
 * One kernel dispatch per projection. Threadgroup of 256 threads, one thread per dimension.
 * Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_kda_conv_silu(float *conv_win, float *vec, const float *taps, int P, int K);

/*
 * KDA L2 normalization: in-place normalization of Q and K per head.
 *   q[h*hd:(h+1)*hd] *= 1/sqrt(sum(q^2) + eps) * qscale
 *   k[h*hd:(h+1)*hd] *= 1/sqrt(sum(k^2) + eps)
 *   eps = 1e-6, qscale = 1/sqrt(hd).
 * One kernel dispatch for all H heads. Returns 1 on success, 0 if Metal unavailable.
 */
int coli_metal_kda_l2_norm(float *q, float *k, int H, int hd, float qscale);

/*
 * Fused KDA token step: conv_silu(q,k,v) + l2_norm(q,k) + state recurrence,
 * all encoded into a single MTLCommandBuffer. This eliminates per-kernel
 * command-buffer creation/commit/wait overhead (~5 × 150us → one 150us).
 *   win_q, win_k, win_v  — [P*K] conv windows (stateful across tokens)
 *   qt, kt                — [P] = [H*hd] raw projected (become L2-normalized q/k in-place)
 *   tv                    — [P] = [H*hd] raw projected (becomes SiLU-gated V in-place)
 *   taps_q, taps_k, taps_v — [P*K] depthwise taps (constant)
 *   S                     — [H*hd*hd] in-place attention state
 *   alpha                 — [H*hd] precomputed decay factors (CPU from rgt+dt+A)
 *   beta                  — [H] precomputed mixing factors (CPU from braw)
 *   oh                    — [H*hd] output accumulator (written by kernel, read by CPU)
 *   P, K, H, hd           — projection dim, kernel width, heads, head dim
 * Returns 1 on success, 0 if Metal unavailable. Caller must zero oh[] before call.
 */
int coli_metal_kda_fused_token(
    float *win_q, float *qt,
    float *win_k, float *kt,
    float *win_v, float *tv,
    const float *taps_q, const float *taps_k, const float *taps_v,
    float *S,
    const float *alpha, const float *beta,
    float *oh,
    int P, int K, int H, int hd);

#ifdef __cplusplus
}
#endif

#endif
