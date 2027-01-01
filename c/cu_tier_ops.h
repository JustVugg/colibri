/* cu_tier_ops.h -- the routed-expert tier (vk_tier.c) on a CUDA device.
 *
 * vk_tier.c holds the tier's logic: which experts are resident, the warm start, the
 * promotions and evictions, the host pool, the hybrid steps and the report. It reaches
 * the device through backend_vulkan.c's calls only (the tier's tensors and pools, the
 * expert batch). cu_tier.c compiles the same file a second time with those calls going
 * to a CUDA backend (cu_xb.cu) through the table below, and with the tier's own names
 * prefixed cut_ in place of vkt_ (cu_tier.h), so a build with both backends holds both
 * tiers. The table is one symbol, coli_cuda_tier_ops, so the Windows DLL loader
 * (backend_loader.c) resolves it alone.
 *
 * The calls keep backend_vulkan.h's contracts and its format numbers (fmt 1 int8 a row,
 * 13 int8 per group, 2 and 4 int4 pairs, 5 int3-g64, 7 MXFP4 with f32 group scales,
 * 12 FP8 per group, 10 f32, 11 bf16, 100 + t a ggml block type), so the tier's
 * conversions and sizes are the same. What the CUDA backend does not do it declines the
 * way the Vulkan one declines on a device without it, and the tier then does without:
 * no second device (dev2_open_env 0), no streaming (gemm_rows 0 in xb_stats), no grouped
 * step (xb_step_begin NULL). The dense chain's entries (xb_expert_entry) are CUDA's CcExpert
 * (cuda_chain.h), not Vulkan's words. */
#ifndef COLI_CU_TIER_OPS_H
#define COLI_CU_TIER_OPS_H
#include <stddef.h>
#include <stdint.h>
#include "backend_vulkan.h"   /* the types: ColiVkTensor, ColiVkExpert, the stats and infos */
#include "backend_cuda.h"     /* COLI_CUDA_DLLEXPORT */

#ifdef __cplusplus
extern "C" {
#endif

#define CU_TIER_OPS_VERSION 8

typedef struct {
    int version;                 /* CU_TIER_OPS_VERSION */
    /* the device */
    int    (*available)(void);
    const char *(*device_name)(void);
    int    (*device_shares_ram)(void);
    size_t (*device_local_bytes)(void);
    int    (*mem_budget)(double *used_gb, double *budget_gb);
    int    (*dev_info)(int dev, ColiVkDevInfo *out);
    int    (*dev2_open_env)(void);
    /* the pools */
    size_t (*block_bytes)(size_t def);
    size_t (*block_bytes_dev)(int dev, size_t def);
    size_t (*buffer_alignment)(void);
    void   (*pool_stats)(int pool, ColiVkPoolStats *st);
    void   (*tier_pool_limit)(size_t bytes);
    void   (*tier_pool_limit_dev)(int dev, size_t bytes);
    void   (*tier_extra_pool_limit)(size_t bytes);
    int    (*tier_host_pool)(void);
    /* the tier's tensors */
    int    (*block_elems)(int fmt);
    size_t (*tensor_row_bytes)(int fmt, int I);
    size_t (*tensor_scale_count)(int fmt, int I, int O, int gs);
    size_t (*tensor_payload)(int fmt, int I, int O, int gs);
    size_t (*tensor_alloc_bytes)(int fmt, int I, int O, int gs, size_t *scale_bytes);
    int    (*tier_tensor_pad)(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s,
                              uint8_t **rows, size_t *stride, float **scales);
    int    (*tier_tensor_extra)(ColiVkTensor **t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride, float **scales);
    int    (*tier_tensor_like)(int dev, ColiVkTensor **t, const ColiVkTensor *src, size_t pad_w, size_t pad_s);
    int    (*tensor_commit)(ColiVkTensor *const *t, int n);
    int    (*tensor_refill)(ColiVkTensor *t, uint8_t **rows, size_t *stride, float **scales);
    int    (*tensor_refill_as)(ColiVkTensor *t, int fmt, int I, int O, int gs, uint8_t **rows, size_t *stride, float **scales);
    int    (*tensor_copy)(ColiVkTensor *const *dst, ColiVkTensor *const *src, int n);
    void   (*tensor_free)(ColiVkTensor *t);
    size_t (*tensor_bytes)(const ColiVkTensor *t);
    int    (*tensor_info)(const ColiVkTensor *t, ColiVkTensorInfo *out);
    const void *(*tensor_host_rows)(const ColiVkTensor *t, const void **scales);
    /* the expert batch */
    int    (*xb_init)(int D, int I, int act, float limit, float a, float b);
    int    (*xb_init_dev)(int dev, int D, int I, int act, float limit, float a, float b);
    int    (*xb_ready)(void);
    int    (*xb_ready_dev)(int dev);
    int    (*xb_queue_shared)(void);
    ColiVkExpert *(*xb_expert)(ColiVkTensor *gate, ColiVkTensor *up, ColiVkTensor *down);
    void   (*xb_expert_free)(ColiVkExpert *e);
    void   (*xb_expert_tensors)(const ColiVkExpert *e, ColiVkTensor **g, ColiVkTensor **u, ColiVkTensor **d);
    int    (*xb_expert_entry)(const ColiVkExpert *e, uint32_t *entry);
    int    (*xb_issue_w)(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows);
    int    (*xb_issue_dev)(int dev, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                           const float *wrows);
    int    (*xb_join)(const float **yrows, double *device_ms);
    int    (*xb_join_dev)(int dev, const float **yrows, double *device_ms);
    int    (*xb_busy_dev)(int dev);
    void   (*xb_stats)(ColiVkXbStats *st);
    /* streaming's sub-batches and the grouped step: declined while gemm_rows is 0 */
    float *(*xb_step_begin)(int S, int K, const float *x);
    const float *(*xb_step_sum)(const float *w, const uint8_t *use, double *device_ms);
    void   (*xb_step_end)(void);
    int    (*xb_sub_fit)(int rows, int experts, size_t extra_budget);
    int    (*xb_sub_reserve)(int rows, int experts);
    int    (*xb_sub_issue)(int h, ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                           const float *wrows);
    int    (*xb_sub_issue_step)(int h, ColiVkExpert *const *ex, const int *rows, int count, const int *assign,
                                const float *wrows);
    int    (*xb_sub_join)(int h, float *const *yout, double *device_ms);
    int    (*xb_sub_busy)(int h);
    int    (*xb_sub_copy)(int h, ColiVkTensor *const *dst, ColiVkTensor *const *src, int n);
    void   (*xb_sub_copy_drop)(void);
    /* xb_issue_w and pn more rows: experts of the host pool (pex[q], its row pxr[q], weight pw[q]) over the
     * first cols of the hidden dimension only, their bytes copied up for the step (the CPU computes the
     * rest: COLI_VK_HYBRID_SPLIT); their rows after the batch's at the join */
    int    (*xb_issue_split)(ColiVkExpert *const *ex, const int *rows, int count, const float *const *xrows, const float *wrows,
                             ColiVkExpert *const *pex, const float *const *pxr, const float *pw, int pn, int cols);
    /* version 2: a big step's S token rows up once (x, S x D), so that its sub-batches gather their rows on the
     * device instead of packing each pair's row on the host and copying it up; (0, NULL) forgets them */
    int    (*xb_step_x)(int S, const float *x);
    /* version 3: a device tensor refilled as fmt/I/O/gs straight from a block format's rows in page-locked host memory
     * (no host image), queued on the copy stream the next tensor_commit waits for; 0 where it cannot (a pageable source,
     * other formats: vk_tier then converts into an image as before) */
    int    (*tensor_upload_rows)(ColiVkTensor *t, int fmt, int I, int O, int gs, const uint8_t *rows);
    /* version 4: half h's next sub-batch's output rows straight into dst (page-locked, the yout rows one after another from
     * dst on); 0 where not, and the join copies them as before */
    int    (*xb_sub_out)(int h, float *dst);
    int    (*host_pin)(void *p, size_t bytes);   /* page-locked for the device's copies (cudaHostRegister); 0 on failure */
    void   (*host_unpin)(void *p);
    /* version 5: half h's sub-batch done on the device (its copy down landed) without waiting; 1 when none is in flight */
    int    (*xb_sub_ready)(int h);
    /* version 6: 1 where the device reads host memory as it is, through the host's page tables (a GB10: ATS) */
    int    (*ats)(void);
    /* version 6, with ats(): a tensor over bytes in host memory the caller keeps where they are until it frees it (the
     * engine's RAM cache), read by the device in place: no allocation, no copy; a GGUF's block formats, whose rows are
     * those bytes as they are. 0 where it cannot */
    int    (*tensor_wrap)(ColiVkTensor **t, int fmt, int I, int O, int gs, const void *w, const void *s);
    /* version 7: the CUDA device of the tier's device dev (0 the primary, 1 the second: dev2_open_env's), -1 none; a
     * dense chain on more than one card runs the second's residents there (cut_dev_table_on) */
    int    (*dev_cuda)(int dev);
    /* version 8: tier_tensor_pad's tensor without its host image, for tensor_upload_rows to fill (an expert's rows from
     * page-locked RAM straight to the device: no image written, no copy through the driver's staging) */
    int    (*tier_tensor_bare)(int dev, ColiVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s);
} CuTierOps;

/* The table. Its calls need the CUDA device open (coli_cuda_init first): available() says
 * whether it is; without it the others decline. NULL from a DLL that predates it. */
COLI_CUDA_DLLEXPORT const CuTierOps *coli_cuda_tier_ops(void);

#ifdef __cplusplus
}
#endif
#endif
