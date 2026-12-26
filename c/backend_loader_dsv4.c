/* backend_loader_dsv4.c — Windows runtime loader for the DeepSeek V4 CUDA backend DLL.
 *
 * Why this exists: deepseek-v4.exe is built with MinGW-w64 (gcc), but the
 * DeepSeek V4 CUDA kernels in backend_cuda_dsv4.cu must be compiled with
 * MSVC + nvcc. The MSVC/MinGW ABI split means we cannot link a CUDA .o into a
 * gcc binary, so the kernels are built into a standalone coli_cuda_dsv4.dll
 * (nvcc + MSVC, symbols exported via dsv4.def) and resolved here at runtime
 * through LoadLibrary/GetProcAddress. The host never links cudart directly.
 *
 * This mirrors backend_loader.c, which does the same for the GLM engine's
 * coli_cuda.dll. The two loaders are separate files on purpose: the dsv4 ABI
 * (dsv4_cuda_*) is entirely different from the GLM ABI (coli_cuda_*), and the
 * dsv4 host is a different executable that must be able to load the V4 backend
 * even when the GLM backend is absent.
 *
 * On non-Windows builds this file is not compiled (the Makefile.deepseek-v4
 * links backend_cuda_dsv4.o directly). If the DLL is absent, every wrapper
 * safely returns the "not initialized" sentinel and the engine falls back to
 * CPU — the same contract the raw backend_cuda_dsv4.h functions have when no
 * CUDA device is present.
 *
 * ABI note: Dsv4CudaTensor/Dsv4CudaActivation/Dsv4CudaKvCache/Dsv4CudaExpertSet/
 * Dsv4CudaGraph are opaque to the host (it stores the pointer, never dereferences
 * it), so the MSVC-allocated structs are safe to pass across the boundary. All
 * scalar types (int, float, pointers, long long) agree between MSVC and
 * MinGW-w64 on x86-64.
 */
#ifdef _WIN32

#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include <windows.h>

#include "backend_cuda_dsv4.h"

/* Only for a clang build whose link leaves libomp.a's weak omp_get_num_devices
 * unresolved (MSYS2's llvm-openmp 22.1.7 or binutils 2.46, #2286; Makefile.deepseek-v4
 * probes for it). No offload runtime is linked, so 0 non-host devices: what libomp
 * itself returns without one. */
#ifdef COLI_OMP_NUM_DEVICES_STUB
int omp_get_num_devices(void) { return 0; }
#endif

/* Two builds of the same source ship side by side: coli_cuda_dsv4_dg.dll
 * (DeepGEMM, sm_120a tensor-core paths) and coli_cuda_dsv4.dll (portable
 * generic kernels, sm_80+). The loader tries the DeepGEMM one first and asks
 * it whether the device fits (dsv4_cuda_backend_arch_ok); on refusal it
 * unloads and takes the generic one, so one install adapts to whatever GPU
 * is present. COLI_DSV4_DLL=<file name or path> forces a specific DLL. */
#define DSV4_BACKEND_DLL "coli_cuda_dsv4.dll"
#define DSV4_BACKEND_DLL_DG "coli_cuda_dsv4_dg.dll"
#define DSV4_VENDOR_TAG  "[DSV4 CUDA]"

/* Function-pointer typedefs matching each exported symbol in dsv4.def. */
typedef int             (*fn_init)(const int *devices, int count);
typedef void            (*fn_shutdown)(void);
typedef Dsv4CudaActivation *(*fn_activation_create)(int device, long long elements);
typedef void            (*fn_activation_free)(Dsv4CudaActivation *a);
typedef int             (*fn_activation_upload)(Dsv4CudaActivation *a, const float *x, long long elements);
typedef int             (*fn_activation_download)(float *x, const Dsv4CudaActivation *a, long long elements);
typedef int             (*fn_activation_copy)(Dsv4CudaActivation *dst, const Dsv4CudaActivation *src, long long elements);
typedef int             (*fn_activation_copy_range)(Dsv4CudaActivation *dst, long long dst_offset,
                                                    const Dsv4CudaActivation *src, long long src_offset,
                                                    long long elements);
typedef int             (*fn_activation_sync)(const Dsv4CudaActivation *a);
typedef int             (*fn_activation_device)(const Dsv4CudaActivation *a);
typedef int             (*fn_decode_state_set)(int device, int token, int position);
typedef void            (*fn_profiler_start)(void);
typedef void            (*fn_profiler_stop)(void);
typedef void            (*fn_ledger_label)(const char *kind, const char *name);
typedef void            (*fn_ledger_step)(void);
typedef int             (*fn_graph_begin)(int device);
typedef Dsv4CudaGraph   *(*fn_graph_end)(int device);
typedef int             (*fn_graph_end_pair)(int primary, int peer, Dsv4CudaGraph **primary_graph,
                                            Dsv4CudaGraph **peer_graph);
typedef int             (*fn_graph_launch)(Dsv4CudaGraph *graph);
typedef void            (*fn_graph_free)(Dsv4CudaGraph *graph);
typedef int             (*fn_upload_fp8)(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale,
                                        int O, int I, int device);
typedef int             (*fn_upload_fp8_bf16)(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale,
                                              int O, int I, int device);
typedef int             (*fn_upload_fp4)(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale,
                                        int O, int I, int device);
typedef int             (*fn_upload_bf16)(Dsv4CudaTensor **t, const uint16_t *w, int O, int I, int device);
typedef int             (*fn_upload_f32)(Dsv4CudaTensor **t, const float *w, int O, int I, int device);
typedef int             (*fn_mhc_pre)(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                      Dsv4CudaTensor *scale, Dsv4CudaTensor *base, int M, int H,
                                      float rms_eps, float pre_eps, float sink_eps, float post_mult,
                                      int sink_iters, Dsv4CudaActivation *state, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_post)(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                       const Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out);
typedef int             (*fn_attention_first)(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                                              Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                                              Dsv4CudaTensor *wkv, Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink,
                                              Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b, int heads, int head_dim,
                                              int qk_rope, int groups, float eps, Dsv4CudaActivation *output);
typedef Dsv4CudaKvCache *(*fn_kv_create)(int device, int window, int head_dim, int max_tokens,
                                         int rope_pairs, const float *rope_cos, const float *rope_sin,
                                         const float *compress_cos, const float *compress_sin);
typedef int             (*fn_mhc_pre_norm)(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                           Dsv4CudaTensor *scale, Dsv4CudaTensor *base, Dsv4CudaTensor *norm,
                                           int M, int H, float rms_eps, float pre_eps, float sink_eps,
                                           float post_mult, int sink_iters, float norm_eps,
                                           Dsv4CudaActivation *state, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_pre_norm_batch)(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                                 Dsv4CudaTensor *scale, Dsv4CudaTensor *base, Dsv4CudaTensor *norm,
                                                 int tokens, int H, Dsv4CudaActivation *state, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_pre_batch)(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                            Dsv4CudaTensor *scale, Dsv4CudaTensor *base, int tokens, int H,
                                            Dsv4CudaActivation *state, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_post_pre)(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                           Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out,
                                           Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                                           float rms_eps, float pre_eps, float sink_eps, float post_mult,
                                           int sink_iters, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_post_pre_norm)(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                                Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out,
                                                Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                                                Dsv4CudaTensor *norm, float rms_eps, float pre_eps, float sink_eps,
                                                float post_mult, int sink_iters, float norm_eps,
                                                Dsv4CudaActivation *input);
typedef int             (*fn_mhc_post_pre_norm_batch)(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                                      Dsv4CudaActivation *state, int tokens, int H, Dsv4CudaActivation *out,
                                                      Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                                                      Dsv4CudaTensor *norm, Dsv4CudaActivation *input);
typedef int             (*fn_mhc_post_batch)(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                             const Dsv4CudaActivation *state, int tokens, int H,
                                             Dsv4CudaActivation *out);
typedef void            (*fn_kv_free)(Dsv4CudaKvCache *cache);
typedef int             (*fn_attention_window)(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                                               Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                                               Dsv4CudaTensor *wkv, Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink,
                                               Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b,
                                               Dsv4CudaTensor *compress_wkv, Dsv4CudaTensor *compress_wgate,
                                               Dsv4CudaTensor *compress_ape, Dsv4CudaTensor *compress_norm,
                                               int compress_ratio, int heads, int head_dim, int qk_rope,
                                               int groups, int pos, float eps, Dsv4CudaKvCache *cache,
                                               Dsv4CudaActivation *output);
typedef int             (*fn_attention_sparse_batch)(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                                                     Dsv4CudaTensor *qkv, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                                                     Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink, int heads,
                                                     int head_dim, int start_pos, int tokens, float eps,
                                                     Dsv4CudaKvCache *cache, Dsv4CudaActivation *context);
typedef int             (*fn_attention_output_batch)(const Dsv4CudaActivation *context, Dsv4CudaTensor *wo_a,
                                                     Dsv4CudaTensor *wo_b, int groups, int tokens,
                                                     Dsv4CudaActivation *output);
typedef int             (*fn_attention_window_tp2)(const Dsv4CudaActivation *input, Dsv4CudaActivation *peer_input,
                                                   const Dsv4CudaAttentionWeights *primary,
                                                   const Dsv4CudaAttentionWeights *peer, int compress_ratio,
                                                   int heads, int head_dim, int qk_rope, int groups, int pos,
                                                   float eps, Dsv4CudaKvCache *cache, Dsv4CudaKvCache *peer_cache,
                                                   Dsv4CudaActivation *output, Dsv4CudaActivation *peer_output);
typedef int             (*fn_route)(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                                    const int *fixed_ids, float routed_scale, int ids[6], float weights[6]);
typedef int             (*fn_matvec_grouped)(Dsv4CudaTensor *t, float *y, const float *x, int groups);
typedef int             (*fn_matvec)(Dsv4CudaTensor *t, float *y, const float *x);
typedef int             (*fn_matmul_batch)(Dsv4CudaTensor *t, const Dsv4CudaActivation *input, int tokens,
                                           Dsv4CudaActivation *output);
typedef int             (*fn_matmul_bf16_batch)(Dsv4CudaTensor *t, const float *x, int tokens, float *y);
typedef int             (*fn_sparse_attn_batch_cached)(int device, int layer, const float *q,
                                                        const float *chunk, int chunk_start,
                                                        const float *sinks, const int *meta,
                                                        int abs_base, int comp_limit, int heads,
                                                        int dim, int tokens, float scale, float *out);
typedef int             (*fn_sparse_attn_batch_cached_idx)(int device, int layer, const float *q,
                                                            const float *chunk, int chunk_start,
                                                            const float *sinks, const int *meta,
                                                            const int *sel, int selstride,
                                                            int abs_base, int comp_limit, int heads,
                                                            int dim, int tokens, float scale, float *out);
typedef int             (*fn_proj_batch)(int n, Dsv4CudaTensor *const *t, const int *rows,
                                         const float *x, float *stage);
typedef void            (*fn_proj_batch_release)(void);
typedef int             (*fn_indexer_score_batch)(int device, const float *queries, const float *keys,
                                                  const float *head_w, const int *counts, int tokens,
                                                  int heads, int dim, int count, float *scores);
typedef int             (*fn_fp8_ref_matmul)(int device, const uint8_t *w, const float *bscale,
                                             int rows, int cols, int packed_rows8, const float *x,
                                             int tokens, float *y);
typedef int             (*fn_indexer_resident)(int device, int layer, const uint8_t *w, const float *bscale,
                                               int rows, int cols, int packed_rows8, const uint16_t *head_w,
                                               int heads, int hidden);
typedef int             (*fn_indexer_keys_sync)(int device, int layer, unsigned long long owner,
                                                const float *keys, int count, int dim);
typedef int             (*fn_matmul_bf16_multi)(Dsv4CudaTensor *const *ts, int n, const float *x,
                                                int tokens, float *const *ys);
typedef int             (*fn_decode_proj_multi)(Dsv4CudaTensor *const *ts, int n, const float *x,
                                                float *const *ys);
typedef int             (*fn_attn_decode_fused)(const Dsv4FusedArgs *a);
typedef int             (*fn_attn_decode_chain)(int device, int layer, const float *q, const float *chunk,
                                                int chunk_start, const float *sinks, const int *meta,
                                                const int *sel, int selstride, int abs_base, int comp_limit,
                                                int heads, int dim, float scale, const float *icos,
                                                const float *isin, int rope_dim, int rope_fma,
                                                Dsv4CudaTensor *wa, int groups, Dsv4CudaTensor *wb,
                                                float *out, float *att_out, float *oa_out,
                                                const float *qa, int q_rank, Dsv4CudaTensor *wqb,
                                                float eps, int norm_fma, float *q_out);
typedef int             (*fn_attn_prefill_chain)(int device, int layer, const float *qa, int q_rank,
                                                 Dsv4CudaTensor *wqb, float eps, int norm_fma,
                                                 const float *icos, const float *isin, int rope_dim,
                                                 int rope_fma, const float *chunk, int chunk_start,
                                                 const float *sinks, const int *meta, const int *sel,
                                                 int selstride, int abs_base, int comp_limit, int heads,
                                                 int dim, float scale, int tokens, Dsv4CudaTensor *wa,
                                                 int groups, Dsv4CudaTensor *wb, float *out);
typedef int             (*fn_tensor_refill_fp4)(Dsv4CudaTensor *t, const uint8_t *w, const uint8_t *scale,
                                                int O, int I, int sync);
typedef int (*fn_head_scores_exact)(Dsv4CudaTensor*,const float*,float*);
typedef int (*fn_head_exact_available)(void);
typedef int (*fn_head_scores_batch_exact)(Dsv4CudaTensor*,const float*,int,float*);
typedef int (*fn_head_argmax_batch_exact)(Dsv4CudaTensor*,const float*,int,int*,float*);
typedef int (*fn_indexer_prepare)(Dsv4CudaTensor*,const float*,float*,float*,int);
typedef int (*fn_upload_compressor)(Dsv4CudaTensor**,const uint16_t*,int,int,int);
typedef int (*fn_compressor_project)(Dsv4CudaTensor*,Dsv4CudaTensor*,const float*,float*,float*);
typedef int (*fn_upload_fp8_ref)(Dsv4CudaTensor**,const uint8_t*,const float*,int,int,int,int);
typedef int (*fn_fp8_ref_matmul_resident)(Dsv4CudaTensor*,const float*,int,float*);
typedef int             (*fn_backend_arch_ok)(int device);
typedef const char     *(*fn_backend_name)(void);
typedef long long       (*fn_mem_free_mb)(int device);
typedef int             (*fn_device_unified)(int device);
typedef int             (*fn_stream_drain)(int device);
typedef int             (*fn_mirror_copy)(Dsv4CudaTensor *gate, int run, long long off, const uint8_t *src, long long len);
typedef int             (*fn_mirror_point)(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down,
                                           long long S, const long long *soff, long long Wb, const long long *woff);
typedef int             (*fn_host_pin)(const void *p, long long len);
typedef int             (*fn_mirror_alloc)(Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down,
                                           int Og, int Ig, int Od, int Id, int device);
typedef int             (*fn_mirror_refill)(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down,
                                            const uint8_t *scales, long long S, const long long *soff,
                                            const uint8_t *weights, long long Wb, const long long *woff,
                                            int sync);
typedef long long       (*fn_mirror_check)(Dsv4CudaTensor *gate, int run, const uint8_t *src, long long len);
typedef int             (*fn_upload_fence)(int device, int drain);
typedef int             (*fn_kv_ring_append)(int device, int layer, const float *rows,
                                             int start_pos, int count, int window, int dim);
typedef int             (*fn_kv_comp_append)(int device, int layer, const float *rows,
                                             int start_idx, int count, int dim);
typedef int             (*fn_sparse_attn_batch)(int device, const float *q, const float *vals,
                                                const float *sinks, const int *meta, int value_rows,
                                                int comp_base, int heads, int dim, int tokens,
                                                float scale, float *out);
typedef int             (*fn_head_argmax)(Dsv4CudaTensor *t, const float *x, int *id, float *value);
typedef int             (*fn_final_argmax)(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                           Dsv4CudaTensor *scale, Dsv4CudaTensor *base, Dsv4CudaTensor *norm,
                                           Dsv4CudaTensor *head, int M, int H, float eps, float pre_eps,
                                           int *id, float *value);
typedef int             (*fn_expert_group)(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                                           Dsv4CudaTensor *const *down, const float *weights, int count,
                                           float limit, float *y, const float *x);
typedef int             (*fn_expert_fp8)(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down,
                                         float limit, float *y, const float *x);
typedef int             (*fn_moe)(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                                  Dsv4CudaTensor *const *down, const float *weights, int count,
                                  Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                  Dsv4CudaTensor *shared_down, float limit, float *y, const float *x);
typedef int             (*fn_rmsnorm)(Dsv4CudaActivation *x, Dsv4CudaTensor *weight, float eps, int elements);
typedef int             (*fn_moe_activation)(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                                             Dsv4CudaTensor *const *down, const float *weights, int count,
                                             Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                             Dsv4CudaTensor *shared_down, float limit,
                                             const Dsv4CudaActivation *input, Dsv4CudaActivation *output);
typedef Dsv4CudaExpertSet *(*fn_expert_set_create)(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                                                   Dsv4CudaTensor *const *down, int count,
                                                   Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                                   Dsv4CudaTensor *shared_down);
typedef int             (*fn_expert_bank_slots)(int experts);
typedef long long       (*fn_expert_bank_slot_bytes)(int hidden, int intermediate);
typedef int             (*fn_peer_access)(int a, int b);
typedef int             (*fn_peer_probe)(int device, int peer, char *why, int why_size);
typedef int             (*fn_peer_compute)(int device, int peer);
typedef void            (*fn_peer_best_effort)(int on);
typedef int             (*fn_peer_healthy)(int device);
typedef int             (*fn_lost)(void);
typedef Dsv4CudaExpertSet *(*fn_expert_bank_create)(int count, int hidden, int intermediate, int device,
                                                    Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                                    Dsv4CudaTensor *shared_down);
typedef int             (*fn_expert_bank_upload)(Dsv4CudaExpertSet *set, int expert,
                                                 const uint8_t *gate_weight, const uint8_t *gate_scale,
                                                 const uint8_t *up_weight, const uint8_t *up_scale,
                                                 const uint8_t *down_weight, const uint8_t *down_scale,
                                                 Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down);
typedef int             (*fn_expert_bank_set_shared)(Dsv4CudaExpertSet *set, Dsv4CudaTensor *sg,
                                                     Dsv4CudaTensor *su, Dsv4CudaTensor *sd);
typedef int             (*fn_expert_bank_copy)(Dsv4CudaExpertSet *set, int expert, Dsv4CudaTensor *g, Dsv4CudaTensor *u,
                                               Dsv4CudaTensor *d, Dsv4CudaTensor **gate, Dsv4CudaTensor **up,
                                               Dsv4CudaTensor **down);
typedef int             (*fn_expert_bank_upload_aux)(Dsv4CudaExpertSet *set, int expert,
                            const uint8_t *gw, const uint8_t *gs, const uint8_t *uw, const uint8_t *us,
                            const uint8_t *dw, const uint8_t *ds,
                            Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down);
typedef int             (*fn_expert_bank_upload_tp2)(Dsv4CudaExpertSet *set, int expert, int rank,
                                                     const uint8_t *gate_weight, const uint8_t *gate_scale,
                                                     const uint8_t *up_weight, const uint8_t *up_scale,
                                                     const uint8_t *down_weight, const uint8_t *down_scale);
typedef void            (*fn_expert_set_free)(Dsv4CudaExpertSet *set);
typedef int             (*fn_expert_set_upload_hash)(Dsv4CudaExpertSet *set, const int64_t *map,
                                                    int vocab, int topk);
typedef int (*fn_resident_route_moe)(Dsv4CudaExpertSet*,Dsv4CudaTensor*,Dsv4CudaTensor*,
                                      const int*,float,float,float*,const float*);
typedef int             (*fn_route_moe)(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                                        int token, float routed_scale, Dsv4CudaExpertSet *experts,
                                        float limit, Dsv4CudaActivation *output);
typedef int             (*fn_route_moe_batch)(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate,
                                              Dsv4CudaTensor *bias, const int *tokens, int count,
                                              float routed_scale, Dsv4CudaExpertSet *experts, float limit,
                                              Dsv4CudaActivation *output);
typedef int             (*fn_route_top6_batch)(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate,
                                               Dsv4CudaTensor *bias, int count, float routed_scale,
                                               int *ids, float *weights);
typedef int             (*fn_route_moe_ids_batch)(const Dsv4CudaActivation *input, const int *ids,
                                                  const float *weights, int count,
                                                  Dsv4CudaExpertSet *experts, float limit,
                                                  Dsv4CudaActivation *output);
typedef int             (*fn_route_moe_ep2)(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate,
                                            Dsv4CudaTensor *bias, const Dsv4CudaActivation *peer_input,
                                            Dsv4CudaTensor *peer_gate, Dsv4CudaTensor *peer_bias, int token,
                                            float routed_scale, Dsv4CudaExpertSet *local, Dsv4CudaExpertSet *peer,
                                            float limit, Dsv4CudaActivation *output, Dsv4CudaActivation *peer_output);
typedef int             (*fn_qkv)(Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                                  Dsv4CudaTensor *kv, float eps, float *q_out, float *kv_out, const float *x);
typedef int             (*fn_wo)(Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b, int groups,
                                 float *out, const float *context);
typedef void            (*fn_tensor_free)(Dsv4CudaTensor *t);
typedef long long       (*fn_tensor_bytes)(const Dsv4CudaTensor *t);
typedef int             (*fn_tensor_device)(const Dsv4CudaTensor *t);

/* Resolved pointers, plus a flag so we attempt the load at most once. */
static struct {
    int loaded;        /* 1 = load attempted (success or fail), 0 = not yet */
    int available;     /* 1 = DLL loaded and all symbols resolved */
    HMODULE dll;
    fn_init            init;
    fn_shutdown        shutdown;
    fn_activation_create activation_create;
    fn_activation_free activation_free;
    fn_activation_upload activation_upload;
    fn_activation_download activation_download;
    fn_activation_copy activation_copy;
    fn_activation_copy_range activation_copy_range;
    fn_activation_sync activation_sync;
    fn_activation_device activation_device;
    fn_decode_state_set decode_state_set;
    fn_profiler_start  profiler_start;
    fn_profiler_stop   profiler_stop;
    fn_ledger_label    ledger_label;   /* optional: Ledger's map and window (older DLLs: none) */
    fn_ledger_step     ledger_step;
    fn_graph_begin     graph_begin;
    fn_graph_end       graph_end;
    fn_graph_end_pair  graph_end_pair;
    fn_graph_launch    graph_launch;
    fn_graph_free      graph_free;
    fn_upload_fp8      upload_fp8;
    fn_upload_fp8_bf16 upload_fp8_bf16;
    fn_upload_fp4      upload_fp4;
    fn_upload_bf16     upload_bf16;
    fn_upload_f32      upload_f32;
    fn_mhc_pre         mhc_pre;
    fn_mhc_post        mhc_post;
    fn_attention_first attention_first;
    fn_kv_create       kv_create;
    fn_mhc_pre_norm    mhc_pre_norm;
    fn_mhc_pre_norm_batch mhc_pre_norm_batch;
    fn_mhc_pre_batch   mhc_pre_batch;
    fn_mhc_post_pre    mhc_post_pre;
    fn_mhc_post_pre_norm mhc_post_pre_norm;
    fn_mhc_post_pre_norm_batch mhc_post_pre_norm_batch;
    fn_mhc_post_batch  mhc_post_batch;
    fn_kv_free         kv_free;
    fn_attention_window attention_window;
    fn_attention_sparse_batch attention_sparse_batch;
    fn_attention_output_batch attention_output_batch;
    fn_attention_window_tp2 attention_window_tp2;
    fn_route            route;
    fn_matvec_grouped  matvec_grouped;
    fn_matvec          matvec;
    fn_matmul_batch    matmul_batch;
    fn_matmul_bf16_batch matmul_bf16_batch;
    fn_sparse_attn_batch sparse_attn_batch;
    fn_sparse_attn_batch_cached sparse_attn_batch_cached;
    fn_sparse_attn_batch_cached_idx sparse_attn_batch_cached_idx;
    fn_indexer_score_batch indexer_score_batch;
    fn_proj_batch proj_batch;                       /* optional (V4_ATTN_BATCH_PROJ, older DLLs: 0) */
    fn_proj_batch_release proj_batch_release;       /* optional */
    fn_fp8_ref_matmul fp8_ref_matmul;
    /* optional, V4_LAYER_FUSED: a decode token's attention on the device */
    fn_indexer_resident indexer_resident;
    fn_indexer_keys_sync indexer_keys_sync;
    fn_attn_decode_chain attn_decode_chain;
    fn_attn_prefill_chain attn_prefill_chain;   /* optional, V4_PREFILL_CHAIN */
    fn_attn_decode_fused attn_decode_fused;
    fn_matmul_bf16_multi matmul_bf16_multi;
    fn_decode_proj_multi decode_proj_multi;
    fn_indexer_prepare indexer_prepare;
    fn_upload_compressor upload_compressor;
    fn_upload_compressor upload_head_exact;
    fn_head_scores_exact head_scores_exact;
    fn_head_exact_available head_exact_available;   /* optional (older DLLs: 0) */
    fn_head_scores_batch_exact head_scores_batch_exact;
    fn_head_argmax_batch_exact head_argmax_batch_exact;
    fn_compressor_project compressor_project;
    fn_upload_fp8_ref upload_fp8_ref;
    fn_fp8_ref_matmul_resident fp8_ref_matmul_resident;
    fn_tensor_refill_fp4 tensor_refill_fp4;
    fn_backend_arch_ok backend_arch_ok;   /* optional */
    fn_backend_name backend_name;         /* optional */
    char loaded_name[64];
    fn_mem_free_mb mem_free_mb;
    fn_device_unified device_unified;     /* optional: older DLLs answer 0 (discrete) */
    fn_stream_drain stream_drain;                /* optional (older DLLs) */
    fn_mirror_copy mirror_copy;                  /* optional: the piece uploads (V4_UPLOAD_PIECES) */
    fn_mirror_point mirror_point;
    fn_host_pin host_pin;
    fn_mirror_alloc mirror_alloc;                /* optional: block mirrors (V4_MIRROR_BLOCK) */
    fn_mirror_refill mirror_refill;
    fn_mirror_check mirror_check;
    fn_upload_fence upload_fence;                /* optional: the decode uploader thread (V4_UPLOAD_THREAD) */
    fn_kv_ring_append kv_ring_append;
    fn_kv_comp_append kv_comp_append;
    fn_head_argmax     head_argmax;
    fn_final_argmax    final_argmax;
    fn_expert_group    expert_group;
    fn_expert_fp8      expert_fp8;
    fn_moe             moe;
    fn_rmsnorm         rmsnorm;
    fn_moe_activation  moe_activation;
    fn_expert_set_create expert_set_create;
    fn_expert_bank_create expert_bank_create;
    fn_expert_bank_slots expert_bank_slots; /* optional (older DLLs: 256 only) */
    fn_expert_bank_slot_bytes expert_bank_slot_bytes; /* optional (older DLLs) */
    fn_peer_access peer_access; /* optional (older DLLs: no peer mirror pool) */
    fn_peer_probe peer_probe;   /* optional (older DLLs: no peer mirror pool) */
    fn_peer_compute peer_compute; /* optional (older DLLs: reported as in-place reads) */
    fn_peer_best_effort set_peer_best_effort; /* optional (older DLLs: strict) */
    fn_peer_healthy peer_healthy; /* optional (older DLLs: never latch a peer off) */
    fn_lost lost;                 /* optional (older DLLs: never latch CUDA off) */
    fn_expert_bank_upload expert_bank_upload;
    fn_expert_bank_set_shared expert_bank_set_shared;
    fn_expert_bank_upload_tp2 expert_bank_upload_tp2;
    fn_expert_bank_upload_aux expert_bank_upload_aux; /* optional (older DLLs) */
    fn_expert_bank_copy expert_bank_copy; /* optional (older DLLs) */
    fn_expert_set_free expert_set_free;
    fn_expert_set_upload_hash expert_set_upload_hash;
    fn_resident_route_moe resident_route_moe;
    fn_route_moe       route_moe;
    fn_route_moe_batch route_moe_batch;
    fn_route_top6_batch route_top6_batch;
    fn_route_moe_ids_batch route_moe_ids_batch;
    fn_route_moe_ep2   route_moe_ep2;
    fn_qkv             qkv;
    fn_wo              wo;
    fn_wo              wo_decode;
    fn_tensor_free     tensor_free;
    fn_tensor_bytes    tensor_bytes;
    fn_tensor_device   tensor_device;
} g_dsv4;

/* One-shot loader: mirror of coli_cuda_load(). A bare name is loaded from the
 * engine's OWN directory by absolute path, never from the CWD (classic DLL
 * hijacking); so is a relative path (sub\x.dll), as before. An absolute path
 * (COLI_DSV4_DLL=C:\x\coli_cuda_dsv4_dg.dll, C:/x/..., \\server\share\...) is
 * the user's explicit choice: that file is loaded, never glued onto the
 * engine's folder. Either way its imports (the CUDA runtime) resolve
 * from the DLL's own folder, System32 and PATH, never the CWD: dsv4_cuda_load
 * takes the CWD out of the search order first (SetDllDirectoryA("")). */
/* *present: whether the file exists at all, so a failure can say "not there"
 * apart from "a DLL it needs is missing" -- Windows reports both as error 126
 * (#2047). dllpath receives the path that was tried. */
static HMODULE dsv4_load_one(const char *name, int *present, char *dllpath, DWORD size){
    HMODULE dll = NULL;
    *present = 0;
    snprintf(dllpath, size, "%s", name);
    /* absolute: a drive letter and a separator, or a UNC / \\?\ prefix; never CWD-relative */
    int absolute = (name[0] && name[1] == ':' && (name[2] == '\\' || name[2] == '/'))
                || ((name[0] == '\\' || name[0] == '/') && (name[1] == '\\' || name[1] == '/'));
    if(absolute){
        /* GetFullPathNameA also turns '/' into '\', which LOAD_WITH_ALTERED_SEARCH_PATH needs */
        DWORD n = GetFullPathNameA(name, size, dllpath, NULL);
        if(n == 0 || n >= size){
            if(n >= size) SetLastError(ERROR_FILENAME_EXCED_RANGE);   /* GetFullPathNameA leaves it stale */
            snprintf(dllpath, size, "%s", name);
            return NULL;
        }
        *present = GetFileAttributesA(dllpath) != INVALID_FILE_ATTRIBUTES;
        return LoadLibraryExA(dllpath, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    DWORD mn = GetModuleFileNameA(NULL, dllpath, size);
    char *slash = mn > 0 && mn < size ? strrchr(dllpath, '\\') : NULL;
    if(slash && (size_t)(slash + 1 - dllpath) + strlen(name) + 1 <= size){
        strcpy(slash + 1, name);
        *present = GetFileAttributesA(dllpath) != INVALID_FILE_ATTRIBUTES;
        dll = LoadLibraryExA(dllpath, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    } else snprintf(dllpath, size, "%s", name);
    if(!dll){
        DWORD err = GetLastError();
        /* Fallback by name, restricted to the app dir and System32 — never CWD. */
        dll = LoadLibraryExA(name, NULL,
            LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!dll) SetLastError(err);   /* the cause of the engine-folder attempt, which the message names */
    }
    return dll;
}

static int dsv4_cuda_resolve(const char *dllname);

static int dsv4_cuda_load(void){
    if(g_dsv4.loaded) return g_dsv4.available;
    g_dsv4.loaded = 1;
    const char *forced = getenv("COLI_DSV4_DLL");
    const char *candidates[3];
    int n = 0;
    if(forced && *forced) candidates[n++] = forced;
    else { candidates[n++] = DSV4_BACKEND_DLL_DG; candidates[n++] = DSV4_BACKEND_DLL; }
    /* why each candidate was passed over, for the closing line (#1906: it named no cause) */
    char why[2048]; size_t wn = 0; why[0] = 0;
    char dllpath[MAX_PATH];
    /* LOAD_WITH_ALTERED_SEARCH_PATH looks in the CWD before PATH, where the CUDA runtime
     * often lives: a cudart64_*.dll planted in the CWD would run inside the engine. ""
     * drops the CWD from this process's search orders and keeps PATH. */
    SetDllDirectoryA("");
    for(int i = 0; i < n; i++){
        int present = 0;
        g_dsv4.dll = dsv4_load_one(candidates[i], &present, dllpath, (DWORD)sizeof(dllpath));
        if(!g_dsv4.dll){
            DWORD err = GetLastError();
            int w = snprintf(why + wn, sizeof(why) - wn, "%s%s: %s (tried %s, Windows error %lu)", wn ? "; " : "", candidates[i],
                             err == ERROR_FILENAME_EXCED_RANGE || err == ERROR_INVALID_NAME ? "path too long or invalid"
                             : !present ? "no such file (the Windows CUDA package carries it)"
                             : err == ERROR_MOD_NOT_FOUND ? "present, but a DLL it needs is missing (the CUDA runtime "
                               "cudart64_*.dll, and cublasLt64_*.dll for a DSV4_TC=1 build, beside it or on PATH, "
                               "or the NVIDIA driver's nvcuda.dll)"
                             : err == ERROR_BAD_EXE_FORMAT ? "not a 64-bit DLL" : "not loadable", dllpath, (unsigned long)err);
            if(w > 0 && (size_t)w < sizeof(why) - wn) wn += (size_t)w;
            continue;
        }
        if(!dsv4_cuda_resolve(candidates[i])){                 /* unloaded inside; it said which symbol */
            int w = snprintf(why + wn, sizeof(why) - wn, "%s%s: a missing symbol", wn ? "; " : "", candidates[i]);
            if(w > 0 && (size_t)w < sizeof(why) - wn) wn += (size_t)w;
            continue;
        }
        /* Optional compatibility probe: a build whose kernels cannot run on
         * device 0 says so, and the next candidate is tried. */
        if(g_dsv4.backend_arch_ok && !g_dsv4.backend_arch_ok(0)){
            fprintf(stderr, DSV4_VENDOR_TAG " %s does not fit this GPU; trying the next backend\n",
                    candidates[i]);
            int w = snprintf(why + wn, sizeof(why) - wn, "%s%s: not built for this GPU", wn ? "; " : "", candidates[i]);
            if(w > 0 && (size_t)w < sizeof(why) - wn) wn += (size_t)w;
            FreeLibrary(g_dsv4.dll); g_dsv4.dll = NULL;
            memset(&g_dsv4, 0, sizeof(g_dsv4)); g_dsv4.loaded = 1;
            continue;
        }
        const char *base = candidates[i];   /* the file name; path= says where */
        for(const char *p = base; *p; p++) if(*p == '\\' || *p == '/' || *p == ':') base = p + 1;
        snprintf(g_dsv4.loaded_name, sizeof(g_dsv4.loaded_name), "%s", base);
        DWORD pn = GetModuleFileNameA(g_dsv4.dll, dllpath, (DWORD)sizeof(dllpath));
        fprintf(stderr, DSV4_VENDOR_TAG " backend=%s (%s) path=%s\n", base,
                g_dsv4.backend_name ? g_dsv4.backend_name() : "unknown",
                pn > 0 && pn < sizeof(dllpath) ? dllpath : "?");
        g_dsv4.available = 1;
        return 1;
    }
    fprintf(stderr, DSV4_VENDOR_TAG " no usable backend DLL (%s); GPU tier disabled (CPU path remains active). "
                    "The DLLs need an sm_80+ GPU (Ampere or newer); Pascal, Volta and Turing take a build with "
                    "CUDA_ARCH=portable-pre-ampere NO_TC=1 and CUDA <= 12.9 (docs/deepseek-v4.md).\n",
            wn ? why : DSV4_BACKEND_DLL_DG " / " DSV4_BACKEND_DLL);
    return 0;
}

static int dsv4_cuda_resolve(const char *dllname){
    /* Mandatory symbol: missing backend means the DLL is unusable, so unload. */
    #define RESOLVE(name, type) \
        _Pragma("GCC diagnostic push") \
        _Pragma("GCC diagnostic ignored \"-Wcast-function-type\"") \
        g_dsv4.name = (type)GetProcAddress(g_dsv4.dll, "dsv4_cuda_" #name); \
        _Pragma("GCC diagnostic pop") \
        if(!g_dsv4.name){ \
            fprintf(stderr, DSV4_VENDOR_TAG " %s missing symbol dsv4_cuda_" #name "\n", dllname); \
            FreeLibrary(g_dsv4.dll); g_dsv4.dll = NULL; \
            return 0; }

    RESOLVE(init, fn_init);
    RESOLVE(shutdown, fn_shutdown);
    RESOLVE(activation_create, fn_activation_create);
    RESOLVE(activation_free, fn_activation_free);
    RESOLVE(activation_upload, fn_activation_upload);
    RESOLVE(activation_download, fn_activation_download);
    RESOLVE(activation_copy, fn_activation_copy);
    RESOLVE(activation_copy_range, fn_activation_copy_range);
    RESOLVE(activation_sync, fn_activation_sync);
    RESOLVE(activation_device, fn_activation_device);
    RESOLVE(decode_state_set, fn_decode_state_set);
    RESOLVE(profiler_start, fn_profiler_start);
    RESOLVE(profiler_stop, fn_profiler_stop);
    RESOLVE(graph_begin, fn_graph_begin);
    RESOLVE(graph_end, fn_graph_end);
    RESOLVE(graph_end_pair, fn_graph_end_pair);
    RESOLVE(graph_launch, fn_graph_launch);
    RESOLVE(graph_free, fn_graph_free);
    RESOLVE(upload_fp8, fn_upload_fp8);
    RESOLVE(upload_fp8_bf16, fn_upload_fp8_bf16);
    RESOLVE(upload_fp4, fn_upload_fp4);
    RESOLVE(upload_bf16, fn_upload_bf16);
    RESOLVE(upload_f32, fn_upload_f32);
    RESOLVE(mhc_pre, fn_mhc_pre);
    RESOLVE(mhc_post, fn_mhc_post);
    RESOLVE(attention_first, fn_attention_first);
    RESOLVE(kv_create, fn_kv_create);
    RESOLVE(mhc_pre_norm, fn_mhc_pre_norm);
    RESOLVE(mhc_pre_norm_batch, fn_mhc_pre_norm_batch);
    RESOLVE(mhc_pre_batch, fn_mhc_pre_batch);
    RESOLVE(mhc_post_pre, fn_mhc_post_pre);
    RESOLVE(mhc_post_pre_norm, fn_mhc_post_pre_norm);
    RESOLVE(mhc_post_pre_norm_batch, fn_mhc_post_pre_norm_batch);
    RESOLVE(mhc_post_batch, fn_mhc_post_batch);
    RESOLVE(kv_free, fn_kv_free);
    RESOLVE(attention_window, fn_attention_window);
    RESOLVE(attention_sparse_batch, fn_attention_sparse_batch);
    RESOLVE(attention_output_batch, fn_attention_output_batch);
    RESOLVE(attention_window_tp2, fn_attention_window_tp2);
    RESOLVE(route, fn_route);
    RESOLVE(matvec_grouped, fn_matvec_grouped);
    RESOLVE(matvec, fn_matvec);
    RESOLVE(matmul_batch, fn_matmul_batch);
    RESOLVE(matmul_bf16_batch, fn_matmul_bf16_batch);
    RESOLVE(sparse_attn_batch, fn_sparse_attn_batch);
    RESOLVE(sparse_attn_batch_cached, fn_sparse_attn_batch_cached);
    RESOLVE(sparse_attn_batch_cached_idx, fn_sparse_attn_batch_cached_idx);
    RESOLVE(indexer_score_batch, fn_indexer_score_batch);
    RESOLVE(fp8_ref_matmul, fn_fp8_ref_matmul);
    /* optional (V4_LAYER_FUSED): a DLL without these exports keeps the tier
     * alive, and the engine keeps the paths it had */
    g_dsv4.indexer_resident = (fn_indexer_resident)GetProcAddress(g_dsv4.dll, "dsv4_cuda_indexer_resident");
    g_dsv4.indexer_keys_sync = (fn_indexer_keys_sync)GetProcAddress(g_dsv4.dll, "dsv4_cuda_indexer_keys_sync");
    g_dsv4.attn_decode_chain = (fn_attn_decode_chain)GetProcAddress(g_dsv4.dll, "dsv4_cuda_attn_decode_chain");
    g_dsv4.attn_prefill_chain = (fn_attn_prefill_chain)GetProcAddress(g_dsv4.dll, "dsv4_cuda_attn_prefill_chain");
    g_dsv4.attn_decode_fused = (fn_attn_decode_fused)GetProcAddress(g_dsv4.dll, "dsv4_cuda_attn_decode_fused");
    g_dsv4.matmul_bf16_multi = (fn_matmul_bf16_multi)GetProcAddress(g_dsv4.dll, "dsv4_cuda_matmul_bf16_multi");
    g_dsv4.decode_proj_multi = (fn_decode_proj_multi)GetProcAddress(g_dsv4.dll, "dsv4_cuda_decode_proj_multi");
    g_dsv4.upload_head_exact = (fn_upload_compressor)GetProcAddress(g_dsv4.dll, "dsv4_cuda_upload_head_exact");
    g_dsv4.head_scores_exact = (fn_head_scores_exact)GetProcAddress(g_dsv4.dll, "dsv4_cuda_head_scores_exact");
    g_dsv4.head_exact_available = (fn_head_exact_available)GetProcAddress(g_dsv4.dll, "dsv4_cuda_head_exact_available");
    g_dsv4.head_scores_batch_exact = (fn_head_scores_batch_exact)GetProcAddress(g_dsv4.dll, "dsv4_cuda_head_scores_batch_exact");
    g_dsv4.head_argmax_batch_exact = (fn_head_argmax_batch_exact)GetProcAddress(g_dsv4.dll, "dsv4_cuda_head_argmax_batch_exact");
    g_dsv4.indexer_prepare = (fn_indexer_prepare)GetProcAddress(g_dsv4.dll, "dsv4_cuda_indexer_prepare");
    g_dsv4.upload_compressor = (fn_upload_compressor)GetProcAddress(g_dsv4.dll, "dsv4_cuda_upload_compressor");
    g_dsv4.compressor_project = (fn_compressor_project)GetProcAddress(g_dsv4.dll, "dsv4_cuda_compressor_project");
    g_dsv4.upload_fp8_ref = (fn_upload_fp8_ref)GetProcAddress(g_dsv4.dll, "dsv4_cuda_upload_fp8_ref");
    g_dsv4.fp8_ref_matmul_resident = (fn_fp8_ref_matmul_resident)GetProcAddress(g_dsv4.dll, "dsv4_cuda_fp8_ref_matmul_resident");
    RESOLVE(tensor_refill_fp4, fn_tensor_refill_fp4);
    RESOLVE(mem_free_mb, fn_mem_free_mb);
    RESOLVE(kv_ring_append, fn_kv_ring_append);
    RESOLVE(kv_comp_append, fn_kv_comp_append);
    RESOLVE(head_argmax, fn_head_argmax);
    RESOLVE(final_argmax, fn_final_argmax);
    RESOLVE(expert_group, fn_expert_group);
    RESOLVE(expert_fp8, fn_expert_fp8);
    RESOLVE(moe, fn_moe);
    RESOLVE(rmsnorm, fn_rmsnorm);
    RESOLVE(moe_activation, fn_moe_activation);
    RESOLVE(expert_set_create, fn_expert_set_create);
    RESOLVE(expert_bank_create, fn_expert_bank_create);
    RESOLVE(expert_bank_upload, fn_expert_bank_upload);
    RESOLVE(expert_bank_set_shared, fn_expert_bank_set_shared);
    RESOLVE(expert_bank_upload_tp2, fn_expert_bank_upload_tp2);
    RESOLVE(expert_set_free, fn_expert_set_free);
    RESOLVE(expert_set_upload_hash, fn_expert_set_upload_hash);
    g_dsv4.resident_route_moe = (fn_resident_route_moe)GetProcAddress(g_dsv4.dll, "dsv4_cuda_resident_route_moe");
    RESOLVE(route_moe, fn_route_moe);
    RESOLVE(route_moe_batch, fn_route_moe_batch);
    RESOLVE(route_top6_batch, fn_route_top6_batch);
    RESOLVE(route_moe_ids_batch, fn_route_moe_ids_batch);
    RESOLVE(route_moe_ep2, fn_route_moe_ep2);
    RESOLVE(qkv, fn_qkv);
    RESOLVE(wo, fn_wo);
    g_dsv4.wo_decode = (fn_wo)GetProcAddress(g_dsv4.dll, "dsv4_cuda_wo_decode");
    RESOLVE(tensor_free, fn_tensor_free);
    RESOLVE(tensor_bytes, fn_tensor_bytes);
    RESOLVE(tensor_device, fn_tensor_device);
    #undef RESOLVE
    /* Optional probes (older DLLs lack them). */
    _Pragma("GCC diagnostic push")
    _Pragma("GCC diagnostic ignored \"-Wcast-function-type\"")
    g_dsv4.backend_arch_ok = (fn_backend_arch_ok)GetProcAddress(g_dsv4.dll, "dsv4_cuda_backend_arch_ok");
    g_dsv4.device_unified = (fn_device_unified)GetProcAddress(g_dsv4.dll, "dsv4_cuda_device_unified");
    /* optional: an older DLL without the export keeps the whole tier alive;
     * the engine probes this and simply stays on synchronous attaches. */
    g_dsv4.stream_drain = (fn_stream_drain)GetProcAddress(g_dsv4.dll, "dsv4_cuda_stream_drain");
    g_dsv4.mirror_copy = (fn_mirror_copy)GetProcAddress(g_dsv4.dll, "dsv4_cuda_mirror_copy");
    g_dsv4.mirror_point = (fn_mirror_point)GetProcAddress(g_dsv4.dll, "dsv4_cuda_mirror_point");
    g_dsv4.host_pin = (fn_host_pin)GetProcAddress(g_dsv4.dll, "dsv4_cuda_host_pin");
    g_dsv4.mirror_alloc = (fn_mirror_alloc)GetProcAddress(g_dsv4.dll, "dsv4_cuda_mirror_alloc");
    g_dsv4.ledger_label = (fn_ledger_label)GetProcAddress(g_dsv4.dll, "dsv4_cuda_ledger_label");
    g_dsv4.ledger_step = (fn_ledger_step)GetProcAddress(g_dsv4.dll, "dsv4_cuda_ledger_step");
    g_dsv4.mirror_refill = (fn_mirror_refill)GetProcAddress(g_dsv4.dll, "dsv4_cuda_mirror_refill");
    g_dsv4.mirror_check = (fn_mirror_check)GetProcAddress(g_dsv4.dll, "dsv4_cuda_mirror_check");
    g_dsv4.upload_fence = (fn_upload_fence)GetProcAddress(g_dsv4.dll, "dsv4_cuda_upload_fence");
    g_dsv4.expert_bank_upload_aux = (fn_expert_bank_upload_aux)GetProcAddress(g_dsv4.dll, "dsv4_cuda_expert_bank_upload_aux");
    g_dsv4.expert_bank_copy = (fn_expert_bank_copy)GetProcAddress(g_dsv4.dll, "dsv4_cuda_expert_bank_copy");
    g_dsv4.expert_bank_slots = (fn_expert_bank_slots)GetProcAddress(g_dsv4.dll, "dsv4_cuda_expert_bank_slots");
    g_dsv4.expert_bank_slot_bytes = (fn_expert_bank_slot_bytes)GetProcAddress(g_dsv4.dll, "dsv4_cuda_expert_bank_slot_bytes");
    g_dsv4.peer_access = (fn_peer_access)GetProcAddress(g_dsv4.dll, "dsv4_cuda_peer_access");
    g_dsv4.peer_probe = (fn_peer_probe)GetProcAddress(g_dsv4.dll, "dsv4_cuda_peer_probe");
    g_dsv4.peer_compute = (fn_peer_compute)GetProcAddress(g_dsv4.dll, "dsv4_cuda_peer_compute");
    g_dsv4.set_peer_best_effort = (fn_peer_best_effort)GetProcAddress(g_dsv4.dll, "dsv4_cuda_set_peer_best_effort");
    g_dsv4.peer_healthy = (fn_peer_healthy)GetProcAddress(g_dsv4.dll, "dsv4_cuda_peer_healthy");
    g_dsv4.lost = (fn_lost)GetProcAddress(g_dsv4.dll, "dsv4_cuda_lost");
    g_dsv4.backend_name = (fn_backend_name)GetProcAddress(g_dsv4.dll, "dsv4_cuda_backend_name");
    g_dsv4.proj_batch = (fn_proj_batch)GetProcAddress(g_dsv4.dll, "dsv4_cuda_proj_batch");
    g_dsv4.proj_batch_release = (fn_proj_batch_release)GetProcAddress(g_dsv4.dll, "dsv4_cuda_proj_batch_release");
    if (!g_dsv4.proj_batch || !g_dsv4.proj_batch_release) {
        g_dsv4.proj_batch = NULL;
        g_dsv4.proj_batch_release = NULL;
    }
    _Pragma("GCC diagnostic pop")
    return 1;
}

/* ---- Public wrappers: match backend_cuda_dsv4.h signatures exactly.
 * Each forwards to the resolved pointer; if the DLL never loaded, return the
 * "not initialized" result the engine already handles (0 / NULL), so the
 * engine falls back to CPU. ---- */

int dsv4_cuda_init(const int *devices, int count){
    if(!dsv4_cuda_load()) return 0;
    return g_dsv4.init(devices, count);
}

void dsv4_cuda_shutdown(void){
    if(g_dsv4.available && g_dsv4.shutdown) g_dsv4.shutdown();
    if(g_dsv4.dll){ FreeLibrary(g_dsv4.dll); g_dsv4.dll = NULL; }
    g_dsv4.available = 0;
}

Dsv4CudaActivation *dsv4_cuda_activation_create(int device, long long elements){
    if(!g_dsv4.available) return NULL;
    return g_dsv4.activation_create(device, elements);
}

void dsv4_cuda_activation_free(Dsv4CudaActivation *a){
    if(g_dsv4.available && g_dsv4.activation_free) g_dsv4.activation_free(a);
}

int dsv4_cuda_activation_upload(Dsv4CudaActivation *a, const float *x, long long elements){
    if(!g_dsv4.available) return 0;
    return g_dsv4.activation_upload(a, x, elements);
}

int dsv4_cuda_activation_download(float *x, const Dsv4CudaActivation *a, long long elements){
    if(!g_dsv4.available) return 0;
    return g_dsv4.activation_download(x, a, elements);
}

int dsv4_cuda_activation_copy(Dsv4CudaActivation *dst, const Dsv4CudaActivation *src, long long elements){
    if(!g_dsv4.available) return 0;
    return g_dsv4.activation_copy(dst, src, elements);
}

int dsv4_cuda_activation_copy_range(Dsv4CudaActivation *dst, long long dst_offset,
                                    const Dsv4CudaActivation *src, long long src_offset,
                                    long long elements){
    if(!g_dsv4.available) return 0;
    return g_dsv4.activation_copy_range(dst, dst_offset, src, src_offset, elements);
}

int dsv4_cuda_activation_sync(const Dsv4CudaActivation *a){
    if(!g_dsv4.available) return 0;
    return g_dsv4.activation_sync(a);
}

int dsv4_cuda_activation_device(const Dsv4CudaActivation *a){
    if(!g_dsv4.available) return -1;
    return g_dsv4.activation_device(a);
}

int dsv4_cuda_decode_state_set(int device, int token, int position){
    if(!g_dsv4.available) return 0;
    return g_dsv4.decode_state_set(device, token, position);
}

void dsv4_cuda_profiler_start(void){
    if(g_dsv4.available && g_dsv4.profiler_start) g_dsv4.profiler_start();
}

void dsv4_cuda_profiler_stop(void){
    if(g_dsv4.available && g_dsv4.profiler_stop) g_dsv4.profiler_stop();
}

void dsv4_cuda_ledger_label(const char *kind, const char *name){
    if(g_dsv4.available && g_dsv4.ledger_label) g_dsv4.ledger_label(kind, name);
}

void dsv4_cuda_ledger_step(void){
    if(g_dsv4.available && g_dsv4.ledger_step) g_dsv4.ledger_step();
}

int dsv4_cuda_graph_begin(int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.graph_begin(device);
}

Dsv4CudaGraph *dsv4_cuda_graph_end(int device){
    if(!g_dsv4.available) return NULL;
    return g_dsv4.graph_end(device);
}

int dsv4_cuda_graph_end_pair(int primary, int peer, Dsv4CudaGraph **primary_graph, Dsv4CudaGraph **peer_graph){
    if(!g_dsv4.available) return 0;
    return g_dsv4.graph_end_pair(primary, peer, primary_graph, peer_graph);
}

int dsv4_cuda_graph_launch(Dsv4CudaGraph *graph){
    if(!g_dsv4.available) return 0;
    return g_dsv4.graph_launch(graph);
}

void dsv4_cuda_graph_free(Dsv4CudaGraph *graph){
    if(g_dsv4.available && g_dsv4.graph_free) g_dsv4.graph_free(graph);
}

int dsv4_cuda_upload_fp8(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale, int O, int I, int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.upload_fp8(t, w, scale, O, I, device);
}

int dsv4_cuda_upload_fp8_bf16(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale, int O, int I, int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.upload_fp8_bf16(t, w, scale, O, I, device);
}

int dsv4_cuda_upload_fp4(Dsv4CudaTensor **t, const uint8_t *w, const uint8_t *scale, int O, int I, int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.upload_fp4(t, w, scale, O, I, device);
}

int dsv4_cuda_upload_bf16(Dsv4CudaTensor **t, const uint16_t *w, int O, int I, int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.upload_bf16(t, w, O, I, device);
}

int dsv4_cuda_upload_f32(Dsv4CudaTensor **t, const float *w, int O, int I, int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.upload_f32(t, w, O, I, device);
}

int dsv4_cuda_mhc_pre(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn, Dsv4CudaTensor *scale,
                      Dsv4CudaTensor *base, int M, int H, float rms_eps, float pre_eps, float sink_eps,
                      float post_mult, int sink_iters, Dsv4CudaActivation *state, Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_pre(residual, fn, scale, base, M, H, rms_eps, pre_eps, sink_eps, post_mult,
                          sink_iters, state, input);
}

int dsv4_cuda_mhc_post(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                       const Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_post(x, residual, state, M, H, out);
}

int dsv4_cuda_attention_first(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                              Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                              Dsv4CudaTensor *wkv, Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink,
                              Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b, int heads, int head_dim,
                              int qk_rope, int groups, float eps, Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.attention_first(input, attn_norm, q_a, q_norm, q_b, wkv, kv_norm, sink, wo_a, wo_b,
                                  heads, head_dim, qk_rope, groups, eps, output);
}

Dsv4CudaKvCache *dsv4_cuda_kv_create(int device, int window, int head_dim, int max_tokens,
                                     int rope_pairs, const float *rope_cos, const float *rope_sin,
                                     const float *compress_cos, const float *compress_sin){
    if(!g_dsv4.available) return NULL;
    return g_dsv4.kv_create(device, window, head_dim, max_tokens, rope_pairs,
                            rope_cos, rope_sin, compress_cos, compress_sin);
}

int dsv4_cuda_mhc_pre_norm(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn, Dsv4CudaTensor *scale,
                           Dsv4CudaTensor *base, Dsv4CudaTensor *norm, int M, int H, float rms_eps,
                           float pre_eps, float sink_eps, float post_mult, int sink_iters, float norm_eps,
                           Dsv4CudaActivation *state, Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_pre_norm(residual, fn, scale, base, norm, M, H, rms_eps, pre_eps, sink_eps,
                               post_mult, sink_iters, norm_eps, state, input);
}

int dsv4_cuda_mhc_pre_norm_batch(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn,
                                 Dsv4CudaTensor *scale, Dsv4CudaTensor *base, Dsv4CudaTensor *norm,
                                 int tokens, int H, Dsv4CudaActivation *state, Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_pre_norm_batch(residual, fn, scale, base, norm, tokens, H, state, input);
}

int dsv4_cuda_mhc_pre_batch(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn, Dsv4CudaTensor *scale,
                            Dsv4CudaTensor *base, int tokens, int H, Dsv4CudaActivation *state,
                            Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_pre_batch(residual, fn, scale, base, tokens, H, state, input);
}

int dsv4_cuda_mhc_post_pre(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                           Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out,
                           Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                           float rms_eps, float pre_eps, float sink_eps, float post_mult, int sink_iters,
                           Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_post_pre(x, residual, state, M, H, out, fn, scale, base,
                               rms_eps, pre_eps, sink_eps, post_mult, sink_iters, input);
}

int dsv4_cuda_mhc_post_pre_norm(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                Dsv4CudaActivation *state, int M, int H, Dsv4CudaActivation *out,
                                Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                                Dsv4CudaTensor *norm, float rms_eps, float pre_eps, float sink_eps,
                                float post_mult, int sink_iters, float norm_eps, Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_post_pre_norm(x, residual, state, M, H, out, fn, scale, base, norm,
                                    rms_eps, pre_eps, sink_eps, post_mult, sink_iters, norm_eps, input);
}

int dsv4_cuda_mhc_post_pre_norm_batch(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                                      Dsv4CudaActivation *state, int tokens, int H, Dsv4CudaActivation *out,
                                      Dsv4CudaTensor *fn, Dsv4CudaTensor *scale, Dsv4CudaTensor *base,
                                      Dsv4CudaTensor *norm, Dsv4CudaActivation *input){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_post_pre_norm_batch(x, residual, state, tokens, H, out, fn, scale, base, norm, input);
}

int dsv4_cuda_mhc_post_batch(const Dsv4CudaActivation *x, const Dsv4CudaActivation *residual,
                             const Dsv4CudaActivation *state, int tokens, int H, Dsv4CudaActivation *out){
    if(!g_dsv4.available) return 0;
    return g_dsv4.mhc_post_batch(x, residual, state, tokens, H, out);
}

void dsv4_cuda_kv_free(Dsv4CudaKvCache *cache){
    if(g_dsv4.available && g_dsv4.kv_free) g_dsv4.kv_free(cache);
}

int dsv4_cuda_attention_window(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                               Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                               Dsv4CudaTensor *wkv, Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink,
                               Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b,
                               Dsv4CudaTensor *compress_wkv, Dsv4CudaTensor *compress_wgate,
                               Dsv4CudaTensor *compress_ape, Dsv4CudaTensor *compress_norm,
                               int compress_ratio, int heads, int head_dim, int qk_rope, int groups,
                               int pos, float eps, Dsv4CudaKvCache *cache, Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.attention_window(input, attn_norm, q_a, q_norm, q_b, wkv, kv_norm, sink, wo_a, wo_b,
                                   compress_wkv, compress_wgate, compress_ape, compress_norm,
                                   compress_ratio, heads, head_dim, qk_rope, groups, pos, eps, cache, output);
}

int dsv4_cuda_attention_sparse_batch(const Dsv4CudaActivation *input, Dsv4CudaTensor *attn_norm,
                                     Dsv4CudaTensor *qkv, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b,
                                     Dsv4CudaTensor *kv_norm, Dsv4CudaTensor *sink, int heads,
                                     int head_dim, int start_pos, int tokens, float eps,
                                     Dsv4CudaKvCache *cache, Dsv4CudaActivation *context){
    if(!g_dsv4.available) return 0;
    return g_dsv4.attention_sparse_batch(input, attn_norm, qkv, q_norm, q_b, kv_norm, sink, heads,
                                         head_dim, start_pos, tokens, eps, cache, context);
}

int dsv4_cuda_attention_output_batch(const Dsv4CudaActivation *context, Dsv4CudaTensor *wo_a,
                                     Dsv4CudaTensor *wo_b, int groups, int tokens, Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.attention_output_batch(context, wo_a, wo_b, groups, tokens, output);
}

int dsv4_cuda_attention_window_tp2(const Dsv4CudaActivation *input, Dsv4CudaActivation *peer_input,
                                   const Dsv4CudaAttentionWeights *primary, const Dsv4CudaAttentionWeights *peer,
                                   int compress_ratio, int heads, int head_dim, int qk_rope, int groups,
                                   int pos, float eps, Dsv4CudaKvCache *cache, Dsv4CudaKvCache *peer_cache,
                                   Dsv4CudaActivation *output, Dsv4CudaActivation *peer_output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.attention_window_tp2(input, peer_input, primary, peer, compress_ratio, heads, head_dim,
                                       qk_rope, groups, pos, eps, cache, peer_cache, output, peer_output);
}

int dsv4_cuda_route(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                    const int *fixed_ids, float routed_scale, int ids[6], float weights[6]){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route(input, gate, bias, fixed_ids, routed_scale, ids, weights);
}

int dsv4_cuda_matvec_grouped(Dsv4CudaTensor *t, float *y, const float *x, int groups){
    if(!g_dsv4.available) return 0;
    return g_dsv4.matvec_grouped(t, y, x, groups);
}

int dsv4_cuda_matvec(Dsv4CudaTensor *t, float *y, const float *x){
    if(!g_dsv4.available) return 0;
    return g_dsv4.matvec(t, y, x);
}

int dsv4_cuda_matmul_batch(Dsv4CudaTensor *t, const Dsv4CudaActivation *input, int tokens,
                           Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.matmul_batch(t, input, tokens, output);
}

int dsv4_cuda_matmul_bf16_batch(Dsv4CudaTensor *t, const float *x, int tokens, float *y){
    if(!g_dsv4.available) return 0;
    return g_dsv4.matmul_bf16_batch(t, x, tokens, y);
}

int dsv4_cuda_sparse_attn_batch(int device, const float *q, const float *vals, const float *sinks,
                                const int *meta, int value_rows, int comp_base, int heads, int dim,
                                int tokens, float scale, float *out){
    if(!g_dsv4.available) return 0;
    return g_dsv4.sparse_attn_batch(device, q, vals, sinks, meta, value_rows, comp_base,
                                    heads, dim, tokens, scale, out);
}

int dsv4_cuda_sparse_attn_batch_cached(int device, int layer, const float *q, const float *chunk,
                                       int chunk_start, const float *sinks,
                                       const int *meta, int abs_base, int comp_limit, int heads,
                                       int dim, int tokens, float scale, float *out){
    if(!g_dsv4.available) return 0;
    return g_dsv4.sparse_attn_batch_cached(device, layer, q, chunk, chunk_start, sinks, meta,
                                           abs_base, comp_limit, heads, dim, tokens, scale, out);
}

int dsv4_cuda_sparse_attn_batch_cached_idx(int device, int layer, const float *q, const float *chunk,
                                           int chunk_start, const float *sinks,
                                           const int *meta, const int *sel, int selstride,
                                           int abs_base, int comp_limit, int heads,
                                           int dim, int tokens, float scale, float *out){
    if(!g_dsv4.available) return 0;
    return g_dsv4.sparse_attn_batch_cached_idx(device, layer, q, chunk, chunk_start, sinks, meta,
                                               sel, selstride, abs_base, comp_limit, heads, dim,
                                               tokens, scale, out);
}

int dsv4_cuda_indexer_score_batch(int device, const float *queries, const float *keys,
                                  const float *head_w, const int *counts, int tokens,
                                  int heads, int dim, int count, float *scores){
    if(!g_dsv4.available) return 0;
    return g_dsv4.indexer_score_batch(device, queries, keys, head_w, counts, tokens,
                                      heads, dim, count, scores);
}

int dsv4_cuda_proj_batch(int n, Dsv4CudaTensor *const *t, const int *rows,
                         const float *x, float *stage){
    if(!g_dsv4.available || !g_dsv4.proj_batch) return 0;
    return g_dsv4.proj_batch(n, t, rows, x, stage);
}

void dsv4_cuda_proj_batch_release(void){
    if(g_dsv4.available && g_dsv4.proj_batch_release) g_dsv4.proj_batch_release();
}

int dsv4_cuda_fp8_ref_matmul(int device, const uint8_t *w, const float *bscale,
                             int rows, int cols, int packed_rows8, const float *x,
                             int tokens, float *y){
    if(!g_dsv4.available) return 0;
    return g_dsv4.fp8_ref_matmul(device, w, bscale, rows, cols, packed_rows8, x, tokens, y);
}

int dsv4_cuda_indexer_resident(int device, int layer, const uint8_t *w, const float *bscale,
                               int rows, int cols, int packed_rows8, const uint16_t *head_w,
                               int heads, int hidden){
    if(!g_dsv4.available||!g_dsv4.indexer_resident) return 0;
    return g_dsv4.indexer_resident(device, layer, w, bscale, rows, cols, packed_rows8, head_w,
                                   heads, hidden);
}

int dsv4_cuda_indexer_keys_sync(int device, int layer, unsigned long long owner,
                                const float *keys, int count, int dim){
    if(!g_dsv4.available||!g_dsv4.indexer_keys_sync) return 0;
    return g_dsv4.indexer_keys_sync(device, layer, owner, keys, count, dim);
}


int dsv4_cuda_matmul_bf16_multi(Dsv4CudaTensor *const *ts, int n, const float *x, int tokens,
                                float *const *ys){
    if(!g_dsv4.available||!g_dsv4.matmul_bf16_multi) return 0;
    return g_dsv4.matmul_bf16_multi(ts, n, x, tokens, ys);
}
int dsv4_cuda_decode_proj_multi(Dsv4CudaTensor *const *ts, int n, const float *x, float *const *ys){
    if(!g_dsv4.available||!g_dsv4.decode_proj_multi) return 0;   /* a DLL without it: the separate calls */
    return g_dsv4.decode_proj_multi(ts, n, x, ys);
}

int dsv4_cuda_attn_decode_fused(const Dsv4FusedArgs *a){
    if(!g_dsv4.available||!g_dsv4.attn_decode_fused) return 0;   /* a DLL without it: the chained forms */
    return g_dsv4.attn_decode_fused(a);
}

int dsv4_cuda_attn_decode_chain(int device, int layer, const float *q, const float *chunk,
                                int chunk_start, const float *sinks, const int *meta,
                                const int *sel, int selstride, int abs_base, int comp_limit,
                                int heads, int dim, float scale, const float *icos,
                                const float *isin, int rope_dim, int rope_fma,
                                Dsv4CudaTensor *wa, int groups, Dsv4CudaTensor *wb,
                                float *out, float *att_out, float *oa_out,
                                const float *qa, int q_rank, Dsv4CudaTensor *wqb, float eps,
                                int norm_fma, float *q_out){
    if(!g_dsv4.available||!g_dsv4.attn_decode_chain) return 0;
    return g_dsv4.attn_decode_chain(device, layer, q, chunk, chunk_start, sinks, meta, sel, selstride,
                                    abs_base, comp_limit, heads, dim, scale, icos, isin, rope_dim,
                                    rope_fma, wa, groups, wb, out, att_out, oa_out, qa, q_rank, wqb,
                                    eps, norm_fma, q_out);
}

int dsv4_cuda_attn_prefill_chain(int device, int layer, const float *qa, int q_rank, Dsv4CudaTensor *wqb,
                                 float eps, int norm_fma, const float *icos, const float *isin, int rope_dim,
                                 int rope_fma, const float *chunk, int chunk_start, const float *sinks,
                                 const int *meta, const int *sel, int selstride, int abs_base, int comp_limit,
                                 int heads, int dim, float scale, int tokens, Dsv4CudaTensor *wa, int groups,
                                 Dsv4CudaTensor *wb, float *out){
    if(!g_dsv4.available||!g_dsv4.attn_prefill_chain) return 0;   /* a DLL without it: the host's path */
    return g_dsv4.attn_prefill_chain(device, layer, qa, q_rank, wqb, eps, norm_fma, icos, isin, rope_dim,
                                     rope_fma, chunk, chunk_start, sinks, meta, sel, selstride, abs_base,
                                     comp_limit, heads, dim, scale, tokens, wa, groups, wb, out);
}

int dsv4_cuda_upload_head_exact(Dsv4CudaTensor **t,const uint16_t *w,int rows,int cols,int device){
    return g_dsv4.available && g_dsv4.upload_head_exact && g_dsv4.head_scores_exact
        ? g_dsv4.upload_head_exact(t,w,rows,cols,device) : 0;
}
int dsv4_cuda_head_exact_available(void){
    return g_dsv4.available && g_dsv4.head_exact_available && g_dsv4.upload_head_exact &&
           g_dsv4.head_scores_exact ? g_dsv4.head_exact_available() : 0;
}
int dsv4_cuda_head_scores_exact(Dsv4CudaTensor *t,const float *input,float *scores){
    return g_dsv4.available && g_dsv4.head_scores_exact ? g_dsv4.head_scores_exact(t,input,scores) : 0;
}
int dsv4_cuda_head_scores_batch_exact(Dsv4CudaTensor *t,const float *input,int batch,float *scores){
    return g_dsv4.available && g_dsv4.head_scores_batch_exact ? g_dsv4.head_scores_batch_exact(t,input,batch,scores) : 0;
}
int dsv4_cuda_head_argmax_batch_exact(Dsv4CudaTensor *t,const float *input,int batch,int *ids,float *values){
    return g_dsv4.available && g_dsv4.head_argmax_batch_exact ? g_dsv4.head_argmax_batch_exact(t,input,batch,ids,values) : 0;
}
int dsv4_cuda_indexer_prepare(Dsv4CudaTensor *w,const float *x,float *q,float *h,int dim){
    return g_dsv4.available && g_dsv4.indexer_prepare ? g_dsv4.indexer_prepare(w,x,q,h,dim) : 0;
}
int dsv4_cuda_upload_compressor(Dsv4CudaTensor **t,const uint16_t *w,int rows,int cols,int device){
    return g_dsv4.available && g_dsv4.upload_compressor && g_dsv4.compressor_project
        ? g_dsv4.upload_compressor(t,w,rows,cols,device) : 0;
}
int dsv4_cuda_compressor_project(Dsv4CudaTensor *kv,Dsv4CudaTensor *gate,const float *x,float *v,float *scores){
    return g_dsv4.available && g_dsv4.compressor_project
        ? g_dsv4.compressor_project(kv,gate,x,v,scores) : 0;
}

int dsv4_cuda_upload_fp8_ref(Dsv4CudaTensor **t,const uint8_t *w,const float *s,int rows,int cols,int packed,int device){
    return g_dsv4.available && g_dsv4.upload_fp8_ref && g_dsv4.fp8_ref_matmul_resident
        ? g_dsv4.upload_fp8_ref(t,w,s,rows,cols,packed,device) : 0;
}

int dsv4_cuda_fp8_ref_matmul_resident(Dsv4CudaTensor *t,const float *x,int tokens,float *y){
    return g_dsv4.available && g_dsv4.fp8_ref_matmul_resident
        ? g_dsv4.fp8_ref_matmul_resident(t,x,tokens,y) : 0;
}

int dsv4_cuda_tensor_refill_fp4(Dsv4CudaTensor *t, const uint8_t *w, const uint8_t *scale, int O, int I, int sync){
    if(!g_dsv4.available) return 0;
    return g_dsv4.tensor_refill_fp4(t, w, scale, O, I, sync);
}

/* V4_MIRROR_BLOCK: a DLL without these keeps the three-tensor mirrors */
int dsv4_cuda_mirror_alloc(Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down,
                           int Og, int Ig, int Od, int Id, int device){
    if(!g_dsv4.available||!g_dsv4.mirror_alloc||!g_dsv4.mirror_refill) return 0;
    return g_dsv4.mirror_alloc(gate, up, down, Og, Ig, Od, Id, device);
}
int dsv4_cuda_mirror_refill(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down,
                            const uint8_t *scales, long long S, const long long *soff,
                            const uint8_t *weights, long long Wb, const long long *woff, int sync){
    if(!g_dsv4.available||!g_dsv4.mirror_refill) return 0;
    return g_dsv4.mirror_refill(gate, up, down, scales, S, soff, weights, Wb, woff, sync);
}
long long dsv4_cuda_mirror_check(Dsv4CudaTensor *gate, int run, const uint8_t *src, long long len){
    if(!g_dsv4.available||!g_dsv4.mirror_check) return -2;
    return g_dsv4.mirror_check(gate, run, src, len);
}

int dsv4_cuda_backend_arch_ok(int device){
    if(!g_dsv4.available) return 0;
    return g_dsv4.backend_arch_ok ? g_dsv4.backend_arch_ok(device) : 1;
}

const char *dsv4_cuda_backend_name(void){
    if(!g_dsv4.available) return "none";
    return g_dsv4.backend_name ? g_dsv4.backend_name() : "unknown";
}

long long dsv4_cuda_mem_free_mb(int device){
    if(!g_dsv4.available) return -1;
    return g_dsv4.mem_free_mb(device);
}

int dsv4_cuda_device_unified(int device){
    if(!g_dsv4.available || !g_dsv4.device_unified) return 0;
    return g_dsv4.device_unified(device);
}

int dsv4_cuda_stream_drain(int device){
    /* Without the DLL there is never in-flight DMA to wait for, so a drain
     * trivially succeeds. With an older DLL that lacks the export, report
     * failure instead: the engine probes this once and keeps every attach
     * synchronous, so nothing is ever enqueued that could not be drained. */
    if(!g_dsv4.available) return 1;
    if(!g_dsv4.stream_drain) return 0;
    return g_dsv4.stream_drain(device);
}

/* V4_UPLOAD_THREAD. A DLL without the export answers 0: the engine asks once
 * and its uploader then copies on the compute stream and drains it, as the
 * inline attach does (an older DLL reads any non-zero sync as "drain"). */
int dsv4_cuda_upload_fence(int device, int drain){
    if(!g_dsv4.available || !g_dsv4.upload_fence) return 0;
    return g_dsv4.upload_fence(device, drain);
}

/* V4_UPLOAD_PIECES. A DLL without these answers 0: host_pin is asked before a
 * mirror is reserved, so the engine never starts a piece upload it cannot do. */
int dsv4_cuda_mirror_copy(Dsv4CudaTensor *gate, int run, long long off, const uint8_t *src, long long len){
    if(!g_dsv4.available || !g_dsv4.mirror_copy) return 0;
    return g_dsv4.mirror_copy(gate, run, off, src, len);
}
int dsv4_cuda_mirror_point(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down,
                           long long S, const long long *soff, long long Wb, const long long *woff){
    if(!g_dsv4.available || !g_dsv4.mirror_point) return 0;
    return g_dsv4.mirror_point(gate, up, down, S, soff, Wb, woff);
}
int dsv4_cuda_host_pin(const void *p, long long len){
    if(!g_dsv4.available || !g_dsv4.host_pin || !g_dsv4.mirror_copy || !g_dsv4.mirror_point) return 0;
    return g_dsv4.host_pin(p, len);
}

int dsv4_cuda_kv_ring_append(int device, int layer, const float *rows, int start_pos,
                             int count, int window, int dim){
    if(!g_dsv4.available) return 0;
    return g_dsv4.kv_ring_append(device, layer, rows, start_pos, count, window, dim);
}

int dsv4_cuda_kv_comp_append(int device, int layer, const float *rows, int start_idx,
                             int count, int dim){
    if(!g_dsv4.available) return 0;
    return g_dsv4.kv_comp_append(device, layer, rows, start_idx, count, dim);
}

int dsv4_cuda_head_argmax(Dsv4CudaTensor *t, const float *x, int *id, float *value){
    if(!g_dsv4.available) return 0;
    return g_dsv4.head_argmax(t, x, id, value);
}

int dsv4_cuda_final_argmax(const Dsv4CudaActivation *residual, Dsv4CudaTensor *fn, Dsv4CudaTensor *scale,
                           Dsv4CudaTensor *base, Dsv4CudaTensor *norm, Dsv4CudaTensor *head, int M, int H,
                           float eps, float pre_eps, int *id, float *value){
    if(!g_dsv4.available) return 0;
    return g_dsv4.final_argmax(residual, fn, scale, base, norm, head, M, H, eps, pre_eps, id, value);
}

int dsv4_cuda_expert_group(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                           Dsv4CudaTensor *const *down, const float *weights, int count, float limit,
                           float *y, const float *x){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_group(gate, up, down, weights, count, limit, y, x);
}

int dsv4_cuda_expert_fp8(Dsv4CudaTensor *gate, Dsv4CudaTensor *up, Dsv4CudaTensor *down, float limit,
                         float *y, const float *x){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_fp8(gate, up, down, limit, y, x);
}

int dsv4_cuda_moe(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                  Dsv4CudaTensor *const *down, const float *weights, int count,
                  Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up, Dsv4CudaTensor *shared_down,
                  float limit, float *y, const float *x){
    if(!g_dsv4.available) return 0;
    return g_dsv4.moe(gate, up, down, weights, count, shared_gate, shared_up, shared_down, limit, y, x);
}

int dsv4_cuda_rmsnorm(Dsv4CudaActivation *x, Dsv4CudaTensor *weight, float eps, int elements){
    if(!g_dsv4.available) return 0;
    return g_dsv4.rmsnorm(x, weight, eps, elements);
}

int dsv4_cuda_moe_activation(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                             Dsv4CudaTensor *const *down, const float *weights, int count,
                             Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                             Dsv4CudaTensor *shared_down, float limit, const Dsv4CudaActivation *input,
                             Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.moe_activation(gate, up, down, weights, count, shared_gate, shared_up, shared_down,
                                 limit, input, output);
}

Dsv4CudaExpertSet *dsv4_cuda_expert_set_create(Dsv4CudaTensor *const *gate, Dsv4CudaTensor *const *up,
                                               Dsv4CudaTensor *const *down, int count,
                                               Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                               Dsv4CudaTensor *shared_down){
    if(!g_dsv4.available) return NULL;
    return g_dsv4.expert_set_create(gate, up, down, count, shared_gate, shared_up, shared_down);
}

int dsv4_cuda_peer_access(int a, int b){
    return g_dsv4.available && g_dsv4.peer_access ? g_dsv4.peer_access(a, b) : 0;
}

/* Asked before dsv4_cuda_init, so it loads the DLL itself (idempotent; init
 * then reuses it). An older DLL without the export: no peer mirror pool. */
int dsv4_cuda_peer_probe(int device, int peer, char *why, int why_size){
    if(why && why_size > 0) why[0] = 0;
    if(!dsv4_cuda_load()){
        if(why && why_size > 0) snprintf(why, (size_t)why_size, "no usable CUDA backend DLL");
        return 0;
    }
    if(!g_dsv4.peer_probe){
        if(why && why_size > 0)
            snprintf(why, (size_t)why_size, "%s predates the peer probe (an older build)", g_dsv4.loaded_name);
        return 0;
    }
    return g_dsv4.peer_probe(device, peer, why, why_size);
}

int dsv4_cuda_peer_compute(int device, int peer){
    return g_dsv4.available && g_dsv4.peer_compute ? g_dsv4.peer_compute(device, peer) : 0;
}

void dsv4_cuda_set_peer_best_effort(int on){
    if(g_dsv4.available && g_dsv4.set_peer_best_effort) g_dsv4.set_peer_best_effort(on);
}

int dsv4_cuda_peer_healthy(int device){
    return g_dsv4.available && g_dsv4.peer_healthy ? g_dsv4.peer_healthy(device) : 1;
}

int dsv4_cuda_lost(void){
    return g_dsv4.available && g_dsv4.lost ? g_dsv4.lost() : 0;
}

int dsv4_cuda_expert_bank_slots(int experts){
    if(g_dsv4.available && g_dsv4.expert_bank_slots) return g_dsv4.expert_bank_slots(experts);
    return experts >= 1 && experts <= 256 ? 256 : 0;
}

long long dsv4_cuda_expert_bank_slot_bytes(int hidden, int intermediate){
    if(g_dsv4.available && g_dsv4.expert_bank_slot_bytes)
        return g_dsv4.expert_bank_slot_bytes(hidden, intermediate);
    /* Older DLL: size the slot like the larger, DeepGEMM flavour (its packed
     * scale copies double the scale bytes) — the engine only uses this to keep
     * VRAM free for the bank, so erring high is the safe side. */
    if(hidden < 1 || intermediate < 1) return 0;
    long long scales = 2LL * intermediate * (hidden / 32) + (long long)hidden * (intermediate / 32);
    return (long long)intermediate * hidden + (long long)hidden * (intermediate / 2) + 2 * scales +
           3 * 2 * (long long)sizeof(void *);
}

Dsv4CudaExpertSet *dsv4_cuda_expert_bank_create(int count, int hidden, int intermediate, int device,
                                                Dsv4CudaTensor *shared_gate, Dsv4CudaTensor *shared_up,
                                                Dsv4CudaTensor *shared_down){
    if(!g_dsv4.available) return NULL;
    return g_dsv4.expert_bank_create(count, hidden, intermediate, device, shared_gate, shared_up, shared_down);
}

int dsv4_cuda_expert_bank_upload(Dsv4CudaExpertSet *set, int expert,
                                 const uint8_t *gate_weight, const uint8_t *gate_scale,
                                 const uint8_t *up_weight, const uint8_t *up_scale,
                                 const uint8_t *down_weight, const uint8_t *down_scale,
                                 Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_bank_upload(set, expert, gate_weight, gate_scale, up_weight, up_scale,
                                     down_weight, down_scale, gate, up, down);
}

int dsv4_cuda_expert_bank_copy(Dsv4CudaExpertSet *set, int expert, Dsv4CudaTensor *g, Dsv4CudaTensor *u,
                               Dsv4CudaTensor *d, Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down){
    /* Optional export: an older DLL refuses, and the resident layer's prompt keeps the token pipeline */
    if(!g_dsv4.available || !g_dsv4.expert_bank_copy) return 0;
    return g_dsv4.expert_bank_copy(set, expert, g, u, d, gate, up, down);
}

int dsv4_cuda_expert_bank_upload_aux(Dsv4CudaExpertSet *set, int expert,
                                     const uint8_t *gate_weight, const uint8_t *gate_scale,
                                     const uint8_t *up_weight, const uint8_t *up_scale,
                                     const uint8_t *down_weight, const uint8_t *down_scale,
                                     Dsv4CudaTensor **gate, Dsv4CudaTensor **up, Dsv4CudaTensor **down){
    /* Optional export: an older DLL simply fails the first prefetch upload,
     * and the engine falls back to the single-bank path for good. */
    if(!g_dsv4.available || !g_dsv4.expert_bank_upload_aux) return 0;
    return g_dsv4.expert_bank_upload_aux(set, expert, gate_weight, gate_scale, up_weight, up_scale,
                                         down_weight, down_scale, gate, up, down);
}

int dsv4_cuda_expert_bank_set_shared(Dsv4CudaExpertSet *set, Dsv4CudaTensor *sg,
                                     Dsv4CudaTensor *su, Dsv4CudaTensor *sd){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_bank_set_shared(set, sg, su, sd);
}

int dsv4_cuda_expert_bank_upload_tp2(Dsv4CudaExpertSet *set, int expert, int rank,
                                     const uint8_t *gate_weight, const uint8_t *gate_scale,
                                     const uint8_t *up_weight, const uint8_t *up_scale,
                                     const uint8_t *down_weight, const uint8_t *down_scale){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_bank_upload_tp2(set, expert, rank, gate_weight, gate_scale, up_weight, up_scale,
                                         down_weight, down_scale);
}

void dsv4_cuda_expert_set_free(Dsv4CudaExpertSet *set){
    if(g_dsv4.available && g_dsv4.expert_set_free) g_dsv4.expert_set_free(set);
}

int dsv4_cuda_expert_set_upload_hash(Dsv4CudaExpertSet *set, const int64_t *map, int vocab, int topk){
    if(!g_dsv4.available) return 0;
    return g_dsv4.expert_set_upload_hash(set, map, vocab, topk);
}

int dsv4_cuda_resident_route_moe(Dsv4CudaExpertSet *set,Dsv4CudaTensor *gate,
    Dsv4CudaTensor *bias,const int *fixed,float scale,float limit,float *out,const float *in){
    return g_dsv4.available && g_dsv4.resident_route_moe
        ? g_dsv4.resident_route_moe(set,gate,bias,fixed,scale,limit,out,in) : 0;
}

int dsv4_cuda_route_moe(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                        int token, float routed_scale, Dsv4CudaExpertSet *experts, float limit,
                        Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route_moe(input, gate, bias, token, routed_scale, experts, limit, output);
}

int dsv4_cuda_route_moe_batch(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                              const int *tokens, int count, float routed_scale, Dsv4CudaExpertSet *experts,
                              float limit, Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route_moe_batch(input, gate, bias, tokens, count, routed_scale, experts, limit, output);
}

int dsv4_cuda_route_top6_batch(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                               int count, float routed_scale, int *ids, float *weights){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route_top6_batch(input, gate, bias, count, routed_scale, ids, weights);
}

int dsv4_cuda_route_moe_ids_batch(const Dsv4CudaActivation *input, const int *ids, const float *weights,
                                  int count, Dsv4CudaExpertSet *experts, float limit,
                                  Dsv4CudaActivation *output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route_moe_ids_batch(input, ids, weights, count, experts, limit, output);
}

int dsv4_cuda_route_moe_ep2(const Dsv4CudaActivation *input, Dsv4CudaTensor *gate, Dsv4CudaTensor *bias,
                            const Dsv4CudaActivation *peer_input, Dsv4CudaTensor *peer_gate,
                            Dsv4CudaTensor *peer_bias, int token, float routed_scale,
                            Dsv4CudaExpertSet *local, Dsv4CudaExpertSet *peer, float limit,
                            Dsv4CudaActivation *output, Dsv4CudaActivation *peer_output){
    if(!g_dsv4.available) return 0;
    return g_dsv4.route_moe_ep2(input, gate, bias, peer_input, peer_gate, peer_bias, token, routed_scale,
                                local, peer, limit, output, peer_output);
}

int dsv4_cuda_qkv(Dsv4CudaTensor *q_a, Dsv4CudaTensor *q_norm, Dsv4CudaTensor *q_b, Dsv4CudaTensor *kv,
                  float eps, float *q_out, float *kv_out, const float *x){
    if(!g_dsv4.available) return 0;
    return g_dsv4.qkv(q_a, q_norm, q_b, kv, eps, q_out, kv_out, x);
}

int dsv4_cuda_wo_decode(Dsv4CudaTensor *a,Dsv4CudaTensor *b,int groups,float *out,const float *context){
    return g_dsv4.available && g_dsv4.wo_decode ? g_dsv4.wo_decode(a,b,groups,out,context) : 0;
}
int dsv4_cuda_wo(Dsv4CudaTensor *wo_a, Dsv4CudaTensor *wo_b, int groups, float *out, const float *context){
    if(!g_dsv4.available) return 0;
    return g_dsv4.wo(wo_a, wo_b, groups, out, context);
}

void dsv4_cuda_tensor_free(Dsv4CudaTensor *t){
    if(g_dsv4.available && g_dsv4.tensor_free) g_dsv4.tensor_free(t);
}

long long dsv4_cuda_tensor_bytes(const Dsv4CudaTensor *t){
    if(!g_dsv4.available) return 0;
    return g_dsv4.tensor_bytes(t);
}

int dsv4_cuda_tensor_device(const Dsv4CudaTensor *t){
    if(!g_dsv4.available) return -1;
    return g_dsv4.tensor_device(t);
}

#endif /* _WIN32 */
