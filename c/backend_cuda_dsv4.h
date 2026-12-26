#ifndef COLIBRI_BACKEND_CUDA_DSV4_H
#define COLIBRI_BACKEND_CUDA_DSV4_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Dsv4CudaTensor Dsv4CudaTensor;
typedef struct Dsv4CudaActivation Dsv4CudaActivation;
typedef struct Dsv4CudaKvCache Dsv4CudaKvCache;
typedef struct Dsv4CudaExpertSet Dsv4CudaExpertSet;
typedef struct Dsv4CudaGraph Dsv4CudaGraph;
typedef struct {
    Dsv4CudaTensor *attn_norm,*q_a,*qkv,*q_norm,*q_b,*wkv,*kv_norm,*sink,*wo_a,*wo_b;
    Dsv4CudaTensor *compress_wkv,*compress_wgate,*compress_ape,*compress_norm;
} Dsv4CudaAttentionWeights;
int dsv4_cuda_init(const int *devices,int count);
void dsv4_cuda_shutdown(void);
int dsv4_cuda_upload_fp8(Dsv4CudaTensor **t,const uint8_t *w,const uint8_t *scale,int O,int I,int device);
int dsv4_cuda_upload_fp8_bf16(Dsv4CudaTensor **t,const uint8_t *w,const uint8_t *scale,int O,int I,int device);
int dsv4_cuda_upload_fp4(Dsv4CudaTensor **t,const uint8_t *w,const uint8_t *scale,int O,int I,int device);
int dsv4_cuda_upload_bf16(Dsv4CudaTensor **t,const uint16_t *w,int O,int I,int device);
/* Same-shape in-place refill of an fp4 mirror (no realloc); sync=1 drains. */
int dsv4_cuda_tensor_refill_fp4(Dsv4CudaTensor *t,const uint8_t *w,const uint8_t *scale,int O,int I,int sync);
/* V4_MIRROR_BLOCK: a routed expert's three FP4 matrices in one weight run and
 * one scale run, refilled with two copies of the host record's runs.
 * soff/woff: where gate, up and down start in each run. check: a run read
 * back against the host bytes (0 the scales, 1 the weights): the first
 * differing offset, -1 when equal, -2 on error. */
int dsv4_cuda_mirror_alloc(Dsv4CudaTensor **gate,Dsv4CudaTensor **up,Dsv4CudaTensor **down,
                           int Og,int Ig,int Od,int Id,int device);
int dsv4_cuda_mirror_refill(Dsv4CudaTensor *gate,Dsv4CudaTensor *up,Dsv4CudaTensor *down,
                            const uint8_t *scales,long long S,const long long *soff,
                            const uint8_t *weights,long long Wb,const long long *woff,int sync);
long long dsv4_cuda_mirror_check(Dsv4CudaTensor *gate,int run,const uint8_t *src,long long len);
int dsv4_cuda_upload_f32(Dsv4CudaTensor **t,const float *w,int O,int I,int device);
int dsv4_cuda_matvec(Dsv4CudaTensor *t,float *y,const float *x);
int dsv4_cuda_matmul_batch(Dsv4CudaTensor *t,const Dsv4CudaActivation *input,
                           int tokens,Dsv4CudaActivation *output);
int dsv4_cuda_matmul_bf16_batch(Dsv4CudaTensor *t,const float *x,int tokens,float *y);
/* n (<= 8) bf16 matmuls over the same x [tokens][I] in one round trip. */
int dsv4_cuda_matmul_bf16_multi(Dsv4CudaTensor *const *ts,int n,const float *x,int tokens,
                                float *const *ys);
/* one token, one round trip through several mirrors (bf16 / fp8); 0 on an older DLL */
int dsv4_cuda_decode_proj_multi(Dsv4CudaTensor *const *ts,int n,const float *x,float *const *ys);
/* Host-pointer batched sparse window attention (prefill). vals holds
 * [0,comp_base) window rows in position order then the compressed rows;
 * meta[3t]=window row offset, meta[3t+1]=window rows, meta[3t+2]=compressed
 * prefix visible to token t. out receives [tokens][heads*dim]. */
int dsv4_cuda_sparse_attn_batch(int device,const float *q,const float *vals,
                                const float *sinks,const int *meta,int value_rows,
                                int comp_base,int heads,int dim,int tokens,
                                float scale,float *out);
/* chunk holds the current chunk's kv rows (tokens x dim) starting at absolute
 * position chunk_start; the engine appends them to the ring only AFTER the
 * call (ring aliasing past window positions). */
int dsv4_cuda_sparse_attn_batch_cached(int device,int layer,const float *q,
                                       const float *chunk,int chunk_start,
                                       const float *sinks,const int *meta,int abs_base,
                                       int comp_limit,int heads,int dim,int tokens,
                                       float scale,float *out);
/* Indexed cached variant: meta[3t+2] is the SELECTED count and sel holds each
 * token's compressed ordinals (tokens x selstride, score order). */
int dsv4_cuda_sparse_attn_batch_cached_idx(int device,int layer,const float *q,
                                           const float *chunk,int chunk_start,
                                           const float *sinks,const int *meta,
                                           const int *sel,int selstride,int abs_base,
                                           int comp_limit,int heads,int dim,int tokens,
                                           float scale,float *out);
/* V4_ATTN_BATCH_PROJ (optional export; the caller falls back when a DLL predates it):
 * n <= 6 fp8 (fmt 8) decode matvecs over one input, one device round trip. stage holds
 * sum(rows) floats, output i at the sum of rows[0..i-1]. Bit-identical to dsv4_cuda_matvec. */
int dsv4_cuda_proj_batch(int n,Dsv4CudaTensor *const *t,const int *rows,const float *x,float *stage);
void dsv4_cuda_proj_batch_release(void);
/* Batched indexer scoring: scores[t][c] = sum_h relu(q_th . k_c) * w_th for
 * c < counts[t] (else 0), sequential fp32 order identical to the CPU loop. */
int dsv4_cuda_indexer_score_batch(int device,const float *queries,const float *keys,
                                  const float *head_w,const int *counts,int tokens,
                                  int heads,int dim,int count,float *scores);
/* Bitwise replica of the CPU reference fp8 matmul (row-major e4m3 weights,
 * 128x128 block f32 scales, host-quantized activations). y[tokens][rows]. */
int dsv4_cuda_fp8_ref_matmul(int device,const uint8_t *w,const float *bscale,
                             int rows,int cols,int packed_rows8,const float *x,
                             int tokens,float *y);
/* Device-resident indexer selection (one round trip): the layer's wq_b bytes
 * + f32 block scales (CPU reference layout) and bf16 head-weight rows go up
 * once; keys are appended per call (count 0, another owner or a regressed
 * count re-seed); select runs projection -> prep -> head weights -> scoring
 * into scores[tokens][count] (queries_out/head_w_out: verify downloads). */
int dsv4_cuda_indexer_resident(int device,int layer,const uint8_t *w,const float *bscale,
                               int rows,int cols,int packed_rows8,const uint16_t *head_w,
                               int heads,int hidden);
int dsv4_cuda_indexer_keys_sync(int device,int layer,unsigned long long owner,
                                const float *keys,int count,int dim);
/* Decode attention tail on the device: cached sparse attention (sel NULL =
 * every compressed row) -> inverse RoPE + bf16 round -> grouped wo_a (mv
 * kernel) -> bf16 round -> wo_b (mv kernel over its mirror) -> bf16-rounded
 * out[wb->O]. att_out / oa_out: verify downloads. With qa (q NULL) the query
 * is made on the card first: wq_b mv kernel, bf16 round, per-head rmsnorm
 * (eps, norm_fma), forward RoPE; q_out: its verify download. */
/* V4_LAYER_FUSED: a decode token's attention layer in one round trip (the
 * projections, the norms, the compressors' state rows and, emit, their
 * pooled rows into the caches, the indexer's selection and rank, the
 * chain, the ring append); 1 = done (the outputs filled), 0 = refused or
 * failed. cs_*: the compressors ([0] the attention's, [1] the indexer's;
 * kv NULL = none) for the device's state mirror; ecos/esin the emitted
 * row's RoPE tables; emit_out: verify downloads of the emitted rows. */
typedef struct Dsv4FusedArgs {
    int device, layer, hidden, q_rank, dim, rope_dim, position, first, comp_total, heads, groups;
    const float *x, *icos, *isin, *sinks;
    Dsv4CudaTensor *wqa, *wkv, *cwkv, *cwg, *iwkv, *iwg, *wqb, *wa, *wb;
    const uint16_t *qnw, *kvw;
    float eps, scale, had_scale, wscale;
    int vnorm_fma, rope_fma, norm_fma, idx_rope_fma, hw_fma;
    int idx_score, idx_count, idx_sel, idx_heads, idx_dim;
    int emit, ratio;
    const float *cs_kv[2], *cs_sc[2], *cs_ape[2];
    const uint16_t *cs_norm[2];
    int cs_rows[2], cs_proj[2], cs_dim[2], cs_fp4[2];
    const float *ecos, *esin;
    float *out, *kv_out, *qa_out, *ckv_out, *cg_out, *ikv_out, *ig_out, *q_out, *emit_out[2];
    int *sel_out;
} Dsv4FusedArgs;
int dsv4_cuda_attn_decode_fused(const Dsv4FusedArgs *a);
int dsv4_cuda_attn_decode_chain(int device,int layer,const float *q,const float *chunk,
                                int chunk_start,const float *sinks,const int *meta,
                                const int *sel,int selstride,int abs_base,int comp_limit,
                                int heads,int dim,float scale,const float *icos,
                                const float *isin,int rope_dim,int rope_fma,
                                Dsv4CudaTensor *wa,int groups,Dsv4CudaTensor *wb,
                                float *out,float *att_out,float *oa_out,
                                const float *qa,int q_rank,Dsv4CudaTensor *wqb,float eps,
                                int norm_fma,float *q_out);
/* V4_PREFILL_CHAIN: a prompt chunk's attention after the indexer on the card
 * (wq_b, the query's norm and RoPE, the cached sparse attention, the inverse
 * RoPE, wo_a + wo_b); out [tokens][hidden] before the host's bf16 round.
 * 0 = refused. */
int dsv4_cuda_attn_prefill_chain(int device,int layer,const float *qa,int q_rank,Dsv4CudaTensor *wqb,float eps,
                                 int norm_fma,const float *icos,const float *isin,int rope_dim,int rope_fma,
                                 const float *chunk,int chunk_start,const float *sinks,const int *meta,
                                 const int *sel,int selstride,int abs_base,int comp_limit,int heads,int dim,
                                 float scale,int tokens,Dsv4CudaTensor *wa,int groups,Dsv4CudaTensor *wb,
                                 float *out);
int dsv4_cuda_upload_fp8_ref(Dsv4CudaTensor **tensor,const uint8_t *w,
                            const float *scales,int rows,int cols,int packed_rows8,int device);
int dsv4_cuda_fp8_ref_matmul_resident(Dsv4CudaTensor *tensor,const float *x,
                                     int tokens,float *y);
/* Resident BF16 compressor pair; decode preserves sequential fused sums. */
int dsv4_cuda_upload_compressor(Dsv4CudaTensor **tensor,const uint16_t *w,
                                int rows,int cols,int device);
int dsv4_cuda_compressor_project(Dsv4CudaTensor *kv,Dsv4CudaTensor *gate,
                                 const float *x,float *values,float *scores);
/* In-place post-RoPE Hadamard/FP4 queries plus resident BF16 head weights. */
int dsv4_cuda_indexer_prepare(Dsv4CudaTensor *weights,const float *input,
                              float *queries,float *head_weights,int dimension);
/* Build/GPU compatibility (loader DLL selection). */
int dsv4_cuda_backend_arch_ok(int device);
const char *dsv4_cuda_backend_name(void);
long long dsv4_cuda_mem_free_mb(int device);
/* 1 on unified-memory devices (integrated GPU, or pageable access through the
 * host page tables), where mem_free_mb is the system's free memory rather
 * than headroom on a card. 0 when unknown. */
int dsv4_cuda_device_unified(int device);
/* Drain the device's expert stream (hybrid split: async fill DMA is enqueued,
 * the CPU subset computes meanwhile, this closes the pipeline). Returns 1 on
 * success, 0 when the backend is unavailable. */
int dsv4_cuda_stream_drain(int device);
/* V4_UPLOAD_THREAD: dsv4_cuda_tensor_refill_fp4 with sync 2 or 3 copies on
 * the device's second stream (2 drains it, 3 only enqueues). drain=0 orders
 * the compute stream after the copies enqueued so far; drain=1 waits for them
 * on the host. Returns 1 on success. */
int dsv4_cuda_upload_fence(int device,int drain);
/* V4_UPLOAD_PIECES: a piece of a two-run mirror's scale run (run 0) or weight
 * run (run 1) at off, enqueued on the device's second stream; the tensors'
 * places in the runs once every piece is in; a host region page-locked now,
 * before anything reads into it. Each returns 1 on success. */
int dsv4_cuda_mirror_copy(Dsv4CudaTensor *gate,int run,long long off,const uint8_t *src,long long len);
int dsv4_cuda_mirror_point(Dsv4CudaTensor *gate,Dsv4CudaTensor *up,Dsv4CudaTensor *down,
                           long long S,const long long *soff,long long Wb,const long long *woff);
int dsv4_cuda_host_pin(const void *p,long long len);
int dsv4_cuda_kv_ring_append(int device,int layer,const float *rows,int start_pos,
                             int count,int window,int dim);
int dsv4_cuda_kv_comp_append(int device,int layer,const float *rows,int start_idx,
                             int count,int dim);
/* Packed BF16 vocabulary head, sequential separately rounded mul/add logits. */
int dsv4_cuda_upload_head_exact(Dsv4CudaTensor **t,const uint16_t *w,int rows,int cols,int device);
/* 1 when the backend has the exact head; 0 from a Windows DLL built before it. */
int dsv4_cuda_head_exact_available(void);
int dsv4_cuda_head_scores_exact(Dsv4CudaTensor *t,const float *input,float *scores);
/* Batch-major inputs/scores, 1..128 rows. Greedy returns only batch candidates;
 * ties (including signed zero) retain the first vocabulary index. */
int dsv4_cuda_head_scores_batch_exact(Dsv4CudaTensor *t,const float *input,int batch,float *scores);
int dsv4_cuda_head_argmax_batch_exact(Dsv4CudaTensor *t,const float *input,int batch,int *ids,float *values);
int dsv4_cuda_head_argmax(Dsv4CudaTensor *t,const float *x,int *id,float *value);
int dsv4_cuda_final_argmax(const Dsv4CudaActivation *residual,Dsv4CudaTensor *fn,Dsv4CudaTensor *scale,
                           Dsv4CudaTensor *base,Dsv4CudaTensor *norm,Dsv4CudaTensor *head,
                           int M,int H,float eps,float pre_eps,int *id,float *value);
int dsv4_cuda_matvec_grouped(Dsv4CudaTensor *t,float *y,const float *x,int groups);
/* Decode wo_a -> BF16 -> wo_b -> BF16, preserving raw-input matvec arithmetic.
 * Unlike dsv4_cuda_wo, this does not FP8-quantize the intermediate activation. */
int dsv4_cuda_wo_decode(Dsv4CudaTensor *wa,Dsv4CudaTensor *wb,int groups,
                        float *out,const float *context);
int dsv4_cuda_expert_group(Dsv4CudaTensor *const *gate,Dsv4CudaTensor *const *up,
                           Dsv4CudaTensor *const *down,const float *weights,int count,
                           float limit,float *y,const float *x);
int dsv4_cuda_expert_fp8(Dsv4CudaTensor *gate,Dsv4CudaTensor *up,Dsv4CudaTensor *down,
                         float limit,float *y,const float *x);
int dsv4_cuda_moe(Dsv4CudaTensor *const *gate,Dsv4CudaTensor *const *up,
                  Dsv4CudaTensor *const *down,const float *weights,int count,
                  Dsv4CudaTensor *shared_gate,Dsv4CudaTensor *shared_up,
                  Dsv4CudaTensor *shared_down,float limit,float *y,const float *x);
int dsv4_cuda_qkv(Dsv4CudaTensor *q_a,Dsv4CudaTensor *q_norm,Dsv4CudaTensor *q_b,
                  Dsv4CudaTensor *kv,float eps,float *q_out,float *kv_out,const float *x);
int dsv4_cuda_wo(Dsv4CudaTensor *wo_a,Dsv4CudaTensor *wo_b,int groups,
                 float *out,const float *context);
void dsv4_cuda_tensor_free(Dsv4CudaTensor *t);
long long dsv4_cuda_tensor_bytes(const Dsv4CudaTensor *t);
int dsv4_cuda_tensor_device(const Dsv4CudaTensor *t);
Dsv4CudaActivation *dsv4_cuda_activation_create(int device,long long elements);
void dsv4_cuda_activation_free(Dsv4CudaActivation *a);
int dsv4_cuda_activation_upload(Dsv4CudaActivation *a,const float *x,long long elements);
int dsv4_cuda_activation_download(float *x,const Dsv4CudaActivation *a,long long elements);
int dsv4_cuda_activation_copy(Dsv4CudaActivation *dst,const Dsv4CudaActivation *src,long long elements);
int dsv4_cuda_activation_copy_range(Dsv4CudaActivation *dst,long long dst_offset,
                                    const Dsv4CudaActivation *src,long long src_offset,
                                    long long elements);
int dsv4_cuda_activation_sync(const Dsv4CudaActivation *a);
int dsv4_cuda_activation_device(const Dsv4CudaActivation *a);
int dsv4_cuda_decode_state_set(int device,int token,int position);
void dsv4_cuda_profiler_start(void);
void dsv4_cuda_profiler_stop(void);
/* Ledger (ledger_map.h; no effect without LEDGER_OUT): what the engine calls its next
 * allocations on this thread (kind "weight", "cache" or "buffer"; a NULL name: the
 * backend's own), and the end of a decode step (COLI_LEDGER_WINDOW=<skip>:<take>). */
void dsv4_cuda_ledger_label(const char *kind,const char *name);
void dsv4_cuda_ledger_step(void);
int dsv4_cuda_graph_begin(int device);
Dsv4CudaGraph *dsv4_cuda_graph_end(int device);
int dsv4_cuda_graph_end_pair(int primary,int peer,Dsv4CudaGraph **primary_graph,Dsv4CudaGraph **peer_graph);
int dsv4_cuda_graph_launch(Dsv4CudaGraph *graph);
void dsv4_cuda_graph_free(Dsv4CudaGraph *graph);
int dsv4_cuda_mhc_pre(const Dsv4CudaActivation *residual,Dsv4CudaTensor *fn,
                      Dsv4CudaTensor *scale,Dsv4CudaTensor *base,int M,int H,
                      float rms_eps,float pre_eps,float sink_eps,float post_mult,
                      int sink_iters,Dsv4CudaActivation *state,Dsv4CudaActivation *input);
int dsv4_cuda_mhc_pre_norm(const Dsv4CudaActivation *residual,Dsv4CudaTensor *fn,Dsv4CudaTensor *scale,
                           Dsv4CudaTensor *base,Dsv4CudaTensor *norm,int M,int H,float rms_eps,float pre_eps,
                           float sink_eps,float post_mult,int sink_iters,float norm_eps,
                           Dsv4CudaActivation *state,Dsv4CudaActivation *input);
int dsv4_cuda_mhc_pre_norm_batch(const Dsv4CudaActivation *residual,Dsv4CudaTensor *fn,
                                 Dsv4CudaTensor *scale,Dsv4CudaTensor *base,Dsv4CudaTensor *norm,
                                 int tokens,int H,Dsv4CudaActivation *state,Dsv4CudaActivation *input);
int dsv4_cuda_mhc_pre_batch(const Dsv4CudaActivation *residual,Dsv4CudaTensor *fn,
                            Dsv4CudaTensor *scale,Dsv4CudaTensor *base,int tokens,int H,
                            Dsv4CudaActivation *state,Dsv4CudaActivation *input);
int dsv4_cuda_mhc_post(const Dsv4CudaActivation *x,const Dsv4CudaActivation *residual,
                       const Dsv4CudaActivation *state,int M,int H,Dsv4CudaActivation *out);
int dsv4_cuda_mhc_post_pre(const Dsv4CudaActivation *x,const Dsv4CudaActivation *residual,
                           Dsv4CudaActivation *state,int M,int H,Dsv4CudaActivation *out,
                           Dsv4CudaTensor *fn,Dsv4CudaTensor *scale,Dsv4CudaTensor *base,
                           float rms_eps,float pre_eps,float sink_eps,float post_mult,int sink_iters,
                           Dsv4CudaActivation *input);
int dsv4_cuda_mhc_post_pre_norm(const Dsv4CudaActivation *x,const Dsv4CudaActivation *residual,
                                Dsv4CudaActivation *state,int M,int H,Dsv4CudaActivation *out,
                                Dsv4CudaTensor *fn,Dsv4CudaTensor *scale,Dsv4CudaTensor *base,Dsv4CudaTensor *norm,
                                float rms_eps,float pre_eps,float sink_eps,float post_mult,int sink_iters,float norm_eps,
                                Dsv4CudaActivation *input);
/* Batched state is stored as post_mix[tokens][4], then comb_mix[tokens][4][4]. */
int dsv4_cuda_mhc_post_pre_norm_batch(const Dsv4CudaActivation *x,const Dsv4CudaActivation *residual,
                                      Dsv4CudaActivation *state,int tokens,int H,Dsv4CudaActivation *out,
                                      Dsv4CudaTensor *fn,Dsv4CudaTensor *scale,Dsv4CudaTensor *base,
                                      Dsv4CudaTensor *norm,Dsv4CudaActivation *input);
int dsv4_cuda_mhc_post_batch(const Dsv4CudaActivation *x,const Dsv4CudaActivation *residual,
                             const Dsv4CudaActivation *state,int tokens,int H,
                             Dsv4CudaActivation *out);
int dsv4_cuda_attention_first(const Dsv4CudaActivation *input,Dsv4CudaTensor *attn_norm,
                              Dsv4CudaTensor *q_a,Dsv4CudaTensor *q_norm,Dsv4CudaTensor *q_b,
                              Dsv4CudaTensor *wkv,Dsv4CudaTensor *kv_norm,Dsv4CudaTensor *sink,
                              Dsv4CudaTensor *wo_a,Dsv4CudaTensor *wo_b,int heads,int head_dim,
                              int qk_rope,int groups,float eps,Dsv4CudaActivation *output);
Dsv4CudaKvCache *dsv4_cuda_kv_create(int device,int window,int head_dim,int max_tokens,
                                     int rope_pairs,const float *rope_cos,const float *rope_sin,
                                     const float *compress_cos,const float *compress_sin);
void dsv4_cuda_kv_free(Dsv4CudaKvCache *cache);
int dsv4_cuda_attention_window(const Dsv4CudaActivation *input,Dsv4CudaTensor *attn_norm,
                               Dsv4CudaTensor *q_a,Dsv4CudaTensor *q_norm,Dsv4CudaTensor *q_b,
                               Dsv4CudaTensor *wkv,Dsv4CudaTensor *kv_norm,Dsv4CudaTensor *sink,
                               Dsv4CudaTensor *wo_a,Dsv4CudaTensor *wo_b,
                               Dsv4CudaTensor *compress_wkv,Dsv4CudaTensor *compress_wgate,
                               Dsv4CudaTensor *compress_ape,Dsv4CudaTensor *compress_norm,
                               int compress_ratio,int heads,int head_dim,int qk_rope,int groups,int pos,float eps,Dsv4CudaKvCache *cache,
                               Dsv4CudaActivation *output);
int dsv4_cuda_attention_sparse_batch(const Dsv4CudaActivation *input,Dsv4CudaTensor *attn_norm,
                                     Dsv4CudaTensor *qkv,Dsv4CudaTensor *q_norm,Dsv4CudaTensor *q_b,
                                     Dsv4CudaTensor *kv_norm,Dsv4CudaTensor *sink,int heads,int head_dim,
                                     int start_pos,int tokens,float eps,Dsv4CudaKvCache *cache,
                                     Dsv4CudaActivation *context);
int dsv4_cuda_attention_output_batch(const Dsv4CudaActivation *context,Dsv4CudaTensor *wo_a,
                                     Dsv4CudaTensor *wo_b,int groups,int tokens,
                                     Dsv4CudaActivation *output);
int dsv4_cuda_attention_window_tp2(const Dsv4CudaActivation *input,Dsv4CudaActivation *peer_input,
                                   const Dsv4CudaAttentionWeights *primary,const Dsv4CudaAttentionWeights *peer,
                                   int compress_ratio,int heads,int head_dim,int qk_rope,int groups,int pos,float eps,
                                   Dsv4CudaKvCache *cache,Dsv4CudaKvCache *peer_cache,
                                   Dsv4CudaActivation *output,Dsv4CudaActivation *peer_output);
int dsv4_cuda_route(const Dsv4CudaActivation *input,Dsv4CudaTensor *gate,Dsv4CudaTensor *bias,
                    const int *fixed_ids,float routed_scale,int ids[6],float weights[6]);
int dsv4_cuda_rmsnorm(Dsv4CudaActivation *x,Dsv4CudaTensor *weight,float eps,int elements);
int dsv4_cuda_moe_activation(Dsv4CudaTensor *const *gate,Dsv4CudaTensor *const *up,
                              Dsv4CudaTensor *const *down,const float *weights,int count,
                              Dsv4CudaTensor *shared_gate,Dsv4CudaTensor *shared_up,
                              Dsv4CudaTensor *shared_down,float limit,
                              const Dsv4CudaActivation *input,Dsv4CudaActivation *output);
Dsv4CudaExpertSet *dsv4_cuda_expert_set_create(Dsv4CudaTensor *const *gate,Dsv4CudaTensor *const *up,
                                                Dsv4CudaTensor *const *down,int count,
                                                Dsv4CudaTensor *shared_gate,Dsv4CudaTensor *shared_up,
                                                Dsv4CudaTensor *shared_down);
int dsv4_cuda_expert_bank_slots(int experts);
/* Device bytes one slot of an expert bank of this geometry takes. */
long long dsv4_cuda_expert_bank_slot_bytes(int hidden,int intermediate);
int dsv4_cuda_peer_access(int a,int b);
/* 1 around the layer-split init: P2P is optional there. 0 (default) keeps
 * dsv4_cuda_init strict for the peer mirror pool. */
void dsv4_cuda_set_peer_best_effort(int on);
/* Before dsv4_cuda_init: can `peer` carry `device`'s peer mirror pool (both
 * visible and distinct, the peer not latched off by dsv4_cuda_peer_healthy,
 * both of an architecture and with a kernel image this build runs -- the
 * primary checked first --, peer access both ways)? 1 = yes; 0 = no, the
 * reason in why (truncated to why_size). A refused peer is left
 * uninitialised. */
int dsv4_cuda_peer_probe(int device,int peer,char *why,int why_size);
/* 1 when the decode MoE on device runs the experts mirrored on peer ON peer
 * (DSV4_CUDA_PEER_COMPUTE), 0 when device reads them in place over P2P. */
int dsv4_cuda_peer_compute(int device,int peer);
/* 0 once a peer-side CUDA failure in the decode MoE has latched this device
 * off for the rest of the process (after the call that latched it, no kernel
 * reads its memory from another device again), else 1. */
int dsv4_cuda_peer_healthy(int device);
/* 1 once a sticky CUDA error (a kernel fault) has latched CUDA off for the
 * whole process: with peer access a fault on one GPU takes the others' contexts
 * with it, and no context recovers in-process. From then on every entry point
 * refuses without touching CUDA; the engine takes its host paths. */
int dsv4_cuda_lost(void);
Dsv4CudaExpertSet *dsv4_cuda_expert_bank_create(int count,int hidden,int intermediate,int device,
                                                 Dsv4CudaTensor *shared_gate,Dsv4CudaTensor *shared_up,
                                                 Dsv4CudaTensor *shared_down);
int dsv4_cuda_expert_bank_upload(Dsv4CudaExpertSet *set,int expert,
                                 const uint8_t *gate_weight,const uint8_t *gate_scale,
                                 const uint8_t *up_weight,const uint8_t *up_scale,
                                 const uint8_t *down_weight,const uint8_t *down_scale,
                                 Dsv4CudaTensor **gate,Dsv4CudaTensor **up,Dsv4CudaTensor **down);
int dsv4_cuda_expert_bank_set_shared(Dsv4CudaExpertSet *set,Dsv4CudaTensor *sg,
                                     Dsv4CudaTensor *su,Dsv4CudaTensor *sd);
/* Same upload on the device's aux stream: overlaps the compute stream (the
 * double-buffer prefetch worker uses it), drained before returning. */
/* a bank slot copied from resident fp4 mirrors on the bank's device (0: refused, or an older DLL) */
int dsv4_cuda_expert_bank_copy(Dsv4CudaExpertSet *set,int expert,Dsv4CudaTensor *gate_src,Dsv4CudaTensor *up_src,
        Dsv4CudaTensor *down_src,Dsv4CudaTensor **gate,Dsv4CudaTensor **up,Dsv4CudaTensor **down);
int dsv4_cuda_expert_bank_upload_aux(Dsv4CudaExpertSet *set,int expert,
        const uint8_t*gw,const uint8_t*gs,const uint8_t*uw,const uint8_t*us,
        const uint8_t*dw,const uint8_t*ds,
        Dsv4CudaTensor**gate,Dsv4CudaTensor**up,Dsv4CudaTensor**down);
int dsv4_cuda_expert_bank_upload_tp2(Dsv4CudaExpertSet *set,int expert,int rank,
                                     const uint8_t *gate_weight,const uint8_t *gate_scale,
                                     const uint8_t *up_weight,const uint8_t *up_scale,
                                     const uint8_t *down_weight,const uint8_t *down_scale);
void dsv4_cuda_expert_set_free(Dsv4CudaExpertSet *set);
int dsv4_cuda_expert_set_upload_hash(Dsv4CudaExpertSet *set,const int64_t *map,int vocab,int topk);
int dsv4_cuda_resident_route_moe(Dsv4CudaExpertSet *experts,
    Dsv4CudaTensor *gate,Dsv4CudaTensor *bias,const int *fixed,
    float routed_scale,float limit,float *output,const float *input);
int dsv4_cuda_route_moe(const Dsv4CudaActivation *input,Dsv4CudaTensor *gate,Dsv4CudaTensor *bias,
                        int token,float routed_scale,Dsv4CudaExpertSet *experts,
                        float limit,Dsv4CudaActivation *output);
int dsv4_cuda_route_moe_batch(const Dsv4CudaActivation *input,Dsv4CudaTensor *gate,
                              Dsv4CudaTensor *bias,const int *tokens,int count,float routed_scale,
                              Dsv4CudaExpertSet *experts,float limit,Dsv4CudaActivation *output);
/* Batched top-6 routing only; ids[count*6] / weights[count*6] land on the host. */
int dsv4_cuda_route_top6_batch(const Dsv4CudaActivation *input,Dsv4CudaTensor *gate,
                               Dsv4CudaTensor *bias,int count,float routed_scale,
                               int *ids,float *weights);
/* Batched MoE over host-provided routes; every id's bank slot must already
 * hold that expert (route-aware refill). */
int dsv4_cuda_route_moe_ids_batch(const Dsv4CudaActivation *input,const int *ids,
                                  const float *weights,int count,Dsv4CudaExpertSet *experts,
                                  float limit,Dsv4CudaActivation *output);
int dsv4_cuda_route_moe_ep2(const Dsv4CudaActivation *input,Dsv4CudaTensor *gate,Dsv4CudaTensor *bias,
                            const Dsv4CudaActivation *peer_input,Dsv4CudaTensor *peer_gate,Dsv4CudaTensor *peer_bias,
                            int token,float routed_scale,Dsv4CudaExpertSet *local,Dsv4CudaExpertSet *peer,
                            float limit,Dsv4CudaActivation *output,Dsv4CudaActivation *peer_output);
#ifdef __cplusplus
}
#endif
#endif
