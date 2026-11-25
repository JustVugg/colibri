#ifndef COLIBRI_DEEPSEEK_V4_INTERNAL_H
#define COLIBRI_DEEPSEEK_V4_INTERNAL_H

/*
 * Internal DeepSeek-V4 API. Not a stability commitment.
 * External callers should use deepseek_v4.h (engine / config / prompt).
 */
#include "deepseek_v4.h"

#include <stdio.h>
#include "tensor.h"
#include "expert_store.h"
#include "expert_store_registry.h"
#include "native_quant.h"
#include "native_quant_batch.h"
#include "native_quant_dual.h"
#include "native_quant_fp4_rows16.h"
#define ST_GGUF   /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"

#include "ggml_view.h"   /* the FP8 and FP4 entries hand a GGUF matrix to coli_ggml_matmul */

/* Worker count for the persistent expert-loader pool in the block pipeline
 * (deepseek_v4_block_pipeline.c). Shared here so the CLI can size the OpenMP
 * team around the loaders instead of scheduling compute onto their CPUs. */
#ifndef COLI_V4_EXPERT_LOADER_COUNT
#define COLI_V4_EXPERT_LOADER_COUNT 3
#endif

#define COLI_ST_MAX_RANK ST_MAX_RANK
#define COLI_ST_BF16 0
#define COLI_ST_F16 1
#define COLI_ST_F32 2
#define COLI_ST_U8 3
#define COLI_ST_I8 3
#define COLI_ST_F8_E4M3 4
#define COLI_ST_F8_E8M0 5
#define COLI_ST_I64 6

typedef int ColiSafetensorsDType;
typedef st_tensor ColiSafetensorsTensor;
typedef shards ColiSafetensorsIndex;

typedef struct {
    ColiTensorView view;
    void *data_allocation;
    void *scale_allocation;
} ColiOwnedTensor;

typedef struct {
    float *data;
    uint64_t count;
    int rank;
    int64_t shape[COLI_ST_MAX_RANK];
} ColiFloatTensor;

int coli_st_index_open(ColiSafetensorsIndex **out, const char *directory,
                       char *error, size_t error_size);
void coli_st_index_close(ColiSafetensorsIndex *index);
size_t coli_st_tensor_count(const ColiSafetensorsIndex *index);
size_t coli_st_shard_count(const ColiSafetensorsIndex *index);
const char *coli_st_shard_path(const ColiSafetensorsIndex *index, int shard);
const ColiSafetensorsTensor *coli_st_find(const ColiSafetensorsIndex *index,
                                         const char *name);
int coli_st_tensor_shard(const ColiSafetensorsIndex *index,
                         const ColiSafetensorsTensor *tensor);
int coli_st_read_tensor(const ColiSafetensorsIndex *index,
                        const ColiSafetensorsTensor *tensor, void *destination);
int coli_st_read_at(const ColiSafetensorsIndex *index, int shard,
                    uint64_t offset, size_t length, void *destination);
/* Large, transient SSD read: prefer the index's O_DIRECT twin and use an
 * aligned bounce buffer, falling back to the ordinary buffered path. */
int coli_st_read_at_streaming(const ColiSafetensorsIndex *index, int shard,
                              uint64_t offset, size_t length,
                              void *destination);
int coli_st_streaming_direct_available(const ColiSafetensorsIndex *index,
                                       int shard);
int coli_st_prefetch_at(const ColiSafetensorsIndex *index, int shard,
                        uint64_t offset, size_t length);
const char *coli_st_dtype_name(ColiSafetensorsDType dtype);

/* ==== begin dual-SSD mirror (COLI_MODEL_MIRROR / SNAP_MIRROR) ==== */

/* Registers the read replicas listed in COLI_MODEL_MIRROR (or SNAP_MIRROR) on
 * `index` and derives the per-drive expert read split from COLI_DISK_WEIGHTS
 * or a startup bandwidth probe (colibri.c mirror_setup semantics). Runs after
 * the index is open and before any expert load. Returns 1 when a usable mirror
 * is active, 0 when none, -1 on error. */
int coli_st_mirror_setup(ColiSafetensorsIndex *index, const char *model_dir,
                         int experts_per_layer);
int coli_st_streaming_direct_available_rep(const ColiSafetensorsIndex *index,
                                           int shard, int rep);

/* Replica (0 = primary, 1..nrep-1 = mirrors) serving expert (layer, eid). */
int coli_st_expert_route(int layer, int eid);
int coli_st_mirror_active(void);
int coli_st_mirror_nrep(void);
int coli_st_mirror_share(int rep);
size_t coli_v4_stripe_head_bytes(size_t direct_length, int share_rep,
                                 int share_other);

/* Rep-aware reads: route to the replica fd (falling back to the primary when
 * the shard is absent there or on read error) and account bytes per drive. */
int coli_st_read_at_rep(const ColiSafetensorsIndex *index, int shard, int rep,
                        uint64_t offset, size_t length, void *destination);
int coli_st_read_at_streaming_rep(const ColiSafetensorsIndex *index, int shard,
                                  int rep, uint64_t offset, size_t length,
                                  void *destination);
int coli_st_prefetch_at_rep(const ColiSafetensorsIndex *index, int shard,
                            int rep, uint64_t offset, size_t length);

/* Per-drive I/O telemetry (bytes / read count), index [0] primary, [r] mirror. */
extern uint64_t g_v4_mir_bytes[1 + ST_MAX_MIR];
extern uint64_t g_v4_mir_nread[1 + ST_MAX_MIR];
/* ==== end dual-SSD mirror ==== */

int coli_tensor_load_fp8(ColiOwnedTensor *output,
                         const ColiSafetensorsIndex *index,
                         const char *prefix, char *error, size_t error_size);
void coli_owned_tensor_free(ColiOwnedTensor *tensor);
int coli_tensor_load_f32(ColiFloatTensor *output,
                         const ColiSafetensorsIndex *index,
                         const char *name, char *error, size_t error_size);
void coli_float_tensor_free(ColiFloatTensor *tensor);

typedef struct ColiV4Engine ColiV4Engine;

/* Runtime-selected full DSpark profile, shared with the separately compiled
 * generation unit. */
extern int coli_v4_full_dspark_wanted;
double coli_v4_dspark_cache_gb(void);

/* ==== begin deepseek_v4_math.h ==== */

#ifdef __cplusplus
extern "C" {
#endif

int coli_v4_hc_split_sinkhorn(float *pre, float *post, float *comb,
                              const float *mixes, const float scale[3],
                              const float *base, int hc, int iterations,
                              float eps);

/* V4_LAYER_FUSED (0): a decode token's attention on the device. 1 turns on
 * the fused layer (the token's whole attention layer in one device round
 * trip) and, under it, every path it falls back to and every kernel it
 * shares with them: the chained tail (V4_WO_CHAIN), the projections in one
 * trip (V4_DECODE_PROJ6, V4_DECODE_GPU_PROJ), the indexer's weights and
 * keys resident on the device (V4_IDX_FUSED), and in the CUDA backend the
 * warp matvecs, the cached sparse attention's second form and the
 * coalesced indexer reads. Each of those has its own variable, which
 * wins when set; unset, it follows this one. 0 (the default) leaves every
 * one of them off: the engine then runs exactly as before. All of them are
 * exact against the CPU reference order (V4_LAYER_FUSED_VERIFY=1,
 * DSV4_WO_VERIFY=1 compare every call). */
static inline int coli_v4_decode_attn_device(void) {
    static int on = -1;
    if (on < 0) {
        const char *setting = getenv("V4_LAYER_FUSED");
        on = setting && *setting && atoi(setting) != 0;
    }
    return on;
}

int coli_v4_hc_pre(float *output, float *post, float *comb,
                   const float *input, const float *hc_fn,
                   const float scale[3], const float *base,
                   int hc, int dimension, int iterations,
                   float norm_eps, float hc_eps);

int coli_v4_hc_post(float *output, const float *branch,
                    const float *residual, const float *post,
                    const float *comb, int hc, int dimension);
int coli_v4_hc_pre_team(float *output, float *post, float *comb,
                        const float *input, const float *hc_fn,
                        const float scale[3], const float *base,
                        int hc, int dimension, int iterations,
                        float norm_eps, float hc_eps, int team);
int coli_v4_hc_post_team(float *output, const float *branch,
                         const float *residual, const float *post,
                         const float *comb, int hc, int dimension, int team);

int coli_v4_rmsnorm(float *output, const float *input, const float *weight,
                    int dimension, float eps);

int coli_v4_rope_precompute(float *cosines, float *sines,
                            int dimension, int sequence_length,
                            int original_sequence_length, float base,
                            float factor, int beta_fast, int beta_slow);

int coli_v4_rope_precompute_range(float *cosines, float *sines,
                                  int dimension, int start_position,
                                  int sequence_length,
                                  int original_sequence_length, float base,
                                  float factor, int beta_fast, int beta_slow);

int coli_v4_rope_position(float *cosines, float *sines,
                          int dimension, int position,
                          int original_sequence_length, float base,
                          float factor, int beta_fast, int beta_slow);

int coli_v4_rope_apply(float *vectors, int vector_count, int dimension,
                       const float *cosines, const float *sines, int inverse);

int coli_v4_route(float *weights, int *indices, const float *hidden,
                  const float *gate, const float *bias,
                  const int *forced_indices, int experts, int dimension,
                  int topk, float route_scale);
int coli_v4_route_bf16(float *weights, int *indices, const float *hidden,
                       const uint16_t *gate, const float *bias,
                       const int *forced_indices, int experts, int dimension,
                       int topk, float route_scale);
int coli_v4_route_bf16_scalar(float *weights, int *indices, const float *hidden,
                              const uint16_t *gate, const float *bias,
                              const int *forced_indices, int experts, int dimension,
                              int topk, float route_scale);
int coli_v4_route_bf16_logits(float *weights, int *indices, const float *hidden,
                              const uint16_t *gate, const float *bias,
                              const int *forced_indices, int experts, int dimension,
                              int topk, float route_scale, const float *logits);
void coli_v4_route_bf16_rows(float *logits, const uint16_t *gate, const float *hidden,
                             const int *rows, int count, int dimension);
/* Re-read V4_ROUTE_FORCED_ONLY (the router reads it once; tests change it). */
int coli_v4_route_forced_only_reload(void);

int coli_v4_swiglu(float *output, const float *gate, const float *up,
                   int dimension, float limit);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_math.h ==== */

/* ==== begin deepseek_v4_layer.h ==== */

#include <stddef.h>
#include <stdint.h>

/* amalgamated: deepseek_v4_config.h */

#ifdef __cplusplus
extern "C" {
#endif

#define COLI_V4_MAX_LAYER_TENSORS 48
#define COLI_V4_MAX_TENSOR_NAME 160

typedef struct {
    char name[COLI_V4_MAX_TENSOR_NAME];
    ColiSafetensorsDType dtype;
    int rank;
    int64_t shape[COLI_ST_MAX_RANK];
    /* Dense FP8 weights may be transposed inside each 8-row tile after load.
     * This is an in-memory execution layout only; checkpoint bytes and scales
     * remain unchanged. */
    int packed_rows8;
    /* A GGUF index holds the tensor as another dtype the loader converts back
     * (coli_v4_layer_plan_index): 1 = F32 values of a BF16 tensor, 2 = I32 of an I64,
     * 3 = BF16 values written as F16, 4 = F16 of an F32 tensor, 5 = ggml blocks of an F32
     * tensor (stored: their dtype), dequantized to F32. */
    unsigned char convert;
    int stored;
} ColiDeepSeekV4TensorSpec;

/* The view of a resident GGUF matrix (a ggml-typed spec, st_gguf.h): its blocks as the file
 * has them, no scale tensor beside them. A BF16 / F32 matrix gets the same view (its ggml
 * type), for code that takes either kind. */
static inline int coli_v4_ggml_view(ColiTensorView *view, const void *data,
                                    const ColiDeepSeekV4TensorSpec *spec) {
    const int type = st_is_ggml(spec->dtype) ? st_ggml_type(spec->dtype)
                   : spec->dtype == COLI_ST_BF16 ? GQ_BF16 : spec->dtype == COLI_ST_F32 ? GQ_F32 : -1;
    if (type < 0) return -1;
    const int64_t row = gq_row_bytes(type, spec->shape[1]);
    if (!data || spec->rank != 2 || row < 0) return -1;
    *view = (ColiTensorView){
        COLI_TENSOR_GGML, COLI_SCALE_NONE, data, NULL, (size_t)(row * spec->shape[0]), 0,
        spec->shape[0], spec->shape[1], 1, (uint32_t)type, NULL
    };
    return 0;
}

/* The type a GGUF expert matrix is held in for the CPU (coli_ggml_held_type): interleaved by
 * 16 rows unless COLI_V4_ROWS16=0, as the FP4 experts' rows16. The device tier gets the file's
 * rows back. */
static inline int coli_v4_gguf_held_type(int type, int64_t rows, int64_t cols) {
    return coli_ggml_held_type(type, rows, cols, "COLI_V4_ROWS16");
}

/* 1 when the index is a GGUF read in place (st_gguf.h): some tensor carries a ggml type. */
static inline int coli_v4_index_gguf(const ColiSafetensorsIndex *index) {
    for (int i = 0; index && i < index->n; i++)
        if (st_is_ggml(index->t[i].dtype)) return 1;
    return 0;
}

typedef struct {
    int layer;
    int compression_ratio;
    int uses_hash_router;
    int has_compressor;
    int has_indexer;
    size_t tensor_count;
    ColiDeepSeekV4TensorSpec tensors[COLI_V4_MAX_LAYER_TENSORS];
} ColiDeepSeekV4LayerPlan;

typedef struct {
    size_t tensor_count;
    uint64_t total_bytes;
    uint64_t bf16_bytes;
    uint64_t f32_bytes;
    uint64_t fp8_weight_bytes;
    uint64_t fp8_scale_bytes;
    uint64_t i64_bytes;
} ColiDeepSeekV4LayerStats;

typedef struct {
    ColiDeepSeekV4LayerPlan plan;
    ColiDeepSeekV4LayerStats stats;
    void *data[COLI_V4_MAX_LAYER_TENSORS];
    /* Optional per-tensor backend-resident mirrors (Dsv4CudaTensor* on the CUDA
     * tier). Aligned 1:1 with plan.tensors[]; owned by the engine's GPU tier. */
    void *gpu[COLI_V4_MAX_LAYER_TENSORS];
    /* Dense weights on the Vulkan device only (COLI_VK_DENSE_HOST): mapped = the tensor
     * sits in an anonymous mapping of its own, whose pages can be given back while the
     * address stays reserved (the device copies are looked up by it); host_gone = they
     * were given back, the device holds the tensor alone. */
    unsigned char mapped[COLI_V4_MAX_LAYER_TENSORS];
    unsigned char host_gone[COLI_V4_MAX_LAYER_TENSORS];
} ColiDeepSeekV4LayerWeights;

/* The resident tensors a Vulkan device may hold alone (docs/vulkan.md, "Dense weights on
 * the device only"): every fp8 matrix, which the CPU reads only through the native_quant
 * entries, and the compressors' bf16 projections, which it reads only in
 * coli_v4_compressor_step; both read a dropped tensor back first
 * (coli_v4_layer_host_restore). Everything else stays in RAM: norms, block scales, sinks,
 * the compressors' ape, the mHC mixes, the router and the hash router's table, the
 * indexer's weights_proj (multiplied inline on the CPU). */
static inline int coli_v4_dense_device_only_tensor(const ColiDeepSeekV4TensorSpec *spec) {
    if (!spec || spec->rank != 2) return 0;
    if (spec->dtype == COLI_ST_F8_E4M3) return 1;
    if (spec->dtype != COLI_ST_BF16) return 0;
    size_t n = strlen(spec->name);
    static const char *const tail[] = {"compressor.wkv.weight", "compressor.wgate.weight"};
    for (int k = 0; k < 2; k++) {
        size_t t = strlen(tail[k]);
        if (n >= t && !strcmp(spec->name + n - t, tail[k])) return 1;
    }
    return 0;
}
/* Its bytes in RAM (fp8 one a value, bf16 two). */
static inline uint64_t coli_v4_dense_tensor_bytes(const ColiDeepSeekV4TensorSpec *spec) {
    uint64_t count = 1;
    for (int axis = 0; axis < spec->rank; axis++) count *= (uint64_t)spec->shape[axis];
    return spec->dtype == COLI_ST_BF16 ? count * 2 : count;
}

int coli_v4_layer_plan(ColiDeepSeekV4LayerPlan *plan,
                       const ColiDeepSeekV4Config *config, int layer,
                       char *error, size_t error_size);
/* Fit a plan to what a GGUF index holds (st_gguf.h); a safetensors one comes back as it is. */
int coli_v4_layer_plan_index(ColiDeepSeekV4LayerPlan *plan,
                             const ColiSafetensorsIndex *index);
int coli_v4_layer_validate(const ColiDeepSeekV4LayerPlan *plan,
                           const ColiSafetensorsIndex *index,
                           ColiDeepSeekV4LayerStats *stats,
                           char *error, size_t error_size);
int coli_v4_layer_load(ColiV4Engine *engine,
                       ColiDeepSeekV4LayerWeights *weights,
                       const ColiDeepSeekV4Config *config,
                       const ColiSafetensorsIndex *index, int layer,
                       char *error, size_t error_size);
void coli_v4_layer_free(ColiV4Engine *engine,
                        ColiDeepSeekV4LayerWeights *weights);
const void *coli_v4_layer_data(const ColiDeepSeekV4LayerWeights *weights,
                               const char *name,
                               const ColiDeepSeekV4TensorSpec **spec);

/* Dense weights on the Vulkan device only. The engine binary built with VK=1 sets these
 * pointers; every other link sees NULL and keeps its dense layers in RAM.
 *   coli_v4_dense_device_decide: asked by the RAM plan (EXPERT_STORE_AUTO) once it has
 *     measured the memory, with the bytes the device would hold and the RAM it would give
 *     back; 1 = the dense layers live on the device, their droppable tensors out of RAM.
 *     It sets dense_resident.device_layers: only those first layers go (a partial chain
 *     takes a prefix of the layers), and the plan counts only their bytes out of RAM.
 *   coli_v4_dense_place: after a resident layer is read, its tensors to the device and
 *     the droppable ones' pages given back (coli_v4_layer_host_drop).
 *   coli_v4_dense_device_lost: 1 once the device is gone; resident layers are then read
 *     per forward as a low-memory plan reads them. */
typedef int (*ColiV4DenseDeviceDecide)(ColiV4Engine *engine, uint64_t device_bytes,
                                       uint64_t host_bytes);
extern ColiV4DenseDeviceDecide coli_v4_dense_device_decide;
extern int (*coli_v4_dense_place)(ColiV4Engine *engine, int layer);
extern int (*coli_v4_dense_device_lost)(void);
/* A droppable tensor read again from disk per forward after the device was lost (bytes). */
extern void (*coli_v4_dense_reread)(uint64_t bytes);
/* Gives back the pages of resident tensor i of a layer (mapped, droppable); 0 on success. */
int coli_v4_layer_host_drop(ColiV4Engine *engine, int layer, size_t i);
/* Reads back from disk the dropped tensor that holds `data`, at its own address: 1 and
 * its bytes when it did, 0 when `data` is in no dropped tensor, -1 on a read failure. */
int coli_v4_layer_host_restore(ColiV4Engine *engine, const void *data, uint64_t *bytes);

/* Backend-mirror accessors: the gpu handle attached to the tensor named
 * "layers.<N>.<suffix>.weight", or NULL when the tier did not upload it. */
void *coli_v4_layer_gpu(const ColiDeepSeekV4LayerWeights *weights,
                        const char *suffix);
int coli_v4_layer_gpu_set(ColiDeepSeekV4LayerWeights *weights,
                          const char *suffix, void *handle);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_layer.h ==== */

/* ==== begin deepseek_v4_sparse_attention.h ==== */

#ifdef __cplusplus
extern "C" {
#endif

int coli_v4_sparse_attention_ref(float *output, const float *queries,
                                 const float *kv, const float *sinks,
                                 const int *indices, int heads,
                                 int head_dimension, int kv_count, int topk,
                                 float softmax_scale);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_sparse_attention.h ==== */

/* ==== begin deepseek_v4_kv_cache.h ==== */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiDeepSeekV4KVCache ColiDeepSeekV4KVCache;

int coli_v4_kv_cache_create(ColiDeepSeekV4KVCache **cache,
                            int window_size, int compression_ratio,
                            int head_dimension, int max_context);
void coli_v4_kv_cache_reset(ColiDeepSeekV4KVCache *cache);
void coli_v4_kv_cache_destroy(ColiDeepSeekV4KVCache *cache);
int coli_v4_kv_cache_put_window(ColiDeepSeekV4KVCache *cache,
                                int position, const float *kv);
int coli_v4_kv_cache_put_compressed(ColiDeepSeekV4KVCache *cache,
                                    int position, const float *kv);
int coli_v4_kv_cache_indices(const ColiDeepSeekV4KVCache *cache,
                             int position, int *indices, size_t capacity);
const float *coli_v4_kv_cache_values(const ColiDeepSeekV4KVCache *cache);
int coli_v4_kv_cache_value_count(const ColiDeepSeekV4KVCache *cache);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_kv_cache.h ==== */

/* ==== begin deepseek_v4_attention_cache.h ==== */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiDeepSeekV4AttentionCache ColiDeepSeekV4AttentionCache;

int coli_v4_attention_cache_create(ColiDeepSeekV4AttentionCache **cache,
                                   int window_size, int compression_ratio,
                                   int head_dimension, int max_context);
void coli_v4_attention_cache_reset(ColiDeepSeekV4AttentionCache *cache);
void coli_v4_attention_cache_destroy(ColiDeepSeekV4AttentionCache *cache);

/* query is [heads, head_dimension]. window_kv and compressed_kv have one
 * head_dimension vector each. compressed_kv is required at ratio boundaries. */
int coli_v4_attention_cache_step(ColiDeepSeekV4AttentionCache *cache,
                                 float *output, const float *query,
                                 const float *window_kv,
                                 const float *compressed_kv,
                                 const float *sinks, int heads,
                                 int position, float softmax_scale);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_attention_cache.h ==== */

/* ==== begin deepseek_v4_attention.h ==== */

#include <stddef.h>

/* amalgamated: deepseek_v4_config.h */
/* amalgamated: deepseek_v4_layer.h */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiDeepSeekV4WindowAttentionState
    ColiDeepSeekV4WindowAttentionState;

int coli_v4_window_attention_prepare(ColiDeepSeekV4WindowAttentionState *state,
                                     const ColiDeepSeekV4LayerWeights *weights,
                                     const ColiDeepSeekV4Config *config,
                                     char *error, size_t error_size);
int coli_v4_window_attention_create(ColiDeepSeekV4WindowAttentionState **state,
                                    const ColiDeepSeekV4Config *config);
void coli_v4_window_attention_reset(ColiDeepSeekV4WindowAttentionState *state);
void coli_v4_window_attention_destroy(ColiDeepSeekV4WindowAttentionState *state);

/* Correctness-first single-KV attention. Compressed layers may use this at
 * position zero, before any compressed KV/indexer candidate exists. */
int coli_v4_attention_token_ref(float *output,
                                const ColiDeepSeekV4LayerWeights *weights,
                                const ColiDeepSeekV4Config *config,
                                const float *input, int position,
                                char *error, size_t error_size);
int coli_v4_attention_window_token_ref(
    float *output, ColiDeepSeekV4WindowAttentionState *state,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config, const float *input, int position,
    char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_attention.h ==== */

/* ==== begin deepseek_v4_attention_batch.h ==== */

/* amalgamated: deepseek_v4_attention.h */

int coli_v4_attention_window_batch_ref(
    float *outputs, ColiDeepSeekV4WindowAttentionState *state,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config, const float *inputs,
    int start_position, int batch, char *error, size_t error_size);
/* ==== end deepseek_v4_attention_batch.h ==== */

/* ==== begin deepseek_v4_attention_transaction.h ==== */

/* amalgamated: deepseek_v4_attention.h */

typedef struct ColiV4AttentionSnapshot ColiV4AttentionSnapshot;

int coli_v4_attention_snapshot_create(
    const ColiDeepSeekV4WindowAttentionState *state,
    ColiV4AttentionSnapshot **output);
int coli_v4_attention_snapshot_restore(
    ColiDeepSeekV4WindowAttentionState *state,
    const ColiV4AttentionSnapshot *snapshot);
void coli_v4_attention_snapshot_destroy(ColiV4AttentionSnapshot *snapshot);
/* Disk (de)serialization of a snapshot (little-endian raw fields + arrays).
 * write returns 0 on success; read allocates *output (0 on success). */
int coli_v4_attention_snapshot_write(const ColiV4AttentionSnapshot *snapshot,
                                     FILE *stream);
int coli_v4_attention_snapshot_read(FILE *stream,
                                    ColiV4AttentionSnapshot **output);
/* ==== end deepseek_v4_attention_transaction.h ==== */

/* ==== begin deepseek_v4_compressor.h ==== */

#include <stddef.h>

/* amalgamated: deepseek_v4_config.h */
/* amalgamated: deepseek_v4_layer.h */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiDeepSeekV4CompressorState ColiDeepSeekV4CompressorState;

typedef struct {
    const char *prefix;
    int head_dimension;
    int rotate_fp4;
} ColiDeepSeekV4CompressorOptions;

int coli_v4_compressor_create(ColiDeepSeekV4CompressorState **state,
                              const ColiDeepSeekV4LayerWeights *weights,
                              const ColiDeepSeekV4Config *config,
                              char *error, size_t error_size);
int coli_v4_compressor_create_with_options(
    ColiDeepSeekV4CompressorState **state,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config,
    const ColiDeepSeekV4CompressorOptions *options,
    char *error, size_t error_size);
void coli_v4_compressor_reset(ColiDeepSeekV4CompressorState *state);
int coli_v4_compressor_bind_weights(ColiDeepSeekV4CompressorState *state,
                                    const ColiDeepSeekV4LayerWeights *weights,
                                    char *error, size_t error_size);
void coli_v4_compressor_destroy(ColiDeepSeekV4CompressorState *state);

/* Processes one decode token. produced is set to one only when a complete
 * compression window emits a KV vector. output may be NULL on other steps. */
int coli_v4_compressor_step(ColiDeepSeekV4CompressorState *state,
                            float *output, int *produced,
                            const float *input, int position,
                            char *error, size_t error_size);

/* Like coli_v4_compressor_step, but consumes precomputed wkv/wgate matvec
 * rows (projection_dim floats each, e.g. batched on the GPU) instead of
 * projecting input itself. State updates are identical. */
int coli_v4_compressor_advance(ColiDeepSeekV4CompressorState *state,
                               float *output, int *produced,
                               const float *kv_proj, const float *gate_proj,
                               int position, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_compressor.h ==== */

/* ==== begin deepseek_v4_compressor_snapshot.h ==== */

/* amalgamated: deepseek_v4_compressor.h */

typedef struct ColiV4CompressorSnapshot ColiV4CompressorSnapshot;

int coli_v4_compressor_snapshot_create(
    const ColiDeepSeekV4CompressorState *state,
    ColiV4CompressorSnapshot **output);
int coli_v4_compressor_snapshot_restore(
    ColiDeepSeekV4CompressorState *state,
    const ColiV4CompressorSnapshot *snapshot);
void coli_v4_compressor_snapshot_destroy(ColiV4CompressorSnapshot *snapshot);
int coli_v4_compressor_snapshot_write(const ColiV4CompressorSnapshot *snapshot,
                                      FILE *stream);
int coli_v4_compressor_snapshot_read(FILE *stream,
                                     ColiV4CompressorSnapshot **output);
/* ==== end deepseek_v4_compressor_snapshot.h ==== */

/* ==== begin deepseek_v4_indexer.h ==== */

#include <stddef.h>

/* amalgamated: deepseek_v4_config.h */
/* amalgamated: deepseek_v4_layer.h */

typedef struct ColiDeepSeekV4Indexer ColiDeepSeekV4Indexer;

int coli_v4_indexer_create(ColiDeepSeekV4Indexer **state,
                           const ColiDeepSeekV4LayerWeights *weights,
                           const ColiDeepSeekV4Config *config,
                           int max_context, char *error, size_t error_size);
int coli_v4_indexer_bind_weights(ColiDeepSeekV4Indexer *state,
                                 const ColiDeepSeekV4LayerWeights *weights,
                                 char *error, size_t error_size);
void coli_v4_indexer_reset(ColiDeepSeekV4Indexer *state);
void coli_v4_indexer_destroy(ColiDeepSeekV4Indexer *state);

/* Updates the overlap compressor, then returns compressed-cache ordinals in
 * descending index score order. query_rank is the normalized q_lora vector. */
int coli_v4_indexer_step(ColiDeepSeekV4Indexer *state, int *indices,
                         int index_capacity, const float *query_rank,
                         const float *input, int position,
                         char *error, size_t error_size);
/* Like coli_v4_indexer_step, but consumes precomputed rows of the indexer
 * compressor's wkv/wgate projections for this position. */
int coli_v4_indexer_step_projected(ColiDeepSeekV4Indexer *state, int *indices,
                                   int index_capacity, const float *query_rank,
                                   const float *input, int position,
                                   const float *kv_proj, const float *gate_proj,
                                   char *error, size_t error_size);
/* Batched prefill split of the step: advance per token (in order), then
 * select for the whole chunk at once. */
int coli_v4_indexer_advance(ColiDeepSeekV4Indexer *state, const float *input,
                            int position, const float *kv_proj,
                            const float *gate_proj, char *error,
                            size_t error_size);
int coli_v4_indexer_select_batch(ColiDeepSeekV4Indexer *state, int *indices,
                                 int index_capacity, const float *query_ranks,
                                 const float *inputs, int start_position,
                                 int batch, const int *counts, int *selected,
                                 char *error, size_t error_size);
const float *coli_v4_indexer_compressed_values(
    const ColiDeepSeekV4Indexer *state);
int coli_v4_indexer_compressed_count(const ColiDeepSeekV4Indexer *state);
/* ==== end deepseek_v4_indexer.h ==== */

/* ==== begin deepseek_v4_indexer_snapshot.h ==== */

/* amalgamated: deepseek_v4_indexer.h */

typedef struct ColiV4IndexerSnapshot ColiV4IndexerSnapshot;

int coli_v4_indexer_snapshot_create(const ColiDeepSeekV4Indexer *state,
                                    ColiV4IndexerSnapshot **output);
int coli_v4_indexer_snapshot_restore(ColiDeepSeekV4Indexer *state,
                                     const ColiV4IndexerSnapshot *snapshot);
void coli_v4_indexer_snapshot_destroy(ColiV4IndexerSnapshot *snapshot);
int coli_v4_indexer_snapshot_write(const ColiV4IndexerSnapshot *snapshot,
                                   FILE *stream);
int coli_v4_indexer_snapshot_read(FILE *stream, ColiV4IndexerSnapshot **output);
/* ==== end deepseek_v4_indexer_snapshot.h ==== */

/* ==== begin deepseek_v4_expert.h ==== */

#include "expert_store.h"

#ifdef __cplusplus
extern "C" {
#endif

int coli_v4_expert_forward_ref(float *output, const ColiExpertView *expert,
                               const float *input, float route_weight,
                               float swiglu_limit);

/* Batch-major routed-expert forward.  The row-major FP4 path streams each
 * matrix once for all items; unsupported packed layouts fall back to the
 * scalar entry point without changing its numerical contract. */
int coli_v4_expert_forward_batch_ref(float *outputs,
                                     const ColiExpertView *expert,
                                     const float *inputs,
                                     const float *route_weights,
                                     int batch, float swiglu_limit);

int coli_v4_shared_expert_forward_ref(float *output,
                                      const ColiTensorView *gate,
                                      const ColiTensorView *down,
                                      const ColiTensorView *up,
                                      const float *input,
                                      float swiglu_limit);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_expert.h ==== */

/* ==== begin deepseek_v4_expert_store.h ==== */

#include <stddef.h>
#include <stdint.h>

#include "expert_store.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ColiDeepSeekV4ExpertStoreOptions {
    const char *model_dir;
    int layers;
    int experts_per_layer;
    uint64_t cache_bytes;
    /* Optional hot-pin policy (-1 / 0 => implementation default). */
    int pin_slots_per_layer;
    uint64_t repin_interval;
    /* Internal range executors must not benchmark arbitrary bytes from a
     * complete checkpoint while opening one layer slice. */
    int skip_mirror_setup;
    /* The RAM the plan keeps for the system: filling the cache before the first
     * request stops short of taking free memory below it (0: no such check). */
    uint64_t keep_free_bytes;
} ColiDeepSeekV4ExpertStoreOptions;

int coli_deepseek_v4_expert_store_open(
    const ColiDeepSeekV4ExpertStoreOptions *options,
    ColiExpertStore **store,
    char *error,
    size_t error_size);
/* Reads into the cache, before the first request, every expert its slots hold, or
 * with fewer slots each layer's most used ones in the history (#2109). Counts no
 * use; runs once per store. Returns the experts it could not read. */
int coli_v4_expert_store_prewarm(ColiExpertStore *store);
/* Opt-in (COLI_V4_TIER_PREWARM=1): fill VRAM mirrors globally by usage history
 * before READY, dropping temporary RAM copies once mirrored, then fill RAM with
 * the remaining ranked experts. Clean no-op when disabled or without history. */
int coli_v4_expert_store_prewarm_tiers(ColiExpertStore *store);

/* Plain SSD implementation underneath the optional hot-row/autopin wrapper.
 * Segment adapters use it so opening a layer range never warms experts from
 * layers outside that range.  It remains an internal symbol, not public ABI. */
int coli_deepseek_v4_expert_store_open_base(
    const ColiDeepSeekV4ExpertStoreOptions *options,
    ColiExpertStore **store,
    char *error,
    size_t error_size);

/* Batched CPU prefill only: `layer` borrows the complete expert-cache pool;
 * a negative value restores ordinary per-layer miss allocation for decode.
 * Alternative registered ExpertStore backends safely ignore the request. */
void coli_v4_expert_store_prefill_pool(ColiExpertStore *store, int layer);

/* How many expert leases `layer` can hold at once: its slots, or every slot
 * while the prefill pool lends them to it. 0 for an alternative backend. */
int coli_v4_expert_store_lease_capacity(ColiExpertStore *store, int layer);

/* The CUDA expert bank (COLI_CUDA_MOE_BATCH=1 prefill) reads through
 * lookup_uncounted, a lookup that leaves the routing books alone, and keeps the
 * books for one chunk's routing on `layer` (`count` expert ids, each token's
 * top-k as the router returned them): each member of its union once, in
 * ascending order as the CPU union looks them up. touch_union, before the
 * bank's reads, gives the members the RAM cache holds the recency touch a hit
 * gives; note_union, once the chunk is done, counts each member the way a
 * lookup counts it. Neither leases, reads, inserts nor evicts. Another
 * ExpertStore backend gets a plain lookup and no books. */
int coli_v4_expert_store_lookup_uncounted(ColiExpertStore *store,
                                          ColiExpertKey key,
                                          ColiExpertView *view);
/* V4_RAM_PROMPT_COLD (opt-in): while on, the bank's reads during a prompt go
 * to the oldest end of the RAM cache's recency list (deepseek_v4.c). */
void coli_v4_expert_store_prompt_sweep(ColiExpertStore *store, int on);
void coli_v4_expert_store_touch_union(ColiExpertStore *store, int layer,
                                      const int *ids, int count);
void coli_v4_expert_store_note_union(ColiExpertStore *store, int layer,
                                     const int *ids, int count);

/* Exclusive RAM/VRAM (vk_tier.h's vkt_ram_first): when set, a full RAM cache gives up
 * first a slot whose expert the device holds, and reports it through ram_gave. The
 * store's eviction reads them in every build; only a Vulkan one sets them. */
extern int (*coli_v4_expert_store_ram_first)(int layer, int expert);
extern void (*coli_v4_expert_store_ram_gave)(void);

/* VRAM-first decode (V4_GPU_RESIDENT_FIRST, the CUDA tier). An expert mirrored
 * in VRAM is computed without a store lookup, so:
 *   note_vram  counts the routings decode served from VRAM, once per
 *              token-layer, where a lookup counts its routing (the .coli_usage
 *              history, the dashboard's HITS and heat), but not as a request,
 *              hit or miss (those describe the RAM cache) nor in the pin
 *              ranking's usage and request clock (mirrored experts must
 *              neither rank nor pace the RAM pins). No-op on another
 *              ExpertStore backend.
 *   vram_held  when set, marks held[expert] for each expert of `layer` that
 *              decode would compute from VRAM, and the RAM pin ranking leaves
 *              those out: a pin would hold a RAM slot that is never read.
 *              Called with the store's lock held, from whichever thread looks
 *              an expert up; NULL unless the CUDA tier set it at engine open. */
void coli_v4_expert_store_note_vram(ColiExpertStore *store, int layer,
                                    const int *experts, int count);
extern void (*coli_v4_expert_store_vram_held)(ColiExpertStore *store, int layer,
                                              unsigned char *held, int experts);

/* Count a routing the device served (pin ranking, HITS and EMAP heat, the
 * .coli_usage history) without touching RAM cache hit/miss counters, and query
 * an expert's persistent routing frequency for VRAM priority (V4_GPU_HOT_CACHE). */
void coli_v4_expert_store_note_routed(ColiExpertStore *store, ColiExpertKey key);
uint64_t coli_v4_expert_store_frequency(ColiExpertStore *store, ColiExpertKey key);

/* Bytes a slab holds past its record. A direct read lands a 4 KiB-aligned
 * window of the file in the slab, and the record's weights stay where that
 * window put them (V4_SLAB_SHIFT): the scale run rounded up to a page, the
 * window's leading pad and its trailing round-up are three pages at most. */
#define COLI_V4_EXPERT_SLAB_SLACK 16384u
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* The routed-expert tier (vk_tier.c, Makefile.deepseek-v4 VK=1; cu_tier.c on a CUDA device). The MoE
 * units reach it through this table, which the engine's own unit fills when
 * COLI_VULKAN=1 started the tier (GENERATE_STATS, the one unit that links the
 * backend); it stays NULL in every other link of the units, the parent's tests
 * among them. The tier serves `store` only, from the engine thread only:
 *   issue  x[S][hidden] already rounded to E4M3 per 128, idx/w[S*K] the routing
 *          and its weights; returns how many (s, k) the device took (taken[]);
 *   join   the taken rows, f32 (the caller rounds each to bf16); 0 = recompute
 *          them on the CPU;
 *   note   an expert the CPU computed, as the store lent it (rows16 or not);
 *   routed a routing the device served: counted as a store lookup counts one. */
typedef struct {
    ColiExpertStore *store;
    int (*issue)(int layer, const float *x, int S, int K, const int *idx, const float *w,
                 uint8_t *taken);
    int (*join)(const float **rows);
    void (*note)(const ColiExpertView *view);
    void (*routed)(ColiExpertKey key);
} ColiV4VkTier;
extern const ColiV4VkTier *coli_v4_vk_tier;

/* The hot store's side of the tier (no-ops on another ExpertStore backend):
 * its history as [layers][experts] counts, whether an expert sits in the RAM
 * cache now, and one expert read from disk into `buffer` (record_bytes + 8192
 * bytes, 4096-aligned), outside the cache and its books, row-major.
 * device_tier, when set, marks an expert the device holds as tier 2 in EMAP. */
uint32_t *const *coli_v4_expert_store_history(ColiExpertStore *store);
int coli_v4_expert_store_in_ram(ColiExpertStore *store, ColiExpertKey key);
uint64_t coli_v4_expert_store_record_bytes(ColiExpertStore *store);
/* A GGUF store's experts at `layer` (st_gguf.h): 1 with the ggml types of gate (w1), up
 * (w3) and down (w2) as the file has them, *mx = 1 when the store lays them out as the
 * checkpoint's FP4 (all three MXFP4); 0 for a checkpoint's store, -1 without one. */
int coli_v4_expert_store_gguf_form(ColiExpertStore *store, int layer, int types[3], int *mx);
/* buffer: 4 KiB-aligned, the store's record bytes + COLI_V4_EXPERT_SLAB_SLACK.
 * The view points into it, not necessarily at its first byte. */
int coli_v4_expert_store_read_private(ColiExpertStore *store, ColiExpertKey key,
                                      unsigned char *buffer, ColiExpertView *view);
extern int (*coli_v4_expert_store_device_tier)(int layer, int expert);

#endif /* COLI_VULKAN || COLI_CUDA */
/* Resident dense layers table exposed by LAYER_RESIDENT so the block unit
 * can run the next layer's router early (V4_NEXT_PREFETCH). */
extern const ColiDeepSeekV4LayerWeights *g_v4_next_layers;
extern const unsigned char *g_v4_next_ready;
extern int g_v4_next_nlayers;
/* Next-layer prefetcher hooks into the hot expert store:
 *   lookup_set_prefetch  marks the calling thread's lookup as a prefetch
 *                        (honoured by V4_PREFETCH_NO_CREDIT);
 *   resident             1 if key sits in RAM cache, 0 if not, -1 on error;
 *   record_bytes         bytes per expert record in the store (0 if unknown). */
void coli_v4_expert_lookup_set_prefetch(int on);
int coli_v4_expert_store_resident(ColiExpertStore *store, ColiExpertKey key);
uint64_t coli_v4_expert_store_record_bytes(ColiExpertStore *store);
/* V4_NEXT_PREFETCH_TOKSTART (block unit): a decode forward on `token` starts;
 * queue the leading hash-routed layers' exact tid2eid experts early. */
void coli_v4_np_token_start(ColiExpertStore *store, const ColiDeepSeekV4Config *config,
                            int token);
/* The compressor's and the indexer's views (the Vulkan dense chain, the
 * CUDA fused layer's state mirror). */
typedef struct { float *kv, *score; int rows, projection, ratio, head_dim, rotate_fp4; } ColiV4CompressorView;
int coli_v4_compressor_view(ColiDeepSeekV4CompressorState *state, ColiV4CompressorView *view);
typedef struct { float *keys; int count, capacity, head_dim; ColiDeepSeekV4CompressorState *compressor; } ColiV4IndexerView;
int coli_v4_indexer_view(ColiDeepSeekV4Indexer *state, ColiV4IndexerView *view);
#ifdef COLI_VULKAN
/* The dense chain (deepseek_v4_chain.h, COLI_VK_CHAIN): a layer's attention state as its
 * units keep it, so the chain can mirror it on the device and write back what a forward
 * changed, as the CPU would have left it. The views point into the live state.
 *   attention  the window ring [window][head_dim] (position % window), the compressed
 *              rows [capacity][head_dim] and their count, the compressor and the
 *              indexer (NULL on a layer without them, or before the layer first ran:
 *              coli_v4_window_attention_prepare makes them);
 *   compressor its ring: kv and score rows [rows][projection] (rows = ratio, twice that
 *              with the overlap of ratio 4; projection = head_dim, twice that likewise);
 *   indexer    its keys [capacity][head_dim] and their count, and its compressor.
 * reserve makes room for `rows` rows (the contents kept, the count untouched); set_count
 * sets the count (at most the capacity). */
typedef struct {
    float *kv, *compressed;
    int window, head_dim, ratio, compressed_count, compressed_capacity;
    ColiDeepSeekV4CompressorState *compressor;
    ColiDeepSeekV4Indexer *indexer;
} ColiV4AttentionView;
int coli_v4_attention_view(ColiDeepSeekV4WindowAttentionState *state, ColiV4AttentionView *view);
int coli_v4_attention_reserve(ColiDeepSeekV4WindowAttentionState *state, int rows);
int coli_v4_attention_set_count(ColiDeepSeekV4WindowAttentionState *state, int count);
int coli_v4_indexer_reserve(ColiDeepSeekV4Indexer *state, int rows);
int coli_v4_indexer_set_count(ColiDeepSeekV4Indexer *state, int count);
/* The MoE of `rows` normalized FFN rows without the shared expert: each row's routed
 * experts summed in the CPU block's order (the store, the Vulkan tier), the sum left as
 * it stands before the CPU adds the shared expert and rounds; the chain adds the shared
 * expert it ran on the device. tokens: the rows' ids (the hash router). 0, or -1 with
 * the reason in error. */
int coli_v4_moe_routed(float *routed, const ColiDeepSeekV4LayerWeights *weights,
                       const ColiDeepSeekV4Config *config, ColiExpertStore *store,
                       const float *inputs, const int *tokens, int rows,
                       char *error, size_t error_size);
#endif

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_expert_store.h ==== */

/* ==== begin deepseek_v4_block.h ==== */

#include <stddef.h>

/* amalgamated: deepseek_v4_config.h */
/* amalgamated: deepseek_v4_attention.h */
/* amalgamated: deepseek_v4_layer.h */
#include "expert_store.h"

#ifdef __cplusplus
extern "C" {
#endif

int coli_v4_block_token_ref(float *output_hc,
                            const ColiDeepSeekV4LayerWeights *weights,
                            const ColiDeepSeekV4Config *config,
                            ColiExpertStore *experts,
                            const float *input_hc, int token, int position,
                            char *error, size_t error_size);
int coli_v4_block_window_token_ref(
    float *output_hc, ColiDeepSeekV4WindowAttentionState *attention,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config, ColiExpertStore *experts,
    const float *input_hc, int token, int position,
    char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
/* ==== end deepseek_v4_block.h ==== */

/* ==== begin deepseek_v4_block_batch.h ==== */

/* amalgamated: deepseek_v4_attention.h */
/* amalgamated: deepseek_v4_config.h */
/* amalgamated: deepseek_v4_layer.h */
#include "expert_store.h"

int coli_v4_block_window_batch_ref(
    float *outputs_hc, ColiDeepSeekV4WindowAttentionState *attention,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config, ColiExpertStore *experts,
    const float *inputs_hc, const int *tokens, int start_position, int batch,
    char *error, size_t error_size);
/* rows of several conversations, each with its attention state and position */
int coli_v4_block_window_rows_ref(
    float *outputs_hc, ColiDeepSeekV4WindowAttentionState **attention,
    const ColiDeepSeekV4LayerWeights *weights,
    const ColiDeepSeekV4Config *config, ColiExpertStore *experts,
    const float *inputs_hc, const int *tokens, const int *positions, int batch,
    char *error, size_t error_size);
/* ==== end deepseek_v4_block_batch.h ==== */

/* ==== begin deepseek_v4_resource_plan.h ==== */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t available_bytes;
    uint64_t user_limit_bytes;
    uint64_t maximum_layer_bytes;
    uint64_t runtime_other_bytes;
    uint64_t expert_record_bytes;
    int sparse_layers;
    int routed_topk;
    int experts_per_layer;
} ColiDeepSeekV4ResourceInputs;

typedef struct {
    uint64_t os_available_bytes;
    uint64_t planner_available_bytes;
    uint64_t system_reserve_bytes;
    uint64_t runtime_reserve_bytes;
    uint64_t minimum_expert_bytes;
    uint64_t expert_cache_bytes;
    uint64_t projected_bytes;
    int slots_per_layer;
} ColiDeepSeekV4ResourcePlan;

typedef struct {
    uint64_t available_bytes;
    uint64_t fixed_bytes;
    uint64_t dense_bytes;
    uint64_t minimum_expert_bytes;
} ColiDeepSeekV4ResidentTierInputs;

typedef struct {
    uint64_t dense_bytes;
    int dense_resident;
} ColiDeepSeekV4ResidentTierPlan;

uint64_t coli_v4_os_available_memory(void);
int coli_v4_resource_plan_compute(
    ColiDeepSeekV4ResourcePlan *plan,
    const ColiDeepSeekV4ResourceInputs *inputs,
    char *error, size_t error_size);
int coli_v4_resident_tier_plan(
    ColiDeepSeekV4ResidentTierPlan *plan,
    const ColiDeepSeekV4ResidentTierInputs *inputs,
    char *error, size_t error_size);
/* ==== end deepseek_v4_resource_plan.h ==== */

/* ==== begin deepseek_v4_head_cache.h ==== */

#include <stddef.h>
#include <stdint.h>

int coli_v4_head_cache_probe(const ColiSafetensorsIndex *index, uint64_t *bytes,
                             char *error, size_t error_size);
int coli_v4_head_cache_load(ColiV4Engine *engine,
                            const ColiSafetensorsIndex *index,
                            char *error, size_t error_size);
uint64_t coli_v4_head_cache_bytes(const ColiV4Engine *engine);
const void *coli_v4_head_cache_data(const ColiV4Engine *engine,
                                    int shard, uint64_t offset, size_t length);
/* ==== end deepseek_v4_head_cache.h ==== */


/* Runtime options live on ColiV4Engine. */
typedef struct {
    const char *target_model_dir;
    uint64_t memory_limit_bytes;
    int context_tokens;
    int dense_resident;
    uint64_t target_expert_cache_bytes;
    int pin_slots_per_layer;
    uint64_t repin_interval;
    uint64_t dspark_reserve_bytes;
} ColiDeepSeekV4RuntimeOptions;

enum { COLI_V4_RESIDENT_MAX_LAYERS = 128 };

/* engine open: seconds spent building target_index (printed by the auto
 * store planner as the v4_open line). Defined in the engine unit. */
extern double g_v4_open_index_seconds;

/* Decode MoE counters (V4_SERVE_STATS_LOG), process totals. Defined in the
 * block unit, read by the serve unit's per-turn lines, in every build (a
 * CPU-only one keeps them at 0 where they need the CUDA tier). They count
 * only while g_v4_dec_counting is set, which target_token does around a
 * single-token decode forward: prefill chunks and batched decode (speculative
 * verify, the KV_SLOTS mux) are left out. Per token-layer: calls, its wall
 * time from routing on, the wait for store fetches, the VRAM attach time and
 * the mirror uploads it caused, the fused/grouped GPU compute; per expert:
 * computed from VRAM without a store lookup (V4_GPU_RESIDENT_FIRST) or
 * fetched from the store. */
extern int g_v4_dec_counting;
extern unsigned long long g_v4_dec_calls, g_v4_dec_uploads;
extern double g_v4_dec_total_s, g_v4_dec_fetch_s, g_v4_dec_attach_s, g_v4_dec_gpu_s;
extern unsigned long long g_v4_gpu_first_hits, g_v4_dec_store_fetches;

/* DSV4_CUDA_REQUIRE: nonzero turns every CPU fallback of the GPU tier's open into an error */
static inline int coli_v4_gpu_required(void) {
    const char *s = getenv("DSV4_CUDA_REQUIRE");
    return s && atoi(s) != 0;
}

#ifdef COLI_V4_GPU_TIER
/* Provided by the COLI_V4_UNIT_GPU translation unit. Compiled in only on the
 * Windows CUDA build; every call site elsewhere is guarded by COLI_V4_GPU_TIER
 * so non-GPU objects never reference these symbols. */
int coli_v4_gpu_engine_open(ColiV4Engine *engine);
void coli_v4_gpu_engine_close(ColiV4Engine *engine);
int coli_v4_gpu_layer_upload(ColiV4Engine *engine, int layer,
                             ColiDeepSeekV4LayerWeights *weights);
int coli_v4_gpu_fp8_matvec(const ColiTensorView *w, float *output,
                           const float *input);
/* V4_ATTN_BATCH_PROJ: n fp8 decode matvecs over one input in one round trip; outs[i]
 * gets rows[i] floats, bit-identical to coli_v4_gpu_fp8_matvec per tensor. */
int coli_v4_gpu_proj_batch(void *const *tensors, const int *rows, float **outs,
                           int n, const float *input);
int coli_v4_gpu_fp8_matmul_batch(const ColiTensorView *w, float *outputs,
                                 const float *inputs, int batch);
int coli_v4_gpu_kv_ring_append(const ColiDeepSeekV4LayerWeights *weights,
                               const float *rows, int start_pos, int count,
                               int window, int dim);
int coli_v4_gpu_kv_comp_append(const ColiDeepSeekV4LayerWeights *weights,
                               const float *rows, int start_idx, int count,
                               int dim);
int coli_v4_gpu_kv_cache_sync(const ColiDeepSeekV4LayerWeights *weights,
                              const float *cpu_ring, int window, int head_dim,
                              int start_position, const float *compressed,
                              int comp_total);
void coli_v4_gpu_kv_cache_advance(const ColiDeepSeekV4LayerWeights *weights,
                                  const float *rows, int start_position,
                                  int count, int window, int head_dim,
                                  int comp_total);
void coli_v4_gpu_kv_cache_poison(const ColiDeepSeekV4LayerWeights *weights);
void coli_v4_gpu_kv_cache_invalidate_all(void);
int coli_v4_gpu_sparse_attention_batch_cached(
    const ColiDeepSeekV4LayerWeights *weights, float *attended,
    const float *q, const float *chunk, int chunk_start, const float *sinks,
    const int *meta, int abs_base, int comp_limit, int heads, int head_dim,
    int batch);
int coli_v4_gpu_fp8_ref_matmul(const ColiDeepSeekV4LayerWeights *weights,
                               const ColiTensorView *w, const float *x_qdq,
                               int tokens, float *y);
int coli_v4_gpu_indexer_score_batch(
    const ColiDeepSeekV4LayerWeights *weights, float *scores,
    const float *queries, const float *keys, const float *head_w,
    const int *counts, int tokens, int heads, int dim, int count);
/* V4_IDX_FUSED: the fused layer's indexer over resident weights and keys.
 * prepare uploads a layer's weights at mirror time; keys_reset drops the
 * layer's resident keys. */
/* n bf16 projection mirrors (keys) over the same inputs in one round trip;
 * outs[i] gets batch x rows(i). -1 when any mirror is missing. */
int coli_v4_gpu_bf16_project_multi(
    const ColiDeepSeekV4LayerWeights *weights, const char *const *keys, int n,
    float *const *outs, const float *inputs, int batch);
int coli_v4_gpu_decode_proj_multi(const ColiDeepSeekV4LayerWeights *weights,
                                  void *const *fp8_gpu, int nf, const char *const *keys, int nk,
                                  float *const *outs, const float *input);   /* V4_DECODE_PROJ6 */
int coli_v4_gpu_indexer_fused_wanted(void);
int coli_v4_gpu_indexer_resident_prepare(const ColiDeepSeekV4LayerWeights *weights, int device);
void coli_v4_gpu_indexer_keys_reset(const ColiDeepSeekV4LayerWeights *weights, int layer);
void coli_v4_gpu_kv_cache_mark(const ColiDeepSeekV4LayerWeights *weights,
                               int position, int window, int comp_total);
int coli_v4_gpu_attention_decode_fused(
    const ColiDeepSeekV4LayerWeights *weights, const float *input, int hidden,
    int position, const ColiTensorView *wq_a, const ColiTensorView *wkv,
    const ColiTensorView *wq_b, const ColiTensorView *wo_a, int groups,
    const ColiTensorView *wo_b, int has_comp, int has_idx, const void *q_norm_raw,
    int q_rank, const void *kv_norm_raw, int head_dim, float eps,
    const float *cosines, const float *sines, int rope_dim, const float *sinks,
    int first, int comp_total, int heads, ColiDeepSeekV4Indexer *indexer,
    int idx_count, int topk, const ColiTensorView *iwq, const uint16_t *ihw,
    int idx_heads, int idx_dim, int emit, int ratio, const ColiV4CompressorView *cs,
    const float *const *cs_ape, const void *const *cs_norm, const float *ecos,
    const float *esin, float *output, float *kv_out, float *qa_out,
    float *ckv_out, float *cg_out, float *ikv_out, float *ig_out, int *sel_out,
    int *sel_count, float *q_out, float *const *emit_out);
/* V4_WO_CHAIN: decode's cached sparse attention -> inverse RoPE -> wo_a ->
 * wo_b on the device in one round trip; output[hidden] bf16-rounded. With qa
 * (q NULL) the query is made on the card from the wq_b mirror (bf16 round,
 * per-head rmsnorm with eps, forward RoPE). attended_out / oa_out / q_out:
 * verify downloads (DSV4_WO_VERIFY). */
int coli_v4_gpu_attention_decode_chain(
    const ColiDeepSeekV4LayerWeights *weights, const float *q, const float *kv,
    int position, const float *sinks, const int *meta, const int *sel, int selstride,
    int first, int comp_total, int heads, int head_dim, const float *cosines,
    const float *sines, int rope_dim, const ColiTensorView *wo_a, int groups,
    const ColiTensorView *wo_b, float *output, float *attended_out, float *oa_out,
    const float *qa, int q_rank, const ColiTensorView *wq_b, float eps, float *q_out);
int coli_v4_gpu_sparse_attention_batch_cached_idx(
    const ColiDeepSeekV4LayerWeights *weights, float *attended,
    const float *q, const float *chunk, int chunk_start, const float *sinks,
    const int *meta, const int *sel, int selstride, int abs_base,
    int comp_limit, int heads, int head_dim, int batch);
int coli_v4_gpu_moe_batch_wanted(void);
void coli_v4_gpu_moe_batch_release(void);
void coli_v4_gpu_moe_batch_hint(int total_fresh_tokens);
void coli_v4_gpu_moe_batch_prefill(int prefill);
int coli_v4_gpu_moe_batch_union(float *outputs,
                                const ColiDeepSeekV4LayerWeights *weights,
                                const ColiDeepSeekV4Config *config,
                                ColiExpertStore *store,
                                const float *inputs, const int *tokens,
                                int batch);
void coli_v4_gpu_moe_batch_routes_out(int *ids, float *weights, int *filled);
void coli_v4_dump2_sync(void);
/* Resident experts: 0 = done (or a budget fallback under auto), -1 = a hard
 * failure the engine must reject. */
int coli_v4_gpu_experts_init(ColiV4Engine *engine, char *error, size_t error_size);
int coli_v4_gpu_experts_preload(ColiV4Engine *engine, char *error, size_t size);
int coli_v4_gpu_experts_resident(ColiExpertStore *store, int layer);
int coli_v4_gpu_moe_resident(ColiExpertStore *store, int layer,
    const int *ids, const float *weights, int count,
    void *shared_gate, void *shared_up, void *shared_down,
    float limit, float *output, const float *input);
int coli_v4_gpu_resident_route(float *output,
    const ColiDeepSeekV4LayerWeights *weights, const ColiDeepSeekV4Config *config,
    ColiExpertStore *store, const float *input, int token);
void coli_v4_gpu_head_upload(ColiV4Engine *engine);
int coli_v4_gpu_head_ready(ColiV4Engine *engine);
int coli_v4_gpu_head_lazy(void);
int coli_v4_gpu_head_scores(ColiV4Engine *engine,const float *input,float *scores);
int coli_v4_gpu_head_batch(ColiV4Engine *engine,const float *input,int batch,
                           float *scores,int *ids,float *values);
int coli_v4_gpu_wo_decode(const ColiTensorView *a, const ColiTensorView *b,
                           float *output, const float *input, int groups);
int coli_v4_gpu_matvec_grouped(const ColiTensorView *w, float *output,
                               const float *input, int groups);
/* Batched GPU attention offloads for prefill (COLI_CUDA_ATTN_BATCH=1).
 * Every entry returns non-zero on any refusal so the caller can fall back to
 * the CPU reference for the whole chunk. */
int coli_v4_gpu_attn_batch_wanted(void);
extern int coli_v4_gpu_attn_default;   /* COLI_CUDA_ATTN_BATCH unset: on for a GGUF on the CUDA tier */
int coli_v4_gpu_indexer_prepare(const ColiDeepSeekV4LayerWeights *weights,
    const float *input, float *queries, float *head_weights, int dimension);
int coli_v4_gpu_compressor_project(
    const ColiDeepSeekV4LayerWeights *weights, const char *prefix,
    float *kv, float *gate, const float *input);
/* Runs both bf16 projection matrices (wkv_key/wgate_key mirrors) over the
 * whole chunk: kv_proj/gate_proj receive [batch][rows-of-mirror]. */
int coli_v4_gpu_compressor_project_batch(
    const ColiDeepSeekV4LayerWeights *weights, const char *wkv_key,
    const char *wgate_key, int expected_rows, float *kv_proj,
    float *gate_proj, const float *inputs, int batch);
/* Sparse window attention over a linear KV slab; contract described at
 * dsv4_cuda_sparse_attn_batch. */
int coli_v4_gpu_sparse_attention_batch(
    const ColiDeepSeekV4LayerWeights *weights, float *attended,
    const float *q, const float *values, const float *sinks, const int *meta,
    int value_rows, int comp_base, int heads, int head_dim, int batch);
/* Grouped wo_a + wo_b over the whole chunk through the fp8-bf16 wo_a mirror.
 * q_width = heads*head_dim (context row), hidden = output row. */
int coli_v4_gpu_attention_wo_batch(
    const ColiDeepSeekV4LayerWeights *weights, float *outputs,
    const float *attended, int groups, int q_width, int hidden, int batch);
/* Batched mHC: whole-chunk normalized_hc_pre / coli_v4_hc_post through the
 * hc_<branch>_fn/scale/base and norm f32 mirrors (hc must be 4, hidden 4096).
 * posts is [batch][hc], combs [batch][hc*hc]; layouts match the CPU arrays. */
int coli_v4_gpu_mhc_pre_norm_batch(
    const ColiDeepSeekV4LayerWeights *weights, const char *branch,
    const char *norm_key, float *posts, float *combs, float *normalized,
    const float *inputs_hc, int hc, int hidden, int batch);
int coli_v4_gpu_mhc_post_batch(
    const ColiDeepSeekV4LayerWeights *weights, float *outputs_hc,
    const float *branch, const float *residual_hc, const float *posts,
    const float *combs, int hc, int hidden, int batch);
/* V4_MHC_CHAIN=1 (opt-in, default off; needs V4_DECODE_GPU_MHC=1 and
 * COLI_CUDA_ATTN_BATCH=1): inside target_token's layer loop (the scope) the
 * decode token's four hc streams stay on the device between mHC calls. A post
 * leaves its output in a device mirror without downloading it (the host buffer
 * is then STALE) and the next pre reads it there instead of re-uploading;
 * each pre downloads only x and post/comb, into pinned buffers, with one sync.
 * Same kernels, same inputs: bit-identical to the V4_DECODE_GPU_MHC path.
 * Host readers of a stale buffer call materialize first; any CPU fallback
 * calls flush. V4_MHC_CHAIN_VERIFY=1 (implies the chain) also runs the old
 * path on shadow mirrors and byte-compares streams, x, post and comb.
 * begin opens the scope on the calling thread (1 = chained, 0 = off); end
 * downloads what is still stale and closes it (0, or -1 when a download
 * failed). active: the scope is open on this thread. */
int coli_v4_gpu_mhc_chain_begin(void);
int coli_v4_gpu_mhc_chain_end(void);
int coli_v4_gpu_mhc_chain_active(void);
/* host: a buffer whose bytes may live only on the device; downloads them when
 * they do (the device copy stays valid). 0 ok/nothing to do, -1 failure. */
int coli_v4_gpu_mhc_chain_materialize(const float *host);
/* Downloads whatever is stale and forgets every device residency: the host
 * buffers are authoritative again (CPU fallbacks). 0 ok, -1 failure. */
int coli_v4_gpu_mhc_chain_flush(void);
/* site 0 = attn (hc_attn_*, attn_norm), 1 = ffn (hc_ffn_*, ffn_norm); batch 1.
 * Same contract as coli_v4_gpu_mhc_pre_norm_batch / _post_batch (non-zero =
 * refused, the caller flushes and runs the CPU step), except that the post
 * leaves outputs_hc stale. */
int coli_v4_gpu_mhc_chain_pre(
    const ColiDeepSeekV4LayerWeights *weights, int site, float *posts,
    float *combs, float *normalized, const float *inputs_hc, int hc, int hidden);
int coli_v4_gpu_mhc_chain_post(
    const ColiDeepSeekV4LayerWeights *weights, int site, float *outputs_hc,
    const float *branch, const float *residual_hc, const float *posts,
    const float *combs, int hc, int hidden);
/* MoE router offload: mirrors the bf16 route contract of coli_v4_route_bf16.
 * Uses the resident layer's uploaded f32 gate/bias mirrors through
 * dsv4_cuda_route (which hardcodes 256 experts / top-k 6); any shape or
 * mirror mismatch returns non-zero so the caller falls back to the CPU route. */
int coli_v4_gpu_route(float *route_weights, int *indices, const float *input,
                      const ColiDeepSeekV4LayerWeights *weights,
                      const float *bias, const int *forced_indices,
                      int experts, int dimension, int topk, float route_scale);
/* Best-effort fp4 mirror attach for a routed expert. Returns 0 when all three
 * of view->gate/up/down now carry Dsv4CudaTensor* handles (cached on first
 * use), non-zero when the tier is inactive or the expert must stay on the CPU
 * fp4 path. Only block_rows==1 views are mirrored; rows16-packed slots are
 * skipped. */
int coli_v4_gpu_expert_attach(ColiExpertStore *store, ColiExpertView *view);
/* Grow-only prewarm upload: mirrors `view` into VRAM without recycling existing
 * residents; returns 0 on success or non-zero when capacity/reserve is reached. */
int coli_v4_gpu_expert_warm(ColiExpertStore *store, ColiExpertView *view);
/* Populates caller-zeroed bitmap `bits` (bit layer*cols + expert) for every
 * expert currently mirrored in VRAM (primary caches and peer pool) without
 * touching LRU stamps. `bits` may be NULL to query the count only. */
int coli_v4_gpu_mirror_bitmap(ColiExpertStore *store, uint8_t *bits, int rows,
                              int cols);
/* lookup-only twin: reports residency, never uploads (hybrid q* split) */
int coli_v4_gpu_expert_peek(ColiExpertStore *store, ColiExpertView *view);
/* 1 while a peer mirror pool (DSV4_CUDA_PEER_DEVICE) is in use, 0 without
 * one or once a peer-side CUDA failure latched its device off. */
int coli_v4_gpu_peer_pool_up(void);
/* Mirror uploads so far (a new mirror, or a recycled one refilled), any cache:
 * the decode MoE counts the ones its own attaches cause. */
unsigned long long coli_v4_gpu_expert_uploads(void);
/* V4_GPU_RESIDENT_FIRST=1: decode computes an expert mirrored in VRAM without
 * asking the store (block unit; the GPU unit reads it at engine open). */
int coli_v4_gpu_resident_first(void);
/* DSV4_HYBRID=1 gate plus its cross-unit counters/EMAs: defined in the block
 * unit, read by the serve unit's per-turn stderr line. */
int coli_v4_hybrid_enabled(void);
int coli_v4_hot_split_on(void);
void coli_v4_hot_split_auto(int on);
void coli_v4_gpu_hot_touch(int layer, const int *ids, int count);
int coli_v4_gpu_hot_pick(int layer, const int *ids, const int *candidates, int count);
int coli_v4_gpu_expert_admit_hot(ColiExpertStore *store, ColiExpertView *view);
/* async attach (enqueue only; drain closes the pipeline before compute) */
int coli_v4_gpu_expert_attach_async(ColiExpertStore *store,
                                    ColiExpertView *view);
int coli_v4_gpu_expert_drain(ColiExpertStore *store);
/* V4_UPLOAD_THREAD=1: a decode step hands the attach of an expert it read to
 * the uploader thread and goes on to its next read. attach_queued returns 0
 * when the view was handed over (it must stay in place, with its lease, until
 * the settle) and -1 when the caller attaches it itself. The join waits for
 * the handed views (their gpu handles are final when it returns) and orders
 * every card's compute stream after the copies still in flight; the settle
 * waits for those copies, before the leases are released. */
int coli_v4_upload_thread_on(void);
int coli_v4_gpu_expert_attach_queued(ColiExpertStore *store, ColiExpertView *view);
void coli_v4_gpu_expert_upload_join(void);
void coli_v4_gpu_expert_upload_settle(void);
extern double g_v4_hyb_fill_bw, g_v4_hyb_host_bw;
extern unsigned long long g_v4_hyb_gpu_n, g_v4_hyb_cpu_n;
extern unsigned long long g_v4_hyb_upload_n, g_v4_hyb_skip_n;
/* Dspark (MTP) resident-expert mirrors: a separate bounded LRU so drafting can
 * never evict the target model's learned expert mirrors. ensure() lazily
 * allocates the cache on the first V4_MTP_GPU=1 draft; attach mirrors one
 * block_rows==1 fp4 expert view into it (returns non-zero to stay on CPU). */
int coli_v4_gpu_dspark_mirrors_ensure(ColiV4Engine *engine);
int coli_v4_gpu_dspark_expert_attach(void *cache, ColiExpertView *view);
#endif

struct ColiV4Engine {
    ColiDeepSeekV4Config config;
    ColiDeepSeekV4RuntimeOptions runtime;
    ColiSafetensorsIndex *target_index;
    ColiExpertStore *experts;
    ColiV4EngineMemorySummary summary;
    struct {
        unsigned char *data;
        uint64_t bytes;
        uint64_t offset;
        int shard;
    } head_cache;
    struct {
        ColiDeepSeekV4LayerWeights layers[COLI_V4_RESIDENT_MAX_LAYERS];
        unsigned char ready[COLI_V4_RESIDENT_MAX_LAYERS];
        const ColiSafetensorsIndex *index;
        uint64_t total_bytes;
        /* COLI_VK_DENSE_HOST: the layers' droppable tensors on the Vulkan device only
         * (the plan left them out of RAM); what the device holds and what RAM gave back */
        int device_only;
        uint64_t device_bytes, dropped_bytes;
        /* the layers whose droppable tensors the device holds alone: the first
         * device_layers (a partial chain, docs/vulkan.md "A partial chain"); the others
         * keep their host copies. Set by coli_v4_dense_device_decide, lowered when a
         * layer does not reach the device. */
        int device_layers;
    } dense_resident;
    /* Optional CUDA tier (compiled in only when the engine build defines
     * COLI_V4_GPU_TIER on Windows). enabled is 1 only after the loader resolved
     * coli_cuda_dsv4.dll and dsv4_cuda_init succeeded; matvec dispatch then
     * short-circuits the dense fp8 projections through backend_cuda_dsv4.cu. */
    struct {
        int enabled;
        int device;
        int devices[16];
        int device_count;
        unsigned char layer_ready[COLI_V4_RESIDENT_MAX_LAYERS];
        long long uploaded_bytes;
        int dense_ram;      /* HIP: the dense/attention mirrors stay in RAM */
        /* Optional opaque V4GpuExpertMirrorCache* for the dspark/MTP draft
         * experts (separate bounded LRU; see dspark_mirrors_ensure). NULL
         * unless V4_MTP_GPU=1 and the tier opened successfully. */
        void *dspark_mirrors;
        void *head; /* owned packed BF16 vocabulary mirror */
        int head_tried; /* DSV4_CUDA_HEAD_LAZY: the first-use upload was attempted */
    } gpu;
    struct {
        uint16_t *markov_w1;
        uint16_t *markov_w2;
        uint64_t bytes;
        int rank;
        int block_size;
        int stage;
        int enabled;
    } dspark;
    char *owned_target_model_dir;
    int owns_experts;
    int owns_index;
    int active_sessions; /* sessions created against this engine */
};

/* Session ownership helpers shared by production session code and tests. */
void coli_v4_engine_attach_session(ColiV4Engine *engine);
void coli_v4_engine_detach_session(ColiV4Engine *engine);

#include "tok.h"
#include "kv_prefix.h"
#include "park.h"   /* the conditions a short request parks a conversation on (COLI_PARK) */

struct ColiV4Session {
    ColiV4Engine *engine;
    ColiDeepSeekV4Config config;
    ColiDeepSeekV4WindowAttentionState **attention;
    float *state;
    float *next;
    float *hidden;
    int *prompt_ids;
    int *generated;
    int max_prompt_tokens;
    int max_new_tokens_cap;
    int prompt_count;
    int generated_count;
    Tok tokenizer;
    int tokenizer_ready;
    char *text;
    int text_length;
    /* Token ids this session's attention state already holds, prompt and
     * generated alike, in the shared format colibri.c/inkling.c/kimi_k3.c use.
     * A follow-up request whose prompt starts with exactly these ids continues
     * from that position instead of re-prefilling it. */
    kv_prefix fed;
    int prefix_reused;   /* reuse length of the request in flight, for stats */
    uint64_t spec_attempts;
    uint64_t spec_drafted;
    uint64_t spec_accepted;
    int spec_disabled;
    /* Prompt-end capture for SUBMIT pin=1: the ids fed and the head scores
     * that predict the token after them. A later prompt that starts with
     * exactly these ids gets its first fresh token's predictor from here; that
     * token is the one a closed-set caller asks about (docs/systemone.md). The
     * attention state itself goes to a v4_ckpt slot; this is the part the
     * snapshot does not hold. */
    int *pin_ids;
    int pin_len;
    float *pin_scores;
    /* Scratch for the numeric channel, one hidden row and one row of head
     * scores, allocated on first use and freed with the session so the many
     * early returns of generate() leave nothing behind. */
    float *echo_hidden;
    float *echo_scores;
    /* A request started with prefill_only (a multiplexed serve, KV_SLOTS): where
     * its decoding stands, for coli_v4_sessions_step to go on from. */
    struct {
        int current, last, count, max_new, done, logprobs;
        float logit;
        double first_at;
        ColiV4SessionTokenFn on_token;
        void *user_data;
        ColiV4SessionScoresFn on_scores;
        void *scores_user_data;
    } mux;
};

/* RAM-tiered expert open used by coli_v4_engine_open (replaces ld --wrap).
 * `config` is the model geometry (== engine->config on the engine_open path);
 * it is forwarded by the backend registry so engine-less callers (the standalone
 * CLI) can use routed backends that only need geometry, not the engine. */
int coli_v4_expert_store_open_planned(
    ColiV4Engine *engine,
    const ColiDeepSeekV4Config *config,
    const ColiDeepSeekV4ExpertStoreOptions *options,
    ColiExpertStore **store,
    char *error,
    size_t error_size);

/* Internal accessors — not part of the experimental public API. */
ColiSafetensorsIndex *coli_v4_engine_target_index(ColiV4Engine *engine);
ColiExpertStore *coli_v4_engine_expert_store(ColiV4Engine *engine);

/* Head-cache aware safetensors read (engine NULL => plain coli_st_read_at). */
int coli_st_read_at_engine(ColiV4Engine *engine,
                           const ColiSafetensorsIndex *index, int shard,
                           uint64_t offset, size_t length, void *destination);

#ifdef COLI_V4_TEST_HOOKS
/*
 * Fault-injection / counters for ownership tests only.
 * Compile ownership objects with -DCOLI_V4_TEST_HOOKS; production objects omit this.
 */
extern int coli_v4_test_fail_expert_store_open;
extern int coli_v4_test_skip_expert_store_open;
extern int coli_v4_test_closed_owned_index;
extern void (*coli_v4_test_expert_read_hook)(ColiExpertKey key);
extern void (*coli_v4_test_expert_wait_hook)(ColiExpertKey key);
extern uint64_t coli_v4_test_fp4_batch_calls;
extern uint64_t coli_v4_test_expert_victim_probes;
int coli_v4_test_expert_slot_index(ColiExpertStore *store, ColiExpertKey key);
/* One layer's routing books: usage, HITS and heat per expert, the request
 * clock and the active pins (-1 past the pin ramp); returns the pin slot count
 * (-1: not the hot store). */
int coli_v4_test_expert_books(ColiExpertStore *store, int layer,
                              uint64_t *usage, unsigned char *hit,
                              unsigned char *heat, uint64_t *requests,
                              int *pins);
int coli_v4_test_expert_pinned(ColiExpertStore *store, ColiExpertKey key);
void coli_v4_test_reset_direct_io_stats(void);
uint64_t coli_v4_test_direct_reads(void);
uint64_t coli_v4_test_direct_fallbacks(void);
/* Point missing O_DIRECT twins at a dup of the buffered fd so tests can
 * exercise the direct-window path on filesystems that refuse O_DIRECT. */
int coli_v4_test_force_streaming_direct(ColiExpertStore *store);
int coli_v4_test_read_direct_window(ColiSafetensorsIndex *index, int shard,
                                    int rep, unsigned char *slab,
                                    uint64_t offset, size_t length,
                                    size_t destination_offset, size_t *shift);

ColiV4Session *coli_v4_test_session_bare_create(ColiV4Engine *engine);
void coli_v4_test_session_bare_destroy(ColiV4Session *session);
#endif /* COLI_V4_TEST_HOOKS */

#endif /* COLIBRI_DEEPSEEK_V4_INTERNAL_H */
