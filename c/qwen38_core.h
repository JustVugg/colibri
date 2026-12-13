#include "qwen36_tier.h"   /* CUDA VRAM expert tier, shared with qwen36; CPU-only builds get the inline no-op stubs */
#ifdef COLI_CUDA
#include "backend_cuda.h"   /* coli_cuda_copy_async, coli_cuda_pipe_upload/sync, coli_cuda_host_register */
#include "cuda_chain.h"     /* cc_moe_block_type: the GGUF types the tier's groups compute; the backend's block formats */
#endif
#include "vk_tier.h"       /* Vulkan routed-expert tier (COLI_VULKAN=1); builds without VK=1 get inline no-op stubs */
/* Native Qwen3.8-Flash-Next text core.
 *
 * This header is included once by qwen38.c after its tokenizer and protocol
 * helpers.  It intentionally consumes the official HF safetensors layout:
 * the multimodal wrapper's `model.language_model` namespace and the standalone
 * text model's `model` namespace are both accepted.  Vision tensors are read
 * by the vision tower only, and the MTP head's only under Q38_MTP=1
 * (q38_mtp_attach).
 */
#ifndef COLI_QWEN38_CORE_H
#define COLI_QWEN38_CORE_H
#include "kv_prefix.h"
#include "kv16.h"         /* Q38_KV=f16: K and V rounded to float16 (q38_kv16) */
#include "prompt_break.h"   /* a served prompt that a STOP or CANCEL stops between two layers */
#include "spec_draft.h"   /* prompt-lookup drafts and the gate that decides when drafting pays */
#include "spec_exact.h"   /* sampled requests: MTP drafts drawn from the head, kept by min(1, p/q) */
static double q38_rand01(void) { return (double)rand() / ((double)RAND_MAX + 1.0); }
#include "draft_vocab.h"  /* the tokens the MTP head scores for a draft (Q38_MTP_VOCAB) */
#include "expert_ffn.h"   /* the int4-g64 routed experts (experts-int4g64/ sidecar) run through its f32 kernel */
#include "spin_pool.h"     /* the decode step's small matmuls on a spinning team (MinGW libgomp: ~30-120 us a region) */
#include "fma_compat.h"   /* coli_fmaf: fmaf where the CPU fuses, else a vectorizable exact product (#2606) */
#include "int2_g32.h"     /* the int2-g32 routed experts (experts-int2g32/ sidecar) */
#include "lowbit_g16.h"   /* the int2-g16 and int3-g16 routed experts (experts-int2g16/, experts-int3g16/) */
#include "vq2_g32.h"     /* the vq2 routed experts: two-stage vector codes (experts-vq2g32/) */
#include "vq1_g64.h"     /* the vq1 routed experts: 16-dim vector codes at ~1.3 bits (experts-vq1g64/) */
#include "gguf.h"         /* SNAP = a tools/gguf_import.py directory: llama.cpp's qwen4exp GGUF, read in place */
#include "q38_trunk_cache.h" /* Q38_TRUNK_CACHE: pre-quantized int8 trunk binary cache */
#include <pthread.h>   /* q38_ehit_mark publishes the lazy HITS table under a lock */
#ifdef Q38_METAL
#include "qwen38_metal.h" /* COLI_METAL=1: the prompt's GGUF matrix products and routed experts on the Apple GPU */
/* Prompt chunks of at least this many rows go to the GPU (Q38_METAL_MIN_ROWS, default 16);
 * decode and verify rows stay on the CPU, whose kernels give them their own bits. */
static int q38m_min_rows(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_MIN_ROWS");v=e&&*e?atoi(e):16;if(v<2)v=2;}
    return v;
}
#endif
#ifdef COLI_VULKAN
#include "backend_vulkan.h" /* COLI_VULKAN=1: the int8 trunk on a Vulkan device */
static int g_vk_ready = 0;
static int g_vk_dense = 1;  /* COLI_VK_DENSE=0: the trunk stays on the CPU, the expert tier alone uses the device */
#endif

#define Q38_MAX_LAYERS 512
#define Q38_MAX_EXPERTS 1024
#define Q38_MAX_TOPK 256
#define Q38_MAX_PLE_PARTS 512
#define Q38_PREFILL_BATCH_ROWS 32
/* A speculative verify's rows: the picked token and up to five drafts (three from the
 * MTP head, five from prompt lookup). A rejection after row k restores the state the
 * verify copied after that row: one copy slot per row but the last. */
#define Q38_SPEC_ROWS 12
#define Q38_SPEC_SNAPS (Q38_SPEC_ROWS - 1)
#define Q38_PREFILL_WORKSPACE_BYTES (64u << 20)

typedef struct {
    int hidden, layers, vocab, max_positions, eos_id;
    int qwen4_moe;   /* the released family, distinct from Qwen4-Exp/Qwen3.8 */
    float eps, theta;
    int hc_count, hc_rank, hc_width;
    int q_heads, kv_heads, head_dim, rotary_dim;
    int idx_qheads, idx_kheads, idx_dim, idx_budget, idx_ratio;
    int experts, topk, inter, shared_inter, norm_topk;
    int dn_kheads, dn_vheads, dn_kdim, dn_vdim, dn_convk, dn_conv_dim;
    int ple_layer, ple_dim, ple_convk, ngram_size, heads_per_ngram;
    int ngram_heads, ngram_head_dim, ngram_parts;
    uint8_t *is_attn;
    /* MTP head: mtp_num_hidden_layers (0 = the checkpoint has none, -1 = one
     * this engine does not run) and the RoPE base of its attention (config
     * mtp.rope_theta, else the model's) */
    int mtp_layers;
    float mtp_theta;
    /* vision: 0 = checkpoint di solo testo, o torre non caricata */
    int image_token;
    int vis_depth, vis_hidden, vis_heads, vis_inter, vis_patch;
    int vis_merge, vis_temporal, vis_in_ch, vis_out_hidden, vis_num_pos;
    /* Interleaved M-RoPE (rope_parameters.mrope_section, transformers' default
     * [11, 11, 10] when the config names none): frequency j rotates by the height
     * position when j % 3 == 1 and j < 3*sec[1], by the width one when j % 3 == 2
     * and j < 3*sec[2], else by the temporal one. Text has all three equal, so it
     * only matters once a picture is in the sequence (q38_vision_attach). */
    int mrope_section[3], mrope_interleaved;
} Cfg;

typedef enum {
    Q38_WEIGHT_NONE = 0,
    Q38_WEIGHT_F32,
    Q38_WEIGHT_BF16,
    Q38_WEIGHT_FP8,
    Q38_WEIGHT_INT4G64,            /* routed experts from the experts-int4g64/ sidecar */
    Q38_WEIGHT_GGML,               /* GGUF mode: rows of ggml blocks of gq_type, as the file stores them */
    Q38_WEIGHT_INT2G32,            /* routed experts from the experts-int2g32/ sidecar: data codes, x2q group scales, scales row scales */
    Q38_WEIGHT_LOWBIT16,           /* routed experts from experts-int2g16/ or -int3g16/ (lowbit_g16.h): as INT2G32, lbits bits, 4-bit scales per 16 */
    Q38_WEIGHT_VQ2,                /* routed experts from experts-vq2g32/ (vq2_g32.h): data codes, x2q 4-bit scales per 32, scales row scales, vqb the codebooks */
    Q38_WEIGHT_VQ1,                /* routed experts from experts-vq1g64/ (vq1_g64.h): as VQ2 with 10-bit indices of 16-vectors, scales per 64, vq1b the codebooks */
    Q38_WEIGHT_MXFP4               /* routed experts from experts-mxfp4/ (AMD Quark's bytes): data e2m1 nibbles, x2q a ue8m0 exponent per 32; quant.h matmul_mxfp4 */
} Q38WeightKind;

/* GGUF mode (SNAP holds gguf.json, written by tools/gguf_import.py). llama.cpp's
 * conversion of the same checkpoint changes what the forward pass reads, and each
 * change is taken as the file stores it, measured tensor by tensor on the tiny model
 * (its F32 GGUF against its safetensors):
 *  - every RMSNorm weight but the DeltaNet's is stored as 1 + w: the loader takes the
 *    1 off (exact in f32 for a bf16 w);
 *  - A_log is stored as A = -exp(A_log) (g_q38_a_direct);
 *  - the DeltaNet's value heads are "tiled": value head h reads key head h % kheads,
 *    not h / rep (g_q38_dn_tiled), in qkv, z, a, b, the convolution, dt_bias, A and
 *    out_proj's columns alike; undoing it would mean permuting columns inside
 *    quantized blocks, which is not lossless;
 *  - the indexer's q and k projections are two tensors (rows concatenated here), the
 *    experts one 3D tensor per projection, the PLE table one tensor
 *    (per_layer_token_embd) and its hash constants metadata.
 * The MTP head is llama.cpp's nextn layer, blk.<layers>: in the model's GGUF when its
 * converter kept it there, or in a GGUF of its own (unsloth's mtp-*.gguf, named by
 * gguf.json "mtp", g_q38gg_mtp). A tensor is looked up in the model's file first, so a
 * self-contained head's own copies of token_embd and output stay unread: the head
 * drafts through the model's embedding and lm_head, as the checkpoint's does. Its
 * fc_embedding and fc_hidden are the two column halves of nextn.eh_proj, its norms
 * (enorm, hnorm, hc_head_norm) stored as 1 + w like the model's. */
static gguf_ctx g_q38gg, g_q38gg_mtp;
static int g_q38_gguf, g_q38_a_direct, g_q38_dn_tiled;
/* The vision tower's own GGUF: llama.cpp's mmproj (projector qwen3vl_merger, unsloth's
 * mmproj-*.gguf), named by gguf.json "mmproj" or Q38_MMPROJ (which also stands in for a
 * safetensors checkpoint's own tower). q38_vis_tensor reads it under llama.cpp's names. */
static gguf_ctx g_q38mm;
static int g_q38mm_open;
static int g_q38_gg_mtp_layer=-1;   /* blk.<this> is the head, once q38_mtp_attach found it */

/* int4-g64 rows: ceil(cols/2) bytes of codes and one f32 scale per 64 inputs */
static inline int64_t q38_int4_row_bytes(int cols){ return ((int64_t)cols+1)/2; }
static inline int64_t q38_int4_groups(int cols){ return ((int64_t)cols+XF_BLOCK-1)/XF_BLOCK; }

typedef struct {
    void *data;
    float *scales;                 /* block-FP8: per 128x128 block; int4-g64: per row and 64 inputs */
    int rows, cols;
    int64_t elements, scale_count;
    Q38WeightKind kind;
    unsigned owns_data:1, owns_scales:1;
    int gpu;                       /* 0 = CPU; else 1 + tier handle of an int8 copy resident in VRAM (decode, S == 1) */
    uint8_t *q4; float *q4sc;      /* Q38_TRUNK_CPU_INT4: the trunk's rows as planar int4-g64 (expert_ffn.h), one scale per 64 */
    double *act2; int64_t act_n;   /* Q38_TRUNK_STATS: sum of x^2 per input column over the rows this matrix met */
    int8_t *q8; float *q8sc;       /* the trunk's int8 rows on the CPU (default; Q38_TRUNK_CPU_INT8=0 keeps BF16): the same rows the GPU holds, met by an int8 activation in idot.h */
    int q8r16;                     /* q8 interleaved by 16 (idot.h i8r16_pack, q38_trunk_q8_interleave): CPU only, the same bits */
    void *vk; int vk_off;          /* COLI_VULKAN=1: device copy of q8, or of the BF16/F32 rows (uploaded at the first matmul), vk_off = upload failed, stays on the CPU */
    int vk_res;                    /* COLI_VULKAN=1: a resident matrix (q38_load_weight), never an expert slot that is refilled in place */
    char *vk_name;                 /* COLI_VULKAN=1: its tensor's name, to read it back from disk (q38_dho_reload) */
    int vk_fmt, vk_gone;           /* dense weights on the device only (COLI_VK_DENSE_HOST): the device copy's format, and 1 while no host copy is kept */
    int gq_type;                   /* Q38_WEIGHT_GGML: the ggml type of the rows */
    const uint8_t *x2q;            /* Q38_WEIGHT_INT2G32: u8 scale per row and 32 inputs; LOWBIT16: two 4-bit ones per byte; MXFP4: a ue8m0 exponent per row and 32 inputs (borrowed, like data) */
    int lbits;                     /* Q38_WEIGHT_LOWBIT16: 2 or 3 */
    int r16;                       /* Q38_WEIGHT_LOWBIT16 / VQ2: data holds the rows interleaved by 16 (lowbit_g16.h xl16_*, vq2_g32.h vq2r16_*), codes, scales and row scales together; x2q/scales unset */
    const Vq2Books *vqb;           /* Q38_WEIGHT_VQ2: the sidecar's codebooks (borrowed) */
    const Vq1Books *vq1b;          /* Q38_WEIGHT_VQ1: the sidecar's codebooks (borrowed) */
    void *cc;                      /* COLI_CUDA_CHAIN: the chain's own device copy of a matrix the tier did not place (qwen38_cuda_chain.h) */
    const char *src;               /* its tensor's name (the shard index owns it): to read a dropped host copy back */
    int q8_gone;                   /* COLI_CUDA_CHAIN: the card holds the int8 rows alone (q38_trunk_card_only) */
} Q38Weight;

typedef struct { float *norm; Q38Weight down, up, inject; } GatedResidual;

/* Persistent wall-clock counters.  They live on Model rather than in process
 * globals so Segment sessions and future multi-model serving cannot leak phase
 * time into one another.  Some categories intentionally overlap: architecture
 * phases (DeltaNet/QSA/PLE) contain resident matmuls, while the matmul counter
 * answers the orthogonal question "how much time is in dense kernels?". */
typedef enum {
    Q38_TM_EXPERT_READ = 0,
    Q38_TM_FP8_EXPAND,
    Q38_TM_ROUTED_EXPERT,
    Q38_TM_SHARED_EXPERT,
    Q38_TM_DENSE_MATMUL,
    Q38_TM_DELTANET,
    Q38_TM_QSA_INDEX,
    Q38_TM_QSA_ATTENTION,
    Q38_TM_PLE,
    Q38_TM_LM_HEAD,
    Q38_TM_DN_RECUR,               /* inside deltanet: conv, recurrence, gated norm (no weights) */
    Q38_TM_DN_SNAP,                /* inside deltanet: a verify's per-row state copies */
    Q38_TM_LM_DRAFT,               /* the MTP head's lm-head (its drafts), apart from lm-head */
    Q38_TM_DEV_WAIT,               /* the CUDA or Vulkan chain waiting for its device frames (not a CPU matmul) */
    Q38_TM_TIER_IO,                /* the VRAM tier from the host: qt_issue, qt_take (waits for its experts), qt_note */
    Q38_TM_COUNT
} Q38Timer;

typedef struct {
    double seconds[Q38_TM_COUNT];
    uint64_t forwards;
} Q38Timers;

typedef struct {
    GatedResidual attn_gr, mlp_gr;
    Q38Weight router, sh_g, sh_u, sh_d;
    float *sh_gate;
    Q38Weight q, k, v, o;
    float *qn, *kn;
    Q38Weight idx_qk;
    float *idx_qn, *idx_kn;
    Q38Weight dn_qkv, dn_z, dn_b, dn_a, dn_out;
    float *dn_conv;
    float *dn_dtbias, *dn_alog, *dn_norm;
    Q38Weight ple_key, ple_value;
    float *ple_norm_key, *ple_norm_query;
    float *ple_norm_conv, *ple_conv;
} Layer;

typedef struct {
    int eid;
    Q38Weight gate, up, down;
    uint64_t used;
    void *fp8_slab;
    int64_t fp8_slab_bytes;
    void *int4_slab;               /* one experts-int4g64/ record: codes, then scales */
    int64_t int4_slab_bytes;
    int8_t *t8; float *t8s;        /* GGUF mode, for the Vulkan tier: the expert as int8-g32 (fmt 13), only while the tier reads it */
} Slot;
typedef struct { Slot *slots; int *by_expert, n, cap; } LCache;

typedef struct {
    float *values;                 /* [expert][gate,up,down][block] */
    int64_t scale_count;
    int ready;                     /* 0 unknown, 1 resident, -1 incompatible */
} Q38ExpertScaleCache;

/* The routed experts as int4-g64 (q38_expert_int4_attach): where every
 * expert's record sits in the sidecar's layer files, and its geometry. */
typedef struct {
    shards S;                      /* <snap>/experts-int4g64/, one file per layer */
    int *fd;                       /* [layer] the file holding that layer's records */
    int64_t *off;                  /* [layer*experts + expert] where the record starts */
    int64_t code_bytes[3], scale_count[3];   /* gate, up, down */
    int64_t scale_off, record_bytes;
    const struct Q38Lowbit *lb;    /* NULL: experts-int4g64/; else the low-bit format of the sidecar */
    Vq2Books *vqb;                 /* lb->vq == 1: the codebooks index.json carries */
    Vq1Books *vq1b;                /* lb->vq == 2 */
    int bits;                      /* 4: experts-int4g64/; 2: experts-int2g32/, whose record holds
                                    * the u8 group scales at q_off and one f32 per row at scale_off */
    int64_t q_off, q_bytes[3];
    int mir_n;                     /* replicas holding the sidecar, the primary counted (COLI_MODEL_MIRROR) */
    int mir_cut[1+ST_MAX_MIR];     /* cumulative shares of 256 per replica, primary first */
    uint64_t mir_reads[1+ST_MAX_MIR],mir_bytes[1+ST_MAX_MIR];
} Q38Int4Experts;

typedef enum {
    Q38_EXPERT_BATCH_FALLBACK_NONE = 0,
    Q38_EXPERT_BATCH_FALLBACK_DISABLED,
    Q38_EXPERT_BATCH_FALLBACK_CACHE_CAPACITY,
    Q38_EXPERT_BATCH_FALLBACK_SCALE_BANK,
    Q38_EXPERT_BATCH_FALLBACK_DUPLICATE,
    Q38_EXPERT_BATCH_FALLBACK_LAYOUT,
} Q38ExpertBatchFallback;

/* One conversation's state for a multiplexed serve (KV_SLOTS>1, qwen38.c's
 * serve_mux): everything a forward reads and writes that belongs to one token
 * sequence. The Model holds the conversation being prefilled; the others wait
 * here, and q38_seq_swap trades the two sets of pointers. A multiplexed decode
 * step (q38_forward_rows) parks every conversation here and reads each row's
 * from its Q38Row. */
/* Q38_QSA_PK: one attention layer's pooled index keys (q38_qsa_pk_sync), block
 * b = rows b*R..b*R+R-1 of the IK rows `ik` pooled, normed and roped exactly
 * as the ranking pools them. len blocks valid, cap allocated. */
typedef struct { const float *ik; float *pk; int len, cap; } Q38PkCache;
/* The host's K and V caches (the Model's, a Q38Seq's, a park's, a segment session's): halves where q38_kv16
 * rounds them where they are made (a value rounded to float16 is a half exactly: the same values in half the
 * RAM), floats with Q38_KV=f32. Opaque, so that no row is read as floats by mistake: q38_kv_put, q38_kv_get,
 * q38_kv_row and q38_kv_at address it, in elements. The index keys (IK) stay floats. */
typedef struct Q38Kv Q38Kv;
typedef struct Q38Seq {
    Q38Kv **K, **V;
    float **IK, **DN_rec, **DN_conv;
    Q38PkCache *qsa_pk;   /* Q38_QSA_PK: c.layers+1 entries, allocated at first use; NULL = none yet */
    int kv_len;
    kv_prefix kvp;
    int64_t *ple_history;
    float *PLE_conv_state;
    int ple_history_len;
} Q38Seq;
typedef struct { Q38Seq *seq; int pos; } Q38Row;

typedef struct {
    Cfg c;
    shards S;
    char prefix[32];
    Q38Weight embed, lm_head;
    uint8_t *draft_codes; float *draft_sc;   /* Q38_DRAFT_HEAD=int4: lm_head as planar int4-g64 for the MTP drafts only */
    GatedResidual final_gr;
    Layer *L;
    LCache *cache;
    uint8_t **ehit;                    /* experts routed this turn, for HITS (dashboard Brain) */
    uint8_t *estep;                    /* experts routed since the last HITL frame (live map), layers*experts */
    Q38ExpertScaleCache *expert_scales;
    Q38Int4Experts *x4;                /* routed experts from experts-int4g64/, NULL = the snapshot's own */
    uint64_t clock, hits, miss;
    uint64_t expert_weight_reads, expert_scale_reads, expert_pair_reads;
    uint64_t expert_prefetch_ranges, expert_parallel_batches;
    uint64_t ple_rows_wanted, ple_reads;   /* PLE rows asked for, and the reads that brought them (q38_ple_rows) */
    uint64_t expert_scale_bytes;
    float **DN_rec, **DN_conv;
    /* Q38_DN_GPU=1 (qt_dn_gpu_*): the host arrays above stay canonical; per
     * layer, dn_dev_fresh says the card holds the host's state, dn_host_stale
     * says the card advanced past the host copy (pull before any CPU use). */
    uint8_t *dn_dev_fresh, *dn_host_stale; int dn_dev;
    Q38Kv **K, **V;                    /* halves or floats (Q38Kv, q38_kv16) */
    float **IK;
    Q38PkCache *qsa_pk;   /* Q38_QSA_PK: the pooled index keys of IK, c.layers+1 entries (q38_qsa_pk_sync) */
    int kv_len, kv_cap, max_t;
    kv_prefix kvp; /* token identity of the live attention rows, not a snapshot */
    st_tensor *ple_parts[Q38_MAX_PLE_PARTS];
    char ple_part_names[Q38_MAX_PLE_PARTS][320];
    int64_t ple_part_start[Q38_MAX_PLE_PARTS + 1];
    const gguf_tensor *ple_gg;      /* GGUF mode: per_layer_token_embd, the whole table */
    int ple_part_count;
    float ple_weight_scale;
    int64_t ple_multipliers[3], ple_head_vocab[64], ple_head_offset[64];
    int64_t *ple_history;
    float *PLE_conv_state;
    int ple_history_len;
    int range_begin, range_end;
    int native_fp8, native_bf16, expert_prefetch, expert_parallel_reads;
    Q38ExpertBatchFallback expert_batch_fallback;
    int prefill_batch;
    uint64_t resident_weight_bytes;
    int trunk_table_built;         /* q38_trunk_offer_all ran for this load (the table is process-wide, the model is not) */
    double dense_load_s;
    /* vision. `vis_map` mappa la posizione ASSOLUTA nella sequenza alla riga di
     * `vis_rows`, oppure -1. Assoluta e non relativa al chunk: il prefill arriva
     * a pezzi, e un indice relativo darebbe l'immagine sbagliata al secondo
     * pezzo senza che niente protesti. */
    /* PLE prefetto: le righe gia' lette per il chunk in corso, o NULL. */
    float *ple_pref; int ple_pref_rows;
    int *greedy_out, greedy_done;  /* a greedy verify's or step's argmax per logit row, the CUDA chain's (q38cc_greedy_ok): no logits then */
    int card_want, card_done;      /* Q38_GPU_SAMPLE: nucleus candidates on the card (q38cc_sample_ok): no logits down */
    float card_temp, card_topp;
    float pen_pres, pen_rep;       /* Q38_PRESENCE_PENALTY / Q38_REPEAT_PENALTY for current turn */
    int pen_win, pen_n, pen_ring_pos, pen_ring_len;
    int *pen_ring, *pen_ids;       /* recent generated tokens + deduplicated unique token IDs */
    uint32_t *pen_seen; uint32_t pen_stamp;
    Q38Vision vis;
    int vis_ready;
    float *vis_rows;
    int *vis_map, vis_map_len, vis_rows_n;
    /* a picture's 3D rope positions (q38_vision_attach): mpos[3p..3p+2] the
     * (temporal, height, width) of absolute position p < mpos_len; past it every
     * axis is p + rope_delta. NULL: positions are 1D (every text-only request). */
    int *mpos, mpos_len, rope_delta;
    Q38Timers timers;
    /* The MTP head (q38_mtp_attach, Q38_MTP=1). Its decoder layer is layer
     * index c.layers wherever an index names storage: L[], cache[],
     * expert_scales[], K/V/IK[] and the route-trace row. mtp_len counts the
     * head's KV rows that hold a verified pair (the streams at position p
     * with the token at p+1); mtp_pend keeps the streams of the rows after
     * them whose next token has not reached the head yet (one, or the rows of
     * a verify that stood: up to Q38_SPEC_ROWS, every one but the last with
     * its next token in mtp_pend_tok). */
    int mtp, mtp_wiring;
    int mtp_drafts;                   /* drafts per verify when Q38_MTP_DRAFTS is unset */
    int mtp_pstep;                    /* the verify's depth from the drafts' probabilities when Q38_MTP_PSTEP is unset */
    size_t mtp_expert_bytes;          /* one routed expert of the head, gate, up and down (0 when fused) */
    char mtp_prefix[32];
    float *mtp_norm_emb, *mtp_norm_hid;
    Q38Weight mtp_fc_emb, mtp_fc_hid;
    GatedResidual mtp_mixer;
    int mtp_len, mtp_pend_n, mtp_pend_tok[Q38_SPEC_ROWS];
    float *mtp_pend;                  /* Q38_SPEC_ROWS rows of hc_width */
    DraftVocab *draft_vocab;          /* the tokens the head scores for a draft; NULL = the whole vocabulary */
    float mtp_p;                      /* the last draft's probability under the head (q38_draft_p) */
    /* A verify forward copies the DeltaNet and PLE state as it stands after
     * each of its first snap_rows rows, row r into slot r (0 = no copy), so a
     * draft rejected after row r+1 rolls back by swapping slot r in instead
     * of running the forward again. snap_slots: the slots allocated
     * (q38_spec_alloc). */
    int snap_rows, snap_slots;
    float **snap_rec[Q38_SPEC_SNAPS], **snap_conv[Q38_SPEC_SNAPS], *snap_ple[Q38_SPEC_SNAPS];
    int64_t snap_ple_history[Q38_SPEC_SNAPS][2];
    int snap_ple_history_len[Q38_SPEC_SNAPS];
    /* A multiplexed decode step (q38_forward_rows): row s is the token at
     * mux_rows[s].pos of mux_rows[s].seq, so the attention, DeltaNet and PLE
     * read and write that conversation's state; NULL in every other forward. */
    const Q38Row *mux_rows;
#ifdef COLI_VULKAN
    void *vkchain;                 /* the dense chain's device state (qwen38_chain.h), NULL until it runs */
    void *vkchain2;                /* its layers on COLI_VK_DEV2's device, after the primary's (qwen38_chain.h) */
#endif
#ifdef COLI_CUDA
    void *cchain;                  /* the CUDA dense chain's device state (qwen38_cuda_chain.h), NULL until it runs */
#endif
    struct Q38GroupedScratch *grp_scr;   /* reusable scratch for q38_moe_decode_grouped */
} Model;

/* Layer rows of storage: the c.layers decoder layers, plus the MTP head's at
 * index c.layers once it is attached. model_init_range sizes L[], cache[]
 * and expert_scales[] for that extra row up front; a loop over the rows
 * stops here so a model without the head never touches it. */
static inline int q38_layer_rows(const Model *m){ return m->c.layers+(m->mtp?1:0); }

static float *g_last_logit;
static int g_capture_last_logit;
/* Set for the length of an MTP verify forward (q38_spec_step): its rows must
 * get the bits a decode step gives them, see q38_weight_matmul and q38_moe. */
static int g_q38_rowwise;

static double now_s(void) { return compat_now_s(); }
/* COLI_PF_TRACE=1: a served prompt's pieces on stderr, in ms from the request's start (q38_pf_mark(NULL) sets it) */
static double g_q38_pf_t0;
static void q38_pf_mark(const char *what, int a, int b) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_PF_TRACE"); on = e && *e == '1'; }
    if (!on) return;
    if (!what) { g_q38_pf_t0 = now_s(); return; }
    fprintf(stderr, "[pf] %8.1f ms  %s %d %d\n", (now_s() - g_q38_pf_t0) * 1e3, what, a, b);
}

/* Q38_PF_PROF=1: where a prompt's wall time goes, a line per piece on stderr */
static int q38_pfprof(void) { static int on = -1; if (on < 0) { const char *e = getenv("Q38_PF_PROF"); on = e && *e == '1'; } return on; }
#define Q38_PFP(...) do { if (q38_pfprof()) { fprintf(stderr, "[pfprof] " __VA_ARGS__); } } while (0)

static inline void q38_tm_add(Model *m,Q38Timer timer,double started) {
    m->timers.seconds[timer] += now_s() - started;
}

static Q38Timers q38_tm_delta(const Q38Timers *after,const Q38Timers *before) {
    Q38Timers delta={0};
    for(int i=0;i<Q38_TM_COUNT;i++)
        delta.seconds[i]=after->seconds[i]-before->seconds[i];
    delta.forwards=after->forwards-before->forwards;
    return delta;
}

static double rss_gb(void) { return compat_rss_gb(); }

static inline float *falloc(int64_t n) { return coli_falloc(n); }

/* K and V in float16 (kv16.h): the CPU's rows, the CUDA and Vulkan chains' (CC_EW_F16,
 * VKC_EW_F16) all hold the same rounded values. When q38_kv16() is active, the host's K and V
 * banks store float16 (uint16_t, 2 bytes an element: half the K/V host RAM and half the CPU
 * attention reads) and the CUDA chain's mirrors store halves when the backend supports it.
 * Q38_KV=f32 keeps float32, f16 uses float16; unset, a served model uses float16 and an argv
 * run (its .json references are float32) uses float32. The index keys stay float32: they
 * choose the positions. */
static int g_q38_kv16=-1;
static inline int q38_kv16(void){
    if(g_q38_kv16<0){
        const char *e=getenv("Q38_KV"),*s=getenv("SERVE");
        g_q38_kv16=e&&*e?strcmp(e,"f32")!=0:(s&&s[0]=='1');
    }
    return g_q38_kv16;
}
/* the host's K/V caches (Q38Kv): a half an element where q38_kv16 rounds, a float otherwise */
static inline size_t q38_kv_es(void){return q38_kv16()?sizeof(uint16_t):sizeof(float);}
static inline Q38Kv *q38_kv_alloc(size_t n){return n>SIZE_MAX/sizeof(float)?NULL:(Q38Kv*)malloc(n*q38_kv_es());}
static inline void *q38_kv_at(Q38Kv *b,size_t i){return (char*)b+i*q38_kv_es();}
static inline const void *q38_kv_cat(const Q38Kv *b,size_t i){return (const char*)b+i*q38_kv_es();}
/* n floats in at element i: rounded to halves where the cache holds them (exact: they are float16's already) */
static inline void q38_kv_put(Q38Kv *b,size_t i,const float *src,size_t n){
    if(q38_kv16())kv16_pack((uint16_t*)b+i,src,(int64_t)n);else memcpy((float*)b+i,src,n*sizeof(float));
}
static inline void q38_kv_get(float *dst,const Q38Kv *b,size_t i,size_t n){
    if(q38_kv16())kv16_unpack(dst,(const uint16_t*)b+i,(int64_t)n);else memcpy(dst,(const float*)b+i,n*sizeof(float));
}
/* n elements at i as floats: in place for a cache of floats, else widened into tmp (n floats) */
static inline const float *q38_kv_row(const Q38Kv *b,size_t i,size_t n,float *tmp){
    if(!q38_kv16())return (const float*)b+i;
    kv16_unpack(tmp,(const uint16_t*)b+i,(int64_t)n);
    return tmp;
}

/* The small F32 and BF16 matrices the int8 trunk leaves (the hyper-connection inject and
 * DeltaNet gate projections, a few thousand multiply-adds a token each): under Q38_MM_INLINE
 * multiply-adds on the caller (a dispatch costs more than the work), larger ones on the
 * spinning team. Every row keeps its arithmetic: the same bits. */
#define Q38_MM_INLINE (1<<17)
typedef struct { float *y; const float *x; const void *W; int S,I,O; } Q38FMM;
static void q38_fmm(SpFn fn, float *y, const float *x, const void *W, int S, int I, int O) {
    Q38FMM mm = {y, x, W, S, I, O};
    if ((int64_t)S * I * O < Q38_MM_INLINE) fn(&mm, 0, O); else sp_for(O, fn, &mm);
}
static void q38_f32_rows(void *ctx, int lo, int hi) {
    const Q38FMM *mm = (const Q38FMM*)ctx; const int S = mm->S, I = mm->I, O = mm->O;
    for (int o = lo; o < hi; o++) {
        const float *w = (const float*)mm->W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = mm->x + (int64_t)s * I;
            float a = 0.f;
            for (int i = 0; i < I; i++) a += xs[i] * w[i];
            mm->y[(int64_t)s * O + o] = a;
        }
    }
}
/* W is row-major [O,I], y=x@W^T. */
static void q38_matmul(float *y, const float *x, const float *W, int S, int I, int O) {
    q38_fmm(q38_f32_rows, y, x, W, S, I, O);
}

static void q38_weight_free(Q38Weight *weight) {
    if(!weight)return;
#ifdef Q38_METAL
    if(weight->owns_data&&weight->data)q38m_forget(weight->data);
#endif
    if(weight->owns_data)free(weight->data);
    if(weight->owns_scales)free(weight->scales);
    free(weight->q8); free(weight->q8sc);
    free(weight->q4); free(weight->q4sc); free(weight->act2);
#ifdef COLI_VULKAN
    if(weight->vk)coli_vk_tensor_free((ColiVkTensor*)weight->vk);
    free(weight->vk_name);
#endif
    memset(weight,0,sizeof(*weight));
}

static void q38_weight_reserve(Q38Weight *weight,Q38WeightKind kind,int rows,int cols) {
    if(rows<=0||cols<=0||(int64_t)rows>INT64_MAX/cols){
        fprintf(stderr,"invalid weight geometry [%d,%d]\n",rows,cols);exit(1);
    }
    int64_t elements=(int64_t)rows*cols;
    int64_t scales=kind==Q38_WEIGHT_FP8?fp8_nblk(rows)*fp8_nblk(cols):0;
    if(weight->kind==kind&&weight->rows==rows&&weight->cols==cols&&
       weight->owns_data&&weight->data&&
       (!scales||(weight->owns_scales&&weight->scales)))return;
    q38_weight_free(weight);
    size_t element_size=kind==Q38_WEIGHT_F32?sizeof(float):
                        kind==Q38_WEIGHT_BF16?sizeof(uint16_t):
                        kind==Q38_WEIGHT_FP8?sizeof(uint8_t):0;
    if(!element_size||(uint64_t)elements>SIZE_MAX/element_size||
       (scales&&(uint64_t)scales>SIZE_MAX/sizeof(float))){
        fprintf(stderr,"unsupported or oversized weight geometry [%d,%d] kind=%d\n",
                rows,cols,(int)kind);exit(1);
    }
    weight->data=malloc((size_t)elements*element_size);
    if(scales)weight->scales=(float*)malloc((size_t)scales*sizeof(float));
    if(!weight->data||(scales&&!weight->scales)){
        fprintf(stderr,"OOM allocating weight [%d,%d] kind=%d\n",rows,cols,(int)kind);exit(1);
    }
    weight->rows=rows;weight->cols=cols;weight->elements=elements;
    weight->scale_count=scales;weight->kind=kind;
    weight->owns_data=1;weight->owns_scales=scales?1u:0u;
}

static uint64_t q38_weight_bytes(const Q38Weight *weight) {
    if(weight->kind==Q38_WEIGHT_GGML)
        return (uint64_t)weight->rows*(uint64_t)gq_row_bytes(weight->gq_type,weight->cols);
    if(weight->kind==Q38_WEIGHT_INT4G64)
        return (uint64_t)weight->rows*(uint64_t)q38_int4_row_bytes(weight->cols)+
               (uint64_t)weight->scale_count*sizeof(float);
    if(weight->kind==Q38_WEIGHT_INT2G32)
        return (uint64_t)weight->rows*(x2_code_bytes(weight->cols)+(uint64_t)x2_groups(weight->cols)+sizeof(float));
    if(weight->kind==Q38_WEIGHT_LOWBIT16)
        return (uint64_t)weight->rows*(xl_code_bytes(weight->lbits,weight->cols)+xl_scale_bytes(weight->cols)+sizeof(float));
    if(weight->kind==Q38_WEIGHT_VQ2)
        return (uint64_t)weight->rows*(vq2_code_bytes(weight->cols)+vq2_scale_bytes(weight->cols)+sizeof(float));
    if(weight->kind==Q38_WEIGHT_VQ1)
        return (uint64_t)weight->rows*(vq1_code_bytes(weight->cols)+vq1_scale_bytes(weight->cols)+sizeof(float));
    if(weight->kind==Q38_WEIGHT_MXFP4)
        return (uint64_t)weight->rows*((uint64_t)(weight->cols+1)/2+(uint64_t)(weight->cols+31)/32);
    uint64_t element_size=weight->kind==Q38_WEIGHT_F32?sizeof(float):
                          weight->kind==Q38_WEIGHT_BF16?sizeof(uint16_t):
                          weight->kind==Q38_WEIGHT_FP8?sizeof(uint8_t):0;
    return (uint64_t)weight->elements*element_size+
           (uint64_t)weight->scale_count*sizeof(float);
}

/* Native BF16 storage with FP32 activations and accumulation.  This deliberately
 * does not round activations to BF16 or use BF16 dot-product instructions: it is
 * the storage-equivalent form of the existing st_read_f32 reference. */
/* BF16 rows (the small trunk matrices kept in BF16: DeltaNet's gates, the PLE
 * projections, the MTP head's): eight lanes a row, lane l summing elements l, l+8, ...
 * with fma in order, then the lanes added as xf_hsum8; a row's weights widened to f32
 * once for up to four activation rows. Each row's result is the same whatever S is.
 * The scalar loop this replaces summed one element at a time on one lane. */
#if defined(__AVX2__)&&defined(__FMA__)
static inline __attribute__((always_inline)) void q38_bf16_rows(float *y,int ys,const uint16_t *w,const float *x,int I,const int S) {
    __m256 acc[4];
    for(int s=0;s<S;s++)acc[s]=_mm256_setzero_ps();
    int i=0;
    for(;i+8<=I;i+=8){
        const __m256 wf=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w+i))),16));
        for(int s=0;s<S;s++)acc[s]=_mm256_fmadd_ps(wf,_mm256_loadu_ps(x+(int64_t)s*I+i),acc[s]);
    }
    for(int s=0;s<S;s++){
        float a=xf_hsum8(acc[s]);
        for(int k=i;k<I;k++)a=coli_fmaf(x[(int64_t)s*I+k],bf16_to_f32(w[k]),a);
        y[(int64_t)s*ys]=a;
    }
}
#endif
static void q38_bf16_mm_rows(void *ctx,int lo,int hi) {
    const Q38FMM *mm=(const Q38FMM*)ctx; float *y=mm->y; const float *x=mm->x; const uint16_t *W=(const uint16_t*)mm->W;
    const int S=mm->S,I=mm->I,O=mm->O;
    for(int o=lo;o<hi;o++){
        const uint16_t *w=W+(int64_t)o*I;
#if defined(__AVX2__)&&defined(__FMA__)
        for(int s0=0;s0<S;s0+=4){
            const int n=S-s0<4?S-s0:4;float *yo=y+(int64_t)s0*O+o;const float *xs=x+(int64_t)s0*I;
            switch(n){
            case 1:q38_bf16_rows(yo,O,w,xs,I,1);break;
            case 2:q38_bf16_rows(yo,O,w,xs,I,2);break;
            case 3:q38_bf16_rows(yo,O,w,xs,I,3);break;
            default:q38_bf16_rows(yo,O,w,xs,I,4);break;
            }
        }
#else
        for(int s=0;s<S;s++){
            const float *xs=x+(int64_t)s*I;float a=0.f;
            for(int i=0;i<I;i++)a+=xs[i]*bf16_to_f32(w[i]);
            y[(int64_t)s*O+o]=a;
        }
#endif
    }
}
static void q38_matmul_bf16(float *y,const float *x,const uint16_t *W,
                            int S,int I,int O) {
    q38_fmm(q38_bf16_mm_rows,y,x,W,S,I,O);
}

/* The routed experts as the checkpoint ships them: e4m3 bytes with one f32
 * scale per 128x128 block. quant.h's matmul_fp8 decodes every byte through a
 * 256-entry table, one gather per weight; this kernel decodes eight bytes at a
 * time in registers (quant.h e4m3_decode8: a shift and one multiply, NaNs
 * kept) and multiplies them with FMA. The block scale still applies once per
 * block and the blocks still add in double, so the result differs from the
 * scalar kernel only by the float summation order inside a block. For a
 * batch of rows (prefill) the block is decoded once and held while every row
 * runs through it: the matrix streams past once, not once per row.
 * Q38_FP8_KERNEL=scalar restores the table kernel (bisecting a difference). */
static int q38_fp8_vector_on(void) {
    static int v=-1;
    if(v<0){ const char *e=getenv("Q38_FP8_KERNEL"); v=!(e&&!strcmp(e,"scalar")); }
    return v;
}
/* a matmul's arguments for its row-range kernel on the spinning team (sp_for) */
typedef struct { float *y; const float *x; const uint8_t *q8; const float *bscale; int S,I,O; const float **xr; const uint8_t *e8; } Q38MM;
#ifdef __AVX2__
#define Q38_FP8_ROWS 8
/* Sixteen e4m3 bytes through F16C (x86-64-v3): ((b<<8)&0x8000)|((b<<7)&0x3F80) is the
 * float16 whose value is the e4m3 value times 2^-8, subnormals included (both formats'
 * subnormals are the same fractions of their smallest normal), and vcvtph2ps widens it
 * in hardware; the exact multiply by 2^8 gives e4m3_decode8's floats. Half its integer
 * work per weight, and no f32 subnormal into a multiply (e4m3_decode8's 2^120 scaling of a
 * subnormal byte is a microcode assist on Intel cores). The NaN bytes (0x7F/0xFF) would
 * come out finite: a block holding one takes e4m3_decode8 (q38_fp8_nan_free). */
static inline void q38_e4m3_f16c16(const uint8_t *p,__m256 *lo,__m256 *hi) {
#ifndef __F16C__
    *lo=e4m3_decode8(p); *hi=e4m3_decode8(p+8);   /* an AVX2 build without -mf16c: the same floats */
#else
    __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
    __m256i h=_mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(b,8),_mm256_set1_epi16((short)0x8000)),
                              _mm256_and_si256(_mm256_slli_epi16(b,7),_mm256_set1_epi16(0x3F80)));
    *lo=_mm256_mul_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(h)),_mm256_set1_ps(256.f));
    *hi=_mm256_mul_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(h,1)),_mm256_set1_ps(256.f));
#endif
}
/* 1: none of the n bytes is an e4m3 NaN */
static inline int q38_fp8_nan_free(const uint8_t *w,int n) {
    __m256i any=_mm256_setzero_si256(); int i=0;
    for(;i+32<=n;i+=32){
        __m256i v=_mm256_and_si256(_mm256_loadu_si256((const __m256i*)(w+i)),_mm256_set1_epi8(0x7F));
        any=_mm256_or_si256(any,_mm256_cmpeq_epi8(v,_mm256_set1_epi8(0x7F)));
    }
    int ok=_mm256_testz_si256(any,any);
    for(;i<n;i++)ok&=(w[i]&0x7F)!=0x7F;
    return ok;
}
static void q38_fp8_vec_rows(void *ctx,int lo,int hi) {
    const Q38MM *mm=(const Q38MM*)ctx; float *y=mm->y; const float *x=mm->x; const uint8_t *q8=mm->q8;
    const float *bscale=mm->bscale; int S=mm->S,I=mm->I,O=mm->O;
    int64_t nblkI=fp8_nblk(I);
    for(int o=lo;o<hi;o++){
        const uint8_t *w=q8+(int64_t)o*I;
        const float *scl=bscale+((int64_t)o/FP8_BLOCK)*nblkI;
        if(S==1){
            /* decode: the weight bytes are the traffic, so decode and multiply in one pass */
            double a=0;
            for(int64_t bi=0;bi*FP8_BLOCK<I;bi++){
                int base=(int)(bi*FP8_BLOCK),blen=I-base<FP8_BLOCK?I-base:FP8_BLOCK,i=0;
                __m256 acc=_mm256_setzero_ps();
                if(q38_fp8_nan_free(w+base,blen))for(;i+16<=blen;i+=16){   /* the same products into acc in the same order */
                    __m256 w0,w1; q38_e4m3_f16c16(w+base+i,&w0,&w1);
                    acc=_mm256_fmadd_ps(w0,_mm256_loadu_ps(x+base+i),acc);
                    acc=_mm256_fmadd_ps(w1,_mm256_loadu_ps(x+base+i+8),acc);
                }
                for(;i+8<=blen;i+=8)
                    acc=_mm256_fmadd_ps(e4m3_decode8(w+base+i),_mm256_loadu_ps(x+base+i),acc);
                float part=hsum256(acc);
                for(;i<blen;i++)part=fmaf(e4m3_decode(w[base+i]),x[base+i],part);   /* fmaf as below: gcc must not contract one tail and not the other */
                a+=(double)part*scl[bi];
            }
            y[o]=(float)a; continue;
        }
        for(int s0=0;s0<S;s0+=Q38_FP8_ROWS){
            int ns=S-s0<Q38_FP8_ROWS?S-s0:Q38_FP8_ROWS; double a[Q38_FP8_ROWS]={0};
            for(int64_t bi=0;bi*FP8_BLOCK<I;bi++){
                int base=(int)(bi*FP8_BLOCK),blen=I-base<FP8_BLOCK?I-base:FP8_BLOCK,i=0;
                float wf[FP8_BLOCK];
                if(q38_fp8_nan_free(w+base,blen))for(;i+16<=blen;i+=16){
                    __m256 w0,w1; q38_e4m3_f16c16(w+base+i,&w0,&w1);
                    _mm256_storeu_ps(wf+i,w0); _mm256_storeu_ps(wf+i+8,w1);
                }
                for(;i+8<=blen;i+=8)_mm256_storeu_ps(wf+i,e4m3_decode8(w+base+i));
                for(;i<blen;i++)wf[i]=e4m3_decode(w[base+i]);
                float sc=scl[bi];
                for(int r=0;r<ns;r++){
                    const float *xs=x+(int64_t)(s0+r)*I+base; int k=0;
                    __m256 acc=_mm256_setzero_ps();
                    for(;k+8<=blen;k+=8)
                        acc=_mm256_fmadd_ps(_mm256_loadu_ps(wf+k),_mm256_loadu_ps(xs+k),acc);
                    float part=hsum256(acc);
                    for(;k<blen;k++)part=fmaf(wf[k],xs[k],part);
                    a[r]+=(double)part*sc;
                }
            }
            for(int r=0;r<ns;r++)y[(int64_t)(s0+r)*O+o]=(float)a[r];
        }
    }
}
static void q38_matmul_fp8_vec(float *y,const float *x,const uint8_t *q8,
                               const float *bscale,int S,int I,int O) {
    Q38MM mm={y,x,q8,bscale,S,I,O,NULL,NULL}; sp_for(O,q38_fp8_vec_rows,&mm);
}
#endif
/* The same kernel 16 bytes at a time on AVX-512 (Zen 4/5, Intel server cores), picked at run
 * time so the x86-64-v3 build keeps its baseline: the bytes decode to the same floats, a
 * block's partial sum runs over 16 lanes in two accumulators instead of 8 in one (only the
 * float summation order inside a block differs from the AVX2 kernel; the blocks still add in
 * double), and decode and the batch path sum a block the same way, so a row has the same
 * bits whatever S is. Q38_FP8_KERNEL=avx2 keeps the AVX2 kernel; COLI_ISA caps it too. */
static int q38_isa_cap(void);
#if defined(__AVX2__) && defined(__GNUC__) && !defined(_MSC_VER)
#define Q38_FP8_512 1
#define Q38_T512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
Q38_T512 static inline __m512 q38_e4m3_decode16(const uint8_t *p) {
    __m512i b=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p));
    __m512i low=_mm512_and_si512(b,_mm512_set1_epi32(0x7F));
    __m512i bits=_mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(b,_mm512_set1_epi32(0x80)),24),
                                 _mm512_slli_epi32(low,20));
    __m512 v=_mm512_mul_ps(_mm512_castsi512_ps(bits),_mm512_set1_ps(0x1p120f));
    return _mm512_mask_blend_ps(_mm512_cmpeq_epi32_mask(low,_mm512_set1_epi32(0x7F)),v,_mm512_set1_ps(NAN));
}
/* q38_e4m3_f16c16's float16 trick, sixteen lanes in one register (a NaN-free block only) */
Q38_T512 static inline __m512 q38_e4m3_f16c512(const uint8_t *p) {
    __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
    __m256i h=_mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(b,8),_mm256_set1_epi16((short)0x8000)),
                              _mm256_and_si256(_mm256_slli_epi16(b,7),_mm256_set1_epi16(0x3F80)));
    return _mm512_mul_ps(_mm512_cvtph_ps(h),_mm512_set1_ps(256.f));
}
Q38_T512 static float q38_fp8_part512(const uint8_t *w,const float *x,int blen) {
    __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps();
    int i=0;
    if(q38_fp8_nan_free(w,blen))for(;i+32<=blen;i+=32){
        a0=_mm512_fmadd_ps(q38_e4m3_f16c512(w+i),_mm512_loadu_ps(x+i),a0);
        a1=_mm512_fmadd_ps(q38_e4m3_f16c512(w+i+16),_mm512_loadu_ps(x+i+16),a1);
    }
    for(;i+32<=blen;i+=32){
        a0=_mm512_fmadd_ps(q38_e4m3_decode16(w+i),_mm512_loadu_ps(x+i),a0);
        a1=_mm512_fmadd_ps(q38_e4m3_decode16(w+i+16),_mm512_loadu_ps(x+i+16),a1);
    }
    for(;i+16<=blen;i+=16)a0=_mm512_fmadd_ps(q38_e4m3_decode16(w+i),_mm512_loadu_ps(x+i),a0);
    float part=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
    for(;i<blen;i++)part=fmaf(e4m3_decode(w[i]),x[i],part);
    return part;
}
/* q38_fp8_part512 over a block already decoded (the batch path): the same accumulators and the
 * same order, so a row gets the same bits whatever S is (an MTP verify replays decode steps) */
Q38_T512 static float q38_fp8_partf512(const float *wf,const float *x,int blen) {
    __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps();
    int i=0;
    for(;i+32<=blen;i+=32){
        a0=_mm512_fmadd_ps(_mm512_loadu_ps(wf+i),_mm512_loadu_ps(x+i),a0);
        a1=_mm512_fmadd_ps(_mm512_loadu_ps(wf+i+16),_mm512_loadu_ps(x+i+16),a1);
    }
    for(;i+16<=blen;i+=16)a0=_mm512_fmadd_ps(_mm512_loadu_ps(wf+i),_mm512_loadu_ps(x+i),a0);
    float part=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
    for(;i<blen;i++)part=fmaf(wf[i],x[i],part);
    return part;
}
Q38_T512 static void q38_fp8_512_rows(void *ctx,int lo,int hi) {
    const Q38MM *mm=(const Q38MM*)ctx; float *y=mm->y; const float *x=mm->x; const uint8_t *q8=mm->q8;
    const float *bscale=mm->bscale; int S=mm->S,I=mm->I,O=mm->O;
    int64_t nblkI=fp8_nblk(I);
    for(int o=lo;o<hi;o++){
        const uint8_t *w=q8+(int64_t)o*I;
        const float *scl=bscale+((int64_t)o/FP8_BLOCK)*nblkI;
        if(S==1){
            double a=0;
            for(int64_t bi=0;bi*FP8_BLOCK<I;bi++){
                int base=(int)(bi*FP8_BLOCK),blen=I-base<FP8_BLOCK?I-base:FP8_BLOCK;
                a+=(double)q38_fp8_part512(w+base,x+base,blen)*scl[bi];
            }
            y[o]=(float)a; continue;
        }
        for(int s0=0;s0<S;s0+=Q38_FP8_ROWS){
            int ns=S-s0<Q38_FP8_ROWS?S-s0:Q38_FP8_ROWS; double a[Q38_FP8_ROWS]={0};
            for(int64_t bi=0;bi*FP8_BLOCK<I;bi++){
                int base=(int)(bi*FP8_BLOCK),blen=I-base<FP8_BLOCK?I-base:FP8_BLOCK,i=0;
                float wf[FP8_BLOCK];
                if(q38_fp8_nan_free(w+base,blen))for(;i+16<=blen;i+=16)_mm512_storeu_ps(wf+i,q38_e4m3_f16c512(w+base+i));
                for(;i+16<=blen;i+=16)_mm512_storeu_ps(wf+i,q38_e4m3_decode16(w+base+i));
                for(;i<blen;i++)wf[i]=e4m3_decode(w[base+i]);
                float sc=scl[bi];
                for(int r=0;r<ns;r++)a[r]+=(double)q38_fp8_partf512(wf,x+(int64_t)(s0+r)*I+base,blen)*sc;
            }
            for(int r=0;r<ns;r++)y[(int64_t)(s0+r)*O+o]=(float)a[r];
        }
    }
}
static void q38_matmul_fp8_512(float *y,const float *x,const uint8_t *q8,
                               const float *bscale,int S,int I,int O) {
    Q38MM mm={y,x,q8,bscale,S,I,O,NULL,NULL}; sp_for(O,q38_fp8_512_rows,&mm);
}
/* 1: AVX-512 usable (cpuid and the OS's ZMM state, which __builtin_cpu_supports checks), not
 * turned off by Q38_FP8_KERNEL=avx2|scalar, and COLI_ISA allows it */
static int q38_fp8_512_on(void) {
    static int v=-1;
    if(v<0){
        const char *e=getenv("Q38_FP8_KERNEL");
        __builtin_cpu_init();
        v=!(e&&(!strcmp(e,"avx2")||!strcmp(e,"scalar")))&&__builtin_cpu_supports("avx512f")&&
          __builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("avx512dq")&&
          q38_isa_cap()>=3;
    }
    return v;
}
#endif
static void q38_matmul_fp8(float *y,const float *x,const uint8_t *q8,const float *bscale,
                           int S,int I,int O) {
#ifdef Q38_FP8_512
    if(q38_fp8_512_on()){ q38_matmul_fp8_512(y,x,q8,bscale,S,I,O); return; }
#endif
#ifdef __AVX2__
    if(q38_fp8_vector_on()){ q38_matmul_fp8_vec(y,x,q8,bscale,S,I,O); return; }
#endif
    matmul_fp8(y,x,q8,bscale,S,I,O);
}

/* The int4-g64 routed experts (q38_expert_int4_attach) through expert_ffn.h's
 * f32 kernel: every code is exact in f32, one fma per element and one per
 * block for its scale, and the activations stay f32 as on the FP8 path. A row
 * is planar blocks of 64; a width that is not a multiple of 64 (only the tiny
 * fixtures) keeps its tail in pairs and finishes with the last group's scale.
 * Each output row is computed the same way whatever S is, so decode and the
 * prefill batch give the same bits. */
static void q38_int4g64_rows(void *ctx,int lo,int hi) {
    const Q38MM *mm=(const Q38MM*)ctx; float *y=mm->y; const uint8_t *codes=mm->q8;
    const float *scales=mm->bscale; const float **xs_rows=mm->xr; int S=mm->S,I=mm->I,O=mm->O;
    int64_t row_bytes=q38_int4_row_bytes(I),groups=q38_int4_groups(I);
    int body=I/XF_BLOCK*XF_BLOCK;
    for(int o=lo;o<hi;o++){
        const uint8_t *w=codes+(int64_t)o*row_bytes;
        const float *sc=scales+(int64_t)o*groups;
        /* every row at once: the nibbles widened once, each row's bits xf_dot_f32's */
        if(body)xf_dot_f32_rows(y+o,O,w,sc,xs_rows,body,S);
        else for(int s=0;s<S;s++)y[(int64_t)s*O+o]=0.f;
        if(body<I)for(int s=0;s<S;s++){
            const float *xs=xs_rows[s];
            float tail=0.f;
            for(int i=body;i<I;i++)
                tail+=(float)((int)((w[i>>1]>>((i&1)*4))&15)-8)*xs[i];
            y[(int64_t)s*O+o]=coli_fmaf(tail,sc[groups-1],y[(int64_t)s*O+o]);
        }
    }
}
static void q38_matmul_int4g64(float *y,const float *x,const uint8_t *codes,
                               const float *scales,int S,int I,int O) {
    const float **xs_rows=(const float**)malloc((size_t)(S>0?S:1)*sizeof(float*));
    if(!xs_rows){fprintf(stderr,"OOM int4 rows\n");exit(1);}
    for(int s=0;s<S;s++)xs_rows[s]=x+(int64_t)s*I;
    Q38MM mm={y,x,codes,scales,S,I,O,xs_rows,NULL}; sp_for(O,q38_int4g64_rows,&mm);
    free(xs_rows);
}

#ifdef COLI_VULKAN
/* COLI_VULKAN=1: a resident matrix answers from the Vulkan device, decode and
 * prefill alike, with the weights the CPU would read and in the order
 * q38_weight_matmul picks them: the trunk's int8 rows when there are (q8, one
 * scale per row, fmt 1), else the rows as loaded, BF16 (fmt 11) or F32
 * (fmt 10, Q38_NATIVE_BF16=0), times the f32 activation like
 * q38_matmul_bf16 / q38_matmul. For the int8 rows the activation stays f32
 * on the device where the CPU's integer kernel rounds it to int8; the float
 * rows differ from the CPU only in the order of the sums. Only matrices
 * loaded by q38_load_weight (vk_res) qualify: the routed experts' slots are
 * refilled in place, so a copy cached in them would go stale, and they stay
 * on the CPU in every format. The device copy lives in weight->vk from the
 * first call; a failed upload sets vk_off and the matrix stays on the CPU.
 * The backend has one command buffer: never from a parallel region. */
/* A GGUF's matrix of ggml blocks the device reads as the file has them (blockdec.glsl):
 * only the dense chain does (qwen38_chain.h); the per-matrix dense path and the host-copy
 * drop leave it on the CPU, which also runs the prompts' longer chunks. */
static int q38_vk_blocks(const Q38Weight *w) {
    if(w->kind!=Q38_WEIGHT_GGML)return 0;
    const int base=gq_r16_base(w->gq_type),t=base>=0?base:w->gq_type,be=coli_vk_block_elems(100+t);
    return be>0&&w->cols%be==0;
}
static int q38_vk_eligible(const Q38Weight *w) {
    return w->q8 || w->vk_gone || (w->vk_res && w->data &&
                     (w->kind==Q38_WEIGHT_BF16 || w->kind==Q38_WEIGHT_F32 || q38_vk_blocks(w)));
}
/* The format of the weight's device copy: the int8 rows, else the rows as loaded (a
 * GGUF's blocks: 100 + their ggml type); with the host copy dropped (vk_gone), the one it
 * was uploaded in. */
static int q38_vk_fmt(const Q38Weight *w) {
    if(!w->vk_gone&&!w->q8&&w->kind==Q38_WEIGHT_GGML){const int b=gq_r16_base(w->gq_type);return 100+(b>=0?b:w->gq_type);}
    return w->vk_gone?w->vk_fmt:w->q8?1:w->kind==Q38_WEIGHT_BF16?11:10;
}
/* eligible for the per-matrix dense path (q38_vk_matmul) and the host-copy drop */
static int q38_vk_dense_ok(const Q38Weight *w) { return q38_vk_eligible(w)&&!q38_vk_blocks(w); }
static unsigned g_q38_vk_placed[3];   /* uploads by format: int8 rows, bf16, f32 */
/* A partial dense chain (qwen38_chain.h, q38c_start): the first N layers' matrices are on
 * the device, the other layers and the head stay on the CPU, so nothing that is not on
 * the device already goes up any more (docs/vulkan.md, "A partial chain"). */
static int g_q38_vk_noup;
static int g_q38_vk_dev;   /* the device q38_vk_tensor uploads a new weight to: 1 for the chain's
                            * layers on COLI_VK_DEV2's (qwen38_chain.h) */
static void q38_dho_reload(Q38Weight *w);   /* below, beside the trunk's int8 rows */
/* The weight's device copy, uploaded on the first call; NULL when it is not eligible
 * or the upload failed (vk_off). The dense chain (qwen38_chain.h) reads the same one. */
static ColiVkTensor *q38_vk_tensor(const Q38Weight *weight) {
    if(!weight||weight->vk_off||!q38_vk_eligible(weight))return NULL;
    Q38Weight *w=(Q38Weight*)weight;   /* vk is a cache in a weight the forward pass treats as read-only */
    ColiVkTensor **t=(ColiVkTensor**)&w->vk;
    if(*t)return *t;
    if(w->vk_gone||g_q38_vk_noup)return NULL;
    int fmt=q38_vk_fmt(w);
    const void *wq=w->q8?(const void*)w->q8:(const void*)w->data;
    const float *sc=w->q8?w->q8sc:NULL;   /* fmt 10/11: no scales */
    uint8_t *rows=NULL;   /* a GGUF's rows interleaved by 16 for the CPU: the file's rows back */
    if(fmt>=100&&gq_r16_base(w->gq_type)>=0){
        if(!(rows=(uint8_t*)malloc((size_t)gq_row_bytes(fmt-100,w->cols)*w->rows))){w->vk_off=1;return NULL;}
        gq_r16_unpack(w->gq_type,rows,(const uint8_t*)w->data,w->rows,w->cols);
        wq=rows;
    }
    int ok=g_q38_vk_dev?coli_vk_tensor_ensure2(t,wq,sc,fmt,w->cols,w->rows,0)
                       :coli_vk_tensor_ensure(t,wq,sc,fmt,w->cols,w->rows,0);
    free(rows);
    if(!ok){w->vk_off=1;return NULL;}
    g_q38_vk_placed[fmt==1?0:fmt==11?1:2]++;
    return *t;
}
static int q38_vk_matmul(float *y,const float *x,const Q38Weight *weight,int S,int I,int O) {
#ifdef _OPENMP
    if(omp_in_parallel())return 0;
#endif
    if(weight->vk_off||S<1||S>65535||!q38_vk_dense_ok(weight))return 0;
    Q38Weight *w=(Q38Weight*)weight;
    int fmt=q38_vk_fmt(w);
    const void *wq=w->q8?(const void*)w->q8:(const void*)w->data;
    const float *sc=w->q8?w->q8sc:NULL;   /* fmt 10/11: no scales */
    ColiVkTensor *t=q38_vk_tensor(w);
    if(!t||coli_vk_tensor_dev(t))return 0;   /* a weight of the second device's layers: only its chain reads it */
    return coli_vk_matmul(&t,y,x,wq,sc,fmt,S,I,O,0);
}
/* One line at the end of a run or a serve turn: how many matmuls the device
 * really answered, so a test can tell a used path from an initialised one. */
static void q38_vk_report(void) {
    if(!g_vk_ready)return;
    size_t bytes=0,tensors=0;
    coli_vk_mem_info(&bytes,&tensors);
    fprintf(stderr,"[VK] qwen38: %llu matmuls on the GPU (%zu matrices resident, %.1f MiB; placed int8 %u, bf16 %u, f32 %u)\n",
            coli_vk_matmul_calls(),tensors,bytes/1048576.0,
            g_q38_vk_placed[0],g_q38_vk_placed[1],g_q38_vk_placed[2]);
}
#endif
#ifdef XF16_ON
/* rows [r0,r1) (whole groups) of an int4-g64 matrix held in xf16 groups, for n activation
 * rows of ga (gq_act: the codes, scales per 32 and sums per 16 xf16_rows takes): y[a*ys + o] */
static void q38_xf16_rows(float *y,int ys,const Q38Weight *w,const gq_act *ga,int r0,int r1,int n) {
    const int I=w->cols;const size_t gb=xf16_group_bytes(I);
    for(int a0=0;a0<n;a0+=64){
        const int k=n-a0<64?n-a0:64;
        float *yp[64];const int8_t *xp[64];const float *dp[64];const int32_t *sp[64];
        for(int a=0;a<k;a++){
            const int64_t r=a0+a;
            yp[a]=y+r*ys;xp[a]=ga->q+r*I;dp[a]=ga->d+r*(I/32);sp[a]=ga->s+r*(I/16);
        }
        for(int o=r0;o<r1;o+=16)xf16_rows(yp,o,(const uint8_t*)w->data+(size_t)(o/16)*gb,xp,dp,sp,I,k);
    }
}
#endif
#ifdef COLI_CUDA
static void q38_trunk_reload(Q38Weight *w);   /* below, beside q38_trunk_place_all */
#endif
/* The trunk's int8 rows on the spinning team: matmul_q_idot's arithmetic row by row, and a
 * decode's interleaved groups as matmul_q_idot_r16 runs them (its static split); a prompt's
 * groups keep its dynamic schedule. The int8 dot is picked at run time: the x86-64-v3 build
 * compiles idot.h's AVX2 maddubs/madd path only, so an AVX-512 VNNI CPU (Zen 4/5, Ice Lake
 * and later server cores) or an AVX-VNNI one (Alder/Raptor Lake: 256-bit VEX vpdpbusd)
 * never reached vpdpbusd. Integer sums, then the same scaling: every level gives the AVX2
 * kernel's bits. COLI_ISA=avx512|avxvnni|avx2 caps the level. */
enum { Q38_ISA_AVX2=1, Q38_ISA_AVXVNNI=2, Q38_ISA_AVX512=3 };
/* COLI_ISA's cap on the CPU kernels: 3 avx512, 2 avxvnni, 1 avx2; unset 3, anything else said once and 3 */
static int q38_isa_cap(void) {
    static int v=0;
    if(!v){
        const char *e=getenv("COLI_ISA"); int c=3;
        if(e&&*e){
            if(!strcmp(e,"avxvnni"))c=2; else if(!strcmp(e,"avx2"))c=1;
            else if(strcmp(e,"avx512"))fprintf(stderr,"[qwen38] COLI_ISA=%s is not avx512, avxvnni or avx2: ignored, the CPU's best kernels\n",e);
        }
        v=c;
    }
    return v;
}
#if defined(__AVX2__) && defined(__GNUC__) && !defined(_MSC_VER)
#include <cpuid.h>
#endif
/* 1: the CPU (and the OS's saved register state) has the level; Zen 5 has AVX-512 VNNI but
 * no VEX AVX-VNNI, so the levels are not a ladder */
static int q38_isa_has(int level) {
    if(level<=Q38_ISA_AVX2)return 1;
#if defined(__AVX2__) && defined(__GNUC__) && !defined(_MSC_VER)
    __builtin_cpu_init();   /* gcc's cpuinfo checks XGETBV: a level only when the OS saves its registers */
    if(level==Q38_ISA_AVXVNNI){   /* CPUID 7.1 EAX bit 4: clang before 19 has no "avxvnni" for __builtin_cpu_supports */
        unsigned a,b,c,d;
        return __builtin_cpu_supports("avx2")&&__get_cpuid_count(7,1,&a,&b,&c,&d)&&(a>>4&1);
    }
    return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl")&&
           __builtin_cpu_supports("avx512dq")&&__builtin_cpu_supports("avx512vnni");
#else
    return 0;
#endif
}
static int q38_isa(void) {
    static int v=-1;
    if(v<0){
        int l=q38_isa_cap();
        while(l>Q38_ISA_AVX2&&!q38_isa_has(l))l--;
        v=l;
    }
    return v;
}
#if defined(__AVX2__) && defined(__GNUC__) && !defined(_MSC_VER)
#define Q38_VNNI_RT 1
/* dot_i8i8 with vpdpbusd: |w| times x with w's sign, as idot.h's AVX2 path forms it */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int32_t q38_dot_i8_512(const int8_t *w,const int8_t *x,int I) {
    __m512i a0=_mm512_setzero_si512(),a1=_mm512_setzero_si512(); int i=0;
    for(;i+128<=I;i+=128){
        __m512i w0=_mm512_loadu_si512((const void*)(w+i)),x0=_mm512_loadu_si512((const void*)(x+i));
        __m512i w1=_mm512_loadu_si512((const void*)(w+i+64)),x1=_mm512_loadu_si512((const void*)(x+i+64));
        a0=_mm512_dpbusd_epi32(a0,_mm512_abs_epi8(w0),_mm512_mask_sub_epi8(x0,_mm512_movepi8_mask(w0),_mm512_setzero_si512(),x0));
        a1=_mm512_dpbusd_epi32(a1,_mm512_abs_epi8(w1),_mm512_mask_sub_epi8(x1,_mm512_movepi8_mask(w1),_mm512_setzero_si512(),x1));
    }
    for(;i+64<=I;i+=64){
        __m512i w0=_mm512_loadu_si512((const void*)(w+i)),x0=_mm512_loadu_si512((const void*)(x+i));
        a0=_mm512_dpbusd_epi32(a0,_mm512_abs_epi8(w0),_mm512_mask_sub_epi8(x0,_mm512_movepi8_mask(w0),_mm512_setzero_si512(),x0));
    }
    int32_t s=_mm512_reduce_add_epi32(_mm512_add_epi32(a0,a1));
    for(;i<I;i++)s+=(int32_t)w[i]*x[i];
    return s;
}
__attribute__((target("avxvnni,avx2")))
static int32_t q38_dot_i8_vnni256(const int8_t *w,const int8_t *x,int I) {
    __m256i a0=_mm256_setzero_si256(),a1=_mm256_setzero_si256(); int i=0;
    for(;i+64<=I;i+=64){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)),x0=_mm256_loadu_si256((const __m256i*)(x+i));
        __m256i w1=_mm256_loadu_si256((const __m256i*)(w+i+32)),x1=_mm256_loadu_si256((const __m256i*)(x+i+32));
        a0=_mm256_dpbusd_avx_epi32(a0,_mm256_abs_epi8(w0),_mm256_sign_epi8(x0,w0));
        a1=_mm256_dpbusd_avx_epi32(a1,_mm256_abs_epi8(w1),_mm256_sign_epi8(x1,w1));
    }
    for(;i+32<=I;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)),x0=_mm256_loadu_si256((const __m256i*)(x+i));
        a0=_mm256_dpbusd_avx_epi32(a0,_mm256_abs_epi8(w0),_mm256_sign_epi8(x0,w0));
    }
    __m256i a=_mm256_add_epi32(a0,a1);
    __m128i h=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
    h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0x4E)); h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0xB1));
    int32_t s=_mm_cvtsi128_si32(h);
    for(;i<I;i++)s+=(int32_t)w[i]*x[i];
    return s;
}
#ifdef IDOT_R16
/* i8r16_group's vpdpbusd paths for a build without them: the same integer sums (the
 * unsigned weight bytes against the signed activation quad, 128 * the row's sum off) and
 * the same scaling, so the AVX2 path's bits */
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void q38_r16_group_512(float *y,int O,const int8_t *grp,const float *sc,const int8_t *xq,
                              const float *sx,const int32_t *xsum,int I,int n) {
    __m512i p[8];
    for(int s=0;s<n;s++)p[s]=_mm512_setzero_si512();
    for(int j=0;j<I/4;j++){
        const __m512i c=_mm512_loadu_si512((const void*)(grp+64*(size_t)j));
        for(int s=0;s<n;s++)p[s]=_mm512_dpbusd_epi32(p[s],c,_mm512_set1_epi32(i8r16_ld32(xq+(size_t)s*I+4*j)));
    }
    const __m512 scv=_mm512_loadu_ps(sc);
    for(int s=0;s<n;s++){
        const __m512i d=_mm512_sub_epi32(p[s],_mm512_set1_epi32(128*xsum[s]));
        _mm512_storeu_ps(y+(size_t)s*O,_mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d),scv),_mm512_set1_ps(sx[s])));
    }
}
__attribute__((target("avxvnni,avx2")))
static void q38_r16_group_vnni256(float *y,int O,const int8_t *grp,const float *sc,const int8_t *xq,
                                  const float *sx,const int32_t *xsum,int I,int n) {
    if(n<=2){   /* decode: one vpdpbusd chain a half is latency-bound; four chains a row, the same integer sums */
        __m256i p[2][4];
        for(int s=0;s<n;s++)for(int k=0;k<4;k++)p[s][k]=_mm256_setzero_si256();
        int j=0;
        for(;j+2<=I/4;j+=2){
            const __m256i c0=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j)),c1=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j+32));
            const __m256i c2=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j+64)),c3=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j+96));
            for(int s=0;s<n;s++){
                const __m256i x0=_mm256_set1_epi32(i8r16_ld32(xq+(size_t)s*I+4*j)),x1=_mm256_set1_epi32(i8r16_ld32(xq+(size_t)s*I+4*j+4));
                p[s][0]=_mm256_dpbusd_avx_epi32(p[s][0],c0,x0); p[s][1]=_mm256_dpbusd_avx_epi32(p[s][1],c1,x0);
                p[s][2]=_mm256_dpbusd_avx_epi32(p[s][2],c2,x1); p[s][3]=_mm256_dpbusd_avx_epi32(p[s][3],c3,x1);
            }
        }
        for(;j<I/4;j++){
            const __m256i c0=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j)),c1=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j+32));
            for(int s=0;s<n;s++){
                const __m256i x0=_mm256_set1_epi32(i8r16_ld32(xq+(size_t)s*I+4*j));
                p[s][0]=_mm256_dpbusd_avx_epi32(p[s][0],c0,x0); p[s][1]=_mm256_dpbusd_avx_epi32(p[s][1],c1,x0);
            }
        }
        for(int s=0;s<n;s++)for(int h=0;h<2;h++){
            const __m256i d=_mm256_sub_epi32(_mm256_add_epi32(p[s][h],p[s][h+2]),_mm256_set1_epi32(128*xsum[s]));
            _mm256_storeu_ps(y+(size_t)s*O+8*h,_mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d),_mm256_loadu_ps(sc+8*h)),_mm256_set1_ps(sx[s])));
        }
        return;
    }
    for(int h=0;h<2;h++){
        __m256i p[8];
        for(int s=0;s<n;s++)p[s]=_mm256_setzero_si256();
        for(int j=0;j<I/4;j++){
            const __m256i c=_mm256_loadu_si256((const __m256i*)(grp+64*(size_t)j+32*h));
            for(int s=0;s<n;s++)p[s]=_mm256_dpbusd_avx_epi32(p[s],c,_mm256_set1_epi32(i8r16_ld32(xq+(size_t)s*I+4*j)));
        }
        const __m256 scv=_mm256_loadu_ps(sc+8*h);
        for(int s=0;s<n;s++){
            const __m256i d=_mm256_sub_epi32(p[s],_mm256_set1_epi32(128*xsum[s]));
            _mm256_storeu_ps(y+(size_t)s*O+8*h,_mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d),scv),_mm256_set1_ps(sx[s])));
        }
    }
}
#endif
#endif
typedef struct { float *y; const int8_t *xq; const float *sx; const int32_t *xsum; const int8_t *q; const float *sc; int S,I,O,isa; } Q38QMM;
static void q38_idot_rows(void *ctx,int lo,int hi) {
    const Q38QMM *m=(const Q38QMM*)ctx; int S=m->S,I=m->I,O=m->O;
    for(int o=lo;o<hi;o++){
        const int8_t *w=m->q+(int64_t)o*I; float sc=m->sc[o];
#ifdef Q38_VNNI_RT
        if(m->isa>=Q38_ISA_AVXVNNI){
            for(int s=0;s<S;s++){
                const int8_t *xs=m->xq+(int64_t)s*I;
                int32_t d=m->isa==Q38_ISA_AVX512?q38_dot_i8_512(w,xs,I):q38_dot_i8_vnni256(w,xs,I);
                m->y[(int64_t)s*O+o]=(float)d*sc*m->sx[s];
            }
            continue;
        }
#endif
        for(int s0=0;s0<S;s0+=IDOT_MAX_ROWS){   /* matmul_q_idot's body */
            int n=S-s0<IDOT_MAX_ROWS?S-s0:IDOT_MAX_ROWS; int32_t d[IDOT_MAX_ROWS];
            if(n==1)d[0]=dot_i8i8(w,m->xq+(int64_t)s0*I,I);
            else dot_i8i8_rows(w,m->xq+(int64_t)s0*I,I,n,d);
            for(int r=0;r<n;r++)m->y[(int64_t)(s0+r)*O+o]=(float)d[r]*sc*m->sx[s0+r];
        }
    }
}
static void q38_matmul_q_idot(float *y,const int8_t *xq,const float *sx,const int8_t *q,
                              const float *scale,int S,int I,int O) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
    if(S>=2){ matmul_q_idot_mm(y,xq,sx,q,scale,S,I,O); return; }
#endif
    Q38QMM mm={y,xq,sx,NULL,q,scale,S,I,O,q38_isa()}; sp_for(O,q38_idot_rows,&mm);
}
#ifdef IDOT_R16
static void q38_r16_groups(void *ctx,int lo,int hi) {
    const Q38QMM *m=(const Q38QMM*)ctx; int S=m->S,I=m->I,O=m->O;
    for(int g=lo;g<hi;g++){   /* matmul_q_idot_r16's decode loop */
        const int8_t *grp=m->q+(size_t)g*16*I; const float *sc=m->sc+16*g;
        for(int s0=0;s0<S;s0+=8){
            const int n=S-s0<8?S-s0:8; float *ys=m->y+(size_t)s0*O+16*g;
            const int8_t *xs=m->xq+(size_t)s0*I; const float *sxs=m->sx+s0; const int32_t *xss=m->xsum+s0;
#ifdef Q38_VNNI_RT
            if(m->isa==Q38_ISA_AVX512){ q38_r16_group_512(ys,O,grp,sc,xs,sxs,xss,I,n); continue; }
            if(m->isa==Q38_ISA_AVXVNNI){ q38_r16_group_vnni256(ys,O,grp,sc,xs,sxs,xss,I,n); continue; }
#endif
            switch(n){
            case 1: i8r16_group(ys,O,grp,sc,xs,sxs,xss,I,1); break;
            case 2: i8r16_group(ys,O,grp,sc,xs,sxs,xss,I,2); break;
            case 3: i8r16_group(ys,O,grp,sc,xs,sxs,xss,I,3); break;
            default: i8r16_group(ys,O,grp,sc,xs,sxs,xss,I,n); break;
            }
        }
    }
}
static void q38_matmul_q_idot_r16(float *y,const int8_t *xq,const float *sx,const int32_t *xsum,
                                  const int8_t *q,const float *scale,int S,int I,int O) {
    Q38QMM mm={y,xq,sx,xsum,q,scale,S,I,O,q38_isa()};
#if defined(Q38_VNNI_RT) && !defined(__AVX512VNNI__)
    if(S>=4&&mm.isa>=Q38_ISA_AVXVNNI){   /* a prompt's groups: matmul_q_idot_r16's dynamic schedule, vpdpbusd */
        #pragma omp parallel for schedule(dynamic,1)
        for(int g=0;g<O/16;g++)q38_r16_groups(&mm,g,g+1);
        return;
    }
#endif
    if(S>=4){ matmul_q_idot_r16(y,xq,sx,xsum,q,scale,S,I,O); return; }
    sp_for(O/16,q38_r16_groups,&mm);
}
#endif
#ifdef __AVX2__
static inline float q38_mx4_dot(const uint8_t *w,const uint8_t *scl,const float *xs,int ng) {
    /* matmul_mxfp4's AVX2 body (quant.h) for one output: keep the two in step */
    const __m128i lut2=_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i m4=_mm_set1_epi8(0x0F);
    __m256 acc=_mm256_setzero_ps();
    for(int g=0;g<ng;g++){
        __m128i by=_mm_loadu_si128((const __m128i*)(w+g*16));
        __m128i lo=_mm_and_si128(by,m4), hi=_mm_and_si128(_mm_srli_epi16(by,4),m4);
        __m128i n0=_mm_shuffle_epi8(lut2,_mm_unpacklo_epi8(lo,hi));
        __m128i n1=_mm_shuffle_epi8(lut2,_mm_unpackhi_epi8(lo,hi));
        const float *xg=xs+g*32;
        __m256 ga=_mm256_mul_ps(_mm256_loadu_ps(xg),_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n0)));
        ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+8),_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n0,8))),ga);
        ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+16),_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n1)),ga);
        ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+24),_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n1,8))),ga);
        acc=_mm256_fmadd_ps(ga,_mm256_set1_ps(mx4_scale(scl[g])*0.5f),acc);
    }
    return hsum256(acc);
}
/* An MXFP4 matrix's rows on the spinning team (matmul_mxfp4 opens an OpenMP region per
 * matrix: three per routed expert); each output is q38_mx4_dot, matmul_mxfp4's AVX2 body,
 * so the bits are its own. */
/* q38_mx4_dot of one weight row against activation rows xs, xs+I, ... (n <= 4): each group's
 * nibbles are decoded once for all of them, and every output sees q38_mx4_dot's own adds,
 * multiplies and FMAs in its order, so the bits are q38_mx4_dot's. */
static inline void q38_mx4_dot_n(const uint8_t *w,const uint8_t *scl,const float *xs,int I,int n,float *y,int64_t ys) {
    const __m128i lut2=_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i m4=_mm_set1_epi8(0x0F);
    __m256 acc[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
    for(int g=0;g<I/32;g++){
        __m128i by=_mm_loadu_si128((const __m128i*)(w+g*16));
        __m128i lo=_mm_and_si128(by,m4), hi=_mm_and_si128(_mm_srli_epi16(by,4),m4);
        __m128i n0=_mm_shuffle_epi8(lut2,_mm_unpacklo_epi8(lo,hi));
        __m128i n1=_mm_shuffle_epi8(lut2,_mm_unpackhi_epi8(lo,hi));
        const __m256 w0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n0));
        const __m256 w1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n0,8)));
        const __m256 w2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n1));
        const __m256 w3=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n1,8)));
        const __m256 sc=_mm256_set1_ps(mx4_scale(scl[g])*0.5f);
        for(int a=0;a<n;a++){
            const float *xg=xs+(int64_t)a*I+g*32;
            __m256 ga=_mm256_mul_ps(_mm256_loadu_ps(xg),w0);
            ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+8),w1,ga);
            ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+16),w2,ga);
            ga=_mm256_fmadd_ps(_mm256_loadu_ps(xg+24),w3,ga);
            acc[a]=_mm256_fmadd_ps(ga,sc,acc[a]);
        }
    }
    for(int a=0;a<n;a++)y[a*ys]=hsum256(acc[a]);
}
static void q38_mx4_rows(void *ctx,int lo,int hi) {
    const Q38MM *mm=(const Q38MM*)ctx; int I=mm->I,O=mm->O;
    if(mm->S==1){
        for(int o=lo;o<hi;o++)
            mm->y[o]=q38_mx4_dot(mm->q8+(int64_t)o*(I/2),mm->e8+(int64_t)o*(I/32),mm->x,I/32);
        return;
    }
    for(int o=lo;o<hi;o++)for(int s=0;s<mm->S;s+=4)
        q38_mx4_dot_n(mm->q8+(int64_t)o*(I/2),mm->e8+(int64_t)o*(I/32),mm->x+(int64_t)s*I,I,
                      mm->S-s<4?mm->S-s:4,mm->y+(int64_t)s*O+o,O);
}
#endif
static void q38_matmul_mxfp4(float *y,const float *x,const uint8_t *q4,const uint8_t *e8,int S,int I,int O) {
#ifdef __AVX2__
    if(I%32==0){ Q38MM mm={y,x,q4,NULL,S,I,O,NULL,e8}; sp_for(O,q38_mx4_rows,&mm); return; }
#endif
    matmul_mxfp4(y,x,q4,e8,S,I,O);
}
static void q38_weight_matmul(float *y,const float *x,const Q38Weight *weight,
                              int S,int I,int O) {
    /* Every CPU kernel below computes a row the same way whatever S is, so an
     * MTP verify forward (S=2) reproduces two decode steps bit for bit. A
     * device answers S == 1 and S > 1 by different routes (the VRAM trunk
     * only takes decode rows; a Vulkan batch is its own dispatch), so under
     * a verify such a matrix runs its rows one at a time, as decode does. */
    if(S>1&&g_q38_rowwise&&weight&&
       (weight->gpu
#ifdef COLI_VULKAN
        ||(g_vk_ready&&g_vk_dense&&q38_vk_dense_ok(weight)&&(weight->vk||!g_q38_vk_noup))
#endif
       )){
        for(int s=0;s<S;s++)q38_weight_matmul(y+(int64_t)s*O,x+(int64_t)s*I,weight,1,I,O);
        return;
    }
    if(weight&&weight->act2&&weight->cols==I){   /* Q38_TRUNK_STATS: what this matrix reads */
        Q38Weight *wm=(Q38Weight*)weight;
        for(int s=0;s<S;s++){const float *xs=x+(int64_t)s*I;for(int i=0;i<I;i++)wm->act2[i]+=(double)xs[i]*xs[i];}
        wm->act_n+=S;
    }
    if(weight&&weight->q4&&weight->rows==O&&weight->cols==I){
        /* Q38_TRUNK_CPU_INT4: int8 activations per row (as the int8 trunk), planar int4-g64
         * rows through expert_ffn.h's integer dot; a row's result does not depend on S */
        const int ng=xf_groups(I);const size_t rb=xf_row_bytes(I);
        int8_t *xq=(int8_t*)malloc((size_t)S*I);float *xsum=(float*)malloc((size_t)S*ng*sizeof(float));
        float *sx=(float*)malloc((size_t)S*sizeof(float));
        if(!xq||!xsum||!sx){fprintf(stderr,"OOM int4 trunk activation\n");exit(1);}
        for(int s=0;s<S;s++)sx[s]=xf_act_i8(x+(int64_t)s*I,I,xq+(int64_t)s*I,xsum+(int64_t)s*ng);
        double started=now_s();
        #pragma omp parallel for schedule(static)
        for(int o=0;o<O;o++)for(int s0=0;s0<S;s0+=XF_MAX_ROWS)   /* each row's nibbles split once for every s */
            xf_dot_i8_rows(y+(int64_t)s0*O+o,O,weight->q4+(size_t)o*rb,weight->q4sc+(size_t)o*ng,xq+(int64_t)s0*I,
                           xsum+(int64_t)s0*ng,sx+s0,I,S-s0<XF_MAX_ROWS?S-s0:XF_MAX_ROWS);
        (void)started;
        free(xq);free(xsum);free(sx);
        return;
    }
    /* A matrix the tier placed in VRAM (q38_trunk_place) answers a decode
     * GEMV from there; prefill rows and any failure take the CPU path below,
     * so the BF16 copy stays the reference for everything but S == 1. */
    if(S==1&&weight&&weight->gpu&&weight->rows==O&&weight->cols==I&&
       qt_dense_matmul(weight->gpu-1,y,x,I,O))return;
#ifdef COLI_VULKAN
    if(g_vk_ready&&g_vk_dense&&weight&&weight->rows==O&&weight->cols==I&&q38_vk_dense_ok(weight)&&
       q38_vk_matmul(y,x,weight,S,I,O))return;
    /* the CPU needs a matrix the device holds alone (a lost device): read it back */
    if(weight&&weight->vk_gone)q38_dho_reload((Q38Weight*)weight);
#endif
#ifdef COLI_CUDA
    /* the card holds this matrix alone (q38_trunk_card_only): its batched GEMV, else read it back */
    if(weight&&weight->q8_gone){
        /* in pieces of 64 rows: a failed GEMV turns the handle off for good (qt_dense_matmul_batch),
         * and a whole prompt chunk's input on a card the chain found full would fail on its size */
        int ok=weight->gpu&&weight->rows==O&&weight->cols==I;
        for(int s=0;ok&&s<S;s+=64)
            ok=qt_dense_matmul_batch(weight->gpu-1,y+(int64_t)s*O,x+(int64_t)s*I,S-s<64?S-s:64,I,O);
        if(ok)return;
        q38_trunk_reload((Q38Weight*)weight);
    }
#endif
#ifdef Q38_METAL
    /* A prompt chunk's product with a GGUF matrix on the Apple GPU, the file's blocks read in
     * place; a refusal (type, device) falls through to the CPU kernels below. */
    if((S>=q38m_min_rows()||(int64_t)O*I>=((int64_t)1<<27))&&weight&&weight->kind==Q38_WEIGHT_GGML&&!weight->q8&&!weight->q4&&weight->data&&
       weight->rows==O&&weight->cols==I&&gq_r16_base(weight->gq_type)<0
#ifdef _OPENMP
       &&!omp_in_parallel()
#endif
       &&q38m_ready()&&q38m_gemm(y,x,weight->data,weight->gq_type,(size_t)gq_row_bytes(weight->gq_type,I),S,I,O))return;
#endif
#ifdef Q38_METAL
    /* float rows (the F32 router, BF16 matrices) the same way */
    if((S>=q38m_min_rows()||(int64_t)O*I>=((int64_t)1<<27))&&weight&&(weight->kind==Q38_WEIGHT_F32||weight->kind==Q38_WEIGHT_BF16)&&!weight->q8&&
       !weight->q4&&weight->data&&weight->rows==O&&weight->cols==I
#ifdef _OPENMP
       &&!omp_in_parallel()
#endif
       &&q38m_ready()&&q38m_gemm(y,x,weight->data,weight->kind==Q38_WEIGHT_F32?0:30,
                                 (size_t)I*(weight->kind==Q38_WEIGHT_F32?4:2),S,I,O))return;
#endif
    if(weight&&weight->q8&&weight->rows==O&&weight->cols==I){
        /* the trunk's int8 rows (the same the GPU holds) meet an int8
         * activation in the integer kernel: x quantized once per row with one
         * scale, then maddubs / vpdpbusd dot products (idot.h). Decode and
         * prefill take the same path, so GPU or not the trunk quantization is
         * the only thing that separates the output from the BF16 run. */
        int8_t *xq=(int8_t*)malloc((size_t)S*I); float *sx=(float*)malloc((size_t)S*sizeof(float));
        if(!xq||!sx){fprintf(stderr,"OOM activation quantization\n");exit(1);}
        for(int s=0;s<S;s++)sx[s]=dense_act_i8(x+(int64_t)s*I,I,xq+(int64_t)s*I,NULL);
#ifdef IDOT_R16
        if(weight->q8r16){   /* interleaved rows: 128 * each activation row's sum comes off */
            int32_t xsum[64],*xs=S<=64?xsum:(int32_t*)malloc((size_t)S*sizeof(int32_t));
            if(!xs){fprintf(stderr,"OOM activation quantization\n");exit(1);}
            for(int s=0;s<S;s++){int32_t t=0;const int8_t *r=xq+(int64_t)s*I;for(int i=0;i<I;i++)t+=r[i];xs[s]=t;}
            q38_matmul_q_idot_r16(y,xq,sx,xs,weight->q8,weight->q8sc,S,I,O);
            if(xs!=xsum)free(xs);
            free(xq);free(sx);
            return;
        }
#endif
        q38_matmul_q_idot(y,xq,sx,weight->q8,weight->q8sc,S,I,O);
        free(xq);free(sx);
        return;
    }
    if(!weight||weight->rows!=O||weight->cols!=I||!weight->data){
        fprintf(stderr,"invalid matmul weight: have [%d,%d] kind=%d, need [%d,%d]\n",
                weight?weight->rows:0,weight?weight->cols:0,
                weight?(int)weight->kind:0,O,I);exit(1);
    }
    if(weight->kind==Q38_WEIGHT_F32)
        q38_matmul(y,x,(const float*)weight->data,S,I,O);
    else if(weight->kind==Q38_WEIGHT_BF16)
        q38_matmul_bf16(y,x,(const uint16_t*)weight->data,S,I,O);
    else if(weight->kind==Q38_WEIGHT_FP8&&weight->scales)
        q38_matmul_fp8(y,x,(const uint8_t*)weight->data,weight->scales,S,I,O);
#ifdef XF16_ON
    else if(weight->kind==Q38_WEIGHT_INT4G64&&weight->r16){   /* xf16 groups: int8 activations per 32 */
        gq_act a; memset(&a,0,sizeof a);
        if(gq_act_set(&a,x,S,I)){fprintf(stderr,"OOM int4 activation\n");exit(1);}
        #pragma omp parallel for schedule(static)
        for(int g=0;g<O/16;g++)q38_xf16_rows(y,O,weight,&a,16*g,16*g+16,S);
        gq_act_free(&a);
    }
#endif
    else if(weight->kind==Q38_WEIGHT_INT4G64&&weight->scales)
        q38_matmul_int4g64(y,x,(const uint8_t*)weight->data,weight->scales,S,I,O);
    else if(weight->kind==Q38_WEIGHT_INT2G32&&weight->scales&&weight->x2q){
        /* int2_g32.h: int8 activations per 32 (the GGUF path's contract), exact integer
         * dots per group, one fma per group; the same bits for a row whatever S is */
        if(x2_matmul(y,x,(const uint8_t*)weight->data,weight->x2q,weight->scales,S,I,O)){
            fprintf(stderr,"OOM int2-g32 activation\n");exit(1);
        }
    }
#ifdef XL16_ON
    else if(weight->kind==Q38_WEIGHT_LOWBIT16&&weight->r16){   /* gq_act: the same bytes and scales as x2_quant_act, plus the sums per 16 */
        gq_act a; memset(&a,0,sizeof a);
        if(gq_act_set(&a,x,S,I)){fprintf(stderr,"OOM low-bit activation\n");exit(1);}
        const size_t gb=xl16_group_bytes(weight->lbits,I);
        #pragma omp parallel for schedule(static)
        for(int g=0;g<O/16;g++)xl16_rows(y+16*g,O,(const uint8_t*)weight->data+(size_t)g*gb,a.q,a.d,a.s,I,S,weight->lbits);
        gq_act_free(&a);
    }
#endif
#ifdef VQ2R16_ON
    else if(weight->kind==Q38_WEIGHT_VQ2&&weight->r16&&weight->vqb){
        gq_act a; memset(&a,0,sizeof a);
        if(gq_act_set(&a,x,S,I)){fprintf(stderr,"OOM vq2 activation\n");exit(1);}
        const size_t gb=vq2r16_group_bytes(I);
        #pragma omp parallel for schedule(static)
        for(int g=0;g<O/16;g++)vq2r16_rows(y+16*g,O,weight->vqb,(const uint8_t*)weight->data+(size_t)g*gb,a.q,a.d,a.s,I,S);
        gq_act_free(&a);
    }
#endif
    else if(weight->kind==Q38_WEIGHT_LOWBIT16&&weight->scales&&weight->x2q){
        if(xl_matmul(y,x,(const uint8_t*)weight->data,weight->x2q,weight->scales,weight->lbits,S,I,O)){
            fprintf(stderr,"OOM low-bit activation\n");exit(1);
        }
    }
    else if(weight->kind==Q38_WEIGHT_VQ2&&weight->scales&&weight->x2q&&weight->vqb){
        if(vq2_matmul(y,x,weight->vqb,(const uint8_t*)weight->data,weight->x2q,weight->scales,S,I,O)){
            fprintf(stderr,"OOM vq2 activation\n");exit(1);
        }
    }
    else if(weight->kind==Q38_WEIGHT_VQ1&&weight->scales&&weight->x2q&&weight->vq1b){
        if(vq1_matmul(y,x,weight->vq1b,(const uint8_t*)weight->data,weight->x2q,weight->scales,S,I,O)){
            fprintf(stderr,"OOM vq1 activation\n");exit(1);
        }
    }
    else if(weight->kind==Q38_WEIGHT_MXFP4&&weight->x2q)   /* a row's bits do not depend on S */
        q38_matmul_mxfp4(y,x,(const uint8_t*)weight->data,weight->x2q,S,I,O);
    else if(weight->kind==Q38_WEIGHT_GGML){
        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){
            fprintf(stderr,"qwen38: GGUF matrix of type %s is not supported\n",gq_type_name(weight->gq_type));exit(1);
        }
    }
    else {fprintf(stderr,"unsupported matmul weight kind %d\n",(int)weight->kind);exit(1);}
}

static void q38_weight_row(const Q38Weight *weight,int row,float *out) {
    if(!weight||row<0||row>=weight->rows||!weight->data){
        fprintf(stderr,"invalid weight row %d\n",row);exit(1);
    }
    if(weight->kind==Q38_WEIGHT_F32)
        memcpy(out,(const float*)weight->data+(int64_t)row*weight->cols,
               (size_t)weight->cols*sizeof(float));
    else if(weight->kind==Q38_WEIGHT_BF16){
        const uint16_t *src=(const uint16_t*)weight->data+(int64_t)row*weight->cols;
        for(int i=0;i<weight->cols;i++)out[i]=bf16_to_f32(src[i]);
    } else if(weight->kind==Q38_WEIGHT_GGML){
        int64_t rb=gq_row_bytes(weight->gq_type,weight->cols);
        if(gq_r16_base(weight->gq_type)>=0){
            if(gq_r16_dequant_row(weight->gq_type,(const uint8_t*)weight->data,row,out,weight->cols)){
                fprintf(stderr,"qwen38: GGUF row of type %s is not supported\n",gq_type_name(weight->gq_type));exit(1);
            }
        } else if(rb<0||gq_dequant_row(weight->gq_type,(const uint8_t*)weight->data+(int64_t)row*rb,out,weight->cols)){
            fprintf(stderr,"qwen38: GGUF row of type %s is not supported\n",gq_type_name(weight->gq_type));exit(1);
        }
    } else {fprintf(stderr,"weight kind %d has no dense row view\n",(int)weight->kind);exit(1);}
}

static void q38_dense_matmul(Model *m,float *y,const float *x,const Q38Weight *weight,
                             int S,int I,int O) {
    double started=now_s();
    q38_weight_matmul(y,x,weight,S,I,O);
    q38_tm_add(m,Q38_TM_DENSE_MATMUL,started);
}

static inline float q38_sigmoid(float x) {
    if (x >= 0.f) { float z=expf(-x); return 1.f/(1.f+z); }
    float z=expf(x); return z/(1.f+z);
}
static inline float q38_silu(float x) { return x * q38_sigmoid(x); }
static inline float q38_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

/* Qwen4-Exp RMSNorms are zero-centered: the learned scale is 1+weight. */
static void q38_rms0(float *out, const float *x, const float *w, int n, float eps) {
    double ss=0.0; for (int i=0;i<n;i++) ss+=(double)x[i]*x[i];
    float r=1.f/sqrtf((float)(ss/n)+eps);
    for (int i=0;i<n;i++) out[i]=x[i]*r*(1.f+w[i]);
}

/* DeltaNet's RMSNormGated is inherited from Qwen3-Next and is not zero-centered. */
static void q38_rmsg(float *out,const float *x,const float *gate,const float *w,
                     int n,float eps,int sigmoid_gate) {
    double ss=0.0; for(int i=0;i<n;i++) ss+=(double)x[i]*x[i];
    float r=1.f/sqrtf((float)(ss/n)+eps);
    for(int i=0;i<n;i++) out[i]=x[i]*r*w[i]*(sigmoid_gate?q38_sigmoid(gate[i]):q38_silu(gate[i]));
}

static void q38_rope(float *x, int dim, int rotary_dim, int pos, float theta) {
    int half=rotary_dim/2;
    /* theta^(2i/rotary_dim), the same powf, kept per thread for the last base: the
     * indexer ropes every context block of every layer each forward */
    static __thread float base_theta, base[256]; static __thread int base_rd;
    if((base_theta!=theta||base_rd!=rotary_dim)&&half<=256){
        for(int i=0;i<half;i++)base[i]=powf(theta,(float)(2*i)/rotary_dim);
        base_theta=theta;base_rd=rotary_dim;
    }
    for(int i=0;i<half;i++) {
        float ang=(float)pos/(half<=256?base[i]:powf(theta,(float)(2*i)/rotary_dim));
        float co=cosf(ang), si=sinf(ang), a=x[i], b=x[i+half];
        x[i]=a*co-b*si; x[i+half]=b*co+a*si;
    }
    (void)dim;
}

/* The axis frequency i turns by under interleaved M-RoPE (Cfg.mrope_section, as
 * transformers' recomposition_frequencies lays it out): 0 temporal, 1 height, 2 width.
 * q38_rope3 and the chains' angles (q38_rope_at) ask it the same way. */
static inline int q38_rope_axis(const int sec[3], int i) {
    return (i%3==1&&i<3*sec[1])?1:(i%3==2&&i<3*sec[2])?2:0;
}
/* q38_rope with a position per axis: interleaved M-RoPE. The same base, angle and
 * rotation as q38_rope, so with the three positions equal it gives its bits. */
static void q38_rope3(float *x, int rotary_dim, const int pos3[3], const int sec[3], float theta) {
    int half=rotary_dim/2;
    static __thread float base_theta, base[256]; static __thread int base_rd;
    if((base_theta!=theta||base_rd!=rotary_dim)&&half<=256){
        for(int i=0;i<half;i++)base[i]=powf(theta,(float)(2*i)/rotary_dim);
        base_theta=theta;base_rd=rotary_dim;
    }
    for(int i=0;i<half;i++) {
        int axis=q38_rope_axis(sec,i);
        float ang=(float)pos3[axis]/(half<=256?base[i]:powf(theta,(float)(2*i)/rotary_dim));
        float co=cosf(ang), si=sinf(ang), a=x[i], b=x[i+half];
        x[i]=a*co-b*si; x[i+half]=b*co+a*si;
    }
}
/* The (temporal, height, width) position of absolute position p: a picture's table
 * (q38_vision_attach) while the sequence holds one, else p + rope_delta on every axis. */
static inline void q38_mrope_at(const Model *m, int p, int pos3[3]) {
    if(p>=0&&p<m->mpos_len){
        pos3[0]=m->mpos[(size_t)p*3]; pos3[1]=m->mpos[(size_t)p*3+1]; pos3[2]=m->mpos[(size_t)p*3+2];
    } else pos3[0]=pos3[1]=pos3[2]=p+m->rope_delta;
}
/* The position a chain turns frequency j of the row at absolute position p by, as the
 * chains write their angles on the host (cos and sin of position / base): p, or the
 * axis q38_rope3 takes for j while a picture's 3D positions are attached. The same
 * float the CPU divides (q38_rope_pos), so the chains' angles are its bits. */
static inline float q38_rope_at(const Model *m, int p, int j) {
    if(!m->mpos) return (float)p;
    int pos3[3]; q38_mrope_at(m,p,pos3);
    return (float)pos3[q38_rope_axis(m->c.mrope_section,j)];
}
/* The attention's rotation at absolute position p: 1D (q38_rope, untouched) unless a
 * picture's 3D positions are attached. A multiplexed step's rows (m->mux_rows) never
 * carry a picture (q38_serve_start refuses one there), so mpos is NULL for them. */
static inline void q38_rope_pos(const Model *m, float *x, int dim, int rotary_dim, int p, float theta) {
    if(!m->mpos){ q38_rope(x,dim,rotary_dim,p,theta); return; }
    int pos3[3]; q38_mrope_at(m,p,pos3);
    q38_rope3(x,rotary_dim,pos3,m->c.mrope_section,theta);
}

static jval *q38_obj(jval *o,const char *key) {
    jval *v=json_get(o,key);
    if(v&&v->t!=J_OBJ){fprintf(stderr,"config.json: %s must be an object\n",key);exit(1);}
    return v;
}
static double q38_num(jval *o,const char *key,double def,int required) {
    jval *v=json_get(o,key);
    if(v&&v->t==J_NUM) return v->num;
    if(v){fprintf(stderr,"config.json: %s must be numeric\n",key);exit(1);}
    if(required){fprintf(stderr,"config.json: missing numeric %s\n",key);exit(1);} return def;
}
/* JSON numbers are doubles in the small parser.  Never narrow an unchecked
 * value to an int: besides accepting fractional dimensions, a huge finite
 * value can become implementation-defined before q38_validate_cfg sees it. */
static int q38_num_int(jval *o,const char *key,double def,int required,
                       int min_value,int max_value) {
    double value=q38_num(o,key,def,required);
    if(!isfinite(value)||floor(value)!=value||value<(double)min_value||
       value>(double)max_value){
        fprintf(stderr,"config.json: %s must be an integer in [%d,%d]\n",
                key,min_value,max_value);exit(1);
    }
    return (int)value;
}
static int q38_derived_product(const char *name,int left,int right) {
    if(left<0||right<0||(uint64_t)left*(uint64_t)right>(uint64_t)INT_MAX){
        fprintf(stderr,"[qwen38 config] derived %s overflows int\n",name);exit(1);
    }
    return left*right;
}
static int q38_derived_sum(const char *name,int left,int right) {
    if(left<0||right<0||left>INT_MAX-right){
        fprintf(stderr,"[qwen38 config] derived %s overflows int\n",name);exit(1);
    }
    return left+right;
}
static int q38_bool(jval *o,const char *key,int def) {
    jval *v=json_get(o,key);
    if(v&&v->t!=J_BOOL){fprintf(stderr,"config.json: %s must be boolean\n",key);exit(1);}
    return v?v->boolean:def;
}
static const char *q38_string(jval *o,const char *key,const char *def) {
    jval *v=json_get(o,key);
    if(v&&v->t!=J_STR){fprintf(stderr,"config.json: %s must be a string\n",key);exit(1);}
    return v?v->str:def;
}
static void q38_require_string(jval *o,const char *key,const char *expected) {
    const char *value=q38_string(o,key,expected);
    if(strcmp(value,expected)){
        fprintf(stderr,"config.json: unsupported %s=%s (expected %s)\n",
                key,value,expected);exit(1);
    }
}
static void q38_require_present_string(jval *o,const char *key,
                                        const char *expected) {
    jval *value=json_get(o,key);
    if(!value||value->t!=J_STR||strcmp(value->str,expected)){
        fprintf(stderr,"config.json: %s must be explicitly set to %s\n",
                key,expected);exit(1);
    }
}
static void q38_require_bool(jval *o,const char *key,int expected) {
    int value=q38_bool(o,key,expected);
    if(value!=expected){
        fprintf(stderr,"config.json: unsupported %s=%s (expected %s)\n",key,
                value?"true":"false",expected?"true":"false");exit(1);
    }
}

static void q38_load_cfg(Cfg *c,const char *snap) {
    memset(c,0,sizeof(*c));
    char path[2048]; snprintf(path,sizeof path,"%s/config.json",snap);
    FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(1);} fseek(f,0,SEEK_END);
    long n=ftell(f); fseek(f,0,SEEK_SET);
    if(n<0||n>(256L<<20)){fprintf(stderr,"invalid config size\n");exit(1);}
    char *buf=(char*)malloc((size_t)n+1),*arena=NULL;
    if(!buf||fread(buf,1,(size_t)n,f)!=(size_t)n){fprintf(stderr,"cannot read %s\n",path);exit(1);}
    fclose(f); buf[n]=0; jval *root=json_parse(buf,&arena);
    if(!root||root->t!=J_OBJ){fprintf(stderr,"invalid %s\n",path);exit(1);}
    jval *tc=q38_obj(root,"text_config"); if(!tc) tc=root;
    const char *mt=jstr(tc,"model_type");
    if(!mt||(strcmp(mt,"qwen4_exp_text")&&strcmp(mt,"qwen4_moe_text"))){fprintf(stderr,"unsupported text model_type: %s\n",mt?mt:"(missing)");exit(1);}
    c->qwen4_moe=!strcmp(mt,"qwen4_moe_text");
    q38_require_string(tc,"hidden_act","silu");
    /* Upstream's omitted/None default resolves to hidden_act (SiLU), whereas
     * this implementation deliberately uses the released sigmoid gate. */
    q38_require_present_string(tc,"output_gate_type","sigmoid");
    q38_require_bool(tc,"attention_bias",0);
    q38_require_bool(tc,"tie_word_embeddings",0);
    c->hidden=q38_num_int(tc,"hidden_size",0,1,0,INT_MAX);
    c->layers=q38_num_int(tc,"num_hidden_layers",0,1,0,Q38_MAX_LAYERS);
    c->vocab=q38_num_int(tc,"vocab_size",0,1,0,INT_MAX);
    c->max_positions=q38_num_int(tc,"max_position_embeddings",0,1,0,INT_MAX);
    c->eos_id=q38_num_int(tc,"eos_token_id",-1,1,INT_MIN,INT_MAX);
    double eps=q38_num(tc,"rms_norm_eps",1e-6,0);
    if(!isfinite(eps)||eps<=0.0||eps>FLT_MAX){fprintf(stderr,"invalid rms_norm_eps\n");exit(1);}
    c->eps=(float)eps;
    jval *rp=q38_obj(tc,"rope_parameters");
    if(rp)q38_require_string(rp,"rope_type","default");
    double theta=rp?q38_num(rp,"rope_theta",10000,0):q38_num(tc,"rope_theta",10000,0);
    if(!isfinite(theta)||theta<=0.0||theta>FLT_MAX){fprintf(stderr,"invalid rope_theta\n");exit(1);}
    c->theta=(float)theta;
    /* M-RoPE: transformers' Qwen4ExpTextRotaryEmbedding and Qwen4MoeTextRotaryEmbedding
     * read rope_parameters.mrope_section with [11, 11, 10] as the default, interleaved
     * (recomposition_frequencies). Read, validated in q38_validate_cfg, used only for a
     * picture's positions. -1 in [0] marks "the config named none". */
    c->mrope_section[0]=-1; c->mrope_section[1]=11; c->mrope_section[2]=10;
    c->mrope_interleaved=1;
    if(rp){
        jval *ms=json_get(rp,"mrope_section");
        c->mrope_interleaved=q38_bool(rp,"mrope_interleaved",1);
        if(ms){
            /* a text-only model never reads these: a malformed one only takes a picture away
             * (mrope_section[0]=-2 is "unusable"; q38_validate_cfg and q38_mmproj_cfg check it) */
            int ok=ms->t==J_ARR&&ms->len==3;
            for(int k=0;ok&&k<3;k++){
                jval *e=ms->kids[k];
                ok=e->t==J_NUM&&isfinite(e->num)&&floor(e->num)==e->num&&e->num>=0&&e->num<=4096;
                if(ok)c->mrope_section[k]=(int)e->num;
            }
            if(!ok){
                fprintf(stderr,"[qwen38] config.json: rope_parameters.mrope_section is not three integers "
                               "in [0,4096]; no image input\n");
                c->mrope_section[0]=-2; c->mrope_section[1]=11; c->mrope_section[2]=10;
            }
        }
    }
    c->hc_count=q38_num_int(tc,"hc_count",4,0,0,INT_MAX);
    c->hc_rank=q38_num_int(tc,"hc_lowrank",320,0,0,INT_MAX);
    c->hc_width=q38_derived_product("hc_width",c->hc_count,c->hidden);
    c->q_heads=q38_num_int(tc,"num_attention_heads",0,1,0,INT_MAX);
    c->kv_heads=q38_num_int(tc,"num_key_value_heads",0,1,0,INT_MAX);
    c->head_dim=q38_num_int(tc,"head_dim",0,1,0,INT_MAX);
    double partial=rp?q38_num(rp,"partial_rotary_factor",q38_num(tc,"partial_rotary_factor",1,0),0):q38_num(tc,"partial_rotary_factor",1,0);
    double rotary_product=(double)c->head_dim*partial;
    if(!isfinite(partial)||!isfinite(rotary_product)||rotary_product<0||
       rotary_product>(double)INT_MAX){
        fprintf(stderr,"[qwen38 config] derived rotary_dim overflows int\n");exit(1);
    }
    /* Upstream Qwen4ExpTextConfig derives this with Python int(), i.e. truncation
     * toward zero rather than rounding to the nearest dimension. */
    c->rotary_dim=(int)rotary_product;
    c->idx_qheads=q38_num_int(tc,"indexer_n_heads",0,1,0,INT_MAX);
    c->idx_kheads=q38_num_int(tc,"indexer_kv_heads",0,1,0,INT_MAX);
    c->idx_dim=q38_num_int(tc,"indexer_head_dim",0,1,0,INT_MAX);
    c->idx_budget=q38_num_int(tc,"indexer_budget",0,1,0,INT_MAX);
    c->idx_ratio=q38_num_int(tc,"indexer_compress_ratio",0,1,0,INT_MAX);
    c->experts=q38_num_int(tc,"num_experts",0,1,0,INT_MAX);
    c->topk=q38_num_int(tc,"num_experts_per_tok",0,1,0,INT_MAX);
    c->inter=q38_num_int(tc,"moe_intermediate_size",0,1,0,INT_MAX);
    c->shared_inter=q38_num_int(tc,"shared_expert_intermediate_size",0,1,0,INT_MAX);
    c->norm_topk=q38_bool(tc,"norm_topk_prob",1);
    c->dn_kheads=q38_num_int(tc,"linear_num_key_heads",0,1,0,INT_MAX);
    c->dn_vheads=q38_num_int(tc,"linear_num_value_heads",0,1,0,INT_MAX);
    c->dn_kdim=q38_num_int(tc,"linear_key_head_dim",0,1,0,INT_MAX);
    c->dn_vdim=q38_num_int(tc,"linear_value_head_dim",0,1,0,INT_MAX);
    c->dn_convk=q38_num_int(tc,"linear_conv_kernel_dim",0,1,0,INT_MAX);
    int dn_qk=q38_derived_product("deltanet_qk",c->dn_kheads,c->dn_kdim);
    dn_qk=q38_derived_product("deltanet_qk_twice",2,dn_qk);
    c->dn_conv_dim=q38_derived_sum("dn_conv_dim",dn_qk,
                                    q38_derived_product("deltanet_v",c->dn_vheads,c->dn_vdim));
    c->ple_dim=q38_num_int(tc,"ple_embed_dim",c->hidden,0,0,INT_MAX);
    c->ple_convk=q38_num_int(tc,"ple_conv_kernel_size",4,0,0,INT_MAX);
    c->ngram_size=q38_num_int(tc,"ngram_size",3,0,0,INT_MAX);
    c->heads_per_ngram=q38_num_int(tc,"heads_per_ngram",8,0,0,INT_MAX);
    c->ngram_heads=(c->ngram_size>0)?q38_derived_product("ngram_heads",c->ngram_size-1,c->heads_per_ngram):0;
    if(c->ngram_heads<=0){fprintf(stderr,"[qwen38 config] derived ngram_heads invalid\n");exit(1);}
    c->ngram_head_dim=c->ple_dim/c->ngram_heads;
    c->ngram_parts=q38_num_int(tc,"split_ngram_parts",1,0,0,INT_MAX);
    c->ple_layer=-1;
    jval *pl=json_get(tc,"ple_layer_ids");
    if(pl&&pl->t==J_ARR&&pl->len){
        if(pl->len!=1||pl->kids[0]->t!=J_NUM){fprintf(stderr,"only one PLE layer is supported\n");exit(1);}
        double raw=pl->kids[0]->num;
        if(!isfinite(raw)||floor(raw)!=raw||raw<1||raw>(double)INT_MAX){
            fprintf(stderr,"config.json: ple_layer_ids[0] must be a positive integer\n");exit(1);
        }
        int one_based=(int)raw;
        c->ple_layer=one_based-1;
    }
    c->is_attn=(uint8_t*)calloc((size_t)c->layers,1);
    jval *lt=json_get(tc,"layer_types");
    if(!lt||lt->t!=J_ARR||lt->len!=c->layers){fprintf(stderr,"config layer_types must have %d entries\n",c->layers);exit(1);}
    for(int i=0;i<c->layers;i++){
        const char *s=lt->kids[i]->t==J_STR?lt->kids[i]->str:NULL;
        if(!s){fprintf(stderr,"invalid layer_types[%d]\n",i);exit(1);}
        if(!strcmp(s,"linear_attention")) c->is_attn[i]=0;
        else if(!strcmp(s,"full_attention")||!strcmp(s,"qwen_sparse_attention")||!strcmp(s,"indexed_attention")) c->is_attn[i]=1;
        else {fprintf(stderr,"unsupported layer type %s\n",s);exit(1);}
    }
    /* The MTP head is described next to the text model (or at the root of a
     * multimodal config). Only read here; q38_mtp_attach decides whether the
     * engine can run it, so a config this engine cannot draft with still
     * loads for plain decoding. */
    {
        jval *at=json_get(tc,"mtp_num_hidden_layers")?tc:root;
        c->mtp_layers=q38_num_int(at,"mtp_num_hidden_layers",0,0,0,64);
        c->mtp_theta=c->theta;
        jval *mc=q38_obj(tc,"mtp"); if(!mc) mc=q38_obj(root,"mtp");
        if(mc){
            double mt=q38_num(mc,"rope_theta",theta,0);
            if(!isfinite(mt)||mt<=0.0||mt>FLT_MAX){fprintf(stderr,"invalid mtp.rope_theta\n");exit(1);}
            c->mtp_theta=(float)mt;
            jval *types=json_get(mc,"layer_types");
            if(types&&types->t==J_ARR)
                for(int i=0;i<types->len;i++){
                    const char *s=types->kids[i]->t==J_STR?types->kids[i]->str:"";
                    /* the head's one layer is an attention layer; anything else is a head this engine does not have */
                    if(strcmp(s,"full_attention")&&strcmp(s,"qwen_sparse_attention")&&strcmp(s,"indexed_attention")) c->mtp_layers=-1;
                }
        }
        jval *dedicated=json_get(tc,"mtp_use_dedicated_embeddings"); if(!dedicated) dedicated=json_get(root,"mtp_use_dedicated_embeddings");
        if(dedicated&&dedicated->t==J_BOOL&&dedicated->boolean) c->mtp_layers=-1;   /* mtp.embed_tokens: not this head */
    }
    /* Vision: opzionale. Un checkpoint di solo testo non ha vision_config, e in
     * quel caso la torre resta spenta invece di rifiutare il modello. La
     * geometria viene dal file, non da costanti qui: una torre di misura diversa
     * deve fallire dicendo cosa non torna, non leggere pesi della misura
     * sbagliata. */
    {
        jval *vc = q38_obj(root, "vision_config");
        /* -1: no placeholder named (an mmproj's tower then takes the tokenizer's <|image_pad|>) */
        {   /* outside a vision_config only an mmproj reads it: an odd value means "none", not a refusal */
            jval *it=json_get(root,"image_token_id");
            c->image_token=(it&&it->t==J_NUM&&isfinite(it->num)&&floor(it->num)==it->num&&
                            it->num>=0&&it->num<=INT_MAX)?(int)it->num:-1;
        }
        if (vc) {
            c->vis_depth      = q38_num_int(vc,"depth",0,1,1,1024);
            c->vis_hidden     = q38_num_int(vc,"hidden_size",0,1,1,65536);
            c->vis_heads      = q38_num_int(vc,"num_heads",0,1,1,1024);
            c->vis_inter      = q38_num_int(vc,"intermediate_size",0,1,1,262144);
            c->vis_patch      = q38_num_int(vc,"patch_size",16,0,1,512);
            c->vis_merge      = q38_num_int(vc,"spatial_merge_size",2,0,1,8);
            c->vis_temporal   = q38_num_int(vc,"temporal_patch_size",2,0,1,8);
            c->vis_in_ch      = q38_num_int(vc,"in_channels",3,0,1,8);
            c->vis_out_hidden = q38_num_int(vc,"out_hidden_size",c->hidden,0,1,65536);
            c->vis_num_pos    = q38_num_int(vc,"num_position_embeddings",0,1,1,1<<20);
            c->image_token    = q38_num_int(root,"image_token_id",-1,0,0,INT_MAX);
        }
    }
    json_free(root); free(buf); free(arena);
}

/* mrope_section usable for a picture: unnamed (-1: the [11, 11, 10] default, t takes the
 * rest), or named and covering every rotary frequency; -2 marks a malformed one */
static int q38_mrope_covers(const Cfg *c) {
    if(c->mrope_section[0]==-1) return 1;
    return c->mrope_section[0]>=0&&
           2*(c->mrope_section[0]+c->mrope_section[1]+c->mrope_section[2])==c->rotary_dim;
}
#define Q38_NEED(x,...) do{if(!(x)){fprintf(stderr,"[qwen38 config] ");fprintf(stderr,__VA_ARGS__);fprintf(stderr," -- refusing\n");exit(1);}}while(0)
static void q38_validate_cfg(const Cfg *c) {
    Q38_NEED(c->hidden>0&&c->hidden<=65536,"hidden_size=%d",c->hidden);
    if (c->vis_depth) {
        /* La torre proietta direttamente nello spazio del testo: se le due
         * dimensioni non coincidono i token immagine finirebbero nel posto
         * giusto con i numeri sbagliati, che e' peggio di un rifiuto. */
        Q38_NEED(c->vis_out_hidden==c->hidden,
                 "vision out_hidden_size=%d but text hidden_size=%d",
                 c->vis_out_hidden,c->hidden);
        Q38_NEED(c->vis_hidden%c->vis_heads==0,
                 "vision hidden_size=%d not divisible by num_heads=%d",
                 c->vis_hidden,c->vis_heads);
        Q38_NEED(c->image_token>=0&&c->image_token<c->vocab,
                 "image_token_id=%d outside vocabulary",c->image_token);
        Q38_NEED(c->mrope_interleaved,
                 "rope_parameters.mrope_interleaved=false (sectioned M-RoPE) is not this tower's layout");
        /* a named mrope_section splits the rotary frequencies between the three axes: all of
         * them, or a picture's rows would rotate by positions transformers does not use.
         * Checked only with a tower: a text-only checkpoint never reads it. */
        Q38_NEED(q38_mrope_covers(c),
                 "rope_parameters.mrope_section [%d, %d, %d] does not cover rotary_dim=%d",
                 c->mrope_section[0],c->mrope_section[1],c->mrope_section[2],c->rotary_dim);
    }
    Q38_NEED(c->layers>0&&c->layers<=Q38_MAX_LAYERS,"layers=%d",c->layers);
    Q38_NEED(c->vocab>0&&c->max_positions>0&&
             c->max_positions<=QWEN38_ATTN_MAX_CTX,"vocab/context invalid");
    Q38_NEED(isfinite(c->eps)&&c->eps>0.f&&isfinite(c->theta)&&c->theta>0.f,"RoPE/norm constants invalid");
    Q38_NEED(c->eos_id>=0&&c->eos_id<c->vocab,"eos=%d",c->eos_id);
    Q38_NEED(c->hc_count>1&&c->hc_count<=16&&c->hc_rank>0&&
             c->hc_rank<=65536&&c->hc_width>0,"gated residual dimensions invalid");
    Q38_NEED(c->q_heads>0&&c->kv_heads>0&&c->q_heads%c->kv_heads==0,"attention heads invalid");
    Q38_NEED(c->head_dim>0&&c->rotary_dim>0&&!(c->rotary_dim&1)&&c->rotary_dim<=c->head_dim,"RoPE dimensions invalid");
    Q38_NEED(c->head_dim<=INT_MAX/2&&c->q_heads<=INT_MAX/(2*c->head_dim)&&
             c->kv_heads<=INT_MAX/c->head_dim,"attention projection dimensions overflow");
    Q38_NEED(c->idx_qheads>0&&c->idx_kheads==1&&c->idx_dim>=c->rotary_dim,"indexer dimensions invalid");
    Q38_NEED(c->idx_ratio>0&&c->idx_budget>0&&c->idx_budget%c->idx_ratio==0&&
             c->idx_budget<=INT_MAX-c->idx_ratio+1,"indexer budget invalid");
    Q38_NEED(c->idx_qheads<INT_MAX&&c->idx_qheads<=INT_MAX/c->idx_dim-c->idx_kheads,
             "indexer projection dimensions overflow");
    Q38_NEED(c->experts>0&&c->experts<=Q38_MAX_EXPERTS,"experts=%d",c->experts);
    Q38_NEED(c->topk>0&&c->topk<=Q38_MAX_TOPK&&c->topk<=c->experts,"topk=%d",c->topk);
    Q38_NEED(c->inter<=INT_MAX/2,"expert projection dimensions overflow");
    Q38_NEED(c->inter>0&&c->shared_inter>0,"MoE widths invalid");
    Q38_NEED(c->dn_vheads>0&&c->dn_kheads>0&&c->dn_vheads%c->dn_kheads==0,"DeltaNet heads invalid");
    Q38_NEED(c->dn_kdim>0&&c->dn_vdim>0&&c->dn_vdim<=512&&c->dn_convk>=2&&c->dn_conv_dim>0&&
             c->dn_vdim<=INT_MAX/c->dn_vheads&&c->dn_kdim<=INT_MAX/c->dn_vdim,
             "DeltaNet dimensions invalid");
    Q38_NEED((uint64_t)c->dn_vheads<=SIZE_MAX/sizeof(float)/(uint64_t)c->dn_kdim/(uint64_t)c->dn_vdim&&
             (uint64_t)c->dn_conv_dim<=SIZE_MAX/sizeof(float)/(uint64_t)(c->dn_convk-1),
             "DeltaNet state dimensions overflow");
    Q38_NEED(c->ngram_size==3&&c->ngram_heads>0&&c->ngram_heads<=64&&
             c->ple_dim>0&&c->ple_dim%c->ngram_heads==0&&
             c->ngram_head_dim>0&&c->ngram_head_dim<=512&&
             c->ple_convk>=2&&c->ple_convk<=INT_MAX/c->ngram_size,
             "PLE dimensions invalid");
    Q38_NEED((uint64_t)c->hc_width<=SIZE_MAX/sizeof(float)/(uint64_t)(c->ple_convk-1)/(uint64_t)c->ngram_size,
             "PLE state dimensions overflow");
    Q38_NEED(c->ngram_parts>0&&c->ngram_parts<=Q38_MAX_PLE_PARTS,"PLE parts=%d",c->ngram_parts);
    Q38_NEED(c->ple_layer>=0&&c->ple_layer<c->layers,"PLE layer=%d",c->ple_layer);
}

/* GGUF mode: the GGUF layer of a checkpoint layer name, *off where its suffix starts:
 * model.layers.N. is blk.N, the MTP head's mtp.layers.0. is blk.<layers>; -1 otherwise. */
static int q38_gg_layer(const char *hf,int *off) {
    int L=-1,n=0;
    if(sscanf(hf,"model.layers.%d.%n",&L,&n)==1&&L>=0&&n){*off=n;return L;}
    if(g_q38_gg_mtp_layer>=0&&!strncmp(hf,"mtp.layers.0.",13)){*off=13;return g_q38_gg_mtp_layer;}
    return -1;
}

/* GGUF mode: the tensor a checkpoint name is in the file, by llama.cpp's qwen4exp names;
 * *norm: a norm the file stores as 1 + w. The routed experts and the indexer's fused
 * projection have loaders of their own. */
static const char *q38_gg_name(const char *hf,char *out,size_t cap,int *norm) {
    static const struct { const char *hf,*gg; int norm; } top[]={
        {"model.embed_tokens.weight","token_embd.weight",0},
        {"lm_head.weight","output.weight",0},
        {"model.hyper_connection_mixer.hc_norm.weight","output_hc_norm.weight",1},
        {"model.hyper_connection_mixer.input_mix_weight_down.weight","output_hc_down.weight",0},
        {"model.hyper_connection_mixer.input_mix_weight_up.weight","output_hc_up.weight",0},
    };
    static const struct { const char *hf,*gg; int norm; } lay[]={
        {"attn_hyper_connection.block_inject_weight.weight","hc_attn_inject.weight",0},
        {"attn_hyper_connection.hc_norm.weight","hc_attn_norm.weight",1},
        {"attn_hyper_connection.input_mix_weight_down.weight","hc_attn_down.weight",0},
        {"attn_hyper_connection.input_mix_weight_up.weight","hc_attn_up.weight",0},
        {"mlp_hyper_connection.block_inject_weight.weight","hc_ffn_inject.weight",0},
        {"mlp_hyper_connection.hc_norm.weight","hc_ffn_norm.weight",1},
        {"mlp_hyper_connection.input_mix_weight_down.weight","hc_ffn_down.weight",0},
        {"mlp_hyper_connection.input_mix_weight_up.weight","hc_ffn_up.weight",0},
        {"linear_attn.A_log","ssm_a",0},
        {"linear_attn.conv1d.weight","ssm_conv1d.weight",0},
        {"linear_attn.dt_bias","ssm_dt.bias",0},
        {"linear_attn.in_proj_a.weight","ssm_alpha.weight",0},
        {"linear_attn.in_proj_b.weight","ssm_beta.weight",0},
        {"linear_attn.in_proj_qkv.weight","attn_qkv.weight",0},
        {"linear_attn.in_proj_z.weight","attn_gate.weight",0},
        {"linear_attn.norm.weight","ssm_norm.weight",0},
        {"linear_attn.out_proj.weight","ssm_out.weight",0},
        {"mlp.gate.weight","ffn_gate_inp.weight",0},
        {"mlp.shared_expert.gate_proj.weight","ffn_gate_shexp.weight",0},
        {"mlp.shared_expert.up_proj.weight","ffn_up_shexp.weight",0},
        {"mlp.shared_expert.down_proj.weight","ffn_down_shexp.weight",0},
        {"mlp.shared_expert_gate.weight","ffn_gate_inp_shexp.weight",0},
        {"ple.conv1d.weight","ple_conv1d.weight",0},
        {"ple.key_proj.weight","ple_key.weight",0},
        {"ple.value_proj.weight","ple_value.weight",0},
        {"ple.norm_conv.weight","ple_norm_conv.weight",1},
        {"ple.norm_key.weight","ple_norm_key.weight",1},
        {"ple.norm_query.weight","ple_norm_query.weight",1},
        {"self_attn.indexer.k_layernorm.weight","indexer.k_norm.weight",1},
        {"self_attn.indexer.q_layernorm.weight","indexer.q_norm.weight",1},
        {"self_attn.k_norm.weight","attn_k_norm.weight",1},
        {"self_attn.q_norm.weight","attn_q_norm.weight",1},
        {"self_attn.q_proj.weight","attn_q.weight",0},
        {"self_attn.k_proj.weight","attn_k.weight",0},
        {"self_attn.v_proj.weight","attn_v.weight",0},
        {"self_attn.o_proj.weight","attn_output.weight",0},
    };
    static const struct { const char *hf,*gg; int norm; } head[]={   /* the MTP head, around its layer */
        {"mtp.pre_fc_norm_embedding.weight","nextn.enorm.weight",1},
        {"mtp.pre_fc_norm_hidden.weight","nextn.hnorm.weight",1},
        {"mtp.hyper_connection_mixer.hc_norm.weight","nextn.hc_head_norm.weight",1},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight","nextn.hc_head_down.weight",0},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight","nextn.hc_head_up.weight",0},
    };
    *norm=0;
    for(size_t i=0;i<sizeof top/sizeof *top;i++)
        if(!strcmp(hf,top[i].hf)){*norm=top[i].norm;snprintf(out,cap,"%s",top[i].gg);return out;}
    if(g_q38_gg_mtp_layer>=0)
        for(size_t i=0;i<sizeof head/sizeof *head;i++)
            if(!strcmp(hf,head[i].hf)){*norm=head[i].norm;snprintf(out,cap,"blk.%d.%s",g_q38_gg_mtp_layer,head[i].gg);return out;}
    int off=0,L=q38_gg_layer(hf,&off);
    if(L<0)return NULL;
    if(!strcmp(hf+off,"ple.ple_embedding.ngram_embedding.weight")){snprintf(out,cap,"per_layer_token_embd.weight");return out;}
    for(size_t i=0;i<sizeof lay/sizeof *lay;i++)
        if(!strcmp(hf+off,lay[i].hf)){*norm=lay[i].norm;snprintf(out,cap,"blk.%d.%s",L,lay[i].gg);return out;}
    return NULL;
}
/* the file a tensor was read from: the model's GGUF or the MTP head's */
static const gguf_ctx *q38_gg_ctx_of(const gguf_tensor *t) {
    if(g_q38gg_mtp.t&&t>=g_q38gg_mtp.t&&t<g_q38gg_mtp.t+g_q38gg_mtp.n_tensors)return &g_q38gg_mtp;
    return &g_q38gg;
}
/* a GGUF name, marked used: the model's file first, then the MTP head's */
static const gguf_tensor *q38_gg_find(const char *gg) {
    const gguf_tensor *t=gguf_mark(&g_q38gg,gg);
    if(!t&&g_q38gg_mtp.t)t=gguf_mark(&g_q38gg_mtp,gg);
    return t;
}
static const gguf_tensor *q38_gg(const char *hf,int *norm) {
    char nm[256]; int dummy; const char *g=q38_gg_name(hf,nm,sizeof nm,norm?norm:&dummy);
    return g?q38_gg_find(g):NULL;
}
static int64_t q38_gg_numel(const gguf_tensor *t) { return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3]; }
/* Q38_DIRECT=0: an expert's read (64 KiB or more) through the page cache, as before. On, past
 * it (gguf_read_direct): read once from the disk, a buffered copy of it only takes room the RAM
 * cache and the host pool need, and under a RAM cap (a cgroup counts the page cache) the kernel
 * reclaims and refaults it around the engine's threads, as G53_DIRECT measured for GLM-5.3. */
static int q38_direct(void) {
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_DIRECT");on=e&&*e?atoi(e)!=0:1;}
    return on;
}
static void q38_gg_read(const gguf_tensor *t,void *dst,int64_t off,int64_t n) {
    const gguf_ctx *g=q38_gg_ctx_of(t);
    int r=n>=65536&&q38_direct()?gguf_read_direct(g,t,dst,off,n):gguf_read(g,t,dst,off,n);
    if(r){fprintf(stderr,"GGUF %s: read failed\n",t->name);exit(1);}
}
static void q38_gg_read_f32(const gguf_tensor *t,float *dst) {
    if(gguf_read_f32(q38_gg_ctx_of(t),t,dst)){fprintf(stderr,"GGUF %s: read failed (type %s)\n",t->name,gq_type_name(t->type));exit(1);}
}
/* The type a matrix of a GGUF block type is held in for the CPU: its rows interleaved by 16
 * (gq_r16_*, GQ_*_R16), the same bytes or a few percent more, on an AVX2 or AVX-512 build, when
 * the type has that form and the matrix whole groups; else the file's rows. Q38_ILV16=0
 * keeps the file's rows, as GQ_EXACT=1 does. */
static int q38_gg_held_type(int type,int rows,int cols) {
#ifdef GQ_R16_ON
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_ILV16");on=!(e&&!strcmp(e,"0"))&&!gq_exact_mode();}
    const int r=gq_r16_of(type);
    if(on&&r>=0&&rows%16==0&&cols%GQ_TYPES[type].blck==0)return r;
#else
    (void)rows;(void)cols;
#endif
    return type;
}
/* A matrix [rows][cols] from the GGUF: f32/f16 as f32, bf16 as bf16, any other ggml
 * type as its blocks (Q38_WEIGHT_GGML; with `held`, in q38_gg_held_type's form). `parts`
 * tensors of the same type are stacked by rows (the indexer's q and k projections). */
static Q38Weight q38_gg_weight_parts(Model *m,const gguf_tensor *const *parts,int n,int rows,int cols,int held) {
    Q38Weight w={0}; int64_t have=0; int type=parts[0]->type;
    for(int i=0;i<n;i++){
        const gguf_tensor *t=parts[i];
        if(t->type!=type||t->ne[0]!=cols||t->ne[2]*t->ne[3]!=1){
            fprintf(stderr,"GGUF %s: [%lld x %lld] %s, expected rows of %d of %s\n",t->name,(long long)t->ne[1],
                    (long long)t->ne[0],gq_type_name(t->type),cols,gq_type_name(type));exit(1);
        }
        have+=t->ne[1];
    }
    if(have!=rows){fprintf(stderr,"GGUF %s: %lld rows, expected %d\n",parts[0]->name,(long long)have,rows);exit(1);}
    if(type==GQ_F32||type==GQ_F16||(type==GQ_BF16&&!m->native_bf16)){
        q38_weight_reserve(&w,Q38_WEIGHT_F32,rows,cols);
        float *p=(float*)w.data;
        for(int i=0;i<n;i++){
            q38_gg_read_f32(parts[i],p);
            p+=parts[i]->ne[1]*cols;
        }
    } else if(type==GQ_BF16){
        q38_weight_reserve(&w,Q38_WEIGHT_BF16,rows,cols);
        uint8_t *p=(uint8_t*)w.data;
        for(int i=0;i<n;i++){q38_gg_read(parts[i],p,0,parts[i]->nbytes);p+=parts[i]->nbytes;}
    } else if(gq_blk_decoder(type)){
        int64_t rb=gq_row_bytes(type,cols);
        w.data=malloc((size_t)(rb*rows)); if(!w.data){fprintf(stderr,"OOM GGUF weight\n");exit(1);}
        uint8_t *p=(uint8_t*)w.data;
        for(int i=0;i<n;i++){q38_gg_read(parts[i],p,0,parts[i]->nbytes);p+=parts[i]->nbytes;}
        const int ht=held?q38_gg_held_type(type,rows,cols):type;
        if(ht!=type){   /* interleaved by 16 for the CPU's kernels */
            const int64_t hb=gq_row_bytes(ht,cols); uint8_t *h=(uint8_t*)malloc((size_t)(hb*rows));
            if(!h){fprintf(stderr,"OOM GGUF weight\n");exit(1);}
            #pragma omp parallel for schedule(static)
            for(int g=0;g<rows/16;g++)gq_r16_pack(ht,h+(int64_t)g*16*hb,(const uint8_t*)w.data+(int64_t)g*16*rb,16,cols);
            free(w.data);w.data=h;type=ht;
        }
        w.kind=Q38_WEIGHT_GGML;w.gq_type=type;w.rows=rows;w.cols=cols;w.elements=(int64_t)rows*cols;w.owns_data=1;
    } else {fprintf(stderr,"GGUF %s: type %s is not supported\n",parts[0]->name,gq_type_name(type));exit(1);}
    m->resident_weight_bytes+=q38_weight_bytes(&w);
    return w;
}
/* Columns [col0, col0+cols) of every row of t (rows x 2*cols): the MTP head's fc_embedding
 * and fc_hidden, the two halves of nextn.eh_proj. A block type splits on a block boundary
 * (cols a multiple of its block); f32/f16/bf16 are kept as f32. */
static Q38Weight q38_gg_weight_cols(Model *m,const gguf_tensor *t,int rows,int cols,int col0) {
    Q38Weight w={0}; int type=t->type; int64_t full=t->ne[0];
    if(full!=2*(int64_t)cols||t->ne[1]!=rows||t->ne[2]*t->ne[3]!=1||(col0!=0&&col0!=cols)){
        fprintf(stderr,"GGUF %s: [%lld x %lld], expected [%d x %d]\n",t->name,(long long)t->ne[1],(long long)full,rows,2*cols);exit(1);
    }
    if(type==GQ_F32||type==GQ_F16||type==GQ_BF16){
        float *all=falloc((int64_t)rows*full); q38_gg_read_f32(t,all);
        q38_weight_reserve(&w,Q38_WEIGHT_F32,rows,cols);
        for(int r=0;r<rows;r++)memcpy((float*)w.data+(int64_t)r*cols,all+(int64_t)r*full+col0,(size_t)cols*sizeof(float));
        free(all);
    } else if(gq_blk_decoder(type)){
        int64_t rbf=gq_row_bytes(type,full),rbh=gq_row_bytes(type,cols);
        if(rbh<=0||rbf!=2*rbh){fprintf(stderr,"GGUF %s: %s does not split at column %d\n",t->name,gq_type_name(type),cols);exit(1);}
        uint8_t *all=(uint8_t*)malloc((size_t)(rbf*rows)); w.data=malloc((size_t)(rbh*rows));
        if(!all||!w.data){fprintf(stderr,"OOM GGUF weight\n");exit(1);}
        q38_gg_read(t,all,0,rbf*rows);
        for(int r=0;r<rows;r++)memcpy((uint8_t*)w.data+(int64_t)r*rbh,all+(int64_t)r*rbf+(col0?rbh:0),(size_t)rbh);
        free(all);
        w.kind=Q38_WEIGHT_GGML;w.gq_type=type;w.rows=rows;w.cols=cols;w.elements=(int64_t)rows*cols;w.owns_data=1;
    } else {fprintf(stderr,"GGUF %s: type %s is not supported\n",t->name,gq_type_name(type));exit(1);}
    m->resident_weight_bytes+=q38_weight_bytes(&w);
    return w;
}
/* Rows [row0, row0+rows) of a 2D GGUF tensor [ne1 x cols]: supports fused GGUF tensors
 * emitted by newer llama.cpp converters for Qwen4-MoE / Qwen4-Exp (hc_attn_down_inject,
 * hc_ffn_down_inject, attn_qkv_gate, ssm_beta_alpha). */
static Q38Weight q38_gg_weight_rows(Model *m,const gguf_tensor *t,int row0,int rows,int cols,int held) {
    Q38Weight w={0}; int type=t->type;
    if(t->ne[0]!=cols||t->ne[2]*t->ne[3]!=1||row0<0||rows<=0||(int64_t)row0+rows>t->ne[1]){
        fprintf(stderr,"GGUF %s: [%lld x %lld], cannot slice rows [%d..%d) x %d\n",t->name,
                (long long)t->ne[1],(long long)t->ne[0],row0,row0+rows,cols);exit(1);
    }
    int64_t rb=gq_row_bytes(type,cols);
    if(rb<=0){fprintf(stderr,"GGUF %s: type %s is not supported\n",t->name,gq_type_name(type));exit(1);}
    int64_t off=(int64_t)row0*rb, nbytes=(int64_t)rows*rb;
    if(type==GQ_F32||type==GQ_F16||(type==GQ_BF16&&!m->native_bf16)){
        q38_weight_reserve(&w,Q38_WEIGHT_F32,rows,cols);
        if(type==GQ_F32){
            q38_gg_read(t,w.data,off,nbytes);
        } else {
            uint8_t *raw=(uint8_t*)malloc((size_t)nbytes);
            if(!raw){fprintf(stderr,"OOM GGUF weight slice\n");exit(1);}
            q38_gg_read(t,raw,off,nbytes);
            for(int r=0;r<rows;r++){
                if(gq_dequant_row(type,raw+(int64_t)r*rb,(float*)w.data+(int64_t)r*cols,cols)){
                    fprintf(stderr,"GGUF %s: dequant failed (%s)\n",t->name,gq_type_name(type));exit(1);
                }
            }
            free(raw);
        }
    } else if(type==GQ_BF16){
        q38_weight_reserve(&w,Q38_WEIGHT_BF16,rows,cols);
        q38_gg_read(t,w.data,off,nbytes);
    } else if(gq_blk_decoder(type)){
        w.data=malloc((size_t)nbytes); if(!w.data){fprintf(stderr,"OOM GGUF weight slice\n");exit(1);}
        q38_gg_read(t,w.data,off,nbytes);
        const int ht=held?q38_gg_held_type(type,rows,cols):type;
        if(ht!=type){
            const int64_t hb=gq_row_bytes(ht,cols); uint8_t *h=(uint8_t*)malloc((size_t)(hb*rows));
            if(!h){fprintf(stderr,"OOM GGUF weight slice\n");exit(1);}
            #pragma omp parallel for schedule(static)
            for(int g=0;g<rows/16;g++)gq_r16_pack(ht,h+(int64_t)g*16*hb,(const uint8_t*)w.data+(int64_t)g*16*rb,16,cols);
            free(w.data);w.data=h;type=ht;
        }
        w.kind=Q38_WEIGHT_GGML;w.gq_type=type;w.rows=rows;w.cols=cols;w.elements=(int64_t)rows*cols;w.owns_data=1;
    } else {fprintf(stderr,"GGUF %s: type %s is not supported\n",t->name,gq_type_name(type));exit(1);}
    m->resident_weight_bytes+=q38_weight_bytes(&w);
    return w;
}
static Q38Weight q38_gg_weight(Model *m,const char *name,int rows,int cols) {
    const gguf_tensor *parts[2]; int n=1;
    int off=0,L=q38_gg_layer(name,&off);
    if(g_q38_gg_mtp_layer>=0&&(!strcmp(name,"mtp.fc_embedding.weight")||!strcmp(name,"mtp.fc_hidden.weight"))){
        char eh[96]; snprintf(eh,sizeof eh,"blk.%d.nextn.eh_proj.weight",g_q38_gg_mtp_layer);
        const gguf_tensor *t=q38_gg_find(eh);
        if(!t){fprintf(stderr,"GGUF: no %s for %s\n",eh,name);exit(1);}
        return q38_gg_weight_cols(m,t,rows,cols,strcmp(name,"mtp.fc_hidden.weight")?0:cols);   /* [embedding | hidden] */
    }
    if(L>=0&&!strcmp(name+off,"self_attn.indexer.index_qk_proj.weight")){
        char a[96],b[96]; snprintf(a,sizeof a,"blk.%d.indexer.q_proj.weight",L); snprintf(b,sizeof b,"blk.%d.indexer.k_proj.weight",L);
        parts[0]=q38_gg_find(a); parts[1]=q38_gg_find(b); n=2;
        if(!parts[0]||!parts[1]){fprintf(stderr,"GGUF: missing %s or %s\n",a,b);exit(1);}
    } else {
        parts[0]=q38_gg(name,NULL);
        if(!parts[0]&&L>=0){
            /* Newer llama.cpp Qwen4 GGUFs fuse down+inject, qkv+gate, and beta+alpha along rows. */
            const Cfg *c=&m->c; const char *s=name+off;
            const char *fused=NULL; int row0=0;
            if(!strcmp(s,"attn_hyper_connection.input_mix_weight_down.weight")){fused="hc_attn_down_inject.weight";row0=0;}
            else if(!strcmp(s,"attn_hyper_connection.block_inject_weight.weight")){fused="hc_attn_down_inject.weight";row0=c->hc_rank;}
            else if(!strcmp(s,"mlp_hyper_connection.input_mix_weight_down.weight")){fused="hc_ffn_down_inject.weight";row0=0;}
            else if(!strcmp(s,"mlp_hyper_connection.block_inject_weight.weight")){fused="hc_ffn_down_inject.weight";row0=c->hc_rank;}
            else if(!strcmp(s,"linear_attn.in_proj_qkv.weight")){fused="attn_qkv_gate.weight";row0=0;}
            else if(!strcmp(s,"linear_attn.in_proj_z.weight")){fused="attn_qkv_gate.weight";row0=c->dn_conv_dim;}
            else if(!strcmp(s,"linear_attn.in_proj_b.weight")){fused="ssm_beta_alpha.weight";row0=0;}
            else if(!strcmp(s,"linear_attn.in_proj_a.weight")){fused="ssm_beta_alpha.weight";row0=c->dn_vheads;}
            if(fused){
                char fn[96]; snprintf(fn,sizeof fn,"blk.%d.%s",L,fused);
                const gguf_tensor *ft=q38_gg_find(fn);
                if(ft) return q38_gg_weight_rows(m,ft,row0,rows,cols,1);
            }
        }
        if(!parts[0]){fprintf(stderr,"GGUF: no tensor for %s\n",name);exit(1);}
    }
    /* the embedding is read a row at a time: its file rows */
    return q38_gg_weight_parts(m,parts,n,rows,cols,!strstr(name,"embed_tokens"));
}

static float *q38_load_tensor(Model *m,const char *name,int64_t want) {
    if(g_q38_gguf){
        int norm=0; const gguf_tensor *t=q38_gg(name,&norm);
        if(!t){fprintf(stderr,"GGUF: no tensor for %s\n",name);exit(1);}
        if(q38_gg_numel(t)!=want){fprintf(stderr,"GGUF %s: %lld elements, expected %lld\n",t->name,(long long)q38_gg_numel(t),(long long)want);exit(1);}
        float *p=falloc(want);
        q38_gg_read_f32(t,p);
        if(norm)for(int64_t i=0;i<want;i++)p[i]-=1.f;
        return p;
    }
    st_tensor *t=st_find(&m->S,name);
    if(!t){fprintf(stderr,"missing %s\n",name);exit(1);}
    if(t->numel!=want){fprintf(stderr,"%s: %lld elements, expected %lld\n",name,(long long)t->numel,(long long)want);exit(1);}
    float *p=falloc(want); st_read_f32(&m->S,name,p,1); return p;
}

static int q38_env_bool(const char *name,int default_value) {
    const char *value=getenv(name);if(!value||!*value)return default_value;
    if(value[0]=='0'&&!value[1])return 0;
    if(value[0]=='1'&&!value[1])return 1;
    fprintf(stderr,"%s must be exactly 0 or 1\n",name);exit(1);
}

static Q38Weight q38_load_weight(Model *m,const char *name,int rows,int cols) {
    if(g_q38_gguf){
        Q38Weight w=q38_gg_weight(m,name,rows,cols);
#ifdef COLI_VULKAN
        w.vk_res=1;   /* as below: its rows may live on the device (a block type's on the dense chain only) */
        w.vk_name=strdup(name);
        if(!w.vk_name){fprintf(stderr,"OOM weight name\n");exit(1);}
#endif
        return w;
    }
    st_tensor *tensor=st_find(&m->S,name);Q38Weight weight={0};
    if(!tensor){fprintf(stderr,"missing %s\n",name);exit(1);}
    if(tensor->rank!=2||tensor->shape[0]!=rows||tensor->shape[1]!=cols||
       tensor->numel!=(int64_t)rows*cols){
        fprintf(stderr,"%s: invalid matrix shape, expected [%d,%d]\n",name,rows,cols);exit(1);
    }
    if(tensor->dtype==0&&m->native_bf16){
        if(q38_tc_try_load(name,rows,cols,&weight.q8,&weight.q8sc)){
            weight.kind=Q38_WEIGHT_BF16; weight.rows=rows; weight.cols=cols;
            weight.elements=(int64_t)rows*cols;
            weight.data=NULL; weight.owns_data=0; weight.src=tensor->name;
            __atomic_fetch_add(&m->resident_weight_bytes,(uint64_t)((size_t)rows*cols+(size_t)rows*sizeof(float)),__ATOMIC_RELAXED);
#ifdef COLI_VULKAN
            weight.vk_res=1; weight.vk_name=strdup(name);
            if(!weight.vk_name){fprintf(stderr,"OOM weight name\n");exit(1);}
#endif
            return weight;
        }
        q38_weight_reserve(&weight,Q38_WEIGHT_BF16,rows,cols);
        if(tensor->nbytes!=weight.elements*(int64_t)sizeof(uint16_t)){
            fprintf(stderr,"%s: invalid BF16 byte count\n",name);exit(1);
        }
        st_read_raw_cap(&m->S,name,weight.data,tensor->nbytes,1);
    } else {
        if(tensor->dtype<0||tensor->dtype>2){
            fprintf(stderr,"%s: unsupported resident dtype %s\n",name,st_dtype_name(tensor->dtype));exit(1);
        }
        q38_weight_reserve(&weight,Q38_WEIGHT_F32,rows,cols);
        st_read_f32(&m->S,name,(float*)weight.data,1);
    }
    __atomic_fetch_add(&m->resident_weight_bytes, q38_weight_bytes(&weight), __ATOMIC_RELAXED);
    weight.src=tensor->name;
#ifdef COLI_VULKAN
    weight.vk_res=1;   /* resident for the life of the model: its rows may live on the device */
    weight.vk_name=strdup(name);   /* to read it back if the device ends up holding it alone */
    if(!weight.vk_name){fprintf(stderr,"OOM weight name\n");exit(1);}
#endif
    return weight;
}

/* A layer's tensor name. Index c.layers is the MTP head's decoder layer,
 * which the checkpoint keeps as <mtp>.layers.0. */
static void q38_name(Model *m,char *out,size_t cap,int layer,const char *suffix) {
    if(layer==m->c.layers&&m->mtp_prefix[0]) snprintf(out,cap,"%s.layers.0.%s",m->mtp_prefix,suffix);
    else snprintf(out,cap,"%s.layers.%d.%s",m->prefix,layer,suffix);
}

static void q38_load_gr_at(Model *m,GatedResidual *g,const char *base,int inject) {
    Cfg *c=&m->c; char nm[384];
    snprintf(nm,sizeof nm,"%s.hc_norm.weight",base); g->norm=q38_load_tensor(m,nm,c->hc_width);
    snprintf(nm,sizeof nm,"%s.input_mix_weight_down.weight",base); g->down=q38_load_weight(m,nm,c->hc_rank,c->hc_width);
    snprintf(nm,sizeof nm,"%s.input_mix_weight_up.weight",base); g->up=q38_load_weight(m,nm,c->hc_width,c->hc_rank);
    if(inject){snprintf(nm,sizeof nm,"%s.block_inject_weight.weight",base);g->inject=q38_load_weight(m,nm,c->hc_count,c->hc_width);}
}

static void q38_load_gr(Model *m,GatedResidual *g,int layer,const char *kind,int inject) {
    char base[320];
    if(layer>=0) q38_name(m,base,sizeof base,layer,kind); else snprintf(base,sizeof base,"%s.hyper_connection_mixer",m->prefix);
    q38_load_gr_at(m,g,base,inject);
}

/* A head's rows are [offset, offset+vocab): q38_hash_row takes a remainder by the
 * vocab size and adds the offset, so both are checked before either is used. */
static void q38_need_ple_heads(const Model *m) {
    for(int h=0;h<m->c.ngram_heads;h++)
        Q38_NEED(m->ple_head_vocab[h]>0&&m->ple_head_offset[h]>=0&&
                 m->ple_head_vocab[h]<=INT64_MAX-m->ple_head_offset[h],
                 "invalid PLE head range %d",h);
}
static void q38_load_ple(Model *m,Layer *l) {
    Cfg *c=&m->c; int i=c->ple_layer; char nm[320];
    q38_name(m,nm,sizeof nm,i,"ple.key_proj.weight");l->ple_key=q38_load_weight(m,nm,c->hc_width,c->ple_dim);
    q38_name(m,nm,sizeof nm,i,"ple.value_proj.weight");l->ple_value=q38_load_weight(m,nm,c->hidden,c->ple_dim);
    #define PL(field,suf,n) q38_name(m,nm,sizeof nm,i,"ple." suf); l->field=q38_load_tensor(m,nm,(n))
    PL(ple_norm_key,"norm_key.weight",c->hc_width);PL(ple_norm_query,"norm_query.weight",c->hc_width);
    PL(ple_norm_conv,"norm_conv.weight",c->hc_width);PL(ple_conv,"conv1d.weight",(int64_t)c->hc_width*c->ple_convk);
    #undef PL
    const char *bufs[]={"layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets"};
    int64_t *dsts[]={m->ple_multipliers,m->ple_head_vocab,m->ple_head_offset};
    int counts[]={c->ngram_size,c->ngram_heads,c->ngram_heads};
    if(g_q38_gguf){   /* the hash constants are metadata, the table one tensor */
        const char *keys[]={"qwen4exp.ple.layer_multipliers","qwen4exp.ple.head_vocab_sizes","qwen4exp.ple.head_offsets"};
        const char *alt[] ={"qwen4moe.ple.layer_multipliers","qwen4moe.ple.head_vocab_sizes","qwen4moe.ple.head_offsets"};
        for(int b=0;b<3;b++){
            const gguf_kv *kv=gguf_get(&g_q38gg,keys[b]);
            if(!kv) kv=gguf_get(&g_q38gg,alt[b]);
            Q38_NEED(kv&&kv->type==GGUF_T_ARRAY&&(int64_t)kv->n==counts[b]&&
                     (kv->atype==GGUF_T_I64||kv->atype==GGUF_T_U64),"GGUF: %s missing or not %d 64-bit integers",keys[b],counts[b]);
            memcpy(dsts[b],kv->arr,(size_t)counts[b]*8);
        }
        q38_need_ple_heads(m);
        Q38_NEED(!gguf_find(&g_q38gg,"per_layer_token_embd.scale"),
                 "GGUF carries per_layer_token_embd.scale; the PLE reader applies no weight scale");
        const gguf_tensor *t=gguf_mark(&g_q38gg,"per_layer_token_embd.weight");
        Q38_NEED(t&&t->ne[0]==c->ngram_head_dim&&t->ne[2]*t->ne[3]==1,"GGUF: per_layer_token_embd missing or not rows of %d",c->ngram_head_dim);
        m->ple_gg=t; m->ple_part_count=1; m->ple_part_start[0]=0; m->ple_part_start[1]=t->ne[1];
        m->ple_weight_scale=1.f;
        int64_t need=0; for(int h=0;h<c->ngram_heads;h++) if(m->ple_head_offset[h]+m->ple_head_vocab[h]>need) need=m->ple_head_offset[h]+m->ple_head_vocab[h];
        Q38_NEED(t->ne[1]>=need,"PLE table rows %lld < required %lld",(long long)t->ne[1],(long long)need);
        return;
    }
    for(int b=0;b<3;b++){
        q38_name(m,nm,sizeof nm,i,"ple.ple_embedding."); strncat(nm,bufs[b],sizeof(nm)-strlen(nm)-1);
        st_tensor *t=st_find(&m->S,nm); if(!t||t->dtype!=6||t->numel!=counts[b]){fprintf(stderr,"invalid %s\n",nm);exit(1);}
        st_read_raw_cap(&m->S,nm,dsts[b],(int64_t)counts[b]*8,1);
    }
    q38_need_ple_heads(m);
    m->ple_part_count=0; m->ple_part_start[0]=0;
    q38_name(m,nm,sizeof nm,i,"ple.ple_embedding.ngram_embedding.weight");
    if(st_has(&m->S,nm)){
        st_tensor *t=st_find(&m->S,nm);
        if(!t||t->rank!=2||t->shape[0]<=0||t->shape[1]!=c->ngram_head_dim){fprintf(stderr,"invalid PLE table %s\n",nm);exit(1);}
        snprintf(m->ple_part_names[0],sizeof m->ple_part_names[0],"%s",nm);
        m->ple_parts[0]=t; m->ple_part_count=1;
        m->ple_part_start[1]=m->ple_parts[0]->shape[0];
    } else {
        for(int p=0;p<c->ngram_parts;p++){
            q38_name(m,nm,sizeof nm,i,"ple.ple_embedding.ngram_embedding.");
            size_t z=strlen(nm); snprintf(nm+z,sizeof(nm)-z,"shard_%d.weight",p);
            st_tensor *t=st_find(&m->S,nm); if(!t){fprintf(stderr,"missing PLE shard %s\n",nm);exit(1);}
            if(t->rank!=2||t->shape[0]<=0||t->shape[1]!=c->ngram_head_dim||
               m->ple_part_start[p]>INT64_MAX-t->shape[0]){fprintf(stderr,"invalid PLE shard %s\n",nm);exit(1);}
            snprintf(m->ple_part_names[p],sizeof m->ple_part_names[p],"%s",nm);
            m->ple_parts[p]=t; m->ple_part_start[p+1]=m->ple_part_start[p]+t->shape[0];
            m->ple_part_count++;
        }
    }
    q38_name(m,nm,sizeof nm,i,"ple.ple_embedding.ngram_embedding.weight_scale");
    m->ple_weight_scale=1.f;
    if(st_has(&m->S,nm)){
        st_tensor *t=st_find(&m->S,nm); if(t->numel!=1){fprintf(stderr,"invalid %s\n",nm);exit(1);}
        st_read_f32(&m->S,nm,&m->ple_weight_scale,1);
    }
    int64_t need=0; for(int h=0;h<c->ngram_heads;h++) if(m->ple_head_offset[h]+m->ple_head_vocab[h]>need) need=m->ple_head_offset[h]+m->ple_head_vocab[h];
    Q38_NEED(m->ple_part_start[m->ple_part_count]>=need,"PLE table rows %lld < required %lld",(long long)m->ple_part_start[m->ple_part_count],(long long)need);
}

static void q38_alloc_state(Model *m) {
    Cfg *c=&m->c;
    m->DN_rec=(float**)calloc((size_t)c->layers,sizeof(float*));
    m->dn_dev_fresh=(uint8_t*)calloc((size_t)c->layers,1); m->dn_host_stale=(uint8_t*)calloc((size_t)c->layers,1); m->dn_dev=0;
    m->DN_conv=(float**)calloc((size_t)c->layers,sizeof(float*));
    m->K=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*));    /* +1: the MTP head's row */
    m->V=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*));
    m->IK=(float**)calloc((size_t)c->layers+1,sizeof(float*));
    if(!m->DN_rec||!m->DN_conv||!m->K||!m->V||!m->IK){fprintf(stderr,"OOM model state metadata\n");exit(1);}
    for(int i=m->range_begin;i<m->range_end;i++) if(!c->is_attn[i]) {
        m->DN_rec[i]=(float*)calloc((size_t)c->dn_vheads*c->dn_kdim*c->dn_vdim,sizeof(float));
        m->DN_conv[i]=(float*)calloc((size_t)c->dn_conv_dim*(c->dn_convk-1),sizeof(float));
        if(!m->DN_rec[i]||!m->DN_conv[i]){fprintf(stderr,"OOM DeltaNet state\n");exit(1);}
    }
    if(c->ple_layer>=m->range_begin&&c->ple_layer<m->range_end){
        m->ple_history=(int64_t*)calloc(2,sizeof(int64_t));
        m->PLE_conv_state=(float*)calloc((size_t)c->hc_width*(c->ple_convk-1)*c->ngram_size,sizeof(float));
        if(!m->ple_history||!m->PLE_conv_state){fprintf(stderr,"OOM PLE state\n");exit(1);}
    }
}

/* ---- vision ------------------------------------------------------------- */

/* (Qwen4's mmproj tower, 27 blocks of 1152 and a 2048-wide merger, is ~447M weights:
 * ~1.8 GB resident in F32; Q38_VISION=0 or Q38_MMPROJ=0 runs text only without it.)
 * La torre e' in F32 residente: 27 blocchi da 1152 sono ~0.6 GB, che accanto ai
 * 9.2 GiB dei pesi densi non cambia la classe di macchina. Gli esperti restano
 * su disco; la torre no, perche' si usa una volta per immagine e non per token. */
/* the tower's checkpoint name (after model.visual.) -> the mmproj's (llama.cpp's
 * qwen3vl_merger; tools/qwen_vision_mmproj.py writes the same map the other way) */
static int q38_mmproj_name(const char *suffix,char *out,size_t cap) {
    static const char *const top[][2]={
        {"pos_embed.weight","v.position_embd.weight"},{"patch_embed.proj.bias","v.patch_embd.bias"},
        {"merger.norm.weight","v.post_ln.weight"},{"merger.norm.bias","v.post_ln.bias"},
        {"merger.linear_fc1.weight","mm.0.weight"},{"merger.linear_fc1.bias","mm.0.bias"},
        {"merger.linear_fc2.weight","mm.2.weight"},{"merger.linear_fc2.bias","mm.2.bias"}};
    static const char *const blk[][2]={
        {"norm1","ln1"},{"norm2","ln2"},{"attn.qkv","attn_qkv"},{"attn.proj","attn_out"},
        {"mlp.linear_fc1","ffn_up"},{"mlp.linear_fc2","ffn_down"}};
    for(size_t i=0;i<sizeof top/sizeof top[0];i++)
        if(!strcmp(suffix,top[i][0])){snprintf(out,cap,"%s",top[i][1]);return 0;}
    int b=-1,used=0;
    if(sscanf(suffix,"blocks.%d.%n",&b,&used)==1&&used>0&&b>=0){
        const char *rest=suffix+used,*dot=strrchr(rest,'.');
        if(!dot)return -1;
        for(size_t i=0;i<sizeof blk/sizeof blk[0];i++){
            size_t n=strlen(blk[i][0]);
            if((size_t)(dot-rest)==n&&!strncmp(rest,blk[i][0],n)){
                snprintf(out,cap,"v.blk.%d.%s%s",b,blk[i][1],dot);return 0;
            }
        }
    }
    return -1;
}
static float *q38_mmproj_read(Model *m,const char *gg,int64_t expect) {
    const gguf_tensor *t=gguf_mark(&g_q38mm,gg);
    if(!t){fprintf(stderr,"mmproj: missing %s\n",gg);exit(1);}
    if(expect>0&&q38_gg_numel(t)!=expect){
        fprintf(stderr,"mmproj %s has %lld values, expected %lld -- refusing\n",
                gg,(long long)q38_gg_numel(t),(long long)expect);exit(1);
    }
    float *buf=(float*)malloc((size_t)q38_gg_numel(t)*sizeof(float));
    if(!buf){fprintf(stderr,"OOM loading %s\n",gg);exit(1);}
    if(gguf_read_f32(&g_q38mm,t,buf)){fprintf(stderr,"mmproj %s: read failed (type %s)\n",gg,gq_type_name(t->type));exit(1);}
    m->resident_weight_bytes+=(uint64_t)q38_gg_numel(t)*sizeof(float);
    return buf;
}
static const float *q38_vis_tensor(Model *m,const char *suffix,int64_t expect) {
    char nm[512];
    if(g_q38mm_open){
        if(q38_mmproj_name(suffix,nm,sizeof nm)){fprintf(stderr,"mmproj: no name for vision tensor %s\n",suffix);exit(1);}
        return q38_mmproj_read(m,nm,expect);
    }
    snprintf(nm,sizeof nm,"%s.visual.%s",m->prefix,suffix);
    if(!st_has(&m->S,nm)){
        snprintf(nm,sizeof nm,"model.visual.%s",suffix);
        if(!st_has(&m->S,nm)){fprintf(stderr,"vision tensor missing: %s\n",suffix);exit(1);}
    }
    st_tensor *t=st_find(&m->S,nm);
    if(expect>0&&t->numel!=expect){
        fprintf(stderr,"vision tensor %s has %lld values, expected %lld -- refusing\n",
                nm,(long long)t->numel,(long long)expect);exit(1);
    }
    float *buf=(float*)malloc((size_t)t->numel*sizeof(float));
    if(!buf){fprintf(stderr,"OOM loading %s\n",nm);exit(1);}
    st_read_f32(&m->S,nm,buf,t->numel);
    m->resident_weight_bytes+=(uint64_t)t->numel*sizeof(float);
    return buf;
}

static void q38_vis_linear(Model *m,Q38Linear *l,const char *stem,int out,int in) {
    char nm[512];
    snprintf(nm,sizeof nm,"%s.weight",stem); l->w=q38_vis_tensor(m,nm,(int64_t)out*in);
    snprintf(nm,sizeof nm,"%s.bias",stem);   l->b=q38_vis_tensor(m,nm,out);
    l->out=out; l->in=in;
}

static void q38_vis_norm(Model *m,Q38Norm *n,const char *stem,int width) {
    char nm[512];
    snprintf(nm,sizeof nm,"%s.weight",stem); n->w=q38_vis_tensor(m,nm,width);
    snprintf(nm,sizeof nm,"%s.bias",stem);   n->b=q38_vis_tensor(m,nm,width);
}

static void q38_load_vision(Model *m) {
    Cfg *c=&m->c;
    if(!c->vis_depth) return;
    char probe[512];
    snprintf(probe,sizeof probe,"%s.visual.pos_embed.weight",m->prefix);
    if(!g_q38mm_open&&(g_q38_gguf||(!st_has(&m->S,probe)&&!st_has(&m->S,"model.visual.pos_embed.weight")))){
        /* config multimodale ma pesi assenti: e' un export solo-testo di un
         * checkpoint multimodale. Spegnere la torre e dirlo e' meglio che
         * rifiutare un modello che per il testo funziona benissimo. */
        fprintf(stderr,"[qwen38] vision_config present but no visual weights; text only\n");
        c->vis_depth=0; return;
    }
    Q38Vision *v=&m->vis;
    memset(v,0,sizeof *v);
    v->depth=c->vis_depth; v->hidden=c->vis_hidden; v->heads=c->vis_heads;
    v->head_dim=c->vis_hidden/c->vis_heads; v->inter=c->vis_inter;
    v->patch=c->vis_patch; v->merge=c->vis_merge; v->temporal=c->vis_temporal;
    v->in_ch=c->vis_in_ch; v->out_hidden=c->vis_out_hidden;
    v->num_pos=c->vis_num_pos; v->side=(int)(sqrt((double)c->vis_num_pos)+0.5);
    v->eps=1e-6f;
    if(v->side*v->side!=v->num_pos){
        fprintf(stderr,"[qwen38] num_position_embeddings=%d is not a square grid -- refusing\n",
                v->num_pos);exit(1);
    }
    int features=v->in_ch*v->temporal*v->patch*v->patch;
    if(g_q38mm_open){
        /* the mmproj's Conv3d is one [hidden, C, P, P] kernel a frame (v.patch_embd.weight,
         * .weight.1): the checkpoint's [hidden][C][T][P][P] rows interleaved back */
        const int PP=v->patch*v->patch;
        float *pw=(float*)malloc((size_t)v->hidden*features*sizeof(float));
        if(!pw){fprintf(stderr,"OOM vision patch embedding\n");exit(1);}
        for(int t=0;t<v->temporal;t++){
            char nm[64];
            if(t)snprintf(nm,sizeof nm,"v.patch_embd.weight.%d",t); else snprintf(nm,sizeof nm,"v.patch_embd.weight");
            float *f=q38_mmproj_read(m,nm,(int64_t)v->hidden*v->in_ch*PP);
            for(int o=0;o<v->hidden;o++)
                for(int ch=0;ch<v->in_ch;ch++)
                    memcpy(pw+(size_t)o*features+((size_t)ch*v->temporal+t)*PP,f+((size_t)o*v->in_ch+ch)*PP,(size_t)PP*sizeof(float));
            free(f);
            m->resident_weight_bytes-=(uint64_t)v->hidden*v->in_ch*PP*sizeof(float);
        }
        m->resident_weight_bytes+=(uint64_t)v->hidden*features*sizeof(float);
        v->patch_embed.w=pw; v->patch_embed.out=v->hidden; v->patch_embed.in=features;
        v->patch_embed.b=q38_vis_tensor(m,"patch_embed.proj.bias",v->hidden);
    } else
    q38_vis_linear(m,&v->patch_embed,"patch_embed.proj",v->hidden,features);
    v->pos_embed=q38_vis_tensor(m,"pos_embed.weight",(int64_t)v->num_pos*v->hidden);
    v->blocks=(Q38VBlock*)calloc((size_t)v->depth,sizeof(Q38VBlock));
    if(!v->blocks){fprintf(stderr,"OOM vision blocks\n");exit(1);}
    for(int i=0;i<v->depth;i++){
        char stem[160];
        snprintf(stem,sizeof stem,"blocks.%d.norm1",i);          q38_vis_norm(m,&v->blocks[i].norm1,stem,v->hidden);
        snprintf(stem,sizeof stem,"blocks.%d.norm2",i);          q38_vis_norm(m,&v->blocks[i].norm2,stem,v->hidden);
        snprintf(stem,sizeof stem,"blocks.%d.attn.qkv",i);       q38_vis_linear(m,&v->blocks[i].qkv,stem,3*v->hidden,v->hidden);
        snprintf(stem,sizeof stem,"blocks.%d.attn.proj",i);      q38_vis_linear(m,&v->blocks[i].proj,stem,v->hidden,v->hidden);
        snprintf(stem,sizeof stem,"blocks.%d.mlp.linear_fc1",i); q38_vis_linear(m,&v->blocks[i].fc1,stem,v->inter,v->hidden);
        snprintf(stem,sizeof stem,"blocks.%d.mlp.linear_fc2",i); q38_vis_linear(m,&v->blocks[i].fc2,stem,v->hidden,v->inter);
    }
    int wide=v->hidden*v->merge*v->merge;
    q38_vis_norm(m,&v->merger_norm,"merger.norm",v->hidden);
    q38_vis_linear(m,&v->merger_fc1,"merger.linear_fc1",wide,wide);
    q38_vis_linear(m,&v->merger_fc2,"merger.linear_fc2",v->out_hidden,wide);
    m->vis_ready=1;
    fprintf(stderr,"[qwen38] vision tower%s: %d blocks, hidden %d, %d heads, patch %d, merge %d\n",
            g_q38mm_open?" (mmproj)":"",v->depth,v->hidden,v->heads,v->patch,v->merge);
}

/* a special token's id by its piece (tokenizer.json's added tokens), -1 without one */
static int q38_special_id(const char *piece) {
    for(int i=0;i<g_nspecial;i++) if(g_sp_str&&g_sp_str[i]&&!strcmp(g_sp_str[i],piece)) return g_sp_id[i];
    return -1;
}
/* An mmproj's tower against the config: its numbers (clip.vision.*) become the config's
 * when the config names no tower (Q38_MMPROJ beside a text-only directory), and must
 * equal them when it does. The placeholder is the config's image_token_id, else the
 * tokenizer's <|image_pad|>. 0: not this family's tower, text only (said why). */
static int q38_mmproj_cfg(Cfg *c,int image_pad) {
    const gguf_ctx *g=&g_q38mm;
    const char *proj=gguf_get_str(g,"clip.vision.projector_type");
    if(!proj)proj=gguf_get_str(g,"clip.projector_type");
    if(!proj||strcmp(proj,"qwen3vl_merger")){
        fprintf(stderr,"[qwen38] mmproj: projector %s, not qwen3vl_merger; text only\n",proj?proj:"(none)");return 0;
    }
    for(int i=0;i<g->n_tensors;i++)
        if(!strncmp(g->t[i].name,"v.deepstack",11)){
            fprintf(stderr,"[qwen38] mmproj: a tower with deepstack mergers (Qwen3-VL), not this family's; text only\n");return 0;
        }
    const gguf_tensor *pe=gguf_find(g,"v.position_embd.weight");
    int hid=(int)gguf_get_int(g,"clip.vision.embedding_length",0);
    Cfg t={0};
    t.vis_depth=(int)gguf_get_int(g,"clip.vision.block_count",0);
    t.vis_hidden=hid;
    t.vis_inter=(int)gguf_get_int(g,"clip.vision.feed_forward_length",0);
    t.vis_heads=(int)gguf_get_int(g,"clip.vision.attention.head_count",0);
    t.vis_patch=(int)gguf_get_int(g,"clip.vision.patch_size",16);
    t.vis_merge=(int)gguf_get_int(g,"clip.vision.spatial_merge_size",2);
    t.vis_temporal=gguf_find(g,"v.patch_embd.weight.1")?2:1;
    t.vis_in_ch=3;
    t.vis_out_hidden=(int)gguf_get_int(g,"clip.vision.projection_dim",0);
    t.vis_num_pos=pe&&hid>0?(int)(q38_gg_numel(pe)/hid):0;
    if(t.vis_depth<=0||hid<=0||t.vis_heads<=0||t.vis_inter<=0||t.vis_num_pos<=0||t.vis_merge<=0||t.vis_patch<=0){
        fprintf(stderr,"[qwen38] mmproj: incomplete clip.vision.* geometry; text only\n");return 0;
    }
    if(t.vis_hidden%t.vis_heads||t.vis_merge>8||t.vis_patch>512){
        fprintf(stderr,"[qwen38] mmproj: hidden %d over %d heads, merge %d, patch %d; text only\n",
                t.vis_hidden,t.vis_heads,t.vis_merge,t.vis_patch);return 0;
    }
    if(!c->mrope_interleaved){
        fprintf(stderr,"[qwen38] mmproj: the config's M-RoPE is not interleaved; text only\n");return 0;
    }
    if(!q38_mrope_covers(c)){
        fprintf(stderr,"[qwen38] mmproj: rope_parameters.mrope_section [%d, %d, %d] does not cover "
                       "rotary_dim=%d; text only\n",
                c->mrope_section[0],c->mrope_section[1],c->mrope_section[2],c->rotary_dim);
        return 0;
    }
    if(t.vis_out_hidden!=c->hidden){
        fprintf(stderr,"[qwen38] mmproj: rows %d wide for a %d-wide model; text only\n",t.vis_out_hidden,c->hidden);return 0;
    }
    if(c->vis_depth){
        const int same=t.vis_depth==c->vis_depth&&t.vis_hidden==c->vis_hidden&&t.vis_inter==c->vis_inter&&
                       t.vis_heads==c->vis_heads&&t.vis_patch==c->vis_patch&&t.vis_merge==c->vis_merge&&
                       t.vis_temporal==c->vis_temporal&&t.vis_num_pos==c->vis_num_pos;
        if(!same){
            fprintf(stderr,"[qwen38] mmproj: its tower (%d blocks of %d, %d heads, patch %d) is not config.json's "
                           "vision_config (%d blocks of %d, %d heads, patch %d); text only\n",
                    t.vis_depth,t.vis_hidden,t.vis_heads,t.vis_patch,c->vis_depth,c->vis_hidden,c->vis_heads,c->vis_patch);
            return 0;
        }
        return 1;
    }
    if(c->image_token<0)c->image_token=image_pad;
    if(c->image_token<0||c->image_token>=c->vocab){
        fprintf(stderr,"[qwen38] mmproj: no image_token_id in config.json and no <|image_pad|> in the tokenizer; text only\n");return 0;
    }
    c->vis_depth=t.vis_depth; c->vis_hidden=t.vis_hidden; c->vis_inter=t.vis_inter; c->vis_heads=t.vis_heads;
    c->vis_patch=t.vis_patch; c->vis_merge=t.vis_merge; c->vis_temporal=t.vis_temporal; c->vis_in_ch=t.vis_in_ch;
    c->vis_out_hidden=t.vis_out_hidden; c->vis_num_pos=t.vis_num_pos;
    return 1;
}

/* Esegue la torre su un'immagine gia' preprocessata e prepara la mappa
 * posizione->riga. `ids`/`n` sono i token del prompt: le righe vengono
 * assegnate ai token immagine nell'ordine in cui compaiono. */
static void q38_vision_detach(Model *m);
#ifdef COLI_CUDA
/* The tower's matrices and its blocks' attention on the CUDA card (q38v_device_linear, the
 * tier's qt_vision_matmul as qwen36's q36_vis_device): each matrix uploaded for its call and
 * freed after it, so a picture takes the room of one matrix at a time (Qwen4's largest, the
 * merger's, 85 MB), never the tier's; 0 where the card refuses, and the CPU computes it.
 * COLI_CUDA_VISION=0 keeps the tower on the CPU. */
static int q38_vis_device(float *out,const float *in,const Q38Linear *l,int rows){
    return qt_vision_matmul(out,in,l->w,rows,l->in,l->out);
}
static int q38_vis_device_attention(float *att,const float *qkv,int n,int heads,int D,float scale){
    return qt_vision_attention(att,qkv,n,heads,D,scale);
}
/* the blocks whole on the card (qt_vision_blocks): x crosses once each way, not every matrix */
static int q38_vis_device_blocks(float *x,const Q38Vision *v,int l0,int l1,int n,const float *cos_t,const float *sin_t){
    const int count=l1-l0;
    const float **mats=count>0?(const float**)malloc((size_t)count*Q38V_BLOCK_MATS*sizeof *mats):NULL;
    int ok=mats&&q38v_block_mats(v,l0,l1,mats)&&
           qt_vision_blocks(x,n,v->heads,v->head_dim,v->inter,v->eps,cos_t,sin_t,mats,count);
    free(mats);
    return ok;
}
#endif
static int q38_vision_attach(Model *m,const float *patches,int grid_h,int grid_w,
                             const int *ids,int n) {
    Cfg *c=&m->c;
    if(!m->vis_ready) return -1;
    int tokens=(grid_h*grid_w)/(c->vis_merge*c->vis_merge);
    int slots=0;
    for(int i=0;i<n;i++) if(ids[i]==c->image_token) slots++;
    if(slots!=tokens){
        /* Il numero di segnaposto nel prompt DEVE essere quello che la griglia
         * produce. Se non lo e', il template e il preprocessing hanno visto due
         * immagini diverse, e proseguire vorrebbe dire mettere i vettori giusti
         * nelle posizioni sbagliate. */
        fprintf(stderr,"[qwen38] prompt has %d image placeholders but the grid gives %d tokens\n",
                slots,tokens);
        return -1;
    }
    /* one picture, one run: transformers' get_rope_index gives each run of placeholders a
     * grid of its own, so two runs would be two pictures, which one IMAGE frame is not */
    int first=0; while(first<n&&ids[first]!=c->image_token) first++;
    for(int i=first;i<first+tokens;i++)
        if(i>=n||ids[i]!=c->image_token){
            fprintf(stderr,"[qwen38] the image placeholders are not one contiguous run (one image per prompt)\n");
            return -1;
        }
    q38_vision_detach(m);
    m->vis_rows=(float*)calloc((size_t)tokens*c->hidden,sizeof(float));
    m->vis_map=(int*)malloc((size_t)n*sizeof(int));
    m->mpos=(int*)malloc((size_t)n*3*sizeof(int));
    if(!m->vis_rows||!m->vis_map||!m->mpos){q38_vision_detach(m);return -1;}
    const char *where="the CPU";
#ifdef COLI_CUDA
    {
        const char *e=getenv("COLI_CUDA_VISION");
        q38v_device_linear=qt_ready()&&!(e&&*e=='0')?q38_vis_device:NULL;
        q38v_device_attention=q38v_device_linear?q38_vis_device_attention:NULL;
        q38v_device_blocks=q38v_device_linear?q38_vis_device_blocks:NULL;
        if(q38v_device_linear) where="the CUDA card";
    }
#endif
    double tv=now_s();
    if(q38_vision_forward(&m->vis,patches,grid_h,grid_w,m->vis_rows)!=tokens){q38_vision_detach(m);return -1;}
    fprintf(stderr,"[qwen38] picture: %d x %d patches, %d rows, the tower %.2f s (its matrices on %s)\n",
            grid_h,grid_w,tokens,now_s()-tv,where);
    /* The 3D rope positions, as transformers' get_rope_index (Qwen4MoeModel, Qwen4ExpModel)
     * computes them: text counts up on all three axes; the picture's token (row, col) of its
     * merged grid sits at (start, start+row, start+col); the text after it resumes at
     * start + max(rows, cols); past the prompt every axis is p + rope_delta, rope_delta =
     * the highest position + 1 - n (q38_mrope_at). */
    const int lw=grid_w/c->vis_merge,lh=grid_h/c->vis_merge;
    int cur=0,maxpos=-1;
    for(int i=0;i<n;i++){
        int *pp=m->mpos+(size_t)i*3;
        if(i>=first&&i<first+tokens){
            const int k=i-first,start=cur;
            m->vis_map[i]=k;
            pp[0]=start; pp[1]=start+k/lw; pp[2]=start+k%lw;
            if(k==tokens-1) cur=start+(lh>lw?lh:lw);
        } else {
            m->vis_map[i]=-1;
            pp[0]=pp[1]=pp[2]=cur++;
        }
        for(int a=0;a<3;a++) if(pp[a]>maxpos) maxpos=pp[a];
    }
    m->vis_map_len=n; m->vis_rows_n=tokens; m->mpos_len=n;
    m->rope_delta=maxpos+1-n;
    return tokens;
}

static void q38_vision_detach(Model *m) {
    free(m->vis_rows); free(m->vis_map); free(m->mpos);
    m->vis_rows=NULL; m->vis_map=NULL; m->vis_map_len=0; m->vis_rows_n=0;
    m->mpos=NULL; m->mpos_len=0; m->rope_delta=0;
}

/* One decoder layer's resident tensors and its expert cache. Index c.layers
 * is the MTP head's layer (q38_name gives it its checkpoint names): an
 * attention layer like the model's QSA layers, with the same tensors. */
static void q38_load_layer(Model *m,int i,int cap) {
    Cfg *c=&m->c; char nm[320];
    int attn=i<c->layers?c->is_attn[i]:1;
    Layer *l=&m->L[i]; q38_load_gr(m,&l->attn_gr,i,"attn_hyper_connection",1); q38_load_gr(m,&l->mlp_gr,i,"mlp_hyper_connection",1);
    #define WLD(field,suf,o,in) q38_name(m,nm,sizeof nm,i,suf); l->field=q38_load_weight(m,nm,(o),(in))
    #define VLD(field,suf,n) q38_name(m,nm,sizeof nm,i,suf); l->field=q38_load_tensor(m,nm,(n))
    WLD(router,"mlp.gate.weight",c->experts,c->hidden);
    WLD(sh_g,"mlp.shared_expert.gate_proj.weight",c->shared_inter,c->hidden);
    WLD(sh_u,"mlp.shared_expert.up_proj.weight",c->shared_inter,c->hidden);
    WLD(sh_d,"mlp.shared_expert.down_proj.weight",c->hidden,c->shared_inter);
    VLD(sh_gate,"mlp.shared_expert_gate.weight",c->hidden);
    if(attn){
        WLD(q,"self_attn.q_proj.weight",c->q_heads*c->head_dim*2,c->hidden);
        WLD(k,"self_attn.k_proj.weight",c->kv_heads*c->head_dim,c->hidden);
        WLD(v,"self_attn.v_proj.weight",c->kv_heads*c->head_dim,c->hidden);
        WLD(o,"self_attn.o_proj.weight",c->hidden,c->q_heads*c->head_dim);
        VLD(qn,"self_attn.q_norm.weight",c->head_dim);VLD(kn,"self_attn.k_norm.weight",c->head_dim);
        WLD(idx_qk,"self_attn.indexer.index_qk_proj.weight",(c->idx_qheads+c->idx_kheads)*c->idx_dim,c->hidden);
        VLD(idx_qn,"self_attn.indexer.q_layernorm.weight",c->idx_dim);VLD(idx_kn,"self_attn.indexer.k_layernorm.weight",c->idx_dim);
    } else {
        int vd=c->dn_vheads*c->dn_vdim;
        WLD(dn_qkv,"linear_attn.in_proj_qkv.weight",c->dn_conv_dim,c->hidden);
        WLD(dn_z,"linear_attn.in_proj_z.weight",vd,c->hidden);
        WLD(dn_b,"linear_attn.in_proj_b.weight",c->dn_vheads,c->hidden);
        WLD(dn_a,"linear_attn.in_proj_a.weight",c->dn_vheads,c->hidden);
        VLD(dn_conv,"linear_attn.conv1d.weight",(int64_t)c->dn_conv_dim*c->dn_convk);
        VLD(dn_dtbias,"linear_attn.dt_bias",c->dn_vheads);VLD(dn_alog,"linear_attn.A_log",c->dn_vheads);
        VLD(dn_norm,"linear_attn.norm.weight",c->dn_vdim);
        WLD(dn_out,"linear_attn.out_proj.weight",c->hidden,vd);
    }
    #undef WLD
    #undef VLD
    LCache *lc=&m->cache[i]; lc->cap=cap; lc->slots=(Slot*)calloc((size_t)cap,sizeof(Slot)); lc->by_expert=(int*)malloc((size_t)c->experts*sizeof(int));
    if(!lc->slots||!lc->by_expert){fprintf(stderr,"OOM expert cache\n");exit(1);} for(int e=0;e<c->experts;e++)lc->by_expert[e]=-1;
}

/* Replaces the slot table of an expert cache with an empty one of `cap` slots. Returns -1 when
 * out of memory and leaves the table unchanged. */
static int q38_cache_slots_set(LCache *cache,int cap){
    Slot *slots=(Slot*)calloc((size_t)cap,sizeof(*slots));
    if(!slots)return -1;
    free(cache->slots);cache->slots=slots;cache->cap=cap;
    return 0;
}

static void model_init_range(Model *m,const char *snap,int cap,int bits,
                             int layer_begin,int layer_end,int load_boundaries,
                             int allocate_state) {
    (void)bits; memset(m,0,sizeof(*m)); double t0=now_s();
    m->native_fp8=q38_env_bool("Q38_NATIVE_FP8",1);
    m->native_bf16=q38_env_bool("Q38_NATIVE_BF16",1);
    m->expert_prefetch=q38_env_bool("Q38_EXPERT_PREFETCH",1);
    m->expert_parallel_reads=q38_env_bool("Q38_EXPERT_PARALLEL_READS",1);
    m->prefill_batch=q38_env_bool("Q38_PREFILL_BATCH",1);
    q38_load_cfg(&m->c,snap); q38_validate_cfg(&m->c);
    Cfg *c=&m->c; char nm[320];
    if(g_q38_gguf){   /* the checkpoint's names map onto the GGUF's (q38_gg_name) */
        snprintf(m->prefix,sizeof m->prefix,"model");
        m->expert_prefetch=0;   /* it reads safetensors ranges; the parallel batch reads the GGUF's */
    } else {
        st_init(&m->S,snap);
        if(st_has(&m->S,"model.language_model.embed_tokens.weight")) snprintf(m->prefix,sizeof m->prefix,"model.language_model");
        else if(st_has(&m->S,"model.embed_tokens.weight")) snprintf(m->prefix,sizeof m->prefix,"model");
        else {fprintf(stderr,"checkpoint has no Qwen4-Exp text embedding\n");exit(1);}
    }
    if(layer_end==0) layer_end=c->layers;
    if(layer_begin<0||layer_begin>=layer_end||layer_end>c->layers){fprintf(stderr,"invalid Qwen3.8 layer range [%d,%d)\n",layer_begin,layer_end);exit(1);}
    m->range_begin=layer_begin; m->range_end=layer_end;
    if(!g_q38_gguf) q38_tc_open(snap);
    if(load_boundaries){
        snprintf(nm,sizeof nm,"%s.embed_tokens.weight",m->prefix); m->embed=q38_load_weight(m,nm,c->vocab,c->hidden);
        m->lm_head=q38_load_weight(m,"lm_head.weight",c->vocab,c->hidden);
        q38_load_gr(m,&m->final_gr,-1,NULL,0);
    }
    /* +1 row each: the MTP head's layer, filled only by q38_mtp_attach */
    m->L=(Layer*)calloc((size_t)c->layers+1,sizeof(Layer));
    m->cache=(LCache*)calloc((size_t)c->layers+1,sizeof(LCache));
    m->expert_scales=(Q38ExpertScaleCache*)calloc((size_t)c->layers+1,
                                                  sizeof(*m->expert_scales));
    if(!m->L||!m->cache||!m->expert_scales){fprintf(stderr,"OOM model metadata\n");exit(1);}
    #pragma omp parallel for schedule(dynamic, 1) if(!g_q38_gguf)
    for(int i=layer_begin;i<layer_end;i++) q38_load_layer(m,i,cap);
    if(c->ple_layer>=layer_begin&&c->ple_layer<layer_end) q38_load_ple(m,&m->L[c->ple_layer]);
    /* La torre solo quando il motore possiede la sequenza intera: uno shard che
     * ospita solo alcuni layer non ha da fare niente con le immagini, e
     * caricarla la' sarebbe mezzo giga per nulla. */
    /* GGUF: the tower is a separate mmproj file (gguf.json "mmproj"); Q38_MMPROJ names one
     * for either kind of directory, in place of a checkpoint's own tower */
    if(load_boundaries&&q38_env_bool("Q38_VISION",1)){
        if(g_q38mm_open&&!q38_mmproj_cfg(c,q38_special_id("<|image_pad|>"))) c->vis_depth=0;
        q38_load_vision(m);
    }
    if(allocate_state) q38_alloc_state(m);
    m->dense_load_s=now_s()-t0;
    fprintf(stderr,"[qwen38] native text weights: prefix=%s, %d layers, PLE=%d, cache=%d/layer, "
                   "FP8=%s, BF16=%s (resident matrices %.2f GiB)\n",m->prefix,c->layers,c->ple_layer,cap,
                   m->native_fp8?"native":"expanded-f32",m->native_bf16?"native":"expanded-f32",
                   m->resident_weight_bytes/1073741824.0);
}

static void model_init(Model *m,const char *snap,int cap,int bits) {
    model_init_range(m,snap,cap,bits,0,0,1,1);
}

/* q38_gr_read's element work on the spinning team: the S x C stream norms, then the
 * mix over S x H outputs. Each norm and each output is computed whole by one thread
 * in the serial order: the same bits as the loops they replace. Without the team they
 * stay serial on the caller (sp_run), as before: an OpenMP region costs more than them. */
typedef struct { const GatedResidual *g; const float *hyper,*mix; float *norm,*mixed; int H,W,C; float eps; } Q38GrJob;
static void q38_gr_rms_rows(void *ctx,int lo,int hi) {
    const Q38GrJob *j=(const Q38GrJob*)ctx;
    for(int i=lo;i<hi;i++){
        int64_t s=i/j->C,b=i%j->C,at=s*j->W+b*j->H;
        q38_rms0(j->norm+at,j->hyper+at,j->g->norm+b*j->H,j->H,j->eps);
    }
}
static void q38_gr_mix_rows(void *ctx,int lo,int hi) {
    const Q38GrJob *j=(const Q38GrJob*)ctx; int H=j->H,W=j->W,C=j->C;
    for(int i=lo;i<hi;i++){
        int64_t s=i/H,d=i%H; float v=0.f;
        for(int b=0;b<C;b++) v+=q38_sigmoid(j->mix[s*W+(int64_t)b*H+d])*j->norm[s*W+(int64_t)b*H+d];
        j->mixed[s*H+d]=v/C;
    }
}
#ifdef Q38_METAL
static int q38_mmat(const Q38Weight *w,Q38mMat *o);
#endif
static void q38_gr_read(Model *m,const GatedResidual *g,const float *hyper,
                        int S,float *mixed,float *inject) {
    const Cfg *c=&m->c;
    int H=c->hidden,W=c->hc_width,C=c->hc_count,R=c->hc_rank;
    if(C<=0||H<=0||W!=C*H){fprintf(stderr,"invalid gated-residual width\n");exit(1);}
#ifdef Q38_METAL
    /* a prompt chunk's whole read on the GPU in one command buffer (q38m_gr_read); and a decode step's
     * reads the layers' command buffers do not hold (the final mixer, the MTP head's), Q38_METAL_DEC=0: the CPU */
    static int dec=-1;
    if(dec<0){const char *e=getenv("Q38_METAL_DEC");dec=!(e&&e[0]=='0');}
    if((S>=q38m_min_rows()||(dec&&S>=1&&S<=8))&&q38m_ready()
#ifdef _OPENMP
       &&!omp_in_parallel()
#endif
      ){
        Q38mMat md,mu,mi;
        if(q38_mmat(&g->down,&md)&&q38_mmat(&g->up,&mu)&&(!inject||q38_mmat(&g->inject,&mi))&&
           q38m_gr_read(hyper,S,H,C,R,g->norm,&md,&mu,inject?&mi:NULL,c->eps,mixed,inject)){
            return;
        }
    }
#endif
    float *norm=falloc((int64_t)S*W),*low=falloc((int64_t)S*R),*mix=falloc((int64_t)S*W);
    /* Makes the initialized-input invariant visible to aggressive interprocedural
     * warning analysis; every element is overwritten by q38_rms0 below. */
    memset(norm,0,(size_t)S*W*sizeof(float));
    Q38GrJob job={g,hyper,mix,norm,mixed,H,W,C,c->eps};
    /* a prompt's rows on the team (OpenMP, each row on its own, the arithmetic of one thread: these loops'
     * sigmoids, 4 an element of the H wide rows, were most of a prompt's time left on the CPU); a decode
     * step's on the spinning team (sp_run, serial on the caller without it). The same bits either way. */
    if(S>=16){
        #pragma omp parallel for schedule(static)
        for(int s=0;s<S;s++)q38_gr_rms_rows(&job,s*C,(s+1)*C);
    }else sp_run(S*C,q38_gr_rms_rows,&job);
    q38_dense_matmul(m,low,norm,&g->down,S,W,R);
    #pragma omp parallel for schedule(static) if(S>=16)
    for(int64_t z=0;z<(int64_t)S*R;z++) low[z]=q38_silu(low[z]/C);
    q38_dense_matmul(m,mix,low,&g->up,S,R,W);
    if(S>=16){
        #pragma omp parallel for schedule(static)
        for(int s=0;s<S;s++)q38_gr_mix_rows(&job,s*H,(s+1)*H);
    }else sp_run(S*H,q38_gr_mix_rows,&job);
    if(inject){
        q38_dense_matmul(m,inject,norm,&g->inject,S,W,C);
        for(int64_t z=0;z<(int64_t)S*C;z++) inject[z]=2.f*q38_sigmoid(inject[z]/C);
    }
    free(norm);free(low);free(mix);
}

static void q38_gr_apply(const Cfg *c,float *hyper,const float *block,const float *inject,int S) {
    int H=c->hidden,C=c->hc_count,W=c->hc_width;
    #pragma omp parallel for schedule(static) if(S>=16)
    for(int s=0;s<S;s++)for(int b=0;b<C;b++){
        float a=inject[(int64_t)s*C+b];
        for(int d=0;d<H;d++)hyper[(int64_t)s*W+(int64_t)b*H+d]+=a*block[(int64_t)s*H+d];
    }
}

typedef struct {
    st_tensor *tensor;
    int expert, projection;
} Q38ScaleDesc;

static int q38_scale_desc_cmp(const void *left,const void *right) {
    const Q38ScaleDesc *a=(const Q38ScaleDesc*)left;
    const Q38ScaleDesc *b=(const Q38ScaleDesc*)right;
    if(a->tensor->off<b->tensor->off)return -1;
    if(a->tensor->off>b->tensor->off)return 1;
    return 0;
}

static int q38_scale_group_span(Q38ScaleDesc *desc,int count,int *fd,
                                int64_t *begin,int64_t *nbytes) {
    if(!desc||count<1||!fd||!begin||!nbytes)return -1;
    qsort(desc,(size_t)count,sizeof(*desc),q38_scale_desc_cmp);
    int group_fd=desc[0].tensor->fd;
    int64_t first=desc[0].tensor->off,cursor=first;
    for(int i=0;i<count;i++){
        st_tensor *tensor=desc[i].tensor;
        if(tensor->fd!=group_fd||tensor->off!=cursor||tensor->nbytes<=0||
           tensor->nbytes>INT64_MAX-cursor)return -1;
        cursor+=tensor->nbytes;
    }
    *fd=group_fd;*begin=first;*nbytes=cursor-first;return 0;
}

static void q38_decode_scale_tensor(float *out,const unsigned char *raw,
                                     const st_tensor *tensor) {
    if(tensor->dtype==2)memcpy(out,raw,(size_t)tensor->nbytes);
    else for(int64_t i=0;i<tensor->numel;i++){
        uint16_t half;memcpy(&half,raw+(size_t)i*sizeof(half),sizeof(half));
        out[i]=tensor->dtype==0?bf16_to_f32(half):f16_to_f32(half);
    }
}

static int q38_scale_desc_cmp_fd(const void *left,const void *right) {
    const Q38ScaleDesc *a=(const Q38ScaleDesc*)left;
    const Q38ScaleDesc *b=(const Q38ScaleDesc*)right;
    if(a->tensor->fd!=b->tensor->fd)return a->tensor->fd<b->tensor->fd?-1:1;
    if(a->tensor->off<b->tensor->off)return -1;
    if(a->tensor->off>b->tensor->off)return 1;
    return 0;
}
/* A layer's scale sidecars where they are not the two ranges q38_scale_group_span wants: every run of them that is
 * unbroken in its shard in one read, whatever their order. Qwen4-35B-A3B's FP8 release keeps a layer's sidecars
 * ahead of its weights, an expert's three together (expert 0's down, gate, up, expert 1's, ...; F32): neither group is
 * a range of its own there, but the 768 of a layer are one of 196 KiB, read once. Its layer 0 alone lies across two
 * shards, gate/up in one and down in the other, which is two ranges: the only layer of 40 that had a bank before.
 * A gap or another shard starts a new run (at worst a read a sidecar, once a layer). Without this such a layer had no bank, and the callers that need one gave
 * their feature up: the CUDA tier ("layer 1 experts are not native FP8; staying on the CPU", and the chain with it),
 * the parallel reads and the batched loads; an RTX 3070 held 472 MiB and decode ran at 9 tok/s (#3254).
 * The bank's contents are the same as the two-range path's: q38_decode_scale_tensor of each tensor's own bytes. */
static int q38_scale_bank_runs(Model *m,int layer,Q38ExpertScaleCache *cache,Q38ScaleDesc *gate_up,int ngu,
                               Q38ScaleDesc *down,int ndown,int64_t scale_count) {
    Cfg *c=&m->c; const int n=ngu+ndown;
    if(n<1||ngu!=2*c->experts||ndown!=c->experts)return 0;
    Q38ScaleDesc *all=(Q38ScaleDesc*)malloc((size_t)n*sizeof(*all));
    float *values=(float*)malloc((size_t)c->experts*3*(size_t)scale_count*sizeof(float));
    if(!all||!values){fprintf(stderr,"OOM resident expert scales\n");exit(1);}
    memcpy(all,gate_up,(size_t)ngu*sizeof(*all)); memcpy(all+ngu,down,(size_t)ndown*sizeof(*all));
    qsort(all,(size_t)n,sizeof(*all),q38_scale_desc_cmp_fd);
    for(int i=0;i<n;i++){
        st_tensor *t=all[i].tensor;
        if(t->nbytes<=0||t->off<0||t->off>INT64_MAX-t->nbytes){free(all);free(values);return 0;}
        if(i&&all[i-1].tensor->fd==t->fd&&all[i-1].tensor->off+all[i-1].tensor->nbytes>t->off){free(all);free(values);return 0;}   /* overlap */
    }
    unsigned char *raw=NULL; int64_t raw_cap=0; int runs=0;
    double started=now_s();
    for(int i=0;i<n;){
        int j=i; int64_t end=all[i].tensor->off+all[i].tensor->nbytes;
        while(j+1<n&&all[j+1].tensor->fd==all[i].tensor->fd&&all[j+1].tensor->off==end){ end+=all[j+1].tensor->nbytes; j++; }
        const int64_t begin=all[i].tensor->off,len=end-begin;
        if((uint64_t)len>SIZE_MAX){free(raw);free(all);free(values);return 0;}
        if(len>raw_cap){
            unsigned char *nr=(unsigned char*)realloc(raw,(size_t)len);
            if(!nr){fprintf(stderr,"OOM resident expert scales\n");exit(1);}
            raw=nr; raw_cap=len;
        }
        st_read_range_raw_cap(&m->S,all[i].tensor->fd,begin,len,raw,len,1,"pread Qwen3.8 expert scales");
        for(int k=i;k<=j;k++){
            float *dst=values+((int64_t)all[k].expert*3+all[k].projection)*scale_count;
            q38_decode_scale_tensor(dst,raw+(all[k].tensor->off-begin),all[k].tensor);
        }
        runs++; i=j+1;
    }
    q38_tm_add(m,Q38_TM_EXPERT_READ,started); m->expert_scale_reads+=(uint64_t)runs;
    { static int said; if(!said++) fprintf(stderr,"[qwen38] expert scales: layer %d's %d sidecars are not two ranges of a shard; read as %d unbroken run%s "
                                                  "(the bank is the same)\n",layer,n,runs,runs==1?"":"s"); }
    free(raw);free(all);free(gate_up);free(down);
    cache->values=values;cache->scale_count=scale_count;cache->ready=1;
    m->expert_scale_bytes+=(uint64_t)c->experts*3*(uint64_t)scale_count*sizeof(float);
    return 1;
}

/* The official checkpoint stores every layer's gate/up scale sidecars as one
 * compact range and every down sidecar as another.  Normalize both ranges to
 * an expert-indexed F32 bank once, scattering by the numeric expert id rather
 * than the checkpoint's lexical tensor order (0, 1, 10, ...).  Variants that
 * do not satisfy the compact-range invariant simply keep the established
 * per-matrix loader. */
static int q38_prepare_expert_scale_bank(Model *m,int layer) {
    Cfg *c=&m->c;
    if(!m->native_fp8||layer<0||layer>=q38_layer_rows(m))return 0;
    if(!m->expert_scales){
        m->expert_scales=(Q38ExpertScaleCache*)calloc((size_t)c->layers+1,
                                                       sizeof(*m->expert_scales));
        if(!m->expert_scales){fprintf(stderr,"OOM expert scale metadata\n");exit(1);}
    }
    Q38ExpertScaleCache *cache=&m->expert_scales[layer];
    if(cache->ready)return cache->ready>0;
    int64_t scale_count=fp8_nblk(c->inter)*fp8_nblk(c->hidden);
    if(scale_count<1||(uint64_t)c->experts>SIZE_MAX/(3u*(uint64_t)scale_count*sizeof(float))){
        fprintf(stderr,"invalid expert scale-bank geometry\n");exit(1);
    }
    Q38ScaleDesc *gate_up=(Q38ScaleDesc*)malloc((size_t)c->experts*2*sizeof(*gate_up));
    Q38ScaleDesc *down=(Q38ScaleDesc*)malloc((size_t)c->experts*sizeof(*down));
    if(!gate_up||!down){fprintf(stderr,"OOM expert scale descriptors\n");exit(1);}
    int ngu=0,ndown=0;char suffix[192],name[320];
    const char *projection[3]={"gate_proj","up_proj","down_proj"};
    for(int expert=0;expert<c->experts;expert++)for(int kind=0;kind<3;kind++){
        int rows=kind==2?c->hidden:c->inter;
        int cols=kind==2?c->inter:c->hidden;
        int length=snprintf(suffix,sizeof suffix,
            "mlp.experts.%d.%s.weight_scale_inv",expert,projection[kind]);
        if(length<0||(size_t)length>=sizeof suffix)goto incompatible;
        q38_name(m,name,sizeof name,layer,suffix);
        st_tensor *tensor=st_find(&m->S,name);
        int64_t block_rows=fp8_nblk(rows),block_cols=fp8_nblk(cols);
        if(!tensor||tensor->dtype<0||tensor->dtype>2||tensor->rank!=2||
           tensor->shape[0]!=block_rows||tensor->shape[1]!=block_cols||
           tensor->numel!=scale_count||
           tensor->numel>INT64_MAX/st_dtype_esz(tensor->dtype)||
           tensor->nbytes!=tensor->numel*st_dtype_esz(tensor->dtype))
            goto incompatible;
        Q38ScaleDesc item={tensor,expert,kind};
        if(kind<2)gate_up[ngu++]=item;else down[ndown++]=item;
    }
    int gu_fd,down_fd;int64_t gu_begin,down_begin,gu_bytes,down_bytes;
    if(q38_scale_group_span(gate_up,ngu,&gu_fd,&gu_begin,&gu_bytes)||
       q38_scale_group_span(down,ndown,&down_fd,&down_begin,&down_bytes)||
       (uint64_t)gu_bytes>SIZE_MAX||(uint64_t)down_bytes>SIZE_MAX){
        if(q38_scale_bank_runs(m,layer,cache,gate_up,ngu,down,ndown,scale_count))return 1;
        goto incompatible;
    }
    float *values=(float*)malloc((size_t)c->experts*3*(size_t)scale_count*sizeof(float));
    unsigned char *gu_raw=(unsigned char*)malloc((size_t)gu_bytes);
    unsigned char *down_raw=(unsigned char*)malloc((size_t)down_bytes);
    if(!values||!gu_raw||!down_raw){fprintf(stderr,"OOM resident expert scales\n");exit(1);}
    double started=now_s();
    st_read_range_raw_cap(&m->S,gu_fd,gu_begin,gu_bytes,gu_raw,gu_bytes,1,
                          "pread Qwen3.8 gate/up scales");
    st_read_range_raw_cap(&m->S,down_fd,down_begin,down_bytes,down_raw,down_bytes,1,
                          "pread Qwen3.8 down scales");
    q38_tm_add(m,Q38_TM_EXPERT_READ,started);m->expert_scale_reads+=2;
    for(int i=0;i<ngu;i++){
        Q38ScaleDesc *item=&gate_up[i];
        float *dst=values+((int64_t)item->expert*3+item->projection)*scale_count;
        q38_decode_scale_tensor(dst,gu_raw+(item->tensor->off-gu_begin),item->tensor);
    }
    for(int i=0;i<ndown;i++){
        Q38ScaleDesc *item=&down[i];
        float *dst=values+((int64_t)item->expert*3+item->projection)*scale_count;
        q38_decode_scale_tensor(dst,down_raw+(item->tensor->off-down_begin),item->tensor);
    }
    free(gu_raw);free(down_raw);free(gate_up);free(down);
    cache->values=values;cache->scale_count=scale_count;cache->ready=1;
    m->expert_scale_bytes+=(uint64_t)c->experts*3*(uint64_t)scale_count*sizeof(float);
    return 1;
incompatible:
    free(gate_up);free(down);cache->ready=-1;return 0;
}

static void q38_bind_borrowed_fp8(Q38Weight *weight,void *data,float *scales,
                                  int rows,int cols) {
    q38_weight_free(weight);
    weight->data=data;weight->scales=scales;weight->rows=rows;weight->cols=cols;
    weight->elements=(int64_t)rows*cols;
    weight->scale_count=fp8_nblk(rows)*fp8_nblk(cols);
    weight->kind=Q38_WEIGHT_FP8;
}

static void q38_bind_fp8_slot(Slot *slot,float *scales,int scale_count,
                              int hidden,int intermediate) {
    int64_t matrix_bytes=(int64_t)hidden*intermediate;
    if(matrix_bytes<1||matrix_bytes>INT64_MAX/3||
       (uint64_t)(matrix_bytes*3)>SIZE_MAX||
       scale_count!=fp8_nblk(hidden)*fp8_nblk(intermediate)){
        fprintf(stderr,"invalid native FP8 expert slab geometry\n");exit(1);
    }
    q38_weight_free(&slot->gate);q38_weight_free(&slot->up);
    q38_weight_free(&slot->down);
    int64_t slab_bytes=matrix_bytes*3;
    if(!slot->fp8_slab||slot->fp8_slab_bytes!=slab_bytes){
        void *replacement=realloc(slot->fp8_slab,(size_t)slab_bytes);
        if(!replacement){fprintf(stderr,"OOM native FP8 expert slab\n");exit(1);}
        slot->fp8_slab=replacement;slot->fp8_slab_bytes=slab_bytes;
    }
    unsigned char *raw=(unsigned char*)slot->fp8_slab;
    q38_bind_borrowed_fp8(&slot->gate,raw,scales,intermediate,hidden);
    q38_bind_borrowed_fp8(&slot->up,raw+matrix_bytes,scales+scale_count,
                          intermediate,hidden);
    q38_bind_borrowed_fp8(&slot->down,raw+2*matrix_bytes,scales+2*scale_count,
                          hidden,intermediate);
}

static int q38_native_fp8_expert_tensors(Model *m,int layer,int expert,
                                         st_tensor *weight[3]) {
    if(!m->native_fp8)return 0;
    Cfg *c=&m->c;const char *projection[3]={"gate_proj","up_proj","down_proj"};
    int rows[3]={c->inter,c->inter,c->hidden};
    int cols[3]={c->hidden,c->hidden,c->inter};
    char suffix[192],name[320];
    for(int kind=0;kind<3;kind++){
        int length=snprintf(suffix,sizeof suffix,"mlp.experts.%d.%s.weight",
                            expert,projection[kind]);
        if(length<0||(size_t)length>=sizeof suffix)return 0;
        q38_name(m,name,sizeof name,layer,suffix);weight[kind]=st_find(&m->S,name);
        if(!weight[kind]||weight[kind]->dtype!=4||weight[kind]->rank!=2||
           weight[kind]->shape[0]!=rows[kind]||weight[kind]->shape[1]!=cols[kind]||
           weight[kind]->nbytes!=(int64_t)rows[kind]*cols[kind])return 0;
    }
    if(weight[0]->fd!=weight[1]->fd||
       weight[0]->off>INT64_MAX-weight[0]->nbytes||
       weight[1]->off!=weight[0]->off+weight[0]->nbytes)return 0;
    return 1;
}

static void q38_load_native_fp8_ranges(Model *m,int layer,int expert,Slot *slot,
                                       st_tensor *weight[3]) {
    Cfg *c=&m->c;
    Q38ExpertScaleCache *cache=&m->expert_scales[layer];
    float *scales=cache->values+(int64_t)expert*3*cache->scale_count;
    /* Se i tre intervalli sono mappati (COLI_MAP_EXPERTS=1), lo slot li PUNTA
     * invece di copiarli: niente slab, niente 14 MB per miss. */
    {
        const uint8_t *pg=(const uint8_t*)st_map_shard_range(weight[0]->fd,weight[0]->off,weight[0]->nbytes);
        const uint8_t *pu=(const uint8_t*)st_map_shard_range(weight[1]->fd,weight[1]->off,weight[1]->nbytes);
        const uint8_t *pd=(const uint8_t*)st_map_shard_range(weight[2]->fd,weight[2]->off,weight[2]->nbytes);
        if(pg&&pu&&pd){
            int sc=(int)cache->scale_count;
            q38_bind_borrowed_fp8(&slot->gate,(void*)pg,scales,c->inter,c->hidden);
            q38_bind_borrowed_fp8(&slot->up,(void*)pu,scales+sc,c->inter,c->hidden);
            q38_bind_borrowed_fp8(&slot->down,(void*)pd,scales+2*sc,c->hidden,c->inter);
            if(slot->fp8_slab){free(slot->fp8_slab);slot->fp8_slab=NULL;slot->fp8_slab_bytes=0;}
            return;
        }
    }
    q38_bind_fp8_slot(slot,scales,(int)cache->scale_count,c->hidden,c->inter);
    int64_t pair_bytes=weight[0]->nbytes+weight[1]->nbytes;
    unsigned char *raw=(unsigned char*)slot->fp8_slab;
    st_read_range_raw_cap(&m->S,weight[0]->fd,weight[0]->off,pair_bytes,
                          raw,pair_bytes,1,"pread Qwen3.8 gate/up expert");
    st_read_range_raw_cap(&m->S,weight[2]->fd,weight[2]->off,weight[2]->nbytes,
                          raw+pair_bytes,slot->fp8_slab_bytes-pair_bytes,1,
                          "pread Qwen3.8 down expert");
}

static int q38_try_load_native_fp8_expert(Model *m,int layer,int expert,Slot *slot) {
    st_tensor *weight[3];
    if(!q38_native_fp8_expert_tensors(m,layer,expert,weight)||
       !q38_prepare_expert_scale_bank(m,layer))return 0;
    double started=now_s();
    q38_load_native_fp8_ranges(m,layer,expert,slot,weight);
    q38_tm_add(m,Q38_TM_EXPERT_READ,started);
    m->expert_weight_reads+=2;m->expert_pair_reads++;
    return 1;
}

/* COLI_MODEL_MIRROR=<dir>[;<dir>...]: copies of the snapshot on other drives. The
 * files of each copy's <dir>/<sidecar>/ become read replicas of the sidecar's
 * (st_mirror_add takes a file only when its size and safetensors header equal the
 * primary's, so every record offset holds on every copy; a copy may be partial),
 * and each record is read from the replica a hash of its (layer, expert) picks,
 * the shares set by COLI_DISK_WEIGHTS=<primary>,<mirror>[,...] (relative read
 * bandwidth, equal shares when unset). The same expert always comes from the same
 * drive, and the bytes are the same on all of them, so the tokens do not move.
 * The snapshot's own FP8 experts stay on the primary. */
static void q38_x4_mirrors(Q38Int4Experts *x,const char *snap,const char *sub) {
    x->mir_n=1;x->mir_cut[0]=256;
    const char *dirs=getenv("COLI_MODEL_MIRROR");
    if(!dirs||!*dirs)return;
    char list[4096],path[1024];
    snprintf(list,sizeof list,"%s",dirs);
    for(char *p=list,*next;p;p=next){
        next=strpbrk(p,";,");
        if(next)*next++=0;
        while(*p==' ')p++;
        for(size_t n=strlen(p);n&&p[n-1]==' ';)p[--n]=0;
        if(!*p)continue;
        if(!strcmp(p,snap)){fprintf(stderr,"[qwen38 MIRROR] %s is the model's own directory -- ignored\n",p);continue;}
        snprintf(path,sizeof path,"%s/%s",p,sub);
        int files=x->S.nrep<ST_MAX_MIR?st_mirror_add(&x->S,path):-1;
        if(files>0)fprintf(stderr,"[qwen38 MIRROR] %s: %d of %d files (replica %d)\n",path,files,x->S.nfd,x->S.nrep);
        else fprintf(stderr,"[qwen38 MIRROR] %s: %s -- skipped\n",path,
                     files<0?"more mirrors than the engine keeps":"no file equal to the primary's");
    }
    const int n=1+x->S.nrep;
    if(n<2)return;
    double w[1+ST_MAX_MIR],sum=0;
    const char *spec=getenv("COLI_DISK_WEIGHTS");
    int k=0;
    if(spec&&*spec){
        const char *p=spec;char *end=NULL;
        for(;;k++){
            double v=strtod(p,&end);
            if(end==p||!(v>0)||v>1e6||k>=n){k=-1;break;}
            w[k]=v;
            while(*end==' ')end++;
            if(*end!=','){k++;break;}
            p=end+1;
        }
        if(k!=n||*end){
            fprintf(stderr,"[qwen38 MIRROR] COLI_DISK_WEIGHTS='%s': want %d positive comma-separated weights, "
                           "the primary's first\n",spec,n);exit(1);
        }
    } else for(;k<n;k++)w[k]=1;
    for(k=0;k<n;k++)sum+=w[k];
    double at=0;int prev=0;
    for(k=0;k<n;k++){
        at+=w[k];
        int cut=k==n-1?256:(int)(256.0*at/sum+0.5);
        if(cut<=prev)cut=prev+1;   /* every replica keeps a share */
        if(cut>256-(n-1-k))cut=256-(n-1-k);
        x->mir_cut[k]=prev=cut;
    }
    x->mir_n=n;
    fprintf(stderr,"[qwen38 MIRROR] %d replicas of %s/, split %s:",n,sub,spec&&*spec?"COLI_DISK_WEIGHTS":"even (COLI_DISK_WEIGHTS unset)");
    for(k=0;k<n;k++)fprintf(stderr," %s %d/256",k?"mirror":"primary",x->mir_cut[k]-(k?x->mir_cut[k-1]:0));
    fprintf(stderr,"\n");
}

/* The replica of a sidecar record: 0 = the primary. */
static int q38_x4_replica(Model *m,int layer,int expert) {
    Q38Int4Experts *x=m->x4;
    if(x->mir_n<2)return 0;
    uint32_t h=(uint32_t)((int64_t)layer*m->c.experts+expert)*2654435761u;   /* the flat index, as V4.1 hashes it */
    int r=0;
    for(int hv=(int)((h>>16)&255);hv>=x->mir_cut[r];)r++;
    return st_fd_rep(&x->S,x->fd[layer],r)>=0?r:0;   /* a partial copy leaves the file on the primary */
}

/* One sidecar record into out, from its replica. */
static void q38_x4_read(Model *m,int layer,int expert,void *out,int64_t cap,const char *tag) {
    Q38Int4Experts *x=m->x4;
    int rep=q38_x4_replica(m,layer,expert);
    st_read_range_rep(&x->S,x->fd[layer],rep,x->off[(int64_t)layer*m->c.experts+expert],x->record_bytes,out,cap,1,0,tag);
    if(x->mir_n>1){
        __atomic_fetch_add(&x->mir_reads[rep],1,__ATOMIC_RELAXED);
        __atomic_fetch_add(&x->mir_bytes[rep],(uint64_t)x->record_bytes,__ATOMIC_RELAXED);
    }
}

/* Whether a layer's routed experts come from the int4-g64 sidecar. It holds
 * the model's layers only: the MTP head's layer (index c.layers) keeps the
 * snapshot's FP8 experts with a sidecar or without one. */
static inline int q38_layer_int4(const Model *m,int layer) {
    return m->x4&&layer>=0&&layer<m->c.layers&&m->x4->fd[layer]>=0;   /* a partial sidecar (Q38_EXPERT_PARTIAL) misses some */
}

/* Advise the kernel of the experts a route is about to miss: the int4
 * sidecar's one record each, or the native FP8 pair and down ranges. */
static void q38_prefetch_experts(Model *m,int layer,const int *experts,int count) {
    if(!m->expert_prefetch||!experts||count<1)return;
    LCache *cache=&m->cache[layer];
    if(q38_layer_int4(m,layer)){
        for(int index=0;index<count;index++){
            int expert=experts[index];
            if(expert<0||expert>=m->c.experts||cache->by_expert[expert]>=0)continue;
            posix_fadvise(st_fd_rep(&m->x4->S,m->x4->fd[layer],q38_x4_replica(m,layer,expert)),
                          m->x4->off[(int64_t)layer*m->c.experts+expert],m->x4->record_bytes,POSIX_FADV_WILLNEED);
            m->expert_prefetch_ranges++;
        }
        return;
    }
    if(!m->native_fp8||!q38_prepare_expert_scale_bank(m,layer))return;
    for(int index=0;index<count;index++){
        int expert=experts[index];st_tensor *weight[3];
        if(expert<0||expert>=m->c.experts||cache->by_expert[expert]>=0||
           !q38_native_fp8_expert_tensors(m,layer,expert,weight))continue;
        posix_fadvise(weight[0]->fd,weight[0]->off,
                      weight[0]->nbytes+weight[1]->nbytes,POSIX_FADV_WILLNEED);
        posix_fadvise(weight[2]->fd,weight[2]->off,weight[2]->nbytes,
                      POSIX_FADV_WILLNEED);
        m->expert_prefetch_ranges+=2;
    }
}

static void q38_load_fp8_expert_weight(Model *m,const char *wn,const char *sn,
                                        Q38Weight *out,int O,int I) {
    st_tensor *w=st_find(&m->S,wn),*sc=st_find(&m->S,sn);
    int nb_o=(O+127)/128,nb_i=(I+127)/128;
    if(!w||w->dtype!=4||w->rank!=2||w->shape[0]!=O||w->shape[1]!=I||
       w->nbytes!=(int64_t)O*I||!sc||sc->dtype<0||sc->dtype>2||
       sc->rank!=2||sc->shape[0]!=nb_o||sc->shape[1]!=nb_i||
       sc->numel!=(int64_t)nb_o*nb_i){
        fprintf(stderr,"invalid block-FP8 expert matrix %s / %s\n",wn,sn);exit(1);
    }
    if(m->native_fp8){
        q38_weight_reserve(out,Q38_WEIGHT_FP8,O,I);
        double started=now_s();
        st_read_raw_cap(&m->S,wn,out->data,w->nbytes,1);
        st_read_f32(&m->S,sn,out->scales,1);
        q38_tm_add(m,Q38_TM_EXPERT_READ,started);
        m->expert_weight_reads++;m->expert_scale_reads++;
        return;
    }
    q38_weight_reserve(out,Q38_WEIGHT_F32,O,I);
    uint8_t *raw=(uint8_t*)malloc((size_t)w->nbytes);float *scale=falloc(sc->numel);
    if(!raw){fprintf(stderr,"OOM FP8 expert staging\n");exit(1);}
    double started=now_s();
    st_read_raw_cap(&m->S,wn,raw,w->nbytes,1);st_read_f32(&m->S,sn,scale,1);
    q38_tm_add(m,Q38_TM_EXPERT_READ,started);
    m->expert_weight_reads++;m->expert_scale_reads++;started=now_s();
    float *decoded=(float*)out->data;
    #pragma omp parallel for schedule(static)
    for(int o=0;o<O;o++)for(int i=0;i<I;i++)
        decoded[(int64_t)o*I+i]=e4m3_decode(raw[(int64_t)o*I+i])*
                                  scale[(o/128)*nb_i+i/128];
    q38_tm_add(m,Q38_TM_FP8_EXPAND,started);
    free(raw);free(scale);
}

static void q38_load_expert_weight(Model *m,const char *name,Q38Weight *out,
                                    int O,int I) {
    st_tensor *tensor=st_find(&m->S,name);
    if(!tensor||tensor->rank!=2||tensor->shape[0]!=O||tensor->shape[1]!=I||
       tensor->numel!=(int64_t)O*I||tensor->dtype<0||tensor->dtype>2){
        fprintf(stderr,"invalid expert matrix %s\n",name);exit(1);
    }
    Q38WeightKind kind=m->native_bf16&&tensor->dtype==0?Q38_WEIGHT_BF16:Q38_WEIGHT_F32;
    q38_weight_reserve(out,kind,O,I);double started=now_s();
    if(kind==Q38_WEIGHT_BF16)
        st_read_raw_cap(&m->S,name,out->data,tensor->nbytes,1);
    else st_read_f32(&m->S,name,(float*)out->data,1);
    q38_tm_add(m,Q38_TM_EXPERT_READ,started);m->expert_weight_reads++;
}

static void q38_load_expert_slice(Model *m,const char *name,const st_tensor *tensor,
                                   int64_t element_offset,Q38Weight *out,int O,int I) {
    if(!tensor||tensor->dtype<0||tensor->dtype>2||element_offset<0||
       element_offset>tensor->numel-(int64_t)O*I){
        fprintf(stderr,"invalid expert slice %s\n",name);exit(1);
    }
    Q38WeightKind kind=m->native_bf16&&tensor->dtype==0?Q38_WEIGHT_BF16:Q38_WEIGHT_F32;
    q38_weight_reserve(out,kind,O,I);double started=now_s();
    if(kind==Q38_WEIGHT_BF16){
        int64_t bytes=(int64_t)O*I*(int64_t)sizeof(uint16_t);
        st_read_slice_raw_cap(&m->S,name,element_offset*(int64_t)sizeof(uint16_t),
                              bytes,out->data,bytes,1);
    } else st_read_slice_f32(&m->S,name,element_offset,(int64_t)O*I,(float*)out->data,1);
    q38_tm_add(m,Q38_TM_EXPERT_READ,started);m->expert_weight_reads++;
}

/* ---- routed experts from the int4-g64 sidecar -------------------------------
 * tools/convert_qwen38_experts_int4.py writes <snap>/experts-int4g64/: one
 * safetensors file per layer and an index.json that says what is in them.
 * The release's FP8 shards are only read by it and stay usable as they are.
 * Every expert is one contiguous record, so a miss is one read:
 *
 *   gate codes [I][H/2] | up codes [I][H/2] | down codes [H][I/2] |
 *   gate scales [I][H/64] | up scales [I][H/64] | down scales [H][I/64]
 *
 * named like the release's tensors (...experts.E.gate_proj.weight, and the
 * same name + ".qs" for its f32 scales). The codes are expert_ffn.h's planar
 * int4 (a row is blocks of 64, byte k holding element k in its low nibble
 * and element k+32 in its high one, both as v+8; a width that is not a
 * multiple of 64 keeps its tail in pairs, as idot.h's planarize_i4 leaves
 * it), one scale per 64 inputs, quantized as tools/convert_qwen36.py --ebits
 * 4 --gs 64 does. On the release an expert is 2.76 MB, 56% of its 4.92 MB
 * in FP8: the same RAM holds 1.78x the experts and a miss reads 56% of the
 * bytes.
 * Attached by the CLI/serve engine only: the Segment and Edge adapters keep
 * the snapshot's experts, the representation their numeric class names. */
#define Q38_INT4_DIR "experts-int4g64"
#define Q38_INT4_FORMAT "colibri.qwen38.experts-int4g64"
#define Q38_INT4_VERSION 1
/* The int2-g32 sidecar (int2_g32.h's format), written by
 * tools/convert_qwen38_experts_int4.py --int2 into <snap>/experts-int2g32/ and
 * attached instead of the int4 one when Q38_EXPERT_INT2=1. A record is
 *
 *   gate codes [I][H/4] | up codes [I][H/4] | down codes [H][I/4] |
 *   gate q [I][H/32] | up q | down q [H][I/32] | gate d [I] | up d [I] | down d [H]
 *
 * (U8 "...weight" [rows][cols/4], U8 "...weight.q8" [rows][cols/32], F32
 * "...weight.d" [rows][1]): 1.40 MB an expert on the release, 51% of the
 * int4 record and 28% of the FP8 one. */
#define Q38_INT2_DIR "experts-int2g32"
#define Q38_INT2_FORMAT "colibri.qwen38.experts-int2g32"
#define Q38_INT2_VERSION 1
/* The low-bit sidecars, one record layout for all of them (codes, group scales, row
 * scales; a row's scales are cols/32 bytes in every format): int2-g32 (int2_g32.h, a byte
 * per 32) and int2-g16 / int3-g16 (lowbit_g16.h, a nibble per 16), written by
 * tools/convert_qwen38_experts_int4.py --lowbit NAME into <snap>/experts-NAME/.
 * Q38_EXPERT_LOWBIT=NAME attaches one; Q38_EXPERT_INT2=1 is int2g32. vq2g32
 * (vq2_g32.h, vq 1) and vq1g64 (vq1_g64.h, vq 2: 10-bit indices, cols/64 x 10 code bytes,
 * a nibble per 64, 1024 x 16 books) keep the record but not the cols/32 scale bytes: a nibble per 32,
 * and two 256 x 8 int8 codebooks in index.json ("codebooks": {"a": [...], "b": [...]}). */
typedef struct Q38Lowbit { const char *name,*dir,*format,*codes,*scales,*qtail; int bits,gs,vq,mx; } Q38Lowbit;
static const Q38Lowbit Q38_LOWBIT[5]={
    {"int2g32","experts-int2g32","colibri.qwen38.experts-int2g32","planar128-2bit-lv10","u8-per-32-f32-per-row",".q8",2,32,0,0},
    {"int2g16","experts-int2g16","colibri.qwen38.experts-int2g16","planar128-2bit-lv10","u4-per-16-f32-per-row",".q4",2,16,0,0},
    {"int3g16","experts-int3g16","colibri.qwen38.experts-int3g16","planar128-3bit-lv26","u4-per-16-f32-per-row",".q4",3,16,0,0},
    {"vq2g32","experts-vq2g32","colibri.qwen38.experts-vq2g32","vq2-2x256x8-int8","u4-per-32-f32-per-row",".q4",2,32,1,0},
    {"vq1g64","experts-vq1g64","colibri.qwen38.experts-vq1g64","vq1-2x1024x16-int8","u4-per-64-f32-per-row",".q4",2,64,2,0},
};
/* AMD Quark's MXFP4 experts, copied unchanged by tools/convert_qwen38_experts_mxfp4.py into
 * <snap>/experts-mxfp4/ (Q38_EXPERT_LOWBIT=mxfp4). A record is
 *
 *   gate scales [I][H/32] | down scales [H][I/32] | up scales [I][H/32] |
 *   gate e2m1 [I][H/2] | down e2m1 [H][I/2] | up e2m1 [I][H/2]
 *
 * (U8 "...weight_scale" and "...weight", widths rounded up; a U8 "record_pad" after it keeps
 * the next record on 4096), 2,611,200 bytes on the release: 53% of the FP8 expert. The values
 * are quant.h's matmul_mxfp4's: e2m1(nibble) x 2^(s - 127), the low nibble the even column. */
static const Q38Lowbit Q38_MXFP4={"mxfp4","experts-mxfp4","colibri.qwen38.experts-mxfp4","e2m1-lo-even","ue8m0-per-32","",4,32,0,1};
static const int q38_mx4_order[3]={0,2,1};   /* the record's matrix order (w1, w2, w3) as gate, up, down indices */
/* the bytes of each matrix's codes and scales, and of the record */
static void q38_mx4_sizes(Q38Int4Experts *x,int H,int I) {
    const int rows[3]={I,I,H},cols[3]={H,H,I};
    x->record_bytes=0;
    for(int k=0;k<3;k++){
        x->code_bytes[k]=(int64_t)rows[k]*((cols[k]+1)/2);
        x->q_bytes[k]=x->scale_count[k]=(int64_t)rows[k]*((cols[k]+31)/32);
        x->record_bytes+=x->code_bytes[k]+x->q_bytes[k];
    }
}
/* where each matrix's scales and codes start in its record */
static void q38_mx4_offsets(const Q38Int4Experts *x,int64_t code_off[3],int64_t scale_off[3]) {
    int64_t s=0,w=x->q_bytes[0]+x->q_bytes[1]+x->q_bytes[2];
    for(int j=0;j<3;j++){const int k=q38_mx4_order[j];scale_off[k]=s;code_off[k]=w;s+=x->q_bytes[k];w+=x->code_bytes[k];}
}
static size_t q38_lb_scale_bytes(const Q38Lowbit *lb,int cols) { return lb->vq==2?vq1_scale_bytes(cols):lb->vq?vq2_scale_bytes(cols):xl_scale_bytes(cols); }
static size_t q38_lb_code_bytes(const Q38Lowbit *lb,int cols) { return lb->vq==2?vq1_code_bytes(cols):xl_code_bytes(lb->bits,cols); }
static const Q38Lowbit *q38_expert_lowbit_wanted(void) {
    const char *name=getenv("Q38_EXPERT_LOWBIT");
    if(name&&*name){
        for(int i=0;i<5;i++)if(!strcmp(name,Q38_LOWBIT[i].name))return &Q38_LOWBIT[i];
        if(!strcmp(name,Q38_MXFP4.name))return &Q38_MXFP4;
        fprintf(stderr,"Q38_EXPERT_LOWBIT must be int2g32, int2g16, int3g16, vq2g32, vq1g64 or mxfp4\n");exit(1);
    }
    const char *value=getenv("Q38_EXPERT_INT2");
    if(!value||!*value||(value[0]=='0'&&!value[1]))return NULL;
    if(value[0]=='1'&&!value[1])return &Q38_LOWBIT[0];
    fprintf(stderr,"Q38_EXPERT_INT2 must be exactly 0 or 1\n");exit(1);
}

/* Q38_EXPERT_INT4: unset = the sidecar when there is one, 0 = never (the
 * snapshot's FP8), 1 = refuse to start without it (a benchmark that must not
 * quietly measure FP8). */
static int q38_expert_int4_wanted(void) {
    const char *value=getenv("Q38_EXPERT_INT4");
    if(!value||!*value)return -1;
    if(value[0]=='0'&&!value[1])return 0;
    if(value[0]=='1'&&!value[1])return 1;
    fprintf(stderr,"Q38_EXPERT_INT4 must be exactly 0 or 1\n");exit(1);
}

static void q38_int4_refuse(const char *dir,const char *why) {
    fprintf(stderr,"[qwen38] %s: %s -- refusing (Q38_EXPERT_INT4=0 ignores the sidecar)\n",dir,why);
    exit(1);
}

static int64_t q38_json_int(jval *object,const char *key) {
    jval *value=json_get(object,key);
    if(!value||value->t!=J_NUM||!isfinite(value->num)||floor(value->num)!=value->num||
       value->num<0||value->num>(double)INT64_MAX/2)return -1;
    return (int64_t)value->num;
}

/* The six tensors of one expert must be the record the index describes:
 * right dtype and shape, one file, back to back in record order, at an
 * offset that keeps the f32 scales aligned in a mapping. */
static int q38_int4_record_at(Model *m,Q38Int4Experts *x,int layer,int expert,
                              int *fd,int64_t *start) {
    Cfg *c=&m->c;const char *projection[3]={"gate_proj","up_proj","down_proj"};
    int rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter};
    char suffix[192],name[320];int64_t at=0;
    if(x->lb&&x->lb->mx){   /* MXFP4: the three scales, then the three codes, U8, back to back */
        for(int part=0;part<6;part++){
            const int k=q38_mx4_order[part%3],scale=part<3;
            int length=snprintf(suffix,sizeof suffix,"mlp.experts.%d.%s.weight%s",expert,projection[k],scale?"_scale":"");
            if(length<0||(size_t)length>=sizeof suffix)return -1;
            q38_name(m,name,sizeof name,layer,suffix);
            st_tensor *t=st_find(&x->S,name);
            const int64_t width=scale?(cols[k]+31)/32:(cols[k]+1)/2,bytes=scale?x->q_bytes[k]:x->code_bytes[k];
            if(!t||t->dtype!=3||t->rank!=2||t->shape[0]!=rows[k]||t->shape[1]!=width||t->nbytes!=bytes)return -1;
            if(!part){*fd=t->fd;*start=t->off;}
            else if(t->fd!=*fd||t->off!=*start+at)return -1;
            at+=bytes;
        }
        return 0;
    }
    const int int2=x->lb!=NULL,parts=int2?9:6;
    for(int part=0;part<parts;part++){
        /* int4: codes, f32 scales per 64; int2: codes, u8 scales per 32, f32 per row */
        int k=part%3,kind=part/3;
        const char *tail=!kind?"":int2?(kind==1?x->lb->qtail:".d"):".qs";
        int length=snprintf(suffix,sizeof suffix,"mlp.experts.%d.%s.weight%s",
                            expert,projection[k],tail);
        if(length<0||(size_t)length>=sizeof suffix)return -1;
        q38_name(m,name,sizeof name,layer,suffix);
        st_tensor *t=st_find(&x->S,name);
        int is_f32=int2?kind==2:kind==1;
        int64_t width=int2?(kind==0?(int64_t)q38_lb_code_bytes(x->lb,cols[k]):kind==1?(int64_t)q38_lb_scale_bytes(x->lb,cols[k]):1):
                      kind?q38_int4_groups(cols[k]):q38_int4_row_bytes(cols[k]);
        int64_t bytes=int2?(kind==0?x->code_bytes[k]:kind==1?x->q_bytes[k]:x->scale_count[k]*(int64_t)sizeof(float)):
                      kind?x->scale_count[k]*(int64_t)sizeof(float):x->code_bytes[k];
        if(!t||t->dtype!=(is_f32?2:3)||t->rank!=2||t->shape[0]!=rows[k]||
           t->shape[1]!=width||t->nbytes!=bytes)return -1;
        if(!part){
            if(t->off%(int64_t)sizeof(float))return -1;
            *fd=t->fd;*start=t->off;
        }else if(t->fd!=*fd||t->off!=*start+at)return -1;
        at+=bytes;
    }
    return 0;
}

/* Read <snap>/experts-int4g64/index.json and, if it describes a complete
 * conversion of this model, index every record of the loaded layers. A
 * sidecar for another geometry or format, or whose files disagree with the
 * index, is refused rather than ignored; one still being written is skipped
 * with a line saying so (or refused under Q38_EXPERT_INT4=1). */
static void q38_expert_int4_attach(Model *m,const char *snap) {
    if(g_q38_gguf)return;   /* GGUF: the experts are the file's ggml blocks */
    const Q38Lowbit *lb=q38_expert_lowbit_wanted();
    const int int2=lb!=NULL;
    int wanted=int2?1:q38_expert_int4_wanted();
    if(!wanted)return;
    Cfg *c=&m->c;char dir[2100],path[2200];
    snprintf(dir,sizeof dir,"%s/%s",snap,int2?lb->dir:Q38_INT4_DIR);
    snprintf(path,sizeof path,"%s/index.json",dir);
    FILE *f=fopen(path,"rb");
    if(!f){
        if(wanted>0){
            fprintf(stderr,"%s but %s cannot be opened "
                           "(tools/convert_qwen38_experts_%s.py%s%s writes it)\n",
                    int2?"a low-bit sidecar was asked for":"Q38_EXPERT_INT4=1",path,int2&&lb->mx?"mxfp4":"int4",
                    int2&&!lb->mx?" --lowbit ":"",int2&&!lb->mx?lb->name:"");exit(1);
        }
        return;
    }
    char *text=NULL,*arena=NULL;long size=-1;
    if(!fseek(f,0,SEEK_END))size=ftell(f);
    if(size<0||size>(16L<<20)||fseek(f,0,SEEK_SET)||!(text=(char*)malloc((size_t)size+1))||
       fread(text,1,(size_t)size,f)!=(size_t)size){
        fclose(f);q38_int4_refuse(dir,"index.json cannot be read");
    }
    fclose(f);text[size]=0;
    jval *root=json_parse(text,&arena);
    if(!root||root->t!=J_OBJ)q38_int4_refuse(dir,"index.json is not a JSON object");
    const char *format=jstr(root,"format"),*codes=jstr(root,"codes"),*scales=jstr(root,"scales");
    if(int2){
        if(!format||strcmp(format,lb->format)||q38_json_int(root,"version")!=Q38_INT2_VERSION||
           !codes||strcmp(codes,lb->codes)||!scales||strcmp(scales,lb->scales)||
           q38_json_int(root,"group_size")!=lb->gs){
            char why[400];
            snprintf(why,sizeof why,"index.json is not format %s version 1 (codes %s, scales %s, groups of %d)",
                     lb->format,lb->codes,lb->scales,lb->gs);
            q38_int4_refuse(dir,why);
        }
    } else if(!format||strcmp(format,Q38_INT4_FORMAT)||q38_json_int(root,"version")!=Q38_INT4_VERSION||
       !codes||strcmp(codes,"planar64-v8")||!scales||strcmp(scales,"f32-per-64")||
       q38_json_int(root,"group_size")!=XF_BLOCK)
        q38_int4_refuse(dir,"index.json is not format " Q38_INT4_FORMAT " version 1, int4 codes v+8 "
                            "in planar blocks of 64 with f32 scales per 64");
    Q38Int4Experts *x=(Q38Int4Experts*)calloc(1,sizeof(*x));
    if(!x){fprintf(stderr,"OOM int4 expert index\n");exit(1);}
    int rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter};
    x->bits=int2?lb->bits:4;x->lb=lb;
    if(int2&&lb->mx)q38_mx4_sizes(x,c->hidden,c->inter);   /* any width: a short last group rounds up */
    else if(int2){
        for(int k=0;k<3;k++)if(!xl_layout_ok(cols[k]))
            q38_int4_refuse(dir,"the low-bit formats need widths that are multiples of 128");
        for(int k=0;k<3;k++){
            x->code_bytes[k]=(int64_t)rows[k]*(int64_t)q38_lb_code_bytes(lb,cols[k]);
            x->q_bytes[k]=(int64_t)rows[k]*(int64_t)q38_lb_scale_bytes(lb,cols[k]);
            x->scale_count[k]=rows[k];
            x->q_off+=x->code_bytes[k];
        }
        x->scale_off=x->q_off+x->q_bytes[0]+x->q_bytes[1]+x->q_bytes[2];
    } else for(int k=0;k<3;k++){
        x->code_bytes[k]=(int64_t)rows[k]*q38_int4_row_bytes(cols[k]);
        x->scale_count[k]=(int64_t)rows[k]*q38_int4_groups(cols[k]);
        x->scale_off+=x->code_bytes[k];
    }
    if(!(int2&&lb->mx))x->record_bytes=x->scale_off+
        (x->scale_count[0]+x->scale_count[1]+x->scale_count[2])*(int64_t)sizeof(float);
    if(q38_json_int(root,"layers")!=c->layers||q38_json_int(root,"experts")!=c->experts||
       q38_json_int(root,"hidden_size")!=c->hidden||
       q38_json_int(root,"moe_intermediate_size")!=c->inter||
       q38_json_int(root,"record_bytes")!=x->record_bytes||x->scale_off%(int64_t)sizeof(float))
        q38_int4_refuse(dir,"index.json was written for another geometry than config.json's");
    if(int2&&lb->vq){
        /* the codebooks, row-major int8: vq2 256 x 8, vq1 1024 x 16; per coordinate
         * max|a| + max|b| <= 127, so any sum is an int8 */
        const int nb=lb->vq==2?VQ1_BOOK:VQ2_BOOK,dim=lb->vq==2?16:8;
        int8_t *dsta,*dstb;
        if(lb->vq==2){
            if(!(x->vq1b=(Vq1Books*)calloc(1,sizeof(Vq1Books)))){fprintf(stderr,"OOM vq1 codebooks\n");exit(1);}
            dsta=&x->vq1b->a[0][0];dstb=&x->vq1b->b[0][0];
        } else {
            if(!(x->vqb=(Vq2Books*)calloc(1,sizeof(Vq2Books)))){fprintf(stderr,"OOM vq2 codebooks\n");exit(1);}
            dsta=&x->vqb->a[0][0];dstb=&x->vqb->b[0][0];
        }
        jval *books=json_get(root,"codebooks");
        for(int which=0;which<2;which++){
            jval *list=books&&books->t==J_OBJ?json_get(books,which?"b":"a"):NULL;
            if(!list||list->t!=J_ARR||list->len!=nb*dim)q38_int4_refuse(dir,"index.json has no codebooks of the format's size");
            int8_t *dst=which?dstb:dsta;
            for(int i=0;i<nb*dim;i++){
                const jval *v=list->kids[i];
                if(v->t!=J_NUM||v->num!=floor(v->num)||v->num<-127||v->num>127)
                    q38_int4_refuse(dir,"a codebook entry is not an integer in -127..127");
                dst[i]=(int8_t)v->num;
            }
        }
        int top_a[16]={0},top_b[16]={0};
        for(int e=0;e<nb;e++)for(int j=0;j<dim;j++){
            int a=abs(dsta[e*dim+j]),b=abs(dstb[e*dim+j]);
            if(a>top_a[j])top_a[j]=a;
            if(b>top_b[j])top_b[j]=b;
        }
        for(int j=0;j<dim;j++)if(top_a[j]+top_b[j]>127)q38_int4_refuse(dir,"the codebooks' sums leave int8");
    }
    jval *complete=json_get(root,"complete"),*done=json_get(root,"done");
    /* Q38_EXPERT_PARTIAL=1: a sidecar still being written serves the layers it lists as
     * done, the others keep the snapshot's experts -- the sequential calibration
     * (tools/convert_qwen38_experts_int4.py --dump-target) dumps the inputs a model with
     * its first layers already quantized gives the next ones. CPU only. */
    const char *pe=getenv("Q38_EXPERT_PARTIAL");
    int partial=pe&&pe[0]=='1'&&(!complete||complete->t!=J_BOOL||!complete->boolean)&&done&&done->t==J_ARR&&done->len>0;
    uint8_t *have=NULL;
    if(partial){
        have=(uint8_t*)calloc((size_t)c->layers,1);
        if(!have){fprintf(stderr,"OOM partial sidecar\n");exit(1);}
        for(int i=0;i<done->len;i++){const jval *v=done->kids[i];if(v->t==J_NUM&&v->num>=0&&v->num<c->layers)have[(int)v->num]=1;}
        int n=0;for(int l=0;l<c->layers;l++)n+=have[l];
        fprintf(stderr,"[qwen38] %s: partial sidecar (Q38_EXPERT_PARTIAL=1), %d of %d layers; the others keep "
                       "the snapshot's experts\n",dir,n,c->layers);
    }
    if(!partial&&(!complete||complete->t!=J_BOOL||!complete->boolean)){
        int layers_done=done&&done->t==J_ARR?done->len:0;
        if(wanted>0){
            fprintf(stderr,"[qwen38] %s: conversion incomplete (%d of %d layers); "
                           "Q38_EXPERT_INT4=1 refuses to fall back to FP8\n",dir,layers_done,c->layers);exit(1);
        }
        fprintf(stderr,"[qwen38] %s: conversion incomplete (%d of %d layers); "
                       "the routed experts stay as the snapshot has them\n",dir,layers_done,c->layers);
        json_free(root);free(arena);free(text);free(x->vqb);free(x->vq1b);free(x);
        return;
    }
    json_free(root);free(arena);free(text);
    st_init(&x->S,dir);
    x->fd=(int*)malloc((size_t)c->layers*sizeof(int));
    x->off=(int64_t*)malloc((size_t)c->layers*(size_t)c->experts*sizeof(int64_t));
    if(!x->fd||!x->off){fprintf(stderr,"OOM int4 expert index\n");exit(1);}
    for(int layer=0;layer<c->layers;layer++){
        x->fd[layer]=-1;
        for(int expert=0;expert<c->experts;expert++)x->off[(int64_t)layer*c->experts+expert]=-1;
    }
    for(int layer=m->range_begin;layer<m->range_end;layer++)
        for(int expert=0;expert<c->experts&&(!have||have[layer]);expert++){
            int fd=-1;int64_t start=-1;
            if(q38_int4_record_at(m,x,layer,expert,&fd,&start)||
               (x->fd[layer]>=0&&fd!=x->fd[layer])){
                char why[160];
                snprintf(why,sizeof why,"layer %d expert %d is missing or is not one %s "
                         "record of %lld bytes",layer,expert,int2?lb->name:"int4-g64",(long long)x->record_bytes);
                q38_int4_refuse(dir,why);
            }
            x->fd[layer]=fd;x->off[(int64_t)layer*c->experts+expert]=start;
        }
    free(have);
    q38_x4_mirrors(x,snap,int2?lb->dir:Q38_INT4_DIR);
    m->x4=x;
}

/* Point a slot's three matrices into one record (a slab or a mapping). */
static void q38_bind_int4_record(Model *m,Slot *slot,uint8_t *record) {
    Cfg *c=&m->c;const Q38Int4Experts *x=m->x4;
    int rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter};
    Q38Weight *dst[3]={&slot->gate,&slot->up,&slot->down};
    uint8_t *codes=record;float *scales=(float*)(record+x->scale_off);
    if(x->lb&&x->lb->mx){
        int64_t code_off[3],scale_off[3];q38_mx4_offsets(x,code_off,scale_off);
        for(int k=0;k<3;k++){
            Q38Weight *weight=dst[k];q38_weight_free(weight);
            weight->data=record+code_off[k];weight->x2q=record+scale_off[k];weight->rows=rows[k];weight->cols=cols[k];
            weight->elements=(int64_t)rows[k]*cols[k];weight->scale_count=x->scale_count[k];weight->kind=Q38_WEIGHT_MXFP4;
        }
        return;
    }
    if(x->lb){
        const uint8_t *q=record+x->q_off;
        for(int k=0;k<3;k++){
            Q38Weight *weight=dst[k];q38_weight_free(weight);
            weight->data=codes;weight->x2q=q;weight->scales=scales;weight->rows=rows[k];weight->cols=cols[k];
            weight->elements=(int64_t)rows[k]*cols[k];weight->scale_count=x->scale_count[k];
            weight->kind=x->lb->vq==2?Q38_WEIGHT_VQ1:x->lb->vq?Q38_WEIGHT_VQ2:x->lb->gs==32?Q38_WEIGHT_INT2G32:Q38_WEIGHT_LOWBIT16;
            weight->lbits=x->lb->bits;weight->vqb=x->vqb;weight->vq1b=x->vq1b;
            codes+=x->code_bytes[k];q+=x->q_bytes[k];scales+=x->scale_count[k];
        }
        return;
    }
    for(int k=0;k<3;k++){
        Q38Weight *weight=dst[k];q38_weight_free(weight);
        weight->data=codes;weight->scales=scales;weight->rows=rows[k];weight->cols=cols[k];
        weight->elements=(int64_t)rows[k]*cols[k];weight->scale_count=x->scale_count[k];
        weight->kind=Q38_WEIGHT_INT4G64;
        codes+=x->code_bytes[k];scales+=x->scale_count[k];
    }
}

/* int2/int3-g16, vq2 and int4-g64 experts held interleaved by 16 for the CPU (lowbit_g16.h
 * xl16_*, vq2_g32.h vq2r16_*, expert_ffn.h xf16_*): 1 for int2/int3-g16, 2 for vq2, 3 for
 * int4-g64, 0 for the rows. A read slot, not a mapped one, and every matrix whole groups (the
 * experts' shapes are). Q38_ILV16=0 keeps the rows. */
static int q38_lb_r16(const Model *m) {
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_ILV16");on=!(e&&!strcmp(e,"0"));}
    const Q38Int4Experts *x=m->x4; const int H=m->c.hidden,F=m->c.inter;
    if(!on||!x||H%16||F%16)return 0;
#ifdef XF16_ON
    if(!x->lb&&H%XF_BLOCK==0&&F%XF_BLOCK==0)return 3;   /* int8 activations per 32 where the rows take f32 */
#endif
    if(!x->lb)return 0;
#ifdef XL16_ON
    if(!x->lb->vq&&x->lb->gs==16&&H%128==0&&F%128==0)return 1;
#endif
#ifdef VQ2R16_ON
    if(x->lb->vq==1&&H%64==0&&F%64==0)return 2;
#endif
    return 0;
}
/* One read per miss, into the slot's own slab; with COLI_MAP_EXPERTS=1 the
 * slot points into the mapped file instead, as the FP8 path does. Safe from
 * the parallel batch loader: every job owns a distinct slot. */
/* A loader thread's read buffer, freed when the thread ends. A `static __thread` pointer
 * outlived its thread: libgomp ends the threads a smaller team leaves out and starts new
 * ones for a larger, and each new one took a buffer of its own (an int4-g64 record is
 * 2.6 MiB) that the one it replaced never gave back (#2592). */
enum { Q38_SCRATCH_INT4, Q38_SCRATCH_GGUF, Q38_SCRATCH_N };
typedef struct { uint8_t *p[Q38_SCRATCH_N]; int64_t cap[Q38_SCRATCH_N]; } Q38Scratch;
static pthread_key_t g_q38_scratch_key;
static pthread_once_t g_q38_scratch_once = PTHREAD_ONCE_INIT;
static void q38_scratch_free(void *v) {
    Q38Scratch *s = (Q38Scratch *)v;
    for (int i = 0; i < Q38_SCRATCH_N; i++) free(s->p[i]);
    free(s);
}
static void q38_scratch_key(void) {
    if (pthread_key_create(&g_q38_scratch_key, q38_scratch_free)) { fprintf(stderr, "Qwen3.8: no thread key for the read buffers\n"); exit(1); }
}
static uint8_t *q38_scratch(int which, int64_t bytes) {
    pthread_once(&g_q38_scratch_once, q38_scratch_key);
    Q38Scratch *s = (Q38Scratch *)pthread_getspecific(g_q38_scratch_key);
    if (!s) {
        s = (Q38Scratch *)calloc(1, sizeof *s);
        if (!s || pthread_setspecific(g_q38_scratch_key, s)) { fprintf(stderr, "OOM expert read buffer\n"); exit(1); }
    }
    if (s->cap[which] < bytes) {
        free(s->p[which]);
        s->p[which] = (uint8_t *)malloc((size_t)bytes);
        if (!s->p[which]) { fprintf(stderr, "OOM expert read buffer\n"); exit(1); }
        s->cap[which] = bytes;
    }
    return s->p[which];
}

static void q38_load_int4_record(Model *m,int layer,int expert,Slot *slot) {
    Q38Int4Experts *x=m->x4;
    int fd=x->fd[layer];int64_t off=x->off[(int64_t)layer*m->c.experts+expert];
    const uint8_t *mapped=(const uint8_t*)st_map_shard_range(fd,off,x->record_bytes);
    if(mapped){
        q38_bind_int4_record(m,slot,(uint8_t*)mapped);
        free(slot->int4_slab);slot->int4_slab=NULL;slot->int4_slab_bytes=0;
        return;
    }
    if(!slot->int4_slab||slot->int4_slab_bytes!=x->record_bytes){
        void *replacement=realloc(slot->int4_slab,(size_t)x->record_bytes);
        if(!replacement){fprintf(stderr,"OOM int4 expert record\n");exit(1);}
        slot->int4_slab=replacement;slot->int4_slab_bytes=x->record_bytes;
    }
    const int lr=q38_lb_r16(m);
    if(lr){   /* int2/int3-g16, vq2, int4-g64: read beside, interleave into the slot (each loader thread its buffer) */
        uint8_t *raw=q38_scratch(Q38_SCRATCH_INT4,x->record_bytes);
        q38_x4_read(m,layer,expert,raw,x->record_bytes,"pread Qwen3.8 int4 expert");
        q38_bind_int4_record(m,slot,raw);   /* the three matrices' fields, then their interleaved form */
        Q38Weight *dst[3]={&slot->gate,&slot->up,&slot->down}; uint8_t *o=(uint8_t*)slot->int4_slab;
        for(int k=0;k<3;k++){
            Q38Weight *w=dst[k]; size_t gb=0;
#ifdef XL16_ON
            if(lr==1){xl16_pack(o,(const uint8_t*)w->data,w->x2q,w->scales,w->rows,w->lbits,w->cols);gb=xl16_group_bytes(w->lbits,w->cols);}
#endif
#ifdef VQ2R16_ON
            if(lr==2){vq2r16_pack(o,(const uint8_t*)w->data,w->x2q,w->scales,w->rows,w->cols);gb=vq2r16_group_bytes(w->cols);}
#endif
#ifdef XF16_ON
            if(lr==3){xf16_pack(o,(const uint8_t*)w->data,w->scales,w->rows,w->cols);gb=xf16_group_bytes(w->cols);}
#endif
            w->data=o;w->x2q=NULL;w->scales=NULL;w->r16=1;
            o+=(size_t)(w->rows/16)*gb;
        }
        return;
    }
    q38_bind_int4_record(m,slot,(uint8_t*)slot->int4_slab);
    q38_x4_read(m,layer,expert,slot->int4_slab,slot->int4_slab_bytes,"pread Qwen3.8 int4 expert");
}

/* GGUF mode: expert eid's three matrices, each a slice of its projection's 3D tensor
 * ([experts][rows][cols], the rows ggml blocks), read into the slot as they are. */
/* The layer's three expert tensors, checked: looked up (and marked used) on one
 * thread, so the parallel batch below only reads. */
static void q38_gg_expert_tensors(Model *m,int layer,const gguf_tensor *t[3]) {
    const Cfg *c=&m->c; const int H=c->hidden,I=c->inter;
    static const char *kn[3]={"ffn_gate_exps","ffn_up_exps","ffn_down_exps"};
    const int os[3]={I,I,H},is[3]={H,H,I};
    for(int k=0;k<3;k++){
        char nm[96]; snprintf(nm,sizeof nm,"blk.%d.%s.weight",layer,kn[k]);
        t[k]=q38_gg_find(nm);
        if(!t[k]||t[k]->ne[0]!=is[k]||t[k]->ne[1]!=os[k]||t[k]->ne[2]!=c->experts||t[k]->ne[3]!=1){fprintf(stderr,"GGUF: %s missing or not [%d][%d][%d]\n",nm,c->experts,os[k],is[k]);exit(1);}
        if(gq_row_bytes(t[k]->type,is[k])<=0||(!gq_blk_decoder(t[k]->type)&&t[k]->type!=GQ_F32&&t[k]->type!=GQ_F16&&t[k]->type!=GQ_BF16)){fprintf(stderr,"GGUF %s: type %s is not supported\n",nm,gq_type_name(t[k]->type));exit(1);}
    }
}

/* Expert eid's rows of tensor k (0 gate, 1 up, 2 down) into the slot: a pread, safe in parallel. */
static void q38_gg_read_expert_k(Model *m,const gguf_tensor *const t[3],int eid,Slot *s,int k) {
    const Cfg *c=&m->c; const int H=c->hidden,I=c->inter;
    Q38Weight *dst[3]={&s->gate,&s->up,&s->down}; const int os[3]={I,I,H},is[3]={H,H,I};
    int64_t rb=gq_row_bytes(t[k]->type,is[k]),eb=rb*os[k];
    Q38Weight *w=dst[k]; const int st=q38_gg_held_type(t[k]->type,os[k],is[k]);
    if(w->kind!=Q38_WEIGHT_GGML||w->gq_type!=st||w->rows!=os[k]||w->cols!=is[k]||!w->owns_data){
        q38_weight_free(w);
        w->data=malloc((size_t)(gq_row_bytes(st,is[k])*os[k])); if(!w->data){fprintf(stderr,"OOM GGUF expert\n");exit(1);}
        w->kind=Q38_WEIGHT_GGML;w->gq_type=st;w->rows=os[k];w->cols=is[k];w->elements=(int64_t)os[k]*is[k];w->owns_data=1;
    }
    if(st!=t[k]->type){   /* read beside, interleave into the slot (each loader thread its buffer) */
        uint8_t *raw=q38_scratch(Q38_SCRATCH_GGUF,eb);
        q38_gg_read(t[k],raw,(int64_t)eid*eb,eb);
        gq_r16_pack(st,(uint8_t*)w->data,raw,os[k],is[k]);
        return;
    }
    q38_gg_read(t[k],w->data,(int64_t)eid*eb,eb);
}
/* Q38_READ_SPLIT (local, on): a GGUF expert's three tensors read as three jobs, each its own
 * thread, instead of one after the other in one job. Under a RAM cap a decode step's few misses a
 * layer (about two) were two jobs of three serial reads of about 0.5 MB (1.2 ms an expert on an
 * NVMe at queue depth 1), the other threads idle: the three in flight together at the same depth
 * the disk serves them. The bytes and where they land are the same. 0: one job an expert. */
static int q38_read_split(void) {
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_READ_SPLIT");on=!(e&&*e=='0');}
    return on;
}
/* Expert eid's rows of the three tensors into the slot: preads only, safe in parallel. */
static void q38_gg_read_expert(Model *m,const gguf_tensor *const t[3],int eid,Slot *s) {
#ifdef _OPENMP
    if(q38_read_split()&&!omp_in_parallel()){   /* the default team (#2592: no team of another size) */
        #pragma omp parallel for schedule(static)
        for(int k=0;k<3;k++)q38_gg_read_expert_k(m,t,eid,s,k);
        return;
    }
#endif
    for(int k=0;k<3;k++)q38_gg_read_expert_k(m,t,eid,s,k);
}

static void q38_gg_load_expert(Model *m,int layer,int eid,Slot *s) {
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m,layer,t); q38_gg_read_expert(m,t,eid,s);
}

static void q38_load_expert(Model *m,int layer,int eid,Slot *s) {
    Cfg *c=&m->c; int H=c->hidden,I=c->inter; char nm[320],sn[340];
    if(g_q38_gguf){
        double started=now_s();
        q38_gg_load_expert(m,layer,eid,s);
        q38_tm_add(m,Q38_TM_EXPERT_READ,started);m->expert_weight_reads++;
        return;
    }
    if(q38_layer_int4(m,layer)){
        double started=now_s();
        q38_load_int4_record(m,layer,eid,s);
        q38_tm_add(m,Q38_TM_EXPERT_READ,started);m->expert_weight_reads++;
        return;
    }
    q38_name(m,nm,sizeof nm,layer,"mlp.experts.gate_up_proj");
    if(st_has(&m->S,nm)){
        st_tensor *t=st_find(&m->S,nm);
        if(t->rank!=3||t->shape[0]!=c->experts||t->shape[1]!=2*I||t->shape[2]!=H){fprintf(stderr,"invalid %s\n",nm);exit(1);}
        int64_t base=(int64_t)eid*2*I*H;
        q38_load_expert_slice(m,nm,t,base,&s->gate,I,H);
        q38_load_expert_slice(m,nm,t,base+(int64_t)I*H,&s->up,I,H);
        q38_name(m,nm,sizeof nm,layer,"mlp.experts.down_proj"); t=st_find(&m->S,nm);
        if(!t||t->rank!=3||t->shape[0]!=c->experts||t->shape[1]!=H||t->shape[2]!=I){fprintf(stderr,"invalid %s\n",nm);exit(1);}
        q38_load_expert_slice(m,nm,t,(int64_t)eid*H*I,&s->down,H,I);
        return;
    }
    if(q38_try_load_native_fp8_expert(m,layer,eid,s))return;
    const char *kind[3]={"gate_proj","up_proj","down_proj"};Q38Weight *dst[3]={&s->gate,&s->up,&s->down};
    int os[3]={I,I,H},is[3]={H,H,I};
    for(int k=0;k<3;k++){
        char suf[192]; snprintf(suf,sizeof suf,"mlp.experts.%d.%s.weight",eid,kind[k]);q38_name(m,nm,sizeof nm,layer,suf);
        st_tensor *t=st_find(&m->S,nm); if(!t){fprintf(stderr,"missing %s\n",nm);exit(1);}
        if(t->dtype==4){snprintf(sn,sizeof sn,"%s_scale_inv",nm);q38_load_fp8_expert_weight(m,nm,sn,dst[k],os[k],is[k]);}
        else q38_load_expert_weight(m,nm,dst[k],os[k],is[k]);
    }
}

/* One byte per expert: routed in this turn or not. The dashboard's Brain tab
 * reads it as the HITS bitmap after every turn (serve_hits in qwen38.c),
 * cleared there. Marked on both lookup paths, single and batched. */
static pthread_mutex_t g_q38_ehit_mx=PTHREAD_MUTEX_INITIALIZER;
static void q38_ehit_mark(Model *m,int layer,int eid) {
    const Cfg *c=&m->c;
    /* The first touch can come from a parallel region (qwen36: the tier
     * warmstart's omp loop calls expert_get from twelve threads at once):
     * one thread published m->ehit while it was still filling the rows and
     * a sibling dereferenced m->ehit[layer] == NULL -- SIGSEGV in about one
     * run in twelve on a CUDA warmstart. Build the table privately, publish
     * it once under a lock (double-checked), and read it with acquire order. */
    uint8_t **ehit=__atomic_load_n(&m->ehit,__ATOMIC_ACQUIRE);
    if(!ehit){
        pthread_mutex_lock(&g_q38_ehit_mx);
        ehit=m->ehit;
        if(!ehit){
            ehit=(uint8_t**)calloc((size_t)c->layers,sizeof(uint8_t*));
            for(int i=0;i<c->layers;i++)ehit[i]=(uint8_t*)calloc((size_t)c->experts,1);
            /* published before ehit, so a thread that sees ehit sees estep too */
            __atomic_store_n(&m->estep,(uint8_t*)calloc((size_t)c->layers*c->experts,1),__ATOMIC_RELEASE);
            __atomic_store_n(&m->ehit,ehit,__ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_q38_ehit_mx);
    }
    if(layer>=0&&layer<c->layers&&eid>=0&&eid<c->experts){
        ehit[layer][eid]=1;
        uint8_t *es=__atomic_load_n(&m->estep,__ATOMIC_ACQUIRE);
        if(es)es[(size_t)layer*c->experts+eid]=1;
    }
}
/* The slot a full layer cache gives up: the least recently used outside `protect`
 * (NULL: none protected), and before it the least recently used of those whose expert
 * the Vulkan tier holds (vkt_ram_first: no second copy in RAM when RAM is short).
 * -1 when every slot is protected.
 * Q38_RAM_EXCL=1 (default off; g_q38_ram_excl = the CUDA tier's layers, 0 = off): the same
 * for an expert the CUDA tier holds in VRAM now, so the RAM cache keeps the experts the
 * card does not have. Which slot is given up never changes an expert's bytes. */
static int g_q38_ram_excl;
static unsigned long long g_q38_ram_excl_gave;   /* slots given up so */
static int q38_victim(const LCache *lc,int layer,const uint8_t *protect){
    int lru=-1,dev=-1,excl=layer<g_q38_ram_excl;
    for(int i=0;i<lc->n;i++){
        if(protect&&protect[i])continue;
        if(lc->slots[i].eid>=0&&(excl?qt_is_resident(layer,lc->slots[i].eid):vkt_ram_first(layer,lc->slots[i].eid))){
            if(dev<0||lc->slots[i].used<lc->slots[dev].used)dev=i;
            continue;
        }
        if(lru<0||lc->slots[i].used<lc->slots[lru].used)lru=i;
    }
    if(dev>=0){if(excl)g_q38_ram_excl_gave++;else vkt_ram_gave();return dev;}
    return lru;
}
/* Whether a layer cache may take one more slab. Under the free-RAM floor the
 * layer stops growing where it stands (cap = max(n, 1)) and recycles its slots,
 * so misses stream from disk instead of pushing new slabs into the pagefile. */
static double g_q38_ram_floor_gb = 1.0;   /* tests raise it to take this path */
static int q38_cache_grow_ok(LCache *lc) {
    if(lc->n>=lc->cap)return 0;
    if(lc->n==0&&lc->cap<=1)return 1;
    double avail=compat_mem_available_gb();
    if(avail<=0||avail>=g_q38_ram_floor_gb)return 1;
    static int said;
    if(!said){
        said=1;
        fprintf(stderr,"[qwen38] RAM: %.2f GB available, under %.1f GB: the expert RAM caches stop growing "
                       "(each layer keeps the slots it has) and misses stream from disk\n",avail,g_q38_ram_floor_gb);
    }
    lc->cap=lc->n>0?lc->n:1;
    return lc->n<lc->cap;
}
static Slot *q38_expert_get(Model *m,int layer,int eid) {
    q38_ehit_mark(m,layer,eid);
    LCache *lc=&m->cache[layer]; int si=lc->by_expert[eid];
    if(si>=0){m->hits++;lc->slots[si].used=++m->clock;return &lc->slots[si];}
    m->miss++; Slot *s;
    if(q38_cache_grow_ok(lc)){s=&lc->slots[lc->n++];s->eid=-1;}
    else {
        int victim=q38_victim(lc,layer,NULL);
        s=&lc->slots[victim];if(s->eid>=0)lc->by_expert[s->eid]=-1;
    }
    s->eid=-1;q38_load_expert(m,layer,eid,s);s->eid=eid;s->used=++m->clock;lc->by_expert[eid]=(int)(s-lc->slots);return s;
}

typedef struct {
    int expert;
    Slot *slot;
    st_tensor *weight[3];
} Q38ExpertLoadJob;

/* Reserve an entire routed demand set on the main thread, fill distinct slots
 * in parallel, then publish every cache index on the main thread.  Demand-set
 * residents are protected from victim selection, so no worker can overwrite a
 * slot another selected expert will consume.  Smaller caches and heterogeneous
 * layouts retain the serial LRU path. */
/* Says once per model why the parallel read path is not taken, so a slow
 * prefill on a small cache or a converted container is not a mystery. */
static int q38_expert_batch_fallback(Model *m,Q38ExpertBatchFallback reason,
                                     int layer,int first,int second) {
    if(m->expert_batch_fallback!=Q38_EXPERT_BATCH_FALLBACK_NONE)return 0;
    m->expert_batch_fallback=reason;
    fprintf(stderr,"[qwen38 expert I/O] parallel reads unavailable: ");
    switch(reason){
    case Q38_EXPERT_BATCH_FALLBACK_DISABLED:
        fprintf(stderr,"Q38_EXPERT_PARALLEL_READS=0");break;
    case Q38_EXPERT_BATCH_FALLBACK_CACHE_CAPACITY:
        fprintf(stderr,"cache holds %d experts/layer but the route needs %d; "
                       "lower --ctx/Q38_MAXT or raise --ram",first,second);break;
    case Q38_EXPERT_BATCH_FALLBACK_SCALE_BANK:
        fprintf(stderr,"layer %d has no compatible resident FP8 scale bank",layer);break;
    case Q38_EXPERT_BATCH_FALLBACK_DUPLICATE:
        fprintf(stderr,"layer %d route repeats expert %d",layer,first);break;
    case Q38_EXPERT_BATCH_FALLBACK_LAYOUT:
        fprintf(stderr,"layer %d expert %d is not native block-FP8",layer,first);break;
    default:
        fprintf(stderr,"unknown reason");break;
    }
    fprintf(stderr,"; using serial expert reads\n");
    return 0;
}

static int q38_expert_get_batch(Model *m,int layer,const int *experts,int count,
                                Slot **selected) {
    if(!experts||!selected||count<2)return 0;
    if(!m->expert_parallel_reads)
        return q38_expert_batch_fallback(m,Q38_EXPERT_BATCH_FALLBACK_DISABLED,layer,0,0);
    LCache *cache=&m->cache[layer];
    q38_cache_grow_ok(cache);   /* low RAM freezes the cap before the demand set is sized against it */
    if(count>cache->cap)
        return q38_expert_batch_fallback(m,Q38_EXPERT_BATCH_FALLBACK_CACHE_CAPACITY,
                                         layer,cache->cap,count);
    int x4=q38_layer_int4(m,layer),gg=g_q38_gguf;
    const gguf_tensor *ggt[3]={0};
    if(gg)q38_gg_expert_tensors(m,layer,ggt);
    if(!x4&&!gg&&!q38_prepare_expert_scale_bank(m,layer))
        return q38_expert_batch_fallback(m,Q38_EXPERT_BATCH_FALLBACK_SCALE_BANK,layer,0,0);
    /* The demand set is no longer bounded by the decode top-k: the MoE prefill
     * hands over the whole chunk union (up to the cache cap) so its loads run
     * one OMP wave instead of serial groups of Q38_MAX_TOPK.  Load grouping
     * never touches FP order: routed outputs are written per assignment and
     * the per-position expert sum follows the router order, so a bigger wave
     * only changes WHICH slots serve the reads, not the arithmetic. */
    Q38ExpertLoadJob *jobs=malloc((size_t)count*sizeof(*jobs));
    if(!jobs)return 0;
    for(int index=0;index<count;index++){
        int expert=experts[index];
        if(expert<0||expert>=m->c.experts){free(jobs);return 0;}
        q38_ehit_mark(m,layer,expert);
        for(int previous=0;previous<index;previous++)
            if(experts[previous]==expert){
                free(jobs);
                return q38_expert_batch_fallback(m,Q38_EXPERT_BATCH_FALLBACK_DUPLICATE,
                                                 layer,expert,0);
            }
        int slot_index=cache->by_expert[expert];
        if(slot_index>=0){
            if(slot_index>=cache->n||cache->slots[slot_index].eid!=expert){free(jobs);return 0;}
            continue;
        }
        st_tensor *weight[3];
        if(!x4&&!gg&&!q38_native_fp8_expert_tensors(m,layer,expert,weight)){
            free(jobs);
            return q38_expert_batch_fallback(m,Q38_EXPERT_BATCH_FALLBACK_LAYOUT,
                                             layer,expert,0);
        }
    }
    unsigned char *protected_slots=(unsigned char*)calloc((size_t)cache->cap,1);
    if(!protected_slots){fprintf(stderr,"OOM expert batch reservations\n");exit(1);}
    for(int index=0;index<count;index++){
        int slot_index=cache->by_expert[experts[index]];
        if(slot_index>=0)protected_slots[slot_index]=1;
    }
    int job_count=0;
    for(int index=0;index<count;index++){
        int expert=experts[index],slot_index=cache->by_expert[expert];Slot *slot;
        if(slot_index>=0){
            slot=&cache->slots[slot_index];m->hits++;
        }else{
            m->miss++;
            if(cache->n<cache->cap){
                slot=&cache->slots[cache->n++];slot->eid=-1;
            }else{
                int victim=q38_victim(cache,layer,protected_slots);
                if(victim<0){
                    fprintf(stderr,"Qwen3.8 expert demand set has no reservable cache slot\n");
                    exit(1);
                }
                slot=&cache->slots[victim];
                if(slot->eid>=0)cache->by_expert[slot->eid]=-1;
            }
            slot->eid=-1;jobs[job_count].expert=expert;jobs[job_count].slot=slot;
            if(!x4&&!gg&&!q38_native_fp8_expert_tensors(m,layer,expert,jobs[job_count].weight)){
                fprintf(stderr,"Qwen3.8 expert layout changed during batch reservation\n");exit(1);
            }
            job_count++;
        }
        slot->used=++m->clock;selected[index]=slot;
        protected_slots[slot-cache->slots]=1;
    }
    free(protected_slots);
    if(job_count){
        double started=now_s();
        /* the default team, whatever the jobs: one as large as the jobs changed size from
         * batch to batch, and libgomp ended and started threads at each change (#2592) */
        if(gg&&q38_read_split()){   /* Q38_READ_SPLIT: a job a tensor */
            #pragma omp parallel for schedule(static)
            for(int jk=0;jk<3*job_count;jk++)q38_gg_read_expert_k(m,ggt,jobs[jk/3].expert,jobs[jk/3].slot,jk%3);
        } else {
            #pragma omp parallel for schedule(static) if(job_count>1)
            for(int job=0;job<job_count;job++){
                if(gg)q38_gg_read_expert(m,ggt,jobs[job].expert,jobs[job].slot);
                else if(x4)q38_load_int4_record(m,layer,jobs[job].expert,jobs[job].slot);
                else q38_load_native_fp8_ranges(m,layer,jobs[job].expert,jobs[job].slot,
                                                jobs[job].weight);
            }
        }
        q38_tm_add(m,Q38_TM_EXPERT_READ,started);
        m->expert_weight_reads+=(uint64_t)job_count*(gg?3:x4?1:2);
        if(!x4&&!gg)m->expert_pair_reads+=(uint64_t)job_count;
        if(job_count>1)m->expert_parallel_batches++;
        for(int job=0;job<job_count;job++){
            Slot *slot=jobs[job].slot;slot->eid=jobs[job].expert;
            cache->by_expert[jobs[job].expert]=(int)(slot-cache->slots);
        }
    }
    free(jobs);
    return 1;
}

/* PLE row `row`: its part and the row within it */
static int q38_ple_locate(const Model *m,int64_t row,int64_t *local) {
    const Cfg *c=&m->c;
    if(m->ple_gg){
        const gguf_tensor *t=m->ple_gg;
        Q38_NEED(row>=0&&row<t->ne[1],"PLE row out of range: %lld",(long long)row);
        *local=row;
        return 0;
    }
    int p=0;
    while(p+1<m->ple_part_count&&row>=m->ple_part_start[p+1])p++;
    if(p>=m->ple_part_count||row<m->ple_part_start[p]){fprintf(stderr,"PLE row out of range: %lld\n",(long long)row);exit(1);}
    *local=row-m->ple_part_start[p];
    Q38_NEED(c->ngram_head_dim>0&&*local>=0&&*local<=INT64_MAX/c->ngram_head_dim,
             "PLE row byte offset overflows");
    return p;
}

/* count adjacent rows of part p from row `local` on, in ONE read, decoded into out (count rows
 * of ngram_head_dim). Each value is decoded on its own (e4m3 times the scale, ggml block
 * dequant, or float conversion), so a row's floats are the one-row read's bits wherever it
 * sits in the run. */
static void q38_ple_rows(Model *m,int p,int64_t local,int count,float *out) {
    Cfg *c=&m->c;
    if(m->ple_gg){   /* GGUF: count adjacent rows of the table's ggml blocks in ONE read */
        const gguf_tensor *t=m->ple_gg; int64_t rb=gq_row_bytes(t->type,c->ngram_head_dim);
        Q38_NEED(count>=1&&local>=0&&local<=t->ne[1]-count&&rb>0&&count<=INT64_MAX/rb,
                 "PLE row run out of range");
        int64_t nb=(int64_t)count*rb;
        uint8_t stack[4096],*raw=nb<=(int64_t)sizeof stack?stack:(uint8_t*)malloc((size_t)nb);
        if(!raw){fprintf(stderr,"OOM PLE rows\n");exit(1);}
        q38_gg_read(t,raw,local*rb,nb);
        for(int i=0;i<count;i++)
            if(gq_dequant_row(t->type,raw+(int64_t)i*rb,out+(int64_t)i*c->ngram_head_dim,c->ngram_head_dim)){
                fprintf(stderr,"GGUF %s: type %s\n",t->name,gq_type_name(t->type));exit(1);
            }
        if(raw!=stack)free(raw);
        __atomic_fetch_add(&m->ple_reads,1,__ATOMIC_RELAXED);
        return;
    }
    st_tensor *t=m->ple_parts[p]; const char *nm=m->ple_part_names[p];
    int64_t n=(int64_t)count*c->ngram_head_dim;
    Q38_NEED(count>=1&&local<=INT64_MAX/c->ngram_head_dim-count,"PLE row run overflows");
    if(t->dtype==4){
        uint8_t stack[512],*raw=n<=(int64_t)sizeof stack?stack:(uint8_t*)malloc((size_t)n);
        if(!raw){fprintf(stderr,"OOM PLE rows\n");exit(1);}
        st_read_slice_raw_cap(&m->S,nm,local*c->ngram_head_dim,n,raw,n,1);
        for(int64_t d=0;d<n;d++)out[d]=e4m3_decode(raw[d])*m->ple_weight_scale;
        if(raw!=stack)free(raw);
    } else st_read_slice_f32(&m->S,nm,local*c->ngram_head_dim,n,out,1);
    __atomic_fetch_add(&m->ple_reads,1,__ATOMIC_RELAXED);
}

static void q38_ple_row(Model *m,int64_t row,float *out) {
    int64_t local; int p=q38_ple_locate(m,row,&local);
    __atomic_fetch_add(&m->ple_rows_wanted,1,__ATOMIC_RELAXED);
    q38_ple_rows(m,p,local,1,out);
}

static int64_t q38_hash_row(Model *m,int head,int ngram,int64_t cur,int64_t p1,int64_t p2) {
    uint64_t x=(uint64_t)cur*(uint64_t)m->ple_multipliers[0];
    x^=(uint64_t)p1*(uint64_t)m->ple_multipliers[1];
    if(ngram==3)x^=(uint64_t)p2*(uint64_t)m->ple_multipliers[2];
    int64_t sx=(int64_t)x,mod=m->ple_head_vocab[head],r=sx%mod;if(r<0)r+=mod;
    return m->ple_head_offset[head]+r;
}

/* Q38_PLE_COALESCE (default 1; 0 = one read per (token, head) as before): the
 * chunk's PLE rows are read once each, and rows adjacent in one part file come in one read
 * (at most 4 MiB of floats; no gap bytes are read to join two runs). Then every (token,
 * head) gets its row's floats copied: the same bits as its own read (q38_ple_rows), so the
 * tokens do not change -- tests/test_qwen38_ple_reads checks the bits and counts the reads.
 * 0: out of memory, nothing read (the caller reads row by row). */
typedef struct { int64_t row; int64_t at; } Q38PleRef;
static int q38_ple_ref_cmp(const void *a,const void *b) {
    const Q38PleRef *x=(const Q38PleRef*)a,*y=(const Q38PleRef*)b;
    if(x->row!=y->row)return x->row<y->row?-1:1;
    return (x->at>y->at)-(x->at<y->at);
}
#define Q38_PLE_STACK 128
static inline void q38_ple_pref_clear(Model *m) {
    free(m->ple_pref);
    m->ple_pref=NULL; m->ple_pref_rows=0;
}
static int q38_ple_coalesced(Model *m,const int64_t *rows,int64_t total,float *buffer) {
    Cfg *c=&m->c; int64_t dim=c->ngram_head_dim;
    int64_t run_max=((int64_t)4<<20)/(dim*(int64_t)sizeof(float)); if(run_max<1)run_max=1;
    Q38PleRef refs_s[Q38_PLE_STACK];
    int64_t uniq_s[Q38_PLE_STACK],run_first_s[Q38_PLE_STACK],run_local_s[Q38_PLE_STACK];
    int run_part_s[Q38_PLE_STACK],run_n_s[Q38_PLE_STACK];
    float rowbuf_s[8192];
    const int use_stk=total<=Q38_PLE_STACK;
    Q38PleRef *refs=use_stk?refs_s:(Q38PleRef*)malloc((size_t)total*sizeof *refs);
    int64_t *uniq=use_stk?uniq_s:(int64_t*)malloc((size_t)total*sizeof *uniq);       /* ref -> its unique row */
    int64_t *run_first=use_stk?run_first_s:(int64_t*)malloc((size_t)total*sizeof *run_first);   /* run -> its first unique row */
    int *run_part=use_stk?run_part_s:(int*)malloc((size_t)total*sizeof *run_part);
    int *run_n=use_stk?run_n_s:(int*)malloc((size_t)total*sizeof *run_n);
    int64_t *run_local=use_stk?run_local_s:(int64_t*)malloc((size_t)total*sizeof *run_local);
    float *rowbuf=NULL;
    if(!refs||!uniq||!run_first||!run_part||!run_n||!run_local)goto fail;
    for(int64_t i=0;i<total;i++){refs[i].row=rows[i];refs[i].at=i;}
    qsort(refs,(size_t)total,sizeof *refs,q38_ple_ref_cmp);
    int64_t nu=0,runs=0,prev_local=0; int prev_part=-1;
    for(int64_t k=0;k<total;k++){
        if(k&&refs[k].row==refs[k-1].row){uniq[k]=nu-1;continue;}
        int64_t local; int p=q38_ple_locate(m,refs[k].row,&local);
        if(runs&&p==prev_part&&local==prev_local+1&&run_n[runs-1]<run_max)run_n[runs-1]++;
        else{run_first[runs]=nu;run_part[runs]=p;run_local[runs]=local;run_n[runs]=1;runs++;}
        prev_part=p;prev_local=local;uniq[k]=nu++;
    }
    const int use_rb_stk=(nu*dim)<=(int64_t)(sizeof rowbuf_s/sizeof rowbuf_s[0]);
    rowbuf=use_rb_stk?rowbuf_s:(float*)malloc((size_t)nu*(size_t)dim*sizeof(float));
    if(!rowbuf)goto fail;
    #pragma omp parallel for schedule(dynamic) if(runs>1)
    for(int64_t r=0;r<runs;r++)q38_ple_rows(m,run_part[r],run_local[r],run_n[r],rowbuf+run_first[r]*dim);
    for(int64_t k=0;k<total;k++)
        memcpy(buffer+refs[k].at*dim,rowbuf+uniq[k]*dim,(size_t)dim*sizeof(float));
    __atomic_fetch_add(&m->ple_rows_wanted,(uint64_t)total,__ATOMIC_RELAXED);
    if(!use_stk){free(refs);free(uniq);free(run_first);free(run_part);free(run_n);free(run_local);}
    if(!use_rb_stk)free(rowbuf);
    return 1;
fail:
    if(!use_stk){free(refs);free(uniq);free(run_first);free(run_part);free(run_n);free(run_local);}
    if(rowbuf&&rowbuf!=rowbuf_s)free(rowbuf);
    return 0;
}


/* Anticipa le letture PLE all'inizio del forward invece di emetterle inline al
 * layer che le usa.
 *
 * Perche' si puo' fare, e perche' NON si puo' fare con gli esperti: gli indici
 * delle righe PLE sono funzione pura degli id dei token e della finestra di due
 * token che li precede -- q38_hash_row non guarda nessuno stato nascosto. Sono
 * quindi noti PRIMA che parta un solo calcolo. Gli esperti no: quelli dipendono
 * dal router del layer precedente, e per questo la loro finestra di anticipo e'
 * di un layer e non di tutto il forward.
 *
 * Il PLE cade sul layer 2 di 48, quindi fra l'emissione e l'uso ci sono due
 * layer interi di calcolo -- con il loro streaming di esperti, che su questo
 * motore e' la parte lenta. E' abbondantemente il tempo di far arrivare 16
 * righe da 160 byte.
 *
 * Sono anche letture PARALLELE invece che in fila: prima erano 16 pread seriali
 * a queue depth 1 per token, che in prefill diventano lunghezza-del-prompt per
 * 16, una alla volta.
 *
 * Riordino puro: stessi byte, letti prima. I token non cambiano, e il test lo
 * pretende invece di darlo per scontato. */
/* The PLE table's rows of ids[0..S) (ngram_heads a position): the two-token window is
 * SIMULATED, not moved: q38_ple moves it on its own as it runs, and moving it here would
 * advance it twice. */
static void q38_ple_hash_rows(Model *m,const int *ids,int S,int64_t *rows) {
    Cfg *c=&m->c;
    int64_t history[2]={0,0};
    int history_len=0;
    if(!m->mux_rows){history[0]=m->ple_history[0];history[1]=m->ple_history[1];history_len=m->ple_history_len;}
    for(int s=0;s<S;s++){
        if(m->mux_rows){   /* a multiplexed step: every row is the next token of its own conversation */
            const Q38Seq *q=m->mux_rows[s].seq;
            history[0]=q->ple_history[0];history[1]=q->ple_history[1];history_len=q->ple_history_len;
        }
        int64_t p1=history_len>=1?history[history_len-1]:c->eos_id;
        int64_t p2=history_len>=2?history[history_len-2]:c->eos_id;
        for(int h=0;h<c->ngram_heads;h++){
            int ng=h<c->heads_per_ngram?2:3;
            rows[(int64_t)s*c->ngram_heads+h]=q38_hash_row(m,h,ng,ids[s],p1,p2);
        }
        if(ids[s]==c->eos_id) history_len=0;
        else if(history_len==0){history[0]=ids[s];history_len=1;}
        else if(history_len==1){history[1]=ids[s];history_len=2;}
        else {history[0]=history[1];history[1]=ids[s];}
    }
}
/* The rows of positions from..S-1 of ids asked of the OS ahead (gguf_advise): a speculative
 * step knows a verify's tokens one by one, each a draft frame before the verify reads their
 * rows at its start (q38_ple_prefetch), which then find them read. A GGUF's table only. */
static void q38_ple_advise(Model *m,const int *ids,int S,int from) {
    Cfg *c=&m->c;
    if(!m->ple_gg||c->ple_layer<0||S<1||from>=S||c->ngram_heads<1||c->ngram_head_dim<1||m->mux_rows) return;
    static int on=-1;
    if(on<0) on=q38_env_bool("Q38_PLE_ADVISE",1);
    if(!on) return;
    int64_t rows[Q38_SPEC_ROWS*64];
    if(S>Q38_SPEC_ROWS||c->ngram_heads>64) return;
    q38_ple_hash_rows(m,ids,S,rows);
    const gguf_tensor *t=m->ple_gg; const int64_t rb=gq_row_bytes(t->type,c->ngram_head_dim);
    for(int64_t i=(int64_t)from*c->ngram_heads;i<(int64_t)S*c->ngram_heads;i++)
        if(rows[i]>=0&&rows[i]<t->ne[1]) gguf_advise(q38_gg_ctx_of(t),t,rows[i]*rb,rb);
}
/* Q38_PLE_TRACE=<file> (a check, not a speed-up): every forward's first position and rows, and an
 * FNV-1a of the PLE rows each reader took, appended as lines; two runs that must agree (Q38_PLE_AHEAD=1
 * and 0) give the same file */
static FILE *q38_ple_trace(void) {
    static int init=0; static FILE *f=NULL;
    if(!init){ init=1; const char *p=getenv("Q38_PLE_TRACE"); if(p&&*p) f=fopen(p,"a"); }
    return f;
}
static unsigned long long q38_fnv(unsigned long long h,const void *p,size_t n) {
    const unsigned char *b=(const unsigned char*)p;
    for(size_t i=0;i<n;i++){ h^=b[i]; h*=0x100000001b3ULL; }
    return h;
}
static void q38_ple_trace_rows(const char *tag,int c0,int n,const float *emb,size_t floats) {
    FILE *f=q38_ple_trace();
    if(!f) return;
    fprintf(f,"%s %d %d %016llx\n",tag,c0,n,q38_fnv(0xcbf29ce484222325ULL,emb,floats*sizeof(float)));
    fflush(f);
}
/* Q38_PLE_AHEAD: a served prompt of several forwards (q38_serve_prefill) has its PLE rows read on a
 * thread of its own, a piece of `ch` rows at a time and at most `ahead` rows past the last forward's,
 * while the forwards run; q38_ple_prefetch then waits for its rows and copies them instead of reading
 * them in line with the card idle. The same rows, hashed from the prompt's start with the same
 * simulated history: the same bytes as the in-line read. */
typedef struct {
    Model *m; const int *ids; int S, ch, ahead;
    int64_t *rows; float **pc;      /* pc[k]: piece k's rows (positions k*ch..), freed once taken */
    int done, taken, stop, failed;  /* under mx */
    float *fb; int foff, fS;        /* the forward m->ple_pref is bound to (q38_pla_take): its buffer, first row, rows */
    pthread_t th; pthread_mutex_t mx; pthread_cond_t cv; int live;
} Q38PleAhead;
static Q38PleAhead g_q38_pla = {.mx = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
static void *q38_pla_main(void *arg) {
    Q38PleAhead *a=(Q38PleAhead*)arg; Model *m=a->m; Cfg *c=&m->c;
    const int nh=c->ngram_heads; const int64_t pr=c->ngram_head_dim;
    for(int b=0,k=0;b<a->S;b+=a->ch,k++){
        const int n=a->S-b<a->ch?a->S-b:a->ch;
        pthread_mutex_lock(&a->mx);
        while(!a->stop&&b+n-a->taken>a->ahead) pthread_cond_wait(&a->cv,&a->mx);
        const int stop=a->stop;
        pthread_mutex_unlock(&a->mx);
        if(stop) break;
        float *buf=(float*)malloc((size_t)n*nh*pr*sizeof(float));
        if(buf){
            const int64_t i0=(int64_t)b*nh,i1=(int64_t)(b+n)*nh;
            if(m->ple_gg&&q38_env_bool("Q38_PLE_ADVISE",1)){   /* asked of the OS first, as q38_ple_prefetch does */
                const gguf_tensor *t=m->ple_gg; const int64_t rb=gq_row_bytes(t->type,c->ngram_head_dim);
                #pragma omp parallel for schedule(static)
                for(int64_t i=i0;i<i1;i++) if(a->rows[i]>=0&&a->rows[i]<t->ne[1]) gguf_advise(q38_gg_ctx_of(t),t,a->rows[i]*rb,rb);
            }
            #pragma omp parallel for schedule(static)
            for(int64_t i=i0;i<i1;i++) q38_ple_row(m,a->rows[i],buf+(i-i0)*pr);
        }
        pthread_mutex_lock(&a->mx);
        a->pc[k]=buf; if(!buf) a->failed=1;
        a->done=buf?b+n:a->S; pthread_cond_broadcast(&a->cv);
        pthread_mutex_unlock(&a->mx);
        if(!buf) break;
    }
    return NULL;
}
/* Q38_PLE_AHEAD=1 on, 0 off; unset, on for a GGUF's table read by a chain (`chain`), whose forwards
 * leave the CPU idle */
static int q38_pla_on(int chain){
    const char *e=getenv("Q38_PLE_AHEAD");
    return e&&*e ? *e=='1' : g_q38_gguf&&chain;
}
/* q38_serve_prefill's: ids[0..S) of one prompt read in forwards; 0 = not started (in-line reads) */
static int q38_pla_start(Model *m,const int *ids,int S,int ch,int ahead,int chain) {
    Cfg *c=&m->c; Q38PleAhead *a=&g_q38_pla;
    if(!q38_pla_on(chain)||a->live||m->mux_rows||c->ple_layer<0||c->ngram_heads<1||c->ngram_head_dim<1||S<2||ch<1||
       !q38_env_bool("Q38_PLE_PREFETCH",1)||S>INT_MAX/c->ngram_heads) return 0;
    a->rows=(int64_t*)malloc((size_t)S*c->ngram_heads*sizeof(int64_t));
    a->pc=(float**)calloc((size_t)(S+ch-1)/ch,sizeof(float*));
    if(!a->rows||!a->pc){free(a->rows);free(a->pc);a->rows=NULL;a->pc=NULL;return 0;}
    q38_ple_hash_rows(m,ids,S,a->rows);   /* the model's history at the prompt's start, simulated across it */
    a->m=m; a->ids=ids; a->S=S; a->ch=ch; a->ahead=ahead>ch?ahead:ch; a->done=a->taken=a->stop=a->failed=0;
    a->fb=NULL; a->foff=a->fS=0;
    if(pthread_create(&a->th,NULL,q38_pla_main,a)){free(a->rows);free(a->pc);a->rows=NULL;a->pc=NULL;return 0;}
    a->live=1;
    return 1;
}
/* every exit of the prompt's loop: the thread stopped, its pieces freed */
static void q38_pla_end(void) {
    Q38PleAhead *a=&g_q38_pla;
    if(!a->live) return;
    pthread_mutex_lock(&a->mx); a->stop=1; pthread_cond_broadcast(&a->cv); pthread_mutex_unlock(&a->mx);
    pthread_join(a->th,NULL);
    for(int k=0;k<(a->S+a->ch-1)/a->ch;k++) free(a->pc[k]);
    free(a->pc); free(a->rows); a->pc=NULL; a->rows=NULL; a->fb=NULL; a->live=0;
}
/* ids[0..S) inside the prompt the thread reads, a forward's (q38_ple_prefetch): m->ple_pref bound to
 * the thread with no rows yet (1), the forward starting at once; q38_pla_need then copies its rows as
 * the PLE layer reaches them. 0: read in line (outside the prompt, a multiplexed step, rows already
 * handed over). The forwards are the ones dev runs: a forward's row count picks the chain's path
 * (layer by layer above COLI_CUDA_CHAIN_ROWS, the pooled experts on the CPU up to
 * COLI_CUDA_CHAIN_POOL_CPU_ROWS, the lanes), and so its arithmetic. */
static int q38_pla_take(Model *m,const int *ids,int S) {
    Q38PleAhead *a=&g_q38_pla;
    if(!a->live||a->m!=m||m->mux_rows||ids<a->ids||ids+S>a->ids+a->S) return 0;
    const int off=(int)(ids-a->ids); const size_t pp=(size_t)m->c.ngram_heads*m->c.ngram_head_dim;
    pthread_mutex_lock(&a->mx);
    const int again=off<a->taken;   /* rows a forward took already (their pieces may be freed) */
    pthread_mutex_unlock(&a->mx);
    if(again) return 0;
    float *b=(float*)malloc((size_t)S*pp*sizeof(float));
    if(!b) return 0;
    pthread_mutex_lock(&a->mx);
    a->taken=off;   /* the thread may read past a skipped part */
    if(a->ahead<S+a->ch) a->ahead=S+a->ch;   /* room for this forward's rows whatever its size */
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mx);
    a->fb=b; a->foff=off; a->fS=S;
    m->ple_pref=b; m->ple_pref_rows=0;
    return 1;
}
/* every reader of m->ple_pref (q38_ple, the chains' ple_rows) before rows [0, upto) of the forward: the
 * thread's rows copied in, waited for. A piece the thread could not read is read in line from the
 * rows it hashed at the prompt's start, never from the live history: the rows the in-line read takes. */
static void q38_pla_need(Model *m,int upto) {
    Q38PleAhead *a=&g_q38_pla;
    if(!a->live||!a->fb||m->ple_pref!=a->fb) return;
    if(upto>a->fS) upto=a->fS;
    const int have=m->ple_pref_rows;
    if(upto<=have) return;
    const int nh=m->c.ngram_heads; const int64_t pr=m->c.ngram_head_dim; const size_t pp=(size_t)nh*pr;
    const int s0=a->foff+have, s1=a->foff+upto;
    pthread_mutex_lock(&a->mx);
    while(a->done<s1) pthread_cond_wait(&a->cv,&a->mx);   /* a failed piece ends it: done = S */
    pthread_mutex_unlock(&a->mx);
    float *b=a->fb;
    for(int s=s0;s<s1;){   /* pieces done are not written again: copied outside the lock */
        const int k=s/a->ch, e=(k+1)*a->ch<s1?(k+1)*a->ch:s1;
        if(a->pc[k]) memcpy(b+(size_t)(s-a->foff)*pp,a->pc[k]+(size_t)(s-k*a->ch)*pp,(size_t)(e-s)*pp*sizeof(float));
        else {
            #pragma omp parallel for schedule(static)
            for(int64_t i=(int64_t)s*nh;i<(int64_t)e*nh;i++) q38_ple_row(m,a->rows[i],b+(size_t)(i-(int64_t)a->foff*nh)*pr);
        }
        s=e;
    }
    pthread_mutex_lock(&a->mx);
    for(int k=0;k<s1/a->ch;k++){free(a->pc[k]);a->pc[k]=NULL;}   /* the pieces wholly read */
    a->taken=s1; pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mx);
    m->ple_pref_rows=upto;
}
static void q38_ple_prefetch(Model *m,const int *ids,int S) {
    Cfg *c=&m->c;
    g_q38_pla.fb=NULL;   /* a later buffer at the same address is not the thread's */
    q38_ple_pref_clear(m);
    if(c->ple_layer<0||S<1||c->ngram_heads<1||c->ngram_head_dim<1) return;
    if(!q38_env_bool("Q38_PLE_PREFETCH",1)) return;
    if(q38_pla_take(m,ids,S)) return;

    int64_t per_row=c->ngram_head_dim, per_pos=(int64_t)c->ngram_heads*per_row;
    if(S>INT_MAX/c->ngram_heads) return;
    float *buffer=(float*)malloc((size_t)S*per_pos*sizeof(float));
    int64_t *rows=(int64_t*)malloc((size_t)S*c->ngram_heads*sizeof(int64_t));
    if(!buffer||!rows){free(buffer);free(rows);return;}   /* niente prefetch: si legge inline */

    q38_ple_hash_rows(m,ids,S,rows);

    int64_t total=(int64_t)S*c->ngram_heads;
    /* Every row asked of the OS first (gguf_advise), then read: read one by one, as many were in
     * flight as the team has threads, and a prompt's rows mostly come from the disk (the GGUF's
     * table is 28.8 GB for Qwen3.8-Flash-Next; a 470-token prompt's 6,941 rows of 90 bytes took
     * 95 ms on six threads of an i5-13500 from its NVMe, asked first 6-16 ms). A decode step's or
     * a verify's rows were asked as their tokens came (q38_ple_advise). */
    if(m->ple_gg&&S>Q38_SPEC_ROWS&&q38_env_bool("Q38_PLE_ADVISE",1)){
        const gguf_tensor *t=m->ple_gg; const int64_t rb=gq_row_bytes(t->type,c->ngram_head_dim);
        #pragma omp parallel for schedule(static)
        for(int64_t i=0;i<total;i++)
            if(rows[i]>=0&&rows[i]<t->ne[1]) gguf_advise(q38_gg_ctx_of(t),t,rows[i]*rb,rb);
    }
    if(!q38_env_bool("Q38_PLE_COALESCE",1)||!q38_ple_coalesced(m,rows,total,buffer)){
        #pragma omp parallel for schedule(static)
        for(int64_t i=0;i<total;i++)q38_ple_row(m,rows[i],buffer+i*per_row);
    }
    free(rows);
    m->ple_pref=buffer; m->ple_pref_rows=S;
}

/* The key and value projections read only the token's n-gram embedding, so they
 * run once for a block of rows: one S-row call (a device GEMM) instead of one
 * GEMV per token. The embedding lookups walk the n-gram history and the
 * convolution its ring, both in token order as before; every CPU kernel computes
 * each row on its own, so a block gives the bits of the per-token calls. A
 * projection the CUDA tier holds answers one row at a time (the tier serves
 * S == 1, prefill rows would fall to the CPU), so with one the block is a row,
 * as with Q38_PREFILL_BATCH=0. */
static int q38_bounded_prefill_rows(int requested,uint64_t fixed,uint64_t per_row);
/* q38_ple's parts. Row s's n-gram embedding (the table's rows, or the prefetched copy), the history
 * advanced past its token (a verify: the history each row leaves, for the rollback). */
static void q38_ple_row_in(Model *m,const int *ids,int s,float *emb) {
    Cfg *c=&m->c;
    int64_t *hist=m->ple_history; int *hlen=&m->ple_history_len;
    if(m->mux_rows){hist=m->mux_rows[s].seq->ple_history;hlen=&m->mux_rows[s].seq->ple_history_len;}
    int64_t p1=*hlen>=1?hist[*hlen-1]:c->eos_id;
    int64_t p2=*hlen>=2?hist[*hlen-2]:c->eos_id;
    if(m->ple_pref&&s<m->ple_pref_rows){
        /* gia' in memoria: le ha portate q38_ple_prefetch mentre i primi
         * layer calcolavano */
        memcpy(emb,m->ple_pref+(int64_t)s*c->ngram_heads*c->ngram_head_dim,
               (size_t)c->ngram_heads*c->ngram_head_dim*sizeof(float));
    } else for(int h=0;h<c->ngram_heads;h++){
        int ng=h<c->heads_per_ngram?2:3; int64_t row=q38_hash_row(m,h,ng,ids[s],p1,p2);
        q38_ple_row(m,row,emb+(int64_t)h*c->ngram_head_dim);
    }
    if(ids[s]==c->eos_id)*hlen=0;
    else if(*hlen==0){hist[0]=ids[s];*hlen=1;}
    else if(*hlen==1){hist[1]=ids[s];*hlen=2;}
    else {hist[0]=hist[1];hist[1]=ids[s];}
    if(s<m->snap_rows){   /* a verify: the history after this row (the ring below) */
        memcpy(m->snap_ple_history[s],m->ple_history,sizeof(m->snap_ple_history[s]));
        m->snap_ple_history_len[s]=m->ple_history_len;
    }
}
/* Row s's output from its key and value projections and its streams (hyper_s), the conv ring advanced
 * (a verify: the ring each row leaves). kn, qn, gated, norm: W floats of scratch each. */
static void q38_ple_row_out(Model *m,int s,const float *keys,const float *value,const float *hyper_s,float *out_s,
                            float *kn,float *qn,float *gated,float *norm) {
    Cfg *c=&m->c; Layer *l=&m->L[c->ple_layer]; int H=c->hidden,C=c->hc_count,W=c->hc_width;
    int state_len=(c->ple_convk-1)*c->ngram_size;
    float *ring=m->mux_rows?m->mux_rows[s].seq->PLE_conv_state:m->PLE_conv_state;
    for(int b=0;b<C;b++){
        q38_rms0(kn+(int64_t)b*H,keys+(int64_t)b*H,l->ple_norm_key+(int64_t)b*H,H,c->eps);
        q38_rms0(qn+(int64_t)b*H,hyper_s+(int64_t)b*H,l->ple_norm_query+(int64_t)b*H,H,c->eps);
        float dot=0.f;for(int d=0;d<H;d++)dot+=kn[(int64_t)b*H+d]*qn[(int64_t)b*H+d];dot/=sqrtf((float)H);
        float shaped=copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot),g=q38_sigmoid(shaped);
        for(int d=0;d<H;d++)gated[(int64_t)b*H+d]=g*value[d];
        q38_rms0(norm+(int64_t)b*H,gated+(int64_t)b*H,l->ple_norm_conv+(int64_t)b*H,H,c->eps);
    }
    for(int d=0;d<W;d++){
        float a=l->ple_conv[(int64_t)d*c->ple_convk+c->ple_convk-1]*norm[d];
        for(int k=0;k<c->ple_convk-1;k++)a+=l->ple_conv[(int64_t)d*c->ple_convk+k]*ring[(int64_t)d*state_len+k*c->ngram_size];
        out_s[d]=gated[d]+q38_silu(a);
        float *rg=ring+(int64_t)d*state_len;for(int k=0;k<state_len-1;k++)rg[k]=rg[k+1];rg[state_len-1]=norm[d];
    }
    if(s<m->snap_rows)   /* a verify: as q38_deltanet */
        memcpy(m->snap_ple[s],ring,(size_t)c->hc_width*state_len*sizeof(float));
}

static void q38_ple(Model *m,const int *ids,int S,const float *hyper,float *out) {
    double phase_started=now_s();
    Cfg *c=&m->c; Layer *l=&m->L[c->ple_layer]; int H=c->hidden,W=c->hc_width,E=c->ple_dim;
    int B=!m->prefill_batch||l->ple_key.gpu||l->ple_value.gpu?1:
          q38_bounded_prefill_rows(S,0,((uint64_t)E+(uint64_t)W+(uint64_t)H)*sizeof(float));
    float *embs=falloc((int64_t)B*E),*keysb=falloc((int64_t)B*W),*valueb=falloc((int64_t)B*H);
    float *kn=falloc(W),*qn=falloc(W),*gated=falloc(W),*norm=falloc(W);
    for(int base=0;base<S;base+=B){
        int rows=S-base<B?S-base:B;
        q38_pla_need(m,base+rows);   /* Q38_PLE_AHEAD: the block's rows from the thread */
        for(int r=0;r<rows;r++)q38_ple_row_in(m,ids,base+r,embs+(int64_t)r*E);
        q38_ple_trace_rows("PLE",base,rows,embs,(size_t)rows*E);
        q38_dense_matmul(m,keysb,embs,&l->ple_key,rows,E,W);q38_dense_matmul(m,valueb,embs,&l->ple_value,rows,E,H);
        for(int r=0;r<rows;r++){
            int s=base+r;
            q38_ple_row_out(m,s,keysb+(int64_t)r*W,valueb+(int64_t)r*H,hyper+(int64_t)s*W,out+(int64_t)s*W,kn,qn,gated,norm);
        }
    }
    free(embs);free(keysb);free(valueb);free(kn);free(qn);free(gated);free(norm);
    q38_tm_add(m,Q38_TM_PLE,phase_started);
}

/* The integer setting `name` from min_value to max_value; any other text or number ends the run. */
static int q38_env_int_in_range(const char *name,int default_value,int min_value,int max_value) {
    const char *value=getenv(name);
    if(!value||!*value)return default_value;
    char *end=NULL;long parsed=strtol(value,&end,10);
    if(end==value||*end||parsed<min_value||parsed>(long)max_value){
        fprintf(stderr,"%s must be an integer in %d..%d\n",name,min_value,max_value);
        exit(1);
    }
    return (int)parsed;
}

/* The chunk ceiling and the workspace budget used to be compile-time only.  An
 * isolated prefill measurement (274 tokens, one forward) showed that the
 * ceiling -- not the budget -- is what binds: 32 rows cut the prompt into nine
 * chunks, each chunk touches ~91 distinct experts, so a loaded expert serves
 * ~3.3 rows.  That drags 4.69 MiB of FP8 weights in for three rows of
 * activations, which is decode-grade arithmetic intensity inside a path that is
 * supposed to be batched, and it shows: 1.29 TFLOP in 48.8 s is 26.5 GFLOP/s,
 * a few percent of what the cores can do.  Both values are therefore runtime
 * knobs now.  Widening the chunk cannot change any result -- boundaries alter
 * neither routing nor accumulation order -- so this is a pure A/B. */
static int q38_env_positive_int(const char *name,int default_value,
                                int max_value) {
    return q38_env_int_in_range(name,default_value,1,max_value);
}

static int q38_prefill_batch_rows(void) {
    static int cached=0;
    if(!cached){
        int def=Q38_PREFILL_BATCH_ROWS;
#ifdef Q38_METAL
        /* the GPU wants an expert's rows together: 32 prompt rows give each of the ~100
         * experts they meet two or three; 1024 give it about 32 (2624-token prompt on an M2 Max:
         * 80 s at 32 rows, 45 s at 1024); 2048, a serve segment whole, reads each expert once a
         * segment (Qwen4-35B-A3B IQ4_XS, a 2062-token prompt on an M2 Max: 9.8 s at 1024, 9.0 s) */
        if(q38m_ready())def=2048;
#endif
        cached=q38_env_positive_int("Q38_PREFILL_BATCH_ROWS",def,1<<20);
    }
    return cached;
}

/* Expressed in MiB because the byte count is the thing a human gets wrong. */
static uint64_t q38_prefill_workspace_bytes(void) {
    static uint64_t cached=0;
    if(!cached){
        int def=(int)(Q38_PREFILL_WORKSPACE_BYTES>>20);
#ifdef Q38_METAL
        if(q38m_ready())def=1536;   /* room for Q38_PREFILL_BATCH_ROWS' 2048 rows above */
#endif
        cached=(uint64_t)q38_env_positive_int("Q38_PREFILL_WORKSPACE_MIB",def,4096)<<20;
    }
    return cached;
}

/* Choose a context-independent prefill chunk whose private workspace fits the
 * common target.  Callers provide exact fixed and per-row byte counts; even a
 * hostile-but-valid geometry gets one row rather than an unbounded allocation. */
static int q38_bounded_prefill_rows(int requested,uint64_t fixed,
                                    uint64_t per_row) {
    int ceiling=q38_prefill_batch_rows();
    uint64_t budget=q38_prefill_workspace_bytes();
    int rows=requested<ceiling?requested:ceiling;
    if(rows<1)return 1;
    for(;rows>1;rows--)
        if(per_row<=UINT64_MAX/(uint64_t)rows&&
           fixed<=UINT64_MAX-per_row*(uint64_t)rows&&
           fixed+per_row*(uint64_t)rows<=budget)
            return rows;
    return 1;
}

/* Batch the four resident DeltaNet input projections and the output projection
 * in bounded chunks.  The convolution and recurrent update remain strictly
 * token-causal inside each chunk, so chunk boundaries cannot change state or
 * floating-point order. */
/* Q38_DN_GPU=1: host/device hand-over of a DeltaNet layer's state (conv ring
 * and recurrence) when the layer runs on the card (qt_dn_gpu_*). The host
 * arrays stay canonical; the card's copy is fresh or ahead. */
static void q38_dn_gpu_push(Model *m,int layer) {
    if(!m->dn_dev_fresh[layer]&&qt_dn_gpu_set_state(layer,m->DN_conv[layer],m->DN_rec[layer]))m->dn_dev_fresh[layer]=1;
}
static void q38_dn_gpu_pull(Model *m,int layer) {
    if(m->dn_host_stale&&m->dn_host_stale[layer]){
        if(qt_dn_gpu_get_state(layer,m->DN_conv[layer],m->DN_rec[layer]))m->dn_host_stale[layer]=0;
        else fprintf(stderr,"[dn] layer %d: could not read the GPU state back; the CPU continues from a stale copy\n",layer);
    }
}
static void q38_dn_gpu_pull_all(Model *m) {
    if(!m->dn_dev)return;
    for(int i=0;i<m->c.layers;i++)if(!m->c.is_attn[i])q38_dn_gpu_pull(m,i);
}
static void q38_dn_gpu_invalidate(Model *m) {   /* the host state was rewritten: the card's copy is old */
    if(!m->dn_dev_fresh)return;
    memset(m->dn_dev_fresh,0,(size_t)m->c.layers); memset(m->dn_host_stale,0,(size_t)m->c.layers);
}

#ifdef Q38_METAL
/* q38_deltanet's per-head loop for a prompt chunk on the GPU (q38m_dn), from the conv output:
 * q and k of each key head normalized as the loop normalizes them (the same per value head), the
 * gates, the recurrence on the GPU, then the gated norm into norm. 0: nothing changed (the state
 * is written only on success), the CPU loop runs. */
static int q38_metal_dn(Model *m,Layer *l,int rows,const float *convs,const float *z,const float *bb,
                        const float *aa,float *norm,float *rec) {
    const Cfg *c=&m->c;
    const int VH=c->dn_vheads,KH=c->dn_kheads,KD=c->dn_kdim,VD=c->dn_vdim,CD=c->dn_conv_dim,K=KH*KD,V=VH*VD;
    if(!rec||KD>128||KD%32||VD%16||VH%KH)return 0;
    /* Q38_METAL_DN_CHUNK=1: the chunked form (q38m_dn_chunk, chunks of 16 tokens) instead of the
     * token scan. The same values to float rounding (1e-8 against the loop), but on an M2 Max it
     * took 15 ms for 1024 rows where the scan takes 8: with 32 heads the scan already fills the
     * GPU, and the chunks' solves and barriers cost more than the steps they save. */
    static int chunked=-1;
    if(chunked<0){const char *e=getenv("Q38_METAL_DN_CHUNK");chunked=e&&e[0]=='1';}
    float *qk=falloc((int64_t)rows*2*K),*al=falloc((int64_t)rows*VH),*be=falloc((int64_t)rows*VH),*core=falloc((int64_t)rows*V);
    #pragma omp parallel for schedule(static)
    for(int s=0;s<rows;s++){
        const float *qi=convs+(int64_t)s*CD,*ki=qi+K;
        for(int h=0;h<KH;h++){
            float *qo=qk+((int64_t)s*2*KH+h)*KD,*ko=qo+(int64_t)KH*KD;
            memcpy(qo,qi+(int64_t)h*KD,(size_t)KD*sizeof(float));
            memcpy(ko,ki+(int64_t)h*KD,(size_t)KD*sizeof(float));
            double qsum=1e-6,ksum=1e-6;
            for(int d=0;d<KD;d++){qsum+=(double)qo[d]*qo[d];ksum+=(double)ko[d]*ko[d];}
            float qscale=1.f/sqrtf((float)qsum)/sqrtf((float)KD),kscale=1.f/sqrtf((float)ksum);
            for(int d=0;d<KD;d++){qo[d]*=qscale;ko[d]*=kscale;}
        }
        for(int h=0;h<VH;h++){
            const float lg=(g_q38_a_direct?l->dn_alog[h]:-expf(l->dn_alog[h]))*
                           q38_softplus(aa[(int64_t)s*VH+h]+l->dn_dtbias[h]);
            al[(int64_t)s*VH+h]=chunked?lg:expf(lg);
            be[(int64_t)s*VH+h]=q38_sigmoid(bb[(int64_t)s*VH+h]);
        }
    }
    int ok=q38m_dn(qk,convs,CD,2*K,al,be,rec,core,rows,VH,KH,KD,VD,g_q38_dn_tiled,chunked);
    if(ok){
        #pragma omp parallel for schedule(static)
        for(int t=0;t<rows*VH;t++){
            const int s=t/VH,h=t%VH;
            q38_rmsg(norm+(int64_t)s*V+(int64_t)h*VD,core+(int64_t)s*V+(int64_t)h*VD,z+(int64_t)s*V+(int64_t)h*VD,
                     l->dn_norm,VD,c->eps,1);
        }
    }
    free(qk);free(al);free(be);free(core);
    return ok;
}
#endif

#ifdef Q38_METAL
/* the GPU's view of a matrix as the file holds it (GGUF blocks, F32 or BF16 rows); 0: none */
static int q38_mmat(const Q38Weight *w,Q38mMat *o) {
    if(!w||!w->data||w->q8||w->q4)return 0;
    if(w->kind==Q38_WEIGHT_GGML&&gq_r16_base(w->gq_type)<0){o->type=w->gq_type;o->rb=(size_t)gq_row_bytes(w->gq_type,w->cols);}
    else if(w->kind==Q38_WEIGHT_F32){o->type=0;o->rb=(size_t)w->cols*4;}
    else if(w->kind==Q38_WEIGHT_BF16){o->type=30;o->rb=(size_t)w->cols*2;}
    else return 0;
    o->w=w->data;o->rows=w->rows;o->cols=w->cols;o->sc=NULL;
    return 1;
}
/* q38_mmat, and for decode on the GPU (q38m_dec_mm) the trunk's int8 rows too */
static int q38_mmat_dec(const Q38Weight *w,Q38mMat *o) {
    if(w&&w->q8&&w->q8sc&&!w->q8r16&&!w->q4){
        o->w=w->q8;o->type=Q38M_I8ROW;o->rb=(size_t)w->cols;o->rows=w->rows;o->cols=w->cols;o->sc=w->q8sc;
        return 1;
    }
    return q38_mmat(w,o);
}
/* A prompt chunk's whole DeltaNet layer on the GPU (q38m_dn_layer): out rows from the chunk's
 * rows, the layer's state and conv ring advanced. 0: nothing changed, the CPU path runs. Not for a
 * multiplexed step or a verify (their rows keep states and copies of their own); Q38_METAL_DNL=0
 * keeps the per-part path (the projections and the recurrence on the GPU, the rest here). */
static int q38_metal_dnl(Model *m,Layer *l,const float *x,int rows,float *rec,float *ring,float *out) {
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_METAL_DNL");on=!(e&&e[0]=='0');}
    if(!on||rows<q38m_min_rows()||m->mux_rows||m->snap_rows||!rec||!ring||!q38m_ready())return 0;
#ifdef _OPENMP
    if(omp_in_parallel())return 0;
#endif
    const Cfg *c=&m->c;Q38mMat q,z,b,a,o;
    if(!q38_mmat(&l->dn_qkv,&q)||!q38_mmat(&l->dn_z,&z)||!q38_mmat(&l->dn_b,&b)||!q38_mmat(&l->dn_a,&a)||
       !q38_mmat(&l->dn_out,&o))return 0;
    return q38m_dn_layer(x,rows,c->hidden,&q,&z,&b,&a,&o,l->dn_conv,ring,l->dn_alog,l->dn_dtbias,l->dn_norm,
                         g_q38_a_direct,rec,c->dn_vheads,c->dn_kheads,c->dn_kdim,c->dn_vdim,c->dn_convk,c->eps,
                         g_q38_dn_tiled,out);
}
#endif

static void q38_deltanet(Model *m,Layer *l,int layer,const float *x,int S,
                         float *out) {
    double phase_started=now_s();
    Cfg *c=&m->c;
    int H=c->hidden,VH=c->dn_vheads,KH=c->dn_kheads;
    int KD=c->dn_kdim,VD=c->dn_vdim,CD=c->dn_conv_dim,CK=c->dn_convk;
    int V=VH*VD,K=KH*KD,rep=VH/KH;
    uint64_t row_floats=(uint64_t)CD+2u*(uint64_t)V+2u*(uint64_t)VH;
    uint64_t fixed_floats=(uint64_t)CD+2u*(uint64_t)VH*(uint64_t)KD+
                          (uint64_t)V;
    uint64_t row_bytes=row_floats>UINT64_MAX/sizeof(float)?
                       UINT64_MAX:row_floats*sizeof(float);
    uint64_t fixed_bytes=fixed_floats>UINT64_MAX/sizeof(float)?
                         UINT64_MAX:fixed_floats*sizeof(float);
    int rows_capacity=m->prefill_batch?
                      q38_bounded_prefill_rows(S,fixed_bytes,row_bytes):1;

    float *qkv=falloc((int64_t)rows_capacity*CD);
    float *z=falloc((int64_t)rows_capacity*V);
    float *bb=falloc((int64_t)rows_capacity*VH);
    float *aa=falloc((int64_t)rows_capacity*VH);
    float *norm=falloc((int64_t)rows_capacity*V);
    float *conv=falloc(CD);
    float *convs=falloc((int64_t)rows_capacity*CD);   /* each row's conv output */
    float *q=falloc((int64_t)VH*KD),*k=falloc((int64_t)VH*KD);
    float *core=falloc(V);
    /* a multiplexed step parks every conversation: each row's state below */
    float *rec=m->DN_rec?m->DN_rec[layer]:NULL,*ring=m->DN_conv?m->DN_conv[layer]:NULL;

    /* Decode token with the layer on the card: the two gates on the CPU (b and
     * a, 48 outputs each), everything else -- in_proj qkv and z, conv,
     * recurrence, gated norm, out_proj -- in one device chain, host in, host
     * out. Not during an MTP verify (snap_rows: the CPU path keeps a copy
     * of the state after each of its rows). */
    if(S==1&&m->dn_dev&&m->snap_rows==0&&qt_dn_gpu_ready(layer)){
        q38_dense_matmul(m,bb,x,&l->dn_b,1,H,VH);
        q38_dense_matmul(m,aa,x,&l->dn_a,1,H,VH);
        float egh[64],beta[64];
        for(int h=0;h<VH&&h<64;h++){
            egh[h]=expf((g_q38_a_direct?l->dn_alog[h]:-expf(l->dn_alog[h]))*q38_softplus(aa[h]+l->dn_dtbias[h]));
            beta[h]=q38_sigmoid(bb[h]);
        }
        q38_dn_gpu_push(m,layer);
        if(m->dn_dev_fresh[layer]&&qt_dn_gpu_step(layer,x,out,egh,beta)){
            m->dn_host_stale[layer]=1;
            free(qkv);free(z);free(bb);free(aa);free(norm);free(conv);free(convs);free(q);free(k);free(core);
            q38_tm_add(m,Q38_TM_DELTANET,phase_started);
            return;
        }
        q38_dn_gpu_pull(m,layer);   /* the tier turned the layer off: continue on the CPU from the card's state */
    } else if(m->dn_dev) q38_dn_gpu_pull(m,layer);   /* prefill, verify or a CPU-only layer: the host must be current */

    for(int base=0;base<S;) {
        int rows=S-base<rows_capacity?S-base:rows_capacity;
        const float *chunk=x+(int64_t)base*H;
#ifdef Q38_METAL
        if(q38_metal_dnl(m,l,chunk,rows,rec,ring,out+(int64_t)base*H)){base+=rows;continue;}
#endif
        q38_dense_matmul(m,qkv,chunk,&l->dn_qkv,rows,H,CD);
        q38_dense_matmul(m,z,chunk,&l->dn_z,rows,H,V);
        q38_dense_matmul(m,bb,chunk,&l->dn_b,rows,H,VH);
        q38_dense_matmul(m,aa,chunk,&l->dn_a,rows,H,VH);

        double recur_started=now_s(),snap_s=0.0;
        /* One parallel region for all the rows. The causal conv by channel, each
         * channel's rows in order (its ring advances row by row, and a verify keeps the
         * ring each row leaves); then each value head with every row in turn, while
         * its state is in that core's cache (q/k normalized, the recurrence, the
         * rollback copy, the gated norm). A (row, head) is computed from the same
         * values in the same order as one region per row did, so the bits are those;
         * the state is crossed once instead of once a row. */
        int dn_gpu=0;
#ifdef Q38_METAL
        /* COLI_METAL=1: a prompt chunk's delta rule on the GPU (q38_metal_dn): the conv here,
         * then q and k normalized by key head, the recurrence on the GPU, the gated norm here.
         * Not for a multiplexed step or a verify (their rows keep their own states and copies). */
        dn_gpu=rows>=q38m_min_rows()&&!m->mux_rows&&base>=m->snap_rows&&q38m_ready();
#endif
        #pragma omp parallel
        {
        #pragma omp for schedule(static)
        for(int d=0;d<CD;d++) {
            for(int s=0;s<rows;s++){
                float *ring_s=m->mux_rows?m->mux_rows[base+s].seq->DN_conv[layer]:ring;
                const float *qkv_row=qkv+(int64_t)s*CD;
                float value=l->dn_conv[(int64_t)d*CK+CK-1]*qkv_row[d];
                float *history=ring_s+(int64_t)d*(CK-1);
                for(int tap=0;tap<CK-1;tap++)
                    value+=l->dn_conv[(int64_t)d*CK+tap]*history[tap];
                convs[(int64_t)s*CD+d]=q38_silu(value);
                for(int tap=0;tap<CK-2;tap++)history[tap]=history[tap+1];
                history[CK-2]=qkv_row[d];
                /* a verify: the ring this row leaves, for the rollback (q38_spec_rollback) */
                if(base+s<m->snap_rows)
                    memcpy(m->snap_conv[base+s][layer]+(int64_t)d*(CK-1),history,(size_t)(CK-1)*sizeof(float));
            }
        }
        }
#ifdef Q38_METAL
        if(dn_gpu)dn_gpu=q38_metal_dn(m,l,rows,convs,z,bb,aa,norm,rec);
#endif
        if(!dn_gpu)
        #pragma omp parallel
        {
        #pragma omp for schedule(static)
        for(int h=0;h<VH;h++) {
            float *qh=q+(int64_t)h*KD,*kh=k+(int64_t)h*KD;
            int kh_of=g_q38_dn_tiled?h%KH:h/rep;   /* GGUF: value heads tiled over the key heads */
            for(int s=0;s<rows;s++){
                float *rec_s=m->mux_rows?m->mux_rows[base+s].seq->DN_rec[layer]:rec;
                const float *qi=convs+(int64_t)s*CD,*ki=qi+K,*vi=qi+2*K;
                const float *z_row=z+(int64_t)s*V,*b_row=bb+(int64_t)s*VH,*a_row=aa+(int64_t)s*VH;
                float *norm_row=norm+(int64_t)s*V;
                /* a verify: the state this row leaves, for the rollback of a draft rejected
                 * after it (q38_spec_rollback), copied while it is in this core's cache */
                float *snap_rec=base+s<m->snap_rows?m->snap_rec[base+s][layer]:NULL;
                memcpy(qh,qi+(int64_t)kh_of*KD,(size_t)KD*sizeof(float));
                memcpy(kh,ki+(int64_t)kh_of*KD,(size_t)KD*sizeof(float));
                double qsum=1e-6,ksum=1e-6;
                for(int d=0;d<KD;d++) {
                    qsum+=(double)qh[d]*qh[d];
                    ksum+=(double)kh[d]*kh[d];
                }
                float qscale=1.f/sqrtf((float)qsum)/sqrtf((float)KD);
                float kscale=1.f/sqrtf((float)ksum);
                for(int d=0;d<KD;d++){qh[d]*=qscale;kh[d]*=kscale;}
                float *state=rec_s+(int64_t)h*KD*VD;
                const float *vh=vi+(int64_t)h*VD;
                float alpha=expf((g_q38_a_direct?l->dn_alog[h]:-expf(l->dn_alog[h]))*
                                 q38_softplus(a_row[h]+l->dn_dtbias[h]));
                float beta=q38_sigmoid(b_row[h]);
                /* Two passes over the state, both along its rows (contiguous,
                 * vectorized): decay and k^T S, then the update and q^T S on the
                 * updated row. Every value's sums run over d in order, as the
                 * column loops did; explicit fmaf keeps the bits independent of
                 * the compiler's contraction choices. */
                float previous[512],delta[512],*current=core+(int64_t)h*VD;
                for(int value=0;value<VD;value++)previous[value]=0.f;
                for(int d=0;d<KD;d++){
                    float *row=state+(int64_t)d*VD;const float kd=kh[d];
                    for(int value=0;value<VD;value++){row[value]*=alpha;previous[value]=coli_fmaf(kd,row[value],previous[value]);}
                }
                for(int value=0;value<VD;value++){delta[value]=(vh[value]-previous[value])*beta;current[value]=0.f;}
                for(int d=0;d<KD;d++){
                    float *row=state+(int64_t)d*VD;const float kd=kh[d],qd=qh[d];
                    for(int value=0;value<VD;value++){
                        row[value]=coli_fmaf(kd,delta[value],row[value]);
                        current[value]=coli_fmaf(qd,row[value],current[value]);
                    }
                }
                if(snap_rec)memcpy(snap_rec+(int64_t)h*KD*VD,state,(size_t)KD*VD*sizeof(float));
                q38_rmsg(norm_row+(int64_t)h*VD,current,z_row+(int64_t)h*VD,l->dn_norm,VD,c->eps,1);
            }
        }
        }
        m->timers.seconds[Q38_TM_DN_RECUR]+=now_s()-recur_started-snap_s;
        m->timers.seconds[Q38_TM_DN_SNAP]+=snap_s;
        q38_dense_matmul(m,out+(int64_t)base*H,norm,&l->dn_out,
                         rows,V,H);
        base+=rows;
    }
    if(m->dn_dev_fresh)m->dn_dev_fresh[layer]=0;   /* the host advanced: the card's copy is old */
    free(qkv);free(z);free(bb);free(aa);free(norm);free(conv);free(convs);
    free(q);free(k);free(core);
    q38_tm_add(m,Q38_TM_DELTANET,phase_started);
}

/* sum a[i]*b[i] over 8 lanes (lane = i % 8, in order) and a fixed tree of the lanes: the
 * same bits with and without AVX2. QSA's query-key and indexer dots were scalar loops the
 * compiler cannot vectorize without reordering the sum (35 ms a forward at 3k tokens). */
static inline float q38_dot8(const float *a,const float *b,int n){
#if defined(__AVX2__)&&defined(__FMA__)
    __m256 acc=_mm256_setzero_ps();int i=0;
    for(;i+8<=n;i+=8)acc=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),acc);
    float l[8];_mm256_storeu_ps(l,acc);
#else
    float l[8]={0,0,0,0,0,0,0,0};int i=0;
    for(;i+8<=n;i+=8)for(int k=0;k<8;k++)l[k]=coli_fmaf(a[i+k],b[i+k],l[k]);
#endif
    float r=((l[0]+l[4])+(l[2]+l[6]))+((l[1]+l[5])+(l[3]+l[7]));
    for(;i<n;i++)r=coli_fmaf(a[i],b[i],r);
    return r;
}
/* q38_dot8 of four rows of q (qstride apart) against one row b, each with q38_dot8's own
 * operations in its order, so the same four values: one load of b serves the four, and the
 * four accumulator chains run side by side instead of each waiting on its own FMA. */
static inline void q38_dot8_x4(float *out,const float *q,int64_t qstride,const float *b,int n){
#if defined(__AVX2__)&&defined(__FMA__)
    __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;int i=0;
    const float *q0=q,*q1=q+qstride,*q2=q+2*qstride,*q3=q+3*qstride;
    for(;i+8<=n;i+=8){
        const __m256 bv=_mm256_loadu_ps(b+i);
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(q0+i),bv,a0);a1=_mm256_fmadd_ps(_mm256_loadu_ps(q1+i),bv,a1);
        a2=_mm256_fmadd_ps(_mm256_loadu_ps(q2+i),bv,a2);a3=_mm256_fmadd_ps(_mm256_loadu_ps(q3+i),bv,a3);
    }
    const __m256 acc[4]={a0,a1,a2,a3};const float *qr[4]={q0,q1,q2,q3};
    for(int g=0;g<4;g++){
        float l[8];_mm256_storeu_ps(l,acc[g]);
        float r=((l[0]+l[4])+(l[2]+l[6]))+((l[1]+l[5])+(l[3]+l[7]));
        for(int k=i;k<n;k++)r=coli_fmaf(qr[g][k],b[k],r);
        out[g]=r;
    }
#else
    for(int g=0;g<4;g++)out[g]=q38_dot8(q+g*qstride,b,n);
#endif
}
/* q38_dot8 / q38_dot8_x4 over a float16 key row (Q38_KV=f16): the same 8 lanes in the same
 * order and the same reduction tree, so bit-identical to widening b to float and calling
 * q38_dot8 / q38_dot8_x4. */
static inline float q38_dot8_h(const float *a,const uint16_t *b,int n){
#if defined(__AVX2__)&&defined(__FMA__)&&defined(__F16C__)
    __m256 acc=_mm256_setzero_ps();int i=0;
    for(;i+8<=n;i+=8)acc=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i))),acc);
    float l[8];_mm256_storeu_ps(l,acc);
#else
    float l[8]={0,0,0,0,0,0,0,0};int i=0;
    for(;i+8<=n;i+=8)for(int k=0;k<8;k++)l[k]=coli_fmaf(a[i+k],kv16_to(b[i+k]),l[k]);
#endif
    float r=((l[0]+l[4])+(l[2]+l[6]))+((l[1]+l[5])+(l[3]+l[7]));
    for(;i<n;i++)r=coli_fmaf(a[i],kv16_to(b[i]),r);
    return r;
}
static inline void q38_dot8_h_x4(float *out,const float *q,int64_t qstride,const uint16_t *b,int n){
#if defined(__AVX2__)&&defined(__FMA__)&&defined(__F16C__)
    __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;int i=0;
    const float *q0=q,*q1=q+qstride,*q2=q+2*qstride,*q3=q+3*qstride;
    for(;i+8<=n;i+=8){
        const __m256 bv=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i)));
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(q0+i),bv,a0);a1=_mm256_fmadd_ps(_mm256_loadu_ps(q1+i),bv,a1);
        a2=_mm256_fmadd_ps(_mm256_loadu_ps(q2+i),bv,a2);a3=_mm256_fmadd_ps(_mm256_loadu_ps(q3+i),bv,a3);
    }
    const __m256 acc[4]={a0,a1,a2,a3};const float *qr[4]={q0,q1,q2,q3};
    for(int g=0;g<4;g++){
        float l[8];_mm256_storeu_ps(l,acc[g]);
        float r=((l[0]+l[4])+(l[2]+l[6]))+((l[1]+l[5])+(l[3]+l[7]));
        for(int k=i;k<n;k++)r=coli_fmaf(qr[g][k],kv16_to(b[k]),r);
        out[g]=r;
    }
#else
    for(int g=0;g<4;g++)out[g]=q38_dot8_h(q+g*qstride,b,n);
#endif
}

typedef struct { float score; int block; } Q38Block;
static int q38_block_desc(const void *aa,const void *bb){
    const Q38Block *a=(const Q38Block*)aa,*b=(const Q38Block*)bb;
    if(a->score>b->score)return -1;if(a->score<b->score)return 1;return a->block-b->block;
}

/* ---- QSA pooled index keys ---------------------------------------------------
 * The ranking scores every complete block of R index-key rows by its pooled
 * key: the R raw rows averaged, normed (idx_kn) and roped at the block's first
 * position. One place computes it, so the cache below and the re-pooling path
 * do the same arithmetic in the same order and give the same bits. */
static void q38_qsa_pool_block(const Model *m,float *pool,const float *IKl,int b,int R,int ID,
                               const float *kn,float eps,int rotary_dim,float theta) {
    memset(pool,0,(size_t)ID*sizeof(float));
    for(int r=0;r<R;r++){const float *raw=IKl+(int64_t)(b*R+r)*ID;for(int d=0;d<ID;d++)pool[d]+=raw[d]/R;}
    q38_rms0(pool,pool,kn,ID,eps);q38_rope_pos(m,pool,ID,rotary_dim,b*R,theta);
}

/* Q38_QSA_PK (default 0): 0 = re-pool every block from IK at every step (the
 * reference); 1 = keep each layer's pooled keys (Q38PkCache) as blocks
 * complete and rank from them; 2 = keep them, but also re-pool every block,
 * rank from the re-pooled key and count any block whose cached bits differ
 * (g_q38_qsa_pk_mism): a check of the cache that cannot change the output.
 * Read once; a test sets g_q38_qsa_pk directly. */
static int g_q38_qsa_pk=-1;
static unsigned long long g_q38_qsa_pk_mism,g_q38_qsa_pk_resets,g_q38_qsa_pk_built;
static int q38_qsa_pk_mode(void) {
    if(g_q38_qsa_pk<0){
        const char *e=getenv("Q38_QSA_PK");
        int v=e&&*e?atoi(e):0;
        g_q38_qsa_pk=v==1||v==2?v:0;
        if(e&&*e&&v!=0&&v!=1&&v!=2)fprintf(stderr,"qwen38: Q38_QSA_PK=%s ignored (0, 1 or 2)\n",e);
    }
    return g_q38_qsa_pk;
}

/* The pooled keys of IKl's complete blocks below `visible`, for a step whose
 * own rows [first, visible) were just written into IKl (first <= visible).
 *
 * What stays valid. A block is kept only if all its rows are below `first`
 * (rows from `first` on are this step's). Rows below `first` may have been
 * rewritten since the cache was last brought up to date, without the host
 * attention seeing it: a speculative rollback re-run by the CUDA chain, which
 * copies its rows back (qwen38_cuda_chain.h), a prefix-store, park or segment
 * restore, a bank read back from the card. Every such write is either a whole
 * replacement of the rows or a rollback-and-run-forward, and kv_len only moves
 * forward by writing rows, so the rows they changed form one suffix ending at
 * row first-1. A suffix that reaches any kept block reaches the last one: so
 * the last kept block is pooled again from IKl and compared bit for bit, and
 * on any difference the whole cache is rebuilt from IKl (the cost of one
 * re-pooling step, what Q38_QSA_PK=0 pays at every step). A different IK
 * buffer (q38_seq_swap, a segment swapped in, ensure_kv) starts from empty.
 * Q38_QSA_PK=2 checks every block on top of this.
 *
 * The limit. The suffix is of rows written; the check sees rows whose bits
 * changed. They are the same set when a rewrite changes every row it writes,
 * which holds for a different conversation (an attention layer's index keys
 * depend on every earlier token through the layers below it). It need not
 * hold when the same tokens are written again by another route (a row the
 * card ran where the host had run it, a store checkpoint made by the chain):
 * if such a rewrite leaves the last kept block's bits as they were but not an
 * older block's, that block keeps its old key. A writer that knows the first
 * row it writes says so with q38_qsa_pk_drop_from, which is exact. */
static void q38_qsa_pk_sync(const Model *m,Q38PkCache *e,const float *IKl,int first,int visible,int R,int ID,
                            const float *kn,float eps,int rotary_dim,float theta) {
    int need=visible/R,keep=first/R;
    if(e->ik!=IKl){e->ik=IKl;e->len=0;}
    if(e->len>keep)e->len=keep;
    if(e->len>0){
        float *chk=falloc(ID);
        q38_qsa_pool_block(m,chk,IKl,e->len-1,R,ID,kn,eps,rotary_dim,theta);
        if(memcmp(chk,e->pk+(int64_t)(e->len-1)*ID,(size_t)ID*sizeof(float))){e->len=0;g_q38_qsa_pk_resets++;}
        free(chk);
    }
    if(need>e->cap){
        int cap=e->cap>0?e->cap:64;
        while(cap<need)cap=cap>INT_MAX/2?need:cap*2;
        float *pk=(float*)realloc(e->pk,(size_t)cap*ID*sizeof(float));
        if(!pk){fprintf(stderr,"OOM QSA pooled keys\n");exit(1);}
        e->pk=pk;e->cap=cap;
    }
    int from=e->len;
    /* blocks are independent and each is computed whole by one thread: bit-identical to serial */
    #pragma omp parallel for schedule(static) if(need-from>16)
    for(int b=from;b<need;b++)
        q38_qsa_pool_block(m,e->pk+(int64_t)b*ID,IKl,b,R,ID,kn,eps,rotary_dim,theta);
    if(need>from){e->len=need;g_q38_qsa_pk_built+=(unsigned long long)(need-from);}
}

/* the per-layer caches of a Model or a Q38Seq: allocated at first use */
static Q38PkCache *q38_qsa_pk_table(Q38PkCache **slot,int layers) {
    if(!*slot){
        *slot=(Q38PkCache*)calloc((size_t)layers+1,sizeof(Q38PkCache));
        if(!*slot){fprintf(stderr,"OOM QSA pooled-key table\n");exit(1);}
    }
    return *slot;
}
static void q38_qsa_pk_free(Q38PkCache **slot,int layers) {
    if(!*slot)return;
    for(int i=0;i<=layers;i++)free((*slot)[i].pk);
    free(*slot);*slot=NULL;
}
/* Every layer's pooled keys forgotten (they are rebuilt from IK at the next
 * step). For a writer that replaces IK rows in place: the check in
 * q38_qsa_pk_sync already catches it, this makes it certain. */
static void q38_qsa_pk_invalidate(Q38PkCache *t,int layers) {
    if(!t)return;
    for(int i=0;i<=layers;i++){t[i].len=0;t[i].ik=NULL;}
}
/* Rows from `row` on are about to be rewritten in place (every layer's IK, as
 * a rollback copy-back or a restore writes them): only the blocks wholly below
 * `row` stay. R is the indexer's block size (c.idx_ratio). */
static void q38_qsa_pk_drop_from(Q38PkCache *t,int layers,int row,int R) {
    if(!t)return;
    int keep=row>0&&R>0?row/R:0;
    for(int i=0;i<=layers;i++)if(t[i].len>keep)t[i].len=keep;
}

#ifdef Q38_METAL
/* decode on the GPU's buffers (q38_metal_decode, q38m_dec_buf) */
enum { Q38D_HYPER, Q38D_MIXED, Q38D_INJ, Q38D_BLOCK, Q38D_QP, Q38D_KP, Q38D_VP, Q38D_IP, Q38D_HEADS,
       Q38D_LOGITS, Q38D_SHARED, Q38D_SGL, Q38D_EO, Q38D_PLE_E, Q38D_PLE_K, Q38D_PLE_V, Q38D_QN };
#endif
/* q38_attention from its projections (qp, kp, vp, ip: S rows each, kp and vp normed and roped in
 * place) to the heads' outputs before the o projection: the K/V/index-key rows written, QSA's
 * selection, the attention (q38_metal_decode runs the projections on the GPU around it) */
static void q38_attn_core(Model *m,Layer *l,int layer,int S,int pos_base,float *qp,float *kp,float *vp,
                          const float *ip,float *heads,int dec) {
    Cfg *c=&m->c;int QH=c->q_heads,KVH=c->kv_heads,D=c->head_dim;
    float theta=layer<c->layers?c->theta:c->mtp_theta;
    int IQ=c->idx_qheads,ID=c->idx_dim,R=c->idx_ratio,maxsel=c->idx_budget+R-1;
    /* Cause before parallelism: the K/V/IK writes are disjoint per position
     * (each s writes only its own row) and must be complete before the
     * ranking, which reads the whole IK[0..pos] prefix.  Guarded on S>1 so
     * decode keeps the serial path it has today. */
    const Q38Row *mr=m->mux_rows;   /* a multiplexed step: each row's own conversation and position */
    const int kv16=q38_kv16();
    #pragma omp parallel for schedule(static) if(S>1)
    for(int s=0;s<S;s++){
        int pos=mr?mr[s].pos:pos_base+s;
        Q38Kv *Kl=mr?mr[s].seq->K[layer]:m->K[layer],*Vl=mr?mr[s].seq->V[layer]:m->V[layer];
        float *IKl=mr?mr[s].seq->IK[layer]:m->IK[layer];
        for(int h=0;h<KVH;h++){
            float *kh=kp+(int64_t)s*KVH*D+(int64_t)h*D,*vh=vp+(int64_t)s*KVH*D+(int64_t)h*D;
            q38_rms0(kh,kh,l->kn,D,c->eps);q38_rope_pos(m,kh,D,c->rotary_dim,pos,theta);
            if(q38_kv16()){kv16_round(kh,D);kv16_round(vh,D);}
            q38_kv_put(Kl,((size_t)h*m->kv_cap+pos)*D,kh,(size_t)D);
            q38_kv_put(Vl,((size_t)h*m->kv_cap+pos)*D,vh,(size_t)D);
        }
        memcpy(IKl+(int64_t)pos*ID,ip+(int64_t)s*(IQ+1)*ID+(int64_t)IQ*ID,(size_t)ID*sizeof(float));
    }
    /* Three phases, every value from the code and in the order the per-row loop had,
     * so the bits are its (the ranking and attention are independent per position):
     *   A  each context block's pooled, normed and roped key, once for all the rows,
     *      scored against every row that sees it -- by block, on every thread (the
     *      per-row loop ran a row's whole context on one thread: three threads in a
     *      verify, one in decode, thousands of blocks at a long context);
     *   B  each row's ranking and selection;
     *   C  attention by (row, head). */
    double qsa_started=now_s();
    /* Q38_QSA_PK: bring each conversation's pooled keys up to its last row,
     * now that every IK row of this step is written; Phase A below reads
     * them instead of re-pooling. Serial over conversations (one, unless
     * multiplexed), parallel over new blocks inside q38_qsa_pk_sync. */
    const int pk_mode=q38_qsa_pk_mode();
    if(pk_mode){
        for(int s=0;s<S;s++){
            Q38Seq *sq=mr?mr[s].seq:NULL;
            int dup=0;
            for(int t=0;t<s&&!dup;t++)dup=(mr?mr[t].seq:NULL)==sq;
            if(dup)continue;   /* this conversation's rows were taken with its first one */
            int first=mr?mr[s].pos:pos_base,last=mr?mr[s].pos:pos_base+S-1;
            if(mr)for(int t=s+1;t<S;t++)if(mr[t].seq==sq){
                if(mr[t].pos<first)first=mr[t].pos;
                if(mr[t].pos>last)last=mr[t].pos;
            }
            Q38PkCache *tab=q38_qsa_pk_table(sq?&sq->qsa_pk:&m->qsa_pk,c->layers);
            q38_qsa_pk_sync(m,&tab[layer],sq?sq->IK[layer]:m->IK[layer],first,last+1,R,ID,
                            l->idx_kn,c->eps,c->rotary_dim,theta);
        }
    }
    int maxblocks=0;
    int *nblk=(int*)malloc((size_t)S*sizeof(int)),*nsel=(int*)calloc((size_t)S,sizeof(int));
    float *qidx=falloc((int64_t)S*IQ*ID);
    int *selected=(int*)malloc((size_t)S*maxsel*sizeof(int));
    if(!nblk||!nsel||!selected){fprintf(stderr,"OOM QSA selection\n");exit(1);}
    for(int s=0;s<S;s++){
        int pos=mr?mr[s].pos:pos_base+s;nblk[s]=(pos+1)/R;if(nblk[s]>maxblocks)maxblocks=nblk[s];
        for(int h=0;h<IQ;h++){float *qh=qidx+((int64_t)s*IQ+h)*ID;memcpy(qh,ip+(int64_t)s*(IQ+1)*ID+(int64_t)h*ID,(size_t)ID*sizeof(float));q38_rms0(qh,qh,l->idx_qn,ID,c->eps);q38_rope_pos(m,qh,ID,c->rotary_dim,pos,theta);}
    }
    Q38Block *rank=maxblocks?(Q38Block*)malloc((size_t)S*maxblocks*sizeof(Q38Block)):NULL;
    if(maxblocks&&!rank){fprintf(stderr,"OOM QSA block ranking\n");exit(1);}
    /* the rows share one conversation's IK unless multiplexed: then the blocks by row */
    const int shared_ik=!mr;
    const int items=shared_ik?maxblocks:S*maxblocks;
    #pragma omp parallel
    {
        float *pool=falloc(ID);
        #pragma omp for schedule(dynamic,16)
        for(int it=0;it<items;it++){
            const int b=shared_ik?it:it%maxblocks,s0=shared_ik?0:it/maxblocks,s1=shared_ik?S:s0+1;
            if(!shared_ik&&b>=nblk[s0])continue;
            const float *IKl=mr?mr[s0].seq->IK[layer]:m->IK[layer];
            const float *PKl=pk_mode?(mr?mr[s0].seq->qsa_pk:m->qsa_pk)[layer].pk:NULL;
            const float *pk=pool;
            if(pk_mode==1)pk=PKl+(int64_t)b*ID;
            else {
                q38_qsa_pool_block(m,pool,IKl,b,R,ID,l->idx_kn,c->eps,c->rotary_dim,theta);
                if(pk_mode==2&&memcmp(pool,PKl+(int64_t)b*ID,(size_t)ID*sizeof(float))){
                    #pragma omp atomic
                    g_q38_qsa_pk_mism++;
                }
            }
            for(int s=s0;s<s1;s++){
                if(b>=nblk[s])continue;
                const float *qs=qidx+(int64_t)s*IQ*ID;
                float score=0.f;for(int h=0;h<IQ;h++){float a=q38_dot8(qs+(int64_t)h*ID,pk,ID);if(a>0.f)score+=a;}
                rank[(int64_t)s*maxblocks+b]=(Q38Block){score/sqrtf((float)ID),b};
            }
        }
        free(pool);
        #pragma omp for schedule(static)
        for(int s=0;s<S;s++){
            int pos=mr?mr[s].pos:pos_base+s,visible=pos+1,blocks=nblk[s],tail=blocks*R;
            int take=blocks<c->idx_budget/R?blocks:c->idx_budget/R,n=0;
            Q38Block *rk=rank+(int64_t)s*maxblocks;int *sel=selected+(int64_t)s*maxsel;
            if(blocks)qsort(rk,(size_t)blocks,sizeof(Q38Block),q38_block_desc);
            for(int z=0;z<take;z++)for(int r=0;r<R;r++)sel[n++]=rk[z].block*R+r;
            for(int t=tail;t<visible;t++)sel[n++]=t;
            nsel[s]=n;
        }
    }
    double index_dt=now_s()-qsa_started;qsa_started=now_s();
    /* C by (row, KV head): the query heads that share a KV head read its selected K and V rows
     * once between them, not once each (Qwen3.8: 24 heads over 2 KV heads, so every row was
     * read twelve times). Each head's operations, and their order, are the per-head loop's, so
     * the bits are its. A task takes gq heads of a group: the whole group when the rows keep
     * every thread busy, fewer in a decode step or a verify. */
    const int G=QH/KVH;
    int gq=G;
    {
        int threads=1;
#ifdef _OPENMP
        threads=omp_get_max_threads();
#endif
        while(gq>1&&(int64_t)S*KVH*(G/gq)<4*threads){int d=gq-1;while(d>1&&G%d)d--;gq=d;}
    }
    const int nsub=G/gq;
    int attn_gpu=0;
#ifdef Q38_METAL
    /* COLI_METAL=1: a prompt chunk's attention over its selections on the GPU (q38m_attn): the
     * queries normed and roped here as below, the caches' rows up to the chunk's last position */
    if(S>=q38m_min_rows()&&!mr&&q38m_ready()){
        float *qn=falloc((int64_t)S*QH*D);
        #pragma omp parallel for schedule(static)
        for(int t=0;t<S*QH;t++){
            const int s=t/QH,h=t%QH;float *qd=qn+(int64_t)t*D;
            memcpy(qd,qp+(int64_t)s*QH*2*D+(int64_t)h*2*D,(size_t)D*sizeof(float));
            q38_rms0(qd,qd,l->qn,D,c->eps);q38_rope_pos(m,qd,D,c->rotary_dim,pos_base+s,theta);
        }
        attn_gpu=q38m_attn(qn,qp,m->K[layer],m->V[layer],(size_t)m->kv_cap,pos_base+S,selected,nsel,maxsel,
                           S,QH,KVH,D,heads);
        free(qn);
    }
    /* decode on the GPU (q38_metal_decode): the attention goes into the step's command buffer, the
     * queries normed and roped here into its buffer, the caches read in place; heads is the buffer
     * the o projection reads there */
    float *dqn=dec&&!mr?q38m_dec_buf(Q38D_QN,(size_t)S*QH*D):NULL;
    if(dqn){
        for(int t=0;t<S*QH;t++){
            const int s=t/QH,h=t%QH;float *qd=dqn+(int64_t)t*D;
            memcpy(qd,qp+(int64_t)s*QH*2*D+(int64_t)h*2*D,(size_t)D*sizeof(float));
            q38_rms0(qd,qd,l->qn,D,c->eps);q38_rope_pos(m,qd,D,c->rotary_dim,pos_base+s,theta);
        }
        attn_gpu=q38m_dec_attn(Q38D_QN,Q38D_QP,m->K[layer],m->V[layer],(size_t)m->kv_cap,selected,nsel,maxsel,
                               S,QH,KVH,D,Q38D_HEADS);
    }
#else
    (void)dec;
#endif
    if(!attn_gpu)
    #pragma omp parallel
    {
        float *qh=falloc((int64_t)gq*D),*mx=falloc(2*gq),*den=mx+gq,*score=NULL,*kvrow=falloc(D);size_t score_cap=0;
        #pragma omp for schedule(dynamic,1)
        for(int it=0;it<S*KVH*nsub;it++){
            const int s=it/(KVH*nsub),r=it%(KVH*nsub),kv=r/nsub,h0=kv*G+(r%nsub)*gq;
            const int pos=mr?mr[s].pos:pos_base+s,ns=nsel[s];
            const Q38Kv *Kl=mr?mr[s].seq->K[layer]:m->K[layer],*Vl=mr?mr[s].seq->V[layer]:m->V[layer];
            const int *sel=selected+(int64_t)s*maxsel;
            size_t need=(size_t)gq*(ns>0?ns:1);
            if(need>score_cap){free(score);score=falloc((int64_t)need);score_cap=need;}
            for(int g=0;g<gq;g++){
                const float *qraw=qp+(int64_t)s*QH*2*D+(int64_t)(h0+g)*2*D;float *q=qh+(int64_t)g*D;
                memcpy(q,qraw,(size_t)D*sizeof(float));q38_rms0(q,q,l->qn,D,c->eps);q38_rope_pos(m,q,D,c->rotary_dim,pos,theta);
                mx[g]=-INFINITY;
            }
            for(int j=0;j<ns;j++){
                int64_t at=((int64_t)kv*m->kv_cap+sel[j])*D;
                int g=0;
                if(kv16){
                    const uint16_t *kh=(const uint16_t*)Kl+at;
                    for(;g+4<=gq;g+=4){
                        float d4[4];q38_dot8_h_x4(d4,qh+(int64_t)g*D,D,kh,D);
                        for(int e=0;e<4;e++){float a=d4[e];a/=sqrtf((float)D);score[(int64_t)(g+e)*ns+j]=a;if(a>mx[g+e])mx[g+e]=a;}
                    }
                    for(;g<gq;g++){float a=q38_dot8_h(qh+(int64_t)g*D,kh,D);a/=sqrtf((float)D);score[(int64_t)g*ns+j]=a;if(a>mx[g])mx[g]=a;}
                } else {
                    const float *kh=(const float*)Kl+at;
                    for(;g+4<=gq;g+=4){
                        float d4[4];q38_dot8_x4(d4,qh+(int64_t)g*D,D,kh,D);
                        for(int e=0;e<4;e++){float a=d4[e];a/=sqrtf((float)D);score[(int64_t)(g+e)*ns+j]=a;if(a>mx[g+e])mx[g+e]=a;}
                    }
                    for(;g<gq;g++){float a=q38_dot8(qh+(int64_t)g*D,kh,D);a/=sqrtf((float)D);score[(int64_t)g*ns+j]=a;if(a>mx[g])mx[g]=a;}
                }
            }
            for(int g=0;g<gq;g++){
                float *sc=score+(int64_t)g*ns,dn=0.f;
                for(int j=0;j<ns;j++){sc[j]=expf(sc[j]-mx[g]);dn+=sc[j];}
                den[g]=dn;memset(heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D,0,(size_t)D*sizeof(float));
            }
            for(int j=0;j<ns;j++){
                int64_t at=((int64_t)kv*m->kv_cap+sel[j])*D;
                if(kv16){
                    const uint16_t *vh=(const uint16_t*)Vl+at;
                    int g=0;
                    for(;g+4<=gq;g+=4){
                        float *oh=heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D;
                        kv16_axpy_x4(oh,oh+D,oh+2*D,oh+3*D,
                                     score[(int64_t)g*ns+j]/den[g],score[(int64_t)(g+1)*ns+j]/den[g+1],
                                     score[(int64_t)(g+2)*ns+j]/den[g+2],score[(int64_t)(g+3)*ns+j]/den[g+3],vh,D);
                    }
                    for(;g+2<=gq;g+=2){
                        float *oh=heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D;
                        kv16_axpy_x2(oh,oh+D,score[(int64_t)g*ns+j]/den[g],score[(int64_t)(g+1)*ns+j]/den[g+1],vh,D);
                    }
                    for(;g<gq;g++)
                        kv16_axpy(heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D,score[(int64_t)g*ns+j]/den[g],vh,D);
                } else {
                    const float *vh=(const float*)Vl+at;
                    for(int g=0;g<gq;g++){float a=score[(int64_t)g*ns+j]/den[g];float *oh=heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D;for(int d=0;d<D;d++)oh[d]+=a*vh[d];}
                }
            }
            for(int g=0;g<gq;g++){
                const float *qraw=qp+(int64_t)s*QH*2*D+(int64_t)(h0+g)*2*D;float *oh=heads+(int64_t)s*QH*D+(int64_t)(h0+g)*D;
                for(int d=0;d<D;d++)oh[d]*=q38_sigmoid(qraw[D+d]);
            }
        }
        free(qh);free(mx);free(score);free(kvrow);
    }
    double attn_dt=now_s()-qsa_started;
    free(nblk);free(nsel);free(qidx);free(selected);free(rank);
    m->timers.seconds[Q38_TM_QSA_INDEX]+=index_dt;
    m->timers.seconds[Q38_TM_QSA_ATTENTION]+=attn_dt;
}

static void q38_attention(Model *m,Layer *l,int layer,const float *x,int S,int pos_base,float *out) {
    Cfg *c=&m->c;int H=c->hidden,QH=c->q_heads,KVH=c->kv_heads,D=c->head_dim;
    int IQ=c->idx_qheads,ID=c->idx_dim;
    float *qp=falloc((int64_t)S*QH*2*D),*kp=falloc((int64_t)S*KVH*D),*vp=falloc((int64_t)S*KVH*D);
    float *ip=falloc((int64_t)S*(IQ+c->idx_kheads)*ID);
    q38_dense_matmul(m,qp,x,&l->q,S,H,QH*2*D);q38_dense_matmul(m,kp,x,&l->k,S,H,KVH*D);q38_dense_matmul(m,vp,x,&l->v,S,H,KVH*D);
    q38_dense_matmul(m,ip,x,&l->idx_qk,S,H,(IQ+c->idx_kheads)*ID);
    float *heads=falloc((int64_t)S*QH*D);
    q38_attn_core(m,l,layer,S,pos_base,qp,kp,vp,ip,heads,0);
    q38_dense_matmul(m,out,heads,&l->o,S,QH*D,H);
    free(qp);free(kp);free(vp);free(ip);free(heads);
}

/* The single-row path is intentionally kept separate from prefill.  Decode is
 * the latency-sensitive steady state and should not pay for route tables or a
 * prompt-sized workspace. */
/* ---- CUDA VRAM expert tier (qwen36_tier.c, fp8 streaming mode) ------------
 * The tier keeps its own copies of hot experts in VRAM; the RAM LRU below is
 * untouched by it. qt_issue() takes the resident experts of a token's route
 * off the CPU, qt_take() adds their outputs back, and every expert the CPU
 * did compute is reported with qt_note() so the tier can promote it. The
 * tier copies what it needs during qt_note; the slot may be recycled by the
 * next token. Only native FP8 slots are reported, in their slab or, with
 * COLI_MAP_EXPERTS=1, in the shard's mapping (the copy reads either); an
 * expanded slot holds F32 rows. */
static int g_q38_gguf_tier;   /* the tier holds a GGUF's experts as the file has them (q38_tier_start) */
static int g_q38_fp8_tier;    /* the tier holds native FP8 experts: the CUDA chain defaults on, as for a GGUF (q38cc_env_on) */
static int g_q38_i4_tier;     /* the tier holds the int4-g64 sidecar's experts (its int4 copy mode, planar sources) */
static int g_q38_mx4_tier;    /* the tier holds the experts-mxfp4/ records' matrices, fmt 7 (q38_tier_start) */
static void q38_tier_note(int layer,int eid,const Slot *ex) {
    if(g_q38_mx4_tier){
        /* the record's codes and ue8m0 bytes, where the slot points into it (the tier copies them
         * before qt_note returns); the bytes ride the float* parameters, as fmt 7 uploads take them */
        if(!qt_ready()||ex->gate.kind!=Q38_WEIGHT_MXFP4)return;
        qt_note(layer,eid,(const uint8_t*)ex->gate.data,(const uint8_t*)ex->up.data,(const uint8_t*)ex->down.data,
                (const float*)ex->gate.x2q,(const float*)ex->up.x2q,(const float*)ex->down.x2q);
        return;
    }
    if(g_q38_i4_tier){
        /* the sidecar's planar blocks and their scales per matrix, as the record has them, or back from the CPU's
         * copy interleaved by 16 into a buffer of this thread's (the tier copies before qt_note returns) */
        if(!qt_ready()||ex->gate.kind!=Q38_WEIGHT_INT4G64||ex->up.kind!=Q38_WEIGHT_INT4G64||ex->down.kind!=Q38_WEIGHT_INT4G64)return;
        if(!qt_note_wanted(layer,eid)){ qt_note_heat(layer,eid); return; }
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};
        if(!w[0]->r16&&!w[1]->r16&&!w[2]->r16){
            qt_note(layer,eid,(const uint8_t*)w[0]->data,(const uint8_t*)w[1]->data,(const uint8_t*)w[2]->data,
                    w[0]->scales,w[1]->scales,w[2]->scales);
            return;
        }
#ifdef XF16_ON
        static __thread uint8_t *buf; static __thread size_t cap;
        size_t tot=0;
        for(int k=0;k<3;k++)tot+=(size_t)w[k]->rows*(xf_row_bytes(w[k]->cols)+(size_t)xf_groups(w[k]->cols)*sizeof(float));
        if(tot>cap){ uint8_t *nb=(uint8_t*)realloc(buf,tot); if(!nb)return; buf=nb; cap=tot; }
        uint8_t *b=buf; const uint8_t *cd[3]; const float *sc[3];
        for(int k=0;k<3;k++){
            const size_t cbk=(size_t)w[k]->rows*xf_row_bytes(w[k]->cols);
            if(w[k]->r16)xf16_unpack(b,(float*)(b+cbk),(const uint8_t*)w[k]->data,w[k]->rows,w[k]->cols);
            else{ memcpy(b,w[k]->data,cbk); memcpy(b+cbk,w[k]->scales,(size_t)w[k]->rows*xf_groups(w[k]->cols)*sizeof(float)); }
            cd[k]=b; sc[k]=(const float*)(b+cbk); b+=cbk+(size_t)w[k]->rows*xf_groups(w[k]->cols)*sizeof(float);
        }
        qt_note(layer,eid,cd[0],cd[1],cd[2],sc[0],sc[1],sc[2]);
#endif
        return;
    }
    if(g_q38_gguf_tier){
        /* the file's rows: as the slot holds them, or back from its interleaved copy into a
         * buffer of this thread's (the tier copies before qt_note returns) */
        if(!qt_ready()||ex->gate.kind!=Q38_WEIGHT_GGML)return;
        if(!qt_note_wanted(layer,eid)){ qt_note_heat(layer,eid); return; }   /* converted only for an expert it takes */
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};
        if(gq_r16_base(w[0]->gq_type)<0&&gq_r16_base(w[1]->gq_type)<0&&gq_r16_base(w[2]->gq_type)<0){
            qt_note(layer,eid,(const uint8_t*)w[0]->data,(const uint8_t*)w[1]->data,(const uint8_t*)w[2]->data,NULL,NULL,NULL);
            return;
        }
        static __thread uint8_t *buf; static __thread size_t cap;
        size_t off[4]={0};
        for(int k=0;k<3;k++){
            const int ft=gq_r16_base(w[k]->gq_type)>=0?gq_r16_base(w[k]->gq_type):w[k]->gq_type;
            off[k+1]=off[k]+(size_t)w[k]->rows*gq_row_bytes(ft,w[k]->cols);
        }
        if(off[3]>cap){ uint8_t *nb=(uint8_t*)realloc(buf,off[3]); if(!nb)return; buf=nb; cap=off[3]; }
        for(int k=0;k<3;k++){
            if(gq_r16_base(w[k]->gq_type)>=0)gq_r16_unpack(w[k]->gq_type,buf+off[k],(const uint8_t*)w[k]->data,w[k]->rows,w[k]->cols);
            else memcpy(buf+off[k],w[k]->data,off[k+1]-off[k]);
        }
        qt_note(layer,eid,buf,buf+off[1],buf+off[2],NULL,NULL,NULL);
        return;
    }
    if(!qt_ready()||ex->gate.kind!=Q38_WEIGHT_FP8||ex->up.kind!=Q38_WEIGHT_FP8||ex->down.kind!=Q38_WEIGHT_FP8)return;
    qt_note(layer,eid,(const uint8_t*)ex->gate.data,(const uint8_t*)ex->up.data,
            (const uint8_t*)ex->down.data,ex->gate.scales,ex->up.scales,ex->down.scales);
}

/* ---- dense trunk on the GPU (R7b, stage 1) ---------------------------------
 * The BF16 trunk is the largest fixed cost of a decode token here (about a
 * third), and it is bandwidth-bound. Every matrix of at least 1 MiB is
 * offered to the tier's placer by name and layer before qt_init; whatever
 * the placer accepts is quantized to int8 per row at start (scale = max|w| /
 * 127, the qwen36 dnproj/lmhead format) and uploaded once; the BF16 copy
 * stays for prefill and as fallback. Q38_TRUNK_GPU=0 keeps the trunk on the
 * CPU (parity runs against the BF16 reference). */
typedef struct { Q38Weight *w; char name[16]; int layer, cpu_only, gq; } Q38TrunkItem;   /* gq: a GGUF's blocks, uploaded as they are */
static Q38TrunkItem *g_trunk; static int g_trunk_n, g_trunk_cap, g_trunk_offer_gpu;
static long g_trunk_min_kb; static const char *g_trunk_skip;   /* read once per load in q38_trunk_offer_all */
/* A GGUF matrix on the CUDA device: the backend's block format 100 + its type (the file's
 * rows, back from the CPU's copy interleaved by 16), 0 when the backend does not take it */
static int q38_cuda_gq_fmt(const Q38Weight *w) {
#ifdef COLI_CUDA
    if(!w||w->kind!=Q38_WEIGHT_GGML||!w->data)return 0;
    const int b=gq_r16_base(w->gq_type),t=b>=0?b:w->gq_type,be=coli_cuda_block_elems(100+t);
    return be>0&&w->cols%be==0&&w->cols%32==0?100+t:0;
#else
    (void)w; return 0;
#endif
}
static void q38_trunk_add(Q38Weight *w,const char *name,int layer) {
    int gq=g_trunk_offer_gpu&&q38_cuda_gq_fmt(w);   /* a GGUF's matrix goes up as its blocks, nothing for the CPU to convert */
    if(!w||(!w->data&&!w->q8)||(!gq&&w->kind!=Q38_WEIGHT_BF16&&w->kind!=Q38_WEIGHT_F32))return;
    size_t bytes=gq?(size_t)w->rows*(((size_t)gq_row_bytes(q38_cuda_gq_fmt(w)-100,w->cols)+3)/4*4)
                   :(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float);
    /* Q38_TRUNK_MIN_KB (default 1024): a round trip costs more than a tiny
     * GEMV saves, and a tiny matrix in BF16 costs nothing on the CPU either;
     * Q38_TRUNK_SKIP=name,name: leave those components in BF16 on the CPU
     * (bisecting a numeric difference, or a component that does not pay) */
    long min_kb=g_trunk_min_kb; const char *skip=g_trunk_skip;
    if(bytes<(size_t)min_kb*1024)return;
    if(skip&&*skip){
        size_t n=strlen(name); const char *s=skip;
        while(*s){ const char *c=strchr(s,','); size_t l=c?(size_t)(c-s):strlen(s);
                   if(l==n&&!strncmp(s,name,n))return; if(!c)break; s=c+1; }
    }
    if(g_trunk_n==g_trunk_cap){
        g_trunk_cap=g_trunk_cap?2*g_trunk_cap:256;
        g_trunk=(Q38TrunkItem*)realloc(g_trunk,(size_t)g_trunk_cap*sizeof(*g_trunk));
        if(!g_trunk){fprintf(stderr,"OOM trunk table\n");exit(1);}
    }
    Q38TrunkItem *it=&g_trunk[g_trunk_n++]; it->w=w; it->layer=layer; it->cpu_only=0; it->gq=gq;
    snprintf(it->name,sizeof it->name,"%s",name);
    if(g_trunk_offer_gpu)qt_trunk_offer(it->name,layer,bytes);
}
static int q38_trunk_enabled(void) {
    const char *e=getenv("Q38_TRUNK_GPU"); return !(e&&e[0]=='0'&&!e[1]);
}
/* the trunk table, built once: lm_head first (the placer takes it first),
 * then the layers in order so a partial placement is a prefix of the layers.
 * The same table feeds the CPU's int8 rows; the placer is told about the
 * matrices only when the GPU trunk is enabled (Q38_TRUNK_GPU). */
static void q38_trunk_offer_all(Model *m) {
    g_trunk_n=0; m->trunk_table_built=1;          /* rebuilt per load: a test opens several models in one process */
    g_trunk_offer_gpu=q38_trunk_enabled();
    { const char *e=getenv("Q38_TRUNK_MIN_KB"); g_trunk_min_kb=e?atol(e):1024; g_trunk_skip=getenv("Q38_TRUNK_SKIP"); }
    Cfg *c=&m->c;
    q38_trunk_add(&m->lm_head,"lmhead",0);
    for(int l=0;l<c->layers;l++){
        Layer *L=&m->L[l];
        if(c->is_attn[l]){
            q38_trunk_add(&L->q,"attnq",l); q38_trunk_add(&L->k,"attnk",l);
            q38_trunk_add(&L->v,"attnv",l); q38_trunk_add(&L->o,"attno",l);
            q38_trunk_add(&L->idx_qk,"qsaidx",l);
        } else {
            q38_trunk_add(&L->dn_qkv,"dnqkv",l); q38_trunk_add(&L->dn_z,"dnz",l);
            q38_trunk_add(&L->dn_out,"dnout",l);
        }
        q38_trunk_add(&L->attn_gr.down,"hcad",l); q38_trunk_add(&L->attn_gr.up,"hcau",l);
        q38_trunk_add(&L->attn_gr.inject,"hcai",l);
        q38_trunk_add(&L->mlp_gr.down,"hcmd",l); q38_trunk_add(&L->mlp_gr.up,"hcmu",l);
        q38_trunk_add(&L->mlp_gr.inject,"hcmi",l);
        q38_trunk_add(&L->sh_g,"shg",l); q38_trunk_add(&L->sh_u,"shu",l); q38_trunk_add(&L->sh_d,"shd",l);
        q38_trunk_add(&L->router,"router",l);
    }
    if(m->mtp){
        /* The MTP head's matrices: int8 on the CPU like the rest, but never
         * offered to the placer, which plans the model's layers only, and
         * never placed by a COLI_PLACE spec that names their component. */
        int offer=g_trunk_offer_gpu,first=g_trunk_n; g_trunk_offer_gpu=0;
        int l=c->layers; Layer *L=&m->L[l];
        q38_trunk_add(&L->q,"attnq",l); q38_trunk_add(&L->k,"attnk",l);
        q38_trunk_add(&L->v,"attnv",l); q38_trunk_add(&L->o,"attno",l);
        q38_trunk_add(&L->idx_qk,"qsaidx",l);
        q38_trunk_add(&L->attn_gr.down,"hcad",l); q38_trunk_add(&L->attn_gr.up,"hcau",l);
        q38_trunk_add(&L->attn_gr.inject,"hcai",l);
        q38_trunk_add(&L->mlp_gr.down,"hcmd",l); q38_trunk_add(&L->mlp_gr.up,"hcmu",l);
        q38_trunk_add(&L->mlp_gr.inject,"hcmi",l);
        q38_trunk_add(&L->sh_g,"shg",l); q38_trunk_add(&L->sh_u,"shu",l); q38_trunk_add(&L->sh_d,"shd",l);
        q38_trunk_add(&L->router,"router",l);
        q38_trunk_add(&m->mtp_fc_emb,"mtpfce",l); q38_trunk_add(&m->mtp_fc_hid,"mtpfch",l);
        q38_trunk_add(&m->mtp_mixer.down,"mtpmixd",l); q38_trunk_add(&m->mtp_mixer.up,"mtpmixu",l);
        for(int i=first;i<g_trunk_n;i++)g_trunk[i].cpu_only=1;
        g_trunk_offer_gpu=offer;
    }
}
/* int8 per row, scale = max|w| / 127 (the qwen36 dnproj/lmhead format) */
static void q38_trunk_quantize(const Q38Weight *w,int8_t **qp,float **scp) {
    int O=w->rows,I=w->cols;
    int8_t *q=(int8_t*)malloc((size_t)O*I); float *sc=(float*)malloc((size_t)O*sizeof(float));
    if(!q||!sc){fprintf(stderr,"OOM trunk quantization\n");exit(1);}
#if defined(__AVX2__)
    if(w->kind==Q38_WEIGHT_BF16){
        const uint16_t *bf=(const uint16_t*)w->data;
        #pragma omp parallel for schedule(static)
        for(int r=0;r<O;r++){
            const uint16_t *srow=bf+(size_t)r*I;
            int8_t *dst=q+(size_t)r*I;
            const __m256 abs_mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            __m256 vmx=_mm256_setzero_ps();
            int k=0;
            for(;k+16<=I;k+=16){
                __m256 v0=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k))),16));
                __m256 v1=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k+8))),16));
                vmx=_mm256_max_ps(vmx,_mm256_max_ps(_mm256_and_ps(v0,abs_mask),_mm256_and_ps(v1,abs_mask)));
            }
            __m128 hi=_mm256_extractf128_ps(vmx,1), lo=_mm256_castps256_ps128(vmx);
            __m128 m4=_mm_max_ps(lo,hi);
            m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4));
            m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
            float mx=_mm_cvtss_f32(m4);
            for(;k<I;k++){ float a=fabsf(bf16_to_f32(srow[k])); if(a>mx)mx=a; }
            float s=mx>0.f?mx/127.f:1.f, inv=1.f/s; sc[r]=s;
            const __m256 vinv=_mm256_set1_ps(inv);
            const __m256i vmin=_mm256_set1_epi32(-127), vmax=_mm256_set1_epi32(127);
            k=0;
            for(;k+32<=I;k+=32){
                __m256 f0=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k))),16));
                __m256 f1=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k+8))),16));
                __m256 f2=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k+16))),16));
                __m256 f3=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(srow+k+24))),16));
                __m256i q0=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f0,vinv)),vmin),vmax);
                __m256i q1=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f1,vinv)),vmin),vmax);
                __m256i q2=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f2,vinv)),vmin),vmax);
                __m256i q3=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f3,vinv)),vmin),vmax);
                __m256i p16_lo=_mm256_permute4x64_epi64(_mm256_packs_epi32(q0,q1),0xD8);
                __m256i p16_hi=_mm256_permute4x64_epi64(_mm256_packs_epi32(q2,q3),0xD8);
                __m256i p8=_mm256_permute4x64_epi64(_mm256_packs_epi16(p16_lo,p16_hi),0xD8);
                _mm256_storeu_si256((__m256i*)(dst+k),p8);
            }
            for(;k<I;k++){int v=(int)lrintf(bf16_to_f32(srow[k])*inv); if(v>127)v=127; if(v<-127)v=-127; dst[k]=(int8_t)v;}
        }
        *qp=q; *scp=sc;
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for(int r=0;r<O;r++){
        float row[8192]; float *src=row; float *heap=NULL;
        if(I>8192){heap=(float*)malloc((size_t)I*sizeof(float)); src=heap;}
        q38_weight_row(w,r,src);
        float mx=0.f; for(int k=0;k<I;k++){float a=fabsf(src[k]); if(a>mx)mx=a;}
        float s=mx>0.f?mx/127.f:1.f, inv=1.f/s; sc[r]=s;
        int8_t *dst=q+(size_t)r*I;
        for(int k=0;k<I;k++){int v=(int)lrintf(src[k]*inv); if(v>127)v=127; if(v<-127)v=-127; dst[k]=(int8_t)v;}
        free(heap);
    }
    *qp=q; *scp=sc;
}
/* The trunk on the CPU: int8 rows with one scale per row, and the BF16 copy
 * released. The trunk is read whole on every token (3.6 G weights on the
 * released checkpoint, more than the ten routed experts), so its bytes are
 * the decode's floor: int8 halves them and the integer kernel keeps up with
 * the memory. Default on; Q38_TRUNK_CPU_INT8=0 keeps the BF16 rows and the
 * f32 kernel, the numeric reference. A matrix the tier already quantized for
 * the GPU keeps those same rows here (prefill rows run on the CPU). */
/* ---- the trunk in int4 on the CPU (Q38_TRUNK_CPU_INT4=1) ----------------------------
 * Q38_TRUNK_STATS=<file> collects, for every trunk matrix, the sum of the squares of
 * each input column over the rows it met (added to the file at exit, by name and
 * layer, so several runs add up). Q38_TRUNK_CPU_INT4=1 then builds the trunk's rows
 * as planar int4-g64 straight from BF16, the scale of each group of 64 chosen among
 * absmax/7 times 1.0..0.6 for the least activation-weighted error when
 * Q38_TRUNK_STATS_IN=<file> names such statistics (plain absmax/7 without), as the
 * routed experts' weighted int4 does. lm_head (unless Q38_TRUNK_INT4_HEAD=1) and the
 * routers stay int8, and so does a matrix whose width is not a multiple of 64. CPU
 * only: with COLI_VULKAN=1 or COLI_CUDA=1 the devices read the int8 rows. */
static char g_q38_tstats_path[4096];
static void q38_tstats_write(void) {
    if(!g_q38_tstats_path[0])return;
    /* an earlier run's sums: added, matched by name and layer */
    FILE *f=fopen(g_q38_tstats_path,"rb");
    if(f){
        char magic[8];int32_t cnt=0;
        if(fread(magic,8,1,f)==1&&!memcmp(magic,"Q38TRK1\0",8)&&fread(&cnt,4,1,f)==1){
            for(int32_t i=0;i<cnt;i++){
                char name[16];int32_t layer,cols;int64_t n;
                if(fread(name,16,1,f)!=1||fread(&layer,4,1,f)!=1||fread(&cols,4,1,f)!=1||fread(&n,8,1,f)!=1)break;
                double *a=(double*)malloc((size_t)cols*sizeof(double));
                if(!a||fread(a,sizeof(double),(size_t)cols,f)!=(size_t)cols){free(a);break;}
                for(int j=0;j<g_trunk_n;j++){
                    Q38Weight *w=g_trunk[j].w;
                    if(w->act2&&g_trunk[j].layer==layer&&w->cols==cols&&!strncmp(g_trunk[j].name,name,16)){
                        for(int c=0;c<cols;c++)w->act2[c]+=a[c];
                        w->act_n+=n;break;
                    }
                }
                free(a);
            }
        }
        fclose(f);
    }
    f=fopen(g_q38_tstats_path,"wb");
    if(!f){perror(g_q38_tstats_path);return;}
    int32_t cnt=0;for(int j=0;j<g_trunk_n;j++)cnt+=g_trunk[j].w->act2!=NULL;
    int ok=fwrite("Q38TRK1\0",8,1,f)==1&&fwrite(&cnt,4,1,f)==1;
    for(int j=0;ok&&j<g_trunk_n;j++){
        Q38Weight *w=g_trunk[j].w;if(!w->act2)continue;
        char name[16]={0};memcpy(name,g_trunk[j].name,sizeof name);
        int32_t layer=g_trunk[j].layer,cols=w->cols;int64_t n=w->act_n;
        ok=fwrite(name,16,1,f)==1&&fwrite(&layer,4,1,f)==1&&fwrite(&cols,4,1,f)==1&&fwrite(&n,8,1,f)==1&&
           fwrite(w->act2,sizeof(double),(size_t)cols,f)==(size_t)cols;
    }
    if(fclose(f)||!ok)fprintf(stderr,"[trunk-stats] %s: write failed\n",g_q38_tstats_path);
    else fprintf(stderr,"[trunk-stats] %s: %d matrices\n",g_q38_tstats_path,(int)cnt);
}
/* importance per column for trunk item j from a Q38_TRUNK_STATS file (mean x^2), NULL if absent */
static float *q38_tstats_importance(FILE *f,const Q38TrunkItem *it,int cols) {
    if(!f)return NULL;
    rewind(f);
    char magic[8];int32_t cnt=0;
    if(fread(magic,8,1,f)!=1||memcmp(magic,"Q38TRK1\0",8)||fread(&cnt,4,1,f)!=1)return NULL;
    for(int32_t i=0;i<cnt;i++){
        char name[16];int32_t layer,c;int64_t n;
        if(fread(name,16,1,f)!=1||fread(&layer,4,1,f)!=1||fread(&c,4,1,f)!=1||fread(&n,8,1,f)!=1)return NULL;
        if(layer==it->layer&&c==cols&&!strncmp(name,it->name,16)&&n>0){
            double *a=(double*)malloc((size_t)c*sizeof(double));float *imp=(float*)malloc((size_t)c*sizeof(float));
            if(!a||!imp||fread(a,sizeof(double),(size_t)c,f)!=(size_t)c){free(a);free(imp);return NULL;}
            for(int k=0;k<c;k++)imp[k]=(float)(a[k]/(double)n)+1e-12f;
            free(a);return imp;
        }
        if(fseek(f,(long)c*(long)sizeof(double),SEEK_CUR))return NULL;
    }
    return NULL;
}
/* one trunk matrix's rows as planar int4-g64, from its BF16/F32 rows */
static void q38_trunk_int4(Q38Weight *w,const float *imp) {
    const int O=w->rows,I=w->cols,ng=xf_groups(I);const size_t rb=xf_row_bytes(I);
    uint8_t *q=(uint8_t*)malloc((size_t)O*rb);float *sc=(float*)malloc((size_t)O*ng*sizeof(float));
    if(!q||!sc){fprintf(stderr,"OOM int4 trunk\n");exit(1);}
    static const float alphas[9]={1.f,.95f,.9f,.85f,.8f,.75f,.7f,.65f,.6f};
    #pragma omp parallel
    {
        float *row=falloc(I);
        #pragma omp for schedule(static)
        for(int r=0;r<O;r++){
            q38_weight_row(w,r,row);
            uint8_t *dst=q+(size_t)r*rb;
            for(int g=0;g<ng;g++){
                const float *v=row+g*XF_BLOCK;const float *a=imp?imp+g*XF_BLOCK:NULL;
                float am=0.f;for(int i=0;i<XF_BLOCK;i++){float t=fabsf(v[i]);if(t>am)am=t;}
                float base=am>0.f?am/7.f:1.f,best_s=base;double best_e=-1.0;
                for(int k=0;k<(a?9:1);k++){
                    float s=base*alphas[k],inv=1.f/s;double e=0.0;
                    for(int i=0;i<XF_BLOCK;i++){int c=(int)lrintf(v[i]*inv);c=c<-8?-8:c>7?7:c;double d=v[i]-s*(float)c;e+=(a?a[i]:1.f)*d*d;}
                    if(best_e<0||e<best_e){best_e=e;best_s=s;}
                }
                sc[(size_t)r*ng+g]=best_s;
                float inv=1.f/best_s;
                for(int k=0;k<32;k++){
                    int lo=(int)lrintf(v[k]*inv),hi=(int)lrintf(v[k+32]*inv);
                    lo=lo<-8?-8:lo>7?7:lo;hi=hi<-8?-8:hi>7?7:hi;
                    dst[g*XF_BLOCK_BYTES+k]=(uint8_t)((lo+8)|((hi+8)<<4));
                }
            }
        }
        free(row);
    }
    w->q4=q;w->q4sc=sc;
}
static int q38_trunk_cpu_int8_wanted(void) {
    const char *e=getenv("Q38_TRUNK_CPU_INT8"); return !(e&&e[0]=='0'&&!e[1]);
}
static void q38_trunk_cpu_int8(Model *m) {
    if(!q38_trunk_cpu_int8_wanted())return;
    if(!m->trunk_table_built)q38_trunk_offer_all(m);   /* the tier may have built it already */
    double t0=now_s(); size_t bytes=0,released=0; int n=0;
    const char *ts=getenv("Q38_TRUNK_STATS");
    if(ts&&*ts){
        snprintf(g_q38_tstats_path,sizeof g_q38_tstats_path,"%s",ts);
        for(int i=0;i<g_trunk_n;i++)g_trunk[i].w->act2=(double*)calloc((size_t)g_trunk[i].w->cols,sizeof(double));
        atexit(q38_tstats_write);
        fprintf(stderr,"[trunk-stats] collecting the trunk's input statistics into %s\n",ts);
    }
    const char *t4=getenv("Q38_TRUNK_CPU_INT4"),*vk=getenv("COLI_VULKAN"),*cu=getenv("COLI_CUDA");
    int int4=t4&&t4[0]=='1'&&!t4[1];
    if(int4&&((vk&&vk[0]=='1')||(cu&&cu[0]=='1'))){
        fprintf(stderr,"[qwen38] Q38_TRUNK_CPU_INT4=1 ignored: a device tier reads the trunk's int8 rows\n");int4=0;
    }
    const char *head4=getenv("Q38_TRUNK_INT4_HEAD"),*sin=getenv("Q38_TRUNK_STATS_IN");
    FILE *stats_in=int4&&sin&&*sin?fopen(sin,"rb"):NULL;
    if(int4&&sin&&*sin&&!stats_in){perror(sin);exit(1);}
    int n4=0,weighted=0;size_t bytes4=0;
    for(int i=0;i<g_trunk_n;i++){
        Q38Weight *w=g_trunk[i].w;
        if(g_trunk[i].gq)continue;   /* a GGUF's blocks: the CPU keeps its own kernels on them */
        int take4=int4&&w->data&&!w->q8&&w->cols%XF_BLOCK==0&&strcmp(g_trunk[i].name,"router")&&
                  (strcmp(g_trunk[i].name,"lmhead")||(head4&&head4[0]=='1'));
        if(take4){
            float *imp=q38_tstats_importance(stats_in,&g_trunk[i],w->cols);
            q38_trunk_int4(w,imp);weighted+=imp!=NULL;free(imp);
            size_t b=(size_t)w->rows*(xf_row_bytes(w->cols)+(size_t)xf_groups(w->cols)*sizeof(float));
            bytes4+=b;n4++;
            uint64_t was=q38_weight_bytes(w);
            if(w->owns_data){free(w->data);w->data=NULL;w->owns_data=0;released+=was;
                             m->resident_weight_bytes-=was;m->resident_weight_bytes+=b;}
            continue;
        }
        if(!w->q8)q38_trunk_quantize(w,&w->q8,&w->q8sc);
        bytes+=(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float); n++;
        if(w->owns_data&&w->data){
            /* every path that reads this matrix now goes through q8 */
            uint64_t was=q38_weight_bytes(w);
            free(w->data); w->data=NULL; w->owns_data=0; released+=was;
            m->resident_weight_bytes-=was; m->resident_weight_bytes+=(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float);
        }
    }
    if(stats_in)fclose(stats_in);
    if(n4)fprintf(stderr,"[qwen38] trunk: %d matrices int4-g64 on the CPU (%.2f GiB, %d weighted by Q38_TRUNK_STATS_IN), the rest int8\n",
                  n4,bytes4/1073741824.0,weighted);
    fprintf(stderr,"[qwen38] trunk: %d matrices int8 on the CPU (%.2f GiB, %.2f GiB of BF16 released) in %.1fs; Q38_TRUNK_CPU_INT8=0 keeps BF16\n",
            n,bytes/1073741824.0,released/1073741824.0,now_s()-t0);
    if(g_q38_tc.hit&&g_q38_tc.hits>0)
        fprintf(stderr,"[qwen38] trunk cache hit: %s (%llu matrices, %.2f GiB pre-quantized int8)\n",
                g_q38_tc.path,(unsigned long long)g_q38_tc.hits,(double)g_q38_tc.hit_bytes/1073741824.0);
    else if(g_q38_tc.active&&!g_q38_tc.hit&&g_trunk_n>0){
        const char **tc_nm=(const char**)calloc((size_t)g_trunk_n,sizeof(const char*));
        int *tc_r=(int*)calloc((size_t)g_trunk_n,sizeof(int));
        int *tc_c=(int*)calloc((size_t)g_trunk_n,sizeof(int));
        const int8_t **tc_q=(const int8_t**)calloc((size_t)g_trunk_n,sizeof(const int8_t*));
        const float **tc_s=(const float**)calloc((size_t)g_trunk_n,sizeof(const float*));
        if(tc_nm&&tc_r&&tc_c&&tc_q&&tc_s){
            for(int i=0;i<g_trunk_n;i++){
                Q38Weight *w=g_trunk[i].w;
                if(!g_trunk[i].gq&&w&&w->src&&w->q8&&w->q8sc){
                    tc_nm[i]=w->src; tc_r[i]=w->rows; tc_c[i]=w->cols; tc_q[i]=w->q8; tc_s[i]=w->q8sc;
                }
            }
            q38_tc_save(g_trunk_n,tc_nm,tc_r,tc_c,tc_q,tc_s);
        }
        free(tc_nm); free(tc_r); free(tc_c); free(tc_q); free(tc_s);
    }
    q38_tc_close();
}

/* The trunk's int8 rows interleaved by 16 for the CPU's kernel (idot.h matmul_q_idot_r16):
 * the same bytes and the same bits, a prompt's rows about twice as fast. In place, a group
 * of 16 rows at a time (a group's rows and its interleaved form are the same byte range).
 * After the draft head has read the rows, and only when no device reads them: the caller
 * skips it under a GPU tier or the Vulkan dense path. Q38_ILV16=0 keeps the rows. */
static void q38_trunk_q8_interleave(Model *m) {
    (void)m;
#ifdef IDOT_R16
    const char *e=getenv("Q38_ILV16"); if(e&&!strcmp(e,"0"))return;
    if(!m->trunk_table_built)return;
    int n=0; double t0=now_s();
    for(int i=0;i<g_trunk_n;i++){
        Q38Weight *w=g_trunk[i].w;
        if(!w->q8||w->q8r16||w->rows%16||w->cols%4)continue;
        const int I=w->cols;
        #pragma omp parallel
        {
            int8_t *t=(int8_t*)malloc((size_t)16*I);
            if(!t){fprintf(stderr,"OOM trunk interleave\n");exit(1);}
            #pragma omp for schedule(static)
            for(int g=0;g<w->rows/16;g++){
                int8_t *grp=w->q8+(size_t)g*16*I;
                i8r16_pack(t,grp,16,I); memcpy(grp,t,(size_t)16*I);
            }
            free(t);
        }
        w->q8r16=1; n++;
    }
    if(n)fprintf(stderr,"[qwen38] trunk: %d int8 matrices interleaved by 16 for the CPU in %.2fs (Q38_ILV16=0 keeps the rows)\n",n,now_s()-t0);
#endif
}
/* Q38_DRAFT_HEAD=int4: the MTP drafts' lm_head as planar int4-g64 (expert_ffn.h's
 * layout, absmax/7 per 64), built once from the rows the model keeps (int8 or BF16).
 * A draft only needs the most likely token and the verify recomputes every row with
 * the full lm_head, so the generated text is the same; what can change is how often a
 * draft is right. Half the bytes of the int8 rows, read with int8 activations. */
static void q38_draft_head_build(Model *m) {
    const char *e=getenv("Q38_DRAFT_HEAD");
    if(!e||strcmp(e,"int4")||!m->mtp_wiring||!m->lm_head.rows)return;
    const int V=m->lm_head.rows,H=m->lm_head.cols;
    if(H%XF_BLOCK){fprintf(stderr,"[qwen38] Q38_DRAFT_HEAD=int4: hidden %d is not a multiple of 64, ignored\n",H);return;}
    double t0=now_s();
    m->draft_codes=(uint8_t*)malloc((size_t)V*xf_row_bytes(H));
    m->draft_sc=(float*)malloc((size_t)V*xf_groups(H)*sizeof(float));
    if(!m->draft_codes||!m->draft_sc){fprintf(stderr,"OOM draft head\n");exit(1);}
    const Q38Weight *w=&m->lm_head;
    #pragma omp parallel
    {
        float *row=falloc(H);
        #pragma omp for schedule(static)
        for(int r=0;r<V;r++){
            if(w->q8)for(int i=0;i<H;i++)row[i]=(float)w->q8[(size_t)r*H+i]*w->q8sc[r];   /* the trunk's int8 rows (BF16 released) */
            else q38_weight_row(w,r,row);
            uint8_t *dst=m->draft_codes+(size_t)r*xf_row_bytes(H);
            for(int g=0;g<H/XF_BLOCK;g++){
                const float *v=row+g*XF_BLOCK;float am=0.f;
                for(int i=0;i<XF_BLOCK;i++){float a=fabsf(v[i]);if(a>am)am=a;}
                float sc=am>0.f?am/7.f:1.f,inv=1.f/sc;
                m->draft_sc[(size_t)r*xf_groups(H)+g]=sc;
                for(int k=0;k<32;k++){
                    int lo=(int)lrintf(v[k]*inv),hi=(int)lrintf(v[k+32]*inv);
                    lo=lo<-8?-8:lo>7?7:lo;hi=hi<-8?-8:hi>7?7:hi;
                    dst[g*XF_BLOCK_BYTES+k]=(uint8_t)((lo+8)|((hi+8)<<4));
                }
            }
        }
        free(row);
    }
    fprintf(stderr,"[qwen38] MTP drafts: lm_head as int4-g64 (%.2f GiB, built in %.1fs); the verify keeps the full one\n",
            ((double)V*xf_row_bytes(H)+(double)V*xf_groups(H)*sizeof(float))/1073741824.0,now_s()-t0);
}
/* logit[V] for one row x[H]: the draft head when there is one, else lm_head */
#ifdef COLI_VULKAN
static int q38c_draft_logits(Model *m,float *logit,const float *x);   /* qwen38_chain.h */
static int q38c_mtp_rows(Model *m,const float *streams,const int *next,int S,int pos_base,float *logit,
                         float *hidden,int settle);   /* qwen38_chain.h: the head's layer on the device */
static void q38c_mtp_host(Model *m,int pos);
#endif
#ifdef COLI_CUDA
static int q38cc_mtp_rows(Model *m,const float *streams,const int *next,int S,int pos_base,float *logit,
                          float *hidden,int settle,int *pick,float *pick_p);   /* qwen38_cuda_chain.h: the head's layer on the card */
static void q38cc_mtp_host(Model *m,int pos);
#endif
static void q38_draft_logits(Model *m,float *logit,const float *x) {
    const int V=m->lm_head.rows,H=m->lm_head.cols;
#ifdef COLI_VULKAN
    if(q38c_draft_logits(m,logit,x))return;   /* the device's lm_head, where the chain holds it */
#endif
    if(!m->draft_codes){q38_weight_matmul(logit,x,&m->lm_head,1,H,V);return;}
    int8_t *xq=(int8_t*)malloc((size_t)H);float *xsum=falloc(H/XF_BLOCK);
    if(!xq){fprintf(stderr,"OOM draft activation\n");exit(1);}
    float sx=xf_act_i8(x,H,xq,xsum);
    const size_t rb=xf_row_bytes(H);const int ng=xf_groups(H);
    #pragma omp parallel for schedule(static)
    for(int r=0;r<V;r++)
        logit[r]=xf_dot_i8(m->draft_codes+(size_t)r*rb,m->draft_sc+(size_t)r*ng,xq,xsum,sx,H);
    free(xq);free(xsum);
}
#ifdef COLI_VULKAN
/* ---- dense weights on the device only (COLI_VK_DENSE_HOST) ----------------------
 * With the trunk on the device (the chain, or COLI_VK_DENSE), every resident matrix is
 * uploaded at start and its host copy (the int8 rows, or the BF16/F32 rows of a matrix
 * below Q38_TRUNK_MIN_KB) is given back. The CPU then never multiplies by it, except
 * after a lost device: q38_weight_matmul reads it back from the checkpoint first
 * (q38_load_weight, then the int8 rows exactly as q38_trunk_cpu_int8 made them) and the
 * copy stays from there on. What keeps its host copy: the embedding (its rows are
 * gathered on the CPU), the vision tower (CPU only), norms and vectors, and with an MTP draft
 * list (q38_vocab_decide) the lm_head, because the list is scored from its int8 rows. */
static Model *g_q38_dho_model;
static pthread_mutex_t g_q38_dho_mx=PTHREAD_MUTEX_INITIALIZER;
static size_t q38_dho_host_bytes(const Q38Weight *w) {
    if(w->q8)return (size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float);
    return w->data?(size_t)q38_weight_bytes(w):0;
}
static void q38_dho_reload(Q38Weight *w) {
    pthread_mutex_lock(&g_q38_dho_mx);
    if(w->vk_gone){
        Model *m=g_q38_dho_model;
        if(!m||!w->vk_name){fprintf(stderr,"[VK] qwen38: a dense matrix the device held alone cannot be read back\n");exit(1);}
        size_t keep=m->resident_weight_bytes;
        Q38Weight nw=q38_load_weight(m,w->vk_name,w->rows,w->cols);
        m->resident_weight_bytes=keep;
        if(w->vk_fmt==1){
            q38_trunk_quantize(&nw,&w->q8,&w->q8sc);
            free(nw.data);
        } else { w->data=nw.data; w->owns_data=1; w->kind=nw.kind; w->elements=nw.elements; }
        free(nw.vk_name);
        w->vk_gone=0;
        coli_vk_dense_host_reloaded(q38_dho_host_bytes(w));
    }
    pthread_mutex_unlock(&g_q38_dho_mx);
}
/* The CPU scores the draft list from the int8 rows of the lm_head. */
static int q38_dho_keeps_host_copy(const Q38Weight *w) {
    return g_q38_dho_model->draft_vocab&&w==&g_q38_dho_model->lm_head;
}
static void q38_dho_drop(Q38Weight *w,size_t *bytes,int *n) {
    if(!w->vk_res||w->vk_gone||!q38_vk_dense_ok(w)||!w->vk_name||!q38_vk_tensor(w)||q38_dho_keeps_host_copy(w))return;
    size_t b=q38_dho_host_bytes(w);
    w->vk_fmt=q38_vk_fmt(w);
    if(w->q8){free(w->q8);free(w->q8sc);w->q8=NULL;w->q8sc=NULL;}
    if(w->owns_data&&w->data){free(w->data);w->data=NULL;w->owns_data=0;}
    w->vk_gone=1;
    coli_vk_dense_host_dropped(b);
    *bytes+=b; (*n)++;
}
/* Every resident matrix the device can take, in a fixed order: the head, each layer's
 * (the MTP head's layer included), the PLE projections, the MTP head's own. A partial
 * chain (qwen38_chain.h) bounds it: the first `layers` layers only, and what is not a
 * layer's (the head, the MTP head) only with `head`. */
static void q38_dho_each(Model *m,void (*f)(Q38Weight *,size_t *,int *),size_t *bytes,int *n,int layers,int head) {
    Cfg *c=&m->c;
    if(head){f(&m->lm_head,bytes,n); f(&m->final_gr.down,bytes,n); f(&m->final_gr.up,bytes,n);}
    for(int i=0;i<=c->layers;i++){
        if(i==c->layers&&(!m->mtp||!head))break;
        if(i<c->layers&&i>=layers)continue;
        Layer *l=&m->L[i];
        Q38Weight *ws[]={&l->attn_gr.down,&l->attn_gr.up,&l->attn_gr.inject,&l->mlp_gr.down,&l->mlp_gr.up,
                         &l->mlp_gr.inject,&l->router,&l->sh_g,&l->sh_u,&l->sh_d,&l->q,&l->k,&l->v,&l->o,
                         &l->idx_qk,&l->dn_qkv,&l->dn_z,&l->dn_b,&l->dn_a,&l->dn_out,&l->ple_key,&l->ple_value};
        for(size_t k=0;k<sizeof ws/sizeof ws[0];k++)f(ws[k],bytes,n);
    }
    if(m->mtp&&head){f(&m->mtp_fc_emb,bytes,n);f(&m->mtp_fc_hid,bytes,n);f(&m->mtp_mixer.down,bytes,n);f(&m->mtp_mixer.up,bytes,n);}
}
static void q38_dho_count(Q38Weight *w,size_t *bytes,int *n) {
    if(w->vk_res&&!w->vk_off&&q38_vk_dense_ok(w)&&!q38_dho_keeps_host_copy(w)){*bytes+=q38_dho_host_bytes(w);(*n)++;}
}
#endif

#ifdef COLI_CUDA
/* ---- the trunk on the card only -------------------------------------------------
 * With the CUDA chain up, every matrix the tier placed answers from the card: the chain's
 * steps and a decode GEMV. Its int8 rows on the host (3.97 GiB on Qwen3.8-Flash-Next)
 * served only prefill rows on the per-matrix path. They go once the chain is up
 * (Q38_TRUNK_HOST_KEEP=1 keeps them). A CPU that needs such a matrix again takes the
 * card's batched GEMV first, else reads it back from the checkpoint and quantizes it as
 * at load (the same bytes), and keeps it. */
static Model *g_q38_card_only_model;
static pthread_mutex_t g_q38_card_only_mx=PTHREAD_MUTEX_INITIALIZER;
static unsigned g_q38_card_only_reloads;
static int q38_trunk_host_keep(void) { return q38_env_bool("Q38_TRUNK_HOST_KEEP",0); }
/* The host bytes of the placed matrices' int8 rows; release = 1 frees them. */
static size_t q38_trunk_card_only(Model *m,int release) {
    size_t bytes=0; int n=0;
    for(int i=0;i<g_trunk_n;i++){
        Q38Weight *w=g_trunk[i].w;
        if(!w->gpu||!w->q8||!w->src)continue;
        size_t b=(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float);
        bytes+=b; n++;
        if(!release)continue;
        free(w->q8); free(w->q8sc); w->q8=NULL; w->q8sc=NULL; w->q8_gone=1;
        m->resident_weight_bytes-=b;
    }
    if(release&&n){
        g_q38_card_only_model=m;
        fprintf(stderr,"[qwen38] trunk: %d matrices on the card only, %.2f GiB of host int8 rows released "
                       "(read back from the checkpoint if the CPU needs one; Q38_TRUNK_HOST_KEEP=1 keeps them)\n",
                n,bytes/1073741824.0);
    }
    return bytes;
}
static void q38_trunk_reload(Q38Weight *w) {
    pthread_mutex_lock(&g_q38_card_only_mx);
    if(w->q8_gone){
        Model *m=g_q38_card_only_model;
        if(!m||!w->src){fprintf(stderr,"qwen38: a trunk matrix the card held alone cannot be read back\n");exit(1);}
        size_t keep=m->resident_weight_bytes;
        Q38Weight nw=q38_load_weight(m,w->src,w->rows,w->cols);
        q38_trunk_quantize(&nw,&w->q8,&w->q8sc);
        q38_weight_free(&nw);
        m->resident_weight_bytes=keep+(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float);
        w->q8_gone=0;
        if(!g_q38_card_only_reloads++)
            fprintf(stderr,"[qwen38] trunk: the CPU needs %s, which the card held alone: read back from the checkpoint "
                           "(each one read stays)\n",w->src);
    }
    pthread_mutex_unlock(&g_q38_card_only_mx);
}
#endif

/* after qt_init: quantize and upload what the placer accepted */
static void q38_trunk_place_all(Model *m) {
    int placed=0,offered=g_trunk_n,release=q38_trunk_cpu_int8_wanted(); size_t placed_bytes=0,released=0; double t0=now_s();
    for(int i=0;i<g_trunk_n;i++){
        Q38TrunkItem *it=&g_trunk[i]; Q38Weight *w=it->w;
        if(it->cpu_only){offered--;continue;}
        int dev=qt_place_of(it->name,it->layer);
        if(dev==QT_PLACE_CPU)continue;
        int O=w->rows,I=w->cols;
        if(it->gq){   /* a GGUF's blocks as the file has them (the rows back from the CPU's interleaved copy) */
            const int fmt=q38_cuda_gq_fmt(w); uint8_t *rows=NULL;
            if(gq_r16_base(w->gq_type)>=0){
                rows=(uint8_t*)malloc((size_t)O*gq_row_bytes(fmt-100,I));
                if(!rows){fprintf(stderr,"OOM GGUF trunk matrix for the device\n");exit(1);}
                gq_r16_unpack(w->gq_type,rows,(const uint8_t*)w->data,O,I);
            }
            int h=qt_dense_init_fmt(rows?(const void*)rows:w->data,NULL,NULL,fmt,I,O,dev,1.f);
            free(rows);
            if(h>=0){ w->gpu=h+1; placed++; placed_bytes+=(size_t)O*gq_row_bytes(fmt-100,I); }
            continue;
        }
        if(!w->q8)q38_trunk_quantize(w,&w->q8,&w->q8sc);   /* kept: the CPU answers prefill rows from the same bytes */
        const int8_t *q=w->q8; const float *sc=w->q8sc;
        int h=qt_dense_init(q,sc,I,O,dev);
        if(h>=0&&getenv("Q38_TRUNK_SELFTEST")){
            /* DIAG: GPU int8 GEMV against the same int8 matrix on the CPU */
            float *x=(float*)malloc((size_t)I*sizeof(float)),*yg=(float*)malloc((size_t)O*sizeof(float)),*yc=(float*)malloc((size_t)O*sizeof(float));
            for(int k=0;k<I;k++)x[k]=sinf(0.37f*k)+0.1f*(k%7);
            for(int r=0;r<O;r++){double a=0; for(int k=0;k<I;k++)a+=(double)q[(size_t)r*I+k]*x[k]; yc[r]=(float)(a*sc[r]);}
            int ok=qt_dense_matmul(h,yg,x,I,O); double num=0,den=0; int worst=0;
            for(int r=0;r<O;r++){double d=yg[r]-yc[r]; num+=d*d; den+=(double)yc[r]*yc[r]; if(fabs(d)>fabs(yg[worst]-yc[worst]))worst=r;}
            fprintf(stderr,"[selftest] %-7s L%-2d [O=%d I=%d] ok=%d rel.err %.2e worst row %d gpu %.5g cpu %.5g\n",it->name,it->layer,O,I,ok,den>0?sqrt(num/den):-1.0,worst,yg[worst],yc[worst]);
            free(x);free(yg);free(yc);
        }
        if(h>=0){ w->gpu=h+1; placed++; placed_bytes+=(size_t)O*I; }
        /* Every CPU read of a placed matrix goes through q8 now, so its BF16 rows go here
         * rather than in q38_trunk_cpu_int8 after the tier is up: the load no longer holds the
         * whole BF16 trunk beside the placed matrices' int8 (Q38_TRUNK_CPU_INT8=0 keeps BF16). */
        if(h>=0&&release&&w->owns_data&&w->data){
            uint64_t was=q38_weight_bytes(w);
            free(w->data); w->data=NULL; w->owns_data=0; released+=was;
            m->resident_weight_bytes-=was; m->resident_weight_bytes+=(size_t)O*I+(size_t)O*sizeof(float);
        }
    }
    if(g_trunk_n)
        fprintf(stderr,"[qtier] qwen38 trunk: %d of %d offered matrices resident (int8, a GGUF's blocks as they are; %.2f GiB; %.2f GiB of BF16 released) in %.1fs; the rest answers from the CPU\n",
                placed,offered,placed_bytes/1073741824.0,released/1073741824.0,now_s()-t0);
}

/* Start the tier after the model is loaded. COLI_CUDA=1 turns it on (the
 * tier reads that itself); it needs every layer's experts in native FP8 with
 * the block-scale bank resident, because the GPU kernels consume exactly the
 * checkpoint layout (e4m3 bytes + [ceil(O/128), ceil(I/128)] scales). */
/* The CUDA tier's warm start for a GGUF's experts and for the experts-mxfp4/ records: the
 * history's most used (.coli_usage, qt_heat_order) until the budget is full, read by layer and
 * expert as the files have them (the three matrices' rows, or one record) in parallel and handed
 * over (the tier copies them). Before, the tier started empty and filled as the CPU's experts
 * passed, converting each. */
static void q38_tier_warm(Model *m,int hist) {
    Cfg *c=&m->c; const int L=c->layers,E=c->experts,all=L*E;
    const char *w=getenv("COLI_CUDA_TIER_WARM");   /* 0: the tier fills as experts pass */
    if(w&&w[0]=='0')return;
    /* hist: rt_load read selections. rt_init makes the counters with or without a history, and
     * their zeros would only replace the tier's order (HEAT_FILE's, or none) with a sort of ties. */
    if(hist)qt_heat_order(rt_counts_all(),L,E);
    int *pl=(int*)malloc((size_t)all*sizeof(int)),*pe=(int*)malloc((size_t)all*sizeof(int));
    if(!pl||!pe){free(pl);free(pe);return;}
    int n=qt_plan_fill(pl,pe,all);
    /* the plan read by layer, then expert: a layer's experts lie in that order in its three
     * tensors, and in the history's order the reads jump across the file, each one on its own
     * on a disk whose pages are not cached. The set is the plan's; the tier takes its arena's
     * slots, which are all alike, in this order. */
    uint8_t *in=(uint8_t*)calloc((size_t)all,1);
    if(in){
        for(int i=0;i<n;i++)in[pl[i]*E+pe[i]]=1;
        for(int g=0,k=0;g<all;g++)if(in[g]){pl[k]=g/E;pe[k]=g%E;k++;}
        free(in);
    }
    double t0=now_s();
    /* a GGUF's layer tensors, once (the sidecars' records need none: their layers hold no ggml tensors) */
    const gguf_tensor *(*lt)[3]=g_q38_gguf?(const gguf_tensor *(*)[3])calloc((size_t)L,sizeof(*lt)):NULL;
    int64_t (*leb)[3]=g_q38_gguf?(int64_t (*)[3])calloc((size_t)L,sizeof(*leb)):NULL;
    if(lt&&leb){
        for(int l=0;l<L;l++){
            q38_gg_expert_tensors(m,l,lt[l]);
            for(int k=0;k<3;k++) leb[l][k]=lt[l][k]->nbytes/E;
        }
    }
    int start_i=0;
#ifdef COLI_CUDA
    {
        const char *wd_env=getenv("Q38_WARM_DIRECT");
        int want_wd=!(wd_env&&wd_env[0]=='0');
        if(want_wd&&n>0&&lt&&leb&&qt_warm_gguf_ready()){
            enum { Q38_GWAVE = 64 };
            size_t max_sl=qt_warm_gguf_max_slot();
            size_t stg_stride=(max_sl*(size_t)Q38_GWAVE+4095u)&~(size_t)4095u;
            uint8_t *stg_base=NULL;
            if(max_sl>0){
#ifdef _WIN32
                stg_base=(uint8_t*)_aligned_malloc(2*stg_stride,4096);
#else
                if(posix_memalign((void**)&stg_base,4096,2*stg_stride)) stg_base=NULL;
#endif
            }
            if(stg_base){
                memset(stg_base,0,2*stg_stride);
                uint8_t *stg[2]={stg_base,stg_base+stg_stride};
                int pinned=coli_cuda_host_register(stg_base,2*stg_stride);
                int ok_all=1,done_n=0,cur=0;
                int prev_valid=0,prev_dev=0,prev_cnt=0,prev_l[Q38_GWAVE],prev_e[Q38_GWAVE],prev_aslot[Q38_GWAVE];
                for(int w0=0;w0<n&&ok_all;){
                    int l=pl[w0],w1=w0+1;
                    while(w1<n&&w1-w0<Q38_GWAVE&&pl[w1]==l)w1++;
                    int cnt=w1-w0,dev=0,aslot[Q38_GWAVE],got=0;
                    void *dptr[Q38_GWAVE];
                    size_t ou=0,od=0,sl=0;
                    for(int k=0;k<cnt;k++){
                        if(!qt_warm_gguf_begin(l,pe[w0+k],&dev,&dptr[k],&ou,&od,&sl,&aslot[k]))break;
                        got++;
                    }
                    if(got!=cnt){
                        for(int k=0;k<got;k++)qt_warm_gguf_commit(l,pe[w0+k],aslot[k],0);
                        ok_all=0; break;
                    }
                    const gguf_tensor *tg=lt[l][0],*tu=lt[l][1],*td=lt[l][2];
                    int64_t ebg=leb[l][0],ebu=leb[l][1],ebd=leb[l][2];
                    uint8_t *sb=stg[cur];
                    #pragma omp parallel for schedule(static)
                    for(int k=0;k<cnt;k++){
                        int e=pe[w0+k];
                        uint8_t *dst=sb+(size_t)k*sl;
                        q38_gg_read(tg,dst,(int64_t)e*ebg,ebg);
                        q38_gg_read(tu,dst+ou,(int64_t)e*ebu,ebu);
                        q38_gg_read(td,dst+od,(int64_t)e*ebd,ebd);
                    }
                    if(prev_valid){
                        int sy=coli_cuda_pipe_sync(prev_dev);
                        for(int k=0;k<prev_cnt;k++){
                            if(!qt_warm_gguf_commit(prev_l[k],prev_e[k],prev_aslot[k],sy))ok_all=0;
                            else if(sy)done_n++;
                        }
                        prev_valid=0;
                        if(!sy){
                            for(int k=0;k<cnt;k++)qt_warm_gguf_commit(l,pe[w0+k],aslot[k],0);
                            ok_all=0; break;
                        }
                        if(ok_all)start_i=w0;   /* the previous wave is in: the CPU loop starts past it */
                    }
                    int contig=1;
                    for(int k=1;k<cnt&&contig;k++)
                        if((const char*)dptr[k]!=(const char*)dptr[0]+(size_t)k*sl)contig=0;
                    int async_ok=0;
                    if(pinned&&contig&&coli_cuda_copy_async(dev,dptr[0],sb,(size_t)cnt*sl)){
                        async_ok=1;
                        prev_valid=1; prev_dev=dev; prev_cnt=cnt;
                        for(int k=0;k<cnt;k++){prev_l[k]=l;prev_e[k]=pe[w0+k];prev_aslot[k]=aslot[k];}
                        cur^=1;
                    } else {
                        int up_ok=1;
                        if(contig) up_ok=coli_cuda_pipe_upload(dev,dptr[0],sb,(size_t)cnt*sl);
                        else {
                            for(int k=0;k<cnt&&up_ok;k++)
                                up_ok=coli_cuda_pipe_upload(dev,dptr[k],sb+(size_t)k*sl,sl);
                        }
                        for(int k=0;k<cnt;k++){
                            if(!qt_warm_gguf_commit(l,pe[w0+k],aslot[k],up_ok))ok_all=0;
                            else if(up_ok)done_n++;
                        }
                        if(!up_ok){ ok_all=0; break; }
                        if(ok_all)start_i=w1;
                    }
                    (void)async_ok;
                    w0=w1;
                }
                if(prev_valid){
                    int sy=coli_cuda_pipe_sync(prev_dev);
                    for(int k=0;k<prev_cnt;k++){
                        if(!qt_warm_gguf_commit(prev_l[k],prev_e[k],prev_aslot[k],sy))ok_all=0;
                        else if(sy)done_n++;
                    }
                }
                if(pinned)coli_cuda_host_unregister(stg_base);
#ifdef _WIN32
                _aligned_free(stg_base);
#else
                free(stg_base);
#endif
                if(ok_all&&done_n==n){
                    fprintf(stderr,"[qtier] qwen38: warm start (direct-to-VRAM async double-buffered GGUF waves of %d, %s): %d/%d experts in VRAM (%s) -- %.2f s\n",
                            Q38_GWAVE,pinned?"pinned":"pageable",done_n,n,hist?".coli_usage":"no history: in order",now_s()-t0);
                    free(lt);free(leb);free(pl);free(pe);
                    return;
                }
            }
        }
    }
#endif
    #pragma omp parallel
    {
        uint8_t *buf=NULL; size_t cap=0;
        #pragma omp for schedule(dynamic,4)
        for(int i=start_i;i<n;i++){
            if(g_q38_i4_tier){   /* a sidecar record: the three matrices' planar codes, then their scales */
                const Q38Int4Experts *x=m->x4;
                if((size_t)x->record_bytes>cap){uint8_t *nb=(uint8_t*)realloc(buf,(size_t)x->record_bytes);if(!nb){qt_note_planned(pl[i],pe[i],NULL,NULL,NULL,NULL,NULL,NULL);continue;}buf=nb;cap=(size_t)x->record_bytes;}
                q38_x4_read(m,pl[i],pe[i],buf,x->record_bytes,"pread Qwen3.8 int4 expert (CUDA tier warm start)");
                const uint8_t *g=buf,*u=g+x->code_bytes[0],*d=u+x->code_bytes[1];
                const float *sg=(const float*)(buf+x->scale_off),*su=sg+x->scale_count[0],*sd=su+x->scale_count[1];
                qt_note_planned(pl[i],pe[i],g,u,d,sg,su,sd);
                continue;
            }
            if(g_q38_mx4_tier){   /* one record: its scales and codes where q38_mx4_offsets puts them */
                const size_t rb=(size_t)m->x4->record_bytes;
                if(rb>cap){uint8_t *nb=(uint8_t*)realloc(buf,rb);if(nb){buf=nb;cap=rb;}}
                if(rb>cap||!q38_layer_int4(m,pl[i])){qt_note_planned(pl[i],pe[i],NULL,NULL,NULL,NULL,NULL,NULL);continue;}
                q38_x4_read(m,pl[i],pe[i],buf,(int64_t)rb,"pread Qwen3.8 mxfp4 expert (tier warm start)");
                int64_t co[3],so[3]; q38_mx4_offsets(m->x4,co,so);
                qt_note_planned(pl[i],pe[i],buf+co[0],buf+co[1],buf+co[2],
                                (const float*)(buf+so[0]),(const float*)(buf+so[1]),(const float*)(buf+so[2]));
                continue;
            }
            const gguf_tensor *t[3];
            int64_t eb[3]; size_t tot=0;
            if(lt&&leb){
                for(int k=0;k<3;k++){t[k]=lt[pl[i]][k];eb[k]=leb[pl[i]][k];tot+=(size_t)eb[k];}
            } else {
                q38_gg_expert_tensors(m,pl[i],t);
                for(int k=0;k<3;k++){eb[k]=t[k]->nbytes/E;tot+=(size_t)eb[k];}
            }
            if(tot>cap){uint8_t *nb=(uint8_t*)realloc(buf,tot);if(!nb){qt_note_planned(pl[i],pe[i],NULL,NULL,NULL,NULL,NULL,NULL);continue;}buf=nb;cap=tot;}
            for(int k=0,o=0;k<3;o+=(int)eb[k],k++)q38_gg_read(t[k],buf+o,(int64_t)pe[i]*eb[k],eb[k]);
            qt_note_planned(pl[i],pe[i],buf,buf+eb[0],buf+eb[0]+eb[1],NULL,NULL,NULL);
        }
        free(buf);
    }
    qt_fill_wait();
    fprintf(stderr,"[qtier] qwen38: warm start, %d of the %s experts in VRAM, the history's most used first (%s) -- %.1f s\n",
            n,g_q38_i4_tier?"int4-g64 sidecar's":g_q38_mx4_tier?"mxfp4":"GGUF's",hist?".coli_usage":"no history: expert by expert across the layers",now_s()-t0);
    free(lt);free(leb);free(pl);free(pe);
}
#ifdef COLI_CUDA
static size_t q38cc_reserve_bytes(Model *m);   /* qwen38_cuda_chain.h */
static int q38cc_kv_start_of(int cap);
static size_t q38cc_stage_mb_env(void); static size_t q38cc_prompt_stage_bytes(Model *m); static size_t q38cc_gguf_stride(Model *m);
static int q38cc_env_on(void);
/* the chain's own device memory (COLI_CUDA_CHAIN=1), offered as a component of its own before
 * the tier sizes the experts' budget: the chain allocates it after q38_tier_start, and the
 * experts would take that room first; 0: no chain */
static size_t q38cc_places_reserve(size_t room,int experts);   /* qwen38_cuda_chain.h */
static void q38cc_places_plan_at_tier(Model *m);
/* where the room the trunk leaves is short of the chain's reserve the placer asks for a plan that fits it
 * (q38cc_reserve_fit, qwen38_cuda_chain.h: a chunk's rows, a layer-major segment, the MTP head, in that order) */
static Model *g_q38cc_fit_model;
static size_t q38cc_reserve_fit(size_t room);
static int q38_tier_offer_chain(Model *m) {
    if(!q38cc_env_on())return 0;
    size_t rb=q38cc_reserve_bytes(m);
    g_q38cc_fit_model=m;
    /* a card that shares the host's memory (a GB10): the plan's CUDA_EXPERT_GB is the experts and the trunk out of the
     * shared pool, this chain's own memory not in it, and the placer takes it from that number as a part of the trunk:
     * Qwen3.8-Flash-Next's int4-g64 experts left 2065 of 24576 to the CPU that way, 35 GB of the memory unused (the
     * RAM caches brake at what the system keeps, so the number may grow by it) */
    {   const char *bg=getenv("CUDA_EXPERT_GB"), *gp=getenv("COLI_GPU");
        if(bg&&*bg&&strcmp(bg,"auto")&&atof(bg)>0&&coli_cuda_device_integrated(gp&&*gp?atoi(gp):0)){
            char v[32]; snprintf(v,sizeof v,"%.3f",atof(bg)+(double)rb/1073741824.0); setenv("CUDA_EXPERT_GB",v,1);
        }
    }
    qt_trunk_offer_fit("chain",0,rb,q38cc_reserve_fit);
    const int ctx=m->kv_cap>0?m->kv_cap:m->max_t>0?m->max_t:qwen38_max_ctx(), first=q38cc_kv_start_of(ctx);
    if(first<ctx)
        fprintf(stderr,"[qtier] qwen38: %.2f GiB asked for the CUDA chain (its mirrors at %d of the context's %d positions, grown as a "
                       "conversation needs; its scratch and own matrices)\n",rb/1073741824.0,first,ctx);
    else
        fprintf(stderr,"[qtier] qwen38: %.2f GiB asked for the CUDA chain (its mirrors at %d positions, its scratch and own matrices)\n",
                rb/1073741824.0,ctx);
    q38cc_places_plan_at_tier(m);   /* KV_SLOTS > 1: the places past the chain's own, out of the experts' budget */
    return 1;
}
#endif
static void q38_ram_excl_init(int layers) {
    if(q38_env_bool("Q38_RAM_EXCL",0)){
        g_q38_ram_excl=layers;
        fprintf(stderr,"[qwen38] Q38_RAM_EXCL=1: a full RAM layer gives up first a slot whose expert VRAM holds\n");
    }
}
static void q38_tier_up(Model *m);
static void q38_tier_start(Model *m,int cap) {
    g_q38_mx4_tier=0;   /* per load: a process may open another model (the tests do) */
    const char *on=getenv("COLI_CUDA");
    g_q38_fp8_tier=0; g_q38_i4_tier=0; g_q38_ram_excl=0;
    if(!on||on[0]!='1'||on[1]){
#ifdef COLI_CUDA
        /* unset only: COLI_CUDA=0, or the Vulkan tier, is a choice */
        const char *vk=getenv("COLI_VULKAN");
        if(!(on&&*on)&&!(vk&&*vk=='1'))
            fprintf(stderr,"[qtier] qwen38: COLI_CUDA is not set: the experts and the trunk stay on the CPU "
                           "(COLI_CUDA=1, or coli --gpu auto, puts them on the card)\n");
#endif
        return;
    }
    Cfg *c=&m->c;
    if(g_q38_gguf){
#ifdef COLI_CUDA
        /* a GGUF's experts as the file has them (the backend's block formats), gate/up and
         * down types by layer; every layer's types ones the tier's groups compute */
        const int L=c->layers;
        int *tg=(int*)malloc((size_t)L*sizeof(int)),*td=(int*)malloc((size_t)L*sizeof(int));
        size_t *bg=(size_t*)malloc((size_t)L*sizeof(size_t)),*bd=(size_t*)malloc((size_t)L*sizeof(size_t));
        int ok=tg&&td&&bg&&bd;
        for(int l=0;ok&&l<L;l++){
            const gguf_tensor *t[3]; q38_gg_expert_tensors(m,l,t);
            int eg=coli_cuda_block_elems(100+t[0]->type),ed=coli_cuda_block_elems(100+t[2]->type);
            ok=t[0]->type==t[1]->type&&cc_moe_block_type(t[0]->type)&&cc_moe_block_type(t[2]->type)&&
               eg>0&&ed>0&&c->hidden%eg==0&&c->inter%ed==0;
            if(ok){ tg[l]=t[0]->type; td[l]=t[2]->type; bg[l]=(size_t)(t[0]->nbytes/c->experts); bd[l]=(size_t)(t[2]->nbytes/c->experts); }
        }
        if(!ok)fprintf(stderr,"[qtier] qwen38: the GGUF's expert types are not all ones the CUDA tier computes; the experts stay on the CPU\n");
        q38_trunk_offer_all(m);
        /* before the arena takes the budget */
        if(ok&&q38_tier_offer_chain(m)&&!q38cc_stage_mb_env())
            qt_reserve_stage(q38cc_prompt_stage_bytes(m),(size_t)c->experts*q38cc_gguf_stride(m));
        /* each expert in a slot of its own layer's size (one device), the chain's promotions too
         * (qt_chain_arena_exact): unsloth's UD-IQ2_XS mixes layers of 1.45 to 2.09 MB experts, and
         * slots of the largest held a fifth fewer. With the chain only: the tier on its own swaps an
         * expert only for one of its size, and on UD-IQ2_XS its decode came 5-12% slower (8.5-9.3
         * against 8.9-10.0 tok/s) with 11424 experts on the card against 9029.
         * COLI_CUDA_EXACT_SLOTS=1: there too, =0: the largest's for all */
        { const char *xs=getenv("COLI_CUDA_EXACT_SLOTS"); qt_gguf_exact_slots(xs&&*xs ? *xs!='0' : q38cc_env_on()); }
        if(ok&&qt_init_gguf(L,c->experts,c->hidden,c->inter,cap,c->topk,tg,td,bg,bd,1)){
            atexit(qt_shutdown); g_q38_gguf_tier=1;
            fprintf(stderr,"[qtier] qwen38: the GGUF's experts on the CUDA tier as the file has them (RAM LRU %d/layer; experts go to VRAM as they get hot)\n",cap);
            q38_ram_excl_init(L);
            q38_trunk_place_all(m);   /* the warm start (q38_tier_warm) once the history is loaded */
        }
        free(tg); free(td); free(bg); free(bd);
#else
        (void)cap;
#endif
        return;
    }
    if(m->x4&&m->x4->lb&&m->x4->lb->mx){
        /* AMD Quark's MXFP4 records (experts-mxfp4/): the tier streams them as fmt 7 in copy mode,
         * fed as the FP8 tier is (q38_tier_note), and warmed from the records (q38_tier_warm) */
        q38_trunk_offer_all(m);
#ifdef COLI_CUDA
        q38_tier_offer_chain(m);
#endif
        if(qt_init_mxfp4(c->layers,c->experts,c->hidden,c->inter,cap,c->topk)){
            g_q38_mx4_tier=1;
            fprintf(stderr,"[qtier] qwen38: mxfp4 expert tier on (RAM LRU %d/layer stays; experts stream to VRAM as they get hot)\n",cap);
            q38_tier_up(m);
        } else
            fprintf(stderr,"[qtier] qwen38: the CUDA expert tier did not start; the mxfp4 experts stay on the CPU\n");
        return;
    }
    /* a build with Vulkan too hands colibri's sidecars to the Vulkan tier (below) unless COLI_VULKAN says otherwise:
     * its host pool serves the experts the card leaves (the release's 64 GiB of int4-g64 on a 24 GB card:
     * 23.7-24.9 tok/s), which this tier computes on the CPU */
    int vk_handoff=0;
#ifdef COLI_VULKAN
    { const char *vk=getenv("COLI_VULKAN"); vk_handoff=!(vk&&*vk); }
#endif
    if(m->x4&&!m->x4->lb&&!vk_handoff){
        /* our int4-g64 sidecar (tools/convert_qwen38_experts_int4.py): the tier's int4 copy mode (fmt 4, a scale per
         * 64 inputs), fed the planar blocks a slot holds (qt_source_planar), qwen36's way with the same codes. Every
         * layer from the sidecar (a partial one, Q38_EXPERT_PARTIAL, mixes in FP8 layers: below). The MTP head's
         * layer keeps the snapshot's FP8 experts and the CPU. The experts the card does not hold are the CPU's
         * (no host pool for this format yet). */
        int whole=1;
        for(int l=0;l<c->layers;l++)whole&=q38_layer_int4(m,l);
        if(whole){
            q38_trunk_offer_all(m);                    /* sizes only; the placer decides in qt_init */
            g_q38_i4_tier=1;                           /* the CUDA chain defaults on (q38cc_env_on) */
#ifdef COLI_CUDA
            q38_tier_offer_chain(m);
#endif
            qt_source_planar(1);
            qt_note_copies(1);                         /* the LRU recycles slots, and an r16 slot comes back through a buffer */
            if(qt_init(c->layers,c->experts,c->hidden,c->inter,cap,c->topk,64,1)){
                atexit(qt_shutdown);
                fprintf(stderr,"[qtier] qwen38: the int4-g64 sidecar's experts on the CUDA tier (RAM LRU %d/layer stays; "
                               "experts go to VRAM as they get hot)\n",cap);
                q38_trunk_place_all(m);
                return;
            }
            qt_source_planar(0); qt_note_copies(0);
            g_q38_i4_tier=0;
        }
    }
    if(m->x4){
        /* the low-bit sidecars and a partial int4 one: the tier streams e4m3 bytes (fmt 8) or a whole int4-g64
         * sidecar. A build with Vulkan too hands colibri's sidecars to the Vulkan tier, which takes its int4
         * and low-bit records (blockdec.glsl), and its dense chain: the same card, unless
         * COLI_VULKAN=0 gives a whole int4-g64 sidecar to this tier (above) and keeps the rest on the CPU
         * (the other engines' way, #2248). */
#ifdef COLI_VULKAN
        if(vk_handoff){
            setenv("COLI_VULKAN","1",1);
            fprintf(stderr,"[qtier] qwen38: the %s experts go to the Vulkan tier and its host pool, the same card "
                           "(COLI_VULKAN=0: %s)\n",m->x4->lb?m->x4->lb->name:"int4-g64",
                    m->x4->lb?"they stay on the CPU":"a whole int4-g64 sidecar on the CUDA tier, the rest on the CPU");
            return;
        }
#endif
        fprintf(stderr,"[qtier] qwen38: the expert tier takes native FP8 experts and a whole int4-g64 sidecar; the %s "
                       "experts stay on the CPU and the tier stays off (Q38_EXPERT_INT4=0 gives it the FP8 ones)\n",
                m->x4->lb?m->x4->lb->name:"partial int4-g64");
        return;
    }
    if(!m->native_fp8){
        fprintf(stderr,"[qtier] qwen38: expert tier needs native FP8 experts (Q38_NATIVE_FP8=1); staying on the CPU\n");
        return;
    }
    for(int layer=0;layer<c->layers;layer++)
        if(!q38_prepare_expert_scale_bank(m,layer)){
            fprintf(stderr,"[qtier] qwen38: layer %d's expert block scales (weight_scale_inv) are not ones the tier's bank reads "
                           "(a tensor missing or of another shape, or two overlapping); the experts and the trunk stay on the CPU "
                           "and the CUDA chain stays off\n",layer);
            return;
        }
    q38_trunk_offer_all(m);                        /* sizes only; the placer decides in qt_init */
    g_q38_fp8_tier=1;
#ifdef COLI_CUDA
    q38_tier_offer_chain(m);                       /* as on a GGUF: the promotions would fill the chain's room */
#endif
    if(qt_init_fp8(c->layers,c->experts,c->hidden,c->inter,cap,c->topk,E4M3_LUT)){
        fprintf(stderr,"[qtier] qwen38: fp8 expert tier on (RAM LRU %d/layer stays; experts stream to VRAM as they get hot)\n",cap);
        q38_tier_up(m);
    } else g_q38_fp8_tier=0;
}
/* the FP8 or MXFP4 expert tier is up: the trunk the placer accepted goes to the card, and
 * Q38_DN_GPU's per-layer DeltaNet step */
static void q38_tier_up(Model *m) {
    Cfg *c=&m->c;
    {
        atexit(qt_shutdown);
        q38_ram_excl_init(c->layers);
        q38_trunk_place_all(m);
        /* Q38_DN_GPU=1: where dnqkv, dnz and dnout of a DeltaNet layer all sit
         * on one card, the conv ring, the recurrence and the gated norm go there
         * too, and a decode token runs the layer end to end on the device
         * (qwen36 measured 8 of 39 ms/token in these round trips). */
        const char *dg=getenv("Q38_DN_GPU"); int cc=0;
#ifdef COLI_CUDA
        cc=q38cc_env_on();
#endif
        if(cc&&dg&&dg[0]=='1')
            fprintf(stderr,"[dn] qwen38: the CUDA chain runs the DeltaNet layers inside it; Q38_DN_GPU's per-layer step is not set up beside it (COLI_CUDA_CHAIN=0 for that)\n");
        if(dg&&dg[0]=='1'&&!dg[1]&&!cc){
            int n=0; double vram=0;
            for(int i=0;i<c->layers;i++){
                Layer *L=&m->L[i];
                if(c->is_attn[i]||!L->dn_qkv.gpu||!L->dn_z.gpu||!L->dn_out.gpu)continue;
                if(qt_dn_gpu_init_dense(i,c->dn_vheads,c->dn_kheads,c->dn_kdim,c->dn_vdim,c->dn_conv_dim,c->dn_convk,c->hidden,
                                        L->dn_conv,L->dn_norm,c->eps,1,L->dn_qkv.gpu,L->dn_z.gpu,L->dn_out.gpu)){
                    n++; vram+=(double)c->dn_vheads*c->dn_kdim*c->dn_vdim*4+(double)c->dn_conv_dim*(c->dn_convk-1)*4;
                }
            }
            m->dn_dev=n>0;
            if(n)fprintf(stderr,"[dn] qwen38: %d DeltaNet layers run on the GPU end to end (conv, recurrence, gated norm; %.0f MB of state in VRAM)\n",n,vram/1048576.0);
            else fprintf(stderr,"[dn] Q38_DN_GPU=1 but no DeltaNet layer has dnqkv, dnz and dnout on one card; the CPU path stands\n");
        }
    }
}

/* ---- Vulkan routed-expert tier (vk_tier.c) -------------------------------------
 * The tier computes the resident experts of a step on the device while the CPU
 * computes the rest; every expert's output then joins the row in rank order, the
 * device's and the CPU's alike, so the sum's order is the CPU run's whatever was
 * resident. The MTP head's layer too (index c.layers, the tier's extra layer), with
 * the experts the snapshot keeps (FP8 beside the sidecar's int4). A slot's bytes are
 * what the tier reads when it promotes the expert: codes and scales of each matrix. */
/* GGUF mode: the tier takes int8 with a scale per 32 (gq_rows_i8, +0.4-0.55% on the ggml
 * types, exact for Q8_0); converted only for an expert it takes (vkt_wants), and given
 * back once it has copied it (q38_vk_src_done): no second copy stays in RAM. */
static int g_q38_vk_raw;   /* the tier holds the GGUF experts' blocks as the file has them (blockdec.glsl) */
static VktExpertSrc q38_vk_src(Slot *ex) {
    if(g_q38_gguf&&ex->gate.kind==Q38_WEIGHT_GGML&&g_q38_vk_raw){
        if(gq_r16_base(ex->gate.gq_type)>=0||gq_r16_base(ex->up.gq_type)>=0||gq_r16_base(ex->down.gq_type)>=0){
            /* the file's rows back from the interleaved slot, in one copy q38_vk_src_done frees */
            const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down}; int64_t off[4]={0};
            for(int k=0;k<3;k++){
                const int ft=gq_r16_base(w[k]->gq_type)>=0?gq_r16_base(w[k]->gq_type):w[k]->gq_type;
                off[k+1]=off[k]+(int64_t)w[k]->rows*gq_row_bytes(ft,w[k]->cols);
            }
            if(!ex->t8&&!(ex->t8=(int8_t*)malloc((size_t)off[3]))){fprintf(stderr,"OOM GGUF expert for the Vulkan tier\n");exit(1);}
            uint8_t *b=(uint8_t*)ex->t8;
            for(int k=0;k<3;k++){
                if(gq_r16_base(w[k]->gq_type)>=0)gq_r16_unpack(w[k]->gq_type,b+off[k],(const uint8_t*)w[k]->data,w[k]->rows,w[k]->cols);
                else memcpy(b+off[k],w[k]->data,(size_t)(off[k+1]-off[k]));
            }
            return (VktExpertSrc){b,b+off[1],b+off[2],NULL,NULL,NULL};
        }
        return (VktExpertSrc){ex->gate.data,ex->up.data,ex->down.data,NULL,NULL,NULL};
    }
#ifdef VQ2R16_ON
    if(ex->gate.kind==Q38_WEIGHT_VQ2&&ex->gate.r16){
        /* as below for the rows: per matrix its codes, then its scale bytes and f32 row scales */
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};size_t tot=0;
        for(int k=0;k<3;k++)tot+=(size_t)w[k]->rows*(vq2_code_bytes(w[k]->cols)+vq2_scale_bytes(w[k]->cols)+sizeof(float));
        if(!ex->t8&&!(ex->t8=(int8_t*)malloc(tot))){fprintf(stderr,"OOM low-bit expert for the Vulkan tier\n");exit(1);}
        uint8_t *b=(uint8_t*)ex->t8;const void *cd[3],*bl[3];
        for(int k=0;k<3;k++){
            const size_t cbk=(size_t)w[k]->rows*vq2_code_bytes(w[k]->cols),qr=(size_t)w[k]->rows*vq2_scale_bytes(w[k]->cols);
            vq2r16_unpack(b,b+cbk,(float*)(b+cbk+qr),(const uint8_t*)w[k]->data,w[k]->rows,w[k]->cols);
            cd[k]=b;bl[k]=b+cbk;b+=cbk+qr+(size_t)w[k]->rows*sizeof(float);
        }
        return (VktExpertSrc){cd[0],cd[1],cd[2],bl[0],bl[1],bl[2]};
    }
#endif
#ifdef XL16_ON
    if(ex->gate.kind==Q38_WEIGHT_LOWBIT16&&ex->gate.r16){
        /* the interleaved slot back to the rows the tier reads: per matrix its codes, then
         * its scale bytes and f32 row scales, in one copy q38_vk_src_done frees */
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};size_t tot=0;
        for(int k=0;k<3;k++)tot+=(size_t)w[k]->rows*(xl_code_bytes(w[k]->lbits,w[k]->cols)+xl_scale_bytes(w[k]->cols)+sizeof(float));
        if(!ex->t8&&!(ex->t8=(int8_t*)malloc(tot))){fprintf(stderr,"OOM low-bit expert for the Vulkan tier\n");exit(1);}
        uint8_t *b=(uint8_t*)ex->t8;const void *cd[3],*bl[3];
        for(int k=0;k<3;k++){
            const size_t cbk=(size_t)w[k]->rows*xl_code_bytes(w[k]->lbits,w[k]->cols),qr=(size_t)w[k]->rows*xl_scale_bytes(w[k]->cols);
            xl16_unpack(b,b+cbk,(float*)(b+cbk+qr),(const uint8_t*)w[k]->data,w[k]->rows,w[k]->lbits,w[k]->cols);
            cd[k]=b;bl[k]=b+cbk;b+=cbk+qr+(size_t)w[k]->rows*sizeof(float);
        }
        return (VktExpertSrc){cd[0],cd[1],cd[2],bl[0],bl[1],bl[2]};
    }
#endif
#ifdef XF16_ON
    if(ex->gate.kind==Q38_WEIGHT_INT4G64&&ex->gate.r16){
        /* the interleaved slot back to the planar rows and their scales the tier reads, per
         * matrix its codes then its scales, in one copy q38_vk_src_done frees */
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};size_t tot=0;
        for(int k=0;k<3;k++)tot+=(size_t)w[k]->rows*(xf_row_bytes(w[k]->cols)+(size_t)xf_groups(w[k]->cols)*sizeof(float));
        if(!ex->t8&&!(ex->t8=(int8_t*)malloc(tot))){fprintf(stderr,"OOM int4 expert for the Vulkan tier\n");exit(1);}
        uint8_t *b=(uint8_t*)ex->t8;const void *cd[3],*sc[3];
        for(int k=0;k<3;k++){
            const size_t cbk=(size_t)w[k]->rows*xf_row_bytes(w[k]->cols);
            xf16_unpack(b,(float*)(b+cbk),(const uint8_t*)w[k]->data,w[k]->rows,w[k]->cols);
            cd[k]=b;sc[k]=b+cbk;b+=cbk+(size_t)w[k]->rows*xf_groups(w[k]->cols)*sizeof(float);
        }
        return (VktExpertSrc){cd[0],cd[1],cd[2],sc[0],sc[1],sc[2]};
    }
#endif
    if(ex->gate.kind==Q38_WEIGHT_INT2G32||ex->gate.kind==Q38_WEIGHT_LOWBIT16||ex->gate.kind==Q38_WEIGHT_VQ2){
        /* the low-bit forms (VKT_SRC_LB_*): codes, and per matrix its group scales (a byte
         * per 32 inputs, vq2 per 64) then its f32 row scales in one block, the copy freed by
         * q38_vk_src_done */
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down};size_t tot=0;
        const size_t per=ex->gate.kind==Q38_WEIGHT_VQ2?64:32;
        for(int k=0;k<3;k++)tot+=(size_t)w[k]->rows*((size_t)w[k]->cols/per+4);
        if(!ex->t8&&!(ex->t8=(int8_t*)malloc(tot))){fprintf(stderr,"OOM low-bit expert for the Vulkan tier\n");exit(1);}
        uint8_t *b=(uint8_t*)ex->t8;const void *bl[3];
        for(int k=0;k<3;k++){
            size_t qr=(size_t)w[k]->rows*((size_t)w[k]->cols/per);
            memcpy(b,w[k]->x2q,qr);memcpy(b+qr,w[k]->scales,(size_t)w[k]->rows*sizeof(float));
            bl[k]=b;b+=qr+(size_t)w[k]->rows*sizeof(float);
        }
        return (VktExpertSrc){ex->gate.data,ex->up.data,ex->down.data,bl[0],bl[1],bl[2]};
    }
    if(g_q38_gguf&&ex->gate.kind==Q38_WEIGHT_GGML){
        const Q38Weight *w[3]={&ex->gate,&ex->up,&ex->down}; const int64_t n=(int64_t)ex->gate.rows*ex->gate.cols;
        if(!ex->t8){
            ex->t8=(int8_t*)malloc((size_t)(3*n)); ex->t8s=(float*)malloc((size_t)(3*(n/32))*sizeof(float));
            if(!ex->t8||!ex->t8s){fprintf(stderr,"OOM GGUF expert for the Vulkan tier\n");exit(1);}
        }
        for(int k=0;k<3;k++){
            int t=w[k]->gq_type; const uint8_t *rows=(const uint8_t*)w[k]->data; uint8_t *plain=NULL;
            if(gq_r16_base(t)>=0){   /* the device reads the file's rows */
                const int ft=gq_r16_base(t);
                plain=(uint8_t*)malloc((size_t)(w[k]->rows*gq_row_bytes(ft,w[k]->cols)));
                if(!plain){fprintf(stderr,"OOM GGUF expert for the Vulkan tier\n");exit(1);}
                gq_r16_unpack(t,plain,rows,w[k]->rows,w[k]->cols); rows=plain; t=ft;
            }
            gq_rows_i8(t,rows,w[k]->rows,w[k]->cols,1.f,ex->t8+k*n,ex->t8s+k*(n/32));
            free(plain);
        }
        return (VktExpertSrc){ex->t8,ex->t8+n,ex->t8+2*n,ex->t8s,ex->t8s+n/32,ex->t8s+2*(n/32)};
    }
    VktExpertSrc s={ex->gate.data,ex->up.data,ex->down.data,ex->gate.scales,ex->up.scales,ex->down.scales};
    return s;
}
static void q38_vk_src_done(Slot *ex) { free(ex->t8); free(ex->t8s); ex->t8=NULL; ex->t8s=NULL; }
/* vkt_note for an expert the CPU computed: GGUF converts only one the tier takes now */
static void q38_vk_note(int layer,int eid,Slot *ex) {
    if(g_q38_gguf&&!vkt_wants(layer,eid))return;
    VktExpertSrc src=q38_vk_src(ex); vkt_note(layer,eid,&src); q38_vk_src_done(ex);
}
/* Q38_ACT_STATS=<file>: calibration statistics of the routed experts' inputs, for a
 * data-aware quantizer: per layer and expert, the rows seen and the sum of squares of
 * every gate/up input channel (hidden wide) and every down input channel (the SwiGLU
 * output, inter wide), as float64. Collected wherever the CPU computes a routed
 * expert: the prefill's grouped loop and the decode rows (a teacher-forced PPL=1 run
 * prefills only its prompt, then scores token by token). Experts a device tier runs
 * are not seen. Added to the file at exit so that several runs add up. */
static double *g_q38_act; static int64_t *g_q38_act_n; static int g_q38_act_dims[4]; static char g_q38_act_path[4096];
static void q38_act_add(int layer,int e,const float *xin,const float *hid,int n) {
    const int L=g_q38_act_dims[0],E=g_q38_act_dims[1],H=g_q38_act_dims[2],I=g_q38_act_dims[3];
    if(!g_q38_act||layer<0||layer>=L||e<0||e>=E)return;
    double *a=g_q38_act+((int64_t)layer*E+e)*(H+I);
    for(int r=0;r<n;r++){
        const float *x=xin+(int64_t)r*H,*h=hid+(int64_t)r*I;
        for(int i=0;i<H;i++)a[i]+=(double)x[i]*x[i];
        for(int j=0;j<I;j++)a[H+j]+=(double)h[j]*h[j];
    }
    g_q38_act_n[(int64_t)layer*E+e]+=n;
}
static void q38_act_write(void) {
    const int64_t cells=(int64_t)g_q38_act_dims[0]*g_q38_act_dims[1],width=g_q38_act_dims[2]+g_q38_act_dims[3];
    FILE *f=fopen(g_q38_act_path,"rb");
    if(f){   /* an earlier run's statistics of the same geometry: add them */
        int dims[4]; double *a=(double*)malloc((size_t)(cells*width)*sizeof(double)); int64_t *n=(int64_t*)malloc((size_t)cells*sizeof(int64_t));
        char magic[8];
        if(a&&n&&fread(magic,8,1,f)==1&&!memcmp(magic,"Q38ACT1\0",8)&&fread(dims,sizeof dims,1,f)==1&&!memcmp(dims,g_q38_act_dims,sizeof dims)&&
           fread(n,sizeof(int64_t),(size_t)cells,f)==(size_t)cells&&fread(a,sizeof(double),(size_t)(cells*width),f)==(size_t)(cells*width)){
            for(int64_t i=0;i<cells;i++)g_q38_act_n[i]+=n[i];
            for(int64_t i=0;i<cells*width;i++)g_q38_act[i]+=a[i];
        } else fprintf(stderr,"[act] %s: not statistics of this model, overwritten\n",g_q38_act_path);
        free(a);free(n);fclose(f);
    }
    f=fopen(g_q38_act_path,"wb");
    if(!f){perror(g_q38_act_path);return;}
    int ok=fwrite("Q38ACT1\0",8,1,f)==1&&fwrite(g_q38_act_dims,sizeof g_q38_act_dims,1,f)==1&&
           fwrite(g_q38_act_n,sizeof(int64_t),(size_t)cells,f)==(size_t)cells&&
           fwrite(g_q38_act,sizeof(double),(size_t)(cells*width),f)==(size_t)(cells*width);
    if(fclose(f)||!ok)fprintf(stderr,"[act] %s: write failed\n",g_q38_act_path);
    else{ int64_t rows=0; for(int64_t i=0;i<cells;i++)rows+=g_q38_act_n[i];
          fprintf(stderr,"[act] %s: %lld expert rows in total\n",g_q38_act_path,(long long)rows); }
}
static void q38_act_init(Model *m) {
    const char *p=getenv("Q38_ACT_STATS");
    if(!p||!*p||m->c.experts<1)return;
    snprintf(g_q38_act_path,sizeof g_q38_act_path,"%s",p);
    g_q38_act_dims[0]=m->c.layers;g_q38_act_dims[1]=m->c.experts;g_q38_act_dims[2]=m->c.hidden;g_q38_act_dims[3]=m->c.inter;
    const int64_t cells=(int64_t)m->c.layers*m->c.experts;
    g_q38_act=(double*)calloc((size_t)(cells*(m->c.hidden+m->c.inter)),sizeof(double));
    g_q38_act_n=(int64_t*)calloc((size_t)cells,sizeof(int64_t));
    if(!g_q38_act||!g_q38_act_n){fprintf(stderr,"Q38_ACT_STATS: out of memory\n");exit(1);}
    atexit(q38_act_write);
    fprintf(stderr,"[act] collecting the routed experts' input statistics into %s\n",p);
}

/* Q38_ACT_COV=<file>: per layer the second moment sum_t x x^T of the routed experts'
 * input (the hidden row the router and every expert of the layer read), H x H float64,
 * for the error-compensating quantizer (tools/convert_qwen38_experts_int4.py --cov).
 * Once per token and layer, in decode rows and prefill chunks alike; added to the file
 * at exit, like Q38_ACT_STATS. The file: "Q38COV1\0", int32 layers and hidden, int64
 * tokens per layer, then each layer's full symmetric matrix. */
static double *g_q38_cov; static int64_t *g_q38_cov_n; static int g_q38_cov_dims[2]; static char g_q38_cov_path[4096];
static void q38_cov_add(int layer,const float *x,int n) {
    const int L=g_q38_cov_dims[0],H=g_q38_cov_dims[1];
    if(!g_q38_cov||layer<0||layer>=L||n<1)return;
    double *A=g_q38_cov+(int64_t)layer*H*H;
    double *xd=(double*)malloc((size_t)n*H*sizeof(double));
    if(!xd){fprintf(stderr,"Q38_ACT_COV: out of memory\n");exit(1);}
    for(int64_t i=0;i<(int64_t)n*H;i++)xd[i]=x[i];
    /* the upper triangle, row i from column i: rows are independent */
    #pragma omp parallel for schedule(dynamic,16)
    for(int i=0;i<H;i++){
        double *a=A+(int64_t)i*H;
        for(int r=0;r<n;r++){
            const double *v=xd+(int64_t)r*H;const double vi=v[i];
            for(int j=i;j<H;j++)a[j]+=vi*v[j];
        }
    }
    free(xd);
    g_q38_cov_n[layer]+=n;
}
static void q38_cov_write(void) {
    const int L=g_q38_cov_dims[0],H=g_q38_cov_dims[1];const int64_t per=(int64_t)H*H;
    for(int l=0;l<L;l++){double *A=g_q38_cov+l*per;for(int i=0;i<H;i++)for(int j=0;j<i;j++)A[(int64_t)i*H+j]=A[(int64_t)j*H+i];}
    FILE *f=fopen(g_q38_cov_path,"rb");
    if(f){   /* an earlier run's matrices of the same geometry: add them, one layer at a time */
        char magic[8];int dims[2];int64_t *n=(int64_t*)malloc((size_t)L*sizeof(int64_t));double *a=(double*)malloc((size_t)per*sizeof(double));
        int ok=a&&n&&fread(magic,8,1,f)==1&&!memcmp(magic,"Q38COV1\0",8)&&fread(dims,sizeof dims,1,f)==1&&
               !memcmp(dims,g_q38_cov_dims,sizeof dims)&&fread(n,sizeof(int64_t),(size_t)L,f)==(size_t)L;
        for(int l=0;ok&&l<L;l++){
            ok=fread(a,sizeof(double),(size_t)per,f)==(size_t)per;
            if(ok)for(int64_t i=0;i<per;i++)g_q38_cov[l*per+i]+=a[i];
        }
        if(ok)for(int l=0;l<L;l++)g_q38_cov_n[l]+=n[l];
        else fprintf(stderr,"[cov] %s: not matrices of this model, overwritten\n",g_q38_cov_path);
        free(a);free(n);fclose(f);
    }
    f=fopen(g_q38_cov_path,"wb");
    if(!f){perror(g_q38_cov_path);return;}
    int ok=fwrite("Q38COV1\0",8,1,f)==1&&fwrite(g_q38_cov_dims,sizeof g_q38_cov_dims,1,f)==1&&
           fwrite(g_q38_cov_n,sizeof(int64_t),(size_t)L,f)==(size_t)L&&
           fwrite(g_q38_cov,sizeof(double),(size_t)(L*per),f)==(size_t)(L*per);
    if(fclose(f)||!ok)fprintf(stderr,"[cov] %s: write failed\n",g_q38_cov_path);
    else fprintf(stderr,"[cov] %s: %lld tokens in layer 0\n",g_q38_cov_path,(long long)g_q38_cov_n[0]);
}
static void q38_cov_init(Model *m) {
    const char *p=getenv("Q38_ACT_COV");
    if(!p||!*p||m->c.experts<1)return;
    snprintf(g_q38_cov_path,sizeof g_q38_cov_path,"%s",p);
    g_q38_cov_dims[0]=m->c.layers;g_q38_cov_dims[1]=m->c.hidden;
    g_q38_cov=(double*)calloc((size_t)m->c.layers*m->c.hidden*m->c.hidden,sizeof(double));
    g_q38_cov_n=(int64_t*)calloc((size_t)m->c.layers,sizeof(int64_t));
    if(!g_q38_cov||!g_q38_cov_n){fprintf(stderr,"Q38_ACT_COV: out of memory\n");exit(1);}
    atexit(q38_cov_write);
    fprintf(stderr,"[cov] collecting the routed experts' input second moments into %s\n",p);
}

/* Q38_ACT_DUMP=<dir>: every token's routed-expert input with its route, one file per
 * layer, for the quantizer that fits each expert to the rows it really receives
 * (tools/convert_qwen38_experts_int4.py --dump). <dir>/layer-NNN.bin: "Q38DMP1\0",
 * int32 hidden and top-k, then per token K int32 expert ids in rank order, their K f32
 * gates (the weights of the reduction) and the H f32 inputs. Runs append, so the
 * calibration blocks add up. Prefill chunks and decode rows alike. */
static FILE **g_q38_dump; static int g_q38_dump_layers;
static void q38_dump_add(int layer,const float *x,const int *idx,const float *gates,int K,int H) {
    if(!g_q38_dump||layer<0||layer>=g_q38_dump_layers||!g_q38_dump[layer])return;
    FILE *f=g_q38_dump[layer];int32_t ids[Q38_MAX_TOPK];
    for(int k=0;k<K;k++)ids[k]=idx[k];
    if(fwrite(ids,sizeof(int32_t),(size_t)K,f)!=(size_t)K||fwrite(gates,sizeof(float),(size_t)K,f)!=(size_t)K||
       fwrite(x,sizeof(float),(size_t)H,f)!=(size_t)H){perror("Q38_ACT_DUMP");exit(1);}
}
static void q38_dump_close(void) {
    for(int l=0;l<g_q38_dump_layers;l++)if(g_q38_dump[l]&&fclose(g_q38_dump[l]))perror("Q38_ACT_DUMP");
    fprintf(stderr,"[dump] %d layer files closed\n",g_q38_dump_layers);
}
static void q38_dump_init(Model *m) {
    const char *dir=getenv("Q38_ACT_DUMP");
    if(!dir||!*dir||m->c.experts<1)return;
    const int L=m->c.layers;const int32_t dims[2]={m->c.hidden,m->c.topk};
    int dlo=0,dhi=L-1;const char *dl=getenv("Q38_ACT_DUMP_LAYERS");   /* "a-b": only those layers' files */
    if(dl&&*dl&&sscanf(dl,"%d-%d",&dlo,&dhi)!=2){fprintf(stderr,"Q38_ACT_DUMP_LAYERS must be a-b\n");exit(1);}
    g_q38_dump=(FILE**)calloc((size_t)L,sizeof(FILE*));
    if(!g_q38_dump){fprintf(stderr,"Q38_ACT_DUMP: out of memory\n");exit(1);}
    for(int l=0;l<L;l++){
        char path[4200];snprintf(path,sizeof path,"%s/layer-%03d.bin",dir,l);
        FILE *probe=fopen(path,"rb");char head[16];
        int fresh=!probe;
        if(probe){   /* an earlier run's file: the same geometry, or refuse */
            if(fread(head,1,16,probe)!=16||memcmp(head,"Q38DMP1\0",8)||memcmp(head+8,dims,8)){
                fprintf(stderr,"Q38_ACT_DUMP: %s holds another model's rows\n",path);exit(1);
            }
            fclose(probe);
        }
        if(l<dlo||l>dhi)continue;   /* Q38_ACT_DUMP_LAYERS: these layers only */
        if(!(g_q38_dump[l]=fopen(path,"ab"))){perror(path);exit(1);}
        if(fresh&&(fwrite("Q38DMP1\0",8,1,g_q38_dump[l])!=1||fwrite(dims,sizeof dims,1,g_q38_dump[l])!=1)){perror(path);exit(1);}
    }
    g_q38_dump_layers=L;
    atexit(q38_dump_close);
    fprintf(stderr,"[dump] the routed experts' inputs and routes of %d layers into %s\n",L,dir);
}

static void q38_expert_row(Model *m,int layer,int eid,const float *xs,float *eg,float *eu,float *eh,float *eo) {
    Cfg *c=&m->c;int H=c->hidden,I=c->inter;
    Slot *ex=q38_expert_get(m,layer,eid);double started=now_s();
    q38_weight_matmul(eg,xs,&ex->gate,1,H,I);q38_weight_matmul(eu,xs,&ex->up,1,H,I);
    for(int j=0;j<I;j++)eh[j]=q38_silu(eg[j])*eu[j];
    if(g_q38_act)q38_act_add(layer,eid,xs,eh,1);
    q38_weight_matmul(eo,eh,&ex->down,1,I,H);
    q38_tm_add(m,Q38_TM_ROUTED_EXPERT,started);
}

/* ---- Q38_EXPERT_MASK=<file>: routing restricted to a per-layer allow-list (default off) ----
 * Before the softmax the router gives every expert outside its layer's list -inf and the
 * top-k never picks one, so the top-k comes from the allowed experts and the gates are
 * normalised as without the mask (over the top-k's sum with norm_topk_prob). The shared
 * expert is untouched. With the CUDA tier up a GGUF's warm start plans the allowed experts
 * only (qt_plan_allow, heat order kept) and a line says how many are resident; when all
 * are, no routed expert misses VRAM. The exit report counts routes outside the mask (0)
 * and the tier's misses.
 * The CUDA chain routes on the card through the same table (qwen38_cuda_chain.h, a -1e30
 * bias before the softmax); the Vulkan chain's in-frame route stays off under a mask.
 * File (text; '#' starts a comment; blank lines ignored), one line per masked layer:
 *     <layer> <expert> <expert> ...
 * A layer without a line, and the MTP head's layer, keeps all of its experts. A listed
 * layer needs at least num_experts_per_tok distinct ids, each listed once.
 * tools/q38_expert_mask.py builds one from the .coli_usage history.
 * Two soft variants (default off; both may be set, then FROM_RANK picks and TAU replaces):
 *   Q38_EXPERT_MASK_FROM_RANK=r (1..top-k): ranks 0..r-1 come from every expert as without
 *     the mask (they may miss VRAM), ranks r.. from the allowed experts not yet picked;
 *   Q38_EXPERT_MASK_TAU=t (0<t<1): the normal top-k, then every pick outside the mask whose
 *     gate (as the model normalises it) is below t gives its slot to the best allowed expert
 *     not yet picked; a pick at or above t stays and may miss.
 * Soft gates: the model's softmax over the ORIGINAL logits (no -inf), then the model's own
 * normalisation over the k experts finally picked (norm_topk_prob: their sum; else the
 * softmax over every expert), so the gates of a soft route sum to 1 as the model's do.
 * Under a soft variant the CUDA chain routes on the host (its device route knows the hard
 * mask only). The counters (exit report, per-request [mask] line) say how many routed picks
 * of masked layers fell outside the mask and how many TAU replaced. */
static uint8_t *g_q38_mask;                    /* layers x experts, 1 = allowed; NULL = off */
static int g_q38_mask_layers,g_q38_mask_experts;
static unsigned long long g_q38_mask_outside;  /* picks outside the list: hard mask, rt_router_pick's NaN fallback only */
static unsigned long long g_q38_mask_routed,g_q38_mask_replaced;   /* picks in masked layers; TAU's replacements */
static int g_q38_mask_from;     /* 0 hard mask; FROM_RANK r: ranks >= r restricted; topk: TAU alone (no rank restricted) */
static double g_q38_mask_tau;   /* 0 off */
/* the layer's allow row, NULL when the layer routes over every expert */
static const uint8_t *q38_mask_row(int layer) {
    if(!g_q38_mask||layer<0||layer>=g_q38_mask_layers)return NULL;
    return g_q38_mask+(size_t)layer*g_q38_mask_experts;
}
static void q38_mask_logits(const uint8_t *allow,float *logits,int E) {   /* the hard mask only */
    if(allow&&!g_q38_mask_from)for(int e=0;e<E;e++)if(!allow[e])logits[e]=-INFINITY;
}
/* The router's top-k of p (the softmax's exp terms, `all` their sum): strict >, the lower id
 * on a tie, rt_router_pick's fallback; ranks >= g_q38_mask_from skip experts outside allow
 * (allow NULL: none skipped, the plain top-k), then TAU's replacements and the counters.
 * val[z] = p[idx[z]]. */
static void q38_mask_pick(const uint8_t *allow,const float *p,int E,int K,int layer,int norm_topk,double all,
                          int *idx,float *val) {
    for(int z=0;z<K;z++){
        int best=-1;float bv=-1.f;
        for(int e=0;e<E;e++){
            int used=allow&&z>=g_q38_mask_from&&!allow[e];
            for(int j=0;j<z;j++)if(idx[j]==e){used=1;break;}
            if(!used&&p[e]>bv){bv=p[e];best=e;}
        }
        idx[z]=rt_router_pick(best,z,E,layer);val[z]=p[idx[z]];
    }
    if(!allow)return;
    unsigned long long out=0,rep=0;
    if(g_q38_mask_tau>0){
        double den=all;   /* the gates as the model normalises the original top-k */
        if(norm_topk){den=0;for(int z=0;z<K;z++)den+=val[z];}
        for(int z=0;z<K;z++){
            if(allow[idx[z]]||!(val[z]<g_q38_mask_tau*den))continue;
            int best=-1;float bv=-1.f;
            for(int e=0;e<E;e++){
                int used=!allow[e];
                for(int j=0;j<K;j++)if(idx[j]==e){used=1;break;}
                if(!used&&p[e]>bv){bv=p[e];best=e;}
            }
            if(best<0)continue;   /* every allowed expert already picked: the pick stays */
            idx[z]=best;val[z]=p[best];rep++;
        }
    }
    for(int z=0;z<K;z++)out+=!allow[idx[z]];
    __atomic_fetch_add(&g_q38_mask_routed,(unsigned long long)K,__ATOMIC_RELAXED);
    if(out)__atomic_fetch_add(&g_q38_mask_outside,out,__ATOMIC_RELAXED);
    if(rep)__atomic_fetch_add(&g_q38_mask_replaced,rep,__ATOMIC_RELAXED);
}
/* routed picks of masked layers, outside the mask, replaced by TAU (the per-request line) */
static void q38_mask_snap(unsigned long long s[3]) {
    s[0]=__atomic_load_n(&g_q38_mask_routed,__ATOMIC_RELAXED);
    s[1]=__atomic_load_n(&g_q38_mask_outside,__ATOMIC_RELAXED);
    s[2]=__atomic_load_n(&g_q38_mask_replaced,__ATOMIC_RELAXED);
}
/* Reads Q38_EXPERT_MASK (unset: off). Returns 0 on a bad file (the engine stops). */
static int q38_mask_load(const Cfg *c) {
    free(g_q38_mask);g_q38_mask=NULL;g_q38_mask_outside=0;qt_plan_allow(NULL);
    g_q38_mask_routed=g_q38_mask_replaced=0;g_q38_mask_from=0;g_q38_mask_tau=0;
    const char *path=getenv("Q38_EXPERT_MASK");
    const char *rs=getenv("Q38_EXPERT_MASK_FROM_RANK"),*ts=getenv("Q38_EXPERT_MASK_TAU");
    if(rs&&!*rs)rs=NULL;
    if(ts&&!*ts)ts=NULL;
    if(!path||!*path){
        if(rs||ts)fprintf(stderr,"[mask] Q38_EXPERT_MASK_FROM_RANK / _TAU ignored: no Q38_EXPERT_MASK\n");
        return 1;
    }
    if(rs){
        char *end;long r=strtol(rs,&end,10);
        if(*end||r<1||r>c->topk){fprintf(stderr,"[mask] Q38_EXPERT_MASK_FROM_RANK=%s refused (1..%d)\n",rs,c->topk);return 0;}
        g_q38_mask_from=(int)r;
    }
    if(ts){
        char *end;double t=strtod(ts,&end);
        if(*end||!(t>0&&t<1)){fprintf(stderr,"[mask] Q38_EXPERT_MASK_TAU=%s refused (0 < t < 1)\n",ts);return 0;}
        g_q38_mask_tau=t;
        if(!g_q38_mask_from)g_q38_mask_from=c->topk;   /* TAU alone: the normal top-k first */
    }
    int L=c->layers,E=c->experts,ok=1,listed=0,lineno=0;
    FILE *f=fopen(path,"r");
    if(!f){fprintf(stderr,"[mask] Q38_EXPERT_MASK: cannot open %s\n",path);return 0;}
    uint8_t *mask=(uint8_t*)calloc((size_t)L*E,1),*seen=(uint8_t*)calloc((size_t)L,1);
    static char line[1<<16];
    while(ok&&mask&&seen&&fgets(line,sizeof line,f)){
        lineno++;
        char *hash=strchr(line,'#');if(hash)*hash=0;
        char *p=line,*end;long v=strtol(p,&end,10);
        if(end==p){   /* blank, or not a layer number */
            while(*p==' '||*p=='\t'||*p=='\r'||*p=='\n')p++;
            if(*p){fprintf(stderr,"[mask] %s:%d: a line starts with its layer number\n",path,lineno);ok=0;break;}
            continue;
        }
        if(v<0||v>=L||seen[v]){fprintf(stderr,"[mask] %s:%d: layer %ld out of range or listed twice\n",path,lineno,v);ok=0;break;}
        int layer=(int)v,n=0;seen[layer]=1;listed++;
        for(p=end;;p=end){
            v=strtol(p,&end,10);
            if(end==p)break;
            if(v<0||v>=E||mask[(size_t)layer*E+v]){fprintf(stderr,"[mask] %s:%d: expert %ld out of range or listed twice\n",path,lineno,v);ok=0;break;}
            mask[(size_t)layer*E+v]=1;n++;
        }
        while(ok&&*p){if(*p!=' '&&*p!='\t'&&*p!='\r'&&*p!='\n'){fprintf(stderr,"[mask] %s:%d: not a number: %s",path,lineno,p);ok=0;}p++;}
        if(ok&&n<c->topk){fprintf(stderr,"[mask] %s:%d: layer %d allows %d experts, fewer than the top-%d\n",path,lineno,layer,n,c->topk);ok=0;}
    }
    fclose(f);
    if(!mask||!seen)ok=0;
    if(!ok){fprintf(stderr,"[mask] Q38_EXPERT_MASK=%s refused\n",path);free(mask);free(seen);return 0;}
    long long allowed=0;int lo=E,hi=0;
    for(int l=0;l<L;l++){
        int n=0;
        if(!seen[l])memset(mask+(size_t)l*E,1,(size_t)E);
        for(int e=0;e<E;e++)n+=mask[(size_t)l*E+e];
        allowed+=n;if(seen[l]){if(n<lo)lo=n;if(n>hi)hi=n;}
    }
    free(seen);
    g_q38_mask=mask;g_q38_mask_layers=L;g_q38_mask_experts=E;
    qt_plan_allow(mask);
    fprintf(stderr,"[mask] Q38_EXPERT_MASK=%s: %d of %d layers masked (%d-%d of %d experts allowed), %lld routed experts allowed in all\n",
            path,listed,L,listed?lo:E,listed?hi:E,E,allowed);
    if(g_q38_mask_from)fprintf(stderr,"[mask] soft: ranks 0-%d over every expert%s, TAU %s (picks outside the mask may miss VRAM; the routes on the host)\n",
                               g_q38_mask_from-1,g_q38_mask_from<c->topk?", the rest allowed only":"",ts?ts:"off");
    /* saved, a masked run's picks would teach the history (the masks' and the placer's source) its own mask */
    if(!getenv("USAGE_SAVE")){setenv("USAGE_SAVE","0",1);fprintf(stderr,"[mask] the routing history stays as it was (USAGE_SAVE=1 saves it)\n");}
    return 1;
}
/* ---- Q38_ROUTE_TAU=t: residency-aware routing on the CUDA tier (default off; NOT exact) ----
 * After the model's normal top-k, a pick the tier does not hold in VRAM at that moment whose
 * gate (as the model normalises it) is below t gives its slot to the best expert the tier does
 * hold that is not picked yet; a pick at or above t stays, misses, and earns the heat that
 * promotes it. It is Q38_EXPERT_MASK_TAU's rule (q38_mask_pick) with "allowed" = "resident
 * now" (qt_resident_row, one lock a row), so there is no mask file and nothing goes stale.
 * It changes WHICH experts compute a token: the output is not the model's, and because
 * residency depends on what ran before and on upload timing, two runs of one prompt can
 * differ; judge it with a teacher-forced NLL comparison, not text. Refused together with
 * Q38_EXPERT_MASK; the CUDA chain routes on the host under it (its device route knows no
 * residency rule). The routing history is not saved under it (USAGE_SAVE=1 saves it): a
 * replaced pick would teach the history its own residents. */
static double g_q38_route_tau;   /* 0 off */
/* Reads Q38_ROUTE_TAU after q38_mask_load (unset, empty or 0: off). 0 = refused (the engine stops). */
static int q38_route_tau_load(const Cfg *c) {
    g_q38_route_tau=0;
    const char *ts=getenv("Q38_ROUTE_TAU");
    if(!ts||!*ts)return 1;
    char *end;double t=strtod(ts,&end);
    if(*end||!(t>=0&&t<1)){fprintf(stderr,"[route-tau] Q38_ROUTE_TAU=%s refused (0 <= t < 1; 0 = off)\n",ts);return 0;}
    if(!(t>0))return 1;
    if(g_q38_mask){fprintf(stderr,"[route-tau] Q38_ROUTE_TAU refused together with Q38_EXPERT_MASK\n");return 0;}
    g_q38_route_tau=t;g_q38_mask_from=c->topk;g_q38_mask_tau=t;   /* q38_mask_pick: the normal top-k, then TAU against the resident row */
    g_q38_mask_routed=g_q38_mask_outside=g_q38_mask_replaced=0;
    fprintf(stderr,"[route-tau] Q38_ROUTE_TAU=%s: NOT EXACT: a routed pick VRAM does not hold with gate below %s goes to the best resident "
                   "expert not picked (the CUDA tier's layers only); the output depends on residency\n",ts,ts);
    if(!getenv("USAGE_SAVE")){setenv("USAGE_SAVE","0",1);fprintf(stderr,"[route-tau] the routing history stays as it was (USAGE_SAVE=1 saves it)\n");}
    return 1;
}
/* The layer's resident row as q38_mask_pick's allow (res: E bytes of scratch); NULL when the
 * switch is off or the tier does not hold this layer (the MTP head's, no tier). */
static const uint8_t *q38_route_tau_row(int layer,uint8_t *res) {
    return g_q38_route_tau>0&&qt_resident_row(layer,res)?res:NULL;
}
/* ---- Q38_ROUTE_BIAS=b, Q38_ROUTE_BIAS_FILE=f: a decode route bias toward the card (default off; NOT exact) ----
 * Cache-aware routing: a SELECTION-only bias per layer and expert, +b for an expert on the card
 * and -f for one neither on the card nor in RAM, added to the router's softmax probability for
 * the top-k only; the gates are the model's own scores of the experts finally picked
 * (norm_topk_prob: over their sum). DECODE only (a verify's rows too): a prompt routes exactly.
 * No expert is ever forbidden, unlike Q38_EXPERT_MASK. A flat bias flips many picks, so b is
 * small and measured (teacher-forced NLL), not guessed.
 * In the frame (the CUDA chain's routed experts on the card) the device's top-k reads a bias
 * table (cc_route's pick-only bias, has_bias 1, a row a layer, from the chain's residency: on
 * the card +b, in the host pool 0, neither -f); on the host's step b applies to the tier's
 * resident row (qt_resident_row) and f is not used. Refused together with Q38_EXPERT_MASK and
 * Q38_ROUTE_TAU. The routing history is not saved under it (USAGE_SAVE=1 saves it); the prefix
 * store's identity carries b and f. */
static double g_q38_route_bias;        /* 0 off */
static double g_q38_route_bias_file;   /* 0 off */
static unsigned long long g_q38_rb_routed,g_q38_rb_moved;   /* host picks under the bias; those it moved onto the card */
/* Reads Q38_ROUTE_BIAS(_FILE) after q38_mask_load and q38_route_tau_load (unset, empty or 0: off). 0 = refused. */
static int q38_route_bias_load(const Cfg *c) {
    (void)c;
    g_q38_route_bias=g_q38_route_bias_file=0;g_q38_rb_routed=g_q38_rb_moved=0;
    const char *names[2]={"Q38_ROUTE_BIAS","Q38_ROUTE_BIAS_FILE"};double v[2]={0,0};
    const char *vals[2]={getenv("Q38_ROUTE_BIAS"),getenv("Q38_ROUTE_BIAS_FILE")};
    for(int k=0;k<2;k++){
        const char *s=vals[k];
        if(!s||!*s)continue;
        char *end;v[k]=strtod(s,&end);
        if(*end||!(v[k]>=0&&v[k]<1)){fprintf(stderr,"[route-bias] %s=%s refused (0 <= value < 1; 0 = off)\n",names[k],s);return 0;}
    }
    if(!(v[0]>0)&&!(v[1]>0))return 1;
    if(g_q38_mask||g_q38_route_tau>0){fprintf(stderr,"[route-bias] Q38_ROUTE_BIAS(_FILE) refused together with Q38_EXPERT_MASK or Q38_ROUTE_TAU\n");return 0;}
    g_q38_route_bias=v[0];g_q38_route_bias_file=v[1];
    fprintf(stderr,"[route-bias] NOT EXACT, decode only: +%g on the router's probability of every expert on the card, -%g on those neither on "
                   "the card nor in RAM (the frame's), for the pick only (the gates the model's); the output depends on residency\n",v[0],v[1]);
    if(!getenv("USAGE_SAVE")){setenv("USAGE_SAVE","0",1);fprintf(stderr,"[route-bias] the routing history stays as it was (USAGE_SAVE=1 saves it)\n");}
    return 1;
}
static int g_q38_rb_decode;   /* the forward running is a decode step or a verify (q38_forward sets it): the bias applies */
/* The tier's resident row for the host's pick (res: E bytes), NULL when off, in a prompt's
 * forward, or the layer is not the tier's. */
static const uint8_t *q38_route_bias_row(int layer,uint8_t *res) {
    return g_q38_route_bias>0&&g_q38_rb_decode&&qt_resident_row(layer,res)?res:NULL;
}
/* The top-k of p (the softmax's exp terms, `all` their sum) with g_q38_route_bias added to the
 * probability of the experts res holds, for the pick only: the plain top-k's order and fallback
 * over the biased scores, val[z] = p[idx[z]] (the model's own term). */
static void q38_bias_pick(const uint8_t *res,const float *p,int E,int K,int layer,double all,int *idx,float *val) {
    float q[Q38_MAX_EXPERTS];
    const float add=(float)(g_q38_route_bias*all);
    for(int e=0;e<E;e++)q[e]=res[e]?p[e]+add:p[e];   /* a NaN stays NaN: the pick skips it as before */
    q38_mask_pick(NULL,q,E,K,layer,0,all,idx,val);
    int plain[Q38_MAX_TOPK];float pv[Q38_MAX_TOPK];unsigned long long moved=0;
    q38_mask_pick(NULL,p,E,K,layer,0,all,plain,pv);
    for(int z=0;z<K;z++){
        val[z]=p[idx[z]];
        int was=0;for(int j=0;j<K;j++)if(plain[j]==idx[z]){was=1;break;}
        moved+=!was;
    }
    __atomic_fetch_add(&g_q38_rb_routed,(unsigned long long)K,__ATOMIC_RELAXED);
    if(moved)__atomic_fetch_add(&g_q38_rb_moved,moved,__ATOMIC_RELAXED);
}
/* After the tier's start (a GGUF's warm start): how many allowed experts it holds. */
static void q38_mask_tier_report(const Cfg *c) {
    if(!g_q38_mask||!qt_ready())return;
    long long allowed=0,resident=0;
    for(int l=0;l<c->layers;l++)for(int e=0;e<c->experts;e++)
        if(g_q38_mask[(size_t)l*c->experts+e]){allowed++;resident+=qt_is_resident(l,e);}
    fprintf(stderr,"[mask] VRAM: %lld of %lld allowed experts resident at start: %s\n",resident,allowed,
            resident==allowed?(g_q38_mask_from?"all of them, only the soft variant's picks outside the mask can miss":
                                               "all of them, no routed expert can miss"):
            "the rest reach VRAM at their first route while the tier's budget lasts (none outside the mask is planned)");
}
/* At exit: routes outside the list (0 with the hard mask), TAU's replacements, the tier's misses. */
static void q38_mask_report(void) {
    if(g_q38_route_bias>0&&g_q38_rb_routed)   /* Q38_ROUTE_BIAS: the host's picks it moved onto the card */
        fprintf(stderr,"[route-bias] the host's step: %llu of %llu routed picks moved onto the card (%.2f %%)\n",
                g_q38_rb_moved,g_q38_rb_routed,100.0*g_q38_rb_moved/g_q38_rb_routed);
    if(!g_q38_mask&&!(g_q38_route_tau>0))return;
    QtCounters q;int on=qt_counters(&q);
    char tier[96]="(no VRAM tier)";
    if(on)snprintf(tier,sizeof tier,"VRAM tier hits %llu, misses %llu",(unsigned long long)q.hits,(unsigned long long)q.miss);
    fprintf(stderr,"%s: %llu of %llu routed (%.2f %%), replaced %llu; %s\n",
            g_q38_mask?"[mask] routes outside the mask":"[route-tau] routes VRAM did not hold, kept (gate >= t)",g_q38_mask_outside,
            g_q38_mask_routed,g_q38_mask_routed?100.0*g_q38_mask_outside/g_q38_mask_routed:0.0,g_q38_mask_replaced,tier);
}

/* ---- the router's top-k -------------------------------------------------------
 * Every MoE path routes a row the same way: the softmax terms of the router's row, the top-k
 * by strict > (the lower id on a tie, no NaN picked: the -1 floor), rt_router_pick's fallback
 * for ranks left without a candidate, and the gates over the top-k's sum (norm_topk) or all.
 * Q38_ROUTE_PAR=1 (default off) picks the top-k in one pass over the experts instead of K
 * passes with a "used" scan, and routes a block of Q38_ROUTE_PAR_MIN (16) rows or more in one
 * parallel region. Both are exact: the same ranks, values and gates, and the route trace
 * (rt_route) still sees the rows in order, after the block is routed. */
static int g_q38_route_par=-1,g_q38_route_par_min=16;
static int q38_route_par_on(void) {   /* read once, on the main thread (outside any region) */
    if(g_q38_route_par<0){
        g_q38_route_par=q38_env_bool("Q38_ROUTE_PAR",0);
        const char *v=getenv("Q38_ROUTE_PAR_MIN");
        if(v&&*v){
            char *end=NULL;long n=strtol(v,&end,10);
            if(!end||*end||n<1||n>65536){fprintf(stderr,"Q38_ROUTE_PAR_MIN must be 1 to 65536\n");exit(1);}
            g_q38_route_par_min=(int)n;
        }
    }
    return g_q38_route_par;
}
/* the K-pass's ranks and values: the candidates kept in (p descending, index ascending)
 * order, the first K of them, then the fallback. An equal p never moves an earlier index
 * down (strict >), and !(v > -1) skips NaN as the K-pass's floor does. */
static void q38_topk_onepass(const float *p,int E,int K,int layer,int *idx,float *val) {
    int n=0;
    for(int e=0;e<E;e++){
        float v=p[e];
        if(!(v>-1.f)||(n==K&&!(v>val[K-1])))continue;
        int z=n<K?n++:K-1;
        for(;z>0&&v>val[z-1];z--){val[z]=val[z-1];idx[z]=idx[z-1];}
        val[z]=v;idx[z]=e;
    }
    for(int z=n;z<K;z++){idx[z]=rt_router_pick(-1,z,E,layer);val[z]=p[idx[z]];}
}
/* lg: the router's raw row, turned into its softmax terms in place; idx, gates: K each.
 * Reads nothing shared (rt_router_pick only sets a warn-once flag), so rows may run in
 * parallel. */
/* the rows q38_route_probs takes for a layer: allow (the return) is Q38_EXPERT_MASK's, else
 * Q38_ROUTE_TAU's resident row; *rb is Q38_ROUTE_BIAS's resident row when neither is set. res: E
 * bytes, read once a call. Both NULL: the plain top-k. */
static const uint8_t *q38_route_allow(int layer,uint8_t *res,const uint8_t **rb) {
    const uint8_t *allow=q38_mask_row(layer);
    if(!allow)allow=q38_route_tau_row(layer,res);
    *rb=allow?NULL:q38_route_bias_row(layer,res);
    return allow;
}
static void q38_route_probs(float *lg,int E,int K,int layer,int norm_topk,int onepass,const uint8_t *allow,const uint8_t *rb,
                            int *idx,float *gates) {
    q38_mask_logits(allow,lg,E);   /* allow: q38_route_allow's row, NULL for the plain top-k */
    float mx=lg[0];for(int e=1;e<E;e++)if(lg[e]>mx)mx=lg[e];
    double all=0;for(int e=0;e<E;e++){lg[e]=expf(lg[e]-mx);all+=lg[e];}
    float val[Q38_MAX_TOPK];
    if(rb)q38_bias_pick(rb,lg,E,K,layer,all,idx,val);
    else if(allow)q38_mask_pick(allow,lg,E,K,layer,norm_topk,all,idx,val);
    else if(onepass)q38_topk_onepass(lg,E,K,layer,idx,val);
    else for(int z=0;z<K;z++){
        int best=-1;float bv=-1.f;
        for(int e=0;e<E;e++){int used=0;for(int j=0;j<z;j++)if(idx[j]==e)used=1;if(!used&&lg[e]>bv){bv=lg[e];best=e;}}
        idx[z]=rt_router_pick(best,z,E,layer);val[z]=lg[idx[z]];
    }
    double top=0;for(int z=0;z<K;z++)top+=val[z];double den=norm_topk?top:all;
    for(int z=0;z<K;z++)gates[z]=(float)(val[z]/den);
}

/* ---- decode rows grouped by expert --------------------------------------------
 * The decode loop below runs every routed expert of every row on its own: three
 * parallel regions per expert and row, about 90 a layer for an MTP verify of 3 rows,
 * each a few hundred rows of work. Here the rows are routed first, the distinct
 * experts loaded as one batch, and one parallel region runs gate+up over (expert, row
 * block) items for all the rows each expert received, the hidden rows, then down.
 * Every output row comes from the per-row kernel q38_weight_matmul calls for that
 * matrix (q38_matmul_int4g64, x2_matmul, xl_matmul, matmul_fp8 without FMA, matmul_mxfp4: a row's bits do not depend on how
 * many activation rows share the call), and each row's sum is added in rank order as
 * the decode loop adds it, so the output is the decode loop's to the bit.
 * Q38_MOE_GROUPED=0 keeps the decode loop. */
enum { Q38_ROWS_NONE = 0, Q38_ROWS_F32 = 1, Q38_ROWS_X2 = 2, Q38_ROWS_GQ = 3 };
/* decode rows, MTP verifies and a prompt's chunks up to this many rows. The per-expert
 * paths (q38_moe_decode_ex, q38_moe_prefill) open three parallel regions per distinct
 * expert, a few rows each: a 32-row chunk of ISTA's Qwen3.8 spent a third of its threads'
 * time waiting at their barriers. Here a layer is two regions for all its experts. */
#define Q38_GROUPED_ROWS 256
/* a hybrid layer's host share of a prompt chunk on the CUDA chain (idx_in: the device routed it,
 * dev_in: the assignments the card computes): the misses grouped by expert over the whole chunk,
 * each read once a chunk (in waves of the RAM cache), not once a group of Q38_GROUPED_ROWS */
#define Q38_HOSTED_ROWS 8192
/* how a routed expert's matrix takes its input here: f32 (int4-g64, MXFP4), int8 per 32
 * (int2-g32, int2-g16, int3-g16), a GGUF block type's integer form (gq_act), or not
 * at all (GQ_EXACT=1's float path among them) */
static int q38_rows_kind(const Q38Weight *w) {
    if(!w->data||w->q4||w->q8||w->gpu||w->act2)return Q38_ROWS_NONE;
    if(w->kind==Q38_WEIGHT_INT4G64&&w->r16)return Q38_ROWS_GQ;   /* xf16 rows take gq_act */
    if(w->kind==Q38_WEIGHT_INT4G64&&w->scales)return Q38_ROWS_F32;
    if(w->kind==Q38_WEIGHT_MXFP4&&w->x2q)return Q38_ROWS_F32;   /* quant.h matmul_mxfp4_rows */
#ifdef COLI_FP8_NOFMA_LANES
    if(w->kind==Q38_WEIGHT_FP8&&w->scales)return Q38_ROWS_F32;   /* quant.h matmul_fp8_nofma_part */
#endif
    if((w->kind==Q38_WEIGHT_LOWBIT16||(w->kind==Q38_WEIGHT_VQ2&&w->vqb))&&w->r16)return Q38_ROWS_GQ;   /* xl16 / vq2r16 rows take gq_act */
    if((w->kind==Q38_WEIGHT_INT2G32||w->kind==Q38_WEIGHT_LOWBIT16)&&w->scales&&w->x2q)return Q38_ROWS_X2;
    if(w->kind==Q38_WEIGHT_VQ2&&w->scales&&w->x2q&&w->vqb)return Q38_ROWS_X2;
    if(w->kind==Q38_WEIGHT_VQ1&&w->scales&&w->x2q&&w->vq1b)return Q38_ROWS_X2;
    if(w->kind==Q38_WEIGHT_GGML&&gq_int_ok(w->gq_type,w->cols)&&gq_row_bytes(w->gq_type,w->cols)>0)return Q38_ROWS_GQ;
    return Q38_ROWS_NONE;
}
/* A layer of native FP8 experts on a build without FMA: q38_rows has their kernel there, quant.h's
 * FP8 rows in lanes. Only with the parallel batch reads and the release's layout (the scale bank,
 * gate/up adjacent), else the grouped path would run them a row at a time. With FMA (AVX2 and
 * the others) they keep the per-expert paths. */
static int q38_layer_fp8_rows(Model *m,int layer) {
#ifdef COLI_FP8_NOFMA_LANES
    st_tensor *w[3];
    return m->expert_parallel_reads&&!q38_layer_int4(m,layer)&&!g_q38_gguf&&
           q38_prepare_expert_scale_bank(m,layer)&&q38_native_fp8_expert_tensors(m,layer,0,w);
#else
    (void)m;(void)layer;return 0;
#endif
}
/* rows [r0,r1) of w (O x I) for n activation rows: y[a*ys + o]; xr[a] the f32 rows,
 * xq/dx the int8-per-32 ones ([n][I], [n][I/32]), ga the GGUF types' (n rows) */
static void q38_rows(float *y,int ys,const Q38Weight *w,int I,int r0,int r1,
                     const float *const *xr,const int8_t *xq,const float *dx,const gq_act *ga,int n) {
    if(w->kind==Q38_WEIGHT_MXFP4){matmul_mxfp4_rows(y,ys,(const uint8_t*)w->data,w->x2q,I,r0,r1,xr,n);return;}
#ifdef COLI_FP8_NOFMA_LANES
    if(w->kind==Q38_WEIGHT_FP8){matmul_fp8_nofma_part(y,ys,(const uint8_t*)w->data,w->scales,I,r0,r1,xr,n);return;}
#endif
#ifdef XF16_ON
    if(w->kind==Q38_WEIGHT_INT4G64&&w->r16){q38_xf16_rows(y,ys,w,ga,r0,r1,n);return;}   /* whole groups, as below */
#endif
#ifdef XL16_ON
    if(w->kind==Q38_WEIGHT_LOWBIT16&&w->r16){   /* whole groups: the callers' blocks start and end on 16 */
        const size_t gb=xl16_group_bytes(w->lbits,I);
        for(int o=r0;o<r1;o+=16)xl16_rows(y+o,ys,(const uint8_t*)w->data+(size_t)(o/16)*gb,ga->q,ga->d,ga->s,I,n,w->lbits);
        return;
    }
#endif
#ifdef VQ2R16_ON
    if(w->kind==Q38_WEIGHT_VQ2&&w->r16){
        const size_t gb=vq2r16_group_bytes(I);
        for(int o=r0;o<r1;o+=16)vq2r16_rows(y+o,ys,w->vqb,(const uint8_t*)w->data+(size_t)(o/16)*gb,ga->q,ga->d,ga->s,I,n);
        return;
    }
#endif
    if(w->kind==Q38_WEIGHT_GGML){   /* gq_matmul_act's rows */
        const int64_t rb=gq_row_bytes(w->gq_type,I);
#ifdef GQ_R16_ON
        if(gq_r16_base(w->gq_type)>=0){   /* whole groups: the callers' blocks start and end on 16 */
            for(int o=r0;o<r1;o+=16)gq_r16_rows(w->gq_type,y+o,ys,(const uint8_t*)w->data+(int64_t)o*rb,ga,I);
            return;
        }
#endif
        int o=r0;
#ifdef GQ_TILE16_BIAS
        if(n>=GQ_TILE16_MIN_S&&gq_tile16_ok(w->gq_type,I)){   /* a prompt's rows: 16 file rows unpacked once (gq_tile16_pack) */
            static __thread uint8_t *tile;static __thread int8_t *w8;static __thread float *sw;static __thread int cap;
            if(cap<I){
                free(tile);free(w8);free(sw);
                tile=(uint8_t*)malloc(gq_tile16_bytes(I));w8=(int8_t*)malloc((size_t)I);sw=(float*)malloc((size_t)(I/16)*2*sizeof(float));
                if(!tile||!w8||!sw){fprintf(stderr,"OOM prompt tile\n");exit(1);}
                cap=I;
            }
            for(;o+16<=r1;o+=16){
                gq_tile16_pack(tile,(const uint8_t*)w->data+(int64_t)o*rb,rb,w->gq_type,I,w8,sw,sw+I/16);
                gq_tile16_rows(y+o,ys,tile,ga,I);
            }
        }
#endif
        if(gq_f8_ok(w->gq_type,I))   /* the file's rows by eight (ggml_quants.h gq_rows_f8) */
            for(;o+8<=r1;o+=8)gq_rows_f8(y+o,ys,ga,(const uint8_t*)w->data+(int64_t)o*rb,rb,w->gq_type,I,8);
        for(;o<r1;o++)gq_row_all(y+o,ys,ga,(const uint8_t*)w->data+(int64_t)o*rb,w->gq_type,I);
        return;
    }
    if(w->kind==Q38_WEIGHT_INT4G64){
        const int64_t rb=q38_int4_row_bytes(I),groups=q38_int4_groups(I);const int body=I/XF_BLOCK*XF_BLOCK;
        for(int o=r0;o<r1;o++){
            const uint8_t *wr=(const uint8_t*)w->data+(int64_t)o*rb;const float *sc=w->scales+(int64_t)o*groups;
            /* the body for every row at once (the nibbles widened once, each row's bits xf_dot_f32's) */
            if(body)xf_dot_f32_rows(y+o,ys,wr,sc,xr,body,n);
            else for(int a=0;a<n;a++)y[(int64_t)a*ys+o]=0.f;
            if(body<I)for(int a=0;a<n;a++){
                const float *xs=xr[a];
                float tail=0.f;
                for(int i=body;i<I;i++)tail+=(float)((int)((wr[i>>1]>>((i&1)*4))&15)-8)*xs[i];
                y[(int64_t)a*ys+o]=coli_fmaf(tail,sc[groups-1],y[(int64_t)a*ys+o]);
            }
        }
        return;
    }
    const int ng=I/32;
    if(w->kind==Q38_WEIGHT_VQ1){
        const size_t cb=vq1_code_bytes(I),qb=vq1_scale_bytes(I);
        for(int o=r0;o<r1;o++)
            for(int a0=0;a0<n;a0+=X2_MAX_ROWS){
                const int k=n-a0<X2_MAX_ROWS?n-a0:X2_MAX_ROWS;
                vq1_dot(y+(int64_t)a0*ys+o,ys,w->vq1b,(const uint8_t*)w->data+(size_t)o*cb,w->x2q+(size_t)o*qb,
                        w->scales[o],xq+(size_t)a0*I,dx+(size_t)a0*ng,I,k);
            }
        return;
    }
    if(w->kind==Q38_WEIGHT_VQ2){
        const size_t cb=vq2_code_bytes(I),qb=vq2_scale_bytes(I);
        for(int o=r0;o<r1;o++)
            for(int a0=0;a0<n;a0+=X2_MAX_ROWS){
                const int k=n-a0<X2_MAX_ROWS?n-a0:X2_MAX_ROWS;
                vq2_dot(y+(int64_t)a0*ys+o,ys,w->vqb,(const uint8_t*)w->data+(size_t)o*cb,w->x2q+(size_t)o*qb,
                        w->scales[o],xq+(size_t)a0*I,dx+(size_t)a0*ng,I,k);
            }
        return;
    }
    const int lb=w->kind==Q38_WEIGHT_LOWBIT16;
    const size_t cb=lb?xl_code_bytes(w->lbits,I):x2_code_bytes(I),qb=lb?xl_scale_bytes(I):(size_t)ng;
    for(int o=r0;o<r1;o++)
        for(int a0=0;a0<n;a0+=X2_MAX_ROWS){
            const int k=n-a0<X2_MAX_ROWS?n-a0:X2_MAX_ROWS;
            const uint8_t *code=(const uint8_t*)w->data+(size_t)o*cb,*q=w->x2q+(size_t)o*qb;
            if(lb)xl_dot(y+(int64_t)a0*ys+o,ys,code,q,w->scales[o],w->lbits,xq+(size_t)a0*I,dx+(size_t)a0*ng,I,k);
            else  x2_dot(y+(int64_t)a0*ys+o,ys,code,q,w->scales[o],xq+(size_t)a0*I,dx+(size_t)a0*ng,I,k);
        }
}
/* idx_in, gates_in (S*K each, rank order) and dev_in (S*K flags): the routes a CUDA chain
 * made on its device and the slots it computes there (cuda_chain's hybrid layer): out gets
 * the rest, routed_only, with no router, no history and no tier group here. NULL: the
 * routes from logits_in or the router. */
typedef struct Q38GroupedScratch {
    int S_cap, np_cap, E_cap, H_cap, I_cap, SI_cap;
    float *logits, *gates, *sg, *su, *sh, *shared, *sgate;
    float *eg, *eu, *ehf, *eo, *dxt, *dxg, *ehdx;
    int8_t *xqt, *xg, *ehq;
    int *idx, *pos, *uniq, *cnt, *start, *who, *pos_row;
    const float **xr, **hr;
    Slot **slot;
    uint8_t *ondev;
    gq_act gx, gin, gh;
} Q38GroupedScratch;

static void q38_grouped_scratch_free(Q38GroupedScratch *gs) {
    if (!gs) return;
    gq_act_free(&gs->gx); gq_act_free(&gs->gin); gq_act_free(&gs->gh);
    free(gs->logits); free(gs->gates); free(gs->sg); free(gs->su); free(gs->sh); free(gs->shared); free(gs->sgate);
    free(gs->eg); free(gs->eu); free(gs->ehf); free(gs->eo); free(gs->dxt); free(gs->dxg); free(gs->ehdx);
    free(gs->xqt); free(gs->xg); free(gs->ehq);
    free(gs->idx); free(gs->pos); free(gs->uniq); free(gs->cnt); free(gs->start); free(gs->who); free(gs->pos_row);
    free((void *)gs->xr); free((void *)gs->hr); free(gs->slot); free(gs->ondev);
    free(gs);
}

static Q38GroupedScratch *q38_grouped_scratch_get(Model *m, int S, int np, int E, int H, int I, int SI) {
    Q38GroupedScratch *gs = m->grp_scr;
    if (!gs) {
        gs = (Q38GroupedScratch *)calloc(1, sizeof(*gs));
        if (!gs) { fprintf(stderr, "OOM grouped MoE\n"); exit(1); }
        m->grp_scr = gs;
    }
    if (S > gs->S_cap || E > gs->E_cap || H > gs->H_cap || SI > gs->SI_cap || np > gs->np_cap || I > gs->I_cap) {
        int nS = S > gs->S_cap ? S : gs->S_cap;
        int nnp = np > gs->np_cap ? np : gs->np_cap;
        int nE = E > gs->E_cap ? E : gs->E_cap;
        int nH = H > gs->H_cap ? H : gs->H_cap;
        int nI = I > gs->I_cap ? I : gs->I_cap;
        int nSI = SI > gs->SI_cap ? SI : gs->SI_cap;
        #define Q38_GS_REALLOC(ptr, bytes) do { void *p_ = realloc((ptr), (size_t)(bytes) > 0 ? (size_t)(bytes) : 1); if (!p_) { fprintf(stderr, "OOM grouped MoE\n"); exit(1); } (ptr) = p_; } while (0)
        Q38_GS_REALLOC(gs->logits, (int64_t)nS * nE * sizeof(float));
        Q38_GS_REALLOC(gs->gates, (int64_t)nnp * sizeof(float));
        Q38_GS_REALLOC(gs->sg, (int64_t)nS * nSI * sizeof(float));
        Q38_GS_REALLOC(gs->su, (int64_t)nS * nSI * sizeof(float));
        Q38_GS_REALLOC(gs->sh, (int64_t)nS * nSI * sizeof(float));
        Q38_GS_REALLOC(gs->shared, (int64_t)nS * nH * sizeof(float));
        Q38_GS_REALLOC(gs->sgate, (int64_t)nS * sizeof(float));
        Q38_GS_REALLOC(gs->eg, (int64_t)nnp * nI * sizeof(float));
        Q38_GS_REALLOC(gs->eu, (int64_t)nnp * nI * sizeof(float));
        Q38_GS_REALLOC(gs->ehf, (int64_t)nnp * nI * sizeof(float));
        Q38_GS_REALLOC(gs->eo, (int64_t)nnp * nH * sizeof(float));
        Q38_GS_REALLOC(gs->dxt, (int64_t)nS * ((nH + 31) / 32) * sizeof(float));
        Q38_GS_REALLOC(gs->dxg, (int64_t)nnp * ((nH + 31) / 32) * sizeof(float));
        Q38_GS_REALLOC(gs->ehdx, (int64_t)nnp * ((nI + 31) / 32) * sizeof(float));
        Q38_GS_REALLOC(gs->xqt, (size_t)nS * nH);
        Q38_GS_REALLOC(gs->xg, (size_t)nnp * nH);
        Q38_GS_REALLOC(gs->ehq, (size_t)nnp * nI);
        Q38_GS_REALLOC(gs->idx, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->pos, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->uniq, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->cnt, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->start, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->who, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->pos_row, (size_t)nnp * sizeof(int));
        Q38_GS_REALLOC(gs->xr, (size_t)nnp * sizeof(float *));
        Q38_GS_REALLOC(gs->hr, (size_t)nnp * sizeof(float *));
        Q38_GS_REALLOC(gs->slot, (size_t)nnp * sizeof(Slot *));
        Q38_GS_REALLOC(gs->ondev, (size_t)nnp);
        #undef Q38_GS_REALLOC
        gs->S_cap = nS; gs->np_cap = nnp; gs->E_cap = nE; gs->H_cap = nH; gs->I_cap = nI; gs->SI_cap = nSI;
    }
    memset(gs->cnt, 0, (size_t)np * sizeof(int));
    memset(gs->ondev, 0, (size_t)np);
    return gs;
}

#ifdef Q38_METAL
/* Q38_METAL_DECODE=1 (off by default: on an M2 Max a layer's round trip to the GPU cost what the
 * CPU's products took, 75 against 67 ms a forward, so decode was no faster): a wave of q38_moe_decode_grouped's
 * experts on the GPU in one command buffer. Expert j of the wave (slot[j]) has the assignments
 * at positions start[j] .. start[j] + cnt[j] - 1; position p reads row who[p] / K of x and its
 * result goes to eo + p * H. 0: not computed (the CPU computes the wave). */
static int q38_metal_decode_on(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_DECODE");v=e&&e[0]=='1';}
    return v;
}
static int q38_metal_moe_wave(Slot **slot,int n,const int *start,const int *cnt,const int *who,int K,
                              const float *x,int H,int I,float *eo) {
#ifdef _OPENMP
    if(omp_in_parallel())return 0;
#endif
    if(!q38_metal_decode_on()||!q38m_ready()||n<1)return 0;
    size_t total=0;
    for(int j=0;j<n;j++){size_t end=(size_t)start[j]+cnt[j];if(end>total)total=end;}
    Q38mExpert ex[256];
    if(n>256)return 0;
    float *X=q38m_moe_x(total,H);
    if(!X)return 0;
    for(int j=0;j<n;j++){
        const Slot *sl=slot[j];const Q38Weight *w[3]={&sl->gate,&sl->up,&sl->down};
        const int os[3]={I,I,H},is[3]={H,H,I};
        for(int k=0;k<3;k++){
            if(w[k]->kind!=Q38_WEIGHT_GGML||!w[k]->data||w[k]->rows!=os[k]||w[k]->cols!=is[k]||
               gq_r16_base(w[k]->gq_type)>=0||!q38m_type_ok(w[k]->gq_type,is[k]))return 0;
            ex[j].w[k]=w[k]->data;ex[j].type[k]=w[k]->gq_type;ex[j].rb[k]=(size_t)gq_row_bytes(w[k]->gq_type,is[k]);
        }
        ex[j].first=start[j];ex[j].count=cnt[j];
        for(int a=0;a<cnt[j];a++)
            memcpy(X+(int64_t)(start[j]+a)*H,x+(int64_t)(who[start[j]+a]/K)*H,(size_t)H*sizeof(float));
    }
    return q38m_moe_run(ex,n,H,I,eo);
}
#endif

static int q38_moe_decode_grouped(Model *m,Layer *l,int layer,const float *x,int S,float *out,
                                  const float *logits_in,int routed_only,int row0,
                                  const int *idx_in,const float *gates_in,const uint8_t *dev_in) {
    static int on=-1;
    if(on<0){const char *e=getenv("Q38_MOE_GROUPED");on=!(e&&e[0]=='0');}
    Cfg *c=&m->c;const int H=c->hidden,E=c->experts,K=c->topk,I=c->inter,SI=c->shared_inter;
    if(!on||S<1||S>(idx_in?Q38_HOSTED_ROWS:Q38_GROUPED_ROWS)||!(q38_layer_int4(m,layer)||g_q38_gguf||q38_layer_fp8_rows(m,layer))||H%32||I%32)return 0;
    /* the device tiers take experts per row; the statistics hooks keep the loop's order. The
     * CUDA tier: a decode row's residents go to the device (qt_issue) and the rest are
     * grouped here, as without it; more rows keep the loop. */
    int cuda=qt_ready()&&layer<c->layers;
    if((vkt_ready()&&layer<vkt_layers()&&vkt_takes(S))||(cuda&&S>1&&!idx_in))return 0;
    if(g_q38_act||g_q38_dump||g_q38_cov)return 0;
    const int np=S*K;
    Q38GroupedScratch *gs=q38_grouped_scratch_get(m,S,np,E,H,I,SI);
    float *logits=gs->logits,*gates=gs->gates,*sg=gs->sg,*su=gs->su,*sh=gs->sh,*shared=gs->shared,*sgate=gs->sgate;
    float *eg=gs->eg,*eu=gs->eu,*ehf=gs->ehf,*eo=gs->eo,*dxt=gs->dxt,*dxg=gs->dxg,*ehdx=gs->ehdx;
    int8_t *xqt=gs->xqt,*xg=gs->xg,*ehq=gs->ehq;
    gq_act *gin=&gs->gin,*gh=&gs->gh;   /* the GGUF kinds' inputs, grouped order (reused across forwards) */
    int gin_done=0,gh_done=0;
    int *idx=gs->idx,*pos=gs->pos,*uniq=gs->uniq,*cnt=gs->cnt,*start=gs->start,*who=gs->who,*pos_row=gs->pos_row;
    const float **xr=gs->xr,**hr=gs->hr;
    Slot **slot=gs->slot;
    uint8_t *ondev=gs->ondev;
    /* route every row, in the decode loop's order and with its side effects */
    if(idx_in){memcpy(idx,idx_in,(size_t)np*sizeof(int));memcpy(gates,gates_in,(size_t)np*sizeof(float));}
    else if(logits_in)memcpy(logits,logits_in,(size_t)S*E*sizeof(float));
    else q38_dense_matmul(m,logits,x,&l->router,S,H,E);
    if(!idx_in){
        const int onepass=q38_route_par_on(),par=onepass&&S>=g_q38_route_par_min;
        uint8_t resident[Q38_MAX_EXPERTS];
        const uint8_t *rb,*allow=q38_route_allow(layer,resident,&rb);
        #pragma omp parallel for schedule(static) if(par)
        for(int s=0;s<S;s++)
            q38_route_probs(logits+(int64_t)s*E,E,K,layer,c->norm_topk,onepass,allow,rb,idx+(int64_t)s*K,gates+(int64_t)s*K);
        for(int s=0;s<S;s++)rt_route(layer,row0+s,idx+(int64_t)s*K,gates+(int64_t)s*K,K);
    }
    /* the CUDA tier's residents of the row run on the device from here on (qt_take adds them
     * after the CPU's, as the loop does); the rest are this function's */
    double tier_started=now_s();
    uint32_t qmask=cuda&&!idx_in?qt_issue(layer,idx,K,x):0;
    if(cuda&&!idx_in)q38_tm_add(m,Q38_TM_TIER_IO,tier_started);
    for(int i=0;i<np;i++)ondev[i]=idx_in?dev_in[i]:(uint8_t)((qmask>>i)&1u);
    /* the distinct experts in first-seen order and each one's assignments, grouped */
    int nu=0,nc=0;   /* nc: the assignments computed here */
    for(int i=0;i<np;i++){
        if(ondev[i]){pos[i]=-1;continue;}
        int j=0;for(;j<nu;j++)if(uniq[j]==idx[i])break;
        if(j==nu)uniq[nu++]=idx[i];
        cnt[j]++;nc++;
    }
    for(int j=0,p=0;j<nu;j++){start[j]=p;p+=cnt[j];cnt[j]=0;}
    for(int i=0;i<np;i++){
        if(ondev[i])continue;
        int j=0;while(uniq[j]!=idx[i])j++;
        int p=start[j]+cnt[j]++;pos[i]=p;who[p]=i;
    }
    q38_prefetch_experts(m,layer,uniq,nu);
    /* the shared expert, all rows at once (each row's bits as one at a time) */
    double started=now_s();
    if(!routed_only){
        q38_weight_matmul(sg,x,&l->sh_g,S,H,SI);q38_weight_matmul(su,x,&l->sh_u,S,H,SI);
        for(int64_t j=0;j<(int64_t)S*SI;j++)sh[j]=q38_silu(sg[j])*su[j];
        q38_weight_matmul(shared,sh,&l->sh_d,S,SI,H);
        for(int s=0;s<S;s++){
            const float *xs=x+(int64_t)s*H;float g=0.f;
            for(int d=0;d<H;d++)g+=xs[d]*l->sh_gate[d];
            sgate[s]=q38_sigmoid(g);
        }
        q38_tm_add(m,Q38_TM_SHARED_EXPERT,started);
    }
    started=now_s();
    /* the distinct experts in waves of at most the RAM cache's slots, each wave loaded (its
     * misses read from the disk) and computed before the next recycles its slots: a cache
     * smaller than a step's distinct experts still serves the rows. One wave when they fit. */
    const int wcap=m->cache[layer].cap<1?1:m->cache[layer].cap;
    int kin=Q38_ROWS_NONE,kdn=Q38_ROWS_NONE,loaded=0,x2_done=0;
    for(int j0=0;j0<nu;j0+=wcap){
    const int nw=nu-j0<wcap?nu-j0:wcap,j1=j0+nw,pa=start[j0],pb=start[j1-1]+cnt[j1-1];
    loaded=nw>=2?q38_expert_get_batch(m,layer,uniq+j0,nw,slot+j0):0;
    if(nw==1){slot[j0]=q38_expert_get(m,layer,uniq[j0]);loaded=1;}
    kin=kdn=Q38_ROWS_NONE;
#ifdef Q38_METAL
    if(loaded&&!cuda&&q38_metal_moe_wave(slot+j0,nw,start+j0,cnt+j0,who,K,x,H,I,eo)){
        kin=kdn=Q38_ROWS_GQ;   /* for the line below: the rows were grouped */
        continue;
    }
#endif
    if(loaded){
        kin=q38_rows_kind(&slot[j0]->gate);kdn=q38_rows_kind(&slot[j0]->down);
        for(int j=j0;j<j1;j++)
            if(q38_rows_kind(&slot[j]->gate)!=kin||q38_rows_kind(&slot[j]->up)!=kin||q38_rows_kind(&slot[j]->down)!=kdn)kin=Q38_ROWS_NONE;
    }
    if(!loaded||kin==Q38_ROWS_NONE||kdn==Q38_ROWS_NONE){
        /* no batch of slots (or a kind without a row kernel here): each expert used as
         * soon as it is loaded, as the decode loop does */
        for(int i=0;i<np;i++){
            int p=pos[i];Slot *ex=NULL;
            if(p<pa||p>=pb)continue;   /* the device's, or another wave's */
            if(loaded){for(int j=j0;j<j1;j++)if(uniq[j]==idx[i])ex=slot[j];}
            else ex=q38_expert_get(m,layer,idx[i]);
            const float *xs=x+(int64_t)(i/K)*H;float *g=eg+(int64_t)p*I,*u=eu+(int64_t)p*I,*h=ehf+(int64_t)p*I;
            q38_weight_matmul(g,xs,&ex->gate,1,H,I);q38_weight_matmul(u,xs,&ex->up,1,H,I);
            for(int j=0;j<I;j++)h[j]=q38_silu(g[j])*u[j];
            q38_weight_matmul(eo+(int64_t)p*H,h,&ex->down,1,I,H);
        }
    } else {
        /* the inputs: f32 row pointers, or int8 per 32 once per row, gathered per assignment */
        for(int p=pa;p<pb;p++){xr[p]=x+(int64_t)(who[p]/K)*H;hr[p]=ehf+(int64_t)p*I;}
        if(kin==Q38_ROWS_GQ&&!gin_done){   /* at the first wave, for every assignment: gq_matmul's quantization, once per row, then each assignment its row's copy */
            gin_done=1;
            for(int p=0;p<nc;p++)pos_row[p]=who[p]/K;
            if(gq_act_set(&gs->gx,x,S,H)||gq_act_gather(gin,&gs->gx,pos_row,nc)){fprintf(stderr,"OOM grouped MoE\n");exit(1);}
        }
        if(kdn==Q38_ROWS_GQ&&!gh_done){
            gh_done=1;
            if((int64_t)np*I>gh->cap){
                free(gh->q);free(gh->d);free(gh->s);free(gh->l4);
                gh->cap=(int64_t)np*I;
                gh->q=(int8_t*)malloc((size_t)gh->cap);
                gh->d=falloc((int64_t)gh->cap/32+1);
                gh->s=(int32_t*)malloc((size_t)(gh->cap/16+1)*sizeof(int32_t));
                gh->l4=(int32_t*)malloc((size_t)(gh->cap/4+1)*sizeof(int32_t));
                if(!gh->q||!gh->d||!gh->s||!gh->l4){gh->cap=0;fprintf(stderr,"OOM grouped MoE\n");exit(1);}
            }
            gh->S=nc;gh->I=I;
        }
        if(kin==Q38_ROWS_X2&&!x2_done){
            x2_done=1;
            for(int s=0;s<S;s++)x2_quant_act(x+(int64_t)s*H,H,xqt+(int64_t)s*H,dxt+(int64_t)s*(H/32));
            for(int p=0;p<nc;p++){
                int s=who[p]/K;
                memcpy(xg+(int64_t)p*H,xqt+(int64_t)s*H,(size_t)H);
                memcpy(dxg+(int64_t)p*(H/32),dxt+(int64_t)s*(H/32),(size_t)(H/32)*sizeof(float));
            }
        }
        int T=1;
#ifdef _OPENMP
        T=omp_get_max_threads();
#endif
        /* (expert, row block) items: enough for every thread, blocks of 8 rows or more */
        int cF=(4*T+nw-1)/nw;if(cF>I/8)cF=I/8;if(cF<1)cF=1;
        int cH=(4*T+nw-1)/nw;if(cH>H/8)cH=H/8;if(cH<1)cH=1;
        int rF=(I+cF-1)/cF,rH=(H+cH-1)/cH;
        if(I%16==0&&rF%16)rF+=16-rF%16;   /* whole groups of 16 rows (GQ_*_R16) */
        if(H%16==0&&rH%16)rH+=16-rH%16;
        cF=(I+rF-1)/rF;cH=(H+rH-1)/rH;
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic,1)
            for(int it=0;it<nw*cF;it++){
                const int j=j0+it/cF,r0=(it%cF)*rF,r1=r0+rF<I?r0+rF:I,p0=start[j],n=cnt[j];
                const gq_act ga={gin->q+(int64_t)p0*H,gin->d+(int64_t)p0*(H/32),gin->s+(int64_t)p0*(H/16),n,H,0,
                                 gin->l4?gin->l4+(int64_t)p0*(H/4):NULL};
                q38_rows(eg+(int64_t)p0*I,I,&slot[j]->gate,H,r0,r1,xr+p0,xg+(int64_t)p0*H,dxg+(int64_t)p0*(H/32),&ga,n);
                q38_rows(eu+(int64_t)p0*I,I,&slot[j]->up,H,r0,r1,xr+p0,xg+(int64_t)p0*H,dxg+(int64_t)p0*(H/32),&ga,n);
            }
            #pragma omp for schedule(static)
            for(int p=pa;p<pb;p++){
                const float *g=eg+(int64_t)p*I,*u=eu+(int64_t)p*I;float *h=ehf+(int64_t)p*I;
                for(int j=0;j<I;j++)h[j]=q38_silu(g[j])*u[j];
                if(kdn==Q38_ROWS_X2)x2_quant_act(h,I,ehq+(int64_t)p*I,ehdx+(int64_t)p*(I/32));
                if(kdn==Q38_ROWS_GQ){
                    gq_quant_act(h,I,gh->q+(int64_t)p*I,gh->d+(int64_t)p*(I/32),gh->s+(int64_t)p*(I/16));
                    gq_lane_sums(gh->q+(int64_t)p*I,I,gh->l4+(int64_t)p*(I/4));
                }
            }
            #pragma omp for schedule(dynamic,1)
            for(int it=0;it<nw*cH;it++){
                const int j=j0+it/cH,r0=(it%cH)*rH,r1=r0+rH<H?r0+rH:H,p0=start[j],n=cnt[j];
                const gq_act ga={gh->q+(int64_t)p0*I,gh->d+(int64_t)p0*(I/32),gh->s+(int64_t)p0*(I/16),n,I,0,
                                 gh->l4?gh->l4+(int64_t)p0*(I/4):NULL};
                q38_rows(eo+(int64_t)p0*H,H,&slot[j]->down,I,r0,r1,hr+p0,ehq+(int64_t)p0*I,ehdx+(int64_t)p0*(I/32),&ga,n);
            }
        }
    }
    /* the tier promotes what the CPU computed (it copies the rows before qt_note returns;
     * the next wave may recycle this one's slots) */
    if(cuda&&loaded){double tn=now_s();for(int j=j0;j<j1;j++)q38_tier_note(layer,uniq[j],slot[j]);q38_tm_add(m,Q38_TM_TIER_IO,tn);}
    }
    q38_tm_add(m,Q38_TM_ROUTED_EXPERT,started);
    static int said;
    if(!said&&kin!=Q38_ROWS_NONE&&kdn!=Q38_ROWS_NONE&&loaded){
        said=1;
        fprintf(stderr,"[qwen38] decode rows' routed experts grouped by expert, one parallel region a layer "
                       "(Q38_MOE_GROUPED=0: one expert at a time)\n");
    }
    /* each row: its experts' outputs in rank order (the CPU's, then the device's: qt_take),
     * then the shared expert */
    for(int s=0;s<S;s++){
        float *ys=out+(int64_t)s*H;memset(ys,0,(size_t)H*sizeof(float));
        for(int z=0;z<K;z++){
            if(pos[s*K+z]<0)continue;
            const float g=gates[s*K+z];const float *e=eo+(int64_t)pos[s*K+z]*H;
            for(int d=0;d<H;d++)ys[d]+=g*e[d];
        }
        tier_started=now_s();
        int tier_took=!(cuda&&!idx_in)||qt_take(qmask,gates+(int64_t)s*K,K,ys);
        if(cuda&&!idx_in)q38_tm_add(m,Q38_TM_TIER_IO,tier_started);
        if(!tier_took){
            fprintf(stderr,"qwen38: CUDA expert collection failed at layer %d; stopping inference\n",layer);
            exit(1);
        }
        if(!routed_only)for(int d=0;d<H;d++)ys[d]+=sgate[s]*shared[(int64_t)s*H+d];
    }
    rt_trace_end();
    return 1;
}

/* logits_in: the router's raw rows (S x E) when the caller has them, else NULL and the
 * router runs here; routed_only = 1: `out` gets the routed experts' rank-order sum
 * without the shared expert (the Vulkan dense chain runs the router and the shared
 * expert on the device and adds them there). q38_moe passes NULL, 0: unchanged. */
static void q38_moe_decode_ex(Model *m,Layer *l,int layer,const float *x,int S,float *out,
                              const float *logits_in,int routed_only) {
    if(q38_moe_decode_grouped(m,l,layer,x,S,out,logits_in,routed_only,0,NULL,NULL,NULL))return;
    Cfg *c=&m->c;int H=c->hidden,E=c->experts,K=c->topk,I=c->inter,SI=c->shared_inter;
    float *logits=falloc(E),*sg=falloc(SI),*su=falloc(SI),*sh=falloc(SI),*shared=falloc(H);
    float *eg=falloc(I),*eu=falloc(I),*eh=falloc(I),*eo=falloc(H);
    int vk=vkt_ready()&&layer<vkt_layers()&&vkt_takes(S);   /* the Vulkan tier: outputs buffered per rank */
    float *ebuf=vk?falloc((int64_t)K*H):NULL;
    for(int s=0;s<S;s++){
        const float *xs=x+(int64_t)s*H;float *ys=out+(int64_t)s*H;memset(ys,0,(size_t)H*sizeof(float));
        if(g_q38_cov)q38_cov_add(layer,xs,1);
        if(logits_in)memcpy(logits,logits_in+(int64_t)s*E,(size_t)E*sizeof(float));
        else q38_dense_matmul(m,logits,xs,&l->router,1,H,E);
        int idx[Q38_MAX_TOPK];float route_gates[Q38_MAX_TOPK];
        uint8_t resident[Q38_MAX_EXPERTS];   /* Q38_ROUTE_TAU: what VRAM holds now, a row at a time */
        const uint8_t *rb,*allow=q38_route_allow(layer,resident,&rb);
        q38_route_probs(logits,E,K,layer,c->norm_topk,q38_route_par_on(),allow,rb,idx,route_gates);
        rt_route(layer,s,idx,route_gates,K); /* shared counts + post-normalization trace */
        if(g_q38_dump)q38_dump_add(layer,xs,idx,route_gates,K,H);
        /* Resident experts run on the GPU from here on (asynchronously); the
         * CPU only loads and computes the rest, in route order. The tier
         * knows the model's layers only: the MTP head's stays on the CPU. */
        int tiered=layer<c->layers;
        uint8_t taken[Q38_MAX_TOPK]={0};
        int ndev=vk?vkt_issue(layer,xs,1,K,idx,taken):0;
        for(int z=0;z<K;z++)if(taken[z])q38_ehit_mark(m,layer,idx[z]);   /* routed this turn, wherever it ran */
        double tier_started=now_s();
        uint32_t qmask=tiered?qt_issue(layer,idx,K,xs):0;
        if(tiered)q38_tm_add(m,Q38_TM_TIER_IO,tier_started);
        int cpu_idx[Q38_MAX_TOPK],cpu_rank[Q38_MAX_TOPK],cpu_n=0;
        for(int z=0;z<K;z++)if(!((qmask>>z)&1u)&&!taken[z]){cpu_idx[cpu_n]=idx[z];cpu_rank[cpu_n]=z;cpu_n++;}
        q38_prefetch_experts(m,layer,cpu_idx,cpu_n);
        double phase_started=now_s();
        float gate=0.f;
        if(!routed_only){
        q38_weight_matmul(sg,xs,&l->sh_g,1,H,SI);q38_weight_matmul(su,xs,&l->sh_u,1,H,SI);
        for(int j=0;j<SI;j++)sh[j]=q38_silu(sg[j])*su[j];q38_weight_matmul(shared,sh,&l->sh_d,1,SI,H);
        for(int d=0;d<H;d++)gate+=xs[d]*l->sh_gate[d];gate=q38_sigmoid(gate);
        q38_tm_add(m,Q38_TM_SHARED_EXPERT,phase_started);
        }
        Slot *selected[Q38_MAX_TOPK];
        int loaded_batch=q38_expert_get_batch(m,layer,cpu_idx,cpu_n,selected);
        for(int i=0;i<cpu_n;i++){
            int z=cpu_rank[i];
            Slot *ex=loaded_batch?selected[i]:q38_expert_get(m,layer,cpu_idx[i]);phase_started=now_s();
            q38_weight_matmul(eg,xs,&ex->gate,1,H,I);q38_weight_matmul(eu,xs,&ex->up,1,H,I);
            for(int j=0;j<I;j++)eh[j]=q38_silu(eg[j])*eu[j];
            if(g_q38_act)q38_act_add(layer,cpu_idx[i],xs,eh,1);
            q38_weight_matmul(eo,eh,&ex->down,1,I,H);
            if(vk){
                memcpy(ebuf+(int64_t)z*H,eo,(size_t)H*sizeof(float));
                q38_vk_note(layer,cpu_idx[i],ex);
            }
            else for(int d=0;d<H;d++)ys[d]+=route_gates[z]*eo[d];
            q38_tm_add(m,Q38_TM_ROUTED_EXPERT,phase_started);
            if(tiered){double tn=now_s();q38_tier_note(layer,cpu_idx[i],ex);q38_tm_add(m,Q38_TM_TIER_IO,tn);}
        }
        if(vk){
            /* the device's experts, then every rank in order; a batch that failed is
             * recomputed here (the tier has turned itself off) */
            const float *dev[Q38_MAX_TOPK];
            if(ndev&&!vkt_join(dev))
                for(int z=0;z<K;z++)if(taken[z]){
                    q38_expert_row(m,layer,idx[z],xs,eg,eu,eh,ebuf+(int64_t)z*H);taken[z]=0;
                }
            for(int z=0;z<K;z++){
                const float *e=taken[z]?dev[z]:ebuf+(int64_t)z*H;
                for(int d=0;d<H;d++)ys[d]+=route_gates[z]*e[d];
            }
        }
        /* GPU experts land after the CPU ones: same values, one more group in
         * the float sum (that is the only ordering difference to a CPU run). */
        tier_started=now_s();
        int tier_took=!tiered||qt_take(qmask,route_gates,K,ys);
        if(tiered)q38_tm_add(m,Q38_TM_TIER_IO,tier_started);
        if(!tier_took){
            fprintf(stderr,"qwen38: CUDA expert collection failed at layer %d; stopping inference\n",layer);
            exit(1);
        }
        if(!routed_only)for(int d=0;d<H;d++)ys[d]+=gate*shared[d];
    }
    rt_trace_end();
    free(logits);free(sg);free(su);free(sh);free(shared);free(eg);free(eu);free(eh);free(eo);free(ebuf);
}
static void q38_moe_decode(Model *m,Layer *l,int layer,const float *x,int S,float *out) {
    q38_moe_decode_ex(m,l,layer,x,S,out,NULL,0);
}

typedef struct {
    int expert;
    float gate;
} Q38RouteAssignment;

/* Pick a prefill size from a fixed workspace budget.  The number of rows is
 * deliberately bounded independently of the context length: a long prompt
 * therefore reuses the same route, expert and matmul buffers one chunk at a
 * time.  A single assignment needs input, gate/up activations and output;
 * these are the only buffers that scale with the number of routed rows. */
static int q38_moe_prefill_rows(const Cfg *c,int requested) {
    int64_t H=c->hidden,I=c->inter,E=c->experts,K=c->topk,SI=c->shared_inter;
    uint64_t per_assignment=(uint64_t)(2LL*((int64_t)H+I))*sizeof(float)+
                             sizeof(Q38RouteAssignment)+2*sizeof(int);
    uint64_t per_row=(uint64_t)E*sizeof(float)+
                     (uint64_t)(3LL*(int64_t)SI+H+1)*sizeof(float);
    uint64_t fixed=(uint64_t)E*(4*sizeof(int)+2*sizeof(Slot*));
    if(fixed<=UINT64_MAX-sizeof(int))fixed+=sizeof(int); /* group_offsets[E] */
    else fixed=UINT64_MAX;
    uint64_t assignment_row=(uint64_t)K>UINT64_MAX/per_assignment?
                            UINT64_MAX:(uint64_t)K*per_assignment;
    uint64_t total_row=per_row>UINT64_MAX-assignment_row?
                       UINT64_MAX:per_row+assignment_row;
    return q38_bounded_prefill_rows(requested,fixed,total_row);
}

/* With the Vulkan tier: n of an expert's assignments (positions pos[] in the
 * grouped order, assignment ids in assign[]) gathered, run as one batch and their
 * outputs scattered to their places in routed_out, where the reduction reads them.
 * Row for row the same arithmetic as the grouped loop below. */
static void q38_prefill_expert_rows(Model *m,Slot *expert,const float *xc,int K,const int *assign,
                                    const int *pos,int n,float *in,float *gate,float *up,float *routed_out) {
    if(n<1)return;
    Cfg *c=&m->c;int H=c->hidden,I=c->inter;
    for(int a=0;a<n;a++)memcpy(in+(int64_t)a*H,xc+(int64_t)(assign[pos[a]]/K)*H,(size_t)H*sizeof(float));
    double started=now_s();
    q38_weight_matmul(gate,in,&expert->gate,n,H,I);
    q38_weight_matmul(up,in,&expert->up,n,H,I);
    for(int a=0;a<n;a++)for(int j=0;j<I;j++)
        gate[(int64_t)a*I+j]=q38_silu(gate[(int64_t)a*I+j])*up[(int64_t)a*I+j];
    float *o=in;   /* the inputs are consumed: their rows hold the outputs, H wide each */
    q38_weight_matmul(o,gate,&expert->down,n,I,H);
    for(int a=0;a<n;a++)memcpy(routed_out+(int64_t)pos[a]*H,o+(int64_t)a*H,(size_t)H*sizeof(float));
    q38_tm_add(m,Q38_TM_ROUTED_EXPERT,started);
}

/* Prefill MoE: route a bounded row chunk first, then execute each distinct
 * expert's assignments as one batched SwiGLU.  Grouping is an I/O optimization
 * only.  Expert outputs are placed back in assignment order and the final
 * weighted reduction still visits rank 0..top-k-1 for every row, preserving the
 * decode path's floating-point accumulation order. */
#ifdef Q38_METAL
/* Q38_METAL_PIPE (on): a prompt chunk's routed experts in groups, each group's misses read into the
 * cache while the GPU computes the group before (q38m_moe_begin / q38m_moe_end), where before every read
 * came first and the GPU waited for all of them (a 2062-token prompt on an M2 Max: a quarter of its 11 s
 * in those reads). The experts already cached go first (as one group when the chunk's experts fit in the
 * cache). The same slots, the same products: only the reads overlap. Q38_METAL_PIPE_GROUP: the experts
 * a group (32); the cache must hold two groups. */
static int q38_metal_pipe_on(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_PIPE");v=!(e&&e[0]=='0');}
    return v;
}
static int q38_metal_moe_pipelined(Model *m,int layer,const int *experts,int n,const int *group_offsets,
                                   const int *group_counts,const int *assignments,int K,const float *xb,
                                   int H,int I,float *routed_out) {
    static int G=0;
    if(!G){const char *e=getenv("Q38_METAL_PIPE_GROUP");G=e&&atoi(e)>0?atoi(e):32;}
    LCache *cache=&m->cache[layer];
    /* the group the GPU reads stays cached while the next is read when the cache holds both (LRU) */
    if(n<2||cache->cap<2*G)return 0;
    const int fit=n<=cache->cap;   /* then the cached experts go as one group */
    int *order=(int*)malloc(sizeof(int)*(size_t)n);
    Slot **sl=(Slot**)malloc(sizeof(Slot*)*(size_t)n);
    Q38mExpert *ex=(Q38mExpert*)calloc((size_t)n,sizeof *ex);
    size_t total=0;
    for(int j=0;j<n;j++){
        size_t end=(size_t)group_offsets[experts[j]]+group_counts[experts[j]];
        if(end>total)total=end;
    }
    float *X=order&&sl&&ex?q38m_moe_x(total,H):NULL;   /* sized once: no resize under a pending group */
    if(!X){free(order);free(sl);free(ex);return 0;}
    int nh=0;
    for(int j=0;j<n;j++)if(cache->by_expert[experts[j]]>=0)order[nh++]=experts[j];
    int nm=nh;
    for(int j=0;j<n;j++)if(cache->by_expert[experts[j]]<0)order[nm++]=experts[j];
    const int os[3]={I,I,H},is[3]={H,H,I};
    int ok=1,pending=0,prev=0,prev_end=0;
    for(int pos=0;pos<n&&ok;){
        const int end=fit&&pos==0&&nh>0?nh:(pos+G<n?pos+G:n),cnt=end-pos;
        if(cnt>=2){if(!q38_expert_get_batch(m,layer,order+pos,cnt,sl+pos))ok=0;}
        else sl[pos]=q38_expert_get(m,layer,order[pos]);
        /* the group the GPU is reading must still hold its experts (it does while the chunk's experts
         * fit in the cache, LRU taking older slots): else its results are wrong, and the caller's path
         * recomputes them all */
        for(int j=prev;ok&&j<prev_end;j++)if(sl[j]->eid!=order[j])ok=0;
        for(int j=pos;ok&&j<end;j++){
            const Q38Weight *w[3]={&sl[j]->gate,&sl[j]->up,&sl[j]->down};
            for(int k=0;k<3;k++){
                if(w[k]->kind!=Q38_WEIGHT_GGML||!w[k]->data||w[k]->rows!=os[k]||w[k]->cols!=is[k]||
                   gq_r16_base(w[k]->gq_type)>=0||!q38m_type_ok(w[k]->gq_type,is[k])){ok=0;break;}
                ex[j].w[k]=w[k]->data; ex[j].type[k]=w[k]->gq_type; ex[j].rb[k]=(size_t)gq_row_bytes(w[k]->gq_type,is[k]);
            }
            const int e=order[j],first=group_offsets[e];
            ex[j].first=first; ex[j].count=group_counts[e];
            for(int a=0;a<group_counts[e];a++)
                memcpy(X+(int64_t)(first+a)*H,xb+(int64_t)(assignments[first+a]/K)*H,(size_t)H*sizeof(float));
        }
        if(pending&&!q38m_moe_end())ok=0;
        pending=0;
        if(ok&&!q38m_moe_begin(ex+pos,cnt,H,I,routed_out))ok=0;
        pending=ok;
        prev=pos;prev_end=end;pos=end;
    }
    if(pending&&!q38m_moe_end())ok=0;
    free(order);free(sl);free(ex);
    return ok;
}

/* COLI_METAL=1: a load group of a prompt chunk's routed experts on the Apple GPU, in one
 * command buffer (gate and up, the SwiGLU, down), the slots' GGUF rows read in place. Every
 * assignment's input row is gathered into the GPU's buffer at its grouped position, as the CPU
 * loop gathers expert_input, and its result lands in routed_out at the same position. 0: the
 * group was not computed (a slot that is not GGUF rows, a type the kernels do not read, the
 * device), and the CPU loop computes it. */
static int q38_metal_moe_group(Model *m,int layer,const int *experts,int n,Slot **slots,
                               const int *group_offsets,const int *group_counts,const int *assignments,
                               int K,const float *xb,int H,int I,float *routed_out) {
    Slot *one[1];
    if(!slots){
        if(n!=1)return 0;
        one[0]=q38_expert_get(m,layer,experts[0]); slots=one;
    }
    size_t total=0;
    for(int k=0;k<n;k++){
        size_t end=(size_t)group_offsets[experts[k]]+group_counts[experts[k]];
        if(end>total)total=end;
    }
    Q38mExpert *ex=(Q38mExpert*)calloc((size_t)n,sizeof *ex);
    float *X=ex?q38m_moe_x(total,H):NULL;
    if(!X){free(ex);return 0;}
    for(int k=0;k<n;k++){
        const Slot *sl=slots[k]; const Q38Weight *w[3]={&sl->gate,&sl->up,&sl->down};
        const int os[3]={I,I,H},is[3]={H,H,I};
        for(int j=0;j<3;j++){
            if(w[j]->kind!=Q38_WEIGHT_GGML||!w[j]->data||w[j]->rows!=os[j]||w[j]->cols!=is[j]||
               gq_r16_base(w[j]->gq_type)>=0||!q38m_type_ok(w[j]->gq_type,is[j])){free(ex);return 0;}
            ex[k].w[j]=w[j]->data; ex[k].type[j]=w[j]->gq_type; ex[k].rb[j]=(size_t)gq_row_bytes(w[j]->gq_type,is[j]);
        }
        const int e=experts[k],first=group_offsets[e];
        ex[k].first=first; ex[k].count=group_counts[e];
        for(int a=0;a<group_counts[e];a++)
            memcpy(X+(int64_t)(first+a)*H,xb+(int64_t)(assignments[first+a]/K)*H,(size_t)H*sizeof(float));
    }
    int ok=q38m_moe_run(ex,n,H,I,routed_out);
    free(ex);
    return ok;
}
#endif

#ifdef Q38_METAL
/* A prompt chunk's shared expert (gate, up, SwiGLU, down) in one GPU command buffer (q38m_ffn)
 * instead of three products and the SwiGLU here between them. 0: not run, the CPU path runs. */
static int q38_metal_ffn(const Q38Weight *g,const Q38Weight *u,const Q38Weight *d,const float *x,
                         int rows,int H,int SI,float *out) {
    if(rows<q38m_min_rows()||!q38m_ready())return 0;
#ifdef _OPENMP
    if(omp_in_parallel())return 0;
#endif
    Q38mMat mg,mu,md;
    if(!q38_mmat(g,&mg)||!q38_mmat(u,&mu)||!q38_mmat(d,&md))return 0;
    return q38m_ffn(x,rows,H,SI,&mg,&mu,&md,out);
}
#endif

static void q38_moe_prefill(Model *m,Layer *l,int layer,const float *x,
                            int S,float *out,const float *logits_in,int routed_only) {
    Cfg *c=&m->c;
    int H=c->hidden,E=c->experts,K=c->topk,I=c->inter,SI=c->shared_inter;
    int rows_capacity=q38_moe_prefill_rows(c,S);
    /* the Vulkan tier streams a prompt chunk's cold experts (vk_tier.c): it takes the
     * whole chunk in one step, so each expert's rows meet in one GEMM */
    if(vkt_ready()&&layer<c->layers)rows_capacity=vkt_step_rows(S,rows_capacity);
    int64_t max_assign=(int64_t)rows_capacity*K;

    Q38RouteAssignment *routes=(Q38RouteAssignment*)malloc(
        (size_t)max_assign*sizeof(*routes));
    int *assignments=(int*)malloc((size_t)max_assign*sizeof(*assignments));
    int *assignment_positions=(int*)malloc((size_t)max_assign*sizeof(*assignment_positions));
    int *group_counts=(int*)calloc((size_t)E,sizeof(*group_counts));
    int *group_offsets=(int*)malloc((size_t)(E+1)*sizeof(*group_offsets));
    int *group_cursor=(int*)malloc((size_t)E*sizeof(*group_cursor));
    int *unique=(int*)malloc((size_t)E*sizeof(*unique));
    Slot **batch_slots=(Slot**)calloc((size_t)E,sizeof(*batch_slots));
    if(!routes||!assignments||!assignment_positions||!group_counts||
       !group_offsets||!group_cursor||!unique||!batch_slots){
        fprintf(stderr,"OOM Qwen3.8 MoE prefill metadata\n");exit(1);
    }

    /* the Vulkan tier: per assignment, whether the device takes it and its output */
    int vk=vkt_ready()&&layer<vkt_layers()&&vkt_takes(S);
    int *vk_idx=vk?(int*)malloc((size_t)max_assign*sizeof(int)):NULL;
    uint8_t *vk_taken=vk?(uint8_t*)calloc((size_t)max_assign,1):NULL;
    const float **vk_dev=vk?(const float**)malloc((size_t)max_assign*sizeof(*vk_dev)):NULL;
    int *vk_cpu=vk?(int*)malloc((size_t)E*sizeof(int)):NULL;
    int *vk_sub=vk?(int*)malloc((size_t)max_assign*sizeof(int)):NULL;
    if(vk&&(!vk_idx||!vk_taken||!vk_dev||!vk_cpu||!vk_sub)){fprintf(stderr,"OOM Qwen3.8 MoE prefill metadata\n");exit(1);}

    float *logits=falloc((int64_t)rows_capacity*E);
    float *shared_gate=falloc(rows_capacity);
    float *shared_g=falloc((int64_t)rows_capacity*SI);
    float *shared_u=falloc((int64_t)rows_capacity*SI);
    float *shared_hidden=falloc((int64_t)rows_capacity*SI);
    float *shared_out=falloc((int64_t)rows_capacity*H);
    float *expert_input=falloc(max_assign*H);
    float *expert_gate=falloc(max_assign*I);
    float *expert_up=falloc(max_assign*I);
    float *routed_out=falloc(max_assign*H);

    for(int base=0;base<S;) {
        int rows=S-base<rows_capacity?S-base:rows_capacity;
        int assignment_count=rows*K;
        if(g_q38_cov)q38_cov_add(layer,x+(int64_t)base*H,rows);
        memset(group_counts,0,(size_t)E*sizeof(*group_counts));

        /* Route the complete chunk with one resident router matmul.  Selection
         * intentionally mirrors q38_moe_decode, including rt_router_pick's
         * deterministic fallback for invalid logits. */
        if(logits_in)memcpy(logits,logits_in+(int64_t)base*E,(size_t)rows*E*sizeof(float));
        else q38_dense_matmul(m,logits,x+(int64_t)base*H,&l->router,rows,H,E);
        const int onepass=q38_route_par_on(),par=onepass&&rows>=g_q38_route_par_min;
        uint8_t resident[Q38_MAX_EXPERTS];   /* Q38_ROUTE_TAU, once a chunk */
        const uint8_t *rb,*allow=q38_route_allow(layer,resident,&rb);
        /* each row's softmax and top-k on the team (a row's own arithmetic, as one thread did it), a prompt's
         * rows by default; with a mask or a bias (their counters) only under Q38_ROUTE_PAR. The counts and
         * the traces after, in row order */
        #pragma omp parallel for schedule(static) if(par||(rows>=16&&!allow&&!rb))
        for(int s=0;s<rows;s++) {
            int selected[Q38_MAX_TOPK];float gates[Q38_MAX_TOPK];
            q38_route_probs(logits+(int64_t)s*E,E,K,layer,c->norm_topk,onepass,allow,rb,selected,gates);
            for(int rank=0;rank<K;rank++)routes[s*K+rank]=(Q38RouteAssignment){selected[rank],gates[rank]};
        }
        for(int s=0;s<rows;s++) {
            int selected[Q38_MAX_TOPK];float gates[Q38_MAX_TOPK];
            for(int rank=0;rank<K;rank++) {
                selected[rank]=routes[s*K+rank].expert;gates[rank]=routes[s*K+rank].gate;
                group_counts[selected[rank]]++;
            }
            rt_route(layer,base+s,selected,gates,K);
            if(g_q38_dump)q38_dump_add(layer,x+(int64_t)(base+s)*H,selected,gates,K,H);
        }

        /* Prefixing by expert makes every group contiguous while the inverse
         * map lets the final reduction recover the original row/rank order. */
        group_offsets[0]=0;
        int unique_count=0;
        for(int e=0;e<E;e++) {
            group_offsets[e+1]=group_offsets[e]+group_counts[e];
            if(group_counts[e])unique[unique_count++]=e;
        }
        memset(group_cursor,0,(size_t)E*sizeof(*group_cursor));
        for(int assignment=0;assignment<assignment_count;assignment++) {
            int expert=routes[assignment].expert;
            int position=group_offsets[expert]+group_cursor[expert]++;
            assignments[position]=assignment;
            assignment_positions[assignment]=position;
        }

        /* The Vulkan tier takes the chunk's assignments of its resident experts now,
         * and computes them while the shared expert and the other experts run here.
         * cpu_unique: the experts with an assignment the device did not take (all of
         * them without the tier). */
        int ndev=0;
        int *cpu_unique=unique,cpu_count=unique_count;
        if(vk){
            for(int a=0;a<assignment_count;a++)vk_idx[a]=routes[a].expert;
            ndev=vkt_issue(layer,x+(int64_t)base*H,rows,K,vk_idx,vk_taken);
            for(int a=0;a<assignment_count;a++)if(vk_taken[a])q38_ehit_mark(m,layer,vk_idx[a]);
            cpu_count=0;
            for(int u=0;u<unique_count;u++){
                int e=unique[u],left=0;
                for(int a=0;a<group_counts[e];a++)left+=!vk_taken[assignments[group_offsets[e]+a]];
                if(left)vk_cpu[cpu_count++]=e;
            }
            cpu_unique=vk_cpu;
        }

        /* One advice range per distinct expert is enough for this chunk. */
        q38_prefetch_experts(m,layer,cpu_unique,cpu_count);

        /* Shared expert work is independent across rows and remains resident;
         * batching it here also keeps its cost out of the routed groups. */
        double phase_started=now_s();
        if(!routed_only){
        int shared_gpu=0;
#ifdef Q38_METAL
        shared_gpu=q38_metal_ffn(&l->sh_g,&l->sh_u,&l->sh_d,x+(int64_t)base*H,rows,H,SI,shared_out);
#endif
        if(!shared_gpu){
        q38_weight_matmul(shared_g,x+(int64_t)base*H,&l->sh_g,rows,H,SI);
        q38_weight_matmul(shared_u,x+(int64_t)base*H,&l->sh_u,rows,H,SI);
        for(int s=0;s<rows;s++)
            for(int j=0;j<SI;j++)
                shared_hidden[(int64_t)s*SI+j]=
                    q38_silu(shared_g[(int64_t)s*SI+j])*
                    shared_u[(int64_t)s*SI+j];
        q38_weight_matmul(shared_out,shared_hidden,&l->sh_d,rows,SI,H);
        }
        #pragma omp parallel for schedule(static) if(rows>=16)
        for(int s=0;s<rows;s++) {
            const float *xs=x+(int64_t)(base+s)*H;
            float gate=0.f;
            for(int d=0;d<H;d++)gate+=xs[d]*l->sh_gate[d];
            shared_gate[s]=q38_sigmoid(gate);
        }
        q38_tm_add(m,Q38_TM_SHARED_EXPERT,phase_started);
        }

        /* A demand-set batch is particularly effective for native FP8: reserve
         * all slots before workers read the two coalesced ranges.  Other native
         * layouts use the same grouped matmul loop with the ordinary bounded
         * LRU loader, so no format loses correctness or caching. */
        memset(out+(int64_t)base*H,0,(size_t)rows*H*sizeof(float));
        /* A prompt chunk can route to more distinct experts than the retained
         * cache can hold.  Load and consume cache-sized groups instead of
         * declining the complete parallel demand set: every expert is still
         * loaded once for this chunk, and a later group may safely reuse its
         * slots because the preceding outputs already live in routed_out. */
        int load_limit=m->cache[layer].cap;
        if(load_limit<1)load_limit=1;
        int mapped_done=0;
#ifdef Q38_METAL
        if(!vk&&!g_q38_act&&cpu_count>1&&rows>=q38m_min_rows()&&q38m_ready()){
            double gpu_started=now_s();
            if(q38_metal_pipe_on())
                mapped_done=q38_metal_moe_pipelined(m,layer,cpu_unique,cpu_count,group_offsets,group_counts,
                                                    assignments,K,x+(int64_t)base*H,H,I,routed_out);
            q38_tm_add(m,Q38_TM_ROUTED_EXPERT,gpu_started);
        }
#endif
        for(int unique_base=mapped_done?cpu_count:0;unique_base<cpu_count;) {
            int load_count=cpu_count-unique_base;
            if(load_count>load_limit)load_count=load_limit;
            int loaded_batch=load_count>=2&&q38_expert_get_batch(
                m,layer,cpu_unique+unique_base,load_count,batch_slots);
#ifdef Q38_METAL
            if(!vk&&!g_q38_act&&rows>=q38m_min_rows()&&q38m_ready()){
                double gpu_started=now_s();
                int done=(loaded_batch||load_count==1)&&
                         q38_metal_moe_group(m,layer,cpu_unique+unique_base,load_count,loaded_batch?batch_slots:NULL,
                                             group_offsets,group_counts,assignments,K,x+(int64_t)base*H,H,I,routed_out);
                q38_tm_add(m,Q38_TM_ROUTED_EXPERT,gpu_started);
                if(done){unique_base+=load_count;continue;}
            }
#endif
            for(int offset=0;offset<load_count;offset++) {
                int e=cpu_unique[unique_base+offset];
                int count=group_counts[e];
                Slot *expert=loaded_batch?batch_slots[offset]:
                                          q38_expert_get(m,layer,e);
                int first=group_offsets[e];
                if(vk){
                    /* the assignments the device left (all of them, unless its
                     * batch filled up mid-expert), computed and scattered */
                    int n=0;
                    for(int a=0;a<count;a++)if(!vk_taken[assignments[first+a]])vk_sub[n++]=first+a;
                    q38_prefill_expert_rows(m,expert,x+(int64_t)base*H,K,assignments,vk_sub,n,
                                            expert_input,expert_gate,expert_up,routed_out);
                    q38_vk_note(layer,e,expert);
                    continue;
                }
                for(int a=0;a<count;a++) {
                    int assignment=assignments[first+a];
                    int row=assignment/K;
                    memcpy(expert_input+(int64_t)a*H,
                           x+(int64_t)(base+row)*H,(size_t)H*sizeof(float));
                }
                phase_started=now_s();
                q38_weight_matmul(expert_gate,expert_input,&expert->gate,
                                  count,H,I);
                q38_weight_matmul(expert_up,expert_input,&expert->up,count,H,I);
                for(int a=0;a<count;a++)for(int j=0;j<I;j++)
                    expert_gate[(int64_t)a*I+j]=
                        q38_silu(expert_gate[(int64_t)a*I+j])*
                        expert_up[(int64_t)a*I+j];
                if(g_q38_act)q38_act_add(layer,e,expert_input,expert_gate,count);
                q38_weight_matmul(routed_out+(int64_t)first*H,expert_gate,
                                  &expert->down,count,I,H);
                q38_tm_add(m,Q38_TM_ROUTED_EXPERT,phase_started);
            }
            unique_base+=load_count;
        }

        if(ndev&&!vkt_join(vk_dev)){
            /* the batch failed (the tier has turned itself off): its experts here */
            for(int u=0;u<unique_count;u++){
                int e=unique[u],first=group_offsets[e],n=0;
                for(int a=0;a<group_counts[e];a++)if(vk_taken[assignments[first+a]])vk_sub[n++]=first+a;
                if(!n)continue;
                q38_prefill_expert_rows(m,q38_expert_get(m,layer,e),x+(int64_t)base*H,K,assignments,vk_sub,n,
                                        expert_input,expert_gate,expert_up,routed_out);
                for(int a=0;a<n;a++)vk_taken[assignments[vk_sub[a]]]=0;
            }
        }

        /* The grouped execution above is intentionally not the reduction
         * order.  Replaying the original top-k sequence gives the same result
         * as the single-row implementation for F32, BF16 and block-FP8. */
        #pragma omp parallel for schedule(static) if(rows>=16)
        for(int s=0;s<rows;s++) {
            float *ys=out+(int64_t)(base+s)*H;
            for(int rank=0;rank<K;rank++) {
                int assignment=s*K+rank;
                const float *expert_output=vk&&vk_taken[assignment]?vk_dev[assignment]:routed_out+
                    (int64_t)assignment_positions[assignment]*H;
                float gate=routes[assignment].gate;
                for(int d=0;d<H;d++)ys[d]+=gate*expert_output[d];
            }
            const float *shared=shared_out+(int64_t)s*H;
            if(!routed_only)for(int d=0;d<H;d++)ys[d]+=shared_gate[s]*shared[d];
        }
        base+=rows;
    }
    rt_trace_end();
    free(logits);free(shared_gate);free(shared_g);free(shared_u);
    free(shared_hidden);free(shared_out);free(expert_input);free(expert_gate);
    free(expert_up);free(routed_out);free(routes);free(assignments);
    free(assignment_positions);free(group_counts);free(group_offsets);
    free(group_cursor);free(unique);free(batch_slots);
    free(vk_idx);free(vk_taken);free(vk_dev);free(vk_cpu);free(vk_sub);
}

static void q38_moe_ex(Model *m,Layer *l,int layer,const float *x,int S,float *out,
                       const float *logits_in,int routed_only) {
    /* Up to Q38_GROUPED_ROWS rows (decode, an MTP verify, a prompt chunk) grouped by
     * expert, two parallel regions a layer, when it applies; it gives the bits the
     * paths below give. A step the Vulkan tier takes (vkt_takes: on Metal a prompt chunk
     * only) goes to the paths below whole, where the tier streams its cold experts. */
    if(S>=1&&!(vkt_ready()&&layer<vkt_layers()&&vkt_takes(S))){
        /* rows in groups: each its own grouped call (every row computed as alone, so
         * the split changes no bits), as many rows as the grouped path takes at once
         * (their assignments all in the expert cache); the first group decides whether
         * it applies at all, and a later refusal leaves the rest to the paths below */
        const int H=m->c.hidden,E=m->c.experts,K=m->c.topk;
        int group=m->cache[layer].cap>=E?Q38_GROUPED_ROWS:m->cache[layer].cap/(K>0?K:1);
        if(group>Q38_GROUPED_ROWS)group=Q38_GROUPED_ROWS;
        if(group<1)group=1;
        int n0=S<group?S:group,base=0;
        /* FP8 experts with a cache smaller than the layer: a prompt keeps the prefill MoE when its
         * chunks are wider than the cap/K-row groups here. Both read an expert once a chunk or a
         * group, so the narrower of the two reads more */
        /* COLI_METAL=1: a prompt chunk goes whole to the prefill MoE, whose expert groups the GPU
         * computes (q38_metal_moe_group); groups of a few rows here would stay on the CPU */
        int metal_whole=0;
#ifdef Q38_METAL
        metal_whole=S>=q38m_min_rows()&&m->prefill_batch&&!vkt_ready()&&!g_q38_rowwise&&q38m_ready();
#endif
        if(!metal_whole&&(S<=group||m->cache[layer].cap>=E||group>=q38_moe_prefill_rows(&m->c,S)||
            !q38_layer_fp8_rows(m,layer))&&
           q38_moe_decode_grouped(m,l,layer,x,n0,out,logits_in,routed_only,0,NULL,NULL,NULL)){
            for(base=n0;base<S;base+=group){
                int n=S-base<group?S-base:group;
                if(!q38_moe_decode_grouped(m,l,layer,x+(int64_t)base*H,n,out+(int64_t)base*H,
                                           logits_in?logits_in+(int64_t)base*E:NULL,routed_only,base,NULL,NULL,NULL))break;
            }
            if(base>=S)return;
            x+=(int64_t)base*H;out+=(int64_t)base*H;
            if(logits_in)logits_in+=(int64_t)base*E;
            S-=base;
        }
    }
    /* An MTP verify on the CUDA tier routes row by row as decode does, so
     * the tier's resident experts serve it (the batched path is CPU only). */
    if(S<=1||!m->prefill_batch||(g_q38_rowwise&&qt_ready()&&layer<m->c.layers))
        q38_moe_decode_ex(m,l,layer,x,S,out,logits_in,routed_only);
    else q38_moe_prefill(m,l,layer,x,S,out,logits_in,routed_only);
}
static void q38_moe(Model *m,Layer *l,int layer,const float *x,int S,float *out) {
    q38_moe_ex(m,l,layer,x,S,out,NULL,0);
}
enum { Q38_MTP_WHOLE_NORM='a', Q38_MTP_STREAM_NORM='b' };   /* the MTP head's wiring (q38_mtp_input) */
/* qwen38.c's serve_mux (KV_SLOTS > 1): its conversations, the one the Model holds, and the slots whose requests run
 * now; the chains' places read them (q38c_conv_*, q38cc_conv_*) */
static int g_q38_mux_slots;
static Q38Seq *g_q38_mux_seq;
static int g_q38_mux_cur;
static unsigned char *g_q38_mux_busy;
static void q38_seq_swap(Model *m,Q38Seq *q);   /* below: a lost device rebuilds a parked conversation */
#ifdef COLI_VULKAN
static void q38_embed_row(Model *m,int id,int abs_pos,float *out);   /* below; the chain's MTP head embeds its tokens too */
#include "qwen38_chain.h"  /* COLI_VK_CHAIN: every layer's dense chain on the device */
#endif
/* Q38_KV_HOSTBANK=0 (serve with the CUDA chain, one conversation): the card's K/V mirror is the
 * only copy of the attention layers' rows, and their host bank (54 KiB a position on Qwen3.8) is
 * not allocated. A step the host must run brings it back (q38cc_bank_back). The MTP head's rows
 * (index c.layers) stay on the host: the chain never writes them alone. */
static int g_q38_kv_defer;
/* the attention layers' K, V and index-key bytes a position (what g_q38_kv_defer leaves out) */
static double q38_kv_bank_pos_bytes(const Model *m){
    const Cfg *c=&m->c;double b=0;
    for(int i=0;i<c->layers;i++)if(c->is_attn[i])b+=(2.0*c->kv_heads*c->head_dim+c->idx_dim)*sizeof(float);
    return b;
}
/* the deferred rows allocated (uninitialised: the caller fills them); returns the bytes */
static double q38_kv_bank_alloc(Model *m){
    Cfg *c=&m->c;double b=0;
    if(!m->K||m->kv_cap<1)return 0;
    for(int i=0;i<c->layers;i++)if(c->is_attn[i]&&!m->K[i]){
        const int64_t kv=(int64_t)c->kv_heads*m->kv_cap*c->head_dim;   /* Q38_KV's element size, as ensure_kv */
        m->K[i]=q38_kv_alloc((size_t)kv);m->V[i]=q38_kv_alloc((size_t)kv);
        if(!m->K[i]||!m->V[i]){fprintf(stderr,"OOM allocating the K/V cache (%lld elements a layer)\n",(long long)kv);exit(1);}
        m->IK[i]=falloc((int64_t)m->kv_cap*c->idx_dim);
        b+=(2.0*c->kv_heads*c->head_dim*q38_kv_es()+c->idx_dim*sizeof(float))*m->kv_cap;
    }
    g_q38_kv_defer=0;
    return b;
}

#ifdef COLI_CUDA
#include "cuda_chain.h"
#include "dflash_cuda.h"        /* COLI_DFLASH: DFlash2's drafter on the CUDA chain's device */
static DfDrafter g_q38_df;
#include "qwen38_cuda_chain.h"  /* COLI_CUDA_CHAIN: every layer's dense chain on the CUDA device */
#endif

static void reset_recurrent(Model *m) {
    kv_prefix_clear(&m->kvp);
    Cfg *c=&m->c;
    for(int i=0;i<c->layers;i++)if(!c->is_attn[i]){
        memset(m->DN_rec[i],0,(size_t)c->dn_vheads*c->dn_kdim*c->dn_vdim*sizeof(float));
        memset(m->DN_conv[i],0,(size_t)c->dn_conv_dim*(c->dn_convk-1)*sizeof(float));
    }
    memset(m->PLE_conv_state,0,(size_t)c->hc_width*(c->ple_convk-1)*c->ngram_size*sizeof(float));m->ple_history_len=0;
    m->mtp_len=0;m->mtp_pend_n=0;   /* the MTP head's rows go with the model's */
    q38_dn_gpu_invalidate(m);       /* zeros on the host are the truth; the card re-loads before its next step */
#ifdef COLI_VULKAN
    q38c_host_wrote(m,1);           /* zeros: the dense chain fills its copy with zeros */
#endif
#ifdef COLI_CUDA
    q38cc_host_wrote(m,1);
#endif
}

static void ensure_kv(Model *m) {
    Cfg *c=&m->c;if(m->max_t<=m->kv_cap&&m->K)return;
    int rows=q38_layer_rows(m);
#ifdef Q38_METAL
    if(m->K)for(int i=0;i<rows;i++){q38m_forget(m->K[i]);q38m_forget(m->V[i]);}   /* decode's views of the caches */
#endif
    if(m->K){for(int i=0;i<rows;i++){free(m->K[i]);free(m->V[i]);free(m->IK[i]);}free(m->K);free(m->V);free(m->IK);}
    q38_qsa_pk_invalidate(m->qsa_pk,c->layers);   /* new IK rows: the pooled keys start again */
    /* +1: the MTP head's attention rows at index c.layers */
    m->K=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*));m->V=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*));m->IK=(float**)calloc((size_t)c->layers+1,sizeof(float*));
    for(int i=0;i<rows;i++)if(i==c->layers||(c->is_attn[i]&&!g_q38_kv_defer)){
        const size_t kv=(size_t)c->kv_heads*m->max_t*c->head_dim;   /* halves or floats (q38_kv16) */
        m->K[i]=q38_kv_alloc(kv);m->V[i]=q38_kv_alloc(kv);m->IK[i]=falloc((int64_t)m->max_t*c->idx_dim);
        if(!m->K[i]||!m->V[i]){fprintf(stderr,"OOM allocating the K/V cache (%zu elements a layer)\n",kv);exit(1);}
    }
    m->kv_cap=m->max_t;
    kv_prefix_alloc(&m->kvp,m->kv_cap); /* ensure_kv discards the old rows */
    m->mtp_len=0;m->mtp_pend_n=0;
}

/* One decoder layer over the four hyper-connection streams: PLE where the
 * model has it, the token mixer, then the MoE, each read from the streams
 * and written back through its GatedResidual. step(), the Segment range and
 * the MTP head (index c.layers, an attention layer) all run this. */
#ifdef Q38_METAL
/* ---- Decode on the GPU (COLI_METAL=1; Q38_METAL_DEC=0 keeps it on the CPU) -----------------------
 * A decode step's or a verify's rows (up to 8) through the layers with a layer's work in one command
 * buffer: the hyper-connection reads and writes, the DeltaNet layer (its state and conv ring read and
 * written in place; a verify's rollback copies after each row) or an attention layer's projections,
 * the shared expert, the router. The CPU then routes (q38_moe_decode_grouped's loop and side effects),
 * loads the experts (the RAM cache, the disk), and the experts' products and their sum go first into
 * the next command buffer. An attention layer's QSA selection and attention stay on the CPU between
 * its projections and the o projection (q38_attn_core); the PLE layer's rows too (q38_ple). One
 * round trip a layer instead of one a matrix (Q38_METAL_DECODE's experiment, no faster than the CPU).
 * Layers lo .. hi - 1 (index c.layers: the MTP head's). Returns the first layer it did not run (lo:
 * none, the CPU runs them all); hyper holds the streams after the layers it ran. */
static int q38_mdec_on(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_DEC");v=!(e&&e[0]=='0');}
    return v;
}
static void q38_mdec_fatal(int layer,const char *what) {
    fprintf(stderr,"qwen38: decode on the GPU failed at layer %d (%s); stopping (Q38_METAL_DEC=0 keeps decode on the CPU)\n",
            layer,what);
    exit(1);
}
/* the layer's matrices as the GPU reads them; 0: some matrix it does not */
static int q38_mdec_layer_ok(Model *m,int i) {
    const Cfg *c=&m->c;Layer *l=&m->L[i];Q38mMat t;
    const Q38Weight *w[16];int n=0;
    w[n++]=&l->attn_gr.down;w[n++]=&l->attn_gr.up;w[n++]=&l->attn_gr.inject;
    w[n++]=&l->mlp_gr.down;w[n++]=&l->mlp_gr.up;w[n++]=&l->mlp_gr.inject;
    w[n++]=&l->router;w[n++]=&l->sh_g;w[n++]=&l->sh_u;w[n++]=&l->sh_d;
    const int attn=i>=c->layers||c->is_attn[i];
    if(attn){w[n++]=&l->q;w[n++]=&l->k;w[n++]=&l->v;w[n++]=&l->idx_qk;w[n++]=&l->o;}
    else {w[n++]=&l->dn_qkv;w[n++]=&l->dn_z;w[n++]=&l->dn_b;w[n++]=&l->dn_a;w[n++]=&l->dn_out;}
    for(int k=0;k<n;k++)if(!q38_mmat_dec(w[k],&t)||(t.type!=Q38M_I8ROW&&!q38m_type_ok(t.type,t.cols)))return 0;
    if(!l->sh_gate||!l->attn_gr.norm||!l->mlp_gr.norm)return 0;
    if(!attn&&(!m->DN_rec[i]||!m->DN_conv[i]||!l->dn_conv||!l->dn_alog||!l->dn_dtbias||!l->dn_norm))return 0;
    return 1;
}
/* a slot's three matrices for q38m_dec_experts; 0: a kind it does not read */
static int q38_mdec_expert(const Slot *sl,int H,int I,Q38mExpert *ex) {
    const Q38Weight *w[3]={&sl->gate,&sl->up,&sl->down};
    const int os[3]={I,I,H},is[3]={H,H,I};
    for(int k=0;k<3;k++){
        if(w[k]->kind!=Q38_WEIGHT_GGML||!w[k]->data||w[k]->rows!=os[k]||w[k]->cols!=is[k]||
           gq_r16_base(w[k]->gq_type)>=0||!q38m_type_ok(w[k]->gq_type,is[k]))return 0;
        ex->w[k]=w[k]->data;ex->type[k]=w[k]->gq_type;ex->rb[k]=(size_t)gq_row_bytes(w[k]->gq_type,is[k]);
    }
    return 1;
}
/* The router on the GPU (Q38_METAL_ROUTE, on; 0 keeps the picks on the CPU): a layer whose 256
 * experts are all in its RAM cache (cache/layer at least the experts, the missing ones read once on
 * first use) has a table of their matrices on the GPU (q38m_dec_etab), and its softmax, top k,
 * experts and sum encode behind the router's product in the same command buffer: a DeltaNet
 * layer no longer waits for the CPU. The statistics (rt_route, the hits bitmap) are replayed from
 * the picks after the step's last flush. g_q38_mr_ptr[i] keeps the slots' matrices the table names:
 * any change (a slot reloaded, the cache rebuilt) makes it again. */
/* QSA on the GPU (Q38_METAL_QSA, on; 0 keeps it on the CPU between two command buffers): an attention
 * layer's cache writes, index selection and attention encode behind its projections (q38m_dec_qsa), so
 * the layer no longer waits for the CPU either. Not with a picture's 3D positions attached. */
static int q38_mqsa_on(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_QSA");v=!(e&&e[0]=='0');}
    return v;
}
#define Q38_MR_LAYERS 128
static signed char g_q38_mr_state[Q38_MR_LAYERS];   /* 0 not made, 1 made, -1 not this layer */
static const void **g_q38_mr_ptr[Q38_MR_LAYERS];
static const Model *g_q38_mr_model;
static int q38_mroute_on(void) {
    static int v=-1;
    if(v<0){const char *e=getenv("Q38_METAL_ROUTE");v=!(e&&e[0]=='0');}
    return v;
}
/* the experts layer i's cache lacks, read into new slots (preads in parallel); 0: the cache
 * cannot hold them all */
static int q38_mroute_fill(Model *m,int i) {
    const Cfg *c=&m->c;const int E=c->experts;LCache *lc=&m->cache[i];
    if(!lc->slots||!lc->by_expert||lc->cap<E)return 0;
    int *miss=(int*)malloc((size_t)E*sizeof(int)),nm=0;
    Slot **dst=(Slot**)malloc((size_t)E*sizeof(Slot*));
    if(!miss||!dst){free(miss);free(dst);return 0;}
    for(int e=0;e<E;e++)if(lc->by_expert[e]<0){
        if(!q38_cache_grow_ok(lc))break;
        Slot *sl=&lc->slots[lc->n++];sl->eid=-1;miss[nm]=e;dst[nm++]=sl;
    }
    if(nm){
        static int said;
        if(!said){said=1;fprintf(stderr,"[metal] qwen38: reading every layer's missing experts once, for the router on the GPU "
                                        "(Q38_METAL_ROUTE=0: not)\n");}
        double t0=now_s();
        const gguf_tensor *t[3];q38_gg_expert_tensors(m,i,t);
        #pragma omp parallel for schedule(dynamic,1)
        for(int j=0;j<nm;j++)for(int k=0;k<3;k++)q38_gg_read_expert_k(m,t,miss[j],dst[j],k);
        for(int j=0;j<nm;j++){dst[j]->eid=miss[j];dst[j]->used=++m->clock;lc->by_expert[miss[j]]=(int)(dst[j]-lc->slots);}
        m->expert_weight_reads+=(uint64_t)nm;
        q38_tm_add(m,Q38_TM_EXPERT_READ,t0);
    }
    free(miss);free(dst);
    for(int e=0;e<E;e++)if(lc->by_expert[e]<0)return 0;
    return 1;
}
/* 1: layer i's experts all in RAM and named by its table on the GPU */
static int q38_mroute_layer(Model *m,int i) {
    const Cfg *c=&m->c;const int E=c->experts,H=c->hidden,I=c->inter;
    if(i<0||i>=Q38_MR_LAYERS)return 0;
    if(g_q38_mr_model!=m){
        for(int j=0;j<Q38_MR_LAYERS;j++){g_q38_mr_state[j]=0;free(g_q38_mr_ptr[j]);g_q38_mr_ptr[j]=NULL;}
        q38m_dec_etab_drop();g_q38_mr_model=m;
    }
    if(g_q38_mr_state[i]<0)return 0;
    LCache *lc=&m->cache[i];
    for(int e=0;e<E;e++)if(lc->by_expert[e]<0){
        if(!q38_mroute_fill(m,i)){g_q38_mr_state[i]=-1;return 0;}
        g_q38_mr_state[i]=0;break;
    }
    const void **pp=g_q38_mr_ptr[i];
    int same=g_q38_mr_state[i]==1&&pp;
    for(int e=0;e<E&&same;e++){
        const Slot *sl=&lc->slots[lc->by_expert[e]];
        if(pp[3*e]!=sl->gate.data||pp[3*e+1]!=sl->up.data||pp[3*e+2]!=sl->down.data)same=0;
    }
    if(same)return 1;
    Q38mExpert *ex=(Q38mExpert*)calloc((size_t)E,sizeof(*ex));
    if(!pp)pp=g_q38_mr_ptr[i]=(const void**)malloc((size_t)3*E*sizeof(void*));
    int ok=ex&&pp;
    for(int e=0;e<E&&ok;e++){
        const Slot *sl=&lc->slots[lc->by_expert[e]];
        if(!q38_mdec_expert(sl,H,I,&ex[e])){ok=0;break;}
        pp[3*e]=sl->gate.data;pp[3*e+1]=sl->up.data;pp[3*e+2]=sl->down.data;
    }
    ok=ok&&q38m_dec_etab(i,ex,E,H,I);
    free(ex);
    g_q38_mr_state[i]=ok?1:-1;
    return ok;
}
/* the statistics of the layers routed on the GPU, from their picks: what the CPU's loop records */
static void q38_mroute_replay(Model *m,const int *layer,int n,int lo,int S) {
    const int K=m->c.topk;
    for(int r=0;r<n;r++){
        const int i=layer[r];
        const int *idx=q38m_dec_route_idx(i-lo);const float *g=q38m_dec_route_gate(i-lo);
        if(!idx||!g)continue;
        LCache *lc=&m->cache[i];
        for(int s=0;s<S;s++)rt_route(i,s,idx+s*K,g+s*K,K);
        for(int p=0;p<S*K;p++){
            const int e=idx[p];
            if(e<0||e>=m->c.experts)continue;
            q38_ehit_mark(m,i,e);m->hits++;
            if(lc->by_expert[e]>=0)lc->slots[lc->by_expert[e]].used=++m->clock;
        }
        rt_trace_end();
    }
}
static int q38_metal_decode(Model *m,float *hyper,const int *ids,int S,int pos_base,int lo,int hi) {
    Cfg *c=&m->c;
    const int H=c->hidden,W=c->hc_width,C=c->hc_count,R=c->hc_rank,E=c->experts,K=c->topk,I=c->inter,SI=c->shared_inter;
    const int QH=c->q_heads,KVH=c->kv_heads,D=c->head_dim,IQ=c->idx_qheads,ID=c->idx_dim;
    if(!q38_mdec_on()||S<1||S>8||K>Q38_MAX_TOPK||S*K>64||m->mux_rows||m->dn_dev||vkt_ready()||qt_ready()||!g_q38_gguf||
       g_q38_act||g_q38_dump||g_q38_cov||!m->DN_rec||!m->DN_conv||m->snap_rows>4||!q38m_dec_ready())return lo;
#ifdef _OPENMP
    if(omp_in_parallel())return lo;
#endif
    if(lo>=hi||!q38_mdec_layer_ok(m,lo))return lo;
    float *hy=q38m_dec_buf(Q38D_HYPER,(size_t)S*W),*mixed=q38m_dec_buf(Q38D_MIXED,(size_t)S*H),
          *inj=q38m_dec_buf(Q38D_INJ,(size_t)S*C),*block=q38m_dec_buf(Q38D_BLOCK,(size_t)S*H),
          *qp=q38m_dec_buf(Q38D_QP,(size_t)S*QH*2*D),*kp=q38m_dec_buf(Q38D_KP,(size_t)S*KVH*D),
          *vp=q38m_dec_buf(Q38D_VP,(size_t)S*KVH*D),*ip=q38m_dec_buf(Q38D_IP,(size_t)S*(IQ+c->idx_kheads)*ID),
          *heads=q38m_dec_buf(Q38D_HEADS,(size_t)S*QH*D),*logits=q38m_dec_buf(Q38D_LOGITS,(size_t)S*E),
          *shared=q38m_dec_buf(Q38D_SHARED,(size_t)S*H),*sgl=q38m_dec_buf(Q38D_SGL,(size_t)S),
          *eo=q38m_dec_buf(Q38D_EO,(size_t)S*K*H),*qn=q38m_dec_buf(Q38D_QN,(size_t)S*QH*D);
    if(!hy||!mixed||!inj||!block||!qp||!kp||!vp||!ip||!heads||!logits||!shared||!sgl||!eo||!qn)return lo;
    /* the PLE layer's key and value projections (BF16, 42 MB: 7 ms a step on the CPU) on the GPU too */
    float *pe=NULL,*pkb=NULL,*pvb=NULL;
    Q38mMat mpk,mpv;
    if(c->ple_layer>=lo&&c->ple_layer<hi&&!m->mux_rows&&q38_mmat_dec(&m->L[c->ple_layer].ple_key,&mpk)&&
       q38_mmat_dec(&m->L[c->ple_layer].ple_value,&mpv)&&mpk.cols==c->ple_dim&&mpk.rows==W&&mpv.cols==c->ple_dim&&mpv.rows==H){
        pe=q38m_dec_buf(Q38D_PLE_E,(size_t)S*c->ple_dim);pkb=q38m_dec_buf(Q38D_PLE_K,(size_t)S*W);
        pvb=q38m_dec_buf(Q38D_PLE_V,(size_t)S*H);
        if(!pe||!pkb||!pvb)pe=NULL;
    }
    memcpy(hy,hyper,(size_t)S*W*sizeof(float));
    const int np=S*K;
    int idx[64],pos[64],uniq[64],cnt[64],start[64],who[64],xrow[64];
    float gates[64];
    Slot *slot[64];
    uint8_t dev0[64]={0};
    int i=lo;
    double t0;
    const int mroute=q38_mroute_on()&&np<=64&&E<=512&&K<=16&&q38m_dec_route_ready();
    int mr_layers[Q38_MR_LAYERS],nmr=0;
    /* every layer's table before the step encodes: a first step reads the missing experts, and each
     * layer's new views are made resident as it goes (all of them at once, behind a step's single
     * command buffer, took 20 s on 32 GB: the fresh pages compressed meanwhile) */
    uint8_t mr_ok[Q38_MR_LAYERS]={0};
    if(mroute)for(int j=lo;j<hi&&j-lo<Q38_MR_LAYERS;j++){
        if(!q38_mdec_layer_ok(m,j))break;
        mr_ok[j-lo]=(uint8_t)q38_mroute_layer(m,j);
        q38m_rs_sync();
    }
    for(;i<hi;i++){
        Layer *l=&m->L[i];
        if(i>lo&&!q38_mdec_layer_ok(m,i))break;   /* the CPU from here (the last layer's experts are in) */
        Q38mMat ad,au,ai,md,mu,mi;
        q38_mmat_dec(&l->attn_gr.down,&ad);q38_mmat_dec(&l->attn_gr.up,&au);q38_mmat_dec(&l->attn_gr.inject,&ai);
        q38_mmat_dec(&l->mlp_gr.down,&md);q38_mmat_dec(&l->mlp_gr.up,&mu);q38_mmat_dec(&l->mlp_gr.inject,&mi);
        if(i==c->ple_layer&&pe){
            t0=now_s();
            for(int s=0;s<S;s++)q38_ple_row_in(m,ids,s,pe+(int64_t)s*c->ple_dim);
            if(!q38m_dec_mm(&mpk,Q38D_PLE_E,0,Q38D_PLE_K,0,S)||!q38m_dec_mm(&mpv,Q38D_PLE_E,0,Q38D_PLE_V,0,S)||!q38m_dec_flush())
                q38_mdec_fatal(i,"PLE");
            float *kn=falloc(W),*qn=falloc(W),*gated=falloc(W),*norm=falloc(W),*ple=falloc(W);
            for(int s=0;s<S;s++){
                q38_ple_row_out(m,s,pkb+(int64_t)s*W,pvb+(int64_t)s*H,hy+(int64_t)s*W,ple,kn,qn,gated,norm);
                for(int d=0;d<W;d++)hy[(int64_t)s*W+d]+=ple[d];
            }
            free(kn);free(qn);free(gated);free(norm);free(ple);
            free(m->ple_pref);m->ple_pref=NULL;m->ple_pref_rows=0;
            q38_tm_add(m,Q38_TM_PLE,t0);
        } else if(i==c->ple_layer){
            t0=now_s();
            if(!q38m_dec_flush())q38_mdec_fatal(i,"PLE");
            m->timers.seconds[Q38_TM_DENSE_MATMUL]+=now_s()-t0;
            float *ple=falloc((int64_t)S*W);q38_ple(m,ids,S,hy,ple);
            for(int64_t z=0;z<(int64_t)S*W;z++)hy[z]+=ple[z];
            free(ple);
            free(m->ple_pref);m->ple_pref=NULL;m->ple_pref_rows=0;
        }
        if(!q38m_dec_gr_read(Q38D_HYPER,S,H,C,R,l->attn_gr.norm,&ad,&au,&ai,c->eps,Q38D_MIXED,Q38D_INJ))
            q38_mdec_fatal(i,"hyper-connection read");
        if(i>=c->layers||c->is_attn[i]){
            Q38mMat mq,mk,mv,mx,mo;
            q38_mmat_dec(&l->q,&mq);q38_mmat_dec(&l->k,&mk);q38_mmat_dec(&l->v,&mv);q38_mmat_dec(&l->idx_qk,&mx);q38_mmat_dec(&l->o,&mo);
            if(!q38m_dec_mm(&mq,Q38D_MIXED,0,Q38D_QP,0,S)||!q38m_dec_mm(&mk,Q38D_MIXED,0,Q38D_KP,0,S)||
               !q38m_dec_mm(&mv,Q38D_MIXED,0,Q38D_VP,0,S)||!q38m_dec_mm(&mx,Q38D_MIXED,0,Q38D_IP,0,S))
                q38_mdec_fatal(i,"attention projections");
            /* QSA on the GPU: the caches' rows, the selection and the attention behind the projections */
            if(q38_mqsa_on()&&!m->mpos&&c->rotary_dim%2==0&&c->rotary_dim/2<=256&&c->idx_kheads==1&&m->IK&&m->IK[i]&&
               m->K[i]&&m->V[i]){
                const float theta=i<c->layers?c->theta:c->mtp_theta;const int half=c->rotary_dim/2;
                float base[256];
                for(int z=0;z<half;z++)base[z]=powf(theta,(float)(2*z)/c->rotary_dim);
                if(q38m_dec_qsa(Q38D_QP,Q38D_KP,Q38D_VP,Q38D_IP,m->K[i],m->V[i],m->IK[i],(size_t)m->kv_cap,l->kn,l->qn,
                                l->idx_kn,l->idx_qn,base,half,pos_base,S,QH,KVH,D,IQ,ID,c->idx_ratio,c->idx_budget,
                                q38_kv16(),c->eps,Q38D_QN,Q38D_HEADS)){
                    if(!q38m_dec_mm(&mo,Q38D_HEADS,0,Q38D_BLOCK,0,S))q38_mdec_fatal(i,"attention output");
                    goto attn_done;
                }
            }
            t0=now_s();
            if(!q38m_dec_flush())q38_mdec_fatal(i,"attention projections");
            m->timers.seconds[Q38_TM_DENSE_MATMUL]+=now_s()-t0;
            q38_attn_core(m,l,i,S,pos_base,qp,kp,vp,ip,heads,1);
            if(!q38m_dec_mm(&mo,Q38D_HEADS,0,Q38D_BLOCK,0,S))q38_mdec_fatal(i,"attention output");
            attn_done:;
        } else {
            Q38mMat q,z,b,a,o;
            q38_mmat_dec(&l->dn_qkv,&q);q38_mmat_dec(&l->dn_z,&z);q38_mmat_dec(&l->dn_b,&b);q38_mmat_dec(&l->dn_a,&a);q38_mmat_dec(&l->dn_out,&o);
            float *ss[4]={0},*sr[4]={0};
            int nsnap=m->snap_rows<S?m->snap_rows:S;
            for(int r=0;r<nsnap;r++){ss[r]=m->snap_rec[r][i];sr[r]=m->snap_conv[r][i];}
            if(!q38m_dec_dn(Q38D_MIXED,S,H,&q,&z,&b,&a,&o,l->dn_conv,m->DN_conv[i],l->dn_alog,l->dn_dtbias,l->dn_norm,
                            g_q38_a_direct,m->DN_rec[i],ss,sr,nsnap,c->dn_vheads,c->dn_kheads,c->dn_kdim,c->dn_vdim,
                            c->dn_convk,c->eps,g_q38_dn_tiled,Q38D_BLOCK))
                q38_mdec_fatal(i,"DeltaNet");
            if(m->dn_dev_fresh)m->dn_dev_fresh[i]=0;
        }
        Q38mMat mr,sg,su,sd,gv={l->sh_gate,0,(size_t)H*sizeof(float),1,H,NULL};
        q38_mmat_dec(&l->router,&mr);q38_mmat_dec(&l->sh_g,&sg);q38_mmat_dec(&l->sh_u,&su);q38_mmat_dec(&l->sh_d,&sd);
        if(!q38m_dec_gr_apply(Q38D_HYPER,Q38D_BLOCK,Q38D_INJ,S,H,C)||
           !q38m_dec_gr_read(Q38D_HYPER,S,H,C,R,l->mlp_gr.norm,&md,&mu,&mi,c->eps,Q38D_MIXED,Q38D_INJ)||
           !q38m_dec_mm(&mr,Q38D_MIXED,0,Q38D_LOGITS,0,S)||
           !q38m_dec_ffn(Q38D_MIXED,S,H,SI,&sg,&su,&sd,Q38D_SHARED)||
           !q38m_dec_mm(&gv,Q38D_MIXED,0,Q38D_SGL,0,S))
            q38_mdec_fatal(i,"the MoE's input");
        /* the router on the GPU: the layer's experts and their sum behind its logits, no flush */
        if(mroute&&i-lo<Q38_MR_LAYERS&&nmr<Q38_MR_LAYERS&&mr_ok[i-lo]){
            if(q38m_dec_route(i,Q38D_LOGITS,S,E,K,c->norm_topk,Q38D_MIXED,H,I,Q38D_EO,Q38D_SHARED,Q38D_SGL,Q38D_BLOCK,i-lo)){
                mr_layers[nmr++]=i;
                if(!q38m_dec_gr_apply(Q38D_HYPER,Q38D_BLOCK,Q38D_INJ,S,H,C))q38_mdec_fatal(i,"hyper-connection write");
                continue;
            }
            g_q38_mr_state[i]=0;   /* its table was dropped (a view forgotten): made again next step */
        }
        t0=now_s();
        if(!q38m_dec_flush())q38_mdec_fatal(i,"a layer");
        m->timers.seconds[Q38_TM_DENSE_MATMUL]+=now_s()-t0;
        /* route every row, in the decode loop's order and with its side effects (q38_moe_decode_grouped) */
        t0=now_s();
        for(int s=0;s<S;s++){
            float *lg=logits+(int64_t)s*E;
            float mx=lg[0];for(int e=1;e<E;e++)if(lg[e]>mx)mx=lg[e];
            double all=0;for(int e=0;e<E;e++){lg[e]=expf(lg[e]-mx);all+=lg[e];}
            int *ix=idx+(int64_t)s*K;float val[Q38_MAX_TOPK];
            for(int z=0;z<K;z++){int best=-1;float bv=-1.f;for(int e=0;e<E;e++){int used=0;for(int j=0;j<z;j++)if(ix[j]==e)used=1;if(!used&&lg[e]>bv){bv=lg[e];best=e;}}ix[z]=rt_router_pick(best,z,E,i);val[z]=lg[ix[z]];}
            double top=0;for(int z=0;z<K;z++)top+=val[z];double den=c->norm_topk?top:all;
            for(int z=0;z<K;z++)gates[s*K+z]=(float)(val[z]/den);
            rt_route(i,s,ix,gates+(int64_t)s*K,K);
        }
        int nu=0;
        for(int p=0;p<np;p++){
            int j=0;for(;j<nu;j++)if(uniq[j]==idx[p])break;
            if(j==nu){uniq[nu]=idx[p];cnt[nu]=0;nu++;}
            cnt[j]++;
        }
        for(int j=0,p=0;j<nu;j++){start[j]=p;p+=cnt[j];cnt[j]=0;}
        for(int p=0;p<np;p++){
            int j=0;while(uniq[j]!=idx[p])j++;
            int q=start[j]+cnt[j]++;pos[p]=q;who[q]=p;xrow[q]=p/K;
        }
        q38_prefetch_experts(m,i,uniq,nu);
        int gpu=nu<=m->cache[i].cap;
        if(gpu){
            int loaded=nu>=2?q38_expert_get_batch(m,i,uniq,nu,slot):0;
            if(!loaded)for(int j=0;j<nu;j++)slot[j]=q38_expert_get(m,i,uniq[j]);
        }
        Q38mExpert ex[64];
        for(int j=0;j<nu&&gpu;j++){
            if(!q38_mdec_expert(slot[j],H,I,&ex[j]))gpu=0;
            ex[j].first=start[j];ex[j].count=cnt[j];
        }
        if(gpu){
            if(!q38m_dec_experts(ex,nu,xrow,np,Q38D_MIXED,H,I,Q38D_EO)||
               !q38m_dec_sum(Q38D_EO,Q38D_SHARED,Q38D_SGL,Q38D_BLOCK,pos,gates,S,H,K,1,0))
                q38_mdec_fatal(i,"routed experts");
        } else {
            /* the CPU's routed sum (a kind the kernels do not read, more experts than the cache holds),
             * then the shared expert's part on the GPU */
            if(!q38_moe_decode_grouped(m,l,i,mixed,S,block,NULL,1,0,idx,gates,dev0)){
                /* each assignment as the decode loop computes it, in rank order */
                float *eg=falloc(I),*eu=falloc(I),*eh=falloc(I),*e1=falloc(H);
                for(int s=0;s<S;s++){
                    const float *xs=mixed+(int64_t)s*H;float *ys=block+(int64_t)s*H;
                    memset(ys,0,(size_t)H*sizeof(float));
                    for(int z=0;z<K;z++){
                        Slot *exs=q38_expert_get(m,i,idx[s*K+z]);
                        q38_weight_matmul(eg,xs,&exs->gate,1,H,I);q38_weight_matmul(eu,xs,&exs->up,1,H,I);
                        for(int j=0;j<I;j++)eh[j]=q38_silu(eg[j])*eu[j];
                        q38_weight_matmul(e1,eh,&exs->down,1,I,H);
                        for(int d=0;d<H;d++)ys[d]+=gates[s*K+z]*e1[d];
                    }
                }
                free(eg);free(eu);free(eh);free(e1);
            }
            if(!q38m_dec_sum(Q38D_EO,Q38D_SHARED,Q38D_SGL,Q38D_BLOCK,pos,gates,S,H,0,1,1))
                q38_mdec_fatal(i,"routed experts");
        }
        rt_trace_end();
        m->timers.seconds[Q38_TM_ROUTED_EXPERT]+=now_s()-t0;
        if(!q38m_dec_gr_apply(Q38D_HYPER,Q38D_BLOCK,Q38D_INJ,S,H,C))q38_mdec_fatal(i,"hyper-connection write");
    }
    t0=now_s();
    if(!q38m_dec_flush())q38_mdec_fatal(i,"the last layer");
    m->timers.seconds[Q38_TM_DENSE_MATMUL]+=now_s()-t0;
    q38_mroute_replay(m,mr_layers,nmr,lo,S);
    memcpy(hyper,hy,(size_t)S*W*sizeof(float));
    q38m_dec_count(i-lo);
    return i;
}
#endif

static void q38_layer_forward(Model *m,int i,float *hyper,const int *ids,int S,int pos_base,
                              float *mixed,float *inject,float *block) {
    Cfg *c=&m->c; Layer *l=&m->L[i]; int W=c->hc_width;
    if(i==c->ple_layer){
        float *ple=falloc((int64_t)S*W); q38_ple(m,ids,S,hyper,ple);
        for(int64_t z=0;z<(int64_t)S*W;z++) hyper[z]+=ple[z];
        free(ple);
        /* consumate: il chunk successivo ha altri token, e riusare queste
         * righe darebbe gli embedding del chunk precedente combaciando in
         * silenzio invece di dare errore. */
        q38_ple_pref_clear(m);
    }
    q38_gr_read(m,&l->attn_gr,hyper,S,mixed,inject);
    if(i>=c->layers||c->is_attn[i]) q38_attention(m,l,i,mixed,S,pos_base,block);
    else q38_deltanet(m,l,i,mixed,S,block);
    q38_gr_apply(c,hyper,block,inject,S);
    q38_gr_read(m,&l->mlp_gr,hyper,S,mixed,inject);
    q38_moe(m,l,i,mixed,S,block);
    q38_gr_apply(c,hyper,block,inject,S);
}

/* Run only the requested native layer interval over hyper-residual activations.
 * Segment callers supply the four-stream boundary state directly; unlike step,
 * this path deliberately does not gather embeddings or apply the final mixer. */
static void q38_layers_forward_range(Model *m,float *hyper,const int *ids,
                                     int S,int pos_base,int layer_begin,
                                     int layer_end) {
    Cfg *c=&m->c; int H=c->hidden,C=c->hc_count;
    float *mixed=falloc((int64_t)S*H),*inject=falloc((int64_t)S*C),*block=falloc((int64_t)S*H);
    for(int i=layer_begin;i<layer_end;i++)
        q38_layer_forward(m,i,hyper,ids,S,pos_base,mixed,inject,block);
    free(mixed); free(inject); free(block);
}

/* Canale logprobs (modalita jev). Qui la fotografia dello stato NON si
 * aggiunge: questo motore ce l'ha gia, si chiama Q38PrefixCache e salva stato
 * ricorrente, id e logit finali dopo ogni prompt. Manca solo la lettura, cioe
 * un passaggio di lm_head per posizione invece che solo sull'ultima, e il
 * predittore del primo token fresco, che sono i logit gia salvati. */
static int    g_echo_k = 0;
static const char *g_echo_id = NULL;
static const float *g_echo_pin_logit = NULL;   /* logit dell'ultima posizione riusata */

static void q38_echo(const char *id, int pos, int token, const float *lo, int V, int k){
    char tail[1024]; coli_logprob_tail(tail, sizeof tail, lo, V, token, k);
    unsigned char *piece=NULL; int n=0;
    if(decode_id_alloc(token,&piece,&n)) { piece=NULL; n=0; }
    if(n<0) n=0;
    printf("ECHO %s %d %d%s\n", id, n, pos, tail);
    if(n>0) fwrite(piece,1,(size_t)n,stdout);
    fputc('\n', stdout); fflush(stdout);
    free(piece);
}

/* The input row of the token at absolute position abs_pos: its embedding,
 * or the vision tower's row when an image covers that position. */
static void q38_embed_row(Model *m,int id,int abs_pos,float *out) {
    int vis_row=-1;
    if(m->vis_map&&abs_pos>=0&&abs_pos<m->vis_map_len) vis_row=m->vis_map[abs_pos];
    if(vis_row>=0&&vis_row<m->vis_rows_n)
        memcpy(out,m->vis_rows+(int64_t)vis_row*m->c.hidden,(size_t)m->c.hidden*sizeof(float));
    else q38_weight_row(&m->embed,id,out);
}

/* Batch embedding gather + C-stream replication with token deduplication & OpenMP for prefill (S > 8).
 * one: the first stream only (the CUDA chain writes it into the others on the card, q38cc_hyper_one_ok). */
static void q38_embed_batch(Model *m,const int *ids,int S,int pos_base,float *hyper,int check_vocab,int one) {
    Cfg *c=&m->c; int H=c->hidden,W=c->hc_width,C=c->hc_count;
    if(check_vocab){
        for(int s=0;s<S;s++)
            if(ids[s]<0||ids[s]>=c->vocab){fprintf(stderr,"token id %d outside vocabulary\n",ids[s]);exit(1);}
    }
    if(S<=8){
        for(int s=0;s<S;s++){
            float *e=hyper+(int64_t)s*W;
            q38_embed_row(m,ids[s],pos_base+s,e);
            if(!one)for(int b=1;b<C;b++)memcpy(e+(int64_t)b*H,e,(size_t)H*sizeof(float));
        }
        return;
    }
    int first_stk[2048];
    int *first_s=S<=2048?first_stk:(int*)malloc((size_t)S*sizeof(int));
    int ht_cap=16; while(ht_cap<S*2)ht_cap<<=1;
    int ht_k_stk[4096],ht_v_stk[4096];
    int *ht_k=ht_cap<=4096?ht_k_stk:(int*)malloc((size_t)ht_cap*sizeof(int));
    int *ht_v=ht_cap<=4096?ht_v_stk:(int*)malloc((size_t)ht_cap*sizeof(int));
    if(first_s&&ht_k&&ht_v){
        int mask=ht_cap-1;
        for(int i=0;i<ht_cap;i++)ht_k[i]=-1;
        for(int s=0;s<S;s++){
            int abs_pos=pos_base+s;
            int vis=(m->vis_map&&abs_pos>=0&&abs_pos<m->vis_map_len&&m->vis_map[abs_pos]>=0&&m->vis_map[abs_pos]<m->vis_rows_n);
            if(vis){ first_s[s]=-1; continue; }
            int id=ids[s];
            uint32_t h=((uint32_t)id*2654435761u)&(uint32_t)mask;
            while(ht_k[h]>=0&&ht_k[h]!=id)h=(h+1u)&(uint32_t)mask;
            if(ht_k[h]<0){ ht_k[h]=id; ht_v[h]=s; first_s[s]=-1; }
            else first_s[s]=ht_v[h];
        }
        #pragma omp parallel for schedule(dynamic,16)
        for(int s=0;s<S;s++){
            if(first_s[s]<0)q38_embed_row(m,ids[s],pos_base+s,hyper+(int64_t)s*W);
        }
        #pragma omp parallel for schedule(static)
        for(int s=0;s<S;s++){
            float *e=hyper+(int64_t)s*W;
            if(first_s[s]>=0)memcpy(e,hyper+(int64_t)first_s[s]*W,(size_t)H*sizeof(float));
            if(!one)for(int b=1;b<C;b++)memcpy(e+(int64_t)b*H,e,(size_t)H*sizeof(float));
        }
        if(first_s!=first_stk)free(first_s);
        if(ht_k!=ht_k_stk)free(ht_k);
        if(ht_v!=ht_v_stk)free(ht_v);
        return;
    }
    if(first_s&&first_s!=first_stk)free(first_s);
    if(ht_k&&ht_k!=ht_k_stk)free(ht_k);
    if(ht_v&&ht_v!=ht_v_stk)free(ht_v);
    #pragma omp parallel for schedule(static)
    for(int s=0;s<S;s++){
        float *e=hyper+(int64_t)s*W;
        q38_embed_row(m,ids[s],pos_base+s,e);
        if(!one)for(int b=1;b<C;b++)memcpy(e+(int64_t)b*H,e,(size_t)H*sizeof(float));
    }
}

/* The forward behind step(): ids[0..S) at pos_base through every layer, the
 * final mixer and lm_head. The logits of the last `nlogits` rows come back
 * (step() asks for one, an MTP verify for two), and with `streams` every
 * row's four streams as the final mixer read them are handed over instead of
 * freed: that is the state the MTP head reads. */
static float *q38_forward(Model *m,const int *ids,int S,int pos_base,int nlogits,float **streams) {
    Cfg *c=&m->c;int H=c->hidden,W=c->hc_width,C=c->hc_count;
    m->timers.forwards++;
    if(q38_ple_trace()){ fprintf(q38_ple_trace(),"FWD %d %d\n",pos_base,S); fflush(q38_ple_trace()); }
    g_q38_rb_decode=S<=Q38_SPEC_ROWS;   /* Q38_ROUTE_BIAS: a decode step's or a verify's rows only, a prompt routes exactly */
    float *hyper=falloc((int64_t)S*W);
    double pf_t0=now_s();
    /* the CUDA chain's prompt rows: the first stream only, which the chain writes into each on the card
     * (q38cc_hyper_one_ok); its fallback below embeds them whole again */
    int one=0,cprompt=0;   /* cprompt: the CUDA chain takes this forward as a prompt's rows */
#ifdef COLI_CUDA
    cprompt=g_cuda_chain&&S>=Q38CC_ONE_ROWS;
    one=q38cc_hyper_one_ok(S);
#endif
#ifdef COLI_VULKAN
    if(g_vk_chain)one=cprompt=0;
#endif
    /* Le righe PLE partono ADESSO, non al layer 2 dove servono: sono note dagli
     * id dei token soltanto, e i due layer che le precedono danno il tempo di
     * farle arrivare dal disco. The CUDA chain's prompt reads them itself at its PLE layer, chunk by
     * chunk while the card runs the chunks before (q38cc_ple_rows): read here first they held the card
     * back 50-60 ms of a 10.6K-token prompt (Qwen4-35B-A3B, RTX PRO 4000; Q38_PLE_PREFETCH=1 reads them here) */
    if(!cprompt||q38_env_bool("Q38_PLE_PREFETCH",0))q38_ple_prefetch(m,ids,S);
    else{g_q38_pla.fb=NULL;q38_ple_pref_clear(m);}
    double pf_t1=now_s();
    q38_embed_batch(m,ids,S,pos_base,hyper,1,one);
    if(S>8)Q38_PFP("forward rows %d: ple prefetch %.1f ms, embed %.1f ms\n",S,(pf_t1-pf_t0)*1e3,(now_s()-pf_t1)*1e3);
    if(S>8)q38_pf_mark("embedded",pos_base,S);
    float *mixed=falloc((int64_t)S*H),*inject=falloc((int64_t)S*C),*block=falloc((int64_t)S*H);
    int first=0;   /* the layers a partial dense chain ran on the device (COLI_VULKAN) */
    float *chain_logit=NULL;   /* the Vulkan or the CUDA chain ran the final mixer and lm_head */
    (void)chain_logit;
    /* A picture's 3D rope positions (m->mpos) go to the chains as their rows' angles
     * (q38_rope_at): a request with a picture runs its prompt and its answer there, as
     * qwen36's chains do. The MTP head and DFlash2's drafter draft none for it (q38_spec_begin). */
#ifdef COLI_VULKAN
    /* COLI_VK_CHAIN: the layers, the final mixer and lm_head on the device; the streams
     * come back for the MTP head, every row's mixed for the prefill read-out. A partial
     * chain runs its first N layers there and hands the streams back after layer N-1:
     * the CPU runs the other layers and the head from them, below. */
    if(g_vk_chain){
        int echo=g_echo_k>0&&g_echo_id&&S>1;
        chain_logit=falloc((int64_t)nlogits*c->vocab);
        int took=q38c_forward(m,ids,S,pos_base,nlogits,hyper,streams!=NULL,echo?mixed:NULL,chain_logit);
        if(took==2){   /* the first N layers: the PLE rows were the chain's when its layer is one of them */
            free(chain_logit); chain_logit=NULL;
            first=q38c_layers(m);
            if(c->ple_layer<first)q38_ple_pref_clear(m);
        } else if(took){
            q38_ple_pref_clear(m);   /* consumed, as q38_layer_forward does */
        } else {
            free(chain_logit); chain_logit=NULL;
            q38c_cpu_step(m,pos_base);
            /* A completed chunk may already have returned its final streams in
             * hyper. Replay the whole forward from embeddings after a later
             * chunk fails, including rows the device had finished. */
            q38_embed_batch(m,ids,S,pos_base,hyper,0,0);
        }
    }
#endif
#ifdef COLI_CUDA
    /* COLI_CUDA_CHAIN: the same on the CUDA device (qwen38_cuda_chain.h), every layer */
    if(g_cuda_chain&&!chain_logit){
        int echo=g_echo_k>0&&g_echo_id&&S>1;
        m->greedy_done=0; m->card_done=0;
        /* a greedy or GPU-sampled caller's rows picked on the card: no logits come down */
        chain_logit=falloc(!echo&&(q38cc_greedy_ok(m,S,nlogits)||q38cc_sample_ok(m,S,nlogits))?1:(int64_t)nlogits*c->vocab);
        double pf_c=now_s();
        g_q38cc_hyper_one=one?C:0;
        int took=q38cc_forward(m,ids,S,pos_base,nlogits,hyper,streams!=NULL,echo?mixed:NULL,chain_logit);
        g_q38cc_hyper_one=0;
        if(S>8)Q38_PFP("chain forward rows %d: %.1f ms (took %d)\n",S,(now_s()-pf_c)*1e3,took);
        if(took){
            q38_ple_pref_clear(m);   /* consumed, as q38_layer_forward does */
        } else {
            free(chain_logit); chain_logit=NULL;
            q38cc_cpu_step(m,pos_base);
            q38_embed_batch(m,ids,S,pos_base,hyper,0,0);
        }
    }
#endif
    if(!chain_logit){
#ifdef Q38_METAL
    if(first==0)first=q38_metal_decode(m,hyper,ids,S,pos_base,0,c->layers);   /* the layers it ran on the GPU */
#endif
    for(int i=first;i<c->layers;i++){
        /* stopped before layer i: kv_len and the kv_prefix record are left as they were,
         * the K/V rows written so far are a stale tail, and the caller puts the recurrent
         * state back */
        if(coli_prompt_break()){   /* prompt_break.h: set by q38_serve_prefill only */
            free(hyper);free(mixed);free(inject);free(block);
            q38_ple_pref_clear(m);
            if(streams)*streams=NULL;
            return NULL;
        }
        q38_layer_forward(m,i,hyper,ids,S,pos_base,mixed,inject,block);
    }
    q38_gr_read(m,&m->final_gr,hyper,S,mixed,NULL);
    }
    m->kv_len=pos_base+S;
    /* Rewinding and writing a shorter branch invalidates its old tail. */
    if(m->kvp.len>pos_base)m->kvp.len=pos_base;
#ifdef COLI_CUDA
    /* DFlash2's drafter: the chain put this forward's rows in its cache (df_ctx) when it ran them all */
    if(g_q38_df.on)df_note(&g_q38_df,ids,S,pos_base,m->kvp.fed,m->kvp.len);
#endif
    kv_prefix_record(&m->kvp,ids,pos_base,S);
    if(m->vis_map && m->vis_rows_n>0)kv_prefix_taint(&m->kvp);
    float *logit;
    if(chain_logit)logit=chain_logit; else
    logit=falloc((int64_t)nlogits*c->vocab);
    double phase_started=now_s();
    /* Lettura del prefill: la posizione p predice il token p+1. Il primo token
     * fresco lo predice la fotografia del prefisso, quando c'e. Pagata solo da
     * chi ha chiesto il canale. */
    if(g_echo_k>0&&g_echo_id&&S>0){
        if(g_echo_pin_logit)
            q38_echo(g_echo_id,pos_base,ids[0],g_echo_pin_logit,c->vocab,g_echo_k);
        float *elog=logit;
        if(chain_logit)elog=falloc(c->vocab);   /* logit already holds the chain's last rows */
        for(int p=0;p+1<S;p++){
            q38_weight_matmul(elog,mixed+(int64_t)p*H,&m->lm_head,1,H,c->vocab);
            q38_echo(g_echo_id,pos_base+p+1,ids[p+1],elog,c->vocab,g_echo_k);
        }
        if(elog!=logit)free(elog);
    }
    if(!chain_logit)
    q38_weight_matmul(logit,mixed+(int64_t)(S-nlogits)*H,&m->lm_head,nlogits,H,c->vocab);
    q38_tm_add(m,Q38_TM_LM_HEAD,phase_started);
    if(streams)*streams=hyper; else free(hyper);
    free(mixed);free(inject);free(block);return logit;
}

/* ---- several conversations at once (KV_SLOTS>1, qwen38.c's serve_mux) -------
 * Each conversation owns a Q38Seq: its K, V and indexer rows, its DeltaNet state,
 * its PLE history and ring, its record of the tokens its rows hold. The Model holds
 * the conversation a prefill runs on (q38_seq_swap trades it for a parked one); a
 * decode step parks them all and runs one forward over a row of each
 * (q38_forward_rows). The MTP head stays unloaded and nothing drafts: speculation
 * follows one sequence. */
static void q38_seq_swap(Model *m,Q38Seq *q) {
#define Q38_SEQ_SWAP(T,a,b) do{T t_=(a);(a)=(b);(b)=t_;}while(0)
    Q38_SEQ_SWAP(Q38Kv**,m->K,q->K); Q38_SEQ_SWAP(Q38Kv**,m->V,q->V); Q38_SEQ_SWAP(float**,m->IK,q->IK);
    Q38_SEQ_SWAP(Q38PkCache*,m->qsa_pk,q->qsa_pk);   /* the pooled keys travel with their IK rows */
    Q38_SEQ_SWAP(float**,m->DN_rec,q->DN_rec); Q38_SEQ_SWAP(float**,m->DN_conv,q->DN_conv);
    Q38_SEQ_SWAP(int,m->kv_len,q->kv_len); Q38_SEQ_SWAP(kv_prefix,m->kvp,q->kvp);
    Q38_SEQ_SWAP(int64_t*,m->ple_history,q->ple_history);
    Q38_SEQ_SWAP(float*,m->PLE_conv_state,q->PLE_conv_state);
    Q38_SEQ_SWAP(int,m->ple_history_len,q->ple_history_len);
#undef Q38_SEQ_SWAP
}

/* A conversation's state of its own, the shape the Model's has (q38_alloc_state,
 * ensure_kv): 0 when out of memory, with what was allocated freed. */
static void q38_seq_free(Model *m,Q38Seq *q);
static int q38_seq_alloc(Model *m,Q38Seq *q) {
    Cfg *c=&m->c; memset(q,0,sizeof *q);
    q->K=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*)); q->V=(Q38Kv**)calloc((size_t)c->layers+1,sizeof(Q38Kv*));
    q->IK=(float**)calloc((size_t)c->layers+1,sizeof(float*));
    q->DN_rec=(float**)calloc((size_t)c->layers,sizeof(float*)); q->DN_conv=(float**)calloc((size_t)c->layers,sizeof(float*));
    int ok=q->K&&q->V&&q->IK&&q->DN_rec&&q->DN_conv&&kv_prefix_alloc(&q->kvp,m->kv_cap);
    for(int i=0;ok&&i<c->layers;i++){
        if(c->is_attn[i]){
            size_t kv=(size_t)c->kv_heads*m->kv_cap*c->head_dim;
            q->K[i]=q38_kv_alloc(kv); q->V[i]=q38_kv_alloc(kv);
            q->IK[i]=(float*)malloc((size_t)m->kv_cap*c->idx_dim*sizeof(float));
            ok=q->K[i]&&q->V[i]&&q->IK[i];
        } else if(i>=m->range_begin&&i<m->range_end){
            q->DN_rec[i]=(float*)calloc((size_t)c->dn_vheads*c->dn_kdim*c->dn_vdim,sizeof(float));
            q->DN_conv[i]=(float*)calloc((size_t)c->dn_conv_dim*(c->dn_convk-1),sizeof(float));
            ok=q->DN_rec[i]&&q->DN_conv[i];
        }
    }
    if(ok&&c->ple_layer>=m->range_begin&&c->ple_layer<m->range_end){
        q->ple_history=(int64_t*)calloc(2,sizeof(int64_t));
        q->PLE_conv_state=(float*)calloc((size_t)c->hc_width*(c->ple_convk-1)*c->ngram_size,sizeof(float));
        ok=q->ple_history&&q->PLE_conv_state;
    }
    if(!ok){q38_seq_free(m,q);return 0;}
    return 1;
}
static void q38_seq_free(Model *m,Q38Seq *q) {
    for(int i=0;i<m->c.layers;i++){
#ifdef Q38_METAL
        if(q->K)q38m_forget(q->K[i]); if(q->V)q38m_forget(q->V[i]);
        if(q->DN_rec)q38m_forget(q->DN_rec[i]); if(q->DN_conv)q38m_forget(q->DN_conv[i]);
#endif
        if(q->K)free(q->K[i]); if(q->V)free(q->V[i]); if(q->IK)free(q->IK[i]);
        if(q->DN_rec)free(q->DN_rec[i]); if(q->DN_conv)free(q->DN_conv[i]);
    }
    free(q->K);free(q->V);free(q->IK);free(q->DN_rec);free(q->DN_conv);
    q38_qsa_pk_free(&q->qsa_pk,m->c.layers);
    kv_prefix_free(&q->kvp); free(q->ple_history); free(q->PLE_conv_state);
    memset(q,0,sizeof *q);
}

/* One decode step of several conversations: row s is the token ids[s] at
 * rows[s].pos of the conversation rows[s].seq, every conversation parked. The
 * dense matrices, the routed experts, the residual reads and lm_head run once
 * over the S rows; the attention, DeltaNet and PLE read and write each row's own
 * conversation (m->mux_rows). The CPU kernels give a row the same bits whatever S
 * is (as a verify's rows, below), so each conversation gets the logits it would
 * alone. Decode rows are never an image's. S rows of logits come back. */
static float *q38_forward_rows(Model *m,const Q38Row *rows,const int *ids,int S) {
#ifdef COLI_CUDA
    g_q38_df.len=0;   /* DFlash2's drafter keeps one conversation's rows: several in a step leave it none */
#endif
    Cfg *c=&m->c;int H=c->hidden,W=c->hc_width,C=c->hc_count;
    m->timers.forwards++;
    g_q38_rb_decode=1;   /* Q38_ROUTE_BIAS: every row is a conversation's next token */
    m->mux_rows=rows;
    float *hyper=falloc((int64_t)S*W);
    q38_ple_prefetch(m,ids,S);
    for(int s=0;s<S;s++){
        if(ids[s]<0||ids[s]>=c->vocab){fprintf(stderr,"token id %d outside vocabulary\n",ids[s]);exit(1);}
        float *e=hyper+(int64_t)s*W;
        q38_weight_row(&m->embed,ids[s],e);
        for(int b=1;b<C;b++)memcpy(e+(int64_t)b*H,e,(size_t)H*sizeof(float));
    }
    float *mixed=falloc((int64_t)S*H),*inject=falloc((int64_t)S*C),*block=falloc((int64_t)S*H);
    for(int i=0;i<c->layers;i++)
        q38_layer_forward(m,i,hyper,ids,S,0,mixed,inject,block);
    q38_gr_read(m,&m->final_gr,hyper,S,mixed,NULL);
    m->mux_rows=NULL;
    for(int s=0;s<S;s++){
        Q38Seq *q=rows[s].seq;
        q->kv_len=rows[s].pos+1;
        if(q->kvp.len>rows[s].pos)q->kvp.len=rows[s].pos;
        kv_prefix_record(&q->kvp,ids+s,rows[s].pos,1);
    }
    float *logit=falloc((int64_t)S*c->vocab);
    double phase_started=now_s();
    q38_weight_matmul(logit,mixed,&m->lm_head,S,H,c->vocab);
    q38_tm_add(m,Q38_TM_LM_HEAD,phase_started);
    free(hyper);free(mixed);free(inject);free(block);
    return logit;
}

/* ---- the MTP head (Q38_MTP=1) ---------------------------------------------
 * The checkpoint carries one more decoder layer under mtp.*, trained to read
 * the model's state at position p together with the token at p+1 and to say
 * what comes at p+2. Everything it computes is a block this engine already
 * runs for the model's own layers and checks against the oracle: the decoder
 * layer is q38_layer_forward at index c.layers (an attention layer:
 * q38_attention with its own K/V/indexer rows and RoPE base, then q38_moe
 * with its own router, shared expert and routed experts), its four streams
 * leave through a GatedResidual of its own, mtp.hyper_connection_mixer, read
 * by q38_gr_read exactly as q38_forward reads final_gr, and the shared
 * lm_head gives the logits. The token at p+1 enters through the model's
 * embedding (q38_embed_row); the head has none of its own.
 *
 * What the tensors leave open is how the two inputs become the four streams
 * that layer reads. The model's streams at p (the 4 x hidden that the final
 * mixer reads) meet pre_fc_norm_hidden [4*hidden] and fc_hidden
 * [hidden, hidden]; the token's embedding meets pre_fc_norm_embedding
 * [hidden] and fc_embedding [hidden, hidden]. Two square projections add (a
 * single fc over the concatenation [e; h] is the same sum split in two), and
 * the sum is a stream: fc_hidden maps each of the four streams and
 * fc_embedding(norm(e)) is added to all four, as q38_forward puts a token's
 * embedding in all four streams. What the shapes do not say is how
 * pre_fc_norm_hidden [4*hidden] groups its input; Q38_MTP_WIRING picks:
 *   b  (default) a norm per stream: q38_rms0 over each hidden-wide stream
 *      with its slice of the weight, the grouping hc_norm has in
 *      q38_gr_read;
 *   a  one norm over the whole 4*hidden vector, the way
 *      pre_fc_norm_embedding normalizes its input.
 * The output is the same whichever is chosen (the verify decides every
 * token); only how often a draft is right differs, and only the trained
 * weights can say which reading they were trained with. Measured on the
 * release (docs/qwen38.md), b accepts 94-96% of the drafts and a 85-92%.
 * A third reading, the normalized streams averaged into one vector before a
 * single fc_hidden, accepted 63-78% and is gone. Each norm is zero-centered
 * (q38_rms0) like every Qwen4-Exp text RMSNorm but DeltaNet's gated one;
 * q38_mtp_attach prints the mean of each norm weight, which on the release
 * are -0.76, -0.33 and 3.79 (embedding, hidden, mixer): far from the 1 a
 * plain norm's weights start from. The pair (streams at p, token at
 * p+1) is the head's row p: its K/V row and its RoPE position are p.
 * Counting it at p+1 instead would change no score beyond rounding, since
 * RoPE and the indexer's block scores depend on distances only.
 *
 * The head's KV rows hold verified pairs only, so it reads a row of the
 * model's streams once the token after that row is known: the last row of a
 * forward waits in mtp_pend, a draft runs the pending rows with the token
 * the caller just picked, and the rows of a verify wait until the caller's
 * next pick settles which of them stand. */

/* Q38_MTP_FORCE (tests): 'r' rejects every draft, a right one too, so the
 * rollback runs on every token; 'a' drafts the reference's next token
 * (ref.json, g_q38_mtp_oracle) so every draft is accepted; 'm' alternates a
 * reference draft with a wrong one. The head still runs in every mode. */
static const int *g_q38_mtp_oracle; static int g_q38_mtp_oracle_n;
static FILE *g_q38_mtp_dump;   /* Q38_MTP_DUMP=<file>: per draft, the head's row, its token and its logits (tests) */

/* The four streams the head's layer starts from, for S pairs: row s pairs
 * the model's streams at pos_base+s with the token next[s] at pos_base+s+1. */
static void q38_mtp_input(Model *m,const float *streams,const int *next,int S,int pos_base,float *hyper) {
    Cfg *c=&m->c; int H=c->hidden,W=c->hc_width,C=c->hc_count;
    float *en=falloc((int64_t)S*H),*fe=falloc((int64_t)S*H),*row=falloc(H),*hn=falloc((int64_t)S*W);
    for(int s=0;s<S;s++){
        q38_embed_row(m,next[s],pos_base+s+1,row);
        q38_rms0(en+(int64_t)s*H,row,m->mtp_norm_emb,H,c->eps);
    }
    q38_dense_matmul(m,fe,en,&m->mtp_fc_emb,S,H,H);
    for(int s=0;s<S;s++){
        const float *x=streams+(int64_t)s*W; float *y=hn+(int64_t)s*W;
        if(m->mtp_wiring==Q38_MTP_WHOLE_NORM) q38_rms0(y,x,m->mtp_norm_hid,W,c->eps);
        else for(int b=0;b<C;b++)
            q38_rms0(y+(int64_t)b*H,x+(int64_t)b*H,m->mtp_norm_hid+(int64_t)b*H,H,c->eps);
    }
    /* fc_hidden on every stream: S rows of four streams are S*C rows of hidden */
    float *fh=falloc((int64_t)S*W);
    q38_dense_matmul(m,fh,hn,&m->mtp_fc_hid,S*C,H,H);
    for(int s=0;s<S;s++)for(int b=0;b<C;b++)for(int d=0;d<H;d++)
        hyper[(int64_t)s*W+(int64_t)b*H+d]=fh[(int64_t)s*W+(int64_t)b*H+d]+fe[(int64_t)s*H+d];
    free(fh);free(en);free(fe);free(row);free(hn);
}

static int q38_argmax(const float *lo,int V) {
    int best=0;float value=lo[0];
    for(int i=1;i<V;i++)if(lo[i]>value){value=lo[i];best=i;}
    return best;
}

/* y[j] is the score of token ids[j] for the row x, read from the int8 rows of the head by id:
 * the value q38_weight_matmul gives for that row of the lm_head. */
static void q38_head_scores(float *y,const float *x,const Q38Weight *head,const int *ids,int n) {
    int I=head->cols;
    int8_t *xq=(int8_t*)malloc((size_t)I);
    if(!xq){fprintf(stderr,"OOM activation quantization\n");exit(1);}
    float sx=dense_act_i8(x,I,xq,NULL);
#ifdef IDOT_R16
    if(head->q8r16) matmul_q_idot_rows_r16(y,xq,sx,head->q8,head->q8sc,ids,n,I);
    else
#endif
    matmul_q_idot_rows(y,xq,sx,head->q8,head->q8sc,ids,n,I);
    free(xq);
}

/* The draft for the mixed row: the best token of the draft list (the lower id on a tie, like
 * q38_argmax), or the best token of the logits of the whole vocabulary (q38_draft_logits) when
 * there is no list. A token missing from the list costs a rejected draft at most, because the
 * verify step checks every token. */
/* The probability the head gives its pick: softmax over the scores it had, the ones within
 * 20 of the best (the rest add under 2e-9 each) -- the per-draft estimate the verify's
 * depth is picked from (spec_gate_pick_p) */
static float q38_draft_p(const float *l,int n,int best) {
    float mx=l[best];double s=0.0;
    for(int i=0;i<n;i++){float d=l[i]-mx;if(d>-20.0f)s+=exp((double)d);}
    return s>0.0?(float)(1.0/s):0.0f;
}
static int q38_mtp_best_token(Model *m,const float *mixed,SpecQ *q,int drawn,float temp,float top_p) {
    Cfg *c=&m->c;DraftVocab *v=m->draft_vocab;
#ifdef COLI_VULKAN
    if(g_vk_chain)v=NULL;   /* the chain's device scores the whole vocabulary (q38c_draft_logits): the list is for the CPU */
#endif
    if(v&&!m->lm_head.q8)v=NULL;   /* the list was made for the CUDA chain's card: the CPU scores the whole vocabulary */
    int pick;
    if(v){
        float *score=falloc(v->list_n);
        q38_head_scores(score,mixed,&m->lm_head,v->list,v->list_n);
        pick=v->list[0];float best=score[0];int at=0;
        for(int j=1;j<v->list_n;j++)
            if(score[j]>best||(score[j]==best&&v->list[j]<pick)){best=score[j];pick=v->list[j];at=j;}
        m->mtp_p=q38_draft_p(score,v->list_n,at);
        if(q){
            specq_from_logits(q,score,v->list_n,temp,top_p,SPEC_Q_MAX);
            for(int j=0;j<q->n;j++) q->id[j]=v->list[q->id[j]];
            if(drawn) pick=specq_draw(q,q38_rand01());
        }
        free(score);
        return pick;
    }
    float *logit=falloc(c->vocab);
    q38_draft_logits(m,logit,mixed);
    pick=q38_argmax(logit,c->vocab);
    m->mtp_p=q38_draft_p(logit,c->vocab,pick);
    if(q){
        specq_from_logits(q,logit,c->vocab,temp,top_p,SPEC_Q_MAX);
        if(drawn) pick=specq_draw(q,q38_rand01());
    }
    free(logit);
    return pick;
}

/* The start of a Q38_MTP_DUMP record: the position of the head's last row and the token
 * that follows it. The logits of the whole vocabulary come after it. */
typedef struct { int32_t row, token; } Q38MtpDumpRow;

/* Writes the record of a draft: the logits of the whole vocabulary for its row. */
static void q38_mtp_dump_record(const Model *m,const float *logit,Q38MtpDumpRow at) {
    if(fwrite(&at,sizeof at,1,g_q38_mtp_dump)!=1||
       fwrite(logit,sizeof(float),(size_t)m->c.vocab,g_q38_mtp_dump)!=(size_t)m->c.vocab){
        fprintf(stderr,"Q38_MTP_DUMP: write failed\n");exit(1);
    }
}

/* The record of a draft made on the CPU, with the logits q38_mtp_best_token reads. */
static void q38_mtp_dump_logits(Model *m,const float *mixed,Q38MtpDumpRow at) {
    float *logit=falloc(m->c.vocab);
    q38_draft_logits(m,logit,mixed);
    q38_mtp_dump_record(m,logit,at);
    free(logit);
}

/* The head over S pairs at rows pos_base..pos_base+S-1: their K/V/indexer
 * rows enter its attention and, with `draft`, the draft for the last row comes
 * back through the head's mixer and lm_head; with `hidden`, the last row's
 * four streams as the head's layer leaves them (what a deeper draft reads in
 * place of the model's). Rows go in bounded chunks so a long prompt's pairs
 * do not need a prompt-sized workspace; the head's attention is causal, so
 * chunking changes no result. */
static void q38_mtp_rows(Model *m,const float *streams,const int *next,int S,int pos_base,int *draft,
                         float *hidden,SpecQ *q,int drawn,float temp,float top_p) {
    Cfg *c=&m->c; int H=c->hidden,W=c->hc_width,C=c->hc_count;
#ifdef COLI_VULKAN
    float *logit=draft?falloc(c->vocab):NULL;
    int ran=q38c_mtp_rows(m,streams,next,S,pos_base,logit,hidden,1);   /* the dense chain runs the head's layer */
    if(ran&&draft){
        *draft=q38_argmax(logit,c->vocab);
        m->mtp_p=q38_draft_p(logit,c->vocab,*draft);
        if(q){specq_from_logits(q,logit,c->vocab,temp,top_p,SPEC_Q_MAX);if(drawn)*draft=specq_draw(q,q38_rand01());}
        if(g_q38_mtp_dump)q38_mtp_dump_record(m,logit,(Q38MtpDumpRow){pos_base+S-1,next[S-1]});
    }
    free(logit);
    if(ran)return;
    q38c_mtp_host(m,pos_base);   /* the head's rows from here are the host's: the device's mirror behind them */
#endif
#ifdef COLI_CUDA
    if(!g_q38_mtp_dump&&q38cc_mtp_gpu_active(m)){
        if(!draft&&q38cc_mtp_gpu_rows(m,streams,next,S,pos_base,NULL,hidden,NULL,NULL,0.f,0.f,1)) return;
        if(draft&&!q&&q38cc_mtp_gpu_rows(m,streams,next,S,pos_base,NULL,hidden,draft,NULL,0.f,0.f,1)) return;
        if(draft&&q&&temp>0.f&&top_p>0.f&&top_p<1.f&&
           q38cc_mtp_gpu_rows(m,streams,next,S,pos_base,NULL,hidden,NULL,q,temp,top_p,1)){
            *draft=drawn?specq_draw(q,q38_rand01()):q->id[0];
            return;
        }
    }
    {   /* the CUDA chain runs the head's layer */
        float *lc=draft?falloc(c->vocab):NULL;
        int pk=-1;float pp=0.f;
        int rc=q38cc_mtp_rows(m,streams,next,S,pos_base,lc,hidden,1,draft&&!g_q38_mtp_dump?&pk:NULL,&pp);
        if(rc==2&&draft){*draft=pk;m->mtp_p=pp;if(q)specq_point(q,pk);}   /* the draft list scored on the card */
        else if(rc&&draft){
            *draft=q38_argmax(lc,c->vocab);
            m->mtp_p=q38_draft_p(lc,c->vocab,*draft);
            if(q){specq_from_logits(q,lc,c->vocab,temp,top_p,SPEC_Q_MAX);if(drawn)*draft=specq_draw(q,q38_rand01());}
            if(g_q38_mtp_dump)q38_mtp_dump_record(m,lc,(Q38MtpDumpRow){pos_base+S-1,next[S-1]});
        }
        free(lc);
        if(rc)return;
        q38cc_mtp_host(m,pos_base);
        q38cc_streams_host(m,streams,S+1);   /* the rows the chain left on the card, for the head on the host */
    }
#endif
    int cap=q38_bounded_prefill_rows(S,0,(uint64_t)(3*W+2*H+C)*sizeof(float));
    float *hyper=falloc((int64_t)cap*W),*mixed=falloc((int64_t)cap*H);
    float *inject=falloc((int64_t)cap*C),*block=falloc((int64_t)cap*H);
    for(int base=0;base<S;base+=cap){
        int rows=S-base<cap?S-base:cap;
        q38_mtp_input(m,streams+(int64_t)base*W,next+base,rows,pos_base+base,hyper);
#ifdef Q38_METAL
        if(q38_metal_decode(m,hyper,next+base,rows,pos_base+base,c->layers,c->layers+1)<=c->layers)
#endif
        q38_layer_forward(m,c->layers,hyper,next+base,rows,pos_base+base,mixed,inject,block);
        m->mtp_len=pos_base+base+rows;
        if(hidden&&base+rows==S)memcpy(hidden,hyper+(int64_t)(rows-1)*W,(size_t)W*sizeof(float));
        if(draft&&base+rows==S){
            double started=now_s();
            q38_gr_read(m,&m->mtp_mixer,hyper+(int64_t)(rows-1)*W,1,mixed,NULL);
            *draft=q38_mtp_best_token(m,mixed,q,drawn,temp,top_p);
            q38_tm_add(m,Q38_TM_LM_DRAFT,started);
            if(g_q38_mtp_dump)q38_mtp_dump_logits(m,mixed,(Q38MtpDumpRow){pos_base+S-1,next[S-1]});
        }
    }
    free(hyper);free(mixed);free(inject);free(block);
}

/* The pending rows meet their next token: the head reads them (each but the
 * last with the token already known in mtp_pend_tok, the last with `tok`). */
static void q38_mtp_take_pending(Model *m,int tok,int *draft,float *hidden,SpecQ *q,int drawn,float temp,float top_p) {
    int next[Q38_SPEC_ROWS],n=m->mtp_pend_n;
    for(int j=0;j+1<n;j++)next[j]=m->mtp_pend_tok[j];
    next[n-1]=tok;
    q38_mtp_rows(m,m->mtp_pend,next,n,m->mtp_len,draft,hidden,q,drawn,temp,top_p);
    m->mtp_pend_n=0;
}

/* After a forward fed ids[0..S) at pos_base (step()): the pairs it completes
 * go into the head -- the pending rows with ids[0], then rows 0..S-2 with
 * ids[1..S-1] -- and row S-1 waits for the token after it. A forward that
 * does not continue the head's rows (a rewind no restore accompanied) stops
 * the head until the next reset or restore: it cannot draft past rows it
 * never read. */
static void q38_mtp_feed(Model *m,const int *ids,int S,int pos_base,const float *streams) {
    int W=m->c.hc_width;
    if(m->mtp_len+m->mtp_pend_n>pos_base){
        m->mtp_pend_n=0;
        if(m->mtp_len>pos_base-1)m->mtp_len=pos_base>0?pos_base-1:0;
#ifdef COLI_CUDA
        q38cc_mtp_gpu_sync_len(m);
#endif
    }
    if(m->mtp_pend_n&&m->mtp_len+m->mtp_pend_n==pos_base)q38_mtp_take_pending(m,ids[0],NULL,NULL,NULL,0,0.f,1.f);
    if(m->mtp_len!=pos_base){m->mtp_pend_n=0;return;}
    if(S>1)q38_mtp_rows(m,streams,ids+1,S-1,pos_base,NULL,NULL,NULL,0,0.f,1.f);
    memcpy(m->mtp_pend,streams+(int64_t)(S-1)*W,(size_t)W*sizeof(float));
    m->mtp_pend_n=1;
}

/* The draft made by the head for the token after `tok`, which is about to be fed at
 * `pos`: the pending rows take `tok`, and `hidden` gets the streams of the last row.
 * -1 when the head has not read up to pos.
 * q != NULL (a sampled request): the head's distribution at the request's temperature and
 * nucleus goes to *q, and with drawn the draft is drawn from it (spec_exact.h); without,
 * the draft stays the argmax and *q only feeds the rule gate. */
static int q38_mtp_draft(Model *m,int tok,int pos,float *hidden,SpecQ *q,int drawn,float temp,float top_p) {
    if(!m->mtp_pend_n||m->mtp_len+m->mtp_pend_n!=pos)return -1;
    int draft;
    q38_mtp_take_pending(m,tok,&draft,hidden,q,drawn,temp,top_p);
    return draft;
}

/* A deeper draft: the head runs one more row past its settled ones, on its own
 * streams of the row before (`hidden`, standing in for the model's, which only
 * the verify computes) with the draft just proposed, at head row `row`. Its
 * K/V/indexer row there is a tail: the settled pair the head reads at that row
 * once the verify has run overwrites it before anything reads past it.
 * mtp_len stays where the settled rows end; `hidden` becomes this row's
 * streams, for the draft after. */
static int q38_mtp_draft_more(Model *m,float *hidden,int tok,int row,SpecQ *q,int drawn,float temp,float top_p) {
    Cfg *c=&m->c; int H=c->hidden,W=c->hc_width,C=c->hc_count;
#ifdef COLI_VULKAN
    {   /* the dense chain runs the head's layer: its tail row at `row`, hidden in and out */
        float *lo=falloc(c->vocab);
        if(q38c_mtp_rows(m,hidden,&tok,1,row,lo,hidden,0)){
            int d=q38_argmax(lo,c->vocab);m->mtp_p=q38_draft_p(lo,c->vocab,d);
            if(q){specq_from_logits(q,lo,c->vocab,temp,top_p,SPEC_Q_MAX);if(drawn)d=specq_draw(q,q38_rand01());}
            free(lo);return d;
        }
        free(lo);
        q38c_mtp_host(m,row);
    }
#endif
#ifdef COLI_CUDA
    if(q38cc_mtp_gpu_active(m)){
        if(!q){
            int draft=-1;
            if(q38cc_mtp_gpu_rows(m,hidden,&tok,1,row,NULL,hidden,&draft,NULL,0.f,0.f,0)) return draft;
        } else if(temp>0.f&&top_p>0.f&&top_p<1.f&&q38cc_mtp_gpu_rows(m,hidden,&tok,1,row,NULL,hidden,NULL,q,temp,top_p,0)){
            return drawn?specq_draw(q,q38_rand01()):q->id[0];
        } else {
            float *lo=falloc(c->vocab);
            if(q38cc_mtp_gpu_rows(m,hidden,&tok,1,row,lo,hidden,NULL,NULL,0.f,0.f,0)){
                int d=q38_argmax(lo,c->vocab);m->mtp_p=q38_draft_p(lo,c->vocab,d);
                specq_from_logits(q,lo,c->vocab,temp,top_p,SPEC_Q_MAX);
                if(drawn)d=specq_draw(q,q38_rand01());
                free(lo);return d;
            }
            free(lo);
        }
    }
    {   /* the CUDA chain runs the head's layer: its tail row at `row`, hidden in and out */
        float *lo=falloc(c->vocab);
        int pk=-1;float pp=0.f;
        int rc=q38cc_mtp_rows(m,hidden,&tok,1,row,lo,hidden,0,&pk,&pp);
        if(rc==2){m->mtp_p=pp;if(q)specq_point(q,pk);free(lo);return pk;}   /* the draft list scored on the card */
        if(rc){
            int d=q38_argmax(lo,c->vocab);m->mtp_p=q38_draft_p(lo,c->vocab,d);
            if(q){specq_from_logits(q,lo,c->vocab,temp,top_p,SPEC_Q_MAX);if(drawn)d=specq_draw(q,q38_rand01());}
            free(lo);return d;
        }
        free(lo);
        q38cc_mtp_host(m,row);
    }
#endif
    float *hyper=falloc(W),*mixed=falloc(H),*inject=falloc(C),*block=falloc(H);
    q38_mtp_input(m,hidden,&tok,1,row,hyper);
#ifdef Q38_METAL
    if(q38_metal_decode(m,hyper,&tok,1,row,c->layers,c->layers+1)<=c->layers)
#endif
    q38_layer_forward(m,c->layers,hyper,&tok,1,row,mixed,inject,block);
    memcpy(hidden,hyper,(size_t)W*sizeof(float));
    double started=now_s();
    q38_gr_read(m,&m->mtp_mixer,hyper,1,mixed,NULL);
    int draft=q38_mtp_best_token(m,mixed,q,drawn,temp,top_p);
    q38_tm_add(m,Q38_TM_LM_DRAFT,started);
    free(hyper);free(mixed);free(inject);free(block);
    return draft;
}

static float *step(Model *m,const int *ids,int S,int pos_base) {
    float *streams=NULL;
    double tf=now_s();
    if(S>8)q38_pf_mark("step",pos_base,S);
#ifdef COLI_CUDA
    g_q38cc_streams_lazy=m->mtp!=0;   /* the streams' only reader is q38_mtp_feed, next */
#endif
    float *logit=q38_forward(m,ids,S,pos_base,1,m->mtp?&streams:NULL);
#ifdef COLI_CUDA
    g_q38cc_streams_lazy=0;
#endif
    double tm=now_s();
    if(S>8)q38_pf_mark("forward done",pos_base,S);
    if(logit&&streams){q38_mtp_feed(m,ids,S,pos_base,streams);if(S>8)q38_pf_mark("mtp feed done",pos_base,S);}
#ifdef COLI_CUDA
    q38cc_streams_drop(m);
#endif
    free(streams);
    if(S>8)Q38_PFP("step rows %d at %d: forward %.1f ms, mtp feed %.1f ms\n",S,pos_base,(tm-tf)*1e3,(now_s()-tm)*1e3);
    if(!logit)return NULL;   /* g_q38_breaker stopped it */
    return logit;
}

/* ---- speculative decoding: MTP drafts and prompt lookup -------------------
 * colibri.c's DRAFT loop on a model with recurrent state. The caller asks for
 * the logits that follow the token it just picked (q38_spec_step); a draft
 * source proposes up to five tokens after it -- the MTP head (Q38_MTP=1) up to
 * three, the first from the model's streams and each next one from the head's
 * own streams of the row before (q38_mtp_draft_more), or prompt lookup
 * (COLI_LOOKUP=1) the tokens that followed the last n-gram where it occurred
 * before (spec_draft.h) -- and one forward over the token and its k drafts
 * (the verify, S = k+1 rows) returns the first row's logits as step() would
 * and keeps the others. The caller's next picks settle the drafts one at a
 * time: a pick equal to the next draft is answered with that draft's row and
 * no forward; the first pick that differs undoes the rows after the ones that
 * stood. The DeltaNet and PLE state go back to the copy the verify took after
 * its last standing row (q38_deltanet and q38_ple copy it after each of the
 * first snap_rows rows, row r into slot r; the rollback swaps pointers),
 * kv_len and the kv_prefix record go back to it, and the attention and
 * indexer rows past it are a stale tail the next forward overwrites, as every
 * rewind here treats them. The head's own rows never need undoing: it reads
 * settled rows only, and the rows its deeper drafts write past them are such
 * a tail too.
 *
 * Every verify row is computed the way a decode step computes it (the CPU
 * kernels give a row the same bits whatever S is; device matrices run row by
 * row, see q38_weight_matmul), so the logits the caller sees, and its picks,
 * are those of plain decoding, greedy or sampled: no draft reaches the
 * sampler, and a sample that equals one is simply an accepted draft. The one
 * exception is the CUDA expert tier, whose float order already depends on
 * which experts are resident when, with drafts or without.
 *
 * How many drafts: Q38_MTP_DRAFTS (1..3, default Model.mtp_drafts) fixes the head's;
 * 0 lets the gate pick 0..3 from the measured acceptance per draft position and the
 * measured cost of a verify by its rows (spec_draft.h). Lookup drafts are
 * always gated (COLI_SPEC_GATE=0 drafts every proposal in full: tests). With
 * both sources a verify carries the proposal whose expected tokens per unit of
 * time is higher, the longer one on a tie. */
typedef struct {
    int on, force, force_row;    /* MTP drafting; Q38_MTP_FORCE's mode letter (or 0) and its row */
    int depth;                   /* Q38_MTP_DRAFTS: drafts per verify, 0 = the gate picks 1..3 */
    int lookup, lookup_max;      /* COLI_LOOKUP: prompt-lookup drafts, up to COLI_LOOKUP_DRAFTS */
    int lk_force, lk_force_row;  /* COLI_LOOKUP_FORCE (tests): the oracle's tokens as the proposal */
    int *hist, hist_n, hist_cap; /* the tokens fed so far and the one about to be: what lookup searches */
    SpecGate gate;
    /* a verify whose rows past the first await the caller's picks: rows
     * 0..ahead_n-1 at ahead_pos.., ids[] their tokens, ahead_i the next row to
     * hand out (its draft ids[ahead_i] must be the caller's pick) */
    int ahead_n, ahead_i, ahead_pos, ahead_src, head_ok;
    int pstep;                   /* Q38_MTP_PSTEP: the verify's depth from the drafts' own probabilities */
    float ahead_p[Q38_SPEC_ROWS];/* those probabilities, for the gate once the verify is judged */
    int ids[Q38_SPEC_ROWS];
    float *ahead_logit, *ahead_streams;
    uint64_t drafts, accepted, forwards, tokens;   /* the MTP head's drafts (the report's counts) */
    uint64_t verifies;                             /* the MTP head's verifies */
    uint64_t lk_drafts, lk_accepted, lk_verifies;  /* prompt lookup's */
    uint64_t depth_prop[Q38_SPEC_ROWS], depth_hit[Q38_SPEC_ROWS];   /* MTP drafts by position */
    int ended_ahead;             /* the generation ended with a verify's rows unconsumed (undone) */
    /* greedy: the caller's pick is the argmax of the logits q38_spec_step returns, and it reads
     * nothing else of them (temperature 0, no logprobs): the step may then return a buffer
     * without them, its pick in next_tok (the CUDA chain picks a verify's rows on the card,
     * q38cc_greedy_ok, and the host copies and scans none); next_tok -1: the logits are there.
     * ahead_tok: a greedy verify's picks past its first row (its ahead_logit NULL) */
    int greedy, next_tok;
    int ahead_tok[Q38_SPEC_ROWS];
    /* Q38_GPU_SAMPLE: sampled row's nucleus candidates kept on the card (cc_sample_rows) */
    int card, card_valid, card_row;
    Model *card_m;
    unsigned long long card_seq;
    float card_t, card_p;
    /* sampled requests (spec_exact.h): the caller's temperature and nucleus, set before
     * each step; the verify's MTP/DFlash2 drafts' q, whether they were drawn from it, and
     * whether q describes them (not under a forced mode, which replaces the drafts) */
    float temp, top_p;
    SpecQ q[Q38_SPEC_ROWS];
    int drawn, q_ok;
} Q38Spec;

/* The rule the MTP drafts of sampled requests are settled with, for the process
 * (COLI_SPEC_SOFT, default auto): it learns across requests. */
static SpecSoftGate g_q38_soft; static int g_q38_soft_ready=0;

/* Copy slots for a verify of up to rows+1 rows: allocated the first time they are
 * needed, kept for the model's life. 0 = out of memory (the caller drafts less). */
static int q38_spec_alloc(Model *m,int rows) {
    Cfg *c=&m->c;
    if(rows>Q38_SPEC_SNAPS)rows=Q38_SPEC_SNAPS;
    for(int s=m->snap_slots;s<rows;s++){
        m->snap_rec[s]=(float**)calloc((size_t)c->layers,sizeof(float*));
        m->snap_conv[s]=(float**)calloc((size_t)c->layers,sizeof(float*));
        if(!m->snap_rec[s]||!m->snap_conv[s])goto refused;
        for(int i=0;i<c->layers;i++)if(!c->is_attn[i]){
            m->snap_rec[s][i]=(float*)malloc((size_t)c->dn_vheads*c->dn_kdim*c->dn_vdim*sizeof(float));
            m->snap_conv[s][i]=(float*)malloc((size_t)c->dn_conv_dim*(c->dn_convk-1)*sizeof(float));
            if(!m->snap_rec[s][i]||!m->snap_conv[s][i])goto refused;
        }
        if(m->PLE_conv_state){
            m->snap_ple[s]=(float*)malloc((size_t)c->hc_width*(c->ple_convk-1)*c->ngram_size*sizeof(float));
            if(!m->snap_ple[s])goto refused;
        }
        m->snap_slots=s+1;
        continue;
refused:
        /* The next token may try again. Keep complete slots, but release the
         * unfinished one so retries neither lose its pointers nor consume
         * the memory the plain decode step needs. */
        for(int i=0;i<c->layers;i++){
            free(m->snap_rec[s]?m->snap_rec[s][i]:NULL);
            free(m->snap_conv[s]?m->snap_conv[s][i]:NULL);
        }
        free(m->snap_rec[s]);free(m->snap_conv[s]);free(m->snap_ple[s]);
        m->snap_rec[s]=m->snap_conv[s]=NULL;m->snap_ple[s]=NULL;
        return 0;
    }
    return 1;
}

/* Back to the state after the verify's first `keep` rows, `len` positions fed. */
static void q38_spec_rollback(Model *m,int len,int keep) {
    Cfg *c=&m->c; int slot=keep-1;
#ifdef COLI_VULKAN
    q38c_rollback(m,slot,len);   /* the dense chain's own copies: its device buffers swap too */
#endif
#ifdef COLI_CUDA
    q38cc_rollback(m,slot,len);
#endif
    for(int i=0;i<c->layers;i++)if(!c->is_attn[i]){
        float *t=m->DN_rec[i];m->DN_rec[i]=m->snap_rec[slot][i];m->snap_rec[slot][i]=t;
        t=m->DN_conv[i];m->DN_conv[i]=m->snap_conv[slot][i];m->snap_conv[slot][i]=t;
    }
    q38_dn_gpu_invalidate(m);   /* the host swapped its state in: the card's copy is from the rejected draft */
    if(m->snap_ple[slot]){
        float *t=m->PLE_conv_state;m->PLE_conv_state=m->snap_ple[slot];m->snap_ple[slot]=t;
        memcpy(m->ple_history,m->snap_ple_history[slot],sizeof(m->snap_ple_history[slot]));
        m->ple_history_len=m->snap_ple_history_len[slot];
    }
    m->kv_len=len;
    if(m->kvp.len>len)m->kvp.len=len;
    q38_qsa_pk_drop_from(m->qsa_pk,c->layers,len,c->idx_ratio);
}

/* The verify's first `keep` rows stand (rejected: the next one did not): undo
 * the rest, and hand the standing rows' streams to the head, each but the last
 * with the token that followed it. */
static void q38_spec_settle(Model *m,Q38Spec *sp,int keep,int rejected) {
    int n=sp->ahead_n,W=m->c.hc_width;
    if(keep<n)q38_spec_rollback(m,sp->ahead_pos+keep,keep);
    if(sp->head_ok){
        memcpy(m->mtp_pend,sp->ahead_streams,(size_t)keep*W*sizeof(float));
        m->mtp_pend_n=keep;
        for(int j=0;j+1<keep;j++)m->mtp_pend_tok[j]=sp->ids[j+1];
    }
    if(sp->ahead_src==SPEC_SRC_MTP&&sp->pstep)
        spec_gate_result_p(&sp->gate,sp->ahead_src,keep-1+(rejected?1:0),keep-1,sp->ahead_p);
    else spec_gate_result(&sp->gate,sp->ahead_src,keep-1+(rejected?1:0),keep-1);
    free(sp->ahead_logit);free(sp->ahead_streams);
    sp->ahead_logit=sp->ahead_streams=NULL;sp->ahead_n=sp->ahead_i=0;
}

/* The token the forced modes put at draft row j (1-based) of a verify at pos, or
 * -1 to keep the source's: the oracle's token there (ref.json), or a wrong one at
 * the row the mode rejects. */
static int q38_spec_forced(int mode,int row_mode,int verify,int k,int j,int pos,int V) {
    int truth=pos+j<g_q38_mtp_oracle_n?g_q38_mtp_oracle[pos+j]:-1;
    if(truth<0||!mode||mode=='r')return -1;
    int wrong=0;
    if(mode=='m')wrong=(verify&1)?1:0;               /* alternate verifies: the first draft wrong */
    else if(mode=='w')wrong=row_mode;                /* row N: drafts before it right, N wrong */
    else if(mode=='c')wrong=verify%(k+1)+1;          /* cycle the rejected row, k+1 = none */
    return j==wrong?(truth+1)%V:truth;
}

static void q38_spec_hist_push(Q38Spec *sp,int tok,int pos) {
    if(!sp->lookup||pos<0)return;
    if(pos>=sp->hist_cap){
        int cap=sp->hist_cap?sp->hist_cap:256; while(cap<=pos)cap*=2;
        int *h=(int*)realloc(sp->hist,(size_t)cap*sizeof(int));
        if(!h){sp->lookup=0;return;}
        sp->hist=h;sp->hist_cap=cap;
    }
    if(pos>sp->hist_n){sp->lookup=0;return;}   /* a gap: the caller's history is not ours */
    sp->hist[pos]=tok;sp->hist_n=pos+1;
}

/* The logits that follow `tok`, fed at `pos`, exactly as step(m,&tok,1,pos)
 * gives them. `more` is how many tokens the caller may still want after
 * `tok`: a verify of k drafts is worth its rows only when k+1 more are wanted.
 * The returned buffer is the caller's (it may hold more rows past the first
 * vocab floats). */
static void q38_spec_card_want(Model *m, Q38Spec *sp) {
    m->card_done = 0;
    m->card_want = sp->card; m->card_temp = sp->temp; m->card_topp = sp->top_p;
}
static int q38_spec_card_took(Model *m, Q38Spec *sp) {
    m->card_want = 0;
    if (!m->card_done) return 0;
    m->card_done = 0;
#ifdef COLI_CUDA
    sp->card_valid = 1; sp->card_row = 0; sp->card_m = m; sp->card_seq = q38cc_sample_seq(m);
    sp->card_t = m->card_temp; sp->card_p = m->card_topp;
    return 1;
#else
    (void)sp;
    return 0;
#endif
}

static float *q38_spec_step(Model *m,Q38Spec *sp,int tok,int pos,int more) {
    Cfg *c=&m->c; int V=c->vocab;
    sp->tokens++;
    sp->next_tok=-1;
    const int card_was=sp->card_valid;
    sp->card_valid=0;
    q38_spec_hist_push(sp,tok,pos);
    if(sp->ahead_n){
        int i=sp->ahead_i;
        if(tok==sp->ids[i]&&pos==sp->ahead_pos+i&&sp->force!='r'){
            /* draft i stands: its row's logits answer, with no forward (greedy: its pick; GPU sample: card row i) */
            float *logit=falloc(sp->ahead_logit?V:1);
            if(sp->ahead_logit)memcpy(logit,sp->ahead_logit+(int64_t)(i-1)*V,(size_t)V*sizeof(float));
            else if(card_was&&!sp->greedy){sp->card_valid=1;sp->card_row=i;}
            else sp->next_tok=sp->ahead_tok[i-1];
            if(sp->ahead_src==SPEC_SRC_MTP){sp->accepted++;sp->depth_hit[i-1]++;}
            else sp->lk_accepted++;
            if(++sp->ahead_i==sp->ahead_n)q38_spec_settle(m,sp,sp->ahead_n,0);
            return logit;
        }
        q38_spec_settle(m,sp,i,1);
    }
    /* how many drafts this verify can carry: rows the caller still wants, room in the cache */
    int room=more-1;
    if(room>Q38_SPEC_ROWS-1)room=Q38_SPEC_ROWS-1;
    if(pos+room>=m->kv_cap)room=m->kv_cap-1-pos;
    int d[Q38_SPEC_ROWS],k=0,src=SPEC_SRC_MTP,made=0;   /* made: the head's drafts before a trim */
    double t_verify=0.0;   /* when the verify's cost began (0: at its forward) */
#ifdef COLI_CUDA
    const int dfl=g_q38_df.on;   /* DFlash2's drafter drafts in the head's place: its whole block in one pass */
    int head_ready=sp->on&&(dfl?df_ready(&g_q38_df,pos):m->mtp_pend_n&&m->mtp_len+m->mtp_pend_n==pos);
#else
    const int dfl=0;
    int head_ready=sp->on&&m->mtp_pend_n&&m->mtp_len+m->mtp_pend_n==pos;
#endif
    if(room>0&&(head_ready||sp->lookup)){
        /* the lookup's proposal, gated; the forced mode proposes the oracle's tokens */
        int kl=0,dl[Q38_SPEC_ROWS];double vl=0.0;
        if(sp->lookup){
            int want=room<sp->lookup_max?room:sp->lookup_max,n=0;
            if(sp->lk_force)
                while(n<want){
                    int t=q38_spec_forced(sp->lk_force,sp->lk_force_row,(int)sp->lk_verifies,want,n+1,pos,V);
                    if(t<0)break;
                    dl[n++]=t;
                }
            else {
                static int max_ng = -1;
                if (max_ng < 0) { const char *e = getenv("COLI_LOOKUP_MAX_NGRAM"); max_ng = e && *e ? atoi(e) : 8; if (max_ng < 2) max_ng = 2; if (max_ng > 16) max_ng = 16; }
                n = spec_lookup_graph(sp->hist, sp->hist_n, 2, max_ng, want, dl);
            }
            if(n>0)kl=spec_gate_pick(&sp->gate,SPEC_SRC_LOOKUP,n,&vl);
        }
        /* the head's depth: fixed, or the gate's pick */
        int km=0;double vm=0.0;
        if(head_ready){
            int maxm=dfl?room:room<3?room:3;
            if(sp->depth){
                /* the plain step that keeps T(1) measured for the trim below (see q36_mtp_depth) */
                if(sp->depth>1&&sp->pstep&&!sp->gate.off&&!sp->force&&sp->gate.since_plain>=SPEC_REFRESH){sp->gate.declined[SPEC_SRC_MTP]++;vm=1.0;}
                else{km=sp->depth<maxm?sp->depth:maxm;vm=spec_gate_value(&sp->gate,SPEC_SRC_MTP,km,NULL);}
            }
            else km=spec_gate_pick(&sp->gate,SPEC_SRC_MTP,maxm,&vm);
        }
        if(kl>0&&(km==0||sp->lk_force||vl>vm||(vl==vm&&kl>km))){k=kl;src=SPEC_SRC_LOOKUP;memcpy(d,dl,(size_t)k*sizeof(int));}
        else if(km>0)k=km;
        if(k>0&&!q38_spec_alloc(m,k))k=0;   /* no memory for the copies: a plain step */
        sp->q_ok=sp->drawn=0;
#ifdef COLI_CUDA
        if(k>0&&src==SPEC_SRC_MTP&&dfl){
            float pr[Q38_SPEC_ROWS],*emb=falloc(c->hidden);
            if(!g_q38_soft_ready){spec_soft_gate_init(&g_q38_soft,2);g_q38_soft_ready=1;}
            int sampled=sp->temp>0.f&&g_q38_soft.mode!=0&&!sp->force;
            sp->q_ok=sampled;sp->drawn=sampled&&spec_soft_gate_drawn(&g_q38_soft,sp->temp);
            t_verify=now_s();   /* the block, then the verify: one cycle */
            q38_embed_row(m,tok,pos,emb);
            int n=df_draft(&g_q38_df,emb,tok,pos,k,d,pr,sampled?sp->q:NULL,sp->drawn,sp->temp,q38_rand01);
            free(emb);
            if(n<k)k=n;
            for(int j=0;j<k;j++)sp->ahead_p[j]=pr[j];
            made=k;
            if(sp->pstep&&sp->depth&&!sp->force&&k>1){
                int kp=spec_gate_pick_p(&sp->gate,SPEC_SRC_MTP,k,sp->ahead_p,NULL);
                k=kp<1?1:kp;
            }
            if(sp->force)for(int j=1;j<=k;j++){
                int t=q38_spec_forced(sp->force,sp->force_row,(int)sp->verifies,k,j,pos,V);
                if(t>=0)d[j-1]=t;
            }
        } else
#endif
        if(k>0&&src==SPEC_SRC_MTP){
            float *hidden=falloc(c->hc_width);
            if(!g_q38_soft_ready){spec_soft_gate_init(&g_q38_soft,2);g_q38_soft_ready=1;}
            int sampled=sp->temp>0.f&&g_q38_soft.mode!=0&&!sp->force;
            sp->q_ok=sampled;sp->drawn=sampled&&spec_soft_gate_drawn(&g_q38_soft,sp->temp);
            t_verify=now_s();   /* the head's first draft is the head pass a plain step makes too */
            m->mtp_p=-1.0f;
            q38_ple_advise(m,&tok,1,0);   /* the verify's first row's PLE rows, read while the head drafts */
            d[0]=q38_mtp_draft(m,tok,pos,hidden,sampled?&sp->q[0]:NULL,sp->drawn,sp->temp,sp->top_p);
            sp->ahead_p[0]=m->mtp_p;
            double t_first=now_s();
            for(int j=1;j<k;j++){
                /* the drafts so far leave no next draft that could pass */
                if(sp->pstep&&sp->depth&&!sp->force&&!spec_gate_deeper_p(&sp->gate,SPEC_SRC_MTP,j,sp->ahead_p)){k=j;break;}
                double t0=now_s();
                m->mtp_p=-1.0f;
                {int seq[Q38_SPEC_ROWS];seq[0]=tok;memcpy(seq+1,d,(size_t)j*sizeof(int));q38_ple_advise(m,seq,j+1,j);}   /* the last draft's */
                d[j]=q38_mtp_draft_more(m,hidden,d[j-1],pos+j-1,sampled?&sp->q[j]:NULL,sp->drawn,sp->temp,sp->top_p);
                sp->ahead_p[j]=m->mtp_p;
                spec_gate_draft_cost(&sp->gate,SPEC_SRC_MTP,now_s()-t0);
            }
            free(hidden);
            made=k;
            /* the depth this step's drafts are worth, from their probabilities (DeepSeek's
             * confidence-scheduled verification): the drafts past it go unverified.
             * The first stays (the head pass that made it is a plain step's too). */
            int known=1;
            for(int j=0;j<k;j++)known=known&&sp->ahead_p[j]>=0.0f;
            if(sp->pstep&&sp->depth&&known&&!sp->force&&k>1){   /* a fixed depth: see qwen36.c */
                int kp=spec_gate_pick_p(&sp->gate,SPEC_SRC_MTP,k,sp->ahead_p,NULL);
                k=kp<1?1:kp;
            }
            t_verify+=now_s()-t_first;   /* the deeper drafts are the gate's d, not the verify's */
            if(sp->force)for(int j=1;j<=k;j++){
                int t=q38_spec_forced(sp->force,sp->force_row,(int)sp->verifies,k,j,pos,V);
                if(t>=0)d[j-1]=t;
            }
        }
    }
    if(!k){
        sp->forwards++;
        double t0=now_s();
        if(sp->greedy){m->greedy_out=&sp->next_tok;m->greedy_done=0;}
        else if(sp->card)q38_spec_card_want(m,sp);
        float *logit=step(m,&tok,1,pos);
        m->greedy_out=NULL;
        if(sp->greedy&&logit&&!m->greedy_done)sp->next_tok=argmax_first(logit,V);
        else if(sp->card)q38_spec_card_took(m,sp);
        spec_gate_forward(&sp->gate,1,now_s()-t0);
        return logit;
    }
    /* the head reads its pending rows before the verify's: the MTP draft did, a
     * lookup verify has them take `tok` here */
    if(!t_verify)t_verify=now_s();
    if(m->mtp&&src!=SPEC_SRC_MTP&&m->mtp_pend_n&&m->mtp_len+m->mtp_pend_n==pos)
        q38_mtp_take_pending(m,tok,NULL,NULL,NULL,0,0.f,1.f);
    /* the rows no draft above asked for, asked together: the head's last draft's (known only as
     * the verify starts; a trim leaves one asked for), a lookup proposal's every row's. The
     * verify's reads (q38_ple_prefetch) then wait for one round of the disk, not one a thread:
     * Qwen3.8-Flash-Next's rows of a verify 827 -> 267 us on an i5-13500's NVMe */
    {
        int seq[Q38_SPEC_ROWS];seq[0]=tok;memcpy(seq+1,d,(size_t)k*sizeof(int));
        int from=src!=SPEC_SRC_MTP||dfl?0:made==k?k:k+1;   /* DFlash2's block asked for none */
        q38_ple_advise(m,seq,k+1,from);
    }
    int S=k+1;
    sp->ids[0]=tok;memcpy(sp->ids+1,d,(size_t)k*sizeof(int));
    float *streams=NULL;
    m->snap_rows=k;g_q38_rowwise=1;
    int picks[Q38_SPEC_ROWS];
    if(sp->greedy){m->greedy_out=picks;m->greedy_done=0;}
    else if(sp->card)q38_spec_card_want(m,sp);
    float *logit=q38_forward(m,sp->ids,S,pos,S,m->mtp?&streams:NULL);
    m->greedy_out=NULL;
    int card_ok=(!sp->greedy&&sp->card)?q38_spec_card_took(m,sp):0;
    if(sp->greedy&&logit&&!m->greedy_done)for(int r=0;r<S;r++)picks[r]=argmax_first(logit+(int64_t)r*V,V);
    spec_gate_forward(&sp->gate,S,now_s()-t_verify);
    m->snap_rows=0;g_q38_rowwise=0;
    sp->forwards++;
    if(src==SPEC_SRC_MTP){
        sp->drafts+=(uint64_t)k;sp->verifies++;
        for(int j=0;j<k;j++)sp->depth_prop[j]++;
    } else {sp->lk_drafts+=(uint64_t)k;sp->lk_verifies++;}
    sp->ahead_n=S;sp->ahead_i=1;sp->ahead_pos=pos;sp->ahead_src=src;
    sp->head_ok=m->mtp&&m->mtp_len==pos&&streams;
    if(sp->greedy){sp->next_tok=picks[0];memcpy(sp->ahead_tok,picks+1,(size_t)k*sizeof(int));}
    else if(!card_ok){
        sp->ahead_logit=falloc((int64_t)k*V);
        memcpy(sp->ahead_logit,logit+V,(size_t)k*V*sizeof(float));
    }
    sp->ahead_streams=streams;
    return logit;
}

/* End of a generation: verify rows the caller never consumed are undone, so
 * the state is the one plain decoding leaves after the same tokens. */
static void q38_spec_end(Model *m,Q38Spec *sp) {
    if(sp->ahead_n){sp->ended_ahead=1;q38_spec_settle(m,sp,sp->ahead_i,0);}
}

static void q38_spec_free(Q38Spec *sp) {
    free(sp->hist);sp->hist=NULL;sp->hist_n=sp->hist_cap=0;
}

static float q38_mean(const float *x,int n) {
    double sum=0.0; for(int i=0;i<n;i++) sum+=x[i];
    return n?(float)(sum/n):0.f;
}

/* The checkpoint's MTP head drafts by default (Q38_MTP unset), when the checkpoint has
 * one this engine runs and the whole model is loaded; otherwise plain decoding, with a
 * line. Q38_MTP=0 leaves it unread. The CLI and serve engine attach it after the model
 * (the Segment and Edge adapters never do). Q38_MTP=1 asks for it: a checkpoint without
 * a head this engine runs is then refused rather than decoded without one, so a
 * benchmark cannot quietly measure plain decoding. The head's
 * routed experts stay the snapshot's (FP8 on the release): the int4-g64
 * sidecar holds the model's layers, and the head's one layer, read on at
 * most two rows per draft, is a small part of the expert traffic. */
static void q38_mtp_attach(Model *m,int cap) {
    /* On by default when the checkpoint has the head and the whole model is loaded
     * (docs/speculative.md: +16 to +20% measured, the output plain decoding's); unset,
     * a checkpoint without it decodes as before with a line. Q38_MTP=1 asks for it and
     * refuses a checkpoint that cannot; Q38_MTP=0 turns it off. */
    const char *asked=getenv("Q38_MTP");
    int forced=asked&&*asked;
    if(!q38_env_bool("Q38_MTP",1))return;
    Cfg *c=&m->c;int H=c->hidden,W=c->hc_width;
    if(g_q38_gguf){   /* the head is blk.<layers>, in the model's GGUF or in gguf.json's "mtp" */
        char eh[96]; snprintf(eh,sizeof eh,"blk.%d.nextn.eh_proj.weight",c->layers);
        if(!gguf_find(&g_q38gg,eh)&&!(g_q38gg_mtp.t&&gguf_find(&g_q38gg_mtp,eh))){
            if(forced){fprintf(stderr,"Q38_MTP=1 but the GGUF has no MTP head (%s) and gguf.json names no "
                                      "mtp-*.gguf (tools/gguf_import.py --mtp) -- refusing\n",eh);exit(1);}
            fprintf(stderr,"[qwen38] speculative decoding with the MTP head: off (the GGUF has none; "
                           "tools/gguf_import.py --mtp names an mtp-*.gguf; Q38_MTP=0 silences this)\n");
            return;
        }
    }
    if(!forced&&(m->range_begin!=0||m->range_end!=c->layers||!m->lm_head.rows||c->mtp_layers!=1)){
        fprintf(stderr,"[qwen38] speculative decoding with the MTP head: off (%s; Q38_MTP=0 silences this)\n",
                c->mtp_layers==0?"the checkpoint has no MTP head":c->mtp_layers!=1?"an MTP head this engine does not run":
                "it needs the whole model loaded");
        return;
    }
    if(m->range_begin!=0||m->range_end!=c->layers||!m->lm_head.rows){
        fprintf(stderr,"Q38_MTP=1 needs the whole model loaded -- refusing\n");exit(1);
    }
    if(c->mtp_layers!=1){
        if(c->mtp_layers==0)
            fprintf(stderr,"Q38_MTP=1 but config.json has no MTP head (mtp_num_hidden_layers) -- refusing\n");
        else if(c->mtp_layers<0)
            fprintf(stderr,"Q38_MTP=1 but the config's MTP head is not one attention layer over the "
                           "model's embedding -- refusing\n");
        else fprintf(stderr,"Q38_MTP=1 but the MTP head has %d layers; this engine runs one -- refusing\n",
                     c->mtp_layers);
        exit(1);
    }
    const char *wiring=getenv("Q38_MTP_WIRING");
    m->mtp_wiring=wiring&&*wiring?wiring[0]:Q38_MTP_STREAM_NORM;
    if((wiring&&*wiring&&wiring[1])||(m->mtp_wiring!=Q38_MTP_WHOLE_NORM&&m->mtp_wiring!=Q38_MTP_STREAM_NORM)){
        fprintf(stderr,"Q38_MTP_WIRING must be b (the default) or a (qwen38_core.h, the MTP head)\n");exit(1);
    }
    /* the release keeps the head at the top level, next to model.* */
    char probe[96];const char *found=NULL;
    const char *bases[3]={"mtp","model.mtp",NULL};
    char nested[48];snprintf(nested,sizeof nested,"%s.mtp",m->prefix);bases[2]=nested;
    if(g_q38_gguf){found="mtp";g_q38_gg_mtp_layer=c->layers;}   /* the checkpoint's names, mapped onto the GGUF's (q38_gg_name) */
    for(int i=0;i<3&&!found;i++){
        snprintf(probe,sizeof probe,"%s.fc_embedding.weight",bases[i]);
        if(st_has(&m->S,probe))found=bases[i];
    }
    if(!found&&!forced){   /* the config names a head the weights do not carry (a stripped container) */
        fprintf(stderr,"[qwen38] speculative decoding with the MTP head: off (the checkpoint has no "
                       "mtp.fc_embedding.weight; Q38_MTP=0 silences this)\n");
        return;
    }
    if(!found){fprintf(stderr,"Q38_MTP=1 but the checkpoint has no mtp.fc_embedding.weight -- refusing\n");exit(1);}
    snprintf(m->mtp_prefix,sizeof m->mtp_prefix,"%s",found);
    uint64_t resident_before=m->resident_weight_bytes;
    char nm[384],base[320];
    snprintf(nm,sizeof nm,"%s.pre_fc_norm_embedding.weight",found); m->mtp_norm_emb=q38_load_tensor(m,nm,H);
    snprintf(nm,sizeof nm,"%s.pre_fc_norm_hidden.weight",found); m->mtp_norm_hid=q38_load_tensor(m,nm,W);
    snprintf(nm,sizeof nm,"%s.fc_embedding.weight",found); m->mtp_fc_emb=q38_load_weight(m,nm,H,H);
    snprintf(nm,sizeof nm,"%s.fc_hidden.weight",found); m->mtp_fc_hid=q38_load_weight(m,nm,H,H);
    snprintf(base,sizeof base,"%s.hyper_connection_mixer",found); q38_load_gr_at(m,&m->mtp_mixer,base,0);
    m->mtp=1;                                 /* from here on index c.layers is the head's layer */
    m->mtp_drafts=2;
    /* Q38_MTP_CAP: the head's expert cache, by default the cap every layer
     * has. Its experts are FP8 even beside the int4 sidecar, so on a cap
     * sized to fill RAM with int4 experts it costs more than a model layer. */
    int mtp_cap=q38_env_positive_int("Q38_MTP_CAP",cap,c->experts);
    q38_load_layer(m,c->layers,mtp_cap);
    m->mtp_pend=falloc((int64_t)Q38_SPEC_ROWS*W);
    /* the verify's first rollback copy (q38_spec_rollback); deeper verifies add theirs */
    if(!q38_spec_alloc(m,1)){fprintf(stderr,"OOM MTP rollback state\n");exit(1);}
    snprintf(nm,sizeof nm,"%s.layers.0.mlp.experts.0.gate_proj.weight",found);
    st_tensor *expert=g_q38_gguf?NULL:st_find(&m->S,nm);
    double expert_bytes=expert?3.0*(double)expert->nbytes:0.0;   /* gate, up and down are the same size */
    const char *expert_kind=expert?st_dtype_name(expert->dtype):"(fused)";
    if(!g_q38_gguf&&!expert){
        snprintf(nm,sizeof nm,"%s.layers.0.mlp.experts.gate_up_proj",found);
        st_tensor *gu=st_find(&m->S,nm);
        snprintf(nm,sizeof nm,"%s.layers.0.mlp.experts.down_proj",found);
        st_tensor *dn=st_find(&m->S,nm);
        if(gu&&dn&&c->experts>0){
            expert_bytes=((double)gu->nbytes+(double)dn->nbytes)/c->experts;
            expert_kind=st_dtype_name(gu->dtype);
        }
    }
    if(g_q38_gguf){
        const gguf_tensor *t[3]; q38_gg_expert_tensors(m,c->layers,t);
        expert_bytes=0; for(int k=0;k<3;k++)expert_bytes+=(double)t[k]->nbytes/c->experts;
        expert_kind=gq_type_name(t[0]->type);
    }
    m->mtp_expert_bytes=(size_t)expert_bytes;
    const char *how=m->mtp_wiring==Q38_MTP_STREAM_NORM?"a norm per stream, fc_hidden per stream":
                    "one norm over the four streams, fc_hidden per stream (diagnostic; b is the default)";
    fprintf(stderr,"[qwen38] MTP head %s.*: wiring %c (%s), RoPE base %g, %.2f MiB resident; "
                   "routed experts %s from the snapshot%s, cache %d (Q38_MTP_CAP) x %.2f MiB = %.2f GiB full\n",
            found,m->mtp_wiring,how,(double)c->mtp_theta,
            (m->resident_weight_bytes-resident_before)/1048576.0,
            expert_kind,g_q38_gguf?(g_q38gg_mtp.t?" (its own GGUF)":" (the model's GGUF)"):
            m->x4?(m->x4->lb?" (the low-bit sidecar covers the model's layers)":" (the int4-g64 sidecar covers the model's layers)"):"",
            mtp_cap,expert_bytes/1048576.0,expert_bytes*mtp_cap/1073741824.0);
    fprintf(stderr,"[qwen38] MTP norm weights, mean: embedding %.4f, hidden %.4f, mixer %.4f "
                   "(q38_rms0 scales by 1+w; a plain norm's weights would sit near 1)\n",
            q38_mean(m->mtp_norm_emb,H),q38_mean(m->mtp_norm_hid,W),q38_mean(m->mtp_mixer.norm,W));
}

/* Whether the MTP head takes the values of q38_mtp_igpu_defaults: it is attached, the device is
 * an integrated GPU with many compute units, and the dense chain runs every step. The Vulkan
 * expert tier must be up too. */
static int q38_mtp_igpu_wanted(const Model *m,int many_cu,int chain_on){
    return m->mtp&&many_cu&&chain_on;
}

/* The slots q38_mtp_igpu_defaults gives the expert cache of the head: one for each expert,
 * or the size Q38_MTP_CAP already set. */
static int q38_mtp_igpu_slots(const Model *m){
    const char *cap=getenv("Q38_MTP_CAP");
    return cap&&*cap?m->cache[m->c.layers].cap:m->c.experts;
}

/* The RAM the Vulkan expert tier leaves free for the CPU caches: every layer at `cap` (the
 * tier's ram_reserve; at top-k its ram_floor) and, with `igpu`, the slots q38_mtp_igpu_defaults
 * adds to the cache of the head, which the host pool's lowering of the layers' caches leaves. */
static size_t q38_vk_tier_ram_reserve(Model *m,int cap,size_t ram_expert,int igpu){
    size_t reserve=ram_expert*(size_t)cap*(size_t)m->c.layers;
    int more=q38_mtp_igpu_slots(m)-m->cache[m->c.layers].cap;
    return igpu&&more>0?reserve+(size_t)more*m->mtp_expert_bytes:reserve;
}

/* The values for the MTP head on an integrated GPU with many compute units, the dense chain and
 * the Vulkan expert tier (measured on a Radeon 8060S, docs/vulkan.md): one draft per verify and
 * a cache slot for each expert of the head. The expert tier reserves RAM for that cache.
 * Q38_MTP_DRAFTS and Q38_MTP_CAP override them. */
static void q38_mtp_igpu_defaults(Model *m){
    const char *drafts=getenv("Q38_MTP_DRAFTS");
    const char *why="an integrated GPU with many compute units, the dense chain and the expert tier on";
    if(!(drafts&&*drafts)){
        m->mtp_drafts=1;
        fprintf(stderr,"[qwen38] MTP drafts per verify 1 (%s; Q38_MTP_DRAFTS sets it)\n",why);
    }
    LCache *head=&m->cache[m->c.layers];
    int slots=q38_mtp_igpu_slots(m);
    if(head->n||slots==head->cap)return;
    if(q38_cache_slots_set(head,slots)){fprintf(stderr,"OOM expert cache\n");exit(1);}
    fprintf(stderr,"[qwen38] MTP head expert cache %d (%s; Q38_MTP_CAP sets it)\n",slots,why);
}

/* The values for the MTP head beside the CUDA chain with its layer and its routed experts on the
 * card (q38cc_head_card): three drafts a verify, the verify's depth from their probabilities (the
 * gate's spec_gate_pick_p). A draft then costs 0.6 ms on the card where a verify row costs a few:
 * Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000, 512-token answers with the card's draft list
 * (DRAFT_VOCAB_CARD_TOP), 74.1-74.8 tok/s against 67.9-68.4 by the gate's depth; the 128-token
 * bench's answers 63.0-65.0 against 58.5-60.1 at two drafts. Q38_MTP_DRAFTS
 * and Q38_MTP_PSTEP override them. */
static void q38_mtp_card_defaults(Model *m){
    const char *drafts=getenv("Q38_MTP_DRAFTS"),*pstep=getenv("Q38_MTP_PSTEP");
    if(!(drafts&&*drafts))m->mtp_drafts=3;
    if(!(pstep&&*pstep))m->mtp_pstep=1;
    fprintf(stderr,"[qwen38] MTP drafts per verify %s, the verify's depth by their probabilities %s (the head on the card; "
                   "Q38_MTP_DRAFTS, Q38_MTP_PSTEP set them)\n",drafts&&*drafts?drafts:"3",
            pstep&&*pstep?pstep:"1");
}

static int q38_tm_enabled(void) {
    const char *enabled=getenv("COLI_TIMERS");
    return enabled&&enabled[0]=='1'&&enabled[1]=='\0';
}

static void q38_tm_report_bank(const Q38Timers *timers,const char *scope) {
    if(!q38_tm_enabled())return;
    static const char *names[Q38_TM_COUNT]={
        "expert-read","fp8-expand","routed-expert","shared-expert",
        "resident-mm","deltanet","qsa-index","qsa-attn","ple","lm-head",
        "dn-recur","dn-snap","lm-draft","dev-wait","vram-tier"
    };
    double per=timers->forwards?1000.0/timers->forwards:0.0;
    fprintf(stderr,"[qwen38 timers] %s: %llu forwards\n",scope,
            (unsigned long long)timers->forwards);
    for(int i=0;i<Q38_TM_COUNT;i++)
        fprintf(stderr,"[qwen38 timers]   %-14s %9.3f s  %9.3f ms/forward\n",
                names[i],timers->seconds[i],timers->seconds[i]*per);
    fprintf(stderr,"[qwen38 timers] architecture phases overlap resident-mm; "
                   "expert-read is disk service and fp8-expand is synchronous miss work; dev-wait is the "
                   "device chain (CUDA or Vulkan) waiting for its frames, vram-tier the tier's issue/take/note\n");
}

/* Snapshot of the timer bank taken when the prompt's forward has finished
 * (generate() sets it), so a "decode" bank can be reported apart from the
 * prefill. Without it the per-forward figures of a long prompt are prefill
 * work divided by decode forwards, which reads like a decode budget and is
 * not one. */
static Q38Timers g_tm_prefill_snapshot; static int g_tm_have_snapshot;
static void q38_tm_snapshot_prefill(const Model *m) {
    g_tm_prefill_snapshot=m->timers; g_tm_have_snapshot=1;
}
static void tm_report(const Model *m) {
#ifdef Q38_METAL
    q38m_report();
#endif
    q38_tm_report_bank(&m->timers,"total");
    if(g_tm_have_snapshot&&q38_tm_enabled()){
        Q38Timers decode=m->timers;
        for(int i=0;i<Q38_TM_COUNT;i++)decode.seconds[i]-=g_tm_prefill_snapshot.seconds[i];
        decode.forwards-=g_tm_prefill_snapshot.forwards;
        q38_tm_report_bank(&g_tm_prefill_snapshot,"prefill");
        q38_tm_report_bank(&decode,"decode");
    }
    if(m->x4&&m->x4->mir_n>1){   /* where the sidecar's records came from (COLI_MODEL_MIRROR) */
        fprintf(stderr,"[qwen38 MIRROR] reads:");
        for(int r=0;r<m->x4->mir_n;r++){
            if(r)fprintf(stderr," | mirror%d",r);else fprintf(stderr," primary");
            fprintf(stderr," %llu (%.3f GB)",(unsigned long long)m->x4->mir_reads[r],m->x4->mir_bytes[r]/1e9);
        }
        fprintf(stderr,"\n");
    }
    if(q38_tm_enabled())
        fprintf(stderr,"[qwen38 expert I/O] weight-ranges=%llu scale-ranges=%llu "
                       "coalesced-gate-up=%llu prefetched=%llu parallel-batches=%llu "
                       "resident-scales=%.2f MiB\n",
                (unsigned long long)m->expert_weight_reads,
                (unsigned long long)m->expert_scale_reads,
                (unsigned long long)m->expert_pair_reads,
                (unsigned long long)m->expert_prefetch_ranges,
                (unsigned long long)m->expert_parallel_batches,
                m->expert_scale_bytes/1048576.0);
    if(q38_tm_enabled()&&m->ple_rows_wanted)
        fprintf(stderr,"[qwen38 PLE I/O] rows=%llu reads=%llu\n",
                (unsigned long long)m->ple_rows_wanted,(unsigned long long)m->ple_reads);
}

static void q38_layer_free(Layer *l) {
    if(!l) return;
    free(l->attn_gr.norm);q38_weight_free(&l->attn_gr.down);q38_weight_free(&l->attn_gr.up);q38_weight_free(&l->attn_gr.inject);
    free(l->mlp_gr.norm);q38_weight_free(&l->mlp_gr.down);q38_weight_free(&l->mlp_gr.up);q38_weight_free(&l->mlp_gr.inject);
    q38_weight_free(&l->router);q38_weight_free(&l->sh_g);q38_weight_free(&l->sh_u);q38_weight_free(&l->sh_d);free(l->sh_gate);
    q38_weight_free(&l->q);q38_weight_free(&l->k);q38_weight_free(&l->v);q38_weight_free(&l->o);free(l->qn);free(l->kn);
    q38_weight_free(&l->idx_qk);free(l->idx_qn);free(l->idx_kn);
    q38_weight_free(&l->dn_qkv);q38_weight_free(&l->dn_z);q38_weight_free(&l->dn_b);q38_weight_free(&l->dn_a);free(l->dn_conv);
    free(l->dn_dtbias);free(l->dn_alog);free(l->dn_norm);q38_weight_free(&l->dn_out);
    q38_weight_free(&l->ple_key);q38_weight_free(&l->ple_value);free(l->ple_norm_key);free(l->ple_norm_query);
    free(l->ple_norm_conv); free(l->ple_conv);
    memset(l,0,sizeof(*l));
}

static void q38_model_free(Model *m) {
    if(!m) return;
    q38_tstats_write();g_q38_tstats_path[0]=0;   /* Q38_TRUNK_STATS: while the sums still exist */
    kv_prefix_free(&m->kvp);
    int rows=q38_layer_rows(m);
    for(int i=0;i<rows;i++) {
        if(m->L)q38_layer_free(&m->L[i]);
        if(m->cache) {
            if(m->cache[i].slots) {
                for(int s=0;s<m->cache[i].n;s++) {
                    q38_weight_free(&m->cache[i].slots[s].gate);
                    q38_weight_free(&m->cache[i].slots[s].up);
                    q38_weight_free(&m->cache[i].slots[s].down);
                    free(m->cache[i].slots[s].fp8_slab);
                    free(m->cache[i].slots[s].int4_slab);
                }
            }
            free(m->cache[i].slots); free(m->cache[i].by_expert);
        }
        if(m->expert_scales)free(m->expert_scales[i].values);
        if(i<m->c.layers){free(m->DN_rec ? m->DN_rec[i] : NULL); free(m->DN_conv ? m->DN_conv[i] : NULL);}
        if(i<m->c.layers)for(int sl=0;sl<m->snap_slots;sl++){
            free(m->snap_rec[sl] ? m->snap_rec[sl][i] : NULL); free(m->snap_conv[sl] ? m->snap_conv[sl][i] : NULL);
        }
        free(m->K ? m->K[i] : NULL); free(m->V ? m->V[i] : NULL); free(m->IK ? m->IK[i] : NULL);
    }
    for(int sl=0;sl<Q38_SPEC_SNAPS;sl++){ free(m->snap_rec[sl]); free(m->snap_conv[sl]); free(m->snap_ple[sl]); }
    free(m->mtp_pend);
    draft_vocab_free(m->draft_vocab);
    free(m->mtp_norm_emb); free(m->mtp_norm_hid);
    q38_weight_free(&m->mtp_fc_emb); q38_weight_free(&m->mtp_fc_hid);
    free(m->mtp_mixer.norm); q38_weight_free(&m->mtp_mixer.down); q38_weight_free(&m->mtp_mixer.up);
    if(m->x4){st_destroy(&m->x4->S);free(m->x4->fd);free(m->x4->off);free(m->x4);}
    if(g_q38_qsa_pk>0)
        fprintf(stderr,"qwen38: Q38_QSA_PK=%d pooled blocks built %llu, cache rebuilds %llu, checked blocks that differed %llu\n",
                g_q38_qsa_pk,g_q38_qsa_pk_built,g_q38_qsa_pk_resets,g_q38_qsa_pk_mism);
    q38_qsa_pk_free(&m->qsa_pk,m->c.layers);
    free(m->L); free(m->cache); free(m->expert_scales); free(m->DN_rec); free(m->DN_conv); free(m->dn_dev_fresh); free(m->dn_host_stale); free(m->K); free(m->V); free(m->IK);
    q38_weight_free(&m->embed);q38_weight_free(&m->lm_head);
    free(m->draft_codes);free(m->draft_sc);m->draft_codes=NULL;m->draft_sc=NULL;
    free(m->final_gr.norm);q38_weight_free(&m->final_gr.down);q38_weight_free(&m->final_gr.up);q38_weight_free(&m->final_gr.inject);
    q38_ple_pref_clear(m);
    free(m->ple_history); free(m->PLE_conv_state); free(m->c.is_attn); st_destroy(&m->S);
    q38_grouped_scratch_free(m->grp_scr);
#ifdef COLI_CUDA
    if(g_q38_card_only_model==m)g_q38_card_only_model=NULL;
#endif
    memset(m,0,sizeof(*m));
}

#endif /* COLI_QWEN38_CORE_H */
