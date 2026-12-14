/* Pure-C inference engine for Thinking Machines "Inkling" (text-only), Stage A.
 * Goal, like olmoe.c before GLM-5.2: reproduce the EXACT token ids of the HF
 * transformers reference (ref_inkling.json from tools/make_tiny_inkling.py)
 * to validate the core math before scaling to the 975B checkpoint.
 *
 * Architecture (vs glm.c's MLA/RoPE/DSA — shares almost nothing):
 *  - hybrid attention: sliding-window layers (window=512, 16 KV heads) and
 *    global layers (8 KV heads) interleaved 5:1; conventional GQA, no RoPE
 *  - learned relative-position bias: r_proj(x) mixes a per-layer bank
 *    proj[d_rel, rel_extent] into one bias per backward distance
 *  - log-length scaling tau on global layers past n_floor tokens
 *  - depthwise-causal short convs (kernel 4, residual inside, fp32):
 *    on K and V inside attention, after attention, and after the MLP
 *  - MoE: sigmoid router + loss-free bias for top-k selection; combine
 *    weights are sigmoids of the raw logits jointly normalized over
 *    topk routed + n_shared shared experts, x route_scale x global_scale
 *  - logits: hidden / logits_mup_width_multiplier, sliced to unpadded vocab
 *
 * Dense weights (attn, norms, convs, router, shared experts, dense MLP)
 * resident in RAM as f32; routed experts streamed from disk per-expert out
 * of the fused [E, 2I, D] / [E, D, I] tensors, LRU-cached, optionally
 * int-quantized (bits=0 keeps them f32 for bit-exact oracle validation).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <sys/select.h>                              /* serve-loop stdin poll (POSIX); inkling serves on Linux */
#endif
#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "cli_args.h"
#define ST_GGUF   /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"
#include "ggml_view.h"
#include "tok.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "omp_tune.h"
#include "route_trace.h"
#include "kv_prefix.h"
#include "park.h"   /* a short request keeps the conversation aside (COLI_PARK) */
#include "prompt_break.h"   /* a served prompt that a CANCEL stops between two layers */
#include "pin_pool.h"                          /* KV prefix reuse (shared) */                          /* shared routing telemetry (#700) */
#include "serve_codec.h"
#include "serve_budget.h"
#include "argmax_first.h"
#ifdef COLI_SEGMENT_ADAPTER
#include "segment_runtime.h"
#include "segment_adapters.h"
#include "segment_adapter_internal.h"
#endif
#ifdef COLI_EDGE_ADAPTER
#include "edge_runtime.h"
#include "edge_adapters.h"
#include "edge_tok_internal.h"
#endif
#include "coli_env.h"
#ifdef COLI_CUDA
#include "backend_cuda_ink.h"
static int g_cuda = 0;
static int g_ink_cuda_dev = 0;   /* GPU_DEV */
static int g_cu_chain = 0;       /* Inkling-2's CUDA chain on (1), for prompts only (2) (inkling2_cuchain.h) */
static int g_ink2cc_want = 0;    /* planned at the tier's start: the tier leaves its memory */
#if defined(__AVX2__)
#include "qwen36_cuda_profile.h"
static int g_ink2_greedy = 0;     /* exact vector scan on L4, 2 also checks the scalar scan */
#endif
static int g_ink2cc_q8 = 0;      /* KV_SLOTS on the chain's packed Q8 slots, the K/V the card's alone (ink2cc_q8_ok) */
#endif
#ifdef COLI_METAL
/* Apple-GPU expert MoE (opt-in, COLI_METAL=1). Reuses colibri's batched
 * coli_metal_moe_block: inkling's container int4 (nibble-packed, -8 offset,
 * per-row scales) is bit-identical to the Metal fmt=2 kernel, and int8 to
 * fmt=1. Expert slots live in page-aligned per-layer slabs registered once
 * for zero-copy resolve — unified memory, no upload. Attention and the dense
 * path stay on the CPU (at high hit rates ~90% of decode is expert matmul). */
#include "backend_metal.h"
static int g_metal = 0;
#endif
#ifdef COLI_VULKAN
/* Vulkan (opt-in, VK=1 build + COLI_VULKAN=1): the RESIDENT matrices, in the form
 * they are kept in RAM, uploaded on first use -- the dense-int4g64 container's int8
 * (fmt 1) and int4-g64 (fmt 4), and the f32 (fmt 10) and bf16 (fmt 11) residents of
 * an unconverted snapshot -- and the routed experts through the shared expert tier
 * (vk_tier.h, ink_vk_tier_start). The embedding row lookups stay on the CPU; CUDA
 * keeps its own bf16 residents, and with CUDA (or Metal) on the tier stays off. */
#include "backend_vulkan.h"
#include "vk_tier.h"
#include "vk_chain.h"
static int g_vk_ready = 0;
static int g_vk_tier_try = 0;   /* the device opened with the expert tier to be tried */
static int g_vk_chain = 0;      /* COLI_VK_CHAIN decided on, and the chain's pipelines are up (inkling_chain.h) */
#ifdef COLI_VULKAN
static int g_ink2c_want = 0;    /* Inkling-2's chain planned at load (inkling2_chain.h): the tier leaves its memory */
#endif
static int g_ink_dho = 0;       /* COLI_VK_DENSE_HOST: the dense matrices on the device only (ink_dho_place) */
/* The partial chain's fit (inkc_fit_start, inkling_chain.h): the first n of L layers on the
 * device; L = 0 while there is none (the chain off, or one that declines as before). */
static VkcFit g_inkc_fit;
#endif
/* INK2_MTP's drafter on the Vulkan chain (inkling2_mtp.h): the chain stays on with the drafter;
 * INK2_MTP_CHAIN=0 turns the chains off for the CPU's drafter instead */
static int g_ink2mc = 0;
static int ink2mc_wanted(void) {
#ifdef COLI_VULKAN
    const char *e = getenv("INK2_MTP_CHAIN"); return !(e && *e == '0');
#else
    return 0;
#endif
}
static int g_ink2mcc = 0;        /* INK2_MTP's drafter on the CUDA chain (inkling2_mtp.h) */
static int ink2mcc_wanted(void) {
#ifdef COLI_CUDA
    const char *e = getenv("INK2_MTP_CHAIN"); return !(e && *e == '0');
#else
    return 0;
#endif
}
/* The routed-expert tier on either device (xtier.h): Vulkan's (vk_tier.h), or CUDA's
 * (cu_tier.h, the same tier over the CUDA backend) once ink_cu_tier_start chose it. A build
 * without one of them has its stubs, so XT(...) is always defined. */
#include "xtier.h"
#ifdef COLI_CUDA
#include "backend_cuda.h"   /* the CUDA tier's device (coli_cuda_init) and its block types */
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#define MAXL 256

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, vocab, unpad_vocab;
    int n_heads, n_kv, head_dim;          /* global ("hybrid") layers */
    int swa_heads, swa_kv, swa_hd;        /* sliding ("hybrid_sliding") layers */
    int window, d_rel, rel_extent, conv_k;
    double log_floor;                     /* <=0: log scaling off */
    float log_alpha;
    int n_experts, topk, n_shared, moe_inter, dense_inter;
    int eos;
    float eps, route_scale, mup;
    int audio_tok, mel_bins, mel_vocab;   /* DMel audio input (TMLv0 <|audio|> placeholder) */
    unsigned char local[MAXL];            /* 1 = sliding-window layer */
    unsigned char sparse[MAXL];           /* 1 = MoE layer, 0 = dense MLP */
    /* Inkling-2 (model_type inkling2, inkling2.h): v2 = 1 */
    int v2, res_block;                    /* layers per block of the attention residuals */
    float qk_clip, rel_clip;              /* L2 clips of q and k, of the relative states */
    float gate_cap, up_cap, logit_cap;    /* the experts' and the logits' softcaps */
    /* Inkling-2-Mini (inkling2_loop): layers [loop_s, loop_e) run loop_p passes with their weights
     * shared, each pass with key/value and convolution states of its own, and from the second pass
     * on take messages from the previous one through gates of rank loop_r. n_state counts the
     * layers that keep state: n_layers, then (loop_p - 1) passes of the loop's layers after them
     * (ink_wl gives a state layer's weight layer). Without a loop: loop_p 1, n_state n_layers. */
    int loop_s, loop_e, loop_p, loop_r, n_state;
} Cfg;
/* the weight layer of state layer v, and the state layer of weight layer i in pass p */
static inline int ink_wl(const Cfg *c, int v) {
    return v < c->n_layers ? v : c->loop_s + (v - c->n_layers) % (c->loop_e - c->loop_s);
}
static inline int ink_sl(const Cfg *c, int p, int i) {
    return p == 0 ? i : c->n_layers + (p - 1) * (c->loop_e - c->loop_s) + (i - c->loop_s);
}

/* per-layer dims that depend on the attention type */
#define L_HEADS(c,i) ((c)->local[i] ? (c)->swa_heads : (c)->n_heads)
#define L_KV(c,i)    ((c)->local[i] ? (c)->swa_kv    : (c)->n_kv)
#define L_HD(c,i)    ((c)->local[i] ? (c)->swa_hd    : (c)->head_dim)
#define L_EXT(c,i)   ((c)->local[i] ? (c)->window    : (c)->rel_extent)

/* ---------- resident weights ----------
 * Large matmul weights keep their on-disk dtype in RAM: bf16 for the real
 * 975B checkpoint (f32 residents would need ~172 GB, over sabre's 187),
 * f32 for the tiny oracle (bit-exact validation). Under CUDA, bf16 tensors
 * move to VRAM (dev set, host freed): decode reads ~35 GB of residents per
 * token, so this trades the DDR5 bandwidth wall for VRAM bandwidth AND
 * frees the same RAM for the expert cache. */
/* q4/qs: densa pre-quantizzata int4 group-scaled (gs=64) da un container
 * separato, opzionale — vedi load_w. La densa bf16 di Inkling e' 49.4 GB e non
 * entra in 25 GB (il caricamento la espande pure a f32, ~99 GB al picco: e' li'
 * l'OOM). A int4-gs64 diventa ~15 GB. Nessun campo q4 = comportamento invariato. */
typedef struct { float *f; uint16_t *h; void *dev;
                 uint8_t *q4;        /* int4 nibble-packed (qbits=4) o int8 (qbits=8) */
                 float *qs;          /* scale: [rows*ng] se qbits=4, [rows] se qbits=8 */
                 int gs, qbits; int64_t qn;   /* qn = byte in q4, per il guard OOB */
                 const uint8_t *gq; int gqt;  /* a GGUF matrix's blocks (st_gguf.h) and their ggml type */
#ifdef COLI_VULKAN
                 void *vk;           /* InkVk of the loaded tensor, shared by its wt_off_i
                                      * views (NULL = CPU only) */
                 int64_t vk_view;    /* this view's first element in the tensor (wt_off_i):
                                      * the key of its device copy, whatever the host holds */
                 const char *vk_name;/* the tensor's name, to read it back (ink_dho_reload) */
#endif
#ifdef COLI_CUDA
                 void *cut; int cutf;/* the backend's tensor (ColiCudaTensor) and its format, where
                                      * Inkling-2's CUDA chain moved the matrix (inkling2_cuchain.h) */
#endif
               } Wt;

typedef struct {
    float *in_ln, *post_ln;
    Wt q, k, v, r, o;                     /* projections */
    Wt ag;                                /* Inkling-2's attention gate, attn.gate_attn [H*hd, D]; absent on Inkling */
    float *qn, *kn;                       /* per-head rmsnorm [head_dim] */
    float *relp;                          /* [d_rel, ext] bias bank */
    float *k_cw, *v_cw, *a_cw, *m_cw;     /* sconv weights, [C*K] depthwise */
    /* dense layers */
    Wt dg, du, dd; float dgs;
    /* MoE layers */
    float *router, *rbias, rgs;           /* [E+ns, D], [E], scalar */
    Wt sh_g, sh_u, sh_d;                  /* shared experts [ns][I,D] etc. */
    struct Ink2Layer *x2;                 /* Inkling-2's own tensors (inkling2.h), NULL on Inkling */
    float *xgsc, *xusc, *xdsc;            /* Inkling-2 from a GGUF: each routed expert's gate, up and down
                                           * global scale [E] (its NVFP4 layers), NULL elsewhere */
} Layer;

/* ---------- routed-expert cache: LRU + optional pinned set ----------
 * Container snapshots keep the expert rows PACKED in RAM (int4 stays 4-bit:
 * ~28 MB/expert instead of ~57 unpacked, so the same budget caches twice the
 * experts); the matmul kernels unpack nibbles in-register. */
typedef struct {
    int eid; uint64_t used;
    int pinned;                           /* never evicted (usage-history pin) */
    int filled;                           /* 0 while queued for a parallel fill */
    uint8_t *p13, *p2; float *s13, *s2;   /* container: packed rows + row scales */
    int8_t *q13, *q2;                     /* bits>0: runtime-quantized int8 */
    float *f13, *f2;                      /* bits==0: raw f32 (oracle) */
    uint8_t *vk_rows;                     /* GGUF experts held interleaved: the file's rows for the
                                           * Vulkan tier while it reads them (ink_vk_slot_src) */
} Slot;
typedef struct {
    Slot *slots;
    int *slot_by_expert;                  /* expert id -> local slot, -1 if absent */
    int n, cap;
} LCache;

/* One conversation's state for a multiplexed serve (KV_SLOTS>1, serve_mux below):
 * its K and V (a sliding layer's ring), its four short-convolution banks, where it
 * stands and the record of the tokens it holds. The Model holds the conversation a
 * prefill runs on (ink_seq_swap trades it for a parked one); a multiplexed decode
 * step parks them all and reads each row's from its InkRow. */
typedef struct { float **K, **V; float **cs[4]; int kv_len, max_t; kv_prefix kvp; } InkSeq;   /* max_t: its K/V's rows (kv_alloc) */
typedef struct { InkSeq *seq; int pos; } InkRow;
static int g_ink_mux_slots = 1;   /* KV_SLOTS: the conversations a serve decodes at once */
static InkSeq *g_ink_mux_seq;     /* [slots]: the conversations the Model does not hold */
static int g_ink_mux_cur;         /* the slot the Model holds, -1 when every one is parked */
static int ink_mux_slot_idle(int k);   /* no request on slot k now (serve_mux) */
/* KV_SLOTS on the CUDA chain: every slot's K/V is the card's alone, packed Q8 (kv_alloc gives the
 * host none). A step the chain declines has no CPU step to fall to there: step_mm returns NULL
 * and sets g_ink_step_refused, serve_mux ends the request with an ERROR (ink_mux_refuse). */
static int g_ink_step_refused;
static int ink_kv_card_only(void) {
#ifdef COLI_CUDA
    return g_cu_chain && g_ink2cc_q8;
#else
    return 0;
#endif
}

typedef struct {
    Cfg c;
    shards S;
    shards Sq;                            /* container densa int4-gs64 (opzionale) */
    int has_q, q_loaded;                  /* has_q: container presente; q_loaded: tensori presi da li */
    int64_t q_bytes;
    int quant_bits;                       /* 0 = f32 experts (oracle mode) */
    int xq;                               /* experts on disk are a colibri container (U8 + .qs) */
    int gx;                               /* ... or a GGUF's (xq too, for the slabs): gate and up rows
                                           * of an expert in p13, down in p2, of each layer's types */
    int *gx_t;                            /* [layer][gate, up, down]: their ggml types */
    int *gx_h;                            /* ... as the slots hold them: interleaved by 16 rows where
                                           * coli_ggml_held_type says so (INK_ILV16=0: the file's) */
    Wt embed, lm_head;
    float *embed_norm, *final_norm;
    float *x2_out_query;                  /* Inkling-2: the output's attention residual query [D] */
    float *x2_loopq;                      /* Inkling-2-Mini: each loop layer's message queries [loop layers][4][D]: q, k, v, mlp */
    int x2_names;                         /* Inkling-2's routed experts: 1 gate_up_proj/down_proj (a container),
                                           * 2 the checkpoint's w13_weight/w2_weight, w13's gate and up rows
                                           * interleaved (even = gate) */
    Wt audio_enc;                         /* [mel_bins*mel_vocab, D] embedding table */
    float *audio_norm;                    /* audio tower RMSNorm [D]; NULL = no audio */
    struct Ink2Vision *vis;               /* Inkling-2's vision tower (inkling2_vision.h); NULL = none */
    struct Ink2Mtp *mtp;                  /* Inkling-2's drafter (inkling2_mtp.h, INK2_MTP=1); NULL = none */
    float *img; int img_n, img_next;      /* a request's image rows [img_n][D], the next one step_mm takes */
    Layer *L;
    LCache *cache;
    int64_t rb13, rb2;                    /* container row-bytes (0 = not container) */
    int xg64;                             /* the container's experts are int4 g64 (expert_ffn.h's planar
                                           * layout, an f32 scale per 64): Inkling-2's */
    int64_t ns13, ns2;                    /* an expert's scales: gate/up and down (2I and D, one a row;
                                           * with xg64 one a 64-block of each row) */
    uint32_t **eusage;                    /* per-layer expert selection counts */
    uint8_t **ehit;                       /* experts routed this turn, for HITS (dashboard Brain) */
    int npin;                             /* pinned experts per sparse layer */
    uint64_t clock, hits, miss;
    uint64_t ereq, euse;                  /* routed richiesti (topk) vs usati dopo TOPP */
    double t_fill, t_expert, t_shared, t_attn, t_route;   /* phase timers */
    float **K, **V; int kv_len, max_t;    /* per-layer [kv][kv_ring_rows][hd]; sliding layers are a t%window ring */
    float **cs[4];                        /* conv states, [n_layers][C*(K-1)] */
    double dense_load_s;
    /* KV prefix reuse: what the current K/V and conv states were built from.
     * See kv_prefix.h — recorded where the tokens are fed, never derived. */
    kv_prefix kvp;
#ifdef COLI_VULKAN
    void *vkchain;                        /* the dense chain's device state (inkling_chain.h), NULL until it runs */
    void *vkchain2;                       /* its layers on COLI_VK_DEV2's device, after the primary's (inkling_chain.h) */
    void *ink2chain;                      /* Inkling-2's dense chain (inkling2_chain.h), NULL until it runs */
#endif
#ifdef COLI_CUDA
    void *ink2cuchain;                    /* its CUDA twin (inkling2_cuchain.h) */
    int ink2_serve_decode;
#endif
    /* A multiplexed decode step (ink_step_rows): row s is the token at
     * mux_rows[s].pos of mux_rows[s].seq; NULL in every other forward. */
    const InkRow *mux_rows;
} Model;

/* ---------- utility ---------- */
static double now_s(void) { return compat_now_s(); }
static double rss_gb(void) { return compat_rss_gb(); }
static inline float *falloc(int64_t n) { return coli_falloc(n); }
static float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
static float siluf(float x) { return x / (1.f + expf(-x)); }
/* A routed expert's activation over its gate and up rows (g <- act(g, u)): SwiGLU, or on
 * Inkling-2 the softcapped one, softcap(g, gc) * sigmoid(g) * softcap(u, uc) (inkling2.h). */
static inline void ink_glu(const Cfg *c, float *g, const float *u, int64_t n) {
    if (c->v2) {
        const float gc = c->gate_cap, uc = c->up_cap;
        for (int64_t i = 0; i < n; i++) {
            const float gi = g[i], ui = u[i];
            g[i] = tanhf(gi / gc) * gc * (1.f / (1.f + expf(-gi))) * (tanhf(ui / uc) * uc);
        }
        return;
    }
    for (int64_t i = 0; i < n; i++) g[i] = siluf(g[i]) * u[i];
}
/* the logits after lm_head: Inkling-2 softcaps them (bit-exact scalar tanhf, no libmvec vectorization) */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#elif defined(__clang__)
__attribute__((noinline))
#endif
static void ink2_head_post(const Cfg *c, float *lo, int64_t n) {
    if (!c->v2 || c->logit_cap <= 0) return;
    static int use_omp = -1;
    if (use_omp < 0) { const char *e = getenv("COLI_INK2_HEAD_OMP"); use_omp = !(e && *e == '0'); }
    const float cap = c->logit_cap;
    #pragma omp parallel for schedule(static) if (use_omp && n >= 16384)
    for (int64_t i = 0; i < n; i++) lo[i] = tanhf(lo[i] / cap) * cap;
}

/* A GGUF expert in its slot (m->gx): gate and up rows on one quantization of x into
 * g[0..I) and g[I..2I), the SwiGLU into g, then hh = down g; ggml_quants.h kernels. */
static void ink_gx_expert(const Model *m, int layer, const Slot *e, const float *xs, float *g, float *hh) {
    const int64_t D = m->c.hidden, I = m->c.moe_inter;
    const int *t3 = m->gx_h + 3 * layer;
    ColiTensorView vg = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p13, NULL, 0, 0, I, D, 1, (uint32_t)t3[0], NULL };
    ColiTensorView vu = vg;
    vu.data = e->p13 + I * gq_row_bytes(t3[0], D); vu.block_columns = (uint32_t)t3[1];
    ColiTensorView vd = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p2, NULL, 0, 0, D, I, 1, (uint32_t)t3[2], NULL };
    if (coli_ggml_matmul2(g, &vg, g + I, &vu, xs, 1)) { fprintf(stderr, "layer %d: GGUF expert gate/up failed\n", layer); exit(1); }
    const Layer *ly = &m->L[layer];   /* Inkling-2: the expert's global scales, which its GGUF rows lack */
    if (ly->xgsc) {
        const float gs = ly->xgsc[e->eid], us = ly->xusc[e->eid];
        for (int64_t k = 0; k < I; k++) { g[k] *= gs; g[I + k] *= us; }
    }
    ink_glu(&m->c, g, g + I, I);
    if (coli_ggml_matmul(hh, &vd, g, 1)) { fprintf(stderr, "layer %d: GGUF expert down failed\n", layer); exit(1); }
    if (ly->xdsc) { const float ds = ly->xdsc[e->eid]; for (int64_t d = 0; d < D; d++) hh[d] *= ds; }
}

/* A prompt round's GGUF experts by expert (INK_GX_GROUP, on): each slot's pairs in one call of n rows, so
 * x is quantized once for them and each weight row read once, not once a pair (and three parallel regions an
 * expert instead of three a pair). The outputs go into hb at their pair's place (t - base) for the caller to
 * sum in pair order, as the per-pair loop does. Each row keeps its own bits where the type has an R16 form
 * (NVFP4, Q8_0, the K-quants held so: gq_matmul_act runs gq_r16_rows for any number of rows); past
 * GQ_EXACT_ROWS rows a type without one takes gq_matmul_act's prompt kernels, as every engine's prompt does.
 * Inkling-2-Mini UD-Q4_K_XL on a Ryzen 7 8700GE: 45% of a prompt's time was gq_r16_nvfp4_rows a pair at a time. */
static int ink_gx_group_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("INK_GX_GROUP"); on = !(e && *e == '0'); }
    return on;
}
typedef struct { float *x, *g, *u, *h; Slot **gs; int *gi, *gp, *go, *gf; int64_t cap, rows; } InkGxScratch;
static int ink_gx_scratch(InkGxScratch *sc, int64_t n, int64_t D, int64_t I) {
    if (n <= sc->cap) return 1;
    free(sc->x); free(sc->g); free(sc->u); free(sc->h); free(sc->gs); free(sc->gi); free(sc->gp); free(sc->go); free(sc->gf);
    memset(sc, 0, sizeof *sc);
    sc->x = malloc((size_t)(n * D) * sizeof(float)); sc->h = malloc((size_t)(n * D) * sizeof(float));
    sc->g = malloc((size_t)(n * I) * sizeof(float)); sc->u = malloc((size_t)(n * I) * sizeof(float));
    sc->gs = malloc((size_t)n * sizeof(Slot *)); sc->gi = malloc((size_t)n * sizeof(int)); sc->gp = malloc((size_t)n * sizeof(int));
    sc->go = malloc((size_t)(n + 1) * sizeof(int)); sc->gf = malloc((size_t)(n + 1) * sizeof(int));
    if (!sc->x || !sc->h || !sc->g || !sc->u || !sc->gs || !sc->gi || !sc->gp || !sc->go || !sc->gf) return 0;
    sc->cap = n;
    return 1;
}
static void ink_gx_round(const Model *m, int layer, Slot *const *use, int64_t base, int64_t end, int K, const float *x,
                         float *hb, InkGxScratch *sc) {
    const int64_t D = m->c.hidden, I = m->c.moe_inter;
    const int n = (int)(end - base);
    int ng = 0;
    for (int t = 0; t < n; t++) {   /* the round's slots in the order the pairs name them */
        Slot *e = use[t];
        if (!e) { sc->gi[t] = -1; continue; }
        int gj = -1;
        for (int j = ng - 1; j >= 0 && gj < 0; j--) if (sc->gs[j] == e) gj = j;
        if (gj < 0) { gj = ng++; sc->gs[gj] = e; sc->go[gj + 1] = 0; }
        sc->gi[t] = gj; sc->go[gj + 1]++;
    }
    sc->go[0] = 0;
    for (int j = 0; j < ng; j++) { sc->go[j + 1] += sc->go[j]; sc->gf[j] = sc->go[j]; }
    for (int t = 0; t < n; t++) if (sc->gi[t] >= 0) sc->gp[sc->gf[sc->gi[t]]++] = t;
    const int *t3 = m->gx_h + 3 * layer;
    const Layer *ly = &m->L[layer];
    for (int j = 0; j < ng; j++) {
        const Slot *e = sc->gs[j];
        const int *rows = sc->gp + sc->go[j], nr = sc->go[j + 1] - sc->go[j];
        #pragma omp parallel for schedule(static) if (nr > 4)
        for (int r = 0; r < nr; r++)
            memcpy(sc->x + (int64_t)r * D, x + ((base + rows[r]) / K) * D, (size_t)D * sizeof(float));
        ColiTensorView vg = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p13, NULL, 0, 0, I, D, 1, (uint32_t)t3[0], NULL };
        ColiTensorView vu = vg;
        vu.data = e->p13 + I * gq_row_bytes(t3[0], D); vu.block_columns = (uint32_t)t3[1];
        ColiTensorView vd = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p2, NULL, 0, 0, D, I, 1, (uint32_t)t3[2], NULL };
        if (coli_ggml_matmul2(sc->g, &vg, sc->u, &vu, sc->x, nr)) { fprintf(stderr, "layer %d: GGUF expert gate/up failed\n", layer); exit(1); }
        /* the rows' activations over the threads (Inkling-2's softcapped SwiGLU: two tanhf and an expf an
         * element, the CPU's time once the weights are read once an expert); each element's arithmetic its own */
        #pragma omp parallel for schedule(static) if (nr > 1)
        for (int r = 0; r < nr; r++) {
            float *gr = sc->g + (int64_t)r * I, *ur = sc->u + (int64_t)r * I;
            if (ly->xgsc) {
                const float gsc = ly->xgsc[e->eid], usc = ly->xusc[e->eid];
                for (int64_t k = 0; k < I; k++) { gr[k] *= gsc; ur[k] *= usc; }
            }
            ink_glu(&m->c, gr, ur, I);
        }
        if (coli_ggml_matmul(sc->h, &vd, sc->g, nr)) { fprintf(stderr, "layer %d: GGUF expert down failed\n", layer); exit(1); }
        const float dsc = ly->xdsc ? ly->xdsc[e->eid] : 1.f;
        #pragma omp parallel for schedule(static) if (nr > 4)
        for (int r = 0; r < nr; r++) {
            float *hr = hb + (int64_t)rows[r] * D;
            const float *src = sc->h + (int64_t)r * D;
            if (ly->xdsc) for (int64_t d = 0; d < D; d++) hr[d] = src[d] * dsc;
            else memcpy(hr, src, (size_t)D * sizeof(float));
        }
    }
}

/* A decode step's GGUF experts (S == 1, INK_GX_GROUP): every expert's gate and up rows in one parallel region
 * and every expert's down rows in one more, instead of three regions an expert (sixteen a layer): the kernels
 * coli_ggml_matmul{,2} run for one activation row, gq_r16_rows on an R16 form's groups of 16 and gq_row_all on
 * a row, so each output keeps its bits; the activations over the threads too. -1: a type or a shape these
 * kernels do not take (the pair loop runs). Inkling-2-Mini's decode: a quarter of its samples were in libgomp. */
static inline int ink_gx_unit_of(int t, int O) {
#ifdef GQ_R16_ON
    if (gq_r16_base(t) >= 0) return O % 16 == 0 ? 16 : 0;
#endif
    return 1;
}
static inline void ink_gx_unit(float *y, const gq_act *a, const uint8_t *W, int t, int I, int o, int u) {
    const int64_t rb = gq_row_bytes(t, I);
#ifdef GQ_R16_ON
    if (u == 16) { gq_r16_rows(t, y + o, 16, W + (int64_t)o * rb, a, I); return; }
#endif
    for (int j = 0; j < u; j++) gq_row_all(y + o + j, 1, a, W + (int64_t)(o + j) * rb, t, I);
}
static int ink_gx_decode(const Model *m, int layer, Slot *const *use, int n, const float *x, float *hb, InkGxScratch *sc) {
    const int D = m->c.hidden, I = m->c.moe_inter;
    const int *t3 = m->gx_h + 3 * layer;
    const int tg = t3[0], tu = t3[1], td = t3[2];
    if (!gq_int_ok(tg, D) || !gq_int_ok(tu, D) || !gq_int_ok(td, I)) return -1;
    const int ug = ink_gx_unit_of(tg, I), uu = ink_gx_unit_of(tu, I), ud = ink_gx_unit_of(td, D);
    if (!ug || !uu || !ud) return -1;
    if (n > 64) return -1;
    static gq_act ax, ah;   /* the engine's thread: the workers read them through the pointers below */
    gq_act *pax = &ax, *pah = &ah;
    if (gq_act_set(pax, x, 1, D)) return -1;
    int pr[64], np = 0;   /* the pairs that compute: rows of sc->g / sc->u / sc->h */
    for (int t = 0; t < n; t++) if (use[t]) pr[np++] = t;
    if (np < 1) return 0;
    const int gG = I / ug, gU = I / uu, per = gG + gU;
    float *G = sc->g, *U = sc->u, *Hh = sc->h;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < np * per; r++) {
        const int k = r / per, q = r % per;
        const Slot *e = use[pr[k]];
        if (q < gG) ink_gx_unit(G + (int64_t)k * I, pax, e->p13, tg, D, q * ug, ug);
        else        ink_gx_unit(U + (int64_t)k * I, pax, e->p13 + (int64_t)I * gq_row_bytes(tg, D), tu, D, (q - gG) * uu, uu);
    }
    const Layer *ly = &m->L[layer];
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < np; k++) {
        float *gr = G + (int64_t)k * I, *ur = U + (int64_t)k * I;
        const Slot *e = use[pr[k]];
        if (ly->xgsc) {
            const float gsc = ly->xgsc[e->eid], usc = ly->xusc[e->eid];
            for (int i = 0; i < I; i++) { gr[i] *= gsc; ur[i] *= usc; }
        }
        ink_glu(&m->c, gr, ur, I);
    }
    if (gq_act_set(pah, G, np, I)) return -1;   /* row k: expert k's hidden, quantized as on its own */
    const int gD = D / ud;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < np * gD; r++) {
        const int k = r / gD, o = (r % gD) * ud;
        gq_act one = *pah; one.S = 1; one.q = pah->q + (int64_t)k * I; one.d = pah->d + (int64_t)k * (I / 32);
        one.s = pah->s + (int64_t)k * (I / 16); one.l4 = pah->l4 ? pah->l4 + (int64_t)k * (I / 4) : NULL;
        ink_gx_unit(Hh + (int64_t)k * D, &one, use[pr[k]]->p2, td, I, o, ud);
    }
    for (int k = 0; k < np; k++) {
        const Slot *e = use[pr[k]];
        float *hr = hb + (int64_t)pr[k] * D;
        const float *src = Hh + (int64_t)k * D;
        if (ly->xdsc) { const float dsc = ly->xdsc[e->eid]; for (int d = 0; d < D; d++) hr[d] = src[d] * dsc; }
        else memcpy(hr, src, (size_t)D * sizeof(float));
    }
    return 0;
}

/* TOPP=p (0..1): top-p adattivo sui routed — tieni gli esperti fino al peso
 * cumulato p. 0 = spento (default): tutti i topk, calcolo invariato. */
static float g_topp = 0.f;

#include "matmul_f32.h"   /* y[S,O] = x[S,I] @ W^T, W [O,I] f32 row-major */
#include "expert_ffn.h"   /* int4 g64 rows (an Inkling-2 container's routed experts): xf_dot_f32 */

/* An int4 g64 expert at one row x: gate rows, then up rows, then down (expert_ffn.h's planar
 * rows, one f32 scale per 64). The rows go over the threads, as matmul_q4 sends the int4
 * container's; each row is xf_dot_f32's sum, so the bits do not depend on the threads. */
static void ink_xg64_expert(const Model *m, const Slot *e, const float *xs, float *g, float *hh) {
    const int D = m->c.hidden, I = m->c.moe_inter;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < 2*I; r++)
        g[r] = xf_dot_f32(e->p13 + (int64_t)r * (D / 2), e->s13 + (int64_t)r * (D / XF_BLOCK), xs, D);
    ink_glu(&m->c, g, g + I, I);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < D; o++)
        hh[o] = xf_dot_f32(e->p2 + (int64_t)o * (I / 2), e->s2 + (int64_t)o * (I / XF_BLOCK), g, I);
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
#include <immintrin.h>
#define HAVE_BF16_DOT 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* bf16-weight matmul: activations rounded to bf16 per row (matches the HF
 * bf16 reference numerics), hardware vdpbf16ps dot where available,
 * shift-to-f32 scalar otherwise. */
static void matmul_h(float *y, const float *x, const uint16_t *W, int S, int I, int O) {
#ifdef HAVE_BF16_DOT
    if (I % 32 == 0) {
        uint16_t *xh = malloc((size_t)S * I * sizeof(uint16_t));
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            uint16_t *xd = xh + (int64_t)s * I;
            for (int i = 0; i < I; i += 32) {
                __m512 a = _mm512_loadu_ps(xs + i), b = _mm512_loadu_ps(xs + i + 16);
                _mm512_storeu_si512(xd + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
            }
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint16_t *w = W + (int64_t)o * I;
            int s = 0;
            for (; s + 3 < S; s += 4) {
                const uint16_t *x0 = xh + (int64_t)(s+0)*I;
                const uint16_t *x1 = xh + (int64_t)(s+1)*I;
                const uint16_t *x2 = xh + (int64_t)(s+2)*I;
                const uint16_t *x3 = xh + (int64_t)(s+3)*I;
                __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                for (int i = 0; i < I; i += 32) {
                    __m512bh wb = (__m512bh)_mm512_loadu_si512(w + i);
                    a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512(x0 + i), wb);
                    a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512(x1 + i), wb);
                    a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_loadu_si512(x2 + i), wb);
                    a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_loadu_si512(x3 + i), wb);
                }
                y[(int64_t)(s+0)*O + o] = _mm512_reduce_add_ps(a0);
                y[(int64_t)(s+1)*O + o] = _mm512_reduce_add_ps(a1);
                y[(int64_t)(s+2)*O + o] = _mm512_reduce_add_ps(a2);
                y[(int64_t)(s+3)*O + o] = _mm512_reduce_add_ps(a3);
            }
            for (; s < S; s++) {
                const uint16_t *xs = xh + (int64_t)s*I;
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < I; i += 32)
                    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(xs + i),
                                                (__m512bh)_mm512_loadu_si512(w + i));
                y[(int64_t)s*O + o] = _mm512_reduce_add_ps(acc);
            }
        }
        free(xh);
        return;
    }
#endif
    /* Prefill tile: decode each bf16 weight once for four independent rows.
     * The rounding is spelled out as one fused multiply-add in every path
     * below, tile and scalar alike: a separate multiply and add is fused or
     * not at the optimizer's discretion (-ffp-contract=fast fuses it under
     * -mtune=skylake and leaves it alone under generic tuning, #1864), so
     * the tile and the single-row loop could round differently. Every SIMD
     * lane still accumulates i=0..I-1 in the original order. */
#if defined(__AVX2__) && defined(__FMA__)
    if (S > 1) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint16_t *w = W + (int64_t)o * I;
            int s = 0;
            for (; s + 3 < S; s += 4) {
                const float *x0 = x + (int64_t)(s+0)*I;
                const float *x1 = x + (int64_t)(s+1)*I;
                const float *x2 = x + (int64_t)(s+2)*I;
                const float *x3 = x + (int64_t)(s+3)*I;
                __m128 acc = _mm_setzero_ps();
                for (int i = 0; i < I; i++) {
                    union { uint32_t u; float f; } v = { (uint32_t)w[i] << 16 };
                    __m128 xv = _mm_set_ps(x3[i], x2[i], x1[i], x0[i]);
                    acc = _mm_fmadd_ps(xv, _mm_set1_ps(v.f), acc);
                }
                float a[4]; _mm_storeu_ps(a, acc);
                y[(int64_t)(s+0)*O + o] = a[0]; y[(int64_t)(s+1)*O + o] = a[1];
                y[(int64_t)(s+2)*O + o] = a[2]; y[(int64_t)(s+3)*O + o] = a[3];
            }
            for (; s < S; s++) {
                const float *xs = x + (int64_t)s * I;
                float acc = 0.f;
                for (int i = 0; i < I; i++) {
                    union { uint32_t u; float f; } v = { (uint32_t)w[i] << 16 };
                    acc = fmaf(xs[i], v.f, acc);
                }
                y[(int64_t)s * O + o] = acc;
            }
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) {
                union { uint32_t u; float f; } v = { (uint32_t)w[i] << 16 };
                acc = fmaf(xs[i], v.f, acc);
            }
            y[(int64_t)s * O + o] = acc;
        }
    }
}

/* dispatch on where the weight lives */
/* y[S,O] = x[S,I] @ W^T con W int4 GROUP-scaled: nibble +8, low = colonna pari,
 * una scala f32 ogni `gs` elementi lungo I (ng = ceil(I/gs) scale per riga).
 * Differenza da matmul_q4 (per-riga): la scala cambia DENTRO la riga, quindi
 * l'accumulo va chiuso a ogni gruppo invece che una volta sola a fine riga. */
#if defined(__AVX2__) && defined(__FMA__)
static inline float matmul_i4g_row_fma(const float *xs, const uint8_t *w,
                                       const float *sc, int I, int gs, int ng) {
    __m128 acc = _mm_setzero_ps();
    for (int g = 0; g < ng; g++) {
        int i0 = g*gs, i1 = i0+gs; if (i1 > I) i1 = I;
        __m128 part = _mm_setzero_ps();
        for (int i = i0; i < i1; i++) {
            uint8_t b = w[i >> 1]; int q = (i & 1) ? (b >> 4) : (b & 15);
            part = _mm_fmadd_ss(_mm_set_ss(xs[i]), _mm_set_ss((float)(q-8)), part);
        }
        acc = _mm_add_ss(acc, _mm_mul_ss(part, _mm_set_ss(sc[g])));
    }
    return _mm_cvtss_f32(acc);
}
#endif
static void matmul_i4g(float *y, const float *x, const uint8_t *p, const float *scale,
                       int S, int I, int O, int gs) {
    int ng = (I + gs - 1) / gs;
    int64_t rb = (I + 1) / 2;
#if defined(__AVX2__) && defined(__FMA__)
    /* Four prompt rows share nibble unpack and scale loads.  The explicit FMA
     * for each lane and the group-boundary mul+add match the scalar kernel's
     * generated operation order bit for bit. */
    if (S > 1) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = p + (int64_t)o * rb;
            const float *sc = scale + (int64_t)o * ng;
            int s = 0;
            for (; s + 3 < S; s += 4) {
                const float *x0 = x + (int64_t)(s+0)*I, *x1 = x + (int64_t)(s+1)*I;
                const float *x2 = x + (int64_t)(s+2)*I, *x3 = x + (int64_t)(s+3)*I;
                __m128 acc = _mm_setzero_ps();
                for (int g = 0; g < ng; g++) {
                    int i0 = g*gs, i1 = i0+gs; if (i1 > I) i1 = I;
                    __m128 part = _mm_setzero_ps();
                    for (int i = i0; i < i1; i++) {
                        uint8_t b = w[i >> 1]; int q = (i & 1) ? (b >> 4) : (b & 15);
                        __m128 xv = _mm_set_ps(x3[i], x2[i], x1[i], x0[i]);
                        part = _mm_fmadd_ps(xv, _mm_set1_ps((float)(q-8)), part);
                    }
                    acc = _mm_add_ps(acc, _mm_mul_ps(part, _mm_set1_ps(sc[g])));
                }
                float a[4]; _mm_storeu_ps(a, acc);
                y[(int64_t)(s+0)*O + o] = a[0]; y[(int64_t)(s+1)*O + o] = a[1];
                y[(int64_t)(s+2)*O + o] = a[2]; y[(int64_t)(s+3)*O + o] = a[3];
            }
            for (; s < S; s++) {
                const float *xs = x + (int64_t)s*I;
                y[(int64_t)s*O + o] = matmul_i4g_row_fma(xs, w, sc, I, gs, ng);
            }
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint8_t *w = p + (int64_t)o * rb;
        const float *sc = scale + (int64_t)o * ng;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
#if defined(__AVX2__) && defined(__FMA__)
            y[(int64_t)s * O + o] = matmul_i4g_row_fma(xs, w, sc, I, gs, ng);
#else
            float acc = 0.f;
            for (int g = 0; g < ng; g++) {
                int i0 = g * gs, i1 = i0 + gs; if (i1 > I) i1 = I;
                float part = 0.f;
                for (int i = i0; i < i1; i++) {
                    uint8_t b = w[i >> 1];
                    int q = (i & 1) ? (b >> 4) : (b & 0x0F);
                    part += xs[i] * (float)(q - 8);
                }
                acc += part * sc[g];               /* scala chiusa per gruppo */
            }
            y[(int64_t)s * O + o] = acc;
#endif
        }
    }
}
/* int8 per-riga (embed/lm_head: sensibili, non vanno a 4 bit) */
static void matmul_i8r(float *y, const float *x, const int8_t *q, const float *scale,
                       int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I; float sc = scale[o];
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) acc += xs[i] * (float)w[i];
            y[(int64_t)s * O + o] = acc * sc;
        }
    }
}

#ifdef COLI_VULKAN
/* Device copies of one loaded tensor. A Wt travels by value and the shared
 * experts are read through wt_off_i views of one fused [ns][R,I] tensor, so the
 * cache cannot live in the copy matmul_w receives: it lives in a table the
 * loaded Wt points to and every view copies, one entry per view (keyed by the
 * view's first weight). Released with the tensor it belongs to. */
typedef struct { int64_t view; int used; ColiVkTensor *t; int dead; } InkVkView;
/* gone: the device holds the tensor alone (COLI_VK_DENSE_HOST): fmt and gs are the ones
 * its views went up in, home the loaded Wt the CPU reads it back into. */
typedef struct { int n, fmt, gs, gone; Wt *home; InkVkView e[]; } InkVk;

/* The shader format that reads a weight exactly as the CPU kernel does, 0 for none.
 * int8 per row (matmul_i8r) is fmt 1; int4 group-scaled with +8 nibbles and the low
 * nibble on the even column (matmul_i4g) is fmt 4; f32 (matmul) is fmt 10; bf16
 * (matmul_h) is fmt 11 -- except where matmul_h rounds the activations to bf16
 * (the AVX512-BF16 dot), which the shader does not: there bf16 stays on the CPU. */
static int ink_vk_fmt(const Wt *w) {
    if (w->q4) return w->qbits == 8 ? 1 : (w->qbits == 4 && w->gs >= 8 && w->gs % 8 == 0) ? 4 : 0;
    if (w->f) return 10;
#ifndef HAVE_BF16_DOT
    if (w->h) return 11;
#endif
    return 0;
}
/* Attach a table to a loaded tensor the shader can read; returns its fmt, or 0. */
static int ink_vk_attach(Wt *w, int views) {
    int fmt = ink_vk_fmt(w);
    if (!fmt || w->vk || views < 1) return 0;
    InkVk *v = calloc(1, sizeof(*v) + (size_t)views * sizeof(v->e[0]));
    if (!v) return 0;
    v->n = views; v->fmt = fmt; v->gs = w->q4 ? w->gs : 0; v->home = w;
    w->vk = v;
    return fmt;
}
static void ink_vk_release(Wt *w) {
    InkVk *v = w->vk;
    if (!v) return;
    for (int k = 0; k < v->n; k++) if (v->e[k].t) coli_vk_tensor_free(v->e[k].t);
    free(v);
    w->vk = NULL;
}
/* 1 when y was computed on the device. One command buffer in the backend:
 * main thread only, never from inside a parallel region. */
/* The entry of a view (keyed by its first element in the tensor), claimed on first use;
 * NULL when every entry belongs to another view. */
static InkVkView *ink_vk_entry(InkVk *v, int64_t view) {
    for (int k = 0; k < v->n; k++) {
        InkVkView *e = &v->e[k];
        if (e->used && e->view != view) continue;
        e->used = 1; e->view = view;
        return e;
    }
    return NULL;
}
static int ink_vk_matmul(float *y, const float *x, const Wt *W, int S, int I, int O) {
    InkVk *v = W->vk;
    if (!g_vk_ready || !v) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    int fmt = v->gone ? v->fmt : ink_vk_fmt(W);
    const void *data = W->q4 ? (const void *)W->q4 : W->f ? (const void *)W->f : (const void *)W->h;
    if (!fmt || (!data && !v->gone)) return 0;
    InkVkView *e = ink_vk_entry(v, W->vk_view);
    if (!e || e->dead || (v->gone && !e->t)) return 0;   /* gone: only a copy made before the drop serves */
    if (coli_vk_matmul(&e->t, y, x, data, W->q4 ? W->qs : NULL, fmt, S, I, O, v->gs))
        return 1;
    if (!e->t) e->dead = 1;              /* refused at upload: this view stays on the CPU */
    return 0;
}
/* A view's device copy, made now if it is not there yet (the chain's tensors and the
 * eager upload of COLI_VK_DENSE_HOST); NULL when the view has none. */
static ColiVkTensor *ink_vk_view_tensor(const Wt *W, int I, int O) {
    InkVk *v = W->vk;
    if (!v) return NULL;
    int fmt = v->gone ? v->fmt : ink_vk_fmt(W);
    const void *data = W->q4 ? (const void *)W->q4 : W->f ? (const void *)W->f : (const void *)W->h;
    if (!fmt || (!data && !v->gone)) return NULL;
    InkVkView *e = ink_vk_entry(v, W->vk_view);
    if (!e || e->dead) return NULL;
    if (!e->t && (v->gone || !coli_vk_tensor_ensure(&e->t, data, W->q4 ? W->qs : NULL, fmt, I, O, v->gs))) {
        e->dead = 1; return NULL;
    }
    return e->t;
}
static Wt ink_dho_reload(Wt W, int I);   /* below, beside load_w */
static void ink_vk_report(void) {
    if (g_vk_ready)
        fprintf(stderr, "[VK] inkling: %llu matmuls on the GPU\n", coli_vk_matmul_calls());
}
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(HAVE_BF16_DOT)
/* Inkling-2's bf16 matrices on an AVX2 host (the default x86-64-v3 build): eight lanes of fma
 * a row, summed by one fixed tree at the end. matmul_h's path there keeps one chain a row, the
 * order Inkling's numerics were fixed in, and is bound by the fma's latency: Inkling-2-Small's
 * attention took 13.3 s of a 54 s run on an i5-13500. Every row has its own accumulators in
 * the same order whatever S, so a row's bits are the same in a prompt and in decode. Inkling
 * keeps matmul_h (g_ink_hl stays 0). */
#define INK_HL 1
static int g_ink_hl = 0;
static inline __m256 ink_bf16x8(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}
static inline float ink_hsum8(__m256 v) {   /* (l0+l4 + l2+l6) + (l1+l5 + l3+l7) */
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static void matmul_h_lanes(float *y, const float *x, const uint16_t *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        int s = 0;
        for (; s + 3 < S; s += 4) {   /* each weight row widened once for four rows of x */
            const float *x0 = x + (int64_t)(s+0)*I, *x1 = x + (int64_t)(s+1)*I;
            const float *x2 = x + (int64_t)(s+2)*I, *x3 = x + (int64_t)(s+3)*I;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < I; i += 8) {
                const __m256 wv = ink_bf16x8(w + i);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), wv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), wv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), wv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), wv, a3);
            }
            y[(int64_t)(s+0)*O + o] = ink_hsum8(a0); y[(int64_t)(s+1)*O + o] = ink_hsum8(a1);
            y[(int64_t)(s+2)*O + o] = ink_hsum8(a2); y[(int64_t)(s+3)*O + o] = ink_hsum8(a3);
        }
        for (; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            __m256 a = _mm256_setzero_ps();
            for (int i = 0; i < I; i += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(xs + i), ink_bf16x8(w + i), a);
            y[(int64_t)s * O + o] = ink_hsum8(a);
        }
    }
}
#endif

#ifdef COLI_INKLING_SHARED_BATCH_TEST
static uint64_t g_matmul_w_calls;
#endif
static void matmul_w(float *y, const float *x, Wt W, int S, int I, int O) {
#ifdef COLI_INKLING_SHARED_BATCH_TEST
    g_matmul_w_calls++;
#endif
#ifdef COLI_VULKAN
    if (W.vk && ((InkVk *)W.vk)->gone) {   /* the device holds it alone */
        if (ink_vk_matmul(y, x, &W, S, I, O)) return;
        W = ink_dho_reload(W, I);          /* the CPU needs it after all (a lost device): from disk */
    }
#endif
#ifdef COLI_CUDA
    if (W.cut) {   /* the CUDA chain's tensor (inkling2_cuchain.h): the step it declined */
        ColiCudaTensor *t = (ColiCudaTensor *)W.cut;
        if (coli_cuda_matmul(&t, y, x, NULL, NULL, W.cutf, S, I, O, g_ink_cuda_dev, 0)) return;
        fprintf(stderr, "cuda matmul failed and host copy was freed\n"); exit(1);
    }
    if (W.dev) {
        if (ink_cuda_matmul_bf16(y, x, W.dev, S, I, O) == 0) return;
        fprintf(stderr, "cuda matmul failed and host copy was freed\n"); exit(1);
    }
#endif
    if (W.gq) {   /* GGUF: ggml_quants.h, the activations quantized once per call */
        ColiTensorView v = { COLI_TENSOR_GGML, COLI_SCALE_NONE, W.gq, NULL, (size_t)W.qn, 0, O, I, 1, (uint32_t)W.gqt, NULL };
        if (gq_row_bytes(W.gqt, I) * (int64_t)O > W.qn || coli_ggml_matmul(y, &v, x, S)) {
            fprintf(stderr, "GGUF matmul: %s rows of %d do not fit %lld bytes (O=%d)\n",
                    gq_type_name(W.gqt), I, (long long)W.qn, O); exit(1);
        }
        return;
    }
    if (W.q4) {
        /* guard: il container e' un file, non un invariante — se la geometria non
         * torna si esce invece di leggere fuori dal buffer. */
        int64_t need = W.qbits == 8 ? (int64_t)O * I : (int64_t)O * ((I + 1) / 2);
        if (need > W.qn) {
            fprintf(stderr, "dense q4: geometria incoerente (serve %lld B, ho %lld) I=%d O=%d\n",
                    (long long)need, (long long)W.qn, I, O); exit(1);
        }
#ifdef COLI_VULKAN
        if (W.vk && ink_vk_matmul(y, x, &W, S, I, O)) return;
#endif
        if (W.qbits == 8) matmul_i8r(y, x, (const int8_t*)W.q4, W.qs, S, I, O);
        else              matmul_i4g(y, x, W.q4, W.qs, S, I, O, W.gs);
        return;
    }
#ifdef COLI_VULKAN
    if (W.vk && ink_vk_matmul(y, x, &W, S, I, O)) return;
#endif
#ifdef INK_HL
    if (!W.f && g_ink_hl && I % 8 == 0) { matmul_h_lanes(y, x, W.h, S, I, O); return; }
#endif
    if (W.f) matmul(y, x, W.f, S, I, O);
    else     matmul_h(y, x, W.h, S, I, O);
}

/* y[1,O] = x @ q^T, int8 weights + per-row scale. Fast path: activations
 * quantized Q8 per 32-block, VNNI (or maddubs) int8 dot — same family as
 * glm.c's IDOT kernels; IDOT=0 falls back to the byte-exact scalar route. */
#if defined(__AVX2__)
static inline __m256i i8dot_block(__m256i acc, __m256i a, __m256i b) {
    __m256i ax = _mm256_sign_epi8(a, a);        /* |a| as u8 */
    __m256i sy = _mm256_sign_epi8(b, a);        /* b * sign(a) */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, ax, sy);
#else
    __m256i p = _mm256_maddubs_epi16(ax, sy);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
#endif
}
#endif
static void matmul_q(float *y, const float *x, const int8_t *q, const float *scale, int I, int O) {
#if defined(__AVX2__)
    static int idot = -1;
    /* Opt-in (IDOT=1), not default: the fast path only exists under __AVX2__
     * and quantizes ACTIVATIONS per 32-block — the same model produced
     * different tokens on x86 vs ARM with the old on-by-default. Same class
     * and same fix as olmoe (#1044) and qwen36 (#712 review). */
    if (idot < 0) { const char *e = getenv("IDOT"); idot = (e && atoi(e)); }
    if (idot && I % 32 == 0 && I <= 8192) {
        int nb = I / 32;
        int8_t xi[8192]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b*32;
            float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am/127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f/s;
            for (int i = 0; i < 32; i++) xi[b*32+i] = (int8_t)lrintf(xb[i]*inv);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) {
                __m256i vacc = i8dot_block(_mm256_setzero_si256(),
                                           _mm256_loadu_si256((const __m256i*)(xi + b*32)),
                                           _mm256_loadu_si256((const __m256i*)(w + b*32)));
                __m128i lo = _mm256_castsi256_si128(vacc), hi = _mm256_extracti128_si256(vacc, 1);
                __m128i s4 = _mm_add_epi32(lo, hi);
                s4 = _mm_hadd_epi32(s4, s4); s4 = _mm_hadd_epi32(s4, s4);
                acc += xs[b] * (float)_mm_cvtsi128_si32(s4);
            }
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        float acc = 0.f;
        for (int i = 0; i < I; i++) acc += x[i] * (float)w[i];
        y[o] = acc * scale[o];
    }
}

/* y[1,O] = x @ W^T with W kept PACKED int4 (low nibble = even column, +8
 * offset, per-row scale — the on-disk container layout, cached as-is).
 * Nibbles unpack in-register: same numeric result as unpack-to-int8 +
 * matmul_q, half the cache footprint. IDOT=0 keeps the byte-exact scalar. */
static void matmul_q4(float *y, const float *x, const uint8_t *p, const float *scale, int I, int O) {
#if defined(__AVX2__)
    static int idot = -1;
    /* Opt-in (IDOT=1), not default: the fast path only exists under __AVX2__
     * and quantizes ACTIVATIONS per 32-block — the same model produced
     * different tokens on x86 vs ARM with the old on-by-default. Same class
     * and same fix as olmoe (#1044) and qwen36 (#712 review). */
    if (idot < 0) { const char *e = getenv("IDOT"); idot = (e && atoi(e)); }
    if (idot && I % 32 == 0 && I <= 8192) {
        int nb = I / 32;
        int8_t xi[8192]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b*32;
            float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am/127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f/s;
            for (int i = 0; i < 32; i++) xi[b*32+i] = (int8_t)lrintf(xb[i]*inv);
        }
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256i b8 = _mm256_set1_epi8(8);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = p + (int64_t)o * (I/2);
            float acc = 0.f;
            for (int b = 0; b < nb; b++) {
                __m128i by = _mm_loadu_si128((const __m128i*)(w + b*16));  /* 16 B = 32 nibbles */
                __m128i lo = _mm_and_si128(by, m4);                        /* even columns */
                __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);     /* odd columns  */
                __m256i nib = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi),  /* cols 16..31 */
                                               _mm_unpacklo_epi8(lo, hi)); /* cols  0..15 */
                nib = _mm256_sub_epi8(nib, b8);
                __m256i vacc = i8dot_block(_mm256_setzero_si256(),
                                           _mm256_loadu_si256((const __m256i*)(xi + b*32)), nib);
                __m128i l = _mm256_castsi256_si128(vacc), h = _mm256_extracti128_si256(vacc, 1);
                __m128i s4 = _mm_add_epi32(l, h);
                s4 = _mm_hadd_epi32(s4, s4); s4 = _mm_hadd_epi32(s4, s4);
                acc += xs[b] * (float)_mm_cvtsi128_si32(s4);
            }
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint8_t *w = p + (int64_t)o * (I/2);
        float acc = 0.f;
        for (int i = 0; i < I; i += 2) {
            uint8_t byte = w[i/2];
            acc += x[i]   * (float)((int)(byte & 0xF) - 8);
            acc += x[i+1] * (float)((int)(byte >> 4)  - 8);
        }
        y[o] = acc * scale[o];
    }
}

static void quantize_rows(const float *w, int8_t *q, float *scale, int O, int I, int bits) {
    int qmax = (1 << (bits - 1)) - 1;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *wr = w + (int64_t)o * I;
        float amax = 0.f; for (int i = 0; i < I; i++) { float a = fabsf(wr[i]); if (a > amax) amax = a; }
        float s = amax / qmax; if (s < 1e-8f) s = 1e-8f;
        scale[o] = s;
        int8_t *qr = q + (int64_t)o * I;
        for (int i = 0; i < I; i++) {
            int v = (int)lrintf(wr[i] / s);
            if (v >  qmax) v =  qmax;
            if (v < -qmax-1) v = -qmax-1;
            qr[i] = (int8_t)v;
        }
    }
}

/* rmsnorm computed in f64 accumulate like the f32->f32 reference */
static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * w[i];
}

static void softmax_row(float *x, int n) {
    float m = -1e30f; for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i]-m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* ---------- depthwise causal short conv, residual inside (fp32) ----------
 * seq[S,C] in-place: out[t] = sum_j w[c,j]*in[t+j-(K-1)] + in[t], history from
 * state[C*(K-1)] (raw pre-conv inputs), which is updated to the new tail. */
static void sconv_apply(float *seq, int S, int C, const float *w, float *state, int K) {
    int P = K - 1;
    #pragma omp parallel
    {
        float *col = malloc((P + S) * sizeof(float));
        #pragma omp for schedule(static)
        for (int ch = 0; ch < C; ch++) {
            for (int j = 0; j < P; j++) col[j] = state[(int64_t)ch*P + j];
            for (int t = 0; t < S; t++) col[P + t] = seq[(int64_t)t*C + ch];
            const float *wc = w + (int64_t)ch*K;
            for (int t = 0; t < S; t++) {
                float acc = 0.f;
                for (int j = 0; j < K; j++) acc += wc[j] * col[t + j];
                seq[(int64_t)t*C + ch] = acc + col[P + t];
            }
            for (int j = 0; j < P; j++) state[(int64_t)ch*P + j] = col[S + j];
        }
        free(col);
    }
}

/* ---------- config loading ----------
 * Accepts both the flat text config (tiny oracle via InklingForCausalLM) and
 * the full multimodal config.json (real checkpoint, fields under text_config). */
static double jnum(jval *o, const char *k, double dflt) {
    jval *v = json_get(o, k);
    return (v && v->t == J_NUM) ? v->num : dflt;
}

/* the snapshot is Inkling-2's (model_type inkling2*, at the top or in text_config): --chat frames
 * the prompt before the model loads */
static int ink_snap_v2(const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap ? snap : ".");
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc(n+1); if (!buf) { fclose(f); return 0; }
    if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *root = json_parse(buf, &arena);
    jval *r = root ? json_get(root, "text_config") : NULL; if (!r) r = root;
    jval *mty = root ? json_get(root, "model_type") : NULL, *mtr = r ? json_get(r, "model_type") : NULL;
    int v2 = (mty && mty->t == J_STR && !strncmp(mty->str, "inkling2", 8)) ||
             (mtr && mtr->t == J_STR && !strncmp(mtr->str, "inkling2", 8));
    free(buf); free(arena);
    return v2;
}

static void load_cfg(Cfg *c, const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *root = json_parse(buf, &arena);
    jval *r = json_get(root, "text_config"); if (!r) r = root;

    c->hidden      = (int)jnum(r,"hidden_size",6144);
    c->n_layers    = (int)jnum(r,"num_hidden_layers",66);
    c->vocab       = (int)jnum(r,"vocab_size",201024);
    c->unpad_vocab = (int)jnum(r,"unpadded_vocab_size",c->vocab);
    c->n_heads     = (int)jnum(r,"num_attention_heads",64);
    c->n_kv        = (int)jnum(r,"num_key_value_heads",8);
    c->head_dim    = (int)jnum(r,"head_dim",128);
    c->swa_heads   = (int)jnum(r,"swa_num_attention_heads",c->n_heads);
    c->swa_kv      = (int)jnum(r,"swa_num_key_value_heads",16);
    c->swa_hd      = (int)jnum(r,"swa_head_dim",c->head_dim);
    c->window      = (int)jnum(r,"sliding_window_size",512);
    c->d_rel       = (int)jnum(r,"d_rel",16);
    c->rel_extent  = (int)jnum(r,"rel_extent",1024);
    c->log_floor   = jnum(r,"log_scaling_n_floor",0);
    c->log_alpha   = (float)jnum(r,"log_scaling_alpha",0.1);
    c->conv_k      = (int)jnum(r,"sconv_kernel_size", jnum(r,"conv_kernel_size",4));
    c->n_experts   = (int)jnum(r,"n_routed_experts",256);
    c->topk        = (int)jnum(r,"num_experts_per_tok",6);
    c->n_shared    = (int)jnum(r,"n_shared_experts",2);
    c->eps         = (float)jnum(r,"rms_norm_eps",1e-6);
    c->route_scale = (float)jnum(r,"route_scale",8.0);
    c->mup         = (float)jnum(r,"logits_mup_width_multiplier",24.0);
    /* eos lives at the top level in the real multimodal config, in the text
     * config for a flat snapshot; may be null (tiny oracle) */
    jval *eo = json_get(root,"eos_token_id");
    if (!eo || eo->t != J_NUM) eo = json_get(r,"eos_token_id");
    c->eos = (eo && eo->t == J_NUM) ? (int)eo->num : -1;
    /* DMel audio: placeholder id at the top level (absent in the shipped
     * config -> the TMLv0 constant), frame geometry under audio_config */
    c->audio_tok = (int)jnum(root,"audio_token_id",200023);
    jval *ac = json_get(root,"audio_config");
    c->mel_bins  = ac ? (int)jnum(ac,"n_mel_bins",80)     : 80;
    c->mel_vocab = ac ? (int)jnum(ac,"mel_vocab_size",16) : 16;
    /* real config.json: intermediate_size = MoE, dense_intermediate_size = dense.
     * HF-saved config (post_init applied): intermediate_size = dense, moe_intermediate_size = MoE. */
    jval *dis = json_get(r,"dense_intermediate_size");
    if (dis && dis->t == J_NUM) {
        c->dense_inter = (int)dis->num;
        c->moe_inter   = (int)jnum(r,"intermediate_size",3072);
    } else {
        c->dense_inter = (int)jnum(r,"intermediate_size",24576);
        c->moe_inter   = (int)jnum(r,"moe_intermediate_size",3072);
    }
    /* Inkling-2 (inkling2.h): model_type inkling2 in the checkpoint's config.json, inkling2_text
     * in a flat snapshot transformers saved */
    jval *mty = json_get(root, "model_type"), *mtr = json_get(r, "model_type");
    c->v2 = (mty && mty->t == J_STR && !strncmp(mty->str, "inkling2", 8)) ||
            (mtr && mtr->t == J_STR && !strncmp(mtr->str, "inkling2", 8));
    if (c->v2) {
        c->res_block = (int)jnum(r, "n_layers_per_attn_res_block", 6);
        c->qk_clip   = (float)jnum(r, "qk_l2_clip_threshold", 22.627416997969522);
        c->rel_clip  = (float)jnum(r, "rel_l2_clip_threshold", 8.0);
        c->gate_cap  = (float)jnum(r, "mlp_gate_softcap", 4.0);
        c->up_cap    = (float)jnum(r, "mlp_up_softcap", 25.0);
        c->logit_cap = (float)jnum(r, "final_logit_softcapping", 30.0);
        c->mup = 1.f;                     /* no width multiplier: the logits are softcapped instead */
        c->n_shared = 0;                  /* every layer routed experts only */
        /* the checkpoint's intermediate_size is the experts' width; a saved snapshot's moe_intermediate_size */
        c->moe_inter = (int)jnum(r, "moe_intermediate_size", jnum(r, "intermediate_size", 2304));
        c->dense_inter = 0;
        if (c->res_block < 1 || !(c->qk_clip > 0) || !(c->rel_clip > 0) || !(c->gate_cap > 0) ||
            !(c->up_cap > 0) || !(c->logit_cap >= 0)) {
            fprintf(stderr, "inkling2: config out of range (res_block %d, clips %g %g, softcaps %g %g %g)\n",
                    c->res_block, c->qk_clip, c->rel_clip, c->gate_cap, c->up_cap, c->logit_cap);
            exit(1);
        }
    }
    if (c->n_layers > MAXL) { fprintf(stderr,"n_layers %d > MAXL\n", c->n_layers); exit(1); }
    /* Inkling-2-Mini's loop: the checkpoint's text_config.loop_config (core_start, core_end,
     * num_passes, gate_rank), or a saved snapshot's flat loop_layer_index_start/_end,
     * loop_num_passes and loop_gate_rank */
    c->loop_p = 1; c->loop_s = c->loop_e = c->loop_r = 0;
    if (c->v2) {
        jval *lc = json_get(r, "loop_config");
        if (lc && lc->t == J_OBJ) {
            c->loop_s = (int)jnum(lc, "core_start", 0); c->loop_e = (int)jnum(lc, "core_end", 0);
            c->loop_p = (int)jnum(lc, "num_passes", 1); c->loop_r = (int)jnum(lc, "gate_rank", 0);
        } else if (json_get(r, "loop_num_passes")) {
            c->loop_s = (int)jnum(r, "loop_layer_index_start", 0); c->loop_e = (int)jnum(r, "loop_layer_index_end", 0);
            c->loop_p = (int)jnum(r, "loop_num_passes", 1); c->loop_r = (int)jnum(r, "loop_gate_rank", 0);
        }
        if (c->loop_p != 1 && (c->loop_p < 1 || c->loop_p > 16 || c->loop_s <= 0 || c->loop_e <= c->loop_s ||
                               c->loop_e > c->n_layers || c->loop_s % c->res_block || c->loop_e % c->res_block ||
                               c->loop_r < 1 || c->loop_r > 4096)) {
            fprintf(stderr, "inkling2: loop out of range (layers %d..%d of %d, %d passes, gate rank %d, blocks of %d)\n",
                    c->loop_s, c->loop_e, c->n_layers, c->loop_p, c->loop_r, c->res_block);
            exit(1);
        }
    }
    c->n_state = c->n_layers + (c->loop_p > 1 ? (c->loop_p - 1) * (c->loop_e - c->loop_s) : 0);
    if (c->n_state > MAXL) { fprintf(stderr, "inkling2: %d layers with the loop's passes > MAXL\n", c->n_state); exit(1); }

    /* SEC: these loops run to n_layers -- a number from config.json, up to
     * MAXL -- while indexing a JSON array whose length is a different, equally
     * attacker-chosen number. "num_hidden_layers": 66 with a one-element
     * layer_types[] read kids[1..65] past a malloc'd array that starts at
     * capacity 8, then dereferenced whatever was there as a string. config.json
     * alone was enough; no weights and no valid snapshot were needed.
     *
     * A short array now means "not specified for these layers", so the loop
     * falls through to the same default it would have used had the key been
     * absent. The element type is checked too: kids[i]->str is a union member
     * that is only a valid pointer when t == J_STR. */
    #define LT_STR(arr, i) \
        ((arr) && (arr)->t == J_ARR && (i) < (arr)->len && \
         (arr)->kids[i] && (arr)->kids[i]->t == J_STR ? (arr)->kids[i]->str : NULL)

    /* attention layer types: explicit layer_types[] > local_layer_ids[] > (i+1)%6 rule */
    jval *lt = json_get(r,"layer_types");
    jval *ll = json_get(r,"local_layer_ids");
    for (int i = 0; i < c->n_layers; i++) {
        const char *ltype = LT_STR(lt, i);
        if (ltype) c->local[i] = (strcmp(ltype,"hybrid_sliding")==0);
        else if (ll && ll->t == J_ARR) {
            c->local[i] = 0;
            for (int j = 0; j < ll->len; j++)
                if (ll->kids[j] && ll->kids[j]->t == J_NUM &&
                    (int)ll->kids[j]->num == i) { c->local[i] = 1; break; }
        } else c->local[i] = ((i + 1) % 6) != 0;
    }
    /* MLP types: explicit mlp_layer_types[] > dense_mlp_idx (first k layers dense) */
    jval *mt = json_get(r,"mlp_layer_types");
    int dense_idx = (int)jnum(r,"dense_mlp_idx",0);
    for (int i = 0; i < c->n_layers; i++) {
        const char *mtype = LT_STR(mt, i);
        if (mtype) c->sparse[i] = (strcmp(mtype,"sparse")==0);
        else c->sparse[i] = (i >= dense_idx);
    }
    for (int v = c->n_layers; v < c->n_state; v++) {   /* a loop pass's layers: their weight layer's types */
        c->local[v] = c->local[ink_wl(c, v)]; c->sparse[v] = c->sparse[ink_wl(c, v)];
    }
    #undef LT_STR
    free(buf); free(arena);
}

/* ---------- weight loading ---------- */
/* The embedding norm has two names. The converter and every container written with
 * transformers up to 5.17 call it model.embed_norm.weight; transformers 5.18 saves
 * the same tensor as model.embed_tokens.embed_norm.weight. Read by the old name
 * only, a checkpoint saved by 5.18 loaded with no embedding norm at all -- no
 * error, and every answer wrong (the tiny oracle: 1 of 36 positions). */
static const char *embed_norm_name(shards *S) {
    if (st_has(S, "model.embed_norm.weight")) return "model.embed_norm.weight";
    if (st_has(S, "model.embed_tokens.embed_norm.weight")) return "model.embed_tokens.embed_norm.weight";
    return NULL;
}

/* `want` is the element count the forward pass indexes with (config dims): a short tensor used to
 * be read past its end at inference, so it is refused here, as qwen36's load_t_n and olmoe's load_t do
 * (#1824). want < 0: no count to check against (load_t). */
/* COLI_VK_TIER_WARM_MBPS (off by default): a byte-rate cap on the start's disk reads (model_init, pins_load and
 * the tier's warm start; never during inference). Some boards hang an NVMe and a NIC off one chipset link,
 * where a multi-GB/s start burst starved the NIC's DMA into driver resets (NDIS event 10400, a 2.5GbE NIC
 * on Windows); a cap of a few hundred MB/s kept the link alive. */
static pthread_mutex_t g_ink_pace_mx = PTHREAD_MUTEX_INITIALIZER;
static int g_ink_pace_active = 0;
static double g_ink_pace_t0 = 0.0;
static double g_ink_pace_bytes = 0.0;
static int g_ink_pace_mbps = -1;

/* the warm start's reader threads: COLI_VK_TIER_WARM_THREADS, 4 by default */
static int ink_warm_threads(void) {
    int wth = 4;
    const char *wte = getenv("COLI_VK_TIER_WARM_THREADS");
    if (wte && *wte) {
        int v = atoi(wte);
        if (v > 0) wth = v;
    }
#ifdef _OPENMP
    int max_th = omp_get_max_threads();
    if (max_th > 0 && wth > max_th) wth = max_th;
#endif
    return wth;
}

static int ink_warm_mbps(void) {
    if (g_ink_pace_mbps < 0) {
        const char *e = getenv("COLI_VK_TIER_WARM_MBPS");
        int v = e && *e ? atoi(e) : 0;
        g_ink_pace_mbps = v > 0 ? v : 0;
    }
    return g_ink_pace_mbps;
}

static void ink_pace_begin(void) {
    int mbps = ink_warm_mbps();
    pthread_mutex_lock(&g_ink_pace_mx);
    g_ink_pace_active = mbps > 0 ? 1 : 0;
    g_ink_pace_t0 = now_s();
    g_ink_pace_bytes = 0.0;
    pthread_mutex_unlock(&g_ink_pace_mx);
}

static void ink_pace_end(void) {
    pthread_mutex_lock(&g_ink_pace_mx);
    g_ink_pace_active = 0;
    pthread_mutex_unlock(&g_ink_pace_mx);
}

static void ink_pace_bytes(size_t nb) {
    if (!g_ink_pace_active || nb == 0) return;
    int mbps = ink_warm_mbps();
    if (mbps <= 0) return;
    double sleep_s = 0.0;
    pthread_mutex_lock(&g_ink_pace_mx);
    if (g_ink_pace_active) {
        double now = now_s();
        if (g_ink_pace_t0 <= 0.0) g_ink_pace_t0 = now;
        /* at most 50 ms of credit, so a pause (device init, allocations) never releases an unpaced burst */
        double expected = g_ink_pace_bytes / ((double)mbps * 1e6);
        if (now - g_ink_pace_t0 > expected + 0.05) {
            g_ink_pace_t0 = now;
            g_ink_pace_bytes = 0.0;
        }
        g_ink_pace_bytes += (double)nb;
        double target = g_ink_pace_t0 + g_ink_pace_bytes / ((double)mbps * 1e6);
        sleep_s = target - now;
    }
    pthread_mutex_unlock(&g_ink_pace_mx);
    if (sleep_s > 0.0005) {
#ifdef _WIN32
        DWORD ms = (DWORD)(sleep_s * 1000.0 + 0.5);
        if (ms < 1) ms = 1;
        Sleep(ms);
#else
        usleep((useconds_t)(sleep_s * 1e6));
#endif
    }
}

static int ink_u64_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static float *load_tn(Model *m, const char *name, int64_t want) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing %s\n", name); exit(1); }
    if (want >= 0 && n < want) {   /* fewer than the forward pass reads: past the end; more were read as their prefix before */
        fprintf(stderr, "%s: %lld elements, config implies %lld -- refusing\n", name, (long long)n, (long long)want);
        exit(1);
    }
    float *p = falloc(n);
    st_tensor *t = st_find(&m->S, name);
    if (st_is_ggml(t->dtype)) {   /* a GGUF's small tensor in a block type (AtomicChat's Inkling-2-Mini
                                   * files hold attn_sink_proj and the conv projections in Q8_0): its rows dequantized */
        const int type = st_ggml_type(t->dtype);
        const int64_t cols = t->shape[t->rank - 1], rows = n / cols, rb = gq_row_bytes(type, cols);
        if (rb < 0 || t->nbytes != rb * rows) {
            fprintf(stderr, "%s: not %lld rows of %lld in ggml type %s, refusing\n",
                    name, (long long)rows, (long long)cols, gq_type_name(type)); exit(1); }
        uint8_t *raw = malloc((size_t)t->nbytes);
        if (!raw) { fprintf(stderr, "OOM reading %s\n", name); exit(1); }
        st_pread_full(t->fd, raw, t->nbytes, t->off, name);
        ink_pace_bytes((size_t)t->nbytes);
        for (int64_t r = 0; r < rows; r++)
            if (gq_dequant_row(type, raw + r * rb, p + r * cols, cols)) {
                fprintf(stderr, "%s: cannot read %s rows\n", name, gq_type_name(type)); exit(1); }
        free(raw);
        return p;
    }
    st_read_f32(&m->S, name, p, 0);
    ink_pace_bytes((size_t)t->nbytes);
    return p;
}
static float *load_t(Model *m, const char *name) { return load_tn(m, name, -1); }
static float load_scalar(Model *m, const char *name, float dflt) {
    if (!st_has(&m->S, name)) return dflt;
    /* SEC: `v` is four bytes on the stack, and st_read_f32 writes as many as
     * the FILE says the tensor holds -- it validates the header against itself
     * (numel*esz == nbytes) and cannot know the destination size. A crafted
     * snapshot declaring e.g. model.layers.0.mlp.gate.global_scale as F32
     * shape [4096] therefore drops 16 KiB of attacker bytes over this frame
     * and its return address; the reported crash had RSP fully controlled.
     *
     * st_read_f32_cap is the same read with the caller's capacity passed in.
     * A scalar's capacity is 1. Anything larger is a hostile or corrupt file
     * and stops the load, which is the behaviour every other bounds check in
     * st.h already has. */
    float v; st_read_f32_cap(&m->S, name, &v, 1, 0); return v;
}

/* chunked pread: a single pread caps at ~2.1 GB on Linux, and the bf16
 * embed/lm_head tensors are 2.47 GB — loop in 1 GB slices (or 2 MiB slices
 * when startup pacing is active, so no single NVMe read blasts the chipset). */
static void pread_all(int fd, void *buf, int64_t nb, int64_t off) {
    char *p = buf;
    const int64_t max_chunk = g_ink_pace_active ? (2 << 20) : (1 << 30);
    while (nb > 0) {
        int64_t chunk = nb < max_chunk ? nb : max_chunk;
        ssize_t got = pread(fd, p, (size_t)chunk, off);
        if (got <= 0) { perror("pread chunk"); exit(1); }
        p += got; off += got; nb -= got;
        if (g_ink_pace_active) ink_pace_bytes((size_t)got);
    }
}

/* big matmul weights keep their on-disk dtype resident: BF16 raw (real
 * checkpoint, halves RAM), anything else as f32 (tiny oracle: bit-exact).
 * gpu_ok: bf16 tensors move to VRAM while budget lasts (embed stays host —
 * it's a row lookup, not a matmul). */
/* Container densa pre-quantizzata (opzionale): <snap>/dense-int4g64/.
 * Se il tensore c'e' li' dentro lo carichiamo int4-gs64 (U8 + sidecar .qs, la
 * stessa convenzione che il container usa gia' per gli esperti); altrimenti si
 * prosegue col percorso bf16/f32 di sempre. Container assente = nessun cambio. */
static int load_w_quant(Model *m, const char *name, int64_t orig_numel, Wt *out) {
    if (!m->has_q) return 0;
    st_tensor *t = st_find(&m->Sq, name);
    if (!t || t->dtype != 3) return 0;              /* 3 = U8/byte grezzi */
    char qn[352]; snprintf(qn, sizeof(qn), "%s.qs", name);
    st_tensor *s = st_find(&m->Sq, qn);
    if (!s) return 0;                                /* senza scale non si decodifica */
    /* Geometria dedotta dai CONTEGGI, non dalle shape (st_tensor non le porta):
     *   int4-gs64 -> byte ~= numel/2 e scale ~= numel/64
     *   int8      -> byte  == numel   e scale == righe (numel/I, I ignoto qui:
     *                basta che le scale siano molte meno dei byte)
     * Il controllo forte sull'OOB lo fa matmul_w con l'I vero del chiamante. */
    Wt w = {0};
    if (t->nbytes == orig_numel && s->numel * 64 < (int64_t)t->nbytes) {
        w.qbits = 8;                                 /* int8 per riga */
    } else if (t->nbytes * 2 >= orig_numel && t->nbytes * 2 <= orig_numel + 2 * s->numel) {
        w.qbits = 4; w.gs = 64;                      /* int4 group-scaled */
    } else {
        fprintf(stderr, "[dense] %s: geometria non riconosciuta nel container, uso il bf16\n", name);
        return 0;                                    /* dubbio -> percorso originale */
    }
    w.q4 = malloc(t->nbytes); if (!w.q4) { fprintf(stderr, "OOM %s\n", name); exit(1); }
    pread_all(t->fd, w.q4, t->nbytes, t->off);
    w.qn = t->nbytes;
    w.qs = falloc(s->numel);
    st_read_f32(&m->Sq, qn, w.qs, 0);
    *out = w;
    m->q_loaded++; m->q_bytes += t->nbytes + (int64_t)s->numel * 4;
    return 1;
}

#ifdef COLI_VULKAN
/* the names of loaded tensors, kept for the life of the process (a Wt travels by value) */
static const char *ink_name_keep(const char *name) {
    char *n = strdup(name);
    if (!n) { fprintf(stderr, "OOM weight name\n"); exit(1); }
    return n;
}
#endif
static Wt load_w(Model *m, const char *name, int gpu_ok) {
    Wt w = {0};
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing %s\n", name); exit(1); }
    if (st_is_ggml(t->dtype)) {   /* a GGUF matrix: its blocks as the file has them */
        uint8_t *b = malloc((size_t)t->nbytes);
        if (!b) { fprintf(stderr, "OOM %s\n", name); exit(1); }
        pread_all(t->fd, b, t->nbytes, t->off);
        w.gq = b; w.gqt = st_ggml_type(t->dtype); w.qn = t->nbytes;
        /* its rows interleaved by 16 for the products (coli_ggml_held_type); an embedding,
         * read a row at a time, keeps the file's */
        const int64_t cols = t->rank > 0 ? t->shape[t->rank - 1] : 0, rows = cols > 0 ? t->numel / cols : 0;
        const int h = strstr(name, "embed") || rows < 16 ? w.gqt : coli_ggml_held_type(w.gqt, rows, cols, "INK_ILV16");
        if (h != w.gqt) {
            const int64_t hb = gq_row_bytes(h, cols) * rows;
            uint8_t *p = malloc((size_t)hb);
            if (!p) { fprintf(stderr, "OOM %s\n", name); exit(1); }
            #pragma omp parallel for schedule(static)
            for (int64_t g = 0; g < rows / 16; g++)
                gq_r16_pack(h, p + g * 16 * gq_row_bytes(h, cols), b + g * 16 * gq_row_bytes(w.gqt, cols), 16, (int)cols);
            free(b);
            w.gq = p; w.gqt = h; w.qn = hb;
        }
        (void)gpu_ok;
        return w;
    }
#ifdef COLI_VULKAN
    if (load_w_quant(m, name, t->numel, &w)) { w.vk_name = ink_name_keep(name); return w; }
    w.vk_name = ink_name_keep(name);
#else
    if (load_w_quant(m, name, t->numel, &w)) return w;
#endif
    if (t->dtype == 0) {
        w.h = malloc(t->nbytes); if (!w.h) { fprintf(stderr,"OOM %s\n",name); exit(1); }
        pread_all(t->fd, w.h, t->nbytes, t->off);
#ifdef COLI_CUDA
        /* keep 3 GB VRAM headroom for the activation buffers + future tiers */
        if (g_cuda && gpu_ok && ink_cuda_free_bytes() > (size_t)t->nbytes + (3ULL<<30)) {
            w.dev = ink_cuda_upload(w.h, t->nbytes);
            if (w.dev) { free(w.h); w.h = NULL; }
        }
#else
        (void)gpu_ok;
#endif
    } else {
        w.f = falloc(t->numel);
        st_read_f32(&m->S, name, w.f, 0);
        ink_pace_bytes((size_t)t->nbytes);
    }
    return w;
}
/* `off` conta ELEMENTI ed e' sempre un multiplo di I (si affetta per riga: un
 * esperto condiviso dal tensore fuso [E,R,I]), quindi I arriva dal chiamante —
 * st_tensor non porta le shape e non voglio indovinarle. */
static Wt wt_off_i(Wt w, int64_t off, int I) {
    Wt r = w;
#ifdef COLI_VULKAN
    r.vk_view = w.vk_view + off;
#endif
    r.f = w.f ? w.f + off : NULL;
    r.h = w.h ? w.h + off : NULL;
    r.dev = w.dev ? (char*)w.dev + off*2 : NULL;    /* dev is always bf16 */
    if (w.gq) {   /* GGUF blocks: whole rows of the type's bytes (interleaved: whole groups of 16) */
        int64_t rb = gq_row_bytes(w.gqt, I), rows = off / I;
        if (gq_r16_base(w.gqt) >= 0 && rows % 16) {
            fprintf(stderr, "GGUF %s matrix sliced at row %lld, inside a group of 16\n", gq_type_name(w.gqt), (long long)rows); exit(1);
        }
        r.gq = w.gq + rows * rb; r.qn = w.qn - rows * rb;
    }
    if (w.q4) {
        int64_t row = off / I;
        if (w.qbits == 8) { r.q4 = w.q4 + off;        r.qs = w.qs + row; r.qn = w.qn - off; }
        else              { r.q4 = w.q4 + off / 2;    r.qs = w.qs + row * ((I + w.gs - 1) / w.gs);
                            r.qn = w.qn - off / 2; }
    }
    return r;
}
/* dequantizza UNA riga (int4-gs64: nibble +8, low = colonna pari, scala ogni gs) */
static void wt_deq_row(Wt w, int64_t row, float *out, int I) {
    if (w.qbits == 8) {
        const int8_t *q = (const int8_t*)w.q4 + row * I; float s = w.qs[row];
        for (int i = 0; i < I; i++) out[i] = (float)q[i] * s;
        return;
    }
    int ng = (I + w.gs - 1) / w.gs;
    const uint8_t *p = w.q4 + row * ((I + 1) / 2);
    const float *sc = w.qs + row * ng;
    for (int i = 0; i < I; i++) {
        uint8_t b = p[i >> 1];
        int q = (i & 1) ? (b >> 4) : (b & 0x0F);
        out[i] = (float)(q - 8) * sc[i / w.gs];
    }
}
static void wt_row_f32(Wt w, int64_t off, float *out, int n) {
    if (w.gq) {   /* a GGUF table's row (the embedding), dequantized */
        int64_t rb = gq_row_bytes(w.gqt, n);
        if (rb < 0 || (off / n + 1) * rb > w.qn ||
            (gq_r16_base(w.gqt) >= 0 ? gq_r16_dequant_row(w.gqt, w.gq, off / n, out, n)
                                     : gq_dequant_row(w.gqt, w.gq + (off / n) * rb, out, n))) {
            fprintf(stderr, "GGUF row %lld of %s rows of %d: outside the tensor\n", (long long)(off / n), gq_type_name(w.gqt), n); exit(1);
        }
        return;
    }
    if (w.q4) { wt_deq_row(w, off / n, out, n); return; }   /* n = dim di contrazione */
    if (w.f) memcpy(out, w.f + off, n * sizeof(float));
    else for (int i = 0; i < n; i++) { union { uint32_t u; float f; } v = { (uint32_t)w.h[off + i] << 16 }; out[i] = v.f; }
}

/* f32 slice of a (possibly bf16/f16) tensor: element offset + count.
 * Needed to stream one expert out of the fused [E,2I,D]/[E,D,I] tensors. */
static void read_f32_slice(shards *S, const char *name, float *out, int64_t off, int64_t cnt) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    if (t->dtype == 3) { fprintf(stderr, "%s: U8 container has no f32 view\n", name); exit(1); }
    int esz = (t->dtype == 2) ? 4 : 2;
    void *raw = malloc((size_t)cnt * esz);
    if (!raw) { fprintf(stderr,"OOM slice %s\n",name); exit(1); }
    if (g_ink_pace_active) pread_all(t->fd, raw, cnt * esz, t->off + off * esz);
    else if (pread(t->fd, raw, (size_t)cnt*esz, t->off + off*esz) != (ssize_t)(cnt*esz)) { perror("pread slice"); exit(1); }
    if (t->dtype == 2) memcpy(out, raw, (size_t)cnt*4);
    else if (t->dtype == 0) { uint16_t *p = raw; for (int64_t i = 0; i < cnt; i++) out[i] = bf16_to_f32(p[i]); }
    else                    { uint16_t *p = raw; for (int64_t i = 0; i < cnt; i++) out[i] = f16_to_f32(p[i]); }
    free(raw);
    posix_fadvise(t->fd, t->off + off*esz, cnt*esz, POSIX_FADV_DONTNEED);
}

/* raw byte slice of a U8 container tensor */
static void read_u8_slice(shards *S, const char *name, uint8_t *out, int64_t boff, int64_t nb) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    if (g_ink_pace_active) pread_all(t->fd, out, nb, t->off + boff);
    else if (pread(t->fd, out, (size_t)nb, t->off + boff) != (ssize_t)nb) { perror("pread u8 slice"); exit(1); }
    posix_fadvise(t->fd, t->off + boff, nb, POSIX_FADV_DONTNEED);
}

/* container rows -> int8: rowb==cols is int8 verbatim; rowb==cols/2 is packed
 * int4 (low nibble = even column, offset +8 — convert_inkling_int4.py / glm.c) */

static double mem_avail_bytes(void);

#ifdef COLI_VULKAN
/* After the weights: open the device (COLI_VULKAN=1) and mark the resident
 * matrices it can take, which upload on first use; the line says which. The host
 * copy stays (it is the CPU fallback), so the device holds a second copy: on a GPU
 * that shares RAM with the CPU the resident set costs twice. */
static void ink_vk_mark(Wt *w, int views, int *by, int *cpu) {
    if (!w->q4 && !w->f && !w->h) return;          /* absent, or a CUDA resident */
    int fmt = ink_vk_attach(w, views);
    if (fmt) by[fmt]++; else (*cpu)++;
}
/* head 0: lm_head stays on the CPU (a partial chain's, inkc_fit_start) */
static void ink_vk_mark_dense(Model *m, int layer_begin, int layer_end, int head) {
    int by[13] = {0}, cpu = 0;
    if (head) ink_vk_mark(&m->lm_head, 1, by, &cpu);
    for (int i = layer_begin; i < layer_end; i++) {
        Layer *l = &m->L[i];
        Wt *one[] = { &l->q, &l->k, &l->v, &l->r, &l->o, &l->ag, &l->dg, &l->du, &l->dd };
        for (size_t j = 0; j < sizeof(one) / sizeof(one[0]); j++) ink_vk_mark(one[j], 1, by, &cpu);
        ink_vk_mark(&l->sh_g, m->c.n_shared, by, &cpu);   /* one device copy per shared expert */
        ink_vk_mark(&l->sh_u, m->c.n_shared, by, &cpu);
        ink_vk_mark(&l->sh_d, m->c.n_shared, by, &cpu);
    }
    fprintf(stderr, "[VK] inkling: %d resident matrices go to the GPU on first use "
            "(%d int8, %d int4-g64, %d f32, %d bf16), %d stay on the CPU; "
            "%s and embedding lookups stay on the CPU\n",
            by[1] + by[4] + by[10] + by[11], by[1], by[4], by[10], by[11], cpu,
            g_vk_tier_try ? "routed experts go to the expert tier (its own line)" : "routed experts");
}
/* Opens the device saying whether the routed-expert tier will be tried (vk_tier.h
 * step 0): a whole model with routed experts, and neither CUDA nor Metal on, either
 * of which wins. The dense matrices then go where coli_vk_dense() says: on a device
 * sharing the CPU's RAM with the tier on, they stay on the CPU unless COLI_VK_DENSE=1;
 * if the tier does not start after all, ink_vk_tier_start marks them then. */
/* ---- the dense matrices on the device only (COLI_VK_DENSE_HOST) ----------------
 * Decided when the device opens (ink_vk_init_model), before the expert cache is sized:
 * every resident matrix the shaders read goes up now, view by view (each shared expert
 * of the fused tensors is a view), into the table the per-matrix path and the chain
 * share, and its host copy is given back. The per-matrix path then answers on the device
 * whatever coli_vk_dense() says, the chain finds the same copies, and the CPU reads a
 * matrix back from disk only when it needs it after all (ink_dho_reload: a lost device).
 * Kept on the host: the embedding and the audio table (row lookups), the routers (the
 * chain holds its own copy, the host step reads them off the chain), norms, convolution
 * taps and the bias banks, and bf16 matrices on a CPU whose bf16 dot rounds activations. */
#ifndef INKLING_CHAIN_IGPU   /* inkling_chain.h's default, needed here first */
#define INKLING_CHAIN_IGPU COLI_VK_CHAIN_UNMEASURED
#endif
static Model *g_ink_dho_model;
static pthread_mutex_t g_ink_dho_mx = PTHREAD_MUTEX_INITIALIZER;
/* Host bytes of a loaded tensor of `n` elements, in the form RAM holds it. */
static size_t ink_wt_bytes(const Wt *w, int64_t n, int I) {
    if (w->q4) return (size_t)w->qn + (size_t)(w->qbits == 8 ? n / I : (n / I) * ((I + w->gs - 1) / w->gs)) * 4;
    if (w->f) return (size_t)n * 4;
    if (w->h) return (size_t)n * 2;
    return 0;
}
/* The CPU needs the view W of a tensor the device holds alone: read the tensor back
 * into its home Wt (the bytes load_w read the first time), and hand the view of it. */
static Wt ink_dho_reload(Wt W, int I) {
    InkVk *v = W.vk;
    pthread_mutex_lock(&g_ink_dho_mx);
    if (v->gone) {
        Model *m = g_ink_dho_model;
        Wt *h = v->home;
        if (!m || !h->vk_name) { fprintf(stderr, "[VK] inkling: a dense matrix the device held alone cannot be read back\n"); exit(1); }
        int q_loaded = m->q_loaded; int64_t q_bytes = m->q_bytes;
        Wt t = load_w(m, h->vk_name, 0);
        m->q_loaded = q_loaded; m->q_bytes = q_bytes;
        if (!!t.q4 != (v->fmt == 1 || v->fmt == 4) || (t.q4 && t.qbits != h->qbits)) {
            fprintf(stderr, "[VK] inkling: %s came back in another form\n", h->vk_name); exit(1);
        }
        size_t b = (size_t)t.qn;
        h->f = t.f; h->h = t.h; h->q4 = t.q4; h->qs = t.qs; h->qn = t.qn;
        free((void *)t.vk_name);
        __atomic_store_n(&v->gone, 0, __ATOMIC_RELEASE);
        coli_vk_dense_host_reloaded(b ? b : 1);
    }
    pthread_mutex_unlock(&g_ink_dho_mx);
    return wt_off_i(*v->home, W.vk_view, I);
}
/* One loaded tensor up, view by view (`views` views `stride` elements apart, each
 * [O, I]), then its host copy given back: all views or none. */
static int ink_dho_drop(Wt *w, int views, int64_t stride, int I, int O, int *n) {
    InkVk *v = w->vk;
    if (!v || v->gone || !w->vk_name || (!w->q4 && !w->f && !w->h)) return 0;
    for (int j = 0; j < views; j++) {
        Wt view = wt_off_i(*w, (int64_t)j * stride, I);
        if (!ink_vk_view_tensor(&view, I, O)) return 0;
    }
    size_t b = ink_wt_bytes(w, (int64_t)views * I * O, I);
    free(w->f); free(w->h); free(w->q4); free(w->qs);
    w->f = NULL; w->h = NULL; w->q4 = NULL; w->qs = NULL;   /* qbits, gs and qn stay: the form it went up in */
    v->gone = 1;
    coli_vk_dense_host_dropped(b);
    (*n)++;
    return 1;
}
static size_t ink_dho_count(const Wt *w, int64_t n, int I) { return ink_vk_fmt(w) ? ink_wt_bytes(w, n, I) : 0; }
static size_t ink_dho_bytes(const Model *m, int layer_begin, int layer_end, int head) {
    const Cfg *c = &m->c; int64_t D = c->hidden;
    size_t b = head ? ink_dho_count(&m->lm_head, (int64_t)c->unpad_vocab * D, (int)D) : 0;
    for (int i = layer_begin; i < layer_end; i++) {
        const Layer *l = &m->L[i];
        int64_t q = (int64_t)L_HEADS(c, i) * L_HD(c, i), kv = (int64_t)L_KV(c, i) * L_HD(c, i), I = c->moe_inter;
        b += ink_dho_count(&l->q, D * q, (int)D) + ink_dho_count(&l->k, D * kv, (int)D) + ink_dho_count(&l->v, D * kv, (int)D) +
             ink_dho_count(&l->r, D * L_HEADS(c, i) * c->d_rel, (int)D) + ink_dho_count(&l->o, q * D, (int)q) +
             ink_dho_count(&l->ag, D * q, (int)D) +
             ink_dho_count(&l->dg, D * c->dense_inter, (int)D) + ink_dho_count(&l->du, D * c->dense_inter, (int)D) +
             ink_dho_count(&l->dd, D * c->dense_inter, c->dense_inter) +
             ink_dho_count(&l->sh_g, c->n_shared * I * D, (int)D) + ink_dho_count(&l->sh_u, c->n_shared * I * D, (int)D) +
             ink_dho_count(&l->sh_d, c->n_shared * I * D, (int)I);
    }
    return b;
}
/* Layer i's matrices up (each view of a fused tensor its own) and their host copies given back. */
static void ink_dho_drop_layer(Model *m, int i, int *n) {
    const Cfg *c = &m->c; int D = c->hidden;
    Layer *l = &m->L[i];
    int q = L_HEADS(c, i) * L_HD(c, i), kv = L_KV(c, i) * L_HD(c, i), I = c->moe_inter, ns = c->n_shared;
    ink_dho_drop(&l->q, 1, 0, D, q, n); ink_dho_drop(&l->k, 1, 0, D, kv, n); ink_dho_drop(&l->v, 1, 0, D, kv, n);
    ink_dho_drop(&l->r, 1, 0, D, L_HEADS(c, i) * c->d_rel, n); ink_dho_drop(&l->o, 1, 0, q, D, n);
    ink_dho_drop(&l->ag, 1, 0, D, q, n);
    if (!c->sparse[i]) {
        ink_dho_drop(&l->dg, 1, 0, D, c->dense_inter, n); ink_dho_drop(&l->du, 1, 0, D, c->dense_inter, n);
        ink_dho_drop(&l->dd, 1, 0, c->dense_inter, D, n);
    } else if (ns > 0) {
        ink_dho_drop(&l->sh_g, ns, (int64_t)I * D, D, I, n); ink_dho_drop(&l->sh_u, ns, (int64_t)I * D, D, I, n);
        ink_dho_drop(&l->sh_d, ns, (int64_t)D * I, I, D, n);
    }
}
/* inkling_chain.h: the partial chain's fit, and its layers placed at start-up */
static void inkc_fit_start(Model *m);
static void inkc_place_init(Model *m, int *dropped);
static void ink_dho_place(Model *m, int layer_begin, int layer_end) {
    const Cfg *c = &m->c; int D = c->hidden, n = 0;
    if (g_inkc_fit.L) {
        /* the chain's fit: its layers whole, each one's host copies given back once all of
         * it is on the device (inkc_place_init), then lm_head when the tail went up too */
        inkc_place_init(m, &n);
        if (g_inkc_fit.n == g_inkc_fit.L && g_inkc_fit.tail) ink_dho_drop(&m->lm_head, 1, 0, D, c->unpad_vocab, &n);
    } else {
        ink_dho_drop(&m->lm_head, 1, 0, D, c->unpad_vocab, &n);
        for (int i = layer_begin; i < layer_end; i++) ink_dho_drop_layer(m, i, &n);
    }
    coli_vk_dense_host_placed("inkling", "the embedding and audio tables (row lookups), the routers, norms, convolution taps, bias banks"
#ifdef HAVE_BF16_DOT
                              ", bf16 matrices (this CPU's bf16 dot rounds activations, the device would not)"
#endif
                              );
}

/* 1 for a GGUF read in place (st_gguf.h): its matrices are ggml blocks, which the per-matrix
 * path does not read; the dense chain takes them as the device's block formats (inkc_tensor)
 * and the expert tier its experts (ink_vk_gguf_forms). */
static int ink_is_gguf(const Model *m) {
    for (int i = 0; i < m->S.n; i++) if (st_is_ggml(m->S.t[i].dtype)) return 1;
    return 0;
}
static void ink_vk_init_model(Model *m, int layer_begin, int layer_end) {
    int sparse = 0, other_gpu = 0;
    for (int i = layer_begin; i < layer_end; i++) sparse += m->c.sparse[i];
#ifdef COLI_CUDA
    other_gpu |= g_cuda;
#endif
#ifdef COLI_METAL
    other_gpu |= g_metal;
#endif
    g_vk_tier_try = vkt_wanted() && m->c.n_experts > 0 && sparse > 0 && !other_gpu &&
                    layer_begin == 0 && layer_end == m->c.n_layers;
    if (!g_vk_ready) g_vk_ready = coli_vk_init_env_tier("inkling", g_vk_tier_try);
    if (!g_vk_ready) { g_vk_tier_try = 0; return; }
    /* COLI_VK_DENSE_HOST: with the dense part on the device (the per-matrix path, or the
     * chain: asked here silently, inkc_start says it after the tier), every matrix the
     * shaders read is marked and goes up now, its host copy given back */
    /* Inkling's chain (inkling_chain.h) fits and places its layers here; Inkling-2's
     * (inkling2_chain.h) reads the per-matrix path's copies of its dense matrices, and the
     * tier leaves the memory its own buffers take (ink_vk_dense_bytes) */
    int whole = !other_gpu && layer_begin == 0 && layer_end == m->c.n_layers;
    int chain = !m->c.v2 && whole && coli_vk_chain_decide(NULL, g_vk_tier_try, INKLING_CHAIN_IGPU) != COLI_VK_CHAIN_OFF;
    g_ink2c_want = m->c.v2 && whole && coli_vk_chain_decide(NULL, g_vk_tier_try, INKLING_CHAIN_IGPU) != COLI_VK_CHAIN_OFF;
    if (m->c.v2 && coli_vk_dense() && !g_ink2c_want)
        fprintf(stderr, "[VK] inkling2: the dense matrices on the device a call at a time (COLI_VK_CHAIN=0)\n");
    /* the chain's fit before any upload and before the expert cache is sized: the first n
     * layers on the device, the others (and lm_head, unless the tail went up) on the CPU
     * with their host copies, the per-matrix path leaving them there */
    if (chain) inkc_fit_start(m);
    int end = g_inkc_fit.L ? g_inkc_fit.n : layer_end, head = g_inkc_fit.L ? g_inkc_fit.tail : 1;
    int on_device = (coli_vk_dense() || chain) && !other_gpu && !(g_inkc_fit.L && !g_inkc_fit.n);
    /* a GGUF's blocks go up with the chain only (inkc_tensor), their host copies kept */
    if (coli_vk_dense_host_decide("inkling", on_device && !ink_is_gguf(m), ink_dho_bytes(m, layer_begin, end, head))) {
        g_ink_dho = 1; g_ink_dho_model = m;
        if (g_inkc_fit.L) coli_vk_dense_host_layers(g_inkc_fit.n, g_inkc_fit.L);
        ink_vk_mark_dense(m, layer_begin, end, head);
        ink_dho_place(m, layer_begin, end);
        return;
    }
    if (g_inkc_fit.L && vkc_fit_partial(&g_inkc_fit)) {
        /* a partial chain: its layers up now, before the expert cache and the tier size
         * themselves; the per-matrix path shares their copies where it runs */
        if (coli_vk_dense()) ink_vk_mark_dense(m, 0, end, 0);
        inkc_place_init(m, NULL);
        return;
    }
    if (g_inkc_fit.L && ink_is_gguf(m)) {
        /* a GGUF's whole chain: its layers up now too. ink_vk_dense_bytes' geometry has no
         * block types, so the tier took their room and the chain went up beside it at its
         * first forward (Inkling-Small UD-IQ2_XXS: 26.9 GB held on a 24 GB card); lm_head
         * goes up at the chain's start, counted in ink_vk_dense_bytes */
        inkc_place_init(m, NULL);
        if (coli_vk_dense()) ink_vk_mark_dense(m, layer_begin, layer_end, 1);
        return;
    }
    if (!coli_vk_dense()) return;   /* nothing marked: the CPU computes the dense matrices */
    ink_vk_mark_dense(m, layer_begin, layer_end, 1);
}
#endif

static void ink2_load_layer(Model *m, int i, char *nm, size_t nmz);   /* inkling2.h */
static struct Ink2Vision *ink2_vision_load(Model *m, const char *snap);   /* inkling2_vision.h */
static int ink2m_wanted(void);                                     /* inkling2_mtp.h */
static struct Ink2Mtp *ink2m_load(Model *m, const char *snap);
static int ink2df_wanted(void);                                    /* inkling2_mtp.h: INK2_DFLASH */
static struct Ink2Mtp *ink2df_load(Model *m);
/* The name of a layer's routed experts' gate/up (k 0) or down (k 1) tensor: Inkling's
 * gate_up_proj/down_proj; Inkling-2's under model.llm, gate_up_proj/down_proj in a container,
 * the checkpoint's w13_weight/w2_weight otherwise (x2_names) */
static const char *ink_lpfx(const Model *m) { return m->c.v2 ? "model.llm.layers" : "model.layers"; }
static const char *ink_xname(const Model *m, char *nm, size_t nmz, int layer, int k) {
    if (!m->c.v2) snprintf(nm, nmz, "model.layers.%d.mlp.experts.%s", layer, k ? "down_proj" : "gate_up_proj");
    else snprintf(nm, nmz, "model.llm.layers.%d.mlp.experts.%s", layer,
                  m->x2_names == 2 ? (k ? "w2_weight" : "w13_weight") : (k ? "down_proj" : "gate_up_proj"));
    return nm;
}
static void model_init_range(Model *m, const char *snap, int cap, int bits,
                             int layer_begin, int layer_end,
                             int load_boundaries, int allocate_state,
                             int init_telemetry) {
    memset(m, 0, sizeof(*m));
    m->quant_bits = bits;
    load_cfg(&m->c, snap);
    st_init(&m->S, snap);
    /* Inkling-2 on a device: its dense matrices a call at a time (matmul_w: the projections,
     * the attention's gate and the unembedding) and its routed experts in the expert tier
     * (Vulkan's, or CUDA's: the softcapped SwiGLU is the tier's SITU). Its attention, residual
     * mixes and convolutions run on the CPU: the Vulkan dense chain computes Inkling's layers
     * (ink_vk_init_model keeps it off), and the Metal expert path Inkling's SwiGLU. */
    if (m->c.v2 && !getenv("NOGPU")) {
        /* Metal: the int4 g64 container's routed experts on the Apple GPU (fmt 9 and
         * Inkling-2's SwiGLU in backend_metal.mm), asked for with INK2_METAL=1 beside
         * COLI_METAL=1: not measured on a Mac yet, so off unless asked */
        const char *im = getenv("INK2_METAL");
        if (!(im && *im == '1')) setenv("COLI_METAL", "0", 1);
        /* INK2_MTP: the CPU's drafter reads the layers' streams on the host, and its verify rolls the
         * state back, which the dense chains keep a copy of on the device: they stay off, but the
         * Vulkan chain, which runs the drafter itself (inkling2_mtp.h; INK2_MTP_CHAIN=0: off too) */
        if (ink2m_wanted()) {
            if (!ink2mcc_wanted()) setenv("COLI_CUDA_CHAIN", "0", 1);
            if (!ink2mc_wanted()) setenv("COLI_VK_CHAIN", "0", 1);
            if (!ink2mc_wanted() && !ink2mcc_wanted())
                fprintf(stderr, "[inkling2] INK2_MTP: the dense chains off (the drafter reads the layers on the host)\n");
        }
#if !defined(COLI_CUDA) && !defined(COLI_VULKAN)
        fprintf(stderr, "[inkling2] Inkling-2 runs on the CPU in this build\n");
        setenv("NOGPU", "1", 1);
#endif
    }
#ifdef INK_HL
    g_ink_hl = m->c.v2;   /* Inkling-2's bf16 matrices on the CPU through matmul_h_lanes */
#endif
    if (m->c.v2 && (layer_begin != 0 || (layer_end != 0 && layer_end != m->c.n_layers) || !load_boundaries)) {
        fprintf(stderr, "inkling2: every layer in one process (the attention residuals mix them all)\n");
        exit(1);
    }
    /* densa pre-quantizzata, se il container c'e' (INK_DENSE_Q4=0 la ignora).
     * Sta in una SOTTOCARTELLA apposta: nella dir dello snapshot i nomi tensore
     * andrebbero in collisione con i bf16 originali, che restano intatti. */
    {   char qd[2100]; snprintf(qd, sizeof(qd), "%s/dense-int4g64", snap);
        const char *off = getenv("INK_DENSE_Q4");
        struct stat qs;
        if (!(off && *off == '0') && stat(qd, &qs) == 0 && S_ISDIR(qs.st_mode)) {
            st_init(&m->Sq, qd);
            if (m->Sq.n > 0) { m->has_q = 1;
                fprintf(stderr, "[dense] container int4-gs64: %s (%d tensori)\n", qd, m->Sq.n); }
        }
    }
    Cfg *c = &m->c;
    if (layer_end == 0) layer_end = c->n_layers;
    if (layer_begin < 0 || layer_begin >= layer_end ||
        layer_end > c->n_layers) {
        fprintf(stderr, "invalid Inkling layer range [%d,%d) for %d layers\n",
                layer_begin, layer_end, c->n_layers);
        exit(1);
    }
    int D = c->hidden, K = c->conv_k;
    double t0 = now_s();
    int cuda_off = 0;   /* a build with both backends running on Vulkan */
    (void)cuda_off;
#if defined(COLI_CUDA) && defined(COLI_VULKAN)
    {   /* The CUDA backend runs the dense bf16 matrices a call each (backend_cuda_ink.cu) and
         * leaves Inkling's routed experts on the CPU, the Vulkan tier off (ink_vk_tier_start);
         * Vulkan's chain and expert tier run both on the card. A build with both backends runs on
         * Vulkan, the same card, unless COLI_VULKAN=0 asks for CUDA (qwen38.c's way for a GGUF).
         * Inkling-2 too: its experts on either tier, Vulkan's measured ahead (1.90-1.94 tok/s
         * against CUDA's 1.59-1.71, docs/inkling.md). */
        const char *vk = getenv("COLI_VULKAN");
        if (!(vk && *vk == '0') && !getenv("NOGPU")) {
            if (!(vk && *vk)) {
                setenv("COLI_VULKAN", "1", 1);
                if (m->c.v2)
                    fprintf(stderr, "[cuda] Inkling-2 runs on Vulkan in a build with both backends, the same card "
                                    "(its expert tier and dense matrices; COLI_VULKAN=0 keeps CUDA)\n");
                else
                    fprintf(stderr, "[cuda] the CUDA backend leaves the routed experts on the CPU: this run uses Vulkan, the same card "
                                    "(its dense chain and expert tier; COLI_VULKAN=0 keeps CUDA)\n");
            }
            cuda_off = 1;
        }
    }
#endif
#ifdef COLI_CUDA
    /* COLI_CUDA=0 (coli's --gpu none) keeps the card unused, as COLI_VULKAN=0 does Vulkan's */
    if (!getenv("NOGPU") && !cuda_off && !(getenv("COLI_CUDA") && *getenv("COLI_CUDA") == '0')) {
        int dev = getenv("GPU_DEV") ? atoi(getenv("GPU_DEV")) : 0;
        if (ink_cuda_init(dev) == 0) {
            g_cuda = 1; g_ink_cuda_dev = dev;
            fprintf(stderr, "[cuda] device %d ready, %.1f GB free — bf16 residents to VRAM\n",
                    dev, ink_cuda_free_bytes()/1e9);
        } else fprintf(stderr, "[cuda] init failed, running on CPU\n");
    }
#endif
#ifdef COLI_METAL
    {   const char *me = getenv("COLI_METAL");
        if (me && *me == '1' && !getenv("NOGPU")) {
            /* Residency set ON by default for inkling: without it every MoE
             * block pays per-buffer useResource churn — measured 0.17 vs 1.76
             * tok/s decode on Inkling-Small. COLI_METAL_RESSET=0 opts out. */
            setenv("COLI_METAL_RESSET", "1", 0);
            if (coli_metal_init()) {
                g_metal = 1;
                fprintf(stderr, "[metal] ready — batched expert MoE on the Apple GPU\n");
            } else fprintf(stderr, "[metal] init failed, running on CPU\n");
        }
    }
#endif
    if (ink_warm_mbps() > 0)
        fprintf(stderr, "[inkling] startup disk pacing: %d MB/s cap (COLI_VK_TIER_WARM_MBPS)\n", ink_warm_mbps());
    ink_pace_begin();
    if (load_boundaries && m->c.v2) {
        m->embed      = load_w(m, "model.llm.embed.weight", 0);
        m->embed_norm = st_has(&m->S, "model.llm.embed_norm.weight") ? load_tn(m, "model.llm.embed_norm.weight", m->c.hidden) : NULL;
        m->final_norm = load_tn(m, "model.llm.norm.weight", m->c.hidden);
        m->lm_head    = load_w(m, "model.llm.unembed.weight", 1);
        m->x2_out_query = load_tn(m, "model.llm.attn_res.output_query", m->c.hidden);
        char mq[96] = "";
        if (m->c.loop_p > 1) snprintf(mq, sizeof mq, "model.llm.layers.%d.loop_msg_query", m->c.loop_s);
        if (m->c.loop_p > 1 && st_has(&m->S, mq)) {
            /* mainline llama.cpp's inkling2_loop files: a loop layer's four queries in a tensor of its own,
             * [q, k, v, mlp] (st_gguf.h) */
            const int nl = m->c.loop_e - m->c.loop_s; const int64_t D = m->c.hidden;
            m->x2_loopq = falloc((int64_t)nl * 4 * D);
            for (int j = 0; j < nl; j++) {
                snprintf(mq, sizeof mq, "model.llm.layers.%d.loop_msg_query", m->c.loop_s + j);
                if (st_numel(&m->S, mq) != 4 * D) {
                    fprintf(stderr, "inkling2: %s has %lld values, not 4 x %lld\n", mq,
                            (long long)st_numel(&m->S, mq), (long long)D);
                    exit(1);
                }
                float *t = load_tn(m, mq, 4 * D);
                memcpy(m->x2_loopq + (int64_t)j * 4 * D, t, 4 * D * sizeof(float));
                free(t);
            }
        } else if (m->c.loop_p > 1) {   /* the checkpoint's two [2 x loop layers, D]: [q, mlp] and [k, v] of each loop layer */
            const int nl = m->c.loop_e - m->c.loop_s; const int64_t D = m->c.hidden;
            const char *qn = "model.llm.middle_cycle_cross_pass_queries", *kvn = "model.llm.middle_cycle_cross_pass_kv_queries";
            if (st_numel(&m->S, qn) != 2 * nl * D || st_numel(&m->S, kvn) != 2 * nl * D) {
                fprintf(stderr, "inkling2: the loop's message queries are not 2 x %d x %lld values\n", nl, (long long)D);
                exit(1);
            }
            float *q = load_tn(m, qn, 2 * nl * D), *kv = load_tn(m, kvn, 2 * nl * D);
            m->x2_loopq = falloc((int64_t)nl * 4 * D);
            for (int j = 0; j < nl; j++) {
                float *o = m->x2_loopq + (int64_t)j * 4 * D;
                memcpy(o, q + (int64_t)(2 * j) * D, D * sizeof(float));               /* q */
                memcpy(o + D, kv + (int64_t)(2 * j) * D, 2 * D * sizeof(float));      /* k, v */
                memcpy(o + 3 * D, q + (int64_t)(2 * j + 1) * D, D * sizeof(float));   /* mlp */
            }
            free(q); free(kv);
        }
        m->vis = ink2_vision_load(m, snap);
        if (ink2m_wanted()) m->mtp = ink2m_load(m, snap);
        else if (ink2df_wanted()) m->mtp = ink2df_load(m);
        g_ink2mc = m->mtp && ink2mc_wanted();
        g_ink2mcc = m->mtp && ink2mcc_wanted();
    } else if (load_boundaries) {
        m->embed      = load_w(m, "model.embed_tokens.weight", 0);
        { const char *en = embed_norm_name(&m->S); m->embed_norm = en ? load_tn(m, en, m->c.hidden) : NULL; }
        m->final_norm = load_tn(m, "model.norm.weight", m->c.hidden);
        m->lm_head    = load_w(m, "lm_head.weight", 1);
    }
    /* Inkling's audio "tower" is one embedding table + one RMSNorm. The int4
     * containers are text-only, so these usually arrive via an audio.safetensors
     * sidecar dropped in the snapshot dir (st_init indexes every *.safetensors).
     * Absent tensors = text-only engine, exactly as before. */
    if (load_boundaries && st_has(&m->S, "model.audio.encoder.weight")) {
        /* SEC (GHSA-w696): mel_bins/mel_vocab come straight from config.json with
         * no bounds. audio_embed_row indexes the table at (b*mel_vocab+v)*D with
         * b<mel_bins, v<mel_vocab — so the table must have exactly
         * mel_bins*mel_vocab rows or that index runs off the heap (bidirectional
         * OOB read, config-controlled). Reconcile the real element count against
         * the geometry before using it. */
        st_tensor *aet = st_find(&m->S, "model.audio.encoder.weight");
        if (c->mel_bins < 1 || c->mel_vocab < 1 || D < 1 ||
            (int64_t)c->mel_bins * c->mel_vocab > INT64_MAX / D ||
            !aet || aet->numel != (int64_t)c->mel_bins * c->mel_vocab * D) {
            fprintf(stderr, "[audio] rejected: encoder table has %lld elements, "
                    "config geometry is %d bins x %d levels x D=%d\n",
                    aet ? (long long)aet->numel : -1, c->mel_bins, c->mel_vocab, D);
            exit(1);
        }
        m->audio_enc  = load_w(m, "model.audio.encoder.weight", 0);
        m->audio_norm = load_tn(m, "model.audio.final_norm.weight", m->c.hidden);
        fprintf(stderr, "[audio] DMel encoder loaded (%d bins x %d levels -> D=%d)\n",
                c->mel_bins, c->mel_vocab, D);
    }
    m->L = calloc(c->n_layers, sizeof(Layer));
    for (int j = 0; j < 4; j++)
        m->cs[j] = calloc(c->n_state, sizeof(float*));   /* a loop pass's layers keep convolution states of their own */
    char nm[320];
    for (int i = layer_begin; i < layer_end; i++) {
        Layer *l = &m->L[i];
        if (c->v2) ink2_load_layer(m, i, nm, sizeof(nm));
        else {
        #define LD(field, suffix, want) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); l->field = load_tn(m,nm,want)
        const int64_t hd = L_HD(c,i), kvd = (int64_t)L_KV(c,i) * hd;
        #define LDW(field, suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); l->field = load_w(m,nm,1)
        LD(in_ln,  "input_layernorm.weight", D);
        LD(post_ln,"post_attention_layernorm.weight", D);
        LDW(q, "self_attn.q_proj.weight"); LDW(k, "self_attn.k_proj.weight");
        LDW(v, "self_attn.v_proj.weight"); LDW(r, "self_attn.r_proj.weight");
        LDW(o, "self_attn.o_proj.weight");
        LD(qn,"self_attn.q_norm.weight", hd); LD(kn,"self_attn.k_norm.weight", hd);
        LD(relp, "self_attn.rel_logits_proj.proj", (int64_t)c->d_rel * L_EXT(c,i));
        LD(k_cw, "self_attn.k_sconv.conv1d.weight", kvd * K);
        LD(v_cw, "self_attn.v_sconv.conv1d.weight", kvd * K);
        LD(a_cw, "attn_sconv.conv1d.weight", (int64_t)D * K);
        LD(m_cw, "mlp_sconv.conv1d.weight", (int64_t)D * K);
        if (!c->sparse[i]) {
            LDW(dg, "mlp.gate_proj.weight"); LDW(du, "mlp.up_proj.weight"); LDW(dd, "mlp.down_proj.weight");
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.global_scale",i); l->dgs = load_scalar(m,nm,1.f);
        } else {
            LD(router, "mlp.gate.weight", (int64_t)(c->n_experts + c->n_shared) * D);
            LD(rbias,  "mlp.gate.e_score_correction_bias", c->n_experts);
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.gate.global_scale",i); l->rgs = load_scalar(m,nm,1.f);
            LDW(sh_g, "mlp.shared_experts.gate_proj");
            LDW(sh_u, "mlp.shared_experts.up_proj");
            LDW(sh_d, "mlp.shared_experts.down_proj");
#ifdef COLI_METAL
            /* Move the bf16 shared-expert weights into one page-aligned slab
             * (gates, then ups, then downs) and repoint the Wt handles into
             * it: the CPU path reads the same bytes it always did, and the
             * slab registers once so the GPU fmt=5 path can resolve it. */
            if (g_metal && l->sh_g.h && l->sh_u.h && l->sh_d.h) {
                int64_t I = c->moe_inter, ns = c->n_shared;
                size_t one = (size_t)ns*I*D*2, pg = 16384;
                size_t len = (3*one + pg - 1) / pg * pg;
                void *sl = NULL;
                if (!posix_memalign(&sl, pg, len)) {
                    memcpy((char*)sl,           l->sh_g.h, one);
                    memcpy((char*)sl + one,     l->sh_u.h, one);
                    memcpy((char*)sl + 2*one,   l->sh_d.h, one);
                    free(l->sh_g.h); free(l->sh_u.h); free(l->sh_d.h);
                    l->sh_g.h = (uint16_t*)sl;
                    l->sh_u.h = (uint16_t*)((char*)sl + one);
                    l->sh_d.h = (uint16_t*)((char*)sl + 2*one);
                    coli_metal_register(sl, len);
                }
            }
#endif
        }
        #undef LD
        #undef LDW
        }
        /* conv states: raw inputs of the previous K-1 steps, zero-init */
        int kvdim = L_KV(c,i) * L_HD(c,i);
        for (int j = 0; j < 4; j++) if (allocate_state) {
            int C = (j < 2) ? kvdim : D;
            m->cs[j][i] = calloc((int64_t)C * (K-1), sizeof(float));
        }
    }
    ink_pace_end();
    for (int v = c->n_layers; v < c->n_state; v++) {   /* the loop's later passes, as their weight layers */
        const int w = ink_wl(c, v), kvdim = L_KV(c, w) * L_HD(c, w);
        if (allocate_state && w >= layer_begin && w < layer_end)
            for (int j = 0; j < 4; j++) m->cs[j][v] = calloc((int64_t)((j < 2) ? kvdim : D) * (K-1), sizeof(float));
    }
    /* container detection: converted snapshots store experts as U8 + .qs.
     * rb13/rb2 = bytes per packed row (D/2|D and I/2|I for int4|int8) */
    int64_t I = c->moe_inter, E = c->n_experts;
    /* a GGUF (st_gguf.h): mlp.experts.<e>.gate_proj / up_proj / down_proj in ggml types, each
     * layer its own; the slabs are sized for the largest (rb13 = half a gate+up row pair) */
    for (int i = layer_begin; i < layer_end; i++) if (c->sparse[i]) {
        const char *k3[3] = {"gate_proj", "up_proj", "down_proj"};
        st_tensor *tt[3];
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof(nm), "%s.%d.mlp.experts.0.%s", ink_lpfx(m), i, k3[k]);
            tt[k] = st_find(&m->S, nm);
        }
        if (!tt[0]) break;   /* the checkpoint's gate_up_proj: not a GGUF */
        if (!m->gx_t) {
            m->gx_t = calloc((size_t)c->n_layers * 3, sizeof(int)); m->gx_h = calloc((size_t)c->n_layers * 3, sizeof(int));
            if (!m->gx_t || !m->gx_h) { fprintf(stderr, "OOM\n"); exit(1); }
        }
        for (int k = 0; k < 3; k++) {
            if (!tt[k] || st_ggml_type_any(tt[k]->dtype) < 0) { fprintf(stderr, "layer %d: GGUF experts without mlp.experts.0.%s\n", i, k3[k]); exit(1); }
            m->gx_t[3 * i + k] = st_ggml_type_any(tt[k]->dtype);
            m->gx_h[3 * i + k] = coli_ggml_held_type(m->gx_t[3 * i + k], k < 2 ? I : D, k < 2 ? D : I, "INK_ILV16");
        }
        int64_t rbg = gq_row_bytes(m->gx_t[3 * i], D), rbu = gq_row_bytes(m->gx_t[3 * i + 1], D),
                rbd = gq_row_bytes(m->gx_t[3 * i + 2], I);
        if (rbg < 0 || rbu < 0 || rbd < 0 || tt[0]->nbytes != I * rbg || tt[1]->nbytes != I * rbu || tt[2]->nbytes != D * rbd) {
            fprintf(stderr, "layer %d: GGUF experts are not [%lld][%lld] of their types\n", i, (long long)I, (long long)D); exit(1);
        }
        for (int64_t e = 1; e < E; e++) {   /* every expert there, of the layer's types */
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof(nm), "%s.%d.mlp.experts.%lld.%s", ink_lpfx(m), i, (long long)e, k3[k]);
                const st_tensor *t = st_find(&m->S, nm);
                if (!t || t->dtype != tt[k]->dtype || t->nbytes != tt[k]->nbytes) { fprintf(stderr, "layer %d: GGUF expert %lld missing or of another type\n", i, (long long)e); exit(1); }
            }
        }
        m->gx = m->xq = 1;
        rbg = gq_row_bytes(m->gx_h[3 * i], D); rbu = gq_row_bytes(m->gx_h[3 * i + 1], D); rbd = gq_row_bytes(m->gx_h[3 * i + 2], I);
        if ((rbg + rbu + 1) / 2 > m->rb13) m->rb13 = (rbg + rbu + 1) / 2;
        if (rbd > m->rb2) m->rb2 = rbd;
    }
    if (c->v2 && !m->gx) {   /* a container's gate_up_proj (gate rows, then up rows), else the checkpoint's w13 */
        m->x2_names = 1;
        if (!st_find(&m->S, ink_xname(m, nm, sizeof(nm), layer_begin, 0))) m->x2_names = 2;
        if (!st_find(&m->S, ink_xname(m, nm, sizeof(nm), layer_begin, 0)) || !st_find(&m->S, ink_xname(m, nm, sizeof(nm), layer_begin, 1))) {
            fprintf(stderr, "inkling2: layer %d has no routed experts (%s)\n", layer_begin, nm);
            exit(1);
        }
    }
    m->ns13 = 2*I; m->ns2 = D;
    for (int i = layer_begin; i < layer_end; i++) if (c->sparse[i]) {
        st_tensor *t = st_find(&m->S, ink_xname(m, nm, sizeof(nm), i, 0));
        if (!m->gx && t && t->dtype == 3) {
            m->xq = 1;
            m->rb13 = t->nbytes / (E * 2*I);
            st_tensor *t2 = st_find(&m->S, ink_xname(m, nm, sizeof(nm), i, 1));
            m->rb2 = t2->nbytes / (E * (int64_t)D);
            if (m->rb13 != D && m->rb13*2 != D) { fprintf(stderr,"unsupported container row size %lld\n",(long long)m->rb13); exit(1); }
            /* int4 g64 (expert_ffn.h): a scale per 64 of each row, which the .qs count tells;
             * Inkling-2's containers only (tools/convert_inkling2_int4.py): with a hidden size of
             * 64 Inkling's per-row count would read the same */
            char qn[340];
            snprintf(qn, sizeof(qn), "%s.qs", ink_xname(m, nm, sizeof(nm), i, 0));
            if (c->v2 && D % XF_BLOCK == 0 && I % XF_BLOCK == 0 && st_numel(&m->S, qn) == E * 2*I * (D / XF_BLOCK)) {
                if (m->rb13 * 2 != D || m->rb2 * 2 != I) { fprintf(stderr, "int4 g64 container with row bytes %lld/%lld\n", (long long)m->rb13, (long long)m->rb2); exit(1); }
                m->xg64 = 1; m->ns13 = 2*I * (D / XF_BLOCK); m->ns2 = D * (I / XF_BLOCK);
            }
        }
        break;
    }
    int nsp = 0; for (int i = layer_begin; i < layer_end; i++) nsp += c->sparse[i];
    int64_t slotb = m->xq ? m->rb13*2*I + m->rb2*D + (m->ns13+m->ns2)*4
                  : m->quant_bits ? 3*I*D + (2*I+D)*4 : 3*I*D*4;
    double avail_auto = cap <= 0 ? mem_avail_bytes() : 0;
#ifdef COLI_VULKAN
    /* the device opens here, before the expert cache is sized: with the dense matrices on
     * the device only (COLI_VK_DENSE_HOST) their host copies are gone before the auto cap
     * measures what RAM is left (on a GPU that shares the RAM the device copy holds it) */
    double t_vk = now_s();
    ink_vk_init_model(m, layer_begin, layer_end);
    t0 += now_s() - t_vk;   /* the device's start is not the weights' load (dense_load_s), as before */
    if (cap <= 0 && g_ink_dho) avail_auto = mem_avail_bytes();
#endif
    if (cap <= 0) {   /* auto: fit the LRU in available RAM, 20% + 4 GB headroom */
        double avail = avail_auto;
        cap = avail > 0 ? (int)((avail*0.80 - 4e9) / ((double)slotb * (nsp ? nsp : 1))) : 16;
        if (cap < 4) cap = 4;
        if (cap > c->n_experts) cap = c->n_experts;
        fprintf(stderr, "[cap auto] %d experts/layer (%.1f GB cache budget)\n",
                cap, (double)cap*slotb*nsp/1e9);
#ifdef COLI_VULKAN
        if (g_ink_dho)
            fprintf(stderr, "[cap auto] dense weights on the device only: RAM measured after %.3f GB of host copies "
                    "went (%.3f GB available)\n", coli_vk_dense_host_dropped_bytes() / 1e9, avail / 1e9);
#endif
    }
    m->cache = calloc(c->n_layers, sizeof(LCache));
    for (int i = layer_begin; i < layer_end; i++) {
        LCache *lc = &m->cache[i];
        lc->cap = cap;
        if (c->sparse[i]) lc->slots = calloc(cap, sizeof(Slot));
        if (c->sparse[i]) {
            lc->slot_by_expert = malloc((size_t)E * sizeof(int));
            if (!lc->slot_by_expert) { fprintf(stderr,"OOM expert cache index\n"); exit(1); }
            for (int e = 0; e < E; e++) lc->slot_by_expert[e] = -1;
        }
    }
    /* container mode: slot storage is one page-aligned slab per sparse layer
     * (weights) plus one for the row scales, with every slot's pointers carved
     * out up front. Slots then recycle their region on eviction — no per-slot
     * malloc, and (under Metal) each slab registers ONCE for zero-copy GPU
     * resolve instead of churning register/unregister on every fill. */
    if (m->xq) {
        int64_t st13 = m->rb13*2*I, st2 = m->rb2*D;
        size_t pg = 16384;
        size_t wlen = ((size_t)cap*(st13+st2) + pg - 1) / pg * pg;
        size_t slen = ((size_t)cap*(m->ns13+m->ns2)*4 + pg - 1) / pg * pg;
        for (int i = layer_begin; i < layer_end; i++) {
            if (!c->sparse[i]) continue;
            void *wsl = NULL, *ssl = NULL;
            if (posix_memalign(&wsl, pg, wlen) || posix_memalign(&ssl, pg, slen)) {
                fprintf(stderr, "OOM expert slab layer %d (%zu MB)\n", i, (wlen+slen)>>20); exit(1); }
            for (int k = 0; k < cap; k++) {
                Slot *s = &m->cache[i].slots[k];
                s->p13 = (uint8_t*)wsl + (int64_t)k*(st13+st2);
                s->p2  = s->p13 + st13;
                s->s13 = (float*)ssl + (int64_t)k*(m->ns13+m->ns2);
                s->s2  = s->s13 + m->ns13;
            }
#ifdef COLI_METAL
            if (g_metal) { coli_metal_register(wsl, wlen); coli_metal_register(ssl, slen); }
#endif
        }
    }
    /* usage counters; seeded from a previous run's history when present */
    if (init_telemetry) {
        rt_init("inkling", c->n_layers, E);
        for (int i = 0; i < c->n_layers; i++) if (!c->sparse[i]) rt_drop_row(i);
        rt_drop_row(c->n_layers);                 /* inkling has no MTP row */
        m->eusage = rt_counts_all();              /* alias: the bump sites stay as they are */
    }
    m->dense_load_s = now_s() - t0;
}

static void model_init(Model *m, const char *snap, int cap, int bits) {
    model_init_range(m, snap, cap, bits, 0, 0, 1, 1, 1);
}

static double mem_avail_bytes(void) {
    /* Shared probe: Linux MemAvailable, macOS free+file-backed+purgeable,
     * Windows ullAvailPhys/commit. The #else here used to return 0, so
     * Windows auto-cap was always 16 experts/layer and never warned. */
    double gb = compat_mem_available_gb();
    if (gb > 0.0) return gb * 1e9;
    static int noted = 0;
    if (!noted) {
        noted = 1;
        fprintf(stderr, "[inkling] could not measure available RAM on this platform; "
                        "auto cache falls back to 16 experts/layer. Pass --cap to set it.\n");
    }
    return 0;
}

/* ---------- routed-expert slots: serial bookkeeping, parallel fills ---------- */
#ifdef COLI_CACHE_INDEX_TEST
static uint64_t g_slot_index_probes;
#define SLOT_INDEX_PROBE() (g_slot_index_probes++)
#else
#define SLOT_INDEX_PROBE() ((void)0)
#endif
/* Cache identity is mutated only by slot_acquire(), which keeps this index in
 * lockstep with the slot. Fills change bytes/filled but never identity. The
 * validation makes a stale/corrupt entry a miss instead of serving another
 * expert's weights; production slot_find then touches the LRU clock. */
static Slot *slot_indexed(Model *m, int layer, int eid) {
    LCache *lc = &m->cache[layer];
    if (eid < 0 || eid >= m->c.n_experts || !lc->slot_by_expert) return NULL;
    SLOT_INDEX_PROBE();
    int i = lc->slot_by_expert[eid];
    if (i < 0 || i >= lc->n || lc->slots[i].eid != eid) return NULL;
    return &lc->slots[i];
}
/* One byte per expert: routed in this turn or not. The dashboard's Brain tab
 * reads it as the HITS bitmap after every turn (serve_hits), and it is cleared
 * there. Lives outside INKLING_NO_MAIN because the routing site that marks it
 * is compiled into the segment adapter object too. */
static void ehit_mark(Model *m, int layer, int eid) {
    Cfg *c = &m->c;
    if (!m->ehit) {
        m->ehit = calloc((size_t)c->n_layers, sizeof(uint8_t *));
        for (int i = 0; i < c->n_layers; i++) m->ehit[i] = calloc((size_t)c->n_experts, 1);
    }
    if (layer >= 0 && layer < c->n_layers && eid >= 0 && eid < c->n_experts) m->ehit[layer][eid] = 1;
}

static Slot *slot_find(Model *m, int layer, int eid) {
    Slot *s = slot_indexed(m, layer, eid);
    if (s) s->used = ++m->clock;
    return s;
}

/* A round holds every acquired slot until compute completes. Pinned slots
 * cannot be eviction victims, so they must not count toward that round's room.
 * npin is pins_load's upper bound; sparse history may pin fewer per layer. */
static int slot_round_cap(const Model *m, int layer) {
    int room = m->cache[layer].cap - m->npin;
    return room > 0 ? room : 1;
}

/* allocate a slot (or evict the LRU non-pinned one); serial callers only */
static Slot *slot_acquire(Model *m, int layer, int eid) {
    LCache *lc = &m->cache[layer]; Cfg *c = &m->c;
    if (eid < 0 || eid >= c->n_experts || !lc->slot_by_expert) {
        fprintf(stderr,"layer %d: invalid expert id %d for cache index\n",layer,eid); exit(1); }
    int64_t D = c->hidden, I = c->moe_inter, n13 = 2*I*D, n2 = D*I;
    Slot *s;
    if (lc->n < lc->cap) {
        s = &lc->slots[lc->n++];
        if (m->xq)              { /* slab-carved at model_init; nothing to allocate */ }
        else if (m->quant_bits) { s->q13 = malloc(n13); s->q2 = malloc(n2);
                                  s->s13 = falloc(2*I); s->s2 = falloc(D);
                                  if (!s->q13 || !s->q2) { fprintf(stderr,"OOM expert slot\n"); exit(1); } }
        else                    { s->f13 = falloc(n13); s->f2 = falloc(n2); }
    } else {
        int lru = -1, dev = -1;   /* an expert the Vulkan tier holds goes first (vkt_ram_first) */
        for (int i = 0; i < lc->n; i++) {
            if (lc->slots[i].pinned) continue;
            if (lc->slots[i].eid >= 0 && XT(ram_first)(layer, lc->slots[i].eid)) {
                if (dev < 0 || lc->slots[i].used < lc->slots[dev].used) dev = i;
                continue;
            }
            if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
        }
        if (dev >= 0) { lru = dev; XT(ram_gave)(); }
        if (lru < 0) { fprintf(stderr, "layer %d: cache cap %d entirely pinned\n", layer, lc->cap); exit(1); }
        s = &lc->slots[lru];
    }
    int si = (int)(s - lc->slots);
    if (s->eid >= 0 && s->eid < c->n_experts &&
        lc->slot_by_expert[s->eid] == si)
        lc->slot_by_expert[s->eid] = -1;
    s->eid = eid; s->used = ++m->clock; s->filled = 0; s->pinned = 0;
    lc->slot_by_expert[eid] = si;
    return s;
}

/* pure I/O (+ optional requant): safe to run in parallel across slots */
/* Inkling-2's checkpoint interleaves an expert's gate and up rows (row 2i gate i, 2i + 1 up i):
 * back to gate rows, then up rows, as the kernels read them */
static void ink2_deinterleave(float *w, int64_t I, int64_t D) {
    float *t = falloc(2 * I * D);
    for (int64_t i = 0; i < I; i++) {
        memcpy(t + i * D, w + (2 * i) * D, (size_t)D * sizeof(float));
        memcpy(t + (I + i) * D, w + (2 * i + 1) * D, (size_t)D * sizeof(float));
    }
    memcpy(w, t, (size_t)(2 * I * D) * sizeof(float));
    free(t);
}

#ifdef COLI_NPU
static int64_t g_ink_gx_read;   /* GGUF expert bytes read by slot_fill (from the SSD or the OS cache) */
#endif
static void slot_fill(Model *m, int layer, Slot *s) {
    Cfg *c = &m->c;
    int64_t D = c->hidden, I = c->moe_inter, n13 = 2*I*D, n2 = D*I;
    int64_t eid = s->eid;
    char nm[320], qs[340];
    if (m->gx) {   /* GGUF: the expert's gate rows, then its up rows, then down: three slices,
                    * interleaved by 16 rows through a copy where the slots hold them so */
        static __thread uint8_t *raw; static __thread int64_t raw_n;
        const int *t3 = m->gx_t + 3 * layer, *h3 = m->gx_h + 3 * layer;
        const int64_t rb[3] = { gq_row_bytes(t3[0], D), gq_row_bytes(t3[1], D), gq_row_bytes(t3[2], I) };
        const int64_t rows[3] = { I, I, D }, cols[3] = { D, D, I };
        uint8_t *dst[3] = { s->p13, s->p13 + I * gq_row_bytes(h3[0], D), s->p2 };
        const char *k3[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof(nm), "%s.%d.mlp.experts.%lld.%s", ink_lpfx(m), layer, (long long)eid, k3[k]);
            st_tensor *t = st_find(&m->S, nm);
            const int64_t n = rows[k] * rb[k];
#ifdef COLI_NPU
            __atomic_fetch_add(&g_ink_gx_read, n, __ATOMIC_RELAXED);   /* --npu-stats: bytes read */
#endif
            if (h3[k] == t3[k]) { pread_all(t->fd, dst[k], n, t->off); continue; }
            if (raw_n < n) {
                free(raw); raw = malloc((size_t)n); raw_n = raw ? n : 0;
                if (!raw) { fprintf(stderr, "OOM GGUF expert\n"); exit(1); }
            }
            pread_all(t->fd, raw, n, t->off);
            gq_r16_pack(h3[k], dst[k], raw, (int)rows[k], (int)cols[k]);
        }
        s->filled = 1;
        return;
    }
    if (m->xq) {
        ink_xname(m, nm, sizeof(nm), layer, 0);
        read_u8_slice(&m->S, nm, s->p13, eid*2*I*m->rb13, 2*I*m->rb13);
        snprintf(qs,sizeof(qs),"%s.qs",nm);
        read_f32_slice(&m->S, qs, s->s13, eid*m->ns13, m->ns13);
        ink_xname(m, nm, sizeof(nm), layer, 1);
        read_u8_slice(&m->S, nm, s->p2, eid*D*m->rb2, D*m->rb2);
        snprintf(qs,sizeof(qs),"%s.qs",nm);
        read_f32_slice(&m->S, qs, s->s2, eid*m->ns2, m->ns2);
    } else if (m->quant_bits) {
        float *tmp = falloc(n13 > n2 ? n13 : n2);
        read_f32_slice(&m->S, ink_xname(m, nm, sizeof(nm), layer, 0), tmp, eid*n13, n13);
        if (m->x2_names == 2) ink2_deinterleave(tmp, I, D);
        quantize_rows(tmp, s->q13, s->s13, 2*I, D, m->quant_bits);
        ink_xname(m, nm, sizeof(nm), layer, 1);
        read_f32_slice(&m->S, nm, tmp, eid*n2, n2);
        quantize_rows(tmp, s->q2, s->s2, D, I, m->quant_bits);
        free(tmp);
    } else {
        read_f32_slice(&m->S, ink_xname(m, nm, sizeof(nm), layer, 0), s->f13, eid*n13, n13);
        if (m->x2_names == 2) ink2_deinterleave(s->f13, I, D);
        read_f32_slice(&m->S, ink_xname(m, nm, sizeof(nm), layer, 1), s->f2, eid*n2, n2);
    }
    s->filled = 1;
}

/* A round's missed experts into their slots. Inkling-2's int4 g64 container: each expert's four
 * slices (gate_up and its scales, down and its scales: 17.9 MB on Inkling-2-Small) in pieces of
 * at most INK_FILL_PIECE bytes, every piece of the round read at once on INK_FILL_THREADS threads
 * (default 12), so the disk has as many reads in flight as it serves well: a decode step misses
 * two or three experts a layer, which one thread each read as four reads after another.
 * Measured on Inkling-2-Small (two NVMe in RAID0, 64 tokens on three prompts, the CUDA build):
 * 3.5-4.5 ms of fill an expert before, 3.0-3.1 with 12 threads, 1.31-1.62 -> 1.64-1.70 tok/s;
 * 8 threads 2.7-3.5 ms, 16 3.1-3.3, 32 3.5. Elsewhere slot_fill an expert a thread, as before.
 * layers[j] is fill[j]'s layer, or NULL for `layer`. */
#define INK_FILL_PIECE (2 << 20)
static int ink_fill_threads(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("INK_FILL_THREADS"); n = e && atoi(e) > 0 ? atoi(e) : 12; }
    return n;
}
/* INK_FILL_DIRECT (default on, Linux): the pieces read with O_DIRECT, past the page cache, each
 * piece's 4 KiB-aligned span into a buffer of the thread's and the piece copied out (a container's
 * slices start wherever its header ends). Measured on two NVMe in RAID0, the engine's pieces of
 * 2 MiB: 2.3 ms an expert against 3.0 buffered in rounds of three, 2.1-2.3 against 2.8-3.0 deeper
 * (8.2 GB/s against 6.0); Inkling-2-Small's decode (the CUDA build, 48 tokens on two prompts,
 * alternated) 1.96-2.01 -> 2.30-2.33 tok/s, the prompt 12.8-13.1 -> 11.0-11.2 s. A file system
 * without O_DIRECT, or a read it refuses, falls back to the buffered read for good. */
#if defined(__linux__) && defined(O_DIRECT)
static int ink_fill_direct_on = -1;
static int ink_dfd_of[1024];   /* the O_DIRECT twin of a shard's fd (index: the fd), 0 unknown, -1 none */
static int ink_dfd(int fd) {
    if (ink_fill_direct_on < 0) { const char *e = getenv("INK_FILL_DIRECT"); ink_fill_direct_on = !(e && *e == '0'); }
    if (!ink_fill_direct_on || fd < 0 || fd >= 1024) return -1;
    if (!ink_dfd_of[fd]) {
        char lk[64], path[4096];
        snprintf(lk, sizeof lk, "/proc/self/fd/%d", fd);
        const ssize_t n = readlink(lk, path, sizeof path - 1);
        int d = -1;
        if (n > 0) { path[n] = 0; d = open(path, O_RDONLY | O_DIRECT); }
        ink_dfd_of[fd] = d >= 0 ? d : -1;
        static int said;
        if (d >= 0 && !said) { said = 1; fprintf(stderr, "[inkling] the experts' reads with O_DIRECT, past the page cache (INK_FILL_DIRECT=0: buffered)\n"); }
    }
    return ink_dfd_of[fd];
}
/* The pieces' aligned buffers, one a reader, kept across rounds (a round's readers are a new team
 * of the fill thread's each time: buffers of their own would leak); a round holds them all. */
static uint8_t **ink_bb;
static int ink_nbb;
static pthread_mutex_t ink_bb_mu = PTHREAD_MUTEX_INITIALIZER;
static int ink_bb_take(int n) {   /* locked on success: 1 */
    pthread_mutex_lock(&ink_bb_mu);
    if (n > ink_nbb) {
        uint8_t **b = realloc(ink_bb, (size_t)n * sizeof *b);
        if (!b) { pthread_mutex_unlock(&ink_bb_mu); return 0; }
        ink_bb = b;
        for (; ink_nbb < n; ink_nbb++)
            if (posix_memalign((void **)&ink_bb[ink_nbb], 4096, INK_FILL_PIECE + 8192)) { pthread_mutex_unlock(&ink_bb_mu); return 0; }
    }
    return 1;
}
/* 1 when the piece came through O_DIRECT */
static int ink_pread_direct(int dfd, uint8_t *bb, uint8_t *dst, int64_t n, int64_t off) {
    const int64_t a = off & ~(int64_t)4095, e = (off + n + 4095) & ~(int64_t)4095, need = off + n - a;
    if (e - a > INK_FILL_PIECE + 8192) return 0;
    int64_t got = 0;
    while (got < need) {
        const ssize_t r = pread(dfd, bb + got, (size_t)(e - a - got), a + got);
        if (r < 0 || (r == 0 && got < need)) return 0;
        if (r == 0) break;
        got += r;
    }
    memcpy(dst, bb + (off - a), (size_t)n);
    return 1;
}
#endif
static void ink_fill_slots(Model *m, int layer, const int *layers, Slot **fill, int nfill) {
    if (nfill < 1) return;
    if (!m->xg64) {
        #pragma omp parallel for schedule(dynamic,1)
        for (int j = 0; j < nfill; j++) slot_fill(m, layers ? layers[j] : layer, fill[j]);
        return;
    }
    const int64_t D = m->c.hidden, I = m->c.moe_inter;
    typedef struct { int fd; int64_t off; uint8_t *dst; int64_t n; } Piece;
    int64_t cap = 0;
    const int64_t len[4] = { 2*I*m->rb13, m->ns13 * 4, D*m->rb2, m->ns2 * 4 };
    for (int k = 0; k < 4; k++) cap += (len[k] + INK_FILL_PIECE - 1) / INK_FILL_PIECE;
    cap *= nfill;
    Piece *pc = malloc((size_t)cap * sizeof *pc);
    if (!pc) { fprintf(stderr, "OOM fill\n"); exit(1); }
    int np = 0;
    for (int j = 0; j < nfill; j++) {
        const int L = layers ? layers[j] : layer;
        Slot *s = fill[j];
        const int64_t e = s->eid;
        char nm[320], qs[340];
        st_tensor *t[4];
        t[0] = st_find(&m->S, ink_xname(m, nm, sizeof(nm), L, 0));
        snprintf(qs, sizeof(qs), "%s.qs", nm); t[1] = st_find(&m->S, qs);
        t[2] = st_find(&m->S, ink_xname(m, nm, sizeof(nm), L, 1));
        snprintf(qs, sizeof(qs), "%s.qs", nm); t[3] = st_find(&m->S, qs);
        uint8_t *dst[4] = { s->p13, (uint8_t *)s->s13, s->p2, (uint8_t *)s->s2 };
        for (int k = 0; k < 4; k++) {
            if (!t[k]) { fprintf(stderr, "layer %d: the container lacks an expert tensor (%d)\n", L, k); exit(1); }
            for (int64_t o = 0; o < len[k]; o += INK_FILL_PIECE)
                pc[np++] = (Piece){ t[k]->fd, t[k]->off + e * len[k] + o, dst[k] + o,
                                    len[k] - o < INK_FILL_PIECE ? len[k] - o : INK_FILL_PIECE };
        }
    }
#if defined(__linux__) && defined(O_DIRECT)
    int *dfd = malloc((size_t)np * sizeof(int));   /* opened here, outside the threads */
    if (!dfd) { fprintf(stderr, "OOM fill\n"); exit(1); }
    const int nt = ink_fill_threads();
    const int held = ink_bb_take(nt);
    for (int i = 0; i < np; i++) dfd[i] = held ? ink_dfd(pc[i].fd) : -1;
    int refused = 0;
    #pragma omp parallel for schedule(dynamic,1) num_threads(nt) reduction(|:refused)
    for (int i = 0; i < np; i++) {
        if (dfd[i] >= 0 && ink_pread_direct(dfd[i], ink_bb[omp_get_thread_num()], pc[i].dst, pc[i].n, pc[i].off)) continue;
        refused |= dfd[i] >= 0;
        pread_all(pc[i].fd, pc[i].dst, pc[i].n, pc[i].off);
        posix_fadvise(pc[i].fd, pc[i].off, pc[i].n, POSIX_FADV_DONTNEED);
    }
    if (held) pthread_mutex_unlock(&ink_bb_mu);
    if (refused && ink_fill_direct_on) {
        ink_fill_direct_on = 0;
        fprintf(stderr, "[inkling] an O_DIRECT read was refused: the experts' reads go through the page cache from now on\n");
    }
    free(dfd);
#else
    #pragma omp parallel for schedule(dynamic,1) num_threads(ink_fill_threads())
    for (int i = 0; i < np; i++) {
        pread_all(pc[i].fd, pc[i].dst, pc[i].n, pc[i].off);
        posix_fadvise(pc[i].fd, pc[i].off, pc[i].n, POSIX_FADV_DONTNEED);
    }
#endif
    free(pc);
    for (int j = 0; j < nfill; j++) fill[j]->filled = 1;
}

/* A round's reads on a thread of their own while the caller computes the experts the round
 * found in RAM, then the read ones: a decode step misses two or three experts a layer, and the
 * CPU used to wait for them before computing any. INK_FILL_ASYNC=0 reads first, as before.
 * Only the int4 g64 container's reads (ink_fill_slots' pieces) go to the thread. */
typedef struct { Model *m; int layer; Slot **fill; int nfill, on; pthread_t th; } InkFillJob;
static int ink_fill_async(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("INK_FILL_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
/* INK_FILL_DELAY_US (tests): the thread waits that long before it reads, so that a pair computed
 * before its expert's read finished would show in the oracles instead of hiding in the timing */
static void *ink_fill_job(void *p) {
    InkFillJob *j = p;
    static int delay = -1;
    if (delay < 0) { const char *e = getenv("INK_FILL_DELAY_US"); delay = e ? atoi(e) : 0; }
    if (delay > 0) usleep((useconds_t)delay);
    ink_fill_slots(j->m, j->layer, NULL, j->fill, j->nfill);
    return NULL;
}
/* Starts the reads; 1 when they run on the thread (ink_fill_end joins it), 0 when they are done. */
static int ink_fill_begin(InkFillJob *j, Model *m, int layer, Slot **fill, int nfill, int others) {
    *j = (InkFillJob){ .m = m, .layer = layer, .fill = fill, .nfill = nfill };
    if (nfill < 1) return 0;
    if (others > 0 && m->xg64 && ink_fill_async() && pthread_create(&j->th, NULL, ink_fill_job, j) == 0)
        return j->on = 1;
    double tf = now_s();
    ink_fill_slots(m, layer, NULL, fill, nfill);
    m->t_fill += now_s() - tf;
    return 0;
}
/* The wait for the reads past the caller's own work: the fill time the step still pays. */
static void ink_fill_end(InkFillJob *j) {
    if (!j->on) return;
    double tf = now_s();
    pthread_join(j->th, NULL);
    j->m->t_fill += now_s() - tf;
    j->on = 0;
}

/* pin the top-N experts per sparse layer from a usage-history file (colibri
 * .coli_usage convention: one uint32 count per expert per layer). Pins are
 * regular cache slots flagged non-evictable, filled in parallel at startup.
 * Toggles: PIN=off (or PIN=0) skips cache warming entirely (no seeding, no
 * pins, cold LRU start); PIN_N=0 seeds the ranking from the history but pins
 * nothing; PIN=<path> uses an alternate history file; PIN_N=<n> pin depth. */
static void pins_load(Model *m, const char *snap) {
    Cfg *c = &m->c; int E = c->n_experts;
    char up[2048];
    const char *env = getenv("PIN");
    if (env && (!strcmp(env, "off") || !strcmp(env, "0"))) {
        fprintf(stderr, "[pin] cache warming disabled (PIN=%s)\n", env);
        return;
    }
    if (env) snprintf(up, sizeof(up), "%s", env);
    else snprintf(up, sizeof(up), "%s/.coli_usage", snap);
    /* Reads both layouts: the IKU1 block every previous inkling wrote, and the shared
     * text format. Dimension and identity checks moved into the reader, which refuses
     * by name instead of with a generic 'ignoring'. Counts land straight in eusage. */
    if (rt_load(up) <= 0) return;
    int cap = m->cache[0].cap;
    /* default: pin half the cap. Measured on the 975B: cap/4 (19/layer) gave
     * 83.6% hit / 0.32 tok/s; 40/layer gave 95.6% / 0.80 tok/s — decode fills
     * run at queue depth ~1, so every pinned expert removes a ~35ms stall. */
    m->npin = getenv("PIN_N") ? atoi(getenv("PIN_N")) : cap/2;
    if (m->npin > cap - 8) m->npin = cap - 8;
    if (m->npin < 0) m->npin = 0;
    Slot **ps = malloc((size_t)c->n_layers * m->npin * sizeof(Slot*));
    int *pl = malloc((size_t)c->n_layers * m->npin * sizeof(int));
    int np = 0;
    for (int i = 0; i < c->n_layers; i++) {
        const uint32_t *tmp = rt_counts(i);                /* seeded by rt_load above */
        if (!tmp || !c->sparse[i] || !m->npin) continue;
        for (int r = 0; r < m->npin; r++) {                /* top-N selection */
            int best = -1; uint32_t bv = 0;
            for (int e = 0; e < E; e++) {
                int taken = slot_indexed(m, i, e) != NULL;
                if (!taken && tmp[e] >= bv && tmp[e] > 0) { bv = tmp[e]; best = e; }
            }
            if (best < 0) break;
            Slot *s = slot_acquire(m, i, best);
            s->pinned = 1;
            ps[np] = s; pl[np] = i; np++;
        }
    }
    if (np) {
        double t0 = now_s();
        ink_pace_begin();
        if (ink_warm_mbps() > 0) {   /* paced: the warm start's reader threads */
            #pragma omp parallel for schedule(dynamic,1) num_threads(ink_warm_threads())
            for (int j = 0; j < np; j++) slot_fill(m, pl[j], ps[j]);
        } else {
            #pragma omp parallel for schedule(dynamic,1)
            for (int j = 0; j < np; j++) slot_fill(m, pl[j], ps[j]);
        }
        ink_pace_end();
        fprintf(stderr, "[pin] %d experts pinned (%d/layer) from %s in %.1fs\n",
                np, m->npin, up, now_s()-t0);
    }
    free(ps); free(pl);
}

/* usage snapshot: rewritten after every generation run (same contract as
 * glm's .coli_usage — copy it aside if you need a stable ranking).
 * USAGE_SAVE=0 skips the rewrite (e.g. benchmark loops that would skew the
 * ranking); PIN=off also implies no save (that run never seeded counts). */
static int usage_save(Model *m, const char *snap) {
    (void)m;                              /* the counters live in route_trace.h now */
    char up[2048];
    const char *env = getenv("PIN");
    /* USAGE_SAVE=0 is honoured inside rt_save itself (#1039) */
    if (env && (!strcmp(env, "off") || !strcmp(env, "0"))) return 0;
    if (env) snprintf(up, sizeof(up), "%s", env);
    else snprintf(up, sizeof(up), "%s/.coli_usage", snap);
    /* One format for every engine now: sparse text with the dimension and identity
     * header. The IKU1 block this replaced is still readable on load, so a history
     * written by an older inkling keeps working and is rewritten in the new form. */
    return rt_save(up, 1);
}

/* KV rows actually kept per layer: sliding layers only ever attend to the last
 * `window` positions (t0 clamp in attention), so their cache is a ring of
 * `window` rows instead of max_t — at 32k context that is a ~64x cut on the
 * 5-of-6 sliding layers. Global layers keep the full max_t. Must be computed
 * from the SAME max_t the buffers were allocated with (m->max_t). */
static inline int kv_ring_rows(const Cfg *c, int li, int max_t) {
    return (c->local[li] && c->window > 0 && c->window < max_t) ? c->window : max_t;
}

/* A short convolution over S rows: in a multiplexed step each row is the next input
 * of its own conversation's bank (sconv_apply over that one row), else the rows are a
 * sequence through the Model's bank. */
static void ink_sconv(Model *m, float *seq, int S, int C, const float *w, int bank, int li) {
    if (!m->mux_rows) { sconv_apply(seq, S, C, w, m->cs[bank][li], m->c.conv_k); return; }
    for (int s = 0; s < S; s++)
        sconv_apply(seq + (int64_t)s*C, 1, C, w, m->mux_rows[s].seq->cs[bank][li], m->c.conv_k);
}

/* ---------- attention (GQA + sliding/global + relative bias + K/V sconv) ---------- */
static void attention(Model *m, Layer *l, int li, float *x, int S, int pos0, float *out) {
    Cfg *c = &m->c;
    int D = c->hidden, H = L_HEADS(c,li), KV = L_KV(c,li), hd = L_HD(c,li), ext = L_EXT(c,li);
    int local = c->local[li];
    /* the ring made an over-run silent (t%win wraps instead of writing OOB), so
     * fail fast here: every caller sizes the cache via kv_alloc before stepping */
    const InkRow *mr = m->mux_rows;   /* a multiplexed step: each row's own conversation and position */
    int mt = m->max_t;   /* a multiplexed step: each row's conversation has rows of its own (InkSeq.max_t) */
    if (mr) { mt = 0; for (int s = 0; s < S; s++) { if (mr[s].pos >= mr[s].seq->max_t) { fprintf(stderr, "attention: pos %d exceeds kv alloc %d\n", mr[s].pos, mr[s].seq->max_t); exit(1); } if (mr[s].seq->max_t > mt) mt = mr[s].seq->max_t; } }
    else if (pos0 + S > m->max_t) { fprintf(stderr, "attention: pos %d+%d exceeds kv alloc %d\n", pos0, S, m->max_t); exit(1); }
    int qdim = H*hd, kvdim = KV*hd, group = H/KV;
    float *q  = falloc((int64_t)S*qdim);
    float *k  = falloc((int64_t)S*kvdim);
    float *vv = falloc((int64_t)S*kvdim);
    float *rr = falloc((int64_t)S*H*c->d_rel);
    matmul_w(q,  x, l->q, S, D, qdim);
    matmul_w(k,  x, l->k, S, D, kvdim);
    matmul_w(vv, x, l->v, S, D, kvdim);
    matmul_w(rr, x, l->r, S, D, H*c->d_rel);
    /* short convs on K and V (sequence-wise, over the raw projections) */
    ink_sconv(m, k,  S, kvdim, l->k_cw, 0, li);
    ink_sconv(m, vv, S, kvdim, l->v_cw, 1, li);
    /* per-head q/k rmsnorm (scaling below is 1/hd, not 1/sqrt(hd), because of this) */
    for (int s = 0; s < S; s++) {
        for (int h = 0; h < H;  h++) rmsnorm_row(q + (int64_t)s*qdim  + h*hd, q + (int64_t)s*qdim  + h*hd, l->qn, hd, c->eps);
        for (int h = 0; h < KV; h++) rmsnorm_row(k + (int64_t)s*kvdim + h*hd, k + (int64_t)s*kvdim + h*hd, l->kn, hd, c->eps);
    }
    /* Rows for positions inside this batch are read from the k/vv scratch, not
     * the cache: with a ring, appending the whole batch up front could overwrite
     * history rows that earlier queries in the batch still need. The scratch
     * holds exactly what the cache would (post-sconv, post-rmsnorm), so the
     * arithmetic is unchanged; the cache is appended after scoring. */
    const int win0 = kv_ring_rows(c, li, m->max_t);
    float scale = 1.f / (float)hd;
    float *ctx = falloc((int64_t)S*qdim);
    /* a (KV head, row) at a time with the KV head's `group` query heads one after the other, so the K and V rows
     * one head reads are in the cache for the next: each head's arithmetic is the (head, row) loop's, word for word
     * (a reordered form changed the compiler's fusions, and with them the bits) */
    #pragma omp parallel
    {
        float *rl = malloc(ext * sizeof(float));
        float *sc = malloc((size_t)mt * sizeof(float));
        #pragma omp for collapse(2) schedule(static)
        for (int g = 0; g < KV; g++) {
            for (int s = 0; s < S; s++) for (int hh = 0; hh < group; hh++) {
                int h = g * group + hh;
                int qpos = mr ? mr[s].pos : pos0 + s;
                const int win = mr ? kv_ring_rows(c, li, mr[s].seq->max_t) : win0;
                int sp0 = mr ? qpos : pos0;       /* the scratch's first position: the row's own in a multiplexed step */
                int t0 = local && qpos - c->window + 1 > 0 ? qpos - c->window + 1 : 0;
                int tb = sp0 > t0 ? sp0 : t0;   /* first row served by the scratch */
                float **Kc = mr ? mr[s].seq->K : m->K, **Vc = mr ? mr[s].seq->V : m->V;
                int64_t srow = mr ? (int64_t)s*kvdim : 0;
                /* mix the relative-bias bank for this (token, head): rl[dist] */
                const float *rv = rr + (int64_t)s*H*c->d_rel + h*c->d_rel;
                /* dev's loop: run over the bank's rows first, the compiler fused it otherwise in this file */
                for (int e = 0; e < ext; e++) {
                    float acc = 0.f;
                    for (int d = 0; d < c->d_rel; d++) acc += rv[d] * l->relp[(int64_t)d*ext + e];
                    rl[e] = acc;
                }
                /* tau: log-length scaling on global layers (f32, per query pos) */
                float tau = 1.f;
                if (!local && c->log_floor > 0) {
                    double en = (double)(qpos + 1) / c->log_floor;
                    if (en > 1.0) tau = 1.f + c->log_alpha * (float)log(en);
                }
                const float *qv = q + (int64_t)s*qdim + h*hd;
                const float *Kh = Kc[li] + ((int64_t)(h/group)*win)*hd;
                const float *Kb = k  + srow + (int64_t)(h/group)*hd;
                for (int t = t0; t <= qpos; t++) {
                    const float *kv = t < tb ? Kh + (int64_t)(t % win)*hd
                                             : Kb + (int64_t)(t - sp0)*kvdim;
                    float acc = dot_f32_lanes(qv, kv, hd);
                    int dist = qpos - t;
                    sc[t - t0] = tau * (acc*scale + (dist < ext ? rl[dist] : 0.f));
                }
                int n = qpos - t0 + 1;
                softmax_row(sc, n);
                float *cx = ctx + (int64_t)s*qdim + h*hd;
                for (int d = 0; d < hd; d++) cx[d] = 0.f;
                const float *Vh = Vc[li] + ((int64_t)(h/group)*win)*hd;
                const float *Vb = vv + srow + (int64_t)(h/group)*hd;
                for (int t = t0; t <= qpos; t++) {
                    const float *vrow = t < tb ? Vh + (int64_t)(t % win)*hd
                                               : Vb + (int64_t)(t - sp0)*kvdim;
                    float a = sc[t - t0];
                    for (int d = 0; d < hd; d++) cx[d] += a * vrow[d];
                }
            }
        }
        free(rl); free(sc);
    }
    /* append K,V to the cache (ring on sliding layers); rows the ring would
     * overwrite within this same batch are skipped, they can never be read */
    int s0 = !mr && S - win0 > 0 ? S - win0 : 0;   /* a multiplexed step: every row to its own cache */
    for (int s = s0; s < S; s++) for (int h = 0; h < KV; h++) {
        int t = mr ? mr[s].pos : pos0 + s;
        const int win = mr ? kv_ring_rows(c, li, mr[s].seq->max_t) : win0;
        float *Kd = mr ? mr[s].seq->K[li] : m->K[li], *Vd = mr ? mr[s].seq->V[li] : m->V[li];
        memcpy(Kd + ((int64_t)h*win + t % win)*hd, k  + (int64_t)s*kvdim + h*hd, hd*sizeof(float));
        memcpy(Vd + ((int64_t)h*win + t % win)*hd, vv + (int64_t)s*kvdim + h*hd, hd*sizeof(float));
    }
    matmul_w(out, ctx, l->o, S, qdim, D);
    free(q); free(k); free(vv); free(rr); free(ctx);
}

static void ink2m_begin(Model *m, int S);                         /* inkling2_mtp.h */
static void ink2m_capture(Model *m, int k, const float *x, int S);
static void ink2m_end(Model *m, int pos0, int S);
#include "inkling2.h"   /* Inkling-2: its attention, convolutions and attention residuals */
#include "inkling2_vision.h"   /* Inkling-2: its vision tower */

/* ---------- dense MLP ---------- */
static void dense_mlp(Model *m, Layer *l, float *x, int S, float *out) {
    Cfg *c = &m->c; int D = c->hidden, I = c->dense_inter;
    float *g = falloc((int64_t)S*I), *u = falloc((int64_t)S*I);
    matmul_w(g, x, l->dg, S, D, I);
    matmul_w(u, x, l->du, S, D, I);
    for (int64_t i = 0; i < (int64_t)S*I; i++) g[i] = siluf(g[i]) * u[i];
    matmul_w(out, g, l->dd, S, I, D);
    for (int64_t i = 0; i < (int64_t)S*D; i++) out[i] *= l->dgs;
    free(g); free(u);
}

/* ---------- MoE: sigmoid router + bias top-k, joint routed+shared weights ----------
 * Three passes per layer call: (1) route every position and acquire slots,
 * (2) fill ALL missing experts in one parallel burst (the NVMe wants queue
 * depth — during prefill this batches the whole sequence's misses), then
 * (3) compute. */
/* shared experts for all S positions: gamma inside (before down_proj is
 * linear, so applied at the end). Factored out so the Metal path can run it
 * on the CPU while the last routed-expert round is in flight on the GPU.
 *
 * Prefill batches positions so each shared matrix is traversed once per chunk,
 * rather than once per token. Decode (S=1) deliberately stays on the original
 * scalar path: its scratch remains tiny and the compiler sees a one-row GEMV.
 * Bound the batch scratch to 64 MiB so a long prompt cannot turn this speedup
 * into a memory spike. INK_SHARED_BATCH=0 restores the scalar path; a positive
 * value sets a smaller maximum row count for deterministic A/B tests. */
static int shared_batch_rows(int S, int D, int I) {
    if (S <= 1) return 1;
    const char *env = getenv("INK_SHARED_BATCH");
    if (env) {
        int requested = atoi(env);
        if (requested <= 0) return 1;
        if (requested < S) S = requested;
    }
    int64_t row_bytes = ((int64_t)2*I + D) * (int64_t)sizeof(float);
    int64_t bounded = (64LL << 20) / (row_bytes > 0 ? row_bytes : 1);
    if (bounded < 1) bounded = 1;
    if (S > bounded) S = (int)bounded;
    return S;
}
static void shared_experts_cpu(Model *m, Layer *l, const float *x, int S,
                               float *out, const float *wgt,
                               float *g, float *u, float *hh) {
    Cfg *c = &m->c;
    int D = c->hidden, K = c->topk, I = c->moe_inter, ns = c->n_shared;
    if (ns <= 0 || S <= 0) return;
    int B = shared_batch_rows(S, D, I);
    if (B == 1) {
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s*D;
            float *os = out + (int64_t)s*D;
            const float *w = wgt + (int64_t)s*(K+ns);
            for (int j = 0; j < ns; j++) {
                matmul_w(g, xs, wt_off_i(l->sh_g, (int64_t)j*I*D, D), 1, D, I);
                matmul_w(u, xs, wt_off_i(l->sh_u, (int64_t)j*I*D, D), 1, D, I);
                for (int i = 0; i < I; i++) g[i] = siluf(g[i]) * u[i];
                matmul_w(hh, g, wt_off_i(l->sh_d, (int64_t)j*D*I, I), 1, I, D);
                for (int d = 0; d < D; d++) os[d] += w[K+j] * hh[d];
            }
        }
        return;
    }
    float *bg = falloc((int64_t)2*B*I), *bu = bg + (int64_t)B*I;
    float *bh = falloc((int64_t)B*D);
    for (int base = 0; base < S; base += B) {
        int rows = S - base < B ? S - base : B;
        for (int j = 0; j < ns; j++) {
            matmul_w(bg, x + (int64_t)base*D,
                     wt_off_i(l->sh_g, (int64_t)j*I*D, D), rows, D, I);
            matmul_w(bu, x + (int64_t)base*D,
                     wt_off_i(l->sh_u, (int64_t)j*I*D, D), rows, D, I);
            for (int64_t q = 0; q < (int64_t)rows*I; q++) bg[q] = siluf(bg[q]) * bu[q];
            matmul_w(bh, bg, wt_off_i(l->sh_d, (int64_t)j*D*I, I), rows, I, D);
            for (int s = 0; s < rows; s++) {
                float *os = out + (int64_t)(base+s)*D;
                const float *w = wgt + (int64_t)(base+s)*(K+ns);
                const float *hs = bh + (int64_t)s*D;
                for (int d = 0; d < D; d++) os[d] += w[K+j] * hs[d];
            }
        }
    }
    free(bg); free(bh);
}

#include "coli_kv_plan.h"   /* the KV cache for the whole context at once (COLI_KV_PLAN) */
/* the positions the plan (coli_kv_plan.h) holds the KV caches at from the first request (0: grown as requests
 * ask, as before), set where the device's mirrors at the whole served context fit (ink2c_plan_bytes, ink2cc) */
static int g_ink_kv_plan_t;
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* ---- the routed-expert tier (vk_tier.c on Vulkan; on CUDA, cu_tier.c: XT) ------
 * With the tier on, one MoE layer runs per block of rows: the block's resident
 * experts go to the device as one batch (vkt_issue), the CPU computes the other
 * (row, rank) pairs into rows of their own -- the same cache rounds and kernels as
 * moe() -- and the shared experts into a buffer of their own while the batch runs.
 * Then every rank of every row joins `out` in rank order, the device's and the CPU's
 * alike, and the shared experts after them, as moe() adds them; so the order of the
 * sum never depends on which experts were resident. Every expert the CPU computed
 * passes its RAM bytes to the tier (vkt_note), which may promote it. */
#define INK_VK_ROWS 64
/* How the slots hold an expert: the container's packed int4 or int8 rows with f32
 * row scales (gate and up in one fused [2I, D] tensor: up starts I rows in), the
 * runtime-quantized int8 rows (int4 values when bits <= 4), or f32 at bits=0.
 * moe() reads down with gate/up's kernel, so the two share one kind. 0: none. */
static int ink_vk_fmt_of(const Model *m, VktFmt *f) {
    int D = m->c.hidden, I = m->c.moe_inter;
    if (m->gx) return 0;   /* GGUF experts: their blocks by layer (ink_vk_gguf_forms) */
    if (m->xg64) { *f = (VktFmt){VKT_SRC_I4U_PLANAR64, XF_BLOCK}; return 1; }   /* Inkling-2's int4 g64 container */
    if (m->xq) {
        int q4 = m->rb13 * 2 == D;
        if (q4 ? m->rb2 * 2 != I : m->rb2 != I) return 0;
        *f = (VktFmt){q4 ? VKT_SRC_I4U_PAIRS_ROW : VKT_SRC_I8_ROW, 0};
    } else if (m->quant_bits) *f = (VktFmt){m->quant_bits <= 4 ? VKT_SRC_I8_AS_I4_ROW : VKT_SRC_I8_ROW, 0};
    else *f = (VktFmt){VKT_SRC_F32, 0};
    return 1;
}
/* A GGUF's experts go to the device as the file has them (shaders/blockdec.glsl), each layer
 * its types (published files mix them): gu[l], dn[l] for every layer, a layer without experts
 * given the first sparse layer's; *best = the commonest pair's layer. 0 when gate and up
 * differ in type, a type has no device form, or there are more pairs than the tier holds. */
/* a GGUF block type's elements on the tier's device (0: no device form there) */
static int ink_tier_block_elems(int fmt) {
#ifdef COLI_CUDA
    if (xt_cuda()) return coli_cuda_block_elems(fmt);
#endif
#ifdef COLI_VULKAN
    return coli_vk_block_elems(fmt);
#else
    (void)fmt; return 0;
#endif
}
static int ink_vk_gguf_forms(const Model *m, VktFmt *gu, VktFmt *dn, int *best, int *forms) {
    const Cfg *c = &m->c;
    int first = -1, bestn = 0;
    *forms = 0; *best = -1;
    for (int l = 0; l < c->n_layers; l++) if (c->sparse[l]) {
        const int *t3 = m->gx_t + 3 * l;
        const int bg = ink_tier_block_elems(100 + t3[0]), bd = ink_tier_block_elems(100 + t3[2]);
        if (t3[0] != t3[1] || !bg || !bd || c->hidden % bg || c->moe_inter % bd) return 0;
        gu[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + t3[0]), 0};
        dn[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + t3[2]), 0};
        if (first < 0) first = l;
    }
    if (first < 0) return 0;
    for (int l = 0; l < c->n_layers; l++) if (!c->sparse[l]) { gu[l] = gu[first]; dn[l] = dn[first]; }
    for (int l = 0; l < c->n_layers; l++) if (c->sparse[l]) {
        int n = 0, seen = 0;
        for (int j = 0; j < c->n_layers; j++) if (c->sparse[j] && gu[j].kind == gu[l].kind && dn[j].kind == dn[l].kind) {
            n++;
            if (j < l) seen = 1;
        }
        *forms += !seen;
        if (n > bestn) { bestn = n; *best = l; }
    }
    return *forms <= VKT_FORMS - 1;
}
/* 1 when the slots hold a GGUF layer's experts interleaved (the tier reads the file's rows). */
static int ink_gx_ilv(const Model *m, int layer) {
    for (int k = 0; m->gx && k < 3; k++) if (m->gx_h[3 * layer + k] != m->gx_t[3 * layer + k]) return 1;
    return 0;
}
/* The expert's bytes as the tier reads them. A GGUF expert held interleaved goes back to the
 * file's rows in e->vk_rows, kept until ink_vk_drop_rows (the tier's release, or right after a
 * note). */
static VktExpertSrc ink_vk_slot_src(const Model *m, int layer, Slot *e) {
    int64_t D = m->c.hidden, I = m->c.moe_inter;
    if (m->gx) {
        const int *t3 = m->gx_t + 3 * layer, *h3 = m->gx_h + 3 * layer;
        const int64_t gb = I * gq_row_bytes(t3[0], D), ub = I * gq_row_bytes(t3[1], D), db = D * gq_row_bytes(t3[2], I);
        const uint8_t *src[3] = { e->p13, e->p13 + I * gq_row_bytes(h3[0], D), e->p2 };
        if (!ink_gx_ilv(m, layer)) return (VktExpertSrc){src[0], src[1], src[2], NULL, NULL, NULL};
        if (!e->vk_rows && !(e->vk_rows = malloc((size_t)(gb + ub + db)))) { fprintf(stderr, "OOM GGUF expert for the Vulkan tier\n"); exit(1); }
        uint8_t *dst[3] = { e->vk_rows, e->vk_rows + gb, e->vk_rows + gb + ub };
        const int64_t bytes[3] = { gb, ub, db }, rows[3] = { I, I, D }, cols[3] = { D, D, I };
        for (int k = 0; k < 3; k++) {
            if (h3[k] != t3[k]) gq_r16_unpack(h3[k], dst[k], src[k], (int)rows[k], (int)cols[k]);
            else memcpy(dst[k], src[k], (size_t)bytes[k]);
        }
        return (VktExpertSrc){dst[0], dst[1], dst[2], NULL, NULL, NULL};
    }
    if (m->xq) return (VktExpertSrc){e->p13, e->p13 + I * m->rb13, e->p2, e->s13,
                                     e->s13 + (m->xg64 ? I * (D / XF_BLOCK) : I), e->s2};   /* up's scales after gate's */
    if (m->quant_bits) return (VktExpertSrc){e->q13, e->q13 + I * D, e->q2, e->s13, e->s13 + I, e->s2};
    return (VktExpertSrc){e->f13, e->f13 + I * D, e->f2, NULL, NULL, NULL};
}
static void ink_vk_drop_rows(Slot *e) { free(e->vk_rows); e->vk_rows = NULL; }
/* Is the expert in this layer's RAM cache now (the tier's balance asks)? */
static int ink_vk_in_ram(void *ctx, int layer, int e) {
    Slot *s = slot_indexed((Model *)ctx, layer, e);
    return s && s->filled;
}
/* The tier's host pool took `bytes` of the RAM the expert cache was sized from (vk_tier.h,
 * ram_given): fewer slots a layer, top-k at least (COLI_VK_TIER_HOST_GB sizes the pool
 * instead, and the cache keeps its size). */
static size_t g_ink_vk_slot_bytes;
static void ink_vk_ram_given(void *ctx, size_t bytes) {
    Model *m = ctx;
    const Cfg *c = &m->c;
    int L = 0, was = 0, now = 0;
    for (int i = 0; m->cache && i < c->n_layers; i++) L += m->cache[i].slots != NULL;
    if (L < 1 || !g_ink_vk_slot_bytes) return;
    const size_t per = g_ink_vk_slot_bytes * (size_t)L;
    const int cut = (int)((bytes + per - 1) / per);
    for (int i = 0; i < c->n_layers; i++) {
        LCache *lc = &m->cache[i];
        if (!lc->slots) continue;
        int cap = lc->cap - cut;
        if (cap < c->topk) cap = c->topk;
        if (cap < lc->n) cap = lc->n;   /* slots filled already stay */
        if (cap > lc->cap) cap = lc->cap;
        was = lc->cap; now = cap; lc->cap = cap;
    }
    fprintf(stderr, "%s inkling: the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: %d slots a layer, not %d\n",
            XT_TAG, bytes / 1073741824.0, now, was);
    /* The history's pins came first (pins_load, half the cache it found): a layer whose
     * smaller cache they would fill whole has no slot left to evict ("entirely pinned"). Its
     * coldest pins (pins_load takes the hottest first, into the first slots) go back to the
     * LRU until top-k slots of every layer can be evicted. */
    int keep = now - c->topk, unpinned = 0;
    if (keep < 0) keep = 0;
    if (m->npin > keep) {
        for (int i = 0; i < c->n_layers; i++) {
            LCache *lc = &m->cache[i];
            int np = 0;
            for (int j = 0; lc->slots && j < lc->n; j++) np += lc->slots[j].pinned;
            for (int j = lc->n - 1; lc->slots && j >= 0 && np > keep; j--)
                if (lc->slots[j].pinned) { lc->slots[j].pinned = 0; np--; unpinned++; }
        }
        fprintf(stderr, "%s inkling: %d pins a layer, not %d, so that a layer's %d slots keep %d to evict (%d unpinned)\n",
                XT_TAG, keep, m->npin, now, c->topk, unpinned);
        m->npin = keep;
    }
}
#ifdef COLI_VULKAN
/* Bytes the dense matrices marked for the device will take there (the budget leaves
 * them room), from the geometry: int8 1 byte, int4-g64 0.5625, f32 4, bf16 2. */
static size_t inkc_fit_later(const Model *m);   /* inkling_chain.h */
static size_t ink2c_plan_bytes(const Model *m);   /* inkling2_chain.h */
static size_t ink_vk_dense_bytes_mats(const Model *m);
/* plus Inkling-2's chain's own buffers when it is planned (g_ink2c_want) */
static size_t ink_vk_dense_bytes(const Model *m) {
    return ink_vk_dense_bytes_mats(m) + (g_ink2c_want ? ink2c_plan_bytes(m) : 0);
}
static size_t ink_vk_dense_bytes_mats(const Model *m) {
    const Cfg *c = &m->c;
    double b = 0;
    if (g_inkc_fit.L && vkc_fit_partial(&g_inkc_fit))   /* a partial chain: its layers placed already */
        return inkc_fit_later(m);
    if (g_inkc_fit.L && ink_is_gguf(m))   /* a GGUF's whole chain, placed already: its layers' buffers and the head to come */
        return inkc_fit_later(m) + (g_inkc_fit.tail ? g_inkc_fit.tail_b : 0);
    if (g_ink_dho) return 0;   /* placed already (ink_dho_place): the free memory the tier reads counts them */
    /* a GGUF's blocks: Inkling-2's chain takes them up itself (inkc_tensor), their bytes */
    #define INK_VKB(w, n) do { const Wt *w_ = (w); int f_ = w_->vk ? ink_vk_fmt(w_) : 0; \
        if (!f_ && w_->gq && c->v2 && g_ink2c_want) b += (double)w_->qn; \
        else b += (double)(n) * (f_ == 1 ? 1.0 : f_ == 4 ? 0.5625 : f_ == 10 ? 4.0 : f_ == 11 ? 2.0 : 0.0); } while (0)
    INK_VKB(&m->lm_head, (double)c->vocab * c->hidden);
    for (int i = 0; i < c->n_layers; i++) {
        const Layer *l = &m->L[i];
        double D = c->hidden, q = (double)L_HEADS(c, i) * L_HD(c, i), kv = (double)L_KV(c, i) * L_HD(c, i);
        INK_VKB(&l->q, D * q); INK_VKB(&l->k, D * kv); INK_VKB(&l->v, D * kv);
        INK_VKB(&l->r, D * L_HEADS(c, i) * c->d_rel); INK_VKB(&l->o, q * D); INK_VKB(&l->ag, D * q);
        INK_VKB(&l->dg, D * c->dense_inter); INK_VKB(&l->du, D * c->dense_inter); INK_VKB(&l->dd, D * c->dense_inter);
        double sh = (double)c->n_shared * c->moe_inter * D;
        INK_VKB(&l->sh_g, sh); INK_VKB(&l->sh_u, sh); INK_VKB(&l->sh_d, sh);
    }
    #undef INK_VKB
    return (size_t)b;
}
#endif
/* A slot of its own for the warm start's reads (slot_fill's buffers), and its free. */
static int ink_vk_tmp_slot(const Model *m, Slot *s, int eid) {
    int64_t D = m->c.hidden, I = m->c.moe_inter;
    memset(s, 0, sizeof *s);
    s->eid = eid;
    if (m->xq) { s->p13 = malloc((size_t)(m->rb13 * 2 * I)); s->p2 = malloc((size_t)(m->rb2 * D)); }
    else if (m->quant_bits) { s->q13 = malloc((size_t)(2 * I * D)); s->q2 = malloc((size_t)(D * I)); }
    else { s->f13 = malloc((size_t)(2 * I * D) * sizeof(float)); s->f2 = malloc((size_t)(D * I) * sizeof(float)); }
    s->s13 = malloc((size_t)(m->xq ? m->ns13 + m->ns2 : 2 * I + D) * sizeof(float));
    if (s->s13) s->s2 = s->s13 + (m->xq ? m->ns13 : 2 * I);
    return s->s13 && (m->xq ? s->p13 && s->p2 : m->quant_bits ? s->q13 && s->q2 : s->f13 && s->f2);
}
static void ink_vk_tmp_free(Slot *s) {
    free(s->p13); free(s->p2); free(s->q13); free(s->q2); free(s->f13); free(s->f2); free(s->s13); free(s->vk_rows);
}
/* COLI_VULKAN=1: describe the experts to the tier, after the weights and the history
 * (pins_load reads it in the generate and serve modes; the oracle reads none), and
 * warm it from that history: the hottest experts first, read from disk in parallel. */
static int  ink_vk_load(void *ctx, int layer, int e, VktExpertSrc *src, void **h);
static void ink_vk_unhold(void *ctx, void *h);
static int  ink_vk_load_batch(void *ctx, int layer, const int *e, int n, VktExpertSrc *srcs, void **h);
/* The KV a serve allocates once it runs (every slot at the whole context; kv_alloc's
 * rows), which the tier's host pool must leave in RAM. */
static int ink_ctx_max(void);
static int ink_slot_ctx(int k);
static size_t ink_kv_later(const Model *m) {
#ifdef COLI_CUDA
    if (g_ink2cc_q8) return 0;   /* device-canonical Q8 KV in CUDA mux chain */
#endif
    const Cfg *c = &m->c;
    size_t b = 0;
    for (int k = 0; k < (g_ink_mux_slots > 1 ? g_ink_mux_slots : 1); k++) {
        int t = ink_slot_ctx(k);
        if (t > 65536 && g_ink_mux_slots <= 1) t = 65536;   /* one slot's K/V grows with the prompt (kv_alloc): 64k planned up front at most */
        t += 8;
        for (int i = 0; i < c->n_state; i++)   /* the loop's later passes keep their own (Inkling-2-Mini) */
            b += 2 * (size_t)L_KV(c, i) * (size_t)kv_ring_rows(c, i, t) * (size_t)L_HD(c, i) * sizeof(float);
    }
    return b;
}
static size_t ink_ps_plan(void);   /* the prefix store's budget (prefix_store.h), planned with the RAM */
/* The warm start on the tier XT names: the hottest experts of the history first (vkt_plan),
 * read from disk in parallel, each handed over and released. */
static void ink_tier_warm(Model *m, const char *engine) {
    const Cfg *c = &m->c;
    int all = c->n_layers * c->n_experts;
    int *pl = malloc((size_t)all * sizeof(int)), *pe = malloc((size_t)all * sizeof(int));
    const char *warm = getenv("COLI_VK_TIER_WARM");   /* 0: no warm start, the tier fills as experts pass by */
    int n = pl && pe && !(warm && *warm == '0') ? XT(plan)(pl, pe, all) : 0;
    if (n > 0) {
        double t0 = now_s();
        /* Cap concurrent warm-start disk reads (COLI_VK_TIER_WARM_THREADS, default 4) and, opt-in, their
         * byte rate (COLI_VK_TIER_WARM_MBPS) so loading gigabytes of experts off a chipset-attached NVMe
         * does not saturate the lanes it shares with other devices. */
        int wth = ink_warm_threads();
        int mbps = ink_warm_mbps();
        /* When warming every sparse expert of the model, sort by (layer, eid) so reads
         * sweep sequentially file-by-file instead of seeking randomly across 24 shards. */
        int all_sparse = 0;
        for (int l = 0; l < c->n_layers; l++) if (c->sparse[l]) all_sparse += c->n_experts;
        if (all_sparse > 0 && n >= all_sparse) {
            uint64_t *ord = malloc((size_t)n * sizeof(uint64_t));
            if (ord) {
                for (int i = 0; i < n; i++)
                    ord[i] = ((uint64_t)(uint32_t)pl[i] << 32) | (uint32_t)pe[i];
                qsort(ord, (size_t)n, sizeof(uint64_t), ink_u64_cmp);
                for (int i = 0; i < n; i++) {
                    pl[i] = (int)(ord[i] >> 32);
                    pe[i] = (int)(ord[i] & 0xFFFFFFFFu);
                }
                free(ord);
            }
        }
        if (mbps > 0)
            fprintf(stderr, "%s tier %s: warm start pacing %d experts (%d thread%s, %d MB/s cap%s)...\n",
                    XT_TAG, engine, n, wth, wth == 1 ? "" : "s", mbps,
                    (all_sparse > 0 && n >= all_sparse) ? ", sequential" : "");
        ink_pace_begin();
        if (wth <= 1) {
            for (int i = 0; i < n; i++) {
                Slot tmp;
                if (ink_vk_tmp_slot(m, &tmp, pe[i])) {
                    slot_fill(m, pl[i], &tmp);
                    VktExpertSrc src = ink_vk_slot_src(m, pl[i], &tmp);
                    XT(put)(pl[i], pe[i], &src);
                } else XT(put)(pl[i], pe[i], NULL);   /* no memory: the planned slot is released */
                ink_vk_tmp_free(&tmp);
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 4) num_threads(wth)
            for (int i = 0; i < n; i++) {
                Slot tmp;
                if (ink_vk_tmp_slot(m, &tmp, pe[i])) {
                    slot_fill(m, pl[i], &tmp);
                    VktExpertSrc src = ink_vk_slot_src(m, pl[i], &tmp);
                    XT(put)(pl[i], pe[i], &src);
                } else XT(put)(pl[i], pe[i], NULL);   /* no memory: the planned slot is released */
                ink_vk_tmp_free(&tmp);
            }
        }
        ink_pace_end();
        XT(put_done)();
        XT(warm_report)(engine, n, now_s() - t0);
    }
    free(pl); free(pe);
    /* Inkling-2: the history pinned its hottest experts in RAM (pins_load) and the warm start
     * put the same ones on the device or in its host pool. A pinned copy of an expert the tier
     * holds goes back to the LRU, the first the cache gives up (XT(ram_first)), so that RAM
     * holds other experts: Inkling-2-Small int4 g64 on a 24 GB card and 62 GB of RAM held
     * 26 a layer twice. Inkling keeps its pins as before. */
    if (!c->v2) return;
    int unp = 0, most = 0;
    for (int i = 0; i < c->n_layers; i++) {
        LCache *lc = &m->cache[i];
        int np = 0;
        for (int j = 0; lc->slots && j < lc->n; j++) {
            Slot *s = &lc->slots[j];
            if (s->pinned && s->eid >= 0 && XT(resident)(i, s->eid)) { s->pinned = 0; unp++; }
            np += s->pinned;
        }
        if (np > most) most = np;
    }
    if (unp) {
        fprintf(stderr, "%s inkling: %d pinned experts the tier holds went back to the RAM cache's LRU (%d pins a layer at most now)\n",
                XT_TAG, unp, most);
        m->npin = most;
    }
}
/* Inkling-2 keeps the tier's host pool off unless asked (COLI_VK_TIER_HOST=1 or _GB): the pool
 * is sized from the RAM the expert cache was sized from, and on Inkling-2-Small int4 g64 (62 GB
 * of RAM, a 24 GB card, 64 tokens a prompt) the RAM cache it shrank lost more than the device
 * gained: CUDA 1.27-1.29 tok/s with it, 1.60-1.61 without; Vulkan 1.33-1.41 and 1.26-1.63. */
static void ink2_host_pool_default(const Cfg *c) {
    if (!c->v2 || getenv("COLI_VK_TIER_HOST") || getenv("COLI_VK_TIER_HOST_GB")) return;
    setenv("COLI_VK_TIER_HOST", "0", 1);
    fprintf(stderr, "%s tier inkling: Inkling-2 keeps the host pool off, the RAM to the expert cache "
                    "(COLI_VK_TIER_HOST=1 turns it on)\n", XT_TAG);
}
#ifdef COLI_VULKAN
static void ink_vk_tier_start(Model *m) {
    Cfg *c = &m->c;
    if (!g_vk_ready) return;
#ifdef COLI_CUDA
    if (g_cuda) {
        if (vkt_wanted()) fprintf(stderr, "[VK] tier inkling: the CUDA backend is on and wins; the Vulkan tier stays off\n");
        return;
    }
#endif
#ifdef COLI_METAL
    if (g_metal) {
        if (vkt_wanted()) fprintf(stderr, "[VK] tier inkling: the Metal expert path is on and wins; the Vulkan tier stays off\n");
        return;
    }
#endif
    VktFmt f, fd, *lgu = NULL, *ldn = NULL;   /* fd: down's, as f unless a GGUF's */
    int gguf_ok = 0;
    if (g_vk_tier_try && m->gx) {
        int best, forms;
        lgu = malloc((size_t)c->n_layers * sizeof *lgu); ldn = malloc((size_t)c->n_layers * sizeof *ldn);
        gguf_ok = lgu && ldn && ink_vk_gguf_forms(m, lgu, ldn, &best, &forms);
        /* Inkling-2's NVFP4 layers: ink_vk_moe folds an expert's gate/up scale into the row it
         * hands the device, which needs gate's and up's to be one number (the checkpoint's w13
         * has one amax an expert: unsloth's files keep it twice) */
        int split = -1;
        for (int l = 0; gguf_ok && split < 0 && l < c->n_layers; l++)
            for (int e = 0; m->L[l].xgsc && e < c->n_experts; e++)
                if (m->L[l].xgsc[e] != m->L[l].xusc[e]) { split = l; break; }
        if (split >= 0) {
            fprintf(stderr, "[VK] tier inkling: layer %d's experts have gate and up scales of their own; the experts stay on the CPU\n", split);
            gguf_ok = 0; free(lgu); free(ldn); lgu = ldn = NULL;
        } else if (gguf_ok) {
            f = lgu[best]; fd = ldn[best];
            int bestn = 0;
            for (int l = 0; l < c->n_layers; l++) bestn += c->sparse[l] && lgu[l].kind == lgu[best].kind && ldn[l].kind == ldn[best].kind;
            int nsp = 0;
            for (int l = 0; l < c->n_layers; l++) nsp += c->sparse[l];
            fprintf(stderr, "[VK] tier inkling: the GGUF experts' blocks go to the device as the file has them (%s gate/up, %s down",
                    gq_type_name(m->gx_t[3 * best]), gq_type_name(m->gx_t[3 * best + 2]));
            if (forms > 1) fprintf(stderr, " on %d of %d layers, the others their own types", bestn, nsp);
            fprintf(stderr, ")\n");
            if (forms == 1) { free(lgu); free(ldn); lgu = ldn = NULL; }
        } else {
            free(lgu); free(ldn); lgu = ldn = NULL;
            fprintf(stderr, "[VK] tier inkling: the GGUF's experts have a type without a device form, gate and up of two types, "
                            "or more types than the tier holds; the experts stay on the CPU\n");
        }
    }
    if (g_vk_tier_try && !m->gx && !ink_vk_fmt_of(m, &f))
        fprintf(stderr, "[VK] tier inkling: container rows of %lld/%lld bytes are no expert format the tier reads; the experts stay on the CPU\n",
                (long long)m->rb13, (long long)m->rb2);
    else if (g_vk_tier_try && (!m->gx || gguf_ok)) {
        int nsp = 0;
        for (int i = 0; i < c->n_layers; i++) nsp += c->sparse[i];
        int64_t D = c->hidden, I = c->moe_inter;
        int64_t slotb = m->xq ? m->rb13*2*I + m->rb2*D + (m->ns13+m->ns2)*4
                      : m->quant_bits ? 3*I*D + (2*I+D)*4 : 3*I*D*4;
        if (!m->gx) fd = f;
        g_ink_vk_slot_bytes = (size_t)slotb;
        ink2_host_pool_default(c);
        if (g_ink2c_want)
            fprintf(stderr, "[VK] inkling2 chain: %.2f GiB left beside the tier (the dense matrices %.2f, the chain's own "
                            "buffers %.2f: K/V mirrors of %d state layers at %d tokens, CTX_MAX)\n",
                    ink_vk_dense_bytes(m) / 1073741824.0, ink_vk_dense_bytes_mats(m) / 1073741824.0,
                    ink2c_plan_bytes(m) / 1073741824.0, c->n_state, ink_ctx_max());
        VktConfig vc = {.engine = "inkling", .layers = c->n_layers, .experts = c->n_experts,
                        .hidden = c->hidden, .inter = c->moe_inter, .topk = c->topk,
                        .gate_up = f, .down = fd, .layer_gate_up = lgu, .layer_down = ldn,
                        /* Inkling-2: softcap(g, a) * sigmoid(g) * softcap(u, b), ink_glu's */
                        .act = c->v2 ? VKT_ACT_SITU : VKT_ACT_SWIGLU, .act_a = c->gate_cap, .act_b = c->up_cap,
                        .max_rows = INK_VK_ROWS * c->topk,
                        .ram_reserve = (size_t)slotb * (size_t)m->cache[0].cap * (size_t)nsp,
                        .ram_floor = (size_t)slotb * (size_t)c->topk * (size_t)nsp, .ram_given = ink_vk_ram_given,
                        .ram_later = ink_kv_later(m) + ink_ps_plan(),
                        .dense_bytes = ink_vk_dense_bytes(m),
                        .in_ram = ink_vk_in_ram, .ram_ctx = m,
                        .load = ink_vk_load, .release = ink_vk_unhold, .load_ctx = m, .load_batch = ink_vk_load_batch};
        atexit(coli_vk_shutdown);   /* before vkt_init, which makes the expert batch's pipelines and can still refuse (no room): the device goes at exit either way, after the tier's teardown */
        const int tier_on = vkt_init(&vc, m->eusage);
        free(lgu); free(ldn);   /* read during vkt_init only */
        if (tier_on) {
            atexit(vkt_shutdown);
            ink_tier_warm(m, "inkling");
        }
    }
    if (!vkt_ready() && !coli_vk_dense() && coli_vk_dense_decide("inkling", 0, 1)) {   /* no tier after all */
        g_vk_tier_try = 0;
        /* a partial chain's layers are up already (the chain's copies): the rest stays on the CPU */
        if (!vkc_fit_partial(&g_inkc_fit)) ink_vk_mark_dense(m, 0, c->n_layers, 1);
    }
    g_vk_tier_try = vkt_ready();
}
#endif
#ifdef COLI_CUDA
/* Inkling-2 on the CUDA build: the routed experts in the tier on the CUDA device (cu_tier.h,
 * vk_tier.c's logic: resident from the history, admitted as the CPU computes them, a host
 * pool of system RAM the device reads), beside the bf16 dense matrices the backend already
 * holds there (load_w), whose memory the budget it reads leaves them. Inkling keeps the
 * backend alone, as before: its experts on the CPU. */
static size_t ink2cc_plan_bytes(const Model *m);   /* inkling2_cuchain.h */
static int ink2cc_wanted(const Cfg *c);             /* inkling2_cuchain.h */
static int ink2cc_q8_ok(void);                      /* inkling2_cuchain.h */
static ColiCudaTensor *ink2cc_mat(Wt *w, int I, int O);   /* inkling2_cuchain.h */
static void ink2cc_sync_host(Model *m);             /* inkling2_cuchain.h */
static void ink2cc_prewarm(Model *m);               /* inkling2_cuchain.h */
/* Inkling-2 from a GGUF on the CUDA build: the attention's block-format matrices and the head on
 * the device as the file has them (cuda_bd.cuh; matmul_w reads W.cut), before the tier measures
 * what memory is left. The backend's bf16 path (load_w) takes none of them. */
static void ink2_cuda_gguf_dense(Model *m) {
    Cfg *c = &m->c;
    int dev = g_ink_cuda_dev, n = 0, up = 0;
    double bytes = 0;
    if (!coli_cuda_init(&dev, 1)) return;
    for (int i = 0; i <= c->n_layers; i++) {
        Layer *l = i < c->n_layers ? &m->L[i] : NULL;
        const int D = c->hidden, H = l ? L_HEADS(c, i) : 0, hd = l ? L_HD(c, i) : 0, kvo = l ? L_KV(c, i) * hd : 0;
        Wt *w6[6] = {NULL};
        int I6[6] = {0}, O6[6] = {0}, k = 0;
        if (l) {
            w6[0] = &l->q; I6[0] = D;      O6[0] = H * hd;
            w6[1] = &l->k; I6[1] = D;      O6[1] = kvo;
            w6[2] = &l->v; I6[2] = D;      O6[2] = kvo;
            w6[3] = &l->r; I6[3] = D;      O6[3] = H * c->d_rel;
            w6[4] = &l->o; I6[4] = H * hd; O6[4] = D;
            w6[5] = &l->ag; I6[5] = D;     O6[5] = H * hd;
            k = 6;
        } else { w6[0] = &m->lm_head; I6[0] = D; O6[0] = c->unpad_vocab; k = 1; }
        for (int j = 0; j < k; j++) {
            Wt *w = w6[j];
            if (!w->gq || w->cut) continue;
            n++;
            if (ink2cc_mat(w, I6[j], O6[j])) { up++; bytes += (double)w->qn; }
        }
    }
    if (n) fprintf(stderr, "[CUDA] inkling2: %d of the GGUF's %d dense matrices on the device as the file has them (%.2f GB)%s\n",
                   up, n, bytes / 1e9, up < n ? "; the others on the CPU" : "");
}
static void ink_cu_tier_start(Model *m) {
    Cfg *c = &m->c;
    if (c->v2 && g_cuda && !XT(ready)()) ink2_cuda_gguf_dense(m);
    /* Inkling-2's CUDA chain (COLI_CUDA_CHAIN=1 or 2, inkling2_cuchain.h; unset, on for Inkling-2-Mini,
     * whose experts it runs in the frame, and off for the others: there it measured no faster than the
     * matrices a call at a time) planned here, before the tier sizes itself: the tier leaves its
     * buffers and K/V mirrors */
    g_ink2cc_want = c->v2 && g_cuda && !XT(ready)() && ink2cc_wanted(c);   /* KV_SLOTS > 1: Q8 slots, or places (ink2cc_mux_init) */
    g_ink2cc_q8 = g_ink2cc_want && ink2cc_q8_ok();   /* the K/V the card's alone: none planned on the host */
    if (!c->v2 || !g_cuda || XT(ready)() || !cut_wanted()) return;   /* cut_wanted: COLI_VK_TIER=0 keeps it off */
    int dev = getenv("GPU_DEV") ? atoi(getenv("GPU_DEV")) : 0;
    if (!coli_cuda_init(&dev, 1)) { fprintf(stderr, "[CUDA] tier inkling: device %d unavailable; the experts stay on the CPU\n", dev); return; }
    xt_use_cuda(1);
    VktFmt f = {VKT_SRC_NONE, 0}, fd, *lgu = NULL, *ldn = NULL;
    int ok;
    if (m->gx) {
        int best, forms, split = -1;
        lgu = malloc((size_t)c->n_layers * sizeof *lgu); ldn = malloc((size_t)c->n_layers * sizeof *ldn);
        ok = lgu && ldn && ink_vk_gguf_forms(m, lgu, ldn, &best, &forms);
        for (int l = 0; ok && split < 0 && l < c->n_layers; l++)   /* ink_vk_moe's folded scales */
            for (int e = 0; m->L[l].xgsc && e < c->n_experts; e++)
                if (m->L[l].xgsc[e] != m->L[l].xusc[e]) { split = l; break; }
        if (ok && split < 0) {
            f = lgu[best]; fd = ldn[best];
            fprintf(stderr, "[CUDA] tier inkling: the GGUF experts' blocks go to the device as the file has them (%s gate/up, %s down%s)\n",
                    gq_type_name(m->gx_t[3 * best]), gq_type_name(m->gx_t[3 * best + 2]), forms > 1 ? ", some layers their own types" : "");
            if (forms == 1) { free(lgu); free(ldn); lgu = ldn = NULL; }
        } else {
            fprintf(stderr, "[CUDA] tier inkling: the GGUF's experts: %s; the experts stay on the CPU\n",
                    split >= 0 ? "gate and up with scales of their own" : "a type without a device form, or more types than the tier holds");
            free(lgu); free(ldn); xt_use_cuda(0); return;
        }
    } else if (!ink_vk_fmt_of(m, &f)) {
        fprintf(stderr, "[CUDA] tier inkling: no expert format the tier reads; the experts stay on the CPU\n");
        xt_use_cuda(0); return;
    } else fd = f;
    int nsp = 0;
    for (int i = 0; i < c->n_layers; i++) nsp += c->sparse[i];
    int64_t D = c->hidden, I = c->moe_inter;
    int64_t slotb = m->xq ? m->rb13*2*I + m->rb2*D + (m->ns13+m->ns2)*4
                  : m->quant_bits ? 3*I*D + (2*I+D)*4 : 3*I*D*4;
    g_ink_vk_slot_bytes = (size_t)slotb;
    ink2_host_pool_default(c);
    VktConfig vc = {.engine = "inkling", .layers = c->n_layers, .experts = c->n_experts,
                    .hidden = c->hidden, .inter = c->moe_inter, .topk = c->topk,
                    .gate_up = f, .down = fd, .layer_gate_up = lgu, .layer_down = ldn,
                    .act = VKT_ACT_SITU, .act_a = c->gate_cap, .act_b = c->up_cap,
                    .max_rows = INK_VK_ROWS * c->topk,
                    .ram_reserve = (size_t)slotb * (size_t)m->cache[0].cap * (size_t)nsp,
                    .ram_floor = (size_t)slotb * (size_t)c->topk * (size_t)nsp, .ram_given = ink_vk_ram_given,
                    .ram_later = ink_kv_later(m) + ink_ps_plan(),
                    /* the backend's bf16 matrices are up already (the free memory counts them); the chain's own
                     * buffers are not yet */
                    .dense_bytes = g_ink2cc_want ? ink2cc_plan_bytes(m) : 0,
                    .in_ram = ink_vk_in_ram, .ram_ctx = m,
                    .load = ink_vk_load, .release = ink_vk_unhold, .load_ctx = m, .load_batch = ink_vk_load_batch};
    const int tier_on = cut_init(&vc, m->eusage);
    free(lgu); free(ldn);   /* read during the start only */
    if (!tier_on) { xt_use_cuda(0); return; }
    atexit(cut_shutdown);
    ink_tier_warm(m, "inkling");
}
#endif
/* The tier's streaming (a big prompt chunk's cold experts on the device): an expert's
 * bytes through the layer cache as moe()'s rounds get them; a group at once, filled in
 * parallel, up to the cache's capacity (a slot stays the expert's until the next
 * acquire). Hits and misses count as the CPU path counts them. */
static Slot *ink_vk_get(Model *m, int layer, int e, Slot **fill, int *nfill) {
    Slot *s = slot_find(m, layer, e);
    if (s) m->hits++;
    else { m->miss++; s = slot_acquire(m, layer, e); fill[(*nfill)++] = s; }
    return s;
}
static int ink_vk_load_batch(void *ctx, int layer, const int *e, int n, VktExpertSrc *srcs, void **h) {
    Model *m = ctx;
    int cap = m->cache[layer].cap;
    if (n > cap) n = cap;
    if (n < 1 || n > 64) return 0;
    Slot *use[64], *fill[64]; int nfill = 0;
    for (int i = 0; i < n; i++) use[i] = ink_vk_get(m, layer, e[i], fill, &nfill);
    if (nfill) {
        double tf = now_s();
        ink_fill_slots(m, layer, NULL, fill, nfill);
        m->t_fill += now_s() - tf;
    }
    for (int i = 0; i < n; i++) {
        if (use[i]->eid != e[i]) return i;   /* the cache served another: the rest one by one */
        srcs[i] = ink_vk_slot_src(m, layer, use[i]); h[i] = use[i];
    }
    return n;
}
static int ink_vk_load(void *ctx, int layer, int e, VktExpertSrc *src, void **h) {
    Model *m = ctx;
    Slot *fill[1]; int nfill = 0;
    Slot *s = ink_vk_get(m, layer, e, fill, &nfill);
    if (nfill) { double tf = now_s(); slot_fill(m, layer, s); m->t_fill += now_s() - tf; }
    if (s->eid != e) return 0;
    *src = ink_vk_slot_src(m, layer, s); *h = s;
    return 1;
}
static void ink_vk_unhold(void *ctx, void *h) { (void)ctx; ink_vk_drop_rows((Slot *)h); }
static void ink_vk_tier_report(const Model *m, const char *scope) {
    XT(report)(scope, m->hits, m->miss);   /* nothing when the tier never started */
}
#endif
#if defined(COLI_VULKAN) || defined(COLI_CUDA) || defined(COLI_CACHE_INDEX_TEST)
/* The CPU's pairs of a block (want[i] set) into ctb[i]: moe()'s rounds of at most
 * `cap - npin` pairs -- acquire, fill in parallel, check, compute -- with its kernels. The
 * pairs' history and HITS were counted by the caller. */
static void ink_vk_cpu_pairs(Model *m, int layer, const float *x, int n, const int *ib,
                             const uint8_t *want, float *ctb, float *g) {
    Cfg *c = &m->c;
    int D = c->hidden, K = c->topk, I = c->moe_inter;
    float *u = g + I;
    int cap = m->cache[layer].cap; if (cap < 1) cap = 1;
    int round_cap = slot_round_cap(m, layer);
    int q4 = m->xq && m->rb13*2 == D;
    Slot **use = malloc((size_t)cap * sizeof(Slot *)), **fill = malloc((size_t)cap * sizeof(Slot *));
    int *pi = malloc((size_t)cap * sizeof(int));
    uint8_t *fresh = malloc((size_t)cap);
    if (!use || !fill || !pi || !fresh) { fprintf(stderr, "OOM ink_vk_cpu_pairs\n"); exit(1); }
    for (int i = 0; i < n; ) {
        int nr = 0, nfill = 0;
        for (; i < n && nr < round_cap; i++) {
            if (!want[i] || ib[i] < 0) continue;
            Slot *e = slot_find(m, layer, ib[i]);
            if (e) m->hits++;
            else { m->miss++; e = slot_acquire(m, layer, ib[i]); fill[nfill++] = e; }
            /* a slot this round acquired for an earlier pair is not filled yet either: an expert
             * two rows of a prompt chunk route to is read once and waits for its read both times */
            fresh[nr] = !e->filled;
            use[nr] = e; pi[nr] = i; nr++;
        }
        /* int4 g64: the reads on a thread of their own while the hits compute (ink_fill_begin) */
        int nready = 0;
        for (int r = 0; r < nr; r++) nready += !fresh[r];
        InkFillJob fj;
        const int async = ink_fill_begin(&fj, m, layer, fill, nfill, nready);
        for (int r = 0; r < nr; r++) {
            if (use[r]->eid != ib[pi[r]]) {
                fprintf(stderr, "layer %d: cache served expert %d for requested expert %d\n",
                        layer, use[r]->eid, ib[pi[r]]);
                exit(1);
            }
        }
        if (async) {   /* each pair's output has a row of its own: the order does not matter */
            for (int pass = 0; pass < 2; pass++) {
                if (pass) ink_fill_end(&fj);
                for (int r = 0; r < nr; r++)
                    if (fresh[r] == pass)
                        ink_xg64_expert(m, use[r], x + (int64_t)(pi[r] / K) * D, g, ctb + (int64_t)pi[r] * D);
            }
        }
        for (int r = 0; r < nr; r++) {
            Slot *e = use[r];
            const float *xs = x + (int64_t)(pi[r] / K) * D;
            float *hh = ctb + (int64_t)pi[r] * D;
            if (async) { /* computed above */ }
            else if (m->gx) ink_gx_expert(m, layer, e, xs, g, hh);
            else if (m->xg64) ink_xg64_expert(m, e, xs, g, hh);
            else if (m->xq) {
                if (q4) {
                    matmul_q4(g, xs, e->p13, e->s13, D, 2*I);   /* gate rows then up rows */
                    ink_glu(&m->c, g, u, I);
                    matmul_q4(hh, g, e->p2, e->s2, I, D);
                } else {
                    matmul_q(g, xs, (int8_t*)e->p13, e->s13, D, 2*I);
                    ink_glu(&m->c, g, u, I);
                    matmul_q(hh, g, (int8_t*)e->p2, e->s2, I, D);
                }
            } else if (m->quant_bits) {
                matmul_q(g, xs, e->q13, e->s13, D, 2*I);
                ink_glu(&m->c, g, u, I);
                matmul_q(hh, g, e->q2, e->s2, I, D);
            } else {
                matmul(g, xs, e->f13, 1, D, 2*I);
                ink_glu(&m->c, g, u, I);
                matmul(hh, g, e->f2, 1, I, D);
            }
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
            if (ink_gx_ilv(m, layer) && !XT(wants)(layer, e->eid)) continue;   /* converted only for the tier to take */
            VktExpertSrc vs = ink_vk_slot_src(m, layer, e);
            XT(note)(layer, e->eid, &vs);
            ink_vk_drop_rows(e);
#endif
        }
    }
    free(use); free(fill); free(pi); free(fresh);
}
#endif
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
/* moe() with the tier on, after its routing pass: idx/keff/wgt as moe() made them;
 * routed_only leaves the shared experts out (the dense chain runs them). */
static void ink_vk_moe(Model *m, Layer *l, int layer, const float *x, int S, float *out,
                       const int *idx, const int *keff, const float *wgt, int routed_only) {
    Cfg *c = &m->c;
    int D = c->hidden, K = c->topk, I = c->moe_inter, ns = c->n_shared;
    int B = XT(step_rows)(S, INK_VK_ROWS);   /* a whole prompt chunk when the tier streams */
    /* Inkling-2 from a GGUF, its NVFP4 layers: each expert's global scale is outside its
     * blocks (ink_gx_expert). Gate's and up's are one number (ink_vk_tier_start checks), so the
     * device reads every (row, rank) pair as a row of its own, x times that scale, and down's
     * scale goes into the pair's weight in the sum below. */
    const int xscaled = l->xgsc != NULL;
    float *xp = xscaled ? falloc((int64_t)B * K * D) : NULL;
    float *ctb = falloc((int64_t)B * K * D), *shb = ns > 0 && !routed_only ? falloc((int64_t)B * D) : NULL;
    float *g = falloc(2*I), *u = g + I, *hh = falloc(D);
    int *ib = malloc((size_t)B * K * sizeof(int));
    uint8_t *taken = malloc((size_t)B * K), *want = malloc((size_t)B * K);
    const float **dev = malloc((size_t)B * K * sizeof(*dev));
    if (!ib || !taken || !want || !dev) { fprintf(stderr, "OOM ink_vk_moe\n"); exit(1); }
    for (int s0 = 0; s0 < S; s0 += B) {
        int rows = S - s0 < B ? S - s0 : B, n = rows * K;
        const float *xb = x + (int64_t)s0 * D;
        double te = now_s(), f0 = m->t_fill, sh = 0;
        for (int i = 0; i < n; i++) {           /* TOPP's trimmed ranks: -1, unused */
            int s = s0 + i / K, kk = i % K;
            ib[i] = kk < keff[s] ? idx[(int64_t)s * K + kk] : -1;
            if (ib[i] < 0) continue;
            if (m->eusage && m->eusage[layer]) m->eusage[layer][ib[i]]++;
            ehit_mark(m, layer, ib[i]);
        }
        int ndev;
        if (xscaled) {
            #pragma omp parallel for schedule(static) if (n > 512)
            for (int i = 0; i < n; i++) {
                if (ib[i] < 0) continue;
                const float sc = l->xgsc[ib[i]], *xr = xb + (int64_t)(i / K) * D;
                float *xd = xp + (int64_t)i * D;
                for (int d = 0; d < D; d++) xd[d] = xr[d] * sc;
            }
            ndev = XT(issue)(layer, xp, n, 1, ib, taken);
        } else ndev = XT(issue)(layer, xb, rows, K, ib, taken);
        for (int i = 0; i < n; i++) want[i] = ib[i] >= 0 && !taken[i];
        ink_vk_cpu_pairs(m, layer, xb, n, ib, want, ctb, g);
        if (shb) {
            double ts = now_s();
            memset(shb, 0, (size_t)rows * D * sizeof(float));
            shared_experts_cpu(m, l, xb, rows, shb, wgt + (int64_t)s0 * (K + ns), g, u, hh);
            sh = now_s() - ts; m->t_shared += sh;
        }
        if (ndev && !XT(join)(dev)) {   /* the batch failed (the tier stops): those pairs here */
            ink_vk_cpu_pairs(m, layer, xb, n, ib, taken, ctb, g);
            memset(taken, 0, (size_t)n);
        }
        #pragma omp parallel for schedule(static) if (rows > 64)
        for (int s = 0; s < rows; s++) {
            float *os = out + (int64_t)(s0 + s) * D;
            const float *w = wgt + (int64_t)(s0 + s) * (K + ns);
            for (int kk = 0; kk < K; kk++) {
                int i = s * K + kk;
                if (ib[i] < 0) continue;
                const float *cp = taken[i] ? dev[i] : ctb + (int64_t)i * D;
                const float wk = taken[i] && xscaled ? w[kk] * l->xdsc[ib[i]] : w[kk];
                for (int d = 0; d < D; d++) os[d] += wk * cp[d];
            }
            if (shb) { const float *sp = shb + (int64_t)s * D; for (int d = 0; d < D; d++) os[d] += sp[d]; }
        }
        m->t_expert += now_s() - te - sh - (m->t_fill - f0);
    }
    free(xp); free(ctb); free(shb); free(g); free(hh); free(ib); free(taken); free(want); free(dev);
}
#endif

#ifdef COLI_NPU
/* ---------- optional Intel NPU lane (backend_npu.h, docs/intel-npu.md) ----------
 * A prompt chunk's routed experts, expert by expert. moe()'s CPU path walks the chunk's
 * (token, expert) pairs in token order, in rounds of at most the cache's room, so in a
 * prompt each expert sees about one row per round and every product is a matrix-vector
 * one. Here the chunk's pairs are grouped by expert first: each expert is read once per
 * chunk and all its rows go through it together. An expert with at least
 * COLI_NPU_MIN_ROWS rows is decoded from its GGUF blocks to f16 straight into a free NPU
 * request (its global scales folded into the rows) and submitted; the NPU computes it while
 * the CPU decodes the next. An expert with fewer rows is computed on the CPU, all its rows
 * at once, with the block kernels. Decode (a chunk below the lane's threshold) never comes
 * here. The NPU computes in fp16: output may differ from the CPU path, which is why the lane
 * runs only on request. */
#include "backend_npu.h"
#include "backend_npu_rows.h"
static ColiNpuLane *g_npu;
static int g_npu_tried, g_npu_min_s = 16;

static void ink_npu_start(Model *m) {
    if (g_npu_tried) return;
    g_npu_tried = 1;
    const char *r = getenv("COLI_NPU");
    if (!r || !*r || !strcmp(r, "0")) return;
    if (!m->gx || !m->c.v2 || m->c.n_shared) {
        fprintf(stderr, "[NPU] requested, but the lane covers Inkling-2's routed experts from a GGUF only: "
                        "continuing on the normal path\n");
        return;
    }
    const char *ms = getenv("COLI_NPU_MIN_S");
    if (ms && atoi(ms) > 0) g_npu_min_s = atoi(ms);
    g_npu = coli_npu_lane_open("Inkling-2", m->c.hidden, m->c.moe_inter, 1, m->c.gate_cap, m->c.up_cap);
}

/* the lane's counts and times, then the expert cache over the same span: hits and misses as
 * moe() counts them, and the GGUF expert bytes slot_fill read (a "turn" since the last
 * report, a "run" in total) */
static void ink_npu_report(const Model *m, const char *scope) {
    static int64_t h0, m0, b0;
    if (!g_npu || !coli_npu_lane_stats(g_npu) || !coli_npu_lane_stats(g_npu)->chunks) return;
    coli_npu_lane_report(g_npu, scope);
    const int turn = !strcmp(scope, "turn");
    const int64_t h = (int64_t)m->hits - (turn ? h0 : 0), ms = (int64_t)m->miss - (turn ? m0 : 0),
                  b = g_ink_gx_read - (turn ? b0 : 0);
    if (getenv("COLI_NPU_STATS") && atoi(getenv("COLI_NPU_STATS")))
        fprintf(stderr, "[NPU] %s: expert cache %lld hits, %lld misses (%.1f%% hits), %.2f GiB of GGUF experts read\n",
                scope, (long long)h, (long long)ms, h + ms ? 100.0 * h / (double)(h + ms) : 0.0, b / 1073741824.0);
    h0 = m->hits; m0 = m->miss; b0 = g_ink_gx_read;
}

/* An expert's three matrices (ggml types t3, as the slot holds them) -> f16 in an NPU
 * request: gate rows times gs, then up rows times us, into w13 [2I, D]; down rows times ds
 * into w2 [D, I]. One parallel region over the 2I + D rows. */
static void ink_npu_expert_f16(const int *t3, const Slot *sl, int I, int D, float gs, float us, float ds,
                               uint16_t *w13, uint16_t *w2) {
    const int64_t rbg = gq_row_bytes(t3[0], D), rbu = gq_row_bytes(t3[1], D), rbd = gq_row_bytes(t3[2], I);
    const uint8_t *pg = sl->p13, *pu = sl->p13 + (int64_t)I * rbg, *pd = sl->p2;
    const int r16g = gq_r16_base(t3[0]) >= 0, r16u = gq_r16_base(t3[1]) >= 0, r16d = gq_r16_base(t3[2]) >= 0;
    int bad = 0;
    #pragma omp parallel
    {
        float *row = (float *)malloc((size_t)(D > I ? D : I) * sizeof(float));
        #pragma omp for schedule(static)
        for (int o = 0; o < 2 * I + D; o++) {
            if (!row) { bad = 1; continue; }
            int t, rc, cols, r16; const uint8_t *src; int64_t rb; float mul; uint16_t *dst; int lo;
            if (o < I)          { t = t3[0]; src = pg; rb = rbg; r16 = r16g; lo = o;         cols = D; mul = gs; dst = w13 + (int64_t)o * D; }
            else if (o < 2 * I) { t = t3[1]; src = pu; rb = rbu; r16 = r16u; lo = o - I;     cols = D; mul = us; dst = w13 + (int64_t)o * D; }
            else                { t = t3[2]; src = pd; rb = rbd; r16 = r16d; lo = o - 2 * I; cols = I; mul = ds; dst = w2 + (int64_t)lo * I; }
            if (!r16) {   /* backend_npu_rows.h: the vector unpack where it is exact, else the scalar path */
                if (coli_npu_row_f16(t, src + (int64_t)lo * rb, cols, mul, dst, row)) bad = 1;
                continue;
            }
            rc = gq_r16_dequant_row(t, src, lo, row, cols);
            if (rc) { bad = 1; continue; }
            if (mul != 1.f) for (int i = 0; i < cols; i++) row[i] *= mul;
            coli_npu_f32_to_f16(row, dst, cols);
        }
        free(row);
    }
    if (bad) { fprintf(stderr, "[NPU] ggml types %d/%d/%d: rows could not be decoded\n", t3[0], t3[1], t3[2]); exit(1); }
}

typedef struct { int id, r0, n; const Slot *sl; } InkNpuJob;

static void ink_npu_cpu_expert(Model *m, int layer, const Slot *e, const float *x, const int *rs, const float *rw,
                               int n, float *out);
static void ink_npu_check(Model *m, int layer, const InkNpuJob *j, const float *x, const int *rs, const float *y);

/* the job's output rows times their combine weights into out, then the request is free.
 * Its slot is still held (jobs complete before the next group acquires): a failed wait
 * recomputes the rows on the CPU, so no row is ever lost. */
static void ink_npu_finish(Model *m, int layer, const float *x, const InkNpuJob *j, const int *rs, const float *rw,
                           float *out, ColiNpuStats *st) {
    const int D = m->c.hidden;
    const float *y = NULL;
    double tw = now_s();
    const int ok = coli_npu_lane_wait(g_npu, j->id, &y) == 0;
    st->t_wait += now_s() - tw;
    if (ok) {
        ink_npu_check(m, layer, j, x, rs, y);
        for (int r = 0; r < j->n; r++) {
            float *os = out + (int64_t)rs[j->r0 + r] * D;
            const float w = rw[j->r0 + r], *yr = y + (int64_t)r * D;
            for (int d = 0; d < D; d++) os[d] += w * yr[d];
        }
    }
    coli_npu_lane_release(g_npu, j->id);
    if (!ok) {
        const double tc = now_s();
        ink_npu_cpu_expert(m, layer, j->sl, x, rs + j->r0, rw + j->r0, j->n, out);
        st->t_cpu += now_s() - tc; st->cpu_rows += j->n;
    }
}

/* One expert's rows on the CPU, all at once: gate/up, the softcapped SwiGLU, down, its down
 * scale included: hb [n, D] (the caller's buffer). */
static void ink_npu_cpu_rows(Model *m, int layer, const Slot *e, const float *x, const int *rs, int n, float *hb) {
    const int64_t D = m->c.hidden, I = m->c.moe_inter;
    const int *t3 = m->gx_h + 3 * layer;
    float *xb = falloc(n * D), *gb = falloc(n * I), *ub = falloc(n * I);
    for (int r = 0; r < n; r++) memcpy(xb + r * D, x + (int64_t)rs[r] * D, (size_t)D * sizeof(float));
    ColiTensorView vg = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p13, NULL, 0, 0, I, D, 1, (uint32_t)t3[0], NULL };
    ColiTensorView vu = vg;
    vu.data = e->p13 + I * gq_row_bytes(t3[0], D); vu.block_columns = (uint32_t)t3[1];
    ColiTensorView vd = { COLI_TENSOR_GGML, COLI_SCALE_NONE, e->p2, NULL, 0, 0, D, I, 1, (uint32_t)t3[2], NULL };
    if (coli_ggml_matmul2(gb, &vg, ub, &vu, xb, n)) { fprintf(stderr, "layer %d: GGUF expert gate/up failed\n", layer); exit(1); }
    const Layer *ly = &m->L[layer];
    if (ly->xgsc) {
        const float gs = ly->xgsc[e->eid], us = ly->xusc[e->eid];
        for (int64_t k = 0; k < n * I; k++) { gb[k] *= gs; ub[k] *= us; }
    }
    ink_glu(&m->c, gb, ub, n * I);
    if (coli_ggml_matmul(hb, &vd, gb, n)) { fprintf(stderr, "layer %d: GGUF expert down failed\n", layer); exit(1); }
    if (ly->xdsc) { const float ds = ly->xdsc[e->eid]; for (int64_t k = 0; k < n * D; k++) hb[k] *= ds; }
    free(xb); free(gb); free(ub);
}

static void ink_npu_cpu_expert(Model *m, int layer, const Slot *e, const float *x, const int *rs, const float *rw,
                               int n, float *out) {
    const int64_t D = m->c.hidden;
    float *hb = falloc(n * D);
    ink_npu_cpu_rows(m, layer, e, x, rs, n, hb);
    for (int r = 0; r < n; r++) {
        float *os = out + (int64_t)rs[r] * D;
        const float w = rw[r], *hr = hb + (int64_t)r * D;
        for (int64_t d = 0; d < D; d++) os[d] += w * hr[d];
    }
    free(hb);
}

/* COLI_NPU_CHECK=N: the first N NPU jobs are also computed on the CPU (the engine's own block
 * kernels, the same expert, the same rows) and the difference is printed. A measurement of
 * the lane on the real weights, not a gate: the NPU's result is the one used. */
static int g_npu_check = -1;
static double g_npu_check_worst;
static void ink_npu_check(Model *m, int layer, const InkNpuJob *j, const float *x, const int *rs, const float *y) {
    if (g_npu_check < 0) { const char *v = getenv("COLI_NPU_CHECK"); g_npu_check = v ? atoi(v) : 0; }
    if (g_npu_check <= 0) return;
    g_npu_check--;
    const int64_t D = m->c.hidden;
    float *hb = falloc(j->n * D);
    ink_npu_cpu_rows(m, layer, j->sl, x, rs + j->r0, j->n, hb);
    double num = 0, den = 0, mx = 0;
    for (int64_t k = 0; k < j->n * D; k++) {
        const double d = (double)y[k] - hb[k];
        num += d * d; den += (double)hb[k] * hb[k];
        if (fabs(d) > mx) mx = fabs(d);
    }
    const double rel = sqrt(num / (den > 0 ? den : 1e-30));
    if (rel > g_npu_check_worst) g_npu_check_worst = rel;
    fprintf(stderr, "[NPU] check layer %d expert %d, %d rows: relative L2 %.3e, max |diff| %.3e (worst so far %.3e)\n",
            layer, j->sl->eid, j->n, rel, mx, g_npu_check_worst);
    free(hb);
}

static void ink_npu_moe(Model *m, int layer, const float *x, int S, float *out,
                        const int *idx, const int *keff, const float *wgt) {
    Cfg *c = &m->c;
    const int D = c->hidden, K = c->topk, I = c->moe_inter, E = c->n_experts, ns = c->n_shared;
    ColiNpuStats *st = coli_npu_lane_stats(g_npu);
    const double t0 = now_s(), f0 = m->t_fill;
    st->chunks++;
    /* the chunk's pairs grouped by expert, each expert's rows in token order */
    int *cnt = calloc((size_t)E, sizeof(int)), *off = malloc((size_t)(E + 1) * sizeof(int));
    int *rs = malloc((size_t)S * K * sizeof(int)), *ex = malloc((size_t)E * sizeof(int));
    float *rw = malloc((size_t)S * K * sizeof(float));
    Slot **fill = malloc((size_t)E * sizeof(Slot *)), **use = malloc((size_t)E * sizeof(Slot *));
    if (!cnt || !off || !rs || !ex || !rw || !fill || !use) { fprintf(stderr, "OOM ink_npu_moe\n"); exit(1); }
    for (int s = 0; s < S; s++)
        for (int kk = 0; kk < keff[s]; kk++) {
            const int e = idx[(int64_t)s * K + kk];
            cnt[e]++;
            if (m->eusage && m->eusage[layer]) m->eusage[layer][e]++;
        }
    off[0] = 0;
    int nex = 0;
    for (int e = 0; e < E; e++) { off[e + 1] = off[e] + cnt[e]; if (cnt[e]) ex[nex++] = e; }
    {
        int *pos = malloc((size_t)E * sizeof(int));
        memcpy(pos, off, (size_t)E * sizeof(int));
        for (int s = 0; s < S; s++)
            for (int kk = 0; kk < keff[s]; kk++) {
                const int e = idx[(int64_t)s * K + kk], p = pos[e]++;
                rs[p] = s; rw[p] = wgt[(int64_t)s * (K + ns) + kk];
            }
        free(pos);
    }
    const int minr = coli_npu_lane_min_rows(g_npu), maxr = coli_npu_lane_max_rows(g_npu);
    InkNpuJob jobs[64]; int jh = 0, jn = 0;   /* in flight, oldest at jh */
    const int rc = slot_round_cap(m, layer);
    const int *t3 = m->gx_h + 3 * layer;
    const Layer *ly = &m->L[layer];
    for (int g0 = 0; g0 < nex; g0 += rc) {
        const int ng = nex - g0 < rc ? nex - g0 : rc;
        int nfill = 0;
        for (int j = 0; j < ng; j++) {   /* acquire the group's experts; hits and misses as moe() counts them */
            const int e = ex[g0 + j];
            ehit_mark(m, layer, e);
            Slot *sl = slot_find(m, layer, e);
            if (sl) m->hits += cnt[e];
            else { m->miss++; m->hits += cnt[e] - 1; sl = slot_acquire(m, layer, e); fill[nfill++] = sl; }
            /* held until the group's jobs complete: slot_acquire evicts an expert the Vulkan tier
             * holds before any LRU one (vkt_ram_first), so without this a later acquire of the
             * same group could take a slot this group still needs. ng <= the round's room
             * (cap - npin) leaves a victim for every acquire. 2 = this group's pin. */
            if (!sl->pinned) sl->pinned = 2;
            use[j] = sl;
        }
        if (nfill) { const double tf = now_s(); ink_fill_slots(m, layer, NULL, fill, nfill); m->t_fill += now_s() - tf; }
        for (int j = 0; j < ng; j++) {
            const int e = ex[g0 + j];
            if (use[j]->eid != e) {
                fprintf(stderr, "layer %d: cache served expert %d for requested expert %d\n", layer, use[j]->eid, e);
                exit(1);
            }
        }
        for (int j = 0; j < ng; j++) {
            const int e = ex[g0 + j], n = cnt[e];
            const Slot *sl = use[j];
            if (!coli_npu_lane_ok(g_npu) || n < minr) {
                const double tc = now_s();
                ink_npu_cpu_expert(m, layer, sl, x, rs + off[e], rw + off[e], n, out);
                st->t_cpu += now_s() - tc; st->cpu_experts++; st->cpu_rows += n;
                continue;
            }
            for (int r0 = 0; r0 < n; ) {
                const int nr = n - r0 < maxr ? n - r0 : maxr;
                ColiNpuSlot q; int id;
                while ((id = coli_npu_lane_acquire(g_npu, nr, &q)) == -2 && jn > 0) {
                    ink_npu_finish(m, layer, x, &jobs[jh], rs, rw, out, st); jh = (jh + 1) % 64; jn--;
                }
                if (id < 0) {   /* the lane failed (it said so): these rows on the CPU */
                    const double tc = now_s();
                    ink_npu_cpu_expert(m, layer, sl, x, rs + off[e] + r0, rw + off[e] + r0, n - r0, out);
                    st->t_cpu += now_s() - tc; st->cpu_experts++; st->cpu_rows += n - r0;
                    break;
                }
                const double td = now_s();
                for (int r = 0; r < nr; r++)
                    memcpy(q.x + (int64_t)r * D, x + (int64_t)rs[off[e] + r0 + r] * D, (size_t)D * sizeof(float));
                const float gs = ly->xgsc ? ly->xgsc[e] : 1.f, us = ly->xusc ? ly->xusc[e] : 1.f,
                            ds = ly->xdsc ? ly->xdsc[e] : 1.f;
                /* every request owns its weight buffers: the expert's rows decoded into this one */
                ink_npu_expert_f16(t3, sl, I, D, gs, us, ds, q.w13, q.w2);
                st->t_decode += now_s() - td;
                if (coli_npu_lane_submit(g_npu, id)) {
                    coli_npu_lane_release(g_npu, id);
                    const double tc = now_s();
                    ink_npu_cpu_expert(m, layer, sl, x, rs + off[e] + r0, rw + off[e] + r0, n - r0, out);
                    st->t_cpu += now_s() - tc; st->cpu_experts++; st->cpu_rows += n - r0;
                    break;
                }
                InkNpuJob *jb = &jobs[(jh + jn) % 64];
                jb->id = id; jb->sl = sl; jb->r0 = off[e] + r0; jb->n = nr; jn++;
                st->experts += (r0 == 0); st->rows += nr; st->pad_rows += q.rows - nr;
                r0 += nr;
                if (jn == 64) { ink_npu_finish(m, layer, x, &jobs[jh], rs, rw, out, st); jh = (jh + 1) % 64; jn--; }
            }
        }
        /* the group's jobs complete while its slots are still held (the next group may evict them) */
        while (jn > 0) { ink_npu_finish(m, layer, x, &jobs[jh], rs, rw, out, st); jh = (jh + 1) % 64; jn--; }
        for (int j = 0; j < ng; j++) if (use[j]->pinned == 2) use[j]->pinned = 0;
    }
    st->t_total += now_s() - t0;
    m->t_expert += now_s() - t0 - (m->t_fill - f0);
    free(cnt); free(off); free(rs); free(ex); free(rw); free(fill); free(use);
}
#else
/* A build without the lane still answers an explicit request rather than ignoring it. */
static void ink_npu_absent(void) {
    const char *r = getenv("COLI_NPU");
    if (r && *r && strcmp(r, "0"))
        fprintf(stderr, "[NPU] requested, but this build has no NPU support (make NPU=1): continuing on the normal path\n");
}
#endif

/* moe() with two doors for the dense chain (inkling_chain.h): lg_in, the router's
 * logits [S][E+ns] the device computed (NULL: computed here); shw, when not NULL, asks
 * for the routed experts only, and receives the shared experts' combine weights,
 * shw[j*S + s] (the device runs the shared experts and adds them in moe()'s order).
 * Under Metal the shared experts' GPU block ignores shw: the chain does not run there. */
static void moe_ex(Model *m, Layer *l, int layer, float *x, int S, float *out, const float *lg_in, float *shw) {
    Cfg *c = &m->c;
    int D = c->hidden, E = c->n_experts, K = c->topk, I = c->moe_inter, ns = c->n_shared;
    int ET = E + ns;
    float *logits = lg_in ? (float *)lg_in : falloc((int64_t)S*ET);
    if (!lg_in) matmul(logits, x, l->router, S, D, ET);
    memset(out, 0, (int64_t)S*D*sizeof(float));
    int   *idx  = malloc((size_t)S*K*sizeof(int));
    int   *keff = malloc((size_t)S*sizeof(int));      /* routed effettivi per token (TOPP) */
    float *wgt  = malloc((size_t)S*(K+ns)*sizeof(float));
    Slot **use  = malloc((size_t)S*K*sizeof(Slot*));
    Slot **fill = malloc((size_t)S*K*sizeof(Slot*));
    int  *fl    = malloc((size_t)S*K*sizeof(int));
    uint8_t *fresh = malloc((size_t)S*K);   /* the round's pairs whose expert is being read */
    int nfill = 0;
    /* pass 1: routing (the tokens over the threads: a prompt's S x K x E choices were serial while the team
     * waited; each token's arithmetic as before, its sigmoids computed once instead of once a pick) */
    int64_t keff_sum = 0;
    #pragma omp parallel for schedule(static) reduction(+:keff_sum) if (S > 1)
    for (int s = 0; s < S; s++) {
        float *lg = logits + (int64_t)s*ET;
        int *si = idx + (int64_t)s*K;
        float chv[1024];   /* sigmoid(routed) + correction bias, a token's (past 1024 experts computed a pick at a time) */
        float *ch = E <= 1024 ? chv : NULL;
        if (ch) for (int e = 0; e < E; e++) ch[e] = sigmoidf(lg[e]) + l->rbias[e];
        /* selection: sigmoid(routed) + correction bias, top-K */
        for (int kk = 0; kk < K; kk++) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < kk; j++) if (si[j]==e){taken=1;break;}
                float che = ch ? ch[e] : sigmoidf(lg[e]) + l->rbias[e];
                if (!taken && che > bv) { bv = che; best = e; }
            }
            /* SEC: all-NaN logits leave best at -1, and lg[-1] / eusage[-1] are
             * next. See rt_router_pick in route_trace.h. */
            si[kk] = rt_router_pick(best, kk, E, layer);
        }
        /* combine weights: sigmoids of the raw logits of (topK routed + shared),
         * normalized to sum 1 over all K+ns, x route_scale x gate.global_scale */
        float *w = wgt + (int64_t)s*(K+ns); float sum = 0.f;
        for (int kk = 0; kk < K; kk++)  { w[kk]   = sigmoidf(lg[si[kk]]); sum += w[kk]; }
        for (int j = 0; j < ns; j++)    { w[K+j]  = sigmoidf(lg[E+j]);    sum += w[K+j]; }
        for (int kk = 0; kk < K+ns; kk++) w[kk] *= c->route_scale * l->rgs / sum;
        /* TOPP: tieni i routed fino al peso cumulato p, scarta la coda. Stessa
         * semantica di colibri.c (g_topp) e kimi_k3.c (K3_TOPP): NON rinormalizza,
         * il peso scartato semplicemente non contribuisce. E' una leva di QUALITA'
         * — cambia il calcolo — quindi opt-in e annunciata all'avvio.
         * Su questo motore vale piu' che sugli altri: Inkling e' limitato dal disco
         * (topk=6 x 28 MB di esperto x 66 layer ~ 11 GB letti per token), e ogni
         * esperto scartato e' un esperto NON letto.
         * L'ordine di si[] segue sigmoid(logit)+bias mentre il peso e' sigmoid(logit)
         * senza bias, quindi i pesi non sono garantiti decrescenti: si riordina la
         * coppia (peso, id) prima di tagliare, come fa colibri.c. */
        keff[s] = K;
        if (g_topp > 0.f && g_topp < 1.f) {
            for (int a = 1; a < K; a++) { int ii = si[a]; float ww = w[a]; int b = a-1;
                while (b >= 0 && w[b] < ww) { w[b+1] = w[b]; si[b+1] = si[b]; b--; }
                w[b+1] = ww; si[b+1] = ii; }
            float tot = 1e-20f; for (int kk = 0; kk < K; kk++) tot += w[kk];
            float cum = 0;
            for (int kk = 0; kk < K; kk++) { cum += w[kk];
                if (cum >= g_topp * tot) { keff[s] = kk+1; break; } }
        }
        keff_sum += keff[s];
    }
    m->ereq += (int64_t)S * K;
    m->euse += keff_sum;
    if (shw) for (int s = 0; s < S; s++) for (int j = 0; j < ns; j++) shw[(int64_t)j*S + s] = wgt[(int64_t)s*(K+ns) + K + j];
#ifdef COLI_NPU
    if (!g_npu_tried) ink_npu_start(m);
    if (g_npu && coli_npu_lane_ok(g_npu) && S >= g_npu_min_s && ns == 0) {   /* a prompt chunk: expert by expert */
        ink_npu_moe(m, layer, x, S, out, idx, keff, wgt);
        if (!lg_in) free(logits);
        free(idx); free(keff); free(wgt); free(use); free(fill); free(fl); free(fresh);
        return;
    }
#endif
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    /* the expert tier (Vulkan's or CUDA's) takes the layer from here (ink_vk_moe); on Metal a prompt's chunks only
     * (vkt_takes): a decode step on the tier's batch ran 2.3 tok/s on Inkling-2-Mini where the CPU's path below ran 3.0 */
    if (XT(ready)() && XT(takes)(S)) {
        ink_vk_moe(m, l, layer, x, S, out, idx, keff, wgt, shw != NULL);
        if (!lg_in) free(logits);
        free(idx); free(keff); free(wgt); free(use); free(fill); free(fl); free(fresh);
        return;
    }
#endif
    /* Il ciclo sotto ACQUISISCE uno slot per ogni coppia (token, esperto) e ne tiene
     * il puntatore fino al calcolo. slot_acquire evince l'LRU quando la cache e'
     * piena — anche uno slot gia' consegnato in QUESTA chiamata: il puntatore resta
     * valido ma lo slot ora contiene un ALTRO esperto, e il modello calcola con i
     * pesi sbagliati. In silenzio: niente crash, solo output incoerente. Acquisire
     * tutte le S*K coppie in una volta pretendeva quindi una cache capace di tenere
     * tutti gli esperti distinti del batch (18 token x topk 6 = fino a 108 slot per
     * layer), e sotto quella soglia il modello sembrava rotto.
     * Fix: si lavora a GIRI di al piu' `cap - npin` coppie — acquisisci, riempi, calcola e
     * accumula — cosi' nessuno slot puo' essere evinto mentre serve. L'output MoE e'
     * una somma pesata, quindi accumulare a giri da' lo stesso risultato di una
     * passata sola, e la cache puo' scendere fino a 1 slot per layer (piu' letture
     * da disco, ma memoria proporzionale a `cap` invece che al batch). */
    int cap = m->cache[layer].cap; if (cap < 1) cap = 1;
    int round_cap = slot_round_cap(m, layer);
    float *g = falloc(2*I), *u = g + I, *hh = falloc(D);
    /* a prompt's GGUF experts by expert (ink_gx_round): the round's outputs in hb too */
    static InkGxScratch gx_sc;
    const int gx_grp = m->gx && ink_gx_group_on() && ink_gx_scratch(&gx_sc, round_cap, D, I);
    float *hb = m->xg64 || gx_grp ? falloc((int64_t)round_cap*D) : NULL;   /* the round's outputs, read ahead */
    int q4 = m->xq && m->rb13*2 == D;   /* packed int4 vs int8 container */
    int shared_done = 0;                /* set when overlapped with the last GPU round */
    int64_t npair = (int64_t)S*K;
#ifdef COLI_METAL
    /* per-round scratch for the batched GPU submit: pairs grouped by expert,
     * activations packed in group order. Allocated once per moe() call. */
    float *mxg = NULL, *mrw = NULL; const void **mgp = NULL, **mup = NULL, **mdp = NULL;
    const float **mgs = NULL, **mus = NULL, **mds = NULL; Slot **mslot = NULL;
    int *mxoff = NULL, *mnr = NULL, *mrows = NULL, *mgi = NULL, *mfp = NULL;
    /* GPU for decode too, now that the residency set is on by default: with
     * it a decode block runs in ~3ms and measures 1.76 tok/s vs 0.84 on CPU
     * (Inkling-Small, M-series 128 GB). Without the set the same block paid
     * ~135ms of useResource churn and CPU won — INK_METAL_MIN_S=2 restores
     * the prefill-only gate if that regime ever returns. */
    int metal_min_s = getenv("INK_METAL_MIN_S") ? atoi(getenv("INK_METAL_MIN_S")) : 1;
    if (g_metal && m->xq && !m->gx && S >= metal_min_s) {
        mxg = falloc((int64_t)cap*D); mrw = falloc(cap);
        mgp = malloc(cap*sizeof(void*)); mup = malloc(cap*sizeof(void*)); mdp = malloc(cap*sizeof(void*));
        mgs = malloc(cap*sizeof(float*)); mus = malloc(cap*sizeof(float*)); mds = malloc(cap*sizeof(float*));
        mslot = malloc(cap*sizeof(Slot*));
        mxoff = malloc((cap+1)*sizeof(int)); mnr = malloc(cap*sizeof(int));
        mrows = malloc(cap*sizeof(int)); mgi = malloc(cap*sizeof(int)); mfp = malloc(cap*sizeof(int));
    }
    /* Shared experts as ONE bf16 (fmt=5) block, submitted BEFORE the routed
     * rounds so it rides the GPU while the CPU routes, fills, and packs.
     * Every token uses every shared expert, so group j is simply all S rows
     * with weight w[K+j]. Falls back to the CPU loop if begin refuses. */
    ColiMetalMoeHandle *sh_h = NULL;
    float *sxg = NULL, *srw = NULL;
    if (mxg && ns > 0 && ns <= 8 && l->sh_g.h && l->sh_u.h && l->sh_d.h &&
        !(getenv("INK_METAL_SHARED") && *getenv("INK_METAL_SHARED") == '0')) {
        double ts = now_s();
        sxg = falloc((int64_t)ns*S*D); srw = falloc((int64_t)ns*S);
        const void *sgp[8], *sup[8], *sdp[8];
        const float *sscale[8];
        int sxoff[9], snr[8];
        int *srows = malloc((size_t)ns*S*sizeof(int));
        for (int j = 0; j < ns; j++) {
            sgp[j] = l->sh_g.h + (int64_t)j*I*D;
            sup[j] = l->sh_u.h + (int64_t)j*I*D;
            sdp[j] = l->sh_d.h + (int64_t)j*D*I;
            sscale[j] = (const float*)sgp[j];        /* fmt=5 never reads scales */
            sxoff[j] = j*S; snr[j] = S;
            for (int s = 0; s < S; s++) {
                memcpy(sxg + ((int64_t)j*S + s)*D, x + (int64_t)s*D, (size_t)D*sizeof(float));
                srows[j*S + s] = s;
                srw[j*S + s] = wgt[(int64_t)s*(K+ns) + K + j];
            }
        }
        sxoff[ns] = ns*S;
        sh_h = coli_metal_moe_block_begin(ns, D, I, 5, 0, sgp, sup, sdp,
                                          sscale, sscale, sscale,
                                          sxg, sxoff, snr, srows, srw);
        free(srows);
        m->t_shared += now_s() - ts;
    }
#endif
    for (int64_t base = 0; base < npair; base += round_cap) {
        int64_t end = base + round_cap < npair ? base + round_cap : npair;
        nfill = 0;
        for (int64_t t = base; t < end; t++) {           /* acquisizione del giro */
            int s = (int)(t / K), kk = (int)(t % K);
            if (kk >= keff[s]) { use[t - base] = NULL; continue; }   /* scartato da TOPP */
            int eid = idx[(int64_t)s*K + kk];
            if (m->eusage && m->eusage[layer]) m->eusage[layer][eid]++;
            ehit_mark(m, layer, eid);
            Slot *e = slot_find(m, layer, eid);
            if (e) m->hits++;
            else {
                m->miss++;
                e = slot_acquire(m, layer, eid);
                fill[nfill] = e; fl[nfill] = layer; nfill++;
            }
            fresh[t - base] = !e->filled;   /* this round's earlier pair may have acquired it */
            use[t - base] = e;
        }
        /* riempimento in parallelo; int4 g64: on a thread of its own while the hits compute */
        InkFillJob fj;
        int nhit = 0;
        for (int64_t t = base; t < end; t++) nhit += use[t - base] && !fresh[t - base];
        const int async = ink_fill_begin(&fj, m, layer, fill, nfill, nhit);
        /* Validate before the CPU/Metal split: either backend must refuse a
         * cache slot whose weights belong to a different routed expert. */
        for (int64_t t = base; t < end; t++) {
            Slot *e = use[t - base];
            if (!e) continue;                              /* scartato da TOPP */
            int s = (int)(t / K), kk = (int)(t % K);
            if (e->eid != idx[(int64_t)s*K + kk]) {
                fprintf(stderr, "layer %d: cache served expert %d for requested expert %d\n",
                        layer, e->eid, idx[(int64_t)s*K + kk]);
                exit(1);
            }
        }
#ifdef COLI_METAL
        if (mxg) ink_fill_end(&fj);   /* the GPU's round reads every slot */
#endif
        double te = now_s();
#ifdef COLI_METAL
        if (mxg) {
            /* group this round's (token, expert) pairs by expert and submit ONE
             * command buffer; the kernel scatter-adds rw*hh into out with the
             * same accumulate semantics as the CPU loop below. 0 -> CPU. */
            int nb = 0;
            for (int64_t t = base; t < end; t++) {
                Slot *e = use[t - base];
                if (!e) { mgi[t - base] = -1; continue; }
                int gi = -1;
                for (int j = 0; j < nb; j++) if (mslot[j] == e) { gi = j; break; }
                if (gi < 0) { gi = nb++; mslot[gi] = e; mnr[gi] = 0; }
                mgi[t - base] = gi; mnr[gi]++;
            }
            if (nb) {
                mxoff[0] = 0;
                for (int j = 0; j < nb; j++) mxoff[j+1] = mxoff[j] + mnr[j];
                memcpy(mfp, mxoff, nb*sizeof(int));
                for (int64_t t = base; t < end; t++) {
                    int gi = mgi[t - base];
                    if (gi < 0) continue;
                    int s = (int)(t / K), kk = (int)(t % K);
                    int r = mfp[gi]++;
                    memcpy(mxg + (int64_t)r*D, x + (int64_t)s*D, (size_t)D*sizeof(float));
                    mrows[r] = s;
                    mrw[r] = wgt[(int64_t)s*(K+ns) + kk];
                }
                for (int j = 0; j < nb; j++) {
                    Slot *e = mslot[j];
                    mgp[j] = e->p13; mup[j] = e->p13 + (int64_t)I*m->rb13; mdp[j] = e->p2;
                    /* int4 g64: the up rows' scales after the gate's I x D/64 */
                    mgs[j] = e->s13; mus[j] = e->s13 + (m->xg64 ? (int64_t)I * (D / XF_BLOCK) : I); mds[j] = e->s2;
                }
                /* Inkling: int4 (2) or int8 (1) rows and SwiGLU; Inkling-2: int4 g64 planar (9)
                 * and its softcapped SwiGLU (act 2) */
                const int mfmt = m->xg64 ? 9 : q4 ? 2 : 1, mact = c->v2 ? 2 : 0;
                const float ma0 = c->v2 ? c->gate_cap : 0.f, ma1 = c->v2 ? c->up_cap : 0.f;
                /* Last round: submit async and run the shared experts on the
                 * CPU while the GPU computes the routed ones — they are
                 * independent (both read x, both accumulate into out, and the
                 * GPU only touches out in _end's scatter-add, after the wait).
                 * On a GPU fault _end returns 0 and the CPU loop below redoes
                 * the round; shared_done stays set either way. */
                if (base + round_cap >= npair && !sh_h) {
                    ColiMetalMoeHandle *h = coli_metal_moe_block_begin_act(
                        nb, D, I, mfmt, 0, mact, ma0, ma1, mgp, mup, mdp, mgs, mus, mds,
                        mxg, mxoff, mnr, mrows, mrw);
                    if (h) {
                        double ts = now_s();
                        shared_experts_cpu(m, l, x, S, out, wgt, g, u, hh);
                        double sh = now_s() - ts;
                        m->t_shared += sh;
                        shared_done = 1;
                        int ok = coli_metal_moe_block_end(h, out);
                        m->t_expert += (now_s() - te) - sh;
                        if (ok) continue;                  /* round done on the GPU */
                        te = now_s();                      /* fault: CPU redo below */
                    }
                }
                if (coli_metal_moe_block_act(nb, D, I, mfmt, 0, mact, ma0, ma1, mgp, mup, mdp, mgs, mus, mds,
                                             mxg, mxoff, mnr, mrows, mrw, out)) {
                    m->t_expert += now_s() - te;
                    continue;                              /* round done on the GPU */
                }
            } else { m->t_expert += now_s() - te; continue; }
        }
#endif
        if (async) {   /* int4 g64, reads in flight: the hits, the wait, the read ones; the sum in pair order */
            for (int pass = 0; pass < 2; pass++) {
                if (pass) { m->t_expert += now_s() - te; ink_fill_end(&fj); te = now_s(); }
                for (int64_t t = base; t < end; t++) {
                    Slot *e = use[t - base];
                    if (!e || fresh[t - base] != pass) continue;
                    ink_xg64_expert(m, e, x + (int64_t)(t / K)*D, g, hb + (t - base)*D);
                }
            }
            for (int64_t t = base; t < end; t++) {
                if (!use[t - base]) continue;
                int s = (int)(t / K), kk = (int)(t % K);
                float *os = out + (int64_t)s*D;
                const float wk = wgt[(int64_t)s*(K+ns) + kk], *hp = hb + (t - base)*D;
                for (int d = 0; d < D; d++) os[d] += wk * hp[d];
            }
            m->t_expert += now_s() - te;
            continue;
        }
        if (gx_grp) {   /* a prompt's GGUF experts by expert (a step's in two regions), then the sum: a token's pairs in their order, the tokens over the threads */
            if (S > 1 || ink_gx_decode(m, layer, use, (int)(end - base), x, hb, &gx_sc))
                ink_gx_round(m, layer, use, base, end, K, x, hb, &gx_sc);
            const int s0 = (int)(base / K), s1 = (int)((end - 1) / K);
            #pragma omp parallel for schedule(static)
            for (int s = s0; s <= s1; s++) {
                float *os = out + (int64_t)s*D;
                for (int kk = 0; kk < K; kk++) {
                    const int64_t t = (int64_t)s*K + kk;
                    if (t < base || t >= end || !use[t - base]) continue;
                    const float wk = wgt[(int64_t)s*(K+ns) + kk], *hp = hb + (t - base)*D;
                    for (int d = 0; d < D; d++) os[d] += wk * hp[d];
                }
            }
            m->t_expert += now_s() - te;
            continue;
        }
        for (int64_t t = base; t < end; t++) {            /* calcolo + accumulo */
            int s = (int)(t / K), kk = (int)(t % K);
            Slot *e = use[t - base];
            if (!e) continue;                              /* scartato da TOPP */
            const float *xs = x + (int64_t)s*D;
            float *os = out + (int64_t)s*D;
            float *w = wgt + (int64_t)s*(K+ns);
            if (m->gx) ink_gx_expert(m, layer, e, xs, g, hh);
            else if (m->xg64) ink_xg64_expert(m, e, xs, g, hh);
            else if (m->xq) {
                if (q4) {
                    matmul_q4(g, xs, e->p13, e->s13, D, 2*I);   /* gate rows then up rows */
                    ink_glu(c, g, u, I);
                    matmul_q4(hh, g, e->p2, e->s2, I, D);
                } else {
                    matmul_q(g, xs, (int8_t*)e->p13, e->s13, D, 2*I);
                    ink_glu(c, g, u, I);
                    matmul_q(hh, g, (int8_t*)e->p2, e->s2, I, D);
                }
            } else if (m->quant_bits) {
                matmul_q(g, xs, e->q13, e->s13, D, 2*I);
                ink_glu(c, g, u, I);
                matmul_q(hh, g, e->q2, e->s2, I, D);
            } else {
                matmul(g, xs, e->f13, 1, D, 2*I);
                ink_glu(c, g, u, I);
                matmul(hh, g, e->f2, 1, I, D);
            }
            for (int d = 0; d < D; d++) os[d] += w[kk] * hh[d];
        }
        m->t_expert += now_s() - te;
    }
#ifdef COLI_METAL
    /* GPU shared block: wait + scatter-add. A fault falls through to CPU. */
    if (sh_h) {
        double ts = now_s();
        if (coli_metal_moe_block_end(sh_h, out)) shared_done = 1;
        m->t_shared += now_s() - ts;
    }
#endif
    /* shared experts: una volta per token, fuori dai giri (non usano la cache).
     * Under Metal these run on the GPU as an fmt=5 block overlapped with the
     * routed rounds (or on the CPU during the last GPU round); either path
     * sets shared_done. */
    if (!shared_done && !shw) {
        double ts = now_s();
        shared_experts_cpu(m, l, x, S, out, wgt, g, u, hh);
        m->t_shared += now_s() - ts;
    }
    if (!lg_in) free(logits);
    free(idx); free(keff); free(wgt); free(use); free(fill); free(fl); free(fresh);
    free(g); free(hh); free(hb);    /* u aliases g+I */
#ifdef COLI_METAL
    if (mxg) {
        free(mxg); free(mrw); free(mgp); free(mup); free(mdp);
        free(mgs); free(mus); free(mds); free(mslot);
        free(mxoff); free(mnr); free(mrows); free(mgi); free(mfp);
    }
    free(sxg); free(srw);
#endif
}
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    moe_ex(m, l, layer, x, S, out, NULL, NULL);
}

/* ---------- DMel audio embedding ----------
 * One frame = mel_bins u8 levels in [0, mel_vocab). Its decoder embedding is
 * sum_b E[b*mel_vocab + v_b], RMSNorm'd with the audio tower norm (eps is a
 * literal 1e-6 in the HF audio tower, independent of the text rms_norm_eps).
 * This row REPLACES the <|audio|> placeholder's text embedding — embed_norm
 * does not apply, matching masked_scatter in modeling_inkling.py. */
static void audio_embed_row(Model *m, const uint8_t *frame, float *out, float *tmp) {
    Cfg *c = &m->c; int D = c->hidden;
    memset(out, 0, (size_t)D * sizeof(float));
    for (int b = 0; b < c->mel_bins; b++) {
        int v = frame[b] < c->mel_vocab ? frame[b] : c->mel_vocab - 1;
        wt_row_f32(m->audio_enc, (int64_t)(b*c->mel_vocab + v)*D, tmp, D);
        for (int d = 0; d < D; d++) out[d] += tmp[d];
    }
    rmsnorm_row(out, out, m->audio_norm, D, 1e-6f);
}

/* count <|audio|> placeholders in a token sequence (0 if no audio tower) */
static int audio_tok_count(Model *m, const int *ids, int n) {
    if (!m->audio_norm) return 0;
    int k = 0;
    for (int i = 0; i < n; i++) k += (ids[i] == m->c.audio_tok);
    return k;
}

static void inkling_layers_forward_range(Model *m, float *x, int S, int pos0,
                                          int layer_begin, int layer_end) {
    Cfg *c = &m->c; int D = c->hidden;
    if (c->v2) {   /* every layer at once: the attention residuals mix them all (inkling2.h) */
        if (layer_begin != 0 || layer_end != c->n_layers) { fprintf(stderr, "inkling2: a forward over every layer only\n"); exit(1); }
        ink2_layers_forward(m, x, S, pos0);
        return;
    }
    float *nrm = falloc((int64_t)S*D), *tmp = falloc((int64_t)S*D);
    for (int i = layer_begin; i < layer_end; i++) {
        if (coli_prompt_break()) break;   /* a served prompt's CANCEL: step_mm leaves without the rest */
        Layer *l = &m->L[i];
        for (int s = 0; s < S; s++)
            rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D,
                        l->in_ln, D, c->eps);
        double ta = now_s();
        attention(m, l, i, nrm, S, pos0, tmp);
        m->t_attn += now_s() - ta;
        ink_sconv(m, tmp, S, D, l->a_cw, 2, i);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
        for (int s = 0; s < S; s++)
            rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D,
                        l->post_ln, D, c->eps);
        if (c->sparse[i]) moe(m, l, i, nrm, S, tmp);
        else dense_mlp(m, l, nrm, S, tmp);
        ink_sconv(m, tmp, S, D, l->m_cw, 3, i);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
    }
    free(nrm); free(tmp);
}

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
static int64_t ink_cs_cells(Cfg *c, int bank, int layer);
#endif
/* serve_mux's (KV_SLOTS > 1) slots whose requests run: the chains' places read them (ink2c_conv_*, ink2cc_conv_*),
 * as they read g_ink_mux_seq and g_ink_mux_cur */
static unsigned char *g_ink_mux_busy;
static void ink_seq_swap(Model *m, InkSeq *q);
#ifdef COLI_VULKAN
#include "inkling_chain.h"   /* COLI_VK_CHAIN: every layer's dense chain on the device */
#include "inkling2_chain.h"  /* the same for Inkling-2 */
#endif
#ifdef COLI_CUDA
#include "cuda_chain.h"
#include "kv16.h"            /* kv16_pack / kv16_to: the float16 mirrors (COLI_CUDA_KV16) */
#include "inkling2_cuchain.h"   /* COLI_CUDA_CHAIN: Inkling-2's on a CUDA device */
#endif

/* ---------- one forward pass over S new tokens ----------
 * Returns malloc'd logits of the last token (unpadded vocab). If tf_out is
 * non-NULL also writes the per-position argmax (teacher-forcing check).
 * dmel: u8 [naud, mel_bins] frames consumed left-to-right by the <|audio|>
 * placeholder positions in ids (prefill only; decode steps pass NULL). */
/* Canale logprobs: coda numerica per token, lettura del prefill, fotografia
 * dello stato. Attenzione: questo motore NON e ad attenzione pura. Oltre alle
 * righe K/V, che sono indicizzate per posizione e quindi si riavvolgono da
 * sole, porta quattro stati di convoluzione corta per strato (cs[0..3], gli
 * ingressi grezzi degli ultimi conv_k-1 passi). Quelli non si riavvolgono: se
 * non li si fotografa, l'opzione successiva parte con la coda dell'opzione
 * precedente dentro la convoluzione e i logprob sono sbagliati in modo
 * silenzioso. Sono piccoli (tre passi per canale), quindi la fotografia costa
 * poco. */
static int    g_echo_k = 0;
static const char *g_echo_id = NULL;
static ColiPinPool g_pins;               /* piu scatti annidati, vedi pin_pool.h */
static const float *g_pin_logit = NULL;
static int    g_pin_use_logit = 0;
static Tok   *g_echo_tok = NULL;

/* Lo stato che questo motore deve fotografare oltre alle righe K/V: i quattro
 * banchi di convoluzione corta per strato. Piccoli (conv_k-1 passi per canale)
 * ma indispensabili: senza, l'alternativa successiva parte con la coda della
 * precedente dentro la convoluzione. */
typedef struct { float **cs[4]; int n_layers; } InkPinState;

static void ink_echo(const char *id, int pos, int token, const float *lo, int V, int k){
    char tail[1024]; coli_logprob_tail(tail, sizeof tail, lo, V, token, k);
    char piece[512]; int n = g_echo_tok ? tok_decode(g_echo_tok, &token, 1, piece, (int)sizeof piece) : 0;
    if (n < 0) n = 0;
    printf("ECHO %s %d %d%s\n", id, n, pos, tail);
    if (n > 0) fwrite(piece, 1, (size_t)n, stdout);
    fputc('\n', stdout); fflush(stdout);
}

/* larghezza in float di uno stato di convoluzione, per strato e per banco */
static int64_t ink_cs_cells(Cfg *c, int bank, int layer){
    int kvdim = L_KV(c,layer) * L_HD(c,layer);
    int C = (bank < 2) ? kvdim : c->hidden;
    return (int64_t)C * (c->conv_k - 1);
}

static void ink_pin_state_free(void *v){
    InkPinState *st = (InkPinState *)v;
    if (!st) return;
    for (int j = 0; j < 4; j++){
        if (!st->cs[j]) continue;
        for (int i = 0; i < st->n_layers; i++) free(st->cs[j][i]);
        free(st->cs[j]);
    }
    free(st);
}

static InkPinState *ink_pin_state_save(Model *m, InkPinState *reuse){
#ifdef COLI_CUDA
    ink2cc_sync_host(m);
#endif
    Cfg *c = &m->c;
    InkPinState *st = reuse;
    if (st && st->n_layers != c->n_state) { ink_pin_state_free(st); st = NULL; }
    if (!st){
        st = (InkPinState *)calloc(1, sizeof(*st));
        if (!st) return NULL;
        st->n_layers = c->n_state;
        for (int j = 0; j < 4; j++){
            st->cs[j] = (float**)calloc((size_t)c->n_state, sizeof(float*));
            if (!st->cs[j]){ ink_pin_state_free(st); return NULL; }
            for (int i = 0; i < c->n_state; i++){
                st->cs[j][i] = (float*)malloc((size_t)ink_cs_cells(c,j,i) * sizeof(float));
                if (!st->cs[j][i]){ ink_pin_state_free(st); return NULL; }
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < c->n_state; i++)
            memcpy(st->cs[j][i], m->cs[j][i],
                   (size_t)ink_cs_cells(c,j,i) * sizeof(float));
    return st;
}

static void ink_pin_state_restore(Model *m, const InkPinState *st){
    Cfg *c = &m->c;
    if (!st) return;
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < c->n_state; i++)
            memcpy(m->cs[j][i], st->cs[j][i],
                   (size_t)ink_cs_cells(c,j,i) * sizeof(float));
#ifdef COLI_VULKAN
    inkc_host_wrote(m, 0);   /* the dense chain's copy goes up again before its next step */
#endif
#ifdef COLI_CUDA
    ink2cc_host_wrote(m, 0);
#endif
}

static float *step_mm(Model *m, const int *ids, int S, int pos0, int *tf_out,
                      const uint8_t *dmel, int naud) {
    Cfg *c = &m->c; int D = c->hidden;
    const int want_x = (g_echo_k > 0 && g_echo_id && S > 1) || tf_out != NULL;
    float *arow = (dmel && naud > 0) ? falloc(D) : NULL;
    int aidx = 0, used_img = 0;
#ifdef COLI_CUDA
    const int gpu_emb = (!arow && !m->img
#ifdef COLI_VULKAN
                         && !g_vk_chain
#endif
                         && ink2cc_can_gpu_embed(m, ids, S));
#else
    const int gpu_emb = 0;
#endif
    float *x = (!gpu_emb || want_x) ? falloc((int64_t)S*D) : NULL;
    if (!gpu_emb) {
        if (!arow && !m->img && S >= 64) {
            #pragma omp parallel for schedule(static)
            for (int s = 0; s < S; s++) {
                wt_row_f32(m->embed, (int64_t)ids[s]*D, x + (int64_t)s*D, D);
                if (m->embed_norm) rmsnorm_row(x + (int64_t)s*D, x + (int64_t)s*D, m->embed_norm, D, c->eps);
            }
        } else {
            for (int s = 0; s < S; s++) {
                if (arow && m->audio_norm && ids[s] == c->audio_tok && aidx < naud) {
                    audio_embed_row(m, dmel + (int64_t)aidx*c->mel_bins, x + (int64_t)s*D, arow);
                    aidx++;
                    continue;
                }
                /* Inkling-2: an image placeholder takes the vision tower's next row, in place of the
                 * (normed) embedding, as transformers' masked_scatter puts it */
                if (m->img && ids[s] == m->vis->image_tok && m->img_next < m->img_n) {
                    memcpy(x + (int64_t)s*D, m->img + (int64_t)(m->img_next++)*D, (size_t)D*sizeof(float));
                    used_img = 1;
                    continue;
                }
                wt_row_f32(m->embed, (int64_t)ids[s]*D, x + (int64_t)s*D, D);
                if (m->embed_norm) rmsnorm_row(x + (int64_t)s*D, x + (int64_t)s*D, m->embed_norm, D, c->eps);
            }
        }
    }
    free(arow);
#ifdef COLI_VULKAN
    /* COLI_VK_CHAIN: the layers, the final norm and lm_head on the device; x comes
     * back only when the per-position heads below read every row */
    float *chain_logit = NULL;
    int layer0 = 0;   /* the first layer the CPU runs */
    if (g_vk_chain) {
        chain_logit = falloc(c->unpad_vocab);
        int took = inkc_forward(m, x, S, pos0, want_x, chain_logit);
        if (took != 1) { free(chain_logit); chain_logit = NULL; }
        if (!took && !coli_prompt_broken()) inkc_cpu_step(m, pos0, S);   /* stopped: no CPU redo */
        else if (took == 2) layer0 = inkc_ran();   /* a partial chain: x is the residual after the last layer it ran */
    }
#ifdef COLI_CUDA
    if (!chain_logit && g_cu_chain) {   /* Inkling-2's CUDA chain (inkling2_cuchain.h) */
        chain_logit = falloc(c->unpad_vocab);
        int took = ink_kv_card_only() && ink2cc_step_fault() ? 0 : ink2cc_forward(m, x, gpu_emb ? ids : NULL, S, pos0, want_x, chain_logit);
        if (took != 1) { free(chain_logit); chain_logit = NULL; }
        if (!took && ink_kv_card_only()) { g_ink_step_refused = 1; free(x); return NULL; }   /* no K/V on the host */
        if (!took && !coli_prompt_broken()) { ink2cc_sync_host(m); ink2cc_cpu_step(m, pos0, S); }
    }
#endif
    if (!chain_logit && !coli_prompt_broken()) {
        if (gpu_emb) {
            if (!x) x = falloc((int64_t)S*D);
            #pragma omp parallel for schedule(static)
            for (int s = 0; s < S; s++) {
                wt_row_f32(m->embed, (int64_t)ids[s]*D, x + (int64_t)s*D, D);
                if (m->embed_norm) rmsnorm_row(x + (int64_t)s*D, x + (int64_t)s*D, m->embed_norm, D, c->eps);
            }
        }
        inkling_layers_forward_range(m, x, S, pos0, layer0, c->n_layers);
    }
#elif defined(COLI_CUDA)
    float *chain_logit = NULL;
    if (g_cu_chain) {   /* Inkling-2's CUDA chain (inkling2_cuchain.h) */
        chain_logit = falloc(c->unpad_vocab);
        int took = ink_kv_card_only() && ink2cc_step_fault() ? 0 : ink2cc_forward(m, x, gpu_emb ? ids : NULL, S, pos0, want_x, chain_logit);
        if (took != 1) { free(chain_logit); chain_logit = NULL; }
        if (!took && ink_kv_card_only()) { g_ink_step_refused = 1; free(x); return NULL; }   /* no K/V on the host */
        if (!took && !coli_prompt_broken()) { ink2cc_sync_host(m); ink2cc_cpu_step(m, pos0, S); }
    }
    if (!chain_logit && !coli_prompt_broken()) {
        if (gpu_emb) {
            if (!x) x = falloc((int64_t)S*D);
            #pragma omp parallel for schedule(static)
            for (int s = 0; s < S; s++) {
                wt_row_f32(m->embed, (int64_t)ids[s]*D, x + (int64_t)s*D, D);
                if (m->embed_norm) rmsnorm_row(x + (int64_t)s*D, x + (int64_t)s*D, m->embed_norm, D, c->eps);
            }
        }
        inkling_layers_forward_range(m, x, S, pos0, 0, c->n_layers);
    }
#else
    inkling_layers_forward_range(m, x, S, pos0, 0, c->n_layers);
#endif
    /* stopped between two layers (ink_serve_start): kv_len and the kv_prefix record stay as
     * they were, and the caller resets the rings and the convolution banks the layers before
     * the stop wrote into */
    if (coli_prompt_broken()) { free(x); return NULL; }
    m->kv_len = pos0 + S;
    /* record what was just fed, at the positions it went to (kv_prefix.h).
     * Audio taints the record: every frame carries the same token id while the
     * mel payload differs, so ids alone cannot tell two clips apart. */
    kv_prefix_record(&m->kvp, ids, pos0, S);
    if ((dmel && naud > 0) || used_img) kv_prefix_taint(&m->kvp);   /* an image's placeholders, too */
    /* Lettura del prefill: un passaggio di lm_head per posizione, pagato solo
     * da chi ha chiesto il canale. La posizione p predice il token p+1; il
     * primo token fresco e predetto dalla fotografia. */
    /* The per-position heads (the logprobs channel, teacher forcing) run over a
     * block of positions at a time: one S-row lm_head call (a device GEMM) instead
     * of one per position. Every kernel matmul_w uses computes a row as the one-row
     * call does, so the logits are the same bits. */
    int hb = (int)((64LL << 20) / ((int64_t)c->unpad_vocab * (int64_t)sizeof(float)));
    hb = hb < 1 ? 1 : hb > 64 ? 64 : hb;
    if ((g_echo_k > 0 && g_echo_id && S > 0) || tf_out) {
        float *normed = falloc((int64_t)hb * D), *logits = falloc((int64_t)hb * c->unpad_vocab);
        if (g_echo_k > 0 && g_echo_id && S > 0) {
            if (g_pin_use_logit && g_pin_logit)
                ink_echo(g_echo_id, pos0, ids[0], g_pin_logit, c->unpad_vocab, g_echo_k);
            for (int base = 0; base + 1 < S; base += hb) {
                int rows = S - 1 - base < hb ? S - 1 - base : hb;
                for (int r = 0; r < rows; r++) {
                    float *nr = normed + (int64_t)r*D;
                    rmsnorm_row(nr, x + (int64_t)(base + r)*D, m->final_norm, D, c->eps);
                    for (int d = 0; d < D; d++) nr[d] /= c->mup;
                }
                matmul_w(logits, normed, m->lm_head, rows, D, c->unpad_vocab);
                ink2_head_post(c, logits, (int64_t)rows * c->unpad_vocab);
                for (int r = 0; r < rows; r++) {
                    int p = base + r;
                    ink_echo(g_echo_id, pos0 + p + 1, ids[p+1], logits + (int64_t)r * c->unpad_vocab,
                             c->unpad_vocab, g_echo_k);
                }
            }
        }
        if (tf_out) {
            for (int base = 0; base < S; base += hb) {
                int rows = S - base < hb ? S - base : hb;
                for (int r = 0; r < rows; r++) {
                    float *nr = normed + (int64_t)r*D;
                    rmsnorm_row(nr, x + (int64_t)(base + r)*D, m->final_norm, D, c->eps);
                    for (int d = 0; d < D; d++) nr[d] /= c->mup;
                }
                matmul_w(logits, normed, m->lm_head, rows, D, c->unpad_vocab);
                ink2_head_post(c, logits, (int64_t)rows * c->unpad_vocab);
                for (int r = 0; r < rows; r++) {
                    const float *lr = logits + (int64_t)r * c->unpad_vocab;
                    int best = 0; for (int i = 1; i < c->unpad_vocab; i++) if (lr[i] > lr[best]) best = i;
                    tf_out[pos0 + base + r] = best;
                }
            }
        }
        free(normed); free(logits);
    }
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    if (chain_logit) { free(x); return chain_logit; }   /* the chain's last frame ran the head */
#endif
    float *last = falloc(D);
    float *logit = falloc(c->unpad_vocab);
    rmsnorm_row(last, x + (int64_t)(S-1)*D, m->final_norm, D, c->eps);
    for (int d = 0; d < D; d++) last[d] /= c->mup;
    matmul_w(logit, last, m->lm_head, 1, D, c->unpad_vocab);
    ink2_head_post(c, logit, c->unpad_vocab);
    free(x); free(last);
    return logit;
}

static float *step(Model *m, const int *ids, int S, int pos0, int *tf_out) {
    return step_mm(m, ids, S, pos0, tf_out, NULL, 0);
}

#ifdef COLI_CUDA
/* Fast 1-token greedy decode step on the CUDA chain: picks argmax on GPU via cc_pick
 * (skipping the 800 KB logit D2H copy, 200K CPU tanhf() softcap, and CPU argmax). */
static int step_greedy(Model *m, int tok, int pos0, int *tok_out) {
    if (!g_cu_chain || m->mux_rows || ink2cc_single_path()) return 0;
    Cfg *c = &m->c; int D = c->hidden;
    float xbuf[8192];
    float *x = D <= 8192 ? xbuf : falloc(D);
    wt_row_f32(m->embed, (int64_t)tok * D, x, D);
    if (m->embed_norm) rmsnorm_row(x, x, m->embed_norm, D, c->eps);
    int took = ink2cc_forward_ex(m, x, NULL, 1, pos0, 0, NULL, tok_out);
    if (x != xbuf) free(x);
    if (took != 1) return 0;
    m->kv_len = pos0 + 1;
    kv_prefix_record(&m->kvp, &tok, pos0, 1);
    return 1;
}
#endif

#include "inkling2_mtp.h"   /* Inkling-2's drafter (INK2_MTP=1) */

/* ---- several conversations at once (KV_SLOTS>1, serve_mux) ------------------- */
static void ink_seq_swap(Model *m, InkSeq *q) {
#ifdef COLI_CUDA
    /* the chain's state is one conversation's: to the host before the Model trades it, the next one's up from the host
     * after. With places (ink2cc_conv_*) each conversation keeps its own on the card, ink2cc_mux_enter loads it; the
     * Q8 slots hold every slot's: neither (the Model may hold no conversation's arrays here, every one parked) */
    const int places = ink2cc_places_on(m) || g_ink2cc_q8;
    if (!places) ink2cc_sync_host(m);
#endif
    float **K = m->K, **V = m->V; int len = m->kv_len, mt = m->max_t; kv_prefix p = m->kvp;
    m->K = q->K; m->V = q->V; m->kv_len = q->kv_len; m->max_t = q->max_t; m->kvp = q->kvp;
    q->K = K; q->V = V; q->kv_len = len; q->max_t = mt; q->kvp = p;
    for (int j = 0; j < 4; j++) { float **cs = m->cs[j]; m->cs[j] = q->cs[j]; q->cs[j] = cs; }
#ifdef COLI_CUDA
    if (!places) ink2cc_host_wrote(m, 0);
#endif
}
/* A conversation's state of its own (slot k): its convolution banks, and its K/V and prefix record at its
 * slot's context (KV_SLOT_CTX past slot 0). The CUDA chain's Q8 slots keep the K/V on the card alone: none here. */
static int ink_slot_ctx(int k);
static void ink_seq_alloc(Model *m, InkSeq *q, int k) {
    Cfg *c = &m->c;
    memset(q, 0, sizeof *q);
    for (int j = 0; j < 4; j++) q->cs[j] = calloc(c->n_state, sizeof(float*));
    for (int i = 0; i < c->n_state; i++)
        for (int j = 0; j < 4; j++)
            if (m->cs[j][i]) q->cs[j][i] = calloc((size_t)ink_cs_cells(c, j, i), sizeof(float));
    if (ink_kv_card_only()) return;
    q->max_t = ink_slot_ctx(k) + 8;
    q->K = calloc(c->n_state, sizeof(float*)); q->V = calloc(c->n_state, sizeof(float*));
    for (int i = 0; i < c->n_state; i++) {
        const int64_t rows = kv_ring_rows(c, i, q->max_t);
        q->K[i] = falloc((int64_t)L_KV(c, i) * rows * L_HD(c, i));
        q->V[i] = falloc((int64_t)L_KV(c, i) * rows * L_HD(c, i));
    }
    kv_prefix_alloc(&q->kvp, q->max_t);
}

/* One decode step of several conversations: row s is the token ids[s] at
 * rows[s].pos of the conversation rows[s].seq, every conversation parked. The
 * matrices, the routed experts and lm_head run once over the S rows; the attention
 * and the short convolutions read and write each row's own state (m->mux_rows). The
 * CPU kernels give a row the same bits whatever S is, so each conversation gets the
 * logits it would alone. S rows of logits. */
static float *ink_step_rows(Model *m, const InkRow *rows, const int *ids, int S) {
    Cfg *c = &m->c; int D = c->hidden;
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) {
        wt_row_f32(m->embed, (int64_t)ids[s]*D, x + (int64_t)s*D, D);
        if (m->embed_norm) rmsnorm_row(x + (int64_t)s*D, x + (int64_t)s*D, m->embed_norm, D, c->eps);
    }
    m->mux_rows = rows;
    inkling_layers_forward_range(m, x, S, 0, 0, c->n_layers);
    m->mux_rows = NULL;
    for (int s = 0; s < S; s++) {
        rows[s].seq->kv_len = rows[s].pos + 1;
        kv_prefix_record(&rows[s].seq->kvp, ids + s, rows[s].pos, 1);
    }
    float *normed = falloc((int64_t)S*D), *logit = falloc((int64_t)S * c->unpad_vocab);
    for (int s = 0; s < S; s++) {
        float *nr = normed + (int64_t)s*D;
        rmsnorm_row(nr, x + (int64_t)s*D, m->final_norm, D, c->eps);
        for (int d = 0; d < D; d++) nr[d] /= c->mup;
    }
    matmul_w(logit, normed, m->lm_head, S, D, c->unpad_vocab);
    ink2_head_post(c, logit, (int64_t)S * c->unpad_vocab);
    free(x); free(normed);
    return logit;
}

static void state_reset(Model *m) {
    Cfg *c = &m->c;
    m->kv_len = 0;
    kv_prefix_clear(&m->kvp);
    for (int i = 0; i < c->n_state; i++) {
        int kvdim = L_KV(c,i) * L_HD(c,i);
        for (int j = 0; j < 4; j++)
            memset(m->cs[j][i], 0, (int64_t)((j < 2) ? kvdim : c->hidden) * (c->conv_k-1) * sizeof(float));
    }
#ifdef COLI_VULKAN
    inkc_host_wrote(m, 1);   /* zeros: the dense chain fills its copy with zeros */
#endif
#ifdef COLI_CUDA
    ink2cc_host_wrote(m, 1);
#endif
}

static void kv_alloc(Model *m, int max_t) {
    Cfg *c = &m->c;
#ifdef COLI_CUDA
    if (ink_kv_card_only()) {
        /* Multi-slot CUDA chain stores canonical packed Q8 KV directly in VRAM (saving ~29 GiB host RAM
         * at 64 slots). Keep m->max_t and m->kvp live for prefix reuse; the slot's buffer on the card was
         * grown to this request when it was admitted (ink2cc_admit). */
        if (max_t <= m->max_t) return;
        int keep = (m->kv_len > 0 && m->kv_len <= max_t) ? m->kv_len : 0;
        m->max_t = max_t;
        if (kv_prefix_grow(&m->kvp, max_t, keep)) m->kv_len = keep;
        else                                      m->kv_len = 0;
        return;
    }
#endif
    if (m->K && max_t <= m->max_t) return;   /* reuse across prompts when big enough */
#ifdef COLI_CUDA
    if (m->K) ink2cc_sync_host(m);
#endif

    /* GROW, DO NOT RESTART.
     *
     * This used to free the buffers and allocate fresh ones, which discarded
     * every position already computed. That was invisible while each turn
     * re-prefilled anyway — but it defeats KV prefix reuse in exactly the case
     * reuse exists for: a conversation whose prompt is longer every turn asks
     * for a larger max_t every turn, so the state was thrown away just before
     * the point of using it.
     *
     * K/V are laid out [kv_head][rows][hd] with rows = kv_ring_rows(), so a
     * larger max_t changes the stride wherever rows follows max_t: those
     * contents cannot be realloc'd, they have to be re-laid-out head by head.
     * That copy costs a memcpy of what is already computed, which is nothing
     * beside re-running the prefill that produced it.
     *
     * Sliding layers whose ring is already window rows are the exception in
     * BOTH directions: their size does not depend on max_t (nothing to grow),
     * and a ring that has wrapped is not linear (position t lives at row
     * t % window), so the linear copy below would silently rotate it. Steal
     * the buffer instead — the slot map is unchanged, so it stays valid.
     * Every layer that does reach the copy IS linear: rows != old_rows only
     * happens when old_rows == old_max (a wrapped ring keeps rows == window
     * forever), and keep <= old_max <= rows there, so the copy fits. */
#ifdef COLI_CUDA
    ink2cc_sync_cs(m);
#endif
    float **oldK = m->K, **oldV = m->V;
    int old_max = m->max_t;
    int keep = (m->K && m->kv_len > 0 && m->kv_len <= max_t) ? m->kv_len : 0;

    m->max_t = max_t;
    m->K = calloc(c->n_state, sizeof(float*)); m->V = calloc(c->n_state, sizeof(float*));
    int64_t ring = 0, full = 0;
    for (int i = 0; i < c->n_state; i++) {
        int kv = L_KV(c,i), hd = L_HD(c,i);
        int64_t rows     = kv_ring_rows(c, i, max_t);
        int64_t old_rows = oldK ? kv_ring_rows(c, i, old_max) : 0;
        if (oldK && rows == old_rows) {
            m->K[i] = oldK[i]; m->V[i] = oldV[i];
            oldK[i] = NULL;    oldV[i] = NULL;
        } else {
            m->K[i] = falloc((int64_t)kv * rows * hd);
            m->V[i] = falloc((int64_t)kv * rows * hd);
            for (int h = 0; h < kv && keep; h++) {
                memcpy(m->K[i] + (int64_t)h * rows * hd,
                       oldK[i] + (int64_t)h * old_max * hd, (size_t)keep * hd * sizeof(float));
                memcpy(m->V[i] + (int64_t)h * rows * hd,
                       oldV[i] + (int64_t)h * old_max * hd, (size_t)keep * hd * sizeof(float));
            }
        }
        ring += 2 * (int64_t)kv * rows  * hd * (int64_t)sizeof(float);
        full += 2 * (int64_t)kv * max_t * hd * (int64_t)sizeof(float);
    }
    if (oldK) for (int i = 0; i < c->n_state; i++) { free(oldK[i]); free(oldV[i]); }
    free(oldK); free(oldV);
    if (ring < full)
        fprintf(stderr, "[kv] %.1f MiB (ring buffers on sliding layers; full cache would be %.1f MiB)\n",
                ring/1048576.0, full/1048576.0);

    /* the record describes those same positions, so it survives with them --
     * unless its own allocation fails, in which case reuse simply stops. */
    if (kv_prefix_grow(&m->kvp, max_t, keep)) m->kv_len = keep;
    else                                      m->kv_len = 0;
}

/* greedy generation, olmoe.c-style */
static void generate(Model *m, const int *prompt, int np, int n_new, int *out,
                     const uint8_t *dmel, int naud) {
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    /* DUMP=<path>: every forward's logits (unpadded vocab raw float32 each, in order),
     * for a comparison of two runs (tests/vulkan_engines.sh compares the dense chain's) */
    const char *dp = getenv("DUMP");
    FILE *df = dp && *dp ? fopen(dp, "wb") : NULL;
    float *logit = step_mm(m, prompt, np, 0, NULL, dmel, naud);
    int len = np;
    Cfg *c = &m->c;
    if (m->mtp && n_new > 0) {   /* INK2_MTP: the same greedy tokens through the drafter's blocks */
        int blk[INK2M_MAXB], nblk = 1, fed = np;
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->unpad_vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        if (df) fwrite(logit, sizeof(float), (size_t)c->unpad_vocab, df);
        free(logit); logit = NULL;
        blk[0] = best;
        for (;;) {
            for (int j = 0; j < nblk && len - np < n_new; j++) out[len++] = blk[j];
            if (len - np >= n_new) break;
            const int last = blk[nblk - 1];
            nblk = ink2m_step(m, last, fed, blk); fed += nblk;
        }
        ink2m_report(m);
    }
    for (int s = 0; s < n_new && logit; s++) {
        if (df) fwrite(logit, sizeof(float), (size_t)c->unpad_vocab, df);
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->unpad_vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        free(logit);
        out[len++] = best;
        if (s == n_new - 1) break;
        int one = best;
        logit = step(m, &one, 1, len - 1, NULL);
    }
    if (df) fclose(df);
}

/* ---------- interactive prompt mode: greedy, streaming, stop on eos ---------- */
static void generate_stream(Model *m, Tok *T, const char *prompt, int n_new,
                            const uint8_t *dmel, int naud) {
    Cfg *c = &m->c;
    int cap = (int)strlen(prompt) + 16;
    int *ids = malloc(cap * sizeof(int));
    int np = tok_encode(T, prompt, (int)strlen(prompt), ids, cap);
    if (np <= 0) { fprintf(stderr, "empty prompt after tokenization\n"); return; }
    if (audio_tok_count(m, ids, np) != naud) {
        fprintf(stderr, "audio frames (%d) do not match <|audio|> placeholders (%d)%s\n",
                naud, audio_tok_count(m, ids, np),
                m->audio_norm ? "" : " — snapshot has no audio tensors (audio.safetensors)");
        free(ids); return;
    }
    kv_alloc(m, np + n_new + 8);
    printf("[%d prompt tokens%s] %s", np, naud ? " incl. audio" : "", naud ? "" : prompt);
    fflush(stdout);
    double t0 = now_s(), t1 = 0;
    float *logit = step_mm(m, ids, np, 0, NULL, dmel, naud);
    int len = np;
    char buf[512];
    if (m->mtp && n_new > 0) {   /* INK2_MTP: the drafter's blocks the target keeps (inkling2_mtp.h) */
        int blk[INK2M_MAXB], nblk = 1, fed = np, s = 0, stop = 0;
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->unpad_vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        free(logit); logit = NULL;
        t1 = now_s();
        blk[0] = best;
        while (!stop) {
            for (int j = 0; j < nblk && !stop; j++) {
                if (blk[j] == c->eos) { printf("\n[eos after %d tokens]", s); stop = 1; break; }
                int nb = tok_decode(T, &blk[j], 1, buf, sizeof(buf)-1);
                buf[nb] = 0; fputs(buf, stdout); fflush(stdout);
                len++; s++;
                if (s >= n_new) stop = 1;
            }
            if (stop) break;
            const int last = blk[nblk - 1];
            nblk = ink2m_step(m, last, fed, blk); fed += nblk;
        }
        ink2m_report(m);
    }
    {
        int next_tk = -1;
        int fast_greedy = 0;
#ifdef COLI_CUDA
        fast_greedy = g_cu_chain && !m->mux_rows && !getenv("COLI_LOGIT_DUMP");
#else
        (void)fast_greedy;
#endif
        for (int s = 0; s < n_new && (logit || next_tk >= 0); s++) {
            int best;
            if (next_tk >= 0) {
                best = next_tk;
                next_tk = -1;
            } else {
                best = 0; float bv = logit[0];
                for (int i = 1; i < c->unpad_vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
                free(logit); logit = NULL;
            }
            if (s == 0) t1 = now_s();
            if (best == c->eos) { printf("\n[eos after %d tokens]", s); break; }
            int nb = tok_decode(T, &best, 1, buf, sizeof(buf)-1);
            buf[nb] = 0; fputs(buf, stdout); fflush(stdout);
            int one = best;
            len++;
            if (s == n_new - 1) break;
#ifdef COLI_CUDA
            if (fast_greedy && step_greedy(m, one, len - 1, &next_tk)) continue;
            fast_greedy = 0;
#endif
            logit = step(m, &one, 1, len - 1, NULL);
        }
        free(logit);
    }
    double dt = now_s() - t1;
    int gen = len - np;
    printf("\n[prefill %.1fs | %d tokens in %.1fs = %.2f tok/s | RSS %.1f GB]\n",
           t1 - t0, gen, dt, gen > 1 ? (gen-1)/dt : 0.0, rss_gb());
    /* One line, every engine, one format: `coli tune` sweeps scheduling knobs and
     * needs tokens-and-elapsed to compare candidates. Before this only colibri
     * emitted a parseable throughput line (REPLAY decode), so the tuner was
     * GLM-only and bannered the right model while launching the wrong engine
     * (#898). Printed to stdout, which is what autotune captures.
     * Tokens and seconds, not tok/s: the ratio is derived by the caller at full
     * precision (#852 -- two decimals of tok/s is one significant digit at the
     * rates this engine runs at). */
    printf("TUNE decode: %d tokens in %.3fs\n", gen > 1 ? gen - 1 : gen, dt);
    double wall = now_s() - t0;
#ifdef COLI_METAL
    if (g_metal) {
        uint64_t mok = 0, mfb = 0, mex = 0;
        coli_metal_moe_counts(&mok, &mfb, &mex);
        printf("[metal] %llu MoE blocks on GPU, %llu CPU fallbacks, %llu experts\n",
               (unsigned long long)mok, (unsigned long long)mfb, (unsigned long long)mex);
    }
#endif
    printf("[phases] fill %.1fs | expert-mm %.1fs | shared %.1fs | attn %.1fs | other %.1fs\n",
           m->t_fill, m->t_expert, m->t_shared, m->t_attn,
           wall - m->t_fill - m->t_expert - m->t_shared - m->t_attn);
#ifdef COLI_NPU
    fflush(stdout); ink_npu_report(m, "run");
#endif
#ifdef COLI_VULKAN
    fflush(stdout); ink_vk_report(); ink_vk_tier_report(m, "run"); inkc_report(m);
#elif defined(COLI_CUDA)
    fflush(stdout); ink_vk_tier_report(m, "run");
#endif
#ifdef COLI_CUDA
    ink2cc_report(m);
#endif
    free(ids);
}

/* ---------- serve mode: openai_server.py engine protocol ----------
 * stdin:  SUBMIT <id> <slot> <len> <max_tokens> <temp> <top_p>\n<payload>\n
 *         CANCEL <id>\n
 * stdout: READY sentinel once loaded, then per request a stream of
 *         DATA <id> <size>\n<bytes>\n frames and a final
 *         DONE <id> STAT <tok> <tps> <hit%> <rss> <prompt_tok> <len_limited>\n
 * Byte-identical to colibri.c's serve protocol so the shared openai_server.py
 * gateway drives inkling unchanged (v1: one request at a time; the KV slot arg
 * is accepted but every request re-prefills). */

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static double rng_next(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (double)(g_rng >> 11) / 9007199254740992.0;
}

/* temperature + top-p nucleus sampling; temp<=0 = greedy (the oracle path) */
typedef struct { float p; int i; } PI;
/* ties by index: the candidates above the cutoff then sort exactly as they do inside the full
 * vocabulary, whatever the qsort, so a seeded draw is the full sort's draw (test_inkling_sample) */
static int pi_desc(const void *a, const void *b) {
    const PI *x = (const PI *)a, *y = (const PI *)b;
    if (x->p != y->p) return x->p < y->p ? 1 : -1;
    return (x->i > y->i) - (x->i < y->i);
}
static double ink_nucleus_mass(const PI *rank, int count, double cut, int *kept) {
    double mass = 0;
    *kept = 0;
    while (*kept < count && mass < cut) {
        mass += rank[*kept].p;
        (*kept)++;
    }
    return mass;
}

static int ink_argmax_scalar(const float *logit, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logit[i] > logit[best]) best = i;
    return best;
}

static int ink2_greedy(const float *logit, int n, int check) {
    const int best = argmax_first(logit, n);
    if (check) {
        const int ref = ink_argmax_scalar(logit, n);
        if (best != ref) {
            fprintf(stderr, "[CUDA] inkling2 greedy: selected %d, scalar selected %d\n", best, ref);
            exit(1);
        }
    }
    return best;
}

static int sample_logits_u(const float *logit, int n, float temp, float top_p, double u_rng) {
    coli_logit_dump(logit, n);
#if defined(COLI_CUDA) && defined(__AVX2__)
    if (temp <= 0.f && g_cu_chain == 1 && g_ink2_greedy)
        return ink2_greedy(logit, n, g_ink2_greedy == 2);
#endif
    const int best = ink_argmax_scalar(logit, n);
    if (temp <= 0.f) return best;
    const float max_l = logit[best];
    const float inv_t = 1.f / temp;
    const float cutoff = max_l - 18.f * temp;
    PI stack_c[1024];
    PI *c = stack_c;
    int cap = 1024, m = 0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        float li = logit[i];
        if (li < cutoff) continue;
        if (m == cap) {
            int ncap = cap * 2;
            PI *nc = (c == stack_c) ? (PI *)malloc((size_t)ncap * sizeof(PI)) : (PI *)realloc(c, (size_t)ncap * sizeof(PI));
            if (!nc) { if (c != stack_c) free(c); return best; }
            if (c == stack_c) memcpy(nc, stack_c, (size_t)cap * sizeof(PI));
            c = nc; cap = ncap;
        }
        float p = expf((li - max_l) * inv_t);
        c[m].p = p; c[m].i = i; m++;
        sum += p;
    }
    if (m <= 0) { if (c != stack_c) free(c); return best; }
    /* sorted for every top_p: the draw walks the ranked weights, as the full sort does */
    qsort(c, (size_t)m, sizeof(PI), pi_desc);
    double cut = (top_p > 0.f && top_p < 1.f) ? top_p * sum : sum;
    int k;
    double acc = ink_nucleus_mass(c, m, cut, &k);
    double r = u_rng * acc, run = 0.0;
    int pick = c[0].i;
    for (int i = 0; i < k; i++) { run += c[i].p; if (run >= r) { pick = c[i].i; break; } }
    if (c != stack_c) free(c);
    return pick;
}
static int sample_logits(const float *logit, int n, float temp, float top_p) {
    return sample_logits_u(logit, n, temp, top_p, temp > 0.f ? rng_next() : 0.0);
}

/* REP_PEN, or the engine's default: 1.1 for Inkling, off for Inkling-2. Its tool calls repeat the
 * declaration's tokens (the name, "name", "args", the parameters' keys, <|end_message|>), all of
 * them in the 128 tokens the guard looks at, and with 1.1 a call for a question that needed the
 * tool came out unparsable, or not at all, where the CLI's plain greedy pick wrote it whole. */
static float ink_rep_pen(const Model *m) {
    const char *e = getenv("REP_PEN");
    return e ? (float)atof(e) : m->c.v2 ? 1.0f : 1.1f;
}

/* light repeat guard: recently emitted tokens get their logit divided by pen>1 */
static void apply_rep_penalty(float *logit, int n, const int *hist, int nhist, float pen) {
    if (pen <= 1.f) return;
    for (int i = 0; i < nhist; i++) {
        int t = hist[i];
        if (t < 0 || t >= n) continue;
        logit[t] = logit[t] > 0 ? logit[t] / pen : logit[t] * pen;
    }
}

/* Refuse only a prompt that does not fit the served KV bound (CTX_MAX,
 * default 8192). max_tokens is a ceiling: coli chat's interactive default
 * (16384) used to 400 every turn because 2 + 16384 > 8192. The refusal is
 * the frame the gateway turns into a 400 context_length_exceeded (#506,
 * #1381); free text here reached the client as a 500. One request is served
 * at a time, so the returned buffer is only read before the next call. */
static int ink_ctx_max(void) {
    const char *cm = getenv("CTX_MAX");
    return cm ? atoi(cm) : 8192;
}
/* KV_SLOTS>1: the context of cache slot k. Slot 0 (the main conversation) keeps CTX_MAX; the
 * others KV_SLOT_CTX (default 16384, never above CTX_MAX), so N slots do not each take the whole
 * context's K/V (ink_kv_later, ink_seq_alloc). */
static int ink_slot_ctx(int k) {
    int cm = ink_ctx_max();
    if (g_ink_mux_slots <= 1 || k <= 0) return cm;
    const char *e = getenv("KV_SLOT_CTX");
    int v = e && *e ? atoi(e) : 16384;
    if (v < 64) v = 64;
    return v < cm ? v : cm;
}
/* the context of the request the Model holds now: its slot's */
static int ink_cur_ctx(void) { return ink_slot_ctx(g_ink_mux_slots > 1 ? g_ink_mux_cur : 0); }
static const char *prompt_reject(int np, int want) {
    static char message[128];
    int ctx_max = ink_cur_ctx();
    if (coli_serve_budget(np, want, ctx_max, 0) >= 0) return NULL;
    if (g_ink_mux_slots > 1)
        snprintf(message, sizeof(message),
                 "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d slot=%d",
                 np, want, ctx_max, g_ink_mux_cur);
    else
        snprintf(message, sizeof(message),
                 "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                 np, want, ctx_max);
    return message;
}
/* The same frame where the slot's K/V are the card's alone (ink_kv_card_only) and the card's free
 * memory ends before the slot's context: `capacity` is what the slot can hold now. */
static const char *card_reject(int np, int want, int capacity) {
    static char message[160];
    snprintf(message, sizeof(message),
             "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d slot=%d limit=device_memory",
             np, want, capacity, g_ink_mux_cur);
    return message;
}

typedef struct { char id[64]; int max_tok; float temp, top_p; char *payload; int plen;
                 uint8_t *audio; int alen;
                 int logprobs, pin;
                 float *img; uint64_t img_bytes; int img_rows, img_cols; } SReq;
                 /* raw DMel bytes after the payload; SUBMIT logprobs=k / pin=1; the IMAGE frame
                  * before the SUBMIT (Inkling-2: [rows * cols][tile][tile][3] f32 pixels) */
#define SRV_QMAX 16
static SReq g_q[SRV_QMAX]; static int g_qn = 0;
static const ColiServeWireProfile inkling_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,   /* an IMAGE frame's pixels: 256 tiles of 40 x 40 x 3 f32 are 4.9 MB */
    .max_extension_bytes = 1u << 26,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 0,
    .allow_extension_bytes = 1,
    .allow_prefix_hint = 0,
};

static void serve_request_dispose(SReq *request) {
    if (!request) return;
    free(request->payload);
    free(request->img);
    memset(request, 0, sizeof(*request));
}

/* The IMAGE frame the gateway sends right before its SUBMIT (same id, under one lock): held
 * here until that SUBMIT takes it; another SUBMIT drops it. */
static struct { char id[64]; unsigned char *pix; uint64_t bytes; int rows, cols; } g_ink_img;
static void ink_image_hold(ColiServeCommand *command) {
    free(g_ink_img.pix);
    snprintf(g_ink_img.id, sizeof(g_ink_img.id), "%s", command->id);
    g_ink_img.bytes = command->payload_bytes;
    g_ink_img.rows = command->grid_h; g_ink_img.cols = command->grid_w;
    g_ink_img.pix = coli_serve_command_take_payload(command);
}
static void ink_image_attach(SReq *q) {
    if (g_ink_img.pix && !strcmp(g_ink_img.id, q->id)) {
        q->img = (float *)g_ink_img.pix; q->img_bytes = g_ink_img.bytes;
        q->img_rows = g_ink_img.rows; q->img_cols = g_ink_img.cols;
    } else free(g_ink_img.pix);
    g_ink_img.pix = NULL;
}

/* read one control line (+ payload for SUBMIT). cur_id: request in flight;
 * returns 1 if that request was cancelled, 0 otherwise, -1 on stdin EOF. */
static int serve_read_cmd(FILE *input, FILE *output, const char *cur_id) {
    ColiServeCommand command;
    ColiServeReadResult result=coli_serve_read_command(input,&inkling_wire,&command);
    if(result==COLI_SERVE_READ_EOF) return -1;
    if(result==COLI_SERVE_READ_BAD_FRAME) return -2;
    if(result==COLI_SERVE_READ_NOMEM){
        coli_serve_write_error(output,command.id,"out of memory"); return -2;
    }
    if(result==COLI_SERVE_READ_BAD_REQUEST&&
       command.kind==COLI_SERVE_COMMAND_SUBMIT){
        /* 6th field (optional, backward compatible): DMel byte count appended
         * verbatim after the text payload — frames x mel_bins u8 levels */
        /* SEC: max_tok was the one field nobody validated, and it is the one
         * the context check is built on. prompt_reject() asks
         * `np + want > ctx_max`; a negative `want` makes that sum smaller than
         * np, so the check passes for any prompt length. kv_alloc() is then
         * sized on the same np + max_tok + 8 and comes out shorter than the
         * prompt, and prefill writes past the end of the K/V cache -- a heap
         * overflow whose length and contents both follow from the request.
         *
         * The official gateway forces a positive integer, so this is not
         * reachable through openai_server.py. The SERVE protocol is public and
         * anything bridging it (socat, a custom gateway, a sidecar) exposes it
         * directly, so the check belongs here, next to the one plen already
         * has, rather than in one of its callers. */
        coli_serve_write_error(output,command.id,"bad submit header"); return -2;
    }
    if(result!=COLI_SERVE_READ_OK) return 0;
    if(command.kind==COLI_SERVE_COMMAND_CANCEL){
        int matched=cur_id&&!strcmp(command.id,cur_id);
        coli_serve_command_dispose(&command); return matched;
    }
    if(command.kind==COLI_SERVE_COMMAND_STOP){
        coli_serve_command_dispose(&command); return 0;
    }
    if(command.kind==COLI_SERVE_COMMAND_IMAGE){ ink_image_hold(&command); coli_serve_command_dispose(&command); return 0; }
    if(command.kind==COLI_SERVE_COMMAND_SUBMIT){
        if (g_qn < SRV_QMAX) {
            SReq *q = &g_q[g_qn++];
            snprintf(q->id, sizeof(q->id), "%s", command.id);
            q->max_tok=command.max_tokens; q->temp=command.temperature;
            q->logprobs=command.logprobs; q->pin=command.pin;
            q->top_p=command.top_p; q->plen=(int)command.payload_bytes;
            q->alen=(int)command.extension_bytes;
            q->audio=coli_serve_command_extension(&command);
            q->payload=(char*)coli_serve_command_take_payload(&command);
            ink_image_attach(q);
        } else coli_serve_write_error(output,command.id,"queue full");
    }
    coli_serve_command_dispose(&command);
    return 0;
}

/* HITS rows cols hex: which experts this turn routed, one bit each over the
 * sparse layers (same rows and columns as EMAP), packed 8 per hex pair. Same
 * line colibri.c emits; the Brain tab lights up from it. A turn that routed
 * nothing still reports a bitmap, all zero, so the tab shows THIS turn. */
static void serve_hits(Model *m) {
    Cfg *c = &m->c; int E = c->n_experts;
    if (!m->ehit) ehit_mark(m, -1, -1);
    int nsp = 0;
    for (int i = 0; i < c->n_layers; i++) if (c->sparse[i]) nsp++;
    int nb = (nsp * E + 7) / 8;
    uint8_t *bm = calloc((size_t)nb, 1); int bit = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->sparse[i]) continue;
        for (int e = 0; e < E; e++, bit++)
            if (m->ehit[i][e]) { bm[bit >> 3] |= (uint8_t)(1 << (bit & 7)); m->ehit[i][e] = 0; }
    }
    char *hex = malloc((size_t)nb * 2 + 1); int w = 0;
    for (int b = 0; b < nb; b++) { hex[w++] = "0123456789abcdef"[bm[b] >> 4]; hex[w++] = "0123456789abcdef"[bm[b] & 15]; }
    hex[w] = 0;
    printf("HITS %d %d %s\n", nsp, E, hex);
    fflush(stdout); free(hex); free(bm);
}

/* When a request's prefill began, and the counters then: DONE and PROF report its share. */
typedef struct { double t0, f0, e0, s0, a0; uint64_t h0, m0; } InkReqClock;

/* A request's prompt into the state the Model holds: its tokens and audio, the
 * budget, the prefix reuse and the photos, the prefill and its read-out. 1 with the
 * prompt's ids and the logits after it; 0 when the request ended here, its ERROR
 * written. serve_one and serve_mux start every request here. */
/* A lone request's prompt reads its CANCEL between two layers of the CPU's path
 * (prompt_break.h), with the reader its decode loop uses. The multiplexed loop owns its
 * command stream and reads it between steps. */
static int ink_prompt_poll(ColiPromptBreak *b) {
    while (!b->control && !b->eof && coli_stdin_readable()) {
        int r = serve_read_cmd(stdin, stdout, b->id);
        if (r < 0) b->eof = 1;   /* as the decode loop: it stops at its next read */
        else if (r > 0) b->control = 1;
    }
    return b->control;
}

/* A short request between two turns of the conversation the lone serve holds (park.h): every
 * layer's first K/V rows (a sliding layer's ring rows) and its four convolution states; the
 * next request brings them back, keeps them parked or drops them (ink_park_decide). A reset
 * clears only the convolution states, and a query reads the rows of its own positions, so the
 * conversation's further rows wait untouched. The host's state stays canonical: the chain
 * uploads the rows that came back, and the states. */
static ColiPark g_ink_park;
static ColiParkPart *ink_park_parts(Model *m, int *n_out) {
    Cfg *c = &m->c; int n = 0;
    ColiParkPart *p = malloc(sizeof *p * ((size_t)c->n_state * 6));
    if (!p) { *n_out = 0; return NULL; }
    for (int i = 0; i < c->n_state; i++) {
        int kv = L_KV(c,i), hd = L_HD(c,i), rows = (int)kv_ring_rows(c, i, m->max_t);
        size_t row = (size_t)hd * sizeof(float), hs = (size_t)rows * row;
        p[n++] = coli_park_heads(m->K ? m->K[i] : NULL, row, rows, kv, hs);
        p[n++] = coli_park_heads(m->V ? m->V[i] : NULL, row, rows, kv, hs);
        for (int j = 0; j < 4; j++) p[n++] = coli_park_whole(m->cs[j][i], (size_t)ink_cs_cells(c, j, i) * sizeof(float));
    }
    *n_out = n;
    return p;
}
/* the conversation parked on the device (ink2cc_park_dev_save): g_ink_park holds its tokens and lengths and one
 * empty part, the chain its rows and states */
static int g_ink_park_dev;
static void ink_park_free(Model *m) {
#ifdef COLI_CUDA
    ink2cc_park_dev_drop(m);
#endif
    (void)m;
    g_ink_park_dev = 0;
    coli_park_free(&g_ink_park);
}
static void ink_park(Model *m, int np, int max_tok) {
    int n = m->K && g_ink_mux_slots == 1 ? coli_park_rows_for(&g_ink_park, &m->kvp, m->kv_len, np, max_tok, 16) : 0, k = 0;
    if (!n) return;
#ifdef COLI_CUDA
    if (ink2cc_park_dev_save(m, n)) {
        ColiParkPart none = coli_park_whole(NULL, 0);
        if (coli_park_save(&g_ink_park, &m->kvp, m->kv_len, &none, 1, n)) g_ink_park_dev = 1;
        else ink2cc_park_dev_drop(m);
        return;
    }
    ink2cc_sync_host(m);
#endif
    ColiParkPart *p = ink_park_parts(m, &k);
    if (p) coli_park_save(&g_ink_park, &m->kvp, m->kv_len, p, k, n);
    free(p);
}
static void ink_unpark(Model *m) {
    if (!g_ink_park.on) return;
    if (g_ink_park_dev) {   /* never the host's path: the host holds none of its rows */
#ifdef COLI_CUDA
        ColiParkPart none = coli_park_whole(NULL, 0);
        if (ink2cc_park_dev_ready(m, m->kv_len) &&
            coli_park_restore(&g_ink_park, &m->kvp, &m->kv_len, m->kv_len, 16, &none, 1)) {
            g_ink_park_dev = 0;
            ink2cc_park_dev_restore(m);
            return;
        }
#endif
        ink_park_free(m);
        return;
    }
    int k = 0;
    const int n = g_ink_park.n;   /* the rows that come back: the chain uploads them */
    (void)n;
    ColiParkPart *p = ink_park_parts(m, &k);
    if (p && coli_park_restore(&g_ink_park, &m->kvp, &m->kv_len, m->kv_len, 16, p, k)) {
#ifdef COLI_VULKAN
        inkc_host_wrote(m, 0);      /* the convolution states go up again */
        inkc_cpu_step(m, 0, n);     /* and the rows of positions [0, n), the ones that came back */
#endif
#ifdef COLI_CUDA
        ink2cc_host_wrote(m, 0); ink2cc_cpu_step(m, 0, n);
#endif
    } else ink_park_free(m);
    free(p);
}
/* the next request decides a conversation the last one parked (park.h, #2703): back, kept or
 * dropped; a request with audio takes the state from its start, so it drops it */
static void ink_park_decide(Model *m, const int *ids, int np, int max_tok, int audio) {
    int d = audio ? (g_ink_park.on ? -1 : 0) : coli_park_decide(&g_ink_park, &m->kvp, ids, np, max_tok, 16);
    if (d > 0) ink_unpark(m);
    else if (d < 0) ink_park_free(m);
}

/* ---- every prompt read, kept by content for later requests (prefix_store.h) -----------------
 * Most layers attend a sliding window kept as a ring and every layer carries short convolutions:
 * neither can be wound back, so the slot resumes only from the end of what it holds (or a pin,
 * whose global rows must still be in the slot). An agent's new conversation on the same system
 * prompt read its whole prompt again; so did a conversation back after another took the slot. The
 * store keeps the global layers' K/V rows in blocks named by their tokens, shared by every prompt
 * that starts with them, and checkpoints of the rest (the sliding layers' rings, every layer's four
 * convolution banks) where a prompt's messages start (<|message_system|>, <|message_user|>,
 * <|message_model|>, <|message_tool|>) and where a turn ends. A request takes the deepest checkpoint
 * its prompt starts with when it reaches further than the slot. COLI_PREFIX_STORE=0 or
 * COLI_KV_PREFIX=0 off; COLI_PREFIX_STORE_MB, COLI_PREFIX_STORE_BLOCK as on qwen36. Not for audio,
 * a pin or a read-out. */
#include "prefix_store.h"
static ColiPrefixStore g_ink_ps;
static int g_ink_ps_init;
static int ink_ps_on(void) {
    if (!g_ink_ps_init) {
        const char *e = getenv("COLI_KV_PREFIX");
        g_ink_ps_init = 1;
        coli_ps_init_env(&g_ink_ps, e && *e == '0', compat_mem_available_gb() * 1024.0);
    }
    return g_ink_ps.on;
}
/* the store's budget, decided when the engine plans its RAM: a tier's host pool leaves it (ram_later). None
 * under the CUDA chain's KV_SLOTS, whose K/V is on the card alone (no host rows to keep) */
static size_t ink_ps_plan(void) {
#ifdef COLI_CUDA
    if (g_ink2cc_q8) return 0;
#endif
    ink_ps_on();
    return g_ink_ps.on ? g_ink_ps.budget : 0;
}
/* the global layers' K and V rows, head by head */
static int ink_ps_parts(Model *m, ColiPsPart *parts) {
    Cfg *c = &m->c; int n = 0;
    for (int i = 0; i < c->n_state; i++) {
        const int rows = kv_ring_rows(c, i, m->max_t);
        if (!m->K || !m->V || rows != m->max_t) continue;   /* a ring: the checkpoint's */
        const int kv = L_KV(c, i), hd = L_HD(c, i);
        const size_t row = (size_t)hd * sizeof(float), hs = (size_t)rows * row;
        parts[n++] = (ColiPsPart){m->K[i], row, rows, kv, hs, 1};
        parts[n++] = (ColiPsPart){m->V[i], row, rows, kv, hs, 1};
    }
    return n;
}
typedef struct { InkPinState *cs; float **rk, **rv; int n_layers; } InkPsState;
static void ink_ps_state_free(void *v) {
    InkPsState *x = (InkPsState *)v;
    if (!x) return;
    ink_pin_state_free(x->cs);
    for (int i = 0; i < x->n_layers; i++) { if (x->rk) free(x->rk[i]); if (x->rv) free(x->rv[i]); }
    free(x->rk); free(x->rv); free(x);
}
/* the convolution banks (a pin's state) and the sliding layers' rings */
static InkPsState *ink_ps_state_save(Model *m, size_t *bytes) {
    Cfg *c = &m->c; const int L = c->n_state;
    InkPsState *x = (InkPsState *)calloc(1, sizeof *x);
    if (!x) return NULL;
    x->n_layers = L;
    int ok = (x->cs = ink_pin_state_save(m, NULL)) != NULL && (x->rk = (float **)calloc((size_t)L, sizeof(float *))) &&
             (x->rv = (float **)calloc((size_t)L, sizeof(float *)));
    *bytes = sizeof *x;
    for (int i = 0; ok && i < L; i++) {
        *bytes += (size_t)ink_cs_cells(c, 0, i) * 2 * sizeof(float) + (size_t)ink_cs_cells(c, 2, i) * 2 * sizeof(float);
        const int rows = kv_ring_rows(c, i, m->max_t);
        if (rows == m->max_t) continue;
        const size_t rb = (size_t)L_KV(c, i) * rows * L_HD(c, i) * sizeof(float);
        ok = (x->rk[i] = (float *)malloc(rb)) && (x->rv[i] = (float *)malloc(rb));
        if (!ok) break;
        memcpy(x->rk[i], m->K[i], rb); memcpy(x->rv[i], m->V[i], rb);
        *bytes += 2 * rb;
    }
    if (!ok) { ink_ps_state_free(x); return NULL; }
    return x;
}
/* ids[0, P) as the Model holds them now, with its rings and banks (a chain's step leaves them on the
 * host too) */
static void ink_ps_save(Model *m, const int *ids, int P) {
    if (!ink_ps_on() || P < g_ink_ps.B || m->kvp.tainted || m->kv_len != P || !m->K) return;
#ifdef COLI_CUDA
    ink2cc_sync_host(m);
#endif
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)2 * m->c.n_state * sizeof *parts + 1);
    if (!parts) return;
    const int np = ink_ps_parts(m, parts);
    size_t sb = 0;
    InkPsState *st = ink_ps_state_save(m, &sb);
    if (st) coli_ps_save(&g_ink_ps, ids, P, parts, np, st, sb, ink_ps_state_free, compat_mem_available_gb() * 1024.0);
    free(parts);
}
/* The deepest prefix the store holds of ids[0, np), when it reaches past `held` positions: its rows,
 * rings and banks put back, the record and the chain told. The positions now held; 0 when nothing. */
static int ink_ps_take(Model *m, const int *ids, int np, int held) {
    if (!ink_ps_on() || np < 2 || !m->K) return 0;
    Cfg *c = &m->c;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)2 * c->n_state * sizeof *parts + 1);
    if (!parts) return 0;
    const int nparts = ink_ps_parts(m, parts);
    if (!coli_ps_layout(&g_ink_ps, parts, nparts)) { free(parts); return 0; }
    ColiPsHit h;
    const int P = coli_ps_lookup(&g_ink_ps, ids, np, np - 1, 1, &h);
    const InkPsState *x = P > 0 && h.ck >= 0 ? (const InkPsState *)g_ink_ps.ck[h.ck].state : NULL;
    if (P <= held + coli_ps_min_gain(&g_ink_ps) || !x || x->n_layers != c->n_state || !coli_ps_parts_hold(parts, nparts, P)) {
        coli_ps_hit_free(&h); free(parts); return 0;
    }
    coli_ps_load(&g_ink_ps, &h, parts, nparts);
    free(parts);
    ink_pin_state_restore(m, x->cs);
    for (int i = 0; i < c->n_state; i++) {
        const int rows = kv_ring_rows(c, i, m->max_t);
        if (rows == m->max_t || !x->rk[i]) continue;
        const size_t rb = (size_t)L_KV(c, i) * rows * L_HD(c, i) * sizeof(float);
        memcpy(m->K[i], x->rk[i], rb); memcpy(m->V[i], x->rv[i], rb);
    }
    m->kv_len = P;
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp, ids, 0, P);
#ifdef COLI_VULKAN
    inkc_host_wrote(m, 0);      /* the convolution banks go up again */
    inkc_cpu_step(m, 0, P);     /* and the rows of positions [0, P) */
#endif
#ifdef COLI_CUDA
    ink2cc_host_wrote(m, 0); ink2cc_cpu_step(m, 0, P);
#endif
    if (getenv("INK_PREFIX_LOG") || getenv("COLI_PREFIX_LOG")) {
        fprintf(stderr, "[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d and a checkpoint; the slot held %d)\n",
                P, np, h.depth, g_ink_ps.B, held);
        fflush(stderr);
    }
    coli_ps_hit_free(&h);
    return P;
}
/* where a prompt read from `from` keeps checkpoints (coli_ps_marks): where its messages start */
static int ink_ps_marks(const Tok *T, const int *ids, int np, int from, int *marks) {
    static int opens[4], nopen = -1;
    if (nopen < 0) {
        static const char *names[] = {"<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"};
        nopen = 0;
        for (size_t o = 0; o < sizeof names / sizeof *names; o++)
            for (int k = 0; k < T->nsp; k++)
                if (T->sp[k].len == (int)strlen(names[o]) && !memcmp(T->sp[k].str, names[o], (size_t)T->sp[k].len)) { opens[nopen++] = T->sp[k].id; break; }
    }
    if (!nopen || !ink_ps_on()) return 0;
    return coli_ps_marks(ids, np, from, g_ink_ps.B, opens, nopen, marks);
}

/* The ERROR of a request the chain could not step where the K/V are the card's alone
 * (ink_kv_card_only): there is no CPU step to fall to, so the request ends, with the chain's
 * reason, at the `tokens` its slot holds; the other slots go on. */
static void ink_refuse_error(const char *id, int slot, int tokens) {
    char message[400];
    const char *why = "the chain declined the step";
#ifdef COLI_CUDA
    why = g_ink2cc_why;
#endif
    snprintf(message, sizeof(message), "DEVICE_REFUSED slot=%d tokens=%d: %s; KV_SLOTS=%d keeps the K/V on the card "
                                       "alone, so the request ends here", slot, tokens, why, g_ink_mux_slots);
    fprintf(stderr, "[serve] %s: %s\n", id, message);
    coli_serve_write_error(stdout, id, message);
}

/* defer (serve_mux): a plain text prompt is not read here; 1 with *defer its first position to
 * read and *logit_out NULL, the multiplexed loop reads it a chunk a turn (ink_mux_read).
 * may_wait (serve_mux, KV parking): 2, nothing written, when the slot's K/V cannot have the room
 * the request asks for now (its parked K/V cannot come back, or it would be clamped): the
 * request waits for another to end (ink_mux_admit) */
static int ink_serve_start(Model *m, Tok *T, SReq *q, int **ids_out, int *np_out, float **logit_out,
                           InkReqClock *clk, int lone, int *defer, int may_wait) {
#ifdef COLI_VULKAN
    if (m->c.v2) ink2c_retry(m);   /* a chain that stopped with the device alive comes back (vkc_chain_retry) */
#endif
    Cfg *c = &m->c;
    int cap = q->plen + 16;
    int *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(T, q->payload, q->plen, ids, cap);
    if (np <= 0) { coli_serve_write_error(stdout,q->id,"empty prompt"); free(ids); return 0; }
    int ctx_max = ink_cur_ctx();   /* KV_SLOTS: this slot's (KV_SLOT_CTX past slot 0) */
#ifdef COLI_CUDA
    /* its K/V on the card alone: what the card can hold of it now, idle slots' K/V parked or given back
     * for it. The shared pool (ink2cc_pool_on) backs the prompt and its first rows only, the rest as the
     * request goes (ink2cc_grow_room): max_tokens is not clamped to the card's room at its start. */
    {
        const int want_ctx = q->max_tok > ctx_max - np ? ctx_max : np + q->max_tok;
        const int pool = ink_kv_card_only() && ink2cc_pool_on();
        const int back = pool && np + INK2CC_AHEAD < want_ctx ? np + INK2CC_AHEAD : want_ctx;
        const int reach = ink2cc_admit_ctx(m, ctx_max, back);
        if (may_wait && (ink2cc_parked(ink2cc_cur()) || reach < back)) { free(ids); return 2; }
        if (ink2cc_parked(ink2cc_cur())) ink2cc_park_drop(m, ink2cc_cur(), "the card has no room for it");
        if (!pool || reach < back) ctx_max = reach;   /* no pool, or its prompt has no room: clamped as before */
    }
#else
    (void)may_wait;
#endif
    int budget = coli_serve_budget(np, q->max_tok, ctx_max, q->logprobs > 0);
    if (budget < 0) {
        const char *bad = ctx_max < ink_cur_ctx() ? card_reject(np, q->max_tok, ctx_max) : prompt_reject(np, q->max_tok);
        coli_serve_write_error(stdout,q->id,bad ? bad : "CONTEXT_EXCEEDED");
        free(ids); return 0;
    }
    if (budget < q->max_tok) {
        fprintf(stderr, "[serve] max_tokens %d clamped to %d (context %d - prompt %d); %s\n",
                q->max_tok, budget, ctx_max, np,
                ctx_max < ink_cur_ctx() ? "the card's free memory holds no more of this slot's K/V"
                                        : "raise CTX_MAX (KV_SLOT_CTX past slot 0) for longer answers");
        q->max_tok = budget;
    }
#ifdef COLI_CUDA
    {   /* the slot's K/V grown to this request now, so no step of it finds the card full for them
         * (the chain's scratch is not reserved here: a step that cannot grow it is refused, ink_mux_refuse) */
        int held = 0;
        const int pool = ink_kv_card_only() && ink2cc_pool_on();
        if (!ink2cc_admit(m, pool && q->max_tok > INK2CC_AHEAD ? np + INK2CC_AHEAD + 8 : np + q->max_tok + 8, &held)) {
            const char *bad = card_reject(np, q->max_tok, held);
            fprintf(stderr, "[serve] %s: the device refused the slot's K/V: %s\n", q->id, bad);
            coli_serve_write_error(stdout, q->id, bad);
            free(ids); return 0;
        }
    }
#endif
    /* audio: every <|audio|> placeholder must have exactly one DMel frame */
    int naud = q->alen / m->c.mel_bins;
    if (q->alen % m->c.mel_bins != 0 || audio_tok_count(m, ids, np) != naud) {
        char message[256];
        snprintf(message,sizeof(message),
                 "audio frames (%d) do not match <|audio|> placeholders (%d)%s",
                 naud,audio_tok_count(m,ids,np),
                 m->audio_norm?"":" — snapshot has no audio tensors");
        coli_serve_write_error(stdout,q->id,message); free(ids); return 0;
    }
    /* Inkling-2's image: the vision tower's rows, one per image placeholder, which step_mm puts
     * in place of their embeddings. Like audio it taints the prefix record (the placeholders are
     * the same tokens whatever the picture) and keeps the pins and the prefix store out. */
    int nimg = 0;
    if (q->img) {
        const Ink2Vision *v = m->vis;
        char message[256];
        if (!v) { coli_serve_write_error(stdout, q->id, "this snapshot has no vision tower"); free(ids); return 0; }
        const int tile = v->patch * v->merge;
        nimg = q->img_rows * q->img_cols;
        int placeholders = 0;
        for (int i = 0; i < np; i++) placeholders += ids[i] == v->image_tok;
        if ((uint64_t)nimg * tile * tile * 3 * sizeof(float) != q->img_bytes || placeholders != nimg) {
            snprintf(message, sizeof(message), "image of %dx%d tiles (%llu bytes) for %d placeholders",
                     q->img_rows, q->img_cols, (unsigned long long)q->img_bytes, placeholders);
            coli_serve_write_error(stdout, q->id, message); free(ids); return 0;
        }
        double tv = now_s();
        free(m->img);
        m->img = falloc((int64_t)nimg * c->hidden);
        ink2_vision_image(v, q->img, q->img_rows, q->img_cols, m->img);
        m->img_n = nimg; m->img_next = 0;
        fprintf(stderr, "[inkling2] image: %dx%d tokens through the vision tower in %.2fs\n", q->img_rows, q->img_cols, now_s() - tv);
    }
    const int media = naud > 0 || nimg > 0;
    /* a conversation the last request parked: back, kept or dropped, before kv_alloc grows the cache */
    if (lone) ink_park_decide(m, ids, np, q->max_tok, media);
    else ink_park_free(m);
    /* KV PREFIX REUSE (#639 for GLM; this engine re-prefilled every turn).
     * A chat client resends the whole transcript each turn, so turn N used to
     * re-process turns 1..N-1 from scratch — the cost of a message grew with
     * the conversation, and every replayed position pulled its experts off
     * disk again. When this prompt begins with the sequence the state already
     * holds, that state IS the state at that position: keep it and prefill
     * only the tail.
     *
     * Requirements, all necessary:
     *   - kv_alloc must not have grown (it frees the K/V fed[] describes), so
     *     the reuse decision is taken AFTER it
     *   - at least one new token, since the state cannot be rewound
     *   - no audio on either side: every audio frame carries the same token id,
     *     so ids alone cannot tell two different clips apart
     * Either the reused positions are token-identical or nothing is reused;
     * the emitted tokens are unchanged in both cases. */
    {   /* planned (g_ink_kv_plan_t): the whole context at once, where the RAM holds it (coli_kv_plan_host) */
        int want = np + q->max_tok + 8;
        if (g_ink_kv_plan_t > want) {
            double b = 0;
            for (int i = 0; i < m->c.n_state; i++) b += 2.0 * L_KV(&m->c, i) * L_HD(&m->c, i) * 4.0 * kv_ring_rows(&m->c, i, g_ink_kv_plan_t);
            if (coli_kv_plan_host(b * (g_ink_mux_slots > 1 ? g_ink_mux_slots : 1), compat_mem_available_gb() * 1e9)) want = g_ink_kv_plan_t;
        }
        kv_alloc(m, want);
    }
    /* naud>0 taints this turn before the comparison, not after: a request that
     * brings its own audio must not match a text-only state either. */
    if (media) kv_prefix_taint(&m->kvp);
    int reuse = kv_prefix_reuse(&m->kvp, ids, np);
    /* La fotografia si prova sempre, non solo quando il riuso vivo fallisce:
     * altrimenti la prima opzione trova ancora lo stato del prompt, passa dal
     * riuso normale e il suo primo token resta senza predittore. */
    g_pin_use_logit = 0; g_pin_logit = NULL;
    if (!media) {
        /* Il piu profondo degli scatti valido per questo prompt. Uno scatto le
         * cui righe K/V non ci sono piu si butta e si riprova col precedente,
         * invece di rinunciare e rifare tutto da zero. */
        int s = coli_pin_best(&g_pins, ids, np);
        while (s >= 0) {
            ColiPin *k = &g_pins.slot[s];
            if (kv_prefix_holds(&m->kvp, k->ids, k->len)) {
                ink_pin_state_restore(m, (const InkPinState *)k->state);
                kv_prefix_clear(&m->kvp);
                kv_prefix_record(&m->kvp, k->ids, 0, k->len);
                m->kv_len = k->len;
                reuse = k->len;
                g_pin_logit = k->logit; g_pin_use_logit = k->logit != NULL;
                coli_pin_touch(&g_pins, s);
                break;
            }
            k->len = 0;
            s = coli_pin_best(&g_pins, ids, np);
        }
    }
    /* the prompt the store holds further than the slot does: another conversation's on the same
     * system prompt, this one's before another took the slot (ink_ps_take) */
    const int ps_plain = !media && q->logprobs == 0 && !q->pin;
    int ps_got = 0;
    if (ps_plain) { ps_got = ink_ps_take(m, ids, np, reuse); if (ps_got) { reuse = ps_got; g_pin_use_logit = 0; g_pin_logit = NULL; } }
    g_echo_k = q->logprobs; g_echo_id = q->id; g_echo_tok = T;
    if (getenv("INK_PREFIX_LOG") && !ps_got) {
        /* Report the decision either way, with the reason when it is no. "It
         * did not get faster" is otherwise indistinguishable from "reuse is not
         * wired up", both for a user and for the CI gate. */
        if (reuse)
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens (%.0f%%)\n",
                    reuse, np, 100.0 * reuse / np);
        else
            fprintf(stderr, "[PREFIX] no reuse: held=%d cap=%d prompt=%d%s%s\n",
                    m->kvp.len, m->kvp.cap, np,
                    m->kvp.tainted ? " tainted" : "",
                    (m->kvp.len > 0 && m->kvp.len < np) ? " (diverged)" : "");
        fflush(stderr);
    }
    if (!reuse && lone && !media) ink_park(m, np, q->max_tok);   /* a short request keeps the conversation (ink_park_decide) */
    if (!reuse) state_reset(m);
    clk->t0 = now_s();
    clk->h0 = m->hits; clk->m0 = m->miss;
    /* per-turn phase snapshot for the PROF line (timers accumulate globally) */
    clk->f0 = m->t_fill; clk->e0 = m->t_expert; clk->s0 = m->t_shared; clk->a0 = m->t_attn;
    /* `reuse` is the ABSOLUTE position of the first fresh token: attention and
     * the KV slots are position-indexed, so this has to be the real offset. */
    if (defer && ps_plain && reuse < np) {
        g_echo_k = 0; g_echo_id = NULL;
        *defer = reuse; *ids_out = ids; *np_out = np; *logit_out = NULL;
        return 1;
    }
    ColiPromptBreak brk = { .poll = ink_prompt_poll, .id = q->id };
    int chain = 0;   /* a chain runs its layers on the device and is not stopped inside */
#ifdef COLI_VULKAN
    chain = g_vk_chain != 0;
#endif
    float *logit = NULL;
    int whole_steps = 0;   /* stopped between two segments: the state is the prompt read so far */
    if (lone && chain && q->logprobs == 0 && !media) {
        /* a chain is not stopped inside its forward: the prompt goes in segments, checked
         * between them, each a whole step (its rings and banks as complete as any step's) */
        int seg = coli_prompt_segment_rows(2048);
        whole_steps = 1;
        int marks[2], nm = ps_plain ? ink_ps_marks(T, ids, np, reuse, marks) : 0, mk = 0;   /* each kept (ink_ps_save) */
        for (int at = reuse; at < np; ) {
            if (coli_prompt_poll(&brk)) { free(logit); logit = NULL; break; }
            if (mk < nm && at == marks[mk]) { ink_ps_save(m, ids, at); mk++; }
            const int end = mk < nm ? marks[mk] : np;
            int n = end - at < seg ? end - at : seg;
            g_coli_prompt_break = &brk;   /* and between the chain's chunks inside the step */
            float *next = step_mm(m, ids + at, n, at, NULL, NULL, 0);
            g_coli_prompt_break = NULL;
            free(logit); logit = next;
            if (!next) { whole_steps = 0; break; }   /* stopped inside a step */
            at += n;
        }
    } else {
        if (lone && !chain && q->logprobs == 0) g_coli_prompt_break = &brk;
        int at = reuse, cut = 0;
        if (ps_plain) {   /* in pieces where its messages start, the state there kept (ink_ps_save) */
            int marks[2], nm = ink_ps_marks(T, ids, np, reuse, marks);
            for (int k = 0; k < nm; k++) {
                float *lo = step_mm(m, ids + at, marks[k] - at, at, NULL, NULL, 0);
                if (!lo) { cut = 1; break; }
                free(lo);
                at = marks[k];
                ink_ps_save(m, ids, at);
            }
        }
        logit = cut ? NULL : step_mm(m, ids + at, np - at, at, NULL, q->audio, naud);
        g_coli_prompt_break = NULL;
    }
    free(m->img); m->img = NULL; m->img_n = m->img_next = 0;   /* read with the prompt, or not at all */
    if (!logit) {
        /* stopped inside a forward: the sliding layers' rings and the convolution banks hold
         * part of this prompt, so the state starts over and the next request reads its prompt
         * whole; between two segments it is the prompt read so far */
        if (!whole_steps) state_reset(m);
        coli_prompt_break_log(1, whole_steps ? m->kvp.len : 0, np);
        g_echo_k = 0; g_echo_id = NULL;
        if (g_ink_step_refused) {   /* not stopped: the chain declined a step of it (ink_kv_card_only) */
            g_ink_step_refused = 0;
            ink_refuse_error(q->id, g_ink_mux_cur, m->kvp.len);
        } else coli_serve_write_error(stdout, q->id, "CANCELLED");
        free(ids);
        return 0;
    }
    if (ps_plain && ink_ps_on() && m->kv_len == np && np - reuse >= g_ink_ps.B)
        ink_ps_save(m, ids, np);   /* the prompt's end: the next turn resumes here when its history drops this turn's reasoning */
    if (q->pin && logit && !media) {
        coli_pin_pool_init(&g_pins, c->unpad_vocab);
        ColiPin *k = coli_pin_store(&g_pins, ids, np, logit);
        if (k) {
            InkPinState *st = ink_pin_state_save(m, (InkPinState *)k->state);
            if (st) { k->state = st; fprintf(stderr, "[PIN] scatto a %d token\n", np); }
            else    { k->len = 0; }          /* senza stato lo scatto e' una bugia */
            fflush(stderr);
        }
    }
    g_echo_k = 0; g_echo_id = NULL;   /* la lettura riguarda il prefill, non la decodifica */
    *ids_out = ids; *np_out = np; *logit_out = logit;
    {
        double prefill_ms = (now_s() - clk->t0) * 1000.0;
        if (prefill_ms < 0.001) prefill_ms = 0.001;
        printf("PREFILL %s %d %d %.3f\n", q->id, np - reuse, reuse, prefill_ms);
        fflush(stdout);
    }
    return 1;
}

static int serve_one(Model *m, Tok *T, SReq *q) {
    Cfg *c = &m->c;
    int *ids = NULL, np = 0; float *logit = NULL; InkReqClock clk;
    if (!ink_serve_start(m, T, q, &ids, &np, &logit, &clk, 1, NULL, 0)) return 0;
    double t0 = clk.t0;
    uint64_t h0 = clk.h0, m0 = clk.m0;
    double f0 = clk.f0, e0 = clk.e0, s0 = clk.s0, a0 = clk.a0;
    int forwards = 1;                      /* il prefill e' il primo forward */
    int len = np, gen = 0, limited = 1, cancelled = 0;
    char buf[512];
    /* repetition-penalty history: prompt tail + emitted tokens, ring of 128 */
    float rep = ink_rep_pen(m);
    int hist[128], nhist = 0;
    for (int i = (np > 128 ? np - 128 : 0); i < np; i++) hist[nhist++] = ids[i];
    if (m->mtp && q->temp <= 0.f && rep == 1.f && q->logprobs == 0 && !m->mux_rows && q->max_tok > 0) {
        /* INK2_MTP, a greedy request: the target's token, then the drafter's blocks it keeps
         * (inkling2_mtp.h); each block's tokens go out in order */
        int blk[INK2M_MAXB], nblk = 1, fed = np, stop = 0;
        blk[0] = sample_logits(logit, c->unpad_vocab, 0.f, 1.f);
        free(logit); logit = NULL;
        while (!stop) {
            for (int j = 0; j < nblk && !stop; j++) {
                const int tk = blk[j];
                if (tk == c->eos) { limited = 0; stop = 1; break; }
                int nb = tok_decode(T, &tk, 1, buf, sizeof(buf)-1);
                coli_serve_write_data(stdout,q->id,buf,(size_t)nb);
                gen++; len++;
                while (coli_stdin_readable()) {
                    int r = serve_read_cmd(stdin, stdout, q->id);
                    if (r < 0) { free(ids); return -1; }
                    if (r > 0) { cancelled = 1; limited = 0; }
                }
                if (cancelled || gen >= q->max_tok) stop = 1;
            }
            if (stop) break;
            const int last = blk[nblk - 1];
            nblk = ink2m_step(m, last, fed, blk); fed += nblk; forwards++;
        }
    } else {
        int fast_greedy = 0;
#ifdef COLI_CUDA
        fast_greedy = (q->temp <= 0.f && rep == 1.f && q->logprobs == 0 && !m->mux_rows && g_cu_chain && !ink2cc_single_path() && !getenv("COLI_LOGIT_DUMP"));
#endif
        int next_tk = -1;
        for (int s = 0; s < q->max_tok && !cancelled; s++) {
            int tk;
            char lptail[1024]; lptail[0] = 0;
            if (next_tk >= 0) {
                tk = next_tk;
                next_tk = -1;
            } else {
                apply_rep_penalty(logit, c->unpad_vocab, hist, nhist, rep);
                tk = sample_logits(logit, c->unpad_vocab, q->temp, q->top_p);
                if (q->logprobs > 0) coli_logprob_tail(lptail, sizeof lptail, logit, c->unpad_vocab, tk, q->logprobs);
                free(logit); logit = NULL;
            }
            if (tk == c->eos) { limited = 0; break; }
            if (!fast_greedy) {
                if (nhist < 128) hist[nhist++] = tk;
                else { memmove(hist, hist+1, 127*sizeof(int)); hist[127] = tk; }
            }
            int nb = tok_decode(T, &tk, 1, buf, sizeof(buf)-1);
            if (q->logprobs > 0) coli_serve_write_data_lp(stdout,q->id,buf,(size_t)nb,lptail);
            else coli_serve_write_data(stdout,q->id,buf,(size_t)nb);
            gen++; len++;
            while (coli_stdin_readable()) {
                int r = serve_read_cmd(stdin, stdout, q->id);
                if (r < 0) {
#ifdef COLI_CUDA
                    ink2cc_flush_books(m);
#endif
                    free(ids);
                    return -1;
                }
                if (r > 0) { cancelled = 1; limited = 0; }
            }
            if (cancelled || s == q->max_tok - 1) break;
#ifdef COLI_CUDA
            if (fast_greedy && step_greedy(m, tk, len - 1, &next_tk)) { forwards++; continue; }
            fast_greedy = 0;
            m->ink2_serve_decode = 1;
#endif
            logit = step(m, &tk, 1, len - 1, NULL); forwards++;
#ifdef COLI_CUDA
            m->ink2_serve_decode = 0;
#endif
        }
    }
#ifdef COLI_CUDA
    ink2cc_flush_books(m);
#endif
    free(logit);
    double dt = now_s() - t0;
    double tot = (double)(m->hits - h0 + m->miss - m0);
    ColiServeDone done={gen,dt>0?gen/dt:0.0,
                        tot?100.0*(m->hits-h0)/tot:0.0,rss_gb(),np,limited};
    char done_line[256];
    int done_bytes=coli_serve_format_done(done_line,sizeof(done_line),q->id,&done);
    if(done_bytes>0) fwrite(done_line,1,(size_t)done_bytes,stdout);
    /* PROF: per-turn phase timings for the dashboard (gateway schema — we map
     * expert_wait -> shared-expert compute, lm_head folded into 0). */
    printf("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %d\n", dt, np, gen,
           m->t_fill - f0, m->t_shared - s0, m->t_expert - e0, m->t_attn - a0, 0.0, forwards);
    fflush(stdout);
    /* the conversation as the turn left it, for its next turn after another took the slot (one of
     * COLI_PARK_MIN tokens at least) */
    if (q->logprobs == 0 && !q->pin && !m->kvp.tainted) {
        const char *mn = getenv("COLI_PARK_MIN");
        const int least = mn && atoi(mn) > 0 ? atoi(mn) : 1024;
        if (m->kv_len >= least && m->kvp.len == m->kv_len) ink_ps_save(m, m->kvp.fed, m->kv_len);
    }
#ifdef COLI_NPU
    ink_npu_report(m, "turn");
#endif
#ifdef COLI_VULKAN
    ink_vk_report(); ink_vk_tier_report(m, "turn"); inkc_report(m);
#elif defined(COLI_CUDA)
    ink_vk_tier_report(m, "turn");
#endif
#ifdef COLI_CUDA
    ink2cc_report(m);
#endif
    serve_hits(m);
    free(ids);
    return 0;
}

/* ---------- dashboard protocol (HWINFO / TIERS / EMAP) ----------
 * Same stdout lines colibri.c emits for the web dashboard; the gateway parses
 * them and the Brain/Profiling pages render live expert-tier state. */
static void serve_hwinfo(Model *m) {
    char cpu[256] = ""; int cores = 0; double rt = 0, ra = 0;
    FILE *ci = fopen("/proc/cpuinfo", "r");
    if (ci) { char ln[256];
        while (fgets(ln, sizeof(ln), ci)) if (!strncmp(ln, "model name", 10)) {
            char *p = strchr(ln, ':'); if (p) { p++; while (*p == ' ') p++;
            int n = (int)strlen(p); if (n > 0 && p[n-1] == '\n') p[--n] = 0;
            snprintf(cpu, sizeof(cpu), "%s", p); } break; }
        fclose(ci); }
#ifdef _SC_NPROCESSORS_ONLN
    cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    FILE *mi = fopen("/proc/meminfo", "r");
    if (mi) { char ln[256]; double v = 0;
        while (fgets(ln, sizeof(ln), mi)) {
            if (sscanf(ln, "MemTotal: %lf", &v) == 1) rt = v/1e6;
            if (sscanf(ln, "MemAvailable: %lf", &v) == 1) ra = v/1e6;
        } fclose(mi); }
    if (rt <= 0.0 || ra <= 0.0) {
        double t2 = 0, a2 = 0;
        compat_meminfo_gb(&t2, &a2);
        if (rt <= 0.0) rt = t2;
        if (ra <= 0.0) ra = a2;
    }
#ifdef _WIN32
    if (cores <= 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        cores = (int)si.dwNumberOfProcessors;
    }
#endif
#ifdef __APPLE__
    if (!cpu[0]) {
        size_t sl = sizeof(cpu);
        if (sysctlbyname("machdep.cpu.brand_string", cpu, &sl, NULL, 0)) cpu[0] = 0;
    }
#endif
    int ngpu = 0; double vram = 0;
    const char *gpu = "";
#ifdef COLI_CUDA
    if (g_cuda) { ngpu = 1; vram = ink_cuda_free_bytes()/1e9; gpu = "CUDA device"; }
#endif
    (void)m;
    printf("HWINFO %d %.1f %.1f %d %.1f %s|%s\n", cores, rt, ra, ngpu, vram, cpu[0]?cpu:"unknown", gpu);
    fflush(stdout);
}

static void serve_tiers_emap(Model *m) {
    Cfg *c = &m->c; int E = c->n_experts;
    int nsp = 0, filled = 0;
    for (int i = 0; i < c->n_layers; i++) if (c->sparse[i]) { nsp++; filled += m->cache[i].n; }
    int64_t I = c->moe_inter, D = c->hidden;
    int64_t slotb = m->xq ? m->rb13*2*I + m->rb2*D + (m->ns13+m->ns2)*4
                  : m->quant_bits ? 3*I*D + (2*I+D)*4 : 3*I*D*4;
    printf("TIERS 0 %d %d 0.00 %.2f\n", filled, nsp*E - filled, filled*(double)slotb/1e9);
    /* EMAP: 1 byte/expert hex — tier(2b: 0=disk 1=RAM 2=Vulkan device)<<6 | heat(6b: log2 usage) */
    char *hex = malloc((size_t)nsp*E*2 + 1); int w = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->sparse[i]) continue;
        for (int e = 0; e < E; e++) {
            Slot *resident = slot_indexed(m, i, e);
            int tier = resident && resident->filled;
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
            if (XT(resident)(i, e)) tier = 2;   /* on the device */
#endif
            uint32_t u = m->eusage[i] ? m->eusage[i][e] : 0;
            int heat = 0; while (u) { heat++; u >>= 1; } if (heat > 63) heat = 63;
            int b = (tier << 6) | heat;
            hex[w++] = "0123456789abcdef"[b >> 4];
            hex[w++] = "0123456789abcdef"[b & 15];
        }
    }
    hex[w] = 0;
    printf("EMAP %d %d %s\n", nsp, E, hex);
    fflush(stdout); free(hex);
}

/* ---- several conversations at once (KV_SLOTS>1) -------------------------------
 * The gateway's cache slots, each a conversation with a state of its own (InkSeq).
 * A SUBMIT on a free slot waits until its conversation has room on the device (ink_mux_room),
 * then starts through ink_serve_start on that slot's state: its prefix reuse and photos work
 * as a lone serve's, a plain prompt is read a chunk a turn between the decode steps. Then
 * every step picks the next token of each active request and runs one forward over a row of
 * each: the matrices and the experts are read once for all of them. A request's frames are a
 * lone request's; they interleave by id. As alone, CANCEL ends a request with DONE and STOP is
 * not read. */

typedef struct {
    SReq q;
    int active, cancel, limited, forwards;
    int reading, at, reuse, nm, mk, marks[2];   /* a prompt read a chunk a turn (ink_mux_read): the next position */
    int pend;                   /* the drafter's last token sent and not fed yet (ink_mux_mtp), -1 none */
    int *ids, np, gen;
    float *lo;                  /* the logits the next pick reads (NULL when next_tk is pre-sampled) */
    int has_tk, next_tk;        /* pre-sampled next token (skips per-step falloc+memcpy in serve_mux) */
    char lptail[1024];          /* pre-computed logprob tail when q.logprobs > 0 and has_tk */
    int hist[128], nhist;       /* the repetition penalty's history, as serve_one keeps it */
    InkReqClock clk;
    int waiting, slot; unsigned long long wseq, wait_ends;   /* queued: waiting for a place / K/V room, in arrival order */
    double wait_t0;
    double starve_t0;           /* the pool: since when it sits the steps out, no room to grow its K/V (0: it steps) */
    int paused;                 /* the pool: its K/V parked in host RAM while it waits (serve_mux's no-deadlock rule) */
} InkMuxReq;

static void ink_mux_emit_prefill_line(const InkMuxReq *t) {
    double prefill_ms = (now_s() - t->clk.t0) * 1000.0;
    if (prefill_ms < 0.001) prefill_ms = 0.001;
    printf("PREFILL %s %d %d %.3f\n", t->q.id, t->np - t->reuse, t->reuse, prefill_ms);
    fflush(stdout);
}

static InkMuxReq *g_ink_mux_rq;   /* serve_mux's requests, one a slot */
static int ink_mux_slot_idle(int k) { return g_ink_mux_rq && !g_ink_mux_rq[k].active; }
static unsigned long long g_ink_mux_ends;   /* requests ended: a queued one tries again after one */
static int g_ink_mux_starved, g_ink_mux_paused;   /* the pool: slots that sat the last step out, running or paused
                                                  * (their K/V parked); no queued request starts meanwhile */
/* INK2_KV_WAIT_MS (default 600000): how long a request waits for room on the card, queued or sitting out */
static double ink_kv_wait_s(void) {
    static double w = -1;
    if (w < 0) { const char *e = getenv("INK2_KV_WAIT_MS"); w = (e && *e ? atof(e) : 600000.0) / 1000.0; if (w < 0) w = 0; }
    return w;
}

static void ink_mux_bind(Model *m, int slot) {
    if (g_ink_mux_cur == slot) return;
    if (g_ink_mux_cur >= 0) ink_seq_swap(m, &g_ink_mux_seq[g_ink_mux_cur]);
    if (slot >= 0) ink_seq_swap(m, &g_ink_mux_seq[slot]);
    g_ink_mux_cur = slot;
#ifdef COLI_CUDA
    ink2cc_mux_enter(m, slot);   /* its place's arrays the chain's (-1: the chain's back into their place) */
#endif
#ifdef COLI_VULKAN
    ink2c_mux_enter(m, slot);
#endif
}
/* KV_SLOTS on a chain: can slot's conversation start now with its state on the device? It waits otherwise, the
 * running ones keeping their places and speed (a step with one conversation short of a place would run on the CPU).
 * The CUDA chain's Q8 slots size a request against the card when it starts instead (ink2cc_admit). */
static int ink_mux_room(Model *m, int slot) {
#ifdef COLI_CUDA
    if (g_cu_chain) return ink2cc_mux_room(m, slot);
#endif
#ifdef COLI_VULKAN
    if (g_vk_chain) return ink2c_mux_room(m, slot);
#endif
    (void)m; (void)slot; return 1;
}
/* a request's slot free again (its place may go to a waiting one) */
static void ink_mux_free(InkMuxReq *r) {
    if (g_ink_mux_busy && r->slot >= 0 && r->slot < g_ink_mux_slots) g_ink_mux_busy[r->slot] = 0;
}

/* A request's end, as serve_one ends one. */
static void ink_mux_finish(Model *m, InkMuxReq *r) {
    free(r->lo); r->lo = NULL; free(r->ids); r->ids = NULL; r->active = 0; r->has_tk = 0;
    ink_mux_free(r);
    g_ink_mux_ends++;
#ifdef COLI_CUDA
    ink2cc_touch(r->slot);   /* the LRU of KV parking: the slot was used until now */
#endif
    if (r->cancel) r->limited = 0;
    double dt = now_s() - r->clk.t0;
    double tot = (double)(m->hits - r->clk.h0 + m->miss - r->clk.m0);
    ColiServeDone done = {r->gen, dt > 0 ? r->gen/dt : 0.0,
                          tot ? 100.0*(m->hits - r->clk.h0)/tot : 0.0, rss_gb(), r->np, r->limited};
    char done_line[256];
    int done_bytes = coli_serve_format_done(done_line, sizeof(done_line), r->q.id, &done);
    if (done_bytes > 0) fwrite(done_line, 1, (size_t)done_bytes, stdout);
    printf("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %d\n", dt, r->np, r->gen,
           m->t_fill - r->clk.f0, m->t_shared - r->clk.s0, m->t_expert - r->clk.e0, m->t_attn - r->clk.a0,
           0.0, r->forwards);
    fflush(stdout);
    ink2m_report_reset(m);
    serve_hits(m);
}
/* The pool: a request that cannot grow its K/V (serve_mux's no-deadlock rule) ends where it stands,
 * as at max_tokens (finish length); its slot keeps its K/V, which another request's room may park. */
static void ink_mux_room_end(Model *m, InkMuxReq *r, const char *why) {
    fprintf(stderr, "[serve] %s on slot %d ends at %d tokens (finish length): no room on the card to grow its K/V (%s)\n",
            r->q.id, r->slot, r->np + r->gen, why);
    r->starve_t0 = 0; r->paused = 0; r->limited = 1;
    ink_mux_finish(m, r);
}
/* The pool: 1 when request r's slot has room for its next step (ink2cc_grow_room grows its K/V,
 * idle slots parked for it); a paused one comes back only once no running slot waits for room. */
static int ink_mux_grow_room(Model *m, InkMuxReq *r) {
#ifdef COLI_CUDA
    if (r->cancel || r->gen >= r->q.max_tok) return 1;   /* ink_mux_pick ends it */
    if (r->paused && g_ink_mux_starved) return 0;
    if (!ink2cc_grow_room(m, r->slot)) return 0;
    if (r->paused) {
        r->paused = 0;
        fprintf(stderr, "[serve] %s on slot %d resumes at %d tokens, its K/V back on the card\n", r->q.id, r->slot, r->np + r->gen);
    }
#else
    (void)m; (void)r;
#endif
    return 1;
}
/* The pool: request r waits with its K/V parked in host RAM (ink2cc_park_slot), 0 when it cannot */
static int ink_mux_pause(Model *m, InkMuxReq *r) {
#ifdef COLI_CUDA
    if (!ink2cc_park_slot(m, r->slot)) return 0;
    r->paused = 1;
    fprintf(stderr, "[serve] %s on slot %d paused at %d tokens: an older request waits for room; its K/V parked in "
                    "host RAM until there is\n", r->q.id, r->slot, r->np + r->gen);
    return 1;
#else
    (void)m; (void)r;
    return 0;
#endif
}
/* A request the chain could not step (ink_refuse_error, slot its slot) ends as a CANCEL while its prompt is
 * read ends one; its slot keeps the state it had before the step. */
static void ink_mux_refuse(Model *m, InkMuxReq *r, int slot) {
    (void)m;
    g_ink_step_refused = 0;
    g_ink_mux_ends++;
    ink_refuse_error(r->q.id, slot, r->reading ? r->at : r->np + r->gen - 1);
    free(r->lo); r->lo = NULL; free(r->ids); r->ids = NULL;
    r->active = r->reading = r->has_tk = 0;
    ink_mux_free(r);
}

/* The next token of an active request, as serve_one's loop picks and sends it: 1
 * with the token when the request goes on, 0 when it ended. */
static int ink_mux_pick(Model *m, Tok *T, InkMuxReq *r, float rep, int *tk_out) {
    Cfg *c = &m->c;
    if (r->cancel || r->gen >= r->q.max_tok) { ink_mux_finish(m, r); return 0; }
    int tk;
    char lptail[1024]; lptail[0] = 0;
    if (r->has_tk) {
        tk = r->next_tk; r->has_tk = 0;
        if (r->q.logprobs > 0) snprintf(lptail, sizeof lptail, "%s", r->lptail);
    } else {
        apply_rep_penalty(r->lo, c->unpad_vocab, r->hist, r->nhist, rep);
        tk = sample_logits(r->lo, c->unpad_vocab, r->q.temp, r->q.top_p);
        if (r->q.logprobs > 0) coli_logprob_tail(lptail, sizeof lptail, r->lo, c->unpad_vocab, tk, r->q.logprobs);
        free(r->lo); r->lo = NULL;
    }
    if (tk == c->eos) { r->limited = 0; ink_mux_finish(m, r); return 0; }
    if (r->nhist < 128) r->hist[r->nhist++] = tk;
    else { memmove(r->hist, r->hist + 1, 127*sizeof(int)); r->hist[127] = tk; }
    char buf[512];
    int nb = tok_decode(T, &tk, 1, buf, sizeof(buf)-1);
    if (r->q.logprobs > 0) coli_serve_write_data_lp(stdout, r->q.id, buf, (size_t)nb, lptail);
    else coli_serve_write_data(stdout, r->q.id, buf, (size_t)nb);
    r->gen++;
    if (r->gen >= r->q.max_tok) { ink_mux_finish(m, r); return 0; }
    *tk_out = tk; return 1;
}

/* The next chunk of a slot's prompt (INK_MUX_CHUNK rows; by default 256 while another slot decodes, 2048 when
 * none does, so a lone prompt reads in wide steps), the slot bound: a whole step each, cut where the prefix
 * store keeps the state (ink_ps_marks), so the decoding slots step between two chunks of a long prompt. 1 when
 * the prompt is read (r->lo its logits), -1 when the chain declined the chunk and the K/V are the card's alone
 * (the request is refused, ink_mux_refuse). */
static int ink_mux_read(Model *m, InkMuxReq *r, int solo_prefill) {
    static int env_chunk = -1;
    if (env_chunk < 0) { const char *e = getenv("INK_MUX_CHUNK"); env_chunk = e && atoi(e) > 0 ? atoi(e) : 0; }
    const int chunk = env_chunk > 0 ? env_chunk : (solo_prefill ? 2048 : 256);
    if (r->mk < r->nm && r->at == r->marks[r->mk]) { ink_ps_save(m, r->ids, r->at); r->mk++; }
    const int end = r->mk < r->nm ? r->marks[r->mk] : r->np;
    const int n = end - r->at < chunk ? end - r->at : chunk;
    float *lo = step_mm(m, r->ids + r->at, n, r->at, NULL, NULL, 0);
    if (!lo && g_ink_step_refused) return -1;
    if (!lo) { fprintf(stderr, "[serve] a prompt chunk did not run\n"); exit(1); }
    r->at += n;
    if (r->at < r->np) { free(lo); return 0; }
    r->lo = lo;
    return 1;
}

/* A token of an active request out, as ink_mux_pick sends it (greedy, no logprobs): 1 when the
 * request goes on, 0 when it ended. */
static int ink_mux_emit(Model *m, Tok *T, InkMuxReq *r, int tk) {
    if (r->cancel || r->gen >= r->q.max_tok) { ink_mux_finish(m, r); return 0; }
    if (tk == m->c.eos) { r->limited = 0; ink_mux_finish(m, r); return 0; }
    if (r->nhist < 128) r->hist[r->nhist++] = tk;
    else { memmove(r->hist, r->hist + 1, 127*sizeof(int)); r->hist[127] = tk; }
    char buf[512];
    int nb = tok_decode(T, &tk, 1, buf, sizeof(buf)-1);
    coli_serve_write_data(stdout, r->q.id, buf, (size_t)nb);
    r->gen++;
    if (r->gen >= r->q.max_tok) { ink_mux_finish(m, r); return 0; }
    return 1;
}
/* INK2_MTP on the chain while one slot alone decodes (its slot bound): a greedy request's tokens a
 * draft-and-verify step at a time, as serve_one's. The step's last token goes out and stays
 * unfed (r->pend): the next turn feeds it, through the drafter again, or as a multiplexed row
 * when another slot has a request by then. 0 when the request ended. */
static int ink_mux_mtp_ok(Model *m, const InkMuxReq *r, float rep) {
    int on = 0;
#ifdef COLI_VULKAN
    if (g_vk_chain && g_ink2mc) on = 1;
#endif
#ifdef COLI_CUDA
    /* from position 128 on: the verify's rows are a lone decode step's bits there (ink2cc_verify) */
    if (g_cu_chain && g_ink2mcc) on = r->np + r->gen - 1 >= 128;
#endif
    return m->mtp && on && r->q.temp <= 0.f && rep == 1.f && r->q.logprobs == 0 && !r->reading;
}
static int ink_mux_mtp(Model *m, Tok *T, InkMuxReq *r) {
    if (r->has_tk) {
        const int tk = r->next_tk; r->has_tk = 0;
        if (!ink_mux_emit(m, T, r, tk)) return 0;
        r->pend = tk;
    } else if (r->lo) {
        const int tk = sample_logits(r->lo, m->c.unpad_vocab, 0.f, 1.f);
        free(r->lo); r->lo = NULL;
        if (!ink_mux_emit(m, T, r, tk)) return 0;
        r->pend = tk;
    }
    if (r->cancel) { ink_mux_finish(m, r); return 0; }
    int blk[INK2M_MAXB];
    const int nb = ink2m_step(m, r->pend, r->np + r->gen - 1, blk);
    if (g_ink_step_refused) { ink_mux_refuse(m, r, r->slot); return 0; }   /* not the drafter's end of text: no step ran */
    r->pend = -1; r->forwards++;
    for (int j = 0; j < nb; j++) if (!ink_mux_emit(m, T, r, blk[j])) return 0;
    r->pend = blk[nb - 1];
    return 1;
}

/* Drain ready SUBMIT / CANCEL / IMAGE commands from stdin (blocking only when block!=0). A SUBMIT waits for
 * its start (serve_mux, the oldest first), CANCEL ends a waiting one at once. */
static void ink_mux_drain_cmds(InkMuxReq *rq, int n, int *input_eof, int block, unsigned long long *wclock) {
    while (!*input_eof && (block || coli_stdin_readable())) {
        block = 0;
        ColiServeCommand command;
        ColiServeReadResult result = coli_serve_read_command(stdin, &inkling_wire, &command);
        if (result == COLI_SERVE_READ_EOF || result == COLI_SERVE_READ_BAD_FRAME) { *input_eof = 1; break; }
        if (result == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, command.id, "out of memory"); *input_eof = 1; break; }
        if (result == COLI_SERVE_READ_BAD_REQUEST) {
            if (command.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, command.id, "bad submit header");
            coli_serve_command_dispose(&command);
            continue;
        }
        if (result == COLI_SERVE_READ_OK) {
            if (command.kind == COLI_SERVE_COMMAND_CANCEL) {
                for (int i = 0; i < n; i++) if (rq[i].active && !strcmp(rq[i].q.id, command.id)) rq[i].cancel = 1;
                for (int i = 0; i < n; i++) if (rq[i].waiting && !strcmp(rq[i].q.id, command.id)) {   /* before it started */
                    coli_serve_write_error(stdout, rq[i].q.id, "CANCELLED");
                    free(rq[i].q.payload); rq[i].q.payload = NULL; free(rq[i].q.img); rq[i].q.img = NULL; rq[i].waiting = 0;
                }
            } else if (command.kind == COLI_SERVE_COMMAND_IMAGE) {
                ink_image_hold(&command);
            } else if (command.kind == COLI_SERVE_COMMAND_SUBMIT) {
                if (command.slot < 0 || command.slot >= n) coli_serve_write_error(stdout, command.id, "invalid cache slot");
                else if (rq[command.slot].active || rq[command.slot].waiting) coli_serve_write_error(stdout, command.id, "SLOT_BUSY");
                else {
                    InkMuxReq *t = &rq[command.slot];
                    memset(t, 0, sizeof *t);
                    t->pend = -1;
                    snprintf(t->q.id, sizeof(t->q.id), "%s", command.id);
                    t->q.max_tok = command.max_tokens; t->q.temp = command.temperature;
                    t->q.logprobs = command.logprobs; t->q.pin = command.pin;
                    t->q.top_p = command.top_p; t->q.plen = (int)command.payload_bytes;
                    t->q.alen = (int)command.extension_bytes;
                    t->q.audio = coli_serve_command_extension(&command);
                    t->q.payload = (char *)coli_serve_command_take_payload(&command);
                    ink_image_attach(&t->q);
                    t->slot = command.slot; t->waiting = 1; t->wseq = ++*wclock;
                    t->wait_t0 = now_s(); t->wait_ends = ~0ull;   /* it starts when it has a place / K/V room */
                }
            }
            coli_serve_command_dispose(&command);
        }
    }
}

/* The waiting requests that find a place (or pool K/V room) start, the oldest first.
 * The pool's queue (INK2_KV_WAIT_MS, default 600000; 0 or INK2_KV_POOL=0 off): one that cannot have
 * its slot's K/V room waits while another request runs, tried again each time one ends, and the ones
 * after it wait behind it. Past INK2_KV_WAIT_MS, or with nothing else running, it starts with what there is. */
static void ink_mux_admit(Model *m, Tok *T, InkMuxReq *rq, int n, int *waits, int *active) {
    const double wait_s = ink_kv_wait_s();
    int queue = wait_s > 0 && ink_kv_card_only();
#ifdef COLI_CUDA
    queue = queue && ink2cc_pool_on();
#endif
    for (;;) {
        int k = -1;
        for (int i = 0; i < n; i++) if (rq[i].waiting && (k < 0 || rq[i].wseq < rq[k].wseq)) k = i;
        if (k < 0) return;
        if (!ink_mux_room(m, rq[k].slot)) {
            if (!(*waits)++) fprintf(stderr, "[inkling] KV_SLOTS=%d: a conversation waits for a place on the device (the others "
                                             "keep theirs and their speed; it starts when one of them ends)\n", n);
            return;
        }
        InkMuxReq *t = &rq[k];
        const int may_wait = queue && *active > 0 && !t->cancel && now_s() - t->wait_t0 < wait_s;
        /* nothing ended since its last try, or a running slot sits out for room (it goes first) */
        if (may_wait && (t->wait_ends == g_ink_mux_ends || g_ink_mux_starved || g_ink_mux_paused)) return;
        ink_mux_bind(m, t->slot);
        int at = -1;
        int ok = ink_serve_start(m, T, &t->q, &t->ids, &t->np, &t->lo, &t->clk, 0, &at, may_wait);
        if (ok == 2) {
            if (t->wait_ends == ~0ull)
                fprintf(stderr, "[serve] %s waits for room on the card for slot %d's K/V (%d requests running)\n",
                        t->q.id, t->slot, *active);
            t->wait_ends = g_ink_mux_ends;
            return;
        }
        if (t->wait_ends != ~0ull)
            fprintf(stderr, "[serve] %s waited %.1f s for room for slot %d's K/V%s\n", t->q.id, now_s() - t->wait_t0,
                    t->slot, may_wait ? "" : " (INK2_KV_WAIT_MS reached or nothing else running: as much as there is)");
        t->waiting = 0;
        free(t->q.payload); t->q.payload = NULL; t->q.audio = NULL;
        free(t->q.img); t->q.img = NULL;
        if (ok) {
            t->active = 1; t->limited = 1; t->forwards = 1; (*active)++;
            if (g_ink_mux_busy) g_ink_mux_busy[t->slot] = 1;
            for (int i = (t->np > 128 ? t->np - 128 : 0); i < t->np; i++) t->hist[t->nhist++] = t->ids[i];
            if (!t->lo) {   /* its prompt a chunk a turn, between the decode steps */
                t->reading = 1; t->at = at; t->reuse = at; t->mk = 0;
                t->nm = ink_ps_marks(T, t->ids, t->np, at, t->marks);
            }
        }
    }
}

/* S rows' logits (lo, S * V) to each row's pre-sampled next token */
static void ink_mux_sample(InkMuxReq *rq, const int *who, int S, float *lo, int V, float rep) {
    double *us = alloca((size_t)S * sizeof(double));
    for (int s = 0; s < S; s++) us[s] = rq[who[s]].q.temp > 0.f ? rng_next() : 0.0;
    #pragma omp parallel for schedule(static) if(S >= 4)
    for (int s = 0; s < S; s++) {
        InkMuxReq *t = &rq[who[s]];
        float *row_lo = lo + (int64_t)s * V;
        if (rep > 1.f) apply_rep_penalty(row_lo, V, t->hist, t->nhist, rep);
        int tk = sample_logits_u(row_lo, V, t->q.temp, t->q.top_p, us[s]);
        t->lptail[0] = 0;
        if (t->q.logprobs > 0) coli_logprob_tail(t->lptail, sizeof t->lptail, row_lo, V, tk, t->q.logprobs);
        t->next_tk = tk; t->has_tk = 1;
        t->forwards++;
    }
}

static void serve_mux(Model *m, Tok *T) {
    int n = g_ink_mux_slots, V = m->c.unpad_vocab, input_eof = 0;
    InkMuxReq *rq = calloc((size_t)n, sizeof *rq);
    unsigned char *busy = calloc((size_t)n, 1);
    InkRow *rows = malloc((size_t)n * sizeof *rows);
    int *tok = malloc((size_t)n * sizeof(int)), *who = malloc((size_t)n * sizeof(int));
#ifdef COLI_CUDA
    const int D = m->c.hidden;
    float *x_buf = falloc((int64_t)n * D);
    if (!x_buf) { fprintf(stderr, "[serve] out of memory\n"); exit(1); }
#endif
    if (!rq || !busy || !rows || !tok || !who) { fprintf(stderr, "[serve] out of memory\n"); exit(1); }
    g_ink_mux_rq = rq; g_ink_mux_busy = busy;
    unsigned long long wclock = 0; int waits = 0;
    float rep = ink_rep_pen(m);
    unsigned long long steps = 0, nrows = 0, mtp_steps = 0;
    int rr_read = 0;
    fprintf(stderr, "[inkling] serving %d conversations at once (KV_SLOTS; slot 0 %d tokens, the others %d)\n",
            n, ink_slot_ctx(0), ink_slot_ctx(1));
#ifdef COLI_CUDA
    ink2cc_slots_report(m);   /* the CUDA chain's Q8 slots: what the card can hold of those */
    ink2cc_mux_init(m);       /* else each conversation's state on the card while there is room (places) */
#endif
#ifdef COLI_VULKAN
    ink2c_mux_init(m);        /* the same on the Vulkan device */
#endif
    for (;;) {
        int active = 0; for (int i = 0; i < n; i++) active += rq[i].active || rq[i].waiting;
        /* Drain all ready SUBMIT/CANCEL/IMAGE commands before stepping so bursts batch into one forward */
        ink_mux_drain_cmds(rq, n, &input_eof, !active, &wclock);
        int nrun = 0; for (int i = 0; i < n; i++) nrun += rq[i].active;
        ink_mux_admit(m, T, rq, n, &waits, &nrun);
        active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        if (!active) {
            int waiting = 0; for (int i = 0; i < n; i++) waiting += rq[i].waiting;
            if (input_eof && !waiting) break;
            continue;
        }
        int S = 0, ended = 0;
        for (int i = 0; i < n; i++) if (rq[i].active && rq[i].reading && rq[i].cancel) {   /* as a lone prompt's CANCEL */
            coli_prompt_break_log(1, rq[i].at, rq[i].np);
            coli_serve_write_error(stdout, rq[i].q.id, "CANCELLED");
            free(rq[i].ids); rq[i].ids = NULL; rq[i].active = rq[i].reading = 0;
            ink_mux_free(&rq[i]);
            g_ink_mux_ends++;
        }
        int nact = 0, solo = -1;
        for (int i = 0; i < n; i++) if (rq[i].active) { nact++; solo = i; }
        if (g_ink_mux_starved) {   /* the pool, oldest first: a running slot sat the last step out for room,
                                    * so the newest running request newer than it pauses, its K/V parked in host
                                    * RAM, one a step (slot 0, the main conversation, never pauses and goes first) */
            double t_old = 1e300;
            InkMuxReq *nw = NULL;
            for (int i = 0; i < n; i++)
                if (rq[i].active && rq[i].starve_t0 > 0 && !rq[i].paused && (i == 0 ? -1.0 : rq[i].clk.t0) < t_old)
                    t_old = i == 0 ? -1.0 : rq[i].clk.t0;
            for (int i = 1; i < n; i++)
                if (rq[i].active && !rq[i].reading && !rq[i].paused && rq[i].starve_t0 == 0 && rq[i].clk.t0 > t_old &&
                    (!nw || rq[i].clk.t0 > nw->clk.t0)) nw = &rq[i];
            if (nw && ink_mux_pause(m, nw)) { nw->starve_t0 = now_s(); g_ink_mux_paused++; }
        }
        int nsat = 0;   /* the pool: slots that sit this step out, no room to grow their K/V (ink_mux_grow_room) */
        if (nact == 1 && ink_mux_mtp_ok(m, &rq[solo], rep) && ink_mux_grow_room(m, &rq[solo])) {   /* one slot alone: the drafter (INK2_MTP) */
            if (rq[solo].starve_t0 > 0) {
                fprintf(stderr, "[serve] %s on slot %d steps again after %.2f s out\n", rq[solo].q.id, solo, now_s() - rq[solo].starve_t0);
                rq[solo].starve_t0 = 0;
            }
            ink_mux_bind(m, solo);
            if (!ink_mux_mtp(m, T, &rq[solo])) ended = 1;
            mtp_steps++;
        } else
        for (int i = 0; i < n; i++) if (rq[i].active && !rq[i].reading) {
            int tk;
            if (!ink_mux_grow_room(m, &rq[i])) {   /* its token kept for a step with room */
                if (rq[i].starve_t0 == 0) {
                    rq[i].starve_t0 = now_s();
                    fprintf(stderr, "[serve] %s on slot %d sits out at %d tokens: no room on the card to grow its K/V now\n",
                            rq[i].q.id, i, rq[i].np + rq[i].gen);
                }
                nsat++;
                continue;
            }
            if (rq[i].starve_t0 > 0) {
                fprintf(stderr, "[serve] %s on slot %d steps again after %.2f s out\n", rq[i].q.id, i, now_s() - rq[i].starve_t0);
                rq[i].starve_t0 = 0;
            }
            if (rq[i].pend >= 0) {   /* the drafter's last token, sent: fed as this step's row */
                if (rq[i].cancel) { ink_mux_finish(m, &rq[i]); ended = 1; continue; }
                tk = rq[i].pend; rq[i].pend = -1;
            } else if (!ink_mux_pick(m, T, &rq[i], rep, &tk)) { ended = 1; continue; }
            rows[S] = (InkRow){&g_ink_mux_seq[i], rq[i].np + rq[i].gen - 1}; tok[S] = tk; who[S] = i; S++;
        }
        if (nsat) {   /* the pool, no deadlock: a request out past INK2_KV_WAIT_MS ends (finish length); when no
                       * slot stepped and no prompt is read beside them, the newest of two or more out pauses (its
                       * K/V parked in host RAM, back once no running slot waits), one alone out ends */
            int reading = 0, timed = 0, out = 0;
            InkMuxReq *v = NULL, *pv = NULL;
            for (int i = 0; i < n; i++) reading |= rq[i].active && rq[i].reading;
            for (int i = 0; i < n; i++) if (rq[i].active && rq[i].starve_t0 > 0) {
                if (now_s() - rq[i].starve_t0 >= ink_kv_wait_s()) { ink_mux_room_end(m, &rq[i], "INK2_KV_WAIT_MS reached"); timed++; }
                else if (rq[i].paused) { if (!pv) pv = &rq[i]; }
                else { out++; if (!v || v == &rq[0] || rq[i].clk.t0 > v->clk.t0) v = &rq[i]; }   /* slot 0 last */
            }
            if (!S && !reading && !timed) {
                if (out >= 2 && ink_mux_pause(m, v)) {}
                else if (out >= 1) { ink_mux_room_end(m, v, "the card holds no more of its K/V with every other request off it"); timed++; }
                else if (pv && !g_ink_mux_starved) { ink_mux_room_end(m, pv, "nothing else runs and its K/V cannot come back"); timed++; }
            }
            ended |= timed > 0;
        }
        g_ink_mux_starved = g_ink_mux_paused = 0;   /* for the next step's paused slots and the queue */
        for (int i = 0; i < n; i++) if (rq[i].active && rq[i].starve_t0 > 0) { if (rq[i].paused) g_ink_mux_paused++; else g_ink_mux_starved++; }
        if (S) {
            ink_mux_bind(m, -1);   /* every conversation parked: the rows read theirs */
            int handled = 0;
#ifdef COLI_CUDA
            if (g_ink2cc_q8 && g_cu_chain && m->c.v2 && !ink2cc_step_fault()) {   /* the Q8 slots, every row in one forward */
                for (int s = 0; s < S; s++) {
                    wt_row_f32(m->embed, (int64_t)tok[s] * D, x_buf + (int64_t)s * D, D);
                    if (m->embed_norm) rmsnorm_row(x_buf + (int64_t)s * D, x_buf + (int64_t)s * D, m->embed_norm, D, m->c.eps);
                }
                int all_greedy = (rep <= 1.f);
                for (int s = 0; s < S && all_greedy; s++) {
                    const InkMuxReq *t = &rq[who[s]];
                    if (t->q.temp > 0.f || t->q.logprobs > 0) all_greedy = 0;
                }
                m->mux_rows = rows;
                int picked[64];
                const float *lo_ro = NULL;
                if (all_greedy && ink2cc_forward_mux(m, x_buf, S, picked, NULL)) {
                    for (int s = 0; s < S; s++) {
                        rows[s].seq->kv_len = rows[s].pos + 1;
                        kv_prefix_record(&rows[s].seq->kvp, tok + s, rows[s].pos, 1);
                        InkMuxReq *t = &rq[who[s]];
                        t->next_tk = picked[s]; t->has_tk = 1; t->forwards++;
                        static int mux_trace = -1;   /* INK2_MTP_TRACE=1, beside inkling2_mtp.h's; read once, not a getenv a token */
                        if (mux_trace < 0) { const char *e = getenv("INK2_MTP_TRACE"); mux_trace = e && *e == '1'; }
                        if (S == 1 && mux_trace)
                            fprintf(stderr, "[mux] t %d tok %d\n", rows[s].pos, picked[s]);
                    }
                    handled = 1;
                } else if (ink2cc_forward_mux(m, x_buf, S, NULL, &lo_ro)) {
                    for (int s = 0; s < S; s++) {
                        rows[s].seq->kv_len = rows[s].pos + 1;
                        kv_prefix_record(&rows[s].seq->kvp, tok + s, rows[s].pos, 1);
                    }
                    ink_mux_sample(rq, who, S, (float *)lo_ro, V, rep);
                    handled = 1;
                }
                m->mux_rows = NULL;
            }
#endif
            if (!handled && ink_kv_card_only()) {   /* the chain declined the step: no K/V on the host for ink_step_rows */
                for (int s = 0; s < S; s++) ink_mux_refuse(m, &rq[who[s]], who[s]);
                ended = handled = 1;
            }
            if (!handled) {
                float *lo = NULL;
#ifdef COLI_CUDA
                if (g_cu_chain) {   /* on the card, each row on its conversation's place; else the CPU's path */
                    lo = falloc((int64_t)S * V);
                    if (!ink2cc_mux_step(m, rows, tok, S, lo)) { free(lo); lo = NULL; ink2cc_mux_host(m, rows, S, 0); }
                }
#endif
#ifdef COLI_VULKAN
                if (!lo && g_vk_chain) {   /* the same on the Vulkan device */
                    lo = falloc((int64_t)S * V);
                    if (!ink2c_mux_step(m, rows, tok, S, lo)) { free(lo); lo = NULL; }
                }
#endif
                if (!lo) {
                    lo = ink_step_rows(m, rows, tok, S);
#ifdef COLI_CUDA
                    ink2cc_mux_host(m, rows, S, 1);   /* the host's state the newer one for these conversations */
#endif
#ifdef COLI_VULKAN
                    ink2c_mux_host(m, rows, S);
#endif
                }
                ink_mux_sample(rq, who, S, lo, V, rep);
                free(lo);
            }
            steps++; nrows += (unsigned long long)S;
        }
        /* then one chunk of one prompt being read (round robin), its slot bound */
        int any_dec = 0;   /* a slot decoding: the prompt's chunk stays short */
        for (int j = 0; j < n && !any_dec; j++) if (rq[j].active && !rq[j].reading) any_dec = 1;
        for (int k = 0; k < n; k++) {
            int i = (rr_read + k) % n;
            if (!rq[i].active || !rq[i].reading || rq[i].cancel) continue;
            ink_mux_bind(m, i);
            const int rd = ink_mux_read(m, &rq[i], !any_dec);
            if (rd < 0) { ink_mux_refuse(m, &rq[i], i); ended = 1; }
            else if (rd) { rq[i].reading = 0; ink_mux_emit_prefill_line(&rq[i]); }
            rr_read = i + 1;
            break;
        }
        if (ended) {
#ifdef COLI_VULKAN
            ink_vk_report(); ink_vk_tier_report(m, "turn"); inkc_report(m);
#endif
#ifdef COLI_CUDA
            ink_vk_tier_report(m, "turn"); ink2cc_report(m);
#endif
            serve_tiers_emap(m);
        }
    }
    fprintf(stderr, "[inkling] KV_SLOTS=%d: %llu decode steps, %llu rows (%.2f a step), %llu drafter steps of one slot alone\n",
            n, steps, nrows, steps ? (double)nrows / (double)steps : 0.0, mtp_steps);
#ifdef COLI_CUDA
    ink2cc_pool_report();
    ink2cc_mux_report(m);
    free(x_buf);
#endif
#ifdef COLI_VULKAN
    ink2c_mux_report(m);
#endif
    if (waits) fprintf(stderr, "[inkling] KV_SLOTS=%d: requests waited for a place on the device %d time%s\n", n, waits, waits == 1 ? "" : "s");
    ink_mux_bind(m, 0);
    g_ink_mux_rq = NULL; g_ink_mux_busy = NULL;
    free(rq); free(busy); free(rows); free(tok); free(who);
}

static void serve_loop(Model *m, Tok *T) {
    /* Before the sentinel: on Windows a TEXT-mode stdout rewrites the trailing \n
     * as \r\n, the gateway never matches it and waits forever (#748). Lives in
     * compat.h because colibri.c has had it since #195 and this engine was
     * written without it. */
    coli_serve_stdio_init();
    const char *sd = getenv("SEED");
    if (sd) g_rng ^= (uint64_t)strtoull(sd, NULL, 10);
    else g_rng ^= (uint64_t)time(NULL) * 2654435761u;
    /* the gateway reads a STAT line right after the READY sentinel (colibri
     * reports its load stats there) — match the handshake */
    /* Inkling-2 says whether it loaded its vision tower (the gateway refuses pictures by name
     * when it did not); Inkling's handshake stays as it was */
    coli_serve_write_ready_caps(stdout, rss_gb(), m->c.v2 ? (m->vis ? "vision=1" : "vision=0") : NULL);
    serve_hwinfo(m);
    serve_tiers_emap(m);
    if (g_ink_mux_slots > 1) { serve_mux(m, T); coli_ps_report(&g_ink_ps); return; }
    for (;;) {
#ifdef COLI_VULKAN
vkc_restart_if_lost("inkling");   /* a device lost for real: a fresh engine (the gateway) */
#endif
        while (!g_qn) if (serve_read_cmd(stdin, stdout, NULL) < 0) { coli_ps_report(&g_ink_ps); return; }   /* blocks on stdin */
        SReq q = g_q[0];
        memmove(g_q, g_q+1, (size_t)(--g_qn) * sizeof(SReq));
        int fatal=serve_one(m,T,&q);
        serve_tiers_emap(m);
        serve_request_dispose(&q);
        if(fatal<0){ while(g_qn) serve_request_dispose(&g_q[--g_qn]); coli_ps_report(&g_ink_ps); return; }
    }
}

/* ---------- ref_inkling.json harness ---------- */
static int *read_int_array(jval *o, const char *key, int *n_out) {
    return json_read_int_array(o, key, n_out, 0, 0, INT_MIN);
}

#ifndef INKLING_NO_MAIN
int main(int argc, char **argv) {
    /* OpenMP hot-thread tuning, same trick (and rationale) as glm.c: the
     * per-expert matmul regions are tiny and back-to-back; the default passive
     * wait policy parks the team between regions and re-wake latency dominates.
     * libgomp reads OMP_/GOMP_ vars before main(), so seed them and re-exec
     * once (COLI_OMP_TUNED guards the exec; COLI_NO_OMP_TUNE=1 disables).
     * NOT under CUDA for Inkling — same exception glm.c makes: a spinning 24-thread team
     * starves the CUDA driver during every stream sync (its 727 dense calls a token).
     * Inkling-2 under CUDA takes it: passive and unbound, its routed experts on the CPU
     * ran 0.98-1.00 ms a pair against 0.85 tuned (an RTX PRO 4000, an i5-13500, the int4
     * g64 container, 48 tokens on two prompts), the decode 1.55-1.59 -> 1.91-1.92 tok/s;
     * the binding alone 1.85-1.86. Inkling measured the other way on the same machine
     * (Inkling-Small, its dense matrices on the card): 1.33-1.37 tok/s tuned against
     * 1.35-1.39 untuned, so it keeps the exception. */
#if defined(COLI_CUDA) && !defined(__APPLE__)
    const int omp_tune = ink_snap_v2(getenv("SNAP"));
#else
    const int omp_tune = 1;
#endif
#if !defined(__APPLE__)
    /* NOT on Apple Silicon: the active-spin team steals the shared SoC power
     * budget (same mechanism as the M5 Max Metal report) and measured strictly
     * worse on Inkling-Small even for pure-CPU decode — 0.50 vs 0.84 tok/s,
     * and 2x the prefill. Opt back in with COLI_OMP_TUNED=0 unset + Linux. */
    if (omp_tune && !getenv("COLI_OMP_TUNED") && !getenv("COLI_NO_OMP_TUNE")) {
        setenv("OMP_WAIT_POLICY","active",0);
        setenv("GOMP_SPINCOUNT","200000",0);
        setenv("OMP_PROC_BIND","close",0);
        setenv("OMP_PLACES","cores",0);        /* a place per core, not per SMT thread (see colibri.c) */
        setenv("OMP_DYNAMIC","FALSE",0);
        setenv("COLI_OMP_TUNED","1",1);
#ifdef __linux__
        execv("/proc/self/exe", argv);
        perror("[OMP] execv self-reexec failed, running untuned");
#endif
    }
#endif  /* !__APPLE__ */
    coli_omp_tune_threads("inkling");
    /* Registry check: an unknown or wrong-engine variable is silently ignored
     * otherwise, and the run then reports a plausible number for the WRONG
     * configuration. See coli_env.h. */
    coli_env_check(CE_INKLING, "inkling");
    coli_env_dump(CE_INKLING, "inkling");
    const char *snap = getenv("SNAP");
    if (!snap) { coli_print_launcher_help("Inkling", "SNAP=<model directory> ./inkling ..."); return 1; }
    g_topp = getenv("TOPP") ? (float)atof(getenv("TOPP")) : 0.f;
    if (g_topp > 0.f && g_topp < 1.f)
        fprintf(stderr, "[TOPP] %.2f: routed experts kept to cumulative weight — "
                "fewer experts read per token, but the routing is TRIMMED "
                "(quality lever, A/B it before trusting the speed-up)\n", g_topp);
    else if (g_topp != 0.f) {
        fprintf(stderr, "TOPP must be in (0,1); %.3f ignored\n", g_topp); g_topp = 0.f;
    }
    /* flags: -p "prompt" [-n N] -> generate mode; positional: [cap] [bits] [ref.json] */
    const char *prompt = NULL, *pfile = NULL, *refpath = "ref_inkling.json";
    const char *audiopath = NULL;
    int cap = -1, bits = 0, n_new = 256, npos = 0, chat = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i+1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-f") && i+1 < argc) pfile = argv[++i];
        else if (!strcmp(argv[i], "-n") && i+1 < argc) n_new = coli_arg_int(argv[++i], "-n");
        else if (!strcmp(argv[i], "--chat")) chat = 1;
        else if (!strcmp(argv[i], "--audio") && i+1 < argc) audiopath = argv[++i];
        else if (npos == 0) { cap = coli_arg_int(argv[i], "cache/layer"); npos++; }
        else if (npos == 1) { bits = coli_arg_int(argv[i], "expert bits"); npos++; }
        else refpath = argv[i];
    }
    /* --audio <file>: raw u8 DMel frames, [n_frames, mel_bins] row-major —
     * what tinkernel-audio / the gateway DSP emit. Implies --chat (the audio
     * message needs TMLv0 framing to be in distribution). */
    uint8_t *dmel = NULL; long dmel_bytes = 0;
    if (audiopath) {
        FILE *af = fopen(audiopath, "rb");
        if (!af) { perror(audiopath); return 1; }
        fseek(af, 0, SEEK_END); dmel_bytes = ftell(af); fseek(af, 0, SEEK_SET);
        dmel = malloc((size_t)dmel_bytes);
        if (fread(dmel, 1, (size_t)dmel_bytes, af) != (size_t)dmel_bytes) {
            fprintf(stderr, "short read on %s\n", audiopath); return 1; }
        fclose(af);
        chat = 1;
        if (!prompt) prompt = "";
    }
    /* --chat: avvolge il prompt nel template di Inkling (sottoinsieme testuale di
     * chat_template.jinja, lo stesso che openai_server.py rende in render_chat_inkling):
     * token di ruolo + <|content_text|>, <|end_message|> a chiudere, il livello di
     * thinking come messaggio di sistema, e <|message_model|> come prompt di
     * generazione. Senza template un modello instruct riceve testo fuori
     * distribuzione. THINK=<0..1> alza lo sforzo di ragionamento (default 0). */
    char *chat_buf = NULL;
    if (chat && prompt && !dmel && ink_snap_v2(snap)) {
        /* Inkling-2's chat_template.jinja: the effort level before the first message that is not
         * a system one, and no generation prompt (the model opens its own turn). With effort 0 the
         * prompt opens the model's text block, as openai_server.py's render_chat_inkling2 does */
        const char *eff = getenv("THINK") ? getenv("THINK") : "0";
        size_t need = strlen(prompt) + strlen(eff) + 256;
        chat_buf = malloc(need);
        if (!chat_buf) { fprintf(stderr, "OOM chat template\n"); return 1; }
        snprintf(chat_buf, need,
                 "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>"
                 "<|message_user|><|content_text|>%s<|end_message|>%s", eff, prompt,
                 atof(eff) == 0.0 ? "<|message_model|><|content_text|>" : "");
        prompt = chat_buf;
    } else if (chat && prompt && !dmel) {
        const char *eff = getenv("THINK") ? getenv("THINK") : "0";
        size_t need = strlen(prompt) + strlen(eff) + 256;
        chat_buf = malloc(need);
        if (!chat_buf) { fprintf(stderr, "OOM chat template\n"); return 1; }
        snprintf(chat_buf, need,
                 "<|message_user|><|content_text|>%s<|end_message|>"
                 "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>"
                 "<|message_model|>", prompt, eff);
        prompt = chat_buf;
    } else if (chat && dmel) {
        /* audio turn, TMLv0 framing (conformant with tml-renderers 0.1.0):
         * effort system message, optional text user message, then the audio
         * message — <|content_audio_input|>, one <|audio|> per frame,
         * <|audio_end|> — and <|message_model|> to hand the turn over.
         * Frame count is provisional here (mel_bins is read from config.json
         * at model_init); recomputed below once the model is loaded. */
        const char *eff = getenv("THINK") ? getenv("THINK") : "0";
        long nf_guess = dmel_bytes / 80;           /* placeholder emission only */
        size_t need = strlen(prompt) + strlen(eff) + (size_t)nf_guess*10 + 320;
        chat_buf = malloc(need);
        if (!chat_buf) { fprintf(stderr, "OOM chat template\n"); return 1; }
        char *w = chat_buf;
        w += sprintf(w, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff);
        if (prompt[0])
            w += sprintf(w, "<|message_user|><|content_text|>%s<|end_message|>", prompt);
        w += sprintf(w, "<|message_user|><|content_audio_input|>");
        for (long i = 0; i < nf_guess; i++) w += sprintf(w, "<|audio|>");
        sprintf(w, "<|audio_end|><|end_message|><|message_model|>");
        prompt = chat_buf;
    }
    if (cap < 0) cap = (prompt || pfile) ? 0 : 16;   /* generate mode defaults to RAM-sized auto cap */
    if (bits && (bits < 2 || bits > 8)) { fprintf(stderr, "quant_bits must be 0 (f32) or 2..8\n"); return 1; }

    /* SERVE=1: the openai_server.py gateway drives the engine over stdin/stdout
     * (READY handshake, SUBMIT/CANCEL, DATA/DONE frames) — same protocol colibri. */
    if (getenv("SERVE") && getenv("SERVE")[0] == '1') {
        const char *ks = getenv("KV_SLOTS");   /* the conversations decoded at once */
        if (ks && *ks) {
            char *end = NULL; long v = strtol(ks, &end, 10);
            if (end == ks || *end || v < 1 || v > 64) { fprintf(stderr, "KV_SLOTS must be between 1 and 64\n"); return 2; }
            g_ink_mux_slots = (int)v;
        }
        Model m; model_init(&m, snap, cap, bits);
        pins_load(&m, snap);
#ifdef COLI_NPU
        ink_npu_start(&m);       /* compile (or load from the cache) before the first request */
#else
        ink_npu_absent();
#endif
#ifdef COLI_VULKAN
        ink_vk_tier_start(&m);   /* after the history: the warm start reads it */
        inkc_start(&m);          /* COLI_VK_CHAIN, after the tier */
#endif
#ifdef COLI_CUDA
        ink_cu_tier_start(&m);   /* Inkling-2: the experts in the CUDA tier, after the history */
        ink2cc_start(&m);        /* COLI_CUDA_CHAIN, after the tier */
#endif
        char tkp[2048]; snprintf(tkp, sizeof(tkp), "%s/tokenizer.json", snap);
        Tok T; tok_load(&T, tkp);
        if (g_ink_mux_slots > 1) {   /* every slot's state at its context (KV_SLOT_CTX past slot 0); slot 0 is the Model's */
            if (!ink_kv_card_only()) kv_alloc(&m, ink_slot_ctx(0) + 8);   /* the Q8 slots grow on the card with each request (ink2cc_admit) */
            g_ink_mux_seq = calloc((size_t)g_ink_mux_slots, sizeof *g_ink_mux_seq);
            if (!g_ink_mux_seq) { fprintf(stderr, "[serve] out of memory for %d conversations\n", g_ink_mux_slots); return 1; }
            for (int i = 1; i < g_ink_mux_slots; i++) ink_seq_alloc(&m, &g_ink_mux_seq[i], i);
            g_ink_mux_cur = 0;
        }
#ifdef COLI_CUDA
        else if (g_cu_chain) {
            if (ink_ctx_max() > 0) kv_alloc(&m, ink_ctx_max() + 8);
            ink2cc_prewarm(&m);
        }
#endif
        coli_rt_term_arm();   /* SIGTERM must reach the save below (#1629) */
        serve_loop(&m, &T);
        usage_save(&m, snap);
        return 0;
    }

    if (prompt || pfile) {
        Model m; model_init(&m, snap, cap, bits);
        printf("== Inkling C engine, %d layers, experts @ %s, cache %d/layer ==\n",
               m.c.n_layers, m.gx ? "GGUF" : m.xg64 ? "container (int4 g64)" : m.xq ? "container" : bits ? "int" : "f32",
               m.cache[0].cap);
        pins_load(&m, snap);
#ifdef COLI_NPU
        ink_npu_start(&m);
#else
        ink_npu_absent();
#endif
#ifdef COLI_VULKAN
        ink_vk_tier_start(&m);
        inkc_start(&m);          /* COLI_VK_CHAIN, after the tier */
#endif
#ifdef COLI_CUDA
        ink_cu_tier_start(&m);   /* Inkling-2: the experts in the CUDA tier, after the history */
        ink2cc_start(&m);        /* COLI_CUDA_CHAIN, after the tier */
#endif
        char tkp[2048]; snprintf(tkp, sizeof(tkp), "%s/tokenizer.json", snap);
        Tok T; tok_load(&T, tkp);
        if (prompt) {
            int naud = dmel ? (int)(dmel_bytes / m.c.mel_bins) : 0;
            if (dmel && dmel_bytes % m.c.mel_bins != 0) {
                fprintf(stderr, "%s: %ld bytes is not a multiple of mel_bins=%d\n",
                        audiopath, dmel_bytes, m.c.mel_bins); return 1; }
            generate_stream(&m, &T, prompt, n_new, dmel, naud);
        }
        else {   /* -f: one prompt per line, model loaded once, usage accumulates */
            FILE *pf = fopen(pfile, "rb"); if (!pf) { perror(pfile); return 1; }
            char ln[8192]; int np = 0;
            while (fgets(ln, sizeof(ln), pf)) {
                size_t n = strlen(ln); while (n && (ln[n-1]=='\n'||ln[n-1]=='\r')) ln[--n]=0;
                if (!n || ln[0]=='#') continue;
                printf("\n===== prompt %d =====\n", ++np);
                state_reset(&m);
                generate_stream(&m, &T, ln, n_new, NULL, 0);
            }
            fclose(pf);
        }
        int saved = usage_save(&m, snap);
        double tot = m.hits + m.miss;
        printf("[cache] hit %.1f%% (%llu hit / %llu load)%s\n",
               tot ? 100.0*m.hits/tot : 0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss,
               saved ? " | usage history saved" : "");
        /* quanto ha tagliato TOPP, in modo che la leva sia misurabile e non creduta */
        if (g_topp > 0.f && m.ereq)
            printf("[topp] %.2f: %llu/%llu routed used (%.1f%% trimmed, "
                   "%.2f experts/token avg)\n", g_topp,
                   (unsigned long long)m.euse, (unsigned long long)m.ereq,
                   100.0*(double)(m.ereq-m.euse)/(double)m.ereq,
                   (double)m.euse/((double)m.ereq/(double)m.c.topk));
        return 0;
    }

    FILE *f = fopen(refpath, "rb"); if(!f){perror(refpath);return 1;}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *ref = json_parse(buf, &arena);
    int np, nfull, ntf, ndm;
    int *pids  = read_int_array(ref,"prompt_ids",&np);
    int *full  = read_int_array(ref,"full_ids",&nfull);
    int *tfref = read_int_array(ref,"tf_pred",&ntf);
    /* optional audio oracle: "dmel" = flattened [n_frames, mel_bins] levels */
    int *dmint = read_int_array(ref,"dmel",&ndm);
    int ngen = nfull - np;

    Model m; model_init(&m, snap, cap, bits);
#ifdef COLI_VULKAN
    ink_vk_tier_start(&m);   /* the oracle reads no history: the tier fills as experts pass by */
    inkc_start(&m);          /* COLI_VK_CHAIN, after the tier */
#endif
#ifdef COLI_CUDA
    ink_cu_tier_start(&m);
    ink2cc_start(&m);
#endif
    printf("== Inkling C engine (Stage A), cache = %d experts/layer, experts @ %s ==\n",
           cap, m.gx ? "GGUF" : m.xg64 ? "container (int4 g64)" : m.xq ? "container (int4/int8 + .qs)"
                : bits ? "int (runtime quant)" : "f32");
    printf("cfg: D=%d L=%d V=%d(%d) heads=%d/%d kv=%d/%d hd=%d win=%d d_rel=%d ext=%d E=%d+%d topk=%d\n",
           m.c.hidden, m.c.n_layers, m.c.vocab, m.c.unpad_vocab, m.c.n_heads, m.c.swa_heads,
           m.c.n_kv, m.c.swa_kv, m.c.head_dim, m.c.window, m.c.d_rel, m.c.rel_extent,
           m.c.n_experts, m.c.n_shared, m.c.topk);
    printf("resident weights loaded in %.1fs | RSS: %.2f GB\n", m.dense_load_s, rss_gb());
    kv_alloc(&m, nfull + 8);

    uint8_t *rdmel = NULL; int rnaud = 0;
    if (dmint && ndm > 0) {
        if (ndm % m.c.mel_bins != 0) { fprintf(stderr, "dmel len %d not a multiple of mel_bins %d\n", ndm, m.c.mel_bins); return 1; }
        rnaud = ndm / m.c.mel_bins;
        rdmel = malloc((size_t)ndm);
        for (int i = 0; i < ndm; i++) rdmel[i] = (uint8_t)dmint[i];
        printf("audio oracle: %d DMel frames x %d bins\n", rnaud, m.c.mel_bins);
    }
    /* optional image oracle (make_tiny_inkling2.py --vision): "pixel_values" = the processor's
     * [tokens][tile][tile][3], "image_grid_thw" = [1, rows, cols]; its rows go through the
     * vision tower once and each pass below takes them from the first */
    float *img_rows = NULL; int img_n = 0;
    {
        jval *pv = json_get(ref, "pixel_values");
        int ng = 0, *grid = read_int_array(ref, "image_grid_thw", &ng);
        if (pv && pv->t == J_ARR && grid && ng == 3) {
            if (!m.vis) { fprintf(stderr, "the oracle has an image but the snapshot no vision tower\n"); return 1; }
            const int tile = m.vis->patch * m.vis->merge;
            img_n = grid[1] * grid[2];
            if (pv->len != img_n * tile * tile * 3) { fprintf(stderr, "pixel_values: %d values for %d tiles\n", pv->len, img_n); return 1; }
            float *pix = falloc(pv->len);
            for (int i = 0; i < pv->len; i++) pix[i] = (float)pv->kids[i]->num;
            img_rows = falloc((int64_t)img_n * m.c.hidden);
            ink2_vision_image(m.vis, pix, grid[1], grid[2], img_rows);
            free(pix);
            printf("image oracle: %dx%d tokens through the vision tower\n", grid[1], grid[2]);
        }
        free(grid);
    }
    #define INK_IMG_REWIND() do { if (img_rows) { m.img = img_rows; m.img_n = img_n; m.img_next = 0; } } while (0)

    /* pass 1: teacher-forced argmax over the full reference sequence */
    if (tfref && ntf == nfull) {
        int *tf = malloc(nfull * sizeof(int));
        INK_IMG_REWIND();
        float *lg = step_mm(&m, full, nfull, 0, tf, rdmel, rnaud);
        free(lg);
        int ok = 0; for (int i = 0; i < nfull; i++) ok += (tf[i] == tfref[i]);
        printf("teacher-forced argmax: %d/%d match\n", ok, nfull);
        free(tf);
        state_reset(&m);
    }

    /* pass 2: greedy generation, token-for-token vs the oracle */
    if (m.mtp && getenv("INK2_MTP_ORACLE") && *getenv("INK2_MTP_ORACLE") == '1') {   /* tests: see ink2m_draft */
        g_ink2m_known = full; g_ink2m_nknown = nfull;
    }
    int *out = malloc(nfull * sizeof(int));
    double t = now_s();
    INK_IMG_REWIND();
    generate(&m, pids, np, ngen, out, rdmel, rnaud);
    m.img = NULL;
    #undef INK_IMG_REWIND
    double dt = now_s() - t;
    int match = 0;
    printf("Reference: "); for (int i=np;i<nfull;i++) printf("%d ", full[i]);
    printf("\nC engine : "); for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
    printf("\nMatching tokens: %d/%d\n", match, ngen);
    double tot = m.hits + m.miss;
#ifdef COLI_METAL
    if (g_metal) {
        uint64_t mok = 0, mfb = 0, mex = 0;
        coli_metal_moe_counts(&mok, &mfb, &mex);
        printf("[metal] %llu MoE blocks on GPU, %llu CPU fallbacks, %llu experts\n",
               (unsigned long long)mok, (unsigned long long)mfb, (unsigned long long)mex);
    }
#endif
    printf("PEAK RSS: %.2f GB | expert cache hit %.1f%% | %.2f tok/s\n",
           rss_gb(), tot?100.0*m.hits/tot:0.0, ngen/dt);
#ifdef COLI_VULKAN
    fflush(stdout); ink_vk_report(); ink_vk_tier_report(&m, "run"); inkc_report(&m);
#elif defined(COLI_CUDA)
    fflush(stdout); ink_vk_tier_report(&m, "run");
#endif
#ifdef COLI_CUDA
    ink2cc_report(&m);
#endif
    free(buf); free(arena);
    return (match == ngen) ? 0 : 1;
}
#endif /* INKLING_NO_MAIN */

#ifdef COLI_SEGMENT_ADAPTER
/* ---------- engine-owned Segment adapter ------------------------------ */

typedef struct {
    Model model;
    uint32_t layer_begin, layer_end, context_tokens;
    pthread_mutex_t run_lock;
} InklingSegmentEngine;

typedef struct {
    InklingSegmentEngine *engine;
    float **K, **V;
    float **cs[4];
    uint32_t context_tokens, position;
} InklingSegmentSession;

static void inkling_segment_wt_destroy(Wt *weight) {
    if (!weight) return;
#ifdef COLI_VULKAN
    ink_vk_release(weight);
    free((void *)weight->vk_name);
#endif
    free(weight->f); free(weight->h);
    free(weight->q4); free(weight->qs);
    memset(weight, 0, sizeof(*weight));
}

static void inkling_segment_layer_destroy(Layer *layer) {
    if (!layer) return;
    free(layer->in_ln); free(layer->post_ln);
    inkling_segment_wt_destroy(&layer->q);
    inkling_segment_wt_destroy(&layer->k);
    inkling_segment_wt_destroy(&layer->v);
    inkling_segment_wt_destroy(&layer->r);
    inkling_segment_wt_destroy(&layer->o);
    inkling_segment_wt_destroy(&layer->ag);
    free(layer->qn); free(layer->kn); free(layer->relp);
    free(layer->k_cw); free(layer->v_cw);
    free(layer->a_cw); free(layer->m_cw);
    inkling_segment_wt_destroy(&layer->dg);
    inkling_segment_wt_destroy(&layer->du);
    inkling_segment_wt_destroy(&layer->dd);
    free(layer->router); free(layer->rbias);
    inkling_segment_wt_destroy(&layer->sh_g);
    inkling_segment_wt_destroy(&layer->sh_u);
    inkling_segment_wt_destroy(&layer->sh_d);
}

static void inkling_segment_model_destroy(InklingSegmentEngine *engine) {
    if (!engine) return;
    Model *model = &engine->model;
    for (uint32_t layer = engine->layer_begin; layer < engine->layer_end;
         layer++) {
        inkling_segment_layer_destroy(&model->L[layer]);
        LCache *cache = &model->cache[layer];
        if (model->xq && cache->cap > 0 && cache->slots) {
            free(cache->slots[0].p13);
            free(cache->slots[0].s13);
        } else if (cache->slots) {
            for (int slot = 0; slot < cache->cap; slot++) {
                free(cache->slots[slot].q13); free(cache->slots[slot].q2);
                free(cache->slots[slot].s13); free(cache->slots[slot].s2);
                free(cache->slots[slot].f13); free(cache->slots[slot].f2);
            }
        }
        free(cache->slot_by_expert); free(cache->slots);
    }
    inkling_segment_wt_destroy(&model->embed);
    inkling_segment_wt_destroy(&model->lm_head);
    inkling_segment_wt_destroy(&model->audio_enc);
    free(model->embed_norm); free(model->final_norm); free(model->audio_norm);
    free(model->K); free(model->V);
    for (int state = 0; state < 4; state++) free(model->cs[state]);
    free(model->cache); free(model->L);
    kv_prefix_free(&model->kvp);
    st_destroy(&model->Sq); st_destroy(&model->S);
}

static int inkling_segment_engine_open(
    void **engine_impl, ColiSegmentCapabilities *capabilities,
    const ColiSegmentEngineOptions *options, char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options)
        return coli_segment_adapter_error(error, error_size,
                                           "invalid Inkling Segment open");
    *engine_impl = NULL;
    if (options->backend_mask &&
        (options->backend_mask & ~COLI_SEGMENT_CAP_CPU))
        return coli_segment_adapter_error(error, error_size,
                                           "Inkling Segment currently supports CPU");

    Cfg config;
    memset(&config, 0, sizeof(config));
    load_cfg(&config, options->model_dir);
    if (options->layer_end > (uint32_t)config.n_layers)
        return coli_segment_adapter_error(error, error_size,
                                           "Inkling Segment range exceeds model");
    int bits = getenv("INK_SEGMENT_BITS")
        ? atoi(getenv("INK_SEGMENT_BITS")) : 0;
    if (bits && (bits < 2 || bits > 8))
        return coli_segment_adapter_error(error, error_size,
                                           "INK_SEGMENT_BITS must be 0 or 2..8");
    int sparse_layers = 0;
    for (uint32_t layer = options->layer_begin; layer < options->layer_end;
         layer++) sparse_layers += config.sparse[layer] != 0;
    int cap = 0;
    if (options->memory_limit_bytes && sparse_layers) {
        uint64_t slot_bytes = bits
            ? 3u * (uint64_t)config.moe_inter * config.hidden +
              (uint64_t)(2 * config.moe_inter + config.hidden) * sizeof(float)
            : 3u * (uint64_t)config.moe_inter * config.hidden * sizeof(float);
        uint64_t slots = slot_bytes
            ? options->memory_limit_bytes / slot_bytes /
              (uint64_t)sparse_layers : 0;
        cap = slots > (uint64_t)config.n_experts
            ? config.n_experts : (int)slots;
        if (cap < 1) cap = 1;
    }

    InklingSegmentEngine *engine = calloc(1, sizeof(*engine));
    if (!engine)
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory opening Inkling Segment");
    engine->layer_begin = options->layer_begin;
    engine->layer_end = options->layer_end;
    engine->context_tokens = options->context_tokens;
    if (pthread_mutex_init(&engine->run_lock, NULL)) {
        free(engine);
        return coli_segment_adapter_error(error, error_size,
                                           "cannot initialize Inkling Segment lock");
    }
    model_init_range(&engine->model, options->model_dir, cap, bits,
                     (int)options->layer_begin, (int)options->layer_end,
                     0, 0, 0);
    for (int state = 0; state < 4; state++) {
        free(engine->model.cs[state]);
        engine->model.cs[state] = NULL;
    }

    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = sizeof(*capabilities);
    capabilities->abi_version = COLI_SEGMENT_ABI_VERSION;
    capabilities->flags = COLI_SEGMENT_CAP_SNAPSHOT |
                          COLI_SEGMENT_CAP_RANGE_NATIVE |
                          COLI_SEGMENT_CAP_MULTI_SESSION |
                          COLI_SEGMENT_CAP_CPU;
    coli_segment_capability_string(capabilities->engine_id,
                                   sizeof(capabilities->engine_id), "inkling");
    coli_segment_capability_string(capabilities->state_schema,
                                   sizeof(capabilities->state_schema),
                                   "inkling/kv-ring-conv-f32-v1");
    snprintf(capabilities->numeric_class,
             sizeof(capabilities->numeric_class),
             "inkling/expert-q%d/f32/cpu-v1", bits);
    capabilities->state_dtype = COLI_SEGMENT_DTYPE_F32;
    capabilities->state_width = (uint32_t)config.hidden;
    capabilities->max_batch_rows = 128;
    capabilities->max_context_tokens = options->context_tokens;
    capabilities->num_layers = (uint32_t)config.n_layers;
    *engine_impl = engine;
    return 0;
}

static void inkling_segment_engine_destroy(void *engine_impl) {
    InklingSegmentEngine *engine = (InklingSegmentEngine *)engine_impl;
    if (!engine) return;
    inkling_segment_model_destroy(engine);
    pthread_mutex_destroy(&engine->run_lock);
    free(engine);
}

static void inkling_segment_session_free(InklingSegmentSession *session) {
    if (!session) return;
    if (session->engine) {
        for (uint32_t layer = session->engine->layer_begin;
             layer < session->engine->layer_end; layer++) {
            free(session->K ? session->K[layer] : NULL);
            free(session->V ? session->V[layer] : NULL);
            for (int state = 0; state < 4; state++)
                free(session->cs[state] ? session->cs[state][layer] : NULL);
        }
    }
    free(session->K); free(session->V);
    for (int state = 0; state < 4; state++) free(session->cs[state]);
    free(session);
}

static int inkling_segment_session_create(
    void *engine_impl, void **session_impl,
    const ColiSegmentSessionOptions *options, char *error, size_t error_size) {
    InklingSegmentEngine *engine = (InklingSegmentEngine *)engine_impl;
    if (!engine || !session_impl || !options)
        return coli_segment_adapter_error(error, error_size,
                                           "invalid Inkling Segment session");
    *session_impl = NULL;
    InklingSegmentSession *session = calloc(1, sizeof(*session));
    if (!session)
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory creating Inkling session");
    session->engine = engine;
    session->context_tokens = options->context_tokens;
    size_t layers = (size_t)engine->model.c.n_layers;
    session->K = calloc(layers, sizeof(*session->K));
    session->V = calloc(layers, sizeof(*session->V));
    for (int state = 0; state < 4; state++)
        session->cs[state] = calloc(layers, sizeof(*session->cs[state]));
    if (!session->K || !session->V || !session->cs[0] || !session->cs[1] ||
        !session->cs[2] || !session->cs[3]) goto oom;

    Cfg *config = &engine->model.c;
    uint64_t state_bytes = 0;
    for (uint32_t layer = engine->layer_begin; layer < engine->layer_end;
         layer++) {
        size_t cells;
        int kvdim = L_KV(config, layer) * L_HD(config, layer);
        int rows = kv_ring_rows(config, (int)layer,
                                (int)options->context_tokens);
        if (coli_segment_size_mul((size_t)L_KV(config, layer),
                                  (size_t)rows, &cells) ||
            coli_segment_size_mul(cells, (size_t)L_HD(config, layer),
                                  &cells)) goto oom;
        session->K[layer] = calloc(cells, sizeof(float));
        session->V[layer] = calloc(cells, sizeof(float));
        state_bytes += 2u * (uint64_t)cells * sizeof(float);
        for (int state = 0; state < 4; state++) {
            int width = state < 2 ? kvdim : config->hidden;
            if (coli_segment_size_mul((size_t)width,
                                      (size_t)(config->conv_k - 1),
                                      &cells)) goto oom;
            session->cs[state][layer] = calloc(cells, sizeof(float));
            state_bytes += (uint64_t)cells * sizeof(float);
        }
        if (!session->K[layer] || !session->V[layer] ||
            !session->cs[0][layer] || !session->cs[1][layer] ||
            !session->cs[2][layer] || !session->cs[3][layer]) goto oom;
    }
    if (options->memory_limit_bytes &&
        state_bytes > options->memory_limit_bytes) {
        inkling_segment_session_free(session);
        return coli_segment_adapter_error(error, error_size,
                                           "Inkling session state exceeds memory limit");
    }
    *session_impl = session;
    return 0;

oom:
    inkling_segment_session_free(session);
    return coli_segment_adapter_error(error, error_size,
                                       "out of memory allocating Inkling state");
}

static void inkling_segment_session_destroy(void *session_impl) {
    inkling_segment_session_free((InklingSegmentSession *)session_impl);
}

static int inkling_segment_session_run(void *session_impl,
                                       const ColiSegmentRunRequest *request,
                                       char *error, size_t error_size) {
    InklingSegmentSession *session = (InklingSegmentSession *)session_impl;
    if (!session || !request || request->position != session->position)
        return coli_segment_adapter_error(
            error, error_size, "Inkling Segment requires contiguous positions");
    if (request->should_cancel &&
        request->should_cancel(request->cancel_user_data))
        return coli_segment_adapter_error(error, error_size,
                                           "Inkling Segment run cancelled");
    InklingSegmentEngine *engine = session->engine;
    if (request->output != request->input)
        memcpy(request->output, request->input, request->input_bytes);
    pthread_mutex_lock(&engine->run_lock);
    Model *model = &engine->model;
    model->K = session->K; model->V = session->V;
    for (int state = 0; state < 4; state++) model->cs[state] = session->cs[state];
    model->max_t = (int)session->context_tokens;
    model->kv_len = (int)session->position;
    inkling_layers_forward_range(model, (float *)request->output,
                                  (int)request->rows, (int)request->position,
                                  (int)engine->layer_begin,
                                  (int)engine->layer_end);
    model->K = NULL; model->V = NULL;
    for (int state = 0; state < 4; state++) model->cs[state] = NULL;
    model->max_t = 0; model->kv_len = 0;
    pthread_mutex_unlock(&engine->run_lock);
    session->position += request->rows;
    return 0;
}

static int inkling_segment_spans(
    InklingSegmentSession *session, uint32_t position,
    ColiSegmentStateSpan **spans_output, size_t *count_output,
    char *error, size_t error_size) {
    Cfg *config = &session->engine->model.c;
    size_t capacity = 0;
    for (uint32_t layer = session->engine->layer_begin;
         layer < session->engine->layer_end; layer++)
        capacity += (size_t)(2 * L_KV(config, layer) + 4);
    ColiSegmentStateSpan *spans = capacity
        ? calloc(capacity, sizeof(*spans)) : NULL;
    if (capacity && !spans)
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory describing Inkling state");
    size_t count = 0;
    for (uint32_t layer = session->engine->layer_begin;
         layer < session->engine->layer_end; layer++) {
        int kv = L_KV(config, layer), hd = L_HD(config, layer);
        int rows = kv_ring_rows(config, (int)layer,
                                (int)session->context_tokens);
        size_t live_rows = config->local[layer] ? (size_t)rows : position;
        size_t stride = (size_t)rows * hd;
        size_t row_bytes = live_rows * hd * sizeof(float);
        for (int which = 0; which < 2; which++) {
            float *state = which ? session->V[layer] : session->K[layer];
            for (int head = 0; head < kv; head++)
                spans[count++] = (ColiSegmentStateSpan){
                    state + (size_t)head * stride, row_bytes};
        }
        int kvdim = kv * hd;
        for (int state = 0; state < 4; state++) {
            int width = state < 2 ? kvdim : config->hidden;
            spans[count++] = (ColiSegmentStateSpan){
                session->cs[state][layer],
                (size_t)width * (config->conv_k - 1) * sizeof(float)};
        }
    }
    *spans_output = spans; *count_output = count;
    return 0;
}

static int inkling_segment_session_snapshot(
    void *session_impl, ColiSegmentWriteFn write_fn, void *write_user_data,
    char *error, size_t error_size) {
    InklingSegmentSession *session = (InklingSegmentSession *)session_impl;
    ColiSegmentStateSpan *spans = NULL;
    size_t count = 0, payload_bytes;
    if (!session || inkling_segment_spans(session, session->position, &spans,
                                          &count, error, error_size))
        return -1;
    if (coli_segment_spans_size(spans, count, &payload_bytes)) {
        free(spans);
        return coli_segment_adapter_error(error, error_size,
                                           "Inkling snapshot size overflow");
    }
    ColiSegmentSnapshotHeader header;
    coli_segment_snapshot_header_init(
        &header, "inkling", session->engine->layer_begin,
        session->engine->layer_end, session->context_tokens, session->position,
        payload_bytes, coli_segment_spans_hash(spans, count));
    int result = coli_segment_stream_write(
        write_fn, write_user_data, &header, sizeof(header), error, error_size);
    if (!result)
        result = coli_segment_spans_write(spans, count, write_fn,
                                          write_user_data, error, error_size);
    free(spans);
    return result;
}

static int inkling_segment_session_restore(
    void *session_impl, ColiSegmentReadFn read_fn, void *read_user_data,
    char *error, size_t error_size) {
    InklingSegmentSession *session = (InklingSegmentSession *)session_impl;
    ColiSegmentSnapshotHeader header;
    if (!session || coli_segment_stream_read(read_fn, read_user_data, &header,
                                             sizeof(header), error, error_size))
        return -1;
    ColiSegmentStateSpan *spans = NULL;
    size_t count = 0, payload_bytes;
    if (inkling_segment_spans(session, header.position, &spans, &count,
                              error, error_size)) return -1;
    if (coli_segment_spans_size(spans, count, &payload_bytes) ||
        coli_segment_snapshot_header_valid(
            &header, "inkling", session->engine->layer_begin,
            session->engine->layer_end, session->context_tokens,
            payload_bytes, error, error_size)) {
        free(spans); return -1;
    }
    int result = coli_segment_spans_restore(
        spans, count, header.payload_hash, read_fn, read_user_data,
        error, error_size);
    free(spans);
    if (!result) session->position = header.position;
    return result;
}

static const ColiSegmentAdapter inkling_segment_adapter = {
    sizeof(ColiSegmentAdapter), COLI_SEGMENT_ABI_VERSION, "inkling",
    inkling_segment_engine_open, inkling_segment_engine_destroy,
    inkling_segment_session_create, inkling_segment_session_destroy,
    inkling_segment_session_run, inkling_segment_session_snapshot,
    inkling_segment_session_restore, {0}
};

int coli_inkling_segment_adapter_register(void) {
    return coli_segment_adapter_register(&inkling_segment_adapter);
}
#endif /* COLI_SEGMENT_ADAPTER */

#ifdef COLI_EDGE_ADAPTER
/* ---------- engine-owned model Edge adapter --------------------------- */

typedef struct {
    Model model;
    Tok tokenizer;
} InklingEdgeEngine;

static void inkling_edge_wt_destroy(Wt *weight) {
    if (!weight) return;
#ifdef COLI_VULKAN
    ink_vk_release(weight);
    free((void *)weight->vk_name);
#endif
    free(weight->f); free(weight->h); free(weight->q4); free(weight->qs);
    memset(weight, 0, sizeof(*weight));
}

static uint64_t inkling_edge_wt_bytes(const Wt *weight, uint64_t rows,
                                      uint64_t columns) {
    if (weight->f) return rows * columns * sizeof(float);
    if (weight->h) return rows * columns * sizeof(uint16_t);
    if (!weight->q4) return 0;
    uint64_t scales = weight->qbits == 4 && weight->gs > 0
        ? rows * ((columns + (uint64_t)weight->gs - 1u) /
                  (uint64_t)weight->gs)
        : rows;
    return (uint64_t)weight->qn + scales * sizeof(float);
}

static void inkling_edge_engine_destroy(void *engine_impl) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    if (!engine) return;
    inkling_edge_wt_destroy(&engine->model.embed);
    inkling_edge_wt_destroy(&engine->model.lm_head);
    free(engine->model.embed_norm); free(engine->model.final_norm);
    st_destroy(&engine->model.Sq); st_destroy(&engine->model.S);
    tok_free(&engine->tokenizer);
    free(engine);
}

static int inkling_edge_engine_open(
    void **engine_impl, ColiEdgeCapabilities *capabilities,
    const ColiEdgeEngineOptions *options, char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options)
        return coli_edge_adapter_error(error, error_size,
                                       "invalid Inkling Edge open");
    *engine_impl = NULL;
    if (options->backend_mask &&
        (options->backend_mask & ~COLI_EDGE_CAP_CPU))
        return coli_edge_adapter_error(error, error_size,
                                       "Inkling Edge supports CPU only");
    InklingEdgeEngine *engine = calloc(1, sizeof(*engine));
    if (!engine)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory opening Inkling Edge");
    Model *model = &engine->model;
    load_cfg(&model->c, options->model_dir);
    st_init(&model->S, options->model_dir);
    char quantized_dir[4096];
    snprintf(quantized_dir, sizeof(quantized_dir), "%s/dense-int4g64",
             options->model_dir);
    const char *disable_quantized = getenv("INK_DENSE_Q4");
    struct stat quantized_stat;
    if (!(disable_quantized && *disable_quantized == '0') &&
        stat(quantized_dir, &quantized_stat) == 0 &&
        S_ISDIR(quantized_stat.st_mode)) {
        st_init(&model->Sq, quantized_dir);
        model->has_q = model->Sq.n > 0;
    }
    model->embed = load_w(model, "model.embed_tokens.weight", 0);
    const char *embed_norm = embed_norm_name(&model->S);
    model->embed_norm = embed_norm ? load_tn(model, embed_norm, model->c.hidden) : NULL;
    model->final_norm = load_tn(model, "model.norm.weight", model->c.hidden);
    model->lm_head = load_w(model, "lm_head.weight", 1);
    char tokenizer_path[4096];
    snprintf(tokenizer_path, sizeof(tokenizer_path), "%s/tokenizer.json",
             options->model_dir);
    tok_load(&engine->tokenizer, tokenizer_path);

    Cfg *config = &model->c;
    uint64_t resident = inkling_edge_wt_bytes(
        &model->embed, (uint64_t)config->vocab, (uint64_t)config->hidden);
    resident += inkling_edge_wt_bytes(
        &model->lm_head, (uint64_t)config->vocab, (uint64_t)config->hidden);
    resident += (uint64_t)config->hidden * sizeof(float);
    if (model->embed_norm)
        resident += (uint64_t)config->hidden * sizeof(float);
    if (options->memory_limit_bytes && resident > options->memory_limit_bytes) {
        inkling_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error, error_size,
                                       "Inkling Edge exceeds memory limit");
    }
    int bits = getenv("INK_SEGMENT_BITS")
        ? atoi(getenv("INK_SEGMENT_BITS")) : 0;
    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = sizeof(*capabilities);
    capabilities->abi_version = COLI_EDGE_ABI_VERSION;
    capabilities->flags = COLI_EDGE_CAP_TOKENIZE |
                          COLI_EDGE_CAP_DETOKENIZE |
                          COLI_EDGE_CAP_GREEDY | COLI_EDGE_CAP_LOGITS |
                          COLI_EDGE_CAP_CPU;
    coli_edge_capability_string(capabilities->engine_id,
                                sizeof(capabilities->engine_id), "inkling");
    coli_edge_capability_string(capabilities->state_schema,
                                sizeof(capabilities->state_schema),
                                "inkling/kv-ring-conv-f32-v1");
    snprintf(capabilities->numeric_class,
             sizeof(capabilities->numeric_class),
             "inkling/expert-q%d/f32/cpu-v1", bits);
    coli_edge_capability_string(capabilities->tokenizer_class,
                                sizeof(capabilities->tokenizer_class),
                                "inkling/o200k-byte-bpe-v1");
    capabilities->state_dtype = COLI_EDGE_DTYPE_F32;
    capabilities->state_width = (uint32_t)config->hidden;
    capabilities->vocab_size = (uint32_t)config->unpad_vocab;
    capabilities->max_batch_rows = 128;
    capabilities->max_context_tokens = UINT32_MAX;
    capabilities->num_layers = (uint32_t)config->n_layers;
    capabilities->bos_token_id = -1;
    capabilities->eos_token_id = config->eos;
    capabilities->resident_bytes = resident;
    *engine_impl = engine;
    return 0;
}

static int inkling_edge_tokenize(
    void *engine_impl, const char *text, size_t text_bytes,
    int32_t *token_ids, size_t token_capacity, size_t *token_count,
    char *error, size_t error_size) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    return coli_edge_tok_tokenize(&engine->tokenizer, text, text_bytes,
                                  token_ids, token_capacity, token_count,
                                  error, error_size);
}

static int inkling_edge_detokenize(
    void *engine_impl, const int32_t *token_ids, size_t token_count,
    char *text, size_t text_capacity, size_t *text_bytes,
    char *error, size_t error_size) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    return coli_edge_tok_detokenize(&engine->tokenizer, token_ids, token_count,
                                    text, text_capacity, text_bytes,
                                    error, error_size);
}

static int inkling_edge_embed(void *engine_impl,
                              const ColiEdgeEmbedRequest *request,
                              char *error, size_t error_size) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *output = (float *)request->output;
    for (uint32_t row = 0; row < request->rows; row++) {
        int token = request->token_ids[row];
        if (token < 0 || token >= config->vocab)
            return coli_edge_adapter_error(error, error_size,
                                           "Inkling token ID is out of range");
        float *state = output + (size_t)row * config->hidden;
        wt_row_f32(engine->model.embed, (int64_t)token * config->hidden,
                   state, config->hidden);
        if (engine->model.embed_norm)
            rmsnorm_row(state, state, engine->model.embed_norm,
                        config->hidden, config->eps);
    }
    return 0;
}

static int inkling_edge_select(void *engine_impl,
                               const ColiEdgeSelectRequest *request,
                               char *error, size_t error_size) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *normalized = falloc(config->hidden);
    float *logits = falloc(config->unpad_vocab);
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(logits); free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Inkling Edge selection cancelled");
        }
        rmsnorm_row(normalized, input + (size_t)row * config->hidden,
                    engine->model.final_norm, config->hidden, config->eps);
        for (int item = 0; item < config->hidden; item++)
            normalized[item] /= config->mup;
        matmul_w(logits, normalized, engine->model.lm_head,
                 1, config->hidden, config->unpad_vocab);
        if (coli_edge_argmax(logits, (uint32_t)config->unpad_vocab,
                            &request->token_ids[row],
                            request->scores ? &request->scores[row] : NULL)) {
            free(logits); free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Inkling Edge head failed");
        }
    }
    free(logits); free(normalized);
    return 0;
}

static int inkling_edge_logits(void *engine_impl,
                               const ColiEdgeLogitsRequest *request,
                               char *error, size_t error_size) {
    InklingEdgeEngine *engine = (InklingEdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *normalized = falloc(config->hidden);
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Inkling Edge logits cancelled");
        }
        rmsnorm_row(normalized, input + (size_t)row * config->hidden,
                    engine->model.final_norm, config->hidden, config->eps);
        for (int item = 0; item < config->hidden; item++)
            normalized[item] /= config->mup;
        matmul_w(request->logits + (size_t)row * config->unpad_vocab,
                 normalized, engine->model.lm_head,
                 1, config->hidden, config->unpad_vocab);
    }
    free(normalized);
    return 0;
}

static const ColiEdgeAdapter inkling_edge_adapter = {
    sizeof(ColiEdgeAdapter), COLI_EDGE_ABI_VERSION, "inkling",
    inkling_edge_engine_open, inkling_edge_engine_destroy,
    inkling_edge_tokenize, inkling_edge_detokenize,
    inkling_edge_embed, inkling_edge_select, inkling_edge_logits, {0}
};

int coli_inkling_edge_adapter_register(void) {
    return coli_edge_adapter_register(&inkling_edge_adapter);
}
#endif /* COLI_EDGE_ADAPTER */
