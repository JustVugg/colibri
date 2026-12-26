/* inkling2_cuchain.h -- Inkling-2's layers as a dense chain on a CUDA device (cuda_chain.h), the
 * twin of inkling2_chain.h (Vulkan): the same frames, state, loop and fallbacks, read there; the
 * ops are cuda_chain.h's, Inkling's and Inkling-2's in cuda_inkc.cuh. Included by inkling.c in a
 * COLI_CUDA build. COLI_CUDA_CHAIN decides: 1 on, 2 prompts only, 0 off; unset, on for
 * Inkling-2-Mini (the loop) where the backend has its ops (cc_ink2_caps), off for the others.
 * Measured on an RTX PRO 4000 with Inkling-2-Small int4 g64 (62 GB of RAM, the experts from RAM
 * and disk), 64 tokens on three prompts: 1.24-1.27 tok/s on against 1.26-1.29 off, the same text;
 * the dense part went from 4.7 to 3.4 s a run but the routed experts and the reads took that back
 * (the chain and the expert tier share the card), and the first prompt pays about 4.5 s to move
 * the matrices (below).
 *
 * One conversation may use the versioned CUDA extension (inkling2_cuchain_single.h), including
 * its prompt, park and lazy readback, on a card and a checkpoint it was measured on
 * (inkling2_cuda_profile.h). A slot pool keeps the public chain even with one ready row; without
 * the extension, or on another card or file, a lone conversation uses that same public chain.
 *
 * The routed experts in the frame (Inkling-2-Mini's: every expert on the card): a step of up to
 * CC_MOE_FRAME_ROWS rows (decode) routes on the device (cc_route: the sigmoids, the bias for the
 * pick only, the K picks' sigmoids divided by their sum times route_scale) and computes a layer's
 * experts there (cc_moe: SiTU-GLU, act 1) when the CUDA tier holds all of that layer's on the
 * device (cut_dev_table: CcExpert entries by address, cu_xb.cu), then goes on to the next layer
 * with no wait: with every layer so a decode step is one frame. A GGUF's NVFP4 layers keep each
 * expert's global scale outside its blocks: the table carries them (CcMoe.esc_off; gate's and up's
 * one number, as the tier requires). The K/V rows of such steps wait in kvl (a region a state
 * layer) for the frame's end, their ids in dm_ids (one region a state layer) for the books (the
 * history, the hits, the tier's heat). The table is read again when the tier's residents moved
 * (cut_epoch: a host step ran the tier), at the start of a frame, never while one runs. TOPP and
 * ROUTE_TRACE take the host's step, as does a backend without CC_INK2_MOE.
 *
 * A prompt chunk's rows too, where the backend says so (CC_INK2_MOE_ROWS: a GGUF's experts through
 * its f16 tiles with SiTU-GLU and the scales; COLI_CUDA_CHAIN_MOE_ROWS=0 keeps them to a decode
 * step): the buffers then hold dm_rows rows (the chunk's, COLI_CUDA_CHAIN_ROWS, 1024) and a chunk is
 * one frame. Before, a chunk waited for the device at every one of its 48 steps and the CUDA tier
 * ran the experts from the host: a 2934-token prompt of UD-Q4_K_XL took 8.8 s on an RTX PRO 4000.
 *
 * What differs from the Vulkan chain:
 *   - the dense bf16 matrices: the CUDA build keeps them on its own small backend
 *     (backend_cuda_ink.cu, a GEMV that rounds the activations to bf16). The chain needs the
 *     backend's tensors: at its first forward each matrix is read back once, freed there and
 *     uploaded as BF16 rows (a GGUF's type 30, the same bytes), so the card holds one copy.
 *     The per-matrix path then runs through those tensors (matmul_w's W.cut) where the chain
 *     declines a step.
 *   - prompt chunks of COLI_CUDA_CHAIN_ROWS rows (1024), as OLMoE's CUDA chain. */

#include "cuda_ink2_chain.h"
#include "coli_kv_plan.h"
#include "inkling2_switches.h"   /* the prompt's switches, which the device's code reads too */
#include "inkling2_cuda_profile.h"   /* the cards and checkpoints the single-conversation forward is on for */

#define INK2CC_HOST 0   /* the host's convolution states are newer than the device's */
#define INK2CC_ENT 32   /* the words of a cut_dev_table entry: backend_vulkan.h's COLI_VK_XB_ENTRY, which cu_xb.cu fills */
#ifdef COLI_VK_XB_ENTRY
_Static_assert(COLI_VK_XB_ENTRY == INK2CC_ENT, "the tier's entry words");
#endif
#define INK2CC_BOTH 1
#define INK2CC_DEV  2   /* the device's convolution states are newer than the host's (lazy sync) */
#define INK2G_SEGS 2
#define INK2G_WAYS 4
#define INK2G_FULL_WAYS 16
typedef struct { unsigned long long key, fp, tick; void *exec; } Ink2CcGraph;
typedef struct { CcBuf *x, *blk, *nq, *xpre, *pblk, *lmeta; } Ink2VmViews;

typedef struct {
    int ok, failed, tried;
    int single;   /* L4 profile: single-owner scheduling, embeddings and prewarm */
    int legacy;   /* the original, numerically different GGUF/FP16 forward, explicit opt-in only */
    int rows;                                  /* scratch capacity in rows */
    int max_t; float **hostK;                  /* the host cache the mirrors copy */
    int maxb, hmax, kvo_max, qo_max, ro_max, dyn_max;
    CcBuf *prm;
    size_t *o_n1, *o_n2, *o_n3, *o_post, *o_qc, *o_rc, *o_relp, *o_cw[4], *o_aq, *o_mq, *o_rb, o_outq, o_final, o_lq, o_emb_norm;
    int has_emb_norm, emb_rows, lg_bf16_ok, dense_p16;
    CcBuf *emb_q8, *ids_up;
    ColiCudaTensor **t8;   /* a layer's six attention matrices' fp8 twins (ink2cc_af8: q, r, gate, k, v, o), NULL where none */
    ColiCudaTensor *t_lm, **t_q, **t_k, **t_v, **t_r, **t_o, **t_ag, **t_sink, **t_router, **t_wp[2];
    ColiCudaTensor **t_lg;                     /* the loop's gates, [layer][q, k, v, mlp][down, forget, gain] */
    int NS;                                    /* state layers (n_state): kc, vc, cap, dlo, dhi, o_csd by them */
    CcBuf **kc, **vc, *rings;                 /* rings: every state layer's four convolution states, at o_csd */
    CcBuf *rings_alt, *kv_ring_k, *kv_ring_v; /* the conv rings' ping-pong twin; a spare K/V ring pair for the sliding layers */
    uint8_t *ring_sel;                        /* [4 * NS] active bank selector (0 = rings, 1 = rings_alt) */
    int *cap, *dlo, *dhi, *dev_lo, *dev_hi;   /* dlo..dhi: host->dev dirty; dev_lo..dev_hi: dev->host dirty (mutually exclusive) */
    /* a conversation parked on the device (ink2cc_park_dev_save): its first pk_n rows of every state layer's K/V and
     * its convolution states in pk_buf (on the device, else mapped host memory), the dev->host ranges and caches it had */
    CcBuf *pk_buf, **pk_kc, **pk_vc;
    int pk_on, pk_n, *pk_lo, *pk_hi;
    size_t pk_csd_off;
    unsigned pk_gen, mirror_gen;              /* mirror_gen: the K/V mirrors' allocation (a park outlives none) */
    size_t vs_off, *o_csd, csd_n;
    int cs_where, host_zero;
    CcRegion *rg; size_t rg_cap;              /* persistent host scratch for cc_copy_regions */
    uint16_t *sync_stage; size_t sync_stage_n; /* ink2cc_sync_host's halves on their way to the host's floats */
    int *dq;                                  /* [2*NS] decode steps, another [2*NS] for deferred books on L4 */
    int dm_defer, dm_pending;                 /* prior successful S=1 frame in dm_ids, with queue at dq + 2*NS */
    const ColiCudaInk2ChainOps *graph_ops;
    void *graph;
    int graph_next;
    unsigned graph_epoch;
    unsigned long long graph_frame, graph_captures, graph_replays, graph_declines;
    CcBuf *x, *res, *blk, *hq, *hk, *hv, *nq, *nk, *nv, *q, *kvs, *r, *gt, *ctx, *a, *mo, *dyn, *ts, *lg, *fin;
    int kvs_defer, kvs_pend, kvs_pend_v;        /* the attention's K/V scatter, launched with the next sconv */
    CcInk2KvScatter kvs_pend_ks;
    CcBuf *nq_q8, *ctx_q8;                     /* S=1 pre-quantized Q8_0 device buffers (0 quant launches) */
    CcBuf *h2d, *lgd, *kvd, *csd, *outd, *xd, *routed, *pf_cntd;
    CcBuf *lgv_d, *tk_scr, *tk_out, *f8xh;   /* f8xh: ink2_f8mv's inputs as halves */
    CcBuf *lt_scr, *lt_ws;                   /* ink2_f8mm's rows as codes and cuBLASLt's workspace */
    int tk_zeroed, cand_now;          /* tk_scr's counts zeroed; this forward hands its sampler the top 128 */
    CcBuf *xpre, *xprev, *pblk, *msg[4], *hn2, *lz, *lf, *lgv;   /* the loop's passes */
    /* the visit-major super-batch: its buffers over several windows, and views bound again for each window */
    int vm_rows, vm_wins;
    CcBuf *vm_x, *vm_blk, *vm_nq, *vm_xpre, *vm_pblk, *vm_lmeta, *vm_cntd;
    Ink2VmViews vm_views[32];                  /* owners: one set per window, or just set 0 rebound in turn */
    CcBuf *vw_x, *vw_blk, *vw_nq, *vw_xpre, *vw_pblk, *vw_lmeta;  /* borrowed for the current window */
    CcBuf *vw_mo;                              /* the scatter's own view of the expert arena */
    float *vm_ts_h; size_t vm_ts_cap;
    /* the routed experts in the frame: the table ([L][E] CcExpert, then the scales' pairs at
     * dm_esc_off bytes), per layer whether it runs there and cc_moe's formats; the ids [NS][8][K]
     * (dm_ids_dev on device, copied once to CC_DOWN dm_ids for host books), weights, hidden rows, routed sum */
    int dm_state;                              /* 0 untried, 1 on, -1 off */
    int dm_read; unsigned dm_epoch;
    uint8_t *dm_on; int *dm_fmt, *dm_gs, *dm_fmtd;
    uint32_t *dm_ent; CcExpert *dm_tabh; float *dm_esch;
    CcBuf *lg_half;                            /* prompt controllers in their GEMM input format */
    int shared_tiles;                          /* all experts in 16x128 tiles, shared arithmetic */
    const void **dm_rep_g;                     /* the experts' ex.g device pointers now repacked to planar 16 */
    size_t dm_esc_off;
    CcBuf *dm_tab, *dm_ids, *dm_ids_dev, *dm_w, *dm_hid, *dm_y, *kvl;
    unsigned long long dm_layers, dm_reads;
    /* reusable host scratch for on-device prefill MoE (CC_INK2_L4_PREFILL_MOE) */
    int pf_cap, pf_ecap;
    int *pf_idx, *pf_keff, *pf_ib, *pf_pos, *pf_tok, *pf_exp, *pf_ofs, *pf_cnt, *pf_cur;
    float *pf_wgt, *pf_weff;
    float *host_routed;
    int kvh, kvh_set, moe_rows;                /* COLI_CUDA_KV16 float16 mirrors & 42ae8c3f MOE_ROWS */
    unsigned long long forwards;
    double host_ms;
    int dm_rows;                               /* the rows the step's buffers hold: CC_MOE_FRAME_ROWS (a decode step's), a
                                                * prompt chunk's where the backend runs a GGUF's experts on its rows
                                                * (CC_INK2_MOE_ROWS; the chunks then that size at most) */
    /* CUDA graphs (INK2_CC_GRAPH, default on): whole-forward single graph when all layers are in-frame,
     * falling back to per-step segments 0 (pre-attn) and 1 (post-attn+moe) */
    int g_on, g_steps;
    Ink2CcGraph *gr, *gr_full;
    CcBuf *pb_dev, *rel_part;
    unsigned long long g_tick, g_capture, g_launch, g_eager, g_full_capture, g_full_launch;
    int kv8;                                   /* ... or in fp8 (ink2cc_kv8_want, relattn_kv8), decided with kvh */
    /* KV_SLOTS > 1 (inkling.c's serve_mux): a place a conversation, its K/V and convolution states on the card
     * (ink2cc_conv_*); conv_cur the place the chain's arrays are now; a multiplexed step's rows and places */
    struct Ink2ccConv *conv; int nconv, conv_cur, conv_full;
    unsigned long long conv_clock, conv_handed, mux_steps, mux_rows, mux_host_steps;
    const InkRow *mx_rows; struct Ink2ccConv **mx_conv;
    /* the rows ops' tables (cc_ink2_rows_ready): each row's convolution states' address, each state layer's K and V
     * addresses a row (INK2CC_MXR a layer), each row's position; the split's tiles (mx_nc) */
    CcBuf *mx_rtab, *mx_ktab, *mx_vtab, *mx_pos; int mx_nc_glob, mx_nc_loc, mx_rows_ops;
    unsigned long long mx_g_capture, mx_g_launch, mx_g_eager;   /* the multiplexed steps' whole-forward graphs */
    /* a prompt chunk's K/V rows to the host's cache on a thread of their own while the next chunk runs (ink2cc_kvw) */
    pthread_t kvw_t; int kvw_on, kvw_n, kvw_pb, kvw_ndq, kvw_done; int *kvw_dq; Model *kvw_m;
    /* what the layer's attention epilogue took (ink2cc_attn_dyn_pb's cc_ink2_attn_ep): 1 the gate and the halves, 2 the
     * K/V copy; ink2cc_attn_post skips them */
    int ep_done;
} Ink2CuChain;
#define INK2CC_MXR 16   /* a multiplexed step's rows at most (KV_SLOTS <= 16): the tables' stride */
typedef struct Ink2ccConv {
    int slot; unsigned long long used;
    CcBuf **kc, **vc, *rings;
    int *cap, *dlo, *dhi, cs_where, host_zero;
} Ink2ccConv;

static void ink2cc_fatal(const char *what) {
    fprintf(stderr, "[CUDA] inkling2 chain: %s -- stopping (COLI_CUDA_CHAIN=0 keeps the state on the CPU)\n", what);
    exit(1);
}
static int ink2cc_maxb(const Cfg *c) {
    int blk = c->res_block > 0 ? c->res_block : 1;
    return (c->n_layers + blk - 1) / blk;
}
static int ink2cc_geometry_ok(const Model *m, int say) {
    const Cfg *c = &m->c; int dr = c->d_rel, CK = c->conv_k;
    if (c->loop_p > 1 && !(cc_ink2_caps() & CC_INK2_LOOPGATE)) {
        if (say) fprintf(stderr, "[CUDA] inkling2 chain: the backend has no loop gate (an older build); the loop's passes "
                                 "(Inkling-2-Mini) run on the per-matrix path\n");
        return 0;
    }
    for (int i = 0; i < c->n_layers; i++) {
        const Layer *l = &m->L[i];
        int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i);
        if (!l->x2 || hd > 256 || hd < 1 || KV < 1 || H % KV || dr < 1 || dr > 64 || L_EXT(c, i) < 1 || CK < 1 || CK > 9 ||
            (c->local[i] && c->window < 1) || !c->sparse[i] || c->n_shared > 0 || ink2cc_maxb(c) > 15) {
            if (say)
                fprintf(stderr, "[CUDA] inkling2 chain: a geometry its shaders do not take (layer %d: head dim %d, %d/%d heads, "
                                "bias bank %d x %d, %d taps, %d block states); per-matrix path\n",
                        i, hd, H, KV, dr, L_EXT(c, i), CK, ink2cc_maxb(c));
            return 0;
        }
    }
    return 1;
}

/* This run's profile: the card, when one conversation owns the chain and the card and the opened checkpoint
 * are a pair of inkling2_cuda_profile.h; Q36_GPU_NONE otherwise, and the public chain runs every step.
 * Decided once, by the first of the tier's plan (ink2cc_plan_bytes) and the chain's start: both come after
 * the backend has the device and before the chain has a context, and the plan counts the buffers of the
 * forward that will run. */
static int g_ink2_profile = -1;
static int g_ink2_legacy;   /* selected before either the memory plan or the attention uploads */
static int ink2cc_profile(const Model *m) {
    if (g_ink2_profile >= 0) return g_ink2_profile;
    g_ink2_profile = Q36_GPU_NONE;
    if (!cc_ink2_single_ready(g_ink_mux_slots)) return g_ink2_profile;
    const Cfg *c = &m->c;
    const Ink2Shape shape = {c->n_layers, c->hidden, c->moe_inter, c->n_experts, c->topk, c->unpad_vocab};
    const int card = cc_ink2_device_profile(g_ink_cuda_dev);
    /* the GGUF's own blocks: a dense-int4g64 folder beside it holds other weights for the dense matrices */
    const int k = card && m->gx && !m->has_q ? ink2_cuda_checkpoint(card, &m->S, getenv("SNAP"), &shape)
                                             : INK2_CHECKPOINT_NONE;
    if (k) {
        const char *legacy = getenv("COLI_CUDA_INK2_LEGACY");
        g_ink2_profile = card;
        g_ink2_legacy = legacy && !strcmp(legacy, "1");
    }
    if (k) fprintf(stderr, "[CUDA] inkling2: the profile of this card for %s: one conversation's forward (%s)\n",
                   ink2_checkpoints[k].file.name, g_ink2_legacy ? "legacy GGUF" : "shared arithmetic");
    else fprintf(stderr, "[CUDA] inkling2: no profile for this card and checkpoint: the public chain\n");
    return g_ink2_profile;
}
/* Keep one owner for a conversation's KV and convolution rings, including CPU fallbacks.
 * The row count is not an owner: even a one-row step may belong to a multiplexed serve. */
static int ink2cc_single_path(void) {
    return g_ink2_profile > 0;
}
static int ink2cc_legacy_math(void) {
    return ink2cc_single_path() && g_ink2_legacy;
}
static int ink2cc_graph_wanted(void) {
    const char *e = getenv("INK2_CC_GRAPH");
    return !(e && *e == '0');
}
/* COLI_CUDA_KV16 (on): the K/V mirrors in float16 (relattn_kv16), where the module takes them; the host's cache stays
 * float32: the device's attention reads each earlier position rounded to the nearest half */
static int ink2cc_kvh_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_KV16"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_kv16_ready(int single) { return single ? cc_ink2_l4_kv16_ready() : cc_relattn_kv16_ready(); }
/* COLI_INK2_KV_FP8 (on): the K/V rings in fp8, the reference engine's default K/V cache (relattn_kv8: a row of 128 codes
 * and its scale, 144 bytes), where every head is of 128 */
static int ink2cc_kv8_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_KV_FP8"); on = !(e && *e == '0'); }
    return on;
}
static size_t ink2cc_kves_plan(void) {
    if (!ink2cc_legacy_math() && ink2cc_kv8_want() && (!cc_ops() || cc_relattn_kv8_ready())) return 2;   /* 144 / 128 bytes: within the float16's */
    return ink2cc_kvh_want() && (!cc_ops() || ink2cc_kv16_ready(ink2cc_legacy_math())) ? 2 : 4;
}
/* a ring's bytes: KV heads x cap positions of hd values in the chain's form */
static size_t ink2cc_ring_bytes(int kv8, int kvh, int KV, int cap, int hd) {
    return kv8 ? (size_t)KV * cap * 144 : (size_t)KV * cap * hd * (kvh ? 2 : sizeof(float));
}
/* COLI_CUDA_CHAIN_MOE_ROWS (on): a prompt chunk's routed experts in the frame too, where the backend has CC_INK2_MOE_ROWS */
static int ink2cc_moe_rows_want(int fallback) {
    const char *e = getenv("COLI_CUDA_CHAIN_MOE_ROWS");
    return e && *e ? *e != '0' : fallback;
}
static int ink2cc_chunk_rows(void);
/* the rows the plan counts for the routed experts' device buffers: a prompt chunk's where they may run there */
static size_t ink2cc_dm_rows_plan(void) {
    return ink2cc_moe_rows_want(1) && (!cc_ops() || (cc_ink2_caps() & CC_INK2_MOE_ROWS)) ? (size_t)ink2cc_chunk_rows() : CC_MOE_FRAME_ROWS;
}
/* The device bytes the chain will take beside the dense matrices (placed already by the
 * per-matrix path): the f32 router, sink and dynamic-tap projections, the parameters, the
 * convolution states, the K/V mirrors at the served context (ink_ctx_max), the loop's gates and
 * state, the routed experts' table and buffers and the scratch of a prompt chunk of 256 rows. The
 * tier's budget leaves them (ink_vk_dense_bytes). */
static size_t ink2cc_plan_bytes(const Model *m) {
    const Cfg *c = &m->c;
    (void)ink2cc_profile(m);   /* the buffers below are the single-conversation forward's or the public chain's */
    size_t D = (size_t)c->hidden, E = (size_t)c->n_experts, CK = (size_t)c->conv_k, K = (size_t)c->topk, b = 0, row = 0;
    int t = ink_ctx_max() + 8;
    if (coli_kv_plan()) g_ink_kv_plan_t = t;
    size_t kvm = 0;
    for (int v = 0; v < c->n_state; v++) { size_t kvo = (size_t)L_KV(c, v) * L_HD(c, v); if (kvo > kvm) kvm = kvo; }
    for (int v = c->n_layers; v < c->n_state; v++) {                   /* the loop's later passes' state */
        size_t kvo = (size_t)L_KV(c, v) * L_HD(c, v);
        b += (2 * kvo + 2 * D) * (CK - 1) * 4 * 2 + 2 * kvo * (size_t)kv_ring_rows(c, v, t) * ink2cc_kves_plan();
    }
    if (c->loop_p > 1) {                                               /* the gates and the queries */
        size_t nl = (size_t)(c->loop_e - c->loop_s), r = (size_t)c->loop_r;
        b += nl * 4 * (r * 2 * D + 2 * D * r) * 4 + nl * 4 * D * 4;
    }
    for (int i = 0; i < c->n_layers; i++) {
        size_t H = (size_t)L_HEADS(c, i), KV = (size_t)L_KV(c, i), hd = (size_t)L_HD(c, i), kvo = KV * hd;
        b += (E + H) * D * 4;                                          /* router, sinks */
        if (!c->local[i]) b += 2 * KV * CK * D * 4;                   /* the dynamic taps' projections */
        b += (6 * D + H * hd + H * c->d_rel + (size_t)c->d_rel * L_EXT(c, i) + 2 * kvo * CK + 2 * D * CK + E) * 4;
        b += (2 * kvo + 2 * D) * (CK - 1) * 4 * 2;                     /* the states and their read-back */
        b += 2 * kvo * (size_t)kv_ring_rows(c, i, t) * ink2cc_kves_plan();   /* the K/V mirror */
        size_t r1 = (14 * D + 3 * H * hd + 4 * kvo + H * c->d_rel + 2 * E + KV * CK + 2 * H) * 4;
        if (r1 > row) row = r1;
    }
    if (c->loop_p > 1) row += ((size_t)(7 + ink2cc_maxb(c)) * D + (size_t)c->loop_r) * 4;   /* a row's loop scratch */
    /* the routed experts in the frame: the table and its scales, the ids, the weights, the hidden rows, the sum, kvl */
    if (!ink2cc_legacy_math()) {
        const size_t r = ink2cc_dm_rows_plan();
        b += (size_t)c->n_layers * E * (sizeof(CcExpert) + 8) + (size_t)c->n_state * r * K * 4 +
             cc_moe_hid_floats((int)r, (int)K, (int)D, c->moe_inter, (int)E) * 4 + r * D * 4;
    } else {
        const size_t R8 = CC_MOE_FRAME_ROWS;
        b += (size_t)c->n_layers * E * (sizeof(CcExpert) + 8) + (size_t)c->n_state * R8 * K * 4 + R8 * K * 4 +
             cc_moe_hid_floats((int)R8, (int)K, (int)D, c->moe_inter, (int)E) * 4 + R8 * D * 4 + (size_t)c->n_state * 2 * R8 * kvm * 4;
    }
    return b + row * 256 + (size_t)c->unpad_vocab * 4 + ((size_t)ink2cc_maxb(c) * D * 4) * 256;
}

static Ink2CuChain *ink2cc_of(Model *m) { return (Ink2CuChain *)m->ink2cuchain; }
static Ink2CuChain *ink2cc_new(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (ch) return ch;
    if (!(ch = calloc(1, sizeof *ch))) return NULL;
    m->ink2cuchain = ch;
    int L = m->c.n_layers, NS = m->c.n_state;
    ch->NS = NS; ch->single = ink2cc_single_path(); ch->legacy = ink2cc_legacy_math();
#define INK2CC_ARR(f, T) (ch->f = calloc((size_t)L, sizeof(T)))
#define INK2CC_ARS(f, T) (ch->f = calloc((size_t)NS, sizeof(T)))
    if (!INK2CC_ARR(o_n1, size_t) || !INK2CC_ARR(o_n2, size_t) || !INK2CC_ARR(o_n3, size_t) || !INK2CC_ARR(o_post, size_t) ||
        !INK2CC_ARR(o_qc, size_t) || !INK2CC_ARR(o_rc, size_t) || !INK2CC_ARR(o_relp, size_t) || !INK2CC_ARR(o_cw[0], size_t) ||
        !INK2CC_ARR(o_cw[1], size_t) || !INK2CC_ARR(o_cw[2], size_t) || !INK2CC_ARR(o_cw[3], size_t) || !INK2CC_ARR(o_aq, size_t) ||
        !INK2CC_ARR(o_mq, size_t) || !INK2CC_ARR(o_rb, size_t) || !INK2CC_ARR(t_q, void *) || !INK2CC_ARR(t_k, void *) ||
        !INK2CC_ARR(t_v, void *) || !INK2CC_ARR(t_r, void *) || !INK2CC_ARR(t_o, void *) || !INK2CC_ARR(t_ag, void *) ||
        !INK2CC_ARR(t_sink, void *) || !INK2CC_ARR(t_router, void *) || !INK2CC_ARR(t_wp[0], void *) || !INK2CC_ARR(t_wp[1], void *) ||
        !INK2CC_ARS(kc, void *) || !INK2CC_ARS(vc, void *) || !INK2CC_ARS(cap, int) || !INK2CC_ARS(dlo, int) ||
        !INK2CC_ARS(dhi, int) || !INK2CC_ARS(dev_lo, int) || !INK2CC_ARS(dev_hi, int) || !INK2CC_ARS(pk_kc, void *) ||
        !INK2CC_ARS(pk_vc, void *) || !INK2CC_ARS(pk_lo, int) || !INK2CC_ARS(pk_hi, int)) return NULL;
#undef INK2CC_ARR
#undef INK2CC_ARS
    /* COLI_CUDA_INK2_DEFER_BOOKS=0: on an L4, a decode step's expert books written after every step, not when a step
     * needs them; COLI_CUDA_INK2_GRAPH: the decode step replayed as a CUDA graph, on an L4 unless 0, elsewhere if 1 */
    const char *defer = getenv("COLI_CUDA_INK2_DEFER_BOOKS");
    ch->dm_defer = ch->single && g_ink2_profile == INK2_GPU_L4 && !(defer && !strcmp(defer, "0"));
    const char *graph = getenv("COLI_CUDA_INK2_GRAPH");
    const ColiCudaInk2ChainOps *ops = ch->legacy ? cc_ink2_ops() : NULL;
    const int graph_want = (graph && *graph) ? !strcmp(graph, "1") : (g_ink2_profile == INK2_GPU_L4);
    if (ch->legacy && ink2cc_graph_wanted() && graph_want && (cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS) &&
        ops && ops->size >= offsetof(ColiCudaInk2ChainOps, ink2_graph_free) + sizeof ops->ink2_graph_free &&
        ops->ink2_graph_begin && ops->ink2_graph_end && ops->ink2_graph_launch && ops->ink2_graph_free)
        ch->graph_ops = ops;
    if (!(ch->o_csd = calloc((size_t)4 * NS, sizeof(size_t))) || !(ch->ring_sel = calloc((size_t)4 * NS, 1)) ||
        !(ch->t_lg = calloc((size_t)L * 12, sizeof(void *))) ||
        !(ch->t8 = calloc((size_t)L * 6, sizeof(void *))) ||
        !(ch->dq = calloc((size_t)(ch->dm_defer ? 4 : 2) * NS, sizeof(int)))) return NULL;
    return ch;
}

static void ink2cc_flush_books(Model *m);
static int ink2cc_sync_expert_layout(Ink2CuChain *ch, Model *m, int want_p16);
static int ink2cc_sync_dense_q8_layout(Ink2CuChain *ch, Model *m, int want_p16);


static void ink2cc_vm_buffers_free(Ink2CuChain *ch) {
    /* The current window borrows its descriptors; with FP16 rows its nq is the chain's scratch. */
    ch->vw_x = ch->vw_blk = ch->vw_nq = ch->vw_xpre = ch->vw_pblk = ch->vw_lmeta = NULL;
    for (size_t w = 0; w < sizeof ch->vm_views / sizeof ch->vm_views[0]; w++) {
        Ink2VmViews *v = &ch->vm_views[w];
        cc_free(v->x); cc_free(v->blk); cc_free(v->nq); cc_free(v->xpre); cc_free(v->pblk); cc_free(v->lmeta);
        *v = (Ink2VmViews){0};
    }
    cc_free(ch->vw_mo); ch->vw_mo = NULL;
    free(ch->vm_ts_h); ch->vm_ts_h = NULL; ch->vm_ts_cap = 0;
    CcBuf **vms[] = {&ch->vm_x, &ch->vm_blk, &ch->vm_nq, &ch->vm_xpre, &ch->vm_pblk, &ch->vm_lmeta, &ch->vm_cntd};
    for (size_t k = 0; k < sizeof vms / sizeof vms[0]; k++) { cc_free(*vms[k]); *vms[k] = NULL; }
    ch->vm_rows = ch->vm_wins = 0;
}

static void ink2cc_drop_graph(Ink2CuChain *ch) {
    if (ch->graph) ch->graph_ops->ink2_graph_free(ch->graph);
    ch->graph = NULL;
    ch->graph_frame = 0;
}

/* The chain's own device memory freed (the per-matrix path's copies of the dense matrices stay). */
static void ink2cc_free_graphs(Ink2CuChain *ch) {
    if (!ch) return;
    if (ch->gr) {
        for (size_t k = 0; k < (size_t)ch->g_steps * INK2G_SEGS * INK2G_WAYS; k++) {
            cc_graph_free(ch->gr[k].exec);
            ch->gr[k].exec = NULL;
        }
    }
    if (ch->gr_full) {
        for (size_t k = 0; k < INK2G_FULL_WAYS; k++) {
            cc_graph_free(ch->gr_full[k].exec);
            ch->gr_full[k].exec = NULL;
        }
    }
}
/* The chain's own device memory freed (the per-matrix path's copies of the dense matrices stay). */
static void ink2cc_kvw_join(Ink2CuChain *ch);
/* The Q8_0 projections belong to the per-matrix path too. Return
 * them in file order. If a failed transfer left a partial conversion,
 * keep only the original GGUF blocks for the host's fallback. */
static void ink2cc_return_dense(Ink2CuChain *ch, Model *m) {
    if (!ch->dense_p16) return;
    if (cc_ready() && !cc_lost() && ink2cc_sync_dense_q8_layout(ch, m, 0)) return;
    ch->failed = 1;
    ch->dense_p16 = 0;
    for (int i = 0; i < m->c.n_layers; i++) {
        Layer *l = &m->L[i];
        Wt *wt[] = {&l->q, &l->k, &l->v, &l->r, &l->o, &l->ag};
        for (size_t j = 0; j < sizeof wt / sizeof wt[0]; j++) {
            if (wt[j]->cut && wt[j]->cutf == 108 && wt[j]->gq) {
                coli_cuda_tensor_free((ColiCudaTensor *)wt[j]->cut);
                wt[j]->cut = NULL; wt[j]->cutf = 0;
            }
        }
        ch->t_q[i] = ch->t_k[i] = ch->t_v[i] = ch->t_r[i] = ch->t_o[i] = ch->t_ag[i] = NULL;
    }
}
/* Only the fully resident tier can lend its weights to the shared chain.
 * Give them back in file order before a host step can address the tier.
 * If the table changed or the device failed, never follow stale pointers. */
static void ink2cc_release_shared_tiles(Ink2CuChain *ch, Model *m) {
    if (!ch->shared_tiles) return;
    ch->shared_tiles = 0;
    ink2cc_drop_graph(ch);
    ink2cc_free_graphs(ch);
    ink2cc_return_dense(ch, m);
    if (!cc_ready() || cc_lost() || ch->dm_epoch != cut_epoch() || !ink2cc_sync_expert_layout(ch, m, 0)) {
        fprintf(stderr, "[CUDA] inkling2 chain: expert table unavailable, reverting to host experts\n");
        cut_shutdown();
        ch->dm_state = -1;
    }
    if (cc_ready() && !cc_lost()) (void)cc_ink2_shared_table(NULL, NULL);
    cc_free(ch->lg_half); ch->lg_half = NULL;
    free(ch->dm_rep_g); ch->dm_rep_g = NULL;
}
static void ink2cc_free_own(Model *m, Ink2CuChain *ch) {
    ink2cc_flush_books(m);
    if (cc_ready()) cc_finish();
    ink2cc_kvw_join(ch);
    ink2cc_release_shared_tiles(ch, m);
    free(ch->kvw_dq); ch->kvw_dq = NULL;
    ink2cc_drop_graph(ch);
    ink2cc_free_graphs(ch);
    free(ch->gr); ch->gr = NULL;
    free(ch->gr_full); ch->gr_full = NULL;
    ch->g_on = 0;
    cc_free(ch->pb_dev); ch->pb_dev = NULL;
    cc_free(ch->rel_part); ch->rel_part = NULL;

    if (ch->legacy && cc_ready() && !cc_lost()) {
        if (ch->dm_tabh && ch->dm_rep_g) (void)ink2cc_sync_expert_layout(ch, m, 0);
        if (ch->t_q) (void)ink2cc_sync_dense_q8_layout(ch, m, 0);
    }
    for (int i = 0; i < m->c.n_layers; i++) {
        ColiCudaTensor **own[] = {&ch->t_sink[i], &ch->t_router[i], &ch->t_wp[0][i], &ch->t_wp[1][i]};
        for (size_t k = 0; k < sizeof own / sizeof own[0]; k++) { if (*own[k]) coli_cuda_tensor_free(*own[k]); *own[k] = NULL; }
        ch->t_q[i] = ch->t_k[i] = ch->t_v[i] = ch->t_r[i] = ch->t_o[i] = ch->t_ag[i] = NULL;   /* the per-matrix path's */
        for (int k = 0; k < 12; k++) { ColiCudaTensor **t = &ch->t_lg[(size_t)i * 12 + k]; if (*t) coli_cuda_tensor_free(*t); *t = NULL; }
    }
    for (int v = 0; v < ch->NS; v++) {
        cc_free(ch->kc[v]); cc_free(ch->vc[v]); ch->kc[v] = ch->vc[v] = NULL;
        ch->dlo[v] = ch->dhi[v] = ch->dev_lo[v] = ch->dev_hi[v] = 0;
    }
    cc_free(ch->kv_ring_k); ch->kv_ring_k = NULL;
    cc_free(ch->kv_ring_v); ch->kv_ring_v = NULL;
    cc_free(ch->pk_buf); ch->pk_buf = NULL; ch->pk_on = 0; ch->mirror_gen++;
    cc_free(ch->emb_q8); ch->emb_q8 = NULL; ch->emb_rows = 0; ch->lg_bf16_ok = 0;
    cc_free(ch->ids_up); ch->ids_up = NULL;
    ch->t_lm = NULL;
    ink2cc_vm_buffers_free(ch);
    CcBuf **dm[] = {&ch->dm_tab, &ch->dm_ids, &ch->dm_ids_dev, &ch->pf_cntd, &ch->dm_w, &ch->dm_hid, &ch->dm_y, &ch->kvl, &ch->lgv_d, &ch->tk_scr, &ch->tk_out, &ch->f8xh, &ch->lt_scr, &ch->lt_ws};
    ch->tk_zeroed = 0;
    for (size_t k = 0; k < sizeof dm / sizeof dm[0]; k++) { cc_free(*dm[k]); *dm[k] = NULL; }
    ch->dm_read = 0; ch->dm_state = -1;
    free(ch->rg); ch->rg = NULL; ch->rg_cap = 0;
    free(ch->sync_stage); ch->sync_stage = NULL; ch->sync_stage_n = 0;
    free(ch->pf_idx); free(ch->pf_keff); free(ch->pf_ib); free(ch->pf_pos);
    free(ch->pf_tok); free(ch->pf_exp); free(ch->pf_ofs); free(ch->pf_cnt);
    free(ch->pf_cur); free(ch->pf_wgt); free(ch->pf_weff);
    ch->pf_idx = ch->pf_keff = ch->pf_ib = ch->pf_pos = ch->pf_tok = ch->pf_exp = ch->pf_ofs = ch->pf_cnt = ch->pf_cur = NULL;
    ch->pf_wgt = ch->pf_weff = NULL; ch->pf_cap = ch->pf_ecap = 0;
    cc_free(ch->rings_alt); ch->rings_alt = NULL;
    if (ch->ring_sel) memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
    cc_free(ch->rings); ch->rings = NULL;
    cc_free(ch->prm); ch->prm = NULL;
    ch->cs_where = INK2CC_HOST; ch->host_zero = 0;
    ch->kv8 = ch->kvh = ch->kvh_set = ch->moe_rows = 0;
    ch->max_t = 0; ch->hostK = NULL;
}
static CcRegion *ink2cc_rg(Ink2CuChain *ch, size_t need) {
    if (need > ch->rg_cap) {
        CcRegion *p = realloc(ch->rg, need * sizeof *p);
        if (!p) return NULL;
        ch->rg = p; ch->rg_cap = need;
    }
    return ch->rg;
}

/* A dense matrix [O x I] as the backend's tensor, shared with the per-matrix path (W.cut): f32
 * rows as they are; bf16 rows as a GGUF's BF16 (type 30: the same bytes), read back once from the
 * CUDA build's own backend where it holds them, freed there before the upload; a GGUF's blocks as
 * the file has them (ink2_cuda_gguf_dense puts them up at the start). NULL: a form the backend
 * does not take. */
static ColiCudaTensor *ink2cc_mat(Wt *w, int I, int O) {
    if (w->cut) return (ColiCudaTensor *)w->cut;
    ColiCudaTensor *t = NULL;
    int fmt;
    if (w->f) {
        fmt = 0;
        if (!coli_cuda_tensor_upload(&t, w->f, NULL, 0, I, O, g_ink_cuda_dev)) return NULL;
    } else if (w->h || w->dev) {
        fmt = 130;
        uint16_t *tmp = NULL;
        const void *src = w->h;
        const size_t n = (size_t)I * O * 2;
        if (!src) {
            if (!(tmp = malloc(n)) || ink_cuda_download(tmp, w->dev, n)) { free(tmp); return NULL; }
            ink_cuda_free(w->dev);
            w->dev = NULL;
            src = tmp;
        }
        int ok = coli_cuda_tensor_upload(&t, src, NULL, 130, I, O, g_ink_cuda_dev);
        if (!ok && tmp) w->dev = ink_cuda_upload(tmp, n);   /* back where it was */
        free(tmp);
        if (!ok) return NULL;
    } else if (w->gq) {
        /* a GGUF's blocks (cuda_bd.cuh), the rows the loader interleaved by 16 back to the file's
         * first; the head's unpadded vocabulary stops inside the last group, whose rows qn holds.
         * The host copy stays: the CPU's step reads it where the device declines one. */
        const int b = gq_r16_base(w->gqt), ty = b >= 0 ? b : w->gqt, be = coli_cuda_block_elems(100 + ty);
        if (be <= 0 || I % be || I % 32) return NULL;
        fmt = 100 + ty;
        const int Og = (O + 15) / 16 * 16;
        uint8_t *rows = NULL;
        if (b >= 0) {
            if (w->qn < (int64_t)Og * gq_row_bytes(w->gqt, I) || !(rows = malloc((size_t)gq_row_bytes(ty, I) * (size_t)Og)))
                return NULL;
            gq_r16_unpack(w->gqt, rows, w->gq, Og, I);
        }
        int ok = coli_cuda_tensor_upload(&t, rows ? (const void *)rows : (const void *)w->gq, NULL, fmt, I, O, g_ink_cuda_dev);
        free(rows);
        if (!ok) return NULL;
    } else return NULL;
    w->cut = t; w->cutf = fmt;
    return t;
}
/* an f32 matrix [O][I] of the chain's own (the router, the sinks, the dynamic taps' projections, the loop's gates) */
static int ink2cc_f32(Ink2CuChain *ch, ColiCudaTensor **t, const float *w, int I, int O) {
    if (!w || !coli_cuda_tensor_upload(t, w, NULL, 0, I, O, g_ink_cuda_dev)) return 0;
    if (ch->legacy && ink2_prefill_bf16_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16)) (void)cc_ink2_f32_bf16_prep(*t, w);
    return 1;
}
/* The optional L4 copies consume VRAM. In the shared arithmetic path they
 * must come after the automatic chunk choice, just like the embedding. */
static void ink2cc_prepare_side_projections(Ink2CuChain *ch, Model *m) {
    if (!ink2_prefill_bf16_on() || !(cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16)) return;
    for (int i = 0; i < m->c.n_layers; i++) {
        const Layer *l = &m->L[i];
        (void)cc_ink2_f32_bf16_prep(ch->t_sink[i], l->x2->sink);
        (void)cc_ink2_f32_bf16_prep(ch->t_router[i], l->router);
        if (!m->c.local[i]) {
            (void)cc_ink2_f32_bf16_prep(ch->t_wp[0][i], l->x2->k_wp);
            (void)cc_ink2_f32_bf16_prep(ch->t_wp[1][i], l->x2->v_wp);
        }
    }
}
/* e4m3fn (sign, 4 exponent bits biased 7, 3 mantissa bits; 448 the largest; 0x7F NaN): code b's value, and the code
 * nearest v (ties to the even code) */
static float ink2cc_e4m3_val(int b) {
    const int e = (b >> 3) & 15, mt = b & 7;
    const float v = e ? ldexpf(1.f + mt / 8.f, e - 7) : ldexpf(mt / 8.f, -6);
    return b & 0x80 ? -v : v;
}
static unsigned char ink2cc_e4m3(float v) {
    static float tv[0x7F];
    static int ready;
    if (!ready) { for (int k = 0; k < 0x7F; k++) tv[k] = ink2cc_e4m3_val(k); ready = 1; }
    const unsigned char sg = v < 0 ? 0x80 : 0;
    const float a = fabsf(v);
    if (!(a == a)) return 0x7F;
    if (a >= 448.f) return sg | 0x7E;
    int lo = 0, hi = 0x7E;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (tv[mid] <= a) lo = mid; else hi = mid; }
    const float dl = a - tv[lo], dh = tv[hi] - a;
    return sg | (unsigned char)(dl < dh ? lo : dh < dl ? hi : (lo & 1) ? hi : lo);
}
/* a loop gate's matrices in fp8 as the reference engine keeps its controllers': e4m3 of w / sc, sc = max(amax / 448,
 * 1e-12) over the down matrix, and one over the forget and gain matrices together; held as fmt 8 tensors whose block
 * scales are all sc. COLI_INK2_CTRL_FP8=0: f32 */
static int ink2cc_lg_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_CTRL_FP8"); on = !(e && *e == '0'); }
    return on;
}
static float ink2cc_lg_scale(const float *a, size_t na, const float *b, size_t nb) {
    float amax = 0.f;
    for (size_t k = 0; k < na; k++) amax = fmaxf(amax, fabsf(a[k]));
    for (size_t k = 0; b && k < nb; k++) amax = fmaxf(amax, fabsf(b[k]));
    return fmaxf(amax * (1.0f / 448.0f), 1e-12f);
}
static inline unsigned char ink2cc_e4m3_fast(float v);
/* Unlike the attention weight converter, the original loop controller
 * canonicalizes exact -0 to +0 before choosing the E4M3 sign. */
static inline unsigned char ink2cc_lg_code(float v) {
    return v == 0.f ? 0 : ink2cc_e4m3_fast(v);
}
static int ink2cc_lg8(ColiCudaTensor **t, const float *w, int I, int O, float sc) {
    const int bi = (I + 127) / 128, bo = (O + 127) / 128;
    unsigned char *q = malloc((size_t)I * O);
    float *scs = malloc(sizeof *scs * (size_t)bi * bo);
    int ok = q && scs;
    const float inv = 1.0f / sc;
    for (size_t k = 0; ok && k < (size_t)bi * bo; k++) scs[k] = sc;
    if (ok && ink2cc_single_path()) {
#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)I * O; k++) q[k] = ink2cc_lg_code(w[k] * inv);
    } else {
        for (size_t k = 0; ok && k < (size_t)I * O; k++) q[k] = ink2cc_e4m3(w[k] * inv);
    }
    ok = ok && coli_cuda_tensor_upload(t, q, scs, 8, I, O, g_ink_cuda_dev);
    free(q); free(scs);
    return ok;
}
/* fmt 8 tensors want the e4m3 table on the device (deepseek_v4_cuchain.h does the same): 1 there */
static int ink2cc_f8_lut(void) {
    static int lut = -1;
    if (lut < 0) {
        float tb[256];
        for (int k = 0; k < 256; k++) tb[k] = (k & 0x7F) == 0x7F ? NAN : ink2cc_e4m3_val(k);
        lut = coli_cuda_fp8_set_lut(tb);
        /* a prompt chunk's rows of fp8 matrices on the f16 tiles, as the reference engine's prompt runs its fp8 matrices
         * on the tensor cores (deepseek_v4_cuchain.h sets it too) */
        if (lut == 1) setenv("COLI_CUDA_F8_TILES", "1", 0);
    }
    return lut;
}
/* e4m3fn nearest v, ties to the even code, past 448 448 (the hardware's satfinite conversion): ink2cc_e4m3's codes
 * (the same for every float) from the float's bits, for the attention's hundreds of millions of weights */
static inline unsigned char ink2cc_e4m3_fast(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    const unsigned char sg = (u >> 31) ? 0x80 : 0;
    u &= 0x7FFFFFFFu;
    if (u > 0x7F800000u) return 0x7F;
    float a;
    memcpy(&a, &u, 4);
    if (a >= 448.f) return sg | 0x7E;
    if (a < 0.015625f) return sg | (unsigned char)(int)rintf(a * 512.f);   /* below 2^-6: steps of 2^-9 */
    int E = (int)(u >> 23) - 120;
    uint32_t mt = u & 0x7FFFFFu, mm = mt >> 20, rem = mt & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mm & 1))) mm++;
    if (mm == 8) { mm = 0; E++; }
    return sg | (unsigned char)((E << 3) | (int)mm);
}
static float ink2cc_h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, mt = h & 1023;
    float f;
    if (e == 0) f = ldexpf((float)mt, -24);
    else if (e == 31) f = mt ? NAN : INFINITY;
    else f = ldexpf((float)(mt | 1024), (int)e - 25);
    uint32_t u;
    memcpy(&u, &f, 4);
    u |= s;
    memcpy(&f, &u, 4);
    return f;
}
/* an attention matrix in fp8 as the reference engine's dense path keeps it (quant_q8row_tensor, quant_bf16_tensor):
 * e4m3 of w / sc, sc = max(amax / 448, 1e-12) over the matrix, held as an fmt 8 tensor whose block scales are all sc;
 * from a GGUF's Q8_0 blocks each value q * (d / sc), as theirs q * (a row's scale / sc). Kept beside the file's form
 * (W.cut8): a decode row reads the fp8 one, a prompt chunk the file's blocks on the int8 tiles (the fp8 one's f16 tiles
 * measured slower there). NULL: another form, a device without the e4m3 table or COLI_INK2_ATTN_FP8=0 */
/* a prompt chunk's rows through the fp8 copies by cuBLASLt (ink2_f8mm): COLI_INK2_ATTN_FP8_MM=0 the file's blocks */
static int ink2cc_f8mm_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_ATTN_FP8_MM"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_af8_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_ATTN_FP8"); on = !(e && *e == '0'); }
    return on;
}
/* Q8_0 holds one binary16 scale for 32 signed bytes. For a finite scale
 * the largest magnitude in a block comes from its largest absolute code.
 * Keep the reference's order q * (d * inv) in the encoding pass, including
 * the sign of zero. No additional buffer or change in the upload layout. */
static float ink2cc_q8_to_fp8(const uint8_t *q80, unsigned char *q, size_t blocks) {
    float amax = 0.f;
    #pragma omp parallel for schedule(static) reduction(max : amax)
    for (int64_t b = 0; b < (int64_t)blocks; b++) {
        const uint8_t *bk = q80 + 34 * b;
        const float d = ink2cc_h2f((uint16_t)(bk[0] | bk[1] << 8));
        int peak = 0;
        for (int k = 0; k < 32; k++) {
            const int a = abs((int)(int8_t)bk[2 + k]);
            if (a > peak) peak = a;
        }
        amax = fmaxf(amax, (float)peak * fabsf(d));
    }
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f), inv = 1.0f / sc;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < (int64_t)blocks; b++) {
        const uint8_t *bk = q80 + 34 * b;
        const float scale = ink2cc_h2f((uint16_t)(bk[0] | bk[1] << 8)) * inv;
        for (int k = 0; k < 32; k++) q[32 * b + k] = ink2cc_e4m3_fast((float)(int8_t)bk[2 + k] * scale);
    }
    return sc;
}
static float ink2cc_af8_quant(const Wt *w, const uint8_t *q80, unsigned char *q, int I, int O) {
    const int nb = I / 32;
    if (q80 && ink2cc_single_path()) return ink2cc_q8_to_fp8(q80, q, (size_t)O * nb);
    float amax = 0.f;
    #pragma omp parallel for schedule(static) reduction(max : amax)
    for (long r = 0; r < (long)O; r++) {
        float m = 0.f;
        for (int k = 0; k < I; k++) {
            float v;
            if (w->f) v = w->f[(size_t)r * I + k];
            else if (w->h) { const uint32_t u = (uint32_t)w->h[(size_t)r * I + k] << 16; memcpy(&v, &u, 4); }
            else { const uint8_t *bk = q80 + ((size_t)r * nb + k / 32) * 34; v = (float)(int8_t)bk[2 + k % 32] * ink2cc_h2f((uint16_t)(bk[0] | bk[1] << 8)); }
            m = fmaxf(m, fabsf(v));
        }
        if (m > amax) amax = m;
    }
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f), inv = 1.0f / sc;
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < (long)O; r++)
        for (int k = 0; k < I; k++) {
            float v;
            if (w->f) v = w->f[(size_t)r * I + k] * inv;
            else if (w->h) { const uint32_t u = (uint32_t)w->h[(size_t)r * I + k] << 16; memcpy(&v, &u, 4); v *= inv; }
            else { const uint8_t *bk = q80 + ((size_t)r * nb + k / 32) * 34; v = (float)(int8_t)bk[2 + k % 32] * (ink2cc_h2f((uint16_t)(bk[0] | bk[1] << 8)) * inv); }
            q[(size_t)r * I + k] = ink2cc_e4m3_fast(v);
        }
    return sc;
}
static ColiCudaTensor *ink2cc_af8(Wt *w, int I, int O) {
    if (w->cut8) return (ColiCudaTensor *)w->cut8;
    if (ink2cc_legacy_math() || !ink2cc_af8_on() || I % 32 || ink2cc_f8_lut() != 1) return NULL;
    const size_t n = (size_t)I * O;
    const uint8_t *q80 = NULL;
    uint8_t *rows = NULL;
    if (!w->f && !w->h && w->gq) {
        const int b = gq_r16_base(w->gqt), ty = b >= 0 ? b : w->gqt;
        if (ty != 8) return NULL;   /* Q8_0 alone */
        if (b >= 0) {
            const int Og = (O + 15) / 16 * 16;
            if (w->qn < (int64_t)Og * gq_row_bytes(w->gqt, I) || !(rows = malloc((size_t)gq_row_bytes(ty, I) * (size_t)Og))) return NULL;
            gq_r16_unpack(w->gqt, rows, w->gq, Og, I);
            q80 = rows;
        } else q80 = (const uint8_t *)w->gq;
    } else if (!w->f && !w->h) return NULL;
    unsigned char *q = malloc(n);
    if (!q) { free(rows); return NULL; }
    const float sc = ink2cc_af8_quant(w, q80, q, I, O);
    free(rows);
    const int bi = (I + 127) / 128, bo = (O + 127) / 128;
    float *scs = malloc(sizeof *scs * (size_t)bi * bo);
    ColiCudaTensor *t = NULL;
    for (size_t k = 0; scs && k < (size_t)bi * bo; k++) scs[k] = sc;
    const int ok = scs && coli_cuda_tensor_upload(&t, q, scs, 8, I, O, g_ink_cuda_dev);
    free(q); free(scs);
    if (!ok) return NULL;
    w->cut8 = t;
    return t;
}
/* gate g's three matrices: fp8 (or f32 where the device has no fmt 8, or switched off) */
static int ink2cc_lg(Ink2CuChain *ch, ColiCudaTensor **t, const float *wd, const float *wf, const float *wg, int D, int R) {
    if (!wd || !wf || !wg) return 0;
    if (!ch->legacy && ink2cc_lg_on() && ink2cc_f8_lut() == 1) {
        const float sd = ink2cc_lg_scale(wd, (size_t)2 * D * R, NULL, 0), sgf = ink2cc_lg_scale(wf, (size_t)D * R, wg, (size_t)D * R);
        if (ink2cc_lg8(&t[0], wd, 2 * D, R, sd) && ink2cc_lg8(&t[1], wf, R, D, sgf) && ink2cc_lg8(&t[2], wg, R, D, sgf)) return 1;
        for (int j = 0; j < 3; j++) if (t[j]) { coli_cuda_tensor_free(t[j]); t[j] = NULL; }
    }
    return ink2cc_f32(ch, &t[0], wd, 2 * D, R) && ink2cc_f32(ch, &t[1], wf, R, D) && ink2cc_f32(ch, &t[2], wg, R, D);
}

/* the decode's merged launches, each on unless its variable is 0 */
static int ink2cc_gate3_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_GATE3"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_sconv_kvs_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_SCONV_KVS"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_mix_pair_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_MIX_PAIR"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_sink_fuse_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_SINK_FUSE"); on = !(e && *e == '0'); }
    return on;
}

/* The model's parameters on the device, its tensors resolved; NULL = the chain cannot run. */
static Ink2CuChain *ink2cc_setup(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (ch && ch->tried) return ch->ok ? ch : NULL;
    if (!ch && !(ch = ink2cc_new(m))) return NULL;
    ch->tried = 1;
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, CK = c->conv_k, dr = c->d_rel, E = c->n_experts;
    if (!ink2cc_geometry_ok(m, 1)) return NULL;
    if (!cc_ink_ready() || !cc_muse_ready()) {
        fprintf(stderr, "[CUDA] inkling2 chain: the CUDA backend has no Inkling ops (an older build); per-matrix path\n");
        return NULL;
    }
    const char *what = NULL;
    ch->lg_bf16_ok = (ch->legacy && c->loop_p > 1 && ink2_prefill_bf16_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16)) ? 1 : 0;
    for (int i = 0; i < L && !what; i++) {
        Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
        int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd;
        ColiCudaTensor **t8 = &ch->t8[(size_t)i * 6];
        t8[0] = ink2cc_af8(&l->q, D, H * hd); t8[1] = ink2cc_af8(&l->r, D, H * dr); t8[2] = ink2cc_af8(&l->ag, D, H * hd);
        t8[3] = ink2cc_af8(&l->k, D, kvo); t8[4] = ink2cc_af8(&l->v, D, kvo); t8[5] = ink2cc_af8(&l->o, H * hd, D);
        if (t8[0] && i == 0 && ink2cc_f8mm_on()) cc_ink2_f8mm(NULL, 0, NULL, NULL, 0, NULL, NULL, NULL, NULL);   /* cuBLASLt, outside any frame */
        if (!(ch->t_q[i] = ink2cc_mat(&l->q, D, H * hd)) || !(ch->t_k[i] = ink2cc_mat(&l->k, D, kvo)) ||
            !(ch->t_v[i] = ink2cc_mat(&l->v, D, kvo)) || !(ch->t_r[i] = ink2cc_mat(&l->r, D, H * dr)) ||
            !(ch->t_o[i] = ink2cc_mat(&l->o, H * hd, D)) || !(ch->t_ag[i] = ink2cc_mat(&l->ag, D, H * hd)))
            what = "an attention matrix";
        else if (!ink2cc_f32(ch, &ch->t_sink[i], x2->sink, D, H)) what = "a sink projection";
        else if (!ink2cc_f32(ch, &ch->t_router[i], l->router, D, E)) what = "the router";
        else if (!c->local[i] && (!ink2cc_f32(ch, &ch->t_wp[0][i], x2->k_wp, D, KV * CK) ||
                                  !ink2cc_f32(ch, &ch->t_wp[1][i], x2->v_wp, D, KV * CK)))
            what = "a dynamic convolution's projection";
        else if (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e)
            for (int g = 0; g < 4 && !what; g++) {
                ColiCudaTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3];
                if (!ink2cc_lg(ch, t, x2->lg_down[g], x2->lg_fgt[g], x2->lg_gain[g], D, c->loop_r))
                    what = "a loop gate";
                else if (ch->lg_bf16_ok && (!cc_ink2_f32_bf16_prep(t[0], x2->lg_down[g]) ||
                                            !cc_ink2_f32_bf16_prep(t[1], x2->lg_fgt[g]) ||
                                            !cc_ink2_f32_bf16_prep(t[2], x2->lg_gain[g])))
                    ch->lg_bf16_ok = 0;
            }
    }
    if (!what && !(ch->t_lm = ink2cc_mat(&m->lm_head, D, c->unpad_vocab))) what = "lm_head";
    if (what) {
        fprintf(stderr, "[CUDA] inkling2 chain: %s did not reach the device; per-matrix path\n", what);
        ink2cc_free_own(m, ch);
        return NULL;
    }
    /* the parameter arena: offsets, then one upload */
    size_t n = 0;
    ch->kvo_max = ch->qo_max = ch->ro_max = ch->dyn_max = ch->hmax = 0;
    for (int i = 0; i < L; i++) {
        Ink2Layer *x2 = m->L[i].x2;
        int H = L_HEADS(c, i), hd = L_HD(c, i), kvo = L_KV(c, i) * hd;
        if (kvo > ch->kvo_max) ch->kvo_max = kvo;
        if (H * hd > ch->qo_max) ch->qo_max = H * hd;
        if (H * dr > ch->ro_max) ch->ro_max = H * dr;
        if (H > ch->hmax) ch->hmax = H;
        if (!c->local[i] && L_KV(c, i) * CK > ch->dyn_max) ch->dyn_max = L_KV(c, i) * CK;
        ch->o_n1[i] = n; n += D;
        if (!c->local[i]) { ch->o_n2[i] = n; n += D; ch->o_n3[i] = n; n += D; }
        ch->o_post[i] = n; n += D;
        ch->o_qc[i] = n; n += (size_t)H * hd;
        ch->o_rc[i] = n; n += (size_t)H * dr;
        ch->o_relp[i] = n; n += (size_t)dr * L_EXT(c, i);
        ch->o_cw[0][i] = n; n += (size_t)kvo * CK; ch->o_cw[1][i] = n; n += (size_t)kvo * CK;
        ch->o_cw[2][i] = n; n += (size_t)D * CK; ch->o_cw[3][i] = n; n += (size_t)D * CK;
        ch->o_aq[i] = n; n += (size_t)x2->naq * D;
        ch->o_mq[i] = n; n += D;
        ch->o_rb[i] = n; n += (size_t)E;
    }
    ch->o_outq = n; n += D;
    ch->o_final = n; n += D;
    ch->o_lq = n; if (c->loop_p > 1) n += (size_t)(c->loop_e - c->loop_s) * 4 * D;
    ch->o_emb_norm = n; ch->has_emb_norm = ch->single && m->embed_norm != NULL; if (ch->has_emb_norm) n += D;
    float *arena = calloc(n, sizeof(float));
    if (!arena) { ink2cc_free_own(m, ch); return NULL; }
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
        int H = L_HEADS(c, i), hd = L_HD(c, i), kvo = L_KV(c, i) * hd;
        if (c->local[i]) memcpy(arena + ch->o_n1[i], x2->in_ln, D * sizeof(float));
        else {
            memcpy(arena + ch->o_n1[i], x2->qin_ln, D * sizeof(float));
            memcpy(arena + ch->o_n2[i], x2->kin_ln, D * sizeof(float));
            memcpy(arena + ch->o_n3[i], x2->vin_ln, D * sizeof(float));
        }
        memcpy(arena + ch->o_post[i], x2->post_ln, D * sizeof(float));
        memcpy(arena + ch->o_qc[i], x2->q_clip, (size_t)H * hd * sizeof(float));
        memcpy(arena + ch->o_rc[i], x2->r_clip, (size_t)H * dr * sizeof(float));
        memcpy(arena + ch->o_relp[i], l->relp, (size_t)dr * L_EXT(c, i) * sizeof(float));
        /* a sliding layer's K/V taps [C][K] as sconv reads them; a global one's static taps [K][C] */
        memcpy(arena + ch->o_cw[0][i], c->local[i] ? l->k_cw : x2->k_st, (size_t)kvo * CK * sizeof(float));
        memcpy(arena + ch->o_cw[1][i], c->local[i] ? l->v_cw : x2->v_st, (size_t)kvo * CK * sizeof(float));
        memcpy(arena + ch->o_cw[2][i], l->a_cw, (size_t)D * CK * sizeof(float));
        memcpy(arena + ch->o_cw[3][i], l->m_cw, (size_t)D * CK * sizeof(float));
        if (x2->naq) memcpy(arena + ch->o_aq[i], x2->aq, (size_t)x2->naq * D * sizeof(float));
        memcpy(arena + ch->o_mq[i], x2->mq, D * sizeof(float));
        if (l->rbias) memcpy(arena + ch->o_rb[i], l->rbias, (size_t)E * sizeof(float));
    }
    memcpy(arena + ch->o_outq, m->x2_out_query, D * sizeof(float));
    memcpy(arena + ch->o_final, m->final_norm, D * sizeof(float));
    if (c->loop_p > 1) memcpy(arena + ch->o_lq, m->x2_loopq, (size_t)(c->loop_e - c->loop_s) * 4 * D * sizeof(float));
    if (ch->has_emb_norm) memcpy(arena + ch->o_emb_norm, m->embed_norm, D * sizeof(float));
    ch->prm = cc_buf(n * sizeof(float), CC_DEV);
    int ok = ch->prm && cc_begin() && cc_write(ch->prm, 0, arena, n * sizeof(float)) && cc_submit(1);
    free(arena);
    if (!ok) { ink2cc_free_own(m, ch); return NULL; }
    ch->maxb = ink2cc_maxb(c);
    ch->csd_n = 0;   /* the states one after another, the same layout on the device and in the read-back */
    for (int v = 0; v < ch->NS; v++)
        for (int b = 0; b < 4; b++) { ch->o_csd[(size_t)b * ch->NS + v] = ch->csd_n; ch->csd_n += (size_t)ink_cs_cells(c, b, v); }
    if (!(ch->rings = cc_buf((ch->csd_n ? ch->csd_n : 1) * sizeof(float), CC_DEV))) { ink2cc_free_own(m, ch); return NULL; }
    if (ch->legacy && ink2_prefill_conv_kv_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV) && ch->csd_n > 0) {
        size_t free_b = 0, tot_b = 0;
        if (coli_cuda_mem_info(g_ink_cuda_dev, &free_b, &tot_b) && free_b > ch->csd_n * 4 + (64ULL << 20))
            ch->rings_alt = cc_buf(ch->csd_n * sizeof(float), CC_DEV);
    }
    ch->cs_where = INK2CC_HOST; ch->host_zero = (m->kv_len == 0 && !m->kvp.tainted);
    if (!ch->legacy) {
        const char *e = ch->single ? getenv("COLI_CUDA_INK2_GRAPH") : NULL;
        const int g_want = ink2cc_graph_wanted() && !(e && *e == '0');
        const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L;
        ch->g_steps = L + (lp ? (c->loop_p - 1) * (le - ls) : 0);
        if (g_want && cc_graph_ready() && cc_dev_addr_ready()) {
            ch->gr = calloc((size_t)ch->g_steps * INK2G_SEGS * INK2G_WAYS, sizeof *ch->gr);
            ch->gr_full = calloc(INK2G_FULL_WAYS, sizeof *ch->gr_full);
            if (ch->gr) ch->g_on = 1;
        }
    }
    ch->ok = 1;
    if (c->loop_p > 1)
        fprintf(stderr, "[CUDA] inkling2 chain: %d layers on the device, layers %d-%d %d passes, %.1f MiB of parameters\n",
                L, c->loop_s, c->loop_e - 1, c->loop_p, n * 4 / 1048576.0);
    else fprintf(stderr, "[CUDA] inkling2 chain: %d layers on the device, %.1f MiB of parameters\n", L, n * 4 / 1048576.0);
    return ch;
}

/* The optional table must not change the automatic prompt chunk: FP8 GEMMs
 * scale a whole chunk at once. Choose the chunk before reserving this table. */
static void ink2cc_upload_embedding(Ink2CuChain *ch, Model *m) {
    if (!ch->emb_q8 && ink2_prefill_bf16_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16) && m->c.hidden == 2304 &&
        m->embed.gq && m->embed.gqt == 8 && m->embed.qn >= 2448 && (m->embed.qn % 2448) == 0) {
        const int emb_rows = (int)(m->embed.qn / 2448);
        const size_t emb_bytes = (size_t)emb_rows * 2448u;
        size_t free_b = 0, tot_b = 0;
        if (coli_cuda_mem_info(g_ink_cuda_dev, &free_b, &tot_b) && free_b > emb_bytes + (512ULL << 20)) {
            CcBuf *eb = cc_buf(emb_bytes, CC_DEV);
            if (eb && cc_begin() && cc_write(eb, 0, m->embed.gq, emb_bytes) && cc_submit(1)) {
                ch->emb_q8 = eb;
                ch->emb_rows = emb_rows;
            } else {
                cc_free(eb);
            }
        }
    }
}

/* Let the first real prompt size the FP8 outputs. The shared prewarm
 * reserves the others, including the pinned host buffers. */
static int ink2cc_bufs(Ink2CuChain *ch, Model *m, int rows, int reserve_only) {
    Cfg *c = &m->c; size_t D = (size_t)c->hidden, E = (size_t)c->n_experts, r = (size_t)rows;
    if (!reserve_only) ch->vs_off = (r * ch->kvo_max + 63) & ~(size_t)63;
    size_t dyn = ch->dyn_max > 0 ? (size_t)ch->dyn_max : 1;
    const size_t f8_width = (size_t)ch->qo_max > D ? (size_t)ch->qo_max : D;
    return cc_reserve(&ch->x, r * D * 4, CC_DEV) && cc_reserve(&ch->res, r * D * 4, CC_DEV) &&
           cc_reserve(&ch->blk, r * ch->maxb * D * 4, CC_DEV) && cc_reserve(&ch->hq, r * D * 4, CC_DEV) &&
           cc_reserve(&ch->hk, r * D * 4, CC_DEV) && cc_reserve(&ch->hv, r * D * 4, CC_DEV) &&
           cc_reserve(&ch->nq, r * D * 4, CC_DEV) && cc_reserve(&ch->nk, r * D * 4, CC_DEV) &&
           cc_reserve(&ch->nv, r * D * 4, CC_DEV) &&
           (reserve_only ||
            (cc_reserve(&ch->q, r * ch->qo_max * 4, CC_DEV) &&
             cc_reserve(&ch->kvs, (ch->vs_off + r * ch->kvo_max) * 4, CC_DEV) &&
             cc_reserve(&ch->r, r * ch->ro_max * 4, CC_DEV) && cc_reserve(&ch->gt, r * ch->qo_max * 4, CC_DEV) &&
             cc_reserve(&ch->ctx, r * ch->qo_max * 4, CC_DEV) && cc_reserve(&ch->a, r * D * 4, CC_DEV))) &&
           cc_reserve(&ch->mo, r * D * 4, CC_DEV) &&
           cc_reserve(&ch->dyn, r * dyn * 4, CC_DEV) && cc_reserve(&ch->ts, (2 * r + r * ch->hmax) * 4, CC_DEV) &&
           cc_reserve(&ch->lg, r * E * 4, CC_DEV) && cc_reserve(&ch->fin, D * 4, CC_DEV) &&
           (!ch->legacy || (cc_reserve(&ch->nq_q8, 12288, CC_DEV) && cc_reserve(&ch->ctx_q8, 8192, CC_DEV))) &&
           cc_reserve(&ch->h2d, r * D * 4, CC_DOWN) && cc_reserve(&ch->lgd, r * E * 4, CC_DOWN) &&
           cc_reserve(&ch->kvd, 2 * r * ch->kvo_max * 4, CC_DOWN) && cc_reserve(&ch->csd, (ch->csd_n ? ch->csd_n : 1) * 4, CC_DOWN) &&
           cc_reserve(&ch->outd, (size_t)c->unpad_vocab * 4, CC_DOWN) && cc_reserve(&ch->routed, r * D * 4, CC_UP) &&
           (!ch->emb_q8 || cc_reserve(&ch->ids_up, r * sizeof(int), CC_DEV)) &&
           (ch->legacy ? cc_reserve(&ch->pf_cntd, (E > 128 ? E : 128) * sizeof(int), CC_DOWN) :
           (cc_reserve(&ch->pb_dev, sizeof(int), CC_DEV) &&
           cc_reserve(&ch->lgv_d, (size_t)c->unpad_vocab * 4, CC_DEV) &&
           cc_reserve(&ch->f8xh, (size_t)3 * f8_width * 2, CC_DEV) &&
           (r <= 8 || (cc_reserve(&ch->lt_scr, 256 + (r + 31) / 32 * 32 * f8_width, CC_DEV) &&
                       cc_reserve(&ch->lt_ws, (size_t)32 << 20, CC_DEV))) &&
           cc_reserve(&ch->tk_scr, (size_t)(8192 + 4) * 4 + (size_t)4096 * 8, CC_DEV) &&
           cc_reserve(&ch->tk_out, (size_t)(2 + 2 * 128) * 4, CC_DOWN))) &&
           (c->loop_p <= 1 ||
            (cc_reserve(&ch->xpre, r * D * 4, CC_DEV) && cc_reserve(&ch->xprev, r * D * 4, CC_DEV) &&
             cc_reserve(&ch->pblk, r * ch->maxb * D * 4, CC_DEV) && cc_reserve(&ch->msg[0], r * D * 4, CC_DEV) &&
             cc_reserve(&ch->msg[1], r * D * 4, CC_DEV) && cc_reserve(&ch->msg[2], r * D * 4, CC_DEV) &&
             cc_reserve(&ch->msg[3], r * D * 4, CC_DEV) && cc_reserve(&ch->hn2, r * 2 * D * 4, CC_DEV) &&
             cc_reserve(&ch->lz, r * (size_t)c->loop_r * 4, CC_DEV) && cc_reserve(&ch->lf, r * D * 4, CC_DEV) &&
             cc_reserve(&ch->lgv, r * D * 4, CC_DEV)));
}
/* Prompt rows per chunk: COLI_CUDA_CHAIN_ROWS (1 to 8192); unset, 1024 until the first forward picks them
 * (ink2cc_chunk_pick) on the public chain after the experts are placed: 2048 where the card's free
 * memory then holds that chunk's working memory and a margin (1460 MiB + 0.87 MiB a row past 512 + 1500 MiB)
 * and at most 3 conversations share a step, else 1024. The private path and the plan use 1024 by default. */
static int g_ink2cc_chunk;
static int ink2cc_chunk_rows(void) {
    if (g_ink2cc_chunk) return g_ink2cc_chunk;
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    int r = e && *e ? atoi(e) : 1024;
    return r < 1 ? 1 : r > 8192 ? 8192 : r;
}
static void ink2cc_chunk_pick(void) {
    if (g_ink2cc_chunk) return;
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    if (e && *e) { g_ink2cc_chunk = ink2cc_chunk_rows(); return; }
    size_t fr = 0, tot = 0;
    const int known = coli_cuda_mem_info(coli_cuda_device_at(0), &fr, &tot);
    const double free_mib = known ? (double)fr / 1048576.0 : -1.0, need = 1460.0 + 0.87 * (2048 - 512) + 1500.0;
    g_ink2cc_chunk = known && g_ink_mux_slots <= 3 && free_mib >= need ? 2048 : 1024;
    fprintf(stderr, "[CUDA] inkling2 chain: prompt chunk %d rows (auto: %.0f MiB free, 2048 from %.0f MiB, %d slot%s; "
                    "COLI_CUDA_CHAIN_ROWS sets it)\n", g_ink2cc_chunk, free_mib, need, g_ink_mux_slots, g_ink_mux_slots == 1 ? "" : "s");
}
/* the K/V mirrors at the host's layout, made again when the host's cache was */
static int ink2cc_mirror(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c;
    if (ch->max_t == m->max_t && ch->hostK == m->K) return 1;
    ink2cc_drop_graph(ch);
    ink2cc_free_graphs(ch);
    ch->mirror_gen++;
    if (!ch->kvh_set) {
        int even = 1;
        for (int i = 0; i < ch->NS; i++) even &= L_HD(c, i) % 2 == 0;
        int h128 = 1;
        for (int i = 0; i < ch->NS; i++) h128 &= L_HD(c, i) == 128;
        ch->kv8 = !ch->legacy && ink2cc_kv8_want() && h128 && cc_relattn_kv8_ready();
        ch->kvh = !ch->kv8 && ink2cc_kvh_want() && even && ink2cc_kv16_ready(ch->legacy);
        ch->moe_rows = ink2cc_moe_rows_want(ch->kvh);
        ch->kvh_set = 1;
        if (ch->kv8) fprintf(stderr, "[CUDA] inkling2 chain: K/V cache fp8 (COLI_INK2_KV_FP8=0: %s)\n", ink2cc_kvh_want() ? "float16" : "float32");
    }
    if (ch->legacy) cc_ink2_l4_kv16(ch->kvh); else cc_relattn_kv16(ch->kvh);
    cc_relattn_kv8(ch->kv8);
    cc_free(ch->kv_ring_k); ch->kv_ring_k = NULL;
    cc_free(ch->kv_ring_v); ch->kv_ring_v = NULL;
    size_t sl_bytes = 0;
    for (int i = 0; i < ch->NS; i++) {
        cc_free(ch->kc[i]); cc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL;
        int cap = kv_ring_rows(c, i, m->max_t), hd = L_HD(c, i), KV = L_KV(c, i);
        ch->cap[i] = cap;
        ch->dlo[i] = 0;
        ch->dhi[i] = !ch->single || m->kv_len > 0 ? (cap < m->max_t ? m->max_t : m->kv_len) : 0;
        ch->dev_lo[i] = ch->dev_hi[i] = 0;
        const size_t nb = ink2cc_ring_bytes(ch->kv8, ch->kvh, KV, cap, hd);
        ch->kc[i] = cc_buf(nb, CC_DEV);
        ch->vc[i] = cc_buf(nb, CC_DEV);
        if (!ch->kc[i] || !ch->vc[i]) { ch->max_t = 0; ch->hostK = NULL; return 0; }
        if (c->local[i] && cap < m->max_t && sl_bytes == 0) sl_bytes = nb;
    }
    if (ch->legacy && sl_bytes > 0 && ink2_prefill_conv_kv_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV)) {
        size_t free_b = 0, tot_b = 0;
        if (coli_cuda_mem_info(g_ink_cuda_dev, &free_b, &tot_b) && free_b > 2 * sl_bytes + (64ULL << 20)) {
            ch->kv_ring_k = cc_buf(sl_bytes, CC_DEV);
            ch->kv_ring_v = cc_buf(sl_bytes, CC_DEV);
            if (!ch->kv_ring_k || !ch->kv_ring_v) {
                cc_free(ch->kv_ring_k); cc_free(ch->kv_ring_v);
                ch->kv_ring_k = ch->kv_ring_v = NULL;
            }
        }
    }
    ch->max_t = m->max_t; ch->hostK = m->K;
    return 1;
}
static int ink2cc_scratch(Ink2CuChain *ch, Model *m, int rows) {
    if (rows < ch->rows) rows = ch->rows;   /* the layout of the widest step so far: ch->rows is its stride */
    if (!ink2cc_bufs(ch, m, rows, 0)) return 0;
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, (size_t)rows * m->c.hidden * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}

/* a ring row of 128 values in fp8 as ccg_kv8_row writes it: amax, sc = amax / 448 (1 for zeros), the codes of val / sc
 * clamped to 448, the float sc at byte 128 */
static void ink2cc_kv8_pack(uint8_t *row, const float *x) {
    float am = 0.f;
    for (int d = 0; d < 128; d++) am = fmaxf(am, fabsf(x[d]));
    const float sc = am > 0.f ? am * (1.0f / 448.0f) : 1.0f;
    for (int d = 0; d < 128; d++) row[d] = ink2cc_e4m3_fast(fminf(fmaxf(x[d] / sc, -448.0f), 448.0f));
    memcpy(row + 128, &sc, 4);
    memset(row + 132, 0, 12);
}
/* ---- state between the host and the device (inkling_chain.h's, for Inkling-2) ---- */
static void ink2cc_recover(Model *m, int upto);
static void ink2cc_mux_stop(Model *m, int active_rows, int pos_base);
/* Pull only the bound conversation's rings. Between multiplexed steps the Model holds none. */
static void ink2cc_sync_cs(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    /* a failed chain's state is rebuilt from the tokens (ink2cc_recover): nothing to bring home */
    if (!ch || !ch->ok || ch->failed || ch->cs_where != INK2CC_DEV || !ch->csd_n) return;
    if (ch->conv && (g_ink_mux_cur < 0 || ch->conv_cur < 0 || ch->conv[ch->conv_cur].slot != g_ink_mux_cur)) return;
    if (cc_lost() || !cc_begin() || !cc_copy(ch->csd, 0, ch->rings, 0, ch->csd_n) || !cc_submit(1)) {
        if (ch->conv) ink2cc_mux_stop(m, 0, 0); else ink2cc_recover(m, m->kv_len);
        return;
    }
    Cfg *c = &m->c;
    const float *csd = (const float *)cc_ptr(ch->csd);
    for (int i = 0; i < ch->NS; i++) for (int b = 0; b < 4; b++)
        memcpy(m->cs[b][i], csd + ch->o_csd[(size_t)b * ch->NS + i], (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    ch->cs_where = INK2CC_BOTH; ch->host_zero = 0;
}
static void ink2cc_host_wrote(Model *m, int zero) {
    ink2cc_flush_books(m);
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->ok) return;
    ink2cc_drop_graph(ch);
    ch->cs_where = INK2CC_HOST; ch->host_zero = zero;
    if (ch->ring_sel) memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
    if (ch->single && zero) for (int i = 0; i < ch->NS; i++) ch->dlo[i] = ch->dhi[i] = ch->dev_lo[i] = ch->dev_hi[i] = 0;
}
static void ink2cc_cpu_step(Model *m, int pos_base, int S) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->ok) return;
    ink2cc_release_shared_tiles(ch, m);
    ink2cc_drop_graph(ch);
    ch->cs_where = INK2CC_HOST; ch->host_zero = 0;
    for (int i = 0; i < ch->NS; i++) {
        ch->dev_lo[i] = ch->dev_hi[i] = 0;
        if (ch->dlo[i] >= ch->dhi[i]) { ch->dlo[i] = pos_base; ch->dhi[i] = pos_base + S; continue; }
        if (pos_base < ch->dlo[i]) ch->dlo[i] = pos_base;
        if (pos_base + S > ch->dhi[i]) ch->dhi[i] = pos_base + S;
    }
}
/* a state layer's dirty rows [t0, hi) of its K or V halves (src, head-major [KV][cap][hd]) into the
 * host's floats at dst. They took a read per run and head (cc_read waits for the stream each time: 1,408 reads for a
 * 32K conversation) and kv16_to one value at a time: about 1.7 s, the most of a park or a prefix-store save. Here the
 * whole cache comes down in one read when the rows cover a quarter of it or more (else a read per run and head, as
 * before), into a staging buffer the chain keeps, and kv16_unpack converts the runs with the KV heads in parallel:
 * eight values at a time where F16C is, the bits kv16_to gives. COLI_CUDA_INK2_SYNC_FAST=0 keeps the old loop. */
static int ink2cc_sync_fast_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_SYNC_FAST"); on = !(e && *e == '0'); }
    return on;
}
static uint16_t *ink2cc_sync_stage(Ink2CuChain *ch, size_t n) {
    if (ch->sync_stage_n < n) {
        free(ch->sync_stage);
        ch->sync_stage = malloc(n * sizeof(uint16_t));
        ch->sync_stage_n = ch->sync_stage ? n : 0;
    }
    return ch->sync_stage;
}
static int ink2cc_sync_kv16(Ink2CuChain *ch, CcBuf *src, float *dst, int cap, int hd, int KV, int t0, int hi) {
    const size_t whole = (size_t)KV * cap * hd;
    const int all = (size_t)(hi - t0) * 4 >= (size_t)cap;
    if (all && (!ink2cc_sync_stage(ch, whole) || !cc_read(src, 0, ch->sync_stage, whole * sizeof(uint16_t)))) return 0;
    for (int t = t0; t < hi; ) {
        const int row = t % cap, run = (hi - t < cap - row) ? (hi - t) : (cap - row);
        const size_t ne = (size_t)run * hd;
        uint16_t *st = all ? ch->sync_stage : ink2cc_sync_stage(ch, (size_t)KV * ne);
        if (!st) return 0;
        if (!all)
            for (int h = 0; h < KV; h++)
                if (!cc_read(src, ((size_t)h * cap + (size_t)row) * hd / 2, st + (size_t)h * ne, ne * sizeof(uint16_t))) return 0;
        #pragma omp parallel for schedule(static) num_threads(KV)
        for (int h = 0; h < KV; h++) {
            const size_t off = ((size_t)h * cap + (size_t)row) * (size_t)hd;
            kv16_unpack(dst + off, all ? st + off : st + (size_t)h * ne, (int64_t)ne);
        }
        t += run;
    }
    return 1;
}
/* Download device-authoritative convolution states and dirty KV ranges back to host m->cs/K/V
 * on demand (before kv_alloc grow, park, prefix-store save, pin save, or CPU fallback). */
static void ink2cc_sync_host(Model *m) {
    ink2cc_flush_books(m);
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->ok || ch->failed) return;
    if (!ch->legacy) { ink2cc_sync_cs(m); return; }
    int any_kv = 0;
    for (int v = 0; v < ch->NS; v++) if (ch->dev_lo[v] < ch->dev_hi[v]) { any_kv = 1; break; }
    if (ch->cs_where != INK2CC_DEV && !any_kv) return;
    if (cc_lost()) { ink2cc_recover(m, m->kv_len); return; }
    Cfg *c = &m->c;
    int ok = 1;
    if (ch->cs_where == INK2CC_DEV && ch->rings) {
        if (ch->csd_n) {
            float *tmp = malloc(ch->csd_n * sizeof(float));
            if (tmp) {
                ok = cc_read(ch->rings, 0, tmp, ch->csd_n * sizeof(float));
                if (ok) {
                    for (int v = 0; v < ch->NS; v++) for (int b = 0; b < 4; b++)
                        memcpy(m->cs[b][v], tmp + ch->o_csd[(size_t)b * ch->NS + v],
                               (size_t)ink_cs_cells(c, b, v) * sizeof(float));
                }
                free(tmp);
            } else {
                for (int v = 0; v < ch->NS && ok; v++) for (int b = 0; b < 4 && ok; b++) {
                    size_t nc = (size_t)ink_cs_cells(c, b, v);
                    if (nc) ok = cc_read(ch->rings, ch->o_csd[(size_t)b * ch->NS + v], m->cs[b][v], nc * sizeof(float));
                }
            }
        }
        if (ok) { ch->cs_where = INK2CC_BOTH; ch->host_zero = 0; }
    }
    if (ok && any_kv && m->K && m->V) {
        for (int v = 0; v < ch->NS && ok; v++) {
            if (ch->dev_lo[v] >= ch->dev_hi[v]) continue;
            int cap = ch->cap[v], hd = L_HD(c, v), KV = L_KV(c, v);
            if (!ch->kc[v] || !ch->vc[v] || cap != kv_ring_rows(c, v, m->max_t)) { ok = 0; break; }
            int lo = ch->dev_lo[v], hi = ch->dev_hi[v];
            int t0 = (hi - lo >= cap) ? (hi - cap) : lo;
            if (t0 < 0) t0 = 0;
            if (ch->kvh && ink2cc_sync_fast_wanted()) {
                ok = ink2cc_sync_kv16(ch, ch->kc[v], m->K[v], cap, hd, KV, t0, hi) &&
                     ink2cc_sync_kv16(ch, ch->vc[v], m->V[v], cap, hd, KV, t0, hi);
                if (ok) ch->dev_lo[v] = ch->dev_hi[v] = 0;
                continue;
            }
            for (int t = t0; t < hi && ok; ) {
                int row = t % cap, run = (hi - t < cap - row) ? (hi - t) : (cap - row);
                for (int h = 0; h < KV && ok; h++) {
                    size_t off = ((size_t)h * cap + (size_t)row) * (size_t)hd;
                    if (ch->kvh) {
                        const int64_t nel = (int64_t)run * hd;
                        uint16_t *hk = malloc((size_t)nel * 2 * sizeof(uint16_t));
                        uint16_t *hv = hk ? hk + (size_t)nel : NULL;
                        ok = hk != NULL &&
                             cc_read(ch->kc[v], off / 2, hk, (size_t)nel * 2) &&
                             cc_read(ch->vc[v], off / 2, hv, (size_t)nel * 2);
                        if (ok) {
                            float *dk = m->K[v] + off, *dv = m->V[v] + off;
                            for (int64_t j = 0; j < nel; j++) { dk[j] = kv16_to(hk[j]); dv[j] = kv16_to(hv[j]); }
                        }
                        free(hk);
                    } else {
                        ok = cc_read(ch->kc[v], off, m->K[v] + off, (size_t)run * hd * sizeof(float)) &&
                             cc_read(ch->vc[v], off, m->V[v] + off, (size_t)run * hd * sizeof(float));
                    }
                }
                t += run;
            }
            if (ok) ch->dev_lo[v] = ch->dev_hi[v] = 0;
        }
    }
    if (!ok) ink2cc_recover(m, m->kv_len);
}
static int ink2cc_push_state(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; int ok = 1;
    if (ch->cs_where == INK2CC_HOST) {
        if (ch->ring_sel) memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
        if (ch->host_zero) ok = !ch->csd_n || cc_zero(ch->rings, 0, ch->csd_n);
        else for (int i = 0; i < ch->NS && ok; i++) for (int b = 0; b < 4 && ok; b++) {
            size_t nc = (size_t)ink_cs_cells(c, b, i);
            if (nc) ok = cc_write(ch->rings, ch->o_csd[(size_t)b * ch->NS + i], m->cs[b][i], nc * sizeof(float));
        }
        ch->cs_where = INK2CC_BOTH;
    }
    for (int i = 0; i < ch->NS && ok; i++) {
        if (ch->dlo[i] >= ch->dhi[i]) continue;
        int cap = ch->cap[i], hd = L_HD(c, i), KV = L_KV(c, i);
        int t0 = ch->dhi[i] - cap > ch->dlo[i] ? ch->dhi[i] - cap : ch->dlo[i];
        for (int t = t0; t < ch->dhi[i] && ok; ) {        /* a run of rows up to the ring's end */
            int row = t % cap, run = ch->dhi[i] - t < cap - row ? ch->dhi[i] - t : cap - row;
            for (int h = 0; h < KV && ok; h++) {
                size_t off = ((size_t)h * cap + row) * hd;
                if (ch->kv8) {   /* the host's rows as the device's writer makes them (ccg_kv8_row): codes and scale a row */
                    uint8_t *hk = malloc((size_t)run * 144 * 2), *hv = hk ? hk + (size_t)run * 144 : NULL;
                    ok = hk != NULL;
                    for (int r = 0; ok && r < run; r++) {
                        ink2cc_kv8_pack(hk + (size_t)r * 144, m->K[i] + off + (size_t)r * hd);
                        ink2cc_kv8_pack(hv + (size_t)r * 144, m->V[i] + off + (size_t)r * hd);
                    }
                    ok = ok && cc_write(ch->kc[i], ((size_t)h * cap + row) * 36, hk, (size_t)run * 144) &&
                         cc_write(ch->vc[i], ((size_t)h * cap + row) * 36, hv, (size_t)run * 144);
                    free(hk);
                } else if (ch->kvh) {   /* the host's rows rounded to halves, at half the offset (off even: hd is) */
                    uint16_t *hk = malloc((size_t)run * hd * 2 * sizeof(uint16_t)), *hv = hk ? hk + (size_t)run * hd : NULL;
                    ok = hk != NULL;
                    if (ok) {
                        kv16_pack(hk, m->K[i] + off, (int64_t)run * hd);
                        kv16_pack(hv, m->V[i] + off, (int64_t)run * hd);
                        ok = cc_write(ch->kc[i], off / 2, hk, (size_t)run * hd * 2) &&
                             cc_write(ch->vc[i], off / 2, hv, (size_t)run * hd * 2);
                    }
                    free(hk);
                } else {
                    ok = cc_write(ch->kc[i], off, m->K[i] + off, (size_t)run * hd * sizeof(float)) &&
                         cc_write(ch->vc[i], off, m->V[i] + off, (size_t)run * hd * sizeof(float));
                }
            }
            t += run;
        }
        ch->dlo[i] = ch->dhi[i] = 0;
    }
    return ok;
}
/* The device was lost with the newest state on it: rebuild the K/V cache and the convolution
 * states on the CPU from the `upto` positions the prefix record names, and leave the chain off. */
static void ink2cc_recover(Model *m, int upto) {
    ink2cc_flush_books(m);
    Ink2CuChain *ch = ink2cc_of(m);
    Cfg *c = &m->c; int D = c->hidden;
    g_cu_chain = 0;
    if (ch) {
        ink2cc_release_shared_tiles(ch, m);
        ink2cc_drop_graph(ch);
        ch->failed = 1;
        ch->mirror_gen++;
        ch->cs_where = INK2CC_HOST; ch->host_zero = 0;
        if (ch->ring_sel) memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
        for (int i = 0; i < ch->NS; i++) ch->dlo[i] = ch->dhi[i] = ch->dev_lo[i] = ch->dev_hi[i] = 0;
    }
    for (int i = 0; i < c->n_state; i++)
        for (int b = 0; b < 4; b++) memset(m->cs[b][i], 0, (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    if (upto <= 0) {   /* nothing to rebuild, but the CPU runs from here on: said, not left to a slow server to tell */
        fprintf(stderr, "[CUDA] inkling2 chain: a frame failed at the first positions; the CPU runs from here on\n");
        return;
    }
    if (m->kvp.tainted || m->kvp.len < upto || !m->kvp.fed)
        ink2cc_fatal("the device was lost with a state its token ids do not describe (audio or an image)");
    fprintf(stderr, "[CUDA] inkling2 chain: the device was lost; rebuilding the state of %d positions on the CPU, "
                    "which runs from here on\n", upto);
    float *x = falloc((int64_t)upto * D);
    for (int s = 0; s < upto; s++) {
        wt_row_f32(m->embed, (int64_t)m->kvp.fed[s] * D, x + (int64_t)s * D, D);
        if (m->embed_norm) rmsnorm_row(x + (int64_t)s * D, x + (int64_t)s * D, m->embed_norm, D, c->eps);
    }
    ink2_layers_forward(m, x, upto, 0);
    free(x);
}

/* ---- one layer's pieces ---------------------------------------------------------- */
static int ink2cc_norm(CcBuf *x, CcBuf *w, size_t wo, CcBuf *y, int rows, int D, float eps) {
    CcNorm p = {rows, D, 1, 0, D, D, 0, D, D, (int)wo, 0, 0, eps, 1.f};
    return cc_norm(x, w, y, &p);
}
/* nn norms of n rows in one launch (ink2_norm_n, the reference engine's rms_norm_3x), else one at a time.
 * COLI_INK2_NORM_N=0: one at a time */
static int ink2cc_norm_n(CcBuf *const *x, CcBuf *w, const size_t *wo, CcBuf *const *y, int nn, int rows, int D, float eps) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_NORM_N"); on = !(e && *e == '0'); }
    if (on) {
        int off[3];
        for (int k = 0; k < nn; k++) off[k] = (int)wo[k];
        const int r = cc_ink2_norm_n(x, y, w, off, nn, rows, D, eps);
        if (r >= 0) return r;
    }
    for (int k = 0; k < nn; k++) if (!ink2cc_norm(x[k], w, wo[k], y[k], rows, D, eps)) return 0;
    return 1;
}
/* a static short convolution through bank `bank` and its scale: (conv + input) / sqrt(K + 1);
 * the taps of weight layer i, the state of state layer v */
static int ink2cc_sconv(Ink2CuChain *ch, CcBuf *x, size_t xo, int n, int C, int bank, int i, int v, const Cfg *c) {
    CcSconv dv = {2, 0, 0, 0, (int)xo, 0, 0, 0, n * C, (float)sqrt((double)(c->conv_k + 1))};
    if (ch->mx_rows && ch->mx_rows_ops) {   /* a multiplexed step, one dispatch: each row's state at its table entry */
        CcSconv p = {0, 1, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], 0, 1.f};
        return cc_sconv_rows(x, ch->prm, ch->mx_rtab, 0, n, &p) && cc_sconv(x, NULL, NULL, &dv);
    }
    if (ch->mx_rows) {   /* a multiplexed step: each row its own conversation's state (a row a call, as a lone decode's) */
        int ok = 1;
        for (int s = 0; s < n && ok; s++) {
            CcSconv p = {0, 1, C, c->conv_k, (int)(xo + (size_t)s * C), C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], 0, 1.f};
            ok = cc_sconv(x, ch->prm, ch->mx_conv[s]->rings, &p);
        }
        return ok && cc_sconv(x, NULL, NULL, &dv);
    }
    CcSconv p = {0, n, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], 0, 1.f};
    return cc_sconv(x, ch->prm, ch->rings, &p) && cc_sconv(x, NULL, NULL, &dv);
}
static int ink2cc_fusions_wanted(void);
static int ink2cc_sconv_oop(Ink2CuChain *ch, CcBuf *x, size_t xo, CcBuf *y, size_t yo, CcBuf *res, CcBuf *blk,
                            size_t blk_off, int blk_row, int post, int n, int C, int bank, int i, int v, const Cfg *c);
static int ink2cc_kv_oop(Ink2CuChain *ch, Model *m, int i, int v, int n);
static int ink2cc_prepare_qkrv(Ink2CuChain *ch, const Cfg *c, int i, int n, int fused);

/* Use only the out-of-place prompt kernels. They update the existing
 * convolution rings and leave FP8 attention and KV storage to the public ops. */
static int ink2cc_prompt_conv(const Ink2CuChain *ch, int n) {
    if (!ch->single || ch->legacy || ch->mx_rows || n <= CC_MOE_FRAME_ROWS ||
        ink2_gq_exact() || !ink2_prefill_conv_kv_on() || !ink2cc_fusions_wanted()) return 0;
    const ColiCudaInk2ChainOps *o = cc_ink2_ops();
    return o && o->size >= offsetof(ColiCudaInk2ChainOps, ink2_qkrv_prep) + sizeof o->ink2_qkrv_prep &&
           o->ink2_sconv_fused && o->ink2_dconv_pf && o->ink2_qkrv_prep;
}
/* ctx is idle until attention. Only borrow it if the padded projection fits
 * both buffers. A larger destination must never turn a rejected FP8 GEMM
 * into an accepted one (e.g. 876 rows in a fresh 876-row allocation). */
static CcBuf *ink2cc_prompt_kv_target(const Ink2CuChain *ch, int n, int kvo) {
    if (!ink2cc_prompt_conv(ch, n)) return ch->kvs;
    const size_t padded = ((size_t)n + 31) & ~(size_t)31;
    const size_t need = (ch->vs_off + padded * kvo) * sizeof(float);
    return need <= cc_bytes(ch->kvs) && need <= cc_bytes(ch->ctx) ? ch->ctx : ch->kvs;
}
/* Only the f32 side projections (sinks, dynamic taps and router). The six
 * attention projections and the loop gates keep the chain's FP8 arithmetic. */
static int ink2cc_side_proj(Ink2CuChain *ch, ColiCudaTensor *w, CcBuf *x, CcBuf *y, size_t yo, int n) {
    if (ch->single && n > CC_MOE_FRAME_ROWS && ink2cc_fusions_wanted() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ)) {
        const int r = cc_ink2_f32_gemm_pf(w, x, 0, y, yo, n);
        if (r >= 0) return r;
    }
    return cc_matmul(w, x, 0, y, yo, n);
}
/* a global layer's dynamic convolution of K (bank 0, from nk) or V (bank 1, from nv) in kvs */
static int ink2cc_dconv(Ink2CuChain *ch, Model *m, int i, int v, int bank, CcBuf *xin, int n) {
    Cfg *c = &m->c; int KV = L_KV(c, i), hd = L_HD(c, i), K = c->conv_k;
    if (ch->mx_rows && ch->mx_rows_ops) {   /* a multiplexed step, one dispatch */
        CcInk2Dconv p = {1, KV * hd, K, hd, bank ? (int)ch->vs_off : 0, KV * hd, 0, KV * K, (int)ch->o_cw[bank][i],
                          (int)ch->o_csd[(size_t)bank * ch->NS + v], (float)sqrt((double)(2 * K + 1))};
        return cc_matmul(ch->t_wp[bank][i], xin, 0, ch->dyn, 0, n) && cc_ink2_dconv_rows(ch->kvs, ch->dyn, ch->prm, ch->mx_rtab, 0, n, &p);
    }
    if (ch->mx_rows) {   /* a multiplexed step: each row its own conversation's state */
        int ok = cc_matmul(ch->t_wp[bank][i], xin, 0, ch->dyn, 0, n);
        for (int s = 0; s < n && ok; s++) {
            CcInk2Dconv p = {1, KV * hd, K, hd, (bank ? (int)ch->vs_off : 0) + s * KV * hd, KV * hd, s * KV * K, KV * K, (int)ch->o_cw[bank][i],
                              (int)ch->o_csd[(size_t)bank * ch->NS + v], (float)sqrt((double)(2 * K + 1))};
            ok = cc_ink2_dconv(ch->kvs, ch->dyn, ch->prm, ch->mx_conv[s]->rings, &p);
        }
        return ok;
    }
    CcInk2Dconv p = {n, KV * hd, K, hd, bank ? (int)ch->vs_off : 0, KV * hd, 0, KV * K, (int)ch->o_cw[bank][i],
                      (int)ch->o_csd[(size_t)bank * ch->NS + v], (float)sqrt((double)(2 * K + 1))};
    return ink2cc_side_proj(ch, ch->t_wp[bank][i], xin, ch->dyn, 0, n) && cc_ink2_dconv(ch->kvs, ch->dyn, ch->prm, ch->rings, &p);
}
/* attention pre-relattn (independent of pb): projections, conv, clip, v-norm */
static int ink2cc_attn_pre(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n) {
    Cfg *c = &m->c;
    if (!cc_side_join()) return 0;   /* kvs written again: the last layer's K and V down first (ink2cc_attn_post) */
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    int local = c->local[i], R = ch->rows;
    size_t vs = ch->vs_off;
    CcBuf *xk = sep ? ch->nk : ch->nq, *xv = sep ? ch->nv : ch->nq;
    /* the projections of the same rows in one launch (cc_matmul_n: each the bits of its own matmul), as the reference
     * engine's q, r, gate, k and v in one (k_ink_gemv_multi): k and v with them when they read the same rows */
    ColiCudaTensor *aw[5] = {ch->t_q[i], ch->t_r[i], ch->t_ag[i], ch->t_k[i], ch->t_v[i]};
    CcBuf *kv = ink2cc_prompt_kv_target(ch, n, kvo);
    CcBuf *ay[5] = {ch->q, ch->r, ch->gt, kv, kv};
    const size_t ayo[5] = {0, 0, 0, 0, vs};
    /* a lone row's k and v of their own rows in the same launch (cc_matmul_nx), as the reference engine's takes an
     * input a projection */
    CcBuf *ax[5] = {ch->nq, ch->nq, ch->nq, xk, xv};
    const size_t axo[5] = {0, 0, 0, 0, 0};
    /* a lone row through the fp8 matrices (ink2cc_af8): the five in one launch of the reference engine's kernel */
    /* a prompt chunk's rows past 8 through them by cuBLASLt's FP8 GEMM (ink2_f8mm), as the reference engine's prefill */
    int f8 = n == 1 && !ch->mx_rows ? cc_ink2_f8mv(&ch->t8[(size_t)i * 6], 5, ax, axo, ay, ayo, ch->f8xh)
                 : n > 8 && !ch->mx_rows && ink2cc_f8mm_on() ? cc_ink2_f8mm(&ch->t8[(size_t)i * 6], 5, ax, axo, n, ay, ayo, ch->lt_scr, ch->lt_ws)
                                                             : -1;
    if (f8 < 0 && n > CC_MOE_FRAME_ROWS && ch->shared_tiles && ink2cc_prompt_conv(ch, n)) {
        /* Only after dev's FP8 dispatch declined. The five Q8 projections
         * write exactly n rows, so even the unpadded tail can borrow ctx. */
        if ((vs + (size_t)n * kvo) * sizeof(float) <= cc_bytes(ch->ctx)) {
            kv = ay[3] = ay[4] = ch->ctx;
            if (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ)
                f8 = cc_ink2_qkrvag_pf(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                                       ch->nq, xk, xv, ch->q, kv, vs, ch->r, ch->gt, n);
        }
    }
    if (f8 < 0 && ch->shared_tiles && ch->dense_p16) {
        /* The general multi-matrix GEMV assumes file order. Individual
         * matmuls know each tensor's layout, including for a 2-8 row tail. */
        f8 = 1;
        for (int j = 0; j < 5 && f8; j++)
            f8 = cc_matmul(aw[j], ax[j], axo[j], ay[j], ayo[j], n);
    }
    int ok = f8 >= 0 ? f8
           : sep && n == 1 && !ch->mx_rows ? cc_matmul_nx(aw, 5, ax, axo, ay, ayo)
           : sep ? cc_matmul_n(aw, 3, ch->nq, 0, ay, ayo, n) && cc_matmul(ch->t_k[i], xk, 0, kv, 0, n) &&
                   cc_matmul(ch->t_v[i], xv, 0, kv, vs, n)
                 : cc_matmul_n(aw, 5, ch->nq, 0, ay, ayo, n);
    ok = ok && ink2cc_side_proj(ch, ch->t_sink[i], ch->nq, ch->ts, (size_t)2 * R, n);
    /* a lone decode step's row: the convolutions, the clips and V's norm in one launch, as the reference engine's
     * k_ink_post_qkv_fused (a global layer's dynamic taps of K and V first, side by side in dyn).
     * COLI_INK2_POST=0: an op at a time */
    static int post_on = -1;
    if (post_on < 0) { const char *e = getenv("COLI_INK2_POST"); post_on = !(e && *e == '0'); }
    if (ok && post_on && n == 1 && !ch->mx_rows && hd == 128 && R >= 2) {
        const int K = c->conv_k;
        CcInk2Post pp = {H, KV, hd, dr, (int)vs, K, local, (int)ch->o_qc[i], (int)ch->o_rc[i], (int)ch->o_cw[0][i], (int)ch->o_cw[1][i],
                         (int)ch->o_csd[v], (int)ch->o_csd[(size_t)ch->NS + v], 0, KV * K, c->qk_clip, c->rel_clip,
                         (float)sqrt((double)(local ? K + 1 : 2 * K + 1)), c->eps};
        if (!local) ok = cc_matmul(ch->t_wp[0][i], ch->nk, 0, ch->dyn, 0, n) && cc_matmul(ch->t_wp[1][i], ch->nv, 0, ch->dyn, (size_t)KV * K, n);
        const int r = ok ? cc_ink2_post(ch->q, ch->r, ch->kvs, ch->dyn, ch->prm, ch->rings, &pp) : 0;
        if (r >= 0) return r;
    }
    if (kv != ch->kvs) ok = ok && ink2cc_kv_oop(ch, m, i, v, n);
    else if (local) ok = ok && ink2cc_sconv(ch, ch->kvs, 0, n, kvo, 0, i, v, c) && ink2cc_sconv(ch, ch->kvs, vs, n, kvo, 1, i, v, c);
    else ok = ok && ink2cc_dconv(ch, m, i, v, 0, ch->nk, n) && ink2cc_dconv(ch, m, i, v, 1, ch->nv, n);
    return ok && ink2cc_prepare_qkrv(ch, c, i, n, kv != ch->kvs);
}
/* attention dynamic part (depends on pb): relattn + KV cache scatter */
static int ink2cc_attn_dyn(Ink2CuChain *ch, Model *m, int i, int v, int n, int pb) {
    Cfg *c = &m->c;
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    int cap = ch->cap[v], local = c->local[i], R = ch->rows;
    size_t vs = ch->vs_off;
    if (ch->mx_rows && ch->mx_rows_ops) {   /* a multiplexed step, one dispatch: each row's K/V and position from the tables */
        const int nc = local ? ch->mx_nc_loc : ch->mx_nc_glob;
        CcRelAttn a = {n, H, KV, hd, 0, cap, local ? c->window : 0, L_EXT(c, i), dr,
                        0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i], local ? R : 0,
                        (float)(1.0 / sqrt((double)hd)), 1, 2 * R};
        /* a global layer's row in one tile runs it whole, as its conversation alone does (nc_glob 1): the same bits */
        return cc_relattn_rows(ch->q, ch->mx_ktab, ch->mx_vtab, v * INK2CC_MXR, ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, ch->mx_pos,
                               nc >= 2 ? ch->rel_part : NULL, nc, !local, &a) &&
               cc_ink2_kv_put_rows(ch->mx_ktab, ch->mx_vtab, v * INK2CC_MXR, ch->kvs, ch->mx_pos, n, KV, hd, cap, (int)vs);
    }
    if (ch->mx_rows) {   /* a multiplexed step: each row's attention and K/V on its own conversation's place, at its position */
        int ok = 1;
        CcRegion rg[2 * 64];
        if (KV > 64) return 0;
        for (int s = 0; s < n && ok; s++) {
            Ink2ccConv *w = ch->mx_conv[s];
            const int pos = ch->mx_rows[s].pos, wc = w->cap[v];
            CcRelAttn a = {1, H, KV, hd, pos, wc, local ? c->window : 0, L_EXT(c, i), dr,
                            s * H * hd, H * hd, s * H * hd, H * hd, 0, 0, s * kvo, (int)vs + s * kvo, kvo, s * H * dr, H * dr,
                            (int)ch->o_relp[i], (local ? R : 0) + s, (float)(1.0 / sqrt((double)hd)), 1, 2 * R + s * H};
            ok = cc_relattn(ch->q, w->kc[v], w->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, &a);
            for (int h = 0; h < KV && ok; h++) {
                const size_t dst = ((size_t)h * wc + (size_t)pos % wc) * hd, src = (size_t)s * kvo + (size_t)h * hd;
                rg[h] = (CcRegion){dst, src, (size_t)hd};
                rg[64 + h] = (CcRegion){dst, vs + src, (size_t)hd};
            }
            ok = ok && (ch->kv8 ? cc_ink2_kv8_put(w->kc[v], w->vc[v], ch->kvs, pos - s, s, s + 1, KV, hd, wc, (int)vs)
                        : ch->kvh ? cc_copy_regions_h(w->kc[v], ch->kvs, rg, KV) && cc_copy_regions_h(w->vc[v], ch->kvs, rg + 64, KV)
                                  : cc_copy_regions(w->kc[v], ch->kvs, rg, KV) && cc_copy_regions(w->vc[v], ch->kvs, rg + 64, KV));
        }
        return ok;
    }
    CcRelAttn a = {n, H, KV, hd, pb, cap, local ? c->window : 0, L_EXT(c, i), dr,
                    0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i], local ? R : 0,
                    (float)(1.0 / sqrt((double)hd)), 1, 2 * R};
    int ok = cc_relattn(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, &a);
    if (!ok) return 0;
    int s0 = n > cap ? n - cap : 0, nr = (n - s0) * KV;
    if (ch->kv8) return cc_ink2_kv8_put(ch->kc[v], ch->vc[v], ch->kvs, pb, s0, n, KV, hd, cap, (int)vs);
    CcRegion *rk = malloc(sizeof *rk * (size_t)nr * 2), *rv = rk ? rk + nr : NULL;
    if (!rk) return 0;
    for (int s = s0; s < n; s++) for (int h = 0; h < KV; h++) {
        size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
        rk[(s - s0) * KV + h] = (CcRegion){dst, src, (size_t)hd};
        rv[(s - s0) * KV + h] = (CcRegion){dst, vs + src, (size_t)hd};
    }
    ok = ch->kvh ? cc_copy_regions_h(ch->kc[v], ch->kvs, rk, nr) && cc_copy_regions_h(ch->vc[v], ch->kvs, rv, nr)
                 : cc_copy_regions(ch->kc[v], ch->kvs, rk, nr) && cc_copy_regions(ch->vc[v], ch->kvs, rv, nr);
    free(rk);
    return ok;
}
/* CUDA-Graph-safe attention dynamic part: reads pos_base from ch->pb_dev on device (no host pb, no malloc),
 * with preallocated split-K scratch buffer ch->rel_part (nc_glob for global layers, window-based nc for local). */
static int ink2cc_attn_dyn_pb(Ink2CuChain *ch, Model *m, int i, int v, int n, int nc_glob) {
    Cfg *c = &m->c;
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    int cap = ch->cap[v], local = c->local[i], R = ch->rows;
    size_t vs = ch->vs_off;
    int nc = local ? (c->window + 127) / 128 : nc_glob;
    CcRelAttn a = {n, H, KV, hd, 0, cap, local ? c->window : 0, L_EXT(c, i), dr,
                    0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i], local ? R : 0,
                    (float)(1.0 / sqrt((double)hd)), 1, 2 * R};
    /* a lone row: the join with the gate and the halves the output projection reads, and the rings' writer with the
     * K/V copy to the host's staging (ink2cc_attn_post's, the device layers' place: dl), as the reference engine's
     * k_ink_flash_gqa_merge_h2 and k_ink_kv_write. COLI_INK2_ATTN_EP=0: each its own launch */
    static int ep_on = -1;
    if (ep_on < 0) { const char *e = getenv("COLI_INK2_ATTN_EP"); ep_on = !(e && *e == '0'); }
    const size_t reg = (size_t)2 * (ch->dm_rows > 0 ? ch->dm_rows : CC_MOE_FRAME_ROWS) * ch->kvo_max;
    const int ep = ep_on && n == 1 && ch->f8xh && cc_ink2_attn_ep_ready();
    if (ep) {
        const CcInk2Ep e = {ch->gt, ch->f8xh, ch->kvl, (size_t)v * reg, (size_t)v * reg + reg / 2};
        cc_ink2_attn_ep(&e);
    }
    const int ok = cc_relattn_pb(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts,
                                 ch->pb_dev, nc >= 2 ? ch->rel_part : NULL, nc, &a) &&
                   cc_ink2_kv_put(ch->kc[v], ch->vc[v], ch->kvs, ch->pb_dev, n, KV, hd, cap, (int)vs);
    ch->ep_done = ep ? cc_ink2_attn_ep(NULL) : 0;
    return ok;
}
/* attention post-relattn (independent of pb): gate, K/V host-staging copy, o_proj */
/* the attention's output projection: a lone row through its fp8 matrix (ink2cc_af8) by the reference engine's kernel */
static int ink2cc_wo(Ink2CuChain *ch, int i, int n) {
    if (n == 1 && !ch->mx_rows) {
        ColiCudaTensor *t[1] = {ch->t8[(size_t)i * 6 + 5]};
        CcBuf *x[1] = {ch->ctx}, *y[1] = {ch->a};
        const size_t z[1] = {0};
        const int r = cc_ink2_f8mv(t, 1, x, z, y, z, ch->f8xh);
        if (r >= 0) return r;
    } else if (n > 8 && !ch->mx_rows && ink2cc_f8mm_on()) {
        ColiCudaTensor *t[1] = {ch->t8[(size_t)i * 6 + 5]};
        CcBuf *x[1] = {ch->ctx}, *y[1] = {ch->a};
        const size_t z[1] = {0};
        const int r = cc_ink2_f8mm(t, 1, x, z, n, y, z, ch->lt_scr, ch->lt_ws);
        if (r >= 0) return r;
    }
    return cc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n);
}
/* COLI_INK2_KVD_ASYNC (on): a prompt chunk's K and V rows down to kvl on a side branch (cc_side_begin), beside the
 * layer's next kernels, as Qwen3.8's chain sends its K and V down (Q38_KVD_ASYNC); kvs's next writer
 * (ink2cc_attn_pre) joins it. 0: on the frames' stream (Inkling-2 Mini, a 2048-row chunk: 8 MiB each, 0.6 ms, the
 * card idle) */
static int ink2cc_kvd_async_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_KVD_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
static int ink2cc_attn_post(Ink2CuChain *ch, Model *m, int i, int n, CcBuf *kvdst, size_t ko, size_t vstride) {
    Cfg *c = &m->c;
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd;
    size_t vs = ch->vs_off;
    /* the epilogue's (ink2cc_attn_dyn_pb): the gate in the join, the K/V copy in the rings' writer, on the device
     * layers' place (kvl at the layer's region) alone */
    const int ep = ch->ep_done;
    ch->ep_done = 0;
    CcEw gate = {CC_EW_SIGMUL, n * H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    if (!(ep & 1) && !cc_ew(ch->ctx, ch->ctx, ch->gt, NULL, NULL, &gate)) return 0;
    const int side = kvdst == ch->kvl && n > CC_MOE_FRAME_ROWS && ink2cc_kvd_async_on() && cc_side_begin();
    int ok;
    if ((ep & 2) && kvdst == ch->kvl) ok = 1;
    else if (!side && n <= CC_MOE_FRAME_ROWS) {   /* a decode step's K and V rows: one launch for both (a grid of two regions) */
        const CcRegion kv[2] = {{ko, 0, (size_t)n * kvo}, {ko + vstride, vs, (size_t)n * kvo}};
        ok = cc_copy_regions(kvdst, ch->kvs, kv, 2);
    } else {
        /* kv_down only consumes the window's suffix. Keep the original
         * offsets so K and V retain the same strides, including on wrap. */
        const int skip = ch->shared_tiles && kvdst == ch->kvl && c->local[i] &&
                         c->window > 0 && n > c->window ? n - c->window : 0;
        const size_t off = (size_t)skip * kvo, count = (size_t)(n - skip) * kvo;
        ok = cc_copy(kvdst, ko + off, ch->kvs, off, count) &&
             cc_copy(kvdst, ko + vstride + off, ch->kvs, vs + off, count);
    }
    if (side) ok = cc_side_end() && ok;
    return ok && ink2cc_wo(ch, i, n);
}
/* state layer v's new K/V rows (kv: K, then V vstride floats on) into the host's cache, as
 * ink2_attention writes them */
static void ink2cc_kv_down(Ink2CuChain *ch, Model *m, int v, int n, int pb, const float *kv, size_t vstride) {
    Cfg *c = &m->c;
    int KV = L_KV(c, v), hd = L_HD(c, v), kvo = KV * hd, cap = ch->cap[v], s0 = n > cap ? n - cap : 0;
    const float *vv = kv + vstride;
    for (int s = s0; s < n; s++) for (int h = 0; h < KV; h++) {
        size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
        memcpy(m->K[v] + dst, kv + src, hd * sizeof(float));
        memcpy(m->V[v] + dst, vv + src, hd * sizeof(float));
    }
}
/* the MoE output of layer i, state layer v (routed: the host's sum, or the frame's) joining the stream:
 * x = res + sconv(mo) */
/* a lone decode row's convolution of x (bank: 2 the attention's output, 3 the MoE's) divided and written to y, plus a
 * with add: one launch (ink2_sconv_add, the reference engine's sconv with add_to_out); -1 not taken.
 * COLI_INK2_SCONV_ADD=0: the ops one at a time */
static int ink2cc_sconv_add(Ink2CuChain *ch, CcBuf *x, int bank, CcBuf *a, CcBuf *y, int n, int D, int i, int v, const Cfg *c) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_SCONV_ADD"); on = !(e && *e == '0'); }
    if (!on || n != 1 || ch->mx_rows) return -1;
    CcSconvAdd p = {D, c->conv_k, 0, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], 0, 0, a != NULL,
                    (float)sqrt((double)(c->conv_k + 1))};
    return cc_ink2_sconv_add(x, ch->prm, ch->rings, a, y, &p);
}
/* The L4 router, experts and join share device-local ids. Pack only the
 * current rows, so a decode step reads back NS*K ids, even after a long prompt.
 * If the extra buffer did not fit use the mapped table with its usual stride. */
static CcBuf *ink2cc_route_ids(Ink2CuChain *ch) {
    return ch->dm_ids_dev ? ch->dm_ids_dev : ch->dm_ids;
}
static size_t ink2cc_route_offset(const Ink2CuChain *ch, int v, int n, int k) {
    return (size_t)v * (ch->dm_ids_dev ? n : ch->dm_rows) * k;
}
static int ink2cc_read_ids(Ink2CuChain *ch, Model *m, int ndq, int n) {
    if (!ch->dm_ids_dev) return 1;
    /* The next frame is queued. Count its predecessor before the copy can
     * replace the host's ids. No captured command writes the host buffer. */
    if (ch->dm_pending) ink2cc_flush_books(m);
    return !ndq || cc_copy(ch->dm_ids, 0, ch->dm_ids_dev, 0, (size_t)ch->NS * n * m->c.topk);
}
/* layer i's (state layer v's) routed experts in the frame as cc_moe takes them, parts 3 */
static void ink2cc_moe_of(Ink2CuChain *ch, Model *m, int i, int v, int n, CcMoe *mp) {
    Cfg *c = &m->c; const int K = c->topk, E = c->n_experts, D = c->hidden, ko = (int)ink2cc_route_offset(ch, v, n, K);
    memset(mp, 0, sizeof *mp);
    mp->S = n; mp->K = K; mp->D = D; mp->I = c->moe_inter; mp->fmt = ch->dm_fmt[i]; mp->gs = ch->dm_gs[i]; mp->act = 1; mp->parts = 3;
    mp->t_off = i * E; mp->x_row = D; mp->i_off = ko; mp->i_row = K; mp->w_off = ko; mp->w_row = K; mp->y_row = D; mp->h_off = -1;
    mp->E = E; mp->fmt_d = ch->dm_fmtd[i];
    mp->esc_off = m->L[i].xgsc ? (int)ch->dm_esc_off : 0; mp->act_a = c->gate_cap; mp->act_b = c->up_cap;
}
/* a lone decode row's routed sum, its convolution and the stream's add in one launch at the join (ink2_moe_join, the
 * reference engine's k_ink_moe_reduce8_sconv_m1): layer i's experts then leave the sum to the join. COLI_INK2_MOE_JOIN=0:
 * cc_moe's sum, then the join */
static int ink2cc_moe_join_on(Ink2CuChain *ch, Model *m, int i, int n) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_MOE_JOIN"); on = !(e && *e == '0'); }
    (void)m; (void)i;
    return on && n == 1 && !ch->mx_rows && cc_ink2_moe_join_ok();
}
static int ink2cc_join(Ink2CuChain *ch, Model *m, int i, int v, int n, CcBuf *routed) {
    Cfg *c = &m->c; int D = c->hidden;
    if (routed == ch->dm_y && ink2cc_moe_join_on(ch, m, i, n)) {
        CcMoe mp;
        ink2cc_moe_of(ch, m, i, v, n, &mp);
        mp.parts = 2;
        CcSconvAdd q = {D, c->conv_k, 0, (int)ch->o_cw[3][i], (int)ch->o_csd[(size_t)3 * ch->NS + v], 0, 0, 1,
                        (float)sqrt((double)(c->conv_k + 1))};
        return cc_ink2_moe_join(ch->dm_tab, ink2cc_route_ids(ch), ch->dm_w, ch->dm_hid, ch->prm, ch->rings, ch->res, ch->x, &mp, &q) == 1;
    }
    if (routed == ch->dm_y && ink2cc_prompt_conv(ch, n))
        return ink2cc_sconv_oop(ch, routed, 0, ch->x, 0, ch->res, NULL, 0, 0, 1, n, D, 3, i, v, c);
    const int r = ink2cc_sconv_add(ch, routed, 3, ch->res, ch->x, n, D, i, v, c);
    if (r >= 0) return r;
    CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_copy(ch->mo, 0, routed, 0, (size_t)n * D) && ink2cc_sconv(ch, ch->mo, 0, n, D, 3, i, v, c) &&
           cc_ew(ch->x, ch->res, ch->mo, NULL, NULL, &add);
}
/* the residual mix of the nb block states (of blk: ch->blk, or a loop pass's pblk) and `part` into y
 * with query q (at qo in prm) */
static int ink2cc_mix_of(Ink2CuChain *ch, CcBuf *blk, CcBuf *part, int nb, size_t qo, CcBuf *y, int n, int D) {
    CcInk2Mix p = {n, D, nb, 0, D, 0, ch->maxb * D, (int)qo, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
    return ch->legacy ? cc_ink2_l4_mix(part, blk, ch->prm, y, &p) : cc_ink2_mix(part, blk, ch->prm, y, &p);
}
static int ink2cc_mix(Ink2CuChain *ch, CcBuf *part, int nb, size_t qo, CcBuf *y, int n, int D) {
    return ink2cc_mix_of(ch, ch->blk, part, nb, qo, y, n, D);
}
/* nq mixes of the same states with their norms: y[j] = norm(mix j) with the weight at nw[j], one launch (ink2_mix_nw, the
 * reference engine's mix with its norm weights); -1 not taken. COLI_INK2_MIX_NORM=0: the mixes then the norms */
static int ink2cc_mix_nw(Ink2CuChain *ch, CcBuf *blk, CcBuf *part, int nb, size_t qo, size_t qs, CcBuf *const *y, const size_t *nw,
                         int nq, int n, int D, float eps) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_MIX_NORM"); on = !(e && *e == '0'); }
    if (!on) return -1;
    CcInk2Mix p = {n, D, nb, 0, D, 0, ch->maxb * D, (int)qo, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
    int off[4];
    for (int j = 0; j < nq; j++) off[j] = (int)nw[j];
    return cc_ink2_mix_nw(part, blk, ch->prm, y, nq, (int)qs, off, eps, &p);
}
/* nq mixes of the same states, query j's at qo + j qs into y[j]: one launch (ink2_mix_n), or one a query */
static int ink2cc_mix_n(Ink2CuChain *ch, CcBuf *blk, CcBuf *part, int nb, size_t qo, size_t qs, CcBuf *const *y, int nq, int n, int D) {
    CcInk2Mix p = {n, D, nb, 0, D, 0, ch->maxb * D, (int)qo, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
    const int r = cc_ink2_mix_n(part, blk, ch->prm, y, nq, (int)qs, NULL, 0, 0, 0.f, &p);
    if (r >= 0) return r;
    for (int j = 0; j < nq; j++) if (!ink2cc_mix_of(ch, blk, part, nb, qo + (size_t)j * qs, y[j], n, D)) return 0;
    return 1;
}
/* A decode step's loop gates as the reference engine's controllers: the mixes write their outputs' norms into the gates'
 * concatenated rows (hn2: slot g of gate g, [slot][n][2 D], the message's half 1, the state's half 0), and G gates run in
 * two launches (cc_ink2_ctrl, lz their ranks). COLI_INK2_CTRL=0: a gate at a time, as before (ink2cc_loop_gate). */
static int ink2cc_ctrl_on(Ink2CuChain *ch, Model *m, int n) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_CTRL"); on = !(e && *e == '0'); }
    return on && n >= 1 && n <= 8 && 4 * n <= ch->rows && m->c.loop_r == 64 && m->c.hidden % 16 == 0 &&
           ch->hn2 && ch->lz && cc_ink_ready();
}
static int ink2cc_mix_cat(Ink2CuChain *ch, Model *m, CcBuf *blk, CcBuf *part, int nb, size_t qo, size_t qs, CcBuf *const *y, int nq,
                          int z0, int half, int n) {
    int D = m->c.hidden;
    CcInk2Mix p = {n, D, nb, 0, D, 0, ch->maxb * D, (int)qo, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
    return cc_ink2_mix_n(part, blk, ch->prm, y, nq, (int)qs, ch->hn2, z0, half, m->c.eps, &p);
}
/* a loop pass's gate g (0 q, 1 k, 2 v, 3 mlp) of layer i: y = (1 - tanh(F z)) h + tanh(G z) msg,
 * z = W [unorm(h); unorm(msg)] (ink2_loop_gate); y may be h */
static int ink2cc_loop_gate(Ink2CuChain *ch, Model *m, int i, int g, CcBuf *h, CcBuf *y, int n) {
    Cfg *c = &m->c; int D = c->hidden;
    ColiCudaTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3];
    if (ch->lg_half && n > CC_MOE_FRAME_ROWS) {
        const ColiCudaInk2ChainOps *ops = cc_ink2_gate_pf_ops();
        const int idx = (i - c->loop_s) * 4 + g;
        const int r = ops ? ops->ink2_gate_pf(ch->lg_half, idx, h, ch->msg[g], y, ch->hn2, ch->lf, ch->lz, n, c->eps) : -1;
        if (r >= 0) return r;
    }
    CcNorm nh = {n, D, 1, 0, D, D, 0, 2 * D, D, 0, 0, CC_NORM_NOW, c->eps, 1.f};
    CcNorm nm = {n, D, 1, 0, D, D, D, 2 * D, D, 0, 0, CC_NORM_NOW, c->eps, 1.f};
    CcEw mix = {CC_EW_LOOPGATE, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_norm(h, ch->prm, ch->hn2, &nh) && cc_norm(ch->msg[g], ch->prm, ch->hn2, &nm) &&
           cc_matmul(t[0], ch->hn2, 0, ch->lz, 0, n) && cc_matmul(t[1], ch->lz, 0, ch->lf, 0, n) &&
           cc_matmul(t[2], ch->lz, 0, ch->lgv, 0, n) && cc_ew(y, ch->lf, ch->lgv, h, ch->msg[g], &mix);
}

/* ---- the routed experts in the frame (cc_route, cc_moe; the CUDA tier's table) ---- */
static int ink2cc_dm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE"); on = !(e && *e == '0'); }
    return on;
}
/* layer i's formats as cc_moe takes them, from expert 0's entry words (cu_xb_expert_entry); every
 * expert of the layer the same, on the device (not the host pool); 0 = the host's step */
static int ink2cc_dm_layer(Ink2CuChain *ch, Model *m, int i, const uint32_t *ent) {
    Cfg *c = &m->c; const int E = c->n_experts;
    const uint32_t fg = ent[14], gs = ent[15], fd = ent[16], gd = ent[17];
    for (int e = 0; e < E; e++) {
        const uint32_t *w = ent + (size_t)e * INK2CC_ENT;
        CcExpert x; memcpy(&x, w, sizeof x);
        if (w[18] != 1u || w[14] != fg || w[15] != gs || w[16] != fd || w[17] != gd || !x.g || x.host) return 0;
    }
    int ok;
    if (fg >= 100) ok = fd >= 100 && (cc_moe_block_type((int)fg - 100) || fg == 140) && (cc_moe_block_type((int)fd - 100) || fd == 140);
    else ok = (fg == 1 || fg == 2 || (fg == 4 && gs >= 16 && gs % 16 == 0)) && fd == fg && gd == gs;
    if (!ok || c->hidden % 32 || c->moe_inter % 32 || c->hidden > CC_MOE_DIM_MAX || c->moe_inter > CC_MOE_DIM_MAX) return 0;
    if (m->L[i].xgsc)   /* a GGUF's NVFP4 layer: gate's and up's scale one number an expert (the tier's start checks) */
        for (int e = 0; e < E; e++) if (m->L[i].xgsc[e] != m->L[i].xusc[e]) return 0;
    ch->dm_fmt[i] = (int)fg; ch->dm_gs[i] = fg == 4 ? (int)gs : 0; ch->dm_fmtd[i] = fg >= 100 ? (int)fd : 0;
    return 1;
}
/* the tier's table read again when its residents moved since (and uploaded: between frames, the
 * previous frame waited for), 0 = no experts in the frame this step */
static int ink2cc_dm_table(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts;
    if (ch->dm_read && ch->dm_epoch == cut_epoch()) return 1;
    int any = 0;
    for (int i = 0; i < L; i++) {
        int nres = cut_dev_table(i, ch->dm_ent);
        if (nres < 0) { ch->dm_state = -1; return 0; }
        ch->dm_on[i] = nres == E && ink2cc_dm_layer(ch, m, i, ch->dm_ent);
        any |= ch->dm_on[i];
        for (int e = 0; e < E; e++) {
            memcpy(&ch->dm_tabh[(size_t)i * E + e], ch->dm_ent + (size_t)e * INK2CC_ENT, sizeof(CcExpert));
            ch->dm_esch[((size_t)i * E + e) * 2] = m->L[i].xgsc ? m->L[i].xgsc[e] : 1.f;
            ch->dm_esch[((size_t)i * E + e) * 2 + 1] = m->L[i].xdsc ? m->L[i].xdsc[e] : 1.f;
        }
    }
    const size_t nt = (size_t)L * E;
    if (!cc_begin() || !cc_write(ch->dm_tab, 0, ch->dm_tabh, nt * sizeof(CcExpert)) ||
        !cc_write(ch->dm_tab, ch->dm_esc_off / 4, ch->dm_esch, nt * 2 * sizeof(float)) || !cc_submit(1)) {
        ch->dm_state = -1; return 0;
    }
    ch->dm_epoch = cut_epoch(); ch->dm_read = 1; ch->dm_reads++;
    if (ch->dm_reads == 1) {
        int nl = 0; for (int i = 0; i < L; i++) nl += ch->dm_on[i];
        fprintf(stderr, "[CUDA] inkling2 chain: the routed experts of %d of %d layers in the frame (the tier holds them all on the device)\n",
                nl, L);
    }
    return any;
}
/* The step's buffers and table, 1 when a layer of it may run its experts here: a decode step's rows,
 * not with TOPP (its kept ranks are the host's), ROUTE_TRACE, cache routing on the host or a
 * backend without CC_INK2_MOE */
static int ink2cc_dmoe(Ink2CuChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts, K = c->topk;
    if (ch->dm_state < 0 || (ch->dm_state > 0 && rows > ch->dm_rows) || (g_topp > 0.f && g_topp < 1.f) || rt_fp || c->n_shared > 0)
        return 0;
    if (ch->dm_state == 0) {
        ch->dm_state = -1;
        if (!ink2cc_dm_wanted() || !(cc_ink2_caps() & CC_INK2_MOE) || !cc_moe_ready() || !cut_ready() || cut_devices() > 1 ||
            E < 1 || E > CC_ROUTE_EMAX || K < 1 || K > CC_ROUTE_KMAX) return 0;
        /* a prompt chunk's rows where the backend takes them (and the device the buffers), else a decode step's */
        int R8 = ink2cc_moe_rows_want(1) && (cc_ink2_caps() & CC_INK2_MOE_ROWS) ? ink2cc_chunk_rows() : CC_MOE_FRAME_ROWS;
        if (R8 < CC_MOE_FRAME_ROWS) R8 = CC_MOE_FRAME_ROWS;
        const size_t nt = (size_t)L * E;
        ch->dm_esc_off = (nt * sizeof(CcExpert) + 255) & ~(size_t)255;
        ch->dm_on = calloc((size_t)L, 1); ch->dm_fmt = calloc((size_t)L, sizeof(int));
        ch->dm_gs = calloc((size_t)L, sizeof(int)); ch->dm_fmtd = calloc((size_t)L, sizeof(int));
        ch->dm_ent = malloc((size_t)E * INK2CC_ENT * sizeof(uint32_t));
        ch->dm_tabh = calloc(nt, sizeof(CcExpert)); ch->dm_esch = malloc(nt * 2 * sizeof(float));
        if (!ch->dm_on || !ch->dm_fmt || !ch->dm_gs || !ch->dm_fmtd || !ch->dm_ent || !ch->dm_tabh || !ch->dm_esch) return 0;
        if (!(ch->dm_tab = cc_buf(ch->dm_esc_off + nt * 2 * sizeof(float), CC_DEV))) {
            fprintf(stderr, "[CUDA] inkling2 chain: no device memory for the routed experts' table; their host's step\n");
            return 0;
        }
        for (;;) {   /* a prompt chunk's buffers, a decode step's where the device refuses them */
            if ((ch->dm_ids = cc_buf((size_t)ch->NS * R8 * K * sizeof(int), CC_DOWN)) &&
                (ch->dm_w = cc_buf((size_t)ch->NS * R8 * K * sizeof(float), CC_DEV)) &&
                (ch->dm_hid = cc_buf(cc_moe_hid_floats(R8, K, c->hidden, c->moe_inter, E) * sizeof(float), CC_DEV)) &&
                (ch->dm_y = cc_buf((size_t)R8 * c->hidden * sizeof(float), CC_DEV)) &&
                (ch->kvl = cc_buf((size_t)ch->NS * 2 * R8 * ch->kvo_max * sizeof(float), CC_DOWN))) break;
            cc_free(ch->dm_ids); cc_free(ch->dm_w); cc_free(ch->dm_hid); cc_free(ch->dm_y); cc_free(ch->kvl);
            ch->dm_ids = ch->dm_w = ch->dm_hid = ch->dm_y = ch->kvl = NULL;
            if (R8 <= CC_MOE_FRAME_ROWS) {
                fprintf(stderr, "[CUDA] inkling2 chain: no device memory for the routed experts' buffers; their host's step\n");
                return 0;
            }
            R8 = CC_MOE_FRAME_ROWS;
        }
        ch->dm_rows = R8;
        if (ch->single) ch->dm_ids_dev = cc_buf((size_t)ch->NS * R8 * K * sizeof(int), CC_DEV);
        if (R8 > CC_MOE_FRAME_ROWS)
            fprintf(stderr, "[CUDA] inkling2 chain: a prompt chunk's routed experts in the frame too, %d rows a chunk "
                            "(COLI_CUDA_CHAIN_MOE_ROWS=0: a decode step's only)\n", R8);
        ch->dm_state = 1;
    }
    if (rows > ch->dm_rows) return 0;   /* a chunk past the buffers (they fell back to a decode step's): the host's step */
    const int on = ink2cc_dm_table(ch, m);
    /* CC_INK2_MOE_ROWS takes a GGUF's blocks, CC_INK2_MOE_ROWS_I4 the tier's int4 too: a layer of int4 (fmt 4) in a
     * prompt chunk's frame of a backend without it failed the chain's first forward, which turned it off for the
     * server's life (Inkling-2-Mini int4 on a GB10: 4.4 tok/s, 24.5-25.3 with the chain); there such a chunk's
     * experts are the host's step, a decode step's stay here */
    if (on && rows > CC_MOE_FRAME_ROWS) {
        const int L = m->c.n_layers, i4 = (cc_ink2_caps() & CC_INK2_MOE_ROWS_I4) != 0;
        for (int i = 0; i < L; i++)
            if (ch->dm_on[i] && ch->dm_fmt[i] < 100 && !(i4 && ch->dm_fmt[i] == 4 && ch->dm_gs[i] >= 16 && ch->dm_gs[i] % 16 == 0 &&
                                                         (!ch->dm_fmtd[i] || ch->dm_fmtd[i] == 4))) {
                static int said;
                if (!said) {
                    said = 1;
                    fprintf(stderr, "[CUDA] inkling2 chain: the tier's int4 g64 experts run in the frame for a decode step; "
                                    "a prompt chunk's are the host's step (the frame's rows take a GGUF's blocks)\n");
                }
                return 0;
            }
    }
    return on;
}
/* after the frame: a step whose experts ran there (layer i, state layer v), its K/V rows into the
 * host's cache and its books, as moe_ex and ink_vk_moe keep them */
/* a multiplexed step's K/V rows (kv: K, then V vstride floats on) into each row's conversation's host cache */
static void ink2cc_kv_down_mx(Ink2CuChain *ch, Model *m, int v, int n, const float *kv, size_t vstride) {
    Cfg *c = &m->c;
    int KV = L_KV(c, v), hd = L_HD(c, v), kvo = KV * hd, cap = ch->cap[v];
    const float *vv = kv + vstride;
    for (int s = 0; s < n; s++) {
        InkSeq *q = ch->mx_rows[s].seq;
        const int pos = ch->mx_rows[s].pos;
        for (int h = 0; h < KV; h++) {
            size_t dst = ((size_t)h * cap + (size_t)pos % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
            memcpy(q->K[v] + dst, kv + src, hd * sizeof(float));
            memcpy(q->V[v] + dst, vv + src, hd * sizeof(float));
        }
    }
}
/* A grouped visit has waited on the event after its K/V readback.
 * Finish its host mirror while the next visit runs on another region. */
static void ink2cc_grouped_kv(Ink2CuChain *ch, Model *m, int v, int n, int pb) {
    const size_t stride = (size_t)ch->dm_rows * ch->kvo_max;
    ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvl) + (size_t)v * 2 * stride, stride);
}
/* the frame's layers' K/V rows from kvl to the host's cache, the layers on OpenMP's threads (each its own state
 * layer's rows: a 1024-row chunk of Inkling-2-Mini moves about 200 MB here, 55 ms on one thread, the card idle) */
static void ink2cc_dmoe_kv(Ink2CuChain *ch, Model *m, const int *dq, int ndq, int n, int pb) {
    const size_t reg = (size_t)2 * ch->dm_rows * ch->kvo_max;
#pragma omp parallel for schedule(dynamic, 1) if (ndq > 1 && (size_t)n * (size_t)ndq >= 256)
    for (int k = 0; k < ndq; k++) {
        const int v = dq[2 * k + 1];
        if (ch->mx_rows) ink2cc_kv_down_mx(ch, m, v, n, (const float *)cc_ptr(ch->kvl) + (size_t)v * reg, reg / 2);
        else ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvl) + (size_t)v * reg, reg / 2);
    }
}
/* COLI_INK2_KV_THREAD (on): a prompt chunk's K/V rows go from kvl to the host's cache on a thread of their own
 * while the card runs the next chunk (the last chunk's as before, ink2cc_dmoe_kv); the next chunk takes a layer's
 * kvl region only once the thread has copied it out (ink2cc_kvw_wait). 0: between the chunks, the card idle
 * (Inkling-2 Mini, 2048-row chunks: 42 ms a chunk, 105 the first) */
static int ink2cc_kvw_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_KV_THREAD"); on = !(e && *e == '0'); }
    return on;
}
static void *ink2cc_kvw_main(void *arg) {
    Ink2CuChain *ch = (Ink2CuChain *)arg;
    const size_t reg = (size_t)2 * ch->dm_rows * ch->kvo_max;
    for (int k = 0; k < ch->kvw_ndq; k++) {
        const int v = ch->kvw_dq[2 * k + 1];
        ink2cc_kv_down(ch, ch->kvw_m, v, ch->kvw_n, ch->kvw_pb, (const float *)cc_ptr(ch->kvl) + (size_t)v * reg, reg / 2);
        __atomic_store_n(&ch->kvw_done, k + 1, __ATOMIC_RELEASE);
    }
    return NULL;
}
static void ink2cc_kvw_join(Ink2CuChain *ch) {
    if (!ch->kvw_on) return;
    pthread_join(ch->kvw_t, NULL);
    ch->kvw_on = 0;
}
/* the frame's layers' K/V rows on the thread; 0 not taken (the caller copies them) */
static int ink2cc_kvw_start(Ink2CuChain *ch, Model *m, const int *dq, int ndq, int n, int pb) {
    ink2cc_kvw_join(ch);
    if (!ink2cc_kvw_want() || ch->mx_rows || ndq < 1) return 0;
    int *d = realloc(ch->kvw_dq, (size_t)2 * ndq * sizeof(int));
    if (!d) return 0;
    ch->kvw_dq = d;
    memcpy(d, dq, (size_t)2 * ndq * sizeof(int));
    ch->kvw_m = m; ch->kvw_n = n; ch->kvw_pb = pb; ch->kvw_ndq = ndq; ch->kvw_done = 0;
    if (pthread_create(&ch->kvw_t, NULL, ink2cc_kvw_main, ch) != 0) return 0;
    ch->kvw_on = 1;
    return 1;
}
/* before a frame writes state layer v's kvl region again: the thread past it */
static void ink2cc_kvw_wait(Ink2CuChain *ch, int v) {
    if (!ch->kvw_on) return;
    int k = 0;
    while (k < ch->kvw_ndq && ch->kvw_dq[2 * k + 1] != v) k++;
    if (k >= ch->kvw_ndq) return;
    while (__atomic_load_n(&ch->kvw_done, __ATOMIC_ACQUIRE) <= k) sched_yield();
}
/* the frame's layer i (state layer v): its books (the hits, the history, the tier's heat), after ink2cc_dmoe_kv */
static void ink2cc_dmoe_done(Ink2CuChain *ch, Model *m, int i, int v, int n, int pb) {
    const int K = m->c.topk;
    (void)pb;
    const int *ids = (const int *)cc_ptr(ch->dm_ids) + ink2cc_route_offset(ch, v, n, K);
    m->ereq += (uint64_t)n * K; m->euse += (uint64_t)n * K;
    for (int j = 0; j < n * K; j++) {
        if (ids[j] < 0) continue;
        if (m->eusage && m->eusage[i]) m->eusage[i][ids[j]]++;
        ehit_mark(m, i, ids[j]);
    }
    cut_dev_count(i, n, K, ids);
    ch->dm_layers++;
}

/* ---- CUDA graphs (INK2_CC_GRAPH, default on): per-step segments 0 (pre-attn) and 1 (post-attn+moe) ---- */
#include "inkling2_cuchain_single.h"

static unsigned long long ink2g_mix(unsigned long long h, const void *p) {
    uintptr_t v = (uintptr_t)p;
    for (size_t k = 0; k < sizeof v; k++) { h ^= (unsigned char)(v >> (8 * k)); h *= 0x100000001b3ULL; }
    return h;
}
static unsigned long long ink2g_buf(unsigned long long h, const CcBuf *b) { return ink2g_mix(h, b ? cc_dev_addr(b) : NULL); }
static unsigned long long ink2g_fp(Ink2CuChain *ch) {
    CcBuf *all[] = {ch->prm, ch->rings, ch->x, ch->res, ch->blk, ch->hq, ch->hk, ch->hv, ch->nq, ch->nk, ch->nv,
                    ch->q, ch->kvs, ch->r, ch->gt, ch->ctx, ch->a, ch->mo, ch->dyn, ch->ts, ch->lg, ch->fin, ch->outd, ch->pb_dev, ch->rel_part,
                    ch->h2d, ch->lgd, ch->kvd, ch->routed, ch->xpre, ch->xprev, ch->pblk,
                    ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], ch->hn2, ch->lz, ch->lf, ch->lgv,
                    ch->dm_tab, ink2cc_route_ids(ch), ch->dm_w, ch->dm_hid, ch->dm_y, ch->kvl, ch->lgv_d, ch->tk_scr, ch->tk_out, ch->f8xh, ch->lt_scr, ch->lt_ws};
    unsigned long long h = 0xcbf29ce484222325ULL;
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->rows);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->vs_off);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->dm_epoch);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->dm_state);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->max_t);
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) h = ink2g_buf(h, all[k]);
    for (int v = 0; v < ch->NS; v++) { h = ink2g_buf(h, ch->kc[v]); h = ink2g_buf(h, ch->vc[v]); }
    return h;
}
/* a multiplexed step's: its kernels read the places through the tables, not the chain's own state arrays */
static unsigned long long ink2g_fp_mx(Ink2CuChain *ch) {
    CcBuf *all[] = {ch->prm, ch->x, ch->res, ch->blk, ch->hq, ch->hk, ch->hv, ch->nq, ch->nk, ch->nv,
                    ch->q, ch->kvs, ch->r, ch->gt, ch->ctx, ch->a, ch->mo, ch->dyn, ch->ts, ch->lg, ch->fin, ch->outd, ch->rel_part,
                    ch->h2d, ch->lgd, ch->kvd, ch->routed, ch->xpre, ch->xprev, ch->pblk,
                    ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], ch->hn2, ch->lz, ch->lf, ch->lgv,
                    ch->dm_tab, ink2cc_route_ids(ch), ch->dm_w, ch->dm_hid, ch->dm_y, ch->kvl,
                    ch->mx_rtab, ch->mx_ktab, ch->mx_vtab, ch->mx_pos};
    unsigned long long h = 0x84222325cbf29ce4ULL;
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->rows);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->vs_off);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->dm_epoch);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->dm_state);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->max_t);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->kvh);
    h = ink2g_mix(h, (const void *)(uintptr_t)ch->kv8);
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) h = ink2g_buf(h, all[k]);
    return h;
}
static int ink2cc_seg0_ops(Ink2CuChain *ch, Model *m, int i, int v, int pass, int n,
                           int pending, int pi, int pv, int prev_dev, int B, int preB, int nprev, int lp, int ls, int st) {
    Cfg *c = &m->c; int D = c->hidden, local = c->local[i];
    Ink2Layer *x2 = m->L[i].x2;
    const int msg = lp && pass > 0;
    int ok = 1;
    if (pending) ok = ink2cc_join(ch, m, pi, pv, n, prev_dev ? ch->dm_y : ch->routed);
    if (ok && lp && i == ls) {
        if (pass == 0) {
            ok = cc_copy(ch->xpre, 0, ch->x, 0, (size_t)n * D);
        } else {
            ok = cc_copy(ch->xprev, 0, ch->x, 0, (size_t)n * D) && cc_copy(ch->x, 0, ch->xpre, 0, (size_t)n * D);
            if (ok && nprev > 0) {
                CcRegion *rg = malloc(sizeof *rg * (size_t)n);
                if (!rg) return 0;
                for (int s = 0; s < n; s++)
                    rg[s] = (CcRegion){(size_t)s * ch->maxb * D, ((size_t)s * ch->maxb + preB + 1) * D, (size_t)nprev * D};
                ok = cc_copy_regions(ch->pblk, ch->blk, rg, n);
                free(rg);
            }
        }
    }
    CcBuf *iq = ch->x, *ik = ch->x, *iv = ch->x;
    const int ctrl = ok && msg && ink2cc_ctrl_on(ch, m, n);
    if (ctrl) {   /* the reference engine's controllers: the messages with their norms (the MLP gate's slot 3 too) */
        CcBuf *hy[3] = {ch->hq, ch->hk, ch->hv}, *mg[3] = {ch->msg[0], ch->msg[1], ch->msg[2]};
        /* the messages' and the projections' mixes in one launch (ink2_mix_pre, the reference engine's
         * k_ink_attn_res_3x_cat_rms); COLI_INK2_MIX_PRE=0 or not taken: one launch each */
        static int pre_on = -1;
        if (pre_on < 0) { const char *e = getenv("COLI_INK2_MIX_PRE"); pre_on = !(e && *e == '0'); }
        int pre = -1;
        if (pre_on && x2->aq) {
            CcInk2Mix pa = {n, D, nprev, 0, D, 0, ch->maxb * D, (int)(ch->o_lq + (size_t)(i - ls) * 4 * D), 0, D, 1e-6f,
                            (float)(1.0 / sqrt((double)D))};
            CcInk2Mix pb = {n, D, B, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
            pre = cc_ink2_mix_pre(ch->xprev, ch->pblk, ch->msg, 4, D, &pa, ch->x, ch->blk, hy, 3, local ? 0 : D, &pb, ch->prm, ch->hn2,
                                  c->eps);
            if (pre == 0) return 0;
        }
        if (pre < 0 && ink2cc_mix_cat(ch, m, ch->pblk, ch->xprev, nprev, ch->o_lq + (size_t)(i - ls) * 4 * D, D, ch->msg, 4, 0, 1, n) != 1)
            return 0;
        if (x2->aq) {
            if ((pre < 0 && ink2cc_mix_cat(ch, m, ch->blk, ch->x, B, ch->o_aq[i], local ? 0 : D, hy, 3, 0, 0, n) != 1) ||
                cc_ink2_ctrl(&ch->t_lg[(size_t)i * 4 * 3], 3, ch->hn2, 0, ch->lz, hy, mg, hy, n, D) != 1) return 0;
            CcBuf *nx[3] = {ch->hq, ch->hk, ch->hv}, *ny[3] = {ch->nq, ch->nk, ch->nv};
            const size_t nw[3] = {ch->o_n1[i], local ? ch->o_n1[i] : ch->o_n2[i], local ? ch->o_n1[i] : ch->o_n3[i]};
            return ink2cc_norm_n(nx, ch->prm, nw, ny, 3, n, D, c->eps) && ink2cc_attn_pre(ch, m, i, v, 1, n);
        }
    } else if (ok && msg) ok = ink2cc_mix_n(ch, ch->pblk, ch->xprev, nprev, ch->o_lq + (size_t)(i - ls) * 4 * D, D, ch->msg, 4, n, D);
    if (ok && x2->aq && !msg) {   /* the mixes straight into the norms the projections read */
        CcBuf *ny[3] = {ch->nq, ch->nk, ch->nv};
        const size_t nw[3] = {ch->o_n1[i], ch->o_n2[i], ch->o_n3[i]};
        const int r = ink2cc_mix_nw(ch, ch->blk, ch->x, B, ch->o_aq[i], D, ny, nw, local ? 1 : 3, n, D, c->eps);
        if (r >= 0) return r && ink2cc_attn_pre(ch, m, i, v, !local, n);
    }
    if (ok && x2->aq) {
        CcBuf *hy[3] = {ch->hq, ch->hk, ch->hv};
        ok = ink2cc_mix_n(ch, ch->blk, ch->x, B, ch->o_aq[i], D, hy, local ? 1 : 3, n, D);
        iq = ch->hq; ik = local ? ch->hq : ch->hk; iv = local ? ch->hq : ch->hv;
    }
    if (ok && msg) {
        ok = ink2cc_loop_gate(ch, m, i, 1, ik, ch->hk, n) && ink2cc_loop_gate(ch, m, i, 2, iv, ch->hv, n) &&
             ink2cc_loop_gate(ch, m, i, 0, iq, ch->hq, n);
        iq = ch->hq; ik = ch->hk; iv = ch->hv;
    }
    const int sep = !local || msg;
    CcBuf *nx[3] = {iq, ik, iv}, *ny[3] = {ch->nq, ch->nk, ch->nv};
    const size_t nw[3] = {ch->o_n1[i], local ? ch->o_n1[i] : ch->o_n2[i], local ? ch->o_n1[i] : ch->o_n3[i]};
    ok = ok && ink2cc_norm_n(nx, ch->prm, nw, ny, sep ? 3 : 1, n, D, c->eps);
    return ok && ink2cc_attn_pre(ch, m, i, v, sep, n);
}
static int ink2cc_attn_residual(Ink2CuChain *ch, const Cfg *c, int i, int v, int n, int B, int first) {
    const int D = c->hidden;
    if (ink2cc_prompt_conv(ch, n)) {
        /* At block start save the incoming stream in blk, otherwise add it. */
        return ink2cc_sconv_oop(ch, ch->a, 0, ch->res, 0, ch->x, first ? ch->blk : NULL,
                                (size_t)B * D, ch->maxb * D, first ? 2 : 1, n, D, 2, i, v, c);
    }
    const int fa = ink2cc_sconv_add(ch, ch->a, 2, first ? NULL : ch->x, first ? ch->a : ch->res, n, D, i, v, c);
    if (!fa || (fa < 0 && !ink2cc_sconv(ch, ch->a, 0, n, D, 2, i, v, c))) return 0;
    if (first) {
        CcRegion *rg = malloc(sizeof *rg * (size_t)n);
        if (!rg) return 0;
        for (int s = 0; s < n; s++) rg[s] = (CcRegion){((size_t)s * ch->maxb + B) * D, (size_t)s * D, (size_t)D};
        const int ok = cc_copy_regions(ch->blk, ch->x, rg, n) && cc_copy(ch->res, 0, ch->a, 0, (size_t)n * D);
        free(rg);
        return ok;
    }
    if (fa > 0) return 1;
    CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(ch->res, ch->x, ch->a, NULL, NULL, &add);
}
static int ink2cc_seg1_ops(Ink2CuChain *ch, Model *m, int i, int v, int pass, int n, int dl, int B, int lp) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk, blkn = c->res_block > 0 ? c->res_block : 1;
    Layer *l = &m->L[i];
    const int msg = lp && pass > 0;
    const size_t reg = (size_t)2 * (ch->dm_rows > 0 ? ch->dm_rows : CC_MOE_FRAME_ROWS) * ch->kvo_max;
    int ok = dl ? ink2cc_attn_post(ch, m, i, n, ch->kvl, (size_t)v * reg, reg / 2)
                : ink2cc_attn_post(ch, m, i, n, ch->kvd, 0, (size_t)ch->rows * ch->kvo_max);
    const int first = i % blkn == 0, b_after = B + first;
    ok = ok && ink2cc_attn_residual(ch, c, i, v, n, B, first);
    if (ok && msg && ink2cc_ctrl_on(ch, m, n)) {   /* the MLP's gate as the reference engine's controller: its message's
                                                  * half of slot 3 the step's message mix wrote */
        CcBuf *hy[1] = {ch->hq}, *mg[1] = {ch->msg[3]};
        int r = ink2cc_mix_cat(ch, m, ch->blk, ch->res, b_after, ch->o_mq[i], D, hy, 1, 3, 0, n);
        if (r == 1) r = cc_ink2_ctrl(&ch->t_lg[((size_t)i * 4 + 3) * 3], 1, ch->hn2, 3, ch->lz, hy, mg, hy, n, D);
        if (r != 1) return 0;   /* the messages' halves are there only on this path (ink2cc_seg0's) */
    } else if (ok && !msg) {   /* the mix straight into the norm the router and the experts read */
        CcBuf *ny[1] = {ch->nq};
        const size_t nw[1] = {ch->o_post[i]};
        const int r = ink2cc_mix_nw(ch, ch->blk, ch->res, b_after, ch->o_mq[i], 0, ny, nw, 1, n, D, c->eps);
        if (r == 0) return 0;
        ok = r == 1 ? 1 : ink2cc_mix(ch, ch->res, b_after, ch->o_mq[i], ch->hq, n, D) &&
                          ink2cc_norm(ch->hq, ch->prm, ch->o_post[i], ch->nq, n, D, c->eps);
    } else {
        ok = ok && ink2cc_mix(ch, ch->res, b_after, ch->o_mq[i], ch->hq, n, D) &&
             (!msg || ink2cc_loop_gate(ch, m, i, 3, ch->hq, ch->hq, n)) &&
             ink2cc_norm(ch->hq, ch->prm, ch->o_post[i], ch->nq, n, D, c->eps);
    }
    if (ok && msg && ink2cc_ctrl_on(ch, m, n)) {
        CcBuf *nx[1] = {ch->hq}, *ny[1] = {ch->nq};
        const size_t nw[1] = {ch->o_post[i]};
        ok = ink2cc_norm_n(nx, ch->prm, nw, ny, 1, n, D, c->eps);
    }
    ok = ok && ink2cc_side_proj(ch, ch->t_router[i], ch->nq, ch->lg, 0, n);
    if (dl) {
        if (ch->shared_tiles && n > CC_MOE_FRAME_ROWS) {
            CcInk2PfRouteDev rd = {n, E, K, ch->o_rb[i], c->route_scale * l->rgs};
            if (!ok || !cc_ink2_pf_route_dev(ch->lg, ch->prm, ch->pf_cntd, &rd)) return 0;
            const int *cnt = (const int *)cc_ptr(ch->pf_cntd);
            if (n <= 128 && cc_mark_ready() && ink2_prefill_moe_cpasync_on()) {
                /* The mark covers both K/V readback and the histogram. Queue
                 * the experts before waiting for the host's book-keeping. */
                CcMoe mp;
                ink2cc_moe_of(ch, m, i, v, n, &mp);
                if (!cc_side_join() || !cc_mark(0, 0)) return 0;
                const int r = cc_ink2_short_moe(ch->dm_tab, ch->nq, ch->dm_y, &mp);
                if (!r) return 0;
                if (r > 0) {
                    if (!cc_mark(0, 1) || ink2cc_pf_count(m, i, n, cnt, NULL) != n * K) return 0;
                    ch->dm_layers++;
                    return 1;
                }
            }
            return cc_submit(1) && cc_begin() && ink2cc_pf_moe_dev_step(ch, m, l, i, n, cnt, ch->dm_y);
        }
        const int ko = (int)ink2cc_route_offset(ch, v, n, K);
        CcRoute rp = {n, E, K, 1, 0, E, (int)ch->o_rb[i], 1, ko, K, ko, K, 1, 1, 1, 1.f, c->route_scale * l->rgs, 0.f};
        CcMoe mp;
        ink2cc_moe_of(ch, m, i, v, n, &mp);
        if (ink2cc_moe_join_on(ch, m, i, n)) mp.parts = 1;   /* the sum in the join (ink2cc_join) */
        CcBuf *ids = ink2cc_route_ids(ch);
        const int fast = ch->single && E == 128 && K <= CC_ROUTE_KMAX && ink2cc_fusions_wanted();
        return ok && (fast ? cc_ink2_route_128(ch->lg, ch->prm, ids, ch->dm_w, &rp)
                           : cc_route(ch->lg, ch->prm, ids, ch->dm_w, &rp)) &&
               cc_moe(ch->dm_tab, ch->nq, ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
    }
    return ok && cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->h2d, 0, ch->nq, 0, (size_t)n * D);
}
static int ink2cc_seg(Ink2CuChain *ch, Model *m, int st, int seg, int gr_on, unsigned long long fp,
                      int i, int v, int pass, int n, int pending, int pi, int pv, int prev_dev,
                      int dl, int B, int preB, int nprev, int lp, int ls) {
    if (!gr_on || !ch->g_on || st >= ch->g_steps)
        return seg == 0 ? ink2cc_seg0_ops(ch, m, i, v, pass, n, pending, pi, pv, prev_dev, B, preB, nprev, lp, ls, st)
                        : ink2cc_seg1_ops(ch, m, i, v, pass, n, dl, B, lp);
    unsigned long long key = 1ULL + (unsigned long long)n + ((unsigned long long)pending << 8) +
                             ((unsigned long long)prev_dev << 9) + ((unsigned long long)dl << 10) +
                             ((unsigned long long)B << 12);
    fp = ink2g_mix(fp, cc_graph_scratch());
    Ink2CcGraph *w = ch->gr + ((size_t)st * INK2G_SEGS + seg) * INK2G_WAYS, *e = NULL, *old = w;
    for (int k = 0; k < INK2G_WAYS && !e; k++) {
        if (w[k].key == key && w[k].fp == fp) e = &w[k];
        else if (w[k].tick < old->tick) old = &w[k];
    }
    ch->g_tick++;
    if (!e) {
        cc_graph_free(old->exec);
        *old = (Ink2CcGraph){key, fp, ch->g_tick, NULL};
        ch->g_eager++;
        return seg == 0 ? ink2cc_seg0_ops(ch, m, i, v, pass, n, pending, pi, pv, prev_dev, B, preB, nprev, lp, ls, st)
                        : ink2cc_seg1_ops(ch, m, i, v, pass, n, dl, B, lp);
    }
    e->tick = ch->g_tick;
    if (e->exec) { ch->g_launch++; return cc_graph_launch(e->exec); }
    void *x = NULL; int ok = 0, broke = 1;
    if (cc_graph_begin()) {
        ok = seg == 0 ? ink2cc_seg0_ops(ch, m, i, v, pass, n, pending, pi, pv, prev_dev, B, preB, nprev, lp, ls, st)
                      : ink2cc_seg1_ops(ch, m, i, v, pass, n, dl, B, lp);
        x = cc_graph_end(&broke);
        if (x && ok) { e->exec = x; ch->g_capture++; return cc_graph_launch(x); }
        cc_graph_free(x);
        if (!x && !broke) return 0;
    } else if (cc_lost()) return 0;
    fprintf(stderr, "[CUDA] inkling2 chain: INK2_CC_GRAPH: step %d seg %d did not capture; running ops one by one\n", st, seg);
    ch->g_on = 0;
    ink2cc_free_graphs(ch);
    return seg == 0 ? ink2cc_seg0_ops(ch, m, i, v, pass, n, pending, pi, pv, prev_dev, B, preB, nprev, lp, ls, st)
                    : ink2cc_seg1_ops(ch, m, i, v, pass, n, dl, B, lp);
}

/* Inkling-2's logits' softcap on the card after lm_head, in the step's graph (the reference engine keeps the logits on the
 * card); the host then copies them as they are. COLI_INK2_HEAD_CAP=0: ink2_head_post on the host */
static int ink2cc_cap_dev(const Model *m) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_HEAD_CAP"); on = !(e && *e == '0'); }
    return on && m->c.v2 && m->c.logit_cap > 0 && cc_ink2_softcap_ok();
}
/* lm_head of nl rows of fin into outd, their softcap on the card where ink2cc_cap_dev; a decode row handing its sampler
 * candidates (cand_now): the logits on the card (lgv_d) and their top 128 to tk_out, as the reference engine's head */
static int ink2cc_head(Ink2CuChain *ch, Model *m, int nl) {
    if (ch->cand_now && nl == 1)
        return cc_matmul(ch->t_lm, ch->fin, 0, ch->lgv_d, 0, 1) &&
               cc_ink2_softcap(ch->lgv_d, 0, m->c.unpad_vocab, m->c.logit_cap) &&
               cc_ink2_topk(ch->lgv_d, m->c.unpad_vocab, ch->tk_scr, ch->tk_out);
    return cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, nl) &&
           (!ink2cc_cap_dev(m) || cc_ink2_softcap(ch->outd, 0, (long)nl * m->c.unpad_vocab, m->c.logit_cap));
}
/* Whole-forward ops (all steps + final join + output mix + final norm + lm_head) for single-graph capture. */
static int ink2cc_full_ops(Ink2CuChain *ch, Model *m, int n, int last, int nc_glob, int mx) {
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, blkn = c->res_block > 0 ? c->res_block : 1;
    const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L;
    const int steps = L + (lp ? (c->loop_p - 1) * (le - ls) : 0);
    int ok = 1, pending = 0, B = 0, pi = 0, pv = 0, preB = 0, nprev = 0;
    for (int st = 0; st < steps && ok; st++) {
        int i, v, pass = 0;
        if (st < le) i = v = st;
        else if (st < le + (c->loop_p - 1) * (le - ls)) {
            pass = 1 + (st - le) / (le - ls); i = ls + (st - le) % (le - ls); v = ink_sl(c, pass, i);
        } else i = v = st - (lp ? (c->loop_p - 1) * (le - ls) : 0);
        if (lp && i == ls) {
            if (pass == 0) preB = B;
            else { nprev = B - preB - 1; B = preB; }
        }
        ok = ink2cc_seg0_ops(ch, m, i, v, pass, n, pending, pi, pv, 1, B, preB, nprev, lp, ls, st) &&
             (mx ? ink2cc_attn_dyn(ch, m, i, v, n, 0) : ink2cc_attn_dyn_pb(ch, m, i, v, n, nc_glob)) &&   /* mx: the rows ops' tables */
             ink2cc_seg1_ops(ch, m, i, v, pass, n, 1, B, lp);
        if (ok && i % blkn == 0) B++;
        pending = 1; pi = i; pv = v;
    }
    if (ok && pending) ok = ink2cc_join(ch, m, pi, pv, n, ch->dm_y);
    ok = ok && ink2cc_mix(ch, ch->x, B, ch->o_outq, ch->hq, n, D);
    if (ok && last) {   /* mx: every row's logits, each the next token of its own conversation */
        const int nl = mx ? n : 1;
        CcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, nl * D, c->mup};
        CcNorm fp = {nl, D, 1, mx ? 0 : (n - 1) * D, D, D, 0, D, D, (int)ch->o_final, 0, 0, c->eps, 1.f};
        ok = cc_norm(ch->hq, ch->prm, ch->fin, &fp) && cc_sconv(ch->fin, NULL, NULL, &dv) &&
             ink2cc_head(ch, m, nl);
    }
    return ok;
}
static int ink2cc_full_run(Ink2CuChain *ch, Model *m, int n, int last, int nc_glob, unsigned long long fp, int mx) {
    const unsigned long long key = 1ULL + (unsigned long long)n + ((unsigned long long)(last ? 1 : 0) << 8) +
                                   ((unsigned long long)nc_glob << 10) + ((unsigned long long)(ch->cand_now != 0) << 41) +
                                   (mx ? (1ULL << 40) + ((unsigned long long)ch->mx_nc_loc << 32) : 0);   /* a multiplexed step's own */
    fp = ink2g_mix(fp, cc_graph_scratch());
    Ink2CcGraph *w = ch->gr_full, *e = NULL, *old = w;
    for (int k = 0; k < INK2G_FULL_WAYS && !e; k++) {
        if (w[k].key == key && w[k].fp == fp) e = &w[k];
        else if (w[k].tick < old->tick) old = &w[k];
    }
    ch->g_tick++;
    if (!e) {
        cc_graph_free(old->exec);
        *old = (Ink2CcGraph){key, fp, ch->g_tick, NULL};
        ch->g_eager++; ch->mx_g_eager += mx != 0;
        return ink2cc_full_ops(ch, m, n, last, nc_glob, mx);
    }
    e->tick = ch->g_tick;
    if (e->exec) { ch->g_full_launch++; ch->mx_g_launch += mx != 0; return cc_graph_launch(e->exec); }
    void *x = NULL; int ok = 0, broke = 1;
    if (cc_graph_begin()) {
        ok = ink2cc_full_ops(ch, m, n, last, nc_glob, mx);
        x = cc_graph_end(&broke);
        if (x && ok) { e->exec = x; ch->g_full_capture++; ch->mx_g_capture += mx != 0; return cc_graph_launch(x); }
        cc_graph_free(x);
        if (!x && !broke) return 0;
    } else if (cc_lost()) return 0;
    fprintf(stderr, "[CUDA] inkling2 chain: INK2_CC_GRAPH: whole-forward graph did not capture; falling back to per-step\n");
    ch->g_on = 0;
    ink2cc_free_graphs(ch);
    return ink2cc_full_ops(ch, m, n, last, nc_glob, mx);
}

/* ---- several conversations at once (KV_SLOTS > 1) ------------------------------------------
 * A place a conversation on the card: its state layers' K/V (a ring for a sliding layer, float16 with the chain's
 * mirrors) and its four convolution banks' states, as the chain's own arrays hold one conversation's. The
 * conversation the Model holds has its place's arrays in the chain's (ink2cc_conv_load), so its prompt runs as a
 * lone one's; a decode step runs a row of each conversation in one forward (ink2cc_mux_step): the matrices and the
 * experts once for all, each row's convolutions and attention on its own place, every row's logits. A request
 * without a place waits for one (inkling.c's serve_mux); a running conversation's place is never handed over. */
/* the chain's places hold the conversations' state (ink_seq_swap leaves it to them); not when it failed: a rebuild
 * (ink2cc_mux_stop) swaps conversations on the host's arrays alone */
static int ink2cc_places_on(Model *m) {
    const Ink2CuChain *ch = ink2cc_of(m);
    return g_cu_chain && ch && ch->ok && !ch->failed && ch->conv != NULL;
}
static size_t ink2cc_conv_bytes(const Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; size_t b = ch->csd_n * sizeof(float);
    for (int i = 0; i < ch->NS; i++) b += 2 * ink2cc_ring_bytes(ch->kv8, ch->kvh, L_KV(c, i), kv_ring_rows(c, i, m->max_t), L_HD(c, i));
    return b;
}
static void ink2cc_conv_free(Ink2CuChain *ch, Ink2ccConv *v) {
    for (int i = 0; i < ch->NS; i++) { if (v->kc) cc_free(v->kc[i]); if (v->vc) cc_free(v->vc[i]); }
    cc_free(v->rings);
    free(v->kc); free(v->vc); free(v->cap); free(v->dlo); free(v->dhi);
    memset(v, 0, sizeof *v); v->slot = -1;
}
static void ink2cc_conv_save(Ink2CuChain *ch) {
    if (!ch->conv || ch->conv_cur < 0) return;
    Ink2ccConv *v = &ch->conv[ch->conv_cur];
    v->kc = ch->kc; v->vc = ch->vc; v->rings = ch->rings; v->cap = ch->cap; v->dlo = ch->dlo; v->dhi = ch->dhi;
    v->cs_where = ch->cs_where; v->host_zero = ch->host_zero;
}
static void ink2cc_conv_load(Ink2CuChain *ch, Model *m, int k) {
    Ink2ccConv *v = &ch->conv[k];
    ch->kc = v->kc; ch->vc = v->vc; ch->rings = v->rings; ch->cap = v->cap; ch->dlo = v->dlo; ch->dhi = v->dhi;
    ch->cs_where = v->cs_where; ch->host_zero = v->host_zero;
    ch->max_t = m->max_t; ch->hostK = m->K;   /* the mirrors are this conversation's: ink2cc_mirror keeps them */
    ch->conv_cur = k;
}
static int ink2cc_pool_ok(const Ink2CuChain *ch) { return ch && ch->ok && !ch->failed && g_ink_mux_slots > 1; }
static int ink2cc_conv_new(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; const int NS = ch->NS;
    if (ch->conv_full || ch->nconv >= g_ink_mux_slots) return -1;
    const size_t need = ink2cc_conv_bytes(ch, m);
    size_t fr = 0, tot = 0;
    coli_cuda_mem_info(g_ink_cuda_dev, &fr, &tot);
    Ink2ccConv v = {.slot = -1, .cs_where = INK2CC_HOST};
    int ok = need + ((size_t)512 << 20) <= fr;
    if (ok) {
        v.kc = calloc((size_t)NS, sizeof *v.kc); v.vc = calloc((size_t)NS, sizeof *v.vc);
        v.cap = calloc((size_t)NS, sizeof(int)); v.dlo = calloc((size_t)NS, sizeof(int)); v.dhi = calloc((size_t)NS, sizeof(int));
        ok = v.kc && v.vc && v.cap && v.dlo && v.dhi && (v.rings = cc_buf((ch->csd_n ? ch->csd_n : 1) * sizeof(float), CC_DEV));
    }
    for (int i = 0; i < NS && ok; i++) {
        const int cap = kv_ring_rows(c, i, m->max_t), hd = L_HD(c, i), KV = L_KV(c, i);
        v.cap[i] = cap;
        ok = (v.kc[i] = cc_buf(ink2cc_ring_bytes(ch->kv8, ch->kvh, KV, cap, hd), CC_DEV)) &&
             (v.vc[i] = cc_buf(ink2cc_ring_bytes(ch->kv8, ch->kvh, KV, cap, hd), CC_DEV));
    }
    if (ok) { ch->conv[ch->nconv] = v; return ch->nconv++; }
    ink2cc_conv_free(ch, &v);
    ch->conv_full = 1;
    fprintf(stderr, "[CUDA] inkling2 chain: the state of %d conversation%s stays on the card (one more takes %.2f GiB, %.2f GiB "
                    "are free); the others wait for a place\n", ch->nconv, ch->nconv == 1 ? "" : "s", need / 1073741824.0, fr / 1073741824.0);
    return -1;
}
/* a place's convolution states into its conversation's host arrays (the Model's while it holds it) */
static int ink2cc_conv_down(Ink2CuChain *ch, Model *m, Ink2ccConv *v) {
    if (v->slot < 0 || v->cs_where != INK2CC_DEV || !ch->csd_n) return 1;
    Cfg *c = &m->c;
    float ***cs = v->slot == g_ink_mux_cur ? m->cs : g_ink_mux_seq[v->slot].cs;
    if (!cc_begin() || !cc_copy(ch->csd, 0, v->rings, 0, ch->csd_n) || !cc_submit(1)) return 0;
    const float *csd = (const float *)cc_ptr(ch->csd);
    for (int i = 0; i < ch->NS; i++) for (int b = 0; b < 4; b++)
        memcpy(cs[b][i], csd + ch->o_csd[(size_t)b * ch->NS + i], (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    v->cs_where = INK2CC_BOTH;
    return 1;
}
/* the rows of slot's conversation its new place must take from the host: a ring every row, else those it holds */
static void ink2cc_conv_rows(Ink2CuChain *ch, Model *m, Ink2ccConv *v, int slot) {
    const int held = slot == g_ink_mux_cur, len = held ? m->kv_len : g_ink_mux_seq[slot].kv_len;
    for (int i = 0; i < ch->NS; i++) { v->dlo[i] = 0; v->dhi[i] = v->cap[i] < m->max_t ? m->max_t : len; }
}
static int ink2cc_conv_get(Ink2CuChain *ch, Model *m, int slot, int evict) {
    for (int k = 0; k < ch->nconv; k++) if (ch->conv[k].slot == slot) return k;
    int k = -1;
    for (int j = 0; j < ch->nconv && k < 0; j++) if (ch->conv[j].slot < 0) k = j;
    if (k < 0) k = ink2cc_conv_new(ch, m);
    if (k < 0 && evict) {
        for (int j = 0; j < ch->nconv; j++) {
            const int s = ch->conv[j].slot;
            if (g_ink_mux_busy && s >= 0 && s < g_ink_mux_slots && g_ink_mux_busy[s]) continue;
            if (ch->conv[j].used != ch->conv_clock && (k < 0 || ch->conv[j].used < ch->conv[k].used)) k = j;
        }
        if (k < 0) return -1;
        if (k == ch->conv_cur) ink2cc_conv_save(ch);
        if (!ink2cc_conv_down(ch, m, &ch->conv[k])) return -1;
        ch->conv_handed++;
    }
    if (k < 0) return -1;
    Ink2ccConv *v = &ch->conv[k];
    v->slot = slot; v->cs_where = INK2CC_HOST; v->host_zero = 0;
    ink2cc_conv_rows(ch, m, v, slot);
    return k;
}
static int ink2cc_mux_room(Model *m, int slot) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!g_cu_chain || !ch || !ch->conv || !ink2cc_pool_ok(ch)) return 1;
    for (int k = 0; k < ch->nconv; k++) {
        const int s = ch->conv[k].slot;
        if (s == slot || s < 0 || s >= g_ink_mux_slots || !g_ink_mux_busy || !g_ink_mux_busy[s]) return 1;
    }
    return ink2cc_conv_new(ch, m) >= 0;
}
/* serve_mux's start: the chain (set up now) and its own arrays the held conversation's place */
static void ink2cc_mux_init(Model *m) {
    if (!g_cu_chain) return;
    Ink2CuChain *ch = ink2cc_setup(m);
    if (!ch || !ink2cc_pool_ok(ch) || ch->conv || !ink2cc_mirror(ch, m)) {
        if (g_cu_chain) { g_cu_chain = 0; fprintf(stderr, "[CUDA] inkling2: KV_SLOTS=%d: the dense chain did not take places; it is off\n", g_ink_mux_slots); }
        return;
    }
    if (!(ch->conv = calloc((size_t)g_ink_mux_slots, sizeof *ch->conv))) { g_cu_chain = 0; return; }
    for (int k = 0; k < g_ink_mux_slots; k++) ch->conv[k].slot = -1;
    ch->nconv = 1; ch->conv_cur = 0;
    ink2cc_conv_save(ch);
    ch->conv[0].slot = g_ink_mux_cur;
    ch->conv[0].used = ++ch->conv_clock;
    fprintf(stderr, "[CUDA] inkling2 chain: KV_SLOTS=%d: each conversation's state on the card while there is room (%.2f GiB a "
                    "conversation at %d positions), its decode rows with the others' in one step\n",
            g_ink_mux_slots, ink2cc_conv_bytes(ch, m) / 1073741824.0, m->max_t);
}
/* Return each resident's own state before abandoning the pool. A storage refusal did not
 * change the rings: copy them home. A failed frame may have written part of its next token;
 * rebuild the participating conversations from their last committed positions instead. */
static void ink2cc_mux_stop(Model *m, int active_rows, int pos_base) {
    Ink2CuChain *ch = ink2cc_of(m);
    ink2cc_conv_save(ch);
    g_cu_chain = 0; ch->failed = 1;   /* ink_seq_swap must now exchange host arrays alone */
    for (int k = 0; k < ch->nconv; k++) {
        Ink2ccConv *v = &ch->conv[k];
        if (v->slot < 0) continue;
        const int held = v->slot == g_ink_mux_cur;
        int upto = held && active_rows && !ch->mx_rows ? pos_base : -1;
        for (int s = 0; ch->mx_rows && s < active_rows; s++)
            if (ch->mx_conv[s] == v) upto = ch->mx_rows[s].pos;
        if (upto < 0 && (v->cs_where != INK2CC_DEV || (!cc_lost() && ink2cc_conv_down(ch, m, v)))) continue;
        if (!held) ink_seq_swap(m, &g_ink_mux_seq[v->slot]);
        ink2cc_recover(m, upto >= 0 ? upto : m->kv_len);
        if (!held) ink_seq_swap(m, &g_ink_mux_seq[v->slot]);
    }
    /* The loaded place aliases ch's own arrays, which ink2cc_free_own handles. */
    for (int k = 0; k < ch->nconv; k++) if (k != ch->conv_cur) ink2cc_conv_free(ch, &ch->conv[k]);
    free(ch->conv); ch->conv = NULL; ch->nconv = 0; ch->conv_cur = -1;
    ch->cs_where = INK2CC_HOST;
}
static void ink2cc_mux_enter(Model *m, int slot) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!g_cu_chain || !ch || !ch->conv || !ink2cc_pool_ok(ch)) return;
    ink2cc_conv_save(ch);
    if (slot < 0) return;
    ch->conv_clock++;
    int k = ink2cc_conv_get(ch, m, slot, 1);
    if (k >= 0) { ink2cc_conv_load(ch, m, k); ch->conv[k].used = ch->conv_clock; return; }
    /* Admission found room, but an allocation or a handover failed. Never reuse the previous
     * occupant's live rings for this slot. */
    ink2cc_mux_stop(m, 0, 0);
}
static void ink2cc_mux_host(Model *m, const InkRow *rows, int S, int after) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!g_cu_chain || !ch || !ch->conv || ch->failed) return;
    ink2cc_conv_save(ch);
    for (int s = 0; s < S; s++) {
        const int slot = (int)(rows[s].seq - g_ink_mux_seq);
        for (int k = 0; k < ch->nconv; k++) {
            Ink2ccConv *v = &ch->conv[k];
            if (v->slot != slot) continue;
            if (!after) { if (!ink2cc_conv_down(ch, m, v)) { ink2cc_mux_stop(m, 0, 0); return; } }
            else {   /* the host's step wrote row pos: up again before the place's next */
                v->cs_where = INK2CC_HOST; v->host_zero = 0;
                for (int i = 0; i < ch->NS; i++) {
                    const int pos = rows[s].pos;
                    if (v->dlo[i] >= v->dhi[i]) { v->dlo[i] = pos; v->dhi[i] = pos + 1; continue; }
                    if (pos < v->dlo[i]) v->dlo[i] = pos;
                    if (pos + 1 > v->dhi[i]) v->dhi[i] = pos + 1;
                }
            }
        }
    }
    ch->mux_host_steps += after != 0;
    if (ch->conv_cur >= 0) ink2cc_conv_load(ch, m, ch->conv_cur);
}
/* a multiplexed step's places before its frame: convolution states the host holds, K/V rows the host wrote */
static int ink2cc_mux_push(Ink2CuChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int ok = 1;
    for (int s = 0; s < n && ok; s++) {
        Ink2ccConv *v = ch->mx_conv[s];
        const InkSeq *q = ch->mx_rows[s].seq;
        if (v->cs_where == INK2CC_HOST) {
            if (v->host_zero) ok = !ch->csd_n || cc_zero(v->rings, 0, ch->csd_n);
            else for (int i = 0; i < ch->NS && ok; i++) for (int b = 0; b < 4 && ok; b++) {
                const size_t nc = (size_t)ink_cs_cells(c, b, i);
                if (nc) ok = cc_write(v->rings, ch->o_csd[(size_t)b * ch->NS + i], q->cs[b][i], nc * sizeof(float));
            }
            v->cs_where = INK2CC_BOTH;
        }
        for (int i = 0; i < ch->NS && ok; i++) {
            if (v->dlo[i] >= v->dhi[i]) continue;
            const int cap = v->cap[i], hd = L_HD(c, i), KV = L_KV(c, i);
            const int t0 = v->dhi[i] - cap > v->dlo[i] ? v->dhi[i] - cap : v->dlo[i];
            for (int t = t0; t < v->dhi[i] && ok; ) {
                const int row = t % cap, run = v->dhi[i] - t < cap - row ? v->dhi[i] - t : cap - row;
                for (int h = 0; h < KV && ok; h++) {
                    const size_t off = ((size_t)h * cap + row) * hd;
                    if (ch->kv8) {   /* as ink2cc_push_state's: the device writer's rows */
                        uint8_t *hk = malloc((size_t)run * 144 * 2), *hv = hk ? hk + (size_t)run * 144 : NULL;
                        ok = hk != NULL;
                        for (int r = 0; ok && r < run; r++) {
                            ink2cc_kv8_pack(hk + (size_t)r * 144, q->K[i] + off + (size_t)r * hd);
                            ink2cc_kv8_pack(hv + (size_t)r * 144, q->V[i] + off + (size_t)r * hd);
                        }
                        ok = ok && cc_write(v->kc[i], ((size_t)h * cap + row) * 36, hk, (size_t)run * 144) &&
                             cc_write(v->vc[i], ((size_t)h * cap + row) * 36, hv, (size_t)run * 144);
                        free(hk);
                    } else if (ch->kvh) {
                        uint16_t *hk = malloc((size_t)run * hd * 2 * sizeof(uint16_t)), *hv = hk ? hk + (size_t)run * hd : NULL;
                        ok = hk != NULL;
                        if (ok) {
                            kv16_pack(hk, q->K[i] + off, (int64_t)run * hd); kv16_pack(hv, q->V[i] + off, (int64_t)run * hd);
                            ok = cc_write(v->kc[i], off / 2, hk, (size_t)run * hd * 2) && cc_write(v->vc[i], off / 2, hv, (size_t)run * hd * 2);
                        }
                        free(hk);
                    } else
                        ok = cc_write(v->kc[i], off, q->K[i] + off, (size_t)run * hd * sizeof(float)) &&
                             cc_write(v->vc[i], off, q->V[i] + off, (size_t)run * hd * sizeof(float));
                }
                t += run;
            }
            v->dlo[i] = v->dhi[i] = 0;
        }
    }
    return ok;
}
static int ink2cc_forward(Model *m, float *xh, const int *ids, int S, int pos_base, int want_x, float *logit);
/* One decode step of several conversations on the CUDA chain: row s the token ids[s] at rows[s].pos of rows[s].seq,
 * every conversation parked (ink_mux_bind(m, -1)); S rows of logits (softcapped) into logit. 0: not taken. */
static int ink2cc_mux_step(Model *m, const InkRow *rows, const int *ids, int S, float *logit) {
    Ink2CuChain *ch = ink2cc_of(m);
    Cfg *c = &m->c; const int D = c->hidden;
    if (g_cu_chain != 1 || !ch || !ch->conv || !ink2cc_pool_ok(ch) || S < 1 || S > CC_MOE_FRAME_ROWS) return 0;
    if (!cc_reserve(&ch->fin, (size_t)S * D * 4, CC_DEV) || !cc_reserve(&ch->outd, (size_t)S * c->unpad_vocab * 4, CC_DOWN)) return 0;
    Ink2ccConv **e = malloc((size_t)S * sizeof *e);
    float *x = falloc((int64_t)S * D);
    if (!e || !x) { free(e); free(x); return 0; }
    ink2cc_conv_save(ch);
    ch->conv_clock++;
    int ok = 1;
    for (int s = 0; s < S && ok; s++) {
        int k = ink2cc_conv_get(ch, m, (int)(rows[s].seq - g_ink_mux_seq), 1);
        if ((ok = k >= 0)) { ch->conv[k].used = ch->conv_clock; e[s] = &ch->conv[k]; }
    }
    /* the rows ops' tables, filled before the frame (the device reads them when it runs) */
    ch->mx_rows_ops = 0;
    if (ok && cc_ink2_rows_ready() && cc_reserve(&ch->mx_rtab, INK2CC_MXR * 8, CC_UP) &&
        cc_reserve(&ch->mx_ktab, (size_t)ch->NS * INK2CC_MXR * 8, CC_UP) && cc_reserve(&ch->mx_vtab, (size_t)ch->NS * INK2CC_MXR * 8, CC_UP) &&
        cc_reserve(&ch->mx_pos, INK2CC_MXR * 4, CC_UP)) {
        unsigned long long *rt = (unsigned long long *)cc_ptr(ch->mx_rtab), *kt = (unsigned long long *)cc_ptr(ch->mx_ktab),
                           *vt = (unsigned long long *)cc_ptr(ch->mx_vtab);
        int *ps = (int *)cc_ptr(ch->mx_pos), top = 0, okt = 1;
        for (int s = 0; s < S && okt; s++) {
            rt[s] = (unsigned long long)(uintptr_t)cc_dev_addr(e[s]->rings);
            ps[s] = rows[s].pos;
            if (rows[s].pos > top) top = rows[s].pos;
            for (int v = 0; v < ch->NS; v++) {
                kt[(size_t)v * INK2CC_MXR + s] = (unsigned long long)(uintptr_t)cc_dev_addr(e[s]->kc[v]);
                vt[(size_t)v * INK2CC_MXR + s] = (unsigned long long)(uintptr_t)cc_dev_addr(e[s]->vc[v]);
                okt = okt && kt[(size_t)v * INK2CC_MXR + s] && vt[(size_t)v * INK2CC_MXR + s];
            }
            okt = okt && rt[s];
        }
        /* the split's tiles: a global layer's up to the farthest row (in powers of two, so a graph keeps), a sliding
         * layer's its window's; their partials' room reserved here, not in the frame */
        int need = (top + 1 + 127) / 128, ng = 1;
        if (need > 1) { ng = 4; while (ng < need) ng <<= 1; }
        const int nl = c->window > 0 ? (c->window + 127) / 128 : 1, nm0 = ng > nl ? ng : nl, nm = nm0 >= 2 && nm0 < 32 ? 32 : nm0;   /* 32: the
            * split-K parts of ccg_relattn_gqa_k */
        int hd_max = 0;
        for (int li = 0; li < c->n_layers; li++) if (L_HD(c, li) > hd_max) hd_max = L_HD(c, li);
        int split = nm >= 2 && cc_reserve(&ch->rel_part, (size_t)S * ch->hmax * nm * (hd_max + 2) * sizeof(float), CC_DEV);
        ch->mx_nc_glob = split ? ng : 1; ch->mx_nc_loc = split ? nl : 1;   /* no room for the partials: a block a (head, row) */
        ch->mx_rows_ops = okt;
    }
    for (int s = 0; s < S && ok; s++) {   /* each row's token, embedded as ink_step_rows does */
        wt_row_f32(m->embed, (int64_t)ids[s] * D, x + (int64_t)s * D, D);
        if (m->embed_norm) rmsnorm_row(x + (int64_t)s * D, x + (int64_t)s * D, m->embed_norm, D, c->eps);
    }
    int n = 0, failed_before = ch->failed;
    if (ok) {
        ch->mx_rows = rows; ch->mx_conv = e;
        n = ink2cc_forward(m, x, NULL, S, 0, 0, logit);
        ch->mx_rows = NULL; ch->mx_conv = NULL;
    }
    free(x); free(e);
    if (ch->failed && !failed_before) return 0;
    if (ch->conv_cur >= 0) ink2cc_conv_load(ch, m, ch->conv_cur);
    if (n) {
        ch->mux_steps++; ch->mux_rows += (unsigned long long)S;
        for (int s = 0; s < S; s++) {
            rows[s].seq->kv_len = rows[s].pos + 1;
            kv_prefix_record(&rows[s].seq->kvp, ids + s, rows[s].pos, 1);
        }
    }
    return n;
}
static void ink2cc_mux_report(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->conv) return;
    fprintf(stderr, "[CUDA] inkling2 chain: KV_SLOTS=%d: %llu decode steps of several conversations on the card (%llu rows, %.2f "
                    "a step), %llu on the CPU's path; %d conversation%s state on the card, %llu handed over\n",
            g_ink_mux_slots, ch->mux_steps, ch->mux_rows, ch->mux_steps ? (double)ch->mux_rows / (double)ch->mux_steps : 0.0,
            ch->mux_host_steps, ch->nconv, ch->nconv == 1 ? "'s" : "s'", ch->conv_handed);
    if (ch->mux_steps)
        fprintf(stderr, "[CUDA] inkling2 chain: KV_SLOTS=%d: the steps' whole forward %llu replayed from a CUDA graph, %llu captured, "
                        "%llu eager (a graph's buffers moved)%s\n", g_ink_mux_slots, ch->mx_g_launch, ch->mx_g_capture, ch->mx_g_eager,
                ch->mx_rows_ops ? "" : "; the rows ops missing: a row a call, no graph");
}

/* Every layer for S rows from host rows xh, the last row's logits (softcapped) into `logit`;
 * xh gets the rows the final norm reads (the output mix applied) when want_x. 0 = not taken:
 * xh is as it was and the caller runs the step on the CPU (after ink2cc_recover when the device
 * was lost). 1 = taken. */
static int ink2cc_forward(Model *m, float *xh, const int *ids, int S, int pos_base, int want_x, float *logit) {
    if (!g_cu_chain) return 0;
    Ink2CuChain *ch0 = ink2cc_of(m);
    if (ch0 ? ch0->legacy : ink2cc_legacy_math())
        return ink2cc_forward_single(m, xh, ids, S, pos_base, want_x, logit);
    if (g_cu_chain == 2 && S <= 2) { ink2cc_sync_cs(m); return 0; }   /* prompts only: decode on the CPU */
    const InkRow *mx = ch0 && ch0->ok ? ch0->mx_rows : NULL;   /* a multiplexed step (ink2cc_mux_step): each row its place */
    if (m->mux_rows && !mx) { ink2cc_sync_cs(m); return 0; }
    Ink2CuChain *ch = mx ? ch0 : ink2cc_setup(m);
    if (!ch || ch->failed) { ink2cc_sync_cs(m); return 0; }
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, blkn = c->res_block > 0 ? c->res_block : 1;
    int mirror_ok = mx || ink2cc_mirror(ch, m);
    if (mirror_ok) ink2cc_chunk_pick();
    int CH = mirror_ok ? ink2cc_chunk_rows() : 1, rows = S < CH ? S : CH;
    if (!mirror_ok || (!mx && pos_base + S > m->max_t) || !ink2cc_scratch(ch, m, rows) ||
        (want_x && !cc_reserve(&ch->xd, (size_t)rows * D * sizeof(float), CC_DOWN))) {
        fprintf(stderr, "[CUDA] inkling2 chain: device memory for %d rows refused; per-matrix path\n", rows);
        if (ch->conv) ink2cc_mux_stop(m, 0, 0); else ink2cc_sync_cs(m);
        ink2cc_free_own(m, ch);
        ch->failed = 1;
        return 0;
    }
    float *xfin = want_x ? malloc((size_t)S * D * sizeof(float)) : NULL;
    if (want_x && !xfin) return 0;
    int *dq = ch->dq, ndq = 0;   /* allocated once per chain (two entries per state layer) */
    const int defer = ch->dm_defer && ch->dm_ids_dev && m->ink2_serve_decode && S == 1 && !want_x;
    if (ch->dm_pending && (!defer || ch->dm_epoch != cut_epoch())) ink2cc_flush_books(m);
    for (int c0 = 0; c0 < S; c0 += rows) {
        if (coli_prompt_break()) { ink2cc_kvw_join(ch); free(xfin); return 0; }
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0, R = ch->rows;
        if (ch->shared_tiles && (mx || want_x || ch->dm_epoch != cut_epoch()))
            ink2cc_release_shared_tiles(ch, m);
        int dmoe = ink2cc_dmoe(ch, m, n);   /* the table read (and uploaded) before the frame begins */
        if (!dmoe) ink2cc_release_shared_tiles(ch, m);
        if (ch->failed) goto lost;
        const int grouped = ch->shared_tiles && n > CC_MOE_FRAME_ROWS;
        /* a decode row whose sampler takes candidates (Model.cand_req): the head's top 128 on the card (ink2cc_head) */
        ch->cand_now = m->cand_req && !mx && S == 1 && c0 + n == S && ink2cc_cap_dev(m) && cc_ink2_topk_ok() && ch->lgv_d &&
                       ch->tk_scr && ch->tk_out;
        if (!cc_begin()) goto lost;
        if (ids) {
            if (!ink2cc_embed_chunk(ch, m, ids + c0, n)) goto lost;
        } else if (!cc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float))) goto lost;
        if (!(mx ? ink2cc_mux_push(ch, m, n) : ink2cc_push_state(ch, m))) goto lost;
        if (ch->cand_now && !ch->tk_zeroed) {
            if (!cc_zero(ch->tk_scr, 0, 8192 + 4)) goto lost;
            ch->tk_zeroed = 1;
        }
        ndq = 0;
        {   /* attention's tau: the global layers' log-length scale, then 1 for the sliding ones */
            float tau[2 * 512];
            float *tp = n <= 512 ? tau : malloc((size_t)2 * R * sizeof(float));
            if (!tp) goto lost;
            for (int s = 0; s < n; s++) {
                float t = 1.f;
                if (c->log_floor > 0) { double en = (double)((mx ? mx[s].pos : pb + s) + 1) / c->log_floor; if (en > 1.0) t = 1.f + c->log_alpha * (float)log(en); }
                tp[s] = t;
            }
            for (int s = 0; s < n; s++) tp[n + s] = 1.f;
            int wok = cc_write(ch->ts, 0, tp, (size_t)n * sizeof(float)) && cc_write(ch->ts, (size_t)R, tp + n, (size_t)n * sizeof(float));
            if (tp != tau) free(tp);
            if (!wok) goto lost;
        }
        int ok = 1, pending = 0, B = 0, pi = 0, pv = 0, preB = 0, nprev = 0, prev_dev = 0;
        /* the steps in the CPU's order: the layers before the loop, its passes, the layers after */
        const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L;
        const int steps = L + (lp ? (c->loop_p - 1) * (le - ls) : 0);
        const int gr_on = !mx && ch->g_on && n <= CC_MOE_FRAME_ROWS;   /* a multiplexed step's buffers differ row by row: no graph */
        const unsigned long long g_fp = gr_on ? ink2g_fp(ch) : 0;
        int last = c0 + n == S;
        /* a multiplexed step's whole forward in a graph too: its kernels read the places through the tables */
        const int gr_mx = mx && ch->mx_rows_ops && ch->g_on && n <= CC_MOE_FRAME_ROWS && last;
        int all_dl = dmoe && !want_x && (mx ? gr_mx : gr_on && cc_ink2_pb_ready()) && ch->gr_full != NULL;
        if (all_dl) {
            for (int li = 0; li < L && all_dl; li++) if (!ch->dm_on[li]) all_dl = 0;
            for (int vi = 0; vi < ch->NS && all_dl; vi++) if (n > ch->cap[vi]) all_dl = 0;
        }
        if (all_dl) {
            /* Compute bucketed split-K tile count nc_glob so the graph stays valid across long runs without re-capturing.
             * Every tile of the positions: a split block takes one tile, so a count capped below them (64, 8192
             * positions) left a global layer's later positions out of a decode step's attention. No room for the
             * partials: nc_glob 1, a block a (head, row) over every tile. */
            int nc_need = (pb + n + 127) / 128, nc_glob = 1;
            if (nc_need > 1) { nc_glob = 4; while (nc_glob < nc_need) nc_glob <<= 1; }
            int nc_loc = c->window > 0 ? (c->window + 127) / 128 : 1;   /* a sliding layer's tiles, as ink2cc_attn_dyn_pb takes them */
            int nc_max = nc_glob > nc_loc ? nc_glob : nc_loc;
            if (nc_max >= 2 && nc_max < 32) nc_max = 32;   /* ccg_relattn_gqa_k's split-K parts (cc_relattn_gqa_nsp) */
            if (nc_max >= 2) {
                int hd_max = 0;
                for (int li = 0; li < L; li++) if (L_HD(c, li) > hd_max) hd_max = L_HD(c, li);
                size_t pbytes = (size_t)CC_MOE_FRAME_ROWS * (size_t)ch->hmax * (size_t)nc_max * (size_t)(hd_max + 2) * sizeof(float);
                if (!cc_reserve(&ch->rel_part, pbytes, CC_DEV)) nc_glob = 1;
            }
            if (mx) ok = ink2cc_full_run(ch, m, n, last, ch->mx_nc_glob, ink2g_fp_mx(ch), 1);
            else {
                const unsigned long long g_fp_full = ink2g_fp(ch);
                ok = cc_write(ch->pb_dev, 0, &pb, sizeof(int)) && ink2cc_full_run(ch, m, n, last, nc_glob, g_fp_full, 0);
            }
            if (ok) {
                for (int st = 0; st < steps; st++) {
                    int i, v;
                    if (st < le) i = v = st;
                    else if (st < le + (c->loop_p - 1) * (le - ls)) {
                        int pass = 1 + (st - le) / (le - ls); i = ls + (st - le) % (le - ls); v = ink_sl(c, pass, i);
                    } else i = v = st - (lp ? (c->loop_p - 1) * (le - ls) : 0);
                    dq[2 * ndq] = i; dq[2 * ndq + 1] = v; ndq++;
                }
            }
        } else {
            for (int st = 0; st < steps && ok; st++) {
                int i, v, pass = 0;
                if (st < le) i = v = st;
                else if (st < le + (c->loop_p - 1) * (le - ls)) {
                    pass = 1 + (st - le) / (le - ls); i = ls + (st - le) % (le - ls); v = ink_sl(c, pass, i);
                } else i = v = st - (lp ? (c->loop_p - 1) * (le - ls) : 0);
                Layer *l = &m->L[i];
                const int dl = dmoe && ch->dm_on[i];   /* its experts here, no wait */
                if (lp && i == ls) {
                    if (pass == 0) preB = B;
                    else { nprev = B - preB - 1; B = preB; }
                }
                if (dl) ink2cc_kvw_wait(ch, v);   /* its kvl region: the last chunk's rows out first */
                ok = ink2cc_seg(ch, m, st, 0, gr_on, g_fp, i, v, pass, n, pending, pi, pv, prev_dev, dl, B, preB, nprev, lp, ls) &&
                     ink2cc_attn_dyn(ch, m, i, v, n, pb);
                if (ok && grouped && pending) ink2cc_grouped_kv(ch, m, pv, n, pb);
                ok = ok && ink2cc_seg(ch, m, st, 1, gr_on, g_fp, i, v, pass, n, pending, pi, pv, prev_dev, dl, B, preB, nprev, lp, ls);
                if (ok && i % blkn == 0) B++;
                if (dl) {
                    if (ok) { dq[2 * ndq] = i; dq[2 * ndq + 1] = v; ndq++; }
                    pending = 1; pi = i; pv = v; prev_dev = 1;
                    continue;
                }
                double t0 = now_s();
                ok = ok && ink2cc_read_ids(ch, m, ndq, n) && cc_submit(0);
                if (ok) cut_stream_prefetch(i, n);
                ok = ok && cc_finish();
                m->t_attn += now_s() - t0;
                if (!ok) break;
                ink2cc_dmoe_kv(ch, m, dq, ndq, n, pb);
                for (int k = 0; k < ndq; k++) ink2cc_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb);
                ndq = 0;
                if (mx) ink2cc_kv_down_mx(ch, m, v, n, (const float *)cc_ptr(ch->kvd), (size_t)ch->rows * ch->kvo_max);
                else ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvd), (size_t)ch->rows * ch->kvo_max);
                double t1 = now_s();
                moe_ex(m, l, i, (float *)cc_ptr(ch->h2d), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), NULL);
                memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * D * sizeof(float));
                ch->host_ms += (now_s() - t1) * 1e3;
                /* the host's step ran the tier: where its residents moved, the layers after this one take
                 * the host's step too for the rest of this frame (the table is read again before the next) */
                if (dmoe && ch->dm_epoch != cut_epoch()) dmoe = 0;
                ok = cc_begin();
                pending = 1; pi = i; pv = v; prev_dev = 0;
            }
            if (ok && pending) ok = ink2cc_join(ch, m, pi, pv, n, prev_dev ? ch->dm_y : ch->routed);
            /* the output's mix of the block states and the last stream: the rows the final norm reads */
            ok = ok && ink2cc_mix(ch, ch->x, B, ch->o_outq, ch->hq, n, D);
            if (ok && want_x) ok = cc_copy(ch->xd, 0, ch->hq, 0, (size_t)n * D);
            if (ok && last && mx) {   /* every row's logits: each is the next token of its own conversation */
                CcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, n * D, c->mup};
                CcNorm fp = {n, D, 1, 0, D, D, 0, D, D, (int)ch->o_final, 0, 0, c->eps, 1.f};
                ok = cc_norm(ch->hq, ch->prm, ch->fin, &fp) && cc_sconv(ch->fin, NULL, NULL, &dv) &&
                     ink2cc_head(ch, m, n);
            } else if (ok && last) {
                CcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, D, c->mup};
                CcNorm fp = {1, D, 1, (n - 1) * D, D, D, 0, D, D, (int)ch->o_final, 0, 0, c->eps, 1.f};
                ok = cc_norm(ch->hq, ch->prm, ch->fin, &fp) && cc_sconv(ch->fin, NULL, NULL, &dv) &&
                     ink2cc_head(ch, m, 1);
            }
        }
        double t0 = now_s();
        if (ok && grouped && ndq) ink2cc_grouped_kv(ch, m, dq[2 * ndq - 1], n, pb);
        /* Grouped dispatch already accounted for every expert from its histogram.
         * Check that every visit ran, without reading stale decode ids. */
        ok = ok && (grouped ? ndq == steps : ink2cc_read_ids(ch, m, ndq, n)) && cc_submit(1);
        m->t_attn += now_s() - t0;
        if (!ok) goto lost;
        if (!grouped && (last || n <= CC_MOE_FRAME_ROWS || !ink2cc_kvw_start(ch, m, dq, ndq, n, pb)))
            ink2cc_dmoe_kv(ch, m, dq, ndq, n, pb);
        if (defer && ndq == steps) {
            memcpy(dq + (size_t)2 * ch->NS, dq, (size_t)2 * ndq * sizeof(*dq));
            ch->dm_pending = ndq;
        } else if (!grouped) {
            for (int k = 0; k < ndq; k++) ink2cc_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb);
        }
        ndq = 0;
        /* Lazy sync: keep convolution rings on device until host actually reads m->cs (ink2cc_sync_cs). */
        if (mx) for (int s = 0; s < n; s++) { ch->mx_conv[s]->cs_where = INK2CC_DEV; ch->mx_conv[s]->host_zero = 0; }
        else { ch->cs_where = INK2CC_DEV; ch->host_zero = 0; }
        if (want_x) memcpy(xfin + (size_t)c0 * D, cc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        if (last && ch->cand_now) {   /* the candidates; past ink2_topk's room every logit, as below */
            const int *o = (const int *)cc_ptr(ch->tk_out);
            if (!o[1] && o[0] > 0) {
                m->cand_n = o[0] < 128 ? o[0] : 128;
                for (int k = 0; k < m->cand_n; k++) { memcpy(&m->cand_v[k], &o[2 + 2 * k], 4); m->cand_i[k] = o[3 + 2 * k]; }
            } else {
                if (!cc_begin() || !cc_copy(ch->outd, 0, ch->lgv_d, 0, (size_t)c->unpad_vocab) || !cc_submit(1)) goto lost;
                memcpy(logit, cc_ptr(ch->outd), (size_t)c->unpad_vocab * sizeof(float));
            }
        } else if (last) {
            const int nl = mx ? n : 1;
            memcpy(logit, cc_ptr(ch->outd), (size_t)nl * c->unpad_vocab * sizeof(float));
            if (!ink2cc_cap_dev(m)) ink2_head_post(c, logit, (int64_t)nl * c->unpad_vocab);
        }
    }
    ink2cc_kvw_join(ch);
    if (want_x) { memcpy(xh, xfin, (size_t)S * D * sizeof(float)); free(xfin); }
    ch->forwards++;
    return 1;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    if (!cc_lost()) cc_finish();
    ink2cc_kvw_join(ch);
    free(xfin);
    if (ch->conv) {   /* includes a bound slot running its prompt */
        fprintf(stderr, "[CUDA] inkling2 chain: a slot frame failed; the CPU runs from here on\n");
        ink2cc_mux_stop(m, S, pos_base);
        return 0;
    }
    ink2cc_recover(m, pos_base);
    return 0;
}

static void ink2cc_report(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->ok || !ch->forwards) return;
    CcStats st; cc_stats(&st);
    fprintf(stderr, "[CUDA] inkling2 chain: %llu forwards, %llu frames (%llu ops, %llu matmuls), "
                    "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %llu layer steps' experts in the frame, "
                    "%.1f MiB on the device\n",
            ch->forwards, st.frames, st.ops, st.matmuls, st.wait_ms, ch->host_ms, ch->dm_layers, st.dev_bytes / 1048576.0);
    if (ch->graph_ops || ch->graph_declines)
        fprintf(stderr, "[CUDA] inkling2 decode graph: %llu captures, %llu replays, %llu declines\n",
                ch->graph_captures, ch->graph_replays, ch->graph_declines);
    if (ch->g_full_capture || ch->g_full_launch || ch->g_capture || ch->g_launch)
        fprintf(stderr, "[CUDA] inkling2 chain: INK2_CC_GRAPH: full %llu captured, %llu replayed | seg %llu captured, %llu replayed, %llu eager\n",
                ch->g_full_capture, ch->g_full_launch, ch->g_capture, ch->g_launch, ch->g_eager);
}

/* the chain asked for at the tier's start (g_ink2cc_want): COLI_CUDA_CHAIN 1 or 2; unset, Inkling-2-Mini's
 * loop where the backend has its ops (its experts in the frame, cc_ink2_caps); 0 never */
static int ink2cc_wanted(const Cfg *c) {
    const char *e = getenv("COLI_CUDA_CHAIN");
    if (e && *e) return *e == '1' || *e == '2';
    return c->loop_p > 1 && cc_available() && (cc_ink2_caps() & (CC_INK2_MOE | CC_INK2_LOOPGATE)) == (CC_INK2_MOE | CC_INK2_LOOPGATE);
}
/* COLI_CUDA_CHAIN for Inkling-2, after the CUDA tier (ink_cu_tier_start): 1 on, 2 prompts only
 * (g_ink2cc_want: asked for, and the tier left its memory). */
static void ink2cc_start(Model *m) {
    g_cu_chain = 0;
    if (!m->c.v2 || !g_cuda || !g_ink2cc_want) return;
    const char *e = getenv("COLI_CUDA_CHAIN");
    /* KV_SLOTS > 1: a place a conversation on the card (ink2cc_conv_*, serve_mux's ink2cc_mux_init) */
    if (!ink2cc_geometry_ok(m, 1)) return;
    if (!cc_available() || !cc_ink_ready() || !cc_muse_ready()) {
        fprintf(stderr, "[CUDA] inkling2: the CUDA backend has no chain with Inkling's ops (an older build); the dense matrices "
                        "a call at a time\n");
        return;
    }
    int dev = g_ink_cuda_dev;
    if (!coli_cuda_init(&dev, 1) || !cc_init(dev) || !cc_ready()) {
        fprintf(stderr, "[CUDA] inkling2: the chain's context did not come up; the dense matrices a call at a time\n");
        return;
    }
    (void)ink2cc_profile(m);   /* a tier that stayed off made no plan */
    g_cu_chain = e && *e == '2' ? 2 : 1;
#if defined(__AVX2__)
    /* COLI_CUDA_INK2_GREEDY: a greedy step's token by the host's vector scan of the logits; 0 = the scalar scan,
     * check = both, exiting at the first disagreement */
    if (g_cu_chain == 1 && ink2cc_single_path() && g_ink2_profile == INK2_GPU_L4) {
        const char *greedy = getenv("COLI_CUDA_INK2_GREEDY");
        g_ink2_greedy = greedy && !strcmp(greedy, "0") ? 0 : 1;
        if (greedy && !strcmp(greedy, "check")) g_ink2_greedy = 2;
    }
#endif
    atexit(cc_shutdown);
    fprintf(stderr, "[CUDA] inkling2: dense chain on%s (COLI_CUDA_CHAIN%s)\n", g_cu_chain == 2 ? " for prompts" : "",
            e && *e ? "" : " unset: Inkling-2-Mini's default");
}
