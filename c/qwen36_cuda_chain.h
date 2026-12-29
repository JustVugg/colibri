/* qwen36_cuda_chain.h -- Qwen3.6's layers as a dense chain on a CUDA device (cuda_chain.h).
 * Included once by qwen36.c in a COLI_CUDA build, after the CPU forward it stands in
 * for; on unless COLI_CUDA_CHAIN=0 (q36cc_setup decides, at startup, after the tier
 * placed the trunk). The CUDA twin of qwen36_chain.h: the same frames, the same
 * crossings, the same state contract, so the engine wires both chains the same way.
 *
 * What runs where, per layer, for one block of rows (decode: one row):
 *   device, frame A1: the routed MoE output of the layer before joins the residual
 *     (x += routed + gate * shared, CC_EW_COMBINE, the CPU's order), the input
 *     RMSNorm, then either the gated attention (q/k/v, per-head q/k norm, RoPE from a
 *     host table, the K/V rows into the device cache, attention with the output gate,
 *     o_proj) or the Gated DeltaNet (the tier's fused qkv ++ z projection, b|a, the
 *     convolution with its ring, the recurrence with its state, the gated norm,
 *     out_proj), the residual add, the post-attention RMSNorm and the router logits.
 *     Then the frame is waited for.
 *   host: the router's softmax and top-k, the routed experts (the CUDA expert tier's
 *     groups and the CPU's share, joined in rank order: moe_ex routed_only), the K/V
 *     rows copied into the host cache.
 *   device, frame A2 (not waited for): the shared expert and its gate, on the chain's
 *     stream, while the host computes the routed experts on the tier's.
 * Crossing per layer: the normalized rows (D floats per row) and the router logits
 * (E per row) down, the K/V rows of an attention layer down, the routed sum (D per
 * row) up. The last frame normalizes the last row(s) and runs lm_head; its logits
 * come back.
 *
 * The matrices are the tier's resident copies (qt_dense_tensor and friends): the
 * chain needs every projection of every layer, the shared expert's three matrices
 * and lm_head on ONE device, so the chain (on unless COLI_CUDA_CHAIN=0) also offers the shared expert to
 * the placer (Q36_OFFER_SHEXP's effect) and declines, naming the first matrix on the
 * CPU, when the placement left anything behind (COLI_PLACE=auto on an 8 GB card
 * takes the whole 35B trunk). It uploads itself the router's matrix, the DeltaNet b|a
 * rows and the shared expert's gate row (small, f32 or int8), and the parameter arena.
 *
 * State and who owns it: as the Vulkan chain's. The residual stream lives on the
 * device for a forward. The host's KV cache stays canonical (every step copies its new
 * rows back); the device holds a mirror per layer with a watermark kv_valid. The
 * DeltaNet state and conv rings stay on the device while the chain runs (dn_where);
 * the host copy is brought back before anything reads it there (a pinned snapshot, a
 * CPU step) and pushed up after anything writes it there (reset_recurrent: zeros;
 * pin_restore: an upload). A speculative verify copies the state after each of its
 * rows but the last into a device slot (q36cc_rollback swaps a slot in). Q36_DN_GPU's
 * per-layer step (qt_dn_gpu_*) is not set up while the chain is on: the chain owns the
 * state. A multiplexed decode (KV_SLOTS > 1) and PILOT prefetch keep the CPU path.
 *
 * A CUDA error inside a frame loses the device to the chain: the engine rebuilds the
 * recurrent state on the CPU from the prefix record and runs there from then on
 * (q36cc_recover, as q36c_recover). COLI_CUDA_CHAIN_FAULT=n fakes it at the n-th
 * frame, for the tests. */
#include "backend_names.h"   /* COLI_GPU_TAG and the other words a message uses for the device */
#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the KV for the whole context at once */
#include "cuda_chain.h"
#ifdef COLI_SYCL
#include "sycl/coli_sycl_kv.h"
#include "qwen36_route_decode.h"
#endif
#include "qwen36_cuda_profile.h"
#include "qwen36_cuda_checkpoint.h"

enum { Q36CC_REQUEST_IDLE, Q36CC_REQUEST_PREFILL, Q36CC_REQUEST_DECODE };

#define Q36CC_HOST 0
#define Q36CC_DEV  1
#define Q36CC_BOTH 2

/* KV_SLOTS > 1: one conversation's state on the device (q36cc_conv_*), as qwen36_chain.h's Q36cConv */
typedef struct {
    int slot;                                  /* -1: free */
    CcBuf **rec, **ring, **kc, **vc;
    int *kv_valid, *kv_rows;
    int dn_where, host_zero, cap;              /* cap: the rows its full layers' mirrors hold (0: none now) */
    unsigned long long used;
} Q36ccConv;

#define Q36CC_PEERS 7   /* the other cards a chain's step takes (the tier's eight at most) */
#define Q36CC_PEER 4    /* dm_res of an expert the tier holds on a card other than the chain's (Q36CChain.peer) */
#define Q36CC_PROMO_SLOTS 32   /* promotions in flight at most (their staging: an expert each) */
#define Q36CC_PROMO_WIN 64     /* decode steps the brake looks back on (q36cc_promote) */
typedef struct {
    int ok, failed;
    unsigned prefill_permissions, decode_permissions, active_permissions;
    int request_phase, swiglu_pair_rows;
    int device_profile;   /* the selected Q36_GPU_* for this model and CUDA device */
    int dev;                                   /* the CUDA ordinal every matrix sits on */
    int n, head;                               /* every layer, and lm_head, on the device */
    int rows;                                  /* scratch capacity in rows */
    int cap, host_cap;                         /* the host's kv_cap the mirrors follow */
    CcBuf *prm;                                /* every norm / conv / DeltaNet parameter */
    size_t o_hd[8]; CcBuf *hdx;                /* prism.hadamard: each sign vector's offset in prm, a rotated input's rows */
    size_t *o_in, *o_post, *o_qn, *o_kn, *o_conv, *o_dn, o_final;
    size_t *o_snk;                             /* Flint: a layer's sink logits in prm */
    size_t *o_ra, *o_rf, *o_pre, *o_pf;        /* Muse Spark: residual gates (alpha | beta), pre_en, post_fn */
    ColiCudaTensor **t_ag, **t_ld, **t_lu;     /* Muse Spark: the attention gate and the latent projections (the tier's);
                                                * LFM3: t_ag its gate per head */
    ColiCudaTensor **t_sci, **t_sco;           /* LFM3: a conv layer's in_proj and out_proj (the tier's) */
    size_t *o_po, *o_pff;                      /* LFM3: the norms after the conv or attention and after the MLP */
    ColiCudaTensor **t_ab, **t_sg, **t_gate;   /* the chain's own: DeltaNet b|a rows, shared gate row, router */
    uint8_t *rgf;                              /* t_gate holds the shared gate's row after the router's (lg: E + 1 a row) */
/* the rows up to which a step reads the shared gate from the router's GEMV (rgf): the backend's
 * GEMV (GEMV_I8_MAX_S), where each output row has the separate row's bits; a prompt chunk's GEMM
 * sums in another order, so a chunk keeps the separate row (t_sg) and the prompt its bits */
#define Q36CC_RG_ROWS 8
    ColiCudaTensor **t_q, **t_k, **t_v, **t_o, **t_dnp, **t_dno, **t_shg, **t_shu, **t_shd, *t_lm;   /* the tier's */
    ColiCudaTensor **t_dnz;   /* z's rows where a GGUF gives them another type than qkv's (NULL: one in_proj) */
    CcBuf **rec, **ring, **kc, **vc;           /* per layer state */
    CcBuf **rec_snap[Q36_SPEC_SNAPS], **ring_snap[Q36_SPEC_SNAPS];   /* a verify's copies, slot r after row r */
    CcBuf *snap_tab;   /* each layer's copies' device addresses (q36cc_snap_tab): a verify's rows in one dispatch */
    int snap_slots, snap_valid;
    int *kv_valid, *attn_ord, n_attn;
    int *kv_rows;                              /* per attention layer: its mirror's rows (a sliding layer's ring, else cap) */
    int dn_where, host_zero;
    CcBuf *x, *nrm, *tmp, *q, *k, *v, *ctx, *qkvz, *ab, *cv, *dny, *h2, *lg, *gs, *us, *hs, *ds, *sgd, *fin, *out;
    CcBuf *h2d, *lgd, *kvd, *outd, *xd, *lfd, *routed, *cs;
    int kv_slot, pend_books, pend_n, pend_pb, pend_slot;
    CcBuf *csd;   /* cs on the device: every RoPE of a step reads it there, not over the bus */
    CcBuf *kg, *vg;   /* a long step's window over a ring: its rows before the step and the step's (q36cc_attention) */
    CcBuf *gpick;     /* Q36_GREEDY_CARD: each logit row's argmax and its probability, two words a row */
    unsigned long long greedy_rows;
    CcBuf *agb, *lat, *latd;   /* Muse Spark: the attention gate's rows, the experts' input rows */
    float *host_routed;
    /* the routed experts in the frame (q36cc_dm_*): the tier's residents on this device by
     * address ([L][E] entries, the host's copy of who is in it, the layers with some expert
     * elsewhere), the routes ([L][rows][K], on the device and down), the experts' rows,
     * their sum, and a hybrid layer's host rows and words */
    int dm_on, dm_fmt, dm_gs, dm_read, dm_held;
    unsigned dm_epoch, dm_seq;
    int *dm_nres;   /* a layer's experts the table lacks (dm_part = any) */
    int dm_partial;    /* at least one expert is off the card, including staged host experts */
    int dm_stage_dirty;   /* the staged table is behind the residents */
    /* promotions (q36cc_promote): the rate a step, a ring of page-locked staging slots the
     * newcomers' bytes go up from, the pairs whose copies are in flight */
    int promo_rate, pr_n, pr_busy[Q36CC_PROMO_SLOTS]; size_t pr_stride; CcBuf *pr_buf;
    struct { int ci, vi, slot; unsigned tk; } pr_pend[Q36CC_PROMO_SLOTS]; int pr_npend;
    unsigned long long dm_promoted, dm_landed, dm_rebuilds, dm_patches; double promo_ms, patch_ms;
#ifdef COLI_SYCL
    unsigned long long pr_copies;
#endif
    /* the brake (q36cc_promote): the decode steps of the last Q36CC_PROMO_WIN, their routes and
     * misses; above promo_hits percent hits nothing moves (the baselines: the counters at the
     * last step that was looked at) */
    int promo_hits, pr_wi, pr_wn; unsigned pr_wroute[Q36CC_PROMO_WIN], pr_wmiss[Q36CC_PROMO_WIN];
    unsigned long long pr_pairs0, pr_steps0, pr_braked;
    CcExpert *dm_host; uint8_t *dm_res; int *dm_part; uint8_t *dm_ran;   /* dm_ran: the step's layers that ran so */
    /* a prompt chunk's table (more than Q36CC_STAGE_ROWS rows): the residents, and the tier's host
     * pool staged a layer at a time into dm_stage (planar; dm_fr the copies, dm_fro and dm_frn each
     * layer's), the layers with some expert in neither; dm_stage_off: no staging from here on;
     * dm_banks banks in dm_stage, dm_bank each staged layer's (-1: none) */
    CcExpert *dm_hostb; int *dm_partb, *dm_fro, *dm_frn, *dm_bank; CcFetch *dm_fr; CcBuf *dm_tabb, *dm_stage;
    int dm_stage_off, dm_banks; unsigned long long dm_staged, dm_stage_bytes;
    int dm_stage_cap;   /* a GGUF's staging held fewer than a layer's host-pool experts (the rest the host's step); 0 every one */
    unsigned long long hp_follows, hp_joined, hp_left; double hp_ms;   /* the pool following the residents */
    /* a chunk of up to Q36CC_ROUTED_ROWS rows (dm_routed) copies only the experts its rows route
     * to: dm_frx each expert's first region in dm_fr (-1: none), dm_used and dm_rfr a layer's list */
    int dm_routed, dm_routed_said, *dm_frx; uint8_t *dm_used; CcFetch *dm_rfr; unsigned long long dm_routed_steps;
    int rows_max;   /* a prompt chunk's rows (q36cc_rows_max) */
    int plan_said;  /* the mirrors planned short of the context (q36cc_plan_room), said once */
    CcBuf *dm_tab, *dm_ids, *dm_w, *dm_idsd, *dm_wd, *dm_hid, *dm_y, *dm_hy, *dm_dfl, *dm_hfl;
    float *dm_g, *dm_u, *dm_hh;
    unsigned long long dm_steps, dm_hyb, dm_pairs;   /* layer steps in the frame, the hybrid ones, slots the host computed */
#ifdef COLI_SYCL
    /* two cards, a step's routed experts split between them (q36cc_split_*): the second card (dev2, -1 none),
     * its table of the residents there (dm_tab2; the host's copy dm_host2, dm_res2 who is in it), the first card's
     * table for the sums (dm_tabs: an entry wherever either card holds the expert), the rows the second card reads
     * (h2b the normalised rows, idsb the routes, both stored there by the first card), its experts' rows (hidb), the
     * flags (fl0 on the first card, fl1 on the second; word 0, monotonic) and the waits that ran out (fle0, fle1).
     * A prompt chunk's split too where the backend has moe_join (split_chunk; the second card's rows come in slot
     * order into dm_rem on the first card: split_chunk_steps layer steps), else on the first card with dm_tabs, its
     * kernels reading the second card's experts over the bus (split_bus_steps) */
    int dev2, split, split_chunk; unsigned split_seq;
    CcExpert *dm_host2, *dm_hosts; uint8_t *dm_res2;
    CcBuf *dm_tab2, *dm_tabs, *h2b, *idsb, *hidb, *fl0, *fl1, *fle0, *fle1, *dm_rem;
    unsigned long long split_steps, split_off, split_chunk_steps, split_bus_steps;
    /* two cards, lm_head split by vocabulary (q36cc_head_*): rows [0, head_v0) on the first card (t_lm0), the rest on
     * the second (t_lm1), each card's logits to the host by its own copy (outd, outd2: head_v0 and V - head_v0 a row);
     * the second card reads the final rows the first stores into finb, and computes into out2. head_rows: steps */
    ColiCudaTensor *t_lm0, *t_lm1; int head_v0;
    CcBuf *finb, *out2, *outd2;
    unsigned long long head_steps, head_rows;
#endif
    double dm_host_ms, dm_spin_ms;
    /* more than one card in the tier on CUDA (q36cc_peer_setup): the chain on dev, a GGUF's experts the tier holds on
     * the other pn cards (pdev) computed there in the frame (dm_res Q36CC_PEER, no entry in dm_tab). Each such card gets
     * the layer's rows and routes by a copy (pxb, pids), runs its experts with its own table (ptab, phid) and copies
     * their rows of down's output back to the chain's card (prem; a prompt chunk's put in slot order first, pout);
     * there a decode step's join the card's own in hid (cc_moe_merge, ptabc: ptab's entries as flags) and the sum reads
     * every slot (p_tabs: every card's entries), a chunk's are summed with the card's own (cc_moe_join_peers). pfl0 the
     * chain's card's marks of the copies back, pfl1 the other card's of the copies there; p_any[i]: layer i has an
     * expert on another card; p_pend the layer whose copies back the sum waits for */
    int peer, pn, pdev[Q36CC_PEERS], p_pend; unsigned long long p_steps, p_chunks;
    CcBuf *ptab[Q36CC_PEERS], *ptabc[Q36CC_PEERS], *pxb[Q36CC_PEERS], *pids[Q36CC_PEERS], *phid[Q36CC_PEERS], *prem[Q36CC_PEERS];
    CcBuf *pout[Q36CC_PEERS], *pfl0[Q36CC_PEERS], *pfl1[Q36CC_PEERS], *p_tabs;
    CcExpert *p_host[Q36CC_PEERS], *p_hosts; uint8_t *p_any;
#ifdef COLI_SYCL
    Q36RouteDecode eval;
    unsigned long long eval_calls, eval_hits, poll_calls, poll_hits, guard_skips;
#endif
    unsigned long long forwards, frames, fault_at, dec_n;   /* dec_n: one-row forwards (decode tokens) */
#ifdef COLI_SYCL
    CcStats stats_base;   /* exclude an earlier resident placement probe */
#endif
    double wait_ms, host_ms, dec_wait_ms, dec_host_ms;      /* and their shares of the waits and the host's experts */
    /* KV_SLOTS > 1: the conversations' states, and a multiplexed step's rows while it runs */
    Q36ccConv *conv; int nconv, conv_cur, conv_full;
    int pool_closed;   /* q36cc_pool_off closed the places: a conversation that enters opens them again */
    unsigned long long conv_clock, conv_handed, mux_steps, mux_rows, mux_host_steps, pool_reopens;
    const Q36Row *mx_rows; Q36ccConv **mx_conv;
    const int *mx_snap;   /* a multiplexed step's verify rows: row s's state copied to snapshot slot mx_snap[s] (-1: none) */
} Q36CChain;

static int g_cuda_chain = 0;     /* COLI_CUDA_CHAIN asked for it and the chain is up */
static Q36CChain *q36cc_of(Model *m) { return (Q36CChain *)m->cchain; }
static int q36cc_dm_able(Q36CChain *ch, Model *m);
#ifdef COLI_SYCL
static void q36cc_head_setup(Q36CChain *ch, Model *m);
#endif
static void q36cc_set_permissions(Q36CChain *ch, unsigned mask) {
    if (g_gguf && ch->device_profile == Q36_GPU_4090) mask &= ~Q36_ACTIVATION_CACHE;
    if (ch->active_permissions == mask) return;
    ch->active_permissions = mask;
    cc_set_kernel_mask(mask);
}
static int q36cc_permits(const Q36CChain *ch, unsigned feature) {
    if (!ch || !ch->device_profile) return 0;
    const unsigned mask = ch->request_phase ? ch->active_permissions : q36_default_features(ch->device_profile);
    return (mask & feature) != 0;
}
static int q36cc_prompt_cache_enabled(const Q36CChain *ch) {
    return q36cc_permits(ch, Q36_PROMPT_CACHE);
}
static void q36cc_begin_request(Q36CChain *ch, int reused, int fresh, int cache3090) {
    if (!ch || !ch->device_profile || ch->failed) return;
    const int cold = ch->frames == 0;
    ch->swiglu_pair_rows = 0;
    if (ch->device_profile == Q36_GPU_PRO6000) {
        if (reused == 0 && (fresh == 2048 || fresh == 4096 || fresh == 8192 || fresh == 16384))
            ch->swiglu_pair_rows = fresh == 2048 ? 2048 : 4096;
        else if ((reused == 720 && fresh == 1234) || (reused == 1986 && fresh == 2262) ||
                 (reused == 4335 && fresh == 1406))
            ch->swiglu_pair_rows = fresh;
    }
    ch->request_phase = Q36CC_REQUEST_PREFILL;
    ch->prefill_permissions = q36_request_features(ch->device_profile, reused, fresh, cold, 0, cache3090);
    ch->decode_permissions = q36_request_features(ch->device_profile, reused, fresh, cold, 1, cache3090);
    q36cc_set_permissions(ch, ch->prefill_permissions);
}
/* Single forwards release only the request phase they opened. */
static Q36CChain *q36cc_begin_if_idle(Model *m, int reused, int fresh) {
    Q36CChain *ch = g_cuda_chain ? q36cc_of(m) : NULL;
    if (!ch || !ch->device_profile || ch->failed || ch->request_phase) return NULL;
    q36cc_begin_request(ch, reused, fresh, 0);
    return ch;
}
static void q36cc_end_request(Q36CChain *ch) {
    if (!ch || !ch->device_profile || ch->failed) return;
    ch->swiglu_pair_rows = 0;
    ch->request_phase = Q36CC_REQUEST_IDLE;
    q36cc_set_permissions(ch, q36_default_features(ch->device_profile));
}

static void q36cc_dm_flush_books(Q36CChain *ch, Model *m);

/* Q36_GREEDY_CARD (default on; 0 = the logits down as before): a greedy step's rows leave only their
 * argmax on the card (cc_pick_rows, the lowest index on a tie, as argmax_first), not their logits:
 * Qwen3.6's 248,320 floats a row over the bus and the host's scan. The caller asks with m->greedy_out;
 * Muse Spark's logits are scaled and capped on the host (q36_logits_out), so it keeps them. */
static int q36cc_greedy_ok(Model *m, int S, int nlogits) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q36_GREEDY_CARD"); on = !(e && *e == '0'); }
    const Q36CChain *ch = g_cuda_chain ? q36cc_of(m) : NULL;
#ifdef COLI_SYCL
    /* The caller and the chain must agree to allocate host logits. Neither
     * half of a split vocabulary can pick the global winner on its own. */
    if (ch && ch->t_lm1) return 0;
#endif
    return on && m->greedy_out && !m->c.muse && ch && ch->ok && !ch->failed && ch->gpick &&
           S <= Q36_SPEC_ROWS && nlogits >= 1 && nlogits <= S && cc_pick_rows_ready();
}

/* on unless COLI_CUDA_CHAIN=0: the chain took 34 -> 59 tok/s of decode on Qwen3.6-35B int4-g64, 85 with its
 * routed experts in the frame (an RTX PRO 4000); q36cc_setup declines where it cannot run */
static int q36cc_env_on(void) { const char *e = getenv("COLI_CUDA_CHAIN"); return !(e && *e == '0'); }
static int q36cc_rows_env(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    int r = e && *e ? atoi(e) : 0;
    return r < 0 ? 0 : r > 8192 ? 8192 : r;
}
static void q36cc_fatal(const char *what) {
    fprintf(stderr, "[chain] qwen36: %s -- stopping (" COLI_GPU_SW "_CHAIN=0 keeps the state on the CPU)\n", what);
    exit(1);
}
/* The device was lost with the newest recurrent state on it. The host's KV rows are
 * canonical, the DeltaNet state is not: rebuild it on the CPU by running the `upto`
 * positions the prefix record names (a prefill on the CPU), and leave the chain off. */
static void q36cc_recover(Model *m, int upto) {
    Q36CChain *ch = q36cc_of(m);
    Cfg *c = &m->c; int D = c->hidden;
    g_cuda_chain = 0;
    if (ch) {
        q36cc_dm_flush_books(ch, m);
        if (ch->device_profile) cc_select_qwen36_profile(0);
        ch->device_profile = Q36_GPU_NONE;
        ch->failed = 1; ch->dn_where = Q36CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    }
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_attn[i]) continue;
        memset(m->DN_rec[i], 0, q36_rec_cells(c) * sizeof(float));
        memset(m->DN_conv[i], 0, (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float));
    }
    if (upto <= 0) return;
    if (m->kvp.tainted || m->kvp.len < upto || !m->kvp.fed)
        q36cc_fatal("the device was lost with a recurrent state its token ids do not describe (an image)");
    fprintf(stderr, "[chain] qwen36: the device was lost; rebuilding the state of %d positions on the CPU, "
                    "which runs from here on\n", upto);
    int *ids = malloc((size_t)upto * sizeof(int));
    float *x = falloc((int64_t)upto * D);
    if (!ids) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    memcpy(ids, m->kvp.fed, (size_t)upto * sizeof(int));
    for (int s = 0; s < upto; s++) q36_embed_row(m, ids[s], s, x + (int64_t)s * D);
    int snap = m->snap_rows, rowwise = g_q36_rowwise;
    m->snap_rows = 0; g_q36_rowwise = 0;
    layers_forward_rows(m, x, upto, 0, 0, NULL, NULL);   /* a chunk's scratch, not the context's */
    m->snap_rows = snap; g_q36_rowwise = rowwise;
    free(ids); free(x);
}

static int q36cc_geometry_ok(const Cfg *c) {
    int kd = c->dn_kdim, kd_ok = kd == 8 || kd == 16 || kd == 32 || kd == 64 || kd == 128 || kd == 256;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->lfm3 && !c->is_attn[i]) {   /* LFM3's short convolution: the kernel's ring holds 8 inputs */
            if (c->dn_convk < 2 || c->dn_convk > 9) return 0;
        } else if (c->is_attn[i]) {
            if (c->head_dim > 256 || c->head_dim != c->k_head_dim || c->q_heads % c->kv_heads ||
                c->q_head_dim < c->head_dim || (c->rotary_dim & 1) || c->rotary_dim > c->head_dim) return 0;
        } else {
            if (c->dn_vdim > 128 || !kd_ok || c->dn_convk < 2 || c->dn_convk > 9 || c->dn_vheads % c->dn_kheads) return 0;
        }
    }
    return 1;
}

/* f32 rows [O x I] as a resident fmt 0 tensor (unit scales: the kernel reads none) */
static ColiCudaTensor *q36cc_f32_tensor(int dev, const float *w, int I, int O) {
    ColiCudaTensor *t = NULL;
    float *ones = falloc(O);
    for (int o = 0; o < O; o++) ones[o] = 1.f;
    int ok = coli_cuda_tensor_upload(&t, w, ones, 0, I, O, dev);
    free(ones);
    return ok ? t : NULL;
}
/* a dense QW as the tier would place it: its int8 rows, else its f32 copy */
static ColiCudaTensor *q36cc_qw_tensor(int dev, const QW *w) {
    ColiCudaTensor *t = NULL;
    if (w->q && w->sc) return coli_cuda_tensor_upload(&t, w->q, w->sc, 1, w->I, w->O, dev) ? t : NULL;
    if (w->w) return q36cc_f32_tensor(dev, w->w, w->I, w->O);
    return NULL;
}

/* The tier's tensor behind a handle, on the chain's device: 0 when it is elsewhere */
static int q36cc_take(Q36CChain *ch, ColiCudaTensor **slot, ColiCudaTensor *t, int dev, const char *what, int layer) {
    if (!t) { fprintf(stderr, "[chain] qwen36: %s of layer %d is not on a device; the chain stays off\n", what, layer); return 0; }
    if (ch->dev < 0) ch->dev = dev;
    if (dev != ch->dev) {
        fprintf(stderr, "[chain] qwen36: %s of layer %d sits on device %d, the chain's matrices on %d; the chain stays off\n",
                what, layer, dev, ch->dev);
        return 0;
    }
    *slot = t;
    return 1;
}

/* The device bytes q36cc_setup's own tensors take (the router, b|a and gate rows), as it
 * uploads them: qwen36's main keeps them out of the tier's allowance (qt_reserve). */
static size_t q36cc_own_bytes(Model *m) {
    Cfg *c = &m->c; size_t b = 0;
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        if (!c->is_attn[i] && !c->lfm3) b += (size_t)2 * c->dn_vheads * c->hidden * 4;
        if (c->n_experts > 0 && !q36_dense_l(c, i)) b += (size_t)l->gate.I * l->gate.O * (l->gate.q ? 1 : 4);
        if (l->sh_gate && l->sh_I > 0) b += (size_t)c->hidden * 4;
    }
    return b;
}
/* The chain's KV mirrors at the context's capacity, for a model with a sliding window or
 * sinks (Flint, Muse Spark): the tier leaves them free (qt_reserve), as the Vulkan tier does
 * (q36c_late_bytes). A sliding layer's ring where the backend's attention reads one, the full
 * layers' rows at ctx; at most half of the device's memory. Before, Flint int4 at 32K filled
 * the card with experts and the chain's prompt scratch found no room ("CPU from here on"). */
static int q36cc_gguf_dims(Model *m, int i, size_t *mg, size_t *md);
/* The mirrors in float16 where the host's cache is (q36_kv16) and the backend reads one
 * (cc_kvh_ready): the host's numbers, in half the memory and half of a decode step's reads.
 * COLI_CUDA_KV16=0 keeps float32. */
static int q36cc_kvh(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_KV16"); on = !(e && *e == '0'); }
    return on && q36_kv16() && cc_kvh_ready();
}
static int q36cc_norm_enabled(const Q36CChain *ch) {
    if (!ch->device_profile) return 0;
    const char *mode = getenv("COLI_CUDA_NORM_PLAIN");
    return mode ? strcmp(mode, "1") != 0 : q36cc_permits(ch, Q36_FUSED_NORM);
}
static int q36cc_swiglu_override(void) {
    const char *e = getenv("COLI_CUDA_FUSED_SWIGLU");
    return e ? *e != '0' : -1;
}
static int q36cc_shared_swiglu(const Q36CChain *ch) {
    int override = q36cc_swiglu_override();
    return (override < 0 ? q36cc_permits(ch, Q36_SHARED_SWIGLU) : override) && cc_matmul_swiglu_ready();
}
static size_t q36cc_kves(void) { return q36cc_kvh() ? 2 : sizeof(float); }   /* a mirror's element */
/* a step's float32 K or V rows into a mirror */
static int q36cc_kv_put(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    return q36cc_kvh() ? cc_copy_regions_h(dst, src, r, n) : cc_copy_regions(dst, src, r, n);
}
/* a mirror's rows into another of its type (r's offsets and lengths in its elements; a float16
 * mirror's are even, copied as floats two halves each) */
static int q36cc_kv_copy(CcBuf *dst, CcBuf *src, CcRegion *r, int n) {
    if (q36cc_kvh()) for (int k = 0; k < n; k++) { r[k].dst /= 2; r[k].src /= 2; r[k].n /= 2; }
    return cc_copy_regions(dst, src, r, n);
}
/* the attention over mirrors of either type: plain, or a window and sinks (ring: its rows) */
static int q36cc_attn_c(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const CcAttn *a) {
    return q36cc_kvh() ? cc_attn_h(q, kc, vc, o, gate, NULL, a) : cc_attn(q, kc, vc, o, gate, NULL, a);
}
static int q36cc_attn_wc(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *w, int ring) {
    if (q36cc_kvh()) return cc_attn_wh(q, kc, vc, o, gate, snk, w, ring);
    return ring ? cc_attn_wr(q, kc, vc, o, gate, snk, w, ring) : cc_attn_w(q, kc, vc, o, gate, snk, w);
}
/* the mirrors at ctx positions, any model's (a sliding layer's ring where the backend reads one),
 * as float32: the tier's room for them. A float16 mirror takes half, and the half it leaves goes
 * to the prompt's chunk rows: with the tier's room halved, Flint UD-Q3_K_XL with 7 GiB free on
 * an RTX PRO 4000 took 2048 rows a chunk instead of 4096, its 4K-token prompt 1768 -> 1190 tok/s */
/* the KV mirrors' bytes at ctx positions, at the mirror's own element (float16 unless COLI_CUDA_KV16=0): counted
 * in floats, a float16 mirror's reserve was twice its size, and at 64K positions Qwen3.8-27B UD-Q4_K_XL's trunk lost
 * 21 matrices to the CPU on a 24 GB card and the chain stayed off (9.4 tok/s against 20.7) */
/* Device zero owns the remainder when layers divide unevenly. Its charge
 * is a safe upper bound for each card's automatic expert allowance. */
static size_t q36cc_mirror_at(Model *m, int ctx) {
#ifdef COLI_SYCL
    if (g_q36_layout.devices) return q36_layout_bytes(&g_q36_layout, ctx, 0);
#endif
    Cfg *c = &m->c;
    if (ctx < 1) return 0;
    int R = c->win_layer && cc_attn_wr_ready() ? q36_ring_for(c, ctx) : 0;
    size_t row = (size_t)c->kv_heads * c->k_head_dim * 2 * q36cc_kves(), kv = 0;
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_attn[i]) kv += row * (size_t)(R && c->win_layer[i] ? R : ctx);
    return kv;
}
static size_t q36cc_mirror_bytes(Model *m, int ctx) {
    Cfg *c = &m->c;
#ifdef COLI_SYCL
    /* 1,010,000 positions need 19.26 GiB in FP16. Even with lazy KV
     * allocation, charging half a B60 would overcommit the fixed arena. */
    if (g_q36_yarn || g_q36_layout.devices) return q36cc_mirror_at(m, ctx);
#endif
    if (ctx < 1 || !(c->win_layer || c->attn_sinks || coli_kv_plan())) return 0;   /* planned: every model's (coli_kv_plan.h) */
    size_t kv = q36cc_mirror_at(m, ctx), fr = 0, tot = 0;
    if (coli_cuda_mem_info(0, &fr, &tot) && tot && kv > tot / 2) kv = tot / 2;
    return kv;
}
/* A GGUF's prompt staging (q36cc_stage_table_gguf): its most experts of a layer, every one where
 * the card holds fewer than all of them, at the largest layer's slot. The tier keeps it out of
 * its expert budget when not every expert fits (qwen36's main, qt_reserve_short): taken from the
 * mirrors' room, a 16K prompt on Flint (RTX PRO 4000) found no memory for the routed experts'
 * buffers and took the host's step from then on (309.7 tok/s against 1032). */
static size_t q36cc_gguf_stage_bytes(Model *m) {
    Cfg *c = &m->c; size_t st = 0;
    if (c->n_experts <= 0) return 0;
    for (int i = 0; i < c->n_layers; i++) {
        size_t mg, md;
        if (!q36_dense_l(c, i) && q36cc_gguf_dims(m, i, &mg, &md)) {
            size_t b = (size_t)c->n_experts * (2 * ((mg + 255) / 256 * 256) + (md + 255) / 256 * 256);
            if (b > st) st = b;
        }
    }
    return st;
}
static void q36cc_promote_settle(Q36CChain *ch);
static void q36cc_free_own(Q36CChain *ch, Model *m) {
    q36cc_promote_settle(ch);   /* the copies in flight: landed (the finish before) or failed (a lost device) */
    int L = m->c.n_layers;
    if (ch->t_ab) for (int i = 0; i < L; i++) { if (ch->t_ab[i]) coli_cuda_tensor_free(ch->t_ab[i]); ch->t_ab[i] = NULL; }
    if (ch->t_sg) for (int i = 0; i < L; i++) { if (ch->t_sg[i]) coli_cuda_tensor_free(ch->t_sg[i]); ch->t_sg[i] = NULL; }
    if (ch->t_gate) for (int i = 0; i < L; i++) { if (ch->t_gate[i]) coli_cuda_tensor_free(ch->t_gate[i]); ch->t_gate[i] = NULL; }
    if (ch->rec) for (int i = 0; i < L; i++) { cc_free(ch->rec[i]); ch->rec[i] = NULL; }
    if (ch->ring) for (int i = 0; i < L; i++) { cc_free(ch->ring[i]); ch->ring[i] = NULL; }
    if (ch->kc) for (int i = 0; i < L; i++) { cc_free(ch->kc[i]); ch->kc[i] = NULL; }
    if (ch->vc) for (int i = 0; i < L; i++) { cc_free(ch->vc[i]); ch->vc[i] = NULL; }
    cc_free(ch->prm); ch->prm = NULL;
}

static int q36cc_profile_eligible(int gguf) {
    int profile = cc_probe_qwen36_profile();
    /* The native INT4 profile also covers the SFF. Only the standard card qualified on GGUF. */
    if (gguf && profile == Q36_GPU_PRO4000) return cc_device_named(Q36_PRO4000_NAME);
    return profile != Q36_GPU_NONE;
}

/* The chain on the device, at startup after the tier placed the trunk: every layer's
 * matrices found on one device, the parameter arena, the chain's own small tensors and
 * the DeltaNet state. NULL = the chain cannot run (the message says why). */
static Q36CChain *q36cc_setup(Model *m, int mux_slots, const Q36Checkpoint *checkpoint) {
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden;
    if (m->cchain) return ((Q36CChain *)m->cchain)->ok ? (Q36CChain *)m->cchain : NULL;
    if (!cc_available()) { fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " has no chain (an older DLL); the per-matrix path\n"); return NULL; }
    if (!qt_ready()) { fprintf(stderr, "[chain] qwen36: no " COLI_GPU_W " expert tier; the chain stays off\n"); return NULL; }
    if (qq_active() || g_pilot) {
        fprintf(stderr, "[chain] qwen36: %s; the chain stays off\n",
                qq_active() ? "a qpack container" : "PILOT prefetch reads the residual on the host");
        return NULL;
    }
    if (mux_slots > 1)
        fprintf(stderr, "[chain] qwen36: KV_SLOTS=%d: the chain keeps each conversation's state on the card while there is "
                        "room, and runs its prompts and every conversation's decode rows (COLI_VK_CHAIN_MUX caps the places)\n", mux_slots);
    if (c->lfm3 && !cc_lfm3_ready()) {
        fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " has no LFM3 convolution and head gate (an older DLL); the per-matrix path\n");
        return NULL;
    }
    if (g_hd_block && (!cc_hadamard_ready() || g_hd_block > 8192 || c->n_experts > 0 || c->muse || c->lfm3)) {
        fprintf(stderr, "[chain] qwen36: %s; the per-matrix path\n", !cc_hadamard_ready() ?
                "the " COLI_GPU_BACKEND " has no prism.hadamard rotation (an older DLL)" :
                "prism.hadamard's rotation on the chain covers the dense Qwen3.5 layers and blocks up to 8192 only");
        return NULL;
    }
    if (c->muse && !cc_muse_ready()) {
        fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " has no Muse Spark norms and gates (an older DLL); the per-matrix path\n");
        return NULL;
    }
    if ((c->attn_sinks || c->win_layer) && !cc_attn_w_ready()) {
        fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " has no attention with a window and sinks (an older DLL); "
                        "the per-matrix path\n");
        return NULL;
    }
    if (q36_kv16() && !cc_kv16_ready()) {   /* its K and V would not be the host's float16 numbers */
        if (!m->K) {
            g_q36_kv16 = 0;
            fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " does not round K and V to float16 (an older DLL): the KV cache stays float32\n");
        } else {
            fprintf(stderr, "[chain] qwen36: the " COLI_GPU_BACKEND " does not round K and V to float16 (an older DLL); the per-matrix path\n");
            return NULL;
        }
    }
    if (!q36cc_geometry_ok(c)) {
        fprintf(stderr, "[chain] qwen36: a geometry its kernels do not take (head dim %d, DeltaNet %dx%d); the per-matrix path\n",
                c->head_dim, c->dn_kdim, c->dn_vdim);
        return NULL;
    }
    Q36CChain *ch = (Q36CChain *)calloc(1, sizeof *ch);
    if (!ch) return NULL;
#ifdef COLI_SYCL
    cc_stats(&ch->stats_base);
#endif
    m->cchain = ch;
    ch->dev = -1;
#ifdef COLI_SYCL
    ch->dev2 = -1;
#endif
    ch->o_in = calloc(L, sizeof(size_t)); ch->o_post = calloc(L, sizeof(size_t)); ch->o_qn = calloc(L, sizeof(size_t));
    ch->o_kn = calloc(L, sizeof(size_t)); ch->o_conv = calloc(L, sizeof(size_t)); ch->o_dn = calloc(L, sizeof(size_t));
    ch->o_snk = calloc(L, sizeof(size_t));
    ch->o_ra = calloc(L, sizeof(size_t)); ch->o_rf = calloc(L, sizeof(size_t));
    ch->o_pre = calloc(L, sizeof(size_t)); ch->o_pf = calloc(L, sizeof(size_t));
    ch->t_ag = calloc(L, sizeof(void *)); ch->t_ld = calloc(L, sizeof(void *)); ch->t_lu = calloc(L, sizeof(void *));
    ch->t_sci = calloc(L, sizeof(void *)); ch->t_sco = calloc(L, sizeof(void *));
    ch->o_po = calloc(L, sizeof(size_t)); ch->o_pff = calloc(L, sizeof(size_t));
    ch->t_ab = calloc(L, sizeof(void *)); ch->t_sg = calloc(L, sizeof(void *)); ch->t_gate = calloc(L, sizeof(void *));
    ch->rgf = calloc(L, 1);
    ch->t_q = calloc(L, sizeof(void *)); ch->t_k = calloc(L, sizeof(void *)); ch->t_v = calloc(L, sizeof(void *));
    ch->t_o = calloc(L, sizeof(void *)); ch->t_dnp = calloc(L, sizeof(void *)); ch->t_dno = calloc(L, sizeof(void *)); ch->t_dnz = calloc(L, sizeof(void *));
    ch->t_shg = calloc(L, sizeof(void *)); ch->t_shu = calloc(L, sizeof(void *)); ch->t_shd = calloc(L, sizeof(void *));
    ch->rec = calloc(L, sizeof(void *)); ch->ring = calloc(L, sizeof(void *));
    ch->kc = calloc(L, sizeof(void *)); ch->vc = calloc(L, sizeof(void *));
    ch->kv_valid = calloc(L, sizeof(int)); ch->attn_ord = calloc(L, sizeof(int)); ch->kv_rows = calloc(L, sizeof(int));
    if (!ch->o_in || !ch->o_post || !ch->o_qn || !ch->o_kn || !ch->o_conv || !ch->o_dn || !ch->o_snk || !ch->t_ab || !ch->t_sg || !ch->t_gate || !ch->rgf ||
        !ch->o_ra || !ch->o_rf || !ch->o_pre || !ch->o_pf || !ch->t_ag || !ch->t_ld || !ch->t_lu ||
        !ch->t_sci || !ch->t_sco || !ch->o_po || !ch->o_pff ||
        !ch->t_q || !ch->t_k || !ch->t_v || !ch->t_o || !ch->t_dnp || !ch->t_dno || !ch->t_dnz || !ch->t_shg || !ch->t_shu || !ch->t_shd ||
        !ch->rec || !ch->ring || !ch->kc || !ch->vc || !ch->kv_valid || !ch->attn_ord || !ch->kv_rows) return NULL;
    /* the tier's matrices, every one on one device */
    /* (the accessor fills `d` before q36cc_take reads it: two statements, not one call) */
#define Q36CC_TAKE(slot, expr, what) do { int d_ = -1; ColiCudaTensor *t_ = (expr); if (!q36cc_take(ch, (slot), t_, d_, (what), i)) return NULL; } while (0)
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i];
        if (c->is_attn[i]) {
            Q36CC_TAKE(&ch->t_q[i], qt_dense_tensor(l->qth_q - 1, &d_), "q_proj");
            Q36CC_TAKE(&ch->t_k[i], qt_dense_tensor(l->qth_k - 1, &d_), "k_proj");
            Q36CC_TAKE(&ch->t_v[i], qt_dense_tensor(l->qth_v - 1, &d_), "v_proj");
            Q36CC_TAKE(&ch->t_o[i], qt_dense_tensor(l->qth_o - 1, &d_), "o_proj");
            if (c->muse || c->lfm3) Q36CC_TAKE(&ch->t_ag[i], qt_dense_tensor(l->qth_ag - 1, &d_), "the attention's gate");
        } else if (c->lfm3) {
            Q36CC_TAKE(&ch->t_sci[i], qt_dense_tensor(l->qth_scin - 1, &d_), "the conv's in_proj");
            Q36CC_TAKE(&ch->t_sco[i], qt_dense_tensor(l->qth_scout - 1, &d_), "the conv's out_proj");
        } else {
            Q36CC_TAKE(&ch->t_dnp[i], qt_dnproj_tensor(i, &d_), "the DeltaNet in_proj");
            int dz_ = -1;
            ColiCudaTensor *z_ = qt_dnproj_z_tensor(i, &dz_);
            if (z_ && !q36cc_take(ch, &ch->t_dnz[i], z_, dz_, "the DeltaNet in_proj's z", i)) return NULL;
            Q36CC_TAKE(&ch->t_dno[i], qt_dense_tensor(l->qth_dnout - 1, &d_), "the DeltaNet out_proj");
        }
        if (l->sh_I > 0) {   /* shared_inter, or a Flint dense layer's MLP */
            Q36CC_TAKE(&ch->t_shg[i], qt_dense_tensor(l->qth_shg - 1, &d_), "the shared expert's gate");
            Q36CC_TAKE(&ch->t_shu[i], qt_dense_tensor(l->qth_shu - 1, &d_), "the shared expert's up");
            Q36CC_TAKE(&ch->t_shd[i], qt_dense_tensor(l->qth_shd - 1, &d_), "the shared expert's down");
        }
        if (c->muse) {
            Q36CC_TAKE(&ch->t_ld[i], qt_dense_tensor(l->qth_ld - 1, &d_), "the projection to the experts' width");
            Q36CC_TAKE(&ch->t_lu[i], qt_dense_tensor(l->qth_lu - 1, &d_), "the projection from the experts' width");
        }
    }
    { int i = 0; Q36CC_TAKE(&ch->t_lm, qt_lmhead_tensor(&d_), "lm_head"); }
#undef Q36CC_TAKE
    ch->head = 1;
    if (!cc_init(ch->dev)) { fprintf(stderr, "[chain] qwen36: the chain's context on device %d did not come up\n", ch->dev); return NULL; }
    const char *draft = getenv("COLI_DFLASH"), *mtp = getenv("Q36_MTP");
    /* one card: the profiles' kernels (a tiled hid, sums added in place) are one card's; with more the experts' rows go
     * between the cards at their slots' places and are summed in rank order (q36cc_peer_setup) */
    ch->device_profile = cc_select_qwen36_profile((g_gguf || (g_expert_is_int4 && c->expert_gs == 64)) && !c->muse && !c->lfm3 &&
                              qt_chain_devices() <= 1 &&
                              D == 2048 && L == 40 && c->n_experts == 256 && c->topk == 8 && c->inter == 512 &&
                              c->q_heads == 16 && c->kv_heads == 2 && c->head_dim == 256 && c->k_head_dim == 256 &&
                              mux_slots <= 1 && !(draft && *draft) && !(mtp && !strcmp(mtp, "1")) &&
                              q36cc_profile_eligible(g_gguf) &&
                              (g_gguf ? q36_gguf_checkpoint_matches(&g_gg, &q36_gguf_q4_k_xl,
                                                                    checkpoint ? checkpoint->snap : NULL)
                                      : q36_checkpoint_matches(&m->S, checkpoint)));
    q36cc_end_request(ch);
    /* the parameter arena: offsets, then one upload */
    const char *norm_mode = ch->device_profile ? getenv("COLI_CUDA_NORM_PLAIN") : NULL;
    const int norm_arena = ch->device_profile && (norm_mode ? strcmp(norm_mode, "1") != 0 :
                                        (q36_device_features(ch->device_profile) & Q36_FUSED_NORM) != 0);
    size_t np = 0;
    int vh = c->dn_vheads, conv_dim = c->dn_conv_dim, convk = c->dn_convk;
    for (int i = 0; i < L; i++) {
        ch->o_in[i] = np; np += D; ch->o_post[i] = np; np += norm_arena && m->L[i].sh_gate ? 2 * (size_t)D : (size_t)D;
        if (c->lfm3) { ch->o_po[i] = np; np += D; ch->o_pff[i] = np; np += D; }
        if (c->lfm3 && !c->is_attn[i]) { ch->o_conv[i] = np; np += (size_t)conv_dim * convk; }
        else if (c->is_attn[i]) {
            if (m->L[i].qn) { ch->o_qn[i] = np; np += c->head_dim; }
            if (m->L[i].kn) { ch->o_kn[i] = np; np += c->k_head_dim; }
            if (m->L[i].sinks) { ch->o_snk[i] = np; np += c->q_heads; }
            if (c->muse) {
                ch->o_ra[i] = np; np += 2 * (size_t)D; ch->o_rf[i] = np; np += 2 * (size_t)D;
                ch->o_pre[i] = np; np += q36_eh(c); ch->o_pf[i] = np; np += D;
            }
        } else {
            ch->o_conv[i] = np; np += (size_t)conv_dim * convk;
            ch->o_dn[i] = np; np += 2 * (size_t)vh + c->dn_vdim;
        }
    }
    ch->o_final = np; np += D;
    for (int k = 0; k < g_hd_n; k++) { ch->o_hd[k] = np; np += (size_t)g_hd_width[k]; }   /* prism.hadamard's signs */
    float *arena = calloc(np, sizeof(float));
    if (!arena) { if (ch->device_profile) cc_select_qwen36_profile(0); return NULL; }
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i];
        memcpy(arena + ch->o_in[i], l->in_ln, D * sizeof(float));
        memcpy(arena + ch->o_post[i], l->post_ln, D * sizeof(float));
        if (norm_arena && l->sh_gate) memcpy(arena + ch->o_post[i] + D, l->sh_gate, D * sizeof(float));
        if (c->lfm3) {
            memcpy(arena + ch->o_po[i], l->post_op, D * sizeof(float));
            memcpy(arena + ch->o_pff[i], l->post_ffn, D * sizeof(float));
        }
        if (c->lfm3 && !c->is_attn[i]) memcpy(arena + ch->o_conv[i], l->sc_conv, (size_t)conv_dim * convk * sizeof(float));
        else if (c->is_attn[i]) {
            if (l->qn) memcpy(arena + ch->o_qn[i], l->qn, c->head_dim * sizeof(float));
            if (l->kn) memcpy(arena + ch->o_kn[i], l->kn, c->k_head_dim * sizeof(float));
            if (l->sinks) memcpy(arena + ch->o_snk[i], l->sinks, c->q_heads * sizeof(float));
            if (c->muse) {
                memcpy(arena + ch->o_ra[i], l->ra_a, D * sizeof(float)); memcpy(arena + ch->o_ra[i] + D, l->ra_b, D * sizeof(float));
                memcpy(arena + ch->o_rf[i], l->rf_a, D * sizeof(float)); memcpy(arena + ch->o_rf[i] + D, l->rf_b, D * sizeof(float));
                memcpy(arena + ch->o_pre[i], l->pre_en, q36_eh(c) * sizeof(float));
                memcpy(arena + ch->o_pf[i], l->post_fn, D * sizeof(float));
            }
        } else {
            memcpy(arena + ch->o_conv[i], l->dn_conv, (size_t)conv_dim * convk * sizeof(float));
            memcpy(arena + ch->o_dn[i], l->dn_alog, vh * sizeof(float));
            memcpy(arena + ch->o_dn[i] + vh, l->dn_dtbias, vh * sizeof(float));
            memcpy(arena + ch->o_dn[i] + 2 * vh, l->dn_norm, c->dn_vdim * sizeof(float));
        }
    }
    memcpy(arena + ch->o_final, m->final_norm, D * sizeof(float));
    for (int k = 0; k < g_hd_n; k++) memcpy(arena + ch->o_hd[k], g_hd_sign[k], (size_t)g_hd_width[k] * sizeof(float));
    ch->prm = cc_buf(np * sizeof(float), CC_DEV);
    int ok = ch->prm && cc_begin() && cc_write(ch->prm, 0, arena, np * sizeof(float)) && cc_submit(1);
    free(arena);
    /* the chain's own tensors and the DeltaNet state */
    size_t own = 0;
    for (int i = 0; i < L && ok; i++) {
        Layer *l = &m->L[i];
        if (!c->is_attn[i] && c->lfm3) {   /* LFM3's conv: its ring (and the one cell of recurrence it does not have) */
            ch->rec[i] = cc_buf(q36_rec_cells(c) * sizeof(float), CC_DEV);
            ch->ring[i] = ch->rec[i] ? cc_buf((size_t)conv_dim * (convk - 1) * sizeof(float), CC_DEV) : NULL;
            ok = ch->rec[i] && ch->ring[i];
        } else if (!c->is_attn[i]) {
            float *ab = malloc((size_t)2 * vh * D * sizeof(float));
            if (!ab) { ok = 0; break; }
            memcpy(ab, l->dn_b, (size_t)vh * D * sizeof(float));
            memcpy(ab + (size_t)vh * D, l->dn_a, (size_t)vh * D * sizeof(float));
            ch->t_ab[i] = q36cc_f32_tensor(ch->dev, ab, D, 2 * vh);
            free(ab);
            own += (size_t)2 * vh * D * 4;
            ch->rec[i] = ch->t_ab[i] ? cc_buf((size_t)vh * c->dn_kdim * c->dn_vdim * sizeof(float), CC_DEV) : NULL;
            ch->ring[i] = ch->rec[i] ? cc_buf((size_t)conv_dim * (convk - 1) * sizeof(float), CC_DEV) : NULL;
            ok = ch->t_ab[i] && ch->rec[i] && ch->ring[i];
        } else ch->attn_ord[i] = ch->n_attn++;
        if (ok && c->n_experts > 0 && !q36_dense_l(c, i)) {
            /* the router and the shared expert's gate row read the same rows: where both are f32, one
             * matrix of E + 1 rows and one GEMV a layer (Qwen3.6-35B UD-Q4_K_M: 40 launches of about
             * 3 us a decode token fewer); COLI_CUDA_CHAIN_ROUTER_GATE=0 keeps two */
            const char *rge = getenv("COLI_CUDA_CHAIN_ROUTER_GATE");
            if (!(rge && *rge == '0') && !c->muse && l->sh_gate && l->sh_I > 0 && !l->gate.q && l->gate.w &&
                l->gate.I == D && l->gate.O == c->n_experts) {
                float *rg = malloc((size_t)(l->gate.O + 1) * D * sizeof(float));
                if (rg) {
                    memcpy(rg, l->gate.w, (size_t)l->gate.O * D * sizeof(float));
                    memcpy(rg + (size_t)l->gate.O * D, l->sh_gate, (size_t)D * sizeof(float));
                    ch->t_gate[i] = q36cc_f32_tensor(ch->dev, rg, D, l->gate.O + 1);
                    free(rg);
                    ch->rgf[i] = ch->t_gate[i] != NULL;
                }
            }
            if (!ch->t_gate[i]) ch->t_gate[i] = q36cc_qw_tensor(ch->dev, &l->gate);
            ok = ch->t_gate[i] != NULL; own += (size_t)l->gate.I * (l->gate.O + ch->rgf[i]) * (l->gate.q ? 1 : 4);
        }
        if (ok && l->sh_gate && l->sh_I > 0) { ch->t_sg[i] = q36cc_f32_tensor(ch->dev, l->sh_gate, D, 1); ok = ch->t_sg[i] != NULL; own += (size_t)D * 4; }
    }
    if (!ok) {
        fprintf(stderr, "[chain] qwen36: device memory for the chain's parameters refused; the per-matrix path\n");
        q36cc_free_own(ch, m);
        if (ch->device_profile) cc_select_qwen36_profile(0);
        return NULL;
    }
    ch->n = L;
    ch->dn_where = Q36CC_HOST; ch->host_zero = 0;
    { const char *e = getenv("COLI_CUDA_CHAIN_FAULT"); ch->fault_at = e && *e ? strtoull(e, NULL, 10) : 0; }
    ch->ok = 1;
    ch->dm_on = q36cc_dm_able(ch, m);
#ifdef COLI_SYCL
    if (ch->split) q36cc_head_setup(ch, m);
#endif
    if (ch->dm_on) fprintf(stderr, "[chain] qwen36: a decode step's routed experts in the frame (the tier's residents by address, "
                                   "format %d%s, group %d; " COLI_GPU_SW "_CHAIN_MOE=0: the host's step)\n", ch->dm_fmt,
                                   ch->dm_fmt >= 100 ? " (a GGUF's blocks, by layer)" : "", ch->dm_gs);
    fprintf(stderr, "[chain] qwen36: %d layers on " COLI_GPU_DEVICE " %d (%d attention), lm_head too; %.1f MiB of parameters, "
                    "%.1f MiB of router, b|a and gate rows, %.0f MB of DeltaNet state\n",
            L, ch->dev, ch->n_attn, np * 4 / 1048576.0, own / 1048576.0,
            (double)(L - ch->n_attn) * ((double)vh * c->dn_kdim * c->dn_vdim + (double)conv_dim * (convk - 1)) * 4 / 1e6);
    if (norm_arena) fprintf(stderr, "[chain] qwen36: %s\n", cc_ew_norm_ready() ? "a residual sum and the norm after it in one launch (ew_norm)"
                                                                : "a residual sum and the norm after it in two launches (an older DLL: no ew_norm)");
    if (ch->device_profile && !q36_has_request_rules(ch->device_profile)) fprintf(stderr, "[chain] qwen36: %s\n", q36cc_shared_swiglu(ch) ? "the shared expert's gate, up and SwiGLU in one launch (matmul_swiglu)"
                                                                  : "the shared expert's gate, up and SwiGLU in three launches");
    return ch;
}

/* the scratch buffers for `rows` rows */
/* prism.hadamard (qwen36.c q36_hd_row): a matrix the file rotated reads its input rows rotated, into ch->hdx first;
 * any other is cc_matmul. w: the host's matrix the tensor holds (NULL: never rotated). */
static int q36cc_hd_in(Q36CChain *ch, const QW *w, CcBuf *x, size_t xo, int n) {
    int k = 0;
    while (k < g_hd_n && g_hd_width[k] != w->I) k++;
    if (k == g_hd_n || !ch->hdx || (size_t)n * w->I * sizeof(float) > cc_bytes(ch->hdx)) return 0;
    CcHadamard p = {n, w->I, g_hd_block, w->hd_rep, w->hd_nk, (int)xo, 0, (int)ch->o_hd[k], 1.f / sqrtf((float)g_hd_block)};
    return cc_hadamard(x, ch->prm, ch->hdx, &p);
}
static int q36cc_mm(Q36CChain *ch, ColiCudaTensor *t, const QW *w, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int n) {
    if (!w || !w->hd) return cc_matmul(t, x, xo, y, yo, n);
    return q36cc_hd_in(ch, w, x, xo, n) && cc_matmul(t, ch->hdx, 0, y, yo, n);
}
static int q36cc_bufs(Q36CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int D = c->hidden, H = c->q_heads, KV = c->kv_heads, hd = c->head_dim;
    int qo = H * c->q_head_dim, kvo = KV * c->k_head_dim, vd = c->dn_vheads * c->dn_vdim;
    int E = c->n_experts > 0 ? c->n_experts : 1, SI = c->shared_inter > 0 ? c->shared_inter : 1;
    if (c->dense_layer && c->dense_inter > SI) SI = c->dense_inter;   /* Flint's dense layers: a wider MLP */
    size_t r = (size_t)rows, F = sizeof(float);
    /* the routed sum's rows: the experts' width (Muse Spark's latent), at least the hidden */
    const size_t RW = (size_t)(q36_eh(c) > D ? q36_eh(c) : D), LT = (size_t)q36_eh(c), AG = (size_t)H * hd;
    int ok = cc_reserve(&ch->x, r * D * F, CC_DEV) && cc_reserve(&ch->nrm, r * D * F, CC_DEV) && cc_reserve(&ch->tmp, r * D * F, CC_DEV) &&
             cc_reserve(&ch->q, r * qo * F, CC_DEV) && cc_reserve(&ch->k, r * kvo * F, CC_DEV) && cc_reserve(&ch->v, r * kvo * F, CC_DEV) &&
             cc_reserve(&ch->ctx, r * H * hd * F, CC_DEV) && cc_reserve(&ch->qkvz, r * (c->dn_conv_dim + vd) * F, CC_DEV) &&
             cc_reserve(&ch->ab, r * 2 * c->dn_vheads * F, CC_DEV) && cc_reserve(&ch->cv, r * c->dn_conv_dim * F, CC_DEV) &&
             cc_reserve(&ch->dny, r * vd * F, CC_DEV) && cc_reserve(&ch->h2, r * D * F, CC_DEV) && cc_reserve(&ch->lg, r * (E + 1) * F, CC_DEV) &&
             cc_reserve(&ch->gs, r * SI * F, CC_DEV) && cc_reserve(&ch->us, r * SI * F, CC_DEV) && cc_reserve(&ch->hs, r * SI * F, CC_DEV) &&
             cc_reserve(&ch->ds, r * D * F, CC_DEV) && cc_reserve(&ch->sgd, r * F, CC_DEV) && cc_reserve(&ch->fin, D * F, CC_DEV) &&
             cc_reserve(&ch->h2d, r * D * F, CC_DOWN) && cc_reserve(&ch->lgd, r * E * F, CC_DOWN) &&
             cc_reserve(&ch->kvd, (size_t)(ch->n_attn ? ch->n_attn : 1) * 2 * r * kvo * F, CC_DOWN) &&
             cc_reserve(&ch->out, (size_t)c->vocab * F, CC_DEV) && cc_reserve(&ch->outd, (size_t)c->vocab * F, CC_DOWN) &&
             cc_reserve(&ch->routed, r * RW * F, CC_UP) &&
             cc_reserve(&ch->cs, r * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP) &&
             cc_reserve(&ch->csd, r * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_DEV);
    if (ok && c->muse)   /* Muse Spark's alone: the attention gate's rows, the experts' input rows */
        ok = cc_reserve(&ch->agb, r * AG * F, CC_DEV) && cc_reserve(&ch->lat, r * LT * F, CC_DEV) && cc_reserve(&ch->latd, r * LT * F, CC_DOWN);
    /* LFM3's: a conv's B | C | x rows, the heads' gate logits, the sliding layers' RoPE table beside the full ones' */
    if (ok && c->lfm3)
        ok = cc_reserve(&ch->qkvz, r * 3 * D * F, CC_DEV) && cc_reserve(&ch->agb, r * H * F, CC_DEV) &&
             cc_reserve(&ch->cs, 2 * r * c->rotary_dim * F, CC_UP) && cc_reserve(&ch->csd, 2 * r * c->rotary_dim * F, CC_DEV);
    if (ok && g_hd_block) {   /* prism.hadamard: a rotated input, as wide as the widest sign vector */
        int wmax = 0;
        for (int k = 0; k < g_hd_n; k++) if (g_hd_width[k] > wmax) wmax = g_hd_width[k];
        ok = cc_reserve(&ch->hdx, r * (size_t)wmax * F, CC_DEV);
    }
    if (ok && m->kv_ring && cc_attn_wr_ready())   /* the device's rings: a long step's window, linear */
        ok = cc_reserve(&ch->kg, (r + c->window) * kvo * q36cc_kves(), CC_DEV) && cc_reserve(&ch->vg, (r + c->window) * kvo * q36cc_kves(), CC_DEV);
    if (ok && cc_pick_rows_ready())
        ok = cc_reserve(&ch->gpick, (size_t)Q36_SPEC_ROWS * 8, CC_DOWN);
    return ok;
}
/* n of the host's K or V elements from idx (q36_kv_es() bytes each, q36_kv16) into a mirror at
 * element offset at: a float16 mirror takes the host's halves as they are (at and n even), a
 * float32 one the floats they hold */
static int q36cc_kv_up(CcBuf *dst, size_t at, const void *base, int64_t idx, size_t n) {
    if (q36cc_kvh()) return cc_write(dst, at / 2, (const uint16_t *)base + idx, n * 2);
    if (!q36_kv16()) return cc_write(dst, at, (const float *)base + idx, n * sizeof(float));
    float *f = malloc(n * sizeof(float));
    if (!f) return 0;
    kv16_unpack(f, (const uint16_t *)base + idx, (int64_t)n);
    int ok = cc_write(dst, at, f, n * sizeof(float));   /* a pageable source is staged before it returns */
    free(f);
    return ok;
}
/* A sliding layer's ring (q36_kv_rows) on the device too, where the backend's attention
 * reads one (cc_attn_wr; an older backend: a mirror of the cache's length, filled from the
 * host's ring): position t in row t % ring on both sides. 0 for a full layer. */
static int q36cc_ring(Model *m, int i) { return cc_attn_wr_ready() && q36_kv_rows(m, i) != m->max_t ? m->kv_ring : 0; }
static int q36cc_kv_owner(Model *m, int i) {
#ifdef COLI_SYCL
    if (g_q36_layout.devices) {
        int idx = 0;
        for (int j = 0; j < i; ++j) idx += !!m->c.is_attn[j];
        return q36_layout_owner(&g_q36_layout, idx);
    }
#endif
    (void)m; (void)i;
    return 0;
}
static CcBuf *q36cc_kv_alloc(Model *m, int i, size_t bytes) {
#ifdef COLI_SYCL
    if (g_q36_layout.devices) {
        const int owner = q36cc_kv_owner(m, i);
        CcBuf *b = g_q36_layout.devices == 1 && owner == 0 ? cc_buf(bytes, CC_DEV) :
                   cc_sycl_kv_buf(bytes, owner);
        if (b) fprintf(stderr, "[kv] layer=%d owner=%d bytes=%zu\n", i, owner, bytes);
        return b;
    }
#endif
    (void)m; (void)i;
    return cc_buf(bytes, CC_DEV);
}
#define Q36CC_CONV_ROWS 2048
static int q36cc_exact_cap(Q36CChain *ch, Model *m, int upto);
/* Reallocate at the host capacity (or what the plan holds, q36cc_exact_cap; upto the positions the step reaches).
 * The caller reloads valid KV rows after a resize. */
static int q36cc_mirror_exact(Q36CChain *ch, Model *m, int upto) {
    Cfg *c = &m->c; int KV = c->kv_heads;
    const int cap = q36cc_exact_cap(ch, m, upto);
    if (ch->cap != cap) {
        for (int i = 0; i < c->n_layers; i++) {
            if (!c->is_attn[i]) continue;
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL;
            ch->kv_valid[i] = 0;
            int R = q36cc_ring(m, i);
            ch->kv_rows[i] = R ? R : cap;
            size_t bytes = (size_t)KV * ch->kv_rows[i] * c->k_head_dim * q36cc_kves();
            ch->kc[i] = q36cc_kv_alloc(m, i, bytes);
            ch->vc[i] = q36cc_kv_alloc(m, i, bytes);
            if (!ch->kc[i] || !ch->vc[i]) { ch->cap = 0; return 0; }
            /* the tensor cores' attention reads whole blocks of keys and masks the window's
             * outside: in a ring those rows are other positions', or never written */
            if (R && (!cc_zero(ch->kc[i], 0, bytes / sizeof(float)) || !cc_zero(ch->vc[i], 0, bytes / sizeof(float)))) { ch->cap = 0; return 0; }
        }
        ch->cap = cap;
    }
    return 1;
}
static void q36cc_room_from_tier(Q36CChain *ch, size_t need);
static size_t q36cc_mirror_held(Q36CChain *ch, Model *m);
static size_t q36cc_row_bytes(const Model *m);
static int q36cc_rows_max(Q36CChain *ch, Model *m);
/* The room planned mirrors take at first where the tier gave part of the mirrors' room to its experts so that every
 * one fits (qt_mirror_room): that room, and at most what leaves the device a prompt chunk of the chain's rows (the
 * scratch not yet held) and a margin beside it, `own` the bytes the mirrors being planned hold now; (size_t)-1, the
 * whole context's. The room alone left Qwen3.6-35B-A3B Q4_K_M at the 128K default on an RTX PRO 4000 too little
 * beside a whole context's mirror for a 2670-token prompt's 1.17 GB of chunk: the prompt on the per-matrix path at
 * 128 tok/s. */
static size_t q36cc_plan_room(Q36CChain *ch, Model *m, size_t own) {
    size_t room = qt_mirror_room(), fr = 0, tot = 0;
    if (room == (size_t)-1 || !coli_cuda_mem_info(ch->dev, &fr, &tot)) return room;
    const size_t row = q36cc_row_bytes(m), rows = (size_t)q36cc_rows_max(ch, m);
    const size_t chunk = rows * row, held = (size_t)ch->rows * row;
    const size_t floor = (chunk > held ? chunk - held : 0) + ((size_t)256 << 20), av = fr + own;
    if (av <= floor) return 0;
    return av - floor < room ? av - floor : room;
}
/* The positions planned mirrors take (coli_kv_plan): `top`, or the ones q36cc_plan_room holds and at least `need`
 * and an eighth more; past them they grow an eighth more at a time, the room taken back from the tier
 * (q36cc_room_from_tier, q36cc_conv_room). */
static int q36cc_plan_cap(Q36CChain *ch, Model *m, int top, int need, size_t own) {
    const size_t room = q36cc_plan_room(ch, m, own);
    if (room == (size_t)-1 || q36cc_mirror_at(m, top) <= room) return top;
    int fit = 0;
    for (int t = 1024; t <= top; t += 1024) { if (q36cc_mirror_at(m, t) > room) break; fit = t; }
    int grow = need + (need / 8 > 1024 ? need / 8 : 1024);
    grow = (grow + 1023) / 1024 * 1024;
    int cap = fit > grow ? fit : grow;
    if (cap > top) cap = top;
    if (!ch->plan_said && cap < top) {
        ch->plan_said = 1;
        fprintf(stderr, "[chain] qwen36: the KV mirrors planned for %d of the %d positions (%.2f GB, beside every expert and a "
                        "%d-row prompt chunk); past them they grow by taking experts back\n",
                cap, top, q36cc_mirror_at(m, cap) / 1e9, q36cc_rows_max(ch, m));
    }
    return cap;
}
/* The exact mirror's positions (a chain without the prompt cache: a card without a profile): the host's capacity, or
 * where the tier took part of the mirrors' room for its experts what the plan holds (q36cc_plan_cap) and at least the
 * step's positions, a mirror that holds them already kept. The host's capacity alone held Qwen3.6-35B-A3B Q4_K_M's
 * whole 128K context (2.68 GB) on an RTX PRO 4000 with 0.03 GB left: a 2670-token prompt's chunk refused, the prompt
 * on the per-matrix path at 129 tok/s. */
static int q36cc_exact_cap(Q36CChain *ch, Model *m, int upto) {
    if (!coli_kv_plan() || qt_mirror_room() == (size_t)-1) return m->kv_cap;
    int need = upto > Q36CC_CONV_ROWS ? upto : Q36CC_CONV_ROWS;
    if (need > m->kv_cap) need = m->kv_cap;
    if (ch->cap >= need && ch->cap <= m->kv_cap) return ch->cap;
    return q36cc_plan_cap(ch, m, m->kv_cap, need, q36cc_mirror_held(ch, m));
}
/* upto: the positions the step reaches (0: none yet) */
static int q36cc_mirror(Q36CChain *ch, Model *m, int upto) {
    if (!q36cc_prompt_cache_enabled(ch)) return q36cc_mirror_exact(ch, m, upto);
    /* the host's capacity, or where the tier took part of the mirrors' room for its experts (q36cc_plan_cap) the
     * positions the step reaches: planned, the host holds the whole context from the first request */
    int hold = m->kv_cap;
    if (coli_kv_plan() && qt_mirror_room() != (size_t)-1) {
        hold = upto > Q36CC_CONV_ROWS ? upto : Q36CC_CONV_ROWS;
        if (hold > m->kv_cap) hold = m->kv_cap;
    }
    if (ch->cap > 0 && ch->host_cap == m->kv_cap && ch->cap >= hold) return 1;
    Cfg *c = &m->c; int KV = c->kv_heads, hd = c->k_head_dim;
    const int top = q36_cache_target() > m->kv_cap ? q36_cache_target() : m->kv_cap;
    int need = hold > Q36CC_CONV_ROWS ? hold : Q36CC_CONV_ROWS;
    if (need > top) need = top;
    int cap = ch->cap;
    /* planned: the whole context at the first, never grown (coli_kv_plan.h), unless the tier took part of the mirrors'
     * room for every expert (q36cc_plan_cap) */
    if (cap < need && coli_kv_plan()) cap = q36cc_plan_cap(ch, m, top, need, q36cc_mirror_held(ch, m));
    if (cap < need) {
        cap = need + (need / 8 > 1024 ? need / 8 : 1024);
        cap = (cap + 1023) / 1024 * 1024;
        if (cap > top) cap = top;
    }
    {   /* a mirror past the tier's room for it: what the device lacks from the tier */
        size_t want = q36cc_mirror_at(m, cap), held = 0;
        for (int i = 0; i < c->n_layers; i++) if (c->is_attn[i] && ch->kc[i] && q36cc_kv_owner(m, i) == 0) held += 2 * cc_bytes(ch->kc[i]);
        if (want > held) q36cc_room_from_tier(ch, want - held + ((size_t)256 << 20));
    }
    CcBuf *old[256]; int n_old = 0, in_f = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->is_attn[i]) continue;
        int R = q36cc_ring(m, i), rows = R ? R : cap;
        if (ch->kc[i] && ch->vc[i] && ch->kv_rows[i] == rows) continue;
        size_t bytes = (size_t)KV * rows * hd * q36cc_kves();
        CcBuf *kc = q36cc_kv_alloc(m, i, bytes), *vc = q36cc_kv_alloc(m, i, bytes);
        if ((!kc || !vc) && n_old > 0) {
            cc_free(kc); cc_free(vc);
            if (in_f) { if (!cc_submit(1)) { while (n_old > 0) cc_free(old[--n_old]); ch->cap = 0; return 0; } in_f = 0; }
            while (n_old > 0) cc_free(old[--n_old]);
            kc = q36cc_kv_alloc(m, i, bytes); vc = q36cc_kv_alloc(m, i, bytes);
        }
        if (!kc || !vc) {
            cc_free(kc); cc_free(vc);
            if (in_f) cc_submit(1);
            while (n_old > 0) cc_free(old[--n_old]);
            ch->cap = 0; return 0;
        }
        int valid = !R && ch->kc[i] && ch->vc[i] ? ch->kv_valid[i] : 0, ostride = ch->kv_rows[i];
        if (valid > ostride) valid = ostride;
        if (valid > rows) valid = rows;
        int ok = 1;
        /* the tensor cores' attention reads whole blocks of keys and masks the window's
         * outside: in a ring those rows are other positions', or never written */
        if (R) ok = cc_zero(kc, 0, bytes / sizeof(float)) && cc_zero(vc, 0, bytes / sizeof(float));
        else if (valid > 0) {
            CcRegion rk[64], rv[64];
            for (int h = 0; h < KV; h++)
                rk[h] = rv[h] = (CcRegion){(size_t)h * rows * hd, (size_t)h * ostride * hd, (size_t)valid * hd};
            if (!in_f) { ok = cc_begin(); in_f = ok; }
            ok = ok && q36cc_kv_copy(kc, ch->kc[i], rk, KV) && q36cc_kv_copy(vc, ch->vc[i], rv, KV);
        }
        if (ch->kc[i]) old[n_old++] = ch->kc[i];
        if (ch->vc[i]) old[n_old++] = ch->vc[i];
        ch->kc[i] = kc; ch->vc[i] = vc;
        ch->kv_valid[i] = ok ? valid : 0;
        ch->kv_rows[i] = rows;
        if (!ok) {
            if (in_f) cc_submit(1);
            while (n_old > 0) cc_free(old[--n_old]);
            ch->cap = 0; return 0;
        }
    }
    if (in_f && !cc_submit(1)) {
        while (n_old > 0) cc_free(old[--n_old]);
        for (int i = 0; i < c->n_layers; i++) ch->kv_valid[i] = 0;
        ch->cap = 0; return 0;
    }
    while (n_old > 0) cc_free(old[--n_old]);
    ch->cap = cap; ch->host_cap = m->kv_cap;
    return 1;
}
static int q36cc_scratch(Q36CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int D = q36_eh(c) > c->hidden ? q36_eh(c) : c->hidden;   /* the routed sum's width */
    if (ch->pend_books && rows > ch->rows) q36cc_dm_flush_books(ch, m);
    if (!q36cc_bufs(ch, m, rows)) return 0;
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, (size_t)rows * D * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}

/* ---- state between the host and the device ----------------------------------- */
static int q36cc_sync_one(Model *m, Q36CChain *ch) {
    if (ch && ch->pend_books) q36cc_dm_flush_books(ch, m);
    if (!ch || !ch->ok || ch->dn_where != Q36CC_DEV) return 1;
    Cfg *c = &m->c;
    size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int ok = 1;
    for (int i = 0; i < c->n_layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(ch->rec[i], 0, m->DN_rec[i], nr * sizeof(float)) &&
             cc_read(ch->ring[i], 0, m->DN_conv[i], nc * sizeof(float));
    }
    if (ok) ch->dn_where = Q36CC_BOTH;
    return ok;
}
/* The host's DeltaNet state brought up to date (before anything reads it there). */
static void q36cc_sync_host(Model *m) {
    if (!q36cc_sync_one(m, q36cc_of(m))) q36cc_recover(m, m->kv_len);
}
/* The host wrote its DeltaNet state (zero: reset_recurrent's zeros). */
static void q36cc_host_wrote(Model *m, int zero) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok) return;
    q36cc_dm_flush_books(ch, m);
    ch->dn_where = Q36CC_HOST; ch->host_zero = zero; ch->snap_valid = 0;
    if (zero && ch->kv_valid) for (int i = 0; i < m->c.n_layers; i++) ch->kv_valid[i] = 0;
}
/* A CPU step from pos_base: the host state current before it, the device's stale after. */
static void q36cc_cpu_step(Model *m, int pos_base) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok) return;
    if (!q36cc_sync_one(m, ch)) { q36cc_recover(m, m->kv_len); return; }
    ch->dn_where = Q36CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    for (int i = 0; i < m->c.n_layers; i++) if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
}
/* ---- several conversations (KV_SLOTS > 1, serve_mux): qwen36_chain.h's scheme --------
 * Each conversation's state in a place on the card while there is room (COLI_VK_CHAIN_MUX
 * caps the places beside the chain's own), its mirrors sized to its length; the held one's
 * place is the chain's own fields; a decode step runs every row whose conversation has a
 * place in one forward (q36cc_mux_step). */
static int q36cc_pool_ok(Q36CChain *ch) { return ch && ch->ok && !ch->failed && g_q36_mux_slots > 1; }
static void q36cc_conv_save(Q36CChain *ch) {
    if (!ch->conv || ch->conv_cur < 0) return;
    Q36ccConv *v = &ch->conv[ch->conv_cur];
    v->rec = ch->rec; v->ring = ch->ring; v->kc = ch->kc; v->vc = ch->vc; v->kv_valid = ch->kv_valid;
    v->kv_rows = ch->kv_rows; v->dn_where = ch->dn_where; v->host_zero = ch->host_zero; v->cap = ch->cap;
}
static void q36cc_conv_load(Q36CChain *ch, int k) {
    Q36ccConv *v = &ch->conv[k];
    ch->rec = v->rec; ch->ring = v->ring; ch->kc = v->kc; ch->vc = v->vc; ch->kv_valid = v->kv_valid;
    ch->kv_rows = v->kv_rows; ch->dn_where = v->dn_where; ch->host_zero = v->host_zero; ch->cap = v->cap;
    ch->snap_valid = 0; ch->conv_cur = k;
}
static int q36cc_conv_down(Q36CChain *ch, Model *m, Q36ccConv *v) {
    if (v->slot < 0 || v->dn_where != Q36CC_DEV) return 1;
    Cfg *c = &m->c;
    float **rec = v->slot == g_q36_mux_cur ? m->DN_rec : g_q36_mux_seq[v->slot].DN_rec;
    float **cv = v->slot == g_q36_mux_cur ? m->DN_conv : g_q36_mux_seq[v->slot].DN_conv;
    size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int ok = rec && cv;
    for (int i = 0; i < c->n_layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(v->rec[i], 0, rec[i], nr * sizeof(float)) && cc_read(v->ring[i], 0, cv[i], nc * sizeof(float));
    }
    if (ok) v->dn_where = Q36CC_BOTH;
    return ok;
}
static void q36cc_conv_free(Model *m, Q36ccConv *v) {
    for (int i = 0; i < m->c.n_layers; i++) {
        if (v->rec) cc_free(v->rec[i]); if (v->ring) cc_free(v->ring[i]);
        if (v->kc) cc_free(v->kc[i]); if (v->vc) cc_free(v->vc[i]);
    }
    free(v->rec); free(v->ring); free(v->kc); free(v->vc); free(v->kv_valid); free(v->kv_rows);
    memset(v, 0, sizeof *v); v->slot = -1;
}
static size_t q36cc_conv_kv_bytes(Model *m, int cap) {
#ifdef COLI_SYCL
    if (g_q36_layout.devices) return q36_layout_bytes(&g_q36_layout, cap, 0);
#endif
    Cfg *c = &m->c; size_t b = 0;
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_attn[i]) b += 2 * (size_t)c->kv_heads * (q36cc_ring(m, i) ? m->kv_ring : cap) * c->k_head_dim * q36cc_kves();
    return b;
}
static size_t q36cc_free_bytes(Q36CChain *ch) { size_t fr = 0, tot = 0; coli_cuda_mem_info(ch->dev, &fr, &tot); return fr; }
/* the free memory as a growing place sees it: COLI_CUDA_TEST_CONV_ROOM_MB=n holds it at n MiB (tests) */
static size_t q36cc_conv_avail(Q36CChain *ch) {
    static long long cap = -2;
    if (cap == -2) { const char *e = getenv("COLI_CUDA_TEST_CONV_ROOM_MB"); cap = e && *e ? atoll(e) : -1; }
    const size_t fr = q36cc_free_bytes(ch);
    return cap >= 0 && fr > ((size_t)cap << 20) ? (size_t)cap << 20 : fr;
}
/* a tensor's device address, for the tier's give-back by page */
static int q36cc_tensor_addr(const ColiCudaTensor *t, uintptr_t *at) {
    const void *w; const float *sc;
    if (!cc_tensor_dev(t, &w, &sc, NULL) || !w) return 0;
    *at = (uintptr_t)w;
    return 1;
}
/* the device's free memory up to `need`, from the expert tier where it lacks: what the driver
 * releases is measured again after each give-back (a few rounds, while each frees something) */
static void q36cc_room_from_tier(Q36CChain *ch, size_t need) {
    for (int round = 0; round < 4; round++) {
        const size_t fr = q36cc_free_bytes(ch);
        if (fr >= need || !qt_chain_give_back(need - fr, q36cc_tensor_addr)) return;
    }
}
/* the room the planned places past the chain's own take (q36_places_plan), out of the expert budget: sized from
 * the room the trunk and every expert leave on the card when the tier places it (qt_reserve_fn; before the tier
 * starts the backend has no device to ask, and the trunk's room is never theirs: the 27B's 8 places of 1.15 GiB,
 * taken from the whole free memory, left a shared expert's gate off the card and the chain off, 1.1 tok/s; nor the
 * experts': places no conversation had opened took two thirds of a 16 GB card's, #3247). All of that room but, for
 * a dense model, 1 GiB for the prompts' buffers. */
static Model *g_q36cc_plan_model;
#ifndef Q36_PROMPT_ROOM_ROWS
#define Q36_PROMPT_ROOM_ROWS 2048   /* the prompt chunks' rows a card short of its experts keeps room for (q36c_places_bytes) */
#endif
#ifdef COLI_SYCL
/* The 35B FP16 mirror at the longest YaRN window takes 19.26 GiB.
 * Above three quarters of a 24 GiB B60, keep the prompt workspace
 * small. Use the same default at tier startup and on the first frame. */
static int q36cc_sycl_default_rows(Model *m) {
    return g_q36_yarn && (size_t)q36_cache_target() * 20480 > (18ull << 30) ? 1024 : 4096;
}
#endif
static size_t q36cc_places_reserve(size_t room, int experts) {
    size_t b = 0;
    const size_t gib = (size_t)1 << 30;
#ifdef COLI_SYCL
    /* The fixed INT4 arena cannot return slots to a growing chain (qt_chain_give_back).
     * On the chain device, budget a prompt chunk before sizing it. The tier already
     * sets aside KV and 1 GiB separately. Experts outside the arena stay in RAM. */
    if (experts && g_q36cc_plan_model && g_q36_mux_slots == 1 && !g_gguf &&
        g_expert_is_int4 && coli_kv_plan()) {
        const char *gb = getenv("CUDA_EXPERT_GB");
        const int rows = q36cc_rows_env();
        if (!(gb && atof(gb) > 0)) {
            Model *m = g_q36cc_plan_model;
            size_t n = rows ? rows : q36cc_sycl_default_rows(m);
            /* A replacement and its predecessor can coexist until the frame
             * drains. Also leave 640 MiB for setup and allocation variance.
             * With 4096 rows this leaves the margin of the 14.5 GiB control
             * at 262144 positions. Admission still checks live free memory. */
            b = 2 * n * q36cc_row_bytes(m) + ((size_t)640 << 20);
        }
    }
#endif
    if (g_q36cc_plan_model && g_q36_mux_slots > 1 && coli_kv_plan())
    {
        q36_places_plan(g_q36cc_plan_model, q36cc_kves(), experts ? 2 * room : (room > gib ? 2 * (room - gib) : 0), &b);
        /* a card short of its experts: room for prompt chunks of 2048 rows and more (q36cc_rows_max: half of what the
         * staging leaves), as in q36c_places_bytes; the experts' room alone left 1024 (Qwen3.6 Q4_K_M, 15 GB free,
         * --kv-slots 8: a 13221-token prompt at 1207 tok/s against v2.3.0's 2336 with 4096) */
        if (experts && !room) b += 2 * (size_t)Q36_PROMPT_ROOM_ROWS * q36cc_row_bytes(g_q36cc_plan_model) + ((size_t)256 << 20);
    }
    return b;
}
static void q36cc_places_plan_at_tier(Model *m) {
    g_q36cc_plan_model = m;
    qt_reserve_fn(q36cc_places_reserve);
}
/* room for `bytes` more (and 512 MiB): the least recently used places' KV mirrors go first */
static int q36cc_conv_room(Q36CChain *ch, Model *m, int keep, size_t bytes) {
    const size_t margin = (size_t)512 << 20;
    while (q36cc_conv_avail(ch) < bytes + margin) {
        int k = -1;
        for (int j = 0; j < ch->nconv; j++) {
            Q36ccConv *v = &ch->conv[j];
            if (j == keep || v->used == ch->conv_clock || !v->cap || j == ch->conv_cur) continue;
            if (k < 0 || v->used < ch->conv[k].used) k = j;
        }
        if (k < 0 || coli_kv_plan()) {   /* no other place's mirrors left to take (planned: none taken): the expert tier's memory */
            if (q36cc_conv_avail(ch) < bytes + margin) q36cc_room_from_tier(ch, bytes + margin);
            return q36cc_conv_avail(ch) >= bytes + margin;
        }
        Q36ccConv *v = &ch->conv[k];
        for (int i = 0; i < m->c.n_layers; i++) {
            if (!m->c.is_attn[i] || q36cc_ring(m, i)) continue;
            cc_free(v->kc[i]); cc_free(v->vc[i]); v->kc[i] = v->vc[i] = NULL; v->kv_valid[i] = 0; v->kv_rows[i] = 0;
        }
        v->cap = 0;
    }
    return 1;
}
static int q36cc_conv_grow(Q36CChain *ch, Model *m, int k, int need) {
    Q36ccConv *v = &ch->conv[k];
    if (v->cap >= need) return 1;
    Cfg *c = &m->c; int KV = c->kv_heads, kvd = c->k_head_dim;
    int cap = v->cap ? 2 * v->cap : Q36CC_CONV_ROWS;
    if (cap < need) cap = (need + 1023) / 1024 * 1024;
    if (cap > m->kv_cap || coli_kv_plan()) cap = m->kv_cap;   /* planned: the whole context at once */
    if (coli_kv_plan()) cap = q36cc_plan_cap(ch, m, m->kv_cap, need, q36cc_conv_kv_bytes(m, v->cap));   /* or what it plans */
    if (cap < need) return 0;
    if (!q36cc_conv_room(ch, m, k, q36cc_conv_kv_bytes(m, cap) - q36cc_conv_kv_bytes(m, v->cap))) return 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->is_attn[i]) continue;
        int R = q36cc_ring(m, i);
        if (R && v->kc[i]) continue;   /* a ring keeps its rows */
        int rows = R ? R : cap;
        size_t bytes = (size_t)KV * rows * kvd * q36cc_kves();
        cc_free(v->kc[i]); cc_free(v->vc[i]);
        v->kc[i] = cc_buf(bytes, CC_DEV); v->vc[i] = cc_buf(bytes, CC_DEV);
        v->kv_valid[i] = 0; v->kv_rows[i] = rows;
        if (!v->kc[i] || !v->vc[i]) { v->cap = 0; return 0; }
        /* the tensor cores' attention reads whole blocks of a ring (q36cc_mirror) */
        if (R && (!cc_zero(v->kc[i], 0, bytes / sizeof(float)) || !cc_zero(v->vc[i], 0, bytes / sizeof(float)))) { v->cap = 0; return 0; }
    }
    v->cap = cap;
    return 1;
}
static int q36cc_conv_new(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers;
    const char *e = getenv("COLI_VK_CHAIN_MUX");
    int most = e && *e ? 1 + atoi(e) : g_q36_mux_slots;
    if (most > g_q36_mux_slots) most = g_q36_mux_slots;
    if (g_q36_places_plan > 0 && most > g_q36_places_plan) most = g_q36_places_plan;
    if (ch->conv_full || ch->nconv >= most) return -1;
    size_t nr = q36_rec_cells(c) * sizeof(float);
    size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float), dn = 0;
    for (int i = 0; i < L; i++) if (!c->is_attn[i]) dn += nr + nc;
    int cap0 = m->kv_cap < Q36CC_CONV_ROWS || coli_kv_plan() ? m->kv_cap : Q36CC_CONV_ROWS;
    if (coli_kv_plan()) cap0 = q36cc_plan_cap(ch, m, m->kv_cap, m->kv_cap < Q36CC_CONV_ROWS ? m->kv_cap : Q36CC_CONV_ROWS, 0);
    size_t need = dn + q36cc_conv_kv_bytes(m, cap0), avail = q36cc_free_bytes(ch);
    Q36ccConv v = {.slot = -1, .dn_where = Q36CC_HOST};
    int ok = need + ((size_t)512 << 20) <= avail;
    if (ok) {
        v.rec = calloc(L, sizeof *v.rec); v.ring = calloc(L, sizeof *v.ring);
        v.kc = calloc(L, sizeof *v.kc); v.vc = calloc(L, sizeof *v.vc);
        v.kv_valid = calloc(L, sizeof(int)); v.kv_rows = calloc(L, sizeof(int));
        ok = v.rec && v.ring && v.kc && v.vc && v.kv_valid && v.kv_rows;
    }
    for (int i = 0; i < L && ok; i++)
        if (!c->is_attn[i]) ok = (v.rec[i] = cc_buf(nr, CC_DEV)) && (v.ring[i] = cc_buf(nc, CC_DEV));
    if (ok) {
        ch->conv[ch->nconv] = v;
        if (q36cc_conv_grow(ch, m, ch->nconv, cap0)) return ch->nconv++;
        v = ch->conv[ch->nconv];
    }
    if (v.kv_valid) q36cc_conv_free(m, &v);
    ch->conv_full = 1;
    fprintf(stderr, "[chain] qwen36: the state of %d conversation%s stays on the device (one more takes %.2f GiB, %.2f GiB are "
                    "free); the others' go through the host when they come back\n",
            ch->nconv, ch->nconv == 1 ? "" : "s", need / 1073741824.0, avail / 1073741824.0);
    return -1;
}
static int q36cc_conv_get(Q36CChain *ch, Model *m, int slot, int evict) {
    for (int k = 0; k < ch->nconv; k++) if (ch->conv[k].slot == slot) return k;
    int k = -1;
    for (int j = 0; j < ch->nconv && k < 0; j++) if (ch->conv[j].slot < 0) k = j;
    if (k < 0) k = q36cc_conv_new(ch, m);
    if (k < 0 && evict) {
        for (int j = 0; j < ch->nconv; j++) {
            const int s = ch->conv[j].slot;
            if (g_q36_mux_busy && s >= 0 && s < g_q36_mux_slots && g_q36_mux_busy[s]) continue;   /* a running conversation's */
            if (ch->conv[j].used != ch->conv_clock && (k < 0 || ch->conv[j].used < ch->conv[k].used)) k = j;
        }
        if (k < 0) return -1;
        if (k == ch->conv_cur) q36cc_conv_save(ch);
        if (!q36cc_conv_down(ch, m, &ch->conv[k])) return -1;
        ch->conv_handed++;
    }
    if (k < 0) return -1;
    Q36ccConv *v = &ch->conv[k];
    v->slot = slot; v->dn_where = Q36CC_HOST; v->host_zero = 0;
    for (int i = 0; i < m->c.n_layers; i++) v->kv_valid[i] = 0;
    return k;
}
static void q36cc_mux_init(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    q36cc_dm_flush_books(ch, m);
    if (!q36cc_pool_ok(ch) || ch->conv || !(ch->conv = calloc((size_t)g_q36_mux_slots, sizeof *ch->conv))) return;
    for (int k = 0; k < g_q36_mux_slots; k++) ch->conv[k].slot = -1;
    ch->nconv = 1; ch->conv_cur = 0;
    q36cc_conv_save(ch);
    ch->conv[0].slot = g_q36_mux_cur;
}
static void q36cc_mux_lost(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->conv) return;
    q36cc_conv_save(ch);
    for (int k = 0; k < ch->nconv; k++) {
        Q36ccConv *v = &ch->conv[k];
        if (v->slot < 0 || v->dn_where != Q36CC_DEV) continue;
        int held = v->slot == g_q36_mux_cur;
        if (!held) q36_seq_swap(m, &g_q36_mux_seq[v->slot]);
        q36cc_recover(m, m->kv_len);
        if (!held) q36_seq_swap(m, &g_q36_mux_seq[v->slot]);
        v->dn_where = Q36CC_HOST;
    }
}
/* The chain turned itself off (no device memory for a step's rows): every place's DeltaNet
 * state that is on the device only comes to its host arrays, which the host's path reads */
static void q36cc_mux_drop(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->conv) return;
    q36cc_conv_save(ch);
    for (int k = 0; k < ch->nconv; k++)
        if (!q36cc_conv_down(ch, m, &ch->conv[k])) { q36cc_mux_lost(m); return; }
}
/* q36c_pool_off's twin */
static void q36cc_pool_off(Q36CChain *ch, Model *m) {
    q36cc_mux_drop(m);
    for (int k = 0; k < ch->nconv; k++) if (k != ch->conv_cur) q36cc_conv_free(m, &ch->conv[k]);
    free(ch->conv); ch->conv = NULL; ch->nconv = 0; ch->conv_cur = -1; ch->pool_closed = 1;
    fprintf(stderr, "[chain] qwen36: a prompt's KV mirror does not fit beside the other conversations' state: "
                    "each conversation's state goes through the host from here on\n");
}
/* q36c_pool_reopen's twin: a conversation that enters after the places closed opens them again,
 * its mirror freed when it holds more than twice what this conversation needs */
static void q36cc_pool_reopen(Model *m, int slot) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok || ch->failed || !ch->pool_closed || ch->conv || slot < 0 || g_q36_mux_slots < 2) return;
    Cfg *c = &m->c;
    const int need = m->kv_len > Q36CC_CONV_ROWS ? m->kv_len : Q36CC_CONV_ROWS;
    ch->dn_where = Q36CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    for (int i = 0; i < c->n_layers; i++) ch->kv_valid[i] = 0;
    if (ch->cap > 2 * need) {
        for (int i = 0; i < c->n_layers; i++) {
            if (!c->is_attn[i]) continue;
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL; ch->kv_rows[i] = 0;
        }
        ch->cap = 0;
    }
    if (!q36cc_pool_ok(ch) || !(ch->conv = calloc((size_t)g_q36_mux_slots, sizeof *ch->conv))) return;
    for (int k = 0; k < g_q36_mux_slots; k++) ch->conv[k].slot = -1;
    ch->nconv = 1; ch->conv_cur = 0; ch->conv_full = 0; ch->pool_closed = 0; ch->pool_reopens++;
    q36cc_conv_save(ch);
    ch->conv[0].slot = slot;
    fprintf(stderr, "[chain] qwen36: the conversations' places open again (a conversation of %d positions enters); "
                    "each conversation's state stays on the device while there is room\n", m->kv_len);
}
static void q36cc_mux_leave(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    if (ch && ch->conv && q36cc_pool_ok(ch)) { q36cc_conv_save(ch); return; }
    q36cc_cpu_step(m, m->kv_len);
}
/* KV_SLOTS: can slot's conversation start now with its state on the device? Its own place, a free one, one more
 * (opened now), or the place of a conversation whose request is not running (g_q36_mux_busy; its state goes to the
 * host when the place is taken). Without places (a second device, a partial chain, the split) every conversation
 * goes through the host anyway: 1. */
static int q36cc_mux_room(Model *m, int slot) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok || !ch->conv || !q36cc_pool_ok(ch)) return 1;
    for (int k = 0; k < ch->nconv; k++) {
        const int s = ch->conv[k].slot;
        if (s == slot || s < 0 || s >= g_q36_mux_slots || !g_q36_mux_busy || !g_q36_mux_busy[s]) return 1;
    }
    return q36cc_conv_new(ch, m) >= 0;
}
static void q36cc_mux_enter(Model *m, int slot) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok) return;
    if (!ch->conv && ch->pool_closed) q36cc_pool_reopen(m, slot);
    if (ch->conv && q36cc_pool_ok(ch)) {
        if (slot < 0) return;
        ch->conv_clock++;
        int k = q36cc_conv_get(ch, m, slot, 1);
        if (k >= 0) { q36cc_conv_load(ch, k); ch->conv[k].used = ch->conv_clock; return; }
        q36cc_recover(m, m->kv_len);
        q36cc_mux_lost(m);
        return;
    }
    ch->dn_where = Q36CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    for (int i = 0; i < m->c.n_layers; i++) ch->kv_valid[i] = 0;
}
static void q36cc_mux_host(Model *m, const Q36Row *rows, int S, int after) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->conv) return;   /* also after the chain turned off: its places' states come home */
    q36cc_conv_save(ch);
    for (int s = 0; s < S; s++) {
        int slot = (int)(rows[s].seq - g_q36_mux_seq);
        for (int k = 0; k < ch->nconv; k++) {
            Q36ccConv *v = &ch->conv[k];
            if (v->slot != slot) continue;
            if (after) v->dn_where = Q36CC_HOST;
            else if (!q36cc_conv_down(ch, m, v)) { q36cc_mux_lost(m); return; }
        }
    }
    if (ch->conv_cur >= 0) q36cc_conv_load(ch, ch->conv_cur);
}
/* A rejected draft: the state after the verify's row `slot` is the device's copy in
 * that slot; `len` positions stand, and the KV watermark comes down to them. */
static void q36cc_rollback(Model *m, int slot, int len) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok) return;
    q36cc_dm_flush_books(ch, m);
    for (int i = 0; i < m->c.n_layers; i++) if (ch->kv_valid[i] > len) ch->kv_valid[i] = len;
    if (slot < 0 || slot >= ch->snap_valid || ch->dn_where != Q36CC_DEV) { ch->snap_valid = 0; return; }
    for (int i = 0; i < m->c.n_layers; i++) {
        if (m->c.is_attn[i]) continue;
        CcBuf *t = ch->rec[i]; ch->rec[i] = ch->rec_snap[slot][i]; ch->rec_snap[slot][i] = t;
        t = ch->ring[i]; ch->ring[i] = ch->ring_snap[slot][i]; ch->ring_snap[slot][i] = t;
    }
    ch->snap_valid = 0;
}
static int q36cc_spec_slots(Q36CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int L = c->n_layers;
    if (rows > Q36_SPEC_SNAPS) rows = Q36_SPEC_SNAPS;
    size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int sl = ch->snap_slots; sl < rows; sl++) {
        if (!ch->rec_snap[sl] && !(ch->rec_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        if (!ch->ring_snap[sl] && !(ch->ring_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        for (int i = 0; i < L; i++) {
            if (c->is_attn[i]) continue;
            if (!ch->rec_snap[sl][i] && !(ch->rec_snap[sl][i] = cc_buf(nr * sizeof(float), CC_DEV))) return 0;
            if (!ch->ring_snap[sl][i] && !(ch->ring_snap[sl][i] = cc_buf(nc * sizeof(float), CC_DEV))) return 0;
        }
        ch->snap_slots = sl + 1;
    }
    return 1;
}
/* A verify's copies on the device before its drafts are made (q36_spec_alloc): 0 when the device
 * refuses them and the chain would run the verify, so the caller takes a plain step there. On the
 * CPU (q36cc_forward's refusal) a long context's verifies ran on the host's path: Qwen3.8-27B at
 * 93K tokens, 72 GB of commit and the process out of memory. */
static int q36cc_verify_room(Model *m, int rows) {
    Q36CChain *ch = q36cc_of(m);
    if (!g_cuda_chain || qq_active() || g_pilot || m->mux_rows || !ch || !ch->ok || ch->failed ||
        q36cc_spec_slots(ch, m, rows)) return 1;
    static int told;
    if (!told) { told = 1; fprintf(stderr, "[chain] qwen36: device memory for a verify's %d copies refused; plain steps, not the CPU\n", rows); }
    return 0;
}
/* The uploads that make the device state the host's, as the step at pos_base needs it. */
static int q36cc_push_state(Q36CChain *ch, Model *m, int pos_base) {
    Cfg *c = &m->c; int ok = 1;
    if (ch->dn_where == Q36CC_HOST) {
        size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
        for (int i = 0; i < c->n_layers && ok; i++) {
            if (c->is_attn[i]) continue;
            if (ch->host_zero) ok = cc_zero(ch->rec[i], 0, nr) && cc_zero(ch->ring[i], 0, nc);
            else ok = cc_write(ch->rec[i], 0, m->DN_rec[i], nr * sizeof(float)) &&
                      cc_write(ch->ring[i], 0, m->DN_conv[i], nc * sizeof(float));
        }
        ch->dn_where = Q36CC_BOTH;
    }
    int kvd = c->k_head_dim, KV = c->kv_heads;
    for (int i = 0; i < c->n_layers && ok; i++) {
        /* a ring rewound (a pin, a reused prefix shorter than what the device holds): its window
         * before the step again from the host. A step uploads only the window's rows, so rows
         * below a later window may never have reached the device, and a rewind reads them */
        if (c->is_attn[i] && q36_kv_rows(m, i) != m->max_t && ch->kv_valid[i] > pos_base)
            ch->kv_valid[i] = pos_base - c->window + 1 > 0 ? pos_base - c->window + 1 : 0;
        if (!c->is_attn[i] || ch->kv_valid[i] >= pos_base) continue;
        int t0 = ch->kv_valid[i], n = pos_base - t0, R = q36_kv_rows(m, i) != m->max_t ? m->kv_ring : 0;
        if (R) {   /* the host's ring (q36_kv_rows): the window's rows before pos_base, each run of its rows to the
                    * same rows of the device's ring, or to their positions in a mirror of the cache's length */
            const int dring = q36cc_ring(m, i) != 0;
            if (t0 < pos_base - c->window + 1) t0 = pos_base - c->window + 1;
            if (t0 < 0) t0 = 0;
            for (int t = t0; t < pos_base && ok; ) {
                int r = t % R, run = pos_base - t < R - r ? pos_base - t : R - r;
                for (int h = 0; h < KV && ok; h++) {
                    size_t src = ((size_t)h * R + r) * kvd, dst = dring ? src : ((size_t)h * ch->cap + t) * kvd;
                    ok = q36cc_kv_up(ch->kc[i], dst, m->K[i], (int64_t)src, (size_t)run * kvd) &&
                         q36cc_kv_up(ch->vc[i], dst, m->V[i], (int64_t)src, (size_t)run * kvd);
                }
                t += run;
            }
            ch->kv_valid[i] = pos_base;
            continue;
        }
        for (int h = 0; h < KV && ok; h++) {
            size_t src = ((size_t)h * m->max_t + t0) * kvd, dst = ((size_t)h * ch->cap + t0) * kvd;
            ok = q36cc_kv_up(ch->kc[i], dst, m->K[i], (int64_t)src, (size_t)n * kvd) &&
                 q36cc_kv_up(ch->vc[i], dst, m->V[i], (int64_t)src, (size_t)n * kvd);
        }
        ch->kv_valid[i] = pos_base;
    }
    return ok;
}

/* ---- one layer's pieces ---------------------------------------------------------- */
static int q36cc_norm(CcBuf *x, size_t xo, CcBuf *w, size_t wo, CcBuf *y, size_t yo, int rows, int D, float eps) {
    CcNorm p = {rows, D, 1, (int)xo, D, D, (int)yo, D, D, (int)wo, 0, CC_NORM_ADD1, eps, 1.f};
    return cc_norm(x, w, y, &p);
}
/* Add or combine into the residual x, then normalize it. Use the fused operation
 * when the backend provides it, otherwise issue the two operations in order. */
static int q36cc_ew_norm(Q36CChain *ch, const CcEw *pe, CcBuf *b, CcBuf *cb, CcBuf *e, size_t wo, CcBuf *y, int n, int D, float eps) {
    CcNorm p = {n, D, 1, 0, D, D, 0, D, D, (int)wo, 0, CC_NORM_ADD1, eps, 1.f};
    if (cc_ew_norm_ready()) return cc_ew_norm(ch->x, ch->x, b, cb, e, pe, ch->prm, y, &p);
    return cc_ew(ch->x, ch->x, b, cb, e, pe) && cc_norm(ch->x, ch->prm, y, &p);
}
/* The heads' output (ctx) through o_proj into tmp; Muse Spark normalises every head's
 * output first, then gates it by sigmoid(attn_gate(x)) (agb, recorded with q/k/v). */
static int q36cc_attn_out(Q36CChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->q_heads, hd = c->head_dim;
    if (c->muse) {
        CcNorm p = {n * H, hd, H, 0, H * hd, hd, 0, H * hd, hd, 0, 0, CC_NORM_NOW, c->eps, 1.f};
        CcEw g = {CC_EW_SIGMUL, n * H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        if (!cc_norm(ch->ctx, ch->prm, ch->ctx, &p) || !cc_ew(ch->ctx, ch->ctx, ch->agb, NULL, NULL, &g)) return 0;
    }
    if (c->lfm3) {   /* LFM3: every head's output times sigmoid of its own gate logit */
        CcEw g = {CC_EW_HEADGATE, n * H * hd, hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        if (!cc_ew(ch->ctx, ch->ctx, ch->agb, NULL, NULL, &g)) return 0;
    }
    return q36cc_mm(ch, ch->t_o[i], &m->L[i].o, ch->ctx, 0, ch->tmp, 0, n);
}
/* The attention's rows before its cache (q36c_attn_qkv's twin) */
static int q36cc_attn_qkv(Q36CChain *ch, Model *m, Layer *l, int i, int n) {
    Cfg *c = &m->c;
    int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, qdim = c->q_head_dim, kvd = c->k_head_dim;
    int qo = H * qdim, kvo = KV * kvd, half = c->rotary_dim / 2;
    if (c->nope_layer && c->nope_layer[i]) half = 0;   /* Flint: a layer without RoPE */
    int ok = q36cc_mm(ch, ch->t_q[i], &l->q, ch->nrm, 0, ch->q, 0, n) &&
             q36cc_mm(ch, ch->t_k[i], &l->k, ch->nrm, 0, ch->k, 0, n) &&
             q36cc_mm(ch, ch->t_v[i], &l->v, ch->nrm, 0, ch->v, 0, n);
    if (ok && (c->muse || c->lfm3)) ok = cc_matmul(ch->t_ag[i], ch->nrm, 0, ch->agb, 0, n);
    /* LFM3: a sliding layer's angles are the second table (q36cc_forward) */
    const int cso = c->lfm3 && c->win_layer && c->win_layer[i] ? ch->rows * c->rotary_dim : 0;
    if (ok && l->qn) { CcNorm p = {n * H, hd, H, 0, qo, qdim, 0, qo, qdim, (int)ch->o_qn[i], 0, CC_NORM_ADD1 | (q36cc_norm_enabled(ch) && half == 32 && hd == 256 ? 16 : 0), c->eps, 1.f};
                       ok = cc_norm(ch->q, ch->prm, ch->q, &p); }
    if (ok && half) { CcRope p = {n * H, H, 0, qo, qdim, half, cso, 2 * half}; ok = cc_rope(ch->q, ch->csd, &p); }
    /* K and V as the host's cache keeps them (float16): the CPU's numbers, before anything
     * reads them. With a rotation, in the rope's launch (two launches a layer fewer: 0.8% of a
     * Qwen3.6 GGUF's decode on an RTX PRO 4000) */
    const int f16 = q36_kv16(), fused = f16 && half && cc_rope_f16_ready();
    if (ok && l->kn) { CcNorm p = {n * KV, kvd, KV, 0, kvo, kvd, 0, kvo, kvd, (int)ch->o_kn[i], 0, CC_NORM_ADD1 | (q36cc_norm_enabled(ch) && half == 32 && kvd == 256 && (!f16 || fused) ? 16 : 0), c->eps, 1.f};
                       ok = cc_norm(ch->k, ch->prm, ch->k, &p); }
    if (ok && half) { CcRope p = {n * KV, KV, 0, kvo, kvd, half, cso, 2 * half};
                      ok = fused ? cc_rope_f16(ch->k, ch->v, ch->csd, &p, kvd) : cc_rope(ch->k, ch->csd, &p); }
    if (ok && f16 && !fused) {
        CcEw r = {CC_EW_F16, n * kvo, kvo, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        ok = cc_ew(ch->k, ch->k, NULL, NULL, NULL, &r) && cc_ew(ch->v, ch->v, NULL, NULL, NULL, &r);
    }
    return ok;
}
static int q36cc_attention(Q36CChain *ch, Model *m, Layer *l, int i, int n, int pb, int ordered_books) {
    Cfg *c = &m->c;
    int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, qdim = c->q_head_dim, kvd = c->k_head_dim;
    int qo = H * qdim, kvo = KV * kvd, gate_dim = qdim > hd ? qdim - hd : 0, ok = 1;
    const int win = c->win_layer && c->win_layer[i] ? c->window : 0;
    if (!q36cc_attn_qkv(ch, m, l, i, n)) return 0;
    /* the new rows into the device cache, and to the host's */
    size_t ko = (size_t)ch->attn_ord[i] * 2 * ch->rows * kvo;
    CcRegion *rg = malloc(sizeof *rg * (size_t)n * KV);
    if (!rg) return 0;
    const int R = q36cc_ring(m, i), rows = ch->kv_rows[i];   /* a ring: position t in row t % R */
    if (R && n > R - win + 1) {   /* a step past the ring's spare rows: its window gathered (q36c_attention says how) */
        free(rg);
        int b0 = pb - win + 1 > 0 ? pb - win + 1 : 0, nh = pb - b0, tot = nh + n;
        CcRegion *g = malloc(sizeof *g * (size_t)KV * (n > 2 ? n : 2));
        if (!g) return 0;
        int ng = 0;
        for (int h = 0; h < KV; h++)
            for (int t = b0; t < pb; ) {
                int r = t % R, run = pb - t < R - r ? pb - t : R - r;
                g[ng++] = (CcRegion){((size_t)h * tot + (t - b0)) * kvd, ((size_t)h * R + r) * kvd, (size_t)run * kvd};
                t += run;
            }
        if (ng) {   /* q36cc_kv_copy halves a float16 mirror's offsets: V's copy from the same rows */
            CcRegion *gv = malloc(sizeof *gv * (size_t)ng);
            ok = gv != NULL;
            if (ok) memcpy(gv, g, sizeof *gv * (size_t)ng);
            ok = ok && q36cc_kv_copy(ch->kg, ch->kc[i], g, ng) && q36cc_kv_copy(ch->vg, ch->vc[i], gv, ng);
            free(gv);
        }
        ng = 0;
        for (int s = 0; s < n; s++) for (int h = 0; h < KV; h++)
            g[ng++] = (CcRegion){((size_t)h * tot + nh + s) * kvd, (size_t)s * kvo + (size_t)h * kvd, (size_t)kvd};
        ok = ok && q36cc_kv_put(ch->kg, ch->k, g, ng) && q36cc_kv_put(ch->vg, ch->v, g, ng);
        CcAttn a = {n, H, KV, hd, nh, tot, 0, qo, qdim, hd, qo, qdim, gate_dim > 0, 0, H * hd, 0, 0,
                    1.f / sqrtf((float)hd), 0, 0};
        CcAttnW w = {a, win, l->sinks != NULL, (int)ch->o_snk[i]};
        ok = ok && q36cc_attn_wc(ch->q, ch->kg, ch->vg, ch->ctx, ch->q, l->sinks ? ch->prm : NULL, &w, 0);
        ng = 0;   /* after the attention read the ring's rows: the step's last R into it */
        for (int s = n > R ? n - R : 0; s < n; s++) for (int h = 0; h < KV; h++)
            g[ng++] = (CcRegion){((size_t)h * R + (pb + s) % R) * kvd, (size_t)s * kvo + (size_t)h * kvd, (size_t)kvd};
        ok = ok && q36cc_kv_put(ch->kc[i], ch->k, g, ng) && q36cc_kv_put(ch->vc[i], ch->v, g, ng) &&
             cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) && cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
        free(g);
        return ok && q36cc_attn_out(ch, m, i, n);
    }
    for (int s = 0; s < n; s++) for (int h = 0; h < KV; h++)
        rg[s * KV + h] = (CcRegion){((size_t)h * rows + (R ? (pb + s) % R : pb + s)) * kvd, (size_t)s * kvo + (size_t)h * kvd, (size_t)kvd};
    ok = q36cc_kv_put(ch->kc[i], ch->k, rg, n * KV) && q36cc_kv_put(ch->vc[i], ch->v, rg, n * KV);
    if (ok && ordered_books && ch->device_profile && q36cc_kvh() && !ch->mx_rows && R == 0 && (kvd & 1) == 0) {
        size_t words = (size_t)n * (size_t)(kvd / 2), slot_off = ch->kv_slot ? ((size_t)ch->rows * kvo) / 2 : 0;
        for (int h = 0; h < KV && ok; h++) {
            size_t src_w = ((size_t)h * rows + pb) * (size_t)(kvd / 2);
            ok = cc_copy(ch->kvd, ko + slot_off + (size_t)h * words, ch->kc[i], src_w, words) &&
                 cc_copy(ch->kvd, ko + slot_off + (size_t)ch->rows * kvo + (size_t)h * words, ch->vc[i], src_w, words);
        }
    } else {
        ok = ok && cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) &&
             cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
    }
    free(rg);
    CcAttn a = {n, H, KV, hd, pb, rows, 0, qo, qdim, hd, qo, qdim, gate_dim > 0, 0, H * hd, 0, 0,
                1.f / sqrtf((float)hd), 0, 0};
    if (win || l->sinks) {   /* Flint: a sliding window and a sink per head */
        CcAttnW w = {a, win, l->sinks != NULL, (int)ch->o_snk[i]};
        return ok && q36cc_attn_wc(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->q, l->sinks ? ch->prm : NULL, &w, R) &&
               q36cc_attn_out(ch, m, i, n);
    }
    return ok && q36cc_attn_c(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->q, &a) && q36cc_attn_out(ch, m, i, n);
}
/* ns: the chunk's rows a verify copies the state after (rows 0..ns-1, slots c0..): the
 * convolution and the recurrence split into one dispatch per copy, each ending on its
 * row, as the Vulkan chain does (the same bits). The in_proj is the tier's fused
 * qkv ++ z tensor: z sits at conv_dim inside each proj_dim-wide row of qkvz. */
/* LFM3's gated short convolution (q36c_shortconv's twin): in_proj to B | C | x, the
 * convolution's order 2 over B * x with the layer's ring, C times it, out_proj */
static int q36cc_shortconv(Q36CChain *ch, Model *m, int i, int n, int c0, int ns) {
    Cfg *c = &m->c; int D = c->hidden;
    int ok = cc_matmul(ch->t_sci[i], ch->nrm, 0, ch->qkvz, 0, n);
    int segs = ns > 1 ? ns : 1;
    for (int r = 0; r < segs && ok; r++) {
        int s0 = ns > 1 ? r : 0, len = ns > 1 && r < ns - 1 ? 1 : n - s0, snap_row = ns ? 0 : -1;
        CcBuf *cs = ns ? ch->ring_snap[c0 + r][i] : NULL;
        CcDnConv cp = {len, D, c->dn_convk, s0 * 3 * D, 3 * D, s0 * D, D, snap_row, 2, (int)ch->o_conv[i], 0, 0, 0};
        ok = cc_dnconv(ch->qkvz, ch->prm, ch->ring[i], ch->cv, cs, &cp);
    }
    return ok && cc_matmul(ch->t_sco[i], ch->cv, 0, ch->tmp, 0, n);
}
static int q36cc_shortconv_mx(Q36CChain *ch, Model *m, int i, int n, int c0) {
    Cfg *c = &m->c; int D = c->hidden;
    int ok = cc_matmul(ch->t_sci[i], ch->nrm, 0, ch->qkvz, 0, n);
    for (int s = 0; s < n && ok; s++) {
        const int sl = ch->mx_snap ? ch->mx_snap[c0 + s] : -1;
        CcDnConv cp = {1, D, c->dn_convk, s * 3 * D, 3 * D, s * D, D, sl >= 0 ? 0 : -1, 2, (int)ch->o_conv[i], 0, 0, 0};
        ok = cc_dnconv(ch->qkvz, ch->prm, ch->mx_conv[c0 + s]->ring[i], ch->cv, sl >= 0 ? ch->ring_snap[sl][i] : NULL, &cp);
    }
    return ok && cc_matmul(ch->t_sco[i], ch->cv, 0, ch->tmp, 0, n);
}
/* A verify's copies of layer i (rows 0..ns-1 into slots c0..) as a table of their device addresses in the
 * mapped snap_tab: the recurrence's at float offset *rec_off, the ring's at *ring_off, so the convolution
 * and the recurrence take the verify's rows in one dispatch each, the state read and written once (a
 * dispatch a copy read and wrote Qwen3.8-27B's 151 MB of DeltaNet state once a draft). 0: not here (an
 * older backend without device addresses, COLI_CUDA_DN_SNAP_ONE=0): one dispatch a copy. */
static int q36cc_snap_tab(Q36CChain *ch, Model *m, int i, int c0, int ns, int *rec_off, int *ring_off) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DN_SNAP_ONE"); on = !(e && *e == '0'); }
    const int L = m->c.n_layers;
    if (!on || ns < 2 || c0 + ns > Q36_SPEC_SNAPS || !cc_dev_addr_ready() ||
        !cc_reserve(&ch->snap_tab, (size_t)L * 2 * Q36_SPEC_SNAPS * 2 * sizeof(float), CC_UP)) return 0;
    unsigned long long *t = (unsigned long long *)cc_ptr(ch->snap_tab) + (size_t)i * 2 * Q36_SPEC_SNAPS;
    for (int r = 0; r < ns; r++) {
        const void *a = cc_dev_addr(ch->rec_snap[c0 + r][i]), *b = cc_dev_addr(ch->ring_snap[c0 + r][i]);
        if (!a || !b) return 0;
        t[r] = (unsigned long long)(uintptr_t)a; t[Q36_SPEC_SNAPS + r] = (unsigned long long)(uintptr_t)b;
    }
    *rec_off = i * 2 * Q36_SPEC_SNAPS * 2; *ring_off = *rec_off + Q36_SPEC_SNAPS * 2;
    return 1;
}
static int q36cc_deltanet(Q36CChain *ch, Model *m, int i, int n, int c0, int ns) {
    Layer *l = &m->L[i];   /* its matrices' rotation (prism.hadamard) */
    Cfg *c = &m->c;
    int vh = c->dn_vheads, CD = c->dn_conv_dim, vd = vh * c->dn_vdim, PD = CD + vd;
    /* one in_proj: rows of qkv ++ z, PD wide; two (q36cc_dnp): n rows of qkv, then n of z */
    const int two = ch->t_dnz[i] != NULL, qr = two ? CD : PD, zr = two ? vd : PD;
    const size_t z0 = two ? (size_t)n * CD : (size_t)CD;
    int ok = q36cc_mm(ch, ch->t_dnp[i], &l->dn_qkv, ch->nrm, 0, ch->qkvz, 0, n) &&
             (!two || q36cc_mm(ch, ch->t_dnz[i], &l->dn_z, ch->nrm, 0, ch->qkvz, z0, n)) &&
             cc_matmul(ch->t_ab[i], ch->nrm, 0, ch->ab, 0, n);
    int rec_off = 0, ring_off = 0;
    const int one = ns > 1 && q36cc_snap_tab(ch, m, i, c0, ns, &rec_off, &ring_off);
    int segs = ns > 1 && !one ? ns : 1;
    for (int r = 0; r < segs && ok; r++) {
        int s0 = ns > 1 ? r : 0, len = ns > 1 && r < ns - 1 ? 1 : n - s0, snap_row = ns && !one ? 0 : -1;
        if (one) { s0 = 0; len = n; }
        CcBuf *rs = one ? ch->snap_tab : ns ? ch->rec_snap[c0 + r][i] : NULL, *cs = one ? ch->snap_tab : ns ? ch->ring_snap[c0 + r][i] : NULL;
        CcDnConv cp = {len, CD, c->dn_convk, s0 * qr, qr, s0 * CD, CD, snap_row, 0,
                       (int)ch->o_conv[i], 0, one ? ring_off : 0, one ? ns : 0};
        CcDnRec rp = {len, vh, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s0 * CD, CD, s0 * 2 * vh, 2 * vh,
                      vh + s0 * 2 * vh, 2 * vh, (int)z0 + s0 * zr, zr, s0 * vd, vd, snap_row,
                      (g_ssm_a_direct ? 2 : 0) | (g_dn_tiled ? 4 : 0), c->eps,
                      1.f / sqrtf((float)c->dn_kdim), 0, one ? rec_off : 0, (int)ch->o_dn[i], one ? ns : 0};
        ok = cc_dnconv(ch->qkvz, ch->prm, ch->ring[i], ch->cv, cs, &cp) &&
             cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->qkvz, ch->rec[i], ch->prm, ch->dny, rs, &rp);
    }
    return ok && q36cc_mm(ch, ch->t_dno[i], &l->dn_out, ch->dny, 0, ch->tmp, 0, n);
}
#ifdef COLI_SYCL
static int q36cc_mux_batch(void);
static int q36cc_mux_batch_min(void);
#endif
/* A multiplexed step's rows (ch->mx_rows from c0): q36c_attention_mx's twin */
static int q36cc_attention_mx(Q36CChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c;
    int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, qdim = c->q_head_dim, kvd = c->k_head_dim;
    int qo = H * qdim, kvo = KV * kvd, gate_dim = qdim > hd ? qdim - hd : 0;
    const int win = c->win_layer && c->win_layer[i] ? c->window : 0, R = q36cc_ring(m, i);
    if (!q36cc_attn_qkv(ch, m, l, i, n)) return 0;
    size_t ko = (size_t)ch->attn_ord[i] * 2 * ch->rows * kvo;
    CcRegion *rg = malloc(sizeof *rg * (size_t)KV);
    int ok = rg && cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) &&
             cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
#ifdef COLI_SYCL
    /* COLI_CUDA_MUX_BATCH's 8 and 4 (q36cc_mux_batch): on a full layer (no window, no sinks, no ring) over
     * float16 mirrors, the conversations' K and V rows into their mirrors as one launch a cache
     * (cc_copy_regions_h_mx) and their attention as one call (cc_attn_h_mx; CC_MX_ATTN_N rows a call).
     * Every row into its mirrors, then every attention: a conversation's attention reads its own mirrors
     * and its own rows only. What the backend does not take (-1) keeps a launch a conversation. */
    const int mb = n >= q36cc_mux_batch_min() && n <= CC_MX_N && !win && !l->sinks && !R && q36cc_kvh() ? q36cc_mux_batch() & 12 : 0;
    if (mb && ok) {
        CcBuf *kc[CC_MX_N], *vc[CC_MX_N]; int pos[CC_MX_N], cap[CC_MX_N];
        CcRegion *rm = malloc(sizeof *rm * (size_t)n * KV);
        ok = rm != NULL;
        for (int s = 0; s < n && ok; s++) {
            Q36ccConv *v = ch->mx_conv[c0 + s];
            kc[s] = v->kc[i]; vc[s] = v->vc[i]; pos[s] = ch->mx_rows[c0 + s].pos; cap[s] = v->kv_rows[i];
            for (int h = 0; h < KV; h++)
                rm[s * KV + h] = (CcRegion){((size_t)h * cap[s] + pos[s]) * kvd, (size_t)s * kvo + (size_t)h * kvd, (size_t)kvd};
        }
        int rk = -1, rv = -1;
        if (ok && (mb & 8)) {
            rk = cc_copy_regions_h_mx(kc, n, ch->k, rm, KV);
            if (rk) rv = cc_copy_regions_h_mx(vc, n, ch->v, rm, KV);
            ok = rk != 0 && rv != 0;
        }
        for (int s = 0; s < n && ok; s++)
            ok = (rk > 0 || q36cc_kv_put(kc[s], ch->k, rm + s * KV, KV)) && (rv > 0 || q36cc_kv_put(vc[s], ch->v, rm + s * KV, KV));
        for (int s0 = 0; s0 < n && ok; s0 += CC_MX_ATTN_N) {
            int nc = n - s0 < CC_MX_ATTN_N ? n - s0 : CC_MX_ATTN_N, ra = -1;
            if (mb & 4) {
                CcAttn a = {1, H, KV, hd, 0, 0, s0 * qo, qo, qdim, s0 * qo + hd, qo, qdim, gate_dim > 0, s0 * H * hd, H * hd, 0, 0,
                            1.f / sqrtf((float)hd), 0, 0};
                ra = cc_attn_h_mx(ch->q, kc + s0, vc + s0, pos + s0, cap + s0, nc, ch->ctx, ch->q, &a);
                ok = ra != 0;
            }
            for (int s = s0; s < s0 + nc && ok && ra < 0; s++) {
                CcAttn a = {1, H, KV, hd, pos[s], cap[s], s * qo, qo, qdim, s * qo + hd, qo, qdim, gate_dim > 0, s * H * hd, H * hd, 0, 0,
                            1.f / sqrtf((float)hd), 0, 0};
                ok = q36cc_attn_c(ch->q, kc[s], vc[s], ch->ctx, ch->q, &a);
            }
        }
        free(rm); free(rg);
        return ok && q36cc_attn_out(ch, m, i, n);
    }
#endif
    for (int s = 0; s < n && ok; s++) {
        Q36ccConv *v = ch->mx_conv[c0 + s];
        int pos = ch->mx_rows[c0 + s].pos, rows = v->kv_rows[i];
        for (int h = 0; h < KV; h++)
            rg[h] = (CcRegion){((size_t)h * rows + (R ? pos % R : pos)) * kvd, (size_t)s * kvo + (size_t)h * kvd, (size_t)kvd};
        ok = q36cc_kv_put(v->kc[i], ch->k, rg, KV) && q36cc_kv_put(v->vc[i], ch->v, rg, KV);
        CcAttn a = {1, H, KV, hd, pos, rows, s * qo, qo, qdim, s * qo + hd, qo, qdim, gate_dim > 0, s * H * hd, H * hd, 0, 0,
                    1.f / sqrtf((float)hd), 0, 0};
        if (win || l->sinks) {
            CcAttnW w = {a, win, l->sinks != NULL, (int)ch->o_snk[i]};
            ok = ok && q36cc_attn_wc(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, l->sinks ? ch->prm : NULL, &w, R);
        } else ok = ok && q36cc_attn_c(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, &a);
    }
    free(rg);
    return ok && q36cc_attn_out(ch, m, i, n);
}
#ifdef COLI_SYCL
/* COLI_CUDA_MUX_BATCH (a mask, the code's default 0: a launch a conversation, as before; unset, the
 * platform's measured default -- 15 on a Data Center GPU Max, coli_cuda_tuned_default): a step of several
 * conversations gives the backend their DeltaNet convolutions (1) and recurrences (2) as one launch a
 * layer, a full layer's attention over float16 mirrors as one call (4) and the step's K and V rows into
 * those mirrors as one launch a cache (8), where it takes them (cc_dnconv_mx, cc_dnrec_mx, cc_attn_h_mx,
 * cc_copy_regions_h_mx: the same arithmetic a conversation). */
static int q36cc_mux_batch(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("COLI_CUDA_MUX_BATCH");
        v = e && *e ? atoi(e) : coli_cuda_tuned_default("COLI_CUDA_MUX_BATCH", 0);
        if (v < 0) v = 0;
    }
    return v;
}
/* COLI_CUDA_MUX_BATCH_MIN (3): the conversations from which a step is given as one launch. The launch of
 * all has a higher fixed cost than a conversation's own: on a Max 1100 two conversations lost 1.6 % of the
 * card's rate to it where four gained 7.4 % and eight 11.8 % (g5-evidence/h10-mux-batch). */
static int q36cc_mux_batch_min(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_CUDA_MUX_BATCH_MIN"); v = e && *e ? atoi(e) : 3; if (v < 2) v = 2; }
    return v;
}
#endif
static int q36cc_deltanet_mx(Q36CChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c; (void)l;
    int vh = c->dn_vheads, CD = c->dn_conv_dim, vd = vh * c->dn_vdim, PD = CD + vd;
    const int two = ch->t_dnz[i] != NULL, qr = two ? CD : PD, zr = two ? vd : PD;   /* as q36cc_deltanet */
    const size_t z0 = two ? (size_t)n * CD : (size_t)CD;
    int ok = q36cc_mm(ch, ch->t_dnp[i], &l->dn_qkv, ch->nrm, 0, ch->qkvz, 0, n) &&
             (!two || q36cc_mm(ch, ch->t_dnz[i], &l->dn_z, ch->nrm, 0, ch->qkvz, z0, n)) &&
             cc_matmul(ch->t_ab[i], ch->nrm, 0, ch->ab, 0, n);
#ifdef COLI_SYCL
    const int mb = n >= q36cc_mux_batch_min() && n <= CC_MX_N ? q36cc_mux_batch() & 3 : 0;
    if (mb && ok) {   /* every conversation's convolution, then every recurrence: the rows are independent */
        CcBuf *ring[CC_MX_N], *rec[CC_MX_N];
        for (int s = 0; s < n; s++) { ring[s] = ch->mx_conv[c0 + s]->ring[i]; rec[s] = ch->mx_conv[c0 + s]->rec[i]; }
        int cb = 0, rb = 0;
        if (mb & 1) {
            CcDnConv cp = {1, CD, c->dn_convk, 0, PD, 0, CD, -1, 0, (int)ch->o_conv[i], 0, 0, 0};
            int r = cc_dnconv_mx(ch->qkvz, ch->prm, ring, n, ch->cv, &cp);
            ok = r != 0; cb = r > 0;
        }
        for (int s = 0; s < n && ok && !cb; s++) {
            CcDnConv cp = {1, CD, c->dn_convk, s * PD, PD, s * CD, CD, -1, 0, (int)ch->o_conv[i], 0, 0, 0};
            ok = cc_dnconv(ch->qkvz, ch->prm, ring[s], ch->cv, NULL, &cp);
        }
        if (ok && (mb & 2)) {
            CcDnRec rp = {1, vh, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, 0, CD, 0, 2 * vh,
                          vh, 2 * vh, CD, PD, 0, vd, -1,
                          (g_ssm_a_direct ? 2 : 0) | (g_dn_tiled ? 4 : 0), c->eps,
                          1.f / sqrtf((float)c->dn_kdim), 0, 0, (int)ch->o_dn[i], 0};
            int r = cc_dnrec_mx(c->dn_kdim, ch->cv, ch->ab, ch->qkvz, rec, n, ch->prm, ch->dny, &rp);
            ok = r != 0; rb = r > 0;
        }
        for (int s = 0; s < n && ok && !rb; s++) {
            CcDnRec rp = {1, vh, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s * CD, CD, s * 2 * vh, 2 * vh,
                          vh + s * 2 * vh, 2 * vh, CD + s * PD, PD, s * vd, vd, -1,
                          (g_ssm_a_direct ? 2 : 0) | (g_dn_tiled ? 4 : 0), c->eps,
                          1.f / sqrtf((float)c->dn_kdim), 0, 0, (int)ch->o_dn[i], 0};
            ok = cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->qkvz, rec[s], ch->prm, ch->dny, NULL, &rp);
        }
        return ok && cc_matmul(ch->t_dno[i], ch->dny, 0, ch->tmp, 0, n);
    }
#endif
    for (int s = 0; s < n && ok; s++) {
        Q36ccConv *v = ch->mx_conv[c0 + s];
        /* a verify's row: the state after it copied to its snapshot slot (q36cc_mux_rollback) */
        const int sl = ch->mx_snap ? ch->mx_snap[c0 + s] : -1, snap_row = sl >= 0 ? 0 : -1;
        CcDnConv cp = {1, CD, c->dn_convk, s * qr, qr, s * CD, CD, snap_row, 0, (int)ch->o_conv[i], 0, 0, 0};
        CcDnRec rp = {1, vh, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s * CD, CD, s * 2 * vh, 2 * vh,
                      vh + s * 2 * vh, 2 * vh, (int)z0 + s * zr, zr, s * vd, vd, snap_row,
                      (g_ssm_a_direct ? 2 : 0) | (g_dn_tiled ? 4 : 0), c->eps,
                      1.f / sqrtf((float)c->dn_kdim), 0, 0, (int)ch->o_dn[i], 0};
        ok = cc_dnconv(ch->qkvz, ch->prm, v->ring[i], ch->cv, sl >= 0 ? ch->ring_snap[sl][i] : NULL, &cp) &&
             cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->qkvz, v->rec[i], ch->prm, ch->dny, sl >= 0 ? ch->rec_snap[sl][i] : NULL, &rp);
    }
    return ok && q36cc_mm(ch, ch->t_dno[i], &l->dn_out, ch->dny, 0, ch->tmp, 0, n);
}
/* A multiplexed step's places before its frame (q36c_mux_push's twin, the CUDA ring rules) */
static int q36cc_mux_push(Q36CChain *ch, Model *m, int c0, int n) {
    Cfg *c = &m->c; int kvd = c->k_head_dim, KV = c->kv_heads, ok = 1;
    size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int s = 0; s < n && ok; s++) {
        Q36ccConv *v = ch->mx_conv[c0 + s];
        const Q36Seq *q = ch->mx_rows[c0 + s].seq;
        int pos = ch->mx_rows[c0 + s].pos;
        if (v->dn_where == Q36CC_HOST) {
            for (int i = 0; i < c->n_layers && ok; i++) {
                if (c->is_attn[i]) continue;
                if (v->host_zero) ok = cc_zero(v->rec[i], 0, nr) && cc_zero(v->ring[i], 0, nc);
                else ok = cc_write(v->rec[i], 0, q->DN_rec[i], nr * sizeof(float)) &&
                          cc_write(v->ring[i], 0, q->DN_conv[i], nc * sizeof(float));
            }
            v->dn_where = Q36CC_BOTH;
        }
        for (int i = 0; i < c->n_layers && ok; i++) {
            if (c->is_attn[i] && q36_kv_rows(m, i) != m->max_t && v->kv_valid[i] > pos)   /* a ring rewound */
                v->kv_valid[i] = pos - c->window + 1 > 0 ? pos - c->window + 1 : 0;
            if (!c->is_attn[i] || v->kv_valid[i] >= pos) continue;
            int t0 = v->kv_valid[i], R = q36_kv_rows(m, i) != m->max_t ? m->kv_ring : 0;
            if (R) {
                const int dring = q36cc_ring(m, i) != 0;
                if (t0 < pos - c->window + 1) t0 = pos - c->window + 1;
                if (t0 < 0) t0 = 0;
                for (int t = t0; t < pos && ok; ) {
                    int r = t % R, run = pos - t < R - r ? pos - t : R - r;
                    for (int h = 0; h < KV && ok; h++) {
                        size_t src = ((size_t)h * R + r) * kvd, dst = dring ? src : ((size_t)h * v->cap + t) * kvd;
                        ok = q36cc_kv_up(v->kc[i], dst, q->K[i], (int64_t)src, (size_t)run * kvd) &&
                             q36cc_kv_up(v->vc[i], dst, q->V[i], (int64_t)src, (size_t)run * kvd);
                    }
                    t += run;
                }
            } else
                for (int h = 0; h < KV && ok; h++) {
                    size_t src = ((size_t)h * m->max_t + t0) * kvd, dst = ((size_t)h * v->cap + t0) * kvd;
                    ok = q36cc_kv_up(v->kc[i], dst, q->K[i], (int64_t)src, (size_t)(pos - t0) * kvd) &&
                         q36cc_kv_up(v->vc[i], dst, q->V[i], (int64_t)src, (size_t)(pos - t0) * kvd);
                }
            v->kv_valid[i] = pos;
        }
    }
    return ok;
}
static int q36cc_shared(Q36CChain *ch, Model *m, Layer *l, int i, int n) {
    int ok = 1, SI = l->sh_I; (void)m;   /* shared_inter, or a Flint dense layer's MLP width */
    if (SI > 0) {
        CcEw p = {CC_EW_SWIGLU, n * SI, SI, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        int glu = -1;
        /* prism.hadamard: gate and up read the same rotated rows (one sign vector, the hidden width's) */
        CcBuf *in = ch->h2;
        if (l->sh_g.hd || l->sh_u.hd) {
            if (l->sh_g.hd != l->sh_u.hd || !q36cc_hd_in(ch, &l->sh_g, ch->h2, 0, n)) return 0;
            in = ch->hdx;
        }
        /* Packed GGUF gate/up weights use the block matmul, as in the base engine. */
        if (!ch->device_profile || l->sh_g.gq || l->sh_u.gq ||
            (q36_has_request_rules(ch->device_profile) && !q36cc_permits(ch, Q36_SHARED_SWIGLU) && q36cc_swiglu_override() < 0))
            glu = cc_matmul_glu(ch->t_shg[i], ch->t_shu[i], in, ch->hs, n);
        else if (q36cc_shared_swiglu(ch)) {
            if (ch->request_phase == Q36CC_REQUEST_PREFILL && ch->swiglu_pair_rows == n && !ch->mx_rows &&
                q36cc_permits(ch, Q36_SHARED_SWIGLU) && q36cc_swiglu_override() < 0 && SI == 512 &&
                !m->c.router_sigmoid && !q36_dense_l(&m->c, i))
                glu = cc_swiglu_pair_codes(ch->t_shg[i], ch->t_shu[i], in, ch->hs, n);
            else
                glu = cc_matmul_swiglu(ch->t_shg[i], ch->t_shu[i], in, 0, ch->hs, 0, n);
        }
        ok = glu > 0 || (glu < 0 && cc_matmul(ch->t_shg[i], in, 0, ch->gs, 0, n) &&
                                    cc_matmul(ch->t_shu[i], in, 0, ch->us, 0, n) &&
                                    cc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &p));
        ok = ok && q36cc_mm(ch, ch->t_shd[i], &l->sh_d, ch->hs, 0, ch->ds, 0, n);
    }
    if (ok && ch->t_sg[i] && !(ch->rgf[i] && n <= Q36CC_RG_ROWS)) ok = cc_matmul(ch->t_sg[i], ch->h2, 0, ch->sgd, 0, n);
    return ok;
}
/* x += routed + gate * shared, as moe() leaves `out` and layers_forward_range adds it */
/* with y, then x's norm (weights at wo) into y: the next layer's input norm */
static int q36cc_combine(Q36CChain *ch, Model *m, int i, int n, CcBuf *routed, size_t wo, CcBuf *y, float eps) {
    Cfg *c = &m->c;
    if (c->muse) {   /* Muse Spark: the routed sum back to the hidden width, normalised, through the residual gate */
        const int D = c->hidden;
        CcNorm p = {n, D, 1, 0, D, D, 0, D, D, (int)ch->o_pf[i], 0, CC_NORM_PRESCALE, c->post_eps, 1.f};
        CcEw g = {CC_EW_RESGATE, n * D, D, 1, 0, 1, 0, 0, 0, (int)ch->o_rf[i] + D, (int)ch->o_rf[i], 1.f};
        return cc_matmul(ch->t_lu[i], routed, 0, ch->tmp, 0, n) &&
               cc_norm(ch->tmp, ch->prm, ch->tmp, &p) && cc_ew(ch->x, ch->x, ch->tmp, ch->prm, ch->prm, &g) &&
               (!y || q36cc_norm(ch->x, 0, ch->prm, wo, y, 0, n, D, eps));
    }
    const int routed_l = c->n_experts > 0 && !q36_dense_l(c, i), SI = m->L[i].sh_I;   /* a Flint dense layer routes nothing */
    int flags = (routed_l ? 1 : 0) | (SI > 0 ? 2 : 0) | (m->L[i].sh_gate && SI > 0 ? 4 : 0);
    const int rg = ch->rgf[i] && n <= Q36CC_RG_ROWS, E1 = c->n_experts + 1;   /* the gate after the router's logits in lg */
    CcEw p = {CC_EW_COMBINE, n * c->hidden, c->hidden, 1, flags, rg ? E1 : 1, 0, 0, 0, 0, rg ? c->n_experts : 0, 1.f};
    return y ? q36cc_ew_norm(ch, &p, routed, ch->ds, rg ? ch->lg : ch->sgd, wo, y, n, c->hidden, eps)
             : cc_ew(ch->x, ch->x, routed, ch->ds, rg ? ch->lg : ch->sgd, &p);
}
/* COLI_CUDA_CHAIN_FAULT=n: the n-th frame fails (for the tests) */
static int q36cc_frame_begin(Q36CChain *ch) {
    ch->frames++;
    if (ch->fault_at && ch->frames == ch->fault_at) { fprintf(stderr, "[chain] qwen36: fault injected at frame %llu\n", ch->frames); return 0; }
    return cc_begin();
}

/* ---- the routed experts in the frame (cuda_chain.h: cc_route, cc_moe) -----------------
 * A step of up to Q36CC_DM_ROWS rows (decode, a verify) routes on the device and runs the
 * tier's residents on the chain's device there, by address from a table of the tier's
 * tensors: built again when the tier's epoch moved, the tier held for the forward (no
 * swap writes into a resident while it runs). A layer whose experts are all in the table
 * has no host step at all. A layer with some elsewhere (hybrid) signals the host once its
 * routes and rows are down; the host computes the slots the table lacks as the tier's
 * misses always were (qt_cpu_misses: the RAM cache, the disk) while the device computes
 * the rest, and answers in an UP buffer the device waits for before the sum (the host's
 * misses, then the device's slots in rank order: qt_take's order). The host serves a
 * hybrid layer after recording the next one, so the device has that layer queued when the
 * answer lands. The books the host's step kept (the tier's heat, hits and LFRU tick, the
 * resident collection, the hot-pin counts) follow from the ids after the frame, with the
 * K/V rows. Off with cache routing or the agreement meter, a gate bias, groups the kernel
 * does not keep, a tier on more than one device, a format the kernels do not take, or
 * COLI_CUDA_CHAIN_MOE=0. */
#define Q36CC_DM_ROWS 8
static int q36cc_dm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE"); on = !(e && *e == '0'); }
    return on;
}
#ifdef COLI_SYCL
/* A two-B60 prefill exhausted the peer wait even with oneDNN off. Keep the
 * bounded wait intact and require opt-in before opening a shared context. */
static int q36cc_split_wanted(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_SPLIT");
    return e && !strcmp(e, "1") && q36cc_env_on() && q36cc_dm_wanted();
}
/* Two cards (the tier's), the chain on the first: a decode step's routed experts in the frame, each expert on the card
 * the tier holds it on; a prompt chunk's on the first card, its kernels reading the second card's experts over the
 * bus (one card's kernels on the same weights: its bits, where the host's step gave others). The second card needs a chain context of its own and one device context shared with the
 * first (its kernels store into the first card's memory and the other way: cc_peer_*), asked for before the cards
 * open (qt_peer_context_want). 0, said once: the host's step as before. */
static int q36cc_split_setup(Q36CChain *ch) {
    int other = -1;
    for (int k = 0; k < 2; k++) if (qt_chain_device(k) >= 0 && qt_chain_device(k) != ch->dev) other = qt_chain_device(k);
    const char *why = NULL;
    if (other < 0) why = "no second card in the tier";
    else if (!cc_peer_ready()) why = "the backend has no stores from card to card";
    else if (ch->dm_fmt >= 100) why = "a GGUF's experts are not split";
    else {
        int up = cc_init(other);
        cc_device(ch->dev);
        if (!up) why = "no chain context on the second card";
        else if (!cc_peer_ok(other)) why = "the two cards do not share a context (COLI_SYCL_PEER_CONTEXT=0, or the pair cannot)";
    }
    if (why) {
        fprintf(stderr, "[chain] qwen36: two cards, the routed experts through the host as before: %s\n", why);
        return 0;
    }
    ch->dev2 = other; ch->split = 1; ch->split_chunk = cc_moe_join_ready();
    if (ch->split_chunk)
        fprintf(stderr, "[SYCL] qwen36: two cards: a step's routed experts, a prompt chunk's as a decode step's, on the card "
                        "the tier holds each on (cards %d and %d), the second card's rows stored into the first card's memory and "
                        "summed there in rank order (" COLI_GPU_SW "_CHAIN_SPLIT=0: through the host)\n", ch->dev, other);
    else
        fprintf(stderr, "[chain] qwen36: two cards: a decode step's routed experts in the frame on the card the tier holds each on "
                        "(%d and %d), the second card's rows stored into the first's memory and summed there in rank order; a prompt "
                        "chunk's on card %d, reading card %d's experts over the bus (" COLI_GPU_SW "_CHAIN_SPLIT=0: through the host)\n",
                ch->dev, other, ch->dev, other);
    return 1;
}
static int q36cc_head_split_wanted(void) {
    const char *e = getenv("Q36_SYCL_HEAD_SPLIT");
    return !e || strcmp(e, "0") != 0;
}

static void q36cc_join_head(float *out, int rows, int vocab, int v0, const float *left, const float *right) {
    const int v1 = vocab - v0;
    for (int r = 0; r < rows; r++) {
        memcpy(out + (size_t)r * vocab, left + (size_t)r * v0, (size_t)v0 * sizeof(float));
        memcpy(out + (size_t)r * vocab + v0, right + (size_t)r * v1, (size_t)v1 * sizeof(float));
    }
}

/* Two cards (the experts split, q36cc_split_setup): lm_head split by vocabulary. Rows [0, v0) on the first card (a
 * tensor of their own beside the whole head the tier placed there, which the paths outside the chain keep), the rest
 * on the second; v0 a multiple of 1024 near half, so that each card's blocks and tiles of outputs fall where the whole
 * head's do. A step's last rows: each card's kernels on its rows' bytes (the whole head's numbers, row for row), each
 * card's logits to the host by its own copy, the host's pick (argmax, the sampler, the score, the echo) reading them
 * as one row. Only an int8 head the engine holds in RAM as its rows and reads unrotated; else it stays whole. */
static void q36cc_head_setup(Q36CChain *ch, Model *m) {
    const QW *w = &m->lm_head;
    const int V = m->c.vocab, I = m->c.hidden, v0 = (V / 2 + 1023) / 1024 * 1024;
    const char *why = NULL;
    if (!q36cc_head_split_wanted()) why = "Q36_SYCL_HEAD_SPLIT=0";
    else if (!ch->t_lm) why = "it is not on the card";
    else if (!w->q || !w->sc || w->q8r16 || w->q4 || w->h || w->gq || w->hd || w->I != I || w->O != V) why = "not the int8 rows the card's head was made from";
    else if (v0 < 1024 || v0 >= V) why = "too few rows";
    else if (!(ch->t_lm0 = (ColiCudaTensor *)qt_lmhead_part(w->q, w->sc, I, V, 0, v0, ch->dev)) ||
             !(ch->t_lm1 = (ColiCudaTensor *)qt_lmhead_part(w->q, w->sc, I, V, v0, V - v0, ch->dev2))) why = "the tier did not place its halves";
    if (why) {
        ch->t_lm0 = ch->t_lm1 = NULL;   /* a half placed stays the tier's until it shuts down */
        fprintf(stderr, "[SYCL] qwen36: two cards: lm_head whole on card %d (%s)\n", ch->dev, why);
        return;
    }
    ch->head_v0 = v0;
    fprintf(stderr, "[SYCL] qwen36: two cards: lm_head split by vocabulary, rows 0..%d on card %d and %d..%d on card %d, each card's "
                    "logits to the host by its own copy\n", v0 - 1, ch->dev, v0, V - 1, ch->dev2);
}
#endif
/* More than one card in the tier on CUDA: the chain on one, and a step's slots whose expert the tier holds on another
 * card computed there in the frame (q36cc_dm_layer). Without it the chain kept a step's routed experts out of the
 * frame with more than one card. COLI_CUDA_CHAIN_PEER=0: that path. */
static int q36cc_peer_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PEER"); on = !(e && *e == '0'); }
    return on;
}
/* the other cards' chain contexts and the copies between them and the chain's card, once; 0 (said): the routed
 * experts out of the frame, as before */
static int q36cc_peer_setup(Q36CChain *ch) {
    const char *why = NULL;
    int pn = 0, pdev[Q36CC_PEERS];
    for (int k = 0; k < qt_chain_devices(); k++) {
        const int d = qt_chain_device(k);
        if (d >= 0 && d != ch->dev && pn < Q36CC_PEERS) pdev[pn++] = d;
    }
    if (!pn) why = "no other card in the tier";
    else if (!cc_peer_chunk_ready()) why = "the backend has no copies from card to card";
    else if (ch->dm_fmt < 100) why = "only a GGUF's experts";
    for (int p = 0; !why && p < pn; p++) {
        const int up = cc_init(pdev[p]);
        cc_device(ch->dev);
        if (!up) why = "no chain context on another card";
        else if (!cc_peer_copy_ok(pdev[p])) why = "no copies between the cards";
    }
    cc_device(ch->dev);
    if (why) {
        fprintf(stderr, "[chain] qwen36: more than one card: the routed experts out of the frame (%s)\n", why);
        return 0;
    }
    ch->pn = pn; memcpy(ch->pdev, pdev, sizeof pdev); ch->peer = 1; ch->p_pend = -1;
    fprintf(stderr, "[chain] qwen36: more than one card: a step's slots on the other %d card%s in the frame (their rows and routes "
                    "copied there, their experts' rows copied back and summed on card %d in rank order; " COLI_GPU_SW "_CHAIN_PEER=0: "
                    "out of the frame)\n", pn, pn > 1 ? "s" : "", ch->dev);
    return 1;
}
static int q36cc_dm_able(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int E = c->n_experts, K = c->topk, ng = c->n_group > 1 && c->n_group <= E ? c->n_group : 1;
#ifdef COLI_SYCL
    const int two = qt_chain_devices() == 2 && q36cc_split_wanted(), peer = 0;
#else
    const int two = 0, peer = qt_chain_devices() > 1 && q36cc_peer_wanted();
#endif
    if (!q36cc_dm_wanted() || !cc_moe_ready() || E <= 0 || E > CC_ROUTE_EMAX || K < 1 || K > 32 || g_cache_route || g_route_agree ||
        c->has_bias || !qt_experts_on() || (qt_chain_devices() != 1 && !two && !peer)) return 0;
    if (ng > 1 && (ng > 64 || E % ng || c->topk_group < 1 || c->topk_group > ng)) return 0;
    if (!qt_chain_format(&ch->dm_fmt, &ch->dm_gs)) return 0;
    if (c->hidden % 32 || c->inter % 32 || c->hidden > CC_MOE_DIM_MAX || c->inter > CC_MOE_DIM_MAX ||
        (ch->dm_fmt == 4 && (ch->dm_gs < 16 || ch->dm_gs % 16))) return 0;
    for (int i = 0; ch->dm_fmt >= 100 && i < c->n_layers; i++) {   /* a GGUF's experts: every layer's types, cc_moe's */
        int fg, fd;
        if (!qt_chain_layer_format(i, &fg, &fd) || !cc_moe_block_type(fg - 100) || !cc_moe_block_type(fd - 100)) return 0;
    }
#ifdef COLI_SYCL
    return two ? q36cc_split_setup(ch) : 1;
#else
    return peer ? q36cc_peer_setup(ch) : 1;
#endif
}
static void q36cc_kv_down_slot(Q36CChain *ch, Model *m, int i, int n, int pb, int slot, int ordered_books) {
    Cfg *c = &m->c; int kvo = c->kv_heads * c->k_head_dim;
    if (!c->is_attn[i]) return;
    const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)ch->attn_ord[i] * 2 * ch->rows * kvo;
    const int R = q36_kv_rows(m, i) != m->max_t ? m->kv_ring : 0;   /* a sliding layer's ring on the host */
    if (ch->mx_rows) {   /* a multiplexed step: each row into its own conversation's cache */
        for (int s = 0; s < n; s++) {
            Q36Seq *q = ch->mx_rows[s].seq;
            int pos = ch->mx_rows[s].pos;
            for (int h = 0; h < c->kv_heads; h++) {
                size_t dst = q36_kv_at(m, i, h, pos), src = (size_t)s * kvo + (size_t)h * c->k_head_dim;
                q36_kv_put(q->K[i], (int64_t)dst, kv + src, c->k_head_dim);
                q36_kv_put(q->V[i], (int64_t)dst, kv + (size_t)ch->rows * kvo + src, c->k_head_dim);
            }
            if (R && q->ring_pos) q->ring_pos[pos % R] = pos;
        }
        return;
    }
    if (ordered_books && ch->device_profile && q36cc_kvh() && R == 0 && (c->k_head_dim & 1) == 0) {
        size_t words = (size_t)n * (size_t)(c->k_head_dim / 2);
        const float *kvs = kv + (slot ? ((size_t)ch->rows * kvo) / 2 : 0);
        #pragma omp parallel for collapse(2) schedule(static) if (n >= 64)
        for (int h = 0; h < c->kv_heads; h++) {
            for (int s0 = 0; s0 < n; s0 += 64) {
                int ns = n - s0 < 64 ? n - s0 : 64;
                size_t dst = q36_kv_at(m, i, h, pb + s0);
                size_t off = (size_t)h * words + (size_t)s0 * (size_t)(c->k_head_dim / 2);
                size_t bytes = (size_t)ns * (size_t)c->k_head_dim * sizeof(uint16_t);
                memcpy(q36_kv_ptr(m->K[i], dst), kvs + off, bytes);
                memcpy(q36_kv_ptr(m->V[i], dst), kvs + (size_t)ch->rows * kvo + off, bytes);
            }
        }
        return;
    }
    #pragma omp parallel for schedule(static) if (ch->device_profile && ordered_books && R == 0 && n >= 64)
    for (int s = 0; s < n; s++) {
        for (int h = 0; h < c->kv_heads; h++) {
            size_t dst = q36_kv_at(m, i, h, pb + s), src = (size_t)s * kvo + (size_t)h * c->k_head_dim;
            q36_kv_put(m->K[i], (int64_t)dst, kv + src, c->k_head_dim);
            q36_kv_put(m->V[i], (int64_t)dst, kv + (size_t)ch->rows * kvo + src, c->k_head_dim);
        }
        if (R && m->ring_pos) m->ring_pos[(pb + s) % R] = pb + s;
    }
}
static void q36cc_kv_down(Q36CChain *ch, Model *m, int i, int n, int pb, int ordered_books) {
    q36cc_kv_down_slot(ch, m, i, n, pb, ch->kv_slot, ordered_books);
}
/* Fault in newly mmap'd host K/V cache pages across OpenMP threads while the GPU executes the chunk. */
static void q36cc_kv_prefault(Model *m, int n, int pb) {
    Cfg *c = &m->c;
    if (!q36cc_kvh() || n < 64) return;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < c->n_layers; i++) {
        for (int h = 0; h < c->kv_heads; h++) {
            if (!c->is_attn[i]) continue;
            if (q36_kv_rows(m, i) != m->max_t && m->kv_ring > 0) continue;
            size_t dst = q36_kv_at(m, i, h, pb);
            size_t bytes = (size_t)n * (size_t)c->k_head_dim * sizeof(uint16_t);
            volatile uint8_t *pk = (volatile uint8_t *)q36_kv_ptr(m->K[i], dst);
            volatile uint8_t *pv = (volatile uint8_t *)q36_kv_ptr(m->V[i], dst);
            for (size_t off = 0; off < bytes; off += 4096) {
                pk[off] = 0;
                pv[off] = 0;
            }
            if (bytes > 0) {
                pk[bytes - 1] = 0;
                pv[bytes - 1] = 0;
            }
        }
    }
}
/* A prompt chunk routes nearly every expert of a layer, and the host's step costs per row
 * where a copy over the bus costs per expert: more than Q36CC_STAGE_ROWS rows copy a layer's
 * experts in the tier's host pool (its RAM cache, page-locked) into dm_stage and run them
 * with the residents, the copy of the next such layer on the copy stream while the device
 * works through the layers before it. dm_stage holds the most experts any layer has there, in
 * two banks the staged layers take in turn: a layer's copy runs beside the layer before's
 * experts (a Colab T4 with the residents spread has 91 experts a layer to copy, two banks of
 * 91). Two banks only where both fit in the E experts
 * q36cc_rows_max sets aside (and q36cc_mirror_room, where the staging is not yet there); with
 * whole layers on the card (256 to copy) or few residents it is one, and the copy of a layer
 * waits for the experts of the layer before. The table points each such expert at its bank
 * there (planar, as the RAM holds it). 0: no VRAM for it. */
#define Q36CC_STAGE_ROWS 32
/* The host pool follows the residents (qt_chain_host_follow) before a prompt chunk of
 * Q36CC_FOLLOW_ROWS rows or more: the experts that left the card join it, those that came in
 * leave it, or a layer holding one that left goes to the host's step whole. A smaller chunk
 * leaves it behind for the next large one. Where the warm start pooled every expert, the
 * residents' too (qt_chain_host_all), the follow does nothing: an expert that left is in the
 * pool already, and the staged table follows the residents by the tier's epoch. On the Colab T4 high-RAM VM of the measures
 * (docs/experiments/qwen36-cuda-host-pool-follow-2026-10-26) a follow costs about 0.3 ms an
 * expert moved. On another VM of the same shape an earlier version, which followed before
 * every chunk of more than 32 rows, moved 317 + 317 experts in 193 ms before a 36-row chunk
 * and saved about 50 ms of it, while a 348-row chunk after 50 + 50 moves saved 1.1 s: through
 * those two points the follow pays from about 80 rows, and at 128 the copies save about
 * twice the 193 ms (threshold.txt there). */
#define Q36CC_FOLLOW_ROWS 128
/* A chunk of up to this many rows routes to only a part of a layer's experts: each staged layer
 * copies just those, after its router (the host waits there for the routes, so the copy no
 * longer overlaps the layer before). A longer chunk routes to nearly all of them and the whole
 * copy, overlapped, is faster (the threshold is from a Colab T4 with 3635 experts in the host
 * pool, before the pool followed the residents: there 384 rows gained nothing). */
#define Q36CC_ROUTED_ROWS 256
/* a chunk of n rows in format fmt copies only its routed experts: a short one on the int4 table (fmt 2 per
 * row, 4 per group, planar blocks or pairs alike: q36cc_stage_table gives each expert the same two regions,
 * its matrices then its scales, and dm_frx lists them); a GGUF's (fmt 100 and up) copies whole layers, its
 * staged table keeping one or three regions an expert and no such list. The formats with no staged table
 * (1, 8) never stage. */
static int q36cc_routes_only(int n, int fmt) { return n <= Q36CC_ROUTED_ROWS && (fmt == 2 || fmt == 4); }
/* the staging's banks: two where both fit in the E experts q36cc_rows_max sets aside, else one */
static int q36cc_stage_banks(int hmax, int E) { return hmax > 0 && 2 * hmax <= E ? 2 : 1; }
/* Promotions (qt_chain_promote): after a decode-sized step, up to this many of its misses move
 * into the buffers of the coldest residents by this conversation's routes. The chain copies
 * each newcomer's RAM bytes into a page-locked staging slot and from there into the victim's
 * device buffers on its copy stream, while the next steps run; once the copies landed the tier
 * hands the buffers to the newcomer (qt_chain_promote_done) and the table takes the change
 * entry by entry (qt_chain_changes). The victim computes on the CPU from the next step on. The
 * warm start's set comes from the history, and a conversation's experts drift from it.
 * COLI_CUDA_CHAIN_PROMOTE=0 keeps the warm start's set, =n sets the rate (qwen38's chain reads
 * the same knob). The brake: where the last Q36CC_PROMO_WIN decode steps found at least
 * COLI_CUDA_CHAIN_PROMOTE_HITS percent (75) of their routes on the card, the step promotes
 * nothing -- a conversation the history fits (80-82 % on an RTX 3070) pays for every swap (a
 * promoted expert displaces a resident the history still routes to) and gains little; at 80 the
 * brake was marginal for it. It holds only where the warm start's set came from a history
 * (HEAT_FILE). Without one the set is the experts in index order, no conversation's, and the
 * brake starts off: on a T4 (64 % of the experts resident) it held a story at 78-79 % hits,
 * where the promotions reach 86-94 % and a token costs 7-17 % less; on an RTX 3070 about 2 %
 * either way. The variable, when set, wins; 0 brakes never. */
#define Q36CC_PROMOTE 4
#define Q36CC_PROMO_HITS 75
#define QT_CHG_LIST 512   /* residency changes read at once (the tier's ring holds as many) */
static int q36cc_promote_rate(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE"); return e && *e ? atoi(e) : Q36CC_PROMOTE; }
static int q36cc_promote_hits(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_HITS");
    int h = e && *e ? atoi(e) : qt_chain_history() ? Q36CC_PROMO_HITS : 0;
    return h < 0 ? 0 : h > 100 ? 100 : h;
}
/* entry (i, e) of the host's table from the tier: 1 resident on this device */
static int q36cc_dm_entry_at(CcExpert *x, int i, int e, int dev) {
    ColiCudaTensor *g, *u, *d;
    memset(x, 0, sizeof *x);
    int on = qt_chain_resident(i, e, dev, &g, &u, &d) && cc_tensor_dev(g, &x->g, &x->gs, NULL) &&
             cc_tensor_dev(u, &x->u, &x->us, NULL) && cc_tensor_dev(d, &x->d, &x->ds, NULL);
    if (!on) memset(x, 0, sizeof *x);
    return on;
}
static int q36cc_dm_entry(Q36CChain *ch, int E, int i, int e) { return q36cc_dm_entry_at(&ch->dm_host[(size_t)i * E + e], i, e, ch->dev); }
/* the pairs whose copies landed: the tier hands the buffers over; then this step's promotions,
 * unless the brake holds: the last Q36CC_PROMO_WIN decode steps (this one among them, rows
 * rows each) found promo_hits percent or more of their routes on the card */
static void q36cc_promote(Q36CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int D = c->hidden, I = c->inter, K = c->topk;
    if (ch->promo_rate <= 0) return;
    double t0 = tm_now();
    unsigned route = (unsigned)((ch->dm_steps - ch->pr_steps0) * (unsigned long long)rows * (unsigned long long)K), miss = (unsigned)(ch->dm_pairs - ch->pr_pairs0);
    ch->pr_steps0 = ch->dm_steps; ch->pr_pairs0 = ch->dm_pairs;
    ch->pr_wroute[ch->pr_wi] = route; ch->pr_wmiss[ch->pr_wi] = miss;
    ch->pr_wi = (ch->pr_wi + 1) % Q36CC_PROMO_WIN; if (ch->pr_wn < Q36CC_PROMO_WIN) ch->pr_wn++;
    int w = 0;
    for (int p = 0; p < ch->pr_npend; p++) {
        if (!cc_host_up_done(ch->pr_pend[p].tk)) { ch->pr_pend[w++] = ch->pr_pend[p]; continue; }
        qt_chain_promote_done(ch->pr_pend[p].ci, ch->pr_pend[p].vi, 1);
        ch->pr_busy[ch->pr_pend[p].slot] = 0; ch->dm_landed++;
    }
    ch->pr_npend = w;
    int room = Q36CC_PROMO_SLOTS - ch->pr_npend, max = room < ch->promo_rate ? room : ch->promo_rate;
    if (max > 0 && ch->promo_hits > 0) {
        unsigned long long wr = 0, wm = 0;
        for (int j = 0; j < ch->pr_wn; j++) { wr += ch->pr_wroute[j]; wm += ch->pr_wmiss[j]; }
        if (wr > 0 && (wr - wm) * 100 >= (unsigned long long)ch->promo_hits * wr) { max = 0; ch->pr_braked++; }
    }
    if (max <= 0) { qt_chain_promote(0, NULL); ch->promo_ms += tm_now() - t0; return; }   /* the step's misses dropped: the tier's list is a step's */
    QtPromo pr[Q36CC_PROMO_SLOTS];
    const int defer_staging = ch->device_profile && (ch->device_profile == Q36_GPU_A100 || q36cc_permits(ch, Q36_ASYNC_COPIES));
    int n = defer_staging ? qt_chain_promote(max, pr) : 0;
    if (defer_staging && n <= 0) { ch->promo_ms += tm_now() - t0; return; }
    if (!ch->pr_buf) {   /* the staging: three matrices and their scales an expert, 256-byte aligned */
        size_t mb = ch->dm_fmt == 2 || ch->dm_fmt == 4 ? (size_t)D * I / 2 : (size_t)D * I, sb = (size_t)(2 * I + D) * sizeof(float);
        if (ch->dm_fmt == 4) sb = (size_t)(2 * I * ((D + ch->dm_gs - 1) / ch->dm_gs) + D * ((I + ch->dm_gs - 1) / ch->dm_gs)) * sizeof(float);
        ch->pr_stride = (3 * mb + sb + 255) / 256 * 256;
        if (!cc_host_up_ready() || !cc_reserve(&ch->pr_buf, ch->pr_stride * Q36CC_PROMO_SLOTS, CC_UP)) {
            for (int k = 0; k < n; k++) qt_chain_promote_done(pr[k].ci, pr[k].vi, 0);
            fprintf(stderr, "[chain] qwen36: no page-locked staging for promotions; the warm start's set stays\n");
            ch->promo_rate = 0; return;
        }
    }
    if (!defer_staging) n = qt_chain_promote(max, pr);
    /* the step's copies in one call (cc_host_up_many), its pending pairs from p0 on one ticket */
    void *ud[6 * Q36CC_PROMO_SLOTS]; const void *us[6 * Q36CC_PROMO_SLOTS]; size_t ub[6 * Q36CC_PROMO_SLOTS];
    int nu = 0, p0 = ch->pr_npend;
#ifdef COLI_SYCL
    const void *last_arena = NULL;
#endif
    for (int k = 0; k < n; k++) {
        QtPromo *q = &pr[k];
        int slot = -1;
        for (int j = 0; j < Q36CC_PROMO_SLOTS; j++) if (!ch->pr_busy[j]) { slot = j; break; }
        const void *wg, *wu, *wd; const float *sg, *su, *sd;
        if (slot < 0 || 3 * q->mb + 2 * q->sb_gu + q->sb_d > ch->pr_stride ||
            !cc_tensor_dev(q->tg, &wg, &sg, NULL) || !cc_tensor_dev(q->tu, &wu, &su, NULL) || !cc_tensor_dev(q->td, &wd, &sd, NULL)) {
            qt_chain_promote_done(q->ci, q->vi, 0); continue;
        }
        char *st = (char *)cc_ptr(ch->pr_buf) + (size_t)slot * ch->pr_stride, *sc = st + 3 * q->mb;
        qt_chain_promote_stage(st, q);
        void *dd[6] = {(void *)wg, (void *)wu, (void *)wd, (void *)sg, (void *)su, (void *)sd};
        const void *ss[6] = {st, st + q->mb, st + 2 * q->mb, sc, sc + q->sb_gu, sc + 2 * q->sb_gu};
        const size_t bb[6] = {q->mb, q->mb, q->mb, q->sb_gu, q->sb_gu, q->sb_d};
        for (int j = 0; j < 6; j++) { ud[nu] = dd[j]; us[nu] = ss[j]; ub[nu++] = bb[j]; }
#ifdef COLI_SYCL
        nu = q36_upload_coalesce(nu, ud, us, ub, q->upload, st, ch->pr_stride, &last_arena);
#endif
        ch->pr_busy[slot] = 1;
        ch->pr_pend[ch->pr_npend].ci = q->ci; ch->pr_pend[ch->pr_npend].vi = q->vi; ch->pr_pend[ch->pr_npend].slot = slot;
        ch->pr_pend[ch->pr_npend].tk = 0; ch->pr_npend++;
        ch->dm_promoted++;
    }
    unsigned tk = 0;
    if (nu && cc_host_up_many(ud, us, ub, nu, &tk)) {
        for (int p = p0; p < ch->pr_npend; p++) ch->pr_pend[p].tk = tk;
#ifdef COLI_SYCL
        ch->pr_copies += (unsigned)nu;
#endif
    } else if (nu) {   /* refused, maybe after some copies went (cc_host_up_many): the victims' buffers hold neither now,
                      * and a late copy may still land in them, so the tier leaves their slots out of use (-1) */
        for (int p = p0; p < ch->pr_npend; p++) { qt_chain_promote_done(ch->pr_pend[p].ci, ch->pr_pend[p].vi, -1); ch->pr_busy[ch->pr_pend[p].slot] = 0; ch->dm_promoted--; }
        ch->pr_npend = p0;
    }
    ch->promo_ms += tm_now() - t0;
}
/* at the chain's end: the copies in flight finished first (cc_finish), the pairs settled */
static void q36cc_promote_settle(Q36CChain *ch) {
    for (int p = 0; p < ch->pr_npend; p++) { qt_chain_promote_done(ch->pr_pend[p].ci, ch->pr_pend[p].vi, cc_host_up_done(ch->pr_pend[p].tk)); ch->pr_busy[ch->pr_pend[p].slot] = 0; }
    ch->pr_npend = 0;
}
/* The staging buffer for a layer's host-pool experts. With the residents spread over the layers hmax (the most
 * experts one layer has off the card) starts below the layer's 256 and every promotion can raise it; cc_reserve
 * makes the new buffer before it frees the old one, so each growth wanted both at once. On an 8 GB card the
 * second allocation failed in the middle of a conversation and the staging stayed off for the process (the
 * RTX 3070 agent session in docs/experiments). A bigger buffer takes the old one's place: free it first. */
static int q36cc_stage_reserve(CcBuf **stage, size_t bytes) {
    if (*stage && cc_bytes(*stage) < bytes) { cc_free(*stage); *stage = NULL; }
    return cc_reserve(stage, bytes, CC_DEV);
}
/* A GGUF layer's expert in the staging: its gate, up and down rows as the file has them, which the
 * device reads in place where a row is whole words (bd_rows_copy pads the others); mg a gate's (or
 * an up's) bytes, md a down's. 0: rows of other widths, the layer's experts the host's. */
static int q36cc_gguf_dims(Model *m, int i, size_t *mg, size_t *md) {
    if (!m->gqx || i < 0 || i >= m->c.n_layers) return 0;
    const int D = q36_eh(&m->c), I = m->c.inter;   /* the file's types, the tier's (qt_init_gguf) */
    int64_t rg = gq_row_bytes(m->gqx[i].tg, D), rd = gq_row_bytes(m->gqx[i].td, I);
    if (rg <= 0 || rd <= 0 || rg % 4 || rd % 4) return 0;
    *mg = (size_t)rg * I; *md = (size_t)rd * D;
    return 1;
}
/* the staging's VRAM back (the mirrors or the step's buffers need it): a prompt chunk's experts in
 * the host pool go to the host's step from here on; 1 when there was one */
static int q36cc_stage_drop(Q36CChain *ch) {
    if (!ch->dm_stage) return 0;
    cc_free(ch->dm_stage); ch->dm_stage = NULL; ch->dm_stage_off = 1;
    fprintf(stderr, "[chain] qwen36: the staging of the host pool's experts gives its device memory back; a prompt chunk's go "
                    "to the host's step from here on\n");
    return 1;
}
/* the mirrors' bytes on the device now */
static size_t q36cc_mirror_held(Q36CChain *ch, Model *m) {
    size_t b = 0;
    for (int i = 0; i < m->c.n_layers; i++) if (m->c.is_attn[i] && q36cc_kv_owner(m, i) == 0) b += cc_bytes(ch->kc[i]) + cc_bytes(ch->vc[i]);
    return b;
}
/* The staged table of a GGUF's experts (q36cc_stage_table): each layer's experts in the host pool
 * at slots of the largest layer's three matrices, 256-byte aligned each; one copy an expert where
 * its gate and up end on 256 bytes (its rows back to back as the RAM holds them), else three. */
#define Q36CC_STAGE_PART_LEAST 32   /* a partial staging's fewest experts a layer */
static int q36cc_stage_table_gguf(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts;
    size_t ne = (size_t)L * E, stride = 0;
    int hmax = 0, tot = 0;
    for (int i = 0; i < L; i++) {
        size_t mg, md;
        if (q36_dense_l(c, i) || !q36cc_gguf_dims(m, i, &mg, &md)) continue;
        size_t st = 2 * ((mg + 255) / 256 * 256) + (md + 255) / 256 * 256;
        if (st > stride) stride = st;
        int h = 0;
        for (int e = 0; e < E; e++) {
            const void *w; const float *sc; size_t a, b;
            if (!ch->dm_res[(size_t)i * E + e] && qt_chain_host(i, e, &w, &a, &sc, &b) && a == 2 * mg + md) h++;
        }
        if (h > hmax) hmax = h;
        tot += h;
    }
    if (!ch->dm_hostb) {
        ch->dm_hostb = malloc(ne * sizeof(CcExpert));
        ch->dm_partb = calloc(L, sizeof(int)); ch->dm_fro = calloc(L, sizeof(int)); ch->dm_frn = calloc(L, sizeof(int));
        if (!ch->dm_hostb || !ch->dm_partb || !ch->dm_fro || !ch->dm_frn) return 0;
    }
    CcFetch *fr = realloc(ch->dm_fr, (size_t)(3 * tot + 1) * sizeof(CcFetch));
    if (!fr) return 0;
    ch->dm_fr = fr;
    /* the room the tier left the mirrors at the context's length stays free (a window's or sinks'
     * model's, q36cc_mirror_bytes): another model's mirrors take the staging's memory back when
     * they grow (q36cc_stage_drop). Kept for every model, Qwen3.6 UD-Q4_K_M with 7 GiB free kept
     * 1.3 GB that no one had set aside and found none to stage in: 97 tok/s for any prompt. */
    size_t fb = 0, tb = 0, full = q36cc_mirror_bytes(m, q36_cache_target()), held = q36cc_mirror_held(ch, m);
    size_t left = full > held ? full - held : 0;
    if (ch->dm_stage_cap > 0 && hmax > ch->dm_stage_cap) hmax = ch->dm_stage_cap;
    size_t need = (size_t)(hmax ? hmax : 1) * stride;
    const size_t keep = left + ((size_t)256 << 20);
    if (!ch->dm_stage && coli_cuda_mem_info(ch->dev, &fb, &tb) && fb < need + keep) {
        /* not every host-pool expert of the fullest layer fits beside the mirrors' room: as many as do, the others
         * the host's step (dm_partb). An 8 GB card with Qwen3.6 UD-Q4_K_M at a 32K context had room for 150 of its
         * ~210, and its 12.5K prompt ran every one on the host's step instead: 254 s. Q36_STAGE_PART=0: none then */
        static int part = -1;
        if (part < 0) { const char *e = getenv("Q36_STAGE_PART"); part = !(e && *e == '0'); }
        const size_t fit = stride && fb > keep ? (fb - keep) / stride : 0;
        if (!part || fit < Q36CC_STAGE_PART_LEAST || (int)fit >= hmax) return 0;
        fprintf(stderr, "[chain] qwen36: a prompt chunk stages %zu of a layer's up to %d host-pool experts (%.2f GB free, "
                        "%.2f GB kept for the mirrors); the others go to the host's step (Q36_STAGE_PART=0: none staged)\n",
                fit, hmax, fb / 1073741824.0, left / 1073741824.0);
        hmax = ch->dm_stage_cap = (int)fit;
    }
    if (!stride || !q36cc_stage_reserve(&ch->dm_stage, (size_t)(hmax ? hmax : 1) * stride) ||
        !cc_reserve(&ch->dm_tabb, ne * sizeof(CcExpert), CC_DEV)) return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base) return 0;
    int k = 0;
    for (int i = 0; i < L; i++) {
        size_t mg = 0, md = 0;
        const int dims = !q36_dense_l(c, i) && q36cc_gguf_dims(m, i, &mg, &md);
        const size_t ag = (mg + 255) / 256 * 256;
        const int one = mg % 256 == 0;   /* gate and up end on 256 bytes: the rows as they are, one copy */
        int h = 0, miss = 0;
        ch->dm_fro[i] = k;
        for (int e = 0; e < E; e++) {
            size_t j = (size_t)i * E + e;
            CcExpert *x = &ch->dm_hostb[j];
            const void *w; const float *sc; size_t a, b;
            *x = ch->dm_host[j];
            if (ch->dm_res[j]) continue;
            memset(x, 0, sizeof *x);
            if (!dims || h >= hmax || k + 3 > 3 * tot || !qt_chain_host(i, e, &w, &a, &sc, &b) || a != 2 * mg + md) { miss = 1; continue; }
            const size_t at = (size_t)h * stride;
            const char *g = base + at;
            x->g = g; x->u = g + ag; x->d = g + 2 * ag;
            if (one) fr[k++] = (CcFetch){w, at, 2 * mg + md};
            else {
                fr[k++] = (CcFetch){w, at, mg};
                fr[k++] = (CcFetch){(const char *)w + mg, at + ag, mg};
                fr[k++] = (CcFetch){(const char *)w + 2 * mg, at + 2 * ag, md};
            }
            h++;
        }
        ch->dm_frn[i] = k - ch->dm_fro[i]; ch->dm_partb[i] = miss;
    }
    return cc_begin() && cc_write(ch->dm_tabb, 0, ch->dm_hostb, ne * sizeof(CcExpert)) && cc_submit(1);
}
/* An int4 expert in the host pool (fmt 4 per group, fmt 2 per row): each matrix's mb bytes, the
 * scales of gate and of up ngu each, of down nd. */
static void q36cc_i4_dims(const Q36CChain *ch, const Model *m, size_t *mb, size_t *ngu, size_t *nd) {
    const int D = m->c.hidden, I = m->c.inter, gs = ch->dm_fmt == 4 ? ch->dm_gs : 0;
    *mb = (size_t)D * I / 2;
    *ngu = gs > 0 ? (size_t)I * ((D + gs - 1) / gs) : (size_t)I;
    *nd = gs > 0 ? (size_t)D * ((I + gs - 1) / gs) : (size_t)D;
}
static int q36cc_stage_table(Q36CChain *ch, Model *m) {
    if (ch->dm_fmt >= 100) return q36cc_stage_table_gguf(ch, m);
    if (ch->dm_fmt != 2 && ch->dm_fmt != 4) return 0;
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts;
    size_t mb, nsc, nsd;
    q36cc_i4_dims(ch, m, &mb, &nsc, &nsd);
    const int planar = qt_chain_host_planar();   /* planar blocks (the shared kernel's RAM), else the residents' pairs */
    size_t ne = (size_t)L * E, wb = 3 * mb, sb = (2 * nsc + nsd) * sizeof(float);
    size_t wa = (wb + 255) / 256 * 256, stride = wa + (sb + 255) / 256 * 256;
    int hmax = 0, tot = 0;
    if (!ch->dm_hostb) {
        ch->dm_hostb = malloc(ne * sizeof(CcExpert));
        ch->dm_partb = calloc(L, sizeof(int)); ch->dm_fro = calloc(L, sizeof(int)); ch->dm_frn = calloc(L, sizeof(int));
        ch->dm_bank = calloc(L, sizeof(int));
        ch->dm_frx = malloc(ne * sizeof(int)); ch->dm_used = malloc((size_t)E); ch->dm_rfr = malloc((size_t)2 * E * sizeof(CcFetch));
        if (!ch->dm_hostb || !ch->dm_partb || !ch->dm_fro || !ch->dm_frn || !ch->dm_bank || !ch->dm_frx || !ch->dm_used || !ch->dm_rfr) return 0;
    }
    for (int i = 0; i < L; i++) {
        int h = 0, none = 0;
        for (int e = 0; e < E; e++) {
            const void *w; const float *sc; size_t a, b;
            if (ch->dm_res[(size_t)i * E + e]) continue;
            if (!qt_chain_host(i, e, &w, &a, &sc, &b)) { none = 1; continue; }   /* in neither: the host's step */
            if (a != wb || b != sb) return 0;   /* not the layout the table describes */
            h++;
        }
        if (h > hmax) hmax = h;
        tot += h;
        ch->dm_bank[i] = h > 0 && !none ? 0 : -1;   /* a staged layer: its bank below */
    }
    CcFetch *fr = realloc(ch->dm_fr, (size_t)(2 * tot + 1) * sizeof(CcFetch));
    if (!fr) return 0;
    ch->dm_fr = fr;
    size_t bank = (size_t)(hmax ? hmax : 1) * stride;
    int banks = cc_fetch_at_ready() ? q36cc_stage_banks(hmax, E) : 1;
    if (banks > 1 && !q36cc_stage_reserve(&ch->dm_stage, 2 * bank)) banks = 1;
    if (!q36cc_stage_reserve(&ch->dm_stage, bank) || !cc_reserve(&ch->dm_tabb, ne * sizeof(CcExpert), CC_DEV))
        return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base) return 0;
    if (banks != ch->dm_banks)
        fprintf(stderr, "[chain] qwen36: a prompt chunk stages the host pool's experts in %d bank%s of %d experts\n",
                banks, banks == 1 ? "" : "s", hmax);
    ch->dm_banks = banks;
    int k = 0, ns = 0;
    for (int i = 0; i < L; i++) {
        int h = 0, miss = 0, sl = 0;
        if (ch->dm_bank[i] >= 0) ch->dm_bank[i] = sl = ns++ % banks;   /* the staged layers take the banks in turn */
        ch->dm_fro[i] = k;
        for (int e = 0; e < E; e++) {
            size_t j = (size_t)i * E + e;
            CcExpert *x = &ch->dm_hostb[j];
            const void *w; const float *sc; size_t a, b;
            *x = ch->dm_host[j];
            ch->dm_frx[j] = -1;
            if (ch->dm_res[j]) continue;
            memset(x, 0, sizeof *x);
            if (h >= hmax || k + 2 > 2 * tot || !qt_chain_host(i, e, &w, &a, &sc, &b) || a != wb || b != sb) { miss = 1; continue; }
            size_t at = ((size_t)sl * hmax + h) * stride;
            const char *g = base + at;
            x->g = g; x->u = g + mb; x->d = g + 2 * mb;
            x->gs = (const float *)(g + wa); x->us = x->gs + nsc; x->ds = x->gs + 2 * nsc;
            x->planar = planar;
            ch->dm_frx[j] = k;
            fr[k++] = (CcFetch){w, at, wb};
            fr[k++] = (CcFetch){sc, at + wa, sb};
            h++;
        }
        ch->dm_frn[i] = k - ch->dm_fro[i]; ch->dm_partb[i] = miss;
        if ((ch->dm_bank[i] >= 0) != (ch->dm_frn[i] > 0 && !miss)) return 0;   /* the two passes disagree */
    }
    return cc_begin() && cc_write(ch->dm_tabb, 0, ch->dm_hostb, ne * sizeof(CcExpert)) && cc_submit(1);
}
/* before a prompt chunk of n rows that stages: on one of Q36CC_FOLLOW_ROWS rows or more the
 * pool follows the residents, and a change stales the staged table */
static void q36cc_follow(Q36CChain *ch, int n) {
    if (n < Q36CC_FOLLOW_ROWS) return;
    double th = tm_now(); int hj, hl;
    if (qt_chain_host_follow(&hj, &hl)) { ch->hp_follows++; ch->hp_joined += (unsigned)hj; ch->hp_left += (unsigned)hl; ch->dm_stage_dirty = 1; }
    ch->hp_ms += tm_now() - th;
}
#ifdef COLI_SYCL
/* two cards: the second card's buffers (its table, the rows and routes the first stores there, its experts' rows,
 * its flag) and the first card's (the sums' table, its flag); the words where a wait that ran out says so */
static int q36cc_split_bufs(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts, K = c->topk, D = c->hidden, I = c->inter;
    size_t r = (size_t)ch->rows, ne = (size_t)L * E, F = sizeof(float);
    if (!cc_reserve(&ch->dm_tabs, ne * sizeof(CcExpert), CC_DEV) || !cc_reserve(&ch->fl0, 64, CC_DEV) || !cc_reserve(&ch->fle0, 64, CC_DOWN) ||
        (ch->split_chunk && r > Q36CC_DM_ROWS && !cc_reserve(&ch->dm_rem, r * K * D * F, CC_DEV))) return 0;
    cc_device(ch->dev2);
    int ok = cc_reserve(&ch->dm_tab2, ne * sizeof(CcExpert), CC_DEV) && cc_reserve(&ch->h2b, r * D * F, CC_DEV) &&
             cc_reserve(&ch->idsb, (size_t)L * r * K * 4, CC_DEV) && cc_reserve(&ch->hidb, cc_moe_hid_floats((int)r, K, D, I, E) * F, CC_DEV) &&
             cc_reserve(&ch->fl1, 64, CC_DEV) && cc_reserve(&ch->fle1, 64, CC_DOWN);
    cc_device(ch->dev);
    return ok;
}
/* two cards: every entry read again, each expert in the table of the card that holds it (the first card's when both
 * would), the sums' table with an entry wherever either does; a layer with an expert on neither card is partial
 * (dm_part: the step then goes through the host) */
static int q36cc_split_tables(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts;
    size_t ne = (size_t)L * E;
    if (!ch->dm_host2) {
        ch->dm_host2 = malloc(ne * sizeof(CcExpert)); ch->dm_hosts = malloc(ne * sizeof(CcExpert)); ch->dm_res2 = calloc(ne, 1);
        if (!ch->dm_host2 || !ch->dm_hosts || !ch->dm_res2) return 0;
    }
    for (int i = 0; i < L; i++) {
        int miss = 0;
        for (int e = 0; e < E; e++) {
            size_t j = (size_t)i * E + e;
            int on0 = q36cc_dm_entry(ch, E, i, e), on1 = !on0 && q36cc_dm_entry_at(&ch->dm_host2[j], i, e, ch->dev2);
            if (on0) memset(&ch->dm_host2[j], 0, sizeof(CcExpert));
            ch->dm_res[j] = (uint8_t)on0; ch->dm_res2[j] = (uint8_t)on1;
            ch->dm_hosts[j] = on0 ? ch->dm_host[j] : ch->dm_host2[j];
            miss += !on0 && !on1;
        }
        ch->dm_nres[i] = miss; ch->dm_part[i] = miss > 0;
    }
    int ok = cc_begin() && cc_write(ch->dm_tab, 0, ch->dm_host, ne * sizeof(CcExpert)) &&
             cc_write(ch->dm_tabs, 0, ch->dm_hosts, ne * sizeof(CcExpert)) && cc_submit(1);
    cc_device(ch->dev2);
    ok = ok && cc_begin() && cc_write(ch->dm_tab2, 0, ch->dm_host2, ne * sizeof(CcExpert)) && cc_submit(1);
    cc_device(ch->dev);
    ch->dm_rebuilds++;
    return ok;
}
#endif
/* the other cards' buffers (peer): each card's own on it, the rows they copy back and the marks on the chain's */
static int q36cc_peer_bufs(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts, K = c->topk, D = c->hidden, I = c->inter;
    const size_t r = (size_t)ch->rows, ne = (size_t)L * E, F = sizeof(float);
    int ok = cc_reserve(&ch->p_tabs, ne * sizeof(CcExpert), CC_DEV);
    for (int p = 0; ok && p < ch->pn; p++) {
        ok = cc_reserve(&ch->ptabc[p], ne * sizeof(CcExpert), CC_DEV) && cc_reserve(&ch->prem[p], r * K * D * F, CC_DEV) &&
             cc_reserve(&ch->pfl0[p], 64, CC_DEV);
        cc_device(ch->pdev[p]);
        ok = ok && cc_reserve(&ch->ptab[p], ne * sizeof(CcExpert), CC_DEV) && cc_reserve(&ch->pxb[p], r * D * F, CC_DEV) &&
             cc_reserve(&ch->pids[p], r * K * 4, CC_DEV) && cc_reserve(&ch->phid[p], cc_moe_hid_floats((int)r, K, D, I, E) * F, CC_DEV) &&
             cc_reserve(&ch->pfl1[p], 64, CC_DEV) && cc_reserve(&ch->pout[p], r * K * D * F, CC_DEV);
        cc_device(ch->dev);
    }
    if (ok && !ch->p_hosts) {
        ch->p_hosts = malloc(ne * sizeof(CcExpert)); ch->p_any = calloc((size_t)L + 1, 1);
        ok = ch->p_hosts && ch->p_any;
        for (int p = 0; ok && p < ch->pn; p++) ok = (ch->p_host[p] = malloc(ne * sizeof(CcExpert))) != NULL;
    }
    return ok;
}
/* every entry read again (peer): the chain's card's residents in dm_tab, each expert another card holds in that card's
 * table (the first card's that does), p_tabs every card's; dm_res Q36CC_PEER for those, a layer partial (dm_part) only
 * with an expert on no card */
static int q36cc_peer_tables(Q36CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts;
    const size_t ne = (size_t)L * E;
    for (int p = 0; p < ch->pn; p++) memset(ch->p_host[p], 0, ne * sizeof(CcExpert));
    for (int i = 0; i < L; i++) {
        int miss = 0, any = 0;
        for (int e = 0; e < E; e++) {
            const size_t j = (size_t)i * E + e;
            int on = q36cc_dm_entry(ch, E, i, e);
            ch->p_hosts[j] = ch->dm_host[j];
            for (int p = 0; !on && p < ch->pn; p++)
                if (q36cc_dm_entry_at(&ch->p_host[p][j], i, e, ch->pdev[p])) { on = Q36CC_PEER; ch->p_hosts[j] = ch->p_host[p][j]; any = 1; }
            ch->dm_res[j] = (uint8_t)on; miss += !on;
        }
        ch->dm_nres[i] = miss; ch->dm_part[i] = miss > 0; ch->p_any[i] = (uint8_t)any;
    }
    int ok = cc_begin() && cc_write(ch->dm_tab, 0, ch->dm_host, ne * sizeof(CcExpert)) && cc_write(ch->p_tabs, 0, ch->p_hosts, ne * sizeof(CcExpert));
    for (int p = 0; ok && p < ch->pn; p++) ok = cc_write(ch->ptabc[p], 0, ch->p_host[p], ne * sizeof(CcExpert));
    ok = ok && cc_submit(1);
    for (int p = 0; ok && p < ch->pn; p++) {
        cc_device(ch->pdev[p]);
        ok = cc_begin() && cc_write(ch->ptab[p], 0, ch->p_host[p], ne * sizeof(CcExpert)) && cc_submit(1);
        cc_device(ch->dev);
    }
    ch->dm_rebuilds++;
    return ok;
}
/* the step's buffers, and the table when the tier's residents moved (the tier held) */
static int q36cc_dm_begin(Q36CChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts, K = c->topk, D = c->hidden, I = c->inter;
    size_t r = (size_t)ch->rows, ne = (size_t)L * E, F = sizeof(float);
    if (!ch->dm_host) {
        ch->dm_host = malloc(ne * sizeof(CcExpert)); ch->dm_res = calloc(ne, 1); ch->dm_part = calloc(L, sizeof(int));
        ch->dm_ran = calloc(L, 1); ch->dm_nres = calloc(L, sizeof(int));
        ch->dm_g = falloc(I); ch->dm_u = falloc(I); ch->dm_hh = falloc(D);
        if (!ch->dm_host || !ch->dm_res || !ch->dm_part || !ch->dm_ran || !ch->dm_nres) return 0;
        ch->promo_rate = q36cc_promote_rate(); ch->promo_hits = q36cc_promote_hits();
        if (ch->promo_rate > 0 && qt_chain_devices() == 1 && ch->dm_fmt < 100 && cc_host_up_ready()) {
            char brake[96];
            if (ch->promo_hits > 0) snprintf(brake, sizeof brake, "none while the last %d steps hit %d %% or more", Q36CC_PROMO_WIN, ch->promo_hits);
            else snprintf(brake, sizeof brake, "no brake%s", qt_chain_history() ? "" : " (no heat file: the warm start's set is no conversation's)");
            fprintf(stderr, "[chain] qwen36: up to %d experts a step promoted into the card by this conversation's routes, "
                            "the coldest residents giving way, %s (" COLI_GPU_SW "_CHAIN_PROMOTE=0 keeps the warm start's set)\n", ch->promo_rate, brake);
        } else ch->promo_rate = 0;
    }
    if (!cc_reserve(&ch->dm_ids, (size_t)L * r * K * 4, CC_DEV) || !cc_reserve(&ch->dm_w, (size_t)L * r * K * F, CC_DEV) ||
        !cc_reserve(&ch->dm_idsd, (q36cc_permits(ch, Q36_ASYNC_COPIES) ? 2 : 1) * (size_t)L * r * K * 4, CC_DOWN) || !cc_reserve(&ch->dm_wd, (size_t)L * r * K * F, CC_DOWN) ||
        (!ch->device_profile && !cc_reserve(&ch->dm_hid, cc_moe_hid_floats((int)r, K, D, I, E) * F, CC_DEV)) ||
        !cc_reserve(&ch->dm_y, r * D * F, CC_DEV) ||
        !cc_reserve(&ch->dm_hy, r * D * F, CC_UP) || !cc_reserve(&ch->dm_dfl, 64, CC_DOWN) || !cc_reserve(&ch->dm_hfl, 64, CC_UP) ||
        !cc_reserve(&ch->dm_tab, ne * sizeof(CcExpert), CC_DEV) || (ch->peer && !q36cc_peer_bufs(ch, m))
#ifdef COLI_SYCL
        || (ch->split && !q36cc_split_bufs(ch, m))
#endif
       ) return 0;
    if (!ch->dm_held) { qt_chain_hold(1); ch->dm_held = 1; }
    unsigned ep = qt_chain_epoch();
    if (!ch->dm_read || ep != ch->dm_epoch) {
        /* the residents that moved since the last read: those entries alone, or every entry
         * where the tier lost count (the first read, a host-pool registration, too many) */
        double tp = tm_now();
        int chg[QT_CHG_LIST], nchg, over;
        nchg = qt_chain_changes(chg, QT_CHG_LIST, &over);
#ifdef COLI_SYCL
        if (ch->split) {   /* two cards: three tables, read whole */
            if (!q36cc_split_tables(ch, m)) return 0;
        } else
#endif
        if (ch->peer) {   /* more than one card: every card's table, read whole */
            if (!q36cc_peer_tables(ch, m)) return 0;
        } else if (over || !ch->dm_read) {
            for (int i = 0; i < L; i++) {
                int miss = 0;
                for (int e = 0; e < E; e++) { int on = q36cc_dm_entry(ch, E, i, e); ch->dm_res[(size_t)i * E + e] = (uint8_t)on; miss += !on; }
                ch->dm_nres[i] = miss; ch->dm_part[i] = miss > 0;
            }
            if (!cc_begin() || !cc_write(ch->dm_tab, 0, ch->dm_host, ne * sizeof(CcExpert)) || !cc_submit(1)) return 0;
            ch->dm_rebuilds++;
        } else if (nchg > 0) {
            int ok = cc_begin();
            for (int k = 0; k < nchg && ok; k++) {
                int j = chg[k], i = j / E, e = j % E;
                if (j < 0 || (size_t)j >= ne) continue;
                int was = ch->dm_res[j], on = q36cc_dm_entry(ch, E, i, e);
                ch->dm_res[j] = (uint8_t)on;
                if (was != on) { ch->dm_nres[i] += was ? 1 : -1; ch->dm_part[i] = ch->dm_nres[i] > 0; }
                ok = cc_write(ch->dm_tab, (size_t)j * (sizeof(CcExpert) / 4), &ch->dm_host[j], sizeof(CcExpert));   /* offsets in floats */
                ch->dm_patches++;
            }
            if (!ok || !cc_submit(1)) return 0;
        }
        ch->dm_epoch = ep; ch->dm_read = 1; ch->dm_stage_dirty = 1;
        ch->patch_ms += tm_now() - tp;
    }
    int any_part = qt_chain_host_count() > 0;
    for (int i = 0; !any_part && i < L; i++) if (ch->dm_part[i]) any_part = 1;
    if (any_part && ch->pend_books) q36cc_dm_flush_books(ch, m);
    ch->dm_partial = any_part;
    if (ch->device_profile) {
        size_t hid_f = q36cc_permits(ch, Q36_EXPERT_MATMUL) ? cc_moe_tiled_hid_floats((int)r, K, D, I, E)
                                             : cc_moe_hid_floats((int)r, K, D, I, E);
        if (!cc_reserve(&ch->dm_hid, hid_f * F, CC_DEV)) return 0;
    }
    /* the staged table (a prompt chunk's host-pool copies) follows the residents when a chunk needs it,
     * and on a large chunk the pool first (q36cc_follow) */
    int stage = n > Q36CC_STAGE_ROWS && qt_chain_host_count() > 0 && !ch->dm_stage_off && cc_fetch_ready();
    if (stage) q36cc_follow(ch, n);
    if (stage && ch->dm_stage_dirty) {
        if (!q36cc_stage_table(ch, m)) {
            if (cc_lost()) return 0;
            fprintf(stderr, "[chain] qwen36: no VRAM to stage the host pool's experts in; a prompt chunk's go to the host's step\n");
            ch->dm_stage_off = 1;
            cc_free(ch->dm_stage); ch->dm_stage = NULL;
        } else if (!ch->dm_routed_said && q36cc_routes_only(Q36CC_ROUTED_ROWS, ch->dm_fmt)) {   /* the rule where it runs */
            ch->dm_routed_said = 1;
            fprintf(stderr, "[chain] qwen36: a prompt chunk copies its layers' host-pool experts over the bus, "
                            "one of up to %d rows only those its rows route to\n", Q36CC_ROUTED_ROWS);
        }
        ch->dm_stage_dirty = 0;
    }
    return 1;
}
/* layer i's table and whether some of its experts are elsewhere (the host's), for a step of n rows */
/* a partial staging (dm_stage_cap) leaves the host some of a chunk's experts anyway: a chunk of up to this many rows
 * stages none, its residents on the device and the rest on the host at once (q36cc_chunk_hyb). A 41-token prompt copied
 * 160 experts of each of the 40 layers over the bus: 0.77 -> 1.02 s */
#define Q36CC_PART_STAGE_ROWS 128
static int q36cc_staged_chunk(const Q36CChain *ch, int n) {
    return n > (ch->dm_stage_cap > 0 ? Q36CC_PART_STAGE_ROWS : Q36CC_STAGE_ROWS) && !ch->dm_stage_off && ch->dm_stage && ch->dm_tabb;
}
static CcBuf *q36cc_dm_tab(Q36CChain *ch, int i, int n, int *part) {
#ifdef COLI_SYCL
    /* two cards, a prompt chunk's rows on the first: the table of both cards' experts, the second card's read
     * over the bus by the first card's kernels (one context), the one card's kernels and bits */
    if (ch->split) { *part = ch->dm_part[i]; return ch->dm_tabs; }
#endif
    if (q36cc_staged_chunk(ch, n)) { *part = ch->dm_partb[i]; return ch->dm_tabb; }
    *part = ch->dm_part[i];
    return ch->dm_tab;
}
/* the banks the staged layers take in turn: a staged table that writes none (dm_banks 0, a
 * GGUF's) has one */
static int q36cc_banks(const Q36CChain *ch) { return ch->dm_banks > 1 ? ch->dm_banks : 1; }
/* whether layer i of a step on table tab stages its experts, and the copy of the skip-th such layer
 * from layer i on (1: the first) into its bank in the staging (none: nothing to copy); with one
 * bank the calls are fetch, fetch_wait and fetch_done, with two their _at ones */
/* A prompt chunk's layer with experts in neither the card nor the staging (a GGUF's): its residents and staged experts on
 * the device and the others on the host at once, each of those read once for all its rows (moe_gq_run), instead of the
 * whole layer on the host's step a token at a time. An 8 GB card with Qwen3.6 UD-Q4_K_M: every layer such, a 12.5K
 * prompt 254 s. Q36_CHUNK_HYBRID=0: such a layer the host's step */
static int q36cc_chunk_hyb_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q36_CHUNK_HYBRID"); on = !(e && *e == '0'); }
    return on;
}
static int q36cc_chunk_hyb(const Q36CChain *ch, int n) {
    return n > Q36CC_STAGE_ROWS && ch->dm_fmt >= 100 && q36cc_chunk_hyb_on();
}
static int q36cc_stages(Q36CChain *ch, CcBuf *tab, int i) {
    return tab == ch->dm_tabb && ch->dm_frn[i] > 0 && (!ch->dm_partb[i] || (ch->dm_fmt >= 100 && q36cc_chunk_hyb_on()));
}
static int q36cc_stage_from(Q36CChain *ch, Model *m, int i, int skip) {
    for (; i < m->c.n_layers; i++) {
        if (!q36cc_stages(ch, ch->dm_tabb, i) || --skip) continue;
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_frn[i]; k++) ch->dm_stage_bytes += ch->dm_fr[ch->dm_fro[i] + k].bytes;
        return ch->dm_banks > 1 ? cc_fetch_at(ch->dm_stage, ch->dm_fr + ch->dm_fro[i], ch->dm_frn[i], ch->dm_bank[i])
                                : cc_fetch(ch->dm_stage, ch->dm_fr + ch->dm_fro[i], ch->dm_frn[i]);
    }
    return 1;
}
/* a short chunk's copies for one layer: the experts some row routes to (ids, nk of them) that
 * have regions in the table (frx: an expert's first, -1 none), two each (weights, scales), in
 * the table's order; used: E bytes of scratch */
static int q36cc_routed_fetches(const int *ids, int nk, int E, const int *frx, const CcFetch *fr, uint8_t *used, CcFetch *out) {
    int k = 0;
    memset(used, 0, (size_t)E);
    for (int r = 0; r < nk; r++) if (ids[r] >= 0 && ids[r] < E) used[ids[r]] = 1;
    for (int e = 0; e < E; e++)
        if (used[e] && frx[e] >= 0) { out[k++] = fr[frx[e]]; out[k++] = fr[frx[e] + 1]; }
    return k;
}
/* layer i's routes are down: its routed experts into the staging, into layer i's bank (the table
 * points its experts there) and with its bank's events, the ones q36cc_fetch_wait and q36cc_fetch_done use */
static int q36cc_stage_routed(Q36CChain *ch, Model *m, int i, int n) {
    int E = m->c.n_experts, K = m->c.topk;
    int k = q36cc_routed_fetches((const int *)cc_ptr(ch->dm_idsd) + (size_t)i * n * K, n * K, E, ch->dm_frx + (size_t)i * E,
                                 ch->dm_fr, ch->dm_used, ch->dm_rfr);
    ch->dm_staged++; ch->dm_routed_steps++;
    for (int j = 0; j < k; j++) ch->dm_stage_bytes += ch->dm_rfr[j].bytes;
    return ch->dm_banks > 1 ? cc_fetch_at(ch->dm_stage, ch->dm_rfr, k, ch->dm_bank[i]) : cc_fetch(ch->dm_stage, ch->dm_rfr, k);
}
static int q36cc_fetch_wait(Q36CChain *ch, int i) { return ch->dm_banks > 1 ? cc_fetch_wait_at(ch->dm_bank[i]) : cc_fetch_wait(); }
static int q36cc_fetch_done(Q36CChain *ch, int i) { return ch->dm_banks > 1 ? cc_fetch_done_at(ch->dm_bank[i]) : cc_fetch_done(); }
#ifdef COLI_SYCL
/* Snapshot only missing experts. Their addresses are stable for the frame:
 * the tier is held and the full RAM cache has no evictions. Never hand a
 * runtime worker the mutable engine or a device API. */
static void q36cc_eval_begin(Q36CChain *ch, Model *m, int n) {
    Cfg *c = &m->c;
    if (n != 1 || !ch->dm_partial || ch->split || ch->mx_rows || ch->dm_fmt != 4 ||
        c->topk > 32 || c->muse || g_gguf || g_pilot || qt_streaming() || qt_chain_devices() != 1 ||
        q36_route_mode() == QR_LEGACY || !cc_host_eval_ready() || !xf_mode(m) || xf_r16(m) ||
        getenv("COLI_CUDA_HOST_WAIT_FAULT")) return;
    Q36RouteDecode a = {0};
    a.E = c->n_experts; a.K = c->topk; a.D = c->hidden; a.I = c->inter;
    a.mode = xf_run_mode(m);
    a.ids = cc_ptr(ch->dm_idsd); a.w = cc_ptr(ch->dm_wd); a.x = cc_ptr(ch->h2d);
    a.out = cc_ptr(ch->dm_hy);
    const char *guard = getenv("Q36_SYCL_ROUTE_GUARD");
    a.guard = cc_eval_misses_ready() && (!guard || *guard != '0');
    if (!a.ids || !a.w || !a.x || !a.out) return;
    a.experts = calloc((size_t)c->n_layers * a.E, sizeof(XfExpert));
    a.scratch = malloc(xf_moe_scratch_bytes(1, a.K, a.D, a.I));
    if (!a.experts || !a.scratch) goto decline;
    for (int l = 0; l < c->n_layers; l++) if (ch->dm_part[l]) {
        const LCache *lc = &m->cache[l];
        if (lc->n != a.E || lc->cap < a.E || !lc->slot_by_expert) goto decline;
        for (int e = 0; e < a.E; e++) {
            size_t j = (size_t)l * a.E + e;
            if (ch->dm_res[j]) continue;
            int k = lc->slot_by_expert[e];
            if (k < 0 || k >= lc->n) goto decline;
            const Slot *w = &lc->slots[k];
            if (!w->pw || !w->gs || !w->us || !w->ds) goto decline;
            a.experts[j] = xf_slot_expert(m, w);
        }
    }
    ch->eval = a;
    return;
decline:
    free(a.experts); free(a.scratch);
}
/* Called after cc_finish or device cancellation. Both join any CPU access. */
static int q36cc_eval_end(Q36CChain *ch) {
    Q36RouteDecode *a = &ch->eval;
    if (!a->experts) return 1;
    int ok = !a->invalid;
    ch->eval_calls += a->calls + a->skipped; ch->eval_hits += a->hits + a->skipped;
    ch->guard_skips += a->skipped;
    ch->dm_hyb += a->calls + a->skipped; ch->dm_pairs += a->pairs;
    ch->dm_host_ms += a->ms; ch->host_ms += a->ms;
    free(a->experts); free(a->scratch);
    memset(a, 0, sizeof *a);
    return ok;
}
#endif
static void q36cc_dm_end(Q36CChain *ch) { if (ch->dm_held) { qt_chain_hold(0); ch->dm_held = 0; } }
#ifdef COLI_SYCL
/* Layer i of a decode step on two cards. The first card: the router, then its normalised rows and routes stored into
 * the second card's memory and the second card's flag raised (one launch). The second card, recorded next on its own
 * queue: the wait for that flag, its experts for those routes (cc_moe's first part, its table), their rows of down's
 * output stored into the first card's hid at their slots' places and the first card's flag raised (one launch). The
 * first card meanwhile: the shared expert and its own experts, then the wait for the flag and the sum over every
 * slot in rank order with the table of both cards' experts: the kernels and the order of one card's step, so the
 * same bits. Each wait is recorded after the put it waits for. */
static int q36cc_split_layer(Q36CChain *ch, Model *m, Layer *l, int i, int n, const CcRoute *rp, const CcMoe *mp) {
    const int D = m->c.hidden, K = m->c.topk, io = i * n * K;
    const unsigned v = ++ch->split_seq;
    CcPeerSeg seg[2] = {{ch->h2b, 0, ch->h2, 0, (size_t)n * D}, {ch->idsb, (size_t)io, ch->dm_ids, (size_t)io, (size_t)n * K}};
    CcMoe m1 = *mp, ms = *mp;
    m1.parts = 1; ms.parts = 2; ms.h_off = -1;
    int ok = cc_matmul(ch->t_gate[i], ch->h2, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, rp) &&
             cc_peer_put(seg, 2, ch->fl1, 0, v);
    if (ok) {
        cc_device(ch->dev2);
        ok = cc_peer_wait(ch->fl1, 0, v, ch->fle1) && cc_moe(ch->dm_tab2, ch->h2b, ch->idsb, NULL, ch->hidb, NULL, NULL, &m1) &&
             cc_moe_put(ch->dm_tab2, ch->idsb, ch->hidb, ch->dm_hid, &m1, ch->fl0, 0, v);
        cc_device(ch->dev);
    }
    ok = ok && q36cc_shared(ch, m, l, i, n) && cc_moe(ch->dm_tab, ch->h2, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &m1) &&
         cc_peer_wait(ch->fl0, 0, v, ch->fle0) && cc_moe(ch->dm_tabs, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &ms);
    ch->dm_steps++; ch->split_steps++;
    return ok;
}
/* Layer i of a prompt chunk on two cards (split_chunk), a decode step's sequence with a chunk's layout: the second card
 * sorts and runs only its own experts' slots and stores their rows of down's output into the first card's dm_rem in
 * slot order (moe_put); the first runs its own slots alone (its table: the sort and the GEMMs of its experts), waits,
 * and sums every slot in rank order, its rows from dm_hid and the second card's from dm_rem (moe_join). Each row is
 * the GEMM's on the same weights, whichever slots share its tiles, and the sum is one card's: one card's bits. */
static int q36cc_split_chunk(Q36CChain *ch, Model *m, Layer *l, int i, int n, const CcRoute *rp, const CcMoe *mp) {
    const int D = m->c.hidden, K = m->c.topk, io = i * n * K;
    const unsigned v = ++ch->split_seq;
    CcPeerSeg seg[2] = {{ch->h2b, 0, ch->h2, 0, (size_t)n * D}, {ch->idsb, (size_t)io, ch->dm_ids, (size_t)io, (size_t)n * K}};
    CcMoe m1 = *mp;
    m1.parts = 1;
    int ok = cc_matmul(ch->t_gate[i], ch->h2, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, rp) &&
             cc_peer_put(seg, 2, ch->fl1, 0, v);
    if (ok) {
        cc_device(ch->dev2);
        ok = cc_peer_wait(ch->fl1, 0, v, ch->fle1) && cc_moe(ch->dm_tab2, ch->h2b, ch->idsb, NULL, ch->hidb, NULL, NULL, &m1) &&
             cc_moe_put(ch->dm_tab2, ch->idsb, ch->hidb, ch->dm_rem, &m1, ch->fl0, 0, v);
        cc_device(ch->dev);
    }
    ok = ok && q36cc_shared(ch, m, l, i, n) && cc_moe(ch->dm_tab, ch->h2, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &m1) &&
         cc_peer_wait(ch->fl0, 0, v, ch->fle0) && cc_moe_join(ch->dm_tab, ch->dm_tabs, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_rem, ch->dm_y, &m1);
    ch->dm_steps++; ch->split_chunk_steps++;
    return ok;
}
/* the second card's queue drained after a two-card step, and no wait ran out on either card (a wait that did let its
 * frame read rows that were not there: the step's results are dropped) */
static int q36cc_split_end(Q36CChain *ch) {
    cc_device(ch->dev2);
    int ok = cc_finish();
    cc_device(ch->dev);
    unsigned e0 = ((volatile unsigned *)cc_ptr(ch->fle0))[0], e1 = ((volatile unsigned *)cc_ptr(ch->fle1))[0];
    if (ok && (e0 || e1)) {
        fprintf(stderr, "[chain] qwen36: a wait for the other card ran out (%u on card %d, %u on card %d)\n", e0, ch->dev, e1, ch->dev2);
        ok = 0;
    }
    return ok;
}
/* The head on two cards for n rows of fin from row dst (of rows, the step's logits rows): the first card stores them
 * into the second's finb and raises its flag; the second waits, computes its rows of the vocabulary into out2 and
 * copies them to the host (outd2); the first computes its own into out and copies them to outd. Row r's logits:
 * outd's v0 from r * v0, then outd2's V - v0 from r * (V - v0). The second card's queue drains in q36cc_split_end. */
static int q36cc_head_split(Q36CChain *ch, Model *m, int dst, int n, int rows) {
    const int D = m->c.hidden, V = m->c.vocab, v0 = ch->head_v0, v1 = V - v0;
    const size_t F = sizeof(float);
    const unsigned v = ++ch->split_seq;
    cc_device(ch->dev2);   /* out and outd hold the whole vocabulary's rows (q36cc_bufs, q36cc_forward): the first card's fit */
    int ok = cc_reserve(&ch->finb, (size_t)rows * D * F, CC_DEV) && cc_reserve(&ch->out2, (size_t)rows * v1 * F, CC_DEV) &&
             cc_reserve(&ch->outd2, (size_t)rows * v1 * F, CC_DOWN);
    cc_device(ch->dev);
    CcPeerSeg seg = {ch->finb, (size_t)dst * D, ch->fin, (size_t)dst * D, (size_t)n * D};
    ok = ok && cc_peer_put(&seg, 1, ch->fl1, 0, v);
    if (ok) {
        cc_device(ch->dev2);
        ok = cc_peer_wait(ch->fl1, 0, v, ch->fle1) && cc_matmul(ch->t_lm1, ch->finb, (size_t)dst * D, ch->out2, (size_t)dst * v1, n) &&
             cc_copy(ch->outd2, (size_t)dst * v1, ch->out2, (size_t)dst * v1, (size_t)n * v1);
        cc_device(ch->dev);
    }
    ok = ok && cc_matmul(ch->t_lm0, ch->fin, (size_t)dst * D, ch->out, (size_t)dst * v0, n) &&
         cc_copy(ch->outd, (size_t)dst * v0, ch->out, (size_t)dst * v0, (size_t)n * v0);
    ch->head_steps++; ch->head_rows += (unsigned long long)n;
    return ok;
}
#endif
/* layer i's router, routing, shared expert and the device's experts; *v: the host's word
 * a hybrid layer waits for (0: none) */
static int q36cc_dm_layer(Q36CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk, I = c->inter;
    int ng = c->n_group > 1 && c->n_group <= E ? c->n_group : 1, io = i * n * K;
    CcRoute rp = {n, E, K, c->router_sigmoid ? 1 : 0, 0, E + ch->rgf[i], 0, 0, io, K, io, K, ng, ng > 1 ? c->topk_group : 1, 1, 1.f, 1.f, 0.f};
    int part;
    CcBuf *tab = q36cc_dm_tab(ch, i, n, &part);
    CcMoe mp = {n, K, D, I, ch->dm_fmt, ch->dm_gs, 0, 1, i * E, 0, D, io, K, io, K, 0, D, -1, E,
                tab == ch->dm_tabb && ch->dm_fmt < 100 && qt_chain_host_planar(), 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);   /* a GGUF's types change from layer to layer */
#ifdef COLI_SYCL
    if (ch->split && n <= Q36CC_DM_ROWS) { *v = 0; return q36cc_split_layer(ch, m, l, i, n, &rp, &mp); }   /* two cards, a decode step's rows */
    if (ch->split && ch->split_chunk) { *v = 0; return q36cc_split_chunk(ch, m, l, i, n, &rp, &mp); }   /* and a prompt chunk's */
    if (ch->split) ch->split_bus_steps++;   /* two cards, a prompt chunk's rows: on the first card (q36cc_dm_tab) */
#endif
    int stg = q36cc_stages(ch, tab, i);
    int ok = cc_matmul(ch->t_gate[i], ch->h2, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp);
    /* A short chunk: its routes down, the frame drained, then only their experts. The wait cannot block on
     * the host: a staged chunk has more than Q36CC_STAGE_ROWS >= Q36CC_DM_ROWS rows, so no layer of it
     * runs hybrid here (q36cc_forward sends a layer with an expert elsewhere to the host's step) and the
     * host owes the device no word, nor does any layer before this one leave one pending. */
    if (ok && stg && ch->dm_routed) {
        double t0 = tm_now();
        ok = cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_submit(1);
        ch->wait_ms += tm_now() - t0;   /* the host waited for the device's work up to this router */
        ok = ok && q36cc_frame_begin(ch) && q36cc_stage_routed(ch, m, i, n);
    }
    *v = 0;
    /* a layer whose experts are all on the device needs no weights on the host, and its route ids
     * only after the frame (one copy for the chunk before cc_submit); a hybrid layer copies both
     * and the input rows before signalling the host */
    int ordered = 0, guard = 0;
#ifdef COLI_SYCL
    ordered = part && ch->eval.experts != NULL;
    /* No guard for a fully resident layer or a layer with no residents.
     * The ordered path is single-row, with a stable full RAM snapshot. */
    guard = ordered && ch->eval.guard && ch->dm_nres[i] < E;
#endif
    if (ok && part && !guard) {
        if (!ordered) *v = ++ch->dm_seq;
        ok = cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) &&
             cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K) &&
             cc_copy(ch->h2d, 0, ch->h2, 0, (size_t)n * D) && (ordered || cc_signal(ch->dm_dfl, 0, *v));
    }
    /* the other cards' slots first (peer): their rows and routes copied there, their experts run beside this card's, their
     * rows of down's output copied back (a prompt chunk's put in slot order first) */
    const int pp = ch->peer && ch->p_any[i];
    ch->p_pend = -1;
    if (ok && pp) {
        const int big = n > Q36CC_DM_ROWS;
        for (int p = 0; ok && p < ch->pn; p++) {
            CcPeerSeg to[2] = {{ch->pxb[p], 0, ch->h2, 0, (size_t)n * D}, {ch->pids[p], 0, ch->dm_ids, (size_t)io, (size_t)n * K}};
            CcPeerSeg back = {ch->prem[p], 0, big ? ch->pout[p] : ch->phid[p], big ? 0 : (size_t)n * K * I, (size_t)n * K * D};
            CcMoe m1 = mp;
            m1.x_off = 0; m1.i_off = 0; m1.planar = 0; m1.parts = 1;
            ok = cc_peer_copy(to, 2, ch->pfl1[p], 0, 0);
            cc_device(ch->pdev[p]);
            ok = ok && cc_peer_after(ch->pfl1[p], 0, 0) && cc_moe(ch->ptab[p], ch->pxb[p], ch->pids[p], NULL, ch->phid[p], NULL, NULL, &m1) &&
                 (!big || cc_moe_rows_out(ch->phid[p], ch->pout[p], &m1)) && cc_peer_copy(&back, 1, ch->pfl0[p], 0, 0);
            cc_device(ch->dev);
        }
        if (ok) { ch->p_pend = i; if (big) ch->p_chunks++; else ch->p_steps++; }
    }
    if (q36cc_permits(ch, Q36_EXPERT_MATMUL) && !part && !pp) mp.parts = 3;
    ok = ok && q36cc_shared(ch, m, l, i, n) && (!stg || q36cc_fetch_wait(ch, i)) &&
         cc_moe(tab, ch->h2, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
    /* The sum reads no weights, so this bank can stage its next layer. */
    if (ok && stg) ok = q36cc_fetch_done(ch, i) && (ch->dm_routed || q36cc_stage_from(ch, m, i + 1, q36cc_banks(ch)));
    if (mp.parts == 1) {
        if (ok && *v) ok = cc_wait_host(ch->dm_hfl, 0, *v);
#ifdef COLI_SYCL
        if (ok && guard) {
            CcHostRoute hr = {tab, ch->dm_ids, ch->dm_w, ch->h2, ch->dm_idsd, ch->dm_wd,
                              ch->h2d, ch->dm_hy, ch->dm_dfl, i, E, K, D};
            ok = cc_eval_misses(&hr, q36_route_eval, &ch->eval, &ch->eval.skipped);
        } else if (ok && ordered) ok = cc_host_eval(q36_route_eval, &ch->eval, i);
#endif
        mp.parts = 2; mp.h_off = part ? 0 : -1;
        if (ch->p_pend == i) {   /* the other cards' rows: a chunk's summed with this card's and the host's in rank order, a
                                  * step's into hid at their slots' places and then the sum over every card's table */
            ch->p_pend = -1;
            for (int p = 0; ok && p < ch->pn; p++) ok = cc_peer_after(ch->pfl0[p], 0, 0);
            if (n > Q36CC_DM_ROWS)
                ok = ok && cc_moe_join_peers(ch->dm_ids, ch->dm_w, ch->dm_hid, ch->ptabc, ch->prem, ch->pn, ch->dm_y, ch->dm_hy, &mp);
            else {
                for (int p = 0; ok && p < ch->pn; p++) ok = cc_moe_merge(ch->ptabc[p], ch->dm_ids, ch->prem[p], ch->dm_hid, &mp);
                ok = ok && cc_moe(ch->p_tabs, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, ch->dm_hy, &mp);
            }
        } else ok = ok && cc_moe(tab, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, ch->dm_hy, &mp);
    }
    ch->dm_steps++;
    return ok;
}
/* the host's share of hybrid layer i: once the device's word says its routes and rows are
 * down, the slots the table lacks (the tier's misses), its rows up, its word */
static int q36cc_dm_serve(Q36CChain *ch, Model *m, int i, int n, unsigned v) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk;
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    double t0 = tm_now();
#ifdef COLI_SYCL
    const unsigned long long before = ch->dm_pairs;
    for (unsigned long spin = 0; __atomic_load_n(dw, __ATOMIC_ACQUIRE) < v; spin++) {
        if (spin >= 256) {
            const struct timespec ts = {0, 20000};
            nanosleep(&ts, NULL);
        }
        if ((spin & 63u) == 0 && (cc_lost() || tm_now() - t0 > 60e3)) {
#else
    for (unsigned long spin = 0; *dw < v; spin++) {
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || tm_now() - t0 > 60e3)) {
#endif
            fprintf(stderr, "[chain] qwen36: the device did not reach layer %d's routes in 60 s\n", i);
            return 0;
        }
    }
    double t1 = tm_now();
    const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * n * K;
    const float *w = (const float *)cc_ptr(ch->dm_wd) + (size_t)i * n * K, *x = (const float *)cc_ptr(ch->h2d);
    /* a prompt chunk on the staged table: the staged experts are the device's too */
    const int stb = q36cc_staged_chunk(ch, n) && ch->dm_hostb;
    if (q36cc_chunk_hyb(ch, n)) {   /* the chunk's misses at once, each expert read once for its rows */
        int *mi = malloc((size_t)n * K * sizeof(int));
        uint8_t *seen = calloc((size_t)E, 1);
        if (!mi || !seen) { free(mi); free(seen); return 0; }
        for (int r = 0; r < n * K; r++) {
            const int e = ids[r];
            const size_t j = (size_t)i * E + e;
            if (e < 0 || ch->dm_res[j] || (stb && ch->dm_hostb[j].g)) { mi[r] = -1; continue; }
            mi[r] = e; ch->dm_pairs++;
            if (!seen[e]) { seen[e] = 1; Slot *sl = expert_hold(m, i, e); tier_offer_slot(m, i, e, sl); slot_release(sl); }
        }
        memset(ch->host_routed, 0, (size_t)n * D * sizeof(float));
        moe_gq_run(m, i, x, n, ch->host_routed, mi, w);
        free(mi); free(seen);
    } else
    for (int s = 0; s < n; s++) {
        uint32_t mask = 0; int any = 0;
        for (int k = 0; k < K; k++) {
            int e = ids[s * K + k];
            if (e < 0 || ch->dm_res[(size_t)i * E + e] || (stb && ch->dm_hostb[(size_t)i * E + e].g)) mask |= 1u << k;
            else { any = 1; ch->dm_pairs++; }
        }
        float *o = ch->host_routed + (size_t)s * D;
        memset(o, 0, (size_t)D * sizeof(float));
        if (any) qt_cpu_misses(m, i, x + (size_t)s * D, ids + s * K, w + s * K, mask, o, ch->dm_g, ch->dm_u, ch->dm_hh);
    }
    memcpy(cc_ptr(ch->dm_hy), ch->host_routed, (size_t)n * D * sizeof(float));
    __sync_synchronize();   /* the rows (write-combined memory) before the word */
#ifdef COLI_SYCL
    ch->poll_calls++; ch->poll_hits += before == ch->dm_pairs;
    if (!cc_host_word_skip(ch->dm_hyb + 1, "qwen36"))
        __atomic_store_n((unsigned *)cc_ptr(ch->dm_hfl), v, __ATOMIC_RELEASE);
#else
    if (!cc_host_word_skip(ch->dm_hyb + 1, "qwen36")) ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = v;
#endif
    __sync_synchronize();
    double t2 = tm_now();
    ch->dm_hyb++; ch->dm_spin_ms += t1 - t0; ch->dm_host_ms += t2 - t1; ch->host_ms += t2 - t1;
    return 1;
}
/* after the frame: every layer's books from its ids, and the K/V rows */
static void q36cc_dm_books_slot(Q36CChain *ch, Model *m, int n, int pb, int slot, int force_all, int ordered_books) {
    Cfg *c = &m->c; int L = c->n_layers, E = c->n_experts, K = c->topk;
    size_t ids_base = slot ? (size_t)L * ch->rows * K : 0;
    for (int i = 0; i < L; i++) {
        if (!force_all && !ch->dm_ran[i]) continue;   /* a layer that took the host's step kept its own books */
        q36cc_kv_down_slot(ch, m, i, n, pb, slot, ordered_books);
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + ids_base + (size_t)i * n * K;
        const int bulk = ordered_books && ch->device_profile && (force_all || !ch->dm_partial);
        if (!bulk || m->resident_collecting || (!m->hot_pinned && m->freq)) {
            for (int s = 0; s < n; s++) {
                const int *idx = ids + s * K;
                if (!bulk) {
                    if (ch->device_profile && ordered_books) qt_chain_count_rows(i, idx, 1, K);
                    else qt_chain_count(i, idx, K);
                }
                if (m->resident_collecting) for (int k = 0; k < K; k++) if (idx[k] >= 0) m->seen[(int64_t)i * E + idx[k]] = 1;
                if (!m->hot_pinned && m->freq) for (int k = 0; k < K; k++) if (idx[k] >= 0) m->freq[(int64_t)i * E + idx[k]]++;
            }
        }
        if (bulk) qt_chain_count_rows(i, ids, n, K);
    }
}
static void q36cc_dm_books(Q36CChain *ch, Model *m, int n, int pb, int ordered_books) {
    q36cc_dm_books_slot(ch, m, n, pb, ch->kv_slot, 0, ordered_books);
}
static void q36cc_dm_flush_books(Q36CChain *ch, Model *m) {
    if (!ch || !ch->pend_books) return;
    ch->pend_books = 0;
    /* The pending chunk was written in packed form before the phase could change. */
    q36cc_dm_books_slot(ch, m, ch->pend_n, ch->pend_pb, ch->pend_slot, 1, 1);
}

/* Rows per prompt chunk: COLI_CUDA_CHAIN_ROWS, else the most (a power of two from 256 to 4096)
 * whose scratch takes at most half the device's free memory once the tier filled it, less the
 * host pool's staging (the other half for the KV mirrors as the context grows). A chunk reads
 * every routed expert's weights once, the host pool's over the bus: the more rows, the fewer
 * reads (q36c on an RTX PRO 4000, 1727 tokens: 256 rows 1704 tok/s, 1024 2270; the experts
 * past 8 GB in the host pool: 215 against 1036 at 2048). */
/* a prompt row's device bytes: q36cc_bufs' rows and the routed experts' (q36cc_dm_begin) */
static size_t q36cc_row_bytes(const Model *m) {
    const Cfg *c = &m->c; int D = c->hidden, I = c->inter, L = c->n_layers, K = c->topk > 0 ? c->topk : 1;
    int E = c->n_experts > 0 ? c->n_experts : 1, SI = c->shared_inter > 0 ? c->shared_inter : 1;
    if (c->dense_layer && c->dense_inter > SI) SI = c->dense_inter;   /* Flint's dense layers: a wider MLP */
    int qo = c->q_heads * c->q_head_dim, kvo = c->kv_heads * c->k_head_dim, vd = c->dn_vheads * c->dn_vdim;
    return ((size_t)6 * D + qo + 2 * kvo + (size_t)c->q_heads * c->head_dim + 2 * (size_t)c->dn_conv_dim + 2 * vd +
            2 * c->dn_vheads + E + 3 * SI + 1 + (size_t)K * (I + D) + 2 * (size_t)L * K + 4 * K) * sizeof(float);
}
/* the host pool's staging at its most: a layer's every expert (0 without a pool) */
static size_t q36cc_stage_est(Q36CChain *ch, Model *m) {
    const Cfg *c = &m->c;
    if (c->n_experts <= 0 || qt_chain_host_count() <= 0) return 0;
    if (ch->dm_fmt >= 100) return q36cc_gguf_stage_bytes(m);
    if (ch->dm_fmt != 2 && ch->dm_fmt != 4) return 0;
    size_t mb, ngu, nd;
    q36cc_i4_dims(ch, m, &mb, &ngu, &nd);
    return (size_t)c->n_experts * (3 * mb + (2 * ngu + nd) * sizeof(float) + 512);
}
static int q36cc_rows_max(Q36CChain *ch, Model *m) {
    if (ch->rows_max) return ch->rows_max;
    int env = q36cc_rows_env();
    if (env) return ch->rows_max = env;
    size_t row = q36cc_row_bytes(m), fr = 0, tot = 0, stage = q36cc_stage_est(ch, m);
    coli_cuda_mem_info(ch->dev, &fr, &tot);
    size_t room = fr > stage ? (fr - stage) / 2 : 0;
    if (stage) {   /* the staging's check keeps the mirrors' room to the context free beside it (q36cc_stage_table): the chunk
                    * gets what both leave, or the staging found none and a chunk's host-pool experts took the host's step
                    * (Flint UD-Q4_K_XL, 4096 rows: a 2525-token prompt at 267 tok/s on an RTX PRO 4000) */
        const size_t full = q36cc_mirror_bytes(m, q36_cache_target()), held = q36cc_mirror_held(ch, m);
        const size_t left = full > held ? full - held : 0, keep = stage + left + ((size_t)256 << 20);
        const size_t r2 = fr > keep ? fr - keep : 0;
        if (r2 < room) room = r2;
    }
    int r = 4096;
#ifdef COLI_SYCL
    r = q36cc_sycl_default_rows(m);
#endif
    while (r > 256 && (size_t)r * row > room) r /= 2;
    fprintf(stderr, "[chain] qwen36: %d rows per prompt chunk (%.0f KiB a row, %.1f GB free on the device; " COLI_GPU_SW "_CHAIN_ROWS sets it)\n",
            r, row / 1024.0, fr / 1073741824.0);
    return ch->rows_max = r;
}

#define Q36CC_KV_MARGIN ((size_t)256 << 20)
/* Free memory can change after the expert budget is set. Check the planned
 * single-slot INT4 chain before warmup or growth, including an explicit row cap.
 * Charge replacements in full since their old buffers may still be live. */
static int q36cc_admit_chunk(Q36CChain *ch, Model *m, int tokens, int nlogits) {
    int r = q36cc_rows_max(ch, m);
#ifdef COLI_SYCL
    if (g_q36_mux_slots != 1 || g_gguf || !g_expert_is_int4 || !coli_kv_plan())
        return g_q36_yarn ? 0 : r;
    int cap = m->kv_cap;
    if (q36cc_prompt_cache_enabled(ch) && q36_cache_target() > cap) cap = q36_cache_target();
    if (cap < 1) return 0;
    const int grow = ch->cap != cap;
    if (!grow && (ch->rows >= r || ch->rows >= tokens) && nlogits == 1) return r;

    size_t room = 0, total = 0;
    if (!coli_cuda_mem_info(ch->dev, &room, &total) || room > total) return 0;
    /* One driver margin and another for backend scratch including blocks retired
     * until frame completion (coli_sycl_profile.cpp:553-575). These are estimates.
     * Reserve the optional queue's entire USM limit (coli_sycl_dnnl.cpp:206). */
    const char *sw = getenv("COLI_SYCL_DNNL_ATTN");
    const size_t extra = sw && !strcmp(sw, "1") ? (size_t)256 << 20 : 0;
    const size_t keep = 2 * Q36CC_KV_MARGIN + extra;
    const size_t kv = grow ? q36cc_mirror_at(m, cap) : 0;
    if (grow && g_q36_layout.devices) {
        if (cap > g_q36_layout.positions) return 0;
        const size_t host = q36_layout_bytes(&g_q36_layout, cap, -1);
        if (host && 2.0 * host > compat_mem_available_gb() * 1e9) return 0;
        for (int d = 0; d < g_q36_layout.devices; ++d) {
            if (g_q36_layout.devices == 1) break;
            int dev = coli_cuda_device_at(d);
            if (dev == ch->dev) continue;
            size_t freeb = 0, all = 0;
            if (!coli_cuda_mem_info(dev, &freeb, &all) || freeb > all ||
                freeb < q36_layout_bytes(&g_q36_layout, cap, d) + keep) return 0;
        }
    }
    const size_t stage = ch->dm_stage ? 0 : q36cc_stage_est(ch, m);
    const size_t output = (size_t)nlogits * ((size_t)m->c.vocab + m->c.hidden) * sizeof(float);
    const size_t row = q36cc_row_bytes(m);
    if (!row) return 0;
    const size_t costs[] = {keep, kv, stage, output};
    for (size_t i = 0; i < sizeof costs / sizeof *costs; ++i) {
        if (room < costs[i]) return 0;
        room -= costs[i];
    }
    const int limit = r;
    while (r > ch->rows && (size_t)r > room / row) {
        if (r <= 256) return 0;
        r = r < 512 ? 256 : r / 2;
    }
    if (r < limit)
        fprintf(stderr, "[chain] qwen36: limiting the prompt to %d rows for available memory (requested %d)\n", r, limit);
#endif
    return r;
}

/* Pre-allocate the prompt chunk scratch, routed expert table, and initial KV mirrors
 * after expert-tier initialization to avoid allocating them in the first request. */
static void q36cc_warm_buffers(Model *m) {
    if (!g_cuda_chain || qq_active() || g_pilot) return;
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok || ch->failed || !ch->device_profile) return;
    int CH = q36cc_admit_chunk(ch, m, INT_MAX, 1);
    if (!CH || !q36cc_mirror(ch, m, 0) || !q36cc_scratch(ch, m, CH)) return;
    if (m->c.n_experts > 0 && ch->dm_on) {
        const char *ef = getenv("COLI_CUDA_MOE_FUSED");
        int fused = ef && !strcmp(ef, "1");
        fprintf(stderr, "[chain] qwen36: moe down: %s (" COLI_GPU_SW "_MOE_FUSED=%d)\n",
                fused ? "atomic accumulation enabled for eligible prompt kernels" : "rank-order sum", fused);
        q36cc_dm_begin(ch, m, 1);
        q36cc_dm_end(ch);
    }
}
static void q36cc_warmstart(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    if (!g_cuda_chain || !ch || !ch->ok || ch->failed || !ch->device_profile) return;
    /* Load both CUDA modules before the first L4 prompt. Older backends load them on demand. */
    if (ch->device_profile == Q36_GPU_L4) (void)cc_preload();
    const unsigned buffers = Q36_PROMPT_CACHE | Q36_ASYNC_COPIES | Q36_ACTIVATION_CACHE |
                             Q36_DNREC | Q36_EXPERT_MATMUL;
    ch->request_phase = Q36CC_REQUEST_PREFILL;
    q36cc_set_permissions(ch, q36_device_features(ch->device_profile) & buffers);
    q36cc_warm_buffers(m);
    q36cc_end_request(ch);
}


/* Room for the KV mirrors at cap positions, and beside them for a prompt chunk: its scratch where
 * not yet allocated, the host pool's staging where not yet allocated, and Q36CC_KV_MARGIN for the
 * driver (a kernel's first launch loads its code into device memory). Where the device lacks it,
 * the expert tier gives memory back (qt_chain_give_back). Under CUDA_EXPERT_GB=auto the tier filled
 * an 8 GB card and left the mirrors the half of the free memory a chunk's scratch did not take: a
 * 20.6K-token prompt's ran a frame out of memory and every later step went to the CPU (#2734). */
static void q36cc_mirror_room(Q36CChain *ch, Model *m, int cap, size_t held) {
    const size_t want = q36cc_conv_kv_bytes(m, cap);
    if (want <= held) return;
    const int CH = q36cc_rows_max(ch, m);
    size_t need = want - held + Q36CC_KV_MARGIN;
    if (CH > ch->rows) need += (size_t)(CH - ch->rows) * q36cc_row_bytes(m);
    if (!ch->dm_stage && !ch->dm_stage_off) need += q36cc_stage_est(ch, m);
    q36cc_room_from_tier(ch, need);
}

/* Every layer for S rows from host rows xh, the last nlogits rows' logits into `logit`;
 * xh gets the final rows back when want_x. 0 = not taken (nothing on the device
 * changed, or the device was lost and the state rebuilt: the CPU runs the step).
 * Otherwise the layers it ran (every one: *rows_only stays 0). */
static int q36cc_forward(Model *m, float *xh, int S, int pos_base, FILE *lf, int want_x, int nlogits, float *logit,
                         int *rows_only) {
    *rows_only = 0;
    Q36CChain *ch = q36cc_of(m);
    if (!g_cuda_chain || qq_active() || g_pilot || m->mux_rows || !ch || !ch->ok || ch->failed) {
        q36cc_dm_flush_books(ch, m);
        return 0;
    }
    const int ordered_books = !ch->device_profile || q36cc_permits(ch, Q36_ASYNC_COPIES);
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, E = c->n_experts;
    int CH = q36cc_admit_chunk(ch, m, S, nlogits);
    if (!CH) {
        q36cc_dm_flush_books(ch, m);
        fprintf(stderr, "[chain] qwen36: insufficient room for KV and prompt buffers, using the per-matrix path\n");
        return 0;
    }
    int rows = S < CH ? S : CH;
    int half = c->rotary_dim / 2;
    if (ch->pend_books && (!ordered_books || rows > ch->rows || ch->mx_rows || m->snap_rows > 0 || !q36cc_kvh() || m->kv_ring != 0 || (c->k_head_dim & 1) != 0))
        q36cc_dm_flush_books(ch, m);
    if (m->snap_rows > 0 && !q36cc_spec_slots(ch, m, m->snap_rows)) {
        fprintf(stderr, "[chain] qwen36: device memory for a verify's %d copies refused; this verify on the CPU\n", m->snap_rows);
        return 0;
    }
    int mirror_ok = 1;   /* a multiplexed step's places are grown (q36cc_mux_step); the held one's to this step's end */
    if (!ch->mx_rows && ch->conv && ch->conv_cur >= 0) {
        q36cc_conv_save(ch);
        mirror_ok = q36cc_conv_grow(ch, m, ch->conv_cur, pos_base + S);
        q36cc_conv_load(ch, ch->conv_cur);
        if (!mirror_ok && q36cc_stage_drop(ch)) {
            q36cc_conv_save(ch);
            mirror_ok = q36cc_conv_grow(ch, m, ch->conv_cur, pos_base + S);
            q36cc_conv_load(ch, ch->conv_cur);
        }
        if (!mirror_ok) { q36cc_pool_off(ch, m); mirror_ok = q36cc_mirror(ch, m, pos_base + S); }
    } else if (!ch->mx_rows) {
        if (!q36cc_prompt_cache_enabled(ch)) {
            const int xc = q36cc_exact_cap(ch, m, pos_base + S);
            if (ch->cap != xc) q36cc_mirror_room(ch, m, xc, q36cc_mirror_held(ch, m));
        }
        mirror_ok = q36cc_mirror(ch, m, pos_base + S);
        if (!mirror_ok && q36cc_prompt_cache_enabled(ch) && !cc_lost()) {
            /* Growth with slack keeps the valid rows on the card. Under memory pressure,
             * the host's current rows allow the exact-size mirror to replace one layer at a time. */
            q36cc_dm_flush_books(ch, m);
            q36cc_mirror_room(ch, m, q36cc_exact_cap(ch, m, pos_base + S), q36cc_mirror_held(ch, m));
            mirror_ok = q36cc_mirror_exact(ch, m, pos_base + S);
            if (mirror_ok) ch->host_cap = m->kv_cap;
        }
        if (!mirror_ok && !cc_lost() && q36cc_stage_drop(ch)) {
            mirror_ok = q36cc_mirror_exact(ch, m, pos_base + S);
            if (mirror_ok) ch->host_cap = m->kv_cap;
        }
    }
    /* the scratch for a power of two of rows (from 64, at most a chunk's): sized to the rows
     * exactly, every prompt longer than any before regrew some thirty device and page-locked
     * buffers (LFM3-VL-2B on CUDA: 48 ms such a prompt of 484 tokens, 34 one of 483 after) */
    int srows = rows;
    if (srows > ch->rows) { srows = 64; while (srows < rows) srows *= 2; if (srows > CH) srows = CH; if (srows < rows) srows = rows; }
    const int greedy = !logit && !lf && !ch->mx_rows && q36cc_greedy_ok(m, S, nlogits);
    if (!mirror_ok || !q36cc_scratch(ch, m, srows) || (lf && !cc_reserve(&ch->lfd, (size_t)L * 3 * D * sizeof(float), CC_DOWN)) ||
        (want_x && !cc_reserve(&ch->xd, (size_t)rows * D * sizeof(float), CC_DOWN)) ||
        (nlogits > 1 && (!cc_reserve(&ch->fin, (size_t)nlogits * D * sizeof(float), CC_DEV) ||
                         !cc_reserve(&ch->out, (size_t)nlogits * c->vocab * sizeof(float), CC_DEV) ||
                         (!greedy && !cc_reserve(&ch->outd, (size_t)nlogits * c->vocab * sizeof(float), CC_DOWN))))) {
        q36cc_dm_flush_books(ch, m);
        size_t fr = 0, tot = 0;
        coli_cuda_mem_info(ch->dev, &fr, &tot);
        fprintf(stderr, "[chain] qwen36: device memory for %d rows refused (%.2f GB free, the KV mirrors %d positions, %.2f GB); "
                        "the per-matrix path\n", rows, fr / 1e9, ch->cap, q36cc_mirror_held(ch, m) / 1e9);
        ch->failed = 1;
        if (ch->device_profile) cc_select_qwen36_profile(0);
        ch->device_profile = Q36_GPU_NONE;
        if (ch->conv) q36cc_mux_drop(m);   /* the conversations' states the device holds, to the host */
        return 0;
    }
    /* DFlash2's drafter (dflash_cuda.h): the rows after its target layers, each chunk's keys and values */
    DfDrafter *df = g_q36_df.on && !ch->mx_rows ? &g_q36_df : NULL;
    if (df && !df_reserve(df, rows, m->kv_cap)) {
        /* its weights off the device too: kept there, they left the chain's prompt chunks little room (Qwen3.8-27B
         * UD-Q4_K_XL at 64K on 24 GB: a 1209-token prompt 67 s against 1.5) */
        fprintf(stderr, "[dflash] device memory for the drafter's rows refused: drafts off, the drafter's memory back to the chain\n");
        cc_finish(); df_free(df); df = NULL;
    }
    int snapped = 0, x_staged = 0;
    double w0 = ch->wait_ms, h0 = ch->host_ms;
    for (int c0 = 0; c0 < S; c0 += rows) {
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0;
        if (c0 > 0 && q36_chunk_control()) {   /* a STOP or CANCEL between two prompt chunks */
            q36cc_dm_flush_books(ch, m);
            ch->kv_slot = 0;
            q36cc_dm_end(ch);
            for (int i = 0; i < L; i++) if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
            ch->snap_valid = 0;
            return 0;
        }
        int can_2slot = ordered_books && ch->device_profile && !ch->dm_partial && q36cc_kvh() && !ch->mx_rows && m->kv_ring == 0 && (c->k_head_dim & 1) == 0;
        if (ch->pend_books && !can_2slot) q36cc_dm_flush_books(ch, m);
        ch->kv_slot = can_2slot ? (ch->pend_books ? (ch->pend_slot ^ 1) : ((c0 > 0 && n > Q36CC_ROUTED_ROWS) ? ((c0 / rows) & 1) : 0)) : 0;
        int ns = m->snap_rows - c0 < n ? m->snap_rows - c0 : n;   /* the rows of this chunk a verify copies */
        if (ns < 0) ns = 0;
        if (ns) snapped = c0 + ns;
        if (half && c->lfm3) {   /* LFM3's (rope_head_zt): the full layers' rot_full at theta, the rest
                                  * unrotated; the sliding layers' every frequency at theta_swa */
            float *cs = (float *)cc_ptr(ch->cs), *cw = cs + (size_t)ch->rows * c->rotary_dim;
            for (int s = 0; s < n; s++) {
                int at = ch->mx_rows ? ch->mx_rows[c0 + s].pos : pb + s;
                for (int j = 0; j < half; j++) {
                    float af = at * powf(c->theta, -2.0f * j / c->head_dim), aw = at * powf(c->theta_swa, -2.0f * j / c->head_dim);
                    cs[(s * half + j) * 2] = j < c->rot_full ? cosf(af) : 1.f; cs[(s * half + j) * 2 + 1] = j < c->rot_full ? sinf(af) : 0.f;
                    cw[(s * half + j) * 2] = cosf(aw); cw[(s * half + j) * 2 + 1] = sinf(aw);
                }
            }
        } else if (half) {   /* the CPU's own angles, cosines and sines (rope_head_partial / _mrope) */
            float *cs = (float *)cc_ptr(ch->cs), inv[256];
            const int norm_plain = !q36cc_norm_enabled(ch);
            if (!norm_plain)
                for (int j = 0; j < half; j++) inv[j] = powf(c->theta, -2.0f * j / c->rotary_dim);
            int mr = !ch->mx_rows && (m->mpos || m->rope_delta);
            #pragma omp parallel for schedule(static) if (n >= 64 && !norm_plain)
            for (int s = 0; s < n; s++) {
                int p3[3];
                int at = ch->mx_rows ? ch->mx_rows[c0 + s].pos : pb + s;   /* a multiplexed row: its own position */
                if (mr) mrope_at(m, pb + s, p3);
                for (int j = 0; j < half; j++) {
                    int axis = !mr ? 0 : (j % 3 == 1 && j < 3 * c->mrope_section[1]) ? 1 : (j % 3 == 2 && j < 3 * c->mrope_section[2]) ? 2 : 0;
                    if (g_q36_yarn) {
                        float *pair = cs + (s * half + j) * 2;
                        q36_yarn_pair(at, j, pair, pair + 1);
                        continue;
                    }
                    float freq = norm_plain ? powf(c->theta, -2.0f * j / c->rotary_dim) : inv[j];
                    float ang = (mr ? p3[axis] : at) * freq;
                    cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
                }
            }
        }
        /* the routed experts in the frame (the table before the frame): a decode-sized step's
         * every layer; a prompt chunk's layers whose experts are all in the table (a layer
         * with some elsewhere, or the prompt's re-plan of the residents, keeps the host's step) */
        int dm = E > 0 && ch->dm_on && (n <= Q36CC_DM_ROWS || !prefill_replan_on());
        if (dm && !q36cc_dm_begin(ch, m, n) && !(!cc_lost() && q36cc_stage_drop(ch) && q36cc_dm_begin(ch, m, n))) {
            if (cc_lost()) goto lost;
            fprintf(stderr, "[chain] qwen36: the routed experts' buffers or table refused; the host's step from here on\n");
            q36cc_dm_end(ch); ch->dm_on = dm = 0;
        }
        if (ch->dm_partial) { can_2slot = 0; ch->kv_slot = 0; }
#ifdef COLI_SYCL
        if (dm && ch->split && ch->dm_partial) {   /* two cards, an expert on neither: this step through the host as before */
            ch->split_off++;
            q36cc_dm_end(ch); dm = 0;
        }
#endif
        if (dm) memset(ch->dm_ran, 0, (size_t)L);
#ifdef COLI_SYCL
        if (dm) q36cc_eval_begin(ch, m, n);
#endif
        if (dm) cc_host_wait_arm(ch->dm_hfl);
        int use_staged = x_staged && c0 > 0;
        x_staged = 0;
        if (!q36cc_frame_begin(ch) ||
            !(use_staged ? cc_copy(ch->x, 0, ch->routed, 0, (size_t)n * D)
                         : cc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float))) ||
            !(ch->mx_rows ? q36cc_mux_push(ch, m, c0, n) : q36cc_push_state(ch, m, pb))) goto lost;
        /* the angles to the device once a step: a RoPE that read them where the host wrote them
         * paid the bus on every element, 11-16 us a call (Flint: 70 calls a token) */
        if (half && !cc_copy(ch->csd, 0, ch->cs, 0, (size_t)n * 2 * half)) goto lost;
        if (half && c->lfm3 && !cc_copy(ch->csd, (size_t)ch->rows * c->rotary_dim, ch->cs, (size_t)ch->rows * c->rotary_dim,
                                        (size_t)n * 2 * half)) goto lost;   /* the sliding layers' table */
        ch->dm_routed = q36cc_routes_only(n, ch->dm_fmt);   /* every chunk, before a layer reads it: a short one's layers copy after their routers */
        if (dm && !ch->dm_routed && q36cc_dm_tab(ch, 0, n, &(int){0}) == ch->dm_tabb)   /* the first staged layers' copies, one for each bank */
            for (int s = 1; s <= q36cc_banks(ch); s++) if (!q36cc_stage_from(ch, m, 0, s)) goto lost;
        int ok = 1, pending = 0, pend_i = -1, dm_ids_defer = 0;   /* pend_i: the hybrid layer the host serves after recording the next */
        unsigned pend_v = 0;
        CcBuf *routed = ch->routed;              /* where the layer before left its routed sum */
        const int fuse_norm = q36cc_norm_enabled(ch);
        int pend_fuse = 0;   /* the layer before was dense: its MLP's output (LFM3: not normalised yet) into x
                              * and x's norm in one pass (cc_addnorm) */
        for (int i = 0; i < L && ok; i++) {
            Layer *l = &m->L[i];
            int skip_nrm = fuse_norm && n >= 64 && c->is_attn[i] && !c->muse && !ch->mx_rows &&
                           l->q.q && l->k.q && l->v.q && !l->q.q4 && !l->k.q4 && !l->v.q4 && !l->q.gq && !l->k.gq && !l->v.gq &&
                           D == 2048 && c->q_heads * c->q_head_dim >= 256 && c->kv_heads * c->k_head_dim >= 256;
            /* A negative epsilon lets the CUDA norm omit its float output if it can
             * supply packed activations. The kernel uses the positive magnitude. */
            float in_eps = skip_nrm ? -c->eps : c->eps;
            int normed = 0;
            if (pending && pend_fuse) {
                CcAddNorm an = {n, D, 0, 0, 0, c->lfm3 ? (int)ch->o_pff[i - 1] : 0, (int)ch->o_in[i], c->lfm3 ? 1 : 0, c->eps};
                int r = cc_addnorm(ch->x, ch->ds, ch->prm, ch->nrm, &an);
                if (r >= 0) { ok = r; normed = 1; pending = 0; }
                else if (c->lfm3) ok = q36cc_norm(ch->ds, 0, ch->prm, ch->o_pff[i - 1], ch->ds, 0, n, D, c->eps);
                pend_fuse = 0;
            }
            if (pending) {
                ok = ok && q36cc_combine(ch, m, i - 1, n, routed, ch->o_in[i], fuse_norm ? ch->nrm : NULL, in_eps);
                normed = fuse_norm;
                if (ok && lf) ok = cc_copy(ch->lfd, ((size_t)(i - 1) * 3 + 2) * D, ch->x, (size_t)(n - 1) * D, D);
            }
            if (ok && df && i > 0 && df_tap_index(df, i - 1) >= 0 && !df_tap(df, ch->x, 0, D, 1, n, df_tap_index(df, i - 1), 0)) {
                df->on = 0; df = NULL;
            }
            if (!normed) ok = ok && q36cc_norm(ch->x, 0, ch->prm, ch->o_in[i], ch->nrm, 0, n, D, in_eps);
            if (ch->mx_rows) ok = ok && (c->is_attn[i] ? q36cc_attention_mx(ch, m, l, i, n, c0) :
                                         c->lfm3 ? q36cc_shortconv_mx(ch, m, i, n, c0) : q36cc_deltanet_mx(ch, m, l, i, n, c0));
            else ok = ok && (c->is_attn[i] ? q36cc_attention(ch, m, l, i, n, pb, ordered_books) :
                             c->lfm3 ? q36cc_shortconv(ch, m, i, n, c0, ns) : q36cc_deltanet(ch, m, i, n, c0, ns));
            if (ok && lf) ok = cc_copy(ch->lfd, (size_t)i * 3 * D, ch->tmp, (size_t)(n - 1) * D, D);
            CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            int fused = -1;   /* the branch into x and x's norm in one pass (cc_addnorm): -1 not taken */
            if (fuse_norm) {
                fused = ok && q36cc_ew_norm(ch, &add, ch->tmp, NULL, NULL, ch->o_post[i], ch->h2, n, D, c->eps);
                ok = fused;
            } else if (c->muse) {   /* Muse Spark: the branch normalised, then the residual gate */
                CcNorm pn = {n, D, 1, 0, D, D, 0, D, D, 0, 0, CC_NORM_NOW, c->post_eps, 1.f};
                CcEw g = {CC_EW_RESGATE, n * D, D, 1, 0, 1, 0, 0, 0, (int)ch->o_ra[i] + D, (int)ch->o_ra[i], 1.f};
                ok = ok && cc_norm(ch->tmp, ch->prm, ch->tmp, &pn) && cc_ew(ch->x, ch->x, ch->tmp, ch->prm, ch->prm, &g);
            } else {
                /* LFM3: the branch normalised (post_operator_norm) before it joins */
                CcAddNorm an = {n, D, 0, 0, 0, c->lfm3 ? (int)ch->o_po[i] : 0, (int)ch->o_post[i], c->lfm3 ? 1 : 0, c->eps};
                if (ok && !lf) fused = cc_addnorm(ch->x, ch->tmp, ch->prm, ch->h2, &an);
                if (fused >= 0) ok = fused;
                else {
                    if (c->lfm3) ok = ok && q36cc_norm(ch->tmp, 0, ch->prm, ch->o_po[i], ch->tmp, 0, n, D, c->eps);
                    ok = ok && cc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add);
                }
            }
            if (ok && lf) ok = cc_copy(ch->lfd, ((size_t)i * 3 + 1) * D, ch->x, (size_t)(n - 1) * D, D);
            if (fused < 0) ok = ok && q36cc_norm(ch->x, 0, ch->prm, ch->o_post[i], ch->h2, 0, n, D, c->eps);
            const int routed_l = E > 0 && !q36_dense_l(c, i);   /* a Flint dense layer: its MLP only */
            int dpart = 0;
            if (dm && routed_l) (void)q36cc_dm_tab(ch, i, n, &dpart);
            if (ok && dm && routed_l && (n <= Q36CC_DM_ROWS || !dpart || q36cc_chunk_hyb(ch, n))) {   /* routed in the frame, the residents (and a prompt chunk's
                                                              * host pool) here; a hybrid layer's host share once the next is recorded */
                unsigned v = 0;
                ch->dm_ran[i] = 1;
                /* a short chunk's staged layer waits for the device after its router (q36cc_dm_layer): the hybrid
                 * layer before it served first, or the device would wait for that host's rows */
                if (ok && pend_v && ch->dm_routed && n > Q36CC_DM_ROWS) { ok = q36cc_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }
                ok = ok && q36cc_dm_layer(ch, m, l, i, n, &v);
                if (!v) dm_ids_defer = 1;
                if (ok && pend_v) ok = q36cc_dm_serve(ch, m, pend_i, n, pend_v);
                pend_i = i; pend_v = v; routed = ch->dm_y; pending = 1;
                continue;
            }
            if (ok && routed_l) {
                ok = cc_matmul(ch->t_gate[i], ch->h2, 0, ch->lg, 0, n);
                if (ok && ch->rgf[i]) {   /* the router's rows down without the gate after each */
                    CcRegion *rgn = malloc((size_t)n * sizeof *rgn);
                    ok = rgn != NULL;
                    for (int s = 0; ok && s < n; s++) rgn[s] = (CcRegion){(size_t)s * E, (size_t)s * (E + 1), (size_t)E};
                    ok = ok && cc_copy_regions(ch->lgd, ch->lg, rgn, n);
                    free(rgn);
                } else ok = ok && cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E);
                if (c->muse) {   /* Muse Spark: the experts read the rows at their width, normalised */
                    CcNorm pn = {n, q36_eh(c), 1, 0, q36_eh(c), q36_eh(c), 0, q36_eh(c), q36_eh(c), (int)ch->o_pre[i], 0, CC_NORM_ADD1, c->eps, 1.f};
                    ok = ok && cc_matmul(ch->t_ld[i], ch->h2, 0, ch->lat, 0, n) && cc_norm(ch->lat, ch->prm, ch->lat, &pn) &&
                         cc_copy(ch->latd, 0, ch->lat, 0, (size_t)n * q36_eh(c));
                } else
                ok = ok && cc_copy(ch->h2d, 0, ch->h2, 0, (size_t)n * D);
                if (ok && pend_v) { ok = q36cc_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }   /* before a wait for the frame */
                double t0 = tm_now();
                ok = ok && cc_submit(1);   /* A1 */
                ch->wait_ms += tm_now() - t0;
                if (!ok) break;
                if (c->is_attn[i]) q36cc_kv_down(ch, m, i, n, pb, ordered_books);   /* the rows into the host's cache */
                /* A2: the shared expert, while the host computes the routed experts */
                ok = q36cc_frame_begin(ch) && q36cc_shared(ch, m, l, i, n) && cc_submit(0);
                double t1 = tm_now();
                moe_ex(m, l, i, (float *)cc_ptr(c->muse ? ch->latd : ch->h2d), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), 1);
                memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * q36_eh(c) * sizeof(float));
                double t2 = tm_now();
                tm_add(n, 2, t2 - t1); ch->host_ms += t2 - t1;
                ok = ok && q36cc_frame_begin(ch);
                routed = ch->routed;
            } else if (ok) {
                ok = q36cc_shared(ch, m, l, i, n);
                /* the next layer adds it and takes its norm in one pass where the combine is x += ds */
                pend_fuse = ok && i + 1 < L && !lf && !c->muse && l->sh_I > 0 && !l->sh_gate;
                /* LFM3: the MLP's output normalised (post_ffn_norm) before the combine adds it */
                if (ok && c->lfm3 && !pend_fuse) ok = q36cc_norm(ch->ds, 0, ch->prm, ch->o_pff[i], ch->ds, 0, n, D, c->eps);
                if (ok && i + 1 < L) ok = cc_submit(0) && q36cc_frame_begin(ch);
            }
            pending = 1;
        }
        if (ok) ok = q36cc_combine(ch, m, L - 1, n, routed, 0, NULL, c->eps);
        if (ok && df && df_tap_index(df, L - 1) >= 0 && !df_tap(df, ch->x, 0, D, 1, n, df_tap_index(df, L - 1), 0)) { df->on = 0; df = NULL; }
        if (ok && df && !df_ctx(df, n, pb)) { fprintf(stderr, "[dflash] the drafter's rows failed: drafts off\n"); df->on = 0; df = NULL; }
        if (ok && dm_ids_defer) ok = cc_copy(ch->dm_idsd, ch->kv_slot ? (size_t)L * ch->rows * c->topk : 0, ch->dm_ids, 0, (size_t)L * n * c->topk);
        if (ok && lf) ok = cc_copy(ch->lfd, ((size_t)(L - 1) * 3 + 2) * D, ch->x, (size_t)(n - 1) * D, D);
        if (ok && want_x) ok = cc_copy(ch->xd, 0, ch->x, 0, (size_t)n * D);
        int last = c0 + n == S;
        /* the final norm and lm_head on this chunk's share of the last nlogits rows. The head writes its
         * logits on the card and one copy takes them to outd: written into outd itself, one float per
         * warp over the bus, the head took 7.4 ms of a 13.5 ms step on an RTX PRO 4000, 0.9 ms this way */
        int lo0 = S - nlogits > c0 ? S - nlogits - c0 : 0, lo_n = nlogits ? n - lo0 : 0;
#ifdef COLI_SYCL
        int head2 = 0;
        if (ok && lo_n > 0 && ch->t_lm1) {   /* two cards: each its rows of the vocabulary (q36cc_head_setup) */
            int dst = c0 + lo0 - (S - nlogits);
            ok = q36cc_norm(ch->x, (size_t)lo0 * D, ch->prm, ch->o_final, ch->fin, (size_t)dst * D, lo_n, D, c->eps) &&
                 q36cc_head_split(ch, m, dst, lo_n, nlogits > 1 ? nlogits : 1);
            head2 = 1;
        } else
#endif
        if (ok && lo_n > 0) {
            int dst = c0 + lo0 - (S - nlogits);
            ok = q36cc_norm(ch->x, (size_t)lo0 * D, ch->prm, ch->o_final, ch->fin, (size_t)dst * D, lo_n, D, c->eps) &&
                 q36cc_mm(ch, ch->t_lm, &m->lm_head, ch->fin, (size_t)dst * D, ch->out, (size_t)dst * c->vocab, lo_n) &&
                 (greedy ? cc_pick_rows(ch->out, (size_t)dst * c->vocab, ch->gpick, c->vocab, lo_n)
                         : cc_copy(ch->outd, (size_t)dst * c->vocab, ch->out, (size_t)dst * c->vocab, (size_t)lo_n * c->vocab));
        }
        double t0 = tm_now();
        ok = ok && cc_submit(0);
        if (ok && ch->pend_books) q36cc_dm_flush_books(ch, m);
        if (ok && pend_v) ok = q36cc_dm_serve(ch, m, pend_i, n, pend_v);   /* the last hybrid layer's, the tail recorded */
        if (ok && ordered_books && ch->device_profile && dm && !pend_v && !ch->mx_rows && n >= 64) {
            int all_dm_ran = 1;
            for (int i = 0; all_dm_ran && i < L; i++) if (!ch->dm_ran[i]) all_dm_ran = 0;
            if (all_dm_ran) q36cc_kv_prefault(m, n, pb);
            if (all_dm_ran && !last) {
                int n_next = S - (c0 + n) < rows ? S - (c0 + n) : rows;
                float *dst_x = (float *)cc_ptr(ch->routed);
                const float *src_x = xh + (size_t)(c0 + n) * D;
                #pragma omp parallel for schedule(static)
                for (int s0 = 0; s0 < n_next; s0 += 64) {
                    int ns = n_next - s0 < 64 ? n_next - s0 : 64;
                    memcpy(dst_x + (size_t)s0 * D, src_x + (size_t)s0 * D, (size_t)ns * D * sizeof(float));
                }
                x_staged = 1;
            }
        }
#ifdef COLI_SYCL
        ok = ok && cc_finish() && (!(dm || head2) || !ch->split || q36cc_split_end(ch));
#else
        ok = ok && cc_finish();
#endif
        ch->wait_ms += tm_now() - t0;
        if (!ok) goto lost;
#ifdef COLI_SYCL
        if (!q36cc_eval_end(ch)) goto lost;
#endif
        if (dm && cc_host_wait_gave_up(ch->dm_hfl, "qwen36")) goto lost;
        int all_dm = dm && !pend_v && can_2slot &&
                     (!last ? n > Q36CC_DM_ROWS : (n >= 512 && !ch->conv && !m->resident_collecting && (m->hot_pinned || !m->freq)));
        for (int i = 0; all_dm && i < L; i++) if (!ch->dm_ran[i]) all_dm = 0;
        if (all_dm) { ch->pend_books = 1; ch->pend_n = n; ch->pend_pb = pb; ch->pend_slot = ch->kv_slot; }
        else if (dm) q36cc_dm_books(ch, m, n, pb, ordered_books);
        if (dm && n <= Q36CC_DM_ROWS) q36cc_promote(ch, m, n);
        else if (dm) { ch->pr_steps0 = ch->dm_steps; ch->pr_pairs0 = ch->dm_pairs; }   /* a prompt chunk's misses are not the brake's */
        /* a dense model reads its K/V rows back here, and so does a Flint dense layer (no
         * expert step ends its frame; q36c_forward_seg says what went wrong without it) */
        for (int i = 0; i < L; i++) {
            if (!c->is_attn[i] || (E > 0 && !q36_dense_l(c, i))) continue;
            q36cc_kv_down(ch, m, i, n, pb, ordered_books);
        }
        if (want_x) memcpy(xh + (size_t)c0 * D, cc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        if (ch->mx_rows)   /* each row's place: its row on the device, its DeltaNet state there only */
            for (int s = 0; s < n; s++) {
                Q36ccConv *v = ch->mx_conv[c0 + s];
                for (int i = 0; i < L; i++) if (c->is_attn[i]) v->kv_valid[i] = ch->mx_rows[c0 + s].pos + 1;
                v->dn_where = Q36CC_DEV; v->host_zero = 0;
            }
        else {
            for (int i = 0; i < L; i++) if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            ch->dn_where = Q36CC_DEV; ch->host_zero = 0;
        }
#ifdef COLI_SYCL
        if (last && ch->t_lm1) {   /* two cards: each row's two parts */
            q36cc_join_head(logit, nlogits, c->vocab, ch->head_v0,
                            (const float *)cc_ptr(ch->outd), (const float *)cc_ptr(ch->outd2));
        } else
#endif
        if (last && greedy) {
            const int *pk = (const int *)cc_ptr(ch->gpick);
            for (int r = 0; r < nlogits; r++) m->greedy_out[r] = pk[2 * r];
            m->greedy_done = 1;
            ch->greedy_rows += (unsigned long long)nlogits;
        } else if (last) memcpy(logit, cc_ptr(ch->outd), (size_t)nlogits * c->vocab * sizeof(float));
    }
    ch->kv_slot = 0;
    q36cc_dm_end(ch);
    if (lf) fwrite(cc_ptr(ch->lfd), sizeof(float), (size_t)L * 3 * D, lf);
    ch->snap_valid = snapped;
    ch->forwards++;
    if (S == 1) { ch->dec_n++; ch->dec_wait_ms += ch->wait_ms - w0; ch->dec_host_ms += ch->host_ms - h0; }
    return L;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    ch->pend_books = 0; ch->kv_slot = 0;
    fprintf(stderr, "[chain] qwen36: a frame of a %d-row step at position %d failed; the CPU runs from here on\n", S, pos_base);
    if (!cc_lost()) cc_finish();
#ifdef COLI_SYCL
    if (ch->split) { cc_device(ch->dev2); if (!cc_lost()) cc_finish(); cc_device(ch->dev); }   /* the second card's waits end too */
    q36cc_eval_end(ch);
#endif
    q36cc_dm_end(ch);
    if (!ch->mx_rows) q36cc_recover(m, pos_base);   /* the held conversation (none in a multiplexed step) */
    g_cuda_chain = 0; ch->failed = 1;
    if (ch->conv) q36cc_mux_lost(m);
    return 0;
}

/* One decode step of several conversations on the CUDA chain (q36c_mux_step's twin) */
/* snap (may be NULL): row s's state copied to snapshot slot snap[s] for a rejected draft's rollback
 * (q36cc_mux_rollback), -1 none; want_x: the rows' residuals back in xh (the MTP head's) */
static int q36cc_mux_step(Model *m, const Q36Row *rows, int S, float *xh, float *logit, const int *snap, int want_x) {
    Q36CChain *ch = q36cc_of(m);
    q36cc_dm_flush_books(ch, m);
    g_q36_df.len = 0;   /* DFlash2's drafter keeps one conversation's rows: several in a step leave it none */
    if (!g_cuda_chain || !ch || !ch->conv || !q36cc_pool_ok(ch) || S < 1 || S > q36cc_rows_max(ch, m)) return 0;
    if (snap) {
        int slots = 0;
        for (int s = 0; s < S; s++) if (snap[s] + 1 > slots) slots = snap[s] + 1;
        if (slots > Q36_SPEC_SNAPS || (slots && !q36cc_spec_slots(ch, m, slots))) return 0;
    }
    for (int s = 0; s < S; s++) if (rows[s].seq->mpos || rows[s].seq->rope_delta) return 0;
    Q36ccConv **e = malloc((size_t)S * sizeof *e);
    if (!e) return 0;
    q36cc_conv_save(ch);
    ch->conv_clock++;
    int ok = 1;
    for (int s = 0; s < S && ok; s++) {
        int k = q36cc_conv_get(ch, m, (int)(rows[s].seq - g_q36_mux_seq), 1);
        if ((ok = k >= 0)) { ch->conv[k].used = ch->conv_clock; e[s] = &ch->conv[k]; }
    }
    for (int s = 0; s < S && ok; s++) ok = q36cc_conv_grow(ch, m, (int)(e[s] - ch->conv), rows[s].pos + 1);
    int n = 0, ro = 0, failed_before = ch->failed;
    if (ok) {
        ch->mx_rows = rows; ch->mx_conv = e; ch->mx_snap = snap;
        n = q36cc_forward(m, xh, S, 0, NULL, want_x, S, logit, &ro);
        ch->mx_rows = NULL; ch->mx_conv = NULL; ch->mx_snap = NULL;
    }
    free(e);
    if (ch->failed && !failed_before) return 0;   /* lost: every place's state rebuilt on the host */
    if (ch->conv_cur >= 0) q36cc_conv_load(ch, ch->conv_cur);
    if (n) { ch->mux_steps++; ch->mux_rows += (unsigned long long)S; }
    else ch->mux_host_steps++;
    return n > 0;
}

/* A multiplexed verify's rejected drafts (q36cc_mux_step's snap): the conversation of mux slot `slot`
 * back to its state after the row copied to snapshot slot `snap` (-1: the state as the step left it),
 * `len` positions standing */
static int q36cc_mux_rollback(Model *m, int slot, int snap, int len) {
    Q36CChain *ch = q36cc_of(m);
    if (!ch || !ch->ok || !ch->conv) return 0;
    int k = -1;
    for (int j = 0; j < ch->nconv && k < 0; j++) if (ch->conv[j].slot == slot) k = j;
    if (k < 0) return 0;
    Q36ccConv *v = &ch->conv[k];
    for (int i = 0; i < m->c.n_layers; i++) if (m->c.is_attn[i] && v->kv_valid[i] > len) v->kv_valid[i] = len;
    if (snap < 0) return 1;
    if (snap >= ch->snap_slots || v->dn_where != Q36CC_DEV) return 0;
    for (int i = 0; i < m->c.n_layers; i++) {
        if (m->c.is_attn[i]) continue;
        CcBuf *t = v->rec[i]; v->rec[i] = ch->rec_snap[snap][i]; ch->rec_snap[snap][i] = t;
        t = v->ring[i]; v->ring[i] = ch->ring_snap[snap][i]; ch->ring_snap[snap][i] = t;
    }
    return 1;
}

static void q36cc_report(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    q36cc_dm_flush_books(ch, m);
    if (!ch || !ch->ok || !ch->forwards) return;
    CcStats st; cc_stats(&st);
#ifdef COLI_SYCL
    st.frames -= ch->stats_base.frames;
    st.ops -= ch->stats_base.ops;
    st.matmuls -= ch->stats_base.matmuls;
#endif
    fprintf(stderr, "[chain] qwen36: %llu forwards, %llu frames (%llu ops, %llu matmuls), %.1f ms waiting for the device, "
                    "%.1f ms of routed experts on the host, %.1f MiB on the device; per decode token %.2f ms waiting, %.2f ms of experts (%llu tokens)\n",
            ch->forwards, st.frames, st.ops, st.matmuls, ch->wait_ms, ch->host_ms, st.dev_bytes / 1048576.0,
            ch->dec_n ? ch->dec_wait_ms / ch->dec_n : 0.0, ch->dec_n ? ch->dec_host_ms / ch->dec_n : 0.0, ch->dec_n);
    if (ch->conv)
        fprintf(stderr, "[chain] qwen36: KV_SLOTS=%d: %llu decode steps of several conversations in the chain (%llu rows, "
                        "%.2f a step), %llu on the host's path; %d conversation%s state on the device, %llu handed over\n",
                g_q36_mux_slots, ch->mux_steps, ch->mux_rows, ch->mux_steps ? (double)ch->mux_rows / (double)ch->mux_steps : 0.0,
                ch->mux_host_steps, ch->nconv, ch->nconv == 1 ? "'s" : "s'", ch->conv_handed);
    if (ch->pool_reopens)
        fprintf(stderr, "[chain] qwen36: the conversations' places opened again %llu time%s after a mirror that did not fit closed them\n",
                ch->pool_reopens, ch->pool_reopens == 1 ? "" : "s");
#ifdef COLI_SYCL
    if (ch->dm_promoted)
        fprintf(stderr, "[qwen36] promotion uploads: pieces=%llu copies=%llu\n", 6 * ch->dm_promoted, ch->pr_copies);
    if (ch->guard_skips)
        fprintf(stderr, "[qwen36] device route guard: %llu host expert callbacks skipped\n", ch->guard_skips);
    if (ch->eval_calls || ch->poll_calls)
        fprintf(stderr, "[qwen36] route sync: polled=%llu polled_hits=%llu ordered=%llu ordered_hits=%llu\n",
                ch->poll_calls, ch->poll_hits, ch->eval_calls, ch->eval_hits);
    const Q36RouteStats *r = &m->route_stats;
    if (r->layers[QR_CPU] || r->layers[QR_HYBRID] || r->layers[QR_GPU])
        fprintf(stderr, "[qwen36] route batches: cpu=%llu hybrid=%llu gpu=%llu host_rows=%llu resident_rows=%llu "
                        "staged_rows=%llu fallback_rows=%llu cpu_ms=%.2f hybrid_ms=%.2f gpu_ms=%.2f amx_batches=%llu\n",
                r->layers[QR_CPU], r->layers[QR_HYBRID], r->layers[QR_GPU], r->host, r->resident,
                r->staged, r->fallback, r->ms[QR_CPU], r->ms[QR_HYBRID], r->ms[QR_GPU], xf_amx_batches());
#endif
    if (ch->dm_steps)
        fprintf(stderr, "[chain] qwen36: %llu layer steps with the routed experts in the frame, %llu of them hybrid "
                        "(%llu slots on the host in %.1f ms, %.1f ms waiting for the device's routes)\n",
                ch->dm_steps, ch->dm_hyb, ch->dm_pairs, ch->dm_host_ms, ch->dm_spin_ms);
    if (ch->p_steps || ch->p_chunks)
        fprintf(stderr, "[chain] qwen36: other cards: %llu decode layer steps and %llu prompt chunks' layers with their slots in the frame\n",
                ch->p_steps, ch->p_chunks);
#ifdef COLI_SYCL
    if (ch->t_lm1)
        fprintf(stderr, "[SYCL] qwen36: two cards: lm_head split by vocabulary in %llu steps (%llu rows), cards %d and %d\n",
                ch->head_steps, ch->head_rows, ch->dev, ch->dev2);
    if (ch->split)
        fprintf(stderr, "[chain] qwen36: two cards: %llu layer steps with the routed experts split between card %d and card %d, "
                        "%llu of prompt chunks split, %llu of prompt chunks on card %d reading card %d's experts, %llu steps through "
                        "the host (an expert on neither card)\n", ch->split_steps, ch->dev, ch->dev2, ch->split_chunk_steps,
                ch->split_bus_steps, ch->dev, ch->dev2, ch->split_off);
#endif
    if (ch->dm_promoted || ch->pr_braked || ch->dm_rebuilds > 1)
        fprintf(stderr, "[chain] qwen36: %llu experts promoted into the card by this conversation's routes (%llu landed), %llu steps braked; "
                        "the table read whole %llu times, %llu entries patched; %.1f ms choosing and staging, %.1f ms patching\n",
                ch->dm_promoted, ch->dm_landed, ch->pr_braked, ch->dm_rebuilds, ch->dm_patches, ch->promo_ms, ch->patch_ms);
    if (ch->dm_staged)
        fprintf(stderr, "[chain] qwen36: %llu prompt layer steps staged the host pool's experts, %llu of them only those their rows "
                        "route to (%.2f GB copied over the bus)\n",
                ch->dm_staged, ch->dm_routed_steps, ch->dm_stage_bytes / 1073741824.0);
    if (ch->hp_follows)
        fprintf(stderr, "[chain] qwen36: the host pool followed the residents before %llu prompt chunks: %llu experts joined it, "
                        "%llu left it, %.1f ms\n", ch->hp_follows, ch->hp_joined, ch->hp_left, ch->hp_ms);
    if (ch->greedy_rows)
        fprintf(stderr, "[chain] qwen36: %llu greedy rows picked on the card, no logits down (Q36_GREEDY_CARD=0: the logits)\n",
                ch->greedy_rows);
}
