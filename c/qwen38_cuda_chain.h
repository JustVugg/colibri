/* qwen38_cuda_chain.h -- Qwen3.8 Flash Next's layers as a dense chain on the CUDA device
 * (cuda_chain.h). Included once by qwen38_core.h in a COLI_CUDA build, after the CPU
 * forward it stands in for; COLI_CUDA_CHAIN=1 asks for it (q38cc_setup decides at
 * startup, after the tier placed the trunk). The CUDA twin of qwen38_chain.h, with the
 * same frames and the same state contract, on qwen36_cuda_chain.h's table:
 *   - four hyper-connection streams (hyper, S x 4H) stay on the device; every block
 *     reads them through its gated residual (per-stream norm, the low-rank down/up
 *     pair, the stream mix, the inject weights) and writes back hyper += inject x block;
 *   - the PLE layer: the n-gram table rows stay on the host (disk reads, in token
 *     order, with the n-gram history); only their rows go up, then key and value
 *     projections, the gate and the dilated convolution with its ring on the device;
 *   - QSA attention: the K/V/index-key rows on the device (the host's copies kept
 *     canonical), each block's pooled key computed once on the device when a step
 *     completes the block, and the indexer's top-k selection per query row on the
 *     device, feeding the attention's selection list;
 *   - the MTP head's layer (index c.layers) runs here too where Q38_MTP=1 asks for the head
 *     (q38cc_mtp_rows, as qwen38_chain.h's q38c_mtp_rows): its input, its attention over its
 *     own K/V mirror (the last attention ordinal, its own RoPE base), the shared expert, the
 *     routed experts the host's step (q38_moe_ex: the head's own GGUF), the mixer and lm_head
 *     for the draft; Q38_MTP_CHAIN=0 keeps it on the CPU; a verify forward (S = 2 to Q38_SPEC_ROWS) runs row-wise (the
 *     warp GEMV computes each row on its own: a decode step's bits) and snapshots the
 *     DeltaNet state, the conv rings and the PLE ring after each of its rows but the
 *     last on the device, one slot per row, so a draft rejected after row r rolls back
 *     by swapping slot r's device buffers in (q38cc_rollback).
 * Per layer the host gets the MoE input rows and the router logits, and the K/V and
 * index-key rows of an attention layer; it sends the routed sum back. The shared
 * expert runs on the device (frame A2) while the host computes the routed experts
 * through the fp8 tier.
 *
 * The matrices: the tier's resident int8 copies where the placer put them (w->gpu);
 * every other matrix of a layer, the final mixer and lm_head the chain uploads itself
 * (w->cc): the trunk's int8 rows when the CPU holds them (the same bits), else the
 * BF16/F32 rows as f32. So the chain runs whatever the placement did; what it costs in
 * VRAM beyond the tier's copies are the small matrices the placer never sees (the
 * gated residuals' low-rank pairs, the DeltaNet b/a rows, the PLE projections).
 *
 * State ownership as in qwen36's: the host's KV/index caches canonical, device mirrors
 * behind a watermark (kv_valid), pooled block keys behind pk_valid; the DeltaNet
 * state, conv rings and PLE ring on the device while the chain runs (dn_where),
 * brought back before the host reads them (prefix cache, pins) and pushed up after
 * the host writes them (reset, restore). Q38_DN_GPU's per-layer step is not set up
 * beside the chain. A device lost while it holds that state: the engine rebuilds it
 * on the CPU from the prefix record and continues there (q38cc_recover).
 * COLI_CUDA_CHAIN_FAULT=n fakes the loss at the n-th frame. */
#include "backend_names.h"   /* COLI_GPU_TAG and the other words a message uses for the device */
#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the places at the whole context, planned at the tier */
#include "cuda_chain.h"

#define Q38CC_HOST 0
#define Q38CC_DEV  1
#define Q38CC_BOTH 2
#define Q38CC_PROMO_WIN 64   /* frames the brake looks back on (q38cc_braked) */

/* A prompt chunk in two lanes (q38cc_chunk_lanes): every buffer that holds a lane's rows between
 * the ops of one step and the next, the other lane's kept here while one lane's ops are recorded
 * (q38cc_lane_use swaps them in); the host's arrays of rows too. */
#define Q38CC_LANE_BUFS(X) X(hyper) X(hn) X(low) X(mix) X(mixed) X(inj_a) X(inj_m) X(blk) X(q) X(k) X(v) X(ip) X(ctx) \
    X(qsc) X(sel) X(qkv) X(z) X(ab) X(cv) X(dny) X(lg) X(gs) X(us) X(hs) X(ds) X(sgd) X(keys) X(val) X(gated) X(normv) \
    X(mixd) X(lgd) X(kvd) X(routed) X(emb) X(embd) X(cs) X(csd) X(pcs) X(gseg) X(nseg) X(dm_ids) X(dm_w) X(dm_idsd) X(dm_wd) \
    X(dm_hid) X(dm_y) X(dm_hy) X(dm_dfl) X(dm_hfl) X(hyper_up)
typedef struct {
#define Q38CC_LB(f) CcBuf *f;
    Q38CC_LANE_BUFS(Q38CC_LB)
#undef Q38CC_LB
    float *host_routed, *host_emb;
    int rows;   /* the lane's rows: its buffers' strides (kvd's, the routes' by layer) */
} Q38CCLane;
#define Q38CC_PEERS 7   /* the other cards a chain's step takes (the tier's eight at most) */
typedef struct {
    int ok, failed, rows, cap, dev;
    int kvh;                          /* the K/V mirrors in float16 (q38cc_kvh) */
    /* the K/V mirrors in 4 bits (q38cc_kvq_on, CcKvq): the index keys' rows a ring of ikw positions (row t at t % ikw)
     * beside the pooled keys; what the attention reads in float16 (kq_rk, kq_rv): a step's selected rows (their lists
     * kq_sel) or a prompt chunk's positions (layer kq_layer's up to kq_upto, -1 none); the host's rows on their way up
     * (kq_uk, kq_uv) */
    int kvq, ikw, kq_layer, kq_upto, kc_layer, kc_upto;   /* kc_*: kq_rk, kq_rv holding codes (q38cc_kc_attn) */
    CcBuf *kq_sel, *kq_rk, *kq_rv, *kq_uk, *kq_uv;
    CcBuf *kq_ring, *kq_misc;   /* the layers' rings (ik their views) and kq_uk, kq_uv, kq_sel (views) in one allocation each */
    unsigned long long kq_gathers, kq_ranges, kq_range_pos, kq_direct, kq_code_pos;
    /* the 4-bit mirrors in pages (q38cc_kpg_on, CcKvPg): the whole context's in host memory (hkc, hvc), the card a pool of
     * kpg.slots pages (kc, vc) and each layer's page table (kpt) */
    int kpg, kpg_cap; CcKvPg kpg_g;
    CcBuf **hkc, **hvc, **kpt;
    int *kpg_dirty;   /* a layer's pool laid out again (q38cc_mirror): its table emptied before its next use */
    int *kh_keep;     /* a layer's rows whose codes a growth of the mirrors left in the host's pages (q38cc_push_kvq) */
    /* hkv_lo, hkv_hi: a layer's rows [lo, hi) whose float16 K and V the host does not hold, their codes in the host's
     * pages alone (Q38_HOST_KV_CODES, q38cc_kv_down); q38cc_host_kv decodes them where the host reads its rows */
    int *hkv_lo, *hkv_hi; unsigned long long hkv_skip, hkv_fill;
    int *kh_was;      /* q38cc_mirror's: kv_valid before a growth */
    unsigned long long kh_kept;   /* the rows those pushes did not code again */
    unsigned long long kp_resolves;
    int nl, head;                     /* every layer, and the final mixer and lm_head */
    size_t prm_floats;
    CcBuf *prm;
    size_t *o_an, *o_mn, *o_qn, *o_kn, *o_iqn, *o_ikn, *o_conv, *o_dn;
    size_t o_fn, o_ple, o_pconv;
    ColiCudaTensor **t_sg;            /* the shared expert's gate row, f32 */
    ColiCudaTensor **t_dn_ba;         /* concatenated dn_b + dn_a [2*VH, H], f32 */
    CcBuf **rec, **ring, **kc, **vc, **ik, **pk;
    CcBuf **rec_snap[Q38_SPEC_SNAPS], **ring_snap[Q38_SPEC_SNAPS];   /* a verify's copies, slot r after row r */
    CcBuf *snap_tab;   /* each layer's copies' device addresses (q38cc_snap_tab): a verify's rows in one dispatch */
    int snap_slots;
    CcBuf *ple_ring;                  /* [ple_nslots][W][SL]: current at ple_slot[0], the copy after row r at ple_slot[1+r] */
    int ple_slot[Q38_SPEC_ROWS], ple_nslots;
    int *kv_valid, *pk_valid, *attn_ord, n_attn;
    int dn_where, host_zero, snap_valid;
    CcBuf *hyper, *hn, *low, *mix, *mixed, *inj_a, *inj_m, *blk, *q, *k, *v, *ip, *ctx, *qsc, *sel;
    CcBuf *hyper_all;                          /* every row's streams through a prompt run layer by layer (q38cc_forward_lm) */
    CcBuf *hyf;                                /* a chunk's streams in floats where hyper_all keeps BF16 (h16: q38cc_hw_in) */
    int h16, hw_off, hw_n;                     /* hyper_all's values BF16 bits; the chunk q38cc_hw_in put in hyf */
    const float *lz_h; int lz_n;               /* q38cc_streams_lazy: the host rows whose final streams stay in hyper_all */
    /* the streams the hyper-connections read and write (q38cc_gr_read, q38cc_gr_apply, q38cc_ple):
     * hyper, or (hyp) a prompt chunk's rows of hyper_all from row hoff, in place */
    CcBuf *hyp; int hoff;
    /* a group of a segment's chunks whose routed experts run in one call (q38cc_moe_group): their mixed
     * rows, injections, routes and weights, the experts' sums; the groups, their chunks, those that
     * went chunk by chunk after all */
    CcBuf *mg_x, *mg_y, *mg_inj, *mg_ids, *mg_w; unsigned long long mg_groups, mg_chunks, mg_declined;
    CcBuf *mg_big; int mg_big_rows, mg_big_max; unsigned long long mg_big_n;   /* q38cc_mg_big: a prompt's larger groups' scratch */
    CcBuf *hyper_up, *ones_at; int ones_n;     /* a step's streams on their way in (q38cc_hyper_in); the rows of ones written in ones_at */
    /* a lane chunk's layer's pooled experts lane A routes most, copied over for the card's call
     * (q38cc_lane_stage): ls_i the layer (-1 none), ls_e its ls_n experts (ls_mark by expert:
     * left out of the host's serves), ls_ent their entries in mapped memory (ls_cap of them and a
     * zero one), ls_rg the copies of the entries into the table and back */
    int ls_i, ls_n, ls_cap; int *ls_cnt, *ls_e, *ls_cand; uint8_t *ls_mark; CcFetch *ls_fr; CcRegion *ls_rg; CcBuf *ls_ent;
    unsigned long long ls_experts, ls_layers;
    /* Q38_MISS_STAGE (q38cc_ms_stage): a prompt chunk's hybrid layer, the experts the host would compute
     * copied by it into page-locked RAM (ms_bounce) and over the bus into the prompt's staging
     * (dm_stage), the card's call of them on a table of their own (ms_img in mapped memory, ms_tab) into
     * ms_y (in dm_hid after the layer's sum), added to it; ms_want: the layer being served takes it, ms_n its experts */
    CcBuf *ms_bounce, *ms_tab, *ms_img, *ms_y; int *ms_cnt, *ms_cand; uint8_t *ms_mark; void **ms_slot;
    int ms_want, ms_n, ms_bad;
    unsigned long long ms_layers, ms_experts, ms_slots, ms_left; double ms_bytes, ms_copy_ms;
    int ms_seg, *lmh_ids; size_t lmh_cap; CcBuf *lmh_idd, *lm_bkd, *lm_bkd2;   /* lm_bkd: a layer's routes of a segment for the books after it; lm_bkd2 the other bank (books late) */
    unsigned long long lm_async_chunks, lm_async_layers;   /* lmh_idd: the segment's routes on their way down, a chunk's at its rows */   /* Q38_LM_HYBRID: a segment's layer staged once (ms_mark kept), its routes */
    unsigned long long lmh_layers, lmh_prompts; double lmh_route_ms, lmh_stage_ms, lmh_chunk_ms;
    /* Q38_LM_HYBRID_POOL: the segment's pooled experts of a hybrid layer in the staging after its misses (lmh_pn of
     * them), the layer's table rows that point there and the rows as they were (lmh_img: E entries each) */
    int lmh_pn; CcBuf *lmh_img; CcFetch *lmh_fr; uint8_t *lmh_seen;
    /* Q38_LM_POOL_AHEAD: a hybrid layer's pooled experts, all of them, copied into the staging's end as its first pass
     * starts (pa_layer, pa_np of them, pa_place an expert's place or -1), beside the pass's attention */
    int pa_layer, pa_np, *pa_place; CcFetch *pa_fr; unsigned long long pa_layers, pa_experts, pa_used, pa_after; double pa_bytes;
    /* Q38_LM_MISS_AHEAD: a long segment's hybrid layer's misses (pa_mn, pa_ml) read from the file by threads (pa_th)
     * into the staging's bounce (ms_bounce) as its first pass runs; pa_bbusy[0]: a copy from it the host has not seen
     * end may still read it */
    int pa_mlayer, pa_mn, *pa_ml, pa_th_on, pa_th_bad, pa_bbusy[2], pa_next; pthread_t pa_th[32]; double pa_join_ms;
    int pa_done, pa_fetched; unsigned long long pa_early;   /* reads ended (or skipped); the misses' copy issued in the first pass */
    uint8_t *pa_skip;   /* an expert the routes skipped: not read if its read has not started (the reader's next claim) */
    Model *pa_m; size_t pa_st; int64_t pa_gb, pa_db; unsigned long long pa_mlayers, pa_mexperts;
    /* Q38_LM_HYBRID_CARD: the segment's layer with every expert its rows take on the card (lmh_full: residents, the
     * misses and the pooled ones in the staging), ms_all asks q38cc_ms_load for every miss */
    int lmh_full, ms_all; unsigned long long lmh_full_layers, lmh_part_layers;
    size_t lm_seg_free, lm_seg_asked;   /* the card's free bytes and the streams' when a segment first halved */
    /* the exact arena's end lent to a long prompt (q38cc_lend): its slots (r, their class, the expert each held or -1),
     * the books as they were, the group's buffers there (mg_hid, mg_cap rows) */
    struct Q38CCLent { int r, cls, k; } *lent; int nlent, mg_cap;
    /* mg_wide: the loan's mg_x, mg_inj, mg_ids and mg_w hold the segment's rows (its hybrid layers' mixed rows,
     * injections and routes from q38cc_lmh_routes, read again by the groups: Q38_LM_ROUTE_ONCE) */
    int mg_wide; unsigned long long mg_wide_layers;
    unsigned long long hc_ronly;   /* a prompt chunk's hyper-connection reads with hn never in floats (Q38_HC_RONLY) */
    char *lend_base; size_t lend_bytes, lend_ar_bytes, lend_bump;
    CcBuf *mg_hid;
    unsigned long long lends, lend_out, lend_pool, lend_file, lend_rows, lend_down, lend_groups; double lend_ms, lend_back_ms; int lend_said[8];
    double lm_pre_ms, lm_up_ms, lm_post_ms;   /* a layer-major prompt before its first segment, its segments' streams up, after its last layer */
    double lm_fin_ms, lm_pick_ms;             /* of lm_post_ms: the wait for the last frames, the promotions picked */
    unsigned long long lmh_pool_layers, lmh_pool_experts; double lmh_pool_bytes;
    double lm_attn_ms, lm_moe_ms, lm_all_ms;   /* a layer-major prompt's first passes, its other layers' expert passes, all of it */
    unsigned long long lm_no[4];               /* prompts it declined: the tables, the table not staged, the hybrid layers, the streams */
    int lm_seg_low;                            /* the segment the card's room for its streams lowered it to (0: not lowered) */
    double lm_prof_ms[11], lm_bk_ms[5]; unsigned long long lm_prof_rows[2];                      /* Q38_LM_PROF: the PLE, the streams' read, attention, DeltaNet, the streams' write */
    int lm_stops, lm_saids;                    /* q38cc_lm_stop's lines said, q38cc_forward_lm's */
    unsigned long long lm_mapped, lm_mapped_rows;   /* prompts whose segments' streams stayed in page-locked RAM, their rows */
    unsigned long long lm_pipe;   /* layer-major prompts whose first passes kept a chunk's frame in flight */
    CcBuf *ps; int ps_valid;   /* a prompt-end snapshot's DeltaNet states and PLE ring, copied down by the frame (q38cc_snap_down) */
    int ps_pre, ps_ple;        /* the DeltaNet layers an in-pass snapshot copied (q38cc_snap_pre_begin), its PLE ring */
    CcBuf *psd; int ps_dev;    /* an in-pass snapshot's copies on the card (psd), brought down into ps when taken */
    Q38CCLane lane2; int lane_cur, lane_rows;  /* a prompt chunk's other lane (q38cc_chunk_lanes), the lane whose buffers are in, the rows its host arrays hold */
    unsigned long long lane_chunks;
    CcBuf *qkv, *z, *ab, *cv, *dny, *lg, *gs, *us, *hs, *ds, *sgd;
    /* mixed's rows quantized by the router's launch (cc_router_route) for the routed experts (cc_moe_xq): mixq_n rows of
     * mixq_src's, valid for the next q38cc_mixq_take of as many rows of the same buffer */
    CcBuf *mixq, *mixq_src; int mixq_n;
    CcBuf *emb, *embd, *keys, *val, *gated, *normv;   /* emb: the PLE rows the host writes, embd: on the device */
    CcBuf *mixd, *lgd, *kvd, *outd, *hypd, *find, *routed, *cs, *pcs;
    CcBuf *csd, *csd_of; int csd_n;   /* a decode step's or a verify's cs on the card: the copy of csd_of's first csd_n rows (q38cc_cs) */
    CcBuf *hyps;   /* a layer-major segment's streams down at its last layer, its chunks without a wait each (q38cc_l1_seg_ok) */
    /* hns: a layer-major segment's next read normed by its apply (Q38_HC_SEG_NORM): its factors, gn * C floats, then the f16
     * rows from half hns_xo; hns_tag[k] the norm (its offset + 1) chunk k's rows (hns_n[k] of them) hold, 0 none */
    CcBuf *hns; size_t hns_xo; int hns_use, hns_tag[64], hns_n[64];
    CcBuf *hns_inj; int hns_q[64];   /* chunk k's apply wrote down's int8 tiles where its f16 rows go and inject's sums at hns_inj[hoff C] */
    int qsc_in_carve; unsigned long long qsc_carved;   /* mirror growths that carved a chunk's QSA scores with them (Q38_QSC_CARVE) */
    unsigned long long hc_apn, hc_segn, hc_apq, hc_segq, hc_bf16_segs;   /* hyper-connection reads from rows their apply normed (a chunk's, a segment's; of the chunks', from int8 tiles) */
    unsigned long long l1_async;   /* the segments whose last layer took that */
    pthread_t l1_th; int l1_live, l1_n, l1_W; float *l1_dst; const float *l1_src;   /* hyps' copy to the caller's rows (q38cc_l1_start) */
    CcBuf *cs2, *pcs2, *kvd2, *emb2;   /* a layer-major prompt's first pass, a chunk's second bank of cs, pcs, kvd and emb (q38cc_lm_pipe) */
    CcBuf *outdev, *gpick;   /* a greedy caller's logits on the card and their picks down (q38cc_greedy_ok) */
    unsigned long long greedy_rows;
    CcBuf *gseg, *nseg;               /* a deep verify's PLE rows past its first copy (q38cc_ple) */
    /* the MTP head's layer (index c.layers) on the device (q38cc_mtp_rows): its norms in prm, the
     * embedding rows in (fin), a one per stream (ones), the rows and drafts it ran */
    int mtp_on; size_t o_mtp_emb, o_mtp_hid, o_mtp_mix; CcBuf *fin, *ones;
    /* the head's routed experts in RAM for the pool's server (q38cc_head_pool): gate, up and down of
     * expert e at hd_base + e hd_stride, as the pool lays them; hd_k0 = layers x experts, the head's
     * keys from there (q38cc_srv_where); hd_res: every one in the pool */
    uint8_t *hd_base, *hd_res; size_t hd_stride; int hd_tg, hd_td, hd_k0;
    CcBuf *hd_ids, *hd_w, *hd_idsd, *hd_wd; unsigned long long hd_rows;
    /* or on the card, the file's blocks or Q2_0 (q38cc_head_card): hd_dev their bytes, hd_tab their entries */
    CcBuf *hd_dev, *hd_tab; unsigned long long hd_card_rows; int hd_fmt, hd_fmt_d;   /* CcMoe.fmt and fmt_d of hd_tab's */
    CcBuf *dv_ids, *dv_y, *dv_x, *dv_pick; unsigned long long dv_drafts;   /* the draft list scored on the card */
    unsigned long long dv_gen; int dv_n; const DraftVocab *dv_at;
    unsigned long long mtp_rows, drafts, mtp_kv_only_rows;   /* mtp_kv_only_rows: prompt rows whose MLP the head skipped */
    float *host_routed, *host_emb;
    unsigned long long forwards, frames, fault_at, dec_n;
    double host_ms, wait_ms, dec_wait_ms, dec_host_ms;
    /* the routed experts in the frame (q38cc_dm_*) */
    int dm_on, dm_fmt, dm_gs, dm_read, dm_held;
    int *dm_cap0;   /* the layers' RAM cache slots before q38cc_dm_recheck gave them more (q38cc_dm_caps_back) */
    unsigned dm_epoch, dm_seq;
    CcExpert *dm_host; uint8_t *dm_res, *dm_ran, *dm_dev; int *dm_part;   /* dm_ran: the step's layers that ran so */
    CcBuf *dm_ids, *dm_w, *dm_idsd, *dm_wd, *dm_hid, *dm_y, *dm_hy, *dm_dfl, *dm_hfl, *dm_tab;
    CcBuf *la_lg, *la_ids, *la_w, *la_idsd;   /* Q38_LOOKAHEAD: layer i + 1's routes from layer i's input, a decode step's */
    struct Q38La *la;                          /* its reader thread (q38la_*) */
    CcBuf *dm_tabu, *dm_tabdu;   /* dm_tab and dm_tabd in mapped memory: a settle's changed entries copied from there (q38cc_promote_settle) */
    /* pool_cpu: a decode step's pooled experts on the CPU (q38cc_dm_serve), from the decode table
     * dm_tabd that lacks them (dm_partd: a layer with any such slot); pc_*: the CPU's scratch */
    CcBuf *dm_tabd; int *dm_partd, pool_cpu, pc_cap; float *pc_gu, *pc_hh, *pc_dn;
    /* late_on: a card that reads host memory as it is (coli_cuda_device_ats: a GB10) computes a decode step's missed
     * experts too: the host reads them into the RAM cache and writes their rows' addresses into dm_late (mapped, the
     * layer's E entries; late_prev its last step's), the device sums them into dm_hy2 (q38cc_dm_sum) */
    int late_on, *late_prev, *late_prevn, *late_dirty, late_ndirty; CcBuf *dm_late, *dm_hy2; unsigned long long late_slots, late_left; double late_ms;
    unsigned long long pc_pairs; double pc_ms;
    struct Q38CCSrv *srv; unsigned long long sv_jobs, sv_slots, sv_ns;   /* the pool's server (q38cc_srv_*) and its books merged so far */
    /* pc_prompt: a short prompt's chunks take the decode table too, their pooled slots on the CPU
     * by expert (q38cc_pool_groups) instead of every pooled expert staged over the bus; pg_*: the
     * scratch (slots in expert order, their gathered rows, an activation per expert) */
    int pc_prompt, dm_dev_cap, pg_cap, pg_ecap, pg_qcap, pg_scap; int *pg_a, *pg_pos, *pg_start, *pg_o; const uint8_t **pg_g;
    float *pg_x, *pg_gu, *pg_hh, *pg_dn; gq_act *pg_ax, *pg_ah;
    unsigned long long pg_pairs, pg_groups; double pg_ms;
    /* the choice (q38cc_pc_take): the bus's rate and a pooled slot's CPU time as measured at the
     * pool's start (q38cc_bus_probe, q38cc_cpu_probe), the routes the pool takes by the history, the bytes a chunk
     * stages; the prompts that took the CPU and those that staged */
    double pc_bus_gbs, pc_slot_us, pc_frac0, pc_stage_bytes;
    int pc_team;                         /* the grouped kernel's team the probe kept */
    unsigned long long pc_took, pc_staged;
    unsigned long long dm_steps, dm_hyb, dm_pairs;   /* layer steps in the frame, the hybrid ones, slots the host computed */
    double dm_host_ms, dm_spin_ms;
    /* a hybrid layer of a decode step without a slot of the host's: the device goes on without the
     * host's word (q38cc_dm_skips; dm_skip_on: the backend has cc_wait_host_if), dm_skip such steps */
    int dm_skip_on; unsigned long long dm_skip, sv_skips;
    /* a decode step's pooled experts between the bus and the CPU (q38cc_pb_*): dm_tdb[k] 1 where the decode table
     * keeps pooled expert k's entry (the device reads it over the bus, the CPU computes the others), pb_num of 256 of
     * the pooled experts so; the CPU's rate measured over decode steps (pb_*). pb_cur: the share the decode table holds,
     * pb_num in a decode step's, 0 in a prompt chunk's (whose GEMMs would read the bus's share over it row tile by row
     * tile: a 52-token prompt's first token 0.6 -> 3.2 s), the table rewritten where a forward's differs */
    uint8_t *dm_tdb; int pb_num, pb_on, pb_win, pb_upd, pb_cur, pb_use, pb_fix; double pb_link, pb_ms0, pb_acc_ms; unsigned long long pb_jobs0, pb_acc_jobs;
    /* a decode step's pooled experts: the CPU's or the bus's (q38cc_pd_*). pd_mode 0 measured, 1 the
     * CPU's, 2 the bus's; pd_dec 1 once decided (pd_bus), pd_now this forward's (1: the bus);
     * pd_stg the staging given to cc_moe; the round's steps (pd_k from pd_k0) and times by path
     * (0 the CPU's, 1 the bus's, 2 the CPU's with the bus's share, pb_use) and rows, the next round at
     * pd_next; pd_split 1 where the share was the choice; pd_drop the paths a round measures no more
     * (Q38CC_PD_DROP), pd_turn the measured steps the round gave its paths in turn */
    int pd_mode, pd_dec, pd_bus, pd_now, pd_stg, pd_rounds, pd_st_n; size_t pd_st_slot;
    unsigned long long pd_k, pd_k0, pd_next;
    double pd_t[3][16], pd_ms[3]; int pd_n[3][16], pd_rows, pd_split, pd_drop, pd_turn;
    /* the host pool (q38cc_pool_init): pool_n experts in pool_nb buffers of pool_per, pool_of[l*E+e] its slot or -1 */
    CcBuf **pool_buf; int pool_nb, pool_per, pool_n; size_t pool_stride; int32_t *pool_of;
    /* the pool packed at each layer's own expert size (NULL: places of the largest layer's): a
     * place's block and offset in it, each layer's expert bytes there and in a staging */
    int32_t *pool_bi; uint32_t *pool_bo; size_t *pool_lst;
    /* the int4-g64 sidecar's pool (i4_pool): a place is the sidecar's record as it is, the three matrices'
     * planar codes then their scales, at these byte offsets from the place (up's and down's codes, the
     * gate's, up's and down's scales); i4_lpool[i]: layer i has experts in the pool (its prompt tables then
     * hold planar entries) */
    int i4_pool; size_t i4_off[5]; uint8_t *i4_lpool;
    CcBuf *pool_stage;               /* a decode step's pooled experts copied here first (cc_moe_stage) */
    /* a prompt chunk's: a layer's pooled experts copied to dm_stage (cc_fetch) while the layers before it run */
    CcBuf *dm_stage, *dm_tabb; CcExpert *dm_hostb; CcFetch *dm_fr; int *dm_fro, *dm_frn, dm_stage_cap;
    CcBuf *lm_tab;   /* the table a prompt run layer by layer reads: dm_tabb where a chunk stages, else dm_tab */
    unsigned long long lm_resident;   /* such prompts with every expert on the card (lm_tab dm_tab) */
    size_t *dm_iv;                       /* layer i's places in dm_stage: bytes [iv[4i], iv[4i+1]) and [iv[4i+2], iv[4i+3]) (q38cc_stage_table) */
    unsigned long long dm_early, dm_early_bytes;   /* the copies started beside the layer before's experts (q38cc_stage_part) */
    size_t dm_stage_size;                /* dm_stage's bytes */
    unsigned long long dm_staged; double dm_stage_bytes;
    unsigned long long lm_forwards;            /* prompts run layer by layer */
    unsigned long long lazy_prompts, lazy_rows, lazy_back;   /* q38cc_streams_lazy: prompts, MTP rows read on the card, fetches */
    unsigned long long apply_norms;            /* hyper-connection applies done in the next norm's launch (cc_apply_norm_q) */
    CcBuf *sync_ps; unsigned long long sync_ones;   /* q38cc_sync_one's copy of the state, in one pass */
    unsigned long long norm_ropes;             /* a decode step's attention norms with their rope in one launch (cc_norm_rope) */
    unsigned long long kv_stores;              /* an attention step's rows stored in one launch (cc_kv_store) */
    unsigned long long router_routes;          /* a layer's router and routes in one launch (cc_router_route) */
    double hg_t, hg_sum; unsigned long long hg_n;   /* a decode step's frame end, the host's time from it to the next step's frame */
    /* adaptive promotion (q38cc_promote_*): the tier's arena is the chain's (own) */
    int own, promo_rate, stage_dirty;
    int stage_cuts;                      /* q38cc_mirror: the K/V mirrors took the prompt staging's end */
    CcBuf *kv_block;                     /* and the block of free memory the other layers' are views of */
    size_t stage_full;                   /* dm_stage_size before the mirrors took its end; 0: they hold none of it */
    char *ar_base; size_t ar_slot, ar_off_u, ar_off_d; int ar_n;
    /* the exact arena (qt_chain_arena_exact; ar_soff NULL: slots of one size): a slot's byte offset
     * (ar_cap at most), each layer's slot bytes, gate/up/down offsets and size class, a class's slots,
     * the bytes carved (ar_bump) of the arena's */
    size_t *ar_soff, ar_bump, ar_bytes; const size_t *ar_lsl, *ar_lou, *ar_lod; const int *ar_lcls;
    size_t ar_end;                       /* the exact arena's bytes at the start: the K/V mirrors take its end as they grow */
    int kv_grows; size_t kv_carved;      /* the mirrors' growths, and the arena's end they took (q38cc_mirror) */
    int ar_cap, ar_ncls, **ar_cls, *ar_cn, *ar_cc;
    int32_t *vslot, *owner;              /* [L*E] an expert's slot (-1), [ar_n] a slot's expert (-1) */
    uint8_t *busy;                       /* [ar_n] a newcomer's bytes on their way */
    uint32_t *heat; uint32_t heat_tick;  /* [L*E] this conversation's routes, halved every Q38CC_DECAY rows */
    /* pk_once: q38cc_promote_pick takes an expert once a call (pk_seen [L*E] at pk_stamp): a layer-major prompt's picks
     * after its last layer, the last chunk's routes again a chunk's worth of times */
    uint32_t *pk_seen; uint32_t pk_stamp; int pk_once;
    int hp_rows;                         /* a prompt's rows since the last decode step (q38cc_heat_prompt) */
    int spec_pre;                        /* the deepest verify's copies were asked for (q38cc_forward) */
    /* park: the positions a forward asked for when the card refused its memory (q38cc_forward): the steps of that
     * conversation on the per-matrix path, a forward from the start or of fewer positions on the card again. 0: none */
    int park;
    int lm_mshyb;                       /* this layer-major prompt's staging: the hybrid layers' misses (q38cc_stage_table) */
    struct Q38CCPend { int k, slot; unsigned ticket; int ring, place; } *pend; int npend, cpend;   /* ring -2: a resident on its way to pool place `place` (q38cc_swap_init) */
    /* the swaps (q38cc_swap_init): pool_cap places with the spare ones, each place's bytes, the places and the
     * card's slots nobody holds */
    int promo_swap, pool_cap, sw_nfree, sw_nslot; size_t *pl_sz; int *sw_free, *sw_slot, *sw_scls;
    /* the conversation's RAM on loan to the pool (q38cc_loan_check): ln_nb blocks from ln_b0, given back from the
     * last while the free RAM is under ln_floor; ln_tokb the K/V bytes a position takes on the host */
    int ln_b0, ln_nb, ln_tick, ln_out, ln_back, ln_full; double ln_floor, ln_tokb;
    /* promotion with a partial pool (the SSD's regime, q38cc_promote_partial_on): an expert neither the card nor
     * the pool holds comes up from the file (its raw blocks read into pr_stage, a ring of page-locked places, then
     * over the bus), and a victim the pool lacks goes back to the host's step (dm_res 0) */
    int promo_partial, carve_host, pr_nslots; CcBuf *pr_stage; size_t pr_slot_bytes; unsigned *pr_ticket;
    uint8_t *pr_fly;                     /* [L*E] an expert from the file on its way: the host's still (dm_res 0) until it lands */
    int pr_n, pr_i[64], pr_e[64], pr_ring[64]; int64_t pr_gb[64], pr_db[64];   /* a batch's reads from the file, made together */
    unsigned long long host_misses, pr_from_file;
    int32_t *chg; int nchg;              /* table entries rewritten since the last write ([L*E] at most) */
    unsigned rng;
    unsigned long long promos, promo_victims, lm_books_late;
    unsigned long long pool_reads;   /* slots a step's table read from the pool */
    /* the brake (q38cc_braked): the routes and pool reads of the last Q38CC_PROMO_WIN frames;
     * at promo_hits percent on the card or more nothing moves (the baselines: the counters at
     * the last frame that was looked at) */
    int promo_hits, pr_wi, pr_wn; unsigned pr_wroute[Q38CC_PROMO_WIN], pr_wmiss[Q38CC_PROMO_WIN];
    unsigned long long routes, pr_routes0, pr_reads0, pr_braked;
    unsigned long long dec_routes, dec_off, dec_r0, dec_o0;   /* decode steps' routes (up to Q38CC_DM_ROWS rows) and those off the card; at the last stats line */
    /* KV_SLOTS > 1 (qwen38.c's serve_mux): a place a conversation, its K/V, index and pooled keys, DeltaNet
     * state and PLE ring on the card (q38cc_conv_*); conv_cur the place the chain's arrays are now; a
     * multiplexed step's rows and their places (q38cc_mux_step) */
    struct Q38ccConv *conv; int nconv, conv_cur, conv_full;
    unsigned long long conv_clock, conv_handed, mux_steps, mux_rows, mux_host_steps;
    const Q38Row *mx_rows; struct Q38ccConv **mx_conv;
    CcBuf *mx_pcs[16];   /* a row's pooled keys' angles (q38cc_attention_mx): the host writes them before the frame runs */
    /* more than one card in the tier (q38cc_peer_wanted): the chain on dev, the experts the tier holds on the others
     * computed there in the host's step (dm_res Q38CC_PEER), peer_slots the slots they took */
    int peer; unsigned long long peer_slots;
    /* p2 (q38cc_p2_setup): a decode step's slots on the other cards in the frame. Each card pn of them (pdev) gets
     * the layer's rows and routes by a copy (pxb, pids), runs its experts (ptab, phid) and copies their rows of down's
     * output back to the chain's card (prem); there they join the card's own (cc_moe_merge, ptabc: ptab's entries as
     * flags) and the sum reads every slot (dm_tabs: both cards' entries). pfl0 the chain's card's marks of the
     * copies back, pfl1 the other card's of the copies there. p_any[i]: layer i has an expert on another card;
     * dm_partp[i]: one on no card (the host's step); p2_pend the layer whose copies back the sum waits for. p2_chunk: a
     * prompt chunk's too, the other card's rows put in slot order (cc_moe_rows_out, pout) and summed with the chain's card's
     * (cc_moe_join_peers) */
    int p2, p2_chunk, p2_tried, pn, pdev[Q38CC_PEERS], p2_pend; unsigned long long p2_steps, p2_chunks;
#ifdef COLI_SYCL
    unsigned long long p2_merges;
#endif
    CcBuf *ptab[Q38CC_PEERS], *ptabc[Q38CC_PEERS], *pxb[Q38CC_PEERS], *pids[Q38CC_PEERS], *phid[Q38CC_PEERS], *prem[Q38CC_PEERS], *pout[Q38CC_PEERS];
    CcBuf *pfl0[Q38CC_PEERS], *pfl1[Q38CC_PEERS], *dm_tabs;
    CcExpert *p_host[Q38CC_PEERS], *dm_hosts; uint8_t *p_any; int *dm_partp;
} Q38CChain;
/* dm_res of an expert the tier holds on a card other than the chain's (Q38CChain.peer) */
#define Q38CC_PEER 4
typedef struct Q38ccConv {
    int slot; unsigned long long used;
    CcBuf **rec, **ring, **kc, **vc, **ik, **pk, *ple_ring;
    int *kv_valid, *pk_valid, cap, dn_where, host_zero;
} Q38ccConv;
static Q38CChain *q38cc_of(Model *m) { return (Q38CChain *)m->cchain; }
#define Q38CC_MTP_TAIL 128   /* a prompt's last MTP head rows that run whole (q38cc_mtp_rows) */
/* layer i is an attention layer: the MTP head's (i == c.layers) is */
static int q38cc_attn_at(const Cfg *c, int i) { return i < c->layers ? c->is_attn[i] != 0 : 1; }
/* the MTP head's layer beside the chain: the model has the head, Q38_MTP=0 does not turn it off and
 * Q38_MTP_CHAIN=0 does not keep it on the CPU (unset, the engine keeps its drafts where the head's
 * routed experts reached the card too: q38cc_head_on_card) */
static int g_q38cc_mtp_fit_off;   /* q38cc_reserve_fit left the head off the card: the reserve did not fit with it */
static int q38cc_mtp_planned(Model *m) {
    const char *df = getenv("COLI_DFLASH");
    if (df && *df) return 0;
    const char *e = getenv("Q38_MTP"), *k = getenv("Q38_MTP_CHAIN");
    if (g_q38cc_mtp_fit_off && !(e && *e == '1') && !(k && *k == '1')) return 0;
    return m->mtp && !(e && *e == '0') && !(k && *k == '0');
}
static int q38cc_dm_able(Q38CChain *ch, Model *m);
static int q38cc_head_card(Q38CChain *ch, Model *m);
/* the MTP head's layer and its routed experts on the card (q38cc_head_card) */
static int q38cc_head_on_card(Model *m) { Q38CChain *ch = q38cc_of(m); return ch && ch->ok && ch->mtp_on && ch->hd_tab; }
static int q38cc_main_res_pct(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok || !ch->dm_on || m->c.experts <= 0 || m->c.layers <= 0) return 100;
    size_t tot = (size_t)m->c.layers * m->c.experts, res = 0;
    if (ch->dm_res) {
        for (size_t k = 0; k < tot; k++) res += (ch->dm_res[k] == 1);
        return (int)((res * 100) / tot);
    }
    if (!qt_ready()) return 100;
    for (int i = 0; i < m->c.layers; i++)
        for (int e = 0; e < m->c.experts; e++) {
            ColiCudaTensor *g, *u, *d;
            if (qt_chain_resident(i, e, ch->dev, &g, &u, &d)) res++;
        }
    return (int)((res * 100) / tot);
}
static int g_cuda_chain = 0;     /* COLI_CUDA_CHAIN asked for it and the chain is up */
/* q38_forward's rows hold their first stream only (its count of streams), the embedding every stream starts from: the
 * chain writes it into each (cc_write_rep), a quarter of a prompt's bytes over the bus and no copies on the host; 0 whole */
static int g_q38cc_hyper_one = 0;
/* step()'s forward, whose streams only the MTP head's rows read next (q38_mtp_feed): a layer-major prompt's last segment
 * leaves its final streams in hyper_all for q38cc_mtp_rows to copy on the card, and only its last row comes down (the
 * rest on demand, q38cc_streams_host); COLI_CUDA_CHAIN_LAZY_STREAMS=0 brings every row down */
static int g_q38cc_streams_lazy = 0;
/* a forward's rows before an in-pass snapshot (q38cc_snap_pre_begin): each DeltaNet layer runs them, copies its state and
 * ring into ps, then the rest; 0 none */
static int g_q38cc_snap_k = 0;
static int q38cc_lazy_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAZY_STREAMS"); on = !(e && *e == '0'); }
    return on;
}
#define Q38CC_ONE_ROWS 64   /* a forward of this many rows or more (a prompt's) */
static int q38cc_hyper_one_ok(int S) {
    static int on = -1;   /* COLI_CUDA_CHAIN_ONE_STREAM=0: the host writes every stream */
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_ONE_STREAM"); on = !(e && *e == '0'); }
    const ColiCudaChainOps *o = on && g_cuda_chain && S >= Q38CC_ONE_ROWS ? cc_ops() : NULL;
    return o && o->size >= offsetof(ColiCudaChainOps, write_rep) + sizeof o->write_rep && o->write_rep;
}
static unsigned long long g_q38cc_mtp_rows;   /* the MTP head's rows the chain ran, every model (tests) */

/* COLI_CUDA_CHAIN=1 asks for the chain, 0 turns it off; unset, on for a GGUF (without it the
 * experts the card leaves run on the CPU, a round trip a matrix: Qwen3.8-Flash-Next IQ2_XS on
 * an RTX PRO 4000, prompt 19-21 and decode 11.6 tok/s, against 185-187 and 47-48 with it) and for
 * native FP8 experts once the tier took them (Qwen4-35B-A3B FP8 on an RTX 3070 8 GB: decode 8.0
 * tok/s without it, 10.5 with it) */
static int q38cc_env_on(void) { const char *e = getenv("COLI_CUDA_CHAIN"); return e && *e ? *e == '1' : g_q38_gguf || g_q38_fp8_tier || g_q38_i4_tier; }
/* what the chain's reserve is counted from (q38cc_reserve_plan): a prompt chunk's rows, a layer-major segment's, the
 * MTP head beside the chain and its routed experts on the card, the prompt staging's bytes, the mirrors' positions and
 * whether K and V are float16 there */
typedef struct { int rows, lm, head, head_card, ctx, kvh, kvq; size_t stage; } Q38CCPlan;
static int g_q38cc_rows_fit;   /* the rows q38cc_reserve_fit lowered a chunk to (0: the default's) */
#define Q38CC_ROWS_SHORT 1024
static int g_q38cc_rows_short;   /* a card short of the experts: a chunk's rows at most these (q38cc_reserve_planned; 0: none) */
static int q38cc_rows_env(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    if (!(e && *e) && g_q38cc_rows_fit) return g_q38cc_rows_fit;
    /* a chunk reads every pooled expert over the bus once: at 512 rows a 1628-token prompt read them four times
     * (90.8 GB on an RTX 4090), at 2048 once (22.8 GB), 148.7 -> 352.4 tok/s. Each row keeps ~0.6 MiB of the
     * card for the chain (q38cc_reserve_bytes): 2048 rows hold 0.9 GiB more than 512, fewer experts there */
    int r = e && *e ? atoi(e) : 2048;
    return r < 1 ? 1 : r > 8192 ? 8192 : r;
}
#ifdef COLI_HIP_DLL
/* HIP on Windows, a card that shares the host's memory on a host of 48 GB or more (Strix Halo): 8192 rows a chunk. A
 * layer's experts then see four chunks' rows at once, each expert's weights decoded once for more rows. Asked of the
 * host, not the card: the reserve is planned before the card is opened (its memory 0 then), and the chunk's rows must be
 * the planned ones. Radeon 8060S (gfx1151, 64 GiB to the card), Qwen3.8 Flash Next UD-IQ3_XXS, a 10689-token prompt, two
 * runs each: 2048 rows 20.83 / 20.81 s, 4096 18.81 / 18.75, 8192 18.52 / 18.49; the chain's reserve 6.40 -> 11.46 GiB,
 * chat decode the same (63.5-65.6 against 63.2-64.9 tok/s) */
static int q38cc_hip_big_shared(int dev) {
    static int v = -1;
    if (v < 0) {
        double total_gb = 0, now_gb = 0;
        if (coli_cuda_device_integrated(dev)) compat_meminfo_gb(&total_gb, &now_gb);
        v = total_gb >= 48.0;
    }
    return v;
}
#endif
/* The rows the chain's reserve was sized for in this load (q38cc_plan_now's first plan; reset by q38cc_rows_plan_reset as
 * the tier offers the chain): the prompts run at them. The reserve asks at the tier's start, and a load that has not opened
 * the device yet cannot read its size there, so the reserve was sized for 2048 rows while the prompts, which read the size,
 * ran 1024 on a 16 GB card: Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an RTX 5080 held 4.63 GiB for the chain (2048 rows) and read a
 * 45k-token prompt in 1024-row chunks, its routed experts in calls of about 80 rows an expert (half their 128-row tiles),
 * in 8.1-8.3 s; at the rows the reserve holds 7.4-7.8, the experts the card holds the same (7175 -> 7150). */
static int g_q38cc_rows_plan;
static void q38cc_rows_plan_reset(void) { g_q38cc_rows_plan = 0; }
static int q38cc_rows_card(int dev);
/* Card-sized prompt chunk rows when COLI_CUDA_CHAIN_ROWS is unset: <=12 GiB GPUs keep ~0.9 GiB more VRAM for experts. */
static int q38cc_rows_for_card(int dev) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    if (e && *e) return q38cc_rows_env();
    if (g_q38cc_rows_fit) return g_q38cc_rows_fit;   /* what q38cc_reserve_fit lowered the card's default to */
    if (g_q38cc_rows_plan) {   /* what the reserve holds, under a short card's cap (q38cc_reserve_planned) */
        const int rs = g_q38cc_rows_short;
        return rs && rs < g_q38cc_rows_plan ? rs : g_q38cc_rows_plan;
    }
    return q38cc_rows_card(dev);
}
static int q38cc_rows_card(int dev) {
    const int rs = g_q38cc_rows_short;
    /* the card's size once: every step asks (a decode step three times), and cudaMemGetInfo took 20-47 us each on an
     * RTX PRO 4000, between a token's pick and the next step's first launch */
    static size_t tots[8];
    size_t tot = dev >= 0 && dev < 8 ? tots[dev] : 0;
    if (!tot) {
        size_t fr = 0, t = 0;
        if (coli_cuda_mem_info(dev, &fr, &t) && t > 0) { tot = t; if (dev >= 0 && dev < 8) tots[dev] = t; }
    }
#ifdef COLI_HIP_DLL
    if (q38cc_hip_big_shared(dev)) return rs && rs < 8192 ? rs : 8192;
#endif
    if (tot > 0) {
        /* 256 up to 7 GiB. Up to 9 it was 256 too: Qwen4-35B-A3B IQ3_XXS at --ctx 131072, a 12564-token prompt on 7.4
         * GiB of free VRAM 16.8 s at 256 rows, 11.7 at 512 and 11.8 at 1024, decode 76-83 / 74-78 / 72-73 tok/s. On
         * 5.6 GiB the experts 512 rows cost show in the decode (17.9 s and 51-55 tok/s at 256, 13.6-13.8 s and 48-53
         * at 512), so a 6 GB card keeps 256 (19 GB of RAM, six E-cores of an i5-13500) */
        if (tot <= ((size_t)7 << 30)) return 256;
        if (tot <= ((size_t)13 << 30)) return rs && rs < 512 ? rs : 512;
        if (tot <= ((size_t)17 << 30)) return rs && rs < 1024 ? rs : 1024;
    }
    return rs && rs < 2048 ? rs : 2048;
}
/* COLI_CUDA_CHAIN_LM_PIPE (q38cc_forward_lm's first pass): 0 waits for each chunk's frame before recording the next */
static int q38cc_lm_pipe_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LM_PIPE"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_LAYERWISE_RESIDENT (on): a prompt layer by layer where nothing stages too (q38cc_forward_lm_run) */
static int q38cc_lm_resident_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAYERWISE_RESIDENT"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_LAYERWISE (q38cc_forward_lm): 0 chunk by chunk */
static int q38cc_layer_major(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAYERWISE"); on = !(e && *e == '0'); }
    return on;
}
/* a prompt run layer by layer goes in segments of this many rows (whole chunks, at least one):
 * a segment's streams on the device (hyper_all) stay bounded whatever the prompt's length.
 * COLI_CUDA_CHAIN_LAYERWISE_ROWS sets it (tests: two segments of a short prompt) */
static int g_q38cc_lm_fit;   /* the segment q38cc_reserve_fit lowered it to (0: the default's) */
static int q38cc_lm_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS"); r = e && atoi(e) > 0 ? atoi(e) : 0; }
#ifdef COLI_HIP_DLL
    /* q38cc_hip_big_shared's card: 32768, a prompt's rows one segment, its final streams all kept on the card for the MTP
     * head (the first segment's came down and went up again: 335 MB each way at 8192 rows). Radeon 8060S, Qwen3.8 Flash
     * Next UD-IQ3_XXS, a 10689-token prompt, two pairs: 17.60 / 17.51 -> 17.12 / 17.17 s, the reserve 11.46 -> 13.01 GiB */
    if (!r && !g_q38cc_lm_fit && q38cc_hip_big_shared(0)) return 32768;
#endif
    return r ? r : g_q38cc_lm_fit ? g_q38cc_lm_fit : 8192;
}
/* a prompt of up to this many rows may compute its pooled experts on the CPU (q38cc_pool_groups)
 * while the card computes its own (q38cc_pc_take decides): COLI_CUDA_CHAIN_POOL_CPU_ROWS sets
 * it, 0 stages them all over the bus as a longer prompt's chunks do */
#define Q38CC_PC_ROWS 2048
/* the CPU where its estimate is at most this many times the bus's copy: its share overlaps the
 * card's own experts, the copy the layers before. Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000
 * (PCIe 4.0 x8, 11.8 GB/s, 14 cores): at 1912 rows the CPU's estimate was 1.41 times the copy's
 * and the prompt still 3.5% faster (418 -> 433 tok/s), at 452 rows 214 -> 406 */
#define Q38CC_PC_BUS 1.5
static int q38cc_pc_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_CHAIN_POOL_CPU_ROWS"); r = e && *e ? atoi(e) : Q38CC_PC_ROWS; if (r < 0) r = 0; }
    return r;
}
static void q38cc_fatal(const char *what) {
    fprintf(stderr, "[chain] qwen38: %s -- stopping (" COLI_GPU_SW "_CHAIN=0 keeps the state on the CPU)\n", what);
    exit(1);
}
static int q38cc_geometry_ok(const Cfg *c) {
    int attn = 0, dn = 0, kd = c->dn_kdim;
    int kd_ok = kd == 4 || kd == 8 || kd == 16 || kd == 32 || kd == 64 || kd == 128 || kd == 256;
    for (int i = 0; i < c->layers; i++) { if (c->is_attn[i]) attn = 1; else dn = 1; }
    if (attn && (c->head_dim > 256 || c->q_heads % c->kv_heads || (c->rotary_dim & 1) || c->rotary_dim > c->head_dim ||
                 c->idx_kheads != 1 || c->idx_dim > 256 || c->rotary_dim > c->idx_dim || c->idx_ratio < 1)) return 0;
    if (dn && (c->dn_vdim > 128 || !kd_ok || c->dn_convk < 2 || c->dn_convk > 9 || c->dn_vheads % c->dn_kheads)) return 0;
    if (c->ple_layer >= 0 && c->ple_layer < c->layers && (c->ple_convk - 1) * c->ngram_size > 32) return 0;
    return c->hc_count > 0 && c->hc_width == c->hc_count * c->hidden;
}
static size_t q38cc_ple_cells(const Cfg *c) { return (size_t)c->hc_width * (c->ple_convk - 1) * c->ngram_size; }
static int q38cc_selrow(const Cfg *c) { return 1 + c->idx_budget + c->idx_ratio - 1; }
static size_t q38cc_kv_stride(Q38CChain *ch, const Cfg *c) {   /* per attention layer in kvd: K, V, IK rows */
    return (size_t)ch->rows * (2 * (size_t)c->kv_heads * c->head_dim + c->idx_dim);
}

/* ---- the matrices ------------------------------------------------------------------ */
/* A weight's device copy: the tier's (w->gpu) or the chain's own (w->cc, made here from
 * the trunk's int8 rows, a GGUF's blocks, else the BF16/F32 rows as f32). NULL: nothing to
 * upload, or the device refused. */
static ColiCudaTensor *q38cc_t(Q38CChain *ch, Q38Weight *w) {
    if (!w) return NULL;
    if (w->gpu) {
        int d = -1;
        ColiCudaTensor *t = qt_dense_tensor(w->gpu - 1, &d);
        if (t && d == ch->dev) return t;
        if (t) return NULL;   /* on another card: the chain does not span cards */
    }
    if (w->cc) return (ColiCudaTensor *)w->cc;
    ColiCudaTensor *t = NULL;
    const int gf = q38_cuda_gq_fmt(w);
    if (w->q8 && w->q8sc) {
        if (!coli_cuda_tensor_upload(&t, w->q8, w->q8sc, 1, w->cols, w->rows, ch->dev)) return NULL;
    } else if (gf) {   /* a GGUF's blocks the placer did not take (below the trunk's floor): the file's rows */
        uint8_t *rows = NULL;
        if (gq_r16_base(w->gq_type) >= 0) {
            if (!(rows = (uint8_t *)malloc((size_t)w->rows * gq_row_bytes(gf - 100, w->cols)))) return NULL;
            gq_r16_unpack(w->gq_type, rows, (const uint8_t *)w->data, w->rows, w->cols);
        }
        int ok = coli_cuda_tensor_upload(&t, rows ? (const void *)rows : w->data, NULL, gf, w->cols, w->rows, ch->dev);
        free(rows);
        if (!ok) return NULL;
    } else if (w->data && (w->kind == Q38_WEIGHT_F32 || w->kind == Q38_WEIGHT_BF16)) {
        size_t n = (size_t)w->rows * w->cols;
        float *f = NULL, *ones = falloc(w->rows);
        for (int o = 0; o < w->rows; o++) ones[o] = 1.f;
        if (w->kind == Q38_WEIGHT_BF16) {
            f = falloc((int64_t)n);
            const uint16_t *src = (const uint16_t *)w->data;
            for (size_t i = 0; i < n; i++) f[i] = bf16_to_f32(src[i]);
        }
        int ok = coli_cuda_tensor_upload(&t, f ? f : (const float *)w->data, ones, 0, w->cols, w->rows, ch->dev);
        free(f); free(ones);
        if (!ok) return NULL;
    } else return NULL;
    w->cc = t;
    return t;
}
/* f32 rows [O x I] as a resident fmt 0 tensor (unit scales: the kernel reads none) */
static ColiCudaTensor *q38cc_f32_rows(int dev, const float *w, int I, int O) {
    ColiCudaTensor *t = NULL;
    float *ones = falloc(O);
    for (int o = 0; o < O; o++) ones[o] = 1.f;
    int ok = coli_cuda_tensor_upload(&t, w, ones, 0, I, O, dev);
    free(ones);
    return ok ? t : NULL;
}
#define Q38CC_MATS 24
static int q38cc_mats(Model *m, int i, Q38Weight **w, const char **nm) {
    Cfg *c = &m->c; Layer *l = &m->L[i]; int n = 0;
    Q38Weight *all[] = {&l->attn_gr.down, &l->attn_gr.up, &l->attn_gr.inject, &l->mlp_gr.down, &l->mlp_gr.up,
                        &l->mlp_gr.inject, &l->router, &l->sh_g, &l->sh_u, &l->sh_d};
    static const char *names[] = {"hcad", "hcau", "hcai", "hcmd", "hcmu", "hcmi", "router", "shg", "shu", "shd"};
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) { nm[n] = names[k]; w[n++] = all[k]; }
    if (q38cc_attn_at(c, i)) { nm[n] = "attnq"; w[n++] = &l->q; nm[n] = "attnk"; w[n++] = &l->k; nm[n] = "attnv"; w[n++] = &l->v;
                         nm[n] = "attno"; w[n++] = &l->o; nm[n] = "qsaidx"; w[n++] = &l->idx_qk; }
    else { nm[n] = "dnqkv"; w[n++] = &l->dn_qkv; nm[n] = "dnz"; w[n++] = &l->dn_z; nm[n] = "dnb"; w[n++] = &l->dn_b;
           nm[n] = "dna"; w[n++] = &l->dn_a; nm[n] = "dnout"; w[n++] = &l->dn_out; }
    if (i == c->ple_layer) { nm[n] = "plekey"; w[n++] = &l->ple_key; nm[n] = "plevalue"; w[n++] = &l->ple_value; }
    return n;
}
/* The device memory the chain takes after the tier sized its experts, which q38_tier_start
 * offers the placer as a component of its own ("chain", q38_tier_offer_chain) so the expert
 * budget leaves it, a GGUF's arena and the FP8 tier's promotions alike: the
 * K/V, index-key and pooled-key mirrors at the context's capacity, the DeltaNet state and a
 * verify's copy of it, a chunk's scratch (q38cc_bufs) and the read-backs, and the matrices
 * the chain uploads itself (those the trunk's table does not offer: below its floor), a
 * quarter more. Measured on Qwen3.8 IQ2_XS: the arena took the whole budget and the chain
 * found no room for its 256 rows. */
/* an expert's place in the host pool and the stagings (gate, up and down each from a 256-byte
 * boundary), from the GGUF's tensors (before the tier knows them); 0: not a GGUF */
#define Q38CC_PAD(b) (((size_t)(b) + 255) / 256 * 256)
#define Q38CC_I4_TYPE (-4)   /* the pool's server and pairs: a place is an int4-g64 sidecar record (Q38CChain.i4_pool), not a GGUF's rows */
/* a prompt chunk's staging of a layer's pooled experts, bytes at most: 512 MiB of the chain's reserve
 * and what the expert budget gives it past them (qt_reserve_stage); COLI_CUDA_CHAIN_PROMPT_STAGE_MB
 * sets it, none from the budget then */
static size_t q38cc_stage_mb_env(void) {
    static long v = -1;
    if (v < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMPT_STAGE_MB"); v = e && atol(e) > 0 ? atol(e) : 0; }
    return (size_t)v << 20;
}
static size_t g_q38cc_stage_fit;   /* what q38cc_reserve_fit lowered the prompt staging to (0: 512 MiB) */
static int g_q38cc_kv_fit_low;     /* and the mirrors' first capacity (0: q38cc_reserve_planned's, or 65536) */
#define Q38CC_PROMPT_STAGE (q38cc_stage_mb_env() ? q38cc_stage_mb_env() : g_q38cc_stage_fit ? g_q38cc_stage_fit : (size_t)512 << 20)
static size_t q38cc_gguf_stride(Model *m) {
    Cfg *c = &m->c; size_t st = 0;
    if (!g_q38_gguf || c->experts <= 0) return 0;
    for (int i = 0; i < c->layers; i++) {
        const gguf_tensor *t[3]; q38_gg_expert_tensors(m, i, t);
        size_t gb = (size_t)gq_row_bytes(t[0]->type, c->hidden) * c->inter, db = (size_t)gq_row_bytes(t[2]->type, c->inter) * c->hidden;
        size_t b = 2 * Q38CC_PAD(gb) + Q38CC_PAD(db);
        if (b > st) st = b;
    }
    return st;
}
static size_t q38cc_prompt_stage_bytes(Model *m) {
    size_t st = q38cc_gguf_stride(m);
    if (!st) return 0;
    size_t n = Q38CC_PROMPT_STAGE / st;
    if (n > (size_t)m->c.experts) n = (size_t)m->c.experts;
    return n * st;
}
/* The MTP head's routed experts on the card (q38cc_head_card, q38cc_head_native), COLI_CUDA_CHAIN_MTP_CARD=0
 * off: the head's file has them in Q8_0 (2.49 GiB for Qwen3.8's 512), and a draft's ten from RAM
 * kept the card waiting 1.9 ms for the CPU (an i5-13500, 16 threads) against 0.6 ms of the
 * head's own work. A draft is only a guess the verify judges: its experts' precision moves how
 * often a draft passes, never the text. Gate, up and down at 0, Q38CC_PAD(gate), twice that. */
static int q38cc_head_card_on(Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_MTP_CARD");
    if ((e && *e == '0') || !q38cc_mtp_planned(m) || m->c.experts <= 0 || m->c.hidden % 64 || m->c.inter % 64 ||
        !cc_moe_block_type(GQ_Q2_0))
        return 0;
    /* a snapshot's head (FP8 per 128 x 128, BF16 or F32): its experts expanded row by row (q38cc_head_card); with
     * Qwen4's int4-g64 sidecar its FP8 head's experts on the host kept the drafts at 1.1 tokens a forward, code at
     * 62-64 tok/s against the GGUF's 110 on a GB10 */
    if (!g_q38_gguf) return 1;
    const gguf_tensor *g[3]; q38_gg_expert_tensors(m, m->c.layers, g);
    for (int q = 0; q < 3; q++) if (!g[q] || !gq_has_int(g[q]->type)) return 0;
    return 1;
}
/* A GGUF head whose experts' types the card's kernel takes (cc_moe_block_type) keeps them as the
 * file has them, its blocks copied up, as the reference engine's draft layer does (Qwen3.8's
 * Q4_K: 0.42 GiB against Q2_0's 0.21); COLI_CUDA_CHAIN_MTP_CARD=q2 quantizes them to Q2_0 as
 * before. Fills t (the gate's, up's and down's tensors) when it does. */
static int q38cc_head_native(Model *m, const gguf_tensor **t) {
    const char *e = getenv("COLI_CUDA_CHAIN_MTP_CARD");
    if (!g_q38_gguf || (e && (e[0] == 'q' || e[0] == 'Q'))) return 0;
    const gguf_tensor *g[3]; q38_gg_expert_tensors(m, m->c.layers, g);
    for (int q = 0; q < 3; q++) if (!g[q] || !cc_moe_block_type(g[q]->type)) return 0;
    if (g[0]->type != g[1]->type) return 0;   /* gate and up share CcMoe.fmt */
    if (t) for (int q = 0; q < 3; q++) t[q] = g[q];
    return 1;
}
static size_t q38cc_head_card_stride(Model *m) {
    const Cfg *c = &m->c; const gguf_tensor *t[3];
    if (q38cc_head_native(m, t))
        return 2 * Q38CC_PAD(gq_row_bytes(t[0]->type, c->hidden) * c->inter) + Q38CC_PAD(gq_row_bytes(t[2]->type, c->inter) * c->hidden);
    return 2 * Q38CC_PAD(gq_row_bytes(GQ_Q2_0, c->hidden) * c->inter) + Q38CC_PAD(gq_row_bytes(GQ_Q2_0, c->inter) * c->hidden);
}
/* the K/V mirrors in float16: the rows rounded to it (q38_kv16) and a backend that reads such a
 * cache (cc_attn_h); a mirror holds their values exactly, in half the device memory */
static int q38cc_kvh(void) { return q38_kv16() && cc_kvh_ready(); }
/* The keys' and the values' bits, once: COLI_CUDA_KV_KBITS and COLI_CUDA_KV_VBITS (4, 8 or 16) where set; unset, 4 and 4
 * where the card is short of the experts (what it has for them under them, the mirrors at the context's positions in 8
 * bits and a GiB), so a small card's room goes to the experts; 8 and 8 where it holds them all, the float16 cache's
 * quality (60k positions of Qwen4-35B-A3B, the next token's NLL: keys in 4 bits +2.0-2.5 %, 8 and 8 within 1 %).
 * `room`: what the card's allowance leaves after the trunk, when the tier places the chain (q38cc_reserve_planned);
 * 0, the card's free memory now. Asked before the tier starts, the backend has no device to read: 4 for the plan,
 * decided later (read then, a free memory the tier had already filled took 8 on an 8 GB card). */
static int g_q38cc_kbits, g_q38cc_vbits;
static int g_q38cc_kv_short;   /* the decision found the card short of the experts beside the mirrors */
static void q38cc_kv_bits_at(Model *m, size_t room) {
    if (g_q38cc_kbits) return;
    const char *k = getenv("COLI_CUDA_KV_KBITS"), *v = getenv("COLI_CUDA_KV_VBITS");
    const int ke = k && (atoi(k) == 4 || atoi(k) == 8 || atoi(k) == 16) ? atoi(k) : 0;
    const int ve = v && (atoi(v) == 4 || atoi(v) == 8 || atoi(v) == 16) ? atoi(v) : 0;
    int b = 8;
    if (!ke || !ve) {
        const Cfg *c = &m->c;
        const int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
        int n_attn = 0;
        for (int i = 0; i <= c->layers; i++) n_attn += q38cc_attn_at(c, i);
        const size_t experts = (size_t)c->layers * (size_t)c->experts * q38cc_gguf_stride(m);
        const size_t mir = (size_t)n_attn * 2 * cc_kvq_bytes(c->kv_heads, ctx, c->head_dim, 8);
        size_t fr = room, tot = 0;
        if (!room && !coli_cuda_mem_info(0, &fr, &tot)) return;   /* no device yet: undecided, 4 for the plan */
        const int shrt = experts && fr < experts + mir + ((size_t)1 << 30);
        if (shrt) b = 4;
        g_q38cc_kv_short = shrt;
        fprintf(stderr, "[chain] qwen38: the K/V mirrors' bits: %d (the card %s the experts: %.2f GiB %s, %.2f GiB of experts, "
                        "%.2f GiB of mirrors in 8 bits at %d positions; COLI_CUDA_KV_KBITS and COLI_CUDA_KV_VBITS set them)\n",
                b, shrt ? "is short of" : "holds", fr / 1073741824.0, room ? "left by the trunk" : "free",
                experts / 1073741824.0, mir / 1073741824.0, ctx);
    }
    g_q38cc_kbits = ke ? ke : b; g_q38cc_vbits = ve ? ve : b;
}
static void q38cc_kv_bits(Model *m) { q38cc_kv_bits_at(m, 0); }
/* The K/V mirrors quantized (CcKvq: each head's row rotated by the Walsh-Hadamard matrix, then q4_0 or q8_0 blocks of 32),
 * the index keys a ring of the rows a step pools: 704 bytes a position and attention layer in 4 bits, 1216 in 8, against
 * 2688 in float16 with every index key, so a long conversation leaves the experts their room. The attention reads a
 * step's selected rows (CcKvq mode 1) or a prompt chunk's positions (mode 2) in float16, whatever the host's cache keeps.
 * One conversation (no places), head dim 256. COLI_CUDA_KV_Q4=0: the mirrors as the host's cache (q38cc_kvh). The
 * keys' bits, 0 off. */
static int q38cc_kvq_on(Model *m) {
    const Cfg *c = &m->c;
    const char *e = getenv("COLI_CUDA_KV_Q4");
    if ((e && *e == '0') || !cc_kvq_ready() || c->head_dim != 256 || c->kv_heads < 1 || g_q38_mux_slots > 1) return 0;
    q38cc_kv_bits(m);
    return g_q38cc_kbits ? g_q38cc_kbits : 4;   /* undecided (no device yet): the smaller plan */
}
/* the values' bits (q38cc_kv_bits) */
static int q38cc_kvq_vbits(void) { return g_q38cc_vbits ? g_q38cc_vbits : 4; }
/* a layer's K (v 0) or V (v 1) mirror at cap positions: kvq's bits (the keys'; the values' q38cc_kvq_vbits), float16 or floats */
static size_t q38cc_kv_mirror_bytes(int kvq, int kvh, const Cfg *c, size_t cap, int v) {
    return kvq ? cc_kvq_bytes(c->kv_heads, (int)cap, c->head_dim, v ? q38cc_kvq_vbits() : kvq) : (size_t)c->kv_heads * c->head_dim * cap * (kvh ? 2 : 4);
}
/* a 4-bit cache's ring of index-key rows: a chunk's rows, a block's before them and a verify's after, whole blocks */
static int q38cc_ikw_of(const Cfg *c, int rows) {
    const int R = c->idx_ratio > 0 ? c->idx_ratio : 1, w = (rows > 64 ? rows : 64) + 4 * R + 16;
    return (w + R - 1) / R * R;
}
/* a 4-bit cache's float16 scratch: a step's selected rows (8 rows' lists at most) and a prompt's positions up to cap */
static size_t q38cc_kvq_scratch(const Cfg *c, size_t cap) {
    const size_t row = (size_t)c->kv_heads * c->head_dim * 2 * 2;
    return row * (8 * (size_t)(q38cc_selrow(c) - 1) + cap);
}
/* a row's floats in the chain's buffers (q38cc_bufs), positions up to cap */
static size_t q38cc_row_floats(const Cfg *c, size_t cap) {
    size_t W = c->hc_width, H = c->hidden, QH = c->q_heads, D = c->head_dim, V = (size_t)c->dn_vheads * c->dn_vdim, E = c->experts;
    size_t SI = c->shared_inter, ipw = (size_t)(c->idx_qheads + 1) * c->idx_dim, Ep = (size_t)c->ngram_heads * c->ngram_head_dim;
    size_t kvo = (size_t)c->kv_heads * c->head_dim, nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    return 7 * W + c->hc_rank + 6 * H + 2 * (size_t)c->hc_count + 3 * QH * D + 2 * kvo + ipw + 2 * nb + (size_t)q38cc_selrow(c) +
           2 * (size_t)c->dn_conv_dim + 2 * V + 2 * (size_t)c->dn_vheads + 2 * E + 3 * SI + 2 * Ep /* emb, embd */ +
           (size_t)(c->rotary_dim > 0 ? c->rotary_dim : 2);
}
static int q38cc_max_snaps(Model *m, int head) {
    if (g_q38_mux_slots > 1) return 0;
    const char *df = getenv("COLI_DFLASH");
    if (df && *df) return Q38_SPEC_SNAPS;
    if (head) {
        const char *de = getenv("Q38_MTP_DRAFTS");
        int d = de && *de ? atoi(de) : (m->mtp_drafts > 0 ? m->mtp_drafts : 3);
        if (d <= 0) d = 3;
        return d < Q38_SPEC_SNAPS ? d : Q38_SPEC_SNAPS;
    }
    return 0;
}
/* The K/V mirrors' first capacity: COLI_CUDA_KV_START positions (65536 by default, 0 the whole context), the context's
 * when less. They grow as a conversation needs (q38cc_mirror: doubled, from the device's free memory and the expert
 * arena's end), so a long --ctx no longer takes the card from the experts before any conversation uses it: Qwen4
 * UD-Q4_K_XL on an RTX PRO 4000, --ctx 262144 asked 11.35 GiB for the mirrors at the start and left the experts 8.72 GB
 * (71-77 tok/s), 524288 asked 20.08 GiB and left 1.66 GB (53-64 tok/s), against 97-100 tok/s at 32768. Several
 * conversations' places (q38cc_conv) keep the whole context. */
static int g_q38cc_kv_start_fit;   /* what q38cc_kv_start_plan lowered the default to (0: 65536) */
static int q38cc_kv_start_of(int cap) {
    static int v = -2;
    if (v == -2) { const char *e = getenv("COLI_CUDA_KV_START"); v = e && *e ? atoi(e) : -1; }
    if (cap < 1) cap = 1;
    if (v == -1) {   /* unset: the default, or what the card's room lowered it to */
        const int d = g_q38cc_kv_fit_low > 0 ? g_q38cc_kv_fit_low : g_q38cc_kv_start_fit > 0 ? g_q38cc_kv_start_fit : 65536;
        if (d >= cap || g_q38_mux_slots > 1) return cap;
        return d;
    }
    if (v <= 0 || v >= cap || g_q38_mux_slots > 1) return cap;
    const int st = (v + 63) / 64 * 64;
    return st < cap ? st : cap;
}
static int q38cc_kv_start(const Model *m) { return q38cc_kv_start_of(m->kv_cap); }
static size_t q38cc_reserve_plan(Model *m, const Q38CCPlan *p) {
    Cfg *c = &m->c; int L = c->layers, n_attn = 0, head = p->head;
    for (int i = 0; i < L; i++) n_attn += c->is_attn[i] != 0;
    n_attn += head;   /* the head's K/V mirror */
    const int ctx = p->ctx;
    size_t F = 4, cap = (size_t)(ctx > 0 ? ctx : 1), kvo = (size_t)c->kv_heads * c->head_dim, idx = (size_t)c->idx_dim;
    size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1, b = 0;
    if (p->kvq) b += (size_t)n_attn * (q38cc_kv_mirror_bytes(p->kvq, 1, c, cap, 0) + q38cc_kv_mirror_bytes(p->kvq, 1, c, cap, 1) + (idx * (size_t)q38cc_ikw_of(c, p->rows) + idx * nb) * F) +
                     q38cc_kvq_scratch(c, cap);
    else b += (size_t)n_attn * (2 * kvo * cap * (p->kvh ? 2 : F) + (idx * cap + idx * nb) * F);
    b += (size_t)(L + head - n_attn) * ((size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim + (size_t)c->dn_conv_dim * (c->dn_convk - 1)) * F;
    if (L + head > n_attn && c->dn_kdim == 128 && c->dn_vdim == 128) {
        /* the prep's scratch of a chunk's rows on the tensor cores (cuda_chain.cu, cc_dntc_bytes): a 32-row chunk's T
         * and P images, their scales and scalars a value head, its k / q images a key head; at most 2048 rows */
        size_t nb = ((size_t)(p->rows < 2048 ? p->rows : 2048) + 31) / 32, nv = (size_t)c->dn_vheads, nk = (size_t)c->dn_kheads;
        b += nb * (nv * (2 * 32 * 32 * 2 * 2 + 4 + 32 * 16) + nk * 4 * 32 * 128 * 2) + 16;
    }
    size_t W = c->hc_width, H = c->hidden, E = c->experts;
    b += (size_t)p->rows * q38cc_row_floats(c, cap) * F + 2 * (size_t)c->vocab * F;
    /* a verify's copies of the DeltaNet state and rings (q38cc_spec_slots), the routed experts'
     * scratch for a prompt chunk (q38cc_dm_begin: their hidden rows, the sum, the routes), and a
     * segment's streams of a prompt run layer by layer: past the estimate, 2048-row chunks left
     * the chain short of the copies, and every verify went to the CPU (Qwen3.8-Flash-Next IQ2_XS,
     * RTX PRO 4000: 3.21 GiB kept, 3.34-3.51 used, decode 43.6 -> 20.4 tok/s) */
    {
        size_t R = (size_t)p->rows, K = (size_t)c->topk;
        int snaps = q38cc_max_snaps(m, head);
        b += (size_t)snaps * (L + head - n_attn) *
             ((size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim + (size_t)c->dn_conv_dim * (c->dn_convk - 1)) * F;
        if (E > 0) b += (cc_moe_hid_floats((int)R, (int)K, (int)H, c->inter, (int)E) + R * H + 2 * (size_t)L * R * K) * F;
        if (q38cc_layer_major()) b += (size_t)(p->lm > (int)R ? p->lm : (int)R) * W * F;
        if (q38cc_layer_major() && E > 0) {   /* a group of chunks' rows (q38cc_moe_group_rows): as many as dm_hid holds with 512 of down's outputs */
            size_t hc = c->hidden < 512 ? (size_t)c->hidden : 512, G = R * ((size_t)c->inter + H) / ((size_t)c->inter + hc);
            if (G > (size_t)p->lm) G = (size_t)p->lm;
            b += G * (2 * H + (size_t)c->hc_count + 2 * K) * F;
            /* and the backend's f16 copies of its rows and hidden rows (hcm_moe's scratch), for the group a long prompt
             * runs in the arena's loan (q38cc_lend) */
            size_t Gs = (size_t)p->lm < 4096 ? (size_t)p->lm : 4096;
            if (Gs < G) Gs = G;
            b += Gs * (H + K * (size_t)c->inter) * 2;
        }
    }
    for (int i = 0; i < L + head; i++) {   /* the matrices the trunk's table does not offer: the chain's own copies */
        Q38Weight *w[Q38CC_MATS]; const char *nm[Q38CC_MATS]; int n = q38cc_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) {
            int offered = 0;
            for (int j = 0; j < g_trunk_n && !offered; j++) offered = g_trunk[j].w == w[k] && !g_trunk[j].cpu_only;
            if (offered) continue;
            int gf = q38_cuda_gq_fmt(w[k]);
            const int ple16 = (!strcmp(nm[k], "plekey") || !strcmp(nm[k], "plevalue")) && w[k]->kind == Q38_WEIGHT_BF16;   /* q38cc_tb */
            b += gf ? (size_t)w[k]->rows * (((size_t)gq_row_bytes(gf - 100, w[k]->cols) + 3) / 4 * 4)
                    : (size_t)w[k]->rows * w[k]->cols * (ple16 ? 2 : 4);   /* a small BF16/F32 matrix goes up as f32 */
        }
        b += H * F;   /* the shared expert's gate row */
    }
    if (head) {   /* the head's own: fc_embedding, fc_hidden, the mixer's pair */
        Q38Weight *hw[] = {&m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
        for (size_t k = 0; k < sizeof hw / sizeof *hw; k++) {
            int offered = 0;
            for (int j = 0; j < g_trunk_n && !offered; j++) offered = g_trunk[j].w == hw[k] && !g_trunk[j].cpu_only;
            if (!offered) b += (size_t)hw[k]->rows * hw[k]->cols * 4;
        }
    }
    if (head && p->head_card) b += (size_t)c->experts * q38cc_head_card_stride(m);   /* the head's experts (q38cc_head_native) */
    /* a sixteenth more: the chain's buffers came to 3.92 GiB against 4.31 estimated (Qwen3.8 IQ2_XS, 65536 positions) */
    return b + b / 16 + p->stage;
}
/* the plan the engine runs with: what the environment sets, else the defaults or what q38cc_reserve_fit lowered them to */
static Q38CCPlan q38cc_plan_now(Model *m) {
    const Cfg *c = &m->c; Q38CCPlan p;
    p.rows = q38cc_rows_for_card(0); p.lm = q38cc_lm_rows();
    if (!g_q38cc_rows_plan) g_q38cc_rows_plan = p.rows;   /* the rows the reserve is sized for: the prompts' */
    p.head = q38cc_mtp_planned(m); p.head_card = p.head && q38cc_head_card_on(m);
    p.stage = q38cc_prompt_stage_bytes(m); p.kvh = q38cc_kvh(); p.kvq = q38cc_kvq_on(m);
    p.ctx = q38cc_kv_start_of(m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx());   /* the mirrors' first capacity */
    if (c->max_positions > 0 && p.ctx > c->max_positions) p.ctx = c->max_positions;
    return p;
}
static size_t q38cc_reserve_bytes(Model *m) { const Q38CCPlan p = q38cc_plan_now(m); return q38cc_reserve_plan(m, &p); }
static size_t q38_state_later(Model *m);   /* qwen38.c: the KV and state a serve allocates once it runs */
/* The mirrors' first capacity on a card that does not hold every expert: halved from 65536 down to 8192 while the
 * card's allowance, less the trunk and the chain's reserve, is short of the experts. The mirrors take 2.2 GiB at
 * 65536 positions and 0.3 at 8192, and they grow as a conversation needs (q38cc_mirror), so what a short chat does
 * not use goes to the experts: Qwen4-35B-A3B IQ3_XXS on 7.4 GiB of free VRAM, --ctx 131072, 0.28 GB of experts
 * (249 of 10240, 40 % of the routes on the card, 33-37 tok/s) -> 2.4 GB (76 %, 44-56 tok/s). `room`: what the
 * card's allowance has left after the trunk's matrices, when the chain's turn comes (qt_trunk_offer_plan); the
 * chain's reserve for it, 0 as it was offered. COLI_CUDA_KV_START sets the capacity by hand. */
static size_t q38cc_reserve_planned(size_t room) {
    Model *m = g_q38cc_fit_model;
    const char *e = getenv("COLI_CUDA_KV_START");
    g_q38cc_kv_start_fit = 0;
    if (m && g_q38_mux_slots <= 1 && room) q38cc_kv_bits_at(m, room);   /* the mirrors' bits from the room the trunk leaves */
    /* a card whose room is short of the experts beside the chain: a chunk's rows at most Q38_ROWS_SHORT (the card's size
     * picks them, and a 24 GB card with 8 GB free took 2048: 1.1 GiB more of the chain's for good, the experts' arena
     * 1.95 GB. Qwen4-35B-A3B IQ3_XXS there, 2048 / 1024 / 512 rows: decode 66.5 / 75.2 / 78.4 tok/s, an 88k-token prompt
     * 30.4 / 28.8 / 31.8 s, decode after it 39.1 / 39.1 / 45.2). COLI_CUDA_CHAIN_ROWS sets the rows by hand;
     * Q38_ROWS_SHORT=0: the card's size alone */
    g_q38cc_rows_short = 0;
    if (m && room && g_q38_mux_slots <= 1) {
        static int cap = -1;
        if (cap < 0) { const char *e2 = getenv("Q38_ROWS_SHORT"); cap = e2 && *e2 ? atoi(e2) : Q38CC_ROWS_SHORT; if (cap < 0) cap = 0; }
        const size_t ex = (size_t)m->c.layers * (size_t)m->c.experts * q38cc_gguf_stride(m);
        if (cap && ex && room < ex + q38cc_reserve_bytes(m)) {
            g_q38cc_rows_short = cap;
            fprintf(stderr, "[chain] qwen38: the card is short of the experts (%.2f GiB of them, %.2f GiB left by the trunk): a prompt "
                            "chunk's rows at most %d, the room the experts' (Q38_ROWS_SHORT sets it, 0 off)\n", ex / 1073741824.0,
                    room / 1073741824.0, cap);
        }
    }
    if (!m || (e && *e) || g_q38_mux_slots > 1) return 0;
    const size_t experts = (size_t)m->c.layers * (size_t)m->c.experts * q38cc_gguf_stride(m);
    if (!experts) return 0;
    const int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    /* The mirrors grow past their start by taking the experts' arena back, which the chain does only beside a host pool
     * (q38cc_promote_init); without one a growth has the card's free memory alone, and a refused growth leaves the
     * chain off for good (12 GB of free RAM, a 12564-token prompt past mirrors of 8192 positions: 319 s, and 9 tok/s
     * after it). So where RAM will leave no pool (q38cc_pool_init's sum at its lower floor, a GiB to spare) they start
     * as before. */
    {   const double GiB = 1073741824.0, avail = compat_mem_available_gb() * 1e9;
        if (avail - 2.0 * GiB - (double)q38_state_later(m) < 1.0 * GiB) return 0;
    }
    int st = 65536;
    size_t rb = 0;
    for (;;) {
        g_q38cc_kv_start_fit = st;
        rb = q38cc_reserve_bytes(m);
        if (st >= ctx) break;                            /* the whole context: nothing to lower */
        if (room >= rb && room - rb >= experts) break;   /* every expert fits beside it */
        if (st <= 8192) break;
        st /= 2;
    }
    if (st >= 65536 || st >= ctx) { g_q38cc_kv_start_fit = 0; return 0; }
    fprintf(stderr, "[chain] qwen38: the K/V mirrors start at %d positions, not 65536: the card is short of the experts (%.2f GiB of them, "
                    "%.2f GiB left by the trunk), and the mirrors grow as a conversation needs; %.2f GiB for the chain "
                    "(COLI_CUDA_KV_START sets it)\n", st, experts / 1073741824.0, room / 1073741824.0, rb / 1073741824.0);
    return rb;
}
/* The plan lowered a step at a time until its reserve fits `room`, from `base` (step 0); what is given up, the least
 * costly first, as measured on Qwen4-35B-A3B UD-Q4_K_M and an RTX 3070 (a 12728-token prompt, decode of 600 tokens):
 *   a chunk's rows, halved down to 256 (0.65 MiB of the card a row; the prompt 9.2 -> 13.2 s from 1024 to 256);
 *   then a layer-major segment, halved down to a chunk's rows (its streams: 32 KiB a row);
 *   then the MTP head off the card (0.4 GiB). Unset, Q38_MTP then leaves the drafts off (qwen38.c: the head's experts
 *     did not reach the card), which is decode as with Q38_MTP=0: 42.2 / 39.0 / 40.0 tok/s against 44.9 / 42.2 / 45.2
 *     with the drafts there, 7-12 % (measured with Q38_MTP=0 at 512 rows; no card and context here came to this step).
 *     The head off, the rows and the segment start again from `base`: the largest that fit without it, not 256 of each.
 * The prompt staging (512 MiB) is not a step: at 256 MiB the same prompt took 83.7 s against 15.6. `keep` are the
 * Q38CC_KEEP_* the user set, which no step touches. The bytes of the plan in *out, its step in *step; 0: none fits. */
enum { Q38CC_KEEP_ROWS = 1, Q38CC_KEEP_LM = 2, Q38CC_KEEP_HEAD = 4, Q38CC_KEEP_STAGE = 8, Q38CC_KEEP_KV = 16 };
static size_t q38cc_plan_fit(Model *m, const Q38CCPlan *base, int keep, size_t room, Q38CCPlan *out, int *step) {
    int k = 0;
    for (int nohead = 0; nohead <= 1; nohead++) {
        if (nohead && (!base->head || (keep & Q38CC_KEEP_HEAD))) break;
        Q38CCPlan p = *base;
        if (nohead) p.head = p.head_card = 0;
        for (;; k++) {
            const size_t rb = q38cc_reserve_plan(m, &p);
            if (rb <= room) { *out = p; if (step) *step = k; return rb; }
            if (!(keep & Q38CC_KEEP_ROWS) && p.rows > 256) p.rows = p.rows / 2 < 256 ? 256 : p.rows / 2;
            else if (!(keep & Q38CC_KEEP_LM) && p.lm > p.rows) p.lm = p.lm / 2 > p.rows ? p.lm / 2 : p.rows;
            else { k++; break; }
        }
    }
    /* Past those the chain was not placed at all, and a card with no chain runs every step on the per-matrix path:
     * Qwen4-35B-A3B IQ3_XXS with 3.0 GB free on the card (1.63 GiB asked, 0.87 left by the trunk), 4.0-4.5 tok/s
     * and a 12564-token prompt in 783 s, against 29-34 tok/s with 3.8 GB free, where it was. So, last: the prompt
     * staging halved down to 128 MiB (a prompt's pooled experts go up in more pieces), then the mirrors' first
     * capacity halved down to 2048 positions (they grow as a conversation needs). */
    {
        Q38CCPlan p = *base;
        if (base->head && !(keep & Q38CC_KEEP_HEAD)) p.head = p.head_card = 0;
        if (!(keep & Q38CC_KEEP_ROWS) && p.rows > 256) p.rows = 256;
        if (!(keep & Q38CC_KEEP_LM) && p.lm > p.rows) p.lm = p.rows;
        for (;; k++) {
            const size_t rb = q38cc_reserve_plan(m, &p);
            if (rb <= room) { *out = p; if (step) *step = k; return rb; }
            if (!(keep & Q38CC_KEEP_STAGE) && p.stage > ((size_t)128 << 20)) p.stage /= 2;
            else if (!(keep & Q38CC_KEEP_KV) && p.ctx > 2048) p.ctx = p.ctx / 2 < 2048 ? 2048 : p.ctx / 2;
            else break;
        }
    }
    return 0;
}
/* the placer's question (qt_trunk_offer_fit) where the room the trunk leaves is short of the reserve: the plan that
 * fits it, kept for the run, and the line that says what was given up and how to fix that plan from the environment.
 * room 0 is the placer taking the question back (the fitted size was not placed): what was lowered is the default again.
 * g_q38cc_fit_model: qwen38_core.h, beside the offer. */
static size_t q38cc_reserve_fit(size_t room) {
    Model *m = g_q38cc_fit_model;
    if (!m) return 0;
    const char *er = getenv("COLI_CUDA_CHAIN_ROWS"), *el = getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS");
    const char *em = getenv("Q38_MTP"), *ek = getenv("Q38_MTP_CHAIN");
    const char *es = getenv("COLI_CUDA_KV_START");
    const int keep = (er && *er ? Q38CC_KEEP_ROWS : 0) | (el && atoi(el) > 0 ? Q38CC_KEEP_LM : 0) |
                     ((em && *em == '1') || (ek && *ek == '1') ? Q38CC_KEEP_HEAD : 0) |
                     (q38cc_stage_mb_env() ? Q38CC_KEEP_STAGE : 0) | ((es && *es) || g_q38_mux_slots > 1 ? Q38CC_KEEP_KV : 0);
    g_q38cc_rows_fit = g_q38cc_lm_fit = g_q38cc_mtp_fit_off = 0;
    g_q38cc_stage_fit = 0; g_q38cc_kv_fit_low = 0;
    const Q38CCPlan base = q38cc_plan_now(m);
    Q38CCPlan p; int step = 0;
    const size_t asked = q38cc_reserve_plan(m, &base), rb = q38cc_plan_fit(m, &base, keep, room, &p, &step);
    if (!rb) return 0;
    if (!(keep & Q38CC_KEEP_ROWS) && p.rows != base.rows) g_q38cc_rows_fit = p.rows;
    if (!(keep & Q38CC_KEEP_LM) && p.lm != base.lm) g_q38cc_lm_fit = p.lm;
    g_q38cc_mtp_fit_off = base.head && !p.head;
    char low[160] = "";
    if (p.stage < base.stage || p.ctx < base.ctx)
        snprintf(low, sizeof low, "; the prompt staging %.0f MiB (%.0f), the K/V mirrors' start %d positions (%d)",
                 p.stage / 1048576.0, base.stage / 1048576.0, p.ctx, base.ctx);
    if (p.stage < base.stage) g_q38cc_stage_fit = p.stage;
    if (p.ctx < base.ctx) g_q38cc_kv_fit_low = p.ctx;
    char seg[64] = "", segenv[64] = "";   /* COLI_CUDA_CHAIN_LAYERWISE=0: no segment, in the reserve or in the line */
    if (q38cc_layer_major()) {
        snprintf(seg, sizeof seg, ", %d a layer-major segment (%d)", p.lm, base.lm);
        snprintf(segenv, sizeof segenv, " " COLI_GPU_SW "_CHAIN_LAYERWISE_ROWS=%d", p.lm);
    }
    fprintf(stderr, "[chain] qwen38: %.2f GiB asked, %.2f GiB left by the trunk: %d rows a prompt chunk (%d)%s%s%s, "
                    "%.2f GiB -- the same from the environment: " COLI_GPU_SW "_CHAIN_ROWS=%d%s%s\n",
            asked / 1073741824.0, room / 1073741824.0, p.rows, base.rows, seg, base.head && !p.head ? ", the MTP head off the card" : "",
            low, rb / 1073741824.0, p.rows, segenv, base.head && !p.head ? " Q38_MTP_CHAIN=0" : "");
    return rb;
}
static void q38cc_free_own(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers;
    for (int i = 0; i < L + (ch->mtp_on ? 1 : 0); i++) {
        Q38Weight *w[Q38CC_MATS]; const char *nm[Q38CC_MATS]; int n = q38cc_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) if (w[k]->cc) { coli_cuda_tensor_free((ColiCudaTensor *)w[k]->cc); w[k]->cc = NULL; }
        if (ch->t_sg && ch->t_sg[i]) { coli_cuda_tensor_free(ch->t_sg[i]); ch->t_sg[i] = NULL; }
        if (ch->t_dn_ba && ch->t_dn_ba[i]) { coli_cuda_tensor_free(ch->t_dn_ba[i]); ch->t_dn_ba[i] = NULL; }
    }
    Q38Weight *tail[] = {&m->final_gr.down, &m->final_gr.up, &m->lm_head, &m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
    for (size_t k = 0; k < sizeof tail / sizeof *tail; k++) if (tail[k]->cc) { coli_cuda_tensor_free((ColiCudaTensor *)tail[k]->cc); tail[k]->cc = NULL; }
    CcBuf ***arrs[] = {&ch->rec, &ch->ring, &ch->kc, &ch->vc, &ch->ik, &ch->pk};
    for (size_t a = 0; a < sizeof arrs / sizeof *arrs; a++) if (*arrs[a]) for (int i = 0; i <= L; i++) { cc_free((*arrs[a])[i]); (*arrs[a])[i] = NULL; }
    for (int sl = 0; sl < Q38_SPEC_SNAPS; sl++) {
        if (ch->rec_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->rec_snap[sl][i]); ch->rec_snap[sl][i] = NULL; }
        if (ch->ring_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->ring_snap[sl][i]); ch->ring_snap[sl][i] = NULL; }
    }
    cc_free(ch->ple_ring); ch->ple_ring = NULL;
    cc_free(ch->prm); ch->prm = NULL;
    CcBuf **kq[] = {&ch->kq_sel, &ch->kq_rk, &ch->kq_rv, &ch->kq_uk, &ch->kq_uv, &ch->kq_misc};
    for (size_t a = 0; a < sizeof kq / sizeof *kq; a++) { cc_free(*kq[a]); *kq[a] = NULL; }
    ch->kq_layer = ch->kc_layer = -1;
}

/* The parameters the kernels read (norm weights, the DeltaNet constants, the PLE's), in
 * one buffer; the attention layers' order (n_attn). */
static int q38cc_arena(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, W = c->hc_width;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, CK = c->dn_convk;
    int ple = c->ple_layer >= 0 && c->ple_layer < L;
    size_t n = 0;
    ch->n_attn = 0;
    for (int i = 0; i < L; i++) {
        ch->o_an[i] = n; n += W; ch->o_mn[i] = n; n += W;
        if (c->is_attn[i]) {
            ch->attn_ord[i] = ch->n_attn++;
            ch->o_qn[i] = n; n += c->head_dim; ch->o_kn[i] = n; n += c->head_dim;
            ch->o_iqn[i] = n; n += c->idx_dim; ch->o_ikn[i] = n; n += c->idx_dim;
        } else {
            ch->o_conv[i] = n; n += (size_t)CD * CK;
            ch->o_dn[i] = n; n += 2 * (size_t)VH + c->dn_vdim;
        }
    }
    ch->o_fn = n; n += W;
    if (ple) { ch->o_ple = n; n += 3 * (size_t)W; ch->o_pconv = n; n += (size_t)W * c->ple_convk; }
    if (ch->mtp_on) {   /* the head's layer, the last attention ordinal, and the head's norms */
        int i = L;
        ch->o_an[i] = n; n += W; ch->o_mn[i] = n; n += W;
        ch->attn_ord[i] = ch->n_attn++;
        ch->o_qn[i] = n; n += c->head_dim; ch->o_kn[i] = n; n += c->head_dim;
        ch->o_iqn[i] = n; n += c->idx_dim; ch->o_ikn[i] = n; n += c->idx_dim;
        ch->o_mtp_emb = n; n += c->hidden; ch->o_mtp_hid = n; n += W; ch->o_mtp_mix = n; n += W;
    }
    float *a = calloc(n, sizeof(float));
    if (!a) return 0;
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i];
        memcpy(a + ch->o_an[i], l->attn_gr.norm, W * sizeof(float));
        memcpy(a + ch->o_mn[i], l->mlp_gr.norm, W * sizeof(float));
        if (c->is_attn[i]) {
            memcpy(a + ch->o_qn[i], l->qn, c->head_dim * sizeof(float)); memcpy(a + ch->o_kn[i], l->kn, c->head_dim * sizeof(float));
            memcpy(a + ch->o_iqn[i], l->idx_qn, c->idx_dim * sizeof(float)); memcpy(a + ch->o_ikn[i], l->idx_kn, c->idx_dim * sizeof(float));
        } else {
            memcpy(a + ch->o_conv[i], l->dn_conv, (size_t)CD * CK * sizeof(float));
            memcpy(a + ch->o_dn[i], l->dn_alog, VH * sizeof(float));
            memcpy(a + ch->o_dn[i] + VH, l->dn_dtbias, VH * sizeof(float));
            memcpy(a + ch->o_dn[i] + 2 * VH, l->dn_norm, c->dn_vdim * sizeof(float));
        }
    }
    memcpy(a + ch->o_fn, m->final_gr.norm, W * sizeof(float));
    if (ch->mtp_on) {
        Layer *l = &m->L[L];
        memcpy(a + ch->o_an[L], l->attn_gr.norm, W * sizeof(float)); memcpy(a + ch->o_mn[L], l->mlp_gr.norm, W * sizeof(float));
        memcpy(a + ch->o_qn[L], l->qn, c->head_dim * sizeof(float)); memcpy(a + ch->o_kn[L], l->kn, c->head_dim * sizeof(float));
        memcpy(a + ch->o_iqn[L], l->idx_qn, c->idx_dim * sizeof(float)); memcpy(a + ch->o_ikn[L], l->idx_kn, c->idx_dim * sizeof(float));
        memcpy(a + ch->o_mtp_emb, m->mtp_norm_emb, (size_t)c->hidden * sizeof(float));
        memcpy(a + ch->o_mtp_hid, m->mtp_norm_hid, W * sizeof(float));
        memcpy(a + ch->o_mtp_mix, m->mtp_mixer.norm, W * sizeof(float));
    }
    if (ple) {
        Layer *pl = &m->L[c->ple_layer];
        memcpy(a + ch->o_ple, pl->ple_norm_key, W * sizeof(float));
        memcpy(a + ch->o_ple + W, pl->ple_norm_query, W * sizeof(float));
        memcpy(a + ch->o_ple + 2 * (size_t)W, pl->ple_norm_conv, W * sizeof(float));
        memcpy(a + ch->o_pconv, pl->ple_conv, (size_t)W * c->ple_convk * sizeof(float));
    }
    ch->prm = cc_buf(n * sizeof(float), CC_DEV);
    int ok = ch->prm && cc_begin() && cc_write(ch->prm, 0, a, n * sizeof(float)) && cc_submit(1);
    free(a);
    if (!ok) { cc_free(ch->prm); ch->prm = NULL; return 0; }
    ch->prm_floats = n;
    return 1;
}

static ColiCudaTensor *q38cc_tb(Q38CChain *ch, Q38Weight *w);
/* The chain on the device, at startup after the tier placed the trunk and the CPU
 * quantized its int8 rows: every layer's matrices on one device (the tier's or the
 * chain's own), the gate rows, the state, the parameters. NULL = the chain cannot run
 * (the message says why). */
/* The 4-bit mirrors in pages (CcKvPg), decided once the chain has its device and its head: where the card is short of
 * the experts (q38cc_kv_bits_at), the whole context's mirrors stay in the host's page-locked memory and the card keeps a
 * pool of COLI_CUDA_KV_RESIDENT positions (16384) a layer, the pages a step's selections read. The QSA reads at most a
 * budget's positions a row, so the pool holds what a conversation reads again and again; a page it lacks is read from
 * the host over the bus. The mirrors then no longer grow into the experts' arena: on an 8 GB card an 87875-token prompt
 * took the arena's end for mirrors of 131072 positions and decoded 33-34 tok/s after it against 78-82 before. Off where
 * RAM would leave too little (q38_state_later and 2 GiB beside the host's mirrors), where the whole context fits the
 * pool, or COLI_CUDA_KV_PAGES=0; =1 on wherever the backend has the op. */
static int q38cc_kpg_decide(Q38CChain *ch, Model *m) {
    const Cfg *c = &m->c;
    const char *e = getenv("COLI_CUDA_KV_PAGES"), *r = getenv("COLI_CUDA_KV_RESIDENT");
    /* the context's positions: the host's K/V is sized at the first request, after the chain starts */
    const int cap = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    if (!ch->kvq || g_q38_mux_slots > 1 || (e && *e == '0') || !cc_kvqp_ready() || cap < 1) return 0;
    /* pages of one indexer block (idx_ratio positions), as the reference engine's KV streaming: a step's selection is
     * blocks of idx_ratio positions scattered over the context, and pages of 16 brought twelve positions the step did not
     * read with each four it did. Qwen4-35B-A3B on an 8 GB card after an 87875-token prompt, a layer a decode step from
     * the host's: 81 pages of 16 (1300 positions) -> 94 of 4 (376). A pool of 32768 positions (theirs) took 99 MiB more
     * from the experts and decoded slower; COLI_CUDA_KV_PAGE sets the page's positions */
    const char *pe = getenv("COLI_CUDA_KV_PAGE");
    int pg = pe && *pe ? atoi(pe) : c->idx_ratio;
    if (pg < 1 || pg > 64) pg = 16;
    const int force = e && *e && *e != '0';
    int res = r && *r ? atoi(r) : 16384;
    if (res < 2048) res = 2048;
    res = (res + pg - 1) / pg * pg;
    if (cap <= res || (!force && !g_q38cc_kv_short)) return 0;
    int n_attn = 0;
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) n_attn += q38cc_attn_at(c, i);
    const size_t host = (size_t)n_attn * (q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)cap, 0) +
                                          q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)cap, 1));
    const double GiB = 1073741824.0, avail = compat_mem_available_gb() * 1e9;
    if (!force && avail - 2.0 * GiB - (double)q38_state_later(m) - (double)host < 1.0 * GiB) {
        fprintf(stderr, "[chain] qwen38: the K/V mirrors stay whole on the card: %.2f GiB of host memory for them in pages "
                        "would leave the RAM short (%.1f GB available)\n", host / GiB, avail / 1e9);
        return 0;
    }
    ch->kpg_g = (CcKvPg){pg, res / pg, (cap + pg - 1) / pg}; ch->kpg_cap = cap;
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) {
        if (!q38cc_attn_at(c, i)) continue;
        if (!(ch->hkc[i] = cc_buf(q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)cap, 0), CC_DOWN)) ||
            !(ch->hvc[i] = cc_buf(q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)cap, 1), CC_DOWN)) ||
            !(ch->kpt[i] = cc_buf(cc_kvpg_ints(&ch->kpg_g) * 4, CC_DEV))) {
            for (int j = 0; j <= i; j++) { cc_free(ch->hkc[j]); cc_free(ch->hvc[j]); cc_free(ch->kpt[j]); ch->hkc[j] = ch->hvc[j] = ch->kpt[j] = NULL; }
            fprintf(stderr, "[chain] qwen38: page-locked host memory for the K/V mirrors in pages refused (%.2f GiB); "
                            "they stay whole on the card\n", host / GiB);
            return 0;
        }
        ch->kpg_dirty[i] = 1;
    }
    fprintf(stderr, "[chain] qwen38: the K/V mirrors in pages: the whole context's (%d positions, %.2f GiB) in host memory, "
                    "the card a pool of %d positions a layer in pages of %d (%.0f MiB in all) for what the steps read "
                    "(COLI_CUDA_KV_RESIDENT sets it, COLI_CUDA_KV_PAGE the page, COLI_CUDA_KV_PAGES=0 keeps them whole on the card)\n",
            cap, host / GiB, res, pg, (double)n_attn * (q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)res, 0) +
                                                          q38cc_kv_mirror_bytes(ch->kvq, 1, c, (size_t)res, 1)) / 1048576.0);
    return 1;
}
/* the positions of a layer's mirrors on the card at capacity cap: the pool's when in pages */
static size_t q38cc_kv_dcap(const Q38CChain *ch, size_t cap) {
    return ch->kpg ? (size_t)ch->kpg_g.slots * ch->kpg_g.pg : cap;
}
static Q38CChain *q38cc_setup(Model *m, int mux_slots) {
    Cfg *c = &m->c; int L = c->layers;
    if (m->cchain) return ((Q38CChain *)m->cchain)->ok ? (Q38CChain *)m->cchain : NULL;
    if (!cc_available()) { fprintf(stderr, "[chain] qwen38: the " COLI_GPU_BACKEND " has no chain (an older DLL); the per-matrix path\n"); return NULL; }
    if (!qt_ready()) { fprintf(stderr, "[chain] qwen38: no " COLI_GPU_W " expert tier; the chain stays off\n"); return NULL; }
    /* several conversations: each its place on the card (q38cc_conv_*), unless the MTP head drafts, which follows one */
    if (mux_slots > 1 && q38cc_mtp_planned(m)) {
        fprintf(stderr, "[chain] qwen38: KV_SLOTS > 1 with the MTP head (it drafts for one conversation): the conversations' state on the host, the chain stays off\n");
        return NULL;
    }
    if (m->range_begin != 0 || m->range_end != L || !m->lm_head.rows || !q38cc_geometry_ok(c)) {
        fprintf(stderr, "[chain] qwen38: a model or geometry its kernels do not take; the per-matrix path\n");
        return NULL;
    }
    Q38CChain *ch = (Q38CChain *)calloc(1, sizeof *ch);
    if (!ch) return NULL;
    m->cchain = ch;
    ch->dev = -1;
#define Q38CC_ARR(f, t) if (!(ch->f = (t *)calloc((size_t)L + 1, sizeof(t)))) return NULL;   /* the head's layer at L */
    Q38CC_ARR(o_an, size_t); Q38CC_ARR(o_mn, size_t); Q38CC_ARR(o_qn, size_t); Q38CC_ARR(o_kn, size_t);
    Q38CC_ARR(o_iqn, size_t); Q38CC_ARR(o_ikn, size_t); Q38CC_ARR(o_conv, size_t); Q38CC_ARR(o_dn, size_t);
    Q38CC_ARR(t_sg, ColiCudaTensor *); Q38CC_ARR(t_dn_ba, ColiCudaTensor *); Q38CC_ARR(rec, CcBuf *); Q38CC_ARR(ring, CcBuf *); Q38CC_ARR(rec_snap[0], CcBuf *);
    Q38CC_ARR(ring_snap[0], CcBuf *); Q38CC_ARR(kc, CcBuf *); Q38CC_ARR(vc, CcBuf *); Q38CC_ARR(ik, CcBuf *); Q38CC_ARR(pk, CcBuf *);
    Q38CC_ARR(hkc, CcBuf *); Q38CC_ARR(hvc, CcBuf *); Q38CC_ARR(kpt, CcBuf *); Q38CC_ARR(kpg_dirty, int); Q38CC_ARR(kh_keep, int); Q38CC_ARR(kh_was, int); Q38CC_ARR(hkv_lo, int); Q38CC_ARR(hkv_hi, int);
    Q38CC_ARR(kv_valid, int); Q38CC_ARR(pk_valid, int); Q38CC_ARR(attn_ord, int);
#undef Q38CC_ARR
    const int want_snap0 = mux_slots <= 1 && q38cc_max_snaps(m, q38cc_mtp_planned(m)) > 0;
    ch->snap_slots = want_snap0 ? 1 : 0;
    /* the device: the card the tier placed the trunk on (the first placed matrix names it) */
    for (int i = 0; i < L && ch->dev < 0; i++) {
        Q38Weight *w[Q38CC_MATS]; const char *nm[Q38CC_MATS]; int n = q38cc_mats(m, i, w, nm);
        for (int k = 0; k < n && ch->dev < 0; k++) if (w[k]->gpu) { int d = -1; if (qt_dense_tensor(w[k]->gpu - 1, &d)) ch->dev = d; }
    }
    if (ch->dev < 0 && m->lm_head.gpu) { int d = -1; if (qt_dense_tensor(m->lm_head.gpu - 1, &d)) ch->dev = d; }
    if (ch->dev < 0) { fprintf(stderr, "[chain] qwen38: the tier placed no trunk matrix (Q38_TRUNK_GPU); the chain stays off\n"); return NULL; }
    if (!cc_init(ch->dev)) { fprintf(stderr, "[chain] qwen38: the chain's context on device %d did not come up\n", ch->dev); return NULL; }
    ch->kvh = q38cc_kvh();
    if (q38_kv16() && !ch->kvh && !cc_kv16_ready()) {
        fprintf(stderr, "[chain] qwen38: the " COLI_GPU_BACKEND " neither holds a float16 cache nor rounds to one (Q38_KV=f16); the chain stays off\n");
        return NULL;
    }
    ch->kvq = q38cc_kvq_on(m); ch->kq_layer = ch->kc_layer = -1; ch->pa_layer = -1; ch->pa_mlayer = -1;
    if (ch->kvq)
        fprintf(stderr, "[chain] qwen38: the K/V mirrors quantized (each head's row Walsh-Hadamard rotated, blocks of 32; the keys "
                        "in %d bits, the values in %d), the index keys pooled (COLI_CUDA_KV_Q4=0: float16)\n", ch->kvq, q38cc_kvq_vbits());
    size_t own = 0, tier = 0;
    for (int i = 0; i < L; i++) {
        Q38Weight *w[Q38CC_MATS]; const char *nm[Q38CC_MATS]; int n = q38cc_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) {
            const int ple = !strcmp(nm[k], "plekey") || !strcmp(nm[k], "plevalue");   /* as BF16 rows (q38cc_tb) */
            if (!(ple ? q38cc_tb(ch, w[k]) : q38cc_t(ch, w[k]))) {
                fprintf(stderr, "[chain] qwen38: %s of layer %d did not reach device %d; the chain stays off\n", nm[k], i, ch->dev);
                q38cc_free_own(ch, m);
                return NULL;
            }
            if (!w[k]->cc) tier += (size_t)w[k]->rows * w[k]->cols;
            else own += (size_t)w[k]->rows * w[k]->cols * (w[k]->q8 ? 1 : 4);
        }
        if (!(ch->t_sg[i] = q38cc_f32_rows(ch->dev, m->L[i].sh_gate, c->hidden, 1))) {
            fprintf(stderr, "[chain] qwen38: the shared expert's gate row of layer %d did not reach the device; the chain stays off\n", i);
            q38cc_free_own(ch, m);
            return NULL;
        }
        own += (size_t)c->hidden * 4;
        if (!c->is_attn[i]) {
            size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
            if (!(ch->rec[i] = cc_buf(nr * 4, CC_DEV)) || !(ch->ring[i] = cc_buf(nc * 4, CC_DEV)) ||
                (want_snap0 && (!(ch->rec_snap[0][i] = cc_buf(nr * 4, CC_DEV)) || !(ch->ring_snap[0][i] = cc_buf(nc * 4, CC_DEV))))) {
                fprintf(stderr, "[chain] qwen38: device memory for layer %d's DeltaNet state refused; the chain stays off\n", i);
                q38cc_free_own(ch, m);
                return NULL;
            }
            Layer *dl = &m->L[i];
            if (!dl->dn_b.q8 && !dl->dn_a.q8 && !q38_cuda_gq_fmt(&dl->dn_b) && !q38_cuda_gq_fmt(&dl->dn_a) &&
                dl->dn_b.data && dl->dn_a.data && dl->dn_b.rows == c->dn_vheads && dl->dn_a.rows == c->dn_vheads &&
                dl->dn_b.cols == c->hidden && dl->dn_a.cols == c->hidden &&
                (dl->dn_b.kind == Q38_WEIGHT_F32 || dl->dn_b.kind == Q38_WEIGHT_BF16) &&
                (dl->dn_a.kind == Q38_WEIGHT_F32 || dl->dn_a.kind == Q38_WEIGHT_BF16)) {
                size_t vh_n = (size_t)c->dn_vheads * c->hidden;
                float *ba = (float *)malloc(2 * vh_n * sizeof(float));
                if (ba) {
                    if (dl->dn_b.kind == Q38_WEIGHT_F32) memcpy(ba, dl->dn_b.data, vh_n * sizeof(float));
                    else { const uint16_t *s = (const uint16_t *)dl->dn_b.data; for (size_t q = 0; q < vh_n; q++) ba[q] = bf16_to_f32(s[q]); }
                    if (dl->dn_a.kind == Q38_WEIGHT_F32) memcpy(ba + vh_n, dl->dn_a.data, vh_n * sizeof(float));
                    else { const uint16_t *s = (const uint16_t *)dl->dn_a.data; for (size_t q = 0; q < vh_n; q++) ba[vh_n + q] = bf16_to_f32(s[q]); }
                    ch->t_dn_ba[i] = q38cc_f32_rows(ch->dev, ba, c->hidden, 2 * c->dn_vheads);
                    free(ba);
                }
            }
        }
        if (i == c->ple_layer) {
            if (!(ch->ple_ring = cc_buf(2 * q38cc_ple_cells(c) * 4, CC_DEV))) { q38cc_free_own(ch, m); return NULL; }
            ch->ple_nslots = 2; ch->ple_slot[0] = 0; ch->ple_slot[1] = 1;
        }
    }
    Q38Weight *tail[] = {&m->final_gr.down, &m->final_gr.up, &m->lm_head};
    static const char *tnm[] = {"the final mixer's down", "the final mixer's up", "lm_head"};
    for (int k = 0; k < 3; k++) if (!q38cc_t(ch, tail[k])) {
        fprintf(stderr, "[chain] qwen38: %s did not reach device %d; the chain stays off\n", tnm[k], ch->dev);
        q38cc_free_own(ch, m);
        return NULL;
    }
    if (q38cc_mtp_planned(m)) {   /* the head's layer: its matrices, its shared gate row, the head's own */
        Q38Weight *w[Q38CC_MATS]; const char *nm[Q38CC_MATS]; int n = q38cc_mats(m, L, w, nm), ok = 1;
        for (int k = 0; k < n && ok; k++) ok = q38cc_t(ch, w[k]) != NULL;
        Q38Weight *hw[] = {&m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
        for (size_t k = 0; k < sizeof hw / sizeof *hw && ok; k++) ok = q38cc_t(ch, hw[k]) != NULL;
        ok = ok && (ch->t_sg[L] = q38cc_f32_rows(ch->dev, m->L[L].sh_gate, c->hidden, 1)) != NULL;
        ch->mtp_on = ok;
        if (!ok) fprintf(stderr, "[chain] qwen38: the MTP head's matrices did not reach device %d; the head runs on the CPU\n", ch->dev);
        else fprintf(stderr, "[chain] qwen38: the MTP head's layer on device %d too (its routed experts the host's step; "
                             "Q38_MTP_CHAIN=0: the head on the CPU)\n", ch->dev);
    }
    ch->kpg = q38cc_kpg_decide(ch, m);
    if (!q38cc_arena(ch, m)) {
        fprintf(stderr, "[chain] qwen38: device memory for the chain's parameters refused; the chain stays off\n");
        q38cc_free_own(ch, m);
        return NULL;
    }
    ch->nl = L; ch->head = 1;
    ch->dn_where = Q38CC_HOST;
    { const char *e = getenv("COLI_CUDA_CHAIN_FAULT"); ch->fault_at = e && *e ? strtoull(e, NULL, 10) : 0; }
    ch->ok = 1;
    ch->dm_on = q38cc_dm_able(ch, m);
    if (ch->dm_on) q38cc_head_card(ch, m);   /* the MTP head's experts in Q2_0 on the card */
    if (ch->dm_on) fprintf(stderr, "[chain] qwen38: a decode step's routed experts in the frame (the tier's residents by address, "
                                   "format %d%s, group %d; " COLI_GPU_SW "_CHAIN_MOE=0: the host's step)\n", ch->dm_fmt,
                                   ch->dm_fmt >= 100 ? " (a GGUF's blocks, by layer)" : "", ch->dm_gs);
    else if (!g_q38_gguf && !q38_layer_int4(m, 0))   /* q38cc_dm_able: the frame computes int4 or a GGUF's blocks */
        fprintf(stderr, "[chain] qwen38: the FP8 routed experts run in the host's step every layer (the tier's card and the CPU), "
                        "not in the chain's frame\n");
    fprintf(stderr, "[chain] qwen38: %d layers on " COLI_GPU_DEVICE " %d (%d QSA), the final mixer and lm_head too; %.2f GiB of the tier's "
                    "trunk, %.1f MiB uploaded by the chain, %.1f MiB of parameters\n",
            L, ch->dev, ch->n_attn, tier / 1073741824.0, own / 1048576.0, ch->prm_floats * 4 / 1048576.0);
    return ch;
}

/* the scratch buffers for `rows` rows (kvd's stride is ch->rows') */
/* A prompt chunk's QSA selection takes its rows in turns of these many: its scores (qsc) hold 2 floats a compressed
 * block a row, past a long context the chunk's largest buffer (2048 rows at 131072 positions, ratio 4: half a GiB; at
 * 1048576, 4 GiB): COLI_CUDA_QSA_MB (256) MiB of them at once, 32 rows at least */
/* On a card short of the experts, 32 MiB: the scores are carved from the experts' arena with the mirrors there
 * (Q38_QSC_CARVE), and an 88k-token prompt's 256 MiB of them stayed out of it for the conversation's decode. A
 * selection a few rows at a time is a few more launches over the same work, the same bits (every row its own). */
static int q38cc_qsa_rows(const Cfg *c, int cap, int rows) {
    static long mb_env = -1;
    if (mb_env < 0) { const char *e = getenv("COLI_CUDA_QSA_MB"); mb_env = e && *e ? atol(e) : 0; if (mb_env < 0) mb_env = 0; }
    const long mb = mb_env > 0 ? mb_env : g_q38cc_kv_short ? 32 : 256;
    const size_t nb = (size_t)cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1, per = 2 * nb * 4;
    size_t r = ((size_t)mb << 20) / per;
    if (r < 32) r = 32;
    return (int)(r < (size_t)rows ? r : (size_t)rows);
}
/* the QSA scores for `rows` a chunk at capacity cap: q38cc_qsa_rows of them at once */
static int q38cc_qsc_reserve(Q38CChain *ch, Model *m, int rows, int cap) {
    const Cfg *c = &m->c;
    const int nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1, sr = q38cc_qsa_rows(c, cap, rows > 0 ? rows : 1);
    if (!cc_reserve(&ch->qsc, (size_t)sr * 2 * (size_t)nb * 4, CC_DEV)) return 0;
    return 1;
}
static int q38cc_bufs(Q38CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank;
    int QH = c->q_heads, D = c->head_dim, kvo = c->kv_heads * D, ipw = (c->idx_qheads + 1) * c->idx_dim;
    int V = c->dn_vheads * c->dn_vdim, E = c->experts, SI = c->shared_inter;
    int Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    size_t r = (size_t)rows, F = 4;
    const int dcap = ch->cap > 0 ? ch->cap : q38cc_kv_start(m);   /* the mirrors' capacity: qsc grows with them (q38cc_mirror) */
    /* the pooled keys' angles (pcs, host memory): every block of the host's capacity, as a growth recomputes them all */
    int nbmax = m->kv_cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    int ok = cc_reserve(&ch->hyper, r * W * F, CC_DEV) && cc_reserve(&ch->hn, r * W * F, CC_DEV) && cc_reserve(&ch->low, r * R * F, CC_DEV) &&
             cc_reserve(&ch->mix, r * W * F, CC_DEV) && cc_reserve(&ch->mixed, r * H * F, CC_DEV) && cc_reserve(&ch->inj_a, r * C * F, CC_DEV) &&
             cc_reserve(&ch->inj_m, r * C * F, CC_DEV) && cc_reserve(&ch->blk, r * H * F, CC_DEV) && cc_reserve(&ch->q, r * QH * 2 * D * F, CC_DEV) &&
             cc_reserve(&ch->k, r * kvo * F, CC_DEV) && cc_reserve(&ch->v, r * kvo * F, CC_DEV) && cc_reserve(&ch->ip, r * ipw * F, CC_DEV) &&
             cc_reserve(&ch->ctx, r * QH * D * F, CC_DEV) && q38cc_qsc_reserve(ch, m, rows, dcap) &&
             cc_reserve(&ch->sel, r * q38cc_selrow(c) * F, CC_DEV) && cc_reserve(&ch->qkv, r * c->dn_conv_dim * F, CC_DEV) &&
             cc_reserve(&ch->z, r * V * F, CC_DEV) && cc_reserve(&ch->ab, r * 2 * c->dn_vheads * F, CC_DEV) &&
             cc_reserve(&ch->cv, r * c->dn_conv_dim * F, CC_DEV) && cc_reserve(&ch->dny, r * V * F, CC_DEV) &&
             cc_reserve(&ch->lg, r * E * F, CC_DEV) && cc_reserve(&ch->gs, r * SI * F, CC_DEV) && cc_reserve(&ch->us, r * SI * F, CC_DEV) &&
             cc_reserve(&ch->mixq, (r < 8 ? r : 8) * cc_xq_row_bytes(H), CC_DEV) &&
             cc_reserve(&ch->hs, r * SI * F, CC_DEV) && cc_reserve(&ch->ds, r * H * F, CC_DEV) && cc_reserve(&ch->sgd, r * F, CC_DEV) &&
             cc_reserve(&ch->keys, r * W * F, CC_DEV) && cc_reserve(&ch->val, r * H * F, CC_DEV) &&
             cc_reserve(&ch->gated, r * W * F, CC_DEV) && cc_reserve(&ch->normv, r * W * F, CC_DEV) &&
             cc_reserve(&ch->mixd, r * H * F, CC_DOWN) && cc_reserve(&ch->lgd, r * E * F, CC_DOWN) &&
             cc_reserve(&ch->kvd, (size_t)(ch->n_attn ? ch->n_attn : 1) * q38cc_kv_stride(ch, c) * F, CC_DOWN) &&
             cc_reserve(&ch->outd, 2 * (size_t)c->vocab * F, CC_DOWN) && cc_reserve(&ch->routed, r * H * F, CC_UP) &&
             cc_reserve(&ch->emb, r * Ep * F, CC_UP) && cc_reserve(&ch->embd, r * Ep * F, CC_DEV) &&
             cc_reserve(&ch->cs, r * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP) &&
             cc_reserve(&ch->csd, 8 * (size_t)(c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_DEV) &&
             cc_reserve(&ch->pcs, (size_t)nbmax * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP);
    /* a verify's PLE segments (q38cc_ple) here, not in the frame: growing a buffer there waits
     * for the stream, which a hybrid layer before it holds until the host serves it */
    if (ok && c->ple_layer >= 0)
        ok = cc_reserve(&ch->gseg, r * W * F, CC_DEV) && cc_reserve(&ch->nseg, r * W * F, CC_DEV);
    return ok;
}
/* n of the host's K or V values from src into a mirror at element at (a float16 mirror takes
 * them as halves: the values the rounding left, exact) */
/* n elements of a host cache from element i (Q38Kv: halves or floats) into a mirror at element at: halves into
 * halves as they are, floats into floats; the other two packed or widened on the way */
static int q38cc_kv_up(const Q38CChain *ch, CcBuf *dst, size_t at, const Q38Kv *src, size_t i, size_t n) {
    if (ch->kvh && q38_kv16()) return cc_write(dst, at / 2, q38_kv_cat(src, i), n * sizeof(uint16_t));   /* at even */
    if (!ch->kvh && !q38_kv16()) return cc_write(dst, at, q38_kv_cat(src, i), n * sizeof(float));
    void *t = malloc(n * (ch->kvh ? sizeof(uint16_t) : sizeof(float)));
    if (!t) return 0;
    int ok;
    if (ch->kvh) { kv16_pack((uint16_t *)t, (const float *)q38_kv_cat(src, i), (int64_t)n); ok = cc_write(dst, at / 2, t, n * sizeof(uint16_t)); }
    else { q38_kv_get((float *)t, src, i, n); ok = cc_write(dst, at, t, n * sizeof(float)); }
    free(t);
    return ok;
}
/* every attention layer's mirrors off the card (the host's K/V rows stay canonical) */
#define Q38CC_KVQ_UP 512   /* q38cc_push_kvq's rows a piece */
/* a 4-bit cache's kq_misc: the host's rows on their way up (kq_uk, kq_uv) and a step's lists (kq_sel), as views of one
 * room (at, in the mirrors' carve) or one allocation (at NULL) */
static size_t q38cc_kvq_misc_bytes(const Cfg *c) {
    const size_t ub = (size_t)Q38CC_KVQ_UP * c->kv_heads * c->head_dim * 4, sb = ((size_t)8 * q38cc_selrow(c) * 4 + 255) / 256 * 256;
    return 2 * ub + sb;
}
static void q38cc_kvq_misc_free(Q38CChain *ch) {
    cc_free(ch->kq_uk); cc_free(ch->kq_uv); cc_free(ch->kq_sel); cc_free(ch->kq_misc);
    ch->kq_uk = ch->kq_uv = ch->kq_sel = ch->kq_misc = NULL;
}
static int q38cc_kvq_misc_up(Q38CChain *ch, const Cfg *c, char *at) {
    const size_t ub = (size_t)Q38CC_KVQ_UP * c->kv_heads * c->head_dim * 4, all = q38cc_kvq_misc_bytes(c), sb = all - 2 * ub;
    q38cc_kvq_misc_free(ch);
    ch->kq_misc = at ? cc_buf_view(at, all) : cc_buf(all, CC_DEV);
    char *b = ch->kq_misc ? (at ? at : (char *)cc_dev_addr(ch->kq_misc)) : NULL;
    const int ok = b && (ch->kq_uk = cc_buf_view(b, ub)) && (ch->kq_uv = cc_buf_view(b + ub, ub)) && (ch->kq_sel = cc_buf_view(b + 2 * ub, sb));
    if (!ok) q38cc_kvq_misc_free(ch);
    return ok;
}
static void q38cc_mirror_free(Q38CChain *ch, const Cfg *c) {
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) {
        if (!q38cc_attn_at(c, i)) continue;
        cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
        ch->kc[i] = ch->vc[i] = ch->ik[i] = ch->pk[i] = NULL;
        ch->kv_valid[i] = ch->pk_valid[i] = 0; ch->kh_keep[i] = 0;
    }
    cc_free(ch->kq_ring); ch->kq_ring = NULL;   /* the rings' (views above) */
    if (ch->kvq) q38cc_kvq_misc_free(ch);         /* views of the carve perhaps (q38cc_mirror): q38cc_kvq_bufs' again */
    cc_free(ch->kv_block); ch->kv_block = NULL;   /* the block some of them were views of (q38cc_mirror) */
    if (ch->stage_full) {   /* and the staging's end the others were */
        ch->dm_stage_size = ch->stage_full; ch->stage_full = 0;
        if (ch->own) ch->stage_dirty = 1; else ch->dm_read = 0;
    }
    ch->cap = 0;
}
static int q38cc_promote_settle(Q38CChain *ch, Model *m);
static int q38cc_pool_entry(Q38CChain *ch, Model *m, int i, int k, CcExpert *x);
static void q38cc_lend_back(Q38CChain *ch, Model *m);
static void q38cc_host_kv_upto(Model *m, int upto);
static void q38cc_hkv_cut(Q38CChain *ch, const Model *m, int len);
static void q38cc_hkv_decode(Q38CChain *ch, Model *m, int i, int a, int b);
static int q38cc_late_want(Q38CChain *ch);
static DfDrafter *q38cc_df(Model *m);
/* The exact arena's last `bytes` (from its end at the start, ar_end) for the K/V mirrors: the slots there leave the
 * chain's books (out of their class's list, busy for good), their experts go back to the pool as a promotion's victim
 * does, the tables written before the next frame; no slot is carved there again (ar_bytes). NULL: no such arena or no
 * room. Between frames, no promotion in flight. */
static char *q38cc_arena_carve(Q38CChain *ch, Model *m, size_t bytes) {
    if (!ch->own || !ch->ar_soff || !ch->ar_base || !ch->ar_end) return NULL;
    bytes = (bytes + 255) / 256 * 256;
    if (bytes + ((size_t)256 << 20) > ch->ar_end) return NULL;   /* the experts keep a quarter GiB at least */
    const size_t limit = ch->ar_end - bytes;
    if (limit < ch->ar_bytes) {
        for (int t = 0; ch->npend && t < 1000; t++) { cc_finish(); if (!q38cc_promote_settle(ch, m)) return NULL; }
        if (ch->npend) return NULL;
        const int L = m->c.layers, E = m->c.experts;
        size_t *csz = (size_t *)calloc((size_t)ch->ar_ncls, sizeof(size_t));
        if (!csz) return NULL;
        for (int i = 0; i < L; i++) if (ch->ar_lcls[i] >= 0 && ch->ar_lcls[i] < ch->ar_ncls) csz[ch->ar_lcls[i]] = ch->ar_lsl[i];
        int out = 0;
        for (int k = 0; k < ch->ar_ncls; k++) {
            int w = 0;
            for (int j = 0; j < ch->ar_cn[k]; j++) {
                const int r = ch->ar_cls[k][j];
                if (ch->ar_soff[r] + csz[k] <= limit) { ch->ar_cls[k][w++] = r; continue; }
                const int v = ch->owner[r];
                if (v >= 0) {   /* the resident to the pool, as a promotion's victim (q38cc_promote_pick) */
                    ch->vslot[v] = -1;
                    /* the decode tables, where they are built already: a first prompt long enough for the mirrors
                     * carves before them (an 88K prompt first on an 8 GB card: dm_res NULL), and they are built from
                     * vslot and the pool then */
                    if (ch->dm_res && ch->dm_host) {
                        ch->dm_res[v] = 2;
                        if (!(ch->pool_of && ch->pool_of[v] >= 0 && q38cc_pool_entry(ch, m, v / E, ch->pool_of[v], &ch->dm_host[v]))) {
                            memset(&ch->dm_host[v], 0, sizeof(CcExpert));
                            if (ch->promo_partial || ch->carve_host || ch->ln_full) { ch->dm_res[v] = 0; if (ch->dm_part) ch->dm_part[v / E] = 1; }
                        }
                        ch->chg[ch->nchg++] = v;
                    }
                    ch->owner[r] = -1; out++;
                }
                ch->busy[r] = 1;   /* the mirrors' bytes from now on */
            }
            ch->ar_cn[k] = w;
        }
        free(csz);
        ch->ar_bytes = limit;
        if (ch->ar_bump > limit) ch->ar_bump = limit;
        ch->stage_dirty = 1;
        if (!q38cc_promote_settle(ch, m)) return NULL;   /* the tables without them, before the next frame */
        fprintf(stderr, "[chain] qwen38: the K/V mirrors take the expert arena's last %.2f GiB (%d experts back to the pool)\n",
                bytes / 1073741824.0, out);
        /* a decode step has that many more pooled experts: where the CPU's path was the measured choice
         * (q38cc_pd_*) the bus's takes over until the next round measures both. The CPU's stayed: 13.6 GiB free on
         * the card, 339 experts out for a 12564-token prompt, 9 slots a turn before and 7616 after at 417 us each,
         * decode 108 -> 57 tok/s after that prompt (87 with the bus's). A round measured at once cost the CPU's
         * blocks where the bus's was the choice already (11.1 GiB free: 77 -> 48 tok/s over the 150 tokens after).
         * Where the CPU's measured a tenth faster at least, it stays: an 8 GB card beside six P-cores, 13.81 ms a step
         * with the CPU's and 18.79 over the bus, decoded 105-116 tok/s before that prompt and 55-64 after it over the
         * bus */
        if (out > 0 && ch->pd_mode == 0 && ch->pd_dec && !ch->pd_bus && !(ch->pd_ms[ch->pd_split ? 2 : 0] > 0 && ch->pd_ms[ch->pd_split ? 2 : 0] < 0.9 * ch->pd_ms[1]))
            ch->pd_bus = 1;
    }
    ch->kv_carved = bytes;
    return ch->ar_base + limit;
}
/* The K/V, index-key and pooled-key mirrors, every layer's or none, for `need` positions: at the start
 * q38cc_kv_start's capacity, then doubled (whole 64s, the host's capacity at most) whenever a forward reaches past it.
 * A growth waits for the frames, frees the mirrors, takes the device's free memory and, for what it lacks, the expert
 * arena's end (q38cc_arena_carve), and marks every layer's rows unsent: the next frame sends the host's rows up again
 * (q38cc_push_kv) in the new capacity's layout. A refused one frees the layers already placed, which the chain, off from
 * then on, never uses. */
/* what a prompt run layer by layer holds between prompts, back to the card (q38cc_mirror's growth short of memory): the
 * segment's streams and a group's buffers, when no loan holds them as views (q38cc_lend_back first), and the backend's
 * scratch; the bytes given */
static size_t q38cc_lstride(const Q38CChain *ch, int i);
static size_t q38cc_mirror_give(Q38CChain *ch, Model *m) {
    if (ch->lend_base) return 0;
    CcBuf **b[] = {&ch->hyper_all, &ch->mg_x, &ch->mg_y, &ch->mg_inj, &ch->mg_ids, &ch->mg_w, &ch->mg_hid, &ch->hns, &ch->hns_inj, &ch->hyf};
    size_t n = 0;
    /* the rows the host still waits for come down first (q38cc_streams_lazy) */
    if (ch->lz_h && ch->hyper_all && !cc_lost() && cc_read(ch->hyper_all, 0, (float *)ch->lz_h, (size_t)ch->lz_n * m->c.hc_width * 4)) ch->lazy_back++;
    cc_finish();
    for (size_t k = 0; k < sizeof b / sizeof *b; k++) { if (*b[k]) { n += cc_bytes(*b[k]); cc_free(*b[k]); *b[k] = NULL; } }
    ch->mg_cap = 0; ch->mg_wide = 0; ch->lz_h = NULL; ch->h16 = 0;
    n += cc_moe_scratch_trim();
    return n;
}
/* A 4-bit cache's index-key rings, iw rows each, in one allocation (each its own was rounded up to the driver's 2 MiB:
 * 22 MiB for 11 layers, the room an 8 GB card's long prompt then missed for its streams); the rows a step pools moved
 * from the rings before (t % ikw to t % iw) */
static int q38cc_ring_up(Q38CChain *ch, const Cfg *c, int iw, char *at) {   /* at: their room in the mirrors' carve, or NULL */
    const int R = c->idx_ratio > 0 ? c->idx_ratio : 1, ID = c->idx_dim, L = c->layers + (ch->mtp_on ? 1 : 0);
    const size_t one = (size_t)ID * iw * 4;
    int n = 0;
    for (int i = 0; i < L; i++) n += q38cc_attn_at(c, i);
    if (L < 1 || n < 1) return 0;
    CcBuf *nr = at ? NULL : cc_buf((size_t)n * one, CC_DEV);
    if (!at && !nr) return 0;
    CcBuf **nv = (CcBuf **)calloc((size_t)L, sizeof *nv);
    int ok = nv != NULL;
    for (int i = 0, a = 0; ok && i < L; i++) {
        if (!q38cc_attn_at(c, i)) continue;
        nv[i] = cc_buf_view((at ? at : (char *)cc_dev_addr(nr)) + (size_t)a++ * one, one);
        ok = nv[i] != NULL;
        for (int t = ch->pk_valid[i] * R; ok && ch->ik[i] && t < ch->kv_valid[i]; t++)
            ok = cc_copy(nv[i], (size_t)(t % iw) * ID, ch->ik[i], (size_t)(t % ch->ikw) * ID, (size_t)ID);
    }
    if (ok) cc_finish();
    for (int i = 0; nv && i < L; i++) {
        if (ok) { cc_free(ch->ik[i]); ch->ik[i] = nv[i]; }
        else cc_free(nv[i]);
    }
    free(nv);
    if (!ok) { cc_free(nr); return 0; }
    cc_free(ch->kq_ring); ch->kq_ring = nr; ch->ikw = iw;   /* NULL: the rings are the carve's */
    return 1;
}
/* the room of each of a 4-bit cache's two reads (kq_rk, kq_rv) at cap positions: a prompt chunk's positions in float16,
 * or with the mirrors in pages their codes alone (q38cc_kc_attn copies them there as they are: 144 bytes a position and
 * head against 512), and a decode step's selected rows in float16 at least (8 rows' lists). An 8 GB card at 131072
 * positions held 268 MiB of float16 room the prompts never filled, carved from the experts' arena (Q38_KQ_CODES=0: the
 * float16 room) */
static size_t q38cc_kq_room(const Q38CChain *ch, const Cfg *c, int cap) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_KQ_CODES"); on = !(e && *e == '0'); }
    const size_t gb = (size_t)c->kv_heads * 8 * (size_t)(q38cc_selrow(c) - 1) * c->head_dim * 2;
    size_t rb = (size_t)c->kv_heads * (size_t)cap * c->head_dim * 2;
    if (on && ch->kpg && c->head_dim == 256 && cc_attn_q_rows()) {   /* else the float16 copies (HIP, a card before sm_80) */
        const size_t a = cc_kvq_bytes(c->kv_heads, cap, 256, ch->kvq), b = cc_kvq_bytes(c->kv_heads, cap, 256, q38cc_kvq_vbits());
        rb = a > b ? a : b;
    }
    return ((rb > gb ? rb : gb) + 255) / 256 * 256;
}
static int q38cc_kh_keep_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_KH_KEEP"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_mirror(Q38CChain *ch, Model *m, int need) {
    Cfg *c = &m->c;
    int want = ch->cap > 0 ? ch->cap : q38cc_kv_start(m);
    if (want > m->kv_cap) want = m->kv_cap;
    if (need > want) {
        /* doubled up to 262144 positions, past them a quarter more (in 64s): a conversation just past a doubling held
         * the mirrors of twice its length (265k tokens: 524288 positions, 14.4 GiB of Qwen4's, 5 GiB more than 327680),
         * the experts' arena giving way for them; each growth reads the host's rows up again (q38cc_push_kv) */
        long long g = want < 262144 ? 2LL * want : (long long)want + ((long long)want / 4 + 63) / 64 * 64;
        if (g < need) g = ((long long)need + 63) / 64 * 64;
        want = g > m->kv_cap ? m->kv_cap : (int)g;
    }
    if (ch->cap == want) return 1;
    const int grow = ch->cap > 0;
    int nbmax = want / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;   /* the pooled keys' and the QSA scores' blocks */
    if (ch->kvq) { const int iw = q38cc_ikw_of(c, ch->rows > 0 ? ch->rows : q38cc_rows_for_card(0)); if (iw > ch->ikw) ch->ikw = iw; }
    /* a 4-bit cache's index keys: a ring of their own (q38cc_ikw_of), beside the mirrors */
    size_t kvb = (q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 0) + 255) / 256 * 256;   /* K's, then V's */
    size_t kvbv = (q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 1) + 255) / 256 * 256;
    /* a 4-bit cache's: its pooled keys there (an 8 GB card's 131072 positions found 17 MiB free for their 16.8 MiB a
     * layer, the mirrors carved from the arena beside them) */
    size_t ikb = ((size_t)c->idx_dim * (ch->kvq ? (size_t)nbmax : (size_t)want) * 4 + 255) / 256 * 256;
    size_t per = kvb + kvbv + ikb;   /* a layer's K, V and index keys */
    /* a 4-bit cache's float16 reads (q38cc_kvq_bufs) at the new capacity: where the arena gives the mirrors their room,
     * after them in it too (a long prompt at 65536 positions found 128 MiB of them nowhere else on an 8 GB card) */
    size_t rbx = ch->kvq ? 2 * q38cc_kq_room(ch, c, want) : 0;
    int n_attn = 0;
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) n_attn += q38cc_attn_at(c, i);
    /* and its rings and kq_misc after them, where the carve is: from the card's free memory they took the 5 MiB a long
     * prompt's group missed there (an 8 GB card, 24 MiB asked, 19.2 free: 241 of 280 layer steps chunk by chunk, the
     * 12564-token prompt 8.7 s against 4.8) */
    const size_t ringb = ch->kvq ? ((size_t)n_attn * c->idx_dim * ch->ikw * 4 + 255) / 256 * 256 : 0;
    const size_t xb = ch->kvq ? ringb + q38cc_kvq_misc_bytes(c) : 0;
    char *carved = NULL, *rbase = NULL; int from_free = n_attn;   /* rbase: the float16 reads' room in the carve */
    size_t qscb = 0;   /* a chunk's QSA scores in the carve too, where the card's free memory does not hold them */
    /* the mirrors in pages: the host's pages (hkc, hvc) stay as they are, the rows they hold need no codes again */
    int *kept = grow && ch->kpg && !ch->conv ? ch->kh_was : NULL;
    if (kept) for (int i = 0; i <= c->layers; i++) kept[i] = ch->kv_valid[i] > ch->kh_keep[i] ? ch->kv_valid[i] : ch->kh_keep[i];
    if (grow) {
        const double t0 = now_s();
        const int was = ch->cap;
        q38cc_lend_back(ch, m);   /* a prompt's loan of the arena's end first: the mirrors take it from there */
        cc_finish();   /* the frames that read the mirrors */
        for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) {
            if (!q38cc_attn_at(c, i)) continue;
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
            ch->kc[i] = ch->vc[i] = ch->ik[i] = ch->pk[i] = NULL;
        }
        cc_free(ch->kq_ring); ch->kq_ring = NULL;
        cc_free(ch->kv_block); ch->kv_block = NULL;
        if (ch->kvq) { cc_free(ch->kq_rk); cc_free(ch->kq_rv); ch->kq_rk = ch->kq_rv = NULL; ch->kq_layer = ch->kc_layer = -1; q38cc_kvq_misc_free(ch); }   /* q38cc_kvq_bufs' at the new capacity */
        if (ch->stage_full) {   /* the staging's end the last growth's mirrors had: the staging's again */
            ch->dm_stage_size = ch->stage_full; ch->stage_full = 0;
            if (ch->own) ch->stage_dirty = 1; else ch->dm_read = 0;
        }
        size_t fr = 0, tot = 0;
        if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
        /* the chain's buffers that grow with a chunk, the driver's own; a 4-bit cache's float16 positions (q38cc_kvq_bufs) */
        const size_t keep = ((size_t)512 << 20) + rbx;
        /* and a chunk's QSA scores at the new capacity (cc_reserve below takes them while the old ones are held: 2048
         * rows at 131072 positions are half a GiB) */
        const size_t qsc = ch->rows > 0 ? (size_t)q38cc_qsa_rows(c, want, ch->rows) * 2 * (size_t)nbmax * 4 : 0;
        from_free = fr > keep + qsc ? (int)((fr - keep - qsc) / per) : 0;
        if (from_free > n_attn) from_free = n_attn;
        /* an 8 GB card at 1024 rows: the mirrors' growth to 131072 positions carved, the scores' 256 MiB then refused by
         * the free memory, an 88k-token prompt on the per-matrix path (Q38_QSC_CARVE=0: the free memory's) */
        static int qcv = -1;
        if (qcv < 0) { const char *e = getenv("Q38_QSC_CARVE"); qcv = !(e && *e == '0'); }
        if (qcv && from_free < n_attn && qsc && fr < keep + qsc) qscb = (qsc + 255) / 256 * 256 + 256;
        if (from_free < n_attn && !(carved = q38cc_arena_carve(ch, m, (size_t)(n_attn - from_free) * per + rbx + xb + qscb))) from_free = n_attn;
        if (!carved) qscb = 0;
        /* the scores at the old capacity: where the last growth carved them, their room is this carve's now */
        if (qscb || (carved && ch->qsc_in_carve)) { cc_free(ch->qsc); ch->qsc = NULL; ch->qsc_in_carve = 0; }
        if (carved && rbx) rbase = carved + (size_t)(n_attn - from_free) * per;
        ch->kv_grows++;
        fprintf(stderr, "[chain] qwen38: the K/V mirrors grow from %d to %d positions (%d of %d layers from free memory, %.2f GiB of "
                        "the expert arena) in %.0f ms; the host's rows go up again\n", was, want, from_free, n_attn,
                carved ? (double)(n_attn - from_free) * per / 1073741824.0 : 0.0, (now_s() - t0) * 1e3);
    }
    for (int attempt = 0;; attempt++) {
        int a = 0, short_of = 0;
        for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0) && !short_of; i++) {
            if (!q38cc_attn_at(c, i)) continue;
            if (!grow) { cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]); ch->pk[i] = ch->ik[i] = NULL; }
            ch->kv_valid[i] = ch->pk_valid[i] = 0;
            if (a >= from_free && carved) {
                char *base = carved + (size_t)(a - from_free) * per;
                ch->kc[i] = cc_buf_view(base, kvb); ch->vc[i] = cc_buf_view(base + kvb, kvbv);
                ch->ik[i] = ch->kvq ? NULL : cc_buf_view(base + kvb + kvbv, ikb);   /* a 4-bit cache's: q38cc_ring_up */
                ch->pk[i] = ch->kvq ? cc_buf_view(base + kvb + kvbv, ikb) : NULL;
            } else {
                ch->pk[i] = NULL;
                ch->kc[i] = cc_buf(q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 0), CC_DEV);
                ch->vc[i] = cc_buf(q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 1), CC_DEV);
                ch->ik[i] = ch->kvq ? NULL : cc_buf((size_t)c->idx_dim * want * 4, CC_DEV);
            }
            if (!ch->pk[i]) ch->pk[i] = cc_buf((size_t)c->idx_dim * nbmax * 4, CC_DEV);   /* pooled keys, at the mirrors' capacity */
            a++;
            short_of = !ch->kc[i] || !ch->vc[i] || (!ch->ik[i] && !ch->kvq) || !ch->pk[i];
        }
        if (!short_of) break;
        size_t fr = 0, tot = 0;
        if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
        q38cc_mirror_free(ch, c);
        rbase = NULL;
        /* A card with no arena to take from (a 4 GB one: 0.03 GiB of experts beside the chain) refused a 12564-token
         * prompt's growth to 16384 positions, and the chain was off for good: 650-780 s for that prompt and 4 tok/s
         * after it. What a prompt can do without goes first: a layer-major segment's streams and its group's buffers
         * (the next prompt reserves them again, a shorter segment where they no longer fit) and the backend's scratch
         * of the routed experts, which grows back as a call needs. Once. */
        if (grow && !attempt && !carved) {
            const size_t gave = q38cc_mirror_give(ch, m);
            /* then the positions the forward needs, not the doubling, and what is still short from the end of the
             * prompt staging, which keeps a layer's experts (a segment's layer all on the card, Q38_LM_HYBRID_CARD) or,
             * short of that too, an eighth of itself: the staging's places are laid out again at its new size
             * (q38cc_stage_table), and the next growth has the whole end again, the mirrors there freed first */
            const int was_want = want;
            if (need > 0 && need < want) { const long long e = ((long long)need + 255) / 256 * 256; if (e < want) want = (int)e; }
            nbmax = want / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
            kvb = (q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 0) + 255) / 256 * 256;
            kvbv = (q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, q38cc_kv_dcap(ch, (size_t)want), 1) + 255) / 256 * 256;
            ikb = ((size_t)c->idx_dim * (ch->kvq ? (size_t)nbmax : (size_t)want) * 4 + 255) / 256 * 256;
            per = kvb + kvbv + ikb;
            rbx = ch->kvq ? 2 * (((size_t)c->kv_heads * want * c->head_dim * 2 + 255) / 256 * 256) : 0;
            if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
            /* the arena's end at those positions first: the doubling's did not fit in it (an 8 GB card, an 87875-token
             * prompt: 131072 positions are 3.4 GiB, about the whole arena, 81920 are 2.2 GiB of it), and with no second
             * look the chain went to the per-matrix path, 3057 s for that prompt and 5 tok/s after it */
            if (ch->own && ch->ar_soff) {
                const size_t kp = ((size_t)512 << 20) + (ch->kvq ? 2 * (size_t)c->kv_heads * want * c->head_dim * 2 : 0);
                const size_t qs2 = ch->rows > 0 ? (size_t)q38cc_qsa_rows(c, want, ch->rows) * 2 * (size_t)nbmax * 4 : 0;
                int ff = fr > kp + qs2 ? (int)((fr - kp - qs2) / per) : 0;
                if (ff > n_attn) ff = n_attn;
                if (ff < n_attn && (carved = q38cc_arena_carve(ch, m, (size_t)(n_attn - ff) * per + rbx + xb)) != NULL) {
                    from_free = ff;
                    if (rbx) rbase = carved + (size_t)(n_attn - ff) * per;
                    fprintf(stderr, "[chain] qwen38: the K/V mirrors at %d positions did not fit: %d positions, %d of %d layers "
                                    "from free memory, %.2f GiB of the expert arena (%.0f MiB of a long prompt's buffers given back)\n",
                            was_want, want, ff, n_attn, (double)(n_attn - ff) * per / 1073741824.0, gave / 1048576.0);
                    continue;
                }
            }
            /* the mirrors as views: one block of the card's free memory for as many layers as it holds beside 64 MiB
             * for the kernels' own scratch (44 allocations, each rounded up by the driver, left a card that had fit them
             * with no room for a 131 KiB scratch, and the prompt's first frame lost the device), the other layers at
             * the staging's end */
            const size_t pkb = ch->kvq ? 0 : ((size_t)c->idx_dim * nbmax * 4 + 255) / 256 * 256, per2 = per + pkb, slack = (size_t)64 << 20;   /* a 4-bit cache's pooled keys: in per */
            const size_t qsc = ch->rows > 0 ? (size_t)q38cc_qsa_rows(c, want, ch->rows) * 2 * (size_t)nbmax * 4 : 0;
            int nblk = fr > slack + qsc ? (int)((fr - slack - qsc) / per2) : 0;
            if (nblk > n_attn) nblk = n_attn;
            size_t took = 0; char *tail = NULL;
            if (nblk < n_attn && ch->dm_stage && cc_dev_addr(ch->dm_stage)) {
                const size_t phys = ch->dm_stage_size, ask = (size_t)(n_attn - nblk) * per2;
                size_t lay = 0;
                for (int i = 0; i < c->layers; i++) { const size_t b = (size_t)c->experts * q38cc_lstride(ch, i); if (b > lay) lay = b; }
                const size_t keep = lay && lay + ask <= phys ? lay : phys / 8;
                if (keep + ask <= phys) {
                    const size_t off = (phys - ask) / 256 * 256;
                    tail = (char *)cc_dev_addr(ch->dm_stage) + off;
                    ch->stage_full = phys; ch->dm_stage_size = off; took = ask;
                    if (ch->own) ch->stage_dirty = 1; else ch->dm_read = 0;   /* the staging's table at its new size before a prompt's frame */
                    ch->stage_cuts++;
                }
            }
            int placed = 0;
            if (nblk == n_attn || tail) {
                if (nblk > 0) ch->kv_block = cc_buf((size_t)nblk * per2, CC_DEV);
                char *blk = nblk > 0 && ch->kv_block ? (char *)cc_dev_addr(ch->kv_block) : NULL;
                if (nblk == 0 || blk) {
                    int a = 0; placed = 1;
                    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) {
                        if (!q38cc_attn_at(c, i)) continue;
                        char *b = a < nblk ? blk + (size_t)a * per2 : tail + (size_t)(a - nblk) * per2;
                        ch->kc[i] = cc_buf_view(b, kvb); ch->vc[i] = cc_buf_view(b + kvb, kvbv);
                        ch->ik[i] = ch->kvq ? NULL : cc_buf_view(b + kvb + kvbv, ikb);
                        ch->pk[i] = ch->kvq ? cc_buf_view(b + kvb + kvbv, ikb) : cc_buf_view(b + per, pkb);
                        ch->kv_valid[i] = ch->pk_valid[i] = 0;
                        if (!ch->kc[i] || !ch->vc[i] || (!ch->ik[i] && !ch->kvq) || !ch->pk[i]) placed = 0;
                        a++;
                    }
                }
            }
            fprintf(stderr, "[chain] qwen38: the K/V mirrors at %d positions did not fit: %d positions (%.0f MiB) %s, %d of %d layers in "
                            "free memory (%.0f MiB of a long prompt's buffers given back), %.0f MiB from the end of the prompt staging "
                            "(%.0f MiB left to it)\n", was_want, want, (double)n_attn * per2 / 1048576.0, placed ? "placed" : "refused",
                    nblk, n_attn, gave / 1048576.0, took / 1048576.0, (double)ch->dm_stage_size / 1048576.0);
            if (placed) break;
            q38cc_mirror_free(ch, c);
            if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
        }
        if (grow) fprintf(stderr, "[chain] qwen38: device memory for the K/V mirrors at %d positions refused (%.0f MiB, %.0f MiB free); "
                                  "the per-matrix path\n", want, (double)n_attn * per / 1048576.0, fr / 1048576.0);
        return 0;
    }
    if (ch->kvq && !q38cc_ring_up(ch, c, ch->ikw, rbase ? rbase + rbx : NULL)) {
        fprintf(stderr, "[chain] qwen38: device memory for the index keys' rings at %d rows refused\n", ch->ikw);
        q38cc_mirror_free(ch, c); return 0;
    }
    if (rbase) {   /* the float16 reads after the carved layers */
        cc_free(ch->kq_rk); cc_free(ch->kq_rv);
        ch->kq_rk = cc_buf_view(rbase, rbx / 2); ch->kq_rv = cc_buf_view(rbase + rbx / 2, rbx / 2);
        ch->kq_layer = ch->kc_layer = -1;
        if (!q38cc_kvq_misc_up(ch, c, rbase + rbx + ringb)) { q38cc_mirror_free(ch, c); return 0; }
    }
    ch->cap = want;
    if (ch->kpg) for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) ch->kpg_dirty[i] = 1;   /* the pools anew */
    if (kept) { if (q38cc_kh_keep_on()) for (int i = 0; i <= c->layers; i++) ch->kh_keep[i] = kept[i]; kept = NULL; }
    if (grow && qscb) {
        const size_t qo = ((size_t)(n_attn - from_free) * per + rbx + xb + 255) / 256 * 256;
        ch->qsc = cc_buf_view(carved + qo, qscb - 256);
        if (ch->qsc) {
            ch->qsc_in_carve = 1; ch->qsc_carved++;
            fprintf(stderr, "[chain] qwen38: a chunk's QSA scores at %d positions (%.0f MiB) carved with the mirrors: the card's free memory "
                            "is short of them (Q38_QSC_CARVE=0: the free memory's)\n", want, (qscb - 256) / 1048576.0);
        }
    }
    if (grow && ch->rows > 0 && !q38cc_qsc_reserve(ch, m, ch->rows, want)) {   /* the chunk's QSA scores (the scratch's at the start) */
        fprintf(stderr, "[chain] qwen38: device memory for the QSA scores at %d positions refused; the per-matrix path\n", want);
        q38cc_mirror_free(ch, c); return 0;
    }
    return 1;
}
/* A 4-bit cache's buffers before a forward's frames: a step's selected rows in float16 (8 rows' lists), their lists, the
 * host's rows on their way up (q38cc_push_kvq), and for a forward of more rows (a prompt's) the float16 positions at the
 * mirrors' capacity (q38cc_mirror leaves the room for them as it grows); short of them, a long prompt's buffers first */
static int q38cc_kvq_bufs(Q38CChain *ch, Model *m, int S, int rows) {
    if (!ch->kvq) return 1;
    Cfg *c = &m->c; const int KVH = c->kv_heads, D = c->head_dim, lmax = q38cc_selrow(c) - 1, ID = c->idx_dim;
    const int iw = q38cc_ikw_of(c, rows);
    if (iw > ch->ikw) {   /* a forward of more rows than the rings were laid out for: longer rings */
        cc_finish();
        if (!q38cc_ring_up(ch, c, iw, NULL)) {
            fprintf(stderr, "[chain] qwen38: device memory for the index keys' rings at %d rows refused (%.1f MiB a layer)\n", iw,
                    (double)ID * iw * 4 / 1048576.0);
            return 0;
        }
    }
    /* one pair of float16 buffers for both reads (a step's selected rows, a prompt chunk's positions), as large as this
     * forward's need: its rows' lists (8 a call at most), or for a prompt's chunks the positions up to the mirrors'
     * capacity; the card's free memory is a long prompt's streams' too (q38cc_forward_lm_run) */
    const size_t gb = (size_t)KVH * (S < 8 ? S : 8) * lmax * D * 2, rb = q38cc_kq_room(ch, c, ch->cap);
    const size_t need = S > 8 && rb > gb ? rb : gb;
    int ok = 1;
    if (!ch->kq_misc) ok = q38cc_kvq_misc_up(ch, c, NULL);   /* the host's rows on their way up and a step's lists */
    if (ok && (cc_bytes(ch->kq_rk) < need || cc_bytes(ch->kq_rv) < need)) {
        cc_finish();   /* the frames that read the old ones */
        ch->kq_layer = ch->kc_layer = -1;
        cc_free(ch->kq_rk); cc_free(ch->kq_rv); ch->kq_rk = ch->kq_rv = NULL;
        ok = cc_reserve(&ch->kq_rk, need, CC_DEV) && cc_reserve(&ch->kq_rv, need, CC_DEV);
        if (!ok && !cc_lost()) { (void)q38cc_mirror_give(ch, m); ok = cc_reserve(&ch->kq_rk, need, CC_DEV) && cc_reserve(&ch->kq_rv, need, CC_DEV); }
        if (!ok) fprintf(stderr, "[chain] qwen38: device memory for the K/V's float16 reads refused (%.0f MiB, %d positions)\n",
                         2 * need / 1048576.0, ch->cap);
    }
    return ok;
}
static int q38cc_scratch(Q38CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int H = c->hidden;
    int Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    size_t r = (size_t)rows;
    int need_rows = ch->rows < rows;
    const int was = ch->rows;
    if (need_rows) ch->rows = rows;   /* kvd's stride follows */
    /* A refusal leaves the rows as they were: the host's rows below are sized for them, and a later forward of fewer
     * rows asks for no growth and writes there. An overcommitted card refused the 1024 rows reserved before the first
     * request, and the first prompt's 35 wrote their n-gram rows into a host_emb never allocated (SIGSEGV, #3553). */
    if (!q38cc_bufs(ch, m, rows)) { ch->rows = was; return 0; }
    if (need_rows) {
        float *hr = realloc(ch->host_routed, r * H * sizeof(float)), *he;
        if (!hr) { ch->rows = was; return 0; }
        ch->host_routed = hr;
        he = realloc(ch->host_emb, r * Ep * sizeof(float));
        if (!he) { ch->rows = was; return 0; }
        ch->host_emb = he;
    }
    return 1;
}

/* ---- state between the host and the device ------------------------------------ */
static void q38_layer_forward(Model *m,int i,float *hyper,const int *ids,int S,int pos_base,
                              float *mixed,float *inject,float *block);
static void q38_embed_row(Model *m,int id,int abs_pos,float *out);
/* The slots q38cc_dm_recheck gave the layers' RAM caches, taken back where the host computes routed experts
 * again (the frame's buffers refused, the device lost): the gateway's plan sized the caches for the RAM, and
 * with every expert on the card nothing has filled them. A cache with experts in it keeps its slots. */
static void q38cc_dm_caps_back(Q38CChain *ch, Model *m) {
    if (!ch || !ch->dm_cap0) return;
    for (int i = 0; i < m->c.layers; i++)
        if (m->cache[i].cap != ch->dm_cap0[i] && !m->cache[i].n) (void)q38_cache_slots_set(&m->cache[i], ch->dm_cap0[i]);
    free(ch->dm_cap0); ch->dm_cap0 = NULL;
}
/* The device was lost with the newest DeltaNet state, conv rings and PLE ring on it.
 * The host's K/V/index rows are canonical, those are not: rebuild them on the CPU by
 * running the `upto` positions the prefix record names (the PLE n-gram history replayed
 * with them), then leave the chain off. */
/* the stops with the device alive (a frame that failed without a CUDA error: a buffer the card refused, a host share
 * that never came) and the requests to wait before the next try, as vkc_frame_failed keeps them for the Vulkan chain:
 * the next request, then 2, 4, ... 64 later (q38cc_retry). A lost device stays lost. */
static int g_q38cc_soft, g_q38cc_wait;
static void q38cc_recover(Model *m, int upto) {
    Q38CChain *ch = q38cc_of(m);
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, nl = c->layers;
    int ple = c->ple_layer >= 0 && c->ple_layer < nl;
    const int was_on = g_cuda_chain;
    g_cuda_chain = 0;
    if (ch) { ch->failed = 1; ch->dn_where = Q38CC_HOST; ch->host_zero = 0; ch->snap_valid = 0; q38cc_dm_caps_back(ch, m); }
    if (ch && was_on && !ch->conv && g_q38_mux_slots <= 1 && !cc_lost() && cc_finish()) {
        g_q38cc_soft++;
        g_q38cc_wait = 1 << (g_q38cc_soft - 1 < 6 ? g_q38cc_soft - 1 : 6);
        fprintf(stderr, "[chain] qwen38: the chain stopped with the device alive (%d so far): the per-matrix path from here, "
                        "the chain again in %d request%s\n", g_q38cc_soft, g_q38cc_wait, g_q38cc_wait == 1 ? "" : "s");
    }
    for (int i = 0; i < nl; i++) {
        if (c->is_attn[i]) continue;
        memset(m->DN_rec[i], 0, (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim * sizeof(float));
        memset(m->DN_conv[i], 0, (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float));
    }
    if (ple && m->PLE_conv_state) memset(m->PLE_conv_state, 0, q38cc_ple_cells(c) * sizeof(float));
    if (ple && m->ple_history) m->ple_history_len = 0;
    if (upto <= 0) return;
    if (m->kvp.tainted || m->kvp.len < upto || !m->kvp.fed)
        q38cc_fatal("the device was lost with a recurrent state its token ids do not describe (an image)");
    fprintf(stderr, "[chain] qwen38: %s; rebuilding the state of %d positions on the CPU, which runs from here on\n",
            cc_lost() ? "the device was lost" : "the chain stopped", upto);
    int *ids = (int *)malloc((size_t)upto * sizeof(int));
    float *hyper = falloc((int64_t)upto * W), *mixed = falloc((int64_t)upto * H);
    float *inject = falloc((int64_t)upto * C), *block = falloc((int64_t)upto * H);
    if (!ids) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    memcpy(ids, m->kvp.fed, (size_t)upto * sizeof(int));
    for (int s = 0; s < upto; s++) {
        float *e = hyper + (int64_t)s * W;
        q38_embed_row(m, ids[s], s, e);
        for (int b = 1; b < C; b++) memcpy(e + (int64_t)b * H, e, (size_t)H * sizeof(float));
    }
    float *pref = m->ple_pref; int pref_rows = m->ple_pref_rows, snap = m->snap_rows, rowwise = g_q38_rowwise;
    m->ple_pref = NULL; m->ple_pref_rows = 0; m->snap_rows = 0; g_q38_rowwise = 0;
    for (int i = 0; i < nl; i++) q38_layer_forward(m, i, hyper, ids, upto, 0, mixed, inject, block);
    free(m->ple_pref);
    m->ple_pref = pref; m->ple_pref_rows = pref_rows; m->snap_rows = snap; g_q38_rowwise = rowwise;
    free(ids); free(hyper); free(mixed); free(inject); free(block);
}
static size_t q38cc_snap_floats(const Q38CChain *ch, const Model *m);
static int q38cc_sync_one(Model *m, Q38CChain *ch) {
    if (!ch || !ch->ok || ch->dn_where != Q38CC_DEV) return 1;
    Cfg *c = &m->c;
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    /* every layer's state into mapped memory by the stream, one wait, then the host's arrays on the team (q38cc_snap_down's
     * copies into a buffer of its own): a read a layer waited for each of 60 copies, 22-27 ms of a park or a prompt's
     * segment boundary on an RTX PRO 4000 (Qwen4-35B-A3B). COLI_CUDA_CHAIN_SYNC_ONE=0: a read a layer */
    static int one = -1;
    if (one < 0) { const char *e = getenv("COLI_CUDA_CHAIN_SYNC_ONE"); one = !(e && *e == '0'); }
    const size_t np = ch->ple_ring && m->PLE_conv_state ? q38cc_ple_cells(c) : 0;
    if (one && !cc_lost() && cc_reserve(&ch->sync_ps, q38cc_snap_floats(ch, m) * 4, CC_DOWN)) {
        int ok = cc_begin();
        size_t o = 0;
        for (int i = 0; i < c->layers && ok; i++) {
            if (c->is_attn[i]) continue;
            ok = cc_copy(ch->sync_ps, o, ch->rec[i], 0, nr) && cc_copy(ch->sync_ps, o + nr, ch->ring[i], 0, nc);
            o += nr + nc;
        }
        if (ok && np) ok = cc_copy(ch->sync_ps, o, ch->ple_ring, (size_t)ch->ple_slot[0] * np, np);
        ok = ok && cc_submit(1);
        if (ok) {
            const float *p = (const float *)cc_ptr(ch->sync_ps);
            int li[256], nl = 0;
            for (int i = 0; i < c->layers && nl < 256; i++) if (!c->is_attn[i]) li[nl++] = i;
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < nl; k++) {
                memcpy(m->DN_rec[li[k]], p + (size_t)k * (nr + nc), nr * 4);
                memcpy(m->DN_conv[li[k]], p + (size_t)k * (nr + nc) + nr, nc * 4);
            }
            if (np) memcpy(m->PLE_conv_state, p + (size_t)nl * (nr + nc), np * 4);
            ch->dn_where = Q38CC_BOTH;
            ch->sync_ones++;
            return 1;
        }
        if (cc_lost()) return 0;
    }
    int ok = 1;
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(ch->rec[i], 0, m->DN_rec[i], nr * 4) && cc_read(ch->ring[i], 0, m->DN_conv[i], nc * 4);
    }
    if (ok && ch->ple_ring && m->PLE_conv_state)
        ok = cc_read(ch->ple_ring, (size_t)ch->ple_slot[0] * q38cc_ple_cells(c), m->PLE_conv_state, q38cc_ple_cells(c) * 4);
    if (ok) ch->dn_where = Q38CC_BOTH;
    return ok;
}
static void q38cc_sync_host(Model *m) {
    if (!q38cc_sync_one(m, q38cc_of(m))) q38cc_recover(m, m->kv_len);
}
/* A prompt-end snapshot of the state the card holds: its DeltaNet states and PLE ring copied
 * into mapped memory by the stream itself, nothing waited for; q38cc_snap_take hands them over
 * once they are needed (a later prompt's restore, a parked conversation). The host's copies
 * after the prompt's last frame came to 25 ms before its first token (a 470-token prompt of
 * Qwen3.8-Flash-Next on an RTX PRO 4000: 36 layers' states, 118 MB, read one by one, then
 * copied again into the cache). 0: not taken (the host's copy then). */
/* a snapshot's floats: every DeltaNet layer's state and conv ring, then the PLE ring */
static size_t q38cc_snap_floats(const Q38CChain *ch, const Model *m) {
    const Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t total = ch->ple_ring && m->PLE_conv_state ? q38cc_ple_cells(c) : 0;
    for (int i = 0; i < c->layers; i++) if (!c->is_attn[i]) total += nr + nc;
    return total;
}
static int q38cc_snap_down(Model *m) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || ch->dn_where != Q38CC_DEV) return 0;
    Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    const size_t np = ch->ple_ring && m->PLE_conv_state ? q38cc_ple_cells(c) : 0;
    size_t o = 0;
    ch->ps_valid = 0; ch->ps_dev = 0;
    if (!cc_reserve(&ch->ps, q38cc_snap_floats(ch, m) * 4, CC_DOWN)) return 0;
    int ok = cc_begin();
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_copy(ch->ps, o, ch->rec[i], 0, nr) && cc_copy(ch->ps, o + nr, ch->ring[i], 0, nc);
        o += nr + nc;
    }
    if (ok && np) ok = cc_copy(ch->ps, o, ch->ple_ring, (size_t)ch->ple_slot[0] * np, np);
    ok = ok && cc_submit(0);
    if (!ok) { if (cc_lost()) q38cc_recover(m, m->kv_len); return 0; }
    ch->ps_valid = 1;
    return 1;
}
/* the snapshot q38cc_snap_down took, into the cache's arrays (a DeltaNet layer's recurrent state
 * and conv ring, the PLE ring): 0 where there is none or the device is gone */
static int q38cc_snap_take(Model *m, float **rec, float **conv, float *ple) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ps_valid || !cc_finish()) return 0;
    if (ch->ps_dev) {   /* an in-pass snapshot's copies, still on the card */
        ch->ps_dev = 0;
        if (!ch->psd || cc_lost() || !cc_read(ch->psd, 0, cc_ptr(ch->ps), q38cc_snap_floats(ch, m) * 4)) { ch->ps_valid = 0; return 0; }
    }
    Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    const float *p = (const float *)cc_ptr(ch->ps);
    int li[256], nl = 0;
    for (int i = 0; i < c->layers && nl < 256; i++) if (!c->is_attn[i]) li[nl++] = i;
    #pragma omp parallel for schedule(static)   /* the layers on the team */
    for (int k = 0; k < nl; k++) { memcpy(rec[li[k]], p + (size_t)k * (nr + nc), nr * 4); memcpy(conv[li[k]], p + (size_t)k * (nr + nc) + nr, nc * 4); }
    size_t o = (size_t)nl * (nr + nc);
    if (ple && ch->ple_ring && m->PLE_conv_state) memcpy(ple, p + o, q38cc_ple_cells(c) * 4);
    ch->ps_valid = 0;
    return 1;
}
/* A prompt's snapshot where its answer starts taken inside its forward (Q38_SNAP_INPASS): each DeltaNet layer runs the rows
 * before row k, copies its state and ring into ps (q38cc_snap_pre_copy), then the rest; the caller takes row k - 1's
 * logits and streams from the same forward; the PLE ring after row k - 1 too (q38cc_ple_x). 0: not taken here */
static int q38cc_snap_pre_begin(Model *m, int k) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || k < 1) return 0;   /* the states go up at the forward's start (q38cc_forward) */
    ch->ps_valid = 0; ch->ps_pre = 0; ch->ps_ple = 0; ch->ps_dev = 0;
    /* the copies on the card, down only when the snapshot is taken: written into page-locked RAM by the frame they took
     * 9.4 ms of a 1686-token prompt's (30 layers' 2.2 MB, Radeon 8060S) */
    if (!cc_reserve(&ch->psd, q38cc_snap_floats(ch, m) * 4, CC_DEV) || !cc_reserve(&ch->ps, q38cc_snap_floats(ch, m) * 4, CC_DOWN)) return 0;
    g_q38cc_snap_k = k;
    return 1;
}
/* 1 when every DeltaNet layer's state went into ps where the snapshot stops (then q38cc_snap_take's, as q38cc_snap_down's) */
static int q38cc_snap_pre_end(Model *m) {
    g_q38cc_snap_k = 0;
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch) return 0;
    int nd = 0;
    for (int i = 0; i < m->c.layers; i++) nd += !m->c.is_attn[i];
    ch->ps_valid = ch->ok && !ch->failed && ch->dn_where == Q38CC_DEV && ch->ps_pre == nd && (!(ch->ple_ring && m->PLE_conv_state) || ch->ps_ple);
    ch->ps_dev = ch->ps_valid;
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] in-pass snapshot: %d of %d DeltaNet layers, PLE ring %d of %d, chain %s\n", ch->ps_pre, nd, ch->ps_ple,
                !!(ch->ple_ring && m->PLE_conv_state), ch->ok && !ch->failed ? "ok" : "failed");
    ch->ps_pre = 0; ch->ps_ple = 0;
    return ch->ps_valid;
}
/* row r of a forward's streams, from the card where they wait there (q38cc_streams_lazy) */
static int q38cc_stream_row(Model *m, const float *streams, int r, float *out) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    const int W = m->c.hc_width;
    const float *src = streams + (size_t)r * W;
    if (ch && ch->lz_h && src >= ch->lz_h && src + W <= ch->lz_h + (size_t)ch->lz_n * W)
        return !cc_lost() && cc_read(ch->hyper_all, (size_t)(src - ch->lz_h), out, (size_t)W * 4);
    memcpy(out, src, (size_t)W * 4);
    return 1;
}
/* the chain takes a prompt of n rows in one chunk: a served prompt's stop lands before it or not
 * at all (q38cc_forward checks it between chunks), so its state needs no copy to come back to */
static int q38cc_one_chunk(Model *m, int n) {
    const Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    return ch && ch->ok && !ch->failed && !ch->park && n <= q38cc_rows_for_card(ch->dev);
}
/* a served prompt longer than a call (q38_serve_prefill's segments): the K/V mirrors grown for all of it before its first
 * call, so the call that crosses their capacity does not read every row before it up from the host again (Qwen4-35B-A3B,
 * an 88k-token prompt in calls of 65536 rows: 11 layers' 65536 rows, 2.6 GB, up again in its second). Q38_KV_HINT=0: as
 * each call needs them */
static void q38cc_kv_hint(Model *m, int need) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_KV_HINT"); on = !(e && *e == '0'); }
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!on || !ch || !ch->ok || ch->failed || ch->park || ch->conv || g_q38_mux_slots > 1 || cc_lost() || need <= ch->cap) return;
    /* the capacity the calls' growths would end at (q38cc_mirror's steps), not the prompt's own: its answer's tokens
     * would grow them again at once (8 GB: 87936 positions, then 131072 at the first token, every row up again) */
    long long w = ch->cap > 0 ? ch->cap : q38cc_kv_start(m);
    if (w < 1) w = 1;
    while (w < need && w < m->kv_cap) w = w < 262144 ? 2 * w : w + (w / 4 + 63) / 64 * 64;
    if (w > m->kv_cap) w = m->kv_cap;
    /* only where the card's free memory holds them beside a GiB: an 8 GB card's growth takes the experts' arena, which a
     * first call then ran without (an 88k-token prompt 1.2 s slower in its layers' first passes); its mirrors in pages
     * keep their rows through a growth (q38cc_push_kvq) */
    if (ch->kpg) return;
    const Cfg *c = &m->c;
    int n_attn = 0;
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) n_attn += q38cc_attn_at(c, i);
    const size_t nb = (size_t)w / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1, dc = q38cc_kv_dcap(ch, (size_t)w);
    const size_t per = q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, dc, 0) + q38cc_kv_mirror_bytes(ch->kvq, ch->kvh, c, dc, 1) +
                       (size_t)c->idx_dim * (ch->kvq ? nb : (size_t)w) * 4;
    const size_t rbx = ch->kvq ? 2 * (size_t)c->kv_heads * (size_t)w * c->head_dim * 2 : 0;
    size_t fr = 0, tot = 0;
    if (!coli_cuda_mem_info(ch->dev, &fr, &tot) || fr < (size_t)n_attn * per + rbx + ((size_t)1 << 30)) return;
    (void)q38cc_mirror(ch, m, (int)w);
}
static void q38cc_host_wrote(Model *m, int zero) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok) return;
    ch->dn_where = Q38CC_HOST; ch->host_zero = zero; ch->snap_valid = 0;
    if (zero) q38cc_hkv_cut(ch, m, 0);   /* a reset: no rows left (a state's restore keeps the K and V as they are) */
}
static void q38cc_cpu_step(Model *m, int pos_base) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok) return;
    q38cc_host_kv_upto(m, pos_base);   /* the CPU's attention reads the rows before its own */
    if (!q38cc_sync_one(m, ch)) { q38cc_recover(m, m->kv_len); return; }
    ch->dn_where = Q38CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    int R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
        if (ch->kh_keep[i] > pos_base) ch->kh_keep[i] = pos_base;
        if (ch->pk_valid[i] > pos_base / R) ch->pk_valid[i] = pos_base / R;
    }
}
static void q38cc_rollback(Model *m, int slot, int len) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok) return;
    int R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    ch->kq_layer = ch->kc_layer = -1;
    q38cc_hkv_cut(ch, m, len);
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->kv_valid[i] > len) ch->kv_valid[i] = len;
        if (ch->kh_keep[i] > len) ch->kh_keep[i] = len;
        if (ch->pk_valid[i] > len / R) ch->pk_valid[i] = len / R;
    }
    if (slot < 0 || slot >= ch->snap_valid || ch->dn_where != Q38CC_DEV) { ch->snap_valid = 0; return; }
    for (int i = 0; i < m->c.layers; i++) {
        if (m->c.is_attn[i]) continue;
        CcBuf *t = ch->rec[i]; ch->rec[i] = ch->rec_snap[slot][i]; ch->rec_snap[slot][i] = t;
        t = ch->ring[i]; ch->ring[i] = ch->ring_snap[slot][i]; ch->ring_snap[slot][i] = t;
    }
    if (ch->ple_ring) { int t = ch->ple_slot[0]; ch->ple_slot[0] = ch->ple_slot[1 + slot]; ch->ple_slot[1 + slot] = t; }
    ch->snap_valid = 0;
}
static int q38cc_spec_slots(Q38CChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int L = c->layers;
    if (rows > Q38_SPEC_SNAPS) rows = Q38_SPEC_SNAPS;
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int sl = ch->snap_slots; sl < rows; sl++) {
        if (!ch->rec_snap[sl] && !(ch->rec_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        if (!ch->ring_snap[sl] && !(ch->ring_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        for (int i = 0; i < L; i++) {
            if (c->is_attn[i]) continue;
            if (!ch->rec_snap[sl][i] && !(ch->rec_snap[sl][i] = cc_buf(nr * 4, CC_DEV))) return 0;
            if (!ch->ring_snap[sl][i] && !(ch->ring_snap[sl][i] = cc_buf(nc * 4, CC_DEV))) return 0;
        }
        ch->snap_slots = sl + 1;
    }
    if (ch->ple_ring && ch->ple_nslots < rows + 1) {
        size_t pc = q38cc_ple_cells(c);
        CcBuf *nb = cc_buf((size_t)Q38_SPEC_ROWS * pc * 4, CC_DEV);
        if (!nb) return 0;
        if (!cc_begin() || !cc_copy(nb, 0, ch->ple_ring, (size_t)ch->ple_slot[0] * pc, pc) || !cc_submit(1)) { cc_free(nb); return 0; }
        cc_free(ch->ple_ring);
        ch->ple_ring = nb; ch->ple_nslots = Q38_SPEC_ROWS;
        for (int r = 0; r < Q38_SPEC_ROWS; r++) ch->ple_slot[r] = r;
        ch->snap_valid = 0;
    }
    return 1;
}
/* q38cc_push_kv for a 4-bit cache: the host's K/V rows up in pieces (kq_uk, kq_uv), rotated and quantized there (CcKvq
 * mode 0); the pooled keys of the blocks they complete from the host's index keys, pooled as the host pools them
 * (q38_rms0, q38_rope_pos: the device's own pooling of a step's blocks is the same arithmetic), and the ring the rows of
 * the block in progress */
/* layer i's 4-bit mirrors' op p: on the card's mirrors, or in pages (the host's whole cache and the card's pool, p's cap the
 * host's capacity); a gather in pages first brings the pages its lists select into the pool (mode 5) */
static int q38cc_kvq_at(Q38CChain *ch, Model *m, int i, CcBuf *a, CcBuf *b, CcBuf *kh, CcBuf *vh, CcBuf *sel, CcBuf *sel2, CcKvq p) {
    if (!ch->kpg || p.mode > 2) return cc_kvq(a, b, ch->kc[i], ch->vc[i], kh, vh, sel, sel2, &p);
    if (m->kv_cap > ch->kpg_cap) { fprintf(stderr, "[chain] qwen38: a context of %d positions past the paged mirrors' %d\n", m->kv_cap, ch->kpg_cap); return 0; }
    p.cap = ch->kpg_cap;   /* the host rows' stride: the positions they were sized for */
    if (ch->kpg_dirty[i]) {
        CcKvq r; memset(&r, 0, sizeof r); r.mode = 6;   /* the page table emptied */
        if (!cc_kvqp(NULL, NULL, NULL, NULL, NULL, NULL, ch->kpt[i], NULL, NULL, NULL, NULL, &r, &ch->kpg_g)) return 0;
        ch->kpg_dirty[i] = 0;
    }
    if (p.mode == 1) {
        CcKvq r = p; r.mode = 5;
        if (!cc_kvqp(NULL, NULL, ch->kc[i], ch->vc[i], ch->hkc[i], ch->hvc[i], ch->kpt[i], NULL, NULL, sel, NULL, &r, &ch->kpg_g)) return 0;
        ch->kp_resolves++;
    }
    return cc_kvqp(a, b, ch->kc[i], ch->vc[i], ch->hkc[i], ch->hvc[i], ch->kpt[i], kh, vh, sel, sel2, &p, &ch->kpg_g);
}
static int q38cc_push_kvq(Q38CChain *ch, Model *m, int i, int pos_base) {
    Cfg *c = &m->c; const int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, R = c->idx_ratio > 0 ? c->idx_ratio : 1;
    if (ch->pk_valid[i] > pos_base / R) ch->pk_valid[i] = pos_base / R;   /* blocks this step rewrites */
    if (ch->kv_valid[i] >= pos_base) return 1;
    if (ch->kq_layer == i) ch->kq_layer = -1;
    if (ch->kc_layer == i) ch->kc_layer = -1;
    const int t0 = ch->kv_valid[i], P = Q38CC_KVQ_UP;
    /* rows a growth of the mirrors in pages left in the host's pages (q38cc_mirror): their codes are there (the same the
     * rows' own frames wrote), only their pooled keys and the ring again. An 8 GB card, an 88k-token prompt's second
     * call: 65536 rows of 11 layers not coded again, 0.9 s */
    int tc = t0;
    if (ch->kpg && ch->kh_keep[i] > t0) { tc = ch->kh_keep[i] < pos_base ? ch->kh_keep[i] : pos_base; ch->kh_kept += (unsigned long long)(tc - t0); }
    ch->kh_keep[i] = 0;
    if (i < c->layers && ch->hkv_lo && ch->hkv_hi[i] > ch->hkv_lo[i] && tc < pos_base && ch->hkv_hi[i] > tc) {   /* rows the host left to the codes */
        if (!cc_lost()) cc_finish();
        const int a = ch->hkv_lo[i] > tc ? ch->hkv_lo[i] : tc, b = ch->hkv_hi[i] < pos_base ? ch->hkv_hi[i] : pos_base;
        q38cc_hkv_decode(ch, m, i, a, b);
        if (a <= ch->hkv_lo[i]) ch->hkv_lo[i] = b; else if (b >= ch->hkv_hi[i]) ch->hkv_hi[i] = a;
        else { q38cc_hkv_decode(ch, m, i, b, ch->hkv_hi[i]); ch->hkv_hi[i] = a; }
        if (ch->hkv_hi[i] <= ch->hkv_lo[i]) ch->hkv_lo[i] = ch->hkv_hi[i] = 0;
    }
    const size_t ub = (size_t)P * KVH * D * 4;
    float *hk = (float *)malloc(ub), *hv = (float *)malloc(ub);
    int ok = hk && hv && cc_bytes(ch->kq_uk) >= ub && cc_bytes(ch->kq_uv) >= ub;   /* q38cc_kvq_bufs' */
    for (int t = tc; ok && t < pos_base; t += P) {
        const int n = pos_base - t < P ? pos_base - t : P;
        for (int h = 0; h < KVH; h++) {
            q38_kv_get(hk + (size_t)h * n * D, m->K[i], ((size_t)h * m->kv_cap + t) * D, (size_t)n * D);
            q38_kv_get(hv + (size_t)h * n * D, m->V[i], ((size_t)h * m->kv_cap + t) * D, (size_t)n * D);
        }
        const CcKvq kp = {0, D, KVH, ch->cap, n, 0, t, 0, 0, 0, D, n * D, 0, 0, ch->kvq, q38cc_kvq_vbits()};
        ok = cc_write(ch->kq_uk, 0, hk, (size_t)n * KVH * D * 4) && cc_write(ch->kq_uv, 0, hv, (size_t)n * KVH * D * 4) &&
             q38cc_kvq_at(ch, m, i, ch->kq_uk, ch->kq_uv, NULL, NULL, NULL, NULL, kp);
    }
    free(hk); free(hv);
    const int bA = ch->pk_valid[i] < t0 / R ? ch->pk_valid[i] : t0 / R, bB = pos_base / R;
    if (ok && bB > bA) {
        const Layer *l = &m->L[i];
        const float theta = i < c->layers ? c->theta : c->mtp_theta;
        float *pk = (float *)malloc((size_t)(bB - bA) * ID * sizeof(float));
        if (!pk) ok = 0;
        else {
            #pragma omp parallel for schedule(static)
            for (int b = bA; b < bB; b++) {
                float *pl = pk + (size_t)(b - bA) * ID;
                if (q38_ikp(m, i) && b < m->ikp_n[i]) { memcpy(pl, m->IKP[i] + (size_t)b * ID, (size_t)ID * sizeof(float)); continue; }
                memset(pl, 0, (size_t)ID * sizeof(float));
                for (int r = 0; r < R; r++) { const float *raw = m->IK[i] + (size_t)(b * R + r) * ID; for (int d = 0; d < ID; d++) pl[d] += raw[d] / R; }
                q38_rms0(pl, pl, l->idx_kn, ID, c->eps); q38_rope_pos(m, pl, ID, c->rotary_dim, b * R, theta);
            }
            ok = cc_write(ch->pk[i], (size_t)bA * ID, pk, (size_t)(bB - bA) * ID * sizeof(float));
            free(pk);
        }
    }
    for (int t = bB * R; ok && t < pos_base; t++)   /* the block in progress's rows into the ring */
        ok = cc_write(ch->ik[i], (size_t)(t % ch->ikw) * ID, m->IK[i] + (size_t)t * ID, (size_t)ID * sizeof(float));
    if (ok) { ch->kv_valid[i] = pos_base; ch->pk_valid[i] = bB; }
    return ok;
}
/* attention layer i's K/V and index-key rows the host has and the mirror lacks, up to pos_base */
static int q38cc_push_kv(Q38CChain *ch, Model *m, int i, int pos_base) {
    if (ch->kvq) return q38cc_push_kvq(ch, m, i, pos_base);
    Cfg *c = &m->c; int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, R = c->idx_ratio, ok = 1;
    if (ch->pk_valid[i] > pos_base / R) ch->pk_valid[i] = pos_base / R;   /* blocks this step rewrites */
    if (ch->kv_valid[i] >= pos_base) return 1;
    int t0 = ch->kv_valid[i], n = pos_base - t0;
    for (int h = 0; h < KVH && ok; h++) {
        size_t src = ((size_t)h * m->kv_cap + t0) * D, dst = ((size_t)h * ch->cap + t0) * D;
        ok = q38cc_kv_up(ch, ch->kc[i], dst, m->K[i], src, (size_t)n * D) && q38cc_kv_up(ch, ch->vc[i], dst, m->V[i], src, (size_t)n * D);
    }
    ok = ok && cc_write(ch->ik[i], (size_t)t0 * ID, m->IK[i] + (size_t)t0 * ID, (size_t)n * ID * 4);
    ch->kv_valid[i] = pos_base;
    if (ch->pk_valid[i] > t0 / R) ch->pk_valid[i] = t0 / R;
    return ok;
}
static int q38cc_push_state(Q38CChain *ch, Model *m, int pos_base) {
    Cfg *c = &m->c; int ok = 1;
    if (ch->dn_where == Q38CC_HOST) {
        size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
        for (int i = 0; i < c->layers && ok; i++) {
            if (c->is_attn[i]) continue;
            if (ch->host_zero) ok = cc_zero(ch->rec[i], 0, nr) && cc_zero(ch->ring[i], 0, nc);
            else ok = cc_write(ch->rec[i], 0, m->DN_rec[i], nr * 4) && cc_write(ch->ring[i], 0, m->DN_conv[i], nc * 4);
        }
        if (ok && ch->ple_ring && m->PLE_conv_state) {
            size_t pc = q38cc_ple_cells(c), off = (size_t)ch->ple_slot[0] * pc;
            ok = ch->host_zero ? cc_zero(ch->ple_ring, off, pc) : cc_write(ch->ple_ring, off, m->PLE_conv_state, pc * 4);
        }
        ch->dn_where = Q38CC_BOTH;
    }
    for (int i = 0; i < c->layers && ok; i++) if (c->is_attn[i]) ok = q38cc_push_kv(ch, m, i, pos_base);
    return ok;
}

/* ---- pieces ---------------------------------------------------------------------- */
static CcBuf *q38cc_hb(const Q38CChain *ch) { return ch->hyp ? ch->hyp : ch->hyper; }
static int q38cc_ho(const Q38CChain *ch, int W) { return ch->hyp ? ch->hoff * W : 0; }
/* Q38_HC_BF16 (on, coli_hip.dll's host): a prompt run layer by layer keeps its rows' streams in hyper_all as BF16 bits, a
 * float's top half rounded to nearest even as each op stores it, the ops' arithmetic in floats: half the bytes for the ops
 * that read and write them most, a chunk's apply and its next read's norm (apply_norm_rq, apply_norm_r) and the up
 * projection's mix (matmul_hcmix_r). The others (the first layer's read, the PLE layer's, the last layer's apply and the
 * final read, a chunk of 8 rows or fewer) take the chunk's rows into floats in hyf and back (q38cc_hw_in, q38cc_hw_out).
 * A 10675-token prompt on a Radeon 8060S 4.15 -> 4.08 s; the words of an answer may change, as BF16 rounds the streams */
static int q38cc_hc_bf16_on(void) {
#ifdef COLI_HIP_DLL
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HC_BF16"); on = !(e && *e == '0'); }
    return on;
#else
    return 0;
#endif
}
/* the chunk's streams (n rows at hoff) into floats in hyf, the ops then read and write those: 2 done, 1 nothing to do (the
 * streams floats, or already there), 0 failed */
static int q38cc_hw_in(Q38CChain *ch, int n, int W) {
    if (!ch->h16 || ch->hyp != ch->hyper_all) return 1;
    if (!ch->hyf || !cc_copy_h16(ch->hyf, 0, ch->hyper_all, (size_t)ch->hoff * W, (size_t)n * W, 0)) return 0;
    ch->hw_off = ch->hoff; ch->hw_n = n; ch->hyp = ch->hyf; ch->hoff = 0;
    return 2;
}
/* back from q38cc_hw_in's w (2: the rows in hyf), the floats into hyper_all's BF16 where the ops wrote them (back) */
static int q38cc_hw_out(Q38CChain *ch, int w, int W, int back) {
    if (w != 2) return 1;
    ch->hyp = ch->hyper_all; ch->hoff = ch->hw_off;
    return !back || cc_copy_h16(ch->hyper_all, (size_t)ch->hoff * W, ch->hyf, 0, (size_t)ch->hw_n * W, 1);
}
/* gr_read with the apply before it in its norm's launch (pe: the apply's ew, with a, b, cb, e): a decode step's or a
 * verify's rows (cc_apply_norm_q, the same bits as the apply then the norm); -1 where that was not taken and nothing was
 * launched (the caller's apply then q38cc_gr_read), else gr_read's own result */
static int q38cc_gr_read_x(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj,
                           const CcEw *pe, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e);
static int q38cc_hc_ronly_on(void) {   /* Q38_HC_RONLY=0: a prompt chunk's hn in floats */
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HC_RONLY"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_gr_read(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj) {
    return q38cc_gr_read_x(ch, m, g, norm_off, n, inj, NULL, NULL, NULL, NULL, NULL);
}
static int q38cc_apn_on(void) {   /* Q38_HC_APPLY_NORM=0: a prompt chunk's apply, then its next read's norm */
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HC_APPLY_NORM"); on = !(e && *e == '0'); }
    return on;
}
/* the halves where a chunk's f16 rows follow its n * C factors in one buffer (16 bytes aligned) */
static size_t q38cc_apn_xo(size_t factors) { return (2 * factors + 7) & ~(size_t)7; }
/* a read of rows their apply normed (apply_norm_r): down and inject from the f16 rows at half xo of X, the factors (at
 * float fo of X) into hn's start for the mix from the residual. 1 done, 0 failed, -1 not taken (what was launched the
 * full read writes again) */
/* a read's up projection and mix from down's rows in low before their HC_LOW: where the backend takes them, the HC_LOW as it
 * rounds them (cc_matmul_hcmix_lo, the same bits), else the ew then cc_matmul_hcmix_r. COLI_CUDA_HCMIX_LO=0: always apart */
static int q38cc_gr_upmix(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank;
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_HCMIX_LO"); on = !(e && *e == '0'); }
    if (on) {
        const int f = cc_matmul_hcmix_lo(q38cc_t(ch, &g->up), ch->low, q38cc_hb(ch), (size_t)q38cc_ho(ch, W), W, ch->hn, ch->prm, norm_off,
                                         1.f, 1, ch->mixed, n, H, C, (float)C);
        if (f >= 0) return f;
    }
    CcEw lo = {CC_EW_HC_LOW, n * R, R, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    if (!cc_ew(ch->low, ch->low, NULL, NULL, NULL, &lo)) return 0;
    return cc_matmul_hcmix_r(q38cc_t(ch, &g->up), ch->low, q38cc_hb(ch), (size_t)q38cc_ho(ch, W), W, ch->hn, ch->prm, norm_off,
                             1.f, 1, ch->mixed, n, H, C, (float)C);
}
static int q38cc_gr_read_h(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj, CcBuf *X, size_t fo, size_t xo) {
    Cfg *c = &m->c; const int C = c->hc_count;
    const int a0 = cc_matmul_h(q38cc_t(ch, &g->down), X, xo, ch->low, 0, n);
    if (a0 <= 0) return a0;
    const int a1 = inj ? cc_matmul_h(q38cc_t(ch, &g->inject), X, xo, inj, 0, n) : 1;
    if (a1 <= 0) return a1;
    CcEw ij = {CC_EW_HC_INJ, n * C, C, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    if (inj && !cc_ew(inj, inj, NULL, NULL, NULL, &ij)) return 0;
    if (X != ch->hn || fo) { if (!cc_copy(ch->hn, 0, X, fo, (size_t)n * C)) return 0; }
    return q38cc_gr_upmix(ch, m, g, norm_off, n);
}
/* the rest of a read whose apply wrote down's int8 tiles at byte xb of hn and inject's sums (cc_apply_norm_rq): down from
 * the tiles, then as q38cc_gr_read_h. 1 done, 0 failed */
static int q38cc_gr_read_q(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj, CcBuf *X, size_t fo, size_t xb,
                           CcBuf *is, size_t io) {
    Cfg *c = &m->c; const int C = c->hc_count;
    if (cc_matmul_q8t(q38cc_t(ch, &g->down), X, xb, ch->low, n) <= 0) return 0;
    /* the inject's sums where the apply left them, through their HC_INJ into inj in one launch (the copy and the ew's bits) */
    CcEw ij = {CC_EW_HC_INJ, n * C, C, C, 0, 1, 0, is ? (int)io : 0, 0, 0, 0, (float)C};
    if (inj && !cc_ew(inj, is ? is : inj, NULL, NULL, NULL, &ij)) return 0;
    if (X != ch->hn || fo) { if (!cc_copy(ch->hn, 0, X, fo, (size_t)n * C)) return 0; }
    return q38cc_gr_upmix(ch, m, g, norm_off, n) > 0;
}
/* a layer-major segment's chunk at hoff, n rows: its next read's norm (norm_off) already made by its apply (hns) */
static int q38cc_hns_has(const Q38CChain *ch, size_t norm_off, int n) {
    if (!ch->hns || ch->hyp != ch->hyper_all || ch->rows < 1 || ch->hoff % ch->rows) return 0;
    const int k = ch->hoff / ch->rows;
    return k >= 0 && k < 64 && ch->hns_tag[k] == (int)norm_off + 1 && ch->hns_n[k] == n;
}
static int q38cc_gr_read_x0(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj,
                            const CcEw *pe, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e);
/* BF16 streams (h16): a read whose norm the chunk's apply made reads them (the mix from hyper_all's BF16), any other (and
 * an apply before it, pe) from the chunk's floats in hyf, written back after an apply */
static int q38cc_gr_read_x(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj,
                           const CcEw *pe, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e) {
    if (!ch->h16 || ch->hyp != ch->hyper_all || (!pe && n > 8 && q38cc_hns_has(ch, norm_off, n)))
        return q38cc_gr_read_x0(ch, m, g, norm_off, n, inj, pe, a, b, cb, e);
    const int W = m->c.hc_width, w = q38cc_hw_in(ch, n, W);
    if (!w) return 0;
    const int r = q38cc_gr_read_x0(ch, m, g, norm_off, n, inj, pe, a, b, cb, e);
    return q38cc_hw_out(ch, w, W, pe && r > 0) ? r : 0;
}
static int q38cc_gr_read_x0(Q38CChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj,
                            const CcEw *pe, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank;
    CcNorm np = {n * C, H, C, q38cc_ho(ch, W), W, H, 0, W, H, (int)norm_off, C, CC_NORM_ADD1, c->eps, 1.f};
    /* a segment's chunk whose apply made this norm (q38cc_lm_apply): the read from its f16 rows and factors */
    if (!pe && n > 8 && q38cc_hns_has(ch, norm_off, n)) {
        const int k = ch->hoff / ch->rows;
        ch->hns_tag[k] = 0;
        if (ch->hns_q[k]) {   /* its apply wrote down's int8 tiles and inject's sums (cc_apply_norm_rq) */
            if (!q38cc_gr_read_q(ch, m, g, norm_off, n, inj, ch->hns, (size_t)ch->hoff * C, (ch->hns_xo + (size_t)ch->hoff * W) * 2,
                                 ch->hns_inj, (size_t)ch->hoff * C)) return 0;
            ch->hc_segn++; ch->hc_segq++;
            return 1;
        }
        const int h = q38cc_gr_read_h(ch, m, g, norm_off, n, inj, ch->hns, (size_t)ch->hoff * C, ch->hns_xo + (size_t)ch->hoff * W);
        if (h == 0) return 0;
        if (h > 0) { ch->hc_segn++; return 1; }
    }
    /* a prompt chunk's apply and this read's norm in one pass (cc_apply_norm_r): the factors at hn's start, the f16 rows
     * after them, the read from those (q38cc_gr_read_h); the rows' read as below where that is not taken */
    if (pe && n > 8) {
        const size_t xo = q38cc_apn_xo((size_t)n * C);
        if (!q38cc_hc_ronly_on() || !q38cc_apn_on() || (xo + (size_t)n * W) * 2 > cc_bytes(ch->hn)) return -1;
        if (n >= 96) {   /* the apply and norm writing down's int8 tiles and inject's sums, no f16 rows (cc_apply_norm_rq) */
            const int q = cc_apply_norm_rq(q38cc_hb(ch), a, b, cb, e, pe, ch->prm, &np, ch->hn, 0, q38cc_t(ch, &g->down), ch->hn, xo * 2,
                                           inj ? q38cc_t(ch, &g->inject) : NULL, inj, 0);
            if (q == 0) return 0;
            if (q > 0) {
                if (!q38cc_gr_read_q(ch, m, g, norm_off, n, inj, ch->hn, 0, xo * 2, NULL, 0)) return 0;
                ch->hc_apn++; ch->hc_apq++;
                return 1;
            }
        }
        const int r = cc_apply_norm_r(q38cc_hb(ch), a, b, cb, e, pe, ch->prm, &np, ch->hn, 0, ch->hn, xo);
        if (r <= 0) return r;
        const int h = q38cc_gr_read_h(ch, m, g, norm_off, n, inj, ch->hn, 0, xo);
        if (h == 0) return 0;
        if (h > 0) { ch->hc_apn++; return 1; }
        pe = NULL;   /* the apply done: the read as below */
    }
    int pq = 0;   /* the apply and the norm (and hn's codes) done in one launch */
    if (pe) {
        if (n > 8) return -1;
        pq = cc_apply_norm_q(q38cc_hb(ch), a, b, cb, e, pe, ch->prm, ch->hn, &np);
        if (pq <= 0) return pq;
        ch->apply_norms++;
    }
    CcEw lo = {CC_EW_HC_LOW, n * R, R, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    CcEw mx = {CC_EW_HC_MIX, n * H, H, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    /* down and inject read the same rows of hn: one launch where the backend takes them, their HC_LOW and HC_INJ in
     * its epilogue (cc_matmul_n_ew: the same bits as the matmuls then the ops) */
    CcEw ij = {CC_EW_HC_INJ, n * C, C, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    ColiCudaTensor *hw[2] = {q38cc_t(ch, &g->down), inj ? q38cc_t(ch, &g->inject) : NULL};
    CcBuf *hy[2] = {ch->low, inj};
    const size_t hyo[2] = {0, 0};
    const CcEw *hew[2] = {&lo, inj ? &ij : NULL};
    /* a prompt chunk's rows with hn never in floats (Q38_HC_RONLY): the norm writes its factors (r a row and stream, at
     * hn's start) and hn's f16 copy, down's and inject's GEMMs read the copy, the up projection's mix each value of hn
     * from the residual as the norm makes it (the same bits). Where a part is not taken, the whole read as below */
    if (!pq && n > 8 && q38cc_hc_ronly_on()) {
        const int nr = cc_norm_r(q38cc_hb(ch), ch->prm, ch->hn, &np);
        if (nr == 0) return 0;
        if (nr > 0) {
            const int a0 = cc_matmul_pub(hw[0], ch->hn, ch->low, 0, n), a1 = a0 > 0 && inj ? cc_matmul_pub(hw[1], ch->hn, inj, 0, n) : 1;
            if (a0 == 0 || a1 == 0) return 0;
            if (a0 > 0 && a1 > 0) {
                if (!cc_ew(ch->low, ch->low, NULL, NULL, NULL, &lo) || (inj && !cc_ew(inj, inj, NULL, NULL, NULL, &ij))) return 0;
                const int f = cc_matmul_hcmix_r(q38cc_t(ch, &g->up), ch->low, q38cc_hb(ch), (size_t)q38cc_ho(ch, W), W, ch->hn, ch->prm, norm_off,
                                                np.post, (np.flags & CC_NORM_ADD1) != 0, ch->mixed, n, H, C, (float)C);
                if (f == 0) return 0;
                if (f > 0) { ch->hc_ronly++; return 1; }
            }
        }
    }
    /* a prompt chunk's rows: the norm writes hn's f16 copy for down's and inject's GEMMs (cc_norm_half), which follow it
     * at once, then their HC_LOW and HC_INJ (matmul_multi's fallback order: the same bits) */
    const int nh = n > 8 ? cc_norm_half(q38cc_hb(ch), ch->prm, ch->hn, &np) : -1;
    int ok;
    if (pq) ok = cc_matmul_n_ew(hw, inj ? 2 : 1, ch->hn, 0, hy, hyo, n, hew);
    else if (nh == 0) ok = 0;
    else if (nh > 0) ok = cc_matmul(hw[0], ch->hn, 0, ch->low, 0, n) && (!inj || cc_matmul(hw[1], ch->hn, 0, inj, 0, n)) &&
                          cc_ew(ch->low, ch->low, NULL, NULL, NULL, &lo) && (!inj || cc_ew(inj, inj, NULL, NULL, NULL, &ij));
    else {   /* a decode step's or a verify's rows: the norm quantizes hn for the multi launch too (cc_norm_q), else cc_norm */
        const int nq = cc_norm_q(q38cc_hb(ch), ch->prm, ch->hn, &np);
        ok = nq != 0 && (nq > 0 || cc_norm(q38cc_hb(ch), ch->prm, ch->hn, &np)) && cc_matmul_n_ew(hw, inj ? 2 : 1, ch->hn, 0, hy, hyo, n, hew);
    }
    /* the up projection and the mix in one pass where the backend takes them (cc_matmul_hcmix: the same
     * bits, the product's n rows of W never written), else the two ops */
    const int fused = ok ? cc_matmul_hcmix(q38cc_t(ch, &g->up), ch->low, 0, ch->hn, ch->mixed, n, H, C, (float)C) : 0;
    if (fused == 0) ok = 0;
    else if (fused < 0) ok = cc_matmul(q38cc_t(ch, &g->up), ch->low, 0, ch->mix, 0, n) && cc_ew(ch->mixed, ch->mix, ch->hn, NULL, NULL, &mx);
    return ok;
}
static int q38cc_gr_apply(Q38CChain *ch, Model *m, CcBuf *inj, int n) {
    Cfg *c = &m->c;
    const int w = q38cc_hw_in(ch, n, c->hc_width);   /* BF16 streams: the apply on the chunk's floats */
    if (!w) return 0;
    CcEw ap = {CC_EW_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 0, 1, q38cc_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    return cc_ew(q38cc_hb(ch), inj, ch->blk, NULL, NULL, &ap) && q38cc_hw_out(ch, w, c->hc_width, 1);
}
/* gr_apply (inj_ap) then gr_read of g: one launch for the apply and the norm where the backend takes it */
static int q38cc_apply_read(Q38CChain *ch, Model *m, CcBuf *inj_ap, GatedResidual *g, size_t norm_off, int n, CcBuf *inj) {
    Cfg *c = &m->c;
    CcEw ap = {CC_EW_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 0, 1, q38cc_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    const int r = q38cc_gr_read_x(ch, m, g, norm_off, n, inj, &ap, inj_ap, ch->blk, NULL, NULL);
    if (r >= 0) return r;
    return q38cc_gr_apply(ch, m, inj_ap, n) && q38cc_gr_read(ch, m, g, norm_off, n, inj);
}
static int q38cc_side_on(void);
/* a prompt chunk's attention over mirrors in pages: the host's codes of positions 0 .. pb + n - 1 (those since layer i's
 * last chunk: kc_layer, kc_upto) copied up into kq_rk and kq_rv laid out as a kvq cache of ch->cap positions (the room
 * the float16 copies of the positions take holds them: 4 or 8 bits against 16), then cc_attn_q over them. An 88K
 * prompt's chunks on an 8 GB card read their positions in float16 (cc_attn_f2) in 12.1 s of attention, 7.1 s the
 * codes on a card that holds the mirrors whole. 1 done, 0 failed, -1 not taken (nothing launched) */
static int q38cc_kc_attn(Q38CChain *ch, Model *m, int i, int n, int pb, const CcAttn *at0) {
    Cfg *c = &m->c; const int KVH = c->kv_heads, kb = ch->kvq, vb = q38cc_kvq_vbits(), capc = ch->cap, hc = ch->kpg_cap;
    if (kb == 16 || vb == 16 || pb + n > capc || pb + n > hc || !ch->hkc[i] || !ch->hvc[i] ||
        cc_bytes(ch->kq_rk) < cc_kvq_bytes(KVH, capc, 256, kb) || cc_bytes(ch->kq_rv) < cc_kvq_bytes(KVH, capc, 256, vb)) return -1;
    CcAttn at = *at0; at.cap = capc;
    if (!cc_attn_q_ready()) return -1;
    const int from = ch->kc_layer == i && ch->kc_upto <= pb ? ch->kc_upto : 0, cnt = pb + n - from;
    ch->kq_layer = -1;   /* the float16 copies the buffers held */
    ch->kc_layer = -1;
    int ok = 1;
    for (int kv = 0; ok && kv < 2; kv++) {
        const int bits = kv ? vb : kb;
        const size_t rowb = (size_t)256 * bits / 8, ds = cc_kvq_scales_at(KVH, capc, 256, bits), hs = cc_kvq_scales_at(KVH, hc, 256, bits);
        CcBuf *dst = kv ? ch->kq_rv : ch->kq_rk, *src = kv ? ch->hvc[i] : ch->hkc[i];
        for (int h = 0; ok && h < KVH; h++)
            ok = cc_copy(dst, ((size_t)h * capc + from) * rowb / 4, src, ((size_t)h * hc + from) * rowb / 4, (size_t)cnt * rowb / 4) &&
                 cc_copy(dst, (ds + ((size_t)h * capc + from) * 16) / 4, src, (hs + ((size_t)h * hc + from) * 16) / 4, (size_t)cnt * 16 / 4);
    }
    const int r = ok ? cc_attn_q(ch->q, ch->kq_rk, ch->kq_rv, ch->ctx, ch->sel, &at, kb, vb) : 0;
    if (r > 0) { ch->kc_layer = i; ch->kc_upto = pb + n; ch->kq_direct++; ch->kq_code_pos += (unsigned long long)cnt; }
    return r;
}
static int q38cc_kvd_async_on(void) {   /* Q38_KVD_ASYNC=0: K and V down on the frames' stream, the index keys after them */
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_KVD_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_kv_copy_down(CcBuf *dst, size_t doff, CcBuf *src, size_t n) {
    const int r = q38cc_kvd_async_on() ? cc_copy_down(dst, doff, src, 0, n) : -1;
    return r < 0 ? cc_copy(dst, doff, src, 0, n) : r;
}
/* the angles cc_norm_rope reads: cs is mapped host memory, and every head's segment of every attention layer read its row
 * over PCIe; up to 8 rows are copied to the card once, by the first layer that needs them after cs was filled (csd_n = 0) */
static CcBuf *q38cc_cs(Q38CChain *ch, int n, int half) {
    if (n > 8 || half < 1) return ch->cs;
    if (ch->csd_of != ch->cs || ch->csd_n < n) {
        if (!cc_copy(ch->csd, 0, ch->cs, 0, (size_t)n * half * 2)) return NULL;
        ch->csd_of = ch->cs; ch->csd_n = n;
    }
    return ch->csd;
}
/* kvonly: the rows leave only their K and V rows, the index keys and the pooled blocks (a prompt's MTP head rows before its
 * last ones: nothing reads their attention): no selections, no queries' norm and rope, no attention, no output */
static int q38cc_attention_x(Q38CChain *ch, Model *m, Layer *l, int i, int n, int pb, int kvonly);
static int q38cc_attention(Q38CChain *ch, Model *m, Layer *l, int i, int n, int pb) { return q38cc_attention_x(ch, m, l, i, n, pb, 0); }
static int q38cc_attention_x(Q38CChain *ch, Model *m, Layer *l, int i, int n, int pb, int kvonly) {
    Cfg *c = &m->c;
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, kvo = KVH * D, qo = QH * 2 * D, half = c->rotary_dim / 2;
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, ipw = (IQ + 1) * ID;
    ColiCudaTensor *aw[3] = {q38cc_t(ch, &l->q), q38cc_t(ch, &l->k), q38cc_t(ch, &l->v)};   /* one launch where taken */
    CcBuf *ay[3] = {ch->q, ch->k, ch->v};
    const size_t ayo[3] = {0, 0, 0};
    CcNorm kn = {n * KVH, D, KVH, 0, kvo, D, 0, kvo, D, (int)ch->o_kn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm qn = {n * QH, D, QH, 0, qo, 2 * D, 0, qo, 2 * D, (int)ch->o_qn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm in = {n * IQ, ID, IQ, 0, ipw, ID, 0, ipw, ID, (int)ch->o_iqn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcRope rk = {n * KVH, KVH, 0, kvo, D, half, 0, 2 * half}, rq = {n * QH, QH, 0, qo, 2 * D, half, 0, 2 * half};
    CcRope ri_ = {n * IQ, IQ, 0, ipw, ID, half, 0, 2 * half};
    CcRegion *rg = malloc(sizeof *rg * (size_t)n * (KVH > 1 ? KVH : 1));
    CcRegion *ri = malloc(sizeof *ri * (size_t)n);
    if (!rg || !ri) { free(rg); free(ri); return 0; }
    for (int s = 0; s < n; s++) {
        for (int h = 0; h < KVH; h++)
            rg[s * KVH + h] = (CcRegion){((size_t)h * ch->cap + pb + s) * D, (size_t)s * kvo + (size_t)h * D, (size_t)D};
        ri[s] = (CcRegion){(size_t)(ch->kvq ? (pb + s) % ch->ikw : pb + s) * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
    }
    /* the indexer's half: its query and key rows, the key rows into the mirror, the pooled keys of the blocks this step
     * completes and the rows' selections; on a branch of its own beside the queries, keys and values where the chain
     * has one (COLI_CUDA_CHAIN_SIDE: it reads mixed, writes ip, ik, pk, qsc and sel, which the other half leaves) */
    int nb = (pb + n) / R, b0 = ch->pk_valid[i];
    if (ch->kvq && (b0 * R > pb || pb + n - b0 * R > ch->ikw)) {   /* the ring holds the rows from the first block to pool */
        fprintf(stderr, "[chain] qwen38: %d rows at %d past the index keys' ring (%d rows from block %d)\n", n, pb, ch->ikw, b0);
        free(rg); free(ri); return 0;
    }
    if (nb > b0 && half) {   /* the blocks' angles, the host's (pcs) */
        float *pc = (float *)cc_ptr(ch->pcs);
        for (int b = b0; b < nb; b++) for (int j = 0; j < half; j++) {
            /* the head's own base; a picture's 3D position for a layer's block (q38_rope_at, the head drafts none for it) */
            float ang = (i < c->layers ? q38_rope_at(m, b * R, j) : (float)(b * R)) / powf(i < c->layers ? c->theta : c->mtp_theta, (float)(2 * j) / c->rotary_dim);
            pc[((b - b0) * half + j) * 2] = cosf(ang); pc[((b - b0) * half + j) * 2 + 1] = sinf(ang);
        }
    }
    /* the stride the capacity's blocks, the rows at once what this lane's scores hold at it (lanes swap their qsc) */
    const int nbmax = ch->cap / (R > 0 ? R : 1) + 1;
    int sr = (int)(cc_bytes(ch->qsc) / 4 / (2 * (size_t)nbmax));
    if (sr > n) sr = n;
    if (sr < 1) { free(rg); free(ri); return 0; }
    CcBuf *cs = q38cc_cs(ch, n, half);   /* before the branch below: both halves read it */
    if (!cs) { free(rg); free(ri); return 0; }
    const int side = n <= 8 && q38cc_side_on() && cc_side_begin();   /* a decode step's or a verify's rows: a prompt's GEMMs fill the card */
    /* each norm and its rope in one launch (cc_norm_rope, the same bits): a decode step's or a verify's rows, and a prompt
     * chunk's where the heads are 256 values or fewer (its warp a head; a block a head for the prompt's thousands of them
     * was slower than cc_norm's warps then cc_rope) */
    const int nrope = half && (n <= 8 || (D <= 256 && ID <= 256));
    int ok = cc_matmul(q38cc_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n);
    if (ok) {
        const int nr = nrope ? cc_norm_rope(ch->ip, ch->prm, ch->ip, &in, cs, &ri_, 0) : -1;
        ok = nr != 0 && (nr > 0 || (cc_norm(ch->ip, ch->prm, ch->ip, &in) && (!half || cc_rope(ch->ip, cs, &ri_))));
    }
    ok = ok && cc_copy_regions(ch->ik[i], ch->ip, ri, n);
    if (ok && nb > b0 && ch->kvq) {   /* the ring's rows: a call a pass of the ring, each with its blocks' angles in pcs */
        for (int b = b0; ok && b < nb;) {
            const int k = b * R / ch->ikw, be = (k + 1) * (ch->ikw / R) < nb ? (k + 1) * (ch->ikw / R) : nb;
            CcQsa pp = {0, ID, R, b, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, -k * ch->ikw * ID, (int)ch->o_ikn[i], 0, be - b, 0,
                        (b - b0) * 2 * half};
            ok = cc_qsa(ch->ik[i], ch->prm, ch->pk[i], ch->pcs, NULL, NULL, &pp);
            b = be;
        }
        ch->pk_valid[i] = nb;
    } else if (ok && nb > b0) {
        CcQsa pp = {0, ID, R, b0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, nb - b0, 0, 0};
        ok = cc_qsa(ch->ik[i], ch->prm, ch->pk[i], ch->pcs, NULL, NULL, &pp);
        ch->pk_valid[i] = nb;
    }
    for (int r0 = 0; ok && !kvonly && r0 < n; r0 += sr) {   /* q38cc_qsa_rows of them at once over the same scores (qsc) */
        const int rn = n - r0 < sr ? n - r0 : sr;
        CcQsa ps = {1, ID, R, 0, 0, rn, pb + r0, c->idx_budget, IQ, r0 * ipw, ipw, nbmax, q38cc_selrow(c), c->eps, 0, 0, 0, 0,
                    r0 * q38cc_selrow(c), 0};
        ok = cc_qsa(ch->ip, NULL, ch->pk[i], NULL, ch->qsc, ch->sel, &ps);
    }
    if (side) ok = cc_side_end() && ok;
    /* the queries, keys and values: K and V as every backend keeps them (float16), into the device caches and the host's */
    ok = ok && cc_matmul_n(aw, 3, ch->mixed, 0, ay, ayo, n);
    const int kv16 = q38_kv16();
    int krope = -1, qrope = -1;   /* k's norm, rope (and float16 rounding) in one launch, q's norm and rope in another */
    /* a 4-bit cache's queries rotated in the same launch (cc_norm_rope's 2; kvq's mode 3 otherwise). COLI_CUDA_QROT_FUSE=0:
     * the rotation apart */
    static int qrf = -1;
    if (qrf < 0) { const char *e = getenv("COLI_CUDA_QROT_FUSE"); qrf = !(e && *e == '0'); }
    int qrot = 0;
    if (ok && nrope) {
        krope = cc_norm_rope(ch->k, ch->prm, ch->k, &kn, cs, &rk, kv16);
        if (krope > 0 && !kvonly && qrf && ch->kvq && D == 256) {
            qrope = cc_norm_rope(ch->q, ch->prm, ch->q, &qn, cs, &rq, 2);
            qrot = qrope > 0;
            if (qrope < 0) qrope = cc_norm_rope(ch->q, ch->prm, ch->q, &qn, cs, &rq, 0);
        } else if (krope > 0) qrope = kvonly ? 1 : cc_norm_rope(ch->q, ch->prm, ch->q, &qn, cs, &rq, 0);
        if (krope == 0 || qrope == 0) ok = 0;
        if (krope > 0) ch->norm_ropes += qrope > 0 ? 2 : 1;
    }
    if (kvonly && krope <= 0) qrope = 1;
    ok = ok && (krope > 0 || cc_norm(ch->k, ch->prm, ch->k, &kn)) && (qrope > 0 || cc_norm(ch->q, ch->prm, ch->q, &qn)) &&
         (!half || ((krope > 0 || cc_rope(ch->k, cs, &rk)) && (qrope > 0 || cc_rope(ch->q, cs, &rq))));
    CcEw r16 = {CC_EW_F16, n * kvo, kvo, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    if (ok && kv16 && krope <= 0) ok = cc_ew(ch->k, ch->k, NULL, NULL, NULL, &r16);   /* k's rounding where its rope's launch did not */
    size_t ko = (size_t)ch->attn_ord[i] * q38cc_kv_stride(ch, c);
    /* index keys back, compact: one copy over the rows (a copy a row filled the driver's queue while a hybrid layer before
     * held the stream, and the host waited on it before serving that layer) */
    for (int s = 0; s < n; s++) ri[s] = (CcRegion){ko + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
    int kst = -1;   /* a decode step's or a verify's rows: v's rounding and the six copies in one launch (cc_kv_store), after the join */
    if (ok && n <= 8) {
        ok = cc_side_join();
        kst = ok ? cc_kv_store(ch->k, ch->v, ch->kc[i], ch->vc[i], ch->kvh, rg, ch->kvq ? 0 : n * KVH, ch->kvd, ko,
                               ko + (size_t)ch->rows * kvo, (size_t)n * kvo, ch->ip, ri, n, kv16) : -1;
        if (kst == 0) ok = 0;
        if (kst > 0) ch->kv_stores++;
    }
    const CcKvq kput = {0, D, KVH, ch->cap, n, QH, pb, 0, 0, 0, kvo, D, 0, 0, ch->kvq, q38cc_kvq_vbits()};   /* a 4-bit cache's rows (after v's rounding) */
    if (ok && kst > 0 && ch->kvq) ok = q38cc_kvq_at(ch, m, i, ch->k, ch->v, NULL, NULL, NULL, NULL, kput);
    if (ok && kst < 0) {
        ok = (!kv16 || cc_ew(ch->v, ch->v, NULL, NULL, NULL, &r16)) &&
             (ch->kvq ? q38cc_kvq_at(ch, m, i, ch->k, ch->v, NULL, NULL, NULL, NULL, kput)
              : ch->kvh ? cc_copy_regions_h(ch->kc[i], ch->k, rg, n * KVH) && cc_copy_regions_h(ch->vc[i], ch->v, rg, n * KVH)
                        : cc_copy_regions(ch->kc[i], ch->k, rg, n * KVH) && cc_copy_regions(ch->vc[i], ch->v, rg, n * KVH)) &&
             /* a prompt chunk's: the index keys into kvd first, then K and V down on the readbacks' stream (cc_copy_down)
              * beside the next kernels; on the frames' stream they held it 0.6 ms each (an 88k-token prompt: 312 of them) */
             (!q38cc_kvd_async_on() || (cc_side_join() && cc_copy_regions(ch->kvd, ch->ip, ri, n))) &&
             q38cc_kv_copy_down(ch->kvd, ko, ch->k, (size_t)n * kvo) &&
             q38cc_kv_copy_down(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, (size_t)n * kvo) &&
             (q38cc_kvd_async_on() || (cc_side_join() && cc_copy_regions(ch->kvd, ch->ip, ri, n)));
    }
    free(rg); free(ri);
    if (!ok) return 0;
    if (kvonly) { ch->kq_layer = ch->kc_layer = -1; return 1; }   /* the copies of a layer's positions: this one's changed */
    CcAttn at = {n, QH, KVH, D, pb, ch->cap, 0, qo, 2 * D, D, qo, 2 * D, 1, 0, QH * D, 0, q38cc_selrow(c),
                 1.f / sqrtf((float)D), 0, 0};
    if (ch->kvq) {
        /* a 4-bit cache: the queries rotated as the keys were, the attention over float16 copies of what the rows read (a
         * step's selected rows, or a prompt chunk's positions up to its last, layer i's kept from its last chunk), its
         * output rotated back and gated (the gate reads the unrotated output) */
        const CcKvq qr = {3, D, KVH, ch->cap, n, QH, pb, 0, 0, 0, qo, 2 * D, D, QH * D, ch->kvq, q38cc_kvq_vbits()};
        int qd = -1, ort = 0;
        ok = qrot || cc_kvq(ch->q, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &qr);
        at.has_gate = 0;
        if (ok && n <= 8 && !ch->kpg && (qd = cc_attn_q(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->sel, &at, ch->kvq, q38cc_kvq_vbits())) >= 0) {
            ok = qd;   /* a step's selected rows read as codes (cc_attn_q's decode form): no float16 copies of them */
            ch->kq_direct++;
        } else if (ok && n <= 8) {
            const int lmax = q38cc_selrow(c) - 1;
            const CcKvq g = {1, D, KVH, ch->cap, n, QH, pb, 0, q38cc_selrow(c), lmax, qo, 2 * D, D, QH * D, ch->kvq, q38cc_kvq_vbits()};
            ok = q38cc_kvq_at(ch, m, i, NULL, NULL, ch->kq_rk, ch->kq_rv, ch->sel, ch->kq_sel, g);   /* q38cc_kvq_bufs' */
            at.cap = n * lmax;
            ok = ok && cc_attn_h(ch->q, ch->kq_rk, ch->kq_rv, ch->ctx, ch->q, ch->kq_sel, &at);
            ch->kq_layer = ch->kc_layer = -1;   /* the buffers the prompt's positions were in */
            ch->kq_gathers++;
        } else if (ok && !ch->kpg && (qd = cc_attn_q(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->sel, &at, ch->kvq, q38cc_kvq_vbits())) >= 0) {
            ok = qd;   /* the codes read as they are (cc_attn_q): no float16 copies of the positions */
            ch->kq_direct++;
        } else if (ok && ch->kpg && (qd = q38cc_kc_attn(ch, m, i, n, pb, &at)) >= 0) {
            ok = qd;   /* in pages: the host's codes of the positions up (only those since the layer's last chunk), read as they are */
        } else if (ok) {
            const int from = ch->kq_layer == i && ch->kq_upto <= pb ? ch->kq_upto : 0;
            const CcKvq r = {2, D, KVH, ch->cap, pb + n - from, QH, from, 0, 0, ch->cap, qo, 2 * D, D, QH * D, ch->kvq, q38cc_kvq_vbits()};
            ok = q38cc_kvq_at(ch, m, i, NULL, NULL, ch->kq_rk, ch->kq_rv, NULL, NULL, r);   /* q38cc_kvq_bufs' */
            /* the output rotated back and gated in the attention's launch where it takes them (has_gate 2), apart elsewhere.
             * COLI_CUDA_ORT_FUSE=0: apart */
            static int orf = -1;
            if (orf < 0) { const char *e = getenv("COLI_CUDA_ORT_FUSE"); orf = !(e && *e == '0'); }
            if (ok && orf) {
                CcAttn a2 = at; a2.has_gate = 2;
                ort = cc_attn_h(ch->q, ch->kq_rk, ch->kq_rv, ch->ctx, ch->q, ch->sel, &a2);
                if (ort == 0) ok = 0;
                ort = ort > 0;
            }
            ok = ok && (ort || cc_attn_h(ch->q, ch->kq_rk, ch->kq_rv, ch->ctx, ch->q, ch->sel, &at));
            ch->kq_layer = ok ? i : -1; ch->kq_upto = pb + n; ch->kc_layer = -1;
            ch->kq_ranges++; ch->kq_range_pos += (unsigned long long)(pb + n - from);
        }
        const CcKvq og = {4, D, KVH, ch->cap, n, QH, pb, 0, 0, 0, qo, 2 * D, D, QH * D, ch->kvq, q38cc_kvq_vbits()};
        return ok && (ort || cc_kvq(ch->ctx, ch->q, NULL, NULL, NULL, NULL, NULL, NULL, &og)) && cc_matmul(q38cc_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
    }
    return (ch->kvh ? cc_attn_h(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->q, ch->sel, &at)
                    : cc_attn(ch->q, ch->kc[i], ch->vc[i], ch->ctx, ch->q, ch->sel, &at)) &&
           cc_matmul(q38cc_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
}
/* ns: the chunk's rows whose state a verify copies (rows 0..ns-1, into slots c0..): the
 * convolution and the recurrence split into one dispatch per copy, each ending on its
 * row (the same bits). */
/* qwen36_cuda_chain.h's q36cc_snap_tab: a verify's copies of layer i as their device addresses, so the
 * convolution and the recurrence take the verify's rows in one dispatch each (COLI_CUDA_DN_SNAP_ONE=0:
 * one a copy) */
static int q38cc_snap_tab(Q38CChain *ch, Model *m, int i, int c0, int ns, int *rec_off, int *ring_off) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DN_SNAP_ONE"); on = !(e && *e == '0'); }
    const int L = m->c.layers;
    if (!on || ns < 2 || c0 + ns > Q38_SPEC_SNAPS || !cc_dev_addr_ready() ||
        !cc_reserve(&ch->snap_tab, (size_t)L * 2 * Q38_SPEC_SNAPS * 2 * sizeof(float), CC_UP)) return 0;
    unsigned long long *t = (unsigned long long *)cc_ptr(ch->snap_tab) + (size_t)i * 2 * Q38_SPEC_SNAPS;
    for (int r = 0; r < ns; r++) {
        const void *a = cc_dev_addr(ch->rec_snap[c0 + r][i]), *b = cc_dev_addr(ch->ring_snap[c0 + r][i]);
        if (!a || !b) return 0;
        t[r] = (unsigned long long)(uintptr_t)a; t[Q38_SPEC_SNAPS + r] = (unsigned long long)(uintptr_t)b;
    }
    *rec_off = i * 2 * Q38_SPEC_SNAPS * 2; *ring_off = *rec_off + Q38_SPEC_SNAPS * 2;
    return 1;
}
/* layer i's DeltaNet state and conv ring where an in-pass snapshot stops, into ps at the layer's place (q38cc_snap_down's) */
static int q38cc_snap_pre_copy(Q38CChain *ch, Model *m, int i) {
    const Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t o = 0;
    for (int j = 0; j < i; j++) if (!c->is_attn[j]) o += nr + nc;
    if (!cc_copy(ch->psd, o, ch->rec[i], 0, nr) || !cc_copy(ch->psd, o + nr, ch->ring[i], 0, nc)) return 0;
    ch->ps_pre++;
    return 1;
}
static int q38cc_deltanet(Q38CChain *ch, Model *m, Layer *l, int i, int n, int c0, int ns) {
    Cfg *c = &m->c;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, V = VH * c->dn_vdim;
    const int fused_ba = ch->t_dn_ba && ch->t_dn_ba[i];
    /* qkv, z, b and a read the same rows: one launch where the backend takes them (cc_matmul_n, the same bits) */
    ColiCudaTensor *dw[4] = {q38cc_t(ch, &l->dn_qkv), q38cc_t(ch, &l->dn_z), q38cc_t(ch, &l->dn_b), q38cc_t(ch, &l->dn_a)};
    CcBuf *dy[4] = {ch->qkv, ch->z, ch->ab, ch->ab};
    const size_t dyo[4] = {0, 0, 0, (size_t)ch->rows * VH};
    int ok = fused_ba ? cc_matmul_n(dw, 2, ch->mixed, 0, dy, dyo, n) && cc_matmul(ch->t_dn_ba[i], ch->mixed, 0, ch->ab, 0, n)
                      : cc_matmul_n(dw, 4, ch->mixed, 0, dy, dyo, n);
    int rec_off = 0, ring_off = 0;
    const int one = ns > 1 && q38cc_snap_tab(ch, m, i, c0, ns, &rec_off, &ring_off);
    /* an in-pass snapshot inside this chunk: its rows before it, the state and ring copied into ps, then the rest */
    const int sk = !ns && g_q38cc_snap_k > c0 && g_q38cc_snap_k <= c0 + n ? g_q38cc_snap_k - c0 : 0, split = sk && sk < n;
    int segs = split ? 2 : ns > 1 && !one ? ns : 1;
    for (int r = 0; r < segs && ok; r++) {
        int s0 = ns > 1 ? r : 0, len = ns > 1 && r < ns - 1 ? 1 : n - s0, snap_row = ns && !one ? 0 : -1, slot = ns ? c0 + r : 0;
        if (one) { s0 = 0; len = n; }
        if (split) { s0 = r ? sk : 0; len = r ? n - sk : sk; }
        CcDnConv cp = {len, CD, c->dn_convk, s0 * CD, CD, s0 * CD, CD, snap_row, 1, (int)ch->o_conv[i], 0, one ? ring_off : 0, one ? ns : 0};
        CcDnRec rp = {len, VH, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s0 * CD, CD,
                      fused_ba ? s0 * 2 * VH : s0 * VH, fused_ba ? 2 * VH : VH,
                      fused_ba ? s0 * 2 * VH + VH : ch->rows * VH + s0 * VH, fused_ba ? 2 * VH : VH,
                      s0 * V, V, s0 * V, V, snap_row,
                      1 | (g_q38_a_direct ? 2 : 0) | (g_q38_dn_tiled ? 4 : 0), c->eps,   /* a GGUF's layout (qwen38_core.h) */
                      1.f / sqrtf((float)c->dn_kdim), 0, one ? rec_off : 0, (int)ch->o_dn[i], one ? ns : 0};
        /* a prompt chunk's: the convolution inside the recurrence's passes where the backend takes it (cc_dnconv_rec) */
        const int fz = ns ? -1 : cc_dnconv_rec(c->dn_kdim, ch->qkv, ch->ring[i], ch->ab, ch->z, ch->rec[i], ch->prm, ch->dny, &cp, &rp);
        if (fz == 0) ok = 0;
        else if (fz < 0)
            ok = cc_dnconv(ch->qkv, ch->prm, ch->ring[i], ch->cv, one ? ch->snap_tab : ch->ring_snap[slot][i], &cp) &&
                 cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->z, ch->rec[i], ch->prm, ch->dny, one ? ch->snap_tab : ch->rec_snap[slot][i], &rp);
        if (ok && sk && r == 0) ok = q38cc_snap_pre_copy(ch, m, i);
    }
    return ok && cc_matmul(q38cc_t(ch, &l->dn_out), ch->dny, 0, ch->blk, 0, n);
}
static inline const float *q38cc_rope_den(const Cfg *c, int half) {
    static float den[256];
    static float theta = -1.f;
    static int rdim = 0, nh = 0;
    if (nh != half || theta != c->theta || rdim != c->rotary_dim) {
        for (int j = 0; j < half && j < 256; j++)
            den[j] = powf(c->theta, (float)(2 * j) / c->rotary_dim);
        theta = c->theta; rdim = c->rotary_dim; nh = half;
    }
    return den;
}
/* the n-gram rows of n tokens, in order, as q38_ple fills them (history and the verify's snapshot) */
/* A prompt's PLE rows read on a thread of their own from its start (q38_ple_prefetch's reads: every row asked of the OS,
 * then each read once, a run of adjacent rows in one read), while the card runs the layers before the PLE layer;
 * q38cc_ple_rows takes them as q38_ple_prefetch's (m->ple_pref) when it first needs them. Windows by default: a
 * 10689-token prompt 12.53 / 12.47 -> 12.28 / 12.12 s (Qwen3.8 Flash Next UD-IQ3_XXS, Radeon 8060S); on Linux, where
 * the reads at the layer cost little, the thread took 30-50 ms of a 12564-token prompt's 3.5 s (Qwen4, RTX PRO 4000).
 * COLI_CUDA_LM_PLE_EARLY=1 / 0: always / the rows read at the PLE layer, chunk by chunk */
#ifdef _WIN32
/* The rows read as an n-gram table reader with direct I/O reads them: each 4 KiB page that holds some (8 KiB where a row
 * crosses into the next) read once from the part opened unbuffered and overlapped, 8 threads each with its own handle,
 * completion port and 32 reads in flight (256 in all), the rows decoded from the page as each read completes. The
 * buffered reads of 90-byte rows, a few in flight a thread, kept the drive at a low queue depth: a 10689-token prompt's
 * 170992 rows took 997 ms, 358 of them waited for by the card. 1 read, 0 not (any failure: the caller's reads).
 * Off by default (COLI_CUDA_LM_PLE_DIRECT=1 turns it on): the reads skip the page cache, so a table the cache holds is read
 * from the drive every prompt (a 10675-token prompt waited 5 s for them on a Radeon 8060S); the buffered reads
 * (q38_ple_coalesced) take them from the cache */
typedef struct { uint64_t page; uint32_t len; int64_t k0, k1; } Q38ccPleJob;
typedef struct { OVERLAPPED ov; int64_t job; } Q38ccPleReq;
#define Q38CC_PLE_NT 8
#define Q38CC_PLE_QD 32
static int q38cc_ple_direct(Model *m, const int64_t *rows, int64_t total, float *buf) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_LM_PLE_DIRECT"); on = e && *e == '1'; }
    const gguf_tensor *t = m->ple_gg;
    if (!on || !t || total < 1) return 0;
    const gguf_ctx *g = q38_gg_ctx_of(t);
    const int64_t dim = m->c.ngram_head_dim, rb = gq_row_bytes(t->type, dim);
    if (rb <= 0 || rb > 4096 || !g->paths || !g->paths[t->file]) return 0;
    const char *path = g->paths[t->file];
    Q38PleRef *refs = (Q38PleRef *)malloc((size_t)total * sizeof *refs);
    Q38ccPleJob *jobs = (Q38ccPleJob *)malloc((size_t)total * sizeof *jobs);
    if (!refs || !jobs) { free(refs); free(jobs); return 0; }
    for (int64_t i = 0; i < total; i++) {
        if (rows[i] < 0 || rows[i] >= t->ne[1]) { free(refs); free(jobs); return 0; }
        refs[i].row = rows[i]; refs[i].at = i;
    }
    qsort(refs, (size_t)total, sizeof *refs, q38_ple_ref_cmp);
    int64_t nj = 0;
    for (int64_t k = 0; k < total; k++) {   /* a row in the last job's page(s) joins it, else a job of its own */
        const uint64_t off = t->off + (uint64_t)refs[k].row * (uint64_t)rb;
        if (nj && off >= jobs[nj - 1].page && off + (uint64_t)rb <= jobs[nj - 1].page + jobs[nj - 1].len) { jobs[nj - 1].k1 = k + 1; continue; }
        const uint64_t page = off & ~(uint64_t)4095;
        jobs[nj].page = page; jobs[nj].len = off + (uint64_t)rb <= page + 4096 ? 4096u : 8192u; jobs[nj].k0 = k; jobs[nj].k1 = k + 1;
        nj++;
    }
    int fail = 0;
    #pragma omp parallel num_threads(Q38CC_PLE_NT) reduction(|:fail)
    {
        const int nt = omp_get_num_threads(), tid = omp_get_thread_num();
        const int64_t j0 = nj * tid / nt, j1 = nj * (tid + 1) / nt;
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
        HANDLE port = h != INVALID_HANDLE_VALUE ? CreateIoCompletionPort(h, NULL, 0, 1) : NULL;
        uint8_t *slab = port ? (uint8_t *)VirtualAlloc(NULL, (size_t)Q38CC_PLE_QD * 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) : NULL;
        Q38ccPleReq req[Q38CC_PLE_QD];
        int freel[Q38CC_PLE_QD], nfree = 0, inflight = 0, bad = !slab;
        for (int i = Q38CC_PLE_QD - 1; i >= 0; i--) freel[nfree++] = i;
        int64_t next = j0;
        while (!bad && (next < j1 || inflight > 0)) {
            while (!bad && next < j1 && nfree > 0) {   /* the queue kept full */
                const int r = freel[--nfree];
                memset(&req[r].ov, 0, sizeof req[r].ov);
                req[r].ov.Offset = (DWORD)(jobs[next].page & 0xFFFFFFFFu); req[r].ov.OffsetHigh = (DWORD)(jobs[next].page >> 32);
                req[r].job = next;
                if (!ReadFile(h, slab + (size_t)r * 8192, jobs[next].len, NULL, &req[r].ov) && GetLastError() != ERROR_IO_PENDING) {
                    freel[nfree++] = r; bad = 1; break;
                }
                inflight++; next++;
            }
            if (inflight == 0) break;
            OVERLAPPED_ENTRY done[Q38CC_PLE_QD];
            ULONG nd = 0;
            if (!GetQueuedCompletionStatusEx(port, done, Q38CC_PLE_QD, &nd, INFINITE, FALSE)) { bad = 1; break; }
            for (ULONG i = 0; i < nd; i++) {
                Q38ccPleReq *q = (Q38ccPleReq *)done[i].lpOverlapped;
                const int r = (int)(q - req);
                const Q38ccPleJob *jb = &jobs[q->job];
                const DWORD got = done[i].dwNumberOfBytesTransferred;
                for (int64_t k = jb->k0; k < jb->k1 && !bad; k++) {
                    const uint64_t in = t->off + (uint64_t)refs[k].row * (uint64_t)rb - jb->page;
                    if (in + (uint64_t)rb > got ||
                        gq_dequant_row(t->type, slab + (size_t)r * 8192 + in, buf + (size_t)refs[k].at * dim, (int)dim)) bad = 1;
                }
                freel[nfree++] = r; inflight--;
            }
        }
        while (inflight > 0) {   /* a failure: the reads in flight drained before their buffers go */
            OVERLAPPED_ENTRY done[Q38CC_PLE_QD];
            ULONG nd = 0;
            if (!GetQueuedCompletionStatusEx(port, done, Q38CC_PLE_QD, &nd, INFINITE, FALSE)) break;
            inflight -= (int)nd;
        }
        if (slab) VirtualFree(slab, 0, MEM_RELEASE);
        if (port) CloseHandle(port);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        fail |= bad;
    }
    free(refs); free(jobs);
    if (!fail) __atomic_fetch_add(&m->ple_rows_wanted, (uint64_t)total, __ATOMIC_RELAXED);
    return !fail;
}
#endif
typedef struct { pthread_t th; int live, S; Model *m; const int *ids; float *buf; } Q38ccPlePf;
static Q38ccPlePf g_q38cc_plepf;
static void *q38cc_plepf_main(void *arg) {
    Q38ccPlePf *f = (Q38ccPlePf *)arg;
    Model *m = f->m; Cfg *c = &m->c;
    const int64_t total = (int64_t)f->S * c->ngram_heads, dim = c->ngram_head_dim;
    float *buf = (float *)malloc((size_t)total * dim * sizeof(float));
    int64_t *rows = (int64_t *)malloc((size_t)total * sizeof(int64_t));
    if (buf && rows) {
        q38_ple_hash_rows(m, f->ids, f->S, rows);
        int got = 0;
#ifdef _WIN32
        got = q38cc_ple_direct(m, rows, total, buf);
#endif
        const gguf_tensor *t = m->ple_gg; const int64_t rb = gq_row_bytes(t->type, c->ngram_head_dim);
        if (!got) {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < total; i++)
                if (rows[i] >= 0 && rows[i] < t->ne[1]) gguf_advise(q38_gg_ctx_of(t), t, rows[i] * rb, rb);
        }
        if (!got && !q38_ple_coalesced(m, rows, total, buf)) {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < total; i++) q38_ple_row(m, rows[i], buf + i * dim);
        }
    } else { free(buf); buf = NULL; }
    free(rows);
    f->buf = buf;
    return NULL;
}
static void q38cc_plepf_start(Model *m, const int *ids, int S) {
    static int on = -1;
#ifdef _WIN32
    if (on < 0) { const char *e = getenv("COLI_CUDA_LM_PLE_EARLY"); on = !(e && *e == '0'); }
#else
    if (on < 0) { const char *e = getenv("COLI_CUDA_LM_PLE_EARLY"); on = e && *e == '1'; }
#endif
    Cfg *c = &m->c;
    if (!on || g_q38cc_plepf.live || !m->ple_gg || m->ple_pref || m->mux_rows || c->ple_layer < 0 || S < 1024 ||
        c->ngram_heads < 1 || c->ngram_head_dim < 1 || S > INT_MAX / c->ngram_heads) return;
    g_q38cc_plepf = (Q38ccPlePf){0};
    g_q38cc_plepf.m = m; g_q38cc_plepf.ids = ids; g_q38cc_plepf.S = S;
    if (!pthread_create(&g_q38cc_plepf.th, NULL, q38cc_plepf_main, &g_q38cc_plepf)) g_q38cc_plepf.live = 1;
}
/* the thread's rows waited for: taken as m->ple_pref (take), or dropped; 1 taken */
static int q38cc_plepf_join(Model *m, int take) {
    if (!g_q38cc_plepf.live) return 0;
    pthread_join(g_q38cc_plepf.th, NULL);
    g_q38cc_plepf.live = 0;
    float *buf = g_q38cc_plepf.buf;
    g_q38cc_plepf.buf = NULL;
    if (!buf) return 0;
    if (!take || g_q38cc_plepf.m != m || m->ple_pref) { free(buf); return 0; }
    m->ple_pref = buf; m->ple_pref_rows = g_q38cc_plepf.S;
    return 1;
}
static int g_q38cc_plepf_took;
static void q38cc_ple_rows(Model *m, const int *ids, int c0, int n, float *emb) {
    if (g_q38cc_plepf.live) g_q38cc_plepf_took |= q38cc_plepf_join(m, g_q38cc_plepf.ids == ids);
    Cfg *c = &m->c; int H = c->ngram_heads, D = c->ngram_head_dim, E = H * D;
    int64_t stk[256];
    int64_t *rids = (size_t)n * H <= 256 ? stk : (int64_t *)malloc((size_t)n * H * sizeof(int64_t));
    int n_read = 0;
    for (int r = 0; r < n; r++) {
        int s = c0 + r; float *e = emb + (size_t)r * E;
        Q38Seq *q = m->mux_rows ? m->mux_rows[s].seq : NULL;   /* a multiplexed step: each row its own conversation's history */
        int64_t *hist = q ? q->ple_history : m->ple_history;
        int *hlen = q ? &q->ple_history_len : &m->ple_history_len;
        int64_t p1 = *hlen >= 1 ? hist[*hlen - 1] : c->eos_id;
        int64_t p2 = *hlen >= 2 ? hist[*hlen - 2] : c->eos_id;
        if (!q && m->ple_pref && s < m->ple_pref_rows) {
            memcpy(e, m->ple_pref + (int64_t)s * E, (size_t)E * sizeof(float));
            if (rids) for (int h = 0; h < H; h++) rids[(size_t)r * H + h] = -1;
        } else if (rids) {
            for (int h = 0; h < H; h++) {
                int ng = h < c->heads_per_ngram ? 2 : 3;
                rids[(size_t)r * H + h] = q38_hash_row(m, h, ng, ids[s], p1, p2);
            }
            n_read += H;
        } else {
            for (int h = 0; h < H; h++) {
                int ng = h < c->heads_per_ngram ? 2 : 3;
                q38_ple_row(m, q38_hash_row(m, h, ng, ids[s], p1, p2), e + (int64_t)h * D);
            }
        }
        if (ids[s] == c->eos_id) *hlen = 0;
        else if (*hlen == 0) { hist[0] = ids[s]; *hlen = 1; }
        else if (*hlen == 1) { hist[1] = ids[s]; *hlen = 2; }
        else { hist[0] = hist[1]; hist[1] = ids[s]; }
        if (!q && s < m->snap_rows) {
            memcpy(m->snap_ple_history[s], m->ple_history, sizeof(m->snap_ple_history[s]));
            m->snap_ple_history_len[s] = m->ple_history_len;
        }
    }
    /* a chunk's rows read as q38_ple_prefetch reads them (q38_ple_coalesced: each row once, a run of adjacent rows in
     * one read) when none came from a prefetch. Windows by default, where a read is a call of its own: a 10689-token
     * prompt 13.99 / 14.00 -> 13.44 / 13.45 s (Qwen3.8 Flash Next UD-IQ3_XXS, Radeon 8060S); on Linux a row's pread
     * from the page cache is cheap and the sort 10-20 ms of a 12564-token prompt's 3.5 s (Qwen4, RTX PRO 4000).
     * Q38_PLE_COALESCE=1 / 0: always / a read a row */
#ifdef _WIN32
    const int pco = 1;
#else
    const int pco = 0;
#endif
    if (rids && n_read == n * H && n_read >= 64 && q38_env_bool("Q38_PLE_COALESCE", pco) && q38_ple_coalesced(m, rids, n_read, emb))
        n_read = 0;
    if (rids && n_read > 0) {
        int tot = n * H;
        #pragma omp parallel for schedule(static) if (n_read >= 16)
        for (int idx = 0; idx < tot; idx++) {
            int64_t rid = rids[idx];
            if (rid >= 0) q38_ple_row(m, rid, emb + (size_t)idx * D);
        }
    }
    if (rids && rids != stk) free(rids);
}
/* The PLE's key and value projections (BF16 in a GGUF) as BF16 rows, a GGUF's type 30, where the
 * backend has its kernels: half the bytes of the f32 copy the chain uploaded before. A decode step
 * reads them through the BF16 GEMV (each weight exact as a float); a prompt chunk's rows go through
 * the f16 tiles (a BF16 weight of magnitude 2^-17 or more is exact in f16, 0.02 % of Qwen3.8's are
 * smaller; the activations in f16 as the trunk's GGUF GEMMs take them), where the three-part TF32
 * GEMM over the f32 copy took 140 ms of a 470-token prompt's 1,000 on an RTX PRO 4000.
 * COLI_CUDA_CHAIN_PLE_BF16=0 keeps the f32 copy. */
static ColiCudaTensor *q38cc_tb(Q38CChain *ch, Q38Weight *w) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PLE_BF16"); on = !(e && *e == '0'); }
    if (!on || !w || w->gpu || w->cc || w->q8 || !w->data || w->kind != Q38_WEIGHT_BF16 || w->cols % 32 ||
        coli_cuda_block_elems(130) <= 0) return q38cc_t(ch, w);
    ColiCudaTensor *t = NULL;
    if (!coli_cuda_tensor_upload(&t, w->data, NULL, 130, w->cols, w->rows, ch->dev)) return q38cc_t(ch, w);
    w->cc = t;
    return t;
}
static int q38cc_ple_x(Q38CChain *ch, Model *m, int n, int c0, int ns);
static int q38cc_ple(Q38CChain *ch, Model *m, int n, int c0, int ns) {   /* BF16 streams: the PLE on the chunk's floats */
    const int W = m->c.hc_width, w = q38cc_hw_in(ch, n, W);
    return w && q38cc_ple_x(ch, m, n, c0, ns) && q38cc_hw_out(ch, w, W, 1);
}
static int q38cc_ple_x(Q38CChain *ch, Model *m, int n, int c0, int ns) {
    Cfg *c = &m->c; Layer *l = &m->L[c->ple_layer];
    int W = c->hc_width, H = c->hidden, E = c->ngram_heads * c->ngram_head_dim;
    size_t pc = q38cc_ple_cells(c);
    /* the rows to the device once: the projections read their input row again for every output
     * row, which from the host's memory was over the bus every time (a decode step's key and value
     * 424 and 408 us on an RTX PRO 4000, 124 and 32 GB/s) */
    int ok = cc_write(ch->emb, 0, ch->host_emb, (size_t)n * E * 4) && cc_copy(ch->embd, 0, ch->emb, 0, (size_t)n * E) &&
             cc_matmul(q38cc_tb(ch, &l->ple_key), ch->embd, 0, ch->keys, 0, n) &&
             cc_matmul(q38cc_tb(ch, &l->ple_value), ch->embd, 0, ch->val, 0, n);
    CcPle g = {0, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38cc_ho(ch, W), 0, -1, 0, c->eps, (int)ch->o_ple, 0, 0};
    ok = ok && cc_ple(ch->keys, q38cc_hb(ch), ch->val, ch->prm, ch->gated, ch->normv, NULL, NULL, &g);
    if (ns <= 1) {
        int snap = ns ? ch->ple_slot[1 + c0] : ch->ple_slot[1];
        /* an in-pass snapshot inside this chunk: the ring after its row k - 1, into ps after the DeltaNet layers' */
        const int sk = !ns && g_q38cc_snap_k > c0 && g_q38cc_snap_k <= c0 + n ? g_q38cc_snap_k - 1 - c0 : -1;
        CcPle cv = {1, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38cc_ho(ch, W), 0, ns ? 0 : sk,
                    (int)((size_t)snap * pc), c->eps, 0, (int)ch->o_pconv, (int)((size_t)ch->ple_slot[0] * pc)};
        ok = ok && cc_ple(NULL, q38cc_hb(ch), NULL, NULL, ch->gated, ch->normv, ch->prm, ch->ple_ring, &cv);
        if (ok && sk >= 0 && m->PLE_conv_state) {
            size_t o = 0;
            const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
            for (int j = 0; j < c->layers; j++) if (!c->is_attn[j]) o += nr + nc;
            ok = cc_copy(ch->psd, o, ch->ple_ring, (size_t)snap * pc, pc);
            if (ok) ch->ps_ple = 1;
        }
        return ok;
    }
    ok = ok && cc_reserve(&ch->gseg, (size_t)n * W * 4, CC_DEV) && cc_reserve(&ch->nseg, (size_t)n * W * 4, CC_DEV);
    for (int r = 0; r < ns && ok; r++) {
        int len = r < ns - 1 ? 1 : n - r;
        CcBuf *gb = ch->gated, *nb = ch->normv;
        if (r) {
            ok = cc_copy(ch->gseg, 0, ch->gated, (size_t)r * W, (size_t)len * W) &&
                 cc_copy(ch->nseg, 0, ch->normv, (size_t)r * W, (size_t)len * W);
            gb = ch->gseg; nb = ch->nseg;
        }
        CcPle cv = {1, len, c->hc_count, H, c->ple_convk, c->ngram_size, 0, r * W, 0, 0,
                    (int)((size_t)ch->ple_slot[1 + c0 + r] * pc), c->eps, 0, (int)ch->o_pconv,
                    (int)((size_t)ch->ple_slot[0] * pc)};
        ok = ok && cc_ple(NULL, ch->hyper, NULL, NULL, gb, nb, ch->prm, ch->ple_ring, &cv);
    }
    return ok;
}
static int q38cc_shared(Q38CChain *ch, Model *m, Layer *l, int i, int n) {
    Cfg *c = &m->c; int SI = c->shared_inter;
    CcEw sw = {CC_EW_SWIGLU, n * SI, SI, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    const int glu = cc_matmul_glu(q38cc_t(ch, &l->sh_g), q38cc_t(ch, &l->sh_u), ch->mixed, ch->hs, n);   /* the gate's and up's sums in one pass */
    return (glu > 0 || (glu < 0 && cc_matmul(q38cc_t(ch, &l->sh_g), ch->mixed, 0, ch->gs, 0, n) &&
                        cc_matmul(q38cc_t(ch, &l->sh_u), ch->mixed, 0, ch->us, 0, n) && cc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &sw))) &&
           cc_matmul(q38cc_t(ch, &l->sh_d), ch->hs, 0, ch->ds, 0, n) && cc_matmul(ch->t_sg[i], ch->mixed, 0, ch->sgd, 0, n);
}
/* block = routed + sigmoid(gate) * shared (q38_moe's out), then hyper += inject x block (fused) */
static int q38cc_moe_apply(Q38CChain *ch, Model *m, int n, CcBuf *routed) {
    Cfg *c = &m->c;
    if (!cc_side_join()) return 0;   /* the shared expert's branch (q38cc_dm_route), where it had one */
    const int w = q38cc_hw_in(ch, n, c->hc_width);   /* BF16 streams: the apply on the chunk's floats */
    if (!w) return 0;
    CcEw cb = {CC_EW_COMBINE_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 1 | 2 | 4 | 8, 1,
               q38cc_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    if (cc_ew(q38cc_hb(ch), ch->inj_m, routed, ch->ds, ch->sgd, &cb)) return q38cc_hw_out(ch, w, c->hc_width, 1);
    if (cc_lost()) return 0;
    CcEw c1 = {CC_EW_COMBINE, n * c->hidden, c->hidden, 1, 1 | 2 | 4 | 8, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(ch->blk, NULL, routed, ch->ds, ch->sgd, &c1) && q38cc_gr_apply(ch, m, ch->inj_m, n) && q38cc_hw_out(ch, w, c->hc_width, 1);
}
/* moe_apply then gr_read of g: one launch for the combine, the apply and the norm where the backend takes it */
static int q38cc_moe_apply_read(Q38CChain *ch, Model *m, int n, CcBuf *routed, GatedResidual *g, size_t norm_off, CcBuf *inj) {
    Cfg *c = &m->c;
    if (!cc_side_join()) return 0;
    CcEw cb = {CC_EW_COMBINE_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 1 | 2 | 4 | 8, 1,
               q38cc_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    const int r = q38cc_gr_read_x(ch, m, g, norm_off, n, inj, &cb, ch->inj_m, routed, ch->ds, ch->sgd);
    if (r >= 0) return r;
    return q38cc_moe_apply(ch, m, n, routed) && q38cc_gr_read(ch, m, g, norm_off, n, inj);
}
/* Layer i's new K/V and index-key rows (an attention layer's) into the host's caches once
 * their frame is done */
/* the host's float16 K and V left to the pages' codes (Q38_HOST_KV_CODES=0: written as before): with the mirrors in
 * pages, where their growth keeps the codes (Q38_KH_KEEP), one conversation. The pages are the host's K and V then: the
 * prefix store keeps and puts back their codes (q38cc_kv_codes), a CPU step or a park decodes the rows it reads. An 8 GB
 * card's 88k-token prompt wrote 2.75 GiB of host rows nothing read, taken from the host pool's experts (2239 of them the
 * host's from then on, decode 39 tok/s against 66 before it) */
static int q38cc_ik_pooled_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_IK_POOLED"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_hkv_lazy(const Q38CChain *ch, const Model *m) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HOST_KV_CODES"); on = !(e && *e == '0'); }
    return on && ch->ok && !ch->failed && ch->kpg && !ch->conv && q38cc_kh_keep_on() && m->c.head_dim == 256 && g_q38_mux_slots <= 1 &&
           ch->kvq && ch->kvq != 16 && q38cc_kvq_vbits() != 16;
}
/* q38_state_later less the host's float16 K and V of the main layers where they are left to the pages' codes (whose
 * page-locked bytes the chain took at its start): what the pool's plan keeps free for a conversation */
static double q38cc_later(const Q38CChain *ch, Model *m) {
    const double later = (double)q38_state_later(m);
    if (!q38cc_hkv_lazy(ch, m)) return later;
    const Cfg *c = &m->c;
    int ctx = m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    if (ctx > c->max_positions) ctx = c->max_positions;
    double kv = 0;
    for (int i = 0; i < c->layers; i++) if (c->is_attn[i]) kv += (double)ctx * 2.0 * c->kv_heads * c->head_dim * q38_kv_es();
    return later > kv ? later - kv : 0.0;
}
/* row r of a kvq cache's codes (cc_kvq_at's values, cuda_chain.cu) at x, rotated back (the orthonormal transform is its
 * own inverse: cc_wht256's butterflies and 1/16) */
static void q38cc_kvq_row_host(const unsigned char *base, size_t sc_off, size_t r, int bits, float *x) {
    const uint16_t *sc = (const uint16_t *)(base + sc_off);
    for (int e = 0; e < 256; e++) {
        const int bk = e >> 5, k = e & 31;
        if (bits == 8) x[e] = (float)(signed char)base[r * 256 + e] * f16_to_f32(sc[r * 8 + bk]);
        else {
            const unsigned char by = base[r * 128 + bk * 16 + (k & 15)];
            x[e] = (float)((k < 16 ? by & 15 : by >> 4) - 8) * f16_to_f32(sc[r * 8 + bk]);
        }
    }
    for (int h = 1; h < 256; h <<= 1)
        for (int t = 0; t < 256; t++)
            if (!(t & h)) { const float a = x[t], b = x[t + h]; x[t] = a + b; x[t + h] = a - b; }
    for (int e = 0; e < 256; e++) x[e] *= 0.0625f;
}
/* layer i's host rows [a, b) of K and V from the pages' codes */
static void q38cc_hkv_decode(Q38CChain *ch, Model *m, int i, int a, int b) {
    const Cfg *c = &m->c; const int KVH = c->kv_heads, hc = ch->kpg_cap, kb = ch->kvq, vb = q38cc_kvq_vbits();
    if (b > hc) b = hc;
    if (a >= b || !ch->hkc[i] || !ch->hvc[i]) return;
    const unsigned char *hk = (const unsigned char *)cc_ptr(ch->hkc[i]), *hv = (const unsigned char *)cc_ptr(ch->hvc[i]);
    const size_t sk = cc_kvq_scales_at(KVH, hc, 256, kb), sv = cc_kvq_scales_at(KVH, hc, 256, vb);
    #pragma omp parallel for schedule(static)
    for (int t = a; t < b; t++) {
        float x[256];
        for (int h = 0; h < KVH; h++) {
            const size_t r = (size_t)h * hc + t, dst = ((size_t)h * m->kv_cap + t) * 256;
            q38cc_kvq_row_host(hk, sk, r, kb, x); q38_kv_put(m->K[i], dst, x, 256);
            q38cc_kvq_row_host(hv, sv, r, vb, x); q38_kv_put(m->V[i], dst, x, 256);
        }
    }
    ch->hkv_fill += (unsigned long long)(b - a);
}
/* the host's rows below `upto` (INT_MAX: all) decoded where only the pages held them: before the host reads its K and V
 * (a CPU step, a park, the prefix store) */
static void q38cc_host_kv_upto(Model *m, int upto) {
    Q38CChain *ch = g_cuda_chain || q38cc_of(m) ? q38cc_of(m) : NULL;
    if (!ch || !ch->hkv_lo) return;
    int any = 0;
    for (int i = 0; i < m->c.layers; i++) any |= ch->hkv_hi[i] > ch->hkv_lo[i];
    if (!any) return;
    if (!cc_lost()) cc_finish();   /* the frames that put the codes */
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->hkv_hi[i] <= ch->hkv_lo[i]) continue;
        const int b = ch->hkv_hi[i] < upto ? ch->hkv_hi[i] : upto;
        q38cc_hkv_decode(ch, m, i, ch->hkv_lo[i], b);
        ch->hkv_lo[i] = ch->hkv_hi[i] = 0;
    }
}
static void q38cc_host_kv(Model *m) { q38cc_host_kv_upto(m, INT_MAX); }
/* The prefix store's rows of main layer i where the host's K and V are the pages' codes: K's and V's codes and their
 * scales, row t of head h at base + (h * cap + t) * row (cc_kvq_at's layout), as the store copies a cache's rows. 0: the
 * host's float16 rows are the store's. */
static int q38cc_kv_codes(Model *m, int i, void **kc, size_t *kcr, void **ks, void **vc, size_t *vcr, void **vs, int *cap) {
    Q38CChain *ch = q38cc_of(m);
    const Cfg *c = &m->c;
    if (!ch || i < 0 || i >= c->layers || !q38cc_attn_at(c, i) || !q38cc_hkv_lazy(ch, m) || !ch->hkc[i] || !ch->hvc[i]) return 0;
    const int hc = ch->kpg_cap, kb = ch->kvq, vb = q38cc_kvq_vbits();
    unsigned char *hk = (unsigned char *)cc_ptr(ch->hkc[i]), *hv = (unsigned char *)cc_ptr(ch->hvc[i]);
    *kc = hk; *kcr = kb == 8 ? 256 : 128; *ks = hk + cc_kvq_scales_at(c->kv_heads, hc, 256, kb);
    *vc = hv; *vcr = vb == 8 ? 256 : 128; *vs = hv + cc_kvq_scales_at(c->kv_heads, hc, 256, vb);
    *cap = hc;
    if (!cc_lost()) cc_finish();   /* the frames that write or read the pages, before the store does */
    return 1;
}
/* before the store copies rows [0, P): the codes the frames wrote landed, and every layer's are there that far (a CPU
 * step's rows are the host's float16 until a forward codes them: such a checkpoint is not kept). 1: the store may copy. */
static int q38cc_ps_ready(Model *m, int P) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok || !q38cc_hkv_lazy(ch, m)) { q38cc_host_kv(m); return 1; }
    if (!cc_lost()) cc_finish();
    for (int i = 0; i < m->c.layers; i++)
        if (q38cc_attn_at(&m->c, i) && (ch->kv_valid[i] > ch->kh_keep[i] ? ch->kv_valid[i] : ch->kh_keep[i]) < P) return 0;
    return 1;
}
/* after the store put back rows [keep, P) into the pages (and the rollback to keep): the codes are the host's to P,
 * the card's pools of pages start anew (their slots held another conversation's), the host's float16 rows decoded
 * only where it reads them */
static void q38cc_ps_restored(Model *m, int P) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok || !q38cc_hkv_lazy(ch, m)) return;
    for (int i = 0; i < m->c.layers; i++) {
        if (!q38cc_attn_at(&m->c, i)) continue;
        ch->kh_keep[i] = P; ch->kpg_dirty[i] = 1;
        ch->hkv_lo[i] = 0; if (ch->hkv_hi[i] < P) ch->hkv_hi[i] = P;
    }
    ch->kq_layer = ch->kc_layer = -1;
}
/* rows from len on no longer the conversation's (a rollback): their codes need no decoding */
static void q38cc_hkv_cut(Q38CChain *ch, const Model *m, int len) {
    if (!ch->hkv_lo) return;
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->hkv_hi[i] > len) ch->hkv_hi[i] = len;
        if (ch->hkv_hi[i] <= ch->hkv_lo[i]) ch->hkv_lo[i] = ch->hkv_hi[i] = 0;
    }
}
static void q38cc_kv_down(Q38CChain *ch, Model *m, int i, int n, int pb) {
    Cfg *c = &m->c; int kvo = c->kv_heads * c->head_dim, ID = c->idx_dim;
    if (!q38cc_attn_at(c, i)) return;
    const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)ch->attn_ord[i] * q38cc_kv_stride(ch, c);
    /* the mirrors in pages: the rows' codes are in the host's pages already (the frame put them there), the host's
     * float16 K and V not written; their index keys are (the pooled keys are made from them) */
    static int vfy = -1;   /* Q38_HKV_VERIFY=1 (a check): the host's rows written, the pages' decoded rows against them */
    if (vfy < 0) { const char *e = getenv("Q38_HKV_VERIFY"); vfy = e && *e == '1'; }
    if (vfy && i < c->layers && ch->kpg && ch->hkc[i] && n > 0) {
        const unsigned char *hk = (const unsigned char *)cc_ptr(ch->hkc[i]);
        const size_t sk = cc_kvq_scales_at(c->kv_heads, ch->kpg_cap, 256, ch->kvq);
        float x[256]; double e2 = 0, r2 = 0;
        for (int s = 0; s < n; s++) {
            q38cc_kvq_row_host(hk, sk, (size_t)pb + s, ch->kvq, x);   /* head 0 */
            for (int d = 0; d < 256; d++) { const double v = kv[(size_t)s * kvo + d]; e2 += (x[d] - v) * (x[d] - v); r2 += v * v; }
        }
        static int shown = 0;
        if (shown++ < 12) fprintf(stderr, "[chain] qwen38: Q38_HKV_VERIFY layer %d rows %d..%d: the pages' K decoded, relative error %.4f\n",
                                  i, pb, pb + n, r2 > 0 ? sqrt(e2 / r2) : 0.0);
    }
    if (!vfy && i < c->layers && q38cc_hkv_lazy(ch, m)) {
        for (int s = 0; s < n; s++) memcpy(m->IK[i] + (size_t)(pb + s) * ID, kv + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, ID * sizeof(float));
        /* the index keys as the card keeps them (Model.IKP): the blocks these rows complete pooled, the float rows
         * before the block still filling given back (Q38_IK_POOLED=0: every row kept) */
        if (!m->ikp_on && q38cc_ik_pooled_on()) m->ikp_on = 1;
        q38_ik_cut(m, i, pb); q38_ik_advance(m, i, pb + n); q38_ik_release(m, i, pb + n);
        if (ch->hkv_hi[i] <= ch->hkv_lo[i]) { ch->hkv_lo[i] = pb; ch->hkv_hi[i] = pb + n; }
        else { if (pb < ch->hkv_lo[i]) ch->hkv_lo[i] = pb; if (pb + n > ch->hkv_hi[i]) ch->hkv_hi[i] = pb + n; }
        ch->hkv_skip += (unsigned long long)n;
        return;
    }
    for (int s = 0; s < n; s++) {
        for (int h = 0; h < c->kv_heads; h++) {
            size_t dst = ((size_t)h * m->kv_cap + pb + s) * c->head_dim, src = (size_t)s * kvo + (size_t)h * c->head_dim;
            q38_kv_put(m->K[i], dst, kv + src, (size_t)c->head_dim);   /* float16's values already (CC_EW_F16) where halves */
            q38_kv_put(m->V[i], dst, kv + (size_t)ch->rows * kvo + src, (size_t)c->head_dim);
        }
        memcpy(m->IK[i] + (size_t)(pb + s) * ID, kv + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, ID * sizeof(float));
    }
}

/* ---- the routed experts in the frame (cuda_chain.h: cc_route, cc_moe) -----------------
 * qwen36_cuda_chain.h's, for qwen38: a step of up to Q38CC_DM_ROWS rows (decode, a verify)
 * routes on the device (q38_moe_decode_grouped's softmax, top-k with the lower expert on a
 * tie, gates over the top-k's sum with norm_topk or over every expert's) and runs the
 * tier's residents there by address, from a table built again when the tier's epoch moved
 * (the tier held for the forward: no swap writes into a resident while it runs). A layer
 * whose experts the table holds has no host step. A hybrid layer signals the host once its
 * routes and rows are down; the host computes the slots the table lacks through
 * q38_moe_decode_grouped (the RAM cache, the disk, the tier's notes) while the device
 * computes the rest, and answers in an UP buffer the device waits for before the sum (the
 * host's slots, then the device's in rank order: the CPU tier's order). The host serves a
 * hybrid layer after recording the next one. The books (the history, HITS, the tier's heat
 * and LFRU tick) and the K/V rows follow from the ids after the frame. Off with
 * ROUTE_TRACE, the expert statistics dumps, a tier on more than one device, a format the
 * kernels do not take, or COLI_CUDA_CHAIN_MOE=0. */
#define Q38CC_DM_ROWS 8
/* ---- the host pool -----------------------------------------------------------------------
 * The Vulkan tier's host pool, for this chain: the experts the card does not hold, in
 * page-locked RAM mapped into the device (cc_buf CC_DOWN: cached, the CPU reads it at its
 * memory's speed), as the file has them (a GGUF's rows, whole words). A decode step's
 * pooled experts are the CPU's (pool_cpu): their rows eight at a time where they are
 * (q38cc_pool_pairs, as vk_tier.c's hybrid steps), the device computing its residents meanwhile,
 * from a decode table without them (dm_tabd). A prompt chunk's table points at them, so a
 * layer whose experts are all on the card or here has no host step: the GEMV reads a pooled
 * expert's matrices over PCIe once; a prompt of one chunk takes the decode table too where the
 * CPU is measured faster than the copy (q38cc_pc_take: its slots by expert, q38cc_pool_groups).
 * COLI_CUDA_CHAIN_POOL_READ=1 has the device read a decode step's too, as before. Filled once after the tier's warm start, the history's
 * most used first. Its size: the RAM free less 4 GiB (and the system's share on a card that shares the memory) and less what the RAM cache may still
 * grow by (the experts the card leaves, the CPU's step computing nothing else), at most the
 * experts the card leaves. COLI_CUDA_CHAIN_POOL=0 turns it off,
 * COLI_CUDA_CHAIN_POOL_GB sets its size. */
#define Q38CC_STAGE 16   /* the staging's places: a step's distinct pooled experts copied to the device first */
static int q38cc_pool_types(Model *m, int i, int64_t *gb, int64_t *db) {
    Cfg *c = &m->c; int fg, fd;
    if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100) return 0;
    int64_t rg = gq_row_bytes(fg - 100, c->hidden), rd = gq_row_bytes(fd - 100, c->inter);
    if (rg <= 0 || rd <= 0 || rg % 4 || rd % 4) return 0;   /* rows not whole words: not the device's layout */
    *gb = rg * c->inter; *db = rd * c->hidden;
    return 1;
}
/* pool place k: its block and byte offset there; its bytes on the host and as the device reads them */
static int q38cc_pool_blk(const Q38CChain *ch, int k) { return ch->pool_bi ? ch->pool_bi[k] : k / ch->pool_per; }
static size_t q38cc_pool_off(const Q38CChain *ch, int k) { return ch->pool_bi ? (size_t)ch->pool_bo[k] : (size_t)(k % ch->pool_per) * ch->pool_stride; }
static const char *q38cc_pool_hptr(const Q38CChain *ch, int k) { return (const char *)cc_ptr(ch->pool_buf[q38cc_pool_blk(ch, k)]) + q38cc_pool_off(ch, k); }
/* layer i's expert's bytes in the pool and in a prompt's staging: its own, or the largest layer's */
static size_t q38cc_lstride(const Q38CChain *ch, int i) { return ch->pool_lst ? ch->pool_lst[i] : ch->pool_stride; }
/* the places a prompt's staging has for layer i's experts */
static int q38cc_stage_cap(const Q38CChain *ch, int i) {
    if (!ch->pool_lst) return ch->dm_stage_cap;
    size_t n = ch->dm_stage_size / ch->pool_lst[i];
    return n < (size_t)ch->dm_stage_cap ? (int)n : ch->dm_stage_cap;
}
/* layer i's expert in pool slot k, as a table entry */
static int q38cc_pool_entry(Q38CChain *ch, Model *m, int i, int k, CcExpert *x) {
    if (ch->i4_pool) {   /* the sidecar's record: planar blocks a prompt chunk's GEMMs read over the bus */
        /* a decode step's GEMV reads no planar blocks: without the decode table (the pool's slots the CPU's)
         * the expert is the host's miss */
        if (k < 0 || k >= ch->pool_n || !ch->pool_cpu || !ch->dm_tabd) return 0;
        const char *g = (const char *)cc_dev_addr(ch->pool_buf[q38cc_pool_blk(ch, k)]);
        if (!g) return 0;
        g += q38cc_pool_off(ch, k);
        memset(x, 0, sizeof *x);
        x->g = g; x->u = g + ch->i4_off[0]; x->d = g + ch->i4_off[1];
        x->gs = (const float *)(g + ch->i4_off[2]); x->us = (const float *)(g + ch->i4_off[3]); x->ds = (const float *)(g + ch->i4_off[4]);
        x->planar = 1; x->host = 1;
        return 1;
    }
    int64_t gb, db;
    if (k < 0 || k >= (ch->pool_cap ? ch->pool_cap : ch->pool_n) || !q38cc_pool_types(m, i, &gb, &db)) return 0;
    const char *base = (const char *)cc_dev_addr(ch->pool_buf[q38cc_pool_blk(ch, k)]);
    if (!base) return 0;
    const char *g = base + q38cc_pool_off(ch, k);
    memset(x, 0, sizeof *x);
    x->g = g; x->u = g + Q38CC_PAD(gb); x->d = g + 2 * Q38CC_PAD(gb); x->host = 1;
    return 1;
}
/* ---- adaptive promotion: the chain moves experts between the card and the host pool ------
 * With the host pool holding every expert, the card's too, the tier's arena is the chain's
 * (qt_chain_own). After a frame, the routed experts the pool served promote into a free slot
 * or the coldest resident's (the least of 64 drawn) by this conversation's routes (halved
 * every Q38CC_DECAY rows), then the history's, up to the rate a forward. A victim reads from
 * the pool from the next frame on (its table entry rewritten before it); the newcomer's bytes
 * go over the bus on the copy stream (cc_host_up) while that frame runs, into a slot no entry
 * points to, and its entry turns to the slot once they landed. The warm start's set comes
 * from the history: a conversation on another topic found 69.5% of its experts there
 * (Qwen3.8-Flash-Next IQ2_XS on a 24 GB card, a story; simulated over its routes, 32 a
 * forward: 95%). COLI_CUDA_CHAIN_PROMOTE=0 keeps the warm start's set, =n sets the rate.
 * The brake, like qwen36's (the same knob) but over every frame, a prompt chunk weighing its
 * rows (qwen36's window leaves those out): where the last Q38CC_PROMO_WIN frames found at least
 * COLI_CUDA_CHAIN_PROMOTE_HITS percent (97) of their routes on the card, the frame promotes
 * nothing -- a conversation the history fits pays for every swap (the newcomer's bytes on the
 * bus, a resident the history still routes to back to the pool) and gains little. 0 brakes
 * never. UD-Q2_K_XL on an RTX PRO 4000, 128 tokens, 32 a forward without the brake against 128
 * with it: code after a prose history 30.5 -> 42.2 tok/s (58% of its routes on the card),
 * with the MTP head 30.7 -> 39.9; the prose that wrote the history 52.1 -> 52.7 (98%, the
 * brake held in every frame; 128 without it: 51.9 -> 48.8). It was 90: a verify's layer whose
 * experts miss waits for the CPU's slots, and with the MTP head on the card those waits were
 * what the brake kept (Qwen3.8-Flash-Next IQ2_XS, RTX PRO 4000, served 512-token answers, six
 * runs: 92-94% of the routes on the card at 90, 96.1-96.7% at 97; the card's wait for the CPU
 * 5.1 -> 1.9 ms a verify; decode 79.3 -> 82.4 tok/s, the first answer 75.1 -> 79.3; without the
 * brake 81.5, the prompt 3% slower). */
#define Q38CC_PROMOTE 128
#define Q38CC_PROMO_HITS 97
/* The heat halves every 128 rows: it was 1024, and the card kept the last answer's experts through the next one's
 * first few hundred tokens (the reference engine's adaptive tier forgets as fast: its usage counts times 0.92 every
 * two windows). Qwen4-35B-A3B IQ3_XXS on an 8 GB card, decode tok/s 1024 -> 128: answers 65.1/54.0 -> 69.2/65.1 (the
 * second, another topic, 59.8 -> 67.0 % of its routes on the card), after an 88k prompt 56.3 -> 62.3; Qwen3.8-Flash-Next
 * on the whole card 47.7/42.9 -> 48.2/45.7; a 16 GB card and UD-Q4_K_XL (97-98 % on the card) as they were */
#define Q38CC_DECAY 128
static int q38cc_promote_rate(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE"); return e && *e ? atoi(e) : Q38CC_PROMOTE; }
static int q38cc_promote_hits(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_HITS"); int h = e && *e ? atoi(e) : Q38CC_PROMO_HITS;
    return h < 0 ? 0 : h > 100 ? 100 : h;
}
/* the frame's routes and pool reads into the window; 1 when the brake holds: the last
 * Q38CC_PROMO_WIN frames (this one among them) found promo_hits percent or more of their
 * routes on the card */
static int q38cc_braked(Q38CChain *ch) {
    unsigned route = (unsigned)(ch->routes - ch->pr_routes0), miss = (unsigned)(ch->pool_reads + ch->host_misses - ch->pr_reads0);
    ch->pr_routes0 = ch->routes; ch->pr_reads0 = ch->pool_reads + ch->host_misses;
    ch->pr_wroute[ch->pr_wi] = route; ch->pr_wmiss[ch->pr_wi] = miss;
    ch->pr_wi = (ch->pr_wi + 1) % Q38CC_PROMO_WIN; if (ch->pr_wn < Q38CC_PROMO_WIN) ch->pr_wn++;
    if (ch->promo_hits <= 0) return 0;
    unsigned long long wr = 0, wm = 0;
    for (int j = 0; j < ch->pr_wn; j++) { wr += ch->pr_wroute[j]; wm += ch->pr_wmiss[j]; }
    if (!wr || (wr - wm) * 100 < (unsigned long long)ch->promo_hits * wr) return 0;
    ch->pr_braked++;
    return 1;
}
/* slot r's byte offset in the arena, and layer i's up and down offsets in a slot */
static size_t q38cc_slot_off(const Q38CChain *ch, int r) { return ch->ar_soff ? ch->ar_soff[r] : (size_t)r * ch->ar_slot; }
static size_t q38cc_slot_u(const Q38CChain *ch, int i) { return ch->ar_soff ? ch->ar_lou[i] : ch->ar_off_u; }
static size_t q38cc_slot_d(const Q38CChain *ch, int i) { return ch->ar_soff ? ch->ar_lod[i] : ch->ar_off_d; }
static void q38cc_vram_entry(Q38CChain *ch, int slot, int i, CcExpert *x) {
    const char *g = ch->ar_base + q38cc_slot_off(ch, slot);
    memset(x, 0, sizeof *x);
    x->g = g; x->u = g + q38cc_slot_u(ch, i); x->d = g + q38cc_slot_d(ch, i);
}
/* the exact arena: a slot at byte offset off of size class cls, nobody's; -1 no room in the books */
static int q38cc_slot_add(Q38CChain *ch, size_t off, int cls) {
    if (ch->ar_n >= ch->ar_cap || cls < 0 || cls >= ch->ar_ncls) return -1;
    if (ch->ar_cn[cls] == ch->ar_cc[cls]) {
        int nc = ch->ar_cc[cls] ? 2 * ch->ar_cc[cls] : 64;
        int *q = (int *)realloc(ch->ar_cls[cls], (size_t)nc * sizeof(int));
        if (!q) return -1;
        ch->ar_cls[cls] = q; ch->ar_cc[cls] = nc;
    }
    int r = ch->ar_n++;
    ch->ar_soff[r] = off; ch->owner[r] = -1; ch->busy[r] = 0;
    ch->ar_cls[cls][ch->ar_cn[cls]++] = r;
    return r;
}
static int q38cc_pool_entry(Q38CChain *ch, Model *m, int i, int k, CcExpert *x);
static int q38cc_promote_init(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t ne = (size_t)L * E, slot = 0, ou = 0, od = 0;
    void *base = NULL; int n = 0;
    QtChainArena xa; int exact = 0;
    if (!qt_chain_arena(&base, &slot, &ou, &od, &n) || n < 1) {
        /* the exact arena: the warm start's slots (its residents' and the freed ones) and as many
         * more as the bytes it left hold of the smallest layer's */
        if (!qt_chain_arena_exact(&xa) || xa.nl != L || xa.ncls < 1 || xa.bump > xa.bytes) return 0;
        size_t mn = 0;
        for (int i = 0; i < L; i++) if (!mn || xa.lsl[i] < mn) mn = xa.lsl[i];
        if (!mn) return 0;
        exact = 1; base = xa.base; n = 1;
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) n += qt_chain_slot(i, e) >= 0;
        for (int k = 0; k < xa.ncls; k++) n += xa.cnfree[k];
        n += (int)((xa.bytes - xa.bump) / mn);
    }
    for (int i = 0; i < L; i++) {
        int64_t gb, db;
        size_t u = exact ? xa.lou[i] : ou, d = exact ? xa.lod[i] : od, sl = exact ? xa.lsl[i] : slot;
        if (!q38cc_pool_types(m, i, &gb, &db) || (size_t)gb > u || (size_t)gb > d - u || (size_t)db > sl - d) return 0;
    }
    ch->vslot = (int32_t *)malloc(ne * sizeof(int32_t)); ch->owner = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    ch->busy = (uint8_t *)calloc((size_t)n, 1); ch->heat = (uint32_t *)calloc(ne, sizeof(uint32_t)); ch->chg = (int32_t *)malloc(ne * sizeof(int32_t));
    if (exact) {
        ch->ar_soff = (size_t *)malloc((size_t)n * sizeof(size_t));
        ch->ar_cls = (int **)calloc((size_t)xa.ncls, sizeof(int *));
        ch->ar_cn = (int *)calloc((size_t)xa.ncls, sizeof(int)); ch->ar_cc = (int *)calloc((size_t)xa.ncls, sizeof(int));
    }
    if (!ch->vslot || !ch->owner || !ch->busy || !ch->heat || !ch->chg || (exact && (!ch->ar_soff || !ch->ar_cls || !ch->ar_cn || !ch->ar_cc))) {
        free(ch->vslot); free(ch->owner); free(ch->busy); free(ch->heat); free(ch->chg);
        free(ch->ar_soff); free(ch->ar_cls); free(ch->ar_cn); free(ch->ar_cc);
        ch->vslot = ch->owner = ch->chg = NULL; ch->busy = NULL; ch->heat = NULL;
        ch->ar_soff = NULL; ch->ar_cls = NULL; ch->ar_cn = ch->ar_cc = NULL;
        return 0;
    }
    for (size_t j = 0; j < ne; j++) ch->vslot[j] = -1;
    for (int k = 0; k < n; k++) ch->owner[k] = -1;
    int held = 0;
    if (exact) {
        ch->ar_cap = n; ch->ar_n = 0; ch->ar_ncls = xa.ncls; ch->ar_bump = xa.bump; ch->ar_bytes = xa.bytes; ch->ar_end = xa.bytes;
        ch->ar_lsl = xa.lsl; ch->ar_lou = xa.lou; ch->ar_lod = xa.lod; ch->ar_lcls = xa.lcls;
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
            int k = qt_chain_slot(i, e);   /* its offset in 256-byte units */
            if (k < 0) continue;
            int r = q38cc_slot_add(ch, (size_t)k * 256u, xa.lcls[i]);
            if (r >= 0) { ch->vslot[(size_t)i * E + e] = r; ch->owner[r] = i * E + e; held++; }
        }
        for (int k = 0; k < xa.ncls; k++) for (int j = 0; j < xa.cnfree[k]; j++) q38cc_slot_add(ch, xa.cfree[k][j], k);
        n = ch->ar_n;
    } else {
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
            int k = qt_chain_slot(i, e);
            if (k >= 0 && k < n && ch->owner[k] < 0) { ch->vslot[(size_t)i * E + e] = k; ch->owner[k] = i * E + e; held++; }
        }
    }
    qt_chain_own();
    ch->own = 1; ch->ar_base = (char *)base; ch->ar_slot = slot; ch->ar_off_u = ou; ch->ar_off_d = od; if (!exact) ch->ar_n = n;
    ch->promo_rate = q38cc_promote_rate(); ch->rng = 0x9e3779b9u; ch->dm_read = 0; ch->stage_dirty = 1;
    ch->promo_hits = q38cc_promote_hits(); ch->pr_routes0 = ch->routes; ch->pr_reads0 = ch->pool_reads + ch->host_misses;
    if (ch->promo_swap) {
        fprintf(stderr, "[chain] qwen38: the card's %d slots are the chain's (%d held): up to %d experts a forward swapped with the "
                        "pool's by this conversation's routes, a resident's bytes copied to the place its newcomer leaves (%d spare "
                        "places; COLI_CUDA_CHAIN_SWAP=0: the card keeps its set)\n", n, held, ch->promo_rate, ch->sw_nfree);
        return 1;
    }
    if (ch->carve_host) {   /* the slots for the mirrors' growth only (q38cc_pool_init) */
        ch->promo_rate = 0;
        fprintf(stderr, "[chain] qwen38: the card's %d slots are the chain's (%d held): the K/V mirrors grow into the arena's end, no "
                        "expert promoted\n", n, held);
        return 1;
    }
    fprintf(stderr, "[chain] qwen38: the card's %d slots are the chain's to fill (%d held): up to %d experts a forward promoted from the "
                    "pool by this conversation's routes, none while the last %d frames found %d %% or more of their routes on the card "
                    "(" COLI_GPU_SW "_CHAIN_PROMOTE=0 keeps the warm start's set)\n", n, held, ch->promo_rate, Q38CC_PROMO_WIN, ch->promo_hits);
    return 1;
}
/* ---- swaps beside a pool that holds the experts the card leaves and no other ----------------------
 * The card's set is the history's; a conversation routes to its own. A promotion there had no place for its victim
 * (RAM held it nowhere, the file gave it back). A swap has: the coldest of 64 residents drawn goes to a spare pool
 * place first, its bytes copied from the card (the copy stream, no file read), and stays the card's until they land;
 * its slot is then free for the next hot pooled expert a frame routes to, whose own place becomes spare when its
 * copy lands. Q38CC_SWAP_SPARE places of the largest layer's size to start with. A resident the pool holds too
 * stays: those are the arena's end, what the K/V mirrors' growth and a long prompt's loan take, and a newcomer
 * there would leave with no place (the host's then, and the next long prompt chunk by chunk: 35.9 s against 5.3).
 * A swap only for a pooled expert routed four times or more in the heat's window and more than twice as often as
 * the resident (a conversation's first rows say little against the history: 96.9 % of the routes on the card
 * against 98.0 without that). RTX PRO 4000 held to 12 GiB, 19 GB of RAM, six E-cores, Qwen4-35B-A3B IQ3_XXS: the
 * 150 tokens after a 12564-token prompt at 105 tok/s against 88, after its cached repeat at 117 against 88; the
 * prompt itself and the short answers as before. COLI_CUDA_CHAIN_SWAP=0: none. */
#define Q38CC_SWAP_SPARE 512
#define Q38CC_LOAN_KEEP 16384   /* the positions whose K/V the pool's loan leaves (q38cc_pool_init) */
#define Q38CC_UP_BATCH 64   /* the experts of one call's copies (q38cc_up_flush) */
#define Q38CC_SWAP_GAIN(hk, hv) ((hk) >= 4 && (hk) > 2 * (unsigned long long)(hv) + 2)
static int q38cc_swap_init(Q38CChain *ch, Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_SWAP");
    const int L = m->c.layers, E = m->c.experts, n0 = ch->pool_n, ns = Q38CC_SWAP_SPARE;
    if ((e && *e == '0') || ch->i4_pool || !ch->pool_of || n0 < 1 || !cc_host_down_ready() || q38cc_promote_rate() <= 0) return 0;
    size_t mx = 0;
    for (int i = 0; i < L; i++) if (q38cc_lstride(ch, i) > mx) mx = q38cc_lstride(ch, i);
    if (!mx || (size_t)ns * mx > 0xFFFFFFFFu) return 0;
    int32_t *bi = (int32_t *)malloc((size_t)(n0 + ns) * sizeof(int32_t)); uint32_t *bo = (uint32_t *)malloc((size_t)(n0 + ns) * sizeof(uint32_t));
    size_t *sz = (size_t *)calloc((size_t)(n0 + ns), sizeof(size_t));
    int *fr = (int *)malloc((size_t)(n0 + ns) * sizeof(int)), *sl = (int *)malloc(2 * (size_t)L * E * sizeof(int));
    CcBuf **pb = (CcBuf **)malloc((size_t)(ch->pool_nb + 1) * sizeof(CcBuf *));
    CcBuf *sp = bi && bo && sz && fr && sl && pb ? cc_buf((size_t)ns * mx, CC_DOWN) : NULL;
    if (!sp || !cc_dev_addr(sp)) { cc_free(sp); free(bi); free(bo); free(sz); free(fr); free(sl); free(pb); return 0; }
    for (int k = 0; k < n0; k++) { bi[k] = q38cc_pool_blk(ch, k); bo[k] = (uint32_t)q38cc_pool_off(ch, k); }
    for (size_t j = 0; j < (size_t)L * E; j++) if (ch->pool_of[j] >= 0 && ch->pool_of[j] < n0) sz[ch->pool_of[j]] = q38cc_lstride(ch, (int)(j / E));
    for (int k = 0; k < ns; k++) { bi[n0 + k] = ch->pool_nb; bo[n0 + k] = (uint32_t)((size_t)k * mx); sz[n0 + k] = mx; fr[k] = n0 + k; }
    memcpy(pb, ch->pool_buf, (size_t)ch->pool_nb * sizeof(CcBuf *)); pb[ch->pool_nb] = sp;
    free(ch->pool_buf); free(ch->pool_bi); free(ch->pool_bo);
    ch->pool_buf = pb; ch->pool_nb++; ch->pool_bi = bi; ch->pool_bo = bo;
    ch->pl_sz = sz; ch->sw_free = fr; ch->sw_nfree = ns; ch->sw_slot = sl; ch->sw_scls = sl + (size_t)L * E; ch->sw_nslot = 0;
    ch->pool_cap = n0 + ns; ch->promo_swap = 1;
    return 1;
}
static const char *q38cc_pool_host(Q38CChain *ch, int k) {
    int ps = ch->pool_of[k];
    return ps < 0 ? NULL : q38cc_pool_hptr(ch, ps);
}
static int q38cc_promote_settle(Q38CChain *ch, Model *m);
/* ---- a decode step's pooled experts between the bus and the CPU ---------------------------
 * Not one or the other (q38cc_pd_*) but both at once: the device reads a share of the pooled experts over the bus
 * (their entries kept in the decode table: dm_tdb) while the CPU computes the others. The share is link / (link +
 * k R), R the CPU's rate in GB/s of expert bytes, k 1.85 at R >= 30 falling to 0.8 at R <= 12 (a CPU whose rate is
 * its compute's, not its memory's, leaves more to the bus), rounded to 0.05 between 0.10 and 0.95. It starts at
 * 0.55 x min(1, link / 20 GB/s) and follows the CPU's measured rate three times, after 12 then 48 decode steps with
 * 300 of its slots at least. Which pooled experts: a hash of the expert's index, so the table changes only when the
 * share does. Off on a card that shares the host's memory (its "bus" is the CPU's memory too) and with the int4
 * pool (no planar blocks in a decode step's GEMV). COLI_CUDA_CHAIN_POOL_BUS=0 off, =f a fixed share (0 to 1). */
static int q38cc_pb_want(const Q38CChain *ch, size_t k) {
    return ch->pb_cur > 0 && ch->dm_res[k] == 2 && ch->dm_host[k].g && (int)(((uint32_t)k * 2654435761u) >> 24) < ch->pb_cur;
}
/* expert k's entry in the decode table, dm_tdb[k] set to match: a pooled one's own where the bus takes it */
static const CcExpert *q38cc_tabd_entry(Q38CChain *ch, size_t k) {
    static const CcExpert none;
    const int b = q38cc_pb_want(ch, k);
    if (ch->dm_tdb) ch->dm_tdb[k] = (uint8_t)b;
    return ch->dm_res[k] >= 2 && !b ? &none : &ch->dm_host[k];
}
/* expert k is the device's in a step on the decode table: on the card, or read over the bus */
static int q38cc_tabd_dev(const Q38CChain *ch, size_t k) { return ch->dm_res[k] == 1 || (ch->dm_tdb && ch->dm_tdb[k]); }
/* layer i has a slot the CPU computes in a step on the decode table */
static int q38cc_partd_of(const Q38CChain *ch, int i, int E) {
    for (int e = 0; e < E; e++) if (!q38cc_tabd_dev(ch, (size_t)i * E + e)) return 1;
    return 0;
}
static double q38cc_pb_k(double r) { return r >= 30.0 ? 1.85 : r <= 12.0 ? 0.8 : 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8); }
static double q38cc_pb_share(double link, double r) {
    const double f = round(link / (link + q38cc_pb_k(r) * r) * 20.0) / 20.0;
    return f < 0.10 ? 0.10 : f > 0.95 ? 0.95 : f;
}
static int q38cc_pb_num_of(double f) { const int n = (int)(f * 256.0 + 0.5); return n < 0 ? 0 : n > 256 ? 256 : n; }
/* the share's start, once the pool is filled and the bus measured (q38cc_bus_probe) */
static void q38cc_pb_init(Q38CChain *ch) {
    ch->pb_num = 0; ch->pb_on = 0; ch->pb_win = 0; ch->pb_upd = 0; ch->pb_acc_ms = 0; ch->pb_acc_jobs = 0;
    ch->pb_ms0 = ch->pc_ms; ch->pb_jobs0 = ch->pc_pairs; ch->pb_link = ch->pc_bus_gbs;
    const char *e = getenv("COLI_CUDA_CHAIN_POOL_BUS");
    ch->pb_fix = e && *e && atof(e) > 0;   /* a share asked for: the CPU's path takes it */
    if (!ch->pool_cpu || ch->i4_pool || ch->pd_mode != 0 || coli_cuda_device_integrated(ch->dev) || (e && *e && atof(e) <= 0)) return;
    if (e && *e) ch->pb_num = q38cc_pb_num_of(atof(e) > 1 ? 1 : atof(e));
    else if (ch->pb_link > 0) {
        ch->pb_num = q38cc_pb_num_of(0.55 * (ch->pb_link < 20.0 ? ch->pb_link / 20.0 : 1.0)); ch->pb_on = 1;
    }
    if (ch->pb_num > 0)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts shared: %.2f of them read by the device over the bus (%.1f GB/s) while "
                        "the CPU computes the others%s (COLI_CUDA_CHAIN_POOL_BUS=0 off, =f fixes it)\n",
                ch->pb_num / 256.0, ch->pb_link, ch->pb_on ? ", the share following the CPU's measured rate" : "");
}
/* after a decode step on the CPU's path: the CPU's rate read over a window, the share moved to it */
static void q38cc_pb_window(Q38CChain *ch) {
    if (!ch->pb_on) return;
    ch->pb_acc_ms += ch->pc_ms - ch->pb_ms0; ch->pb_acc_jobs += ch->pc_pairs - ch->pb_jobs0;
    ch->pb_ms0 = ch->pc_ms; ch->pb_jobs0 = ch->pc_pairs;
    if (++ch->pb_win < (ch->pb_upd == 0 ? 12 : 48)) return;
    if (ch->pb_acc_jobs < 300) { if (ch->pb_win >= 2000) ch->pb_on = 0; return; }   /* too few pooled slots to read the CPU's rate */
    const double tc = ch->pb_acc_ms * 1e3 / (double)ch->pb_acc_jobs;   /* us a slot */
    ch->pb_acc_ms = 0; ch->pb_acc_jobs = 0; ch->pb_win = 0;
    if (++ch->pb_upd >= 3) ch->pb_on = 0;
    if (!(tc > 1.0) || ch->pool_stride == 0 || !(ch->pb_link > 0)) return;
    const double r = (double)ch->pool_stride / (tc * 1e-6) / 1e9, f = q38cc_pb_share(ch->pb_link, r), cur = ch->pb_num / 256.0;
    if (fabs(f - cur) < 0.025) return;
    fprintf(stderr, "[chain] qwen38: the CPU's pooled slots at %.0f us (%.1f GB/s), the bus %.1f GB/s: %.2f of them over the bus (was %.2f)\n",
            tc, r, ch->pb_link, f, cur);
    ch->pb_num = q38cc_pb_num_of(f);
}
/* the decode table rewritten at share `want` of 256 (between forwards) */
static int q38cc_pb_rewrite(Q38CChain *ch, Model *m, int want) {
    if (want == ch->pb_cur) return 1;
    ch->pb_cur = want;
    if (!ch->dm_tabd || !ch->dm_tdb || !ch->dm_read) return 1;
    const int L = m->c.layers, E = m->c.experts; const size_t ne = (size_t)L * E;
    CcExpert *td = (CcExpert *)malloc(ne * sizeof *td);
    if (!td) return 1;   /* the table as it was, dm_tdb with it */
    for (size_t k = 0; k < ne; k++) td[k] = *q38cc_tabd_entry(ch, k);
    for (int i = 0; i < L; i++) ch->dm_partd[i] = q38cc_partd_of(ch, i, E);
    const int ok = cc_begin() && cc_write(ch->dm_tabd, 0, td, ne * sizeof *td) && cc_submit(1);
    if (ok && ch->dm_tabdu) memcpy(cc_ptr(ch->dm_tabdu), td, ne * sizeof *td);
    free(td);
    return ok;
}
/* The pool's loan of the conversation's RAM (q38cc_pool_init) given back, before a forward of `rows` rows: while
 * what is free, less the K/V those rows write, is under ln_floor, the loan's last blocks go. Their experts are
 * the host's from the next frame on (the RAM cache or the file), the tables written first; one the card holds
 * loses only its copy. Between frames, nothing on its way. */
static void q38cc_loan_check(Q38CChain *ch, Model *m, int rows) {
    if (ch->ln_nb < 1 || !ch->pool_of) return;
    if (rows < 64) { if (++ch->ln_tick & 63) return; rows = 256; }   /* a decode step: every 64th, for the steps until the next */
    /* the host's K and V left to the pages (q38cc_hkv_lazy): a row's index keys alone come to the host's RAM */
    const Cfg *lc = &m->c;
    const double full = 2.0 * lc->kv_heads * lc->head_dim * q38_kv_es() + (double)lc->idx_dim * sizeof(float);
    const double tokb = q38cc_hkv_lazy(ch, m) && full > 0 ? ch->ln_tokb * ((double)lc->idx_dim * sizeof(float) / full) : ch->ln_tokb;
    const double blk = (double)((size_t)256 << 20), ahead = (double)rows * tokb;
    const double av = compat_mem_available_gb() * 1e9;
    if (av - ahead >= ch->ln_floor) return;
    int nr = (int)((ch->ln_floor + ahead - av) / blk) + 1;
    if (nr > ch->ln_nb) nr = ch->ln_nb;
    cc_finish();
    const int live = ch->own && ch->dm_read && ch->dm_host && ch->dm_res && ch->chg;   /* the chain's tables, written: their entries rewritten */
    if (live) {
        for (int t = 0; ch->npend && t < 1000; t++) { cc_finish(); if (!q38cc_promote_settle(ch, m)) return; }
        if (ch->npend) return;
    } else if (ch->npend) return;
    const int L = m->c.layers, E = m->c.experts, b1 = ch->ln_b0 + ch->ln_nb, b0 = b1 - nr;
    int out = 0, w = 0;
    for (size_t j = 0; j < (size_t)L * E; j++) {
        const int ps = ch->pool_of[j];
        if (ps < 0) continue;
        const int b = q38cc_pool_blk(ch, ps);
        if (b < b0 || b >= b1) continue;
        ch->pool_of[j] = -1; out++;
        if (live && ch->dm_res[j] == 2) {
            memset(&ch->dm_host[j], 0, sizeof(CcExpert));
            ch->dm_res[j] = 0; ch->dm_part[j / E] = 1; ch->chg[ch->nchg++] = (int32_t)j;
        }
    }
    for (int j = 0; j < ch->sw_nfree; j++) {   /* a spare place there (its expert went up to the card) */
        const int b = q38cc_pool_blk(ch, ch->sw_free[j]);
        if (b < b0 || b >= b1) ch->sw_free[w++] = ch->sw_free[j];
    }
    if (ch->sw_free) ch->sw_nfree = w;
    for (int b = b0; b < b1; b++) { cc_free(ch->pool_buf[b]); ch->pool_buf[b] = NULL; }
    ch->ln_nb -= nr; ch->ln_out += out; ch->ln_back += nr;
    if (live) { ch->stage_dirty = 1; (void)q38cc_promote_settle(ch, m); } else ch->dm_read = 0;   /* or the tables read again */
    fprintf(stderr, "[chain] qwen38: the conversation's K/V takes back %.2f GiB of the host pool's loan (%.1f GiB free; %d experts "
                    "the host's from here, %d in all; %d blocks still lent)\n", nr * blk / 1073741824.0, av / 1073741824.0, out, ch->ln_out, ch->ln_nb);
}
/* before a frame: the newcomers whose bytes landed take their slots; the entries rewritten
 * since the last frame to the device's table */
static int q38cc_promote_settle(Q38CChain *ch, Model *m) {
    int E = m->c.experts, w = 0;
    for (int p = 0; p < ch->npend; p++) {
        struct Q38CCPend *q = &ch->pend[p];
        if (!cc_host_up_done(q->ticket)) { ch->pend[w++] = *q; continue; }
        if (q->ring == -2) {   /* a swap's resident in its pool place: the pool's from here, its slot nobody's */
            const int v = q->k;
            ch->vslot[v] = -1; ch->owner[q->slot] = -1; ch->busy[q->slot] = 0; ch->pool_of[v] = q->place; ch->dm_res[v] = 2;
            if (!q38cc_pool_entry(ch, m, v / E, q->place, &ch->dm_host[v])) { memset(&ch->dm_host[v], 0, sizeof(CcExpert)); ch->dm_res[v] = 0; ch->dm_part[v / E] = 1; }
            ch->chg[ch->nchg++] = v;
            if (ch->sw_nslot < m->c.layers * E) { ch->sw_slot[ch->sw_nslot] = q->slot; ch->sw_scls[ch->sw_nslot++] = ch->ar_soff ? ch->ar_lcls[v / E] : 0; }
            ch->promo_victims++;
            continue;
        }
        if (ch->promo_swap && ch->pool_of[q->k] >= 0) { ch->sw_free[ch->sw_nfree++] = ch->pool_of[q->k]; ch->pool_of[q->k] = -1; }   /* its place spare */
        ch->vslot[q->k] = q->slot; ch->busy[q->slot] = 0; ch->dm_res[q->k] = 1;
        if (q->ring >= 0) ch->pr_fly[q->k] = 0;
        q38cc_vram_entry(ch, q->slot, q->k / E, &ch->dm_host[q->k]);
        ch->chg[ch->nchg++] = q->k;
    }
    ch->npend = w;
    if (!ch->nchg) return 1;
    int ok = cc_begin();
    const size_t F = sizeof(CcExpert) / 4;   /* offsets in floats */
    const int tabd = ch->pool_cpu && ch->dm_tabd;   /* the decode table: a slot back in the pool is the CPU's (pool_cpu) */
    CcRegion *rg = ch->dm_tabu && (!tabd || ch->dm_tabdu) ? (CcRegion *)malloc((size_t)ch->nchg * sizeof *rg) : NULL;
    if (rg) {   /* the entries into the mapped copies, then a kernel copies them over: no copy engine (cc_copy_regions) */
        CcExpert *tu = (CcExpert *)cc_ptr(ch->dm_tabu), *tdu = tabd ? (CcExpert *)cc_ptr(ch->dm_tabdu) : NULL;
        for (int j = 0; j < ch->nchg; j++) {
            const int k = ch->chg[j];
            tu[k] = ch->dm_host[k];
            if (tdu) tdu[k] = *q38cc_tabd_entry(ch, (size_t)k);
            rg[j] = (CcRegion){(size_t)k * F, (size_t)k * F, F};
        }
        ok = ok && cc_copy_regions(ch->dm_tab, ch->dm_tabu, rg, ch->nchg) && (!tdu || cc_copy_regions(ch->dm_tabd, ch->dm_tabdu, rg, ch->nchg));
        free(rg);
    } else
        for (int j = 0; j < ch->nchg && ok; j++) {
            const int k = ch->chg[j];
            ok = cc_write(ch->dm_tab, (size_t)k * F, &ch->dm_host[k], sizeof(CcExpert));
            if (ok && tabd) ok = cc_write(ch->dm_tabd, (size_t)k * F, q38cc_tabd_entry(ch, (size_t)k), sizeof(CcExpert));
        }
    ok = ok && cc_submit(1);
    if (ch->pool_cpu && ch->dm_tabd)   /* the changed layers' CPU slots */
        for (int j = 0; j < ch->nchg; j++) {
            const int i = ch->chg[j] / E;
            ch->dm_partd[i] = q38cc_partd_of(ch, i, E);
        }
    ch->nchg = 0; ch->stage_dirty = 1;
    return ok;
}
/* the promotions' copies gathered so far in one call (cc_host_up_many, Q38CC_UP_BATCH experts at
 * most): the pending entries from b0 on take its ticket; refused, their slots are nobody's again
 * (their bytes undefined) and their experts the pool's. 1 sent */
static int q38cc_pr_read(Model *m, int i, int e, char *dst, int64_t gb, int64_t db);
static int q38cc_up_flush(Q38CChain *ch, void **ud, const void **us, const size_t *ub, int *nu, int b0);
static int q38cc_up_flush_m(Q38CChain *ch, Model *m, void **ud, const void **us, const size_t *ub, int *nu, int b0) {
    if (ch->pr_n) {   /* the batch's experts from the file into their ring places, side by side */
        const int nr = ch->pr_n;
        #pragma omp parallel for schedule(dynamic, 1) if (nr > 1)
        for (int j = 0; j < nr; j++)
            q38cc_pr_read(m, ch->pr_i[j], ch->pr_e[j], (char *)cc_ptr(ch->pr_stage) + (size_t)ch->pr_ring[j] * ch->pr_slot_bytes, ch->pr_gb[j], ch->pr_db[j]);
        ch->pr_n = 0;
    }
    return q38cc_up_flush(ch, ud, us, ub, nu, b0);
}
static int q38cc_up_flush(Q38CChain *ch, void **ud, const void **us, const size_t *ub, int *nu, int b0) {
    if (!*nu) return 1;
    unsigned tk = 0;
    const int ok = cc_host_up_many(ud, us, ub, *nu, &tk);
    *nu = 0;
    if (ok) {
        for (int p = b0; p < ch->npend; p++) { ch->pend[p].ticket = tk; if (ch->pend[p].ring >= 0) ch->pr_ticket[ch->pend[p].ring] = tk; }
        return 1;
    }
    for (int p = b0; p < ch->npend; p++) {
        ch->owner[ch->pend[p].slot] = -1; ch->busy[ch->pend[p].slot] = 0; ch->dm_res[ch->pend[p].k] = ch->pend[p].ring >= 0 ? 0 : 2; ch->promos--;
        if (ch->pend[p].ring >= 0) { ch->pr_ticket[ch->pend[p].ring] = 0; ch->pr_fly[ch->pend[p].k] = 0; }
    }
    ch->npend = b0;
    return 0;
}
/* after a frame: this conversation's routes, and the promotions they earn */
/* the promotions' heat: layer i's routes of n rows (its ids in dm_idsd), then n rows' tick */
static void q38cc_heat_ids(Q38CChain *ch, Model *m, int i, int n, const int *ids) {
    const int E = m->c.experts, K = m->c.topk;
    for (int a = 0; a < n * K; a++) if (ids[a] >= 0 && ids[a] < E && ch->heat[(size_t)i * E + ids[a]] < 0xFFFFFFFFu) ch->heat[(size_t)i * E + ids[a]]++;
}
static void q38cc_heat_layer(Q38CChain *ch, Model *m, int i, int n) {
    q38cc_heat_ids(ch, m, i, n, (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * m->c.topk);
}
/* COLI_CUDA_CHAIN_HEAT_DECAY: the rows after which the promotions' heat halves (Q38CC_DECAY) */
static uint32_t q38cc_heat_decay(void) {
    static long v = -1;
    if (v < 0) { const char *e = getenv("COLI_CUDA_CHAIN_HEAT_DECAY"); v = e && atol(e) > 0 ? atol(e) : Q38CC_DECAY; }
    return (uint32_t)v;
}
static void q38cc_heat_tick(Q38CChain *ch, Model *m, int n) {
    if ((ch->heat_tick += (uint32_t)n) >= q38cc_heat_decay()) {
        ch->heat_tick = 0;
        for (size_t j = 0; j < (size_t)m->c.layers * m->c.experts; j++) ch->heat[j] >>= 1;
    }
}
/* The heat after a prompt, before the first decode step that follows it. A prompt's rows count as a decode step's
 * do, and 12564 of them leave an expert a third of them route to some 600 (the last 1024 rows', and half of what
 * the ones before left) where a 150-token answer gives its own experts 200 at most: nothing the answer routes to
 * was worth a resident's slot (a swap wants twice its heat), and the card kept the prompt's set through the answer.
 * The prompt's counts stay, in a decode step's measure: halved once for every doubling of its rows past 64, four
 * times at most. COLI_CUDA_CHAIN_HEAT_PROMPT=0: as they are. */
static void q38cc_heat_prompt(Q38CChain *ch, Model *m) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_HEAT_PROMPT"); on = !(e && *e == '0'); }
    const int S = ch->hp_rows;
    ch->hp_rows = 0;
    if (!on || !ch->heat || S < 128) return;
    int sh = 0;
    for (int r = S; r > 64 && sh < 4; r >>= 1) sh++;
    for (size_t j = 0; j < (size_t)m->c.layers * m->c.experts; j++) ch->heat[j] >>= sh;
}
/* COLI_CUDA_CHAIN_PROMOTE_PARTIAL=0: promotions only where the host pool holds every expert (as before) */
/* The experts the card leaves that a pool may lack and still keep the card's set and its swaps (q38cc_swap_init), not
 * the SSD's regime: one in COLI_CUDA_CHAIN_POOL_NEAR (32; 0: none). The pool takes the history's most used first, so
 * those it lacks are the coldest, and the host reads them from the RAM cache or the file as it does an expert the
 * mirrors put out. A RAM a few hundred MB short of every one (8095 of 8118 pooled) took the SSD's regime, its
 * promotions from the file and no swaps: an 8 GB card, Qwen4-35B-A3B IQ3_XXS, decode 91-104 tok/s against 114-117. */
#define Q38CC_POOL_NEAR 32
static int q38cc_pool_near(int left) {
    const char *e = getenv("COLI_CUDA_CHAIN_POOL_NEAR");
    const int d = e && *e ? atoi(e) : Q38CC_POOL_NEAR;
    return d > 0 ? left / d : 0;
}
static int q38cc_promote_partial_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_PARTIAL"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_PROMOTE_FILE: a forward's promotions from the file at most (32; each a read of its expert).
 * Qwen3.8-Flash-Next UD-IQ2_XS under a 24 GB RAM cap on an RTX PRO 4000, three answers of 256 tokens: 8 a forward
 * 13.9 / 6.6 / 6.5 s (the third slower than without promotions, 5.4-5.9: the card learns too slowly), 16
 * 13.8 / 5.7-5.9 / 4.1-4.5, 32 13.2 / 5.2 / 3.8 s and the least read at the third (0.5 GB against 2-3) */
static int q38cc_promote_file(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_FILE"); n = e && *e ? atoi(e) : 32; if (n < 0) n = 0; if (n > 64) n = 64; }
    return n;
}
/* a ring place whose copy landed (or never held one); -1 none */
static int q38cc_pr_place(Q38CChain *ch) {
    for (int r = 0; r < ch->pr_nslots; r++) {
        const unsigned t = ch->pr_ticket[r];
        if (!t) return r;
        if (t != ~0u && cc_host_up_done(t)) { ch->pr_ticket[r] = 0; return r; }
    }
    return -1;
}
/* layer i's expert e's raw blocks from the GGUF into dst as the pool lays them out: gate, up and down at
 * 0, Q38CC_PAD(gb) and 2 * Q38CC_PAD(gb) */
static int q38cc_pr_read(Model *m, int i, int e, char *dst, int64_t gb, int64_t db) {
    if (!g_q38_gguf) return 0;
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m, i, t);
    const int64_t eb[3] = {gb, gb, db};
    for (int k = 0; k < 3; k++) {
        if (!t[k] || t[k]->nbytes / m->c.experts != eb[k]) return 0;
        q38_gg_read(t[k], dst + (size_t)k * Q38CC_PAD(gb), (int64_t)e * eb[k], eb[k]);
    }
    return 1;
}
static void q38cc_promote_pick(Q38CChain *ch, Model *m, int n);
static int q38cc_pick_once_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_PICK_ONCE"); on = !(e && *e == '0'); }
    return on;
}
/* A prompt's routes (more rows than a decode step's, Q38CC_DM_ROWS) promote nothing, as the reference engine's prompt
 * borrows its cache's slots and gives them back, its cache adapting to decode steps alone: a prompt's experts are not
 * the answer's. Qwen4-35B-A3B IQ3_XXS on an 8 GB card, decode tok/s: answers 75.8/67.3 -> 77.7/70.0, an 88k prompt
 * 52.5/63.5 -> 54.3/65.0, 12k 56.1/65.4 -> 56.5/65.6. Q38_PROMPT_PROMOTE=1: the prompt's routes promote too, as before. */
static int q38cc_prompt_promote_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_PROMPT_PROMOTE"); on = e && *e == '1'; }
    return on;
}
static void q38cc_promote_books(Q38CChain *ch, Model *m, int n) {
    if (n > Q38CC_DM_ROWS && !q38cc_prompt_promote_on()) return;
    for (int i = 0; i < m->c.layers; i++) if (ch->dm_ran[i]) q38cc_heat_layer(ch, m, i, n);
    q38cc_heat_tick(ch, m, n);
    q38cc_promote_pick(ch, m, n);
}
/* the promotions from the routes of n rows each layer that ran has in dm_idsd: up to promo_rate
 * of the pool's experts they route to, hotter than the coldest of 64 slots drawn */
static void q38cc_promote_pick(Q38CChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    uint32_t **hist = rt_counts_all();
    #define Q38CC_HIST(j) (hist && hist[(j) / E] ? hist[(j) / E][(j) % E] : 0u)
    if (q38cc_braked(ch)) return;
    uint32_t *seen = NULL, stamp = 0;
    if (ch->pk_once) {
        if (!ch->pk_seen) ch->pk_seen = (uint32_t *)calloc((size_t)L * E, sizeof(uint32_t));
        if (ch->pk_seen) {
            if (!++ch->pk_stamp) { memset(ch->pk_seen, 0, (size_t)L * E * sizeof(uint32_t)); ch->pk_stamp = 1; }
            seen = ch->pk_seen; stamp = ch->pk_stamp;
        }
    }
    int done = 0, nu = 0, b0 = ch->npend, file = 0;   /* nu: the copies gathered for one call, from pending entry b0; file: from the file */
    void *ud[3 * Q38CC_UP_BATCH]; const void *us[3 * Q38CC_UP_BATCH]; size_t ub[3 * Q38CC_UP_BATCH];
    void *xd[3 * Q38CC_UP_BATCH]; const void *xs[3 * Q38CC_UP_BATCH]; size_t xb[3 * Q38CC_UP_BATCH];   /* the swaps' residents down */
    int xv[Q38CC_UP_BATCH], xslot[Q38CC_UP_BATCH], xpl[Q38CC_UP_BATCH], nx = 0;
    for (int i = 0; i < L && done < ch->promo_rate; i++) {
        if (!ch->dm_ran[i]) continue;
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        for (int a = 0; a < n * K && done < ch->promo_rate; a++) {
            int e = ids[a];
            if (e < 0 || e >= E) continue;
            int k = i * E + e;
            if (ch->dm_res[k] != 2 && !(ch->promo_partial && !ch->dm_res[k] && !ch->pr_fly[k])) continue;   /* on the card, or on its way */
            if (seen) { if (seen[k] == stamp) continue; seen[k] = stamp; }   /* its draws already made this call */
            /* a free slot, else the coldest of 64 drawn (none on its way); the exact arena's of the
             * layer's size class, and a slot carved from its room before any resident goes */
            int s = -1, v = -1;
            const int cls = ch->ar_soff ? ch->ar_lcls[i] : 0, nr = ch->ar_soff ? ch->ar_cn[cls] : ch->ar_n;
            for (int j = ch->sw_nslot - 1; j >= 0 && s < 0; j--) {   /* a slot a swap freed, of this class */
                const int r = ch->sw_slot[j], rc = ch->sw_scls[j];
                const int stale = ch->owner[r] >= 0 || ch->busy[r];
                if (!stale && rc != cls) continue;
                ch->sw_slot[j] = ch->sw_slot[--ch->sw_nslot]; ch->sw_scls[j] = ch->sw_scls[ch->sw_nslot];
                if (!stale) s = r;
            }
            for (int t = 0; t < 64 && nr > 0 && s < 0; t++) {
                ch->rng = ch->rng * 1664525u + 1013904223u;
                int r = (int)((ch->rng >> 8) % (unsigned)nr);
                if (ch->ar_soff) r = ch->ar_cls[cls][r];
                if (ch->busy[r]) continue;
                if (ch->owner[r] < 0) { s = r; v = -1; break; }
                int o = ch->owner[r];
                if (ch->promo_swap && ch->pool_of[o] >= 0) continue;   /* the pool's too: the mirrors' and a loan's to take (q38cc_swap_init) */
                if (ch->ln_full && ch->pool_of[o] < 0) continue;       /* its copy went with the pool's loan (q38cc_loan_check): it stays */
                if (v < 0 || ch->heat[o] < ch->heat[v] || (ch->heat[o] == ch->heat[v] && Q38CC_HIST(o) < Q38CC_HIST(v))) { v = o; s = r; }
            }
            if ((s < 0 || v >= 0) && ch->ar_soff && ch->ar_bump + ch->ar_lsl[i] <= ch->ar_bytes) {
                int r = q38cc_slot_add(ch, ch->ar_bump, cls);
                if (r >= 0) { ch->ar_bump += ch->ar_lsl[i]; s = r; v = -1; }
            }
            if (s < 0) continue;
            if (v >= 0 && !(ch->heat[k] > ch->heat[v] || (ch->heat[k] == ch->heat[v] && Q38CC_HIST(k) > Q38CC_HIST(v)))) continue;
            if (v >= 0 && ch->promo_swap) {   /* the resident down to a spare place first; its slot the next frame's */
                int64_t vg, vd; int pj = -1;
                const size_t need = q38cc_lstride(ch, v / E);
                if (!Q38CC_SWAP_GAIN(ch->heat[k], ch->heat[v]) || nx == Q38CC_UP_BATCH || !q38cc_pool_types(m, v / E, &vg, &vd)) continue;
                for (int j = ch->sw_nfree - 1; j >= 0 && pj < 0; j--) if (ch->pl_sz[ch->sw_free[j]] >= need) pj = j;
                if (pj < 0) continue;
                const int pl = ch->sw_free[pj];
                ch->sw_free[pj] = ch->sw_free[--ch->sw_nfree];
                char *hd = (char *)q38cc_pool_hptr(ch, pl); const char *sd = ch->ar_base + q38cc_slot_off(ch, s);
                xd[3 * nx] = hd; xs[3 * nx] = sd; xb[3 * nx] = (size_t)vg;
                xd[3 * nx + 1] = hd + Q38CC_PAD(vg); xs[3 * nx + 1] = sd + q38cc_slot_u(ch, v / E); xb[3 * nx + 1] = (size_t)vg;
                xd[3 * nx + 2] = hd + 2 * Q38CC_PAD(vg); xs[3 * nx + 2] = sd + q38cc_slot_d(ch, v / E); xb[3 * nx + 2] = (size_t)vd;
                xv[nx] = v; xslot[nx] = s; xpl[nx++] = pl;
                ch->busy[s] = 1; done++;
                continue;
            }
            int64_t gb, db;
            int ring = -1;
            const char *src = ch->dm_res[k] == 2 ? q38cc_pool_host(ch, k) : NULL;
            if (!q38cc_pool_types(m, i, &gb, &db)) continue;
            if (!src && ch->promo_partial && !ch->dm_res[k]) {   /* from the file: a free ring place, its read made with the batch's */
                if (file >= q38cc_promote_file() || ch->pr_n >= 64 || (ring = q38cc_pr_place(ch)) < 0) continue;
                char *pd = (char *)cc_ptr(ch->pr_stage) + (size_t)ring * ch->pr_slot_bytes;
                const int j = ch->pr_n++;
                ch->pr_i[j] = i; ch->pr_e[j] = e; ch->pr_ring[j] = ring; ch->pr_gb[j] = gb; ch->pr_db[j] = db;
                src = pd; ch->pr_ticket[ring] = ~0u;   /* taken until its batch's ticket */
                ch->pr_from_file++; file++;
            }
            if (!src) continue;
            if (ch->npend == ch->cpend) {
                int cap = ch->cpend ? 2 * ch->cpend : 64;
                struct Q38CCPend *np = (struct Q38CCPend *)realloc(ch->pend, (size_t)cap * sizeof *np);
                if (!np) { q38cc_up_flush_m(ch, m, ud, us, ub, &nu, b0); goto swaps; }
                ch->pend = np; ch->cpend = cap;
            }
            if (v >= 0) {   /* the victim to the pool, its entry rewritten before the next frame */
                ch->vslot[v] = -1; ch->dm_res[v] = 2;
                if (!(ch->pool_of && ch->pool_of[v] >= 0 && q38cc_pool_entry(ch, m, v / E, ch->pool_of[v], &ch->dm_host[v]))) {
                    memset(&ch->dm_host[v], 0, sizeof(CcExpert));
                    if (ch->promo_partial) { ch->dm_res[v] = 0; ch->dm_part[v / E] = 1; }   /* the host's step from the RAM cache or the file */
                }
                ch->chg[ch->nchg++] = v;
                ch->promo_victims++;
            }
            char *dst = ch->ar_base + q38cc_slot_off(ch, s);
            ud[nu] = dst; us[nu] = src; ub[nu++] = (size_t)gb;   /* gate, up and down, sent together below */
            ud[nu] = dst + q38cc_slot_u(ch, i); us[nu] = src + Q38CC_PAD(gb); ub[nu++] = (size_t)gb;
            ud[nu] = dst + q38cc_slot_d(ch, i); us[nu] = src + 2 * Q38CC_PAD(gb); ub[nu++] = (size_t)db;
            ch->owner[s] = k; ch->busy[s] = 1;
            if (ring >= 0) ch->pr_fly[k] = 1; else ch->dm_res[k] = 3;   /* a file's expert stays the host's until it lands */
            ch->pend[ch->npend++] = (struct Q38CCPend){k, s, 0, ring, -1};
            ch->promos++; done++;
            if (nu == 3 * Q38CC_UP_BATCH) {
                if (!q38cc_up_flush_m(ch, m, ud, us, ub, &nu, b0)) goto swaps;
                b0 = ch->npend;
            }
        }
    }
    q38cc_up_flush_m(ch, m, ud, us, ub, &nu, b0);
swaps:
    if (nx) {   /* the swaps' residents to their places, one ticket; refused: as they were */
        unsigned tk = 0; int ok = 1;
        if (ch->npend + nx > ch->cpend) {
            const int cap = ch->npend + nx + 64;
            struct Q38CCPend *np = (struct Q38CCPend *)realloc(ch->pend, (size_t)cap * sizeof *np);
            if (np) { ch->pend = np; ch->cpend = cap; } else ok = 0;
        }
        ok = ok && cc_host_down_many(xd, xs, xb, 3 * nx, &tk);
        for (int j = 0; j < nx; j++) {
            if (ok) ch->pend[ch->npend++] = (struct Q38CCPend){xv[j], xslot[j], tk, -2, xpl[j]};
            else { ch->busy[xslot[j]] = 0; ch->sw_free[ch->sw_nfree++] = xpl[j]; }
        }
    }
    #undef Q38CC_HIST
}
/* ---- the arena's end lent to a long prompt (COLI_CUDA_CHAIN_LEND, on) -------------------------
 * A prompt read layer by layer keeps every row's streams on the card (32 KiB a row) and runs a layer's routed experts
 * for as many rows a call as their scratch holds. A card short of the experts has given them all it had: a 12564-token
 * prompt on 7.4 GiB of free VRAM went in four segments of 4096 rows (each copying every expert the card lacks over the
 * bus again, 27 GiB in all) and in groups of 1024 rows (32 rows an expert, each call decoding every expert's weights
 * for a quarter of a tile). The prompt borrows the experts' room instead: the exact arena's last bytes below the K/V
 * mirrors' (q38cc_arena_carve), for a segment of up to Q38CC_LEND_SEG rows and a group of Q38CC_LEND_GROUP. The
 * residents there go back to the pool as a promotion's victim does (the prompt reads them from its staging like the
 * others) and their slots leave the books; the loan ends at the next forward (the MTP head's prefill reads the
 * segment's streams where they are), the slots come back and their experts with them, from the pool's page-locked
 * RAM or the file. Only where a prompt is longer than a segment; none where a resident there has no copy in the pool
 * and no layer is hybrid yet (it would make one). COLI_CUDA_CHAIN_LEND=0: as before. */
#define Q38CC_LEND_SEG 16384
#define Q38CC_LEND_GROUP 8192
/* COLI_CUDA_CHAIN_LEND_GROUP: the rows of a group in the loan (Q38CC_LEND_GROUP) */
static int q38cc_lend_group(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LEND_GROUP"); n = e && atoi(e) > 0 ? atoi(e) : Q38CC_LEND_GROUP; if (n > Q38CC_LEND_SEG) n = Q38CC_LEND_SEG; }
    return n;
}
/* COLI_CUDA_CHAIN_LM_MAPPED=0: a layer-major segment's streams on the card only (q38cc_forward_lm_run) */
#define Q38CC_LM_MAPPED_ROWS 4096
static int q38cc_lm_prof(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_PROF"); on = e && *e && *e != '0'; }
    return on;
}
static int q38cc_lm_mapped_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LM_MAPPED"); on = !(e && *e == '0'); }
    return on;
}
/* a long prompt's loan of a group's scratch alone (q38cc_forward_lm): its G rows' hidden rows, the hyper-connections',
 * the routes, the experts' hidden rows and the backend's float16 copies of the rows and hidden rows (cc_moe_scratch_lend) */
static size_t q38cc_lend_group_bytes(const Cfg *c, int G) {
    const size_t F = 4, H = (size_t)c->hidden, K = (size_t)c->topk;
    const size_t sz[7] = {(size_t)G * H * F, (size_t)G * H * F, (size_t)G * c->hc_count * F, (size_t)G * K * F, (size_t)G * K * F,
                          cc_moe_hid_floats(G, c->topk, 256, c->inter, c->experts) * F, ((size_t)G * H + (size_t)G * K * c->inter) * 2 + 256};
    size_t n = 0;
    for (int q = 0; q < 7; q++) n += (sz[q] + 255) / 256 * 256;
    return n;
}
/* Q38_LM_ROUTE_ONCE (on): a lent segment with hybrid layers keeps their mixed rows, injections and routes for all of its
 * rows (mg_wide), so their groups read them where q38cc_lmh_routes left them: those rows' mixer read went twice, once
 * for the routes and again in their group (an 88k-token prompt on an 8 GB card: 2.1 s of its 35.9) */
static int q38cc_route_once_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_ROUTE_ONCE"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_lend_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LEND"); on = !(e && *e == '0'); }
    return on;
}
/* The swaps' loan (q38cc_swap_init): the residents past `limit` the pool does not hold get a spare place each, their
 * bytes copied from the card and waited for, so that they leave as the pool's do and come back by a promotion's copy
 * (whose landing makes the place spare again). Without that the loan was refused beside such a pool, and a
 * 12564-token prompt went in two segments, each copying its layers' pooled experts (10.5 GB over the bus). 0: not
 * enough places, or a copy refused (the books as they were). */
static int q38cc_lend_places(Q38CChain *ch, Model *m, const size_t *csz, size_t limit) {
    const int E = m->c.experts;
    int need = 0;
    for (int k = 0; k < ch->ar_ncls; k++)
        for (int j = 0; j < ch->ar_cn[k]; j++) {
            const int r = ch->ar_cls[k][j], v = ch->owner[r];
            if (ch->ar_soff[r] + csz[k] > limit && v >= 0 && ch->pool_of[v] < 0) need++;
        }
    if (!need) return 1;
    if (need > ch->sw_nfree) return 0;
    int *xv = (int *)malloc(2 * (size_t)need * sizeof(int)), *xp = xv ? xv + need : NULL, nx = 0, ok = 1;
    if (!xv) return 0;
    void *xd[3 * Q38CC_UP_BATCH]; const void *xs[3 * Q38CC_UP_BATCH]; size_t xb[3 * Q38CC_UP_BATCH];
    unsigned tk = 0; int nb = 0;
    for (int k = 0; k < ch->ar_ncls && ok; k++)
        for (int j = 0; j < ch->ar_cn[k] && ok; j++) {
            const int r = ch->ar_cls[k][j], v = ch->owner[r];
            if (!(ch->ar_soff[r] + csz[k] > limit && v >= 0 && ch->pool_of[v] < 0)) continue;
            int64_t vg, vd; int pj = -1;
            const size_t sz = q38cc_lstride(ch, v / E);
            for (int q = ch->sw_nfree - 1; q >= 0 && pj < 0; q--) if (ch->pl_sz[ch->sw_free[q]] >= sz) pj = q;
            if (pj < 0 || ch->busy[r] || ch->dm_res[v] != 1 || !q38cc_pool_types(m, v / E, &vg, &vd)) { ok = 0; break; }
            const int pl = ch->sw_free[pj];
            ch->sw_free[pj] = ch->sw_free[--ch->sw_nfree];
            char *hd = (char *)q38cc_pool_hptr(ch, pl); const char *sd = ch->ar_base + q38cc_slot_off(ch, r);
            xd[3 * nb] = hd; xs[3 * nb] = sd; xb[3 * nb] = (size_t)vg;
            xd[3 * nb + 1] = hd + Q38CC_PAD(vg); xs[3 * nb + 1] = sd + q38cc_slot_u(ch, v / E); xb[3 * nb + 1] = (size_t)vg;
            xd[3 * nb + 2] = hd + 2 * Q38CC_PAD(vg); xs[3 * nb + 2] = sd + q38cc_slot_d(ch, v / E); xb[3 * nb + 2] = (size_t)vd;
            xv[nx] = v; xp[nx++] = pl; nb++;
            if (nb == Q38CC_UP_BATCH) { ok = cc_host_down_many(xd, xs, xb, 3 * nb, &tk); nb = 0; }
        }
    if (ok && nb) ok = cc_host_down_many(xd, xs, xb, 3 * nb, &tk);
    if (tk) {   /* the last ticket's copies land after the others': waited for, a failed batch's too (their places then spare again) */
        const double t1 = now_s();
        while (!cc_host_up_done(tk) && !cc_lost() && now_s() - t1 < 5.0) cc_finish();
        ok = ok && cc_host_up_done(tk);
    }
    for (int j = 0; j < nx; j++) {
        if (ok) { ch->pool_of[xv[j]] = xp[j]; ch->lend_down++; }
        else ch->sw_free[ch->sw_nfree++] = xp[j];
    }
    free(xv);
    return ok;
}
/* the arena's last `bytes` (a multiple of 256) below what the mirrors took: NULL none (the books as they were) */
/* the loan refused, said twice a reason at most: a prompt then goes in segments, each copying its layers' pooled experts again */
static char *q38cc_lend_no(Q38CChain *ch, int why, const char *what) {
    if (why >= 0 && why < 8 && ch->lend_said[why] < 2) {
        ch->lend_said[why]++;
        fprintf(stderr, "[chain] qwen38: a long prompt does not borrow the expert arena's end: %s\n", what);
    }
    return NULL;
}
/* The arena's end a loan may take beside the swaps: the residents there the pool does not hold each get a spare
 * place of their layer's size (q38cc_lend_places), so the loan ends where the first of them, from the arena's end
 * down, finds none (or is on its way). All of it where every one of them has a place. */
typedef struct { size_t end; int v, r; } Q38CCLendRes;
static int q38cc_lend_res_desc(const void *a, const void *b) {
    const size_t x = ((const Q38CCLendRes *)a)->end, y = ((const Q38CCLendRes *)b)->end;
    return x < y ? 1 : x > y ? -1 : 0;
}
static size_t q38cc_lend_cover(Q38CChain *ch, Model *m) {
    const int L = m->c.layers, E = m->c.experts;
    if (!ch->ar_soff || !ch->pool_of || !ch->promo_swap || ch->ar_n < 1) return (size_t)-1;
    size_t *csz = (size_t *)calloc((size_t)ch->ar_ncls, sizeof(size_t));
    Q38CCLendRes *res = (Q38CCLendRes *)malloc((size_t)ch->ar_n * sizeof *res);
    char *used = (char *)calloc((size_t)(ch->sw_nfree > 0 ? ch->sw_nfree : 1), 1);
    if (!csz || !res || !used) { free(csz); free(res); free(used); return 0; }
    for (int i = 0; i < L; i++) if (ch->ar_lcls[i] >= 0 && ch->ar_lcls[i] < ch->ar_ncls) csz[ch->ar_lcls[i]] = ch->ar_lsl[i];
    int n = 0;
    for (int k = 0; k < ch->ar_ncls; k++)
        for (int j = 0; j < ch->ar_cn[k]; j++) {
            const int r = ch->ar_cls[k][j], v = ch->owner[r];
            if (v >= 0 && ch->pool_of[v] < 0 && n < ch->ar_n) res[n++] = (Q38CCLendRes){ch->ar_soff[r] + csz[k], v, r};
        }
    qsort(res, (size_t)n, sizeof *res, q38cc_lend_res_desc);
    size_t cover = (size_t)-1;
    for (int a = 0; a < n; a++) {
        const size_t sz = q38cc_lstride(ch, res[a].v / E);
        int pj = -1;   /* as q38cc_lend_places picks: the last spare place that holds it */
        for (int q = ch->sw_nfree - 1; q >= 0 && pj < 0; q--) if (!used[q] && ch->pl_sz[ch->sw_free[q]] >= sz) pj = q;
        if (pj < 0 || ch->busy[res[a].r] || ch->dm_res[res[a].v] != 1) { cover = ch->ar_bytes > res[a].end ? ch->ar_bytes - res[a].end : 0; break; }
        used[pj] = 1;
    }
    free(csz); free(res); free(used);
    return cover;
}
static char *q38cc_lend(Q38CChain *ch, Model *m, size_t bytes) {
    if (!ch->own || !ch->ar_soff || !ch->ar_base || ch->lend_base || !ch->dm_host || !ch->dm_read || g_q38_mux_slots > 1)
        return q38cc_lend_no(ch, 0, "the arena is not the chain's, its tables are not read yet, or several conversations share it");
    bytes = (bytes + 255) / 256 * 256;
    if (bytes + ((size_t)256 << 20) > ch->ar_bytes) return q38cc_lend_no(ch, 1, "the experts would keep less than a quarter GiB");
    const double t0 = now_s();
    for (int t = 0; ch->npend && t < 1000; t++) { cc_finish(); if (!q38cc_promote_settle(ch, m)) return NULL; }
    if (ch->npend) return q38cc_lend_no(ch, 2, "promotions still on their way");
    const size_t limit = (ch->ar_bytes - bytes) / 256 * 256;
    const int L = m->c.layers, E = m->c.experts;
    size_t *csz = (size_t *)calloc((size_t)ch->ar_ncls, sizeof(size_t));
    if (!csz) return NULL;
    for (int i = 0; i < L; i++) if (ch->ar_lcls[i] >= 0 && ch->ar_lcls[i] < ch->ar_ncls) csz[ch->ar_lcls[i]] = ch->ar_lsl[i];
    int hyb = 0, n = 0, bad = 0;
    for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
    /* too few spare places: those residents come back from the file (q38cc_lend_back), as beside a hybrid layer */
    if (ch->promo_swap && !hyb && !q38cc_lend_places(ch, m, csz, limit)) {
        if (!g_q38_gguf) { free(csz); return q38cc_lend_no(ch, 3, "no spare pool places for the residents there the pool does not hold"); }
        hyb = 1;
    }
    for (int k = 0; k < ch->ar_ncls; k++)
        for (int j = 0; j < ch->ar_cn[k]; j++) {
            const int r = ch->ar_cls[k][j];
            if (ch->ar_soff[r] + csz[k] <= limit) continue;
            const int v = ch->owner[r];
            n++;
            bad |= ch->busy[r] || (v >= 0 && !hyb && !(ch->pool_of && ch->pool_of[v] >= 0));
        }
    struct Q38CCLent *lt = !bad && n ? (struct Q38CCLent *)malloc((size_t)n * sizeof *lt) : NULL;
    if (bad || (n && !lt)) { free(csz); return q38cc_lend_no(ch, 4, "a resident there has no copy in the pool and no layer is hybrid, or a slot is busy"); }
    int out = 0, w0 = 0;
    for (int k = 0; k < ch->ar_ncls; k++) {
        int w = 0;
        for (int j = 0; j < ch->ar_cn[k]; j++) {
            const int r = ch->ar_cls[k][j];
            if (ch->ar_soff[r] + csz[k] <= limit) { ch->ar_cls[k][w++] = r; continue; }
            const int v = ch->owner[r];
            lt[w0++] = (struct Q38CCLent){r, k, v};
            if (v >= 0) {   /* the resident to the pool, as a promotion's victim (q38cc_promote_pick) */
                ch->vslot[v] = -1; ch->dm_res[v] = 2;
                if (!(ch->pool_of && ch->pool_of[v] >= 0 && q38cc_pool_entry(ch, m, v / E, ch->pool_of[v], &ch->dm_host[v]))) {
                    memset(&ch->dm_host[v], 0, sizeof(CcExpert));
                    ch->dm_res[v] = 0; ch->dm_part[v / E] = 1;
                }
                ch->chg[ch->nchg++] = v;
                ch->owner[r] = -1; out++;
            }
            ch->busy[r] = 1;   /* the prompt's bytes for now */
        }
        ch->ar_cn[k] = w;
    }
    free(csz);
    free(ch->lent); ch->lent = lt; ch->nlent = n;
    ch->lend_ar_bytes = ch->ar_bytes; ch->lend_bump = ch->ar_bump;
    ch->ar_bytes = limit;
    if (ch->ar_bump > limit) ch->ar_bump = limit;
    ch->lend_base = ch->ar_base + limit; ch->lend_bytes = bytes;
    ch->stage_dirty = 1;
    if (!q38cc_promote_settle(ch, m)) return NULL;   /* the tables without them, before the next frame (the loan stands: q38cc_lend_back) */
    ch->lends++; ch->lend_out += (unsigned long long)out; ch->lend_ms += (now_s() - t0) * 1e3;
    return ch->lend_base;
}
/* the loan back: the segment's streams the host still waits for come down, the views go, the slots return to their
 * classes and the experts they held to them (the pool's by the promotions' copies, the others from the file) */
static void q38cc_lend_back(Q38CChain *ch, Model *m) {
    if (!ch->lend_base) return;
    const double t0 = now_s();
    Cfg *c = &m->c; const int E = c->experts, W = c->hc_width;
    const int alive = !cc_lost();
    if (ch->lz_h && ch->hyper_all && alive && cc_read(ch->hyper_all, 0, (float *)ch->lz_h, (size_t)ch->lz_n * W * 4)) ch->lazy_back++;
    ch->lz_h = NULL;
    if (alive) cc_finish();
    cc_free(ch->hyper_all); cc_free(ch->mg_x); cc_free(ch->mg_y); cc_free(ch->mg_inj); cc_free(ch->mg_ids); cc_free(ch->mg_w); cc_free(ch->mg_hid);
    ch->hyper_all = ch->mg_x = ch->mg_y = ch->mg_inj = ch->mg_ids = ch->mg_w = ch->mg_hid = NULL; ch->mg_cap = 0; ch->mg_wide = 0;
    cc_free(ch->hns); ch->hns = NULL; ch->hns_use = 0;
    cc_free(ch->hyf); ch->hyf = NULL; ch->h16 = 0;
    cc_free(ch->hns_inj); ch->hns_inj = NULL;
    if (alive) (void)cc_moe_scratch_lend(NULL, 0);   /* the backend's scratch its own again (q38cc_forward_lm's loan) */
    char *base = ch->lend_base; const size_t bytes = ch->lend_bytes, limit = ch->ar_bytes;
    ch->ar_bytes = ch->lend_ar_bytes;
    if (ch->lend_bump > limit) ch->ar_bump = ch->lend_bump;
    ch->lend_base = NULL; ch->lend_bytes = 0;
    for (int j = 0; j < ch->nlent; j++) {
        const struct Q38CCLent *q = &ch->lent[j];
        ch->busy[q->r] = 0; ch->owner[q->r] = -1;
        if (ch->ar_cn[q->cls] == ch->ar_cc[q->cls]) {   /* slots carved from the arena's room since took the list's places */
            const int nc = ch->ar_cc[q->cls] ? 2 * ch->ar_cc[q->cls] : 64;
            int *g = (int *)realloc(ch->ar_cls[q->cls], (size_t)nc * sizeof(int));
            if (!g) { ch->busy[q->r] = 1; continue; }   /* out of the books: its bytes stay unused */
            ch->ar_cls[q->cls] = g; ch->ar_cc[q->cls] = nc;
        }
        ch->ar_cls[q->cls][ch->ar_cn[q->cls]++] = q->r;
    }
    int np = 0, nf = 0;
    if (alive && ch->nlent) {
        /* the pool's: one call a batch, landed slots taken at the next settle (q38cc_promote_pick's books) */
        int nu = 0, b0 = ch->npend;
        void *ud[3 * Q38CC_UP_BATCH]; const void *us[3 * Q38CC_UP_BATCH]; size_t ub[3 * Q38CC_UP_BATCH];
        for (int j = 0; j < ch->nlent; j++) {
            const int k = ch->lent[j].k, r = ch->lent[j].r;
            if (k < 0 || ch->dm_res[k] != 2 || ch->vslot[k] >= 0) continue;
            const char *src = q38cc_pool_host(ch, k);
            int64_t gb, db;
            if (!src || !q38cc_pool_types(m, k / E, &gb, &db)) continue;
            if (ch->npend == ch->cpend) {
                int cap = ch->cpend ? 2 * ch->cpend : 64;
                struct Q38CCPend *npd = (struct Q38CCPend *)realloc(ch->pend, (size_t)cap * sizeof *npd);
                if (!npd) break;
                ch->pend = npd; ch->cpend = cap;
            }
            char *dst = ch->ar_base + q38cc_slot_off(ch, r);
            ud[nu] = dst; us[nu] = src; ub[nu++] = (size_t)gb;
            ud[nu] = dst + q38cc_slot_u(ch, k / E); us[nu] = src + Q38CC_PAD(gb); ub[nu++] = (size_t)gb;
            ud[nu] = dst + q38cc_slot_d(ch, k / E); us[nu] = src + 2 * Q38CC_PAD(gb); ub[nu++] = (size_t)db;
            ch->owner[r] = k; ch->busy[r] = 1; ch->dm_res[k] = 3;
            ch->pend[ch->npend++] = (struct Q38CCPend){k, r, 0, -1, -1};
            ch->promos++; np++;
            if (nu == 3 * Q38CC_UP_BATCH) { if (!q38cc_up_flush(ch, ud, us, ub, &nu, b0)) break; b0 = ch->npend; }
        }
        q38cc_up_flush(ch, ud, us, ub, &nu, b0);
        /* the others from the file, as the pool lays an expert out, into their slots through a view of the loan */
        int nq = 0;
        for (int j = 0; j < ch->nlent; j++) { const int k = ch->lent[j].k; nq += k >= 0 && !ch->dm_res[k] && ch->vslot[k] < 0 && !(ch->pr_fly && ch->pr_fly[k]); }
        size_t smax = 0;
        for (int i = 0; i < c->layers; i++) { int64_t gb, db; if (q38cc_pool_types(m, i, &gb, &db) && 2 * Q38CC_PAD(gb) + (size_t)db > smax) smax = 2 * Q38CC_PAD(gb) + (size_t)db; }
        char *fb = nq && smax && g_q38_gguf ? (char *)malloc((size_t)nq * smax) : NULL;
        int *fj = fb ? (int *)malloc((size_t)nq * sizeof(int)) : NULL;
        uint8_t *fok = fj ? (uint8_t *)calloc((size_t)nq, 1) : NULL;
        CcBuf *view = fok ? cc_buf_view(base, bytes) : NULL;
        if (view) {
            int q = 0;
            for (int j = 0; j < ch->nlent; j++) { const int k = ch->lent[j].k; if (k >= 0 && !ch->dm_res[k] && ch->vslot[k] < 0 && !(ch->pr_fly && ch->pr_fly[k])) fj[q++] = j; }
            #pragma omp parallel for schedule(dynamic, 4) if (nq > 1)
            for (int x = 0; x < nq; x++) {
                const int k = ch->lent[fj[x]].k; int64_t gb, db;
                fok[x] = (uint8_t)(q38cc_pool_types(m, k / E, &gb, &db) && q38cc_pr_read(m, k / E, k % E, fb + (size_t)x * smax, gb, db));
            }
            for (int x = 0; x < nq; x++) {
                if (!fok[x]) continue;
                const int k = ch->lent[fj[x]].k, r = ch->lent[fj[x]].r, i = k / E; int64_t gb, db;
                q38cc_pool_types(m, i, &gb, &db);
                const size_t o = (size_t)(ch->ar_base + q38cc_slot_off(ch, r) - base);
                const char *src = fb + (size_t)x * smax;
                if (o % 4 || q38cc_slot_u(ch, i) % 4 || q38cc_slot_d(ch, i) % 4 ||
                    !cc_write(view, o / 4, src, (size_t)gb) || !cc_write(view, (o + q38cc_slot_u(ch, i)) / 4, src + Q38CC_PAD(gb), (size_t)gb) ||
                    !cc_write(view, (o + q38cc_slot_d(ch, i)) / 4, src + 2 * Q38CC_PAD(gb), (size_t)db)) continue;
                ch->vslot[k] = r; ch->owner[r] = k; ch->dm_res[k] = 1;
                q38cc_vram_entry(ch, r, i, &ch->dm_host[k]);
                ch->chg[ch->nchg++] = k;
                nf++;
            }
            cc_finish();
            cc_free(view);
            for (int i = 0; i < c->layers; i++) {   /* a layer hybrid by the loan alone is whole again */
                int miss = 0;
                for (int e = 0; e < E && !miss; e++) miss = !ch->dm_res[(size_t)i * E + e];
                ch->dm_part[i] = miss;
            }
        }
        free(fb); free(fj); free(fok);
    }
    ch->nlent = 0; ch->stage_dirty = 1;
    ch->lend_pool += (unsigned long long)np; ch->lend_file += (unsigned long long)nf; ch->lend_back_ms += (now_s() - t0) * 1e3;
}
typedef struct { int i, e; uint32_t n; } Q38CCHot;
static int q38cc_hot_cmp(const void *a, const void *b) {
    const Q38CCHot *x = (const Q38CCHot *)a, *y = (const Q38CCHot *)b;
    if (x->n != y->n) return x->n > y->n ? -1 : 1;
    return x->i != y->i ? x->i - y->i : x->e - y->e;
}
static int q38cc_layer_cmp(const void *a, const void *b) {
    const Q38CCHot *x = (const Q38CCHot *)a, *y = (const Q38CCHot *)b;
    return x->i != y->i ? x->i - y->i : x->e - y->e;
}
static size_t q38_state_later(Model *m);   /* qwen38.c: the KV and state a serve allocates once it runs */
static size_t q38_ps_plan(const Model *m);   /* qwen38.c: the prefix store's budget (it fills as prompts are read) */
/* the grouped kernel's team: COLI_CUDA_CHAIN_POOL_THREADS, else the one the CPU probe found faster
 * (g_q38cc_pg_team, q38cc_pool_init: OpenMP's team or every logical CPU), else OpenMP's. The
 * launcher's team is the performance cores (omp_tune.h); the kernel unpacks blocks more than it
 * reads memory, and on an i5-13500 the 12 threads of its 6 P-cores and all 20 took a 452-token
 * prompt to 482-486 tok/s against 455-458 with 6 */
static int g_q38cc_pg_team;
static int q38cc_pg_threads(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_POOL_THREADS"); n = e && atoi(e) > 0 ? atoi(e) : 0; }
#ifdef _OPENMP
    return n > 0 ? n : g_q38cc_pg_team > 0 ? g_q38cc_pg_team : omp_get_max_threads();
#else
    return 1;
#endif
}
static int q38cc_pg_reserve(Q38CChain *ch, Model *m, int npc);
static int q38cc_pool_groups(const uint8_t *const *g, const int *o, int ng, const float *xg, int H, int I, int tg, int td,
                             float *gu, float *hh, float *dn, gq_act *ax, gq_act *ah);
/* the choice's measures (q38cc_pc_take), once the pool is filled. The bus: a copy of up to 256
 * MiB of the pool into the staging, timed twice, the second kept. */
static void q38cc_bus_probe(Q38CChain *ch) {
    if (!ch->dm_stage || ch->pool_nb < 1) return;
    size_t b = cc_bytes(ch->dm_stage), pb = cc_bytes(ch->pool_buf[0]);
    if (pb < b) b = pb;
    if (b > ((size_t)256 << 20)) b = (size_t)256 << 20;
    CcFetch f = {cc_ptr(ch->pool_buf[0]), 0, b};
    for (int k = 0; k < 2; k++) {
        double t0 = now_s();
        if (!cc_begin() || !cc_fetch(ch->dm_stage, &f, 1) || !cc_fetch_wait() || !cc_fetch_done() || !cc_submit(1)) { ch->pc_bus_gbs = 0; return; }
        double dt = now_s() - t0;
        ch->pc_bus_gbs = dt > 0 ? (double)b / dt / 1e9 : 0;
    }
}
/* The CPU: q38cc_pool_groups over nex of layer i's pooled experts ex (24 at most) at 7 rows each
 * (a 452-token prompt's experts averaged 5.5 to 6.9), twice; the second's time a slot in us, 0
 * when it did not run. A layer's types are its own: the caller spreads its layers. */
static double q38cc_cpu_probe(Q38CChain *ch, Model *m, int i, const int *ex, int nex) {
    Cfg *c = &m->c; int H = c->hidden, I = c->inter, E = c->experts, fg, fd;
    enum { R = 7, NX = 24 };
    if (nex > NX) nex = NX;
    if (nex < 1 || !qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100 || !q38cc_pg_reserve(ch, m, nex * R)) return 0;
    const uint8_t *g[NX]; int o[NX + 1];
    for (int q = 0; q < nex; q++) { if (!(g[q] = (const uint8_t *)q38cc_pool_host(ch, i * E + ex[q]))) return 0; o[q] = q * R; }
    o[nex] = nex * R;
    for (size_t k = 0; k < (size_t)nex * R * H; k++) ch->pg_x[k] = (float)((k * 2654435761u >> 16) & 1023) / 512.f - 1.f;
    double us = 0;
    for (int k = 0; k < 2; k++) {
        double t0 = now_s();
        if (!q38cc_pool_groups(g, o, nex, ch->pg_x, H, I, fg - 100, fd - 100, ch->pg_gu, ch->pg_hh, ch->pg_dn, ch->pg_ax, ch->pg_ah)) return 0;
        us = (now_s() - t0) * 1e6 / (nex * R);
    }
    return us;
}
static void q38cc_srv_up(Q38CChain *ch, Model *m);
static void q38cc_head_pool(Q38CChain *ch, Model *m);
static int q38cc_ms_on(void);
/* what the plan keeps for the system on a card that shares the host's memory (resource_plan.py's UNIFIED_SYSTEM_*:
 * 4 GiB, or 4% of the memory if more), in bytes; the RAM caches stop growing there too (q38_cache_grow_ok), the
 * prefix store's budget kept as well (it fills after them): sized past the pool's guess of their growth (a top-k wave
 * a layer) they took the rest a step at a time, the memory available down to 1 GB, then 2 GB with the store filling
 * after them */
static double q38cc_unified_floor(Model *m) {
    double total_gb = 0, now_gb = 0;
    compat_meminfo_gb(&total_gb, &now_gb);
    const double GiB = 1073741824.0, keep = total_gb * 0.04e9 > 4.0 * GiB ? total_gb * 0.04e9 : 4.0 * GiB;
    const double brake = keep + (double)q38_ps_plan(m);
    if (brake / 1e9 > g_q38_ram_floor_gb) g_q38_ram_floor_gb = brake / 1e9;
    return keep;
}
static void q38cc_pool_init(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    const char *on = getenv("COLI_CUDA_CHAIN_POOL"), *gbs = getenv("COLI_CUDA_CHAIN_POOL_GB");
    /* the int4-g64 sidecar's experts on the tier (g_q38_i4_tier): the pool holds their records as the sidecar
     * has them; a prompt chunk's GEMMs read their planar blocks (CcMoe.planar, the f16 GEMMs), a decode step's
     * slots are the CPU's (the server's), and the chain moves no expert between the card and the pool */
    const int i4 = ch && ch->dm_fmt == 4 && ch->dm_gs == 64 && g_q38_i4_tier && m->x4 && !m->x4->lb &&
                   coli_cuda_planar_rows(ch->dev, m->c.hidden, m->c.inter);
    if (!ch || !ch->ok || !ch->dm_on || !((ch->dm_fmt >= 100 && g_q38_gguf) || i4) || (on && *on == '0') || !cc_fetch_ready()) return;
    if (ch->peer) {   /* the other cards hold what the chain's card leaves; the host's step takes the rest from the RAM cache */
        fprintf(stderr, "[chain] qwen38: no host pool with more than one card (the experts on the other cards computed there)\n");
        return;
    }
    /* a card that reads host memory as it is (a GB10 on the late path, q38cc_late_want): the RAM cache's experts are
     * the device's already, and a page-locked pool beside it is a second copy in the same memory (Qwen3.8-Flash-Next
     * UD-Q6_K_XL with a DFlash2 drafter: a 6.78 GiB pool, the memory available down to 3 GB in a long prompt);
     * COLI_CUDA_CHAIN_POOL=1 makes one there anyway */
    if (q38cc_late_want(ch) && !(on && *on == '1')) {
        fprintf(stderr, "[chain] qwen38: no host pool: this card reads the experts in the RAM cache where they are "
                        "(" COLI_GPU_SW "_CHAIN_POOL=1: a pool anyway)\n");
        /* with no pool still what the pool's path does first on a card that shares the memory: the drafter's rows and
         * cache taken now, and the floor the RAM caches stop growing at raised to what the system keeps (#3428; the
         * floor stayed at 1 GB on a GB10). q38cc_late_load checks every slot, so the smaller caps this gives are safe */
        if (q38cc_df(m) && !df_reserve(&g_q38_df, ch->rows, m->kv_cap)) {
            fprintf(stderr, "[dflash] memory for the drafter's rows and cache refused: drafts off\n");
            cc_finish(); df_free(&g_q38_df);
        }
        q38cc_unified_floor(m);
        return;
    }
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t stride = 0;
    size_t *lst = (size_t *)malloc((size_t)L * sizeof(size_t));   /* each layer's expert bytes */
    if (!lst) return;
    for (int i = 0; i < L; i++) {
        int64_t gb, db;
        if (i4) { lst[i] = Q38CC_PAD(m->x4->record_bytes); if (lst[i] > stride) stride = lst[i]; continue; }
        if (!q38cc_pool_types(m, i, &gb, &db)) { fprintf(stderr, "[chain] qwen38: layer %d's expert rows are not whole words; no host pool\n", i); free(lst); return; }
        size_t b = 2 * Q38CC_PAD(gb) + Q38CC_PAD(db);
        lst[i] = b;
        if (b > stride) stride = b;
    }
    if (i4) {
        const Q38Int4Experts *x4 = m->x4;
        ch->i4_off[0] = (size_t)x4->code_bytes[0]; ch->i4_off[1] = (size_t)(x4->code_bytes[0] + x4->code_bytes[1]);
        ch->i4_off[2] = (size_t)x4->scale_off;
        ch->i4_off[3] = ch->i4_off[2] + (size_t)x4->scale_count[0] * sizeof(float);
        ch->i4_off[4] = ch->i4_off[3] + (size_t)x4->scale_count[1] * sizeof(float);
    }
    /* the pool and a prompt's staging at each layer's own expert size: unsloth's UD-IQ2_XS has layers
     * of 1.45 to 2.09 MB experts, and places of the largest took 49.8 GiB of RAM for its 40.3 GiB of
     * experts. COLI_CUDA_CHAIN_POOL_EXACT=0: the largest layer's for every place */
    const char *pxe = getenv("COLI_CUDA_CHAIN_POOL_EXACT");
    const int packed = !(pxe && *pxe == '0');
    if (!packed) { free(lst); lst = NULL; }
    #define Q38CC_LST(i) (lst ? lst[(i)] : stride)
    /* the experts the card leaves, the history's most used first, then the card's own (the pool
     * takes those too where RAM holds every expert: the chain then moves them, below) */
    Q38CCHot *hot = (Q38CCHot *)malloc((size_t)L * E * sizeof *hot);
    if (!hot) { free(lst); return; }
    uint32_t **hist = rt_counts_all();
    int left = 0, all = L * E, on_card = 0;
    /* Mirrors that start below 65536 positions (q38cc_reserve_planned) grow into the arena's end, and the experts
     * there leave the card for good (q38cc_arena_carve). Those count with the ones the card leaves, so the pool has
     * their copy and the device goes on reading them: without one they were the host's from the RAM cache or the
     * file (7.4 GiB free on the card, 19 GB of RAM: decode 78 tok/s before a 12564-token prompt, 37 after it). */
    size_t tail0 = (size_t)-1; int tail_n = 0;
    {   void *ab = NULL; size_t as = 0, au = 0, ad = 0; int an = 0; QtChainArena xa;
        const int st0 = g_q38cc_kv_start_fit, low0 = g_q38cc_kv_fit_low, st = low0 > 0 ? low0 : st0;   /* the start in effect */
        if (st > 0 && st < 65536 && !qt_chain_arena(&ab, &as, &au, &ad, &an) && qt_chain_arena_exact(&xa)) {
            const size_t rb0 = q38cc_reserve_bytes(m);
            g_q38cc_kv_fit_low = 0; g_q38cc_kv_start_fit = 0;
            const size_t rb1 = q38cc_reserve_bytes(m);
            g_q38cc_kv_start_fit = 2 * st;
            const size_t rb2 = q38cc_reserve_bytes(m);
            g_q38cc_kv_start_fit = st0; g_q38cc_kv_fit_low = low0;
            /* Their copies are of experts the card still has: in a pool short of the ones the card leaves each takes
             * the place of one the device would read. So the whole growth's (to 65536 positions) where RAM holds
             * them beside every expert the card leaves, the first doubling's where it holds half of those, none
             * below that (12 GB of free RAM, 1415 places: all 1450 of the growth's in them, decode 49 -> 38 tok/s). */
            int nl = 0, nt = 0, nt1 = 0;
            const size_t full0 = rb1 > rb0 && rb1 - rb0 < xa.bytes ? xa.bytes - (rb1 - rb0) : (size_t)-1;
            /* the first doubling's: the new mirrors whole (a growth frees the old ones as it takes the new, so the
             * arena gives all of them: 0.43 GiB at 16384 positions), twice what the reserve grows by, and a margin */
            size_t fz = rb2 > rb0 ? 2 * (rb2 - rb0) + ((size_t)32 << 20) : 0;
            /* and a long prompt's loan of a group's scratch there (it takes half of what the arena lends): 2048 rows,
             * twice. Mirrors in 4 bits grow by 0.12 GiB at 16384 positions and left the loan 75 MiB of the 2 x 80 a
             * group of 1024 asks (a 12564-token prompt on an 8 GB card: 8.3 s against 4.8 in float16) */
            if (fz && q38cc_lend_on()) fz += 2 * q38cc_lend_group_bytes(&m->c, 2048);
            const size_t first0 = fz && fz < xa.bytes ? xa.bytes - fz : (size_t)-1;
            for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
                const int k = qt_chain_slot(i, e);
                if (k < 0) nl++; else if (full0 != (size_t)-1 && (size_t)k * 256u >= full0) nt++;
                if (k >= 0 && first0 != (size_t)-1 && (size_t)k * 256u >= first0) nt1++;
            }
            const double GiB = 1073741824.0, sb = (double)q38cc_gguf_stride(m), later0 = q38cc_later(ch, m);
            const double have = compat_mem_available_gb() * 1e9 - 4.0 * GiB - later0;
            double every = 0;   /* a pool of every expert (below) has their copies as it is, the card's set first in its order */
            for (int i = 0; i < L; i++) every += (double)E * (double)Q38CC_LST(i);
            /* with the conversation's RAM on loan (below): their copies where that holds them and the swaps' spare
             * places beside every expert the card leaves, so a long prompt's loan of the arena's end finds them */
            const char *le = getenv("COLI_CUDA_CHAIN_POOL_LOAN");
            const int ctxl = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
            const double capl = !(le && *le == '0') && lst && !i4 && !(gbs && *gbs) && g_q38_mux_slots <= 1 && ctxl > Q38CC_LOAN_KEEP
                                    ? later0 * (1.0 - (double)Q38CC_LOAN_KEEP / (double)ctxl) : 0.0;
            const double sparel = (double)Q38CC_SWAP_SPARE * (double)stride;
            /* none only with a GiB to spare: the pool's own choice (below) reads the free memory again, and where the two
             * readings fell either side of the line the pool held neither every expert nor these (an 8 GB card, 19 GB
             * of RAM: 844 experts the host's after an 88k prompt, every layer hybrid, the answer 54 tok/s against 61) */
            const double tm = 1.0 * GiB;
            if (have >= every + tm || have + capl >= every + tm) tail0 = (size_t)-1;
            else if (have >= (double)(nl + nt) * sb || have + capl >= (double)(nl + nt) * sb + sparel) tail0 = full0;
            else if (have >= (double)nl * sb / 2 || have + capl >= (double)(nl + nt1) * sb + sparel) tail0 = first0;
        }
    }
    #define Q38CC_TAIL(i, e) (tail0 != (size_t)-1 && qt_chain_slot(i, e) >= 0 && (size_t)qt_chain_slot(i, e) * 256u >= tail0)
    for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
        ColiCudaTensor *g, *u, *d;
        if (qt_chain_resident(i, e, ch->dev, &g, &u, &d)) { if (!Q38CC_TAIL(i, e)) continue; tail_n++; }
        hot[left++] = (Q38CCHot){i, e, hist && hist[i] ? hist[i][e] : 0};
    }
    for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
        ColiCudaTensor *g, *u, *d;
        if (qt_chain_resident(i, e, ch->dev, &g, &u, &d) && !Q38CC_TAIL(i, e)) hot[left + on_card++] = (Q38CCHot){i, e, hist && hist[i] ? hist[i][e] : 0};
    }
    #undef Q38CC_TAIL
    if (tail_n)
        fprintf(stderr, "[chain] qwen38: %d experts at the arena's end, where the K/V mirrors grow, count with the ones the card "
                        "leaves: the pool takes their copy too\n", tail_n);
    if (!left) { free(hot); free(lst); return; }
    qsort(hot, (size_t)left, sizeof *hot, q38cc_hot_cmp);   /* the hottest first; those the pool takes then by layer (below) */
    const double GiB = 1073741824.0;
    int *out_l = (int *)calloc((size_t)L, sizeof(int));
    double left_b = 0;
    for (long long k = 0; k < left; k++) {
        if (out_l) out_l[hot[k].i]++;
        left_b += (double)Q38CC_LST(hot[k].i);
    }
    double grow = 0;   /* topk wave floor per layer rather than full cap across 40 layers */
    for (int i = 0; i < L; i++) {
        int want_slots = m->cache[i].cap < c->topk ? m->cache[i].cap : c->topk;
        int room = want_slots > m->cache[i].n ? want_slots - m->cache[i].n : 0;
        int out = out_l ? out_l[i] : 0;
        grow += (double)(room < out ? room : out) * (double)Q38CC_LST(i);
    }
    /* and the KV and state the serve allocates once it runs, which the free RAM does not show
     * yet (#2314: a host pool took the room of a 131072-token KV cache, whose allocation failed) */
    if (q38cc_df(m) && coli_cuda_device_integrated(ch->dev) && !df_reserve(&g_q38_df, ch->rows, m->kv_cap)) {
        /* the drafter's rows and its cache for the whole context, out of the same memory as this pool: taken at the
         * first forward they came out of what the system keeps (Qwen3.8-Flash-Next Q6 with its DFlash2 drafter at
         * 131072 positions on a GB10: about 5 GB, the memory available down to 0) */
        fprintf(stderr, "[dflash] memory for the drafter's rows and cache refused before the host pool: drafts off\n");
        cc_finish(); df_free(&g_q38_df);
    }
    const double avail_b = compat_mem_available_gb() * 1e9;
    /* on a card that shares the memory the prefix store's budget too: it fills from the first prompts on, out of what
     * the system keeps (a 10.6k prompt took 3.4 GB of it on a GB10); a card of its own leaves it the host's 4 GiB */
    const double later = q38cc_later(ch, m) + (coli_cuda_device_integrated(ch->dev) ? (double)q38_ps_plan(m) : 0.0);
    /* 4 GiB of the RAM stay free; 2 where 4 would leave no pool at all (a card of its own). The chain takes the experts' arena (its K/V
     * mirrors' growth, its promotions) only beside a pool, and a prompt's missed experts come from the disk without
     * one: 12 GB of free RAM beside 7.4 GiB of VRAM had none, and a prompt past the mirrors' first capacity found
     * no device memory for them (the chain off from then on). */
    double floor_b = !(gbs && *gbs) && !coli_cuda_device_integrated(ch->dev) && avail_b - 4.0 * GiB - grow - later < 1.0 * GiB ? 2.0 * GiB : 4.0 * GiB;
    /* a card that shares the host's memory (a GB10: coli_cuda_device_integrated) leaves what the plan keeps for the
     * system there (resource_plan.py's UNIFIED_SYSTEM_*: 4 GiB, or 4% of the memory if more) on top of the 4 GiB: its
     * tier is out of the same RAM already, and the 4 GiB alone went to the page cache and the RAM cache (Qwen3.8-
     * Flash-Next Q6 on a GB10: a 19.25 GiB pool after an 87.5 GB tier, the system left 0 GB) */
    if (coli_cuda_device_integrated(ch->dev)) floor_b += q38cc_unified_floor(m);
    const double grow_use = (avail_b - floor_b - later >= left_b) ? 0.0 : grow;
    double want = gbs && *gbs ? atof(gbs) * GiB : avail_b - floor_b - grow_use - later;
    size_t blk = (size_t)256 << 20;
    int per = (int)(blk / stride);
    long long fit = 0, fit0 = -1;
    if (lst) { double b = 0; while (fit < left && b + (double)lst[hot[fit].i] <= want) b += (double)lst[hot[fit++].i]; }
    else fit = want > 0 ? (long long)(want / (double)stride) : 0;
    if (fit > left) fit = left;
    double all_b = 0;   /* every expert's bytes in the pool */
    for (int i = 0; i < L; i++) all_b += (double)E * (double)Q38CC_LST(i);
    /* every expert, where RAM holds them (the CPU then computes none: no RAM cache to come) and
     * the chain may take the arena: an eviction then copies nothing back */
    int full = 0;
    {   void *ab; size_t as, au, ad; int an; QtChainArena xa;
        if (!i4 && !(gbs && *gbs) && q38cc_promote_rate() > 0 && left + on_card == all &&
            avail_b - floor_b - later >= all_b && (qt_chain_arena(&ab, &as, &au, &ad, &an) || qt_chain_arena_exact(&xa))) { full = 1; fit = all; }
        /* The K/V and state above are the whole context's, and a conversation writes them a position at a time: 7.0
         * GiB at 131072 positions, 0.67 after a 12564-token prompt. A pool short of every expert takes that RAM on
         * loan, less Q38CC_LOAN_KEEP positions': every expert where that holds them (the card's own last, the
         * promotions' regime above), else the ones the card leaves and the swaps' spare places, else as many of
         * those as it holds. The loan's experts are the coldest, in blocks of their own after the others', given
         * back from the last as the conversation grows (q38cc_loan_check). RTX PRO 4000 held to 8 GiB, 19 GB of
         * RAM, six E-cores, Qwen4-35B-A3B IQ3_XXS at 131072 positions: 5868 of the 7987 experts the card leaves
         * pooled without it, the others the host's. COLI_CUDA_CHAIN_POOL_LOAN=0: none. */
        const char *le = getenv("COLI_CUDA_CHAIN_POOL_LOAN");
        const int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
        const double base = avail_b - floor_b - later, spare_b = (double)Q38CC_SWAP_SPARE * (double)stride;
        const double cap = ctx > Q38CC_LOAN_KEEP ? later * (1.0 - (double)Q38CC_LOAN_KEEP / (double)ctx) : 0.0;
        if (!full && !(le && *le == '0') && lst && !i4 && !(gbs && *gbs) && g_q38_mux_slots <= 1 && cap >= (double)blk) {
            double w0 = -1;   /* the bytes of the places no loan holds */
            if (q38cc_promote_rate() > 0 && left + on_card == all && base + cap >= all_b &&
                (qt_chain_arena(&ab, &as, &au, &ad, &an) || qt_chain_arena_exact(&xa))) {
                full = 1; fit = all; ch->ln_full = 1; w0 = base;
            } else if (base - grow_use < left_b + spare_b) {
                if (base + cap >= left_b + spare_b) { fit = left; w0 = base - spare_b; }
                else {
                    want = base - grow + cap; w0 = base - grow; fit = 0;
                    double b = 0; while (fit < left && b + (double)lst[hot[fit].i] <= want) b += (double)lst[hot[fit++].i];
                }
            }
            if (w0 != -1) {
                double b = 0; fit0 = 0;
                while (w0 > 0 && fit0 < fit && b + (double)lst[hot[fit0].i] <= w0) b += (double)lst[hot[fit0++].i];
                if (fit0 >= fit) { fit0 = -1; ch->ln_full = 0; }
                ch->ln_tokb = later / (double)ctx; ch->ln_floor = floor_b - (floor_b >= 4.0 * GiB ? 1.0 : 0.25) * GiB;
                if (le && atof(le) >= 2.0) ch->ln_floor = atof(le) * GiB;   /* the free RAM a block goes back under */
            }
        }
    }
    if (per < 1 || fit < 1) {
        fprintf(stderr, "[chain] qwen38: no RAM for a host pool (%.1f GiB free less %.1f GiB, the RAM cache's %.1f GiB to come "
                        "and the serve's KV and state, %.1f GiB; " COLI_GPU_SW "_CHAIN_POOL_GB sets it)\n",
                avail_b / GiB, floor_b / GiB, grow_use / GiB, later / GiB);
        if (!i4 && q38cc_ms_on() && left > 0) {
            const size_t stage_max = Q38CC_PROMPT_STAGE + qt_stage_extra();
            if (stage_max >= stride && (ch->dm_stage = cc_buf(stage_max, CC_DEV))) {
                ch->dm_stage_cap = (int)(stage_max / stride);
                ch->dm_stage_size = stage_max;
                ch->pool_stride = stride;
                ch->pool_lst = lst;
                lst = NULL;
            }
        }
        free(out_l); free(hot); free(lst);
        return;
    }
    /* the routes the pool takes by the history (to the experts the card leaves), and each layer's of
     * them the pool holds (the hottest first: the first fit of them) */
    int *pl = (int *)calloc((size_t)L, sizeof(int));
    {   double hl = 0, ha = 0;
        for (int k = 0; k < left + on_card; k++) { ha += hot[k].n; if (k < left) hl += hot[k].n; }
        ch->pc_frac0 = ha > 0 ? hl / ha : (double)left / all;
        for (int k = 0; pl && k < (fit < left ? fit : left); k++) pl[hot[k].i]++;
    }
    /* a layer's pooled experts side by side: a prompt chunk's copies in few runs. The loan's stay coldest last, a
     * block's worth of them by layer */
    qsort(hot, (size_t)(fit0 >= 0 ? fit0 : fit), sizeof *hot, q38cc_layer_cmp);
    for (long long k = fit0; fit0 >= 0 && k < fit; k += per) qsort(hot + k, (size_t)(fit - k < per ? fit - k : per), sizeof *hot, q38cc_layer_cmp);
    /* packed: each place at its layer's size, a block's places side by side up to blk */
    int32_t *pbi = NULL; uint32_t *pbo = NULL; size_t *bsz = NULL;
    int nb = (int)((fit + per - 1) / per);
    if (lst) {
        pbi = (int32_t *)malloc((size_t)(fit > 0 ? fit : 1) * sizeof(int32_t)); pbo = (uint32_t *)malloc((size_t)(fit > 0 ? fit : 1) * sizeof(uint32_t));
        bsz = (size_t *)calloc((size_t)(fit > 0 ? fit : 1), sizeof(size_t));
        if (!pbi || !pbo || !bsz) { free(pbi); free(pbo); free(bsz); free(pl); free(out_l); free(hot); free(lst); return; }
        size_t o = 0; int b = 0;
        for (long long k = 0; k < fit; k++) {
            const size_t e = lst[hot[k].i];
            if (o + e > blk || (k == fit0 && o)) { bsz[b++] = o; o = 0; }   /* the loan's in blocks of their own */
            if (k == fit0) ch->ln_b0 = b;
            pbi[k] = b; pbo[k] = (uint32_t)o; o += e;
        }
        bsz[b] = o; nb = fit > 0 ? b + 1 : 0;
    }
    double t0 = now_s();
    ch->pool_buf = (CcBuf **)calloc((size_t)(nb > 0 ? nb : 1), sizeof(CcBuf *));
    ch->pool_of = (int32_t *)malloc((size_t)L * E * sizeof(int32_t));
    if (!ch->pool_buf || !ch->pool_of) { free(ch->pool_buf); free(ch->pool_of); ch->pool_buf = NULL; ch->pool_of = NULL; free(pl); free(out_l); free(hot); free(lst); free(pbi); free(pbo); free(bsz); return; }
    for (size_t j = 0; j < (size_t)L * E; j++) ch->pool_of[j] = -1;
    int got = 0;
    for (; got < nb; got++) {
        size_t bytes = lst ? bsz[got] : (size_t)(fit - (long long)got * per < per ? fit - (long long)got * per : per) * stride;
        if (!(ch->pool_buf[got] = cc_buf(bytes, CC_DOWN)) || !cc_dev_addr(ch->pool_buf[got])) { cc_free(ch->pool_buf[got]); ch->pool_buf[got] = NULL; break; }
    }
    if (lst) { long long k = 0; while (k < fit && pbi[k] < got) k++; fit = k; }   /* the places in the blocks it got */
    else if ((long long)got * per < fit) fit = (long long)got * per;
    ch->ln_nb = fit0 >= 0 && got > ch->ln_b0 ? got - ch->ln_b0 : 0;
    free(bsz);
    ch->pool_nb = got; ch->pool_per = per; ch->pool_stride = stride; ch->pool_n = (int)fit;
    ch->pool_bi = pbi; ch->pool_bo = pbo; ch->pool_lst = lst;
    double pool_b = 0;   /* the bytes its places take */
    for (long long k = 0; k < fit; k++) pool_b += (double)Q38CC_LST(hot[k].i);
    if (!(gbs && *gbs) && out_l && pl) {
        memset(pl, 0, (size_t)L * sizeof(int));
        for (long long k = 0; k < fit; k++) if (hot[k].i >= 0 && hot[k].i < L) pl[hot[k].i]++;
        /* with a loan: as the pool is once all of it went back (the experts there are the host's then) */
        const long long fc = fit0 >= 0 ? fit0 : fit;
        int *plc = fit0 >= 0 ? (int *)calloc((size_t)L, sizeof(int)) : NULL;
        double pool_c = pool_b;
        if (plc) { pool_c = 0; for (long long k = 0; k < fc; k++) { plc[hot[k].i]++; pool_c += (double)Q38CC_LST(hot[k].i); } }
        double rem_b = avail_b - floor_b - later - pool_c;
        if (rem_b < 0) rem_b = 0;
        const double per_l = rem_b / (double)L;
        for (int i = 0; i < L; i++) {
            const int pli = plc ? plc[i] : pl[i];
            int min_c = m->cache[i].cap < (fc >= left ? 1 : c->topk) ? m->cache[i].cap : (fc >= left ? 1 : c->topk);
            if (min_c < m->cache[i].n) min_c = m->cache[i].n;
            int max_c = m->cache[i].n + (out_l[i] > pli ? out_l[i] - pli : 0);
            int budget_c = m->cache[i].n + (int)(per_l / (double)Q38CC_LST(i));
            int new_c = budget_c;
            if (new_c > max_c) new_c = max_c;
            if (new_c < min_c) new_c = min_c;
            if (new_c < m->cache[i].cap) m->cache[i].cap = new_c;
        }
        free(plc);
    }
    free(out_l);
    double ta = now_s();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < (int)fit; k++) {
        if (i4) { q38_x4_read(m, hot[k].i, hot[k].e, (void *)q38cc_pool_hptr(ch, k), m->x4->record_bytes, "pread Qwen3.8 int4 expert (" COLI_GPU_W " host pool)"); continue; }
        const gguf_tensor *t[3]; q38_gg_expert_tensors(m, hot[k].i, t);
        int64_t gb, db; q38cc_pool_types(m, hot[k].i, &gb, &db);
        char *dst = (char *)q38cc_pool_hptr(ch, k);
        const int64_t eb[3] = {gb, gb, db}; const size_t off[3] = {0, Q38CC_PAD(gb), 2 * Q38CC_PAD(gb)};
        for (int q = 0; q < 3; q++) q38_gg_read(t[q], dst + off[q], (int64_t)hot[k].e * eb[q], eb[q]);
    }
    for (int k = 0; k < (int)fit; k++) ch->pool_of[(size_t)hot[k].i * E + hot[k].e] = k;
    if (i4) {
        ch->i4_pool = 1;
        ch->i4_lpool = (uint8_t *)calloc((size_t)L, 1);
        for (int k = 0; ch->i4_lpool && k < (int)fit; k++) ch->i4_lpool[hot[k].i] = 1;
    }
    /* a decode step's pooled experts: COLI_CUDA_CHAIN_POOL_READ=1 the device's over the bus, 0 the
     * CPU's, else measured on the machine (q38cc_pd_begin). The int4 pool's: the CPU's (a decode
     * step's GEMV reads no planar blocks) */
    const char *pr = getenv("COLI_CUDA_CHAIN_POOL_READ");
    ch->pool_cpu = i4 || !(pr && *pr == '1');
    ch->pd_mode = i4 ? 1 : pr && *pr == '1' ? 2 : pr && *pr == '0' ? 1 : 0;
    if (!i4 && q38cc_late_want(ch) && !(pr && *pr == '0')) { ch->pool_cpu = 0; ch->pd_mode = 2; }   /* the late path: the device reads the pool too */
    ch->dm_read = 0;   /* the table again, with the pool */
    /* a prompt chunk's staging: the most pooled experts any layer has, within Q38CC_PROMPT_STAGE
     * (the chain's reserve counted it) and what the expert budget gave it past that
     * (qt_stage_extra); a layer's past it are read where they are */
    int hmax = 0;
    int *lc = (int *)calloc((size_t)L, sizeof(int));   /* each layer's pooled experts (the loan's are not in its order) */
    for (int k = 0; lc && k < (int)fit; k++) if (++lc[hot[k].i] > hmax) hmax = lc[hot[k].i];
    const size_t stage_max = Q38CC_PROMPT_STAGE + qt_stage_extra();
    int pcap = (int)(stage_max / stride);
    if (pcap > hmax) pcap = hmax;
    size_t sbytes = (size_t)pcap * stride;
    if (lst) {   /* places at each layer's size: as many bytes as the layer that wants most has, within the same */
        sbytes = 0;
        for (int i = 0; lc && i < L; i++) {
            size_t b = (size_t)lc[i] * lst[i];
            if (b > sbytes) sbytes = b;
        }
        if (sbytes > stage_max) sbytes = stage_max;
        pcap = hmax;
    }
    if (!i4 && q38cc_ms_on() && sbytes < stage_max && left > 0 && (ch->dm_stage = cc_buf(stage_max, CC_DEV))) {
        /* Q38_MISS_STAGE: the whole of it (the chain's reserve counted it), for a prompt chunk's missed experts */
        sbytes = stage_max;
        if (pcap < (int)(stage_max / stride)) pcap = (int)(stage_max / stride);
    }
    /* the int4 pool stages nothing: a prompt chunk's GEMMs read its planar records over the bus (q38cc_stage_table
     * copies a GGUF's rows) */
    if (!i4 && pcap > 0 && sbytes > 0 && (ch->dm_stage || (ch->dm_stage = cc_buf(sbytes, CC_DEV)))) { ch->dm_stage_cap = pcap; ch->dm_stage_size = sbytes; }
    /* the staging: the GEMV kernels' word loads over the bus came at a third of its rate, a
     * copy in 16-byte loads first at the whole of it (Q38CC_STAGE places; past them, a step's
     * pooled experts are read where they are). None where the CPU takes the pool's slots: a
     * decode step's table then holds none of them and a prompt chunk has more slots than the
     * staging maps, while its kernel scanned every step's routes for nothing (3.8 us a layer of
     * a Qwen3.8 decode step on an RTX PRO 4000). Where the path is measured (pd_mode 0) the
     * staging is there for the steps over the bus and cc_moe has it only in those (q38cc_pd_set) */
    const char *pst = getenv("COLI_CUDA_CHAIN_POOL_STAGE");   /* 0: the kernels read the pool where it is (A/B) */
    int nst = (pst && *pst == '0') || (ch->pool_cpu && ch->pd_mode != 0) ? 0 : Q38CC_STAGE;
    if (nst && cc_moe_stage_ready() && (ch->pool_stage = cc_buf(CC_MOE_STAGE_MAP + (size_t)nst * stride, CC_DEV)) &&
        !cc_moe_stage(ch->pool_stage, stride, nst)) { cc_free(ch->pool_stage); ch->pool_stage = NULL; }
    ch->pd_stg = ch->pool_stage != NULL; ch->pd_st_slot = stride; ch->pd_st_n = nst;
    if (ch->pool_stage && ch->pool_cpu && !cc_moe_stage(NULL, 0, 0)) { cc_free(ch->pool_stage); ch->pool_stage = NULL; ch->pd_stg = 0; }
    else if (ch->pool_cpu) ch->pd_stg = 0;
    /* what a chunk stages, and the measures */
    ch->pc_stage_bytes = 0;
    for (int i = 0; pl && i < L; i++) ch->pc_stage_bytes += (double)(pl[i] < q38cc_stage_cap(ch, i) ? pl[i] : q38cc_stage_cap(ch, i)) * (double)q38cc_lstride(ch, i);
    free(pl); free(lc);
    if (ch->pool_cpu && fit > 0) {   /* the CPU's time a slot over four layers spread (hot: by layer now), for each team */
        q38cc_bus_probe(ch);
        int teams[2] = {0, 0}, nt = 1;
#ifdef _OPENMP
        teams[0] = omp_get_max_threads();
        if (coli_cpu_budget() > teams[0]) teams[nt++] = coli_cpu_budget();   /* never past a container's CPU quota (#2914) */
#endif
        for (int ti = 0; ti < nt; ti++) {
            g_q38cc_pg_team = teams[ti];
            double us = 0; int nl = 0;
            for (int t = 0; t < 4; t++) {
                int ex[24], nex = 0, li = t * L / 4;
                for (int k = 0; k < (int)fit && nex < 24; k++) if (hot[k].i == li) ex[nex++] = hot[k].e;
                double u = nex ? q38cc_cpu_probe(ch, m, li, ex, nex) : 0;
                if (u > 0) { us += u; nl++; }
            }
            us = nl ? us / nl : 0;
            if (us > 0 && (ch->pc_slot_us <= 0 || us < ch->pc_slot_us)) { ch->pc_slot_us = us; ch->pc_team = teams[ti]; }
        }
        g_q38cc_pg_team = ch->pc_team;
    }
    if (ch->pool_cpu && fit > 0) q38cc_pb_init(ch);   /* a decode step's pooled experts shared with the bus */
    if (ch->pool_cpu && fit > 0 && !ch->srv) q38cc_srv_up(ch, m);
    if (ch->srv && !ch->hd_tab) q38cc_head_pool(ch, m);
    if (ch->pool_n == all && full)
        fprintf(stderr, "[chain] qwen38: host pool, every expert (the %d the card leaves and its own %d) in %.2f GiB of page-locked RAM "
                        "the device reads over the bus (%.1f s to allocate, %.1f s to read; " COLI_GPU_SW "_CHAIN_POOL=0 off)\n",
                left, on_card, pool_b / GiB, ta - t0, now_s() - ta);
    else
        fprintf(stderr, "[chain] qwen38: host pool, %d of the %d experts the card leaves in %.2f GiB of page-locked RAM the device "
                        "reads over the bus, the history's most used first (%.1f s to allocate, %.1f s to read; " COLI_GPU_SW "_CHAIN_POOL=0 off, "
                        COLI_GPU_SW "_CHAIN_POOL_GB sets it)\n",
                ch->pool_n, left, pool_b / GiB, ta - t0, now_s() - ta);
    if (ch->ln_nb > 0)
        fprintf(stderr, "[chain] qwen38: %lld of the pool's experts (%d blocks of 256 MiB) in RAM the conversation's K/V takes later "
                        "(%.2f GiB at the whole context): given back as it grows, a block when less than %.1f GiB is free "
                        "(COLI_CUDA_CHAIN_POOL_LOAN=0: none)\n", fit - fit0, ch->ln_nb, later / GiB, ch->ln_floor / GiB);
    if (ch->pool_stage) fprintf(stderr, "[chain] qwen38: a step's pooled experts copied to the device first (%d places, %.1f MiB%s)\n",
                                nst, (double)nst * stride / 1048576.0, ch->pool_cpu ? "; in a decode step over the bus" : "");
    ch->dm_skip_on = cc_wait_host_if_ready();
    { const char *e = getenv("COLI_CUDA_CHAIN_HOST_SKIP"); if (e && *e == '0') ch->dm_skip_on = 0; }
    if (ch->pool_cpu && ch->pd_mode == 0)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts on the CPU or read by the device over the bus, whichever "
                        "the first decode steps measure faster (" COLI_GPU_SW "_CHAIN_POOL_READ=1 the bus, 0 the CPU)\n");
    if (ch->dm_stage) {
        int pmin = q38cc_stage_cap(ch, 0), pmax = pmin;
        for (int i = 1; i < L; i++) { int q = q38cc_stage_cap(ch, i); if (q < pmin) pmin = q; if (q > pmax) pmax = q; }
        fprintf(stderr, "[chain] qwen38: a prompt chunk's layer's pooled experts copied to the device while the layers "
                        "before it run (%d to %d places a layer, %.1f MiB; the most a layer has: %d%s)\n",
                pmin, pmax, (double)ch->dm_stage_size / 1048576.0, hmax, ch->pool_lst ? "; each at its layer's size" : "");
    }
    if (ch->pool_cpu && ch->dm_stage && ch->pc_bus_gbs > 0 && ch->pc_slot_us > 0 && ch->pc_frac0 > 0) {
        const double slot_ms = (double)m->c.topk * L * ch->pc_frac0 * ch->pc_slot_us / 1e3;   /* a prompt row's on the CPU */
        const double rows = Q38CC_PC_BUS * ch->pc_stage_bytes / ch->pc_bus_gbs / 1e6 / slot_ms;
        fprintf(stderr, "[chain] qwen38: a prompt's pooled experts on the CPU where that takes at most %.1f times their copy (%.2f GB "
                        "a chunk at %.1f GB/s; %.1f us a slot on the CPU's %d threads, %.1f %% of the routes to the pool by the history): "
                        "prompts of up to about %d rows (" COLI_GPU_SW "_CHAIN_POOL_CPU_ROWS=%d at most, 0 off)\n",
                Q38CC_PC_BUS, ch->pc_stage_bytes / 1e9, ch->pc_bus_gbs, ch->pc_slot_us, q38cc_pg_threads(), 100.0 * ch->pc_frac0,
                rows < q38cc_pc_rows() ? (int)rows : q38cc_pc_rows(), q38cc_pc_rows());
    }
    free(hot);
    if (ch->pool_n == all && full) q38cc_promote_init(ch, m);
    /* the partial pool's promotions where the pool lacks experts the card leaves (the SSD's regime). A pool that
     * holds every one of them but not the card's own (a RAM cap the card's set leaves room in) keeps the card's
     * set: a promotion there put out an expert RAM held nowhere else, which the file then gave back (an RTX 5090,
     * Qwen3.8 IQ1_M at --ram 16: 1671 of 1671 pooled, 0.3-1.4 GB read a request, decode 15-55% slower) */
    else if (q38cc_promote_partial_on() && q38cc_promote_rate() > 0 && g_q38_gguf && !(gbs && *gbs) && ch->pool_n > 0 &&
             ch->pool_n >= left - q38cc_pool_near(left)) {
        if (ch->pool_n >= left)
            fprintf(stderr, "[chain] qwen38: the host pool holds every expert the card leaves (%d): the card keeps its set, no "
                            "promotions from the file\n", ch->pool_n);
        else
            fprintf(stderr, "[chain] qwen38: the host pool holds %d of the %d experts the card leaves, the history's coldest out "
                            "(" COLI_GPU_SW "_CHAIN_POOL_NEAR): the card keeps its set, no promotions from the file; the host reads the "
                            "others\n", ch->pool_n, left);
        /* mirrors that start below the context's (q38cc_reserve_planned) grow from the experts' arena, which is the
         * chain's only once it owns the slots: without them a 12564-token prompt found the mirrors' growth refused
         * and took the per-matrix path (12 GiB free on the card, 19 GB of RAM: 205 s, decode 11 tok/s after it).
         * The slots are the chain's here too, no promotion made (the card keeps its set); an expert the mirrors
         * put out has no copy in this pool and is the host's from then on, from the RAM cache or the file. */
        if ((g_q38cc_kv_start_fit > 0 && g_q38cc_kv_start_fit < 65536) || g_q38cc_kv_fit_low > 0 || q38cc_swap_init(ch, m)) {
            if (!ch->promo_swap) q38cc_swap_init(ch, m);
            ch->carve_host = 1;
            if (!q38cc_promote_init(ch, m)) ch->carve_host = ch->promo_swap = 0;
        }
    }
    else if (q38cc_promote_partial_on() && q38cc_promote_rate() > 0 && g_q38_gguf && !(gbs && *gbs) && ch->pool_n > 0 && ch->pool_of) {
        /* the SSD's regime: the card learns the conversation from the experts the pool and the file give it */
        size_t mx = 0;
        for (int i = 0; i < L; i++) { int64_t gb, db; if (q38cc_pool_types(m, i, &gb, &db) && 2 * Q38CC_PAD(gb) + (size_t)db > mx) mx = 2 * Q38CC_PAD(gb) + (size_t)db; }
        const int nr = 64;
        ch->pr_ticket = (unsigned *)calloc((size_t)nr, sizeof(unsigned));
        ch->pr_fly = (uint8_t *)calloc((size_t)all, 1);
        if (mx && ch->pr_ticket && ch->pr_fly && cc_reserve(&ch->pr_stage, (size_t)nr * mx, CC_UP)) {
            ch->pr_nslots = nr; ch->pr_slot_bytes = mx; ch->promo_partial = 1;
            if (q38cc_promote_init(ch, m))
                fprintf(stderr, "[chain] qwen38: promotions with %d of the %d experts the card leaves in the pool: the others come up from "
                                "the file (%d places of %.2f MiB in page-locked RAM; " COLI_GPU_SW "_CHAIN_PROMOTE_PARTIAL=0: none)\n",
                        ch->pool_n, left, nr, mx / 1048576.0);
            else { ch->promo_partial = 0; ch->pr_nslots = 0; cc_free(ch->pr_stage); ch->pr_stage = NULL; }
        }
    }
    #undef Q38CC_LST
}
static int q38cc_dm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE"); on = !(e && *e == '0'); }
    return on;
}
/* More than one card in the tier: the chain's frame on one, and a step's slots whose expert the tier holds on another
 * card computed there, its rows sent with the host's step and its results back to the host, which adds them to its
 * row (q38_moe_decode_grouped with dev_in 2) before the device sums its own slots on top. Without it (0) every routed
 * expert left the frame for the host's step outside the chain: an RTX 3090 with an RTX 3060 decoded with 6.8 ms a step
 * of waiting and 7.1 ms of experts outside the chain. COLI_CUDA_CHAIN_PEER=0: that path. */
static int q38cc_peer_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PEER"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_dm_able(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk, L = c->layers;
    const char *g = getenv("Q38_MOE_GROUPED");
    if (!q38cc_dm_wanted() || !cc_moe_ready() || E <= 0 || E > CC_ROUTE_EMAX || K < 1 || K > 32 || rt_fp ||
        g_q38_act || g_q38_dump || g_q38_cov || (g && g[0] == '0') || !qt_experts_on() || qt_chain_devices() < 1 ||
        (qt_chain_devices() > 1 && !q38cc_peer_wanted())) return 0;
    if (c->hidden % 32 || c->inter % 32 || c->hidden > CC_MOE_DIM_MAX || c->inter > CC_MOE_DIM_MAX) return 0;
    if (!qt_chain_format(&ch->dm_fmt, &ch->dm_gs) || (ch->dm_fmt == 4 && (ch->dm_gs < 16 || ch->dm_gs % 16))) return 0;
    /* the host's share of a step takes its distinct experts in waves of the RAM cache's slots
     * (q38_moe_decode_grouped), so a cache of one slot or more serves it */
    for (int i = 0; i < L; i++) {
        if (!(q38_layer_int4(m, i) || g_q38_gguf) || m->cache[i].cap < 1) return 0;
        int fg, fd;
        if (ch->dm_fmt >= 100 && (!qt_chain_layer_format(i, &fg, &fd) || !cc_moe_block_type(fg - 100) || !cc_moe_block_type(fd - 100)))
            return 0;
    }
    ch->peer = qt_chain_devices() > 1;
    qt_chain_card(ch->peer ? ch->dev : -1);   /* a prompt chunk's groups on the other cards (qt_peer_group) */
    return 1;
}
/* After the tier's warm start (q38_tier_warm): q38cc_setup turned a decode step's routed experts in the frame off
 * when a layer's RAM cache had fewer slots than a step's distinct experts (q38cc_dm_able), before anything was on
 * the card. With every routed expert on the card the host computes none, so the cache needs those slots but none
 * of their memory: empty caches are given them and the frame takes the experts. An A/B on an RTX 5090 (a
 * 256-expert GGUF, every expert in VRAM) with `--ram 16`: 54 slots a layer, every expert on the host, 30-32 tok/s
 * and 8.5-10.3 GB read a request; with 80 slots 47-48 tok/s and nothing read. */
static void q38cc_dm_recheck(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok || ch->dm_on) return;
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    const int need = Q38CC_DM_ROWS * K < E ? Q38CC_DM_ROWS * K : E;
    int short_slots = 0;
    for (int i = 0; i < L; i++) {
        if (m->cache[i].cap >= need) continue;
        if (m->cache[i].n) return;   /* experts already in it: its table stays */
        short_slots = 1;
    }
    if (!short_slots) return;   /* q38cc_dm_able said no for another reason */
    for (int i = 0; i < L; i++)
        for (int e = 0; e < E; e++) {
            ColiCudaTensor *g, *u, *d;
            if (!qt_chain_resident(i, e, ch->dev, &g, &u, &d)) return;   /* the host would compute some */
        }
    if (!(ch->dm_cap0 = malloc((size_t)L * sizeof(int)))) return;
    for (int i = 0; i < L; i++) ch->dm_cap0[i] = m->cache[i].cap;
    for (int i = 0; i < L; i++)
        if (m->cache[i].cap < need && q38_cache_slots_set(&m->cache[i], need)) { q38cc_dm_caps_back(ch, m); return; }
    ch->dm_on = q38cc_dm_able(ch, m);
    if (!ch->dm_on) { q38cc_dm_caps_back(ch, m); return; }
    q38cc_head_card(ch, m);
    fprintf(stderr, "[chain] qwen38: every routed expert on the card: the layers' RAM caches take %d slots (none of them "
                    "filled) and a decode step's routed experts run in the frame\n", need);
}
static int q38cc_stage_table(Q38CChain *ch, Model *m);
/* the other cards' tables (p2), from the tier's residents as dm_begin read them: each expert another card holds in
 * that card's table (the first card's that does), dm_tabs every card's, dm_partp the layers with an expert on none */
static int q38cc_p2_tables(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    const size_t ne = (size_t)L * E;
    for (int p = 0; p < ch->pn; p++) memset(ch->p_host[p], 0, ne * sizeof(CcExpert));
    memcpy(ch->dm_hosts, ch->dm_host, ne * sizeof(CcExpert));
    for (int i = 0; i < L; i++) {
        int miss = 0, any = 0;
        for (int e = 0; e < E; e++) {
            const size_t j = (size_t)i * E + e;
            if (ch->dm_res[j] != Q38CC_PEER) { miss |= !ch->dm_res[j]; continue; }
            int got = 0;
            for (int p = 0; p < ch->pn && !got; p++) {
                ColiCudaTensor *g, *u, *d; CcExpert *x = &ch->p_host[p][j];
                got = qt_chain_resident(i, e, ch->pdev[p], &g, &u, &d) && cc_tensor_dev(g, &x->g, &x->gs, NULL) &&
                      cc_tensor_dev(u, &x->u, &x->us, NULL) && cc_tensor_dev(d, &x->d, &x->ds, NULL);
                if (got) ch->dm_hosts[j] = *x; else memset(x, 0, sizeof *x);
            }
            if (got) any = 1;
            else { ch->dm_res[j] = 0; miss = 1; }   /* gone from every card: the host's */
        }
        ch->p_any[i] = (uint8_t)any; ch->dm_partp[i] = miss;
    }
    int ok = cc_begin() && cc_write(ch->dm_tabs, 0, ch->dm_hosts, ne * sizeof(CcExpert));
    for (int p = 0; ok && p < ch->pn; p++) ok = cc_write(ch->ptabc[p], 0, ch->p_host[p], ne * sizeof(CcExpert));
    ok = ok && cc_submit(1);
    for (int p = 0; ok && p < ch->pn; p++) {
        cc_device(ch->pdev[p]);
        ok = cc_begin() && cc_write(ch->ptab[p], 0, ch->p_host[p], ne * sizeof(CcExpert)) && cc_submit(1);
        cc_device(ch->dev);
    }
    return ok;
}
/* expert e of layer i on one of the tier's cards other than the chain's */
static int q38cc_peer_resident(const Q38CChain *ch, int i, int e) {
    for (int k = 0; k < qt_chain_devices(); k++) {
        const int d = qt_chain_device(k);
        ColiCudaTensor *g, *u, *dn;
        if (d >= 0 && d != ch->dev && qt_chain_resident(i, e, d, &g, &u, &dn)) return 1;
    }
    return 0;
}
/* the step's buffers, and the table when the tier's residents moved (the tier held) */
/* the routed experts' scratch for ch->rows rows: their routes up and down, their hidden rows and
 * sum, the experts' table */
static int q38la_on(void);
/* the late path (late_on): a card that reads host addresses as they are and shares the host's memory, a GGUF's experts
 * (the RAM cache holds their rows as the file has them; q38cc_late_load checks each); COLI_CUDA_CHAIN_LATE=0 off.
 * Qwen3.8-Flash-Next Q6 on a GB10 computed 32 missed experts a token on the CPU at 868 us each; the device reads
 * one there in about 31 us (163 GB/s of malloc'd memory) */
static int q38cc_late_want(Q38CChain *ch) {
    static int env = -1;
    if (env < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LATE"); env = !(e && *e == '0'); }
    return env && ch && ch->dm_fmt >= 100 && g_q38_gguf && coli_cuda_device_integrated(ch->dev) && coli_cuda_device_ats(ch->dev);
}
#define Q38CC_LATE_MAX (Q38CC_DM_ROWS * 32)
/* COLI_CUDA_CHAIN_PEER_COPY (on): a decode step's slots on the other cards in the frame (Q38CChain.p2), not through
 * the host. On two L4s with Qwen4-35B-A3B UD-Q4_K_XL (every expert on one card or the other) the host's step took
 * them at 7.2 ms a decode step (a round trip a layer) */
static int q38cc_p2_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PEER_COPY"); on = !(e && *e == '0'); }
    return on;
}
/* the other cards' chain contexts and the copies between them and the chain's card, once; 0 (said once): their
 * slots through the host's step */
static void q38cc_p2_setup(Q38CChain *ch) {
    ch->p2_tried = 1;
    const char *why = NULL;
    int pn = 0, pdev[Q38CC_PEERS];
    for (int k = 0; k < qt_chain_devices(); k++) {
        const int d = qt_chain_device(k);
        if (d >= 0 && d != ch->dev && pn < Q38CC_PEERS) pdev[pn++] = d;
    }
    if (!q38cc_p2_wanted()) why = COLI_GPU_SW "_CHAIN_PEER_COPY=0";
    else if (!pn) why = "no other card in the tier";
#ifdef COLI_SYCL
    else if (pn != 1 || !qt_q38_split_mode()) why = "no admitted SYCL two-card split";
#endif
    else if (!cc_peer_copy_ready()) why = "the backend has no copies from card to card";
    else if (ch->dm_fmt < 100) why = "only a GGUF's experts";
    for (int p = 0; !why && p < pn; p++) {
        const int up = cc_init(pdev[p]);
        cc_device(ch->dev);
        if (!up) why = "no chain context on another card";
        else if (!cc_peer_copy_ok(pdev[p])) why = "no copies between the cards";
    }
    cc_device(ch->dev);
    if (why) {
        fprintf(stderr, "[chain] qwen38: more than one card: the slots on the other cards through the host's step (%s)\n", why);
        return;
    }
    ch->pn = pn; memcpy(ch->pdev, pdev, sizeof pdev); ch->p2 = 1; ch->p2_pend = -1;
    ch->p2_chunk = cc_peer_chunk_ready() && !ch->dm_stage;
#ifdef COLI_SYCL
    fprintf(stderr, "[chain] qwen38: SYCL two-card decode requested, %s homes on devices %d and %d\n",
            qt_q38_split_mode()==2 ? "first-device-first" : "alternating", ch->dev, ch->pdev[0]);
#endif
    fprintf(stderr, "[chain] qwen38: more than one card: a %s's slots on the other %d card%s in the frame (their rows and "
                    "routes copied there, their experts' rows copied back and summed on card %d in rank order; "
                    COLI_GPU_SW "_CHAIN_PEER_COPY=0: through the host's step)\n", ch->p2_chunk ? "decode step's and a prompt chunk" : "decode step",
            pn, pn > 1 ? "s" : "", ch->dev);
}
/* the other cards' buffers (p2): each card's own on it, the rows they copy back and the marks on the chain's */
static int q38cc_p2_bufs(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk, D = c->hidden, I = c->inter;
    const size_t r = ch->p2_chunk ? (size_t)ch->rows : Q38CC_DM_ROWS, ne = (size_t)L * E, F = sizeof(float);
    int ok = cc_reserve(&ch->dm_tabs, ne * sizeof(CcExpert), CC_DEV);
    for (int p = 0; ok && p < ch->pn; p++) {
        ok = cc_reserve(&ch->ptabc[p], ne * sizeof(CcExpert), CC_DEV) && cc_reserve(&ch->prem[p], r * K * D * F, CC_DEV) &&
             cc_reserve(&ch->pfl0[p], 64, CC_DEV);
        cc_device(ch->pdev[p]);
        ok = ok && cc_reserve(&ch->ptab[p], ne * sizeof(CcExpert), CC_DEV) && cc_reserve(&ch->pxb[p], r * D * F, CC_DEV) &&
             cc_reserve(&ch->pids[p], r * K * 4, CC_DEV) && cc_reserve(&ch->phid[p], cc_moe_hid_floats((int)r, K, D, I, E) * F, CC_DEV) &&
             cc_reserve(&ch->pfl1[p], 64, CC_DEV) && (!ch->p2_chunk || cc_reserve(&ch->pout[p], r * K * D * F, CC_DEV));
        cc_device(ch->dev);
    }
    if (ok && !ch->dm_hosts) {
        ch->dm_hosts = malloc(ne * sizeof(CcExpert)); ch->p_any = calloc((size_t)L + 1, 1); ch->dm_partp = calloc((size_t)L + 1, sizeof(int));
        ok = ch->dm_hosts && ch->p_any && ch->dm_partp;
        for (int p = 0; ok && p < ch->pn; p++) ok = (ch->p_host[p] = malloc(ne * sizeof(CcExpert))) != NULL;
    }
    if (!ok) {
        fprintf(stderr, "[chain] qwen38: no room for the other cards' buffers; their slots through the host's step\n");
        ch->p2 = 0;
    }
    return 1;
}
static int q38cc_dm_bufs(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk, D = c->hidden, I = c->inter;
    size_t r = (size_t)ch->rows, ne = (size_t)L * E, F = sizeof(float);
    if (ch->peer && !ch->p2_tried) q38cc_p2_setup(ch);
    if (ch->p2 && !q38cc_p2_bufs(ch, m)) return 0;
    return cc_reserve(&ch->dm_ids, (size_t)L * r * K * 4, CC_DEV) && cc_reserve(&ch->dm_w, (size_t)L * r * K * F, CC_DEV) &&
           cc_reserve(&ch->dm_idsd, (size_t)L * r * K * 4, CC_DOWN) && cc_reserve(&ch->dm_wd, (size_t)L * r * K * F, CC_DOWN) &&
           cc_reserve(&ch->dm_hid, cc_moe_hid_floats((int)r, K, D, I, E) * F, CC_DEV) && cc_reserve(&ch->dm_y, r * D * F, CC_DEV) &&
           cc_reserve(&ch->dm_hy, r * D * F, CC_UP) && cc_reserve(&ch->dm_dfl, 64, CC_DOWN) && cc_reserve(&ch->dm_hfl, 64, CC_UP) &&
           cc_reserve(&ch->dm_tab, ne * sizeof(CcExpert), CC_DEV) &&
           (!q38cc_late_want(ch) || (cc_reserve(&ch->dm_late, ne * sizeof(CcExpert), CC_UP) && cc_reserve(&ch->dm_hy2, r * D * F, CC_DEV))) &&
           (!q38la_on() || (cc_reserve(&ch->la_lg, r * E * F, CC_DEV) && cc_reserve(&ch->la_ids, r * K * 4, CC_DEV) &&
                            cc_reserve(&ch->la_w, r * K * F, CC_DEV) && cc_reserve(&ch->la_idsd, (size_t)L * r * K * 4, CC_DOWN)));
}
static int q38cc_dm_begin(Q38CChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    size_t ne = (size_t)L * E;
    if (n <= Q38CC_DM_ROWS) q38cc_loan_check(ch, m, n);   /* a decode step's; a prompt's once, as its forward starts */
    const int pbw = n <= Q38CC_DM_ROWS && ch->pb_use ? ch->pb_num : 0;   /* the bus's share of the pooled experts: a decode step's only, where its path takes it */
    if (!ch->late_prev && ch->dm_late && cc_ptr(ch->dm_late)) {
        ch->late_prev = (int *)malloc((size_t)L * Q38CC_LATE_MAX * sizeof(int)); ch->late_prevn = (int *)calloc((size_t)L, sizeof(int));
        ch->late_dirty = (int *)malloc((size_t)L * sizeof(int)); ch->late_ndirty = 0;
        if (ch->late_prev && ch->late_prevn && ch->late_dirty) {
            memset(cc_ptr(ch->dm_late), 0, ne * sizeof(CcExpert));
            ch->late_on = 1;
            fprintf(stderr, "[chain] qwen38: a decode step's missed experts on the device too, read from the RAM cache where "
                            "they are (this card reads host memory; " COLI_GPU_SW "_CHAIN_LATE=0: the CPU's)\n");
        }
    }
    if (!ch->dm_host) {
        ch->dm_host = malloc(ne * sizeof(CcExpert)); ch->dm_res = calloc(ne, 1); ch->dm_part = calloc(L, sizeof(int));
        ch->dm_ran = calloc(L, 1); ch->dm_dev = malloc((size_t)Q38CC_DM_ROWS * K); ch->dm_partd = calloc(L, sizeof(int));
        ch->dm_tdb = calloc(ne, 1);
        if (!ch->dm_host || !ch->dm_res || !ch->dm_part || !ch->dm_ran || !ch->dm_dev || !ch->dm_partd || !ch->dm_tdb) return 0;
    }
    if (!q38cc_dm_bufs(ch, m)) return 0;
    if (ch->pool_cpu && ch->pool_of && !cc_reserve(&ch->dm_tabd, ne * sizeof(CcExpert), CC_DEV)) ch->pool_cpu = 0;
    if (!ch->dm_held) { qt_chain_hold(1); ch->dm_held = 1; }
    if (ch->own && ch->dm_read) {   /* the chain's slots: the newcomers landed, the entries rewritten, then the frame */
        if (!q38cc_promote_settle(ch, m)) return 0;
        if (!q38cc_pb_rewrite(ch, m, pbw)) return 0;
        if (n > Q38CC_DM_ROWS && ch->stage_dirty && ch->dm_stage && cc_fetch_ready()) {
            if (!q38cc_stage_table(ch, m)) return 0;
            ch->stage_dirty = 0;
        }
        return 1;
    }
    unsigned ep = qt_chain_epoch();
    if (ch->dm_read && ep == ch->dm_epoch) return q38cc_pb_rewrite(ch, m, pbw);
    ch->pb_cur = pbw;   /* the tables written whole below at it */
    for (int i = 0; i < L; i++) {
        int miss = 0;
        for (int e = 0; e < E; e++) {
            CcExpert *x = &ch->dm_host[(size_t)i * E + e];
            ColiCudaTensor *g, *u, *d;
            memset(x, 0, sizeof *x);
            int on = 0;
            if (ch->own) { if (ch->vslot[(size_t)i * E + e] >= 0) { q38cc_vram_entry(ch, ch->vslot[(size_t)i * E + e], i, x); on = 1; } }
            else on = qt_chain_resident(i, e, ch->dev, &g, &u, &d) && cc_tensor_dev(g, &x->g, &x->gs, NULL) &&
                      cc_tensor_dev(u, &x->u, &x->us, NULL) && cc_tensor_dev(d, &x->d, &x->ds, NULL);
            if (!on) memset(x, 0, sizeof *x);
            if (!on && ch->peer && q38cc_peer_resident(ch, i, e)) on = Q38CC_PEER;   /* no entry: the host's step sends its rows there */
            else if (!on && ch->pool_of && ch->pool_of[(size_t)i * E + e] >= 0 && q38cc_pool_entry(ch, m, i, ch->pool_of[(size_t)i * E + e], x))
                on = 2;   /* the host pool's: the device reads it over the bus */
            ch->dm_res[(size_t)i * E + e] = (uint8_t)on; miss |= !on || on == Q38CC_PEER;
        }
        ch->dm_part[i] = miss;
    }
    CcExpert *td = NULL;   /* the decode table: the pool's entries left to the CPU */
    if (ch->pool_cpu && ch->dm_tabd) {
        if (!(td = malloc(ne * sizeof(CcExpert)))) ch->pool_cpu = 0;
        else {
            memcpy(td, ch->dm_host, ne * sizeof(CcExpert));
            for (size_t j = 0; j < ne; j++) td[j] = *q38cc_tabd_entry(ch, j);   /* a pooled one's kept where the bus takes it */
            for (int i = 0; i < L; i++) ch->dm_partd[i] = q38cc_partd_of(ch, i, E);
        }
    }
    int wok = cc_begin() && cc_write(ch->dm_tab, 0, ch->dm_host, ne * sizeof(CcExpert)) && (!td || cc_write(ch->dm_tabd, 0, td, ne * sizeof(CcExpert))) && cc_submit(1);
    if (wok && ch->p2) wok = q38cc_p2_tables(ch, m);
    /* the mapped copies a settle's changes go through (q38cc_promote_settle); without them it writes each entry */
    if (wok && ch->own && cc_reserve(&ch->dm_tabu, ne * sizeof(CcExpert), CC_UP)) {
        memcpy(cc_ptr(ch->dm_tabu), ch->dm_host, ne * sizeof(CcExpert));
        if (td && cc_reserve(&ch->dm_tabdu, ne * sizeof(CcExpert), CC_UP)) memcpy(cc_ptr(ch->dm_tabdu), td, ne * sizeof(CcExpert));
        else if (td) { cc_free(ch->dm_tabu); ch->dm_tabu = NULL; }
    }
    free(td);
    if (!wok) return 0;
    if (ch->dm_stage && cc_fetch_ready() && !q38cc_stage_table(ch, m)) {
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: no room for a prompt chunk's staging table; its pooled experts are read where they are\n");
        cc_free(ch->dm_stage); ch->dm_stage = NULL;
    }
    ch->dm_epoch = ep; ch->dm_read = 1; ch->stage_dirty = 0; ch->nchg = 0;
    return 1;
}
/* A prompt chunk's table: each layer's pooled experts (up to dm_stage_cap) at their places in
 * dm_stage, and the copies that put them there (dm_fr, dm_fro[i] and dm_frn[i] a layer's, the
 * runs of the pool's places a layer has side by side merged). Only the layers a prompt chunk runs
 * in the frame (dm_part 0: every expert on the card or in the pool): a layer that can miss takes
 * the host's route, which waits for no copy and starts none, and the copies go from one framed
 * layer to the next (q38cc_dm_card). A layer staged there and run on the host broke that chain:
 * the next framed layer waited for its copy and read places nobody had copied to (#2764: a pool
 * that held every non-resident expert of the first layers, the tier evicting some residents of
 * those layers after a long prompt, and every later prompt read garbage there). */
/* COLI_CUDA_CHAIN_STAGE_RING=0: every staged layer's places from the staging's start, its copy after the
 * layer before read its own */
static int q38cc_ring_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_STAGE_RING"); on = !(e && *e == '0'); }
    return on;
}
static int q38cc_stage_table(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t ne = (size_t)L * E;
    if (!ch->dm_hostb) {
        ch->dm_hostb = malloc(ne * sizeof(CcExpert)); ch->dm_fro = calloc(L, sizeof(int)); ch->dm_frn = calloc(L, sizeof(int));
        ch->dm_fr = malloc(ne * sizeof(CcFetch)); ch->dm_iv = calloc((size_t)4 * L, sizeof(size_t));
        if (!ch->dm_hostb || !ch->dm_fro || !ch->dm_frn || !ch->dm_fr || !ch->dm_iv) return 0;
    }
    if (!cc_reserve(&ch->dm_tabb, ne * sizeof(CcExpert), CC_DEV)) return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base) return 0;
    int k = 0;
    /* a ring: each layer's places after the last staged layer's, on from the start where the next
     * would pass the end, never over its own first place; so the next layer's copy has the part of
     * the staging this layer leaves to start in before this layer's experts are read
     * (q38cc_stage_part). COLI_CUDA_CHAIN_STAGE_RING=0: every layer from the staging's start */
    const size_t S = ch->dm_stage_size;
    size_t pos = 0;
    /* Q38_MISS_STAGE where most layers are hybrid (a RAM cap): the staging is the hybrid layers' missed
     * experts', the framed layers' pooled experts read where they are. Where fewer are, the framed
     * layers stage their pools as before and the hybrid layers' misses stay the host's */
    int ms_hyb = 0;
    if (q38cc_ms_on()) { int nh = 0; for (int i = 0; i < L; i++) nh += ch->dm_part[i] != 0; ms_hyb = 2 * nh > L || (ch->lm_mshyb && nh > 0); }
    for (int i = 0; i < L; i++) {
        int h = 0, pblk = -1; int64_t gb = 0, db = 0;
        ch->dm_fro[i] = k;
        int typed = q38cc_pool_types(m, i, &gb, &db) && !ch->dm_part[i] && !ms_hyb;   /* a layer that can miss: the host's in a chunk */
        const size_t st = q38cc_lstride(ch, i); const int cap = q38cc_stage_cap(ch, i);   /* places at the layer's size */
        if (!q38cc_ring_on()) pos = 0;
        size_t a0 = pos, end1 = 0, lim = S; int wrapped = 0;
        for (int e = 0; e < E; e++) {
            size_t j = (size_t)i * E + e;
            CcExpert *x = &ch->dm_hostb[j];
            *x = ch->dm_host[j];
            if (ch->dm_res[j] < 2 || h >= cap || !typed) continue;
            if (pos + st > lim) {   /* past the end */
                if (!h) a0 = pos = 0;                                                 /* the layer from the staging's start */
                else if (!wrapped) { wrapped = 1; end1 = pos; pos = 0; lim = a0; }    /* on from the start, up to its first place */
                if (pos + st > lim) continue;                                         /* no room: the rest are read where they are */
            }
            int ps = ch->pool_of[j];
            const char *src = q38cc_pool_hptr(ch, ps);
            size_t dst = pos, span = 2 * Q38CC_PAD(gb) + (size_t)db;
            pos += st;
            const char *g = base + dst;
            memset(x, 0, sizeof *x);
            x->g = g; x->u = g + Q38CC_PAD(gb); x->d = g + 2 * Q38CC_PAD(gb);
            CcFetch *pr = k > ch->dm_fro[i] ? &ch->dm_fr[k - 1] : NULL;
            /* a run stays in one block of the pool: two blocks can sit side by side in memory, and a copy across
             * them is one the device refuses (each is page-locked on its own: "fetch: invalid argument", the device
             * lost to the chain and a 12564-token prompt on the CPU) */
            const int blk = q38cc_pool_blk(ch, ps);
            if (pr && blk == pblk && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst)) pr->bytes = dst + span - pr->dst;   /* the run goes on */
            else ch->dm_fr[k++] = (CcFetch){src, dst, span};
            pblk = blk;
            h++;
        }
        ch->dm_frn[i] = k - ch->dm_fro[i];
        size_t *iv = ch->dm_iv + 4 * (size_t)i;
        if (!h) { iv[0] = iv[1] = iv[2] = iv[3] = 0; continue; }
        iv[0] = a0; iv[1] = wrapped ? end1 : pos; iv[2] = 0; iv[3] = wrapped ? pos : 0;
    }
    return cc_begin() && cc_write(ch->dm_tabb, 0, ch->dm_hostb, ne * sizeof(CcExpert)) && cc_submit(1);
}
/* the copy of the first layer from i on that stages its experts (none: nothing to copy) */
static int q38cc_stage_from(Q38CChain *ch, Model *m, int i) {
    if (!ch->dm_frn) return 1;   /* no staging table (every expert on the card): nothing to copy */
    for (; i < m->c.layers; i++) {
        if (ch->dm_frn[i] <= 0) continue;
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_frn[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr[ch->dm_fro[i] + k].bytes;
        return cc_fetch(ch->dm_stage, ch->dm_fr + ch->dm_fro[i], ch->dm_frn[i]);
    }
    return 1;
}
/* The first layer from i on that stages its experts, a part of its copy: part 1 the bytes clear of
 * layer prev's places, which may start while prev's experts are read (the copy waits for the reads
 * of the layer before prev, which are done), part 2 the rest, once cc_fetch_done marked prev's read;
 * part 0 all of it after that (q38cc_stage_from). Layer prev is the last staged layer before it. */
static int q38cc_stage_part(Q38CChain *ch, Model *m, int i, int prev, int part) {
    if (!ch->dm_frn) return 1;
    for (; i < m->c.layers && ch->dm_frn[i] <= 0; i++) {}
    if (i >= m->c.layers) return 1;
    if (!part || prev < 0 || prev >= i || ch->dm_frn[prev] <= 0) return part == 1 ? 1 : q38cc_stage_from(ch, m, i);
    const size_t *iv = ch->dm_iv + 4 * (size_t)prev;
    CcFetch *out = malloc((size_t)5 * ch->dm_frn[i] * sizeof *out);
    if (!out) return 0;
    int n = 0;
    for (int k = 0; k < ch->dm_frn[i]; k++) {
        const CcFetch f = ch->dm_fr[ch->dm_fro[i] + k];
        const size_t a = f.dst, b = f.dst + f.bytes;
        size_t cut[6]; int nc = 0;
        cut[nc++] = a;
        for (int q = 0; q < 4; q++) if (iv[q] > a && iv[q] < b) cut[nc++] = iv[q];
        cut[nc++] = b;
        for (int x = 1; x < nc; x++) for (int y = x; y > 0 && cut[y - 1] > cut[y]; y--) { size_t t = cut[y]; cut[y] = cut[y - 1]; cut[y - 1] = t; }
        for (int q = 0; q + 1 < nc; q++) {
            const size_t x = cut[q], y = cut[q + 1];
            if (y <= x) continue;
            const int in = (x >= iv[0] && x < iv[1]) || (x >= iv[2] && x < iv[3]);
            if ((part == 2) != in) continue;
            out[n++] = (CcFetch){(const char *)f.src + (x - a), x, y - x};
        }
    }
    if (part == 1) {
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_frn[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr[ch->dm_fro[i] + k].bytes;
        for (int k = 0; k < n; k++) ch->dm_early_bytes += out[k].bytes;
        if (n) ch->dm_early++;
    }
    const int ok = cc_fetch(ch->dm_stage, out, n);
    free(out);
    return ok;
}
static void q38cc_dm_end(Q38CChain *ch) { if (ch->dm_held) { qt_chain_hold(0); ch->dm_held = 0; } }
/* layer i's router, routing, shared expert and the device's experts; *v: the host's word
 * a hybrid layer waits for (0: none) */
/* a step's table: a prompt chunk's stages its layers' pooled experts */
/* a prompt of S rows (one chunk, the pool on the CPU's side): its pooled slots on the CPU where the
 * CPU's estimate (the rows' slots by the pool's share of the routes, the books' once there are
 * enough, at the measured time a slot, the prompts' own once there are some) is at most
 * Q38CC_PC_BUS times the copy of every layer's pooled experts at the measured rate */
static int q38cc_lanes_on(void);
static int q38cc_lanes_min(void);
static int q38cc_lane_stage_cap(void);
static int q38cc_lane_fits(Q38CChain *ch, Model *m, int n);
static int q38cc_pc_take(Q38CChain *ch, Model *m, int S) {
    /* the int4 pool's: a prompt chunk's GEMMs read them (the CPU's pairs are a decode step's kernel) */
    if (S <= Q38CC_DM_ROWS || S > q38cc_pc_rows() || !ch->pool_cpu || !ch->pool_of || ch->i4_pool) return 0;
    if (!ch->dm_stage || ch->pc_bus_gbs <= 0 || ch->pc_slot_us <= 0) return 1;   /* nothing stages: the GEMMs would read them in place */
    /* one chunk in two lanes (q38cc_chunk_lanes): the experts a lane routes twice or more go over
     * the bus and the CPU's slots run beside the card's work, where the chunk's copy of every
     * pooled expert costs its whole time (a 452-token prompt the history's estimate staged:
     * 218 tok/s on an RTX PRO 4000) */
    int hyb = 0;   /* the lanes run where no layer is hybrid (q38cc_forward): a hybrid one left the chunk one lane with every pooled slot on the CPU */
    for (int i = 0; ch->dm_part && i < m->c.layers; i++) hyb |= ch->dm_part[i];
    if (!hyb && q38cc_lanes_on() && q38cc_lane_stage_cap() > 0 && S >= q38cc_lanes_min() && S <= q38cc_rows_for_card(ch->dev) && q38cc_lane_fits(ch, m, S)) return 1;
    const Cfg *c = &m->c;
    const double frac = ch->routes >= 100000 ? (double)ch->pool_reads / (double)ch->routes : ch->pc_frac0;
    const double us = ch->pg_pairs >= 2000 ? ch->pg_ms * 1e3 / (double)ch->pg_pairs : ch->pc_slot_us;
    const double cpu_ms = (double)S * c->topk * c->layers * frac * us / 1e3, bus_ms = ch->pc_stage_bytes / ch->pc_bus_gbs / 1e6;
    return cpu_ms <= Q38CC_PC_BUS * bus_ms;
}
/* a step of n rows has the CPU compute its pooled slots: a decode step's, a short prompt's chunk's */
static int q38cc_pc_step(Q38CChain *ch, int n) { return (n <= Q38CC_DM_ROWS || ch->pc_prompt) && ch->pool_cpu && ch->dm_tabd && !ch->pd_now; }
/* a hybrid layer of this step whose routes give the host no slot goes on without its word: a decode
 * step's (a verify's) on the decode table, where both sides know the host's slots from the same
 * residency (dm_res, the table's entries without g) */
static int q38cc_dm_skips(Q38CChain *ch, int n, int lay_S) {
    return ch->dm_skip_on && n <= Q38CC_DM_ROWS && !lay_S && (q38cc_pc_step(ch, n) || ch->late_on);   /* the late path: misses only */
}
static CcBuf *q38cc_dm_tab(Q38CChain *ch, int n) {
    if (q38cc_pc_step(ch, n)) return ch->dm_tabd;   /* the pool's experts on the CPU */
    return n > Q38CC_DM_ROWS && ch->dm_stage && ch->dm_tabb ? ch->dm_tabb : ch->dm_tab;
}
/* layer i has slots the host computes in a step of n rows */
static int q38cc_dm_hosted(Q38CChain *ch, int i, int n) {
    if (ch->p2 && (n <= Q38CC_DM_ROWS || ch->p2_chunk)) return ch->dm_partp[i];   /* the other cards' slots in the frame: the misses alone */
    return q38cc_pc_step(ch, n) ? ch->dm_partd[i] : ch->dm_part[i];
}
struct Q38CCSrv;
static void q38cc_srv_post(struct Q38CCSrv *sv, int layer, int n, unsigned v, int tg, int td, const int *ids, const float *w,
                           const uint8_t *res, const uint8_t *tdb, int skip);
static int q38cc_hs_post(Q38CChain *ch, Model *m, int i, int n, unsigned v);
/* a step's layer i up to its routes: the router, the routes (and their copy down), the host's
 * word where the host has slots (*v), the shared expert. posted (a decode step's, q38cc_dm_layer):
 * the host's share handed over right after the signal, before any later call of this recording,
 * to the pool's server (*posted 1) or to the host-share thread (hs, *posted 2); 0: the caller
 * serves *v */
/* COLI_CUDA_CHAIN_SIDE (on; off for HIP on Windows): a decode step's or a verify's shared expert on a branch of its own
 * (cc_side_begin), beside the router, the routes' copies and the routed experts; q38cc_moe_apply waits for it. The same
 * kernels. HIP on Windows: on the chain's stream, the branch's join cost more than the overlap gave. Radeon 8060S
 * (gfx1151), Qwen3.8 Flash Next UD-IQ3_XXS, two pairs in turn: a one-row forward 44.9 / 45.2 -> 40.0 / 40.3 ms, chat
 * decode 24.4-27.5 -> 27.3-30.0 tok/s */
static int q38cc_side_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_SIDE");
#ifdef COLI_HIP_DLL   /* the host of coli_hip.dll (Windows) */
        on = e && *e ? *e != '0' : 0;
#else
        on = !(e && *e == '0');
#endif
    }
    return on;
}
/* the router of l on mixed into lg, the routes into ids and w and, with ids2, into ids2 and w2 at the same offsets, with flag
 * mixed's rows into mixd and then flag's word v: one launch where the backend has it (cc_router_route), else the calls */
/* mixed's n rows quantized by the last router's launch, for the routed experts after it (cc_moe_xq), or NULL; taken once */
static CcBuf *q38cc_mixq_take(Q38CChain *ch, int n) {
    CcBuf *q = ch->mixq_n == n && ch->mixq_src == ch->mixed ? ch->mixq : NULL;
    ch->mixq_n = 0;
    return q;
}
static int q38cc_router_route(Q38CChain *ch, Model *m, Layer *l, int n, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *flag,
                              unsigned v, const CcRoute *rp) {
    const int H = m->c.hidden;
    ch->mixq_n = 0;
    const int r = cc_router_route(q38cc_t(ch, &l->router), ch->mixed, ch->lg, ids, w, ids2, w2, flag ? ch->mixd : NULL, H, flag, 0, v,
                                  n <= 8 ? ch->mixq : NULL, rp);
    if (r > 0 && n <= 8 && ch->mixq) { ch->mixq_n = n; ch->mixq_src = ch->mixed; }
    if (r >= 0) { ch->router_routes += r > 0; return r; }
    const size_t io = (size_t)rp->i_off, nk = (size_t)n * rp->K;
    return cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ids, w, rp) &&
           (!ids2 || (cc_copy(ids2, io, ids, io, nk) && cc_copy(w2, io, w, io, nk))) &&
           (!flag || (cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_signal(flag, 0, v)));
}
static int q38cc_dm_route(Q38CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, struct Q38CCSrv *sv, int hs, int *posted) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
    /* the shared expert reads mixed and writes hs, ds and sgd (gs, us), which nothing below touches */
    const int side = q38cc_side_on() && cc_side_begin();
    if (side && !(q38cc_shared(ch, m, l, i, n) && cc_side_end())) return 0;
    const int hosted = q38cc_dm_hosted(ch, i, n);
    const int la = hosted && q38la_on() && ch->la_idsd && n <= Q38CC_DM_ROWS && i + 1 < c->layers;
    const int sig = hosted && !la;   /* the rows and the host's word in the route's kernel (the look-ahead's routes go first) */
    /* the router and all of the below in one launch where the backend has it (cc_router_route), mixed's rows quantized
     * there for the routed experts (q38cc_mixq_take) */
    ch->mixq_n = 0;
    int rd = cc_router_route(q38cc_t(ch, &l->router), ch->mixed, ch->lg, ch->dm_ids, ch->dm_w, ch->dm_idsd, ch->dm_wd,
                             sig ? ch->mixd : NULL, H, sig ? ch->dm_dfl : NULL, 0, sig ? ch->dm_seq + 1 : 0, n <= 8 ? ch->mixq : NULL, &rp);
    int ok = rd != 0;
    if (rd > 0) { ch->router_routes++; if (n <= 8 && ch->mixq) { ch->mixq_n = n; ch->mixq_src = ch->mixed; } }
    else if (rd < 0 && (ok = cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n))) {
        /* the routes, the host's copy of them, its rows and its word in one kernel where the backend has it, else
         * the route, two copies, the rows' copy and the signal */
        rd = cc_route_dup(ch->lg, NULL, ch->dm_ids, ch->dm_w, ch->dm_idsd, ch->dm_wd, sig ? ch->mixed : NULL, sig ? ch->mixd : NULL, H,
                          sig ? ch->dm_dfl : NULL, 0, sig ? ch->dm_seq + 1 : 0, &rp);
        ok = rd > 0 || (rd < 0 && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
                        cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K));
    }
    *v = 0;
    if (posted) *posted = 0;
    if (ok && hosted) {
        if (la) {   /* the next layer's routes, read with the word */
            CcRoute lp = {n, E, K, 0, 0, E, 0, 0, 0, K, 0, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            ok = cc_matmul(q38cc_t(ch, &m->L[i + 1].router), ch->mixed, 0, ch->la_lg, 0, n) && cc_route(ch->la_lg, NULL, ch->la_ids, ch->la_w, &lp) &&
                 cc_copy(ch->la_idsd, (size_t)(i + 1) * ch->rows * K, ch->la_ids, 0, (size_t)n * K);
        }
        *v = ++ch->dm_seq;
        if (!(sig && rd > 0)) ok = ok && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_signal(ch->dm_dfl, 0, *v);
        int fg = 100 + Q38CC_I4_TYPE, fd = fg;   /* the int4 pool's places: Q38CC_I4_TYPE */
        if (ok && posted && sv && (ch->i4_pool || (qt_chain_layer_format(i, &fg, &fd) && fg >= 100 && fd >= 100))) {   /* the server's from here */
            q38cc_srv_post(sv, i, n, *v, fg - 100, fd - 100, (const int *)cc_ptr(ch->dm_idsd) + io, (const float *)cc_ptr(ch->dm_wd) + io,
                           ch->dm_res + (size_t)i * E, q38cc_pc_step(ch, n) && ch->dm_tdb ? ch->dm_tdb + (size_t)i * E : NULL, q38cc_dm_skips(ch, n, 0));
            *posted = 1;
        } else if (ok && posted && hs && q38cc_hs_post(ch, m, i, n, *v)) *posted = 2;
    }
    return ok && (side || q38cc_shared(ch, m, l, i, n));
}
/* a prompt chunk's call on layer i's table, where the int4 pool's entries (planar blocks, Q38CChain.i4_pool) may
 * be: CcMoe.planar, which the f16 GEMMs read; never a decode step's (its table leaves them to the CPU) */
static inline void q38cc_moe_planar(const Q38CChain *ch, CcMoe *p, int i) {
    if (ch->i4_pool && ch->i4_lpool && ch->i4_lpool[i] && (p->lay_S > 0 ? p->lay_S : p->S) > CC_MOE_FRAME_ROWS) p->planar = 1;
}
/* the device's slots of layer i's n rows (their routes in) into dm_hid */
static int q38cc_dm_card(Q38CChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = q38cc_dm_tab(ch, n);
    int stg = tab == ch->dm_tabb && ch->dm_frn[i] > 0;   /* this layer's copy to wait for */
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 1, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);   /* a GGUF's types change from layer to layer */
    q38cc_moe_planar(ch, &mp, i);
    int ok = 1;
    ch->p2_pend = -1;
    const int big = n > Q38CC_DM_ROWS;   /* a prompt chunk's: the other card's rows put in slot order first */
    if (ch->p2 && ch->p_any[i] && (!big || ch->p2_chunk)) {   /* the other cards' slots first: they run beside this card's */
        for (int p = 0; ok && p < ch->pn; p++) {
            CcPeerSeg to[2] = {{ch->pxb[p], 0, ch->mixed, 0, (size_t)n * H}, {ch->pids[p], 0, ch->dm_ids, (size_t)io, (size_t)n * K}};
            CcPeerSeg back = {ch->prem[p], 0, big ? ch->pout[p] : ch->phid[p], big ? 0 : (size_t)n * K * c->inter, (size_t)n * K * H};
            CcMoe m1 = mp;
            m1.x_off = 0; m1.i_off = 0; m1.planar = 0;
            ok = cc_peer_copy(to, 2, ch->pfl1[p], 0, 0);
            cc_device(ch->pdev[p]);
            ok = ok && cc_peer_after(ch->pfl1[p], 0, 0) && cc_moe(ch->ptab[p], ch->pxb[p], ch->pids[p], NULL, ch->phid[p], NULL, NULL, &m1) &&
                 (!big || cc_moe_rows_out(ch->phid[p], ch->pout[p], &m1)) && cc_peer_copy(&back, 1, ch->pfl0[p], 0, 0);
            cc_device(ch->dev);
        }
        if (ok) { ch->p2_pend = i; if (big) ch->p2_chunks++; else ch->p2_steps++; }
    }
    ok = ok && (!stg || cc_fetch_wait()) && cc_moe_xq(tab, ch->mixed, q38cc_mixq_take(ch, n), ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
    if (ok && stg) ok = cc_fetch_done() && q38cc_stage_from(ch, m, i + 1);   /* the sum below reads no weights */
    return ok;
}
/* layer i up to the device's own experts: q38cc_dm_route, then q38cc_dm_card */
static int q38cc_dm_layer_a(Q38CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v) {
    return q38cc_dm_route(ch, m, l, i, n, v, NULL, 0, NULL) && q38cc_dm_card(ch, m, i, n);
}
/* the rest: the host's word where it has slots, the sum of the slots into dm_y; hid as a
 * q38cc_dm_card of lay_S rows left it, these n rows its rows lay_s0.. (0, 0: this step's) */
static int q38cc_dm_sum(Q38CChain *ch, Model *m, int i, int n, unsigned v, CcBuf *hid, int lay_S, int lay_s0) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = q38cc_dm_tab(ch, n);
    CcMoe ms = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 2, i * E, 0, H, io, K, io, K, 0, H, v ? 0 : -1, E, 0, 0, lay_S, lay_s0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &ms.fmt, &ms.fmt_d);
    if (ch->p2_pend == i) {   /* the other cards' rows into hid at their slots' places, then the sum over every card's */
        ch->p2_pend = -1;
        if (hid != ch->dm_hid || lay_S) return 0;
        if (n > Q38CC_DM_ROWS) {   /* a prompt chunk's: the host's rows, this card's and the others' in one sum */
            for (int p = 0; p < ch->pn; p++) if (!cc_peer_after(ch->pfl0[p], 0, 0)) return 0;
            const int ok = (!v || cc_wait_host(ch->dm_hfl, 0, v)) &&
                           cc_moe_join_peers(ch->dm_ids, ch->dm_w, hid, ch->ptabc, ch->prem, ch->pn, ch->dm_y, ch->dm_hy, &ms);
            ch->dm_steps++;
            return ok;
        }
        for (int p = 0; p < ch->pn; p++)
            if (!cc_peer_after(ch->pfl0[p], 0, 0) || !cc_moe_merge(ch->ptabc[p], ch->dm_ids, ch->prem[p], hid, &ms)) return 0;
#ifdef COLI_SYCL
        ch->p2_merges++;
#endif
        tab = ch->dm_tabs;
    }
    /* the host's word and the sum in one kernel where the backend has it (a step whose routes may all be the card's) */
    const int skips = v && q38cc_dm_skips(ch, n, lay_S);
    const int one = skips && !ch->late_on && hid == ch->dm_hid ? cc_moe_sum_wait(tab, ch->dm_ids, ch->dm_w, hid, ch->dm_y, ch->dm_hy, ch->dm_hfl, 0, v, &ms) : -1;
    if (one == 0) return 0;
    if (one > 0) { ch->dm_steps++; return 1; }
    int ok = !v || (skips ? cc_wait_host_if(ch->dm_hfl, 0, v, tab, (size_t)i * E, ch->dm_ids, (size_t)io, n * K, E, ch->dm_hy, (size_t)n * H)
                          : cc_wait_host(ch->dm_hfl, 0, v));
    CcBuf *hy = ch->dm_hy;
    if (ok && v && ch->late_on && hid == ch->dm_hid && !lay_S && n <= Q38CC_DM_ROWS) {
        /* the experts the host read for the device (q38cc_late_pick, q38cc_late_load): dm_hy2 = the host's row + theirs, the misses
         * first as on the CPU's path; then the card's slots on top */
        CcMoe ml = ms; ml.parts = 3;
        ok = cc_moe_xq(ch->dm_late, ch->mixed, NULL, ch->dm_ids, ch->dm_w, hid, ch->dm_hy2, ch->dm_hy, &ml);
        hy = ch->dm_hy2;
    }
    ok = ok && cc_moe(tab, NULL, ch->dm_ids, ch->dm_w, hid, ch->dm_y, hy, &ms);
    ch->dm_steps++;
    return ok;
}
static int q38cc_dm_layer_b(Q38CChain *ch, Model *m, int i, int n, unsigned v) { return q38cc_dm_sum(ch, m, i, n, v, ch->dm_hid, 0, 0); }
static int q38cc_dm_card_sum(Q38CChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = q38cc_dm_tab(ch, n);
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 3, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);
    q38cc_moe_planar(ch, &mp, i);
    const int ok = cc_moe_xq(tab, ch->mixed, q38cc_mixq_take(ch, n), ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
    ch->dm_steps++;
    return ok;
}
/* a decode step's layer i whole (q38cc_dm_step): the host's share handed over at the signal where
 * sv or hs take it (*v then 0), the device's wait for its word the same either way */
static int q38cc_dm_layer(Q38CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, struct Q38CCSrv *sv, int hs, int *posted) {
    unsigned vw = 0;   /* the word the device waits for */
    if (!q38cc_dm_route(ch, m, l, i, n, &vw, sv, hs, posted)) return 0;
    const int stg = q38cc_dm_tab(ch, n) == ch->dm_tabb && ch->dm_frn && ch->dm_frn[i] > 0;
    const int p2 = ch->p2 && ch->p_any[i] && (n <= Q38CC_DM_ROWS || ch->p2_chunk);   /* the other cards' rows join before the sum */
    const int ok = (vw == 0 && !stg && !p2) ? q38cc_dm_card_sum(ch, m, i, n)
                                     : (q38cc_dm_card(ch, m, i, n) && q38cc_dm_layer_b(ch, m, i, n, vw));
    *v = *posted ? 0 : vw;
    return ok;
}
/* np pooled slots on the CPU, their rows where the pool holds them (g[p]: gate, up and down at
 * 0, Q38CC_PAD(gate bytes), twice that), x[p] each slot's input row: gate and up, SwiGLU, down
 * into dn[p * H]. A matrix's rows by eight (ggml_quants.h gq_rows_f8, whose bits do not
 * depend on the other rows of a call) where its type has the kernel, the row kernels where
 * not: vk_tier.c's host_pairs computes the same, in one parallel region. */
/* q38cc_pool_pairs for the int4 pool's places (the sidecar's records: planar blocks of 64, an f32 scale
 * each, i4_off's offsets): each pair's rows against its row in f32, eight rows a chunk over the team */
static int q38cc_pool_pairs_i4(const size_t *off, const uint8_t *const *g, const float *const *x, int np, int H, int I,
                               float *gu, float *hh, float *dn) {
    const size_t rh = (size_t)H / 2, ri = (size_t)I / 2, nh = (size_t)H / 64, ni = (size_t)I / 64;
    const int cgu = (2 * I + 7) / 8, cdn = (H + 7) / 8;
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 4)
        for (int c = 0; c < np * cgu; c++) {
            const int p = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            for (int o = o0; o < o1; o++) {
                const int up = o >= I, r = up ? o - I : o;
                const uint8_t *w = g[p] + (up ? off[0] : 0) + (size_t)r * rh;
                const float *sc = (const float *)(g[p] + off[up ? 3 : 2]) + (size_t)r * nh;
                gu[(size_t)p * 2 * I + o] = xf_dot_f32(w, sc, x[p], H);
            }
        }
        #pragma omp for schedule(static)
        for (int p = 0; p < np; p++) {
            const float *gg = gu + (size_t)p * 2 * I, *uu = gg + I; float *h = hh + (size_t)p * I;
            for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
        }
        #pragma omp for schedule(dynamic, 8)
        for (int c = 0; c < np * cdn; c++) {
            const int p = c / cdn, o0 = (c % cdn) * 8, o1 = o0 + 8 < H ? o0 + 8 : H;
            for (int o = o0; o < o1; o++)
                dn[(size_t)p * H + o] = xf_dot_f32(g[p] + off[1] + (size_t)o * ri, (const float *)(g[p] + off[4]) + (size_t)o * ni,
                                                   hh + (size_t)p * I, I);
        }
    }
    return 1;
}
static int q38cc_pool_pairs(const uint8_t *const *g, const float *const *x, int np, int H, int I, int tg, int td,
                            float *gu, float *hh, float *dn) {
    const int64_t rg = gq_row_bytes(tg, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38CC_PAD(rg * I);
    gq_act *ax = calloc((size_t)np, sizeof *ax), *ah = calloc((size_t)np, sizeof *ah);
    int err = !ax || !ah;
    for (int p = 0; p < np && !err; p++) err = gq_act_set(&ax[p], x[p], 1, H) != 0;
    const int cgu = (2 * I + 7) / 8, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H), f8d = gq_f8_ok(td, I);
    if (!err) {
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < np * cgu; c++) {
                const int p = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
                if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                    const uint8_t *m = o0 < I ? g[p] : g[p] + pg; const int oo = o0 < I ? o0 : o0 - I;
                    gq_rows_f8(gu + (size_t)p * 2 * I + o0, 1, &ax[p], m + (int64_t)oo * rg, rg, tg, H, 8);
                    continue;
                }
                for (int o = o0; o < o1; o++) {
                    const uint8_t *m = o < I ? g[p] : g[p] + pg; const int oo = o < I ? o : o - I;
                    gq_row_all(gu + (size_t)p * 2 * I + o, 1, &ax[p], m + (int64_t)oo * rg, tg, H);
                }
            }
            #pragma omp for schedule(static)
            for (int p = 0; p < np; p++) {
                const float *gg = gu + (size_t)p * 2 * I, *uu = gg + I; float *h = hh + (size_t)p * I;
                for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
                if (gq_act_set(&ah[p], h, 1, I)) {
                    #pragma omp atomic write
                    err = 1;
                }
            }
            #pragma omp for schedule(dynamic, 8)
            for (int c = 0; c < np * cdn; c++) {
                const int p = c / cdn, o0 = (c % cdn) * 8, o1 = o0 + 8 < H ? o0 + 8 : H;
                if (!ah[p].q) continue;
                const uint8_t *m = g[p] + 2 * pg;
                if (o1 - o0 == 8 && f8d) { gq_rows_f8(dn + (size_t)p * H + o0, 1, &ah[p], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
                for (int o = o0; o < o1; o++) gq_row_all(dn + (size_t)p * H + o, 1, &ah[p], m + (int64_t)o * rd, td, I);
            }
        }
    }
    for (int p = 0; ax && ah && p < np; p++) { gq_act_free(&ax[p]); gq_act_free(&ah[p]); }
    free(ax); free(ah);
    return !err;
}
/* q38cc_pool_pairs for a prompt chunk's pooled slots, by expert: ng experts, expert q's
 * matrices at g[q] and its slots' input rows at xg rows o[q] to o[q + 1], each slot's down
 * row into dn at the same row. An expert's rows go through its matrices together (gq_rows_f8
 * unpacks a block once for four rows), ax[q] and ah[q] its activations (kept from call to call). */
static int q38cc_pool_groups(const uint8_t *const *g, const int *o, int ng, const float *xg, int H, int I, int tg, int td,
                             float *gu, float *hh, float *dn, gq_act *ax, gq_act *ah) {
    const int64_t rg = gq_row_bytes(tg, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38CC_PAD(rg * I);
    const int cgu = (2 * I + 7) / 8, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H), f8d = gq_f8_ok(td, I);
    int err = 0;
    #pragma omp parallel num_threads(q38cc_pg_threads())
    {
        #pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < ng; q++)
            if (gq_act_set(&ax[q], xg + (size_t)o[q] * H, o[q + 1] - o[q], H)) {
                #pragma omp atomic write
                err = 1;
            }
        #pragma omp for schedule(dynamic, 4)
        for (int c = 0; c < ng * cgu; c++) {
            const int q = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            if (err) continue;
            float *y = gu + (size_t)o[q] * 2 * I;
            if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                const uint8_t *m = o0 < I ? g[q] : g[q] + pg; const int oo = o0 < I ? o0 : o0 - I;
                gq_rows_f8(y + o0, 2 * I, &ax[q], m + (int64_t)oo * rg, rg, tg, H, 8);
                continue;
            }
            for (int r = o0; r < o1; r++) {
                const uint8_t *m = r < I ? g[q] : g[q] + pg; const int oo = r < I ? r : r - I;
                gq_row_all(y + r, 2 * I, &ax[q], m + (int64_t)oo * rg, tg, H);
            }
        }
        #pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < ng; q++) {
            if (err) continue;
            for (int s = o[q]; s < o[q + 1]; s++) {
                const float *gg = gu + (size_t)s * 2 * I, *uu = gg + I; float *h = hh + (size_t)s * I;
                for (int r = 0; r < I; r++) h[r] = gg[r] / (1.f + expf(-gg[r])) * uu[r];
            }
            if (gq_act_set(&ah[q], hh + (size_t)o[q] * I, o[q + 1] - o[q], I)) {
                #pragma omp atomic write
                err = 1;
            }
        }
        #pragma omp for schedule(dynamic, 8)
        for (int c = 0; c < ng * cdn; c++) {
            const int q = c / cdn, o0 = (c % cdn) * 8, o1 = o0 + 8 < H ? o0 + 8 : H;
            if (err) continue;
            float *y = dn + (size_t)o[q] * H; const uint8_t *m = g[q] + 2 * pg;
            if (o1 - o0 == 8 && f8d) { gq_rows_f8(y + o0, H, &ah[q], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
            for (int r = o0; r < o1; r++) gq_row_all(y + r, H, &ah[q], m + (int64_t)r * rd, td, I);
        }
    }
    return !err;
}
/* a prompt chunk's npc pooled slots of layer i (pa: the slots, in order) on the CPU, added to
 * host_routed: the slots in expert order (a counting sort, a slot's place in pg_pos), their
 * rows gathered, q38cc_pool_groups, then each slot's row in rank order within its row, as
 * q38cc_dm_serve's decode step adds them */
/* the grouped path's scratch for npc slots of a layer's E experts */
static int q38cc_pg_reserve(Q38CChain *ch, Model *m, int npc) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, I = c->inter;
    if (ch->pg_ecap < E + 1) {
        int *st = realloc(ch->pg_start, (size_t)(E + 1) * sizeof(int)), *go = st ? realloc(ch->pg_o, (size_t)(E + 1) * sizeof(int)) : NULL;
        const uint8_t **gg = go ? realloc(ch->pg_g, (size_t)E * sizeof *gg) : NULL;
        if (st) ch->pg_start = st;
        if (go) ch->pg_o = go;
        if (gg) ch->pg_g = gg;
        if (!st || !go || !gg) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        ch->pg_ecap = E + 1;
    }
    if (ch->pg_qcap < E) {   /* an activation per expert, kept */
        gq_act *a2 = realloc(ch->pg_ax, (size_t)E * sizeof *a2), *h2 = a2 ? realloc(ch->pg_ah, (size_t)E * sizeof *h2) : NULL;
        if (a2) { memset(a2 + ch->pg_qcap, 0, (size_t)(E - ch->pg_qcap) * sizeof *a2); ch->pg_ax = a2; }
        if (h2) { memset(h2 + ch->pg_qcap, 0, (size_t)(E - ch->pg_qcap) * sizeof *h2); ch->pg_ah = h2; }
        if (!a2 || !h2) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        ch->pg_qcap = E;
    }
    if (ch->pg_scap < npc) {
        free(ch->pg_x); free(ch->pg_gu); free(ch->pg_hh); free(ch->pg_dn);
        ch->pg_x = malloc((size_t)npc * H * sizeof(float)); ch->pg_gu = malloc((size_t)npc * 2 * I * sizeof(float));
        ch->pg_hh = malloc((size_t)npc * I * sizeof(float)); ch->pg_dn = malloc((size_t)npc * H * sizeof(float));
        ch->pg_scap = ch->pg_x && ch->pg_gu && ch->pg_hh && ch->pg_dn ? npc : 0;
        if (!ch->pg_scap) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
    }
    return 1;
}
static int q38cc_serve_groups(Q38CChain *ch, Model *m, int i, int n, const int *ids, const float *w, const float *x,
                              const int *pa, int npc) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, I = c->inter, fg, fd;
    double tp = now_s();
    (void)n;
    if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100) {
        fprintf(stderr, "[chain] qwen38: layer %d's pooled experts have no block types for the CPU\n", i);
        return 0;
    }
    if (!q38cc_pg_reserve(ch, m, npc)) return 0;
    int *st = ch->pg_start, *o = ch->pg_o, ng = 0;
    memset(st, 0, (size_t)(E + 1) * sizeof(int));
    for (int p = 0; p < npc; p++) st[ids[pa[p]] + 1]++;
    for (int e = 0; e < E; e++) {
        if (st[e + 1]) {
            const char *g = q38cc_pool_host(ch, i * E + e);
            if (!g) { fprintf(stderr, "[chain] qwen38: layer %d's expert %d has no place in the host pool\n", i, e); return 0; }
            o[ng] = st[e]; ch->pg_g[ng++] = (const uint8_t *)g;
        }
        st[e + 1] += st[e];
    }
    o[ng] = npc;
    for (int p = 0; p < npc; p++) {   /* each slot's place, and its row there */
        const int a = pa[p], at = st[ids[a]]++;
        ch->pg_pos[p] = at;
        memcpy(ch->pg_x + (size_t)at * H, x + (size_t)(a / K) * H, (size_t)H * sizeof(float));
    }
    if (!q38cc_pool_groups(ch->pg_g, o, ng, ch->pg_x, H, I, fg - 100, fd - 100, ch->pg_gu, ch->pg_hh, ch->pg_dn, ch->pg_ax, ch->pg_ah)) {
        fprintf(stderr, "[chain] qwen38: the CPU's pool slots of layer %d failed\n", i);
        return 0;
    }
    for (int p = 0; p < npc; p++) {   /* after the misses, in rank order within a row */
        const int a = pa[p]; float *ys = ch->host_routed + (size_t)(a / K) * H;
        const float *dv = ch->pg_dn + (size_t)ch->pg_pos[p] * H, wv = w[a];
        for (int d = 0; d < H; d++) ys[d] += wv * dv[d];
    }
    ch->pg_pairs += (unsigned long long)npc; ch->pg_groups += (unsigned long long)ng; ch->pg_ms += (now_s() - tp) * 1e3;
    return 1;
}
/* the host's share of hybrid layer i: once the device's word says its routes and rows are
 * down, the slots the table lacks, its rows up, its word */
/* Q38_LOOKAHEAD=1 (a GGUF's experts): when the host takes a hybrid layer i's word in a decode step, the
 * device has also routed layer i + 1 from layer i's input (q38cc_dm_route); the experts of those routes
 * that are neither on the card nor in the pool nor in layer i + 1's RAM cache, at most Q38_LOOKAHEAD_MAX
 * (2) a layer, are read into that cache on a thread of their own while the host computes layer i and the
 * device runs on. Layer i + 1's step waits for that thread first; what it read is a hit there, what the
 * guess missed is read then as before. Only the reads move: the same experts, the same bits. Between
 * forwards the thread is idle (q38la_idle), so a cache is only ever written by one thread at a time. */
static int q38la_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LOOKAHEAD"); on = e && *e == '1' && g_q38_gguf; }
    return on;
}
static int q38la_max(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("Q38_LOOKAHEAD_MAX"); n = e && *e ? atoi(e) : 2; if (n < 0) n = 0; if (n > 32) n = 32; }
    return n;
}
typedef struct Q38La {
    pthread_t th; pthread_mutex_t mx; pthread_cond_t cv;
    Model *m; int started, quit, busy, layer, n, ids[32];
    uint8_t *mark;                  /* [layer * E + e]: read by the thread since the layer's last step */
    unsigned long long posted, reads, used, wait_n; double read_ms, wait_ms;
} Q38La;
static void q38la_load(Model *m, int layer, int eid) {   /* q38_expert_get's miss path, the books left alone */
    LCache *lc = &m->cache[layer];
    if (lc->by_expert[eid] >= 0) return;
    Slot *sl;
    if (q38_cache_grow_ok(lc)) { sl = &lc->slots[lc->n++]; sl->eid = -1; }
    else {
        const int vi = q38_victim(lc, layer, NULL);
        if (vi < 0) return;
        sl = &lc->slots[vi];
        if (sl->eid >= 0) lc->by_expert[sl->eid] = -1;
    }
    sl->eid = -1; q38_gg_load_expert(m, layer, eid, sl);
    sl->eid = eid; sl->used = m->clock; lc->by_expert[eid] = (int)(sl - lc->slots);
}
static void *q38la_main(void *p) {
    Q38La *la = (Q38La *)p;
    pthread_mutex_lock(&la->mx);
    for (;;) {
        while (!la->busy && !la->quit) pthread_cond_wait(&la->cv, &la->mx);
        if (la->quit) break;
        const int layer = la->layer, n = la->n;
        int ids[32]; memcpy(ids, la->ids, (size_t)n * sizeof(int));
        pthread_mutex_unlock(&la->mx);
        const double t0 = now_s();
        for (int k = 0; k < n; k++) { q38la_load(la->m, layer, ids[k]); la->mark[(size_t)layer * la->m->c.experts + ids[k]] = 1; }
        const double dt = (now_s() - t0) * 1e3;
        pthread_mutex_lock(&la->mx);
        la->reads += (unsigned long long)n; la->read_ms += dt; la->busy = 0;
        pthread_cond_broadcast(&la->cv);
    }
    pthread_mutex_unlock(&la->mx);
    return NULL;
}
static Q38La *q38la_of(Q38CChain *ch, Model *m) {
    if (ch->la || !q38la_on()) return ch->la;
    Q38La *la = (Q38La *)calloc(1, sizeof *la);
    if (!la || !(la->mark = (uint8_t *)calloc((size_t)m->c.layers * m->c.experts, 1))) { free(la); return NULL; }
    la->m = m; pthread_mutex_init(&la->mx, NULL); pthread_cond_init(&la->cv, NULL);
    if (pthread_create(&la->th, NULL, q38la_main, la)) { free(la->mark); free(la); return NULL; }
    la->started = 1; ch->la = la;
    fprintf(stderr, "[chain] qwen38: look-ahead on, up to %d experts a layer read one layer early (Q38_LOOKAHEAD, Q38_LOOKAHEAD_MAX)\n", q38la_max());
    return la;
}
static void q38la_idle(Q38La *la) {   /* the thread's reads done (before a step touches the cache they write) */
    if (!la) return;
    pthread_mutex_lock(&la->mx);
    if (la->busy) {
        const double t0 = now_s();
        while (la->busy) pthread_cond_wait(&la->cv, &la->mx);
        la->wait_ms += (now_s() - t0) * 1e3; la->wait_n++;
    }
    pthread_mutex_unlock(&la->mx);
}
/* layer i's step has its routes: what the thread read for it that the routes use; then layer i + 1's guesses */
static void q38la_step(Q38CChain *ch, Model *m, int i, int n, const int *ids) {
    Q38La *la = q38la_of(ch, m);
    if (!la) return;
    const int E = m->c.experts, K = m->c.topk, L = m->c.layers;
    uint8_t *mk = la->mark + (size_t)i * E;
    for (int a = 0; a < n * K; a++) if (ids[a] >= 0 && ids[a] < E && mk[ids[a]] == 1) { mk[ids[a]] = 2; la->used++; }
    memset(mk, 0, (size_t)E);
    if (i + 1 >= L || n > Q38CC_DM_ROWS) return;
    const int *g = (const int *)cc_ptr(ch->la_idsd) + (size_t)(i + 1) * ch->rows * K;
    const uint8_t *res = ch->dm_res + (size_t)(i + 1) * E;
    const LCache *lc = &m->cache[i + 1];
    int want[32], nw = 0;
    const int most = q38la_max();
    for (int a = 0; a < n * K && nw < most; a++) {   /* rank order, row by row: the likeliest first */
        const int e = g[a];
        if (e < 0 || e >= E || res[e] || lc->by_expert[e] >= 0) continue;
        int dup = 0;
        for (int k = 0; k < nw; k++) if (want[k] == e) { dup = 1; break; }
        if (!dup) want[nw++] = e;
    }
    if (!nw) return;
    pthread_mutex_lock(&la->mx);
    la->layer = i + 1; la->n = nw; memcpy(la->ids, want, (size_t)nw * sizeof(int)); la->busy = 1; la->posted++;
    pthread_cond_signal(&la->cv);
    pthread_mutex_unlock(&la->mx);
}
/* the host waits for the device's word v: a hybrid layer's routes and rows down */
static int q38cc_dm_wait(Q38CChain *ch, int i, unsigned v) {
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    double t0 = now_s();
    for (unsigned long spin = 0; *dw < v; spin++)
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || now_s() - t0 > 60.0)) {
            fprintf(stderr, "[chain] qwen38: the device did not reach layer %d's routes in 60 s (its word %u, %u awaited; the host's "
                            "word %u)\n", i, *dw, v, ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0]);
            return 0;
        }
    ch->dm_spin_ms += (now_s() - t0) * 1e3;
    return 1;
}
/* ---- Q38_MISS_STAGE: a prompt chunk's missed experts over the bus (local, on) ---------------
 * Under a RAM cap a prompt chunk's hybrid layer leaves the host every slot whose expert is on
 * neither the card nor the host pool (the RAM cache's and the file's): Qwen3.8-Flash-Next
 * UD-IQ2_XS under 32 GB on an RTX PRO 4000 spent 54 of a 10k-token prompt's 66 s in them. With
 * Q38_MISS_STAGE=1 the host, the layer's routes down, copies those experts (the most routed
 * first, as many as the prompt's staging holds at the layer's size; the file's rows, a slot held
 * interleaved by 16 unpacked) into page-locked RAM and over the bus into the staging, wave by wave
 * of the RAM cache's slots, and the card computes their slots on a table of their own (each
 * expert's weights read once for the chunk) into ms_y, added to the layer's sum; the host computes
 * only those past the staging. The layer is served before its sum is recorded, so that the card's
 * call waits for the copy. Only where nothing else stages (every framed layer hybrid, no lanes):
 * the staging is then the layer's alone. Not a decode step's: its few rows read an expert once.
 * The same prompt: 62.9 -> 26.5 s, decode the same (34.5 tok/s); chunks of 4096 rows 23.2 s, decode 32.3.
 * Q38_MISS_STAGE=0: the host computes them. */
static int q38cc_ms_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_MISS_STAGE"); on = !(e && *e == '0'); }
    return on;
}
/* Q38_MISS_STAGE_MIN: the slots a missed expert has in the chunk at least for its copy (6) */
static int q38cc_ms_min(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("Q38_MISS_STAGE_MIN"); n = e && *e ? atoi(e) : 6; if (n < 1) n = 1; }
    return n;
}
/* a chunk of n rows has its layer i take it */
static int q38cc_ms_layer(Q38CChain *ch, Model *m, int i, int n) {
    if (!q38cc_ms_on() || ch->ms_bad || n <= Q38CC_DM_ROWS || !ch->dm_stage || !ch->dm_part[i] || ch->ls_n > 0 || !cc_fetch_ready()) return 0;
    CcBuf *tab = q38cc_dm_tab(ch, n);
    if (tab == ch->dm_tabd) return 0;
    if (tab == ch->dm_tabb && ch->dm_frn)
        if (ch->dm_frn) for (int j = 0; j < m->c.layers; j++) if (ch->dm_frn[j] > 0) return 0;   /* the staging carries framed layers' pools */
    return 1;
}
/* its buffers at the chain's rows: 0 a lost device; ms_bad where they did not fit */
static int q38cc_ms_ready(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; int E = c->experts, H = c->hidden;
    const size_t r = (size_t)ch->rows;
    if (!ch->ms_cnt) {
        ch->ms_cnt = calloc((size_t)E, sizeof(int)); ch->ms_cand = malloc((size_t)E * sizeof(int));
        ch->ms_mark = calloc((size_t)E, 1); ch->ms_slot = malloc((size_t)E * sizeof(void *));
    }
    int ok = ch->ms_cnt && ch->ms_cand && ch->ms_mark && ch->ms_slot && cc_dev_addr(ch->dm_stage) &&
             cc_reserve(&ch->ms_bounce, ch->dm_stage_size, CC_DOWN) && cc_reserve(&ch->ms_tab, (size_t)E * sizeof(CcExpert), CC_DEV) &&
             cc_reserve(&ch->ms_img, (size_t)E * sizeof(CcExpert), CC_UP) && cc_reserve(&ch->ms_y, r * H * sizeof(float), CC_DEV);
    if (!ok) {
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: no room for Q38_MISS_STAGE's buffers; the host computes a prompt's missed experts\n");
        ch->ms_bad = 1;
    }
    return 1;
}
/* a RAM cache slot's expert into a place of the staging's layout (gate, up and down at 0, pg and
 * 2 pg), as the file has its rows */
static int q38cc_ms_copy(const Slot *s, char *dst, size_t pg, const int64_t eb[3]) {
    const Q38Weight *w[3] = {&s->gate, &s->up, &s->down};
    const size_t off[3] = {0, pg, 2 * pg};
    for (int k = 0; k < 3; k++) {
        if (!w[k]->data || w[k]->kind != Q38_WEIGHT_GGML) return 0;
        if (gq_r16_base(w[k]->gq_type) >= 0) {
            if ((int64_t)gq_row_bytes(gq_r16_base(w[k]->gq_type), w[k]->cols) * w[k]->rows != eb[k]) return 0;
            gq_r16_unpack(w[k]->gq_type, (uint8_t *)dst + off[k], (const uint8_t *)w[k]->data, w[k]->rows, w[k]->cols);
        } else {
            if ((int64_t)gq_row_bytes(w[k]->gq_type, w[k]->cols) * w[k]->rows != eb[k]) return 0;
            memcpy(dst + off[k], w[k]->data, (size_t)eb[k]);
        }
    }
    return 1;
}
/* layer i's nc candidates (ms_cand, their slots counted in ms_cnt, which it zeroes): those with
 * Q38_MISS_STAGE_MIN slots or more, the most routed first, as many as the staging holds, over the
 * bus into it, their entries in ms_img and ms_mark set (ms_n the experts, 0 none) */
static int q38cc_pa_miss_join(Q38CChain *ch);
static CcBuf *q38cc_pa_buf(Q38CChain *ch);
static int q38cc_ms_load(Q38CChain *ch, Model *m, int i, int nc) {
    Cfg *c = &m->c; int E = c->experts;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand;
    ch->ms_n = 0;
    int64_t gb = 0, db = 0;
    size_t st = 0;
    int cap = 0;
    if (q38cc_pool_types(m, i, &gb, &db)) { st = q38cc_lstride(ch, i); cap = st ? (int)(ch->dm_stage_size / st) : 0; }
    if (ch->pa_layer == i) cap -= ch->pa_np;   /* the places before the pooled experts copied ahead */
    if (cap > E) cap = E;
    if (ch->pa_mlayer == i) {   /* every miss of the layer read ahead (q38cc_pa_miss_start): all of them to their places */
        if (!ch->pa_fetched)
            for (int j = 0; j < ch->pa_mn; j++)   /* the ones these routes skip: not read where not started (unread bytes in their places, which no route reads) */
                if (!cnt[ch->pa_ml[j]]) __atomic_store_n(&ch->pa_skip[j], 1, __ATOMIC_RELEASE);
        const double tj = now_s();
        const int ok = q38cc_pa_miss_join(ch), nm = ch->pa_mn;
        ch->pa_join_ms += (now_s() - tj) * 1e3;
        if (ok && st && nm <= cap) {
            for (int q = 0; q < nc; q++) cnt[cand[q]] = 0;
            const double t0 = now_s();
            const size_t pg = Q38CC_PAD(gb), span = 2 * pg + (size_t)db;
            if (!ch->pa_fetched) {   /* not up already (q38cc_pa_miss_poll) */
                const CcFetch f = {cc_ptr(q38cc_pa_buf(ch)), 0, (size_t)(nm - 1) * st + span};
                if (!cc_fetch(ch->dm_stage, &f, 1)) return 0;
                ch->pa_bbusy[0] = 1;
            }
            const char *dbase = (const char *)cc_dev_addr(ch->dm_stage);
            CcExpert *img = (CcExpert *)cc_ptr(ch->ms_img);
            memset(img, 0, (size_t)E * sizeof *img);
            for (int j = 0; j < nm; j++) {
                const int e = ch->pa_ml[j];
                const char *g = dbase + (size_t)j * st;
                cand[j] = e;
                img[e].g = g; img[e].u = g + pg; img[e].d = g + 2 * pg;
                ch->ms_mark[e] = 1;
            }
            __sync_synchronize();
            ch->ms_n = nm; ch->ms_layers++; ch->ms_experts += (unsigned long long)nm;
            ch->ms_bytes += (double)nm * (double)st; ch->ms_copy_ms += (now_s() - t0) * 1e3;
            ch->pa_mlayers++; ch->pa_mexperts += (unsigned long long)nm;
            return 1;
        }
        ch->pa_mlayer = -1;   /* the read failed or the places changed: as before */
    }
    if (cap < 1) { for (int q = 0; q < nc; q++) cnt[cand[q]] = 0; return 1; }
    const size_t pg = Q38CC_PAD(gb), span = 2 * pg + (size_t)db;
    const int64_t eb[3] = {gb, gb, db};
    /* an expert's copy (1.45 to 2.09 MB at ~13 GB/s, and the host's copy into page-locked RAM) costs
     * about as much as six or seven of its slots on the host: those with fewer stay the host's */
    const int need = ch->ms_all ? 1 : q38cc_ms_min();
    int kept = 0;
    for (int q = 0; q < nc; q++) { if (cnt[cand[q]] >= need) cand[kept++] = cand[q]; else cnt[cand[q]] = 0; }
    nc = kept;
    if (!nc) return 1;
    if (nc > cap)   /* the most routed first */
        for (int q = 0; q < cap; q++) {
            int best = q;
            for (int r = q + 1; r < nc; r++)
                if (cnt[cand[r]] > cnt[cand[best]] || (cnt[cand[r]] == cnt[cand[best]] && cand[r] < cand[best])) best = r;
            int t = cand[q]; cand[q] = cand[best]; cand[best] = t;
        }
    const int h = nc < cap ? nc : cap;
    for (int q = 0; q < nc; q++) cnt[cand[q]] = 0;
    double t0 = now_s();
    char *bh = (char *)cc_ptr(ch->ms_bounce);
    const char *dbase = (const char *)cc_dev_addr(ch->dm_stage);
    CcExpert *img = (CcExpert *)cc_ptr(ch->ms_img);
    Slot **sl = (Slot **)ch->ms_slot;
    const int wcap = m->cache[i].cap < 1 ? 1 : m->cache[i].cap;
    /* Q38_MISS_STAGE_FILE (on): the GGUF's blocks straight from the file into the page-locked bounce, one copy and the
     * RAM cache left as the decode steps filled it. Through the cache each expert was read into a slot (another's
     * evicted) and copied again: a 12564-token prompt's 2258 missed experts, 2.5 GiB, in 0.93 s. 0: through the cache. */
    static int from_file = -1;
    if (from_file < 0) { const char *e = getenv("Q38_MISS_STAGE_FILE"); from_file = !(e && *e == '0'); }
    int direct = 0;
    if (from_file && g_q38_gguf) {
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 2) reduction(|:bad) if (h > 1)
        for (int j = 0; j < h; j++) bad |= !q38cc_pr_read(m, i, cand[j], bh + (size_t)j * st, gb, db);
        if (!bad) {
            const CcFetch f = {bh, 0, (size_t)(h - 1) * st + span};
            if (!cc_fetch(ch->dm_stage, &f, 1)) return 0;
            direct = 1;
        }
    }
    for (int j0 = direct ? h : 0; j0 < h; j0 += wcap) {   /* waves of the RAM cache's slots, each copied before the next recycles them */
        const int nw = h - j0 < wcap ? h - j0 : wcap;
        if (nw >= 2 && q38_expert_get_batch(m, i, cand + j0, nw, sl + j0)) {
            int bad = 0;
            #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
            for (int j = j0; j < j0 + nw; j++) bad |= !q38cc_ms_copy(sl[j], bh + (size_t)j * st, pg, eb);
            if (bad) { fprintf(stderr, "[chain] qwen38: layer %d's missed experts are not in the file's block rows\n", i); return 0; }
        } else
            for (int j = j0; j < j0 + nw; j++)   /* one at a time: each copied before the next read can take its slot */
                if (!q38cc_ms_copy(q38_expert_get(m, i, cand[j]), bh + (size_t)j * st, pg, eb)) {
                    fprintf(stderr, "[chain] qwen38: layer %d's missed experts are not in the file's block rows\n", i);
                    return 0;
                }
        const CcFetch f = {bh + (size_t)j0 * st, (size_t)j0 * st, (size_t)(nw - 1) * st + span};
        if (!cc_fetch(ch->dm_stage, &f, 1)) return 0;
    }
    ch->pa_bbusy[0] = 1;   /* the bounce read by these copies (q38cc_pa_miss_start waits for them) */
    memset(img, 0, (size_t)E * sizeof *img);
    for (int j = 0; j < h; j++) {
        const char *g = dbase + (size_t)j * st;
        CcExpert *x = &img[cand[j]];
        x->g = g; x->u = g + pg; x->d = g + 2 * pg;
        ch->ms_mark[cand[j]] = 1;
    }
    __sync_synchronize();   /* the entries (mapped memory) before the card's copy of them */
    ch->ms_n = h; ch->ms_layers++; ch->ms_experts += (unsigned long long)h;
    ch->ms_bytes += (double)h * (double)st; ch->ms_copy_ms += (now_s() - t0) * 1e3;
    return 1;
}
/* layer i's missed slots (dm_dev 0) of a chunk of n rows: their experts over the bus into the
 * staging (q38cc_ms_load), the slots marked the card's */
static int q38cc_ms_stage(Q38CChain *ch, Model *m, int i, int n, const int *ids) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand, nc = 0;
    for (int a = 0; a < n * K; a++) {
        const int e = ids[a];
        if (!ch->dm_dev[a] && e >= 0 && e < E && cnt[e]++ == 0) cand[nc++] = e;
    }
    if (!q38cc_ms_load(ch, m, i, nc)) return 0;
    if (!ch->ms_n) return 1;
    unsigned long long left = 0, took = 0;
    for (int a = 0; a < n * K; a++) {
        const int e = ids[a];
        if (ch->dm_dev[a] || e < 0 || e >= E) continue;
        if (ch->ms_mark[e]) { ch->dm_dev[a] = 1; took++; } else left++;
    }
    for (int q = 0; q < ch->ms_n; q++) ch->ms_mark[cand[q]] = 0;
    ch->ms_slots += took; ch->ms_left += left;
    return 1;
}
/* Q38_LM_HYBRID_CARD (on): a layer-major segment's hybrid layer whose routed experts all fit the staging beside the
 * card's residents runs as a layer with every expert on the card: its table row points at the staging for the
 * segment (q38cc_lmh_table), its chunks' experts in one call a group (q38cc_moe_group), no word of the host's, no
 * wait for it. Chunk by chunk it took three calls (the residents, the staged misses, their sum) and a round trip to
 * the host a chunk a layer: Qwen4-35B-A3B IQ3_XXS, 7.4 GiB of free VRAM, 19 GB of RAM, a 12564-token prompt: 4.8 s of
 * its 11.2 s recording those chunks and serving the host's few slots. 0: as before. */
static int q38cc_lmh_card_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_HYBRID_CARD"); on = !(e && *e == '0'); }
    return on;
}
/* Q38_LM_HYBRID_POOL (on): 0 leaves a hybrid layer's pooled experts where they are, read over the bus by every chunk */
static int q38cc_lmh_pool_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_HYBRID_POOL"); on = !(e && *e == '0'); }
    return on;
}
/* Q38_LM_POOL_AHEAD (on): 0 copies a hybrid layer's pooled experts after its routes, the card waiting for them */
static int q38cc_pa_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_POOL_AHEAD"); on = !(e && *e == '0'); }
    return on;
}
/* A layer-major segment's hybrid layer i, before its first pass: every pooled expert of the layer (a long segment's
 * rows take nearly all of them) into the staging's last places, on the copy stream beside the pass's attention and
 * DeltaNet, which read no expert; the routes after the pass then find them there (q38cc_lmh_pool) and the misses
 * take the places before them (q38cc_ms_load). The staging is free once the layer before read it (its last
 * fetch_done). After the routes the card waited for the copy: an 88K prompt on an 8 GB card, 30.6 GiB of pooled
 * experts over 200 hybrid layer steps. 1 issued or not wanted, 0 failed */
static int q38cc_pa_issue(Q38CChain *ch, Model *m, int i) {
    Cfg *c = &m->c; const int E = c->experts;
    ch->pa_layer = -1; ch->pa_np = 0;
    if (!q38cc_pa_on() || !q38cc_lmh_pool_on() || !ch->lmh_img || !ch->pool_of || ch->dm_fmt < 100 || !ch->dm_stage ||
        (ch->dm_frn && ch->dm_frn[i] > 0)) return 1;
    int64_t gb = 0, db = 0;
    if (!q38cc_pool_types(m, i, &gb, &db)) return 1;
    const size_t st = q38cc_lstride(ch, i);
    const int cap = st ? (int)(ch->dm_stage_size / st) : 0;
    const char *dbase = (const char *)cc_dev_addr(ch->dm_stage);
    if (!dbase || cap < 2) return 1;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    int np = 0;
    for (int e = 0; e < E; e++) np += res[e] >= 2 && ch->pool_of[(size_t)i * E + e] >= 0;
    if (!np || 4 * np > 3 * cap) return 1;   /* a quarter of the places left to the misses at least */
    if (!ch->pa_place) ch->pa_place = (int *)malloc((size_t)E * sizeof(int));
    if (!ch->pa_fr) ch->pa_fr = (CcFetch *)malloc((size_t)E * sizeof(CcFetch));
    if (!ch->pa_place || !ch->pa_fr) return 1;
    const size_t pg = Q38CC_PAD(gb), span = 2 * pg + (size_t)db;
    const int first = cap - np;
    int h = 0, k = 0, pblk = -1;
    for (int e = 0; e < E; e++) {
        ch->pa_place[e] = -1;
        if (res[e] < 2 || ch->pool_of[(size_t)i * E + e] < 0) continue;
        const int blk = q38cc_pool_blk(ch, ch->pool_of[(size_t)i * E + e]);
        const char *src = q38cc_pool_hptr(ch, ch->pool_of[(size_t)i * E + e]);
        const size_t dst = (size_t)(first + h) * st;
        CcFetch *pr = k ? &ch->pa_fr[k - 1] : NULL;
        if (pr && blk == pblk && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst)) pr->bytes = dst + span - pr->dst;
        else ch->pa_fr[k++] = (CcFetch){src, dst, span};
        pblk = blk;
        ch->pa_place[e] = first + h++;
    }
    if (!cc_fetch(ch->dm_stage, ch->pa_fr, k)) return 0;
    ch->pa_layer = i; ch->pa_np = np;
    ch->pa_layers++; ch->pa_experts += (unsigned long long)np; ch->pa_bytes += (double)np * (double)st;
    return 1;
}
/* the misses' bounce: the staging's own (ms_bounce, page-locked already), no RAM of its own: two bounces of their own
 * (0.2 GiB of page-locked RAM) slowed an 8 GB card's decode after a long prompt */
static CcBuf *q38cc_pa_buf(Q38CChain *ch) { return ch->ms_bounce; }
/* a reader of the layer's misses: each claims the next one, its read skipped where the routes did not take it */
static void *q38cc_pa_reader(void *arg) {
    Q38CChain *ch = (Q38CChain *)arg;
#ifdef __linux__
    (void)setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);   /* the host thread recording the frames first */
#endif
    char *bh = (char *)cc_ptr(q38cc_pa_buf(ch));
    for (;;) {
        const int j = __atomic_fetch_add(&ch->pa_next, 1, __ATOMIC_ACQ_REL);
        if (j >= ch->pa_mn) break;
        if (!__atomic_load_n(&ch->pa_skip[j], __ATOMIC_ACQUIRE) &&
            !q38cc_pr_read(ch->pa_m, ch->pa_mlayer, ch->pa_ml[j], bh + (size_t)j * ch->pa_st, ch->pa_gb, ch->pa_db))
            __atomic_store_n(&ch->pa_th_bad, 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&ch->pa_done, 1, __ATOMIC_ACQ_REL);
    }
    gguf_direct_release();   /* the thread's aligned read buffer: a reader lives one layer step */
    return NULL;
}
static int q38cc_pa_miss_join(Q38CChain *ch) {
    if (!ch->pa_th_on) return 1;
    for (int t = 0; t < ch->pa_th_on; t++) pthread_join(ch->pa_th[t], NULL);
    ch->pa_th_on = 0;
    return !ch->pa_th_bad;
}
/* Q38_LM_MISS_AHEAD (on): a segment of gn rows' hybrid layer i, before its first pass: every expert of the layer neither
 * on the card nor in the pool read from the file by a thread beside the pass (a segment of 1024 rows or more takes
 * nearly all of them), for q38cc_ms_load to copy at once after the routes. The host read them after the routes, the
 * card waiting: an 88K prompt on an 8 GB card, 40.8 -> 39.3 s, a 12.5K one 5.95 -> 5.69 s. 1 started or not wanted, 0 failed */
static int q38cc_pa_miss_start(Q38CChain *ch, Model *m, int i, int gn) {
    Cfg *c = &m->c; const int E = c->experts;
    q38cc_pa_miss_join(ch);
    ch->pa_mlayer = -1; ch->pa_mn = 0;
    static int mon = -1;
    if (mon < 0) { const char *e = getenv("Q38_LM_MISS_AHEAD"); mon = !(e && *e == '0'); }
    if (!mon || !q38cc_pa_on() || gn < 1024 || !g_q38_gguf || !q38cc_lmh_card_on() || !q38cc_lmh_pool_on() || ch->dm_fmt < 100 ||
        !ch->dm_stage || !ch->ms_cnt || ch->ms_bad || (ch->dm_frn && ch->dm_frn[i] > 0)) return 1;
    int64_t gb = 0, db = 0;
    if (!q38cc_pool_types(m, i, &gb, &db)) return 1;
    const size_t st = q38cc_lstride(ch, i);
    const int cap = st ? (int)(ch->dm_stage_size / st) : 0;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    if (!ch->pa_ml) ch->pa_ml = (int *)malloc((size_t)E * sizeof(int));
    if (!ch->pa_skip) ch->pa_skip = (uint8_t *)malloc((size_t)E);
    if (!ch->pa_ml || !ch->pa_skip) return 1;
    int nm = 0;
    for (int e = 0; e < E; e++) if (!res[e]) ch->pa_ml[nm++] = e;
    if (!nm || nm + (ch->pa_layer == i ? ch->pa_np : 0) > cap) return 1;
    if (!q38cc_pa_buf(ch) || cc_bytes(q38cc_pa_buf(ch)) < (size_t)nm * st) return 1;
    if (ch->pa_bbusy[0]) {   /* the layer before's copy from it not seen to end: wait for it (the one wait of a layer) */
        if (!cc_finish()) return 0;
        ch->pa_bbusy[0] = ch->pa_bbusy[1] = 0;
    }
    ch->pa_m = m; ch->pa_st = st; ch->pa_gb = gb; ch->pa_db = db; ch->pa_mn = nm; ch->pa_mlayer = i; ch->pa_th_bad = 0; ch->pa_next = 0;
    ch->pa_done = 0; ch->pa_fetched = 0;
    memset(ch->pa_skip, 0, (size_t)nm);
    /* readers, each a read in flight (the file's reads wait on the drive, not on the cores): Q38_LM_MISS_THREADS */
    static int ntw = -1;
    if (ntw < 0) { const char *e = getenv("Q38_LM_MISS_THREADS"); ntw = e && *e ? atoi(e) : 4; if (ntw < 1) ntw = 1; if (ntw > 32) ntw = 32; }
    const int nt = nm < ntw ? nm : ntw;
    for (int t = 0; t < nt; t++) {
        if (pthread_create(&ch->pa_th[t], NULL, q38cc_pa_reader, ch)) break;
        ch->pa_th_on = t + 1;
    }
    if (!ch->pa_th_on) { ch->pa_mlayer = -1; ch->pa_mn = 0; }
    return 1;
}
/* in the first pass, between its chunks: the layer's misses all read (q38cc_pa_miss_start) go up at once, beside the
 * pass, instead of after the routes with the card waiting for them (8-10 ms a layer step on an 8 GB card's 88K
 * prompt); the routes then only point the table at them. 1 issued or not yet, 0 failed */
static int q38cc_pa_miss_poll(Q38CChain *ch, Model *m) {
    if (!ch->pa_th_on || ch->pa_fetched || ch->pa_mlayer < 0 || __atomic_load_n(&ch->pa_done, __ATOMIC_ACQUIRE) < ch->pa_mn) return 1;
    if (!q38cc_pa_miss_join(ch)) { ch->pa_mlayer = -1; return 1; }   /* a read failed: the routes' misses as before */
    int64_t gb = 0, db = 0;
    if (!q38cc_pool_types(m, ch->pa_mlayer, &gb, &db)) return 1;
    const size_t pg = Q38CC_PAD(gb), span = 2 * pg + (size_t)db;
    const CcFetch f = {cc_ptr(q38cc_pa_buf(ch)), 0, (size_t)(ch->pa_mn - 1) * ch->pa_st + span};
    if (!cc_fetch(ch->dm_stage, &f, 1)) return 0;
    ch->pa_bbusy[0] = 1; ch->pa_fetched = 1; ch->pa_early++;
    return 1;
}
/* A hybrid layer's pooled experts that the segment's rows take, into the staging once a segment, after the misses'
 * places (q38cc_ms_load's ms_n): the copies from the pool's page-locked RAM, the layer's table rows that point at
 * them in lmh_img (and the rows as they are, which each chunk puts back: q38cc_lmh_chunk). The chunks' GEMMs then
 * read the card's memory. They read the pool's RAM over the bus, every chunk every expert it took: Qwen4-35B-A3B
 * IQ3_XXS, 7.4 GiB of free VRAM and 19 GB of RAM (a pool of 6065 of the 7462 experts the card leaves, so every
 * layer hybrid), a 12564-token prompt: 310 s, 1.5 million pooled slots. The GGUF's experts only (their places in
 * the pool are the staging's layout); the staging's places left after the misses, the first experts by number. */
static int q38cc_lmh_pool(Q38CChain *ch, Model *m, int i, int nr, const int *ids, int full) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    ch->lmh_pn = 0; ch->lmh_full = 0;
    if (!q38cc_lmh_pool_on() || !ch->lmh_img || !ch->lmh_fr || !ch->lmh_seen || ch->dm_fmt < 100) return 1;
    int64_t gb = 0, db = 0;
    if (!q38cc_pool_types(m, i, &gb, &db)) return 1;
    const size_t st = q38cc_lstride(ch, i);
    const int pa = ch->pa_layer == i ? ch->pa_np : 0;   /* the layer's pooled experts already there (q38cc_pa_issue) */
    const int cap = (st ? (int)(ch->dm_stage_size / st) : 0) - pa, first = ch->ms_n;
    const char *dbase = (const char *)cc_dev_addr(ch->dm_stage);
    if (!dbase || (cap <= first && !full && !pa)) return 1;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    uint8_t *seen = ch->lmh_seen;
    int any = 0;
    memset(seen, 0, (size_t)E);
    if (ch->pool_of)
        for (int a = 0; a < nr * K; a++) { const int e = ids[a]; if (e >= 0 && e < E && res[e] >= 2 && ch->pool_of[(size_t)i * E + e] >= 0 && !seen[e]) { seen[e] = 1; any++; } }
    if (!any && !full) return 1;
    const CcExpert *row = (q38cc_dm_tab(ch, ch->rows) == ch->dm_tabb && ch->dm_hostb ? ch->dm_hostb : ch->dm_host) + (size_t)i * E;
    CcExpert *img = (CcExpert *)cc_ptr(ch->lmh_img);
    memcpy(img, row, (size_t)E * sizeof *img); memcpy(img + E, row, (size_t)E * sizeof *img);
    const size_t pg = Q38CC_PAD(gb), span = 2 * pg + (size_t)db;
    int h = 0, k = 0, pblk = -1, ha = 0;
    for (int e = 0; e < E; e++) {
        if (!seen[e]) continue;
        if (pa && ch->pa_place[e] >= 0) {   /* copied ahead */
            const char *g = dbase + (size_t)ch->pa_place[e] * st;
            CcExpert *x = &img[e];
            memset(x, 0, sizeof *x);
            x->g = g; x->u = g + pg; x->d = g + 2 * pg;
            ha++;
            continue;
        }
        if (first + h >= cap) continue;
        const int blk = q38cc_pool_blk(ch, ch->pool_of[(size_t)i * E + e]);   /* a run stays in one block (q38cc_stage_table) */
        const char *src = q38cc_pool_hptr(ch, ch->pool_of[(size_t)i * E + e]);
        const size_t dst = (size_t)(first + h) * st;
        const char *g = dbase + dst;
        CcExpert *x = &img[e];
        memset(x, 0, sizeof *x);
        x->g = g; x->u = g + pg; x->d = g + 2 * pg;
        CcFetch *pr = k ? &ch->lmh_fr[k - 1] : NULL;
        if (pr && blk == pblk && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst)) pr->bytes = dst + span - pr->dst;   /* the run goes on */
        else ch->lmh_fr[k++] = (CcFetch){src, dst, span};
        pblk = blk;
        h++;
    }
    if (pa) { ch->pa_used += (unsigned long long)ha; ch->pa_after += (unsigned long long)h; }
    h += ha;
    if (full && h == any) {   /* the misses' places too (q38cc_ms_load's): the table's row is then the whole layer's */
        for (int q = 0; q < first; q++) {
            const char *g = dbase + (size_t)q * st;
            CcExpert *x = &img[ch->ms_cand[q]];
            memset(x, 0, sizeof *x);
            x->g = g; x->u = g + pg; x->d = g + 2 * pg;
        }
        ch->lmh_full = 1;
    }
    __sync_synchronize();   /* the rows (mapped memory) before the card's copy of them */
    if (k && !cc_fetch(ch->dm_stage, ch->lmh_fr, k)) return 0;
    ch->lmh_pn = h; ch->lmh_pool_layers += h > 0; ch->lmh_pool_experts += (unsigned long long)h; ch->lmh_pool_bytes += (double)h * (double)st;
    return 1;
}
/* A layer every expert of which is on the card or in the pool, in a prompt whose other layers are hybrid: its pooled
 * experts are read where they are too (q38cc_stage_table's ms_hyb leaves the staging to the misses), so it takes
 * the hybrid layers' route for their copy once a segment. The host has no slot of it: no word, no wait. */
static int q38cc_lmh_pooled(Q38CChain *ch, Model *m, int i) {
    if (!q38cc_lmh_pool_on() || !ch->lmh_img || !ch->pool_of || ch->dm_fmt < 100 || (ch->dm_frn && ch->dm_frn[i] > 0)) return 0;
    const uint8_t *res = ch->dm_res + (size_t)i * m->c.experts;
    for (int e = 0; e < m->c.experts; e++) if (res[e] >= 2) return 1;
    return 0;
}
/* Q38_LM_HYBRID: a layer-major segment's layer i, the routes of its nr rows (ids): the experts
 * neither the card nor the host pool holds over the bus once for every chunk of the segment
 * (q38cc_ms_load), ms_mark kept for the chunks' serves (q38cc_lmh_end clears it) */
static int q38cc_lmh_stage(Q38CChain *ch, Model *m, int i, int nr, const int *ids) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand, nc = 0;
    for (int a = 0; a < nr * K; a++) {
        const int e = ids[a];
        if (e >= 0 && e < E && !res[e] && cnt[e]++ == 0) cand[nc++] = e;
    }
    /* Q38_LM_HYBRID_CARD: where the staging holds every miss and every pooled expert these rows take, all of them go
     * there (a miss with one slot too) and the layer runs as one whose experts are all on the card */
    int full = 0;
    ch->ms_all = 0;
    if (q38cc_lmh_card_on() && q38cc_lmh_pool_on() && ch->lmh_img && ch->lmh_seen && ch->dm_fmt >= 100) {
        int64_t gb = 0, db = 0; int np = 0;
        uint8_t *seen = ch->lmh_seen;
        memset(seen, 0, (size_t)E);
        for (int a = 0; a < nr * K; a++) { const int e = ids[a]; if (e >= 0 && e < E && res[e] >= 2 && !seen[e]) { seen[e] = 1; np++; } }
        const size_t st = q38cc_pool_types(m, i, &gb, &db) ? q38cc_lstride(ch, i) : 0;
        const int nmis = ch->pa_mlayer == i ? ch->pa_mn : nc;
        full = st && (ch->pa_layer == i ? (size_t)(nmis + ch->pa_np) : (size_t)(nmis + np)) <= ch->dm_stage_size / st && nmis <= E;
    }
    const int want = ch->pa_mlayer == i ? ch->pa_mn : nc;
    ch->ms_all = full;
    const int ok = q38cc_ms_load(ch, m, i, nc);
    ch->ms_all = 0;
    if (!ok) return 0;
    if (ch->ms_n) ch->lmh_layers++;
    if (!q38cc_lmh_pool(ch, m, i, nr, ids, full && ch->ms_n == want)) return 0;
    if (ch->lmh_full) ch->lmh_full_layers++; else ch->lmh_part_layers++;
    return 1;
}
static void q38cc_lmh_end(Q38CChain *ch) {
    for (int q = 0; q < ch->ms_n; q++) ch->ms_mark[ch->ms_cand[q]] = 0;
    ch->ms_n = 0; ch->lmh_pn = 0; ch->lmh_full = 0; ch->pa_layer = -1;
    q38cc_pa_miss_join(ch); ch->pa_mlayer = -1;
}
/* the card's call of the staged experts of layer i (q38cc_ms_stage's) into ms_y, once their copy landed: after the
 * layer's sum, in the layer's dm_hid, which that sum has read */
static int q38cc_ms_card(Q38CChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    const CcRegion r = {0, 0, (size_t)E * (sizeof(CcExpert) / 4)};
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 3, 0, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);
    return cc_fetch_wait() && cc_copy_regions(ch->ms_tab, ch->ms_img, &r, 1) &&
           cc_moe(ch->ms_tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->ms_y, NULL, &mp) && cc_fetch_done();
}
static int g_q38cc_hs_abort;   /* the host-share thread's jobs given up (q38cc_hs_join) */
static inline void q38cc_relax(void);
/* every entry dm_late still holds, out (at the host's share of any layer: the device is at that layer's routes, past
 * every layer whose entries it read). An entry left there would have the device sum an expert twice once it is on the
 * card, or read one a step that did not wait for the host (q38cc_dm_skips) had not asked for. */
static void q38cc_late_clear(Q38CChain *ch, int E) {
    for (int d = 0; d < ch->late_ndirty; d++) {
        const int i = ch->late_dirty[d];
        CcExpert *lt = (CcExpert *)cc_ptr(ch->dm_late) + (size_t)i * E;
        const int *prev = ch->late_prev + (size_t)i * Q38CC_LATE_MAX;
        for (int p = 0; p < ch->late_prevn[i]; p++) memset(&lt[prev[p]], 0, sizeof *lt);
        ch->late_prevn[i] = 0;
    }
    ch->late_ndirty = 0;
}
/* The late path in two halves around the host's share (#3428). The device reads the published rows only after the
 * host's word (q38cc_dm_sum), so the host's own reads come first and cannot recycle a published slot; the published
 * experts are at most the layer cache's cap, so each has a slot of its own, and every slot is checked to hold its
 * expert before any row is published.
 * q38cc_late_pick: a decode step's missed slots of layer i (dm_dev 0) whose experts the device will take, marked
 * dm_dev (mark[a] = 1); ex/ne their experts. Returns the slots left to the host. */
static int q38cc_late_pick(Q38CChain *ch, Model *m, int i, int n, const int *ids, int *ex, int *ne_out, uint8_t *mark) {
    Cfg *c = &m->c; const int E = c->experts, K = c->topk, H = c->hidden, I = c->inter;
    int left = 0, fg, fd, ne = 0;
    *ne_out = 0;
    memset(mark, 0, (size_t)n * K);
    for (int a = 0; a < n * K; a++) left += !ch->dm_dev[a];
    if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100 ||
        gq_row_bytes(fg - 100, H) % 4 || gq_row_bytes(fd - 100, I) % 4) return left;
    LCache *lc = &m->cache[i];
    q38_cache_grow_ok(lc);   /* low RAM freezes the cap before the step is sized against it */
    const int most = lc->cap < Q38CC_LATE_MAX ? lc->cap : Q38CC_LATE_MAX;
    for (int a = 0; a < n * K; a++) {
        const int e = ids[a];
        if (ch->dm_dev[a] || e < 0 || e >= E) continue;
        int seen = 0;
        for (int j = 0; j < ne && !seen; j++) seen = ex[j] == e;
        if (!seen && ne < most) ex[ne++] = e;
    }
    left = 0;
    for (int a = 0; a < n * K; a++) {
        if (ch->dm_dev[a]) continue;
        int on = 0;
        for (int j = 0; j < ne && !on; j++) on = ex[j] == ids[a];
        if (on) { ch->dm_dev[a] = 1; mark[a] = 1; ch->late_slots++; ch->dm_pairs--; } else { left++; ch->late_left++; }
    }
    *ne_out = ne;
    return left;
}
/* q38cc_late_load: after the host's share, the picked experts into the RAM cache (in parallel where the cache holds
 * the step's, q38_expert_get_batch) and the rows' addresses into dm_late for the device. 0 when a slot does not hold
 * its expert in the file's form: then nothing is published, and the caller gives the marked slots back to the host. */
static int q38cc_late_load(Q38CChain *ch, Model *m, int i, const int *ex, int ne) {
    Cfg *c = &m->c; const int E = c->experts;
    int fg, fd;
    if (!ne) return 1;
    const double t0 = now_s();
    if (!qt_chain_layer_format(i, &fg, &fd)) return 0;
    Slot *sel[Q38CC_LATE_MAX];
    if (!(ne >= 2 && q38_expert_get_batch(m, i, ex, ne, sel)))
        for (int j = 0; j < ne; j++) sel[j] = q38_expert_get(m, i, ex[j]);
    int ok = 1;
    for (int j = 0; j < ne && ok; j++) {   /* after every load: a later one may have taken an earlier one's slot */
        const Slot *sl = sel[j];
        ok = sl && sl->eid == ex[j] && sl->gate.kind == Q38_WEIGHT_GGML && sl->up.kind == Q38_WEIGHT_GGML &&
             sl->down.kind == Q38_WEIGHT_GGML && sl->gate.gq_type == fg - 100 && sl->up.gq_type == fg - 100 &&
             sl->down.gq_type == fd - 100 && sl->gate.data && sl->up.data && sl->down.data;
    }
    if (ok) {
        CcExpert *lt = (CcExpert *)cc_ptr(ch->dm_late) + (size_t)i * E;
        int *prev = ch->late_prev + (size_t)i * Q38CC_LATE_MAX;
        for (int j = 0; j < ne; j++) {
            CcExpert x = {sel[j]->gate.data, sel[j]->up.data, sel[j]->down.data, NULL, NULL, NULL, 0, 0};
            if (!ch->late_prevn[i]) ch->late_dirty[ch->late_ndirty++] = i;
            lt[ex[j]] = x;
            prev[ch->late_prevn[i]++] = ex[j];
        }
    }
    ch->late_ms += (now_s() - t0) * 1e3;
    return ok;
}
static int q38cc_dm_serve(Q38CChain *ch, Model *m, int i, int n, unsigned v) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk;
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    double t0 = now_s();
    for (unsigned long spin = 0; *dw < v; spin++) {
        q38cc_relax();
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || __atomic_load_n(&g_q38cc_hs_abort, __ATOMIC_ACQUIRE) || now_s() - t0 > 60.0)) {
            fprintf(stderr, "[chain] qwen38: the device did not reach layer %d's routes in 60 s (its word %u, %u awaited; the host's "
                            "word %u)\n", i, *dw, v, ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0]);
            return 0;
        }
    }
    double t1 = now_s();
    const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
    const float *w = (const float *)cc_ptr(ch->dm_wd) + (size_t)i * ch->rows * K;
    const float *x = (const float *)cc_ptr(ch->mixd);
    if (ch->la) q38la_idle(ch->la);             /* its reads of this layer done */
    if (q38la_on() && ch->la_idsd) q38la_step(ch, m, i, n, ids);   /* the next layer's read meanwhile */
    if (ch->late_on) q38cc_late_clear(ch, E);
    /* the slots the table lacks: the pool's (pool_cpu: their rows in the pool's cached RAM,
     * computed in place as vk_tier.c's hybrid steps do) and the true misses (the RAM cache) */
    const int pc = q38cc_pc_step(ch, n), big = n > Q38CC_DM_ROWS;   /* big: a prompt chunk's, by expert */
    if (n * K > ch->dm_dev_cap) {
        uint8_t *dd = realloc(ch->dm_dev, (size_t)n * K);
        if (!dd) { fprintf(stderr, "[chain] qwen38: no memory for layer %d's slots\n", i); return 0; }
        ch->dm_dev = dd; ch->dm_dev_cap = n * K;
    }
    if (big && ch->pg_cap < n * K) {
        int *pa2 = realloc(ch->pg_a, (size_t)n * K * sizeof(int)), *ps2 = pa2 ? realloc(ch->pg_pos, (size_t)n * K * sizeof(int)) : NULL;
        if (pa2) ch->pg_a = pa2;
        if (ps2) ch->pg_pos = ps2;
        if (!pa2 || !ps2) { fprintf(stderr, "[chain] qwen38: no memory for layer %d's slots\n", i); return 0; }
        ch->pg_cap = n * K;
    }
    int npc = 0, nmiss = 0, pa_d[Q38CC_DM_ROWS * 32], *pa = big ? ch->pg_a : pa_d;
    const int pmax = big ? n * K : Q38CC_DM_ROWS * 32;
    const uint8_t *lsm = ch->ls_i == i ? ch->ls_mark : NULL;   /* a lane chunk's experts staged for the card (q38cc_lane_stage) */
    for (int a = 0; a < n * K; a++) {
        int e = ids[a]; const uint8_t r = e < 0 || e >= E ? 1 : lsm && lsm[e] ? 1 : pc && ch->dm_tdb && ch->dm_tdb[(size_t)i * E + e] ? 1 : ch->dm_res[(size_t)i * E + e];   /* dm_tdb: the bus's share, the device's */
        if (r == Q38CC_PEER && ch->p2 && (!big || ch->p2_chunk)) { ch->dm_dev[a] = 1; continue; }   /* another card's, in the frame */
        if (r == Q38CC_PEER) { ch->dm_dev[a] = 2; nmiss++; ch->peer_slots++; continue; }   /* another card's, through the host's step */
        const int pool = pc && r >= 2 && npc < pmax;
        ch->dm_dev[a] = (uint8_t)(r && !(pc && r >= 2 && !pool) ? 1 : 0);   /* the grouped path's: a miss, or a pooled slot past pa */
        /* the late path decides a miss as the device does, by the table's entry (dm_host is what the device's table was
         * written from before this frame): an evicted resident whose pool entry is gone keeps dm_res 2 and no entry */
        if (ch->late_on && !big && e >= 0 && e < E && !(lsm && lsm[e])) ch->dm_dev[a] = ch->dm_host[(size_t)i * E + e].g != NULL;
        if (pool) pa[npc++] = a;
        if (!ch->dm_dev[a]) nmiss++;
        if (!ch->dm_dev[a] || pool) ch->dm_pairs++;
    }
    if (big && ch->ms_want && nmiss) {   /* Q38_MISS_STAGE: the missed experts the staging holds go to the card */
        if (!q38cc_ms_stage(ch, m, i, n, ids)) return 0;
        if (ch->ms_n) { const int was = nmiss; nmiss = 0; for (int a = 0; a < n * K; a++) nmiss += !ch->dm_dev[a]; ch->dm_pairs -= (unsigned long long)(was - nmiss); }
    } else if (big && ch->ms_seg && ch->ms_n && nmiss) {   /* Q38_LM_HYBRID: the segment's staged experts (q38cc_lmh_stage) */
        int took = 0;
        for (int a = 0; a < n * K; a++) {
            const int e = ids[a];
            if (!ch->dm_dev[a] && e >= 0 && e < E && ch->ms_mark[e]) { ch->dm_dev[a] = 1; took++; }
        }
        ch->ms_slots += (unsigned long long)took; ch->ms_left += (unsigned long long)(nmiss - took);
        ch->dm_pairs -= (unsigned long long)took; nmiss -= took;
    }
    /* the device waits for the word wherever a route has no table entry (q38cc_dm_skips): a step whose misses were handed
     * to the device (the late path) still sends it */
    const int had_miss = nmiss;
    int lex[Q38CC_LATE_MAX], lne = 0;
    uint8_t lmark[Q38CC_LATE_MAX];
    if (ch->late_on && !big && nmiss && n * K <= Q38CC_LATE_MAX) nmiss = q38cc_late_pick(ch, m, i, n, ids, lex, &lne, lmark);   /* the device's, from the RAM cache */
    if (!npc && !had_miss && q38cc_dm_skips(ch, n, 0)) { ch->dm_skip++; ch->dm_spin_ms += (t1 - t0) * 1e3; return 1; }   /* the device went on */
    if (nmiss && !q38_moe_decode_grouped(m, &m->L[i], i, x, n, ch->host_routed, NULL, 1, 0, ids, w, ch->dm_dev)) {
        fprintf(stderr, "[chain] qwen38: the host's step refused layer %d's experts\n", i);
        return 0;
    }
    if (lne && !q38cc_late_load(ch, m, i, lex, lne)) {   /* a slot without its expert: the picked slots are the host's again */
        for (int a = 0; a < n * K; a++)
            if (lmark[a]) { ch->dm_dev[a] = 0; ch->late_slots--; ch->dm_pairs++; ch->late_left++; nmiss++; }
        if (!q38_moe_decode_grouped(m, &m->L[i], i, x, n, ch->host_routed, NULL, 1, 0, ids, w, ch->dm_dev)) {
            fprintf(stderr, "[chain] qwen38: the host's step refused layer %d's experts\n", i);
            return 0;
        }
    }
    if (!nmiss) memset(ch->host_routed, 0, (size_t)n * H * sizeof(float));
    if (npc && big) {   /* a prompt chunk's, by expert */
        if (!q38cc_serve_groups(ch, m, i, n, ids, w, x, pa, npc)) return 0;
    } else if (npc) {
        double tp = now_s();
        int fg = 100 + Q38CC_I4_TYPE, fd = fg;
        if (!ch->i4_pool && (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100)) {
            fprintf(stderr, "[chain] qwen38: layer %d's pooled experts have no block types for the CPU\n", i);
            return 0;
        }
        const int I = c->inter, tg = fg - 100, td = fd - 100;
        if (ch->pc_cap < npc) {
            free(ch->pc_gu); free(ch->pc_hh); free(ch->pc_dn);
            ch->pc_gu = malloc((size_t)npc * 2 * I * sizeof(float)); ch->pc_hh = malloc((size_t)npc * I * sizeof(float));
            ch->pc_dn = malloc((size_t)npc * H * sizeof(float));
            ch->pc_cap = ch->pc_gu && ch->pc_hh && ch->pc_dn ? npc : 0;
            if (!ch->pc_cap) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        }
        const uint8_t *gp[Q38CC_DM_ROWS * 32]; const float *xp[Q38CC_DM_ROWS * 32];
        for (int p = 0; p < npc; p++) {
            const int a = pa[p]; const char *g = q38cc_pool_host(ch, i * E + ids[a]);
            if (!g) { fprintf(stderr, "[chain] qwen38: layer %d's expert %d has no place in the host pool\n", i, ids[a]); return 0; }
            gp[p] = (const uint8_t *)g; xp[p] = x + (size_t)(a / K) * H;
        }
        if (!(ch->i4_pool ? q38cc_pool_pairs_i4(ch->i4_off, gp, xp, npc, H, I, ch->pc_gu, ch->pc_hh, ch->pc_dn)
                          : q38cc_pool_pairs(gp, xp, npc, H, I, tg, td, ch->pc_gu, ch->pc_hh, ch->pc_dn))) {
            fprintf(stderr, "[chain] qwen38: the CPU's pool slots of layer %d failed\n", i);
            return 0;
        }
        for (int p = 0; p < npc; p++) {   /* after the misses, in rank order within a row */
            const int a = pa[p]; float *ys = ch->host_routed + (size_t)(a / K) * H; const float *o = ch->pc_dn + (size_t)p * H, wv = w[a];
            for (int d = 0; d < H; d++) ys[d] += wv * o[d];
        }
        ch->pc_pairs += (unsigned long long)npc; ch->pc_ms += (now_s() - tp) * 1e3;
    }
    memcpy(cc_ptr(ch->dm_hy), ch->host_routed, (size_t)n * H * sizeof(float));
    __sync_synchronize();   /* the rows (write-combined memory) before the word */
    if (!cc_host_word_skip(v, "qwen38")) ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = v;
    __sync_synchronize();
    double t2 = now_s();
    ch->dm_hyb++; ch->dm_spin_ms += (t1 - t0) * 1e3; ch->dm_host_ms += (t2 - t1) * 1e3; ch->host_ms += (t2 - t1) * 1e3;
    return 1;
}
/* ---- the pool's server: a decode step's pooled slots on threads of their own ----------
 * A decode step's hybrid layer had the recording thread, once it had recorded the layer
 * after, spin for the layer's routes and then wake OpenMP's team for its few pooled slots (a
 * sleeping team's wake, three barriers): 83-89 us a slot of 1.44 MiB on an i5-13500's six
 * performance cores, the device waiting on it. The server's threads take a step's hybrid
 * layers as jobs the recording thread posts (q38cc_srv_post): each waits for the device's
 * word itself, takes the gate and up rows eight at a time, then (once every gate and up row
 * is in) the down rows eight at a time for every slot, and writes those rows' sums where the
 * device reads them; the thread that ends the last writes the host's word. They spin only
 * while a forward is in flight (q38cc_srv_open to q38cc_srv_close) and sleep between
 * forwards. Each slot's bits are q38cc_pool_pairs's: the same activations, the same eight-row
 * kernels, a row's slots added in rank order from zero (q38cc_dm_serve's sum).
 * A forward takes it with at most Q38CC_DM_ROWS rows when no layer can miss (every expert on
 * the card or in the pool: the RAM cache's path stays the recording thread's).
 * COLI_CUDA_CHAIN_SERVE_THREADS: its threads (q38cc_srv_threads; 0: the recording thread
 * serves as before). With 16 an i5-13500 took 64-68 us a slot, with 20 105. */
#include <pthread.h>
#define Q38CC_SRV_MAX 64                     /* threads at most */
#define Q38CC_SRV_RING 64                    /* a forward's jobs at most (its hybrid layers) */
#define Q38CC_SRV_SLOTS (Q38CC_DM_ROWS * 32)
#define Q38CC_SRV_GU 2                       /* gate/up chunks of eight rows a claim */
#define Q38CC_SRV_DN 4                       /* down chunks a claim */
typedef struct {
    int layer, n, tg, td; unsigned v;
    const int *ids; const float *w;          /* the layer's routes */
    const uint8_t *res;                      /* the layer's experts: 2 or more in the pool */
    const uint8_t *tdb;                      /* and those of them the device reads over the bus (dm_tdb), NULL none */
    int skip;
    int cgu; char pad_cgu[60];
    int gud; char pad_gud[60];
    int cdn; char pad_cdn[60];
    int dnd; char pad_dnd[60];
    long long t0; char pad_t0[56];           /* ns: the device's word first seen */
    int gone; char pad_gone[60];             /* gone: counted so */
    int xs[Q38CC_DM_ROWS];                   /* a row's activation: 0 not made, 1 being made, 2 made (3 failed) */
    int gs[Q38CC_SRV_SLOTS], hs[Q38CC_SRV_SLOTS];   /* a group's input rows and its SwiGLU rows, the same states */
} Q38CCJob;
typedef struct Q38CCSrv Q38CCSrv;
typedef const uint8_t *(*Q38CCWhere)(void *ctx, int k);
struct Q38CCSrv {
    int nt, H, I, K, E;
    pthread_t th[Q38CC_SRV_MAX]; int started;
    struct Q38CCSrvArg { Q38CCSrv *sv; int me; } arg[Q38CC_SRV_MAX];
    pthread_mutex_t mx; pthread_cond_t cv;
    int open, quit, abort_, err;
    unsigned posted; char pad_posted[60];    /* jobs posted */
    struct { unsigned v; char pad[60]; } seen[Q38CC_SRV_MAX];   /* each thread's next job */
    Q38CCJob job[Q38CC_SRV_RING];
    const volatile unsigned *dfl; volatile unsigned *hfl;   /* the device's word, the host's */
    const float *x; float *out;              /* the input rows, the rows the device reads */
    Q38CCWhere where; void *ctx;             /* an expert's place in the pool */
    size_t i4o[5];                           /* the int4 pool's record offsets (Q38CChain.i4_off), its jobs' tg Q38CC_I4_TYPE */
    float *gu, *hh;                          /* [SLOTS][2I], [SLOTS][I]: a slot's at its place in group order */
    gq_act ax[Q38CC_DM_ROWS];                /* a row's input */
    gq_act gx[Q38CC_SRV_SLOTS], ah[Q38CC_SRV_SLOTS];   /* a group's input rows, its SwiGLU rows */
    unsigned long long jobs, slots, groups, ns;   /* books (the last thread of a job) */
    unsigned long long skips;                /* jobs without a slot the device did not wait for */
};
static inline void q38cc_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
static long long q38cc_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
#define Q38CC_LD(p) __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define Q38CC_ST(p, v) __atomic_store_n(p, v, __ATOMIC_RELEASE)
#define Q38CC_ADD(p, v) __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL)
/* an activation made once a job, by the first thread to need it */
static int q38cc_srv_act(int *st, gq_act *a, const float *x, int I) {
    int z = 0;
    if (__atomic_compare_exchange_n(st, &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        const int bad = gq_act_set(a, x, 1, I) != 0;
        Q38CC_ST(st, bad ? 3 : 2);
        return !bad;
    }
    int s;
    while ((s = Q38CC_LD(st)) == 1) q38cc_relax();
    return s == 2;
}
static void q38cc_srv_fail(Q38CCSrv *sv, Q38CCJob *J, const char *why) {
    if (!__atomic_exchange_n(&sv->err, 1, __ATOMIC_ACQ_REL))
        fprintf(stderr, "[chain] qwen38: the pool's server: %s (layer %d)\n", why, J->layer);
    Q38CC_ST(&sv->abort_, 1);
    __sync_synchronize();
    *sv->hfl = J->v;   /* the device goes on; the forward is the CPU's again (q38cc_srv_close) */
    __sync_synchronize();
}
/* a group's input rows: its slots' rows' activations copied (each made once a job, q38cc_srv_act) */
static int q38cc_srv_gact(Q38CCSrv *sv, Q38CCJob *J, int q, const int *mem, int g, int K) {
    int z = 0;
    if (__atomic_compare_exchange_n(&J->gs[q], &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        gq_act *d = &sv->gx[q];
        int bad = 0;
        const int H = sv->H;
        d->S = g; d->I = H;
        for (int r = 0; r < g && !bad; r++) {
            const int s = mem[r] / K;
            if (!q38cc_srv_act(&J->xs[s], &sv->ax[s], sv->x + (size_t)s * H, H)) { bad = 1; break; }
            const gq_act *a = &sv->ax[s];
            memcpy(d->q + (int64_t)r * H, a->q, (size_t)H);
            memcpy(d->d + (int64_t)r * (H / 32), a->d, (size_t)(H / 32) * sizeof(float));
            memcpy(d->s + (int64_t)r * (H / 16), a->s, (size_t)(H / 16) * sizeof(int32_t));
            memcpy(d->l4 + (int64_t)r * (H / 4), a->l4, (size_t)(H / 4) * sizeof(int32_t));
        }
        Q38CC_ST(&J->gs[q], bad ? 3 : 2);
        return !bad;
    }
    int st;
    while ((st = Q38CC_LD(&J->gs[q])) == 1) q38cc_relax();
    return st == 2;
}
/* q38cc_srv_job's work for the int4 pool's places (tg Q38CC_I4_TYPE): the same claims, groups and sums, each
 * row of a group's matrices against the group's input rows in f32 (xf_dot_f32_rows: up to four rows a
 * block, each row's bits xf_dot_f32's), no activation to make */
static void q38cc_srv_i4(Q38CCSrv *sv, Q38CCJob *J, const uint8_t *const *gp, const int *g0, const int *gn, const int *mem,
                         const int *pa, const int *at, int np, int ng) {
    const int H = sv->H, I = sv->I, K = sv->K, n = J->n;
    const size_t *off = sv->i4o, rh = (size_t)H / 2, ri = (size_t)I / 2, nh = (size_t)H / 64, ni = (size_t)I / 64;
    const int cgu = (2 * I + 7) / 8, ngu = ng * cgu, cdn = (H + 7) / 8;
    /* gate and up, eight rows a chunk of a group */
    for (;;) {
        int c = Q38CC_ADD(&J->cgu, Q38CC_SRV_GU), c1 = c + Q38CC_SRV_GU < ngu ? c + Q38CC_SRV_GU : ngu, c0 = c;
        if (c >= ngu) break;
        for (; c < c1; c++) {
            const int q = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            const float *xs[GQ_FUSED_ROWS];
            for (int r = 0; r < gn[q]; r++) xs[r] = sv->x + (size_t)(mem[g0[q] + r] / K) * H;
            float *y = sv->gu + (size_t)g0[q] * 2 * I;
            for (int o = o0; o < o1; o++) {
                const int up = o >= I, r = up ? o - I : o;
                xf_dot_f32_rows(y + o, 2 * I, gp[q] + (up ? off[0] : 0) + (size_t)r * rh,
                                (const float *)(gp[q] + off[up ? 3 : 2]) + (size_t)r * nh, xs, H, gn[q]);
            }
        }
        Q38CC_ADD(&J->gud, c1 - c0);
    }
    while (Q38CC_LD(&J->gud) < ngu) { q38cc_relax(); if (Q38CC_LD(&sv->abort_)) return; }
    /* each group's SwiGLU rows, by whoever comes first */
    for (int q = 0; q < ng; q++) {
        int st = 0;
        if (!__atomic_compare_exchange_n(&J->hs[q], &st, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        for (int r = g0[q]; r < g0[q + 1]; r++) {
            const float *gg = sv->gu + (size_t)r * 2 * I, *uu = gg + I; float *h = sv->hh + (size_t)r * I;
            for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
        }
        Q38CC_ST(&J->hs[q], 2);
    }
    for (int q = 0; q < ng; q++) while (Q38CC_LD(&J->hs[q]) == 1) q38cc_relax();
    /* down, eight rows a chunk for every group, and those rows' sums: a row's slots in rank order from zero */
    float dl[Q38CC_SRV_SLOTS * 8];
    for (;;) {
        int c = Q38CC_ADD(&J->cdn, Q38CC_SRV_DN), c1 = c + Q38CC_SRV_DN < cdn ? c + Q38CC_SRV_DN : cdn, c0 = c;
        if (c >= cdn) break;
        for (; c < c1; c++) {
            const int o0 = c * 8, o1 = o0 + 8 < H ? o0 + 8 : H, w8 = o1 - o0;
            for (int q = 0; q < ng; q++) {
                const float *hs[GQ_FUSED_ROWS];
                for (int r = 0; r < gn[q]; r++) hs[r] = sv->hh + (size_t)(g0[q] + r) * I;
                for (int o = o0; o < o1; o++)
                    xf_dot_f32_rows(dl + g0[q] * 8 + (o - o0), 8, gp[q] + off[1] + (size_t)o * ri,
                                    (const float *)(gp[q] + off[4]) + (size_t)o * ni, hs, I, gn[q]);
            }
            float ys[Q38CC_DM_ROWS][8];
            memset(ys, 0, sizeof ys);
            for (int p = 0; p < np; p++) {
                const float wv = J->w[pa[p]]; float *y = ys[pa[p] / K]; const float *o = dl + at[p] * 8;
                for (int d = 0; d < w8; d++) y[d] += wv * o[d];
            }
            for (int s = 0; s < n; s++) memcpy(sv->out + (size_t)s * H + o0, ys[s], (size_t)w8 * sizeof(float));
        }
        __sync_synchronize();   /* the rows (write-combined memory) out before they count */
        if (Q38CC_ADD(&J->dnd, c1 - c0) + (c1 - c0) == cdn) {   /* the last: the host's word */
            if (!cc_host_word_skip(J->v, "qwen38")) *sv->hfl = J->v;
            __sync_synchronize();
            Q38CC_ADD(&sv->jobs, 1ULL);
            if (np) {
                Q38CC_ADD(&sv->slots, (unsigned long long)np);
                Q38CC_ADD(&sv->groups, (unsigned long long)ng);
                Q38CC_ADD(&sv->ns, (unsigned long long)(q38cc_ns() - Q38CC_LD(&J->t0)));
            }
        }
    }
}
static void q38cc_srv_job(Q38CCSrv *sv, Q38CCJob *J) {
    const int H = sv->H, I = sv->I, K = sv->K, E = sv->E, n = J->n, tg = J->tg, td = J->td;
    if (Q38CC_LD(&sv->abort_)) return;
    long long tw = 0;
    for (unsigned long spin = 0; *sv->dfl < J->v; spin++) {
        q38cc_relax();
        if ((spin & 0xFFFu) == 0) {
            if (Q38CC_LD(&sv->abort_)) return;
            long long t = q38cc_ns();
            if (!tw) tw = t;
            else if (t - tw > 60000000000LL) { q38cc_srv_fail(sv, J, "the device did not reach the routes in 60 s"); return; }
        }
    }
    long long z = 0, t0 = q38cc_ns();
    __atomic_compare_exchange_n(&J->t0, &z, t0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    /* the pooled slots in rank order, and their groups (every thread the same): a verify's slots
     * of one expert, up to GQ_FUSED_ROWS of them in rank order, go through its matrices together
     * (gq_rows_f8 on up to that many rows gives each the bits of its row alone); a decode step's
     * slot is a group of its own */
    int pa[Q38CC_SRV_SLOTS], np = 0, ge[Q38CC_SRV_SLOTS], gn[Q38CC_SRV_SLOTS], g0[Q38CC_SRV_SLOTS + 1], at[Q38CC_SRV_SLOTS], ng = 0;
    const uint8_t *gp[Q38CC_SRV_SLOTS];
    int mem[Q38CC_SRV_SLOTS];   /* the groups' slots, group after group */
    for (int a = 0; a < n * K; a++) {
        const int e = J->ids[a];
        if (e < 0 || e >= E || J->res[e] < 2 || (J->tdb && J->tdb[e])) continue;   /* tdb: the bus's share, the device's */
        int q = -1;
        for (int t = 0; t < ng && n > 1; t++) if (ge[t] == e && gn[t] < GQ_FUSED_ROWS) { q = t; break; }
        if (q < 0) {
            if (!(gp[ng] = sv->where(sv->ctx, J->layer * E + e))) { q38cc_srv_fail(sv, J, "an expert without a place in the pool"); return; }
            q = ng++; ge[q] = e; gn[q] = 0;
        }
        at[np] = q * 8 + gn[q]++;   /* group and place in it, resolved to a slot's row below */
        pa[np++] = a;
    }
    g0[0] = 0;
    for (int q = 0; q < ng; q++) g0[q + 1] = g0[q] + gn[q];
    for (int p = 0; p < np; p++) { const int q = at[p] / 8, r = at[p] % 8; at[p] = g0[q] + r; mem[at[p]] = pa[p]; }
    if (!np && J->skip) {   /* the device went on without the host's word: nothing to write (a later job's rows may be there) */
        if (!__atomic_exchange_n(&J->gone, 1, __ATOMIC_ACQ_REL)) Q38CC_ADD(&sv->skips, 1ULL);
        return;
    }
    if (tg == Q38CC_I4_TYPE) { q38cc_srv_i4(sv, J, gp, g0, gn, mem, pa, at, np, ng); return; }
    const int64_t rg = gq_row_bytes(tg, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38CC_PAD(rg * I);
    const int cgu = (2 * I + 7) / 8, ngu = ng * cgu, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H), f8d = gq_f8_ok(td, I);
    /* gate and up, eight rows a chunk of a group */
    for (;;) {
        int c = Q38CC_ADD(&J->cgu, Q38CC_SRV_GU), c1 = c + Q38CC_SRV_GU < ngu ? c + Q38CC_SRV_GU : ngu, c0 = c;
        if (c >= ngu) break;
        for (; c < c1; c++) {
            const int q = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            if (!q38cc_srv_gact(sv, J, q, mem + g0[q], gn[q], K)) { q38cc_srv_fail(sv, J, "no memory for an activation"); return; }
            float *y = sv->gu + (size_t)g0[q] * 2 * I;
            if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                const uint8_t *m = o0 < I ? gp[q] : gp[q] + pg; const int oo = o0 < I ? o0 : o0 - I;
                gq_rows_f8(y + o0, 2 * I, &sv->gx[q], m + (int64_t)oo * rg, rg, tg, H, 8);
                continue;
            }
            for (int o = o0; o < o1; o++) {
                const uint8_t *m = o < I ? gp[q] : gp[q] + pg; const int oo = o < I ? o : o - I;
                gq_row_all(y + o, 2 * I, &sv->gx[q], m + (int64_t)oo * rg, tg, H);
            }
        }
        Q38CC_ADD(&J->gud, c1 - c0);
    }
    while (Q38CC_LD(&J->gud) < ngu) { q38cc_relax(); if (Q38CC_LD(&sv->abort_)) return; }
    /* each group's SwiGLU rows and their activation, by whoever comes first */
    for (int q = 0; q < ng; q++) {
        int st = 0;
        if (!__atomic_compare_exchange_n(&J->hs[q], &st, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        for (int r = g0[q]; r < g0[q + 1]; r++) {
            const float *gg = sv->gu + (size_t)r * 2 * I, *uu = gg + I; float *h = sv->hh + (size_t)r * I;
            for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
        }
        Q38CC_ST(&J->hs[q], gq_act_set(&sv->ah[q], sv->hh + (size_t)g0[q] * I, gn[q], I) ? 3 : 2);
    }
    for (int q = 0; q < ng; q++) {
        int st;
        while ((st = Q38CC_LD(&J->hs[q])) == 1) q38cc_relax();
        if (st != 2) { q38cc_srv_fail(sv, J, "no memory for an activation"); return; }
    }
    /* down, eight rows a chunk for every group, and those rows' sums: a row's slots in rank order from zero */
    float dl[Q38CC_SRV_SLOTS * 8];
    for (;;) {
        int c = Q38CC_ADD(&J->cdn, Q38CC_SRV_DN), c1 = c + Q38CC_SRV_DN < cdn ? c + Q38CC_SRV_DN : cdn, c0 = c;
        if (c >= cdn) break;
        for (; c < c1; c++) {
            const int o0 = c * 8, o1 = o0 + 8 < H ? o0 + 8 : H, w8 = o1 - o0;
            for (int q = 0; q < ng; q++) {
                const uint8_t *m = gp[q] + 2 * pg;
                if (w8 == 8 && f8d) { gq_rows_f8(dl + g0[q] * 8, 8, &sv->ah[q], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
                for (int o = o0; o < o1; o++) gq_row_all(dl + g0[q] * 8 + (o - o0), 8, &sv->ah[q], m + (int64_t)o * rd, td, I);
            }
            float ys[Q38CC_DM_ROWS][8];
            memset(ys, 0, sizeof ys);
            for (int p = 0; p < np; p++) {
                const float wv = J->w[pa[p]]; float *y = ys[pa[p] / K]; const float *o = dl + at[p] * 8;
                for (int d = 0; d < w8; d++) y[d] += wv * o[d];
            }
            for (int s = 0; s < n; s++) memcpy(sv->out + (size_t)s * H + o0, ys[s], (size_t)w8 * sizeof(float));
        }
        __sync_synchronize();   /* the rows (write-combined memory) out before they count */
        if (Q38CC_ADD(&J->dnd, c1 - c0) + (c1 - c0) == cdn) {   /* the last: the host's word */
            if (!cc_host_word_skip(J->v, "qwen38")) *sv->hfl = J->v;
            __sync_synchronize();
            Q38CC_ADD(&sv->jobs, 1ULL);
            if (np) {
                Q38CC_ADD(&sv->slots, (unsigned long long)np);
                Q38CC_ADD(&sv->groups, (unsigned long long)ng);
                Q38CC_ADD(&sv->ns, (unsigned long long)(q38cc_ns() - Q38CC_LD(&J->t0)));
            }
        }
    }
}
static void *q38cc_srv_main(void *p) {
    struct Q38CCSrvArg *a = (struct Q38CCSrvArg *)p; Q38CCSrv *sv = a->sv;
    unsigned next = 0;   /* from the first job: a thread may start after it was posted */
    for (;;) {
        if (next < Q38CC_LD(&sv->posted)) {
            q38cc_srv_job(sv, &sv->job[next % Q38CC_SRV_RING]);
            Q38CC_ST(&sv->seen[a->me].v, ++next);
            continue;
        }
        if (Q38CC_LD(&sv->quit)) break;
        if (Q38CC_LD(&sv->open)) { q38cc_relax(); continue; }
        pthread_mutex_lock(&sv->mx);
        while (!sv->open && !sv->quit && next >= Q38CC_LD(&sv->posted)) pthread_cond_wait(&sv->cv, &sv->mx);
        pthread_mutex_unlock(&sv->mx);
    }
    return NULL;
}
/* nt threads for experts of H by I, K slots a row, E a layer; NULL where it cannot */
static void q38cc_srv_stop(Q38CCSrv *sv);
static void q38cc_srv_free(Q38CCSrv *sv) {
    for (int s = 0; s < Q38CC_DM_ROWS; s++) gq_act_free(&sv->ax[s]);
    for (int p = 0; p < Q38CC_SRV_SLOTS; p++) { gq_act_free(&sv->gx[p]); gq_act_free(&sv->ah[p]); }
    free(sv->gu); free(sv->hh); free(sv);
}
static Q38CCSrv *q38cc_srv_start(int nt, int H, int I, int K, int E, Q38CCWhere where, void *ctx) {
    if (nt <= 0 || K > 32) return NULL;
    if (nt > Q38CC_SRV_MAX) nt = Q38CC_SRV_MAX;
    Q38CCSrv *sv = (Q38CCSrv *)calloc(1, sizeof *sv);
    if (!sv) return NULL;
    sv->nt = nt; sv->H = H; sv->I = I; sv->K = K; sv->E = E; sv->where = where; sv->ctx = ctx;
    sv->gu = (float *)malloc((size_t)Q38CC_SRV_SLOTS * 2 * I * sizeof(float));
    sv->hh = (float *)malloc((size_t)Q38CC_SRV_SLOTS * I * sizeof(float));
    int ok = sv->gu && sv->hh;
    /* the activations' room before the forwards (no allocation while the device waits) */
    float *zx = ok ? (float *)calloc((size_t)GQ_FUSED_ROWS * (H > I ? H : I), sizeof(float)) : NULL;
    ok = ok && zx;
    for (int s = 0; s < Q38CC_DM_ROWS && ok; s++) ok = gq_act_set(&sv->ax[s], zx, 1, H) == 0;
    for (int p = 0; p < Q38CC_SRV_SLOTS && ok; p++)
        ok = gq_act_set(&sv->gx[p], zx, GQ_FUSED_ROWS, H) == 0 && gq_act_set(&sv->ah[p], zx, GQ_FUSED_ROWS, I) == 0;
    free(zx);
    if (ok) { pthread_mutex_init(&sv->mx, NULL); pthread_cond_init(&sv->cv, NULL); }
    for (int t = 0; t < nt && ok; t++) {
        sv->arg[t] = (struct Q38CCSrvArg){sv, t};
        if (pthread_create(&sv->th[t], NULL, q38cc_srv_main, &sv->arg[t]) != 0) break;
        sv->started++;
    }
    if (!ok || sv->started < nt) {
        if (ok) q38cc_srv_stop(sv);
        else q38cc_srv_free(sv);
        return NULL;
    }
    return sv;
}
static void q38cc_srv_stop(Q38CCSrv *sv) {
    if (!sv) return;
    pthread_mutex_lock(&sv->mx); Q38CC_ST(&sv->quit, 1); pthread_cond_broadcast(&sv->cv); pthread_mutex_unlock(&sv->mx);
    for (int t = 0; t < sv->started; t++) pthread_join(sv->th[t], NULL);
    pthread_mutex_destroy(&sv->mx); pthread_cond_destroy(&sv->cv);
    q38cc_srv_free(sv);
}
/* a forward's jobs read these (the same buffers every layer) */
static void q38cc_srv_open(Q38CCSrv *sv, const volatile unsigned *dfl, volatile unsigned *hfl, const float *x, float *out) {
    sv->dfl = dfl; sv->hfl = hfl; sv->x = x; sv->out = out;
    Q38CC_ST(&sv->abort_, 0); Q38CC_ST(&sv->err, 0);
    pthread_mutex_lock(&sv->mx); Q38CC_ST(&sv->open, 1); pthread_cond_broadcast(&sv->cv); pthread_mutex_unlock(&sv->mx);
}
/* layer's pooled slots of a step of n rows, once the device's word reaches v (res: the layer's
 * experts, 2 or more where the pool holds them) */
static void q38cc_srv_post(Q38CCSrv *sv, int layer, int n, unsigned v, int tg, int td, const int *ids, const float *w,
                           const uint8_t *res, const uint8_t *tdb, int skip) {
    unsigned k = sv->posted;
    Q38CCJob *J = &sv->job[k % Q38CC_SRV_RING];
    J->layer = layer; J->n = n; J->v = v; J->tg = tg; J->td = td; J->ids = ids; J->w = w; J->res = res; J->tdb = tdb; J->skip = skip;
    J->cgu = 0; J->gud = 0; J->cdn = 0; J->dnd = 0; J->t0 = 0; J->gone = 0;
    const int max_s = n * sv->K < Q38CC_SRV_SLOTS ? n * sv->K : Q38CC_SRV_SLOTS;
    memset(J->xs, 0, (size_t)n * sizeof(int));
    if (max_s > 0) { memset(J->gs, 0, (size_t)max_s * sizeof(int)); memset(J->hs, 0, (size_t)max_s * sizeof(int)); }
    Q38CC_ST(&sv->posted, k + 1);
}
/* the forward's end: every thread past every job (ok 0: they skip what is left and the host's
 * word goes to vmax, the highest the frame waits for, so a device still running waits for
 * nothing); 0 when a job failed */
static int q38cc_srv_close(Q38CCSrv *sv, int ok, unsigned vmax) {
    const unsigned k = Q38CC_LD(&sv->posted);
    if (!ok) { Q38CC_ST(&sv->abort_, 1); __sync_synchronize(); *sv->hfl = vmax; __sync_synchronize(); }
    long long t0 = q38cc_ns();
    for (int t = 0; t < sv->started; t++)
        for (unsigned long spin = 0; Q38CC_LD(&sv->seen[t].v) < k; spin++) {
            q38cc_relax();
            if ((spin & 0xFFFu) == 0 && q38cc_ns() - t0 > 60000000000LL) {
                fprintf(stderr, "[chain] qwen38: the pool's server: a thread did not end its jobs in 60 s\n");
                Q38CC_ST(&sv->err, 1);
                break;
            }
        }
    Q38CC_ST(&sv->open, 0);
    return !Q38CC_LD(&sv->err);
}
/* ---- the host-share thread: a decode step's hybrid layers' host shares off the recording thread ----
 * A decode step's hybrid layer has the device wait (cc_wait_host) for the host's word, which the host
 * writes once it has computed the slots the card lacks (q38cc_dm_serve). The recording thread served
 * that share only once it had recorded the layer after, so every CUDA runtime call of that layer
 * stood between the device's wait and the word. A call that waits for the stream parked in that wait
 * (a launch past the driver's queue, a synchronization, a free, or a driver call that waits for the
 * context's lock while another program uses the card under WDDM) then waited for a device that
 * waited for it: at COLI_CUDA_HOST_WAIT_S (30 s) the device went on without the host's rows, the
 * chain was lost on a card that was fine and the CPU computed from there. Now q38cc_dm_route hands
 * each share, in order, to one thread of its own right after the layer's signal, before any later
 * call of the recording (the pool's server takes its jobs at the same point); nothing of a decode
 * step is served on the recording thread while it is on. The share's work is the same function;
 * it makes no chain op but reading its buffers, the recording thread makes no expert call while a
 * job runs, and the tier's notes take the tier's own lock. The recording thread joins the thread
 * before the frame's results (q38cc_hs_join), and a lost frame gives the jobs up and lets the device
 * go (q38cc_hs_lost). The thread starts with the first share handed to it: a model whose experts are
 * all on the card never starts it. COLI_CUDA_CHAIN_HOST_THREAD=0: the recording thread serves each
 * share once it has recorded the layer after, as before. */
typedef struct {
    Q38CChain *ch[Q38CC_SRV_RING]; Model *m[Q38CC_SRV_RING];
    int li[Q38CC_SRV_RING], ln[Q38CC_SRV_RING]; unsigned lv[Q38CC_SRV_RING];
    unsigned posted, done; int err, sleeping;
    pthread_mutex_t mx; pthread_cond_t cv; pthread_t th;
} Q38CCHs;
static Q38CCHs g_q38cc_hs;
static int g_q38cc_hs_state;   /* 0 not read, 2 on but not started (no share yet), 1 running, -1 off */
static void *q38cc_hs_main(void *arg) {
    Q38CCHs *h = (Q38CCHs *)arg;
    for (;;) {
        const unsigned d = Q38CC_LD(&h->done);
        for (unsigned long spin = 0; Q38CC_LD(&h->posted) == d; spin++) {
            if (spin < (1u << 18)) { q38cc_relax(); continue; }   /* a decode step's next layer comes within microseconds */
            pthread_mutex_lock(&h->mx);
            Q38CC_ST(&h->sleeping, 1);
            __sync_synchronize();
            while (Q38CC_LD(&h->posted) == d) pthread_cond_wait(&h->cv, &h->mx);
            Q38CC_ST(&h->sleeping, 0);
            pthread_mutex_unlock(&h->mx);
            break;
        }
        const unsigned k = d % Q38CC_SRV_RING;
        Q38CChain *ch = h->ch[k];
        const int ok = !Q38CC_LD(&h->err) && !Q38CC_LD(&g_q38cc_hs_abort) && q38cc_dm_serve(ch, h->m[k], h->li[k], h->ln[k], h->lv[k]);
        if (!ok) {   /* the device is not left waiting for this word: the chain is lost at the join */
            Q38CC_ST(&h->err, 1);
            __sync_synchronize(); ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = h->lv[k]; __sync_synchronize();
        }
        Q38CC_ST(&h->done, d + 1);
    }
    return NULL;
}
static int q38cc_serve_lag(void) {
    static int lag = -1;
    if (lag < 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_SERVE_LAG");
#ifdef _WIN32
        lag = e && *e ? atoi(e) != 0 : 0;
#else
        lag = e && *e ? atoi(e) != 0 : 1;
#endif
    }
    return lag;
}
/* a step of n rows hands its shares to the thread (COLI_CUDA_CHAIN_HOST_THREAD read once) */
static int q38cc_hs_on(Q38CChain *ch, int n) {
    (void)n;
    if (!ch->dm_on) return 0;
    if (g_q38cc_hs_state == 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_HOST_THREAD");
        g_q38cc_hs_state = e && *e == '0' ? -1 : 2;
    }
    return g_q38cc_hs_state > 0;
}
/* the thread, started for the first share handed to it: none where every expert is on the card.
 * 0: it did not start, the recording thread serves */
static int q38cc_hs_up(void) {
    if (g_q38cc_hs_state == 2) {
        g_q38cc_hs_state = -1;
        pthread_mutex_init(&g_q38cc_hs.mx, NULL); pthread_cond_init(&g_q38cc_hs.cv, NULL);
        if (!pthread_create(&g_q38cc_hs.th, NULL, q38cc_hs_main, &g_q38cc_hs)) { pthread_detach(g_q38cc_hs.th); g_q38cc_hs_state = 1; }
        fprintf(stderr, "[chain] qwen38: a hybrid step's host shares on %s (" COLI_GPU_SW "_CHAIN_HOST_THREAD=0: the recording thread's)\n",
                g_q38cc_hs_state == 1 ? "a thread of their own" : "the recording thread (its thread did not start)");
    }
    return g_q38cc_hs_state == 1;
}
/* 0: not taken (the thread did not start), the caller serves */
static int q38cc_hs_post(Q38CChain *ch, Model *m, int i, int n, unsigned v) {
    if (!q38cc_hs_up()) return 0;
    Q38CCHs *h = &g_q38cc_hs;
    const unsigned p = h->posted;
    while (p - Q38CC_LD(&h->done) >= Q38CC_SRV_RING) q38cc_relax();   /* a forward posts at most its layers */
    const unsigned k = p % Q38CC_SRV_RING;
    h->ch[k] = ch; h->m[k] = m; h->li[k] = i; h->ln[k] = n; h->lv[k] = v;
    Q38CC_ST(&h->posted, p + 1);
    __sync_synchronize();
    if (Q38CC_LD(&h->sleeping)) {
        pthread_mutex_lock(&h->mx);
        pthread_cond_signal(&h->cv);
        pthread_mutex_unlock(&h->mx);
    }
    return 1;
}
/* every posted share done; fail: give the rest up (their words written, the device let go). 0: a
 * share failed, the chain is lost */
static int q38cc_hs_join(int fail) {
    Q38CCHs *h = &g_q38cc_hs;
    if (g_q38cc_hs_state != 1) return 1;
    if (fail) Q38CC_ST(&g_q38cc_hs_abort, 1);
    const unsigned p = Q38CC_LD(&h->posted);
    const long long t0 = q38cc_ns();
    for (unsigned long spin = 0; Q38CC_LD(&h->done) != p; spin++) {
        q38cc_relax();
        if ((spin & 0xFFFFu) == 0 && q38cc_ns() - t0 > 90000000000LL) {
            fprintf(stderr, "[chain] qwen38: the host-share thread did not end its jobs in 90 s\n");
            Q38CC_ST(&g_q38cc_hs_abort, 1);
            return 0;   /* the thread keeps its jobs: the chain is lost and this thread posts no more */
        }
    }
    const int ok = !Q38CC_LD(&h->err);
    Q38CC_ST(&h->err, 0); Q38CC_ST(&g_q38cc_hs_abort, 0);
    return ok;
}
/* a lost frame (q38cc_forward's lost path, before its cc_finish): jobs still out given up, and the
 * device let go past every word the frame recorded */
static void q38cc_hs_lost(Q38CChain *ch) {
    if (g_q38cc_hs_state == 1 && Q38CC_LD(&g_q38cc_hs.done) != Q38CC_LD(&g_q38cc_hs.posted)) {
        (void)q38cc_hs_join(1);
        __sync_synchronize(); ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = ch->dm_seq; __sync_synchronize();
    }
}
/* a framed layer i of a step of n rows (q38cc_forward): q38cc_dm_layer, its share handed over at the
 * signal where sv or hs take it (*hs_used: the thread has one); else the hybrid layer before's share
 * (*pend_i, *pend_v) served now, this layer recorded, and this layer's left for the next */
static int q38cc_frame_begin(Q38CChain *ch);
static int q38cc_dm_step(Q38CChain *ch, Model *m, Layer *l, int i, int n, Q38CCSrv *sv, int hs, int *pend_i, unsigned *pend_v,
                         int *hs_used) {
    unsigned v = 0; int posted = 0;
    int ok = q38cc_dm_layer(ch, m, l, i, n, &v, sv, hs, &posted);
    if (posted == 2) *hs_used = 1;
    if (ok && *pend_v) ok = q38cc_dm_serve(ch, m, *pend_i, n, *pend_v);
    if (ok && v && !hs && !q38cc_serve_lag()) {
        ok = cc_submit(0) && q38cc_dm_serve(ch, m, i, n, v) && q38cc_frame_begin(ch);
        v = 0;
    }
    *pend_i = i; *pend_v = v;
    return ok;
}
/* the chain's side of the server: an expert's place in the pool, the forwards that take it, the books */
static const uint8_t *q38cc_srv_where(void *ctx, int k) {
    Q38CChain *ch = (Q38CChain *)ctx;
    if (ch->hd_base && k >= ch->hd_k0) return ch->hd_base + (size_t)(k - ch->hd_k0) * ch->hd_stride;   /* the MTP head's */
    return (const uint8_t *)q38cc_pool_host(ch, k);
}
/* COLI_CUDA_CHAIN_SERVE_THREADS, else the logical CPUs (no more than a container's CPU quota
 * lets run, coli_cpu_budget) less four (the recording thread, the
 * driver's, the system's), at most 16, none below two: on an i5-13500 (20 logical CPUs) a decode
 * after a 452-token prompt took 49.7-50.2 tok/s on the recording thread, 52.4-52.7 with 12
 * threads, 52.3-52.9 with 16 and 46.1-46.9 with 20 */
static int q38cc_srv_threads(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_SERVE_THREADS");
    if (e && *e) return atoi(e) > 0 ? atoi(e) : 0;
#ifdef _OPENMP
    const int n = coli_cpu_budget() - 4;
    return n < 2 ? 0 : n > 16 ? 16 : n;
#else
    return 0;
#endif
}
static void q38cc_srv_up(Q38CChain *ch, Model *m) {
    const int nt = q38cc_srv_threads();
    if (nt <= 0) return;
    if (!(ch->srv = q38cc_srv_start(nt, m->c.hidden, m->c.inter, m->c.topk, m->c.experts, q38cc_srv_where, ch))) {
        fprintf(stderr, "[chain] qwen38: the pool's server did not start; the recording thread serves a decode step's pooled experts\n");
        return;
    }
    if (ch->i4_pool) memcpy(ch->srv->i4o, ch->i4_off, sizeof ch->srv->i4o);   /* before any job: a post is a release */
    fprintf(stderr, "[chain] qwen38: the pool's server: %d threads for a decode step's pooled experts (" COLI_GPU_SW "_CHAIN_SERVE_THREADS=0: "
                    "the recording thread's)\n", ch->srv->started);
}
/* One pass of a block's Q2_0 search: v = s x, its code q = round(v id) within -1..2, the sums of v q and
 * q q (eight lanes, integer rounding and clamps: the loop vectorizes) */
static void q38cc_q2_0_pass(const float *x, float s, float id, float *sxq, float *sqq) {
    float a[8] = {0}, c8[8] = {0};
    for (int j = 0; j < 64; j += 8)
        for (int l = 0; l < 8; l++) {
            const float v = s * x[j + l];
            int q = (int)(v * id + 8.5f) - 8; q = q < -1 ? -1 : q; q = q > 2 ? 2 : q;
            a[l] += v * (float)q; c8[l] += (float)(q * q);
        }
    *sxq = *sqq = 0.f;
    for (int l = 0; l < 8; l++) { *sxq += a[l]; *sqq += c8[l]; }
}
/* 64 weights as a Q2_0 block (ggml_quants.h's gq_blk_q2_0: an f16 scale d, then a 2-bit code c a
 * weight, weight 4k + r in bits 2r of byte k, its value (c - 1) d). The grid {-1, 0, 1, 2} is not
 * symmetric, so both signs of d are tried, each from two starts (the wider side's end on its code,
 * 0.6 of it), every start refitted by least squares twice; the least squared error wins, and the
 * codes are taken again for the f16 scale. */
static void q38cc_q2_0_block(const float *x, uint8_t *b) {
    float mx = x[0], mn = x[0];
    for (int j = 1; j < 64; j++) { mx = x[j] > mx ? x[j] : mx; mn = x[j] < mn ? x[j] : mn; }
    float best = INFINITY, bd = 0.f;
    for (int s = -1; s <= 1; s += 2) {
        const float hi = s > 0 ? mx : -mn, lo = s > 0 ? -mn : mx, big = hi / 2 > lo ? hi / 2 : lo, st[2] = {big, 0.6f * big};
        for (int k = 0; k < 2; k++) {
            float d = st[k];
            for (int it = 0; it < 3 && d > 0.f; it++) {
                float sxq, sqq;
                q38cc_q2_0_pass(x, (float)s, 1.f / d, &sxq, &sqq);
                const float e = d * d * sqq - 2.f * d * sxq;   /* the squared error less the block's sum of squares */
                if (e < best) { best = e; bd = s * d; }
                if (sqq <= 0.f || sxq <= 0.f) break;
                d = sxq / sqq;
            }
        }
    }
    const uint16_t h = kv16_from(bd);
    const float d = kv16_to(h), id = d != 0.f ? 1.f / d : 0.f;
    uint8_t c[64];
    for (int j = 0; j < 64; j++) { int q = (int)(x[j] * id + 8.5f) - 8; q = q < -1 ? -1 : q; q = q > 2 ? 2 : q; c[j] = (uint8_t)(q + 1); }
    b[0] = (uint8_t)(h & 0xff); b[1] = (uint8_t)(h >> 8);
    for (int k = 0; k < 16; k++) b[2 + k] = (uint8_t)(c[4 * k] | c[4 * k + 1] << 2 | c[4 * k + 2] << 4 | c[4 * k + 3] << 6);
}
/* The MTP head's routed experts on the card in Q2_0 (q38cc_head_card_on): read from the head's
 * file a few at a time, each row's blocks quantized, copied up; the table points at them. A draft
 * routes, computes them and sums them on the card (q38cc_mtp_rows). 0: they stay where they were
 * (the pool's server, q38cc_head_pool), the card had no room or no copy. */
/* a snapshot head expert's row o as floats: FP8 with its 128 x 128 block's scale, BF16 or F32; 0 another kind */
static int q38cc_head_row(const Q38Weight *w, int o, float *f) {
    const int cols = w->cols;
    if (w->kind == Q38_WEIGHT_F32) { memcpy(f, (const float *)w->data + (int64_t)o * cols, (size_t)cols * sizeof(float)); return 1; }
    if (w->kind == Q38_WEIGHT_BF16) {
        const uint16_t *r = (const uint16_t *)w->data + (int64_t)o * cols;
        for (int j = 0; j < cols; j++) f[j] = bf16_to_f32(r[j]);
        return 1;
    }
    if (w->kind == Q38_WEIGHT_FP8 && w->scales) {
        const uint8_t *r = (const uint8_t *)w->data + (int64_t)o * cols;
        const float *sc = w->scales + (int64_t)(o / 128) * fp8_nblk(cols);
        for (int j = 0; j < cols; j++) f[j] = e4m3_decode(r[j]) * sc[j / 128];
        return 1;
    }
    return 0;
}
static int q38cc_head_card(Q38CChain *ch, Model *m) {
    if (!q38cc_head_card_on(m) || !ch->mtp_on || !ch->dm_on || !cc_fetch_ready() || ch->hd_tab) return 0;
    Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk, H = c->hidden, I = c->inter;
    const gguf_tensor *t[3] = {NULL, NULL, NULL};
    if (g_q38_gguf) q38_gg_expert_tensors(m, L, t);
    const int64_t eb[3] = {t[0] ? gq_row_bytes(t[0]->type, H) * I : 0, t[1] ? gq_row_bytes(t[1]->type, H) * I : 0,
                           t[2] ? gq_row_bytes(t[2]->type, I) * H : 0};
    const char *from = t[0] ? gq_type_name(t[0]->type) : "the snapshot";
    const int nat = q38cc_head_native(m, NULL);   /* the file's blocks as they are */
    const int64_t qg = gq_row_bytes(nat ? t[0]->type : GQ_Q2_0, H), qd = gq_row_bytes(nat ? t[2]->type : GQ_Q2_0, I);
    const size_t pg = Q38CC_PAD(qg * I), stride = q38cc_head_card_stride(m), r = (size_t)Q38CC_DM_ROWS;
    ch->hd_fmt = 100 + (nat ? t[0]->type : GQ_Q2_0); ch->hd_fmt_d = 100 + (nat ? t[2]->type : GQ_Q2_0);
    const double t0 = now_s();
    if (!cc_reserve(&ch->hd_dev, (size_t)E * stride, CC_DEV) || !cc_reserve(&ch->hd_tab, (size_t)E * sizeof(CcExpert), CC_DEV) ||
        !cc_reserve(&ch->hd_ids, r * K * 4, CC_DEV) || !cc_reserve(&ch->hd_w, r * K * 4, CC_DEV)) {
        cc_free(ch->hd_dev); cc_free(ch->hd_tab); ch->hd_dev = ch->hd_tab = NULL;
        fprintf(stderr, "[chain] qwen38: no room on the card for the MTP head's experts in %s (%.2f GiB); they stay in RAM\n",
                gq_type_name(ch->hd_fmt - 100), (double)E * stride / 1073741824.0);
        return 0;
    }
    const char *base = (const char *)cc_dev_addr(ch->hd_dev);
    enum { B = 32 };   /* experts a copy */
    uint8_t *hb = base ? (uint8_t *)malloc((size_t)B * stride) : NULL;
    CcExpert *tab = hb ? (CcExpert *)calloc((size_t)E, sizeof *tab) : NULL;
    int ok = tab != NULL;
    const int nthr = coli_cpu_budget();   /* the CPUs, no more than a container's quota lets run (#2914) */
    (void)nthr;   /* a build without OpenMP ignores the pragma */
    for (int e0 = 0; e0 < E && ok; e0 += B) {
        const int ne = E - e0 < B ? E - e0 : B;
        int bad = 0;
        if (!g_q38_gguf) {   /* the snapshot's: an expert at a time from the head's cache, its rows in parallel */
            for (int x = 0; x < ne && !bad; x++) {
                Slot *sl = q38_expert_get(m, L, e0 + x);
                const Q38Weight *w3[3] = {&sl->gate, &sl->up, &sl->down};
                for (int q = 0; q < 3 && !bad; q++) {
                    const Q38Weight *w = w3[q];
                    const int rows = q < 2 ? I : H, cols = q < 2 ? H : I;
                    const int64_t qb = q < 2 ? qg : qd;
                    uint8_t *dst = hb + (size_t)x * stride + (size_t)q * pg;
                    if (!w->data || w->rows != rows || w->cols != cols) { bad = 1; break; }
                    #pragma omp parallel for schedule(static) reduction(| : bad) num_threads(nthr)
                    for (int o = 0; o < rows; o++) {
                        float *f = (float *)malloc((size_t)cols * sizeof(float));
                        if (!f || !q38cc_head_row(w, o, f)) bad = 1;
                        else for (int j = 0; j < cols; j += 64) q38cc_q2_0_block(f + j, dst + (int64_t)o * qb + (j / 64) * 18);
                        free(f);
                    }
                }
            }
            ok = !bad && cc_begin() && cc_write(ch->hd_dev, (size_t)e0 * stride / 4, hb, (size_t)ne * stride) && cc_submit(1);
            continue;
        }
        #pragma omp parallel for schedule(dynamic, 1) reduction(| : bad) num_threads(nthr)
        for (int k = 0; k < ne * 3; k++) {   /* an expert's matrix */
            const int x = k / 3, q = k % 3, rows = q < 2 ? I : H, cols = q < 2 ? H : I;
            const int64_t rb = gq_row_bytes(t[q]->type, cols), qb = q < 2 ? qg : qd;
            uint8_t *raw = (uint8_t *)malloc((size_t)eb[q]), *dst = hb + (size_t)x * stride + (size_t)q * pg;
            float *f = (float *)malloc((size_t)cols * sizeof(float));
            if (!raw || !f) bad = 1;
            else if (nat) q38_gg_read(t[q], dst, (int64_t)(e0 + x) * eb[q], eb[q]);
            else {
                q38_gg_read(t[q], raw, (int64_t)(e0 + x) * eb[q], eb[q]);
                for (int o = 0; o < rows && !bad; o++) {
                    if (gq_dequant_row(t[q]->type, raw + (int64_t)o * rb, f, cols)) { bad = 1; break; }
                    for (int j = 0; j < cols; j += 64) q38cc_q2_0_block(f + j, dst + (int64_t)o * qb + (j / 64) * 18);
                }
            }
            free(raw); free(f);
        }
        ok = !bad && cc_begin() && cc_write(ch->hd_dev, (size_t)e0 * stride / 4, hb, (size_t)ne * stride) && cc_submit(1);
    }
    for (int e = 0; e < E && ok; e++) {
        const char *g = base + (size_t)e * stride;
        tab[e].g = g; tab[e].u = g + pg; tab[e].d = g + 2 * pg;
    }
    ok = ok && cc_begin() && cc_write(ch->hd_tab, 0, tab, (size_t)E * sizeof *tab) && cc_submit(1);
    free(hb); free(tab);
    if (!ok) {
        cc_free(ch->hd_dev); cc_free(ch->hd_tab); ch->hd_dev = ch->hd_tab = NULL;
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: the MTP head's experts did not reach the card in %s; they stay in RAM\n", gq_type_name(ch->hd_fmt - 100));
        return 0;
    }
    fprintf(stderr, "[chain] qwen38: the MTP head's %d routed experts on the card in %s (%.2f GiB, from %s in %.1f s; "
                    COLI_GPU_SW "_CHAIN_MTP_CARD=0: in RAM, =q2: in Q2_0)\n", E, gq_type_name(ch->hd_fmt - 100), (double)E * stride / 1073741824.0, from, now_s() - t0);
    return 1;
}
static void q38cc_head_card_free(Model *m) {
    Q38CChain *ch = m ? q38cc_of(m) : NULL;
    if (!ch) return;
    if (ch->hd_dev) { cc_free(ch->hd_dev); ch->hd_dev = NULL; }
    if (ch->hd_tab) { cc_free(ch->hd_tab); ch->hd_tab = NULL; }
}
/* The MTP head's routed experts for the pool's server: every one in RAM as the pool lays them out
 * (gate, up and down at 0, Q38CC_PAD(gate), twice that), read once from the head's GGUF. A draft
 * then routes on the device and the server computes its experts while the card runs the shared
 * expert, in the frame (q38cc_mtp_rows), where the host's step computed them between two frames
 * (3.8 ms a draft row on an i5-13500). COLI_CUDA_CHAIN_MTP_POOL=0: the host's step. */
static void q38cc_head_pool(Q38CChain *ch, Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_MTP_POOL");
    if ((e && *e == '0') || !ch->srv || !ch->mtp_on || !g_q38_gguf || ch->hd_base) return;
    Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk, H = c->hidden, I = c->inter;
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m, L, t);
    const int tg = t[0]->type, td = t[2]->type;
    if (t[1]->type != tg || !gq_f8_ok(tg, H) || !gq_f8_ok(td, I)) return;
    const int64_t gb = gq_row_bytes(tg, H) * I, db = gq_row_bytes(td, I) * H;
    const size_t stride = 2 * Q38CC_PAD(gb) + Q38CC_PAD(db);
    double t0 = now_s();
    uint8_t *base = (uint8_t *)malloc((size_t)E * stride);
    if (!base) {
        fprintf(stderr, "[chain] qwen38: no RAM for the MTP head's experts (%.2f GiB); its host step computes them\n", (double)E * stride / 1073741824.0);
        return;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int x = 0; x < E; x++) {
        uint8_t *dst = base + (size_t)x * stride;
        const int64_t eb[3] = {gb, gb, db}; const size_t off[3] = {0, Q38CC_PAD(gb), 2 * Q38CC_PAD(gb)};
        for (int q = 0; q < 3; q++) q38_gg_read(t[q], dst + off[q], (int64_t)x * eb[q], eb[q]);
    }
    size_t r = (size_t)Q38CC_DM_ROWS;
    if (!(ch->hd_res = malloc((size_t)E)) || !cc_reserve(&ch->hd_ids, r * K * 4, CC_DEV) || !cc_reserve(&ch->hd_w, r * K * 4, CC_DEV) ||
        !cc_reserve(&ch->hd_idsd, r * K * 4, CC_DOWN) || !cc_reserve(&ch->hd_wd, r * K * 4, CC_DOWN)) {
        free(base); free(ch->hd_res); ch->hd_res = NULL;
        fprintf(stderr, "[chain] qwen38: the MTP head's routes found no room; its host step computes its experts\n");
        return;
    }
    memset(ch->hd_res, 2, (size_t)E);
    ch->hd_stride = stride; ch->hd_tg = tg; ch->hd_td = td; ch->hd_k0 = L * E;
    __sync_synchronize();
    ch->hd_base = base;
    fprintf(stderr, "[chain] qwen38: the MTP head's %d routed experts (%s) in %.2f GiB of RAM for the pool's server, read in %.1f s "
                    "(" COLI_GPU_SW "_CHAIN_MTP_POOL=0: the host's step)\n", E, gq_type_name(tg), (double)E * stride / 1073741824.0, now_s() - t0);
}
static Q38CCSrv *q38cc_srv_of(Q38CChain *ch, Model *m, int n) {
    if (!ch->srv || n > Q38CC_DM_ROWS || !q38cc_pc_step(ch, n) || m->c.layers > Q38CC_SRV_RING) return NULL;
    for (int i = 0; i < m->c.layers; i++) if (ch->dm_part[i]) return NULL;   /* a layer that can miss */
    return ch->srv;
}
static void q38cc_srv_books(Q38CChain *ch) {
    Q38CCSrv *sv = ch->srv;
    const unsigned long long j = Q38CC_LD(&sv->jobs), sl = Q38CC_LD(&sv->slots), ns = Q38CC_LD(&sv->ns), sk = Q38CC_LD(&sv->skips);
    ch->dm_skip += sk - ch->sv_skips; ch->sv_skips = sk;
    const double ms = (double)(ns - ch->sv_ns) / 1e6;
    ch->dm_hyb += j - ch->sv_jobs; ch->dm_pairs += sl - ch->sv_slots; ch->pc_pairs += sl - ch->sv_slots;
    ch->pc_ms += ms; ch->dm_host_ms += ms; ch->host_ms += ms;
    ch->sv_jobs = j; ch->sv_slots = sl; ch->sv_ns = ns;
}
/* after the frame: every layer's books from its ids, and the K/V rows */
static void q38cc_kv_down_mx(Q38CChain *ch, Model *m, int i, int n, int c0);   /* below: a multiplexed step's */
static void q38cc_dm_books(Q38CChain *ch, Model *m, int n, int pb) {
    Cfg *c = &m->c; int L = c->layers, K = c->topk;
    for (int i = 0; i < L; i++) {
        if (!ch->dm_ran[i]) continue;
        if (ch->mx_rows) q38cc_kv_down_mx(ch, m, i, n, 0);   /* each row into its own conversation (one chunk) */
        else q38cc_kv_down(ch, m, i, n, pb);
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        for (int s = 0; s < n; s++) rt_count(i, ids + s * K, K);
        /* the tier's books for the rows under one lock, no scan for a swap while every expert is resident
         * (qt_chain_count a row: 12564 rows of a prompt, 40 layers, 0.48 s of the host's with the card idle) */
        if (!ch->own) { if (n > 1) qt_chain_count_rows(i, ids, n, K); else qt_chain_count(i, ids, K); }
        for (int j = 0; j < n * K; j++) if (ids[j] >= 0) {
            q38_ehit_mark(m, i, ids[j]);
            ch->routes++;
            const int rs = ch->dm_res[(size_t)i * c->experts + ids[j]];
            if (rs >= 2 && rs != Q38CC_PEER) ch->pool_reads++;
            else if (!rs) ch->host_misses++;
            if (n <= Q38CC_DM_ROWS) { ch->dec_routes++; ch->dec_off += rs >= 2 || !rs; }
        }
    }
    if (ch->own && ch->promo_rate > 0) q38cc_promote_books(ch, m, n);
}
/* n rows of streams into hyper: a decode step's, a verify's or a draft's through mapped memory and a
 * copy kernel (cc_copy), not the copy engine, where they waited behind the megabytes of the experts
 * the chain promotes (cc_host_up: a draft's frame up to 12.5 ms late on an RTX PRO 4000); a
 * prompt chunk's through the engine. The frames before have finished: the mapped rows are free. */
/* one: the rows hold their first stream only (q38cc_hyper_one: the embedding, which every stream starts from), so its
 * count of streams, else 0 */
static int q38cc_hyper_in(Q38CChain *ch, const float *h, int n, int W, int one) {
    const size_t b = (size_t)n * W * 4;
    if (n <= Q38CC_DM_ROWS && cc_reserve(&ch->hyper_up, (size_t)Q38CC_DM_ROWS * W * 4, CC_UP)) {
        float *u = (float *)cc_ptr(ch->hyper_up);
        if (one > 1) { const int H = W / one; for (int s = 0; s < n; s++) for (int k = 0; k < one; k++) memcpy(u + (size_t)s * W + (size_t)k * H, h + (size_t)s * W, (size_t)H * 4); }
        else memcpy(u, h, b);
        return cc_copy(ch->hyper, 0, ch->hyper_up, 0, (size_t)n * W);
    }
    if (one > 1) return cc_write_rep(ch->hyper, 0, (size_t)W, h, (size_t)W, (size_t)(W / one), n, one) > 0;
    return cc_write(ch->hyper, 0, h, b);
}
static int q38cc_frame_begin(Q38CChain *ch) {
    ch->frames++;
    if (ch->fault_at && ch->frames == ch->fault_at) { fprintf(stderr, "[chain] qwen38: fault injected at frame %llu\n", ch->frames); return 0; }
    return cc_begin();
}

/* ---- a long prompt layer by layer (qwen38_chain.h's q38c_forward_lm, on CUDA) ----------
 * A prompt of more chunks than one staged every layer's host pool experts once a chunk.
 * Where every layer runs its experts in the frame (no hybrid layer) and a chunk stages them,
 * the prompt runs layer by layer: each layer's chunks in order, twice (the attention or
 * DeltaNet of every chunk, then the experts of every chunk), its experts' copy waited for at
 * the second pass's first chunk and the next staged layer's copy started after its last, so
 * that copy runs beside the next layer's whole first pass; every row's
 * streams on the device between layers (hyper_all), each layer's chunk a frame waited for
 * (the host's tables it writes and its K/V rows down are a chunk's, each chunk the bits it
 * gets chunk by chunk). The promotions' heat counts each layer's chunks as they run, and their
 * picks run at the end, one a chunk from each layer's last chunk's routes, as chunk by chunk
 * they ran after each chunk: without them the decode after a 4220-token prompt (Qwen3.8-Flash-
 * Next IQ2_XS, an RTX PRO 4000) ran at 63.3 tok/s against 69.2 chunk by chunk, with them at
 * 67.6 and 68.2 against 66.2 and 67.5. A caller that wants the rows' final streams (an MTP
 * head's prefill: want_streams) gets them as the chunk path gives them, each chunk's after the
 * last layer; such a prompt ran chunk by chunk, every chunk staging every layer again: 56 GB
 * over the bus for that prompt with its MTP head, 19 GB layer by layer.
 * COLI_CUDA_CHAIN_LAYERWISE: 0 chunk by chunk. */
/* the table the chunks of a prompt run layer by layer read (lm_tab), and whether such a prompt takes it: the staged
 * one's, or, every expert on the card (nothing stages), the residents', for the experts of several chunks in one call
 * (q38cc_moe_group). Qwen4-35B-A3B UD-Q4_K_XL wholly on a GB10 ran a 10.6K-token prompt chunk by chunk at 1,621 tok/s
 * against 2,570 with a host pool and this path; IQ3_XXS on 24 GiB of free VRAM, a 12564-token prompt 5.0 s against
 * 4.4 on a card of 16 with a host pool. A layer the host computes in part, no staging, still takes the residents';
 * COLI_CUDA_CHAIN_LAYERWISE_RESIDENT=0 sends the others chunk by chunk. The pool's on the CPU (dm_tabd): chunk by chunk */
static int q38cc_lm_take(Q38CChain *ch, Model *m, int rows) {
    ch->lm_tab = q38cc_dm_tab(ch, rows);
    if (ch->lm_tab == ch->dm_tabb) return 1;
    if (ch->lm_tab != ch->dm_tab || (ch->dm_stage && ch->dm_tabb)) return 0;
    int hyb = 0;
    for (int i = 0; i < m->c.layers; i++) hyb |= ch->dm_part[i];
    return hyb || q38cc_lm_resident_on();
}
/* layer i's routed experts for one chunk of a prompt run layer by layer: wait for the layer's
 * copy at its first chunk (first), start the next staged layer's after its last (last) */
static int q38cc_dm_layer_lm(Q38CChain *ch, Model *m, Layer *l, int i, int n, int first, int last) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = ch->lm_tab;
    int stg = tab == ch->dm_tabb && ch->dm_frn && ch->dm_frn[i] > 0;
    CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
    const int fuse_3 = !stg || !last;
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, fuse_3 ? 3 : 1, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);
    q38cc_moe_planar(ch, &mp, i);
    int ok = cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
             cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K);
    ok = ok && q38cc_shared(ch, m, l, i, n) && (!stg || !first || cc_fetch_wait()) &&
         cc_moe(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
    if (ok && stg && last) ok = cc_fetch_done() && q38cc_stage_from(ch, m, i + 1);
    if (!fuse_3) {
        CcMoe ms = mp; ms.parts = 2; ms.h_off = -1;
        ok = ok && cc_moe(tab, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, ch->dm_hy, &ms);
    }
    ch->dm_steps++;
    return ok;
}
/* COLI_CUDA_CHAIN_PROMPT_HYBRID (on): a prompt chunk's hybrid layer (experts neither the card nor the
 * host pool holds: a RAM cap) as a decode step's: the card computes its residents, the host only the
 * rest, grouped by expert over the chunk (q38cc_dm_serve, q38_moe_decode_grouped with the card's
 * routes), each read once a chunk. 0: the host computes every expert of such a layer (q38_moe_ex), the
 * card's residents read from the file again, in groups of the RAM cache's cap / top-k rows:
 * Qwen3.8-Flash-Next UD-IQ2_XS under a 32 GB cap read 157 GB for a 9870-token prompt. */
static int q38cc_prompt_hybrid(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMPT_HYBRID"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_MOE_GROUP=0: a long prompt's routed experts a chunk at a time */
static int q38cc_moe_group_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE_GROUP"); on = !(e && *e == '0'); }
    return on;
}
/* the outputs of down a slice G rows' routed experts take in a chunk's scratch (dm_hid): the gate's
 * and up's outputs of every slot, then down's for the slice (cc_moe_cols), a multiple of 128; 0 none */
static CcBuf *q38cc_ghid(const Q38CChain *ch) {
    return ch->mg_hid ? ch->mg_hid : ch->mg_big && cc_bytes(ch->mg_big) > cc_bytes(ch->dm_hid) ? ch->mg_big : ch->dm_hid;
}
static int q38cc_group_cols(const Q38CChain *ch, const Model *m, int G) {
    const Cfg *c = &m->c;
    const size_t A = (size_t)G * c->topk, cap = cc_bytes(q38cc_ghid(ch)) / 4, ints = cc_moe_hid_floats(G, c->topk, 0, 0, c->experts);
    if (!A || ints >= cap || (cap - ints) / A <= (size_t)c->inter) return 0;
    size_t cols = ((cap - ints) / A - (size_t)c->inter) / 128 * 128;
    const size_t all = ((size_t)c->hidden + 127) / 128 * 128;
    return (int)(cols < all ? cols : all);
}
/* The rows from c0 (a chunk's start) to end whose routed experts run in one call: whole chunks, as many
 * as leave a slice of 512 of down's outputs (all of them where hidden is smaller) in dm_hid, their
 * buffers reserved; 0: this chunk alone. A chunk's tiles decode each expert's weights for its rows: a
 * 4180-token prompt's chunks of 2048, 2048 and 84 rows decoded a layer's experts three times
 * (Qwen3.8's 512 experts of 2560 x 640 in Q2_0, test_cuda_bd's BENCH_MOE on an RTX PRO 4000: 9.4,
 * 9.4 and 4.4 ms, against 11.7 ms for the 4180 rows in one call) */
/* A prompt's groups past what a chunk's scratch (dm_hid) holds: where the card has the room free, a scratch for up to
 * COLI_CUDA_CHAIN_MOE_GROUP_ROWS rows (16384; 0 off) with 512 of down's outputs a slice, kept for the prompt and
 * given back at its end (q38cc_mg_big_free). A group's tiles decode each expert's weights once for its rows: an 88K
 * prompt's groups of 4096 rows on an RTX PRO 4000 had each of Qwen4's 256 experts 128 rows a group, ~7.6 s of the
 * prompt's 30.5 s of kernels in its experts. 1 the room is there (or was), 0 not */
static int q38cc_mg_big(Q38CChain *ch, Model *m, int want_rows) {
    Cfg *c = &m->c; const int K = c->topk, H = c->hidden, C = c->hc_count;
    if (ch->mg_big_max < 0) return 0;
    if (!ch->mg_big_max) {
        const char *e = getenv("COLI_CUDA_CHAIN_MOE_GROUP_ROWS");
        const int v = e && *e ? atoi(e) : 16384;
        ch->mg_big_max = v > 0 ? v : -1;
        if (v <= 0) return 0;
    }
    int G = want_rows < ch->mg_big_max ? want_rows : ch->mg_big_max;
    if (G <= ch->mg_big_rows) return 1;
    const size_t hid = (cc_moe_hid_floats(G, K, 0, 0, c->experts) + (size_t)G * K * ((size_t)c->inter + 512)) * 4,
                 rest = (size_t)G * (2 * (size_t)H + C + 2 * (size_t)K) * 4, need = hid + rest;
    size_t fr = 0, tot = 0;
    /* the card's free memory past what the frames may want: a GiB and a sixteenth of the card (the mirrors grew for the
     * request before its prompt runs) */
    if (!coli_cuda_mem_info(ch->dev, &fr, &tot) || fr < need + ((size_t)1 << 30) + tot / 16) return ch->mg_big_rows > 0;
    if (!cc_reserve(&ch->mg_big, hid, CC_DEV) || !cc_reserve(&ch->mg_x, (size_t)G * H * 4, CC_DEV) ||
        !cc_reserve(&ch->mg_y, (size_t)G * H * 4, CC_DEV) || !cc_reserve(&ch->mg_inj, (size_t)G * C * 4, CC_DEV) ||
        !cc_reserve(&ch->mg_ids, (size_t)G * K * 4, CC_DEV) || !cc_reserve(&ch->mg_w, (size_t)G * K * 4, CC_DEV)) return 0;
    if (!ch->mg_big_n++)
        fprintf(stderr, "[chain] qwen38: a prompt's routed experts in groups of up to %d rows, %.2f GiB of the card's free memory "
                        "for their scratch while the prompt runs (COLI_CUDA_CHAIN_MOE_GROUP_ROWS sets the rows, 0 off)\n",
                G, (double)need / (1 << 30));
    ch->mg_big_rows = G;
    return 1;
}
/* the larger groups' scratch back to the card (the prompt's end) */
static void q38cc_mg_big_free(Q38CChain *ch) {
    if (!ch->mg_big) return;
    if (!cc_lost()) cc_finish();
    cc_free(ch->mg_big); ch->mg_big = NULL; ch->mg_big_rows = 0;
    if (!ch->mg_hid) {   /* the group's rows' buffers too where they are not the loan's views */
        cc_free(ch->mg_x); cc_free(ch->mg_y); cc_free(ch->mg_inj); cc_free(ch->mg_ids); cc_free(ch->mg_w);
        ch->mg_x = ch->mg_y = ch->mg_inj = ch->mg_ids = ch->mg_w = NULL;
    }
}
static int q38cc_moe_group_rows(Q38CChain *ch, Model *m, int c0, int end, int rows) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, K = c->topk;
    if (!q38cc_moe_group_on() || !cc_moe_cols_ready() || end - c0 <= rows || ch->dm_fmt < 100) return 0;
    /* in the arena's loan (q38cc_lend): its scratch holds mg_cap rows with 256 of down's outputs a slice, and the rows
     * left go in groups of the same size (12564 rows: three of 4096 and a chunk alone would leave that chunk its own
     * decode of every expert) */
    const int want = H < 512 ? (H + 127) / 128 * 128 : ch->mg_hid ? 256 : 512;
    int kmax = (end - c0 + rows - 1) / rows;
    if (ch->mg_hid) {
        const int kc = ch->mg_cap / rows;
        if (kc < 2) return 0;
        const int ng = (kmax + kc - 1) / kc;
        kmax = (kmax + ng - 1) / ng;
    } else if (kmax > 2 && q38cc_mg_big(ch, m, kmax * rows) && ch->mg_big_rows >= 2 * rows) {
        /* the larger groups: the rows left in groups of about the same size */
        const int kc = ch->mg_big_rows / rows, ng = (kmax + kc - 1) / kc;
        kmax = (kmax + ng - 1) / ng;
    }
    for (int k = kmax; k >= 2; k--) {
        const int G = end - c0 < k * rows ? end - c0 : k * rows;
        if (q38cc_group_cols(ch, m, G) < want) continue;
        if (!cc_reserve(&ch->mg_x, (size_t)G * H * 4, CC_DEV) || !cc_reserve(&ch->mg_y, (size_t)G * H * 4, CC_DEV) ||
            !cc_reserve(&ch->mg_inj, (size_t)G * C * 4, CC_DEV) || !cc_reserve(&ch->mg_ids, (size_t)G * K * 4, CC_DEV) ||
            !cc_reserve(&ch->mg_w, (size_t)G * K * 4, CC_DEV)) return 0;
        return G;
    }
    return 0;
}
/* Layer i's routed experts for a group's G rows from segment row c0 - g0 in one call: each chunk's
 * mixer, router and routes first (the rows into mg_x, mg_inj, mg_ids and mg_w), then the experts of
 * all of them into mg_y (cc_moe_cols), the layer's staged copy waited for before (first) and the
 * next staged layer's started after (last), as q38cc_dm_layer_lm does around its chunk's. Where
 * moe_cols does not take the layer each chunk's call on the same rows, as before. 1 done, 0 failed */
static int q38cc_moe_group(Q38CChain *ch, Model *m, Layer *l, int i, int c0, int g0, int G, int rows, int first, int last, int routed) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, E = c->experts, K = c->topk;
    const int prof = q38cc_lm_prof();
    double tp = prof ? (cc_finish(), now_s()) : 0;
    const int b = ch->mg_wide ? c0 - g0 : 0;   /* the group's first row in mg_x, mg_inj, mg_ids and mg_w (the segment's: mg_wide) */
    for (int r = routed ? G : 0; r < G; r += rows) {   /* routed: q38cc_lmh_routes left the rows and the routes there */
        const int n = G - r < rows ? G - r : rows;
        CcRoute rp = {n, E, K, 0, 0, E, 0, 0, (b + r) * K, K, (b + r) * K, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
        if (!q38cc_frame_begin(ch)) return 0;
        ch->hyp = ch->hyper_all; ch->hoff = c0 + r - g0;
        int ok = q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                 cc_copy(ch->mg_x, (size_t)(b + r) * H, ch->mixed, 0, (size_t)n * H) && cc_copy(ch->mg_inj, (size_t)(b + r) * C, ch->inj_m, 0, (size_t)n * C) &&
                 cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->mg_ids, ch->mg_w, &rp);
        if (!ok || !cc_submit(0)) return 0;
    }
    if (prof) { cc_finish(); const double tn = now_s(); ch->lm_prof_ms[5] += (tn - tp) * 1e3; tp = tn; }
    CcMoe mp = {G, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 3, i * E, b * H, H, b * K, K, b * K, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) qt_chain_layer_format(i, &mp.fmt, &mp.fmt_d);
    q38cc_moe_planar(ch, &mp, i);
    const int stg = ch->lm_tab == ch->dm_tabb && ch->dm_frn && ch->dm_frn[i] > 0;
    if (!q38cc_frame_begin(ch) || (stg && first && !cc_fetch_wait())) return 0;
    /* the next staged layer's copy where it does not cover this layer's places, beside these experts */
    const int early = stg && last && q38cc_ring_on();
    if (early && !q38cc_stage_part(ch, m, i + 1, i, 1)) return 0;
    CcBuf *ghid = q38cc_ghid(ch);
    int r = cc_moe_cols(ch->lm_tab, ch->mg_x, ch->mg_ids, ch->mg_w, ghid, ch->mg_y, &mp, q38cc_group_cols(ch, m, G));
    if (r < 0) {   /* not taken: each chunk's rows as their own call, the same ops as q38cc_dm_layer_lm's */
        ch->mg_declined++;
        r = 1;
        for (int o = 0; o < G && r; o += rows) {
            CcMoe q = mp; q.S = G - o < rows ? G - o : rows; q.x_off = (b + o) * H; q.y_off = o * H; q.i_off = q.w_off = (b + o) * K;
            r = cc_moe(ch->lm_tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q);
        }
    }
    if (!r || (stg && last && !(cc_fetch_done() && q38cc_stage_part(ch, m, i + 1, i, early ? 2 : 0))) || !cc_submit(0)) return 0;
    if (prof) { cc_finish(); ch->lm_prof_ms[6] += (now_s() - tp) * 1e3; ch->lm_prof_rows[0] += G; ch->lm_prof_rows[1]++; }
    ch->mg_groups++;
    return 1;
}
/* a group's chunk at row o of the group, n rows: its mixed rows and injection back, the shared expert,
 * its routes where the books read them (dm_idsd, dm_wd at layer i) and its experts' sums into dm_y */
/* xo: the chunk's first row in mg_x, mg_inj, mg_ids and mg_w (the segment's where mg_wide), o in mg_y (the group's) */
/* y: the sums copied into dm_y (0: the apply reads them in mg_y, q38cc_lm_moe_apply's ro) */
static int q38cc_moe_group_take(Q38CChain *ch, Model *m, Layer *l, int i, int xo, int o, int n, int y) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, K = c->topk;
    const size_t io = (size_t)i * ch->rows * K;
    ch->dm_steps++; ch->mg_chunks++;
    return cc_copy(ch->mixed, 0, ch->mg_x, (size_t)xo * H, (size_t)n * H) && cc_copy(ch->inj_m, 0, ch->mg_inj, (size_t)xo * C, (size_t)n * C) &&
           q38cc_shared(ch, m, l, i, n) && (!y || cc_copy(ch->dm_y, 0, ch->mg_y, (size_t)o * H, (size_t)n * H)) &&
           cc_copy(ch->dm_idsd, io, ch->mg_ids, (size_t)xo * K, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->mg_w, (size_t)xo * K, (size_t)n * K);
}
/* 1 done, 0 declined before any layer ran, -1 lost */
/* DFlash2's drafter (dflash_cuda.h) while it takes this forward's rows: the mean of the four streams
 * after its target layers (their sum: its hidden_norm makes it the mean) */
static DfDrafter *q38cc_df(Model *m) { return g_q38_df.on && !m->mux_rows ? &g_q38_df : NULL; }
static void q38cc_df_tap(Model *m, Q38CChain *ch, int layer, int n, int row0) {
    DfDrafter *df = q38cc_df(m);
    int j = df && !df->next_layer_mix ? df_tap_index(df, layer) : -1;
    if (j >= 0 && !df_tap(df, q38cc_hb(ch), (size_t)q38cc_ho(ch, m->c.hc_width), m->c.hc_width, m->c.hc_count, n, j, row0)) {
        fprintf(stderr, "[dflash] the drafter's rows failed: drafts off\n"); df->on = 0;
    }
}
/* After PLE and the attention hyper-connection read, before the mixer consumes
 * mixed. RadixArk labels this feature with the preceding layer's index.
 * C=1 copies it through df_tap/ccf_dftap_k without stream reduction.
 * See incoai/splash#951 for the independently verified capture convention. */
static void q38cc_df_mix(Model *m, Q38CChain *ch, int layer, int n, int row0) {
    DfDrafter *df = q38cc_df(m);
    int j = df && df->next_layer_mix ? df_tap_index(df, layer - 1) : -1;
    if (j >= 0 && !df_tap(df, ch->mixed, 0, m->c.hidden, 1, n, j, row0)) {
        fprintf(stderr, "[dflash] the drafter's mixed rows failed: drafts off\n"); df->on = 0;
    }
}
static void q38cc_df_ctx(Model *m, int n, int pos0) {
    DfDrafter *df = q38cc_df(m);
    if (df && !df_ctx(df, n, pos0)) { fprintf(stderr, "[dflash] the drafter's rows failed: drafts off\n"); df->on = 0; }
}
/* ---- Q38_LM_HYBRID: a layer-major prompt's hybrid layers (local, on) -----------------------
 * Under a RAM cap every layer is hybrid, and q38cc_forward_lm declined the prompt: chunk by chunk,
 * each chunk's layer staged its missed experts again (Q38_MISS_STAGE), 64 GiB over the bus and 42 GB
 * from the disk for a 9.9k-token prompt whose experts are 40 GB. Layer by layer, a hybrid layer's
 * chunks route first (the mixer and the router, the same ops as their second pass), the experts
 * neither the card nor the host pool holds that the segment's rows take go over the bus once
 * (q38cc_lmh_stage), and then each chunk runs the layer as the chunk path's Q38_MISS_STAGE layer:
 * its residents on the card, the host's slots past the staging served before its sum, the staged
 * experts' call into ms_y added after. Q38_LM_HYBRID=0: such a prompt chunk by chunk. */
static int q38cc_lmh_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_HYBRID"); on = !(e && *e == '0'); }
    return on;
}
/* a prompt with hybrid layers can go layer by layer: the staging the misses' alone, its buffers */
static int q38cc_lmh_ok(Q38CChain *ch, Model *m, int seg) {
    if (!q38cc_lmh_on() || !q38cc_ms_on() || ch->ms_bad || !ch->dm_stage || ch->ls_n > 0 || !cc_fetch_ready()) return 0;
    if (ch->dm_frn) for (int j = 0; j < m->c.layers; j++) if (ch->dm_frn[j] > 0) return 0;
    if (!q38cc_ms_ready(ch, m) || ch->ms_bad) return 0;
    if (q38cc_lmh_pool_on() && (ch->pool_of || q38cc_lmh_card_on()) && ch->dm_fmt >= 100 && !ch->lmh_img) {   /* none: the pooled experts where they are */
        const size_t E = (size_t)m->c.experts;
        if (!ch->lmh_fr) ch->lmh_fr = malloc(E * sizeof(CcFetch));
        if (!ch->lmh_seen) ch->lmh_seen = malloc(E);
        if (ch->lmh_fr && ch->lmh_seen && !cc_reserve(&ch->lmh_img, 2 * E * sizeof(CcExpert), CC_UP) && cc_lost()) return 0;
    }
    const size_t need = (size_t)seg * m->c.topk;
    if (ch->lmh_cap < need) {
        int *a = realloc(ch->lmh_ids, need * sizeof(int));
        if (!a) return 0;
        ch->lmh_ids = a; ch->lmh_cap = need;
    }
    return 1;
}
/* layer i's routes for the segment's chunks (their mixer and router, as their second pass will
 * compute them) into lmh_ids, then its missed experts staged once (q38cc_lmh_stage). 1, 0 lost */
static int q38cc_lmh_routes(Q38CChain *ch, Model *m, Layer *l, int i, int g0, int gn, int rows, int mg) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk, H = c->hidden, C = c->hc_count;
    const size_t io = (size_t)i * ch->rows * K;
    const double t0 = now_s();
    /* each chunk's routes at its rows of lmh_idd and one wait for them all: the host waited for each chunk's frame */
    const int one = cc_reserve(&ch->lmh_idd, (size_t)gn * K * 4, CC_DOWN);
    if (!one && cc_lost()) return 0;
    for (int c0 = g0; c0 < g0 + gn; c0 += rows) {
        const int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows, r = c0 - g0;
        CcRoute rp = {n, E, K, 0, 0, E, 0, 0, (int)io, K, (int)io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
        if (!q38cc_frame_begin(ch)) return 0;
        ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;
        int ok;
        if (mg) {   /* the segment is one group (q38cc_moe_group): its rows and routes where that call reads them, once */
            CcRoute rg = {n, E, K, 0, 0, E, 0, 0, r * K, K, r * K, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            ok = q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                 cc_copy(ch->mg_x, (size_t)r * H, ch->mixed, 0, (size_t)n * H) && cc_copy(ch->mg_inj, (size_t)r * C, ch->inj_m, 0, (size_t)n * C) &&
                 cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->mg_ids, ch->mg_w, &rg) &&
                 (one ? cc_copy(ch->lmh_idd, (size_t)r * K, ch->mg_ids, (size_t)r * K, (size_t)n * K) && cc_submit(0)
                      : cc_copy(ch->dm_idsd, io, ch->mg_ids, (size_t)r * K, (size_t)n * K) && cc_submit(1));
        } else
            ok = q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                 cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
                 (one ? cc_copy(ch->lmh_idd, (size_t)r * K, ch->dm_ids, io, (size_t)n * K) && cc_submit(0)
                      : cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_submit(1));
        if (!ok) return 0;
        if (!one) memcpy(ch->lmh_ids + (size_t)(c0 - g0) * K, (const int *)cc_ptr(ch->dm_idsd) + io, (size_t)n * K * sizeof(int));
    }
    if (one) {
        if (!cc_finish()) return 0;
        memcpy(ch->lmh_ids, cc_ptr(ch->lmh_idd), (size_t)gn * K * sizeof(int));
    }
    ch->pa_bbusy[0] = ch->pa_bbusy[1] = 0;   /* every copy issued before these routes ended (the frames waited for) */
    const double t1 = now_s();
    const int ok = q38cc_lmh_stage(ch, m, i, gn, ch->lmh_ids);
    ch->lmh_route_ms += (t1 - t0) * 1e3; ch->lmh_stage_ms += (now_s() - t1) * 1e3;
    return ok;
}
/* a chunk's hybrid layer i, its mixer read: the card's residents, the host's slots past the
 * staging, the sum, the segment's staged experts into ms_y and added */
static int q38cc_lmh_chunk(Q38CChain *ch, Model *m, Layer *l, int i, int n) {
    unsigned v = 0;
    const double t0 = now_s();
    cc_host_wait_arm(ch->dm_hfl);
    /* the segment's pooled experts in the staging (q38cc_lmh_pool): the layer's table rows point there for this
     * chunk's calls, once their copy landed, and are the pool's again after them */
    const int pn = ch->lmh_pn;
    const size_t ew = sizeof(CcExpert) / 4, E = (size_t)m->c.experts;
    CcBuf *tab = q38cc_dm_tab(ch, n);
    const CcRegion there = {(size_t)i * E * ew, 0, E * ew}, back = {(size_t)i * E * ew, E * ew, E * ew};
    int ok = !pn || (cc_fetch_wait() && cc_copy_regions(tab, ch->lmh_img, &there, 1));
    ok = ok && q38cc_dm_layer_a(ch, m, l, i, n, &v);
    ch->ms_seg = 1;
    if (ok && v) ok = q38cc_dm_serve(ch, m, i, n, v);
    ch->ms_seg = 0;
    ok = ok && q38cc_dm_layer_b(ch, m, i, n, v);
    if (ok && ch->ms_n) {
        CcEw add = {CC_EW_ADD, n * m->c.hidden, m->c.hidden, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        ok = q38cc_ms_card(ch, m, i, n) && cc_ew(ch->dm_y, ch->dm_y, ch->ms_y, NULL, NULL, &add);
    }
    if (ok && pn) ok = cc_copy_regions(tab, ch->lmh_img, &back, 1) && (ch->ms_n || cc_fetch_done());
    ch->lmh_chunk_ms += (now_s() - t0) * 1e3;   /* recorded and the host's share served (the frame runs on after) */
    return ok;
}
/* Q38_LM_HYBRID_CARD: layer i's table row at the staging's places once their copies landed (there), or the row as it
 * was and the staging free for the next copies (0); a frame of its own */
static int q38cc_lmh_table(Q38CChain *ch, Model *m, int i, int there) {
    const size_t ew = sizeof(CcExpert) / 4, E = (size_t)m->c.experts;
    CcBuf *tab = q38cc_dm_tab(ch, ch->rows);
    const CcRegion to = {(size_t)i * E * ew, 0, E * ew}, back = {(size_t)i * E * ew, E * ew, E * ew};
    if (!q38cc_frame_begin(ch)) return 0;
    const int ok = there ? cc_fetch_wait() && cc_copy_regions(tab, ch->lmh_img, &to, 1)
                         : cc_copy_regions(tab, ch->lmh_img, &back, 1) && cc_fetch_done();
    return ok && cc_submit(0);
}
static int q38cc_forward_lm_run(Model *m, Q38CChain *ch, const int *ids, int S, int pos_base, int nlogits,
                                float *hyper_h, int want_streams, float *logit, int rows);
/* q38cc_forward_lm_run, its time in lm_all_ms */
static void q38cc_l1_join(Q38CChain *ch);
static int q38cc_forward_lm(Model *m, Q38CChain *ch, const int *ids, int S, int pos_base, int nlogits,
                            float *hyper_h, int want_streams, float *logit, int rows) {
    const double t0 = now_s();
    g_q38cc_plepf_took = 0;
    q38cc_plepf_start(m, ids, S);
    const int r = q38cc_forward_lm_run(m, ch, ids, S, pos_base, nlogits, hyper_h, want_streams, logit, rows);
    q38cc_plepf_join(m, 0);   /* not reached (a stop): dropped */
    if (g_q38cc_plepf_took) { free(m->ple_pref); m->ple_pref = NULL; m->ple_pref_rows = 0; g_q38cc_plepf_took = 0; }
    q38cc_l1_join(ch);   /* the caller's rows whole */
    ch->lm_all_ms += (now_s() - t0) * 1e3;
    if (ch->lm_mshyb) { ch->lm_mshyb = 0; ch->stage_dirty = 1; }   /* the next prompt's staging as its layers want it */
    if (r <= 0 && ch->lm_saids++ < 4)   /* not taken, or stopped, with the device alive: why */
        fprintf(stderr, "[chain] qwen38: a %d-row prompt not run layer by layer (%d: tables %llu, the pool on the CPU %llu, hybrid layers %llu, "
                        "no room for two chunks' streams %llu)\n", S, r, ch->lm_no[0], ch->lm_no[1], ch->lm_no[2], ch->lm_no[3]);
    /* the arena's loan (q38cc_lend) ends here unless the MTP head's prefill reads the segment's streams where they
     * are: then at the next forward */
    if (ch->lend_base && (r != 1 || !ch->lz_h)) q38cc_lend_back(ch, m);
    q38cc_mg_big_free(ch);
    q38cc_pa_miss_join(ch); ch->pa_mlayer = -1;
    return r;
}
/* a prompt run layer by layer stopped with the device alive: said, a few times (the caller's step then goes as a
 * failed frame's does) */
/* COLI_CUDA_CHAIN_LM_ASYNC (on): 0 has each chunk of a layer-major expert pass wait for its frame */
static int q38cc_lm_async_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LM_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
/* the books of layer i's chunks [from, to) of the segment at g0 (their routes in lm_bkd), once their frames are done:
 * the loop's own books (q38cc_dm_books' for one layer), chunk by chunk */
/* a layer-major segment's last layer when the caller wants its rows' streams (the MTP head's): the chunks' streams into
 * one buffer of the segment's rows (pinned, at most 512 MiB and an eighth of the RAM free), so the chunks go without a
 * wait each, and the host's copy into the caller's rows after the layer's one wait, on the team. Each chunk's frame
 * waited for and its 64 MiB copied into fresh pages one by one left the card idle: an 88k-token prompt's 11 segments,
 * 4 chunks each, 17 ms a chunk on an RTX PRO 4000. Q38_LM_L1_ASYNC=0: chunk by chunk */
/* a layer-major segment of gn rows: each apply makes its next read's norm into hns where that has room (Q38_HC_SEG_NORM=0:
 * each read norms its rows); the tags of the segment before dropped */
static int q38cc_hns_seg(Q38CChain *ch, Model *m, int gn) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HC_SEG_NORM"); on = !(e && *e == '0'); }
    memset(ch->hns_tag, 0, sizeof ch->hns_tag);
    ch->hns_use = 0;
    const Cfg *c = &m->c;
    if (!on || !q38cc_hc_ronly_on() || !q38cc_apn_on() || ch->rows < 1 || gn > 64 * ch->rows || c->hc_count < 1) return 0;
    const size_t xo = q38cc_apn_xo((size_t)gn * c->hc_count), bytes = (xo + (size_t)gn * c->hc_width) * 2;
    if (cc_bytes(ch->hns) < bytes) {
        /* a card that holds its mirrors whole, beside a GiB (an 8 GB card's room is the experts' arena's) */
        size_t fr = 0, tot = 0;
        if (ch->kpg || !coli_cuda_mem_info(ch->dev, &fr, &tot) || fr < bytes + ((size_t)1 << 30) || !cc_reserve(&ch->hns, bytes, CC_DEV)) return 0;
    }
    ch->hns_xo = xo; ch->hns_use = 1;
    if (!cc_reserve(&ch->hns_inj, (size_t)gn * c->hc_count * 4, CC_DEV)) return 0;
    return 1;
}
/* a layer-major chunk's apply pe (its a, b, cb, e) with its next read's norm (norm_off) into hns, that read's from there
 * (q38cc_hns_has): 1 done, 0 failed, -1 not taken (nothing launched: the apply alone) */
static int q38cc_lm_apply_n(Q38CChain *ch, Model *m, const CcEw *pe, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, size_t norm_off, int n,
                            GatedResidual *g) {
    const Cfg *c = &m->c; const int H = c->hidden, W = c->hc_width, C = c->hc_count;
    if (!ch->hns_use || ch->hyp != ch->hyper_all || n <= 8 || ch->hoff % ch->rows) return -1;
    const int k = ch->hoff / ch->rows;
    if (k < 0 || k >= 64) return -1;
    ch->hns_tag[k] = 0; ch->hns_q[k] = 0;
    CcNorm np = {n * C, H, C, q38cc_ho(ch, W), W, H, 0, W, H, (int)norm_off, C, CC_NORM_ADD1, c->eps, 1.f};
    if (n >= 96 && g && ch->hns_inj) {   /* the read's down tiles and inject sums from this pass (cc_apply_norm_rq) */
        const int q = cc_apply_norm_rq(q38cc_hb(ch), a, b, cb, e, pe, ch->prm, &np, ch->hns, (size_t)ch->hoff * C, q38cc_t(ch, &g->down),
                                       ch->hns, (ch->hns_xo + (size_t)ch->hoff * W) * 2, q38cc_t(ch, &g->inject), ch->hns_inj,
                                       (size_t)ch->hoff * C);
        if (q == 0) return 0;
        if (q > 0) { ch->hns_tag[k] = (int)norm_off + 1; ch->hns_n[k] = n; ch->hns_q[k] = 1; return 1; }
    }
    const int r = cc_apply_norm_r(q38cc_hb(ch), a, b, cb, e, pe, ch->prm, &np, ch->hns, (size_t)ch->hoff * C, ch->hns,
                                  ch->hns_xo + (size_t)ch->hoff * W);
    if (r > 0) { ch->hns_tag[k] = (int)norm_off + 1; ch->hns_n[k] = n; }
    return r;
}
/* a layer-major chunk's attention apply (layer i), its MLP read's norm made by it where taken */
static int q38cc_lm_attn_apply(Q38CChain *ch, Model *m, int i, int n) {
    const Cfg *c = &m->c;
    CcEw ap = {CC_EW_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 0, 1, q38cc_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    const int r = q38cc_lm_apply_n(ch, m, &ap, ch->inj_a, ch->blk, NULL, NULL, ch->o_mn[i], n, &m->L[i].mlp_gr);
    return r >= 0 ? r : q38cc_gr_apply(ch, m, ch->inj_a, n);
}
/* a layer-major chunk's combine and apply (layer i), layer i + 1's attention read's norm made by it where nothing
 * between writes the streams (the PLE layer, the drafter's taps) */
/* routed's rows from float ro (a group's sums where they are, mg_y: the copy into dm_y only where the apply below is not
 * taken): a 10675-token prompt on a Radeon 8060S 4.075 -> 4.062 s, six pairs */
static int q38cc_lm_moe_apply(Q38CChain *ch, Model *m, int i, int n, CcBuf *routed, size_t ro) {
    const Cfg *c = &m->c;
    if (i + 1 < c->layers && i + 1 != c->ple_layer && !q38cc_df(m) && ch->hns_use) {
        if (!cc_side_join()) return 0;
        CcEw cb = {CC_EW_COMBINE_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 1 | 2 | 4 | 8, 1,
                   q38cc_ho(ch, c->hc_width), 0, (int)ro, 0, 0, 1.f};
        const int r = q38cc_lm_apply_n(ch, m, &cb, ch->inj_m, routed, ch->ds, ch->sgd, ch->o_an[i + 1], n, &m->L[i + 1].attn_gr);
        if (r >= 0) return r;
    }
    if (routed != ch->dm_y || ro) {
        if (!cc_copy(ch->dm_y, 0, routed, ro, (size_t)n * c->hidden)) return 0;
        routed = ch->dm_y;
    }
    return q38cc_moe_apply(ch, m, n, routed);
}
static int q38cc_l1_seg_ok(Q38CChain *ch, size_t bytes) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_L1_ASYNC"); on = !(e && *e == '0'); }
    if (!on || bytes > ((size_t)512 << 20)) return 0;
    if (cc_bytes(ch->hyps) >= bytes) return 1;
    if ((double)bytes * 8 > compat_mem_available_gb() * 1e9) return 0;
    return cc_reserve(&ch->hyps, bytes, CC_DOWN);
}
/* the copy into the caller's rows on a thread of its own while the card runs the next segment (the host's 256 MiB into
 * fresh pages held the card 24 ms a segment); joined before the next segment's last layer writes hyps again and before
 * the prompt's forward returns */
static void *q38cc_l1_main(void *p) {
    Q38CChain *ch = (Q38CChain *)p;
    memcpy(ch->l1_dst, ch->l1_src, (size_t)ch->l1_n * ch->l1_W * sizeof(float));
    return NULL;
}
static void q38cc_l1_join(Q38CChain *ch) {
    if (ch->l1_live) { pthread_join(ch->l1_th, NULL); ch->l1_live = 0; }
}
static void q38cc_l1_start(Q38CChain *ch, float *dst, const float *src, int n, int W) {
    q38cc_l1_join(ch);
    ch->l1_dst = dst; ch->l1_src = src; ch->l1_n = n; ch->l1_W = W;
    if (pthread_create(&ch->l1_th, NULL, q38cc_l1_main, ch) == 0) ch->l1_live = 1;
    else q38cc_l1_main(ch);
}
/* A layer-major segment's layer ended with the host's one wait for its expert pass, then the books of its chunks' routes,
 * and only then the next layer's first pass went: the card idle for the wait's return, the books and the launches, about
 * 2 ms at each of an 88k-token prompt's layer boundaries on an RTX PRO 4000 Blackwell (the reference engine's prompt
 * has no host wait between its layers). With the first pass's frame in flight the books of layer i wait instead for the
 * end of layer i + 1's first pass, whose last wait has layer i's experts done, and its routes (lm_bkd) are still layer
 * i's: layer i + 1's expert pass writes them. The segment's last layer keeps its wait (its streams go to the host).
 * COLI_CUDA_LM_BOOKS_LATE=0: the wait at each layer's end */
static int q38cc_lm_books_late_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_LM_BOOKS_LATE"); on = !(e && *e == '0'); }
    return on;
}
/* The expert history (.coli_usage) from the decode's rows only: the warm start's set is a chat's, and an 88k
 * prompt's rows (88k a layer, against a few hundred an answer) made it the prompts'. On an 8 GB card: the routes
 * on the card at an answer's start 54 % -> 78 %, the second answer 68.8 -> 75.6 tok/s, the third 76.7 -> 85.5,
 * after an 88k prompt 54.0 -> 58.6, the prompt the same. Q38_HIST_PROMPT=1: a prompt's rows counted too */
static int q38_hist_prompt(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_HIST_PROMPT"); on = e && *e == '1'; }
    return on;
}
static void q38cc_lm_books_after(Q38CChain *ch, Model *m, int i, int g0, int from, int to, int rows) {
    Cfg *c = &m->c; const int E = c->experts, K = c->topk;
    for (int c0 = from; c0 < to; c0 += rows) {
        const int n = to - c0 < rows ? to - c0 : rows;
        const int *idv = (const int *)cc_ptr(ch->lm_bkd) + (size_t)(c0 - g0) * K;
        if (q38_hist_prompt()) for (int s = 0; s < n; s++) rt_count(i, idv + s * K, K);
        if (!ch->own) { if (n > 1) qt_chain_count_rows(i, idv, n, K); else qt_chain_count(i, idv, K); }
        for (int j = 0; j < n * K; j++) if (idv[j] >= 0) {
            q38_ehit_mark(m, i, idv[j]);
            ch->routes++;
            if (ch->dm_res[(size_t)i * E + idv[j]] >= 2 && ch->dm_res[(size_t)i * E + idv[j]] != Q38CC_PEER) ch->pool_reads++;
            else if (!ch->dm_res[(size_t)i * E + idv[j]]) ch->host_misses++;
        }
        if (ch->own && ch->promo_rate > 0 && !ch->promo_partial) { q38cc_heat_ids(ch, m, i, n, idv); if (i == c->layers - 1) q38cc_heat_tick(ch, m, n); }
        ch->dn_where = Q38CC_DEV; ch->host_zero = 0;
    }
}
static int q38cc_lm_stop(Q38CChain *ch, int line, int layer) {
    q38cc_pa_miss_join(ch); ch->pa_mlayer = -1;
    if (ch->lm_stops++ < 4)
        fprintf(stderr, "[chain] qwen38: a prompt run layer by layer stopped at layer %d (line %d%s)\n", layer, line,
                cc_lost() ? "; the device lost to the chain" : ", the device alive");
    return -1;
}
static int q38cc_forward_lm_run(Model *m, Q38CChain *ch, const int *ids, int S, int pos_base, int nlogits,
                                float *hyper_h, int want_streams, float *logit, int rows) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, E = c->experts, V = c->vocab, K = c->topk;
    int half = c->rotary_dim / 2;
    ch->hyp = NULL; ch->hoff = 0;
    memset(ch->hns_tag, 0, sizeof ch->hns_tag); ch->hns_use = 0;
    const double t_pre = now_s();
    if (!q38cc_dm_begin(ch, m, rows)) { ch->lm_no[0]++; return cc_lost() ? -1 : 0; }
    if (!q38cc_lm_take(ch, m, rows)) { ch->lm_no[1]++; return 0; }   /* the pool's experts on the CPU (a short prompt's) */
    int hyb = 0;
    for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
    int SEG = (q38cc_lm_rows() / rows > 0 ? q38cc_lm_rows() / rows : 1) * rows, seg = S < SEG ? S : SEG;
    if (ch->lm_seg_low > 0 && ch->lm_seg_low < SEG) { SEG = ch->lm_seg_low; if (seg > SEG) seg = SEG; }
    /* a prompt longer than a segment borrows the arena's end (q38cc_lend): its streams and a group's scratch there */
    int lent = 0;
    /* or one whose segment the card's free memory refuses (the first such prompt halved its segment for good) */
    int floor_rows = seg;
    if (S <= seg && seg > 2 * rows && !cc_reserve(&ch->hyper_all, (size_t)seg * W * 4, CC_DEV)) {
        if (cc_lost()) return -1;
        floor_rows = (seg / 2 + rows - 1) / rows * rows;
    }
    if (q38cc_lend_on() && (S > seg || floor_rows < seg) && !q38cc_df(m) && ch->own && ch->ar_soff && !ch->lend_base && ch->dm_fmt >= 100 && cc_moe_cols_ready()) {
        /* half the arena, or a small one's all but the quarter GiB q38cc_lend leaves the experts: a 6 GiB card's
         * 1.09 GiB arena refused a 12564-token prompt, whose two segments then each copied their layers' experts to
         * the card and ran them a chunk's rows at a time */
        const size_t half = ch->ar_bytes / 2, most = ch->ar_bytes > ((size_t)272 << 20) ? ch->ar_bytes - ((size_t)272 << 20) : 0;
        size_t budget = half > most ? half : most; const size_t F = 4;
        if (ch->promo_swap && !hyb) {   /* beside the swaps: what their spare places cover (q38cc_lend_cover) */
            for (int t = 0; ch->npend && t < 1000; t++) { cc_finish(); if (!q38cc_promote_settle(ch, m)) return cc_lost() ? -1 : 0; }
            const size_t cover = q38cc_lend_cover(ch, m);
            if (cover < budget && !g_q38_gguf) budget = cover;
        }
        int rs = (S + rows - 1) / rows * rows, G = 0, wide = 0; size_t need = 0, o[8];
        /* the last: the backend's float16 copies of a group's rows and hidden rows (hcm_moe's scratch), which the card's
         * free memory missed by a few MiB on an 8 GB card with a 4-bit cache (cc_moe_scratch_lend) */
        if (rs > Q38CC_LEND_SEG / rows * rows) rs = Q38CC_LEND_SEG / rows * rows;
        for (; rs > floor_rows; rs = (rs / 2 + rows - 1) / rows * rows) {   /* the longest segment, its largest group */
            G = q38cc_lend_group() / rows > 1 ? q38cc_lend_group() / rows * rows : 2 * rows;
            if (G > rs) G = rs;
            for (;; G = (G / 2 + rows - 1) / rows * rows) {
                const size_t sz[8] = {(size_t)rs * W * F, (size_t)G * H * F, (size_t)G * H * F, (size_t)G * c->hc_count * F, (size_t)G * K * F,
                                      (size_t)G * K * F, cc_moe_hid_floats(G, K, 256, c->inter, E) * F,
                                      ((size_t)G * H + (size_t)G * K * c->inter) * 2 + 256};
                need = 0;
                for (int q = 0; q < 8; q++) { o[q] = need; need += (sz[q] + 255) / 256 * 256; }
                if (need <= budget || G <= 2 * rows) break;
            }
            if (need <= budget) break;
        }
        if (hyb && q38cc_route_once_on() && rs > floor_rows && need <= budget && G < rs) {
            /* the segment's mixed rows, injections and routes (mg_wide) where the budget has room for them too */
            const size_t sz[8] = {(size_t)rs * W * F, (size_t)rs * H * F, (size_t)G * H * F, (size_t)rs * c->hc_count * F, (size_t)rs * K * F,
                                  (size_t)rs * K * F, cc_moe_hid_floats(G, K, 256, c->inter, E) * F,
                                  ((size_t)G * H + (size_t)G * K * c->inter) * 2 + 256};
            size_t nw = 0, ow[8];
            for (int q = 0; q < 8; q++) { ow[q] = nw; nw += (sz[q] + 255) / 256 * 256; }
            if (nw <= budget) { wide = 1; need = nw; memcpy(o, ow, sizeof o); }
        }
        /* No longer segment fits (a 6 GiB card's arena, 0.63 GiB once the mirrors grew, against 0.41 GiB of streams):
         * the loan of a group's scratch alone, the segments and their streams as the card has them. Its layers'
         * routed experts then run a group's rows a call and not two chunks' (1000 calls of 502 rows, each decoding
         * its experts' weights again). */
        int gonly = 0;
        if (!(rs > floor_rows && need <= budget) && seg > 2 * rows) {
            G = q38cc_lend_group() / rows > 1 ? q38cc_lend_group() / rows * rows : 2 * rows;
            if (G > seg) G = seg / rows * rows;
            for (; G > 2 * rows; G = (G / 2 + rows - 1) / rows * rows) {
                const size_t sz[8] = {0, (size_t)G * H * F, (size_t)G * H * F, (size_t)G * c->hc_count * F, (size_t)G * K * F,
                                      (size_t)G * K * F, cc_moe_hid_floats(G, K, 256, c->inter, E) * F,
                                      ((size_t)G * H + (size_t)G * K * c->inter) * 2 + 256};
                need = 0;
                for (int q = 0; q < 8; q++) { o[q] = need; need += (sz[q] + 255) / 256 * 256; }
                if (need <= budget / 2) { gonly = 1; break; }   /* half the budget: the residents that stay serve the prompt's rows */
            }
        }
        if (!gonly && !(rs > floor_rows && need <= budget)) (void)q38cc_lend_no(ch, 5, "neither a longer segment nor a group's scratch fits what the arena lends");
        char *base = gonly || (rs > floor_rows && need <= budget) ? q38cc_lend(ch, m, need) : NULL;
        if (base && gonly) {
            cc_finish();
            cc_free(ch->mg_x); cc_free(ch->mg_y); cc_free(ch->mg_inj); cc_free(ch->mg_ids); cc_free(ch->mg_w); cc_free(ch->mg_hid);
            ch->mg_x = cc_buf_view(base + o[1], o[2] - o[1]);
            ch->mg_y = cc_buf_view(base + o[2], o[3] - o[2]); ch->mg_inj = cc_buf_view(base + o[3], o[4] - o[3]);
            ch->mg_ids = cc_buf_view(base + o[4], o[5] - o[4]); ch->mg_w = cc_buf_view(base + o[5], o[6] - o[5]);
            ch->mg_hid = cc_buf_view(base + o[6], o[7] - o[6]); ch->mg_cap = G;
            (void)cc_moe_scratch_lend(base + o[7], need - o[7]);
            if (!ch->mg_x || !ch->mg_y || !ch->mg_inj || !ch->mg_ids || !ch->mg_w || !ch->mg_hid) return cc_lost() ? -1 : 0;
            if (!q38cc_dm_begin(ch, m, rows)) return cc_lost() ? -1 : 0;   /* the tables without the residents that went */
            if (!q38cc_lm_take(ch, m, rows)) return 0;
            hyb = 0;
            for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
            ch->lend_groups++;
        } else if (base) {
            cc_finish();
            cc_free(ch->hyper_all); cc_free(ch->mg_x); cc_free(ch->mg_y); cc_free(ch->mg_inj); cc_free(ch->mg_ids); cc_free(ch->mg_w);
            cc_free(ch->mg_hid);
            ch->hyper_all = cc_buf_view(base + o[0], o[1] - o[0]); ch->mg_x = cc_buf_view(base + o[1], o[2] - o[1]);
            ch->mg_y = cc_buf_view(base + o[2], o[3] - o[2]); ch->mg_inj = cc_buf_view(base + o[3], o[4] - o[3]);
            ch->mg_ids = cc_buf_view(base + o[4], o[5] - o[4]); ch->mg_w = cc_buf_view(base + o[5], o[6] - o[5]);
            ch->mg_hid = cc_buf_view(base + o[6], o[7] - o[6]); ch->mg_cap = G; ch->mg_wide = wide;
            (void)cc_moe_scratch_lend(base + o[7], need - o[7]);
            if (!ch->hyper_all || !ch->mg_x || !ch->mg_y || !ch->mg_inj || !ch->mg_ids || !ch->mg_w || !ch->mg_hid) return cc_lost() ? -1 : 0;
            if (!q38cc_dm_begin(ch, m, rows)) return cc_lost() ? -1 : 0;   /* the tables without the residents that went */
            if (!q38cc_lm_take(ch, m, rows)) return 0;
            hyb = 0;
            for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
            SEG = seg = rs; lent = 1; ch->lend_rows += (unsigned long long)S;
        } else if (ch->lend_base) return cc_lost() ? -1 : 0;   /* lent and its tables refused */
    }
    /* A few hybrid layers (a block of the pool's loan given back, its experts the host's): the staging had the
     * framed layers' pools, as a chunk by chunk prompt wants, and Q38_LM_HYBRID wants it the hybrid layers' misses
     * with every pool staged once a segment. The table again that way for this prompt (lm_mshyb): a 12564-token
     * prompt on 7.4 GiB of free VRAM, 71 experts given back, went chunk by chunk, 4.7 -> 42-58 s. */
    if (hyb && ch->dm_frn && !ch->lm_mshyb && q38cc_ms_on()) {
        int fr = 0;
        for (int i = 0; i < L; i++) fr |= ch->dm_frn[i] > 0;
        if (fr) {
            ch->lm_mshyb = 1; ch->stage_dirty = 1;
            if (!q38cc_dm_begin(ch, m, rows)) return cc_lost() ? -1 : 0;
            if (!q38cc_lm_take(ch, m, rows)) return 0;
            hyb = 0;
            for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
        }
    }
    if (hyb && !q38cc_lmh_ok(ch, m, seg)) { ch->lm_no[2]++; return cc_lost() ? -1 : 0; }   /* a hybrid layer: the chunks' host steps */
    int nlast = 0;   /* the rows of the last chunk: each layer's routes in dm_idsd are its */
    /* the segment's streams (32 KiB a row): where the card has no room for them the segment halves, down to two
     * chunks, and the prompt still goes layer by layer -- a layer's pooled experts copied once a segment, not once a
     * chunk. It used to go chunk by chunk from the first refusal (an 8192-row segment's 256 MiB beside a card full of
     * experts) */
    const int seg_was = seg, low_was = ch->lm_seg_low;
    while (!lent && !cc_reserve(&ch->hyper_all, (size_t)seg * W * 4, CC_DEV)) {
        if (cc_lost()) return -1;
        if (!ch->lm_seg_asked) { size_t fr = 0, tt = 0; (void)coli_cuda_mem_info(ch->dev, &fr, &tt); ch->lm_seg_free = fr; ch->lm_seg_asked = (size_t)seg * W * 4; }
        const int lower = (seg / 2 + rows - 1) / rows * rows;
        /* A card with no room for Q38CC_LM_MAPPED_ROWS rows of streams (a 4 GB one, its K/V mirrors grown for the
         * prompt): the segment's streams in page-locked RAM the card reads and writes over the bus, the prompt in one
         * segment of up to Q38CC_LEND_SEG rows. Segments of a few hundred rows read each layer's experts from the pool
         * and the file once a segment: a 12564-token prompt on 3.8 GB of free VRAM did not end in 30 minutes; the
         * streams over the bus are 0.2 GB a layer of it. COLI_CUDA_CHAIN_LM_MAPPED=0: the halving alone. */
        if ((seg <= 2 * rows || lower < Q38CC_LM_MAPPED_ROWS) && q38cc_lm_mapped_on()) {
            int ms = (S + rows - 1) / rows * rows;
            const int top = (compat_mem_available_gb() >= 3.0 ? Q38CC_LEND_SEG : seg_was) / rows * rows;
            if (ms > top) ms = top;
            if (ms >= seg && cc_reserve(&ch->hyper_all, (size_t)ms * W * 4, CC_DOWN)) {
                SEG = seg = ms; ch->lm_seg_low = low_was; ch->lm_mapped++; ch->lm_mapped_rows += (unsigned long long)S;
                if (hyb && !q38cc_lmh_ok(ch, m, seg)) { ch->lm_no[2]++; return cc_lost() ? -1 : 0; }   /* the routes of the longer segment */
                break;
            }
            if (cc_lost()) return -1;
        }
        if (seg <= 2 * rows) { ch->lm_no[3]++; return 0; }
        seg = lower;
        SEG = ch->lm_seg_low = seg;
    }
    float *cs_all = half ? malloc((size_t)S * half * 2 * sizeof(float)) : NULL;   /* every row's angles, once */
    if (half && !cs_all) return 0;
    if (half) {   /* each row's on the team: one core took 25 ms of a 16384-row segment with the card idle (an 88K-token prompt) */
        const float *den = q38cc_rope_den(c, half);
        #pragma omp parallel for schedule(static) if (S >= 512)
        for (int r = 0; r < S; r++) for (int j = 0; j < half; j++) {
            float ang = q38_rope_at(m, pos_base + r, j) / (j < 256 ? den[j] : powf(c->theta, (float)(2 * j) / c->rotary_dim));
            cs_all[((size_t)r * half + j) * 2] = cosf(ang); cs_all[((size_t)r * half + j) * 2 + 1] = sinf(ang);
        }
    }
    /* the first pass's frame in flight (q38cc_lm_pipe_on): the second banks at the first banks' sizes; not with the
     * drafter (its taps and mixes read a chunk's rows between frames) or a chain without marks */
    CcBuf *const cs0 = ch->cs, *const pcs0 = ch->pcs, *const kvd0 = ch->kvd;
    const int pipe = q38cc_lm_pipe_on() && !q38cc_df(m) && cc_mark_ready() && cs0 && pcs0 && kvd0 && S > rows &&
                     cc_reserve(&ch->cs2, cc_bytes(cs0), CC_UP) && cc_reserve(&ch->pcs2, cc_bytes(pcs0), CC_UP) &&
                     cc_reserve(&ch->kvd2, cc_bytes(kvd0), CC_DOWN);
    if (pipe) ch->lm_pipe++;
    /* the PLE layer's rows in two banks of emb by the chunk's parity too, as the reference engine's prompt reads the next
     * chunk's PLE rows while the card runs this one: the host computes a chunk's rows and writes them while the chunk
     * before runs, where it waited for that chunk first (an RTX PRO 4000 sat 2.5 ms idle at each 2048-row chunk of an
     * 88k-token prompt). COLI_CUDA_LM_PLE_BANKS=0: one bank, the wait */
    CcBuf *const emb0 = ch->emb;
    static int ple_banks = -1;
    if (ple_banks < 0) { const char *e = getenv("COLI_CUDA_LM_PLE_BANKS"); ple_banks = !(e && *e == '0'); }
    const int pe2 = pipe && ple_banks && emb0 && cc_reserve(&ch->emb2, cc_bytes(emb0), CC_UP);
    ch->lm_pre_ms += (now_s() - t_pre) * 1e3;
    for (int g0 = 0; g0 < S; g0 += SEG) {   /* a segment: its rows' streams up, the first staged layer's copy */
        int gn = S - g0 < SEG ? S - g0 : SEG;
        const double t_up = now_s();
        const int lazy = want_streams && g_q38cc_streams_lazy && q38cc_lazy_on() && g0 + gn >= S;   /* the last segment's streams stay */
        const int one = g_q38cc_hyper_one;   /* the rows' first stream only: the chain writes it into each */
        int up = q38cc_frame_begin(ch);
        /* BF16 streams where hyf holds a chunk's floats and nothing reads the streams as floats between the ops (the
         * drafter's taps); each chunk's rows written into hyf, then hyper_all's BF16 from them */
        if (ch->hyper_all && ch->h16) (void)cc_buf_half(ch->hyper_all, 0);
        ch->h16 = up && q38cc_hc_bf16_on() && !q38cc_df(m) && ch->hyper_all && cc_bytes(ch->hyper_all) >= (size_t)gn * W * 4 &&
                  cc_reserve(&ch->hyf, (size_t)rows * W * 4, CC_DEV) && cc_buf_half(ch->hyper_all, 1);
        if (ch->h16) {
            for (int r0 = 0; up && r0 < gn; r0 += rows) {
                const int nr = gn - r0 < rows ? gn - r0 : rows;
                const int wr = one > 1 ? cc_write_rep(ch->hyf, 0, (size_t)W, hyper_h + (size_t)(g0 + r0) * W, (size_t)W, (size_t)(W / one), nr, one)
                                       : cc_write(ch->hyf, 0, hyper_h + (size_t)(g0 + r0) * W, (size_t)nr * W * 4);
                up = wr > 0 && cc_copy_h16(ch->hyper_all, (size_t)r0 * W, ch->hyf, 0, (size_t)nr * W, 1);
            }
            ch->hc_bf16_segs++;
        } else if (up && one > 1) {
            int wr = cc_write_rep(ch->hyper_all, 0, (size_t)W, hyper_h + (size_t)g0 * W, (size_t)W, (size_t)(W / one), gn, one);
            if (wr < 0) {   /* the streams in mapped memory (COLI_CUDA_CHAIN_LM_MAPPED): the host writes the copies, no frame reading them */
                float *d = (float *)cc_ptr(ch->hyper_all);
                const size_t len = (size_t)(W / one);
                wr = d && cc_finish();
                for (int r = 0; wr > 0 && r < gn; r++)
                    for (int q = 0; q < one; q++) memcpy(d + (size_t)r * W + (size_t)q * len, hyper_h + (size_t)(g0 + r) * W, len * sizeof(float));
            }
            up = wr > 0;
        } else if (up) up = cc_write(ch->hyper_all, 0, hyper_h + (size_t)g0 * W, (size_t)gn * W * 4);
        if (!up ||
            !q38cc_push_state(ch, m, pos_base + g0) || !q38cc_stage_from(ch, m, 0)) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, -1); }
        ch->lm_up_ms += (now_s() - t_up) * 1e3;
        (void)q38cc_hns_seg(ch, m, gn);
        /* a layer's books after the next layer's first pass is on its way (q38cc_lm_books_late_on): bk_i's chunks from..to */
        int bk_i = -1, bk_from = 0, bk_to = 0; CcBuf *bk_buf = NULL;   /* bk_buf: the bank of lm_bkd with bk_i's routes */
        #define Q38CC_BOOKS_LATE() do { if (bk_i >= 0) { CcBuf *bk_now = ch->lm_bkd; ch->lm_bkd = bk_buf; \
            q38cc_lm_books_after(ch, m, bk_i, g0, bk_from, bk_to, rows); ch->lm_bkd = bk_now; ch->lm_async_layers++; bk_i = -1; } } while (0)
        for (int i = 0; i < L; i++) {
            /* a served prompt's STOP or CANCEL between two layers (prompt_break.h): 2, the caller
             * declines the step and q38_serve_prefill puts back the state it copied */
            if (coli_prompt_break()) { cc_finish(); Q38CC_BOOKS_LATE(); free(cs_all); return 2; }
            Layer *l = &m->L[i];
            /* the layer's attention (or DeltaNet) for every chunk first, then its experts for every
             * chunk: a chunk's experts read only its own rows, and the layer's copy over the bus runs
             * beside all of the first pass instead of the first chunk's attention alone (the
             * staging is free once the layer before read its weights). Each chunk takes the ops it
             * took, on the same values: the streams after the attention wait in hyper_all */
            const double ta = now_s();
            /* a hybrid layer's pooled experts on their way into the staging beside this first pass (q38cc_pa_issue) */
            ch->pa_layer = -1;
            if (hyb && (ch->dm_part[i] || q38cc_lmh_pooled(ch, m, i)) && (!q38cc_pa_issue(ch, m, i) || !q38cc_pa_miss_start(ch, m, i, gn))) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
            /* one chunk's frame in flight (pipe): chunk k's frame goes without a wait, its K/V rows go down after chunk
             * k + 1's is submitted, once chunk k's mark says it ran; the buffers the host writes or reads around a frame
             * (the angles cs, the pooled keys' pcs, the K/V rows kvd) in two banks by the chunk's parity, the PLE layer's
             * chunk (its rows the host writes into emb) after the one in flight ran. The ops and their values are the
             * same: only where the host waits moves (an RTX PRO 4000 sat 0.74 ms idle after each of a 10.6K-token
             * prompt's 491 waits) */
            int pend = -1, pend_n = 0, pend_pb = 0;   /* the chunk in flight: its bank, its rows, its first position */
            #define Q38CC_LM_DRAIN() do { if (pend >= 0) { \
                CcBuf *kv_now = ch->kvd; \
                if (!cc_mark(pend, 1)) { ch->cs = cs0; ch->pcs = pcs0; ch->kvd = kvd0; ch->emb = emb0; free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); } \
                ch->kvd = pend ? ch->kvd2 : kvd0; q38cc_kv_down(ch, m, i, pend_n, pend_pb); ch->kvd = kv_now; pend = -1; } } while (0)
            for (int c0 = g0, k = 0; c0 < g0 + gn; c0 += rows, k++) {
                int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows, pb = pos_base + c0;
                if (pipe) {
                    if (i == c->ple_layer && !pe2) Q38CC_LM_DRAIN();
                    ch->cs = k & 1 ? ch->cs2 : cs0; ch->pcs = k & 1 ? ch->pcs2 : pcs0; ch->kvd = k & 1 ? ch->kvd2 : kvd0;
                    if (pe2) ch->emb = k & 1 ? ch->emb2 : emb0;
                }
                if (!q38cc_frame_begin(ch)) { ch->cs = cs0; ch->pcs = pcs0; ch->kvd = kvd0; ch->emb = emb0; free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                ch->csd_n = 0;
                if (half) memcpy(cc_ptr(ch->cs), cs_all + (size_t)c0 * half * 2, (size_t)n * half * 2 * sizeof(float));
                ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;   /* the chunk's streams where they wait, in place */
                int ok = 1;
                /* Q38_LM_PROF=1: the first passes' device time by part, each waited for (no frame in flight then) */
                const int prof = q38cc_lm_prof();
                double tp = prof ? (cc_finish(), now_s()) : 0;
                #define Q38CC_LM_MARK(k) do { if (prof) { cc_finish(); const double tn = now_s(); ch->lm_prof_ms[k] += (tn - tp) * 1e3; tp = tn; } } while (0)
                if (ok && i == c->ple_layer) { q38cc_ple_rows(m, ids, c0, n, ch->host_emb); ok = q38cc_ple(ch, m, n, c0, 0); }
                Q38CC_LM_MARK(0);
                ok = ok && q38cc_gr_read(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a);
                if (ok) q38cc_df_mix(m, ch, i, n, c0 - g0);
                Q38CC_LM_MARK(1);
                ok = ok && (c->is_attn[i] ? q38cc_attention(ch, m, l, i, n, pb) : q38cc_deltanet(ch, m, l, i, n, c0, 0));
                Q38CC_LM_MARK(c->is_attn[i] ? 2 : 3);
                ok = ok && q38cc_lm_attn_apply(ch, m, i, n);
                Q38CC_LM_MARK(4);
                double t0 = now_s();
                ok = ok && cc_submit(!pipe) && (!pipe || cc_mark(k & 1, 0));
                if (ok && pipe) Q38CC_LM_DRAIN();   /* the chunk before this one: ran by now, or waited for here */
                m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
                if (!ok) { ch->cs = cs0; ch->pcs = pcs0; ch->kvd = kvd0; ch->emb = emb0; free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                if (pipe) { pend = k & 1; pend_n = n; pend_pb = pb; }
                else q38cc_kv_down(ch, m, i, n, pb);
                if (!q38cc_pa_miss_poll(ch, m)) { ch->cs = cs0; ch->pcs = pcs0; ch->kvd = kvd0; ch->emb = emb0; free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            }
            /* books late: the last chunk's wait (and its K/V rows down) and the layer before's books once this layer's
             * expert pass is on its way too, the card running it meanwhile (lm_bkd in two banks by then) */
            const int late_dr = pipe && q38cc_lm_books_late_on() && !(hyb && (ch->dm_part[i] || q38cc_lmh_pooled(ch, m, i)));
            if (pipe && !late_dr) {
                const double t0 = now_s();
                Q38CC_LM_DRAIN();
                ch->wait_ms += (now_s() - t0) * 1e3;
                Q38CC_BOOKS_LATE();   /* the layer before's experts ran before this pass's last chunk; lm_bkd still theirs */
            }
            if (pipe) { ch->cs = cs0; ch->pcs = pcs0; ch->kvd = kvd0; ch->emb = emb0; }
            ch->lm_attn_ms += (now_s() - ta) * 1e3;
            const double tm = now_s();
            const int hyb_i = hyb && (ch->dm_part[i] || q38cc_lmh_pooled(ch, m, i));   /* Q38_LM_HYBRID: its routes first, its misses (and its pooled experts) staged once */
            /* in the loan a segment that is one group routes once: the hybrid layer's routes are the group's */
            const int pre_i = hyb_i && ch->mg_hid && gn > rows && (ch->mg_wide || q38cc_moe_group_rows(ch, m, g0, g0 + gn, rows) == gn);
            if (pre_i && ch->mg_wide) ch->mg_wide_layers++;
            if (hyb_i && !q38cc_lmh_routes(ch, m, l, i, g0, gn, rows, pre_i)) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
            const int full_i = hyb_i && ch->lmh_full;   /* Q38_LM_HYBRID_CARD: every expert of these rows on the card */
            if (full_i && !q38cc_lmh_table(ch, m, i, 1)) { q38cc_lmh_end(ch); free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
            const int host_i = hyb_i && !full_i;
            /* the group's chunks without a wait each (cc_submit(0)), their routes into lm_bkd for the books once the
             * layer's last frame is waited for: one wait a layer. Each chunk's frame waited for its own and the host
             * kept its books between, the card idle: an 88K prompt on an 8 GB card, 172 waits a layer */
            /* the last layer too where its chunks' streams have the segment's buffer (q38cc_l1_seg_ok) */
            const int l1 = i == L - 1;
            if (l1) q38cc_l1_join(ch);   /* the segment before's copy out of hyps */
            if (bk_i >= 0) { CcBuf *t = ch->lm_bkd; ch->lm_bkd = ch->lm_bkd2; ch->lm_bkd2 = t; }   /* bk_i's routes stay in their bank */
            const int async_ok = q38cc_lm_async_on() && !host_i && !q38cc_lm_prof() && !q38cc_df(m) &&
                                 (!l1 || !want_streams || lazy || q38cc_l1_seg_ok(ch, (size_t)gn * W * 4)) &&
                                 cc_reserve(&ch->lm_bkd, (size_t)gn * K * sizeof(int), CC_DOWN);
            if (async_ok && l1) ch->l1_async++;
            /* the deferred chunks' rows from..to of the last layer: their streams to the caller, the last chunk's rows */
            #define Q38CC_L1_FLUSH(from, to) do { if (l1 && (to) > (from)) { \
                if (want_streams && !lazy) q38cc_l1_start(ch, hyper_h + (size_t)(from) * W, (const float *)cc_ptr(ch->hyps) + (size_t)((from) - g0) * W, (to) - (from), W); \
                if (want_streams && lazy && (from) <= S - 1 && S - 1 < (to)) memcpy(hyper_h + (size_t)(S - 1) * W, cc_ptr(ch->hypd), (size_t)W * 4); \
                nlast = (to) - ((to) - 1 - (from)) / rows * rows - (from); } } while (0)
            int n_def = 0, def_from = g0;
            for (int c0 = g0, gs = g0, ge = g0; c0 < g0 + gn; c0 += rows) {
                int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows;
                if (c0 >= ge) {   /* the next chunks' routed experts in one call (q38cc_moe_group_rows), or this chunk's alone */
                    const int G = host_i ? 0 : q38cc_moe_group_rows(ch, m, c0, g0 + gn, rows);
                    gs = c0; ge = G > 0 ? c0 + G : c0;
                    if (G > 0 && !q38cc_moe_group(ch, m, l, i, c0, g0, G, rows, c0 == g0, c0 + G >= g0 + gn, pre_i && full_i && (G == gn || ch->mg_wide))) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                }
                if (!q38cc_frame_begin(ch)) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;
                int ok = 1;
                const int prof = q38cc_lm_prof();
                double tp = prof ? (cc_finish(), now_s()) : 0;
                /* the apply reads the group's sums where they are, in mg_y (Q38_LM_SUMS_IN_PLACE=0: copied into dm_y first) */
                static int sip = -1;
                if (sip < 0) { const char *e = getenv("Q38_LM_SUMS_IN_PLACE"); sip = !(e && *e == '0'); }
                const int gy = c0 < ge && sip;
                if (c0 < ge) ok = ok && q38cc_moe_group_take(ch, m, l, i, ch->mg_wide ? c0 - g0 : c0 - gs, c0 - gs, n, !gy);
                else if (host_i) ok = ok && q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) && q38cc_lmh_chunk(ch, m, l, i, n);
                else ok = ok && q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                          q38cc_dm_layer_lm(ch, m, l, i, n, c0 == g0, c0 + n >= g0 + gn);
                if (prof) { cc_finish(); const double tn = now_s(); ch->lm_prof_ms[7] += (tn - tp) * 1e3; tp = tn; }
                ok = ok && q38cc_lm_moe_apply(ch, m, i, n, gy ? ch->mg_y : ch->dm_y, gy ? (size_t)(c0 - gs) * c->hidden : 0);
                if (prof) { cc_finish(); const double tn = now_s(); ch->lm_prof_ms[8] += (tn - tp) * 1e3; tp = tn; }
                if (ok) q38cc_df_tap(m, ch, i, n, c0 - g0);
                /* the streams down (q38cc_forward reserved hypd): a lazy segment's last row only */
                const int last_in = c0 <= S - 1 && S - 1 < c0 + n;
                const int def = async_ok && c0 < ge;   /* this chunk without its own wait */
                if (ok && want_streams && i == L - 1 && !lazy)   /* BF16 streams: back into floats */
                    ok = def ? (ch->h16 ? cc_copy_h16(ch->hyps, (size_t)(c0 - g0) * W, ch->hyper_all, (size_t)(c0 - g0) * W, (size_t)n * W, 0)
                                        : cc_copy(ch->hyps, (size_t)(c0 - g0) * W, ch->hyper_all, (size_t)(c0 - g0) * W, (size_t)n * W))
                             : (ch->h16 ? cc_copy_h16(ch->hypd, 0, ch->hyper_all, (size_t)(c0 - g0) * W, (size_t)n * W, 0)
                                        : cc_copy(ch->hypd, 0, ch->hyper_all, (size_t)(c0 - g0) * W, (size_t)n * W));
                if (ok && want_streams && i == L - 1 && lazy && last_in)
                    ok = ch->h16 ? cc_copy_h16(ch->hypd, 0, ch->hyper_all, (size_t)(S - 1 - g0) * W, (size_t)W, 0)
                                 : cc_copy(ch->hypd, 0, ch->hyper_all, (size_t)(S - 1 - g0) * W, (size_t)W);
                int lo0 = S - nlogits > c0 ? S - nlogits - c0 : 0, lo_n = n - lo0;
                if (ok && i == L - 1 && lo0 < n && c0 + n > S - nlogits) {
                    int dst = c0 + lo0 - (S - nlogits);
                    ok = q38cc_gr_read(ch, m, &m->final_gr, ch->o_fn, n, NULL) &&
                         cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)lo0 * H, ch->outd, (size_t)dst * V, lo_n);
                }
                double t0 = now_s();
                if (def) {
                    ok = ok && cc_copy(ch->lm_bkd, (size_t)(c0 - g0) * K, ch->dm_idsd, (size_t)i * ch->rows * K, (size_t)n * K) && cc_submit(0);
                    m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0;
                    if (!ok) { if (hyb_i) q38cc_lmh_end(ch); free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                    if (!n_def++) def_from = c0;
                    ch->lm_async_chunks++;
                    continue;
                }
                ok = ok && cc_submit(1);   /* the frame's stream: the next staged layer's copy goes on beside the next frames */
                m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
                if (!ok || (host_i && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) { if (hyb_i) q38cc_lmh_end(ch); free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                if (n_def) { q38cc_lm_books_after(ch, m, i, g0, def_from, c0, rows); Q38CC_L1_FLUSH(def_from, c0); n_def = 0; }   /* the frames before this one, done too */
                if (want_streams && i == L - 1 && !lazy) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);   /* the frame is done */
                if (want_streams && i == L - 1 && lazy && last_in) memcpy(hyper_h + (size_t)(S - 1) * W, cc_ptr(ch->hypd), (size_t)W * 4);
                if (prof) { const double tn = now_s(); ch->lm_prof_ms[9] += (tn - tp) * 1e3; tp = tn; }
                /* layer i's books for these rows (q38cc_dm_books' for one layer; its K/V rows went down after the first pass) */
                const int *idv = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
                double tb = prof ? now_s() : 0;
                #define Q38CC_BK(k) do { if (prof) { const double tn = now_s(); ch->lm_bk_ms[k] += (tn - tb) * 1e3; tb = tn; } } while (0)
                Q38CC_BK(0);
                if (q38_hist_prompt()) for (int s = 0; s < n; s++) rt_count(i, idv + s * K, K);
                Q38CC_BK(1);
                if (!ch->own) { if (n > 1) qt_chain_count_rows(i, idv, n, K); else qt_chain_count(i, idv, K); }   /* as q38cc_dm_books */
                Q38CC_BK(2);
                for (int j = 0; j < n * K; j++) if (idv[j] >= 0) {
                    q38_ehit_mark(m, i, idv[j]);
                    ch->routes++;
                    if (ch->dm_res[(size_t)i * E + idv[j]] >= 2 && ch->dm_res[(size_t)i * E + idv[j]] != Q38CC_PEER) ch->pool_reads++;
                    else if (!ch->dm_res[(size_t)i * E + idv[j]]) ch->host_misses++;
                }
                Q38CC_BK(3);
                /* not beside a pool that holds a part of the experts (promo_partial): a promotion's victim without a
                 * copy there is the host's from then on, read from the file, and a long prompt's rows outweigh the
                 * conversation's heat (12564 rows: the 150 tokens after them at 38 tok/s against 78 before) */
                if (ch->own && ch->promo_rate > 0 && !ch->promo_partial) { q38cc_heat_layer(ch, m, i, n); if (i == L - 1) q38cc_heat_tick(ch, m, n); }
                if (i == L - 1) nlast = n;
                ch->dn_where = Q38CC_DEV; ch->host_zero = 0;
                Q38CC_BK(4);
                if (prof) ch->lm_prof_ms[10] += (now_s() - tp) * 1e3;
            }
            if (late_dr) {   /* the expert pass on its way: the first pass's last chunk, then the layer before's books */
                const double t0 = now_s();
                Q38CC_LM_DRAIN();
                ch->wait_ms += (now_s() - t0) * 1e3;
                Q38CC_BOOKS_LATE();
            }
            #undef Q38CC_LM_DRAIN
            if (n_def && pipe && !hyb_i && i < L - 1 && q38cc_lm_books_late_on()) {   /* no wait: the next layer's first pass goes first */
                bk_i = i; bk_from = def_from; bk_to = g0 + gn; bk_buf = ch->lm_bkd;
                ch->dn_where = Q38CC_DEV; ch->host_zero = 0;   /* as the books leave them */
                ch->lm_books_late++;
            } else if (n_def) {   /* the layer's one wait, then the books of its chunks */
                const double t0 = now_s();
                if (!cc_finish()) { if (hyb_i) q38cc_lmh_end(ch); free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
                ch->wait_ms += (now_s() - t0) * 1e3;
                q38cc_lm_books_after(ch, m, i, g0, def_from, g0 + gn, rows);
                Q38CC_L1_FLUSH(def_from, g0 + gn);
                ch->lm_async_layers++;
            }
            #undef Q38CC_L1_FLUSH
            if (full_i && !q38cc_lmh_table(ch, m, i, 0)) { q38cc_lmh_end(ch); free(cs_all); return q38cc_lm_stop(ch, __LINE__, i); }
            if (hyb_i) q38cc_lmh_end(ch);
            if (!host_i) ch->lm_moe_ms += (now_s() - tm) * 1e3;
        }
        Q38CC_BOOKS_LATE();
        #undef Q38CC_BOOKS_LATE
        if (q38cc_df(m)) {   /* the segment's rows into the drafter's cache */
            if (!q38cc_frame_begin(ch)) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, -1); }
            ch->hyp = NULL; ch->hoff = 0;
            q38cc_df_ctx(m, gn, pos_base + g0);
            if (!cc_submit(0)) { free(cs_all); return q38cc_lm_stop(ch, __LINE__, -1); }
        }
    }
    free(cs_all);
    const double t_post = now_s();
    if (!cc_finish()) return -1;
    const double t_pick = now_s();
    ch->lm_fin_ms += (t_pick - t_post) * 1e3;
    if (ch->own && ch->promo_rate > 0 && nlast > 0 && q38cc_prompt_promote_on()) {   /* the picks chunk by chunk ran after each chunk */
        memset(ch->dm_ran, 1, (size_t)L);
        /* each expert once a call (Q38_LM_PICK_ONCE): the same routes each call, an expert as many times as its rows route
         * to it, each a draw of 64 slots (an 88k-token prompt on an 8 GB card: 1.7 s of the host's after its last layer) */
        ch->pk_once = q38cc_pick_once_on();
        for (int k = 0; k < (S + rows - 1) / rows; k++) q38cc_promote_pick(ch, m, nlast);
        ch->pk_once = 0;
    }
    ch->lm_pick_ms += (now_s() - t_pick) * 1e3;
    memcpy(logit, cc_ptr(ch->outd), (size_t)nlogits * V * sizeof(float));
    if (want_streams && g_q38cc_streams_lazy && q38cc_lazy_on() && ch->h16) {   /* BF16 streams: the rows that wait, floats */
        const int g0 = (S - 1) / SEG * SEG;
        CcBuf *f = NULL;
        if (!q38cc_frame_begin(ch) || !cc_reserve(&f, (size_t)(S - g0) * W * 4, CC_DEV) ||
            !cc_copy_h16(f, 0, ch->hyper_all, 0, (size_t)(S - g0) * W, 0) || !cc_submit(1)) { cc_free(f); return q38cc_lm_stop(ch, __LINE__, -1); }
        (void)cc_buf_half(ch->hyper_all, 0);
        cc_free(ch->hyper_all); ch->hyper_all = f; ch->h16 = 0;
    }
    if (want_streams && g_q38cc_streams_lazy && q38cc_lazy_on()) {   /* the last segment's rows wait in hyper_all */
        const int g0 = (S - 1) / SEG * SEG;
        ch->lz_h = hyper_h + (size_t)g0 * W; ch->lz_n = S - g0;
        ch->lazy_prompts++;
    }
    ch->lm_forwards++;
    if (ch->lm_tab != ch->dm_tabb) ch->lm_resident++;
    if (hyb) ch->lmh_prompts++;
    ch->lm_post_ms += (now_s() - t_post) * 1e3;
    return 1;
}

/* ---- a prompt chunk in two lanes --------------------------------------------------------
 * A short prompt's chunk with the pool's slots on the CPU (q38cc_pc_step) left the card waiting
 * at every layer for the host's share of the routed experts: the next layer reads this one's
 * sum. Split in two lanes (the chunk's first rows and the rest), the device records a lane's
 * layer up to its own experts, then the other lane's, then each lane's sum once the host served
 * it, and the next layer's ops of a lane right after that lane's sum: while the host computes
 * lane A's slots of layer i the card runs lane B's layer i, and while it computes B's the card
 * runs A's sum and A's layer i + 1. Each lane's rows take the ops a chunk of its rows would (a
 * DeltaNet's or an attention's state and the PLE's ring see A's rows, then B's), each in its own
 * buffers (Q38CC_LANE_BUFS); COLI_CUDA_CHAIN_LANES=0 keeps one lane. */
#define Q38CC_LANE_ROWS 384   /* COLI_CUDA_CHAIN_LANES unset: a chunk of this many rows or more */
static int q38cc_lanes_min(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_LANES");
        n = e && *e ? atoi(e) : Q38CC_LANE_ROWS;
        if (n < 0) n = 0;
        if (n > 0 && n < 32) n = 32;   /* each lane a tile of rows at least */
    }
    return n;
}
static int q38cc_lanes_on(void) { return q38cc_lanes_min() > 0; }
/* lane k's buffers in (0: the chunk's first rows, 1: the rest) */
static void q38cc_lane_use(Q38CChain *ch, int k) {
    if (ch->lane_cur == k) return;
#define Q38CC_LS(f) { CcBuf *t = ch->f; ch->f = ch->lane2.f; ch->lane2.f = t; }
    Q38CC_LANE_BUFS(Q38CC_LS)
#undef Q38CC_LS
    float *t = ch->host_routed; ch->host_routed = ch->lane2.host_routed; ch->lane2.host_routed = t;
    t = ch->host_emb; ch->host_emb = ch->lane2.host_emb; ch->lane2.host_emb = t;
    int r = ch->rows; ch->rows = ch->lane2.rows; ch->lane2.rows = r;
    ch->lane_cur = k;
}
/* the first lane's rows of a chunk of n: half, on a multiple of 16 */
static int q38cc_lane_split(int n) { int a = (n / 2 + 15) / 16 * 16; return a < n ? a : n / 2; }
/* whether a chunk of n rows can have its second lane's buffers (the first lane's are the chain's
 * own): they are there, or within the rows the chain's reserve counted (q38cc_reserve_bytes,
 * COLI_CUDA_CHAIN_ROWS of them), else where the card has their bytes and half a GiB besides (the
 * tier's allowance keeps a GiB of the card out of its own). With a GiB besides, after a long prompt
 * had the chain's rows at 2048, a 585-token prompt found 1.1-1.4 GB free (unsloth's UD-IQ2_XS on an
 * RTX PRO 4000) and ran in one lane with every pooled slot on the CPU: 320-353 tok/s against
 * 541 in two (UD-Q2_0: 376-392 against 681) */
static int q38cc_lane_fits(Q38CChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int H = c->hidden;
    const int nb = n - q38cc_lane_split(n), rb = ch->lane2.rows > nb ? ch->lane2.rows : nb;
    if ((long long)ch->rows + rb <= q38cc_rows_for_card(ch->dev) || rb <= ch->lane2.rows) return 1;
    const size_t K = (size_t)c->topk, cap = (size_t)(m->kv_cap > 0 ? m->kv_cap : 1);
    const size_t per = (q38cc_row_floats(c, cap) + K * ((size_t)c->inter + (size_t)H) + (size_t)H + 2 * (size_t)c->layers * K) * 4;
    size_t fr = 0, tot = 0;
    return coli_cuda_mem_info(ch->dev, &fr, &tot) && fr >= (size_t)(rb - ch->lane2.rows) * per + ((size_t)1 << 29);
}
static int q38cc_lane_ready(Q38CChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int H = c->hidden, Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    const int nb = n - q38cc_lane_split(n), rb = ch->lane2.rows > nb ? ch->lane2.rows : nb;
    if (!q38cc_lane_fits(ch, m, n)) return 0;
    q38cc_lane_use(ch, 1);
    ch->rows = rb;
    int ok = q38cc_bufs(ch, m, rb) && q38cc_dm_begin(ch, m, nb);
    if (ok && ch->lane_rows < rb) {
        float *hr = realloc(ch->host_routed, (size_t)rb * H * sizeof(float)), *he;
        if (hr) ch->host_routed = hr;
        he = hr ? realloc(ch->host_emb, (size_t)rb * Ep * sizeof(float)) : NULL;
        if (he) ch->host_emb = he;
        ok = hr && he;
        if (ok) ch->lane_rows = rb;
    }
    q38cc_lane_use(ch, 0);
    return ok;
}
/* lane k's layer i up to its routes and shared expert (*v: its host word, 0 none); pending: the layer before left its sum in dm_y */
static int q38cc_lane_a(Q38CChain *ch, Model *m, int i, int n, int c0, int pb, int pending, unsigned *v, int r0) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    int ok = !pending || q38cc_moe_apply(ch, m, n, ch->dm_y);
    if (ok && pending) q38cc_df_tap(m, ch, i - 1, n, r0);   /* DFlash2's drafter: layer i - 1's rows of this lane */
    if (ok && i == c->ple_layer) ok = q38cc_ple(ch, m, n, c0, 0);
    ok = ok && q38cc_gr_read(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a);
    if (ok) q38cc_df_mix(m, ch, i, n, r0);
    ok = ok && (c->is_attn[i] ? q38cc_attention(ch, m, l, i, n, pb) : q38cc_deltanet(ch, m, l, i, n, c0, 0));
    ok = ok && q38cc_gr_apply(ch, m, ch->inj_a, n);
    ok = ok && q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m);
    ch->dm_ran[i] = 1;
    return ok && q38cc_dm_route(ch, m, l, i, n, v, NULL, 0, NULL);
}
/* both lanes' slots of layer i on the device in one call (lane A's buffers in): lane B's rows,
 * routes and weights after lane A's in A's buffers, the experts' weights read once for the chunk */
static int q38cc_lane_card(Q38CChain *ch, Model *m, int i, int na, int nb) {
    Cfg *c = &m->c; int H = c->hidden, K = c->topk;
    const Q38CCLane *b = &ch->lane2;
    const size_t io = (size_t)i * ch->rows * K, ib = (size_t)i * b->rows * K;   /* layer i's routes in each lane's layout */
    const int st = ch->ls_i == i && ch->ls_n > 0;   /* its staged experts' entries in the table for the call, then back */
    int ok = cc_copy(ch->mixed, (size_t)na * H, b->mixed, 0, (size_t)nb * H) && cc_copy(ch->dm_ids, io + (size_t)na * K, b->dm_ids, ib, (size_t)nb * K) &&
             cc_copy(ch->dm_w, io + (size_t)na * K, b->dm_w, ib, (size_t)nb * K);
    ok = ok && (!st || (cc_fetch_wait() && cc_copy_regions(ch->dm_tabd, ch->ls_ent, ch->ls_rg, ch->ls_n)));
    ok = ok && q38cc_dm_card(ch, m, i, na + nb);
    return ok && (!st || (cc_copy_regions(ch->dm_tabd, ch->ls_ent, ch->ls_rg + ch->ls_cap, ch->ls_n) && cc_fetch_done()));
}
/* Lane A's routes of layer i down, the layer's pooled experts it routes at least twice (the
 * most routed first, up to COLI_CUDA_CHAIN_LANE_STAGE, 0 none) go over the bus into the
 * staging (dm_stage) on the copy stream while the card runs lane B's layer, and the chunk's
 * call of the device's slots (q38cc_lane_card) holds them; the host's serves of both lanes
 * leave them out. A prompt's pooled slots gather on few experts (a 470-token prompt's, two
 * thirds on experts with 16 or more of them) and an expert's copy (1.44 MiB at 12.9 GB/s on
 * an RTX PRO 4000) costs a few of its slots on the CPU. */
static int q38cc_lane_stage_cap(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LANE_STAGE"); n = e && *e ? atoi(e) : 24; if (n < 0) n = 0; }
    return n;
}
static int q38cc_lane_stage(Q38CChain *ch, Model *m, int i, int na) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    for (int j = 0; j < ch->ls_n; j++) ch->ls_mark[ch->ls_e[j]] = 0;
    ch->ls_n = 0; ch->ls_i = -1;
    int cap = q38cc_lane_stage_cap(); if (cap > q38cc_stage_cap(ch, i)) cap = q38cc_stage_cap(ch, i);
    int64_t gb, db;
    if (cap <= 0 || !ch->dm_stage || !ch->pool_of || !cc_fetch_ready() || !q38cc_pool_types(m, i, &gb, &db)) return 1;
    if (ch->ls_cap < cap) {
        free(ch->ls_cnt); free(ch->ls_e); free(ch->ls_cand); free(ch->ls_mark); free(ch->ls_fr); free(ch->ls_rg);
        ch->ls_cnt = calloc((size_t)E, sizeof(int)); ch->ls_e = malloc((size_t)cap * sizeof(int)); ch->ls_cand = malloc((size_t)E * sizeof(int));
        ch->ls_mark = calloc((size_t)E, 1); ch->ls_fr = malloc((size_t)cap * sizeof(CcFetch)); ch->ls_rg = malloc((size_t)2 * cap * sizeof(CcRegion));
        ch->ls_cap = 0;
        if (!ch->ls_cnt || !ch->ls_e || !ch->ls_cand || !ch->ls_mark || !ch->ls_fr || !ch->ls_rg ||
            !cc_reserve(&ch->ls_ent, (size_t)(cap + 1) * sizeof(CcExpert), CC_UP)) return 1;   /* no staging: the CPU serves them */
        memset((CcExpert *)cc_ptr(ch->ls_ent) + cap, 0, sizeof(CcExpert));   /* the entry a pooled expert has in the decode table */
        ch->ls_cap = cap;
    }
    const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    const int *po = ch->pool_of + (size_t)i * E;
    int *cnt = ch->ls_cnt, *cand = ch->ls_cand, nc = 0;
    for (int a = 0; a < na * K; a++) {
        const int e = ids[a];
        if (e >= 0 && e < E && res[e] >= 2 && po[e] >= 0 && !(ch->dm_tdb && ch->dm_tdb[(size_t)i * E + e]) && cnt[e]++ == 1) cand[nc++] = e;   /* its second slot; the bus's share is the device's already */
    }
    int h = 0;
    for (int q = 0; q < nc && h < cap; q++) {   /* the most routed first: a selection over few */
        int best = q;
        for (int r = q + 1; r < nc; r++) if (cnt[cand[r]] > cnt[cand[best]] || (cnt[cand[r]] == cnt[cand[best]] && cand[r] < cand[best])) best = r;
        int t = cand[q]; cand[q] = cand[best]; cand[best] = t;
        ch->ls_e[h++] = cand[q];
    }
    for (int q = 0; q < nc; q++) cnt[cand[q]] = 0;
    for (int a = 0; a < na * K; a++) { const int e = ids[a]; if (e >= 0 && e < E) cnt[e] = 0; }
    if (!h) return 1;
    const size_t st = q38cc_lstride(ch, i), span = 2 * Q38CC_PAD(gb) + (size_t)db, EW = sizeof(CcExpert) / 4;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    CcExpert *ent = (CcExpert *)cc_ptr(ch->ls_ent);
    if (!base) return 1;
    for (int j = 0; j < h; j++) {
        const int e = ch->ls_e[j], ps = po[e];
        const char *g = base + (size_t)j * st;
        ch->ls_fr[j] = (CcFetch){q38cc_pool_hptr(ch, ps), (size_t)j * st, span};
        memset(&ent[j], 0, sizeof ent[j]);
        ent[j].g = g; ent[j].u = g + Q38CC_PAD(gb); ent[j].d = g + 2 * Q38CC_PAD(gb);
        const size_t dst = ((size_t)i * E + (size_t)e) * EW;
        ch->ls_rg[j] = (CcRegion){dst, (size_t)j * EW, EW};
        ch->ls_rg[ch->ls_cap + j] = (CcRegion){dst, (size_t)ch->ls_cap * EW, EW};
        ch->ls_mark[e] = 1;
    }
    ch->ls_n = h; ch->ls_i = i;
    ch->ls_experts += (unsigned long long)h; ch->ls_layers++;
    return cc_fetch(ch->dm_stage, ch->ls_fr, h);
}
/* the chunk [c0, c0 + n) in two lanes (the frame begun, the routed experts' table and buffers the
 * first lane's): 1 done, 0 lost; the logits, streams and mixed rows as q38cc_forward leaves them */
static int q38cc_chunk_lanes(Q38CChain *ch, Model *m, const int *ids, int c0, int n, int pb, int S, int nlogits,
                             float *hyper_h, int want_streams, float *mixed_h) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, V = c->vocab, half = c->rotary_dim / 2;
    const int na = q38cc_lane_split(n);
    const int cl[2] = {c0, c0 + na}, nl[2] = {na, n - na}, pl[2] = {pb, pb + na};
    int ok = 1;
    unsigned v[2] = {0, 0};
    for (int k = 0; k < 2 && ok; k++) {   /* each lane's rows: their angles, PLE rows and streams */
        q38cc_lane_use(ch, k);
        if (half) {
            const float *den = q38cc_rope_den(c, half);
            float *cs = (float *)cc_ptr(ch->cs); ch->csd_n = 0;
            for (int s = 0; s < nl[k]; s++) for (int j = 0; j < half; j++) {
                float ang = q38_rope_at(m, pl[k] + s, j) / (j < 256 ? den[j] : powf(c->theta, (float)(2 * j) / c->rotary_dim));
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        if (c->ple_layer >= 0 && c->ple_layer < L) q38cc_ple_rows(m, ids, cl[k], nl[k], ch->host_emb);
        ok = q38cc_hyper_in(ch, hyper_h + (size_t)cl[k] * W, nl[k], W, g_q38cc_hyper_one);
    }
    for (int k = 0; k < 2 && ok; k++) { q38cc_lane_use(ch, k); ok = q38cc_lane_a(ch, m, 0, nl[k], cl[k], pl[k], 0, &v[k], cl[k] - c0); }
    for (int i = 0; i < L && ok; i++)
        for (int k = 0; k < 2 && ok; k++) {
            q38cc_lane_use(ch, k);
            if (!k) {   /* lane A's routes down: its most routed pooled experts over the bus, then the chunk's slots on the card */
                if (v[0] && q38cc_lane_stage_cap() > 0) ok = q38cc_dm_wait(ch, i, v[0]) && q38cc_lane_stage(ch, m, i, nl[0]);
                ok = ok && q38cc_lane_card(ch, m, i, nl[0], nl[1]);
            }
            if (ok && v[k]) ok = q38cc_dm_serve(ch, m, i, nl[k], v[k]);   /* the device runs the other lane meanwhile */
            ok = ok && q38cc_dm_sum(ch, m, i, nl[k], v[k], k ? ch->lane2.dm_hid : ch->dm_hid, n, cl[k] - c0);   /* lane A's hid: the chunk's */
            if (ok && i + 1 < L) ok = q38cc_lane_a(ch, m, i + 1, nl[k], cl[k], pl[k], 1, &v[k], cl[k] - c0);
        }
    for (int j = 0; j < ch->ls_n; j++) ch->ls_mark[ch->ls_e[j]] = 0;
    ch->ls_n = 0; ch->ls_i = -1;
    for (int k = 0; k < 2 && ok; k++) {   /* each lane's last sum, its streams, mixed rows and logits */
        q38cc_lane_use(ch, k);
        const int r0 = cl[k] - c0, n1 = nl[k];
        ok = q38cc_moe_apply(ch, m, n1, ch->dm_y);
        if (ok) q38cc_df_tap(m, ch, L - 1, n1, r0);
        if (ok && want_streams) ok = cc_copy(ch->hypd, (size_t)r0 * W, ch->hyper, 0, (size_t)n1 * W);
        int lo0 = S - nlogits > cl[k] ? S - nlogits - cl[k] : 0, lo_n = n1 - lo0;
        int need_final = mixed_h || (lo0 < n1 && cl[k] + n1 > S - nlogits);
        if (ok && need_final) ok = q38cc_gr_read(ch, m, &m->final_gr, ch->o_fn, n1, NULL);
        if (ok && mixed_h) ok = cc_copy(ch->find, (size_t)r0 * H, ch->mixed, 0, (size_t)n1 * H);
        if (ok && need_final && lo_n > 0 && cl[k] + n1 > S - nlogits) {
            int dst = cl[k] + lo0 - (S - nlogits);
            ok = cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)lo0 * H, ch->outd, (size_t)dst * V, lo_n);
        }
    }
    if (ok) { q38cc_lane_use(ch, 0); q38cc_df_ctx(m, n, pb); }   /* both lanes' rows into the drafter's cache */
    ok = ok && cc_submit(0) && cc_finish();
    for (int k = 0; k < 2 && ok; k++) { q38cc_lane_use(ch, k); q38cc_dm_books(ch, m, nl[k], pl[k]); }
    q38cc_lane_use(ch, 0);
    ch->lane_chunks++;
    return ok;
}

/* A caller that only wants each logit row's argmax (m->greedy_out: a greedy decode's verify or
 * step) has the card pick them (cc_pick_rows) and copy down two words a row instead of the
 * rows' 248,320 logits, which the host copied and scanned again (Qwen3.8-Flash-Next on an RTX
 * PRO 4000: 4 MB a verify of four rows, then a row's copy and scan a token, 0.7-0.9 ms between
 * a verify and the next draft). A decode step's or verify's rows of one chunk.
 * COLI_CUDA_CHAIN_GREEDY_CARD=0: the logits down. */
static int q38cc_greedy_ok(Model *m, int S, int nlogits) {
    const char *e = getenv("COLI_CUDA_CHAIN_GREEDY_CARD");
    const int on = !(e && *e == '0');
    const Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    const int max_s = m->mux_rows ? 16 : Q38_SPEC_ROWS;
    return on && m->greedy_out && ch && ch->ok && !ch->failed && !ch->park && S <= max_s && nlogits >= 1 && nlogits <= S &&
           S <= q38cc_rows_for_card(ch->dev) && cc_pick_rows_ready();
}
/* A server's first long prompt grew the chain's buffers to a chunk's rows on its way: page-locked
 * host memory at 0.2 ms a MB (the K/V rows down, 122 MB, the streams down, 84 MB, a prompt-end
 * snapshot, 118 MB), and a growth frees the buffer it replaces, which waits for the stream (the
 * MTP head's ones: 32 ms of queued work). With the backend's module, which the runtime loads at the
 * first tile, a 4180-token prompt's first token came 0.25-0.3 s later as a server's first request
 * than as its second (unsloth UD-Q2_0 on an RTX PRO 4000). They are reserved before the first
 * request instead, at the sizes that prompt leaves, inside what q38cc_reserve_bytes kept for them. */
static void q38cc_prewarm(Model *m) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || cc_lost()) return;
    Cfg *c = &m->c; const int CH = q38cc_rows_for_card(ch->dev), W = c->hc_width, H = c->hidden, C = c->hc_count;
    const double t0 = now_s();
    /* each asked for in turn, so that a refusal names it (#3553: an overcommitted 8 GB card said only that "a chunk's
     * buffers" were not reserved, and its first request then found the card's memory refused) */
    const char *what = NULL;
    if (!q38cc_mirror(ch, m, 0)) what = "the K/V mirrors";
    else if (!q38cc_kvq_bufs(ch, m, CH, CH)) what = "the 4-bit K/V's float16 reads";
    else if (!q38cc_scratch(ch, m, CH)) what = "a chunk's buffers";
    else if (m->mtp && !cc_reserve(&ch->hypd, (size_t)CH * W * 4, CC_DOWN)) what = "the streams' rows";   /* q38cc_forward's want_streams */
    else if (ch->dm_on && c->experts > 0 && !q38cc_dm_bufs(ch, m)) what = "the routed experts' frame buffers";
    else if (ch->mtp_on && m->mtp && !(cc_reserve(&ch->fin, (size_t)CH * H * 4, CC_UP) && cc_reserve(&ch->ones, (size_t)CH * C * 4, CC_DEV)))
        what = "the MTP head's rows";
    else if (!cc_reserve(&ch->ps, q38cc_snap_floats(ch, m) * 4, CC_DOWN)) what = "a prompt's end snapshot";
    const int ok = !what;
    /* a pool that holds a part of the experts: a long prompt's layers will be hybrid, and its missed experts' bounce
     * (the staging's size in page-locked RAM) took 0.2 s of the first such prompt */
    if (ok && ch->promo_partial && ch->dm_stage && q38cc_lmh_on() && q38cc_ms_on() && cc_fetch_ready()) (void)q38cc_ms_ready(ch, m);
    const int loaded = ok && cc_preload();
    if (!ok) {
        size_t fr = 0, tot = 0;
        if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
        fprintf(stderr, "[chain] qwen38: memory for %s refused before the first request (a %d-row chunk, %.0f MiB free on the "
                        "card); the first prompt asks again, and a card this full may leave the chain's requests to the "
                        "per-matrix path (a lower --vram or --ctx leaves it room)\n", what, CH, fr / 1048576.0);
        return;
    }
    fprintf(stderr, "[chain] qwen38: a %d-row chunk's buffers reserved%s before the first request (%.0f ms)\n", CH,
            loaded ? " and the backend's kernels loaded" : "", (now_s() - t0) * 1e3);
}
/* ---- a decode step's pooled experts: the CPU's or the bus's ----------------------------
 * The pool on the CPU (pool_cpu) makes a decode step's layer with a pooled expert a hybrid one:
 * the CPU computes the step's pooled slots while the card runs its own, and the card takes their
 * sums. Over the bus the card reads them itself, copied to the staging first (pool_stage). Which
 * is faster is the machine's: with Qwen3.8-Flash-Next IQ2_XS, MTP off, an i5-13500 beside an RTX
 * PRO 4000 on PCIe 4.0 x8 decoded at 57.0-57.6 tok/s with the CPU's and 53.4 over the bus, a Ryzen 7
 * 3700X beside a Radeon AI PRO R9700 at 35.7 to 36.1 with the CPU's and 40.6 to 41.0 over the bus
 * (#2757). So the decode steps (up to Q38CC_DM_ROWS rows: a verify's too) take the two by turns,
 * Q38CC_PD_BLK at a time, until both have Q38CC_PD_N of one row count, and the faster from there
 * (the bus where it is Q38CC_PD_MARGIN faster); again after Q38CC_PD_EVERY decode steps, the
 * residency having moved. A round whose row counts are too mixed for that compares, after
 * Q38CC_PD_MAX steps, each row count's means weighted by the fewer steps. Without the decode
 * table the bus's. COLI_CUDA_CHAIN_POOL_READ=1 the bus, 0 the CPU, without a measure. */
#define Q38CC_PD_BLK 4
#define Q38CC_PD_N 24
#define Q38CC_PD_MAX 512
#define Q38CC_PD_EVERY 4096
#define Q38CC_PD_MARGIN 0.02
/* a path whose mean over Q38CC_PD_EARLY steps of a row count is Q38CC_PD_DROP times another's is measured no more
 * in the round: each slow path's steps cost the decode (six E-cores of an i5-13500 beside an 8 GB card: 35 ms a
 * step with the CPU's, 30 shared, 17 over the bus; measuring all three to Q38CC_PD_N steps took warm2 from 84.7 to
 * 69.0 tok/s) */
#define Q38CC_PD_EARLY 8
#define Q38CC_PD_DROP 1.3
_Static_assert(Q38CC_DM_ROWS < 16, "pd_t holds a time a row count up to 15");
/* this forward's path: pd_now, pb_use, and cc_moe's staging (the pool's in a step over the bus). Path 2, the
 * CPU's with the bus's share of the pooled experts (q38cc_pb_*), is measured as a path of its own: beside six
 * P-cores (i5-13500, an 8 GB card emulated, Qwen4-35B-A3B IQ3_XXS) the share at 0.20 made the CPU's step 19.8 ms
 * against 13.8 without it, so the measure took the bus's (19.3) and decoded 74-89 tok/s instead of 112-119 */
static void q38cc_pd_set(Q38CChain *ch, int path) {
    const int bus = path == 1;
    ch->pd_now = bus; ch->pb_use = path == 2 || (path == 0 && ch->pb_fix);
    const int want = bus && ch->pool_stage;
    if (want != ch->pd_stg && cc_moe_stage(want ? ch->pool_stage : NULL, want ? ch->pd_st_slot : 0, want ? ch->pd_st_n : 0)) ch->pd_stg = want;
}
/* the paths measured: the share's too where there is one, and it is not asked for */
static int q38cc_pd_paths(const Q38CChain *ch) { return ch->pb_num > 0 && !ch->pb_fix ? 3 : 2; }
/* a forward of S rows: 0 the CPU's, 1 the bus's, 2 the CPU's with the bus's share, -1 not a measured decode step */
static int q38cc_pd_begin(Q38CChain *ch, int S) {
    if (ch->pd_mode != 0 || !ch->pool_of) { ch->pb_use = 1; return -1; }
    if (!ch->pool_cpu) { q38cc_pd_set(ch, 1); return -1; }   /* the decode table refused (q38cc_dm_begin): the bus's */
    if (S > Q38CC_DM_ROWS) { q38cc_pd_set(ch, 0); return -1; }
    if (ch->pd_dec && ch->pd_k >= ch->pd_next) {   /* the next round */
        ch->pd_dec = 0; ch->pd_k0 = ch->pd_k; ch->pd_drop = 0; ch->pd_turn = 0;
        memset(ch->pd_t, 0, sizeof ch->pd_t); memset(ch->pd_n, 0, sizeof ch->pd_n);
    }
    int path = ch->pd_dec ? (ch->pd_bus ? 1 : ch->pd_split ? 2 : 0) : -1;
    if (path < 0) {   /* the paths still measured, Q38CC_PD_BLK steps each in turn */
        int live[3], nl = 0;
        for (int p = 0; p < q38cc_pd_paths(ch); p++) if (!(ch->pd_drop >> p & 1)) live[nl++] = p;
        path = live[(ch->pd_turn++ / Q38CC_PD_BLK) % nl];
    }
    q38cc_pd_set(ch, path);
    return path;
}
/* its end: the step's time (sec, 0 for none) on its path's books, the choice once every path has enough */
static void q38cc_pd_end(Q38CChain *ch, int S, int pd, double sec) {
    if (pd < 0) return;
    q38cc_pd_set(ch, 0);
    ch->pd_k++;
    if (ch->pd_dec || sec <= 0) return;
    ch->pd_t[pd][S] += sec; ch->pd_n[pd][S]++;
    const int np = q38cc_pd_paths(ch);
    if (ch->pd_n[pd][S] >= Q38CC_PD_EARLY)   /* a slow path dropped, or this one */
        for (int q = 0; q < np; q++) {
            if (q == pd || (ch->pd_drop >> q & 1) || ch->pd_n[q][S] < Q38CC_PD_EARLY) continue;
            const double a = ch->pd_t[pd][S] / ch->pd_n[pd][S], b = ch->pd_t[q][S] / ch->pd_n[q][S];
            if (a > Q38CC_PD_DROP * b) { ch->pd_drop |= 1 << pd; break; }
            if (b > Q38CC_PD_DROP * a) ch->pd_drop |= 1 << q;
        }
    int r = 0, nlive = 0;
    double t[3] = {0, 0, 0}, wt = 0;
    for (int p = 0; p < np; p++) nlive += !(ch->pd_drop >> p & 1);
    for (int s = 1; s <= Q38CC_DM_ROWS && !r; s++) {   /* the row count every path still measured has enough of */
        int p = 0;
        while (p < np && ((ch->pd_drop >> p & 1) || ch->pd_n[p][s] >= Q38CC_PD_N)) p++;
        if (p < np) continue;
        r = s;
        for (p = 0; p < np; p++) t[p] = ch->pd_n[p][s] ? ch->pd_t[p][s] / ch->pd_n[p][s] : 0;
    }
    if (!r && nlive == 1) {   /* one path left: its row count with the most steps, the others' means where they have them */
        int lp = 0;
        while (ch->pd_drop >> lp & 1) lp++;
        for (int s = 1; s <= Q38CC_DM_ROWS; s++) if (ch->pd_n[lp][s] >= Q38CC_PD_EARLY && (!r || ch->pd_n[lp][s] > ch->pd_n[lp][r])) r = s;
    }
    if (r && nlive == 1) for (int p = 0; p < np; p++) t[p] = ch->pd_n[p][r] ? ch->pd_t[p][r] / ch->pd_n[p][r] : 0;
    if (!r) {
        if (ch->pd_k - ch->pd_k0 < Q38CC_PD_MAX) return;
        for (int s = 1; s <= Q38CC_DM_ROWS; s++) {
            int w = -1;
            for (int p = 0; p < np; p++) if (!(ch->pd_drop >> p & 1) && (w < 0 || ch->pd_n[p][s] < w)) w = ch->pd_n[p][s];
            if (w > 0) { for (int p = 0; p < np; p++) if (!(ch->pd_drop >> p & 1)) t[p] += w * ch->pd_t[p][s] / ch->pd_n[p][s]; wt += w; }
        }
        if (wt > 0) for (int p = 0; p < np; p++) t[p] /= wt;
    }
    const int was = ch->pd_rounds ? (ch->pd_bus ? 1 : ch->pd_split ? 2 : 0) : -1;
    const int d0 = ch->pd_drop & 1, d1 = ch->pd_drop >> 1 & 1, d2 = ch->pd_drop >> 2 & 1;
    ch->pd_split = np > 2 && !d2 && t[2] > 0 && (d0 || (t[0] > 0 && t[2] < t[0] * (1.0 - Q38CC_PD_MARGIN)));   /* the share where it is measured faster */
    const double cpu = ch->pd_split ? t[2] : t[0], bus = t[1];
    ch->pd_bus = !d1 && bus > 0 && (d0 && (np < 3 || d2) ? 1 : cpu > 0 && bus < cpu * (1.0 - Q38CC_PD_MARGIN));
    ch->pd_dec = 1; ch->pd_next = ch->pd_k + Q38CC_PD_EVERY; ch->pd_rounds++;
    for (int p = 0; p < 3; p++) ch->pd_ms[p] = t[p] * 1e3;
    ch->pd_rows = r;
    const int now = ch->pd_bus ? 1 : ch->pd_split ? 2 : 0;
    if (now != was) {
        char sh[48] = "";
        if (np > 2) snprintf(sh, sizeof sh, ", %.2f with %.2f of them over the bus", t[2] * 1e3, ch->pb_num / 256.0);
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts %s: %.2f ms a step%s%.0d with the CPU's, %.2f over the bus%s\n",
                now == 1 ? "read by the device over the bus" : now == 2 ? "shared between the CPU and the bus" : "on the CPU",
                t[0] * 1e3, r ? " of " : "", r, bus * 1e3, sh);
    }
}
/* Every layer for S rows. hyper_h: the rows' streams in, the final ones out when
 * want_streams; mixed_h (or NULL): every row's final mixed row, for the prefill
 * read-out; logit: the last nlogits rows' logits (a greedy caller's picks instead, in
 * m->greedy_out, q38cc_greedy_ok). 0 = not taken (nothing changed, or the device was lost
 * and the state rebuilt: the CPU runs the step), 1 = done. */
/* ---- several conversations at once (KV_SLOTS > 1) ------------------------------
 * A place a conversation on the card: its attention layers' K/V (float16 with the chain's mirrors), index keys
 * and pooled keys at the whole context, its DeltaNet layers' state and conv ring, its PLE ring, as the chain's
 * own arrays hold one conversation's. The conversation the Model holds (q38_mux_bind) has its place's arrays in
 * the chain's (q38cc_conv_load), so its prompt runs as a lone conversation's. A decode step runs a row of each
 * conversation in one forward (q38cc_mux_step): the matrices, the router and the experts once for all of them,
 * each row's attention, DeltaNet and PLE on its own place. A conversation finds a place when it opens (the whole
 * context at once, never grown) or waits for one (qwen38.c's serve_mux, as qwen36's); a place a running
 * conversation holds is never handed to another (g_q38_mux_busy). With one conversation nothing here runs. */
static int g_q38cc_places = -1;   /* the planned places (q38cc_places_reserve), -1 unplanned */
static size_t q38cc_conv_bytes(const Q38CChain *ch, Model *m) {
    Cfg *c = &m->c;
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)m->kv_cap;
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t b = 0;
    for (int i = 0; i < c->layers; i++)
        b += c->is_attn[i] ? 2 * kvo * cap * (ch->kvh ? 2 : 4) + ((size_t)c->idx_dim * cap + (size_t)c->idx_dim * nb) * 4
                           : (nr + nc) * 4;
    if (ch->ple_ring) b += (size_t)ch->ple_nslots * q38cc_ple_cells(c) * 4;
    return b;
}
static void q38cc_conv_free(Model *m, Q38ccConv *v) {
    const int L = m->c.layers;
    for (int i = 0; i <= L; i++) {
        if (i < L && v->rec) cc_free(v->rec[i]);
        if (i < L && v->ring) cc_free(v->ring[i]);
        if (v->kc) cc_free(v->kc[i]);
        if (v->vc) cc_free(v->vc[i]);
        if (v->ik) cc_free(v->ik[i]);
        if (v->pk) cc_free(v->pk[i]);
    }
    cc_free(v->ple_ring);
    free(v->rec); free(v->ring); free(v->kc); free(v->vc); free(v->ik); free(v->pk); free(v->kv_valid); free(v->pk_valid);
    memset(v, 0, sizeof *v); v->slot = -1;
}
static void q38cc_conv_save(Q38CChain *ch) {
    if (!ch->conv || ch->conv_cur < 0) return;
    Q38ccConv *v = &ch->conv[ch->conv_cur];
    v->rec = ch->rec; v->ring = ch->ring; v->kc = ch->kc; v->vc = ch->vc; v->ik = ch->ik; v->pk = ch->pk;
    v->ple_ring = ch->ple_ring; v->kv_valid = ch->kv_valid; v->pk_valid = ch->pk_valid; v->cap = ch->cap;
    v->dn_where = ch->dn_where; v->host_zero = ch->host_zero;
}
static void q38cc_conv_load(Q38CChain *ch, int k) {
    Q38ccConv *v = &ch->conv[k];
    ch->rec = v->rec; ch->ring = v->ring; ch->kc = v->kc; ch->vc = v->vc; ch->ik = v->ik; ch->pk = v->pk;
    ch->ple_ring = v->ple_ring; ch->kv_valid = v->kv_valid; ch->pk_valid = v->pk_valid; ch->cap = v->cap;
    ch->dn_where = v->dn_where; ch->host_zero = v->host_zero; ch->snap_valid = 0;
    ch->conv_cur = k;
}
/* the chain takes places: one device, every layer, no MTP head (nothing drafts with several conversations) */
static int q38cc_pool_ok(const Q38CChain *ch) {
    return ch && ch->ok && !ch->failed && g_q38_mux_slots > 1 && !ch->mtp_on;
}
/* One more place, when the card has the room for it (and 512 MiB besides): the whole context at once */
static int q38cc_conv_new(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c; const int L = c->layers;
    if (ch->conv_full || ch->nconv >= g_q38_mux_slots) return -1;
    if (g_q38cc_places > 0 && ch->nconv >= g_q38cc_places) { ch->conv_full = 1; return -1; }   /* the plan's count */
    const size_t need = q38cc_conv_bytes(ch, m);
    size_t fr = 0, tot = 0;
    coli_cuda_mem_info(ch->dev, &fr, &tot);
    Q38ccConv v = {.slot = -1, .dn_where = Q38CC_HOST};
    int ok = need + ((size_t)512 << 20) <= fr;
    if (ok) {
        v.rec = calloc((size_t)L + 1, sizeof *v.rec); v.ring = calloc((size_t)L + 1, sizeof *v.ring);   /* the chain's own: L + 1 */
        v.kc = calloc((size_t)L + 1, sizeof *v.kc); v.vc = calloc((size_t)L + 1, sizeof *v.vc);
        v.ik = calloc((size_t)L + 1, sizeof *v.ik); v.pk = calloc((size_t)L + 1, sizeof *v.pk);
        v.kv_valid = calloc((size_t)L + 1, sizeof(int)); v.pk_valid = calloc((size_t)L + 1, sizeof(int));
        ok = v.rec && v.ring && v.kc && v.vc && v.ik && v.pk && v.kv_valid && v.pk_valid;
    }
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)m->kv_cap;
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int i = 0; i < L && ok; i++) {
        if (c->is_attn[i])
            ok = (v.kc[i] = cc_buf(kvo * cap * (ch->kvh ? 2 : 4), CC_DEV)) && (v.vc[i] = cc_buf(kvo * cap * (ch->kvh ? 2 : 4), CC_DEV)) &&
                 (v.ik[i] = cc_buf((size_t)c->idx_dim * cap * 4, CC_DEV)) && (v.pk[i] = cc_buf((size_t)c->idx_dim * nb * 4, CC_DEV));
        else ok = (v.rec[i] = cc_buf(nr * 4, CC_DEV)) && (v.ring[i] = cc_buf(nc * 4, CC_DEV));
    }
    if (ok && ch->ple_ring) ok = (v.ple_ring = cc_buf((size_t)ch->ple_nslots * q38cc_ple_cells(c) * 4, CC_DEV)) != NULL;
    if (ok) { v.cap = m->kv_cap; ch->conv[ch->nconv] = v; return ch->nconv++; }
    q38cc_conv_free(m, &v);
    ch->conv_full = 1;
    fprintf(stderr, "[chain] qwen38: the state of %d conversation%s stays on the card (one more takes %.2f GiB, %.2f GiB are "
                    "free); the others wait for a place\n", ch->nconv, ch->nconv == 1 ? "" : "s", need / 1073741824.0, fr / 1073741824.0);
    return -1;
}
/* a place's DeltaNet state and PLE ring into its conversation's host arrays (the Model's while it holds it) */
static int q38cc_conv_down(Q38CChain *ch, Model *m, Q38ccConv *v) {
    if (v->slot < 0 || v->dn_where != Q38CC_DEV) return 1;
    Cfg *c = &m->c;
    const int held = v->slot == g_q38_mux_cur;
    float **rec = held ? m->DN_rec : g_q38_mux_seq[v->slot].DN_rec, **cv = held ? m->DN_conv : g_q38_mux_seq[v->slot].DN_conv;
    float *ple = held ? m->PLE_conv_state : g_q38_mux_seq[v->slot].PLE_conv_state;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int ok = rec && cv;
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(v->rec[i], 0, rec[i], nr * 4) && cc_read(v->ring[i], 0, cv[i], nc * 4);
    }
    if (ok && v->ple_ring && ple) ok = cc_read(v->ple_ring, (size_t)ch->ple_slot[0] * q38cc_ple_cells(c), ple, q38cc_ple_cells(c) * 4);
    if (ok) v->dn_where = Q38CC_BOTH;
    return ok;
}
/* slot's place: its own, a free one, one more, or the least recently used one whose conversation is not running
 * (evict: its state to its host arrays first; its K/V rows are the host's already); -1 none */
static int q38cc_conv_get(Q38CChain *ch, Model *m, int slot, int evict) {
    for (int k = 0; k < ch->nconv; k++) if (ch->conv[k].slot == slot) return k;
    int k = -1;
    for (int j = 0; j < ch->nconv && k < 0; j++) if (ch->conv[j].slot < 0) k = j;
    if (k < 0) k = q38cc_conv_new(ch, m);
    if (k < 0 && evict) {
        for (int j = 0; j < ch->nconv; j++) {
            const int s = ch->conv[j].slot;
            if (g_q38_mux_busy && s >= 0 && s < g_q38_mux_slots && g_q38_mux_busy[s]) continue;   /* a running conversation's */
            if (ch->conv[j].used != ch->conv_clock && (k < 0 || ch->conv[j].used < ch->conv[k].used)) k = j;
        }
        if (k < 0) return -1;
        if (k == ch->conv_cur) q38cc_conv_save(ch);
        if (!q38cc_conv_down(ch, m, &ch->conv[k])) return -1;
        ch->conv_handed++;
    }
    if (k < 0) return -1;
    Q38ccConv *v = &ch->conv[k];   /* the conversation's state is the host's: it goes up at its next step */
    v->slot = slot; v->dn_where = Q38CC_HOST; v->host_zero = 0;
    for (int i = 0; i <= m->c.layers; i++) { v->kv_valid[i] = 0; v->pk_valid[i] = 0; }
    return k;
}
/* KV_SLOTS > 1 with COLI_KV_PLAN: the places past the chain's own, their room kept out of the experts' budget when
 * the tier sets it (qt_reserve_fn, from the room the trunk and every expert leave: all of it, or for a model with no
 * experts all but 1 GiB), as qwen36's since #3283; past them a conversation waits for a place. g_q38cc_places: the
 * planned count. */
static Model *g_q38cc_plan_model;
static size_t q38cc_place_bytes_est(Model *m) {   /* q38cc_conv_bytes before the chain exists: its element's guess */
    Cfg *c = &m->c;
    const int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)(ctx > 0 ? ctx : 1);
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t b = 0;
    for (int i = 0; i < c->layers; i++)
        b += c->is_attn[i] ? 2 * kvo * cap * (q38cc_kvh() ? 2 : 4) + ((size_t)c->idx_dim * cap + (size_t)c->idx_dim * nb) * 4
                           : (nr + nc) * 4;
    if (c->ple_layer >= 0) b += 2 * q38cc_ple_cells(c) * 4;
    return b;
}
static size_t q38cc_places_reserve(size_t room, int experts) {
    Model *m = g_q38cc_plan_model;
    if (!m || g_q38_mux_slots < 2 || !coli_kv_plan()) return 0;
    const size_t per = q38cc_place_bytes_est(m), margin = (size_t)512 << 20, gib = (size_t)1 << 30;
    const size_t avail = experts ? room : (room > gib ? room - gib : 0);
    /* COLI_KV_PLACES=N: N conversations' places whatever the experts leave, their room out of the experts' budget;
     * the experts the card then leaves go to the host pool (a GGUF's, an int4-g64 sidecar's), so the conversations
     * run together where the plan above would queue them (a model whose experts do not all fit, room 0) */
    const char *pe = getenv("COLI_KV_PLACES");
    const int want = pe && *pe ? atoi(pe) : 0;
    int p = 1;
    if (want > 1) p = want < g_q38_mux_slots ? want : g_q38_mux_slots;
    else while (p < g_q38_mux_slots && (size_t)p * per + margin <= avail) p++;
    g_q38cc_places = p;
    fprintf(stderr, "[qwen38] KV plan: %d of KV_SLOTS=%d conversations keep their whole context on the card, %.2f GiB each%s%s\n",
            p, g_q38_mux_slots, per / 1073741824.0, want > 1 ? " (COLI_KV_PLACES: out of the experts' budget)" : "",
            p < g_q38_mux_slots ? "; the others wait for a place (a shorter --ctx holds more, COLI_KV_PLACES takes it from the experts)" : "");
    return p > 1 ? (size_t)(p - 1) * per + margin : 0;
}
static void q38cc_places_plan_at_tier(Model *m) {
    if (g_q38_mux_slots < 2 || !coli_kv_plan()) return;
    g_q38cc_plan_model = m;
    qt_reserve_fn(q38cc_places_reserve);
}
/* can slot's conversation start now with its state on the card? (qwen38.c's serve_mux waits otherwise) */
static int q38cc_mux_room(Model *m, int slot) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38cc_pool_ok(ch)) return 1;
    for (int k = 0; k < ch->nconv; k++) {
        const int s = ch->conv[k].slot;
        if (s == slot || s < 0 || s >= g_q38_mux_slots || !g_q38_mux_busy || !g_q38_mux_busy[s]) return 1;
    }
    return q38cc_conv_new(ch, m) >= 0;
}
/* serve_mux's start: the chain's own arrays (the mirrors at the whole context) become the held conversation's place */
static void q38cc_mux_init(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !q38cc_pool_ok(ch) || ch->conv || !q38cc_mirror(ch, m, m->kv_cap)) return;
    if (!(ch->conv = calloc((size_t)g_q38_mux_slots, sizeof *ch->conv))) return;
    for (int k = 0; k < g_q38_mux_slots; k++) ch->conv[k].slot = -1;
    ch->nconv = 1; ch->conv_cur = 0;
    q38cc_conv_save(ch);
    ch->conv[0].slot = g_q38_mux_cur;
    ch->conv[0].used = ++ch->conv_clock;
    fprintf(stderr, "[chain] qwen38: KV_SLOTS=%d: each conversation's state on the card while there is room (%.2f GiB a "
                    "conversation at %d positions), its decode rows with the others' in one step\n",
            g_q38_mux_slots, q38cc_conv_bytes(ch, m) / 1073741824.0, m->kv_cap);
}
/* The device lost with places' state on it: each such conversation's state rebuilt on the CPU from its record */
static void q38cc_mux_lost(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->conv) return;
    q38cc_conv_save(ch);
    for (int k = 0; k < ch->nconv; k++) {
        Q38ccConv *v = &ch->conv[k];
        if (v->slot < 0 || v->dn_where != Q38CC_DEV) continue;
        const int held = v->slot == g_q38_mux_cur;
        if (!held) q38_seq_swap(m, &g_q38_mux_seq[v->slot]);
        q38cc_recover(m, m->kv_len);
        if (!held) q38_seq_swap(m, &g_q38_mux_seq[v->slot]);
        v->dn_where = Q38CC_HOST;
    }
}
/* The Model now holds slot's conversation (q38_mux_bind): its place's arrays become the chain's; -1 (every
 * conversation parked): the chain's arrays back into their place */
static void q38cc_mux_enter(Model *m, int slot) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38cc_pool_ok(ch)) return;
    q38cc_conv_save(ch);
    if (slot < 0) return;
    ch->conv_clock++;
    int k = q38cc_conv_get(ch, m, slot, 1);
    if (k >= 0) { q38cc_conv_load(ch, k); ch->conv[k].used = ch->conv_clock; return; }
    /* no place (every one a running conversation's: serve_mux waits for one before it binds, so a prompt's
     * stop or the CPU's step got here): the chain's arrays stay where they are, the conversation's state the
     * host's, which the next forward uploads */
    ch->dn_where = Q38CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    for (int i = 0; i <= m->c.layers; i++) { ch->kv_valid[i] = 0; ch->pk_valid[i] = 0; ch->kh_keep[i] = 0; }
    if (ch->conv_cur >= 0) ch->conv[ch->conv_cur].slot = -1;   /* that place's conversation goes through the host */
}
/* A step on the CPU's path (q38_forward_rows) for these rows: their places' state to the host before, and after
 * it (after) the host's is the newer one */
static void q38cc_mux_host(Model *m, const Q38Row *rows, int S, int after) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || ch->failed) return;   /* lost: q38cc_mux_lost rebuilt every state already */
    q38cc_conv_save(ch);
    for (int s = 0; s < S; s++) {
        const int slot = (int)(rows[s].seq - g_q38_mux_seq);
        for (int k = 0; k < ch->nconv; k++) {
            Q38ccConv *v = &ch->conv[k];
            if (v->slot != slot) continue;
            if (!after) { if (!q38cc_conv_down(ch, m, v)) { q38cc_mux_lost(m); return; } }
            else {
                v->dn_where = Q38CC_HOST; v->host_zero = 0;
                for (int i = 0; i < m->c.layers; i++) if (m->c.is_attn[i] && v->kv_valid[i] > rows[s].pos) v->kv_valid[i] = rows[s].pos;
            }
        }
    }
    ch->mux_host_steps += after != 0;
    if (ch->conv_cur >= 0) q38cc_conv_load(ch, ch->conv_cur);
}
/* A multiplexed step's places, before its frame: a DeltaNet state and PLE ring the host holds go up, and every K/V
 * and index-key row a place lacks below its row's position (the rows a prompt or the CPU's path wrote) */
static int q38cc_mux_push(Q38CChain *ch, Model *m, int c0, int n) {
    Cfg *c = &m->c; int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, R = c->idx_ratio, ok = 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int s = 0; s < n && ok; s++) {
        Q38ccConv *v = ch->mx_conv[c0 + s];
        const Q38Seq *q = ch->mx_rows[c0 + s].seq;
        const int pos = ch->mx_rows[c0 + s].pos;
        if (v->dn_where == Q38CC_HOST) {
            for (int i = 0; i < c->layers && ok; i++) {
                if (c->is_attn[i]) continue;
                if (v->host_zero) ok = cc_zero(v->rec[i], 0, nr) && cc_zero(v->ring[i], 0, nc);
                else ok = cc_write(v->rec[i], 0, q->DN_rec[i], nr * 4) && cc_write(v->ring[i], 0, q->DN_conv[i], nc * 4);
            }
            if (ok && v->ple_ring && q->PLE_conv_state) {
                const size_t pc = q38cc_ple_cells(c), off = (size_t)ch->ple_slot[0] * pc;
                ok = v->host_zero ? cc_zero(v->ple_ring, off, pc) : cc_write(v->ple_ring, off, q->PLE_conv_state, pc * 4);
            }
            v->dn_where = Q38CC_BOTH;
        }
        for (int i = 0; i < c->layers && ok; i++) {
            if (!c->is_attn[i]) continue;
            if (v->pk_valid[i] > pos / R) v->pk_valid[i] = pos / R;   /* blocks this step rewrites */
            if (v->kv_valid[i] >= pos) continue;
            const int t0 = v->kv_valid[i], k = pos - t0;
            for (int h = 0; h < KVH && ok; h++) {
                const size_t src = ((size_t)h * m->kv_cap + t0) * D, dst = ((size_t)h * v->cap + t0) * D;
                ok = q38cc_kv_up(ch, v->kc[i], dst, q->K[i], src, (size_t)k * D) && q38cc_kv_up(ch, v->vc[i], dst, q->V[i], src, (size_t)k * D);
            }
            ok = ok && cc_write(v->ik[i], (size_t)t0 * ID, q->IK[i] + (size_t)t0 * ID, (size_t)k * ID * 4);
            v->kv_valid[i] = pos;
            if (v->pk_valid[i] > t0 / R) v->pk_valid[i] = t0 / R;
        }
    }
    return ok;
}
/* A multiplexed step's attention: the projections over every row, then each row's caches, pooled keys, selection
 * and attention on its own conversation's place at its own position (one row each, q38cc_attention's arithmetic) */
static int q38cc_attention_mx(Q38CChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c;
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, kvo = KVH * D, qo = QH * 2 * D, half = c->rotary_dim / 2;
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, ipw = (IQ + 1) * ID;
    ColiCudaTensor *aw[3] = {q38cc_t(ch, &l->q), q38cc_t(ch, &l->k), q38cc_t(ch, &l->v)};   /* one launch where taken */
    CcBuf *ay[3] = {ch->q, ch->k, ch->v};
    const size_t ayo[3] = {0, 0, 0};
    int ok = cc_matmul_n(aw, 3, ch->mixed, 0, ay, ayo, n) && cc_matmul(q38cc_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n);
    CcNorm kn = {n * KVH, D, KVH, 0, kvo, D, 0, kvo, D, (int)ch->o_kn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm qn = {n * QH, D, QH, 0, qo, 2 * D, 0, qo, 2 * D, (int)ch->o_qn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm in = {n * IQ, ID, IQ, 0, ipw, ID, 0, ipw, ID, (int)ch->o_iqn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    ok = ok && cc_norm(ch->k, ch->prm, ch->k, &kn) && cc_norm(ch->q, ch->prm, ch->q, &qn) && cc_norm(ch->ip, ch->prm, ch->ip, &in);
    if (ok && half) {
        CcRope rk = {n * KVH, KVH, 0, kvo, D, half, 0, 2 * half}, rq = {n * QH, QH, 0, qo, 2 * D, half, 0, 2 * half};
        CcRope ri = {n * IQ, IQ, 0, ipw, ID, half, 0, 2 * half};
        ok = cc_rope(ch->k, ch->cs, &rk) && cc_rope(ch->q, ch->cs, &rq) && cc_rope(ch->ip, ch->cs, &ri);
    }
    if (ok && q38_kv16()) {
        CcEw r = {CC_EW_F16, n * kvo, kvo, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        ok = cc_ew(ch->k, ch->k, NULL, NULL, NULL, &r) && cc_ew(ch->v, ch->v, NULL, NULL, NULL, &r);
    }
    if (!ok) return 0;
    const size_t ko = (size_t)ch->attn_ord[i] * q38cc_kv_stride(ch, c);
    ok = cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) && cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
    CcRegion *rg = malloc(sizeof *rg * (size_t)(KVH > 1 ? KVH : 1)), ri[1];
    if (!rg) return 0;
    for (int s = 0; s < n && ok; s++) {   /* the index keys back, compact (q38cc_kv_down_mx reads them) */
        ri[0] = (CcRegion){ko + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
        ok = cc_copy_regions(ch->kvd, ch->ip, ri, 1);
    }
    const int nbmax = ch->cap / (R > 0 ? R : 1) + 1;   /* the capacity's blocks a row; a row at a time here */
    if (cc_bytes(ch->qsc) < (size_t)2 * nbmax * 4) ok = 0;
    for (int s = 0; s < n && ok; s++) {
        Q38ccConv *v = ch->mx_conv[c0 + s];
        const int pos = ch->mx_rows[c0 + s].pos;
        for (int h = 0; h < KVH; h++)
            rg[h] = (CcRegion){((size_t)h * v->cap + pos) * D, (size_t)s * kvo + (size_t)h * D, (size_t)D};
        ri[0] = (CcRegion){(size_t)pos * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
        ok = (ch->kvh ? cc_copy_regions_h(v->kc[i], ch->k, rg, KVH) && cc_copy_regions_h(v->vc[i], ch->v, rg, KVH)
                      : cc_copy_regions(v->kc[i], ch->k, rg, KVH) && cc_copy_regions(v->vc[i], ch->v, rg, KVH)) &&
             cc_copy_regions(v->ik[i], ch->ip, ri, 1);
        const int nb = (pos + 1) / R, b0 = v->pk_valid[i];   /* the pooled keys of the blocks this row completes */
        /* each row its own angles' buffer (q38cc_mux_step reserved them before the frame): the frame runs after
         * every row's are written, and two conversations' blocks differ (the layers of one row write the same ones) */
        if (ok && nb > b0) {
            CcBuf *pcs = ch->mx_pcs[s];
            float *pc = (float *)cc_ptr(pcs);
            if (half) {
                const float *den = q38cc_rope_den(c, half);
                for (int b = b0; b < nb; b++) for (int j = 0; j < half; j++) {
                    float ang = (float)(b * R) / (j < 256 ? den[j] : powf(c->theta, (float)(2 * j) / c->rotary_dim));
                    pc[((b - b0) * half + j) * 2] = cosf(ang); pc[((b - b0) * half + j) * 2 + 1] = sinf(ang);
                }
            }
            CcQsa pp = {0, ID, R, b0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, nb - b0, 0, 0};
            ok = cc_qsa(v->ik[i], ch->prm, v->pk[i], pcs, NULL, NULL, &pp);
            v->pk_valid[i] = nb;
        }
        CcQsa ps = {1, ID, R, 0, 0, 1, pos, c->idx_budget, IQ, s * ipw, ipw, nbmax, q38cc_selrow(c), c->eps, 0, 0, 0, 0, 0, 0};
        CcAttn at = {1, QH, KVH, D, pos, v->cap, s * qo, qo, 2 * D, s * qo + D, qo, 2 * D, 1, s * QH * D, QH * D, 0, q38cc_selrow(c),
                     1.f / sqrtf((float)D), 0, 0};
        ok = ok && cc_qsa(ch->ip, NULL, v->pk[i], NULL, ch->qsc, ch->sel, &ps) &&
             (ch->kvh ? cc_attn_h(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, ch->sel, &at)
                      : cc_attn(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, ch->sel, &at));
    }
    free(rg);
    return ok && cc_matmul(q38cc_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
}
/* A multiplexed step's DeltaNet layer: each row's conv and recurrence on its own place's state */
static int q38cc_deltanet_mx(Q38CChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, V = VH * c->dn_vdim;
    const int fused_ba = ch->t_dn_ba && ch->t_dn_ba[i];
    /* qkv, z, b and a read the same rows: one launch where the backend takes them (cc_matmul_n, the same bits) */
    ColiCudaTensor *dw[4] = {q38cc_t(ch, &l->dn_qkv), q38cc_t(ch, &l->dn_z), q38cc_t(ch, &l->dn_b), q38cc_t(ch, &l->dn_a)};
    CcBuf *dy[4] = {ch->qkv, ch->z, ch->ab, ch->ab};
    const size_t dyo[4] = {0, 0, 0, (size_t)ch->rows * VH};
    int ok = fused_ba ? cc_matmul_n(dw, 2, ch->mixed, 0, dy, dyo, n) && cc_matmul(ch->t_dn_ba[i], ch->mixed, 0, ch->ab, 0, n)
                      : cc_matmul_n(dw, 4, ch->mixed, 0, dy, dyo, n);
    for (int s = 0; s < n && ok; s++) {
        Q38ccConv *v = ch->mx_conv[c0 + s];
        CcDnConv cp = {1, CD, c->dn_convk, s * CD, CD, s * CD, CD, -1, 1, (int)ch->o_conv[i], 0, 0, 0};
        CcDnRec rp = {1, VH, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s * CD, CD,
                      fused_ba ? s * 2 * VH : s * VH, fused_ba ? 2 * VH : VH,
                      fused_ba ? s * 2 * VH + VH : ch->rows * VH + s * VH, fused_ba ? 2 * VH : VH,
                      s * V, V, s * V, V, -1,
                      1 | (g_q38_a_direct ? 2 : 0) | (g_q38_dn_tiled ? 4 : 0), c->eps,
                      1.f / sqrtf((float)c->dn_kdim), 0, 0, (int)ch->o_dn[i], 0};
        ok = cc_dnconv(ch->qkv, ch->prm, v->ring[i], ch->cv, NULL, &cp) &&
             cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->z, v->rec[i], ch->prm, ch->dny, NULL, &rp);
    }
    return ok && cc_matmul(q38cc_t(ch, &l->dn_out), ch->dny, 0, ch->blk, 0, n);
}
/* A multiplexed step's PLE layer: the gate over every row, each row's conv on its own place's ring */
static int q38cc_ple_mx(Q38CChain *ch, Model *m, int n, int c0) {
    Cfg *c = &m->c; Layer *l = &m->L[c->ple_layer];
    int W = c->hc_width, H = c->hidden, E = c->ngram_heads * c->ngram_head_dim;
    const size_t pc = q38cc_ple_cells(c);
    int ok = cc_write(ch->emb, 0, ch->host_emb, (size_t)n * E * 4) && cc_copy(ch->embd, 0, ch->emb, 0, (size_t)n * E) &&
             cc_matmul(q38cc_tb(ch, &l->ple_key), ch->embd, 0, ch->keys, 0, n) &&
             cc_matmul(q38cc_tb(ch, &l->ple_value), ch->embd, 0, ch->val, 0, n);
    CcPle g = {0, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38cc_ho(ch, W), 0, -1, 0, c->eps, (int)ch->o_ple, 0, 0};
    ok = ok && cc_ple(ch->keys, q38cc_hb(ch), ch->val, ch->prm, ch->gated, ch->normv, NULL, NULL, &g);
    ok = ok && cc_reserve(&ch->gseg, (size_t)W * 4, CC_DEV) && cc_reserve(&ch->nseg, (size_t)W * 4, CC_DEV);
    for (int s = 0; s < n && ok; s++) {
        Q38ccConv *v = ch->mx_conv[c0 + s];
        CcBuf *gb = ch->gated, *nb = ch->normv;
        if (s) {
            ok = cc_copy(ch->gseg, 0, ch->gated, (size_t)s * W, (size_t)W) && cc_copy(ch->nseg, 0, ch->normv, (size_t)s * W, (size_t)W);
            gb = ch->gseg; nb = ch->nseg;
        }
        CcPle cv = {1, 1, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38cc_ho(ch, W) + s * W, 0, -1,
                    0, c->eps, 0, (int)ch->o_pconv, (int)((size_t)ch->ple_slot[0] * pc)};
        ok = ok && cc_ple(NULL, q38cc_hb(ch), NULL, NULL, gb, nb, ch->prm, v->ple_ring, &cv);
    }
    return ok;
}
/* A multiplexed step's K, V and index-key rows into each row's conversation's host arrays, at its position */
static void q38cc_kv_down_mx(Q38CChain *ch, Model *m, int i, int n, int c0) {
    Cfg *c = &m->c; int kvo = c->kv_heads * c->head_dim, ID = c->idx_dim;
    if (!q38cc_attn_at(c, i)) return;
    const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)ch->attn_ord[i] * q38cc_kv_stride(ch, c);
    for (int s = 0; s < n; s++) {
        Q38Seq *q = ch->mx_rows[c0 + s].seq;
        const int pos = ch->mx_rows[c0 + s].pos;
        for (int h = 0; h < c->kv_heads; h++) {
            size_t dst = ((size_t)h * m->kv_cap + pos) * c->head_dim, src = (size_t)s * kvo + (size_t)h * c->head_dim;
            q38_kv_put(q->K[i], dst, kv + src, (size_t)c->head_dim);
            q38_kv_put(q->V[i], dst, kv + (size_t)ch->rows * kvo + src, (size_t)c->head_dim);
        }
        memcpy(q->IK[i] + (size_t)pos * ID, kv + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, ID * sizeof(float));
    }
}
static int q38cc_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                         int want_streams, float *mixed_h, float *logit);
/* One decode step of several conversations on the CUDA chain: row s the token ids[s] at rows[s].pos of
 * rows[s].seq, every conversation parked (q38_mux_bind(m, -1)). S rows of logits into logit; 0: not taken (the
 * CPU's path then, after q38cc_mux_host). */
static int q38cc_mux_step(Model *m, const Q38Row *rows, const int *ids, int S, float *logit) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38cc_pool_ok(ch) || (!logit && !m->greedy_out) || S < 1 || S > q38cc_rows_for_card(ch->dev) || S > 16) return 0;
    {   /* each row's pooled keys' angles, reserved here: a buffer grown inside the frame waits for the stream, which a
         * hybrid layer holds until the host serves it */
        Cfg *c = &m->c; const int R = c->idx_ratio > 0 ? c->idx_ratio : 1;
        const size_t pcb = (size_t)(m->kv_cap / R + 1) * (c->rotary_dim > 0 ? c->rotary_dim : 2) * 4;
        for (int s = 0; s < S; s++) if (!cc_reserve(&ch->mx_pcs[s], pcb, CC_UP)) return 0;
    }
    Q38ccConv **e = malloc((size_t)S * sizeof *e);
    if (!e) return 0;
    q38cc_conv_save(ch);
    ch->conv_clock++;
    int ok = 1;
    for (int s = 0; s < S && ok; s++) {
        int k = q38cc_conv_get(ch, m, (int)(rows[s].seq - g_q38_mux_seq), 1);
        if ((ok = k >= 0)) { ch->conv[k].used = ch->conv_clock; e[s] = &ch->conv[k]; }
    }
    int n = 0, failed_before = ch->failed;
    float *hyper = NULL;
    if (ok) {   /* each row's four streams, its token's embedding in each (q38_forward_rows' start) */
        Cfg *c = &m->c; const int H = c->hidden, W = c->hc_width, C = c->hc_count;
        ok = (hyper = falloc((int64_t)S * W)) != NULL;
        for (int s = 0; s < S && ok; s++) {
            if (ids[s] < 0 || ids[s] >= c->vocab) { ok = 0; break; }
            float *x = hyper + (int64_t)s * W;
            q38_weight_row(&m->embed, ids[s], x);
            for (int b = 1; b < C; b++) memcpy(x + (int64_t)b * H, x, (size_t)H * sizeof(float));
        }
    }
    if (ok) {
        ch->mx_rows = rows; ch->mx_conv = e;
        m->mux_rows = rows;   /* the host's PLE rows read each row's history (q38cc_ple_rows) */
        n = q38cc_forward(m, ids, S, 0, S, hyper, 0, NULL, logit);
        m->mux_rows = NULL;
        ch->mx_rows = NULL; ch->mx_conv = NULL;
    }
    free(hyper);
    free(e);
    if (ch->failed && !failed_before) return 0;   /* lost: every place's state rebuilt on the host */
    if (ch->conv_cur >= 0) q38cc_conv_load(ch, ch->conv_cur);
    if (n) {
        ch->mux_steps++; ch->mux_rows += (unsigned long long)S;
        for (int s = 0; s < S; s++) {   /* each conversation's record, as q38_forward_rows keeps it */
            Q38Seq *q = rows[s].seq;
            q->kv_len = rows[s].pos + 1;
            if (q->kvp.len > rows[s].pos) q->kvp.len = rows[s].pos;
            kv_prefix_record(&q->kvp, ids + s, rows[s].pos, 1);
        }
    }
    return n;
}
static void q38cc_mux_report(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->conv) return;
    fprintf(stderr, "[chain] qwen38: KV_SLOTS=%d: %llu decode steps of several conversations on the card (%llu rows, %.2f a step), "
                    "%llu on the CPU's path; %d conversation%s state on the card, %llu handed over\n",
            g_q38_mux_slots, ch->mux_steps, ch->mux_rows, ch->mux_steps ? (double)ch->mux_rows / (double)ch->mux_steps : 0.0,
            ch->mux_host_steps, ch->nconv, ch->nconv == 1 ? "'s" : "s'", ch->conv_handed);
}
/* A request after the chain stopped with the device alive (q38cc_recover): the chain again where the wait is over.
 * The chain was off for the rest of the process, every later request on the per-matrix path, as after a lost
 * device; the Vulkan chain has come back since q38c_retry. q38cc_recover left the state on the host and the CPU ran
 * from there: the rows only the pages' codes held are decoded into the host's (q38cc_host_kv), the mirrors go back to
 * the card's free memory and the next forward makes them from the host's rows as a parked conversation's are, the
 * DeltaNet and PLE state go up with it. One conversation; a lost device, or frames that will not finish, stay as
 * they are. 1: the chain is on again. */
static int q38cc_retry(Model *m) {
    Q38CChain *ch = q38cc_of(m);
    if (g_cuda_chain || !ch || !ch->ok || !ch->failed || !g_q38cc_soft || ch->conv || g_q38_mux_slots > 1 || m->mux_rows) return 0;
    if (cc_lost()) return 0;
    if (--g_q38cc_wait > 0) return 0;
    if (!cc_finish()) return 0;
    q38cc_host_kv(m);
    q38cc_mirror_free(ch, &m->c);
    ch->dn_where = Q38CC_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    ch->park = 0; ch->lz_h = NULL;
    ch->failed = 0; g_cuda_chain = 1;
    /* the RAM caches' slots q38cc_recover took back (q38cc_dm_caps_back), where every expert is on the card */
    if (ch->dm_on && !q38cc_dm_able(ch, m)) { ch->dm_on = 0; q38cc_dm_recheck(m); }
    fprintf(stderr, "[chain] qwen38: back on the card after its stop (%d so far); the state goes up from the host's\n", g_q38cc_soft);
    return 1;
}
static int q38cc_lost_at;   /* the source line of the step's last failed op (the lost message names it) */
static int q38cc_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                         int want_streams, float *mixed_h, float *logit) {
    Q38CChain *ch = q38cc_of(m);
    /* a multiplexed step only through q38cc_mux_step (its rows' places in ch->mx_conv) */
    if (!g_cuda_chain || (m->mux_rows && !(ch && ch->mx_rows))) return 0;
    if (!ch || !ch->ok || ch->failed) return 0;
    /* the card refused this conversation's memory (below): its steps on the per-matrix path, until a forward from the
     * start or of fewer positions than were refused (another conversation, or a prefix of this one) */
    if (ch->park) {
        if (pos_base > 0 && pos_base + S >= ch->park) return 0;
        fprintf(stderr, "[chain] qwen38: a forward at position %d after %d positions were refused: the chain tries the card again\n",
                pos_base, ch->park);
        ch->park = 0;
    }
    ch->lz_h = NULL;   /* hyper_all is this forward's from here on */
    q38cc_lend_back(ch, m);   /* and the arena's end the last prompt borrowed the experts' again */
    if (S > Q38CC_DM_ROWS) { if (ch->hp_rows < (1 << 30)) ch->hp_rows += S; }
    else if (ch->hp_rows) q38cc_heat_prompt(ch, m);   /* the prompt's heat in a decode step's measure */
    const Q38Row *mx = ch->mx_rows;
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, E = c->experts, V = c->vocab;
    /* The K/V a prompt writes on the host, for all its rows, before anything of it: a block given back between two
     * of its chunks or segments left a layer-major prompt's layers hybrid past what its plan had (a 12564-token
     * prompt on 7.4 GiB of free VRAM went chunk by chunk, 5.8 -> 54 s) */
    if (S > Q38CC_DM_ROWS && !mx) q38cc_loan_check(ch, m, S);
    int CH = q38cc_rows_for_card(ch->dev), rows = S < CH ? S : CH;
    /* A verify's state copies with the first decode step, while the card has room, and beside a card short of the
     * experts no verify deeper than they are: a deeper one came after a long prompt had taken what the card left
     * (7.4 GiB free: a lookup verify's 4 and 5 copies refused, the verify on the CPU, whose matmuls found no memory
     * either, and the device given up). As many as the head drafts (60 MiB each for Qwen4-35B-A3B; one below half
     * of the experts on the card): a lookup's second there took that from a long prompt's loan of the arena (6 GiB
     * free: a 12564-token prompt 7.5 -> 11.2 s). Elsewhere the head's drafts', the deeper ones as they come. */
    if (!ch->spec_pre && !mx && !q38cc_df(m) && S <= Q38CC_DM_ROWS) {   /* at the first decode step: the prompt's buffers placed first */
        ch->spec_pre = 1;
        const int shortc = ch->pool_of != NULL || ch->promo_partial;
        const int want = m->mtp && m->mtp_drafts > 0 ? m->mtp_drafts : shortc ? 1 : 0;
        if (want > 0) {
            (void)q38cc_spec_slots(ch, m, want);
            if (shortc) g_q38_spec_cap = ch->snap_slots > 0 ? ch->snap_slots : 1;
        }
    }
    if (m->snap_rows > 0 && !q38cc_spec_slots(ch, m, m->snap_rows)) {
        g_q38_spec_cap = ch->snap_slots > 0 ? ch->snap_slots : 1;   /* the next verifies within the copies held */
        fprintf(stderr, "[chain] qwen38: device memory for a verify's %d copies refused; this verify on the CPU\n", m->snap_rows);
        return 0;
    }
    /* What the forward needs on the card and in page-locked memory, asked for one at a time: a refusal names its
     * buffer, its size where it is known here and the card's free memory. One line for all of them ("device memory
     * for 16 rows refused") left an 8 GB card's cause unsaid (#3553). The mirrors then go back to the card's free
     * memory, and the chain sits this conversation out (park): its steps on the per-matrix path, the next one's on the
     * card again. It was off for the rest of the process, every later request on the per-matrix path. Several
     * conversations on the card (KV_SLOTS) leave it off, as before: their states are not this one's to rebuild. */
    {
        const char *what = NULL; size_t asked = 0; int pinned = 0;
        if (!mx && !q38cc_mirror(ch, m, pos_base + S)) what = "the K/V mirrors";
        else if (!q38cc_kvq_bufs(ch, m, S, rows)) what = "the 4-bit K/V's float16 reads";
        else if (!q38cc_scratch(ch, m, rows)) what = "a chunk's buffers";
        else if (want_streams && !cc_reserve(&ch->hypd, asked = (size_t)rows * W * 4, CC_DOWN)) { what = "the streams' rows"; pinned = 1; }
        else if (nlogits > 2 && !cc_reserve(&ch->outd, asked = (size_t)nlogits * V * 4, CC_DOWN)) { what = "the rows' logits"; pinned = 1; }
        else if (mixed_h && !cc_reserve(&ch->find, asked = (size_t)rows * H * 4, CC_DOWN)) { what = "the mixed rows"; pinned = 1; }
        if (what) {
            size_t fr = 0, tot = 0;
            if (!coli_cuda_mem_info(ch->dev, &fr, &tot)) fr = 0;
            const int all = (mx || ch->conv) != 0;
            char sz[48] = "";
            if (asked) snprintf(sz, sizeof sz, ", %.1f MiB", asked / 1048576.0);
            fprintf(stderr, "[chain] qwen38: %s memory for %s refused (%d rows at %d positions%s; %.0f MiB free on the card); %s\n",
                    pinned ? "page-locked" : "device", what, rows, pos_base + S, sz, fr / 1048576.0,
                    all ? "the chain off, every step on the per-matrix path"
                        : "this conversation on the per-matrix path, the next one on the card again (a lower --vram or --ctx "
                          "leaves the chain room)");
            q38cc_mirror_free(ch, c);   /* off or parked: its mirrors would hold the card the per-matrix path reads beside */
            if (all) ch->failed = 1;
            else ch->park = pos_base + S;
            return 0;
        }
    }
    Q38CCSrv *sv = NULL;   /* a decode step's pooled slots on the server's threads (q38cc_srv_of) */
    int pd = -1; double pd_t0 = 0;   /* a decode step's path for its pooled experts (q38cc_pd_begin) and its start */
    const int greedy = !mixed_h && q38cc_greedy_ok(m, S, nlogits);   /* the rows' argmax only (q38_forward sized logit for it) */
    if (greedy && (!cc_reserve(&ch->outdev, (size_t)nlogits * V * 4, CC_DEV) || !cc_reserve(&ch->gpick, (size_t)nlogits * 8, CC_DOWN))) {
        if (cc_lost()) { q38cc_lost_at = __LINE__; goto lost; }
        fprintf(stderr, "[chain] qwen38: device memory for a greedy step's logits refused; this step on the CPU\n");
        return 0;
    }
    int half = c->rotary_dim / 2;
    int snapped = 0;
    if (q38cc_df(m)) {   /* DFlash2's drafter: a chunk's rows, or a layer-major segment's */
        int need = rows;
        if (S > rows && q38cc_layer_major()) { int SEG = (q38cc_lm_rows() / rows > 0 ? q38cc_lm_rows() / rows : 1) * rows; need = S < SEG ? S : SEG; }
        if (!df_reserve(&g_q38_df, need, m->kv_cap)) {   /* and its weights off the device, as qwen36's */
            fprintf(stderr, "[dflash] device memory for the drafter's rows refused: drafts off, the drafter's memory back to the chain\n");
            cc_finish(); df_free(&g_q38_df);
        }
    }
    double w0 = ch->wait_ms, h0 = ch->host_ms;
    ch->pc_prompt = q38cc_pc_take(ch, m, S);   /* a short prompt's pooled experts on the CPU */
    pd = q38cc_pd_begin(ch, S); pd_t0 = now_s();
    if (S > Q38CC_DM_ROWS && ch->pool_of) { if (ch->pc_prompt) ch->pc_took++; else ch->pc_staged++; }
    /* a prompt of one chunk and Q38_LM_ONE_MIN rows or more (1024; 0 never) layer by layer too: its streams in BF16 between
     * the ops (on a Radeon 8060S 1686 tokens 0.83 -> 0.81 s, 8190 3.25 -> 3.08 s); a short one's layers cost more that way (36 rows
     * 0.148 -> 0.160 s) */
    static int lm_one = -1;
    if (lm_one < 0) { const char *e = getenv("Q38_LM_ONE_MIN"); lm_one = e && *e ? atoi(e) : 1024; }
    if ((S > rows || (lm_one > 0 && S >= lm_one && S > Q38CC_DM_ROWS)) && rows > Q38CC_DM_ROWS && E > 0 && ch->dm_on && q38cc_layer_major() && !mixed_h &&
        m->snap_rows <= 0) {
        int r = q38cc_forward_lm(m, ch, ids, S, pos_base, nlogits, hyper_h, want_streams, logit, rows);
        ch->hyp = NULL; ch->hoff = 0;   /* the streams' ops back on hyper, however it ended */
        if (r < 0) { q38cc_lost_at = __LINE__; goto lost; }
        if (r == 2) { q38cc_dm_end(ch); return 0; }   /* stopped: not taken */
        if (r > 0) { q38cc_dm_end(ch); ch->snap_valid = 0; ch->forwards++; return 1; }
    }
    for (int c0 = 0; c0 < S; c0 += rows) {
        if (coli_prompt_break()) { q38cc_pd_end(ch, S, pd, 0); q38cc_dm_end(ch); return 0; }   /* a served prompt's stop, between two chunks */
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0;
        int ns = m->snap_rows - c0 < n ? m->snap_rows - c0 : n;   /* the rows of this chunk a verify copies */
        if (ns < 0) ns = 0;
        if (ns) snapped = c0 + ns;
        if (half) {
            const float *den = q38cc_rope_den(c, half);
            float *cs = (float *)cc_ptr(ch->cs); ch->csd_n = 0;
            for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
                /* a picture's rows by their 3D positions (q38_rope_at); a multiplexed step's rows never hold one */
                float ang = (mx ? (float)mx[c0 + s].pos : q38_rope_at(m, pb + s, j)) / (j < 256 ? den[j] : powf(c->theta, (float)(2 * j) / c->rotary_dim));
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        if (c->ple_layer >= 0 && c->ple_layer < L) q38cc_ple_rows(m, ids, c0, n, ch->host_emb);
        /* the routed experts in the frame (the table before the frame): a decode-sized step's every
         * layer, a prompt chunk's layers whose experts are all on the device or in the host pool (a
         * layer with some on the host keeps the host's step there) */
        int dm = E > 0 && ch->dm_on;
        if (dm && !q38cc_dm_begin(ch, m, n)) {
            if (cc_lost()) { q38cc_lost_at = __LINE__; goto lost; }
            fprintf(stderr, "[chain] qwen38: the routed experts' buffers or table refused; the host's step from here on\n");
            q38cc_dm_end(ch); ch->dm_on = dm = 0;
            q38cc_dm_caps_back(ch, m);
        }
        if (dm) memset(ch->dm_ran, 0, (size_t)L);
        /* a short prompt's chunk with the pool's slots on the CPU: two lanes (q38cc_chunk_lanes) */
        int lanes = !mx && dm && q38cc_lanes_on() && n >= q38cc_lanes_min() && ns == 0 && g_q38cc_snap_k <= 0 && q38cc_pc_step(ch, n) && q38cc_dm_tab(ch, n) == ch->dm_tabd;
        for (int i = 0; i < L && lanes; i++) lanes = !ch->dm_part[i];
        if (lanes && !q38cc_lane_ready(ch, m, n)) {
            if (cc_lost()) { q38cc_lost_at = __LINE__; goto lost; }
            lanes = 0;
        }
        if (lanes) {
            if (!q38cc_frame_begin(ch) || !q38cc_push_state(ch, m, pb) ||
                !q38cc_chunk_lanes(ch, m, ids, c0, n, pb, S, nlogits, hyper_h, want_streams, mixed_h)) { q38cc_lost_at = __LINE__; goto lost; }
            if (want_streams) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);
            if (mixed_h) memcpy(mixed_h + (size_t)c0 * H, cc_ptr(ch->find), (size_t)n * H * 4);
            for (int i = 0; i < L; i++) if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            ch->dn_where = Q38CC_DEV; ch->host_zero = 0;
            continue;
        }
        if (ch->la) q38la_idle(ch->la);   /* Q38_LOOKAHEAD: no read of the last forward's in flight */
        if (dm && (sv = q38cc_srv_of(ch, m, n)))
            q38cc_srv_open(sv, (const volatile unsigned *)cc_ptr(ch->dm_dfl), (volatile unsigned *)cc_ptr(ch->dm_hfl),
                           (const float *)cc_ptr(ch->mixd), (float *)cc_ptr(ch->dm_hy));
        if (dm) cc_host_wait_arm(ch->dm_hfl);
        if (ch->hg_t > 0) {   /* the host's time between a decode step's frame and this one */
            const double g = now_s() - ch->hg_t;
            if (n <= Q38CC_DM_ROWS && g < 0.004) { ch->hg_sum += g; ch->hg_n++; }   /* not a request's turn between them */
            ch->hg_t = 0;
        }
        if (!q38cc_frame_begin(ch) || !q38cc_hyper_in(ch, hyper_h + (size_t)c0 * W, n, W, g_q38cc_hyper_one) ||
            !(mx ? q38cc_mux_push(ch, m, c0, n) : q38cc_push_state(ch, m, pb))) { q38cc_lost_at = __LINE__; goto lost; }
        if (dm && q38cc_dm_tab(ch, n) == ch->dm_tabb && !q38cc_stage_from(ch, m, 0)) { q38cc_lost_at = __LINE__; goto lost; }   /* the first staged layer's copy */
        int ok = 1, pending = 0, pend_i = -1;   /* pend_i: the hybrid layer the host serves after recording the next */
        unsigned pend_v = 0;
        const int hs = dm && q38cc_hs_on(ch, n);   /* a decode step's host shares on their own thread (q38cc_hs_post) */
        int hs_used = 0;
        CcBuf *routed = ch->routed;              /* where the layer before left its routed sum */
        for (int i = 0; i < L && ok; i++) {
            Layer *l = &m->L[i];
            /* the layer before's combine and apply in this layer's first norm's launch, where nothing reads or writes the
             * streams between them (the PLE layer, DFlash2's tap) */
            const int fuse = pending && i != c->ple_layer && !q38cc_df(m);
            if (pending && !fuse) ok = q38cc_moe_apply(ch, m, n, routed);
            if (ok && pending && !fuse) q38cc_df_tap(m, ch, i - 1, n, 0);   /* DFlash2's drafter: layer i - 1's rows */
            if (ok && i == c->ple_layer) ok = mx ? q38cc_ple_mx(ch, m, n, c0) : q38cc_ple(ch, m, n, c0, ns);
            ok = ok && (fuse ? q38cc_moe_apply_read(ch, m, n, routed, &l->attn_gr, ch->o_an[i], ch->inj_a)
                             : q38cc_gr_read(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a));
            if (ok) q38cc_df_mix(m, ch, i, n, 0);
            ok = ok && (c->is_attn[i] ? (mx ? q38cc_attention_mx(ch, m, l, i, n, c0) : q38cc_attention(ch, m, l, i, n, pb))
                                      : (mx ? q38cc_deltanet_mx(ch, m, l, i, n, c0) : q38cc_deltanet(ch, m, l, i, n, c0, ns)));
            ok = ok && q38cc_apply_read(ch, m, ch->inj_a, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m);
            if (ok && dm && (n <= Q38CC_DM_ROWS || !ch->dm_part[i] || q38cc_prompt_hybrid())) {   /* routed in the frame; a hybrid layer's host share once the next is recorded */
                unsigned v = 0;
                ch->dm_ran[i] = 1;
                if (q38cc_ms_layer(ch, m, i, n)) {   /* Q38_MISS_STAGE: served before its sum, the card's call of the staged experts between */
                    ok = q38cc_ms_ready(ch, m) && q38cc_dm_layer_a(ch, m, l, i, n, &v);
                    if (ok && pend_v) { ok = q38cc_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }
                    ch->ms_n = 0;
                    ch->ms_want = !ch->ms_bad;
                    if (ok && v) ok = q38cc_dm_serve(ch, m, i, n, v);
                    ch->ms_want = 0;
                    ok = ok && q38cc_dm_layer_b(ch, m, i, n, v);   /* the card's and the host's slots; their copy lands meanwhile */
                    if (ok && ch->ms_n) {
                        CcEw add = {CC_EW_ADD, n * H, H, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                        ok = q38cc_ms_card(ch, m, i, n) && cc_ew(ch->dm_y, ch->dm_y, ch->ms_y, NULL, NULL, &add);
                    }
                    ch->ms_n = 0;
                    pend_i = -1; routed = ch->dm_y; pending = 1;
                    continue;
                }
                ok = q38cc_dm_step(ch, m, l, i, n, sv, hs, &pend_i, &pend_v, &hs_used);   /* the share handed over at the signal */
                routed = ch->dm_y; pending = 1;
                continue;
            }
            ok = ok && cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H);
            if (ok && pend_v) { ok = q38cc_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }   /* before a wait for the frame */
            double t0 = now_s();
            ok = ok && cc_submit(1);   /* A1 */
            m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
            if (!ok) break;
            if (hs_used) { ok = q38cc_hs_join(0); hs_used = 0; if (!ok) break; }
            if (mx) q38cc_kv_down_mx(ch, m, i, n, c0); else q38cc_kv_down(ch, m, i, n, pb);
            ok = q38cc_frame_begin(ch) && q38cc_shared(ch, m, l, i, n) && cc_submit(0);   /* A2 */
            double t1 = now_s();
            if (ch->la) q38la_idle(ch->la);
            q38_moe_ex(m, l, i, (const float *)cc_ptr(ch->mixd), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), 1);
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * H * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && q38cc_frame_begin(ch);
            routed = ch->routed; pending = 1;
        }
        int lo0 = S - nlogits > c0 ? S - nlogits - c0 : 0, lo_n = n - lo0;   /* this chunk's logit rows */
        int need_final = mixed_h || (lo0 < n && c0 + n > S - nlogits);
        const int fin_fuse = need_final && !q38cc_df(m);   /* the last combine and apply in the final norm's launch */
        if (ok) ok = fin_fuse ? q38cc_moe_apply_read(ch, m, n, routed, &m->final_gr, ch->o_fn, NULL) : q38cc_moe_apply(ch, m, n, routed);
        if (ok) { q38cc_df_tap(m, ch, L - 1, n, 0); q38cc_df_ctx(m, n, pb); }
        if (ok && want_streams) ok = cc_copy(ch->hypd, 0, ch->hyper, 0, (size_t)n * W);
        if (ok && need_final && !fin_fuse) ok = q38cc_gr_read(ch, m, &m->final_gr, ch->o_fn, n, NULL);
        if (ok && mixed_h) ok = cc_copy(ch->find, 0, ch->mixed, 0, (size_t)n * H);
        if (ok && need_final && lo_n > 0 && c0 + n > S - nlogits) {
            int dst = c0 + lo0 - (S - nlogits);
            ok = cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)lo0 * H, greedy ? ch->outdev : ch->outd, (size_t)dst * V, lo_n);
            if (ok && greedy) ok = cc_pick_rows(ch->outdev, (size_t)dst * V, ch->gpick, V, lo_n);   /* one chunk: dst 0 */
        }
        double t0 = now_s();
        ok = ok && cc_submit(0);
        if (ok && pend_v) ok = q38cc_dm_serve(ch, m, pend_i, n, pend_v);   /* the last hybrid layer's, the tail recorded */
        /* a decode step's or a verify's frame, waited for alone: cc_finish waits for the copy stream too,
         * the experts the chain promotes, which land on their own (q38cc_promote_settle); a prompt
         * chunk's, everything (its stagings) */
        ok = ok && (n > Q38CC_DM_ROWS ? cc_finish() : cc_submit(1));
        if (ok && n <= Q38CC_DM_ROWS) ch->hg_t = now_s();
        if (hs_used) ok = q38cc_hs_join(!ok) && ok;   /* the host-share thread's jobs, joined either way */
        if (ch->la) q38la_idle(ch->la);
        if (sv) { ok = q38cc_srv_close(sv, ok, ch->dm_seq) && ok; q38cc_srv_books(ch); sv = NULL; }
        m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
        if (!ok || (dm && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) { q38cc_lost_at = __LINE__; goto lost; }
        if (dm) q38cc_dm_books(ch, m, n, pb);
        if (want_streams) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);
        if (mixed_h) memcpy(mixed_h + (size_t)c0 * H, cc_ptr(ch->find), (size_t)n * H * 4);
        if (mx) for (int s = 0; s < n; s++) {   /* each row's place: its row on the card, its state there */
            Q38ccConv *v = ch->mx_conv[c0 + s];
            for (int i = 0; i < L; i++) if (c->is_attn[i]) v->kv_valid[i] = mx[c0 + s].pos + 1;
            v->dn_where = Q38CC_DEV; v->host_zero = 0;
        } else {
            for (int i = 0; i < L; i++) if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            ch->dn_where = Q38CC_DEV; ch->host_zero = 0;
        }
    }
    q38cc_dm_end(ch);
    if (greedy) {
        const int *pk = (const int *)cc_ptr(ch->gpick);
        for (int r = 0; r < nlogits; r++) m->greedy_out[r] = pk[2 * r];
        m->greedy_done = 1;
        ch->greedy_rows += (unsigned long long)nlogits;
    } else memcpy(logit, cc_ptr(ch->outd), (size_t)nlogits * V * sizeof(float));
    ch->snap_valid = snapped;
    ch->forwards++;
    if (S <= Q38_SPEC_ROWS) { ch->dec_n++; ch->dec_wait_ms += ch->wait_ms - w0; ch->dec_host_ms += ch->host_ms - h0; }   /* a decode step, or a verify's */
    q38cc_pd_end(ch, S, pd, now_s() - pd_t0);
    if (S <= Q38CC_DM_ROWS && pd != 1 && !ch->pd_now) q38cc_pb_window(ch);   /* the CPU's rate, the bus's share */
    return 1;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    fprintf(stderr, "[chain] qwen38: a step of %d rows at position %d failed (%s, at line %d); the CPU runs from here on\n", S, pos_base,
            cc_lost() ? "the device lost to the chain" : "the device alive", q38cc_lost_at);
    q38cc_pd_end(ch, S, pd, 0);
    if (sv) { q38cc_srv_close(sv, 0, ch->dm_seq); q38cc_srv_books(ch); }
    q38cc_hs_lost(ch);   /* the host-share thread's jobs given up, the device let go */
    if (!cc_lost()) cc_finish();
    q38cc_dm_end(ch);
    if (mx) {   /* a multiplexed step: every place's conversation rebuilt on the CPU, the Model holding none */
        const Q38Row *keep = m->mux_rows;
        m->mux_rows = NULL; ch->mx_rows = NULL;
        g_cuda_chain = 0; ch->failed = 1;
        fprintf(stderr, "[chain] qwen38: a frame of a %d-conversation step failed; the CPU runs from here on\n", S);
        q38cc_mux_lost(m);
        m->mux_rows = keep;
        return 0;
    }
    q38cc_recover(m, pos_base);
    return 0;
}

/* The MTP head's rows from head row pos on are the host's (the CPU ran them): the device's
 * mirror of its layer behind them */
/* q38cc_streams_lazy's rows that overlap streams[0, S) brought down into the host's rows (a reader on the host: the head
 * on the CPU after the chain declined it); 1 when the host's rows hold them */
static int q38cc_streams_host(Model *m, const float *streams, int S) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->lz_h || !streams) return 1;
    const int W = m->c.hc_width;
    if (streams + (size_t)S * W <= ch->lz_h || streams >= ch->lz_h + (size_t)ch->lz_n * W) return 1;
    float *h = (float *)ch->lz_h;
    const int n = ch->lz_n;
    ch->lz_h = NULL; ch->lazy_back++;
    return !cc_lost() && cc_read(ch->hyper_all, 0, h, (size_t)n * W * 4);
}
static void q38cc_streams_drop(Model *m) { Q38CChain *ch = q38cc_of(m); if (ch) ch->lz_h = NULL; }
static void q38cc_mtp_host(Model *m, int pos) {
    Q38CChain *ch = q38cc_of(m);
    if (!ch || !ch->ok || !ch->mtp_on) return;
    int L = m->c.layers, R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    if (ch->kv_valid[L] > pos) ch->kv_valid[L] = pos;
    if (ch->kh_keep[L] > pos) ch->kh_keep[L] = pos;
    if (ch->pk_valid[L] > pos / R) ch->pk_valid[L] = pos / R;
}
/* The MTP head over S pairs on the device, as q38_mtp_rows runs them on the CPU (qwen38_chain.h's
 * q38c_mtp_rows, on CUDA): row s pairs the model's four streams (streams, row s) with the token
 * next[s], at head row pos_base+s. Its input: the embedding row's norm and fc_embedding added to
 * each stream's norm and fc_hidden (wiring a: one norm over the four streams); its layer:
 * attention over its own K/V mirror (its own RoPE base), the shared expert on the device and the
 * routed experts the host's step (q38_moe_ex over the head's own experts, the K/V rows down
 * meanwhile); with `logit`, the last row's mixer and lm_head; with `hidden`, the last row's
 * streams as the layer leaves them (what a deeper draft reads). settle: settled pairs (the
 * head's rows end there, mtp_len), else a deeper draft's tail row, which the settled pair at
 * that row overwrites before anything reads past it. With `pick` and the model's draft list
 * (draft_vocab.h), only the listed rows of lm_head are scored (cc_matmul_rows: each the bits the
 * whole lm_head gives it) and the card picks (cc_pick: the best, the lowest place on a tie, and its
 * probability): *pick and *pick_p, and 2 is returned; else 1 with logit. 0: not here (the CPU runs
 * it); a frame that fails gives the device up, the state on the CPU (q38cc_recover), and the CPU runs it. */
static int q38cc_mtp_rows(Model *m, const float *streams, const int *next, int S, int pos_base, float *logit,
                          float *hidden, int settle, int *pick, float *pick_p) {
    Q38CChain *ch = q38cc_of(m);
    if (!g_cuda_chain || !ch || !ch->ok || ch->failed || ch->park || !ch->mtp_on || S < 1 || cc_lost()) return 0;
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, E = c->experts, V = c->vocab, L = c->layers;
    int half = c->rotary_dim / 2, R = c->idx_ratio > 0 ? c->idx_ratio : 1;
    Layer *l = &m->L[L];
    Q38CCSrv *sv = NULL;   /* the head's experts on the pool's server (q38cc_head_pool) */
    if (!q38cc_mirror(ch, m, pos_base + S + 1)) return 0;
    {   /* the head's rows go a chunk of the card's rows at a time (below): the ring for such a chunk */
        const int ch_rows = q38cc_rows_for_card(ch->dev);
        if (!q38cc_kvq_bufs(ch, m, S, S < ch_rows ? S : ch_rows)) return 0;
    }
    /* the draft list scored on the card: the list (rebuilt by a request, tokens appended after) into
     * host memory the card reads, the listed lm_head rows, the pick */
    DraftVocab *dv = pick ? m->draft_vocab : NULL;
    ColiCudaTensor *lmt = dv ? q38cc_t(ch, &m->lm_head) : NULL;
    int vn = dv ? dv->list_n : 0;   /* matmul_rows takes the lm_head as the card holds it: f32, int8 rows or a GGUF's blocks */
    int voc = logit && lmt && vn > 0 && cc_matmul_rows_ready() && cc_pick_ready() &&
              cc_reserve(&ch->dv_ids, (size_t)V * 4, CC_UP) && cc_reserve(&ch->dv_y, (size_t)V * 4, CC_DEV) &&
              cc_reserve(&ch->dv_x, (size_t)H * 4, CC_DEV) && cc_reserve(&ch->dv_pick, 64, CC_DOWN);
    if (voc) {
        if (ch->dv_at != dv || ch->dv_gen != dv->list_gen || vn < ch->dv_n) {
            memcpy(cc_ptr(ch->dv_ids), dv->list, (size_t)vn * sizeof(int));
        } else if (vn > ch->dv_n) {
            memcpy((int *)cc_ptr(ch->dv_ids) + ch->dv_n, dv->list + ch->dv_n, (size_t)(vn - ch->dv_n) * sizeof(int));
        }
        ch->dv_at = dv; ch->dv_gen = dv->list_gen; ch->dv_n = vn;
    }
    int CH = q38cc_rows_for_card(ch->dev), rows = S < CH ? S : CH;
    if (!q38cc_scratch(ch, m, rows) || (hidden && !cc_reserve(&ch->hypd, (size_t)rows * W * 4, CC_DOWN)) ||
        !cc_reserve(&ch->fin, (size_t)rows * H * 4, CC_UP) || !cc_reserve(&ch->ones, (size_t)rows * C * 4, CC_DEV)) return 0;
    if (ch->ones != ch->ones_at) { ch->ones_at = ch->ones; ch->ones_n = 0; }   /* a new buffer: its ones to write */
    /* the head's experts on the card (q38cc_head_card) for a prompt's rows too: their routes and
     * the routed experts' scratch for `rows` (a prompt's head on the host's step took 100 ms of a
     * 452-token prompt's 700 on an i5-13500) */
    const size_t K = (size_t)c->topk;
    const int card_ok = ch->hd_tab && cc_reserve(&ch->hd_ids, (size_t)rows * K * 4, CC_DEV) && cc_reserve(&ch->hd_w, (size_t)rows * K * 4, CC_DEV) &&
                        cc_reserve(&ch->dm_hid, cc_moe_hid_floats(rows, (int)K, H, c->inter, E) * 4, CC_DEV) &&
                        cc_reserve(&ch->dm_y, (size_t)rows * H * 4, CC_DEV);
    /* the rows from pos_base on are rewritten: the mirror's watermarks behind them */
    if (ch->kv_valid[L] > pos_base) ch->kv_valid[L] = pos_base;
    if (ch->kh_keep[L] > pos_base) ch->kh_keep[L] = pos_base;
    if (ch->pk_valid[L] > pos_base / R) ch->pk_valid[L] = pos_base / R;
    /* a prompt's rows but its last Q38CC_MTP_TAIL leave only K and V (q38cc_attention_x's kvonly), as a chunk before the
     * last leaves them: the last chunk's other rows run apart (Q38_MTP_KV_ONLY=0: every row's attention, the last chunk whole) */
    static int kvo_on = -1;
    if (kvo_on < 0) { const char *e = getenv("Q38_MTP_KV_ONLY"); kvo_on = !(e && *e == '0'); }
    static int mlp_all = -1;
    if (mlp_all < 0) { const char *e = getenv("Q38_MTP_PROMPT_MLP"); mlp_all = e && *e == '1'; }
    for (int base = 0, n = 0; base < S; base += n) {
        n = S - base < rows ? S - base : rows;
        if (kvo_on && S - base <= rows && S - base > 2 * Q38CC_MTP_TAIL) n = S - base - Q38CC_MTP_TAIL;
        int pb = pos_base + base, last = base + n == S;
        float *fin_h = (float *)cc_ptr(ch->fin);
        /* a prompt's rows on the team (2048 rows' embeddings and angles took ~20 ms on one core of the host) */
        #pragma omp parallel for schedule(static) if(n >= 64)
        for (int s = 0; s < n; s++) q38_embed_row(m, next[base + s], pb + s + 1, fin_h + (size_t)s * H);
        if (half) {
            float *cs = (float *)cc_ptr(ch->cs); ch->csd_n = 0;
            #pragma omp parallel for schedule(static) if(n >= 64)
            for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
                float ang = (float)(pb + s) / powf(c->mtp_theta, (float)(2 * j) / c->rotary_dim);
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        int ones_ok = 1;
        if (n > ch->ones_n) {
            float *ones = (float *)malloc((size_t)n * C * sizeof(float));
            if (!ones) goto lost;
            for (int k = 0; k < n * C; k++) ones[k] = 1.f;
            ones_ok = cc_write(ch->ones, 0, ones, (size_t)n * C * 4);
            free(ones);
        }
        /* the rows' streams: still in hyper_all after the prompt that made them (q38cc_streams_lazy), else from the host */
        const float *sh = streams + (size_t)base * W;
        const int dev = ch->lz_h && sh >= ch->lz_h && sh + (size_t)n * W <= ch->lz_h + (size_t)ch->lz_n * W;
        if (dev) ch->lazy_rows += (unsigned long long)n;
        if (!q38cc_frame_begin(ch) ||
            !(dev ? cc_copy(ch->hyper, 0, ch->hyper_all, (size_t)(sh - ch->lz_h), (size_t)n * W) : q38cc_hyper_in(ch, sh, n, W, 0)) ||
            !ones_ok || !q38cc_push_kv(ch, m, L, pb)) goto lost;
        if (n > ch->ones_n) ch->ones_n = n;   /* ones are ones: written once for as many rows */
        CcNorm en = {n, H, 1, 0, H, H, 0, H, H, (int)ch->o_mtp_emb, 0, CC_NORM_ADD1, c->eps, 1.f};
        CcNorm hn = m->mtp_wiring == Q38_MTP_WHOLE_NORM
                        ? (CcNorm){n, W, 1, 0, W, W, 0, W, W, (int)ch->o_mtp_hid, 0, CC_NORM_ADD1, c->eps, 1.f}
                        : (CcNorm){n * C, H, C, 0, W, H, 0, W, H, (int)ch->o_mtp_hid, C, CC_NORM_ADD1, c->eps, 1.f};
        CcEw add = {CC_EW_HC_APPLY, n * W, H, C, 0, 1, 0, 0, 0, 0, 0, 1.f};   /* each stream += the embedding's row */
        int ok = cc_norm(ch->fin, ch->prm, ch->mixed, &en) && cc_matmul(q38cc_t(ch, &m->mtp_fc_emb), ch->mixed, 0, ch->blk, 0, n) &&
                 cc_norm(ch->hyper, ch->prm, ch->hn, &hn) && cc_matmul(q38cc_t(ch, &m->mtp_fc_hid), ch->hn, 0, ch->hyper, 0, n * C) &&
                 cc_ew(ch->hyper, ch->ones, ch->blk, NULL, NULL, &add);
        ok = ok && q38cc_gr_read(ch, m, &l->attn_gr, ch->o_an[L], n, ch->inj_a) && q38cc_attention_x(ch, m, l, L, n, pb, kvo_on && !last && !mlp_all);
        /* a chunk before the prompt's last: the head's K and V rows are all it leaves (the next chunk takes the streams
         * from the host again, and the hidden row and the draft come from the last chunk), so its MLP and routed experts
         * are not run. Q38_MTP_PROMPT_MLP=1 runs them anyway (the same K, V and draft) */
        if (!last && !mlp_all) {
            ok = ok && cc_submit(1);
            if (!ok) goto lost;
            q38cc_kv_down(ch, m, L, n, pb);
            if (settle) { ch->kv_valid[L] = pb + n; m->mtp_len = pb + n; }
            ch->mtp_rows += (unsigned long long)n; g_q38cc_mtp_rows += (unsigned long long)n; ch->mtp_kv_only_rows += (unsigned long long)n;
            continue;
        }
        ok = ok && q38cc_gr_apply(ch, m, ch->inj_a, n) && q38cc_gr_read(ch, m, &l->mlp_gr, ch->o_mn[L], n, ch->inj_m);
        const int card = card_ok;   /* the head's experts on the card */
        const int hyb = !card && ch->hd_base && ch->srv && ch->dm_dfl && n <= Q38CC_DM_ROWS;   /* on the pool's server */
        if (card) {   /* routed, computed and summed on the card (q38cc_head_card) */
            CcRoute rp = {n, E, c->topk, 0, 0, E, 0, 0, 0, c->topk, 0, c->topk, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            CcMoe mp = {n, c->topk, H, c->inter, ch->hd_fmt, 0, 0, 3, 0, 0, H, 0, c->topk, 0, c->topk, 0, H, -1, E, 0, ch->hd_fmt_d, 0, 0, 0, 0.f, 0.f};
            ok = ok && q38cc_router_route(ch, m, l, n, ch->hd_ids, ch->hd_w, NULL, NULL, NULL, 0, &rp) &&
                 q38cc_shared(ch, m, l, L, n) && cc_moe_xq(ch->hd_tab, ch->mixed, q38cc_mixq_take(ch, n), ch->hd_ids, ch->hd_w, ch->dm_hid, ch->dm_y, NULL, &mp) &&
                 q38cc_moe_apply(ch, m, n, ch->dm_y);
            ch->hd_card_rows += (unsigned long long)n;
        } else if (hyb) {   /* routed on the device, the server computes them while the card runs the shared expert, one frame */
            CcRoute rp = {n, E, c->topk, 0, 0, E, 0, 0, 0, c->topk, 0, c->topk, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            const unsigned v = ++ch->dm_seq;
            sv = ch->srv;
            cc_host_wait_arm(ch->dm_hfl);
            q38cc_srv_open(sv, (const volatile unsigned *)cc_ptr(ch->dm_dfl), (volatile unsigned *)cc_ptr(ch->dm_hfl),
                           (const float *)cc_ptr(ch->mixd), (float *)cc_ptr(ch->dm_hy));
            ok = ok && q38cc_router_route(ch, m, l, n, ch->hd_ids, ch->hd_w, ch->hd_idsd, ch->hd_wd, ch->dm_dfl, v, &rp);
            if (ok) q38cc_srv_post(sv, L, n, v, ch->hd_tg, ch->hd_td, (const int *)cc_ptr(ch->hd_idsd), (const float *)cc_ptr(ch->hd_wd), ch->hd_res, NULL, 0);
            ok = ok && q38cc_shared(ch, m, l, L, n) && cc_wait_host(ch->dm_hfl, 0, v) && q38cc_moe_apply(ch, m, n, ch->dm_hy);
            ch->hd_rows += (unsigned long long)n;
        } else {
            /* the routed experts the host's step: the frame ends at the router (A1), the shared expert
             * runs while the host routes them (A2) */
            ok = ok && cc_matmul(q38cc_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_submit(1);
            if (!ok) goto lost;
            q38cc_kv_down(ch, m, L, n, pb);
            ok = q38cc_frame_begin(ch) && q38cc_shared(ch, m, l, L, n) && cc_submit(0);
            double t1 = now_s();
            q38_moe_ex(m, l, L, (const float *)cc_ptr(ch->mixd), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), 1);
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * H * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && q38cc_frame_begin(ch) && q38cc_moe_apply(ch, m, n, ch->routed);
        }
        if (ok && last && hidden) ok = cc_copy(ch->hypd, 0, ch->hyper, (size_t)(n - 1) * W, (size_t)W);
        if (ok && last && logit)
            ok = q38cc_gr_read(ch, m, &m->mtp_mixer, ch->o_mtp_mix, n, NULL) &&
                 (voc ? (n == 1 ? cc_matmul_rows(lmt, ch->dv_ids, ch->mixed, ch->dv_y, vn)
                                : (cc_copy(ch->dv_x, 0, ch->mixed, (size_t)(n - 1) * H, (size_t)H) && cc_matmul_rows(lmt, ch->dv_ids, ch->dv_x, ch->dv_y, vn))) &&
                        cc_pick(ch->dv_y, ch->dv_pick, vn)
                      : cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)(n - 1) * H, ch->outd, 0, 1));
        ok = ok && cc_submit(1);
        if (sv) { ok = q38cc_srv_close(sv, ok, ch->dm_seq) && ok; q38cc_srv_books(ch); sv = NULL; }
        if (!ok || (hyb && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) goto lost;
        if (hyb || card) q38cc_kv_down(ch, m, L, n, pb);
        if (settle) { ch->kv_valid[L] = pb + n; m->mtp_len = pb + n; }
        if (last && hidden) memcpy(hidden, cc_ptr(ch->hypd), (size_t)W * sizeof(float));
        if (last && logit && voc) {
            const void *pk = cc_ptr(ch->dv_pick);
            const int b = ((const int *)pk)[0];
            *pick = dv->list[b >= 0 && b < vn ? b : 0]; if (pick_p) *pick_p = ((const float *)pk)[1];
            ch->drafts++; ch->dv_drafts++;
        } else if (last && logit) { memcpy(logit, cc_ptr(ch->outd), (size_t)V * sizeof(float)); ch->drafts++; }
        ch->mtp_rows += (unsigned long long)n; g_q38cc_mtp_rows += (unsigned long long)n;
    }
    return voc ? 2 : 1;
lost:   /* a frame failed: the device is gone; the CPU takes over, the head too */
    if (sv) { q38cc_srv_close(sv, 0, ch->dm_seq); q38cc_srv_books(ch); }
    if (!cc_lost()) cc_finish();
    q38cc_recover(m, m->kv_len);
    return 0;
}
static void q38cc_report(Model *m) {
    Q38CChain *ch = m ? q38cc_of(m) : NULL;
    if (!ch || !ch->ok || !ch->forwards) return;
    CcStats st; cc_stats(&st);
    fprintf(stderr, "[chain] qwen38: %llu forwards, %llu frames (%llu ops, %llu matmuls), %.1f ms waiting for the device, "
                    "%.1f ms of routed experts on the host, %.1f MiB on the device; per decode step %.2f ms waiting, %.2f ms of experts (%llu steps)\n",
            ch->forwards, st.frames, st.ops, st.matmuls, ch->wait_ms, ch->host_ms, st.dev_bytes / 1048576.0,
            ch->dec_n ? ch->dec_wait_ms / ch->dec_n : 0.0, ch->dec_n ? ch->dec_host_ms / ch->dec_n : 0.0, ch->dec_n);
    if (ch->dm_steps)
        fprintf(stderr, "[chain] qwen38: %llu layer steps with the routed experts in the frame, %llu of them hybrid "
                        "(%llu slots on the host in %.1f ms, %.1f ms waiting for the device's routes), %llu slots from the host pool\n",
                ch->dm_steps, ch->dm_hyb, ch->dm_pairs, ch->dm_host_ms, ch->dm_spin_ms, ch->pool_reads);
#ifdef COLI_SYCL
    if (ch->p2_merges)
        fprintf(stderr, "[chain] qwen38: SYCL two-card decode: %llu peer row merges submitted\n", ch->p2_merges);
#endif
    if (ch->p2_steps || ch->p2_chunks || ch->peer_slots)
        fprintf(stderr, "[chain] qwen38: other cards: %llu decode layer steps and %llu prompt chunks' layers with their slots in the frame, "
                        "%llu slots through the host's step\n", ch->p2_steps, ch->p2_chunks, ch->peer_slots);
    if (ch->late_on)
        fprintf(stderr, "[chain] qwen38: %llu missed slots on the device from the RAM cache (%.1f ms reading them, %.1f us a slot), "
                        "%llu left to the CPU\n", ch->late_slots, ch->late_ms,
                ch->late_slots ? ch->late_ms * 1e3 / (double)ch->late_slots : 0.0, ch->late_left);
    if (ch->la)
        fprintf(stderr, "[chain] qwen38: look-ahead: %llu layers' guesses, %llu experts read one layer early (%.1f ms), %llu of them "
                        "routed there (%.0f%%), %.1f ms waited for the reads in %llu steps\n",
                ch->la->posted, ch->la->reads, ch->la->read_ms, ch->la->used,
                ch->la->reads ? 100.0 * (double)ch->la->used / (double)ch->la->reads : 0.0, ch->la->wait_ms, ch->la->wait_n);
    if (ch->ms_layers)
        fprintf(stderr, "[chain] qwen38: Q38_MISS_STAGE: %llu prompt layer steps had %llu missed experts (%.1f GiB) copied to the card "
                        "in %.1f ms, %llu slots computed there, %llu left to the host\n",
                ch->ms_layers, ch->ms_experts, ch->ms_bytes / 1073741824.0, ch->ms_copy_ms, ch->ms_slots, ch->ms_left);
    if (ch->lmh_prompts)
        fprintf(stderr, "[chain] qwen38: Q38_LM_HYBRID: %llu prompts layer by layer with hybrid layers, %llu of their layer steps "
                        "staged their missed experts once a segment (Q38_LM_HYBRID=0: chunk by chunk); %.1f ms routing the chunks, "
                        "%.1f ms staging (the RAM cache and the disk, the copies), %.1f ms recording the chunks and serving the host's slots\n",
                ch->lmh_prompts, ch->lmh_layers, ch->lmh_route_ms, ch->lmh_stage_ms, ch->lmh_chunk_ms);
    if (ch->lm_all_ms > 0)
        fprintf(stderr, "[chain] qwen38: layer-major prompts: %.1f ms in all, %.1f ms the layers' first passes (attention, DeltaNet), "
                        "%.1f ms the expert passes of layers not hybrid; %llu with a chunk's frame in flight in the first passes "
                        "(" COLI_GPU_SW "_CHAIN_LM_PIPE=0: each waited for); %.1f ms before the first segment, %.1f ms the segments' streams up, "
                        "%.1f ms after the last layer (%.1f its last frames, %.1f the promotions picked)\n", ch->lm_all_ms, ch->lm_attn_ms, ch->lm_moe_ms,
                ch->lm_pipe, ch->lm_pre_ms, ch->lm_up_ms, ch->lm_post_ms, ch->lm_fin_ms, ch->lm_pick_ms);
    if (q38cc_lm_prof() && ch->lm_all_ms > 0)
        fprintf(stderr, "[chain] qwen38: Q38_LM_PROF: the first passes' device time, each part waited for: %.1f ms the PLE, %.1f ms the "
                        "streams' read, %.1f ms attention, %.1f ms DeltaNet, %.1f ms the streams' write; the expert passes: %.1f ms the groups' "
                        "reads, routers and routes, %.1f ms their routed experts (%llu calls, %llu rows), %.1f ms the chunks' copies and the shared expert, %.1f ms the "
                        "streams' write, %.1f ms the rest of a chunk's frame, %.1f ms the host's books (%.1f %.1f %.1f %.1f %.1f)\n", ch->lm_prof_ms[0],
                ch->lm_prof_ms[1], ch->lm_prof_ms[2], ch->lm_prof_ms[3], ch->lm_prof_ms[4], ch->lm_prof_ms[5], ch->lm_prof_ms[6],
                ch->lm_prof_rows[1], ch->lm_prof_rows[0], ch->lm_prof_ms[7], ch->lm_prof_ms[8], ch->lm_prof_ms[9], ch->lm_prof_ms[10],
                ch->lm_bk_ms[0], ch->lm_bk_ms[1], ch->lm_bk_ms[2], ch->lm_bk_ms[3], ch->lm_bk_ms[4]);
    if (ch->hc_apn || ch->hc_segn)
        fprintf(stderr, "[chain] qwen38: Q38_HC_APPLY_NORM: %llu hyper-connection reads of a prompt chunk normed by its apply in one pass, "
                        "%llu of a layer-major segment's chunk (Q38_HC_SEG_NORM); %llu with down's int8 tiles and inject's sums from "
                        "that pass (COLI_CUDA_APPLY_NORM_RQ=0: from f16 rows), %llu of the segments' chunks\n", ch->hc_apn, ch->hc_segn,
                ch->hc_apq, ch->hc_segq);
    if (ch->hc_bf16_segs)
        fprintf(stderr, "[chain] qwen38: Q38_HC_BF16: %llu layer-major segments with their streams in BF16 (Q38_HC_BF16=0: floats)\n",
                ch->hc_bf16_segs);
    if (ch->hc_ronly)
        fprintf(stderr, "[chain] qwen38: Q38_HC_RONLY: %llu hyper-connection reads of a prompt chunk with hn never in floats (the norm's "
                        "factors and f16 copy, the mix from the residual)\n", ch->hc_ronly);
    if (ch->mg_wide_layers)
        fprintf(stderr, "[chain] qwen38: Q38_LM_ROUTE_ONCE: %llu hybrid layer steps read their segment's mixer rows once, for the routes and "
                        "the groups (Q38_LM_ROUTE_ONCE=0: again in each group)\n", ch->mg_wide_layers);
    if (ch->lend_groups)
        fprintf(stderr, "[chain] qwen38: %llu prompts borrowed the expert arena's end for a group's scratch alone, their segments "
                        "as the card holds them\n", ch->lend_groups);
    if (ch->lend_down)
        fprintf(stderr, "[chain] qwen38: %llu residents at the arena's end took a spare pool place before a loan, their bytes copied "
                        "from the card\n", ch->lend_down);
    if (ch->lends)
        fprintf(stderr, "[chain] qwen38: %llu long prompts (%llu rows) borrowed the expert arena's end for their streams and a group's "
                        "scratch: %llu residents out for them (%.0f ms), %llu back from the pool and %llu from the file (%.0f ms; "
                        "" COLI_GPU_SW "_CHAIN_LEND=0: none)\n", ch->lends, ch->lend_rows, ch->lend_out, ch->lend_ms, ch->lend_pool, ch->lend_file,
                ch->lend_back_ms);
    if (ch->lmh_full_layers)
        fprintf(stderr, "[chain] qwen38: Q38_LM_HYBRID_CARD: %llu hybrid layer steps ran with every expert their rows took on the "
                        "card (the staging held the misses and the pooled ones), %llu with the host's slots (Q38_LM_HYBRID_CARD=0: all)\n",
                ch->lmh_full_layers, ch->lmh_part_layers);
    if (ch->lm_books_late)
        fprintf(stderr, "[chain] qwen38: %llu layer-major layers' books kept after the next layer's first pass, no wait at their end "
                        "(" COLI_GPU_SW "_LM_BOOKS_LATE=0: each waited for)\n", ch->lm_books_late);
    if (ch->lmh_pool_layers)
        if (ch->lm_async_layers)
            fprintf(stderr, "[chain] qwen38: " COLI_GPU_SW "_CHAIN_LM_ASYNC: %llu layer-major expert passes waited once (%llu chunks without a "
                            "wait each; " COLI_GPU_SW "_CHAIN_LM_ASYNC=0: each chunk waited for)\n", ch->lm_async_layers, ch->lm_async_chunks);
        if (ch->pa_layers)
            fprintf(stderr, "[chain] qwen38: Q38_LM_POOL_AHEAD: %llu hybrid layer steps' pooled experts (%llu, %.1f GiB) copied as their "
                            "first pass ran, %llu of them read by the routes, %llu copied after them; %llu steps' misses (%llu) read from "
                            "the file beside it, %.1f ms waited for the reads after the routes, %llu steps' copied in the pass (Q38_LM_POOL_AHEAD=0: after the routes)\n",
                    ch->pa_layers, ch->pa_experts, ch->pa_bytes / (1 << 30), ch->pa_used, ch->pa_after, ch->pa_mlayers, ch->pa_mexperts, ch->pa_join_ms, ch->pa_early);
        fprintf(stderr, "[chain] qwen38: Q38_LM_HYBRID_POOL: %llu hybrid layer steps had %llu pooled experts (%.1f GiB) copied to the "
                        "card once a segment (Q38_LM_HYBRID_POOL=0: each chunk reads them over the bus)\n",
                ch->lmh_pool_layers, ch->lmh_pool_experts, ch->lmh_pool_bytes / 1073741824.0);
    if (ch->lm_mapped)
        fprintf(stderr, "[chain] qwen38: %llu long prompts (%llu rows) kept their segments' streams in page-locked RAM the card "
                        "reads over the bus: no room for them on the card (" COLI_GPU_SW "_CHAIN_LM_MAPPED=0: shorter segments)\n",
                ch->lm_mapped, ch->lm_mapped_rows);
    if (ch->lm_seg_low)
        fprintf(stderr, "[chain] qwen38: a layer-major segment of %d rows, not %d: the card's room for its streams (%.0f MiB "
                        "asked, %.0f free; " COLI_GPU_SW "_CHAIN_LAYERWISE_ROWS sets it)\n", ch->lm_seg_low, q38cc_lm_rows(),
                ch->lm_seg_asked / 1048576.0, ch->lm_seg_free / 1048576.0);
    if (ch->lm_no[0] + ch->lm_no[1] + ch->lm_no[2] + ch->lm_no[3])
        fprintf(stderr, "[chain] qwen38: prompts chunk by chunk after all: %llu the experts' tables, %llu nothing to stage, "
                        "%llu a hybrid layer (Q38_LM_HYBRID), %llu no room on the card for a segment's streams\n",
                ch->lm_no[0], ch->lm_no[1], ch->lm_no[2], ch->lm_no[3]);
    if (ch->dm_skip)
        fprintf(stderr, "[chain] qwen38: %llu hybrid layer steps without a slot of the host's: the device went on without its word "
                        "(" COLI_GPU_SW "_CHAIN_HOST_SKIP=0: it waits)\n", ch->dm_skip);
    if (ch->pd_rounds)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts %s, as %llu measures found (the last: %.2f ms a step with the CPU's, "
                        "%.2f over the bus, %.2f shared; " COLI_GPU_SW "_CHAIN_POOL_READ=1 the bus, 0 the CPU)\n",
                ch->pd_bus ? "over the bus" : ch->pd_split ? "shared between the CPU and the bus" : "on the CPU",
                (unsigned long long)ch->pd_rounds, ch->pd_ms[0], ch->pd_ms[1], ch->pd_ms[2]);
    if (ch->dv_drafts) fprintf(stderr, "[chain] qwen38: %llu drafts from the draft list's lm_head rows on the card\n", ch->dv_drafts);
    if (ch->hd_rows) fprintf(stderr, "[chain] qwen38: %llu MTP head rows with their routed experts on the pool's server\n", ch->hd_rows);
    if (ch->hd_card_rows) fprintf(stderr, "[chain] qwen38: %llu MTP head rows with their routed experts on the card (%s)\n", ch->hd_card_rows, gq_type_name(ch->hd_fmt - 100));
    if (ch->srv && ch->sv_jobs)
        fprintf(stderr, "[chain] qwen38: the pool's server (%d threads): %llu layer steps, %llu pooled slots (%llu experts' groups) "
                        "in %.1f ms (%.1f us a slot)\n", ch->srv->started, ch->sv_jobs, ch->sv_slots, (unsigned long long)Q38CC_LD(&ch->srv->groups),
                ch->sv_ns / 1e6, ch->sv_slots ? ch->sv_ns / 1e3 / ch->sv_slots : 0.0);
    if (ch->pc_pairs)
        fprintf(stderr, "[chain] qwen38: %llu of a decode step's slots from the host pool on the CPU in %.1f ms (%.1f us a slot; "
                        COLI_GPU_SW "_CHAIN_POOL_READ=1: the device reads them over the bus)\n",
                ch->pc_pairs, ch->pc_ms, ch->pc_ms * 1e3 / (double)ch->pc_pairs);
    if (ch->pg_pairs)
        fprintf(stderr, "[chain] qwen38: %llu prompts' pooled experts on the CPU, %llu staged; %llu slots from the host pool on the CPU, "
                        "%llu experts, in %.1f ms (%.1f us a slot; " COLI_GPU_SW "_CHAIN_POOL_CPU_ROWS=0: the prompt's chunks stage them over the bus)\n",
                ch->pc_took, ch->pc_staged, ch->pg_pairs, ch->pg_groups, ch->pg_ms, ch->pg_ms * 1e3 / (double)ch->pg_pairs);
    if (ch->lane_chunks)
        fprintf(stderr, "[chain] qwen38: %llu prompt chunks in two lanes, one lane's pooled experts on the CPU while the card runs the other "
                        "(" COLI_GPU_SW "_CHAIN_LANES=0: one lane); %llu pooled experts copied over for the card in %llu layer steps "
                        "(" COLI_GPU_SW "_CHAIN_LANE_STAGE=0: none)\n", ch->lane_chunks, ch->ls_experts, ch->ls_layers);
    if (ch->dm_staged)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps staged the host pool's experts (%.2f GB copied over the bus)\n",
                ch->dm_staged, ch->dm_stage_bytes / 1073741824.0);
    if (ch->norm_ropes)
        fprintf(stderr, "[chain] qwen38: %llu attention norms with their rope in one launch (" COLI_GPU_SW "_NORM_ROPE=0: apart)\n", ch->norm_ropes);
    if (ch->sync_ones)
        fprintf(stderr, "[chain] qwen38: %llu copies of the state to the host in one pass (" COLI_GPU_SW "_CHAIN_SYNC_ONE=0: a read a layer)\n",
                ch->sync_ones);
    if (ch->apply_norms)
        fprintf(stderr, "[chain] qwen38: %llu hyper-connection applies in the next norm's launch (" COLI_GPU_SW "_APPLY_NORM=0: apart)\n",
                ch->apply_norms);
    if (ch->hg_n)
        fprintf(stderr, "[chain] qwen38: %llu decode steps after another, %.0f us of the host's between a frame's end and the next "
                        "step's frame (the MTP head's drafts between them included)\n", ch->hg_n, ch->hg_sum / ch->hg_n * 1e6);
    if (ch->kv_stores)
        fprintf(stderr, "[chain] qwen38: %llu attention steps' new rows stored in one launch (" COLI_GPU_SW "_KV_STORE=0: six)\n", ch->kv_stores);
    if (ch->kq_gathers || ch->kq_ranges)
        fprintf(stderr, "[chain] qwen38: the 4-bit K/V read in float16: %llu steps' selected rows, %llu prompt chunks' positions (%.1f "
                        "a chunk on average)\n", ch->kq_gathers, ch->kq_ranges,
                ch->kq_ranges ? (double)ch->kq_range_pos / (double)ch->kq_ranges : 0.0);
    if (ch->kq_direct)
        fprintf(stderr, "[chain] qwen38: %llu prompt chunks' and steps' attention read the K/V codes as they are, the rows' own selections "
                        "(%llu positions' codes up from the host's pages; " COLI_GPU_SW "_ATTN_SG=0: float16 copies)\n", ch->kq_direct, ch->kq_code_pos);
    if (ch->kpg && ch->kp_resolves) {   /* the pages brought into the pools (each table's fourth control int) since they were laid out */
        unsigned long long fills = 0;
        for (int i = 0; i < m->c.layers + (ch->mtp_on ? 1 : 0); i++) {
            int ctl[4];
            if (ch->kpt[i] && !ch->kpg_dirty[i] && cc_read(ch->kpt[i], (size_t)ch->kpg_g.pages + 2 * (size_t)ch->kpg_g.slots, (float *)ctl, sizeof ctl))
                fills += (unsigned)ctl[3];
        }
        fprintf(stderr, "[chain] qwen38: the K/V mirrors in pages: %llu steps' selections resolved, %llu pages of %d positions brought to "
                        "the pools since they were laid out\n", ch->kp_resolves, fills, ch->kpg_g.pg);
    }
    if (ch->l1_async)
        fprintf(stderr, "[chain] qwen38: Q38_LM_L1_ASYNC: %llu layer-major segments' last layers waited once, their streams down in "
                        "one buffer (Q38_LM_L1_ASYNC=0: each chunk waited for)\n", ch->l1_async);
    if (ch->hkv_skip)
        fprintf(stderr, "[chain] qwen38: Q38_HOST_KV_CODES: %llu rows' K and V left to the host's pages' codes (not in the host's RAM), %llu "
                        "decoded back where the host read them\n", ch->hkv_skip, ch->hkv_fill);
    if (m->ikp_on) {
        long nb = 0, rel = 0;
        for (int i = 0; i < m->c.layers; i++) if (q38_ikp(m, i)) { nb += m->ikp_n[i]; rel += m->ik_rel[i]; }
        fprintf(stderr, "[chain] qwen38: Q38_IK_POOLED: %ld blocks' index keys pooled on the host, %.0f MiB of their float rows given "
                        "back to the system\n", nb, (double)rel * m->c.idx_dim * sizeof(float) / 1048576.0);
    }
    if (ch->kh_kept)
        fprintf(stderr, "[chain] qwen38: Q38_KH_KEEP: %llu rows' codes left in the host's pages by the mirrors' growths, not coded again "
                        "(Q38_KH_KEEP=0: every row again)\n", ch->kh_kept);
    if (ch->router_routes)
        fprintf(stderr, "[chain] qwen38: %llu layers' routers and routes in one launch (" COLI_GPU_SW "_ROUTER_ROUTE=0: two)\n", ch->router_routes);
    if (ch->lazy_prompts)
        fprintf(stderr, "[chain] qwen38: %llu prompts' final streams kept on the card for the MTP head's %llu rows (%llu brought down after all; "
                        COLI_GPU_SW "_CHAIN_LAZY_STREAMS=0: every row down)\n", ch->lazy_prompts, ch->lazy_rows, ch->lazy_back);
    if (ch->lm_forwards)
        fprintf(stderr, "[chain] qwen38: %llu prompts layer by layer (%llu of them with every expert on the card), each layer's host "
                        "pool experts staged once (" COLI_GPU_SW "_CHAIN_LAYERWISE=0: chunk by chunk)\n", ch->lm_forwards, ch->lm_resident);
    if (ch->dm_early)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps' copies started beside the layer before's experts (%.2f GB of them; "
                        COLI_GPU_SW "_CHAIN_STAGE_RING=0: after them)\n", ch->dm_early, ch->dm_early_bytes / 1073741824.0);
    if (ch->mg_groups)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps' routed experts in one call for %llu chunks (%llu of them chunk by chunk "
                        "after all; " COLI_GPU_SW "_CHAIN_MOE_GROUP=0: each chunk's)\n", ch->mg_groups, ch->mg_chunks, ch->mg_declined);
    if (ch->mtp_rows)
        fprintf(stderr, "[chain] qwen38: %llu MTP head rows and %llu drafts' logits on the card\n", ch->mtp_rows, ch->drafts);
    if (ch->own)
        fprintf(stderr, "[chain] qwen38: %llu experts promoted to the card (%llu residents back to the pool), %d on their way; "
                        "%llu frames braked, %.1f %% of the routes on the card\n",
                ch->promos, ch->promo_victims, ch->npend, ch->pr_braked,
                ch->routes ? 100.0 * (double)(ch->routes - ch->pool_reads) / (double)ch->routes : 0.0);
    if (ch->dec_routes > ch->dec_r0) {
        const double r = (double)(ch->dec_routes - ch->dec_r0), o = (double)(ch->dec_off - ch->dec_o0);
        fprintf(stderr, "[chain] qwen38: decode steps' routes since the last line: %.1f %% on the card (%.0f of %.0f)\n", 100.0 * (r - o) / r, r - o, r);
        ch->dec_r0 = ch->dec_routes; ch->dec_o0 = ch->dec_off;
    }
    if (ch->greedy_rows) fprintf(stderr, "[chain] qwen38: %llu greedy rows picked on the card, no logits down (" COLI_GPU_SW "_CHAIN_GREEDY_CARD=0: the logits)\n", ch->greedy_rows);
}
