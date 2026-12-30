/* glm53_cuchain.h -- GLM-5.3 Flash's layers on the CUDA chain (cuda_chain.h), included once by
 * glm53.c in a COLI_CUDA build after run_layers, the CPU forward it stands in for, with the
 * routed experts on the CUDA tier (cu_tier.h). The Vulkan chain's layout (glm53_chain.h), op for op
 * on the CUDA chain's ops and GLM-5.3's (cuda_glm53c.cuh), for a whole forward and a decode step:
 *   device, frame A1: the previous layer's FFN branch joins the streams (the host's routed sum
 *     plus the shared expert, then mHC's write back); the attention site: mHC's mix, split and
 *     collapse, the input RMSNorm, then the KDA layer (its projections, the short convolution
 *     with its window, the delta rule with its state, the output norm and gate, o) or the MLA
 *     layer (q's latent and its norm, the kv latent and its norm into the latent cache, the
 *     k-pooled indexer: the index keys with their LayerNorm, the pool gates, each completed
 *     pool's key, every row's pools; the absorbed query, the core over the selection, the
 *     values, o), mHC's write back; the FFN site's mix, collapse and post-attention RMSNorm, and
 *     on a dense layer its MLP (clamped SwiGLU) and write back. Then the frame is waited for.
 *   host: the router and the routed experts (ffn_layer_ex: the tier's batch and the CPU's
 *     share), the new MLA rows into the host's cache.
 *   device, frame A2 (not waited for): the shared expert.
 * The final streams come back to the host, which collapses them and runs the final norm and the
 * head as before.
 *
 * State and who owns it (one session at a time, `owner`): the host's MLA caches stay canonical
 * (every step copies its new rows back) and the device mirrors them behind a watermark that a
 * host write lowers; the KDA state and windows live on the device while the chain runs, `where`
 * saying which side holds the newest, brought back before anything reads the host's (a pin, a
 * state capture, a CPU forward, another session) and pushed up after anything writes it there.
 * The input rows since the host's copy was current are kept: a lost device rebuilds the state on
 * the CPU from them, which runs from there.
 *
 * Every layer or none: the chain declines (the CPU's layers, the state synced first) for a layer
 * range, a geometry its ops do not take (as the Vulkan chain's, glm53_chain.h's g53c_check) or a
 * matrix the CUDA device has no form for, and memory the device refuses. COLI_CUDA_CHAIN=0: the
 * CPU's layers. */
#ifndef GLM53_CUCHAIN_H
#define GLM53_CUCHAIN_H
#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the KV for the whole context at once */
#include "cuda_chain.h"
#include "xtier_pf.h"
#include "kv16.h"           /* kv16_pack: the host's latent rows rounded into a float16 mirror */

#define G53U_HOST 0
#define G53U_DEV  1
#define G53U_BOTH 2
#define G53U_SEG 16384  /* (t115, the 9870-token ledger: 0 150 s and 287 GB from the disk, 2048 126 s and 164 GB, 4096 108 s and 104 GB, 8192 100 s and 77 GB; t149 with the MLA core in head groups, 8192 78.5 s and 77 GB, 16384 70.5 s and 48 GB, the answers as fast) a longer prompt's rows layer by layer (COLI_CUDA_G53_SEG): a segment of whole chunks through every layer before the next, each MoE layer's routed experts once for the segment's rows */
#define G53U_ROWS 1024  /* a prompt chunk's rows through the chain (COLI_CUDA_G53_ROWS): each chunk loads the cold experts it routes once (t100, a 9870-token prompt: 256 rows 501 s and 588 GB from the disk, 1024 350 s and 279 GB, 2048 320 s and 168 GB; the device kept 1782, 1645 and 1462 experts) */

typedef struct {
    int ok, failed, rows, cap;
    const GSession *owner;
    int where;                                /* G53U_HOST / DEV / BOTH for owner's KDA state */
    CcBuf *prm;
    size_t *o_in, *o_post, *o_hca, *o_hcf, *o_qn, *o_kn, *o_ikw, *o_ikb, *o_ape, *o_conv, *o_kda;
    size_t *o_rb;                             /* a MoE layer's router bias (the picks' e_score_correction_bias), the frame's routes */
    ColiCudaTensor **fna, **fnf;              /* the mHC mix matrices, f32 */
    ColiCudaTensor **rt;                      /* a MoE layer's router, f32 (G53_CUDA_GATE); NULL: the host's */
    CcBuf **kbt, **kbv;                       /* an MLA layer's k_b ([H*K x Q]) and v_b ([H*V x K]) as floats */
    CcBuf **lat, **ik, **ig, **pk, **win, **st;
    int *kv_valid, *pool_valid;
    int lat16;                                /* the latent mirror in float16 (g53u_lat16_want) */
    uint16_t *lat16_up; size_t lat16_cap;     /* a host row block rounded before its upload */
    CcBuf *xs, *xn, *col, *nrm, *br, *mix, *hp, *gs, *us, *hs, *ds, *qkv3, *cm, *kf, *kb, *kg, *klow, *ky;
    CcBuf *ikd, *iq, *ihw, *igd, *isc, *sel, *qa, *q, *kvs, *qabs, *clat, *ctx;
    CcBuf *h2d, *kvd, *xd, *routed, *gsc, *gsc2;   /* gsc: the rows' router logits; gsc2: a decode row's next layer's */
    CcBuf *lw_xs, *lw_hp, *lw_ds;             /* a segment's rows between two layers (g53u_forward_lm): streams, mixes, shared expert */
    float *lw_in, *lw_out, *lw_sc;            /* the segment's FFN inputs, routed sums and router logits on the host */
    size_t lw_cap;
    size_t kvd_layer;
    float *host_routed;
    float *rec; int rec_base, rec_len, rec_cap, rec_ok;
    unsigned long long forwards;
    double host_ms;
    /* KV_SLOTS > 1 (glm53.c's serve_mux): a place a session on the card (g53u_place_*), as glm53_chain.h's */
    struct G53uPlace *pl; int npl, pl_cur, pl_full;
    unsigned long long pl_clock, pl_handed, pl_switches;
    /* the routed experts in the frame (g53u_dmoe): a decode step's routes and experts on the card from the CUDA
     * tier's table where it holds every expert of a layer, no wait for the host between layers */
    int dm_state, dm_rows, dm_read, dm_reads;   /* dm_state 0 not tried, 1 on, -1 off */
    unsigned dm_epoch;
    unsigned char *dm_on; int *dm_fmt, *dm_gs, *dm_fmtd;
    uint32_t *dm_ent; CcExpert *dm_tabh;
    CcBuf *dm_tab, *dm_ids, *dm_w, *dm_hid, *dm_y;
    unsigned long long dm_steps, dm_layers;
    /* more than one card (g53u_peer_setup): the chain on cdev, the experts the tier holds on its second card (pdev,
     * COLI_VK_DEV2) computed there in the frame. That card gets the layer's rows and routes by a copy (pxb, pids), runs
     * them with its own table (ptab) and copies their rows of down's output back (prem); on the chain's card they go
     * into hid at their places (cc_moe_merge, ptabc: ptab's entries as flags) and the sum reads both cards' entries
     * (p_tabs). pfl0, pfl1: the copies' marks on each card; p_any[i]: layer i has experts there; pidc: the step's ids
     * in the chain card's memory (dm_ids is the host's, CC_DOWN: the copies and the merge read a card's) */
    int peer, cdev, pdev; unsigned long long p_steps;
    CcBuf *ptab, *ptabc, *p_tabs, *pxb, *pids, *phid, *prem, *pfl0, *pfl1, *pidc;
    uint32_t *p_ent, *p_mix; CcExpert *p_tabh, *p_tabsh; uint8_t *p_any;
    /* an MTP verify's rows (glm53.c's g53_mtp_*, 2 or 3): each KDA layer's state and window after every row but the last
     * kept in kst[r] and kwin[r] (keep: the verify's rows), for g53u_rollback to the row a rejected draft leaves;
     * keep_done: the last forward was such a verify, run here to its end */
    int keep, keep_done;
    CcBuf **kst[2], **kwin[2];
    /* the MTP head on the card (g53u_mtp_*): layer n_layers of the per-layer arrays (its MLA mirror, parameters,
     * router, k_b / v_b, its experts' table entries), its norms in the arena; mtp 1 on, -1 off; mtp_rows the rows of
     * its mirror the current draft window holds (from the window's first row; a regrown mirror has none) */
    int mtp, mtp_rows, mtp_last;   /* mtp_last: the rows of the last draft's frame (its block's output rows in mx) */
    size_t o_men, o_mhn, o_mno;
    CcBuf *me, *mh, *mcat, *mx, *mlog;
    ColiCudaTensor **mtt;
    double mtp_ms; unsigned long long mtp_drafts;
} G53U;
typedef struct G53uPlace {
    const GSession *s; unsigned long long used;
    CcBuf **lat, **ik, **ig, **pk, **win, **st;
    int *kv_valid, *pool_valid, where;
    float *rec; int rec_base, rec_len, rec_cap, rec_ok;
} G53uPlace;

static G53U *g_g53u;
static int g_g53u_off;   /* declined for good */

/* COLI_CUDA_KV16 (on): the MLA layers' latent mirror in float16 where the module takes it (mla_lat16); the host's
 * cache stays float32, so the device's core reads each position's latent rounded to the nearest half. Half the
 * latent's room. The index keys, pool gates and pooled keys stay float32. */
static int g53u_lat16_env(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_KV16"); on = !(e && *e == '0'); }
    return on;
}
static int g53u_lat16_want(const Cfg *c) { return g53u_lat16_env() && c->kv_lora % 2 == 0 && (!cc_ready() || cc_mla_lat16_ready()); }
static int g53u_rows_env(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_G53_ROWS"); r = e && atoi(e) > 0 ? atoi(e) : G53U_ROWS; }
    return r;
}
/* COLI_CUDA_G53_SEG (G53U_SEG rows): a prompt of more than a chunk goes in segments of whole chunks, each
 * through every layer before the next; a MoE layer's routed experts are computed once for the segment's
 * rows, so a cold expert is read once a segment instead of once a chunk. 0: chunk by chunk as before */
static int g53u_seg_env(void) {
    static int s = -1;
    if (s < 0) { const char *e = getenv("COLI_CUDA_G53_SEG"); s = e ? atoi(e) : G53U_SEG; if (s < 0) s = 0; }
    return s;
}
static int g53u_seg_rows(int rows) {   /* whole chunks, at least two */
    const int s = g53u_seg_env();
    return !s ? 0 : s < 2 * rows ? 2 * rows : s / rows * rows;
}
/* G53_CUDA_GATE (on): the router's logits in the frame on the device, a decode row's next layer's too for
 * the look-ahead, instead of the host's from its float copy (4.7 MB a layer read a token); 0: the host's */
static int g53u_gate_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("G53_CUDA_GATE"); on = !(e && *e == '0'); }
    return on;
}
static int g53u_res(CcBuf **b, size_t floats, int kind) { return cc_reserve(b, (floats ? floats : 1) * sizeof(float), kind); }

/* ---- the matrices ------------------------------------------------------------------------ */
/* w's CUDA format (cud_mm's: 0 f32, 1 int8 rows, 4 int4 groups, 100 + a ggml type, the rows a
 * matrix the CPU holds 16 interleaved going up as the file's); -1 none */
static int g53u_form(const Mat *w) {
    if (w->rows < 1 || w->columns < 1) return -1;
    switch (w->fmt) {
    case 0: return w->f ? 0 : -1;
    case 1: return w->q8 && w->s ? 1 : -1;
    case 4: return w->q4 && w->s && w->gs > 0 && !(w->gs & 1) ? 4 : -1;
    case G53_GGML: {
        if (!w->q4) return -1;
        const int b = gq_r16_base(w->gs), t = b >= 0 ? b : w->gs, be = coli_cuda_block_elems(100 + t);
        if (b >= 0 && w->rows % 16) return -1;
        return be > 0 && w->columns % be == 0 ? 100 + t : -1;
    }
    default: return -1;
    }
}
/* w's device copy (cud_mm's, w->cu: the CPU path's calls reuse it), uploaded now if it is not there */
static ColiCudaTensor *g53u_tensor(const Mat *wc) {
    Mat *w = (Mat *)wc;
    if (w->cu) return (ColiCudaTensor *)w->cu;
    if (w->cu_no) return NULL;
    const int f = g53u_form(w);
    if (f < 0) return NULL;
    ColiCudaTensor *t = NULL;
    int up = 0;
    if (f == 0) up = coli_cuda_tensor_upload(&t, w->f, NULL, 0, w->columns, w->rows, g_cud.dev);
    else if (f == 1) up = coli_cuda_tensor_upload(&t, w->q8, w->s, 1, w->columns, w->rows, g_cud.dev);
    else if (f == 4) up = coli_cuda_tensor_upload_g(&t, w->q4, w->s, 4, w->columns, w->rows, g_cud.dev, w->gs);
    else {
        const int b = gq_r16_base(w->gs);
        uint8_t *rows = NULL;
        if (b >= 0) {
            if (!(rows = (uint8_t *)malloc((size_t)gq_row_bytes(b, w->columns) * (size_t)w->rows))) return NULL;
            gq_r16_unpack(w->gs, rows, w->q4, w->rows, w->columns);
        }
        up = coli_cuda_tensor_upload(&t, rows ? (const void *)rows : (const void *)w->q4, NULL, f, w->columns, w->rows, g_cud.dev);
        free(rows);
    }
    if (!up || !t) { if (t) coli_cuda_tensor_free(t); return NULL; }
    w->cu = t;
    g_cud.used += cud_bytes(f, w->rows, w->columns, f == 4 ? w->gs : 0);
    g_cud.mats++;
    return t;
}
/* w's rows as floats (the MLA's per-head matrices, which the chain's hgemv reads so); NULL: none */
static float *g53u_floats(const Mat *w) {
    const size_t n = (size_t)w->rows * w->columns;
    float *fl = (float *)malloc(n * sizeof(float));
    if (!fl) return NULL;
    const int f = g53u_form(w), I = w->columns;
    if (f == 0) memcpy(fl, w->f, n * sizeof(float));
    else if (f == 1) {
        for (int r = 0; r < w->rows; r++) for (int i = 0; i < I; i++) fl[(size_t)r * I + i] = (float)w->q8[(size_t)r * I + i] * w->s[r];
    } else if (f == 4) {
        const int rb = (I + 1) / 2, ng = (I + w->gs - 1) / w->gs;
        for (int r = 0; r < w->rows; r++)
            for (int i = 0; i < I; i++) {
                const uint8_t by = w->q4[(size_t)r * rb + (i >> 1)];
                fl[(size_t)r * I + i] = (float)((int)((i & 1) ? by >> 4 : by & 15) - 8) * w->s[(size_t)r * ng + i / w->gs];
            }
    } else if (f >= 100) {
        const int b = gq_r16_base(w->gs), t = b >= 0 ? b : w->gs;
        const int64_t rb = gq_row_bytes(t, I);
        uint8_t *rows = NULL;
        if (b >= 0) {
            if (!(rows = (uint8_t *)malloc((size_t)rb * w->rows))) { free(fl); return NULL; }
            gq_r16_unpack(w->gs, rows, w->q4, w->rows, I);
        }
        const uint8_t *src = rows ? rows : w->q4;
        for (int r = 0; r < w->rows; r++) gq_dequant_row(t, src + (int64_t)r * rb, fl + (size_t)r * I, I);
        free(rows);
    } else { free(fl); return NULL; }
    return fl;
}
static int g53u_layer_mats(const GModel *m, int i, Mat **w) {   /* glm53_chain.h's g53c_layer_mats */
    const Cfg *c = &m->c; GLayer *l = (GLayer *)&m->layer[i]; int n = 0;
    if (c->is_full[i]) {
        Mat *a[] = {&l->qa, &l->qb, &l->kva, &l->kvb_kt, &l->kvb_v, &l->o, &l->iwq, &l->iwk, &l->iwp, &l->ikpg};
        for (size_t k = 0; k < sizeof a / sizeof *a; k++) w[n++] = a[k];
    } else {
        Mat *a[] = {&l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb, &l->kfa, &l->kfb, &l->kb};
        for (size_t k = 0; k < sizeof a / sizeof *a; k++) w[n++] = a[k];
    }
    if (i < c->first_dense) { w[n++] = &l->dg; w[n++] = &l->du; w[n++] = &l->dd; }
    else { w[n++] = &l->rg; w[n++] = &l->ru; w[n++] = &l->rd; }
    return n;
}
/* what the chain does not take (NULL: nothing), from the shapes alone */
static const char *g53u_check(const GModel *m) {
    const Cfg *c = &m->c; int L = c->n_layers, H = c->hc_mult, P = c->kda_proj;
    if (m->layer_begin != 0 || m->layer_end != L || !m->has_io) return "a layer range";
    if (c->kv_lora > 1024 || c->qk_rope != 0 || c->qk_nope > 1024 || c->q_lora < 1) return "an attention geometry its ops do not take";
    if (c->index_nh > 64 || c->index_nh * c->index_hd > 4096 || c->index_kpool < 2 || c->index_topk % c->index_kpool ||
        c->index_topk / c->index_kpool > 1024) return "an indexer its ops do not take";
    if (P > 0 && ((c->kda_hd != 16 && c->kda_hd != 32 && c->kda_hd != 64 && c->kda_hd != 128) || c->conv_k > 8)) return "a KDA head its ops do not take";
    if (H < 1 || H > 8 || c->hc_iters < 1) return "hyper-connections its ops do not take";
    Mat *w[16];
    for (int i = 0; i < L; i++) {
        const int n = g53u_layer_mats(m, i, w);
        for (int k = 0; k < n; k++) if (g53u_form(w[k]) < 0) return "a matrix with no CUDA form";
    }
    return NULL;
}
/* the chain's device bytes past the dense matrices' (which cu_dense.h counts already): the mHC
 * mixes, the MLA's per-head matrices as floats, the parameters, the KDA states and windows, the
 * MLA caches at ctx positions, and a chunk's scratch; for the tier's room (VktConfig.chain_bytes) */
static size_t g53u_plan_bytes(const GModel *m, int ctx) {
    const Cfg *c = &m->c; const size_t L = (size_t)c->n_layers, D = (size_t)c->hidden, H = (size_t)c->hc_mult, nm = (2 + H) * H;
    const size_t P = (size_t)c->kda_proj, K = (size_t)c->kv_lora, ID = (size_t)c->index_hd, IH = (size_t)c->index_nh, NH = (size_t)c->n_heads;
    const size_t r = (size_t)g53u_rows_env(), MI = (size_t)(c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter);
    const size_t width = (size_t)coli_sparse_index_width(c->index_topk, c->index_kpool, c->index_kpool_tail);
    size_t b = 0;
    const size_t E = (size_t)c->n_experts;
    if (g53u_gate_on()) b += (L - (size_t)c->first_dense) * E * D * 4 + (r + 1) * E * 4;   /* the routers, the logits */
    for (size_t i = 0; i < L; i++) {
        b += 2 * nm * H * D * 4 + (2 * D + 2 * (3 + nm)) * 4;
        if (c->is_full[i]) {
            b += (NH * K * c->qk_nope + NH * c->v_head * K) * 4 + ((size_t)c->q_lora + K + 2 * ID + (size_t)c->index_kpool * ID) * 4;
            b += (size_t)ctx * K * (g53u_lat16_want(c) ? 2 : 4) + ((size_t)ctx * 2 * ID + ((size_t)ctx / c->index_kpool + 1) * ID) * 4;
        } else b += (3 * P * c->conv_k * 2 + (size_t)c->kda_heads * c->kda_hd * c->kda_hd + c->kda_heads + P + c->kda_hd) * 4;
    }
    size_t row = 2 * H * D + 4 * D + nm + 2 * H + H * H + 3 * MI + 2 * D + H * D;   /* streams, mixes, the MLP, h2d, xd, routed */
    row += 3 * P + 3 * P + 2 * P + c->kda_heads + c->kda_hd + P;                    /* the KDA layer's */
    row += ID + IH * ID + IH + ID + (size_t)ctx / c->index_kpool + 1 + 1 + width;    /* the indexer's */
    row += (size_t)c->q_lora + NH * c->qk_nope + K + 2 * NH * K + NH * c->v_head;   /* the MLA's */
    b += r * row * 4 + L * r * (K + 2 * ID) * 4;
    size_t sp = (size_t)g53u_seg_rows((int)r);   /* the segment's rows (g53u_forward_lm) */
    if (sp > (size_t)ctx) sp = (size_t)ctx;
    b += sp * (H * D + 2 * H + H * H + D) * 4;
    return b + ((size_t)64 << 20);
}
/* the chain could run, before the dense part is placed: switched on, the device's ops there, the
 * shapes it takes (glm53_cu_tier_start asks it to place every dense matrix for it) */
static int g53u_possible(const GModel *m) {
    const char *e = getenv("COLI_CUDA_CHAIN");
    return !(e && *e == '0') && !g_g53u_off && cc_available() && cc_glm53_ready() && cc_dsv4_ready() && !g53u_check(m);
}
static int g53u_wanted(const GModel *m) {
    static int on = -1, said;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN"); on = !(e && *e == '0'); }
    if (!on || g_g53u_off || !xt_cuda() || !g_cud.on || !cc_available() || !cc_glm53_ready() || !cc_dsv4_ready()) return 0;
    if (!said) {   /* the shapes, once */
        said = 1;
        const char *why = g53u_check(m);
        if (why) { fprintf(stderr, "[CUDA] glm53 chain: %s; the CPU runs the layers\n", why); g_g53u_off = 1; return 0; }
    }
    return 1;
}

/* ---- setup ----------------------------------------------------------------------------- */
static void g53u_decline(const char *why) {
    if (!g_g53u_off) fprintf(stderr, "[CUDA] glm53 chain: %s; the CPU runs the layers\n", why);
    g_g53u_off = 1;
    if (g_g53u) g_g53u->ok = 0;
}
static int g53u_setup(GModel *m) {
    if (g_g53u) return g_g53u->ok;
    const Cfg *c = &m->c;
    const int L = c->n_layers, D = c->hidden, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, P = c->kda_proj;
    G53U *ch = (G53U *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_g53u = ch;
    const char *why = NULL;
    if (!cc_init(g_cud.dev) || !cc_ready()) why = "the chain's context did not come up";
    size_t **offs[] = {&ch->o_in, &ch->o_post, &ch->o_hca, &ch->o_hcf, &ch->o_qn, &ch->o_kn, &ch->o_ikw, &ch->o_ikb,
                       &ch->o_ape, &ch->o_conv, &ch->o_kda, &ch->o_rb};
    /* L + 1 entries: the MTP head's block is layer L (g53u_mtp_*) */
    for (size_t k = 0; !why && k < sizeof offs / sizeof *offs; k++) if (!(*offs[k] = (size_t *)calloc((size_t)L + 1, sizeof(size_t)))) why = "memory";
    CcBuf ***bufs[] = {&ch->kbt, &ch->kbv, &ch->lat, &ch->ik, &ch->ig, &ch->pk, &ch->win, &ch->st};
    for (size_t k = 0; !why && k < sizeof bufs / sizeof *bufs; k++) if (!(*bufs[k] = (CcBuf **)calloc((size_t)L + 1, sizeof(CcBuf *)))) why = "memory";
    if (!why && (!(ch->fna = (ColiCudaTensor **)calloc((size_t)L + 1, sizeof *ch->fna)) || !(ch->fnf = (ColiCudaTensor **)calloc((size_t)L + 1, sizeof *ch->fnf)) ||
                 !(ch->rt = (ColiCudaTensor **)calloc((size_t)L + 1, sizeof *ch->rt)) ||
                 !(ch->kv_valid = (int *)calloc((size_t)L + 1, sizeof(int))) || !(ch->pool_valid = (int *)calloc((size_t)L + 1, sizeof(int)))))
        why = "memory";
    /* the parameter arena */
    size_t n = 0;
    for (int i = 0; !why && i < L; i++) {
        ch->o_in[i] = n; n += D; ch->o_post[i] = n; n += D;
        ch->o_hca[i] = n; n += 3 + nm; ch->o_hcf[i] = n; n += 3 + nm;
        if (c->is_full[i]) {
            ch->o_qn[i] = n; n += c->q_lora; ch->o_kn[i] = n; n += c->kv_lora;
            ch->o_ikw[i] = n; n += c->index_hd; ch->o_ikb[i] = n; n += c->index_hd;
            ch->o_ape[i] = n; n += (size_t)c->index_kpool * c->index_hd;
        } else {
            ch->o_conv[i] = n; n += (size_t)3 * P * c->conv_k;
            ch->o_kda[i] = n; n += (size_t)c->kda_heads + P + c->kda_hd;
        }
        if (i >= c->first_dense && m->layer[i].rbias) { ch->o_rb[i] = n; n += (size_t)c->n_experts; }
    }
    if (!why && m->mtp.on) {   /* the MTP head's block (layer L): its norms, MLA, pick bias; the token's, hidden's and head's norms */
        ch->o_in[L] = n; n += D; ch->o_post[L] = n; n += D;
        ch->o_qn[L] = n; n += c->q_lora; ch->o_kn[L] = n; n += c->kv_lora;
        ch->o_ikw[L] = n; n += c->index_hd; ch->o_ikb[L] = n; n += c->index_hd;
        ch->o_ape[L] = n; n += (size_t)c->index_kpool * c->index_hd;
        if (m->mtp.l.rbias) { ch->o_rb[L] = n; n += (size_t)c->n_experts; }
        ch->o_men = n; n += D; ch->o_mhn = n; n += D; ch->o_mno = n; n += D;
    }
    float *a = why ? NULL : (float *)calloc(n ? n : 1, sizeof(float));
    if (!why && !a) why = "memory";
    for (int i = 0; !why && i < L; i++) {
        const GLayer *l = &m->layer[i];
        memcpy(a + ch->o_in[i], l->in_ln, D * sizeof(float));
        memcpy(a + ch->o_post[i], l->post_ln, D * sizeof(float));
        memcpy(a + ch->o_hca[i], l->hc_attn_scale, 3 * sizeof(float));
        memcpy(a + ch->o_hca[i] + 3, l->hc_attn_base, nm * sizeof(float));
        memcpy(a + ch->o_hcf[i], l->hc_ffn_scale, 3 * sizeof(float));
        memcpy(a + ch->o_hcf[i] + 3, l->hc_ffn_base, nm * sizeof(float));
        if (c->is_full[i]) {
            memcpy(a + ch->o_qn[i], l->qa_ln, c->q_lora * sizeof(float));
            memcpy(a + ch->o_kn[i], l->kva_ln, c->kv_lora * sizeof(float));
            memcpy(a + ch->o_ikw[i], l->ik_nw, c->index_hd * sizeof(float));
            if (l->ik_nb) memcpy(a + ch->o_ikb[i], l->ik_nb, c->index_hd * sizeof(float));
            memcpy(a + ch->o_ape[i], l->ikpa, (size_t)c->index_kpool * c->index_hd * sizeof(float));
        } else {
            memcpy(a + ch->o_conv[i], l->conv, (size_t)3 * P * c->conv_k * sizeof(float));
            memcpy(a + ch->o_kda[i], l->alog, c->kda_heads * sizeof(float));
            memcpy(a + ch->o_kda[i] + c->kda_heads, l->dt, P * sizeof(float));
            memcpy(a + ch->o_kda[i] + c->kda_heads + P, l->onorm, c->kda_hd * sizeof(float));
        }
        if (i >= c->first_dense && l->rbias) memcpy(a + ch->o_rb[i], l->rbias, (size_t)c->n_experts * sizeof(float));
    }
    if (!why && m->mtp.on) {
        const GLayer *l = &m->mtp.l;
        memcpy(a + ch->o_in[L], l->in_ln, D * sizeof(float));
        memcpy(a + ch->o_post[L], l->post_ln, D * sizeof(float));
        memcpy(a + ch->o_qn[L], l->qa_ln, c->q_lora * sizeof(float));
        memcpy(a + ch->o_kn[L], l->kva_ln, c->kv_lora * sizeof(float));
        memcpy(a + ch->o_ikw[L], l->ik_nw, c->index_hd * sizeof(float));
        if (l->ik_nb) memcpy(a + ch->o_ikb[L], l->ik_nb, c->index_hd * sizeof(float));
        if (l->ikpa) memcpy(a + ch->o_ape[L], l->ikpa, (size_t)c->index_kpool * c->index_hd * sizeof(float));
        if (l->rbias) memcpy(a + ch->o_rb[L], l->rbias, (size_t)c->n_experts * sizeof(float));
        memcpy(a + ch->o_men, m->mtp.enorm, D * sizeof(float));
        memcpy(a + ch->o_mhn, m->mtp.hnorm, D * sizeof(float));
        memcpy(a + ch->o_mno, m->mtp.norm, D * sizeof(float));
    }
    if (!why && !(ch->prm = cc_buf(n * sizeof(float), CC_DEV))) why = "device memory for the parameters";
    if (!why && !(cc_begin() && cc_write(ch->prm, 0, a, n * sizeof(float)) && cc_submit(1))) why = "the parameters' upload";
    free(a);
    /* every layer's mixes, matrices, per-head floats and KDA state */
    for (int i = 0; !why && i < L; i++) {
        const GLayer *l = &m->layer[i];
        if (!coli_cuda_tensor_upload(&ch->fna[i], l->hc_attn_fn, NULL, 0, HD, nm, g_cud.dev) ||
            !coli_cuda_tensor_upload(&ch->fnf[i], l->hc_ffn_fn, NULL, 0, HD, nm, g_cud.dev)) { why = "a mix matrix the device refused"; break; }
        /* the router as floats, for the frame's logits: refused, that layer's stay the host's */
        if (g53u_gate_on() && i >= c->first_dense && l->router &&
            !coli_cuda_tensor_upload(&ch->rt[i], l->router, NULL, 0, D, c->n_experts, g_cud.dev)) ch->rt[i] = NULL;
        Mat *w[16]; const int nw = g53u_layer_mats(m, i, w);
        for (int k = 0; k < nw && !why; k++) {
            if (w[k]->vk_hgemv) continue;   /* below, as floats */
            if (!g53u_tensor(w[k])) why = "a matrix the device refused";
        }
        if (!why && c->is_full[i]) {
            const Mat *hm[2] = {&l->kvb_kt, &l->kvb_v};
            CcBuf **hb[2] = {&ch->kbt[i], &ch->kbv[i]};
            for (int k = 0; k < 2 && !why; k++) {
                float *fl = g53u_floats(hm[k]);
                const size_t bytes = (size_t)hm[k]->rows * hm[k]->columns * sizeof(float);
                if (!fl) { why = "memory"; break; }
                if (!(*hb[k] = cc_buf(bytes, CC_DEV)) || !(cc_begin() && cc_write(*hb[k], 0, fl, bytes) && cc_submit(1)))
                    why = "an MLA matrix's floats the device refused";
                free(fl);
            }
        }
        if (!why && !c->is_full[i] && !((ch->win[i] = cc_buf((size_t)3 * P * c->conv_k * sizeof(float), CC_DEV)) &&
                                        (ch->st[i] = cc_buf((size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float), CC_DEV))))
            why = "device memory for a KDA state";
    }
    if (why) { g53u_decline(why); return 0; }
    ch->ok = 1;
    int full = 0, dense = 0;
    for (int i = 0; i < L; i++) { full += c->is_full[i]; dense += i < c->first_dense; }
    fprintf(stderr, "[CUDA] glm53 chain: %d layers on the card (%d KDA, %d MLA with the k-pooled indexer, %d dense), %d streams, "
                    "%.1f MiB of parameters (COLI_CUDA_CHAIN=0: the CPU)\n", L, L - full, full, dense, H, n * 4 / 1048576.0);
    return 1;
}

/* a chunk's scratch at `rows` rows and the indexer's scores at `ctx` positions */
static int g53u_scratch(G53U *ch, const GModel *m, int rows, int ctx) {
    const Cfg *c = &m->c;
    const int D = c->hidden, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, P = c->kda_proj, NH = c->n_heads, K = c->kv_lora;
    const int IH = c->index_nh, ID = c->index_hd, MI = c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter;
    const int width = coli_sparse_index_width(c->index_topk, c->index_kpool, c->index_kpool_tail);
    const size_t r = (size_t)rows;
    ch->kvd_layer = r * (K + 2 * ID);
    int ok = g53u_res(&ch->xs, r * HD, CC_DEV) && g53u_res(&ch->xn, r * HD, CC_DEV) && g53u_res(&ch->col, r * D, CC_DEV) &&
             g53u_res(&ch->nrm, r * D, CC_DEV) && g53u_res(&ch->br, r * D, CC_DEV) && g53u_res(&ch->mix, r * nm, CC_DEV) &&
             g53u_res(&ch->hp, r * (2 * H + H * H), CC_DEV) && g53u_res(&ch->gs, r * MI, CC_DEV) &&
             g53u_res(&ch->us, r * MI, CC_DEV) && g53u_res(&ch->hs, r * MI, CC_DEV) && g53u_res(&ch->ds, r * D, CC_DEV) &&
             g53u_res(&ch->h2d, r * D, CC_DOWN) && g53u_res(&ch->kvd, (size_t)(c->n_layers + 1) * ch->kvd_layer, CC_DOWN) &&
             g53u_res(&ch->xd, r * HD, CC_DOWN) && g53u_res(&ch->routed, r * D, CC_UP) &&
             g53u_res(&ch->gsc, r * (size_t)c->n_experts, CC_DOWN) && g53u_res(&ch->gsc2, (size_t)c->n_experts, CC_DOWN);
    if (ok && P > 0)
        ok = g53u_res(&ch->qkv3, 3 * r * P, CC_DEV) && g53u_res(&ch->cm, r * 3 * P, CC_DEV) && g53u_res(&ch->kf, r * P, CC_DEV) &&
             g53u_res(&ch->kb, r * c->kda_heads, CC_DEV) && g53u_res(&ch->kg, r * P, CC_DEV) &&
             g53u_res(&ch->klow, r * c->kda_hd, CC_DEV) && g53u_res(&ch->ky, r * P, CC_DEV);
    if (ok)
        ok = g53u_res(&ch->ikd, r * ID, CC_DEV) && g53u_res(&ch->iq, r * IH * ID, CC_DEV) && g53u_res(&ch->ihw, r * IH, CC_DEV) &&
             g53u_res(&ch->igd, r * ID, CC_DEV) && g53u_res(&ch->isc, r * (size_t)(ctx / c->index_kpool + 1), CC_DEV) &&
             g53u_res(&ch->sel, r * (size_t)(1 + width), CC_DEV) &&
             g53u_res(&ch->qa, r * c->q_lora, CC_DEV) && g53u_res(&ch->q, r * NH * c->qk_nope, CC_DEV) && g53u_res(&ch->kvs, r * K, CC_DEV) &&
             g53u_res(&ch->qabs, r * NH * K, CC_DEV) && g53u_res(&ch->clat, r * NH * K, CC_DEV) && g53u_res(&ch->ctx, r * NH * c->v_head, CC_DEV);
    if (!ok) return 0;
    if (ch->rows < rows) {
        float *hr = (float *)realloc(ch->host_routed, r * D * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}
/* the MLA mirror: room for `need` positions, the rows filled again when it grows */
static int g53u_mirror(G53U *ch, const GModel *m, int need, int limit) {
    const Cfg *c = &m->c; const int L = c->n_layers, ID = c->index_hd, pool = c->index_kpool;
    if (ch->cap >= need) return 1;
    int cap = 256; while (cap < need) cap *= 2;
    if (coli_kv_plan()) cap = limit;   /* planned: the slot's whole context at the first, never grown (coli_kv_plan.h) */
    if (cap > limit) cap = limit;
    if (cap < need) return 0;
    for (int i = 0; i <= L; i++) {   /* layer L: the MTP head's, when it is on the card */
        if (i < L ? !c->is_full[i] : ch->mtp <= 0) continue;
        cc_free(ch->lat[i]); cc_free(ch->ik[i]); cc_free(ch->ig[i]); cc_free(ch->pk[i]);
        ch->lat[i] = ch->ik[i] = ch->ig[i] = ch->pk[i] = NULL;
        ch->kv_valid[i] = ch->pool_valid[i] = 0;
    }
    ch->cap = 0; ch->mtp_rows = 0;
    const int h = g53u_lat16_want(c);
    for (int i = 0; i <= L; i++) {
        if (i < L ? !c->is_full[i] : ch->mtp <= 0) continue;
        if (!(ch->lat[i] = cc_buf((size_t)cap * c->kv_lora * (h ? 2 : sizeof(float)), CC_DEV)) ||
            !(ch->ik[i] = cc_buf((size_t)cap * ID * sizeof(float), CC_DEV)) || !(ch->ig[i] = cc_buf((size_t)cap * ID * sizeof(float), CC_DEV)) ||
            !(ch->pk[i] = cc_buf((size_t)(cap / pool + 1) * ID * sizeof(float), CC_DEV))) return 0;
    }
    ch->cap = cap; ch->lat16 = h;
    static int said = -1;
    if (said != h) {
        said = h;
        fprintf(stderr, "[CUDA] glm53 chain: the MLA latent mirror in %s (%.1f MiB a layer at %d positions)%s\n", h ? "float16" : "float32",
                (double)cap * c->kv_lora * (h ? 2 : 4) / 1048576.0, cap,
                h ? "" : g53u_lat16_env() ? "; the module takes no float16 latent" : "; COLI_CUDA_KV16=0");
    }
    return 1;
}
/* the uploads that make the device the owner's below `start` (into the open frame) */
static int g53u_push(G53U *ch, const GModel *m, const GSession *s, int start) {
    const Cfg *c = &m->c; const int L = c->n_layers, K = c->kv_lora, ID = c->index_hd;
    int ok = 1;
    if (ch->where == G53U_HOST) {
        const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
        for (int i = 0; i < L && ok; i++)
            if (!c->is_full[i])
                ok = cc_write(ch->st[i], 0, s->layer[i].kda_state, ns * sizeof(float)) &&
                     cc_write(ch->win[i], 0, s->layer[i].kda_window, nw * sizeof(float));
        ch->where = G53U_BOTH;
    }
    for (int i = 0; i < L && ok; i++) {
        if (!c->is_full[i]) continue;
        const GLayerState *ls = &s->layer[i];
        const int t0 = ch->kv_valid[i], n = start - t0;
        if (ch->pool_valid[i] > start / c->index_kpool) ch->pool_valid[i] = start / c->index_kpool;   /* rows from start change */
        if (n <= 0) continue;
        if (ch->lat16) {   /* float16: the host's rows rounded as the device rounds its own */
            const size_t e = (size_t)n * K;
            if (ch->lat16_cap < e) {
                uint16_t *nb = realloc(ch->lat16_up, e * sizeof *nb);
                if (!nb) return 0;
                ch->lat16_up = nb; ch->lat16_cap = e;
            }
            kv16_pack(ch->lat16_up, ls->latent + (size_t)t0 * K, (int64_t)e);
            ok = cc_write(ch->lat[i], (size_t)t0 * K / 2, ch->lat16_up, e * 2);
        } else ok = cc_write(ch->lat[i], (size_t)t0 * K, ls->latent + (size_t)t0 * K, (size_t)n * K * sizeof(float));
        ok = ok &&
             cc_write(ch->ik[i], (size_t)t0 * ID, ls->ikeys + (size_t)t0 * ID, (size_t)n * ID * sizeof(float)) &&
             cc_write(ch->ig[i], (size_t)t0 * ID, ls->igates + (size_t)t0 * ID, (size_t)n * ID * sizeof(float));
        ch->kv_valid[i] = start;
    }
    return ok;
}
static void g53u_pull(G53U *ch, const GModel *m, GSession *s, int from, int to, int pb, int n) {
    const Cfg *c = &m->c; const int K = c->kv_lora, ID = c->index_hd;
    for (int i = from; i < to; i++) {
        if (!c->is_full[i]) continue;
        const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)i * ch->kvd_layer;
        GLayerState *ls = &s->layer[i];
        memcpy(ls->latent + (size_t)pb * K, kv, (size_t)n * K * sizeof(float));
        memcpy(ls->ikeys + (size_t)pb * ID, kv + (size_t)n * K, (size_t)n * ID * sizeof(float));
        memcpy(ls->igates + (size_t)pb * ID, kv + (size_t)n * (K + ID), (size_t)n * ID * sizeof(float));
    }
}

/* ---- the KDA state between the host and the device --------------------------------------- */
static void g53u_rec_reset(G53U *ch, int base) { ch->rec_base = base; ch->rec_len = 0; ch->rec_ok = 1; }
/* ---- several sessions at once (KV_SLOTS > 1): a place a session on the card, glm53_chain.h's places on CUDA ---- */
static int g53u_places_want(const G53U *ch) { return g_g53_mux && ch && ch->ok && !ch->failed && coli_kv_plan() && ch->cap > 0; }
static void g53u_place_save(G53U *ch) {
    if (!ch->pl || ch->pl_cur < 0) return;
    G53uPlace *p = &ch->pl[ch->pl_cur];
    p->s = ch->owner; p->lat = ch->lat; p->ik = ch->ik; p->ig = ch->ig; p->pk = ch->pk; p->win = ch->win; p->st = ch->st;
    p->kv_valid = ch->kv_valid; p->pool_valid = ch->pool_valid; p->where = ch->where;
    p->rec = ch->rec; p->rec_base = ch->rec_base; p->rec_len = ch->rec_len; p->rec_cap = ch->rec_cap; p->rec_ok = ch->rec_ok;
}
static void g53u_place_load(G53U *ch, int k) {
    G53uPlace *p = &ch->pl[k];
    ch->owner = p->s; ch->lat = p->lat; ch->ik = p->ik; ch->ig = p->ig; ch->pk = p->pk; ch->win = p->win; ch->st = p->st;
    ch->kv_valid = p->kv_valid; ch->pool_valid = p->pool_valid; ch->where = p->where;
    ch->rec = p->rec; ch->rec_base = p->rec_base; ch->rec_len = p->rec_len; ch->rec_cap = p->rec_cap; ch->rec_ok = p->rec_ok;
    ch->pl_cur = k;
}
static int g53u_place_of(const G53U *ch, const GSession *s) {
    if (!ch || !ch->pl || !s) return -1;
    for (int k = 0; k < ch->npl; k++) if (k != ch->pl_cur && ch->pl[k].s == s) return k;
    return ch->owner == s ? ch->pl_cur : -1;
}
static size_t g53u_place_bytes(const G53U *ch, const GModel *m) {
    const Cfg *c = &m->c; size_t b = 0;
    for (int i = 0; i < c->n_layers; i++)
        b += c->is_full[i] ? (size_t)ch->cap * c->kv_lora * (ch->lat16 ? 2 : 4) + (size_t)ch->cap * 2 * c->index_hd * 4 +
                             ((size_t)ch->cap / c->index_kpool + 1) * c->index_hd * 4
                           : (size_t)3 * c->kda_proj * c->conv_k * 4 + (size_t)c->kda_heads * c->kda_hd * c->kda_hd * 4;
    return b;
}
static void g53u_place_free(const GModel *m, G53uPlace *p) {
    for (int i = 0; i < m->c.n_layers; i++) {
        if (p->lat) cc_free(p->lat[i]);
        if (p->ik) cc_free(p->ik[i]);
        if (p->ig) cc_free(p->ig[i]);
        if (p->pk) cc_free(p->pk[i]);
        if (p->win) cc_free(p->win[i]);
        if (p->st) cc_free(p->st[i]);
    }
    free(p->lat); free(p->ik); free(p->ig); free(p->pk); free(p->win); free(p->st); free(p->kv_valid); free(p->pool_valid); free(p->rec);
    memset(p, 0, sizeof *p);
}
static int g53u_place_new(G53U *ch, const GModel *m) {
    const Cfg *c = &m->c; const int L = c->n_layers, ID = c->index_hd, pool = c->index_kpool;
    if (ch->pl_full || ch->npl >= g_n_slots || (g_g53_places_plan > 0 && ch->npl >= g_g53_places_plan)) return -1;
    size_t fr = 0, tot = 0;
    coli_cuda_mem_info(coli_cuda_device_at(0), &fr, &tot);
    const size_t need = g53u_place_bytes(ch, m);
    G53uPlace p; memset(&p, 0, sizeof p); p.where = G53U_HOST;
    /* a place the plan kept room for leaves 64 MiB free; one past a plan, 512 */
    int ok = need + ((size_t)(g_g53_places_plan > 0 ? 64 : 512) << 20) <= fr;
    if (ok) {
        p.lat = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)); p.ik = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *));
        p.ig = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)); p.pk = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *));
        p.win = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)); p.st = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *));
        p.kv_valid = (int *)calloc((size_t)L, sizeof(int)); p.pool_valid = (int *)calloc((size_t)L, sizeof(int));
        ok = p.lat && p.ik && p.ig && p.pk && p.win && p.st && p.kv_valid && p.pool_valid;
    }
    for (int i = 0; i < L && ok; i++) {
        if (c->is_full[i])
            ok = (p.lat[i] = cc_buf((size_t)ch->cap * c->kv_lora * (ch->lat16 ? 2 : sizeof(float)), CC_DEV)) &&   /* the chain's element */
                 (p.ik[i] = cc_buf((size_t)ch->cap * ID * sizeof(float), CC_DEV)) && (p.ig[i] = cc_buf((size_t)ch->cap * ID * sizeof(float), CC_DEV)) &&
                 (p.pk[i] = cc_buf((size_t)(ch->cap / pool + 1) * ID * sizeof(float), CC_DEV));
        else
            ok = (p.win[i] = cc_buf((size_t)3 * c->kda_proj * c->conv_k * sizeof(float), CC_DEV)) &&
                 (p.st[i] = cc_buf((size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float), CC_DEV));
    }
    if (ok) { ch->pl[ch->npl] = p; return ch->npl++; }
    g53u_place_free(m, &p);
    ch->pl_full = 1;
    fprintf(stderr, "[CUDA] glm53 chain: %d session%s state on the card (one more takes %.2f GiB, %.2f GiB free); the others hand "
                    "a place over\n", ch->npl, ch->npl == 1 ? "'s" : "s'", need / 1073741824.0, fr / 1073741824.0);
    return -1;
}
static void g53u_sync_host(const GModel *m, const GSession *s);
static int g53u_place_enter(G53U *ch, const GModel *m, const GSession *s) {
    if (!ch->pl) {
        if (!(ch->pl = (G53uPlace *)calloc((size_t)g_n_slots, sizeof(G53uPlace)))) return 0;
        ch->npl = 1; ch->pl_cur = 0;
        g53u_place_save(ch);
        fprintf(stderr, "[CUDA] glm53 chain: KV_SLOTS=%d: each session's state on the card while there is room (%.2f GiB a "
                        "session at %d positions), a decode step of each in turn\n", g_n_slots, g53u_place_bytes(ch, m) / 1073741824.0, ch->cap);
    }
    ch->pl_clock++;
    int k = g53u_place_of(ch, s);
    if (k == ch->pl_cur) { ch->pl[k].used = ch->pl_clock; return 1; }
    g53u_place_save(ch);
    if (k < 0) {
        for (int j = 0; j < ch->npl && k < 0; j++) if (!ch->pl[j].s) k = j;
        if (k < 0) k = g53u_place_new(ch, m);
        if (k < 0) {   /* hand the oldest over: its session's state to the host */
            for (int j = 0; j < ch->npl; j++) if (k < 0 || ch->pl[j].used < ch->pl[k].used) k = j;
            if (k < 0) return 0;
            g53u_place_load(ch, k);
            g53u_sync_host(m, ch->owner);
            if (ch->where == G53U_DEV) return 0;   /* the device went on the way */
            ch->pl_handed++;
        }
        g53u_place_load(ch, k);
        ch->owner = s; ch->where = G53U_HOST;
        for (int i = 0; i < m->c.n_layers; i++) ch->kv_valid[i] = ch->pool_valid[i] = 0;
    } else g53u_place_load(ch, k);
    ch->pl[k].used = ch->pl_clock;
    ch->pl_switches++;
    return 1;
}
static void g53u_places_report(void) {
    G53U *ch = g_g53u;
    if (!ch || !ch->pl) return;
    int held = 0; for (int k = 0; k < ch->npl; k++) held += ch->pl[k].s != NULL || k == ch->pl_cur;
    fprintf(stderr, "[CUDA] glm53 chain: KV_SLOTS=%d: %d sessions' state on the card (%d places), %llu switches between them, "
                    "%llu handed over\n", g_n_slots, held, ch->npl, ch->pl_switches, ch->pl_handed);
}
/* the host's copy of s's KDA state made current (before anything reads it there) */
static void g53u_sync_host(const GModel *m, const GSession *s) {
    G53U *ch = g_g53u;
    const int pk = g53u_place_of(ch, s);
    if (ch && ch->ok && pk >= 0 && pk != ch->pl_cur) {   /* a parked place: its state read back where it is */
        if (ch->pl[pk].where != G53U_DEV) return;
        const int cur = ch->pl_cur;
        g53u_place_save(ch); g53u_place_load(ch, pk);
        g53u_sync_host(m, s);
        g53u_place_save(ch); g53u_place_load(ch, cur);
        return;
    }
    if (!ch || !ch->ok || ch->owner != s || ch->where != G53U_DEV || !s) return;
    const Cfg *c = &m->c;
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
    int ok = cc_finish();
    for (int i = 0; i < c->n_layers && ok; i++) {
        if (c->is_full[i]) continue;
        ok = cc_read(ch->st[i], 0, s->layer[i].kda_state, ns * sizeof(float)) && cc_read(ch->win[i], 0, s->layer[i].kda_window, nw * sizeof(float));
    }
    if (!ok) { fprintf(stderr, "[CUDA] glm53 chain: the device was lost holding the KDA state; it is rebuilt at the next step\n"); return; }
    ch->where = G53U_BOTH;
    g53u_rec_reset(ch, s->filled);
}
static void g53u_host_wrote(const GSession *s) {
    if (g_g53u && g_g53u->owner == s) g_g53u->where = G53U_HOST;
    const int pk = g53u_place_of(g_g53u, s);
    if (pk >= 0 && pk != g_g53u->pl_cur) g_g53u->pl[pk].where = G53U_HOST;
}
static void g53u_session_gone(const GSession *s) {
    if (g_g53u && g_g53u->owner == s) { g_g53u->owner = NULL; g_g53u->where = G53U_HOST; }
    const int pk = g53u_place_of(g_g53u, s);
    if (pk >= 0 && pk != g_g53u->pl_cur) { g_g53u->pl[pk].s = NULL; g_g53u->pl[pk].where = G53U_HOST; }
}
/* the CPU runs s's layers from `start`: the device's state stale after, the MLA rows from start on */
static void g53u_cpu_one(const GModel *m, G53U *ch, int start) {
    ch->where = G53U_HOST;
    for (int i = 0; i < m->c.n_layers; i++) {
        if (ch->kv_valid[i] > start) ch->kv_valid[i] = start;
        if (ch->pool_valid[i] > start / m->c.index_kpool) ch->pool_valid[i] = start / m->c.index_kpool;
    }
}
static void g53u_cpu_step(const GModel *m, const GSession *s, int start) {
    G53U *ch = g_g53u;
    const int pk = g53u_place_of(ch, s);
    if (ch && ch->ok && pk >= 0 && pk != ch->pl_cur) {   /* a parked place: its state current on the host, its rows stale */
        g53u_sync_host(m, s);
        G53uPlace *p = &ch->pl[pk];
        p->where = G53U_HOST;
        for (int i = 0; i < m->c.n_layers; i++) {
            if (p->kv_valid[i] > start) p->kv_valid[i] = start;
            if (p->pool_valid[i] > start / m->c.index_kpool) p->pool_valid[i] = start / m->c.index_kpool;
        }
        return;
    }
    if (!ch || !ch->ok || ch->owner != s) return;
    g53u_sync_host(m, s);
    g53u_cpu_one(m, ch, start);
}
/* the device lost: the host's state rebuilt on the CPU from the recorded input rows when the device
 * held the newest, the chain off from here on */
static void g53u_rebuild(GModel *m, GSession *s, G53U *ch, int upto) {
    const Cfg *c = &m->c; const int H = c->hc_mult, D = c->hidden;
    if (!ch->rec_ok || ch->rec_base + ch->rec_len < upto) {
        fprintf(stderr, "[CUDA] glm53 chain: the device was lost with a KDA state its recorded rows do not describe -- stopping "
                        "(COLI_CUDA_CHAIN=0 keeps the state on the CPU)\n");
        exit(1);
    }
    const int n = upto - ch->rec_base;
    if (n <= 0) return;
    float *xs = (float *)malloc((size_t)n * H * D * sizeof(float)), *xn = (float *)malloc((size_t)n * H * D * sizeof(float));
    if (!xs || !xn) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    for (int t = 0; t < n; t++) for (int h = 0; h < H; h++) memcpy(xs + ((size_t)t * H + h) * D, ch->rec + (size_t)t * D, (size_t)D * sizeof(float));
    run_layers(m, s, xs, xn, n, ch->rec_base, 0, c->n_layers);
    free(xs); free(xn);
}
static void g53u_recover(GModel *m, GSession *s, int start, int dev) {
    G53U *ch = g_g53u;
    if (ch->pl) {   /* the parked places whose sessions' newest KDA state was on the card: rebuilt first */
        const int cur = ch->pl_cur;
        for (int k = 0; k < ch->npl; k++) {
            if (k == cur || !ch->pl[k].s || ch->pl[k].where != G53U_DEV) continue;
            g53u_place_save(ch); g53u_place_load(ch, k);
            GSession *ps = (GSession *)ch->owner;
            fprintf(stderr, "[CUDA] glm53 chain: the device was lost; rebuilding a parked session's state of %d positions on the CPU\n",
                    ps->filled - ch->rec_base);
            g53u_rebuild(m, ps, ch, ps->filled);
            ch->where = G53U_HOST;
            g53u_place_save(ch);
        }
        g53u_place_load(ch, cur);
    }
    const int had = ch->owner == s && dev;
    ch->ok = 0; ch->failed = 1; ch->owner = NULL; ch->where = G53U_HOST;
    g_g53u_off = 1;
    if (!had) { fprintf(stderr, "[CUDA] glm53 chain: the device was lost; the host's state is current, the CPU runs from here on\n"); return; }
    const Cfg *c = &m->c; const int H = c->hc_mult, D = c->hidden;
    if (!ch->rec_ok || ch->rec_base + ch->rec_len < start) {
        fprintf(stderr, "[CUDA] glm53 chain: the device was lost with a KDA state its recorded rows do not describe -- stopping "
                        "(COLI_CUDA_CHAIN=0 keeps the state on the CPU)\n");
        exit(1);
    }
    const int n = start - ch->rec_base;
    fprintf(stderr, "[CUDA] glm53 chain: the device was lost; rebuilding the state of %d positions on the CPU, which runs from here on\n", n);
    if (n <= 0) return;
    float *xs = (float *)malloc((size_t)n * H * D * sizeof(float)), *xn = (float *)malloc((size_t)n * H * D * sizeof(float));
    if (!xs || !xn) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    for (int t = 0; t < n; t++) for (int h = 0; h < H; h++) memcpy(xs + ((size_t)t * H + h) * D, ch->rec + (size_t)t * D, (size_t)D * sizeof(float));
    run_layers(m, s, xs, xn, n, ch->rec_base, 0, c->n_layers);
    free(xs); free(xn);
}

/* ---- one layer's pieces ---------------------------------------------------------------- */
static int g53u_pre(G53U *ch, const GModel *m, ColiCudaTensor *fn, size_t hco, size_t lno, int n) {
    const Cfg *c = &m->c; const int H = c->hc_mult, D = c->hidden, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H;
    CcMhc sp = {n, H, D, c->hc_iters, 0, HD, 0, nm, 0, hr, 0, D, (int)hco, 0, c->eps, c->hc_eps, 0.f};
    CcNorm nr = {n, D, 1, 0, D, D, 0, D, D, (int)lno, 0, 0, c->eps, 1.f};
    return cc_matmul(fn, ch->xs, 0, ch->mix, 0, n) && cc_mhc(CC_MHC_SPLIT, ch->xs, ch->mix, ch->hp, ch->prm, NULL, &sp) &&
           cc_mhc(CC_MHC_COLLAPSE, ch->xs, NULL, ch->hp, NULL, ch->col, &sp) && cc_norm(ch->col, ch->prm, ch->nrm, &nr);
}
static int g53u_post(G53U *ch, const GModel *m, int n) {   /* xn = mix(xs) + post * br, then the two swap */
    const Cfg *c = &m->c; const int H = c->hc_mult, D = c->hidden, HD = H * D, hr = 2 * H + H * H;
    CcMhc po = {n, H, D, c->hc_iters, 0, HD, 0, D, 0, hr, 0, HD, 0, 0, c->eps, c->hc_eps, 0.f};
    if (!cc_mhc(CC_MHC_POST, ch->xs, ch->br, ch->hp, NULL, ch->xn, &po)) return 0;
    CcBuf *t = ch->xs; ch->xs = ch->xn; ch->xn = t;
    return 1;
}
static int g53u_mlp(G53U *ch, const GModel *m, const Mat *g, const Mat *u, const Mat *d, CcBuf *out, int n) {
    const int I = g->rows;
    CcMhc sw = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, n * I, 0.f, 0.f, m->c.swiglu_limit};
    return cc_matmul(g53u_tensor(g), ch->nrm, 0, ch->gs, 0, n) && cc_matmul(g53u_tensor(u), ch->nrm, 0, ch->us, 0, n) &&
           cc_mhc(CC_SWIGLU_CLAMP, ch->gs, ch->us, NULL, NULL, ch->hs, &sw) && cc_matmul(g53u_tensor(d), ch->hs, 0, out, 0, n);
}
static int g53u_kda(G53U *ch, const GModel *m, const GLayer *l, int i, int n) {
    const Cfg *c = &m->c; const int P = c->kda_proj, HK = c->kda_heads, KD = c->kda_hd, r = ch->rows;
    CcKdaConv cp = {n, 3 * P, c->conv_k, P, 0, P, r * P, 0, 3 * P, (int)ch->o_conv[i], 0};
    CcKdaRec rp = {n, HK, KD, P, 0, 3 * P, 0, P, 0, HK, 0, P, 0, P, 0, (int)ch->o_kda[i], c->gate_lb, 1e-6f, c->eps};
    int ok = cc_matmul(g53u_tensor(&l->kq), ch->nrm, 0, ch->qkv3, 0, n) &&
             cc_matmul(g53u_tensor(&l->kk), ch->nrm, 0, ch->qkv3, (size_t)r * P, n) &&
             cc_matmul(g53u_tensor(&l->kv), ch->nrm, 0, ch->qkv3, (size_t)2 * r * P, n) &&
             cc_matmul(g53u_tensor(&l->kfa), ch->nrm, 0, ch->klow, 0, n) &&
             cc_matmul(g53u_tensor(&l->kfb), ch->klow, 0, ch->kf, 0, n) &&
             cc_matmul(g53u_tensor(&l->kb), ch->nrm, 0, ch->kb, 0, n) &&
             cc_matmul(g53u_tensor(&l->kga), ch->nrm, 0, ch->klow, 0, n) &&
             cc_matmul(g53u_tensor(&l->kgb), ch->klow, 0, ch->kg, 0, n);
    if (ch->keep && n == ch->keep && n >= 2 && n <= 3) {   /* an MTP verify: a row at a time (the same bits), the state and
                                                          * window after each row but the last kept */
        const size_t ns = (size_t)HK * KD * KD, nw = (size_t)3 * P * c->conv_k;
        for (int r = 0; r + 1 < n; r++) {
            if (!ch->kst[r] && (!(ch->kst[r] = (CcBuf **)calloc((size_t)c->n_layers, sizeof(CcBuf *))) ||
                                !(ch->kwin[r] = (CcBuf **)calloc((size_t)c->n_layers, sizeof(CcBuf *))))) return 0;
            if (!ch->kst[r][i] && !(ch->kst[r][i] = cc_buf(ns * sizeof(float), CC_DEV))) return 0;
            if (!ch->kwin[r][i] && !(ch->kwin[r][i] = cc_buf(nw * sizeof(float), CC_DEV))) return 0;
        }
        for (int r = 0; r < n && ok; r++) {
            CcKdaConv cr = cp; cr.S = 1; cr.in_off = r * P; cr.out_off = r * 3 * P;
            ok = cc_kda_conv(ch->qkv3, ch->prm, ch->win[i], ch->cm, &cr) && (r + 1 == n || cc_copy(ch->kwin[r][i], 0, ch->win[i], 0, nw));
        }
        for (int r = 0; r < n && ok; r++) {
            CcKdaRec rr = rp; rr.S = 1;
            rr.m_off = r * 3 * P; rr.f_off = r * P; rr.b_off = r * HK; rr.g_off = r * P; rr.y_off = r * P;
            ok = cc_kda_rec(KD, ch->cm, ch->kf, ch->kb, ch->kg, ch->prm, ch->st[i], ch->ky, &rr, 0) &&
                 (r + 1 == n || cc_copy(ch->kst[r][i], 0, ch->st[i], 0, ns));
        }
        return ok && cc_matmul(g53u_tensor(&l->ko), ch->ky, 0, ch->br, 0, n);
    }
    return ok && cc_kda_conv(ch->qkv3, ch->prm, ch->win[i], ch->cm, &cp) &&
           cc_kda_rec(KD, ch->cm, ch->kf, ch->kb, ch->kg, ch->prm, ch->st[i], ch->ky, &rp, 0) &&
           cc_matmul(g53u_tensor(&l->ko), ch->ky, 0, ch->br, 0, n);
}
/* the MLA layer (vk_chain.c's vkc_mla_qkv and vkc_mla_attn with no rotated part, k_b and v_b split)
 * with the k-pooled indexer, glm53_chain.h's g53c_mla */
static int g53u_mla(G53U *ch, const GModel *m, const GLayer *l, int i, int n, int pb) {
    const Cfg *c = &m->c;
    const int NH = c->n_heads, Q = c->qk_nope, V = c->v_head, K = c->kv_lora, QL = c->q_lora, HK = NH * K, HV = NH * V;
    const int IH = c->index_nh, ID = c->index_hd, pool = c->index_kpool;
    const int width = coli_sparse_index_width(c->index_topk, pool, c->index_kpool_tail);
    const size_t ko = (size_t)i * ch->kvd_layer;
    CcNorm qn = {n, QL, 1, 0, QL, QL, 0, QL, QL, (int)ch->o_qn[i], 0, 0, c->eps, 1.f};
    CcNorm kn = {n, K, 1, 0, K, K, pb * K, K, K, (int)ch->o_kn[i], 0, 0, c->eps, 1.f};
    CcNorm kn16 = {n, K, 1, 0, K, K, 0, K, K, (int)ch->o_kn[i], 0, 0, c->eps, 1.f};   /* float16: normalized in place first */
    const CcRegion lr = {(size_t)pb * K, 0, (size_t)n * K};
    CcMlaRow ln = {n, 1, 0, ID, 0, 0, ID, 0, pb * ID, ID, 0, 0, 0, (int)ch->o_ikw[i], (int)ch->o_ikb[i], l->ik_nb != NULL, 1e-5f};
    const int done = (pb + n) / pool, p0 = ch->pool_valid[i];
    CcDsaPool kp = {done > p0 ? done - p0 : 0, pool, p0, ID, 0, ID, (int)ch->o_ape[i], 0, 0, ID};
    CcDsaPick sp = {n, pb, IH, ID, c->index_topk, pool, 0, IH * ID, 0, IH, 0, c->index_kpool_tail, (pb + n) / pool + 1,
                    1 + width, sqrtf((float)IH), 1.f / sqrtf((float)ID)};
    CcHgemv qa = {0, n, NH, K, K, 0, 0, NH * Q, Q, 0, HK, K, 0, 0, 0, Q, 0};
    CcMlaCore cp = {n, NH, K, 0, pb, 0, 0, HK, K, 0, 0, 0, 0, K, 0, 0, 0, 1 + width, 0, HK, K, 1.0f / sqrtf((float)Q)};
    CcHgemv va = {0, n, NH, V, V, 0, 0, HK, K, 0, HV, V, 0, HV, 0, K, 0};
    const int ok =
        cc_matmul(g53u_tensor(&l->qa), ch->nrm, 0, ch->qa, 0, n) && cc_norm(ch->qa, ch->prm, ch->qa, &qn) &&
        cc_matmul(g53u_tensor(&l->qb), ch->qa, 0, ch->q, 0, n) &&
        cc_matmul(g53u_tensor(&l->kva), ch->nrm, 0, ch->kvs, 0, n) &&
        (ch->lat16 ? cc_norm(ch->kvs, ch->prm, ch->kvs, &kn16) && cc_copy_regions_h(ch->lat[i], ch->kvs, &lr, 1) &&
                     cc_copy(ch->kvd, ko, ch->kvs, 0, (size_t)n * K)
                   : cc_norm(ch->kvs, ch->prm, ch->lat[i], &kn) && cc_copy(ch->kvd, ko, ch->lat[i], (size_t)pb * K, (size_t)n * K)) &&
        cc_matmul(g53u_tensor(&l->iwq), ch->qa, 0, ch->iq, 0, n) &&
        cc_matmul(g53u_tensor(&l->iwk), ch->nrm, 0, ch->ikd, 0, n) &&
        cc_mla_lnorm(ch->ikd, ch->prm, ch->ik[i], &ln) &&
        cc_matmul(g53u_tensor(&l->ikpg), ch->nrm, 0, ch->igd, 0, n) &&
        cc_copy(ch->ig[i], (size_t)pb * ID, ch->igd, 0, (size_t)n * ID) &&
        cc_matmul(g53u_tensor(&l->iwp), ch->nrm, 0, ch->ihw, 0, n) &&
        cc_copy(ch->kvd, ko + (size_t)n * K, ch->ik[i], (size_t)pb * ID, (size_t)n * ID) &&
        cc_copy(ch->kvd, ko + (size_t)n * (K + ID), ch->igd, 0, (size_t)n * ID) &&
        cc_dsa_pool_keys(ch->ik[i], ch->ig[i], ch->prm, ch->pk[i], &kp) &&
        cc_dsa_pool_select(ch->iq, ch->ihw, ch->pk[i], ch->isc, ch->sel, &sp) &&
        cc_mla_hgemv(ch->kbt[i], ch->q, ch->qabs, NULL, &qa) &&
        (cc_mla_lat16(ch->lat16) >= 0) && cc_mla_core(ch->qabs, NULL, ch->lat[i], NULL, ch->sel, ch->clat, &cp) &&
        cc_mla_hgemv(ch->kbv[i], ch->clat, ch->ctx, NULL, &va) &&
        cc_matmul(g53u_tensor(&l->o), ch->ctx, 0, ch->br, 0, n);
    if (ok && done > ch->pool_valid[i]) ch->pool_valid[i] = done;
    return ok;
}

/* ---- the routed experts in the frame (cc_route, cc_moe; the CUDA tier's table) ------------ */
/* inkling2_cuchain.h's: a decode step's (or an MTP verify's) rows route on the card (cc_route: the sigmoids, the
 * bias for the pick only, the K picks' sigmoids over their sum times routed_scale, ffn_layer_ex's) and run a
 * layer's experts there (cc_moe, act 2 the clamped SwiGLU) when the tier holds every expert of the layer on the
 * card, then go on to the next layer with no wait for the host: with every layer so, a step is one frame. The
 * routes come back at the frame's end for the books (the usage counts, the tier's heat). COLI_CUDA_CHAIN_MOE=0
 * keeps the host's step. GLM-5.3-Flash UD-IQ2_XXS on a GB10, every expert on the card: see g53u_report. */
#define G53U_ENT 32   /* the words of a cut_dev_table entry (cu_xb.cu's) */
static int g53u_dm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE"); on = !(e && *e == '0'); }
    return on;
}
/* layer i's formats as cc_moe takes them, every expert of the layer on the card in one form; 0 the host's step */
static int g53u_dm_layer(G53U *ch, const GModel *m, int i, const uint32_t *ent) {
    const Cfg *c = &m->c; const int E = c->n_experts;
    const uint32_t fg = ent[14], gs = ent[15], fd = ent[16], gd = ent[17];
    for (int e = 0; e < E; e++) {
        const uint32_t *w = ent + (size_t)e * G53U_ENT;
        CcExpert x; memcpy(&x, w, sizeof x);
        if (w[18] != 1u || w[14] != fg || w[15] != gs || w[16] != fd || w[17] != gd || !x.g || x.host) return 0;
    }
    int ok;
    if (fg >= 100) ok = fd >= 100 && cc_moe_block_type((int)fg - 100) && cc_moe_block_type((int)fd - 100);
    else ok = (fg == 1 || fg == 2 || (fg == 4 && gs >= 16 && gs % 16 == 0)) && fd == fg && gd == gs;
    if (!ok || c->hidden % 32 || c->moe_inter % 32 || c->hidden > CC_MOE_DIM_MAX || c->moe_inter > CC_MOE_DIM_MAX) return 0;
    ch->dm_fmt[i] = (int)fg; ch->dm_gs[i] = fg == 4 ? (int)gs : 0; ch->dm_fmtd[i] = fg >= 100 ? (int)fd : 0;
    return 1;
}
/* the tier's table read again when its residents moved (cut_epoch), between frames; 0 = no layer in the frame */
static int g53u_dm_table(G53U *ch, const GModel *m) {
    const Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts;
    if (ch->dm_read && ch->dm_epoch == cut_epoch()) {
        for (int i = 0; i < L; i++) if (ch->dm_on[i]) return 1;
        return 0;
    }
    int any = 0;
    for (int i = 0; i < L; i++) {
        ch->dm_on[i] = 0;
        if (ch->peer) ch->p_any[i] = 0;
        if (i < c->first_dense || !ch->rt[i] || (m->layer[i].rbias && !ch->o_rb[i])) continue;
        const int nres = cut_dev_table(i, ch->dm_ent);
        if (nres < 0) { ch->dm_state = -1; return 0; }
        if (ch->peer) {   /* the second card's residents beside them: a layer in the frame with each expert on one card, a GGUF's */
            const int n1 = cut_dev_table_on(i, 1, ch->p_ent);
            if (n1 < 0) { ch->dm_state = -1; return 0; }
            for (int e = 0; e < E; e++) {
                const uint32_t *a = ch->dm_ent + (size_t)e * G53U_ENT, *b = ch->p_ent + (size_t)e * G53U_ENT;
                memcpy(ch->p_mix + (size_t)e * G53U_ENT, a[18] == 1u ? a : b, G53U_ENT * sizeof(uint32_t));
                memcpy(&ch->p_tabh[(size_t)i * E + e], b, sizeof(CcExpert));
                memcpy(&ch->p_tabsh[(size_t)i * E + e], a[18] == 1u ? a : b, sizeof(CcExpert));
            }
            ch->dm_on[i] = nres + n1 == E && g53u_dm_layer(ch, m, i, ch->p_mix) && (n1 == 0 || ch->dm_fmt[i] >= 100);
            ch->p_any[i] = (uint8_t)(ch->dm_on[i] && n1 > 0);
        } else
        ch->dm_on[i] = nres == E && g53u_dm_layer(ch, m, i, ch->dm_ent);
        any |= ch->dm_on[i];
        for (int e = 0; e < E; e++) memcpy(&ch->dm_tabh[(size_t)i * E + e], ch->dm_ent + (size_t)e * G53U_ENT, sizeof(CcExpert));
    }
    const size_t nt = (size_t)(L + 1) * E;
    if (!cc_begin() || !cc_write(ch->dm_tab, 0, ch->dm_tabh, nt * sizeof(CcExpert)) ||
        (ch->peer && (!cc_write(ch->p_tabs, 0, ch->p_tabsh, nt * sizeof(CcExpert)) || !cc_write(ch->ptabc, 0, ch->p_tabh, nt * sizeof(CcExpert)))) ||
        !cc_submit(1)) {
        ch->dm_state = -1; return 0;
    }
    if (ch->peer) {   /* the second card's own table */
        cc_device(ch->pdev);
        const int ok = cc_begin() && cc_write(ch->ptab, 0, ch->p_tabh, nt * sizeof(CcExpert)) && cc_submit(1);
        cc_device(ch->cdev);
        if (!ok) { ch->dm_state = -1; return 0; }
    }
    ch->dm_epoch = cut_epoch(); ch->dm_read = 1; ch->dm_reads++;
    if (ch->dm_reads == 1) {
        int nl = 0, moe = 0;
        for (int i = 0; i < L; i++) { nl += ch->dm_on[i]; moe += i >= c->first_dense; }
        fprintf(stderr, "[CUDA] glm53 chain: the routed experts of %d of %d MoE layers in a decode step's frame "
                        "(the tier holds them all on the card; COLI_CUDA_CHAIN_MOE=0: the host's step)\n", nl, moe);
    }
    return any;
}
/* More than one card in the tier (COLI_VK_DEV2): the chain on its card and the experts the tier holds on the second
 * computed there in the frame (g53u_peer_moe). Before, the chain kept every routed expert out of the frame with a
 * second card, and the host ran the step. COLI_CUDA_CHAIN_PEER=0: that path. */
static int g53u_peer_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PEER"); on = !(e && *e == '0'); }
    return on;
}
/* the second card's chain context and the copies between the cards, then the buffers for R rows; 0 (said): the
 * routed experts out of the frame, as before */
static int g53u_peer_setup(G53U *ch, const GModel *m, int R) {
    const Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts, K = c->topk, D = c->hidden, I = c->moe_inter;
    const size_t nt = (size_t)(L + 1) * E, F = sizeof(float), tb = nt * sizeof(CcExpert);
    const int dev = g_cud.dev, pdev = cut_dev_cuda(1);
    const char *why = NULL;
    if (!g53u_peer_wanted()) why = "COLI_CUDA_CHAIN_PEER=0";
    else if (cut_devices() != 2 || pdev < 0 || pdev == dev) why = "the tier's second card is not another CUDA device";
    else if (!cc_peer_copy_ready()) why = "the backend has no copies from card to card";
    else {
        const int up = cc_init(pdev);
        cc_device(dev);
        if (!up) why = "no chain context on the second card";
        else if (!cc_peer_copy_ok(pdev)) why = "no copies between the cards";
    }
    if (!why) {
        ch->p_ent = (uint32_t *)malloc((size_t)E * G53U_ENT * sizeof(uint32_t)); ch->p_mix = (uint32_t *)malloc((size_t)E * G53U_ENT * sizeof(uint32_t));
        ch->p_tabh = (CcExpert *)calloc(nt, sizeof(CcExpert)); ch->p_tabsh = (CcExpert *)calloc(nt, sizeof(CcExpert));
        ch->p_any = (uint8_t *)calloc((size_t)L + 1, 1);
        int ok = ch->p_ent && ch->p_mix && ch->p_tabh && ch->p_tabsh && ch->p_any &&
                 (ch->p_tabs = cc_buf(tb, CC_DEV)) && (ch->ptabc = cc_buf(tb, CC_DEV)) &&
                 (ch->prem = cc_buf((size_t)R * K * D * F, CC_DEV)) && (ch->pfl0 = cc_buf(64, CC_DEV)) &&
                 (ch->pidc = cc_buf((size_t)R * K * 4, CC_DEV));
        cc_device(pdev);
        ok = ok && (ch->ptab = cc_buf(tb, CC_DEV)) && (ch->pxb = cc_buf((size_t)R * D * F, CC_DEV)) &&
             (ch->pids = cc_buf((size_t)R * K * 4, CC_DEV)) && (ch->phid = cc_buf(cc_moe_hid_floats(R, K, D, I, E) * F, CC_DEV)) &&
             (ch->pfl1 = cc_buf(64, CC_DEV));
        cc_device(dev);
        if (!ok) {
            why = "no memory for the buffers";
            CcBuf **b[] = {&ch->ptab, &ch->ptabc, &ch->p_tabs, &ch->pxb, &ch->pids, &ch->phid, &ch->prem, &ch->pfl0, &ch->pfl1, &ch->pidc};
            for (size_t k = 0; k < sizeof b / sizeof b[0]; k++) { cc_free(*b[k]); *b[k] = NULL; }
        }
    }
    if (why) {
        fprintf(stderr, "[CUDA] glm53 chain: two cards: the routed experts out of the frame (%s)\n", why);
        return 0;
    }
    ch->peer = 1; ch->cdev = dev; ch->pdev = pdev;
    fprintf(stderr, "[CUDA] glm53 chain: two cards: the experts on CUDA device %d in the frame there (their rows and routes copied "
                    "there, their rows of down's output copied back and summed on device %d in rank order; COLI_CUDA_CHAIN_PEER=0: "
                    "out of the frame)\n", pdev, dev);
    return 1;
}
/* layer i's experts with the second card's (peer, p_any[i]): its slots copied there and run beside this card's, their
 * rows of down's output copied back into hid at their places (cc_moe_merge), then the sum over both with p_tabs */
static int g53u_peer_moe(G53U *ch, const CcMoe *mp) {
    const int n = mp->S, K = mp->K, D = mp->D, I = mp->I;
    CcPeerSeg to[2] = {{ch->pxb, 0, ch->nrm, 0, (size_t)n * D}, {ch->pids, 0, ch->pidc, 0, (size_t)n * K}};
    CcPeerSeg back = {ch->prem, 0, ch->phid, (size_t)n * K * I, (size_t)n * K * D};
    CcMoe m1 = *mp, m0 = *mp, m2 = *mp, mi = *mp;   /* mi: the ids from pidc (the merge) */
    m1.x_off = 0; m1.i_off = 0; m1.parts = 1;
    m0.parts = 1; m2.parts = 2; mi.i_off = 0;
    int ok = cc_copy(ch->pidc, 0, ch->dm_ids, (size_t)mp->i_off, (size_t)n * K) && cc_peer_copy(to, 2, ch->pfl1, 0, 0);
    cc_device(ch->pdev);
    ok = ok && cc_peer_after(ch->pfl1, 0, 0) && cc_moe(ch->ptab, ch->pxb, ch->pids, NULL, ch->phid, NULL, NULL, &m1) &&
         cc_peer_copy(&back, 1, ch->pfl0, 0, 0);
    cc_device(ch->cdev);
    ok = ok && cc_moe(ch->dm_tab, ch->nrm, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &m0) && cc_peer_after(ch->pfl0, 0, 0);
    if (!ok) return 0;
    ch->p_steps++;
    return cc_moe_merge(ch->ptabc, ch->pidc, ch->prem, ch->dm_hid, &mi) &&
           cc_moe(ch->p_tabs, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &m2);
}
/* the step's buffers and table, 1 when a layer of it may run its experts in the frame: a decode step's rows (up to
 * CC_MOE_FRAME_ROWS), not with ROUTE_TRACE (the host writes it as it routes) or expert workers */
static int g53u_dmoe(G53U *ch, const GModel *m, int rows) {
    const Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts, K = c->topk;
    if (ch->dm_state < 0 || rows > CC_MOE_FRAME_ROWS || rt_fp || g_glm53_cluster_n) return 0;
    if (ch->dm_state == 0) {
        ch->dm_state = -1;
        if (!g53u_dm_wanted() || !g_xt_cuda || !cc_moe_ready() || !cut_ready() || (cut_devices() > 1 && !g53u_peer_wanted()) ||
            !g53u_gate_on() ||
            (c->swiglu_limit > 0.f && !(cc_ink2_caps() & CC_MOE_CLAMP)) ||
            E < 1 || E > CC_ROUTE_EMAX || K < 1 || K > CC_ROUTE_KMAX) return 0;
        const size_t nt = (size_t)(L + 1) * E, R = CC_MOE_FRAME_ROWS;   /* layer L: the MTP head's experts (g53u_mtp_setup) */
        ch->dm_on = (unsigned char *)calloc((size_t)L + 1, 1); ch->dm_fmt = (int *)calloc((size_t)L + 1, sizeof(int));
        ch->dm_gs = (int *)calloc((size_t)L + 1, sizeof(int)); ch->dm_fmtd = (int *)calloc((size_t)L + 1, sizeof(int));
        ch->dm_ent = (uint32_t *)malloc((size_t)E * G53U_ENT * sizeof(uint32_t));
        ch->dm_tabh = (CcExpert *)calloc(nt, sizeof(CcExpert));
        if (!ch->dm_on || !ch->dm_fmt || !ch->dm_gs || !ch->dm_fmtd || !ch->dm_ent || !ch->dm_tabh) return 0;
        if (!(ch->dm_tab = cc_buf(nt * sizeof(CcExpert), CC_DEV)) ||
            !(ch->dm_ids = cc_buf((size_t)(L + 1) * R * K * sizeof(int), CC_DOWN)) ||
            !(ch->dm_w = cc_buf((size_t)(L + 1) * R * K * sizeof(float), CC_DOWN)) ||
            !(ch->dm_hid = cc_buf(cc_moe_hid_floats((int)R, K, c->hidden, c->moe_inter, E) * sizeof(float), CC_DEV)) ||
            !(ch->dm_y = cc_buf(R * c->hidden * sizeof(float), CC_DEV))) {
            fprintf(stderr, "[CUDA] glm53 chain: no device memory for the routed experts' table and buffers; the host's step\n");
            return 0;
        }
        ch->dm_rows = (int)R;
        if (cut_devices() > 1 && !g53u_peer_setup(ch, m, (int)R)) return 0;
        ch->dm_state = 1;
    }
    return g53u_dm_table(ch, m);
}
/* layer i's routes and experts in the frame: the router's logits, the picks, the shared expert and the routed ones,
 * the branch and its mix */
static int g53u_dm_ffn(G53U *ch, const GModel *m, const GLayer *l, int i, int n, int mix) {
    const Cfg *c = &m->c; const int D = c->hidden, E = c->n_experts, K = c->topk, ko = i * ch->dm_rows * K;
    CcRoute rp = {n, E, K, 1, 0, E, (int)ch->o_rb[i], l->rbias != NULL, ko, K, ko, K, 1, 1, 1, 1.f, c->routed_scale, 1e-20f};
    CcMoe mp; memset(&mp, 0, sizeof mp);
    mp.S = n; mp.K = K; mp.D = D; mp.I = c->moe_inter; mp.fmt = ch->dm_fmt[i]; mp.gs = ch->dm_gs[i];
    mp.act = c->swiglu_limit > 0.f ? 2 : 0; mp.act_a = c->swiglu_limit; mp.parts = 3;
    mp.t_off = i * E; mp.x_row = D; mp.i_off = ko; mp.i_row = K; mp.w_off = ko; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
    mp.E = E; mp.fmt_d = ch->dm_fmtd[i];
    CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(ch->rt[i], ch->nrm, 0, ch->gsc, 0, n) && cc_route(ch->gsc, ch->prm, ch->dm_ids, ch->dm_w, &rp) &&
           (ch->peer && ch->p_any[i] ? g53u_peer_moe(ch, &mp) : cc_moe(ch->dm_tab, ch->nrm, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp)) &&
           g53u_mlp(ch, m, &l->rg, &l->ru, &l->rd, ch->ds, n) &&
           cc_ew(ch->br, ch->ds, ch->dm_y, NULL, NULL, &add) && (!mix || g53u_post(ch, m, n));
}
/* ---- the MTP head on the card (glm53.c's g53_mtp_run, one frame) ------------------------------------------------ */
/* Its block is layer L of the chain's arrays: the MLA mirror (the draft window's rows from 0), its parameters in the
 * arena, k_b and v_b as floats, the router; its routed experts uploaded as the file has them (GLM-5.3-Flash UD-IQ2_XXS:
 * Q2_K gate and up, Q3_K down, 2.6 GB), their table entries at layer L for cc_moe; the head's matrix the main one.
 * On a GB10 a draft went from about 60 ms (the CPU's experts and attention) to a few. 1 on, 0 the CPU's head
 * (GLM53_MTP_CUDA=0 too). */
static int g53u_mtp_setup(G53U *ch, GModel *m) {
    if (ch->mtp) return ch->mtp > 0;
    ch->mtp = -1;
    const Cfg *c = &m->c; const int L = c->n_layers, D = c->hidden, E = c->n_experts, I = c->moe_inter;
    const char *env = getenv("GLM53_MTP_CUDA");
    if ((env && *env == '0') || !m->mtp.on || !ch->o_men) return 0;
    if (ch->dm_state == 0) g53u_dmoe(ch, m, 1);   /* the frame's MoE first: the head's experts are its table's */
    if (ch->dm_state <= 0 || ch->cap < 1) {
        fprintf(stderr, "[CUDA] glm53 chain: the MTP head stays on the CPU (no routed experts in the chain's frame)\n");
        return 0;
    }
    GLayer *l = &m->mtp.l;
    const char *why = NULL;
    Mat *w[] = {&m->mtp.eh, &l->qa, &l->qb, &l->kva, &l->o, &l->iwq, &l->iwk, &l->iwp, &l->rg, &l->ru, &l->rd, &m->head, &l->ikpg};
    for (size_t k = 0; k < sizeof w / sizeof *w && !why; k++)
        if ((k + 1 < sizeof w / sizeof *w || c->index_kpool > 1) && !g53u_tensor(w[k])) why = "a matrix the device refused";
    const Mat *hm[2] = {&l->kvb_kt, &l->kvb_v};
    CcBuf **hb[2] = {&ch->kbt[L], &ch->kbv[L]};
    for (int k = 0; k < 2 && !why; k++) {
        float *fl = g53u_floats(hm[k]);
        const size_t bytes = (size_t)hm[k]->rows * hm[k]->columns * sizeof(float);
        if (!fl) { why = "memory"; break; }
        if (!(*hb[k] = cc_buf(bytes, CC_DEV)) || !(cc_begin() && cc_write(*hb[k], 0, fl, bytes) && cc_submit(1)))
            why = "k_b and v_b's floats the device refused";
        free(fl);
    }
    if (!why && !coli_cuda_tensor_upload(&ch->rt[L], l->router, NULL, 0, D, E, g_cud.dev)) why = "the router";
    if (!why && !(ch->mtt = (ColiCudaTensor **)calloc((size_t)3 * E, sizeof *ch->mtt))) why = "memory";
    int ty[3] = {-1, -1, -1};
    size_t cap = 0, bytes = 0; uint8_t *buf = NULL;
    for (int x = 0; x < E && !why; x++) {
        static const char *nm[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int k = 0; k < 3 && !why; k++) {
            char name[512];
            snprintf(name, sizeof name, "%slayers.%d.mlp.experts.%d.%s.weight", m->prefix, L, x, nm[k]);
            st_tensor *t = st_find(&m->S, name);
            if (!t || !st_is_ggml(t->dtype)) { why = "experts that are not a GGUF's blocks"; break; }
            const int tt = st_ggml_type(t->dtype);
            if (ty[k] < 0) ty[k] = tt;
            if (ty[k] != tt || !cc_moe_block_type(tt)) { why = "experts in a form the chain's MoE does not take"; break; }
            if ((size_t)t->nbytes > cap) {
                free(buf); cap = (size_t)t->nbytes;
                if (!(buf = (uint8_t *)malloc(cap))) { why = "memory"; break; }
            }
            st_pread_full(t->fd, buf, t->nbytes, t->off, name);
            if (!coli_cuda_tensor_upload(&ch->mtt[3 * x + k], buf, NULL, 100 + tt, k == 2 ? I : D, k == 2 ? D : I, g_cud.dev))
                { why = "device memory for its experts"; break; }
            bytes += (size_t)t->nbytes;
        }
        CcExpert ex; memset(&ex, 0, sizeof ex);
        const float *sc; int gs;
        if (!why && !(coli_cuda_tensor_dev(ch->mtt[3 * x], &ex.g, &sc, &gs) && coli_cuda_tensor_dev(ch->mtt[3 * x + 1], &ex.u, &sc, &gs) &&
                      coli_cuda_tensor_dev(ch->mtt[3 * x + 2], &ex.d, &sc, &gs))) why = "an expert's device copy";
        if (!why) ch->dm_tabh[(size_t)L * E + x] = ex;
    }
    free(buf);
    if (!why && ty[0] != ty[1]) why = "gate and up in two forms";
    if (!why) {
        ch->dm_fmt[L] = 100 + ty[0]; ch->dm_fmtd[L] = 100 + ty[2]; ch->dm_gs[L] = 0;
        const size_t at = (size_t)L * E * sizeof(CcExpert);
        if (!(cc_begin() && cc_write(ch->dm_tab, at / 4, ch->dm_tabh + (size_t)L * E, (size_t)E * sizeof(CcExpert)) && cc_submit(1)))
            why = "its experts' table";
    }
    const int ID = c->index_hd, pool = c->index_kpool;
    if (!why && !((ch->lat[L] = cc_buf((size_t)ch->cap * c->kv_lora * (ch->lat16 ? 2 : sizeof(float)), CC_DEV)) &&
                  (ch->ik[L] = cc_buf((size_t)ch->cap * ID * sizeof(float), CC_DEV)) &&
                  (ch->ig[L] = cc_buf((size_t)ch->cap * ID * sizeof(float), CC_DEV)) &&
                  (ch->pk[L] = cc_buf((size_t)(ch->cap / pool + 1) * ID * sizeof(float), CC_DEV))))
        why = "device memory for its mirror";
    if (!why && !(g53u_res(&ch->me, 4 * (size_t)D, CC_DEV) && g53u_res(&ch->mh, 4 * (size_t)D, CC_DEV) &&
                  g53u_res(&ch->mcat, 8 * (size_t)D, CC_DEV) && g53u_res(&ch->mx, 4 * (size_t)D, CC_DEV) &&
                  g53u_res(&ch->mlog, (size_t)c->vocab, CC_DOWN)))
        why = "device memory for its rows";
    if (why) {
        fprintf(stderr, "[CUDA] glm53 chain: the MTP head stays on the CPU: %s\n", why);
        if (ch->mtt) for (int k = 0; k < 3 * E; k++) if (ch->mtt[k]) coli_cuda_tensor_free(ch->mtt[k]);
        free(ch->mtt); ch->mtt = NULL;
        CcBuf **fb[] = {&ch->kbt[L], &ch->kbv[L], &ch->lat[L], &ch->ik[L], &ch->ig[L], &ch->pk[L]};
        for (size_t k = 0; k < sizeof fb / sizeof *fb; k++) { cc_free(*fb[k]); *fb[k] = NULL; }
        return 0;
    }
    ch->mtp = 1; ch->mtp_rows = 0; ch->pool_valid[L] = 0;
    fprintf(stderr, "[CUDA] glm53 chain: the MTP head on the card, its %d experts %.2f GiB (GLM53_MTP_CUDA=0: the CPU's)\n",
            E, bytes / 1073741824.0);
    return 1;
}
/* the pairs (h, tok) at the draft window's rows pb.. through the head; its draft (the last row's argmax), its probability
 * under the head in *prob; -1 the CPU's head from now on, -2 rows the window lacks (a regrown mirror): the caller starts
 * the window again. h NULL: one row after the last draft, its hidden that draft's block output (the head run again on
 * its own draft, a second draft) */
static int g53u_mtp_draft(GModel *m, const GSession *s, const float *h, const int *tok, int rows, int pb, float *prob) {
    G53U *ch = g_g53u;
    if (!ch || !ch->ok || ch->failed || ch->owner != s || ch->where != G53U_DEV || rows < 1 || rows > 4 || !g53u_mtp_setup(ch, m))
        return -1;
    if (pb > ch->mtp_rows || (!h && (rows != 1 || ch->mtp_last < 1))) return -2;
    const Cfg *c = &m->c; const int L = c->n_layers, D = c->hidden, pool = c->index_kpool, V = c->vocab;
    if (pb + rows > ch->cap) return -2;
    if (ch->pool_valid[L] > pb / pool) ch->pool_valid[L] = pb / pool;   /* the rows from pb change */
    const double t0 = now_s();
    const GLayer *l = &m->mtp.l;
    CcNorm ne = {rows, D, 1, 0, D, D, m->mtp.swap ? D : 0, 2 * D, D, (int)ch->o_men, 0, 0, c->eps, 1.f};
    CcNorm nh = {rows, D, 1, 0, D, D, m->mtp.swap ? 0 : D, 2 * D, D, (int)ch->o_mhn, 0, 0, c->eps, 1.f};
    CcNorm ni = {rows, D, 1, 0, D, D, 0, D, D, (int)ch->o_in[L], 0, 0, c->eps, 1.f};
    CcNorm np = {rows, D, 1, 0, D, D, 0, D, D, (int)ch->o_post[L], 0, 0, c->eps, 1.f};
    CcNorm nf = {1, D, 1, (rows - 1) * D, D, D, 0, D, D, (int)ch->o_mno, 0, 0, c->eps, 1.f};
    CcEw add = {CC_EW_ADD, rows * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    int ok = cc_begin();
    for (int r = 0; r < rows && ok; r++) ok = cc_write(ch->me, (size_t)r * D, m->embed + (size_t)tok[r] * D, (size_t)D * sizeof(float));
    ok = ok && (h ? cc_write(ch->mh, 0, h, (size_t)rows * D * sizeof(float)) : cc_copy(ch->mh, 0, ch->mx, (size_t)(ch->mtp_last - 1) * D, (size_t)D)) &&
         cc_norm(ch->me, ch->prm, ch->mcat, &ne) && cc_norm(ch->mh, ch->prm, ch->mcat, &nh) &&
         cc_matmul(g53u_tensor(&m->mtp.eh), ch->mcat, 0, ch->mx, 0, rows) &&
         cc_norm(ch->mx, ch->prm, ch->nrm, &ni) && g53u_mla(ch, m, l, L, rows, pb) &&
         cc_ew(ch->mx, ch->mx, ch->br, NULL, NULL, &add) &&
         cc_norm(ch->mx, ch->prm, ch->nrm, &np) && g53u_dm_ffn(ch, m, l, L, rows, 0) &&
         cc_ew(ch->mx, ch->mx, ch->br, NULL, NULL, &add) &&
         cc_norm(ch->mx, ch->prm, ch->nrm, &nf) &&
         cc_matmul(g53u_tensor(&m->head), ch->nrm, 0, ch->mlog, 0, 1) && cc_submit(1);
    if (!ok) {
        cc_finish();
        fprintf(stderr, "[CUDA] glm53 chain: the MTP head's frame failed; the CPU's head from here on\n");
        ch->mtp = -1;
        return -1;
    }
    ch->mtp_rows = pb + rows; ch->mtp_last = rows;
    const float *lo = (const float *)cc_ptr(ch->mlog);
    int best = 0;
    for (int i = 1; i < V; i++) if (lo[i] > lo[best]) best = i;
    if (prob) {   /* the draft's probability under the head: scores 20 below the best add under 2e-9 */
        double z = 0;
        for (int i = 0; i < V; i++) { const float d = lo[i] - lo[best]; if (d > -20.f) z += exp((double)d); }
        *prob = z > 0 ? (float)(1.0 / z) : 0.f;
    }
    ch->mtp_ms += (now_s() - t0) * 1e3; ch->mtp_drafts++;
    return best;
}
/* after the frame: the routes of the layers that ran in it, for the books (ffn_layer_ex's rt_route and usage, the
 * tier's heat, the hits) */
static void g53u_dm_books(G53U *ch, GModel *m, int n) {
    const Cfg *c = &m->c; const int L = c->n_layers, K = c->topk;
    int any = 0;
    for (int i = 0; i < L; i++) {
        if (!ch->dm_on[i]) continue;
        const int *ids = (const int *)cc_ptr(ch->dm_ids) + (size_t)i * ch->dm_rows * K;
        const float *w = (const float *)cc_ptr(ch->dm_w) + (size_t)i * ch->dm_rows * K;
        for (int t = 0; t < n; t++) rt_route(i, t, ids + (size_t)t * K, w + (size_t)t * K, K);
        for (int j = 0; j < n * K; j++) if (ids[j] >= 0) ehit_mark(m, i, ids[j]);
        cut_dev_count(i, n, K, ids);
        m->hits += (long)n * K;
        ch->dm_layers++; any = 1;
    }
    if (any) { rt_trace_end(); ch->dm_steps++; }
}

/* ---- the forward ------------------------------------------------------------------------- */
/* g53u_forward_seg's rows layer by layer (COLI_CUDA_G53_SEG): segments of whole chunks of `rows`, each through
 * every layer before the next. A layer's attention runs a chunk at a time, as chunk by chunk (each chunk's
 * frame after the one before, the same kernels on the same rows), its streams, mixes and shared expert kept on
 * the device in lw_xs, lw_hp and lw_ds; a MoE layer's routed experts run once on the host for the segment's
 * rows (ffn_layer_ex over all of them, the same sums a row), then each chunk's branch sum and mix. outs gets
 * the streams after the last layer. L; 0 with *lost (a frame failed); -1 stopped between layers; -2 the
 * segment's memory refused (chunk by chunk instead, nothing run). */
static XtPf g_g53_xtpf;   /* the tier's prefetch of a layer beside its attention (xtier_pf.h) */
static int g53u_forward_lm(GModel *m, GSession *s, G53U *ch, const float *streams, float *outs, int n, int start, int rows, int *lost) {
    const double lm_t0 = now_s(), lm_a0 = m->t_attn, lm_f0 = m->t_ffn, lm_d0 = m->t_disk;   /* G53_PHASES: the prompt's parts */
    const double lm_xi = m->t_xissue, lm_xc = m->t_xcpu, lm_xj = m->t_xjoin, lm_xs = m->t_xsum;
    double ph_pf = 0, ph_mla = 0, ph_kda = 0, ph_dense = 0, ph_pull = 0;   /* G53_PHASES: the attention's parts */
    const Cfg *c = &m->c; const int D = c->hidden, H = c->hc_mult, HD = H * D, hr = 2 * H + H * H, L = c->n_layers, E = c->n_experts;
    int per = g53u_seg_rows(rows);
    if (per > (n + rows - 1) / rows * rows) per = (n + rows - 1) / rows * rows;
    for (int got = 0; !got;) {   /* the segment's rows on the device; refused, segments half as long */
        got = g53u_res(&ch->lw_xs, (size_t)per * HD, CC_DEV) && g53u_res(&ch->lw_hp, (size_t)per * hr, CC_DEV) &&
              g53u_res(&ch->lw_ds, (size_t)per * D, CC_DEV);
        if (got) break;
        cc_free(ch->lw_xs); cc_free(ch->lw_hp); cc_free(ch->lw_ds); ch->lw_xs = ch->lw_hp = ch->lw_ds = NULL;
        if (per <= 2 * rows) return -2;
        per = (per / 2 + rows - 1) / rows * rows;
    }
    if (ch->lw_cap < (size_t)per) {
        float *a = (float *)realloc(ch->lw_in, (size_t)per * D * sizeof(float));
        if (a) ch->lw_in = a;
        float *b = a ? (float *)realloc(ch->lw_out, (size_t)per * D * sizeof(float)) : NULL;
        if (b) ch->lw_out = b;
        float *g = b ? (float *)realloc(ch->lw_sc, (size_t)per * E * sizeof(float)) : NULL;
        if (g) ch->lw_sc = g;
        if (!a || !b || !g) return -2;
        ch->lw_cap = (size_t)per;
    }
    static int said;
    if (!said++) fprintf(stderr, "[CUDA] glm53 chain: a prompt of %d rows layer by layer in segments of %d, chunks of %d "
                                 "(COLI_CUDA_G53_SEG, COLI_CUDA_G53_ROWS)\n", n, per < n ? per : n, rows);
    const CcEw add = {CC_EW_ADD, 0, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    for (int s0 = 0; s0 < n; s0 += per) {
        const int se = s0 + per < n ? s0 + per : n, sn = se - s0;
        if (!cc_begin() || !g53u_push(ch, m, s, start + s0)) goto lost;
        for (int c0 = s0; c0 < se; c0 += rows) {   /* the segment's streams, a chunk at a time */
            const int nr = se - c0 < rows ? se - c0 : rows;
            if (!cc_write(ch->lw_xs, (size_t)(c0 - s0) * HD, streams + (size_t)c0 * HD, (size_t)nr * HD * sizeof(float))) goto lost;
        }
        if (!cc_submit(1)) goto lost;
        for (int i = 0; i < L; i++) {
            if (g_layer_halt && (i > 0 || s0 > 0) && g_layer_halt(g_layer_halt_arg)) {   /* between two layers, as run_layers */
                if (!cc_finish()) goto lost;
                g_halted_at_layer = i;
                g_halted_on_device = 1;
                return -1;
            }
            const GLayer *l = &m->layer[i];
            const int dense = i < c->first_dense;
            ColiCudaTensor *gt = !dense && ch->rt ? ch->rt[i] : NULL;
            const double ta = now_s();
            if (!dense) xtpf_post(&g_g53_xtpf, i, sn);   /* the tier loads what the layer will likely stream meanwhile */
            ph_pf += now_s() - ta;
            for (int c0 = s0; c0 < se; c0 += rows) {   /* the attention, a chunk a frame */
                const int nr = se - c0 < rows ? se - c0 : rows, pb = start + c0;
                const size_t lc = (size_t)(c0 - s0);
                const double tf = now_s();
                int ok = cc_begin() && cc_copy(ch->xs, 0, ch->lw_xs, lc * HD, (size_t)nr * HD) &&
                         g53u_pre(ch, m, ch->fna[i], ch->o_hca[i], ch->o_in[i], nr) &&
                         (c->is_full[i] ? g53u_mla(ch, m, l, i, nr, pb) : g53u_kda(ch, m, l, i, nr)) &&
                         g53u_post(ch, m, nr) && g53u_pre(ch, m, ch->fnf[i], ch->o_hcf[i], ch->o_post[i], nr);
                if (dense)
                    ok = ok && g53u_mlp(ch, m, &l->dg, &l->du, &l->dd, ch->br, nr) && g53u_post(ch, m, nr) &&
                         cc_copy(ch->lw_xs, lc * HD, ch->xs, 0, (size_t)nr * HD);
                else
                    ok = ok && cc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)nr * D) && (!gt || cc_matmul(gt, ch->nrm, 0, ch->gsc, 0, nr)) &&
                         g53u_mlp(ch, m, &l->rg, &l->ru, &l->rd, ch->ds, nr) &&
                         cc_copy(ch->lw_xs, lc * HD, ch->xs, 0, (size_t)nr * HD) && cc_copy(ch->lw_hp, lc * hr, ch->hp, 0, (size_t)nr * hr) &&
                         cc_copy(ch->lw_ds, lc * D, ch->ds, 0, (size_t)nr * D);
                if (!ok || !cc_submit(1)) goto lost;
                const double tp = now_s();
                if (dense) ph_dense += tp - tf; else if (c->is_full[i]) ph_mla += tp - tf; else ph_kda += tp - tf;
                g53u_pull(ch, m, s, i, i + 1, pb, nr);   /* kvd holds this chunk's rows of the layer until the next frame */
                if (c->is_full[i]) ch->kv_valid[i] = pb + nr;
                if (!dense) {
                    memcpy(ch->lw_in + lc * D, cc_ptr(ch->h2d), (size_t)nr * D * sizeof(float));
                    if (gt) memcpy(ch->lw_sc + lc * E, cc_ptr(ch->gsc), (size_t)nr * E * sizeof(float));
                }
                ch->where = G53U_DEV;
                ph_pull += now_s() - tp;
            }
            {
                const double tw = now_s();
                xtpf_wait(&g_g53_xtpf);   /* the prefetch done before the layer's routed experts */
                ph_pf += now_s() - tw;
            }
            m->t_attn += now_s() - ta;
            if (dense) continue;
            const double t1 = now_s();   /* the routed experts once for the segment's rows */
            g_g53_pre_scores = gt ? ch->lw_sc : NULL;
            ffn_layer_ex(m, l, i, ch->lw_in, sn, ch->lw_out, 0);
            g_g53_pre_scores = NULL;
            const double dt = now_s() - t1; ch->host_ms += dt * 1e3; m->t_ffn += dt;
            for (int c0 = s0; c0 < se; c0 += rows) {   /* each chunk's branch: shared + routed, mixed into its streams */
                const int nr = se - c0 < rows ? se - c0 : rows;
                const size_t lc = (size_t)(c0 - s0);
                CcEw a = add; a.n = nr * D;
                memcpy(cc_ptr(ch->routed), ch->lw_out + lc * D, (size_t)nr * D * sizeof(float));
                const int ok = cc_begin() && cc_copy(ch->xs, 0, ch->lw_xs, lc * HD, (size_t)nr * HD) &&
                               cc_copy(ch->hp, 0, ch->lw_hp, lc * hr, (size_t)nr * hr) && cc_copy(ch->ds, 0, ch->lw_ds, lc * D, (size_t)nr * D) &&
                               cc_ew(ch->br, ch->ds, ch->routed, NULL, NULL, &a) && g53u_post(ch, m, nr) &&
                               cc_copy(ch->lw_xs, lc * HD, ch->xs, 0, (size_t)nr * HD) && cc_submit(1);   /* routed is the next chunk's */
                if (!ok) goto lost;
            }
        }
        for (int c0 = s0; c0 < se; c0 += rows) {   /* the segment's streams after the last layer */
            const int nr = se - c0 < rows ? se - c0 : rows;
            if (!cc_begin() || !cc_copy(ch->xd, 0, ch->lw_xs, (size_t)(c0 - s0) * HD, (size_t)nr * HD) || !cc_submit(1)) goto lost;
            memcpy(outs + (size_t)c0 * HD, cc_ptr(ch->xd), (size_t)nr * HD * sizeof(float));
        }
    }
    if (g53p_on()) fprintf(stderr, "[glm53] prompt of %d rows layer by layer: %.2f s, attention %.2f s (the tier's prefetch %.2f s, MLA frames %.2f s, KDA frames %.2f s, dense layers' frames %.2f s, pulls %.2f s), routed experts %.2f s (disk waited %.2f s; issue %.2f, CPU share %.2f, join %.2f, sums %.2f), the rest %.2f s\n", n, now_s() - lm_t0, m->t_attn - lm_a0,
                           ph_pf, ph_mla, ph_kda, ph_dense, ph_pull, m->t_ffn - lm_f0, m->t_disk - lm_d0,
                           m->t_xissue - lm_xi, m->t_xcpu - lm_xc, m->t_xjoin - lm_xj, m->t_xsum - lm_xs,
                           (now_s() - lm_t0) - (m->t_attn - lm_a0) - (m->t_ffn - lm_f0));
    return L;
lost:
    xtpf_wait(&g_g53_xtpf);
    cc_finish();
    *lost = 1;
    return 0;
}
/* every layer for n rows of `streams` (the session's positions start..), the streams after the
 * last layer back into it: L; 0 = not taken (memory refused, the streams untouched), or *lost = 1
 * (a frame failed); -1 = g_layer_halt stopped it between two layers */
static int g53u_forward_seg(GModel *m, GSession *s, G53U *ch, float *streams, int n, int start, int *lost) {
    *lost = 0;
    const Cfg *c = &m->c; const int D = c->hidden, H = c->hc_mult, HD = H * D, L = c->n_layers;
    const int CH = g53u_rows_env(), rows = n < CH ? n : CH;
    if (!g53u_mirror(ch, m, start + n, s->cap) || !g53u_scratch(ch, m, rows, start + n)) {
        fprintf(stderr, "[CUDA] glm53 chain: device memory for %d rows at %d positions refused\n", rows, start + n);
        return 0;
    }
    float *outs = (float *)malloc((size_t)n * HD * sizeof(float));
    if (!outs) return 0;
    if (n > rows && g53u_seg_env()) {   /* layer by layer in segments; -2: their memory refused, chunk by chunk below */
        const int r = g53u_forward_lm(m, s, ch, streams, outs, n, start, rows, lost);
        if (r != -2) {
            if (r == L) { memcpy(streams, outs, (size_t)n * HD * sizeof(float)); ch->forwards++; }
            free(outs);
            return r;
        }
    }
    for (int c0 = 0; c0 < n; c0 += rows) {
        const int nr = n - c0 < rows ? n - c0 : rows, pb = start + c0;
        const int dmoe = g53u_dmoe(ch, m, nr);   /* the table read (and uploaded) before the frame begins */
        if (!cc_begin() || !g53u_push(ch, m, s, pb) || !cc_write(ch->xs, 0, streams + (size_t)c0 * HD, (size_t)nr * HD * sizeof(float)))
            goto lost;
        int ok = 1, pending = 0, pulled = 0;
        for (int i = 0; i < L && ok; i++) {
            if (g_layer_halt && (i > 0 || c0 > 0) && g_layer_halt(g_layer_halt_arg)) {   /* between two layers, as run_layers */
                if (!cc_finish()) goto lost;
                g_halted_at_layer = i;
                g_halted_on_device = 1;
                free(outs);
                return -1;
            }
            const GLayer *l = &m->layer[i];
            double tq = g53p_on() && nr == 1 ? now_s() : 0;   /* G53_PHASES: a decode row's parts */
            if (pending) {   /* the FFN branch of the layer before: shared + routed, written back */
                CcEw add = {CC_EW_ADD, nr * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                ok = cc_ew(ch->br, ch->ds, ch->routed, NULL, NULL, &add) && g53u_post(ch, m, nr);
                pending = 0;
            }
            const double ta = now_s();
            ok = ok && g53u_pre(ch, m, ch->fna[i], ch->o_hca[i], ch->o_in[i], nr) &&
                 (c->is_full[i] ? g53u_mla(ch, m, l, i, nr, pb) : g53u_kda(ch, m, l, i, nr)) &&
                 g53u_post(ch, m, nr) && g53u_pre(ch, m, ch->fnf[i], ch->o_hcf[i], ch->o_post[i], nr);
            if (!ok) break;
            if (i < c->first_dense) {
                ok = g53u_mlp(ch, m, &l->dg, &l->du, &l->dd, ch->br, nr) && g53u_post(ch, m, nr);
                m->t_attn += now_s() - ta;
                continue;
            }
            if (dmoe && ch->dm_on[i]) {   /* its routes and experts in the frame: no wait */
                ok = g53u_dm_ffn(ch, m, l, i, nr, 1);
                m->t_attn += now_s() - ta;
                continue;
            }
            /* A1; while it runs, the tier loads the experts this layer will likely stream (a big
             * prompt chunk only) */
            ColiCudaTensor *gt = ch->rt ? ch->rt[i] : NULL;
            ColiCudaTensor *gt2 = gt && nr == 1 && g53la_on() && i + 1 < L ? ch->rt[i + 1] : NULL;
            ok = cc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)nr * D) &&
                 (!gt || cc_matmul(gt, ch->nrm, 0, ch->gsc, 0, nr)) && (!gt2 || cc_matmul(gt2, ch->nrm, 0, ch->gsc2, 0, 1)) &&
                 cc_submit(0);
            if (ok) XT(stream_prefetch)(i, nr);
            ok = ok && cc_finish();
            m->t_attn += now_s() - ta;
            if (tq) G53P_MARK(G53P_FRAME, tq);
            if (!ok) break;
            g53u_pull(ch, m, s, pulled, i + 1, pb, nr); pulled = i + 1;
            /* A2: the shared expert, while the host computes the routed experts */
            ok = cc_begin() && g53u_mlp(ch, m, &l->rg, &l->ru, &l->rd, ch->ds, nr) && cc_submit(0);
            if (tq) G53P_MARK(G53P_TAIL, tq);
            const double t1 = now_s();
            g_g53_pre_scores = gt ? (const float *)cc_ptr(ch->gsc) : NULL;
            g_g53_next_scores = gt2 ? (const float *)cc_ptr(ch->gsc2) : NULL;
            ffn_layer_ex(m, l, i, (const float *)cc_ptr(ch->h2d), nr, ch->host_routed, 0);
            g_g53_pre_scores = g_g53_next_scores = NULL;
            if (tq) tq = now_s();
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)nr * D * sizeof(float));
            const double dt = now_s() - t1; ch->host_ms += dt * 1e3; m->t_ffn += dt;
            ok = ok && cc_begin();
            if (tq) G53P_MARK(G53P_TAIL, tq);
            pending = 1;
        }
        if (ok && pending) {
            CcEw add = {CC_EW_ADD, nr * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            ok = cc_ew(ch->br, ch->ds, ch->routed, NULL, NULL, &add) && g53u_post(ch, m, nr);
        }
        double te = g53p_on() && nr == 1 ? now_s() : 0;
        ok = ok && cc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD) && cc_submit(1);
        if (te) G53P_MARK(G53P_FRAME, te);
        if (!ok) goto lost;
        g53u_pull(ch, m, s, pulled, L, pb, nr);
        if (dmoe) g53u_dm_books(ch, m, nr);
        memcpy(outs + (size_t)c0 * HD, cc_ptr(ch->xd), (size_t)nr * HD * sizeof(float));
        for (int i = 0; i < L; i++) if (c->is_full[i]) ch->kv_valid[i] = pb + nr;
        ch->where = G53U_DEV;
    }
    memcpy(streams, outs, (size_t)n * HD * sizeof(float));
    free(outs);
    ch->forwards++;
    return L;
lost:
    free(outs);
    cc_finish();
    *lost = 1;
    return 0;
}
/* the chain's forward for n rows of `streams` (positions start..): L, 0 = not taken (the CPU runs
 * the layers, the streams as they came in), -1 = stopped between layers */
static int g53u_forward(GModel *m, GSession *s, float *streams, int n, int start) {
    if (!g53u_wanted(m) || !g53u_setup(m)) return 0;
    G53U *ch = g_g53u;
    if (!ch->ok || ch->failed) return 0;
    const Cfg *c = &m->c; const int L = c->n_layers, D = c->hidden, H = c->hc_mult, HD = H * D;
    if (ch->owner != s && g53u_places_want(ch) && g53u_place_enter(ch, m, s)) {
        /* its place: its state and rows on the card as it left them */
    } else if (ch->owner != s) {   /* another session takes the device */
        if (ch->owner) g53u_sync_host(m, ch->owner);
        ch->owner = s; ch->where = G53U_HOST;
        for (int i = 0; i < L; i++) ch->kv_valid[i] = ch->pool_valid[i] = 0;
    }
    const int dev = ch->where == G53U_DEV;
    if (!cc_ready()) { g53u_recover(m, s, start, dev); return 0; }
    /* the input rows, for a rebuild should the device go: from where the host's state is current */
    if (ch->where == G53U_HOST) g53u_rec_reset(ch, start);
    else if (ch->rec_ok && start != ch->rec_base + ch->rec_len) {
        if (start < ch->rec_base + ch->rec_len && start >= ch->rec_base) ch->rec_len = start - ch->rec_base;
        else ch->rec_ok = 0;
    }
    if (ch->rec_ok) {
        if (ch->rec_len + n > ch->rec_cap) {
            int nc = ch->rec_cap ? ch->rec_cap : 256; while (nc < ch->rec_len + n) nc *= 2;
            float *r = (float *)realloc(ch->rec, (size_t)nc * D * sizeof(float));
            if (!r) ch->rec_ok = 0; else { ch->rec = r; ch->rec_cap = nc; }
        }
        if (ch->rec_ok) {
            for (int t = 0; t < n; t++) memcpy(ch->rec + (size_t)(ch->rec_len + t) * D, streams + (size_t)t * HD, (size_t)D * sizeof(float));
            ch->rec_len += n;
        }
    }
    int lost = 0;
    ch->keep = s->keep == start + 1 && (n == 2 || n == 3) ? n : 0; ch->keep_done = 0;   /* an MTP verify's rows (g53_mtp_verify) */
    const int done = g53u_forward_seg(m, s, ch, streams, n, start, &lost);
    ch->keep_done = done == L ? ch->keep : 0; ch->keep = 0;   /* the verify's rows, 0 none */
    if (done < 0) { g53u_cpu_one(m, ch, start); return -1; }   /* the chunk is the caller's to throw away */
    if (!done) {
        if (lost) { g53u_recover(m, s, start, dev); return 0; }
        g53u_cpu_step(m, s, start);   /* memory refused: the CPU from here on, the state current first */
        g53u_decline("device memory refused");
        return 0;
    }
    return done;
}
/* a rejected MTP draft: the KDA state and windows as the verify's row r left them (the latent rows are by position, the
 * next forward writes the drafts' again); 0 = not this chain's verify (the CPU's copies, run_layers) */
static int g53u_rollback(const GModel *m, const GSession *s, int r) {
    G53U *ch = g_g53u;
    if (!ch || !ch->ok || ch->failed || ch->owner != s || ch->where != G53U_DEV || !ch->keep_done || r < 0 || r + 1 >= ch->keep_done)
        return 0;
    ch->keep_done = 0;
    const Cfg *c = &m->c;
    const size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
    int ok = cc_begin();
    for (int i = 0; i < c->n_layers && ok; i++)
        if (!c->is_full[i]) ok = cc_copy(ch->st[i], 0, ch->kst[r][i], 0, ns) && cc_copy(ch->win[i], 0, ch->kwin[r][i], 0, nw);
    ok = ok && cc_submit(1);
    /* a device lost here: the next forward finds it so and rebuilds the state from the recorded rows up to its start,
     * the draft's row past it */
    (void)ok;
    return 1;
}
/* a served prompt's chunk with the chain on: its rows */
static int g53u_prefill_rows(GModel *m) {   /* a segment's rows when the prompt goes layer by layer */
    if (!g53u_wanted(m) || g_g53u_off) return 0;
    const int r = g53u_rows_env(), sg = g53u_seg_rows(r);
    return sg > r ? sg : r;
}
static void g53u_report(void) {
    G53U *ch = g_g53u;
    if (!ch || !ch->forwards) return;
    fprintf(stderr, "[CUDA] glm53 chain: %llu forwards, %.1f ms of routed experts on the host, %llu steps with %llu layers' "
                    "routed experts in the frame\n", ch->forwards, ch->host_ms, ch->dm_steps, ch->dm_layers);
    if (ch->p_steps) fprintf(stderr, "[CUDA] glm53 chain: two cards: %llu layer steps with experts on both\n", ch->p_steps);
}
#endif
