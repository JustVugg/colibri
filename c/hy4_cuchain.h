/* hy4_cuchain.h -- Hy4-Flash's layers on the CUDA chain (cuda_chain.h), included once by hy4_flash.c in a
 * COLI_CUDA build before forward_rows, which hands it a step's rows first (hy4u_forward).
 *
 * Without it every matrix of a layer was a host round trip (coli_cuda_matmul: the rows up, the kernel, the
 * rows down, a wait), with the iHC mixes, the norms, the Engram gate and the indexer's pooling on the CPU
 * between them: about fifteen trips a layer, 40 of a decode token's 94 ms on an RTX PRO 4000. Here a
 * layer's dense work is one frame on the chain's stream, its streams staying on the device from layer to
 * layer, and the host takes part once a MoE layer:
 *   device, frame F(l): the FFN of the MoE layer before joins the streams (the routed sum the host sent,
 *     the up projection out of the routed latent, the shared expert, the sandwich norm, the iHC write
 *     back); an Engram layer's projection and gate (its table rows read on the host at the step's start);
 *     the attention's iHC mix and norm, the gated MLA (q's latent and norm, the latent KV row's norm and
 *     RoPE into the device's cache, the indexer's keys, its pooled groups and each row's choice, the
 *     absorbed attention with the sinks, the sigmoid gate, o, the post norm), the iHC write back; the
 *     FFN's mix and norm; then a dense layer's MLP, or a MoE layer's router logits, its route (sigmoid,
 *     bias for the pick, top-k, the norm and scale) and the latent rows. Waited for at a MoE layer.
 *   host: the routes into the routing history, the routed experts (hy4_routed: the CUDA tier's resident
 *     ones in one batch, the CPU's from the RAM cache), their sum up.
 *   device, frame A(l), not waited for: the shared expert, beside the host's experts.
 * The last frame joins the last layer's FFN and runs the head (the iHC head mix, the norm, lm_head).
 *
 * The step's positions are on the device (the step buffer, cuda_hy4c.cuh), so each frame of a decode
 * step is recorded once a layer and replayed as a CUDA graph (HY4_CC_GRAPH=0: the ops one by one), what
 * #3231's graph manager (hy4_cuda_chain.h) proposed with its fixed device step.
 *
 * State: the host's KV rows and index keys stay canonical (every step's new rows come back with its last
 * frame); the device's caches (the attention's KV mirror the engine already keeps, the index keys and
 * gates, the pooled keys, every slot's RoPE positions) are valid up to `valid`, which a rollback lowers
 * and a step after CPU steps catches up from the host. A failed frame leaves the host's state as the step
 * found it: the chain is off from there on and the CPU runs the step again.
 *
 * Not here: the DFly drafter's verify (it reads every row's hidden state and the target layers' choices
 * on the host: the chain is off with COLI_DFLASH). COLI_CUDA_CHAIN=0: never. */
#ifndef HY4_CUCHAIN_H
#define HY4_CUCHAIN_H
#include "cuda_chain.h"

#define HY4U_GRAPH_ROWS 8   /* a verify step of up to this many rows recorded too (COLI_HY4_GRAPH_ROWS=0: S 1 only) */
typedef struct {
    int hca_fn, hca_sc, hca_b, hcf_fn, hcf_sc, hcf_b;   /* the iHC mixes' matrices, scales, bases (prm offsets) */
    int an, apn, fn, fpn, qn, kn, ikn, ape, pn, rb;      /* the norms, the indexer's, the router's bias */
    int eb, eg, ehs, epg, lnorm;                         /* the Engram's bias, gate, hc scale, pre gamma, lookup norm */
    int sp;                                              /* a sparse layer's ordinal (dn_vg), -1 */
    CcBuf *vg, *pk;                                      /* a sparse layer's index keys | gates, pooled keys */
    void *graph;                                         /* its decode frame (S 1) */
    unsigned long long gkey;
    void *graph_n[HY4U_GRAPH_ROWS + 1];                  /* its frames of a drafter's verify, by rows (2..) */
    unsigned long long gkey_n[HY4U_GRAPH_ROWS + 1];
} Hy4ULayer;

/* The balance of a layer's misses between the CPU and the copies to the device: the CPU's time cpu0 + cpu_e n_c +
 * cpu_x n_p (n_c experts on the CPU, n_p copied; cpu_only with none on the CPU), the copies' dev0 + dev_e n_p, each a
 * least-squares fit that forgets slowly; the n_p that makes the slower side fastest, and every 64th layer with a miss
 * one expert moved off an all-one-side answer, so both fits keep seeing both sides. Hy4uBalance.on:
 * COLI_HY4_MISS_GPU_SPLIT is not "ratio" (the fixed share alone). */
typedef struct {
    int on;
    double cpu0, cpu_e, cpu_x, cpu_only, dev0, dev_e;
    int n_only;
    double ca[3][3], cb[3], da[2][2], db[2];   /* the two fits' normal equations */
    int n_cpu, n_dev, n_dev_copied;
    uint32_t explore;
    unsigned long long samples;
} Hy4uBalance;
static void hy4u_bal_avg(double *v, int *n, double x) {   /* the first 16 evenly, then 1/20 each */
    if (*n < 16) { (*n)++; *v += (x - *v) / *n; }
    else *v += 0.05 * (x - *v);
}
static void hy4u_bal_note(Hy4uBalance *m, int n_c, int n_p, double p, double gpu) {
    const double lam = 0.995;   /* about 200 layers' memory */
    if (n_c == 0) hy4u_bal_avg(&m->cpu_only, &m->n_only, p);
    else {
        const double x[3] = {1.0, (double)n_c, (double)n_p};
        for (int i = 0; i < 3; i++) {
            m->cb[i] = lam * m->cb[i] + x[i] * p;
            for (int j = 0; j < 3; j++) m->ca[i][j] = lam * m->ca[i][j] + x[i] * x[j];
        }
        m->n_cpu++;
    }
    const double y[2] = {1.0, (double)n_p};
    for (int i = 0; i < 2; i++) {
        m->db[i] = lam * m->db[i] + y[i] * gpu;
        for (int j = 0; j < 2; j++) m->da[i][j] = lam * m->da[i][j] + y[i] * y[j];
    }
    m->n_dev++;
    m->n_dev_copied += n_p > 0;
}
static void hy4u_bal_refit(Hy4uBalance *m) {
    if (m->n_cpu >= 8) {   /* Gauss-Jordan with partial pivoting; a ridge keeps a fit whose counts barely vary */
        double M[3][4];
        int ok = 1;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) M[i][j] = m->ca[i][j] + (i == j && i > 0 ? 1e-3 * m->ca[0][0] : 0.0);
            M[i][3] = m->cb[i];
        }
        for (int k = 0; k < 3 && ok; k++) {
            int piv = k;
            for (int i = k + 1; i < 3; i++) if (fabs(M[i][k]) > fabs(M[piv][k])) piv = i;
            if (fabs(M[piv][k]) < 1e-12) { ok = 0; break; }
            for (int j = 0; j < 4; j++) { const double t = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = t; }
            for (int i = 0; i < 3; i++) {
                if (i == k) continue;
                const double f = M[i][k] / M[k][k];
                for (int j = k; j < 4; j++) M[i][j] -= f * M[k][j];
            }
        }
        if (ok) {
            m->cpu0 = fmax(M[0][3] / M[0][0], 0.0);
            m->cpu_e = fmax(M[1][3] / M[1][1], 0.0);
            const double d = M[2][3] / M[2][2];   /* a copied expert slows the CPU at most as one of its own */
            m->cpu_x = d < 0.0 ? 0.0 : d > m->cpu_e ? m->cpu_e : d;
        }
    }
    if (m->n_dev >= 8 && m->n_dev_copied >= 4) {
        const double det = m->da[0][0] * m->da[1][1] - m->da[0][1] * m->da[1][0];
        if (fabs(det) > 1e-12) {
            m->dev0 = fmax((m->db[0] * m->da[1][1] - m->da[0][1] * m->db[1]) / det, 0.0);
            m->dev_e = fmax((m->da[0][0] * m->db[1] - m->da[1][0] * m->db[0]) / det, 0.0);
        }
    }
}
static int hy4u_bal_ready(const Hy4uBalance *m) { return m->on && m->n_cpu >= 8 && m->n_dev_copied >= 4; }
static int hy4u_bal_choose(Hy4uBalance *m, int nmiss, int fixed) {
    int k_best = fixed;
    if (hy4u_bal_ready(m)) {
        double best = 1e300;
        for (int k = 0; k <= nmiss; k++) {
            const double cpu = nmiss - k > 0 ? m->cpu0 + m->cpu_e * (nmiss - k) + m->cpu_x * k : m->cpu_only;
            const double gp = m->dev0 + m->dev_e * k, t = gp > cpu ? gp : cpu;
            if (t < best - 1e-6) { best = t; k_best = k; }
        }
    }
    if (m->on && nmiss >= 1 && ((++m->explore) & 63u) == 0) k_best = k_best == 0 ? 1 : k_best == nmiss ? nmiss - 1 : k_best;
    return k_best;
}
typedef struct {
    int ok, failed, rows, lcap, gmax, G, keep, nsp, neng;
    int q8;                     /* the attention over Q8_0 KV rows with Q8_0 wk_b and wv_b (cuda_hy4mla.cuh) */
    int valid, pooled;          /* device rows valid below valid; pooled groups below pooled */
    int head_fn, head_sc, head_b, onorm, fsp, fswa;
    Hy4ULayer *L;
    CcBuf *prm, *st, *rp;
    CcBuf *xs, *nrm, *pwa, *pwf, *qa, *q, *kva, *iq, *ik, *iv, *ig, *iw, *isc, *list, *att, *gate, *br, *ds;
    CcBuf *gs, *us, *hs, *lg, *ids, *wts, *lat, *ekv, *ascr, *lgt, *hcp;
    CcBuf *up_eng, *up_routed, *dn_route, *dn_lat, *dn_kv, *dn_vg, *dn_logits;
    CcBuf *eng_fl;      /* the step's Engram rows are in up_eng (hy4u_eng_now): the device waits for it at the first Engram layer */
    int eng_due;        /* the step's Engram rows still owed */
    CcBuf *dn_hid, *dn_sel;   /* a drafter's: the rows' final hidden states, the rows the target layers it reads chose */
    int dfw;            /* a drafter's rows (HY4_DFLY_W), 1 without one */
    int all_res;        /* every routed expert was on the card at the last step */
    int hr0;            /* the step's first row with a head (a drafter's from, else the last) */
    double eng_ms;      /* the host's Engram reads while the device ran */
    struct Hy4UDraft *dd;   /* a DFly2.1 drafter's rounds on the chain (hy4u_draft), NULL: the host's */
    int *hst;                   /* the step buffer's host copy */
    int graphs;                 /* HY4_CC_GRAPH: the decode frames as graphs */
    unsigned long long steps, captures, replays;
    double host_ms, wait_ms, step_ms, prep_ms, last_ms, a_ms;   /* a: recording the shared expert's frame and the host's copies */
    unsigned long long dec_steps;
    double dec_ms;   /* steps of one row */
    /* dm (hy4u_dm_*): a step of up to CC_MOE_FRAME_ROWS rows runs its routed experts in the frame, the tier's residents
     * by address from a table (cc_moe), the host computing the others meanwhile (hy4u_dm_serve) */
    int dm_state, dm_rows, dm_step, dm_read;    /* dm_state 0 not tried, 1 on, -1 off; dm_step: this forward's */
    unsigned dm_epoch;                          /* the tier's epoch the table was read at */
    unsigned char *dm_on, *dm_res;              /* a layer in the frame; [L][E] the table holds the expert */
    unsigned char *dm_all;                      /* a layer in the frame whose every expert the table holds (hy4u_dm_alone) */
    unsigned long long dm_alone;                /* layer steps the device summed alone */
    int *dm_fmt, *dm_fmtd, *dm_hids, *dm_miss, dm_nmiss;   /* a layer's formats; the step's routes; the host's (layer, expert) */
    int *dm_chg;                                /* the tier's changed slots (hy4u_dm_patch) */
    uint32_t *dm_ent;
    CcExpert *dm_tabh;
    CcBuf *dm_tab, *dm_hid, *dm_y, *dm_hy, *dm_dfl, *dm_hfl;
    unsigned long long dm_steps, dm_layers, dm_pairs, dm_reads, dm_patches, dm_patched;
    double dm_spin_ms, dm_host_ms, dm_ph[4], dm_pp[4];   /* dm_pp: the plan's routes, RAM cache, share's copies, word; dm_ph: the plan (routes, RAM cache, share), the CPU's pairs, the copies' wait, the rows */
    /* the device's share of the misses (hy4u_dm_share): the file's forms of a layer's experts (0: not stageable), the
     * layers that take a share, the share's entries (tabs, UP: the host writes them; tabsd its copy on the device), the
     * plan's word, the staging, the sum with them; the slots pinned and entries written for the layer in flight */
    Hy4uBalance dm_bal;
    float dm_share; size_t dm_sslot; const char *dm_stgd;   /* a place's bytes, the places' device address */
    int *dm_ffmt, *dm_ffmtd; unsigned char *dm_shon;
    CcBuf *dm_tabs, *dm_pfl, *dm_stg, *dm_y2;
    int dm_shn, dm_she[64]; ExpSlot *dm_shs[64];
    unsigned long long dm_gpu_pairs, dm_share_layers;
} Hy4U;
static Hy4U *g_hy4u;
static int g_hy4u_off;   /* declined for good */

static void hy4u_decline(const char *why) {
    if (!g_hy4u_off) fprintf(stderr, "[CUDA] hy4 chain: off (%s)\n", why);
    g_hy4u_off = 1;
}
static size_t g_hy4u_refused;   /* the bytes of the last buffer the device refused */
static int hy4u_res(CcBuf **b, size_t floats, int kind) {
    const size_t bytes = (floats ? floats : 1) * sizeof(float);
    const int ok = cc_reserve(b, bytes, kind);
    if (!ok) g_hy4u_refused = bytes;
    return ok;
}
static ColiCudaTensor *hy4u_t(const Mat *w) { return w->cu; }

/* ---- a DFly2.1 drafter's rounds on the chain: its five MLA layers with the target's ops, its rows written into
 * the target layers' KV at the anchor's positions (the verify writes them again) and reading them through a list
 * (the rows the target layer chose for the row before the anchor, then the block's), its head and its logit
 * correction on the card; the host computes the two norms a slot's correction reads and the argmax ---- */
typedef struct {
    ColiCudaTensor *wq_a, *wq_b, *wkv, *gate, *wo, *fg, *fu, *fd;
    void *wq8; float *sinks;
    int an, qn, kn, apn, fn;   /* the norms' offsets in prm */
    CcBuf *list;
} Hy4UDLayer;
typedef struct Hy4UDraft {
    int ok, l_row, lcap;
    Hy4UDLayer L[HY4_DFLY_MAX_LAYERS];
    ColiCudaTensor *eh, *cg, *cu, *cd, *co;
    int g[3], onorm;
    CcBuf *x, *u, *qa, *q, *kva, *att, *gt, *br, *fg, *fu, *fh, *hd, *lg, *fin, *dl, *cin, *cgs, *cus, *lc, *lo, *scr;
    CcBuf *hd_dn, *lc_dn, *lo_dn;
    float *emask, *h, *cinh, *e, *xh;
    int *lh;   /* a layer's lists, the host's */
    double ms;
    long rounds;
} Hy4UDraft;

/* ---- the parameters: every small vector and the iHC mix matrices as floats, one buffer ---------------- */
typedef struct { float *v; size_t n, cap; int bad; } Hy4uPrm;
static int hy4u_add(Hy4uPrm *b, const float *x, size_t n) {
    if (b->bad) return 0;
    if (b->n + n > b->cap) {
        size_t nc = b->cap ? b->cap : 1 << 20;
        while (nc < b->n + n) nc *= 2;
        float *v = (float *)realloc(b->v, nc * sizeof(float));
        if (!v || nc > (size_t)INT_MAX) { b->bad = 1; return 0; }
        b->v = v; b->cap = nc;
    }
    const int at = (int)b->n;
    if (x) memcpy(b->v + b->n, x, n * sizeof(float));
    else memset(b->v + b->n, 0, n * sizeof(float));
    b->n += n;
    return at;
}
static int hy4u_add_mat(Hy4uPrm *b, const Mat *w) {   /* its rows widened to floats */
    const int at = hy4u_add(b, NULL, (size_t)w->rows * w->cols);
    for (int r = 0; !b->bad && r < w->rows; r++) mat_get_row(b->v + at + (size_t)r * w->cols, w, r);
    return at;
}
static int hy4u_add_freq(Hy4uPrm *b, float theta, int R) {   /* rope_3d's frequencies, the CPU's floats */
    const int at = hy4u_add(b, NULL, (size_t)(R / 2 > 0 ? R / 2 : 1));
    for (int j = 0; !b->bad && j < R / 2; j++) b->v[at + j] = 1.0f / powf(theta, (float)(2 * j) / (float)R);
    return at;
}

/* ---- the attention's Q8_0 rows (ch->q8) ------------------------------------------------------------------ */
/* the host's KV rows of positions [from, pos) of layer l into the device's Q8_0 rows (a run of slots an upload) */
static int hy4u_q8_rows(Model *m, int l, int from, int pos) {
    const Cfg *c = &m->c;
    Layer *ly = &m->layers[l];
    const int K = c->kv_lora, R = c->qk_rope, KR = K + R;
    if (pos <= from) return 1;
    const int n = pos - from;
    int8_t *lat = (int8_t *)malloc((size_t)n * CC_HY4Q_ROWB);
    uint16_t *pe = (uint16_t *)malloc((size_t)n * R * sizeof(uint16_t));
    int *kp = (int *)malloc((size_t)n * sizeof(int));
    int ok = lat && pe && kp;
    for (int t0 = from; ok && t0 < pos;) {
        const int s0 = ly->is_swa ? t0 % ly->kv_cap : t0;
        int k = 0;
        while (t0 + k < pos && (ly->is_swa ? (t0 + k) % ly->kv_cap : t0 + k) == s0 + k) {
            const float *row = ly->kv_cache + (size_t)(s0 + k) * KR;
            hy4_q8_put(row, K, lat + (size_t)k * CC_HY4Q_ROWB, (uint16_t *)(lat + (size_t)k * CC_HY4Q_ROWB + K));
            for (int i = 0; i < R; i++) pe[(size_t)k * R + i] = hy4_f32_f16(row[K + i]);
            kp[k] = t0 + k;
            k++;
        }
        ok = coli_cuda_pipe_upload(m->cu_dev, (char *)ly->cu_kq + (size_t)s0 * CC_HY4Q_ROWB, lat, (size_t)k * CC_HY4Q_ROWB) &&
             coli_cuda_pipe_upload(m->cu_dev, (char *)ly->cu_kpe + (size_t)s0 * R * 2, pe, (size_t)k * R * sizeof(uint16_t)) &&
             (!ly->cu_kpos || coli_cuda_pipe_upload(m->cu_dev, ly->cu_kpos + s0, kp, (size_t)k * sizeof(int)));
        t0 += k;
    }
    free(lat); free(pe); free(kp);
    return ok;
}

/* ---- setup ------------------------------------------------------------------------------------------- */
static const char *hy4u_check(const Model *m) {
    const Cfg *c = &m->c;
    if (!m->cu_on || !(m->cu_attn || m->cu_q8)) return "the attention is not on the card";
    if (m->dfly && m->dfly->cfg.n_layer * HY4_DFLY_W > 64) return "a DFly drafter of more layers than the chain hands over";
    if (c->hc_mult < 1 || c->hc_mult > 16) return "an iHC of more than 16 streams";
    if (c->routed_latent <= 0) return "routed experts without a latent";
    if (c->n_activated > CC_ROUTE_KMAX || c->n_routed > CC_ROUTE_EMAX) return "a route the device does not take";
    if (c->qk_rope & 1 || c->idx_kpool > 16 || c->idx_kpool < 1) return "a geometry the ops do not take";
    for (int l = 0; l < c->n_layers; l++) {
        const Layer *ly = &m->layers[l];
        if (!ly->is_swa && !ly->has_indexer) return "a sparse layer without its indexer";
        if (m->cu_q8 ? !ly->cu_kq || !ly->cu_kpe || !ly->cu_wq || !ly->cu_attn_sinks || (ly->is_swa && !ly->cu_kpos)
                     : !ly->cu_attn_w || !ly->cu_attn_kv || !ly->cu_attn_sinks) return "a layer's attention off the card";
        const Mat *need[] = {&ly->wq_a, &ly->wq_b, &ly->wkv_a_mqa, &ly->wo, &ly->wgate};
        for (int i = 0; i < 5; i++) if (!need[i]->cu) return "a matrix off the card";
        if (ly->has_indexer && (!ly->idx_q.cu || !ly->idx_k.cu || !ly->idx_v.cu || !ly->idx_g.cu || !ly->idx_proj.cu))
            return "an indexer matrix off the card";
        if (ly->engram_idx >= 0 && !ly->eng_kv.cu) return "an Engram matrix off the card";
        if (ly->is_dense ? !ly->ffn_gate.cu || !ly->ffn_up.cu || !ly->ffn_down.cu
                         : !ly->router.cu || !ly->routed_down.cu || !ly->routed_up.cu || !ly->sh_gate.cu || !ly->sh_up.cu || !ly->sh_down.cu)
            return "an FFN matrix off the card";
    }
    if (!m->lm_head.cu) return "lm_head off the card";
    return NULL;
}
static int hy4u_eng_late_on(void);   /* the step's Engram reads beside its first frames (below) */
static void hy4u_free(Hy4U *ch, const Model *m) {
    if (!ch) return;
    CcBuf **all[] = {&ch->prm, &ch->st, &ch->rp, &ch->xs, &ch->nrm, &ch->pwa, &ch->pwf, &ch->qa, &ch->q, &ch->kva, &ch->iq,
                     &ch->ik, &ch->iv, &ch->ig, &ch->iw, &ch->isc, &ch->list, &ch->att, &ch->gate, &ch->br, &ch->ds, &ch->gs,
                     &ch->us, &ch->hs, &ch->lg, &ch->ids, &ch->wts, &ch->lat, &ch->ekv, &ch->ascr, &ch->lgt, &ch->hcp, &ch->up_eng, &ch->eng_fl, &ch->dn_hid, &ch->dn_sel,
                     &ch->up_routed, &ch->dn_route, &ch->dn_lat, &ch->dn_kv, &ch->dn_vg, &ch->dn_logits};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) { cc_free(*all[i]); *all[i] = NULL; }
    CcBuf **dm[] = {&ch->dm_tab, &ch->dm_hid, &ch->dm_y, &ch->dm_hy, &ch->dm_dfl, &ch->dm_hfl, &ch->dm_tabs, &ch->dm_pfl,
                    &ch->dm_stg, &ch->dm_y2};
    for (int i = 0; i < ch->dm_shn; i++) if (ch->dm_shs[i] && ch->dm_shs[i]->pin > 0) ch->dm_shs[i]->pin--;
    ch->dm_shn = 0;
    free(ch->dm_ffmt); free(ch->dm_ffmtd); free(ch->dm_shon); ch->dm_ffmt = ch->dm_ffmtd = NULL; ch->dm_shon = NULL;
    for (size_t i = 0; i < sizeof dm / sizeof dm[0]; i++) { cc_free(*dm[i]); *dm[i] = NULL; }
    free(ch->dm_on); free(ch->dm_res); free(ch->dm_all); ch->dm_all = NULL; free(ch->dm_fmt); free(ch->dm_fmtd); free(ch->dm_hids); free(ch->dm_miss);
    free(ch->dm_ent); free(ch->dm_tabh); free(ch->dm_chg); ch->dm_chg = NULL;
    ch->dm_on = ch->dm_res = NULL; ch->dm_fmt = ch->dm_fmtd = ch->dm_hids = ch->dm_miss = NULL; ch->dm_ent = NULL; ch->dm_tabh = NULL;
    ch->dm_state = 0;
    for (int l = 0; ch->L && l < m->c.n_layers; l++) {
        cc_free(ch->L[l].vg); cc_free(ch->L[l].pk);
        cc_graph_free(ch->L[l].graph);
        for (int r = 0; r <= HY4U_GRAPH_ROWS; r++) { cc_graph_free(ch->L[l].graph_n[r]); ch->L[l].graph_n[r] = NULL; }
    }
    free(ch->L); free(ch->hst);
    ch->L = NULL; ch->hst = NULL; ch->ok = 0;
}
static int hy4u_setup_in(Model *m) {
    if (g_hy4u) return g_hy4u->ok && !g_hy4u->failed;
    if (g_hy4u_off) return 0;
    const char *e = getenv("COLI_CUDA_CHAIN");
    if (e && *e == '0') { hy4u_decline("COLI_CUDA_CHAIN=0"); return 0; }
    const char *why = hy4u_check(m);
    if (why) { hy4u_decline(why); return 0; }
    if (!cc_available() || !cc_init(m->cu_dev) || !cc_hy4_ready()) { hy4u_decline("the backend has no Hy4 chain ops"); return 0; }
    const double t0 = now_s();
    const Cfg *c = &m->c;
    const int L = c->n_layers, D = c->dim, H = c->hc_mult, HD = H * D, R = c->qk_rope, K = c->kv_lora, KR = K + R;
    Hy4U *ch = (Hy4U *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_hy4u = ch;
    ch->L = (Hy4ULayer *)calloc((size_t)L, sizeof *ch->L);
    ch->rows = m->rows_cap;
    ch->lcap = m->att_cap;
    ch->dfw = m->dfly ? HY4_DFLY_W : 1;
    ch->gmax = c->ctx / c->idx_kpool + 1;
    ch->keep = c->idx_topk / c->idx_kpool - (c->idx_select_tail ? 1 : 0);
    if (ch->keep < 0) ch->keep = 0;
    ch->G = ch->rows < 32 ? ch->rows : 32;
    ch->hst = (int *)calloc((size_t)CC_HY4_ST_ROW + 4 * (size_t)ch->rows, sizeof(int));
    const char *ge = getenv("HY4_CC_GRAPH");
    ch->graphs = !(ge && *ge == '0') && cc_graph_ready();
    Hy4uPrm b = {0};
    const Engram *eg = &m->engram;
    int maxh = 1, max_ff = c->inter > c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1) ? c->inter : c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1);
    for (int l = 0; ch->L && l < L; l++) {
        const Layer *ly = &m->layers[l];
        Hy4ULayer *u = &ch->L[l];
        if (ly->n_head > maxh) maxh = ly->n_head;
        u->hca_fn = hy4u_add_mat(&b, &ly->hc_attn_fn); u->hca_sc = hy4u_add(&b, ly->hc_attn_scale, 2); u->hca_b = hy4u_add(&b, ly->hc_attn_base, 2 * (size_t)H);
        u->hcf_fn = hy4u_add_mat(&b, &ly->hc_ffn_fn); u->hcf_sc = hy4u_add(&b, ly->hc_ffn_scale, 2); u->hcf_b = hy4u_add(&b, ly->hc_ffn_base, 2 * (size_t)H);
        u->an = hy4u_add(&b, ly->attn_norm, D); u->apn = hy4u_add(&b, ly->attn_post_norm, D);
        u->fn = hy4u_add(&b, ly->ffn_norm, D); u->fpn = hy4u_add(&b, ly->ffn_post_norm, D);
        u->qn = hy4u_add(&b, ly->q_a_norm, c->q_lora); u->kn = hy4u_add(&b, ly->kv_a_norm, K);
        u->sp = -1;
        if (ly->has_indexer) {
            u->ikn = hy4u_add(&b, ly->idx_k_norm, c->idx_head_dim);
            u->ape = hy4u_add(&b, ly->idx_ape, (size_t)c->idx_kpool * c->idx_head_dim);
            u->pn = hy4u_add(&b, ly->idx_pool_norm, c->idx_head_dim);
            u->sp = ch->nsp++;
        }
        if (!ly->is_dense) u->rb = hy4u_add(&b, ly->router_bias, c->n_routed);
        if (ly->engram_idx >= 0) {
            u->eb = hy4u_add(&b, ly->eng_kv_b, (size_t)(H + 1) * D); u->eg = hy4u_add(&b, ly->eng_gate, (size_t)HD);
            u->ehs = hy4u_add(&b, ly->eng_hc_scale, (size_t)HD); u->epg = hy4u_add(&b, ly->eng_pre_gamma, D);
            ch->neng++;
        }
    }
    ch->head_fn = hy4u_add_mat(&b, &m->hc_head_fn); ch->head_sc = hy4u_add(&b, m->hc_head_scale, 1);
    ch->head_b = hy4u_add(&b, m->hc_head_base, H); ch->onorm = hy4u_add(&b, m->output_norm, D);
    ch->fsp = hy4u_add_freq(&b, c->rope_theta_sparse, R); ch->fswa = hy4u_add_freq(&b, c->rope_theta_swa, R);
    if (m->dfly && m->dfly->cfg.lc_rank > 0 && m->dfly->cfg.sample_from_anchor) {   /* a DFly2.1 drafter's norms and gates */
        const Hy4DflyModel *d = m->dfly;
        Hy4UDraft *dd = (Hy4UDraft *)calloc(1, sizeof *dd);
        if (dd) {
            for (int i = 0; i < d->cfg.n_layer; i++) {
                const Hy4DflyLayer *dl = &d->layers[i];
                dd->L[i].an = hy4u_add(&b, dl->attn_norm, D); dd->L[i].qn = hy4u_add(&b, dl->attn_q_a_norm, d->cfg.n_lora_q);
                dd->L[i].kn = hy4u_add(&b, dl->attn_kv_a_norm, K); dd->L[i].apn = hy4u_add(&b, dl->attn_post_norm, D);
                dd->L[i].fn = hy4u_add(&b, dl->ffn_norm, D);
            }
            dd->g[0] = hy4u_add(&b, d->dfly_fusion_gate, D); dd->g[1] = hy4u_add(&b, d->dfly_fusion_gate1, D);
            dd->g[2] = hy4u_add(&b, d->dfly_fusion_gate2, D); dd->onorm = hy4u_add(&b, d->output_norm, D);
            ch->dd = dd;
        }
    }
    const int rows = ch->rows, IH = c->idx_n_heads, ID = c->idx_head_dim, lat = c->routed_latent, KA = c->n_activated;
    const int ecols = eg->active ? eg->n_cols * eg->head_dim : 1;
    const CcHy4Attn ap = {rows, ch->G, maxh, c->qk_nope, R, c->v_dim, K, 0, 0, ch->lcap, ch->lcap + 1, 0, 0, 0, 0, 0.f};
    ch->q8 = m->cu_q8 && cc_hy4q_ready();
    const size_t asf = ch->q8 && cc_hy4_attq_floats(&ap) > cc_hy4_attn_floats(&ap) ? cc_hy4_attq_floats(&ap) : cc_hy4_attn_floats(&ap);
    int ok = ch->L && ch->hst && !b.bad &&
             hy4u_res(&ch->prm, b.n, CC_DEV) && cc_write(ch->prm, 0, b.v, b.n * sizeof(float)) &&
             hy4u_res(&ch->st, (size_t)CC_HY4_ST_ROW + 4 * (size_t)rows, CC_DEV) && hy4u_res(&ch->rp, 4 * (size_t)c->ctx, CC_DEV) &&
             hy4u_res(&ch->xs, (size_t)rows * HD, CC_DEV) && hy4u_res(&ch->nrm, (size_t)rows * D, CC_DEV) &&
             hy4u_res(&ch->pwa, (size_t)rows * H, CC_DEV) && hy4u_res(&ch->pwf, (size_t)rows * H, CC_DEV) &&
             hy4u_res(&ch->qa, (size_t)rows * c->q_lora, CC_DEV) && hy4u_res(&ch->q, (size_t)rows * maxh * (c->qk_nope + R), CC_DEV) &&
             hy4u_res(&ch->kva, (size_t)rows * KR, CC_DEV) && hy4u_res(&ch->iq, (size_t)rows * IH * ID, CC_DEV) &&
             hy4u_res(&ch->ik, (size_t)rows * ID, CC_DEV) && hy4u_res(&ch->iv, (size_t)rows * ID, CC_DEV) &&
             hy4u_res(&ch->ig, (size_t)rows * ID, CC_DEV) && hy4u_res(&ch->iw, (size_t)rows * IH, CC_DEV) &&
             hy4u_res(&ch->isc, (size_t)rows * ch->gmax, CC_DEV) && hy4u_res(&ch->list, (size_t)rows * (ch->lcap + 1), CC_DEV) &&
             hy4u_res(&ch->att, (size_t)rows * maxh * c->v_dim, CC_DEV) && hy4u_res(&ch->gate, (size_t)rows * maxh * c->v_dim, CC_DEV) &&
             hy4u_res(&ch->br, (size_t)rows * D, CC_DEV) && hy4u_res(&ch->ds, (size_t)rows * D, CC_DEV) &&
             hy4u_res(&ch->gs, (size_t)rows * max_ff, CC_DEV) && hy4u_res(&ch->us, (size_t)rows * max_ff, CC_DEV) &&
             hy4u_res(&ch->hs, (size_t)rows * max_ff, CC_DEV) && hy4u_res(&ch->lg, (size_t)rows * c->n_routed, CC_DEV) &&
             hy4u_res(&ch->ids, (size_t)rows * KA, CC_DEV) && hy4u_res(&ch->wts, (size_t)rows * KA, CC_DEV) &&
             hy4u_res(&ch->lat, (size_t)rows * lat, CC_DEV) && hy4u_res(&ch->ekv, (size_t)rows * (H + 1) * D, CC_DEV) &&
             hy4u_res(&ch->ascr, asf, CC_DEV) && hy4u_res(&ch->lgt, (size_t)ch->dfw * c->vocab, CC_DEV) &&
             hy4u_res(&ch->hcp, cc_hy4_hc_floats(rows, H, D), CC_DEV) &&
             hy4u_res(&ch->up_eng, (size_t)(ch->neng ? ch->neng : 1) * rows * ecols, CC_UP) &&
             (!ch->neng || !hy4u_eng_late_on() || hy4u_res(&ch->eng_fl, 16, CC_UP)) &&
             hy4u_res(&ch->up_routed, (size_t)rows * lat, CC_UP) && hy4u_res(&ch->dn_route, (size_t)rows * 2 * KA, CC_DOWN) &&
             hy4u_res(&ch->dn_lat, (size_t)rows * lat, CC_DOWN) && hy4u_res(&ch->dn_kv, (size_t)L * rows * KR, CC_DOWN) &&
             hy4u_res(&ch->dn_vg, (size_t)(ch->nsp ? ch->nsp : 1) * 2 * rows * ID, CC_DOWN) &&
             hy4u_res(&ch->dn_logits, (size_t)ch->dfw * c->vocab, CC_DOWN) &&
             (ch->dfw == 1 || (hy4u_res(&ch->dn_hid, (size_t)ch->dfw * D, CC_DOWN) &&
                               hy4u_res(&ch->dn_sel, (size_t)m->dfly->cfg.n_layer * ch->dfw * (ch->lcap + 1), CC_DOWN)));
    for (int l = 0; ok && l < L; l++) {
        if (!m->layers[l].has_indexer) continue;
        ok = hy4u_res(&ch->L[l].vg, (size_t)c->ctx * 2 * ID, CC_DEV) && hy4u_res(&ch->L[l].pk, (size_t)ch->gmax * ID, CC_DEV);
    }
    free(b.v);
    ok = ok && cc_finish();
    if (!ok) {
        hy4u_free(ch, m);
        char msg[96];
        snprintf(msg, sizeof msg, "device memory refused: a buffer of %.1f MB", g_hy4u_refused / 1e6);
        hy4u_decline(msg);
        return 0;
    }
    ch->ok = 1;
    size_t fb = 0, tb = 0;
    coli_cuda_mem_info(m->cu_dev, &fb, &tb);
    fprintf(stderr, "[CUDA] hy4 chain: on, every layer a frame, %d rows a step, graphs %s, attention %s (%.1fs, %.2f GB free)\n",
            rows, ch->graphs ? "on" : "off", ch->q8 ? "over Q8_0 KV rows, wk_b and wv_b Q8_0" : "fp32 KV rows, bf16 wk_b and wv_b",
            now_s() - t0, fb / 1e9);
    return 1;
}

/* the chain, or (declined before its first row) the card's own attention in place of the chain's Q8_0 one */
static int hy4u_dd_up(Hy4U *ch, Model *m);
static int hy4u_setup(Model *m) {
    const int ok = hy4u_setup_in(m);
    if (ok && g_hy4u && g_hy4u->dd) (void)hy4u_dd_up(g_hy4u, m);   /* the drafter's weights up now, not in a request's first round */
    if (!ok && g_hy4u_off && m->cu_q8 && m->pos == 0) {
        hy4_cu_attn_free(m);
        fprintf(stderr, "[hy4] CUDA: the chain is off: the attention %s\n",
                hy4_cu_attn_init(m) ? "on the card with fp32 KV rows and bf16 wk_b, wv_b" : "on the CPU");
    }
    return ok;
}

/* ---- a layer's pieces ---------------------------------------------------------------------------------- */
static int hy4u_mix(Hy4U *ch, const Model *m, int fn, int sc, int bs, int nw, CcBuf *pw, int S) {
    const Cfg *c = &m->c;
    const CcHy4Hc p = {S, c->hc_mult, c->dim, 0, 0, c->hc_mult * c->dim, fn, sc, bs, 0, c->dim, 0, nw,
                       c->rms_norm_eps, c->hc_eps, c->hc_magnitude, c->rms_norm_eps};
    return cc_hy4_hc(ch->xs, ch->prm, ch->nrm, pw, ch->hcp, &p);
}
static int hy4u_post(Hy4U *ch, const Model *m, CcBuf *pw, int S) {   /* every stream += its post weight x br */
    const Cfg *c = &m->c;
    const CcEw p = {CC_EW_HC_APPLY, S * c->hc_mult * c->dim, c->dim, c->hc_mult, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(ch->xs, pw, ch->br, NULL, NULL, &p);
}
static int hy4u_norm(Hy4U *ch, CcBuf *x, int w_off, int S, int D, float eps) {   /* in place */
    const CcNorm p = {S, D, 1, 0, D, D, 0, D, D, w_off, 0, 0, eps, 1.f};
    return cc_norm(x, ch->prm, x, &p);
}
static int hy4u_attn(Hy4U *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    Layer *ly = &m->layers[l];
    Hy4ULayer *u = &ch->L[l];
    const int H = ly->n_head, Q = c->qk_nope, R = c->qk_rope, V = c->v_dim, K = c->kv_lora, KR = K + R, QL = c->q_lora, D = c->dim;
    const int f = ly->is_swa ? ch->fswa : ch->fsp, s1 = c->mrope[1], s2 = c->mrope[2];
    const float eps = c->rms_norm_eps;
    const CcHy4Kv kv = {S, K, R, 0, 0, KR, u->kn, f, s1, s2, ly->is_swa ? ly->kv_cap : 0, l * ch->rows * KR, KR, eps};
    const CcHy4Rope qr = {S, H, 0, 0, H * (Q + R), Q + R, Q, R, f, s1, s2};
    int ok = cc_matmul(hy4u_t(&ly->wq_a), ch->nrm, 0, ch->qa, 0, S) && hy4u_norm(ch, ch->qa, u->qn, S, QL, eps) &&
             cc_matmul(hy4u_t(&ly->wq_b), ch->qa, 0, ch->q, 0, S) &&
             cc_matmul(hy4u_t(&ly->wkv_a_mqa), ch->nrm, 0, ch->kva, 0, S) &&
             (ch->q8 ? cc_hy4_kvq(ch->kva, ch->prm, ch->st, ly->cu_kq, ly->cu_kpe, ly->cu_kpos, ch->dn_kv, &kv)
                     : cc_hy4_kv(ch->kva, ch->prm, ch->st, ly->cu_attn_kv, ch->dn_kv, &kv)) &&
             cc_hy4_rope(ch->q, ch->prm, ch->st, &qr);
    if (ok && ly->has_indexer) {
        const int IH = c->idx_n_heads, ID = c->idx_head_dim, kp = c->idx_kpool;
        const size_t vo = (size_t)u->sp * 2 * ch->rows * ID;
        const CcHy4Rope ir = {S, IH, 0, 0, IH * ID, ID, ID - R, R, f, s1, s2};
        const CcHy4Put pv = {S, ID, 0, 0, ID, 0, 2 * ID, 0}, pg = {S, ID, 0, 0, ID, ID, 2 * ID, 0};
        const int np = ch->hst[CC_HY4_ST_NP];
        const CcHy4Pool pl = {np > 1 ? np : 1, ID, kp, R, 2 * ID, u->ape, u->pn, f, s1, s2, eps};
        const CcHy4Sel sl = {S, IH, ID, kp, ch->keep, c->idx_select_tail, 0, 0, IH * ID, 0, IH, ch->gmax, ch->gmax, ch->lcap + 1,
                             1.0f / sqrtf((float)(ID * IH))};
        ok = cc_matmul(hy4u_t(&ly->idx_q), ch->qa, 0, ch->iq, 0, S) && cc_hy4_rope(ch->iq, ch->prm, ch->st, &ir) &&
             cc_matmul(hy4u_t(&ly->idx_k), ch->nrm, 0, ch->ik, 0, S) && hy4u_norm(ch, ch->ik, u->ikn, S, ID, eps) &&
             cc_matmul(hy4u_t(&ly->idx_v), ch->ik, 0, ch->iv, 0, S) && cc_matmul(hy4u_t(&ly->idx_g), ch->ik, 0, ch->ig, 0, S) &&
             cc_hy4_put(ch->iv, ch->st, u->vg, &pv) && cc_hy4_put(ch->ig, ch->st, u->vg, &pg) &&
             cc_copy(ch->dn_vg, vo, ch->iv, 0, (size_t)S * ID) && cc_copy(ch->dn_vg, vo + (size_t)ch->rows * ID, ch->ig, 0, (size_t)S * ID) &&
             cc_hy4_pool(u->vg, ch->prm, ch->st, ch->rp, u->pk, &pl) &&   /* none to pool: the kernel returns */
             cc_matmul(hy4u_t(&ly->idx_proj), ch->nrm, 0, ch->iw, 0, S) &&
             cc_hy4_sel(ch->iq, ch->iw, u->pk, ch->st, ch->isc, ch->list, &sl);
        const int di = m->dfly ? m->dfly_layer_of[l] : -1;
        if (ok && di >= 0 && ch->dn_sel && S > ch->hr0)   /* the drafter reads this layer's rows as these rows chose them */
            ok = cc_copy(ch->dn_sel, (size_t)di * ch->dfw * (ch->lcap + 1), ch->list, (size_t)ch->hr0 * (ch->lcap + 1),
                         (size_t)(S - ch->hr0) * (ch->lcap + 1));
    }
    const CcHy4Attn ap = {S, ch->G, H, Q, R, V, K, ly->is_swa ? c->sliding_window : 0, ly->is_swa ? ly->kv_cap : 0,
                          ly->is_swa ? c->sliding_window : ch->lcap, ch->lcap + 1, 0, H * (Q + R), 0, H * V,
                          1.0f / sqrtf((float)c->qk_dim)};
    const CcEw sg = {CC_EW_SIGMUL, S * H * V, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return ok &&
           (ch->q8 ? cc_hy4_attq(ch->q, ly->cu_wq, ly->cu_kq, ly->cu_kpe, ly->cu_kpos, ly->cu_attn_sinks, ch->st, ly->is_swa ? NULL : ch->list, ch->ascr, ch->att, &ap)
                   : cc_hy4_attn(ch->q, ly->cu_attn_w, ly->cu_attn_kv, ly->cu_attn_sinks, ch->st, ly->is_swa ? NULL : ch->list, ch->ascr, ch->att, &ap)) &&
           cc_matmul(hy4u_t(&ly->wgate), ch->nrm, 0, ch->gate, 0, S) && cc_ew(ch->att, ch->att, ch->gate, NULL, NULL, &sg) &&
           cc_matmul(hy4u_t(&ly->wo), ch->att, 0, ch->br, 0, S) && hy4u_norm(ch, ch->br, u->apn, S, D, eps);
}
static int hy4u_mlp(Hy4U *ch, const Mat *g, const Mat *up, const Mat *dn, CcBuf *out, int S) {   /* silu(g) * u, unclamped */
    const CcEw sw = {CC_EW_SWIGLU, S * g->rows, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(hy4u_t(g), ch->nrm, 0, ch->gs, 0, S) && cc_matmul(hy4u_t(up), ch->nrm, 0, ch->us, 0, S) &&
           cc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &sw) && cc_matmul(hy4u_t(dn), ch->hs, 0, out, 0, S);
}
/* the FFN of MoE layer l once the host's routed sum is up: up projection, the shared expert, the norm, the write back */
static int hy4u_dm_layer_on(const Hy4U *ch, int l) { return ch->dm_step && ch->dm_on && ch->dm_on[l]; }
static int hy4u_join(Hy4U *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    const CcEw add = {CC_EW_ADD, S * c->dim, c->dim, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    /* the frame's sum (with the device's share of the misses), or the host's */
    CcBuf *routed = hy4u_dm_layer_on(ch, l) ? (ch->dm_shon[l] && !ch->dm_all[l] ? ch->dm_y2 : ch->dm_y) : ch->up_routed;
    return cc_matmul(hy4u_t(&m->layers[l].routed_up), routed, 0, ch->br, 0, S) && cc_ew(ch->br, ch->br, ch->ds, NULL, NULL, &add) &&
           hy4u_norm(ch, ch->br, ch->L[l].fpn, S, c->dim, c->rms_norm_eps) && hy4u_post(ch, m, ch->pwf, S);
}
/* layer l's frame up to its FFN's host part (a MoE layer) or through its FFN (a dense one); pending: the MoE layer
 * before it, whose FFN joins first (-1 none) */
static int hy4u_layer(Hy4U *ch, Model *m, int l, int pending, int S) {
    const Cfg *c = &m->c;
    Layer *ly = &m->layers[l];
    Hy4ULayer *u = &ch->L[l];
    const int D = c->dim, H = c->hc_mult, KA = c->n_activated;
    int ok = pending < 0 || hy4u_join(ch, m, pending, S);
    if (ok && ly->engram_idx >= 0) {
        const Engram *eg = &m->engram;
        const int ecols = eg->n_cols * eg->head_dim;
        const CcHy4Engram ep = {S, H, D, 0, 0, (H + 1) * D, 0, H * D, u->eb, u->eg, u->ehs, u->epg, HY4_ENGRAM_EPS};
        ok = (!ch->eng_fl || cc_wait_host(ch->eng_fl, 0, 1)) &&
             cc_matmul(hy4u_t(&ly->eng_kv), ch->up_eng, (size_t)ly->engram_idx * ch->rows * ecols, ch->ekv, 0, S) &&
             cc_hy4_engram(ch->ekv, ch->prm, ch->st, ch->xs, &ep);
    }
    ok = ok && hy4u_mix(ch, m, u->hca_fn, u->hca_sc, u->hca_b, u->an, ch->pwa, S) && hy4u_attn(ch, m, l, S) &&
         hy4u_post(ch, m, ch->pwa, S) && hy4u_mix(ch, m, u->hcf_fn, u->hcf_sc, u->hcf_b, u->fn, ch->pwf, S);
    if (!ok) return 0;
    if (ly->is_dense)
        return hy4u_mlp(ch, &ly->ffn_gate, &ly->ffn_up, &ly->ffn_down, ch->br, S) &&
               hy4u_norm(ch, ch->br, u->fpn, S, D, c->rms_norm_eps) && hy4u_post(ch, m, ch->pwf, S);
    const CcRoute rp = {S, c->n_routed, KA, 1, 0, c->n_routed, u->rb, ly->router_bias ? 1 : 0, 0, KA, 0, KA,
                        0, 0, c->norm_topk_prob ? 1 : 0, 1.f, c->routed_scale, 1e-20f};
    ok = cc_matmul(hy4u_t(&ly->router), ch->nrm, 0, ch->lg, 0, S) && cc_route(ch->lg, ch->prm, ch->ids, ch->wts, &rp) &&
         cc_copy(ch->dn_route, 0, ch->ids, 0, (size_t)S * KA) && cc_copy(ch->dn_route, (size_t)ch->rows * KA, ch->wts, 0, (size_t)S * KA) &&
         cc_matmul(hy4u_t(&ly->routed_down), ch->nrm, 0, ch->lat, 0, S) && cc_copy(ch->dn_lat, 0, ch->lat, 0, (size_t)S * c->routed_latent);
    if (!ok || !hy4u_dm_layer_on(ch, l)) return ok;
    /* in the frame: the routes and the latent rows are down, the host's word says so (it computes the experts the table
     * lacks meanwhile); the shared expert and the residents here; the host's rows waited for, then the sum, the host's rows first
     * and the device's slots after in routing order (hy4u_dm_serve) */
    CcMoe mp;
    memset(&mp, 0, sizeof mp);
    mp.S = S; mp.K = KA; mp.D = c->routed_latent; mp.I = c->moe_inter; mp.fmt = ch->dm_fmt[l]; mp.fmt_d = ch->dm_fmtd[l];
    mp.act = c->swiglu_limit > 0.0f ? 2 : 0; mp.act_a = c->swiglu_limit; mp.parts = 1; mp.t_off = l * c->n_routed;
    mp.x_row = c->routed_latent; mp.i_row = KA; mp.w_row = KA; mp.y_row = c->routed_latent; mp.h_off = -1; mp.E = c->n_routed;
    if (ch->dm_all[l]) {   /* every expert of the layer here: the residents and their sum in one pass, no host trip */
        mp.parts = 3;
        return hy4u_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S) &&
               cc_moe(ch->dm_tab, ch->lat, ch->ids, ch->wts, ch->dm_hid, ch->dm_y, NULL, &mp);
    }
    const unsigned v = (unsigned)l + 1;
    ok = cc_signal(ch->dm_dfl, 0, v) && hy4u_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S) &&
         cc_moe(ch->dm_tab, ch->lat, ch->ids, ch->wts, ch->dm_hid, ch->dm_y, NULL, &mp);
    CcMoe ms = mp;   /* the device's share of the misses: the host's plan, its entries down, staged from the RAM cache */
    ms.t_off = 0;
    if (ok && ch->dm_shon[l])
        ok = cc_wait_host(ch->dm_pfl, 0, v) &&   /* the share's table read where the host wrote it: a copy on the stream
                                                   * would hold the copy engine, and the host's copies, behind the wait */
             cc_moe(ch->dm_tabs, ch->lat, ch->ids, ch->wts, ch->dm_hid, ch->dm_y, NULL, &ms);
    ok = ok && cc_wait_host(ch->dm_hfl, 0, v);
    mp.parts = 2; mp.h_off = 0;
    ok = ok && cc_moe(ch->dm_tab, NULL, ch->ids, ch->wts, ch->dm_hid, ch->dm_y, ch->dm_hy, &mp);
    if (ok && ch->dm_shon[l]) { ms.parts = 2; ms.h_off = 0; ok = cc_moe(ch->dm_tabs, NULL, ch->ids, ch->wts, ch->dm_hid, ch->dm_y2, ch->dm_y, &ms); }
    return ok;
}
/* a decode frame (S 1) through its graph: recorded at its first step, replayed after; the ops one by one when the
 * graphs are off or a capture failed */
static int hy4u_frame(Hy4U *ch, Model *m, int l, int pending, int S) {
    Hy4ULayer *u = &ch->L[l];
    /* what the frame records: the layer it joins, whether that one's sum and this one's experts are in the frame, its formats */
    const int dl = hy4u_dm_layer_on(ch, l);
    const unsigned long long key = 1ULL + (unsigned long long)(pending + 1) +
        ((unsigned long long)(pending >= 0 && hy4u_dm_layer_on(ch, pending)) << 16) + ((unsigned long long)dl << 17) +
        (dl ? ((unsigned long long)(unsigned)ch->dm_fmt[l] << 20) + ((unsigned long long)(unsigned)ch->dm_fmtd[l] << 36) : 0) +
        ((unsigned long long)(dl && ch->dm_shon[l]) << 18) + ((unsigned long long)(pending >= 0 && hy4u_dm_layer_on(ch, pending) && ch->dm_shon[pending]) << 19);
    /* a drafter's verify of S rows (a few, the same each round) its own graphs, the rows with a head in the key; where
     * every expert is on the card (no host trip in the step: the frames with the host's share stay op by op) */
    static int rows_on = -1;
    if (rows_on < 0) { const char *e = getenv("COLI_HY4_GRAPH_ROWS"); rows_on = !(e && *e == '0'); }
    if (!ch->graphs || ch->hst[CC_HY4_ST_NP] > 1 ||
        (S != 1 && !(rows_on && ch->dfw > 1 && S <= HY4U_GRAPH_ROWS && ch->dm_step && ch->all_res)))
        return hy4u_layer(ch, m, l, pending, S);
    void **gp = S == 1 ? &u->graph : &u->graph_n[S];
    unsigned long long *kp = S == 1 ? &u->gkey : &u->gkey_n[S];
    const unsigned long long k2 = S == 1 ? key : key + ((unsigned long long)(unsigned)(ch->hr0 + 1) << 52);
    if (*gp && *kp == k2) { ch->replays++; return cc_graph_launch(*gp); }
    cc_graph_free(*gp);
    *gp = NULL;
    int broke = 1;
    if (!cc_graph_begin()) return cc_lost() ? 0 : hy4u_layer(ch, m, l, pending, S);
    const int ok = hy4u_layer(ch, m, l, pending, S);
    void *g = cc_graph_end(&broke);
    if (g && ok) { *gp = g; *kp = k2; ch->captures++; return cc_graph_launch(g); }
    cc_graph_free(g);
    if (!g && !broke) return 0;
    fprintf(stderr, "[CUDA] hy4 chain: layer %d's frame did not capture; the ops one by one from here on\n", l);
    ch->graphs = 0;
    for (int i = 0; i < m->c.n_layers; i++) {
        cc_graph_free(ch->L[i].graph); ch->L[i].graph = NULL;
        for (int r = 0; r <= HY4U_GRAPH_ROWS; r++) { cc_graph_free(ch->L[i].graph_n[r]); ch->L[i].graph_n[r] = NULL; }
    }
    return hy4u_layer(ch, m, l, pending, S);
}

/* ---- the host's part ----------------------------------------------------------------------------------- */
/* the device's caches up to pos from the host's (CPU steps ran since, or the chain starts late) */
static int hy4u_catch_up(Hy4U *ch, Model *m, int pos) {
    const Cfg *c = &m->c;
    const int KR = c->kv_lora + c->qk_rope, ID = c->idx_head_dim;
    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        const int from = ly->is_swa && pos - ly->kv_cap > ch->valid ? pos - ly->kv_cap : ch->valid;
        if (ch->q8) {
            if (!hy4u_q8_rows(m, l, from, pos)) return 0;
        } else
        for (int t = from; t < pos; t++) {
            const int slot = ly->is_swa ? t % ly->kv_cap : t;
            if (!coli_cuda_pipe_upload(m->cu_dev, ly->cu_attn_kv + (size_t)slot * KR, ly->kv_cache + (size_t)slot * KR, (size_t)KR * sizeof(float)))
                return 0;
        }
        if (ly->has_indexer && pos > ch->valid &&
            !cc_write(ch->L[l].vg, (size_t)ch->valid * 2 * ID, ly->idx_vg + (size_t)ch->valid * 2 * ID, (size_t)(pos - ch->valid) * 2 * ID * sizeof(float)))
            return 0;
    }
    if (pos > ch->valid) {
        int *rp = (int *)calloc((size_t)(pos - ch->valid) * 4, sizeof(int));
        if (!rp) return 0;
        for (int t = ch->valid; t < pos; t++) memcpy(rp + (size_t)(t - ch->valid) * 4, m->rpos[t], 3 * sizeof(int));
        const int ok = cc_write(ch->rp, (size_t)ch->valid * 4, rp, (size_t)(pos - ch->valid) * 4 * sizeof(int));
        free(rp);
        if (!ok) return 0;
    }
    ch->valid = pos;
    return cc_finish();
}
/* a rollback (a verify's rejected drafts) or a new conversation: the device's rows from pos on are stale */
static void hy4u_lower(Model *m, int pos) {
    Hy4U *ch = g_hy4u;
    if (!ch || !ch->ok) return;
    if (pos < 0) pos = 0;
    if (ch->valid > pos) ch->valid = pos;
    const int kp = m->c.idx_kpool > 0 ? m->c.idx_kpool : 1;
    if (ch->pooled > ch->valid / kp) ch->pooled = ch->valid / kp;
}

/* ---- the routed experts in the frame (cc_route, cc_moe; the CUDA tier's table) ------------------------------ */
/* qwen36_cuda_chain.h's hybrid layer for Hy4: a step of up to CC_MOE_FRAME_ROWS rows routes on the device and runs the
 * tier's residents there by address; the host, woken by the device's word once the routes and the latent rows are
 * down, computes the experts the table lacks (hy4_host_misses: the RAM cache, the CPU's grouped decode) while the
 * device computes the shared expert and the residents, and answers in an UP buffer the device waits for before the
 * sum. The host serves a layer after recording the next one, so the device has it queued when the answer lands. No
 * host trip for the tier's batch, no wait for each MoE layer's frame: the RTX PRO 4000 with Hy4.1 ISTA idled a third
 * of a decode step between the frames and the host's experts. The books (the tier's heat and promotions, the RAM
 * cache's experts offered to it) after the step, with nothing in flight. A layer whose residents are in more than one
 * form keeps the host's step. COLI_CUDA_CHAIN_MOE=0: every layer the host's step (hy4_chain_moe_on: a Radeon under
 * Windows too, unless =1). */
#define HY4U_ENT 32   /* the words of a cut_dev_table entry (cu_xb.cu's) */
/* The device's share of the misses, as the CUDA engines of GGUF files split them: of the experts a layer step routes
 * that the card does not hold, the share's best ranked are copied from the RAM cache (page-locked, g_hy4_pin) into
 * places in VRAM by the copy engine (cc_host_put) while the CPU computes the rest; the device waits for the host's
 * plan (its word, written once the copies are in) and computes them there. Their entries go in a table of their own
 * (tabs), so the residents' parts run while the host plans. The device read them over the bus first (bd_stage_k's
 * 16-byte loads): about 7 GB/s on an RTX PRO 4000 at PCIe 4.0 x8, a share of 0.55 on an 8 GB card at 11 tok/s against
 * 10 with none. COLI_HY4_MISS_GPU_SHARE sets the share (0: the CPU computes every miss). A layer whose file's forms
 * the kernels cannot take keeps the CPU's. */
#define HY4U_SHARE_PLACES 16
#define HY4U_PAD(b) (((b) + 255) / 256 * 256)
static int hy4u_dm_share_setup(Hy4U *ch, Model *m) {
    const Cfg *c = &m->c;
    const int L = c->n_layers, E = c->n_routed, lat = c->routed_latent, I = c->moe_inter, R = ch->dm_rows;
    const char *se = getenv("COLI_HY4_MISS_GPU_SHARE");
    ch->dm_share = 0.f;
    ch->dm_ffmt = (int *)calloc((size_t)L, sizeof(int)); ch->dm_ffmtd = (int *)calloc((size_t)L, sizeof(int));
    ch->dm_shon = (unsigned char *)calloc((size_t)L, 1);
    if (!ch->dm_ffmt || !ch->dm_ffmtd || !ch->dm_shon) return 0;
    const float share = se && *se ? (float)atof(se) : 0.55f;
    if (!g_hy4_pin || !(share > 0.f) || !cc_host_put_ready() || !cc_fetch_ready()) return 0;
    size_t sslot = 0;
    int nl = 0;
    for (int l = 0; l < L; l++) {
        if (m->layers[l].is_dense) continue;
        char nm[160];
        snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.0.gate_proj.weight", l);
        const st_tensor *tg = st_find(&m->S, nm);
        snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.0.down_proj.weight", l);
        const st_tensor *td = st_find(&m->S, nm);
        if (!tg || !td || !st_is_ggml(tg->dtype) || !st_is_ggml(td->dtype)) continue;
        const int gt = st_ggml_type(tg->dtype), dt = st_ggml_type(td->dtype);
        if (!cc_moe_block_type(gt) || !cc_moe_block_type(dt)) continue;
        const int64_t rg = gq_row_bytes(gt, lat), rd = gq_row_bytes(dt, I);
        if (rg <= 0 || rd <= 0 || rg % 4 || rd % 4) continue;
        const size_t place = 2 * HY4U_PAD((size_t)I * (size_t)rg) + HY4U_PAD((size_t)lat * (size_t)rd);
        if (place > sslot) sslot = place;
        ch->dm_ffmt[l] = 100 + gt; ch->dm_ffmtd[l] = 100 + dt;
        nl++;
    }
    if (!nl) return 0;
    const int ok = hy4u_res(&ch->dm_tabs, ((size_t)E * sizeof(CcExpert) + 3) / 4, CC_UP) &&
                   hy4u_res(&ch->dm_pfl, 16, CC_UP) && hy4u_res(&ch->dm_y2, (size_t)R * lat, CC_DEV) &&
                   hy4u_res(&ch->dm_stg, ((size_t)HY4U_SHARE_PLACES * sslot + 3) / 4, CC_DEV) && cc_finish() &&
                   (ch->dm_stgd = (const char *)cc_dev_addr(ch->dm_stg)) != NULL;
    if (!ok) {
        fprintf(stderr, "[CUDA] hy4 chain: no memory for the device's share of the misses; the CPU computes them\n");
        return 0;
    }
    memset(cc_ptr(ch->dm_tabs), 0, (size_t)E * sizeof(CcExpert));
    ch->dm_share = share > 1.f ? 1.f : share;
    ch->dm_sslot = sslot;
    const char *sp = getenv("COLI_HY4_MISS_GPU_SPLIT");
    memset(&ch->dm_bal, 0, sizeof ch->dm_bal);
    ch->dm_bal.on = !(sp && !strcmp(sp, "ratio"));
    fprintf(stderr, "[CUDA] hy4 chain: the device takes %.0f%% of a layer's missed experts, copied from the page-locked RAM cache "
                    "(%d layers, %d places of %.2f MB; COLI_HY4_MISS_GPU_SHARE sets it)\n", 100.0 * ch->dm_share, nl, HY4U_SHARE_PLACES,
            sslot / 1e6);
    return 1;
}
/* the share's entries and pinned slots of the layer the device read last, now done with (its next layer reached the
 * host's step, or the step is over) */
static void hy4u_dm_share_clear(Hy4U *ch) {
    CcExpert *t = (CcExpert *)cc_ptr(ch->dm_tabs);
    for (int i = 0; i < ch->dm_shn; i++) {
        if (t) memset(&t[ch->dm_she[i]], 0, sizeof *t);
        if (ch->dm_shs[i] && ch->dm_shs[i]->pin > 0) ch->dm_shs[i]->pin--;
    }
    ch->dm_shn = 0;
}
static int hy4u_dm_setup(Hy4U *ch, Model *m);
static int hy4u_dm_setup(Hy4U *ch, Model *m) {
    if (ch->dm_state) return ch->dm_state > 0;
    ch->dm_state = -1;
    const Cfg *c = &m->c;
    const int L = c->n_layers, E = c->n_routed, KA = c->n_activated, lat = c->routed_latent, I = c->moe_inter;
    const int tier = m->xt_on && xt_cuda() && XT(ready)() && XT(devices)() <= 1;
    if (!hy4_chain_moe_on() || !(tier || g_hy4_pin) || (m->xt_on && !tier) || !cc_moe_ready() ||
        (c->swiglu_limit > 0.0f && !(cc_ink2_caps() & CC_MOE_CLAMP)) || lat % 32 || I % 32 || lat > CC_MOE_DIM_MAX ||
        I > CC_MOE_DIM_MAX) return 0;
    const int R = ch->rows < CC_MOE_FRAME_ROWS ? ch->rows : CC_MOE_FRAME_ROWS;
    ch->dm_on = (unsigned char *)calloc((size_t)L, 1); ch->dm_res = (unsigned char *)calloc((size_t)L * E, 1);
    ch->dm_all = (unsigned char *)calloc((size_t)L, 1);
    ch->dm_fmt = (int *)calloc((size_t)L, sizeof(int)); ch->dm_fmtd = (int *)calloc((size_t)L, sizeof(int));
    ch->dm_hids = (int *)calloc((size_t)L * R * KA, sizeof(int)); ch->dm_miss = (int *)malloc((size_t)L * R * KA * 2 * sizeof(int));
    ch->dm_ent = (uint32_t *)malloc((size_t)E * HY4U_ENT * sizeof(uint32_t)); ch->dm_tabh = (CcExpert *)calloc((size_t)L * E, sizeof(CcExpert));
    const int ok = ch->dm_on && ch->dm_res && ch->dm_all && ch->dm_fmt && ch->dm_fmtd && ch->dm_hids && ch->dm_miss && ch->dm_ent && ch->dm_tabh &&
                   hy4u_res(&ch->dm_tab, ((size_t)L * E * sizeof(CcExpert) + 3) / 4, CC_DEV) &&
                   hy4u_res(&ch->dm_hid, cc_moe_hid_floats(R, KA, lat, I, E), CC_DEV) &&
                   hy4u_res(&ch->dm_y, (size_t)R * lat, CC_DEV) && hy4u_res(&ch->dm_hy, (size_t)R * lat, CC_UP) &&
                   hy4u_res(&ch->dm_dfl, 16, CC_DOWN) && hy4u_res(&ch->dm_hfl, 16, CC_UP) && cc_finish();
    if (!ok) {
        fprintf(stderr, "[CUDA] hy4 chain: no memory for the routed experts in the frame; the host's step\n");
        return 0;
    }
    ch->dm_rows = R;
    ch->dm_state = 1;
    hy4u_dm_share_setup(ch, m);
    if (!tier && ch->dm_share <= 0.f) { ch->dm_state = -1; return 0; }   /* no residents and no share: nothing for the frame */
    return 1;
}
/* the table from the tier's residents, again when its epoch moved (settled first: nothing is in flight); a layer in the
 * frame where its residents share one form the kernel takes. 1: some layer is */
/* the entries the tier changed since the table was read (XT(dev_changes)), each read again and written alone, as
 * vk_dmoe.h's vkc_dmoe_patch: the tier promotes a few experts a token, and reading every layer's table whole for them
 * took 2.3 ms of a 37 ms decode step. 0: read it whole (a layer with no residents gaining one, an error, more changes
 * than the tier logged) */
static int hy4u_dm_patch(Hy4U *ch, Model *m) {
    const Cfg *c = &m->c;
    const int L = c->n_layers, E = c->n_routed;
    if (!ch->dm_chg) ch->dm_chg = (int *)malloc((size_t)L * E * sizeof(int));
    if (!ch->dm_chg) return 0;
    const int n = XT(dev_changes)(ch->dm_epoch, ch->dm_chg, L * E);
    if (n < 0) return 0;
    for (int k = 0; k < n; k++) {
        const int l = ch->dm_chg[k] / E;
        if (l < 0 || l >= L) return 0;
        if (!ch->dm_on[l] && !m->layers[l].is_dense) return 0;
    }
    if (!cc_begin()) return 0;
    for (int k = 0; k < n; k++) {
        const int l = ch->dm_chg[k] / E, e = ch->dm_chg[k] % E;
        if (m->layers[l].is_dense) continue;
        const size_t j = (size_t)l * E + e;
        const int r = XT(dev_entry)(l, e, ch->dm_ent, NULL, NULL, NULL);
        if (r < 0) { cc_submit(1); return 0; }
        CcExpert x;
        memcpy(&x, ch->dm_ent, sizeof x);
        /* on the card in the layer's form: the table's; else the host's */
        const int on = r == 1 && ch->dm_ent[18] == 1u && x.g && !x.host && (int)ch->dm_ent[14] == ch->dm_fmt[l] &&
                       (int)ch->dm_ent[16] == ch->dm_fmtd[l];
        if (!on) memset(&x, 0, sizeof x);
        ch->dm_tabh[j] = x; ch->dm_res[j] = (unsigned char)on;
        if (!cc_write(ch->dm_tab, j * sizeof(CcExpert) / 4, &x, sizeof x)) { cc_submit(1); return 0; }
    }
    if (!cc_submit(1)) return 0;
    ch->dm_patches++; ch->dm_patched += (unsigned long long)n;
    ch->dm_epoch = XT(epoch)();
    return 1;
}
static int hy4u_dm_table(Hy4U *ch, Model *m) {
    const Cfg *c = &m->c;
    const int L = c->n_layers, E = c->n_routed;
    if (!m->xt_on) {   /* no tier: the device's share of the misses alone, on the layers it can stage */
        if (!ch->dm_read) {
            int nl = 0;
            for (int l = 0; l < L; l++) {
                ch->dm_on[l] = ch->dm_shon[l] = ch->dm_ffmt[l] > 0 && !m->layers[l].is_dense;
                ch->dm_fmt[l] = ch->dm_ffmt[l]; ch->dm_fmtd[l] = ch->dm_ffmtd[l];
                nl += ch->dm_on[l];
            }
            if (!cc_begin() || !cc_zero(ch->dm_tab, 0, ((size_t)L * E * sizeof(CcExpert) + 3) / 4) || !cc_submit(1)) { ch->dm_state = -1; return 0; }
            ch->dm_read = 1; ch->dm_reads++;
            fprintf(stderr, "[CUDA] hy4 chain: a decode step's routed experts in the frame on %d layers (no tier: the device's "
                            "share of them from the RAM cache, the CPU the others meanwhile)\n", nl);
        }
        for (int l = 0; l < L; l++) if (ch->dm_on[l]) return 1;
        return 0;
    }
    XT(settle)();
    if (ch->dm_read && (ch->dm_epoch == XT(epoch)() || hy4u_dm_patch(ch, m))) {
        for (int l = 0; l < L; l++) if (ch->dm_on[l]) return 1;
        return 0;
    }
    int any = 0, nl = 0, mixed = 0;
    for (int l = 0; l < L; l++) {
        ch->dm_on[l] = 0;
        memset(ch->dm_res + (size_t)l * E, 0, (size_t)E);
        memset(ch->dm_tabh + (size_t)l * E, 0, (size_t)E * sizeof(CcExpert));
        if (m->layers[l].is_dense) continue;
        const int nres = XT(dev_table)(l, ch->dm_ent);
        if (nres < 0) { ch->dm_state = -1; return 0; }
        uint32_t fg = 0, fd = 0;
        int uni = 1, n = 0;
        for (int e = 0; e < E; e++) {
            const uint32_t *w = ch->dm_ent + (size_t)e * HY4U_ENT;
            CcExpert x;
            memcpy(&x, w, sizeof x);
            if (w[18] != 1u || !x.g || x.host) continue;   /* not on the card: the host's */
            if (!n) { fg = w[14]; fd = w[16]; }
            uni &= w[14] == fg && w[16] == fd;
            ch->dm_tabh[(size_t)l * E + e] = x;
            ch->dm_res[(size_t)l * E + e] = 1;
            n++;
        }
        const int form = n && uni && fg >= 100 && fd >= 100 && cc_moe_block_type((int)fg - 100) && cc_moe_block_type((int)fd - 100);
        mixed += n && !form;
        ch->dm_shon[l] = 0;
        if (!n && ch->dm_share > 0.f && ch->dm_ffmt[l] > 0) {   /* no residents: the device's share of the misses alone */
            ch->dm_on[l] = ch->dm_shon[l] = 1; ch->dm_fmt[l] = ch->dm_ffmt[l]; ch->dm_fmtd[l] = ch->dm_ffmtd[l];
            any = 1; nl++;
            continue;
        }
        if (!form) {   /* the host's step: nothing of it in the table */
            memset(ch->dm_res + (size_t)l * E, 0, (size_t)E);
            memset(ch->dm_tabh + (size_t)l * E, 0, (size_t)E * sizeof(CcExpert));
            continue;
        }
        ch->dm_on[l] = 1; ch->dm_fmt[l] = (int)fg; ch->dm_fmtd[l] = (int)fd;
        ch->dm_shon[l] = ch->dm_share > 0.f && ch->dm_ffmt[l] == (int)fg && ch->dm_ffmtd[l] == (int)fd;
        any = 1; nl++;
    }
    if (!cc_begin() || !cc_write(ch->dm_tab, 0, ch->dm_tabh, (size_t)L * E * sizeof(CcExpert)) || !cc_submit(1)) {
        ch->dm_state = -1;
        return 0;
    }
    ch->dm_epoch = XT(epoch)(); ch->dm_read = 1;
    if (!ch->dm_reads++)
        fprintf(stderr, "[CUDA] hy4 chain: a decode step's routed experts in the frame on %d layers (the tier's residents; "
                        "the host computes the others meanwhile; %d layers with residents in more than one form: the host's step)\n",
                nl, mixed);
    return any;
}
/* the host's share of layer l in the frame: once the device's word says its routes and latent rows are down, the
 * experts the table lacks, their rows up, its word */
static int hy4u_dm_serve(Hy4U *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    const int E = c->n_routed, KA = c->n_activated, lat = c->routed_latent;
    const unsigned v = (unsigned)l + 1;
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    const double t0 = now_s();
    for (unsigned long spin = 0; *dw < v; spin++)
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || now_s() - t0 > 60.0)) {
            fprintf(stderr, "[CUDA] hy4 chain: the device did not reach layer %d's routes in 60 s\n", l);
            return 0;
        }
    const double t1 = now_s();
    const int *ids = (const int *)cc_ptr(ch->dn_route);
    const float *w = (const float *)cc_ptr(ch->dn_route) + (size_t)ch->rows * KA;
    int *hid = ch->dm_hids + (size_t)l * ch->dm_rows * KA;
    for (int i = 0; i < S * KA; i++) {
        const int e = ids[i];
        if (e < 0 || e >= E) { fprintf(stderr, "[CUDA] hy4 chain: layer %d routed a row to no expert\n", l); return 0; }
        m->top_id[i] = hid[i] = e;
        m->top_w[i] = w[i];
        m->taken[i] = ch->dm_res[(size_t)l * E + e];
        if (m->taken[i]) continue;
        ch->dm_pairs++;
        int seen = 0;
        for (int j = 0; j < ch->dm_nmiss && !seen; j++) seen = ch->dm_miss[2 * j] == l && ch->dm_miss[2 * j + 1] == e;
        if (!seen) { ch->dm_miss[2 * ch->dm_nmiss] = l; ch->dm_miss[2 * ch->dm_nmiss + 1] = e; ch->dm_nmiss++; }
    }
    for (int s = 0; s < S; s++) rt_route(l, s, m->top_id + (size_t)s * KA, m->top_w + (size_t)s * KA, KA);
    hy4u_dm_share_clear(ch);   /* the layer before is done */
    double tq = now_s();
    ch->dm_pp[0] += (tq - t1) * 1e3;
    if (ch->dm_shon[l]) {
        /* the plan: the missed experts in routing order, in the RAM cache first; the share's best ranked to the device,
         * the CPU the rest (from the last ranks up) */
        int ue[64], nu = 0;
        for (int i = 0; i < S * KA && nu < 64; i++) {
            if (m->taken[i]) continue;
            int seen = 0;
            for (int j = 0; j < nu && !seen; j++) seen = ue[j] == m->top_id[i];
            if (!seen) ue[nu++] = m->top_id[i];
        }
        if (nu) ecache_prefetch(&m->ecache, &m->S, l, ue, nu);
        { const double t = now_s(); ch->dm_pp[1] += (t - tq) * 1e3; tq = t; }
        int g = hy4u_bal_choose(&ch->dm_bal, nu, (int)((float)nu * ch->dm_share));
        if (g > HY4U_SHARE_PLACES) g = HY4U_SHARE_PLACES;
        CcExpert *t = (CcExpert *)cc_ptr(ch->dm_tabs);
        for (int j = 0; j < nu && ch->dm_shn < g; j++) {
            ExpSlot *sl = ecache_find(&m->ecache, l, ue[j]);
            if (!sl || !sl->locked || sl->gate.gg.block_columns + 100 != (uint32_t)ch->dm_fmt[l] ||
                sl->down.gg.block_columns + 100 != (uint32_t)ch->dm_fmtd[l]) continue;
            const size_t k = (size_t)ch->dm_shn, o = k * ch->dm_sslot, G = HY4U_PAD(sl->gate.nbytes);
            if (!cc_host_put(ch->dm_stg, o, sl->gate.gg_buf, sl->gate.nbytes) || !cc_host_put(ch->dm_stg, o + G, sl->up.gg_buf, sl->up.nbytes) ||
                !cc_host_put(ch->dm_stg, o + 2 * G, sl->down.gg_buf, sl->down.nbytes)) {
                fprintf(stderr, "[CUDA] hy4 chain: layer %d: a copy of expert %d to the device failed (place %zu of %zu bytes, %zu+%zu+%zu)\n",
                        l, ue[j], k, ch->dm_sslot, sl->gate.nbytes, sl->up.nbytes, sl->down.nbytes);
                return 0;
            }
            CcExpert x;
            memset(&x, 0, sizeof x);
            x.g = ch->dm_stgd + o; x.u = ch->dm_stgd + o + G; x.d = ch->dm_stgd + o + 2 * G;
            t[ue[j]] = x;
            sl->pin++;
            ch->dm_she[ch->dm_shn] = ue[j]; ch->dm_shs[ch->dm_shn] = sl; ch->dm_shn++;
            for (int i = 0; i < S * KA; i++) if (m->top_id[i] == ue[j]) { m->taken[i] = 1; ch->dm_gpu_pairs++; }
        }
        ch->dm_share_layers++;
        { const double t = now_s(); ch->dm_pp[2] += (t - tq) * 1e3; tq = t; }
    }
    /* the plan's word behind the copies on their stream: the device computes its share as soon as they are in, while the
     * CPU computes its pairs; then the times to the balance's fits */
    if (ch->dm_shon[l]) {
        __sync_synchronize();   /* the entries (write-combined memory) before the word */
        if (!cc_host_put_word(ch->dm_pfl, 0, v)) { fprintf(stderr, "[CUDA] hy4 chain: layer %d: the plan's word failed\n", l); return 0; }
    }
    const double tc0 = now_s();
    ch->dm_pp[3] += (tc0 - tq) * 1e3;
    hy4_host_misses(m, l, (const float *)cc_ptr(ch->dn_lat), S, KA, m->taken);
    ch->dm_ph[0] += (tc0 - t1) * 1e3; ch->dm_ph[1] += (now_s() - tc0) * 1e3;
    if (ch->dm_shon[l]) {
        float put_ms = 0.f;
        const double tc1 = now_s();
        if (ch->dm_shn && !cc_host_put_wait(&put_ms)) { fprintf(stderr, "[CUDA] hy4 chain: layer %d: the copies to the device failed\n", l); return 0; }
        ch->dm_ph[2] += (now_s() - tc1) * 1e3;
        int nc = 0;
        for (int i = 0; i < S * KA; i++) {
            if (m->taken[i]) continue;
            int first = 1;
            for (int q = 0; q < i && first; q++) first = m->taken[q] || m->top_id[q] != m->top_id[i];
            nc += first;
        }
        if (nc || ch->dm_shn) {
            hy4u_bal_note(&ch->dm_bal, nc, ch->dm_shn, (tc1 - tc0) * 1e3, put_ms);
            if ((++ch->dm_bal.samples & 15u) == 0) hy4u_bal_refit(&ch->dm_bal);
        }
    }
    const double tr0 = now_s();
    memcpy(cc_ptr(ch->dm_hy), m->latent_acc, (size_t)S * lat * sizeof(float));
    __sync_synchronize();   /* the rows (write-combined memory) before the word */
    if (!cc_host_word_skip(ch->dm_layers + 1, "hy4")) ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = v;
    __sync_synchronize();
    const double t2 = now_s();
    ch->dm_layers++; ch->dm_spin_ms += (t1 - t0) * 1e3; ch->dm_host_ms += (t2 - t1) * 1e3; ch->dm_ph[3] += (t2 - tr0) * 1e3;
    return 1;
}
/* after the step, nothing in flight: the tier's books for the layers in the frame, the RAM cache's experts the host
 * computed offered to it (hy4_routed's notes) */
/* The layers whose every expert the table holds (a card that takes the whole model, as a GB10's shared memory does):
 * the device routes, computes and sums them alone in the step's frame, with no word to the host and back and no
 * frame boundary there, as the CUDA engines of GGUF files run a step whose experts are all on the card; the tier's
 * heat is not counted for them (nothing of the layer can be promoted). COLI_HY4_ALONE=0: the host's trip each layer. */
static void hy4u_dm_alone(Hy4U *ch, Model *m) {
    const Cfg *c = &m->c;
    const int E = c->n_routed;
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_HY4_ALONE"); on = !(e && *e == '0'); }
    int every = m->xt_on;
    for (int l = 0; l < c->n_layers; l++) {
        int all = m->xt_on && ch->dm_on[l] && !m->layers[l].is_dense;
        for (int e = 0; all && e < E; e++) all = ch->dm_res[(size_t)l * E + e];
        if (!m->layers[l].is_dense && !all) every = 0;
        ch->dm_all[l] = (unsigned char)(all && on);
    }
    ch->all_res = every;
}
/* every routed expert on the card at the last step (a drafter's verify then brings no host trip) */
static int hy4u_all_resident(void) { return g_hy4u && g_hy4u->ok && g_hy4u->all_res; }
static void hy4u_dm_books(Hy4U *ch, Model *m, int S) {
    const Cfg *c = &m->c;
    hy4u_dm_share_clear(ch);
    hy4_pin_settle();
    if (!m->xt_on) { ch->dm_nmiss = 0; ch->dm_steps++; return; }
    for (int l = 0; l < c->n_layers; l++)
        if (ch->dm_on[l] && !ch->dm_all[l]) XT(dev_count)(l, S, c->n_activated, ch->dm_hids + (size_t)l * ch->dm_rows * c->n_activated);
    for (int j = 0; j < ch->dm_nmiss; j++) {
        const int l = ch->dm_miss[2 * j], e = ch->dm_miss[2 * j + 1];
        ExpSlot *ex = ecache_find(&m->ecache, l, e);
        if (ex) hy4_tier_note(l, e, ex);
    }
    ch->dm_nmiss = 0;
    ch->dm_steps++;
}

/* ---- the forward --------------------------------------------------------------------------------------- */
/* A step's Engram rows (hy4_engram_step: a table bigger than the RAM read from the drive) read while the device runs the
 * layers before the first Engram layer, which waits for the host's word, as the CUDA engines of GGUF files overlap
 * their Engram reads with the step; before, the device waited for the reads before its first frame (2-3 ms a token on
 * a GB10). COLI_HY4_ENGRAM_LATE=0: the reads first. */
static int hy4u_eng_late_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_HY4_ENGRAM_LATE"); on = !(e && *e == '0') && cc_moe_ready(); }
    return on;
}
static int hy4u_eng_now(Hy4U *ch, Model *m, int S, const int *st) {
    if (!ch->eng_due) return 1;
    ch->eng_due = 0;
    const double t = now_s();
    hy4_engram_step(m, S, ch->rows, st + CC_HY4_ST_ROW, (float *)cc_ptr(ch->up_eng));
    __sync_synchronize();   /* the rows (write-combined memory) before the word */
    ((volatile unsigned *)cc_ptr(ch->eng_fl))[0] = 1;
    ch->eng_ms += (now_s() - t) * 1e3;
    return 1;
}
/* a frame on its way; the step's Engram rows after the first (the device's first Engram layer waits for them), before
 * any wait of the host's */
static int hy4u_go(Hy4U *ch, Model *m, int S, const int *st, int wait) {
    if (!ch->eng_due) return cc_submit(wait);
    return cc_submit(0) && hy4u_eng_now(ch, m, S, st) && (!wait || cc_finish());
}
/* S rows at m->pos through every layer on the chain (their streams in m->hc_rows, tok_history and rpos set), the
 * last row's logits into logits_out when asked: 1. 0: not taken or a frame failed, nothing of the host's state
 * changed (the CPU runs the rows; after a failure the chain is off for good). */
static int hy4u_forward(Model *m, int S, float *logits_out) {
    if (!hy4u_setup(m)) return 0;
    Hy4U *ch = g_hy4u;
    if (S < 1 || S > ch->rows) return 0;
    if (ch->dfw > 1 && m->dfly_from >= 0 && S - m->dfly_from > ch->dfw) return 0;
    ch->hr0 = ch->dfw > 1 && m->dfly_from >= 0 ? m->dfly_from : S - 1;
    const Cfg *c = &m->c;
    const int L = c->n_layers, D = c->dim, H = c->hc_mult, KR = c->kv_lora + c->qk_rope, ID = c->idx_head_dim;
    const int kp = c->idx_kpool, KA = c->n_activated, lat = c->routed_latent, pos0 = m->pos;
    const double t0 = now_s();
    double tl = 0;
    if (!cc_ready() || (ch->valid < pos0 && !hy4u_catch_up(ch, m, pos0))) goto lost;
    if (ch->valid > pos0) hy4u_lower(m, pos0);
    /* the step */
    int *st = ch->hst;
    memset(st, 0, (size_t)CC_HY4_ST_ROW * sizeof(int));
    st[CC_HY4_ST_POS0] = pos0;
    st[1] = S;
    st[CC_HY4_ST_P0] = ch->pooled;
    st[CC_HY4_ST_NP] = (pos0 + S) / kp - ch->pooled;
    for (int s = 0; s < S; s++) {
        const int t = pos0 + s, tok = m->tok_history[t];
        int *r = st + CC_HY4_ST_ROW + 4 * s;
        memcpy(r, m->rpos[t], 3 * sizeof(int));
        r[3] = (c->engram_pad_token >= 0 && tok == c->engram_pad_token) || tok == c->image_token_id;
    }
    ch->eng_due = 0;
    if (ch->neng && ch->eng_fl) {   /* the rows read once the step's first frame is on its way (hy4u_go) */
        ((volatile unsigned *)cc_ptr(ch->eng_fl))[0] = 0;
        cc_host_wait_arm(ch->eng_fl);
        ch->eng_due = 1;
    } else if (ch->neng) hy4_engram_step(m, S, ch->rows, st + CC_HY4_ST_ROW, (float *)cc_ptr(ch->up_eng));
    /* the routed experts in the frame for a short step (the words from zero: each layer's is its index + 1, so a
     * recorded frame's stay right) */
    Hy4Place hpl;   /* the step's thread on the core the CPU experts' pool left it, for the step (hy4_pool.h) */
    hpl.ok = 0;
    ch->dm_step = 0;
    ch->dm_step = S <= CC_MOE_FRAME_ROWS && hy4u_dm_setup(ch, m) && S <= ch->dm_rows && hy4u_dm_table(ch, m);
    if (ch->dm_step) hy4u_dm_alone(ch, m);
    if (ch->dm_step) {
        ((volatile unsigned *)cc_ptr(ch->dm_dfl))[0] = 0;
        ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = 0;
        cc_host_wait_arm(ch->dm_hfl);
        if (ch->dm_pfl) { ((volatile unsigned *)cc_ptr(ch->dm_pfl))[0] = 0; cc_host_wait_arm(ch->dm_pfl); }
        ch->dm_nmiss = 0;
        g_hy4_busy = ch->dm_pfl != NULL;   /* the RAM cache's fills leave locking to the step's end (hy4_slot_pin) */
        if (g_hy4_pool) (void)hy4p_pin(g_hy4_pool->host_cpu, &hpl);
        __sync_synchronize();
    }
    const CcHy4Put prp = {S, 4, 0, CC_HY4_ST_ROW, 4, 0, 4, 0};
    int ok = cc_begin() && cc_write(ch->st, 0, st, ((size_t)CC_HY4_ST_ROW + 4 * (size_t)S) * sizeof(int)) &&
             cc_write(ch->xs, 0, m->hc_rows, (size_t)S * H * D * sizeof(float)) && cc_hy4_put(ch->st, ch->st, ch->rp, &prp);
    ch->prep_ms += (now_s() - t0) * 1e3;
    int pending = -1, serve = -1;   /* serve: the layer in the frame whose host share is owed, after the next is recorded */
    for (int l = 0; l < L && ok; l++) {
        const Layer *ly = &m->layers[l];
        ok = hy4u_frame(ch, m, l, pending, S);
        pending = -1;
        /* a step of more rows runs its frames op by op: the Engram rows read now, not after the last layer, or the
         * launches queued behind the device's wait for them fill the queue and hold the host that owes them */
        if (ok && ch->eng_due && (S > 1 || !ch->graphs)) ok = hy4u_go(ch, m, S, st, 0) && cc_begin();
        if (!ok || ly->is_dense) continue;
        if (hy4u_dm_layer_on(ch, l) && ch->dm_all[l]) {   /* the device's alone: recorded on, no host trip */
            if (serve >= 0) {
                const double tw = now_s();
                ok = hy4u_go(ch, m, S, st, 0) && hy4u_dm_serve(ch, m, serve, S) && cc_begin();
                ch->host_ms += (now_s() - tw) * 1e3;
                serve = -1;
            }
            ch->dm_alone++;
            pending = l;
            continue;
        }
        if (hy4u_dm_layer_on(ch, l)) {
            const double tw = now_s();
            ok = hy4u_go(ch, m, S, st, 0) && (serve < 0 || hy4u_dm_serve(ch, m, serve, S)) && cc_begin();
            ch->host_ms += (now_s() - tw) * 1e3;
            serve = l; pending = l;
            continue;
        }
        if (serve >= 0) {   /* the device waits for it before this layer's frame */
            ok = hy4u_go(ch, m, S, st, 0) && hy4u_dm_serve(ch, m, serve, S) && cc_begin();
            serve = -1;
            if (!ok) break;
        }
        const double tw = now_s();
        /* a prompt chunk: while the frame runs, the tier reads the cold experts this layer will likely stream */
        ok = hy4u_go(ch, m, S, st, S == 1 || ch->dm_step);   /* the tier may move residents the frames in flight read */
        if (ok && S > 1) { XT(stream_prefetch)(l, S); ok = cc_finish(); }
        if (!ok) break;
        const double th = now_s();
        ch->wait_ms += (th - tw) * 1e3;
        const int *ids = (const int *)cc_ptr(ch->dn_route);
        const float *w = (const float *)cc_ptr(ch->dn_route) + (size_t)ch->rows * KA;
        for (int i = 0; i < S * KA; i++) {
            if (ids[i] < 0 || ids[i] >= c->n_routed) { ok = 0; break; }
            m->top_id[i] = ids[i];
            m->top_w[i] = w[i];
        }
        if (!ok) { fprintf(stderr, "[CUDA] hy4 chain: layer %d routed a row to no expert\n", l); break; }
        for (int s = 0; s < S; s++) rt_route(l, s, m->top_id + (size_t)s * KA, m->top_w + (size_t)s * KA, KA);
        /* A: the shared expert, beside the host's routed experts */
        ok = cc_begin() && hy4u_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S) && hy4u_go(ch, m, S, st, 0);
        hy4_routed(m, l, (const float *)cc_ptr(ch->dn_lat), S, KA);
        memcpy(cc_ptr(ch->up_routed), m->latent_acc, (size_t)S * lat * sizeof(float));
        /* the tier's batch may have moved residents: the later layers in the frame read the table again */
        if (ok && ch->dm_step && m->xt_on && XT(epoch)() != ch->dm_epoch) ok = hy4u_dm_table(ch, m) || !cc_lost();
        ch->host_ms += (now_s() - th) * 1e3;
        ok = ok && cc_begin();
        pending = l;
    }
    if (ok && pending >= 0) ok = hy4u_join(ch, m, pending, S);
    const int nh = S - ch->hr0, want_dfly = ch->dfw > 1 && m->dfly_from >= 0;   /* the rows with a head */
    if (ok && (logits_out || want_dfly)) {
        const CcHy4Hc hp = {nh, H, D, 1, ch->hr0 * H * D, H * D, ch->head_fn, ch->head_sc, ch->head_b, 0, D, 0, ch->onorm,
                            c->rms_norm_eps, c->hc_eps, c->hc_magnitude, c->rms_norm_eps};
        ok = cc_hy4_hc(ch->xs, ch->prm, ch->nrm, NULL, ch->hcp, &hp) && cc_matmul(hy4u_t(&m->lm_head), ch->nrm, 0, ch->lgt, 0, nh) &&
             cc_copy(ch->dn_logits, 0, ch->lgt, 0, (size_t)nh * c->vocab) &&
             (!want_dfly || cc_copy(ch->dn_hid, 0, ch->nrm, 0, (size_t)nh * D));
    }
    tl = now_s();
    if (ok && serve >= 0) ok = hy4u_go(ch, m, S, st, 0) && hy4u_dm_serve(ch, m, serve, S) && cc_begin();
    ok = ok && hy4u_go(ch, m, S, st, 1);
    g_hy4_busy = 0;
    hy4p_unpin(&hpl);
    if (ok && ch->eng_fl && cc_host_wait_gave_up(ch->eng_fl, "hy4")) ok = 0;
    if (ok && ch->dm_step && (cc_host_wait_gave_up(ch->dm_hfl, "hy4") || (ch->dm_pfl && cc_host_wait_gave_up(ch->dm_pfl, "hy4")))) ok = 0;
    if (!ok) goto lost;
    if (ch->dm_step) hy4u_dm_books(ch, m, S);
    /* the step's rows into the host's caches, canonical */
    {
        const float *kv = (const float *)cc_ptr(ch->dn_kv), *vg = (const float *)cc_ptr(ch->dn_vg);
        for (int l = 0; l < L; l++) {
            Layer *ly = &m->layers[l];
            for (int s = 0; s < S; s++) {
                const int t = pos0 + s, slot = ly->is_swa ? t % ly->kv_cap : t;
                memcpy(ly->kv_cache + (size_t)slot * KR, kv + ((size_t)l * ch->rows + s) * KR, (size_t)KR * sizeof(float));
            }
            if (!ly->has_indexer) continue;
            const float *v = vg + (size_t)ch->L[l].sp * 2 * ch->rows * ID, *g = v + (size_t)ch->rows * ID;
            for (int s = 0; s < S; s++) {
                float *dst = ly->idx_vg + (size_t)(pos0 + s) * 2 * ID;
                memcpy(dst, v + (size_t)s * ID, (size_t)ID * sizeof(float));
                memcpy(dst + ID, g + (size_t)s * ID, (size_t)ID * sizeof(float));
            }
        }
    }
    if (logits_out) memcpy(logits_out, (const float *)cc_ptr(ch->dn_logits) + (size_t)(nh - 1) * c->vocab, (size_t)c->vocab * sizeof(float));
    if (want_dfly) {   /* the drafter's rows from dfly_from: hidden states (after the output norm), logits, the choices */
        memcpy(m->dfly_hidden, cc_ptr(ch->dn_hid), (size_t)nh * D * sizeof(float));
        if (ch->hr0 == 0) memcpy(m->dfly_logits, cc_ptr(ch->dn_logits), (size_t)nh * c->vocab * sizeof(float));
        const int nl = m->dfly->cfg.n_layer, *sel = (const int *)cc_ptr(ch->dn_sel);
        for (int di = 0; di < nl; di++)
            for (int r = 0; r < nh; r++) {
                const int *li = sel + ((size_t)di * ch->dfw + r) * (ch->lcap + 1);
                const int cnt = li[0] < 0 ? 0 : li[0], n = cnt < m->att_cap ? cnt : m->att_cap;
                memcpy(m->dfly_sel + ((size_t)di * HY4_DFLY_W + r) * (size_t)m->att_cap, li + 1 + (cnt - n), (size_t)n * sizeof(int));
                m->dfly_sel_n[(size_t)di * HY4_DFLY_W + r] = n;
            }
        m->dfly_dev = 1;
    }
    ch->valid = pos0 + S;
    ch->pooled = (pos0 + S) / kp;
    ch->steps++;
    {
        const double te = now_s();
        ch->last_ms += (te - tl) * 1e3;
        ch->step_ms += (te - t0) * 1e3;
        if (S == 1) { ch->dec_steps++; ch->dec_ms += (te - t0) * 1e3; }
    }
    return 1;
lost:
    cc_finish();
    ch->failed = 1;
    fprintf(stderr, "[CUDA] hy4 chain: a frame failed at position %d: the CPU's layers from here on\n", pos0);
    g_hy4u_off = 1;
    return 0;
}
/* the drafter's weights and buffers on the card, at its first round: 1, or 0 (the host's rounds from then on) */
/* a drafter's Q8_0 matrix to IQ4_NL for the card, as the CUDA engines of GGUF files load it: 18 bytes a block of 32 in
 * place of 34, so a round reads about half the weights. Each block's codes the nearest of the 16 levels to its int8
 * weights (those scaled to the level 127 first when the block's largest is not 127), the scale the least squares'
 * (sum q c / sum c^2 times the Q8_0 scale); the rank-128 correction's down and out stay Q8_0 */
static const signed char hy4u_nl_lv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static unsigned char hy4u_nl_near(float v) {
    int best = 0;
    float bd = fabsf(v - (float)hy4u_nl_lv[0]);
    for (int k = 1; k < 16; k++) { const float dd = fabsf(v - (float)hy4u_nl_lv[k]); if (dd < bd) { bd = dd; best = k; } }
    return (unsigned char)best;
}
static void hy4u_q8_to_nl(const unsigned char *src, unsigned char *dst, size_t nb) {
    unsigned char lut[512];   /* the nearest level to (i - 256) / 2: exact for a block whose peak is 127 */
    for (int i = 0; i < 512; i++) lut[i] = hy4u_nl_near((float)(i - 256) * 0.5f);
    #pragma omp parallel for schedule(static)
    for (long b = 0; b < (long)nb; b++) {
        const unsigned char *s = src + (size_t)b * 34;
        unsigned char *o = dst + (size_t)b * 18;
        const uint16_t dh = (uint16_t)(s[0] | (s[1] << 8));
        const signed char *q = (const signed char *)(s + 2);
        int lo = 0, hi = 0;
        for (int i = 0; i < 32; i++) { if (q[i] < lo) lo = q[i]; if (q[i] > hi) hi = q[i]; }
        const int mx = hi > -lo ? hi : -lo;
        const float d = gq_f16(dh);
        if (!(dh & 0x7FFF) || mx == 0 || !isfinite(d)) { memset(o, 0, 18); continue; }
        /* the peak to the level -127 (the table's widest): the sign flips where the peak is positive */
        const int qmax = hi >= -lo ? hi : lo;
        const float sc = -127.0f / (float)qmax;
        long num = 0, den = 0;
        for (int j = 0; j < 16; j++) {
            const int i0 = (int)lrintf((float)q[j] * sc * 2.0f) + 256, i1 = (int)lrintf((float)q[j + 16] * sc * 2.0f) + 256;
            const unsigned char k0 = lut[i0 < 0 ? 0 : i0 > 511 ? 511 : i0], k1 = lut[i1 < 0 ? 0 : i1 > 511 ? 511 : i1];
            o[2 + j] = (unsigned char)(k0 | (k1 << 4));
            num += (long)q[j] * hy4u_nl_lv[k0] + (long)q[j + 16] * hy4u_nl_lv[k1];
            den += (long)hy4u_nl_lv[k0] * hy4u_nl_lv[k0] + (long)hy4u_nl_lv[k1] * hy4u_nl_lv[k1];
        }
        const uint16_t h = hy4_f32_f16(d * (den > 0 ? (float)num / (float)den : 0.0f));
        o[0] = (unsigned char)(h & 0xFF); o[1] = (unsigned char)(h >> 8);
    }
}
static ColiCudaTensor *hy4u_dt_as(const Hy4DflyMat *w, int dev, int slim) {
    ColiCudaTensor *t = NULL;
    if (!w->data) return NULL;
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_DFLY_SLIM"); on = !(e && *e == '0'); }
    if (slim && on && w->type == GQ_Q8_0 && w->ne[0] % 32 == 0) {
        const size_t nb = (size_t)w->ne[0] / 32 * (size_t)w->ne[1];
        unsigned char *buf = (unsigned char *)malloc(nb * 18);
        if (buf) {
            hy4u_q8_to_nl((const unsigned char *)w->data, buf, nb);
            const int r = coli_cuda_tensor_upload_g(&t, buf, NULL, 100 + GQ_IQ4_NL, (int)w->ne[0], (int)w->ne[1], dev, 0);
            free(buf);
            if (r) return t;
            t = NULL;
        }
    }
    const int fmt = w->type == GQ_F32 ? 0 : w->type == GQ_BF16 ? 9 : 100 + w->type;
    return coli_cuda_tensor_upload_g(&t, w->data, NULL, fmt, (int)w->ne[0], (int)w->ne[1], dev, 0) ? t : NULL;
}
static ColiCudaTensor *hy4u_dt(const Hy4DflyMat *w, int dev) { return hy4u_dt_as(w, dev, 1); }
static int dl0_bad(const Hy4DflyModel *d, int H, int K, int Q, int V) {   /* wk_b [Q, K, H], wv_b [K, V, H] */
    const Hy4DflyLayer *l = &d->layers[0];
    return l->wk_b.ne[0] != Q || l->wk_b.ne[1] != K || l->wk_b.ne[2] != H || l->wv_b.ne[0] != K || l->wv_b.ne[1] != V || l->wv_b.ne[2] != H;
}
static int hy4u_dd_up(Hy4U *ch, Model *m) {
    Hy4UDraft *dd = ch->dd;
    if (dd->ok) return dd->ok > 0;
    dd->ok = -1;
    const Hy4DflyModel *d = m->dfly;
    const Hy4DflyConfig *dc = &d->cfg;
    const Cfg *c = &m->c;
    const int D = c->dim, H = dc->n_head, Q = dc->n_nope, R = dc->n_rot, K = dc->n_lora_kv, V = dc->n_embd_head_v_mla, KR = K + R;
    const int W = HY4_DFLY_W, F = dc->n_ff, C = dc->hidden_correction_length, RL = dc->lc_rank, VO = c->vocab, dev = m->cu_dev;
    if (!ch->q8 || Q != c->qk_nope || R != c->qk_rope || K != c->kv_lora || V != c->v_dim || Q % 32 || K % 32 ||
        dc->n_embd_head_k_mla != c->qk_dim || !m->lm_head.cu) return 0;
    for (int i = 0; i < dc->n_layer; i++) if (m->layers[dc->target_kv_layers[i]].n_head != H) return 0;
    int ok = 1;
    const char *why = "a layer's matrices";
    if (dl0_bad(d, H, K, Q, V)) return 0;
    float *row = (float *)malloc((size_t)(K > Q ? K : Q) * sizeof(float));
    const size_t wb = (size_t)H * K * (Q / 32) * 34 + (size_t)H * V * (K / 32) * 34;
    uint8_t *w = (uint8_t *)malloc(wb);
    ok = row && w;
    for (int i = 0; ok && i < dc->n_layer; i++) {
        const Hy4DflyLayer *dl = &d->layers[i];
        Hy4UDLayer *u = &dd->L[i];
        u->wq_a = hy4u_dt(&dl->wq_a, dev); u->wq_b = hy4u_dt(&dl->wq_b, dev); u->wkv = hy4u_dt(&dl->wkv_a_mqa, dev);
        u->gate = hy4u_dt(&dl->wqkv_gate, dev); u->wo = hy4u_dt(&dl->wo, dev);
        u->fg = hy4u_dt(&dl->ffn_gate, dev); u->fu = hy4u_dt(&dl->ffn_up, dev); u->fd = hy4u_dt(&dl->ffn_down, dev);
        ok = u->wq_a && u->wq_b && u->wkv && u->gate && u->wo && u->fg && u->fu && u->fd;
        /* wk_b as [H][K] rows of Q, wv_b as [H][V] rows of K, Q8_0 blocks of 34 bytes (hy4_cu_q8_init's layout) */
        uint8_t *wk = w, *wv = w + (size_t)H * K * (Q / 32) * 34;
        for (int h = 0; ok && h < H; h++) {
            for (int k = 0; ok && k < K; k++) {
                ok = gq_dequant_row(dl->wk_b.type, dl->wk_b.data + ((size_t)h * K + k) * (size_t)gq_row_bytes(dl->wk_b.type, Q), row, Q) == 0;
                hy4_q8_blk(row, Q, wk + ((size_t)h * K + k) * (Q / 32) * 34);
            }
            for (int v = 0; ok && v < V; v++) {
                ok = gq_dequant_row(dl->wv_b.type, dl->wv_b.data + ((size_t)h * V + v) * (size_t)gq_row_bytes(dl->wv_b.type, K), row, K) == 0;
                hy4_q8_blk(row, K, wv + ((size_t)h * V + v) * (K / 32) * 34);
            }
        }
        u->wq8 = ok ? coli_cuda_pipe_alloc(dev, wb) : NULL;
        u->sinks = ok ? (float *)coli_cuda_pipe_alloc(dev, (size_t)H * sizeof(float)) : NULL;
        ok = u->wq8 && u->sinks && coli_cuda_pipe_upload(dev, u->wq8, w, wb) &&
             coli_cuda_pipe_upload(dev, u->sinks, dl->attn_sinks, (size_t)H * sizeof(float));
    }
    free(w); free(row);
    dd->lcap = ch->lcap + W;
    dd->l_row = dd->lcap + 1;
    const CcHy4Attn ap = {W, W, H, Q, R, V, K, 0, 0, dd->lcap, dd->l_row, 0, 0, 0, 0, 0.f};
    if (ok) {
        why = "the fusion's or the correction's matrices, or a buffer";
        dd->eh = hy4u_dt(&d->dfly_fusion_eh, dev); dd->cg = hy4u_dt(&d->dfly_correction_gate, dev);
        dd->cu = hy4u_dt(&d->dfly_correction_up, dev); dd->cd = hy4u_dt_as(&d->dfly_correction_down, dev, 0);
        dd->co = hy4u_dt_as(&d->dfly_lc_out, dev, 0);
        ok = dd->eh && dd->cg && dd->cu && dd->cd && dd->co &&
             hy4u_res(&dd->x, (size_t)W * D, CC_DEV) && hy4u_res(&dd->u, (size_t)W * D, CC_DEV) &&
             hy4u_res(&dd->qa, (size_t)W * dc->n_lora_q, CC_DEV) && hy4u_res(&dd->q, (size_t)W * H * (Q + R), CC_DEV) &&
             hy4u_res(&dd->kva, (size_t)W * KR, CC_DEV) && hy4u_res(&dd->att, (size_t)W * H * V, CC_DEV) &&
             hy4u_res(&dd->gt, (size_t)W * H * V, CC_DEV) && hy4u_res(&dd->br, (size_t)W * D, CC_DEV) &&
             hy4u_res(&dd->fg, (size_t)W * F, CC_DEV) && hy4u_res(&dd->fu, (size_t)W * F, CC_DEV) && hy4u_res(&dd->fh, (size_t)W * F, CC_DEV) &&
             hy4u_res(&dd->hd, (size_t)W * D, CC_DEV) && hy4u_res(&dd->lg, (size_t)W * VO, CC_DEV) &&
             hy4u_res(&dd->fin, (size_t)2 * D, CC_UP) && hy4u_res(&dd->dl, D, CC_DEV) && hy4u_res(&dd->cin, (size_t)2 * D, CC_UP) &&
             hy4u_res(&dd->cgs, C, CC_DEV) && hy4u_res(&dd->cus, C, CC_DEV) && hy4u_res(&dd->lc, RL, CC_DEV) &&
             hy4u_res(&dd->lo, VO, CC_DEV) && hy4u_res(&dd->scr, cc_hy4_attq_floats(&ap), CC_DEV) &&
             hy4u_res(&dd->hd_dn, (size_t)W * D, CC_DOWN) && hy4u_res(&dd->lc_dn, RL, CC_DOWN) && hy4u_res(&dd->lo_dn, VO, CC_DOWN);
        for (int i = 0; ok && i < dc->n_layer; i++) ok = hy4u_res(&dd->L[i].list, (size_t)W * dd->l_row, CC_UP);
    }
    dd->emask = (float *)malloc((size_t)D * sizeof(float)); dd->h = (float *)malloc((size_t)W * D * sizeof(float));
    dd->cinh = (float *)malloc((size_t)2 * D * sizeof(float)); dd->e = (float *)malloc((size_t)D * sizeof(float));
    dd->lh = (int *)malloc((size_t)W * dd->l_row * sizeof(int)); dd->xh = (float *)malloc((size_t)W * D * sizeof(float));
    ok = ok && dd->emask && dd->h && dd->cinh && dd->e && dd->lh && dd->xh && cc_finish();
    if (ok) mat_get_row(dd->emask, &m->tok_embd, dc->mask_token_id);
    dd->ok = ok ? 1 : -1;
    if (ok) fprintf(stderr, "[CUDA] hy4 chain: the DFly drafter's rounds on the card\n");
    else fprintf(stderr, "[CUDA] hy4 chain: the DFly drafter's rounds on the host (%s did not go up)\n", why);
    return ok;
}
/* A round on the chain: drafts after `last` (at m->pos) from the verify row `row`'s hidden state and choices, as
 * hy4_dfly_draft_with_ctx's schema v2 computes them. How many (0..k), or -1: the host's round. */
static int hy4u_draft(Model *m, int last, int row, int k, int32_t *out, float *conf) {
    Hy4U *ch = g_hy4u;
    if (!ch || !ch->ok || ch->failed || !ch->dd || !hy4u_dd_up(ch, m)) return -1;
    Hy4UDraft *dd = ch->dd;
    const Hy4DflyModel *d = m->dfly;
    const Hy4DflyConfig *dc = &d->cfg;
    const Cfg *c = &m->c;
    const int D = c->dim, H = dc->n_head, Q = dc->n_nope, R = dc->n_rot, K = dc->n_lora_kv, V = dc->n_embd_head_v_mla, KR = K + R;
    const int F = dc->n_ff, C = dc->hidden_correction_length, RL = dc->lc_rank, VO = c->vocab, QL = dc->n_lora_q;
    const float eps = dc->norm_rms_eps;
    if (k > dc->lc_slots) k = dc->lc_slots;
    if (k < 1 || k > HY4_DFLY_W - 1) return 0;
    const int W = k, a = m->pos, f = ch->fsp, s1 = c->mrope[1], s2 = c->mrope[2];
    const double t0 = now_s();
    /* the step state: the block's positions (text: the next rope position on all three axes) */
    int *st = ch->hst;
    memset(st, 0, ((size_t)CC_HY4_ST_ROW + 4 * (size_t)W) * sizeof(int));
    st[CC_HY4_ST_POS0] = a; st[1] = W;
    for (int j = 0; j < W; j++) { int *r = st + CC_HY4_ST_ROW + 4 * j; r[0] = r[1] = r[2] = m->rnext + j; }
    /* the rows: the anchor's embedding and the mask's; the fusion's input [enorm(e0); hnorm(h)] */
    float *x = dd->xh, *fin = (float *)cc_ptr(dd->fin);
    mat_get_row(x, &m->tok_embd, last);
    for (int j = 1; j < W; j++) memcpy(x + (size_t)j * D, dd->emask, (size_t)D * sizeof(float));
    hy4_dfly_rms_norm(fin, x, d->dfly_fusion_enorm, D, eps);
    hy4_dfly_rms_norm(fin + D, m->dfly_hidden + (size_t)row * D, d->dfly_fusion_hnorm, D, eps);
    memcpy(dd->e, x, (size_t)D * sizeof(float));
    /* each layer's list: the target layer's choice for the row before the anchor, then the block's rows */
    int ok = cc_begin() && cc_write(ch->st, 0, st, ((size_t)CC_HY4_ST_ROW + 4 * (size_t)W) * sizeof(int)) &&
             cc_write(dd->x, 0, x, (size_t)W * D * sizeof(float));
    for (int i = 0; ok && i < dc->n_layer; i++) {
        const int n = m->dfly_sel_n[(size_t)i * HY4_DFLY_W + row], *pl = m->dfly_sel + ((size_t)i * HY4_DFLY_W + row) * (size_t)m->att_cap;
        int *lh = (int *)cc_ptr(dd->L[i].list);
        for (int j = 0; j < W; j++) {
            int *li = lh + (size_t)j * dd->l_row;
            li[0] = n + j + 1;
            memcpy(li + 1, pl, (size_t)n * sizeof(int));
            for (int t = 0; t <= j; t++) li[1 + n + t] = a + t;
        }
    }
    ok = ok && cc_matmul(dd->eh, dd->fin, 0, dd->dl, 0, 1);
    for (int j = 0; ok && j < W && j < 3; j++) {   /* fuse012: x[j] += delta * gate_j */
        const CcEw ga = {CC_EW_GATE_ADD, D, D, 0, 0, 0, j * D, j * D, 0, 0, dd->g[j], 1.f};
        ok = cc_ew(dd->x, dd->x, dd->dl, NULL, ch->prm, &ga);
    }
    const CcEw add = {CC_EW_ADD, W * D, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    const CcEw sg = {CC_EW_SIGMUL, W * H * V, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    const CcEw sw = {CC_EW_SWIGLU, W * F, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    for (int i = 0; ok && i < dc->n_layer; i++) {
        const Hy4UDLayer *u = &dd->L[i];
        const Layer *ty = &m->layers[dc->target_kv_layers[i]];
        const CcHy4Kv kv = {W, K, R, 0, 0, KR, u->kn, f, s1, s2, 0, 0, KR, eps};
        const CcHy4Rope qr = {W, H, 0, 0, H * (Q + R), Q + R, Q, R, f, s1, s2};
        const CcHy4Attn ap = {W, W, H, Q, R, V, K, 0, 0, dd->lcap, dd->l_row, 0, H * (Q + R), 0, H * V, 1.0f / sqrtf((float)dc->n_embd_head_k_mla)};
        ok = cc_copy(dd->u, 0, dd->x, 0, (size_t)W * D) && hy4u_norm(ch, dd->u, u->an, W, D, eps) &&
             cc_matmul(u->wq_a, dd->u, 0, dd->qa, 0, W) && hy4u_norm(ch, dd->qa, u->qn, W, QL, eps) &&
             cc_matmul(u->wq_b, dd->qa, 0, dd->q, 0, W) && cc_matmul(u->wkv, dd->u, 0, dd->kva, 0, W) &&
             cc_hy4_kvq(dd->kva, ch->prm, ch->st, ty->cu_kq, ty->cu_kpe, NULL, NULL, &kv) && cc_hy4_rope(dd->q, ch->prm, ch->st, &qr) &&
             cc_hy4_attq(dd->q, u->wq8, ty->cu_kq, ty->cu_kpe, NULL, u->sinks, ch->st, u->list, dd->scr, dd->att, &ap) &&
             cc_matmul(u->gate, dd->u, 0, dd->gt, 0, W) && cc_ew(dd->att, dd->att, dd->gt, NULL, NULL, &sg) &&
             cc_matmul(u->wo, dd->att, 0, dd->br, 0, W) && hy4u_norm(ch, dd->br, u->apn, W, D, eps) &&
             cc_ew(dd->x, dd->x, dd->br, NULL, NULL, &add) &&
             cc_copy(dd->u, 0, dd->x, 0, (size_t)W * D) && hy4u_norm(ch, dd->u, u->fn, W, D, eps) &&
             cc_matmul(u->fg, dd->u, 0, dd->fg, 0, W) && cc_matmul(u->fu, dd->u, 0, dd->fu, 0, W) &&
             cc_ew(dd->fh, dd->fg, dd->fu, NULL, NULL, &sw) && cc_matmul(u->fd, dd->fh, 0, dd->br, 0, W) &&
             cc_ew(dd->x, dd->x, dd->br, NULL, NULL, &add);
    }
    ok = ok && cc_copy(dd->hd, 0, dd->x, 0, (size_t)W * D) && hy4u_norm(ch, dd->hd, dd->onorm, W, D, eps) &&
         cc_matmul(hy4u_t(&m->lm_head), dd->hd, 0, dd->lg, 0, W) && cc_copy(dd->hd_dn, 0, dd->hd, 0, (size_t)W * D) && cc_submit(1);
    if (ok) memcpy(dd->h, cc_ptr(dd->hd_dn), (size_t)W * D * sizeof(float));
    /* each slot in turn: its correction reads the draft before it */
    int nd = 0;
    const CcEw swc = {CC_EW_SWIGLU, C, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    for (int j = 0; ok && j < k; j++) {
        const float *hj = dd->h + (size_t)j * D;
        float *cin = (float *)cc_ptr(dd->cin);
        hy4_dfly_rms_norm(cin, hj, d->dfly_correction_hnorm, D, eps);
        hy4_dfly_rms_norm(cin + D, dd->e, d->dfly_correction_enorm, D, eps);
        const float sc = d->dfly_lc_scale[j < dc->lc_slots ? j : dc->lc_slots - 1];
        const CcEw scl = {CC_EW_SCALE, RL, 0, 0, 0, 0, 0, 0, 0, 0, 0, sc};
        const CcEw al = {CC_EW_ADD, VO, 0, 0, 0, 0, 0, 0, (int)((size_t)j * VO), 0, 0, 1.f};
        ok = cc_begin() && cc_matmul(dd->cg, dd->cin, 0, dd->cgs, 0, 1) && cc_matmul(dd->cu, dd->cin, 0, dd->cus, 0, 1) &&
             cc_ew(dd->cgs, dd->cgs, dd->cus, NULL, NULL, &swc) && cc_matmul(dd->cd, dd->cgs, 0, dd->lc, 0, 1) &&
             cc_ew(dd->lc, dd->lc, NULL, NULL, NULL, &scl) && cc_matmul(dd->co, dd->lc, 0, dd->lo, 0, 1) &&
             cc_ew(dd->lo, dd->lo, dd->lg, NULL, NULL, &al) && cc_copy(dd->lo_dn, 0, dd->lo, 0, (size_t)VO) &&
             cc_copy(dd->lc_dn, 0, dd->lc, 0, (size_t)RL) && cc_submit(1);
        if (!ok) break;
        const float *lg = (const float *)cc_ptr(dd->lo_dn), *lc = (const float *)cc_ptr(dd->lc_dn);
        if (conf) {
            double acc = (double)d->dfly_confidence_b;
            for (int i = 0; i < D; i++) acc += (double)d->dfly_confidence[i] * (double)hj[i];
            if (dc->conf_dim > D) for (int i = 0; i < RL; i++) acc += (double)d->dfly_confidence[D + i] * (double)lc[i];
            conf[j] = hy4_dfly_sigmoidf((float)acc);
        }
        int finite = 1;
        const int32_t tok = hy4_dfly_argmax_f32(lg, VO, &finite);
        if (!finite || tok < 0 || tok >= VO) break;
        out[nd++] = tok;
        if (j + 1 < k) mat_get_row(dd->e, &m->tok_embd, tok);
    }
    if (!ok) {
        cc_finish();
        fprintf(stderr, "[CUDA] hy4 chain: a DFly round failed on the card; the host's rounds from here on\n");
        dd->ok = -1;
        return -1;
    }
    dd->ms += (now_s() - t0) * 1e3;
    dd->rounds++;
    return nd;
}
static void hy4u_release(Model *m) {
    if (!g_hy4u) return;
    cc_finish();
    hy4u_free(g_hy4u, m);
    free(g_hy4u);
    g_hy4u = NULL;
}
static void hy4u_report(void) {
    const Hy4U *ch = g_hy4u;
    if (!ch || !ch->ok || !ch->steps) return;
    fprintf(stderr, "[CUDA] hy4 chain: %llu steps (%.0f ms), %llu graphs recorded and %llu replayed; %.0f ms waiting for the "
                    "MoE layers' frames, %.0f ms on the host's experts, %.0f ms preparing, %.0f ms on the last frame; %llu decode steps "
                    "of %.1f ms\n", ch->steps, ch->step_ms, ch->captures, ch->replays, ch->wait_ms, ch->host_ms, ch->prep_ms, ch->last_ms,
            ch->dec_steps, ch->dec_steps ? ch->dec_ms / ch->dec_steps : 0.0);
    fprintf(stderr, "[CUDA] hy4 chain: the host's experts: %.0f ms the tier's issue, %.0f ms the RAM cache's misses, %.0f ms the CPU's "
                    "experts, %.0f ms waiting for the tier, %.0f ms the notes and the sums\n", 1e3 * g_hy4_rt[0], 1e3 * g_hy4_rt[1],
            1e3 * g_hy4_rt[2], 1e3 * g_hy4_rt[3], 1e3 * g_hy4_rt[4]);
    if (g_hy4_cx[0] > 0)
        fprintf(stderr, "[CUDA] hy4 chain: the decode steps' CPU experts: %.0f layer steps, %.0f experts in %.1f ms (%.1f us an expert, "
                        "%.3f ms a layer step): %.1f ms gate and up, %.1f ms SwiGLU and quantization, %.1f ms down\n", g_hy4_cx[0],
                g_hy4_cx[1], g_hy4_cx[2], 1e3 * g_hy4_cx[2] / g_hy4_cx[1], g_hy4_cx[2] / g_hy4_cx[0], g_hy4_cx[3], g_hy4_cx[4], g_hy4_cx[5]);
    if (ch->dm_steps)
        fprintf(stderr, "[CUDA] hy4 chain: the routed experts in the frame: %llu steps, %llu layer steps, %llu pairs the host "
                        "computed (%.0f ms), %.0f ms the host waited for the device's word, the table read %llu times and patched "
                        "%llu (%llu entries)\n",
                ch->dm_steps, ch->dm_layers, ch->dm_pairs, ch->dm_host_ms, ch->dm_spin_ms, ch->dm_reads, ch->dm_patches, ch->dm_patched);
    if (ch->eng_ms > 0)
        fprintf(stderr, "[CUDA] hy4 chain: %.0f ms of Engram reads while the device ran the layers before them\n", ch->eng_ms);
    if (ch->dm_alone)
        fprintf(stderr, "[CUDA] hy4 chain: %llu layer steps with every expert on the card, summed there alone (no host trip)\n", ch->dm_alone);
    if (ch->dm_steps)
        fprintf(stderr, "[CUDA] hy4 chain: the host's part of those layer steps: %.0f ms the plan (routes, RAM cache, the device's share), "
                        "%.0f ms the CPU's pairs, %.0f ms waiting for the share's copies, %.0f ms the rows and the word\n",
                ch->dm_ph[0], ch->dm_ph[1], ch->dm_ph[2], ch->dm_ph[3]);
    if (ch->dm_steps)
        fprintf(stderr, "[CUDA] hy4 chain: the plan: %.0f ms the routes, %.0f ms the RAM cache, %.0f ms the share's copies issued, "
                        "%.0f ms the plan's word\n", ch->dm_pp[0], ch->dm_pp[1], ch->dm_pp[2], ch->dm_pp[3]);
    if (ch->dm_share_layers)
        fprintf(stderr, "[CUDA] hy4 chain: the device's share of the misses: %llu pairs on %llu layer steps; the split's fits: "
                        "CPU %.3f + %.3f n_c + %.3f n_p ms (%.3f alone), device %.3f + %.3f n_p ms\n", ch->dm_gpu_pairs,
                ch->dm_share_layers, ch->dm_bal.cpu0, ch->dm_bal.cpu_e, ch->dm_bal.cpu_x, ch->dm_bal.cpu_only, ch->dm_bal.dev0, ch->dm_bal.dev_e);
}
#endif
