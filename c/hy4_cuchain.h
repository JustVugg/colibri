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

typedef struct {
    int hca_fn, hca_sc, hca_b, hcf_fn, hcf_sc, hcf_b;   /* the iHC mixes' matrices, scales, bases (prm offsets) */
    int an, apn, fn, fpn, qn, kn, ikn, ape, pn, rb;      /* the norms, the indexer's, the router's bias */
    int eb, eg, ehs, epg, lnorm;                         /* the Engram's bias, gate, hc scale, pre gamma, lookup norm */
    int sp;                                              /* a sparse layer's ordinal (dn_vg), -1 */
    CcBuf *vg, *pk;                                      /* a sparse layer's index keys | gates, pooled keys */
    void *graph;                                         /* its decode frame (S 1) */
    unsigned long long gkey;
} Hy4ULayer;

typedef struct {
    int ok, failed, rows, lcap, gmax, G, keep, nsp, neng;
    int valid, pooled;          /* device rows valid below valid; pooled groups below pooled */
    int head_fn, head_sc, head_b, onorm, fsp, fswa;
    Hy4ULayer *L;
    CcBuf *prm, *st, *rp;
    CcBuf *xs, *nrm, *pwa, *pwf, *qa, *q, *kva, *iq, *ik, *iv, *ig, *iw, *isc, *list, *att, *gate, *br, *ds;
    CcBuf *gs, *us, *hs, *lg, *ids, *wts, *lat, *ekv, *ascr, *lgt, *hcp;
    CcBuf *up_eng, *up_routed, *dn_route, *dn_lat, *dn_kv, *dn_vg, *dn_logits;
    int *hst;                   /* the step buffer's host copy */
    int graphs;                 /* HY4_CC_GRAPH: the decode frames as graphs */
    unsigned long long steps, captures, replays;
    double host_ms, wait_ms, step_ms, prep_ms, last_ms, a_ms;   /* a: recording the shared expert's frame and the host's copies */
    unsigned long long dec_steps;
    double dec_ms;   /* steps of one row */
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

/* ---- setup ------------------------------------------------------------------------------------------- */
static const char *hy4u_check(const Model *m) {
    const Cfg *c = &m->c;
    if (!m->cu_on || !m->cu_attn) return "the attention is not on the card";
    if (m->dfly) return "the DFly drafter reads the CPU's layers";
    if (c->hc_mult < 1 || c->hc_mult > 16) return "an iHC of more than 16 streams";
    if (c->routed_latent <= 0) return "routed experts without a latent";
    if (c->n_activated > CC_ROUTE_KMAX || c->n_routed > CC_ROUTE_EMAX) return "a route the device does not take";
    if (c->qk_rope & 1 || c->idx_kpool > 16 || c->idx_kpool < 1) return "a geometry the ops do not take";
    for (int l = 0; l < c->n_layers; l++) {
        const Layer *ly = &m->layers[l];
        if (!ly->is_swa && !ly->has_indexer) return "a sparse layer without its indexer";
        if (!ly->cu_attn_w || !ly->cu_attn_kv || !ly->cu_attn_sinks) return "a layer's attention off the card";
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
static void hy4u_free(Hy4U *ch, const Model *m) {
    if (!ch) return;
    CcBuf **all[] = {&ch->prm, &ch->st, &ch->rp, &ch->xs, &ch->nrm, &ch->pwa, &ch->pwf, &ch->qa, &ch->q, &ch->kva, &ch->iq,
                     &ch->ik, &ch->iv, &ch->ig, &ch->iw, &ch->isc, &ch->list, &ch->att, &ch->gate, &ch->br, &ch->ds, &ch->gs,
                     &ch->us, &ch->hs, &ch->lg, &ch->ids, &ch->wts, &ch->lat, &ch->ekv, &ch->ascr, &ch->lgt, &ch->hcp, &ch->up_eng,
                     &ch->up_routed, &ch->dn_route, &ch->dn_lat, &ch->dn_kv, &ch->dn_vg, &ch->dn_logits};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) { cc_free(*all[i]); *all[i] = NULL; }
    for (int l = 0; ch->L && l < m->c.n_layers; l++) {
        cc_free(ch->L[l].vg); cc_free(ch->L[l].pk);
        cc_graph_free(ch->L[l].graph);
    }
    free(ch->L); free(ch->hst);
    ch->L = NULL; ch->hst = NULL; ch->ok = 0;
}
static int hy4u_setup(Model *m) {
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
    const int rows = ch->rows, IH = c->idx_n_heads, ID = c->idx_head_dim, lat = c->routed_latent, KA = c->n_activated;
    const int ecols = eg->active ? eg->n_cols * eg->head_dim : 1;
    const CcHy4Attn ap = {rows, ch->G, maxh, c->qk_nope, R, c->v_dim, K, 0, 0, ch->lcap, ch->lcap + 1, 0, 0, 0, 0, 0.f};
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
             hy4u_res(&ch->ascr, cc_hy4_attn_floats(&ap), CC_DEV) && hy4u_res(&ch->lgt, (size_t)c->vocab, CC_DEV) &&
             hy4u_res(&ch->hcp, cc_hy4_hc_floats(rows, H, D), CC_DEV) &&
             hy4u_res(&ch->up_eng, (size_t)(ch->neng ? ch->neng : 1) * rows * ecols, CC_UP) &&
             hy4u_res(&ch->up_routed, (size_t)rows * lat, CC_UP) && hy4u_res(&ch->dn_route, (size_t)rows * 2 * KA, CC_DOWN) &&
             hy4u_res(&ch->dn_lat, (size_t)rows * lat, CC_DOWN) && hy4u_res(&ch->dn_kv, (size_t)L * rows * KR, CC_DOWN) &&
             hy4u_res(&ch->dn_vg, (size_t)(ch->nsp ? ch->nsp : 1) * 2 * rows * ID, CC_DOWN) &&
             hy4u_res(&ch->dn_logits, (size_t)c->vocab, CC_DOWN);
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
    fprintf(stderr, "[CUDA] hy4 chain: on, every layer a frame, %d rows a step, graphs %s (%.1fs, %.2f GB free)\n",
            rows, ch->graphs ? "on" : "off", now_s() - t0, fb / 1e9);
    return 1;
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
             cc_hy4_kv(ch->kva, ch->prm, ch->st, ly->cu_attn_kv, ch->dn_kv, &kv) && cc_hy4_rope(ch->q, ch->prm, ch->st, &qr);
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
    }
    const CcHy4Attn ap = {S, ch->G, H, Q, R, V, K, ly->is_swa ? c->sliding_window : 0, ly->is_swa ? ly->kv_cap : 0,
                          ly->is_swa ? c->sliding_window : ch->lcap, ch->lcap + 1, 0, H * (Q + R), 0, H * V,
                          1.0f / sqrtf((float)c->qk_dim)};
    const CcEw sg = {CC_EW_SIGMUL, S * H * V, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return ok && cc_hy4_attn(ch->q, ly->cu_attn_w, ly->cu_attn_kv, ly->cu_attn_sinks, ch->st, ly->is_swa ? NULL : ch->list, ch->ascr, ch->att, &ap) &&
           cc_matmul(hy4u_t(&ly->wgate), ch->nrm, 0, ch->gate, 0, S) && cc_ew(ch->att, ch->att, ch->gate, NULL, NULL, &sg) &&
           cc_matmul(hy4u_t(&ly->wo), ch->att, 0, ch->br, 0, S) && hy4u_norm(ch, ch->br, u->apn, S, D, eps);
}
static int hy4u_mlp(Hy4U *ch, const Mat *g, const Mat *up, const Mat *dn, CcBuf *out, int S) {   /* silu(g) * u, unclamped */
    const CcEw sw = {CC_EW_SWIGLU, S * g->rows, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(hy4u_t(g), ch->nrm, 0, ch->gs, 0, S) && cc_matmul(hy4u_t(up), ch->nrm, 0, ch->us, 0, S) &&
           cc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &sw) && cc_matmul(hy4u_t(dn), ch->hs, 0, out, 0, S);
}
/* the FFN of MoE layer l once the host's routed sum is up: up projection, the shared expert, the norm, the write back */
static int hy4u_join(Hy4U *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    const CcEw add = {CC_EW_ADD, S * c->dim, c->dim, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(hy4u_t(&m->layers[l].routed_up), ch->up_routed, 0, ch->br, 0, S) && cc_ew(ch->br, ch->br, ch->ds, NULL, NULL, &add) &&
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
        ok = cc_matmul(hy4u_t(&ly->eng_kv), ch->up_eng, (size_t)ly->engram_idx * ch->rows * ecols, ch->ekv, 0, S) &&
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
    return cc_matmul(hy4u_t(&ly->router), ch->nrm, 0, ch->lg, 0, S) && cc_route(ch->lg, ch->prm, ch->ids, ch->wts, &rp) &&
           cc_copy(ch->dn_route, 0, ch->ids, 0, (size_t)S * KA) && cc_copy(ch->dn_route, (size_t)ch->rows * KA, ch->wts, 0, (size_t)S * KA) &&
           cc_matmul(hy4u_t(&ly->routed_down), ch->nrm, 0, ch->lat, 0, S) && cc_copy(ch->dn_lat, 0, ch->lat, 0, (size_t)S * c->routed_latent);
}
/* a decode frame (S 1) through its graph: recorded at its first step, replayed after; the ops one by one when the
 * graphs are off or a capture failed */
static int hy4u_frame(Hy4U *ch, Model *m, int l, int pending, int S) {
    Hy4ULayer *u = &ch->L[l];
    const unsigned long long key = 1ULL + (unsigned long long)(pending + 1);
    if (!ch->graphs || S != 1 || ch->hst[CC_HY4_ST_NP] > 1) return hy4u_layer(ch, m, l, pending, S);
    if (u->graph && u->gkey == key) { ch->replays++; return cc_graph_launch(u->graph); }
    cc_graph_free(u->graph);
    u->graph = NULL;
    int broke = 1;
    if (!cc_graph_begin()) return cc_lost() ? 0 : hy4u_layer(ch, m, l, pending, S);
    const int ok = hy4u_layer(ch, m, l, pending, S);
    void *g = cc_graph_end(&broke);
    if (g && ok) { u->graph = g; u->gkey = key; ch->captures++; return cc_graph_launch(g); }
    cc_graph_free(g);
    if (!g && !broke) return 0;
    fprintf(stderr, "[CUDA] hy4 chain: layer %d's frame did not capture; the ops one by one from here on\n", l);
    ch->graphs = 0;
    for (int i = 0; i < m->c.n_layers; i++) { cc_graph_free(ch->L[i].graph); ch->L[i].graph = NULL; }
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

/* ---- the forward --------------------------------------------------------------------------------------- */
/* S rows at m->pos through every layer on the chain (their streams in m->hc_rows, tok_history and rpos set), the
 * last row's logits into logits_out when asked: 1. 0: not taken or a frame failed, nothing of the host's state
 * changed (the CPU runs the rows; after a failure the chain is off for good). */
static int hy4u_forward(Model *m, int S, float *logits_out) {
    if (!hy4u_setup(m)) return 0;
    Hy4U *ch = g_hy4u;
    if (S < 1 || S > ch->rows) return 0;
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
    if (ch->neng) hy4_engram_step(m, S, ch->rows, st + CC_HY4_ST_ROW, (float *)cc_ptr(ch->up_eng));
    const CcHy4Put prp = {S, 4, 0, CC_HY4_ST_ROW, 4, 0, 4, 0};
    int ok = cc_begin() && cc_write(ch->st, 0, st, ((size_t)CC_HY4_ST_ROW + 4 * (size_t)S) * sizeof(int)) &&
             cc_write(ch->xs, 0, m->hc_rows, (size_t)S * H * D * sizeof(float)) && cc_hy4_put(ch->st, ch->st, ch->rp, &prp);
    ch->prep_ms += (now_s() - t0) * 1e3;
    int pending = -1;
    for (int l = 0; l < L && ok; l++) {
        const Layer *ly = &m->layers[l];
        ok = hy4u_frame(ch, m, l, pending, S);
        pending = -1;
        if (!ok || ly->is_dense) continue;
        const double tw = now_s();
        /* a prompt chunk: while the frame runs, the tier reads the cold experts this layer will likely stream */
        ok = cc_submit(S == 1);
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
        ok = cc_begin() && hy4u_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S) && cc_submit(0);
        hy4_routed(m, l, (const float *)cc_ptr(ch->dn_lat), S, KA);
        memcpy(cc_ptr(ch->up_routed), m->latent_acc, (size_t)S * lat * sizeof(float));
        ch->host_ms += (now_s() - th) * 1e3;
        ok = ok && cc_begin();
        pending = l;
    }
    if (ok && pending >= 0) ok = hy4u_join(ch, m, pending, S);
    if (ok && logits_out) {
        const CcHy4Hc hp = {1, H, D, 1, (S - 1) * H * D, H * D, ch->head_fn, ch->head_sc, ch->head_b, 0, D, 0, ch->onorm,
                            c->rms_norm_eps, c->hc_eps, c->hc_magnitude, c->rms_norm_eps};
        ok = cc_hy4_hc(ch->xs, ch->prm, ch->nrm, NULL, ch->hcp, &hp) && cc_matmul(hy4u_t(&m->lm_head), ch->nrm, 0, ch->lgt, 0, 1) &&
             cc_copy(ch->dn_logits, 0, ch->lgt, 0, (size_t)c->vocab);
    }
    tl = now_s();
    ok = ok && cc_submit(1);
    if (!ok) goto lost;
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
    if (logits_out) memcpy(logits_out, cc_ptr(ch->dn_logits), (size_t)c->vocab * sizeof(float));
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
}
#endif
