/* hy4_chain.h -- Hy4-Flash's layers on the Vulkan dense chain (vk_chain.h), included once by hy4_flash.c in a
 * COLI_VULKAN build before forward_rows, which hands it a step's rows first (hy4v_forward). The twin of
 * hy4_cuchain.h, frame for frame and op for op (chain_hy4.comp for cuda_hy4c.cuh): a layer's dense work one
 * frame on the device, the streams staying there from layer to layer, the host once a MoE layer for the routes
 * and the routed experts (hy4_routed: the Vulkan tier's resident ones in one batch, the CPU's from the RAM
 * cache), the shared expert in a frame of its own beside them; the last frame the head.
 *
 * Without it the attention's core, the iHC mixes, the norms, the Engram gate and the indexer ran on the CPU and
 * every matrix was a call of its own (coli_vk_matmul). Here the chain holds its own caches: each layer's latent
 * KV rows (a window layer's ring), its absorbed attention matrix in bf16 and its indexer's keys, gates and pooled
 * keys, with every slot's RoPE positions; the host's KV rows and index keys stay canonical (each step's new rows
 * come back with its last frame), the device's valid up to `valid`, which a rollback lowers and a step after CPU
 * steps catches up from the host. A failed frame leaves the host's state as the step found it: the chain is off
 * from there on and the CPU runs the step again.
 *
 * Not here: the DFly drafter's verify (the chain is off with COLI_DFLASH). COLI_VK_CHAIN (coli_vk_chain_decide):
 * 0 never. */
#ifndef HY4_CHAIN_H
#define HY4_CHAIN_H
#include "vk_chain.h"
#include "omp_tune.h"   /* coli_cpu_budget: the hybrid steps' CPU team (vk_dmoe.h) */
#include "vk_dmoe.h"   /* a decode step's routed experts in the frame, the CPU computing the others meanwhile */

typedef struct {
    int hca_fn, hca_sc, hca_b, hcf_fn, hcf_sc, hcf_b;   /* the iHC mixes' matrices, scales, bases (prm offsets) */
    int an, apn, fn, fpn, qn, kn, ikn, ape, pn, rb;      /* the norms, the indexer's, the router's bias */
    int eb, eg, ehs, epg, lnorm;                         /* the Engram's bias, gate, hc scale, pre gamma, lookup norm */
    int sp;                                              /* a sparse layer's ordinal (dn_vg), -1 */
    VkcBuf *vg, *pk;                                      /* a sparse layer's index keys | gates, pooled keys */
    VkcBuf *kv, *aw;                                     /* its latent KV rows, its absorbed attention matrix (bf16) */
    int sink;                                            /* its sinks (prm offset) */
} Hy4VLayer;

typedef struct {
    int ok, failed, rows, lcap, gmax, G, keep, nsp, neng;
    int valid, pooled;          /* device rows valid below valid; pooled groups below pooled */
    int head_fn, head_sc, head_b, onorm, fsp, fswa;
    Hy4VLayer *L;
    VkcBuf *prm, *st, *rp;
    VkcBuf *xs, *nrm, *pwa, *pwf, *qa, *q, *kva, *iq, *ik, *iv, *ig, *iw, *isc, *list, *att, *gate, *br, *ds;
    VkcBuf *gs, *us, *hs, *lg, *ids, *wts, *lat, *ekv, *ascr, *lgt, *hcp;
    VkcBuf *up_eng, *up_routed, *dn_route, *dn_lat, *dn_kv, *dn_vg, *dn_logits;
    int *hst;                   /* the step buffer's host copy */
    unsigned long long steps;
    double host_ms, wait_ms;
    VkcDmoe dm;                 /* the routed experts in the frame (vk_dmoe.h); dm_step: this step's */
    int dm_step;
} Hy4V;
static Hy4V *g_hy4v;
static int g_hy4v_off;   /* declined for good */

static void hy4v_decline(const char *why) {
    if (!g_hy4v_off) fprintf(stderr, "[VK] hy4 chain: off (%s)\n", why);
    g_hy4v_off = 1;
}
static size_t g_hy4v_refused;   /* the bytes of the last buffer the device refused */
static int hy4v_res(VkcBuf **b, size_t floats, int kind) {
    const size_t bytes = (floats ? floats : 1) * sizeof(float);
    const int ok = vkc_reserve(b, bytes, kind);
    if (!ok) g_hy4v_refused = bytes;
    return ok;
}
/* w's device copy (coli_vk_tensor_ensure), uploaded now when it is not there; NULL: no form for the device */
static ColiVkTensor *hy4v_t(const Mat *wc) {
    Mat *w = (Mat *)wc;
    if (w->vk) return w->vk;
    int fmt = 0, gs = 0;
    const void *wp = NULL;
    const float *sp = NULL;
    if (!mat_vk_params(w, &fmt, &wp, &sp, &gs) || !coli_vk_tensor_ensure(&w->vk, wp, sp, fmt, w->cols, w->rows, gs)) return NULL;
    w->vk_try = 1;
    return w->vk;
}

/* ---- the parameters: every small vector and the iHC mix matrices as floats, one buffer ---------------- */
typedef struct { float *v; size_t n, cap; int bad; } Hy4vPrm;
static int hy4v_add(Hy4vPrm *b, const float *x, size_t n) {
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
static int hy4v_add_mat(Hy4vPrm *b, const Mat *w) {   /* its rows widened to floats */
    const int at = hy4v_add(b, NULL, (size_t)w->rows * w->cols);
    for (int r = 0; !b->bad && r < w->rows; r++) mat_get_row(b->v + at + (size_t)r * w->cols, w, r);
    return at;
}
static int hy4v_add_freq(Hy4vPrm *b, float theta, int R) {   /* rope_3d's frequencies, the CPU's floats */
    const int at = hy4v_add(b, NULL, (size_t)(R / 2 > 0 ? R / 2 : 1));
    for (int j = 0; !b->bad && j < R / 2; j++) b->v[at + j] = 1.0f / powf(theta, (float)(2 * j) / (float)R);
    return at;
}

/* ---- setup ------------------------------------------------------------------------------------------- */
static const char *hy4v_check(Model *m) {
    const Cfg *c = &m->c;
    if (!g_hy4_vk) return "no Vulkan device";
    if (m->dfly) return "the DFly drafter reads the CPU's layers";
    if (c->hc_mult < 1 || c->hc_mult > 16) return "an iHC of more than 16 streams";
    if (c->routed_latent <= 0) return "routed experts without a latent";
    if (c->n_activated > VKC_ROUTE_KMAX || c->n_routed > VKC_ROUTE_EMAX) return "a route the device does not take";
    if (c->qk_rope & 1 || c->idx_kpool > 16 || c->idx_kpool < 1 || c->dim > 4608 || c->idx_head_dim > 4608 ||
        c->idx_n_heads * c->idx_head_dim + c->idx_n_heads > 4608 || 8 * (c->kv_lora + c->qk_rope) > 4608)
        return "a geometry the ops do not take";
    if (!vkc_route_ready()) return "the device has no router";
    Mat *tm[HY4_MAX_LAYERS * 24 + 4];
    const int n = hy4_trunk_mats(m, tm);
    for (int i = 0; i < n; i++) if (!hy4v_t(tm[i])) return "a matrix the device has no form for";
    for (int l = 0; l < c->n_layers; l++) {
        const Layer *ly = &m->layers[l];
        if (!ly->is_swa && !ly->has_indexer) return "a sparse layer without its indexer";
        if (ly->wk_b.rows != ly->n_head * c->kv_lora || ly->wv_b.cols != c->kv_lora) return "an attention of another shape";
    }
    return NULL;
}
static void hy4v_free(Hy4V *ch, const Model *m) {
    if (!ch) return;
    VkcBuf **all[] = {&ch->prm, &ch->st, &ch->rp, &ch->xs, &ch->nrm, &ch->pwa, &ch->pwf, &ch->qa, &ch->q, &ch->kva, &ch->iq,
                     &ch->ik, &ch->iv, &ch->ig, &ch->iw, &ch->isc, &ch->list, &ch->att, &ch->gate, &ch->br, &ch->ds, &ch->gs,
                     &ch->us, &ch->hs, &ch->lg, &ch->ids, &ch->wts, &ch->lat, &ch->ekv, &ch->ascr, &ch->lgt, &ch->hcp, &ch->up_eng,
                     &ch->up_routed, &ch->dn_route, &ch->dn_lat, &ch->dn_kv, &ch->dn_vg, &ch->dn_logits};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) { vkc_free(*all[i]); *all[i] = NULL; }
    for (int l = 0; ch->L && l < m->c.n_layers; l++) {
        vkc_free(ch->L[l].vg); vkc_free(ch->L[l].pk); vkc_free(ch->L[l].kv); vkc_free(ch->L[l].aw);
    }
    vkc_dmoe_free(&ch->dm);
    memset(&ch->dm, 0, sizeof ch->dm);
    free(ch->L); free(ch->hst);
    ch->L = NULL; ch->hst = NULL; ch->ok = 0;
}
static int hy4v_setup(Model *m) {
    if (g_hy4v) return g_hy4v->ok && !g_hy4v->failed;
    if (g_hy4v_off) return 0;
    if (!g_hy4_vkc) return 0;
    if (!vkc_hy4_ready()) { hy4v_decline("the device has no chain_hy4.spv"); return 0; }
    const char *why = hy4v_check(m);
    if (why) { hy4v_decline(why); return 0; }
    const double t0 = now_s();
    const Cfg *c = &m->c;
    const int L = c->n_layers, D = c->dim, H = c->hc_mult, HD = H * D, R = c->qk_rope, K = c->kv_lora, KR = K + R;
    Hy4V *ch = (Hy4V *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_hy4v = ch;
    ch->L = (Hy4VLayer *)calloc((size_t)L, sizeof *ch->L);
    ch->rows = m->rows_cap;
    ch->lcap = m->att_cap;
    ch->gmax = c->ctx / c->idx_kpool + 1;
    ch->keep = c->idx_topk / c->idx_kpool - (c->idx_select_tail ? 1 : 0);
    if (ch->keep < 0) ch->keep = 0;
    ch->G = ch->rows < 32 ? ch->rows : 32;
    ch->hst = (int *)calloc((size_t)VKC_HY4_ST_ROW + 4 * (size_t)ch->rows, sizeof(int));
    Hy4vPrm b = {0};
    const Engram *eg = &m->engram;
    int maxh = 1, max_ff = c->inter > c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1) ? c->inter : c->moe_inter * (c->n_shared > 0 ? c->n_shared : 1);
    for (int l = 0; ch->L && l < L; l++) {
        const Layer *ly = &m->layers[l];
        Hy4VLayer *u = &ch->L[l];
        if (ly->n_head > maxh) maxh = ly->n_head;
        u->hca_fn = hy4v_add_mat(&b, &ly->hc_attn_fn); u->hca_sc = hy4v_add(&b, ly->hc_attn_scale, 2); u->hca_b = hy4v_add(&b, ly->hc_attn_base, 2 * (size_t)H);
        u->hcf_fn = hy4v_add_mat(&b, &ly->hc_ffn_fn); u->hcf_sc = hy4v_add(&b, ly->hc_ffn_scale, 2); u->hcf_b = hy4v_add(&b, ly->hc_ffn_base, 2 * (size_t)H);
        u->an = hy4v_add(&b, ly->attn_norm, D); u->apn = hy4v_add(&b, ly->attn_post_norm, D);
        u->fn = hy4v_add(&b, ly->ffn_norm, D); u->fpn = hy4v_add(&b, ly->ffn_post_norm, D);
        u->qn = hy4v_add(&b, ly->q_a_norm, c->q_lora); u->kn = hy4v_add(&b, ly->kv_a_norm, K);
        u->sink = hy4v_add(&b, ly->attn_sinks, ly->n_head);
        u->sp = -1;
        if (ly->has_indexer) {
            u->ikn = hy4v_add(&b, ly->idx_k_norm, c->idx_head_dim);
            u->ape = hy4v_add(&b, ly->idx_ape, (size_t)c->idx_kpool * c->idx_head_dim);
            u->pn = hy4v_add(&b, ly->idx_pool_norm, c->idx_head_dim);
            u->sp = ch->nsp++;
        }
        if (!ly->is_dense) u->rb = hy4v_add(&b, ly->router_bias, c->n_routed);
        if (ly->engram_idx >= 0) {
            u->eb = hy4v_add(&b, ly->eng_kv_b, (size_t)(H + 1) * D); u->eg = hy4v_add(&b, ly->eng_gate, (size_t)HD);
            u->ehs = hy4v_add(&b, ly->eng_hc_scale, (size_t)HD); u->epg = hy4v_add(&b, ly->eng_pre_gamma, D);
            ch->neng++;
        }
    }
    ch->head_fn = hy4v_add_mat(&b, &m->hc_head_fn); ch->head_sc = hy4v_add(&b, m->hc_head_scale, 1);
    ch->head_b = hy4v_add(&b, m->hc_head_base, H); ch->onorm = hy4v_add(&b, m->output_norm, D);
    ch->fsp = hy4v_add_freq(&b, c->rope_theta_sparse, R); ch->fswa = hy4v_add_freq(&b, c->rope_theta_swa, R);
    const int rows = ch->rows, IH = c->idx_n_heads, ID = c->idx_head_dim, lat = c->routed_latent, KA = c->n_activated;
    const int ecols = eg->active ? eg->n_cols * eg->head_dim : 1;
    const VkcHy4Attn ap = {rows, ch->G, maxh, c->qk_nope, R, c->v_dim, K, 0, 0, ch->lcap, ch->lcap + 1, 0, 0, 0, 0, 0.f, 0};
    int ok = ch->L && ch->hst && !b.bad &&
             hy4v_res(&ch->prm, b.n, VKC_DEV) && vkc_begin() && vkc_write(ch->prm, 0, b.v, b.n * sizeof(float)) &&
             hy4v_res(&ch->st, (size_t)VKC_HY4_ST_ROW + 4 * (size_t)rows, VKC_DEV) && hy4v_res(&ch->rp, 4 * (size_t)c->ctx, VKC_DEV) &&
             hy4v_res(&ch->xs, (size_t)rows * HD, VKC_DEV) && hy4v_res(&ch->nrm, (size_t)rows * D, VKC_DEV) &&
             hy4v_res(&ch->pwa, (size_t)rows * H, VKC_DEV) && hy4v_res(&ch->pwf, (size_t)rows * H, VKC_DEV) &&
             hy4v_res(&ch->qa, (size_t)rows * c->q_lora, VKC_DEV) && hy4v_res(&ch->q, (size_t)rows * maxh * (c->qk_nope + R), VKC_DEV) &&
             hy4v_res(&ch->kva, (size_t)rows * KR, VKC_DEV) && hy4v_res(&ch->iq, (size_t)rows * IH * ID, VKC_DEV) &&
             hy4v_res(&ch->ik, (size_t)rows * ID, VKC_DEV) && hy4v_res(&ch->iv, (size_t)rows * ID, VKC_DEV) &&
             hy4v_res(&ch->ig, (size_t)rows * ID, VKC_DEV) && hy4v_res(&ch->iw, (size_t)rows * IH, VKC_DEV) &&
             hy4v_res(&ch->isc, (size_t)rows * ch->gmax, VKC_DEV) && hy4v_res(&ch->list, (size_t)rows * (ch->lcap + 1), VKC_DEV) &&
             hy4v_res(&ch->att, (size_t)rows * maxh * c->v_dim, VKC_DEV) && hy4v_res(&ch->gate, (size_t)rows * maxh * c->v_dim, VKC_DEV) &&
             hy4v_res(&ch->br, (size_t)rows * D, VKC_DEV) && hy4v_res(&ch->ds, (size_t)rows * D, VKC_DEV) &&
             hy4v_res(&ch->gs, (size_t)rows * max_ff, VKC_DEV) && hy4v_res(&ch->us, (size_t)rows * max_ff, VKC_DEV) &&
             hy4v_res(&ch->hs, (size_t)rows * max_ff, VKC_DEV) && hy4v_res(&ch->lg, (size_t)rows * c->n_routed, VKC_DEV) &&
             hy4v_res(&ch->ids, (size_t)rows * KA, VKC_DEV) && hy4v_res(&ch->wts, (size_t)rows * KA, VKC_DEV) &&
             hy4v_res(&ch->lat, (size_t)rows * lat, VKC_DEV) && hy4v_res(&ch->ekv, (size_t)rows * (H + 1) * D, VKC_DEV) &&
             hy4v_res(&ch->ascr, vkc_hy4_attn_floats(&ap), VKC_DEV) && hy4v_res(&ch->lgt, (size_t)c->vocab, VKC_DEV) &&
             hy4v_res(&ch->hcp, vkc_hy4_hc_floats(rows, H, D), VKC_DEV) &&
             hy4v_res(&ch->up_eng, (size_t)(ch->neng ? ch->neng : 1) * rows * ecols, VKC_UP) &&
             hy4v_res(&ch->up_routed, (size_t)rows * lat, VKC_UP) && hy4v_res(&ch->dn_route, (size_t)rows * 2 * KA, VKC_DOWN) &&
             hy4v_res(&ch->dn_lat, (size_t)rows * lat, VKC_DOWN) && hy4v_res(&ch->dn_kv, (size_t)L * rows * KR, VKC_DOWN) &&
             hy4v_res(&ch->dn_vg, (size_t)(ch->nsp ? ch->nsp : 1) * 2 * rows * ID, VKC_DOWN) &&
             hy4v_res(&ch->dn_logits, (size_t)c->vocab, VKC_DOWN);
    uint16_t *aw = NULL;
    float *row = (float *)malloc((size_t)(K > c->qk_nope ? K : c->qk_nope) * sizeof(float));
    ok = ok && row;
    for (int l = 0; ok && l < L; l++) {
        const Layer *ly = &m->layers[l];
        Hy4VLayer *u = &ch->L[l];
        const size_t wn = (size_t)ly->n_head * (c->qk_nope + c->v_dim) * K;
        uint16_t *w = (uint16_t *)realloc(aw, wn * sizeof(uint16_t));
        ok = w != NULL;
        if (!ok) break;
        aw = w;
        ok = hy4_attn_bf16(c, ly, aw, row) && hy4v_res(&u->aw, (wn + 1) / 2, VKC_DEV) && vkc_write(u->aw, 0, aw, wn * sizeof(uint16_t)) &&
             hy4v_res(&u->kv, (size_t)ly->kv_cap * KR, VKC_DEV) &&
             (!ly->has_indexer || (hy4v_res(&u->vg, (size_t)c->ctx * 2 * ID, VKC_DEV) && hy4v_res(&u->pk, (size_t)ch->gmax * ID, VKC_DEV)));
    }
    free(aw); free(row);
    free(b.v);
    ok = ok && vkc_finish();
    if (!ok) {
        hy4v_free(ch, m);
        char msg[96];
        snprintf(msg, sizeof msg, "device memory refused: a buffer of %.1f MB", g_hy4v_refused / 1e6);
        hy4v_decline(msg);
        return 0;
    }
    ch->ok = 1;
    size_t used = 0, count = 0;
    coli_vk_mem_info(&used, &count);
    fprintf(stderr, "[VK] hy4 chain: on, every layer a frame, %d rows a step (%.1fs, %.2f GB on the device)\n",
            rows, now_s() - t0, used / 1e9);
    return 1;
}

/* ---- a layer's pieces ---------------------------------------------------------------------------------- */
static int hy4v_mix(Hy4V *ch, const Model *m, int fn, int sc, int bs, int nw, VkcBuf *pw, int S) {
    const Cfg *c = &m->c;
    const VkcHy4Hc p = {S, c->hc_mult, c->dim, 0, 0, c->hc_mult * c->dim, fn, sc, bs, 0, c->dim, 0, nw,
                       c->rms_norm_eps, c->hc_eps, c->hc_magnitude, c->rms_norm_eps};
    return vkc_hy4_hc(ch->xs, ch->prm, ch->nrm, pw, ch->hcp, &p);
}
static int hy4v_post(Hy4V *ch, const Model *m, VkcBuf *pw, int S) {   /* every stream += its post weight x br */
    const Cfg *c = &m->c;
    const VkcEw p = {VKC_EW_HC_APPLY, S * c->hc_mult * c->dim, c->dim, c->hc_mult, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return vkc_ew(ch->xs, pw, ch->br, NULL, NULL, &p);
}
static int hy4v_norm(Hy4V *ch, VkcBuf *x, int w_off, int S, int D, float eps) {   /* in place */
    const VkcNorm p = {S, D, 1, 0, D, D, 0, D, D, w_off, 0, 0, eps, 1.f};
    return vkc_norm(x, ch->prm, x, &p);
}
static int hy4v_attn(Hy4V *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    Layer *ly = &m->layers[l];
    Hy4VLayer *u = &ch->L[l];
    const int H = ly->n_head, Q = c->qk_nope, R = c->qk_rope, V = c->v_dim, K = c->kv_lora, KR = K + R, QL = c->q_lora, D = c->dim;
    const int f = ly->is_swa ? ch->fswa : ch->fsp, s1 = c->mrope[1], s2 = c->mrope[2];
    const float eps = c->rms_norm_eps;
    const VkcHy4Kv kv = {S, K, R, 0, 0, KR, u->kn, f, s1, s2, ly->is_swa ? ly->kv_cap : 0, l * ch->rows * KR, KR, eps};
    const VkcHy4Rope qr = {S, H, 0, 0, H * (Q + R), Q + R, Q, R, f, s1, s2};
    int ok = vkc_matmul(hy4v_t(&ly->wq_a), ch->nrm, 0, ch->qa, 0, S) && hy4v_norm(ch, ch->qa, u->qn, S, QL, eps) &&
             vkc_matmul(hy4v_t(&ly->wq_b), ch->qa, 0, ch->q, 0, S) &&
             vkc_matmul(hy4v_t(&ly->wkv_a_mqa), ch->nrm, 0, ch->kva, 0, S) &&
             vkc_hy4_kv(ch->kva, ch->prm, ch->st, u->kv, ch->dn_kv, &kv) && vkc_hy4_rope(ch->q, ch->prm, ch->st, &qr);
    if (ok && ly->has_indexer) {
        const int IH = c->idx_n_heads, ID = c->idx_head_dim, kp = c->idx_kpool;
        const size_t vo = (size_t)u->sp * 2 * ch->rows * ID;
        const VkcHy4Rope ir = {S, IH, 0, 0, IH * ID, ID, ID - R, R, f, s1, s2};
        const VkcHy4Put pv = {S, ID, 0, 0, ID, 0, 2 * ID, 0}, pg = {S, ID, 0, 0, ID, ID, 2 * ID, 0};
        const int np = ch->hst[VKC_HY4_ST_NP];
        const VkcHy4Pool pl = {np > 1 ? np : 1, ID, kp, R, 2 * ID, u->ape, u->pn, f, s1, s2, eps};
        const VkcHy4Sel sl = {S, IH, ID, kp, ch->keep, c->idx_select_tail, 0, 0, IH * ID, 0, IH, ch->gmax, ch->gmax, ch->lcap + 1,
                             1.0f / sqrtf((float)(ID * IH))};
        ok = vkc_matmul(hy4v_t(&ly->idx_q), ch->qa, 0, ch->iq, 0, S) && vkc_hy4_rope(ch->iq, ch->prm, ch->st, &ir) &&
             vkc_matmul(hy4v_t(&ly->idx_k), ch->nrm, 0, ch->ik, 0, S) && hy4v_norm(ch, ch->ik, u->ikn, S, ID, eps) &&
             vkc_matmul(hy4v_t(&ly->idx_v), ch->ik, 0, ch->iv, 0, S) && vkc_matmul(hy4v_t(&ly->idx_g), ch->ik, 0, ch->ig, 0, S) &&
             vkc_hy4_put(ch->iv, ch->st, u->vg, &pv, 0) && vkc_hy4_put(ch->ig, ch->st, u->vg, &pg, 0) &&
             vkc_copy(ch->dn_vg, vo, ch->iv, 0, (size_t)S * ID) && vkc_copy(ch->dn_vg, vo + (size_t)ch->rows * ID, ch->ig, 0, (size_t)S * ID) &&
             vkc_hy4_pool(u->vg, ch->prm, ch->st, ch->rp, u->pk, &pl) &&   /* none to pool: the kernel returns */
             vkc_matmul(hy4v_t(&ly->idx_proj), ch->nrm, 0, ch->iw, 0, S) &&
             vkc_hy4_sel(ch->iq, ch->iw, u->pk, ch->st, ch->isc, ch->list, &sl);
    }
    const VkcHy4Attn ap = {S, ch->G, H, Q, R, V, K, ly->is_swa ? c->sliding_window : 0, ly->is_swa ? ly->kv_cap : 0,
                          ly->is_swa ? c->sliding_window : ch->lcap, ch->lcap + 1, 0, H * (Q + R), 0, H * V,
                          1.0f / sqrtf((float)c->qk_dim), u->sink};
    const VkcEw sg = {VKC_EW_SIGMUL, S * H * V, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return ok && vkc_hy4_attn(ch->q, u->aw, u->kv, ch->prm, ch->st, ly->is_swa ? NULL : ch->list, ch->ascr, ch->att, &ap) &&
           vkc_matmul(hy4v_t(&ly->wgate), ch->nrm, 0, ch->gate, 0, S) && vkc_ew(ch->att, ch->att, ch->gate, NULL, NULL, &sg) &&
           vkc_matmul(hy4v_t(&ly->wo), ch->att, 0, ch->br, 0, S) && hy4v_norm(ch, ch->br, u->apn, S, D, eps);
}
static int hy4v_mlp(Hy4V *ch, const Mat *g, const Mat *up, const Mat *dn, VkcBuf *out, int S) {   /* silu(g) * u, unclamped */
    const VkcEw sw = {VKC_EW_SWIGLU, S * g->rows, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return vkc_matmul(hy4v_t(g), ch->nrm, 0, ch->gs, 0, S) && vkc_matmul(hy4v_t(up), ch->nrm, 0, ch->us, 0, S) &&
           vkc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &sw) && vkc_matmul(hy4v_t(dn), ch->hs, 0, out, 0, S);
}
/* the FFN of MoE layer l once the host's routed sum is up: up projection, the shared expert, the norm, the write back */
static int hy4v_dm_layer_on(Hy4V *ch, int l) { return ch->dm_step && vkc_dmoe_on(&ch->dm, l); }
static int hy4v_join(Hy4V *ch, Model *m, int l, int S) {
    const Cfg *c = &m->c;
    const VkcEw add = {VKC_EW_ADD, S * c->dim, c->dim, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    VkcBuf *routed = hy4v_dm_layer_on(ch, l) ? ch->dm.y : ch->up_routed;   /* the frame's sum, or the host's */
    return vkc_matmul(hy4v_t(&m->layers[l].routed_up), routed, 0, ch->br, 0, S) && vkc_ew(ch->br, ch->br, ch->ds, NULL, NULL, &add) &&
           hy4v_norm(ch, ch->br, ch->L[l].fpn, S, c->dim, c->rms_norm_eps) && hy4v_post(ch, m, ch->pwf, S);
}
/* layer l's frame up to its FFN's host part (a MoE layer) or through its FFN (a dense one); pending: the MoE layer
 * before it, whose FFN joins first (-1 none) */
static int hy4v_layer(Hy4V *ch, Model *m, int l, int pending, int S) {
    const Cfg *c = &m->c;
    Layer *ly = &m->layers[l];
    Hy4VLayer *u = &ch->L[l];
    const int D = c->dim, H = c->hc_mult, KA = c->n_activated;
    int ok = pending < 0 || hy4v_join(ch, m, pending, S);
    if (ok && ly->engram_idx >= 0) {
        const Engram *eg = &m->engram;
        const int ecols = eg->n_cols * eg->head_dim;
        const VkcHy4Engram ep = {S, H, D, 0, 0, (H + 1) * D, 0, H * D, u->eb, u->eg, u->ehs, u->epg, HY4_ENGRAM_EPS};
        ok = vkc_matmul(hy4v_t(&ly->eng_kv), ch->up_eng, (size_t)ly->engram_idx * ch->rows * ecols, ch->ekv, 0, S) &&
             vkc_hy4_engram(ch->ekv, ch->prm, ch->st, ch->xs, &ep);
    }
    ok = ok && hy4v_mix(ch, m, u->hca_fn, u->hca_sc, u->hca_b, u->an, ch->pwa, S) && hy4v_attn(ch, m, l, S) &&
         hy4v_post(ch, m, ch->pwa, S) && hy4v_mix(ch, m, u->hcf_fn, u->hcf_sc, u->hcf_b, u->fn, ch->pwf, S);
    if (!ok) return 0;
    if (ly->is_dense)
        return hy4v_mlp(ch, &ly->ffn_gate, &ly->ffn_up, &ly->ffn_down, ch->br, S) &&
               hy4v_norm(ch, ch->br, u->fpn, S, D, c->rms_norm_eps) && hy4v_post(ch, m, ch->pwf, S);
    const VkcRoute rp = {S, c->n_routed, KA, 1, 0, c->n_routed, u->rb, ly->router_bias ? 1 : 0, 0, KA, 0, KA,
                        0, 0, c->norm_topk_prob ? 1 : 0, 1.f, c->routed_scale, 1e-20f, 0};
    if (hy4v_dm_layer_on(ch, l)) {
        /* in the frame (vk_dmoe.h): the route, the residents here, the others on the CPU meanwhile, their sum in dm.y;
         * the shared expert beside them */
        const VkcMoe mp = {.D = c->routed_latent, .I = c->moe_inter, .act = 0, .limit = c->swiglu_limit, .blocks = 1};
        return vkc_matmul(hy4v_t(&ly->router), ch->nrm, 0, ch->lg, 0, S) && vkc_matmul(hy4v_t(&ly->routed_down), ch->nrm, 0, ch->lat, 0, S) &&
               vkc_dmoe_layer(&ch->dm, l, S, ch->lg, ch->prm, ch->lat, &rp, &mp) &&
               hy4v_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S);
    }
    return vkc_matmul(hy4v_t(&ly->router), ch->nrm, 0, ch->lg, 0, S) && vkc_route(ch->lg, ch->prm, ch->ids, ch->wts, &rp) &&
           vkc_copy(ch->dn_route, 0, ch->ids, 0, (size_t)S * KA) && vkc_copy(ch->dn_route, (size_t)ch->rows * KA, ch->wts, 0, (size_t)S * KA) &&
           vkc_matmul(hy4v_t(&ly->routed_down), ch->nrm, 0, ch->lat, 0, S) && vkc_copy(ch->dn_lat, 0, ch->lat, 0, (size_t)S * c->routed_latent);
}
/* ---- the host's part ----------------------------------------------------------------------------------- */
/* the device's caches up to pos from the host's (CPU steps ran since, or the chain starts late) */
static int hy4v_catch_up(Hy4V *ch, Model *m, int pos) {
    const Cfg *c = &m->c;
    if (!vkc_begin()) return 0;   /* the chain's writes go in a frame */
    const int KR = c->kv_lora + c->qk_rope, ID = c->idx_head_dim;
    for (int l = 0; l < c->n_layers; l++) {
        Layer *ly = &m->layers[l];
        const int from = ly->is_swa && pos - ly->kv_cap > ch->valid ? pos - ly->kv_cap : ch->valid;
        for (int t = from; t < pos; t++) {
            const int slot = ly->is_swa ? t % ly->kv_cap : t;
            if (!vkc_write(ch->L[l].kv, (size_t)slot * KR, ly->kv_cache + (size_t)slot * KR, (size_t)KR * sizeof(float))) return 0;
        }
        if (ly->has_indexer && pos > ch->valid &&
            !vkc_write(ch->L[l].vg, (size_t)ch->valid * 2 * ID, ly->idx_vg + (size_t)ch->valid * 2 * ID, (size_t)(pos - ch->valid) * 2 * ID * sizeof(float)))
            return 0;
    }
    if (pos > ch->valid) {
        int *rp = (int *)calloc((size_t)(pos - ch->valid) * 4, sizeof(int));
        if (!rp) return 0;
        for (int t = ch->valid; t < pos; t++) memcpy(rp + (size_t)(t - ch->valid) * 4, m->rpos[t], 3 * sizeof(int));
        const int ok = vkc_write(ch->rp, (size_t)ch->valid * 4, rp, (size_t)(pos - ch->valid) * 4 * sizeof(int));
        free(rp);
        if (!ok) return 0;
    }
    ch->valid = pos;
    return vkc_finish();
}
/* a rollback (a verify's rejected drafts) or a new conversation: the device's rows from pos on are stale */
static void hy4v_lower(Model *m, int pos) {
    Hy4V *ch = g_hy4v;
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
static int hy4v_forward(Model *m, int S, float *logits_out) {
    if (!hy4v_setup(m)) return 0;
    Hy4V *ch = g_hy4v;
    if (S < 1 || S > ch->rows) return 0;
    const Cfg *c = &m->c;
    const int L = c->n_layers, D = c->dim, H = c->hc_mult, KR = c->kv_lora + c->qk_rope, ID = c->idx_head_dim;
    const int kp = c->idx_kpool, KA = c->n_activated, lat = c->routed_latent, pos0 = m->pos;
    if (!vkc_ready() || (ch->valid < pos0 && !hy4v_catch_up(ch, m, pos0))) goto lost;
    if (ch->valid > pos0) hy4v_lower(m, pos0);
    /* the step */
    int *st = ch->hst;
    memset(st, 0, (size_t)VKC_HY4_ST_ROW * sizeof(int));
    st[VKC_HY4_ST_POS0] = pos0;
    st[1] = S;
    st[VKC_HY4_ST_P0] = ch->pooled;
    st[VKC_HY4_ST_NP] = (pos0 + S) / kp - ch->pooled;
    for (int s = 0; s < S; s++) {
        const int t = pos0 + s, tok = m->tok_history[t];
        int *r = st + VKC_HY4_ST_ROW + 4 * s;
        memcpy(r, m->rpos[t], 3 * sizeof(int));
        r[3] = (c->engram_pad_token >= 0 && tok == c->engram_pad_token) || tok == c->image_token_id;
    }
    if (ch->neng) hy4_engram_step(m, S, ch->rows, st + VKC_HY4_ST_ROW, (float *)vkc_ptr(ch->up_eng));
    const VkcHy4Put prp = {S, 4, 0, VKC_HY4_ST_ROW, 4, 0, 4, 0};
    /* a decode step's routed experts in the frame (vk_dmoe.h): the tier's residents on the device, the host pool's
     * and the engine's own (hy4v_cold_rows) on the CPU meanwhile; not with ROUTE_TRACE (the host writes it as it
     * routes) or a second device */
    const char *dme = getenv("COLI_VK_CHAIN_MOE");
    ch->dm_step = S <= VKC_DMOE_ROWS && !(dme && *dme == '0') && !rt_fp && vkt_devices() < 2 &&
                  vkc_dmoe_prepare(&ch->dm, 0, L, c->n_routed, KA, lat, c->moe_inter, ch->rows < VKC_DMOE_ROWS ? ch->rows : VKC_DMOE_ROWS);
    int ok = vkc_begin() && vkc_write(ch->st, 0, st, ((size_t)VKC_HY4_ST_ROW + 4 * (size_t)S) * sizeof(int)) &&
             vkc_write(ch->xs, 0, m->hc_rows, (size_t)S * H * D * sizeof(float)) && vkc_hy4_put(NULL, ch->st, ch->rp, &prp, 1) &&
             (!ch->dm_step || vkc_dmoe_upload(&ch->dm));
    int pending = -1;
    for (int l = 0; l < L && ok; l++) {
        const Layer *ly = &m->layers[l];
        ok = hy4v_layer(ch, m, l, pending, S);
        pending = -1;
        if (!ok || ly->is_dense) continue;
        if (hy4v_dm_layer_on(ch, l)) { pending = l; continue; }
        const double tw = now_s();
        /* a prompt chunk: while the frame runs, the tier reads the cold experts this layer will likely stream */
        ok = vkc_submit(S == 1);
        if (ok && S > 1) { XT(stream_prefetch)(l, S); ok = vkc_finish(); }
        if (!ok) break;
        const double th = now_s();
        ch->wait_ms += (th - tw) * 1e3;
        const int *ids = (const int *)vkc_ptr(ch->dn_route);
        const float *w = (const float *)vkc_ptr(ch->dn_route) + (size_t)ch->rows * KA;
        for (int i = 0; i < S * KA; i++) {
            if (ids[i] < 0 || ids[i] >= c->n_routed) { ok = 0; break; }
            m->top_id[i] = ids[i];
            m->top_w[i] = w[i];
        }
        if (!ok) { fprintf(stderr, "[VK] hy4 chain: layer %d routed a row to no expert\n", l); break; }
        for (int s = 0; s < S; s++) rt_route(l, s, m->top_id + (size_t)s * KA, m->top_w + (size_t)s * KA, KA);
        /* A: the shared expert, beside the host's routed experts */
        ok = vkc_begin() && hy4v_mlp(ch, &ly->sh_gate, &ly->sh_up, &ly->sh_down, ch->ds, S) && vkc_submit(0);
        hy4_routed(m, l, (const float *)vkc_ptr(ch->dn_lat), S, KA);
        memcpy(vkc_ptr(ch->up_routed), m->latent_acc, (size_t)S * lat * sizeof(float));
        ch->host_ms += (now_s() - th) * 1e3;
        ok = ok && vkc_begin();
        if (ok && ch->dm_step) ok = vkc_dmoe_upload(&ch->dm);   /* the host's step ran the tier: the table again */
        pending = l;
    }
    if (ok && pending >= 0) ok = hy4v_join(ch, m, pending, S);
    if (ok && logits_out) {
        const VkcHy4Hc hp = {1, H, D, 1, (S - 1) * H * D, H * D, ch->head_fn, ch->head_sc, ch->head_b, 0, D, 0, ch->onorm,
                            c->rms_norm_eps, c->hc_eps, c->hc_magnitude, c->rms_norm_eps};
        ok = vkc_hy4_hc(ch->xs, ch->prm, ch->nrm, NULL, ch->hcp, &hp) && vkc_matmul(hy4v_t(&m->lm_head), ch->nrm, 0, ch->lgt, 0, 1) &&
             vkc_copy(ch->dn_logits, 0, ch->lgt, 0, (size_t)c->vocab);
    }
    ok = ok && vkc_submit(1);
    if (!ok) goto lost;
    if (ch->dm_step) {   /* the books of the layers in the frame: the history, the tier's heat */
        for (int l = 0; l < L; l++) {
            if (m->layers[l].is_dense || !vkc_dmoe_on(&ch->dm, l)) continue;
            const int *ids = vkc_dmoe_ids(&ch->dm, l);
            for (int s = 0; s < S; s++) rt_count(l, ids + (size_t)s * KA, KA);
            vkt_dev_count(l, S, KA, ids);
        }
        vkc_dmoe_forward_done(&ch->dm, S, 0);
    }
    /* the step's rows into the host's caches, canonical */
    {
        const float *kv = (const float *)vkc_ptr(ch->dn_kv), *vg = (const float *)vkc_ptr(ch->dn_vg);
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
    if (logits_out) memcpy(logits_out, vkc_ptr(ch->dn_logits), (size_t)c->vocab * sizeof(float));
    ch->valid = pos0 + S;
    ch->pooled = (pos0 + S) / kp;
    ch->steps++;
    return 1;
lost:
    vkc_finish();
    ch->failed = 1;
    fprintf(stderr, "[VK] hy4 chain: a frame failed at position %d: the CPU's layers from here on\n", pos0);
    g_hy4v_off = 1;
    return 0;
}
static void hy4v_release(Model *m) {
    if (!g_hy4v) return;
    vkc_finish();
    hy4v_free(g_hy4v, m);
    free(g_hy4v);
    g_hy4v = NULL;
}
static void hy4v_report(void) {
    const Hy4V *ch = g_hy4v;
    if (!ch || !ch->ok || !ch->steps) return;
    fprintf(stderr, "[VK] hy4 chain: %llu steps, %.0f ms waiting for the device's frames, %.0f ms on the host's experts\n",
            ch->steps, ch->wait_ms, ch->host_ms);
    if (ch->dm.steps) {
        fprintf(stderr, "[VK] hy4 chain: %llu layer steps with the routed experts in the frame\n", ch->dm.steps);
        vkc_dmoe_hyb_report("hy4", &ch->dm);
    }
    fprintf(stderr, "[VK] hy4 chain: the host's experts: %.0f ms the tier's issue, %.0f ms the RAM cache's misses, %.0f ms the CPU's "
                    "experts, %.0f ms waiting for the tier, %.0f ms the notes and the sums\n", 1e3 * g_hy4_rt[0], 1e3 * g_hy4_rt[1],
            1e3 * g_hy4_rt[2], 1e3 * g_hy4_rt[3], 1e3 * g_hy4_rt[4]);
}
#endif
