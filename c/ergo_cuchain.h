/* ergo_cuchain.h -- Ergo's dense layers as frames on the CUDA chain (cuda_chain.h), included once by
 * ergo.c in a COLI_CUDA build before forward, which hands it a step of up to ERGO_CUDA_CHAIN_ROWS rows
 * (16: a decode token, a speculative verify) first.
 *
 * With the dense matrices on the card one coli_cuda_matmul at a time (dense_to_gpu), a decode token made
 * five host round trips a layer (q/k/v, o, the router, the shared expert's two), with the norms, the
 * residual gates and the next layer's router guess on the CPU between them: about 97 of a token's 621 ms
 * on an RTX PRO 4000 beside 524 for the routed experts (ERGO_PROF). Here the residual stream stays on the
 * card from layer to layer and the host takes part twice a layer:
 *   device, frame A(l): the FFN of layer l - 1 joins the stream (the routed sum the host sent plus the
 *     shared expert under its norm, or the dense MLP's output; the post-FFN norm and the residual gate),
 *     then layer l's input norm and q/k/v, down to the host; waited for;
 *   host: the q and k norms, RoPE and the attention over the host's KV cache (attention_core), the heads'
 *     output up;
 *   device, frame B(l): o, the post-attention norm and residual gate, the FFN norm; for the dense layer its
 *     MLP, on to A(l + 1) without a wait; for a MoE layer the router's logits and the normed rows down,
 *     with the next MoE layer's logits over this residual for the read-ahead (prefetch_next); waited for;
 *   device, frame S(l), not waited for: the shared expert, beside the host's routed experts;
 *   host: the routes, the routed experts (the CUDA expert tier's share and the CPU's), their weighted sum up.
 * The last frame joins the last FFN and runs the final norm and the head, the logits down.
 *
 * The host's KV cache stays the only one, so a step the chain does not take (a prompt block, whose rows
 * the per-matrix path's GEMMs share; ERGO_TRACE) runs on the CPU path as before, on the same state. The
 * norms' sums are the device's (a tree in float, not the CPU's double), so the logits are not the CPU
 * path's bits. A frame that fails stops the engine, as a dense matmul does once the host copies are
 * dropped: a sliding layer's ring has already taken the step's rows, so the step cannot be run again.
 * ERGO_CUDA_CHAIN=0: off. */
#ifndef ERGO_CUCHAIN_H
#define ERGO_CUCHAIN_H
#include "cuda_chain.h"

enum { EC_IN, EC_PA, EC_FFN, EC_PF, EC_SN, EC_GAB, EC_GAR, EC_GFB, EC_GFR, EC_NW };   /* a layer's vectors in prm */

typedef struct {
    int ok, rows, qkv, qd, H;
    CcBuf *prm;                     /* every layer's norms and gate vectors, then the final norm */
    size_t o_final;
    CcBuf *h, *xn, *qk, *ctx, *t, *b, *su, *sh, *rs, *lg, *pf, *lo;            /* the device's */
    CcBuf *up_x, *up_ctx, *up_r;                                               /* host -> device */
    CcBuf *dn_qkv, *dn_xn, *dn_lg, *dn_pf, *dn_lo;                             /* device -> host */
    float *qkv_h, *ctx_h, *r_h, *xn_h, *lg_h, *pf_h;                          /* the host's working copies */
    int *sel; float *wt;
    unsigned long long steps, frames;
    double wait_ms;
} ErgoCc;
static ErgoCc g_ecc;

static inline size_t ecc_w(int li, int k) { return ((size_t)li * EC_NW + (size_t)k) * (size_t)g_ecc.H; }

/* The chain, when every dense matrix and router is on the card and the backend has the ops; 0: the
 * per-matrix path stays. After dense_to_gpu, before the expert tier sizes itself from what is free. */
static int ecc_init(Model *m) {
    ErgoCc *E = &g_ecc;
    Cfg *c = &m->c;
    memset(E, 0, sizeof *E);
    const char *on = getenv("ERGO_CUDA_CHAIN");
    if (g_gpu != 1 || (on && *on == '0') || getenv("ERGO_TRACE")) return 0;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, V = c->vocab;
    const int qd = c->heads * c->head_dim, QKV = qd + 2 * c->kv_heads * c->head_dim;
    const char *why = NULL;
    int F = 0;
    for (int li = 0; li < L && !why; li++) {
        Layer *l = &m->L[li];
        if (!l->qkv.gt || !l->o.gt) why = "an attention matrix is not on the card";
        else if (c->moe[li] && (!l->sup.gt || !l->sdown.gt || !l->rdw.gt)) why = "a shared expert or a router is not on the card";
        else if (!c->moe[li] && (!l->up.gt || !l->down.gt)) why = "the dense layer's MLP is not on the card";
        const int f = c->moe[li] ? l->sup.O : l->up.O;
        if (f > F) F = f;
    }
    if (!why && !m->head.gt) why = "the head is not on the card";
    if (!why && !cc_available()) why = "this CUDA backend has no chain";
    if (!why && !cc_init(g_cu_dev)) why = "the chain did not start";
    if (!why && !(cc_ergo_ready() && cc_muse_ready())) why = "this CUDA backend's chain lacks Ergo's relu^2 or the residual gate";
    if (why) { fprintf(stderr, "[ergo] CUDA chain off: %s; the per-matrix path\n", why); return 0; }
    int R = env_int("ERGO_CUDA_CHAIN_ROWS", 16);
    if (R < 1) R = 1;
    if (R > 64) R = 64;
    E->rows = R; E->qkv = QKV; E->qd = qd; E->H = H;
    const size_t RH = (size_t)R * H * 4;
    const size_t nprm = (size_t)L * EC_NW * H + H;
    E->prm = cc_buf(nprm * 4, CC_DEV);
    E->h = cc_buf(RH, CC_DEV); E->xn = cc_buf(RH, CC_DEV); E->t = cc_buf(RH, CC_DEV); E->b = cc_buf(RH, CC_DEV);
    E->sh = cc_buf(RH, CC_DEV); E->rs = cc_buf(RH, CC_DEV);
    E->qk = cc_buf((size_t)R * QKV * 4, CC_DEV); E->ctx = cc_buf((size_t)R * qd * 4, CC_DEV);
    E->su = cc_buf((size_t)R * F * 4, CC_DEV);
    E->lg = cc_buf((size_t)R * NE * 4, CC_DEV); E->pf = cc_buf((size_t)NE * 4, CC_DEV);
    E->lo = cc_buf((size_t)R * V * 4, CC_DEV);
    E->up_x = cc_buf(RH, CC_UP); E->up_ctx = cc_buf((size_t)R * qd * 4, CC_UP); E->up_r = cc_buf(RH, CC_UP);
    E->dn_qkv = cc_buf((size_t)R * QKV * 4, CC_DOWN); E->dn_xn = cc_buf(RH, CC_DOWN);
    E->dn_lg = cc_buf((size_t)R * NE * 4, CC_DOWN); E->dn_pf = cc_buf((size_t)NE * 4, CC_DOWN);
    E->dn_lo = cc_buf((size_t)R * V * 4, CC_DOWN);
    CcBuf *all[] = {E->prm, E->h, E->xn, E->t, E->b, E->sh, E->rs, E->qk, E->ctx, E->su, E->lg, E->pf, E->lo,
                    E->up_x, E->up_ctx, E->up_r, E->dn_qkv, E->dn_xn, E->dn_lg, E->dn_pf, E->dn_lo};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++)
        if (!all[i]) { fprintf(stderr, "[ergo] CUDA chain off: its buffers did not fit; the per-matrix path\n"); return 0; }
    float *p = xmalloc(nprm * 4, "chain parameters");
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        const float *v[EC_NW] = {l->ln_in, l->ln_post_attn, l->ln_ffn, l->ln_post_ffn, c->moe[li] ? l->snorm : NULL,
                                 l->ga_branch, l->ga_resid, l->gf_branch, l->gf_resid};
        for (int k = 0; k < EC_NW; k++) {
            float *dst = p + ecc_w(li, k);
            if (v[k]) memcpy(dst, v[k], (size_t)H * 4); else for (int i = 0; i < H; i++) dst[i] = 1.f;
        }
    }
    E->o_final = (size_t)L * EC_NW * H;
    memcpy(p + E->o_final, m->norm, (size_t)H * 4);
    const int up_ok = cc_begin() && cc_write(E->prm, 0, p, nprm * 4) && cc_submit(1);
    free(p);
    if (!up_ok) { fprintf(stderr, "[ergo] CUDA chain off: its parameters did not reach the card; the per-matrix path\n"); return 0; }
    E->qkv_h = xmalloc((size_t)R * QKV * 4, "chain qkv"); E->ctx_h = xmalloc((size_t)R * qd * 4, "chain attention");
    E->r_h = xmalloc(RH, "chain routed sum"); E->xn_h = xmalloc(RH, "chain rows");
    E->lg_h = xmalloc((size_t)R * NE * 4, "chain logits"); E->pf_h = xmalloc((size_t)NE * 4, "chain read-ahead");
    E->sel = xmalloc((size_t)R * c->topk * sizeof(int), "chain routes"); E->wt = xmalloc((size_t)R * c->topk * 4, "chain weights");
    E->ok = 1;
    fprintf(stderr, "[ergo] CUDA chain: steps of up to %d rows a layer at a time on the card, the host for the attention and "
                    "the routed experts (ERGO_CUDA_CHAIN=0: the per-matrix path)\n", R);
    return 1;
}

/* rows [0, n) of D floats each through RMSNorm with the weights at w_off */
static int ecc_norm(CcBuf *x, size_t x_off, size_t w_off, CcBuf *y, size_t y_off, int n, int D, float eps) {
    CcNorm p = {n, D, 1, (int)x_off, D, 0, (int)y_off, D, 0, (int)w_off, 0, 0, eps, 1.f};
    return cc_norm(x, g_ecc.prm, y, &p);
}
/* h = gate_b * norm(branch) + gate_r * h, the sandwich's second norm (ergo.c gate_in) */
static int ecc_gate_in(CcBuf *branch, int li, int ln, int gb, int gr, int n, int H, float eps) {
    ErgoCc *E = &g_ecc;
    if (!ecc_norm(branch, 0, ecc_w(li, ln), E->b, 0, n, H, eps)) return 0;
    CcEw g = {CC_EW_RESGATE, n * H, H, 0, 0, 0, 0, 0, 0, (int)ecc_w(li, gr), (int)ecc_w(li, gb), 1.f};
    return cc_ew(E->h, E->b, E->h, E->prm, E->prm, &g);
}
static int ecc_relu2(CcBuf *x, int n) {
    CcEw p = {CC_EW_RELU2, n, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(x, x, NULL, NULL, NULL, &p);
}
/* layer li's FFN into the stream: t holds the dense MLP's output, or rs (the routed sum) and sh */
static int ecc_join(Model *m, int li, int n) {
    ErgoCc *E = &g_ecc;
    const int H = m->c.hidden;
    if (m->c.moe[li]) {
        CcEw add = {CC_EW_ADD, n * H, H, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        if (!cc_copy(E->rs, 0, E->up_r, 0, (size_t)n * H) || !ecc_norm(E->sh, 0, ecc_w(li, EC_SN), E->sh, 0, n, H, m->c.eps) ||
            !cc_ew(E->t, E->rs, E->sh, NULL, NULL, &add)) return 0;
    }
    return ecc_gate_in(E->t, li, EC_PF, EC_GFB, EC_GFR, n, H, m->c.eps);
}
static int ecc_submit(int wait) {
    const double t0 = wait ? now_s() : 0;
    const int ok = cc_submit(wait);
    if (wait) g_ecc.wait_ms += (now_s() - t0) * 1e3;
    g_ecc.frames++;
    return ok;
}
static void ecc_fail(const char *where) {
    fprintf(stderr, "[ergo] CUDA chain: %s failed on the card (lost %d); a sliding layer's ring already holds the step's rows, "
                    "so it cannot run again -- stopping\n", where, cc_lost());
    exit(1);
}

/* One step of n rows at m->pos through the chain (forward's contract: logits NULL, [n, V] with all_rows,
 * else [V] for the last row); 0 when it does not take it. */
static int ecc_forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    ErgoCc *E = &g_ecc;
    if (!E->ok || n < 1 || n > E->rows) return 0;
    Cfg *c = &m->c;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, QKV = E->qkv, qd = E->qd;
    const size_t nH = (size_t)n * H;
    embed_rows(m, ids, n, E->r_h);
    memcpy(cc_ptr(E->up_x), E->r_h, nH * 4);
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        PROF0;
        /* A(li): the FFN before joins, the input norm, q/k/v */
        if (!cc_begin()) ecc_fail("a frame");
        int ok = li == 0 ? cc_copy(E->h, 0, E->up_x, 0, nH) : ecc_join(m, li - 1, n);
        ok = ok && ecc_norm(E->h, 0, ecc_w(li, EC_IN), E->xn, 0, n, H, c->eps) &&
             cc_matmul((ColiCudaTensor *)l->qkv.gt, E->xn, 0, E->qk, 0, n) &&
             cc_copy(E->dn_qkv, 0, E->qk, 0, (size_t)n * QKV);
        if (!ok || !ecc_submit(1)) ecc_fail("q/k/v");
        PROF(PF_QKV);
        memcpy(E->qkv_h, cc_ptr(E->dn_qkv), (size_t)n * QKV * 4);
        const double ta = now_s();
        attention_core(m, li, E->qkv_h, n, m->pos, E->ctx_h);
        m->t_attn += now_s() - ta;
        _pt0 = g_prof_on ? now_s() : 0;
        memcpy(cc_ptr(E->up_ctx), E->ctx_h, (size_t)n * qd * 4);
        /* B(li): o, the attention's gate, the FFN norm, then the dense MLP or the router */
        if (!cc_begin()) ecc_fail("a frame");
        ok = cc_copy(E->ctx, 0, E->up_ctx, 0, (size_t)n * qd) &&
             cc_matmul((ColiCudaTensor *)l->o.gt, E->ctx, 0, E->t, 0, n) &&
             ecc_gate_in(E->t, li, EC_PA, EC_GAB, EC_GAR, n, H, c->eps) &&
             ecc_norm(E->h, 0, ecc_w(li, EC_FFN), E->xn, 0, n, H, c->eps);
        if (!c->moe[li]) {
            ok = ok && cc_matmul((ColiCudaTensor *)l->up.gt, E->xn, 0, E->su, 0, n) && ecc_relu2(E->su, n * l->up.O) &&
                 cc_matmul((ColiCudaTensor *)l->down.gt, E->su, 0, E->t, 0, n);
            if (!ok || !ecc_submit(0)) ecc_fail("the dense MLP");
            PROF(PF_SHARED);
            continue;
        }
        int nl = li + 1;
        while (nl < L && !c->moe[nl]) nl++;
        const int pf = n == 1 && nl < L && g_pf_k != 0 && m->L[nl].rdw.gt;   /* g_pf_k -1: not decided yet */
        ok = ok && cc_matmul((ColiCudaTensor *)l->rdw.gt, E->xn, 0, E->lg, 0, n) &&
             cc_copy(E->dn_lg, 0, E->lg, 0, (size_t)n * NE) && cc_copy(E->dn_xn, 0, E->xn, 0, nH);
        if (pf) ok = ok && ecc_norm(E->h, 0, ecc_w(nl, EC_FFN), E->b, 0, 1, H, c->eps) &&
                     cc_matmul((ColiCudaTensor *)m->L[nl].rdw.gt, E->b, 0, E->pf, 0, 1) && cc_copy(E->dn_pf, 0, E->pf, 0, (size_t)NE);
        if (!ok || !ecc_submit(1)) ecc_fail("o and the router");
        PROF(PF_O);
        /* S(li): the shared expert, not waited for */
        if (!cc_begin() || !cc_matmul((ColiCudaTensor *)l->sup.gt, E->xn, 0, E->su, 0, n) || !ecc_relu2(E->su, n * l->sup.O) ||
            !cc_matmul((ColiCudaTensor *)l->sdown.gt, E->su, 0, E->sh, 0, n) || !ecc_submit(0)) ecc_fail("the shared expert");
        PROF(PF_SHARED);
        /* the host: routes, the read-ahead's guess, the routed experts */
        memcpy(E->lg_h, cc_ptr(E->dn_lg), (size_t)n * NE * 4);
        route_rows(m, li, E->lg_h, n, E->sel, E->wt);
        PROF(PF_ROUTE);
        memcpy(E->xn_h, cc_ptr(E->dn_xn), nH * 4);
        if (pf) { memcpy(E->pf_h, cc_ptr(E->dn_pf), (size_t)NE * 4); g_pf_lg = E->pf_h; }
        routed_sum(m, li, E->xn_h, n, E->sel, E->wt, E->r_h);
        g_pf_lg = NULL;
        PROF(PF_EXPERTS);
        memcpy(cc_ptr(E->up_r), E->r_h, nH * 4);
    }
    /* the last FFN joins, the final norm, the head */
    PROF0;
    if (!cc_begin() || !ecc_join(m, L - 1, n)) ecc_fail("the last layer's FFN");
    const int from = logits && !all_rows ? n - 1 : 0, rows = n - from;
    if (logits) {
        const int V = c->vocab;
        if (!ecc_norm(E->h, (size_t)from * H, E->o_final, E->xn, 0, rows, H, c->eps) ||
            !cc_matmul((ColiCudaTensor *)m->head.gt, E->xn, 0, E->lo, 0, rows) || !cc_copy(E->dn_lo, 0, E->lo, 0, (size_t)rows * V))
            ecc_fail("the head");
    }
    if (!ecc_submit(1)) ecc_fail("the head");
    if (logits) memcpy(logits, cc_ptr(E->dn_lo), (size_t)rows * c->vocab * 4);
    PROF(PF_HEAD);
    E->steps++;
    return 1;
}
#endif
