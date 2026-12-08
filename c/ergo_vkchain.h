/* ergo_vkchain.h -- Ergo's dense layers as frames on the Vulkan chain (vk_chain.h): ergo_cuchain.h's
 * frames on a Vulkan device, included once by ergo.c in a COLI_VULKAN build before forward, which hands
 * it a step of up to ERGO_VK_CHAIN_ROWS rows (16: a decode token, a speculative verify) first.
 *
 * With the dense matrices on the device one coli_vk_matmul at a time (dense_to_gpu), a decode token
 * made five host round trips a layer, about 95 of a token's 744 ms on an RTX PRO 4000 through Vulkan
 * (ERGO_PROF). Here, as on CUDA, the residual stream stays on the device from layer to layer and the
 * host takes part twice a layer:
 *   frame A(l): the FFN of layer l - 1 joins the stream (the routed sum the host sent plus the shared
 *     expert under its norm, or the dense MLP's output; the post-FFN norm and the residual gate), then
 *     layer l's input norm and q/k/v, down to the host; waited for;
 *   host: the q and k norms, RoPE and the attention over the host's KV cache (attention_core);
 *   frame B(l): o, the post-attention norm and residual gate, the FFN norm; the dense layer's MLP on to
 *     A(l + 1) without a wait; for a MoE layer the router's logits and the normed rows down, with the
 *     next MoE layer's logits over this residual for the read-ahead; waited for;
 *   frame S(l), not waited for: the shared expert, beside the host's routed experts (the Vulkan expert
 *     tier's share, ergo_vktier.h, on the tier's queue, and the CPU's);
 *   host: the routes, the routed experts, their weighted sum up.
 * The last frame joins the last FFN and runs the final norm and the head, the logits down.
 *
 * The chain's matrices are the per-row GEMV at every row count (vkc_gemm_rows(0)): a verify's rows get
 * a decode step's bits, so the drafts take what one token at a time would have produced. The host's KV
 * cache stays the only one, so a step the chain does not take (a prompt block; ERGO_TRACE) runs on the
 * per-matrix path, on the same state. A frame that fails stops the engine: a sliding layer's ring has
 * already taken the step's rows. ERGO_VK_CHAIN=0: off. */
#ifndef ERGO_VKCHAIN_H
#define ERGO_VKCHAIN_H
#ifdef COLI_VULKAN
#include "vk_chain.h"

enum { EV_IN, EV_PA, EV_FFN, EV_PF, EV_SN, EV_GAB, EV_GAR, EV_GFB, EV_GFR, EV_NW };   /* a layer's vectors in prm */

typedef struct {
    int ok, rows, qkv, qd, H;
    VkcBuf *prm;                    /* every layer's norms and gate vectors, then the final norm */
    size_t o_final;
    VkcBuf *h, *xn, *qk, *ctx, *t, *b, *su, *sh, *rs, *lg, *pf, *lo;           /* the device's */
    VkcBuf *up_x, *up_ctx, *up_r;                                              /* host -> device */
    VkcBuf *dn_qkv, *dn_xn, *dn_lg, *dn_pf, *dn_lo;                            /* device -> host */
    float *qkv_h, *ctx_h, *r_h, *xn_h, *lg_h, *pf_h;                          /* the host's working copies */
    int *sel; float *wt;
    unsigned long long steps, frames;
    double wait_ms;
} ErgoVc;
static ErgoVc g_evc;

static inline size_t evc_w(int li, int k) { return ((size_t)li * EV_NW + (size_t)k) * (size_t)g_evc.H; }

/* The chain, when every dense matrix and router is on the device; 0: the per-matrix path stays. After
 * dense_to_gpu, before the expert tier sizes itself from what is free. */
static int evc_init(Model *m) {
    ErgoVc *E = &g_evc;
    Cfg *c = &m->c;
    memset(E, 0, sizeof *E);
    const char *on = getenv("ERGO_VK_CHAIN");
    if (g_gpu != 2 || (on && *on == '0') || getenv("ERGO_TRACE")) return 0;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, V = c->vocab;
    const int qd = c->heads * c->head_dim, QKV = qd + 2 * c->kv_heads * c->head_dim;
    const char *why = NULL;
    int F = 0;
    for (int li = 0; li < L && !why; li++) {
        Layer *l = &m->L[li];
        if (!l->qkv.gt || !l->o.gt) why = "an attention matrix is not on the device";
        else if (c->moe[li] && (!l->sup.gt || !l->sdown.gt || !l->rdw.gt)) why = "a shared expert or a router is not on the device";
        else if (!c->moe[li] && (!l->up.gt || !l->down.gt)) why = "the dense layer's MLP is not on the device";
        const int f = c->moe[li] ? l->sup.O : l->up.O;
        if (f > F) F = f;
    }
    if (!why && !m->head.gt) why = "the head is not on the device";
    if (!why && !vkc_init()) why = "the chain did not start";
    if (why) { fprintf(stderr, "[ergo] Vulkan chain off: %s; the per-matrix path\n", why); return 0; }
    atexit(vkc_shutdown_all);
    vkc_gemm_rows(0);   /* a verify's rows as a decode step's: the GEMV at every row count */
    int R = env_int("ERGO_VK_CHAIN_ROWS", 16);
    if (R < 1) R = 1;
    if (R > 64) R = 64;
    E->rows = R; E->qkv = QKV; E->qd = qd; E->H = H;
    const size_t RH = (size_t)R * H * 4;
    const size_t nprm = (size_t)L * EV_NW * H + H;
    E->prm = vkc_buf(nprm * 4, VKC_DEV);
    E->h = vkc_buf(RH, VKC_DEV); E->xn = vkc_buf(RH, VKC_DEV); E->t = vkc_buf(RH, VKC_DEV); E->b = vkc_buf(RH, VKC_DEV);
    E->sh = vkc_buf(RH, VKC_DEV); E->rs = vkc_buf(RH, VKC_DEV);
    E->qk = vkc_buf((size_t)R * QKV * 4, VKC_DEV); E->ctx = vkc_buf((size_t)R * qd * 4, VKC_DEV);
    E->su = vkc_buf((size_t)R * F * 4, VKC_DEV);
    E->lg = vkc_buf((size_t)R * NE * 4, VKC_DEV); E->pf = vkc_buf((size_t)NE * 4, VKC_DEV);
    E->lo = vkc_buf((size_t)R * V * 4, VKC_DEV);
    E->up_x = vkc_buf(RH, VKC_UP); E->up_ctx = vkc_buf((size_t)R * qd * 4, VKC_UP); E->up_r = vkc_buf(RH, VKC_UP);
    E->dn_qkv = vkc_buf((size_t)R * QKV * 4, VKC_DOWN); E->dn_xn = vkc_buf(RH, VKC_DOWN);
    E->dn_lg = vkc_buf((size_t)R * NE * 4, VKC_DOWN); E->dn_pf = vkc_buf((size_t)NE * 4, VKC_DOWN);
    E->dn_lo = vkc_buf((size_t)R * V * 4, VKC_DOWN);
    VkcBuf *all[] = {E->prm, E->h, E->xn, E->t, E->b, E->sh, E->rs, E->qk, E->ctx, E->su, E->lg, E->pf, E->lo,
                     E->up_x, E->up_ctx, E->up_r, E->dn_qkv, E->dn_xn, E->dn_lg, E->dn_pf, E->dn_lo};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++)
        if (!all[i]) { fprintf(stderr, "[ergo] Vulkan chain off: its buffers did not fit; the per-matrix path\n"); return 0; }
    float *p = xmalloc(nprm * 4, "chain parameters");
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        const float *v[EV_NW] = {l->ln_in, l->ln_post_attn, l->ln_ffn, l->ln_post_ffn, c->moe[li] ? l->snorm : NULL,
                                 l->ga_branch, l->ga_resid, l->gf_branch, l->gf_resid};
        for (int k = 0; k < EV_NW; k++) {
            float *dst = p + evc_w(li, k);
            if (v[k]) memcpy(dst, v[k], (size_t)H * 4); else for (int i = 0; i < H; i++) dst[i] = 1.f;
        }
    }
    E->o_final = (size_t)L * EV_NW * H;
    memcpy(p + E->o_final, m->norm, (size_t)H * 4);
    const int up_ok = vkc_begin() && vkc_write(E->prm, 0, p, nprm * 4) && vkc_submit(1);
    free(p);
    if (!up_ok) { fprintf(stderr, "[ergo] Vulkan chain off: its parameters did not reach the device; the per-matrix path\n"); return 0; }
    E->qkv_h = xmalloc((size_t)R * QKV * 4, "chain qkv"); E->ctx_h = xmalloc((size_t)R * qd * 4, "chain attention");
    E->r_h = xmalloc(RH, "chain routed sum"); E->xn_h = xmalloc(RH, "chain rows");
    E->lg_h = xmalloc((size_t)R * NE * 4, "chain logits"); E->pf_h = xmalloc((size_t)NE * 4, "chain read-ahead");
    E->sel = xmalloc((size_t)R * c->topk * sizeof(int), "chain routes"); E->wt = xmalloc((size_t)R * c->topk * 4, "chain weights");
    E->ok = 1;
    fprintf(stderr, "[ergo] Vulkan chain: steps of up to %d rows a layer at a time on the device, the host for the attention "
                    "and the routed experts (ERGO_VK_CHAIN=0: the per-matrix path)\n", R);
    return 1;
}

/* rows [0, n) of D floats each through RMSNorm with the weights at w_off */
static int evc_norm(VkcBuf *x, size_t x_off, size_t w_off, VkcBuf *y, size_t y_off, int n, int D, float eps) {
    VkcNorm p = {n, D, 1, (int)x_off, D, 0, (int)y_off, D, 0, (int)w_off, 0, 0, eps, 1.f};
    return vkc_norm(x, g_evc.prm, y, &p);
}
/* h = gate_b * norm(branch) + gate_r * h, the sandwich's second norm (ergo.c gate_in) */
static int evc_gate_in(VkcBuf *branch, int li, int ln, int gb, int gr, int n, int H, float eps) {
    ErgoVc *E = &g_evc;
    if (!evc_norm(branch, 0, evc_w(li, ln), E->b, 0, n, H, eps)) return 0;
    VkcEw g = {VKC_EW_RESGATE, n * H, H, 0, 0, 0, 0, 0, 0, (int)evc_w(li, gr), (int)evc_w(li, gb), 1.f};
    return vkc_ew(E->h, E->b, E->h, E->prm, E->prm, &g);
}
static int evc_relu2(VkcBuf *x, int n) {
    VkcEw p = {VKC_EW_RELU2, n, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return vkc_ew(x, x, NULL, NULL, NULL, &p);
}
/* layer li's FFN into the stream: t holds the dense MLP's output, or rs (the routed sum) and sh */
static int evc_join(Model *m, int li, int n) {
    ErgoVc *E = &g_evc;
    const int H = m->c.hidden;
    if (m->c.moe[li]) {
        VkcEw add = {VKC_EW_ADD, n * H, H, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        if (!vkc_copy(E->rs, 0, E->up_r, 0, (size_t)n * H) || !evc_norm(E->sh, 0, evc_w(li, EV_SN), E->sh, 0, n, H, m->c.eps) ||
            !vkc_ew(E->t, E->rs, E->sh, NULL, NULL, &add)) return 0;
    }
    return evc_gate_in(E->t, li, EV_PF, EV_GFB, EV_GFR, n, H, m->c.eps);
}
static int evc_submit(int wait) {
    const double t0 = wait ? now_s() : 0;
    const int ok = vkc_submit(wait);
    if (wait) g_evc.wait_ms += (now_s() - t0) * 1e3;
    g_evc.frames++;
    return ok;
}
static void evc_fail(const char *where) {
    fprintf(stderr, "[ergo] Vulkan chain: %s failed on the device (lost %d); a sliding layer's ring already holds the step's "
                    "rows, so it cannot run again -- stopping\n", where, vkc_lost());
    exit(1);
}

/* One step of n rows at m->pos through the chain (forward's contract: logits NULL, [n, V] with all_rows,
 * else [V] for the last row); 0 when it does not take it. */
static int evc_forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    ErgoVc *E = &g_evc;
    if (!E->ok || n < 1 || n > E->rows) return 0;
    Cfg *c = &m->c;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, QKV = E->qkv, qd = E->qd;
    const size_t nH = (size_t)n * H;
    embed_rows(m, ids, n, E->r_h);
    memcpy(vkc_ptr(E->up_x), E->r_h, nH * 4);
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        PROF0;
        /* A(li): the FFN before joins, the input norm, q/k/v */
        if (!vkc_begin()) evc_fail("a frame");
        int ok = li == 0 ? vkc_copy(E->h, 0, E->up_x, 0, nH) : evc_join(m, li - 1, n);
        ok = ok && evc_norm(E->h, 0, evc_w(li, EV_IN), E->xn, 0, n, H, c->eps) &&
             vkc_matmul((ColiVkTensor *)l->qkv.gt, E->xn, 0, E->qk, 0, n) &&
             vkc_copy(E->dn_qkv, 0, E->qk, 0, (size_t)n * QKV);
        if (!ok || !evc_submit(1)) evc_fail("q/k/v");
        PROF(PF_QKV);
        memcpy(E->qkv_h, vkc_ptr(E->dn_qkv), (size_t)n * QKV * 4);
        const double ta = now_s();
        attention_core(m, li, E->qkv_h, n, m->pos, E->ctx_h);
        m->t_attn += now_s() - ta;
        _pt0 = g_prof_on ? now_s() : 0;
        memcpy(vkc_ptr(E->up_ctx), E->ctx_h, (size_t)n * qd * 4);
        /* B(li): o, the attention's gate, the FFN norm, then the dense MLP or the router */
        if (!vkc_begin()) evc_fail("a frame");
        ok = vkc_copy(E->ctx, 0, E->up_ctx, 0, (size_t)n * qd) &&
             vkc_matmul((ColiVkTensor *)l->o.gt, E->ctx, 0, E->t, 0, n) &&
             evc_gate_in(E->t, li, EV_PA, EV_GAB, EV_GAR, n, H, c->eps) &&
             evc_norm(E->h, 0, evc_w(li, EV_FFN), E->xn, 0, n, H, c->eps);
        if (!c->moe[li]) {
            ok = ok && vkc_matmul((ColiVkTensor *)l->up.gt, E->xn, 0, E->su, 0, n) && evc_relu2(E->su, n * l->up.O) &&
                 vkc_matmul((ColiVkTensor *)l->down.gt, E->su, 0, E->t, 0, n);
            if (!ok || !evc_submit(0)) evc_fail("the dense MLP");
            PROF(PF_SHARED);
            continue;
        }
        int nl = li + 1;
        while (nl < L && !c->moe[nl]) nl++;
        const int pf = n == 1 && nl < L && g_pf_k != 0 && m->L[nl].rdw.gt;   /* g_pf_k -1: not decided yet */
        ok = ok && vkc_matmul((ColiVkTensor *)l->rdw.gt, E->xn, 0, E->lg, 0, n) &&
             vkc_copy(E->dn_lg, 0, E->lg, 0, (size_t)n * NE) && vkc_copy(E->dn_xn, 0, E->xn, 0, nH);
        if (pf) ok = ok && evc_norm(E->h, 0, evc_w(nl, EV_FFN), E->b, 0, 1, H, c->eps) &&
                     vkc_matmul((ColiVkTensor *)m->L[nl].rdw.gt, E->b, 0, E->pf, 0, 1) && vkc_copy(E->dn_pf, 0, E->pf, 0, (size_t)NE);
        if (!ok || !evc_submit(1)) evc_fail("o and the router");
        PROF(PF_O);
        /* S(li): the shared expert, not waited for */
        if (!vkc_begin() || !vkc_matmul((ColiVkTensor *)l->sup.gt, E->xn, 0, E->su, 0, n) || !evc_relu2(E->su, n * l->sup.O) ||
            !vkc_matmul((ColiVkTensor *)l->sdown.gt, E->su, 0, E->sh, 0, n) || !evc_submit(0)) evc_fail("the shared expert");
        PROF(PF_SHARED);
        /* the host: routes, the read-ahead's guess, the routed experts */
        memcpy(E->lg_h, vkc_ptr(E->dn_lg), (size_t)n * NE * 4);
        route_rows(m, li, E->lg_h, n, E->sel, E->wt);
        PROF(PF_ROUTE);
        memcpy(E->xn_h, vkc_ptr(E->dn_xn), nH * 4);
        if (pf) { memcpy(E->pf_h, vkc_ptr(E->dn_pf), (size_t)NE * 4); g_pf_lg = E->pf_h; }
        routed_sum(m, li, E->xn_h, n, E->sel, E->wt, E->r_h);
        g_pf_lg = NULL;
        PROF(PF_EXPERTS);
        memcpy(vkc_ptr(E->up_r), E->r_h, nH * 4);
    }
    /* the last FFN joins, the final norm, the head */
    PROF0;
    if (!vkc_begin() || !evc_join(m, L - 1, n)) evc_fail("the last layer's FFN");
    const int from = logits && !all_rows ? n - 1 : 0, rows = n - from;
    if (logits) {
        const int V = c->vocab;
        if (!evc_norm(E->h, (size_t)from * H, E->o_final, E->xn, 0, rows, H, c->eps) ||
            !vkc_matmul((ColiVkTensor *)m->head.gt, E->xn, 0, E->lo, 0, rows) || !vkc_copy(E->dn_lo, 0, E->lo, 0, (size_t)rows * V))
            evc_fail("the head");
    }
    if (!evc_submit(1)) evc_fail("the head");
    if (logits) memcpy(logits, vkc_ptr(E->dn_lo), (size_t)rows * c->vocab * 4);
    PROF(PF_HEAD);
    E->steps++;
    return 1;
}
#endif
#endif
