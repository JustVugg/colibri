/* inkling2_cuchain_prompt.h -- a prompt's experts on the device, included by inkling2_cuchain.h before
 * ink2cc_forward, which calls them: the routing on the host as inkling.c computes it (the same
 * fma), the MoE step on the device, and the super-batch over several windows (visit-major) with the
 * VRAM it reserves. */

/* ---- the routing on the host, and the MoE step --------------------------------------------------- */

/* Probe compiled inside inkling.c's TU with the exact same compiler flags as ink_vk_moe's
 * `os[d] += wk * cp[d]` loop (line 3259), detecting whether the host contracted FMA. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void ink2cc_fma_probe_acc(float *os, float wk, const float *cp, int D) {
    for (int d = 0; d < D; d++) os[d] += wk * cp[d];
}
static int ink2cc_host_fma(void) {
    static int fma = -1;
    if (fma < 0) {
        float os[32], cp[32];
        const float a = 1.0f + 0x1p-23f;
        const float c = -1.0f - 0x1p-22f;
        for (int d = 0; d < 32; d++) { os[d] = c; cp[d] = a; }
        ink2cc_fma_probe_acc(os, a, cp, 32);
        fma = os[0] != 0.f ? 1 : 0;
    }
    return fma;
}
/* Bit-exact per-token routing matching inkling.c's moe_ex: hoisted sigmoidf with
 * auto-vectorization disabled so GCC does not replace the scalar expf with libmvec's _ZGVdN8v_expf. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#elif defined(__clang__)
__attribute__((noinline))
#endif
static void ink2cc_route_row(const float *lg, const float *rbias, int E, int K, int layer,
                             float route_scale_rgs, float topp, int *si, float *w, int *keff_out) {
    float sig[CC_ROUTE_EMAX];
    float sc[CC_ROUTE_EMAX];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (int e = 0; e < E; e++) {
        float s = sigmoidf(lg[e]);
        sig[e] = s;
        sc[e] = s + rbias[e];
    }
    for (int kk = 0; kk < K; kk++) {
        int best = -1; float bv = -1e30f;
        for (int e = 0; e < E; e++) {
            int taken = 0; for (int j = 0; j < kk; j++) if (si[j] == e) { taken = 1; break; }
            if (!taken && sc[e] > bv) { bv = sc[e]; best = e; }
        }
        si[kk] = rt_router_pick(best, kk, E, layer);
    }
    float sum = 0.f;
    for (int kk = 0; kk < K; kk++) { w[kk] = sig[si[kk]]; sum += w[kk]; }
    for (int kk = 0; kk < K; kk++) w[kk] *= route_scale_rgs / sum;
    int ke = K;
    if (topp > 0.f && topp < 1.f) {
        for (int a = 1; a < K; a++) {
            int ii = si[a]; float ww = w[a]; int b = a - 1;
            while (b >= 0 && w[b] < ww) { w[b + 1] = w[b]; si[b + 1] = si[b]; b--; }
            w[b + 1] = ww; si[b + 1] = ii;
        }
        float tot = 1e-20f; for (int kk = 0; kk < K; kk++) tot += w[kk];
        float cum = 0.f;
        for (int kk = 0; kk < K; kk++) {
            cum += w[kk];
            if (cum >= topp * tot) { ke = kk + 1; break; }
        }
    }
    *keff_out = ke;
}
static int ink2cc_pf_scratch(Ink2CuChain *ch, int n, int K, int E) {
    if (n > ch->pf_cap) {
        size_t nk = (size_t)n * K;
        int *idx = realloc(ch->pf_idx, nk * sizeof(int)); if (!idx) return 0; ch->pf_idx = idx;
        int *keff = realloc(ch->pf_keff, (size_t)n * sizeof(int)); if (!keff) return 0; ch->pf_keff = keff;
        int *ib = realloc(ch->pf_ib, nk * sizeof(int)); if (!ib) return 0; ch->pf_ib = ib;
        int *pos = realloc(ch->pf_pos, nk * sizeof(int)); if (!pos) return 0; ch->pf_pos = pos;
        int *tok = realloc(ch->pf_tok, nk * sizeof(int)); if (!tok) return 0; ch->pf_tok = tok;
        int *exp = realloc(ch->pf_exp, nk * sizeof(int)); if (!exp) return 0; ch->pf_exp = exp;
        float *wgt = realloc(ch->pf_wgt, nk * sizeof(float)); if (!wgt) return 0; ch->pf_wgt = wgt;
        float *weff = realloc(ch->pf_weff, nk * sizeof(float)); if (!weff) return 0; ch->pf_weff = weff;
        ch->pf_cap = n;
    }
    if (E > ch->pf_ecap) {
        int *ofs = realloc(ch->pf_ofs, (size_t)E * sizeof(int)); if (!ofs) return 0; ch->pf_ofs = ofs;
        int *cnt = realloc(ch->pf_cnt, (size_t)E * sizeof(int)); if (!cnt) return 0; ch->pf_cnt = cnt;
        int *cur = realloc(ch->pf_cur, (size_t)E * sizeof(int)); if (!cur) return 0; ch->pf_cur = cur;
        ch->pf_ecap = E;
    }
    return 1;
}
static int ink2cc_pf_moe_step(Ink2CuChain *ch, Model *m, const Layer *l, int i, int n, const float *lgd) {
    Cfg *c = &m->c;
    const int E = c->n_experts, K = c->topk;
    if (!ink2cc_pf_scratch(ch, n, K, E)) return 0;
    const float rscale = c->route_scale * l->rgs;
    #pragma omp parallel for schedule(static) if (n >= 64)
    for (int s = 0; s < n; s++) {
        ink2cc_route_row(lgd + (size_t)s * E, l->rbias, E, K, i, rscale, g_topp,
                         ch->pf_idx + (size_t)s * K, ch->pf_wgt + (size_t)s * K, &ch->pf_keff[s]);
    }
    memset(ch->pf_cnt, 0, (size_t)E * sizeof(int));
    const int xscaled = l->xgsc != NULL;
    for (int s = 0; s < n; s++) {
        m->ereq += (uint64_t)K;
        m->euse += (uint64_t)ch->pf_keff[s];
        for (int kk = 0; kk < K; kk++) {
            const int j = s * K + kk;
            const int e = kk < ch->pf_keff[s] ? ch->pf_idx[j] : -1;
            ch->pf_ib[j] = e;
            if (e < 0) {
                ch->pf_pos[j] = -1;
                ch->pf_weff[j] = 0.f;
                continue;
            }
            if (m->eusage && m->eusage[i]) m->eusage[i][e]++;
            ehit_mark(m, i, e);
            ch->pf_weff[j] = xscaled ? ch->pf_wgt[j] * l->xdsc[e] : ch->pf_wgt[j];
            ch->pf_cnt[e]++;
        }
    }
    cut_dev_count(i, n, K, ch->pf_ib);
    int tot = 0;
    for (int e = 0; e < E; e++) { ch->pf_ofs[e] = tot; ch->pf_cur[e] = tot; tot += ch->pf_cnt[e]; }
    for (int j = 0; j < n * K; j++) {
        const int e = ch->pf_ib[j];
        if (e < 0) continue;
        const int pos = ch->pf_cur[e]++;
        ch->pf_tok[pos] = j / K;
        ch->pf_exp[pos] = e;
        ch->pf_pos[j] = pos;
    }
    CcInk2PrefillMoe pm;
    memset(&pm, 0, sizeof pm);
    pm.S = n; pm.E = E; pm.K = K; pm.D = c->hidden; pm.I = c->moe_inter;
    pm.fmt = ch->dm_fmt[i]; pm.fmt_d = ch->dm_fmtd[i]; pm.tot = tot;
    pm.xscaled = xscaled; pm.host_fma = ink2cc_host_fma();
    pm.act_a = c->gate_cap; pm.act_b = c->up_cap;
    pm.tabh = ch->dm_tabh + (size_t)i * E;
    pm.xgsc = xscaled ? l->xgsc : NULL;
    pm.xdsc = xscaled ? l->xdsc : NULL;
    pm.ofs = ch->pf_ofs; pm.cnt = ch->pf_cnt;
    pm.tok_of_pos = ch->pf_tok; pm.exp_of_pos = ch->pf_exp;
    pm.pos_of_rk = ch->pf_pos; pm.w_eff = ch->pf_weff;
    pm.dev_routed = 0;
    pm.moe_rows = 0;
    if (!cc_ink2_prefill_moe(ch->nq, ch->mo, &pm)) return 0;
    ch->dm_layers++;
    return 1;
}
/* the host's light dispatch, after the device's ink2_pf_route_dev has written cnt[0..127] to CC_DOWN */
static int ink2cc_pf_moe_dev_step(Ink2CuChain *ch, Model *m, const Layer *l, int i, int n, const int *cnt) {
    Cfg *c = &m->c;
    const int E = c->n_experts, K = c->topk;
    int ofs[128];
    int tot = 0;
    m->ereq += (uint64_t)n * (uint64_t)K;
    m->euse += (uint64_t)n * (uint64_t)K;
    for (int e = 0; e < E; e++) {
        const int ne = cnt[e];
        ofs[e] = tot;
        tot += ne;
        if (ne > 0) {
            if (m->eusage && m->eusage[i]) m->eusage[i][e] += (uint32_t)ne;
            ehit_mark(m, i, e);
        }
    }
    cut_dev_count_hist(i, n, E, cnt);
    CcInk2PrefillMoe pm;
    memset(&pm, 0, sizeof pm);
    pm.S = n; pm.E = E; pm.K = K; pm.D = c->hidden; pm.I = c->moe_inter;
    pm.fmt = ch->dm_fmt[i]; pm.fmt_d = ch->dm_fmtd[i]; pm.tot = tot;
    pm.xscaled = l->xgsc != NULL; pm.host_fma = 1;
    pm.act_a = c->gate_cap; pm.act_b = c->up_cap;
    pm.tabh = ch->dm_tabh + (size_t)i * E;
    pm.xgsc = pm.xscaled ? l->xgsc : NULL;
    pm.xdsc = pm.xscaled ? l->xdsc : NULL;
    pm.ofs = ofs; pm.cnt = cnt;
    pm.dev_routed = 1;
    pm.moe_rows = 1;
    if (!cc_ink2_prefill_moe(ch->nq, ch->mo, &pm)) return 0;
    ch->dm_layers++;
    return 1;
}
