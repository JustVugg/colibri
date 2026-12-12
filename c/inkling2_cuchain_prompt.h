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

/* ---- the super-batch over several windows (visit-major) ------------------------------------------ */

/* Keep the owned descriptor even if rebinding it to a new range is refused. */
static CcBuf *ink2cc_vm_rows_view(CcBuf **owner, CcBuf *base, int off, int rows, size_t width) {
    CcBuf *v = cc_ink2_buf_view(*owner, base, (size_t)off * width * sizeof(float), (size_t)rows * width * sizeof(float));
    if (v) *owner = v;
    return v;
}
static int ink2cc_vm_bind_window(Ink2CuChain *ch, int slot, int off, int rows, int D, int need_nq, size_t lmeta_row) {
    Ink2VmViews *v = &ch->vm_views[slot];
    return ink2cc_vm_rows_view(&v->x, ch->vm_x, off, rows, D) &&
           ink2cc_vm_rows_view(&v->blk, ch->vm_blk, off, rows, (size_t)ch->maxb * D) &&
           (!need_nq || ink2cc_vm_rows_view(&v->nq, ch->vm_nq, off, rows, D)) &&
           (!lmeta_row || (ink2cc_vm_rows_view(&v->xpre, ch->vm_xpre, off, rows, D) &&
                           ink2cc_vm_rows_view(&v->pblk, ch->vm_pblk, off, rows, (size_t)2 * D) &&
                           ink2cc_vm_rows_view(&v->lmeta, ch->vm_lmeta, off, rows, lmeta_row)));
}
static void ink2cc_vm_select_window(Ink2CuChain *ch, int slot, int fp16_nq) {
    const Ink2VmViews *v = &ch->vm_views[slot];
    ch->vw_x = v->x; ch->vw_blk = v->blk; ch->vw_nq = fp16_nq ? ch->nq : v->nq;
    ch->vw_xpre = v->xpre; ch->vw_pblk = v->pblk; ch->vw_lmeta = v->lmeta;
}
static void ink2cc_vm_free(Ink2CuChain *ch) {
    ink2cc_vm_buffers_free(ch);
    if (ink2_prefill_super_batch_on()) {
        CcInk2PrefillMoeVm rel;
        memset(&rel, 0, sizeof rel);
        rel.E = 128; rel.K = 8; rel.D = 2304; rel.I = 1152; rel.n_wins = 1;
        (void)cc_ink2_prefill_moe_vm_prep(NULL, &rel);
    }
}

static int ink2cc_vm_reserve(Ink2CuChain *ch, Model *m, int n_vm_wins, int rows, int vm_fp16_nq) {
    Cfg *c = &m->c;
    const size_t D = (size_t)c->hidden, E = (size_t)c->n_experts;
    const int lp = c->loop_p > 1, nl_loop = lp ? (c->loop_e - c->loop_s) : 0;
    const size_t lmeta_row = lp ? (size_t)((12 * nl_loop + 3 + 3) & ~3) : 0;
    /* COLI_CUDA_INK2_VM_WINS: the most windows in the super-batch (16); below 2, none. Read once */
    static int wins = 0, wins_read = 0;
    if (!wins_read) { const char *ew = getenv("COLI_CUDA_INK2_VM_WINS"); wins = (ew && *ew) ? atoi(ew) : 16; wins_read = 1; }
    if (wins < 2) return 0;
    int cap_w = wins < 16 ? wins : 16;
    if (cap_w > n_vm_wins) cap_w = n_vm_wins;
    if (cap_w < 2) return 0;

    int has_q8_moe = 0;
    for (int i = 0; i < c->n_layers; i++) if (ch->dm_fmt[i] == 108) { has_q8_moe = 1; break; }
    const size_t nq_b = vm_fp16_nq ? (D * 2) : (D * 4 + (has_q8_moe ? D * 2 : 0));
    const size_t per_row = (1 + (size_t)ch->maxb + (lp ? 3 : 0) + (size_t)c->topk) * D * 4 + nq_b + lmeta_row * 4 + 96;
    const size_t per_win = (size_t)rows * per_row;
    const size_t cur_vm = cc_bytes(ch->vm_x) + cc_bytes(ch->vm_blk) + cc_bytes(ch->vm_nq) +
                          cc_bytes(ch->vm_xpre) + cc_bytes(ch->vm_pblk) + cc_bytes(ch->vm_lmeta) +
                          coli_cuda_ink2_vm_reserved_bytes(g_ink_cuda_dev);
    size_t free_b = 0, tot_b = 0;
    if (coli_cuda_mem_info(g_ink_cuda_dev, &free_b, &tot_b)) {
        const size_t avail = free_b + cur_vm;
        const size_t margin = (224ULL << 20) + (18ULL << 20);
        if (avail <= margin + 2 * per_win) return 0;
        int fit_w = (int)((avail - margin) / per_win);
        if (fit_w < cap_w) cap_w = fit_w;
    }
    if (cap_w < 2) return 0;
    const int n_sb = (n_vm_wins + cap_w - 1) / cap_w;
    int C_try = (n_vm_wins + n_sb - 1) / n_sb;
    if (C_try < 2) C_try = 2;

    const int super_batch = ink2_prefill_super_batch_on();
    const int dev_k = super_batch ? CC_DEV_NOZERO : CC_DEV;
    const size_t nq_es = vm_fp16_nq ? 2u : 4u;
    for (; C_try >= 2; C_try--) {
        const size_t mr = (size_t)C_try * (size_t)rows;
        if (mr > 65535u) continue;
        const size_t mr4 = (mr + 3u) & ~(size_t)3u;
        const size_t r4  = ((size_t)rows + 3u) & ~(size_t)3u;
        int win_r0 = rows;
        CcInk2PrefillMoeVm probe;
        memset(&probe, 0, sizeof probe);
        probe.M_sb = (int)mr; probe.n_wins = C_try; probe.E = (int)E; probe.K = c->topk;
        probe.D = (int)D; probe.I = c->moe_inter; probe.win_rows = &win_r0;
        probe.nq_is_fp16 = vm_fp16_nq;
        const int ok_try = super_batch
            ? (cc_ink2_prefill_moe_vm_prep(NULL, &probe) &&
               cc_reserve(&ch->vm_x, mr * D * 4, dev_k) &&
               cc_reserve(&ch->vm_blk, mr * (size_t)ch->maxb * D * 4, dev_k) &&
               cc_reserve(&ch->vm_nq, mr * D * nq_es, dev_k) &&
               cc_reserve(&ch->vm_cntd, (size_t)C_try * E * sizeof(int), CC_DOWN) &&
               cc_reserve(&ch->ts, (mr4 + r4 + 4u * (size_t)rows * (size_t)ch->hmax) * 4, dev_k) &&
               cc_reserve(&ch->ids_up, mr * sizeof(int), dev_k) &&
               (!lp || (cc_reserve(&ch->vm_xpre, mr * D * 4, dev_k) &&
                        cc_reserve(&ch->vm_pblk, mr * 2 * D * 4, dev_k) &&
                        cc_reserve(&ch->vm_lmeta, mr * lmeta_row * 4, dev_k))))
            : (cc_reserve(&ch->vm_x, mr * D * 4, CC_DEV) &&
               cc_reserve(&ch->vm_blk, mr * (size_t)ch->maxb * D * 4, CC_DEV) &&
               cc_reserve(&ch->vm_nq, mr * D * nq_es, CC_DEV) &&
               cc_reserve(&ch->vm_cntd, (size_t)C_try * E * sizeof(int), CC_DOWN) &&
               cc_reserve(&ch->ts, (mr4 + r4 + 4u * (size_t)rows * (size_t)ch->hmax) * 4, CC_DEV) &&
               cc_reserve(&ch->ids_up, mr * sizeof(int), CC_DEV) &&
               (!lp || (cc_reserve(&ch->vm_xpre, mr * D * 4, CC_DEV) &&
                        cc_reserve(&ch->vm_pblk, mr * 2 * D * 4, CC_DEV) &&
                        cc_reserve(&ch->vm_lmeta, mr * lmeta_row * 4, CC_DEV))) &&
               cc_ink2_prefill_moe_vm_prep(NULL, &probe));
        if (ok_try) {
            ch->vm_rows = (int)mr;
            ch->vm_wins = C_try;
            return C_try;
        }
        if (super_batch) ink2cc_vm_free(ch);
    }
    ink2cc_vm_free(ch);
    return 0;
}

/* the views of the batched attention and O_proj, bound inside ink2_pf_l2_arena (unused in phase A): no extra VRAM */
static int ink2cc_vm_attn_groups_bind(Ink2CuChain *ch, int G, int rows, int H, int KV, int hd, int dr, int D, int cap, int local) {
    if (G < 2 || G > 4) return 0;
    const size_t q_cb   = (size_t)rows * (size_t)(H * hd) * sizeof(float);
    const size_t r_cb   = (size_t)rows * (size_t)(H * dr) * sizeof(float);
    const size_t ctx_cb = (size_t)rows * (size_t)(H * hd) * sizeof(uint16_t);
    const size_t a_cb   = (size_t)rows * (size_t)D * sizeof(float);
    const size_t kv_cb  = (size_t)KV * (size_t)cap * 128u * sizeof(uint16_t);
    const size_t off_q   = 0u;
    const size_t off_gt  = off_q   + (size_t)G * q_cb;
    const size_t off_r   = off_gt  + (size_t)G * q_cb;
    const size_t off_ctx = off_r   + (size_t)G * r_cb;
    const size_t off_kv  = off_ctx + (size_t)G * ctx_cb;
    if ((size_t)G * a_cb > (size_t)G * q_cb) return 0;
    ch->grp_q   = cc_ink2_vm_arena_view(ch->grp_q,   off_q,   (size_t)G * q_cb);
    ch->grp_a   = cc_ink2_vm_arena_view(ch->grp_a,   off_q,   (size_t)G * a_cb); /* aliases dead q_g after RelAttn */
    ch->grp_gt  = cc_ink2_vm_arena_view(ch->grp_gt,  off_gt,  (size_t)G * q_cb);
    ch->grp_r   = cc_ink2_vm_arena_view(ch->grp_r,   off_r,   (size_t)G * r_cb);
    ch->grp_ctx = cc_ink2_vm_arena_view(ch->grp_ctx, off_ctx, (size_t)G * ctx_cb);
    if (!ch->grp_q || !ch->grp_a || !ch->grp_gt || !ch->grp_r || !ch->grp_ctx) return 0;
    for (int k = 0; k < G; k++) {
        ch->grp_qw[k]  = cc_ink2_vm_arena_view(ch->grp_qw[k],  off_q  + (size_t)k * q_cb, q_cb);
        ch->grp_gtw[k] = cc_ink2_vm_arena_view(ch->grp_gtw[k], off_gt + (size_t)k * q_cb, q_cb);
        ch->grp_rw[k]  = cc_ink2_vm_arena_view(ch->grp_rw[k],  off_r  + (size_t)k * r_cb, r_cb);
        ch->grp_aw[k]  = cc_ink2_vm_arena_view(ch->grp_aw[k],  off_q  + (size_t)k * a_cb, a_cb);
        if (!ch->grp_qw[k] || !ch->grp_gtw[k] || !ch->grp_rw[k] || !ch->grp_aw[k]) return 0;
    }
    if (local) {
        for (int k = 0; k < G - 1; k++) {
            ch->grp_rk[k] = cc_ink2_vm_arena_view(ch->grp_rk[k], off_kv + (size_t)(2 * k)     * kv_cb, kv_cb);
            ch->grp_rv[k] = cc_ink2_vm_arena_view(ch->grp_rv[k], off_kv + (size_t)(2 * k + 1) * kv_cb, kv_cb);
            if (!ch->grp_rk[k] || !ch->grp_rv[k]) return 0;
        }
    }
    return 1;
}

static int ink2cc_vm_post_attn_win(Ink2CuChain *ch, Model *m, int i, int v, int w, int nw, int off_w, int C_sb, int M_sb,
                                   int rows, int D, int E, int K, int blkn, int B_in, int B_after_attn,
                                   int lp, int ls, int nl_loop, int msg, int loop_prep_ok, int super_batch, int f16_oproj,
                                   int vm_fp16_nq, CcBuf *a_in, int disc_ctx_r) {
    Cfg *c = &m->c;
    Layer *l = &m->L[i];
    int ok = 1;
    if (i % blkn == 0) {
        ok = ink2cc_sconv_oop(ch, a_in, 0, ch->vw_x, 0, ch->vw_x, ch->vw_blk,
                              (size_t)B_in * D, ch->maxb * D, 2, nw, D, 2, i, v, c);
    } else {
        ok = ink2cc_sconv_oop(ch, a_in, 0, ch->vw_x, 0, ch->vw_x, NULL, 0, 0, 1, nw, D, 2, i, v, c);
    }
    if (ok && (!super_batch || nw >= 1024)) {
        if (disc_ctx_r)
            (void)cc_ink2_discard_l2_3(a_in, ch->ctx, ch->r, (size_t)nw * (size_t)D * sizeof(float));
        else
            (void)cc_ink2_discard_l2(a_in, 0, (size_t)nw * (size_t)D * sizeof(float));
    }
    CcInk2PfRouteWin rw;
    memset(&rw, 0, sizeof rw);
    rw.S = nw; rw.E = E; rw.K = K;
    rw.win_idx = w; rw.max_wins = C_sb; rw.row_ofs = off_w; rw.max_rows = M_sb;
    rw.rb_off = ch->o_rb[i];
    rw.rscale = c->route_scale * l->rgs;

    const int fuse_vm_f16 = vm_fp16_nq && f16_oproj && D == 2304;
    const int post_fuse = ink2_prefill_sconv_route_on();
    const int can_fuse_rt = !post_fuse && ink2_prefill_norm_fuse_on() &&
                            (cc_ink2_pf_router_fused(ch->t_router[i], ch->vw_nq, 0, NULL, 0, NULL, 0,
                                                     NULL, NULL, &rw, 0) == 1);
    const int r_post_off = 12 * nl_loop * nw;
    const int can_norm_rt = can_fuse_rt && fuse_vm_f16 && ink2_prefill_norm_fuse_on() && lp && ch->vw_lmeta &&
                            (size_t)(r_post_off + nw) * sizeof(float) <= cc_bytes(ch->vw_lmeta) &&
                            (cc_ink2_pf_router_fused(ch->t_router[i], ch->hq, 0, ch->prm, (int)ch->o_post[i],
                                                     ch->vw_lmeta, r_post_off, NULL, NULL, &rw, 0) == 1);
    const int can_norm_gemm_rt = post_fuse && fuse_vm_f16 && ink2_prefill_norm_fuse_on() && lp && ch->vw_lmeta &&
                                 (size_t)(r_post_off + nw) * sizeof(float) <= cc_bytes(ch->vw_lmeta) &&
                                 (cc_ink2_f32_gemm_norm_pf(ch->t_router[i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, nw) == 1);
    int vm_f16_done = 0, router_fused_done = 0;
    if (ok && !msg && B_after_attn >= 1 && B_after_attn <= 4) {
        CcInk2Mix mp = {nw, D, B_after_attn, 0, D, 0, ch->maxb * D, (int)ch->o_mq[i], 0, D,
                        1e-6f, (float)(1.0 / sqrt((double)D))};
        if (fuse_vm_f16) {
            ok = cc_ink2_mix_norm_f16(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq,
                                      ch->vm_nq, (size_t)off_w * D, 0, &mp, (int)ch->o_post[i], c->eps, 1.f);
            vm_f16_done = ok;
        } else {
            ok = cc_ink2_mix_norm(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, &mp, (int)ch->o_post[i], c->eps, 1.f);
        }
    } else if (ok && msg && loop_prep_ok && B_after_attn >= 1 && B_after_attn <= 4) {
        CcInk2Mix mp = {nw, D, B_after_attn, 0, D, 0, ch->maxb * D, (int)ch->o_mq[i], 0, D,
                        1e-6f, (float)(1.0 / sqrt((double)D))};
        ok = cc_ink2_mix_rms(ch->vw_x, ch->vw_blk, ch->prm, ch->hq, ch->vw_lmeta, r_post_off, &mp, c->eps) &&
             (cc_ink2_loopgate_prep_pf(&ch->t_lg[((size_t)i * 4 + 3) * 3], 1, nl_loop, i - ls, 3,
                                       ch->hq, NULL, NULL, ch->vw_pblk, ch->vw_lmeta, r_post_off,
                                       ch->lz, ch->hq, NULL, NULL, nw) == 1);
        if (ok && can_norm_gemm_rt) {
            CcInk2NormMulti nmp = {nw, D, 1, 0, 0, 0, {(int)ch->o_post[i], 0, 0}, c->eps, 1.f};
            rw.disc_lg = post_fuse ? 1 : 0;
            rw.disc_buf = (post_fuse && nw >= 1024) ? ch->hq : NULL;
            ok = cc_ink2_norm_multi_r(ch->hq, NULL, NULL, ch->prm, NULL, NULL, NULL,
                                      ch->vm_nq, (size_t)off_w * D, NULL, 0, NULL, 0, 0,
                                      ch->vw_lmeta, r_post_off, &nmp) &&
                 (cc_ink2_f32_gemm_norm_pf(ch->t_router[i], ch->hq, 0, ch->prm, (int)ch->o_post[i],
                                           ch->vw_lmeta, r_post_off, ch->lg, 0, nw) == 1) &&
                 cc_ink2_pf_route_win(ch->lg, ch->prm, ch->vm_cntd, &rw);
            vm_f16_done = ok;
            router_fused_done = ok;
        } else if (ok && can_norm_rt) {
            CcInk2NormMulti nmp = {nw, D, 1, 0, 0, 0, {(int)ch->o_post[i], 0, 0}, c->eps, 1.f};
            ok = cc_ink2_norm_multi_r(ch->hq, NULL, NULL, ch->prm, NULL, NULL, NULL,
                                      ch->vm_nq, (size_t)off_w * D, NULL, 0, NULL, 0, 0,
                                      ch->vw_lmeta, r_post_off, &nmp) &&
                 (cc_ink2_pf_router_fused(ch->t_router[i], ch->hq, 0, ch->prm, (int)ch->o_post[i],
                                          ch->vw_lmeta, r_post_off, ch->prm, ch->vm_cntd,
                                          &rw, nw >= 1024 ? 1 : 0) == 1);
            vm_f16_done = ok;
            router_fused_done = ok;
        } else if (ok) {
            if (fuse_vm_f16) {
                CcInk2NormMulti nmp = {nw, D, 1, (nw >= 1024 && ink2_prefill_norm_fuse_on()) ? CC_NORM_DISC_X : 0, 0, 0,
                                       {(int)ch->o_post[i], 0, 0}, c->eps, 1.f};
                ok = cc_ink2_norm_multi_f16(ch->hq, NULL, NULL, ch->prm, ch->vw_nq, NULL, NULL,
                                            ch->vm_nq, (size_t)off_w * D, NULL, 0, NULL, 0, 0, &nmp);
                vm_f16_done = ok;
            } else {
                ok = ink2cc_single_norm(ch->hq, ch->prm, ch->o_post[i], ch->vw_nq, nw, D, c->eps);
            }
        }
    } else if (ok) {
        ok = ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_after_attn, ch->o_mq[i], ch->hq, nw, D) &&
             (fuse_vm_f16 ? (vm_f16_done = ink2cc_norm_f16(ch->hq, ch->prm, ch->o_post[i], ch->vw_nq,
                                                           ch->vm_nq, (size_t)off_w * D, 0, nw, D, c->eps))
                          : ink2cc_single_norm(ch->hq, ch->prm, ch->o_post[i], ch->vw_nq, nw, D, c->eps));
    }
    if (ok && !router_fused_done) {
        if (can_fuse_rt && (!vm_fp16_nq || vm_f16_done)) {
            const int disc_nq = (vm_fp16_nq && vm_f16_done &&
                                 ((f16_oproj && nw >= 1024) || (w + 1 == C_sb && rows >= 1024))) ? 1 : 0;
            ok = (cc_ink2_pf_router_fused(ch->t_router[i], ch->vw_nq, 0, NULL, 0, NULL, 0,
                                          ch->prm, ch->vm_cntd, &rw, disc_nq) == 1);
        } else {
            int rr = cc_ink2_f32_gemm_pf(ch->t_router[i], ch->vw_nq, 0, ch->lg, 0, nw);
            if (rr == 0) ok = 0;
            else if (rr < 0) ok = cc_matmul(ch->t_router[i], ch->vw_nq, 0, ch->lg, 0, nw);
            const int inline_disc_nq = (post_fuse && vm_fp16_nq && nw >= 1024 && (f16_oproj || nw == rows));
            if (ok && vm_fp16_nq) {
                if (!vm_f16_done)
                    ok = cc_ink2_f32_to_f16(ch->nq, ch->vm_nq, (size_t)off_w * D, (size_t)nw * D);
                if (ok && !inline_disc_nq && ((f16_oproj && nw >= 1024) || (w + 1 == C_sb && rows >= 1024)))
                    (void)cc_ink2_discard_l2(ch->nq, 0, (size_t)(f16_oproj ? nw : rows) * (size_t)D * sizeof(float));
            }
            if (ok) {
                rw.disc_lg = post_fuse ? 1 : 0;
                rw.disc_buf = inline_disc_nq ? ch->nq : NULL;
                ok = cc_ink2_pf_route_win(ch->lg, ch->prm, ch->vm_cntd, &rw);
            }
        }
    }
    return ok;
}

/* The views for one super-batch stay valid until its last frame is submitted. */
typedef struct {
    int count, total;
    const int *rows, *ofs;
} Ink2VmWindows;

static void ink2cc_vm_book_experts(Model *m, int i, const Ink2VmWindows *wins, const int *cnt_all) {
    const int E = m->c.n_experts;
    for (int w = 0; w < wins->count; w++) {
        const int *cw = cnt_all + (size_t)w * E;
        for (int e = 0; e < E; e++) {
            const int ne = cw[e];
            if (ne > 0) {
                if (m->eusage && m->eusage[i]) m->eusage[i][e] += (uint32_t)ne;
                ehit_mark(m, i, e);
            }
        }
        cut_dev_count_hist(i, wins->rows[w], E, cw);
    }
}

/* Counts belong to the completed attention frame. Book them before or after enqueueing
 * the experts, never on a failed deferred path. The next layer consumes the scattered rows. */
static int ink2cc_vm_experts(Ink2CuChain *ch, Model *m, int i, int v, const Ink2VmWindows *wins,
                             int vm_fp16_nq, int scatter_sconv, int super_batch) {
    Cfg *c = &m->c;
    Layer *l = &m->L[i];
    const int D = c->hidden, E = c->n_experts, K = c->topk;
    int ok;
    double t1 = now_s();
    const int *cnt_all = (const int *)cc_ptr(ch->vm_cntd);
    const int late_books = ink2_prefill_kv16_direct_on();
    m->ereq += (uint64_t)wins->total * (uint64_t)K;
    m->euse += (uint64_t)wins->total * (uint64_t)K;
    if (!late_books) ink2cc_vm_book_experts(m, i, wins, cnt_all);
    CcInk2PrefillMoeVm vm;
    memset(&vm, 0, sizeof vm);
    vm.M_sb = wins->total; vm.n_wins = wins->count; vm.E = E; vm.K = K; vm.D = D; vm.I = c->moe_inter;
    vm.fmt = ch->dm_fmt[i]; vm.fmt_d = ch->dm_fmtd[i];
    vm.xscaled = l->xgsc != NULL; vm.host_fma = 1;
    vm.act_a = c->gate_cap; vm.act_b = c->up_cap;
    vm.tabh = ch->dm_tabh + (size_t)i * E;
    vm.xgsc = vm.xscaled ? l->xgsc : NULL;
    vm.xdsc = vm.xscaled ? l->xdsc : NULL;
    vm.win_rows = wins->rows; vm.win_ofs = wins->ofs; vm.win_cnt = cnt_all;
    vm.moe_rows = 1;
    vm.nq_is_fp16 = vm_fp16_nq;
    ok = cc_begin() && cc_ink2_prefill_moe_vm_prep(ch->vm_nq, &vm);
    const float fc_m = (float)sqrt((double)(c->conv_k + 1));
    if (scatter_sconv) {
        CcBuf *rin = NULL, *rout = NULL;
        ink2cc_ring_pair(ch, 3, v, &rin, &rout);
        ok = ok && cc_ink2_prefill_moe_vm_scatter_sconv(
            ch->vm_x, ch->prm, rin, rout, 0, wins->total, 0,
            (int)ch->o_cw[3][i], (int)ch->o_csd[(size_t)3 * ch->NS + v], fc_m, vm.host_fma) &&
            cc_ink2_prefill_moe_vm_scatter(&ch->vw_mo, -2, 0, 0, K, D, vm.host_fma, 1);
    } else {
        for (int w = 0; w < wins->count && ok; w++) {
            const int nw = wins->rows[w], off_w = wins->ofs[w];
            CcBuf *x = super_batch ? ch->vm_views[w].x : ink2cc_vm_rows_view(&ch->vm_views[0].x, ch->vm_x, off_w, nw, D);
            if (!x) { ok = 0; break; }
            ok = cc_ink2_prefill_moe_vm_scatter(&ch->vw_mo, w, nw, off_w, K, D, vm.host_fma, 0) &&
                 ink2cc_sconv_oop(ch, ch->vw_mo, 0, x, 0, x, NULL, 0, 0, 1, nw, D, 3, i, v, c);
        }
        ok = ok && cc_ink2_prefill_moe_vm_scatter(&ch->vw_mo, -1, 0, 0, K, D, vm.host_fma, 1);
    }
    if (ok && late_books) ink2cc_vm_book_experts(m, i, wins, cnt_all);
    ch->dm_layers += (unsigned long long)wins->count;
    ch->host_ms += (now_s() - t1) * 1e3;
    return ok;
}

/* When hidden rows are requested every window needs its mix. Otherwise only the
 * final row feeds the head, with the same Q8_0 and normalized fallbacks as decode. */
static int ink2cc_vm_head(Ink2CuChain *ch, const Cfg *c, const Ink2VmWindows *wins,
                          int B, int want_x, int last, int ok, int super_batch) {
    const int D = c->hidden;
    int final_normed = 0, lm_q8_ok = 0;
    const int lm_dec_row = !ink2_gq_exact() && (cc_ink2_l4_caps() & CC_INK2_L4_DEC_ROW);
    if (ok && want_x) {
        for (int w = 0; w < wins->count && ok; w++) {
            const int nw = wins->rows[w], off_w = wins->ofs[w];
            if (!super_batch && !ink2cc_vm_bind_window(ch, 0, off_w, nw, D, 1, 0)) return 0;
            const Ink2VmViews *v = &ch->vm_views[super_batch ? w : 0];
            ok = ink2cc_mix_of(ch, v->blk, v->x, B, ch->o_outq, v->nq, nw, D);
        }
    } else if (ok && last) {
        const int wl = wins->count - 1, nl = wins->rows[wl], off_l = wins->ofs[wl];
        if (!super_batch && !ink2cc_vm_bind_window(ch, 0, off_l, nl, D, 0, 0)) return 0;
        const Ink2VmViews *v = &ch->vm_views[super_batch ? wl : 0];
        if (B >= 1 && B <= 4) {
            CcInk2Mix mp = {1, D, B, (nl - 1) * D, D, (nl - 1) * ch->maxb * D, ch->maxb * D,
                            (int)ch->o_outq, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
            if (lm_dec_row) {
                ok = cc_ink2_mix_norm_q8(v->x, v->blk, ch->prm, ch->fin, ch->nq_q8, &mp, (int)ch->o_final, c->eps, c->mup);
                lm_q8_ok = 1;
            } else {
                ok = cc_ink2_mix_norm(v->x, v->blk, ch->prm, ch->fin, &mp, (int)ch->o_final, c->eps, c->mup);
            }
            final_normed = 1;
        } else {
            ok = ink2cc_mix_of(ch, v->blk, v->x, B, ch->o_outq, ch->hq, nl, D);
        }
    }
    if (ok && last) {
        const int nl = wins->rows[wins->count - 1], off_l = wins->ofs[wins->count - 1];
        if (final_normed) {
            int rlm = lm_q8_ok ? cc_ink2_q8_s1_preq(ch->t_lm, ch->nq_q8, ch->outd) : -1;
            if (rlm == 0) ok = 0;
            else if (rlm < 0) ok = cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
        } else {
            CcBuf *hsrc = want_x ? ch->vm_nq : ch->hq;
            const int row_idx = want_x ? (off_l + nl - 1) : (nl - 1);
            CcInk2NormMulti nm = {1, D, 1, 0, row_idx * D, 0, {(int)ch->o_final, 0, 0}, c->eps, c->mup};
            if (lm_dec_row) {
                ok = cc_ink2_norm_multi_q8(hsrc, NULL, NULL, ch->prm, ch->fin, NULL, NULL, ch->nq_q8, &nm);
                if (ok) {
                    int rlm = cc_ink2_q8_s1_preq(ch->t_lm, ch->nq_q8, ch->outd);
                    if (rlm == 0) ok = 0;
                    else if (rlm < 0) ok = cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
                }
            } else {
                ok = cc_ink2_norm_multi(hsrc, NULL, NULL, ch->prm, ch->fin, NULL, NULL, &nm) &&
                     cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
            }
        }
    }
    return ok;
}

/* the prompt over several windows, visit-major (st = 0..47 outer, w = 0..C_sb-1 inner).
 * Returns 1 when `c0_out` rows were executed, 0 when declined before touching state (the one-window MoE runs
 * instead), or -1 on a device error during an active frame (the caller jumps to `lost`). */
static int ink2cc_forward_vm(Ink2CuChain *ch, Model *m, const float *xh, const int *ids, int use_gpu_emb,
                             int S, int rows, int pos_base, int want_x, float *xfin, float *logit, int *c0_out) {
    *c0_out = 0;
    Cfg *c = &m->c;
    const int D = c->hidden, L = c->n_layers, E = c->n_experts, K = c->topk;
    const int blkn = c->res_block > 0 ? c->res_block : 1;
    const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L, nl_loop = le - ls;
    const int req_caps = CC_INK2_L4_PREFILL_MOE | CC_INK2_L4_FUSIONS | CC_INK2_L4_PF_DEV_ROUTE | CC_INK2_L4_PF_PROJ |
                         CC_INK2_L4_PF_BF16 | CC_INK2_L4_PF_CONV_KV | CC_INK2_L4_PF_MOE_TILES |
                         CC_INK2_L4_PF_VISIT_MAJOR | CC_INK2_L4_MOE_ROWS;
    if (S <= rows || rows <= CC_MOE_FRAME_ROWS || (rows & 63) != 0 ||
        D != 2304 || c->moe_inter != 1152 || E != 128 || K != 8 || c->n_shared != 0 ||
        !ink2cc_fusions_wanted() || !ink2_prefill_moe_on() || !ink2_prefill_dev_route_on() ||
        !ink2_prefill_bf16_on() || !ink2_prefill_conv_kv_on() || !ink2_prefill_moe_tiles_on() || !ink2_prefill_visit_major_on() ||
        ink2_gq_exact() || rt_fp || (g_topp > 0.f && g_topp < 1.f) ||
        (cc_ink2_l4_caps() & req_caps) != req_caps ||
        !ch->rings_alt || !ch->ring_sel) return 0;
    if (lp && (!ch->lg_bf16_ok || c->loop_r != 64 || nl_loop < 1 || nl_loop > 16 || nl_loop != 2 * blkn ||
               (size_t)3 * (size_t)rows * 64 * 4 > cc_bytes(ch->lf))) return 0;
    if (!ch->moe_rows || !ink2cc_dm_ensure(ch, m)) return 0;
    for (int i = 0; i < L; i++) {
        if (!ch->dm_on[i] || (ch->dm_fmt[i] != 140 && ch->dm_fmt[i] != 108) ||
            (ch->dm_fmtd[i] != 140 && ch->dm_fmtd[i] != 108)) return 0;
    }
    for (int v = 0; v < ch->NS; v++) {
        if (rows > ch->cap[v]) return 0;
        if (c->local[v] && pos_base + S > ch->cap[v] &&
            (!ch->kv_ring_k || !ch->kv_ring_v || cc_bytes(ch->kv_ring_k) != cc_bytes(ch->kc[v]))) return 0;
        if (!c->local[v] && pos_base + S > ch->cap[v]) return 0;
    }

    const int tot_wins = (S + rows - 1) / rows;
    const int tail_n = S - (tot_wins - 1) * rows;
    const int n_vm_wins = (tail_n > CC_MOE_FRAME_ROWS) ? tot_wins : (tot_wins - 1);
    if (n_vm_wins < 2) return 0;

    const int super_batch = ink2_prefill_super_batch_on();
    const int fp16_stage = super_batch && ink2_prefill_fp16_stage_on();
    const int f16_oproj = ink2_prefill_f16_oproj_on();
    const int vm_fp16_nq = fp16_stage && !want_x;
    const int scatter_sconv = fp16_stage && c->conv_k == 4 && ch->rings_alt && ch->ring_sel && ink2_prefill_scatter_sconv_on();
    const int C_use = ink2cc_vm_reserve(ch, m, n_vm_wins, rows, vm_fp16_nq);
    if (C_use < 2) return 0;

    const int steps = L + (lp ? (c->loop_p - 1) * nl_loop : 0);
    const size_t lmeta_row = lp ? (size_t)((12 * nl_loop + 3 + 3) & ~3) : 0;

    for (int w0 = 0; w0 < n_vm_wins; ) {
        if (coli_prompt_break()) return 0;
        const int rem_w = n_vm_wins - w0;
        const int rem_sb = (rem_w + C_use - 1) / C_use;
        int C_sb = (rem_w + rem_sb - 1) / rem_sb;
        if (C_sb > C_use) C_sb = C_use;

        int win_rows[32], win_ofs[32];
        int M_sb = 0;
        for (int w = 0; w < C_sb; w++) {
            const int c0_w = (w0 + w) * rows;
            const int nw = (S - c0_w < rows) ? (S - c0_w) : rows;
            win_ofs[w] = M_sb;
            win_rows[w] = nw;
            M_sb += nw;
        }
        const Ink2VmWindows wins = {C_sb, M_sb, win_rows, win_ofs};
        const int c0_sb = w0 * rows, pb_sb = pos_base + c0_sb;
        const int ts_sl = (M_sb + 3) & ~3;
        const int ts_sink = (ts_sl + rows + 3) & ~3;
        if (!ink2cc_sync_expert_layout(ch, m, 1) || !ink2cc_sync_dense_q8_layout(ch, m, 1)) return -1;
        if (!cc_begin()) return -1;
        if (use_gpu_emb) {
            if (!cc_write(ch->ids_up, 0, ids + c0_sb, (size_t)M_sb * sizeof(int)) ||
                !cc_ink2_embd_q8(ch->emb_q8, ch->ids_up, ch->prm, ch->has_emb_norm ? (int)ch->o_emb_norm : -1,
                                 ch->vm_x, M_sb, c->eps))
                return -1;
        } else {
            if (!cc_write(ch->vm_x, 0, xh + (size_t)c0_sb * D, (size_t)M_sb * D * sizeof(float))) return -1;
        }
        if (!ink2cc_push_state(ch, m)) return -1;
        {
            if (ch->vm_ts_cap < (size_t)ts_sink) {
                float *ntp = (float *)realloc(ch->vm_ts_h, (size_t)ts_sink * sizeof(float));
                if (!ntp) return -1;
                ch->vm_ts_h = ntp;
                ch->vm_ts_cap = (size_t)ts_sink;
            }
            float *tp = ch->vm_ts_h;
            memset(tp, 0, (size_t)ts_sink * sizeof(float));
            for (int s = 0; s < M_sb; s++) {
                float t = 1.f;
                if (c->log_floor > 0) {
                    double en = (double)(pb_sb + s + 1) / c->log_floor;
                    if (en > 1.0) t = 1.f + c->log_alpha * (float)log(en);
                }
                tp[s] = t;
            }
            for (int s = 0; s < rows; s++) tp[ts_sl + s] = 1.f;
            if (!cc_write(ch->ts, 0, tp, (size_t)ts_sink * sizeof(float))) return -1;
        }
        if (super_batch) {
            for (int w = 0; w < C_sb; w++) {
                const int nw = win_rows[w], off_w = win_ofs[w];
                if (!ink2cc_vm_bind_window(ch, w, off_w, nw, D, !vm_fp16_nq, lmeta_row)) return -1;
            }
        }

        int ok = 1, B = 0, preB = 0, loop_prep_ok = 0;
        for (int st = 0; st < steps && ok; st++) {
            int i, v, pass = 0;
            if (st < le) i = v = st;
            else if (st < le + (c->loop_p - 1) * nl_loop) {
                pass = 1 + (st - le) / nl_loop; i = ls + (st - le) % nl_loop; v = ink_sl(c, pass, i);
            } else i = v = st - (lp ? (c->loop_p - 1) * nl_loop : 0);
            Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
            const int local = c->local[i], msg = lp && pass > 0, sep = !local || msg;

            int swap_xpre_now = 0;
            if (lp && i == ls) {
                if (pass == 0) { loop_prep_ok = 0; preB = B; }
                else {
                    B = preB; loop_prep_ok = 1;
                    if (pass == c->loop_p - 1 && super_batch && ink2_prefill_norm_fuse_on()) {
                        CcBuf *tx = ch->vm_x; ch->vm_x = ch->vm_xpre; ch->vm_xpre = tx;
                        for (int sw = 0; sw < C_sb; sw++) {
                            Ink2VmViews *views = &ch->vm_views[sw];
                            CcBuf *tv = views->x; views->x = views->xpre; views->xpre = tv;
                        }
                        swap_xpre_now = 1;
                    }
                }
            }
            const int B_in = B;
            const int B_after_attn = (i % blkn == 0) ? (B_in + 1) : B_in;

            /* Phase A: advance all C_sb windows through pre-MoE trunk & on-device routing */
            for (int w = 0; w < C_sb && ok; ) {
                /* G = 2..4 consecutive full windows share one attention launch and one O_proj launch (no extra VRAM):
                 * four in a global layer, two in a local one, where each window after the first takes its own copy
                 * of the KV ring (ink2cc_vm_attn_groups_bind) */
                {
                    int g_try = ink2_prefill_attn_groups_on() ? (local ? 2 : 4) : 1;
                    if (g_try == 4 && (w + 4 > C_sb || win_rows[w + 3] != rows)) g_try = 2;
                    const int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel, cap = ch->cap[v];
                    const int pb_w0 = pb_sb + win_ofs[w];
                    int grp_ok = (g_try >= 2 && w + g_try <= C_sb && super_batch && f16_oproj && rows == 1024 && (pb_w0 & 31) == 0 &&
                                  ch->kvh && ch->dense_p16 == 16 && !ink2_gq_exact() &&
                                  D == 2304 && H == KV * 3 && hd == 128 && dr == 16 && c->conv_k >= 2 && c->conv_k <= 9 &&
                                  ch->rings_alt && ch->ring_sel &&
                                  ink2cc_fusions_wanted() && ink2_prefill_conv_kv_on() && ink2_prefill_flash_attn_on() &&
                                  ink2_prefill_qr_clip_on() && ink2_prefill_imma_on() && ink2_prefill_kv16_direct_on() &&
                                  (cc_ink2_l4_caps() & (CC_INK2_L4_PF_CONV_KV | CC_INK2_L4_PF_PROJ)) == (CC_INK2_L4_PF_CONV_KV | CC_INK2_L4_PF_PROJ) &&
                                  (ch->vs_off + (size_t)rows * (size_t)kvo) * 4 <= cc_bytes(ch->ctx) &&
                                  cc_bytes(ch->a) >= (size_t)rows * (size_t)D * 4 &&
                                  (!sep || cc_bytes(ch->kvs) >= (size_t)rows * (size_t)D * 2) &&
                                  (local ? (rows == cap && cap == c->window && ch->kv_ring_k && ch->kv_ring_v &&
                                            cc_bytes(ch->kv_ring_k) == cc_bytes(ch->kc[v]))
                                         : (pb_w0 + g_try * rows <= cap)) &&
                                  cc_ink2_qkrvag_f16x_ok(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i], rows) &&
                                  cc_ink2_q8_f16x_ok(ch->t_o[i], g_try * rows));
                    for (int k = 0; grp_ok && k < g_try; k++) {
                        if (win_rows[w + k] != rows) grp_ok = 0;
                    }
                    if (grp_ok && !ink2cc_vm_attn_groups_bind(ch, g_try, rows, H, KV, hd, dr, D, cap, local)) grp_ok = 0;
                    if (grp_ok) {
                        const int vm_disc = ink2_prefill_moe_tiles_on() && ink2_prefill_visit_major_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_VISIT_MAJOR);
                        CcInk2RelAttnBatch rb;
                        memset(&rb, 0, sizeof rb);
                        rb.G = g_try;
                        /* Step 1: per-window pre-attn norm/mix + sink/wp + 5mat + KV conv prep */
                        for (int k = 0; k < g_try && ok; k++) {
                            const int wk = w + k, off_k = win_ofs[wk], pb_k = pb_sb + off_k;
                            const int sink_off_k = ts_sink + k * rows * H;
                            ink2cc_vm_select_window(ch, wk, vm_fp16_nq);
                            if (lp && i == ls) {
                                if (pass == 0) {
                                    ok = cc_copy(ch->vw_xpre, 0, ch->vw_x, 0, (size_t)rows * D);
                                } else {
                                    ok = cc_ink2_loop_prep_pf(ch->vw_x, ch->vw_xpre, ch->vw_blk, ch->prm, ch->vw_pblk, ch->vw_lmeta,
                                                              rows, ch->maxb, (preB + 1) | (swap_xpre_now ? 512 : 0), nl_loop, (int)ch->o_lq,
                                                              1e-6f, (float)(1.0 / sqrt((double)D)), c->eps);
                                }
                            }
                            CcBuf *iq = ch->vw_x, *ik = ch->vw_x, *iv = ch->vw_x;
                            int attn_normed = 0, pre_f16_done = 0, attn_norm_skip_y = 0;
                            CcBuf *r_attn_buf = NULL;
                            int r_attn_off = 0;
                            if (ok && msg && loop_prep_ok && x2->aq && B_in >= 1 && B_in <= 4) {
                                const int r_h_off = 12 * nl_loop * rows;
                                if (local) {
                                    CcInk2Mix mp = {rows, D, B_in, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                                    1e-6f, (float)(1.0 / sqrt((double)D))};
                                    ok = cc_ink2_mix_rms(ch->vw_x, ch->vw_blk, ch->prm, ch->hq, ch->vw_lmeta, r_h_off, &mp, c->eps) &&
                                         (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                                   ch->hq, NULL, NULL, ch->vw_pblk, ch->vw_lmeta, r_h_off,
                                                                   ch->lf, ch->hq, ch->hk, ch->hv, rows) == 1);
                                } else {
                                    CcInk2MixMulti mm = {rows, D, B_in, 3, 0, D, 0, ch->maxb * D,
                                                         (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                                    ok = cc_ink2_mix_multi_rms(ch->vw_x, ch->vw_blk, ch->prm, ch->hq, ch->hk, ch->hv, ch->vw_lmeta, r_h_off, &mm, c->eps) &&
                                         (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                                   ch->hq, ch->hk, ch->hv, ch->vw_pblk, ch->vw_lmeta, r_h_off,
                                                                   ch->lf, ch->hq, ch->hk, ch->hv, rows) == 1);
                                }
                                iq = ch->hq; ik = ch->hk; iv = ch->hv;
                            } else if (ok && x2->aq) {
                                if (!msg && !local && B_in >= 1 && B_in <= 4) {
                                    CcInk2MixMulti mm = {rows, D, B_in, 3, 0, D, 0, ch->maxb * D,
                                                         (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                                    ok = cc_ink2_mix_multi_norm_f16(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, ch->nk, ch->nv,
                                                                    ch->a, 0, ch->a, (size_t)rows * D, ch->kvs, 0, 2, &mm,
                                                                    (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                                    pre_f16_done = ok ? 2 : 0;
                                    attn_normed = 1;
                                } else if (!msg && local && B_in >= 1 && B_in <= 4) {
                                    CcInk2Mix mp = {rows, D, B_in, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                                    1e-6f, (float)(1.0 / sqrt((double)D))};
                                    ok = cc_ink2_mix_norm_f16(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, ch->a, 0, 2,
                                                              &mp, (int)ch->o_n1[i], c->eps, 1.f);
                                    pre_f16_done = ok ? 2 : 0;
                                    attn_normed = 1;
                                } else {
                                    ok = ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i], ch->hq, rows, D);
                                    if (ok && !local)
                                        ok = ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i] + D, ch->hk, rows, D) &&
                                             ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i] + 2 * (size_t)D, ch->hv, rows, D);
                                    iq = ch->hq; ik = local ? ch->hq : ch->hk; iv = local ? ch->hq : ch->hv;
                                }
                            }
                            if (ok && !attn_normed) {
                                CcBuf *rb_cand = lp ? ch->vw_lmeta : ch->res;
                                const int ro_cand = lp ? (12 * nl_loop * rows) : 0;
                                const int n_rn = sep ? 3 : 1;
                                const int can_skip_y = ink2_prefill_norm_fuse_on() && rb_cand &&
                                                       (size_t)(ro_cand + n_rn * rows) * sizeof(float) <= cc_bytes(rb_cand) &&
                                                       (cc_ink2_f32_gemm_norm_pf(ch->t_sink[i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, rows) == 1) &&
                                                       (local || (cc_bytes(ch->lg) >= (size_t)rows * KV * c->conv_k * sizeof(float) &&
                                                                  cc_ink2_f32_gemm_norm_pf(ch->t_wp[0][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, rows) == 1 &&
                                                                  cc_ink2_f32_gemm_norm_pf(ch->t_wp[1][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, rows) == 1));
                                if (sep) {
                                    CcInk2NormMulti nm = {rows, D, 3, 0, 0, 0,
                                                          {(int)ch->o_n1[i], (int)(local ? ch->o_n1[i] : ch->o_n2[i]),
                                                           (int)(local ? ch->o_n1[i] : ch->o_n3[i])}, c->eps, 1.f};
                                    if (can_skip_y) {
                                        ok = cc_ink2_norm_multi_r(iq, ik, iv, ch->prm, NULL, NULL, NULL,
                                                                  ch->a, 0, ch->a, (size_t)rows * D, ch->kvs, 0, 2,
                                                                  rb_cand, ro_cand, &nm);
                                        pre_f16_done = ok ? 2 : 0;
                                        attn_norm_skip_y = ok;
                                        r_attn_buf = rb_cand;
                                        r_attn_off = ro_cand;
                                    } else {
                                        if (iq == ch->hq && ik == ch->hk && iv == ch->hv && ink2_prefill_norm_fuse_on())
                                            nm.flags |= CC_NORM_DISC_X;
                                        ok = cc_ink2_norm_multi_f16(iq, ik, iv, ch->prm,
                                                                    ch->vw_nq, !local ? ch->nk : NULL, !local ? ch->nv : NULL,
                                                                    ch->a, 0, ch->a, (size_t)rows * D, ch->kvs, 0, 2, &nm);
                                        pre_f16_done = ok ? 2 : 0;
                                    }
                                } else if (can_skip_y) {
                                    CcInk2NormMulti nm1 = {rows, D, 1, 0, 0, 0, {(int)ch->o_n1[i], 0, 0}, c->eps, 1.f};
                                    ok = cc_ink2_norm_multi_r(iq, NULL, NULL, ch->prm, NULL, NULL, NULL,
                                                              ch->a, 0, NULL, 0, NULL, 0, 2,
                                                              rb_cand, ro_cand, &nm1);
                                    pre_f16_done = ok ? 2 : 0;
                                    attn_norm_skip_y = ok;
                                    r_attn_buf = rb_cand;
                                    r_attn_off = ro_cand;
                                } else {
                                    ok = ink2cc_norm_f16(iq, ch->prm, ch->o_n1[i], ch->vw_nq, ch->a, 0, 2, rows, D, c->eps);
                                    pre_f16_done = ok ? 2 : 0;
                                }
                            }
                            if (ok && pre_f16_done != 2) ok = 0;
                            /* Sink + dynamic conv weights (while nq/nk/nv or hq/hk/hv are L2-hot) */
                            int sink_done = 0, wp_done = 0;
                            if (ok && attn_norm_skip_y) {
                                if (!local && ik && iv && cc_bytes(ch->lg) >= (size_t)rows * KV * c->conv_k * sizeof(float)) {
                                    ColiCudaTensor *t3[3] = {ch->t_sink[i], ch->t_wp[0][i], ch->t_wp[1][i]};
                                    CcBuf *x3[3] = {iq, ik, iv};
                                    int wn3[3] = {(int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i]};
                                    int rn3[3] = {r_attn_off, r_attn_off + rows, r_attn_off + (sep ? 2 * rows : 0)};
                                    CcBuf *y3[3] = {ch->ts, ch->dyn, ch->lg};
                                    size_t yo3[3] = {(size_t)sink_off_k, 0u, 0u};
                                    const int r3 = cc_ink2_f32_gemm_norm3_pf(t3, x3, ch->prm, wn3, r_attn_buf, rn3, y3, yo3, rows);
                                    if (r3 == 0) ok = 0;
                                    else if (r3 == 1) { sink_done = 1; wp_done = 1; }
                                }
                                if (ok && !sink_done) {
                                    if (cc_ink2_f32_gemm_norm_pf(ch->t_sink[i], iq, 0, ch->prm, (int)ch->o_n1[i],
                                                                 r_attn_buf, r_attn_off, ch->ts, (size_t)sink_off_k, rows) != 1)
                                        ok = 0;
                                    else sink_done = 1;
                                    if (ok && !local) {
                                        if (cc_ink2_f32_gemm_norm_pf(ch->t_wp[0][i], ik, 0, ch->prm, (int)ch->o_n2[i],
                                                                     r_attn_buf, r_attn_off + rows, ch->dyn, 0, rows) != 1 ||
                                            cc_ink2_f32_gemm_norm_pf(ch->t_wp[1][i], iv, 0, ch->prm, (int)ch->o_n3[i],
                                                                     r_attn_buf, r_attn_off + (sep ? 2 * rows : 0), ch->lg, 0, rows) != 1)
                                            ok = 0;
                                        else wp_done = 1;
                                    }
                                }
                            } else if (ok) {
                                int rs = cc_ink2_f32_gemm_pf(ch->t_sink[i], ch->vw_nq, 0, ch->ts, (size_t)sink_off_k, rows);
                                if (rs == 0) ok = 0;
                                else if (rs == 1) sink_done = 1;
                                if (ok && !local && cc_bytes(ch->lg) >= (size_t)rows * KV * c->conv_k * sizeof(float)) {
                                    int rw0 = cc_ink2_f32_gemm_pf(ch->t_wp[0][i], ch->nk, 0, ch->dyn, 0, rows);
                                    int rw1 = (rw0 == 1) ? cc_ink2_f32_gemm_pf(ch->t_wp[1][i], ch->nv, 0, ch->lg, 0, rows) : -1;
                                    if (rw0 == 0 || rw1 == 0) ok = 0;
                                    else if (rw0 == 1 && rw1 == 1) wp_done = 1;
                                }
                            }
                            if (ok && vm_disc && sink_done && (local || wp_done)) {
                                if (attn_norm_skip_y) {
                                    if (iq == ch->hq)
                                        (void)cc_ink2_discard_l2_3(iq, (ik && ik != iq) ? ik : NULL,
                                                                   (iv && iv != iq && iv != ik) ? iv : NULL,
                                                                   (size_t)rows * (size_t)D * sizeof(float));
                                } else {
                                    (void)cc_ink2_discard_l2_3(ch->vw_nq, !local ? ch->nk : NULL, !local ? ch->nv : NULL,
                                                               (size_t)rows * (size_t)D * sizeof(float));
                                }
                            }
                            /* 5mat writing directly into contiguous grp_qw[k], ch->ctx (KV), grp_rw[k], grp_gtw[k] */
                            if (ok) {
                                if (cc_ink2_qkrvag_f16x_pf(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                                                           ch->a, 0,
                                                           sep ? ch->a : NULL, sep ? (size_t)rows * (size_t)D : 0,
                                                           sep ? ch->kvs : NULL, 0,
                                                           ch->grp_qw[k], ch->ctx, ch->vs_off, ch->grp_rw[k], ch->grp_gtw[k], -rows) != 1)
                                    ok = 0;
                            }
                            if (ok && !sink_done) {
                                if (!cc_matmul(ch->t_sink[i], ch->vw_nq, 0, ch->ts, (size_t)sink_off_k, rows)) ok = 0;
                            }
                            /* KV conv prep + ring scatter */
                            if (ok) {
                                CcBuf *kc_prev = local ? (k == 0 ? ch->kc[v] : ch->grp_rk[k - 1]) : ch->kc[v];
                                CcBuf *vc_prev = local ? (k == 0 ? ch->vc[v] : ch->grp_rv[k - 1]) : ch->vc[v];
                                CcBuf *kc_dst  = local ? (k == g_try - 1 ? ch->kv_ring_k : ch->grp_rk[k]) : ch->kc[v];
                                CcBuf *vc_dst  = local ? (k == g_try - 1 ? ch->kv_ring_v : ch->grp_rv[k]) : ch->vc[v];
                                CcBuf *rk_in = NULL, *rk_out = NULL, *rv_in = NULL, *rv_out = NULL;
                                ink2cc_ring_pair(ch, 0, v, &rk_in, &rk_out);
                                ink2cc_ring_pair(ch, 1, v, &rv_in, &rv_out);
                                if (local) {
                                    ok = cc_ink2_kv_sconv_prep_pf_h(ch->ctx, ch->prm, rk_in, rk_out, rv_in, rv_out, kc_dst, vc_dst, NULL,
                                                                    rows, KV, c->conv_k, (int)ch->vs_off, (int)ch->o_cw[0][i], (int)ch->o_cw[1][i],
                                                                    (int)ch->o_csd[v], (int)ch->o_csd[ch->NS + v],
                                                                    pb_k, cap, (float)sqrt((double)(c->conv_k + 1)), c->qk_clip, c->eps);
                                } else {
                                    if (!wp_done) {
                                        if (cc_bytes(ch->lg) < (size_t)rows * KV * c->conv_k * sizeof(float)) ok = 0;
                                        else ok = cc_matmul(ch->t_wp[0][i], ch->nk, 0, ch->dyn, 0, rows) &&
                                                  cc_matmul(ch->t_wp[1][i], ch->nv, 0, ch->lg, 0, rows);
                                    }
                                    ok = ok && cc_ink2_kv_dconv_prep_pf_h(ch->ctx, ch->dyn, ch->lg, ch->prm, rk_in, rk_out, rv_in, rv_out,
                                                                          kc_dst, vc_dst, NULL, rows, KV, c->conv_k, (int)ch->vs_off,
                                                                          (int)ch->o_cw[0][i], (int)ch->o_cw[1][i],
                                                                          (int)ch->o_csd[v], (int)ch->o_csd[ch->NS + v],
                                                                          pb_k, cap, (float)sqrt((double)(2 * c->conv_k + 1)), c->qk_clip, c->eps);
                                }
                                if (ok && vm_disc) {
                                    (void)cc_ink2_discard_l2_3(ch->ctx, ch->a, sep ? ch->kvs : NULL,
                                                               (size_t)rows * (size_t)D * sizeof(float));
                                }
                                rb.pb[k]       = pb_k;
                                rb.tau_off[k]  = local ? ts_sl : off_k;
                                rb.sink_off[k] = sink_off_k;
                                rb.kc[k] = kc_prev; rb.vc[k] = vc_prev;
                                rb.kn[k] = kc_dst;  rb.vn[k] = vc_dst;
                            }
                        }
                        /* Step 2: one batched FP16 tensor-core attention launch across all G windows */
                        if (ok) {
                            CcRelAttn a_g = {rows, H, KV, hd, pb_w0, cap, local ? c->window : 0, L_EXT(c, i), dr,
                                             0, H * hd, 0, H * hd, 0, 0, 0, (int)ch->vs_off, kvo, 0, H * dr, (int)ch->o_relp[i],
                                             local ? ts_sl : win_ofs[w], (float)(1.0 / sqrt((double)hd)), 1, ts_sink};
                            if (cc_ink2_relattn_batch_pf(ch->grp_q, ch->grp_ctx, ch->grp_r, ch->prm, ch->ts, ch->grp_gt,
                                                         &a_g, &rb, (int)ch->o_qc[i], (int)ch->o_rc[i],
                                                         c->qk_clip, c->rel_clip, 2 | 4) != 3)
                                ok = 0;
                        }
                        if (ok && local) {
                            CcBuf *tk = ch->kc[v]; ch->kc[v] = ch->kv_ring_k; ch->kv_ring_k = tk;
                            CcBuf *tv = ch->vc[v]; ch->vc[v] = ch->kv_ring_v; ch->kv_ring_v = tv;
                            if (vm_disc) {
                                const size_t kv_cb = (size_t)KV * (size_t)cap * 128u * sizeof(uint16_t);
                                for (int k = 0; k < g_try - 1; k++)
                                    (void)cc_ink2_discard_l2_3(ch->grp_rk[k], ch->grp_rv[k], NULL, kv_cb);
                            }
                        }
                        /* step 3: one O_proj launch for all G*1024 rows (grp_a aliases grp_q, dead by now) */
                        if (ok) {
                            if (cc_ink2_q8_gemm_f16x_pf(ch->t_o[i], ch->grp_ctx, 0, ch->grp_a, 0, -(g_try * rows)) != 1)
                                ok = 0;
                            if (ok && vm_disc) {
                                (void)cc_ink2_discard_l2_3(ch->grp_ctx, ch->grp_r, NULL,
                                                           (size_t)g_try * (size_t)rows * (size_t)(H * hd) * sizeof(uint16_t));
                            }
                        }
                        /* Step 4: per-window sconv(bank=2) + discard grp_aw[k] + post-attn mix/norm/router */
                        for (int k = 0; k < g_try && ok; k++) {
                            const int wk = w + k, off_k = win_ofs[wk];
                            ink2cc_vm_select_window(ch, wk, vm_fp16_nq);
                            ok = ink2cc_vm_post_attn_win(ch, m, i, v, wk, rows, off_k, C_sb, M_sb, rows, D, E, K, blkn,
                                                         B_in, B_after_attn, lp, ls, nl_loop, msg, loop_prep_ok, super_batch, f16_oproj,
                                                         vm_fp16_nq, ch->grp_aw[k], 0);
                        }
                        w += g_try;
                        continue;
                    }
                }
                const int nw = win_rows[w], off_w = win_ofs[w], pb_w = pb_sb + off_w;
                if (!super_batch && !ink2cc_vm_bind_window(ch, 0, off_w, nw, D, 1, lmeta_row)) { ok = 0; break; }
                ink2cc_vm_select_window(ch, super_batch ? w : 0, vm_fp16_nq);

                if (lp && i == ls) {
                    if (pass == 0) {
                        ok = cc_copy(ch->vw_xpre, 0, ch->vw_x, 0, (size_t)nw * D);
                    } else {
                        ok = cc_ink2_loop_prep_pf(ch->vw_x, ch->vw_xpre, ch->vw_blk, ch->prm, ch->vw_pblk, ch->vw_lmeta,
                                                  nw, ch->maxb, (preB + 1) | (swap_xpre_now ? 512 : 0), nl_loop, (int)ch->o_lq,
                                                  1e-6f, (float)(1.0 / sqrt((double)D)), c->eps);
                    }
                }

                CcBuf *iq = ch->vw_x, *ik = ch->vw_x, *iv = ch->vw_x;
                int attn_normed = 0;
                const int pre_mode = (nw > 96 && ink2_prefill_imma_on() && ch->dense_p16 == 16 && !ink2_gq_exact()) ? 2 : 1;
                const int can_pre_f16 = f16_oproj &&
                                        nw > 8 && D == 2304 && !ink2_gq_exact() &&
                                        ink2_prefill_conv_kv_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV) &&
                                        (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ) &&
                                        (ch->vs_off + (size_t)nw * (size_t)(L_KV(c, i) * L_HD(c, i))) * 4 <= cc_bytes(ch->ctx) &&
                                        cc_bytes(ch->a) >= (size_t)nw * (size_t)D * 4 &&
                                        (!sep || cc_bytes(ch->kvs) >= (size_t)nw * (size_t)D * 2) &&
                                        cc_ink2_qkrvag_f16x_ok(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i], nw);
                int pre_f16_done = 0;
                if (ok && msg && loop_prep_ok && x2->aq && B_in >= 1 && B_in <= 4) {
                    const int r_h_off = 12 * nl_loop * nw;
                    if (local) {
                        CcInk2Mix mp = {nw, D, B_in, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                        1e-6f, (float)(1.0 / sqrt((double)D))};
                        ok = cc_ink2_mix_rms(ch->vw_x, ch->vw_blk, ch->prm, ch->a, ch->vw_lmeta, r_h_off, &mp, c->eps) &&
                             (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                       ch->a, NULL, NULL, ch->vw_pblk, ch->vw_lmeta, r_h_off,
                                                       ch->lf, ch->hq, ch->hk, ch->hv, nw) == 1);
                    } else {
                        CcInk2MixMulti mm = {nw, D, B_in, 3, 0, D, 0, ch->maxb * D,
                                             (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                        ok = cc_ink2_mix_multi_rms(ch->vw_x, ch->vw_blk, ch->prm, ch->hq, ch->hk, ch->hv, ch->vw_lmeta, r_h_off, &mm, c->eps) &&
                             (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                       ch->hq, ch->hk, ch->hv, ch->vw_pblk, ch->vw_lmeta, r_h_off,
                                                       ch->lf, ch->hq, ch->hk, ch->hv, nw) == 1);
                    }
                    iq = ch->hq; ik = ch->hk; iv = ch->hv;
                } else if (ok && x2->aq) {
                    if (!msg && !local && B_in >= 1 && B_in <= 4) {
                        CcInk2MixMulti mm = {nw, D, B_in, 3, 0, D, 0, ch->maxb * D,
                                             (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                        if (can_pre_f16) {
                            ok = cc_ink2_mix_multi_norm_f16(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, ch->nk, ch->nv,
                                                            ch->a, 0, ch->a, (size_t)nw * D, ch->kvs, 0, pre_mode, &mm,
                                                            (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                            pre_f16_done = ok ? pre_mode : 0;
                        } else {
                            ok = cc_ink2_mix_multi_norm(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, ch->nk, ch->nv, &mm,
                                                        (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                        }
                        attn_normed = 1;
                    } else if (!msg && local && B_in >= 1 && B_in <= 4) {
                        CcInk2Mix mp = {nw, D, B_in, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                        1e-6f, (float)(1.0 / sqrt((double)D))};
                        if (can_pre_f16) {
                            ok = cc_ink2_mix_norm_f16(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, ch->a, 0, pre_mode,
                                                      &mp, (int)ch->o_n1[i], c->eps, 1.f);
                            pre_f16_done = ok ? pre_mode : 0;
                        } else {
                            ok = cc_ink2_mix_norm(ch->vw_x, ch->vw_blk, ch->prm, ch->vw_nq, &mp, (int)ch->o_n1[i], c->eps, 1.f);
                        }
                        attn_normed = 1;
                    } else {
                        ok = ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i], ch->hq, nw, D);
                        if (ok && !local)
                            ok = ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i] + D, ch->hk, nw, D) &&
                                 ink2cc_mix_of(ch, ch->vw_blk, ch->vw_x, B_in, ch->o_aq[i] + 2 * (size_t)D, ch->hv, nw, D);
                        iq = ch->hq; ik = local ? ch->hq : ch->hk; iv = local ? ch->hq : ch->hv;
                    }
                }
                int attn_norm_skip_y = 0;
                CcBuf *r_attn_buf = NULL;
                int r_attn_off = 0;
                if (ok && !attn_normed) {
                    CcBuf *rb_cand = lp ? ch->vw_lmeta : ch->res;
                    const int ro_cand = lp ? (12 * nl_loop * nw) : 0;
                    const int n_rn = sep ? 3 : 1;
                    const int can_skip_y = can_pre_f16 && ink2_prefill_norm_fuse_on() && rb_cand &&
                                           (size_t)(ro_cand + n_rn * nw) * sizeof(float) <= cc_bytes(rb_cand) &&
                                           (cc_ink2_f32_gemm_norm_pf(ch->t_sink[i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, nw) == 1) &&
                                           (local || (cc_bytes(ch->lg) >= (size_t)nw * L_KV(c, i) * c->conv_k * sizeof(float) &&
                                                      cc_ink2_f32_gemm_norm_pf(ch->t_wp[0][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, nw) == 1 &&
                                                      cc_ink2_f32_gemm_norm_pf(ch->t_wp[1][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, nw) == 1));
                    if (sep) {
                        CcInk2NormMulti nm = {nw, D, 3, 0, 0, 0,
                                              {(int)ch->o_n1[i], (int)(local ? ch->o_n1[i] : ch->o_n2[i]),
                                               (int)(local ? ch->o_n1[i] : ch->o_n3[i])}, c->eps, 1.f};
                        if (can_skip_y) {
                            ok = cc_ink2_norm_multi_r(iq, ik, iv, ch->prm, NULL, NULL, NULL,
                                                      ch->a, 0, ch->a, (size_t)nw * D, ch->kvs, 0, pre_mode,
                                                      rb_cand, ro_cand, &nm);
                            pre_f16_done = ok ? pre_mode : 0;
                            attn_norm_skip_y = ok;
                            r_attn_buf = rb_cand;
                            r_attn_off = ro_cand;
                        } else if (can_pre_f16) {
                            if (iq == ch->hq && ik == ch->hk && iv == ch->hv && nw >= 1024 && ink2_prefill_norm_fuse_on())
                                nm.flags |= CC_NORM_DISC_X;
                            ok = cc_ink2_norm_multi_f16(iq, ik, iv, ch->prm,
                                                        ch->vw_nq, !local ? ch->nk : NULL, !local ? ch->nv : NULL,
                                                        ch->a, 0, ch->a, (size_t)nw * D, ch->kvs, 0, pre_mode, &nm);
                            pre_f16_done = ok ? pre_mode : 0;
                        } else {
                            ok = cc_ink2_norm_multi(iq, ik, iv, ch->prm, ch->vw_nq, ch->nk, ch->nv, &nm);
                        }
                    } else if (can_skip_y) {
                        CcInk2NormMulti nm1 = {nw, D, 1, 0, 0, 0, {(int)ch->o_n1[i], 0, 0}, c->eps, 1.f};
                        ok = cc_ink2_norm_multi_r(iq, NULL, NULL, ch->prm, NULL, NULL, NULL,
                                                  ch->a, 0, NULL, 0, NULL, 0, pre_mode,
                                                  rb_cand, ro_cand, &nm1);
                        pre_f16_done = ok ? pre_mode : 0;
                        attn_norm_skip_y = ok;
                        r_attn_buf = rb_cand;
                        r_attn_off = ro_cand;
                    } else if (can_pre_f16) {
                        ok = ink2cc_norm_f16(iq, ch->prm, ch->o_n1[i], ch->vw_nq, ch->a, 0, pre_mode, nw, D, c->eps);
                        pre_f16_done = ok ? pre_mode : 0;
                    } else {
                        ok = ink2cc_single_norm(iq, ch->prm, ch->o_n1[i], ch->vw_nq, nw, D, c->eps);
                    }
                }
                const int vm_disc_qg = ink2_prefill_kv16_direct_on() && nw >= 1024;
                if (attn_norm_skip_y) {
                    const int disc_u = (iq == ch->hq) ? 1 : 0;
                    ok = ok && ink2cc_attention_norm_ex_(ch, m, i, v, sep, nw, pb_w,
                                                         NULL, iq, ik, iv, r_attn_buf, r_attn_off, disc_u,
                                                         off_w, ts_sl, ts_sink, NULL, 0, NULL, 0, 0,
                                                         pre_f16_done | (vm_disc_qg ? 4 : 0));
                } else {
                    ok = ok && ink2cc_attention_ex_(ch, m, i, v, sep, nw, pb_w, ch->vw_nq,
                                                    off_w, ts_sl, ts_sink, NULL, 0, NULL, 0, 0,
                                                    pre_f16_done | (vm_disc_qg ? 4 : 0));
                }
                /* sconv_oop (bank 2) in place onto vw_x, so no res_vm; then the L2 discard and the router after the attention */
                if (ok) {
                    ok = ink2cc_vm_post_attn_win(ch, m, i, v, w, nw, off_w, C_sb, M_sb, rows, D, E, K, blkn,
                                                 B_in, B_after_attn, lp, ls, nl_loop, msg, loop_prep_ok, super_batch, f16_oproj,
                                                 vm_fp16_nq, ch->a, vm_disc_qg);
                }
                w++;
            }
            B = B_after_attn;
            double t0 = now_s();
            ok = ok && cc_submit(1);
            m->t_attn += now_s() - t0;
            if (!ok) return -1;

            ok = ink2cc_vm_experts(ch, m, i, v, &wins, vm_fp16_nq, scatter_sconv, super_batch);
            if (!ok) return -1;
        }

        if (ok) ok = ink2cc_rings_normalize(ch, c);
        const int last = (c0_sb + M_sb == S);
        ok = ink2cc_vm_head(ch, c, &wins, B, want_x, last, ok, super_batch);
        double t0 = now_s();
        ok = ok && cc_submit(1);
        m->t_attn += now_s() - t0;
        if (!ok) return -1;

        ch->cs_where = INK2CC_DEV; ch->host_zero = 0;
        for (int v = 0; v < ch->NS; v++) {
            if (ch->dev_lo[v] >= ch->dev_hi[v]) { ch->dev_lo[v] = pb_sb; ch->dev_hi[v] = pb_sb + M_sb; }
            else {
                if (pb_sb < ch->dev_lo[v]) ch->dev_lo[v] = pb_sb;
                if (pb_sb + M_sb > ch->dev_hi[v]) ch->dev_hi[v] = pb_sb + M_sb;
            }
        }
        if (want_x && !cc_read(ch->vm_nq, 0, xfin + (size_t)c0_sb * D, (size_t)M_sb * D * sizeof(float))) return -1;
        if (last) {
            memcpy(logit, cc_ptr(ch->outd), (size_t)c->unpad_vocab * sizeof(float));
            ink2_head_post(c, logit, c->unpad_vocab);
        }
        w0 += C_sb;
        *c0_out = c0_sb + M_sb;
    }
    return 1;
}
