/* cuda_ink2c_moe.cuh -- routing and experts on the chain, included by cuda_inkc.cuh after the norms: a decode
 * row's router and the join of the experts' sums; the prompt's routing and experts, which run on the backend
 * (backend_cuda_ink2_route.cuh, backend_cuda_ink2_moe.cuh). */

/* ---- the prompt's routing and experts (on the backend) ------------------------------------------- */

static int cc_ink2_prefill_moe(CcBuf *x, CcBuf *y, const CcInk2PrefillMoe *p) {
    CcCtx *c = live();
    if (!c || !x || !y || !p || p->S < 1 || p->E < 1 || p->K < 1 || p->K > CC_ROUTE_KMAX ||
        p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->fmt < 100 || p->fmt_d < 100 ||
        p->tot < 0 || p->tot > p->S * p->K || !(p->act_a > 0.f && p->act_b > 0.f) ||
        !p->tabh || !p->ofs || !p->cnt ||
        (!p->dev_routed && (!p->pos_of_rk || !p->w_eff || (p->tot > 0 && (!p->tok_of_pos || !p->exp_of_pos)) || (p->xscaled && !p->xgsc))) ||
        (size_t)p->S * p->D * 4 > x->bytes || (size_t)p->S * p->D * 4 > y->bytes) return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_prefill_moe_async(c->device, fp(x), fpw(y), p, (void *)c->stream)) { c->lost = 1; return 0; }
    return 1;
}


static int cc_ink2_expert_repack_(CcExpert *tabh, const int *fmts, const int *fmtds, const char *dm_on,
                                  int n_layers, int E, int D, int I, int target_planar) {
    CcCtx *c = live();
    if (!c || !tabh || !fmts || !fmtds || n_layers < 1 || E < 1) return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_expert_repack_async(c->device, tabh, fmts, fmtds, dm_on, n_layers, E, D, I,
                                            target_planar, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    return 1;
}
static int cc_ink2_dense_q8_repack_(ColiCudaTensor *const *ts, int n_tensors, int target_planar) {
    CcCtx *c = live();
    if (!c || !ts || n_tensors < 1) return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_dense_q8_repack_async(c->device, ts, n_tensors, target_planar, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    return 1;
}


#undef ccg_shfl_src
