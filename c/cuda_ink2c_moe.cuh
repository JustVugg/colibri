/* cuda_ink2c_moe.cuh -- routing and experts on the chain, included by cuda_inkc.cuh after the norms: a decode
 * row's router and the join of the experts' sums; the prompt's routing and experts, which run on the backend
 * (backend_cuda_ink2_route.cuh, backend_cuda_ink2_moe.cuh). */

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
