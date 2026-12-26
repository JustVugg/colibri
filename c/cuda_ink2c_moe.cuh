/* cuda_ink2c_moe.cuh -- routing and experts on the chain, included by cuda_inkc.cuh after the norms: a decode
 * row's router and the join of the experts' sums; the prompt's routing and experts, which run on the backend
 * (backend_cuda_ink2_route.cuh, backend_cuda_ink2_moe.cuh). */

/* ---- a decode row: the router and the experts' sums ---------------------------------------------- */

/* the top-K router (sigmoid plus bias) for E == 128 and n_group <= 1 in one warp: no shared memory, no barrier.
 * Bit-identical to cc_route_k, ties to the lowest e and NaNs included. */
__global__ static void __launch_bounds__(32)
ccg_ink2_route_128_k(const float *__restrict__ l, const float *__restrict__ bias,
                     int *__restrict__ ids, float *__restrict__ w, CcRoute p) {
    COLI_PDL_WAIT();
    const float NEG = -3.402823466e38f;
    const int s = (int)blockIdx.x, ln = (int)threadIdx.x;
    const int lb = p.l_off + s * p.l_row;
    float lv[4], bv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int e = ln + 32 * j;
        lv[j] = l[lb + e];
        bv[j] = bias[p.b_off + e];
    }
    float sc[4], pk[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float v = lv[j] / p.temp;
        const float sg = 1.f / (1.f + expf(-v));
        sc[j] = sg;
        const float pv = sg + bv[j];
        pk[j] = isnan(pv) ? NEG : pv;
    }
    int my_id = -1;
    float my_w = 0.f, sum = 0.f;
    for (int k = 0; k < p.K; k++) {
        float bv_ = NEG; int be = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int e = ln + 32 * j;
            if (pk[j] > bv_ || (pk[j] == bv_ && pk[j] > NEG && e < be)) { bv_ = pk[j]; be = e; }
        }
        const float m = cc_wmax(bv_);
        const int me = cc_wmin(bv_ == m && m > NEG ? be : 0x7fffffff);
        const int c = (m > NEG && me != 0x7fffffff) ? me : -1;
        float cs = 0.f;
        if (c >= 0) {
            const int cj = c >> 5, cl = c & 31;
            const float mine_s = cj == 0 ? sc[0] : cj == 1 ? sc[1] : cj == 2 ? sc[2] : sc[3];
            cs = ccg_shfl_src(mine_s, cl);
#pragma unroll
            for (int j = 0; j < 4; j++) if (c == ln + 32 * j) pk[j] = NEG;
        }
        if (ln == k) { my_id = c; my_w = cs; }
        sum += cs;
    }
    const float div = sum + p.norm_eps;
    const bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.f;
    if (ln < p.K) {
        const float x = norm ? (my_w / div) : my_w;
        ids[p.i_off + s * p.i_row + ln] = my_id;
        w[p.w_off + s * p.w_row + ln] = x * p.scale;
    }
}

static int cc_ink2_route_128(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !l || !bias || !ids || !w || !p || p->S < 1 || p->E != 128 || p->K < 1 || p->K > CC_ROUTE_KMAX ||
        p->kind != 1 || p->has_bias != 1 || p->n_group > 1 || !(p->temp > 0.f)) return 0;
    if ((size_t)(p->l_off + (p->S - 1) * p->l_row + 128) * 4 > l->bytes ||
        (size_t)(p->b_off + 128) * 4 > bias->bytes ||
        (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4 > w->bytes) return 0;
    coli_launch(ccg_ink2_route_128_k, (unsigned)p->S, 32, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
    return launched(c, "ink2 route 128");
}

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
static int cc_ink2_pf_route_dev(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteDev *p) {
    CcCtx *c = live();
    if (!c || !lg || !prm || !cnt_out || !p || p->S < 1 || p->E != 128 || p->K != 8 ||
        (size_t)p->S * p->E * 4 > lg->bytes || (p->rb_off + p->E) * 4 > prm->bytes ||
        (size_t)p->E * sizeof(int) > cnt_out->bytes) return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_pf_route_dev_async(c->device, fp(lg), fp(prm) + p->rb_off,
                                           reinterpret_cast<int *>(fpw(cnt_out)), p, (void *)c->stream)) {
        c->lost = 1; return 0;
    }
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
