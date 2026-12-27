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

static int cc_ink2_moe_s1_preq(CcBuf *tab, CcBuf *xq8, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !tab || !xq8 || !ids || !hid || !p || p->S != 1 || p->K < 1 || p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32) return -1;
    const size_t need_q8 = (size_t)ccg_bd_xq_row(p->D) * 16 + (size_t)(p->D >> 5) * 4;
    if (xq8->bytes < need_q8) return -1;
    const int r = coli_cuda_ink2_moe_s1_preq_async(c->device, (const CcExpert *)fp(tab), (const void *)fp(xq8),
                                                   (const int *)fp(ids), w ? fp(w) : nullptr, fpw(hid),
                                                   y ? fpw(y) : nullptr, p, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) return cc_backend_failed(c);
    g_st.matmuls += 3; g_st.ops++;
    return 1;
}

/* Inkling-2 L4, one token: ranked expert sum, depthwise convolution and residual. */
__global__ static void __launch_bounds__(64)
ccg_ink2_moe_sum_join_s1_k(const CcExpert *__restrict__ tab, const float2 *__restrict__ esc,
                           const int *__restrict__ ids, const float *__restrict__ w,
                           const float *__restrict__ hid, const float *__restrict__ prm,
                           float *__restrict__ ring, const float *__restrict__ res, float *__restrict__ x_out,
                           int K, int D, int I, int t_off, int i_off, int w_off, int has_esc,
                           int CK, int cw_off, int ring_off, float fc, int fi) {
    COLI_PDL_WAIT();
    const int c = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (c >= D) return;
    const size_t dn = (size_t)K * I;
    float v = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        int e[8]; bool on[8]; float wk[8], hk[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) e[j] = k0 + j < K ? ids[i_off + k0 + j] : -1;
        #pragma unroll
        for (int j = 0; j < 8; j++) on[j] = e[j] >= 0 && tab[t_off + e[j]].g;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            wk[j] = on[j] ? w[w_off + k0 + j] : 0.f;
            if (has_esc && on[j]) wk[j] *= esc[t_off + e[j]].y;
            hk[j] = on[j] ? hid[dn + (size_t)(k0 + j) * D + c] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) if (on[j]) v += wk[j] * hk[j];
    }
    const int nh = CK - 1;
    float hist[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[ring_off + (long)c * nh + k] : 0.f;
    const float *wc = prm + cw_off + (long)c * CK;
    const float wl = wc[CK - 1];
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
    acc += wl * v;
    float val = (acc + v) / fc;
    float joined = res[c] + val;
#ifdef COLI_INK2_TEST_B2_FAULT
    if (c == 19 && fi) joined = __uint_as_float(__float_as_uint(joined) ^ 1u);
#endif
    x_out[c] = joined;
    #pragma unroll
    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
    #pragma unroll
    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = v;
    #pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[ring_off + (long)c * nh + k] = hist[k];
}

static int cc_ink2_moe_sum_join_s1(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *prm,
                                   CcBuf *ring, CcBuf *res, CcBuf *out, const CcMoe *p, const CcSconvFused *sf) {
    CcCtx *c = live();
    if (!c || !cc_ink2_l4_s1() || !p || !sf || !tab || !ids || !w || !hid || !prm ||
        !ring || !res || !out || p->S != 1 || p->K != 8 || p->D != 2304 || p->I != 1152 ||
        p->h_off >= 0 || p->lay_S || p->lay_s0 || sf->S != 1 || sf->C != p->D || sf->CK < 1 || sf->CK > 9 ||
        sf->post != 1 || sf->y_off || sf->res_off || p->E < 1 || p->t_off < 0 || p->esc_off < 0 ||
        (p->esc_off % 8) || p->i_off < 0 || p->w_off < 0 || sf->w_off < 0 || sf->ring_off < 0) return 0;
    const size_t entries = (size_t)p->t_off + p->E;
    if (entries > tab->bytes / sizeof(CcExpert) || (p->esc_off && (size_t)p->esc_off + entries * 8 > tab->bytes) ||
        (size_t)p->i_off + p->K > ids->bytes / 4 || (size_t)p->w_off + p->K > w->bytes / 4 ||
        (size_t)p->K * (p->D + p->I) > hid->bytes / 4 || (size_t)p->D > res->bytes / 4 ||
        (size_t)p->D > out->bytes / 4 || (size_t)sf->w_off + (size_t)p->D * sf->CK > prm->bytes / 4 ||
        (size_t)sf->ring_off + (size_t)p->D * (sf->CK - 1) > ring->bytes / 4) return 0;
    const float2 *esc = (const float2 *)((const char *)fp(tab) + p->esc_off);
    coli_launch(ccg_ink2_moe_sum_join_s1_k, (unsigned)((p->D + 63) / 64), 64, 0, c->stream,
                (const CcExpert *)fp(tab), esc, (const int *)fp(ids), fp(w), fp(hid), fp(prm),
                fpw(ring), fp(res), fpw(out), p->K, p->D, p->I, p->t_off, p->i_off, p->w_off,
                p->esc_off != 0, sf->CK, sf->w_off, sf->ring_off, sf->fc, 1);
    return launched(c, "ink2 moe sum join s1");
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

static int cc_ink2_pf_router_fused_(ColiCudaTensor *t_rt, CcBuf *x, size_t xo, CcBuf *w_norm, int wn_off,
                                    CcBuf *r_norm, int rn_off, CcBuf *prm, CcBuf *cnt_out,
                                    const CcInk2PfRouteWin *p, int disc_x) {
    CcCtx *c = cnt_out ? live(CC_OVERLAP_DOWN) : live();
    if (!c || !t_rt || !p || p->S <= 8 || p->E != 128 || p->K != 8) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t_rt, &fmt, &I, &O) || fmt != 0 || I < 16 || (I & 15) || O != 128 ||
        coli_cuda_tensor_device(t_rt) != c->device) return -1;
    const bool norm_x = (w_norm != nullptr || r_norm != nullptr);
    if (!cnt_out) {
        return coli_cuda_ink2_pf_router_fused_async(
            t_rt, nullptr, norm_x ? reinterpret_cast<const float *>(16) : nullptr,
            norm_x ? reinterpret_cast<const float *>(16) : nullptr,
            nullptr, nullptr, p, disc_x, (void *)c->stream);
    }
    if (!x || !prm || cnt_out->kind != CC_DOWN ||
        (size_t)(p->win_idx + 1) * (size_t)p->E * sizeof(int) > cnt_out->bytes ||
        (p->rb_off + (size_t)p->E) * sizeof(float) > prm->bytes) return -1;
    if (xo > x->bytes / 4 || (size_t)p->S * I > x->bytes / 4 - xo) return -1;
    if (norm_x) {
        if (!w_norm || !r_norm || wn_off < 0 || rn_off < 0 ||
            (size_t)(wn_off + I) > w_norm->bytes / 4 ||
            (size_t)(rn_off + p->S) > r_norm->bytes / 4) return -1;
    }
    const int r = coli_cuda_ink2_pf_router_fused_async(
        t_rt, fp(x) + xo, norm_x ? (fp(w_norm) + wn_off) : nullptr, norm_x ? (fp(r_norm) + rn_off) : nullptr,
        fp(prm) + p->rb_off, reinterpret_cast<int *>(fpw(cnt_out)), p, disc_x, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { c->lost = 1; return 0; }
    g_st.matmuls += 1; g_st.ops += 2;
    return 1;
}

extern "C" int coli_cuda_ink2_shared_table(int device, const void *table);
static int cc_ink2_shared_table_(CcBuf *table, CcBuf *scratch) {
    CcCtx *c = live();
    if (!c || (table && (table->kind != CC_DEV || table->dev != c->device ||
                         !cc_ink2_l4_s1() || table->bytes < 24u * 128u * sizeof(CcExpert) ||
                         !scratch || scratch == table ||
                         scratch->kind != CC_DEV || scratch->dev != c->device))) return 0;
    if (!coli_cuda_ink2_shared_table(c->device, table ? table->d : nullptr)) return 0;
    c->ink2_shared_scratch = table ? scratch : nullptr;
    return 1;
}
extern "C" int coli_cuda_ink2_short_moe_async(int device, const CcExpert *tab, const float *x, float *y,
                                               const CcMoe *p, void *stream);
static int cc_ink2_short_moe_(CcBuf *table, CcBuf *x, CcBuf *y, const CcMoe *p) {
    CcCtx *c = live();
    if (!c || !c->ink2_shared_scratch || !table || !x || !y || !p || p->S < 1 || p->S > 128 ||
        p->D != 2304 || (size_t)p->S * 2304 * sizeof(float) > x->bytes ||
        (size_t)p->S * 2304 * sizeof(float) > y->bytes ||
        (p->esc_off && (p->esc_off < 0 || p->esc_off % 8 ||
                        (size_t)p->esc_off + 24u * 128u * sizeof(float2) > table->bytes))) return -1;
    const int r = coli_cuda_ink2_short_moe_async(c->device, (const CcExpert *)fp(table),
                                                 fp(x), fpw(y), p, (void *)c->stream);
    if (!r) c->lost = 1;
    if (r > 0) g_st.ops++;
    return r;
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

static CcBuf *cc_ink2_vm_arena_view_(CcBuf *view, size_t byte_off, size_t bytes) {
    CcCtx *c = live();
    if (!c || (byte_off & 127u) != 0) return nullptr;
    void *ap = nullptr; size_t ab = 0;
    if (!coli_cuda_ink2_vm_arena_ptr(c->device, &ap, &ab) || !ap || byte_off > ab || bytes > ab - byte_off) return nullptr;
    if (!view) {
        view = (CcBuf *)std::calloc(1, sizeof *view);
        if (!view) return nullptr;
        view->is_slice = 1;
    } else if (!view->is_slice) {
        return nullptr;
    }
    view->kind = CC_DEV;
    view->dev = c->device;
    view->bytes = bytes;
    view->d = (float *)((char *)ap + byte_off);
    view->h = nullptr;
    view->down_seq = 0;
    return view;
}
static int cc_ink2_pf_route_win_(CcBuf *lg, CcBuf *prm, CcBuf *cnt_out, const CcInk2PfRouteWin *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !lg || !prm || !cnt_out || cnt_out->kind != CC_DOWN || !p || p->S < 1 || p->E != 128 || p->K != 8) return 0;
    if ((size_t)p->S * 128u * sizeof(float) > lg->bytes ||
        (p->rb_off + 128u) * sizeof(float) > prm->bytes ||
        (size_t)(p->win_idx + 1) * 128u * sizeof(int) > cnt_out->bytes) return 0;
    CcInk2PfRouteWin p2 = *p;
    p2.disc_d = (p->disc_buf && p->disc_buf->kind == CC_DEV && p->disc_buf->dev == c->device &&
                 p->disc_buf->bytes >= (size_t)p->S * 2304u * sizeof(float))
                    ? (void *)fpw(p->disc_buf)
                    : nullptr;
    g_st.ops++;
    if (!coli_cuda_ink2_pf_route_win_async(c->device, fp(lg), fp(prm) + p->rb_off,
                                           (int *)fpw(cnt_out), &p2, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    return 1;
}

static int cc_ink2_prefill_moe_vm_prep_(CcBuf *x_sb, const CcInk2PrefillMoeVm *p) {
    CcCtx *c = live();
    if (!c || !p) return 0;
    if (!x_sb) {
        /* Non-fatal VRAM probe/reservation before opening a frame: never marks c->lost on OOM. */
        return coli_cuda_ink2_prefill_moe_vm_prep_async(c->device, nullptr, p, (void *)c->stream);
    }
    const size_t x_es = p->nq_is_fp16 ? sizeof(__half) : sizeof(float);
    if ((size_t)p->M_sb * (size_t)p->D * x_es > x_sb->bytes) return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_prefill_moe_vm_prep_async(c->device, fp(x_sb), p, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    return 1;
}
static int cc_ink2_prefill_moe_vm_scatter_sconv_(CcBuf *vw_x, CcBuf *prm, CcBuf *ring_in, CcBuf *ring_out,
                                                 int win_idx, int n_w, int row_ofs_w, int w_off, int ring_off,
                                                 float fc, int host_fma) {
    CcCtx *c = live();
    if (!c || !vw_x || !prm || !ring_in || !ring_out || ring_in == ring_out ||
        win_idx < 0 || n_w < 1 || row_ofs_w < 0 || w_off < 0 || ring_off < 0)
        return 0;
    if ((size_t)n_w * 2304u * sizeof(float) > vw_x->bytes ||
        ((size_t)w_off + 2304u * 4u) * sizeof(float) > prm->bytes ||
        ((size_t)ring_off + 2304u * 3u) * sizeof(float) > ring_in->bytes ||
        ((size_t)ring_off + 2304u * 3u) * sizeof(float) > ring_out->bytes)
        return 0;
    g_st.ops++;
    if (!coli_cuda_ink2_prefill_moe_vm_scatter_sconv_async(
            c->device, fpw(vw_x), fp(prm) + w_off, fp(ring_in) + ring_off, fpw(ring_out) + ring_off,
            win_idx, n_w, row_ofs_w, fc, host_fma, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, fpw(vw_x), (size_t)n_w * 2304u);
    return 1;
}
static int cc_ink2_prefill_moe_vm_scatter_(CcBuf **mo_view_io, int win_idx, int n_w, int row_ofs_w, int K, int D,
                                           int host_fma, int is_last_win) {
    CcCtx *c = live();
    if (!c) return 0;
    if (win_idx < 0 && is_last_win) {
        g_st.ops++;
        if (!coli_cuda_ink2_prefill_moe_vm_scatter_async(c->device, nullptr, win_idx, 0, 0, K, D, host_fma, is_last_win,
                                                         (void *)c->stream)) {
            c->lost = 1;
            return 0;
        }
        return 1;
    }
    if (!mo_view_io || n_w < 1 || D < 32) return 0;
    if (!*mo_view_io) {
        *mo_view_io = (CcBuf *)std::calloc(1, sizeof(CcBuf));
        if (!*mo_view_io) return 0;
        (*mo_view_io)->is_slice = 1;
    } else if (!(*mo_view_io)->is_slice) {
        return 0;
    }
    float *mo_ptr = nullptr;
    g_st.ops++;
    if (!coli_cuda_ink2_prefill_moe_vm_scatter_async(c->device, &mo_ptr, win_idx, n_w, row_ofs_w, K, D, host_fma,
                                                     is_last_win, (void *)c->stream) || !mo_ptr) {
        c->lost = 1;
        return 0;
    }
    (*mo_view_io)->kind = CC_DEV;
    (*mo_view_io)->dev = c->device;
    (*mo_view_io)->bytes = (size_t)n_w * (size_t)D * sizeof(float);
    (*mo_view_io)->d = mo_ptr;
    (*mo_view_io)->h = nullptr;
    (*mo_view_io)->down_seq = 0;
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, mo_ptr, (size_t)n_w * (size_t)D);
    return 1;
}

#undef ccg_shfl_src
