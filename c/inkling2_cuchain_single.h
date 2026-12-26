/* inkling2_cuchain_single.h -- the single-conversation CUDA forward. Its convolution banks, lazy KV ranges, expert
 * books and decode graph belong to one model, never to the ready rows of a slot pool.
 * Included after the public chain's common buffer, state and layer helpers. */
/* ---- one layer's pieces ---------------------------------------------------------- */
/* COLI_CUDA_INK2_FUSIONS=0: Inkling-2's layers without the chain's fused kernels (CC_INK2_L4_FUSIONS: the loop gate,
 * the convolutions, K/V, the norms, the projections, the mixes, the gated attention), one op at a time */
static int ink2cc_fusions_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_FUSIONS"); on = !(e && *e == '0'); }
    return on && (cc_ink2_l4_caps() & CC_INK2_L4_FUSIONS);
}
static int ink2cc_single_norm(CcBuf *x, CcBuf *w, size_t wo, CcBuf *y, int rows, int D, float eps) {
    if (D == 2304 && ink2cc_fusions_wanted()) {
        CcInk2NormMulti nm = {rows, D, 1, 0, 0, 0, {(int)wo, 0, 0}, eps, 1.f};
        return cc_ink2_norm_multi(x, NULL, NULL, w, y, NULL, NULL, &nm);
    }
    CcNorm p = {rows, D, 1, 0, D, D, 0, D, D, (int)wo, 0, 0, eps, 1.f};
    return cc_norm(x, w, y, &p);
}
static int ink2cc_norm_f16(CcBuf *x, CcBuf *w, size_t wo, CcBuf *y, CcBuf *h_out, size_t h_off, int h_clamp,
                           int rows, int D, float eps) {
    if (D == 2304 && ink2cc_fusions_wanted()) {
        CcInk2NormMulti nm = {rows, D, 1, 0, 0, 0, {(int)wo, 0, 0}, eps, 1.f};
        return cc_ink2_norm_multi_f16(x, NULL, NULL, w, y, NULL, NULL, h_out, h_off, NULL, 0, NULL, 0, h_clamp, &nm);
    }
    return 0;
}
static int ink2cc_norm_q8(CcBuf *x, CcBuf *w, size_t wo, CcBuf *y, CcBuf *q8_out, int rows, int D, float eps) {
    if (q8_out && rows == 1 && D == 2304 && ink2cc_fusions_wanted()) {
        CcInk2NormMulti nm = {rows, D, 1, 0, 0, 0, {(int)wo, 0, 0}, eps, 1.f};
        return cc_ink2_norm_multi_q8(x, NULL, NULL, w, y, NULL, NULL, q8_out, &nm);
    }
    return ink2cc_single_norm(x, w, wo, y, rows, D, eps);
}
/* a static short convolution through bank `bank` and its scale: (conv + input) / sqrt(K + 1);
 * the taps of weight layer i, the state of state layer v */
static int ink2cc_single_sconv(Ink2CuChain *ch, CcBuf *x, size_t xo, int n, int C, int bank, int i, int v, const Cfg *c) {
    const float fc = (float)sqrt((double)(c->conv_k + 1));
    if (ink2cc_fusions_wanted()) {
        CcSconvFused sf = {n, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v],
                           (int)xo, C, 0, 0, 0, 0, 0, fc};
        return cc_ink2_sconv_fused(x, ch->prm, ch->rings, x, NULL, NULL, &sf);
    }
    CcSconv p = {0, n, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], 0, 1.f};
    CcSconv dv = {2, 0, 0, 0, (int)xo, 0, 0, 0, n * C, fc};
    return cc_sconv(x, ch->prm, ch->rings, &p) && cc_sconv(x, NULL, NULL, &dv);
}
static void ink2cc_ring_pair(Ink2CuChain *ch, int bank, int v, CcBuf **rin, CcBuf **rout) {
    const size_t idx = (size_t)bank * ch->NS + v;
    const uint8_t s = ch->ring_sel[idx];
    *rin  = s ? ch->rings_alt : ch->rings;
    *rout = s ? ch->rings : ch->rings_alt;
    ch->ring_sel[idx] = (uint8_t)(s ^ 1u);
}
static int ink2cc_rings_normalize(Ink2CuChain *ch, Cfg *c) {
    if (!ch->rings_alt || !ch->ring_sel || ch->csd_n == 0) return 1;
    int n_alt = 0, n_main = 0;
    for (int v = 0; v < ch->NS; v++) {
        for (int b = 0; b < 4; b++) {
            if (ink_cs_cells(c, b, v) <= 0) continue;
            if (ch->ring_sel[(size_t)b * ch->NS + v]) n_alt++;
            else n_main++;
        }
    }
    if (n_alt == 0) return 1;
    if (n_main == 0) {
        CcBuf *tmp = ch->rings; ch->rings = ch->rings_alt; ch->rings_alt = tmp;
        memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
        return 1;
    }
    CcRegion *rg = ink2cc_rg(ch, (size_t)n_alt);
    if (!rg) return 0;
    int k = 0;
    for (int v = 0; v < ch->NS; v++) {
        for (int b = 0; b < 4; b++) {
            const size_t idx = (size_t)b * ch->NS + v;
            const size_t nc = (size_t)ink_cs_cells(c, b, v);
            if (nc > 0 && ch->ring_sel[idx]) {
                rg[k++] = (CcRegion){ch->o_csd[idx], ch->o_csd[idx], nc};
            }
        }
    }
    memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
    return cc_copy_regions(ch->rings, ch->rings_alt, rg, k);
}
#include "inkling2_cuchain_park.h"   /* a conversation parked on the device */

static int ink2cc_sconv_oop(Ink2CuChain *ch, CcBuf *x, size_t xo, CcBuf *y, size_t yo, CcBuf *res, CcBuf *blk,
                            size_t blk_off, int blk_row, int post, int n, int C, int bank, int i, int v, const Cfg *c) {
    const float fc = (float)sqrt((double)(c->conv_k + 1));
    CcSconvFused sf = {n, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v],
                       (int)yo, C, 0, C, (int)blk_off, blk_row, post, fc};
    if (n > 8 && x != y && c->conv_k > 1 && ch->rings_alt && ch->ring_sel && !ink2_gq_exact() &&
        ink2_prefill_conv_kv_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV)) {
        CcBuf *rin = NULL, *rout = NULL;
        ink2cc_ring_pair(ch, bank, v, &rin, &rout);
        return cc_ink2_sconv_pf_1l(x, ch->prm, rin, rout, y, res, blk, &sf);
    }
    return cc_ink2_sconv_fused(x, ch->prm, ch->rings, y, res, blk, &sf);
}
/* the sconv after the attention (bank 2), with the attention's pending K/V scatter in its launch; when
 * that launch does not apply, the scatter then the sconv, as before */
static int ink2cc_kvs_flush(Ink2CuChain *ch) {
    if (!ch->kvs_pend) return 1;
    ch->kvs_pend = 0;
    return cc_ink2_kv_scatter(ch->kc[ch->kvs_pend_v], ch->vc[ch->kvs_pend_v], ch->kvs, &ch->kvs_pend_ks);
}
static int ink2cc_sconv_after_attn(Ink2CuChain *ch, CcBuf *x, CcBuf *y, CcBuf *res, CcBuf *blk, size_t blk_off, int blk_row,
                                   int post, int n, int C, int i, int v, const Cfg *c) {
    if (ch->kvs_pend && n == 1 && x != y) {
        const float fc = (float)sqrt((double)(c->conv_k + 1));
        CcSconvFused sf = {n, C, c->conv_k, 0, C, (int)ch->o_cw[2][i], (int)ch->o_csd[(size_t)2 * ch->NS + v],
                           0, C, 0, C, (int)blk_off, blk_row, post, fc};
        const int pv = ch->kvs_pend_v;
        const int r = cc_ink2_ops()->ink2_sconv_fused_kvs(x, ch->prm, ch->rings, y, res, blk, &sf, ch->kc[pv], ch->vc[pv], ch->kvs,
                                                     &ch->kvs_pend_ks);
        if (r >= 0) { ch->kvs_pend = 0; return r; }
    }
    return ink2cc_kvs_flush(ch) && ink2cc_sconv_oop(ch, x, 0, y, 0, res, blk, blk_off, blk_row, post, n, C, 2, i, v, c);
}
static int ink2cc_dconv_oop(Ink2CuChain *ch, Model *m, int i, int v, int bank, CcBuf *xin, CcBuf *xbuf, CcBuf *ybuf, int n) {
    Cfg *c = &m->c; int KV = L_KV(c, i), hd = L_HD(c, i), K = c->conv_k;
    CcInk2Dconv p = {n, KV * hd, K, hd, bank ? (int)ch->vs_off : 0, KV * hd, 0, KV * K, (int)ch->o_cw[bank][i],
                      (int)ch->o_csd[(size_t)bank * ch->NS + v], (float)sqrt((double)(2 * K + 1))};
    int rwp = (n > 8 && ink2cc_fusions_wanted() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ))
              ? cc_ink2_f32_gemm_pf(ch->t_wp[bank][i], xin, 0, ch->dyn, 0, n) : -1;
    if (rwp == 0) return 0;
    int ok = (rwp == 1) ? 1 : cc_matmul(ch->t_wp[bank][i], xin, 0, ch->dyn, 0, n);
    return ok && cc_ink2_dconv_pf(xbuf, ch->dyn, ch->prm, ch->rings, ybuf, &p);
}
/* The projected K and V are in ctx until attention consumes the convolved
 * rows in kvs. No change of the attention weights, cache format or stride. */
static int ink2cc_kv_oop(Ink2CuChain *ch, Model *m, int i, int v, int n) {
    const Cfg *c = &m->c;
    const int kvo = L_KV(c, i) * L_HD(c, i);
    const size_t vs = ch->vs_off;
    if (c->local[i])
        return ink2cc_sconv_oop(ch, ch->ctx, 0, ch->kvs, 0, NULL, NULL, 0, 0, 0, n, kvo, 0, i, v, c) &&
               ink2cc_sconv_oop(ch, ch->ctx, vs, ch->kvs, vs, NULL, NULL, 0, 0, 0, n, kvo, 1, i, v, c);
    return ink2cc_dconv_oop(ch, m, i, v, 0, ch->nk, ch->ctx, ch->kvs, n) &&
           ink2cc_dconv_oop(ch, m, i, v, 1, ch->nv, ch->ctx, ch->kvs, n);
}
static int ink2cc_prepare_qkrv(Ink2CuChain *ch, const Cfg *c, int i, int n, int fused) {
    const int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    const size_t vs = ch->vs_off;
    if (fused && hd == 128 && dr == 16) {
        CcInk2QkrvPrep qp = {n, H, KV, hd, dr, 0, H * hd, 0, H * dr, 0, (int)vs, kvo,
                             (int)ch->o_qc[i], (int)ch->o_rc[i], c->qk_clip, c->rel_clip, c->eps};
        return cc_ink2_qkrv_prep(ch->q, ch->r, ch->kvs, ch->prm, &qp);
    }
    CcInk2Clip qc = {n * H, hd, H, 0, H * hd, 1, (int)ch->o_qc[i], c->qk_clip};
    CcInk2Clip rc = {n * H, dr, H, 0, H * dr, 1, (int)ch->o_rc[i], c->rel_clip};
    CcInk2Clip kc = {n * KV, hd, KV, 0, kvo, 0, 0, c->qk_clip};
    CcNorm vn = {n * KV, hd, KV, (int)vs, kvo, hd, (int)vs, kvo, hd, 0, 0, 2, c->eps, 1.f};
    return cc_ink2_clip(ch->q, ch->prm, &qc) && cc_ink2_clip(ch->r, ch->prm, &rc) &&
           cc_ink2_clip(ch->kvs, NULL, &kc) && cc_norm(ch->kvs, ch->prm, ch->kvs, &vn);
}
/* the attention from nq (and nk, nv on a global layer, or with a loop pass's messages: sep): o_proj's
 * rows into a, the step's K/V rows into state layer v's cache on the device and into kvdst (K at ko,
 * V vstride floats on) */
static int ink2cc_attention_norm_ex_(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n, int pb,
                                     CcBuf *nq_in, CcBuf *uq, CcBuf *uk, CcBuf *uv, CcBuf *r_norm, int r_norm_off, int disc_u,
                                     int tau_gl_off, int tau_sl_off, int sink_off,
                                     CcBuf *nq_q8, int dec_row, CcBuf *kvdst, size_t ko, size_t vstride, int pre_f16) {
    const int defer_ctx_disc = (pre_f16 & 4) != 0;
    pre_f16 &= 3;
    Cfg *c = &m->c;
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    int cap = ch->cap[v], local = c->local[i];
    size_t vs = ch->vs_off;
    const int fus = ink2cc_fusions_wanted();
    const int pf_proj = fus && n > 8 && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ);
    const int oop_kv = fus && n > 8 && (vs + (size_t)n * kvo) * 4 <= cc_bytes(ch->ctx);
    const int conv_kv_pf = fus && n > 8 && !ink2_gq_exact() && ink2_prefill_conv_kv_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV);
    const int vm_disc = conv_kv_pf && (!ink2_prefill_super_batch_on() || n >= 1024) &&
                         ink2_prefill_moe_tiles_on() && ink2_prefill_visit_major_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_VISIT_MAJOR);
    CcBuf *kv_in = oop_kv ? ch->ctx : ch->kvs;
    CcBuf *xk = sep ? ch->nk : nq_in, *xv = sep ? ch->nv : nq_in;
    int ok = 1, sink_done = 0, wp_done = 0;
    /* the narrow BF16 t_sink and t_wp[0..1] before the five-matrix projection, while nq/nk/nv (or hq/hk/hv) are in L2 */
    if (uq && r_norm) {
        if (!conv_kv_pf || !pf_proj || !pre_f16) return 0;
        if (!local && oop_kv && uk && uv && cc_bytes(ch->lg) >= (size_t)n * KV * c->conv_k * sizeof(float)) {
            ColiCudaTensor *t3[3] = {ch->t_sink[i], ch->t_wp[0][i], ch->t_wp[1][i]};
            CcBuf *x3[3] = {uq, uk, uv};
            int wn3[3] = {(int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i]};
            int rn3[3] = {r_norm_off, r_norm_off + n, r_norm_off + (sep ? 2 * n : 0)};
            CcBuf *y3[3] = {ch->ts, ch->dyn, ch->lg};
            size_t yo3[3] = {(size_t)sink_off, 0u, 0u};
            const int r3 = cc_ink2_f32_gemm_norm3_pf(t3, x3, ch->prm, wn3, r_norm, rn3, y3, yo3, n);
            if (r3 == 0) return 0;
            if (r3 == 1) { sink_done = 1; wp_done = 1; }
        }
        if (!sink_done) {
            if (cc_ink2_f32_gemm_norm_pf(ch->t_sink[i], uq, 0, ch->prm, (int)ch->o_n1[i],
                                         r_norm, r_norm_off, ch->ts, (size_t)sink_off, n) != 1)
                return 0;
            sink_done = 1;
            if (!local) {
                if (!oop_kv || !uk || !uv || cc_bytes(ch->lg) < (size_t)n * KV * c->conv_k * sizeof(float)) return 0;
                if (cc_ink2_f32_gemm_norm_pf(ch->t_wp[0][i], uk, 0, ch->prm, (int)ch->o_n2[i],
                                             r_norm, r_norm_off + n, ch->dyn, 0, n) != 1 ||
                    cc_ink2_f32_gemm_norm_pf(ch->t_wp[1][i], uv, 0, ch->prm, (int)ch->o_n3[i],
                                             r_norm, r_norm_off + (sep ? 2 * n : 0), ch->lg, 0, n) != 1)
                    return 0;
                wp_done = 1;
            }
        }
    } else if (conv_kv_pf && pf_proj) {
        int rs = cc_ink2_f32_gemm_pf(ch->t_sink[i], nq_in, 0, ch->ts, (size_t)sink_off, n);
        if (rs == 0) return 0;
        if (rs == 1) sink_done = 1;
        if (!local && oop_kv && cc_bytes(ch->lg) >= (size_t)n * KV * c->conv_k * sizeof(float)) {
            int rw0 = cc_ink2_f32_gemm_pf(ch->t_wp[0][i], ch->nk, 0, ch->dyn, 0, n);
            int rw1 = (rw0 == 1) ? cc_ink2_f32_gemm_pf(ch->t_wp[1][i], ch->nv, 0, ch->lg, 0, n) : -1;
            if (rw0 == 0 || rw1 == 0) return 0;
            if (rw0 == 1 && rw1 == 1) wp_done = 1;
        }
    }
    int q5 = -1;
    if (pre_f16) {
        if (!pf_proj || !oop_kv) return 0;
        if (vm_disc && n >= 1024 && sink_done && (local || wp_done)) {
            if (uq) {
                if (disc_u)
                    (void)cc_ink2_discard_l2_3(uq, (uk && uk != uq) ? uk : NULL,
                                               (uv && uv != uq && uv != uk) ? uv : NULL,
                                               (size_t)n * (size_t)c->hidden * sizeof(float));
            } else {
                (void)cc_ink2_discard_l2_3(nq_in, !local ? ch->nk : NULL, !local ? ch->nv : NULL,
                                           (size_t)n * (size_t)c->hidden * sizeof(float));
            }
        }
        q5 = cc_ink2_qkrvag_f16x_pf(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                                    ch->a, 0,
                                    sep ? ch->a : NULL, sep ? (size_t)n * (size_t)c->hidden : 0,
                                    sep ? ch->kvs : NULL, 0,
                                    ch->q, kv_in, vs, ch->r, ch->gt, n);
        if (q5 != 1) return 0;
        if (vm_disc && sep && n >= 1024 && !ch->kvh)
            (void)cc_ink2_discard_l2(ch->kvs, 0, (size_t)n * (size_t)c->hidden * sizeof(uint16_t));
    } else if (n == 1 && fus && !oop_kv) {
        if (nq_q8) q5 = cc_ink2_qkrvag_s1_preq(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                                               nq_q8, sep ? 3 : 1, ch->q, kv_in, vs, ch->r, ch->gt);
        if (q5 < 0) q5 = cc_ink2_qkrvag_s1(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                                           nq_in, xk, xv, ch->q, kv_in, vs, ch->r, ch->gt);
    } else if (pf_proj) {
        q5 = cc_ink2_qkrvag_pf(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i],
                               nq_in, xk, xv, ch->q, kv_in, vs, ch->r, ch->gt, n);
    }
    if (q5 == 0) ok = 0;
    else if (q5 < 0)
        ok = cc_matmul(ch->t_q[i], nq_in, 0, ch->q, 0, n) && cc_matmul(ch->t_k[i], xk, 0, kv_in, 0, n) &&
             cc_matmul(ch->t_v[i], xv, 0, kv_in, vs, n) && cc_matmul(ch->t_r[i], nq_in, 0, ch->r, 0, n) &&
             cc_matmul(ch->t_ag[i], nq_in, 0, ch->gt, 0, n);
    /* a decode row's sink in conv_qkrv's launch (below), when that launch is the one taken */
    const int sink_conv = !sink_done && !pf_proj && dec_row && n == 1 && H == 24 && KV == 8 && hd == 128 && dr == 16 &&
                          c->conv_k >= 1 && c->conv_k <= 9 && (cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS) &&
                          (local || cc_bytes(ch->lg) / sizeof(float) >= (size_t)2 * KV * c->conv_k) &&
                          ink2cc_sink_fuse_wanted() && cc_ink2_l6_ready();
    if (ok && !sink_done && !sink_conv) {
        int rs = pf_proj ? cc_ink2_f32_gemm_pf(ch->t_sink[i], nq_in, 0, ch->ts, (size_t)sink_off, n) : -1;
        if (rs == 0) ok = 0;
        else if (rs < 0) ok = cc_matmul(ch->t_sink[i], nq_in, 0, ch->ts, (size_t)sink_off, n);
    }
    /* the K/V convolution, clip, norm and ring scatter in one launch, then the QR clip: no kvs traffic, no kv_scatter */
    const int direct_kv = (pb == 0 || pb + n <= cap);
    if (ok && conv_kv_pf && oop_kv && !kvdst && H == KV * 3 && hd == 128 && dr == 16 && n <= cap &&
        c->conv_k >= 2 && c->conv_k <= 9 && ch->rings_alt && ch->ring_sel &&
        (!ch->kvh || (vs + (size_t)n * kvo) * 4 <= cc_bytes(ch->kvs)) &&
        (direct_kv || (ch->kv_ring_k && ch->kv_ring_v && cc_bytes(ch->kv_ring_k) == cc_bytes(ch->kc[v])))) {
        CcBuf *kc_dst = direct_kv ? ch->kc[v] : ch->kv_ring_k;
        CcBuf *vc_dst = direct_kv ? ch->vc[v] : ch->kv_ring_v;
        CcBuf *kvs_pf = ch->kvh ? ch->kvs : NULL;
        CcBuf *rk_in = NULL, *rk_out = NULL, *rv_in = NULL, *rv_out = NULL;
        ink2cc_ring_pair(ch, 0, v, &rk_in, &rk_out);
        ink2cc_ring_pair(ch, 1, v, &rv_in, &rv_out);
        if (local) {
            ok = cc_ink2_kv_sconv_prep_pf_h(ch->ctx, ch->prm, rk_in, rk_out, rv_in, rv_out, kc_dst, vc_dst, kvs_pf,
                                            n, KV, c->conv_k, (int)vs, (int)ch->o_cw[0][i], (int)ch->o_cw[1][i],
                                            (int)ch->o_csd[v], (int)ch->o_csd[ch->NS + v],
                                            pb, cap, (float)sqrt((double)(c->conv_k + 1)), c->qk_clip, c->eps);
        } else {
            if (!wp_done) {
                if (cc_bytes(ch->lg) < (size_t)n * KV * c->conv_k * sizeof(float)) return 0;
                ok = cc_matmul(ch->t_wp[0][i], ch->nk, 0, ch->dyn, 0, n) &&
                     cc_matmul(ch->t_wp[1][i], ch->nv, 0, ch->lg, 0, n);
            }
            ok = ok && cc_ink2_kv_dconv_prep_pf_h(ch->ctx, ch->dyn, ch->lg, ch->prm, rk_in, rk_out, rv_in, rv_out,
                                                  kc_dst, vc_dst, kvs_pf, n, KV, c->conv_k, (int)vs,
                                                  (int)ch->o_cw[0][i], (int)ch->o_cw[1][i],
                                                  (int)ch->o_csd[v], (int)ch->o_csd[ch->NS + v],
                                                  pb, cap, (float)sqrt((double)(2 * c->conv_k + 1)), c->qk_clip, c->eps);
        }
        CcRelAttn a = {n, H, KV, hd, pb, cap, local ? c->window : 0, L_EXT(c, i), dr,
                        0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i],
                        local ? tau_sl_off : tau_gl_off,
                        (float)(1.0 / sqrt((double)hd)), 1, sink_off};
        ok = ok && cc_ink2_qr_clip_pf(ch->q, ch->r, ch->prm, n, H, (int)ch->o_qc[i], (int)ch->o_rc[i], c->qk_clip, c->rel_clip) &&
             cc_ink2_relattn_pf(ch->q, ch->kc[v], ch->vc[v],
                                kvs_pf ? kvs_pf : kc_dst, kvs_pf ? kvs_pf : vc_dst,
                                ch->ctx, ch->r, ch->prm, ch->ts, ch->gt, &a);
        if (!ok) return 0;
        /* discard the dead dirty lines (q, gt, r, and under KV16 the FP32 kvs still in L2) before O_proj;
         * cc_ink2_relattn_pf does all four in one launch when n >= 1024 */
        if (vm_disc && !(ink2_prefill_super_batch_on() && n >= 1024)) {
            (void)cc_ink2_discard_l2(ch->q,  0, (size_t)n * (size_t)(H * hd) * sizeof(float));
            (void)cc_ink2_discard_l2(ch->gt, 0, (size_t)n * (size_t)(H * hd) * sizeof(float));
            (void)cc_ink2_discard_l2(ch->r,  0, (size_t)n * (size_t)(H * dr) * sizeof(float));
            if (kvs_pf) (void)cc_ink2_discard_l2(ch->kvs, 0, (vs + (size_t)n * (size_t)kvo) * sizeof(float));
        }
        if (!direct_kv) {
            if (n == cap) {
                CcBuf *tk = ch->kc[v]; ch->kc[v] = ch->kv_ring_k; ch->kv_ring_k = tk;
                CcBuf *tv = ch->vc[v]; ch->vc[v] = ch->kv_ring_v; ch->kv_ring_v = tv;
            } else {
                if (!cc_ink2_kv_ring_merge(ch->kc[v], ch->vc[v], kc_dst, vc_dst, n, KV, pb, cap)) return 0;
            }
        }
        if (!cc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n)) return 0;
        if (vm_disc && !defer_ctx_disc)
            (void)cc_ink2_discard_l2_3(ch->ctx, NULL, NULL,
                                       (size_t)n * (size_t)(H * hd) * sizeof(float));
        return 1;
    }
    const int conv_qkrv = dec_row && n == 1 && H == 24 && KV == 8 && hd == 128 && dr == 16 &&
                          c->conv_k >= 1 && c->conv_k <= 9 && (cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS) &&
                          (local || cc_bytes(ch->lg) / sizeof(float) >= (size_t)2 * KV * c->conv_k);
    if (conv_qkrv) {
        const int K = c->conv_k;
        CcInk2KvConvQkrvS1 p = {H, KV, K, 0, 0, 0, (int)vs, (int)ch->o_qc[i], (int)ch->o_rc[i],
                                (int)ch->o_cw[0][i], (int)ch->o_cw[1][i], (int)ch->o_csd[v], (int)ch->o_csd[ch->NS + v],
                                0, KV * K, (float)sqrt((double)((local ? K : 2 * K) + 1)), c->qk_clip, c->rel_clip, c->eps};
        /* Router logits are first written after attention. Store both dynamic tap vectors there together. */
        if (!local) {
            const int rw = ok && ink2cc_sink_fuse_wanted() && cc_ink2_l6_ready()   /* both taps in one launch */
                               ? cc_ink2_ops()->ink2_f32_gemv_pair(ch->t_wp[0][i], ch->nk, ch->lg, 0, ch->t_wp[1][i], ch->nv, ch->lg, (size_t)KV * K)
                               : -1;
            if (rw >= 0) ok = ok && rw;
            else ok = ok && cc_matmul(ch->t_wp[0][i], ch->nk, 0, ch->lg, 0, 1) &&
                      cc_matmul(ch->t_wp[1][i], ch->nv, 0, ch->lg, KV * K, 1);
        }
        int rcs = -1;
        if (ok && sink_conv) {   /* the sink in conv_qkrv's launch */
            rcs = cc_ink2_ops()->ink2_conv_qkrv_sink_s1(ch->q, ch->r, ch->kvs, local ? NULL : ch->lg, ch->prm, ch->rings, &p,
                                                   ch->t_sink[i], nq_in, ch->ts, (size_t)sink_off);
            if (rcs < 0) ok = cc_matmul(ch->t_sink[i], nq_in, 0, ch->ts, (size_t)sink_off, n);
        }
        if (rcs >= 0) ok = ok && rcs;
        else ok = ok && cc_ink2_conv_qkrv_s1(ch->q, ch->r, ch->kvs, local ? NULL : ch->lg, ch->prm, ch->rings, &p);
    } else {
        if (ok && sink_conv) ok = cc_matmul(ch->t_sink[i], nq_in, 0, ch->ts, (size_t)sink_off, n);   /* the sink on its own */
        if (oop_kv) ok = ok && ink2cc_kv_oop(ch, m, i, v, n);
        else if (local) ok = ok && ink2cc_single_sconv(ch, ch->kvs, 0, n, kvo, 0, i, v, c) &&
                                   ink2cc_single_sconv(ch, ch->kvs, vs, n, kvo, 1, i, v, c);
        else ok = ok && ink2cc_dconv(ch, m, i, v, 0, ch->nk, n) && ink2cc_dconv(ch, m, i, v, 1, ch->nv, n);
        ok = ok && ink2cc_prepare_qkrv(ch, c, i, n, fus);
    }
    CcRelAttn a = {n, H, KV, hd, pb, cap, local ? c->window : 0, L_EXT(c, i), dr,
                    0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i],
                    local ? tau_sl_off : tau_gl_off,
                    (float)(1.0 / sqrt((double)hd)), 1, sink_off};
    int ctx_q8_ok = 0;
    if (ok && dec_row && hd == 128 && dr == 16 && H == KV * 3) {
        int rr = cc_ink2_relattn_s1(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->ctx_q8, ch->kvs, ch->r, ch->prm,
                                    ch->ts, ch->gt, NULL, &a, -1, 0);
        if (rr == 1) ctx_q8_ok = 1;
        else if (rr == 0) ok = 0;
        else ok = cc_relattn_gated(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, ch->gt, &a);
    } else if (fus) {
        ok = ok && cc_relattn_gated(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, ch->gt, &a);
    } else {
        CcEw gate = {CC_EW_SIGMUL, n * H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        ok = ok && cc_ink2_l4_relattn(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, &a) &&
             cc_ew(ch->ctx, ch->ctx, ch->gt, NULL, NULL, &gate);
    }
    if (!ok) return 0;
    /* Decode S=1 lazy path: run O_proj BEFORE kv_scatter (disjoint buffers: ctx/ctx_q8->a vs kvs->kc/vc)
     * to avoid GDDR6 write-to-read turnaround right before 0.5-wave O_proj. */
    if (n == 1 && !kvdst && fus && hd == 128) {
        if (ctx_q8_ok) {
            int ro = cc_ink2_q8_s1_preq(ch->t_o[i], ch->ctx_q8, ch->a);
            if (ro == 0) return 0;
            if (ro < 0) ok = cc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n);
        } else {
            ok = cc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n);
        }
        if (!ok) return 0;
        CcInk2KvScatter ks = {n, KV, hd, pb, cap, 0, (int)vs, kvo};
        if (ch->kvs_defer) {   /* launched with the sconv that follows (ink2cc_sconv_after_attn) */
            ch->kvs_pend = 1; ch->kvs_pend_ks = ks; ch->kvs_pend_v = v;
            return 1;
        }
        return cc_ink2_kv_scatter(ch->kc[v], ch->vc[v], ch->kvs, &ks);
    }
    /* the step's rows into the cache after the attention read them: the last `cap` of them */
    if (fus && hd == 128) {
        CcInk2KvScatter ks = {n, KV, hd, pb, cap, 0, (int)vs, kvo};
        ok = cc_ink2_kv_scatter(ch->kc[v], ch->vc[v], ch->kvs, &ks);
    } else {
        int s0 = n > cap ? n - cap : 0, nr = (n - s0) * KV;
        CcRegion *rk = ink2cc_rg(ch, (size_t)nr * 2), *rv = rk ? rk + nr : NULL;
        if (!rk) return 0;
        for (int s = s0; s < n; s++) for (int h = 0; h < KV; h++) {
            size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
            rk[(s - s0) * KV + h] = (CcRegion){dst, src, (size_t)hd};
            rv[(s - s0) * KV + h] = (CcRegion){dst, vs + src, (size_t)hd};
        }
        ok = ch->kvh ? (cc_copy_regions_h(ch->kc[v], ch->kvs, rk, nr) && cc_copy_regions_h(ch->vc[v], ch->kvs, rv, nr))
                     : (cc_copy_regions(ch->kc[v], ch->kvs, rk, nr) && cc_copy_regions(ch->vc[v], ch->kvs, rv, nr));
    }
    ok = ok && (!kvdst || (cc_copy(kvdst, ko, ch->kvs, 0, (size_t)n * kvo) && cc_copy(kvdst, ko + vstride, ch->kvs, vs, (size_t)n * kvo)));
    if (!ok) return 0;
    if (ctx_q8_ok) {
        int ro = cc_ink2_q8_s1_preq(ch->t_o[i], ch->ctx_q8, ch->a);
        if (ro == 1) return 1;
        if (ro == 0) return 0;
    }
    return cc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n);
}
static int ink2cc_attention_ex_(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n, int pb,
                                CcBuf *nq_in, int tau_gl_off, int tau_sl_off, int sink_off,
                                CcBuf *nq_q8, int dec_row, CcBuf *kvdst, size_t ko, size_t vstride, int pre_f16) {
    return ink2cc_attention_norm_ex_(ch, m, i, v, sep, n, pb, nq_in, NULL, NULL, NULL, NULL, 0, 0,
                                     tau_gl_off, tau_sl_off, sink_off, nq_q8, dec_row, kvdst, ko, vstride, pre_f16);
}
static int ink2cc_attention_ex(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n, int pb,
                               CcBuf *nq_in, int tau_gl_off, int tau_sl_off, int sink_off,
                               CcBuf *nq_q8, int dec_row, CcBuf *kvdst, size_t ko, size_t vstride) {
    return ink2cc_attention_ex_(ch, m, i, v, sep, n, pb, nq_in, tau_gl_off, tau_sl_off, sink_off,
                                nq_q8, dec_row, kvdst, ko, vstride, 0);
}
static int ink2cc_attention_pf(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n, int pb, int pre_f16) {
    int R = ch->rows;
    return ink2cc_attention_ex_(ch, m, i, v, sep, n, pb, ch->nq, 0, R, 2 * R, NULL, 0, NULL, 0, 0, pre_f16);
}
static int ink2cc_attention(Ink2CuChain *ch, Model *m, int i, int v, int sep, int n, int pb,
                            CcBuf *nq_q8, int dec_row, CcBuf *kvdst, size_t ko, size_t vstride) {
    const int R = ch->rows;
    return ink2cc_attention_ex(ch, m, i, v, sep, n, pb, ch->nq, 0, R, 2 * R, nq_q8, dec_row, kvdst, ko, vstride);
}
/* the MoE output of layer i, state layer v (routed: the host's sum, or the frame's) joining the stream:
 * x = res_src + sconv(mo) */
static int ink2cc_join_ex(Ink2CuChain *ch, Model *m, int i, int v, int n, CcBuf *routed, CcBuf *res_src) {
    Cfg *c = &m->c; int D = c->hidden;
    if (ink2cc_fusions_wanted() && routed != ch->x) {
        if (!ink2cc_sconv_oop(ch, routed, 0, ch->x, 0, res_src, NULL, 0, 0, 1, n, D, 3, i, v, c)) return 0;
        if (n > CC_MOE_FRAME_ROWS && routed == ch->mo && ink2_prefill_moe_tiles_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_MOE_TILES))
            (void)cc_ink2_discard_l2(ch->mo, 0, (size_t)n * (size_t)D * sizeof(float));
        return 1;
    }
    CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return (routed == ch->mo || cc_copy(ch->mo, 0, routed, 0, (size_t)n * D)) &&
           ink2cc_single_sconv(ch, ch->mo, 0, n, D, 3, i, v, c) &&
           cc_ew(ch->x, res_src, ch->mo, NULL, NULL, &add);
}
/* a msg layer's gates k (ik -> hk), v (iv -> hv), q (iq -> hq) of one decode row in two launches, where
 * ink2cc_loop_gate would launch cc_ink2_norm_gate_s1 then cc_ink2_loopgate for each; -1 = not here (nothing launched) */
static int ink2cc_loop_gate3(Ink2CuChain *ch, Model *m, int i, CcBuf *ik, CcBuf *iv, CcBuf *iq, int n, int dec_row) {
    Cfg *c = &m->c;
    if (n != 1 || !dec_row || c->hidden != 2304 || c->loop_r != 64 || !ink2cc_gate3_wanted() || !ink2cc_fusions_wanted() ||
        !(cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS) || !cc_ink2_l6_ready()) return -1;
    static const int gs[3] = {1, 2, 0};
    ColiCudaTensor *td[3], *tf[3], *tg[3];
    CcBuf *h[3] = {ik, iv, iq}, *msg[3], *y[3] = {ch->hk, ch->hv, ch->hq};
    for (int b = 0; b < 3; b++) {
        ColiCudaTensor **t = &ch->t_lg[((size_t)i * 4 + gs[b]) * 3];
        td[b] = t[0]; tf[b] = t[1]; tg[b] = t[2]; msg[b] = ch->msg[gs[b]];
    }
    return cc_ink2_ops()->ink2_loopgate3(td, tf, tg, h, msg, y, ch->lz, c->eps);
}
/* a loop pass's gate g (0 q, 1 k, 2 v, 3 mlp) of layer i: y = (1 - tanh(F z)) h + tanh(G z) msg,
 * z = W [unorm(h); unorm(msg)] (ink2_loop_gate); y may be h */
static int ink2cc_single_loop_gate(Ink2CuChain *ch, Model *m, int i, int g, CcBuf *h, CcBuf *y, int n, int dec_row) {
    Cfg *c = &m->c; int D = c->hidden;
    ColiCudaTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3];
    const int fus = ink2cc_fusions_wanted();
    if (fus && n > 8 && D == 2304 && c->loop_r == 64 && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ)) {
        int rlg = cc_ink2_loopgate_pf(t[0], t[1], t[2], h, ch->msg[g], ch->lz, y, n, c->eps);
        if (rlg == 1) return 1;
        if (rlg == 0) return 0;
    }
    int ok = 1;
    const int down = dec_row && c->loop_r == 64 && (cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS)
                   ? cc_ink2_norm_gate_s1(t[0], h, ch->msg[g], ch->lz, c->eps) : -1;
    if (down == 0) return 0;
    if (down < 0) {
        if (fus && D == 2304) {
            CcInk2NormMulti nm = {n, D, 2, CC_NORM_NOW, 0, 2 * D, {0, 0, 0}, c->eps, 1.f};
            ok = cc_ink2_norm_multi(h, ch->msg[g], NULL, ch->prm, ch->hn2, NULL, NULL, &nm);
        } else {
            CcNorm nh = {n, D, 1, 0, D, D, 0, 2 * D, D, 0, 0, CC_NORM_NOW, c->eps, 1.f};
            CcNorm nm = {n, D, 1, 0, D, D, D, 2 * D, D, 0, 0, CC_NORM_NOW, c->eps, 1.f};
            ok = cc_norm(h, ch->prm, ch->hn2, &nh) && cc_norm(ch->msg[g], ch->prm, ch->hn2, &nm);
        }
        ok = ok && cc_matmul(t[0], ch->hn2, 0, ch->lz, 0, n);
    }
    if (ok && fus && n <= 8 && c->loop_r == 64 && cc_ink2_loopgate(t[1], t[2], ch->lz, h, ch->msg[g], y, n))
        return 1;
    CcEw mix = {CC_EW_LOOPGATE, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return ok && cc_matmul(t[1], ch->lz, 0, ch->lf, 0, n) &&
           cc_matmul(t[2], ch->lz, 0, ch->lgv, 0, n) && cc_ew(y, ch->lf, ch->lgv, h, ch->msg[g], &mix);
}

static int ink2cc_sync_expert_layout(Ink2CuChain *ch, Model *m, int want_p16) {
    Cfg *c = &m->c;
    const int L = c->n_layers, E = c->n_experts, target = want_p16 ? 16 : 0;
    if (!ch->dm_tabh || !ch->dm_rep_g || !ch->dm_fmt || !ch->dm_fmtd || !ch->dm_on) return 1;
    if (want_p16 && (!(cc_ink2_l4_caps() & CC_INK2_L4_PF_MOE_TILES) || c->hidden != 2304 || c->moe_inter != 1152)) return 1;
    int need = 0;
    for (int i = 0; i < L && !need; i++) {
        const int fg = ch->dm_fmt[i], fd = ch->dm_fmtd[i] ? ch->dm_fmtd[i] : fg;
        if ((fg != 140 && fg != 108) || (fd != 140 && fd != 108)) continue;
        if (target == 16 && !ch->dm_on[i]) continue;
        for (int e = 0; e < E; e++) {
            const CcExpert *ex = &ch->dm_tabh[(size_t)i * E + e];
            if (ex->g && ex->u && ex->d && !ex->host && ex->planar != target) { need = 1; break; }
        }
    }
    if (!need) return 1;
    const size_t nt = (size_t)L * E;
    if (!cc_begin() ||
        !cc_ink2_expert_repack(ch->dm_tabh, ch->dm_fmt, ch->dm_fmtd, (const char *)ch->dm_on,
                               L, E, c->hidden, c->moe_inter, target) ||
        (ch->dm_tab && !cc_write(ch->dm_tab, 0, ch->dm_tabh, nt * sizeof(CcExpert))) ||
        !cc_submit(1))
        return 0;
    for (size_t idx = 0; idx < nt; idx++)
        ch->dm_rep_g[idx] = (ch->dm_tabh[idx].planar == 16) ? ch->dm_tabh[idx].g : NULL;
    return 1;
}
static int ink2cc_sync_dense_q8_layout(Ink2CuChain *ch, Model *m, int want_p16) {
    const int target = (want_p16 && ink2_prefill_super_batch_on() && !ink2_gq_exact() &&
                        (cc_ink2_l4_caps() & CC_INK2_L4_PF_MOE_TILES)) ? 16 : 0;
    if (ch->dense_p16 == target) return 1;
    const int L = m->c.n_layers;
    if (!ch->t_q || L < 1 || L > 128) return 1;
    ColiCudaTensor *ts[128 * 6];
    int n = 0;
    for (int i = 0; i < L; i++) {
        if (ch->t_q[i])  ts[n++] = ch->t_q[i];
        if (ch->t_k[i])  ts[n++] = ch->t_k[i];
        if (ch->t_v[i])  ts[n++] = ch->t_v[i];
        if (ch->t_r[i])  ts[n++] = ch->t_r[i];
        if (ch->t_o[i])  ts[n++] = ch->t_o[i];
        if (ch->t_ag[i]) ts[n++] = ch->t_ag[i];
    }
    if (!n) return 1;
    if (!cc_begin() || !cc_ink2_dense_q8_repack(ts, n, target) || !cc_submit(1)) return 0;
    ch->dense_p16 = target;
    return 1;
}
/* the tier's table read again when its residents moved since (and uploaded: between frames, the
 * previous frame waited for), 0 = no experts in the frame this step */
static int ink2cc_single_dm_table(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts;
    if (ch->dm_read && ch->dm_epoch == cut_epoch()) return 1;
    int any = 0;
    for (int i = 0; i < L; i++) {
        int nres = cut_dev_table(i, ch->dm_ent);
        if (nres < 0) { ch->dm_state = -1; return 0; }
        ch->dm_on[i] = nres == E && ink2cc_dm_layer(ch, m, i, ch->dm_ent);
        any |= ch->dm_on[i];
        for (int e = 0; e < E; e++) {
            const size_t idx = (size_t)i * E + e;
            memcpy(&ch->dm_tabh[idx], ch->dm_ent + (size_t)e * INK2CC_ENT, sizeof(CcExpert));
            if (ch->dm_rep_g[idx] && ch->dm_tabh[idx].g == ch->dm_rep_g[idx] && !ch->dm_tabh[idx].host)
                ch->dm_tabh[idx].planar = 16;
            else
                ch->dm_rep_g[idx] = NULL;
            ch->dm_esch[idx * 2] = m->L[i].xgsc ? m->L[i].xgsc[e] : 1.f;
            ch->dm_esch[idx * 2 + 1] = m->L[i].xdsc ? m->L[i].xdsc[e] : 1.f;
        }
    }
    const size_t nt = (size_t)L * E;
    const int want_p16 = any && ink2_prefill_moe_tiles_on() && !ink2_gq_exact() && !(g_topp > 0.f && g_topp < 1.f) && !rt_fp;
    if (!cc_begin() ||
        (want_p16 && (cc_ink2_l4_caps() & CC_INK2_L4_PF_MOE_TILES) && c->hidden == 2304 && c->moe_inter == 1152 &&
         !cc_ink2_expert_repack(ch->dm_tabh, ch->dm_fmt, ch->dm_fmtd, (const char *)ch->dm_on,
                                L, E, c->hidden, c->moe_inter, 16)) ||
        !cc_write(ch->dm_tab, 0, ch->dm_tabh, nt * sizeof(CcExpert)) ||
        !cc_write(ch->dm_tab, ch->dm_esc_off / 4, ch->dm_esch, nt * 2 * sizeof(float)) || !cc_submit(1)) {
        ch->dm_state = -1; return 0;
    }
    for (size_t idx = 0; idx < nt; idx++)
        ch->dm_rep_g[idx] = (ch->dm_tabh[idx].planar == 16) ? ch->dm_tabh[idx].g : NULL;
    ch->dm_epoch = cut_epoch(); ch->dm_read = 1; ch->dm_reads++;
    if (ch->dm_reads == 1) {
        int nl = 0; for (int i = 0; i < L; i++) nl += ch->dm_on[i];
        fprintf(stderr, "[CUDA] inkling2 chain: the routed experts of %d of %d layers in the frame (the tier holds them all on the device)\n",
                nl, L);
    }
    return any;
}
/* Initialize the routed-expert device table and small R8=8 decode buffers once, and refresh the
 * table whenever the tier's residents moved (cut_epoch). Must be called BEFORE cc_begin() because
 * ink2cc_dm_table opens and submits its own frame. */
static int ink2cc_dm_ensure(Ink2CuChain *ch, Model *m) {
    Cfg *c = &m->c; const int L = c->n_layers, E = c->n_experts, K = c->topk;
    if (ch->dm_state < 0 || c->n_shared > 0) return 0;
    if (ch->dm_state == 0) {
        ch->dm_state = -1;
        if (!ink2cc_dm_wanted() || !(cc_ink2_l4_caps() & CC_INK2_L4_MOE) || !cc_moe_ready() || !cut_ready() || cut_devices() > 1 ||
            E < 1 || E > CC_ROUTE_EMAX || K < 1 || K > CC_ROUTE_KMAX) return 0;
        const size_t nt = (size_t)L * E, R8 = CC_MOE_FRAME_ROWS;
        ch->dm_esc_off = (nt * sizeof(CcExpert) + 255) & ~(size_t)255;
        ch->dm_on = calloc((size_t)L, 1); ch->dm_fmt = calloc((size_t)L, sizeof(int));
        ch->dm_gs = calloc((size_t)L, sizeof(int)); ch->dm_fmtd = calloc((size_t)L, sizeof(int));
        ch->dm_ent = malloc((size_t)E * INK2CC_ENT * sizeof(uint32_t));
        ch->dm_tabh = calloc(nt, sizeof(CcExpert)); ch->dm_esch = malloc(nt * 2 * sizeof(float));
        ch->dm_rep_g = calloc(nt, sizeof(void *));
        if (!ch->dm_on || !ch->dm_fmt || !ch->dm_gs || !ch->dm_fmtd || !ch->dm_ent || !ch->dm_tabh || !ch->dm_esch || !ch->dm_rep_g) return 0;
        if (!(ch->dm_tab = cc_buf(ch->dm_esc_off + nt * 2 * sizeof(float), CC_DEV)) ||
            !(ch->dm_ids = cc_buf((size_t)ch->NS * R8 * K * sizeof(int), CC_DOWN)) ||
            !(ch->dm_ids_dev = cc_buf((size_t)ch->NS * R8 * K * sizeof(int), CC_DEV)) ||
            !(ch->dm_w = cc_buf((size_t)ch->NS * R8 * K * sizeof(float), CC_DEV)) ||
            !(ch->dm_hid = cc_buf(cc_moe_hid_floats((int)R8, K, c->hidden, c->moe_inter, E) * sizeof(float), CC_DEV)) ||
            !(ch->dm_y = cc_buf(R8 * (size_t)c->hidden * sizeof(float), CC_DEV)) ||
            !(ch->kvl = cc_buf((size_t)ch->NS * 2 * R8 * ch->kvo_max * sizeof(float), CC_DOWN))) {
            fprintf(stderr, "[CUDA] inkling2 chain: no device memory for the routed experts' buffers; their host's step\n");
            return 0;
        }
        ch->dm_state = 1;
    }
    return ink2cc_single_dm_table(ch, m);
}
/* The step's buffers and table, 1 when a layer of it may run its experts here: a decode step's rows,
 * not with TOPP (its kept ranks are the host's), ROUTE_TRACE, cache routing on the host or a
 * backend without CC_INK2_L4_MOE */
static int ink2cc_single_dmoe(Ink2CuChain *ch, Model *m, int rows) {
    if (rows > CC_MOE_FRAME_ROWS || (g_topp > 0.f && g_topp < 1.f) || rt_fp) return 0;
    return ink2cc_dm_ensure(ch, m);
}
/* COLI_CUDA_INK2_LAZY_SYNC=0: after a forward the host's K/V and states are brought up to date at once, not when
 * the host next needs them */
static int ink2cc_lazy_sync_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_LAZY_SYNC"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_INK2_PREWARM=0: no warm-up when the chain starts; the first prompt pays for it */
static int ink2cc_prewarm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_INK2_PREWARM"); on = !(e && *e == '0'); }
    return on;
}
#include "inkling2_cuchain_prompt.h"   /* a prompt's experts on the device: routing, MoE, super-batch */
/* after the frame: a step whose experts ran there (layer i, state layer v), its K/V rows into the
 * host's cache and its books, as moe_ex and ink_vk_moe keep them */
static void ink2cc_single_dmoe_done(Ink2CuChain *ch, Model *m, int i, int v, int n, int pb, int lazy) {
    const int K = m->c.topk;
    if (!lazy) {
        const size_t reg = (size_t)2 * CC_MOE_FRAME_ROWS * ch->kvo_max;
        ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvl) + (size_t)v * reg, reg / 2);
    }
    const int *ids = (const int *)cc_ptr(ch->dm_ids) + (size_t)v * (size_t)n * K;
    m->ereq += (uint64_t)n * K; m->euse += (uint64_t)n * K;
    for (int j = 0; j < n * K; j++) {
        if (ids[j] < 0) continue;
        if (m->eusage && m->eusage[i]) m->eusage[i][ids[j]]++;
        ehit_mark(m, i, ids[j]);
    }
    cut_dev_count(i, n, K, ids);
    ch->dm_layers++;
}

/* The previous S=1 copy is complete. The next frame's readback must wait until these IDs
 * have been counted. Lazy KV already recorded its dirty range when that frame returned. */
static void ink2cc_flush_books(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->dm_pending) return;
    const int *dq = ch->dq + (size_t)2 * ch->NS;
    const int ndq = ch->dm_pending;
    ch->dm_pending = 0;
    for (int k = 0; k < ndq; k++)
        ink2cc_single_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], 1, 0, 1);
}

/* The shared chain uses one layout for its whole resident table. Check every
 * entry before the first in-place repack, including the backend's alignment. */
static int ink2cc_shared_table_ok(const Ink2CuChain *ch, const Cfg *c) {
    if (c->n_layers != 24 || c->n_experts != 128 || c->topk != 8 || c->hidden != 2304 || c->moe_inter != 1152 ||
        !ch->dm_read || !ch->dm_ids_dev || ch->dm_rows <= CC_MOE_FRAME_ROWS || ch->dm_rows > 2048) return 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (!ch->dm_on[i] || (ch->dm_fmt[i] != 140 && ch->dm_fmt[i] != 108) ||
            (ch->dm_fmtd[i] != 140 && ch->dm_fmtd[i] != 108)) return 0;
        for (int e = 0; e < c->n_experts; e++) {
            const CcExpert *x = &ch->dm_tabh[(size_t)i * c->n_experts + e];
            if (x->host || x->planar || !x->g || !x->u || !x->d ||
                (((uintptr_t)x->g | (uintptr_t)x->u | (uintptr_t)x->d) & 127u)) return 0;
        }
    }
    return 1;
}
static int ink2cc_shared_tiles_wanted(const Ink2CuChain *ch) {
    const int caps = CC_INK2_L4_SHARED_TILES | CC_INK2_L4_PF_MOE_TILES | CC_INK2_L4_PREFILL_MOE | CC_INK2_L4_PF_DEV_ROUTE;
    const char *exact = getenv("COLI_CUDA_BD_FLOAT");
    return ch->single && !ch->legacy && g_ink2_profile == INK2_GPU_L4 && g_cu_chain == 1 && ch->kv8 &&
           ink2_shared_tiles_on() && (cc_ink2_l4_caps() & caps) == caps && !ink2_gq_exact() && !(exact && *exact == '1') &&
           ink2cc_fusions_wanted() && ink2_prefill_moe_on() && ink2_prefill_dev_route_on() && ink2_prefill_moe_tiles_on() &&
           ink2_glu_fuse_on() && ink2_q8_grp_on() && ink2_sw_on(getenv("COLI_CUDA_NVFP4_FAST")) &&
           ink2_sw_on(getenv("COLI_CUDA_BD_TILES")) && ink2_sw_on(getenv("COLI_CUDA_BD_HCM")) &&
           ink2_sw_on(getenv("COLI_CUDA_TC_F16")) && ink2_sw_on(getenv("COLI_CUDA_TC_GEMM"));
}
static void ink2cc_prepare_shared_tiles(Ink2CuChain *ch, Model *m) {
    if (!ink2cc_shared_tiles_wanted(ch) || !ink2cc_shared_table_ok(ch, &m->c)) return;
    const size_t nt = (size_t)m->c.n_layers * m->c.n_experts;
    if (!cc_reserve(&ch->pf_cntd, m->c.n_experts * sizeof(int), CC_DOWN)) return;
    ch->dm_rep_g = calloc(nt, sizeof(*ch->dm_rep_g));
    if (!ch->dm_rep_g) return;
    if (!cc_ink2_shared_table(ch->dm_tab, ch->dm_hid)) {
        free(ch->dm_rep_g); ch->dm_rep_g = NULL;
        return;
    }
    ch->shared_tiles = 1;
    if (!ink2cc_sync_expert_layout(ch, m, 1)) {
        ink2cc_release_shared_tiles(ch, m);
        return;
    }
    for (size_t k = 0; k < nt; k++) if (!ch->dm_rep_g[k]) {
        ink2cc_release_shared_tiles(ch, m);
        return;
    }
    fprintf(stderr, "[CUDA] inkling2 chain: grouped prompt and shared decode on 16x128 expert tiles\n");
}

/* Only the verified L4 profile with one fully resident table is eligible.
 * A declined allocation leaves the normal prompt or controller path live. */
static void ink2cc_prime_shared(Ink2CuChain *ch, Model *m) {
    const Cfg *c = &m->c;
    int rows = ch->dm_rows;
    if (m->max_t > 0 && rows > m->max_t) rows = m->max_t;
    if (rows <= CC_MOE_FRAME_ROWS || !ink2cc_bufs(ch, m, rows, 1)) return;
    /* Prepare the tiled projections, routing arena and launches before
     * the first visit. The bound table keeps the shared decoder selected. */
    (void)cc_ink2_prewarm(rows, c->topk, c->hidden, c->moe_inter, c->n_experts,
                          ch->hmax, L_HD(c, 0), m->max_t);
    if (!cc_finish()) return;
    if (ch->t8[0] && ink2cc_f8mm_on() && ch->dm_rows >= 64 && cc_begin()) {
        const int rc = cc_ink2_prime_f8mm(ch->t8[0], ch->dm_y, ch->dm_hid, ch->dm_w, ch->lt_ws);
        if (!cc_submit(1) || !rc) return;
    }
    /* The shared path still uses the original Q8_0 matrices when an
     * unpadded output cannot hold the FP8 projection. Repack only after
     * uploading the FP8 copies and fixing the chunk size. */
    const ColiCudaInk2ChainOps *ops = cc_ink2_gate_pf_ops();
    if (ops && ops->ink2_dense_q8_repack && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ) &&
        !ink2cc_sync_dense_q8_layout(ch, m, 1)) {
        ch->dense_p16 = 16;   /* even a partially submitted pack needs undoing */
        ink2cc_release_shared_tiles(ch, m);
        return;
    }
    if (ops && c->loop_p > 1 && c->loop_r == 64 && ink2cc_lg_on() && ink2_prefill_norm_fuse_on()) {
        const int count = 4 * (c->loop_e - c->loop_s);
        if (count < 1 || count > 128) return;
        const size_t bytes = (size_t)count * 4 * c->hidden * c->loop_r * sizeof(uint16_t);
        CcBuf *pack = cc_buf(bytes, CC_DEV);
        if (pack && cc_begin()) {
            int rc = ops->ink2_gate_pack(ch->t_lg + (size_t)12 * c->loop_s, count, pack);
            if (cc_submit(1) && rc == 1) ch->lg_half = pack;
        }
        if (!ch->lg_half) cc_free(pack);
    }
}

/* Pre-warm the CUDA chain before READY: the one-time setup, the mirror, the scratch, dm_ensure, the kernels'
 * attributes and modules and the first memsets move to startup. A scratch OOM is not fatal, so that smaller cards
 * stay functional. */
static void ink2cc_prewarm(Model *m) {
    if (!g_cu_chain || !ink2cc_single_path() || !ink2cc_prewarm_wanted()) return;
    Ink2CuChain *ch = ink2cc_setup(m);
    if (!ch || ch->failed) return;
    Cfg *c = &m->c;
    if (m->K && m->max_t > 0 && !ink2cc_mirror(ch, m)) return;
    if (!ch->legacy) {
        /* Choose the chunk before reserving optional L4 buffers. The scratch
         * high-water mark must follow the actual prompts, just as on dev:
         * cc_ink2_f8mm only accepts outputs that fit S rounded up to 32 rows.
         * Reserving CTX_MAX here can silently pick a different projection. */
        ink2cc_chunk_pick();
        if (ink2cc_dmoe(ch, m, ink2cc_chunk_rows())) ink2cc_prepare_shared_tiles(ch, m);
        ink2cc_prepare_side_projections(ch, m);
        ink2cc_upload_embedding(ch, m);
        if (ch->shared_tiles) ink2cc_prime_shared(ch, m);
        return;
    }
    int CH = ink2cc_chunk_rows();
    int warm_rows = (m->max_t > 0 && m->max_t < CH) ? m->max_t : CH;
    if (!ink2cc_scratch(ch, m, warm_rows)) {
        fprintf(stderr, "[CUDA] inkling2 chain: prewarm scratch for %d rows declined; deferring to first forward\n", warm_rows);
        return;
    }
    ink2cc_upload_embedding(ch, m);
    (void)ink2cc_dm_ensure(ch, m);
    (void)ink2cc_sync_dense_q8_layout(ch, m, !ink2_gq_exact());
    int hd0 = c->head_dim > 0 ? c->head_dim : L_HD(c, 0);
    (void)cc_ink2_prewarm(warm_rows, c->topk, c->hidden, c->moe_inter, c->n_experts,
                          ch->hmax, hd0, m->max_t > 0 ? m->max_t : 1024);
    (void)cc_finish();
}

static int ink2cc_can_gpu_embed(Model *m, const int *ids, int S) {
    if (!g_cu_chain || !ink2cc_single_path() || (g_cu_chain == 2 && S <= 2) || m->mux_rows || !ids || S <= 8 || m->c.hidden != 2304 ||
        !ink2_prefill_bf16_on() || !(cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16)) return 0;
    Ink2CuChain *ch = ink2cc_setup(m);
    if (!ch || ch->failed) return 0;
    if (!ch->emb_q8 && ch->legacy) ink2cc_upload_embedding(ch, m);
    if (!ch->emb_q8 || ch->emb_rows <= 0) return 0;
    for (int s = 0; s < S; s++) if ((unsigned)ids[s] >= (unsigned)ch->emb_rows) return 0;
    return 1;
}

static int ink2cc_embed_chunk(Ink2CuChain *ch, const Model *m, const int *ids, int n) {
    return cc_write(ch->ids_up, 0, ids, (size_t)n * sizeof(int)) &&
           cc_ink2_embd_q8(ch->emb_q8, ch->ids_up, ch->prm, ch->has_emb_norm ? (int)ch->o_emb_norm : -1,
                           ch->x, n, m->c.eps);
}

/* Every layer for S rows from host rows xh (or token ids on device when ids != NULL), the last row's
 * logits (softcapped) into `logit`; xh gets the rows the final norm reads (the output mix applied)
 * when want_x. 0 = not taken: xh is as it was and the caller runs the step on the CPU (after
 * ink2cc_recover when the device was lost). 1 = taken. */
static int ink2cc_forward_single(Model *m, float *xh, const int *ids, int S, int pos_base, int want_x, float *logit) {
    if (!g_cu_chain) return 0;
    if (g_cu_chain == 2 && S <= 2) return 0;   /* prompts only: decode on the CPU */
    if (m->mux_rows) return 0;
    Ink2CuChain *ch = ink2cc_setup(m);
    if (!ch || ch->failed) return 0;
    ch->kvs_pend = 0; ch->kvs_defer = 0;   /* nothing pending from a lost frame */
    if (ch->graph_frame && (S != 1 || want_x)) ink2cc_drop_graph(ch);
    const int use_gpu_emb = (ids != NULL && ch->emb_q8 != NULL && ch->emb_rows > 0 && ink2_prefill_bf16_on());
    if (!use_gpu_emb && !xh) return 0;
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, E = c->n_experts, K = c->topk, blkn = c->res_block > 0 ? c->res_block : 1;
    int mirror_ok = ink2cc_mirror(ch, m);
    if (mirror_ok) cc_ink2_l4_kv16(ch->kvh);
    int CH = mirror_ok ? ink2cc_chunk_rows() : 1, rows = S < CH ? S : CH;
    if (!mirror_ok || pos_base + S > m->max_t || !ink2cc_scratch(ch, m, rows) ||
        (want_x && (!xh || !cc_reserve(&ch->xd, (size_t)rows * D * sizeof(float), CC_DOWN)))) {
        fprintf(stderr, "[CUDA] inkling2 chain: device memory for %d rows refused; per-matrix path\n", rows);
        ink2cc_sync_host(m);
        ink2cc_free_own(m, ch);
        ch->failed = 1;
        return 0;
    }
    float *xfin = want_x ? malloc((size_t)S * D * sizeof(float)) : NULL;
    if (want_x && !xfin) return 0;
    int *dq = ch->dq, ndq = 0;   /* this frame's in-frame steps (i, v) */
    const int lazy = (m->mtp == NULL) && ink2cc_lazy_sync_wanted();
    const int defer = ch->dm_defer && m->ink2_serve_decode && S == 1 && lazy && !want_x;
    if (ch->dm_pending && (!defer || ch->dm_epoch != cut_epoch()))
        ink2cc_flush_books(m);
    int c0 = 0;
    if (lazy && S > rows) {
        int vm_rc = ink2cc_forward_vm(ch, m, xh, ids, use_gpu_emb, S, rows, pos_base, want_x, xfin, logit, &c0);
        if (vm_rc < 0) goto lost;
        if (coli_prompt_break()) { free(xfin); return 0; }
    }
    for (; c0 < S; c0 += rows) {
        if (coli_prompt_break()) { free(xfin); return 0; }
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0, R = ch->rows;
        int dmoe = ink2cc_single_dmoe(ch, m, n);   /* the table read (and uploaded) before the frame begins */
        int pf_moe = !dmoe && n > CC_MOE_FRAME_ROWS && !rt_fp && !ink2_gq_exact() && c->n_shared == 0 &&
                     ink2_prefill_moe_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PREFILL_MOE) &&
                     ink2cc_dm_ensure(ch, m);
        if (ch->dm_state == 1) {
            const int want_p16 = (dmoe || pf_moe) && ink2_prefill_moe_tiles_on() && !ink2_gq_exact();
            if (!ink2cc_sync_expert_layout(ch, m, want_p16)) goto lost;
        }
        if (!ink2cc_sync_dense_q8_layout(ch, m, !ink2_gq_exact())) goto lost;
        if (!cc_begin()) goto lost;
        if (use_gpu_emb) {
            if (!ink2cc_embed_chunk(ch, m, ids + c0, n)) goto lost;
        } else {
            if (!cc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float))) goto lost;
        }
        if (!ink2cc_push_state(ch, m)) goto lost;
        ndq = 0;
        {   /* attention's tau: the global layers' log-length scale, then 1 for the sliding ones */
            float tau[2 * 512];
            float *tp = n <= 512 ? tau : malloc((size_t)2 * R * sizeof(float));
            if (!tp) goto lost;
            for (int s = 0; s < n; s++) {
                float t = 1.f;
                if (c->log_floor > 0) { double en = (double)(pb + s + 1) / c->log_floor; if (en > 1.0) t = 1.f + c->log_alpha * (float)log(en); }
                tp[s] = t;
            }
            for (int s = 0; s < n; s++) tp[n + s] = 1.f;
            int wok = cc_write(ch->ts, 0, tp, (size_t)n * sizeof(float)) && cc_write(ch->ts, (size_t)R, tp + n, (size_t)n * sizeof(float));
            if (tp != tau) free(tp);
            if (!wok) goto lost;
        }
        /* the steps in the CPU's order: the layers before the loop, its passes, the layers after */
        const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L, nl_loop = le - ls;
        const int steps = L + (lp ? (c->loop_p - 1) * nl_loop : 0);
        const int last = c0 + n == S;
        const int graph_ok = ch->graph_ops && ch->ids_up && S == 1 && lazy && !want_x && dmoe && D == 2304 &&
                             ink2cc_fusions_wanted() && !ink2_gq_exact() && !memchr(ch->dm_on, 0, (size_t)L);
        int recording = 0, ok = 1;
        if (graph_ok) {
            CcStats st;
            cc_stats(&st);
            /* The first eager pass warms the current attention grid and its scratch. Other
             * chain frames or expert table changes can replace storage used by a capture. */
            if (!ch->graph_frame || st.frames != ch->graph_frame + 1 || pb != ch->graph_next ||
                pb % 128 == 0 || ch->graph_epoch != ch->dm_epoch) {
                ink2cc_drop_graph(ch);
            } else {
                /* The input embedding already consumed ids_up on this stream. */
                if (!cc_write(ch->ids_up, 0, &pb, sizeof(pb))) goto lost;
                if (ch->graph) {
                    if (!ch->graph_ops->ink2_graph_launch(ch->graph)) goto lost;
                    ch->graph_replays++;
                    ndq = steps;  /* the same device-resident visits, in the same dq order */
                } else {
                    recording = ch->graph_ops->ink2_graph_begin(ch->ids_up);
                    if (!recording) { ch->graph_declines++; ch->graph_ops = NULL; }
                }
            }
            ch->graph_frame = st.frames;
            ch->graph_epoch = ch->dm_epoch;
            ch->graph_next = pb + 1;
            if (ch->graph) goto decode_queued;
        } else if (ch->graph_frame) ink2cc_drop_graph(ch);
record_layers:
        ndq = 0;
        int pending = 0, B = 0, pi = 0, pv = 0, preB = 0, nprev = 0, prev_dev = 0, loop_prep_ok = 0;
        CcBuf *res_cur = ch->res;
        for (int st = 0; st < steps && ok; st++) {
            int i, v, pass = 0;
            if (st < le) i = v = st;
            else if (st < le + (c->loop_p - 1) * nl_loop) {
                pass = 1 + (st - le) / nl_loop; i = ls + (st - le) % nl_loop; v = ink_sl(c, pass, i);
            } else i = v = st - (lp ? (c->loop_p - 1) * nl_loop : 0);
            Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
            int local = c->local[i];
            if (pending) ok = ink2cc_join_ex(ch, m, pi, pv, n, prev_dev == 2 ? ch->mo : prev_dev ? ch->dm_y : ch->routed, res_cur);
            const int dl = dmoe && ch->dm_on[i];   /* its experts here, no wait */
            const int msg = lp && pass > 0;   /* a later pass: this layer's four messages */
            const int fus = ink2cc_fusions_wanted();
            const int dec_row = (n == 1 && fus && !ink2_gq_exact() && D == 2304 && (cc_ink2_l4_caps() & CC_INK2_L4_DEC_ROW));
            const int bf16_pf = (fus && n > 8 && D == 2304 && !ink2_gq_exact() &&
                                ink2_prefill_bf16_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_BF16));
            if (ok && lp && i == ls) {
                if (pass == 0) {   /* the loop's input stream, which every pass starts from */
                    loop_prep_ok = 0;
                    ok = cc_copy(ch->xpre, 0, ch->x, 0, (size_t)n * D);
                    preB = B;
                } else {   /* the last pass's output and its block states but its first, for the messages */
                    nprev = B - preB - 1;
                    if (bf16_pf && ch->lg_bf16_ok && c->loop_r == 64 && nprev == 1 && preB + 1 < ch->maxb &&
                        nl_loop >= 1 && nl_loop <= 16 && (size_t)(12 * nl_loop + 3) * n * 4 <= cc_bytes(ch->hn2) &&
                        (size_t)3 * n * 64 * 4 <= cc_bytes(ch->lf)) {
                        ok = cc_ink2_loop_prep_pf(ch->x, ch->xpre, ch->blk, ch->prm, ch->pblk, ch->hn2,
                                                  n, ch->maxb, preB + 1, nl_loop, (int)ch->o_lq,
                                                  1e-6f, (float)(1.0 / sqrt((double)D)), c->eps);
                        loop_prep_ok = ok;
                    } else {
                        loop_prep_ok = 0;
                        ok = cc_copy(ch->xprev, 0, ch->x, 0, (size_t)n * D) && cc_copy(ch->x, 0, ch->xpre, 0, (size_t)n * D);
                        if (ok && nprev > 0) {
                            CcRegion *rg = ink2cc_rg(ch, (size_t)n);
                            if (!rg) { ok = 0; break; }
                            for (int s = 0; s < n; s++)
                                rg[s] = (CcRegion){(size_t)s * ch->maxb * D, ((size_t)s * ch->maxb + preB + 1) * D, (size_t)nprev * D};
                            ok = cc_copy_regions(ch->pblk, ch->blk, rg, n);
                        }
                    }
                    B = preB;
                }
            }
            int mixp = 0;          /* the messages' mix, launched with the attention's input mix */
            CcInk2MixMulti mm_msg;
            if (ok && msg && !loop_prep_ok) {   /* the messages: the mixes of the last pass's blocks and output, q k v mlp */
                if (fus && nprev <= 9) {
                    CcInk2MixMulti mm = {n, D, nprev, 4, 0, D, 0, ch->maxb * D,
                                         (int)(ch->o_lq + (size_t)(i - ls) * 4 * D), D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                    if (n == 1 && D == 2304 && nprev >= 1 && nprev <= 4 && ink2cc_mix_pair_wanted() && cc_ink2_l6_ready()) {
                        mm_msg = mm; mixp = 1;
                    } else
                    ok = cc_ink2_mix_multi(ch->xprev, ch->pblk, ch->prm, ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], &mm);
                } else {
                    for (int g = 0; g < 4 && ok; g++)
                        ok = ink2cc_mix_of(ch, ch->pblk, ch->xprev, nprev, ch->o_lq + ((size_t)(i - ls) * 4 + g) * D, ch->msg[g], n, D);
                }
            }
            /* the attention's input: the mix of the block states so far and the stream (layer 0: the stream) */
            CcBuf *iq = ch->x, *ik = ch->x, *iv = ch->x;
            int attn_normed = 0, attn_q8_ok = 0, sw_pre_f16 = 0;
            const int sep = !local || msg;
            const int sw_pre_mode = 1;   /* FP16 rows */
            const int can_sw_f16 = lazy && !dec_row && fus && n > 8 && D == 2304 && !ink2_gq_exact() &&
                                   ink2_prefill_f16_oproj_on() && ink2_prefill_conv_kv_on() &&
                                   (cc_ink2_l4_caps() & CC_INK2_L4_PF_CONV_KV) && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ) &&
                                   (ch->vs_off + (size_t)n * (size_t)(L_KV(c, i) * L_HD(c, i))) * 4 <= cc_bytes(ch->ctx) &&
                                   cc_bytes(ch->a) >= (size_t)n * (size_t)D * 4 &&
                                   (!sep || cc_bytes(ch->kvs) >= (size_t)n * (size_t)D * 2) &&
                                   cc_ink2_qkrvag_f16x_ok(ch->t_q[i], ch->t_k[i], ch->t_v[i], ch->t_r[i], ch->t_ag[i], n);
            if (ok && msg && loop_prep_ok && x2->aq && B >= 1 && B <= 4) {
                const int r_h_off = 12 * nl_loop * n;
                if (local) {
                    CcInk2Mix mp = {n, D, B, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                    1e-6f, (float)(1.0 / sqrt((double)D))};
                    ok = cc_ink2_mix_rms(ch->x, ch->blk, ch->prm, ch->a, ch->hn2, r_h_off, &mp, c->eps) &&
                         (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                   ch->a, NULL, NULL, ch->pblk, ch->hn2, r_h_off,
                                                   ch->lf, ch->hq, ch->hk, ch->hv, n) == 1);
                } else {
                    CcInk2MixMulti mm = {n, D, B, 3, 0, D, 0, ch->maxb * D,
                                         (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                    ok = cc_ink2_mix_multi_rms(ch->x, ch->blk, ch->prm, ch->hq, ch->hk, ch->hv, ch->hn2, r_h_off, &mm, c->eps) &&
                         (cc_ink2_loopgate_prep_pf(&ch->t_lg[(size_t)i * 12], 3, nl_loop, i - ls, 0,
                                                   ch->hq, ch->hk, ch->hv, ch->pblk, ch->hn2, r_h_off,
                                                   ch->lf, ch->hq, ch->hk, ch->hv, n) == 1);
                }
                iq = ch->hq; ik = ch->hk; iv = ch->hv;
            } else {
                if (ok && x2->aq) {
                    if (!msg && !local && fus && B >= 1 && B <= 4 && D == 2304) {
                        CcInk2MixMulti mm = {n, D, B, 3, 0, D, 0, ch->maxb * D,
                                             (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                        if (dec_row) {
                            ok = cc_ink2_mix_multi_norm_q8(ch->x, ch->blk, ch->prm, ch->nq, ch->nk, ch->nv, ch->nq_q8, &mm,
                                                           (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                            attn_q8_ok = 1;
                        } else if (can_sw_f16) {
                            ok = cc_ink2_mix_multi_norm_f16(ch->x, ch->blk, ch->prm, ch->nq, ch->nk, ch->nv,
                                                            ch->a, 0, ch->a, (size_t)n * D, ch->kvs, 0, sw_pre_mode, &mm,
                                                            (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                            sw_pre_f16 = ok ? sw_pre_mode : 0;
                        } else {
                            ok = cc_ink2_mix_multi_norm(ch->x, ch->blk, ch->prm, ch->nq, ch->nk, ch->nv, &mm,
                                                        (int)ch->o_n1[i], (int)ch->o_n2[i], (int)ch->o_n3[i], c->eps);
                        }
                        attn_normed = 1;
                    } else if (!msg && local && fus && B >= 1 && B <= 4 && D == 2304) {
                        CcInk2Mix mp = {n, D, B, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], 0, D,
                                        1e-6f, (float)(1.0 / sqrt((double)D))};
                        if (dec_row) {
                            ok = cc_ink2_mix_norm_q8(ch->x, ch->blk, ch->prm, ch->nq, ch->nq_q8, &mp, (int)ch->o_n1[i], c->eps, 1.f);
                            attn_q8_ok = 1;
                        } else if (can_sw_f16) {
                            ok = cc_ink2_mix_norm_f16(ch->x, ch->blk, ch->prm, ch->nq, ch->a, 0, sw_pre_mode,
                                                      &mp, (int)ch->o_n1[i], c->eps, 1.f);
                            sw_pre_f16 = ok ? sw_pre_mode : 0;
                        } else {
                            ok = cc_ink2_mix_norm(ch->x, ch->blk, ch->prm, ch->nq, &mp, (int)ch->o_n1[i], c->eps, 1.f);
                        }
                        attn_normed = 1;
                    } else if (!local && fus && B <= 9) {
                        CcInk2MixMulti mm = {n, D, B, 3, 0, D, 0, ch->maxb * D,
                                             (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                        int rp = -1;
                        if (mixp) {   /* the messages' mix with the attention's input mix */
                            CcBuf *ya[4] = {ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3]}, *yb[4] = {ch->hq, ch->hk, ch->hv, NULL};
                            rp = cc_ink2_ops()->ink2_mix_pair(ch->xprev, ch->pblk, ya, &mm_msg, ch->x, ch->blk, yb, &mm, ch->prm);
                            if (rp >= 0) mixp = 0;
                        }
                        if (rp >= 0) ok = rp;
                        else ok = (!mixp || cc_ink2_mix_multi(ch->xprev, ch->pblk, ch->prm, ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], &mm_msg)) &&
                                  cc_ink2_mix_multi(ch->x, ch->blk, ch->prm, ch->hq, ch->hk, ch->hv, NULL, &mm);
                        mixp = 0;
                        iq = ch->hq; ik = ch->hk; iv = ch->hv;
                    } else {
                        int rp = -1;
                        if (mixp && local && B >= 1 && B <= 4) {   /* ink2cc_mix's one query */
                            CcInk2MixMulti mb = {n, D, B, 1, 0, D, 0, ch->maxb * D, (int)ch->o_aq[i], D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                            CcBuf *ya[4] = {ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3]}, *yb[4] = {ch->hq, NULL, NULL, NULL};
                            rp = cc_ink2_ops()->ink2_mix_pair(ch->xprev, ch->pblk, ya, &mm_msg, ch->x, ch->blk, yb, &mb, ch->prm);
                            if (rp >= 0) mixp = 0;
                        }
                        if (mixp) {
                            ok = cc_ink2_mix_multi(ch->xprev, ch->pblk, ch->prm, ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], &mm_msg);
                            mixp = 0;
                        }
                        if (rp >= 0) ok = rp;
                        else ok = ok && ink2cc_mix(ch, ch->x, B, ch->o_aq[i], ch->hq, n, D);
                        if (ok && !local) ok = ink2cc_mix(ch, ch->x, B, ch->o_aq[i] + D, ch->hk, n, D) &&
                                               ink2cc_mix(ch, ch->x, B, ch->o_aq[i] + 2 * (size_t)D, ch->hv, n, D);
                        iq = ch->hq; ik = local ? ch->hq : ch->hk; iv = local ? ch->hq : ch->hv;
                    }
                }
                if (ok && mixp) {   /* the messages' mix not launched with the attention's */
                    ok = cc_ink2_mix_multi(ch->xprev, ch->pblk, ch->prm, ch->msg[0], ch->msg[1], ch->msg[2], ch->msg[3], &mm_msg);
                    mixp = 0;
                }
                if (ok && msg) {   /* each input gated with its message (a sliding layer's one mix three ways), q last: in place */
                    const int r3 = ink2cc_loop_gate3(ch, m, i, ik, iv, iq, n, dec_row);   /* the three gates in two launches, or -1 */
                    if (r3 == 0) ok = 0;
                    else if (r3 < 0)
                        ok = ink2cc_single_loop_gate(ch, m, i, 1, ik, ch->hk, n, dec_row) && ink2cc_single_loop_gate(ch, m, i, 2, iv, ch->hv, n, dec_row) &&
                             ink2cc_single_loop_gate(ch, m, i, 0, iq, ch->hq, n, dec_row);
                    iq = ch->hq; ik = ch->hk; iv = ch->hv;
                }
            }
            int sw_skip_y = 0;
            CcBuf *sw_rbuf = NULL;
            int sw_roff = 0;
            if (ok && !attn_normed) {
                CcBuf *rb_sw = (lp && loop_prep_ok) ? ch->hn2 : ch->res;
                const int ro_sw = (lp && loop_prep_ok) ? (12 * nl_loop * n) : 0;
                const int n_rn = sep ? 3 : 1;
                const int can_sw_skip_y = can_sw_f16 && ink2_prefill_norm_fuse_on() && rb_sw &&
                                          (i == 0 || (msg && loop_prep_ok)) &&
                                          (size_t)(ro_sw + n_rn * n) * sizeof(float) <= cc_bytes(rb_sw) &&
                                          (cc_ink2_f32_gemm_norm_pf(ch->t_sink[i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, n) == 1) &&
                                          (local || (cc_bytes(ch->lg) >= (size_t)n * L_KV(c, i) * c->conv_k * sizeof(float) &&
                                                     cc_ink2_f32_gemm_norm_pf(ch->t_wp[0][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, n) == 1 &&
                                                     cc_ink2_f32_gemm_norm_pf(ch->t_wp[1][i], NULL, 0, NULL, 0, NULL, 0, NULL, 0, n) == 1));
                if (sep && fus && D == 2304) {
                    CcInk2NormMulti nm = {n, D, 3, 0, 0, 0,
                                          {(int)ch->o_n1[i], (int)(local ? ch->o_n1[i] : ch->o_n2[i]),
                                           (int)(local ? ch->o_n1[i] : ch->o_n3[i])}, c->eps, 1.f};
                    if (dec_row) {
                        ok = cc_ink2_norm_multi_q8(iq, ik, iv, ch->prm, ch->nq, ch->nk, ch->nv, ch->nq_q8, &nm);
                        attn_q8_ok = 1;
                    } else if (can_sw_skip_y) {
                        ok = cc_ink2_norm_multi_r(iq, ik, iv, ch->prm, NULL, NULL, NULL,
                                                  ch->a, 0, ch->a, (size_t)n * D, ch->kvs, 0, sw_pre_mode,
                                                  rb_sw, ro_sw, &nm);
                        sw_pre_f16 = ok ? sw_pre_mode : 0;
                        sw_skip_y = ok;
                        sw_rbuf = rb_sw;
                        sw_roff = ro_sw;
                    } else if (can_sw_f16) {
                        ok = cc_ink2_norm_multi_f16(iq, ik, iv, ch->prm,
                                                    ch->nq, !local ? ch->nk : NULL, !local ? ch->nv : NULL,
                                                    ch->a, 0, ch->a, (size_t)n * D, ch->kvs, 0, sw_pre_mode, &nm);
                        sw_pre_f16 = ok ? sw_pre_mode : 0;
                    } else {
                        ok = cc_ink2_norm_multi(iq, ik, iv, ch->prm, ch->nq, ch->nk, ch->nv, &nm);
                    }
                } else if (can_sw_skip_y && !sep) {
                    CcInk2NormMulti nm1 = {n, D, 1, 0, 0, 0, {(int)ch->o_n1[i], 0, 0}, c->eps, 1.f};
                    ok = cc_ink2_norm_multi_r(iq, NULL, NULL, ch->prm, NULL, NULL, NULL,
                                              ch->a, 0, NULL, 0, NULL, 0, sw_pre_mode,
                                              rb_sw, ro_sw, &nm1);
                    sw_pre_f16 = ok ? sw_pre_mode : 0;
                    sw_skip_y = ok;
                    sw_rbuf = rb_sw;
                    sw_roff = ro_sw;
                } else if (can_sw_f16 && !sep) {
                    ok = ink2cc_norm_f16(iq, ch->prm, ch->o_n1[i], ch->nq, ch->a, 0, sw_pre_mode, n, D, c->eps);
                    sw_pre_f16 = ok ? sw_pre_mode : 0;
                } else {
                    ok = ink2cc_norm_q8(iq, ch->prm, ch->o_n1[i], ch->nq, dec_row && !sep ? ch->nq_q8 : NULL, n, D, c->eps);
                    if (dec_row && !sep) attn_q8_ok = 1;
                    if (sep) ok = ok && ink2cc_single_norm(ik, ch->prm, local ? ch->o_n1[i] : ch->o_n2[i], ch->nk, n, D, c->eps) &&
                                      ink2cc_single_norm(iv, ch->prm, local ? ch->o_n1[i] : ch->o_n3[i], ch->nv, n, D, c->eps);
                }
            }
            if (ch->kvs_pend) ok = ok && ink2cc_kvs_flush(ch);   /* none from before this layer */
            ch->kvs_defer = ok && fus && n == 1 && ink2cc_sconv_kvs_wanted() && cc_ink2_l6_ready();
            {   /* the step's K/V rows: skipped when lazy (device kc/vc authoritative; synced on demand) */
                const size_t reg = (size_t)2 * CC_MOE_FRAME_ROWS * ch->kvo_max;
                CcBuf *aq8 = attn_q8_ok ? ch->nq_q8 : NULL;
                if (lazy && sw_skip_y) {
                    const int disc_u = (iq == ch->hq) ? 1 : 0;
                    ok = ok && ink2cc_attention_norm_ex_(ch, m, i, v, sep, n, pb,
                                                         NULL, iq, ik, iv, sw_rbuf, sw_roff, disc_u,
                                                         0, R, 2 * R, NULL, 0, NULL, 0, 0, sw_pre_f16);
                } else {
                    ok = ok && (lazy ? (sw_pre_f16 ? ink2cc_attention_pf(ch, m, i, v, sep, n, pb, sw_pre_f16)
                                                   : ink2cc_attention(ch, m, i, v, sep, n, pb, aq8, dec_row, NULL, 0, 0))
                                     : dl ? ink2cc_attention(ch, m, i, v, sep, n, pb, aq8, dec_row, ch->kvl, (size_t)v * reg, reg / 2)
                                          : ink2cc_attention(ch, m, i, v, sep, n, pb, aq8, dec_row, ch->kvd, 0, (size_t)R * ch->kvo_max));
                }
            }
            /* a block boundary keeps this layer's input stream as a block state and starts the
             * stream over from the attention's output; elsewhere the output adds to it */
            const int moe_inplace = fus && n > CC_MOE_FRAME_ROWS && !ink2_gq_exact() &&
                                ink2_prefill_visit_major_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_VISIT_MAJOR);
            res_cur = moe_inplace ? ch->x : ch->res;
            ch->kvs_defer = 0;
            if (ok && fus) {
                if (i % blkn == 0) {
                    ok = ink2cc_sconv_after_attn(ch, ch->a, res_cur, ch->x, ch->blk, (size_t)B * D, ch->maxb * D, 2, n, D, i, v, c);
                    B++;
                } else {
                    ok = ink2cc_sconv_after_attn(ch, ch->a, res_cur, ch->x, NULL, 0, 0, 1, n, D, i, v, c);
                }
                if (ok) ok = ink2cc_kvs_flush(ch);   /* none left pending */
                if (ok && moe_inplace && ink2_prefill_moe_tiles_on())
                    (void)cc_ink2_discard_l2(ch->a, 0, (size_t)n * (size_t)D * sizeof(float));
            } else if (ok) {
                ok = ink2cc_single_sconv(ch, ch->a, 0, n, D, 2, i, v, c);
                if (ok && i % blkn == 0) {
                    CcRegion *rg = ink2cc_rg(ch, (size_t)n);
                    if (!rg) { ok = 0; break; }
                    for (int s = 0; s < n; s++) rg[s] = (CcRegion){((size_t)s * ch->maxb + B) * D, (size_t)s * D, (size_t)D};
                    ok = cc_copy_regions(ch->blk, ch->x, rg, n) && cc_copy(ch->res, 0, ch->a, 0, (size_t)n * D);
                    B++;
                } else if (ok) {
                    CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                    ok = cc_ew(ch->res, ch->x, ch->a, NULL, NULL, &add);
                }
            }
            /* the MLP's input mix (a later pass: gated with its message), its norm, the router */
            int mlp_q8_ok = 0;
            const int pf_rt = (fus && n > 8 && (n <= 384 || bf16_pf) && (cc_ink2_l4_caps() & CC_INK2_L4_PF_PROJ));
            if (ok && !msg && fus && B >= 1 && B <= 4 && D == 2304) {
                CcInk2Mix mp = {n, D, B, 0, D, 0, ch->maxb * D, (int)ch->o_mq[i], 0, D,
                                1e-6f, (float)(1.0 / sqrt((double)D))};
                if (dec_row) {
                    ok = cc_ink2_mix_norm_q8(res_cur, ch->blk, ch->prm, ch->nq, ch->nq_q8, &mp, (int)ch->o_post[i], c->eps, 1.f);
                    mlp_q8_ok = 1;
                } else {
                    ok = cc_ink2_mix_norm(res_cur, ch->blk, ch->prm, ch->nq, &mp, (int)ch->o_post[i], c->eps, 1.f);
                }
            } else if (ok && msg && loop_prep_ok && B >= 1 && B <= 4) {
                const int r_h_off = 12 * nl_loop * n;
                CcInk2Mix mp = {n, D, B, 0, D, 0, ch->maxb * D, (int)ch->o_mq[i], 0, D,
                                1e-6f, (float)(1.0 / sqrt((double)D))};
                ok = cc_ink2_mix_rms(res_cur, ch->blk, ch->prm, ch->hq, ch->hn2, r_h_off, &mp, c->eps) &&
                     (cc_ink2_loopgate_prep_pf(&ch->t_lg[((size_t)i * 4 + 3) * 3], 1, nl_loop, i - ls, 3,
                                               ch->hq, NULL, NULL, ch->pblk, ch->hn2, r_h_off,
                                               ch->lz, ch->hq, NULL, NULL, n) == 1) &&
                     ink2cc_norm_q8(ch->hq, ch->prm, ch->o_post[i], ch->nq, NULL, n, D, c->eps);
            } else {
                ok = ok && ink2cc_mix(ch, res_cur, B, ch->o_mq[i], ch->hq, n, D) &&
                     (!msg || ink2cc_single_loop_gate(ch, m, i, 3, ch->hq, ch->hq, n, dec_row)) &&
                     ink2cc_norm_q8(ch->hq, ch->prm, ch->o_post[i], ch->nq, dec_row ? ch->nq_q8 : NULL, n, D, c->eps);
                if (dec_row) mlp_q8_ok = 1;
            }
            if (ok) {
                int rr = pf_rt ? cc_ink2_f32_gemm_pf(ch->t_router[i], ch->nq, 0, ch->lg, 0, n) : -1;
                if (rr == 0) ok = 0;
                else if (rr < 0) ok = cc_matmul(ch->t_router[i], ch->nq, 0, ch->lg, 0, n);
            }
            if (dl) {   /* Inkling-2's routing and SiTU-GLU experts here (moe_ex's), and on */
                const int ko_id = v * n * K;
                const int ko_w  = v * CC_MOE_FRAME_ROWS * K;
                CcRoute rp = {n, E, K, 1, 0, E, (int)ch->o_rb[i], 1, ko_id, K, ko_w, K, 1, 1, 1, 1.f, c->route_scale * l->rgs, 0.f};
                CcMoe mp = {0};
                mp.S = n; mp.K = K; mp.D = D; mp.I = c->moe_inter; mp.fmt = ch->dm_fmt[i]; mp.gs = ch->dm_gs[i]; mp.act = 1; mp.parts = 3;
                mp.t_off = i * E; mp.x_row = D; mp.i_off = ko_id; mp.i_row = K; mp.w_off = ko_w; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
                mp.E = E; mp.fmt_d = ch->dm_fmtd[i];
                mp.esc_off = m->L[i].xgsc ? (int)ch->dm_esc_off : 0; mp.act_a = c->gate_cap; mp.act_b = c->up_cap;
                ok = ok && ((fus && E == 128 && K <= CC_ROUTE_KMAX)
                                ? cc_ink2_route_128(ch->lg, ch->prm, ch->dm_ids_dev, ch->dm_w, &rp)
                                : cc_route(ch->lg, ch->prm, ch->dm_ids_dev, ch->dm_w, &rp));
                const int join_s1 = mlp_q8_ok && n == 1 && D == 2304 && mp.I == 1152 && K == 8 &&
                                    c->conv_k >= 1 && c->conv_k <= 9 && (cc_ink2_l4_caps() & CC_INK2_L4_S1_FUSIONS);
                int joined = 0;
                if (ok) {
                    mp.parts = join_s1 ? 1 : 3;
                    int rm = mlp_q8_ok ? cc_ink2_moe_s1_preq(ch->dm_tab, ch->nq_q8, ch->dm_ids_dev, ch->dm_w, ch->dm_hid, ch->dm_y, &mp) : -1;
                    if (rm == 0) ok = 0;
                    else if (rm < 0) {
                        mp.parts = 3;
                        ok = cc_moe(ch->dm_tab, ch->nq, ch->dm_ids_dev, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
                    } else if (join_s1) {
                        CcSconvFused sf = {1, D, c->conv_k, 0, D, (int)ch->o_cw[3][i], (int)ch->o_csd[3 * ch->NS + v],
                                           0, D, 0, D, 0, 0, 1, (float)sqrt((double)(c->conv_k + 1))};
                        ok = cc_ink2_moe_sum_join_s1(ch->dm_tab, ch->dm_ids_dev, ch->dm_w, ch->dm_hid, ch->prm,
                                                    ch->rings, ch->res, ch->x, &mp, &sf);
                        joined = ok;
                    }
                }
                if (ok) { dq[2 * ndq] = i; dq[2 * ndq + 1] = v; ndq++; }
                pending = !joined; pi = i; pv = v; prev_dev = 1;
                continue;
            }
            /* A mixed frame reads and updates the tier before the final submit. */
            if (ch->dm_pending) ink2cc_flush_books(m);
            const int pfl = pf_moe && ch->dm_on[i] && ch->dm_fmt[i] >= 100 && ch->dm_fmtd[i] >= 100;
            if (pfl) {
                const int moe_rows = ch->moe_rows && !ink2_gq_exact() && (cc_ink2_l4_caps() & CC_INK2_L4_MOE_ROWS) != 0;
                const int dev_rt_ok = (moe_rows && !(g_topp > 0.f && g_topp < 1.f) && E == 128 && K == 8 &&
                                       ink2_prefill_dev_route_on() && (cc_ink2_l4_caps() & CC_INK2_L4_PF_DEV_ROUTE) &&
                                       (ch->dm_fmt[i] == 140 || ch->dm_fmt[i] == 108) &&
                                       (ch->dm_fmtd[i] == 140 || ch->dm_fmtd[i] == 108));
                if (dev_rt_ok) {
                    CcInk2PfRouteDev rd;
                    memset(&rd, 0, sizeof rd);
                    rd.S = n; rd.E = E; rd.K = K;
                    rd.rb_off = ch->o_rb[i];
                    rd.rscale = c->route_scale * l->rgs;
                    ok = ok && cc_ink2_pf_route_dev(ch->lg, ch->prm, ch->pf_cntd, &rd);
                } else {
                    ok = ok && cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E);
                }
                if (ok && ndq) ok = cc_copy(ch->dm_ids, 0, ch->dm_ids_dev, 0, (size_t)ch->NS * (size_t)n * (size_t)K);
                double t0 = now_s();
                ok = ok && cc_submit(1);
                m->t_attn += now_s() - t0;
                if (!ok) break;
                for (int k = 0; k < ndq; k++) ink2cc_single_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb, lazy);
                ndq = 0;
                if (!lazy) ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvd), (size_t)ch->rows * ch->kvo_max);
                double t1 = now_s();
                if (dev_rt_ok) ok = cc_begin() && ink2cc_pf_moe_dev_step(ch, m, l, i, n, (const int *)cc_ptr(ch->pf_cntd), ch->mo);
                else            ok = cc_begin() && ink2cc_pf_moe_step(ch, m, l, i, n, (const float *)cc_ptr(ch->lgd));
                ch->host_ms += (now_s() - t1) * 1e3;
                if (!ok) break;
                pending = 1; pi = i; pv = v; prev_dev = 2;
                continue;
            }
            ok = ok && cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->h2d, 0, ch->nq, 0, (size_t)n * D);
            if (ok && ndq) ok = cc_copy(ch->dm_ids, 0, ch->dm_ids_dev, 0, (size_t)ch->NS * (size_t)n * (size_t)K);
            double t0 = now_s();
            ok = ok && cc_submit(0);
            if (ok) cut_stream_prefetch(i, n);
            ok = ok && cc_finish();
            m->t_attn += now_s() - t0;
            if (!ok) break;
            for (int k = 0; k < ndq; k++) ink2cc_single_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb, lazy);
            ndq = 0;
            if (!lazy) ink2cc_kv_down(ch, m, v, n, pb, (const float *)cc_ptr(ch->kvd), (size_t)ch->rows * ch->kvo_max);
            if (ch->dm_state == 1 && ch->dm_on && ch->dm_on[i] && !ink2cc_sync_expert_layout(ch, m, 0)) { ok = 0; break; }
            double t1 = now_s();
            moe_ex(m, l, i, (float *)cc_ptr(ch->h2d), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), NULL);
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * D * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            /* the host's step ran the tier: where its residents moved, the layers after this one take
             * the host's step too for the rest of this frame (the table is read again before the next) */
            if (dmoe && ch->dm_epoch != cut_epoch()) dmoe = 0;
            if (pf_moe && ch->dm_epoch != cut_epoch()) pf_moe = 0;
            ok = cc_begin();
            pending = 1; pi = i; pv = v; prev_dev = 0;
        }
        if (ok && pending) ok = ink2cc_join_ex(ch, m, pi, pv, n, prev_dev == 2 ? ch->mo : prev_dev ? ch->dm_y : ch->routed, res_cur);
        if (ok) ok = ink2cc_rings_normalize(ch, c);
        /* the output's mix of the block states and the last stream: the rows the final norm reads */
        int final_normed = 0, lm_q8_ok = 0;
        const int lm_dec_row = ink2cc_fusions_wanted() && !ink2_gq_exact() && D == 2304 && (cc_ink2_l4_caps() & CC_INK2_L4_DEC_ROW);
        if (ok && (want_x || last)) {
            if (!want_x && last && ink2cc_fusions_wanted() && B >= 1 && B <= 4 && D == 2304) {
                CcInk2Mix mp = {1, D, B, (n - 1) * D, D, (n - 1) * ch->maxb * D, ch->maxb * D,
                                (int)ch->o_outq, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
                if (lm_dec_row) {
                    ok = cc_ink2_mix_norm_q8(ch->x, ch->blk, ch->prm, ch->fin, ch->nq_q8, &mp, (int)ch->o_final, c->eps, c->mup);
                    lm_q8_ok = 1;
                } else {
                    ok = cc_ink2_mix_norm(ch->x, ch->blk, ch->prm, ch->fin, &mp, (int)ch->o_final, c->eps, c->mup);
                }
                final_normed = 1;
            } else {
                ok = ink2cc_mix(ch, ch->x, B, ch->o_outq, ch->hq, n, D);
                if (ok && want_x) ok = cc_copy(ch->xd, 0, ch->hq, 0, (size_t)n * D);
            }
        }
        if (ok && !lazy && ch->csd_n) ok = cc_copy(ch->csd, 0, ch->rings, 0, ch->csd_n);   /* the convolution states, for the host */
        if (ok && last) {
            if (final_normed) {
                int rlm = lm_q8_ok ? cc_ink2_q8_s1_preq(ch->t_lm, ch->nq_q8, ch->outd) : -1;
                if (rlm == 0) ok = 0;
                else if (rlm < 0) ok = cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
            } else if (ink2cc_fusions_wanted() && D == 2304) {
                CcInk2NormMulti nm = {1, D, 1, 0, (n - 1) * D, 0, {(int)ch->o_final, 0, 0}, c->eps, c->mup};
                if (lm_dec_row) {
                    ok = cc_ink2_norm_multi_q8(ch->hq, NULL, NULL, ch->prm, ch->fin, NULL, NULL, ch->nq_q8, &nm);
                    if (ok) {
                        int rlm = cc_ink2_q8_s1_preq(ch->t_lm, ch->nq_q8, ch->outd);
                        if (rlm == 0) ok = 0;
                        else if (rlm < 0) ok = cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
                    }
                } else {
                    ok = cc_ink2_norm_multi(ch->hq, NULL, NULL, ch->prm, ch->fin, NULL, NULL, &nm) &&
                         cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
                }
            } else {
                CcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, D, c->mup};
                CcNorm fp = {1, D, 1, (n - 1) * D, D, D, 0, D, D, (int)ch->o_final, 0, 0, c->eps, 1.f};
                ok = cc_norm(ch->hq, ch->prm, ch->fin, &fp) && cc_sconv(ch->fin, NULL, NULL, &dv) &&
                     cc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, 1);
            }
        }
        if (recording) {
            ch->graph = ch->graph_ops->ink2_graph_end(ok && ndq == steps);
            recording = 0;
            if (!ch->graph) {
                if (cc_lost()) goto lost;
                /* None of the captured commands executed. Record this token once, eagerly. */
                ch->graph_declines++;
                ch->graph_ops = NULL;
                ch->kvs_pend = ch->kvs_defer = 0;   /* discard any scatter recorded but never run */
                ok = 1;
                goto record_layers;
            }
            ch->graph_captures++;
            ok = ch->graph_ops->ink2_graph_launch(ch->graph);
        }
decode_queued:
        /* This frame's kernels are already queued. Count the previous frame before its
         * mapped host IDs can be overwritten, while the GPU executes this one. */
        if (ch->dm_pending) ink2cc_flush_books(m);
        if (ok && ndq) ok = cc_copy(ch->dm_ids, 0, ch->dm_ids_dev, 0, (size_t)ch->NS * (size_t)n * (size_t)K);
        double t0 = now_s();
        ok = ok && cc_submit(1);
        m->t_attn += now_s() - t0;
        if (!ok) goto lost;
        if (defer && ndq == steps) {
            memcpy(dq + (size_t)2 * ch->NS, dq, (size_t)2 * ndq * sizeof(*dq));
            ch->dm_pending = ndq;
        } else {
            for (int k = 0; k < ndq; k++) ink2cc_single_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb, lazy);
        }
        ndq = 0;
        if (lazy) {
            ch->cs_where = INK2CC_DEV; ch->host_zero = 0;
            for (int v = 0; v < ch->NS; v++) {
                if (ch->dev_lo[v] >= ch->dev_hi[v]) { ch->dev_lo[v] = pb; ch->dev_hi[v] = pb + n; }
                else {
                    if (pb < ch->dev_lo[v]) ch->dev_lo[v] = pb;
                    if (pb + n > ch->dev_hi[v]) ch->dev_hi[v] = pb + n;
                }
            }
        } else {
            const float *csd = (const float *)cc_ptr(ch->csd);
            for (int i = 0; i < ch->NS; i++) for (int b = 0; b < 4; b++)
                memcpy(m->cs[b][i], csd + ch->o_csd[(size_t)b * ch->NS + i], (size_t)ink_cs_cells(c, b, i) * sizeof(float));
            ch->cs_where = INK2CC_BOTH; ch->host_zero = 0;
        }
        if (want_x) memcpy(xfin + (size_t)c0 * D, cc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        if (last) {
            memcpy(logit, cc_ptr(ch->outd), (size_t)c->unpad_vocab * sizeof(float));
            ink2_head_post(c, logit, c->unpad_vocab);
        }
    }
    if (want_x) { memcpy(xh, xfin, (size_t)S * D * sizeof(float)); free(xfin); }
    ch->forwards++;
    return 1;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    if (!cc_lost()) cc_finish();
    free(xfin);
    ink2cc_recover(m, pos_base);
    return 0;
}
