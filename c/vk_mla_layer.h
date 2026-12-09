/* vk_mla_layer.h -- multi-head latent attention's layer ops (vkc_mla_scratch, vkc_mla_qkv, vkc_mla_attn,
 * vkc_mla_attn_rows, vkc_mla) from the chain's primitives (vkc_matmul, vkc_norm, vkc_mla_rope, vkc_mla_hgemv,
 * vkc_mla_core_h, the copies): one source for the Vulkan chain (vk_chain.c) and the chain on Metal (vk_metal.c),
 * each including it once with VKC_MLA_OK() its own readiness. */
#ifndef VKC_MLA_TENSOR_INFO   /* a tensor's shape, of the device the layer runs on (vk_chain.c's: either device's) */
#error "define VKC_MLA_TENSOR_INFO(t, ti) before vk_mla_layer.h"
#endif
#ifndef VKC_MLA_OK
#error "define VKC_MLA_OK() before vk_mla_layer.h"
#endif
int vkc_mla_scratch(VkcMlaScratch *s, const VkcMla *m, int rows) {
    if (s->rows >= rows && s->q) return 1;
    size_t r = (size_t)rows, H = (size_t)m->H;
    int ok = vkc_reserve(&s->qa, (m->q_lora > 0 ? r * m->q_lora : 1) * 4, VKC_DEV) &&
             vkc_reserve(&s->q, r * H * (m->Q + m->R) * 4, VKC_DEV) &&
             vkc_reserve(&s->kv, r * (m->K + m->R) * 4, VKC_DEV) &&
             vkc_reserve(&s->qabs, r * H * m->K * 4, VKC_DEV) &&
             vkc_reserve(&s->clat, r * H * m->K * 4, VKC_DEV) &&
             vkc_reserve(&s->ctx, r * H * m->V * 4, VKC_DEV);
    s->rows = ok ? rows : 0;
    return ok;
}
void vkc_mla_scratch_free(VkcMlaScratch *s) {
    vkc_free(s->qa); vkc_free(s->q); vkc_free(s->kv); vkc_free(s->qabs); vkc_free(s->clat); vkc_free(s->ctx);
    memset(s, 0, sizeof *s);
}
/* the tensor is there and has the shape [O x I] */
static int mla_shape(ColiVkTensor *t, int O, int I) {
    ColiVkTensorInfo ti;
    return t && VKC_MLA_TENSOR_INFO(t, &ti) && ti.I == I && ti.O == O;
}
int vkc_mla_qkv(const VkcMla *m, VkcMlaScratch *s, VkcBuf *x, size_t x_off, int S, int pos_base,
                VkcBuf *cs, VkcMlaCache *c, VkcBuf *down, size_t down_off) {
    int H = m->H, QR = m->Q + m->R, KR = m->K + m->R;
    if (!VKC_MLA_OK() || S < 1 || S > s->rows || pos_base < 0 || (int64_t)pos_base + S > c->cap || m->R < 0 ||
        (m->R & 1) || m->R > 128 || m->K < 1 || m->K > 1024 || (m->R > 0 && (!cs || !c->rope)) ||
        !mla_shape(m->q_b, H * QR, m->q_lora > 0 ? m->q_lora : m->D) || !mla_shape(m->kv_a, KR, m->D) ||
        (m->q_lora > 0 && !mla_shape(m->q_a, m->q_lora, m->D))) return 0;
    int ok;
    if (m->q_lora > 0) {
        VkcNorm qn = {S, m->q_lora, 1, 0, m->q_lora, m->q_lora, 0, m->q_lora, m->q_lora, (int)m->q_norm, 0, 0, m->eps, 1.f};
        ok = vkc_matmul(m->q_a, x, x_off, s->qa, 0, S) && vkc_norm(s->qa, m->prm, s->qa, &qn) &&
             vkc_matmul(m->q_b, s->qa, 0, s->q, 0, S);
    } else ok = vkc_matmul(m->q_b, x, x_off, s->q, 0, S);
    ok = ok && vkc_matmul(m->kv_a, x, x_off, s->kv, 0, S);
    if (c->h) {   /* float16 caches: the rows normalized and rotated in s->kv, then rounded into the cache */
        if ((m->K | m->R) & 1) return 0;
        VkcNorm ln = {S, m->K, 1, 0, KR, KR, 0, KR, KR, (int)m->kv_norm, 0, 0, m->eps, 1.f};
        ok = ok && vkc_norm(s->kv, m->prm, s->kv, &ln);
        if (ok && m->R > 0) {
            VkcMlaRow rq = {S * H, H, m->R, m->R, m->rope_style, m->Q, H * QR, QR, m->Q, H * QR, QR, 0, m->R, 0, 0, 0, 0.f};
            VkcMlaRow rk = {S, 1, m->R, m->R, m->rope_style, m->K, KR, 0, m->K, KR, 0, 0, m->R, 0, 0, 0, 0.f};
            ok = vkc_mla_rope(s->q, cs, s->q, &rq) && vkc_mla_rope(s->kv, cs, s->kv, &rk);
        }
        if (ok && m->kv16) {   /* the host's float16 rows (colibri's KV16): s->kv rounded first, so down gets them */
            VkcEw rk = {VKC_EW_F16, S * KR, KR, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
            ok = vkc_ew(s->kv, s->kv, NULL, NULL, NULL, &rk);
        }
        VkcRegion *rl = ok ? malloc((size_t)S * 2 * sizeof *rl) : NULL;
        if (ok && !rl) ok = 0;
        for (int r = 0; ok && r < S; r++) {
            rl[r] = (VkcRegion){(size_t)(pos_base + r) * m->K, (size_t)r * KR, (size_t)m->K};
            rl[S + r] = (VkcRegion){(size_t)(pos_base + r) * m->R, (size_t)r * KR + m->K, (size_t)m->R};
        }
        ok = ok && vkc_copy_regions_h(c->lat, s->kv, rl, S) && (m->R == 0 || vkc_copy_regions_h(c->rope, s->kv, rl + S, S));
        if (ok && down) {   /* the host's rows: the float32 ones, K then R a row as the float32 path copies them */
            for (int r = 0; r < S; r++) {
                rl[r] = (VkcRegion){down_off + (size_t)r * m->K, (size_t)r * KR, (size_t)m->K};
                rl[S + r] = (VkcRegion){down_off + (size_t)S * m->K + (size_t)r * m->R, (size_t)r * KR + m->K, (size_t)m->R};
            }
            ok = vkc_copy_regions(down, s->kv, rl, S) && (m->R == 0 || vkc_copy_regions(down, s->kv, rl + S, S));
        }
        free(rl);
        return ok;
    }
    VkcNorm ln = {S, m->K, 1, 0, KR, KR, pos_base * m->K, m->K, m->K, (int)m->kv_norm, 0, 0, m->eps, 1.f};
    ok = ok && vkc_norm(s->kv, m->prm, c->lat, &ln);
    if (ok && m->R > 0) {
        VkcMlaRow rq = {S * H, H, m->R, m->R, m->rope_style, m->Q, H * QR, QR, m->Q, H * QR, QR, 0, m->R, 0, 0, 0, 0.f};
        VkcMlaRow rk = {S, 1, m->R, m->R, m->rope_style, m->K, KR, 0, pos_base * m->R, m->R, 0, 0, m->R, 0, 0, 0, 0.f};
        ok = vkc_mla_rope(s->q, cs, s->q, &rq) && vkc_mla_rope(s->kv, cs, c->rope, &rk);
    }
    if (ok && m->kv16) {   /* the rows as the host's float16 cache holds them, before anything reads them */
        VkcEw rl = {VKC_EW_F16, S * m->K, m->K, 0, 0, 0, pos_base * m->K, pos_base * m->K, 0, 0, 0, 1.f};
        VkcEw rr = {VKC_EW_F16, S * m->R, m->R, 0, 0, 0, pos_base * m->R, pos_base * m->R, 0, 0, 0, 1.f};
        ok = vkc_ew(c->lat, c->lat, NULL, NULL, NULL, &rl) && (m->R == 0 || vkc_ew(c->rope, c->rope, NULL, NULL, NULL, &rr));
    }
    if (ok && down)
        ok = vkc_copy(down, down_off, c->lat, (size_t)pos_base * m->K, (size_t)S * m->K) &&
             (m->R == 0 || vkc_copy(down, down_off + (size_t)S * m->K, c->rope, (size_t)pos_base * m->R, (size_t)S * m->R));
    return ok;
}
int vkc_mla_attn(const VkcMla *m, VkcMlaScratch *s, int S, int pos_base, int kv_start, VkcMlaCache *c,
                 VkcBuf *sel, size_t sel_off, int sel_row, VkcBuf *gate, size_t gate_off, VkcBuf *out, size_t out_off) {
    int H = m->H, QR = m->Q + m->R, HK = H * m->K, HV = H * m->V;
    if (!VKC_MLA_OK() || S < 1 || S > s->rows || (int64_t)pos_base + S > c->cap) return 0;
    if (m->kv_b ? !mla_shape(m->kv_b, H * (m->Q + m->V), m->K)
                : !(mla_shape(m->k_abs, HK, m->Q) && mla_shape(m->v_abs, HV, m->K))) return 0;
    if (m->o && out && !mla_shape(m->o, m->D, HV)) return 0;
    int ok;
    if (m->kv_b) {   /* qa[s][h][i] = sum_d kv_b[h*(Q+V) + d][i] q[s][h][d], d < Q */
        VkcHgemv a = {1, S, H, m->Q, m->Q + m->V, 0, 0, H * QR, QR, 0, HK, m->K, 0, 0, 0};
        ok = vkc_mla_hgemv(m->kv_b, s->q, s->qabs, NULL, &a);
    } else {         /* qa[s][h][i] = k_abs[h*K + i] . q[s][h][0..Q) */
        VkcHgemv a = {0, S, H, m->K, m->K, 0, 0, H * QR, QR, 0, HK, m->K, 0, 0, 0};
        ok = vkc_mla_hgemv(m->k_abs, s->q, s->qabs, NULL, &a);
    }
    VkcMlaCore cp = {S, H, m->K, m->R, pos_base, kv_start, 0, HK, m->K, m->Q, H * QR, QR, 0, m->K, 0, m->R,
                     (int)sel_off, sel ? sel_row : 0, 0, HK, m->K, m->scale};
    ok = ok && vkc_mla_core_h(s->qabs, s->q, c->lat, c->rope, sel, s->clat, &cp, c->h);
    VkcHgemv v = {0, S, H, m->V, m->kv_b ? m->Q + m->V : m->V, m->kv_b ? m->Q : 0, 0, HK, m->K, 0, HV, m->V,
                  (int)gate_off, HV, gate != NULL};
    ok = ok && vkc_mla_hgemv(m->kv_b ? m->kv_b : m->v_abs, s->clat, s->ctx, gate, &v);
    if (ok && m->o && out) ok = vkc_matmul(m->o, s->ctx, 0, out, out_off, S);
    return ok;
}
/* vkc_mla_attn for rows of different sequences: row s attends its own cache c[s] over
 * positions 0..pos[s] (or sel's list at sel_off + s*sel_row); the absorption, the values
 * and o_proj take every row at once, the core one row at a time. */
int vkc_mla_attn_rows(const VkcMla *m, VkcMlaScratch *s, int S, const int *pos, VkcMlaCache *const *c,
                      VkcBuf *sel, size_t sel_off, int sel_row, VkcBuf *out, size_t out_off) {
    int H = m->H, QR = m->Q + m->R, HK = H * m->K, HV = H * m->V;
    if (!VKC_MLA_OK() || S < 1 || S > s->rows) return 0;
    for (int r = 0; r < S; r++) if (!c[r] || pos[r] < 0 || (int64_t)pos[r] + 1 > c[r]->cap) return 0;
    if (m->kv_b ? !mla_shape(m->kv_b, H * (m->Q + m->V), m->K)
                : !(mla_shape(m->k_abs, HK, m->Q) && mla_shape(m->v_abs, HV, m->K))) return 0;
    if (m->o && out && !mla_shape(m->o, m->D, HV)) return 0;
    int ok;
    if (m->kv_b) {
        VkcHgemv a = {1, S, H, m->Q, m->Q + m->V, 0, 0, H * QR, QR, 0, HK, m->K, 0, 0, 0};
        ok = vkc_mla_hgemv(m->kv_b, s->q, s->qabs, NULL, &a);
    } else {
        VkcHgemv a = {0, S, H, m->K, m->K, 0, 0, H * QR, QR, 0, HK, m->K, 0, 0, 0};
        ok = vkc_mla_hgemv(m->k_abs, s->q, s->qabs, NULL, &a);
    }
    for (int r = 0; ok && r < S; r++) {
        VkcMlaCore cp = {1, H, m->K, m->R, pos[r], 0, r * HK, HK, m->K, m->Q + r * H * QR, H * QR, QR, 0, m->K, 0, m->R,
                         (int)sel_off + (sel ? r * sel_row : 0), sel ? sel_row : 0, r * HK, HK, m->K, m->scale};
        ok = vkc_mla_core_h(s->qabs, s->q, c[r]->lat, c[r]->rope, sel, s->clat, &cp, c[r]->h);
    }
    VkcHgemv v = {0, S, H, m->V, m->kv_b ? m->Q + m->V : m->V, m->kv_b ? m->Q : 0, 0, HK, m->K, 0, HV, m->V, 0, HV, 0};
    ok = ok && vkc_mla_hgemv(m->kv_b ? m->kv_b : m->v_abs, s->clat, s->ctx, NULL, &v);
    if (ok && m->o && out) ok = vkc_matmul(m->o, s->ctx, 0, out, out_off, S);
    return ok;
}
int vkc_mla(const VkcMla *m, VkcMlaScratch *s, VkcBuf *x, size_t x_off, int S, int pos_base, int kv_start,
            VkcBuf *cs, VkcMlaCache *c, VkcBuf *out, size_t out_off) {
    return vkc_mla_qkv(m, s, x, x_off, S, pos_base, cs, c, NULL, 0) &&
           vkc_mla_attn(m, s, S, pos_base, kv_start, c, NULL, 0, 0, NULL, 0, out, out_off);
}
