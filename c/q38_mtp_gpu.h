/* q38_mtp_gpu.h -- CUDA MTP draft head for Qwen3.8-Flash-Next (Q38_MTP=1, Q38_MTP_GPU=1).
 * Included by qwen38_cuda_chain.h. Runs the single MTP attention+MoE layer, mixer, and
 * shared lm_head entirely on CUDA, quantizing the 512 FP8 MTP experts once to OCP MXFP4
 * (fmt=7, gs=32, 1.25 GiB) with a SHA-256 fingerprinted binary cache on disk.
 * By default the 512 MXFP4 experts live in mapped pinned host RAM (CC_UP, 0 MB VRAM)
 * so they never displace the main model's VRAM expert mask; Q38_MTP_VRAM=1 places them
 * directly in VRAM (CC_DEV) when spare VRAM allows. */
#ifndef Q38_MTP_GPU_H
#define Q38_MTP_GPU_H

#include "qwen36_sample.h"

static void q38_embed_row(Model *m, int id, int abs_pos, float *out);

#define Q38_MTP_CACHE_MAGIC "Q38MTP4"
#define Q38_MTP_CACHE_VER   1u

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t experts;
    uint32_t hidden;
    uint32_t inter;
    uint64_t stride;
    uint8_t sha256[32];
} Q38MtpCacheHdr;

static inline uint8_t q38_mx4_qval(float x) {
    uint8_t s = 0;
    if (x < 0.f) { s = 8; x = -x; }
    if (x < 0.25f) return s | 0;
    if (x < 0.75f) return s | 1;
    if (x < 1.25f) return s | 2;
    if (x < 1.75f) return s | 3;
    if (x < 2.50f) return s | 4;
    if (x < 3.50f) return s | 5;
    if (x < 5.00f) return s | 6;
    return s | 7;
}

static void q38_mx4_quant_fp8(const uint8_t *fp8, const float *bscale, int O, int I,
                              uint8_t *q4_out, uint8_t *sc_out) {
    const int nb_i = (I + 127) / 128;
    const int ng = I / 32;
    for (int o = 0; o < O; o++) {
        const uint8_t *row = fp8 + (size_t)o * (size_t)I;
        const float *bs_row = bscale + (size_t)(o >> 7) * (size_t)nb_i;
        uint8_t *qo = q4_out + (size_t)o * (size_t)(I / 2);
        uint8_t *so = sc_out + (size_t)o * (size_t)ng;
        for (int g = 0; g < ng; g++) {
            const int c0 = g * 32;
            const float bs = bs_row[c0 >> 7];
            float v[32], amax = 0.f;
            for (int j = 0; j < 32; j++) {
                float f = e4m3_decode(row[c0 + j]) * bs;
                v[j] = f;
                float a = fabsf(f);
                if (a > amax) amax = a;
            }
            if (!(amax > 0.f)) {
                so[g] = 0;
                memset(qo + (size_t)g * 16, 0, 16);
                continue;
            }
            int e = (int)ceilf(log2f(amax / 6.0f));
            int s = e + 127;
            if (s < 1) s = 1;
            if (s > 254) s = 254;
            so[g] = (uint8_t)s;
            const float inv = ldexpf(1.0f, 127 - s);
            uint8_t *qg = qo + (size_t)g * 16;
            for (int k = 0; k < 16; k++) {
                uint8_t lo = q38_mx4_qval(v[2 * k] * inv);
                uint8_t hi = q38_mx4_qval(v[2 * k + 1] * inv);
                qg[k] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

static int q38cc_mtp_cache_path(char *out, size_t n) {
    const char *e = getenv("Q38_MTP_CACHE");
    if (e && *e) {
        if (!strcmp(e, "0") || !strcmp(e, "off")) return 0;
        snprintf(out, n, "%s", e);
        return 1;
    }
    const char *tc = getenv("Q38_TRUNK_CACHE");
    if (tc && *tc) {
        const char *sl = strrchr(tc, '\\');
        const char *sl2 = strrchr(tc, '/');
        if (sl2 && (!sl || sl2 > sl)) sl = sl2;
        if (sl) {
            size_t dirlen = (size_t)(sl - tc);
            if (dirlen + 20 < n) {
                memcpy(out, tc, dirlen);
                snprintf(out + dirlen, n - dirlen, "/q38_mtp_mxfp4.bin");
                return 1;
            }
        }
    }
    return 0;
}

static int q38cc_mtp_upload_w(Q38CChain *ch, Q38Weight *w) {
    if (!w || (!w->data && !w->q8)) return 0;
    if (!w->q8 && w->data) q38_trunk_quantize(w, &w->q8, &w->q8sc);
    return q38cc_t(ch, w) != NULL;
}

static int q38cc_mtp_gpu_active(Model *m) {
    const Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    return ch && ch->ok && !ch->failed && ch->mtp_gpu;
}

static int q38cc_mtp_gpu_init(Q38CChain *ch, Model *m) {
    Cfg *c = &m->c;
    const int L = c->layers, H = c->hidden, I = c->inter, E = c->experts;
    if (!m->mtp || g_q38_gguf || !q38cc_mtp_planned(m) || !q38_env_bool("Q38_MTP_GPU", 1)) return 0;
    if (!cc_dev_addr_ready() || !cc_moe_ready()) {
        fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU skipped (DLL lacks cc_dev_addr/cc_moe)\n");
        return 0;
    }
    if ((H % 32) || (I % 32)) return 0;

    double t0 = now_s();
    Layer *ml = &m->L[L];
    Q38Weight *ws[] = {
        &m->mtp_fc_emb, &m->mtp_fc_hid,
        &m->mtp_mixer.down, &m->mtp_mixer.up,
        &ml->attn_gr.down, &ml->attn_gr.up, &ml->attn_gr.inject,
        &ml->q, &ml->k, &ml->v, &ml->o, &ml->idx_qk,
        &ml->mlp_gr.down, &ml->mlp_gr.up, &ml->mlp_gr.inject,
        &ml->router, &ml->sh_g, &ml->sh_u, &ml->sh_d
    };
    const int nw = (int)(sizeof ws / sizeof *ws);
    for (int k = 0; k < nw; k++) {
        if (!q38cc_mtp_upload_w(ch, ws[k])) {
            fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU dense weight %d upload failed; CPU MTP fallback\n", k);
            return 0;
        }
    }
    if (!ch->t_sg[L] && !(ch->t_sg[L] = q38cc_f32_rows(ch->dev, ml->sh_gate, H, 1))) {
        fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU sh_gate upload failed; CPU MTP fallback\n");
        return 0;
    }

    /* Layout per MXFP4 expert: gate(q4, sc), up(q4, sc), down(q4, sc), 64-byte aligned. */
    const size_t gu_q = (size_t)I * (size_t)(H / 2);
    const size_t gu_s = (size_t)I * (size_t)(H / 32);
    const size_t dn_q = (size_t)H * (size_t)(I / 2);
    const size_t dn_s = (size_t)H * (size_t)(I / 32);
    const size_t o_gq = 0;
    const size_t o_gs = (o_gq + gu_q + 63u) & ~(size_t)63u;
    const size_t o_uq = (o_gs + gu_s + 63u) & ~(size_t)63u;
    const size_t o_us = (o_uq + gu_q + 63u) & ~(size_t)63u;
    const size_t o_dq = (o_us + gu_s + 63u) & ~(size_t)63u;
    const size_t o_ds = (o_dq + dn_q + 63u) & ~(size_t)63u;
    const size_t stride = (o_ds + dn_s + 63u) & ~(size_t)63u;
    const size_t total_bytes = (size_t)E * stride;

    const int use_vram = q38_env_bool("Q38_MTP_VRAM", 0);
    int kind = use_vram ? CC_DEV : CC_UP;
    ch->mtp_exp = cc_buf(total_bytes, kind);
    if (!ch->mtp_exp && use_vram) {
        kind = CC_UP;
        ch->mtp_exp = cc_buf(total_bytes, kind);
    }
    if (!ch->mtp_exp) {
        fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU expert buffer (%.2f GiB) refused; CPU MTP fallback\n",
                total_bytes / 1073741824.0);
        return 0;
    }

    uint8_t *host_buf = (kind == CC_UP) ? (uint8_t *)cc_ptr(ch->mtp_exp) : (uint8_t *)malloc(total_bytes);
    if (!host_buf) { cc_free(ch->mtp_exp); ch->mtp_exp = NULL; return 0; }

    /* Compute checkpoint fingerprint for cache validation. */
    uint8_t sha[32]; memset(sha, 0, sizeof sha);
    const char *snap = getenv("SNAP");
    if (!snap || !*snap) snap = getenv("COLI_MODEL");
    int have_sha = (snap && *snap && q38_tc_hash_index(snap, sha) == 0);

    char cache_path[4096];
    int have_cache = have_sha && q38cc_mtp_cache_path(cache_path, sizeof cache_path);
    int loaded_cache = 0;

    if (have_cache) {
        FILE *cf = fopen(cache_path, "rb");
        if (cf) {
            Q38MtpCacheHdr hdr;
            if (fread(&hdr, sizeof hdr, 1, cf) == 1 &&
                !memcmp(hdr.magic, Q38_MTP_CACHE_MAGIC, 8) &&
                hdr.version == Q38_MTP_CACHE_VER &&
                hdr.experts == (uint32_t)E && hdr.hidden == (uint32_t)H && hdr.inter == (uint32_t)I &&
                hdr.stride == (uint64_t)stride && !memcmp(hdr.sha256, sha, 32)) {
                size_t got = fread(host_buf, 1, total_bytes, cf);
                if (got == total_bytes) loaded_cache = 1;
            }
            fclose(cf);
        }
    }

    if (!loaded_cache) {
        fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU quantizing %d MTP FP8 experts -> MXFP4 (%.2f GiB)...\n",
                E, total_bytes / 1073741824.0);
        int quant_ok = 1;
        #pragma omp parallel for schedule(dynamic, 4)
        for (int e = 0; e < E; e++) {
            Slot tmp; memset(&tmp, 0, sizeof tmp);
            q38_load_expert(m, L, e, &tmp);
            if (!tmp.gate.data || !tmp.gate.scales || !tmp.up.data || !tmp.up.scales || !tmp.down.data || !tmp.down.scales) {
                #pragma omp atomic write
                quant_ok = 0;
            } else {
                uint8_t *dst = host_buf + (size_t)e * stride;
                q38_mx4_quant_fp8((const uint8_t *)tmp.gate.data, tmp.gate.scales, I, H, dst + o_gq, dst + o_gs);
                q38_mx4_quant_fp8((const uint8_t *)tmp.up.data,   tmp.up.scales,   I, H, dst + o_uq, dst + o_us);
                q38_mx4_quant_fp8((const uint8_t *)tmp.down.data, tmp.down.scales, H, I, dst + o_dq, dst + o_ds);
            }
            if (tmp.gate.owns_data) free(tmp.gate.data); if (tmp.gate.owns_scales) free(tmp.gate.scales);
            if (tmp.up.owns_data)   free(tmp.up.data);   if (tmp.up.owns_scales)   free(tmp.up.scales);
            if (tmp.down.owns_data) free(tmp.down.data); if (tmp.down.owns_scales) free(tmp.down.scales);
        }
        if (!quant_ok) {
            fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU failed reading FP8 MTP experts; CPU MTP fallback\n");
            if (kind == CC_DEV) free(host_buf);
            cc_free(ch->mtp_exp); ch->mtp_exp = NULL;
            return 0;
        }
        if (have_cache) {
            char tmp_path[4120];
            snprintf(tmp_path, sizeof tmp_path, "%s.tmp", cache_path);
            FILE *cf = fopen(tmp_path, "wb");
            if (cf) {
                Q38MtpCacheHdr hdr;
                memset(&hdr, 0, sizeof hdr);
                memcpy(hdr.magic, Q38_MTP_CACHE_MAGIC, 8);
                hdr.version = Q38_MTP_CACHE_VER;
                hdr.experts = (uint32_t)E; hdr.hidden = (uint32_t)H; hdr.inter = (uint32_t)I;
                hdr.stride = (uint64_t)stride;
                memcpy(hdr.sha256, sha, 32);
                int wok = fwrite(&hdr, sizeof hdr, 1, cf) == 1 &&
                          fwrite(host_buf, 1, total_bytes, cf) == total_bytes;
                fclose(cf);
                if (wok) {
                    remove(cache_path);
                    if (rename(tmp_path, cache_path) == 0)
                        fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU cached MXFP4 experts -> %s (%.2f GiB)\n",
                                cache_path, total_bytes / 1073741824.0);
                    else remove(tmp_path);
                } else remove(tmp_path);
            }
        }
    }

    if (kind == CC_DEV) {
        int uok = cc_begin() && cc_write(ch->mtp_exp, 0, host_buf, total_bytes) && cc_submit(1);
        free(host_buf);
        if (!uok) { cc_free(ch->mtp_exp); ch->mtp_exp = NULL; return 0; }
    }

    const uint8_t *dev_base = (const uint8_t *)cc_dev_addr(ch->mtp_exp);
    if (!dev_base) { cc_free(ch->mtp_exp); ch->mtp_exp = NULL; return 0; }

    CcExpert *tab_h = (CcExpert *)calloc((size_t)E, sizeof(CcExpert));
    if (!tab_h) { cc_free(ch->mtp_exp); ch->mtp_exp = NULL; return 0; }
    for (int e = 0; e < E; e++) {
        const uint8_t *eb = dev_base + (size_t)e * stride;
        tab_h[e].g  = eb + o_gq;
        tab_h[e].gs = (const float *)(eb + o_gs);
        tab_h[e].u  = eb + o_uq;
        tab_h[e].us = (const float *)(eb + o_us);
        tab_h[e].d  = eb + o_dq;
        tab_h[e].ds = (const float *)(eb + o_ds);
        tab_h[e].planar = 0;
        tab_h[e].host = 0;
    }
    ch->mtp_tab = cc_buf((size_t)E * sizeof(CcExpert), CC_DEV);
    int tok = ch->mtp_tab && cc_begin() && cc_write(ch->mtp_tab, 0, tab_h, (size_t)E * sizeof(CcExpert)) && cc_submit(1);
    free(tab_h);
    if (!tok) { cc_free(ch->mtp_tab); ch->mtp_tab = NULL; cc_free(ch->mtp_exp); ch->mtp_exp = NULL; return 0; }

    ch->mtp_gpu = 1;
    fprintf(stderr, "[chain] qwen38: Q38_MTP_GPU active: 1 MTP layer + %d MXFP4 experts in %s (%s, %.2f GiB) in %.2f s\n",
            E, kind == CC_DEV ? "VRAM" : "pinned host RAM (0 MB VRAM)",
            loaded_cache ? "cached" : "quantized", total_bytes / 1073741824.0, now_s() - t0);
    return 1;
}

static void q38cc_mtp_gpu_sync_len(Model *m) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch || !ch->mtp_gpu) return;
    const int L = m->c.layers;
    const int R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    if (ch->kv_valid[L] > m->mtp_len) ch->kv_valid[L] = m->mtp_len;
    if (ch->pk_valid[L] > m->mtp_len / R) ch->pk_valid[L] = m->mtp_len / R;
}

/* Run MTP head for S pairs at pos_base..pos_base+S-1 on CUDA using MXFP4 experts.
 * Returns 1 on success, 0 to fall back. */
static int q38cc_mtp_gpu_rows(Model *m, const float *streams, const int *next, int S, int pos_base,
                              float *logit, float *hidden, int *greedy_pick,
                              SpecQ *q_out, float q_temp, float q_topp, int advance_len) {
    Q38CChain *ch = g_cuda_chain ? q38cc_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || !ch->mtp_gpu || S < 1 || cc_lost()) return 0;
    Cfg *c = &m->c;
    const int L = c->layers, H = c->hidden, I = c->inter, W = c->hc_width, C = c->hc_count, E = c->experts, K = c->topk, V = c->vocab;
    const int half = c->rotary_dim / 2, R = c->idx_ratio > 0 ? c->idx_ratio : 1;
    if (pos_base + S > m->kv_cap) return 0;
    if (!q38cc_mirror(ch, m, pos_base + S) || !ch->kc[L]) return 0;

    const int use_q_card = (q_out != NULL && !logit && !greedy_pick &&
                            q_temp > 0.f && q_topp > 0.f && q_topp < 1.f && cc_sample_rows_ready());
    int max_n = ch->rows > 0 ? ch->rows : q38cc_rows_env();
    if (max_n < 1) max_n = 1;
    if (max_n > Q38CC_DM_ROWS && S <= Q38CC_DM_ROWS) max_n = Q38CC_DM_ROWS;
    int chunk_cap = S < max_n ? S : max_n;
    if (!q38cc_scratch(ch, m, chunk_cap) ||
        (hidden && !cc_reserve(&ch->hypd, (size_t)chunk_cap * W * 4, CC_DOWN))) return 0;
    if (!cc_reserve(&ch->mtp_en, (size_t)chunk_cap * H * 4, CC_DEV) ||
        !cc_reserve(&ch->mtp_fe, (size_t)chunk_cap * H * 4, CC_DEV) ||
        !cc_reserve(&ch->mtp_hn, (size_t)chunk_cap * W * 4, CC_DEV) ||
        !cc_reserve(&ch->mtp_fh, (size_t)chunk_cap * W * 4, CC_DEV)) return 0;
    if (!cc_reserve(&ch->hd_ids, (size_t)chunk_cap * K * 4, CC_DEV) ||
        !cc_reserve(&ch->hd_w, (size_t)chunk_cap * K * 4, CC_DEV) ||
        !cc_reserve(&ch->dm_hid, cc_moe_hid_floats(chunk_cap, K, H, I, E) * 4, CC_DEV) ||
        !cc_reserve(&ch->dm_y, (size_t)chunk_cap * H * 4, CC_DEV)) return 0;
    if (greedy_pick && (!cc_reserve(&ch->outdev, (size_t)V * 4, CC_DEV) || !cc_reserve(&ch->gpick, 8, CC_DOWN))) return 0;
    if (use_q_card) {
        if (!cc_reserve(&ch->outdev, (size_t)Q38_SPEC_ROWS * V * 4, CC_DEV) ||
            !cc_reserve(&ch->spick, (size_t)Q38_SPEC_ROWS * CC_SAMPLE_ROW(CC_SAMPLE_CAP), CC_DOWN) ||
            !cc_reserve(&ch->sprm, 16, CC_UP) ||
            !cc_reserve(&ch->sscr, (size_t)Q38_SPEC_ROWS * CC_SAMPLE_SCR, CC_DEV)) return 0;
        float *sp = (float *)cc_ptr(ch->sprm);
        sp[0] = q_temp; sp[1] = q_topp; sp[2] = 0.f; sp[3] = 0.f;
    }

    float *en_h = (float *)malloc((size_t)chunk_cap * H * sizeof(float));
    float *hn_h = (float *)malloc((size_t)chunk_cap * W * sizeof(float));
    float *row_h = (float *)malloc((size_t)H * sizeof(float));
    if (!en_h || !hn_h || !row_h) { free(en_h); free(hn_h); free(row_h); return 0; }

    Layer *ml = &m->L[L];
    double t0 = now_s();
    int prev_pk_valid = ch->pk_valid[L];
    int all_ok = 1;

    for (int base = 0; base < S && all_ok; base += chunk_cap) {
        int n = S - base < chunk_cap ? S - base : chunk_cap;
        int pb = pos_base + base;
        int is_last = (base + n == S);

        for (int s = 0; s < n; s++) {
            q38_embed_row(m, next[base + s], pb + s + 1, row_h);
            q38_rms0(en_h + (size_t)s * H, row_h, m->mtp_norm_emb, H, c->eps);
            const float *x = streams + (size_t)(base + s) * W;
            float *y = hn_h + (size_t)s * W;
            if (m->mtp_wiring == Q38_MTP_WHOLE_NORM) q38_rms0(y, x, m->mtp_norm_hid, W, c->eps);
            else for (int b = 0; b < C; b++)
                q38_rms0(y + (size_t)b * H, x + (size_t)b * H, m->mtp_norm_hid + (size_t)b * H, H, c->eps);
        }
        if (half) {
            float *cs = (float *)cc_ptr(ch->cs), den[256];
            for (int j = 0; j < half && j < 256; j++) den[j] = powf(c->mtp_theta, (float)(2 * j) / c->rotary_dim);
            for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
                float ang = (float)(pb + s) / (j < 256 ? den[j] : powf(c->mtp_theta, (float)(2 * j) / c->rotary_dim));
                cs[((size_t)s * half + j) * 2] = cosf(ang);
                cs[((size_t)s * half + j) * 2 + 1] = sinf(ang);
            }
        }

        int ok = q38cc_frame_begin(ch);
        if (ok && half && ch->csd) ok = cc_copy(ch->csd, 0, ch->cs, 0, (size_t)n * 2 * half);
        ok = ok && cc_write(ch->mtp_en, 0, en_h, (size_t)n * H * 4) &&
                   cc_write(ch->mtp_hn, 0, hn_h, (size_t)n * W * 4) &&
                   cc_matmul(q38cc_t(ch, &m->mtp_fc_emb), ch->mtp_en, 0, ch->mtp_fe, 0, n) &&
                   cc_matmul(q38cc_t(ch, &m->mtp_fc_hid), ch->mtp_hn, 0, ch->mtp_fh, 0, n * C);
        for (int s = 0; s < n && ok; s++) {
            for (int b = 0; b < C && ok; b++) {
                CcEw add = {CC_EW_ADD, H, H, 0, 0, 0, (s * C + b) * H, (s * C + b) * H, s * H, 0, 0, 1.f};
                ok = cc_ew(ch->hyper, ch->mtp_fh, ch->mtp_fe, NULL, NULL, &add);
            }
        }
        ok = ok && q38cc_gr_read(ch, m, &ml->attn_gr, ch->o_an[L], n, ch->inj_a) &&
                   q38cc_attention(ch, m, ml, L, n, pb) &&
                   q38cc_gr_apply(ch, m, ch->inj_a, n) &&
                   q38cc_gr_read(ch, m, &ml->mlp_gr, ch->o_mn[L], n, ch->inj_m);
        if (ok) {
            CcRoute rp = {n, E, K, 0, 0, E, 0, 0, 0, K, 0, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            CcMoe mp = {n, K, H, I, 7, 32, 0, 3, 0, 0, H, 0, K, 0, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
            ok = cc_matmul(q38cc_t(ch, &ml->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_route(ch->lg, NULL, ch->hd_ids, ch->hd_w, &rp);
            if (ok && q38cc_side_shared()) {
                ok = (cc_side_begin() || !cc_lost()) && q38cc_shared(ch, m, ml, L, n) && cc_side_end() &&
                     cc_moe(ch->mtp_tab, ch->mixed, ch->hd_ids, ch->hd_w, ch->dm_hid, ch->dm_y, NULL, &mp) &&
                     cc_side_join();
            } else if (ok) {
                ok = q38cc_shared_gu(ch, m, ml, L, n) &&
                     cc_moe(ch->mtp_tab, ch->mixed, ch->hd_ids, ch->hd_w, ch->dm_hid, ch->dm_y, NULL, &mp) &&
                     q38cc_shared_dn(ch, ml, n);
            }
            if (ok) ok = q38cc_moe_apply(ch, m, n, ch->dm_y);
        }
        if (ok && hidden && is_last)
            ok = cc_copy(ch->hypd, 0, ch->hyper, (size_t)(n - 1) * W, (size_t)W);
        if (ok && (greedy_pick || logit || use_q_card) && is_last) {
            ok = q38cc_gr_read(ch, m, &m->mtp_mixer, ch->o_mtp_mix, n, NULL);
            if (ok && greedy_pick) {
                ok = cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)(n - 1) * H, ch->outdev, 0, 1) &&
                     cc_pick_rows(ch->outdev, 0, ch->gpick, V, 1);
            } else if (ok && use_q_card) {
                ok = cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)(n - 1) * H, ch->outdev, 0, 1) &&
                     cc_sample_rows(ch->outdev, 0, ch->sprm, ch->sscr, ch->spick, 0, V, 1, CC_SAMPLE_CAP);
            } else if (ok && logit) {
                ok = cc_matmul(q38cc_t(ch, &m->lm_head), ch->mixed, (size_t)(n - 1) * H, ch->outd, 0, 1);
            }
        }
        ok = ok && cc_submit(1);
        if (!ok) { all_ok = 0; break; }

        if (hidden && is_last) memcpy(hidden, cc_ptr(ch->hypd), (size_t)W * sizeof(float));
        if (greedy_pick && is_last) *greedy_pick = ((const int *)cc_ptr(ch->gpick))[0];
        else if (use_q_card && is_last) {
            const char *rowp = (const char *)cc_ptr(ch->spick);
            const CcSampleHdr *sh = (const CcSampleHdr *)rowp;
            const CcSampleCand *cd = (const CcSampleCand *)(rowp + sizeof(CcSampleHdr));
            int q_built = 0;
            if (!sh->flags && sh->n > 0) {
                SampleProb *rk = (SampleProb *)malloc((size_t)sh->n * sizeof *rk);
                double kept = 0.0;
                int nn = rk ? serve_nucleus_cand((const SampleCand *)cd, sh->n, sh->mx, sh->sum, sh->last, q_temp, q_topp, rk, &kept) : -1;
                if (nn > 0) {
                    int take = nn < SPEC_Q_MAX ? nn : SPEC_Q_MAX;
                    double tot = 0.0;
                    for (int j = 0; j < take; j++) tot += rk[j].p;
                    q_out->n = take;
                    for (int j = 0; j < take; j++) { q_out->id[j] = rk[j].id; q_out->p[j] = (float)(rk[j].p / tot); }
                    q_built = 1;
                }
                free(rk);
            }
            if (!q_built) {
                float *lrow = falloc(V);
                if (cc_read(ch->outdev, 0, lrow, (size_t)V * sizeof(float)))
                    specq_from_logits(q_out, lrow, V, q_temp, q_topp, SPEC_Q_MAX);
                else
                    specq_point(q_out, 0);
                free(lrow);
            }
        } else if (logit && is_last) memcpy(logit, cc_ptr(ch->outd), (size_t)V * sizeof(float));

        if (advance_len) {
            m->mtp_len = pb + n;
            ch->kv_valid[L] = m->mtp_len;
        }
        g_q38cc_mtp_rows += (unsigned long long)n;
    }

    if (!advance_len) {
        /* Tail draft row: keep settled watermarks untouched so next verified pair overwrites it. */
        ch->pk_valid[L] = prev_pk_valid;
        if (ch->pk_valid[L] > m->mtp_len / R) ch->pk_valid[L] = m->mtp_len / R;
    }

    ch->mtp_steps++;
    ch->mtp_ms += (now_s() - t0) * 1e3;
    free(en_h); free(hn_h); free(row_h);
    return all_ok;
}

#endif /* Q38_MTP_GPU_H */
