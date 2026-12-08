/* Inkling's and Inkling-2's ops on the CUDA chain (cuda_inkc.cuh) against the CPU's arithmetic
 * (inkling.c's sconv_apply and attention, inkling2.h's attention residuals, L2 clip and dynamic
 * convolution), as tests/test_vk_chain.c holds the Vulkan chain's:
 *   sconv   the short convolution over two steps with its ring carried, and the divide
 *   relattn the relative bias, tau, a window over a wrapped ring, the step's own rows, the sink
 *   mix     nb 0, 8 and 15 block states, Inkling-2-Small's width
 *   clip    with and without the learned scale, a threshold that binds and one that does not
 *   dconv   two steps, the state carried, 1 to 9 taps
 *   relattn a decode step's split over its positions (a block a tile of 128, then joined), up to 1500
 *   loopgate Inkling-2-Mini's loop gate (CC_EW_LOOPGATE), in place too, and the backend's CC_INK2_* bits
 * make CUDA=1 cuda-inkc-check */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "../backend_gpu_compat.h"
#include "../backend_cuda.h"
#include "../cuda_chain.h"
#include "../kv16.h"
#ifdef _WIN32   /* MSVC's CRT has no setenv/unsetenv: the cases switch the tile paths through the environment */
static int setenv(const char *n, const char *v, int) { return _putenv_s(n, v); }
static int unsetenv(const char *n) { return _putenv_s(n, ""); }
#endif

static const ColiCudaChainOps *T;
static int fails;
static unsigned g_rng = 777;
static unsigned rnd() { g_rng = g_rng * 1103515245u + 12345u; return (g_rng >> 8) & 0xffffff; }
static float frnd() { return ((int)(rnd() % 2001) - 1000) / 1000.0f; }
static std::vector<float> fvec(size_t n, float scale) { std::vector<float> v(n); for (auto &x : v) x = frnd() * scale; return v; }
static CcBuf *upf(const std::vector<float> &v) {
    CcBuf *b = T->buf(v.empty() ? 4 : v.size() * 4, CC_DEV);
    if (!b || !T->begin() || !T->write(b, 0, v.data(), v.size() * 4) || !T->submit(1)) { printf("  FAIL upload\n"); fails++; }
    return b;
}
static std::vector<float> down(CcBuf *b, size_t off, size_t n) {
    std::vector<float> v(n);
    if (!T->read(b, off, v.data(), n * 4)) { printf("  FAIL read back\n"); fails++; }   /* off in floats */
    return v;
}
static double rel_to_max(const float *a, const float *b, size_t n) {
    double w = 0, m = 0;
    for (size_t i = 0; i < n; i++) { if (!std::isfinite(a[i])) return 1e30; w = fmax(w, fabs((double)a[i] - b[i])); m = fmax(m, fabs((double)b[i])); }
    return m > 0 ? w / m : w;
}
static void check(double e, double bound, const char *what) {
    printf("  %s %s: %.2e\n", e < bound ? "ok  " : "FAIL", what, e);
    if (!(e < bound)) fails++;
}

static void test_sconv(int C, int CK, int S1, int S2) {
    int S = S1 + S2, P = CK - 1, xo = 3, wo = 5, ro = 2;
    std::vector<float> x = fvec((size_t)xo + (size_t)S * C, 1.f), w = fvec((size_t)wo + (size_t)C * CK, 0.5f), ring = fvec((size_t)ro + (size_t)C * P + 1, 1.f);
    std::vector<float> ref((size_t)S * C);
    for (int c = 0; c < C; c++) {
        std::vector<float> col(P + S);
        for (int j = 0; j < P; j++) col[j] = ring[ro + c * P + j];
        for (int t = 0; t < S; t++) col[P + t] = x[xo + (size_t)t * C + c];
        for (int t = 0; t < S; t++) {
            float acc = 0.f;
            for (int j = 0; j < CK; j++) acc += w[wo + (size_t)c * CK + j] * col[t + j];
            ref[(size_t)t * C + c] = (acc + col[P + t]) / 2.5f;
        }
    }
    CcBuf *bx = upf(x), *bw = upf(w), *br = upf(ring);
    CcSconv p1 = {0, S1, C, CK, xo, C, wo, ro, 0, 1.f}, p2 = {0, S2, C, CK, xo + S1 * C, C, wo, ro, 0, 1.f};
    CcSconv dv = {2, 0, 0, 0, xo, 0, 0, 0, S * C, 2.5f};
    int ok = T->begin() && T->sconv(bx, bw, br, &p1) && T->submit(1) && T->begin() && T->sconv(bx, bw, br, &p2) &&
             T->sconv(bx, NULL, NULL, &dv) && T->submit(1);
    std::vector<float> y = down(bx, xo, (size_t)S * C);
    char what[96]; snprintf(what, sizeof what, "sconv %d channels, %d taps, rows %d + %d", C, CK, S1, S2);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-6, what);
    T->free(bx); T->free(bw); T->free(br);
}
static void test_sconv_fused(int C, int CK, int S1, int S2) {
    int S = S1 + S2, P = CK - 1, xo = 3, wo = 5, ro = 2;
    std::vector<float> x = fvec((size_t)xo + (size_t)S * C, 1.f), w = fvec((size_t)wo + (size_t)C * CK, 0.5f), ring = fvec((size_t)ro + (size_t)C * P + 1, 1.f);
    std::vector<float> ref((size_t)S * C);
    for (int c = 0; c < C; c++) {
        std::vector<float> col(P + S);
        for (int j = 0; j < P; j++) col[j] = ring[ro + c * P + j];
        for (int t = 0; t < S; t++) col[P + t] = x[xo + (size_t)t * C + c];
        for (int t = 0; t < S; t++) {
            float acc = 0.f;
            for (int j = 0; j < CK; j++) acc += w[wo + (size_t)c * CK + j] * col[t + j];
            ref[(size_t)t * C + c] = (acc + col[P + t]) / 2.5f;
        }
    }
    CcBuf *bx = upf(x), *bw = upf(w), *br = upf(ring);
    CcSconv p1 = {0, S1, C, CK, xo, C, wo, ro, 0, 2.5f}, p2 = {0, S2, C, CK, xo + S1 * C, C, wo, ro, 0, 2.5f};
    int ok = T->begin() && T->sconv(bx, bw, br, &p1) && T->submit(1) && T->begin() && T->sconv(bx, bw, br, &p2) && T->submit(1);
    std::vector<float> y = down(bx, xo, (size_t)S * C);
    char what[96]; snprintf(what, sizeof what, "sconv fused %d channels, %d taps, rows %d + %d", C, CK, S1, S2);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-6, what);
    T->free(bx); T->free(bw); T->free(br);
}

/* every case on the tiles (ccg_relattn_tile_k, H / KVH <= 4) and off them: where the rest is a block a
 * (head, row) over every tile (not the decode's split), the two the same bits */
static void test_relattn_h(int S, int pos_base, int window, int cap, int hd, int dr, int ext, int sink, int H, int KVH) {
    int kvd = KVH * hd, Tn = pos_base + S, koff = 32, roff = 16, poff = 24, toff = 8, soff = toff + S + 3;
    std::vector<float> q = fvec((size_t)S * H * hd, 1.f), kt = fvec((size_t)Tn * kvd, 1.f), vt = fvec((size_t)Tn * kvd, 1.f);
    std::vector<float> r = fvec((size_t)S * H * dr, 0.5f), relp = fvec((size_t)dr * ext, 0.5f), snk = fvec((size_t)S * H, 3.f), tau(S);
    for (int s = 0; s < S; s++) tau[s] = 1.f + (rnd() % 1000) / 2000.f;
    float scale = 1.f / sqrtf((float)hd);
    std::vector<float> ref((size_t)S * H * hd);
    for (int s = 0; s < S; s++) for (int h = 0; h < H; h++) {
        int kvh = h / (H / KVH), qpos = pos_base + s, t0 = window > 0 && qpos - window + 1 > 0 ? qpos - window + 1 : 0, n = qpos - t0 + 1;
        std::vector<double> sc(n); double mx = -1e300, sum = 0;
        for (int j = 0; j < n; j++) {
            int t = t0 + j, dist = qpos - t;
            double a = 0; for (int d = 0; d < hd; d++) a += (double)q[((size_t)s * H + h) * hd + d] * kt[(size_t)t * kvd + kvh * hd + d];
            double b = 0; if (dist < ext) for (int k = 0; k < dr; k++) b += (double)r[((size_t)s * H + h) * dr + k] * relp[k * ext + dist];
            sc[j] = tau[s] * (a * scale + b); if (sc[j] > mx) mx = sc[j];
        }
        double sk = snk[s * H + h];
        if (sink && sk > mx) mx = sk;
        if (sink) sum = exp(sk - mx);
        for (int j = 0; j < n; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
        for (int d = 0; d < hd; d++) {
            double a = 0; for (int j = 0; j < n; j++) a += sc[j] / sum * vt[(size_t)(t0 + j) * kvd + kvh * hd + d];
            ref[((size_t)s * H + h) * hd + d] = (float)a;
        }
    }
    size_t nr = (size_t)koff + (size_t)KVH * cap * hd;
    std::vector<float> kr(nr), vr(nr);
    for (int t = 0; t < pos_base; t++) for (int h = 0; h < KVH; h++) {
        memcpy(&kr[koff + ((size_t)h * cap + t % cap) * hd], &kt[(size_t)t * kvd + h * hd], hd * 4);
        memcpy(&vr[koff + ((size_t)h * cap + t % cap) * hd], &vt[(size_t)t * kvd + h * hd], hd * 4);
    }
    size_t ks = 4, vs = ks + (size_t)S * kvd, nsc = vs + (size_t)S * kvd;
    std::vector<float> scr(nsc), rb(roff + (size_t)S * H * dr), pb(poff + (size_t)dr * ext), tb((size_t)soff + (size_t)S * H);
    memcpy(&scr[ks], &kt[(size_t)pos_base * kvd], (size_t)S * kvd * 4); memcpy(&scr[vs], &vt[(size_t)pos_base * kvd], (size_t)S * kvd * 4);
    memcpy(&rb[roff], r.data(), r.size() * 4); memcpy(&pb[poff], relp.data(), relp.size() * 4);
    memcpy(&tb[toff], tau.data(), S * 4); memcpy(&tb[soff], snk.data(), snk.size() * 4);
    CcBuf *bq = upf(q), *bk = upf(kr), *bv = upf(vr), *bs = upf(scr), *brr = upf(rb), *bp = upf(pb), *bt = upf(tb);
    CcBuf *bo = T->buf((size_t)S * H * hd * 4, CC_DEV);
    CcRelAttn p = {S, H, KVH, hd, pos_base, cap, window, ext, dr, 0, H * hd, 0, H * hd, koff, koff, (int)ks, (int)vs, kvd,
                   roff, H * dr, poff, toff, scale, sink, sink ? soff : 0};
    setenv("COLI_CUDA_RELATTN_TILE", "1", 1);
    int ok = T->begin() && T->relattn(bq, bk, bv, bo, bs, brr, bp, bt, &p) && T->submit(1);
    std::vector<float> yt = down(bo, 0, ref.size());
    setenv("COLI_CUDA_RELATTN_TILE", "0", 1);
    ok = ok && T->begin() && T->relattn(bq, bk, bv, bo, bs, brr, bp, bt, &p) && T->submit(1);
    std::vector<float> y = down(bo, 0, ref.size());
    unsetenv("COLI_CUDA_RELATTN_TILE");
    char what[160]; snprintf(what, sizeof what, "relattn S %d pos %d window %d cap %d hd %d d_rel %d ext %d sink %d heads %d/%d", S, pos_base, window, cap, hd, dr, ext, sink, H, KVH);
    /* FlashRelAttn (COLI_CUDA_RELATTN_FLASH, float32 rings, S >= 16, hd 128) runs ahead of the tiles: Tensor-Core
     * rounding, and the tiles' run is the flash kernel again */
    const char *fe = getenv("COLI_CUDA_RELATTN_FLASH");
    const int flash_used = !(fe && *fe == '0') && S >= 16 && hd == 128 && dr <= 16;
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, flash_used ? 2e-3 : 2e-5, what);
    char wt[180]; snprintf(wt, sizeof wt, "%s, tiles", what);
    check(ok ? rel_to_max(yt.data(), ref.data(), ref.size()) : 1e30, flash_used ? 2e-3 : 2e-5, wt);
    const int nmax = window > 0 ? window : pos_base + S, nc = (nmax + 127) / 128;
    if (H / KVH <= 4 && !(S <= 8 && nc >= 2)) {
        size_t diff = 0;
        for (size_t i = 0; i < y.size(); i++) diff += memcmp(&y[i], &yt[i], 4) != 0;
        printf("  %s %s: tiles and a block a (head, row): %zu of %zu floats differ\n", diff ? "FAIL" : "ok  ", what, diff, y.size());
        if (diff) fails++;
    }
    /* the rings in float16 (relattn_kv16): the tiles and a block a (head, row) the same bits again, within the halves'
     * rounding of the reference */
    if (T->size >= offsetof(ColiCudaChainOps, relattn_kv16) + sizeof T->relattn_kv16 && T->relattn_kv16 && hd % 2 == 0) {
        std::vector<uint16_t> kh(nr), vh(nr);
        kv16_pack(kh.data(), kr.data(), (int64_t)nr); kv16_pack(vh.data(), vr.data(), (int64_t)nr);
        CcBuf *bkh = T->buf((nr + 1) / 2 * 4, CC_DEV), *bvh = T->buf((nr + 1) / 2 * 4, CC_DEV);
        int ok16 = bkh && bvh && T->begin() && T->write(bkh, 0, kh.data(), nr * 2) && T->write(bvh, 0, vh.data(), nr * 2) && T->submit(1);
        const int was = T->relattn_kv16(1);
        setenv("COLI_CUDA_RELATTN_TILE", "1", 1);
        ok16 = ok16 && T->begin() && T->relattn(bq, bkh, bvh, bo, bs, brr, bp, bt, &p) && T->submit(1);
        std::vector<float> t16 = down(bo, 0, ref.size());
        setenv("COLI_CUDA_RELATTN_TILE", "0", 1);
        ok16 = ok16 && T->begin() && T->relattn(bq, bkh, bvh, bo, bs, brr, bp, bt, &p) && T->submit(1);
        std::vector<float> m16 = down(bo, 0, ref.size());
        unsetenv("COLI_CUDA_RELATTN_TILE");
        T->relattn_kv16(was);
        char w16[200]; snprintf(w16, sizeof w16, "%s, float16 rings", what);
        check(ok16 ? rel_to_max(t16.data(), ref.data(), ref.size()) : 1e30, 4e-3, w16);
        if (H / KVH <= 4 && !(S <= 8 && nc >= 2)) {
            size_t diff = 0;
            for (size_t i = 0; i < m16.size(); i++) diff += memcmp(&m16[i], &t16[i], 4) != 0;
            printf("  %s %s: tiles and a block a (head, row) on float16 rings: %zu of %zu floats differ\n", diff ? "FAIL" : "ok  ", what, diff, m16.size());
            if (diff) fails++;
        }
        T->free(bkh); T->free(bvh);
    }
    if (H / KVH <= 4 && S <= 8 && nc >= 2) {   /* the split decode: on the KV heads and a block a (head, row, tile) */
        setenv("COLI_CUDA_RELATTN_TILE", "0", 1);
        setenv("COLI_CUDA_RELATTN_TILE_DEC", "1", 1);   /* opt-in: the test turns it on */
        int okd = T->begin() && T->relattn(bq, bk, bv, bo, bs, brr, bp, bt, &p) && T->submit(1);
        std::vector<float> yd = down(bo, 0, ref.size());
        setenv("COLI_CUDA_RELATTN_TILE_DEC", "0", 1);
        okd = okd && T->begin() && T->relattn(bq, bk, bv, bo, bs, brr, bp, bt, &p) && T->submit(1);
        std::vector<float> ys = down(bo, 0, ref.size());
        unsetenv("COLI_CUDA_RELATTN_TILE"); unsetenv("COLI_CUDA_RELATTN_TILE_DEC");
        char wd[200]; snprintf(wd, sizeof wd, "%s, split on the KV heads", what);
        check(okd ? rel_to_max(yd.data(), ref.data(), ref.size()) : 1e30, 2e-5, wd);
        size_t diff = 0;
        for (size_t i = 0; i < ys.size(); i++) diff += memcmp(&ys[i], &yd[i], 4) != 0;
        printf("  %s %s: split on the KV heads and a block a (head, row, tile): %zu of %zu floats differ\n", diff ? "FAIL" : "ok  ", what, diff, ys.size());
        if (diff) fails++;
    }
    CcBuf *all[] = {bq, bk, bv, bs, brr, bp, bt, bo};
    for (CcBuf *b : all) T->free(b);
}

static void test_relattn(int S, int pos_base, int window, int cap, int hd, int dr, int ext, int sink) {
    test_relattn_h(S, pos_base, window, cap, hd, dr, ext, sink, 4, 2);
}

static void test_mix(int S, int D, int nb) {
    int bro = (nb + 2) * D, xo = 5, bo = 7, wo = 3, yo = 2;
    float eps = 1e-6f, scale = 1.f / sqrtf((float)D);
    std::vector<float> x = fvec((size_t)xo + (size_t)S * D, 2.f), blk = fvec((size_t)bo + (size_t)S * bro, 2.f), q = fvec((size_t)wo + D, 1.f);
    std::vector<float> ref((size_t)S * D);
    for (int s = 0; s < S; s++) {
        double w[16], rr[16], mx = -1e300, sum = 0;
        for (int e = 0; e <= nb; e++) {
            const float *v = e < nb ? &blk[bo + (size_t)s * bro + (size_t)e * D] : &x[xo + (size_t)s * D];
            double ms = 0, dt = 0;
            for (int d = 0; d < D; d++) { ms += (double)v[d] * v[d]; dt += (double)v[d] * q[wo + d]; }
            rr[e] = 1.0 / sqrt(ms / D + eps); w[e] = dt * rr[e] * scale; if (w[e] > mx) mx = w[e];
        }
        for (int e = 0; e <= nb; e++) { w[e] = exp(w[e] - mx); sum += w[e]; }
        for (int d = 0; d < D; d++) {
            double a = 0;
            for (int e = 0; e <= nb; e++) a += w[e] / sum * (e < nb ? blk[bo + (size_t)s * bro + (size_t)e * D + d] : x[xo + (size_t)s * D + d]) * rr[e];
            ref[(size_t)s * D + d] = (float)a;
        }
    }
    CcBuf *bx = upf(x), *bb = upf(blk), *bw = upf(q), *by = T->buf(((size_t)yo + (size_t)S * D) * 4, CC_DEV);
    CcInk2Mix p = {S, D, nb, xo, D, bo, bro, wo, yo, D, eps, scale};
    int ok = T->begin() && T->ink2_mix(bx, bb, bw, by, &p) && T->submit(1);
    std::vector<float> y = down(by, yo, ref.size());
    char what[96]; snprintf(what, sizeof what, "ink2 mix S %d D %d nb %d", S, D, nb);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-5, what);
    T->free(bx); T->free(bb); T->free(bw); T->free(by);
}

static void test_clip(int rows, int per_row, int n, int has_w, float thr) {
    int xo = 4, row = per_row * n + 3, wo = 6, nseg = rows * per_row;
    std::vector<float> x = fvec((size_t)xo + (size_t)rows * row, 3.f), w = fvec((size_t)wo + (size_t)per_row * n, 2.f), ref = x;
    for (int g = 0; g < nseg; g++) {
        float *v = &ref[xo + (size_t)(g / per_row) * row + (size_t)(g % per_row) * n];
        if (has_w) for (int i = 0; i < n; i++) v[i] *= w[wo + (g % per_row) * n + i];
        double ss = 0; for (int i = 0; i < n; i++) ss += (double)v[i] * v[i];
        float f = thr / ((float)sqrt(ss) + 1e-6f);
        if (f < 1.f) for (int i = 0; i < n; i++) v[i] *= f;
    }
    CcBuf *bx = upf(x), *bw = upf(w);
    CcInk2Clip p = {nseg, n, per_row, xo, row, has_w, wo, thr};
    int ok = T->begin() && T->ink2_clip(bx, has_w ? bw : NULL, &p) && T->submit(1);
    std::vector<float> y = down(bx, 0, x.size());
    char what[96]; snprintf(what, sizeof what, "ink2 clip %d rows of %d x %d, scale %d, thr %g", rows, per_row, n, has_w, thr);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-6, what);
    T->free(bx); T->free(bw);
}

static void test_dconv(int KV, int hd, int K, int S1, int S2) {
    int C = KV * hd, P = K - 1, S = S1 + S2, xo = 3, dro = KV * K + 2, wo = 5, ro = 4;
    float fc = sqrtf((float)(2 * K + 1));
    std::vector<float> x = fvec((size_t)xo + (size_t)S * C, 1.f), dyn = fvec((size_t)S * dro, 0.5f), st = fvec((size_t)wo + (size_t)K * C, 0.5f);
    std::vector<float> ring = fvec((size_t)ro + (size_t)C * P + 1, 1.f), ref((size_t)S * C);
    for (int c = 0; c < C; c++) {
        int h = c / hd;
        std::vector<float> col(P + S);
        for (int j = 0; j < P; j++) col[j] = ring[ro + c * P + j];
        for (int t = 0; t < S; t++) col[P + t] = x[xo + (size_t)t * C + c];
        for (int t = 0; t < S; t++) {
            float acc = 0.f;
            for (int lag = 0; lag < K; lag++) acc += col[P + t - lag] * (st[wo + lag * C + c] + dyn[(size_t)t * dro + h * K + lag]);
            ref[(size_t)t * C + c] = (acc + col[P + t]) / fc;
        }
    }
    CcBuf *bx = upf(x), *bd = upf(dyn), *bw = upf(st), *br = upf(ring);
    CcInk2Dconv p1 = {S1, C, K, hd, xo, C, 0, dro, wo, ro, fc}, p2 = {S2, C, K, hd, xo + S1 * C, C, S1 * dro, dro, wo, ro, fc};
    int ok = T->begin() && T->ink2_dconv(bx, bd, bw, br, &p1) && T->submit(1) && T->begin() && T->ink2_dconv(bx, bd, bw, br, &p2) && T->submit(1);
    std::vector<float> y = down(bx, xo, ref.size());
    char what[96]; snprintf(what, sizeof what, "ink2 dconv %d heads of %d, %d taps, rows %d + %d", KV, hd, K, S1, S2);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-6, what);
    T->free(bx); T->free(bd); T->free(bw); T->free(br);
}

/* the rows ops (inkling2_cuchain.h's KV_SLOTS places): R rows each of its own conversation, its state in a buffer of its
 * own and its own position, in one dispatch, against each row alone (S = 1, row s's offsets): the same bits */
static int rows_ops(void) {
    return T->size >= offsetof(ColiCudaChainOps, ink2_kv_put_rows) + sizeof T->ink2_kv_put_rows && T->sconv_rows &&
           T->ink2_dconv_rows && T->relattn_rows && T->ink2_kv_put_rows && T->dev_addr;
}
/* a table of the rows' buffers' device addresses, mapped (the device reads it) */
static CcBuf *addr_tab(const std::vector<CcBuf *> &b) {
    CcBuf *t = T->buf(b.size() * 8, CC_UP);
    unsigned long long *a = t ? (unsigned long long *)T->ptr(t) : NULL;
    for (size_t s = 0; a && s < b.size(); s++) a[s] = (unsigned long long)(uintptr_t)T->dev_addr(b[s]);
    return t;
}
static size_t bits_differ(const std::vector<float> &a, const std::vector<float> &b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); i++) d += memcmp(&a[i], &b[i], 4) != 0;
    return d;
}
static void test_rows_conv(int R, int KV, int hd, int K) {
    if (!rows_ops()) { printf("  skip the rows ops (an older module)\n"); return; }
    const int C = KV * hd, P = K - 1, dro = KV * K;
    const float fc = sqrtf((float)(2 * K + 1));
    std::vector<float> x = fvec((size_t)R * C, 1.f), dyn = fvec((size_t)R * dro, 0.5f), st = fvec((size_t)K * C, 0.5f), w = fvec((size_t)C * K, 0.5f);
    std::vector<std::vector<float>> ring(R);
    for (int s = 0; s < R; s++) ring[s] = fvec((size_t)C * P, 1.f);
    for (int op = 0; op < 2; op++) {   /* 0: the static convolution, 1: the dynamic one */
        std::vector<CcBuf *> r1(R), r2(R);
        for (int s = 0; s < R; s++) { r1[s] = upf(ring[s]); r2[s] = upf(ring[s]); }
        CcBuf *x1 = upf(x), *x2 = upf(x), *bd = upf(dyn), *bs = upf(st), *bw = upf(w), *tab = addr_tab(r2);
        int ok = T->begin();
        for (int s = 0; s < R && ok; s++) {
            if (op == 0) { CcSconv p = {0, 1, C, K, s * C, C, 0, 0, 0, 1.f}; ok = T->sconv(x1, bw, r1[s], &p); }
            else { CcInk2Dconv p = {1, C, K, hd, s * C, C, s * dro, dro, 0, 0, fc}; ok = T->ink2_dconv(x1, bd, bs, r1[s], &p); }
        }
        if (op == 0) { CcSconv p = {0, 1, C, K, 0, C, 0, 0, 0, 1.f}; ok = ok && T->sconv_rows(x2, bw, tab, 0, R, &p); }
        else { CcInk2Dconv p = {1, C, K, hd, 0, C, 0, dro, 0, 0, fc}; ok = ok && T->ink2_dconv_rows(x2, bd, bs, tab, 0, R, &p); }
        ok = ok && T->submit(1);
        size_t d = ok ? bits_differ(down(x1, 0, x.size()), down(x2, 0, x.size())) : 1;
        for (int s = 0; s < R && ok; s++) d += bits_differ(down(r1[s], 0, ring[s].size()), down(r2[s], 0, ring[s].size()));
        printf("  %s %s rows: %d rows of %d channels, %d taps: %zu floats differ from each row alone\n", ok && !d ? "ok  " : "FAIL",
               op ? "ink2 dconv" : "sconv", R, C, K, d);
        if (!ok || d) fails++;
        for (int s = 0; s < R; s++) { T->free(r1[s]); T->free(r2[s]); }
        T->free(x1); T->free(x2); T->free(bd); T->free(bs); T->free(bw); T->free(tab);
    }
}
static void test_rows_attn(int R, int H, int KVH, int hd, int dr, int ext, int window, int cap, int split, int kv16) {
    if (!rows_ops()) { printf("  skip the rows ops (an older module)\n"); return; }
    if (kv16 && !(T->size >= offsetof(ColiCudaChainOps, relattn_kv16) + sizeof T->relattn_kv16 && T->relattn_kv16)) return;
    const int kvo = KVH * hd, toff = 3, soff = toff + R + 2;
    const float scale = 1.f / sqrtf((float)hd);
    std::vector<int> pos(R);
    for (int s = 0; s < R; s++) pos[s] = 37 + 211 * s + (s % 2) * 300;   /* each row its own place's length */
    const size_t es = kv16 ? 2 : 4, ring_n = (size_t)KVH * cap * hd;
    std::vector<CcBuf *> kb(R), vb(R);
    for (int s = 0; s < R; s++) {
        std::vector<float> k = fvec(ring_n, 1.f), v = fvec(ring_n, 1.f);
        kb[s] = T->buf(ring_n * es, CC_DEV); vb[s] = T->buf(ring_n * es, CC_DEV);
        if (kv16) {   /* the rings in float16, as the chain keeps them */
            std::vector<uint16_t> hk(ring_n), hv(ring_n);
            for (size_t i = 0; i < ring_n; i++) { hk[i] = kv16_from(k[i]); hv[i] = kv16_from(v[i]); }
            if (!T->begin() || !T->write(kb[s], 0, hk.data(), ring_n * 2) || !T->write(vb[s], 0, hv.data(), ring_n * 2) || !T->submit(1)) fails++;
        } else if (!T->begin() || !T->write(kb[s], 0, k.data(), ring_n * 4) || !T->write(vb[s], 0, v.data(), ring_n * 4) || !T->submit(1)) fails++;
    }
    std::vector<float> q = fvec((size_t)R * H * hd, 1.f), kvs = fvec((size_t)2 * R * kvo, 1.f), r = fvec((size_t)R * H * dr, 0.5f);
    std::vector<float> relp = fvec((size_t)dr * ext, 0.5f), tau((size_t)soff + (size_t)R * H);
    for (int s = 0; s < R; s++) tau[toff + s] = 1.f + (rnd() % 1000) / 2000.f;
    for (int i = 0; i < R * H; i++) tau[soff + i] = (rnd() % 1000) / 300.f;
    CcBuf *bq = upf(q), *bk = upf(kvs), *br = upf(r), *bp = upf(relp), *bt = upf(tau);
    CcBuf *o1 = T->buf((size_t)R * H * hd * 4, CC_DEV), *o2 = T->buf((size_t)R * H * hd * 4, CC_DEV);
    const int vs = R * kvo;
    int top = 0; for (int s = 0; s < R; s++) if (pos[s] > top) top = pos[s];
    const int nmax = window > 0 ? window : top + 1, need = (nmax + 127) / 128;
    int nc = 1; if (split && need > 1) { nc = 4; while (nc < need) nc <<= 1; }
    CcBuf *part = nc >= 2 ? T->buf((size_t)R * H * nc * (hd + 2) * 4, CC_DEV) : NULL;
    CcBuf *kt = addr_tab(kb), *vt = addr_tab(vb), *bpos = T->buf((size_t)R * 4, CC_UP);
    memcpy(T->ptr(bpos), pos.data(), (size_t)R * 4);
    if (kv16) T->relattn_kv16(1);
    /* the reference: each row alone as a lone decode runs it (relattn_pb): a window's tiles all, a global layer's split
     * only past one tile (nc_glob 1 below 129 positions) */
    std::vector<CcBuf *> pbs(R);
    int ok = T->begin();
    for (int s = 0; s < R && ok; s++) {
        pbs[s] = T->buf(4, CC_UP);
        memcpy(T->ptr(pbs[s]), &pos[s], 4);
        const int alone = window > 0 ? nc : ((pos[s] + 1 + 127) / 128 > 1 ? nc : 1);
        CcRelAttn a = {1, H, KVH, hd, 0, cap, window, ext, dr, s * H * hd, H * hd, s * H * hd, H * hd, 0, 0, s * kvo, vs + s * kvo, kvo,
                       s * H * dr, H * dr, 0, toff + s, scale, 1, soff + s * H};
        ok = T->relattn_pb(bq, kb[s], vb[s], o1, bk, br, bp, bt, pbs[s], alone >= 2 ? part : NULL, alone, &a) && T->submit(1) && T->begin();
    }
    CcRelAttn p = {R, H, KVH, hd, 0, cap, window, ext, dr, 0, H * hd, 0, H * hd, 0, 0, 0, vs, kvo, 0, H * dr, 0, toff, scale, 1, soff};
    ok = ok && T->relattn_rows(bq, kt, vt, 0, o2, bk, br, bp, bt, bpos, part, nc, window == 0, &p) && T->submit(1);
    for (int s = 0; s < R; s++) if (pbs[s]) T->free(pbs[s]);
    /* then the step's own K/V into each row's ring at its position (ink2_kv_put_rows), against the host's */
    ok = ok && T->begin() && T->ink2_kv_put_rows(kt, vt, 0, bk, bpos, R, KVH, hd, cap, vs) && T->submit(1);
    if (kv16) T->relattn_kv16(0);
    size_t d = ok ? bits_differ(down(o1, 0, q.size()), down(o2, 0, q.size())) : 1, dk = 0;
    for (int s = 0; s < R && ok; s++) for (int h = 0; h < KVH; h++) {
        const size_t at = ((size_t)h * cap + (size_t)(pos[s] % cap)) * hd;
        std::vector<float> kr(hd), vr(hd);
        if (kv16) {
            std::vector<uint16_t> hk(hd), hv(hd);
            ok = T->read(kb[s], at / 2, hk.data(), (size_t)hd * 2) && T->read(vb[s], at / 2, hv.data(), (size_t)hd * 2);
            for (int i = 0; i < hd; i++) { kr[i] = kv16_to(hk[i]); vr[i] = kv16_to(hv[i]); }
            for (int i = 0; i < hd; i++)
                dk += kr[i] != kv16_to(kv16_from(kvs[(size_t)s * kvo + h * hd + i])) || vr[i] != kv16_to(kv16_from(kvs[(size_t)vs + s * kvo + h * hd + i]));
        } else {
            kr = down(kb[s], at, hd); vr = down(vb[s], at, hd);
            for (int i = 0; i < hd; i++) dk += kr[i] != kvs[(size_t)s * kvo + h * hd + i] || vr[i] != kvs[(size_t)vs + s * kvo + h * hd + i];
        }
    }
    printf("  %s relattn rows: %d rows, heads %d/%d, hd %d, window %d, cap %d, %s%s: %zu floats differ from each row alone, "
           "%zu K/V values misplaced\n", ok && !d && !dk ? "ok  " : "FAIL", R, H, KVH, hd, window, cap, nc >= 2 ? "split" : "a block a (head, row)",
           kv16 ? ", float16 rings" : "", d, dk);
    if (!ok || d || dk) fails++;
    for (int s = 0; s < R; s++) { T->free(kb[s]); T->free(vb[s]); }
    T->free(bq); T->free(bk); T->free(br); T->free(bp); T->free(bt); T->free(o1); T->free(o2); T->free(kt); T->free(vt); T->free(bpos);
    if (part) T->free(part);
}

/* y = (1 - tanh(a)) c + tanh(b) e, ink2_loop_gate's last line; y the same buffer as c when inplace */
static void test_loopgate(int rows, int D, int inplace) {
    const int n = rows * D;
    std::vector<float> a = fvec(n, 3.f), b = fvec(n, 3.f), c = fvec(n, 2.f), e = fvec(n, 2.f), ref(n);
    for (int i = 0; i < n; i++) ref[i] = (1.f - tanhf(a[i])) * c[i] + tanhf(b[i]) * e[i];
    CcBuf *ba = upf(a), *bb = upf(b), *bc = upf(c), *be = upf(e), *by = inplace ? bc : T->buf((size_t)n * 4, CC_DEV);
    CcEw p = {CC_EW_LOOPGATE, n, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    int ok = T->begin() && T->ew(by, ba, bb, bc, be, &p) && T->submit(1);
    std::vector<float> y = down(by, 0, (size_t)n);
    char what[96]; snprintf(what, sizeof what, "loop gate %d x %d%s", rows, D, inplace ? ", in place" : "");
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 1e-6, what);
    T->free(ba); T->free(bb); T->free(bc); T->free(be); if (!inplace) T->free(by);
}

/* Inkling-2 prefill MoE (> CC_MOE_FRAME_ROWS): fmt=4 gs=64 SiTU-GLU (act=1) with expert global scales,
 * exercising hcm_moe_i4 (COLI_CUDA_MOE_BK64=1) and hcg_moe_gu_ink_k/hcg_moe_dn_ink_k (BK64=0). */
static void test_ink2_moe_prefill(int S, int D, int I, int E, int K) {
    const int gs = 64, ngD = D / gs, ngI = I / gs;
    std::vector<float> x = fvec((size_t)S * D, 1.f);
    std::vector<int> ids((size_t)S * K);
    std::vector<float> rw((size_t)S * K);
    for (int s = 0; s < S; s++) {
        for (int k = 0; k < K; k++) {
            ids[(size_t)s * K + k] = (int)((rnd() + k * 7) % E);
            rw[(size_t)s * K + k] = 0.2f + 0.6f * (float)(rnd() % 1000) / 1000.f;
        }
        if (K >= 2 && ids[(size_t)s * K + 1] == ids[(size_t)s * K]) ids[(size_t)s * K + 1] = (ids[(size_t)s * K] + 1) % E;
    }
    const float ca = 10.f, cb = 10.f;
    std::vector<std::vector<float>> Gf(E), Uf(E), Df(E);
    std::vector<void *> own;
    const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255) & ~(size_t)255;
    std::vector<uint8_t> tab_bytes(esc_off + (size_t)E * 2 * sizeof(float), 0);
    CcExpert *tab = (CcExpert *)tab_bytes.data();
    float *esc = (float *)(tab_bytes.data() + esc_off);
    int okc = 1;
    auto pack_i4g64 = [&](int R, int C, std::vector<float> &deq, void **dq, void **ds) {
        const int ng = C / gs;
        std::vector<uint8_t> qb((size_t)R * (C / 2));
        std::vector<float> sc((size_t)R * ng);
        deq.resize((size_t)R * C);
        for (int r = 0; r < R; r++) for (int g = 0; g < ng; g++) {
            float s = 0.05f + 0.15f * (float)(rnd() % 100) / 100.f;
            sc[(size_t)r * ng + g] = s;
            for (int j = 0; j < gs; j += 2) {
                int q0 = (int)(rnd() % 15) - 7, q1 = (int)(rnd() % 15) - 7;
                qb[(size_t)r * (C / 2) + (size_t)g * (gs / 2) + j / 2] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                deq[(size_t)r * C + (size_t)g * gs + j] = q0 * s;
                deq[(size_t)r * C + (size_t)g * gs + j + 1] = q1 * s;
            }
        }
        if (cudaMalloc(dq, qb.size()) != cudaSuccess || cudaMalloc(ds, sc.size() * 4) != cudaSuccess ||
            cudaMemcpy(*dq, qb.data(), qb.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(*ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) okc = 0;
        own.push_back(*dq); own.push_back(*ds);
    };
    for (int e = 0; e < E; e++) {
        void *gq = NULL, *gsd = NULL, *uq = NULL, *usd = NULL, *dq = NULL, *dsd = NULL;
        pack_i4g64(I, D, Gf[e], &gq, &gsd);
        pack_i4g64(I, D, Uf[e], &uq, &usd);
        pack_i4g64(D, I, Df[e], &dq, &dsd);
        tab[e] = {gq, uq, dq, (const float *)gsd, (const float *)usd, (const float *)dsd, 0, 0};
        esc[2 * e] = 0.8f + 0.4f * (float)(rnd() % 100) / 100.f;
        esc[2 * e + 1] = 0.8f + 0.4f * (float)(rnd() % 100) / 100.f;
    }
    std::vector<float> ref((size_t)S * D, 0.f);
    for (int s = 0; s < S; s++) {
        for (int k = 0; k < K; k++) {
            int e = ids[(size_t)s * K + k];
            float eg = esc[2 * e], ed = esc[2 * e + 1];
            std::vector<double> h(I);
            for (int i = 0; i < I; i++) {
                double gv = 0, uv = 0;
                for (int d = 0; d < D; d++) {
                    gv += (double)x[(size_t)s * D + d] * Gf[e][(size_t)i * D + d];
                    uv += (double)x[(size_t)s * D + d] * Uf[e][(size_t)i * D + d];
                }
                gv *= eg; uv *= eg;
                double sig = 1.0 / (1.0 + exp(-gv));
                h[i] = tanh(gv / ca) * ca * sig * (tanh(uv / cb) * cb);
            }
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int i = 0; i < I; i++) acc += h[i] * Df[e][(size_t)d * I + i];
                ref[(size_t)s * D + d] += (float)((double)rw[(size_t)s * K + k] * acc * ed);
            }
        }
    }
    CcBuf *bt = T->buf(tab_bytes.size(), CC_DEV);
    CcBuf *bx = upf(x);
    CcBuf *bi = T->buf((size_t)S * K * sizeof(int), CC_DEV);
    CcBuf *bw = upf(rw);
    CcBuf *bh = T->buf(cc_moe_hid_floats(S, K, D, I, E) * sizeof(float), CC_DEV);
    CcBuf *by = T->buf((size_t)S * D * sizeof(float), CC_DEV);
    CcMoe mp = {};
    mp.S = S; mp.K = K; mp.D = D; mp.I = I; mp.E = E; mp.fmt = 4; mp.gs = gs; mp.act = 1; mp.parts = 3;
    mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
    mp.esc_off = (int)esc_off; mp.act_a = ca; mp.act_b = cb;
    int ok = okc && bt && bx && bi && bw && bh && by &&
             T->begin() && T->write(bt, 0, tab_bytes.data(), tab_bytes.size()) &&
             T->write(bi, 0, ids.data(), ids.size() * sizeof(int)) &&
             T->moe(bt, bx, bi, bw, bh, by, NULL, &mp) && T->submit(1);
    std::vector<float> y = down(by, 0, (size_t)S * D);
    char what[96]; snprintf(what, sizeof what, "ink2 moe prefill S %d D %d I %d E %d K %d (fmt 4 gs 64 SiTU-GLU)", S, D, I, E, K);
    check(ok ? rel_to_max(y.data(), ref.data(), ref.size()) : 1e30, 2e-3, what);
    for (void *p : own) cudaFree(p);
    T->free(bt); T->free(bx); T->free(bi); T->free(bw); T->free(bh); T->free(by);
    (void)ngD; (void)ngI;
}

int main(void) {
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) { printf("cuda-inkc-check: no CUDA device on this machine\n"); return 1; }
    T = coli_cuda_chain_ops();
    if (!T || !T->init(dev) || !T->ready()) { printf("cuda-inkc-check: no CUDA chain on this machine\n"); return 1; }
    if (T->size < offsetof(ColiCudaChainOps, ink2_dconv) + sizeof T->ink2_dconv || !T->sconv || !T->relattn) {
        printf("cuda-inkc-check: the module has no Inkling ops\n"); return 1;
    }
    printf("sconv\n");
    test_sconv(37, 4, 3, 1); test_sconv(6144, 4, 1, 1); test_sconv(9, 1, 2, 2); test_sconv(5, 9, 6, 3);
    test_sconv_fused(128, 4, 24, 20);
    printf("relattn\n");
    test_relattn(1, 0, 0, 64, 16, 4, 32, 0);
    test_relattn(5, 200, 0, 300, 32, 16, 64, 0);
    test_relattn(1, 40, 16, 16, 32, 4, 16, 1);
    test_relattn(20, 30, 16, 16, 16, 4, 16, 1);
    test_relattn(130, 3, 0, 200, 24, 4, 200, 1);
    test_relattn(3, 513, 512, 512, 128, 16, 512, 1);
    test_relattn(2, 9, 0, 64, 256, 64, 8, 1);
    test_relattn(1, 1500, 0, 1501, 128, 16, 512, 1);   /* a decode step at 1500 positions: twelve tiles split and joined */
    test_relattn(1, 2500, 0, 2501, 128, 16, 512, 1);   /* >2048 positions: strided split-K loop */
    test_relattn(64, 0, 0, 128, 128, 16, 512, 1);      /* FlashRelAttn prefill global */
    test_relattn(32, 100, 64, 64, 128, 16, 64, 1);     /* FlashRelAttn prefill sliding window */
    test_relattn(8, 700, 0, 708, 64, 8, 64, 0);
    /* the tiles' blocks: Inkling-2-Mini's heads (24 over 8), one, two and four heads a KV head, a window sliding
     * inside a block over a wrapped ring, the largest head */
    test_relattn_h(37, 0, 0, 64, 128, 16, 64, 1, 24, 8);
    test_relattn_h(70, 1100, 1024, 1024, 128, 16, 1024, 1, 6, 2);
    test_relattn_h(45, 200, 64, 64, 128, 16, 64, 0, 3, 1);
    test_relattn_h(29, 5, 0, 64, 24, 4, 16, 1, 2, 2);
    test_relattn_h(30, 300, 0, 400, 32, 8, 100, 0, 8, 4);
    test_relattn_h(19, 140, 100, 100, 64, 16, 100, 1, 8, 2);
    test_relattn_h(17, 40, 0, 64, 256, 64, 32, 1, 3, 1);
    test_relattn_h(9, 600, 0, 700, 128, 16, 512, 1, 24, 8);
    test_relattn_h(1, 1500, 0, 1501, 128, 16, 1024, 1, 24, 8);   /* the split decode on the KV heads */
    test_relattn_h(4, 2000, 1024, 1024, 128, 16, 1024, 1, 24, 8);
    test_relattn_h(8, 700, 0, 708, 64, 8, 64, 0, 8, 2);
    /* the rows ops: each row of its own conversation (KV_SLOTS places), with and without the split, a sliding window,
     * float16 rings */
    test_rows_conv(4, 4, 32, 4);
    test_rows_conv(3, 2, 64, 3);
    test_rows_attn(4, 24, 8, 128, 16, 1024, 0, 1400, 0, 0);
    test_rows_attn(4, 24, 8, 128, 16, 1024, 0, 1400, 1, 0);
    test_rows_attn(3, 6, 2, 64, 16, 128, 100, 100, 1, 0);
    test_rows_attn(5, 24, 8, 128, 16, 1024, 0, 1400, 1, 1);
    test_rows_attn(4, 24, 8, 128, 16, 1024, 512, 512, 1, 0);
    test_relattn_h(3, 300, 0, 303, 256, 64, 32, 1, 3, 1);
    printf("loop gate\n");
    {
        const int caps = T->size >= offsetof(ColiCudaChainOps, ink2_caps) + sizeof T->ink2_caps && T->ink2_caps ? T->ink2_caps() : 0;
        printf("  %s the backend's Inkling-2-Mini bits: %d\n", (caps & 3) == 3 ? "ok  " : "FAIL", caps);
        if ((caps & 3) != 3) fails++;
    }
    test_loopgate(1, 2048, 0); test_loopgate(3, 300, 1);
    printf("ink2 mix, clip, dconv\n");
    test_mix(1, 64, 0); test_mix(3, 4608, 8); test_mix(2, 2304, 4); test_mix(2, 300, 15);
    test_clip(3, 4, 128, 1, 2.f); test_clip(2, 2, 16, 0, 0.5f); test_clip(1, 48, 300, 1, 22.6f);
    test_dconv(2, 16, 4, 3, 1); test_dconv(8, 128, 4, 1, 1); test_dconv(1, 8, 9, 5, 4); test_dconv(3, 4, 1, 2, 2);
    test_dconv(2, 128, 4, 24, 20);
    printf("ink2 moe prefill\n");
    test_ink2_moe_prefill(40, 256, 256, 4, 2);
    test_ink2_moe_prefill(160, 256, 256, 4, 2);
    printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
    return fails ? 1 : 0;
}
