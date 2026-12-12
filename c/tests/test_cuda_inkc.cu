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
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include "../backend_gpu_compat.h"
#include "../backend_cuda.h"
#include "../cuda_ink2_chain.h"
#include "../kv16.h"
#ifdef _WIN32   /* MSVC's CRT has no setenv/unsetenv: the cases switch the tile paths through the environment */
static int setenv(const char *n, const char *v, int) { return _putenv_s(n, v); }
static int unsetenv(const char *n) { return _putenv_s(n, ""); }
#endif


static const ColiCudaChainOps *T;
static const ColiCudaInk2ChainOps *L4;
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
    /* The public graph reads its position from the device, the private launcher takes it by value
     * and applies a gate. Check both against the host oracle, not against another GPU dispatch. */
    if (L4 && S == 1 && pos_base > 0) {
        CcRelAttn graph = p;
        graph.pos_base = 0;
        CcBuf *pos = T->buf(sizeof pos_base, CC_UP), *gate = upf(std::vector<float>(ref.size(), 0.f));
        bool pok = pos && gate && T->begin() && T->write(pos, 0, &pos_base, sizeof pos_base) &&
                   T->relattn_pb(bq, bk, bv, bo, bs, brr, bp, bt, pos, NULL, 1, &graph) && T->submit(1);
        std::vector<float> py = down(bo, 0, ref.size());
        check(pok ? rel_to_max(py.data(), ref.data(), ref.size()) : 1e30, 2e-5, "public attention reads the device position");
        bool gok = gate && L4->begin() && L4->relattn_gated(bq, bk, bv, bo, bs, brr, bp, bt, gate, &p) && L4->submit(1);
        std::vector<float> gy = down(bo, 0, ref.size()), gated(ref);
        for (float &v : gated) v *= 0.5f;   /* sigmoid(0) */
        check(gok ? rel_to_max(gy.data(), gated.data(), ref.size()) : 1e30, 2e-5, "single attention uses the host position and gate");
        T->free(pos); T->free(gate);
    }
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

/* Inkling-2-Mini geometry (H=24, KVH=8, G=3, hd=128, d_rel=16) bit-for-bit FP32 equality:
 * compares fast path (COLI_CUDA_RELATTN_FAST=1) against exact baseline (COLI_CUDA_RELATTN_FAST=0) */
static void test_relattn_mini_bits(int S, int pos_base, int window, int cap, int ext, int sink, bool half_cache = false) {
    const int H = 24, KVH = 8, hd = 128, dr = 16, kvd = KVH * hd, Tn = pos_base + S;
    const int koff = 0, roff = 0, poff = 0, toff = 0, soff = S + 8;
    std::vector<float> q = fvec((size_t)S * H * hd, 1.f), kt = fvec((size_t)Tn * kvd, 1.f), vt = fvec((size_t)Tn * kvd, 1.f);
    std::vector<float> r = fvec((size_t)S * H * dr, 0.5f), relp = fvec((size_t)dr * ext, 0.5f), snk = fvec((size_t)S * H, 3.f), tau(S);
    for (int s = 0; s < S; s++) tau[s] = 1.f + (rnd() % 1000) / 2000.f;
    float scale = 1.f / sqrtf((float)hd);
    size_t nr = (size_t)KVH * cap * hd;
    std::vector<float> kr(nr), vr(nr);
    for (int t = 0; t < pos_base; t++) for (int h = 0; h < KVH; h++) {
        memcpy(&kr[((size_t)h * cap + t % cap) * hd], &kt[(size_t)t * kvd + h * hd], hd * 4);
        memcpy(&vr[((size_t)h * cap + t % cap) * hd], &vt[(size_t)t * kvd + h * hd], hd * 4);
    }
    size_t vs = (size_t)S * kvd, nsc = 2 * vs;
    std::vector<float> scr(nsc), tb((size_t)soff + (size_t)S * H);
    memcpy(&scr[0], &kt[(size_t)pos_base * kvd], vs * 4);
    memcpy(&scr[vs], &vt[(size_t)pos_base * kvd], vs * 4);
    memcpy(&tb[toff], tau.data(), S * 4);
    memcpy(&tb[soff], snk.data(), snk.size() * 4);
    CcBuf *bq = upf(q), *bk = upf(kr), *bv = upf(vr), *bs = upf(scr), *brr = upf(r), *bp = upf(relp), *bt = upf(tb);
    CcBuf *bo0 = L4->buf((size_t)S * H * hd * 4, CC_DEV), *bo1 = L4->buf((size_t)S * H * hd * 4, CC_DEV);
    CcRelAttn p = {S, H, KVH, hd, pos_base, cap, window, ext, dr, 0, H * hd, 0, H * hd, koff, koff, 0, (int)vs, kvd,
                   roff, H * dr, poff, toff, scale, sink, sink ? soff : 0};
    CcBuf *kh = nullptr, *vh = nullptr;
    int ready = 1, prev_kv16 = 0;
    if (half_cache) {
        kh = L4->buf(nr * sizeof(uint16_t), CC_DEV);
        vh = L4->buf(nr * sizeof(uint16_t), CC_DEV);
        ready = kh && vh && L4->begin() && L4->ink2_f32_to_f16(bk, kh, 0, nr) &&
                L4->ink2_f32_to_f16(bv, vh, 0, nr) && L4->submit(1);
        prev_kv16 = L4->relattn_kv16(1);
    }
#ifdef _WIN32
    _putenv_s("COLI_CUDA_RELATTN_FAST", "0");
#else
    setenv("COLI_CUDA_RELATTN_FAST", "0", 1);
#endif
    int ok0 = ready && L4->begin() && L4->relattn(bq, half_cache ? kh : bk, half_cache ? vh : bv, bo0, bs, brr, bp, bt, &p) && L4->submit(1);
#ifdef _WIN32
    _putenv_s("COLI_CUDA_RELATTN_FAST", "1");
#else
    setenv("COLI_CUDA_RELATTN_FAST", "1", 1);
#endif
    int ok1 = ready && L4->begin() && L4->relattn(bq, half_cache ? kh : bk, half_cache ? vh : bv, bo1, bs, brr, bp, bt, &p) && L4->submit(1);
    std::vector<float> y0 = down(bo0, 0, (size_t)S * H * hd), y1 = down(bo1, 0, (size_t)S * H * hd);
    size_t diffs = 0, first = 0;
    uint32_t b0 = 0, b1 = 0;
    for (size_t i = 0; i < y0.size(); i++) {
        uint32_t u0, u1; memcpy(&u0, &y0[i], 4); memcpy(&u1, &y1[i], 4);
        if (u0 != u1) { if (!diffs) { first = i; b0 = u0; b1 = u1; } diffs++; }
    }
    int ok = ok0 && ok1 && diffs == 0;
    printf("  %s relattn-bits S %d pos %d win %d cap %d ext %d sink %d: %zu diffs",
           ok ? "ok  " : "FAIL", S, pos_base, window, cap, ext, sink, diffs);
    if (diffs) printf(" (first idx=%zu ref=%08x cand=%08x)", first, b0, b1);
    printf("\n");
    if (!ok) fails++;
    if (half_cache) { L4->relattn_kv16(prev_kv16); L4->free(kh); L4->free(vh); }
    CcBuf *all[] = {bq, bk, bv, bs, brr, bp, bt, bo0, bo1};
    for (CcBuf *b : all) L4->free(b);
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

static void check_bits(const std::vector<float> &a, const std::vector<float> &b, int ok_run, const char *what) {
    size_t diffs = 0, first = 0; uint32_t b0 = 0, b1 = 0;
    if (ok_run && a.size() == b.size()) {
        for (size_t i = 0; i < a.size(); i++) {
            uint32_t u0, u1; memcpy(&u0, &a[i], 4); memcpy(&u1, &b[i], 4);
            if (u0 != u1) { if (!diffs) { first = i; b0 = u0; b1 = u1; } diffs++; }
        }
    } else diffs = 1;
    int ok = ok_run && a.size() == b.size() && diffs == 0;
    printf("  %s %s: %zu diffs", ok ? "ok  " : "FAIL", what, diffs);
    if (diffs && a.size() == b.size()) printf(" (first idx=%zu ref=%08x cand=%08x)", first, b0, b1);
    printf("\n");
    if (!ok) fails++;
}

static void test_l4_s1_fusions(void) {
    if (!(L4->ink2_caps() & CC_INK2_L4_S1_FUSIONS)) return;
    if (L4->size < offsetof(ColiCudaInk2ChainOps, ink2_graph_free) + sizeof L4->ink2_graph_free || !L4->ink2_graph_begin) {
        printf("  FAIL decode graph ops missing\n");
        fails++;
        return;
    }
    test_relattn_mini_bits(1, 126, 0, 256, 96, 1, true);
    test_relattn_mini_bits(1, 170, 65, 65, 32, 0, true);
    test_relattn_mini_bits(1, 512, 0, 640, 256, 1, true);
    test_relattn_mini_bits(1, 1500, 1024, 1024, 1024, 1, true);
    /* Capture once, change both the device position and KV input, and wrap the ring. */
    {
        const int cap = 5, hd = 128;
        std::vector<float> ek(cap * hd), ev(cap * hd);
        CcBuf *k = upf(ek), *v = upf(ev), *kv = L4->buf(2 * hd * sizeof(float), CC_DEV);
        CcBuf *position = L4->buf(sizeof(int), CC_DEV);
        CcInk2KvScatter scatter = {1, 1, hd, 0, cap, 0, hd, hd};
        const int prev = L4->relattn_kv16(0);
        int ok = L4->begin() && L4->ink2_graph_begin(position);
        void *graph = nullptr;
        if (ok) {
            ok = L4->ink2_kv_scatter(k, v, kv, &scatter);
            graph = L4->ink2_graph_end(ok);
        }
        for (int pb = 3; ok && graph && pb < 9; ++pb) {
            auto input = fvec(2 * hd, 1.f);
            memcpy(ek.data() + (pb % cap) * hd, input.data(), hd * sizeof(float));
            memcpy(ev.data() + (pb % cap) * hd, input.data() + hd, hd * sizeof(float));
            ok = L4->write(kv, 0, input.data(), input.size() * sizeof(float)) &&
                 L4->write(position, 0, &pb, sizeof(pb)) && L4->ink2_graph_launch(graph) && L4->submit(1);
            if (pb < 8 && ok) ok = L4->begin();
        }
        check_bits(ek, down(k, 0, ek.size()), ok && graph, "decode graph K ring");
        check_bits(ev, down(v, 0, ev.size()), ok && graph, "decode graph V ring");
        if (graph) L4->ink2_graph_free(graph);
        L4->relattn_kv16(prev);
        L4->free(position); L4->free(kv); L4->free(k); L4->free(v);
    }
    {
        const int D = 2304, R = 64;
        auto weights = fvec(2 * D * R, .25f);
        ColiCudaTensor *matrix = nullptr;
        int uploaded = coli_cuda_tensor_upload(&matrix, weights.data(), nullptr, 0, 2 * D, R, 0);
        CcBuf *state = upf(fvec(D, .25f)), *msg = upf(fvec(D, 1.5f)), *norm = L4->buf(2 * D * 4, CC_DEV);
        CcBuf *ref = L4->buf(R * 4, CC_DEV), *out = L4->buf(R * 4, CC_DEV);
        CcInk2NormMulti nm = {1, D, 2, CC_NORM_NOW, 0, 2 * D, {0,0,0}, 1e-6f, 1.f};
        int ok = uploaded && L4->begin() && L4->ink2_norm_multi(state, msg, nullptr, state, norm, nullptr, nullptr, &nm) &&
                 L4->matmul(matrix, norm, 0, ref, 0, 1) && L4->ink2_norm_gate_s1(matrix, state, msg, out, nm.eps) == 1 && L4->submit(1);
        check_bits(down(ref,0,R), down(out,0,R), ok, "norm gate 4608x64");
        coli_cuda_tensor_free(matrix);
        CcBuf *all[] = {state,msg,norm,ref,out};
        for (CcBuf *b : all) L4->free(b);
    }
    for (int dyn = 0; dyn <= 1; ++dyn) {
        const int H = 24, KV = 8, C = KV * 128, CK = 4, vs = C + 32, rc = H * 128 + 16;
        const int cw0 = rc + H * 16 + 8, cw1 = cw0 + C * CK + 4, rv = 3 + C * (CK - 1);
        auto q = fvec(H * 128, 2.f), r = fvec(H * 16, 2.f), kv = fvec(vs + C, 2.f);
        auto history = fvec(rv + C * (CK - 1), 1.f);
        CcBuf *q0 = upf(q), *q1 = upf(q), *r0 = upf(r), *r1 = upf(r), *kv0 = upf(kv), *kv1 = upf(kv);
        CcBuf *h0 = upf(history), *h1 = upf(history), *prm = upf(fvec(cw1 + C * CK, 1.f));
        CcBuf *wp = upf(fvec(2 * KV * CK, 1.f));
        const float fc = sqrtf((float)((dyn ? 2 * CK : CK) + 1));
        CcInk2KvConvQkrvS1 p = {H,KV,CK,0,0,0,vs,0,rc,cw0,cw1,3,rv,0,KV*CK,fc,5.f,2.f,1e-6f};
        CcInk2QkrvPrep qp = {1,H,KV,128,16,0,H*128,0,H*16,0,vs,C,0,rc,5.f,2.f,1e-6f};
        int ok = 1;
        for (int step = 0; step < 2 && ok; ++step) {
            ok = L4->begin();
            for (int b = 0; b < 2 && ok; ++b) {
                CcInk2Dconv d = {1,C,CK,128,b*vs,C,b*KV*CK,KV*CK,b?cw1:cw0,b?rv:3,fc};
                CcSconvFused sf = {1,C,CK,b*vs,C,b?cw1:cw0,b?rv:3,b*vs,C,0,0,0,0,0,fc};
                ok = dyn ? L4->ink2_dconv(kv0,wp,prm,h0,&d) : L4->ink2_sconv_fused(kv0,prm,h0,kv0,nullptr,nullptr,&sf);
            }
            ok = ok && L4->ink2_qkrv_prep(q0,r0,kv0,prm,&qp) &&
                 L4->ink2_conv_qkrv_s1(q1,r1,kv1,dyn?wp:nullptr,prm,h1,&p) && L4->submit(1);
            char what[80];
            snprintf(what, sizeof what, "B1 KV %s step %d", dyn ? "dynamic" : "static", step);
            check_bits(down(kv0,0,kv.size()), down(kv1,0,kv.size()), ok, what);
            check_bits(down(q0,0,q.size()), down(q1,0,q.size()), ok, "B1 Q");
            check_bits(down(r0,0,r.size()), down(r1,0,r.size()), ok, "B1 R");
            check_bits(down(h0,0,history.size()), down(h1,0,history.size()), ok, "B1 ring");
        }
        CcBuf *all[] = {q0,q1,r0,r1,kv0,kv1,h0,h1,prm,wp};
        for (CcBuf *b : all) L4->free(b);
    }
    for (int esc = 0; esc <= 1; ++esc) {
        const int D = 2304, K = 8, I = 1152, E = 12, t_off = 2, CK = 4;
        const int esc_off = (E + t_off) * sizeof(CcExpert);
        std::vector<CcExpert> entries(t_off + E);
        std::vector<float> table((esc_off + (E + t_off) * 8) / 4);
        for (int e = 0; e < E; ++e) {
            if (e != 5) entries[t_off + e].g = (const void *)(uintptr_t)1;
            table[esc_off / 4 + (t_off + e) * 2 + 1] = 0.6f + 0.01f * e;
        }
        memcpy(table.data(), entries.data(), esc_off);
        int ids[] = {-1, 7, 1, -1, 5, 8, 0, 6, 3};
        std::vector<float> ids_raw(9);
        memcpy(ids_raw.data(), ids, sizeof ids);
        CcBuf *tab = upf(table), *id = upf(ids_raw), *w = upf(fvec(2 + K, 1.f));
        CcBuf *hid = upf(fvec(cc_moe_hid_floats(1, K, D, I, E), 1.f)), *res = upf(fvec(D, 1.f));
        CcBuf *prm = upf(fvec(3 + D * CK, 0.5f)), *sum = L4->buf(D * 4, CC_DEV);
        auto history = fvec(2 + D * (CK - 1), 1.f);
        CcBuf *ring0 = upf(history), *ring1 = upf(history), *ref = L4->buf(D * 4, CC_DEV), *out = L4->buf(D * 4, CC_DEV);
        CcMoe p = {};
        p.parts = 2; p.S = 1; p.K = K; p.D = D; p.I = I; p.E = E; p.t_off = t_off;
        p.i_off = 1; p.w_off = 2; p.i_row = p.w_row = K; p.x_row = p.y_row = D; p.h_off = -1;
        p.fmt = p.fmt_d = esc ? 140 : 108; p.esc_off = esc ? esc_off : 0;
        CcSconvFused sf = {1,D,CK,0,D,3,2,0,D,0,D,0,0,1,sqrtf(5.f)};
        int ok = L4->begin() && L4->moe(tab, nullptr, id, w, hid, sum, nullptr, &p) &&
                 L4->ink2_sconv_fused(sum, prm, ring0, ref, res, nullptr, &sf) &&
                 L4->ink2_moe_sum_join_s1(tab, id, w, hid, prm, ring1, res, out, &p, &sf) && L4->submit(1);
        char what[80];
        snprintf(what, sizeof what, "B2 sum+join esc=%d", esc);
        check_bits(down(ref, 0, D), down(out, 0, D), ok, what);
        snprintf(what, sizeof what, "B2 ring esc=%d", esc);
        check_bits(down(ring0, 0, history.size()), down(ring1, 0, history.size()), ok, what);
        CcBuf *all[] = {tab,id,w,hid,res,prm,sum,ring0,ring1,ref,out};
        for (CcBuf *b : all) L4->free(b);
    }
}

static void test_fusions_bits(void) {
    if (!(L4->ink2_caps() & CC_INK2_L4_FUSIONS)) { printf("  FAIL CC_INK2_L4_FUSIONS not set\n"); fails++; return; }
    /* 1. loopgate_f32 (S=1, S=4, in-place & out-of-place, D=2304, I=64) */
    for (int tc = 0; tc < 3; tc++) {
        int S = tc == 2 ? 4 : 1, D = 2304, I = 64, inpl = tc == 1;
        std::vector<float> z = fvec((size_t)S * I, 2.f), wf = fvec((size_t)D * I, 0.5f), wg = fvec((size_t)D * I, 0.5f);
        std::vector<float> h = fvec((size_t)S * D, 1.5f), msg = fvec((size_t)S * D, 1.5f);
        ColiCudaTensor *tf = NULL, *tg = NULL;
        int up_ok = coli_cuda_tensor_upload(&tf, wf.data(), NULL, 0, I, D, 0) &&
                    coli_cuda_tensor_upload(&tg, wg.data(), NULL, 0, I, D, 0);
        CcBuf *bz = upf(z), *bh0 = upf(h), *bh1 = upf(h), *bm = upf(msg);
        CcBuf *blf = L4->buf((size_t)S * D * 4, CC_DEV), *blg = L4->buf((size_t)S * D * 4, CC_DEV);
        CcBuf *by0 = inpl ? bh0 : L4->buf((size_t)S * D * 4, CC_DEV);
        CcBuf *by1 = inpl ? bh1 : L4->buf((size_t)S * D * 4, CC_DEV);
        CcEw ew = {CC_EW_LOOPGATE, S * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        int ok0 = up_ok && L4->begin() && L4->matmul(tf, bz, 0, blf, 0, S) && L4->matmul(tg, bz, 0, blg, 0, S) &&
                  L4->ew(by0, blf, blg, bh0, bm, &ew) && L4->submit(1);
        int ok1 = up_ok && L4->begin() && L4->ink2_loopgate(tf, tg, bz, bh1, bm, by1, S) && L4->submit(1);
        char what[96]; snprintf(what, sizeof what, "loopgate-bits S=%d inplace=%d", S, inpl);
        check_bits(down(by0, 0, (size_t)S * D), down(by1, 0, (size_t)S * D), ok0 && ok1, what);
        coli_cuda_tensor_free(tf); coli_cuda_tensor_free(tg);
        L4->free(bz); L4->free(bh0); L4->free(bh1); L4->free(bm); L4->free(blf); L4->free(blg);
        if (!inpl) { L4->free(by0); L4->free(by1); }
    }
    /* 2. sconv_fused / sconv_pf (S=1, 64, 512; post=0, 1, 2; check the output and the ring) */
    for (int tc = 0; tc < 4; tc++) {
        int S = tc == 0 ? 1 : tc == 1 ? 64 : 512, C = tc == 1 ? 1024 : 2304, CK = 4, post = tc == 0 ? 1 : tc == 1 ? 0 : tc == 2 ? 1 : 2;
        int maxb = 8, B = 3; float fc = sqrtf((float)(CK + 1));
        std::vector<float> x = fvec((size_t)S * C, 1.f), w = fvec((size_t)C * CK, 0.5f);
        std::vector<float> ring = fvec((size_t)C * (CK - 1), 1.f), res = fvec((size_t)S * C, 1.f);
        CcBuf *bx0 = upf(x), *bx1 = upf(x), *bw = upf(w), *br0 = upf(ring), *br1 = upf(ring), *bres = upf(res);
        CcBuf *by0 = L4->buf((size_t)S * C * 4, CC_DEV), *by1 = L4->buf((size_t)S * C * 4, CC_DEV);
        CcBuf *bblk0 = L4->buf((size_t)S * maxb * C * 4, CC_DEV), *bblk1 = L4->buf((size_t)S * maxb * C * 4, CC_DEV);
        CcSconv sc = {0, S, C, CK, 0, C, 0, 0, 0, 1.f}, dv = {2, 0, 0, 0, 0, 0, 0, 0, S * C, fc};
        CcEw add = {CC_EW_ADD, S * C, C, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        std::vector<CcRegion> rg(S);
        for (int s = 0; s < S; s++) rg[s] = {(size_t)(s * maxb + B) * C, (size_t)s * C, (size_t)C};
        int ok0 = L4->begin() && L4->sconv(bx0, bw, br0, &sc) && L4->sconv(bx0, NULL, NULL, &dv) &&
                  (post == 0 ? L4->copy(by0, 0, bx0, 0, (size_t)S * C)
                             : post == 1 ? L4->ew(by0, bres, bx0, NULL, NULL, &add)
                                         : (L4->copy_regions(bblk0, bres, rg.data(), S) && L4->copy(by0, 0, bx0, 0, (size_t)S * C))) &&
                  L4->submit(1);
        CcSconvFused sf = {S, C, CK, 0, C, 0, 0, 0, C, 0, C, B * C, maxb * C, post, fc};
        int ok1 = L4->begin() && L4->ink2_sconv_fused(bx1, bw, br1, by1, post ? bres : NULL, post == 2 ? bblk1 : NULL, &sf) && L4->submit(1);
        char what[96]; snprintf(what, sizeof what, "sconv-bits S=%d C=%d post=%d", S, C, post);
        check_bits(down(by0, 0, (size_t)S * C), down(by1, 0, (size_t)S * C), ok0 && ok1, what);
        snprintf(what, sizeof what, "sconv-ring-bits S=%d post=%d", S, post);
        check_bits(down(br0, 0, ring.size()), down(br1, 0, ring.size()), ok0 && ok1, what);
        if (post == 2) check_bits(down(bblk0, 0, (size_t)S * maxb * C), down(bblk1, 0, (size_t)S * maxb * C), ok0 && ok1, "sconv-blk-bits");
        L4->free(bx0); L4->free(bx1); L4->free(bw); L4->free(br0); L4->free(br1); L4->free(bres);
        L4->free(by0); L4->free(by1); L4->free(bblk0); L4->free(bblk1);
    }
    /* 3. dconv_pf (S=512, KV=8, hd=128, K=4; check the output and the ring) */
    {
        int S = 512, KV = 8, hd = 128, C = KV * hd, K = 4; float fc = sqrtf((float)(2 * K + 1));
        std::vector<float> x = fvec((size_t)S * C, 1.f), dyn = fvec((size_t)S * KV * K, 0.5f);
        std::vector<float> st = fvec((size_t)K * C, 0.5f), ring = fvec((size_t)C * (K - 1), 1.f);
        CcBuf *bx0 = upf(x), *bx1 = upf(x), *bd = upf(dyn), *bst = upf(st), *br0 = upf(ring), *br1 = upf(ring);
        CcBuf *by1 = L4->buf((size_t)S * C * 4, CC_DEV);
        CcInk2Dconv p = {S, C, K, hd, 0, C, 0, KV * K, 0, 0, fc};
        int ok0 = L4->begin() && L4->ink2_dconv(bx0, bd, bst, br0, &p) && L4->submit(1);
        int ok1 = L4->begin() && L4->ink2_dconv_pf(bx1, bd, bst, br1, by1, &p) && L4->submit(1);
        check_bits(down(bx0, 0, (size_t)S * C), down(by1, 0, (size_t)S * C), ok0 && ok1, "dconv-pf-bits S=512");
        check_bits(down(br0, 0, ring.size()), down(br1, 0, ring.size()), ok0 && ok1, "dconv-pf-ring-bits S=512");
        L4->free(bx0); L4->free(bx1); L4->free(bd); L4->free(bst); L4->free(br0); L4->free(br1); L4->free(by1);
    }
    /* 4. kv_scatter (S=513 crossing cap=1024 wrapped ring) */
    {
        int S = 513, KV = 8, hd = 128, kvo = KV * hd, cap = 1024, pb = 800, vs = S * kvo;
        std::vector<float> kvs = fvec((size_t)2 * vs, 1.f);
        CcBuf *bkvs = upf(kvs);
        CcBuf *bk0 = L4->buf((size_t)KV * cap * hd * 4, CC_DEV), *bv0 = L4->buf((size_t)KV * cap * hd * 4, CC_DEV);
        CcBuf *bk1 = L4->buf((size_t)KV * cap * hd * 4, CC_DEV), *bv1 = L4->buf((size_t)KV * cap * hd * 4, CC_DEV);
        std::vector<CcRegion> rk((size_t)S * KV), rv((size_t)S * KV);
        for (int s = 0; s < S; s++) for (int h = 0; h < KV; h++) {
            size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
            rk[(size_t)s * KV + h] = {dst, src, (size_t)hd};
            rv[(size_t)s * KV + h] = {dst, (size_t)vs + src, (size_t)hd};
        }
        int ok0 = L4->begin() && L4->copy_regions(bk0, bkvs, rk.data(), S * KV) && L4->copy_regions(bv0, bkvs, rv.data(), S * KV) && L4->submit(1);
        CcInk2KvScatter ks = {S, KV, hd, pb, cap, 0, vs, kvo};
        int ok1 = L4->begin() && L4->ink2_kv_scatter(bk1, bv1, bkvs, &ks) && L4->submit(1);
        check_bits(down(bk0, 0, (size_t)KV * cap * hd), down(bk1, 0, (size_t)KV * cap * hd), ok0 && ok1, "kv-scatter-K-bits");
        check_bits(down(bv0, 0, (size_t)KV * cap * hd), down(bv1, 0, (size_t)KV * cap * hd), ok0 && ok1, "kv-scatter-V-bits");
        L4->free(bkvs); L4->free(bk0); L4->free(bv0); L4->free(bk1); L4->free(bv1);
    }
    /* 5. norm_multi (count=3 weighted, count=2 NOW contiguous y_stride=2*D, count=1 final+div_fc) */
    {
        int S = 4, D = 2304; float eps = 1e-6f;
        std::vector<float> x0 = fvec((size_t)S * D, 2.f), x1 = fvec((size_t)S * D, 2.f), x2 = fvec((size_t)S * D, 2.f);
        std::vector<float> w = fvec((size_t)3 * D, 1.f);
        CcBuf *bx0 = upf(x0), *bx1 = upf(x1), *bx2 = upf(x2), *bw = upf(w);
        CcBuf *ya0 = L4->buf((size_t)S * D * 4, CC_DEV), *ya1 = L4->buf((size_t)S * D * 4, CC_DEV), *ya2 = L4->buf((size_t)S * D * 4, CC_DEV);
        CcBuf *yb0 = L4->buf((size_t)S * D * 4, CC_DEV), *yb1 = L4->buf((size_t)S * D * 4, CC_DEV), *yb2 = L4->buf((size_t)S * D * 4, CC_DEV);
        CcNorm n0 = {S, D, 1, 0, D, D, 0, D, D, 0, 0, 0, eps, 1.f};
        CcNorm n1 = {S, D, 1, 0, D, D, 0, D, D, D, 0, 0, eps, 1.f};
        CcNorm n2 = {S, D, 1, 0, D, D, 0, D, D, 2 * D, 0, 0, eps, 1.f};
        int ok0 = L4->begin() && L4->norm(bx0, bw, ya0, &n0) && L4->norm(bx1, bw, ya1, &n1) && L4->norm(bx2, bw, ya2, &n2) && L4->submit(1);
        CcInk2NormMulti nm3 = {S, D, 3, 0, 0, 0, {0, D, 2 * D}, eps, 1.f};
        int ok1 = L4->begin() && L4->ink2_norm_multi(bx0, bx1, bx2, bw, yb0, yb1, yb2, &nm3) && L4->submit(1);
        check_bits(down(ya0, 0, (size_t)S * D), down(yb0, 0, (size_t)S * D), ok0 && ok1, "norm3-y0-bits");
        check_bits(down(ya1, 0, (size_t)S * D), down(yb1, 0, (size_t)S * D), ok0 && ok1, "norm3-y1-bits");
        check_bits(down(ya2, 0, (size_t)S * D), down(yb2, 0, (size_t)S * D), ok0 && ok1, "norm3-y2-bits");
        /* count=2 NOW contiguous */
        CcBuf *hc0 = L4->buf((size_t)S * 2 * D * 4, CC_DEV), *hc1 = L4->buf((size_t)S * 2 * D * 4, CC_DEV);
        CcNorm nh = {S, D, 1, 0, D, D, 0, 2 * D, D, 0, 0, CC_NORM_NOW, eps, 1.f};
        CcNorm nm = {S, D, 1, 0, D, D, D, 2 * D, D, 0, 0, CC_NORM_NOW, eps, 1.f};
        int ok2 = L4->begin() && L4->norm(bx0, bw, hc0, &nh) && L4->norm(bx1, bw, hc0, &nm) && L4->submit(1);
        CcInk2NormMulti nm2 = {S, D, 2, CC_NORM_NOW, 0, 2 * D, {0, 0, 0}, eps, 1.f};
        int ok3 = L4->begin() && L4->ink2_norm_multi(bx0, bx1, NULL, bw, hc1, NULL, NULL, &nm2) && L4->submit(1);
        check_bits(down(hc0, 0, (size_t)S * 2 * D), down(hc1, 0, (size_t)S * 2 * D), ok2 && ok3, "norm2-now-bits");
        /* count=1 final + div_fc */
        CcNorm nf = {1, D, 1, (S - 1) * D, D, D, 0, D, D, 0, 0, 0, eps, 1.f};
        CcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, D, 18.f};
        int ok4 = L4->begin() && L4->norm(bx0, bw, ya0, &nf) && L4->sconv(ya0, NULL, NULL, &dv) && L4->submit(1);
        CcInk2NormMulti nm1 = {1, D, 1, 0, (S - 1) * D, 0, {0, 0, 0}, eps, 18.f};
        int ok5 = L4->begin() && L4->ink2_norm_multi(bx0, NULL, NULL, bw, yb0, NULL, NULL, &nm1) && L4->submit(1);
        check_bits(down(ya0, 0, D), down(yb0, 0, D), ok4 && ok5, "norm1-div-bits");
        L4->free(bx0); L4->free(bx1); L4->free(bx2); L4->free(bw);
        L4->free(ya0); L4->free(ya1); L4->free(ya2); L4->free(yb0); L4->free(yb1); L4->free(yb2); L4->free(hc0); L4->free(hc1);
    }
    /* 6. qkrv_prep (S=1, and S=17 odd: a partial half-warp R block) */
    for (int S : {1, 17}) {
        int H = 24, KV = 8, hd = 128, dr = 16, kvo = KV * hd, vs = S * kvo;
        std::vector<float> q = fvec((size_t)S * H * hd, 3.f), r = fvec((size_t)S * H * dr, 3.f);
        std::vector<float> kvs = fvec((size_t)2 * vs, 3.f), prm = fvec((size_t)H * (hd + dr), 1.5f);
        CcBuf *bq0 = upf(q), *bq1 = upf(q), *br0 = upf(r), *br1 = upf(r), *bk0 = upf(kvs), *bk1 = upf(kvs), *bp = upf(prm);
        CcInk2Clip qc = {S * H, hd, H, 0, H * hd, 1, 0, 11.3f};
        CcInk2Clip rc = {S * H, dr, H, 0, H * dr, 1, H * hd, 4.0f};
        CcInk2Clip kc = {S * KV, hd, KV, 0, kvo, 0, 0, 11.3f};
        CcNorm vn = {S * KV, hd, KV, vs, kvo, hd, vs, kvo, hd, 0, 0, 2, 1e-6f, 1.f};
        int ok0 = L4->begin() && L4->ink2_clip(bq0, bp, &qc) && L4->ink2_clip(br0, bp, &rc) &&
                  L4->ink2_clip(bk0, NULL, &kc) && L4->norm(bk0, bp, bk0, &vn) && L4->submit(1);
        CcInk2QkrvPrep qp = {S, H, KV, hd, dr, 0, H * hd, 0, H * dr, 0, vs, kvo, 0, H * hd, 11.3f, 4.0f, 1e-6f};
        int ok1 = L4->begin() && L4->ink2_qkrv_prep(bq1, br1, bk1, bp, &qp) && L4->submit(1);
        char what[96];
        snprintf(what, sizeof what, "qkrv-Q-bits S=%d", S); check_bits(down(bq0, 0, q.size()), down(bq1, 0, q.size()), ok0 && ok1, what);
        snprintf(what, sizeof what, "qkrv-R-bits S=%d", S); check_bits(down(br0, 0, r.size()), down(br1, 0, r.size()), ok0 && ok1, what);
        snprintf(what, sizeof what, "qkrv-KV-bits S=%d", S); check_bits(down(bk0, 0, kvs.size()), down(bk1, 0, kvs.size()), ok0 && ok1, what);
        L4->free(bq0); L4->free(bq1); L4->free(br0); L4->free(br1); L4->free(bk0); L4->free(bk1); L4->free(bp);
    }
    /* 7. mix_multi (NQ=3 nb=8, NQ=4 nb=4) */
    for (int tc = 0; tc < 2; tc++) {
        int S = 3, D = 2304, nq = tc == 0 ? 3 : 4, nb = tc == 0 ? 8 : 4, maxb = 10;
        float eps = 1e-6f, scale = 1.f / sqrtf((float)D);
        std::vector<float> x = fvec((size_t)S * D, 2.f), blk = fvec((size_t)S * maxb * D, 2.f), prm = fvec((size_t)nq * D, 1.f);
        CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
        CcBuf *ya[4] = {}, *yb[4] = {};
        for (int q = 0; q < nq; q++) { ya[q] = L4->buf((size_t)S * D * 4, CC_DEV); yb[q] = L4->buf((size_t)S * D * 4, CC_DEV); }
        int ok0 = L4->begin();
        for (int q = 0; q < nq && ok0; q++) {
            CcInk2Mix mp = {S, D, nb, 0, D, 0, maxb * D, q * D, 0, D, eps, scale};
            ok0 = L4->ink2_mix(bx, bb, bp, ya[q], &mp);
        }
        ok0 = ok0 && L4->submit(1);
        CcInk2MixMulti mm = {S, D, nb, nq, 0, D, 0, maxb * D, 0, D, eps, scale};
        int ok1 = L4->begin() && L4->ink2_mix_multi(bx, bb, bp, yb[0], yb[1], yb[2], yb[3], &mm) && L4->submit(1);
        for (int q = 0; q < nq; q++) {
            char what[96]; snprintf(what, sizeof what, "mix%d-nb%d-q%d-bits", nq, nb, q);
            check_bits(down(ya[q], 0, (size_t)S * D), down(yb[q], 0, (size_t)S * D), ok0 && ok1, what);
            L4->free(ya[q]); L4->free(yb[q]);
        }
        L4->free(bx); L4->free(bb); L4->free(bp);
    }
    /* 8. relattn_gated (S=1 split, S=64 MT=4, S=513 MT=16) */
    for (int tc = 0; tc < 3; tc++) {
        int S = tc == 0 ? 1 : tc == 1 ? 64 : 513, pb = tc == 0 ? 1500 : tc == 1 ? 0 : 1024;
        int win = tc == 2 ? 1024 : 0, cap = win ? 1024 : pb + S + 8, H = 24, KV = 8, hd = 128, dr = 16, kvd = KV * hd, ext = 1024;
        std::vector<float> q = fvec((size_t)S * H * hd, 1.f), kt = fvec((size_t)(pb + S) * kvd, 1.f), vt = fvec((size_t)(pb + S) * kvd, 1.f);
        std::vector<float> r = fvec((size_t)S * H * dr, 0.5f), relp = fvec((size_t)dr * ext, 0.5f);
        std::vector<float> gt = fvec((size_t)S * H * hd, 2.f), tb((size_t)S + 8 + (size_t)S * H, 1.2f);
        std::vector<float> kr((size_t)KV * cap * hd), vr((size_t)KV * cap * hd), scr((size_t)2 * S * kvd);
        for (int t = 0; t < pb; t++) for (int h = 0; h < KV; h++) {
            memcpy(&kr[((size_t)h * cap + t % cap) * hd], &kt[(size_t)t * kvd + h * hd], hd * 4);
            memcpy(&vr[((size_t)h * cap + t % cap) * hd], &vt[(size_t)t * kvd + h * hd], hd * 4);
        }
        memcpy(&scr[0], &kt[(size_t)pb * kvd], (size_t)S * kvd * 4);
        memcpy(&scr[(size_t)S * kvd], &vt[(size_t)pb * kvd], (size_t)S * kvd * 4);
        CcBuf *bq = upf(q), *bk = upf(kr), *bv = upf(vr), *bs = upf(scr), *brr = upf(r), *bp = upf(relp), *bt = upf(tb), *bgt = upf(gt);
        CcBuf *bo0 = L4->buf((size_t)S * H * hd * 4, CC_DEV), *bo1 = L4->buf((size_t)S * H * hd * 4, CC_DEV);
        CcRelAttn a = {S, H, KV, hd, pb, cap, win, ext, dr, 0, H * hd, 0, H * hd, 0, 0, 0, S * kvd, kvd, 0, H * dr, 0, 0,
                       1.f / sqrtf((float)hd), 1, S + 8};
        CcEw sig = {CC_EW_SIGMUL, S * H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        int ok0 = L4->begin() && L4->relattn(bq, bk, bv, bo0, bs, brr, bp, bt, &a) && L4->ew(bo0, bo0, bgt, NULL, NULL, &sig) && L4->submit(1);
        int ok1 = L4->begin() && L4->relattn_gated(bq, bk, bv, bo1, bs, brr, bp, bt, bgt, &a) && L4->submit(1);
        char what[96]; snprintf(what, sizeof what, "relattn-gated-bits S=%d win=%d", S, win);
        check_bits(down(bo0, 0, (size_t)S * H * hd), down(bo1, 0, (size_t)S * H * hd), ok0 && ok1, what);
        CcBuf *all[] = {bq, bk, bv, bs, brr, bp, bt, bgt, bo0, bo1};
        for (CcBuf *b : all) L4->free(b);
    }
}

static void test_mix_route_bits(void) {
    const int D = 2304;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);
    /* 1. mix_2304 (S in {1, 4, 64}, nb in {1..4}, non-zero offsets, explicit -0.0f edge case) */
    for (int S : {1, 4, 64}) {
        for (int nb = 1; nb <= 4; nb++) {
            const int maxb = 4, xo = (S == 1 ? 0 : 3), bo = (S == 1 ? 0 : 5), yo = (S == 1 ? 0 : 2);
            std::vector<float> x = fvec((size_t)xo + (size_t)S * D, 2.f);
            std::vector<float> blk = fvec((size_t)bo + (size_t)S * maxb * D, 2.f);
            std::vector<float> prm = fvec((size_t)D, 1.f);
            if (S == 1 && nb == 1) { x[0] = -0.0f; blk[0] = -0.0f; x[256] = 0.0f; blk[256] = -0.0f; }
            CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
            CcBuf *by0 = L4->buf(((size_t)yo + (size_t)S * D) * 4, CC_DEV);
            CcBuf *by1 = L4->buf(((size_t)yo + (size_t)S * D) * 4, CC_DEV);
            CcInk2Mix mp = {S, D, nb, xo, D, bo, maxb * D, 0, yo, D, mix_eps, scale};
            setenv("COLI_CUDA_INK2_MIX_FAST", "0", 1);
            int ok0 = L4->begin() && L4->ink2_mix(bx, bb, bp, by0, &mp) && L4->submit(1);
            setenv("COLI_CUDA_INK2_MIX_FAST", "1", 1);
            int ok1 = L4->begin() && L4->ink2_mix(bx, bb, bp, by1, &mp) && L4->submit(1);
            char what[96]; snprintf(what, sizeof what, "mix2304-bits S=%d nb=%d", S, nb);
            check_bits(down(by0, yo, (size_t)S * D), down(by1, yo, (size_t)S * D), ok0 && ok1, what);
            L4->free(bx); L4->free(bb); L4->free(bp); L4->free(by0); L4->free(by1);
        }
    }
    /* 2. mix_multi (NQ in {3,4}, S in {1, 4, 64}, nb in {1, 2, 4, 8} covering grid=(S,NQ) and NE=2/5/10) */
    for (int S : {1, 4, 64}) {
        for (int nq : {3, 4}) {
            const int nbs[] = {1, 2, 4, 8};
            for (int nb : nbs) {
                if (S == 4 && nb == 2) continue;
                const int maxb = 10;
                std::vector<float> x = fvec((size_t)S * D, 2.f), blk = fvec((size_t)S * maxb * D, 2.f), prm = fvec((size_t)nq * D, 1.f);
                CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
                CcBuf *ya[4] = {}, *yb[4] = {};
                for (int q = 0; q < nq; q++) { ya[q] = L4->buf((size_t)S * D * 4, CC_DEV); yb[q] = L4->buf((size_t)S * D * 4, CC_DEV); }
                setenv("COLI_CUDA_INK2_MIX_FAST", "0", 1);
                int ok0 = L4->begin();
                for (int q = 0; q < nq && ok0; q++) {
                    CcInk2Mix mp = {S, D, nb, 0, D, 0, maxb * D, q * D, 0, D, mix_eps, scale};
                    ok0 = L4->ink2_mix(bx, bb, bp, ya[q], &mp);
                }
                ok0 = ok0 && L4->submit(1);
                setenv("COLI_CUDA_INK2_MIX_FAST", "1", 1);
                CcInk2MixMulti mm = {S, D, nb, nq, 0, D, 0, maxb * D, 0, D, mix_eps, scale};
                int ok1 = L4->begin() && L4->ink2_mix_multi(bx, bb, bp, yb[0], yb[1], yb[2], yb[3], &mm) && L4->submit(1);
                int all_same = ok0 && ok1;
                size_t diffs = 0;
                for (int q = 0; q < nq; q++) {
                    auto a = down(ya[q], 0, (size_t)S * D), b = down(yb[q], 0, (size_t)S * D);
                    if (memcmp(a.data(), b.data(), a.size() * 4)) { diffs++; all_same = 0; }
                    L4->free(ya[q]); L4->free(yb[q]);
                }
                printf("  %s mixmulti-bits S=%d NQ=%d nb=%d: %zu q-diffs\n", all_same ? "ok  " : "FAIL", S, nq, nb, diffs);
                if (!all_same) fails++;
                L4->free(bx); L4->free(bb); L4->free(bp);
            }
        }
    }
    /* 3. mix_norm (single S=1/64, nb=1..4, div_fc=1 & 18, mix_eps != norm_eps, non-zero row offset) & mix_multi_norm (NQ=3) */
    for (int S : {1, 64}) {
        const int maxb = 4, nb = (S == 1 ? 4 : 3);
        const float div_fc = (S == 1 ? 18.f : 1.f);
        std::vector<float> x = fvec((size_t)S * D, 2.f), blk = fvec((size_t)S * maxb * D, 2.f), prm = fvec((size_t)6 * D, 1.2f);
        CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
        CcBuf *bhq = L4->buf((size_t)S * D * 4, CC_DEV), *by0 = L4->buf((size_t)S * D * 4, CC_DEV), *by1 = L4->buf((size_t)S * D * 4, CC_DEV);
        CcInk2Mix mp = {S, D, nb, 0, D, 0, maxb * D, 0, 0, D, mix_eps, scale};
        CcInk2NormMulti nm = {S, D, 1, 0, 0, 0, {D, 0, 0}, norm_eps, div_fc};
        setenv("COLI_CUDA_INK2_MIX_FAST", "0", 1);
        int ok0 = L4->begin() && L4->ink2_mix(bx, bb, bp, bhq, &mp) && L4->ink2_norm_multi(bhq, NULL, NULL, bp, by0, NULL, NULL, &nm) && L4->submit(1);
        setenv("COLI_CUDA_INK2_MIX_FAST", "1", 1);
        int ok1 = L4->begin() && L4->ink2_mix_norm(bx, bb, bp, by1, &mp, D, norm_eps, div_fc) && L4->submit(1);
        char what[96]; snprintf(what, sizeof what, "mix-norm-bits S=%d nb=%d div=%g", S, nb, div_fc);
        check_bits(down(by0, 0, (size_t)S * D), down(by1, 0, (size_t)S * D), ok0 && ok1, what);
        /* multi<3> mix+norm */
        if (S == 1) {
            CcBuf *mh[3], *ya[3], *yb[3];
            for (int q = 0; q < 3; q++) { mh[q] = L4->buf((size_t)S * D * 4, CC_DEV); ya[q] = L4->buf((size_t)S * D * 4, CC_DEV); yb[q] = L4->buf((size_t)S * D * 4, CC_DEV); }
            setenv("COLI_CUDA_INK2_MIX_FAST", "0", 1);
            int m0 = L4->begin();
            for (int q = 0; q < 3 && m0; q++) {
                CcInk2Mix mq = {S, D, nb, 0, D, 0, maxb * D, q * D, 0, D, mix_eps, scale};
                m0 = L4->ink2_mix(bx, bb, bp, mh[q], &mq);
            }
            CcInk2NormMulti nm3 = {S, D, 3, 0, 0, 0, {3 * D, 4 * D, 5 * D}, norm_eps, 1.f};
            m0 = m0 && L4->ink2_norm_multi(mh[0], mh[1], mh[2], bp, ya[0], ya[1], ya[2], &nm3) && L4->submit(1);
            setenv("COLI_CUDA_INK2_MIX_FAST", "1", 1);
            CcInk2MixMulti mm = {S, D, nb, 3, 0, D, 0, maxb * D, 0, D, mix_eps, scale};
            int m1 = L4->begin() && L4->ink2_mix_multi_norm(bx, bb, bp, yb[0], yb[1], yb[2], &mm, 3 * D, 4 * D, 5 * D, norm_eps) && L4->submit(1);
            for (int q = 0; q < 3; q++) {
                snprintf(what, sizeof what, "mix-multi3-norm-q%d-bits", q);
                check_bits(down(ya[q], 0, (size_t)S * D), down(yb[q], 0, (size_t)S * D), m0 && m1, what);
                L4->free(mh[q]); L4->free(ya[q]); L4->free(yb[q]);
            }
        }
        L4->free(bx); L4->free(bb); L4->free(bp); L4->free(bhq); L4->free(by0); L4->free(by1);
    }
    /* 4. route_128 (S=4: row 0 random, row 1 exact ties across lanes/groups, row 2 partial NaNs, row 3 all-NaN) */
    {
        const int S = 4, E = 128, K = 8;
        std::vector<float> lg = fvec((size_t)S * E, 3.f), bias = fvec((size_t)E, 0.5f);
        /* row 1: force identical scores on experts 7, 39, 71, 103, 12, 44, 76, 108, 127 */
        for (int e = 0; e < E; e++) lg[1 * E + e] = -5.f;
        for (int e : {7, 39, 71, 103, 12, 44, 76, 108, 127}) { lg[1 * E + e] = 1.0f; bias[e] = 0.25f; }
        /* row 2: partial NaNs (leave only 5 finite experts) */
        for (int e = 0; e < E; e++) if (e % 25 != 0) lg[2 * E + e] = NAN;
        /* row 3: all-NaN */
        for (int e = 0; e < E; e++) lg[3 * E + e] = NAN;
        CcBuf *bl = upf(lg), *bb = upf(bias);
        CcBuf *bi0 = L4->buf((size_t)S * K * 4, CC_DEV), *bw0 = L4->buf((size_t)S * K * 4, CC_DEV);
        CcBuf *bi1 = L4->buf((size_t)S * K * 4, CC_DEV), *bw1 = L4->buf((size_t)S * K * 4, CC_DEV);
        CcRoute rp = {S, E, K, 1, 0, E, 0, 1, 0, K, 0, K, 1, 1, 1, 1.f, 2.5f, 0.f};
        int ok0 = L4->begin() && L4->route(bl, bb, bi0, bw0, &rp) && L4->submit(1);
        int ok1 = L4->begin() && L4->ink2_route_128(bl, bb, bi1, bw1, &rp) && L4->submit(1);
        check_bits(down(bi0, 0, (size_t)S * K), down(bi1, 0, (size_t)S * K), ok0 && ok1, "route128-ids-bits");
        check_bits(down(bw0, 0, (size_t)S * K), down(bw1, 0, (size_t)S * K), ok0 && ok1, "route128-w-bits");
        L4->free(bl); L4->free(bb); L4->free(bi0); L4->free(bw0); L4->free(bi1); L4->free(bw1);
    }
}

static void test_dec_row_bits(void) {
    const int caps = L4->ink2_caps ? L4->ink2_caps() : 0;
    if (!(caps & CC_INK2_L4_DEC_ROW)) { printf("  FAIL CC_INK2_L4_DEC_ROW not set (caps=%d)\n", caps); fails++; return; }
    if (L4->ink2_prewarm) L4->ink2_prewarm(64, 8, 2304, 1152, 128, 24, 128, 4096);
    const int D = 2304, H = 24, KV = 8, hd = 128, dr = 16, kvd = KV * hd, ext = 1024;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);

    auto make_q8 = [&](int I, int O) -> ColiCudaTensor * {
        const size_t rb = (size_t)(I / 32) * 34;
        std::vector<uint8_t> w((size_t)O * rb);
        for (size_t k = 0; k < w.size(); k++) w[k] = (uint8_t)(rnd() & 255);
        for (int o = 0; o < O; o++) for (size_t b = 0; b + 34 <= rb; b += 34) {
            w[(size_t)o * rb + b] = 0x00;
            w[(size_t)o * rb + b + 1] = (uint8_t)(0x24 + (rnd() % 3));
        }
        ColiCudaTensor *t = NULL;
        if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 108, I, O, 0)) { printf("  FAIL q8 upload\n"); fails++; }
        return t;
    };

    /* 1. cc_ink2_relattn_s1 (dec1_1head_k<true/false>, dec_gqa3_slab + join_warp, pos_dev, nc_grid > nc_live, ctx_q8 -> O_proj preq) */
    ColiCudaTensor *to = make_q8(H * hd, D);
    struct RCase { int pos, win, cap, sink, gate, use_pdev, nc_grid; const char *tag; };
    const RCase rcases[] = {
        {    0, 1024,  1024, 1, 1, 0,  0, "dec1-slide-pos0"},
        {   63, 1024,  1024, 1, 1, 0,  0, "dec1-slide-pos63"},
        {   64, 1024,  1024, 0, 0, 0,  0, "dec1-slide-nosink-nogate"},
        {  127, 1024,  1024, 1, 1, 1,  1, "dec1-slide-pos127-pdev"},
        {    0,    0,   256, 1, 1, 0,  0, "dec1-glob-pos0"},
        {   63,    0,   256, 1, 1, 0,  0, "dec1-glob-pos63"},
        {  127,    0,   256, 1, 1, 1,  1, "dec1-glob-pos127-pdev"},
        {  128,    0,   256, 1, 1, 0,  0, "v2-glob-pos128"},
        {  300,    0,  1024, 1, 1, 1,  8, "v2-glob-pos300-pdev-nc8"},
        { 1500, 1024,  1024, 1, 1, 1,  8, "v2-slide-pos1500-wrap-pdev"},
        { 1500,    0,  1600, 1, 1, 1, 32, "v2-glob-pos1500-pdev-nc32"},
        { 4095,    0,  4100, 1, 1, 0,  0, "v2-glob-pos4095"},
    };
    for (const auto &rc : rcases) {
        const int S = 1, soff = 8;
        std::vector<float> q = fvec((size_t)H * hd, 1.f), r = fvec((size_t)H * dr, 0.5f);
        std::vector<float> relp = fvec((size_t)dr * ext, 0.5f), gt = fvec((size_t)H * hd, 2.f);
        std::vector<float> tb((size_t)soff + (size_t)H, 1.2f);
        for (int h = 0; h < H; h++) tb[soff + h] = frnd() * 3.f;
        tb[0] = 1.f + (rnd() % 1000) / 2000.f;
        std::vector<float> kr((size_t)KV * rc.cap * hd), vr((size_t)KV * rc.cap * hd), scr((size_t)2 * kvd);
        for (auto &v : kr) v = frnd();
        for (auto &v : vr) v = frnd();
        for (auto &v : scr) v = frnd();
        CcBuf *bq = upf(q), *bk = upf(kr), *bv = upf(vr), *bs = upf(scr), *brr = upf(r), *bp = upf(relp), *bt = upf(tb), *bgt = upf(gt);
        CcBuf *bo0 = L4->buf((size_t)H * hd * 4, CC_DEV), *bo1 = L4->buf((size_t)H * hd * 4, CC_DEV);
        CcBuf *bq8 = L4->buf(8192, CC_DEV), *ba0 = L4->buf((size_t)D * 4, CC_DEV), *ba1 = L4->buf((size_t)D * 4, CC_DEV);
        CcBuf *bpdev = NULL;
        if (rc.use_pdev) {
            bpdev = L4->buf(16, CC_DEV);
            int pval = rc.pos;
            L4->begin(); L4->write(bpdev, 0, &pval, 4); L4->submit(1);
        }
        CcRelAttn a = {S, H, KV, hd, rc.pos, rc.cap, rc.win, ext, dr, 0, H * hd, 0, H * hd, 0, 0, 0, kvd, kvd,
                       0, H * dr, 0, 0, 1.f / sqrtf((float)hd), rc.sink, rc.sink ? soff : 0};
        CcRelAttn a_cand = a;
        if (rc.use_pdev) a_cand.pos_base = 0;   /* show that the kernel reads *pos_dev, not p.pos_base */
        setenv("COLI_CUDA_RELATTN_FAST", "0", 1);
        CcEw sig = {CC_EW_SIGMUL, H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        int ok0 = L4->begin() && L4->relattn(bq, bk, bv, bo0, bs, brr, bp, bt, &a) &&
                  (!rc.gate || L4->ew(bo0, bo0, bgt, NULL, NULL, &sig)) &&
                  L4->matmul(to, bo0, 0, ba0, 0, 1) && L4->submit(1);
        setenv("COLI_CUDA_RELATTN_FAST", "1", 1);
        const int fsplit = rc.use_pdev ? (rc.nc_grid > 1 ? 1 : (rc.win > 0 ? 1 : 0)) : -1;
        int r_s1 = 0;
        int ok1 = L4->begin() &&
                  ((r_s1 = L4->ink2_relattn_s1(bq, bk, bv, bo1, bq8, bs, brr, bp, bt, rc.gate ? bgt : NULL, bpdev, &a_cand, fsplit, rc.nc_grid)) == 1) &&
                  (L4->ink2_q8_s1_preq(to, bq8, ba1) == 1) && L4->submit(1);
        if (r_s1 == -1) {   /* the fused GQA-3 decode attention is sm_89's (fast_gqa3): another card declines it for the plain one */
            L4->submit(1);
            printf("  skip %s: the fused decode attention is declined on this card\n", rc.tag);
        } else {
            char what[96];
            snprintf(what, sizeof what, "%s-ctx", rc.tag);
            check_bits(down(bo0, 0, (size_t)H * hd), down(bo1, 0, (size_t)H * hd), ok0 && ok1, what);
            snprintf(what, sizeof what, "%s-oproj-preq", rc.tag);
            check_bits(down(ba0, 0, (size_t)D), down(ba1, 0, (size_t)D), ok0 && ok1, what);
        }
        CcBuf *all[] = {bq, bk, bv, bs, brr, bp, bt, bgt, bo0, bo1, bq8, ba0, ba1, bpdev};
        for (CcBuf *b : all) if (b) L4->free(b);
    }

    /* 2. cc_ink2_mix_norm_q8, cc_ink2_mix_multi_norm_q8, cc_ink2_norm_multi_q8 -> cc_ink2_q8_s1_preq & cc_ink2_qkrvag_s1_preq */
    {
        const int O5[5] = {3072, 1024, 1024, 384, 3072};
        ColiCudaTensor *t5[5];
        for (int j = 0; j < 5; j++) t5[j] = make_q8(D, O5[j]);
        std::vector<float> x = fvec(D, 2.f), blk = fvec((size_t)4 * D, 2.f), prm = fvec((size_t)6 * D, 1.2f);
        CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
        CcBuf *bq8 = L4->buf(12288, CC_DEV);
        CcBuf *yn0[3], *yn1[3], *yref[5], *ycnd[5];
        for (int q = 0; q < 3; q++) { yn0[q] = L4->buf((size_t)D * 4, CC_DEV); yn1[q] = L4->buf((size_t)D * 4, CC_DEV); }
        for (int j = 0; j < 5; j++) { yref[j] = L4->buf((size_t)O5[j] * 4, CC_DEV); ycnd[j] = L4->buf((size_t)O5[j] * 4, CC_DEV); }
        CcBuf *ykv0 = L4->buf((size_t)2048 * 4, CC_DEV), *ykv1 = L4->buf((size_t)2048 * 4, CC_DEV);

        /* 2a. mix_norm_q8 (nb=4, div=1) -> 5-mat preq (nmat=1) & single q8 preq (div=18) */
        for (float div_fc : {1.f, 18.f}) {
            CcInk2Mix mp = {1, D, 4, 0, D, 0, 4 * D, 0, 0, D, mix_eps, scale};
            int ok0 = L4->begin() && L4->ink2_mix_norm(bx, bb, bp, yn0[0], &mp, 3 * D, norm_eps, div_fc) &&
                      L4->matmul(t5[0], yn0[0], 0, yref[0], 0, 1) && L4->matmul(t5[1], yn0[0], 0, ykv0, 0, 1) &&
                      L4->matmul(t5[2], yn0[0], 0, ykv0, 1024, 1) && L4->matmul(t5[3], yn0[0], 0, yref[3], 0, 1) &&
                      L4->matmul(t5[4], yn0[0], 0, yref[4], 0, 1) && L4->submit(1);
            int ok1 = L4->begin() && L4->ink2_mix_norm_q8(bx, bb, bp, yn1[0], bq8, &mp, 3 * D, norm_eps, div_fc) &&
                      (div_fc == 1.f ? (L4->ink2_qkrvag_s1_preq(t5[0], t5[1], t5[2], t5[3], t5[4], bq8, 1, ycnd[0], ykv1, 1024, ycnd[3], ycnd[4]) == 1)
                                     : (L4->ink2_q8_s1_preq(t5[0], bq8, ycnd[0]) == 1)) && L4->submit(1);
            char what[96]; snprintf(what, sizeof what, "mix-norm-q8-preq div=%g", div_fc);
            check_bits(down(yref[0], 0, O5[0]), down(ycnd[0], 0, O5[0]), ok0 && ok1, what);
            if (div_fc == 1.f) {
                check_bits(down(ykv0, 0, 2048), down(ykv1, 0, 2048), ok0 && ok1, "mix-norm-q8-5mat-kv");
                check_bits(down(yref[3], 0, O5[3]), down(ycnd[3], 0, O5[3]), ok0 && ok1, "mix-norm-q8-5mat-r");
                check_bits(down(yref[4], 0, O5[4]), down(ycnd[4], 0, O5[4]), ok0 && ok1, "mix-norm-q8-5mat-ag");
            }
        }
        /* 2b. mix_multi_norm_q8 (nq=3, nb=3) -> 5-mat preq (nmat=3) */
        {
            CcInk2MixMulti mm = {1, D, 3, 3, 0, D, 0, 4 * D, 0, D, mix_eps, scale};
            int ok0 = L4->begin() && L4->ink2_mix_multi_norm(bx, bb, bp, yn0[0], yn0[1], yn0[2], &mm, 3 * D, 4 * D, 5 * D, norm_eps) &&
                      L4->matmul(t5[0], yn0[0], 0, yref[0], 0, 1) && L4->matmul(t5[1], yn0[1], 0, ykv0, 0, 1) &&
                      L4->matmul(t5[2], yn0[2], 0, ykv0, 1024, 1) && L4->matmul(t5[3], yn0[0], 0, yref[3], 0, 1) &&
                      L4->matmul(t5[4], yn0[0], 0, yref[4], 0, 1) && L4->submit(1);
            int ok1 = L4->begin() && L4->ink2_mix_multi_norm_q8(bx, bb, bp, yn1[0], yn1[1], yn1[2], bq8, &mm, 3 * D, 4 * D, 5 * D, norm_eps) &&
                      (L4->ink2_qkrvag_s1_preq(t5[0], t5[1], t5[2], t5[3], t5[4], bq8, 3, ycnd[0], ykv1, 1024, ycnd[3], ycnd[4]) == 1) && L4->submit(1);
            check_bits(down(yref[0], 0, O5[0]), down(ycnd[0], 0, O5[0]), ok0 && ok1, "mix3-norm-q8-5mat-q");
            check_bits(down(ykv0, 0, 2048), down(ykv1, 0, 2048), ok0 && ok1, "mix3-norm-q8-5mat-kv");
            check_bits(down(yref[4], 0, O5[4]), down(ycnd[4], 0, O5[4]), ok0 && ok1, "mix3-norm-q8-5mat-ag");
        }
        /* 2c. norm_multi_q8 (count=3 -> 5-mat nmat=3; count=1 div=18 -> q8_s1_preq) */
        {
            std::vector<float> x1 = fvec(D, 2.f), x2 = fvec(D, 2.f);
            CcBuf *bx1 = upf(x1), *bx2 = upf(x2);
            CcInk2NormMulti nm3 = {1, D, 3, 0, 0, 0, {3 * D, 4 * D, 5 * D}, norm_eps, 1.f};
            int ok0 = L4->begin() && L4->ink2_norm_multi(bx, bx1, bx2, bp, yn0[0], yn0[1], yn0[2], &nm3) &&
                      L4->matmul(t5[0], yn0[0], 0, yref[0], 0, 1) && L4->matmul(t5[1], yn0[1], 0, ykv0, 0, 1) &&
                      L4->matmul(t5[2], yn0[2], 0, ykv0, 1024, 1) && L4->matmul(t5[3], yn0[0], 0, yref[3], 0, 1) &&
                      L4->matmul(t5[4], yn0[0], 0, yref[4], 0, 1) && L4->submit(1);
            int ok1 = L4->begin() && L4->ink2_norm_multi_q8(bx, bx1, bx2, bp, yn1[0], yn1[1], yn1[2], bq8, &nm3) &&
                      (L4->ink2_qkrvag_s1_preq(t5[0], t5[1], t5[2], t5[3], t5[4], bq8, 3, ycnd[0], ykv1, 1024, ycnd[3], ycnd[4]) == 1) && L4->submit(1);
            check_bits(down(yref[0], 0, O5[0]), down(ycnd[0], 0, O5[0]), ok0 && ok1, "norm3-q8-5mat-q");
            check_bits(down(ykv0, 0, 2048), down(ykv1, 0, 2048), ok0 && ok1, "norm3-q8-5mat-kv");
            CcInk2NormMulti nm1 = {1, D, 1, 0, 0, 0, {3 * D, 0, 0}, norm_eps, 18.f};
            int ok2 = L4->begin() && L4->ink2_norm_multi(bx, NULL, NULL, bp, yn0[0], NULL, NULL, &nm1) &&
                      L4->matmul(t5[0], yn0[0], 0, yref[0], 0, 1) && L4->submit(1);
            int ok3 = L4->begin() && L4->ink2_norm_multi_q8(bx, NULL, NULL, bp, yn1[0], NULL, NULL, bq8, &nm1) &&
                      (L4->ink2_q8_s1_preq(t5[0], bq8, ycnd[0]) == 1) && L4->submit(1);
            check_bits(down(yref[0], 0, O5[0]), down(ycnd[0], 0, O5[0]), ok2 && ok3, "norm1-q8-div18-preq");
            L4->free(bx1); L4->free(bx2);
        }
        for (int q = 0; q < 3; q++) { L4->free(yn0[q]); L4->free(yn1[q]); }
        for (int j = 0; j < 5; j++) { coli_cuda_tensor_free(t5[j]); L4->free(yref[j]); L4->free(ycnd[j]); }
        L4->free(bx); L4->free(bb); L4->free(bp); L4->free(bq8); L4->free(ykv0); L4->free(ykv1);
    }
    if (getenv("RELATTN_BENCH") && *getenv("RELATTN_BENCH") == '1') {
        auto now_us = []() -> double { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        printf("  --- relattn S=1 bench (dev vs fast vs fast+v2; cold-DRAM rotated >=192 MiB!) ---\n");
        struct BCase { int pos, win, cap, nbuf, reps; const char *tag; };
        const BCase bc[] = {
            {   64, 1024,  1024, 24,  60, "slide-pos64 (dec1, cold)"},
            { 1500, 1024,  1024, 24,  60, "slide-pos1500 (W=1024, cold)"},
            { 2048,    0,  2176, 12,  40, "glob-pos2048 (cold)"},
            {32767,    0, 32768,  1,  20, "glob-pos32767 (268 MiB cold)"},
        };
        for (const auto &b : bc) {
            std::vector<float> q = fvec((size_t)H * hd, 1.f), r = fvec((size_t)H * dr, 0.5f);
            std::vector<float> relp = fvec((size_t)dr * ext, 0.5f), gt = fvec((size_t)H * hd, 2.f);
            std::vector<float> tb((size_t)8 + H, 1.2f), scr((size_t)2 * kvd, 0.25f);
            CcBuf *bq = upf(q), *brr = upf(r), *bp = upf(relp), *bt = upf(tb), *bgt = upf(gt), *bs = upf(scr);
            std::vector<float> kinit((size_t)KV * b.cap * hd, 0.02f);
            std::vector<CcBuf *> bks(b.nbuf), bvs(b.nbuf);
            for (int m = 0; m < b.nbuf; m++) { bks[m] = upf(kinit); bvs[m] = upf(kinit); }
            CcBuf *bo = L4->buf((size_t)H * hd * 4, CC_DEV), *bq8 = L4->buf(8192, CC_DEV);
            CcRelAttn a = {1, H, KV, hd, b.pos, b.cap, b.win, ext, dr, 0, H * hd, 0, H * hd, 0, 0, 0, kvd, kvd,
                           0, H * dr, 0, 0, 1.f / sqrtf((float)hd), 1, 8};
            setenv("COLI_CUDA_RELATTN_FAST", "0", 1); setenv("COLI_CUDA_RELATTN_GQA3_TILES", "0", 1);
            L4->begin(); L4->relattn_gated(bq, bks[0], bvs[0], bo, bs, brr, bp, bt, bgt, &a); L4->submit(1);
            double t0 = now_us();
            L4->begin();
            for (int i = 0; i < b.reps; i++) L4->relattn_gated(bq, bks[i % b.nbuf], bvs[i % b.nbuf], bo, bs, brr, bp, bt, bgt, &a);
            L4->submit(1);
            double d0 = (now_us() - t0) / b.reps;
            setenv("COLI_CUDA_RELATTN_FAST", "1", 1); setenv("COLI_CUDA_RELATTN_GQA3_TILES", "0", 1);
            L4->begin(); L4->relattn_gated(bq, bks[0], bvs[0], bo, bs, brr, bp, bt, bgt, &a); L4->submit(1);
            double tm = now_us();
            L4->begin();
            for (int i = 0; i < b.reps; i++) L4->relattn_gated(bq, bks[i % b.nbuf], bvs[i % b.nbuf], bo, bs, brr, bp, bt, bgt, &a);
            L4->submit(1);
            double dm = (now_us() - tm) / b.reps;
            setenv("COLI_CUDA_RELATTN_FAST", "1", 1); setenv("COLI_CUDA_RELATTN_GQA3_TILES", "1", 1);
            L4->begin(); L4->ink2_relattn_s1(bq, bks[0], bvs[0], bo, bq8, bs, brr, bp, bt, bgt, NULL, &a, -1, 0); L4->submit(1);
            double t1 = now_us();
            L4->begin();
            for (int i = 0; i < b.reps; i++) L4->ink2_relattn_s1(bq, bks[i % b.nbuf], bvs[i % b.nbuf], bo, bq8, bs, brr, bp, bt, bgt, NULL, &a, -1, 0);
            L4->submit(1);
            double d1 = (now_us() - t1) / b.reps;
            const double kv_mb = (double)KV * (double)(b.win ? (std::min)(b.win, b.pos + 1) : (b.pos + 1)) * hd * 4.0 * 2.0 / 1e6;
            printf("  bench %-28s: dev=%7.1f | fast=%7.1f (%.1f GB/s) | tiled=%7.1f us (%.2fx vs fast, %.1f GB/s)\n",
                   b.tag, d0, dm, kv_mb / (dm * 1e-3), d1, dm / d1, kv_mb / (d1 * 1e-3));
            for (int m = 0; m < b.nbuf; m++) { L4->free(bks[m]); L4->free(bvs[m]); }
            CcBuf *all[] = {bq, brr, bp, bt, bgt, bs, bo, bq8};
            for (CcBuf *x : all) L4->free(x);
        }
    }
    coli_cuda_tensor_free(to);
}

static void test_pf_proj_bits(void) {
    const int caps = L4->ink2_caps ? L4->ink2_caps() : 0;
    if (!(caps & CC_INK2_L4_PF_PROJ)) { printf("  FAIL CC_INK2_L4_PF_PROJ not set (caps=%d)\n", caps); fails++; return; }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    const int D = 2304, R = 64;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);
    auto make_q8 = [&](int I, int O) -> ColiCudaTensor * {
        const size_t rb = (size_t)(I / 32) * 34;
        std::vector<uint8_t> w((size_t)O * rb);
        for (size_t k = 0; k < w.size(); k++) w[k] = (uint8_t)(rnd() & 255);
        for (int o = 0; o < O; o++) for (size_t b = 0; b + 34 <= rb; b += 34) {
            w[(size_t)o * rb + b] = 0x00;
            w[(size_t)o * rb + b + 1] = (uint8_t)(0x24 + (rnd() % 3));
        }
        ColiCudaTensor *t = NULL;
        if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 108, I, O, 0)) { printf("  FAIL q8 upload\n"); fails++; }
        return t;
    };
    auto make_f32 = [&](int I, int O, float mag) -> ColiCudaTensor * {
        std::vector<float> w = fvec((size_t)O * I, mag);
        ColiCudaTensor *t = NULL;
        if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 0, I, O, 0)) { printf("  FAIL f32 upload\n"); fails++; }
        return t;
    };

    /* 1. cc_ink2_qkrvag_pf (Q, K, V, R, AG) across S = 9, 17, 63, 64, 131, 293, 512, 1024 & sep = 0/1 */
    if (cc_maj >= 8) {
        const int O5[5] = {3072, 1024, 1024, 384, 3072};
        ColiCudaTensor *t5[5];
        for (int j = 0; j < 5; j++) t5[j] = make_q8(D, O5[j]);
        const int maxS = 1024;
        std::vector<float> x0 = fvec((size_t)maxS * D, 1.5f), x1 = fvec((size_t)maxS * D, 1.5f), x2 = fvec((size_t)maxS * D, 1.5f);
        CcBuf *bx0 = upf(x0), *bx1 = upf(x1), *bx2 = upf(x2);
        const size_t vs_off = ((size_t)maxS * 1024 + 63) & ~(size_t)63;
        CcBuf *yq0 = L4->buf((size_t)maxS * O5[0] * 4, CC_DEV), *yq1 = L4->buf((size_t)maxS * O5[0] * 4, CC_DEV);
        CcBuf *ykv0 = L4->buf((vs_off + (size_t)maxS * O5[2]) * 4, CC_DEV), *ykv1 = L4->buf((vs_off + (size_t)maxS * O5[2]) * 4, CC_DEV);
        CcBuf *yr0 = L4->buf((size_t)maxS * O5[3] * 4, CC_DEV), *yr1 = L4->buf((size_t)maxS * O5[3] * 4, CC_DEV);
        CcBuf *yg0 = L4->buf((size_t)maxS * O5[4] * 4, CC_DEV), *yg1 = L4->buf((size_t)maxS * O5[4] * 4, CC_DEV);
        for (int S : {9, 17, 63, 64, 131, 293, 512, 1024}) {
            /* At S=17 also cover every two-distinct-input alias pattern. */
            for (int sep = 0; sep <= (S == 17 ? 4 : 1); sep++) {
                CcBuf *xk = sep == 0 || sep == 2 ? bx0 : bx1;
                CcBuf *xv = sep == 1 || sep == 2 ? bx2 : sep == 3 ? bx1 : bx0;
                int ok0 = L4->begin() && L4->matmul(t5[0], bx0, 0, yq0, 0, S) && L4->matmul(t5[1], xk, 0, ykv0, 0, S) &&
                          L4->matmul(t5[2], xv, 0, ykv0, vs_off, S) && L4->matmul(t5[3], bx0, 0, yr0, 0, S) &&
                          L4->matmul(t5[4], bx0, 0, yg0, 0, S) && L4->submit(1);
                int ok1 = L4->begin() && (L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bx0, xk, xv,
                                                           yq1, ykv1, vs_off, yr1, yg1, S) == 1) && L4->submit(1);
                char w[96];
                snprintf(w, sizeof w, "5mat-Q S=%d sep=%d", S, sep);  check_bits(down(yq0, 0, (size_t)S * O5[0]), down(yq1, 0, (size_t)S * O5[0]), ok0 && ok1, w);
                snprintf(w, sizeof w, "5mat-K S=%d sep=%d", S, sep);  check_bits(down(ykv0, 0, (size_t)S * O5[1]), down(ykv1, 0, (size_t)S * O5[1]), ok0 && ok1, w);
                snprintf(w, sizeof w, "5mat-V S=%d sep=%d", S, sep);  check_bits(down(ykv0, vs_off, (size_t)S * O5[2]), down(ykv1, vs_off, (size_t)S * O5[2]), ok0 && ok1, w);
                snprintf(w, sizeof w, "5mat-R S=%d sep=%d", S, sep);  check_bits(down(yr0, 0, (size_t)S * O5[3]), down(yr1, 0, (size_t)S * O5[3]), ok0 && ok1, w);
                snprintf(w, sizeof w, "5mat-AG S=%d sep=%d", S, sep); check_bits(down(yg0, 0, (size_t)S * O5[4]), down(yg1, 0, (size_t)S * O5[4]), ok0 && ok1, w);
            }
        }
        for (int j = 0; j < 5; j++) coli_cuda_tensor_free(t5[j]);
        CcBuf *bs[] = {bx0, bx1, bx2, yq0, yq1, ykv0, ykv1, yr0, yr1, yg0, yg1};
        for (CcBuf *b : bs) L4->free(b);
    }

    /* 2. cc_ink2_loopgate_pf (rms_hm + lg_down_scaled + loopgate_pf_32), out of place and in place (y==h) */
    if (cc_maj >= 8) {
        ColiCudaTensor *tdn = make_f32(2 * D, R, 0.25f), *tf = make_f32(R, D, 0.5f), *tg = make_f32(R, D, 0.5f);
        const int maxS = 1024;
        std::vector<float> h0 = fvec((size_t)maxS * D, 2.f), msg = fvec((size_t)maxS * D, 2.f);
        CcBuf *bh_orig = upf(h0), *bh_ip = L4->buf((size_t)maxS * D * 4, CC_DEV), *bmsg = upf(msg);
        CcBuf *bhn2 = L4->buf((size_t)maxS * 2 * D * 4, CC_DEV);
        CcBuf *blz0 = L4->buf((size_t)maxS * R * 4, CC_DEV), *blz1 = L4->buf((size_t)maxS * R * 4, CC_DEV);
        CcBuf *blf = L4->buf((size_t)maxS * D * 4, CC_DEV), *blg = L4->buf((size_t)maxS * D * 4, CC_DEV);
        CcBuf *by0 = L4->buf((size_t)maxS * D * 4, CC_DEV), *by1 = L4->buf((size_t)maxS * D * 4, CC_DEV);
        for (int S : {9, 17, 63, 64, 131, 293, 512, 1024}) {
            CcInk2NormMulti nm = {S, D, 2, CC_NORM_NOW, 0, 2 * D, {0, 0, 0}, norm_eps, 1.f};
            CcEw ew = {CC_EW_LOOPGATE, S * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            int ok0 = L4->begin() && L4->ink2_norm_multi(bh_orig, bmsg, NULL, NULL, bhn2, NULL, NULL, &nm) &&
                      L4->matmul(tdn, bhn2, 0, blz0, 0, S) && L4->matmul(tf, blz0, 0, blf, 0, S) &&
                      L4->matmul(tg, blz0, 0, blg, 0, S) && L4->ew(by0, blf, blg, bh_orig, bmsg, &ew) && L4->submit(1);
            int ok1 = L4->begin() && (L4->ink2_loopgate_pf(tdn, tf, tg, bh_orig, bmsg, blz1, by1, S, norm_eps) == 1) && L4->submit(1);
            char w[96];
            snprintf(w, sizeof w, "lg-lz S=%d", S);  check_bits(down(blz0, 0, (size_t)S * R), down(blz1, 0, (size_t)S * R), ok0 && ok1, w);
            snprintf(w, sizeof w, "lg-oop S=%d", S); check_bits(down(by0, 0, (size_t)S * D),  down(by1, 0, (size_t)S * D),  ok0 && ok1, w);
            /* In-place y == h */
            int ok2 = L4->begin() && L4->copy(bh_ip, 0, bh_orig, 0, (size_t)S * D) &&
                      (L4->ink2_loopgate_pf(tdn, tf, tg, bh_ip, bmsg, blz1, bh_ip, S, norm_eps) == 1) && L4->submit(1);
            snprintf(w, sizeof w, "lg-inplace S=%d", S); check_bits(down(by0, 0, (size_t)S * D), down(bh_ip, 0, (size_t)S * D), ok0 && ok2, w);
        }
        coli_cuda_tensor_free(tdn); coli_cuda_tensor_free(tf); coli_cuda_tensor_free(tg);
        CcBuf *bs[] = {bh_orig, bh_ip, bmsg, bhn2, blz0, blz1, blf, blg, by0, by1};
        for (CcBuf *b : bs) L4->free(b);
    }

    /* 3. cc_ink2_f32_gemm_pf (t_sink O=24 with yo offset, wp_dconv O=32, router O=128 S<=384) */
    if (cc_maj >= 8) {
        ColiCudaTensor *tsnk = make_f32(D, 24, 0.5f), *twp = make_f32(D, 32, 0.5f), *trt = make_f32(D, 128, 0.5f);
        const int maxS = 1024;
        std::vector<float> x = fvec((size_t)maxS * D, 1.5f);
        CcBuf *bx = upf(x);
        const size_t yoff = 2048;
        CcBuf *y0 = L4->buf((yoff + (size_t)maxS * 128) * 4, CC_DEV), *y1 = L4->buf((yoff + (size_t)maxS * 128) * 4, CC_DEV);
        for (int S : {9, 17, 63, 64, 131, 293, 384, 512, 1024}) {
            int ok0 = L4->begin() && L4->matmul(tsnk, bx, 0, y0, yoff, S) && L4->submit(1);
            int ok1 = L4->begin() && (L4->ink2_f32_gemm_pf(tsnk, bx, 0, y1, yoff, S) == 1) && L4->submit(1);
            char w[96]; snprintf(w, sizeof w, "f32t-sink S=%d", S);
            check_bits(down(y0, yoff, (size_t)S * 24), down(y1, yoff, (size_t)S * 24), ok0 && ok1, w);
            ok0 = L4->begin() && L4->matmul(twp, bx, 0, y0, 0, S) && L4->submit(1);
            ok1 = L4->begin() && (L4->ink2_f32_gemm_pf(twp, bx, 0, y1, 0, S) == 1) && L4->submit(1);
            snprintf(w, sizeof w, "f32t-wp S=%d", S);
            check_bits(down(y0, 0, (size_t)S * 32), down(y1, 0, (size_t)S * 32), ok0 && ok1, w);
            if (S <= 384) {
                ok0 = L4->begin() && L4->matmul(trt, bx, 0, y0, 0, S) && L4->submit(1);
                ok1 = L4->begin() && (L4->ink2_f32_gemm_pf(trt, bx, 0, y1, 0, S) == 1) && L4->submit(1);
                snprintf(w, sizeof w, "f32t-router S=%d", S);
                check_bits(down(y0, 0, (size_t)S * 128), down(y1, 0, (size_t)S * 128), ok0 && ok1, w);
            }
        }
        coli_cuda_tensor_free(tsnk); coli_cuda_tensor_free(twp); coli_cuda_tensor_free(trt);
        L4->free(bx); L4->free(y0); L4->free(y1);
    }

    /* 4. cc_ink2_mix_multi_norm for S > 8 (NB = 1..4, S = 9, 64, 293, 1024) */
    {
        const int maxS = 1024, maxb = 4;
        std::vector<float> x = fvec((size_t)maxS * D, 1.5f), blk = fvec((size_t)maxS * maxb * D, 1.5f), prm = fvec((size_t)6 * D, 1.2f);
        CcBuf *bx = upf(x), *bb = upf(blk), *bp = upf(prm);
        CcBuf *mh[3], *ya[3], *yb[3];
        for (int q = 0; q < 3; q++) {
            mh[q] = L4->buf((size_t)maxS * D * 4, CC_DEV);
            ya[q] = L4->buf((size_t)maxS * D * 4, CC_DEV);
            yb[q] = L4->buf((size_t)maxS * D * 4, CC_DEV);
        }
        for (int S : {9, 64, 293, 1024}) {
            const int nb = (S == 9) ? 1 : (S == 64) ? 2 : (S == 293) ? 3 : 4;
            CcInk2MixMulti mm = {S, D, nb, 3, 0, D, 0, maxb * D, 0, D, mix_eps, scale};
            CcInk2NormMulti nm3 = {S, D, 3, 0, 0, 0, {3 * D, 4 * D, 5 * D}, norm_eps, 1.f};
            int ok0 = L4->begin() && L4->ink2_mix_multi(bx, bb, bp, mh[0], mh[1], mh[2], NULL, &mm) &&
                      L4->ink2_norm_multi(mh[0], mh[1], mh[2], bp, ya[0], ya[1], ya[2], &nm3) && L4->submit(1);
            int ok1 = L4->begin() && L4->ink2_mix_multi_norm(bx, bb, bp, yb[0], yb[1], yb[2], &mm, 3 * D, 4 * D, 5 * D, norm_eps) && L4->submit(1);
            for (int q = 0; q < 3; q++) {
                char w[96]; snprintf(w, sizeof w, "mix3norm S=%d nb=%d q=%d", S, nb, q);
                check_bits(down(ya[q], 0, (size_t)S * D), down(yb[q], 0, (size_t)S * D), ok0 && ok1, w);
            }
        }
        for (int q = 0; q < 3; q++) { L4->free(mh[q]); L4->free(ya[q]); L4->free(yb[q]); }
        L4->free(bx); L4->free(bb); L4->free(bp);
    }
}

static void test_bf16_bits(void) {
    const int caps = L4->ink2_caps ? L4->ink2_caps() : 0;
    if (!(caps & CC_INK2_L4_PF_BF16)) { printf("  FAIL CC_INK2_L4_PF_BF16 not set (caps=%d)\n", caps); fails++; return; }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    const int D = 2304, R = 64;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);

    auto f16_ref = [](uint16_t h) -> float {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, f;
        if (exp == 0) {
            if (mant == 0) f = sign;
            else {
                int e = -1;
                do { e++; mant <<= 1; } while (!(mant & 0x400u));
                mant &= 0x3ffu;
                f = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
            }
        } else if (exp == 31) f = sign | 0x7f800000u | (mant << 13);
        else f = sign | ((exp + 112u) << 23) | (mant << 13);
        float r; memcpy(&r, &f, 4); return r;
    };

    /* 1. GPU Q8_0 embedding (with & without embed_norm, including subnormal FP16 scales & -0.0f) */
    {
        const int V = 64, S = 131;
        std::vector<uint8_t> emb((size_t)V * 2448u);
        for (int v = 0; v < V; v++) {
            for (int b = 0; b < 72; b++) {
                const size_t off = (size_t)v * 2448u + (size_t)b * 34u;
                uint16_t h = (v == 0 && b == 0) ? 0x0001u   /* smallest subnormal */
                           : (v == 1 && b == 3) ? 0x8000u   /* -0.0f scale */
                           : (uint16_t)(0x2400u + (rnd() & 0x0fffu));
                emb[off + 0] = (uint8_t)(h & 0xffu);
                emb[off + 1] = (uint8_t)(h >> 8);
                for (int i = 0; i < 32; i++) emb[off + 2 + i] = (uint8_t)(rnd() & 0xffu);
            }
        }
        std::vector<int> ids(S);
        for (int s = 0; s < S; s++) ids[s] = s % V;
        std::vector<float> wn = fvec(D, 1.25f);
        CcBuf *bemb = L4->buf(emb.size(), CC_DEV), *bids = L4->buf((size_t)S * 4, CC_DEV);
        CcBuf *bprm = upf(wn), *by = L4->buf((size_t)S * D * 4, CC_DEV);
        L4->begin(); L4->write(bemb, 0, emb.data(), emb.size()); L4->write(bids, 0, ids.data(), (size_t)S * 4); L4->submit(1);
        for (int use_norm : {0, 1}) {
            std::vector<float> ref((size_t)S * D);
            for (int s = 0; s < S; s++) {
                const uint8_t *row = emb.data() + (size_t)ids[s] * 2448u;
                float *xr = ref.data() + (size_t)s * D;
                for (int b = 0; b < 72; b++) {
                    const uint16_t h = (uint16_t)row[b * 34] | ((uint16_t)row[b * 34 + 1] << 8);
                    const float d = f16_ref(h);
                    for (int i = 0; i < 32; i++) xr[b * 32 + i] = (float)(int8_t)row[b * 34 + 2 + i] * d;
                }
                if (use_norm) {
                    double ms = 0.0;
                    for (int i = 0; i < D; i++) ms += (double)xr[i] * xr[i];
                    const float r = 1.f / sqrtf((float)(ms / D) + norm_eps);
                    for (int i = 0; i < D; i++) xr[i] = (xr[i] * r) * wn[i];
                }
            }
            int ok = L4->begin() && L4->ink2_embd_q8(bemb, bids, bprm, use_norm ? 0 : -1, by, S, norm_eps) && L4->submit(1);
            char w[96]; snprintf(w, sizeof w, "embd-q8 norm=%d", use_norm);
            check_bits(ref, down(by, 0, (size_t)S * D), ok, w);
        }
        L4->free(bemb); L4->free(bids); L4->free(bprm); L4->free(by);
    }

    /* 1b. Standalone loop_prep_pf + mix_rms + mix_multi_rms (runs on sm_75+ AND sm_80+) */
    {
        const int S = 131, maxb = 5, blk_slot = 3, nl = 12, l_idx = 5, nb = 3;
        std::vector<float> xprev = fvec((size_t)S * D, 1.5f), xpre = fvec((size_t)S * D, 1.5f);
        std::vector<float> blk = fvec((size_t)S * maxb * D, 1.5f), prm = fvec((size_t)(nl * 4 + 4) * D, 1.1f);
        const int lq_off = 4 * D, r_h_off = 12 * nl * S;
        CcBuf *bx0 = upf(xpre), *bx1 = upf(xprev), *bxprev = upf(xprev), *bxpre = upf(xpre);
        CcBuf *bblk = upf(blk), *bprm = upf(prm), *bpblk_ref = L4->buf((size_t)S * maxb * D * 4, CC_DEV);
        CcBuf *bvr = L4->buf((size_t)S * maxb * D * 4, CC_DEV), *bmeta = L4->buf((size_t)S * 2 * D * 4, CC_DEV);
        CcBuf *bmsg[4], *hq0 = L4->buf((size_t)S * D * 4, CC_DEV), *hk0 = L4->buf((size_t)S * D * 4, CC_DEV), *hv0 = L4->buf((size_t)S * D * 4, CC_DEV);
        CcBuf *hq1 = L4->buf((size_t)S * D * 4, CC_DEV), *hk1 = L4->buf((size_t)S * D * 4, CC_DEV), *hv1 = L4->buf((size_t)S * D * 4, CC_DEV);
        for (int g = 0; g < 4; g++) bmsg[g] = L4->buf((size_t)S * D * 4, CC_DEV);
        std::vector<CcRegion> rg(S);
        for (int s = 0; s < S; s++) rg[s] = {(size_t)s * maxb * D, ((size_t)s * maxb + blk_slot) * D, (size_t)D};
        CcInk2MixMulti mm_msg = {S, D, 1, 4, 0, D, 0, maxb * D, lq_off + l_idx * 4 * D, D, mix_eps, scale};
        CcInk2Mix mp_a = {S, D, nb, 0, D, 0, maxb * D, 0, 0, D, mix_eps, scale};
        CcInk2MixMulti mm_a = {S, D, nb, 3, 0, D, 0, maxb * D, 0, D, mix_eps, scale};
        int ok0 = L4->begin() && L4->copy_regions(bpblk_ref, bblk, rg.data(), S) &&
                  L4->ink2_mix_multi(bxprev, bpblk_ref, bprm, bmsg[0], bmsg[1], bmsg[2], bmsg[3], &mm_msg) &&
                  L4->ink2_mix_multi(bx0, bblk, bprm, hq0, hk0, hv0, NULL, &mm_a) && L4->submit(1);
        int ok1 = L4->begin() &&
                  L4->ink2_loop_prep_pf(bx1, bxpre, bblk, bprm, bvr, bmeta, S, maxb, blk_slot, nl, lq_off, mix_eps, scale, norm_eps) &&
                  L4->ink2_mix_multi_rms(bx1, bblk, bprm, hq1, hk1, hv1, bmeta, r_h_off, &mm_a, norm_eps) && L4->submit(1);
        check_bits(xpre, down(bx1, 0, (size_t)S * D), ok0 && ok1, "prep-xpre-copy");
        check_bits(down(hq0, 0, (size_t)S * D), down(hq1, 0, (size_t)S * D), ok0 && ok1, "mix3rms-hq");
        check_bits(down(hk0, 0, (size_t)S * D), down(hk1, 0, (size_t)S * D), ok0 && ok1, "mix3rms-hk");
        check_bits(down(hv0, 0, (size_t)S * D), down(hv1, 0, (size_t)S * D), ok0 && ok1, "mix3rms-hv");
        /* rebuild msg[0..3] from (vr0, vr1, sc_tab) on the host with std::fmaf and compare it bit for bit with mix_multi */
        auto vr0 = down(bvr, 0, (size_t)S * D), vr1 = down(bvr, (size_t)S * D, (size_t)S * D);
        auto meta = down(bmeta, 0, (size_t)(12 * nl + 3) * S);
        for (int g = 0; g < 4; g++) {
            std::vector<float> msg_rec((size_t)S * D);
            for (int s = 0; s < S; s++) {
                const size_t moff = ((size_t)(l_idx * 4 + g) * S + s) * 2;
                const float s0 = meta[moff], s1 = meta[moff + 1];
                for (int d = 0; d < D; d++) {
                    msg_rec[(size_t)s * D + d] = fmaf(s1, vr1[(size_t)s * D + d], fmaf(s0, vr0[(size_t)s * D + d], 0.f));
                }
            }
            char w[96]; snprintf(w, sizeof w, "prep-msg-reconstruct g=%d", g);
            check_bits(down(bmsg[g], 0, (size_t)S * D), msg_rec, ok0 && ok1, w);
        }
        /* Also check single-query mix_rms */
        int ok2 = L4->begin() && L4->ink2_mix(bx0, bblk, bprm, hq0, &mp_a) &&
                  L4->ink2_mix_rms(bx1, bblk, bprm, hq1, bmeta, r_h_off, &mp_a, norm_eps) && L4->submit(1);
        check_bits(down(hq0, 0, (size_t)S * D), down(hq1, 0, (size_t)S * D), ok2, "mix1rms-hq");
        for (int g = 0; g < 4; g++) L4->free(bmsg[g]);
        CcBuf *all[] = {bx0, bx1, bxprev, bxpre, bblk, bprm, bpblk_ref, bvr, bmeta, hq0, hk0, hv0, hq1, hk1, hv1};
        for (CcBuf *b : all) L4->free(b);
    }

    if (cc_maj < 8) {
        printf("  skip sm80-tf32-tiles on sm_%d0 (< sm_80)\n", cc_maj);
        return;
    }

    auto make_bf16_f32 = [&](int I, int O, float mag) -> ColiCudaTensor * {
        std::vector<float> w = fvec((size_t)O * I, mag);
        for (float &v : w) {
            uint32_t u; memcpy(&u, &v, 4);
            u &= 0xffff0000u;
            memcpy(&v, &u, 4);
        }
        ColiCudaTensor *t = NULL;
        if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 0, I, O, 0)) { printf("  FAIL bf16 f32 upload\n"); fails++; return NULL; }
        if (!L4->ink2_f32_bf16_prep(t, w.data())) { printf("  FAIL bf16 prep\n"); fails++; }
        return t;
    };

    /* 2. BF16 + 2xTF32 + L2-SplitK GEMM (O=24, 32, 128 across S=9..1024, the router at S=512 and 1024 included) */
    {
        /* Verify non-BF16 float tensor is cleanly refused by ink2_f32_bf16_prep */
        std::vector<float> non_bf16(64 * 16, 0.1234567f);
        ColiCudaTensor *tnb = NULL;
        coli_cuda_tensor_upload(&tnb, non_bf16.data(), NULL, 0, 64, 16, 0);
        const int refused = (L4->ink2_f32_bf16_prep(tnb, non_bf16.data()) == 0);
        printf("  %s bf16-prep-refuses-f32\n", refused ? "ok  " : "FAIL");
        if (!refused) fails++;
        coli_cuda_tensor_free(tnb);

        ColiCudaTensor *tsnk = make_bf16_f32(D, 24, 0.5f), *twp = make_bf16_f32(D, 32, 0.5f), *trt = make_bf16_f32(D, 128, 0.5f);
        const int maxS = 1024;
        std::vector<float> x = fvec((size_t)maxS * D, 1.5f);
        CcBuf *bx = upf(x);
        CcBuf *y0 = L4->buf((size_t)maxS * 128 * 4, CC_DEV), *y1 = L4->buf((size_t)maxS * 128 * 4, CC_DEV);
        for (int S : {9, 63, 131, 384, 512, 897, 1024}) {
            for (int which = 0; which < 3; which++) {
                ColiCudaTensor *tm = which == 0 ? tsnk : which == 1 ? twp : trt;
                const int O = which == 0 ? 24 : which == 1 ? 32 : 128;
                int ok0 = L4->begin() && L4->matmul(tm, bx, 0, y0, 0, S) && L4->submit(1);
                int ok1 = L4->begin() && (L4->ink2_f32_gemm_pf(tm, bx, 0, y1, 0, S) == 1) && L4->submit(1);
                char w[96]; snprintf(w, sizeof w, "bf16-f32t O=%d S=%d", O, S);
                check_bits(down(y0, 0, (size_t)S * O), down(y1, 0, (size_t)S * O), ok0 && ok1, w);
            }
        }
        coli_cuda_tensor_free(tsnk); coli_cuda_tensor_free(twp); coli_cuda_tensor_free(trt);
        L4->free(bx); L4->free(y0); L4->free(y1);
    }

    /* 3. Loop-pass prep + mix_rms / mix_multi_rms + 1-way & 3-way loopgate_prep_pf (sliding & global) */
    {
        const int maxS = 1024, maxb = 5, blk_slot = 3, nl = 12, l_idx = 5;
        ColiCudaTensor *tlg[12];
        for (int g = 0; g < 4; g++) {
            tlg[g * 3 + 0] = make_bf16_f32(2 * D, R, 0.25f);
            tlg[g * 3 + 1] = make_bf16_f32(R, D, 0.5f);
            tlg[g * 3 + 2] = make_bf16_f32(R, D, 0.5f);
        }
        std::vector<float> xprev = fvec((size_t)maxS * D, 1.5f), xpre = fvec((size_t)maxS * D, 1.5f);
        std::vector<float> blk = fvec((size_t)maxS * maxb * D, 1.5f);
        std::vector<float> prm = fvec((size_t)(nl * 4 + 4) * D, 1.1f);
        const int lq_off = 4 * D;
        CcBuf *bx = L4->buf((size_t)maxS * D * 4, CC_DEV), *bxprev = upf(xprev), *bxpre = upf(xpre);
        CcBuf *bblk = upf(blk), *bprm = upf(prm), *bpblk_ref = L4->buf((size_t)maxS * maxb * D * 4, CC_DEV);
        CcBuf *bvr = L4->buf((size_t)maxS * maxb * D * 4, CC_DEV), *bmeta = L4->buf((size_t)maxS * 2 * D * 4, CC_DEV);
        CcBuf *bmsg[4], *hq0 = L4->buf((size_t)maxS * D * 4, CC_DEV), *hk0 = L4->buf((size_t)maxS * D * 4, CC_DEV), *hv0 = L4->buf((size_t)maxS * D * 4, CC_DEV);
        CcBuf *hq1 = L4->buf((size_t)maxS * D * 4, CC_DEV), *hk1 = L4->buf((size_t)maxS * D * 4, CC_DEV), *hv1 = L4->buf((size_t)maxS * D * 4, CC_DEV);
        CcBuf *hm0 = L4->buf((size_t)maxS * D * 4, CC_DEV), *hm1 = L4->buf((size_t)maxS * D * 4, CC_DEV);
        CcBuf *blz = L4->buf((size_t)maxS * R * 4, CC_DEV), *blz3 = L4->buf((size_t)maxS * D * 4, CC_DEV);
        for (int g = 0; g < 4; g++) bmsg[g] = L4->buf((size_t)maxS * D * 4, CC_DEV);

        for (int S : {9, 64, 293, 1024}) {
            std::vector<CcRegion> rg(S);
            for (int s = 0; s < S; s++) rg[s] = {(size_t)s * maxb * D, ((size_t)s * maxb + blk_slot) * D, (size_t)D};
            const int r_h_off = 12 * nl * S;
            for (int local : {1, 0}) {
                const int nb = 3;
                /* reference: the path without the fused prompt ops */
                CcInk2MixMulti mm_msg = {S, D, 1, 4, 0, D, 0, maxb * D, lq_off + l_idx * 4 * D, D, mix_eps, scale};
                CcInk2Mix mp_a = {S, D, nb, 0, D, 0, maxb * D, 0, 0, D, mix_eps, scale};
                CcInk2MixMulti mm_a = {S, D, nb, 3, 0, D, 0, maxb * D, 0, D, mix_eps, scale};
                CcInk2Mix mp_m = {S, D, nb, 0, D, 0, maxb * D, 3 * D, 0, D, mix_eps, scale};
                int ok0 = L4->begin() &&
                          L4->copy(bx, 0, bxpre, 0, (size_t)S * D) &&
                          L4->copy_regions(bpblk_ref, bblk, rg.data(), S) &&
                          L4->ink2_mix_multi(bxprev, bpblk_ref, bprm, bmsg[0], bmsg[1], bmsg[2], bmsg[3], &mm_msg) &&
                          (local ? L4->ink2_mix(bx, bblk, bprm, hq0, &mp_a)
                                 : L4->ink2_mix_multi(bx, bblk, bprm, hq0, hk0, hv0, NULL, &mm_a)) &&
                          (L4->ink2_loopgate_pf(tlg[3], tlg[4], tlg[5], local ? hq0 : hk0, bmsg[1], blz, hk0, S, norm_eps) == 1) &&
                          (L4->ink2_loopgate_pf(tlg[6], tlg[7], tlg[8], local ? hq0 : hv0, bmsg[2], blz, hv0, S, norm_eps) == 1) &&
                          (L4->ink2_loopgate_pf(tlg[0], tlg[1], tlg[2], hq0, bmsg[0], blz, hq0, S, norm_eps) == 1) &&
                          L4->ink2_mix(bx, bblk, bprm, hm0, &mp_m) &&
                          (L4->ink2_loopgate_pf(tlg[9], tlg[10], tlg[11], hm0, bmsg[3], blz, hm0, S, norm_eps) == 1) &&
                          L4->submit(1);

                /* candidate: loop_prep_pf, and loopgate_prep_pf three-way and one-way */
                int ok1 = L4->begin() &&
                          L4->copy(bx, 0, bxprev, 0, (size_t)S * D) &&
                          L4->ink2_loop_prep_pf(bx, bxpre, bblk, bprm, bvr, bmeta, S, maxb, blk_slot, nl, lq_off, mix_eps, scale, norm_eps) &&
                          (local ? (L4->ink2_mix_rms(bx, bblk, bprm, hq1, bmeta, r_h_off, &mp_a, norm_eps) &&
                                    L4->ink2_loopgate_prep_pf(tlg, 3, nl, l_idx, 0, hq1, NULL, NULL, bvr, bmeta, r_h_off, blz3, hq1, hk1, hv1, S) == 1)
                                 : (L4->ink2_mix_multi_rms(bx, bblk, bprm, hq1, hk1, hv1, bmeta, r_h_off, &mm_a, norm_eps) &&
                                    L4->ink2_loopgate_prep_pf(tlg, 3, nl, l_idx, 0, hq1, hk1, hv1, bvr, bmeta, r_h_off, blz3, hq1, hk1, hv1, S) == 1)) &&
                          L4->ink2_mix_rms(bx, bblk, bprm, hm1, bmeta, r_h_off, &mp_m, norm_eps) &&
                          (L4->ink2_loopgate_prep_pf(tlg + 9, 1, nl, l_idx, 3, hm1, NULL, NULL, bvr, bmeta, r_h_off, blz, hm1, NULL, NULL, S) == 1) &&
                          L4->submit(1);

                char w[96];
                snprintf(w, sizeof w, "lg3-hq loc=%d S=%d", local, S);  check_bits(down(hq0, 0, (size_t)S * D), down(hq1, 0, (size_t)S * D), ok0 && ok1, w);
                snprintf(w, sizeof w, "lg3-hk loc=%d S=%d", local, S);  check_bits(down(hk0, 0, (size_t)S * D), down(hk1, 0, (size_t)S * D), ok0 && ok1, w);
                snprintf(w, sizeof w, "lg3-hv loc=%d S=%d", local, S);  check_bits(down(hv0, 0, (size_t)S * D), down(hv1, 0, (size_t)S * D), ok0 && ok1, w);
                snprintf(w, sizeof w, "lg1-mlp loc=%d S=%d", local, S); check_bits(down(hm0, 0, (size_t)S * D), down(hm1, 0, (size_t)S * D), ok0 && ok1, w);
            }
        }
        for (int g = 0; g < 12; g++) coli_cuda_tensor_free(tlg[g]);
        for (int g = 0; g < 4; g++) L4->free(bmsg[g]);
        CcBuf *all[] = {bx, bxprev, bxpre, bblk, bprm, bpblk_ref, bvr, bmeta, hq0, hk0, hv0, hq1, hk1, hv1, hm0, hm1, blz, blz3};
        for (CcBuf *b : all) L4->free(b);
    }
}

/* bit-identical check of the one-launch ping-pong sconv, the one-launch K/V sconv/dconv + clip/norm + ring scatter,
 * the QR clip and the prompt's attention, against the path that launches each step on its own */
static void test_conv_kv_bits(void) {
    const int caps = L4->ink2_caps ? L4->ink2_caps() : 0;
    printf("  %s CC_INK2_L4_PF_CONV_KV capability bit: 0x%x\n", (caps & CC_INK2_L4_PF_CONV_KV) ? "ok  " : "FAIL", caps);
    if (!(caps & CC_INK2_L4_PF_CONV_KV)) { fails++; return; }

    /* 1. 1-launch sconv_pf_1l (post=0, 1, 2 across CK=4, 9 and S=9, 63, 512, 1024) */
    {
        const int maxS = 1024, C = 2304, maxb = 4;
        std::vector<float> x = fvec((size_t)maxS * C, 1.4f), res = fvec((size_t)maxS * C, 1.2f);
        std::vector<float> w = fvec((size_t)C * 9, 0.4f), ring0 = fvec((size_t)C * 8, 0.9f);
        CcBuf *bx = upf(x), *bres = upf(res), *bw = upf(w);
        CcBuf *br_ref = L4->buf(ring0.size() * 4, CC_DEV), *br_in = L4->buf(ring0.size() * 4, CC_DEV), *br_out = L4->buf(ring0.size() * 4, CC_DEV);
        CcBuf *by0 = L4->buf((size_t)maxS * C * 4, CC_DEV), *by1 = L4->buf((size_t)maxS * C * 4, CC_DEV);
        CcBuf *bb0 = L4->buf((size_t)maxS * maxb * C * 4, CC_DEV), *bb1 = L4->buf((size_t)maxS * maxb * C * 4, CC_DEV);
        for (int CK : {4, 9}) {
            const int nh = CK - 1;
            for (int S : {9, 63, 512, 1024}) {
                for (int post : {0, 1, 2}) {
                    const float fc = sqrtf((float)(CK + 1));
                    CcSconvFused sf = {S, C, CK, 0, C, 0, 0, 0, C, 0, C, C, maxb * C, post, fc};
                    int ok0 = L4->begin() && L4->write(br_ref, 0, ring0.data(), (size_t)C * nh * 4) &&
                              L4->zero(bb0, 0, (size_t)S * maxb * C) &&
                              L4->ink2_sconv_fused(bx, bw, br_ref, by0, post ? bres : NULL, post == 2 ? bb0 : NULL, &sf) &&
                              L4->submit(1);
                    int ok1 = L4->begin() && L4->write(br_in, 0, ring0.data(), (size_t)C * nh * 4) &&
                              L4->zero(bb1, 0, (size_t)S * maxb * C) &&
                              L4->ink2_sconv_pf_1l(bx, bw, br_in, br_out, by1, post ? bres : NULL, post == 2 ? bb1 : NULL, &sf) &&
                              L4->submit(1);
                    char tag[96];
                    snprintf(tag, sizeof tag, "sconv1l-y CK=%d S=%d post=%d", CK, S, post);
                    check_bits(down(by0, 0, (size_t)S * C), down(by1, 0, (size_t)S * C), ok0 && ok1, tag);
                    snprintf(tag, sizeof tag, "sconv1l-ring CK=%d S=%d post=%d", CK, S, post);
                    check_bits(down(br_ref, 0, (size_t)C * nh), down(br_out, 0, (size_t)C * nh), ok0 && ok1, tag);
                    if (post == 2) {
                        snprintf(tag, sizeof tag, "sconv1l-blk CK=%d S=%d", CK, S);
                        check_bits(down(bb0, 0, (size_t)S * maxb * C), down(bb1, 0, (size_t)S * maxb * C), ok0 && ok1, tag);
                    }
                }
            }
        }
        CcBuf *all[] = {bx, bres, bw, br_ref, br_in, br_out, by0, by1, bb0, bb1};
        for (CcBuf *b : all) L4->free(b);
    }

    /* 2. End-to-end attention pipeline: fused kv_sconv_prep_pf / kv_dconv_prep_pf + qr_clip_pf + ink2_relattn_pf
     * vs reference sconv/dconv + qkrv_prep + relattn_gated + kv_scatter (both sliding & global, wrapped & direct). */
    const char *prev_flash_attn = getenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    const std::string saved_flash_attn = prev_flash_attn ? prev_flash_attn : "";
#ifdef _WIN32
    _putenv_s("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "0");
#else
    setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "0", 1);
#endif
    struct Case { int local, S, pb, win, cap, ext; };
    const Case cases[] = {
        {1,  512,    0, 1024, 1024, 1024}, /* sliding pb=0 direct_kv + no_slide */
        {1,  131, 1018, 1024, 1024, 1024}, /* sliding crossing qpos=1022->1023 delta_m + tail merge */
        {1, 1024, 1536, 1024, 1024, 1024}, /* sliding S==cap wrapped ring pointer-swap */
        {1,  513, 1500, 1024, 1000, 1024}, /* sliding non-pow2 cap + tail merge */
        {0,   63, 2048,    0, 3072, 1024}, /* global short tail S<=64 pf_ring<4> */
        {0,  512,    0,    0, 2048, 1024}, /* global pb=0 LPT */
        {0, 1024, 2048,    0, 4096, 1024}, /* global pb=2048 L2-share (d_min<ext & d_min>=ext) */
    };
    const int H = 24, KV = 8, hd = 128, dr = 16, CK = 4, nh = CK - 1, kvo = KV * hd;
    for (const Case &cs : cases) {
        const int S = cs.S, pb = cs.pb, cap = cs.cap, vs = ((S * kvo + 63) & ~63);
        const size_t o_qc = 0, o_rc = o_qc + H * hd, o_cw0 = o_rc + H * dr, o_cw1 = o_cw0 + kvo * CK,
                     o_relp = o_cw1 + kvo * CK, prm_n = o_relp + dr * cs.ext;
        std::vector<float> prm = fvec(prm_n, 0.7f);
        std::vector<float> q0 = fvec((size_t)S * H * hd, 2.5f), r0 = fvec((size_t)S * H * dr, 2.2f);
        std::vector<float> xkv = fvec((size_t)(vs + S * kvo), 2.0f), gt = fvec((size_t)S * H * hd, 1.5f);
        std::vector<float> dk = fvec((size_t)S * KV * CK, 0.3f), dv = fvec((size_t)S * KV * CK, 0.3f);
        std::vector<float> tau((size_t)2 * S + (size_t)S * H, 1.f);
        for (int s = 0; s < S; s++) tau[s] = cs.local ? 1.f : (1.f + 0.08f * logf((float)(pb + s + 2)));
        for (size_t k = 0; k < (size_t)S * H; k++) tau[2 * S + k] = -1.5f + 0.01f * (float)(k % 37);
        std::vector<float> kc_init = fvec((size_t)KV * cap * hd, 1.1f), vc_init = fvec((size_t)KV * cap * hd, 1.1f);
        std::vector<float> ring_init = fvec((size_t)2 * kvo * nh, 0.8f);

        CcBuf *bprm = upf(prm), *bxkv = upf(xkv), *bgt = upf(gt), *btau = upf(tau), *bdk = upf(dk), *bdv = upf(dv);
        CcBuf *bq_ref = upf(q0), *br_ref = upf(r0), *bq_new = upf(q0), *br_new = upf(r0);
        CcBuf *bkvs_ref = L4->buf((size_t)(vs + S * kvo) * 4, CC_DEV);
        CcBuf *bkc_ref = upf(kc_init), *bvc_ref = upf(vc_init);
        CcBuf *bkc_new = upf(kc_init), *bvc_new = upf(vc_init);
        CcBuf *bkc_sp  = L4->buf((size_t)KV * cap * hd * 4, CC_DEV), *bvc_sp = L4->buf((size_t)KV * cap * hd * 4, CC_DEV);
        CcBuf *bring_ref = upf(ring_init), *bring_in = upf(ring_init), *bring_out = L4->buf(ring_init.size() * 4, CC_DEV);
        CcBuf *bo_ref = L4->buf((size_t)S * H * hd * 4, CC_DEV), *bo_new = L4->buf((size_t)S * H * hd * 4, CC_DEV);

        const float fc = sqrtf((float)((cs.local ? CK : 2 * CK) + 1));
        const float qk_thr = 6.0f, rel_thr = 3.0f, eps = 1e-6f;
        CcRelAttn ra = {S, H, KV, hd, pb, cap, cs.win, cs.ext, dr,
                        0, H * hd, 0, H * hd, 0, 0, 0, vs, kvo, 0, H * dr, (int)o_relp, 0,
                        1.f / sqrtf((float)hd), 1, 2 * S};
        CcInk2QkrvPrep qp = {S, H, KV, hd, dr, 0, H * hd, 0, H * dr, 0, vs, kvo, (int)o_qc, (int)o_rc, qk_thr, rel_thr, eps};
        CcInk2KvScatter ks = {S, KV, hd, pb, cap, 0, vs, kvo};

        int ok_ref = L4->begin();
        if (cs.local) {
            CcSconvFused sfk = {S, kvo, CK, 0,  kvo, (int)o_cw0, 0,        0,  kvo, 0, 0, 0, 0, 0, fc};
            CcSconvFused sfv = {S, kvo, CK, vs, kvo, (int)o_cw1, kvo * nh, vs, kvo, 0, 0, 0, 0, 0, fc};
            ok_ref = ok_ref && L4->ink2_sconv_fused(bxkv, bprm, bring_ref, bkvs_ref, NULL, NULL, &sfk) &&
                     L4->ink2_sconv_fused(bxkv, bprm, bring_ref, bkvs_ref, NULL, NULL, &sfv);
        } else {
            CcInk2Dconv dck = {S, kvo, CK, hd, 0,  kvo, 0, KV * CK, (int)o_cw0, 0,        fc};
            CcInk2Dconv dcv = {S, kvo, CK, hd, vs, kvo, 0, KV * CK, (int)o_cw1, kvo * nh, fc};
            ok_ref = ok_ref && L4->ink2_dconv_pf(bxkv, bdk, bprm, bring_ref, bkvs_ref, &dck) &&
                     L4->ink2_dconv_pf(bxkv, bdv, bprm, bring_ref, bkvs_ref, &dcv);
        }
        ok_ref = ok_ref && L4->ink2_qkrv_prep(bq_ref, br_ref, bkvs_ref, bprm, &qp) &&
                 L4->relattn_gated(bq_ref, bkc_ref, bvc_ref, bo_ref, bkvs_ref, br_ref, bprm, btau, bgt, &ra) &&
                 L4->ink2_kv_scatter(bkc_ref, bvc_ref, bkvs_ref, &ks) && L4->submit(1);

        const bool direct_kv = (pb + S <= cap);
        CcBuf *kc_dst = direct_kv ? bkc_new : bkc_sp;
        CcBuf *vc_dst = direct_kv ? bvc_new : bvc_sp;
        int ok_new = L4->begin();
        if (cs.local) {
            ok_new = ok_new && L4->ink2_kv_sconv_prep_pf(bxkv, bprm, bring_in, bring_out, bring_in, bring_out,
                                                        kc_dst, vc_dst, S, KV, CK, vs, (int)o_cw0, (int)o_cw1,
                                                        0, kvo * nh, pb, cap, fc, qk_thr, eps);
        } else {
            ok_new = ok_new && L4->ink2_kv_dconv_prep_pf(bxkv, bdk, bdv, bprm, bring_in, bring_out, bring_in, bring_out,
                                                        kc_dst, vc_dst, S, KV, CK, vs, (int)o_cw0, (int)o_cw1,
                                                        0, kvo * nh, pb, cap, fc, qk_thr, eps);
        }
        ok_new = ok_new && L4->ink2_qr_clip_pf(bq_new, br_new, bprm, S, H, (int)o_qc, (int)o_rc, qk_thr, rel_thr) &&
                 L4->ink2_relattn_pf(bq_new, bkc_new, bvc_new, kc_dst, vc_dst, bo_new, br_new, bprm, btau, bgt, &ra);
        if (!direct_kv && S < cap) {
            ok_new = ok_new && L4->ink2_kv_ring_merge(bkc_new, bvc_new, kc_dst, vc_dst, S, KV, pb, cap);
        }
        ok_new = ok_new && L4->submit(1);
        CcBuf *bkc_fin = (!direct_kv && S == cap) ? kc_dst : bkc_new;
        CcBuf *bvc_fin = (!direct_kv && S == cap) ? vc_dst : bvc_new;

        char tag[112];
        snprintf(tag, sizeof tag, "attn-out loc=%d S=%d pb=%d cap=%d", cs.local, S, pb, cap);
        check_bits(down(bo_ref, 0, (size_t)S * H * hd), down(bo_new, 0, (size_t)S * H * hd), ok_ref && ok_new, tag);
        snprintf(tag, sizeof tag, "attn-kc  loc=%d S=%d pb=%d cap=%d", cs.local, S, pb, cap);
        check_bits(down(bkc_ref, 0, (size_t)KV * cap * hd), down(bkc_fin, 0, (size_t)KV * cap * hd), ok_ref && ok_new, tag);
        snprintf(tag, sizeof tag, "attn-vc  loc=%d S=%d pb=%d cap=%d", cs.local, S, pb, cap);
        check_bits(down(bvc_ref, 0, (size_t)KV * cap * hd), down(bvc_fin, 0, (size_t)KV * cap * hd), ok_ref && ok_new, tag);
        snprintf(tag, sizeof tag, "attn-ring loc=%d S=%d pb=%d", cs.local, S, pb);
        check_bits(down(bring_ref, 0, ring_init.size()), down(bring_out, 0, ring_init.size()), ok_ref && ok_new, tag);

        CcBuf *all[] = {bprm, bxkv, bgt, btau, bdk, bdv, bq_ref, br_ref, bq_new, br_new, bkvs_ref,
                        bkc_ref, bvc_ref, bkc_new, bvc_new, bkc_sp, bvc_sp, bring_ref, bring_in, bring_out, bo_ref, bo_new};
        for (CcBuf *b : all) L4->free(b);
    }
#ifdef _WIN32
    _putenv_s("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", saved_flash_attn.c_str());
#else
    if (saved_flash_attn.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    else setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", saved_flash_attn.c_str(), 1);
#endif
}

static void test_moe_tiles_bits(void) {
    if (L4->size < offsetof(ColiCudaInk2ChainOps, ink2_discard_l2) + sizeof L4->ink2_discard_l2 ||
        !L4->ink2_expert_repack || !L4->ink2_discard_l2 || !L4->ink2_prefill_moe ||
        !(L4->ink2_caps() & CC_INK2_L4_PF_MOE_TILES)) {
        printf("  FAIL moe-tiles ops missing\n");
        fails++;
        return;
    }
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8) {
        printf("  skip sm80-moe-mt16 on sm_%d0 (< sm_80)\n", cc_maj);
        return;
    }

    /* Prewarm so ctx->ink2_decode_fast and SMEM carveouts are initialized */
    (void)L4->ink2_prewarm(64, 8, 2304, 1152, 128, 24, 128, 1024);

    const int D = 2304, I = 1152, E = 8, K = 8;
    auto make_nvfp4_mat = [&](int rows, int cols) -> std::vector<uint8_t> {
        const int b64 = cols / 64;
        std::vector<uint8_t> m((size_t)rows * (size_t)b64 * 36u);
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < b64; b++) {
                uint8_t *p = m.data() + ((size_t)r * b64 + b) * 36u;
                for (int s = 0; s < 4; s++) {
                    uint8_t sc = (uint8_t)(0x28u + (rnd() & 0x1fu)); /* finite UE4M3 in ~[0.125, 2.0] */
                    p[s] = sc;
                }
                for (int q = 4; q < 36; q++) p[q] = (uint8_t)(rnd() & 0xffu);
            }
        }
        return m;
    };
    auto make_q8_mat = [&](int rows, int cols) -> std::vector<uint8_t> {
        const int b32 = cols / 32;
        std::vector<uint8_t> m((size_t)rows * (size_t)b32 * 34u);
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < b32; b++) {
                uint8_t *p = m.data() + ((size_t)r * b32 + b) * 34u;
                const uint16_t h = (uint16_t)(0x2800u + (rnd() & 0x07ffu)); /* finite FP16 scale */
                p[0] = (uint8_t)(h & 0xffu);
                p[1] = (uint8_t)(h >> 8);
                for (int q = 2; q < 34; q++) p[q] = (uint8_t)(rnd() & 0xffu);
            }
        }
        return m;
    };

    for (int fmt : {140, 108}) {
        const int xscaled = (fmt == 140) ? 1 : 0;
        std::vector<std::vector<uint8_t>> hg(E), hu(E), hd_w(E);
        std::vector<CcBuf *> bg(E, nullptr), bu(E, nullptr), bd(E, nullptr);
        std::vector<CcExpert> tabh(E);
        std::vector<float> xgsc(E, 1.f), esc_pairs(E * 2, 1.f);
        memset(tabh.data(), 0, E * sizeof(CcExpert));
        for (int e = 0; e < E; e++) {
            hg[e]   = (fmt == 140) ? make_nvfp4_mat(I, D) : make_q8_mat(I, D);
            hu[e]   = (fmt == 140) ? make_nvfp4_mat(I, D) : make_q8_mat(I, D);
            hd_w[e] = (fmt == 140) ? make_nvfp4_mat(D, I) : make_q8_mat(D, I);
            bg[e] = L4->buf(hg[e].size(), CC_DEV);
            bu[e] = L4->buf(hu[e].size(), CC_DEV);
            bd[e] = L4->buf(hd_w[e].size(), CC_DEV);
            L4->begin();
            L4->write(bg[e], 0, hg[e].data(), hg[e].size());
            L4->write(bu[e], 0, hu[e].data(), hu[e].size());
            L4->write(bd[e], 0, hd_w[e].data(), hd_w[e].size());
            L4->submit(1);
            tabh[e].g = L4->dev_addr(bg[e]);
            tabh[e].u = L4->dev_addr(bu[e]);
            tabh[e].d = L4->dev_addr(bd[e]);
            tabh[e].planar = 0;
            xgsc[e] = xscaled ? (0.75f + 0.05f * e) : 1.f;
            esc_pairs[2 * e + 0] = xgsc[e];
            esc_pairs[2 * e + 1] = xscaled ? (0.85f + 0.03f * e) : 1.f;
        }

        /* 1. Bijective repack round-trip (planar 0 -> 16 -> 0) */
        const char dm_on = 1;
        int ok_rp = L4->begin() &&
                    L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 16) &&
                    L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 0) &&
                    L4->submit(1);
        int bij_ok = ok_rp && (tabh[0].planar == 0);
        for (int e = 0; e < E && bij_ok; e++) {
            std::vector<uint8_t> rg(hg[e].size()), ru(hu[e].size()), rd(hd_w[e].size());
            if (!L4->read(bg[e], 0, rg.data(), rg.size()) ||
                !L4->read(bu[e], 0, ru.data(), ru.size()) ||
                !L4->read(bd[e], 0, rd.data(), rd.size()) ||
                memcmp(rg.data(), hg[e].data(), rg.size()) != 0 ||
                memcmp(ru.data(), hu[e].data(), ru.size()) != 0 ||
                memcmp(rd.data(), hd_w[e].data(), rd.size()) != 0) {
                bij_ok = 0;
            }
        }
        printf("  %s repack-bijective fmt=%d\n", bij_ok ? "ok  " : "FAIL", fmt);
        if (!bij_ok) fails++;

        /* 2. decode S=1 (preq + moe), S=4 and S=8: planar=0 and planar=16 bit-identical */
        {
            const size_t esc_off = ((E * sizeof(CcExpert)) + 255u) & ~(size_t)255u;
            CcBuf *btab = L4->buf(esc_off + E * 8u, CC_DEV);
            auto sync_btab = [&]() -> int {
                return L4->begin() &&
                       L4->write(btab, 0, tabh.data(), E * sizeof(CcExpert)) &&
                       L4->write(btab, esc_off / 4u, esc_pairs.data(), E * 8u) &&
                       L4->submit(1);
            };
            (void)sync_btab();
            for (int S_dec : {1, 4, 8}) {
                std::vector<float> x_dec = fvec((size_t)S_dec * D, 1.2f);
                std::vector<int> ids_dec((size_t)S_dec * K);
                std::vector<float> w_dec((size_t)S_dec * K);
                for (int s = 0; s < S_dec; s++) {
                    for (int k = 0; k < K; k++) {
                        ids_dec[(size_t)s * K + k] = (s + k) % E;
                        w_dec[(size_t)s * K + k] = 0.1f + 0.02f * k;
                    }
                }
                CcBuf *bx = upf(x_dec), *bw = upf(w_dec), *bids = L4->buf(ids_dec.size() * 4u, CC_DEV);
                CcBuf *bhid0 = L4->buf(cc_moe_hid_floats(S_dec, K, D, I, E) * 4u, CC_DEV);
                CcBuf *bhid1 = L4->buf(cc_moe_hid_floats(S_dec, K, D, I, E) * 4u, CC_DEV);
                CcBuf *by0 = L4->buf((size_t)S_dec * D * 4u, CC_DEV);
                CcBuf *by1 = L4->buf((size_t)S_dec * D * 4u, CC_DEV);
                CcBuf *bxq8 = L4->buf(32768u, CC_DEV);
                CcBuf *bnw = upf(fvec(D, 1.f)), *bxn = L4->buf((size_t)S_dec * D * 4u, CC_DEV);
                L4->begin(); L4->write(bids, 0, ids_dec.data(), ids_dec.size() * 4u); L4->submit(1);

                CcMoe mp = {};
                mp.S = S_dec; mp.K = K; mp.D = D; mp.I = I; mp.E = E;
                mp.fmt = fmt; mp.fmt_d = fmt; mp.act = 1; mp.parts = 3;
                mp.x_row = D; mp.i_row = K; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
                mp.esc_off = xscaled ? (int)esc_off : 0; mp.act_a = 20.f; mp.act_b = 20.f;

                /* Reference planar=0 */
                int ok0 = L4->begin() && L4->moe(btab, bx, bids, bw, bhid0, by0, nullptr, &mp) && L4->submit(1);
                CcBuf *by0_preq = L4->buf(D * 4u, CC_DEV), *by1_preq = L4->buf(D * 4u, CC_DEV);
                int ok0p = 1;
                if (S_dec == 1 && L4->ink2_norm_multi_q8 && L4->ink2_moe_s1_preq) {
                    CcInk2NormMulti nm = {1, D, 1, 0, 0, 0, {0, 0, 0}, 1e-5f, 1.f};
                    ok0p = L4->begin() && L4->ink2_norm_multi_q8(bx, nullptr, nullptr, bnw, bxn, nullptr, nullptr, bxq8, &nm) &&
                           (L4->ink2_moe_s1_preq(btab, bxq8, bids, bw, bhid0, by0_preq, &mp) == 1) && L4->submit(1);
                }

                /* Repack to planar=16 and run decode again */
                int ok1 = L4->begin() && L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 16) && L4->submit(1) &&
                          sync_btab() &&
                          L4->begin() && L4->moe(btab, bx, bids, bw, bhid1, by1, nullptr, &mp) && L4->submit(1);
                int ok1p = 1;
                if (S_dec == 1 && L4->ink2_norm_multi_q8 && L4->ink2_moe_s1_preq) {
                    CcInk2NormMulti nm = {1, D, 1, 0, 0, 0, {0, 0, 0}, 1e-5f, 1.f};
                    ok1p = L4->begin() && L4->ink2_norm_multi_q8(bx, nullptr, nullptr, bnw, bxn, nullptr, nullptr, bxq8, &nm) &&
                           (L4->ink2_moe_s1_preq(btab, bxq8, bids, bw, bhid1, by1_preq, &mp) == 1) && L4->submit(1);
                }
                char tag[96];
                snprintf(tag, sizeof tag, "dec-moe fmt=%d S=%d", fmt, S_dec);
                check_bits(down(by0, 0, (size_t)S_dec * D), down(by1, 0, (size_t)S_dec * D), ok0 && ok1, tag);
                if (S_dec == 1 && L4->ink2_moe_s1_preq) {
                    snprintf(tag, sizeof tag, "dec-s1-preq fmt=%d", fmt);
                    check_bits(down(by0_preq, 0, D), down(by1_preq, 0, D), ok0p && ok1p, tag);
                }
                /* Restore planar=0 before next S_dec */
                L4->begin(); L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 0); L4->submit(1);
                sync_btab();
                CcBuf *dec_all[] = {bx, bw, bids, bhid0, bhid1, by0, by1, bxq8, bnw, bxn, by0_preq, by1_preq};
                for (CcBuf *b : dec_all) L4->free(b);
            }
            L4->free(btab);
        }

        /* 3. prompt S >= 9, bit-identical across all buckets (ne = 1, 2, 7, 13, 28, 44, 60, 196; host_fma = 0 & 1) */
        {
            const int cnt[8] = {1, 2, 7, 13, 28, 44, 60, 196}; /* tot = 351; S = 64 -> 64 * 8 = 512 slots >= 351 */
            const int S_pf = 64;
            int ofs[8], tot = 0;
            for (int e = 0; e < E; e++) { ofs[e] = tot; tot += cnt[e]; }
            std::vector<int> tok_of_pos(tot), exp_of_pos(tot), pos_of_rk((size_t)S_pf * K, -1);
            std::vector<float> w_eff((size_t)S_pf * K, 0.f);
            int cur_rk = 0;
            for (int e = 0; e < E; e++) {
                for (int r = 0; r < cnt[e]; r++) {
                    const int pos = ofs[e] + r;
                    int rk = cur_rk++;
                    /* Ensure distinct experts per token s */
                    tok_of_pos[pos] = rk / K;
                    exp_of_pos[pos] = e;
                    pos_of_rk[rk] = pos;
                    w_eff[rk] = (0.08f + 0.015f * (rk % K)) * esc_pairs[2 * e + 1];
                }
            }
            std::vector<float> x_pf = fvec((size_t)S_pf * D, 1.3f);
            CcBuf *bx_pf = upf(x_pf);
            CcBuf *by_ref = L4->buf((size_t)S_pf * D * 4u, CC_DEV);
            CcBuf *by_new = L4->buf((size_t)S_pf * D * 4u, CC_DEV);

            for (int fma : {0, 1}) {
                CcInk2PrefillMoe pm = {};
                pm.S = S_pf; pm.E = E; pm.K = K; pm.D = D; pm.I = I;
                pm.fmt = fmt; pm.fmt_d = fmt; pm.tot = tot;
                pm.xscaled = xscaled; pm.host_fma = fma;
                pm.act_a = 20.f; pm.act_b = 20.f;
                pm.tabh = tabh.data();
                pm.xgsc = xscaled ? xgsc.data() : nullptr;
                pm.ofs = ofs; pm.cnt = cnt;
                pm.tok_of_pos = tok_of_pos.data(); pm.exp_of_pos = exp_of_pos.data();
                pm.pos_of_rk = pos_of_rk.data(); pm.w_eff = w_eff.data();
                pm.dev_routed = 0;

                /* run the reference (planar == 0) */
                int ok_r = L4->begin() && L4->ink2_prefill_moe(bx_pf, by_ref, &pm) && L4->submit(1);
                /* repack to planar == 16 and run the micro-tile path with the L2 discard */
                int ok_m = L4->begin() &&
                           L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 16) &&
                           L4->ink2_prefill_moe(bx_pf, by_new, &pm) &&
                           L4->submit(1);
                char tag[96];
                snprintf(tag, sizeof tag, "pf-moe-allbuckets fmt=%d fma=%d", fmt, fma);
                check_bits(down(by_ref, 0, (size_t)S_pf * D), down(by_new, 0, (size_t)S_pf * D), ok_r && ok_m, tag);

                /* Verify ink2_discard_l2 runs cleanly after consumer */
                int ok_d = L4->begin() && L4->ink2_discard_l2(by_new, 0, (size_t)S_pf * D * 4u) && L4->submit(1);
                if (!ok_d) { printf("  FAIL discard-l2 fmt=%d\n", fmt); fails++; }

                /* Restore planar == 0 for next iteration */
                L4->begin(); L4->ink2_expert_repack(tabh.data(), &fmt, &fmt, &dm_on, 1, E, D, I, 0); L4->submit(1);
            }
            L4->free(bx_pf); L4->free(by_ref); L4->free(by_new);
        }

        for (int e = 0; e < E; e++) { L4->free(bg[e]); L4->free(bu[e]); L4->free(bd[e]); }
    }
}

static float round_bf16_host(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) <= 0x7f800000u) {
        u += 0x00007fffu + ((u >> 16) & 1u);
        u &= 0xffff0000u;
    }
    float y;
    memcpy(&y, &u, 4);
    return y;
}

static void test_flash_attn(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_relattn_pf) {
        printf("  skip tc-bf16 on sm_%d0\n", cc_maj);
        return;
    }
    const char *prev_flash_attn = getenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    const std::string saved_flash_attn = prev_flash_attn ? prev_flash_attn : "";

    struct TcCase { int S, pb, win, cap, ext, sink, gate, bf16_in; const char *label; };
    const TcCase cases[] = {
        { 512,    0,    0,  648, 1024, 1, 0, 1, "pb0-glob-512-bf16in"},
        { 512,    0, 1024, 1024, 1024, 1, 1, 0, "pb0-slid-512-f32in"},
        { 131, 2048, 1024, 1024, 1024, 0, 1, 0, "nw3-slid-131-sink0"},
        {  76, 8192,    0, 8512, 1024, 1, 1, 0, "nw3-glob-76-8k"},
        { 293, 2048, 1024, 1024, 1024, 1, 1, 0, "nw6-slid-293-chat2"},
        {1024, 1536, 1024, 1024, 1024, 1, 1, 1, "nw6-slid-1024-wrap-bf16in"},
        {2043, 6144,    0, 8384, 1024, 1, 1, 1, "nw6-glob-2043-after-6144-bf16in"},
        {2043, 6144,    0, 8384, 1024, 1, 1, 0, "nw6-glob-2043-after-6144-f32in"},
    };
    const int H = 24, KV = 8, hd = 128, dr = 16, kvo = KV * hd;
    const int has_kv16 = L4->size >= offsetof(ColiCudaInk2ChainOps, relattn_kv16) + sizeof L4->relattn_kv16 &&
                         L4->relattn_kv16 != nullptr;

    for (int kv_mode : {0, 1}) {
        if (kv_mode == 1 && !has_kv16) continue;
        if (has_kv16) L4->relattn_kv16(kv_mode);
        for (const TcCase &cs : cases) {
            const int S = cs.S, pb = cs.pb, cap = cs.cap, Tn = pb + S;
            std::vector<float> q = fvec((size_t)S * H * hd, 0.9f);
            std::vector<float> kt = fvec((size_t)Tn * kvo, 0.9f);
            std::vector<float> vt = fvec((size_t)Tn * kvo, 0.9f);
            std::vector<float> r = fvec((size_t)S * H * dr, 0.5f);
            std::vector<float> relp = fvec((size_t)dr * cs.ext, 0.5f);
            std::vector<float> gt = fvec((size_t)S * H * hd, 1.2f);
            std::vector<float> tau((size_t)S + 8u + (size_t)S * H, 1.f);
            for (int s = 0; s < S; s++) tau[s] = 1.f + (rnd() % 600) / 2000.f;
            for (size_t i = 0; i < (size_t)S * H; i++) tau[S + 8 + i] = frnd() * 2.5f;
            if (cs.bf16_in) {
                for (float &v : q)  v = round_bf16_host(v);
                for (float &v : kt) v = round_bf16_host(v);
                for (float &v : vt) v = round_bf16_host(v);
            } else if (kv_mode == 1) {
                kv16_round(kt.data(), (int64_t)pb * kvo);
                kv16_round(vt.data(), (int64_t)pb * kvo);
            }

            const size_t nr = (size_t)KV * cap * hd;
            std::vector<float> kr_f(nr, 0.f), vr_f(nr, 0.f);
            for (int t = 0; t < Tn; t++) {
                if (kv_mode == 1 && t >= pb) break;
                for (int h = 0; h < KV; h++) {
                    memcpy(&kr_f[((size_t)h * cap + (t % cap)) * hd], &kt[(size_t)t * kvo + h * hd], hd * 4u);
                    memcpy(&vr_f[((size_t)h * cap + (t % cap)) * hd], &vt[(size_t)t * kvo + h * hd], hd * 4u);
                }
            }
            CcBuf *bk = nullptr, *bv = nullptr, *bkvs = nullptr;
            size_t vs_off = (size_t)S * kvo;
            if (kv_mode == 1) {
                std::vector<uint16_t> kh(nr), vh(nr);
                kv16_pack(kh.data(), kr_f.data(), (int64_t)nr);
                kv16_pack(vh.data(), vr_f.data(), (int64_t)nr);
                bk = L4->buf(nr * 2u, CC_DEV); bv = L4->buf(nr * 2u, CC_DEV);
                L4->begin(); L4->write(bk, 0, kh.data(), nr * 2u); L4->write(bv, 0, vh.data(), nr * 2u); L4->submit(1);
                std::vector<float> scr(2u * vs_off);
                memcpy(&scr[0], &kt[(size_t)pb * kvo], vs_off * 4u);
                memcpy(&scr[vs_off], &vt[(size_t)pb * kvo], vs_off * 4u);
                bkvs = upf(scr);
            } else {
                bk = upf(kr_f); bv = upf(vr_f);
                bkvs = bk;
            }
            CcBuf *bq = upf(q), *br = upf(r), *bp = upf(relp), *bt = upf(tau), *bg = cs.gate ? upf(gt) : nullptr;
            CcBuf *bo_ref = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcBuf *bo_tc1 = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcBuf *bo_tc2 = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcBuf *bo_off = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcRelAttn pa = {S, H, KV, hd, pb, cap, cs.win, cs.ext, dr, 0, H * hd, 0, H * hd, 0, 0,
                            0, (int)vs_off, kvo, 0, H * dr, 0, 0, 1.f / sqrtf((float)hd), cs.sink, cs.sink ? (S + 8) : 0};

            setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "0", 1);
            int ok_r = L4->begin() && L4->ink2_relattn_pf(bq, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                                        bo_ref, br, bp, bt, bg, &pa) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "1", 1);
            int ok_1 = L4->begin() && L4->ink2_relattn_pf(bq, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                                        bo_tc1, br, bp, bt, bg, &pa) && L4->submit(1);
            int ok_2 = L4->begin() && L4->ink2_relattn_pf(bq, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                                        bo_tc2, br, bp, bt, bg, &pa) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "0", 1);
            int ok_0 = L4->begin() && L4->ink2_relattn_pf(bq, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                                        bo_off, br, bp, bt, bg, &pa) && L4->submit(1);

            std::vector<float> y_ref = down(bo_ref, 0, (size_t)S * H * hd);
            std::vector<float> y_tc1 = down(bo_tc1, 0, (size_t)S * H * hd);
            std::vector<float> y_tc2 = down(bo_tc2, 0, (size_t)S * H * hd);
            std::vector<float> y_off = down(bo_off, 0, (size_t)S * H * hd);

            double max_abs = 0.0;
            for (size_t i = 0; i < y_ref.size(); i++) {
                if (!std::isfinite(y_tc1[i])) { max_abs = 1e30; break; }
                max_abs = fmax(max_abs, fabs((double)y_tc1[i] - (double)y_ref[i]));
            }
            const double rel_err = rel_to_max(y_tc1.data(), y_ref.data(), y_ref.size());
            const double bound_abs = cs.bf16_in ? 4e-3 : 8e-3;
            char tag[128];
            snprintf(tag, sizeof tag, "tc-%s kv16=%d max|diff| (rel=%.2e)", cs.label, kv_mode, rel_err);
            check(ok_r && ok_1 ? max_abs : 1e30, bound_abs, tag);
            snprintf(tag, sizeof tag, "det-%s kv16=%d", cs.label, kv_mode);
            check_bits(y_tc1, y_tc2, ok_1 && ok_2, tag);
            snprintf(tag, sizeof tag, "off-%s kv16=%d", cs.label, kv_mode);
            check_bits(y_ref, y_off, ok_r && ok_0, tag);

            if (kv_mode == 1) L4->free(bkvs);
            if (bg) L4->free(bg);
            CcBuf *all[] = {bk, bv, bq, br, bp, bt, bo_ref, bo_tc1, bo_tc2, bo_off};
            for (CcBuf *b : all) L4->free(b);
        }
    }
    if (has_kv16) L4->relattn_kv16(0);
    if (saved_flash_attn.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    else setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", saved_flash_attn.c_str(), 1);
}

static void test_qr_clip_bits(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_relattn_pf || !L4->ink2_qr_clip_pf ||
        L4->size < offsetof(ColiCudaInk2ChainOps, ink2_relattn_qr_pf) + sizeof L4->ink2_relattn_qr_pf ||
        !L4->ink2_relattn_qr_pf) {
        printf("  skip tc-v2 on sm_%d0\n", cc_maj);
        return;
    }
    const char *prev_flash_attn = getenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    const char *prev_qr_clip = getenv("COLI_CUDA_INK2_PREFILL_QR_CLIP");
    const char *prev_imma = getenv("COLI_CUDA_INK2_PREFILL_IMMA");
    const std::string saved_flash_attn = prev_flash_attn ? prev_flash_attn : "";
    const std::string saved_qr_clip = prev_qr_clip ? prev_qr_clip : "";
    const std::string saved_imma = prev_imma ? prev_imma : "";
    setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "1", 1);
    setenv("COLI_CUDA_INK2_PREFILL_IMMA", "0", 1);

    struct QrClipCase { int S, pb, win, cap, ext, sink, gate; float qk_thr, rel_thr; const char *label; };
    const QrClipCase cases[] = {
        { 512,    0,    0,  648, 1024, 1, 0,  2.2f, 0.8f, "pb0-glob-512-bind"},
        { 512,    0, 1024, 1024, 1024, 1, 1, 50.0f, 9.0f, "pb0-slid-512-nobind"},
        { 131, 2048, 1024, 1024, 1024, 0, 1,  2.5f, 0.9f, "nw3-slid-131-sink0"},
        {  76, 8192,    0, 8512, 1024, 1, 1,  2.0f, 0.7f, "nw3-glob-76-8k"},
        { 293, 2048, 1024, 1024, 1024, 1, 1,  2.4f, 0.8f, "nw6-slid-293-chat2"},
        {1024, 1536, 1024, 1024, 1024, 1, 1,  2.3f, 0.9f, "nw6-slid-1024-wrap"},
        {2043, 6144,    0, 8384, 1024, 1, 1,  2.1f, 0.7f, "nw6-glob-2043-6k"},
    };
    const int H = 24, KV = 8, hd = 128, dr = 16, kvo = KV * hd;
    const int has_kv16 = L4->size >= offsetof(ColiCudaInk2ChainOps, relattn_kv16) + sizeof L4->relattn_kv16 &&
                         L4->relattn_kv16 != nullptr;

    for (int kv_mode : {0, 1}) {
        if (kv_mode == 1 && !has_kv16) continue;
        if (has_kv16) L4->relattn_kv16(kv_mode);
        for (const QrClipCase &cs : cases) {
            const int S = cs.S, pb = cs.pb, cap = cs.cap, Tn = pb + S;
            const int o_qc = 3, o_rc = o_qc + H * hd + 5, o_relp = o_rc + H * dr + 8;
            std::vector<float> prm((size_t)o_relp + (size_t)dr * cs.ext, 0.6f);
            for (float &v : prm) v = frnd() * 0.8f;
            std::vector<float> q = fvec((size_t)S * H * hd, 1.4f);
            std::vector<float> r = fvec((size_t)S * H * dr, 1.3f);
            std::vector<float> kt = fvec((size_t)Tn * kvo, 0.9f);
            std::vector<float> vt = fvec((size_t)Tn * kvo, 0.9f);
            std::vector<float> gt = fvec((size_t)S * H * hd, 1.2f);
            std::vector<float> tau((size_t)S + 8u + (size_t)S * H, 1.f);
            for (int s = 0; s < S; s++) tau[s] = 1.f + (rnd() % 600) / 2000.f;
            for (size_t i = 0; i < (size_t)S * H; i++) tau[S + 8 + i] = frnd() * 2.5f;
            if (kv_mode == 1) {
                kv16_round(kt.data(), (int64_t)pb * kvo);
                kv16_round(vt.data(), (int64_t)pb * kvo);
            }
            const size_t nr = (size_t)KV * cap * hd, vs_off = (size_t)S * kvo;
            std::vector<float> kr_f(nr, 0.f), vr_f(nr, 0.f);
            for (int t = 0; t < Tn; t++) {
                if (kv_mode == 1 && t >= pb) break;
                for (int h = 0; h < KV; h++) {
                    memcpy(&kr_f[((size_t)h * cap + (t % cap)) * hd], &kt[(size_t)t * kvo + h * hd], hd * 4u);
                    memcpy(&vr_f[((size_t)h * cap + (t % cap)) * hd], &vt[(size_t)t * kvo + h * hd], hd * 4u);
                }
            }
            CcBuf *bk = nullptr, *bv = nullptr, *bkvs = nullptr;
            if (kv_mode == 1) {
                std::vector<uint16_t> kh(nr), vh(nr);
                kv16_pack(kh.data(), kr_f.data(), (int64_t)nr);
                kv16_pack(vh.data(), vr_f.data(), (int64_t)nr);
                bk = L4->buf(nr * 2u, CC_DEV); bv = L4->buf(nr * 2u, CC_DEV);
                L4->begin(); L4->write(bk, 0, kh.data(), nr * 2u); L4->write(bv, 0, vh.data(), nr * 2u); L4->submit(1);
                std::vector<float> scr(2u * vs_off);
                memcpy(&scr[0], &kt[(size_t)pb * kvo], vs_off * 4u);
                memcpy(&scr[vs_off], &vt[(size_t)pb * kvo], vs_off * 4u);
                bkvs = upf(scr);
            } else {
                bk = upf(kr_f); bv = upf(vr_f); bkvs = bk;
            }
            CcBuf *bq_ref = upf(q), *br_ref = upf(r);
            CcBuf *bq_new = upf(q), *br_new = upf(r);
            CcBuf *bprm = upf(prm), *bt = upf(tau), *bg = cs.gate ? upf(gt) : nullptr;
            CcBuf *bo_ref = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcBuf *bo_new = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
            CcRelAttn pa = {S, H, KV, hd, pb, cap, cs.win, cs.ext, dr, 0, H * hd, 0, H * hd, 0, 0,
                            0, (int)vs_off, kvo, 0, H * dr, o_relp, 0, 1.f / sqrtf((float)hd), cs.sink, cs.sink ? (S + 8) : 0};

            setenv("COLI_CUDA_INK2_PREFILL_QR_CLIP", "0", 1);
            int ok_r = L4->begin() &&
                       L4->ink2_qr_clip_pf(bq_ref, br_ref, bprm, S, H, o_qc, o_rc, cs.qk_thr, cs.rel_thr) &&
                       L4->ink2_relattn_pf(bq_ref, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                          bo_ref, br_ref, bprm, bt, bg, &pa) &&
                       L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_QR_CLIP", "1", 1);
            int ok_m = L4->begin() &&
                       L4->ink2_relattn_qr_pf(bq_new, bk, bv, kv_mode ? bkvs : bk, kv_mode ? bkvs : bv,
                                             bo_new, br_new, bprm, bt, bg, &pa,
                                             o_qc, o_rc, cs.qk_thr, cs.rel_thr) &&
                       L4->submit(1);
            char tag[128];
            snprintf(tag, sizeof tag, "0bit-%s kv16=%d", cs.label, kv_mode);
            check_bits(down(bo_ref, 0, (size_t)S * H * hd), down(bo_new, 0, (size_t)S * H * hd), ok_r && ok_m, tag);

            if (kv_mode == 1) L4->free(bkvs);
            if (bg) L4->free(bg);
            CcBuf *all[] = {bk, bv, bq_ref, br_ref, bq_new, br_new, bprm, bt, bo_ref, bo_new};
            for (CcBuf *b : all) L4->free(b);
        }
    }
    if (has_kv16) L4->relattn_kv16(0);
    if (saved_flash_attn.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    else setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", saved_flash_attn.c_str(), 1);
    if (saved_qr_clip.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_QR_CLIP");
    else setenv("COLI_CUDA_INK2_PREFILL_QR_CLIP", saved_qr_clip.c_str(), 1);
    if (saved_imma.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_IMMA");
    else setenv("COLI_CUDA_INK2_PREFILL_IMMA", saved_imma.c_str(), 1);
}

static void test_moe_cpasync_bits(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_prefill_moe_vm_prep || !L4->ink2_prefill_moe_vm_scatter) {
        printf("  skip moe-mt16 on sm_%d0\n", cc_maj);
        return;
    }
    const char *prev_moe_cpasync = getenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC");
    const char *prev_imma = getenv("COLI_CUDA_INK2_PREFILL_IMMA");
    const std::string saved_moe_cpasync = prev_moe_cpasync ? prev_moe_cpasync : "";
    const std::string saved_imma = prev_imma ? prev_imma : "";
    setenv("COLI_CUDA_INK2_PREFILL_IMMA", "0", 1);
    const int D = 2304, I = 1152, E = 128, K = 8;
    const int fmts[2] = {140, 108};
    for (int fi = 0; fi < 2; fi++) {
        const int fmt = fmts[fi];
        const int xscaled = (fmt == 140) ? 1 : 0;
        const size_t rb_gu = fmt == 140 ? (size_t)(D / 64) * 36u : (size_t)(D / 32) * 34u;
        const size_t rb_dn = fmt == 140 ? (size_t)(I / 64) * 36u : (size_t)(I / 32) * 34u;
        const size_t bytes_gu = (size_t)I * rb_gu, bytes_dn = (size_t)D * rb_dn;
        uint32_t rng = fmt == 140 ? 0x25f04bbcu : 0x25080bbcu;
        auto rnd = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        auto fill_w = [&](std::vector<uint8_t> &buf, int rows, size_t rb) {
            buf.resize((size_t)rows * rb);
            for (int r = 0; r < rows; r++) {
                uint8_t *p = buf.data() + (size_t)r * rb;
                if (fmt == 140) {
                    const int nb = (int)(rb / 36u);
                    for (int b = 0; b < nb; b++) {
                        uint32_t *w = reinterpret_cast<uint32_t *>(p + (size_t)b * 36u);
                        uint32_t sc = 0;
                        for (int s = 0; s < 4; s++) sc |= ((0x30u + (rnd() & 0x17u)) << (8 * s));
                        w[0] = sc;
                        for (int k = 1; k < 9; k++) w[k] = rnd();
                    }
                } else {
                    const int nb = (int)(rb / 34u);
                    for (int b = 0; b < nb; b++) {
                        uint8_t *blk = p + (size_t)b * 34u;
                        uint16_t dh = (uint16_t)(0x2c00u + (rnd() & 0x07ffu));
                        memcpy(blk, &dh, 2);
                        for (int k = 2; k < 34; k++) blk[k] = (uint8_t)(rnd() & 0xffu);
                    }
                }
            }
        };
        const int U = 16;
        std::vector<CcBuf *> bg(U), bu(U), bd(U);
        std::vector<uint8_t> hbuf;
        for (int u = 0; u < U; u++) {
            fill_w(hbuf, I, rb_gu); bg[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bg[u], 0, hbuf.data(), bytes_gu); L4->submit(1);
            fill_w(hbuf, I, rb_gu); bu[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bu[u], 0, hbuf.data(), bytes_gu); L4->submit(1);
            fill_w(hbuf, D, rb_dn); bd[u] = L4->buf(bytes_dn, CC_DEV); L4->begin(); L4->write(bd[u], 0, hbuf.data(), bytes_dn); L4->submit(1);
        }
        std::vector<CcExpert> tabh_uniq(U), tabh(E);
        memset(tabh_uniq.data(), 0, U * sizeof(CcExpert));
        for (int u = 0; u < U; u++) {
            tabh_uniq[u].g = L4->dev_addr(bg[u]);
            tabh_uniq[u].u = L4->dev_addr(bu[u]);
            tabh_uniq[u].d = L4->dev_addr(bd[u]);
            tabh_uniq[u].planar = 0;
        }
        char dm_on = 1;
        L4->begin(); L4->ink2_expert_repack(tabh_uniq.data(), &fmt, &fmt, &dm_on, 1, U, D, I, 16); L4->submit(1);
        for (int e = 0; e < E; e++) tabh[e] = tabh_uniq[e % U];

        const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255u) & ~(size_t)255u;
        std::vector<float> xgsc(E), xdsc(E), esch(2 * E), rbias(E);
        for (int e = 0; e < E; e++) {
            xgsc[e] = xscaled ? (0.5f + 0.015625f * (float)(e & 31)) : 1.f;
            xdsc[e] = xscaled ? (0.75f + 0.0078125f * (float)(e & 15)) : 1.f;
            esch[2 * e + 0] = xgsc[e];
            esch[2 * e + 1] = xdsc[e];
            rbias[e] = ((int)(rnd() % 201) - 100) / 500.f;
        }
        CcBuf *bprm = upf(rbias);
        CcBuf *btab = L4->buf(esc_off + 2u * E * sizeof(float), CC_DEV);
        L4->begin();
        L4->write(btab, 0, tabh.data(), E * sizeof(CcExpert));
        L4->write(btab, esc_off / 4u, esch.data(), 2u * E * sizeof(float));
        L4->submit(1);

        const int n_wins = 3;
        int win_rows[3] = {192, 320, 160};
        int win_ofs[3]  = {0, 192, 512};
        const int M_sb = 672;
        std::vector<float> hx((size_t)M_sb * D), hlg((size_t)M_sb * E);
        for (float &v : hx) v = ((int)(rnd() % 2001) - 1000) / 500.f;
        for (int s = 0; s < M_sb; s++) {
            float *lg = hlg.data() + (size_t)s * E;
            for (int e = 0; e < E; e++) lg[e] = -4.f + ((int)(rnd() % 401) - 200) / 200.f;
            lg[0] = 8.0f; /* Single128 (>128 rows) */
            if (s < 88) lg[1] = 7.5f; /* Rows64 */
            if (s < 24) lg[2] = 7.0f; /* Rows32 */
        }
        CcBuf *bx_f32 = upf(hx), *bx_f16 = L4->buf((size_t)M_sb * D * 2u, CC_DEV);
        L4->begin(); L4->ink2_f32_to_f16(bx_f32, bx_f16, 0, (size_t)M_sb * D); L4->submit(1);
        CcBuf *blg_sb = upf(hlg);
        CcBuf *bcnt_vm = L4->buf((size_t)n_wins * 128u * sizeof(int), CC_DOWN);

        for (int fp16_nq : {0, 1}) {
            CcInk2PrefillMoeVm probe = {};
            probe.M_sb = M_sb; probe.n_wins = n_wins; probe.E = E; probe.K = K; probe.D = D; probe.I = I;
            probe.win_rows = win_rows; probe.nq_is_fp16 = fp16_nq;
            int ok_p = L4->ink2_prefill_moe_vm_prep(nullptr, &probe);
            CcBuf *by0 = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
            CcBuf *by1 = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
            auto run_vm = [&](const char *sw, CcBuf *by_dst) -> int {
                setenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC", sw, 1);
                int ok = ok_p && L4->begin();
                for (int w = 0; w < n_wins && ok; w++) {
                    CcBuf *vw_lg = L4->buf_view(nullptr, blg_sb, (size_t)win_ofs[w] * E * 4u, (size_t)win_rows[w] * E * 4u);
                    CcInk2PfRouteWin rw = {win_rows[w], E, K, w, n_wins, win_ofs[w], M_sb, 0u, 1.25f, 0, NULL, NULL};
                    ok = vw_lg && L4->ink2_pf_route_win(vw_lg, bprm, bcnt_vm, &rw);
                    L4->free(vw_lg);
                }
                ok = ok && L4->submit(1);
                if (!ok) return 0;
                CcInk2PrefillMoeVm vm = {};
                vm.M_sb = M_sb; vm.n_wins = n_wins; vm.E = E; vm.K = K; vm.D = D; vm.I = I;
                vm.fmt = fmt; vm.fmt_d = fmt; vm.xscaled = xscaled; vm.host_fma = 1;
                vm.act_a = 20.f; vm.act_b = 20.f;
                vm.tabh = tabh.data();
                vm.xgsc = xscaled ? xgsc.data() : nullptr;
                vm.xdsc = xscaled ? xdsc.data() : nullptr;
                vm.win_rows = win_rows; vm.win_ofs = win_ofs; vm.win_cnt = (const int *)L4->ptr(bcnt_vm);
                vm.moe_rows = 1; vm.nq_is_fp16 = fp16_nq;
                CcBuf *vw_mo = nullptr;
                ok = L4->begin() && L4->ink2_prefill_moe_vm_prep(fp16_nq ? bx_f16 : bx_f32, &vm);
                for (int w = 0; w < n_wins && ok; w++) {
                    ok = L4->ink2_prefill_moe_vm_scatter(&vw_mo, w, win_rows[w], win_ofs[w], K, D, 1, 0) &&
                         L4->copy(by_dst, (size_t)win_ofs[w] * D, vw_mo, 0, (size_t)win_rows[w] * D);
                }
                ok = ok && L4->ink2_prefill_moe_vm_scatter(&vw_mo, -1, 0, 0, K, D, 1, 1) && L4->submit(1);
                L4->free(vw_mo);
                return ok;
            };
            int ok0 = run_vm("0", by0), ok1 = run_vm("1", by1);
            char tag[96];
            snprintf(tag, sizeof tag, "vm-0bit fmt=%d fp16_nq=%d", fmt, fp16_nq);
            check_bits(down(by0, 0, hx.size()), down(by1, 0, hx.size()), ok0 && ok1, tag);
            L4->free(by0); L4->free(by1);
        }

        CcBuf *all[] = {bprm, btab, bx_f32, bx_f16, blg_sb, bcnt_vm};
        for (CcBuf *b : all) L4->free(b);
        for (int u = 0; u < U; u++) { L4->free(bg[u]); L4->free(bu[u]); L4->free(bd[u]); }
    }
    if (saved_moe_cpasync.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC");
    else setenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC", saved_moe_cpasync.c_str(), 1);
    if (saved_imma.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_IMMA");
    else setenv("COLI_CUDA_INK2_PREFILL_IMMA", saved_imma.c_str(), 1);
}

static void test_f16_oproj_bits(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_qkrvag_f16x_pf || !L4->ink2_q8_gemm_f16x_pf ||
        !L4->ink2_relattn_qr_f16o_pf || !L4->ink2_norm_multi_f16 || !L4->ink2_mix_norm_f16 ||
        !L4->ink2_mix_multi_norm_f16 || !L4->ink2_discard_l2_3) {
        printf("  skip fusions on sm_%d0\n", cc_maj);
        return;
    }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    const char *prev_f16_oproj = getenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ");
    const char *prev_imma = getenv("COLI_CUDA_INK2_PREFILL_IMMA");
    const std::string saved_f16_oproj = prev_f16_oproj ? prev_f16_oproj : "";
    const std::string saved_imma = prev_imma ? prev_imma : "";
    setenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ", "1", 1);
    setenv("COLI_CUDA_INK2_PREFILL_IMMA", "0", 1);

    const int D = 2304, H = 24, KV = 8, hd = 128, dr = 16, kvo = KV * hd;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);
    auto make_q8 = [&](int I, int O) -> ColiCudaTensor * {
        const size_t rb = (size_t)(I / 32) * 34;
        std::vector<uint8_t> w((size_t)O * rb);
        for (size_t k = 0; k < w.size(); k++) w[k] = (uint8_t)(rnd() & 255);
        for (int o = 0; o < O; o++) for (size_t b = 0; b + 34 <= rb; b += 34) {
            w[(size_t)o * rb + b] = 0x00;
            w[(size_t)o * rb + b + 1] = (uint8_t)(0x24 + (rnd() % 3));
        }
        ColiCudaTensor *t = nullptr;
        if (!coli_cuda_tensor_upload(&t, w.data(), nullptr, 108, I, O, 0)) { printf("  FAIL q8 upload\n"); fails++; }
        return t;
    };

    /* 1. norms and mixes that write FP32 and FP16 at once, qkrvag_f16x_pf and f32_to_f16: bit-identical */
    const int O5[5] = {3072, 1024, 1024, 384, 3072};
    ColiCudaTensor *t5[5];
    for (int j = 0; j < 5; j++) t5[j] = make_q8(D, O5[j]);
    if (L4->ink2_dense_q8_repack) {
        L4->begin(); L4->ink2_dense_q8_repack(t5, 5, 16); L4->submit(1);
    }
    const int maxS = 1024, nb = 3;
    std::vector<float> hx = fvec((size_t)maxS * D, 2.0f);
    std::vector<float> hblk = fvec((size_t)maxS * nb * D, 1.8f);
    std::vector<float> hx1 = fvec((size_t)maxS * D, 1.7f), hx2 = fvec((size_t)maxS * D, 1.7f);
    std::vector<float> hprm = fvec(6u * D, 1.1f);
    CcBuf *bx = upf(hx), *bblk = upf(hblk), *bx1 = upf(hx1), *bx2 = upf(hx2), *bprm = upf(hprm);
    CcBuf *bnq0 = L4->buf((size_t)maxS * D * 4u, CC_DEV), *bnk0 = L4->buf((size_t)maxS * D * 4u, CC_DEV), *bnv0 = L4->buf((size_t)maxS * D * 4u, CC_DEV);
    CcBuf *bnq1 = L4->buf((size_t)maxS * D * 4u, CC_DEV), *bnk1 = L4->buf((size_t)maxS * D * 4u, CC_DEV), *bnv1 = L4->buf((size_t)maxS * D * 4u, CC_DEV);
    CcBuf *ba = L4->buf((size_t)maxS * D * 4u, CC_DEV), *bkvs = L4->buf((size_t)maxS * D * 2u, CC_DEV);
    CcBuf *byq0 = L4->buf((size_t)maxS * O5[0] * 4u, CC_DEV), *bykv0 = L4->buf((size_t)maxS * (O5[1] + O5[2]) * 4u, CC_DEV);
    CcBuf *byr0 = L4->buf((size_t)maxS * O5[3] * 4u, CC_DEV), *bygt0 = L4->buf((size_t)maxS * O5[4] * 4u, CC_DEV);
    CcBuf *byq1 = L4->buf((size_t)maxS * O5[0] * 4u, CC_DEV), *bykv1 = L4->buf((size_t)maxS * (O5[1] + O5[2]) * 4u, CC_DEV);
    CcBuf *byr1 = L4->buf((size_t)maxS * O5[3] * 4u, CC_DEV), *bygt1 = L4->buf((size_t)maxS * O5[4] * 4u, CC_DEV);
    CcBuf *bvm0 = L4->buf((size_t)maxS * D * 2u, CC_DEV), *bvm1 = L4->buf((size_t)maxS * D * 2u, CC_DEV);

    for (int S : {64, 512, 1024}) {
        const size_t vs = (size_t)S * O5[1];
        /* (a) mix_multi_norm_f16 -> qkrvag_f16x_pf vs mix_multi_norm -> qkrvag_pf */
        CcInk2MixMulti mm = {S, D, nb, 3, 0, D, 0, nb * D, 0, D, mix_eps, scale};
        int ok0 = L4->begin() &&
                  L4->ink2_mix_multi_norm(bx, bblk, bprm, bnq0, bnk0, bnv0, &mm, 3 * D, 4 * D, 5 * D, norm_eps) &&
                  L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bnq0, bnk0, bnv0, byq0, bykv0, vs, byr0, bygt0, S) &&
                  L4->submit(1);
        int ok1 = L4->ink2_qkrvag_f16x_ok(t5[0], t5[1], t5[2], t5[3], t5[4], S) && L4->begin() &&
                  L4->ink2_mix_multi_norm_f16(bx, bblk, bprm, bnq1, bnk1, bnv1, ba, 0, ba, (size_t)S * D, bkvs, 0, 1,
                                             &mm, 3 * D, 4 * D, 5 * D, norm_eps) &&
                  L4->ink2_discard_l2_3(bnq1, bnk1, bnv1, (size_t)S * D * 4u) &&
                  (L4->ink2_qkrvag_f16x_pf(t5[0], t5[1], t5[2], t5[3], t5[4], ba, 0, ba, (size_t)S * D, bkvs, 0,
                                          byq1, bykv1, vs, byr1, bygt1, S) == 1) &&
                  L4->submit(1);
        char tag[96];
        snprintf(tag, sizeof tag, "mm3-5mat S=%d", S);
        check_bits(down(byq0, 0, (size_t)S * O5[0]), down(byq1, 0, (size_t)S * O5[0]), ok0 && ok1, tag);
        check_bits(down(bykv0, 0, (size_t)S * (O5[1] + O5[2])), down(bykv1, 0, (size_t)S * (O5[1] + O5[2])), ok0 && ok1, tag);
        check_bits(down(byr0, 0, (size_t)S * O5[3]), down(byr1, 0, (size_t)S * O5[3]), ok0 && ok1, tag);
        check_bits(down(bygt0, 0, (size_t)S * O5[4]), down(bygt1, 0, (size_t)S * O5[4]), ok0 && ok1, tag);

        /* (b) norm_multi_f16 omitting y1/y2 (local && msg) -> qkrvag_f16x_pf */
        CcInk2NormMulti nm = {S, D, 3, 0, 0, 0, {3 * D, 3 * D, 3 * D}, norm_eps, 1.f};
        ok0 = L4->begin() &&
              L4->ink2_norm_multi(bx, bx1, bx2, bprm, bnq0, bnk0, bnv0, &nm) &&
              L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bnq0, bnk0, bnv0, byq0, bykv0, vs, byr0, bygt0, S) &&
              L4->submit(1);
        ok1 = L4->begin() &&
              L4->ink2_norm_multi_f16(bx, bx1, bx2, bprm, bnq1, nullptr, nullptr, ba, 0, ba, (size_t)S * D, bkvs, 0, 1, &nm) &&
              (L4->ink2_qkrvag_f16x_pf(t5[0], t5[1], t5[2], t5[3], t5[4], ba, 0, ba, (size_t)S * D, bkvs, 0,
                                      byq1, bykv1, vs, byr1, bygt1, S) == 1) &&
              L4->submit(1);
        snprintf(tag, sizeof tag, "nm3-noy12-5mat S=%d", S);
        check_bits(down(bnq0, 0, (size_t)S * D), down(bnq1, 0, (size_t)S * D), ok0 && ok1, tag);
        check_bits(down(bykv0, 0, (size_t)S * (O5[1] + O5[2])), down(bykv1, 0, (size_t)S * (O5[1] + O5[2])), ok0 && ok1, tag);

        /* (c) mix_norm_f16 (h_clamp=0) vs mix_norm + ink2_f32_to_f16 */
        CcInk2Mix mp = {S, D, nb, 0, D, 0, nb * D, 0, 0, D, mix_eps, scale};
        ok0 = L4->begin() &&
              L4->ink2_mix_norm(bx, bblk, bprm, bnq0, &mp, 3 * D, norm_eps, 1.f) &&
              L4->ink2_f32_to_f16(bnq0, bvm0, 0, (size_t)S * D) &&
              L4->submit(1);
        ok1 = L4->begin() &&
              L4->ink2_mix_norm_f16(bx, bblk, bprm, bnq1, bvm1, 0, 0, &mp, 3 * D, norm_eps, 1.f) &&
              L4->submit(1);
        snprintf(tag, sizeof tag, "post-vmf16 S=%d", S);
        check_bits(down(bvm0, 0, ((size_t)S * D) >> 1), down(bvm1, 0, ((size_t)S * D) >> 1), ok0 && ok1, tag);
    }

    /* 2. Strike 1: relattn_qr_f16o_pf -> q8_gemm_f16x_pf vs relattn_qr_pf -> matmul */
    ColiCudaTensor *t_o = make_q8(H * hd, D);
    if (L4->ink2_dense_q8_repack) {
        L4->begin(); L4->ink2_dense_q8_repack(&t_o, 1, 16); L4->submit(1);
    }
    if (L4->relattn_kv16) L4->relattn_kv16(1);
    for (int S : {131, 512}) {
        const int pb = 256, cap = 1024, Tn = pb + S;
        const int o_qc = 0, o_rc = H * hd, o_relp = o_rc + H * dr;
        std::vector<float> aprm((size_t)o_relp + (size_t)H * 64u * dr, 1.f);
        for (size_t k = 0; k < aprm.size(); k++) aprm[k] = 0.25f + (rnd() % 1000) / 1000.f;
        std::vector<float> q = fvec((size_t)S * H * hd, 1.4f), r = fvec((size_t)S * H * dr, 1.3f);
        std::vector<float> kt = fvec((size_t)Tn * kvo, 0.9f), vt = fvec((size_t)Tn * kvo, 0.9f);
        std::vector<float> gt = fvec((size_t)S * H * hd, 1.2f);
        std::vector<float> tau((size_t)S + 8u + (size_t)S * H, 1.1f);
        kv16_round(kt.data(), (int64_t)pb * kvo);
        kv16_round(vt.data(), (int64_t)pb * kvo);
        const size_t nr = (size_t)KV * cap * hd, vs_off = (size_t)S * kvo;
        std::vector<float> kr_f(nr, 0.f), vr_f(nr, 0.f);
        for (int t = 0; t < pb; t++) for (int h = 0; h < KV; h++) {
            memcpy(&kr_f[((size_t)h * cap + t) * hd], &kt[(size_t)t * kvo + h * hd], hd * 4u);
            memcpy(&vr_f[((size_t)h * cap + t) * hd], &vt[(size_t)t * kvo + h * hd], hd * 4u);
        }
        std::vector<uint16_t> kh(nr), vh(nr);
        kv16_pack(kh.data(), kr_f.data(), (int64_t)nr);
        kv16_pack(vh.data(), vr_f.data(), (int64_t)nr);
        CcBuf *bk = L4->buf(nr * 2u, CC_DEV), *bv = L4->buf(nr * 2u, CC_DEV);
        L4->begin(); L4->write(bk, 0, kh.data(), nr * 2u); L4->write(bv, 0, vh.data(), nr * 2u); L4->submit(1);
        std::vector<float> scr(2u * vs_off);
        memcpy(&scr[0], &kt[(size_t)pb * kvo], vs_off * 4u);
        memcpy(&scr[vs_off], &vt[(size_t)pb * kvo], vs_off * 4u);
        CcBuf *bkvs_a = upf(scr), *bq0 = upf(q), *br0 = upf(r), *bq1 = upf(q), *br1 = upf(r);
        CcBuf *baprm = upf(aprm), *bt = upf(tau), *bg = upf(gt);
        CcBuf *bctx0 = L4->buf((size_t)S * H * hd * 4u, CC_DEV), *bctx1 = L4->buf((size_t)S * H * hd * 2u, CC_DEV);
        CcBuf *bout0 = L4->buf((size_t)S * D * 4u, CC_DEV), *bout1 = L4->buf((size_t)S * D * 4u, CC_DEV);
        CcRelAttn pa = {S, H, KV, hd, pb, cap, 512, 64, dr, 0, H * hd, 0, H * hd, 0, 0,
                        0, (int)vs_off, kvo, 0, H * dr, o_relp, 0, 1.f / sqrtf((float)hd), 1, S + 8};
        int ok_r = L4->begin() &&
                   L4->ink2_relattn_qr_pf(bq0, bk, bv, bkvs_a, bkvs_a, bctx0, br0, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f) &&
                   L4->matmul(t_o, bctx0, 0, bout0, 0, S) &&
                   L4->submit(1);
        int ok_f = L4->ink2_q8_f16x_ok(t_o, S) && L4->begin() &&
                   (L4->ink2_relattn_qr_f16o_pf(bq1, bk, bv, bkvs_a, bkvs_a, bctx1, br1, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f, 1) == 2) &&
                   (L4->ink2_q8_gemm_f16x_pf(t_o, bctx1, 0, bout1, 0, S) == 1) &&
                   L4->submit(1);
        char tag[96];
        snprintf(tag, sizeof tag, "f16o-oproj S=%d", S);
        check_bits(down(bout0, 0, (size_t)S * D), down(bout1, 0, (size_t)S * D), ok_r && ok_f, tag);
        CcBuf *a_free[] = {bk, bv, bkvs_a, bq0, br0, bq1, br1, baprm, bt, bg, bctx0, bctx1, bout0, bout1};
        for (CcBuf *b : a_free) L4->free(b);
    }
    if (L4->relattn_kv16) L4->relattn_kv16(0);

    if (L4->ink2_dense_q8_repack) {
        L4->begin();
        L4->ink2_dense_q8_repack(t5, 5, 0);
        L4->ink2_dense_q8_repack(&t_o, 1, 0);
        L4->submit(1);
    }
    for (int j = 0; j < 5; j++) coli_cuda_tensor_free(t5[j]);
    coli_cuda_tensor_free(t_o);
    CcBuf *all[] = {bx, bblk, bx1, bx2, bprm, bnq0, bnk0, bnv0, bnq1, bnk1, bnv1, ba, bkvs,
                    byq0, bykv0, byr0, bygt0, byq1, bykv1, byr1, bygt1, bvm0, bvm1};
    for (CcBuf *b : all) L4->free(b);

    if (saved_f16_oproj.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ");
    else setenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ", saved_f16_oproj.c_str(), 1);
    if (saved_imma.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_IMMA");
    else setenv("COLI_CUDA_INK2_PREFILL_IMMA", saved_imma.c_str(), 1);
}

static void test_imma_qual(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_prefill_moe_vm_prep || !L4->ink2_qkrvag_pf ||
        !L4->ink2_q8_gemm_f16x_pf || !L4->ink2_relattn_qr_f16o_pf) {
        printf("  skip imma-qual on sm_%d0\n", cc_maj);
        return;
    }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    const char *prev_moe_cpasync = getenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC");
    const char *prev_f16_oproj = getenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ");
    const char *prev_imma = getenv("COLI_CUDA_INK2_PREFILL_IMMA");
    const std::string saved_moe_cpasync = prev_moe_cpasync ? prev_moe_cpasync : "";
    const std::string saved_f16_oproj = prev_f16_oproj ? prev_f16_oproj : "";
    const std::string saved_imma = prev_imma ? prev_imma : "";
    setenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC", "1", 1);
    setenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ", "1", 1);

    auto check_rmse = [&](const std::vector<float> &ref, const std::vector<float> &got,
                          int ok, double max_rel, const char *label) {
        if (!ok || ref.size() != got.size() || ref.empty()) {
            printf("  FAIL %s: launch/size error\n", label);
            fails++;
            return;
        }
        double num = 0.0, den = 0.0, mx = 0.0;
        int bad_fin = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { bad_fin = 1; break; }
            const double d = (double)got[i] - (double)ref[i];
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
            if (std::fabs(d) > mx) mx = std::fabs(d);
        }
        const double rrmse = std::sqrt(num / (den > 1e-30 ? den : 1e-30));
        const bool pass = !bad_fin && (rrmse <= max_rel);
        printf("  %s %s (rel_rmse=%.6f <= %.4f, max|d|=%.5f)\n",
               pass ? "ok  " : "FAIL", label, rrmse, max_rel, mx);
        if (!pass) fails++;
    };

    const int D = 2304, I = 1152, E = 128, K = 8, H = 24, KV = 8, hd = 128, dr = 16, kvo = KV * hd;

    /* 1. NVFP4 bit-identical (Rows48, Single128 without spills, dec_nvfp4 between the HMMAs) and the Q8_0 IMMA MoE */
    for (int fmt : {140, 108}) {
        const int xscaled = (fmt == 140) ? 1 : 0;
        const size_t rb_gu = fmt == 140 ? (size_t)(D / 64) * 36u : (size_t)(D / 32) * 34u;
        const size_t rb_dn = fmt == 140 ? (size_t)(I / 64) * 36u : (size_t)(I / 32) * 34u;
        const size_t bytes_gu = (size_t)I * rb_gu, bytes_dn = (size_t)D * rb_dn;
        uint32_t rng = fmt == 140 ? 0x27f04aaau : 0x27080aaau;
        auto lrnd = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        auto fill_w = [&](std::vector<uint8_t> &buf, int rows, size_t rb) {
            buf.resize((size_t)rows * rb);
            for (int r = 0; r < rows; r++) {
                uint8_t *row = buf.data() + (size_t)r * rb;
                for (size_t b = 0; b < rb; b++) row[b] = (uint8_t)(lrnd() & 255);
                if (fmt == 140) {
                    for (size_t b = 0; b < rb; b += 36) {
                        row[b + 0] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 1] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 2] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 3] = (uint8_t)(0x28 + (lrnd() % 16));
                    }
                } else {
                    for (size_t b = 0; b < rb; b += 34) {
                        row[b + 0] = 0x00;
                        row[b + 1] = (uint8_t)(0x24 + (lrnd() % 3));
                    }
                }
            }
        };
        const int U = 6;
        CcBuf *bg[U], *bu[U], *bd[U];
        std::vector<CcExpert> tabh_u(U), tabh(E);
        std::vector<uint8_t> tmp;
        for (int u = 0; u < U; u++) {
            fill_w(tmp, I, rb_gu); bg[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bg[u], 0, tmp.data(), bytes_gu); L4->submit(1);
            fill_w(tmp, I, rb_gu); bu[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bu[u], 0, tmp.data(), bytes_gu); L4->submit(1);
            fill_w(tmp, D, rb_dn); bd[u] = L4->buf(bytes_dn, CC_DEV); L4->begin(); L4->write(bd[u], 0, tmp.data(), bytes_dn); L4->submit(1);
            memset(&tabh_u[u], 0, sizeof(CcExpert));
            tabh_u[u].g = L4->dev_addr(bg[u]); tabh_u[u].u = L4->dev_addr(bu[u]); tabh_u[u].d = L4->dev_addr(bd[u]);
        }
        char dm_on = 1;
        L4->begin(); L4->ink2_expert_repack(tabh_u.data(), &fmt, &fmt, &dm_on, 1, U, D, I, 16); L4->submit(1);
        for (int e = 0; e < E; e++) tabh[e] = tabh_u[e % U];

        const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255u) & ~(size_t)255u;
        std::vector<float> xgsc(E), xdsc(E), esch(2 * E), rbias(E);
        for (int e = 0; e < E; e++) {
            xgsc[e] = xscaled ? (0.5f + 0.015625f * (float)(e & 31)) : 1.f;
            xdsc[e] = xscaled ? (0.75f + 0.0078125f * (float)(e & 15)) : 1.f;
            esch[2 * e + 0] = xgsc[e]; esch[2 * e + 1] = xdsc[e];
            rbias[e] = ((int)(lrnd() % 201) - 100) / 500.f;
        }
        CcBuf *bprm = upf(rbias);
        CcBuf *btab = L4->buf(esc_off + 2u * E * sizeof(float), CC_DEV);
        L4->begin(); L4->write(btab, 0, tabh.data(), E * sizeof(CcExpert)); L4->write(btab, esc_off / 4u, esch.data(), 2u * E * sizeof(float)); L4->submit(1);

        const int n_wins = 3, M_sb = 640;
        int win_rows[3] = {192, 256, 192}, win_ofs[3] = {0, 192, 448};
        std::vector<float> hx((size_t)M_sb * D), hlg((size_t)M_sb * E);
        for (float &v : hx) v = ((int)(lrnd() % 2001) - 1000) / 500.f;
        for (int s = 0; s < M_sb; s++) {
            float *lg = hlg.data() + (size_t)s * E;
            for (int e = 0; e < E; e++) lg[e] = -4.f + ((int)(lrnd() % 401) - 200) / 200.f;
            lg[0] = 8.5f;             /* Single128 (full 128 + partial tail) */
            if (s < 192) lg[1] = 8.1f;/* Single128 with M=64 second tile (ni_live=0 on wr=1) */
            if (s < 42)  lg[2] = 7.7f;/* Rows48 (33..48 rows) */
            if (s < 88)  lg[3] = 7.3f;/* Rows64 */
            if (s < 24)  lg[4] = 6.9f;/* Rows32 */
        }
        CcBuf *blg_sb = upf(hlg);
        CcBuf *bcnt_vm = L4->buf((size_t)n_wins * 128u * sizeof(int), CC_DOWN);

        for (int fp16_nq : {0, 1}) {
            CcInk2PrefillMoeVm probe = {};
            probe.M_sb = M_sb; probe.n_wins = n_wins; probe.E = E; probe.K = K; probe.D = D; probe.I = I;
            probe.win_rows = win_rows; probe.nq_is_fp16 = fp16_nq;
            int ok_p = L4->ink2_prefill_moe_vm_prep(nullptr, &probe);
            CcBuf *by_ref = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
            CcBuf *by_new_a = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
            CcBuf *by_new_b = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
            auto run_vm = [&](const char *sw, CcBuf *by_dst) -> int {
                setenv("COLI_CUDA_INK2_PREFILL_IMMA", sw, 1);
                CcBuf *bx_f32 = upf(hx), *bx_f16 = L4->buf((size_t)M_sb * D * 2u, CC_DEV);
                L4->begin(); L4->ink2_f32_to_f16(bx_f32, bx_f16, 0, (size_t)M_sb * D); L4->submit(1);
                int ok = ok_p && L4->begin();
                for (int w = 0; w < n_wins && ok; w++) {
                    CcBuf *vw_lg = L4->buf_view(nullptr, blg_sb, (size_t)win_ofs[w] * E * 4u, (size_t)win_rows[w] * E * 4u);
                    CcInk2PfRouteWin rw = {win_rows[w], E, K, w, n_wins, win_ofs[w], M_sb, 0u, 1.25f, 0, NULL, NULL};
                    ok = vw_lg && L4->ink2_pf_route_win(vw_lg, bprm, bcnt_vm, &rw);
                    L4->free(vw_lg);
                }
                ok = ok && L4->submit(1);
                if (ok) {
                    CcInk2PrefillMoeVm vm = {};
                    vm.M_sb = M_sb; vm.n_wins = n_wins; vm.E = E; vm.K = K; vm.D = D; vm.I = I;
                    vm.fmt = fmt; vm.fmt_d = fmt; vm.xscaled = xscaled; vm.host_fma = 1;
                    vm.act_a = 20.f; vm.act_b = 20.f; vm.tabh = tabh.data();
                    vm.xgsc = xscaled ? xgsc.data() : nullptr; vm.xdsc = xscaled ? xdsc.data() : nullptr;
                    vm.win_rows = win_rows; vm.win_ofs = win_ofs; vm.win_cnt = (const int *)L4->ptr(bcnt_vm);
                    vm.moe_rows = 1; vm.nq_is_fp16 = fp16_nq;
                    CcBuf *vw_mo = nullptr;
                    ok = L4->begin() && L4->ink2_prefill_moe_vm_prep(fp16_nq ? bx_f16 : bx_f32, &vm);
                    for (int w = 0; w < n_wins && ok; w++) {
                        ok = L4->ink2_prefill_moe_vm_scatter(&vw_mo, w, win_rows[w], win_ofs[w], K, D, 1, 0) &&
                             L4->copy(by_dst, (size_t)win_ofs[w] * D, vw_mo, 0, (size_t)win_rows[w] * D);
                    }
                    ok = ok && L4->ink2_prefill_moe_vm_scatter(&vw_mo, -1, 0, 0, K, D, 1, 1) && L4->submit(1);
                    L4->free(vw_mo);
                }
                L4->free(bx_f32); L4->free(bx_f16);
                return ok;
            };
            int ok0 = run_vm("0", by_ref), ok1 = run_vm("1", by_new_a), ok2 = run_vm("1", by_new_b);
            std::vector<float> v0 = down(by_ref, 0, hx.size()), v1 = down(by_new_a, 0, hx.size()), v2 = down(by_new_b, 0, hx.size());
            char tag[128];
            if (fmt == 140) {
                snprintf(tag, sizeof tag, "nvfp4-0bit fp16_nq=%d", fp16_nq);
                check_bits(v0, v1, ok0 && ok1, tag);
            } else {
                snprintf(tag, sizeof tag, "q8-imma-moe fp16_nq=%d", fp16_nq);
                check_rmse(v0, v1, ok0 && ok1, 0.0110, tag);
                snprintf(tag, sizeof tag, "q8-imma-moe-det fp16_nq=%d", fp16_nq);
                check_bits(v1, v2, ok1 && ok2, tag);
            }
            L4->free(by_ref); L4->free(by_new_a); L4->free(by_new_b);
        }
        CcBuf *all[] = {bprm, btab, blg_sb, bcnt_vm};
        for (CcBuf *b : all) L4->free(b);
        for (int u = 0; u < U; u++) { L4->free(bg[u]); L4->free(bu[u]); L4->free(bd[u]); }
    }

    /* 2. Point 2a + 2b: IMMA.16832 5mat & O_proj (S=64 BM=64 3CTA/SM & S=512 BM=128 2CTA/SM + split-K) */
    auto make_q8 = [&](int I_in, int O_out) -> ColiCudaTensor * {
        const size_t rb = (size_t)(I_in / 32) * 34;
        std::vector<uint8_t> w((size_t)O_out * rb);
        for (size_t k = 0; k < w.size(); k++) w[k] = (uint8_t)(rnd() & 255);
        for (int o = 0; o < O_out; o++) for (size_t b = 0; b + 34 <= rb; b += 34) {
            w[(size_t)o * rb + b] = 0x00;
            w[(size_t)o * rb + b + 1] = (uint8_t)(0x24 + (rnd() % 3));
        }
        ColiCudaTensor *t = nullptr;
        if (!coli_cuda_tensor_upload(&t, w.data(), nullptr, 108, I_in, O_out, 0)) { printf("  FAIL q8 upload\n"); fails++; }
        return t;
    };
    const int O5[5] = {3072, 1024, 1024, 384, 3072};
    ColiCudaTensor *t5[5];
    for (int j = 0; j < 5; j++) t5[j] = make_q8(D, O5[j]);
    ColiCudaTensor *t_o = make_q8(H * hd, D);
    L4->begin(); L4->ink2_dense_q8_repack(t5, 5, 16); L4->ink2_dense_q8_repack(&t_o, 1, 16); L4->submit(1);

    for (int S : {128, 512}) {
        std::vector<float> hxq = fvec((size_t)S * D, 1.9f), hxk = fvec((size_t)S * D, 1.7f), hxv = fvec((size_t)S * D, 1.5f);
        std::vector<float> hctx = fvec((size_t)S * H * hd, 1.6f);
        CcBuf *bxq = upf(hxq), *bxk = upf(hxk), *bxv = upf(hxv), *bctx = upf(hctx);
        CcBuf *bctx_h = L4->buf((size_t)S * H * hd * 2u, CC_DEV);
        L4->begin(); L4->ink2_f32_to_f16(bctx, bctx_h, 0, (size_t)S * H * hd); L4->submit(1);

        const size_t vs = (size_t)S * O5[1];
        CcBuf *byq0 = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv0 = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
        CcBuf *byr0 = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt0 = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
        CcBuf *byq1 = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv1 = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
        CcBuf *byr1 = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt1 = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
        CcBuf *byq2 = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv2 = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
        CcBuf *byr2 = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt2 = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
        CcBuf *bo0 = L4->buf((size_t)S * D * 4u, CC_DEV), *bo1 = L4->buf((size_t)S * D * 4u, CC_DEV), *bo2 = L4->buf((size_t)S * D * 4u, CC_DEV);

        setenv("COLI_CUDA_INK2_PREFILL_IMMA", "0", 1);
        int ok0 = L4->begin() &&
                  L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bxq, bxk, bxv, byq0, bykv0, vs, byr0, bygt0, S) &&
                  (L4->ink2_q8_gemm_f16x_pf(t_o, bctx_h, 0, bo0, 0, S) == 1) &&
                  L4->submit(1);
        setenv("COLI_CUDA_INK2_PREFILL_IMMA", "1", 1);
        int ok1 = L4->begin() &&
                  L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bxq, bxk, bxv, byq1, bykv1, vs, byr1, bygt1, S) &&
                  (L4->ink2_q8_gemm_f16x_pf(t_o, bctx_h, 0, bo1, 0, S) == 1) &&
                  L4->submit(1);
        int ok2 = L4->begin() &&
                  L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bxq, bxk, bxv, byq2, bykv2, vs, byr2, bygt2, S) &&
                  (L4->ink2_q8_gemm_f16x_pf(t_o, bctx_h, 0, bo2, 0, S) == 1) &&
                  L4->submit(1);
        char tag[128];
        snprintf(tag, sizeof tag, "imma-5mat-q S=%d", S);
        check_rmse(down(byq0, 0, (size_t)S * O5[0]), down(byq1, 0, (size_t)S * O5[0]), ok0 && ok1, 0.0045, tag);
        snprintf(tag, sizeof tag, "imma-5mat-kv S=%d", S);
        check_rmse(down(bykv0, 0, (size_t)S * (O5[1] + O5[2])), down(bykv1, 0, (size_t)S * (O5[1] + O5[2])), ok0 && ok1, 0.0045, tag);
        snprintf(tag, sizeof tag, "imma-5mat-r-sk S=%d", S);
        check_rmse(down(byr0, 0, (size_t)S * O5[3]), down(byr1, 0, (size_t)S * O5[3]), ok0 && ok1, 0.0045, tag);
        check_bits(down(byr1, 0, (size_t)S * O5[3]), down(byr2, 0, (size_t)S * O5[3]), ok1 && ok2, "imma-5mat-det");
        snprintf(tag, sizeof tag, "imma-oproj S=%d", S);
        check_rmse(down(bo0, 0, (size_t)S * D), down(bo1, 0, (size_t)S * D), ok0 && ok1, 0.0045, tag);
        check_bits(down(bo1, 0, (size_t)S * D), down(bo2, 0, (size_t)S * D), ok1 && ok2, "imma-oproj-det");

        /* the h_clamp=2 norm fused before INT8 into qkrvag_f16x_pf(-S): bit-identical to FP32 -> ink2_quant_x_i8 -> 5mat */
        CcBuf *bprm_n = upf(fvec((size_t)3 * D, 1.1f));
        CcBuf *by0_n = L4->buf((size_t)S * D * 4u, CC_DEV), *by1_n = L4->buf((size_t)S * D * 4u, CC_DEV), *by2_n = L4->buf((size_t)S * D * 4u, CC_DEV);
        CcBuf *bh01 = L4->buf((size_t)2 * S * D * 2u, CC_DEV), *bh2 = L4->buf((size_t)S * D * 2u, CC_DEV);
        CcBuf *byq_f = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv_f = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
        CcBuf *byr_f = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt_f = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
        CcBuf *byq_r = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv_r = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
        CcBuf *byr_r = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt_r = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
        CcInk2NormMulti nm3 = {S, D, 3, 0, 0, 0, {0, D, 2 * D}, 1e-5f, 1.f};
        int ok_fn = L4->begin() &&
                    L4->ink2_norm_multi_f16(bxq, bxk, bxv, bprm_n, by0_n, by1_n, by2_n, bh01, 0, bh01, (size_t)S * D, bh2, 0, 2, &nm3) &&
                    (L4->ink2_qkrvag_f16x_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bh01, 0, bh01, (size_t)S * D, bh2, 0,
                                            byq_f, bykv_f, vs, byr_f, bygt_f, -S) == 1) &&
                    L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], by0_n, by1_n, by2_n, byq_r, bykv_r, vs, byr_r, bygt_r, S) &&
                    L4->submit(1);
        snprintf(tag, sizeof tag, "fused-pre-i8-q-0bit S=%d", S);
        check_bits(down(byq_r, 0, (size_t)S * O5[0]), down(byq_f, 0, (size_t)S * O5[0]), ok_fn, tag);
        snprintf(tag, sizeof tag, "fused-pre-i8-kv-0bit S=%d", S);
        check_bits(down(bykv_r, 0, (size_t)S * (O5[1] + O5[2])), down(bykv_f, 0, (size_t)S * (O5[1] + O5[2])), ok_fn, tag);
        CcBuf *fn_b[] = {bprm_n, by0_n, by1_n, by2_n, bh01, bh2, byq_f, bykv_f, byr_f, bygt_f, byq_r, bykv_r, byr_r, bygt_r};
        for (CcBuf *b : fn_b) L4->free(b);

        CcBuf *all[] = {bxq, bxk, bxv, bctx, bctx_h, byq0, bykv0, byr0, bygt0,
                        byq1, bykv1, byr1, bygt1, byq2, bykv2, byr2, bygt2, bo0, bo1, bo2};
        for (CcBuf *b : all) L4->free(b);
    }
    L4->begin(); L4->ink2_dense_q8_repack(t5, 5, 0); L4->submit(1);
    for (int j = 0; j < 5; j++) coli_cuda_tensor_free(t5[j]);

    /* 3. Point 3: ccg_relattn_pf_tc_f16_k (BC=64 FP16 ping-pong on global & sliding, pb=0 & pb=384, n_rel<=95) */
    if (L4->relattn_kv16) L4->relattn_kv16(1);
    struct V3Case { int S, pb, win, cap, ext; const char *name; };
    const V3Case v3s[] = {
        { 512,   0,   0, 1024, 1024, "glob-pb0-512"},
        { 512, 384,   0, 1024,   80, "glob-pb384-ext80"},
        { 512, 384, 512,  512, 1024, "slid-pb384-wrap"},
        { 293, 640, 512,  512,   90, "slid-pb640-tail293"},
    };
    const char *prev_flash_attn = getenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    const std::string saved_flash_attn = prev_flash_attn ? prev_flash_attn : "";
    for (const V3Case &vc : v3s) {
        const int S = vc.S, pb = vc.pb, cap = vc.cap, Tn = pb + S;
        const int o_qc = 0, o_rc = H * hd, o_relp = o_rc + H * dr;
        std::vector<float> aprm((size_t)o_relp + (size_t)dr * vc.ext, 1.f);
        for (size_t k = 0; k < aprm.size(); k++) aprm[k] = 0.2f + (rnd() % 900) / 1000.f;
        std::vector<float> q = fvec((size_t)S * H * hd, 1.4f), r = fvec((size_t)S * H * dr, 1.3f);
        std::vector<float> kt = fvec((size_t)Tn * kvo, 0.9f), vt = fvec((size_t)Tn * kvo, 0.9f);
        std::vector<float> gt = fvec((size_t)S * H * hd, 1.2f);
        std::vector<float> tau((size_t)S + 8u + (size_t)S * H, 1.1f);
        kv16_round(kt.data(), (int64_t)pb * kvo);
        kv16_round(vt.data(), (int64_t)pb * kvo);
        const size_t nr = (size_t)KV * cap * hd, vs_off = (size_t)S * kvo;
        std::vector<float> kr_f(nr, 0.f), vr_f(nr, 0.f);
        for (int t = 0; t < pb; t++) for (int h = 0; h < KV; h++) {
            memcpy(&kr_f[((size_t)h * cap + (t % cap)) * hd], &kt[(size_t)t * kvo + h * hd], hd * 4u);
            memcpy(&vr_f[((size_t)h * cap + (t % cap)) * hd], &vt[(size_t)t * kvo + h * hd], hd * 4u);
        }
        std::vector<uint16_t> kh(nr), vh(nr);
        kv16_pack(kh.data(), kr_f.data(), (int64_t)nr);
        kv16_pack(vh.data(), vr_f.data(), (int64_t)nr);
        CcBuf *bk = L4->buf(nr * 2u, CC_DEV), *bv = L4->buf(nr * 2u, CC_DEV);
        L4->begin(); L4->write(bk, 0, kh.data(), nr * 2u); L4->write(bv, 0, vh.data(), nr * 2u); L4->submit(1);
        std::vector<float> scr(2u * vs_off);
        memcpy(&scr[0], &kt[(size_t)pb * kvo], vs_off * 4u);
        memcpy(&scr[vs_off], &vt[(size_t)pb * kvo], vs_off * 4u);
        CcBuf *bkvs = upf(scr), *bq0 = upf(q), *br0 = upf(r), *bq1 = upf(q), *br1 = upf(r), *bq2 = upf(q), *br2 = upf(r);
        CcBuf *baprm = upf(aprm), *bt = upf(tau), *bg = upf(gt);
        CcBuf *bo_f32 = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
        CcBuf *bo_v3a = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
        CcBuf *bo_v3b = L4->buf((size_t)S * H * hd * 4u, CC_DEV);
        CcRelAttn pa = {S, H, KV, hd, pb, cap, vc.win, vc.ext, dr, 0, H * hd, 0, H * hd, 0, 0,
                        0, (int)vs_off, kvo, 0, H * dr, o_relp, 0, 1.f / sqrtf((float)hd), 1, S + 8};

        setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "0", 1);
        setenv("COLI_CUDA_INK2_PREFILL_IMMA", "0", 1);
        int ok0 = L4->begin() &&
                  L4->ink2_relattn_qr_pf(bq0, bk, bv, bkvs, bkvs, bo_f32, br0, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f) &&
                  L4->submit(1);
        setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "1", 1);
        setenv("COLI_CUDA_INK2_PREFILL_IMMA", "1", 1);
        int ok1 = L4->begin() &&
                  (L4->ink2_relattn_qr_f16o_pf(bq1, bk, bv, bkvs, bkvs, bo_v3a, br1, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f, 0) == 1) &&
                  L4->submit(1);
        int ok2 = L4->begin() &&
                  (L4->ink2_relattn_qr_f16o_pf(bq2, bk, bv, bkvs, bkvs, bo_v3b, br2, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f, 0) == 1) &&
                  L4->submit(1);
        char tag[128];
        snprintf(tag, sizeof tag, "tcv3-%s", vc.name);
        check_rmse(down(bo_f32, 0, (size_t)S * H * hd), down(bo_v3a, 0, (size_t)S * H * hd), ok0 && ok1, 0.0020, tag);
        snprintf(tag, sizeof tag, "tcv3-det-%s", vc.name);
        check_bits(down(bo_v3a, 0, (size_t)S * H * hd), down(bo_v3b, 0, (size_t)S * H * hd), ok1 && ok2, tag);
        if (S == 512 && pb == 384 && vc.win == 512) {
            CcBuf *bq3 = upf(q), *br3 = upf(r), *bo_i8 = L4->buf((size_t)S * H * hd * 2u, CC_DEV);
            CcBuf *by_ref_o = L4->buf((size_t)S * D * 4u, CC_DEV), *by_fus_o = L4->buf((size_t)S * D * 4u, CC_DEV);
            int ok_fo = L4->begin() &&
                        (L4->ink2_relattn_qr_f16o_pf(bq3, bk, bv, bkvs, bkvs, bo_i8, br3, baprm, bt, bg, &pa, o_qc, o_rc, 8.f, 4.f, 2) == 3) &&
                        (L4->ink2_q8_gemm_f16x_pf(t_o, bo_i8, 0, by_fus_o, 0, -S) == 1) &&
                        L4->matmul(t_o, bo_v3a, 0, by_ref_o, 0, S) &&
                        L4->submit(1);
            check_bits(down(by_ref_o, 0, (size_t)S * D), down(by_fus_o, 0, (size_t)S * D), ok_fo, "fused-ctx-i8-oproj-0bit");
            CcBuf *fo_b[] = {bq3, br3, bo_i8, by_ref_o, by_fus_o};
            for (CcBuf *b : fo_b) L4->free(b);
        }
        CcBuf *af[] = {bk, bv, bkvs, bq0, br0, bq1, br1, bq2, br2, baprm, bt, bg, bo_f32, bo_v3a, bo_v3b};
        for (CcBuf *b : af) L4->free(b);
    }
    L4->begin(); L4->ink2_dense_q8_repack(&t_o, 1, 0); L4->submit(1);
    coli_cuda_tensor_free(t_o);
    if (L4->relattn_kv16) L4->relattn_kv16(0);
    if (saved_flash_attn.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN");
    else setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", saved_flash_attn.c_str(), 1);
    if (saved_moe_cpasync.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC");
    else setenv("COLI_CUDA_INK2_PREFILL_MOE_CPASYNC", saved_moe_cpasync.c_str(), 1);
    if (saved_f16_oproj.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ");
    else setenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ", saved_f16_oproj.c_str(), 1);
    if (saved_imma.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_IMMA");
    else setenv("COLI_CUDA_INK2_PREFILL_IMMA", saved_imma.c_str(), 1);
}

/* Only NVIDIA has an SM version; HIP runs the public chain tests. */
static int ink2_sm_major(void) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    return 0;
#else
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess ? major : 0;
#endif
}

static void test_kv16_direct_bits(void) {
    const int cc_maj = ink2_sm_major();
    if (cc_maj < 8) {
        printf("  skip kv16-direct on sm_%d0 (< sm_80)\n", cc_maj);
        return;
    }
    const char *orig_kv16_direct = getenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT");
    std::string saved_kv16_direct = orig_kv16_direct ? orig_kv16_direct : "";
    const int D = 2304, H = 24, KV = 8, hd = 128, dr = 16, CK = 4, nh = CK - 1, kvo = KV * hd;

    /* 1. embd_q8_fast_k vs embd_q8_k (all-zero row ms==0, -0.0f row, subnormal 0x0001, max 0x7bff, random) */
    {
        const int V = 32, S = 97;
        std::vector<uint8_t> emb((size_t)V * 2448u, 0u);
        for (int v = 0; v < V; v++) {
            for (int b = 0; b < 72; b++) {
                const size_t off = (size_t)v * 2448u + (size_t)b * 34u;
                uint16_t h = 0u;
                if (v == 0) h = 0x0000u;                                  /* all-zero ms == 0.0 */
                else if (v == 1) h = 0x8000u;                             /* all -0.0f ms == 0.0 */
                else if (v == 2) h = 0x0001u;                             /* smallest subnormal */
                else if (v == 3) h = (b == 0) ? 0x7bffu : 0x0001u;        /* extreme dynamic range */
                else h = (uint16_t)(0x2400u + (rnd() & 0x1fffu));
                emb[off + 0] = (uint8_t)(h & 0xffu);
                emb[off + 1] = (uint8_t)(h >> 8);
                for (int i = 0; i < 32; i++)
                    emb[off + 2 + i] = (v <= 1) ? 0u : (uint8_t)(rnd() & 0xffu);
            }
        }
        std::vector<int> ids(S);
        for (int s = 0; s < S; s++) ids[s] = s % V;
        std::vector<float> wn = fvec(D, 1.25f);
        CcBuf *bemb = L4->buf(emb.size(), CC_DEV), *bids = L4->buf((size_t)S * 4u, CC_DEV);
        CcBuf *bprm = upf(wn), *by0 = L4->buf((size_t)S * D * 4u, CC_DEV), *by1 = L4->buf((size_t)S * D * 4u, CC_DEV);
        L4->begin(); L4->write(bemb, 0, emb.data(), emb.size()); L4->write(bids, 0, ids.data(), (size_t)S * 4u); L4->submit(1);
        for (int use_norm : {0, 1}) {
            setenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT", "0", 1);
            int ok0 = L4->begin() && L4->ink2_embd_q8(bemb, bids, bprm, use_norm ? 0 : -1, by0, S, 1e-6f) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT", "1", 1);
            int ok1 = L4->begin() && L4->ink2_embd_q8(bemb, bids, bprm, use_norm ? 0 : -1, by1, S, 1e-6f) && L4->submit(1);
            char tag[96]; snprintf(tag, sizeof tag, "embd-q8-0bit norm=%d", use_norm);
            check_bits(down(by0, 0, (size_t)S * D), down(by1, 0, (size_t)S * D), ok0 && ok1, tag);
        }
        CcBuf *eb[] = {bemb, bids, bprm, by0, by1};
        for (CcBuf *b : eb) L4->free(b);
    }

    /* 2. kv_sconv_prep_w4_k + kv_dconv_prep_w4_k + tc_f16_k NEW_RING16 and disc_qg, bit-identical to the path without it */
    if (L4->relattn_kv16) {
        L4->relattn_kv16(1);
        setenv("COLI_CUDA_INK2_PREFILL_FLASH_ATTN", "1", 1);
        setenv("COLI_CUDA_INK2_PREFILL_QR_CLIP", "1", 1);
        setenv("COLI_CUDA_INK2_PREFILL_F16_OPROJ", "1", 1);
        setenv("COLI_CUDA_INK2_PREFILL_IMMA", "1", 1);
        struct KvCase { int local, S, pb, win, cap, ext, omode; const char *name; };
        const KvCase kcases[] = {
            {1,   64,    0,  512, 1024,  512, 0, "slid-s64-bs8"},
            {1,  293,   37,  512, 1024,  512, 2, "slid-s293-straddle-pb37-i8"},
            {1, 1024, 1536, 1024, 1024, 1024, 6, "slid-s1024-wrap-disc-i8"},
            {0,  293,   37,    0, 2048,  512, 1, "glob-s293-straddle-pb37-f16"},
            {0, 1024,    0,    0, 2048, 1024, 6, "glob-s1024-lpt-disc-i8"},
            {0, 1024, 1024,    0, 3072, 1024, 6, "glob-s1024-pb1024-disc-i8"},
        };
        for (const KvCase &kc : kcases) {
            const int S = kc.S, pb = kc.pb, cap = kc.cap, vs = ((S * kvo + 63) & ~63);
            const size_t o_qc = 0, o_rc = o_qc + H * hd, o_cw0 = o_rc + H * dr, o_cw1 = o_cw0 + kvo * CK,
                         o_relp = o_cw1 + kvo * CK, prm_n = o_relp + dr * kc.ext;
            std::vector<float> prm = fvec(prm_n, 0.7f);
            std::vector<float> q0 = fvec((size_t)S * H * hd, 2.3f), r0 = fvec((size_t)S * H * dr, 2.0f);
            std::vector<float> xkv = fvec((size_t)(vs + S * kvo), 1.9f), gt = fvec((size_t)S * H * hd, 1.4f);
            std::vector<float> dk = fvec((size_t)S * KV * CK, 0.3f), dv = fvec((size_t)S * KV * CK, 0.3f);
            std::vector<float> tau((size_t)2 * S + (size_t)S * H, 1.f);
            for (int s = 0; s < S; s++) tau[s] = kc.local ? 1.f : (1.f + 0.07f * logf((float)(pb + s + 2)));
            for (size_t k = 0; k < (size_t)S * H; k++) tau[2 * S + k] = -1.4f + 0.01f * (float)(k % 37);
            std::vector<uint16_t> kh_init((size_t)KV * cap * hd), vh_init((size_t)KV * cap * hd);
            for (size_t k = 0; k < kh_init.size(); k++) {
                kh_init[k] = kv16_from(0.4f * sinf((float)(k % 97)));
                vh_init[k] = kv16_from(0.4f * cosf((float)(k % 89)));
            }
            std::vector<float> ring_init = fvec((size_t)2 * kvo * nh, 0.6f);
            const float fc = sqrtf((float)((kc.local ? CK : 2 * CK) + 1));
            const float qk_thr = 6.0f, rel_thr = 3.0f, eps = 1e-6f;
            const bool direct_kv = (pb == 0 || pb + S <= cap);

            auto run_one = [&](int sw_on, std::vector<float> &out_o, std::vector<float> &out_rk, std::vector<float> &out_kc) -> int {
                setenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT", sw_on ? "1" : "0", 1);
                CcBuf *bprm = upf(prm), *bxkv = upf(xkv), *bgt = upf(gt), *btau = upf(tau), *bdk = upf(dk), *bdv = upf(dv);
                CcBuf *bq = upf(q0), *br = upf(r0);
                CcBuf *bkc = L4->buf(kh_init.size() * 2u, CC_DEV), *bvc = L4->buf(vh_init.size() * 2u, CC_DEV);
                CcBuf *bksp = L4->buf(kh_init.size() * 2u, CC_DEV), *bvsp = L4->buf(vh_init.size() * 2u, CC_DEV);
                CcBuf *bkvs = sw_on ? NULL : L4->buf((size_t)(vs + S * kvo) * 4u, CC_DEV);
                CcBuf *brin = upf(ring_init), *brout = L4->buf(ring_init.size() * 4u, CC_DEV);
                const size_t obytes = ((kc.omode & 3) == 0) ? ((size_t)S * H * hd * 4u) : ((size_t)S * H * hd * 2u);
                std::vector<uint8_t> z_bo(obytes, 0u);
                std::vector<float> z_ring(ring_init.size(), 0.f);
                CcBuf *bo = L4->buf(obytes, CC_DEV);
                L4->begin();
                L4->write(bkc, 0, kh_init.data(), kh_init.size() * 2u);
                L4->write(bvc, 0, vh_init.data(), vh_init.size() * 2u);
                L4->write(bksp, 0, kh_init.data(), kh_init.size() * 2u);
                L4->write(bvsp, 0, vh_init.data(), vh_init.size() * 2u);
                L4->write(brout, 0, z_ring.data(), z_ring.size() * 4u);
                L4->write(bo, 0, z_bo.data(), obytes);
                L4->submit(1);
                CcBuf *kd = direct_kv ? bkc : bksp, *vd = direct_kv ? bvc : bvsp;
                int ok = L4->begin();
                if (kc.local)
                    ok = ok && L4->ink2_kv_sconv_prep_pf_h(bxkv, bprm, brin, brout, brin, brout, kd, vd, bkvs,
                                                          S, KV, CK, vs, (int)o_cw0, (int)o_cw1, 0, kvo * nh, pb, cap, fc, qk_thr, eps);
                else
                    ok = ok && L4->ink2_kv_dconv_prep_pf_h(bxkv, bdk, bdv, bprm, brin, brout, brin, brout, kd, vd, bkvs,
                                                          S, KV, CK, vs, (int)o_cw0, (int)o_cw1, 0, kvo * nh, pb, cap, fc, qk_thr, eps);
                CcRelAttn ra = {S, H, KV, hd, pb, cap, kc.win, kc.ext, dr,
                                0, H * hd, 0, H * hd, 0, 0, 0, vs, kvo, 0, H * dr, (int)o_relp, 0,
                                1.f / sqrtf((float)hd), 1, 2 * S};
                if (S > 64) {
                    const int req = sw_on ? kc.omode : (kc.omode & 3);
                    const int exp_rr = ((kc.omode & 3) == 2) ? 3 : (((kc.omode & 3) == 1) ? 2 : 1);
                    ok = ok && (L4->ink2_relattn_qr_f16o_pf(bq, bkc, bvc, bkvs ? bkvs : kd, bkvs ? bkvs : vd,
                                                           bo, br, bprm, btau, bgt, &ra, (int)o_qc, (int)o_rc,
                                                           qk_thr, rel_thr, req) == exp_rr);
                }
                ok = ok && L4->submit(1);
                out_o  = down(bo, 0, obytes / 4u);
                out_rk = down(brout, 0, ring_init.size());
                out_kc = down(kd, 0, kh_init.size() / 2u);
                CcBuf *all[] = {bprm, bxkv, bgt, btau, bdk, bdv, bq, br, bkc, bvc, bksp, bvsp, bkvs, brin, brout, bo};
                for (CcBuf *b : all) if (b) L4->free(b);
                return ok;
            };

            std::vector<float> o0, rk0, kc0, o1, rk1, kc1;
            int ok0 = run_one(0, o0, rk0, kc0);
            int ok1 = run_one(1, o1, rk1, kc1);
            char tag[128];
            snprintf(tag, sizeof tag, "kv-%s", kc.name);
            check_bits(kc0, kc1, ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "ring-%s", kc.name);
            check_bits(rk0, rk1, ok0 && ok1, tag);
            if (S > 64) {
                snprintf(tag, sizeof tag, "tcv3-%s", kc.name);
                check_bits(o0, o1, ok0 && ok1, tag);
            }
        }
        L4->relattn_kv16(0);
    }

    if (saved_kv16_direct.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT");
    else setenv("COLI_CUDA_INK2_PREFILL_KV16_DIRECT", saved_kv16_direct.c_str(), 1);
}

static void test_norm_fuse_bits(void) {
    const int cc_maj = ink2_sm_major();
    if (cc_maj < 8) {
        printf("  skip norm-fuse on sm_%d0 (< sm_80)\n", cc_maj);
        return;
    }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    const char *orig_norm_fuse = getenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE");
    std::string saved_norm_fuse = orig_norm_fuse ? orig_norm_fuse : "";
    const int D = 2304, E = 128, K = 8;
    const float mix_eps = 1e-6f, norm_eps = 1e-5f, scale = 1.f / sqrtf((float)D);

    auto make_bf16_f32 = [&](int I, int O, float mag) -> ColiCudaTensor * {
        std::vector<float> w = fvec((size_t)O * I, mag);
        for (float &v : w) {
            uint32_t u; memcpy(&u, &v, 4);
            u &= 0xffff0000u;
            memcpy(&v, &u, 4);
        }
        ColiCudaTensor *t = NULL;
        if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 0, I, O, 0) || !L4->ink2_f32_bf16_prep(t, w.data())) {
            printf("  FAIL bf16 prep\n");
            fails++;
        }
        return t;
    };

    /* 1. mix_2304_evict_k, mix_multi3_norm_evict_k, norm_multi_2304_k<64/128> (h_clamp=0,1,2 + r_out + DISC_X) & loop_prep_pf_4w_k (SWAP_XPRE) */
    for (int S : {64, 293, 1024}) {
        const int maxb = 4, nb = 3, nl = 12, blk_slot = 2;
        std::vector<float> x0 = fvec((size_t)S * D, 1.8f), x1 = fvec((size_t)S * D, 1.6f), x2 = fvec((size_t)S * D, 1.4f);
        std::vector<float> blk = fvec((size_t)S * maxb * D, 1.5f);
        std::vector<float> prm = fvec((size_t)(nl * 4 + 8) * D, 1.1f);
        const int o_n0 = 0, o_n1 = D, o_n2 = 2 * D, o_aq = 3 * D, o_lq = 6 * D;
        const size_t hb_sz = (size_t)S * D * 2u;
        std::vector<uint8_t> z_h(hb_sz, 0u);

        auto run_norm = [&](int sw_on, int hc, std::vector<float> &oy, std::vector<float> &oh,
                            std::vector<float> &om3y, std::vector<float> &om3h, std::vector<float> &orm,
                            std::vector<float> &onmy, std::vector<float> &onmh, std::vector<float> &onmr) -> int {
            setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", sw_on ? "1" : "0", 1);
            CcBuf *bx0 = upf(x0), *bx1 = upf(x1), *bx2 = upf(x2), *bblk = upf(blk), *bprm = upf(prm);
            CcBuf *by0 = L4->buf((size_t)S * D * 4u, CC_DEV), *by1 = L4->buf((size_t)S * D * 4u, CC_DEV), *by2 = L4->buf((size_t)S * D * 4u, CC_DEV);
            CcBuf *bh0 = L4->buf(hb_sz, CC_DEV), *bh1 = L4->buf(hb_sz, CC_DEV), *bh2 = L4->buf(hb_sz, CC_DEV);
            CcBuf *brout = L4->buf((size_t)3 * S * 4u, CC_DEV);
            L4->begin();
            L4->write(bh0, 0, z_h.data(), hb_sz); L4->write(bh1, 0, z_h.data(), hb_sz); L4->write(bh2, 0, z_h.data(), hb_sz);
            L4->submit(1);
            CcInk2Mix mp = {S, D, nb, 0, D, 0, maxb * D, o_aq, 0, D, mix_eps, scale};
            CcInk2MixMulti mm = {S, D, nb, 3, 0, D, 0, maxb * D, o_aq, D, mix_eps, scale};
            int ok = L4->begin() && L4->ink2_mix_norm_f16(bx0, bblk, bprm, by0, bh0, 0, hc, &mp, o_n0, norm_eps, 1.f) && L4->submit(1);
            oy = down(by0, 0, (size_t)S * D);
            oh = down(bh0, 0, hb_sz / 4u);

            L4->begin();
            L4->write(bh0, 0, z_h.data(), hb_sz); L4->write(bh1, 0, z_h.data(), hb_sz); L4->write(bh2, 0, z_h.data(), hb_sz);
            ok = ok && L4->ink2_mix_multi_norm_f16(bx0, bblk, bprm, by0, by1, by2, bh0, 0, bh1, 0, bh2, 0, hc, &mm, o_n0, o_n1, o_n2, norm_eps) &&
                 L4->ink2_mix_multi_rms(bx0, bblk, bprm, by0, by1, by2, brout, 0, &mm, norm_eps) && L4->submit(1);
            om3y = down(by1, 0, (size_t)S * D);
            om3h = down(bh2, 0, hb_sz / 4u);
            orm  = down(brout, 0, (size_t)3 * S);

            L4->begin();
            L4->write(bh0, 0, z_h.data(), hb_sz); L4->write(bh1, 0, z_h.data(), hb_sz); L4->write(bh2, 0, z_h.data(), hb_sz);
            CcInk2NormMulti nm = {S, D, 3, (sw_on && S >= 256) ? CC_NORM_DISC_X : 0, 0, 0, {o_n0, o_n1, o_n2}, norm_eps, 1.f};
            ok = ok && L4->ink2_norm_multi_r(bx0, bx1, bx2, bprm, by0, by1, by2, bh0, 0, bh1, 0, bh2, 0, hc, brout, 0, &nm) && L4->submit(1);
            onmy = down(by2, 0, (size_t)S * D);
            onmh = down(bh1, 0, hb_sz / 4u);
            onmr = down(brout, 0, (size_t)3 * S);

            CcBuf *all[] = {bx0, bx1, bx2, bblk, bprm, by0, by1, by2, bh0, bh1, bh2, brout};
            for (CcBuf *b : all) L4->free(b);
            return ok;
        };

        for (int hc : {0, 2}) {
            std::vector<float> oy0, oh0, m3y0, m3h0, rm0, nmy0, nmh0, nmr0;
            std::vector<float> oy1, oh1, m3y1, m3h1, rm1, nmy1, nmh1, nmr1;
            int ok0 = run_norm(0, hc, oy0, oh0, m3y0, m3h0, rm0, nmy0, nmh0, nmr0);
            int ok1 = run_norm(1, hc, oy1, oh1, m3y1, m3h1, rm1, nmy1, nmh1, nmr1);
            char tag[96];
            snprintf(tag, sizeof tag, "mix-norm S=%d hc=%d", S, hc);
            check_bits(oy0, oy1, ok0 && ok1, tag);
            check_bits(oh0, oh1, ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "mix3-norm S=%d hc=%d", S, hc);
            check_bits(m3y0, m3y1, ok0 && ok1, tag);
            check_bits(m3h0, m3h1, ok0 && ok1, tag);
            check_bits(rm0, rm1, ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "norm-multi-r S=%d hc=%d", S, hc);
            check_bits(nmy0, nmy1, ok0 && ok1, tag);
            check_bits(nmh0, nmh1, ok0 && ok1, tag);
            check_bits(nmr0, nmr1, ok0 && ok1, tag);
        }

        /* loop_prep_pf_4w_k, plain and SWAP_XPRE, bit-identical to the path without it */
        {
            CcBuf *bx_ref = upf(x0), *bxp_ref = upf(x1), *bblk = upf(blk), *bprm = upf(prm);
            CcBuf *bvr0 = L4->buf((size_t)2 * S * D * 4u, CC_DEV), *bmt0 = L4->buf((size_t)12 * nl * S * 4u, CC_DEV);
            CcBuf *bx_v2 = upf(x1), *bxp_v2 = upf(x0); /* pre-swapped for SWAP_XPRE */
            CcBuf *bvr1 = L4->buf((size_t)2 * S * D * 4u, CC_DEV), *bmt1 = L4->buf((size_t)12 * nl * S * 4u, CC_DEV);
            setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "0", 1);
            int ok0 = L4->begin() && L4->ink2_loop_prep_pf(bx_ref, bxp_ref, bblk, bprm, bvr0, bmt0, S, maxb, blk_slot, nl, o_lq, mix_eps, scale, norm_eps) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "1", 1);
            int ok1 = L4->begin() && L4->ink2_loop_prep_pf(bx_v2, bxp_v2, bblk, bprm, bvr1, bmt1, S, maxb, blk_slot | 512, nl, o_lq, mix_eps, scale, norm_eps) && L4->submit(1);
            char tag[96];
            snprintf(tag, sizeof tag, "loop-prep-swap S=%d", S);
            check_bits(down(bx_ref, 0, (size_t)S * D), down(bx_v2, 0, (size_t)S * D), ok0 && ok1, tag);
            check_bits(down(bvr0, 0, (size_t)2 * S * D), down(bvr1, 0, (size_t)2 * S * D), ok0 && ok1, tag);
            check_bits(down(bmt0, 0, (size_t)12 * nl * S), down(bmt1, 0, (size_t)12 * nl * S), ok0 && ok1, tag);
            CcBuf *lb[] = {bx_ref, bxp_ref, bblk, bprm, bvr0, bmt0, bx_v2, bxp_v2, bvr1, bmt1};
            for (CcBuf *b : lb) L4->free(b);
        }
    }

    /* 2. f32t_bf16_noscr_mt_k (NORM_X=false/true), loopgate_mt (BK=32 + SINGLE_3G), & router_fused (NORM_X=false/true) */
    {
        ColiCudaTensor *t_s = make_bf16_f32(D, 24, 0.25f);
        ColiCudaTensor *t_w = make_bf16_f32(D, 32, 0.25f);
        ColiCudaTensor *t_r = make_bf16_f32(D, E,  0.25f);
        ColiCudaTensor *t_lg[9];
        for (int g = 0; g < 3; g++) {
            t_lg[g * 3 + 0] = make_bf16_f32(2 * D, 64, 0.2f);
            t_lg[g * 3 + 1] = make_bf16_f32(64, D, 0.2f);
            t_lg[g * 3 + 2] = make_bf16_f32(64, D, 0.2f);
        }
        for (int S : {64, 512, 1024}) {
            std::vector<float> x = fvec((size_t)S * D, 1.5f), wn = fvec((size_t)2 * D, 1.2f);
            CcBuf *bx = upf(x), *bwn = upf(wn), *bxn = L4->buf((size_t)S * D * 4u, CC_DEV), *brn = L4->buf((size_t)S * 4u, CC_DEV);
            CcBuf *by0_s = L4->buf((size_t)S * 24u * 4u, CC_DEV), *by1_s = L4->buf((size_t)S * 24u * 4u, CC_DEV);
            CcBuf *by0_w = L4->buf((size_t)S * 32u * 4u, CC_DEV), *by1_w = L4->buf((size_t)S * 32u * 4u, CC_DEV);
            CcBuf *by0_r = L4->buf((size_t)S * E * 4u, CC_DEV),   *by1_r = L4->buf((size_t)S * E * 4u, CC_DEV);
            CcInk2NormMulti nm1 = {S, D, 1, 0, 0, 0, {0, 0, 0}, norm_eps, 1.f};

            setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "0", 1);
            int ok0 = L4->begin() &&
                      L4->ink2_norm_multi(bx, NULL, NULL, bwn, bxn, NULL, NULL, &nm1) &&
                      (L4->ink2_f32_gemm_pf(t_s, bxn, 0, by0_s, 0, S) == 1) &&
                      (L4->ink2_f32_gemm_pf(t_w, bxn, 0, by0_w, 0, S) == 1) &&
                      (L4->ink2_f32_gemm_pf(t_r, bxn, 0, by0_r, 0, S) == 1) &&
                      L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "1", 1);
            int ok1 = L4->begin() &&
                      L4->ink2_norm_multi_r(bx, NULL, NULL, bwn, NULL, NULL, NULL, NULL, 0, NULL, 0, NULL, 0, 0, brn, 0, &nm1) &&
                      (L4->ink2_f32_gemm_norm_pf(t_s, bx, 0, bwn, 0, brn, 0, by1_s, 0, S) == 1) &&
                      (L4->ink2_f32_gemm_norm_pf(t_w, bx, 0, bwn, 0, brn, 0, by1_w, 0, S) == 1) &&
                      (L4->ink2_f32_gemm_pf(t_r, bxn, 0, by1_r, 0, S) == 1) &&
                      L4->submit(1);
            char tag[96];
            snprintf(tag, sizeof tag, "gemm-norm-sink S=%d", S);
            check_bits(down(by0_s, 0, (size_t)S * 24u), down(by1_s, 0, (size_t)S * 24u), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "gemm-norm-wp S=%d", S);
            check_bits(down(by0_w, 0, (size_t)S * 32u), down(by1_w, 0, (size_t)S * 32u), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "gemm-mt-router S=%d", S);
            check_bits(down(by0_r, 0, (size_t)S * E), down(by1_r, 0, (size_t)S * E), ok0 && ok1, tag);

            /* the fused router (cnt_w bit-identical across 2 windows, NORM_X=false and NORM_X=true) */
            {
                std::vector<float> rb = fvec(E, 0.1f);
                CcBuf *brb = upf(rb), *bcnt0 = L4->buf((size_t)2 * E * 4u, CC_DOWN), *bcnt1 = L4->buf((size_t)2 * E * 4u, CC_DOWN);
                CcInk2PfRouteWin rw0 = {S, E, K, 0, 2, 0, 2 * S, 0u, 1.25f, 0, NULL, NULL};
                CcInk2PfRouteWin rw1 = {S, E, K, 1, 2, S, 2 * S, 0u, 1.25f, 0, NULL, NULL};
                setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "0", 1);
                int okr0 = L4->begin() &&
                           L4->ink2_pf_route_win(by0_r, brb, bcnt0, &rw0) &&
                           L4->ink2_pf_route_win(by0_r, brb, bcnt0, &rw1) &&
                           L4->submit(1);
                setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "1", 1);
                int okr1 = L4->begin() &&
                           (L4->ink2_pf_router_fused(t_r, bxn, 0, NULL, 0, NULL, 0, brb, bcnt1, &rw0, 0) == 1) &&
                           (L4->ink2_pf_router_fused(t_r, bx, 0, bwn, 0, brn, 0, brb, bcnt1, &rw1, 1) == 1) &&
                           L4->submit(1);
                const int *c0 = (const int *)L4->ptr(bcnt0), *c1 = (const int *)L4->ptr(bcnt1);
                int cdiff = 0;
                for (int j = 0; j < 2 * E; j++) if (c0[j] != c1[j]) cdiff++;
                printf("  %s router-fused S=%d: %d cnt diffs\n", (okr0 && okr1 && cdiff == 0) ? "ok  " : "FAIL", S, cdiff);
                if (!(okr0 && okr1 && cdiff == 0)) fails++;
                L4->free(brb); L4->free(bcnt0); L4->free(bcnt1);
            }

            /* Loopgate mt (BK=32 lg_down + XS=4 SINGLE_3G loopgate_32, sliding y0_alias) */
            {
                const char *prev_sconv_route = getenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE");
                const std::string saved_sconv_route_lg = prev_sconv_route ? prev_sconv_route : "";
                setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", "0", 1);
                const int nl = 12, r_h_off = 12 * nl * S;
                std::vector<float> hq_i = fvec((size_t)S * D, 1.3f), vr_i = fvec((size_t)2 * S * D, 1.1f);
                std::vector<float> meta_i((size_t)(12 * nl + 3) * S, 0.5f);
                CcBuf *bhq0 = upf(hq_i), *bhk0 = L4->buf((size_t)S * D * 4u, CC_DEV), *bhv0 = L4->buf((size_t)S * D * 4u, CC_DEV);
                CcBuf *bhq1 = upf(hq_i), *bhk1 = L4->buf((size_t)S * D * 4u, CC_DEV), *bhv1 = L4->buf((size_t)S * D * 4u, CC_DEV);
                CcBuf *bvr = upf(vr_i), *bmeta = upf(meta_i), *blz = L4->buf((size_t)3 * S * 64u * 4u, CC_DEV);
                setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "0", 1);
                int okl0 = L4->begin() &&
                           (L4->ink2_loopgate_prep_pf(t_lg, 3, nl, 2, 0, bhq0, NULL, NULL, bvr, bmeta, r_h_off, blz, bhq0, bhk0, bhv0, S) == 1) &&
                           L4->submit(1);
                setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", "1", 1);
                int okl1 = L4->begin() &&
                           (L4->ink2_loopgate_prep_pf(t_lg, 3, nl, 2, 0, bhq1, NULL, NULL, bvr, bmeta, r_h_off, blz, bhq1, bhk1, bhv1, S) == 1) &&
                           L4->submit(1);
                snprintf(tag, sizeof tag, "loopgate-3g S=%d", S);
                check_bits(down(bhq0, 0, (size_t)S * D), down(bhq1, 0, (size_t)S * D), okl0 && okl1, tag);
                check_bits(down(bhk0, 0, (size_t)S * D), down(bhk1, 0, (size_t)S * D), okl0 && okl1, tag);
                check_bits(down(bhv0, 0, (size_t)S * D), down(bhv1, 0, (size_t)S * D), okl0 && okl1, tag);
                CcBuf *lgb[] = {bhq0, bhk0, bhv0, bhq1, bhk1, bhv1, bvr, bmeta, blz};
                for (CcBuf *b : lgb) L4->free(b);
                if (saved_sconv_route_lg.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE");
                else setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", saved_sconv_route_lg.c_str(), 1);
            }

            CcBuf *gb[] = {bx, bwn, bxn, brn, by0_s, by1_s, by0_w, by1_w, by0_r, by1_r};
            for (CcBuf *b : gb) L4->free(b);
        }
        coli_cuda_tensor_free(t_s); coli_cuda_tensor_free(t_w); coli_cuda_tensor_free(t_r);
        for (int g = 0; g < 9; g++) coli_cuda_tensor_free(t_lg[g]);
    }

    if (saved_norm_fuse.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE");
    else setenv("COLI_CUDA_INK2_PREFILL_NORM_FUSE", saved_norm_fuse.c_str(), 1);
}

static void test_sconv_route_bits(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_sconv_pf_1l || !L4->ink2_pf_route_win ||
        !L4->ink2_prefill_moe_vm_prep || !L4->ink2_prefill_moe_vm_scatter_sconv) {
        printf("  skip sconv-route on sm_%d0\n", cc_maj);
        return;
    }
    const char *prev_sconv_route = getenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE");
    const std::string saved_sconv_route = prev_sconv_route ? prev_sconv_route : "";
    const int D = 2304, I = 1152, E = 128, K = 8;
    const float fc = sqrtf(5.f);
    auto fvec = [&](size_t n, float sc, uint32_t seed = 9001u) -> std::vector<float> {
        std::vector<float> v(n);
        uint32_t r = seed;
        for (size_t k = 0; k < n; k++) {
            r ^= r << 13; r ^= r >> 17; r ^= r << 5;
            v[k] = ((int)(r % 2001) - 1000) * (sc / 1000.f);
        }
        return v;
    };

    /* 1. 4-row preloaded ccg_sconv_pf_1l_2304_ck4_k<1/2, 4/16> (including in-place y == res) */
    for (int S : {64, 512, 1024}) {
        for (int post : {1, 2}) {
            std::vector<float> x = fvec((size_t)S * D, 1.3f, 101u + (uint32_t)S);
            std::vector<float> res = fvec((size_t)S * D, 1.1f, 202u + (uint32_t)S);
            std::vector<float> w = fvec((size_t)D * 4u, 0.4f, 303u);
            std::vector<float> rin = fvec((size_t)D * 3u, 0.7f, 404u);
            CcBuf *bx = upf(x), *bw = upf(w), *brin = upf(rin);
            CcBuf *by0 = upf(res), *by1 = upf(res);
            CcBuf *brout0 = L4->buf((size_t)D * 3u * 4u, CC_DEV), *brout1 = L4->buf((size_t)D * 3u * 4u, CC_DEV);
            CcBuf *bblk0 = L4->buf((size_t)S * 2u * D * 4u, CC_DEV), *bblk1 = L4->buf((size_t)S * 2u * D * 4u, CC_DEV);
            L4->begin(); L4->zero(bblk0, 0, (size_t)S * 2u * D); L4->zero(bblk1, 0, (size_t)S * 2u * D); L4->submit(1);
            CcSconvFused sf = {S, D, 4, 0, D, 0, 0, 0, D, 0, D, D, 2 * D, post, fc};
            setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", "0", 1);
            int ok0 = L4->begin() && L4->ink2_sconv_pf_1l(bx, bw, brin, brout0, by0, by0, post == 2 ? bblk0 : NULL, &sf) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", "1", 1);
            int ok1 = L4->begin() && L4->ink2_sconv_pf_1l(bx, bw, brin, brout1, by1, by1, post == 2 ? bblk1 : NULL, &sf) && L4->submit(1);
            char tag[96];
            snprintf(tag, sizeof tag, "sconv-ck4-y S=%d post=%d", S, post);
            check_bits(down(by0, 0, (size_t)S * D), down(by1, 0, (size_t)S * D), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "sconv-ck4-ring S=%d post=%d", S, post);
            check_bits(down(brout0, 0, (size_t)D * 3u), down(brout1, 0, (size_t)D * 3u), ok0 && ok1, tag);
            if (post == 2) {
                snprintf(tag, sizeof tag, "sconv-ck4-blk S=%d", S);
                check_bits(down(bblk0, 0, (size_t)S * 2u * D), down(bblk1, 0, (size_t)S * 2u * D), ok0 && ok1, tag);
            }
            CcBuf *sb[] = {bx, bw, brin, by0, by1, brout0, brout1, bblk0, bblk1};
            for (CcBuf *b : sb) L4->free(b);
        }
    }

    /* 2. route_place_win_k with the inline discard, and the super-batch ink2_vm_scatter_sconv3_2s_k */
    {
        const int fmt = 140, U = 8;
        const size_t rb_gu = (size_t)(D / 64) * 36u, rb_dn = (size_t)(I / 64) * 36u;
        const size_t bytes_gu = (size_t)I * rb_gu, bytes_dn = (size_t)D * rb_dn;
        uint32_t rng = 0x51a773u;
        auto rnd = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        auto fill_nv = [&](std::vector<uint8_t> &buf, int rows, size_t rb) {
            buf.resize((size_t)rows * rb);
            for (int r = 0; r < rows; r++) {
                uint8_t *p = buf.data() + (size_t)r * rb;
                const int nb = (int)(rb / 36u);
                for (int b = 0; b < nb; b++) {
                    uint32_t *w = reinterpret_cast<uint32_t *>(p + (size_t)b * 36u);
                    uint32_t sc = 0;
                    for (int s = 0; s < 4; s++) sc |= ((0x30u + (rnd() & 0x17u)) << (8 * s));
                    w[0] = sc;
                    for (int k = 1; k < 9; k++) w[k] = rnd();
                }
            }
        };
        std::vector<CcBuf *> bg(U), bu(U), bd(U);
        std::vector<uint8_t> hbuf;
        for (int u = 0; u < U; u++) {
            fill_nv(hbuf, I, rb_gu); bg[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bg[u], 0, hbuf.data(), bytes_gu); L4->submit(1);
            fill_nv(hbuf, I, rb_gu); bu[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bu[u], 0, hbuf.data(), bytes_gu); L4->submit(1);
            fill_nv(hbuf, D, rb_dn); bd[u] = L4->buf(bytes_dn, CC_DEV); L4->begin(); L4->write(bd[u], 0, hbuf.data(), bytes_dn); L4->submit(1);
        }
        std::vector<CcExpert> tabh_uniq(U), tabh(E);
        memset(tabh_uniq.data(), 0, U * sizeof(CcExpert));
        for (int u = 0; u < U; u++) {
            tabh_uniq[u].g = L4->dev_addr(bg[u]); tabh_uniq[u].u = L4->dev_addr(bu[u]); tabh_uniq[u].d = L4->dev_addr(bd[u]);
        }
        char dm_on = 1;
        L4->begin(); L4->ink2_expert_repack(tabh_uniq.data(), &fmt, &fmt, &dm_on, 1, U, D, I, 16); L4->submit(1);
        for (int e = 0; e < E; e++) tabh[e] = tabh_uniq[e % U];

        const int n_wins = 2;
        int win_rows[2] = {256, 256}, win_ofs[2] = {0, 256};
        const int M_sb = 512;
        std::vector<float> hx = fvec((size_t)M_sb * D, 1.2f, 505u);
        std::vector<float> hvx = fvec((size_t)M_sb * D, 0.9f, 606u);
        std::vector<float> hlg = fvec((size_t)M_sb * E, 2.0f, 707u);
        std::vector<float> rbias = fvec((size_t)E, 0.1f, 808u);
        std::vector<float> wcw = fvec((size_t)D * 4u, 0.3f, 909u);
        std::vector<float> rin = fvec((size_t)D * 3u, 0.5f, 1010u);
        CcBuf *bx_f32 = upf(hx);
        CcBuf *bx_f16_0 = L4->buf((size_t)M_sb * D * 2u, CC_DEV), *bx_f16_1 = L4->buf((size_t)M_sb * D * 2u, CC_DEV);
        L4->begin();
        L4->ink2_f32_to_f16(bx_f32, bx_f16_0, 0, (size_t)M_sb * D);
        L4->ink2_f32_to_f16(bx_f32, bx_f16_1, 0, (size_t)M_sb * D);
        L4->submit(1);
        CcBuf *brb = upf(rbias), *bwcw = upf(wcw), *brin = upf(rin);
        CcBuf *btab = L4->buf(E * sizeof(CcExpert), CC_DEV);
        L4->begin(); L4->write(btab, 0, tabh.data(), E * sizeof(CcExpert)); L4->submit(1);
        CcBuf *bvx0 = upf(hvx), *bvx1 = upf(hvx);
        CcBuf *brout0 = L4->buf((size_t)D * 3u * 4u, CC_DEV), *brout1 = L4->buf((size_t)D * 3u * 4u, CC_DEV);
        CcBuf *bcnt0 = L4->buf((size_t)n_wins * E * 4u, CC_DOWN), *bcnt1 = L4->buf((size_t)n_wins * E * 4u, CC_DOWN);

        CcInk2PrefillMoeVm probe = {};
        probe.M_sb = M_sb; probe.n_wins = n_wins; probe.E = E; probe.K = K; probe.D = D; probe.I = I;
        probe.win_rows = win_rows; probe.nq_is_fp16 = 1;
        int ok_p = L4->ink2_prefill_moe_vm_prep(nullptr, &probe);

        /* Baseline, the path before: separate route_win + per-window scatter + sconv_pf_1l */
        setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", "0", 1);
        CcBuf *blg0 = upf(hlg);
        int ok0 = ok_p && L4->begin();
        for (int w = 0; w < n_wins && ok0; w++) {
            CcBuf *vw_lg = L4->buf_view(nullptr, blg0, (size_t)win_ofs[w] * E * 4u, (size_t)win_rows[w] * E * 4u);
            CcInk2PfRouteWin rw = {win_rows[w], E, K, w, n_wins, win_ofs[w], M_sb, 0u, 1.25f, 0, NULL, NULL};
            ok0 = vw_lg && L4->ink2_pf_route_win(vw_lg, brb, bcnt0, &rw);
            L4->free(vw_lg);
        }
        ok0 = ok0 && L4->submit(1);
        CcInk2PrefillMoeVm vm0 = {};
        vm0.M_sb = M_sb; vm0.n_wins = n_wins; vm0.E = E; vm0.K = K; vm0.D = D; vm0.I = I;
        vm0.fmt = fmt; vm0.fmt_d = fmt; vm0.host_fma = 1; vm0.act_a = 20.f; vm0.act_b = 20.f;
        vm0.tabh = tabh.data(); vm0.win_rows = win_rows; vm0.win_ofs = win_ofs;
        vm0.win_cnt = (const int *)L4->ptr(bcnt0); vm0.moe_rows = 1; vm0.nq_is_fp16 = 1;
        CcBuf *vw_mo = nullptr, *brtmp = L4->buf((size_t)D * 3u * 4u, CC_DEV);
        ok0 = ok0 && L4->begin() && L4->ink2_prefill_moe_vm_prep(bx_f16_0, &vm0);
        for (int w = 0; w < n_wins && ok0; w++) {
            CcBuf *vw_x = L4->buf_view(nullptr, bvx0, (size_t)win_ofs[w] * D * 4u, (size_t)win_rows[w] * D * 4u);
            CcSconvFused sf = {win_rows[w], D, 4, 0, D, 0, 0, 0, D, 0, D, 0, 0, 1, fc};
            CcBuf *ri = (w == 0) ? brin : brtmp;
            CcBuf *ro = (w == 0) ? brtmp : brout0;
            ok0 = vw_x && L4->ink2_prefill_moe_vm_scatter(&vw_mo, w, win_rows[w], win_ofs[w], K, D, 1, 0) &&
                  L4->ink2_sconv_pf_1l(vw_mo, bwcw, ri, ro, vw_x, vw_x, NULL, &sf);
            L4->free(vw_x);
        }
        ok0 = ok0 && L4->ink2_prefill_moe_vm_scatter(&vw_mo, -1, 0, 0, K, D, 1, 1) && L4->submit(1);
        L4->free(vw_mo); L4->free(brtmp); L4->free(blg0);

        /* Candidate: route_place_win_k (with disc_lg + disc_buf) and the super-batch scatter_sconv3_2s_k */
        setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", "1", 1);
        CcBuf *blg1 = upf(hlg), *bdisc = L4->buf((size_t)256 * D * 4u, CC_DEV);
        L4->begin(); L4->zero(bdisc, 0, (size_t)256 * D); L4->submit(1);
        int ok1 = ok_p && L4->begin();
        for (int w = 0; w < n_wins && ok1; w++) {
            CcBuf *vw_lg = L4->buf_view(nullptr, blg1, (size_t)win_ofs[w] * E * 4u, (size_t)win_rows[w] * E * 4u);
            CcInk2PfRouteWin rw = {win_rows[w], E, K, w, n_wins, win_ofs[w], M_sb, 0u, 1.25f, 1, bdisc, NULL};
            ok1 = vw_lg && L4->ink2_pf_route_win(vw_lg, brb, bcnt1, &rw);
            L4->free(vw_lg);
        }
        ok1 = ok1 && L4->submit(1);
        CcInk2PrefillMoeVm vm1 = vm0;
        vm1.win_cnt = (const int *)L4->ptr(bcnt1);
        CcBuf *vw_mo1 = nullptr;
        ok1 = ok1 && L4->begin() && L4->ink2_prefill_moe_vm_prep(bx_f16_1, &vm1) &&
              L4->ink2_prefill_moe_vm_scatter_sconv(bvx1, bwcw, brin, brout1, 0, M_sb, 0, 0, 0, fc, 1) &&
              L4->ink2_prefill_moe_vm_scatter(&vw_mo1, -2, 0, 0, K, D, 1, 1) &&
              L4->submit(1);
        L4->free(vw_mo1); L4->free(blg1); L4->free(bdisc);

        const int *c0 = (const int *)L4->ptr(bcnt0), *c1 = (const int *)L4->ptr(bcnt1);
        int cdiff = 0;
        for (int j = 0; j < n_wins * E; j++) if (c0[j] != c1[j]) cdiff++;
        printf("  %s route-place-win: %d cnt diffs\n", (ok0 && ok1 && cdiff == 0) ? "ok  " : "FAIL", cdiff);
        if (!(ok0 && ok1 && cdiff == 0)) fails++;
        check_bits(down(bvx0, 0, (size_t)M_sb * D), down(bvx1, 0, (size_t)M_sb * D), ok0 && ok1, "vm-scatter-sconv3-2s-x");
        check_bits(down(brout0, 0, (size_t)D * 3u), down(brout1, 0, (size_t)D * 3u), ok0 && ok1, "vm-scatter-sconv3-2s-ring");

        CcBuf *all[] = {bx_f32, bx_f16_0, bx_f16_1, brb, bwcw, brin, btab, bvx0, bvx1, brout0, brout1, bcnt0, bcnt1};
        for (CcBuf *b : all) L4->free(b);
        for (int u = 0; u < U; u++) { L4->free(bg[u]); L4->free(bu[u]); L4->free(bd[u]); }
    }

    if (saved_sconv_route.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE");
    else setenv("COLI_CUDA_INK2_PREFILL_SCONV_ROUTE", saved_sconv_route.c_str(), 1);
}

static void test_coal_i8_bits(void) {
    int cc_maj = 8;
#ifdef __CUDACC__
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
#endif
    if (cc_maj < 8 || !L4->ink2_relattn_qr_f16o_pf || !L4->ink2_prefill_moe_vm_prep || !L4->ink2_loopgate_prep_pf) {
        printf("  skip coal-i8 on sm_%d0\n", cc_maj);
        return;
    }
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);
    const char *prev_coal_i8 = getenv("COLI_CUDA_INK2_PREFILL_COAL_I8");
    const std::string saved_coal_i8 = prev_coal_i8 ? prev_coal_i8 : "";
    const int D = 2304, I = 1152, E = 128, K = 8;

    auto fvec = [&](size_t n, float sc, uint32_t seed = 31001u) -> std::vector<float> {
        std::vector<float> v(n);
        uint32_t r = seed;
        for (size_t k = 0; k < n; k++) {
            r ^= r << 13; r ^= r >> 17; r ^= r << 5;
            v[k] = ((int)(r % 2001) - 1000) * (sc / 1000.f);
        }
        return v;
    };
    auto kv16_from = [](float x) -> uint16_t {
        uint32_t u; memcpy(&u, &x, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
        uint32_t mant = u & 0x7fffffu;
        if (exp <= 0) return (uint16_t)sign;
        if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
        uint32_t r = (mant >> 13) + ((mant >> 12) & 1u);
        return (uint16_t)(sign | ((uint32_t)exp << 10) + r);
    };

    /* 1. ccg_relattn_pf_tc_f16_k, yv0/yv1 without spills and the coalesced STG.E.128 INT8 epilogue (coal_i8) */
    if (L4->relattn_kv16 && L4->relattn_kv16(1)) {
        const int H = 24, KV = 8, hd = 128, dr = 16, CK = 4, nh = CK - 1, kvo = KV * hd;
        struct KvCase { int local, S, pb, win, cap, ext, omode; const char *name; };
        const KvCase kcases[] = {
            {1,  293,   37,  512, 1024,  512, 2, "slid-s293-pb37-i8-coal"},
            {1, 1024, 1536, 1024, 1024, 1024, 6, "slid-s1024-wrap-disc-i8-coal"},
            {0, 1024,    0,    0, 2048, 1024, 6, "glob-s1024-lpt-disc-i8-coal"},
            {0, 1024, 1024,    0, 3072, 1024, 6, "glob-s1024-pb1024-disc-i8-coal"},
        };
        for (const KvCase &kc : kcases) {
            const int S = kc.S, pb = kc.pb, cap = kc.cap, vs = ((S * kvo + 63) & ~63);
            const size_t o_qc = 0, o_rc = o_qc + H * hd, o_cw0 = o_rc + H * dr, o_cw1 = o_cw0 + kvo * CK,
                         o_relp = o_cw1 + kvo * CK, prm_n = o_relp + dr * kc.ext;
            std::vector<float> prm = fvec(prm_n, 0.7f, 111u), q0 = fvec((size_t)S * H * hd, 2.3f, 222u), r0 = fvec((size_t)S * H * dr, 2.0f, 333u);
            std::vector<float> xkv = fvec((size_t)(vs + S * kvo), 1.9f, 444u), gt = fvec((size_t)S * H * hd, 1.4f, 555u);
            std::vector<float> dk = fvec((size_t)S * KV * CK, 0.3f, 666u), dv = fvec((size_t)S * KV * CK, 0.3f, 777u);
            std::vector<float> tau((size_t)2 * S + (size_t)S * H, 1.f);
            for (int s = 0; s < S; s++) tau[s] = kc.local ? 1.f : (1.f + 0.07f * logf((float)(pb + s + 2)));
            for (size_t k = 0; k < (size_t)S * H; k++) tau[2 * S + k] = -1.4f + 0.01f * (float)(k % 37);
            std::vector<uint16_t> kh_init((size_t)KV * cap * hd), vh_init((size_t)KV * cap * hd);
            for (size_t k = 0; k < kh_init.size(); k++) {
                kh_init[k] = kv16_from(0.4f * sinf((float)(k % 97)));
                vh_init[k] = kv16_from(0.4f * cosf((float)(k % 89)));
            }
            std::vector<float> ring_init = fvec((size_t)2 * kvo * nh, 0.6f, 888u);
            const float fc = sqrtf((float)((kc.local ? CK : 2 * CK) + 1));
            const float qk_thr = 6.0f, rel_thr = 3.0f, eps = 1e-6f;
            const bool direct_kv = (pb == 0 || pb + S <= cap);

            auto run_attn = [&](int sw_on, std::vector<float> &out_o) -> int {
                setenv("COLI_CUDA_INK2_PREFILL_COAL_I8", sw_on ? "1" : "0", 1);
                CcBuf *bprm = upf(prm), *bxkv = upf(xkv), *bgt = upf(gt), *btau = upf(tau), *bdk = upf(dk), *bdv = upf(dv);
                CcBuf *bq = upf(q0), *br = upf(r0);
                CcBuf *bkc = L4->buf(kh_init.size() * 2u, CC_DEV), *bvc = L4->buf(vh_init.size() * 2u, CC_DEV);
                CcBuf *bksp = L4->buf(kh_init.size() * 2u, CC_DEV), *bvsp = L4->buf(vh_init.size() * 2u, CC_DEV);
                CcBuf *brin = upf(ring_init), *brout = L4->buf(ring_init.size() * 4u, CC_DEV);
                const size_t obytes = (size_t)S * H * hd * 2u;
                std::vector<uint8_t> z_bo(obytes, 0u);
                CcBuf *bo = L4->buf(obytes, CC_DEV);
                L4->begin();
                L4->write(bkc, 0, kh_init.data(), kh_init.size() * 2u);
                L4->write(bvc, 0, vh_init.data(), vh_init.size() * 2u);
                L4->write(bksp, 0, kh_init.data(), kh_init.size() * 2u);
                L4->write(bvsp, 0, vh_init.data(), vh_init.size() * 2u);
                L4->write(bo, 0, z_bo.data(), obytes);
                L4->submit(1);
                CcBuf *kd = direct_kv ? bkc : bksp, *vd = direct_kv ? bvc : bvsp;
                int ok = L4->begin();
                if (kc.local)
                    ok = ok && L4->ink2_kv_sconv_prep_pf_h(bxkv, bprm, brin, brout, brin, brout, kd, vd, NULL,
                                                          S, KV, CK, vs, (int)o_cw0, (int)o_cw1, 0, kvo * nh, pb, cap, fc, qk_thr, eps);
                else
                    ok = ok && L4->ink2_kv_dconv_prep_pf_h(bxkv, bdk, bdv, bprm, brin, brout, brin, brout, kd, vd, NULL,
                                                          S, KV, CK, vs, (int)o_cw0, (int)o_cw1, 0, kvo * nh, pb, cap, fc, qk_thr, eps);
                CcRelAttn ra = {S, H, KV, hd, pb, cap, kc.win, kc.ext, dr,
                                0, H * hd, 0, H * hd, 0, 0, 0, vs, kvo, 0, H * dr, (int)o_relp, 0,
                                1.f / sqrtf((float)hd), 1, 2 * S};
                ok = ok && (L4->ink2_relattn_qr_f16o_pf(bq, bkc, bvc, kd, vd, bo, br, bprm, btau, bgt,
                                                       &ra, (int)o_qc, (int)o_rc, qk_thr, rel_thr, kc.omode) == 3);
                ok = ok && L4->submit(1);
                out_o = down(bo, 0, obytes / 4u);
                CcBuf *all[] = {bprm, bxkv, bgt, btau, bdk, bdv, bq, br, bkc, bvc, bksp, bvsp, brin, brout, bo};
                for (CcBuf *b : all) L4->free(b);
                return ok;
            };
            std::vector<float> o0, o1;
            int ok0 = run_attn(0, o0), ok1 = run_attn(1, o1);
            char tag[128];
            snprintf(tag, sizeof tag, "tcv3-%s", kc.name);
            check_bits(o0, o1, ok0 && ok1, tag);
        }
        L4->relattn_kv16(0);
    }

    /* 2. Rows64 and Single128 without spills in ink2_nvfp4_mixed_mt16_k<..., 4> and ink2_q8_imma_k<..., 2> */
    for (int fmt : {140, 108}) {
        const int xscaled = (fmt == 140) ? 1 : 0;
        const size_t rb_gu = fmt == 140 ? (size_t)(D / 64) * 36u : (size_t)(D / 32) * 34u;
        const size_t rb_dn = fmt == 140 ? (size_t)(I / 64) * 36u : (size_t)(I / 32) * 34u;
        const size_t bytes_gu = (size_t)I * rb_gu, bytes_dn = (size_t)D * rb_dn;
        uint32_t rng = fmt == 140 ? 0x31f04aaau : 0x31080aaau;
        auto lrnd = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        auto fill_w = [&](std::vector<uint8_t> &buf, int rows, size_t rb) {
            buf.resize((size_t)rows * rb);
            for (int r = 0; r < rows; r++) {
                uint8_t *row = buf.data() + (size_t)r * rb;
                for (size_t b = 0; b < rb; b++) row[b] = (uint8_t)(lrnd() & 255);
                if (fmt == 140) {
                    for (size_t b = 0; b < rb; b += 36) {
                        row[b + 0] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 1] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 2] = (uint8_t)(0x28 + (lrnd() % 16));
                        row[b + 3] = (uint8_t)(0x28 + (lrnd() % 16));
                    }
                } else {
                    for (size_t b = 0; b < rb; b += 34) {
                        row[b + 0] = 0x00;
                        row[b + 1] = (uint8_t)(0x24 + (lrnd() % 3));
                    }
                }
            }
        };
        const int U = 6;
        CcBuf *bg[U], *bu[U], *bd[U];
        std::vector<CcExpert> tabh_u(U), tabh(E);
        std::vector<uint8_t> tmp;
        for (int u = 0; u < U; u++) {
            fill_w(tmp, I, rb_gu); bg[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bg[u], 0, tmp.data(), bytes_gu); L4->submit(1);
            fill_w(tmp, I, rb_gu); bu[u] = L4->buf(bytes_gu, CC_DEV); L4->begin(); L4->write(bu[u], 0, tmp.data(), bytes_gu); L4->submit(1);
            fill_w(tmp, D, rb_dn); bd[u] = L4->buf(bytes_dn, CC_DEV); L4->begin(); L4->write(bd[u], 0, tmp.data(), bytes_dn); L4->submit(1);
            memset(&tabh_u[u], 0, sizeof(CcExpert));
            tabh_u[u].g = L4->dev_addr(bg[u]); tabh_u[u].u = L4->dev_addr(bu[u]); tabh_u[u].d = L4->dev_addr(bd[u]);
        }
        char dm_on = 1;
        L4->begin(); L4->ink2_expert_repack(tabh_u.data(), &fmt, &fmt, &dm_on, 1, U, D, I, 16); L4->submit(1);
        for (int e = 0; e < E; e++) tabh[e] = tabh_u[e % U];

        const size_t esc_off = ((size_t)E * sizeof(CcExpert) + 255u) & ~(size_t)255u;
        std::vector<float> xgsc(E), xdsc(E), esch(2 * E), rbias(E);
        for (int e = 0; e < E; e++) {
            xgsc[e] = xscaled ? (0.5f + 0.015625f * (float)(e & 31)) : 1.f;
            xdsc[e] = xscaled ? (0.75f + 0.0078125f * (float)(e & 15)) : 1.f;
            esch[2 * e + 0] = xgsc[e]; esch[2 * e + 1] = xdsc[e];
            rbias[e] = ((int)(lrnd() % 201) - 100) / 500.f;
        }
        CcBuf *bprm = upf(rbias);
        CcBuf *btab = L4->buf(esc_off + 2u * E * sizeof(float), CC_DEV);
        L4->begin(); L4->write(btab, 0, tabh.data(), E * sizeof(CcExpert)); L4->write(btab, esc_off / 4u, esch.data(), 2u * E * sizeof(float)); L4->submit(1);

        const int n_wins = 3, M_sb = 640;
        int win_rows[3] = {192, 256, 192}, win_ofs[3] = {0, 192, 448};
        std::vector<float> hx((size_t)M_sb * D), hlg((size_t)M_sb * E);
        for (float &v : hx) v = ((int)(lrnd() % 2001) - 1000) / 500.f;
        for (int s = 0; s < M_sb; s++) {
            float *lg = hlg.data() + (size_t)s * E;
            for (int e = 0; e < E; e++) lg[e] = -4.f + ((int)(lrnd() % 401) - 200) / 200.f;
            lg[0] = 8.5f;             /* Single128 (640 rows) */
            if (s < 184) lg[1] = 8.1f;/* Single128 (128) + Rows64 tail (56 rows) */
            if (s < 42)  lg[2] = 7.7f;/* Rows48 (42 rows) */
            if (s < 56)  lg[3] = 7.3f;/* Rows64 standalone (56 rows) */
            if (s < 24)  lg[4] = 6.9f;/* Rows32 (24 rows) */
        }
        CcBuf *blg_sb = upf(hlg);
        CcBuf *bcnt_vm = L4->buf((size_t)n_wins * 128u * sizeof(int), CC_DOWN);
        CcInk2PrefillMoeVm probe = {};
        probe.M_sb = M_sb; probe.n_wins = n_wins; probe.E = E; probe.K = K; probe.D = D; probe.I = I;
        probe.win_rows = win_rows; probe.nq_is_fp16 = 1;
        int ok_p = L4->ink2_prefill_moe_vm_prep(nullptr, &probe);
        CcBuf *by0 = L4->buf((size_t)M_sb * D * 4u, CC_DEV), *by1 = L4->buf((size_t)M_sb * D * 4u, CC_DEV);
        auto run_vm = [&](const char *sw, CcBuf *by_dst) -> int {
            setenv("COLI_CUDA_INK2_PREFILL_COAL_I8", sw, 1);
            CcBuf *bx_f32 = upf(hx), *bx_f16 = L4->buf((size_t)M_sb * D * 2u, CC_DEV);
            L4->begin(); L4->ink2_f32_to_f16(bx_f32, bx_f16, 0, (size_t)M_sb * D); L4->submit(1);
            int ok = ok_p && L4->begin();
            for (int w = 0; w < n_wins && ok; w++) {
                CcBuf *vw_lg = L4->buf_view(nullptr, blg_sb, (size_t)win_ofs[w] * E * 4u, (size_t)win_rows[w] * E * 4u);
                CcInk2PfRouteWin rw = {win_rows[w], E, K, w, n_wins, win_ofs[w], M_sb, 0u, 1.25f, 0, NULL, NULL};
                ok = vw_lg && L4->ink2_pf_route_win(vw_lg, bprm, bcnt_vm, &rw);
                L4->free(vw_lg);
            }
            ok = ok && L4->submit(1);
            if (ok) {
                CcInk2PrefillMoeVm vm = {};
                vm.M_sb = M_sb; vm.n_wins = n_wins; vm.E = E; vm.K = K; vm.D = D; vm.I = I;
                vm.fmt = fmt; vm.fmt_d = fmt; vm.xscaled = xscaled; vm.host_fma = 1;
                vm.act_a = 20.f; vm.act_b = 20.f; vm.tabh = tabh.data();
                vm.xgsc = xscaled ? xgsc.data() : nullptr; vm.xdsc = xscaled ? xdsc.data() : nullptr;
                vm.win_rows = win_rows; vm.win_ofs = win_ofs; vm.win_cnt = (const int *)L4->ptr(bcnt_vm);
                vm.moe_rows = 1; vm.nq_is_fp16 = 1;
                CcBuf *vw_mo = nullptr;
                ok = L4->begin() && L4->ink2_prefill_moe_vm_prep(bx_f16, &vm);
                for (int w = 0; w < n_wins && ok; w++) {
                    ok = L4->ink2_prefill_moe_vm_scatter(&vw_mo, w, win_rows[w], win_ofs[w], K, D, 1, 0) &&
                         L4->copy(by_dst, (size_t)win_ofs[w] * D, vw_mo, 0, (size_t)win_rows[w] * D);
                }
                ok = ok && L4->ink2_prefill_moe_vm_scatter(&vw_mo, -1, 0, 0, K, D, 1, 1) && L4->submit(1);
                L4->free(vw_mo);
            }
            L4->free(bx_f32); L4->free(bx_f16);
            return ok;
        };
        int ok0 = run_vm("0", by0), ok1 = run_vm("1", by1);
        char tag[96];
        snprintf(tag, sizeof tag, "%s-rows64-single128", fmt == 140 ? "nvfp4" : "q8imma");
        check_bits(down(by0, 0, hx.size()), down(by1, 0, hx.size()), ok0 && ok1, tag);
        CcBuf *mb[] = {bprm, btab, blg_sb, bcnt_vm, by0, by1};
        for (CcBuf *b : mb) L4->free(b);
        for (int u = 0; u < U; u++) { L4->free(bg[u]); L4->free(bu[u]); L4->free(bd[u]); }
    }

    /* 3. f32t_lg_down_3g_k<false/true> and loopgate_prep_32 with SINGLE_3G s_gp and no spills (!sep_h and sep_h) */
    {
        auto make_bf16_f32 = [&](int In, int Out, float mag, uint32_t sd) -> ColiCudaTensor * {
            std::vector<float> w = fvec((size_t)Out * In, mag, sd);
            for (float &v : w) {
                uint32_t u; memcpy(&u, &v, 4);
                u &= 0xffff0000u;
                memcpy(&v, &u, 4);
            }
            ColiCudaTensor *t = NULL;
            if (!coli_cuda_tensor_upload(&t, w.data(), NULL, 0, In, Out, 0) || !L4->ink2_f32_bf16_prep(t, w.data())) {
                printf("  FAIL bf16 prep\n");
                fails++;
            }
            return t;
        };
        ColiCudaTensor *t_lg[9];
        for (int g = 0; g < 3; g++) {
            t_lg[g * 3 + 0] = make_bf16_f32(2 * D, 64, 0.2f, 500u + (uint32_t)(g * 3 + 0));
            t_lg[g * 3 + 1] = make_bf16_f32(64, D,     0.3f, 500u + (uint32_t)(g * 3 + 1));
            t_lg[g * 3 + 2] = make_bf16_f32(64, D,     0.3f, 500u + (uint32_t)(g * 3 + 2));
        }
        for (int S : {293, 1024}) {
            for (int sep_h : {0, 1}) {
                const int nl = 12, r_h_off = 12 * nl * S;
                std::vector<float> hq_i = fvec((size_t)S * D, 1.3f, 701u + (uint32_t)S);
                std::vector<float> hk_i = fvec((size_t)S * D, 1.2f, 702u + (uint32_t)S);
                std::vector<float> hv_i = fvec((size_t)S * D, 1.1f, 703u + (uint32_t)S);
                std::vector<float> vr_i = fvec((size_t)2 * S * D, 1.0f, 704u + (uint32_t)S);
                std::vector<float> meta_i = fvec((size_t)(12 * nl + 3) * S, 0.6f, 705u + (uint32_t)S);
                for (int r = 0; r < 3 * S; r++) meta_i[r_h_off + r] = 0.5f + 0.4f * fabsf(meta_i[r_h_off + r]);
                CcBuf *bhq0 = upf(hq_i), *bhk0 = upf(hk_i), *bhv0 = upf(hv_i);
                CcBuf *bhq1 = upf(hq_i), *bhk1 = upf(hk_i), *bhv1 = upf(hv_i);
                CcBuf *bvr = upf(vr_i), *bmeta = upf(meta_i);
                CcBuf *blz0 = L4->buf((size_t)3 * S * 64u * 4u, CC_DEV), *blz1 = L4->buf((size_t)3 * S * 64u * 4u, CC_DEV);
                setenv("COLI_CUDA_INK2_PREFILL_COAL_I8", "0", 1);
                int okl0 = L4->begin() &&
                           (L4->ink2_loopgate_prep_pf(t_lg, 3, nl, 2, 0, bhq0, sep_h ? bhk0 : NULL, sep_h ? bhv0 : NULL,
                                                     bvr, bmeta, r_h_off, blz0, bhq0, bhk0, bhv0, S) == 1) &&
                           L4->submit(1);
                setenv("COLI_CUDA_INK2_PREFILL_COAL_I8", "1", 1);
                int okl1 = L4->begin() &&
                           (L4->ink2_loopgate_prep_pf(t_lg, 3, nl, 2, 0, bhq1, sep_h ? bhk1 : NULL, sep_h ? bhv1 : NULL,
                                                     bvr, bmeta, r_h_off, blz1, bhq1, bhk1, bhv1, S) == 1) &&
                           L4->submit(1);
                char tag[96];
                snprintf(tag, sizeof tag, "lg-lz S=%d sep=%d", S, sep_h);
                check_bits(down(blz0, 0, (size_t)3 * S * 64u), down(blz1, 0, (size_t)3 * S * 64u), okl0 && okl1, tag);
                snprintf(tag, sizeof tag, "lg-yq S=%d sep=%d", S, sep_h);
                check_bits(down(bhq0, 0, (size_t)S * D), down(bhq1, 0, (size_t)S * D), okl0 && okl1, tag);
                snprintf(tag, sizeof tag, "lg-yk S=%d sep=%d", S, sep_h);
                check_bits(down(bhk0, 0, (size_t)S * D), down(bhk1, 0, (size_t)S * D), okl0 && okl1, tag);
                snprintf(tag, sizeof tag, "lg-yv S=%d sep=%d", S, sep_h);
                check_bits(down(bhv0, 0, (size_t)S * D), down(bhv1, 0, (size_t)S * D), okl0 && okl1, tag);
                CcBuf *lgb[] = {bhq0, bhk0, bhv0, bhq1, bhk1, bhv1, bvr, bmeta, blz0, blz1};
                for (CcBuf *b : lgb) L4->free(b);
            }
        }
        for (int g = 0; g < 9; g++) coli_cuda_tensor_free(t_lg[g]);
    }

    if (saved_coal_i8.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_COAL_I8");
    else setenv("COLI_CUDA_INK2_PREFILL_COAL_I8", saved_coal_i8.c_str(), 1);
}

static void test_imma_5mat_bits(void) {
    if (ink2_sm_major() < 8 ||
        !L4->ink2_qkrvag_pf || !L4->ink2_qkrvag_f16x_pf || !L4->ink2_dense_q8_repack) return;
    if (L4->ink2_prewarm) L4->ink2_prewarm(1024, 8, 2304, 1152, 128, 24, 128, 4096);

    const char *p_g5 = getenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT");
    const std::string saved_g5 = p_g5 ? p_g5 : "";
    const char *p_nc = getenv("COLI_CUDA_INK2_DECODE_ATTN_TILES");
    const std::string saved_nc = p_nc ? p_nc : "";

    auto poison = [&](CcBuf *b, size_t nf) {
        std::vector<float> p(nf, -777.5f);
        L4->begin(); L4->write(b, 0, p.data(), nf * sizeof(float)); L4->submit(1);
    };

    /* 1. hcm_imma_q8_5mat_128_k vs hcm_imma_q8_5mat_k<128> (S=512 split-K & S=1024, FP32 & pre-INT8) */
    {
        const int D = 2304;
        const int O5[5] = {3072, 1024, 1024, 384, 3072};
        ColiCudaTensor *t5[5] = {};
        uint32_t rng = 0x32a510a0u;
        auto lrnd = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        for (int j = 0; j < 5; j++) {
            const size_t rb = (size_t)(D / 32) * 34u;
            std::vector<uint8_t> w((size_t)O5[j] * rb);
            for (int r = 0; r < O5[j]; r++) {
                uint8_t *row = w.data() + (size_t)r * rb;
                for (size_t b = 0; b < rb; b++) row[b] = (uint8_t)(lrnd() & 255);
                for (size_t b = 0; b < rb; b += 34) { row[b] = 0x00; row[b + 1] = (uint8_t)(0x24 + (lrnd() % 3)); }
            }
            if (!coli_cuda_tensor_upload(&t5[j], w.data(), NULL, 108, D, O5[j], 0)) {
                printf("  FAIL upload %d\n", j); fails++; return;
            }
        }
        L4->begin(); L4->ink2_dense_q8_repack(t5, 5, 16); L4->submit(1);
        for (int S : {512, 1024}) {
            std::vector<float> hxq = fvec((size_t)S * D, 1.3f);
            std::vector<float> hxk = fvec((size_t)S * D, 1.2f);
            std::vector<float> hxv = fvec((size_t)S * D, 1.1f);
            CcBuf *bxq = upf(hxq), *bxk = upf(hxk), *bxv = upf(hxv);
            const size_t vs = (size_t)S * O5[1];
            CcBuf *byq0 = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv0 = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
            CcBuf *byr0 = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt0 = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
            CcBuf *byq1 = L4->buf((size_t)S * O5[0] * 4u, CC_DEV), *bykv1 = L4->buf((size_t)S * (O5[1] + O5[2]) * 4u, CC_DEV);
            CcBuf *byr1 = L4->buf((size_t)S * O5[3] * 4u, CC_DEV), *bygt1 = L4->buf((size_t)S * O5[4] * 4u, CC_DEV);
            poison(byq0, (size_t)S * O5[0]); poison(bykv0, (size_t)S * (O5[1] + O5[2]));
            poison(byr0, (size_t)S * O5[3]); poison(bygt0, (size_t)S * O5[4]);
            poison(byq1, (size_t)S * O5[0]); poison(bykv1, (size_t)S * (O5[1] + O5[2]));
            poison(byr1, (size_t)S * O5[3]); poison(bygt1, (size_t)S * O5[4]);

            setenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT", "0", 1);
            int ok0 = L4->begin() && L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bxq, bxk, bxv, byq0, bykv0, vs, byr0, bygt0, S) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT", "1", 1);
            int ok1 = L4->begin() && L4->ink2_qkrvag_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bxq, bxk, bxv, byq1, bykv1, vs, byr1, bygt1, S) && L4->submit(1);
            char tag[96];
            snprintf(tag, sizeof tag, "5mat-v2-q S=%d", S);
            check_bits(down(byq0, 0, (size_t)S * O5[0]), down(byq1, 0, (size_t)S * O5[0]), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "5mat-v2-kv S=%d", S);
            check_bits(down(bykv0, 0, (size_t)S * (O5[1] + O5[2])), down(bykv1, 0, (size_t)S * (O5[1] + O5[2])), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "5mat-v2-r-sk S=%d", S);
            check_bits(down(byr0, 0, (size_t)S * O5[3]), down(byr1, 0, (size_t)S * O5[3]), ok0 && ok1, tag);
            snprintf(tag, sizeof tag, "5mat-v2-ag S=%d", S);
            check_bits(down(bygt0, 0, (size_t)S * O5[4]), down(bygt1, 0, (size_t)S * O5[4]), ok0 && ok1, tag);

            /* Pre-INT8 path (-S) */
            CcBuf *bprm = upf(fvec((size_t)3 * D, 1.1f));
            CcBuf *bn0 = L4->buf((size_t)S * D * 4u, CC_DEV), *bn1 = L4->buf((size_t)S * D * 4u, CC_DEV), *bn2 = L4->buf((size_t)S * D * 4u, CC_DEV);
            CcBuf *bh01 = L4->buf((size_t)2 * S * D * 2u, CC_DEV), *bh2 = L4->buf((size_t)S * D * 2u, CC_DEV);
            CcInk2NormMulti nm3 = {S, D, 3, 0, 0, 0, {0, D, 2 * D}, 1e-5f, 1.f};
            poison(byq0, (size_t)S * O5[0]); poison(byr0, (size_t)S * O5[3]);
            poison(byq1, (size_t)S * O5[0]); poison(byr1, (size_t)S * O5[3]);
            setenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT", "0", 1);
            int okp0 = L4->begin() &&
                       L4->ink2_norm_multi_f16(bxq, bxk, bxv, bprm, bn0, bn1, bn2, bh01, 0, bh01, (size_t)S * D, bh2, 0, 2, &nm3) &&
                       (L4->ink2_qkrvag_f16x_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bh01, 0, bh01, (size_t)S * D, bh2, 0,
                                               byq0, bykv0, vs, byr0, bygt0, -S) == 1) && L4->submit(1);
            setenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT", "1", 1);
            int okp1 = L4->begin() &&
                       (L4->ink2_qkrvag_f16x_pf(t5[0], t5[1], t5[2], t5[3], t5[4], bh01, 0, bh01, (size_t)S * D, bh2, 0,
                                               byq1, bykv1, vs, byr1, bygt1, -S) == 1) && L4->submit(1);
            snprintf(tag, sizeof tag, "5mat-v2-prei8-q S=%d", S);
            check_bits(down(byq0, 0, (size_t)S * O5[0]), down(byq1, 0, (size_t)S * O5[0]), okp0 && okp1, tag);
            snprintf(tag, sizeof tag, "5mat-v2-prei8-r S=%d", S);
            check_bits(down(byr0, 0, (size_t)S * O5[3]), down(byr1, 0, (size_t)S * O5[3]), okp0 && okp1, tag);

            CcBuf *bs[] = {bxq, bxk, bxv, byq0, bykv0, byr0, bygt0, byq1, bykv1, byr1, bygt1, bprm, bn0, bn1, bn2, bh01, bh2};
            for (CcBuf *b : bs) L4->free(b);
        }
        L4->begin(); L4->ink2_dense_q8_repack(t5, 5, 0); L4->submit(1);
        for (int j = 0; j < 5; j++) coli_cuda_tensor_free(t5[j]);
    }

    /* 2. COLI_CUDA_INK2_DECODE_ATTN_TILES at 12 and 5 bit-identical on sliding window=1024 wrapped ring (nc=8) & global pos=1500 (nc=12) */
    if (L4->ink2_caps() & CC_INK2_L4_S1_FUSIONS) {
        setenv("COLI_CUDA_INK2_DECODE_ATTN_TILES", "12", 1);
        test_relattn_mini_bits(1, 1500, 1024, 1024, 1024, 1, true);
        test_relattn_mini_bits(1, 1500, 0, 1600, 1024, 1, true);
        setenv("COLI_CUDA_INK2_DECODE_ATTN_TILES", "5", 1);
        test_relattn_mini_bits(1, 1500, 1024, 1024, 1024, 1, true);
    }

    if (saved_g5.empty()) unsetenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT"); else setenv("COLI_CUDA_INK2_PREFILL_IMMA_5MAT", saved_g5.c_str(), 1);
    if (saved_nc.empty()) unsetenv("COLI_CUDA_INK2_DECODE_ATTN_TILES"); else setenv("COLI_CUDA_INK2_DECODE_ATTN_TILES", saved_nc.c_str(), 1);
}

/* A refused nested capture must leave the outer owner intact. Commands recorded in a
 * discarded graph must not run; afterwards the public graph must still work on the same stream. */
static void test_graph_owners(void) {
    if (!(L4->ink2_caps() & CC_INK2_L4_S1_FUSIONS)) return;
    CcBuf *pos = upf({0.f}), *word = upf({3.f});
    int ok = T->begin() && L4->ink2_graph_begin(pos);
    if (ok) {
        ok = !T->graph_begin() && T->zero(word, 0, 1);
        void *discarded = L4->ink2_graph_end(0);
        if (discarded) { L4->ink2_graph_free(discarded); ok = 0; }
    }
    ok = T->submit(1) && ok && !T->lost() && down(word, 0, 1)[0] == 3.f;
    if (ok && T->begin() && T->graph_begin()) {
        ok = !L4->ink2_graph_begin(pos) && T->zero(word, 0, 1);
        int broke = 0;
        void *g = T->graph_end(&broke);
        ok = ok && g && !broke && T->graph_launch(g) && T->submit(1) && down(word, 0, 1)[0] == 0.f;
        if (g) T->graph_free(g);
    } else ok = 0;
    check(ok ? 0 : 1, 0.5, "capture has one owner; a declined capture does not lose the device");
    T->free(pos); T->free(word);
}
static void test_public_attention(void);
static void test_single_attention(void);
static void test_public_rows(void);
static int test_single_fusions(void);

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
#ifdef _WIN32
    _putenv_s("COLI_CUDA_CHAIN_TEST", "1");
#else
    setenv("COLI_CUDA_CHAIN_TEST", "1", 1);
#endif
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) { printf("cuda-inkc-check: no CUDA device\n"); return 1; }
    T = coli_cuda_chain_ops();
    if (!T || !T->init(dev) || !T->ready()) { printf("cuda-inkc-check: no CUDA chain on this machine\n"); return 1; }
    if (T->size < offsetof(ColiCudaChainOps, ink2_dconv) + sizeof T->ink2_dconv || !T->sconv || !T->relattn) {
        printf("cuda-inkc-check: the module has no Inkling ops\n"); return 1;
    }
    if (coli_cuda_ink2_chain_ops(1u)) { puts("FAIL accepted the incompatible private v1 table"); return 1; }
    L4 = coli_cuda_ink2_chain_ops(CC_INK2_CHAIN_VERSION);
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    if (L4) { printf("hip-inkc-check: unexpected NVIDIA extension\n"); return 1; }
    test_public_attention();
    test_public_rows();
    printf(fails ? "hip-inkc-check: %d FAILED\n" : "hip-inkc-check: public ops passed\n", fails);
    return fails ? 1 : 0;
#endif
    if (!L4 || L4->size < sizeof *L4 || T->relattn == L4->relattn) {
        printf("cuda-inkc-check: missing separate public and private Inkling-2 attention launchers\n"); return 1;
    }
    if (getenv("INK2_L4_FUSIONS_ONLY")) {
        if (!(L4->ink2_caps() & CC_INK2_L4_S1_FUSIONS)) return 1;
        test_l4_s1_fusions();
        return fails ? 1 : 0;
    }
    if (getenv("INK2_DEC_ROW_ONLY") && *getenv("INK2_DEC_ROW_ONLY") == '1') {
        printf("dec-v2 relattn/q8-preq bit-exact\n");
        test_dec_row_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_PF_PROJ_ONLY") && *getenv("INK2_PF_PROJ_ONLY") == '1') {
        printf("prefill projections/loopgate/mix3norm bit-exact\n");
        test_pf_proj_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_BF16_ONLY") && *getenv("INK2_BF16_ONLY") == '1') {
        printf("prefill embd/bf16-f32t/loop-prep bit-exact\n");
        test_bf16_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_CONV_KV_ONLY") && *getenv("INK2_CONV_KV_ONLY") == '1') {
        printf("prefill conv-1l/kv-prep-scatter/glob-v8/slid-v6 bit-exact\n");
        test_conv_kv_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_MOE_TILES_ONLY") && *getenv("INK2_MOE_TILES_ONLY") == '1') {
        printf("prefill/decode moe-mt16 repack-16x128/simt8/l2-slice bit-exact\n");
        test_moe_tiles_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_FLASH_ATTN_ONLY") && *getenv("INK2_FLASH_ATTN_ONLY") == '1') {
        printf("prefill flash-relattn bf16 tensor-core qualification\n");
        test_flash_attn();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_QR_CLIP_ONLY") && *getenv("INK2_QR_CLIP_ONLY") == '1') {
        printf("prefill flash-relattn bf16_qr cp.async + fused qr_clip 0-bit\n");
        test_qr_clip_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_MOE_CPASYNC_ONLY") && *getenv("INK2_MOE_CPASYNC_ONLY") == '1') {
        printf("prefill moe-mt16 4-stage cp.async + 2-stage weight prefetch + L2 xh 0-bit\n");
        test_moe_cpasync_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_F16_OPROJ_ONLY") && *getenv("INK2_F16_OPROJ_ONLY") == '1') {
        printf("prefill direct-f16-oproj + dual-write norms/mixes + 0-spill moe 0-bit\n");
        test_f16_oproj_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_IMMA_ONLY") && *getenv("INK2_IMMA_ONLY") == '1') {
        printf("prefill 0-bit nvfp4 + imma-q8 + flash-relattn-v3 qualification\n");
        test_imma_qual();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_KV16_DIRECT_ONLY") && *getenv("INK2_KV16_DIRECT_ONLY") == '1') {
        printf("prefill 0-bit embd_q8_fast + kv_prep_w4 + tcv3_ring16 + disc_qg\n");
        test_kv16_direct_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_NORM_FUSE_ONLY") && *getenv("INK2_NORM_FUSE_ONLY") == '1') {
        printf("prefill 0-bit mix_evict/norm_2304/loop_prep_4w + norm_x + loopgate_mt + router_fused\n");
        test_norm_fuse_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_SCONV_ROUTE_ONLY") && *getenv("INK2_SCONV_ROUTE_ONLY") == '1') {
        printf("prefill 0-bit sconv_ck4 + route_place_win + vm_scatter_sconv3_2s\n");
        test_sconv_route_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_COAL_I8_ONLY") && *getenv("INK2_COAL_I8_ONLY") == '1') {
        printf("prefill 0-bit tc_f16_coal_i8 + nvfp4_rows64_0spill + lg_down_3g\n");
        test_coal_i8_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_IMMA_5MAT_ONLY") && *getenv("INK2_IMMA_5MAT_ONLY") == '1') {
        printf("prefill 0-bit 5mat_128 + head_s1_nc12\n");
        test_imma_5mat_bits();
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_PF_ATTN_RACE") && *getenv("INK2_PF_ATTN_RACE") == '1') {
        printf("prefill relattn racecheck (glob long, glob LPT/L2, slid mt16/mt8 — all branches)\n");
        test_relattn_mini_bits(65,   140, 128,  128, 64, 1); /* slid mt8: wrap + relp + non-relp + partial + full16 */
        test_relattn_mini_bits(208,  140, 128,  128, 64, 1); /* slid mt16: wrap + relp + non-relp + partial + full16 */
        test_relattn_mini_bits(65,     0,   0,  256, 64, 1); /* glob LPT */
        test_relattn_mini_bits(65,   140,   0,  256, 64, 1); /* glob L2-share: relp + non-relp + both_full + partial */
        test_relattn_mini_bits(513, 2048,   0, 2600, 64, 1); /* glob long: fast_lin + relp + non-relp + V0 overlap + partial */
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    if (getenv("INK2_PF_ATTN_ONLY") && *getenv("INK2_PF_ATTN_ONLY") == '1') {
        printf("prefill relattn (glob long, glob LPT/L2, slid mt16/mt8) bit-exact\n");
        test_relattn_mini_bits(65,   1024, 1024, 1024, 1024, 1); /* slid mt8 min S > 64 */
        test_relattn_mini_bits(130,  1016, 1024, 1024, 1024, 1); /* slid mt8 crossing window + wrapped */
        test_relattn_mini_bits(131,  2048, 1024, 1024, 1024, 1); /* slid mt8 Chat 8 tail sink=1 */
        test_relattn_mini_bits(131,  2048, 1024, 1024, 1024, 0); /* slid mt8 Chat 8 tail sink=0 */
        test_relattn_mini_bits(131,  1500, 1024, 1000, 1024, 1); /* slid mt8 non-pow2 cap (cap_mask==-1) */
        test_relattn_mini_bits(293,  2048, 1024, 1024, 1024, 1); /* slid mt16 Chat 2 tail */
        test_relattn_mini_bits(513,  1500, 1024, 1000, 1024, 1); /* slid mt16 non-pow2 cap */
        test_relattn_mini_bits(1024,  300, 1024, 1024, 1024, 1); /* slid mt16 mixed cache+step */
        test_relattn_mini_bits(1024, 1536, 1024, 1024, 1024, 1); /* slid mt16 wrapped ring */
        test_relattn_mini_bits(131,     0,    0,  512, 1024, 1); /* glob LPT partial tile */
        test_relattn_mini_bits(512,     0,    0,  648, 1024, 1); /* glob LPT 512 global */
        test_relattn_mini_bits(512,     0, 1024, 1024, 1024, 1); /* glob LPT 512 sliding no_slide */
        test_relattn_mini_bits(1024,    0,    0, 2048, 1024, 1); /* glob LPT 1024 pb=0 */
        test_relattn_mini_bits(1024, 1024,    0, 3072, 1024, 1); /* glob L2-share 1024 pb=1024 (faster than glob long here) */
        test_relattn_mini_bits(293,  2048,    0, 3072, 1024, 1); /* glob L2-share Chat 2 global tail */
        test_relattn_mini_bits(131,  2048,    0, 3072, 1024, 0); /* glob L2-share Chat 8 global tail sink=0 */
        test_relattn_mini_bits(513,  2048,    0, 2700, 1024, 1); /* glob long partial tile + dist<ext & dist>=ext */
        test_relattn_mini_bits(1024, 2048,    0, 4096, 1024, 1); /* glob long 4.000-wave sink=1 */
        test_relattn_mini_bits(1024, 2048,    0, 4096, 1024, 0); /* glob long 4.000-wave sink=0 */
        printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
        return fails ? 1 : 0;
    }
    test_graph_owners();
    test_public_attention();
    test_single_attention();
    test_public_rows();
    return test_single_fusions();
}

static void test_public_attention(void) {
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
}
static void test_single_attention(void) {
    test_relattn_mini_bits(1, 64, 1024, 1024, 1024, 1);      /* sliding decode pos < 128 (do_split + nc_live=1) */
    test_relattn_mini_bits(1, 127, 0, 256, 1024, 1);         /* global decode pos=127 (non-split) */
    test_relattn_mini_bits(1, 128, 0, 256, 1024, 1);         /* global decode pos=128 (split nc=2) */
    test_relattn_mini_bits(1, 1500, 1024, 1024, 1024, 1);    /* sliding decode wrapped ring */
    test_relattn_mini_bits(1, 1500, 0, 1600, 1024, 1);       /* global decode dist >= ext */
    test_relattn_mini_bits(64, 0, 1024, 1024, 1024, 1);      /* MT=4 short prompt */
    test_relattn_mini_bits(130, 1016, 1024, 1024, 1024, 1);  /* slid mt8 crossing window=1024 boundary + wrapped ring */
    test_relattn_mini_bits(131, 2048, 1024, 1024, 1024, 1);  /* slid mt8 Chat 8 tail */
    test_relattn_mini_bits(131, 1500, 1024, 1000, 1024, 1);  /* slid mt8 non-pow2 cap */
    test_relattn_mini_bits(293, 2048, 1024, 1024, 1024, 1);  /* slid mt16 Chat 2 tail */
    test_relattn_mini_bits(293, 2048, 0, 3072, 1024, 1);     /* glob L2-share Chat 2 global tail */
    test_relattn_mini_bits(512, 0, 0, 648, 1024, 1);         /* glob LPT r03 global prompt */
    test_relattn_mini_bits(512, 0, 1024, 1024, 1024, 1);     /* glob r03 sliding prompt (pos+S <= window) */
    test_relattn_mini_bits(513, 2048, 0, 2700, 1024, 1);     /* glob long partial last tile + dist >= ext + dist < ext */
    test_relattn_mini_bits(1024, 0, 0, 2048, 1024, 1);       /* glob LPT S=1024 pb=0 */
    test_relattn_mini_bits(1024, 1024, 0, 3072, 1024, 1);    /* glob L2-share S=1024 pb=1024 */
    test_relattn_mini_bits(1024, 2048, 0, 4096, 1024, 1);    /* glob long S=1024 4.000-wave global (fast_lin + dist>=ext + sink=1) */
    test_relattn_mini_bits(1024, 2048, 0, 4096, 1024, 0);    /* glob long S=1024 sink=0 */
    test_relattn_mini_bits(513, 1500, 1024, 1024, 1024, 1);  /* slid sliding wrapped ring */
    test_relattn_mini_bits(1024, 1500, 1024, 1024, 1024, 1); /* slid S=1024 sliding wrapped ring */
}
static void test_public_rows(void) {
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
}
static int test_single_fusions(void) {
    printf("fusions bit-exact\n");
    test_l4_s1_fusions();
    test_fusions_bits();
    printf("mix/route bit-exact\n");
    test_mix_route_bits();
    printf("dec-v2 relattn/q8-preq bit-exact\n");
    test_dec_row_bits();
    printf("prefill projections/loopgate/mix3norm bit-exact\n");
    test_pf_proj_bits();
    printf("prefill embd/bf16-f32t/loop-prep bit-exact\n");
    test_bf16_bits();
    printf("prefill conv-1l/kv-prep-scatter/glob-v8/slid-v6 bit-exact\n");
    test_conv_kv_bits();
    printf("prefill/decode moe-mt16 repack-16x128/simt8/l2-slice bit-exact\n");
    test_moe_tiles_bits();
    printf("prefill flash-relattn bf16 tensor-core qualification\n");
    test_flash_attn();
    printf("prefill flash-relattn bf16_qr cp.async + fused qr_clip 0-bit\n");
    test_qr_clip_bits();
    printf("prefill moe-mt16 4-stage cp.async + 2-stage weight prefetch + L2 xh 0-bit\n");
    test_moe_cpasync_bits();
    printf("prefill direct-f16-oproj + dual-write norms/mixes + 0-spill moe 0-bit\n");
    test_f16_oproj_bits();
    printf("prefill 0-bit nvfp4 + imma-q8 + flash-relattn-v3 qualification\n");
    test_imma_qual();
    printf("prefill 0-bit embd_q8_fast + kv_prep_w4 + tcv3_ring16 + disc_qg\n");
    test_kv16_direct_bits();
    printf("prefill 0-bit mix_evict/norm_2304/loop_prep_4w + norm_x + loopgate_mt + router_fused\n");
    test_norm_fuse_bits();
    printf("prefill 0-bit sconv_ck4 + route_place_win + vm_scatter_sconv3_2s\n");
    test_sconv_route_bits();
    printf("prefill 0-bit tc_f16_coal_i8 + nvfp4_rows64_0spill + lg_down_3g\n");
    test_coal_i8_bits();
    printf("prefill 0-bit 5mat_128 + head_s1_nc12\n");
    test_imma_5mat_bits();
    printf(fails ? "cuda-inkc-check: %d FAILED\n" : "cuda-inkc-check: all passed\n", fails);
    return fails ? 1 : 0;
}
