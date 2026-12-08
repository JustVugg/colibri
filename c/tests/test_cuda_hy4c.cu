/* Hy4-Flash's layer ops on the CUDA chain (cuda_hy4c.cuh) against hy4_flash.c's arithmetic, on a real device:
 *   hc      the iHC mix (mode 0, with and without the norm after it) and the head's (mode 1), Hy4's width;
 *   engram  the Engram's gate into the four streams, a masked row left as it was;
 *   rope    the interleaved 3D M-RoPE at text positions (three equal) and a picture's (three apart), far ones too;
 *   kv      a latent row's norm and RoPE into its slot, a ring's and a full cache's, and the host's copy;
 *   put     rows into their slots;
 *   pool    the indexer's groups a step completes, from the step buffer's P0 and NP;
 *   sel     the groups' scores, then the choice on the device's own scores against the CPU's choice on them (the
 *           same list, ties to the earlier group), a row whose context fits whole, the tail;
 *   attn    the sink attention over a list, a window on a ring and every position, rows in groups;
 *   bf16    the chain's matmul on a bf16 matrix (fmt 9, Hy4's trunk): the warp GEMV of a decode step's rows and the
 *           TF32 tensor cores of a prompt chunk's, against the sums in double; a row's bits the same whatever S.
 * The device sums in its own order and its expf and the matmul-free dots differ from the CPU's in the last bits:
 * the bound is 2e-5 relative to the largest output (the RoPE's angles in double: 2e-6). The lists must be equal.
 * make CUDA=1 cuda-hy4c-check */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "../backend_cuda.h"
#include "../cuda_chain.h"

static const ColiCudaChainOps *T;
static int fails;
static void ck(int ok, const char *what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) fails++; }
static unsigned g_rng = 4242;
static unsigned rnd() { g_rng = g_rng * 1103515245u + 12345u; return (g_rng >> 8) & 0xffffff; }
static float frnd() { return ((int)(rnd() % 2001) - 1000) / 1000.0f; }
static std::vector<float> fvec(size_t n, float scale) { std::vector<float> v(n); for (auto &x : v) x = frnd() * scale; return v; }
static CcBuf *upb(const void *p, size_t bytes) {
    CcBuf *b = T->buf(bytes ? bytes : 4, CC_DEV);
    if (!b || !T->begin() || !T->write(b, 0, p, bytes) || !T->submit(1)) { printf("  FAIL upload\n"); fails++; }
    return b;
}
static CcBuf *upf(const std::vector<float> &v) { return upb(v.data(), v.size() * 4); }
static CcBuf *upi(const std::vector<int> &v) { return upb(v.data(), v.size() * 4); }
static std::vector<float> down(CcBuf *b, size_t n) {
    std::vector<float> v(n);
    if (!T->read(b, 0, v.data(), n * 4)) { printf("  FAIL read back\n"); fails++; }
    return v;
}
static std::vector<int> downi(CcBuf *b, size_t n) {
    std::vector<int> v(n);
    if (!T->read(b, 0, v.data(), n * 4)) { printf("  FAIL read back\n"); fails++; }
    return v;
}
static double rel_to_max(const float *a, const float *b, size_t n) {
    double w = 0, m = 0;
    for (size_t i = 0; i < n; i++) { if (!std::isfinite(a[i])) return 1e30; w = fmax(w, fabs((double)a[i] - b[i])); m = fmax(m, fabs((double)b[i])); }
    return m > 0 ? w / m : w;
}

/* ---- hy4_flash.c's arithmetic ---- */
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static void rms(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; i++) out[i] = w ? x[i] * inv * w[i] : x[i] * inv;
}
static void rope3(float *x, int rd, const int *p, float theta, const int *sec) {
    for (int j = 0; j < rd / 2; j++) {
        const int pos = (j % 3 == 1 && j < 3 * sec[1]) ? p[1] : (j % 3 == 2 && j < 3 * sec[2]) ? p[2] : p[0];
        float freq = 1.0f / powf(theta, (float)(2 * j) / (float)rd), ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang), a = x[2 * j], b = x[2 * j + 1];
        x[2 * j] = a * c - b * s;
        x[2 * j + 1] = a * s + b * c;
    }
}
static std::vector<float> freqs(float theta, int R) {
    std::vector<float> f(R / 2);
    for (int j = 0; j < R / 2; j++) f[j] = 1.0f / powf(theta, (float)(2 * j) / (float)R);
    return f;
}
static const int SEC[3] = {12, 10, 10};

/* ---- hc ---- */
static void test_hc(int S, int H, int D, int mode, int norm) {
    const int HD = H * D, nm = mode ? H : 2 * H;
    std::vector<float> x = fvec((size_t)S * HD, 1.f), prm;
    std::vector<float> fn = fvec((size_t)nm * HD, 0.05f), sc = {0.7f, 1.3f}, bs = fvec(2 * (size_t)H, 1.f), nw = fvec(D, 1.f);
    const int fn_off = 5, sc_off = fn_off + nm * HD, b_off = sc_off + 2, nw_off = b_off + 2 * H;
    prm.assign((size_t)nw_off + D, 0.f);
    std::copy(fn.begin(), fn.end(), prm.begin() + fn_off); std::copy(sc.begin(), sc.end(), prm.begin() + sc_off);
    std::copy(bs.begin(), bs.end(), prm.begin() + b_off); std::copy(nw.begin(), nw.end(), prm.begin() + nw_off);
    CcBuf *bx = upf(x), *bp = upf(prm), *by = T->buf((size_t)S * D * 4, CC_DEV), *bw = T->buf((size_t)S * H * 4 + 4, CC_DEV);
    CcBuf *bpart = T->buf(cc_hy4_hc_floats(S, H, D) * 4, CC_DEV);
    CcHy4Hc p = {S, H, D, mode, 0, HD, fn_off, sc_off, b_off, 0, D, 0, norm ? nw_off : -1, 1e-6f, 1e-6f, 2.0f, 1e-5f};
    int ok = by && bw && bpart && T->begin() && T->hy4_hc(bx, bp, by, bw, bpart, &p) && T->submit(1);
    std::vector<float> y = down(by, (size_t)S * D), w = down(bw, (size_t)S * H);
    double worst = 0, wworst = 0;
    std::vector<float> flat(HD), mix(nm), cur(D), want(D);
    for (int s = 0; s < S && ok; s++) {
        const float *xs = x.data() + (size_t)s * HD;
        rms(flat.data(), xs, nullptr, HD, 1e-6f);
        for (int r = 0; r < nm; r++) { float a = 0; for (int i = 0; i < HD; i++) a += fn[(size_t)r * HD + i] * flat[i]; mix[r] = a; }
        float pre[16], post[16];
        for (int h = 0; h < H; h++) {
            pre[h] = sigm(mix[h] * sc[0] + bs[h]) + 1e-6f;
            if (!mode) post[h] = sigm(mix[H + h] * sc[1] + bs[H + h]) * 2.0f + 1e-6f;
        }
        for (int d = 0; d < D; d++) { float a = 0; for (int h = 0; h < H; h++) a += xs[(size_t)h * D + d] * pre[h]; cur[d] = a; }
        if (norm) rms(want.data(), cur.data(), nw.data(), D, 1e-5f); else want = cur;
        worst = fmax(worst, rel_to_max(y.data() + (size_t)s * D, want.data(), D));
        if (!mode) wworst = fmax(wworst, rel_to_max(w.data() + (size_t)s * H, post, H));
    }
    char what[160];
    snprintf(what, sizeof what, "hc S=%d H=%d D=%d mode %d%s: rel %.2e, post weights %.2e", S, H, D, mode, norm ? " normed" : "", worst, wworst);
    ck(ok && worst < 2e-5 && wworst < 2e-5, what);
    T->free(bx); T->free(bp); T->free(by); T->free(bw); T->free(bpart);
}

/* ---- the step buffer ---- */
static std::vector<int> step(int pos0, int S, int p0, int np, const int (*rp)[3], const int *mask) {
    std::vector<int> st((size_t)CC_HY4_ST_ROW + 4 * (size_t)S, 0);
    st[CC_HY4_ST_POS0] = pos0; st[1] = S; st[CC_HY4_ST_P0] = p0; st[CC_HY4_ST_NP] = np;
    for (int s = 0; s < S; s++) {
        for (int k = 0; k < 3; k++) st[CC_HY4_ST_ROW + 4 * s + k] = rp ? rp[s][k] : pos0 + s;
        st[CC_HY4_ST_ROW + 4 * s + 3] = mask ? mask[s] : 0;
    }
    return st;
}

/* ---- engram ---- */
static void test_engram(int S, int H, int D) {
    const float eps = 1.1920929e-07f;
    std::vector<float> kv = fvec((size_t)S * (H + 1) * D, 1.f), x = fvec((size_t)S * H * D, 1.f);
    std::vector<float> b = fvec((size_t)(H + 1) * D, 0.2f), g = fvec((size_t)H * D, 1.f), hs = fvec((size_t)H * D, 0.3f), pg = fvec(D, 1.f);
    std::vector<float> prm;
    const int b_off = 0, g_off = b_off + (H + 1) * D, hs_off = g_off + H * D, pg_off = hs_off + H * D;
    prm.insert(prm.end(), b.begin(), b.end()); prm.insert(prm.end(), g.begin(), g.end());
    prm.insert(prm.end(), hs.begin(), hs.end()); prm.insert(prm.end(), pg.begin(), pg.end());
    std::vector<int> mask(S, 0);
    mask[S - 1] = 1;
    std::vector<int> st = step(10, S, 0, 0, nullptr, mask.data());
    CcBuf *bk = upf(kv), *bx = upf(x), *bp = upf(prm), *bs = upi(st);
    CcHy4Engram p = {S, H, D, 0, 0, (H + 1) * D, 0, H * D, b_off, g_off, hs_off, pg_off, eps};
    int ok = T->begin() && T->hy4_engram(bk, bp, bs, bx, &p) && T->submit(1);
    std::vector<float> y = down(bx, (size_t)S * H * D), want = x;
    std::vector<float> kvb((size_t)(H + 1) * D), sig(D), nx(D), nk(D);
    for (int s = 0; s < S - 1; s++) {
        for (int i = 0; i < (H + 1) * D; i++) kvb[i] = kv[(size_t)s * (H + 1) * D + i] + b[i];
        rms(sig.data(), kvb.data() + (size_t)H * D, pg.data(), D, eps);
        for (int h = 0; h < H; h++) {
            float *xh = want.data() + ((size_t)s * H + h) * D;
            rms(nx.data(), xh, nullptr, D, eps); rms(nk.data(), kvb.data() + (size_t)h * D, nullptr, D, eps);
            double dot = 0;
            for (int d = 0; d < D; d++) dot += (double)nx[d] * (double)nk[d] * (double)g[(size_t)h * D + d];
            float fd = (float)dot * (1.0f / sqrtf((float)D)), mag = sqrtf(fabsf(fd) > 1e-6f ? fabsf(fd) : 1e-6f), gate = sigm(fd < 0 ? -mag : mag);
            for (int d = 0; d < D; d++) xh[d] += sig[d] * (gate + hs[(size_t)h * D + d]);
        }
    }
    const double r = rel_to_max(y.data(), want.data(), y.size());
    const int same = !memcmp(y.data() + (size_t)(S - 1) * H * D, x.data() + (size_t)(S - 1) * H * D, (size_t)H * D * 4);
    char what[160];
    snprintf(what, sizeof what, "engram S=%d H=%d D=%d: rel %.2e, the masked row %s", S, H, D, r, same ? "as it was" : "CHANGED");
    ck(ok && r < 2e-5 && same, what);
    T->free(bk); T->free(bx); T->free(bp); T->free(bs);
}

/* ---- rope ---- */
static void test_rope(int S, int nseg, int seg, int r_off, int R, int pos0, int picture) {
    std::vector<float> x = fvec((size_t)S * nseg * seg, 1.f), want = x, f = freqs(1e7f, R);
    std::vector<int> rp((size_t)S * 3);
    for (int s = 0; s < S; s++) for (int k = 0; k < 3; k++) rp[(size_t)s * 3 + k] = pos0 + s + (picture ? (int)(rnd() % 37) * k : 0);
    std::vector<int> st = step(pos0, S, 0, 0, (const int (*)[3])rp.data(), nullptr);
    CcBuf *bx = upf(x), *bp = upf(f), *bs = upi(st);
    CcHy4Rope p = {S, nseg, 0, 0, nseg * seg, seg, r_off, R, 0, SEC[1], SEC[2]};
    int ok = T->begin() && T->hy4_rope(bx, bp, bs, &p) && T->submit(1);
    std::vector<float> y = down(bx, x.size());
    for (int s = 0; s < S; s++) for (int j = 0; j < nseg; j++) rope3(want.data() + ((size_t)s * nseg + j) * seg + r_off, R, rp.data() + (size_t)s * 3, 1e7f, SEC);
    const double r = rel_to_max(y.data(), want.data(), y.size());
    char what[160];
    snprintf(what, sizeof what, "rope S=%d %d segments of %d, %d turned from %d, positions from %d%s: rel %.2e", S, nseg, seg, R, r_off, pos0,
             picture ? " (a picture's)" : "", r);
    ck(ok && r < 2e-6, what);
    T->free(bx); T->free(bp); T->free(bs);
}

/* ---- kv ---- */
static void test_kv(int S, int K, int R, int pos0, int cap, int slots) {
    const int KR = K + R;
    std::vector<float> x = fvec((size_t)S * KR, 1.f), nw = fvec(K, 1.f), f = freqs(1e4f, R), prm = nw;
    prm.insert(prm.end(), f.begin(), f.end());
    std::vector<int> st = step(pos0, S, 0, 0, nullptr, nullptr);
    CcBuf *bx = upf(x), *bp = upf(prm), *bs = upi(st), *bkv = T->buf((size_t)slots * KR * 4, CC_DEV), *bd = T->buf((size_t)S * KR * 4, CC_DEV);
    void *kv = (void *)T->dev_addr(bkv);
    CcHy4Kv p = {S, K, R, 0, 0, KR, 0, K, SEC[1], SEC[2], cap, 0, KR, 1e-5f};
    int ok = kv && T->begin() && T->zero(bkv, 0, (size_t)slots * KR) && T->hy4_kv(bx, bp, bs, kv, bd, &p) && T->submit(1);
    std::vector<float> c = down(bkv, (size_t)slots * KR), d = down(bd, (size_t)S * KR), want(KR);
    double worst = 0; int same = 1;
    for (int s = 0; s < S; s++) {
        const int pos = pos0 + s, slot = cap ? pos % cap : pos, p3[3] = {pos, pos, pos};
        rms(want.data(), x.data() + (size_t)s * KR, nw.data(), K, 1e-5f);
        memcpy(want.data() + K, x.data() + (size_t)s * KR + K, (size_t)R * 4);
        rope3(want.data() + K, R, p3, 1e4f, SEC);
        worst = fmax(worst, rel_to_max(c.data() + (size_t)slot * KR, want.data(), KR));
        same &= !memcmp(c.data() + (size_t)slot * KR, d.data() + (size_t)s * KR, (size_t)KR * 4);
    }
    char what[160];
    snprintf(what, sizeof what, "kv S=%d K=%d R=%d from %d%s: rel %.2e, the host's copy %s", S, K, R, pos0, cap ? " on a ring" : "", worst,
             same ? "the same" : "DIFFERENT");
    ck(ok && worst < 2e-5 && same, what);
    T->free(bx); T->free(bp); T->free(bs); T->free(bkv); T->free(bd);
}

/* ---- put ---- */
static void test_put(int S, int W, int pos0, int cap) {
    const int slots = cap ? cap : pos0 + S, y_row = W + 3;
    std::vector<float> x = fvec((size_t)S * W, 1.f);
    std::vector<int> st = step(pos0, S, 0, 0, nullptr, nullptr);
    CcBuf *bx = upf(x), *bs = upi(st), *by = T->buf((size_t)slots * y_row * 4 + 8, CC_DEV);
    CcHy4Put p = {S, W, 0, 0, W, 2, y_row, cap};
    int ok = T->begin() && T->zero(by, 0, (size_t)slots * y_row + 2) && T->hy4_put(bx, bs, by, &p) && T->submit(1);
    std::vector<float> y = down(by, (size_t)slots * y_row + 2);
    int same = 1;
    for (int s = 0; s < S; s++) {
        const int slot = cap ? (pos0 + s) % cap : pos0 + s;
        same &= !memcmp(y.data() + 2 + (size_t)slot * y_row, x.data() + (size_t)s * W, (size_t)W * 4);
    }
    char what[96];
    snprintf(what, sizeof what, "put S=%d W=%d from %d%s", S, W, pos0, cap ? " on a ring" : "");
    ck(ok && same, what);
    T->free(bx); T->free(bs); T->free(by);
}

/* ---- pool ---- */
static void test_pool(int ID, int kp, int R, int p0, int np) {
    const int rows = (p0 + np) * kp, vg_row = 2 * ID;
    std::vector<float> vg = fvec((size_t)rows * vg_row, 1.f), ape = fvec((size_t)kp * ID, 0.5f), pn = fvec(ID, 1.f), f = freqs(1e7f, R), prm;
    const int ape_off = 0, nw_off = kp * ID, f_off = nw_off + ID;
    prm.insert(prm.end(), ape.begin(), ape.end()); prm.insert(prm.end(), pn.begin(), pn.end()); prm.insert(prm.end(), f.begin(), f.end());
    std::vector<int> rp((size_t)rows * 4, 0);
    for (int t = 0; t < rows; t++) { rp[(size_t)t * 4] = t; rp[(size_t)t * 4 + 1] = t + 3; rp[(size_t)t * 4 + 2] = t + 7; }
    std::vector<int> st = step(0, 1, p0, np, nullptr, nullptr);
    CcBuf *bv = upf(vg), *bp = upf(prm), *bs = upi(st), *br = upi(rp), *bk = T->buf((size_t)(p0 + np) * ID * 4, CC_DEV);
    CcHy4Pool p = {np + 2, ID, kp, R, vg_row, ape_off, nw_off, f_off, SEC[1], SEC[2], 1e-5f};
    int ok = T->begin() && T->zero(bk, 0, (size_t)(p0 + np) * ID) && T->hy4_pool(bv, bp, bs, br, bk, &p) && T->submit(1);
    std::vector<float> k = down(bk, (size_t)(p0 + np) * ID), want(ID);
    double worst = 0; int untouched = 1;
    for (int g = 0; g < p0; g++) for (int d = 0; d < ID; d++) untouched &= k[(size_t)g * ID + d] == 0.f;
    for (int g = p0; g < p0 + np; g++) {
        for (int d = 0; d < ID; d++) {
            float lg[16], lmax = -1e30f;
            for (int j = 0; j < kp; j++) { lg[j] = vg[(size_t)(g * kp + j) * vg_row + ID + d] + ape[j * ID + d]; if (lg[j] > lmax) lmax = lg[j]; }
            float den = 0;
            for (int j = 0; j < kp; j++) { lg[j] = expf(lg[j] - lmax); den += lg[j]; }
            float acc = 0;
            for (int j = 0; j < kp; j++) acc += (lg[j] / den) * vg[(size_t)(g * kp + j) * vg_row + d];
            want[d] = acc;
        }
        rms(want.data(), want.data(), pn.data(), ID, 1e-5f);
        const int p3[3] = {g * kp, g * kp + 3, g * kp + 7};
        rope3(want.data() + ID - R, R, p3, 1e7f, SEC);
        worst = fmax(worst, rel_to_max(k.data() + (size_t)g * ID, want.data(), ID));
    }
    char what[160];
    snprintf(what, sizeof what, "pool ID=%d kpool %d groups %d..%d: rel %.2e%s", ID, kp, p0, p0 + np - 1, worst, untouched ? "" : ", an earlier group CHANGED");
    ck(ok && worst < 2e-5 && untouched, what);
    T->free(bv); T->free(bp); T->free(bs); T->free(br); T->free(bk);
}

/* ---- sel ---- */
/* hy4_flash.c's choice on given scores: the keep best groups (the earlier on a tie) in group order, then the tail */
static std::vector<int> ref_pick(const float *sc, int pos, int kp, int keep, int tail) {
    std::vector<int> L;
    const int cg = pos / kp, nh = cg;
    if (nh <= keep) { for (int t = 0; t <= pos; t++) L.push_back(t); return L; }
    std::vector<float> v(sc, sc + nh);
    std::nth_element(v.begin(), v.begin() + (keep - 1), v.end(), std::greater<float>());
    const float thr = v[keep - 1];
    int above = 0;
    for (int g = 0; g < nh; g++) above += sc[g] > thr;
    int ties = keep - above;
    for (int g = 0; g < nh; g++) if (sc[g] > thr || (sc[g] == thr && ties-- > 0)) for (int k = 0; k < kp; k++) L.push_back(g * kp + k);
    if (tail) for (int t = cg * kp; t <= pos; t++) L.push_back(t);
    return L;
}
static void test_sel(int S, int IH, int ID, int kp, int keep, int tail, int pos0, int dup) {
    const int gmax = (pos0 + S) / kp + 1, lcap = (keep + 1) * kp + 4;
    std::vector<float> q = fvec((size_t)S * IH * ID, 1.f), w = fvec((size_t)S * IH, 1.f), pk = fvec((size_t)gmax * ID, 1.f);
    if (dup) for (int g = 1; g < gmax; g += 3) memcpy(pk.data() + (size_t)g * ID, pk.data(), (size_t)ID * 4);   /* equal scores: the ties */
    std::vector<int> st = step(pos0, S, 0, 0, nullptr, nullptr);
    CcBuf *bq = upf(q), *bw = upf(w), *bk = upf(pk), *bs = upi(st), *bsc = T->buf((size_t)S * gmax * 4, CC_DEV), *bl = T->buf((size_t)S * (lcap + 1) * 4, CC_DEV);
    const float ws = 1.0f / sqrtf((float)(ID * IH));
    CcHy4Sel p = {S, IH, ID, kp, keep, tail, 0, 0, IH * ID, 0, IH, gmax, gmax, lcap + 1, ws};
    int ok = T->begin() && T->zero(bsc, 0, (size_t)S * gmax) && T->hy4_sel(bq, bw, bk, bs, bsc, bl, &p) && T->submit(1);
    std::vector<float> sc = down(bsc, (size_t)S * gmax);
    std::vector<int> L = downi(bl, (size_t)S * (lcap + 1));
    double worst = 0; int same = 1, rows_whole = 0;
    for (int s = 0; s < S && ok; s++) {
        const int pos = pos0 + s, nh = pos / kp;
        if (nh > keep) {
            std::vector<float> want(nh);
            for (int g = 0; g < nh; g++) {
                float tot = 0;
                for (int h = 0; h < IH; h++) {
                    float dt = 0;
                    for (int d = 0; d < ID; d++) dt += q[((size_t)s * IH + h) * ID + d] * pk[(size_t)g * ID + d];
                    if (dt > 0) tot += dt * (w[(size_t)s * IH + h] * ws);
                }
                want[g] = tot;
            }
            worst = fmax(worst, rel_to_max(sc.data() + (size_t)s * gmax, want.data(), nh));
        } else rows_whole++;
        std::vector<int> r = ref_pick(sc.data() + (size_t)s * gmax, pos, kp, keep, tail);
        const int *got = L.data() + (size_t)s * (lcap + 1);
        same &= got[0] == (int)r.size() && !memcmp(got + 1, r.data(), r.size() * 4);
    }
    char what[200];
    snprintf(what, sizeof what, "sel S=%d IH=%d ID=%d kpool %d keep %d%s from %d%s: scores rel %.2e, lists %s (%d rows whole)", S, IH, ID, kp, keep,
             tail ? " tail" : "", pos0, dup ? " with ties" : "", worst, same ? "the CPU's" : "DIFFERENT", rows_whole);
    ck(ok && worst < 2e-5 && same, what);
    T->free(bq); T->free(bw); T->free(bk); T->free(bs); T->free(bsc); T->free(bl);
}

/* ---- attn ---- */
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float fb(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static void test_attn(int S, int G, int H, int Q, int R, int V, int K, int pos0, int win, int cap, int listed, int slots) {
    const int KR = K + R, lcap = win > 0 ? win : (listed ? 64 : pos0 + S);
    std::vector<float> q = fvec((size_t)S * H * (Q + R), 1.f), kv = fvec((size_t)slots * KR, 1.f), sinks = fvec(H, 2.f);
    std::vector<uint16_t> w((size_t)H * (Q + V) * K);
    for (auto &x : w) x = bf(frnd() * 0.1f);
    std::vector<int> st = step(pos0, S, 0, 0, nullptr, nullptr), L((size_t)S * (lcap + 1), 0);
    std::vector<std::vector<int>> rows(S);
    for (int s = 0; s < S; s++) {
        const int pos = pos0 + s;
        if (win > 0) { for (int t = std::max(0, pos - win + 1); t <= pos; t++) rows[s].push_back(t); }
        else if (!listed) { for (int t = 0; t <= pos; t++) rows[s].push_back(t); }
        else {   /* a sorted pick of the positions, the row's own last */
            for (int t = 0; t < pos && (int)rows[s].size() < lcap - 1; t++) if (rnd() % 3 == 0) rows[s].push_back(t);
            rows[s].push_back(pos);
            L[(size_t)s * (lcap + 1)] = (int)rows[s].size();
            for (size_t i = 0; i < rows[s].size(); i++) L[(size_t)s * (lcap + 1) + 1 + i] = rows[s][i];
        }
    }
    CcBuf *bq = upf(q), *bkv = upf(kv), *bsk = upf(sinks), *bw = upb(w.data(), w.size() * 2), *bs = upi(st), *bl = upi(L);
    CcHy4Attn p = {S, G, H, Q, R, V, K, win > 0 ? win : (listed ? 0 : -1), cap, lcap, lcap + 1, 0, H * (Q + R), 0, H * V, 1.0f / sqrtf((float)(Q + R))};
    CcBuf *scr = T->buf(cc_hy4_attn_floats(&p) * 4, CC_DEV), *bo = T->buf((size_t)S * H * V * 4, CC_DEV);
    int ok = scr && bo && T->begin() && T->hy4_attn(bq, T->dev_addr(bw), T->dev_addr(bkv), T->dev_addr(bsk), bs, bl, scr, bo, &p) && T->submit(1);
    std::vector<float> o = down(bo, (size_t)S * H * V), want((size_t)H * V);
    double worst = 0;
    for (int s = 0; s < S && ok; s++) {
        const int n = (int)rows[s].size();
        for (int h = 0; h < H; h++) {
            const float *qh = q.data() + ((size_t)s * H + h) * (Q + R);
            std::vector<float> qa(K), sc(n), lat(K, 0.f);
            for (int k = 0; k < K; k++) { float a = 0; for (int d = 0; d < Q; d++) a += fb(w[((size_t)h * (Q + V) + d) * K + k]) * qh[d]; qa[k] = a; }
            float lmax = sinks[h];
            for (int i = 0; i < n; i++) {
                const int t = rows[s][i], sl = cap ? t % cap : t;
                const float *kc = kv.data() + (size_t)sl * KR;
                float dot = 0;
                for (int k = 0; k < K; k++) dot += qa[k] * kc[k];
                for (int r = 0; r < R; r++) dot += qh[Q + r] * kc[K + r];
                sc[i] = dot * p.scale;
                lmax = fmaxf(lmax, sc[i]);
            }
            double den = exp((double)(sinks[h] - lmax));
            for (int i = 0; i < n; i++) { sc[i] = expf(sc[i] - lmax); den += sc[i]; }
            for (int i = 0; i < n; i++) {
                const int t = rows[s][i], sl = cap ? t % cap : t;
                const float pr = (float)(sc[i] / den);
                for (int k = 0; k < K; k++) lat[k] += pr * kv[(size_t)sl * KR + k];
            }
            for (int v = 0; v < V; v++) { float a = 0; for (int k = 0; k < K; k++) a += fb(w[((size_t)h * (Q + V) + Q + v) * K + k]) * lat[k]; want[(size_t)h * V + v] = a; }
        }
        worst = fmax(worst, rel_to_max(o.data() + (size_t)s * H * V, want.data(), (size_t)H * V));
    }
    char what[200];
    snprintf(what, sizeof what, "attn S=%d (groups of %d) H=%d K=%d R=%d V=%d from %d, %s: rel %.2e", S, G, H, K, R, V, pos0,
             win > 0 ? "a window on a ring" : listed ? "a list" : "every position", worst);
    ck(ok && worst < 2e-5, what);
    T->free(bq); T->free(bkv); T->free(bsk); T->free(bw); T->free(bs); T->free(bl); T->free(scr); T->free(bo);
}


/* ---- bf16 matrices (fmt 9) through the chain's matmul ---- */
static void test_bf16(int S, int I, int O) {
    std::vector<uint16_t> w((size_t)O * I);
    for (auto &v : w) v = bf(frnd() * 0.05f);
    std::vector<float> x = fvec((size_t)S * I, 1.f);
    ColiCudaTensor *t = nullptr;
    int ok = coli_cuda_tensor_upload(&t, w.data(), nullptr, 9, I, O, 0);
    CcBuf *bx = upf(x), *by = T->buf((size_t)S * O * 4, CC_DEV), *b1 = T->buf((size_t)O * 4, CC_DEV);
    ok = ok && by && b1 && T->begin() && T->matmul(t, bx, 0, by, 0, S) && T->matmul(t, bx, (size_t)(S - 1) * I, b1, 0, 1) && T->submit(1);
    std::vector<float> y = down(by, (size_t)S * O), y1 = down(b1, (size_t)O), want((size_t)O);
    double worst = 0;
    for (int s = 0; s < S && ok; s++) {
        for (int o = 0; o < O; o++) {
            double a = 0;
            for (int i = 0; i < I; i++) a += (double)fb(w[(size_t)o * I + i]) * x[(size_t)s * I + i];
            want[o] = (float)a;
        }
        worst = fmax(worst, rel_to_max(y.data() + (size_t)s * O, want.data(), O));
    }
    /* TF32 rounds x to 10 mantissa bits for a prompt chunk's rows: 1e-3 there, the GEMV's float sums 2e-5 */
    const double tol = S > 8 ? 1e-3 : 2e-5;
    const int same = S > 8 || !memcmp(y.data() + (size_t)(S - 1) * O, y1.data(), (size_t)O * 4);
    char what[160];
    snprintf(what, sizeof what, "bf16 S=%d I=%d O=%d: rel %.2e%s", S, I, O, worst, S > 8 ? "" : same ? ", the last row's bits alone" : ", the last row's bits DIFFER alone");
    ck(ok && worst < tol && same, what);
    if (t) coli_cuda_tensor_free(t);
    T->free(bx); T->free(by); T->free(b1);
}

int main(void) {
    int dev = 0;
    T = coli_cuda_chain_ops();
    if (!coli_cuda_init(&dev, 1) || !T || !T->init(0) || !T->ready()) { printf("cuda-hy4c-check: no CUDA chain on this machine\n"); return 1; }
    if (T->size < offsetof(ColiCudaChainOps, hy4_attn) + sizeof T->hy4_attn || !T->hy4_attn || !T->dev_addr) {
        printf("cuda-hy4c-check: the module has no Hy4-Flash ops\n"); return 1;
    }
    printf("hc (apply_hc_pre, apply_hc_head)\n");
    test_hc(1, 4, 3072, 0, 1);
    test_hc(3, 4, 3072, 0, 0);
    test_hc(2, 4, 3072, 1, 1);
    test_hc(5, 2, 640, 0, 1);
    printf("engram (apply_engram's gate)\n");
    test_engram(3, 4, 3072);
    test_engram(2, 4, 640);
    printf("rope (rope_3d)\n");
    test_rope(3, 32, 256, 192, 64, 7, 0);
    test_rope(2, 16, 128, 64, 64, 100000, 0);
    test_rope(4, 8, 256, 192, 64, 40, 1);
    printf("kv (the latent row's norm and RoPE into its slot)\n");
    test_kv(1, 512, 64, 0, 0, 8);
    test_kv(5, 512, 64, 1021, 1024, 1024);
    test_kv(3, 512, 64, 3000, 0, 3008);
    printf("put\n");
    test_put(3, 128, 5, 0);
    test_put(4, 4, 30, 32);
    printf("pool (run_compressed_indexer's groups)\n");
    test_pool(128, 4, 64, 0, 3);
    test_pool(128, 4, 64, 17, 1);
    test_pool(128, 4, 64, 5, 9);
    printf("sel (the scores and the choice)\n");
    test_sel(1, 16, 128, 4, 511, 1, 100, 0);    /* the context fits whole */
    test_sel(3, 16, 128, 4, 5, 1, 61, 0);
    test_sel(4, 16, 128, 4, 7, 1, 99, 1);
    test_sel(2, 16, 128, 4, 9, 0, 302, 1);
    test_sel(2, 16, 128, 4, 511, 1, 8191, 0);
    printf("attn (the absorbed MLA with the sinks)\n");
    test_attn(1, 1, 8, 192, 64, 256, 512, 9, 0, 0, 1, 64);
    test_attn(5, 2, 8, 192, 64, 256, 512, 40, 0, 0, 1, 64);
    test_attn(3, 2, 8, 192, 64, 256, 512, 1030, 512, 1024, 0, 1024);
    test_attn(4, 4, 8, 192, 64, 256, 512, 20, 0, 0, 0, 32);
    test_attn(1, 1, 64, 192, 64, 256, 512, 300, 0, 0, 1, 512);
    printf("bf16 (the chain's matmul on fmt 9)\n");
    test_bf16(1, 3072, 1024);
    test_bf16(3, 16384, 3072);
    test_bf16(8, 1024, 520);
    test_bf16(64, 3072, 1024);
    test_bf16(300, 1024, 576);
    printf(fails ? "cuda-hy4c-check: %d FAILED\n" : "cuda-hy4c-check: all passed\n", fails);
    return fails ? 1 : 0;
}
