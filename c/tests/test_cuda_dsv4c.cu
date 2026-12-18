/* DeepSeek V4.1's layer ops on the CUDA chain (cuda_dsv4c.cuh) against the CPU's references,
 * the cases and bounds tests/test_vk_chain.c holds the Vulkan shaders to:
 *   mhc      the split (hyper_connections.h's coli_hc_split_sinkhorn on the same mixes), the
 *            collapse, the write back (coli_hc_post), the mean, the clamped SwiGLU;
 *   attn     sparse_attn.h's coli_sparse_attend_scalar (flags 0) and DeepSeek V4's bf16 form
 *            (flags 1), a decode row and a prompt chunk's rows (the three passes, and their
 *            bits against the one-block kernel's, COLI_CUDA_DSV4_PA=0);
 *   rope     interleaved pairs, inverse and bf16;
 *   compress the rolling group over three calls, overlap and ape;
 *   index    the scores, the candidate blocks and the top-k list slot for slot (exact inputs);
 *   engram   the gate in place on the streams;
 *   round    DeepSeek V4's roundings (bf16, E4M3 and E2M1 per block, the Hadamard transform) and
 *   swiglu   its shared expert's SwiGLU, bit for bit against the engine's C (coli_bf16_round,
 *            coli_fp8_activation_qdq_ref, coli_fp4_activation_qdq_ref, coli_hadamard_bf16_ref and
 *            coli_v4_swiglu's scalar arithmetic, written out below).
 * make CUDA=1 cuda-dsv4c-check (the references in tests/cuda_dsv4c_ref.c) */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "../backend_cuda.h"
#include "../cuda_chain.h"
#ifdef _WIN32
/* MSVC has no POSIX setenv/unsetenv */
static int setenv(const char *name, const char *value, int overwrite) {
    (void)overwrite; return _putenv_s(name, value);
}
static int unsetenv(const char *name) { return _putenv_s(name, ""); }
#endif
extern "C" {   /* tests/cuda_dsv4c_ref.c */
int dsv4c_ref_split(float *pre, float *post, float *comb, const float *mixes, const float *scale, const float *base, int hc, int iters, float eps);
int dsv4c_ref_post(float *out, const float *branch, const float *residual, const float *post, const float *comb, int hc, int D);
void dsv4c_ref_attend(float *out, const float *q, const float *kv, const int *idx, int count, int hd, float sink, float scale, float *score);
}

static const ColiCudaChainOps *T;
static int fails;
static void ck(int ok, const char *what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) fails++; }
static unsigned g_rng = 12345;
static unsigned rnd() { g_rng = g_rng * 1103515245u + 12345u; return (g_rng >> 8) & 0xffffff; }
static float frnd() { return ((int)(rnd() % 2001) - 1000) / 1000.0f; }
static std::vector<float> fvec(size_t n, float scale) { std::vector<float> v(n); for (auto &x : v) x = frnd() * scale; return v; }
static CcBuf *up(const void *v, size_t bytes) {
    CcBuf *b = T->buf(bytes ? bytes : 4, CC_DEV);
    if (!b || !T->begin() || !T->write(b, 0, v, bytes) || !T->submit(1)) { printf("  FAIL upload\n"); fails++; }
    return b;
}
static CcBuf *upf(const std::vector<float> &v) { return up(v.data(), v.size() * 4); }
template <class X> static std::vector<X> down(CcBuf *b, size_t n) {
    std::vector<X> v(n);
    if (!T->read(b, 0, v.data(), n * sizeof(X))) { printf("  FAIL read back\n"); fails++; }
    return v;
}
static double relerr(const float *a, const float *b, size_t n, double floor_) {
    double w = 0;
    for (size_t i = 0; i < n; i++) {
        if (std::isinf(a[i]) || std::isinf(b[i])) { if (a[i] != b[i]) return 1e9; continue; }
        double d = fabs((double)a[i] - b[i]) / (fabs((double)b[i]) > floor_ ? fabs((double)b[i]) : floor_);
        if (!(d <= w)) w = d;
    }
    return w;
}
static float bf16r(float f) {
    unsigned u; memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u; memcpy(&f, &u, 4); return f;
}
static float sigm(float v) { if (v >= 0) { float d = expf(-v); return 1.f / (1.f + d); } float g = expf(v); return g / (1.f + g); }

static void test_mhc(int H, int D, int iters) {
    const int S = 3, HD = H * D, nm = (2 + H) * H, hrow = 2 * H + H * H;
    const float eps = 1e-5f, hce = 1e-6f, lim = 1.5f;
    std::vector<float> x = fvec((size_t)S * HD, 1.f), mix = fvec((size_t)S * nm, 2.f), br = fvec((size_t)S * D, 1.f);
    std::vector<float> prm(3 + nm);
    for (int i = 0; i < 3; i++) prm[i] = 0.5f + (rnd() % 100) / 100.f;
    for (int i = 0; i < nm; i++) prm[3 + i] = frnd() * 0.5f;
    std::vector<float> rp((size_t)S * hrow), rcol((size_t)S * D), rout((size_t)S * HD), rmean((size_t)S * D), ms(nm);
    for (int s = 0; s < S; s++) {
        float a = 0; for (int i = 0; i < HD; i++) a += x[s * HD + i] * x[s * HD + i];
        const float r = 1.f / sqrtf(a / HD + eps);
        for (int i = 0; i < nm; i++) ms[i] = mix[s * nm + i] * r;
        dsv4c_ref_split(&rp[s * hrow], &rp[s * hrow + H], &rp[s * hrow + 2 * H], ms.data(), prm.data(), prm.data() + 3, H, iters, hce);
        for (int d = 0; d < D; d++) {
            float c = 0, m = 0;
            for (int i = 0; i < H; i++) { c += rp[s * hrow + i] * x[s * HD + i * D + d]; m += x[s * HD + i * D + d]; }
            rcol[s * D + d] = c; rmean[s * D + d] = m / H;
        }
        dsv4c_ref_post(&rout[s * HD], &br[s * D], &x[s * HD], &rp[s * hrow + H], &rp[s * hrow + 2 * H], H, D);
    }
    CcBuf *xb = upf(x), *mb = upf(mix), *bb = upf(br), *pb = upf(prm);
    CcBuf *hb = T->buf((size_t)S * hrow * 4, CC_DEV), *cb = T->buf((size_t)S * D * 4, CC_DEV), *ob = T->buf((size_t)S * HD * 4, CC_DEV),
          *eb = T->buf((size_t)S * D * 4, CC_DEV);
    CcMhc sp = {S, H, D, iters, 0, HD, 0, nm, 0, hrow, 0, D, 0, 0, eps, hce, 0.f};
    CcMhc po = {S, H, D, iters, 0, HD, 0, D, 0, hrow, 0, HD, 0, 0, eps, hce, 0.f};
    int ok = T->begin() && T->mhc(CC_MHC_SPLIT, xb, mb, hb, pb, NULL, &sp) && T->mhc(CC_MHC_COLLAPSE, xb, NULL, hb, NULL, cb, &sp) &&
             T->mhc(CC_MHC_POST, xb, bb, hb, NULL, ob, &po) && T->mhc(CC_MHC_MEAN, xb, NULL, NULL, NULL, eb, &sp) && T->submit(1);
    auto hp = down<float>(hb, (size_t)S * hrow), col = down<float>(cb, (size_t)S * D), out = down<float>(ob, (size_t)S * HD), mean = down<float>(eb, (size_t)S * D);
    double es = 0;
    for (size_t i = 0; i < hp.size(); i++) { double d = fabs(hp[i] - rp[i]); if (d > es) es = d; }
    const double ec = relerr(col.data(), rcol.data(), col.size(), 1e-3), eo = relerr(out.data(), rout.data(), out.size(), 1e-3),
                 em = relerr(mean.data(), rmean.data(), mean.size(), 1e-3);
    char m[200]; snprintf(m, sizeof m, "mhc H %d D %d iters %d: split %.2e collapse %.2e write back %.2e mean %.2e", H, D, iters, es, ec, eo, em);
    ck(ok && es < 5e-7 && ec < 2e-4 && eo < 2e-4 && em < 1e-6, m);   /* fma sums: float rounding, not the CPU's order */
    const int n = 333;
    std::vector<float> ga = fvec(n, 3.f), ua = fvec(n, 3.f), rr(n);
    for (int i = 0; i < n; i++) { float gg = ga[i] > lim ? lim : ga[i], uu = ua[i] < -lim ? -lim : (ua[i] > lim ? lim : ua[i]); rr[i] = gg / (1.f + expf(-gg)) * uu; }
    CcBuf *gb = upf(ga), *ub = upf(ua), *yb = T->buf((size_t)n * 4, CC_DEV);
    CcMhc sw = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, n, 0.f, 0.f, lim};
    ok = T->begin() && T->mhc(CC_SWIGLU_CLAMP, gb, ub, NULL, NULL, yb, &sw) && T->submit(1);
    auto y = down<float>(yb, n);
    snprintf(m, sizeof m, "clamped swiglu: rel err %.2e", relerr(y.data(), rr.data(), n, 1e-3));
    ck(ok && relerr(y.data(), rr.data(), n, 1e-3) < 1e-6, m);
    for (CcBuf *b : {xb, mb, bb, pb, hb, cb, ob, eb, gb, ub, yb}) T->free(b);
}

/* al: the offsets and q's row a multiple of 4 floats (the engine's), for a decode step's split kernels at hd 512 */
static void test_attn(int S, int H, int hd, int nwin, int ncmp, int cnt, int flags, int al = 0) {
    const int qrow = H * hd + (al ? 4 : 3), lrow = cnt + 2, orow = H * hd + 3, wo = al ? 4 : 5, co = al ? 8 : 7, qo = al ? 4 : 1;
    std::vector<float> q = fvec((size_t)S * qrow, 1.f), win = fvec((size_t)nwin * hd + 5, 1.f), cmp = fvec((size_t)ncmp * hd + 7, 1.f),
                       sink = fvec((size_t)H + 2, 2.f), ref((size_t)S * orow, 0.f), sc(cnt), kvall((size_t)(nwin + ncmp) * hd);
    std::vector<int> list((size_t)S * lrow);
    memcpy(kvall.data(), win.data() + wo, (size_t)nwin * hd * 4); memcpy(kvall.data() + (size_t)nwin * hd, cmp.data() + co, (size_t)ncmp * hd * 4);
    for (int s = 0; s < S; s++)
        for (int j = 0; j < lrow; j++) {
            int r = (int)(rnd() % 5);
            list[s * lrow + j] = s == S - 1 && S > 1 ? -1 : r == 0 ? -1 : r < 3 ? (int)(rnd() % (unsigned)nwin) : nwin + (int)(rnd() % (unsigned)ncmp);
        }
    for (int s = 0; s < S; s++)
        for (int h = 0; h < H; h++) {
            const float *qq = &q[(size_t)s * qrow + qo + h * hd];
            float *o = &ref[(size_t)s * orow + 2 + h * hd];
            const int *idx = &list[s * lrow + 1];
            if (!(flags & 1)) { dsv4c_ref_attend(o, qq, kvall.data(), idx, cnt, hd, sink[1 + h], 1.f / sqrtf((float)hd), sc.data()); continue; }
            float best = -1e30f;
            for (int j = 0; j < cnt; j++) {
                if (idx[j] < 0) { sc[j] = -INFINITY; continue; }
                float d = 0; for (int i = 0; i < hd; i++) d += qq[i] * kvall[(size_t)idx[j] * hd + i];
                sc[j] = d * (1.f / sqrtf((float)hd)); if (sc[j] > best) best = sc[j];
            }
            float den = expf(sink[1 + h] - best);
            for (int i = 0; i < hd; i++) o[i] = 0;
            for (int j = 0; j < cnt; j++) {
                if (idx[j] < 0) continue;
                float w = expf(sc[j] - best); den += w; w = bf16r(w);
                for (int i = 0; i < hd; i++) o[i] += w * kvall[(size_t)idx[j] * hd + i];
            }
            for (int i = 0; i < hd; i++) o[i] = bf16r(o[i] / den);
        }
    CcBuf *qb = upf(q), *wb = upf(win), *cb = upf(cmp), *sb = upf(sink), *lb = up(list.data(), list.size() * 4);
    CcBuf *ob = T->buf((size_t)S * orow * 4, CC_DEV), *o0 = T->buf((size_t)S * orow * 4, CC_DEV);
    CcDsAttn p = {S, H, hd, cnt, 1, lrow, nwin, wo, co, qo, qrow, 2, orow, 1, flags, 1.f / sqrtf((float)hd)};
    int ok = T->begin() && T->ds_attn(qb, wb, cb, lb, sb, ob, &p) && T->submit(1);
    auto got = down<float>(ob, (size_t)S * orow);
    double e = 0;
    for (int s = 0; s < S; s++) {   /* flags 1: a value of bf16 is an ulp of 2^-8 apart; measured above a floor of 1e-2 */
        double r = relerr(&got[(size_t)s * orow + 2], &ref[(size_t)s * orow + 2], (size_t)H * hd, (flags & 1) ? 1e-2 : 1e-3); if (r > e) e = r;
    }
    char m[200]; snprintf(m, sizeof m, "attn S %d H %d hd %d cnt %d flags %d: rel err %.2e", S, H, hd, cnt, flags, e);
    ck(ok && e < ((flags & 1) ? 8e-3 : 2e-4), m);
    if (al) printf("  %s\n", m);
    if (al && S < 8 && hd == 512 && !(flags & 1)) {   /* the split kernels against the three ones, to a few 1e-7 */
        setenv("COLI_CUDA_DSV4_PS", "0", 1);
        ok = T->begin() && T->ds_attn(qb, wb, cb, lb, sb, o0, &p) && T->submit(1);
        unsetenv("COLI_CUDA_DSV4_PS");
        auto g0 = down<float>(o0, (size_t)S * orow);
        double d = 0;
        for (int s = 0; s < S; s++) { double r = relerr(&got[(size_t)s * orow + 2], &g0[(size_t)s * orow + 2], (size_t)H * hd, 1e-3); if (r > d) d = r; }
        int z = 1;   /* a row the list leaves empty: exactly 0 */
        if (S > 1) for (int i = 0; i < H * hd; i++) z &= got[(size_t)(S - 1) * orow + 2 + i] == 0.f;
        snprintf(m, sizeof m, "attn S %d H %d hd %d cnt %d: the split kernels against the three ones, rel %.2e%s", S, H, hd, cnt, d, z ? "" : ", an empty row not 0");
        printf("  %s\n", m);
        ck(ok && d < 2e-4 && z, m);
    }
    if (S < 8 && hd % 64 == 0) {   /* a decode step's kernels (16 heads by 16 rows) against the one-block kernel and the tiled ones */
        if (al) {   /* the bits below are the three kernels' */
            setenv("COLI_CUDA_DSV4_PS", "0", 1);
            ok = T->begin() && T->ds_attn(qb, wb, cb, lb, sb, ob, &p) && T->submit(1);
            got = down<float>(ob, (size_t)S * orow);
        }
        for (const char *v : {"0", "2"}) {
            setenv("COLI_CUDA_DSV4_PA_SMALL", v, 1);
            ok = T->begin() && T->ds_attn(qb, wb, cb, lb, sb, o0, &p) && T->submit(1);
            unsetenv("COLI_CUDA_DSV4_PA_SMALL");
            auto g0 = down<float>(o0, (size_t)S * orow);
            int same = 1;
            for (int s = 0; s < S; s++) same &= !memcmp(&got[(size_t)s * orow + 2], &g0[(size_t)s * orow + 2], (size_t)H * hd * 4);
            snprintf(m, sizeof m, "attn S %d H %d hd %d cnt %d flags %d: a decode step's kernels give the %s kernel's bits", S, H, hd, cnt, flags,
                     *v == '0' ? "one-block" : "tiled");
            ck(ok && same, m);
        }
        unsetenv("COLI_CUDA_DSV4_PS");
    }
    if (S >= 8 && hd % 64 == 0) {   /* the prompt passes against the one-block kernel, bit for bit */
        setenv("COLI_CUDA_DSV4_PA", "0", 1);
        ok = T->begin() && T->ds_attn(qb, wb, cb, lb, sb, o0, &p) && T->submit(1);
        unsetenv("COLI_CUDA_DSV4_PA");
        auto g0 = down<float>(o0, (size_t)S * orow);
        int same = 1;
        for (int s = 0; s < S; s++) same &= !memcmp(&got[(size_t)s * orow + 2], &g0[(size_t)s * orow + 2], (size_t)H * hd * 4);
        snprintf(m, sizeof m, "attn S %d H %d hd %d cnt %d flags %d: the prompt passes give the one-block kernel's bits", S, H, hd, cnt, flags);
        ck(ok && same, m);
    }
    for (CcBuf *b : {qb, wb, cb, sb, lb, ob, o0}) T->free(b);
}

static void test_rope(int flags) {
    const int rows = 3, per = 4, seg = 40, rd = 16, xrow = per * seg + 2, csrow = rd + 1;
    std::vector<float> x = fvec((size_t)rows * xrow + 3, 1.f), cs((size_t)rows * csrow + 2);
    for (int r = 0; r < rows; r++) for (int i = 0; i < rd / 2; i++) {
        float a = (r * 7 + 3) * powf(10000.f, -2.f * i / rd);
        cs[2 + r * csrow + 2 * i] = cosf(a); cs[2 + r * csrow + 2 * i + 1] = sinf(a);
    }
    for (int inv = 0; inv < 2; inv++) {
        std::vector<float> ref = x;
        for (int r = 0; r < rows; r++) for (int j = 0; j < per; j++) {
            float *v = &ref[3 + r * xrow + j * seg + (seg - rd)];
            for (int i = 0; i < rd / 2; i++) {
                float c = cs[2 + r * csrow + 2 * i], sn = cs[2 + r * csrow + 2 * i + 1];
                if (inv) sn = -sn;
                float a = v[2 * i], b = v[2 * i + 1];
                v[2 * i] = a * c - b * sn; v[2 * i + 1] = a * sn + b * c;
                if (flags & 1) { v[2 * i] = bf16r(v[2 * i]); v[2 * i + 1] = bf16r(v[2 * i + 1]); }
            }
        }
        CcBuf *xb = upf(x), *cb = upf(cs);
        CcDsRope p = {rows * per, per, rd, 3 + seg - rd, xrow, seg, 2, csrow, inv, flags};
        int ok = T->begin() && T->ds_rope(xb, cb, &p) && T->submit(1);
        auto got = down<float>(xb, x.size());
        double e = relerr(got.data(), ref.data(), x.size(), 1e-3);
        char m[160]; snprintf(m, sizeof m, "rope inverse %d flags %d: rel err %.2e", inv, flags, e);
        ck(ok && e < ((flags & 1) ? 8e-3 : 1e-6), m);
        T->free(xb); T->free(cb);
    }
}

static void test_compress(int ratio, int overlap, int ape, int Tn) {
    const int D = 24, P = overlap ? 2 * D : D, rows = overlap ? 2 * ratio : ratio, pb0 = 3;
    std::vector<float> kv = fvec((size_t)Tn * P, 1.f), sc = fvec((size_t)Tn * P, 2.f), ap = fvec((size_t)ratio * P + 4, 1.f);
    std::vector<float> rk((size_t)rows * P, 0.f), rs((size_t)rows * P, -INFINITY);
    const int G = (pb0 + Tn) / ratio + 1;
    std::vector<float> ref((size_t)G * D, 0.f);
    for (int t = 0; t < Tn; t++) {
        int pos = pb0 + t, slot = pos % ratio, sr = overlap ? ratio + slot : slot;
        for (int c = 0; c < P; c++) { rk[sr * P + c] = kv[t * P + c]; rs[sr * P + c] = sc[t * P + c] + (ape ? ap[4 + slot * P + c] : 0.f); }
        if ((pos + 1) % ratio) continue;
        for (int d = 0; d < D; d++) {
            float best = -INFINITY;
            for (int k = 0; k < rows; k++) { int col = overlap && k >= ratio ? D + d : d; if (rs[k * P + col] > best) best = rs[k * P + col]; }
            float tot = 0, mix = 0;
            for (int k = 0; k < rows; k++) { int col = overlap && k >= ratio ? D + d : d; float w = expf(rs[k * P + col] - best); tot += w; mix += w * rk[k * P + col]; }
            ref[(size_t)(pos / ratio) * D + d] = mix / tot;
        }
        if (overlap) { memcpy(rk.data(), rk.data() + (size_t)ratio * P, (size_t)ratio * P * 4); memcpy(rs.data(), rs.data() + (size_t)ratio * P, (size_t)ratio * P * 4); }
    }
    std::vector<float> init((size_t)2 * rows * P + 5);
    for (size_t i = 0; i < init.size(); i++) init[i] = (int)i >= 5 + rows * P ? -INFINITY : 0.f;
    CcBuf *kb = upf(kv), *sb = upf(sc), *ab = upf(ap), *ring = upf(init), *ob = T->buf((size_t)G * D * 4, CC_DEV);
    int cuts[4] = {0, 5, 6, Tn}, ok = 1;
    for (int k = 0; k < 3; k++) {
        CcDsComp p = {cuts[k + 1] - cuts[k], pb0 + cuts[k], ratio, P, D, overlap, cuts[k] * P, P, cuts[k] * P, P, ape ? 4 : -1, 0, D, 5};
        ok &= T->begin() && T->ds_compress(kb, sb, ring, ab, ob, &p) && T->submit(1);
    }
    auto got = down<float>(ob, (size_t)G * D);
    const int g0 = (pb0 + 1 + ratio - 1) / ratio;
    double e = relerr(&got[(size_t)g0 * D], &ref[(size_t)g0 * D], (size_t)(G - 1 - g0) * D, 1e-3);
    char m[160]; snprintf(m, sizeof m, "compress ratio %d overlap %d ape %d: rel err %.2e", ratio, overlap, ape, e);
    ck(ok && e < 1e-5, m);
    for (CcBuf *b : {kb, sb, ab, ring, ob}) T->free(b);
}

static void topk_ref(const float *score, int width, int topk, int base, int order, int *row) {
    int taken = 0;
    for (int k = 0; k < topk; k++) row[k] = -1;
    for (int k = 0; k < topk; k++) {
        int best = -1;
        for (int j = 0; j < width; j++) {
            if (score[j] == -INFINITY) continue;
            int already = 0; for (int u = 0; u < taken; u++) if (row[u] == j) { already = 1; break; }
            if (already) continue;
            if (best < 0 || score[j] > score[best]) best = j;
        }
        if (best < 0) break;
        row[taken++] = best;
    }
    if (order == 0) for (int a = 0; a < taken; a++) for (int b = a + 1; b < taken; b++) if (row[b] < row[a]) { int t = row[a]; row[a] = row[b]; row[b] = t; }
    for (int k = 0; k < taken; k++) row[k] += base;
}
static void cand_ref(const float *score, int width, int lens, int block, int topb, int *keep) {
    int blocks = (width + block - 1) / block;
    std::vector<float> best(blocks + 1);
    for (int b = 0; b < blocks; b++) { float top = -INFINITY; for (int i = b * block; i < (b + 1) * block && i < width; i++) if (score[i] > top) top = score[i]; best[b] = top; }
    int last = (lens - 1) / block;
    if (last >= 0 && last < blocks) best[last] = INFINITY;
    int wanted = topb < blocks ? topb : blocks;
    for (int i = 0; i < width; i++) keep[i] = 0;
    for (int pick = 0; pick < wanted; pick++) {
        int chosen = -1;
        for (int b = 0; b < blocks; b++) if (best[b] > -INFINITY && (chosen < 0 || best[b] > best[chosen])) chosen = b;
        if (chosen < 0) break;
        for (int i = chosen * block; i < (chosen + 1) * block && i < width; i++) keep[i] = 1;
        best[chosen] = -INFINITY;
    }
}
static void test_index(int S, int pos_base, int ratio, int IH, int ID, int topk, int block, int topb, int order) {
    int width = (pos_base + S) / ratio;
    if (width < 1) width = 1;
    const int krow = ID + 3, qrow = IH * ID + 1, wrow = IH + 2, scrow = width + 3, lrow = topk + 5, base = 11;
    std::vector<float> q((size_t)S * qrow + 1), k((size_t)width * krow + 3), w((size_t)S * wrow + 2);
    for (auto &v : q) v = ((int)(rnd() % 17) - 8) * 0.25f;
    for (auto &v : k) v = ((int)(rnd() % 17) - 8) * 0.25f;
    for (auto &v : w) v = ((int)(rnd() % 9) - 3) * 0.5f;
    for (int t = 0; t < width; t += 4) for (int i = 0; i < ID; i++) k[3 + t * krow + i] = k[3 + (t / 4) * krow + i];   /* ties */
    const float wscale = 0.25f;
    std::vector<float> ref((size_t)S * scrow), refm((size_t)S * scrow);
    std::vector<int> keep((size_t)S * scrow), lst((size_t)S * lrow), lstm((size_t)S * lrow);
    for (int s = 0; s < S; s++) {
        int lens = (pos_base + s + 1) / ratio;
        for (int j = 0; j < width; j++) {
            if (j >= lens) { ref[s * scrow + j] = -INFINITY; continue; }
            float total = 0;
            for (int h = 0; h < IH; h++) {
                float dot = 0; for (int i = 0; i < ID; i++) dot += q[1 + s * qrow + h * ID + i] * k[3 + j * krow + i];
                if (dot > 0.f) total += dot * (w[2 + s * wrow + h] * wscale);
            }
            ref[s * scrow + j] = total;
        }
        cand_ref(&ref[s * scrow], width, lens, block, topb, &keep[s * scrow]);
        for (int j = 0; j < width; j++) refm[s * scrow + j] = keep[s * scrow + j] ? ref[s * scrow + j] : -INFINITY;
        topk_ref(&ref[s * scrow], width, topk, base, order, &lst[s * lrow + 2]);
        topk_ref(&refm[s * scrow], width, topk, base, order, &lstm[s * lrow + 2]);
    }
    CcBuf *qb = upf(q), *kb = upf(k), *wb = upf(w);
    CcBuf *scb = T->buf((size_t)S * scrow * 4, CC_DEV), *mb = T->buf((size_t)S * scrow * 4, CC_DEV), *lb = T->buf((size_t)S * lrow * 4, CC_DEV),
          *lb2 = T->buf((size_t)S * lrow * 4, CC_DEV), *scb2 = T->buf((size_t)S * scrow * 4, CC_DEV);
    CcDsScore sp = {S, pos_base, ratio, IH, ID, width, 1, qrow, 2, wrow, 3, krow, 0, scrow, wscale, 0, 0};
    const int moff = 3;   /* the mask a byte an entry, at an offset no word aligns */
    CcDsCand cp = {S, pos_base, ratio, width, block, topb, scrow, scrow, moff};
    CcDsTopk tp = {S, width, topk, scrow, 2, lrow, base, order};
    CcDsScore sm = sp; sm.mask_row = scrow; sm.mask_off = moff;
    int ok = T->begin() && T->ds_score(qb, wb, kb, NULL, scb, &sp) && T->ds_cand(scb, mb, &cp) && T->ds_topk(scb, lb, &tp) &&
             T->ds_score(qb, wb, kb, mb, scb2, &sm) && T->ds_topk(scb2, lb2, &tp) && T->submit(1);
    auto gs = down<float>(scb, (size_t)S * scrow);
    auto gm = down<unsigned char>(mb, (size_t)S * scrow + moff);
    auto gl = down<int>(lb, (size_t)S * lrow), gl2 = down<int>(lb2, (size_t)S * lrow);
    int same_sc = 1, same_m = 1, same_l = 1, same_l2 = 1;
    for (int s = 0; s < S; s++) {
        for (int j = 0; j < width; j++) { same_sc &= gs[s * scrow + j] == ref[s * scrow + j]; same_m &= gm[moff + s * scrow + j] == keep[s * scrow + j]; }
        for (int t = 0; t < topk; t++) { same_l &= gl[s * lrow + 2 + t] == lst[s * lrow + 2 + t]; same_l2 &= gl2[s * lrow + 2 + t] == lstm[s * lrow + 2 + t]; }
    }
    char m[240]; snprintf(m, sizeof m, "index S %d pos %d ratio %d IH %d ID %d topk %d block %d/%d order %d: scores %d mask %d list %d masked list %d",
                          S, pos_base, ratio, IH, ID, topk, block, topb, order, same_sc, same_m, same_l, same_l2);
    ck(ok && same_sc && same_m && same_l && same_l2, m);
    for (CcBuf *b : {qb, kb, wb, scb, mb, lb, lb2, scb2}) T->free(b);
}

/* a prompt chunk's rows of the indexer's scores (ccd_score_tile_k) against a row a block (ccd_score_k,
 * COLI_CUDA_DS_SCORE_TILE=0) on random floats: the same bits, with and without the mask */
static void test_score_tile(int S, int pos_base, int ratio, int IH, int ID, int width) {
    const int qrow = IH * ID + 5, wrow = IH + 3, krow = ID + 7, scrow = width + 2;
    std::vector<float> q((size_t)S * qrow + 1), w((size_t)S * wrow + 2), k((size_t)width * krow + 3);
    for (auto &v : q) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
    for (auto &v : k) v = ((int)(rnd() % 20001) - 10000) * 1e-4f;
    for (auto &v : w) v = ((int)(rnd() % 2001) - 1000) * 1e-3f;
    std::vector<unsigned char> mk((size_t)S * scrow + 3);
    for (auto &v : mk) v = (unsigned char)(rnd() % 3 != 0);
    CcBuf *qb = upf(q), *kb = upf(k), *wb = upf(w), *mb = T->buf(mk.size(), CC_DEV);
    CcBuf *a = T->buf((size_t)S * scrow * 4, CC_DEV), *b = T->buf((size_t)S * scrow * 4, CC_DEV);
    CcBuf *am = T->buf((size_t)S * scrow * 4, CC_DEV), *bm = T->buf((size_t)S * scrow * 4, CC_DEV);
    CcDsScore sp = {S, pos_base, ratio, IH, ID, width, 1, qrow, 2, wrow, 3, krow, 0, scrow, 0.25f, 0, 0};
    CcDsScore sm = sp; sm.mask_row = scrow; sm.mask_off = 3;
    int ok = T->begin() && T->write(mb, 0, mk.data(), mk.size()) && T->ds_score(qb, wb, kb, NULL, a, &sp) &&
             T->ds_score(qb, wb, kb, mb, am, &sm) && T->submit(1);
#ifdef _WIN32
    _putenv_s("COLI_CUDA_DS_SCORE_TILE", "0");
#else
    setenv("COLI_CUDA_DS_SCORE_TILE", "0", 1);
#endif
    ok = ok && T->begin() && T->ds_score(qb, wb, kb, NULL, b, &sp) && T->ds_score(qb, wb, kb, mb, bm, &sm) && T->submit(1);
#ifdef _WIN32
    _putenv_s("COLI_CUDA_DS_SCORE_TILE", "");
#else
    unsetenv("COLI_CUDA_DS_SCORE_TILE");
#endif
    auto ga = down<float>(a, (size_t)S * scrow), gb = down<float>(b, (size_t)S * scrow);
    auto gam = down<float>(am, (size_t)S * scrow), gbm = down<float>(bm, (size_t)S * scrow);
    int same = 1;
    for (int r = 0; r < S; r++)
        for (int j = 0; j < width; j++) {
            const size_t at = (size_t)r * scrow + j;
            same &= !memcmp(&ga[at], &gb[at], 4) && !memcmp(&gam[at], &gbm[at], 4);
        }
    char m[200]; snprintf(m, sizeof m, "index scores S %d pos %d ratio %d IH %d ID %d width %d: the tiled kernel's bits", S, pos_base, ratio, IH, ID, width);
    ck(ok && same, m);
    for (CcBuf *x : {qb, kb, wb, mb, a, b, am, bm}) T->free(x);
}

static void test_engram(int S, int H, int D) {
    const int kvrow = (H + 1) * D + 2, xrow = H * D + 3;
    const float eps = 1e-6f;
    std::vector<float> kv = fvec((size_t)S * kvrow + 1, 1.f), x = fvec((size_t)S * xrow + 4, 1.f), prm = fvec((size_t)2 * H * D + 6, 1.f);
    std::vector<float> ref = x;
    for (int s = 0; s < S; s++) {
        const float *k0 = &kv[1 + (size_t)s * kvrow], *value = k0 + (size_t)H * D;
        for (int c = 0; c < H; c++) {
            const float *key = k0 + (size_t)c * D, *qw = &prm[6 + (size_t)c * D], *kw = &prm[6 + (size_t)H * D + (size_t)c * D];
            float *st = &ref[4 + (size_t)s * xrow + (size_t)c * D];
            double ss = 0, ks = 0, dot = 0;
            for (int i = 0; i < D; i++) { ss += (double)st[i] * st[i]; ks += (double)key[i] * key[i]; dot += (double)st[i] * qw[i] * kw[i] * key[i]; }
            float rstd = (1.0f / sqrtf((float)(ss / D) + eps)) * (1.0f / sqrtf((float)(ks / D) + eps));
            float scaled = (float)dot * rstd / sqrtf((float)D), mag = fabsf(scaled);
            if (mag < 1e-6f) mag = 1e-6f;
            float sr = sqrtf(mag); if (scaled < 0) sr = -sr;
            float g = sigm(sr);
            for (int i = 0; i < D; i++) st[i] += g * value[i];
        }
    }
    CcBuf *kb = upf(kv), *xb = upf(x), *pb = upf(prm);
    CcDsEngram p = {S, H, D, 1, kvrow, 4, xrow, 6, 6 + H * D, eps};
    int ok = T->begin() && T->ds_engram(kb, pb, xb, &p) && T->submit(1);
    auto got = down<float>(xb, x.size());
    double e = relerr(got.data(), ref.data(), x.size(), 1e-3);
    char m[160]; snprintf(m, sizeof m, "engram S %d H %d D %d: rel err %.2e", S, H, D, e);
    ck(ok && e < 2e-4, m);   /* the block's tree sums against the reference's double sums */
    for (CcBuf *b : {kb, xb, pb}) T->free(b);
}

/* ---- DeepSeek V4's roundings: deepseek_v4.c's scalar references ------------------------------ */
static int ceil_log2_pos(float v) { int e; float f = frexpf(v, &e); return f == 0.5f ? e - 1 : e; }
static float e4m3_dec(unsigned c) {
    const int sign = c >> 7, ex = (c >> 3) & 15, man = c & 7;
    const float n = ex ? ldexpf(1.0f + man / 8.0f, ex - 7) : ldexpf((float)man, -9);
    return sign ? -n : n;
}
static unsigned e4m3_enc(float v) {   /* coli_e4m3fn_encode, |v| <= 448 */
    const unsigned neg = std::signbit(v) ? 0x80u : 0u;
    const float m = fabsf(v);
    if (!m) return neg;
    if (m >= 448.0f) return neg | 0x7eu;
    unsigned best;
    if (m < 0.015625f) {
        const float sc = m * 512.0f;
        unsigned r = (unsigned)sc;
        const float fr = sc - (float)r;
        if (fr > 0.5f || (fr == 0.5f && (r & 1))) r++;
        best = r;
    } else {
        unsigned b; memcpy(&b, &m, 4);
        int ex = (int)((b >> 23) & 0xff) - 127;
        const unsigned sig = 0x800000u | (b & 0x7fffffu), rem = sig & 0xfffffu;
        unsigned r = sig >> 20;
        if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) r++;
        if (r == 16u) { r = 8u; ex++; }
        best = (unsigned)((ex + 7) * 8 + (int)r - 8);
    }
    return best | neg;
}
static const float e2m1_tab[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
static void ref_qdq(float *x, int n, int block, int fp4, int to_bf16) {   /* coli_fp8/fp4_activation_qdq_ref in place */
    for (int base = 0; base < n; base += block) {
        const int cnt = n - base < block ? n - base : block;
        float mx = 0.0f;
        for (int i = 0; i < cnt; i++) mx = fmaxf(mx, fabsf(x[base + i]));
        mx = fp4 ? fmaxf(mx, 6.0f * ldexpf(1.0f, -126)) : fmaxf(mx, 1e-4f);
        int e = ceil_log2_pos(mx / (fp4 ? 6.0f : 448.0f));
        e = e < -127 ? -127 : e > 127 ? 127 : e;
        const float sc = ldexpf(1.0f, e);
        for (int i = 0; i < cnt; i++) {
            float r;
            if (!fp4) r = e4m3_dec(e4m3_enc(fmaxf(-448.0f, fminf(448.0f, x[base + i] / sc)))) * sc;
            else {
                const float v = fmaxf(-6.0f, fminf(6.0f, x[base + i] / sc));
                int best = 0; float d = fabsf(v - e2m1_tab[0]);
                for (int c = 1; c < 16; c++) { const float dc = fabsf(v - e2m1_tab[c]); if (dc < d) { d = dc; best = c; } }
                r = e2m1_tab[best] * sc;
            }
            x[base + i] = to_bf16 ? bf16r(r) : r;
        }
    }
}
static void ref_hadamard(float *v, int n) {   /* coli_hadamard_bf16_ref */
    for (int w = 1; w < n; w *= 2)
        for (int b = 0; b < n; b += 2 * w)
            for (int i = 0; i < w; i++) { const float l = v[b + i], r = v[b + w + i]; v[b + i] = l + r; v[b + w + i] = l - r; }
    const float sc = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) v[i] = bf16r(v[i] * sc);
}
/* segments of len floats (row r, index j: off + r*row + j*seg), a few blocks scaled to the subnormal codes */
static void test_round(int kind, int rows, int per, int len, int block, int flags, int inplace) {
    const int seg = len + 3, xrow = per * seg + 5, yrow = per * seg + 2, xo = 7, yo = 3;
    std::vector<float> x = fvec((size_t)rows * xrow + xo + 1, 1.0f), y((size_t)rows * yrow + yo + 1, 0.0f);
    for (size_t i = 0; i < x.size(); i++) {   /* magnitudes from 2^-12 to 2^6, so blocks take their own scales */
        const int k = (int)((i / 37) % 7);
        x[i] *= ldexpf(1.0f, 6 - 3 * k);
    }
    std::vector<float> ref = inplace ? x : y;
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < per; j++) {
            std::vector<float> v(len);
            for (int i = 0; i < len; i++) v[i] = x[xo + r * xrow + j * seg + i];
            if (kind == CC_DS_BF16) for (auto &f : v) f = bf16r(f);
            else if (kind == CC_DS_HADAMARD) ref_hadamard(v.data(), len);
            else ref_qdq(v.data(), len, block, kind == CC_DS_E2M1, flags & 1);
            const int o = inplace ? xo + r * xrow + j * seg : yo + r * yrow + j * seg;
            for (int i = 0; i < len; i++) ref[o + i] = v[i];
        }
    CcBuf *xb = upf(x), *yb = inplace ? xb : upf(y);
    CcDsRound p = {kind, rows * per, per, len, block, flags, xo, xrow, seg, inplace ? xo : yo, inplace ? xrow : yrow, seg,
                   kind == CC_DS_HADAMARD ? 1.0f / sqrtf((float)len) : 0.0f};
    const int ok = T->begin() && T->ds_round(xb, yb, &p) && T->submit(1);
    auto got = down<float>(yb, ref.size());
    size_t off = 0;
    for (size_t i = 0; i < ref.size(); i++) if (memcmp(&got[i], &ref[i], 4)) off++;
    char m[160]; snprintf(m, sizeof m, "round kind %d, %d x %d segments of %d (block %d, flags %d%s): %zu values off the C's bits",
                          kind, rows, per, len, block, flags, inplace ? ", in place" : "", off);
    ck(ok && off == 0, m);
    T->free(xb); if (!inplace) T->free(yb);
}
static void test_swiglu(int n, float lim) {
    std::vector<float> a = fvec((size_t)n + 4, 12.0f), b = fvec((size_t)n + 2, 12.0f), y((size_t)n + 5, 0.0f), ref = y;
    for (int i = 0; i < n; i++) {   /* coli_v4_swiglu: both rounded, clamped, the product rounded */
        float g = bf16r(a[4 + i]), u = bf16r(b[2 + i]);
        if (lim > 0.0f) { g = fminf(g, lim); u = fmaxf(-lim, fminf(u, lim)); }
        ref[5 + i] = bf16r(g * sigm(g) * u);
    }
    CcBuf *ab = upf(a), *bb = upf(b), *yb = upf(y);
    CcDsSwiglu p = {n, 4, 2, 5, lim};
    const int ok = T->begin() && T->ds_swiglu(ab, bb, yb, &p) && T->submit(1);
    auto got = down<float>(yb, ref.size());
    size_t off = 0;
    for (size_t i = 0; i < ref.size(); i++) if (memcmp(&got[i], &ref[i], 4)) off++;
    char m[160]; snprintf(m, sizeof m, "swiglu %d values, lim %g: %zu off the C's bits", n, lim, off);
    ck(ok && off == 0, m);
    T->free(ab); T->free(bb); T->free(yb);
}

/* mhc_mix_split: the mix (an f32 matrix of (2 + H) H rows of H D, the matmul) and the split in one launch, the bytes of
 * matmul then mhc CC_MHC_SPLIT (the same arithmetic in the same order), and the mix too */
static void test_mix_split(int H, int D, int S, int iters, int dev) {
    if (T->size < offsetof(ColiCudaChainOps, mhc_mix_split) + sizeof T->mhc_mix_split || !T->mhc_mix_split) { ck(0, "mix split: no op"); return; }
    const int HD = H * D, nm = (2 + H) * H, hrow = 2 * H + H * H;
    std::vector<float> x = fvec((size_t)S * HD, 1.f), w = fvec((size_t)nm * HD, 0.05f), prm(3 + nm);
    for (int i = 0; i < 3; i++) prm[i] = 0.5f + (rnd() % 100) / 100.f;
    for (int i = 0; i < nm; i++) prm[3 + i] = frnd() * 0.5f;
    ColiCudaTensor *fn = NULL;
    if (!coli_cuda_tensor_upload(&fn, w.data(), NULL, 0, HD, nm, dev)) { ck(0, "mix split: upload"); return; }
    CcBuf *xb = upf(x), *pb = upf(prm);
    CcBuf *m1 = T->buf((size_t)S * nm * 4, CC_DEV), *m2 = T->buf((size_t)S * nm * 4, CC_DEV), *h1 = T->buf((size_t)S * hrow * 4, CC_DEV),
          *h2 = T->buf((size_t)S * hrow * 4, CC_DEV);
    CcMhc sp = {S, H, D, iters, 0, HD, 0, nm, 0, hrow, 0, D, 0, 0, 1e-5f, 1e-6f, 0.f};
    int ok = T->begin() && T->matmul(fn, xb, 0, m1, 0, S) && T->mhc(CC_MHC_SPLIT, xb, m1, h1, pb, NULL, &sp) &&
             T->mhc_mix_split(fn, xb, m2, h2, pb, &sp) == 1 && T->mhc_mix_split(fn, xb, m2, h2, pb, &sp) == 1 && T->submit(1);
    auto a = down<float>(h1, (size_t)S * hrow), b = down<float>(h2, (size_t)S * hrow), ma = down<float>(m1, (size_t)S * nm), mb = down<float>(m2, (size_t)S * nm);
    char m[160]; snprintf(m, sizeof m, "mix split H %d D %d rows %d: the same bytes as matmul and split", H, D, S);
    ck(ok && !memcmp(a.data(), b.data(), a.size() * 4) && !memcmp(ma.data(), mb.data(), ma.size() * 4), m);
    coli_cuda_tensor_free(fn);
}
int main(void) {
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) { printf("no CUDA device: skipped\n"); return 0; }
    T = coli_cuda_chain_ops();
    if (!T || T->size < offsetof(ColiCudaChainOps, ds_engram) + sizeof T->ds_engram || !T->ds_engram) { printf("FAIL: the backend has no V4 ops\n"); return 1; }
    if (!T->init(0) || !T->ready()) { printf("FAIL: no chain context\n"); return 1; }
    printf("mhc\n");
    test_mhc(4, 64, 20); test_mhc(4, 5120 / 8, 20); test_mhc(2, 33, 3);
    test_mix_split(4, 4096, 1, 20, dev); test_mix_split(4, 1024, 3, 20, dev); test_mix_split(2, 640, 8, 3, dev); test_mix_split(3, 400, 2, 20, dev);
    printf("attention\n");
    test_attn(1, 4, 64, 8, 5, 13, 0); test_attn(3, 2, 512, 128, 40, 300, 0); test_attn(2, 3, 100, 6, 9, 20, 0);
    test_attn(2, 2, 64, 8, 12, 2900, 0); test_attn(3, 4, 64, 8, 5, 13, 1);
    test_attn(40, 64, 512, 128, 700, 640, 0); test_attn(9, 70, 128, 8, 90, 200, 0);
    test_attn(12, 8, 64, 8, 40, 2900, 0); test_attn(40, 64, 512, 128, 700, 640, 1);
    printf("rope\n"); test_rope(0); test_rope(1);
    printf("compress\n"); test_compress(4, 0, 0, 23); test_compress(4, 1, 1, 23); test_compress(128, 0, 1, 300);
    printf("index\n");
    test_index(1, 63, 4, 64, 128, 8, 4, 2, 0); test_index(5, 40, 4, 8, 16, 6, 3, 2, 1); test_index(3, 900, 4, 64, 128, 512, 16, 8, 0);
    test_index(2, 130, 1, 4, 8, 20, 5, 3, 1);
    test_index(40, 900, 4, 64, 128, 512, 16, 8, 0);   /* a prompt chunk's rows: the tiled scores */
    test_score_tile(40, 1000, 4, 64, 128, 300); test_score_tile(9, 70, 4, 48, 64, 21); test_score_tile(64, 4000, 4, 64, 128, 1001);
    printf("engram\n"); test_engram(3, 4, 64); test_engram(2, 4, 5120);
    if (T->size >= offsetof(ColiCudaChainOps, ds_swiglu) + sizeof T->ds_swiglu && T->ds_round && T->ds_swiglu) {
        printf("DeepSeek V4's roundings\n");
        test_round(CC_DS_BF16, 3, 2, 37, 0, 0, 1); test_round(CC_DS_BF16, 2, 1, 4096, 0, 0, 0);
        test_round(CC_DS_E4M3, 3, 1, 512, 128, 0, 0); test_round(CC_DS_E4M3, 2, 2, 448, 64, 1, 1);
        test_round(CC_DS_E4M3, 1, 1, 8192, 128, 0, 1); test_round(CC_DS_E4M3, 2, 1, 100, 128, 1, 0);
        test_round(CC_DS_E2M1, 2, 4, 128, 32, 1, 1); test_round(CC_DS_E2M1, 1, 3, 512, 32, 0, 0);
        test_round(CC_DS_HADAMARD, 2, 4, 128, 0, 0, 1); test_round(CC_DS_HADAMARD, 1, 2, 512, 0, 0, 0);
        test_round(CC_DS_HADAMARD, 1, 1, 4096, 0, 0, 1);
        test_swiglu(2048, 10.0f); test_swiglu(777, 0.0f);
    } else { printf("FAIL: the backend has no V4 roundings\n"); fails++; }
    /* a decode step's attention at DeepSeek V4.1's shape, last: the random draws of the tests above stay theirs */
    test_attn(1, 64, 512, 128, 300, 200, 0); test_attn(1, 64, 512, 128, 900, 1100, 1); test_attn(2, 20, 192, 16, 60, 77, 1);
    /* the split kernels: a step, a list past a chunk's multiple, a long one; three rows (the last empty); bf16 (not split) */
    test_attn(1, 64, 512, 128, 300, 200, 0, 1); test_attn(1, 64, 512, 128, 900, 1100, 0, 1); test_attn(1, 16, 512, 128, 40, 13, 0, 1);
    test_attn(3, 64, 512, 128, 700, 640, 0, 1); test_attn(1, 64, 512, 128, 300, 200, 1, 1);
    T->shutdown();
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
