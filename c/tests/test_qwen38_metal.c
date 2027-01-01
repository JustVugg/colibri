/* Metal tests for qwen38's decode on the GPU (qwen38_metal.m, metal/qwen38.metal): each
 * operation q38_metal_decode encodes, against the CPU-side reference the same layer already
 * trusts (q38m_gemm's tile kernel for the products, the prompt's whole-layer paths for the
 * rest), on random data at the real model's shapes. No model, no checkpoint. Build and run:
 * make test-qwen38-metal METAL=1
 *
 * Covered: the multi-row product kernel (Q8_0, Q4_K, Q5_K, Q6_K, BF16, F32 and int8 rows,
 * 1 to 8 rows, wide and narrow outputs), the hyper-connection read and write, the shared
 * expert, the routed experts with gathered rows and their weighted sum, a DeltaNet layer
 * with its MTP snapshots (bit-exact against the token-by-token layer) and the QSA attention
 * split over chunks of selected positions. The tolerance is relative L2 over the outputs:
 * it catches layout and index mistakes, not the order of float sums. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../ggml_quants.h"
#include "../qwen38_metal.h"

static int g_fail;

static void check(const char *what, double rel, double tol) {
    const int ok = rel <= tol;
    printf("  %-44s rel %.2e %s\n", what, rel, ok ? "ok" : "FAILED");
    if (!ok) g_fail++;
}

static double rel_l2(const float *a, const float *b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) {
        d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
        s += (double)b[i] * b[i];
    }
    return sqrt(d / (s + 1e-30));
}

static void *page_alloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 16384, (n + 16383) & ~(size_t)16383)) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static float frand(void) { return rand() / (float)RAND_MAX - 0.5f; }

static float *randf(size_t n, float scale) {
    float *p = page_alloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = frand() * scale;
    return p;
}

/* random blocks of a GGML type with sane f16 scales (0x0d1f, about 2.6e-4) */
static void *randq(int type, int rows, int cols, size_t *rb) {
    *rb = gq_row_bytes(type, cols);
    const size_t n = *rb * (size_t)rows;
    uint8_t *w = page_alloc(n);
    for (size_t i = 0; i < n; i++) w[i] = (uint8_t)rand();
    if (type == 8)
        for (size_t b = 0; b < n; b += 34) { w[b] = 0x1f; w[b + 1] = 0x0d; }
    if (type == 12 || type == 13) {
        const size_t bs = type == 12 ? 144 : 176;
        for (size_t b = 0; b < n; b += bs) { w[b] = 0x1f; w[b + 1] = 0x0d; w[b + 2] = 0x1f; w[b + 3] = 0x0d; }
    }
    if (type == 14)
        for (size_t b = 0; b < n; b += 210) { w[b + 208] = 0x1f; w[b + 209] = 0x0d; }
    if (type == 30) {
        uint16_t *h = (uint16_t *)w;
        for (size_t i = 0; i < n / 2; i++) {
            float f = frand() * 0.1f;
            uint32_t u;
            memcpy(&u, &f, 4);
            h[i] = (uint16_t)(u >> 16);
        }
    }
    if (type == 0) {
        float *f = (float *)w;
        for (size_t i = 0; i < n / 4; i++) f[i] = frand() * 0.1f;
    }
    return w;
}

/* the multi-row kernel against the tile kernel, every type and row count */
static void test_products(void) {
    printf("products of 1 to 8 rows:\n");
    const int types[6] = {8, 12, 13, 14, 30, 0};
    const int shapes[5][2] = {{256, 8192}, {4, 8192}, {8192, 256}, {2048, 512}, {512, 2048}};
    float *X = q38m_dec_buf(1, (size_t)8 * 8192), *Y = q38m_dec_buf(4, (size_t)8 * 8192);
    if (!X || !Y) { printf("  no decode buffers\n"); g_fail++; return; }
    for (int ti = 0; ti < 6; ti++)
        for (int si = 0; si < 5; si++) {
            const int O = shapes[si][0], I = shapes[si][1], t = types[ti];
            if ((t == 12 || t == 13 || t == 14) && I % 256) continue;
            size_t rb;
            void *w = randq(t, O, I, &rb);
            float *xr = randf((size_t)16 * I, 1.f), *yr = page_alloc((size_t)16 * O * sizeof(float));
            q38m_gemm(yr, xr, w, t, rb, 16, I, O);
            double worst = 0;
            int refused = 0;
            for (int S = 1; S <= 8; S++) {
                memcpy(X, xr, (size_t)S * I * sizeof(float));
                Q38mMat M = {w, t, rb, O, I, NULL};
                if (!q38m_dec_mm(&M, 1, 0, 4, 0, S)) { refused = 1; break; }
                q38m_dec_flush();
                const double r = rel_l2(Y, yr, (size_t)S * O);
                if (r > worst) worst = r;
            }
            char name[64];
            snprintf(name, sizeof name, "type %d, %dx%d, worst of S=1..8", t, O, I);
            if (refused) { printf("  %-44s refused FAILED\n", name); g_fail++; }
            else check(name, worst, 1e-5);
            free(w); free(xr); free(yr);
        }
    /* int8 rows with a scale a row against the same weights in F32 */
    const int O = 640, I = 2048;
    int8_t *q = page_alloc((size_t)O * I);
    float *sc = page_alloc((size_t)O * sizeof(float)), *wf = page_alloc((size_t)O * I * sizeof(float));
    for (int o = 0; o < O; o++) {
        sc[o] = 0.01f * (float)(1 + o % 7);
        for (int i = 0; i < I; i++) {
            q[(size_t)o * I + i] = (int8_t)(rand() % 255 - 127);
            wf[(size_t)o * I + i] = q[(size_t)o * I + i] * sc[o];
        }
    }
    float *xr = randf((size_t)16 * I, 1.f), *yr = page_alloc((size_t)16 * O * sizeof(float));
    q38m_gemm(yr, xr, wf, 0, (size_t)I * sizeof(float), 16, I, O);
    memcpy(X, xr, (size_t)3 * I * sizeof(float));
    Q38mMat M = {q, Q38M_I8ROW, (size_t)I, O, I, sc};
    if (!q38m_dec_mm(&M, 1, 0, 4, 0, 3)) { printf("  int8 rows refused FAILED\n"); g_fail++; }
    else { q38m_dec_flush(); check("int8 rows, 640x2048, S=3", rel_l2(Y, yr, (size_t)3 * O), 1e-5); }
    free(q); free(sc); free(wf); free(xr); free(yr);
}

/* one layer's operations, 3 rows (an MTP verify), against the prompt's paths */
static void test_layer(void) {
    printf("a layer's operations, 3 rows:\n");
    const int H = 2048, C = 4, W = H * C, R = 256, SI = 512, I = 512, S = 3, SP = 16;
    size_t rb;
    void *gd = randq(8, R, W, &rb);
    Q38mMat Mgd = {gd, 8, rb, R, W, NULL};
    void *gu = randq(8, W, R, &rb);
    Q38mMat Mgu = {gu, 8, rb, W, R, NULL};
    void *gi = randq(8, C, W, &rb);
    Q38mMat Mgi = {gi, 8, rb, C, W, NULL};
    float *normw = randf(W, 0.2f);
    float *hy = q38m_dec_buf(0, (size_t)8 * W), *mx = q38m_dec_buf(1, (size_t)8 * H), *inj = q38m_dec_buf(2, (size_t)8 * C),
          *blk = q38m_dec_buf(3, (size_t)8 * H), *sh = q38m_dec_buf(10, (size_t)8 * H), *eo = q38m_dec_buf(12, (size_t)64 * H),
          *sgl = q38m_dec_buf(11, 8);
    if (!hy || !mx || !inj || !blk || !sh || !eo || !sgl) { printf("  no decode buffers\n"); g_fail++; return; }

    /* hyper-connection read */
    float *hr = randf((size_t)SP * W, 2.f), *mr = page_alloc((size_t)SP * H * sizeof(float)),
          *ir = page_alloc((size_t)SP * C * sizeof(float));
    q38m_gr_read(hr, SP, H, C, R, normw, &Mgd, &Mgu, &Mgi, 1e-6f, mr, ir);
    memcpy(hy, hr, (size_t)S * W * sizeof(float));
    q38m_dec_gr_read(0, S, H, C, R, normw, &Mgd, &Mgu, &Mgi, 1e-6f, 1, 2);
    q38m_dec_flush();
    check("hyper-connection read: mixed", rel_l2(mx, mr, (size_t)S * H), 1e-5);
    check("hyper-connection read: injection", rel_l2(inj, ir, (size_t)S * C), 1e-5);

    /* hyper-connection write */
    for (int i = 0; i < S * H; i++) blk[i] = frand();
    float *ref = page_alloc((size_t)S * W * sizeof(float));
    for (int s = 0; s < S; s++)
        for (int b = 0; b < C; b++)
            for (int d = 0; d < H; d++)
                ref[(size_t)s * W + b * H + d] = hy[(size_t)s * W + b * H + d] + inj[s * C + b] * blk[s * H + d];
    q38m_dec_gr_apply(0, 3, 2, S, H, C);
    q38m_dec_flush();
    check("hyper-connection write", rel_l2(hy, ref, (size_t)S * W), 1e-6);

    /* shared expert */
    void *sg = randq(8, SI, H, &rb);
    Q38mMat Msg = {sg, 8, rb, SI, H, NULL};
    void *su = randq(8, SI, H, &rb);
    Q38mMat Msu = {su, 8, rb, SI, H, NULL};
    void *sd = randq(8, H, SI, &rb);
    Q38mMat Msd = {sd, 8, rb, H, SI, NULL};
    float *xr = randf((size_t)SP * H, 1.f), *yr = page_alloc((size_t)SP * H * sizeof(float));
    q38m_ffn(xr, SP, H, SI, &Msg, &Msu, &Msd, yr);
    memcpy(mx, xr, (size_t)S * H * sizeof(float));
    q38m_dec_ffn(1, S, H, SI, &Msg, &Msu, &Msd, 10);
    q38m_dec_flush();
    check("shared expert", rel_l2(sh, yr, (size_t)S * H), 1e-5);

    /* routed experts: 5 experts, 9 assignments over the 3 rows, mixed types */
    {
        enum { NE = 5, NA = 9 };
        Q38mExpert ex[8], ex2[8];
        int xrow[16];
        for (int e = 0; e < NE; e++) {
            const int t0 = e % 2 ? 13 : 12, t2 = e % 2 ? 13 : 14;
            size_t r0, r1, r2;
            ex[e].w[0] = randq(t0, I, H, &r0);
            ex[e].w[1] = randq(t0, I, H, &r1);
            ex[e].w[2] = randq(t2, H, I, &r2);
            ex[e].type[0] = t0; ex[e].type[1] = t0; ex[e].type[2] = t2;
            ex[e].rb[0] = r0; ex[e].rb[1] = r1; ex[e].rb[2] = r2;
        }
        const int counts[NE] = {1, 3, 2, 1, 2};
        int p = 0;
        for (int e = 0; e < NE; e++) {
            ex[e].first = p;
            ex[e].count = counts[e];
            for (int k = 0; k < counts[e]; k++) xrow[p + k] = (p + k * 2) % S;
            p += counts[e];
        }
        float *X = q38m_moe_x(NA, H);
        for (int a = 0; a < NA; a++) memcpy(X + (size_t)a * H, xr + (size_t)xrow[a] * H, (size_t)H * sizeof(float));
        memcpy(ex2, ex, sizeof ex);
        float *outr = page_alloc((size_t)NA * H * sizeof(float));
        q38m_moe_run(ex2, NE, H, I, outr);
        memcpy(mx, xr, (size_t)S * H * sizeof(float));
        q38m_dec_experts(ex, NE, xrow, NA, 1, H, I, 12);
        q38m_dec_flush();
        check("routed experts, rows gathered", rel_l2(eo, outr, (size_t)NA * H), 1e-5);
        /* Non-contiguous hits and misses. Both dispatches must preserve
         * assignment offsets, even when the hits finish first. */
        const size_t bytes = (size_t)NA * H * sizeof(float);
        memcpy(outr, eo, bytes);
        memset(eo, 0, bytes);
        Q38mExpert hits[] = {ex[3], ex[1]}, misses[] = {ex[0], ex[2], ex[4]};
        int split = q38m_dec_experts(hits, 2, xrow, NA, 1, H, I, 12) && q38m_dec_submit_hits() &&
                    q38m_dec_experts(misses, 3, xrow, NA, 1, H, I, 12);
        if (!q38m_dec_flush() || !split) g_fail++;
        check("split expert batches, same rows", rel_l2(eo, outr, (size_t)NA * H), 0);

        /* their weighted sum plus the gated shared expert */
        int pos[24];
        float gt[24];
        for (int i = 0; i < S * 8; i++) { pos[i] = i < NA ? i : -1; gt[i] = 0.05f * (float)(i % 5 + 1); }
        for (int s = 0; s < S; s++) sgl[s] = 0.3f * (float)s - 0.2f;
        float *rs = calloc((size_t)S * H, sizeof(float));
        for (int s = 0; s < S; s++) {
            for (int z = 0; z < 8; z++) {
                const int q = pos[s * 8 + z];
                if (q < 0) continue;
                for (int d = 0; d < H; d++) rs[s * H + d] += gt[s * 8 + z] * eo[(size_t)q * H + d];
            }
            const float g = 1.f / (1.f + expf(-sgl[s]));
            for (int d = 0; d < H; d++) rs[s * H + d] += g * sh[s * H + d];
        }
        q38m_dec_sum(12, 10, 11, 3, pos, gt, S, H, 8, 1, 0);
        q38m_dec_flush();
        check("experts' weighted sum + shared expert", rel_l2(blk, rs, (size_t)S * H), 1e-6);
        for (int e = 0; e < NE; e++) { free((void *)ex[e].w[0]); free((void *)ex[e].w[1]); free((void *)ex[e].w[2]); }
        free(outr); free(rs);
    }

    /* DeltaNet: 3 rows with snapshots after rows 0 and 1, against the layer a row at a time */
    {
        const int VH = 32, KH = 16, KD = 128, VD = 128, CK = 4, K = KH * KD, V = VH * VD, CD = 2 * K + V;
        void *wq = randq(8, CD, H, &rb);
        Q38mMat Mq = {wq, 8, rb, CD, H, NULL};
        void *wz = randq(8, V, H, &rb);
        Q38mMat Mz = {wz, 8, rb, V, H, NULL};
        void *wb = randq(8, VH, H, &rb);
        Q38mMat Mb = {wb, 8, rb, VH, H, NULL};
        void *wa = randq(8, VH, H, &rb);
        Q38mMat Ma = {wa, 8, rb, VH, H, NULL};
        void *wo = randq(8, H, V, &rb);
        Q38mMat Mo = {wo, 8, rb, H, V, NULL};
        float *convw = randf((size_t)CD * CK, 1.f), *alog = randf(VH, 1.f), *dt = randf(VH, 1.f), *nw = randf(VD, 1.f);
        const size_t sb = (size_t)VH * KD * VD, rgb = (size_t)CD * (CK - 1);
        float *st0 = randf(sb, 0.1f), *rg0 = randf(rgb, 1.f);
        float *st = randf(sb, 0), *rg = randf(rgb, 0), *s1 = randf(sb, 0), *s2 = randf(sb, 0), *g1 = randf(rgb, 0),
              *g2 = randf(rgb, 0);
        memcpy(st, st0, sb * sizeof(float));
        memcpy(rg, rg0, rgb * sizeof(float));
        float *ss[2] = {s1, s2}, *sr[2] = {g1, g2};
        memcpy(mx, xr, (size_t)S * H * sizeof(float));
        if (!q38m_dec_dn(1, S, H, &Mq, &Mz, &Mb, &Ma, &Mo, convw, rg, alog, dt, nw, 0, st, ss, sr, 2, VH, KH, KD, VD, CK,
                         1e-6f, 1, 3)) {
            printf("  DeltaNet refused FAILED\n");
            g_fail++;
        } else {
            q38m_dec_flush();
            float *st_r = page_alloc(sb * sizeof(float)), *rg_r = page_alloc(rgb * sizeof(float)),
                  *y_r = page_alloc((size_t)S * H * sizeof(float));
            memcpy(st_r, st0, sb * sizeof(float));
            memcpy(rg_r, rg0, rgb * sizeof(float));
            double snap = 0;
            for (int s = 0; s < S; s++) {
                q38m_dn_layer(xr + (size_t)s * H, 1, H, &Mq, &Mz, &Mb, &Ma, &Mo, convw, rg_r, alog, dt, nw, 0, st_r, VH, KH,
                              KD, VD, CK, 1e-6f, 1, y_r + (size_t)s * H);
                if (s < 2) {
                    const double a = rel_l2(ss[s], st_r, sb), b = rel_l2(sr[s], rg_r, rgb);
                    if (a > snap) snap = a;
                    if (b > snap) snap = b;
                }
            }
            check("DeltaNet: snapshots after rows 0 and 1", snap, 0);
            check("DeltaNet: output", rel_l2(blk, y_r, (size_t)S * H), 0);
            check("DeltaNet: final state", rel_l2(st, st_r, sb), 0);
            check("DeltaNet: final conv ring", rel_l2(rg, rg_r, rgb), 0);
            /* Read a packed matrix at a nonzero offset in prompt scratch. */
            size_t size = Mb.rb * (size_t)VH;
            int n = q38m_dec_lend(size);
            void *loan = q38m_dec_loan(n - 1);
            if (!loan || q38m_dec_loan(n) || q38m_dec_loan(-1)) g_fail++;
            if (loan) {
                Q38mMat alias = Mb;
                alias.w = memcpy(loan, Mb.w, size);
                if (!q38m_dec_mm(&Mb, 1, 0, 3, 0, 1) || !q38m_dec_mm(&alias, 1, 0, 3, VH, 1) ||
                    !q38m_dec_flush()) g_fail++;
                check("borrowed DeltaNet scratch", rel_l2(blk, blk + VH, VH), 0);
            }
            q38m_dec_lend(0);
            if (q38m_dec_loan(0)) g_fail++;
            memcpy(st_r, st0, sb * sizeof(float));
            memcpy(rg_r, rg0, rgb * sizeof(float));
            if (!q38m_dn_layer(xr, 1, H, &Mq, &Mz, &Mb, &Ma, &Mo, convw, rg_r, alog, dt, nw, 0,
                               st_r, VH, KH, KD, VD, CK, 1e-6f, 1, y_r)) g_fail++;
            check("DeltaNet after scratch return", rel_l2(st_r, ss[0], sb), 0);
            free(st_r); free(rg_r); free(y_r);
        }
        free(wq); free(wz); free(wb); free(wa); free(wo); free(convw); free(alog); free(dt); free(nw);
        free(st0); free(rg0); free(st); free(rg); free(s1); free(s2); free(g1); free(g2);
    }
    free(gd); free(gu); free(gi); free(normw); free(hr); free(mr); free(ir); free(ref);
    free(sg); free(su); free(sd); free(xr); free(yr);
}

/* QSA attention split over chunks of selected positions against the prompt's single pass */
static void test_attention(void) {
    printf("attention over the selected positions:\n");
    const int QH = 16, KVH = 2, D = 256, maxsel = 2048;
    const size_t cap = 32768;
    float *K = randf((size_t)KVH * cap * D, 1.f), *V = randf((size_t)KVH * cap * D, 1.f);
    const int cases[4][2] = {{1, 1000}, {3, 2048}, {3, 1000}, {3, 37}};   /* rows, selected */
    for (int c = 0; c < 4; c++) {
        const int S = cases[c][0];
        int *sel = page_alloc((size_t)S * maxsel * sizeof(int)), nsel[8];
        for (int s = 0; s < S; s++) {
            nsel[s] = cases[c][1] == maxsel ? maxsel : cases[c][1] + s * 301 * (cases[c][1] > 100);
            if (nsel[s] > maxsel) nsel[s] = maxsel;
            for (int j = 0; j < nsel[s]; j++) sel[s * maxsel + j] = rand() % 20000;
        }
        float *qn = randf((size_t)S * QH * D, 1.f), *qr = randf((size_t)S * QH * 2 * D, 2.f),
              *ref = page_alloc((size_t)S * QH * D * sizeof(float));
        q38m_attn(qn, qr, K, V, cap, 20000, sel, nsel, maxsel, S, QH, KVH, D, ref);
        float *bq = q38m_dec_buf(16, (size_t)S * QH * D), *bqr = q38m_dec_buf(4, (size_t)S * QH * 2 * D),
              *bo = q38m_dec_buf(8, (size_t)S * QH * D);
        char name[64];
        snprintf(name, sizeof name, "%d rows, %d selected", S, nsel[0]);
        if (!bq || !bqr || !bo) { printf("  no decode buffers\n"); g_fail++; return; }
        memcpy(bq, qn, (size_t)S * QH * D * sizeof(float));
        memcpy(bqr, qr, (size_t)S * QH * 2 * D * sizeof(float));
        if (!q38m_dec_attn(16, 4, K, V, cap, sel, nsel, maxsel, S, QH, KVH, D, 8)) {
            printf("  %-44s refused FAILED\n", name);
            g_fail++;
        } else {
            q38m_dec_flush();
            check(name, rel_l2(bo, ref, (size_t)S * QH * D), 1e-5);
        }
        free(sel); free(qn); free(qr); free(ref);
    }
    q38m_forget(K);
    q38m_forget(V);
    free(K); free(V);
}

int main(void) {
    srand(7);
    if (!q38m_dec_ready()) {
        printf("test_qwen38_metal: no Metal device for qwen38's decode, nothing to check\n");
        return 0;
    }
    test_products();
    test_layer();
    test_attention();
    if (g_fail) {
        printf("test_qwen38_metal: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test_qwen38_metal: ok\n");
    return 0;
}
