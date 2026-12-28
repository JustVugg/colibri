/* qwenimage_vae_cu.h -- the VAE decoder of qwenimage_vae.h on the CUDA chain (cuda_chain.h), the twin of
 * qwenimage_vae_vk.h: the same steps, the same ops field for field, read there. Included by qwenimage.c in a
 * COLI_CUDA build after both; it runs when the transformer's CUDA chain does, and the CPU's qiv_decode otherwise or
 * when anything here fails.
 *
 * A 3x3 convolution is cc_vae's taps of a band of output rows and one GEMM over them (the f32 weights qwenimage_vae.h
 * permuted to [cout][kx][ky][cin]), then its bias; the RMS norm and SiLU in front of a residual conv an L2 norm times
 * sqrt(C) by its gamma and the chain's SiLU; a 1x1 shortcut a GEMM and its bias; the DupUp3D shortcut cc_vae's
 * gather, added. The mid block's attention, z * std + mean, post_quant_conv, the clamp and the rounding stay on the
 * CPU, as on Vulkan. The device sums in other orders, so the pixels agree with the CPU's to rounding.
 *
 * Measured on an RTX PRO 4000 (Qwen-Image-2.1 Turbo, 1024x1024): the CPU's decode took 28.0 s of a 52.7 s picture. */

#define QCV_TAPS ((size_t)64 << 20)   /* floats of a band's taps (256 MB) */

static struct {
    int ok, failed;
    CcBuf *prm;                        /* the device convs' biases and the norms' gammas */
    CcBuf *dup[QIV_MAX_BLOCKS];        /* the up blocks' DupUp3D tables, int32 [cout][4] */
    CcBuf *q;                          /* a band's taps */
    unsigned long long decodes;
} g_qcv;

static void qcv_off(const char *why) {
    if (!g_qcv.failed) fprintf(stderr, "[CUDA] qwenimage vae: %s; the VAE decodes on the CPU\n", why);
    g_qcv.failed = 1;
}

/* every conv the device runs, in the order their parameters are laid out (qvv_convs's) */
static int qcv_convs(QiVae *v, QivConv **cv) {
    int n = 0;
    cv[n++] = &v->conv_in;
    for (int m = 0; m < 2; m++) { cv[n++] = &v->mid[m].c1; cv[n++] = &v->mid[m].c2; if (v->mid[m].cin != v->mid[m].cout) cv[n++] = &v->mid[m].sc; }
    for (int i = 0; i < v->nblk; i++) {
        QivBlock *b = &v->blk[i];
        for (int j = 0; j < b->nres; j++) {
            cv[n++] = &b->res[j].c1; cv[n++] = &b->res[j].c2;
            if (b->res[j].cin != b->res[j].cout) cv[n++] = &b->res[j].sc;
        }
        if (b->up) cv[n++] = &b->upc;
    }
    cv[n++] = &v->conv_out;
    return n;
}

static int qcv_setup(QiVae *v) {
    QivConv *cv[2 + 3 * 2 + QIV_MAX_BLOCKS * (3 * QIV_MAX_RES + 1)];
    int nc = qcv_convs(v, cv);
    size_t n = 0;
    for (int k = 0; k < nc; k++) { cv[k]->bo = (int)n; n += cv[k]->cout; }
    for (int m = 0; m < 2; m++) { v->mid[m].g1o = (int)n; n += v->mid[m].cin; v->mid[m].g2o = (int)n; n += v->mid[m].cout; }
    for (int i = 0; i < v->nblk; i++)
        for (int j = 0; j < v->blk[i].nres; j++) {
            QivRes *r = &v->blk[i].res[j];
            r->g1o = (int)n; n += r->cin; r->g2o = (int)n; n += r->cout;
        }
    v->g_outo = (int)n; n += v->conv_out.cin;
    float *a = malloc(n * sizeof(float));
    if (!a) return 0;
    for (int k = 0; k < nc; k++) memcpy(a + cv[k]->bo, cv[k]->b, (size_t)cv[k]->cout * sizeof(float));
    for (int m = 0; m < 2; m++) {
        memcpy(a + v->mid[m].g1o, v->mid[m].g1, (size_t)v->mid[m].cin * sizeof(float));
        memcpy(a + v->mid[m].g2o, v->mid[m].g2, (size_t)v->mid[m].cout * sizeof(float));
    }
    for (int i = 0; i < v->nblk; i++)
        for (int j = 0; j < v->blk[i].nres; j++) {
            QivRes *r = &v->blk[i].res[j];
            memcpy(a + r->g1o, r->g1, (size_t)r->cin * sizeof(float));
            memcpy(a + r->g2o, r->g2, (size_t)r->cout * sizeof(float));
        }
    memcpy(a + v->g_outo, v->g_out, (size_t)v->conv_out.cin * sizeof(float));
    g_qcv.prm = cc_buf(n * sizeof(float), CC_DEV);
    int ok = g_qcv.prm && cc_begin() && cc_write(g_qcv.prm, 0, a, n * sizeof(float));
    free(a);
    for (int i = 0; ok && i < v->nblk; i++)
        if (v->blk[i].up)
            ok = (g_qcv.dup[i] = cc_buf((size_t)v->blk[i].cout * 4 * sizeof(int), CC_DEV)) &&
                 cc_write(g_qcv.dup[i], 0, v->blk[i].dup, (size_t)v->blk[i].cout * 4 * sizeof(int));
    ok = ok && cc_submit(1);
    for (int k = 0; ok && k < nc; k++)
        ok = cv[k]->cu || coli_cuda_tensor_upload((ColiCudaTensor **)&cv[k]->cu, cv[k]->w, NULL, 0, cv[k]->cin * cv[k]->k * cv[k]->k,
                                                  cv[k]->cout, g_qcc.dev);
    if (!ok) { qcv_off(cc_lost() ? "the device was lost" : "the device refused its weights"); return 0; }
    /* the 3x3 convs' weights as halves for the f16 GEMM where the transformer's chain has it (the reference engine's VAE:
     * f16 taps x 2^-7, cuBLAS's f16 GEMM, x 2^7); a conv whose outputs are not a multiple of 8 keeps the f32 GEMM */
    for (int k = 0; g_qcc.wh && k < nc; k++) {
        if (cv[k]->k != 3 || cv[k]->cout % 8 || (9 * cv[k]->cin) % 8) continue;
        CcBuf *h = cc_buf((size_t)cv[k]->cout * 9 * cv[k]->cin * 2, CC_DEV);
        if (h && cc_begin() && cc_h16w((ColiCudaTensor *)cv[k]->cu, h, 0) == 1 && cc_submit(1)) cv[k]->cuh = h;
        else if (h) cc_free(h);
    }
    g_qcv.ok = 1;
    return 1;
}

static int qcv_bias(CcBuf *y, size_t yo, int rows, const QivConv *c) {
    CcEncBias b = {1, rows * c->cout, c->cout, (int)yo, c->cout, c->bo, 0};
    return cc_enc_bias(y, g_qcv.prm, &b);
}
/* t = SiLU(RMS norm of x by the gamma at go): x * sqrt(C) * gamma / |x|, then SiLU */
static int qcv_pre(CcBuf *x, CcBuf *t, size_t HW, int C, int go) {
    CcNorm nn = {(int)HW, C, 1, 0, C, 0, 0, C, 0, go, 0, CC_NORM_L2, 1e-24f, sqrtf((float)C)};
    CcEw si = {CC_EW_HC_LOW, (int)(HW * C), C, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_norm(x, g_qcv.prm, t, &nn) && cc_ew(t, t, NULL, NULL, NULL, &si);
}
/* y = conv3x3(x) + bias over an Ho x Wo map (x H x W, upsampled 2x first with up), in bands of output rows */
static int qcv_conv3(const QivConv *c, CcBuf *x, int H, int W, int up, CcBuf *y) {
    int C = c->cin, Co = c->cout, Ho = H << up, Wo = W << up;
    if (c->cuh) {   /* f16 taps x 2^-7 (twice the rows a band), cuBLASLt's f16 GEMM x 2^7, then the bias */
        const size_t per_h = (size_t)Wo * 9 * C;
        int bh = (int)(QCV_TAPS * 2 / per_h);
        if (bh < 1) bh = 1;
        if (bh > Ho) bh = Ho;
        int r = cc_reserve(&g_qcv.q, (size_t)bh * per_h * 2, CC_DEV) ? 1 : 0;
        for (int y0 = 0; r == 1 && y0 < Ho; y0 += bh) {
            int nb = Ho - y0 < bh ? Ho - y0 : bh;
            CcVae p = {2, C, H, W, up, Ho, Wo, y0, (int)((size_t)nb * per_h), 0, 0, Co, 0};
            r = cc_vae(x, g_qcv.q, NULL, &p) ? cc_h16gemm((CcBuf *)c->cuh, Co, 9 * C, NULL, 0, nb * Wo, y, (size_t)y0 * Wo * Co,
                                                          g_qcv.q, g_qcc.ws, 128.f) : 0;
            if (r == 1 && !qcv_bias(y, (size_t)y0 * Wo * Co, nb * Wo, c)) r = 0;
        }
        if (r >= 0) return r;   /* -1: the GEMM not taken at all (its first band): the f32 GEMM's bands below */
    }
    size_t per_row = (size_t)Wo * 9 * C;
    int band = (int)(QCV_TAPS / per_row);
    if (band < 1) band = 1;
    if (band > Ho) band = Ho;
    if (!cc_reserve(&g_qcv.q, (size_t)band * per_row * sizeof(float), CC_DEV)) return 0;
    int ok = 1;
    for (int y0 = 0; ok && y0 < Ho; y0 += band) {
        int nb = Ho - y0 < band ? Ho - y0 : band;
        CcVae p = {0, C, H, W, up, Ho, Wo, y0, (int)((size_t)nb * per_row), 0, 0, Co, 0};
        ok = cc_vae(x, g_qcv.q, NULL, &p) &&
             cc_matmul((ColiCudaTensor *)c->cu, g_qcv.q, 0, y, (size_t)y0 * Wo * Co, nb * Wo) &&
             qcv_bias(y, (size_t)y0 * Wo * Co, nb * Wo, c);
    }
    return ok;
}
static CcBuf *qcv_map(size_t floats) { return cc_buf(floats * sizeof(float), CC_DEV); }
/* one residual block; x is kept (the caller frees it), the result is new */
static CcBuf *qcv_resnet(const QivRes *r, CcBuf *x, int H, int W) {
    size_t HW = (size_t)H * W;
    CcBuf *pa = qcv_map(HW * r->cin), *t = qcv_map(HW * r->cout), *pb = qcv_map(HW * r->cout), *y = qcv_map(HW * r->cout);
    CcBuf *s = r->cin != r->cout ? qcv_map(HW * r->cout) : NULL;
    int ok = pa && t && pb && y && (r->cin == r->cout || s) &&
             qcv_pre(x, pa, HW, r->cin, r->g1o) && qcv_conv3(&r->c1, pa, H, W, 0, t) &&
             qcv_pre(t, pb, HW, r->cout, r->g2o) && qcv_conv3(&r->c2, pb, H, W, 0, y);
    for (size_t p0 = 0; ok && s && p0 < HW; p0 += 32768) {   /* the 1x1 shortcut of x, 32768 pixels a GEMM */
        int np = HW - p0 < 32768 ? (int)(HW - p0) : 32768;
        ok = cc_matmul((ColiCudaTensor *)r->sc.cu, x, p0 * r->cin, s, p0 * r->cout, np) && qcv_bias(s, p0 * r->cout, np, &r->sc);
    }
    CcEw add = {CC_EW_ADD, (int)(HW * r->cout), r->cout, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    ok = ok && cc_ew(y, y, s ? s : x, NULL, NULL, &add) && cc_submit(0) && cc_begin();
    cc_free(pa); cc_free(t); cc_free(pb); cc_free(s);
    if (!ok) { cc_free(y); return NULL; }
    return y;
}

/* qiv_decode on the CUDA device: 0, or -1 (nothing written; the CPU decodes) */
static int qcv_decode(QiVae *v, const float *z, int h, int w, uint8_t *rgba, float *out_f) {
    if (!g_qcc.on || g_qcc.failed || g_qcv.failed || cc_lost() || !cc_vae_ready() || !v || !z || h <= 0 || w <= 0) return -1;
    if (!g_qcv.ok && !qcv_setup(v)) return -1;
    const int prof = getenv("QIV_PROFILE") != NULL, Z = v->z_dim, steps = 3 + v->nblk;
    int step = 0, H = h, W = w;
    size_t HW = (size_t)H * W;
    double t0 = qiv_now(), tl = t0;
#define QCV_STAGE(name) do { double tn = qiv_now(); \
        if (prof) fprintf(stderr, "[vae cuda] %-10s %4dx%-4d %7.3f s\n", name, H, W, tn - tl); tl = tn; \
        if (v->progress) v->progress(v->progress_ud, ++step, steps); } while (0)
    float *a = qiv_alloc(HW * Z), *b = qiv_alloc(HW * Z), *host = NULL;
    CcBuf *x = NULL, *bb = NULL, *nx = NULL;
    int ok = a && b;
    if (ok) {   /* z * std + mean and post_quant_conv on the CPU, as qiv_decode */
        for (size_t p = 0; p < HW; p++)
            for (int c = 0; c < Z; c++) a[p * Z + c] = z[p * Z + c] * v->std[c] + v->mean[c];
        qi_gemm(b, a, (int)HW, &v->pqc.m, v->pqc.b);
    }
    ok = ok && (bb = qcv_map(HW * Z)) && (x = qcv_map(HW * v->conv_in.cout)) && cc_begin() &&
         cc_write(bb, 0, b, HW * Z * sizeof(float)) && qcv_conv3(&v->conv_in, bb, H, W, 0, x) && cc_submit(0) && cc_begin();
    free(a); free(b); a = b = NULL;
    cc_free(bb); bb = NULL;
    if (ok) QCV_STAGE("conv_in");
    /* mid: a resnet, the attention on the CPU, a resnet */
    ok = ok && (nx = qcv_resnet(&v->mid[0], x, H, W));
    if (ok) { cc_free(x); x = nx; nx = NULL; }
    ok = ok && (host = qiv_alloc(HW * v->mid[0].cout)) && cc_submit(1) &&
         cc_read(x, 0, host, HW * v->mid[0].cout * sizeof(float)) && qiv_attention(v, host, (int)HW) == 0 &&
         cc_begin() && cc_write(x, 0, host, HW * v->mid[0].cout * sizeof(float));
    free(host); host = NULL;
    ok = ok && (nx = qcv_resnet(&v->mid[1], x, H, W));
    if (ok) { cc_free(x); x = nx; nx = NULL; QCV_STAGE("mid"); }
    for (int i = 0; ok && i < v->nblk; i++) {
        const QivBlock *bk = &v->blk[i];
        CcBuf *xin = x, *cur = x;   /* xin: the block's input, the DupUp3D shortcut's source */
        for (int j = 0; ok && j < bk->nres; j++) {
            ok = (nx = qcv_resnet(&bk->res[j], cur, H, W)) != NULL;
            if (ok) { if (cur != xin) cc_free(cur); cur = nx; nx = NULL; }
        }
        if (ok && bk->up) {
            size_t HW4 = HW * 4;
            CcBuf *y = qcv_map(HW4 * bk->cout);
            CcVae p = {1, bk->cout, H, W, 1, 2 * H, 2 * W, 0, (int)(HW4 * bk->cout), 0, 0, bk->cout, bk->cin};
            ok = y && qcv_conv3(&bk->upc, cur, H, W, 1, y) && cc_vae(xin, y, g_qcv.dup[i], &p) && cc_submit(0) && cc_begin();
            if (cur != xin) cc_free(cur);
            cc_free(xin);
            x = y;
            H *= 2; W *= 2; HW = (size_t)H * W;
        } else if (ok) {
            if (xin != cur) cc_free(xin);
            x = cur;
        } else {
            if (cur != xin) cc_free(cur);
            x = xin;
        }
        if (ok) { char nm[16]; snprintf(nm, sizeof nm, "block%d", i); QCV_STAGE(nm); }
    }
    const int OC = v->out_ch;
    CcBuf *pre = NULL, *o = NULL, *od = NULL;
    ok = ok && (pre = qcv_map(HW * v->conv_out.cin)) && (o = qcv_map(HW * OC)) &&
         (od = cc_buf(HW * OC * sizeof(float), CC_DOWN)) && qcv_pre(x, pre, HW, v->conv_out.cin, v->g_outo) &&
         qcv_conv3(&v->conv_out, pre, H, W, 0, o) && cc_copy(od, 0, o, 0, HW * OC) && cc_submit(1);
    if (ok) qiv_post((const float *)cc_ptr(od), HW, OC, rgba, out_f);
    cc_free(pre); cc_free(o); cc_free(od); cc_free(x);
    if (!ok) {
        if (!cc_lost()) cc_finish();
        if (cc_lost()) qcv_off("the device was lost");
        else qcv_off("a step of the decode failed (the device's memory, or a shape its ops do not take)");
        return -1;
    }
    QCV_STAGE("conv_out");
    if (prof) fprintf(stderr, "[vae cuda] total %.3f s\n", qiv_now() - t0);
#undef QCV_STAGE
    g_qcv.decodes++;
    return 0;
}
