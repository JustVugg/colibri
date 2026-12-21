/* qwenimage_cuchain.h -- Qwen-Image's diffusion transformer as a dense chain on a CUDA device (cuda_chain.h),
 * the twin of qwenimage_chain.h (Vulkan): the same step, the same ops field for field, read there. Included once
 * by qwenimage.c in a COLI_CUDA build, on wherever the backend finds a device: COLI_CUDA=0 or COLI_CUDA_CHAIN=0
 * keeps the CPU's transformer (a CUDA build of an image engine is asked for its card; its CPU path is some thirty
 * times slower).
 *
 * A denoising step runs every block on the card, the image rows staying there from img_in to proj_out; the
 * modulation goes up as five vectors a step and the prompt's keys and values once a prompt (the CPU computes
 * them, dit_prefix). The products are the chain's matmul on the weights as the file holds them (a GGUF's
 * blocks through the backend's f16 tensor-core tiles, int8 rows, bf16, f32), the attention the chain's full
 * attention (cc_attn_full: every image row over the prompt's keys and the image's, f16 mma.sync), where the
 * module has it; else the encoders' attention over row ranges.
 *
 * The device's sums are in other orders and its products take f16 operands, so a prediction agrees with the
 * CPU's to rounding (tests/test_qwenimage_cuda.py holds the step to the CPU's).
 *
 * The whole transformer stays on the card or the chain declines: a device without the room for every block
 * and a step's buffers (an int8 DiT is 7.1 GB, a Q4_K_M GGUF's 4.2) runs the CPU's transformer, and says so. */
#include "cuda_chain.h"

typedef struct {
    int on, ok, failed, dev;
    int N, L;                    /* image rows and prompt rows the buffers hold */
    unsigned prefix_gen, step_gen;
    CcBuf *prm;                  /* the q and k norms, [layers][2][hd] */
    CcBuf *mod;                  /* CC_UP, a step's [5][D]: 1+scale1, tanh(gate1), 1+scale2, tanh(gate2), 1+outs */
    CcBuf *cs;                   /* CC_UP, the image rows' (cos, sin) pairs, [N][hd] */
    CcBuf *rng;                  /* CC_UP, int32 [N][2]: every image row sees rows 0 .. L+N-1 (the encoders' attention) */
    CcBuf *x, *h, *a, *g, *u;    /* [N][D] and [N][mlp] */
    CcBuf *qkv;                  /* q [N][D], then k and v [L+N][D] each: the prompt's rows first */
    CcBuf *lat, *pred, *predd;   /* the latents (up), the prediction and its read-back, [N][in_ch] */
    CcBuf **pk, **pv;            /* per block, the prompt's keys (permuted) and values, [L][D] */
    CcBuf **wh;                  /* per block, as halves (cc_h16w): [q k v], o, [gate proj], out; or NULL: the chain's tiles */
    CcBuf *xh, *ws;              /* a product's rows as halves, cuBLASLt's workspace */
    CcBuf *qkv3, *gu;            /* the f16 step's: [L + N][3D] (the prompt's k and v rows first), [N][2 mlp] */
    CcRegion *rk, *rv;           /* the prompt's keys and values into qkv3's first L rows (L regions each) */
    int nreg;
    CcBuf *qkvh;                 /* qa: the attention's Q [H][N][hd], K and V [H][L+N][hd] as halves (cc_qi_qkvpost) */
    int qa;                      /* the reference engine's attention (qi_qkvpost, qi_attn): hd 128, CUDA sm_80 and later */
    CcBuf *px, *ph, *pa, *pg, *pu, *pqkv, *pcs, *prng, *pmod;   /* the prompt's pass (qcc_prefix_run), its L rows */
    unsigned long long steps, full_attn;
    double ms;
} QiCuChain;

static QiCuChain g_qcc;
static int g_qcc_tried;

static void qcc_off(const char *why) {
    if (!g_qcc.failed) fprintf(stderr, "[CUDA] qwenimage chain: %s; the transformer runs on the CPU\n", why);
    g_qcc.failed = 1;
}

/* the backend's format for a matrix as it is stored: int8 rows (1, a scale a row), a GGUF's blocks (100 + type),
 * bf16 as a GGUF's type 30, f32 (0) */
static int qcc_fmt(const Lin *l) {
    return l->m.fmt == QI_I8 ? 1 : l->m.fmt == QI_BF16 ? 130 : l->m.fmt == QI_F32 ? 0 : 100 + l->gg.gt;
}
static ColiCudaTensor *qcc_tensor(Lin *l) {
    if (l->cu) return (ColiCudaTensor *)l->cu;
    if (l->m.ld) return NULL;
    const int fmt = qcc_fmt(l);
    if (!coli_cuda_tensor_upload((ColiCudaTensor **)&l->cu, qi_vk_weights(l), fmt == 1 ? l->m.sc : NULL, fmt,
                                 l->m.K, l->m.N, g_qcc.dev)) { l->cu = NULL; return NULL; }
    return (ColiCudaTensor *)l->cu;
}
static size_t qcc_lin_bytes(const Lin *l) {
    const int fmt = qcc_fmt(l);
    if (fmt >= 100) { const int be = coli_cuda_block_elems(fmt); return be > 0 ? lin_bytes(l) : 0; }
    return fmt == 1 ? (size_t)l->m.N * l->m.K + (size_t)l->m.N * 4 : fmt == 130 ? (size_t)l->m.N * l->m.K * 2 : (size_t)l->m.N * l->m.K * 4;
}
/* A transformer's product the CPU would run (the prompt's prefix through the blocks, the timestep's modulation) on the
 * card where the chain runs: the matrix up on its first use (and freed with it), as long as the card keeps 1 GiB free
 * beside it; 0 when it stays the CPU's. On an RTX PRO 4000, a 1024x1024 picture's encoding 8.1 -> 7.3 s and its eight
 * steps 17.3 -> 15.9 s; the picture 29.4 dB from the CPU's at 512x512 (31.4 with these products on the CPU). Only the
 * transformer's (Lin.gpu): the text encoder's on the card saved nothing measurable (7.3 s of encoding either way). */
static int qcc_linear(float *y, const float *x, int M, const Lin *l) {
    if (!g_qcc.on || g_qcc.failed || M < 1 || l->m.ld || !l->gpu) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    Lin *dev = (Lin *)l;   /* the device copy is a cache inside a read-only matrix */
    if (dev->cu_off) return 0;
    const int fmt = qcc_fmt(l);
    if (fmt >= 100 && coli_cuda_block_elems(fmt) <= 0) { dev->cu_off = 1; return 0; }
    if (!dev->cu) {
        size_t fr = 0, tot = 0;
        if (!coli_cuda_mem_info(g_qcc.dev, &fr, &tot) || fr < qcc_lin_bytes(l) + ((size_t)1 << 30)) { dev->cu_off = 1; return 0; }
    }
    if (!coli_cuda_matmul((ColiCudaTensor **)&dev->cu, y, x, qi_vk_weights(l), fmt == 1 ? l->m.sc : NULL, fmt, M, l->m.K, l->m.N,
                          g_qcc.dev, 0)) {
        dev->cu_off = 1;
        return 0;
    }
    return 1;
}
static void qcc_block_mats(DitBlock *B, Lin **m) {
    m[0] = &B->q; m[1] = &B->k; m[2] = &B->v; m[3] = &B->o; m[4] = &B->gate; m[5] = &B->proj; m[6] = &B->out;
}
/* The blocks' matrices as halves for cuBLASLt's f16 GEMM, the step's products merged as the reference engine runs them
 * (dit_gemm over [q k v] and [gate up], res_ln_mod_f16, swiglu_f16): a block's q, k and v one product, gate and proj one,
 * the norms and SwiGLU writing the next product's halves themselves. Where the card holds the halves beside the int8
 * matrices with 2 GiB to spare, the module has the ops and the full attention; COLI_IMG_H16=0 keeps the chain's tiles.
 * Qwen-Image-2.1's 4096-row products on a GB10: 25 -> 89 TFLOP/s. */
static void qcc_h16_plan(Dit *d) {
    const char *e = getenv("COLI_IMG_H16");
    if ((e && *e == '0') || !cc_h16_ready() || !cc_attn_full_ready() || d->dim > 4096) return;
    size_t need = 0, fr = 0, tot = 0;
    for (int l = 0; l < d->layers; l++) {
        Lin *m[7]; qcc_block_mats(&d->B[l], m);
        for (int k = 0; k < 7; k++) {
            if (qcc_fmt(m[k]) != 1) return;
            need += (size_t)m[k]->m.N * m[k]->m.K * 2;
        }
    }
    const size_t wsb = (size_t)32 << 20;
    if (!coli_cuda_mem_info(g_qcc.dev, &fr, &tot) || fr < need + wsb + ((size_t)3 << 30)) {
        fprintf(stderr, "[CUDA] qwenimage: the matrices as halves (%.2f GB) do not fit beside the rest (%.2f GB free); the chain's own tiles\n",
                need / 1e9, fr / 1e9);
        return;
    }
    const int nm = 4 * d->layers;
    CcBuf **wh = calloc((size_t)nm, sizeof *wh);
    CcBuf *ws = cc_buf(wsb, CC_DEV);
    int ok = wh && ws;
    double t0 = now_s();
    for (int l = 0; ok && l < d->layers; l++) {
        DitBlock *B = &d->B[l];
        Lin *g[4][3] = {{&B->q, &B->k, &B->v}, {&B->o}, {&B->gate, &B->proj}, {&B->out}};
        const int ng[4] = {3, 1, 2, 1};
        for (int j = 0; ok && j < 4; j++) {
            size_t b = 0;
            for (int k = 0; k < ng[j]; k++) b += (size_t)g[j][k]->m.N * g[j][k]->m.K;
            ok = (wh[4 * l + j] = cc_buf(b * 2, CC_DEV)) != NULL && cc_begin();
            for (size_t off = 0, k = 0; ok && k < (size_t)ng[j]; off += (size_t)g[j][k]->m.N * g[j][k]->m.K, k++)
                ok = cc_h16w(qcc_tensor(g[j][k]), wh[4 * l + j], off) == 1;
            ok = ok && cc_submit(1);
        }
    }
    if (!ok) {
        if (wh) for (int i = 0; i < nm; i++) if (wh[i]) cc_free(wh[i]);
        free(wh);
        if (ws) cc_free(ws);
        fprintf(stderr, "[CUDA] qwenimage: no f16 GEMM (cuBLASLt) on this card or build; the chain's own tiles\n");
        return;
    }
    g_qcc.wh = wh; g_qcc.ws = ws;
    const char *qa = getenv("COLI_IMG_QA");
    g_qcc.qa = !(qa && *qa == '0') && d->hd == 128 && cc_qi_attn_ready();
    fprintf(stderr, "[CUDA] qwenimage: the blocks' matrices as halves for cuBLASLt's f16 GEMM, q k v and gate up merged (%.2f GB in %.1f s)\n",
            need / 1e9, now_s() - t0);
}

/* Unless COLI_CUDA=0 or COLI_CUDA_CHAIN=0: the device, whether every block and a 1024x1024 step's buffers fit
 * beside what the card has, then the weights up. Once, after the transformer loads. */
static void qcc_plan(Dit *d) {
    if (g_qcc_tried) return;
    g_qcc_tried = 1;
    const char *e = getenv("COLI_CUDA"), *ce = getenv("COLI_CUDA_CHAIN");
    if ((e && *e == '0') || (ce && *ce == '0')) return;
    int dev = 0;   /* the first visible card (CUDA_VISIBLE_DEVICES picks it) */
    if (!cc_available() || !coli_cuda_init(&dev, 1) || !cc_init(dev) || !cc_ready()) {
        fprintf(stderr, "[CUDA] qwenimage: no CUDA device or no chain in the backend; the transformer runs on the CPU\n");
        return;
    }
    g_qcc.dev = dev;
    size_t w = qcc_lin_bytes(&d->img_in) + qcc_lin_bytes(&d->proj_out);
    for (int l = 0; l < d->layers; l++) {
        Lin *m[7]; qcc_block_mats(&d->B[l], m);
        for (int k = 0; k < 7; k++) {
            if (qcc_fmt(m[k]) >= 100 && coli_cuda_block_elems(qcc_fmt(m[k])) <= 0) {
                fprintf(stderr, "[CUDA] qwenimage: the backend does not take the file's type %d; the transformer runs on the CPU\n",
                        qcc_fmt(m[k]) - 100);
                return;
            }
            w += qcc_lin_bytes(m[k]);
        }
    }
    size_t N = 4096, T = N + 256, D = d->dim, M = d->mlp;
    size_t work = 4 * (3 * N * D + 2 * N * M + (N + 2 * T) * D + 2 * (size_t)d->layers * 256 * D);
    size_t fr = 0, tot = 0;
    if (!coli_cuda_mem_info(dev, &fr, &tot) || fr < w + work + ((size_t)512 << 20)) {
        fprintf(stderr, "[CUDA] qwenimage: the transformer (%.2f GB) and a step's buffers (%.2f GB) need more than the card's "
                        "%.2f GB free; the transformer runs on the CPU\n", w / 1e9, work / 1e9, fr / 1e9);
        return;
    }
    double t0 = now_s();
    for (int l = 0; l < d->layers; l++) {
        Lin *m[7]; qcc_block_mats(&d->B[l], m);
        for (int k = 0; k < 7; k++)
            if (!qcc_tensor(m[k])) { qcc_off("the device refused a block's matrices"); return; }
    }
    if (!qcc_tensor(&d->img_in) || !qcc_tensor(&d->proj_out)) { qcc_off("the device refused img_in or proj_out"); return; }
    int H = d->hd, Lr = d->layers;
    float *nb = malloc((size_t)Lr * 2 * H * sizeof(float));
    if (!nb) return;
    for (int l = 0; l < Lr; l++) {
        memcpy(nb + (size_t)l * 2 * H, d->B[l].nq, (size_t)H * sizeof(float));
        memcpy(nb + (size_t)l * 2 * H + H, d->B[l].nk, (size_t)H * sizeof(float));
    }
    g_qcc.prm = cc_buf((size_t)Lr * 2 * H * sizeof(float), CC_DEV);
    int ok = g_qcc.prm && cc_begin() && cc_write(g_qcc.prm, 0, nb, (size_t)Lr * 2 * H * sizeof(float)) && cc_submit(1);
    free(nb);
    g_qcc.pk = calloc(Lr, sizeof(CcBuf *)); g_qcc.pv = calloc(Lr, sizeof(CcBuf *));
    g_qcc.mod = cc_buf(5 * (size_t)d->dim * sizeof(float), CC_UP);
    if (!ok || !g_qcc.pk || !g_qcc.pv || !g_qcc.mod) { qcc_off("the device refused the parameters' buffer"); return; }
    g_qcc.ok = g_qcc.on = 1;
    qcc_h16_plan(d);
    fprintf(stderr, "[CUDA] qwenimage chain: %d blocks on device %d (%.2f GB in %.1f s), %s attention\n", Lr, dev, w / 1e9,
            now_s() - t0, cc_attn_full_ready() ? "full tensor-core" : "the encoders'");
}

/* The buffers for N image rows after L prompt rows (grown, never shrunk). */
static int qcc_buffers(Dit *d, int N, int L) {
    size_t D = d->dim, M = d->mlp, C = d->in_ch, n = N, t = (size_t)L + N;
    int ok = cc_reserve(&g_qcc.x, n * D * 4, CC_DEV) && cc_reserve(&g_qcc.h, n * D * 4, CC_DEV) &&
             cc_reserve(&g_qcc.a, n * D * 4, CC_DEV) && cc_reserve(&g_qcc.g, n * M * 4, CC_DEV) &&
             cc_reserve(&g_qcc.u, n * M * 4, CC_DEV) && cc_reserve(&g_qcc.qkv, (n + 2 * t) * D * 4, CC_DEV) &&
             cc_reserve(&g_qcc.lat, n * C * 4, CC_DEV) && cc_reserve(&g_qcc.pred, n * C * 4, CC_DEV) &&
             cc_reserve(&g_qcc.predd, n * C * 4, CC_DOWN) && cc_reserve(&g_qcc.cs, n * d->hd * 4, CC_UP) &&
             cc_reserve(&g_qcc.rng, n * 2 * 4, CC_UP);
    if (ok && g_qcc.wh) {   /* the f16 step's */
        ok = cc_reserve(&g_qcc.qkv3, t * 3 * D * 4, CC_DEV) && cc_reserve(&g_qcc.gu, n * 2 * M * 4, CC_DEV) &&
             cc_reserve(&g_qcc.xh, n * (M > D ? M : D) * 2, CC_DEV) && (!g_qcc.qa || cc_reserve(&g_qcc.qkvh, (n + 2 * t) * D * 2, CC_DEV));
        if (ok && g_qcc.nreg < L) {
            free(g_qcc.rk); free(g_qcc.rv);
            g_qcc.rk = malloc((size_t)L * sizeof(CcRegion)); g_qcc.rv = malloc((size_t)L * sizeof(CcRegion));
            ok = g_qcc.rk && g_qcc.rv;
            g_qcc.nreg = ok ? L : 0;
        }
        for (int r = 0; ok && r < L; r++) {
            g_qcc.rk[r] = (CcRegion){(size_t)r * 3 * D + D, (size_t)r * D, D};
            g_qcc.rv[r] = (CcRegion){(size_t)r * 3 * D + 2 * D, (size_t)r * D, D};
        }
    }
    if (!ok) { qcc_off("the device refused a step's buffers"); return 0; }
    return 1;
}

/* The prompt's keys and values, once per prefix: the keys' heads in the device's order (qwenimage_chain.h's) */
static int qcc_prefix(Dit *d, const Prefix *p) {
    int L = p->L, D = d->dim, H = d->heads, hd = d->hd, half = hd / 2;
    float *kp = malloc((size_t)L * D * sizeof(float));
    if (!kp) return 0;
    int ok = cc_begin();
    for (int l = 0; ok && l < d->layers; l++) {
        ok = cc_reserve(&g_qcc.pk[l], (size_t)L * D * 4, CC_DEV) && cc_reserve(&g_qcc.pv[l], (size_t)L * D * 4, CC_DEV);
        for (int r = 0; ok && r < L; r++)
            for (int h = 0; h < H; h++) {
                const float *src = p->K[l] + (size_t)r * D + (size_t)h * hd;
                float *dst = kp + (size_t)r * D + (size_t)h * hd;
                for (int j = 0; j < half; j++) { dst[j] = src[2 * j]; dst[j + half] = src[2 * j + 1]; }
            }
        ok = ok && cc_write(g_qcc.pk[l], 0, kp, (size_t)L * D * 4) && cc_write(g_qcc.pv[l], 0, p->V[l], (size_t)L * D * 4) &&
             cc_submit(1) && (l + 1 == d->layers || cc_begin());
    }
    free(kp);
    if (!ok) { qcc_off(cc_lost() ? "the device was lost" : "the device refused the prompt's keys and values"); return 0; }
    g_qcc.prefix_gen = p->gen;
    return 1;
}

/* The prompt's pass through the blocks on the card (dit_prefix's, a text prompt's: no reference image), as the reference
 * engine keeps it there: x the L rows after txt_in, mod the modulation at t = 0, cs and sn the rows' rotations. Each block
 * as qcc_forward's with the prompt's rows alone and causal attention (row r over rows 0..r), its keys (rotated, in the
 * step's order) and values left in pk and pv for the steps, and copied back into p->K and p->V (keys in the CPU's order)
 * for a CPU step after. 1 done (p filled), 0 not (the CPU's pass runs). Inkling-2-Mini-like round trips, a product a
 * call with its rows going up and down, are what it saves: 1.6-1.7 s of a 512x512 picture's 2.9 s encoding on a GB10. */
static int qcc_prefix_run(Dit *d, const float *x, int L, const float *mod, const float *cs, const float *sn, Prefix *p) {
    const char *e = getenv("COLI_IMG_PREFIX_DEV");
    if ((e && *e == '0') || !g_qcc.on || g_qcc.failed || cc_lost() || L < 1) return 0;
    const int D = d->dim, H = d->heads, hd = d->hd, M = d->mlp, Lr = d->layers, half = hd / 2;
    if (hd > 128 || D > 4096 || hd % 2) return 0;
    const size_t n = (size_t)L, Df = D;
    int ok = cc_reserve(&g_qcc.px, n * Df * 4, CC_DEV) && cc_reserve(&g_qcc.ph, n * Df * 4, CC_DEV) &&
             cc_reserve(&g_qcc.pa, n * Df * 4, CC_DEV) && cc_reserve(&g_qcc.pg, n * M * 4, CC_DEV) &&
             cc_reserve(&g_qcc.pu, n * M * 4, CC_DEV) && cc_reserve(&g_qcc.pqkv, 3 * n * Df * 4, CC_DEV) &&
             cc_reserve(&g_qcc.pcs, n * hd * 4, CC_UP) && cc_reserve(&g_qcc.prng, n * 2 * 4, CC_UP) &&
             cc_reserve(&g_qcc.pmod, 5 * Df * 4, CC_UP);
    for (int l = 0; ok && l < Lr; l++)
        ok = cc_reserve(&g_qcc.pk[l], n * Df * 4, CC_DEV) && cc_reserve(&g_qcc.pv[l], n * Df * 4, CC_DEV);
    if (!ok) return 0;
    float *mv = cc_ptr(g_qcc.pmod), *pc = cc_ptr(g_qcc.pcs);
    int32_t *rg = cc_ptr(g_qcc.prng);
    for (int i = 0; i < D; i++) {
        mv[i] = 1.f + mod[i]; mv[D + i] = tanhf(mod[D + i]);
        mv[2 * D + i] = 1.f + mod[2 * D + i]; mv[3 * D + i] = tanhf(mod[3 * D + i]); mv[4 * D + i] = 1.f;
    }
    for (int r = 0; r < L; r++) {
        for (int j = 0; j < half; j++) { pc[(size_t)r * hd + 2 * j] = cs[(size_t)r * half + j]; pc[(size_t)r * hd + 2 * j + 1] = sn[(size_t)r * half + j]; }
        rg[2 * r] = 0; rg[2 * r + 1] = r;
    }
    const size_t KO = n * Df, VO = 2 * n * Df;
    CcEncNorm n1 = {0, L, D, 0, D, 0, 0, 0, D, 0, -1, 0, d->eps}, n2 = n1;
    n2.w_off = 2 * D;
    CcEw g1 = {CC_EW_GATE_ADD, L * D, D, 1, 0, 0, 0, 0, 0, 0, D, 1.f}, g2 = g1;
    g2.e_off = 3 * D;
    CcEw sw = {CC_EW_SWIGLU, L * M, M, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    CcMlaRow rq = {L * H, H, hd, hd, 1, 0, D, hd, 0, D, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
    rk.x_off = rk.y_off = (int)KO;
    CcEncAttn at = {5, L, H, hd, 0, (int)KO, (int)VO, D, 0, D, 0, 0, 0, 0, 0, 1.f / sqrtf((float)hd), 0};
    ok = cc_begin() && cc_write(g_qcc.px, 0, x, n * Df * 4);
    for (int l = 0; ok && l < Lr; l++) {
        DitBlock *B = &d->B[l];
        CcNorm nq = {L * H, hd, H, 0, D, hd, 0, D, hd, l * 2 * hd, 0, 0, d->eps, 1.f}, nk = nq;
        nk.x_off = nk.y_off = (int)KO; nk.w_off = l * 2 * hd + hd;
        ok = cc_enc_norm(g_qcc.px, NULL, g_qcc.pmod, g_qcc.ph, &n1) &&
             cc_matmul(qcc_tensor(&B->q), g_qcc.ph, 0, g_qcc.pqkv, 0, L) &&
             cc_matmul(qcc_tensor(&B->k), g_qcc.ph, 0, g_qcc.pqkv, KO, L) &&
             cc_matmul(qcc_tensor(&B->v), g_qcc.ph, 0, g_qcc.pqkv, VO, L) &&
             cc_norm(g_qcc.pqkv, g_qcc.prm, g_qcc.pqkv, &nq) && cc_norm(g_qcc.pqkv, g_qcc.prm, g_qcc.pqkv, &nk) &&
             cc_mla_rope(g_qcc.pqkv, g_qcc.pcs, g_qcc.pqkv, &rq) && cc_mla_rope(g_qcc.pqkv, g_qcc.pcs, g_qcc.pqkv, &rk) &&
             cc_copy(g_qcc.pk[l], 0, g_qcc.pqkv, KO, n * Df) && cc_copy(g_qcc.pv[l], 0, g_qcc.pqkv, VO, n * Df);
        if (!ok || l + 1 == Lr) break;   /* the last block's output is never read: only its keys and values are */
        ok = cc_enc_attn(g_qcc.pqkv, NULL, NULL, g_qcc.pa, g_qcc.prng, NULL, NULL, &at) &&
             cc_matmul(qcc_tensor(&B->o), g_qcc.pa, 0, g_qcc.ph, 0, L) &&
             cc_ew(g_qcc.px, g_qcc.px, g_qcc.ph, NULL, g_qcc.pmod, &g1) &&
             cc_enc_norm(g_qcc.px, NULL, g_qcc.pmod, g_qcc.ph, &n2) &&
             cc_matmul(qcc_tensor(&B->gate), g_qcc.ph, 0, g_qcc.pg, 0, L) &&
             cc_matmul(qcc_tensor(&B->proj), g_qcc.ph, 0, g_qcc.pu, 0, L) &&
             cc_ew(g_qcc.pg, g_qcc.pg, g_qcc.pu, NULL, NULL, &sw) &&
             cc_matmul(qcc_tensor(&B->out), g_qcc.pg, 0, g_qcc.ph, 0, L) &&
             cc_ew(g_qcc.px, g_qcc.px, g_qcc.ph, NULL, g_qcc.pmod, &g2);
    }
    ok = ok && cc_submit(1);
    if (!ok) {
        if (!cc_lost()) cc_finish();
        return 0;
    }
    /* the keys and values back for the CPU: its keys' heads in interleaved pairs (the device's are in halves) */
    float *kh = malloc(n * Df * 4);
    p->K = calloc(Lr, sizeof(float *)); p->V = calloc(Lr, sizeof(float *));
    ok = kh && p->K && p->V;
    for (int l = 0; ok && l < Lr; l++) {
        p->K[l] = fmalloc(n * Df); p->V[l] = fmalloc(n * Df);
        ok = cc_read(g_qcc.pk[l], 0, kh, n * Df * 4) && cc_read(g_qcc.pv[l], 0, p->V[l], n * Df * 4);
        for (int r = 0; ok && r < L; r++)
            for (int h = 0; h < H; h++) {
                const float *src = kh + (size_t)r * D + (size_t)h * hd;
                float *dst = p->K[l] + (size_t)r * D + (size_t)h * hd;
                for (int j = 0; j < half; j++) { dst[2 * j] = src[j]; dst[2 * j + 1] = src[j + half]; }
            }
    }
    free(kh);
    if (!ok) {
        if (p->K) for (int l = 0; l < Lr; l++) { free(p->K[l]); free(p->V[l]); }
        free(p->K); free(p->V); p->K = p->V = NULL;
        return 0;
    }
    p->L = L;
    g_qcc.prefix_gen = p->gen;   /* pk and pv hold this prefix already: qcc_prefix does not send it up again */
    return 1;
}

/* the image rows' attention: the full tensor-core one where the module has it, else the encoders' over row ranges */
static int qcc_attn(int N, int L, int H, int hd, size_t KO, size_t VO, int D) {
    const float scale = 1.f / sqrtf((float)hd);
    CcAttnFull f = {N, L + N, H, hd, 0, D, (int)KO, (int)VO, D, 0, D, scale};
    if (cc_attn_full_ready() && (hd == 64 || hd == 128) && cc_attn_full(g_qcc.qkv, g_qcc.a, &f)) { g_qcc.full_attn++; return 1; }
    if (cc_lost()) return 0;
    CcEncAttn at = {5, N, H, hd, 0, (int)KO, (int)VO, D, 0, D, 0, 0, 0, 0, 0, scale, 0};
    return cc_enc_attn(g_qcc.qkv, NULL, NULL, g_qcc.a, g_qcc.rng, NULL, NULL, &at);
}

/* One denoising step on the device: out[N][in_ch]. 0: not taken (the CPU runs it). */
static int qcc_forward(Dit *d, const Prefix *p, DitStep *s, const float *lat, float t, float *out) {
    if (!g_qcc.on || g_qcc.failed || cc_lost()) return 0;
    int N = s->N, L = p->L, D = d->dim, H = d->heads, hd = d->hd, M = d->mlp, C = d->in_ch;
    if (hd > 128 || D > 4096 || hd % 2) { qcc_off("a head or a row its ops do not take"); return 0; }
    if ((N != g_qcc.N || L != g_qcc.L) && !qcc_buffers(d, N, L)) return 0;
    g_qcc.N = N; g_qcc.L = L;
    if (g_qcc.prefix_gen != p->gen && !qcc_prefix(d, p)) return 0;
    if (g_qcc.step_gen != s->gen) {   /* the image rows' rotations and attention ranges */
        float *cs = cc_ptr(g_qcc.cs); int32_t *rg = cc_ptr(g_qcc.rng);
        for (int r = 0; r < N; r++) {
            for (int j = 0; j < hd / 2; j++) {
                cs[(size_t)r * hd + 2 * j] = s->cs[(size_t)r * (hd / 2) + j];
                cs[(size_t)r * hd + 2 * j + 1] = s->sn[(size_t)r * (hd / 2) + j];
            }
            rg[2 * r] = 0; rg[2 * r + 1] = L + N - 1;
        }
        g_qcc.step_gen = s->gen;
    }
    double t0 = now_s();
    float *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D), *mv = cc_ptr(g_qcc.mod);
    dit_modulation(d, t, mod, outs);
    for (int i = 0; i < D; i++) {   /* the CPU's own factors: (1 + scale), tanhf(gate) */
        mv[i] = 1.f + mod[i]; mv[D + i] = tanhf(mod[D + i]);
        mv[2 * D + i] = 1.f + mod[2 * D + i]; mv[3 * D + i] = tanhf(mod[3 * D + i]);
        mv[4 * D + i] = 1.f + outs[i];
    }
    free(mod); free(outs);
    if (g_qcc.wh) {   /* the f16 step, its products merged (qcc_h16_plan) */
        const size_t D3 = 3 * (size_t)D, QO = (size_t)L * D3;
        CcNorm nq = {N * H, hd, H, (int)QO, (int)D3, hd, (int)QO, (int)D3, hd, 0, 0, 0, d->eps, 1.f}, nk = nq;
        nk.x_off = nk.y_off = (int)(QO + D);
        CcMlaRow rq = {N * H, H, hd, hd, 1, (int)QO, (int)D3, hd, (int)QO, (int)D3, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
        rk.x_off = rk.y_off = (int)(QO + D);
        CcAttnFull f = {N, L + N, H, hd, (int)QO, (int)D3, D, 2 * D, (int)D3, 0, D, 1.f / sqrtf((float)hd)};
        CcEncNorm no = {0, N, D, 0, D, 0, 0, 0, D, 4 * D, -1, 0, d->eps};
        CcEw g2 = {CC_EW_GATE_ADD, N * D, D, 1, 0, 0, 0, 0, 0, 0, 3 * D, 1.f};
        int ok = cc_begin() && cc_write(g_qcc.lat, 0, lat, (size_t)N * C * 4) &&
                 cc_matmul(qcc_tensor(&d->img_in), g_qcc.lat, 0, g_qcc.x, 0, N) &&
                 cc_qi_resln(g_qcc.x, NULL, g_qcc.mod, 0, 0, g_qcc.xh, N, D, d->eps) == 1;
        for (int l = 0; ok && l < d->layers; l++) {
            CcBuf **w = g_qcc.wh + 4 * l;
            nq.w_off = l * 2 * hd; nk.w_off = l * 2 * hd + hd;
            int qa = 0;
            if (g_qcc.qa) {   /* qkv_post's halves by head, the mma attention's halves straight into o's product */
                int r = cc_h16gemm(w[0], 3 * D, D, NULL, 0, N, g_qcc.qkv3, 0, g_qcc.xh, g_qcc.ws, 1.f) == 1 ? 1 : 0;
                r = r ? cc_qi_qkvpost(g_qcc.qkv3, 0, g_qcc.pk[l], g_qcc.pv[l], g_qcc.prm, l * 2 * hd, g_qcc.cs, g_qcc.qkvh, N, L, H, d->eps) : 0;
                r = r == 1 ? cc_qi_attn(g_qcc.qkvh, g_qcc.xh, N, L, H) : r;
                if (r == -1) g_qcc.qa = 0;   /* not on this card: the step's own attention from here on */
                else { qa = 1; ok = r == 1 && cc_h16gemm(w[1], D, D, NULL, 0, N, g_qcc.h, 0, g_qcc.xh, g_qcc.ws, 1.f) == 1; }
            }
            if (!qa)
            ok = cc_h16gemm(w[0], 3 * D, D, NULL, 0, N, g_qcc.qkv3, QO, g_qcc.xh, g_qcc.ws, 1.f) == 1 &&
                 cc_copy_regions(g_qcc.qkv3, g_qcc.pk[l], g_qcc.rk, L) && cc_copy_regions(g_qcc.qkv3, g_qcc.pv[l], g_qcc.rv, L) &&
                 cc_norm(g_qcc.qkv3, g_qcc.prm, g_qcc.qkv3, &nq) && cc_norm(g_qcc.qkv3, g_qcc.prm, g_qcc.qkv3, &nk) &&
                 cc_mla_rope(g_qcc.qkv3, g_qcc.cs, g_qcc.qkv3, &rq) && cc_mla_rope(g_qcc.qkv3, g_qcc.cs, g_qcc.qkv3, &rk) &&
                 cc_attn_full(g_qcc.qkv3, g_qcc.a, &f) &&
                 cc_h16gemm(w[1], D, D, g_qcc.a, 0, N, g_qcc.h, 0, g_qcc.xh, g_qcc.ws, 1.f) == 1;
            ok = ok &&
                 cc_qi_resln(g_qcc.x, g_qcc.h, g_qcc.mod, D, 2 * D, g_qcc.xh, N, D, d->eps) == 1 &&
                 cc_h16gemm(w[2], 2 * M, D, NULL, 0, N, g_qcc.gu, 0, g_qcc.xh, g_qcc.ws, 1.f) == 1 &&
                 cc_qi_swiglu(g_qcc.gu, g_qcc.xh, N, M) == 1 &&
                 cc_h16gemm(w[3], D, M, NULL, 0, N, g_qcc.h, 0, g_qcc.xh, g_qcc.ws, 1.f) == 1 &&
                 (l + 1 < d->layers ? cc_qi_resln(g_qcc.x, g_qcc.h, g_qcc.mod, 3 * D, 0, g_qcc.xh, N, D, d->eps) == 1
                                    : cc_ew(g_qcc.x, g_qcc.x, g_qcc.h, NULL, g_qcc.mod, &g2));
            g_qcc.full_attn += ok;
        }
        ok = ok && cc_enc_norm(g_qcc.x, NULL, g_qcc.mod, g_qcc.h, &no) &&
             cc_matmul(qcc_tensor(&d->proj_out), g_qcc.h, 0, g_qcc.pred, 0, N) &&
             cc_copy(g_qcc.predd, 0, g_qcc.pred, 0, (size_t)N * C) && cc_submit(1);
        if (!ok) {
            if (!cc_lost()) cc_finish();
            qcc_off("a step failed on the device; this step and the ones after it run on the CPU");
            return 0;
        }
        memcpy(out, cc_ptr(g_qcc.predd), (size_t)N * C * 4);
        g_qcc.steps++;
        g_qcc.ms += (now_s() - t0) * 1e3;
        if (g_prof) g_t_lin += now_s() - t0;
        return 1;
    }
    size_t KO = (size_t)N * D, VO = KO + (size_t)(L + N) * D;
    CcEncNorm n1 = {0, N, D, 0, D, 0, 0, 0, D, 0, -1, 0, d->eps}, n2 = n1, no = n1;
    n2.w_off = 2 * D; no.w_off = 4 * D;
    CcEw g1 = {CC_EW_GATE_ADD, N * D, D, 1, 0, 0, 0, 0, 0, 0, D, 1.f}, g2 = g1;
    g2.e_off = 3 * D;
    CcEw sw = {CC_EW_SWIGLU, N * M, M, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    CcMlaRow rq = {N * H, H, hd, hd, 1 /* interleaved pairs to halves */, 0, D, hd, 0, D, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
    rk.x_off = rk.y_off = (int)(KO + (size_t)L * D);
    int ok = cc_begin() && cc_write(g_qcc.lat, 0, lat, (size_t)N * C * 4) &&
             cc_matmul(qcc_tensor(&d->img_in), g_qcc.lat, 0, g_qcc.x, 0, N);
    for (int l = 0; ok && l < d->layers; l++) {
        DitBlock *B = &d->B[l];
        CcNorm nq = {N * H, hd, H, 0, D, hd, 0, D, hd, l * 2 * hd, 0, 0, d->eps, 1.f}, nk = nq;
        nk.x_off = nk.y_off = (int)(KO + (size_t)L * D); nk.w_off = l * 2 * hd + hd;
        ok = cc_enc_norm(g_qcc.x, NULL, g_qcc.mod, g_qcc.h, &n1) &&
             cc_matmul(qcc_tensor(&B->q), g_qcc.h, 0, g_qcc.qkv, 0, N) &&
             cc_matmul(qcc_tensor(&B->k), g_qcc.h, 0, g_qcc.qkv, KO + (size_t)L * D, N) &&
             cc_matmul(qcc_tensor(&B->v), g_qcc.h, 0, g_qcc.qkv, VO + (size_t)L * D, N) &&
             cc_norm(g_qcc.qkv, g_qcc.prm, g_qcc.qkv, &nq) && cc_norm(g_qcc.qkv, g_qcc.prm, g_qcc.qkv, &nk) &&
             cc_mla_rope(g_qcc.qkv, g_qcc.cs, g_qcc.qkv, &rq) && cc_mla_rope(g_qcc.qkv, g_qcc.cs, g_qcc.qkv, &rk) &&
             cc_copy(g_qcc.qkv, KO, g_qcc.pk[l], 0, (size_t)L * D) && cc_copy(g_qcc.qkv, VO, g_qcc.pv[l], 0, (size_t)L * D) &&
             qcc_attn(N, L, H, hd, KO, VO, D) &&
             cc_matmul(qcc_tensor(&B->o), g_qcc.a, 0, g_qcc.h, 0, N) &&
             cc_ew(g_qcc.x, g_qcc.x, g_qcc.h, NULL, g_qcc.mod, &g1) &&
             cc_enc_norm(g_qcc.x, NULL, g_qcc.mod, g_qcc.h, &n2) &&
             cc_matmul(qcc_tensor(&B->gate), g_qcc.h, 0, g_qcc.g, 0, N) &&
             cc_matmul(qcc_tensor(&B->proj), g_qcc.h, 0, g_qcc.u, 0, N) &&
             cc_ew(g_qcc.g, g_qcc.g, g_qcc.u, NULL, NULL, &sw) &&
             cc_matmul(qcc_tensor(&B->out), g_qcc.g, 0, g_qcc.h, 0, N) &&
             cc_ew(g_qcc.x, g_qcc.x, g_qcc.h, NULL, g_qcc.mod, &g2);
    }
    ok = ok && cc_enc_norm(g_qcc.x, NULL, g_qcc.mod, g_qcc.h, &no) &&
         cc_matmul(qcc_tensor(&d->proj_out), g_qcc.h, 0, g_qcc.pred, 0, N) &&
         cc_copy(g_qcc.predd, 0, g_qcc.pred, 0, (size_t)N * C) && cc_submit(1);
    if (!ok) {
        if (!cc_lost()) cc_finish();
        qcc_off("a step failed on the device; this step and the ones after it run on the CPU");
        return 0;
    }
    memcpy(out, cc_ptr(g_qcc.predd), (size_t)N * C * 4);
    g_qcc.steps++;
    g_qcc.ms += (now_s() - t0) * 1e3;
    if (g_prof) g_t_lin += now_s() - t0;   /* the whole step: the device does not split its time */
    return 1;
}

static void qcc_report(void) {
    if (!g_qcc.ok || !g_qcc.steps) return;
    CcStats st; cc_stats(&st);
    fprintf(stderr, "[CUDA] qwenimage chain: %llu steps in %.1f s (%.2f s a step), %llu frames (%llu ops, %llu matmuls), "
                    "%llu full attentions, %.1f MiB on the device\n",
            g_qcc.steps, g_qcc.ms / 1e3, g_qcc.ms / 1e3 / (double)g_qcc.steps, st.frames, st.ops, st.matmuls,
            g_qcc.full_attn, st.dev_bytes / 1048576.0);
}
