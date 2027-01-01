/* olmoe_chain.h -- OLMoE's layers as a dense chain on the Vulkan device (vk_chain.h).
 * Included once by olmoe.c in a COLI_VULKAN build, after the CPU forward it stands in
 * for; COLI_VK_CHAIN decides (backend_vulkan.c, coli_vk_chain_decide).
 *
 * OLMoE is the qwen36 chain's Qwen3-Coder case: every layer attention and MoE, no
 * output gate, no shared expert. What runs where, per layer, for one block of rows
 * (decode: one row):
 *   device, one frame: the routed MoE output of the layer before joins the residual
 *     (x += routed, chain_ew COMBINE, as layers_forward_range adds it), the input
 *     RMSNorm, q/k/v, OLMoE's q and k RMSNorms over the whole projection (not per
 *     head), RoPE per head from a host table (the CPU's own powf/cosf/sinf), the new
 *     K/V rows into the device cache, attention, o_proj, the residual add, the
 *     post-attention RMSNorm and the router logits. Then the frame is waited for.
 *   host: the router's softmax and top-k, the routed experts (the expert tier's device
 *     batch and the CPU's share, joined in rank order: moe_routed, the code moe()
 *     runs), the K/V rows copied into the host cache (not with dev_kv, below); with PILOT, the prefetch of the
 *     next layers' experts from the residual rows, as the CPU path does it (S <= 8:
 *     the rows after attention come down with the frame, the rows after the MoE are
 *     those plus the routed sum, the same float add the device makes).
 * There is no shared expert, so nothing runs on the device while the host computes the
 * routed experts. Crossing per layer: the normalized rows (D floats a row), the router
 * logits (E a row) and the K/V rows down, the routed sum (D a row) up. The last frame
 * normalizes the last row and runs lm_head; its logits come back.
 *
 * State: OLMoE is attention only. The device holds a mirror of the host's cache per layer
 * with a watermark, kv_valid: rows [0, kv_valid) are the step's own. Where the mirror holds
 * the whole context, the device's cache is the one that counts (dev_kv): a step's K/V rows
 * stay on the device, and the host's cache holds the device's rows only up to host_kv. The
 * host's catches up when the CPU needs it: a step the chain declines first reads the rows
 * [host_kv, pos_base) down (olc_sync), and a device lost mid-step rebuilds them on the CPU
 * from the token ids every step recorded (olc_recover). COLI_VK_CHAIN_DEVKV=0 keeps the host's
 * cache canonical instead, every step's rows copied back. A step from pos_base uploads the
 * host's rows [kv_valid, pos_base) first; a CPU step lowers the watermark to its pos_base; a
 * host cache allocated anew (generate, a larger max_t) is mirrored again. Prompt-cache and
 * prefix reuse need nothing more: a reused prefix is rows below the watermark.
 * Past the device's budget (vk_kvsplit.h) each layer keeps a window of the newest
 * blocks on the device; the attention runs there and on the CPU over the older
 * positions (the host's cache) at once, merged through the softmax statistics. There the
 * host's cache stays canonical.
 *
 * The chain declines (the per-matrix path runs, the watermark lowered) for a geometry
 * outside chain_attn.comp (head dim above 256 or odd). A device lost mid-step: the KV
 * rows below pos_base are the host's (rebuilt first where only the device held them), so
 * the CPU redoes the step from the embedding rows (which the chain never overwrites) and
 * runs from there. COLI_VK_CHAIN_FAULT=n (vk_chain.c) fakes the loss at the n-th frame,
 * for tests.
 *
 * A partial chain (vk_chain.h, vkc_fit; docs/vulkan.md, "A partial chain"): when the
 * layers do not all fit the device, the chain takes layers 0..N-1 and the CPU the rest
 * and the head. olc_fit_start decides N in model_init, before any upload and before the
 * tier sizes its budget (the chain's on/off decision is taken there silently from the
 * same inputs, as olm_dho_start does, and printed after the tier as before); olc_place
 * then sets the chain up there and then, one layer at a time (a layer that fails is
 * freed whole and N stops before it), each layer's host copies dropped once it is on
 * the device when the dense weights live there only. The CPU's layers' matrices (and
 * the head's, unless the fit puts it up) are marked refused: the per-matrix path never
 * uploads them. A forward runs the N layers chunk by chunk, brings every row's residual
 * after layer N-1 back, and the caller runs layers N..L-1 and the head on the CPU over
 * all the rows. The device's layers mirror their K/V rows behind their watermarks, the
 * CPU's keep theirs on the host only; a lost device redoes the step on the CPU as
 * before (the device's rows rebuilt first, and the CPU's layers have not run that step yet). */
#include "vk_chain.h"
#include "vk_kvsplit.h"
#include "vk_dmoe.h"

/* COLI_VK_CHAIN unset on an integrated GPU with the expert tier (coli_vk_chain_decide):
 * on. Measured on a Radeon 780M with OLMoE-1B-7B (docs/vulkan.md, "OLMoE and Inkling"):
 * against the tier alone the chain decodes 17.3 tok/s to 12.8 and prefills 512 tokens
 * in 5.5 s to 6.4 (the CPU alone decodes 23.1 tok/s: its f32 trunk) */
#ifndef OLMOE_CHAIN_IGPU
#define OLMOE_CHAIN_IGPU COLI_VK_CHAIN_ON
#endif

typedef struct {
    int ok, failed;
    int lo, d;                                 /* its layers start at lo, on device d (vkc_device) */
    int n, head;                               /* layers lo..lo+n-1 on the device; lm_head there too */
    int rows;                                  /* scratch capacity in rows */
    int cap;                                   /* the host's max_t the mirrors follow */
    int dev_rows;                              /* device KV rows a layer: cap, or the split's */
    VkcKvSplit ks;                             /* the split past the device's budget (ks.on) */
    float **hostK;                             /* the host cache the mirror copies */
    VkcBuf *prm;                               /* every norm weight */
    size_t *o_in, *o_post, *o_qn, *o_kn, o_final;
    VkcBuf **kc, **vc;
    int *kv_valid;
    VkcBuf *x, *nrm, *tmp, *q, *k, *v, *ctx, *h2, *lg, *fin;
    VkcBuf *h2d, *lgd, *kvd, *outd, *xd, *xpd, *routed, *cs;
    float *host_routed, *xpost;
    unsigned long long forwards;
    double host_ms;
    VkcDmoe dm;                                /* the routed experts in the frame (vk_dmoe.h) */
    VkcBuf *kvl;                               /* their layers' K/V rows, down at the frame's end */
    int kvl_rows;                              /* kvl's rows a layer: a decode step's, or a prompt chunk's */
    int kvh, kvh_set;                          /* the mirrors in float16 (olc_kvh_want), decided at the first */
    int dev_kv;                                /* the device's KV counts: no step brings its rows down (olc_sync) */
    int host_kv;                               /* with dev_kv: the host's cache holds the device's rows below this */
    int *fed;                                  /* [cap]: the token id each position was built from (olc_recover) */
    int dk_said;                               /* the dev_kv line printed */
} OlmChain;


/* A resident f32 matrix [O x I] on the device (bf16 or f16 where that holds it exactly): the
 * copy the per-matrix path uses (matmul_res), uploaded here if it has not been yet.
 * NULL: refused (it stays so). */
static ColiVkTensor *olc_tensor(int d, void **vk, const float *w, int I, int O) {
    if (*vk == (void *)&g_vk_refused) return NULL;
    if (*vk) return (ColiVkTensor *)*vk;   /* with the dense weights on the device only, w is NULL */
    if (!w) return NULL;
    if (!coli_vk_tensor_ensure_f32((ColiVkTensor **)vk, w, I, O, d)) { *vk = &g_vk_refused; return NULL; }
    return (ColiVkTensor *)*vk;
}

/* A GGUF's matrix (OlmGx) on the device: its blocks as the file has them (100 + the ggml
 * type, the device's block formats; rows held interleaved by 16 go back to the file's
 * first). -1: no block form for its type or width. */
static int olc_gq_fmt(const OlmGx *g, int I) {
    if (!g->b) return -1;
    const int b = gq_r16_base(g->t), t = b >= 0 ? b : g->t, be = coli_vk_block_elems(100 + t);
    return be > 0 && I % be == 0 ? 100 + t : -1;
}
static ColiVkTensor *olc_gq_tensor(int d, void **vk, const OlmGx *g, int I, int O) {
    if (*vk == (void *)&g_vk_refused) return NULL;
    if (*vk) return (ColiVkTensor *)*vk;
    const int f = olc_gq_fmt(g, I), b = gq_r16_base(g->t);
    uint8_t *rows = NULL;
    if (f < 0 || (b >= 0 && (O % 16 || !(rows = malloc((size_t)gq_row_bytes(f - 100, I) * (size_t)O))))) {
        *vk = &g_vk_refused; return NULL;
    }
    if (rows) gq_r16_unpack(g->t, rows, g->b, O, I);
    const void *src = rows ? (const void *)rows : (const void *)g->b;
    int ok = d ? coli_vk_tensor_ensure2((ColiVkTensor **)vk, src, NULL, f, I, O, 0)
               : coli_vk_tensor_ensure((ColiVkTensor **)vk, src, NULL, f, I, O, 0);
    free(rows);
    if (!ok) { *vk = &g_vk_refused; return NULL; }
    return (ColiVkTensor *)*vk;
}
/* olc_tensor, or a GGUF's (g->b set) as its blocks */
static ColiVkTensor *olc_mat(int d, void **vk, const float *w, const OlmGx *g, int I, int O) {
    return g && g->b ? olc_gq_tensor(d, vk, g, I, O) : olc_tensor(d, vk, w, I, O);
}

static VkcFit g_olc_fit;      /* the partial chain's fit (olc_fit_start); g_olc_fit_on (olmoe.c): it ran */
/* The layers after the primary's on COLI_VK_DEV2's device (docs/vulkan.md, "Layers on two
 * devices"): a second chain from layer g_olc_fit.n, its own fit on that device's memory.
 * A forward runs the primary's layers, brings the residual rows back and runs these; the
 * CPU runs what is left. */
static VkcFit g_olc_fit2;
static int g_olc_fit2_on;
static OlmChain *olc_of(Model *m, int d) { return (OlmChain *)(d ? m->vkchain2 : m->vkchain); }
static const char *olc_name(const OlmChain *ch) { return ch && ch->d ? "olmoe dev2" : "olmoe"; }
static size_t olm_dho_layer(Model *m, int i);   /* olmoe.c: layer i's host copies given back */

static int olc_geometry_ok(const Cfg *c) {
    return !(c->head_dim > 256 || (c->head_dim & 1) || c->head_dim * c->n_heads != c->hidden);
}
/* Layer i stays on the CPU for good: its device copies freed (after every frame that may
 * read them) and marked refused, so the per-matrix path never uploads them; its K/V
 * mirror, if the chain made one, goes too. */
static void olc_layer_cpu(OlmChain *ch, Model *m, int i) {
    if (vkc_ready()) vkc_finish();
    Layer *l = &m->L[i];
    void **vk[] = {&l->vk_q, &l->vk_k, &l->vk_v, &l->vk_o, &l->vk_gate};
    for (size_t k = 0; k < sizeof vk / sizeof *vk; k++) {
        if (*vk[k] && *vk[k] != (void *)&g_vk_refused) coli_vk_tensor_free((ColiVkTensor *)*vk[k]);
        *vk[k] = &g_vk_refused;
    }
    if (ch && ch->kc) { vkc_free(ch->kc[i]); vkc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL; }
}

/* The chain on the device: the parameter arena of its layers, then layer after layer
 * (each whole; its host copies dropped once it is there when the dense weights live on
 * the device only), then the head when the fit puts it up. With the fit (olc_fit_start)
 * it runs in model_init, before the tier sizes its budget; a layer that does not reach
 * the device is freed whole and the chain keeps the layers before it. NULL = the chain
 * cannot run. */
/* d = 1: the second device's chain, its layers from g_olc_fit.n on (device d current). */
static OlmChain *olc_setup_dev(Model *m, int d) {
    OlmChain *ch = olc_of(m, d);
    if (ch) return ch->ok ? ch : NULL;
    if (d && !g_olc_fit2_on) return NULL;
    ch = (OlmChain *)calloc(1, sizeof *ch);
    if (!ch) return NULL;
    if (d) m->vkchain2 = ch; else m->vkchain = ch;
    ch->d = d;
    ch->dm.big = 1;   /* a prompt chunk's routed experts in the frame too (vk_dmoe.h's grouped GEMMs) */
    const char *nm = olc_name(ch);
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, E = c->n_experts;
    if (!olc_geometry_ok(c)) {
        fprintf(stderr, "[VK] olmoe chain: a geometry its shaders do not take (head dim %d, %d heads, hidden %d); per-matrix path\n",
                c->head_dim, c->n_heads, D);
        return NULL;
    }
    VkcFit *fit = d ? &g_olc_fit2 : g_olc_fit_on ? &g_olc_fit : NULL;
    int lo = d ? g_olc_fit.n : 0, n = fit ? fit->n : L;
    ch->lo = lo;
    ch->o_in = calloc(L, sizeof(size_t)); ch->o_post = calloc(L, sizeof(size_t));
    ch->o_qn = calloc(L, sizeof(size_t)); ch->o_kn = calloc(L, sizeof(size_t));
    ch->kc = calloc(L, sizeof(void *)); ch->vc = calloc(L, sizeof(void *));
    ch->kv_valid = calloc(L, sizeof(int));
    if (!ch->o_in || !ch->o_post || !ch->o_qn || !ch->o_kn || !ch->kc || !ch->vc || !ch->kv_valid) return NULL;
    /* the parameter arena of the n layers: offsets, then one upload */
    size_t np = 0;
    for (int i = lo; i < lo + n; i++) {
        ch->o_in[i] = np; np += D; ch->o_post[i] = np; np += D;
        ch->o_qn[i] = np; np += D; ch->o_kn[i] = np; np += D;
    }
    ch->o_final = np; np += D;
    float *arena = calloc(np, sizeof(float));
    if (!arena) return NULL;
    for (int i = lo; i < lo + n; i++) {
        Layer *l = &m->L[i];
        memcpy(arena + ch->o_in[i], l->in_ln, D * sizeof(float));
        memcpy(arena + ch->o_post[i], l->post_ln, D * sizeof(float));
        memcpy(arena + ch->o_qn[i], l->qn, D * sizeof(float));
        memcpy(arena + ch->o_kn[i], l->kn, D * sizeof(float));
    }
    memcpy(arena + ch->o_final, m->final_norm, D * sizeof(float));
    ch->prm = vkc_buf(np * sizeof(float), VKC_DEV);
    int ok = ch->prm && vkc_begin() && vkc_write(ch->prm, 0, arena, np * sizeof(float)) && vkc_submit(1);
    free(arena);
    if (!ok && !fit) return NULL;
    /* the layers: the device copies the per-matrix path uses (matmul_res); a layer that
     * does not get there whole is freed and the chain stops before it */
    int placed = 0;
    for (int i = lo; i < lo + n && ok; i++) {
        Layer *l = &m->L[i];
        int lok = olc_mat(d, &l->vk_q, l->q, &l->gq, D, D) && olc_mat(d, &l->vk_k, l->k, &l->gk, D, D) &&
                  olc_mat(d, &l->vk_v, l->v, &l->gv, D, D) && olc_mat(d, &l->vk_o, l->o, &l->go, D, D) &&
                  olc_mat(d, &l->vk_gate, l->gate, &l->ggate, D, E);
        if (!lok) {
            if (!fit) { fprintf(stderr, "[VK] olmoe chain: a matrix did not reach the device; per-matrix path\n"); return NULL; }
            for (int j = i; j < lo + n; j++) olc_layer_cpu(ch, m, j);
            vkc_fit_shrink(nm, fit, i - lo, vkc_lost() ? "the device was lost" : "an upload was refused");
            break;
        }
        /* the layer is there whole: its host copies go (the second device's only where the
         * chain runs every step: with prompts only, decode reads them on the CPU) */
        if (coli_vk_dense_device_only() && (!d || g_vk_chain == COLI_VK_CHAIN_ON)) olm_dho_layer(m, i);
        if (fit) vkc_fit_mark(fit, i - lo);
        placed = i + 1 - lo;
    }
    if (!ok) {   /* the parameter buffer was refused: no layer is placed */
        for (int i = lo; i < lo + n; i++) olc_layer_cpu(ch, m, i);
        vkc_fit_shrink(nm, fit, 0, vkc_lost() ? "the device was lost" : "its parameter buffer was refused");
    }
    ch->n = placed;
    if (!placed) {   /* nothing of the chain stays: its arena, blocks and frames go */
        vkc_free(ch->prm); ch->prm = NULL;
        if (!m->vk_lm_head && (d || !g_olc_fit2_on || !g_olc_fit2.tail)) m->vk_lm_head = &g_vk_refused;
        if (!d) g_vk_chain = 0;   /* the second device's failing: the primary's chain stands, the CPU runs the rest */
        vkc_shutdown();
    }
    if (fit) vkc_fit_placed(nm, fit);
    if (!placed) return NULL;
    /* the head: with every layer, and room for it (the fit's tail), on the chain that ends
     * at the last layer */
    ch->head = lo + placed == L && (!fit || fit->tail) && olc_mat(d, &m->vk_lm_head, m->lm_head, &m->ghead, D, c->vocab);
    if (!ch->head) {
        if (fit) fit->tail = 0;
        /* the second device's chain may still take it (it is set up after this one) */
        if (!m->vk_lm_head && (d || !g_olc_fit2_on || !g_olc_fit2.tail)) m->vk_lm_head = &g_vk_refused;
    } else if (coli_vk_dense_device_only() && !d) olm_dho_layer(m, -1);
    ch->ok = 1;
    if (d) fprintf(stderr, "[VK] olmoe chain: layers %d..%d on the second device%s, %.1f MiB of parameters\n", lo,
                   lo + placed - 1, ch->head ? ", the head too" : "", np * 4 / 1048576.0);
    else fprintf(stderr, "[VK] olmoe chain: %d layers on the device%s, %.1f MiB of parameters\n", placed,
                 ch->head ? "" : ", the head on the CPU", np * 4 / 1048576.0);
    return ch;
}
static OlmChain *olc_setup(Model *m) { return olc_setup_dev(m, 0); }

/* olc_res counts instead of reserving while g_olc_count >= 0 (the chunk's sizing), and
 * adds each buffer's device bytes to *g_olc_fitsum while it is set (the fit) */
static long long g_olc_count = -1;
static size_t *g_olc_fitsum;
static int olc_res(VkcBuf **b, size_t floats, int kind) {
    if (g_olc_fitsum) { *g_olc_fitsum += vkc_fit_buf((floats ? floats : 1) * sizeof(float)); return 1; }
    if (g_olc_count >= 0) { g_olc_count += (long long)(floats ? floats : 1) * (long long)sizeof(float); return 1; }
    return vkc_reserve(b, (floats ? floats : 1) * sizeof(float), kind);
}
static int olc_bufs(OlmChain *ch, Model *m, int rows);

/* ---- the fit: how many layers the chain places (vk_chain.h, vkc_fit) -------------- */
/* In model_init, before olm_dho_start and the tier: the chain decided as olm_dho_start
 * and olc_start decide it (silently: olc_start prints it after the tier), its pipelines
 * up, and N from each layer's bytes (q, k, v, o and the router as the device will hold
 * them, bf16 or f16 where exact, the K/V mirror at the split's floor of three blocks, its share
 * of the parameter arena), the fixed bytes (one prompt chunk's scratch from the
 * reservations themselves, its rows' read-back, PILOT's) and lm_head as the tail. The CPU's layers and (unless the fit puts
 * it up) the head are marked refused. N = 0: the chain off, its blocks released. Not run
 * for a geometry the shaders do not take (the chain declines at its first forward, as
 * before). */
static void olc_fit_start(Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, E = c->n_experts, H = c->n_heads, hd = c->head_dim;
    if (!g_vk_ready || !olc_geometry_ok(c)) return;
    if (!coli_vk_chain_decide(NULL, vkt_wanted() && E > 0, OLMOE_CHAIN_IGPU)) return;
    size_t *per = calloc((size_t)L, sizeof *per), *mat = calloc((size_t)L, sizeof *mat);
    if (!per || !mat) { free(per); free(mat); return; }
    const char *e = getenv("COLI_VK_KV_BLOCK");
    int B = e && *e ? atoi(e) : 64;
    if (B < 1) B = 1;
    for (int i = 0; i < L; i++) {
        const Layer *l = &m->L[i];
        const float *w[5] = {l->q, l->k, l->v, l->o, l->gate};
        const OlmGx *g[5] = {&l->gq, &l->gk, &l->gv, &l->go, &l->ggate};
        for (int j = 0; j < 5; j++) {
            int O = j < 4 ? D : E, f = g[j]->b ? olc_gq_fmt(g[j], D) : w[j] ? coli_vk_f32_fmt(w[j], (size_t)D * O) : 10;
            if (f < 0) f = 10;   /* no block form: the layer will not place (olc_gq_tensor refuses it) */
            per[i] += vkc_fit_tensor(f, D, O, 0); mat[i] += coli_vk_tensor_payload(f, D, O, 0);
        }
        per[i] += 2 * vkc_fit_buf((size_t)H * 3 * B * hd * sizeof(float)) + 4 * (size_t)D * sizeof(float);
    }
    OlmChain cnt; memset(&cnt, 0, sizeof cnt);
    int rows = vkc_fit_rows(256);
    size_t fixed = vkc_fit_buf((size_t)D * sizeof(float)) + vkc_fit_buf(4);
    g_olc_fitsum = &fixed;
    olc_bufs(&cnt, m, rows);
    olc_res(&cnt.xd, (size_t)rows * D, VKC_DOWN);
    if (g_pilot) olc_res(&cnt.xpd, (size_t)rows * D, VKC_DOWN);
    g_olc_fitsum = NULL;
    size_t tail = m->lm_head ? vkc_fit_tensor(coli_vk_f32_fmt(m->lm_head, (size_t)D * c->vocab), D, c->vocab, 0)
                : olc_gq_fmt(&m->ghead, D) >= 0 ? vkc_fit_tensor(olc_gq_fmt(&m->ghead, D), D, c->vocab, 0) : 0;
    int n = vkc_fit("olmoe", L, per, mat, fixed, tail, &g_olc_fit);
    /* the chain's pipelines now, after the fit read the free memory */
    if (n > 0 && !vkc_init()) { free(per); free(mat); return; }   /* no chain after all (olc_start finds it so too): no fit */
    g_olc_fit_on = 1;
    /* the layers the primary leaves, on COLI_VK_DEV2's device: a fit of its own from layer
     * n, with that device's free memory (the tier there sizes itself after the placement) */
    int n2 = 0;
    if (n > 0 && n < L && vkc_dev2_wanted() && getenv("COLI_VK_DEV2") && coli_vk_dev2_open_env()) {
        vkc_device(1);
        n2 = vkc_fit("olmoe dev2", L - n, per + n, mat + n, fixed, tail, &g_olc_fit2);
        if (n2 > 0 && !vkc_init()) {
            fprintf(stderr, "[VK] olmoe chain: the second device's pipelines did not come up; its layers stay on the CPU\n");
            n2 = 0;
        }
        g_olc_fit2_on = n2 > 0;
        if (!g_olc_fit2_on) g_olc_fit2.tail = 0;
        vkc_device(0);
    }
    free(per); free(mat);
    for (int i = n + n2; i < L; i++) olc_layer_cpu(NULL, m, i);
    if (!g_olc_fit.tail && !g_olc_fit2.tail && !m->vk_lm_head) m->vk_lm_head = &g_vk_refused;
    if (n == 0) vkc_fit_placed("olmoe", &g_olc_fit);   /* the chain off: nothing of it on the device */
}
/* The pipelines vk_chain.c makes at first use, made now, before the tier fills the device
 * (vkc_prewarm): the routed experts' (a decode step's, and a prompt chunk's grouped GEMMs) and the
 * attention on the matrix units. */
static void olc_prewarm(Model *m) {
    Cfg *c = &m->c;
    if (c->n_experts <= 0) return;
    VkcPrewarm pw = {.moe = 1, .ex_ours = 1, .attn_hd = c->head_dim, .attn_gq = 1};
    pw.moe_d = c->hidden; pw.moe_i = c->inter;
    if (!m->gx) pw.moe_fmts = 1u << 1;   /* the tier's int8 rows (olmoe_vk_tier_start) */
    vkc_prewarm(&pw);
}
/* After the dense-host decision, before the tier: the chain's N layers (and the head) on
 * the device now, so the tier sizes its budget from what is left. */
static void olc_place(Model *m) {
    if (!g_olc_fit_on || !g_olc_fit.n) return;
    OlmChain *ch = olc_setup(m);
    if (ch) olc_prewarm(m);
    if (!g_olc_fit2_on) return;
    int lo = g_olc_fit.n, n2 = g_olc_fit2.n;
    vkc_device(1);
    if (!ch || ch->n < lo) {
        /* the primary placed fewer layers than its fit: the second device's would not follow
         * them, so they go to the CPU too */
        fprintf(stderr, "[VK] olmoe chain: the primary device stopped before layer %d; layers %d..%d stay on the CPU, "
                        "not on the second device\n", lo, lo, lo + n2 - 1);
        for (int i = lo; i < lo + n2; i++) olc_layer_cpu(NULL, m, i);
        if (g_olc_fit2.tail && !m->vk_lm_head) m->vk_lm_head = &g_vk_refused;
        g_olc_fit2_on = 0;
        vkc_shutdown();
    } else olc_setup_dev(m, 1);
    vkc_device(0);
}
/* Prompt rows per chunk (vkc_chunk_rows): the chain's scratch a row, counted from the
 * reservations, the routed experts' outputs (the tier's rows, the CPU's contributions,
 * and the host's sum), and on the primary device the K/V rows of every layer that runs
 * its experts in the frame (kvl, held until the frame ends). */
static int olc_chunk_rows(OlmChain *ch, Model *m) {
    g_olc_count = 0; olc_bufs(ch, m, 1); long long b1 = g_olc_count;
    g_olc_count = 0; olc_bufs(ch, m, 2); long long b2 = g_olc_count;
    g_olc_count = -1;
    size_t row = (size_t)(b2 - b1) + (size_t)(2 * m->c.topk + 2) * m->c.hidden * sizeof(float);
    if (ch->ks.on) row += (long long)m->c.n_heads * (4 * m->c.head_dim + 6) * sizeof(float);
    if (!ch->d && !ch->dev_kv) row += (size_t)ch->n * 2 * m->c.hidden * sizeof(float);   /* kvl */
    return vkc_chunk_rows(olc_name(ch), row);
}
/* the scratch buffers for `rows` rows */
static int olc_bufs(OlmChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, hd = c->head_dim;
    size_t r = (size_t)rows;
    return olc_res(&ch->x, r * D, VKC_DEV) && olc_res(&ch->nrm, r * D, VKC_DEV) && olc_res(&ch->tmp, r * D, VKC_DEV) &&
             olc_res(&ch->q, r * D, VKC_DEV) && olc_res(&ch->k, r * D, VKC_DEV) && olc_res(&ch->v, r * D, VKC_DEV) &&
             olc_res(&ch->ctx, r * D, VKC_DEV) && olc_res(&ch->h2, r * D, VKC_DEV) && olc_res(&ch->lg, r * E, VKC_DEV) &&
             olc_res(&ch->fin, D, VKC_DEV) &&
             olc_res(&ch->h2d, r * D, VKC_DOWN) && olc_res(&ch->lgd, r * E, VKC_DOWN) &&
             (ch->dev_kv || olc_res(&ch->kvd, 2 * r * D, VKC_DOWN)) &&
             olc_res(&ch->outd, c->vocab, VKC_DOWN) && olc_res(&ch->routed, r * D, VKC_UP) && olc_res(&ch->cs, r * hd, VKC_UP);
}
/* The mirrors in float16 where the host's cache holds float16's values (olm_kv16) and the
 * device reads such a cache (vkc_kvh_ready): half a decode step's reads, every attention path
 * giving a float32 mirror's bits. While the mirror does not split (the split's attention
 * reads float32: olc_mirror goes back to it). RTX PRO 4000, one layer's attention after 1280
 * positions: 61.5 -> 35.4 us. COLI_VK_KV16=0 keeps float32. */
static int olc_kvh_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_KV16"); on = !(e && *e == '0'); }
    return on && olm_kv16() && vkc_kvh_ready();
}
/* n of the host's K or V values from src into a mirror at element at: a float16 mirror takes
 * them as halves (float16's values: exact; at and n even) */
static int olc_kv_up(const OlmChain *ch, VkcBuf *dst, size_t at, const float *src, size_t n) {
    if (!ch->kvh) return vkc_write(dst, at, src, n * sizeof(float));
    uint16_t *h = malloc(n * sizeof(uint16_t));
    if (!h) return 0;
    kv16_pack(h, src, (int64_t)n);
    int ok = vkc_write(dst, at / 2, h, n * sizeof(uint16_t));   /* copied into the frame's staging here */
    free(h);
    return ok;
}
/* a K or V row down from the device into the host's cache: a float16 mirror's step rounded
 * its rows on the way into the mirror only, so the host's copy rounds them alike */
static inline void olc_kv_row(const OlmChain *ch, float *dst, const float *src, int hd) {
    memcpy(dst, src, hd * sizeof(float));
    if (ch->kvh) kv16_round(dst, hd);
}
/* COLI_VK_CHAIN_DEVKV=0: the host's cache stays canonical, every step's K/V rows copied back */
static int olc_devkv_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_CHAIN_DEVKV"); on = !(e && *e == '0'); }
    return on;
}
/* Plan and allocate the KV mirror before sizing a prompt chunk. */
static int olc_mirror(OlmChain *ch, Model *m) {
    Cfg *c = &m->c; int H = c->n_heads, hd = c->head_dim;
    if (ch->cap != m->max_t || ch->hostK != m->K) {   /* the host cache is new: mirror it again (whole, or split) */
        if (!ch->kvh_set) {
            ch->kvh = !ch->d && olc_kvh_want(); ch->kvh_set = 1;
            if (ch->kvh) fprintf(stderr, "[VK] %s chain: KV mirror in float16 (the host's values; COLI_VK_KV16=0 keeps float32)\n", olc_name(ch));
        }
        size_t es = ch->kvh ? sizeof(uint16_t) : sizeof(float), row = (size_t)H * hd * 2 * es, held = 0;
        for (int i = ch->lo; i < ch->lo + ch->n; i++) if (ch->kc[i]) held += vkc_bytes(ch->kc[i]) + vkc_bytes(ch->vc[i]);
        int plan = vkc_kv_plan(&ch->ks, olc_name(ch), ch->n, row, m->max_t, 1, 0, held);
        if (plan && ch->ks.on && ch->kvh) {   /* the split reads float32: the mirrors go back to it, planned again */
            fprintf(stderr, "[VK] %s chain: the KV mirror splits past the device's budget: float32 from here on\n", olc_name(ch));
            vkc_kv_free(&ch->ks); ch->kvh = 0; es = sizeof(float); row *= 2;
            plan = vkc_kv_plan(&ch->ks, olc_name(ch), ch->n, row, m->max_t, 1, 0, held);
        }
        if (!plan) { ch->cap = 0; ch->hostK = NULL; return 0; }
        ch->dev_rows = ch->ks.on ? ch->ks.rows : m->max_t;
        /* the device's cache counts where it holds the whole context; the split's CPU part reads
         * the host's older rows, so there the host's stays canonical */
        int dk = !ch->ks.on && olc_devkv_want();
        int *fd = dk ? realloc(ch->fed, (size_t)m->max_t * sizeof(int)) : NULL;
        if (fd) ch->fed = fd;
        if (dk && !fd) dk = 0;
        ch->dev_kv = 0; ch->host_kv = 0;   /* set below once the mirror is whole */
        for (int i = ch->lo; i < ch->lo + ch->n; i++) {
            vkc_free(ch->kc[i]); vkc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL;
            ch->kv_valid[i] = 0;
            ch->kc[i] = vkc_buf((size_t)H * ch->dev_rows * hd * es, VKC_DEV);
            ch->vc[i] = vkc_buf((size_t)H * ch->dev_rows * hd * es, VKC_DEV);
            if (!ch->kc[i] || !ch->vc[i]) { ch->cap = 0; ch->hostK = NULL; return 0; }
        }
        ch->cap = m->max_t; ch->hostK = m->K;
        if (dk && !ch->dk_said) {
            fprintf(stderr, "[VK] %s chain: the device's KV cache counts: no step brings its rows down, the host's "
                            "catches up when the CPU needs it (COLI_VK_CHAIN_DEVKV=0 copies them back)\n", olc_name(ch));
            ch->dk_said = 1;
        }
        ch->dev_kv = dk;
    }
    return 1;
}

/* scratch for `rows` rows, and the KV mirrors at the host's capacity */
static int olc_scratch(OlmChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int D = c->hidden, H = c->n_heads, hd = c->head_dim;
    size_t r = (size_t)rows;
    if (!olc_bufs(ch, m, rows)) return 0;
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, r * D * sizeof(float)), *xp = hr ? realloc(ch->xpost, r * D * sizeof(float)) : NULL;
        if (hr) ch->host_routed = hr;
        if (!hr || !xp) return 0;
        ch->xpost = xp; ch->rows = rows;
    }
    if (ch->ks.on && !vkc_kv_parts(&ch->ks, r * H * (hd + 2))) return 0;
    return 1;
}

/* A CPU step from pos_base: the rows it writes into the host cache are not the device's. */
static void olc_cpu_one(OlmChain *ch, int pos_base) {
    if (!ch || !ch->ok) return;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) {   /* the split indexes its own layers from 0 */
        if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
        vkc_kv_lower(&ch->ks, i - ch->lo, pos_base);
    }
}
static void olc_cpu_step(Model *m, int pos_base) {
    for (int d = 0; d < 2; d++) olc_cpu_one(olc_of(m, d), pos_base);
}
/* Every step's token ids, whoever runs it: olc_recover rebuilds the host's rows from them */
static void olc_fed(Model *m, const int *ids, int pos_base, int S) {
    for (int d = 0; d < 2; d++) {
        OlmChain *ch = olc_of(m, d);
        if (ch && ch->dev_kv && ch->fed && pos_base >= 0 && pos_base + S <= ch->cap) memcpy(ch->fed + pos_base, ids, (size_t)S * sizeof(int));
    }
}
/* The host's cache up to pos_base from the device's rows, for the CPU (a step the chain
 * declines, the device alive): the chain's layers' rows [host_kv, pos_base) read down, a
 * frame a layer and up to 32 MiB of rows. 1: the host's cache holds them (or nothing was
 * missing); 0: they could not be read. */
static int olc_sync(OlmChain *ch, Model *m, int pos_base) {
    if (!ch || !ch->dev_kv || !ch->cap) return 1;
    Cfg *c = &m->c; int H = c->n_heads, hd = c->head_dim;
    int t1 = pos_base;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) if (ch->kv_valid[i] < t1) t1 = ch->kv_valid[i];
    if (ch->host_kv >= t1) return 1;
    size_t es = ch->kvh ? sizeof(uint16_t) : sizeof(float), per = (size_t)32 << 20;
    int P = (int)(per / (2 * (size_t)H * hd * es)); if (P < 1) P = 1;
    int was = vkc_device(ch->d), ok = vkc_ready();
    VkcBuf *dn = NULL;
    for (int t0 = ch->host_kv; t0 < t1 && ok; t0 += P) {
        int rn = t1 - t0 < P ? t1 - t0 : P;
        size_t cnt = (size_t)rn * hd, f = ch->kvh ? cnt / 2 : cnt;   /* a head's rows, in floats of the buffers */
        ok = olc_res(&dn, 2 * (size_t)H * f, VKC_DOWN);
        for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {
            ok = vkc_begin();
            for (int h = 0; h < H && ok; h++) {
                size_t off = ((size_t)h * ch->dev_rows + t0) * hd, at = ch->kvh ? off / 2 : off;
                ok = vkc_copy(dn, (size_t)h * f, ch->kc[i], at, f) && vkc_copy(dn, ((size_t)H + h) * f, ch->vc[i], at, f);
            }
            ok = ok && vkc_submit(1);
            for (int h = 0; h < H && ok; h++) {
                size_t hoff = ((size_t)h * m->max_t + t0) * hd;
                const char *k = (const char *)vkc_ptr(dn) + (size_t)h * f * 4, *v = (const char *)vkc_ptr(dn) + ((size_t)H + h) * f * 4;
                if (ch->kvh) { kv16_unpack(m->K[i] + hoff, (const uint16_t *)k, (int64_t)cnt); kv16_unpack(m->V[i] + hoff, (const uint16_t *)v, (int64_t)cnt); }
                else { memcpy(m->K[i] + hoff, k, cnt * sizeof(float)); memcpy(m->V[i] + hoff, v, cnt * sizeof(float)); }
            }
        }
        if (ok) ch->host_kv = t0 + rn;
    }
    vkc_free(dn);
    vkc_device(was);
    return ok;
}
/* The host's cache below pos_base rebuilt on the CPU (a device lost with its rows): the token
 * ids of the positions from the lowest host_kv run through every layer again (the rows below
 * it are the host's already). */
static void olc_recover(Model *m, int pos_base) {
    OlmChain *ch = NULL; int t0 = pos_base;
    for (int d = 0; d < 2; d++) {
        OlmChain *c2 = olc_of(m, d);
        if (c2 && c2->dev_kv && c2->fed && c2->host_kv < t0) { t0 = c2->host_kv; ch = c2; }
    }
    if (!ch) return;
    Cfg *c = &m->c; int D = c->hidden, n = pos_base - t0;
    fprintf(stderr, "[VK] olmoe chain: rebuilding the KV of positions %d..%d on the CPU\n", t0, pos_base - 1);
    float *x = falloc((int64_t)n * D);
    for (int s = 0; s < n; s++) olm_embed_row(m, ch->fed[t0 + s], x + (int64_t)s * D);
    layers_forward_range(m, x, n, t0, 0, c->n_layers, 0);
    free(x);
    for (int d = 0; d < 2; d++) { OlmChain *c2 = olc_of(m, d); if (c2 && c2->dev_kv && c2->host_kv < pos_base) c2->host_kv = pos_base; }
}
/* Before the CPU runs a step of S rows from pos_base (the chain declined it, or its device was
 * lost): the host's cache below pos_base, read down from a live device, else rebuilt on the
 * CPU; the step then writes the host's rows up to pos_base + S. */
static void olc_host_kv(Model *m, int pos_base, int S) {
    int need = 0;
    for (int d = 0; d < 2; d++) {
        OlmChain *ch = olc_of(m, d);
        if (!ch || !ch->dev_kv) continue;
        int was = vkc_device(ch->d), live = vkc_ready();
        vkc_device(was);
        if (!live || !olc_sync(ch, m, pos_base)) need = 1;
    }
    if (need) olc_recover(m, pos_base);
    for (int d = 0; d < 2; d++) { OlmChain *ch = olc_of(m, d); if (ch && ch->dev_kv) ch->host_kv = pos_base + S; }
}
/* A parked conversation (park.h): before it is kept apart, every row of the len it holds in
 * the host's cache; after it is back, the host's rows are the canonical ones below len (its
 * first rows came back there), every mirror goes up again from the host, and the record of
 * the steps' ids is the conversation's. */
static void olc_host_all(Model *m, int len) { olc_host_kv(m, len, 0); }
static void olc_host_wrote(Model *m, const int *ids, int len) {
    for (int d = 0; d < 2; d++) {
        OlmChain *ch = olc_of(m, d);
        if (!ch || !ch->ok) continue;
        olc_cpu_one(ch, 0);
        if (ch->dev_kv) {
            ch->host_kv = len;
            if (ch->fed && len <= ch->cap) memcpy(ch->fed, ids, (size_t)len * sizeof(int));
        }
    }
}
/* Record the uploads that make the device cache the host's below pos_base, for a step
 * of n rows (the split places its window). */
static int olc_push_kv(OlmChain *ch, Model *m, int pos_base, int n_rows) {
    Cfg *c = &m->c; int hd = c->head_dim, ok = 1;
    for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {
        if (ch->ks.on) {
            VkcKvPart pt[2] = {{c->n_heads, hd, m->K[i], (size_t)m->max_t * hd, ch->kc[i], 0, 0},
                               {c->n_heads, hd, m->V[i], (size_t)m->max_t * hd, ch->vc[i], 0, 0}};
            vkc_kv_place(&ch->ks, i - ch->lo, pos_base, n_rows);
            ok = vkc_kv_push(&ch->ks, i - ch->lo, pt, 2, pos_base);
            ch->kv_valid[i] = pos_base;
            continue;
        }
        if (ch->kv_valid[i] >= pos_base) continue;
        int t0 = ch->kv_valid[i], n = pos_base - t0;
        for (int h = 0; h < c->n_heads && ok; h++) {
            size_t off = ((size_t)h * m->max_t + t0) * hd;
            ok = olc_kv_up(ch, ch->kc[i], off, m->K[i] + off, (size_t)n * hd) &&
                 olc_kv_up(ch, ch->vc[i], off, m->V[i] + off, (size_t)n * hd);
        }
        ch->kv_valid[i] = pos_base;
    }
    return ok;
}

/* One layer's attention for n rows from pb: nrm in, the o_proj rows in tmp; the new K
 * rows down into kv at ko, the V rows at ko + kvs (kv NULL: they stay on the device). */
static int olc_attention(OlmChain *ch, Model *m, Layer *l, int i, int n, int pb, VkcBuf *kv, size_t ko, size_t kvs) {
    Cfg *c = &m->c;
    int D = c->hidden, H = c->n_heads, hd = c->head_dim, half = hd / 2;
    int ok = vkc_matmul((ColiVkTensor *)l->vk_q, ch->nrm, 0, ch->q, 0, n) &&
             vkc_matmul((ColiVkTensor *)l->vk_k, ch->nrm, 0, ch->k, 0, n) &&
             vkc_matmul((ColiVkTensor *)l->vk_v, ch->nrm, 0, ch->v, 0, n);
    /* q and k normalized over the whole projection, then RoPE per head */
    VkcNorm qn = {n, D, 1, 0, D, D, 0, D, D, (int)ch->o_qn[i], 0, 0, c->eps, 1.f};
    VkcNorm kn = {n, D, 1, 0, D, D, 0, D, D, (int)ch->o_kn[i], 0, 0, c->eps, 1.f};
    VkcRope rp = {n * H, H, 0, D, hd, half, 0, 2 * half};
    ok = ok && vkc_norm(ch->q, ch->prm, ch->q, &qn) && vkc_norm(ch->k, ch->prm, ch->k, &kn) &&
         vkc_rope(ch->q, ch->cs, &rp) && vkc_rope(ch->k, ch->cs, &rp);
    if (ok && olm_kv16() && !ch->kvh) {   /* a float32 mirror: K and V as the host's cache keeps them, before anything reads them */
        VkcEw r = {VKC_EW_F16, n * D, D, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        ok = vkc_ew(ch->k, ch->k, NULL, NULL, NULL, &r) && vkc_ew(ch->v, ch->v, NULL, NULL, NULL, &r);
    }
    if (!ok) return 0;
    if (ch->ks.on) {   /* the split: the rows into their window slots, the attention in two parts */
        VkcKvPart pk = {H, hd, m->K[i], (size_t)m->max_t * hd, ch->kc[i], 0, 0}, pv = {H, hd, m->V[i], (size_t)m->max_t * hd, ch->vc[i], 0, 0};
        VkcKvGqa a = {&ch->ks, i - ch->lo, ch->q, ch->kc[i], ch->vc[i], NULL, NULL, NULL, ch->ctx, n, H, H, hd, hd, pb, 0, 0, 0, 0,
                      D, hd, 0, 0, 0, 0, D, 0, 0, 1.f / sqrtf((float)hd),
                      m->K[i], m->V[i], (size_t)m->max_t * hd, (size_t)hd, (size_t)m->max_t * hd, (size_t)hd, 0};
        return vkc_kv_store(&ch->ks, i - ch->lo, &pk, ch->k, 0, (size_t)D, (size_t)hd, pb, n) &&
               vkc_kv_store(&ch->ks, i - ch->lo, &pv, ch->v, 0, (size_t)D, (size_t)hd, pb, n) &&
               vkc_copy(kv, ko, ch->k, 0, (size_t)n * D) && vkc_copy(kv, ko + kvs, ch->v, 0, (size_t)n * D) &&
               vkc_kv_gqa(&a) && vkc_matmul((ColiVkTensor *)l->vk_o, ch->ctx, 0, ch->tmp, 0, n);
    }
    /* the new rows into the device cache (a float16 mirror's rounded on the way), and down for the host's */
    VkcRegion *rg = malloc(sizeof *rg * (size_t)n * H);
    if (!rg) return 0;
    for (int s = 0; s < n; s++) for (int h = 0; h < H; h++)
        rg[s * H + h] = (VkcRegion){((size_t)h * ch->dev_rows + pb + s) * hd, (size_t)s * D + (size_t)h * hd, (size_t)hd};
    ok = (ch->kvh ? vkc_copy_regions_h(ch->kc[i], ch->k, rg, n * H) && vkc_copy_regions_h(ch->vc[i], ch->v, rg, n * H)
                  : vkc_copy_regions(ch->kc[i], ch->k, rg, n * H) && vkc_copy_regions(ch->vc[i], ch->v, rg, n * H)) &&
         (!kv || (vkc_copy(kv, ko, ch->k, 0, (size_t)n * D) && vkc_copy(kv, ko + kvs, ch->v, 0, (size_t)n * D)));
    free(rg);
    VkcAttn a = {n, H, H, hd, pb, ch->dev_rows, 0, D, hd, 0, 0, 0, 0, 0, D, 0, 0, 1.f / sqrtf((float)hd), 0, 0};
    return ok && (ch->kvh ? vkc_attn_h(ch->q, ch->kc[i], ch->vc[i], ch->ctx, NULL, NULL, &a)
                          : vkc_attn(ch->q, ch->kc[i], ch->vc[i], ch->ctx, NULL, NULL, &a)) &&
           vkc_matmul((ColiVkTensor *)l->vk_o, ch->ctx, 0, ch->tmp, 0, n);
}
static int olc_norm(VkcBuf *x, size_t xo, VkcBuf *w, size_t wo, VkcBuf *y, size_t yo, int rows, int D, float eps) {
    VkcNorm p = {rows, D, 1, (int)xo, D, D, (int)yo, D, D, (int)wo, 0, 0, eps, 1.f};
    return vkc_norm(x, w, y, &p);
}

/* ---- the routed experts in the frame (vk_dmoe.h) ---------------------------------------
 * A decode-sized step runs a layer's routing and experts in the frame when the tier holds
 * all of that layer's experts here: moe_routed's softmax, top-k (the lower expert on a
 * tie), normalization when the config asks, SwiGLU experts and rank-order sum, with no
 * wait and no host step. The books follow at the frame's end from the ids: the history
 * (rt_count), the HITS bitmap and the tier's heat. Off with PILOT (its prefetch and the
 * routing momentum it reads want every row's logits on the host), ROUTE_TRACE, and the
 * second device (the tier's experts are the primary's). */
static int olc_dmoe(OlmChain *ch, Model *m, int rows) {
    Cfg *c = &m->c;
    if (ch->d || g_pilot >= 1 || rt_fp ||
        !vkc_dmoe_prepare(&ch->dm, ch->lo, ch->n, c->n_experts, c->topk, c->hidden, c->inter, rows)) return 0;
    int r = rows > VKC_DMOE_ROWS ? rows : VKC_DMOE_ROWS;   /* a prompt chunk's rows through the grouped GEMMs too */
    if (!ch->dev_kv && !vkc_reserve(&ch->kvl, (size_t)ch->n * 2 * r * c->hidden * sizeof(float), VKC_DOWN)) return 0;
    ch->kvl_rows = r;
    return 1;
}
/* After the frame that ran layers [from, to) for n rows from pb: the K/V rows of those
 * that ran their experts in it into the host's cache, and their books. */
static void olc_dmoe_done(OlmChain *ch, Model *m, int from, int to, int n, int pb) {
    Cfg *c = &m->c; int D = c->hidden, H = c->n_heads, hd = c->head_dim, K = c->topk, r = ch->kvl_rows;
    /* the K/V rows into the host's cache, every layer's and head's at once: a 3.5K-token
     * prompt's 900 MB went in one thread after the frame while the device waited (the first
     * 3K-token prompt on an RTX PRO 4000: 0.75 -> 0.63 s) */
    if (!ch->dev_kv) {   /* with dev_kv the rows stay on the device */
        #pragma omp parallel for collapse(2) schedule(static) if ((size_t)n * (to - from) >= 64)
        for (int i = from; i < to; i++)
            for (int h = 0; h < H; h++) {
                if (!vkc_dmoe_on(&ch->dm, i)) continue;
                const float *kv = (const float *)vkc_ptr(ch->kvl) + (size_t)(i - ch->lo) * 2 * r * D;
                for (int s = 0; s < n; s++) {
                    size_t dst = ((size_t)h * m->max_t + pb + s) * hd, src = (size_t)s * D + (size_t)h * hd;
                    olc_kv_row(ch, m->K[i] + dst, kv + src, hd);
                    olc_kv_row(ch, m->V[i] + dst, kv + (size_t)r * D + src, hd);
                }
            }
    }
    for (int i = from; i < to; i++) {
        if (!vkc_dmoe_on(&ch->dm, i)) continue;
        const int *ids = vkc_dmoe_ids(&ch->dm, i);
        if (!m->hot_pinned) for (int s = 0; s < n; s++) rt_count(i, ids + s * K, K);
        pthread_mutex_lock(&g_pilot_mx);
        for (int j = 0; j < n * K; j++) ehit_mark(m, i, ids[j]);
        pthread_mutex_unlock(&g_pilot_mx);
        vkt_dev_count(i, n, K, ids);
    }
}

/* The device was lost in a frame of the step from pos_base. */
static void olc_lost(Model *m, int pos_base) {
    g_vk_chain = 0;
    for (int d = 0; d < 2; d++) { OlmChain *ch = olc_of(m, d); if (ch) ch->failed = 1; }   /* both chains off */
    fprintf(stderr, "[VK] olmoe chain: the device was lost; the CPU redoes the step from position %d "
                    "(the KV rows below it the host's, rebuilt where only the device held them) and runs from here on\n", pos_base);
}

/* Every layer for S rows from host rows xh, the last row's logits into `logit`; xh gets
 * the final rows back when want_x. 0 = not taken: the host cache below pos_base and xh
 * are as they were, and the caller runs the step on the CPU. Otherwise the layers it
 * ran: with a partial chain (N layers, or the head on the CPU) *rows_only is 1, xh holds
 * every row's residual after those layers, and the caller runs the rest and the head. */
/* One chain's layers (lo..lo+n-1 on its device) from the residual rows in xh. 0: not
 * taken, *lost = 1 when a frame failed (the chains off, the CPU redoes the step), else
 * nothing changed. */
static int olc_forward_seg(Model *m, OlmChain *ch, const int *ids, float *xh, int S, int pos_base, int want_x, float *logit,
                           int *rows_only, int *lost) {
    *rows_only = 0; *lost = 0;
    Cfg *c = &m->c; int D = c->hidden, L = ch->n, lo = ch->lo, hi = lo + L, E = c->n_experts, H = c->n_heads, hd = c->head_dim;
    int part = hi < c->n_layers || !ch->head;
    if (part) want_x = 1;   /* the residual comes back; the CPU runs the rest and the head */
    int mirror_ok = olc_mirror(ch, m);
    int CH = mirror_ok ? olc_chunk_rows(ch, m) : 1, rows = S < CH ? S : CH, half = hd / 2;
    if (ch->ks.on && rows > ch->ks.chunk) rows = ch->ks.chunk;   /* a step's rows fit the split's window */
    int pilot = g_pilot >= 1 && S <= 8;          /* layers_forward_range's PILOT condition */
    /* the scratch for a power of two of rows (from 64, at most a chunk's or the split's window):
     * sized to the rows exactly, a prompt longer than any before regrew it (OLMoE on Vulkan:
     * 77.8 ms a prompt of 471 tokens, 71-72 one of 470) */
    int srows = rows;
    if (srows > ch->rows) {
        int top = CH;
        if (ch->ks.on && top > ch->ks.chunk) top = ch->ks.chunk;
        srows = 64; while (srows < rows) srows *= 2;
        if (srows > top) srows = top;
        if (srows < rows) srows = rows;
    }
    if (!mirror_ok || pos_base + S > m->max_t || !olc_scratch(ch, m, srows) ||
        (want_x && !olc_res(&ch->xd, (size_t)rows * D, VKC_DOWN)) ||
        (pilot && !olc_res(&ch->xpd, (size_t)rows * D, VKC_DOWN))) {
        fprintf(stderr, "[VK] olmoe chain: device memory for %d rows refused; per-matrix path\n", rows);
        ch->failed = 1;
        return 0;
    }
    float *xfin = want_x ? malloc((size_t)S * D * sizeof(float)) : NULL;
    if (want_x && !xfin) return 0;
    if (ch->dev_kv) {   /* the step rewrites its rows from pos_base on the device only */
        memcpy(ch->fed + pos_base, ids, (size_t)S * sizeof(int));
        if (ch->host_kv > pos_base) ch->host_kv = pos_base;
    }
    int dmoe = olc_dmoe(ch, m, rows);
    vkc_gemm_rows(-1);
    for (int c0 = 0; c0 < S; c0 += rows) {
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0;
        if (!vkc_begin() || !vkc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float)) ||
            !olc_push_kv(ch, m, pb, n)) goto lost;
        if (dmoe && !vkc_dmoe_upload(&ch->dm)) goto lost;   /* the tier's residents changed: the table again */
        float *cs = (float *)vkc_ptr(ch->cs);   /* rope_head's angles, cosines and sines */
        for (int s = 0; s < n; s++)
            for (int j = 0; j < half; j++) {
                float inv = powf(c->theta, -2.0f * j / c->head_dim);
                float ang = (pb + s) * inv;
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        int ok = 1, prev_dev = 0, from = lo, sent = 0;   /* prev_dev: the layer before ran its experts here; from: this frame's first layer */
        for (int i = lo; i < hi && ok; i++) {
            Layer *l = &m->L[i];
            int dl = dmoe && vkc_dmoe_on(&ch->dm, i);
            VkcEw add = {VKC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            if (i > lo) {   /* x += routed: the layer before's MoE output (the rows come in with it) */
                VkcEw cb = {VKC_EW_COMBINE, n * D, D, 1, 1, 1, 0, 0, 0, 0, 0, 1.f};
                ok = vkc_ew(ch->x, ch->x, prev_dev ? ch->dm.y : ch->routed, NULL, NULL, &cb);
            }
            size_t r2 = dl ? (size_t)ch->kvl_rows : (size_t)ch->rows;   /* a device layer's K/V rows stay until the frame ends */
            ok = ok && olc_norm(ch->x, 0, ch->prm, ch->o_in[i], ch->nrm, 0, n, D, c->eps) &&
                 olc_attention(ch, m, l, i, n, pb, ch->dev_kv ? NULL : dl ? ch->kvl : ch->kvd, dl ? (size_t)(i - lo) * 2 * r2 * D : 0, r2 * D) &&
                 vkc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add);
            if (ok && pilot && !dl) ok = vkc_copy(ch->xpd, 0, ch->x, 0, (size_t)n * D);
            ok = ok && olc_norm(ch->x, 0, ch->prm, ch->o_post[i], ch->h2, 0, n, D, c->eps) &&
                 vkc_matmul((ColiVkTensor *)l->vk_gate, ch->h2, 0, ch->lg, 0, n);
            if (dl) {   /* the routing and the experts here, and on to the next layer */
                VkcRoute rp = {.kind = 0, .n_group = 1, .topk_group = 1, .norm = c->norm_topk ? 1 : 0, .temp = 1.f, .scale = 1.f};
                VkcMoe mp = {.D = D, .I = c->inter, .act = 0, .blocks = m->gx};   /* a GGUF's experts: their block decoders */
                ok = ok && vkc_dmoe_layer(&ch->dm, i, n, ch->lg, NULL, ch->h2, &rp, &mp);
                prev_dev = 1;
                if (ok && i + 1 < hi) ok = vkc_layer_recorded(&sent);   /* the device starts on these layers */
                continue;
            }
            ok = ok && vkc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && vkc_copy(ch->h2d, 0, ch->h2, 0, (size_t)n * D);
            double t0 = now_s();
            /* while the frame runs, the tier loads the experts this layer will likely
             * stream (a big prompt chunk only) */
            ok = ok && vkc_submit(0);
            if (ok) vkt_stream_prefetch(i, n);
            ok = ok && vkc_finish();
            g_prof_attn_s += now_s() - t0;
            if (!ok) break;
            if (dmoe) olc_dmoe_done(ch, m, from, i, n, pb);
            from = i + 1; prev_dev = 0;
            if (!ch->dev_kv) {   /* the rows into the host's cache (with dev_kv they stay on the device) */
                const float *kv = (const float *)vkc_ptr(ch->kvd);
                #pragma omp parallel for schedule(static) if (n >= 64)
                for (int h = 0; h < H; h++)
                    for (int s = 0; s < n; s++) {
                        size_t dst = ((size_t)h * m->max_t + pb + s) * hd, src = (size_t)s * D + (size_t)h * hd;
                        olc_kv_row(ch, m->K[i] + dst, kv + src, hd);
                        olc_kv_row(ch, m->V[i] + dst, kv + (size_t)ch->rows * D + src, hd);
                    }
            }
            const float *xa = pilot ? (const float *)vkc_ptr(ch->xpd) : NULL;
            if (pilot && i + 1 < c->n_layers) pilot_prefetch(m, i + 1, xa, n);   /* the model's next layers, wherever they run */
            double t1 = now_s();
            int deferred = moe_routed_into(m, i, vkc_ptr(ch->h2d), n, vkc_ptr(ch->lgd), ch->host_routed,
                                           pilot || dmoe ? NULL : ch->routed);
            if (!deferred) memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)n * D * sizeof(float));
            double t2 = now_s();
            g_prof_moe_s += t2 - t1; ch->host_ms += (t2 - t1) * 1e3;
            if (pilot && g_pilot >= 2 && i + 2 < c->n_layers) {   /* the residual after the MoE, as the device will add it */
                for (size_t j = 0; j < (size_t)n * D; j++) ch->xpost[j] = xa[j] + ch->host_routed[j];
                pilot_prefetch(m, i + 2, ch->xpost, n);
                if (g_pilot >= 3 && i + 3 < c->n_layers) pilot_prefetch(m, i + 3, ch->xpost, n);
            }
            ok = vkc_begin();
            /* the host's step ran the tier: the table again before a layer reads it */
            if (ok && dmoe) ok = vkc_dmoe_upload(&ch->dm);
        }
        if (ok) { VkcEw cb = {VKC_EW_COMBINE, n * D, D, 1, 1, 1, 0, 0, 0, 0, 0, 1.f};
                  ok = vkc_ew(ch->x, ch->x, prev_dev ? ch->dm.y : ch->routed, NULL, NULL, &cb); }
        if (ok && want_x) ok = vkc_copy(ch->xd, 0, ch->x, 0, (size_t)n * D);
        int last = c0 + n == S;
        if (ok && last && !part) ok = olc_norm(ch->x, (size_t)(n - 1) * D, ch->prm, ch->o_final, ch->fin, 0, 1, D, c->eps) &&
                                      vkc_matmul((ColiVkTensor *)m->vk_lm_head, ch->fin, 0, ch->outd, 0, 1);
        double t0 = now_s();
        ok = ok && vkc_submit(1);
        /* a frame that ran layers too counts as attention: the host cannot split the
         * device's time between them, the routed experts and the head */
        if (from < hi) g_prof_attn_s += now_s() - t0; else g_prof_head_s += now_s() - t0;
        if (!ok) goto lost;
        if (dmoe) olc_dmoe_done(ch, m, from, hi, n, pb);
        if (want_x) memcpy(xfin + (size_t)c0 * D, vkc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        for (int i = lo; i < hi; i++) { ch->kv_valid[i] = pb + n; vkc_kv_done(&ch->ks, i - lo, pb + n); }
        if (last && !part) memcpy(logit, vkc_ptr(ch->outd), (size_t)c->vocab * sizeof(float));
    }
    if (want_x) { memcpy(xh, xfin, (size_t)S * D * sizeof(float)); free(xfin); }
    ch->forwards++;
    *rows_only = part;
    return L;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    vkc_frame_failed("olmoe", pos_base, S);   /* the device lost only when it said so (#2793) */
    free(xfin);
    vkc_device(0);
    olc_lost(m, pos_base);
    *lost = 1;
    return 0;
}

/* Every layer the chains hold for S rows from host rows xh, the last row's logits into
 * `logit`; xh gets the final rows back when want_x. 0 = not taken: the host cache below
 * pos_base and xh are as they were, and the caller runs the step on the CPU. Otherwise the
 * layers they ran from layer 0 (the primary's, then the second device's): with layers
 * left, or the head on the CPU, *rows_only is 1, xh holds every row's residual after
 * them, and the caller runs the rest and the head. */
static int olc_forward(Model *m, const int *ids, float *xh, int S, int pos_base, int want_x, float *logit, int *rows_only) {
    *rows_only = 0;
    if (!g_vk_chain) return 0;
    if (g_vk_chain == COLI_VK_CHAIN_PREFILL && S <= 2) return 0;   /* prompts only: decode on the CPU */
    OlmChain *ch = olc_setup(m), *ch2 = olc_of(m, 1);
    if (!ch || ch->failed) return 0;
    if (ch2 && (!ch2->ok || ch2->failed || ch2->lo != ch->lo + ch->n || ch->head)) ch2 = NULL;
    int lost = 0, ro = 0;
    int n = olc_forward_seg(m, ch, ids, xh, S, pos_base, ch2 ? 1 : want_x, logit, &ro, &lost);
    if (!n || !ch2) { *rows_only = ro; return n; }
    vkc_device(1);
    int n2 = olc_forward_seg(m, ch2, ids, xh, S, pos_base, want_x, logit, &ro, &lost);
    vkc_device(0);
    if (lost) return 0;
    if (!n2) {   /* declined: the CPU runs its layers this step, from the host's cache */
        if (!olc_sync(ch2, m, pos_base)) { olc_lost(m, pos_base); return 0; }
        if (ch2->dev_kv) ch2->host_kv = pos_base + S;   /* the CPU writes these rows of its layers */
        olc_cpu_one(ch2, pos_base); *rows_only = 1; return n;
    }
    *rows_only = ro;
    return n + n2;
}

static void olc_report(Model *m) {
    for (int d = 0; d < 2; d++) {
        OlmChain *ch = olc_of(m, d);
        if (!ch || !ch->ok || !ch->forwards) continue;
        int was = vkc_device(d);
        VkcStats st; vkc_stats(&st);
        fprintf(stderr, "[VK] %s chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                        "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %llu layer steps with "
                        "the routed experts in the frame, %.1f MiB on the device, %llu waits\n",
                olc_name(ch), ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, ch->host_ms,
                ch->dm.steps, st.dev_bytes / 1048576.0, st.waits);
        vkc_kv_report(&ch->ks);
        vkc_prof_print();
        vkc_device(was);
    }
}

/* COLI_VK_CHAIN, decided after the tier (model_init): the chain's pipelines, and its
 * teardown registered after the tier's so that it runs first at exit. */
static void olc_start(Model *m) {
    if (!g_vk_ready) return;
    /* measured on a Radeon 780M (docs/vulkan.md, "OLMoE and Inkling") */
    g_vk_chain = coli_vk_chain_decide("olmoe", vkt_ready(), OLMOE_CHAIN_IGPU);
    if (g_vk_chain && g_olm_mux_slots > 1) {
        g_vk_chain = 0;
        fprintf(stderr, "[VK] olmoe: KV_SLOTS=%d: the dense chain is off (it keeps one conversation's KV on the device); "
                        "the expert tier runs every conversation's experts\n", g_olm_mux_slots);
    }
    if (g_olc_fit_on) {   /* the chain was set up in model_init (olc_place) */
        OlmChain *ch = (OlmChain *)m->vkchain;
        if (!(ch && ch->ok)) g_vk_chain = 0;   /* N = 0, or no layer reached the device */
        else if (!g_vk_chain) vkc_shutdown();   /* the tier did not start after all: the chain's buffers go, the tensors serve the per-matrix path */
    }
    if (g_vk_chain && !vkc_init()) g_vk_chain = 0;
    if (g_vk_chain || g_olc_fit_on) atexit(vkc_shutdown_all);
}
