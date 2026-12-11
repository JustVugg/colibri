/* glm_chain.h -- GLM-5.2's layers as a dense chain on the Vulkan device (vk_chain.h).
 * Included once by colibri.c in a COLI_VULKAN build, after the CPU layer forward it
 * stands in for; COLI_VK_CHAIN decides (coli_vk_chain_decide, this engine's integrated
 * GPU default COLI_VK_CHAIN_UNMEASURED: off, not measured on a GLM checkpoint).
 *
 * What runs where, per layer, for one block of rows (decode: one row):
 *   device, frame A1: the routed MoE output of the layer before joins the residual
 *     (x += routed + shared, chain_ew COMBINE: the CPU's order), the input RMSNorm, the
 *     MLA attention (vkc_mla_qkv: q_a, its norm, q_b, kv_a, the latent norm, RoPE on
 *     the rotated dims, the new latent and rope rows into the device cache; the DSA
 *     indexer on a full layer: the index key (wk, LayerNorm, RoPE) into its cache and,
 *     once the context passes index_topk, every row's top-k (vkc_dsa_select), reused by
 *     the shared layers after it; vkc_mla_attn: the absorbed core over the cache or the
 *     selection, the value rows, o_proj), the residual add, the post-attention RMSNorm.
 *     A dense layer (the first first_k_dense_replace) runs its MLP here too and has no
 *     host step. Then the frame is waited for.
 *   host: the router (moe() reads the normalized rows: its f32 router, sigmoid, bias,
 *     top-k, every routing option it has) and the routed experts (the Vulkan expert
 *     tier's device batch and the CPU's share), without the shared expert; the new KV
 *     rows copied into the host's cache.
 *   device, frame A2 (not waited for): the shared expert, while the host computes the
 *     routed experts.
 * Crossing per sparse layer: the normalized rows (D floats per row) and the new KV rows
 * (kv_lora + qk_rope, and index_head_dim on a full DSA layer) down, the routed sum (D per
 * row) up. The final rows come back to the host, which runs the final norm and lm_head as
 * before (step, step_all and the teacher-forced pass all read them from there).
 *
 * State and who owns it:
 *   - the residual stream: on the device for the whole forward;
 *   - the KV cache (latent, rope key, DSA index keys): the host's stays canonical (every
 *     chain step copies its new rows back), the device holds a mirror per layer behind a
 *     watermark, kv_valid: rows [0, kv_valid) equal the host's for the KV state `owner`.
 *     A step from pos_base uploads [kv_valid, pos_base) first. Every host write lowers it:
 *     the CPU's attention (glmc_cpu_rows, at attention_rows' head), kv_alloc
 *     (glmc_kv_reset), a slot adopting another's rows (glmc_host_rows), a different KV
 *     state bound (the owner check). The mirror grows with the context (powers of two
 *     up to the host's max_t), and a grown mirror is filled again from the host.
 * Past the device's budget (vk_kvsplit.h) each layer keeps only some blocks of its
 * latent and rope rows on the device: the window of the newest, and the blocks the DSA
 * selection reads most. The attention core then runs over those on the device and over
 * the rest on the CPU (from the host's canonical cache) at once, merged through the
 * softmax statistics; the index keys, which every row scores every step, stay whole.
 * MLA has no recurrent state: a rejected draft is rows the next step rewrites, prefix
 * reuse is rows below the watermark, and a device lost mid-forward leaves nothing to
 * rebuild: the forward runs again on the CPU from its input rows (still on the host)
 * and the CPU runs from there (COLI_VK_CHAIN_FAULT=n fakes the loss at the n-th frame).
 * The layers already done in the lost forward count their experts' routing twice in
 * the usage statistics.
 *
 * KV_SLOTS' batched decode (several conversations, a row each at its own position) runs
 * on the chain too (glmc_forward_rows): the batch's matrices as one, each row's attention
 * over its own conversation's mirror (the chain's own, or one of up to COLI_VK_CHAIN_MUX
 * beside it, whole, each with its watermarks; the one read longest ago gives way) and its
 * own DSA list. Such a step stays on the CPU with the split on, past the mirrors' count
 * or the device's room, and with COLI_VK_CHAIN_MUX=0.
 *
 * The chain declines (the CPU path runs, the watermark follows) for a layer range
 * (segments), a quantized KV cache (KV8, KV_TQ),
 * PILOT or LOOKA (they read the residual on the host between layers), the exact verify
 * of COLI_EXACT_VERIFY, the CUDA backend, and a model whose matrices or geometry its
 * shaders do not take (int2, E8/IQ3, fp8 dense matrices; kv_lora above 1024, qk_rope
 * above 128, qk_nope above 1024; an indexer above 64 heads or 4096 query floats). The
 * MTP head runs on the CPU, as before: its own KV row is not mirrored.
 *
 * A partial chain (vk_chain.h, vkc_fit; docs/vulkan.md, "A partial chain"): when the
 * device's free memory does not hold every layer, the chain takes layers 0..N-1 and the
 * CPU runs N..L-1, the final norm and lm_head (and the MTP head, eh_proj and lm_head stay
 * on the host unless the whole chain and that tail fit). N is decided at startup, before
 * any upload and before the pins and the RAM cap (glmc_start, from colibri.c's main right
 * after the load); with COLI_VK_DENSE_HOST only the N layers give their host copies back,
 * each once all of it reached the device. A forward runs every chunk of its rows through
 * the N device layers, then hands the rows to the CPU's layer loop from layer N. The
 * crossing: the residual rows (D floats a row) and, when layer N reuses a DSA selection
 * (a shared indexer layer after a full one on the device), that selection (1 + index_topk
 * ints a row), once per chunk. The device's KV mirror, its watermarks and the KV split
 * cover the N layers; the CPU layers' rows are the host's alone. */
#include "vk_chain.h"
#include "vk_kvsplit.h"

/* A KV mirror of one conversation beside the chain's own, for the rows of a multiplexed
 * decode step (glmc_forward_rows): the same arrays, its own watermarks. */
#define GLMC_MUX_MAX 16
typedef struct {
    KVState *owner;                            /* the conversation (NULL: free) */
    int cap;                                   /* positions a layer holds */
    VkcMlaCache *kv; VkcBuf **ik; int *kv_valid;   /* per layer, indexed as the model's */
    unsigned long long used;                   /* the step that last read it: the eviction's order */
} GlmcMirror;

typedef struct {
    int ok, failed;
    int lo, d;                                 /* its layers start at lo, on device d (vkc_device) */
    int n;                                     /* layers on the device: lo..lo+n-1 (the rest run elsewhere) */
    int rows;                                  /* scratch capacity in rows */
    int cap;                                   /* host positions the mirror covers */
    int dev_rows;                              /* device latent/rope rows a layer: cap, or the split's */
    VkcKvSplit ks;                             /* the split past the device's budget (ks.on) */
    VkcMlaCache kvtmp;                         /* the split: a step's new rows before their slots */
    KVState *owner;                            /* the KV state the mirror holds */
    VkcBuf *prm;                               /* norm weights */
    size_t *o_in, *o_post, *o_ixw, *o_ixb;
    size_t *o_ss, *o_iss, *o_iqn;              /* Mistral-Large-4: SSMax's s then b (attention, indexer), the
                                                * indexer's input LayerNorm (weight then bias) */
    VkcMla *mla;                               /* per layer */
    VkcMlaCache *kv; VkcBuf **ik; int *kv_valid;
    VkcMlaScratch sc;
    VkcBuf *x, *nrm, *tmp, *h2, *gs, *us, *hs, *ds, *ikd, *iq, *ihw, *isc, *sel;
    VkcBuf *h2d, *kvd, *xd, *routed, *cs, *lp;   /* lp: Mistral-Large-4, the rows' log(pos + 1) */
    VkcBuf *seld;                              /* a partial chain: the DSA selection layer n reuses, read back */
    size_t kvd_layer;                          /* floats per layer in kvd */
    float *host_routed;
    unsigned long long forwards;
    double host_ms;
    /* multiplexed decode steps: the other conversations' mirrors, the step's new rows
     * before their mirrors (latent and rope, index keys), one row's DSA selection */
    GlmcMirror mux[GLMC_MUX_MAX];
    VkcMlaCache mtmp; VkcBuf *mik, *msel;
    unsigned long long mux_steps, mux_fw, mux_rows, mux_up, mux_evict;
    int mux_noted;
} GlmChain;

static int g_vk_chain = 0;     /* COLI_VK_CHAIN decided on, and the chain's pipelines are up */
static int g_glmc_inited = 0; /* vkc_init ran: vkc_shutdown at exit, whatever came after */
static VkcFit g_glmc_fit;      /* how many layers the device holds (vkc_fit), when g_glmc_fitted */
static int g_glmc_fitted;
static size_t g_glmc_lazy;     /* what the chain allocates at its first forward: one chunk's
                                * scratch and the N layers' KV mirrors at their first size */
static size_t *g_glmc_mir;     /* each layer's KV mirror at its first size */
/* The layers after the primary's on COLI_VK_DEV2's device (docs/vulkan.md, "Layers on two
 * devices"): a second chain from layer g_glmc_fit.n, its own fit (glmc_fit_plan), set up
 * after the primary's. A forward runs every row through the primary's layers, brings them
 * back, and runs them through these (with the DSA selection the primary's last full layer
 * made, when the first layer here reuses it); the CPU runs what is left. */
static VkcFit g_glmc_fit2;
static int g_glmc_fit2_on;
static int g_glmc_dev;        /* the device glmc_tensor uploads a new matrix to */
static GlmChain *glmc_of(Model *m, int d) { return (GlmChain *)(d ? m->vkchain2 : m->vkchain); }
static const char *glmc_name(const GlmChain *ch) { return ch && ch->d ? "colibri dev2" : "colibri"; }

/* The device's copy of a resident QT, uploaded once (the per-matrix path's own copy
 * when COLI_VK_DENSE put it there); f32 goes up as the backend's fmt 10. NULL: no
 * device form (int2, E8/IQ3, fp8, planar int4). */
/* A GGUF matrix's rows as the file has them (the loader interleaved some by 16 for the
 * CPU: gq_r16_unpack gives whole groups back): *rows a malloc'd copy, or NULL when q4
 * holds them so; *type the file's type. -1: rows not in whole groups, or no memory. */
static int glmc_gq_rows(const QT *t, uint8_t **rows, int *type) {
    const int b = gq_r16_base(t->gt);
    *type = b >= 0 ? b : t->gt; *rows = NULL;
    if (b < 0) return 0;
    if (t->O % 16) return -1;
    if (!(*rows = malloc((size_t)gq_row_bytes(*type, t->I) * (size_t)t->O))) return -1;
    gq_r16_unpack(t->gt, *rows, t->q4, t->O, t->I);
    return 0;
}
/* a GGUF matrix's device form: its blocks (100 + the file's type), -1 without one */
static int glmc_gq_fmt(const QT *t) {
    const int b = gq_r16_base(t->gt), ty = b >= 0 ? b : t->gt, be = coli_vk_block_elems(100 + ty);
    if (!t->q4 || t->O <= 0 || t->I <= 0 || (b >= 0 && t->O % 16)) return -1;
    return be > 0 && t->I % be == 0 ? 100 + ty : -1;
}
/* A GGUF matrix on the device as floats (fmt 10): a GGUF's kv_b split, whose k_b and v_b
 * the MLA core reads as k_abs and v_abs on its per-head GEMVs, which take no blocks */
static ColiVkTensor *glmc_gq_f32(QT *t) {
    if (t->vk) return t->vk;
    uint8_t *rows; int ty;
    if (!t->q4 || glmc_gq_rows(t, &rows, &ty) < 0) return NULL;
    const uint8_t *src = rows ? rows : t->q4;
    const int64_t rb = gq_row_bytes(ty, t->I);
    float *f = malloc((size_t)t->O * (size_t)t->I * sizeof(float));
    if (!f) { free(rows); return NULL; }
    for (int r = 0; r < t->O; r++) gq_dequant_row(ty, src + (int64_t)r * rb, f + (size_t)r * t->I, t->I);
    free(rows);
    const int ok = g_glmc_dev ? coli_vk_tensor_ensure2(&t->vk, f, NULL, 10, t->I, t->O, 0)
                              : coli_vk_tensor_ensure(&t->vk, f, NULL, 10, t->I, t->O, 0);
    free(f);
    return ok ? t->vk : NULL;
}
static ColiVkTensor *glmc_tensor(QT *t) {
    if (t->fmt == QT_KVB)   /* k_b and v_b on their own (the split's QTs hold them); kv_b's own copy stays none */
        return t->kvb && glmc_gq_f32(&t->kvb->kb) && glmc_gq_f32(&t->kvb->vb) ? t->kvb->kb.vk : NULL;
    if (t->vk) return t->vk;
    if (t->fmt == QT_GGML) {   /* a GGUF's blocks as the file has them */
        const int f = glmc_gq_fmt(t);
        uint8_t *rows; int ty;
        if (f < 0 || glmc_gq_rows(t, &rows, &ty) < 0) return NULL;
        const void *src = rows ? (const void *)rows : (const void *)t->q4;
        const int ok = g_glmc_dev ? coli_vk_tensor_ensure2(&t->vk, src, NULL, f, t->I, t->O, 0)
                                  : coli_vk_tensor_ensure(&t->vk, src, NULL, f, t->I, t->O, 0);
        free(rows);
        return ok ? t->vk : NULL;
    }
    int fmt; const void *w;
    switch (t->fmt) {
    case 0: fmt = 10; w = t->qf; break;
    case 1: fmt = 1; w = t->q8; break;
    case 2: if (t->planar) return NULL; fmt = 2; w = t->q4; break;
    case 4: if (t->planar || t->gs < 8 || t->gs % 8) return NULL; fmt = 4; w = t->q4; break;
    case 5: fmt = 5; w = t->q4; break;
    default: return NULL;
    }
    if (!w || t->O <= 0 || t->I <= 0) return NULL;
    const float *sc = t->fmt == 0 ? NULL : t->s;
    int gs = t->fmt == 4 ? t->gs : 0;
    return (g_glmc_dev ? coli_vk_tensor_ensure2(&t->vk, w, sc, fmt, t->I, t->O, gs)
                       : coli_vk_tensor_ensure(&t->vk, w, sc, fmt, t->I, t->O, gs)) ? t->vk : NULL;
}
/* glmc_tensor's backend format for t without uploading it (-1: no device form), and its
 * group size; the fit counts the bytes from it. */
static int glmc_form(const QT *t, int *gs) {
    *gs = 0;
    if (t->O <= 0 || t->I <= 0) return -1;
    switch (t->fmt) {
    case 0: return t->qf ? 10 : -1;
    case 1: return t->q8 ? 1 : -1;
    case 2: return t->planar || !t->q4 ? -1 : 2;
    case 4: if (t->planar || t->gs < 8 || t->gs % 8 || !t->q4) return -1; *gs = t->gs; return 4;
    case 5: return t->q4 ? 5 : -1;
    case QT_GGML: return glmc_gq_fmt(t);
    case QT_KVB: return t->kvb ? 10 : -1;   /* k_b and v_b as floats: the checkpoint's [H*(nope+V)][kv_lora] in bytes */
    default: return -1;
    }
}
static int glmc_full(const Model *m, int i);
/* Layer i's matrices on the device (the chain's set; up to 11) */
static int glmc_layer_qts(Model *m, int i, QT **q) {
    Layer *l = &m->L[i]; int n = 0;
    if (m->c.ml4) {   /* no query latent; kv_a on a layer that writes its own latent only */
        q[n++] = &l->q_b; if (m->c.kv_src[i] == i) q[n++] = &l->kv_a;
    } else { q[n++] = &l->q_a; q[n++] = &l->q_b; q[n++] = &l->kv_a; }
    q[n++] = &l->kv_b; q[n++] = &l->o;
    if (l->sparse) { q[n++] = &l->sh_gate; q[n++] = &l->sh_up; q[n++] = &l->sh_down; }
    else { q[n++] = &l->gate_proj; q[n++] = &l->up_proj; q[n++] = &l->down_proj; }
    if (glmc_full(m, i)) { q[n++] = &m->ix_wq[i]; q[n++] = &m->ix_wk[i]; q[n++] = &m->ix_wp[i]; }
    return n;
}

/* ---- the host's writes to its KV cache: the mirror's watermark follows ------------ */
/* The CPU's attention writes rows [pos..] of each row's KV state for this layer. */
/* (each covers both chains and their conversations' mirrors; a chain's split indexes its
 * own layers from 0) */
static void glmc_mux_lower(GlmChain *ch, KVState *k, int from, int to, int pos) {
    if (pos < 0) pos = 0;
    for (int j = 0; j < GLMC_MUX_MAX; j++)
        if (ch->mux[j].owner == k)
            for (int i = from; i < to; i++) if (ch->mux[j].kv_valid[i] > pos) ch->mux[j].kv_valid[i] = pos;
}
static void glmc_cpu_rows(Model *m, int layer, KVState *const *kvs, const int *positions, int pos_base, int S) {
    for (int d = 0; d < 2; d++) {
        GlmChain *ch = glmc_of(m, d);
        if (!ch || !ch->kv_valid || layer < ch->lo || layer >= ch->lo + ch->n) continue;   /* a CPU layer: no mirror */
        for (int s = 0; s < S; s++) {
            KVState *ks = kvs ? kvs[s] : m->kv;
            int pos = positions ? positions[s] : pos_base + s;
            if (ks == ch->owner && ch->kv_valid[layer] > pos) ch->kv_valid[layer] = pos;
            if (ks == ch->owner) vkc_kv_lower(&ch->ks, layer - ch->lo, pos);
            glmc_mux_lower(ch, ks, layer, layer + 1, pos);
        }
    }
}
/* Rows from `from` of every layer of k were written on the host. */
static void glmc_host_rows(Model *m, KVState *k, int from) {
    for (int d = 0; d < 2; d++) {
        GlmChain *ch = glmc_of(m, d);
        if (!ch || !ch->kv_valid) continue;
        glmc_mux_lower(ch, k, ch->lo, ch->lo + ch->n, from);
        if (k != ch->owner) continue;
        for (int i = ch->lo; i < ch->lo + ch->n; i++) {
            if (ch->kv_valid[i] > from) ch->kv_valid[i] = from < 0 ? 0 : from;
            vkc_kv_lower(&ch->ks, i - ch->lo, from < 0 ? 0 : from);
        }
    }
}
/* kv_alloc gave the bound state new arrays: nothing on the device is theirs. */
static void glmc_kv_reset(Model *m) {
    for (int d = 0; d < 2; d++) {
        GlmChain *ch = glmc_of(m, d);
        if (!ch || !ch->kv_valid) continue;
        for (int i = ch->lo; i < ch->lo + ch->n; i++) ch->kv_valid[i] = 0;
        vkc_kv_reset(&ch->ks);
        ch->owner = NULL;
        glmc_mux_lower(ch, m->kv, ch->lo, ch->lo + ch->n, 0);
    }
}

/* ---- setup ---------------------------------------------------------------------------- */
static int glmc_full(const Model *m, int i) { return m->has_dsa && m->c.idx_type[i]; }

/* What the chain's shaders do not take (NULL: nothing), from the shapes alone: no upload. */
static const char *glmc_check(Model *m) {
    Cfg *c = &m->c;
    if (c->kv_lora > 1024 || c->qk_rope > 128 || (c->qk_rope & 1) || c->qk_head > 1024 || (c->q_lora < 1 && !c->ml4))
        return "an attention geometry its shaders do not take";
    if (m->has_dsa && (c->index_nh > 64 || c->index_nh * c->index_hd > 4096 || c->index_hd < c->qk_rope || !c->idx_type[0]))
        return "an indexer its shaders do not take";
    QT *q[11]; int gs;
    for (int i = 0; i < c->n_layers; i++) {
        int n = glmc_layer_qts(m, i, q);
        for (int k = 0; k < n; k++)
            if (glmc_form(q[k], &gs) < 0) return "a matrix with no device form (int2, E8/IQ3, fp8, planar int4)";
    }
    return NULL;
}

/* glmc_res counts instead of reserving while g_glmc_count >= 0 (the chunk's sizing); with
 * g_glmc_count_fit, each buffer at the bytes the device gives it (the fit's scratch) */
static long long g_glmc_count = -1;
static int g_glmc_count_fit;
static int glmc_res(VkcBuf **b, size_t floats, int kind) {
    size_t bytes = (floats ? floats : 1) * sizeof(float);
    if (g_glmc_count >= 0) { g_glmc_count += (long long)(g_glmc_count_fit ? vkc_fit_buf(bytes) : bytes); return 1; }
    return vkc_reserve(b, bytes, kind);
}
static int glmc_scratch(GlmChain *ch, Model *m, int rows, int ctx);

/* The fit (vkc_fit), before any upload: each layer's device bytes (its matrices as
 * glmc_tensor uploads them, its share of the parameter arena, its KV mirror at the first
 * size glmc_mirror gives it), the chain's fixed bytes (the scratch of one prompt chunk of
 * vkc_fit_rows(256) rows at the context CTX, the arena's alignment) and the tail: what
 * goes up only with every layer there (the MTP layer, eh_proj and lm_head, which
 * COLI_VK_DENSE_HOST and the per-matrix path place). */
static void glmc_fit_plan(Model *m) {
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, ID = c->index_hd;
    size_t *lb = calloc(L ? L : 1, sizeof(size_t)), *mb = calloc(L ? L : 1, sizeof(size_t));
    size_t *mir = calloc(L ? L : 1, sizeof(size_t));
    if (!lb || !mb || !mir) { free(lb); free(mb); free(mir); return; }
    const int cap0 = 256;   /* glmc_mirror's first size */
    for (int i = 0; i < L; i++) {
        QT *q[11]; int gs, n = glmc_layer_qts(m, i, q);
        for (int k = 0; k < n; k++) {
            int f = glmc_form(q[k], &gs);
            lb[i] += vkc_fit_tensor(f, q[k]->I, q[k]->O, gs);
            mb[i] += coli_vk_tensor_payload(f, q[k]->I, q[k]->O, gs);
        }
        lb[i] += (size_t)(2 * D + c->q_lora + c->kv_lora + (glmc_full(m, i) ? 2 * ID : 0)) * sizeof(float);
        mir[i] = vkc_fit_buf((size_t)cap0 * c->kv_lora * sizeof(float)) +
                 (c->qk_rope > 0 ? vkc_fit_buf((size_t)cap0 * c->qk_rope * sizeof(float)) : 0) +
                 (glmc_full(m, i) ? vkc_fit_buf((size_t)cap0 * ID * sizeof(float)) : 0);
        lb[i] += mir[i];
    }
    /* one chunk's scratch: glmc_scratch's buffers (every layer's KV rows down) and the MLA
     * scratch, at the context the run plans for (the DSA scores: rows x context, at most
     * the 32M floats the forward allows a selecting chunk) */
    int R = vkc_fit_rows(256), ctx = getenv("CTX") ? atoi(getenv("CTX")) : 4096;
    if (ctx < 1) ctx = 4096;
    if ((long long)R * ctx > (32LL << 20)) ctx = (int)((32LL << 20) / R);
    if (ctx < 1) ctx = 1;
    GlmChain tmp; memset(&tmp, 0, sizeof tmp); tmp.n = L;
    g_glmc_count = 0; g_glmc_count_fit = 1; glmc_scratch(&tmp, m, R, ctx);
    size_t scratch = (size_t)g_glmc_count;
    g_glmc_count = -1; g_glmc_count_fit = 0;
    size_t r = (size_t)R, H = (size_t)c->n_heads;
    scratch += vkc_fit_buf(r * c->q_lora * 4) + vkc_fit_buf(r * H * (c->qk_nope + c->qk_rope) * 4) +
               vkc_fit_buf(r * (c->kv_lora + c->qk_rope) * 4) + 2 * vkc_fit_buf(r * H * c->kv_lora * 4) +
               vkc_fit_buf(r * H * c->v_head * 4);
    size_t fixed = scratch + vkc_fit_buf(4);   /* + the arena's alignment */
    size_t tail = 0;
    {
        QT *t[10]; int nt = 0, gs;
        if (m->has_mtp) {
            Layer *l = &m->mtpL;
            t[nt++] = &l->q_a; t[nt++] = &l->q_b; t[nt++] = &l->kv_a; t[nt++] = &l->kv_b; t[nt++] = &l->o;
            t[nt++] = &l->sh_gate; t[nt++] = &l->sh_up; t[nt++] = &l->sh_down; t[nt++] = &m->eh_proj;
        }
        t[nt++] = &m->lm_head;
        for (int k = 0; k < nt; k++) {
            int f = glmc_form(t[k], &gs);
            if (f >= 0) tail += vkc_fit_tensor(f, t[k]->I, t[k]->O, gs);
        }
    }
    vkc_fit("colibri", L, lb, mb, fixed, tail, &g_glmc_fit);
    g_glmc_fitted = 1;
    g_glmc_lazy = scratch;
    g_glmc_mir = mir;
    /* the layers the primary leaves, on COLI_VK_DEV2's device: a fit of its own from layer
     * n0, with that device's free memory, its pipelines up now */
    int n0 = g_glmc_fit.n;
    if (vkc_fit_partial(&g_glmc_fit) && n0 > 0 && n0 < L && vkc_dev2_wanted() && !c->ml4 && getenv("COLI_VK_DEV2") &&
        coli_vk_dev2_open_env()) {
        vkc_device(1);
        int n2 = vkc_fit("colibri dev2", L - n0, lb + n0, mb + n0, fixed, 0, &g_glmc_fit2);
        if (n2 > 0 && !(vkc_init() && vkc_mla_ready())) {
            fprintf(stderr, "[VK] colibri chain: the second device's pipelines did not come up; its layers stay on the CPU\n");
            n2 = 0;
        }
        g_glmc_fit2_on = n2 > 0;
        vkc_device(0);
    }
    free(lb); free(mb);
}

/* The parameters and layers 0..N-1 on the device (N = the fit's), layer by layer: each
 * layer's matrices, then (COLI_VK_DENSE_HOST) its host copies given back once all of it is
 * there. A layer that does not reach the device (a driver refusing what the budget
 * promised, a failed upload) is freed whole and the chain keeps the layers before it
 * (vkc_fit_shrink); nothing of it stays on the device and its host copies were never
 * dropped. 0 = no layer on the device: the chain stays off. */
/* d = 1: the second device's chain, its layers from g_glmc_fit.n (device 1 current). */
static int glmc_setup_dev(Model *m, int d) {
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, N = d ? g_glmc_fit2.n : g_glmc_fit.n, lo = d ? g_glmc_fit.n : 0;
    VkcFit *fit = d ? &g_glmc_fit2 : &g_glmc_fit;
    const char *nm = d ? "colibri dev2" : "colibri";
    GlmChain *ch = (GlmChain *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    ch->d = d; ch->lo = lo;
    ch->o_in = calloc(L, sizeof(size_t)); ch->o_post = calloc(L, sizeof(size_t));
    ch->o_ixw = calloc(L, sizeof(size_t)); ch->o_ixb = calloc(L, sizeof(size_t));
    ch->o_ss = calloc(L, sizeof(size_t)); ch->o_iss = calloc(L, sizeof(size_t)); ch->o_iqn = calloc(L, sizeof(size_t));
    ch->mla = calloc(L, sizeof(VkcMla)); ch->kv = calloc(L, sizeof(VkcMlaCache));
    ch->ik = calloc(L, sizeof(VkcBuf *)); ch->kv_valid = calloc(L, sizeof(int));
    if (!ch->o_in || !ch->o_post || !ch->o_ixw || !ch->o_ixb || !ch->o_ss || !ch->o_iss || !ch->o_iqn || !ch->mla || !ch->kv ||
        !ch->ik || !ch->kv_valid) return 0;
    if (d) m->vkchain2 = ch; else m->vkchain = ch;
    /* the parameter arena of the N layers: in_ln, post_ln, the q and kv latent norms, the
     * index key norm */
    size_t n = 0, *o_qn = calloc(L, sizeof(size_t)), *o_kn = calloc(L, sizeof(size_t));
    if (!o_qn || !o_kn) { free(o_qn); free(o_kn); return 0; }
    for (int i = lo; i < lo + N; i++) {
        ch->o_in[i] = n; n += D; ch->o_post[i] = n; n += D;
        o_qn[i] = n; n += c->q_lora; o_kn[i] = n; n += c->kv_lora;
        if (glmc_full(m, i)) { ch->o_ixw[i] = n; n += c->index_hd; ch->o_ixb[i] = n; n += c->index_hd; }
        if (c->ml4) {
            ch->o_ss[i] = n; n += 2 * c->n_heads;
            if (glmc_full(m, i)) { ch->o_iss[i] = n; n += 2 * c->index_nh; ch->o_iqn[i] = n; n += 2 * (size_t)D; }
        }
    }
    float *arena = calloc(n ? n : 1, sizeof(float));
    if (!arena) { free(o_qn); free(o_kn); return 0; }
    for (int i = lo; i < lo + N; i++) {
        Layer *l = &m->L[i];
        memcpy(arena + ch->o_in[i], l->in_ln, D * sizeof(float));
        memcpy(arena + ch->o_post[i], l->post_ln, D * sizeof(float));
        if (c->q_lora) memcpy(arena + o_qn[i], l->q_a_ln, c->q_lora * sizeof(float));
        if (l->kv_a_ln) memcpy(arena + o_kn[i], l->kv_a_ln, c->kv_lora * sizeof(float));
        if (c->ml4) {
            memcpy(arena + ch->o_ss[i], l->ssm_s, c->n_heads * sizeof(float));
            memcpy(arena + ch->o_ss[i] + c->n_heads, l->ssm_b, c->n_heads * sizeof(float));
            if (glmc_full(m, i)) {
                memcpy(arena + ch->o_iss[i], m->ix_ssm_s[i], c->index_nh * sizeof(float));
                memcpy(arena + ch->o_iss[i] + c->index_nh, m->ix_ssm_b[i], c->index_nh * sizeof(float));
                memcpy(arena + ch->o_iqn[i], m->ix_qnw[i], D * sizeof(float));
                memcpy(arena + ch->o_iqn[i] + D, m->ix_qnb[i], D * sizeof(float));
            }
        }
        if (glmc_full(m, i)) {
            memcpy(arena + ch->o_ixw[i], m->ix_knw[i], c->index_hd * sizeof(float));
            memcpy(arena + ch->o_ixb[i], m->ix_knb[i], c->index_hd * sizeof(float));
        }
    }
    ch->prm = vkc_buf(n * sizeof(float), VKC_DEV);
    int ok = ch->prm && vkc_begin() && vkc_write(ch->prm, 0, arena, n * sizeof(float)) && vkc_submit(1);
    free(arena);
    if (!ok) {
        vkc_free(ch->prm); ch->prm = NULL;
        free(o_qn); free(o_kn);
        vkc_fit_shrink(nm, fit, 0, vkc_lost() ? "the device was lost" : "the parameters' buffer was refused");
        return 0;
    }
    /* the tensors: the same device copies the per-matrix path uses (the second device's:
     * its own, there) */
    g_glmc_dev = d;
    for (int i = lo; i < lo + N; i++) {
        Layer *l = &m->L[i];
        QT *q[11]; int nq = glmc_layer_qts(m, i, q), up = 1;
        for (int k = 0; k < nq && up; k++) up = glmc_tensor(q[k]) != NULL;
        if (!up) {   /* free what it placed: the layer runs on the CPU, from its host copies */
            ColiVkTensor **t[13]; int nt = 0;
            for (int k = 0; k < nq; k++) t[nt++] = &q[k]->vk;
            if (l->kv_b.fmt == QT_KVB && l->kv_b.kvb) { t[nt++] = &l->kv_b.kvb->kb.vk; t[nt++] = &l->kv_b.kvb->vb.vk; }
            vkc_layer_free(t, nt, NULL, 0);
            vkc_fit_shrink(nm, fit, i - lo, vkc_lost() ? "the device was lost" : "a matrix was refused");
            break;
        }
        /* Mistral-Large-4: each layer's own split of the query head (a NoPE layer's all nope), no
         * query latent, no kv_a on a layer that reads another's latent */
        const int ml4 = c->ml4, Ql = ml4 ? l->nope : c->qk_nope, Rl = ml4 ? l->rope : c->qk_rope;
        ch->mla[i] = (VkcMla){c->n_heads, Ql, Rl, c->v_head, c->kv_lora, D, ml4 ? 0 : c->q_lora, c->eps, c->attn_scale,
                              VKC_ROPE_INTERLEAVED, ml4 ? NULL : l->q_a.vk, l->q_b.vk,
                              ml4 && c->kv_src[i] != i ? NULL : l->kv_a.vk,
                              l->kv_b.fmt == QT_KVB ? NULL : l->kv_b.vk,                      /* a GGUF's split: */
                              l->kv_b.fmt == QT_KVB ? l->kv_b.kvb->kb.vk : NULL,              /* k_abs */
                              l->kv_b.fmt == QT_KVB ? l->kv_b.kvb->vb.vk : NULL, l->o.vk,     /* v_abs */
                              ch->prm, o_qn[i], o_kn[i], g_kv16};
        if (!d) glm_dho_drop_layer(m, i);   /* COLI_VK_DENSE_HOST: all of the layer is there, its host copies go */
        vkc_fit_mark(fit, i - lo);
    }
    g_glmc_dev = 0;
    free(o_qn); free(o_kn);
    ch->n = fit->n;
    if (!ch->n) { vkc_free(ch->prm); ch->prm = NULL; return 0; }
    ch->ok = 1;
    int nfull = 0, ndense = 0;
    for (int i = lo; i < lo + ch->n; i++) { nfull += glmc_full(m, i); ndense += !m->L[i].sparse; }
    if (d) fprintf(stderr, "[VK] colibri chain: layers %d..%d on the second device (%d dense, %d with the DSA indexer), "
                           "%.1f MiB of parameters\n", lo, lo + ch->n - 1, ndense, nfull, n * 4 / 1048576.0);
    else fprintf(stderr, "[VK] colibri chain: %d layers on the device (%d dense, %d with the DSA indexer), %.1f MiB of parameters\n",
                 ch->n, ndense, nfull, n * 4 / 1048576.0);
    return 1;
}
static int glmc_setup(Model *m) { return glmc_setup_dev(m, 0); }

/* Prompt rows per chunk (vkc_chunk_rows): the chain's scratch a row, counted from the
 * reservations (the MLA scratch as vkc_mla_scratch sizes it; the DSA scores at the
 * model's context), and the routed experts' outputs (the tier's rows, the CPU's
 * contributions, and the host's sum). */
static int glmc_chunk_rows(GlmChain *ch, Model *m) {
    if (!vkc_chunk_auto()) return vkc_chunk_rows(glmc_name(ch), 0);
    const VkcMla *a = &ch->mla[ch->lo];
    size_t mla = (size_t)(a->q_lora > 0 ? a->q_lora : 1) + (size_t)a->H * (a->Q + a->R) + (size_t)(a->K + a->R) +
                 (size_t)a->H * a->K + (size_t)a->H * a->K + (size_t)a->H * a->V;
    size_t ksz = (size_t)ch->kvd_layer;
    g_glmc_count = 0; glmc_scratch(ch, m, 1, m->max_t); long long b1 = g_glmc_count;
    g_glmc_count = 0; glmc_scratch(ch, m, 2, m->max_t); long long b2 = g_glmc_count;
    g_glmc_count = -1; ch->kvd_layer = ksz;
    size_t row = (size_t)(b2 - b1) + mla * sizeof(float) + (size_t)(2 * m->c.topk + 2) * m->c.hidden * sizeof(float);
    /* moe_vk's CPU expert gather/gate/up/output workspace, plus the optional
     * second device's packed inputs and outputs. */
    row += 2 * ((size_t)m->c.hidden + m->c.moe_inter) * sizeof(float);
    if (g_vk_reg_n2 > 0) row += 2 * (size_t)m->c.topk * m->c.hidden * sizeof(float);
    return vkc_chunk_rows(glmc_name(ch), row);
}

/* scratch for `rows` rows at contexts up to `ctx` positions */
static int glmc_scratch(GlmChain *ch, Model *m, int rows, int ctx) {
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, IH = c->index_nh, ID = c->index_hd;
    int SI = c->moe_inter * c->n_shared, DI = c->dense_inter, MI = SI > DI ? SI : DI;
    size_t r = (size_t)rows;
    ch->kvd_layer = r * (c->kv_lora + c->qk_rope + (m->has_dsa ? ID : 0));
    int ok = (g_glmc_count >= 0 || vkc_mla_scratch(&ch->sc, &ch->mla[ch->lo], rows)) &&
             glmc_res(&ch->x, r * D, VKC_DEV) && glmc_res(&ch->nrm, r * D, VKC_DEV) && glmc_res(&ch->tmp, r * D, VKC_DEV) &&
             glmc_res(&ch->h2, r * D, VKC_DEV) && glmc_res(&ch->gs, r * MI, VKC_DEV) && glmc_res(&ch->us, r * MI, VKC_DEV) &&
             glmc_res(&ch->hs, r * MI, VKC_DEV) && glmc_res(&ch->ds, r * D, VKC_DEV) &&
             glmc_res(&ch->h2d, r * D, VKC_DOWN) && glmc_res(&ch->kvd, (size_t)ch->n * ch->kvd_layer, VKC_DOWN) &&
             glmc_res(&ch->xd, r * D, VKC_DOWN) && glmc_res(&ch->routed, r * D, VKC_UP) &&
             glmc_res(&ch->cs, r * (c->qk_rope > 0 ? c->qk_rope : 2), VKC_UP) && (!c->ml4 || glmc_res(&ch->lp, r, VKC_UP));
    if (ok && ch->ks.on && g_glmc_count >= 0)
        g_glmc_count += (long long)r * (3LL * c->n_heads * (c->kv_lora + 2) +
                           (long long)c->n_heads * (c->kv_lora + c->qk_rope) + c->kv_lora + c->qk_rope +
                           (m->has_dsa ? 1 + c->index_topk : 0)) * sizeof(float);
    else if (ok && ch->ks.on)   /* the split: the partial results, a step's new rows before their slots */
        ok = vkc_kv_parts(&ch->ks, r * c->n_heads * (c->kv_lora + 2)) &&
             (ch->kvtmp.cap >= rows || (glmc_res(&ch->kvtmp.lat, r * c->kv_lora, VKC_DEV) &&
                                        (c->qk_rope == 0 || glmc_res(&ch->kvtmp.rope, r * c->qk_rope, VKC_DEV)) &&
                                        (ch->kvtmp.cap = rows)));
    if (ok && m->has_dsa)
        ok = glmc_res(&ch->ikd, r * ID, VKC_DEV) && glmc_res(&ch->iq, r * IH * ID, VKC_DEV) &&
             glmc_res(&ch->ihw, r * IH, VKC_DEV) && glmc_res(&ch->isc, r * (size_t)ctx, VKC_DEV) &&
             glmc_res(&ch->sel, r * (1 + (size_t)c->index_topk), VKC_DEV);
    /* a partial chain whose CPU layer n reuses the selection of a device layer: it comes
     * back with the rows (the fit counts it whenever there is an indexer) */
    if (ok && m->has_dsa && (g_glmc_count_fit || (ch->lo + ch->n < L && !glmc_full(m, ch->lo + ch->n))))
        ok = glmc_res(&ch->seld, r * (1 + (size_t)c->index_topk), VKC_DOWN);
    if (!ok || g_glmc_count >= 0) return ok;   /* counting: the buffers only */
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, r * D * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}

/* The device's KV mirror: room for `need` positions of the bound state, and the
 * watermarks reset when the state is not the one mirrored. A mirror that grows is
 * planned again (vkc_kv_plan): whole when it fits the device's budget, else the split
 * (latent and rope rows; the index keys stay whole), for steps of `rows` rows. */
static int glmc_mirror(GlmChain *ch, Model *m, int need, int rows) {
    Cfg *c = &m->c; int L = ch->n, lo = ch->lo;   /* the device's layers: lo..lo+n-1 */
    if (ch->owner != m->kv) { for (int i = lo; i < lo + L; i++) ch->kv_valid[i] = 0; ch->owner = m->kv; vkc_kv_reset(&ch->ks); }
    if (ch->cap >= need) return 1;
    int cap = 256; while (cap < need) cap *= 2;
    if (cap > m->max_t) cap = m->max_t;
    if (cap < need) return 0;
    size_t row = (size_t)(c->kv_lora + c->qk_rope) * sizeof(float);
    if (!vkc_kv_plan(&ch->ks, glmc_name(ch), L, row, cap, rows, m->has_dsa, (size_t)L * ch->dev_rows * row)) return 0;
    if (c->ml4 && ch->ks.on) { vkc_kv_reset(&ch->ks); ch->ks.on = 0; return 0; }   /* the CPU from here */
    int dr = ch->ks.on ? ch->ks.rows : cap;
    for (int i = lo; i < lo + L; i++) {
        vkc_free(ch->kv[i].lat); vkc_free(ch->kv[i].rope); vkc_free(ch->ik[i]);
        ch->kv[i] = (VkcMlaCache){NULL, NULL, 0, 0}; ch->ik[i] = NULL; ch->kv_valid[i] = 0;
    }
    ch->cap = 0; ch->dev_rows = 0;
    for (int i = lo; i < lo + L; i++) {
        ch->kv[i].lat = vkc_buf((size_t)dr * c->kv_lora * sizeof(float), VKC_DEV);
        ch->kv[i].rope = c->qk_rope > 0 ? vkc_buf((size_t)dr * c->qk_rope * sizeof(float), VKC_DEV) : NULL;
        ch->kv[i].cap = dr;
        if (glmc_full(m, i)) ch->ik[i] = vkc_buf((size_t)cap * c->index_hd * sizeof(float), VKC_DEV);
        if (!ch->kv[i].lat || (c->qk_rope > 0 && !ch->kv[i].rope) || (glmc_full(m, i) && !ch->ik[i])) return 0;
    }
    ch->cap = cap; ch->dev_rows = dr;
    return 1;
}

/* A conversation's latent and rope rows: floats, or float16 under KV16 (bytes in Lc8/Rc8),
 * the array the mirror's uploads and the split's host part read (vkc_kv_write widens) */
static inline const void *glmc_lat(const KVState *k, int i) { return g_kv16 ? (const void *)k->Lc8[i] : (const void *)k->Lc[i]; }
static inline const void *glmc_rope(const KVState *k, int i) { return g_kv16 ? (const void *)k->Rc8[i] : (const void *)k->Rc[i]; }
static inline int glmc_rows_ok(const KVState *k, int i, int R) {
    return g_kv16 ? k->Lc8 && k->Lc8[i] && (R == 0 || k->Rc8[i]) : k->Lc && k->Lc[i] && (R == 0 || k->Rc[i]);
}
static inline const void *glmc_at(const void *base, size_t idx) { return (const char *)base + idx * (g_kv16 ? 2 : 4); }
/* the device's new rows (floats, float16-exact under KV16) into a conversation's cache */
static inline void glmc_put(void *const *arr8, float *const *arr, int i, int t, int n, const float *src) {
    if (g_kv16) kv16_pack((uint16_t *)arr8[i] + (size_t)t * n, src, n);
    else memcpy(arr[i] + (size_t)t * n, src, (size_t)n * sizeof(float));
}
/* Record the uploads that make the mirror the host's below pos_base, for a step of
 * n_rows rows (the split: its window placed first). */
static int glmc_push_kv(GlmChain *ch, Model *m, int pos_base, int n_rows) {
    Cfg *c = &m->c; int ok = 1, K = c->kv_lora, R = c->qk_rope, ID = c->index_hd;
    for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {
        if (ch->ks.on) {      /* the split: the window placed, its rows below pos_base uploaded */
            VkcKvPart pt[2] = {{1, K, glmc_lat(m->kv, i), 0, ch->kv[i].lat, 0, g_kv16}, {1, R, glmc_rope(m->kv, i), 0, ch->kv[i].rope, 0, g_kv16}};
            vkc_kv_place(&ch->ks, i - ch->lo, pos_base, n_rows);
            ok = vkc_kv_push(&ch->ks, i - ch->lo, pt, R ? 2 : 1, pos_base);
            int t0 = ch->kv_valid[i], n = pos_base - t0;   /* the index keys stay whole */
            if (ok && n > 0 && glmc_full(m, i))
                ok = vkc_write(ch->ik[i], (size_t)t0 * ID, coli_kv_row(m->Ic[i], t0, ID), (size_t)n * ID * sizeof(float));
            ch->kv_valid[i] = pos_base;
            continue;
        }
        int t0 = ch->kv_valid[i], n = pos_base - t0;
        if (n <= 0) continue;
        ok = vkc_kv_write(ch->kv[i].lat, (size_t)t0 * K, glmc_at(glmc_lat(m->kv, i), (size_t)t0 * K), (size_t)n * K, g_kv16) &&
             (R == 0 || vkc_kv_write(ch->kv[i].rope, (size_t)t0 * R, glmc_at(glmc_rope(m->kv, i), (size_t)t0 * R), (size_t)n * R, g_kv16)) &&
             (!glmc_full(m, i) || vkc_write(ch->ik[i], (size_t)t0 * ID, coli_kv_row(m->Ic[i], t0, ID), (size_t)n * ID * sizeof(float)));
        ch->kv_valid[i] = pos_base;
    }
    return ok;
}
/* The new rows of layers [from, to) into the host's cache (after their frame's wait). */
static void glmc_pull_kv(GlmChain *ch, Model *m, int from, int to, int pb, int n) {
    Cfg *c = &m->c; int K = c->kv_lora, R = c->qk_rope, ID = c->index_hd;
    for (int i = from; i < to; i++) {
        const float *kv = (const float *)vkc_ptr(ch->kvd) + (size_t)(i - ch->lo) * ch->kvd_layer;
        for (int s = 0; s < n; s++) {
            glmc_put((void *const *)m->Lc8, m->Lc, i, pb + s, K, kv + (size_t)s * K);
            if (R) glmc_put((void *const *)m->Rc8, m->Rc, i, pb + s, R, kv + (size_t)n * K + (size_t)s * R);
            if (glmc_full(m, i))
                memcpy(coli_kv_row(m->Ic[i], pb + s, ID), kv + (size_t)n * (K + R) + (size_t)s * ID, ID * sizeof(float));
        }
    }
}

/* ---- one layer's pieces ---------------------------------------------------------- */
static int glmc_norm(VkcBuf *x, VkcBuf *w, size_t wo, VkcBuf *y, int rows, int D, float eps) {
    VkcNorm p = {rows, D, 1, 0, D, D, 0, D, D, (int)wo, 0, 0, eps, 1.f};
    return vkc_norm(x, w, y, &p);
}
/* The DSA indexer of a full layer: the rows' index keys into the cache (and the host's
 * copy), then, when a row's context passes index_topk (or DSA_FORCE), every row's
 * selection. *active: the selection list holds this layer's choice. */
static int glmc_dsa(GlmChain *ch, Model *m, int i, int n, int pb, int *active) {
    Cfg *c = &m->c; int IH = c->index_nh, ID = c->index_hd, R = c->qk_rope;
    size_t kof = (size_t)(i - ch->lo) * ch->kvd_layer + (size_t)n * (c->kv_lora + R);
    VkcMlaRow ln = {n, 1, 0, ID, 0, 0, ID, 0, pb * ID, ID, 0, 0, 0, (int)ch->o_ixw[i], (int)ch->o_ixb[i], 1, 1e-6f};
    VkcMlaRow rk = {n, 1, R, ID, VKC_ROPE_INTERLEAVED, pb * ID, ID, 0, pb * ID, ID, 0, 0, R, 0, 0, 0, 0.f};
    int ok = vkc_matmul(glmc_tensor(&m->ix_wk[i]), ch->nrm, 0, ch->ikd, 0, n) &&
             vkc_mla_lnorm(ch->ikd, ch->prm, ch->ik[i], &ln) &&
             (R == 0 || vkc_mla_rope(ch->ik[i], ch->cs, ch->ik[i], &rk)) &&
             vkc_copy(ch->kvd, kof, ch->ik[i], (size_t)pb * ID, (size_t)n * ID);
    *active = pb + n > c->index_topk || g_dsa_force;
    if (!ok || !*active) return ok;
    VkcMlaRow rq = {n * IH, IH, R, ID, VKC_ROPE_INTERLEAVED, 0, IH * ID, ID, 0, IH * ID, ID, 0, R, 0, 0, 0, 0.f};
    VkcDsa ds = {n, pb, IH, ID, c->index_topk, g_dsa_force, 0, IH * ID, 0, IH, 0, ID, pb + n, 1 + c->index_topk,
                 1.f / sqrtf((float)ID), 1.f / sqrtf((float)IH)};
    return vkc_matmul(glmc_tensor(&m->ix_wq[i]), ch->sc.qa, 0, ch->iq, 0, n) &&
           (R == 0 || vkc_mla_rope(ch->iq, ch->cs, ch->iq, &rq)) &&
           vkc_matmul(glmc_tensor(&m->ix_wp[i]), ch->nrm, 0, ch->ihw, 0, n) &&
           vkc_dsa_select(ch->iq, ch->ihw, ch->ik[i], ch->isc, ch->sel, &ds);
}
/* Mistral-Large-4's attention of layer i (attention_rows_ml4's on the device): the query straight
 * from the rows (no latent), the layer's own latent and rotary key from kv_a, or the KV source
 * layer's new rows copied into this layer's cache (the source is an earlier layer of this chain,
 * already through this frame: the CPU copies them the same way); SSMax on every head of the query
 * (s * log(pos + 1) + b, rotated or not: a scale); on a full indexer layer the index keys
 * (LayerNorm(wk(x)), rotated on a RoPE layer) and, past index_topk positions, the selection from
 * wq_b(LayerNorm(x)) with its own SSMax; then the core over the selection or every position. */
static int glmc_ml4_attn(GlmChain *ch, Model *m, int i, int n, int pb, size_t ko, int *active) {
    Cfg *c = &m->c; VkcMla *ml = &ch->mla[i];
    const int H = c->n_heads, Q = ml->Q, R = ml->R, K = c->kv_lora, QR = Q + R, src = c->kv_src[i], RG = c->qk_rope;
    int ok;
    if (src == i) ok = vkc_mla_qkv(ml, &ch->sc, ch->nrm, 0, n, pb, ch->cs, &ch->kv[i], ch->kvd, ko);
    else {
        if (src < ch->lo) return 0;   /* the source's rows are not on this device */
        ok = vkc_matmul(ml->q_b, ch->nrm, 0, ch->sc.q, 0, n);
        if (ok && R) {
            VkcMlaRow rq = {n * H, H, R, R, VKC_ROPE_INTERLEAVED, Q, H * QR, QR, Q, H * QR, QR, 0, RG, 0, 0, 0, 0.f};
            ok = vkc_mla_rope(ch->sc.q, ch->cs, ch->sc.q, &rq);
        }
        ok = ok && vkc_copy(ch->kv[i].lat, (size_t)pb * K, ch->kv[src].lat, (size_t)pb * K, (size_t)n * K) &&
             (R == 0 || vkc_copy(ch->kv[i].rope, (size_t)pb * RG, ch->kv[src].rope, (size_t)pb * RG, (size_t)n * RG)) &&
             vkc_copy(ch->kvd, ko, ch->kv[i].lat, (size_t)pb * K, (size_t)n * K) &&
             (R == 0 || vkc_copy(ch->kvd, ko + (size_t)n * K, ch->kv[i].rope, (size_t)pb * RG, (size_t)n * RG));
    }
    VkcEw sm = {VKC_EW_SSMAX, n * H * QR, QR, H, 0, 0, 0, 0, 0, 0, (int)ch->o_ss[i], 1.f};
    ok = ok && vkc_ew(ch->sc.q, ch->sc.q, NULL, ch->lp, ch->prm, &sm);
    if (ok && glmc_full(m, i)) {
        const int IH = c->index_nh, ID = c->index_hd, D = c->hidden;
        size_t kof = ko + (size_t)n * (K + RG);
        VkcMlaRow ln = {n, 1, 0, ID, 0, 0, ID, 0, pb * ID, ID, 0, 0, 0, (int)ch->o_ixw[i], (int)ch->o_ixb[i], 1, c->ix_eps};
        VkcMlaRow rk = {n, 1, R, ID, VKC_ROPE_INTERLEAVED, pb * ID, ID, 0, pb * ID, ID, 0, 0, RG, 0, 0, 0, 0.f};
        ok = vkc_matmul(glmc_tensor(&m->ix_wk[i]), ch->nrm, 0, ch->ikd, 0, n) && vkc_mla_lnorm(ch->ikd, ch->prm, ch->ik[i], &ln) &&
             (R == 0 || vkc_mla_rope(ch->ik[i], ch->cs, ch->ik[i], &rk)) &&
             vkc_copy(ch->kvd, kof, ch->ik[i], (size_t)pb * ID, (size_t)n * ID);
        *active = pb + n > c->index_topk || g_dsa_force;
        if (!ok || !*active) return ok && vkc_mla_attn(ml, &ch->sc, n, pb, 0, &ch->kv[i], NULL, 0, 1 + c->index_topk, NULL, 0,
                                                       ch->tmp, 0);
        VkcMlaRow qn = {n, 1, 0, D, 0, 0, D, 0, 0, D, 0, 0, 0, (int)ch->o_iqn[i], (int)ch->o_iqn[i] + D, 1, c->ix_eps};
        VkcEw ism = {VKC_EW_SSMAX, n * IH * ID, ID, IH, 0, 0, 0, 0, 0, 0, (int)ch->o_iss[i], 1.f};
        VkcMlaRow rq = {n * IH, IH, R, ID, VKC_ROPE_INTERLEAVED, 0, IH * ID, ID, 0, IH * ID, ID, 0, RG, 0, 0, 0, 0.f};
        VkcDsa ds = {n, pb, IH, ID, c->index_topk, g_dsa_force, 0, IH * ID, 0, IH, 0, ID, pb + n, 1 + c->index_topk,
                     1.f / sqrtf((float)ID), 1.f / sqrtf((float)IH)};
        ok = vkc_mla_lnorm(ch->nrm, ch->prm, ch->h2, &qn) && vkc_matmul(glmc_tensor(&m->ix_wq[i]), ch->h2, 0, ch->iq, 0, n) &&
             vkc_ew(ch->iq, ch->iq, NULL, ch->lp, ch->prm, &ism) &&
             (R == 0 || vkc_mla_rope(ch->iq, ch->cs, ch->iq, &rq)) &&
             vkc_matmul(glmc_tensor(&m->ix_wp[i]), ch->nrm, 0, ch->ihw, 0, n) &&
             vkc_dsa_select(ch->iq, ch->ihw, ch->ik[i], ch->isc, ch->sel, &ds);
    }
    return ok && vkc_mla_attn(ml, &ch->sc, n, pb, 0, &ch->kv[i], *active ? ch->sel : NULL, 0, 1 + c->index_topk, NULL, 0,
                              ch->tmp, 0);
}
/* silu(gate(h)) * up(h), then down: the shared expert (A2) or a dense layer's MLP */
static int glmc_mlp(GlmChain *ch, QT *g, QT *u, QT *d, VkcBuf *in, VkcBuf *out, int n) {
    int I = g->O;
    VkcEw p = {VKC_EW_SWIGLU, n * I, I, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return vkc_matmul(glmc_tensor(g), in, 0, ch->gs, 0, n) && vkc_matmul(glmc_tensor(u), in, 0, ch->us, 0, n) &&
           vkc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &p) && vkc_matmul(glmc_tensor(d), ch->hs, 0, out, 0, n);
}
/* x += routed + shared, as moe() leaves `out` (routed, then the shared expert) and
 * layer_forward_rows adds it */
static int glmc_combine(GlmChain *ch, Model *m, int n) {
    VkcEw p = {VKC_EW_COMBINE, n * m->c.hidden, m->c.hidden, 1, 1 | 2, 1, 0, 0, 0, 0, 0, 1.f};
    return vkc_ew(ch->x, ch->x, ch->routed, ch->ds, NULL, &p);
}

/* One chain's layers (lo..lo+n-1, on its device) for S rows of xh in chunks of `rows`,
 * the rows after the last of them back into xh. sel_in (the second device's chain): the
 * raw DSA selection rows the primary's last full layer made, and each chunk's on flag,
 * read by the first layers here when they reuse it; sel_out (the primary's, with a second
 * chain): where to keep them. 0 = not taken (*lost = 1: a frame failed, the chains off). */
static int glmc_forward_seg(Model *m, GlmChain *ch, float *xh, int S, int pos_base, int rows,
                            const int *sel_in, const unsigned char *on_in, int *sel_out, unsigned char *on_out, int *lost) {
    *lost = 0;
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, R = c->qk_rope, N = ch->n, lo = ch->lo, hi = lo + N;
    /* the layer after these on the CPU reuses the DSA selection of their last full layer
     * (a shared indexer layer): the selection comes back with the rows, into the CPU's */
    int hand_sel = hi < L && m->has_dsa && !glmc_full(m, hi), TK = c->index_topk;
    if (hand_sel && (int64_t)S * TK > m->dsa_scap) {
        int *sl = malloc((size_t)S * TK * sizeof(int)), *ns = malloc((size_t)S * sizeof(int));
        if (!sl || !ns) { free(sl); free(ns); return 0; }
        free(m->dsa_sel); free(m->dsa_nsel);
        m->dsa_sel = sl; m->dsa_nsel = ns; m->dsa_scap = (int)((int64_t)S * TK);
    }
    if (!glmc_scratch(ch, m, rows, pos_base + S)) {
        fprintf(stderr, "[VK] colibri chain: device memory for %d rows at %d positions refused; per-matrix path\n",
                rows, pos_base + S);
        ch->failed = 1;
        return 0;
    }
    vkc_gemm_rows(-1);
    /* the final rows wait here until every chunk is through: a lost device leaves xh the
     * forward's input, for the CPU to run again */
    float *outs = malloc((size_t)S * D * sizeof(float));
    if (!outs) return 0;
    float *inv = R ? malloc((size_t)(R / 2) * sizeof(float)) : NULL;
    for (int j = 0; j < R / 2; j++) inv[j] = c->rope_inv_on ? c->rope_inv[j] : powf(c->theta, -2.0f * j / R);   /* rope_interleave's */
    for (int c0 = 0, ci = 0; c0 < S; c0 += rows, ci++) {
        /* a served prompt's STOP or CANCEL between two chunks (prompt_break.h): not taken, and
         * the CPU's loop sees the stop before its first layer; the chunks before it are in the
         * KV (pulled), past the slot's length, which mux_submit leaves where it was */
        if (coli_prompt_break()) { free(inv); free(outs); return 0; }
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0;
        for (int s = 0; s < n && R; s++)    /* the CPU's own angles, cosines and sines */
            for (int j = 0; j < R / 2; j++) {
                float ang = (pb + s) * inv[j];
                float *cs = (float *)vkc_ptr(ch->cs) + (size_t)s * R + 2 * j;
                cs[0] = cosf(ang); cs[1] = sinf(ang);
            }
        if (c->ml4) for (int s = 0; s < n; s++) ((float *)vkc_ptr(ch->lp))[s] = logf((float)(pb + s) + 1.f);   /* SSMax's */
        if (!vkc_begin() || !vkc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float)) ||
            !glmc_push_kv(ch, m, pb, n)) goto lost;
        int ok = 1, pending = 0, pulled = lo, sel_on = 0;
        if (sel_in && on_in[ci]) {   /* the primary's selection, for the layers here that reuse it */
            ok = vkc_write(ch->sel, 0, sel_in + (size_t)c0 * (1 + TK), (size_t)n * (1 + TK) * sizeof(int));
            sel_on = 1;
        }
        for (int i = lo; i < hi && ok; i++) {
            Layer *l = &m->L[i];
            if (g_spec && g_prefetch && l->sparse && m->enr[i] > 0)      /* the CPU path's I/O hint */
                for (int z = 0; z < m->enr[i]; z++) if (!(n <= 4 && vk_reg_served(i, m->eroute[i][z]))) expert_prefetch(m, i, m->eroute[i][z]);
            if (pending) { ok = glmc_combine(ch, m, n); pending = 0; }
            size_t ko = (size_t)(i - lo) * ch->kvd_layer;
            ch->mla[i].kv16 = g_kv16;   /* read now: an oracle run turns KV16 off after the chain started */
            if (c->ml4) {
                ok = ok && glmc_norm(ch->x, ch->prm, ch->o_in[i], ch->nrm, n, D, c->eps) && glmc_ml4_attn(ch, m, i, n, pb, ko, &sel_on);
                goto attended;
            }
            ok = ok && glmc_norm(ch->x, ch->prm, ch->o_in[i], ch->nrm, n, D, c->eps) &&
                 (ch->ks.on ? vkc_kv_mla_qkv(&ch->ks, i - lo, &ch->mla[i], &ch->sc, ch->nrm, 0, n, pb, ch->cs, &ch->kv[i], &ch->kvtmp,
                                             ch->kvd, ko)
                            : vkc_mla_qkv(&ch->mla[i], &ch->sc, ch->nrm, 0, n, pb, ch->cs, &ch->kv[i], ch->kvd, ko));
            if (ok && glmc_full(m, i)) ok = glmc_dsa(ch, m, i, n, pb, &sel_on);
            if (ok && ch->ks.on)   /* the split: the core over the device's blocks and the host's rows */
                ok = vkc_kv_mla_attn(&ch->ks, i - lo, &ch->mla[i], &ch->sc, n, pb, 0, &ch->kv[i], sel_on ? ch->sel : NULL, 0,
                                     1 + c->index_topk, NULL, 0, ch->tmp, 0, glmc_lat(m->kv, i), glmc_rope(m->kv, i));
            else ok = ok && vkc_mla_attn(&ch->mla[i], &ch->sc, n, pb, 0, &ch->kv[i], sel_on ? ch->sel : NULL, 0,
                                         1 + c->index_topk, NULL, 0, ch->tmp, 0);
        attended:;
            VkcEw add = {VKC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            ok = ok && vkc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add) &&
                 glmc_norm(ch->x, ch->prm, ch->o_post[i], ch->h2, n, D, c->eps);
            if (!ok) break;
            if (!l->sparse) {                                  /* a dense layer: its MLP here, no host step */
                ok = glmc_mlp(ch, &l->gate_proj, &l->up_proj, &l->down_proj, ch->h2, ch->tmp, n) &&
                     vkc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add);
                continue;
            }
            /* A1; while it runs, the tier loads the experts this layer will likely
             * stream (a big prompt chunk only) */
            ok = vkc_copy(ch->h2d, 0, ch->h2, 0, (size_t)n * D) && vkc_submit(0);
            if (ok) vkt_stream_prefetch(i, n);
            ok = ok && vkc_finish();
            if (!ok) break;
            glmc_pull_kv(ch, m, pulled, i + 1, pb, n); pulled = i + 1;
            /* A2: the shared expert, while the host computes the routed experts */
            ok = vkc_begin() && glmc_mlp(ch, &l->sh_gate, &l->sh_up, &l->sh_down, ch->h2, ch->ds, n) && vkc_submit(0);
            double t1 = now_s();
            moe(m, l, i, (float *)vkc_ptr(ch->h2d), n, ch->host_routed, 0);
            memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)n * D * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && vkc_begin();
            pending = 1;
        }
        int keep_sel = hand_sel || sel_out;
        if (ok && pending) ok = glmc_combine(ch, m, n);
        ok = ok && vkc_copy(ch->xd, 0, ch->x, 0, (size_t)n * D) &&
             (!keep_sel || !sel_on || vkc_copy(ch->seld, 0, ch->sel, 0, (size_t)n * (1 + TK))) && vkc_submit(1);
        if (!ok) goto lost;
        glmc_pull_kv(ch, m, pulled, hi, pb, n);
        memcpy(outs + (size_t)c0 * D, vkc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        if (sel_out) {   /* the raw rows, for the second device's chain */
            on_out[ci] = (unsigned char)sel_on;
            if (sel_on) memcpy(sel_out + (size_t)c0 * (1 + TK), vkc_ptr(ch->seld), (size_t)n * (1 + TK) * sizeof(int));
        }
        for (int s = 0; hand_sel && s < n; s++) {   /* in the CPU's form: a count (0 = every position), the positions */
            const int *sr = (const int *)vkc_ptr(ch->seld) + (size_t)s * (1 + TK);
            int k = sel_on && sr[0] > 0 ? (sr[0] < TK ? sr[0] : TK) : 0;
            if (k) memcpy(m->dsa_sel + (size_t)(c0 + s) * TK, sr + 1, (size_t)k * sizeof(int));
            m->dsa_nsel[c0 + s] = k;
        }
        for (int i = lo; i < hi; i++) { ch->kv_valid[i] = pb + n; vkc_kv_done(&ch->ks, i - lo, pb + n); }
    }
    memcpy(xh, outs, (size_t)S * D * sizeof(float));
    free(inv); free(outs);
    ch->forwards++;
    return N;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    free(inv); free(outs);
    vkc_frame_failed("glm", pos_base, S);   /* the device lost only when it said so (#2793) */
    g_vk_chain = 0; ch->failed = 1;
    { GlmChain *o = glmc_of(m, !ch->d); if (o) o->failed = 1; }
    fprintf(stderr, "[VK] %s chain: the device was lost; the CPU runs this forward again and from here on "
                    "(the KV cache is the host's: there is no state to rebuild)\n", glmc_name(ch));
    *lost = 1;
    return 0;
}

/* The devices' layers (every layer, or the primary's first n of a partial chain and the
 * second device's after them) for S rows of xh (positions pos_base..), the rows after the
 * last of them back into xh. Returns how many layers ran: L, or fewer (the caller's CPU
 * loop runs the rest from xh); 0 = not taken: the CPU runs the forward (from xh, as it
 * came in). */
static int glmc_forward(Model *m, float *xh, int S, int pos_base) {
    if (!g_vk_chain) return 0;
    if (g_vk_chain == COLI_VK_CHAIN_PREFILL && S <= 2) return 0;   /* prompts only: decode on the CPU */
    if (g_pilot || g_pilot_real || g_looka || g_kv8 || g_tq || (exact_verify_on() && g_spec_live)) return 0;
    GlmChain *ch = (GlmChain *)m->vkchain, *ch2 = (GlmChain *)m->vkchain2;
    if (!ch || !ch->ok || ch->failed || vkc_lost()) return 0;
    if (ch2 && (!ch2->ok || ch2->failed || ch2->lo != ch->lo + ch->n)) ch2 = NULL;
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, TK = c->index_topk;
    if (!m->kv || (m->has_dsa && !m->Ic)) return 0;
    for (int i = 0; i < L; i++) if (m->kv_start[i] != 0 || !glmc_rows_ok(m->kv, i, c->qk_rope)) return 0;
    /* the rows this step writes: a mirror of the bound state beside a chain's own (a
     * multiplexed step's) holds them no longer */
    for (int d = 0; d < 2; d++) { GlmChain *x = glmc_of(m, d); if (x) glmc_mux_lower(x, m->kv, x->lo, x->lo + x->n, pos_base); }
    /* the chunk: the smaller of the two chains' (the selection crosses chunk by chunk) */
    int mirror_ok = glmc_mirror(ch, m, pos_base + S, 1);
    int CH = mirror_ok ? glmc_chunk_rows(ch, m) : 1;
    if (ch2 && mirror_ok) {
        vkc_device(1);
        if (!glmc_mirror(ch2, m, pos_base + S, 1)) ch2 = NULL;
        else { int CH2 = glmc_chunk_rows(ch2, m); if (CH2 < CH) CH = CH2; }
        vkc_device(0);
    }
    if (m->has_dsa && (pos_base + S > TK || g_dsa_force)) {   /* the scores' scratch: rows x context */
        int64_t lim = ((int64_t)32 << 20) / (pos_base + S);
        if (lim < CH) CH = lim < 1 ? 1 : (int)lim;
    }
    int rows = S < CH ? S : CH;
    if (ch->ks.on && rows > ch->ks.chunk) rows = ch->ks.chunk;   /* a step's rows fit the split's window */
    if (ch2 && ch2->ks.on && rows > ch2->ks.chunk) rows = ch2->ks.chunk;
    if (!mirror_ok) {
        fprintf(stderr, "[VK] colibri chain: device memory for %d rows at %d positions refused; per-matrix path\n",
                rows, pos_base + S);
        ch->failed = 1;
        return 0;
    }
    /* the second device's first layer reusing the primary's last selection: it crosses */
    int cross = ch2 && m->has_dsa && !glmc_full(m, ch2->lo);
    int nch = (S + rows - 1) / rows;
    int *sel = cross ? malloc((size_t)S * (1 + TK) * sizeof(int)) : NULL;
    unsigned char *on = cross ? calloc((size_t)nch, 1) : NULL;
    float *keep = ch2 ? malloc((size_t)S * D * sizeof(float)) : NULL;   /* the rows as they came in */
    if ((cross && (!sel || !on)) || (ch2 && !keep)) { free(sel); free(on); free(keep); ch2 = NULL; sel = NULL; on = NULL; keep = NULL; cross = 0; }
    if (keep) memcpy(keep, xh, (size_t)S * D * sizeof(float));
    int lost = 0;
    int n = glmc_forward_seg(m, ch, xh, S, pos_base, rows, NULL, NULL, sel, on, &lost);
    if (!n || !ch2) { free(sel); free(on); free(keep); return n; }
    vkc_device(1);
    int n2 = glmc_forward_seg(m, ch2, xh, S, pos_base, rows, sel, on, NULL, NULL, &lost);
    vkc_device(0);
    free(sel); free(on);
    if (lost) { memcpy(xh, keep, (size_t)S * D * sizeof(float)); free(keep); return 0; }
    free(keep);
    if (!n2) {   /* declined: the CPU runs its layers this step (their mirror follows) */
        for (int i = ch2->lo; i < ch2->lo + ch2->n; i++) {
            if (ch2->kv_valid[i] > pos_base) ch2->kv_valid[i] = pos_base;
            vkc_kv_lower(&ch2->ks, i - ch2->lo, pos_base);
        }
        /* the CPU's layer after the primary's reuses its selection: the CPU form is there
         * only when the primary handed it over (its next layer is the second device's) */
        return n;
    }
    return n + n2;
}

/* ---- a multiplexed decode step: one row from each of several conversations -------- */
/* KV_SLOTS' batched decode (step_decode_batch): row s is the next token of conversation
 * kvs[s] at its own position pos[s]. Everything but the attention core is the batch's,
 * as in glmc_forward_seg; the new KV rows go to each conversation's mirror and the core
 * runs one row at a time over it (vkc_mla_attn_rows). A conversation's mirror is the
 * chain's own when the chain holds it, else one of up to COLI_VK_CHAIN_MUX (default 16,
 * 0: these steps on the CPU) beside it, whole (never split), each with its watermarks;
 * past that count, or the device's room, the one read longest ago gives way. The DSA
 * selection is per row too (each over its own conversation's index keys). */
static int g_glmc_mux = -1;
static int glmc_mux_n(void) {
    if (g_glmc_mux < 0) {
        const char *e = getenv("COLI_VK_CHAIN_MUX");
        int v = e && *e ? atoi(e) : GLMC_MUX_MAX;
        g_glmc_mux = v < 0 ? 0 : v > GLMC_MUX_MAX ? GLMC_MUX_MAX : v;
    }
    return g_glmc_mux;
}
static size_t glmc_mux_bytes(GlmChain *ch, Model *m, int cap) {
    Cfg *c = &m->c; size_t b = 0;
    for (int i = ch->lo; i < ch->lo + ch->n && cap > 0; i++)
        b += vkc_fit_buf((size_t)cap * c->kv_lora * sizeof(float)) + (c->qk_rope ? vkc_fit_buf((size_t)cap * c->qk_rope * sizeof(float)) : 0) +
             (glmc_full(m, i) ? vkc_fit_buf((size_t)cap * c->index_hd * sizeof(float)) : 0);
    return b;
}
static void glmc_mux_free(GlmChain *ch, GlmcMirror *v) {
    for (int i = ch->lo; i < ch->lo + ch->n && v->kv; i++) {
        vkc_free(v->kv[i].lat); vkc_free(v->kv[i].rope); vkc_free(v->ik[i]);
        v->kv[i] = (VkcMlaCache){NULL, NULL, 0, 0}; v->ik[i] = NULL; v->kv_valid[i] = 0;
    }
    v->owner = NULL; v->cap = 0;
}
/* Conversation k's mirror beside the chain's own, with room for `need` positions: the
 * one that holds it, else a free one, else the one read longest ago (not by this step).
 * NULL: none to take, or no room on the device. */
static GlmcMirror *glmc_mux_get(GlmChain *ch, Model *m, KVState *k, int need) {
    Cfg *c = &m->c; int L = c->n_layers, n = glmc_mux_n();
    GlmcMirror *v = NULL, *fr = NULL, *old = NULL;
    for (int j = 0; j < n && !v; j++) {
        GlmcMirror *x = &ch->mux[j];
        if (x->owner == k) v = x;
        else if (!x->owner) { if (!fr) fr = x; }
        else if (x->used != ch->mux_steps && (!old || x->used < old->used)) old = x;
    }
    if (!v) {
        if (!(v = fr ? fr : old)) return NULL;
        if (v->owner) ch->mux_evict++;   /* its buffers stay, for the conversation that takes it */
        if (!v->kv) {
            v->kv = calloc(L, sizeof *v->kv); v->ik = calloc(L, sizeof *v->ik); v->kv_valid = calloc(L, sizeof *v->kv_valid);
            if (!v->kv || !v->ik || !v->kv_valid) {
                free(v->kv); free(v->ik); free(v->kv_valid); v->kv = NULL; v->ik = NULL; v->kv_valid = NULL;
                return NULL;
            }
        }
        v->owner = k;
        for (int i = ch->lo; i < ch->lo + ch->n; i++) v->kv_valid[i] = 0;
    }
    v->used = ch->mux_steps;
    if (v->cap >= need) return v;
    int cap = 256; while (cap < need) cap *= 2;
    if (cap > k->max_t) cap = k->max_t;
    size_t room = (vkc_dev_avail() + glmc_mux_bytes(ch, m, v->cap)) / 10 * 8;   /* a fifth for the rest, as the split */
    glmc_mux_free(ch, v);
    if (cap < need || glmc_mux_bytes(ch, m, cap) > room) return NULL;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) {
        v->kv[i].lat = vkc_buf((size_t)cap * c->kv_lora * sizeof(float), VKC_DEV);
        v->kv[i].rope = c->qk_rope > 0 ? vkc_buf((size_t)cap * c->qk_rope * sizeof(float), VKC_DEV) : NULL;
        v->kv[i].cap = cap;
        if (glmc_full(m, i)) v->ik[i] = vkc_buf((size_t)cap * c->index_hd * sizeof(float), VKC_DEV);
        if (!v->kv[i].lat || (c->qk_rope > 0 && !v->kv[i].rope) || (glmc_full(m, i) && !v->ik[i])) { glmc_mux_free(ch, v); return NULL; }
    }
    v->owner = k; v->cap = cap;
    return v;
}
/* Record the uploads that make mirror v conversation k's below position p. */
static int glmc_mux_push(GlmChain *ch, Model *m, GlmcMirror *v, KVState *k, int p) {
    Cfg *c = &m->c; int ok = 1, K = c->kv_lora, R = c->qk_rope, ID = c->index_hd;
    for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {
        int t0 = v->kv_valid[i], n = p - t0;
        if (n > 0) {
            ok = vkc_kv_write(v->kv[i].lat, (size_t)t0 * K, glmc_at(glmc_lat(k, i), (size_t)t0 * K), (size_t)n * K, g_kv16) &&
                 (R == 0 || vkc_kv_write(v->kv[i].rope, (size_t)t0 * R, glmc_at(glmc_rope(k, i), (size_t)t0 * R), (size_t)n * R, g_kv16)) &&
                 (!glmc_full(m, i) || vkc_write(v->ik[i], (size_t)t0 * ID, coli_kv_row(k->Ic[i], t0, ID), (size_t)n * ID * sizeof(float)));
            ch->mux_up += (unsigned long long)n;
        }
        v->kv_valid[i] = p;
    }
    return ok;
}
/* The new rows of layers [from, to) into each row's conversation (after their frame's wait). */
static void glmc_mux_pull(GlmChain *ch, Model *m, int from, int to, int S, KVState *const *kvs, const int *pos) {
    Cfg *c = &m->c; int K = c->kv_lora, R = c->qk_rope, ID = c->index_hd;
    for (int i = from; i < to; i++) {
        const float *kv = (const float *)vkc_ptr(ch->kvd) + (size_t)(i - ch->lo) * ch->kvd_layer;
        for (int s = 0; s < S; s++) {
            glmc_put((void *const *)kvs[s]->Lc8, kvs[s]->Lc, i, pos[s], K, kv + (size_t)s * K);
            if (R) glmc_put((void *const *)kvs[s]->Rc8, kvs[s]->Rc, i, pos[s], R, kv + (size_t)S * K + (size_t)s * R);
            if (glmc_full(m, i))
                memcpy(coli_kv_row(kvs[s]->Ic[i], pos[s], ID), kv + (size_t)S * (K + R) + (size_t)s * ID, ID * sizeof(float));
        }
    }
}
/* glmc_dsa for the rows of a multiplexed step: each row's index key into its mirror (and
 * the host's copy), each row's selection over its own conversation's keys into sel's row
 * (the select writes -1, every position, while a row's context is within index_topk) */
static int glmc_mux_dsa(GlmChain *ch, Model *m, int i, int S, const int *pos, GlmcMirror *const *mir, int ctx) {
    Cfg *c = &m->c; int IH = c->index_nh, ID = c->index_hd, R = c->qk_rope, SR = 1 + c->index_topk;
    size_t kof = (size_t)(i - ch->lo) * ch->kvd_layer + (size_t)S * (c->kv_lora + R);
    VkcMlaRow ln = {S, 1, 0, ID, 0, 0, ID, 0, 0, ID, 0, 0, 0, (int)ch->o_ixw[i], (int)ch->o_ixb[i], 1, 1e-6f};
    VkcMlaRow rk = {S, 1, R, ID, VKC_ROPE_INTERLEAVED, 0, ID, 0, 0, ID, 0, 0, R, 0, 0, 0, 0.f};
    VkcMlaRow rq = {S * IH, IH, R, ID, VKC_ROPE_INTERLEAVED, 0, IH * ID, ID, 0, IH * ID, ID, 0, R, 0, 0, 0, 0.f};
    int ok = vkc_matmul(glmc_tensor(&m->ix_wk[i]), ch->nrm, 0, ch->ikd, 0, S) &&
             vkc_mla_lnorm(ch->ikd, ch->prm, ch->mik, &ln) &&
             (R == 0 || vkc_mla_rope(ch->mik, ch->cs, ch->mik, &rk)) &&
             vkc_copy(ch->kvd, kof, ch->mik, 0, (size_t)S * ID);
    for (int s = 0; ok && s < S; s++) ok = vkc_copy(mir[s]->ik[i], (size_t)pos[s] * ID, ch->mik, (size_t)s * ID, ID);
    ok = ok && vkc_matmul(glmc_tensor(&m->ix_wq[i]), ch->sc.qa, 0, ch->iq, 0, S) &&
         (R == 0 || vkc_mla_rope(ch->iq, ch->cs, ch->iq, &rq)) &&
         vkc_matmul(glmc_tensor(&m->ix_wp[i]), ch->nrm, 0, ch->ihw, 0, S);
    for (int s = 0; ok && s < S; s++) {
        VkcDsa ds = {1, pos[s], IH, ID, c->index_topk, g_dsa_force, s * IH * ID, IH * ID, s * IH, IH, 0, ID, ctx, SR,
                     1.f / sqrtf((float)ID), 1.f / sqrtf((float)IH)};
        ok = vkc_dsa_select(ch->iq, ch->ihw, mir[s]->ik[i], ch->isc, ch->msel, &ds) &&
             vkc_copy(ch->sel, (size_t)s * SR, ch->msel, 0, SR);
    }
    return ok;
}
/* One chain's layers for the S rows of a multiplexed step (one chunk), the rows after the
 * last of them back into xh. sel_in/on_in, sel_out/on_out: glmc_forward_seg's crossing
 * selection. 0 = not taken (*lost = 1: a frame failed, the chains off). */
static int glmc_mux_seg(Model *m, GlmChain *ch, float *xh, int S, KVState *const *kvs, const int *pos,
                        const int *sel_in, int on_in, int *sel_out, int *on_out, int *lost) {
    *lost = 0;
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, K = c->kv_lora, R = c->qk_rope, ID = c->index_hd;
    int TK = c->index_topk, SR = 1 + TK, N = ch->n, lo = ch->lo, hi = lo + N, ctx = 0;
    for (int s = 0; s < S; s++) if (pos[s] + 1 > ctx) ctx = pos[s] + 1;
    int hand_sel = hi < L && m->has_dsa && !glmc_full(m, hi);
    if (hand_sel && (int64_t)S * TK > m->dsa_scap) {
        int *sl = malloc((size_t)S * TK * sizeof(int)), *ns = malloc((size_t)S * sizeof(int));
        if (!sl || !ns) { free(sl); free(ns); return 0; }
        free(m->dsa_sel); free(m->dsa_nsel);
        m->dsa_sel = sl; m->dsa_nsel = ns; m->dsa_scap = (int)((int64_t)S * TK);
    }
    /* each row's mirror: the chain's own when it holds that conversation, else one beside it */
    GlmcMirror own = {ch->owner, ch->cap, ch->kv, ch->ik, ch->kv_valid, 0};
    GlmcMirror **mir = malloc((size_t)S * sizeof *mir);
    VkcMlaCache **cl = malloc((size_t)S * sizeof *cl);
    float *inv = R ? malloc((size_t)(R / 2) * sizeof(float)) : NULL;
    if (!mir || !cl || (R && !inv)) { free(mir); free(cl); free(inv); return 0; }
    ch->mux_steps++;
    int ok = 1;
    for (int s = 0; s < S && ok; s++)
        ok = (mir[s] = kvs[s] == ch->owner && ch->cap >= pos[s] + 1 ? &own : glmc_mux_get(ch, m, kvs[s], pos[s] + 1)) != NULL;
    ok = ok && glmc_scratch(ch, m, S, ctx) && glmc_res(&ch->mtmp.lat, (size_t)S * K, VKC_DEV) &&
         (R == 0 || glmc_res(&ch->mtmp.rope, (size_t)S * R, VKC_DEV)) &&
         (!m->has_dsa || (glmc_res(&ch->mik, (size_t)S * ID, VKC_DEV) && glmc_res(&ch->msel, SR, VKC_DEV)));
    if (!ok) {
        if (!ch->mux_noted++)
            fprintf(stderr, "[VK] %s chain: no device room for the KV of %d conversations at once; such steps run on the CPU\n",
                    glmc_name(ch), S);
        free(mir); free(cl); free(inv);
        return 0;
    }
    ch->mtmp.cap = S;
    vkc_gemm_rows(-1);
    for (int j = 0; j < R / 2; j++) inv[j] = c->rope_inv_on ? c->rope_inv[j] : powf(c->theta, -2.0f * j / R);   /* rope_interleave's */
    for (int s = 0; s < S && R; s++)    /* the CPU's own angles, cosines and sines, at each row's position */
        for (int j = 0; j < R / 2; j++) {
            float ang = pos[s] * inv[j];
            float *cs = (float *)vkc_ptr(ch->cs) + (size_t)s * R + 2 * j;
            cs[0] = cosf(ang); cs[1] = sinf(ang);
        }
    /* a turn that went back: every mirror of these conversations below the rows' positions */
    for (int i = lo; i < hi; i++) glmc_cpu_rows(m, i, kvs, pos, 0, S);
    if (!vkc_begin() || !vkc_write(ch->x, 0, xh, (size_t)S * D * sizeof(float))) goto lost;
    for (int s = 0; s < S; s++) if (!glmc_mux_push(ch, m, mir[s], kvs[s], pos[s])) goto lost;
    int pending = 0, pulled = lo, sel_on = 0;
    if (sel_in && on_in) {   /* the primary's selection, for the layers here that reuse it */
        ok = vkc_write(ch->sel, 0, sel_in, (size_t)S * SR * sizeof(int));
        sel_on = 1;
    }
    for (int i = lo; i < hi && ok; i++) {
        Layer *l = &m->L[i];
        if (g_spec && g_prefetch && l->sparse && m->enr[i] > 0)      /* the CPU path's I/O hint */
            for (int z = 0; z < m->enr[i]; z++) if (!(S <= 4 && vk_reg_served(i, m->eroute[i][z]))) expert_prefetch(m, i, m->eroute[i][z]);
        if (pending) { ok = glmc_combine(ch, m, S); pending = 0; }
        size_t ko = (size_t)(i - lo) * ch->kvd_layer;
        ch->mla[i].kv16 = g_kv16;
        ok = ok && glmc_norm(ch->x, ch->prm, ch->o_in[i], ch->nrm, S, D, c->eps) &&
             vkc_mla_qkv(&ch->mla[i], &ch->sc, ch->nrm, 0, S, 0, ch->cs, &ch->mtmp, ch->kvd, ko);
        for (int s = 0; ok && s < S; s++) {   /* the new rows into their conversations' mirrors */
            cl[s] = &mir[s]->kv[i];
            ok = vkc_copy(cl[s]->lat, (size_t)pos[s] * K, ch->mtmp.lat, (size_t)s * K, K) &&
                 (R == 0 || vkc_copy(cl[s]->rope, (size_t)pos[s] * R, ch->mtmp.rope, (size_t)s * R, R));
        }
        if (ok && glmc_full(m, i)) { ok = glmc_mux_dsa(ch, m, i, S, pos, mir, ctx); sel_on = 1; }
        ok = ok && vkc_mla_attn_rows(&ch->mla[i], &ch->sc, S, pos, cl, sel_on ? ch->sel : NULL, 0, SR, ch->tmp, 0);
        VkcEw add = {VKC_EW_ADD, S * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        ok = ok && vkc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add) &&
             glmc_norm(ch->x, ch->prm, ch->o_post[i], ch->h2, S, D, c->eps);
        if (!ok) break;
        if (!l->sparse) {                                  /* a dense layer: its MLP here, no host step */
            ok = glmc_mlp(ch, &l->gate_proj, &l->up_proj, &l->down_proj, ch->h2, ch->tmp, S) &&
                 vkc_ew(ch->x, ch->x, ch->tmp, NULL, NULL, &add);
            continue;
        }
        ok = vkc_copy(ch->h2d, 0, ch->h2, 0, (size_t)S * D) && vkc_submit(0) && vkc_finish();   /* A1 */
        if (!ok) break;
        glmc_mux_pull(ch, m, pulled, i + 1, S, kvs, pos); pulled = i + 1;
        /* A2: the shared expert, while the host computes the routed experts */
        ok = vkc_begin() && glmc_mlp(ch, &l->sh_gate, &l->sh_up, &l->sh_down, ch->h2, ch->ds, S) && vkc_submit(0);
        double t1 = now_s();
        moe(m, l, i, (float *)vkc_ptr(ch->h2d), S, ch->host_routed, 0);
        memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)S * D * sizeof(float));
        ch->host_ms += (now_s() - t1) * 1e3;
        ok = ok && vkc_begin();
        pending = 1;
    }
    int keep_sel = hand_sel || sel_out;
    if (ok && pending) ok = glmc_combine(ch, m, S);
    ok = ok && vkc_copy(ch->xd, 0, ch->x, 0, (size_t)S * D) &&
         (!keep_sel || !sel_on || vkc_copy(ch->seld, 0, ch->sel, 0, (size_t)S * SR)) && vkc_submit(1);
    if (!ok) goto lost;
    glmc_mux_pull(ch, m, pulled, hi, S, kvs, pos);
    memcpy(xh, vkc_ptr(ch->xd), (size_t)S * D * sizeof(float));
    if (sel_out) {   /* the raw rows, for the second device's chain */
        *on_out = sel_on;
        if (sel_on) memcpy(sel_out, vkc_ptr(ch->seld), (size_t)S * SR * sizeof(int));
    }
    for (int s = 0; hand_sel && s < S; s++) {   /* in the CPU's form: a count (0 = every position), the positions */
        const int *sr = (const int *)vkc_ptr(ch->seld) + (size_t)s * SR;
        int k = sel_on && sr[0] > 0 ? (sr[0] < TK ? sr[0] : TK) : 0;
        if (k) memcpy(m->dsa_sel + (size_t)s * TK, sr + 1, (size_t)k * sizeof(int));
        m->dsa_nsel[s] = k;
    }
    for (int s = 0; s < S; s++) for (int i = lo; i < hi; i++) mir[s]->kv_valid[i] = pos[s] + 1;
    free(mir); free(cl); free(inv);
    ch->forwards++; ch->mux_fw++; ch->mux_rows += (unsigned long long)S;
    return N;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    free(mir); free(cl); free(inv);
    vkc_frame_failed("glm", -1, S);   /* the device lost only when it said so (#2793) */
    g_vk_chain = 0; ch->failed = 1;
    { GlmChain *o = glmc_of(m, !ch->d); if (o) o->failed = 1; }
    fprintf(stderr, "[VK] %s chain: the device was lost in a multiplexed step; the CPU runs it again and from here on "
                    "(the KV caches are the host's: there is no state to rebuild)\n", glmc_name(ch));
    *lost = 1;
    return 0;
}
/* The devices' layers for a multiplexed decode step (glmc_forward's contract: how many
 * layers ran, 0 = not taken). A single row of the bound state is the chain's own step
 * (glmc_forward), unless a mirror beside the chain's holds that conversation and the
 * chain's own does not. */
static int glmc_forward_rows(Model *m, float *xh, int S, KVState *const *kvs, const int *pos) {
    if (!g_vk_chain || g_vk_chain == COLI_VK_CHAIN_PREFILL || !glmc_mux_n() || S < 1 || m->c.ml4) return 0;
    if (g_pilot || g_pilot_real || g_looka || g_kv8 || g_tq || (exact_verify_on() && g_spec_live)) return 0;
    GlmChain *ch = (GlmChain *)m->vkchain, *ch2 = (GlmChain *)m->vkchain2;
    if (!ch || !ch->ok || ch->failed || vkc_lost() || ch->ks.on) return 0;
    if (ch2 && (!ch2->ok || ch2->failed || ch2->lo != ch->lo + ch->n || ch2->ks.on)) ch2 = NULL;
    if (S == 1 && kvs[0] == m->kv) {
        int held = 0;
        for (int j = 0; j < GLMC_MUX_MAX; j++) held |= ch->mux[j].owner == kvs[0];
        if (!held || ch->owner == kvs[0]) return 0;
    }
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, TK = c->index_topk, ctx = 0;
    for (int s = 0; s < S; s++) {
        KVState *k = kvs[s];
        if (!k || (m->has_dsa && !k->Ic) || pos[s] < 0 || pos[s] >= k->max_t) return 0;
        for (int i = 0; i < L; i++)
            if (k->kv_start[i] != 0 || !glmc_rows_ok(k, i, c->qk_rope) || (glmc_full(m, i) && !k->Ic[i])) return 0;
        if (pos[s] + 1 > ctx) ctx = pos[s] + 1;
    }
    /* one chunk: the chains' rows, and the DSA scores' scratch (rows x context) */
    int CH = glmc_chunk_rows(ch, m);
    if (ch2) { vkc_device(1); int CH2 = glmc_chunk_rows(ch2, m); vkc_device(0); if (CH2 < CH) CH = CH2; }
    if (S > CH || (m->has_dsa && (int64_t)S * ctx > ((int64_t)32 << 20))) return 0;
    int cross = ch2 && m->has_dsa && !glmc_full(m, ch2->lo), on = 0, lost = 0;
    int *sel = cross ? malloc((size_t)S * (1 + TK) * sizeof(int)) : NULL;
    float *keep = ch2 ? malloc((size_t)S * D * sizeof(float)) : NULL;   /* the rows as they came in */
    if ((cross && !sel) || (ch2 && !keep)) { free(sel); free(keep); ch2 = NULL; sel = NULL; keep = NULL; }
    if (keep) memcpy(keep, xh, (size_t)S * D * sizeof(float));
    int n = glmc_mux_seg(m, ch, xh, S, kvs, pos, NULL, 0, sel, &on, &lost);
    if (!n || !ch2) { free(sel); free(keep); return n; }
    vkc_device(1);
    int n2 = glmc_mux_seg(m, ch2, xh, S, kvs, pos, sel, on, NULL, NULL, &lost);
    vkc_device(0);
    free(sel);
    if (lost) { memcpy(xh, keep, (size_t)S * D * sizeof(float)); free(keep); return 0; }
    free(keep);
    return n + n2;   /* n2 0, declined: the CPU runs those layers (their mirrors follow, glmc_cpu_rows) */
}

static void glmc_report(Model *m) {
    for (int d = 0; d < 2 && m; d++) {
        GlmChain *ch = glmc_of(m, d);
        if (!ch || !ch->ok || !ch->forwards) continue;
        int was = vkc_device(d);
        VkcStats st; vkc_stats(&st);
        fprintf(stderr, "[VK] %s chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                        "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %.1f MiB on the device\n",
                glmc_name(ch), ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, ch->host_ms,
                st.dev_bytes / 1048576.0);
        if (ch->mux_fw) {
            int held = 0;
            for (int j = 0; j < GLMC_MUX_MAX; j++) held += ch->mux[j].owner != NULL;
            fprintf(stderr, "[VK] %s chain: %llu multiplexed steps (%llu rows), %d conversation mirrors beside its own, "
                            "%llu rows uploaded to them, %llu evicted\n",
                    glmc_name(ch), ch->mux_fw, ch->mux_rows, held, ch->mux_up, ch->mux_evict);
        }
        vkc_kv_report(&ch->ks);
        vkc_prof_print();
        vkc_device(was);
    }
}
static Model *g_glmc_model;
static void glmc_report_atexit(void) { glmc_report(g_glmc_model); }

/* COLI_VK_CHAIN at startup, right after the load: before the pins, the RAM cap and the
 * tier (the trunk's device copies count as used): the decision, the pipelines, the fit
 * (how many layers the device holds), COLI_VK_DENSE_HOST's decision for those layers
 * (glm_dho_start), the tensors layer by layer, then the tail's host copies and the RAM
 * given back (glm_dho_finish). Without a fit (the chain off) glm_dho_start does as before. */
static void glmc_start(Model *m) {
    if (!g_vulkan) return;
    int tier_on = vkt_wanted() && g_vk_experts != 0 && m->c.n_experts > 0;
    int on = coli_vk_chain_decide("colibri", tier_on, COLI_VK_CHAIN_UNMEASURED);
    const char *no = NULL;
#ifdef COLI_CUDA
    if (on && g_cuda_enabled) no = "the CUDA backend is on and keeps the trunk";
#endif
    if (on && !no && (g_kv8 || g_tq)) no = "a quantized KV cache (KV8, KV_TQ) stays on the CPU";
    if (on && !no && g_pilot) no = "PILOT prefetch reads the residual on the host";
    if (on && !no && m->lora) no = "a LoRA adapter (ADAPTER) is added on the host";
    const char *why = on && !no ? glmc_check(m) : NULL;
    if (why) fprintf(stderr, "[VK] colibri chain: %s; per-matrix path\n", why);
    /* the fit before anything of the chain is on the device (its pools' first blocks are
     * the fit's own granularity, as coli plan counts them) */
    if (on && !no && !why) glmc_fit_plan(m);
    if (on && !no && !(g_glmc_inited = vkc_init())) no = "the chain's pipelines did not come up";
    if (on && !no && !vkc_mla_ready()) no = "the MLA shaders are missing (chain_mla, chain_hgemv, chain_dsa)";
    if (no) fprintf(stderr, "[VK] colibri: %s: the dense chain stays off\n", no);
    if (no) g_glmc_fitted = 0;   /* no chain after all: everything as before */
    glm_dho_start(m);
    if (!g_glmc_fitted) return;
    int n0 = g_glmc_fit.n;
    if (g_glmc_fit.n > 0 && glmc_setup(m)) g_vk_chain = on;
    if (g_glmc_fit2_on) {
        GlmChain *ch = (GlmChain *)m->vkchain;
        vkc_device(1);
        if (!g_vk_chain || !ch || ch->n < n0) {
            /* the primary placed fewer layers than its fit: the second device's would not
             * follow them, so they stay on the CPU too */
            fprintf(stderr, "[VK] colibri chain: the primary device stopped before layer %d; layers %d..%d stay on the CPU, "
                            "not on the second device\n", n0, n0, n0 + g_glmc_fit2.n - 1);
            g_glmc_fit2_on = 0;
            vkc_shutdown();
        } else {
            if (!glmc_setup_dev(m, 1)) { g_glmc_fit2_on = 0; vkc_shutdown(); }
            vkc_fit_placed("colibri dev2", &g_glmc_fit2);
        }
        vkc_device(0);
    }
    g_glmc_partial = vkc_fit_partial(&g_glmc_fit);
    for (int i = 0; i < g_glmc_fit.n; i++) g_glmc_lazy += g_glmc_mir[i];   /* for the tier (vk_tier_start) */
    vkc_fit_placed("colibri", &g_glmc_fit);
    glm_dho_finish(m);
}
/* A partial chain at exit: the matrices the device holds, which must be the ones the
 * setup placed (the per-matrix path put nothing of a CPU layer or the tail there). */
static void glmc_held_atexit(void) {
    size_t w = 0, nt = 0;
    coli_vk_mem_info(&w, &nt);
    fprintf(stderr, "[VK] colibri chain: %d of %d layers held at exit: %zu B of matrices on the device\n",
            g_glmc_fit.n, g_glmc_fit.L, w);
}
/* After the tier's: at exit the report runs first, then the chain goes, then the device. */
static void glmc_atexit(Model *m) {
    if (!g_glmc_inited) return;
    atexit(vkc_shutdown_all);
    if (g_vk_chain) { g_glmc_model = m; atexit(glmc_report_atexit); }
    if (g_glmc_fitted && g_glmc_partial) atexit(glmc_held_atexit);
}
