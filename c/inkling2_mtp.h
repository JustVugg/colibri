/* inkling2_mtp.h — Inkling-2's drafter (INK2_MTP=1): mtp/mtp.safetensors and config.json's
 * mtp_config, read as the DFlare paper (block diffusion drafting over the target's fused layer
 * states) and the DSpark paper (a sequential "rnn" head over the block) describe them, with the
 * checkpoint's tensor shapes. Not transformers': it has no drafter for Inkling-2.
 *
 *  - The target's streams target_layer_ids name, counted as transformers' hidden states are
 *    (0 the embedding, k the stream after layer k - 1, so n_layers the last layer's before the
 *    output's mix), are fused per drafter layer:
 *    f = RMSNorm(sum_j softmax(fuse_weight[i])_j h_j) * dflare_norm. Each drafter layer
 *    projects f to its context keys (k_proj_ctx, a per-head RMSNorm k_norm_ctx, rope at the
 *    position) and values (v_proj_ctx), kept per position as the target goes.
 *  - A block of block_size rows at the decode position t: the token the target just chose
 *    (embedded and normed as the target embeds it) and mask_embed in the others. Each layer
 *    is a Qwen3-like one (q/k norms per head, rope, GQA, SwiGLU) whose queries see the context
 *    before t and every row of the block. The final norm's rows, row k for the token at t + k.
 *  - The head runs over the rows in order: z = [s; markov_w1[x_prev]; h_k; embed(x_prev)],
 *    rnn_proj(z) split into gate, candidate and output, s = sigmoid(g) s + (1 - sigmoid(g))
 *    tanh(c), and row k's logits are lm_head(h_k + hidden_out(tanh(o))); x_prev is the token
 *    just drafted (the block's first token for the first). Which streams the ids name and the
 *    fourth input's reading were chosen by measuring the drafts against the target's own
 *    tokens (docs/inkling.md).
 *
 * The verify is one forward over the token and the drafts; the target's greedy token after
 * each row decides how many it keeps. A draft it rejects leaves the convolution banks and the
 * sliding layers' rings past what it keeps: they come back from a snapshot, and the kept rows
 * run again. Greedy decoding only, and the CPU's layers (the dense chains keep state of their
 * own: INK2_MTP turns them off). The CPU's kernels compute a row the same way whatever rows run
 * beside it, so there the text is the same bits as without the drafter; a device's kernels for
 * several rows may round a near tie the other way. */
#ifndef INKLING2_MTP_H
#define INKLING2_MTP_H

#define INK2M_MAXL 8
#define INK2M_MAXT 16
#define INK2M_MAXB 16

typedef struct {
    Wt q, k, v, kc, vc, o, g, u, d;
    float *in_ln, *post_ln, *dn, *qn, *kn, *kcn;
    int local, rows;          /* rows: the context cache's (a ring of the window and a block's slack for local layers) */
    float *Kc, *Vc;           /* [rows][KV][hd], the keys after their norm and rope */
} Ink2MtpLayer;

typedef struct Ink2Mtp {
    int L, D, H, KV, hd, I, B, win, R, K;
    int nt, tl[INK2M_MAXT];   /* the target streams fused (k = target layer id) */
    float theta, eps;
    float fuse[INK2M_MAXL][INK2M_MAXT];
    Ink2MtpLayer l[INK2M_MAXL];
    float *mask, *norm, *rnn_b, *hout_b;
    Wt w1, rnn, hout;
    float *fused;             /* a forward's fused streams [L][S][D] */
    int64_t fused_cap;        /* rows it holds */
    int fS;                   /* the rows of the forward being captured, 0 = none */
    int max_t;
    unsigned long long steps, drafted, kept;
    unsigned long long vgraph, vslow;   /* steps (verify or plain) through ink2cc_verify, and the others */
    double t_draft, t_verify, t_redo;
    void *mc;                 /* the drafter on the Vulkan chain (Ink2Mc, g_ink2mc), NULL = none yet */
    void *mcc;                /* the drafter on the CUDA chain (Ink2Mcc, g_ink2mcc), NULL = none yet */
    uint8_t *lmq; float *lms; /* the drafts' int4 lm_head until the chain takes it (ink2m_lm_q4) */
    /* how many drafts a step (ink2m_pick_k; INK2_MTP_ADAPT=0: always K): acc[j] the share of steps
     * that kept draft j of those that kept the ones before it, tk[k] a step's seconds with k drafts
     * (0: a plain step), both moving averages; plain: plain steps since the last draft */
    double acc[INK2M_MAXB], tk[INK2M_MAXB];
    unsigned long long plain, noplain, explore, ksteps[INK2M_MAXB];
    int probe_iv, probing;
    int lookup;               /* INK2_LOOKUP: prompt/context suffix lookup drafter (default on with INK2_MTP=1) */
    unsigned long long lsteps, ldrafted, lkept;
    /* INK2_DFLASH=<dir>: DFlash2's drafter (dflash_cuda.h) in this one's place on the CUDA chain: no layers of
     * its own here (L 0), the steps, verify and rollback INK2_MTP's (ink2df_*) */
    char *df_dir; void *df;   /* the drafter's directory; its DfDrafter once the chain is up */
    int df_fin, df_failed;    /* the tap normed by the target's final norm (INK2_DFLASH_LAST=fin), -1 none */
} Ink2Mtp;

static int ink2m_wanted(void) { const char *e = getenv("INK2_MTP"); return e && *e == '1'; }
static int ink2m_lookup_wanted(void) { const char *e = getenv("INK2_LOOKUP"); return !(e && *e == '0'); }

static float *ink2m_vec(Model *m, const char *name, int n) {
    if (st_numel(&m->S, name) != n) { fprintf(stderr, "inkling2 mtp: %s is not %d values\n", name, n); exit(1); }
    return load_t(m, name);
}

/* The drafts' own lm_head: the target's rows in int4 groups of 64 (the CPU's matmul_i4g form, fmt 4),
 * a quarter of the bf16 rows' bytes. On an RTX 5090 the bf16 head's GEMV took 1.9-2.0 ms a row,
 * three of them a step at K = 3: the drafts' largest cost. A draft only proposes; the verify's
 * head is the target's own. INK2_MTP_HEAD=bf16: the target's head for the drafts too. Made at load
 * (about a second), so the first prompt does not wait for it.
 * The rows come from the file where it holds floats (read_f32_slice: F32, BF16, F16), and a GGUF's
 * from the target's own table, a row at a time (wt_row_f32): read as F16, a GGUF head's blocks
 * (unsloth's Inkling-2-Mini UD-Q3_K_XL: Q5_K) made a head no draft agreed with, 0 of 23 kept and
 * plain steps from there on. Any other form keeps the target's head for the drafts. */
static void ink2m_lm_q4(Model *m, Ink2Mtp *mt) {
    const char *e = getenv("INK2_MTP_HEAD"), *nm = "model.llm.unembed.weight";
    if ((e && !strcmp(e, "bf16")) || !st_has(&m->S, nm)) return;
    const int I = m->c.hidden, O = m->c.unpad_vocab, gs = 64, ng = I / gs;
    if (I % gs) return;
    const st_tensor *t = st_find(&m->S, nm);
    const int gguf = m->lm_head.gq != NULL;
    if (!gguf && !st_f32_dtype(t->dtype)) {
        fprintf(stderr, "[inkling2] INK2_MTP: %s is %s, not a float table; the drafts use the target's head\n",
                nm, st_dtype_name(t->dtype));
        return;
    }
    uint8_t *q = malloc((size_t)O * I / 2); float *sc = malloc((size_t)O * ng * sizeof(float));
    const int blk = 4096;
    float *w = malloc((size_t)blk * I * sizeof(float));
    if (q && sc && w) {
        for (int r0 = 0; r0 < O; r0 += blk) {
            const int nr = O - r0 < blk ? O - r0 : blk;
            if (gguf) {
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < nr; r++) wt_row_f32(m->lm_head, (int64_t)(r0 + r) * I, w + (size_t)r * I, I);
            } else read_f32_slice(&m->S, nm, w, (int64_t)r0 * I, (int64_t)nr * I);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < nr; r++)
                for (int g = 0; g < ng; g++) {
                    const float *x = w + (size_t)r * I + (size_t)g * gs;
                    float a = 0.f;
                    for (int i = 0; i < gs; i++) a = fmaxf(a, fabsf(x[i]));
                    const float s = a / 7.f, inv = s > 0.f ? 1.f / s : 0.f;
                    sc[(size_t)(r0 + r) * ng + g] = s;
                    uint8_t *qb = q + (size_t)(r0 + r) * I / 2 + (size_t)g * gs / 2;
                    for (int i = 0; i < gs; i += 2) {
                        int lo = (int)lrintf(x[i] * inv), hi = (int)lrintf(x[i + 1] * inv);
                        lo = lo < -8 ? -8 : lo > 7 ? 7 : lo; hi = hi < -8 ? -8 : hi > 7 ? 7 : hi;
                        qb[i / 2] = (uint8_t)((lo + 8) | (hi + 8) << 4);
                    }
                }
        }
        mt->lmq = q; mt->lms = sc; q = NULL; sc = NULL;   /* up at the chain's first forward (ink2mc_prepare) */
    }
    free(q); free(sc); free(w);
}

/* config.json's mtp_config and mtp/mtp.safetensors; NULL (said why) = no drafter */
static Ink2Mtp *ink2m_load(Model *m, const char *snap) {
    const Cfg *c = &m->c;
    char path[2100];
    snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (!buf || fread(buf, 1, n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    buf[n] = 0; fclose(f);
    char *arena = NULL; jval *root = json_parse(buf, &arena);
    jval *mc = root ? json_get(root, "mtp_config") : NULL;
    Ink2Mtp *mt = NULL;
    const char *why = NULL;
    snprintf(path, sizeof(path), "%s/mtp/mtp.safetensors", snap);
    struct stat sb;
    if (!mc) why = "config.json has no mtp_config";
    else if (stat(path, &sb) != 0) why = "no mtp/mtp.safetensors beside it";
    else {
        jval *ht = json_get(mc, "markov_head_type"), *tl = json_get(mc, "target_layer_ids"), *ll = json_get(mc, "local_layer_ids");
        mt = calloc(1, sizeof *mt);
        mt->D = (int)jnum(mc, "hidden_size", 0); mt->L = (int)jnum(mc, "num_hidden_layers", 0);
        mt->H = (int)jnum(mc, "num_attention_heads", 0); mt->KV = (int)jnum(mc, "num_key_value_heads", 0);
        mt->hd = (int)jnum(mc, "head_dim", 0); mt->I = (int)jnum(mc, "intermediate_size", 0);
        mt->B = (int)jnum(mc, "block_size", 0); mt->win = (int)jnum(mc, "sliding_window_size", 0);
        mt->R = (int)jnum(mc, "markov_rank", 0);
        mt->theta = (float)jnum(mc, "rope_theta", 1e6); mt->eps = (float)jnum(mc, "rms_norm_eps", 1e-6);
        if (!ht || ht->t != J_STR || strcmp(ht->str, "rnn_hidden")) why = "a markov head other than rnn_hidden";
        else if (!tl || tl->t != J_ARR || tl->len < 1 || tl->len > INK2M_MAXT) why = "target_layer_ids";
        else if (mt->D != c->hidden || mt->L < 1 || mt->L > INK2M_MAXL || mt->B < 2 || mt->B > INK2M_MAXB || mt->hd < 2 ||
                 mt->hd % 2 || mt->KV < 1 || mt->H % mt->KV || mt->R < 1 || mt->I < 1)
            why = "a geometry it does not take";
        else {
            mt->nt = tl->len;
            for (int j = 0; j < mt->nt; j++) {
                mt->tl[j] = (int)tl->kids[j]->num;
                /* counted over the layers as they run: a loop's passes each (Inkling-2-Mini: 5, 23, 41, 48 of 48) */
                if (mt->tl[j] < 0 || mt->tl[j] > c->n_state) why = "a target layer past the model's";
            }
            for (int i = 0; i < mt->L; i++) mt->l[i].local = 0;
            for (int j = 0; ll && ll->t == J_ARR && j < ll->len; j++) {
                int i = (int)ll->kids[j]->num;
                if (i >= 0 && i < mt->L) mt->l[i].local = 1;
            }
        }
    }
    free(buf); free(arena);
    if (why) { fprintf(stderr, "[inkling2] INK2_MTP: %s; decoding without the drafter\n", why); free(mt); return NULL; }
    /* the drafter's tensors through the model's loaders: its shards stand in for the model's a moment */
    shards keep = m->S, sm;
    snprintf(path, sizeof(path), "%s/mtp", snap);
    st_init(&sm, path);
    m->S = sm;
    char nm[160];
    const int D = mt->D, qo = mt->H * mt->hd, kvo = mt->KV * mt->hd;
    float *fw = ink2m_vec(m, "fuse_weight", (mt->L + 1) * mt->nt);
    for (int i = 0; i < mt->L; i++) {   /* the softmax of each layer's row; the head's row (the last) is not read */
        float mx = -1e30f, s = 0;
        for (int j = 0; j < mt->nt; j++) if (fw[i * mt->nt + j] > mx) mx = fw[i * mt->nt + j];
        for (int j = 0; j < mt->nt; j++) s += mt->fuse[i][j] = expf(fw[i * mt->nt + j] - mx);
        for (int j = 0; j < mt->nt; j++) mt->fuse[i][j] /= s;
    }
    free(fw);
    for (int i = 0; i < mt->L; i++) {
        Ink2MtpLayer *l = &mt->l[i];
#define INK2M_W(f, s) (snprintf(nm, sizeof nm, "layers.%d.%s.weight", i, s), l->f = load_w(m, nm, 1))
#define INK2M_V(f, s, n) (snprintf(nm, sizeof nm, "layers.%d.%s.weight", i, s), l->f = ink2m_vec(m, nm, n))
        INK2M_W(q, "self_attn.q_proj"); INK2M_W(k, "self_attn.k_proj"); INK2M_W(v, "self_attn.v_proj");
        INK2M_W(kc, "self_attn.k_proj_ctx"); INK2M_W(vc, "self_attn.v_proj_ctx"); INK2M_W(o, "self_attn.o_proj");
        INK2M_W(g, "mlp.gate_proj"); INK2M_W(u, "mlp.up_proj"); INK2M_W(d, "mlp.down_proj");
        INK2M_V(in_ln, "input_layernorm", D); INK2M_V(post_ln, "post_attention_layernorm", D);
        INK2M_V(dn, "dflare_norm", D); INK2M_V(qn, "self_attn.q_norm", mt->hd);
        INK2M_V(kn, "self_attn.k_norm", mt->hd); INK2M_V(kcn, "self_attn.k_norm_ctx", mt->hd);
#undef INK2M_W
#undef INK2M_V
        if (st_numel(&m->S, (snprintf(nm, sizeof nm, "layers.%d.self_attn.q_proj.weight", i), nm)) != (int64_t)qo * D ||
            st_numel(&m->S, (snprintf(nm, sizeof nm, "layers.%d.self_attn.k_proj_ctx.weight", i), nm)) != (int64_t)kvo * D ||
            st_numel(&m->S, (snprintf(nm, sizeof nm, "layers.%d.mlp.gate_proj.weight", i), nm)) != (int64_t)mt->I * D) {
            m->S = keep; st_destroy(&sm);
            fprintf(stderr, "inkling2 mtp: layer %d's matrices do not match mtp_config\n", i); exit(1);
        }
    }
    mt->mask = ink2m_vec(m, "mask_embed", D);
    mt->norm = ink2m_vec(m, "norm.weight", D);
    mt->w1 = load_w(m, "markov_head.markov_w1.weight", 0);
    mt->rnn = load_w(m, "markov_head.rnn_proj.weight", 0);
    mt->rnn_b = ink2m_vec(m, "markov_head.rnn_proj.bias", 3 * mt->R);
    mt->hout = load_w(m, "markov_head.hidden_out.weight", 0);
    mt->hout_b = ink2m_vec(m, "markov_head.hidden_out.bias", D);
    if (st_numel(&m->S, "markov_head.rnn_proj.weight") != (int64_t)3 * mt->R * (2 * mt->R + 2 * D) ||
        st_numel(&m->S, "markov_head.markov_w1.weight") != (int64_t)c->vocab * mt->R) {
        m->S = keep; st_destroy(&sm);
        fprintf(stderr, "inkling2 mtp: the markov head's matrices do not match mtp_config\n"); exit(1);
    }
    m->S = keep;
    st_destroy(&sm);   /* every tensor read above: the drafter's shards closed, not left open */
    const char *ke = getenv("INK2_MTP_K");
    mt->K = ke && atoi(ke) > 0 ? atoi(ke) : 3;
    if (mt->K > mt->B - 1) mt->K = mt->B - 1;
    mt->lookup = ink2m_lookup_wanted();
    for (int j = 0; j < INK2M_MAXB; j++) mt->acc[j] = 0.6;   /* a start that drafts; the steps correct it */
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    if (ink2mc_wanted() || ink2mcc_wanted()) ink2m_lm_q4(m, mt);
#endif
    fprintf(stderr, "[inkling2] INK2_MTP: the drafter, %d layers, blocks of %d, %d drafts a step (INK2_MTP_K), lookup %s (INK2_LOOKUP)\n",
            mt->L, mt->B, mt->K, mt->lookup ? "on" : "off");
    return mt;
}

/* the context caches at the served length (kv_alloc's max_t); the positions they hold kept */
static void ink2m_alloc(Ink2Mtp *mt, int max_t, int len) {
    if (max_t <= mt->max_t) return;
    const int kvo = mt->KV * mt->hd;
    for (int i = 0; i < mt->L; i++) {
        Ink2MtpLayer *l = &mt->l[i];
        const int rows = l->local && mt->win > 0 && mt->win + 2 * mt->B < max_t ? mt->win + 2 * mt->B : max_t;
        float *K = falloc((int64_t)rows * kvo), *V = falloc((int64_t)rows * kvo);
        for (int p = len - rows > 0 ? len - rows : 0; l->Kc && p < len; p++) {
            memcpy(K + (int64_t)(p % rows) * kvo, l->Kc + (int64_t)(p % l->rows) * kvo, (size_t)kvo * sizeof(float));
            memcpy(V + (int64_t)(p % rows) * kvo, l->Vc + (int64_t)(p % l->rows) * kvo, (size_t)kvo * sizeof(float));
        }
        free(l->Kc); free(l->Vc);
        l->Kc = K; l->Vc = V; l->rows = rows;
    }
    mt->max_t = max_t;
}

static void ink2m_rope(float *x, int hd, int pos, float theta) {
    const int half = hd / 2;
    for (int i = 0; i < half; i++) {
        const double inv = pow((double)theta, -2.0 * i / hd);
        const float ang = (float)((double)pos * inv), cs = cosf(ang), sn = sinf(ang);
        const float a = x[i], b = x[i + half];
        x[i] = a * cs - b * sn; x[i + half] = b * cs + a * sn;
    }
}
static void ink2m_head_norm(float *x, int nh, int hd, const float *w, float eps) {
    for (int h = 0; h < nh; h++) rmsnorm_row(x + (int64_t)h * hd, x + (int64_t)h * hd, w, hd, eps);
}

/* INK2_DFLASH=<dir>: DFlash2's drafter in INK2_MTP's place (INK2_MTP=1 wins when both are set). Here only what
 * the steps read; the drafter loads when the CUDA chain is up (ink2df_prepare). NULL (said why) = none */
static int ink2df_wanted(void) { const char *e = getenv("INK2_DFLASH"); return e && *e; }
static Ink2Mtp *ink2df_load(Model *m) {
#ifdef COLI_CUDA
    if (!ink2mcc_wanted()) {
        fprintf(stderr, "[inkling2] INK2_DFLASH: the drafter runs on the CUDA chain (INK2_MTP_CHAIN=0): decoding without it\n");
        return NULL;
    }
    Ink2Mtp *mt = calloc(1, sizeof *mt);
    if (!mt || !(mt->df_dir = strdup(getenv("INK2_DFLASH")))) { free(mt); return NULL; }
    mt->D = m->c.hidden; mt->df_fin = -1;
    const char *ke = getenv("INK2_DFLASH_K");
    mt->K = ke && atoi(ke) > 0 ? atoi(ke) : INK2M_MAXB - 1;   /* cut to the block's drafts when it loads */
    mt->lookup = ink2m_lookup_wanted();
    for (int j = 0; j < INK2M_MAXB; j++) mt->acc[j] = 0.6;
    fprintf(stderr, "[inkling2] INK2_DFLASH: the drafter %s, lookup %s (INK2_LOOKUP)\n", mt->df_dir, mt->lookup ? "on" : "off");
    return mt;
#else
    (void)m;
    fprintf(stderr, "[inkling2] INK2_DFLASH: the drafter runs on the CUDA chain: not in this build\n");
    return NULL;
#endif
}

/* ink2_layers_forward: the start of a forward over S rows (fused cleared) */
static void ink2m_begin(Model *m, int S) {
    Ink2Mtp *mt = m->mtp;
    if (!mt || m->mux_rows || !mt->L) { if (mt) mt->fS = 0; return; }
    const int64_t need = (int64_t)mt->L * S * mt->D;
    if (need > mt->fused_cap) { free(mt->fused); mt->fused = falloc(need); mt->fused_cap = need; }
    memset(mt->fused, 0, (size_t)need * sizeof(float));
    mt->fS = S;
}
/* ...the stream k (0 the embedding, i + 1 after layer i, n_layers + 1 the output's mix): what the
 * drafter's layers fuse of it */
static void ink2m_capture(Model *m, int k, const float *x, int S) {
    Ink2Mtp *mt = m->mtp;
    if (!mt || mt->fS != S) return;
    for (int j = 0; j < mt->nt; j++) {
        if (mt->tl[j] != k) continue;
        for (int i = 0; i < mt->L; i++) {
            const float a = mt->fuse[i][j];
            float *f = mt->fused + (int64_t)i * S * mt->D;
            for (int64_t e = 0; e < (int64_t)S * mt->D; e++) f[e] += a * x[e];
        }
    }
}
/* ...and its end: the rows' context keys and values at positions pos0.. */
static void ink2m_end(Model *m, int pos0, int S) {
    Ink2Mtp *mt = m->mtp;
    if (!mt || mt->fS != S) return;
    mt->fS = 0;
    ink2m_alloc(mt, m->max_t, pos0);
    const int D = mt->D, kvo = mt->KV * mt->hd;
    float *fn = falloc((int64_t)S * D), *kr = falloc((int64_t)S * kvo), *vr = falloc((int64_t)S * kvo);
    for (int i = 0; i < mt->L; i++) {
        Ink2MtpLayer *l = &mt->l[i];
        const float *f = mt->fused + (int64_t)i * S * D;
        for (int s = 0; s < S; s++) rmsnorm_row(fn + (int64_t)s * D, f + (int64_t)s * D, l->dn, D, mt->eps);
        matmul_w(kr, fn, l->kc, S, D, kvo);
        matmul_w(vr, fn, l->vc, S, D, kvo);
        for (int s = 0; s < S; s++) {
            float *kk = kr + (int64_t)s * kvo;
            ink2m_head_norm(kk, mt->KV, mt->hd, l->kcn, mt->eps);
            for (int h = 0; h < mt->KV; h++) ink2m_rope(kk + (int64_t)h * mt->hd, mt->hd, pos0 + s, mt->theta);
            const int slot = (pos0 + s) % l->rows;
            memcpy(l->Kc + (int64_t)slot * kvo, kk, (size_t)kvo * sizeof(float));
            memcpy(l->Vc + (int64_t)slot * kvo, vr + (int64_t)s * kvo, (size_t)kvo * sizeof(float));
        }
    }
    free(fn); free(kr); free(vr);
}

/* the target's embedding of a token, as step_mm embeds it */
static void ink2m_embed(Model *m, int tok, float *x) {
    const int D = m->c.hidden;
    wt_row_f32(m->embed, (int64_t)tok * D, x, D);
    if (m->embed_norm) rmsnorm_row(x, x, m->embed_norm, D, m->c.eps);
}

/* Tests (INK2_MTP_ORACLE=1 in the oracle harness): the drafts are the oracle's own tokens, one of
 * them changed on most steps, so that the verify keeps all, some or none of a block */
static const int *g_ink2m_known;
static int g_ink2m_nknown;

/* Prompt/context suffix lookup (INK2_LOOKUP, default on when INK2_MTP=1): match the longest
 * 4-token or 3-token suffix ending at `tok` (position t) against earlier positions in the
 * prompt+generated history (m->kvp.fed[0..t-1]), and propose up to max_k continuation tokens.
 * Returns the number of drafted tokens (0..max_k); 0 falls back to the DSpark/Markov drafter. */
static int ink2m_lookup_draft(const Model *m, int tok, int t, int max_k, int *out) {
    if (!m || !out || max_k < 1 || t < 3) return 0;
    if (!m->kvp.fed || m->kvp.len < t) return 0;
    if (m->c.audio_tok >= 0 && tok == m->c.audio_tok) return 0;
    const int *h = m->kvp.fed;
    const int min_n = 3;
    const int max_n = t < 4 ? t : 4;
    const int lo = t > 65536 ? t - 65536 : 0;
    for (int n = max_n; n >= min_n; n--) {
        const int *suf = h + (t - n + 1);
        for (int i = t - n; i >= lo; i--) {
            if (h[i + n - 1] != tok) continue;
            if (memcmp(h + i, suf, (size_t)(n - 1) * sizeof(int)) != 0) continue;
            int g = 0;
            for (int j = i + n; j <= t && g < max_k; j++) {
                const int next = j < t ? h[j] : tok;
                if (next < 0 || next >= m->c.unpad_vocab) break;
                if (m->c.audio_tok >= 0 && next == m->c.audio_tok) break;
                out[g++] = next;
            }
            if (g > 0) return g;
        }
    }
    return 0;
}

/* K drafts after `tok` at position t, the context holding positions before t */
static void ink2m_draft(Model *m, int tok, int t, int K, int *out) {
    Ink2Mtp *mt = m->mtp;
    if (g_ink2m_known) {
        const int bad = (t / 2) % (K + 2);   /* K or K + 1: every draft right */
        for (int k = 1; k <= K; k++) {
            const int p = t + k;
            out[k - 1] = p < g_ink2m_nknown ? g_ink2m_known[p] : 0;
            if (k - 1 == bad) out[k - 1] = (out[k - 1] + 1) % m->c.unpad_vocab;
        }
        return;
    }
    const Cfg *c = &m->c;
    const int B = mt->B, D = mt->D, hd = mt->hd, H = mt->H, KV = mt->KV, qo = H * hd, kvo = KV * hd, grp = H / KV;
    double t0 = now_s();
    float *h = falloc((int64_t)B * D), *x = falloc((int64_t)B * D), *q = falloc((int64_t)B * qo);
    float *kb = falloc((int64_t)B * kvo), *vb = falloc((int64_t)B * kvo), *ao = falloc((int64_t)B * qo);
    float *g = falloc((int64_t)B * mt->I), *u = falloc((int64_t)B * mt->I);
    ink2m_embed(m, tok, h);
    for (int r = 1; r < B; r++) memcpy(h + (int64_t)r * D, mt->mask, (size_t)D * sizeof(float));
    const float scale = 1.f / sqrtf((float)hd);
    for (int i = 0; i < mt->L; i++) {
        Ink2MtpLayer *l = &mt->l[i];
        for (int r = 0; r < B; r++) rmsnorm_row(x + (int64_t)r * D, h + (int64_t)r * D, l->in_ln, D, mt->eps);
        matmul_w(q, x, l->q, B, D, qo);
        matmul_w(kb, x, l->k, B, D, kvo);
        matmul_w(vb, x, l->v, B, D, kvo);
        for (int r = 0; r < B; r++) {
            ink2m_head_norm(q + (int64_t)r * qo, H, hd, l->qn, mt->eps);
            ink2m_head_norm(kb + (int64_t)r * kvo, KV, hd, l->kn, mt->eps);
            for (int hh = 0; hh < H; hh++) ink2m_rope(q + (int64_t)r * qo + (int64_t)hh * hd, hd, t + r, mt->theta);
            for (int hh = 0; hh < KV; hh++) ink2m_rope(kb + (int64_t)r * kvo + (int64_t)hh * hd, hd, t + r, mt->theta);
        }
        const int lo = l->local && mt->win > 0 && t - mt->win > 0 ? t - mt->win : 0, n = t - lo + B;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int hh = 0; hh < H; hh++) {
            for (int r = 0; r < B; r++) {
                float *sc = malloc((size_t)n * sizeof(float));
                const float *qv = q + (int64_t)r * qo + (int64_t)hh * hd;
                const int kh = hh / grp;
                float mx = -1e30f;
                for (int j = 0; j < n; j++) {
                    const float *kv = j < t - lo ? l->Kc + (int64_t)((lo + j) % l->rows) * kvo + (int64_t)kh * hd
                                                 : kb + (int64_t)(j - (t - lo)) * kvo + (int64_t)kh * hd;
                    float a = 0; for (int e = 0; e < hd; e++) a += qv[e] * kv[e];
                    sc[j] = a * scale; if (sc[j] > mx) mx = sc[j];
                }
                float den = 0; for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                float *ov = ao + (int64_t)r * qo + (int64_t)hh * hd;
                for (int e = 0; e < hd; e++) ov[e] = 0;
                for (int j = 0; j < n; j++) {
                    const float *vv = j < t - lo ? l->Vc + (int64_t)((lo + j) % l->rows) * kvo + (int64_t)kh * hd
                                                 : vb + (int64_t)(j - (t - lo)) * kvo + (int64_t)kh * hd;
                    const float a = sc[j] / den;
                    for (int e = 0; e < hd; e++) ov[e] += a * vv[e];
                }
                free(sc);
            }
        }
        matmul_w(x, ao, l->o, B, qo, D);
        for (int64_t e = 0; e < (int64_t)B * D; e++) h[e] += x[e];
        for (int r = 0; r < B; r++) rmsnorm_row(x + (int64_t)r * D, h + (int64_t)r * D, l->post_ln, D, mt->eps);
        matmul_w(g, x, l->g, B, D, mt->I);
        matmul_w(u, x, l->u, B, D, mt->I);
        for (int64_t e = 0; e < (int64_t)B * mt->I; e++) g[e] = g[e] / (1.f + expf(-g[e])) * u[e];
        matmul_w(x, g, l->d, B, mt->I, D);
        for (int64_t e = 0; e < (int64_t)B * D; e++) h[e] += x[e];
    }
    for (int r = 0; r < B; r++) rmsnorm_row(h + (int64_t)r * D, h + (int64_t)r * D, mt->norm, D, mt->eps);
    /* the head, row by row */
    const int R = mt->R, Z = 2 * R + 2 * D;
    float *z = falloc(Z), *gco = falloc(3 * R), *s = calloc((size_t)R, sizeof(float)), *ov = falloc(R);
    float *y = falloc(D), *add = falloc(D), *lo = falloc(c->unpad_vocab);
    int prev = tok;
    for (int k = 1; k <= K; k++) {
        memcpy(z, s, (size_t)R * sizeof(float));
        wt_row_f32(mt->w1, (int64_t)prev * R, z + R, R);
        memcpy(z + 2 * R, h + (int64_t)k * D, (size_t)D * sizeof(float));
        ink2m_embed(m, prev, z + 2 * R + D);
        matmul_w(gco, z, mt->rnn, 1, Z, 3 * R);
        for (int e = 0; e < R; e++) {
            const float gt = 1.f / (1.f + expf(-(gco[e] + mt->rnn_b[e])));
            s[e] = gt * s[e] + (1.f - gt) * tanhf(gco[R + e] + mt->rnn_b[R + e]);
            ov[e] = tanhf(gco[2 * R + e] + mt->rnn_b[2 * R + e]);
        }
        matmul_w(add, ov, mt->hout, 1, R, D);
        for (int e = 0; e < D; e++) y[e] = h[(int64_t)k * D + e] + add[e] + mt->hout_b[e];
        matmul_w(lo, y, m->lm_head, 1, D, c->unpad_vocab);
        int best = 0;
        for (int v = 1; v < c->unpad_vocab; v++) if (lo[v] > lo[best]) best = v;
        out[k - 1] = prev = best;
    }
    free(h); free(x); free(q); free(kb); free(vb); free(ao); free(g); free(u);
    free(z); free(gco); free(s); free(ov); free(y); free(add); free(lo);
    mt->t_draft += now_s() - t0;
}

#if defined(COLI_VULKAN) || defined(COLI_CUDA)
static float *step_mm(Model *m, const int *ids, int S, int pos0, int *tf_out, const uint8_t *dmel, int naud);

/* The drafts for the next step: the k that maximizes the tokens a step's second yields, from the
 * kept shares and the measured step times (a k not timed yet: the plain step's time and a quarter
 * of it a draft, as an RTX 5090 measured at k = 3). 0 (plain steps) while drafting does not pay,
 * with a one-draft probe now and then so the shares follow the text; while it pays, every 8th
 * step one draft more than the best k, so the next k gets measured too; and every 65th step a
 * plain one, so its time follows the context's length. */
static int ink2m_pick_k(Ink2Mtp *mt, int kmax) {
    static int adapt = -1;
    if (adapt < 0) { const char *e = getenv("INK2_MTP_ADAPT"); adapt = !(e && *e == '0'); }
    if (!adapt) return kmax;
    if (mt->tk[0] <= 0.0 || ++mt->noplain > 64) { mt->noplain = 0; return 0; }   /* a plain step's time, now and then */
    int best = 0; double bv = 1.0 / mt->tk[0], e = 1.0, pr = 1.0;
    for (int k = 1; k <= kmax; k++) {
        pr *= mt->acc[k]; e += pr;
        const double t = mt->tk[k] > 0.0 ? mt->tk[k] : mt->tk[0] * (1.0 + 0.25 * k);
        if (e / t > bv) { bv = e / t; best = k; }
    }
    if (best == 0) {   /* plain steps, and a one-draft probe every probe_iv of them (4, doubling to 32 while they miss) */
        if (mt->probe_iv < 4) mt->probe_iv = 4;
        if (++mt->plain < (unsigned long long)mt->probe_iv) return 0;
        mt->plain = 0; mt->probing = 1;
        return 1;
    }
    mt->plain = 0;
    if (best < kmax && ++mt->explore >= 8) { mt->explore = 0; best++; }   /* one draft more now and then: its share and time */
    return best;
}
static void ink2m_ema(double *v, double x) { *v = *v > 0.0 ? 0.9 * *v + 0.1 * x : x; }

/* one plain step: the target's token after `tok` at t */
static int ink2m_plain(Model *m, int tok, int t, int *out) {
#ifdef COLI_CUDA
    if (g_cu_chain) {   /* KV_SLOTS: a lone decode step's bits through the verify's one-row graph */
        float *x = falloc(m->c.hidden);
        ink2m_embed(m, tok, x);
        const int ok = ink2cc_verify(m, x, 1, t, out);
        free(x);
        if (ok) { m->kv_len = t + 1; kv_prefix_record(&m->kvp, &tok, t, 1); if (m->mtp) m->mtp->vgraph++; return 1; }
        if (m->mtp) m->mtp->vslow++;
    }
#endif
    float *lg = step_mm(m, &tok, 1, t, NULL, NULL, 0);
    if (!lg) { out[0] = m->c.eos; return 1; }
    int best = 0;
    for (int v = 1; v < m->c.unpad_vocab; v++) if (lg[v] > lg[best]) best = v;
    free(lg);
    out[0] = best;
    return 1;
}
#endif

#ifdef COLI_VULKAN
/* ---- INK2_MTP on the Vulkan chain (g_ink2mc; INK2_MTP_CHAIN=0: the CPU's drafter above) ----
 * The chain keeps the target's state on the device, so the drafter runs there too:
 *  - every chain forward copies the streams target_layer_ids name (ink2mc_capture) and, in the
 *    same frame, makes each drafter layer's context keys and values of them (ink2mc_ctx: the
 *    fuse, dflare_norm, k/v_proj_ctx, k_norm_ctx, rope) into caches on the device, position-major
 *    (a ring of the window and two blocks' slack on a local layer);
 *  - a draft is one frame of the drafter's layers over the block, its queries over the context
 *    and the whole block (one attention call: the block's rows as heads of one row at the block's
 *    last position), then the head on the host, row by row, with lm_head on the device;
 *  - the verify is one chain forward of 1 + K rows: each row's logits as a decode step's (the
 *    decode step's GEMVs, vkc_gemm_rows(0)), the convolutions' states after each row kept beside
 *    the live ones (ink2c_sconv's snap). A rejection copies back the states after the kept rows
 *    and the sliding layers' ring rows the rejected rows overwrote (saved by ink2mc_save before
 *    the verify): no forward again, so a step costs the draft and one forward.
 * The drafts only decide how many tokens a forward yields: the tokens are the target's own. */
typedef struct {
    ColiVkTensor *q, *k, *v, *kc, *vc, *o, *g, *u, *d;
    VkcBuf *K, *V; int rows, ring;    /* [rows][KV][hd]; ring: position p in row p % rows, else in row p */
    size_t o_in, o_post, o_dn, o_qn, o_kn, o_kcn;
} Ink2McLayer;
typedef struct {
    Ink2McLayer l[INK2M_MAXL];
    VkcBuf *prm; size_t o_norm;
    VkcBuf *cap; int cap_rows;                        /* the captured streams [nt][cap_rows][D] */
    int pend0, pendn;                                 /* their rows not in the context yet: positions pend0.., rows 0.. */
    VkcBuf *f, *tmp, *fk, *fv, *cs;                   /* a forward's context rows */
    VkcBuf *h, *x, *q, *qp, *kb, *vb, *ao, *aop, *g, *u, *hdn, *dcs, *y, *lo;   /* a draft's */
    VkcBuf *ksv, *vsv; float *hsv; size_t sv_n;       /* a verify's ring rows (ink2mc_save), device and host */
    float *rnn, *hout;                                /* the head's matrices, f32 on the host */
    ColiVkTensor *lm;                                 /* the drafts' lm_head (ink2mc_lm_q4), NULL: the target's */
    unsigned long long rollbacks;
    double t_layers, t_cpu, t_lm;                     /* a draft's: its layers' frame, the head on the host, lm_head's */
} Ink2Mc;

static int ink2mc_layer_rows(const Ink2Mtp *mt, int i, int max_t, int *ring) {
    *ring = mt->l[i].local && mt->win > 0;
    if (*ring) return mt->win + 2 * mt->B;
    return (max_t + mt->B + 1023) / 1024 * 1024;   /* the block's rows past the context too */
}
/* the rope table of n positions from p0: (cos, sin) pairs, ink2m_rope's angles */
static float *ink2mc_rope_table(const Ink2Mtp *mt, int p0, int n) {
    const int hd = mt->hd, half = hd / 2;
    float *cs = falloc((int64_t)n * hd);
    for (int r = 0; r < n; r++)
        for (int j = 0; j < half; j++) {
            const double inv = pow((double)mt->theta, -2.0 * j / hd);
            const float ang = (float)((double)(p0 + r) * inv);
            cs[(int64_t)r * hd + 2 * j] = cosf(ang); cs[(int64_t)r * hd + 2 * j + 1] = sinf(ang);
        }
    return cs;
}
/* the rows of positions p0..p0+n-1 of src (kvo floats a row, from src row s0) into a layer's cache */
static int ink2mc_put_rows(VkcBuf *dst, VkcBuf *src, const Ink2McLayer *d, int p0, int n, int s0, int kvo) {
    VkcRegion rg[3]; int nr = 0;
    for (int r = 0; r < n; ) {
        const int p = p0 + r, slot = d->ring ? p % d->rows : p;
        const int run = d->ring && n - r > d->rows - slot ? d->rows - slot : n - r;
        rg[nr++] = (VkcRegion){(size_t)slot * kvo, (size_t)(s0 + r) * kvo, (size_t)run * kvo};
        r += run;
    }
    return vkc_copy_regions(dst, src, rg, nr);
}

/* Before a chain forward of `rows` rows opens a frame: the drafter's matrices and buffers (once),
 * the capture's room and the context caches at the served length. 0 = no drafter on the chain. */
static int ink2mc_prepare(Model *m, int rows) {
    Ink2Mtp *mt = m->mtp; Ink2Chain *ch = ink2c_of(m);
    if (!mt || !ch || !ch->ok) return 0;
    Ink2Mc *mc = mt->mc;
    const Cfg *c = &m->c;
    const int D = mt->D, hd = mt->hd, kvo = mt->KV * hd, qo = mt->H * hd, B = mt->B, I = mt->I, R = mt->R;
    if (!mc) {
        if (!(mc = calloc(1, sizeof *mc))) return 0;
        size_t n = 0;
        for (int i = 0; i < mt->L; i++) {
            Ink2MtpLayer *l = &mt->l[i]; Ink2McLayer *d = &mc->l[i];
            if (!(d->q = inkc_tensor(0, l->q, D, qo)) || !(d->k = inkc_tensor(0, l->k, D, kvo)) ||
                !(d->v = inkc_tensor(0, l->v, D, kvo)) || !(d->kc = inkc_tensor(0, l->kc, D, kvo)) ||
                !(d->vc = inkc_tensor(0, l->vc, D, kvo)) || !(d->o = inkc_tensor(0, l->o, qo, D)) ||
                !(d->g = inkc_tensor(0, l->g, D, I)) || !(d->u = inkc_tensor(0, l->u, D, I)) ||
                !(d->d = inkc_tensor(0, l->d, I, D))) {
                fprintf(stderr, "[VK] INK2_MTP: a drafter matrix did not reach the device; no drafter\n");
                free(mc); return 0;
            }
            d->o_in = n; n += D; d->o_post = n; n += D; d->o_dn = n; n += D;
            d->o_qn = n; n += hd; d->o_kn = n; n += hd; d->o_kcn = n; n += hd;
        }
        mc->o_norm = n; n += D;
        float *a = falloc((int64_t)n);
        for (int i = 0; i < mt->L; i++) {
            Ink2MtpLayer *l = &mt->l[i]; Ink2McLayer *d = &mc->l[i];
            memcpy(a + d->o_in, l->in_ln, D * sizeof(float)); memcpy(a + d->o_post, l->post_ln, D * sizeof(float));
            memcpy(a + d->o_dn, l->dn, D * sizeof(float)); memcpy(a + d->o_qn, l->qn, hd * sizeof(float));
            memcpy(a + d->o_kn, l->kn, hd * sizeof(float)); memcpy(a + d->o_kcn, l->kcn, hd * sizeof(float));
        }
        memcpy(a + mc->o_norm, mt->norm, D * sizeof(float));
        int ok = (mc->prm = vkc_buf(n * sizeof(float), VKC_DEV)) && vkc_begin() && vkc_write(mc->prm, 0, a, n * sizeof(float)) &&
                 vkc_submit(1);
        free(a);
        const int64_t Z = 2 * (int64_t)R + 2 * D;
        mc->rnn = falloc(3 * R * Z); mc->hout = falloc((int64_t)D * R);
        wt_row_f32(mt->rnn, 0, mc->rnn, (int)(3 * R * Z));
        wt_row_f32(mt->hout, 0, mc->hout, D * R);
        size_t sv = 0;
        for (int v = 0; v < c->n_state; v++) sv += (size_t)L_KV(c, v) * L_HD(c, v) * VKC_DMOE_ROWS;
        mc->sv_n = sv;
        ok = ok && (mc->h = vkc_buf((size_t)B * D * 4, VKC_DEV)) && (mc->x = vkc_buf((size_t)B * D * 4, VKC_DEV)) &&
             (mc->q = vkc_buf((size_t)B * qo * 4, VKC_DEV)) && (mc->qp = vkc_buf((size_t)B * qo * 4, VKC_DEV)) &&
             (mc->ao = vkc_buf((size_t)B * qo * 4, VKC_DEV)) && (mc->aop = vkc_buf((size_t)B * qo * 4, VKC_DEV)) &&
             (mc->kb = vkc_buf((size_t)B * kvo * 4, VKC_DEV)) && (mc->vb = vkc_buf((size_t)B * kvo * 4, VKC_DEV)) &&
             (mc->g = vkc_buf((size_t)B * I * 4, VKC_DEV)) && (mc->u = vkc_buf((size_t)B * I * 4, VKC_DEV)) &&
             (mc->hdn = vkc_buf((size_t)B * D * 4, VKC_DOWN)) && (mc->dcs = vkc_buf((size_t)B * hd * 4, VKC_DEV)) &&
             (mc->y = vkc_buf((size_t)D * 4, VKC_DEV)) && (mc->lo = vkc_buf((size_t)c->unpad_vocab * 4, VKC_DOWN)) &&
             (mc->ksv = vkc_buf(sv * 4, VKC_DEV)) && (mc->vsv = vkc_buf(sv * 4, VKC_DEV)) && (mc->hsv = malloc(2 * sv * 4));
        if (!ok) { fprintf(stderr, "[VK] INK2_MTP: no device memory for the drafter; no drafter\n"); return 0; }
        if (mt->lmq && !coli_vk_tensor_ensure(&mc->lm, mt->lmq, mt->lms, 4, c->hidden, c->unpad_vocab, 64)) mc->lm = NULL;
        free(mt->lmq); free(mt->lms); mt->lmq = NULL; mt->lms = NULL;
        mt->mc = mc;
        fprintf(stderr, "[VK] INK2_MTP: the drafter on the chain (%d layers, blocks of %d, %d drafts a step, its head %s)\n",
                mt->L, B, mt->K, mc->lm ? "int4 g64" : "the target's");
    }
    if (rows < 256) rows = 256;   /* the plain steps' rows between two drafts */
    if (rows > mc->cap_rows) {
        mc->pendn = 0;   /* a bigger capture drops what was pending: those positions' context stays as it was */
        const size_t r = (size_t)rows;
        if (!vkc_reserve(&mc->cap, (size_t)mt->nt * r * D * 4, VKC_DEV) || !vkc_reserve(&mc->f, r * D * 4, VKC_DEV) ||
            !vkc_reserve(&mc->tmp, r * D * 4, VKC_DEV) || !vkc_reserve(&mc->fk, r * kvo * 4, VKC_DEV) ||
            !vkc_reserve(&mc->fv, r * kvo * 4, VKC_DEV) || !vkc_reserve(&mc->cs, r * hd * 4, VKC_DEV)) return 0;
        mc->cap_rows = rows;
    }
    for (int i = 0; i < mt->L; i++) {   /* the context caches at the served length, the positions held kept */
        Ink2McLayer *d = &mc->l[i];
        int ring, want = ink2mc_layer_rows(mt, i, m->max_t, &ring);
        if (want <= d->rows) continue;
        VkcBuf *K = vkc_buf((size_t)want * kvo * 4, VKC_DEV), *V = vkc_buf((size_t)want * kvo * 4, VKC_DEV);
        if (!K || !V || (d->K && (!vkc_begin() || !vkc_copy(K, 0, d->K, 0, (size_t)d->rows * kvo) ||
                                  !vkc_copy(V, 0, d->V, 0, (size_t)d->rows * kvo) || !vkc_submit(1)))) {
            vkc_free(K); vkc_free(V); return 0;
        }
        vkc_free(d->K); vkc_free(d->V);
        d->K = K; d->V = V; d->rows = want; d->ring = ring;
    }
    return 1;
}

/* in a chain forward's frame: stream k of its n rows (0 the embedding, k after k layer steps,
 * n_state + 1 the output's mix) where the drafter fuses it */
static int ink2mc_capture(Model *m, int k, VkcBuf *x, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt ? mt->mc : NULL;
    if (!mc || mc->pendn + n > mc->cap_rows) return 1;
    for (int j = 0; j < mt->nt; j++)
        if (mt->tl[j] == k && !vkc_copy(mc->cap, ((size_t)j * mc->cap_rows + mc->pendn) * mt->D, x, 0, (size_t)n * mt->D)) return 0;
    return 1;
}
/* The captured rows' context keys and values (ink2m_end's), in the open frame: kept until a draft
 * needs them (ink2mc_flush), so a plain step pays only its four copies and the drafts' frame makes
 * the context of all the rows since the last one at once. */
static int ink2mc_flush(Model *m) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt ? mt->mc : NULL;
    if (!mc || !mc->pendn) return 1;
    const int n = mc->pendn, pb = mc->pend0;
    mc->pend0 += n; mc->pendn = 0;
    const int D = mt->D, hd = mt->hd, KV = mt->KV, kvo = KV * hd;
    float *cs = ink2mc_rope_table(mt, pb, n);
    int ok = vkc_write(mc->cs, 0, cs, (size_t)n * hd * 4);
    free(cs);
    for (int i = 0; i < mt->L && ok; i++) {
        Ink2McLayer *d = &mc->l[i];
        for (int j = 0; j < mt->nt && ok; j++) {
            VkcEw sc = {VKC_EW_SCALE, n * D, D, 1, 0, 1, 0, (int)((size_t)j * mc->cap_rows * D), 0, 0, 0, mt->fuse[i][j]};
            VkcEw add = {VKC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            ok = j == 0 ? vkc_ew(mc->f, mc->cap, NULL, NULL, NULL, &sc)
                        : vkc_ew(mc->tmp, mc->cap, NULL, NULL, NULL, &sc) && vkc_ew(mc->f, mc->f, mc->tmp, NULL, NULL, &add);
        }
        VkcNorm fn = {n, D, 1, 0, D, D, 0, D, D, (int)d->o_dn, 0, 0, mt->eps, 1.f};
        VkcNorm kn = {n * KV, hd, KV, 0, kvo, hd, 0, kvo, hd, (int)d->o_kcn, 0, 0, mt->eps, 1.f};
        VkcRope rp = {n * KV, KV, 0, kvo, hd, hd / 2, 0, hd};
        const int s0 = d->ring && n > d->rows ? n - d->rows : 0;   /* a ring keeps the last of them */
        ok = ok && vkc_norm(mc->f, mc->prm, mc->f, &fn) && vkc_matmul(d->kc, mc->f, 0, mc->fk, 0, n) &&
             vkc_matmul(d->vc, mc->f, 0, mc->fv, 0, n) && vkc_norm(mc->fk, mc->prm, mc->fk, &kn) && vkc_rope(mc->fk, mc->cs, &rp) &&
             ink2mc_put_rows(d->K, mc->fk, d, pb + s0, n - s0, s0, kvo) && ink2mc_put_rows(d->V, mc->fv, d, pb + s0, n - s0, s0, kvo);
    }
    return ok;
}

/* at a chain forward's end: its n captured rows pending */
static int ink2mc_commit(Model *m, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt ? mt->mc : NULL;
    if (mc && mc->pendn + n <= mc->cap_rows) mc->pendn += n;
    return 1;
}
/* at the start of a chain forward's frame of n rows at pb: the pending rows that are still the
 * context before pb, and room for n more (the context made now when there is none) */
static int ink2mc_begin(Model *m, int pb, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt ? mt->mc : NULL;
    if (!mc) return 1;
    if (pb != mc->pend0 + mc->pendn) {   /* another position: a rollback's rows, a new prompt */
        if (pb > mc->pend0 && pb < mc->pend0 + mc->pendn) mc->pendn = pb - mc->pend0;
        else if (!ink2mc_flush(m)) return 0;
        if (!mc->pendn) mc->pend0 = pb;
    }
    if (mc->pendn + n > mc->cap_rows) { if (!ink2mc_flush(m)) return 0; mc->pend0 = pb; }
    return 1;
}

/* in a verify's frame, before its layers: the rows of the target's sliding layers (rings) its n
 * rows at pb will overwrite, on the device and on the host */
static int ink2mc_save(Model *m, int pb, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt ? mt->mc : NULL; Ink2Chain *ch = ink2c_of(m);
    const Cfg *c = &m->c;
    if (!mc || n > VKC_DMOE_ROWS) return 0;
    size_t o = 0; int ok = 1;
    VkcRegion rg[VKC_DMOE_ROWS * 64];
    for (int v = 0; v < ch->NS && ok; v++) {
        const int cap = ch->cap[v], KV = L_KV(c, v), hd = L_HD(c, v);
        if (cap <= 0 || cap >= m->max_t) continue;   /* none held, or the whole context: no ring rows to keep */
        if (n * KV > VKC_DMOE_ROWS * 64) return 0;
        int nr = 0;
        for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++, nr++) {
            const size_t off = ((size_t)h * cap + (size_t)(pb + r) % cap) * hd, s = o + (size_t)nr * hd;
            /* float16 mirrors (ch->kvh): the row's halves as words, two a word, at half the offsets (hd is even) */
            rg[nr] = ch->kvh ? (VkcRegion){s / 2, off / 2, (size_t)hd / 2} : (VkcRegion){s, off, (size_t)hd};
            memcpy(mc->hsv + s, m->K[v] + off, hd * sizeof(float));
            memcpy(mc->hsv + mc->sv_n + s, m->V[v] + off, hd * sizeof(float));
        }
        ok = vkc_copy_regions(mc->ksv, ch->kc[v], rg, nr) && vkc_copy_regions(mc->vsv, ch->vc[v], rg, nr);
        o += (size_t)nr * hd;
    }
    return ok;
}
/* after a verify of n rows at t that kept a + 1 of them: the states after row a, and the ring rows
 * of rows a + 1.. back (device and host); the host's convolution states the device's */
static int ink2mc_rollback(Model *m, int t, int n, int a) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt->mc; Ink2Chain *ch = ink2c_of(m);
    Cfg *c = &m->c;
    size_t o = 0; int ok = vkc_begin();
    VkcRegion rg[VKC_DMOE_ROWS * 64];
    for (int v = 0; v < ch->NS && ok; v++) {
        const int cap = ch->cap[v], KV = L_KV(c, v), hd = L_HD(c, v);
        if (cap <= 0 || cap >= m->max_t) continue;   /* none held, or the whole context: no ring rows to keep */
        int nr = 0, k = 0;
        for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++, k++) {
            if (r <= a) continue;
            const size_t off = ((size_t)h * cap + (size_t)(t + r) % cap) * hd, s = o + (size_t)k * hd;
            rg[nr++] = ch->kvh ? (VkcRegion){off / 2, s / 2, (size_t)hd / 2} : (VkcRegion){off, s, (size_t)hd};   /* as saved */
            memcpy(m->K[v] + off, mc->hsv + s, hd * sizeof(float));
            memcpy(m->V[v] + off, mc->hsv + mc->sv_n + s, hd * sizeof(float));
        }
        ok = vkc_copy_regions(ch->kc[v], mc->ksv, rg, nr) && vkc_copy_regions(ch->vc[v], mc->vsv, rg, nr);
        o += (size_t)k * hd;
    }
    ok = ok && (!ch->csd_n || (vkc_copy(ch->rings, 0, ch->rings, (size_t)(a + 1) * ch->csd_n, ch->csd_n) &&
                               vkc_copy(ch->csd, 0, ch->rings, 0, ch->csd_n))) && vkc_submit(1);
    if (!ok) return 0;
    const float *csd = (const float *)vkc_ptr(ch->csd);
    for (int i = 0; i < ch->NS; i++) for (int b = 0; b < 4; b++)
        memcpy(m->cs[b][i], csd + ch->o_csd[(size_t)b * ch->NS + i], (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    mc->pendn -= n - (a + 1) < mc->pendn ? n - (a + 1) : mc->pendn;   /* the rejected rows' captures */
    mc->rollbacks++;
    return 1;
}

/* K drafts after `tok` at position t, the context holding positions before t (ink2m_draft's, on
 * the device); 0 = the device would not */
static int ink2mc_draft(Model *m, int tok, int t, int K, int *out) {
    Ink2Mtp *mt = m->mtp; Ink2Mc *mc = mt->mc; Ink2Chain *ch = ink2c_of(m);
    const Cfg *c = &m->c;
    const int B = mt->B, D = mt->D, H = mt->H, KV = mt->KV, hd = mt->hd, qo = H * hd, kvo = KV * hd, grp = H / KV, I = mt->I;
    const double t0 = now_s();
    float *h0 = falloc((int64_t)B * D), *cs = ink2mc_rope_table(mt, t, B);
    ink2m_embed(m, tok, h0);
    for (int r = 1; r < B; r++) memcpy(h0 + (int64_t)r * D, mt->mask, (size_t)D * sizeof(float));
    int ok = vkc_begin() && ink2mc_flush(m) && vkc_write(mc->h, 0, h0, (size_t)B * D * 4) &&
             vkc_write(mc->dcs, 0, cs, (size_t)B * hd * 4);
    free(h0); free(cs);
    VkcRegion qr[INK2M_MAXB * 64], orr[INK2M_MAXB * 64];
    int nq = 0;
    if (B * KV > INK2M_MAXB * 64) return 0;
    for (int r = 0; r < B; r++) for (int g = 0; g < KV; g++, nq++) {   /* q [row][head] <-> qp [kv head][row][its group] */
        qr[nq] = (VkcRegion){((size_t)g * B + r) * grp * hd, (size_t)r * qo + (size_t)g * grp * hd, (size_t)grp * hd};
        orr[nq] = (VkcRegion){qr[nq].src, qr[nq].dst, qr[nq].n};
    }
    VkcEw add = {VKC_EW_ADD, B * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    VkcEw glu = {VKC_EW_SWIGLU, B * I, I, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    for (int i = 0; i < mt->L && ok; i++) {
        Ink2McLayer *d = &mc->l[i];
        VkcNorm ni = {B, D, 1, 0, D, D, 0, D, D, (int)d->o_in, 0, 0, mt->eps, 1.f};
        VkcNorm np = {B, D, 1, 0, D, D, 0, D, D, (int)d->o_post, 0, 0, mt->eps, 1.f};
        VkcNorm qn = {B * H, hd, H, 0, qo, hd, 0, qo, hd, (int)d->o_qn, 0, 0, mt->eps, 1.f};
        VkcNorm kn = {B * KV, hd, KV, 0, kvo, hd, 0, kvo, hd, (int)d->o_kn, 0, 0, mt->eps, 1.f};
        VkcRope rq = {B * H, H, 0, qo, hd, hd / 2, 0, hd}, rk = {B * KV, KV, 0, kvo, hd, hd / 2, 0, hd};
        VkcAttnW w; memset(&w, 0, sizeof w);
        w.a = (VkcAttn){1, B * H, KV, hd, t + B - 1, d->rows, 0, B * qo, hd, 0, 0, 0, 0, 0, B * qo, 0, 0,
                        (float)(1.0 / sqrt((double)hd)), 0, 0};
        w.win = mt->l[i].local && mt->win > 0 ? mt->win + B : 0;
        w.ring = d->ring ? d->rows : 0; w.kv_pm = 1;
        ok = vkc_norm(mc->h, mc->prm, mc->x, &ni) && vkc_matmul(d->q, mc->x, 0, mc->q, 0, B) &&
             vkc_matmul(d->k, mc->x, 0, mc->kb, 0, B) && vkc_matmul(d->v, mc->x, 0, mc->vb, 0, B) &&
             vkc_norm(mc->q, mc->prm, mc->q, &qn) && vkc_norm(mc->kb, mc->prm, mc->kb, &kn) &&
             vkc_rope(mc->q, mc->dcs, &rq) && vkc_rope(mc->kb, mc->dcs, &rk) &&
             ink2mc_put_rows(d->K, mc->kb, d, t, B, 0, kvo) && ink2mc_put_rows(d->V, mc->vb, d, t, B, 0, kvo) &&
             vkc_copy_regions(mc->qp, mc->q, qr, nq) && vkc_attn_w(mc->qp, d->K, d->V, mc->aop, NULL, NULL, NULL, &w) &&
             vkc_copy_regions(mc->ao, mc->aop, orr, nq) && vkc_matmul(d->o, mc->ao, 0, mc->x, 0, B) &&
             vkc_ew(mc->h, mc->h, mc->x, NULL, NULL, &add) && vkc_norm(mc->h, mc->prm, mc->x, &np) &&
             vkc_matmul(d->g, mc->x, 0, mc->g, 0, B) && vkc_matmul(d->u, mc->x, 0, mc->u, 0, B) &&
             vkc_ew(mc->g, mc->g, mc->u, NULL, NULL, &glu) && vkc_matmul(d->d, mc->g, 0, mc->x, 0, B) &&
             vkc_ew(mc->h, mc->h, mc->x, NULL, NULL, &add);
    }
    VkcNorm nf = {B, D, 1, 0, D, D, 0, D, D, (int)mc->o_norm, 0, 0, mt->eps, 1.f};
    ok = ok && vkc_norm(mc->h, mc->prm, mc->x, &nf) && vkc_copy(mc->hdn, 0, mc->x, 0, (size_t)B * D) && vkc_submit(1);
    if (!ok) return 0;
    double tc = now_s();
    mc->t_layers += tc - t0;
    /* the head, row by row (ink2m_draft's), lm_head on the device */
    const int R = mt->R, Z = 2 * R + 2 * D, V = c->unpad_vocab;
    float *h = falloc((int64_t)B * D), *z = falloc(Z), *gco = falloc(3 * R), *s = calloc((size_t)R, sizeof(float)), *ov = falloc(R);
    float *y = falloc(D);
    memcpy(h, vkc_ptr(mc->hdn), (size_t)B * D * sizeof(float));
    int prev = tok;
    for (int k = 1; k <= K && ok; k++) {
        memcpy(z, s, (size_t)R * sizeof(float));
        wt_row_f32(mt->w1, (int64_t)prev * R, z + R, R);
        memcpy(z + 2 * R, h + (int64_t)k * D, (size_t)D * sizeof(float));
        ink2m_embed(m, prev, z + 2 * R + D);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < 3 * R; o++) {
            const float *w = mc->rnn + (int64_t)o * Z; float a = 0.f;
            for (int e = 0; e < Z; e++) a += w[e] * z[e];
            gco[o] = a;
        }
        for (int e = 0; e < R; e++) {
            const float gt = 1.f / (1.f + expf(-(gco[e] + mt->rnn_b[e])));
            s[e] = gt * s[e] + (1.f - gt) * tanhf(gco[R + e] + mt->rnn_b[R + e]);
            ov[e] = tanhf(gco[2 * R + e] + mt->rnn_b[2 * R + e]);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < D; o++) {
            const float *w = mc->hout + (int64_t)o * R; float a = 0.f;
            for (int e = 0; e < R; e++) a += w[e] * ov[e];
            y[o] = h[(int64_t)k * D + o] + a + mt->hout_b[o];
        }
        const double tl = now_s();
        mc->t_cpu += tl - tc;
        ok = vkc_begin() && vkc_write(mc->y, 0, y, (size_t)D * 4) && vkc_matmul(mc->lm ? mc->lm : ch->t_lm, mc->y, 0, mc->lo, 0, 1) && vkc_submit(1);
        tc = now_s();
        mc->t_lm += tc - tl;
        if (!ok) break;
        const float *lo = (const float *)vkc_ptr(mc->lo);
        int best = 0;
        for (int v = 1; v < V; v++) if (lo[v] > lo[best]) best = v;
        out[k - 1] = prev = best;
    }
    free(h); free(z); free(gco); free(s); free(ov); free(y);
    return ok;
}

/* ink2m_step on the chain: the drafts, the verify of [tok, drafts] as one chain forward, the
 * states back to after the rows it keeps */
static int ink2mc_step(Model *m, int tok, int t, int *out) {
    Ink2Mtp *mt = m->mtp; Ink2Chain *ch = ink2c_of(m);
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab, D = c->hidden;
    int K = mt->K;
    if (K > VKC_DMOE_ROWS - 1) K = VKC_DMOE_ROWS - 1;
    if (K > INK2M_MAXB - 1) K = INK2M_MAXB - 1;
    if (t + K + 1 > m->max_t) K = m->max_t - t - 1;
    if (K < 1 || !ch || !ch->ok || ch->failed || !mt->mc) return ink2m_plain(m, tok, t, out);
    double t0 = now_s();
    int ids[INK2M_MAXB];
    ids[0] = tok;
    int from_lookup = 0;
    if (!g_ink2m_known && mt->lookup) {
        const int nk = ink2m_lookup_draft(m, tok, t, K, ids + 1);
        if (nk > 0) { K = nk; from_lookup = 1; }
    }
    if (!from_lookup) {
        if (!g_ink2m_known) K = ink2m_pick_k(mt, K);
        mt->ksteps[K]++;
        if (K == 0) {   /* drafting does not pay here: a plain step, timed */
            const int r = ink2m_plain(m, tok, t, out);
            ink2m_ema(&mt->tk[0], now_s() - t0);
            return r;
        }
        if (g_ink2m_known) ink2m_draft(m, tok, t, K, ids + 1);   /* tests: the oracle's drafts */
        else if (!ink2mc_draft(m, tok, t, K, ids + 1)) return ink2m_plain(m, tok, t, out);
    } else {
        mt->ksteps[K]++;
    }
    mt->t_draft += now_s() - t0;
    const int n = K + 1;
    float *x = falloc((int64_t)n * D), *lg = falloc(V), *vl = falloc((int64_t)n * V);
    for (int s = 0; s < n; s++) ink2m_embed(m, ids[s], x + (int64_t)s * D);
    double t1 = now_s();
    ch->vrows = n; ch->snap = (int)ch->csd_n; ch->vlog = vl;
    const int took = ink2c_forward(m, x, n, t, 0, lg);
    ch->vrows = 0; ch->snap = 0; ch->vlog = NULL;
    free(x); free(lg);
    if (took != 1) { free(vl); return ink2m_plain(m, tok, t, out); }   /* nothing fed: declined, or the CPU took over at t */
    mt->t_verify += now_s() - t1;
    m->kv_len = t + n;
    kv_prefix_record(&m->kvp, ids, t, n);
    int tf[INK2M_MAXB] = {0};
    for (int r = 0; r < n; r++) {
        const float *lr = vl + (int64_t)r * V;
        int best = 0;
        for (int v = 1; v < V; v++) if (lr[v] > lr[best]) best = v;
        tf[r] = best;
    }
    free(vl);
    int a = 0;
    while (a < K && ids[1 + a] == tf[a]) a++;
    for (int j = 0; j < a; j++) out[j] = ids[1 + j];
    out[a] = tf[a];
    mt->steps++; mt->drafted += (unsigned long long)K; mt->kept += (unsigned long long)a;
    if (from_lookup) {
        mt->lsteps++; mt->ldrafted += (unsigned long long)K; mt->lkept += (unsigned long long)a;
    } else {
        for (int j = 1; j <= K && j <= a + 1; j++) mt->acc[j] = 0.8 * mt->acc[j] + 0.2 * (j <= a);
        if (mt->probing) { mt->probing = 0; mt->probe_iv = a ? 4 : mt->probe_iv < 32 ? 2 * mt->probe_iv : 32; }
    }
    if (a < K) {
        double t2 = now_s();
        m->kv_len = t + a + 1;
        if (m->kvp.len > t + a + 1) m->kvp.len = t + a + 1;
        if (!ink2mc_rollback(m, t, n, a)) {   /* the device was lost: the CPU from the kept rows on */
            vkc_frame_failed("inkling2 MTP", t, 1);   /* the device lost only when it said so (#2793) */
            ink2c_recover(m, t + a + 1);
        }
        mt->t_redo += now_s() - t2;
    }
    if (!from_lookup) ink2m_ema(&mt->tk[K], now_s() - t0);
    return a + 1;
}
#endif /* COLI_VULKAN */

#ifdef COLI_CUDA
/* ---- INK2_MTP on the CUDA chain (g_ink2mcc; INK2_MTP_CHAIN=0: the CPU's drafter above) ----
 * Twin of the Vulkan-chain drafter (Ink2Mc), mapped onto cuda_chain.h's cc_* ops:
 *  - context caches K, V are head-major [KV][rows][hd] to match cc_attn_wr;
 *  - draft lm_head uses cc_pick when available (8-byte download instead of V floats);
 *  - verify saves ch->rings into ring_sv and sliding KV ring rows into ksv/vsv/hsv before the
 *    verify forward; on rejection (a < K), restores both and re-runs the a + 1 kept rows. */
typedef struct {
    ColiCudaTensor *q, *k, *v, *kc, *vc, *o, *g, *u, *d;
    CcBuf *K, *V; int rows, ring;     /* head-major [KV][rows][hd] */
    size_t o_in, o_post, o_dn, o_qn, o_kn, o_kcn;
} Ink2MccLayer;
typedef struct {
    Ink2MccLayer l[INK2M_MAXL];
    CcBuf *prm; size_t o_norm;
    CcBuf *cap; int cap_rows;         /* [nt][cap_rows][D] */
    int pend0, pendn;
    CcBuf *f, *tmp, *fk, *fv, *cs;
    CcBuf *h, *x, *q, *qp, *kb, *vb, *ao, *aop, *g, *u, *hdn, *dcs, *y, *lo, *pick_out;
    CcBuf *ksv, *vsv, *ring_sv; float *hsv; size_t sv_n;
    float *rnn, *hout;
    ColiCudaTensor *lm;
    unsigned long long rollbacks;
    double t_layers, t_cpu, t_lm;
    /* the rnn head on the device (ink2mcc_head_up; INK2_MTP_DEVHEAD=0: on the host, a round trip a draft) */
    int dhead;
    CcBuf *hws, *hhout, *hrb, *hhb, *htab, *hs[2], *hov, *hpre, *hids, *hpk[INK2M_MAXB];
    ColiCudaTensor *hwh;
} Ink2Mcc;

static int ink2mcc_layer_rows(const Ink2Mtp *mt, int i, int max_t, int *ring) {
    *ring = mt->l[i].local && mt->win > 0;
    if (*ring) return mt->win + 2 * mt->B;
    return (max_t + mt->B + 1023) / 1024 * 1024;
}
static float *ink2mcc_rope_table(const Ink2Mtp *mt, int p0, int n) {
    const int hd = mt->hd, half = hd / 2;
    float *cs = falloc((int64_t)n * hd);
    for (int r = 0; r < n; r++)
        for (int j = 0; j < half; j++) {
            const double inv = pow((double)mt->theta, -2.0 * j / hd);
            const float ang = (float)((double)(p0 + r) * inv);
            cs[(int64_t)r * hd + 2 * j] = cosf(ang); cs[(int64_t)r * hd + 2 * j + 1] = sinf(ang);
        }
    return cs;
}
/* scatter n rows of src [n][KV][hd] (starting at row s0) into head-major dst [KV][d->rows][hd] at positions p0..p0+n-1 */
static int ink2mcc_put_rows(CcBuf *dst, CcBuf *src, const Ink2MccLayer *d, int p0, int n, int s0, int KV, int hd) {
    if (n <= 0) return 1;
    const int nr = n * KV;
    CcRegion *rg = malloc((size_t)nr * sizeof *rg);
    if (!rg) return 0;
    int idx = 0;
    for (int r = 0; r < n; r++) {
        const int p = p0 + r, slot = d->ring ? p % d->rows : p;
        for (int h = 0; h < KV; h++, idx++)
            rg[idx] = (CcRegion){((size_t)h * d->rows + slot) * hd, ((size_t)(s0 + r) * KV + h) * hd, (size_t)hd};
    }
    int ok = cc_copy_regions(dst, src, rg, nr);
    free(rg);
    return ok;
}

#include "dflash_cuda.h"   /* INK2_DFLASH: DFlash2's drafter on the chain's device */
/* ---- INK2_DFLASH on the CUDA chain: DFlash2's drafter (dflash_cuda.h) through INK2_MTP's steps ----
 * Its context is the target's streams at dflash_config.target_layer_ids counted as INK2_MTP's are (k the stream
 * after k layer visits), the last one (48 of Inkling-2-Mini's 48) the output's mix through the final norm, as the
 * checkpoint's SGLang patch captures it (INK2_DFLASH_LAST=mix: the mix alone, x: the last visit's stream; on an
 * RTX 5090 the final norm's drafts were kept most: 5.3 a step on code, 1.45 on chat, against 4.3 / 1.0 for x).
 * A forward's taps go into the drafter's rows where
 * INK2_MTP's captures go (pend0/pendn, so at row 0 in a verify's graph); their keys and values reach its cache
 * (df_ctx) before the next block. The blocks' logits are the target's lm_head, cut to the real vocabulary (Vl). */
static void ink2df_embed(void *ctx, int id, float *out) { ink2m_embed((Model *)ctx, id, out); }
static int ink2df_prepare(Model *m, Ink2CuChain *ch, int rows) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = (Ink2Mcc *)mt->mcc; DfDrafter *d = (DfDrafter *)mt->df;
    const Cfg *c = &m->c;
    if (!d) {
        if (mt->df_failed) return 0;
        mt->df_failed = 1;
        d = calloc(1, sizeof *d); mc = calloc(1, sizeof *mc);
        if (!d || !mc || !df_load(d, mt->df_dir, c->hidden, c->vocab, g_ink_cuda_dev, ch->t_lm, ink2df_embed, m, c->n_layers, 0)) {
            free(d); free(mc);
            fprintf(stderr, "[CUDA] INK2_DFLASH: no drafter\n");
            return 0;
        }
        d->Vl = c->unpad_vocab;
        const char *e = getenv("INK2_DFLASH_LAST");
        const int last = e && !strcmp(e, "x") ? 0 : e && !strcmp(e, "mix") ? 1 : 2;
        int ok = 1;
        mt->nt = d->nt; mt->df_fin = -1;
        for (int j = 0; j < d->nt; j++) {
            if (d->tl[j] > c->n_state) ok = 0;
            mt->tl[j] = d->tl[j] == c->n_state && last ? c->n_state + 1 : d->tl[j];
            if (d->tl[j] == c->n_state && last == 2) mt->df_fin = j;
        }
        /* the slow verify's rollback (ink2mcc_save/_restore, KV_SLOTS=1) keeps the target's ring rows here */
        size_t sv = 0;
        for (int v = 0; v < c->n_state; v++) sv += (size_t)L_KV(c, v) * L_HD(c, v) * CC_MOE_FRAME_ROWS;
        mc->sv_n = sv;
        ok = ok && (mc->ksv = cc_buf(sv * 4, CC_DEV)) && (mc->vsv = cc_buf(sv * 4, CC_DEV)) &&
             (mc->ring_sv = cc_buf((ch->csd_n ? ch->csd_n : 1) * 4, CC_DEV)) && (mc->hsv = malloc(2 * sv * 4));
        if (!ok) {
            fprintf(stderr, "[CUDA] INK2_DFLASH: a target layer past the model's, or no memory for the rollback: no drafter\n");
            df_free(d); free(d); free(mc);
            return 0;
        }
        mt->B = d->bs;
        if (mt->K > d->bs - 1) mt->K = d->bs - 1;
        mt->df = d; mt->mcc = mc; mt->df_failed = 0;
        fprintf(stderr, "[CUDA] INK2_DFLASH: the drafter on the chain, taps");
        for (int j = 0; j < mt->nt; j++) fprintf(stderr, " %d%s", mt->tl[j], j == mt->df_fin ? " (final norm)" : "");
        fprintf(stderr, ", blocks of %d, %d drafts a step (INK2_DFLASH_K), the head's %d rows\n", d->bs, mt->K, d->Vl);
    }
    if (rows < 256) rows = 256;
    if (rows > mc->cap_rows) {
        mc->pendn = 0;
        if (!df_reserve(d, rows, m->max_t + d->bs)) return 0;
        mc->cap_rows = rows;
    }
    return 1;
}
static int ink2df_capture(Model *m, Ink2Mcc *mc, int k, CcBuf *x, int n) {
    Ink2Mtp *mt = m->mtp;
    for (int j = 0; j < mt->nt; j++)
        if (mt->tl[j] == k && !df_tap((DfDrafter *)mt->df, x, 0, mt->D, 1, n, j, mc->pendn)) return 0;
    return 1;
}
/* in an open frame: the pending rows' keys and values into the drafter's cache */
static int ink2df_flush(Model *m, Ink2Mcc *mc) {
    Ink2Mtp *mt = m->mtp; DfDrafter *d = (DfDrafter *)mt->df; Ink2CuChain *ch = ink2cc_of(m);
    const int n = mc->pendn, pb = mc->pend0;
    mc->pend0 += n; mc->pendn = 0;
    int ok = ch != NULL;
    if (ok && mt->df_fin >= 0) {
        const int D = d->D, o = mt->df_fin * D, row = d->nt * D;
        CcNorm np = {n, D, 1, o, row, D, o, row, D, (int)ch->o_final, 0, 0, m->c.eps, 1.f};
        ok = cc_norm(d->feat, ch->prm, d->feat, &np);
    }
    ok = ok && df_ctx(d, n, pb);
    if (ok) {   /* the rows a block reads (df_ready); a gap (another slot's steps) is drafted over, as INK2_MTP does */
        d->fed = 0; d->len = pb + n;
        if (pb == 0 || d->len > d->hi) d->hi = d->len;
    }
    return ok;
}
/* up to K drafts after tok at t into out: how many (0: none) */
static int ink2df_draft(Model *m, int tok, int t, int K, int *out) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = (Ink2Mcc *)mt->mcc;
    const double t0 = now_s();
    if (mc->pendn && !(cc_begin() && ink2mcc_flush(m) && cc_submit(1))) return 0;
    float *emb = falloc(m->c.hidden), prob[DF_MAX_B];
    ink2m_embed(m, tok, emb);
    const int k = df_draft((DfDrafter *)mt->df, emb, tok, t, K, out, prob);
    free(emb);
    mc->t_layers += now_s() - t0;
    return k;
}

/* The drafts' rnn head on the device: its matrices, and the gates' share of every token's w1 row and
 * embedding made once (tab [V][3R] = [W_w1 | W_e] [w1[v]; embed(v)], a GEMM of the vocabulary's rows), so a
 * draft's K steps run in the frame of its layers, the token each picks read on the device by the next. */
static int ink2mcc_head_up(Model *m, Ink2Mtp *mt, Ink2Mcc *mc) {
    const char *e = getenv("INK2_MTP_DEVHEAD");
    if ((e && *e == '0') || !cc_ink2_rnn_ready() || !cc_pick_ready() || mt->B > INK2M_MAXB) return 0;
    const double t0 = now_s();
    const int R = mt->R, D = mt->D, V = m->c.unpad_vocab, Z = 2 * R + 2 * D, W = R + D;
    float *ws = falloc((int64_t)3 * R * R), *wh = falloc((int64_t)3 * R * D), *we = falloc((int64_t)3 * R * W);
    for (int o = 0; o < 3 * R; o++) {   /* z = [s; w1[prev]; h_k; embed(prev)] */
        const float *row = mc->rnn + (int64_t)o * Z;
        memcpy(ws + (int64_t)o * R, row, (size_t)R * 4);
        memcpy(we + (int64_t)o * W, row + R, (size_t)R * 4);
        memcpy(wh + (int64_t)o * D, row + 2 * R, (size_t)D * 4);
        memcpy(we + (int64_t)o * W + R, row + 2 * R + D, (size_t)D * 4);
    }
    Ink2CuChain *ch = ink2cc_of(m);
    ColiCudaTensor *twe = NULL;
    int ok = ch && ink2cc_f32(ch, &mc->hwh, wh, D, 3 * R) && ink2cc_f32(ch, &twe, we, W, 3 * R) &&
             (mc->hws = cc_buf((size_t)3 * R * R * 4, CC_DEV)) && (mc->hhout = cc_buf((size_t)D * R * 4, CC_DEV)) &&
             (mc->hrb = cc_buf((size_t)3 * R * 4, CC_DEV)) && (mc->hhb = cc_buf((size_t)D * 4, CC_DEV)) &&
             (mc->htab = cc_buf((size_t)V * 3 * R * 4, CC_DEV)) && (mc->hs[0] = cc_buf((size_t)R * 4, CC_DEV)) &&
             (mc->hs[1] = cc_buf((size_t)R * 4, CC_DEV)) && (mc->hov = cc_buf((size_t)R * 4, CC_DEV)) &&
             (mc->hpre = cc_buf((size_t)mt->B * 3 * R * 4, CC_DEV)) &&
             (mc->hids = cc_buf(INK2M_MAXB * 4, CC_DOWN));
    for (int k = 0; ok && k < INK2M_MAXB; k++) ok = (mc->hpk[k] = cc_buf(8, CC_DEV)) != NULL;
    ok = ok && cc_begin() && cc_write(mc->hws, 0, ws, (size_t)3 * R * R * 4) && cc_write(mc->hhout, 0, mc->hout, (size_t)D * R * 4) &&
         cc_write(mc->hrb, 0, mt->rnn_b, (size_t)3 * R * 4) && cc_write(mc->hhb, 0, mt->hout_b, (size_t)D * 4) && cc_submit(1);
    free(ws); free(wh); free(we);
    const int C = 2048;
    float *x = ok ? falloc((int64_t)C * W) : NULL;
    CcBuf *xd = ok ? cc_buf((size_t)C * W * 4, CC_DEV) : NULL;
    ok = ok && x && xd;
    for (int v0 = 0; ok && v0 < V; v0 += C) {
        const int n = V - v0 < C ? V - v0 : C;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < n; r++) {
            wt_row_f32(mt->w1, (int64_t)(v0 + r) * R, x + (int64_t)r * W, R);
            ink2m_embed(m, v0 + r, x + (int64_t)r * W + R);
        }
        ok = cc_begin() && cc_write(xd, 0, x, (size_t)n * W * 4) && cc_matmul(twe, xd, 0, mc->htab, (size_t)v0 * 3 * R, n) && cc_submit(1);
    }
    free(x); cc_free(xd); coli_cuda_tensor_free(twe);
    if (!ok) {
        fprintf(stderr, "[CUDA] INK2_MTP: the rnn head stays on the host (no device memory for its %.0f MiB)\n", (double)V * 3 * R * 4 / 1048576.0);
        return 0;
    }
    fprintf(stderr, "[CUDA] INK2_MTP: the rnn head on the device (its gates' share of %d tokens, %.0f MiB, made in %.2f s)\n",
            V, (double)V * 3 * R * 4 / 1048576.0, now_s() - t0);
    return 1;
}

static int ink2mcc_prepare(Model *m, int rows) {
    Ink2Mtp *mt = m->mtp; Ink2CuChain *ch = ink2cc_of(m);
    if (!mt || !ch || !ch->ok) return 0;
    if (mt->df_dir) return ink2df_prepare(m, ch, rows);
    Ink2Mcc *mc = (Ink2Mcc *)mt->mcc;
    const Cfg *c = &m->c;
    const int D = mt->D, hd = mt->hd, KV = mt->KV, kvo = KV * hd, qo = mt->H * hd, B = mt->B, I = mt->I, R = mt->R;
    if (!mc) {
        if (!cc_attn_wr_ready()) {
            fprintf(stderr, "[CUDA] INK2_MTP: backend lacks cc_attn_wr; no drafter\n");
            return 0;
        }
        if (!(mc = calloc(1, sizeof *mc))) return 0;
        size_t n = 0;
        for (int i = 0; i < mt->L; i++) {
            Ink2MtpLayer *l = &mt->l[i]; Ink2MccLayer *d = &mc->l[i];
            if (!(d->q = ink2cc_mat(&l->q, D, qo)) || !(d->k = ink2cc_mat(&l->k, D, kvo)) ||
                !(d->v = ink2cc_mat(&l->v, D, kvo)) || !(d->kc = ink2cc_mat(&l->kc, D, kvo)) ||
                !(d->vc = ink2cc_mat(&l->vc, D, kvo)) || !(d->o = ink2cc_mat(&l->o, qo, D)) ||
                !(d->g = ink2cc_mat(&l->g, D, I)) || !(d->u = ink2cc_mat(&l->u, D, I)) ||
                !(d->d = ink2cc_mat(&l->d, I, D))) {
                fprintf(stderr, "[CUDA] INK2_MTP: a drafter matrix did not reach the device; no drafter\n");
                free(mc); return 0;
            }
            d->o_in = n; n += D; d->o_post = n; n += D; d->o_dn = n; n += D;
            d->o_qn = n; n += hd; d->o_kn = n; n += hd; d->o_kcn = n; n += hd;
        }
        mc->o_norm = n; n += D;
        float *a = falloc((int64_t)n);
        for (int i = 0; i < mt->L; i++) {
            Ink2MtpLayer *l = &mt->l[i]; Ink2MccLayer *d = &mc->l[i];
            memcpy(a + d->o_in, l->in_ln, D * sizeof(float)); memcpy(a + d->o_post, l->post_ln, D * sizeof(float));
            memcpy(a + d->o_dn, l->dn, D * sizeof(float)); memcpy(a + d->o_qn, l->qn, hd * sizeof(float));
            memcpy(a + d->o_kn, l->kn, hd * sizeof(float)); memcpy(a + d->o_kcn, l->kcn, hd * sizeof(float));
        }
        memcpy(a + mc->o_norm, mt->norm, D * sizeof(float));
        int ok = (mc->prm = cc_buf(n * sizeof(float), CC_DEV)) && cc_begin() && cc_write(mc->prm, 0, a, n * sizeof(float)) &&
                 cc_submit(1);
        free(a);
        const int64_t Z = 2 * (int64_t)R + 2 * D;
        mc->rnn = falloc(3 * R * Z); mc->hout = falloc((int64_t)D * R);
        wt_row_f32(mt->rnn, 0, mc->rnn, (int)(3 * R * Z));
        wt_row_f32(mt->hout, 0, mc->hout, D * R);
        size_t sv = 0;
        for (int v = 0; v < c->n_state; v++) sv += (size_t)L_KV(c, v) * L_HD(c, v) * CC_MOE_FRAME_ROWS;
        mc->sv_n = sv;
        ok = ok && (mc->h = cc_buf((size_t)B * D * 4, CC_DEV)) && (mc->x = cc_buf((size_t)B * D * 4, CC_DEV)) &&
             (mc->q = cc_buf((size_t)B * qo * 4, CC_DEV)) && (mc->qp = cc_buf((size_t)B * qo * 4, CC_DEV)) &&
             (mc->ao = cc_buf((size_t)B * qo * 4, CC_DEV)) && (mc->aop = cc_buf((size_t)B * qo * 4, CC_DEV)) &&
             (mc->kb = cc_buf((size_t)B * kvo * 4, CC_DEV)) && (mc->vb = cc_buf((size_t)B * kvo * 4, CC_DEV)) &&
             (mc->g = cc_buf((size_t)B * I * 4, CC_DEV)) && (mc->u = cc_buf((size_t)B * I * 4, CC_DEV)) &&
             (mc->hdn = cc_buf((size_t)B * D * 4, CC_DOWN)) && (mc->dcs = cc_buf((size_t)B * hd * 4, CC_DEV)) &&
             (mc->y = cc_buf((size_t)D * 4, CC_DEV)) &&
             (mc->lo = cc_buf((size_t)c->unpad_vocab * 4, cc_pick_ready() ? CC_DEV : CC_DOWN)) &&
             (!cc_pick_ready() || (mc->pick_out = cc_buf(8, CC_DOWN))) &&
             (mc->ksv = cc_buf(sv * 4, CC_DEV)) && (mc->vsv = cc_buf(sv * 4, CC_DEV)) &&
             (mc->ring_sv = cc_buf((ch->csd_n ? ch->csd_n : 1) * 4, CC_DEV)) && (mc->hsv = malloc(2 * sv * 4));
        if (!ok) { fprintf(stderr, "[CUDA] INK2_MTP: no device memory for the drafter; no drafter\n"); return 0; }
        if (mt->lmq && !coli_cuda_tensor_upload_g(&mc->lm, mt->lmq, mt->lms, 4, c->hidden, c->unpad_vocab, g_ink_cuda_dev, 64))
            mc->lm = NULL;
        free(mt->lmq); free(mt->lms); mt->lmq = NULL; mt->lms = NULL;
        mc->dhead = ink2mcc_head_up(m, mt, mc);
        mt->mcc = mc;
        fprintf(stderr, "[CUDA] INK2_MTP: the drafter on the chain (%d layers, blocks of %d, %d drafts a step, its head %s)\n",
                mt->L, B, mt->K, mc->lm ? "int4 g64" : "the target's");
    }
    if (rows < 256) rows = 256;
    if (rows > mc->cap_rows) {
        mc->pendn = 0;
        const size_t r = (size_t)rows;
        if (!cc_reserve(&mc->cap, (size_t)mt->nt * r * D * 4, CC_DEV) || !cc_reserve(&mc->f, r * D * 4, CC_DEV) ||
            !cc_reserve(&mc->tmp, r * D * 4, CC_DEV) || !cc_reserve(&mc->fk, r * kvo * 4, CC_DEV) ||
            !cc_reserve(&mc->fv, r * kvo * 4, CC_DEV) || !cc_reserve(&mc->cs, r * hd * 4, CC_DEV)) return 0;
        mc->cap_rows = rows;
    }
    for (int i = 0; i < mt->L; i++) {
        Ink2MccLayer *d = &mc->l[i];
        int ring, want = ink2mcc_layer_rows(mt, i, m->max_t, &ring);
        if (want <= d->rows) continue;
        CcBuf *K = cc_buf((size_t)want * kvo * 4, CC_DEV), *V = cc_buf((size_t)want * kvo * 4, CC_DEV);
        int ok = K && V;
        if (ok && d->K) {
            CcRegion *rg = malloc((size_t)KV * sizeof *rg);
            ok = rg != NULL;
            if (ok) {
                for (int h = 0; h < KV; h++)
                    rg[h] = (CcRegion){(size_t)h * want * hd, (size_t)h * d->rows * hd, (size_t)d->rows * hd};
                ok = cc_begin() && cc_copy_regions(K, d->K, rg, KV) && cc_copy_regions(V, d->V, rg, KV) && cc_submit(1);
                free(rg);
            }
        }
        if (!ok) { cc_free(K); cc_free(V); return 0; }
        cc_free(d->K); cc_free(d->V);
        d->K = K; d->V = V; d->rows = want; d->ring = ring;
    }
    return 1;
}

static int ink2mcc_capture(Model *m, int k, CcBuf *x, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    if (!mc || mc->pendn + n > mc->cap_rows) return 1;
    if (mt->df) return ink2df_capture(m, mc, k, x, n);
    for (int j = 0; j < mt->nt; j++)
        if (mt->tl[j] == k && !cc_copy(mc->cap, ((size_t)j * mc->cap_rows + mc->pendn) * mt->D, x, 0, (size_t)n * mt->D)) return 0;
    return 1;
}
static int ink2mcc_flush(Model *m) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    if (!mc || !mc->pendn) return 1;
    if (mt->df) return ink2df_flush(m, mc);
    const int n = mc->pendn, pb = mc->pend0;
    mc->pend0 += n; mc->pendn = 0;
    const int D = mt->D, hd = mt->hd, KV = mt->KV, kvo = KV * hd;
    float *cs = ink2mcc_rope_table(mt, pb, n);
    int ok = cc_write(mc->cs, 0, cs, (size_t)n * hd * 4);
    free(cs);
    for (int i = 0; i < mt->L && ok; i++) {
        Ink2MccLayer *d = &mc->l[i];
        for (int j = 0; j < mt->nt && ok; j++) {
            CcEw sc = {CC_EW_SCALE, n * D, D, 1, 0, 1, 0, (int)((size_t)j * mc->cap_rows * D), 0, 0, 0, mt->fuse[i][j]};
            CcEw add = {CC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            ok = j == 0 ? cc_ew(mc->f, mc->cap, NULL, NULL, NULL, &sc)
                        : cc_ew(mc->tmp, mc->cap, NULL, NULL, NULL, &sc) && cc_ew(mc->f, mc->f, mc->tmp, NULL, NULL, &add);
        }
        CcNorm fn = {n, D, 1, 0, D, D, 0, D, D, (int)d->o_dn, 0, 0, mt->eps, 1.f};
        CcNorm kn = {n * KV, hd, KV, 0, kvo, hd, 0, kvo, hd, (int)d->o_kcn, 0, 0, mt->eps, 1.f};
        CcRope rp = {n * KV, KV, 0, kvo, hd, hd / 2, 0, hd};
        const int s0 = d->ring && n > d->rows ? n - d->rows : 0;
        ok = ok && cc_norm(mc->f, mc->prm, mc->f, &fn) && cc_matmul(d->kc, mc->f, 0, mc->fk, 0, n) &&
             cc_matmul(d->vc, mc->f, 0, mc->fv, 0, n) && cc_norm(mc->fk, mc->prm, mc->fk, &kn) && cc_rope(mc->fk, mc->cs, &rp) &&
             ink2mcc_put_rows(d->K, mc->fk, d, pb + s0, n - s0, s0, KV, hd) &&
             ink2mcc_put_rows(d->V, mc->fv, d, pb + s0, n - s0, s0, KV, hd);
    }
    return ok;
}
static int ink2mcc_pendn(Model *m) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    return mc ? mc->pendn : 0;
}
/* what a graphed verify's captures write into (ink2cc_verify_run's fingerprint) */
static unsigned long long ink2mcc_fp(Model *m) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    CcBuf *cap = !mc ? NULL : mt->df ? ((DfDrafter *)mt->df)->feat : mc->cap;
    return cap ? (unsigned long long)(uintptr_t)cc_dev_addr(cap) ^ ((unsigned long long)mc->cap_rows << 48) : 0ULL;
}
static int ink2mcc_commit(Model *m, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    if (mc && mc->pendn + n <= mc->cap_rows) mc->pendn += n;
    return 1;
}
static int ink2mcc_begin(Model *m, int pb, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL;
    if (!mc) return 1;
    if (pb != mc->pend0 + mc->pendn) {
        if (pb > mc->pend0 && pb < mc->pend0 + mc->pendn) mc->pendn = pb - mc->pend0;
        else if (!ink2mcc_flush(m)) return 0;
        if (!mc->pendn) mc->pend0 = pb;
    }
    if (mc->pendn + n > mc->cap_rows) { if (!ink2mcc_flush(m)) return 0; mc->pend0 = pb; }
    return 1;
}
static int ink2mcc_save(Model *m, int pb, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = mt ? (Ink2Mcc *)mt->mcc : NULL; Ink2CuChain *ch = ink2cc_of(m);
    const Cfg *c = &m->c;
    if (!mc || !ch || n > CC_MOE_FRAME_ROWS) return 0;
    if (ch->q8_kv) {
        const int cur_slot = ink2cc_cur();
        if (cur_slot < 0 || cur_slot >= ch->nslot || !ch->slot_kv[cur_slot]) return 0;
        const size_t rb = (size_t)cur_slot * ch->csd_n;
        int ok = !ch->csd_n || cc_copy(mc->ring_sv, 0, ch->rings, rb, ch->csd_n);
        size_t o = 0;
        CcRegion rg[2 * CC_MOE_FRAME_ROWS * 64];
        for (int v = 0; v < ch->NS && ok; v++) {
            const int x = cur_slot * ch->NS + v;
            const int cap = ch->scap[x], KV = L_KV(c, v), hd = L_HD(c, v);
            if (cap <= 0 || cap >= ch->smax[cur_slot]) continue;   /* global layers need only kv_len rewind */
            if ((hd & 3) != 0 || n * KV > CC_MOE_FRAME_ROWS * 64) return 0;
            const size_t hd4 = (size_t)(hd >> 2);
            const size_t kq0 = ch->sq_kq[x] >> 2, ks0 = ch->sq_ks[x] >> 2;
            const size_t vq0 = ch->sq_vq[x] >> 2, vs0 = ch->sq_vs[x] >> 2;
            int nr = 0;
            for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++) {
                const size_t row = (size_t)h * (size_t)cap + (size_t)(pb + r) % (size_t)cap;
                const size_t s = o + (size_t)(r * KV + h) * (size_t)hd;
                rg[nr++] = (CcRegion){s, kq0 + row * hd4, hd4};
                rg[nr++] = (CcRegion){s + hd4, ks0 + row, 1};
            }
            ok = cc_copy_regions(mc->ksv, ch->slot_kv[cur_slot], rg, nr);
            if (!ok) break;
            nr = 0;
            for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++) {
                const size_t row = (size_t)h * (size_t)cap + (size_t)(pb + r) % (size_t)cap;
                const size_t s = o + (size_t)(r * KV + h) * (size_t)hd;
                rg[nr++] = (CcRegion){s, vq0 + row * hd4, hd4};
                rg[nr++] = (CcRegion){s + hd4, vs0 + row, 1};
            }
            ok = cc_copy_regions(mc->vsv, ch->slot_kv[cur_slot], rg, nr);
            o += (size_t)n * (size_t)KV * (size_t)hd;
        }
        return ok;
    }
    int ok = !ch->csd_n || cc_copy(mc->ring_sv, 0, ch->rings, 0, ch->csd_n);
    size_t o = 0;
    CcRegion rg[CC_MOE_FRAME_ROWS * 64];
    for (int v = 0; v < ch->NS && ok; v++) {
        const int cap = ch->cap[v], KV = L_KV(c, v), hd = L_HD(c, v);
        if (cap <= 0 || cap >= m->max_t) continue;
        if (n * KV > CC_MOE_FRAME_ROWS * 64) return 0;
        int nr = 0;
        for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++, nr++) {
            const size_t off = ((size_t)h * cap + (size_t)(pb + r) % cap) * hd, s = o + (size_t)nr * hd;
            rg[nr] = ch->kvh ? (CcRegion){s / 2, off / 2, (size_t)hd / 2} : (CcRegion){s, off, (size_t)hd};
            memcpy(mc->hsv + s, m->K[v] + off, hd * sizeof(float));
            memcpy(mc->hsv + mc->sv_n + s, m->V[v] + off, hd * sizeof(float));
        }
        ok = cc_copy_regions(mc->ksv, ch->kc[v], rg, nr) && cc_copy_regions(mc->vsv, ch->vc[v], rg, nr);
        o += (size_t)nr * hd;
    }
    return ok;
}
/* Restore ch->rings and all n sliding KV ring rows to pre-verify state, then caller re-runs kept rows. */
static int ink2mcc_restore(Model *m, int t, int n) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = (Ink2Mcc *)mt->mcc; Ink2CuChain *ch = ink2cc_of(m);
    Cfg *c = &m->c;
    if (!mc || !ch || n > CC_MOE_FRAME_ROWS) return 0;
    if (ch->q8_kv) {
        const int cur_slot = ink2cc_cur();
        if (cur_slot < 0 || cur_slot >= ch->nslot || !ch->slot_kv[cur_slot]) return 0;
        const size_t rb = (size_t)cur_slot * ch->csd_n;
        size_t o = 0; int ok = cc_begin();
        CcRegion rg[2 * CC_MOE_FRAME_ROWS * 64];
        for (int v = 0; v < ch->NS && ok; v++) {
            const int x = cur_slot * ch->NS + v;
            const int cap = ch->scap[x], KV = L_KV(c, v), hd = L_HD(c, v);
            if (cap <= 0 || cap >= ch->smax[cur_slot]) continue;
            if ((hd & 3) != 0 || n * KV > CC_MOE_FRAME_ROWS * 64) { cc_finish(); return 0; }
            const size_t hd4 = (size_t)(hd >> 2);
            const size_t kq0 = ch->sq_kq[x] >> 2, ks0 = ch->sq_ks[x] >> 2;
            const size_t vq0 = ch->sq_vq[x] >> 2, vs0 = ch->sq_vs[x] >> 2;
            int nr = 0;
            for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++) {
                const size_t row = (size_t)h * (size_t)cap + (size_t)(t + r) % (size_t)cap;
                const size_t s = o + (size_t)(r * KV + h) * (size_t)hd;
                rg[nr++] = (CcRegion){kq0 + row * hd4, s, hd4};
                rg[nr++] = (CcRegion){ks0 + row, s + hd4, 1};
            }
            ok = cc_copy_regions(ch->slot_kv[cur_slot], mc->ksv, rg, nr);
            if (!ok) break;
            nr = 0;
            for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++) {
                const size_t row = (size_t)h * (size_t)cap + (size_t)(t + r) % (size_t)cap;
                const size_t s = o + (size_t)(r * KV + h) * (size_t)hd;
                rg[nr++] = (CcRegion){vq0 + row * hd4, s, hd4};
                rg[nr++] = (CcRegion){vs0 + row, s + hd4, 1};
            }
            ok = cc_copy_regions(ch->slot_kv[cur_slot], mc->vsv, rg, nr);
            o += (size_t)n * (size_t)KV * (size_t)hd;
        }
        ch->scs_where[cur_slot] = INK2CC_DEV; ch->shost_zero[cur_slot] = 0;
        ok = ok && (!ch->csd_n || cc_copy(ch->rings, rb, mc->ring_sv, 0, ch->csd_n)) && cc_submit(1);
        if (!ok) return 0;
        mc->pendn -= n < mc->pendn ? n : mc->pendn;
        mc->rollbacks++;
        return 1;
    }
    size_t o = 0; int ok = cc_begin();
    CcRegion rg[CC_MOE_FRAME_ROWS * 64];
    for (int v = 0; v < ch->NS && ok; v++) {
        const int cap = ch->cap[v], KV = L_KV(c, v), hd = L_HD(c, v);
        if (cap <= 0 || cap >= m->max_t) continue;
        int nr = 0;
        for (int r = 0; r < n; r++) for (int h = 0; h < KV; h++, nr++) {
            const size_t off = ((size_t)h * cap + (size_t)(t + r) % cap) * hd, s = o + (size_t)nr * hd;
            rg[nr] = ch->kvh ? (CcRegion){off / 2, s / 2, (size_t)hd / 2} : (CcRegion){off, s, (size_t)hd};
            memcpy(m->K[v] + off, mc->hsv + s, hd * sizeof(float));
            memcpy(m->V[v] + off, mc->hsv + mc->sv_n + s, hd * sizeof(float));
        }
        ok = cc_copy_regions(ch->kc[v], mc->ksv, rg, nr) && cc_copy_regions(ch->vc[v], mc->vsv, rg, nr);
        o += (size_t)nr * hd;
    }
    ch->cs_where = INK2CC_DEV; ch->host_zero = 0;
    ok = ok && (!ch->csd_n || cc_copy(ch->rings, 0, mc->ring_sv, 0, ch->csd_n)) && cc_submit(1);
    if (!ok) return 0;
    mc->pendn -= n < mc->pendn ? n : mc->pendn;
    mc->rollbacks++;
    return 1;
}

static int ink2mcc_draft(Model *m, int tok, int t, int K, int *out) {
    Ink2Mtp *mt = m->mtp; Ink2Mcc *mc = (Ink2Mcc *)mt->mcc; Ink2CuChain *ch = ink2cc_of(m);
    const Cfg *c = &m->c;
    const int B = mt->B, D = mt->D, H = mt->H, KV = mt->KV, hd = mt->hd, qo = H * hd, kvo = KV * hd, grp = H / KV, I = mt->I;
    const double t0 = now_s();
    float *h0 = falloc((int64_t)B * D), *cs = ink2mcc_rope_table(mt, t, B);
    ink2m_embed(m, tok, h0);
    for (int r = 1; r < B; r++) memcpy(h0 + (int64_t)r * D, mt->mask, (size_t)D * sizeof(float));
    int ok = cc_begin() && ink2mcc_flush(m) && cc_write(mc->h, 0, h0, (size_t)B * D * 4) &&
             cc_write(mc->dcs, 0, cs, (size_t)B * hd * 4);
    free(h0); free(cs);
    CcRegion qr[INK2M_MAXB * 64], orr[INK2M_MAXB * 64];
    int nq = 0;
    if (B * KV > INK2M_MAXB * 64) return 0;
    for (int r = 0; r < B; r++) for (int g = 0; g < KV; g++, nq++) {
        qr[nq] = (CcRegion){((size_t)g * B + r) * grp * hd, (size_t)r * qo + (size_t)g * grp * hd, (size_t)grp * hd};
        orr[nq] = (CcRegion){qr[nq].src, qr[nq].dst, qr[nq].n};
    }
    CcEw add = {CC_EW_ADD, B * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    CcEw glu = {CC_EW_SWIGLU, B * I, I, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    for (int i = 0; i < mt->L && ok; i++) {
        Ink2MccLayer *d = &mc->l[i];
        CcNorm ni = {B, D, 1, 0, D, D, 0, D, D, (int)d->o_in, 0, 0, mt->eps, 1.f};
        CcNorm np = {B, D, 1, 0, D, D, 0, D, D, (int)d->o_post, 0, 0, mt->eps, 1.f};
        CcNorm qn = {B * H, hd, H, 0, qo, hd, 0, qo, hd, (int)d->o_qn, 0, 0, mt->eps, 1.f};
        CcNorm kn = {B * KV, hd, KV, 0, kvo, hd, 0, kvo, hd, (int)d->o_kn, 0, 0, mt->eps, 1.f};
        CcRope rq = {B * H, H, 0, qo, hd, hd / 2, 0, hd}, rk = {B * KV, KV, 0, kvo, hd, hd / 2, 0, hd};
        CcAttnW w; memset(&w, 0, sizeof w);
        w.a = (CcAttn){1, B * H, KV, hd, t + B - 1, d->rows, 0, B * qo, hd, 0, 0, 0, 0, 0, B * qo, 0, 0,
                       (float)(1.0 / sqrt((double)hd)), 0, 0};
        w.win = mt->l[i].local && mt->win > 0 ? mt->win + B : 0;
        ok = cc_norm(mc->h, mc->prm, mc->x, &ni) && cc_matmul(d->q, mc->x, 0, mc->q, 0, B) &&
             cc_matmul(d->k, mc->x, 0, mc->kb, 0, B) && cc_matmul(d->v, mc->x, 0, mc->vb, 0, B) &&
             cc_norm(mc->q, mc->prm, mc->q, &qn) && cc_norm(mc->kb, mc->prm, mc->kb, &kn) &&
             cc_rope(mc->q, mc->dcs, &rq) && cc_rope(mc->kb, mc->dcs, &rk) &&
             ink2mcc_put_rows(d->K, mc->kb, d, t, B, 0, KV, hd) && ink2mcc_put_rows(d->V, mc->vb, d, t, B, 0, KV, hd) &&
             cc_copy_regions(mc->qp, mc->q, qr, nq) && cc_attn_wr(mc->qp, d->K, d->V, mc->aop, NULL, NULL, &w, d->ring ? d->rows : 0) &&
             cc_copy_regions(mc->ao, mc->aop, orr, nq) && cc_matmul(d->o, mc->ao, 0, mc->x, 0, B) &&
             cc_ew(mc->h, mc->h, mc->x, NULL, NULL, &add) && cc_norm(mc->h, mc->prm, mc->x, &np) &&
             cc_matmul(d->g, mc->x, 0, mc->g, 0, B) && cc_matmul(d->u, mc->x, 0, mc->u, 0, B) &&
             cc_ew(mc->g, mc->g, mc->u, NULL, NULL, &glu) && cc_matmul(d->d, mc->g, 0, mc->x, 0, B) &&
             cc_ew(mc->h, mc->h, mc->x, NULL, NULL, &add);
    }
    CcNorm nf = {B, D, 1, 0, D, D, 0, D, D, (int)mc->o_norm, 0, 0, mt->eps, 1.f};
    const int R = mt->R, Z = 2 * R + 2 * D, V = c->unpad_vocab;
    if (mc->dhead) {   /* the head in the same frame: no round trip a draft */
        ok = ok && cc_norm(mc->h, mc->prm, mc->x, &nf) && cc_matmul(mc->hwh, mc->x, (size_t)D, mc->hpre, 0, K) &&
             cc_zero(mc->hs[0], 0, (size_t)R) && cc_write(mc->hpk[0], 0, &tok, sizeof tok);
        for (int k = 1; ok && k <= K; k++)
            ok = cc_ink2_rnn_gate(mc->hws, mc->hpre, (size_t)(k - 1) * 3 * R, mc->htab, mc->hpk[k - 1], V, mc->hrb,
                                  mc->hs[(k - 1) & 1], mc->hs[k & 1], mc->hov, R) &&
                 cc_ink2_rnn_out(mc->hhout, mc->hov, mc->x, (size_t)k * D, mc->hhb, mc->y, D, R) &&
                 cc_matmul(mc->lm ? mc->lm : ch->t_lm, mc->y, 0, mc->lo, 0, 1) &&
                 cc_pick(mc->lo, mc->hpk[k], V) &&
                 cc_copy(mc->hids, (size_t)(k - 1), mc->hpk[k], 0, 1);
        ok = ok && cc_submit(1);
        if (!ok) return 0;
        memcpy(out, cc_ptr(mc->hids), (size_t)K * sizeof(int));
        mc->t_layers += now_s() - t0;
        return 1;
    }
    ok = ok && cc_norm(mc->h, mc->prm, mc->x, &nf) && cc_copy(mc->hdn, 0, mc->x, 0, (size_t)B * D) && cc_submit(1);
    if (!ok) return 0;
    double tc = now_s();
    mc->t_layers += tc - t0;
    float *h = falloc((int64_t)B * D), *z = falloc(Z), *gco = falloc(3 * R), *s = calloc((size_t)R, sizeof(float)), *ov = falloc(R);
    float *y = falloc(D);
    memcpy(h, cc_ptr(mc->hdn), (size_t)B * D * sizeof(float));
    int prev = tok;
    const int use_pick = mc->pick_out != NULL;
    for (int k = 1; k <= K && ok; k++) {
        memcpy(z, s, (size_t)R * sizeof(float));
        wt_row_f32(mt->w1, (int64_t)prev * R, z + R, R);
        memcpy(z + 2 * R, h + (int64_t)k * D, (size_t)D * sizeof(float));
        ink2m_embed(m, prev, z + 2 * R + D);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < 3 * R; o++) {
            const float *w = mc->rnn + (int64_t)o * Z; float a = 0.f;
            for (int e = 0; e < Z; e++) a += w[e] * z[e];
            gco[o] = a;
        }
        for (int e = 0; e < R; e++) {
            const float gt = 1.f / (1.f + expf(-(gco[e] + mt->rnn_b[e])));
            s[e] = gt * s[e] + (1.f - gt) * tanhf(gco[R + e] + mt->rnn_b[R + e]);
            ov[e] = tanhf(gco[2 * R + e] + mt->rnn_b[2 * R + e]);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < D; o++) {
            const float *w = mc->hout + (int64_t)o * R; float a = 0.f;
            for (int e = 0; e < R; e++) a += w[e] * ov[e];
            y[o] = h[(int64_t)k * D + o] + a + mt->hout_b[o];
        }
        const double tl = now_s();
        mc->t_cpu += tl - tc;
        ok = cc_begin() && cc_write(mc->y, 0, y, (size_t)D * 4) &&
             cc_matmul(mc->lm ? mc->lm : ch->t_lm, mc->y, 0, mc->lo, 0, 1) &&
             (!use_pick || cc_pick(mc->lo, mc->pick_out, V)) && cc_submit(1);
        tc = now_s();
        mc->t_lm += tc - tl;
        if (!ok) break;
        int best = 0;
        if (use_pick) best = ((const int *)cc_ptr(mc->pick_out))[0];
        else {
            const float *lo = (const float *)cc_ptr(mc->lo);
            for (int v = 1; v < V; v++) if (lo[v] > lo[best]) best = v;
        }
        out[k - 1] = prev = best;
    }
    free(h); free(z); free(gco); free(s); free(ov); free(y);
    return ok;
}

static int ink2mcc_step(Model *m, int tok, int t, int *out) {
#ifndef INK2CC_MTP_HOOKS
    (void)ink2mcc_prepare; (void)ink2mcc_capture; (void)ink2mcc_commit; (void)ink2mcc_begin;
    (void)ink2mcc_save; (void)ink2mcc_restore; (void)ink2mcc_draft;
    return ink2m_plain(m, tok, t, out);
#else
    Ink2Mtp *mt = m->mtp; Ink2CuChain *ch = ink2cc_of(m);
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab, D = c->hidden;
    int K = mt->K;
    if (K > CC_MOE_FRAME_ROWS - 1) K = CC_MOE_FRAME_ROWS - 1;
    if (K > INK2M_MAXB - 1) K = INK2M_MAXB - 1;
    if (t + K + 1 > m->max_t) K = m->max_t - t - 1;
    if (K < 1 || !ch || !ch->ok || ch->failed || !mt->mcc) return ink2m_plain(m, tok, t, out);
    double t0 = now_s();
    int ids[INK2M_MAXB];
    ids[0] = tok;
    int from_lookup = 0;
    if (!g_ink2m_known && mt->lookup) {
        const int nk = ink2m_lookup_draft(m, tok, t, K, ids + 1);
        if (nk > 0) { K = nk; from_lookup = 1; }
    }
    if (!from_lookup) {
        if (!g_ink2m_known) K = ink2m_pick_k(mt, K);
        mt->ksteps[K]++;
        if (K == 0) {
            const int r = ink2m_plain(m, tok, t, out);
            ink2m_ema(&mt->tk[0], now_s() - t0);
            return r;
        }
        if (g_ink2m_known) ink2m_draft(m, tok, t, K, ids + 1);
        else if (mt->df) {   /* a block's drafts: none before its context is there */
            const int kd = ink2df_draft(m, tok, t, K, ids + 1);
            if (kd < 1) return ink2m_plain(m, tok, t, out);
            K = kd;
        } else if (!ink2mcc_draft(m, tok, t, K, ids + 1)) return ink2m_plain(m, tok, t, out);
    } else {
        mt->ksteps[K]++;
    }
    mt->t_draft += now_s() - t0;
    const int n = K + 1;
    float *x = falloc((int64_t)n * D), *lg = falloc(V);
    for (int s = 0; s < n; s++) ink2m_embed(m, ids[s], x + (int64_t)s * D);
    double t1 = now_s();
    int tf[INK2M_MAXB] = {0};
    /* KV_SLOTS: one graphed frame whose rows are a decode step's bits, the tokens picked on the device
     * and the rejected rows rolled back with one copy (ink2cc_verify) */
    const int fast = ink2cc_verify(m, x, n, t, tf);
    if (fast) mt->vgraph++; else mt->vslow++;
    if (!fast) {
        if (ch->failed) { free(x); free(lg); return ink2m_plain(m, tok, t, out); }
        float *vl = falloc((int64_t)n * V);
        ch->vrows = n; ch->vlog = vl;
        const int took = ink2cc_forward(m, x, NULL, n, t, 0, lg);
        ch->vrows = 0; ch->vlog = NULL;
        if (took != 1) { free(x); free(lg); free(vl); return ink2m_plain(m, tok, t, out); }
        for (int r = 0; r < n; r++) {
            const float *lr = vl + (int64_t)r * V;
            int best = 0;
            for (int v = 1; v < V; v++) if (lr[v] > lr[best]) best = v;
            tf[r] = best;
        }
        free(vl);
    }
    mt->t_verify += now_s() - t1;
    m->kv_len = t + n;
    kv_prefix_record(&m->kvp, ids, t, n);
    int a = 0;
    while (a < K && ids[1 + a] == tf[a]) a++;
    for (int j = 0; j < a; j++) out[j] = ids[1 + j];
    out[a] = tf[a];
    static int trace = -1;   /* INK2_MTP_TRACE=1: a line a step (position, rows, kept, the verify's path, the tokens) */
    if (trace < 0) { const char *e = getenv("INK2_MTP_TRACE"); trace = e && *e == '1'; }
    if (trace) {
        fprintf(stderr, "[mtp] t %d n %d kept %d %s%s:", t, n, a, fast ? "graph" : "slow", from_lookup ? " lookup" : "");
        for (int j = 0; j <= a; j++) fprintf(stderr, " %d", out[j]);
        fprintf(stderr, "\n");
    }
    mt->steps++; mt->drafted += (unsigned long long)K; mt->kept += (unsigned long long)a;
    if (from_lookup) {
        mt->lsteps++; mt->ldrafted += (unsigned long long)K; mt->lkept += (unsigned long long)a;
    } else {
        for (int j = 1; j <= K && j <= a + 1; j++) mt->acc[j] = 0.8 * mt->acc[j] + 0.2 * (j <= a);
        if (mt->probing) { mt->probing = 0; mt->probe_iv = a ? 4 : mt->probe_iv < 32 ? 2 * mt->probe_iv : 32; }
    }
    if (a < K) {
        double t2 = now_s();
        m->kv_len = t + a + 1;
        if (m->kvp.len > t + a + 1) m->kvp.len = t + a + 1;
        if (fast) {
            Ink2Mcc *mc = (Ink2Mcc *)mt->mcc;
            if (!ink2cc_verify_keep(m, n, a)) {
                if (!cc_lost()) cc_finish();
                ink2cc_fatal("the device failed during a verify's rollback");
            }
            if (mc) { mc->pendn -= n - (a + 1) < mc->pendn ? n - (a + 1) : mc->pendn; mc->rollbacks++; }   /* the rejected rows' captures */
        } else if (!ink2mcc_restore(m, t, n) || ink2cc_forward(m, x, NULL, a + 1, t, 0, lg) != 1) {
            if (!cc_lost()) cc_finish();
            ink2cc_recover(m, t + a + 1);
        }
        mt->t_redo += now_s() - t2;
    }
    free(x); free(lg);
    if (!from_lookup) ink2m_ema(&mt->tk[K], now_s() - t0);
    return a + 1;
#endif
}
#endif /* COLI_CUDA */

/* One step at the decode position t, `tok` (the target's choice there) not fed yet: its drafts,
 * the verify over [tok, drafts], and the state as if the target had decoded what it keeps.
 * out: the kept drafts and the target's token after them; returns how many (1..K+1). The
 * forward over the kept rows runs again when a draft is rejected (the convolution banks). */
static float *step_mm(Model *m, const int *ids, int S, int pos0, int *tf_out, const uint8_t *dmel, int naud);
static InkPinState *ink_pin_state_save(Model *m, InkPinState *reuse);
static void ink_pin_state_restore(Model *m, const InkPinState *st);
static void ink_pin_state_free(void *v);
static int ink2m_step(Model *m, int tok, int t, int *out) {
#ifdef COLI_VULKAN
    if (g_vk_chain) return g_ink2mc ? ink2mc_step(m, tok, t, out) : ink2m_plain(m, tok, t, out);   /* the state on the device */
#endif
#ifdef COLI_CUDA
    if (g_cu_chain) return g_ink2mcc ? ink2mcc_step(m, tok, t, out) : ink2m_plain(m, tok, t, out);
    if (m->mtp->df_dir) return ink2m_plain(m, tok, t, out);   /* INK2_DFLASH drafts on the chain alone */
#endif
    Ink2Mtp *mt = m->mtp;
    const Cfg *c = &m->c;
    int K = mt->K;
    if (K > INK2M_MAXB - 1) K = INK2M_MAXB - 1;
    if (t + K + 1 > m->max_t) K = m->max_t - t - 1;
    if (K < 1) {   /* no room for a draft: one plain step */
        int *tf = malloc((size_t)(t + 1) * sizeof(int));
        float *lg = step_mm(m, &tok, 1, t, tf, NULL, 0);
        free(lg); out[0] = tf[t]; free(tf);
        return 1;
    }
    int ids[INK2M_MAXB];
    ids[0] = tok;
    int from_lookup = 0;
    if (!g_ink2m_known && mt->lookup) {
        const int nk = ink2m_lookup_draft(m, tok, t, K, ids + 1);
        if (nk > 0) { K = nk; from_lookup = 1; }
    }
    if (!from_lookup) ink2m_draft(m, tok, t, K, ids + 1);
    /* the snapshot a rejection needs: the banks, and the sliding layers' ring rows the verify overwrites */
    static InkPinState *snap;
    snap = ink_pin_state_save(m, snap);
    size_t ringn = 0;
    for (int i = 0; i < c->n_state; i++) {   /* a loop pass's layers have rings of their own */
        const int win = kv_ring_rows(c, i, m->max_t);
        if (win < m->max_t) ringn += (size_t)2 * L_KV(c, i) * (K + 1) * L_HD(c, i);
    }
    float *ring = ringn ? falloc((int64_t)ringn) : NULL, *rp = ring;
    for (int i = 0; i < c->n_state; i++) {
        const int win = kv_ring_rows(c, i, m->max_t), hd = L_HD(c, i);
        if (win >= m->max_t) continue;
        for (int j = 0; j <= K; j++)
            for (int h = 0; h < L_KV(c, i); h++, rp += 2 * hd) {
                const int64_t off = ((int64_t)h * win + (t + j) % win) * hd;
                memcpy(rp, m->K[i] + off, (size_t)hd * sizeof(float));
                memcpy(rp + hd, m->V[i] + off, (size_t)hd * sizeof(float));
            }
    }
    double t0 = now_s();
    int *tf = malloc((size_t)(t + K + 1) * sizeof(int));
    float *lg = step_mm(m, ids, K + 1, t, tf, NULL, 0);
    free(lg);
    mt->t_verify += now_s() - t0;
    int a = 0;
    while (a < K && ids[1 + a] == tf[t + a]) a++;
    for (int j = 0; j < a; j++) out[j] = ids[1 + j];
    out[a] = tf[t + a];
    free(tf);
    mt->steps++; mt->drafted += (unsigned long long)K; mt->kept += (unsigned long long)a;
    if (from_lookup) {
        mt->lsteps++; mt->ldrafted += (unsigned long long)K; mt->lkept += (unsigned long long)a;
    }
    if (a < K) {   /* the state back to before the verify, then the kept rows again */
        double t1 = now_s();
        ink_pin_state_restore(m, snap);
        rp = ring;
        for (int i = 0; i < c->n_state; i++) {
            const int win = kv_ring_rows(c, i, m->max_t), hd = L_HD(c, i);
            if (win >= m->max_t) continue;
            /* every row: the forward again reads the older positions there before it writes the
             * kept ones (a slot of a kept row held a position the window still sees) */
            for (int j = 0; j <= K; j++)
                for (int h = 0; h < L_KV(c, i); h++, rp += 2 * hd) {
                    const int64_t off = ((int64_t)h * win + (t + j) % win) * hd;
                    memcpy(m->K[i] + off, rp, (size_t)hd * sizeof(float));
                    memcpy(m->V[i] + off, rp + hd, (size_t)hd * sizeof(float));
                }
        }
        if (m->kvp.len > t) m->kvp.len = t;
        lg = step_mm(m, ids, a + 1, t, NULL, NULL, 0);
        free(lg);
        mt->t_redo += now_s() - t1;
    }
    free(ring);
    return a + 1;
}

static void ink2m_report(const Model *m) {
    const Ink2Mtp *mt = m->mtp;
    if (!mt || !mt->steps) return;
    fprintf(stderr, "[inkling2] INK2_MTP: %llu steps, %llu of %llu drafts kept (%.2f a step, %.2f tokens a step), "
                    "drafting %.2f s, verifying %.2f s, the kept rows again %.2f s (a step: %.2f + %.2f + %.2f ms)\n",
            mt->steps, mt->kept, mt->drafted, (double)mt->kept / mt->steps, 1.0 + (double)mt->kept / mt->steps,
            mt->t_draft, mt->t_verify, mt->t_redo,
            1e3 * mt->t_draft / mt->steps, 1e3 * mt->t_verify / mt->steps, 1e3 * mt->t_redo / mt->steps);
    if (mt->lsteps)
        fprintf(stderr, "[inkling2] INK2_LOOKUP: %llu steps, %llu of %llu drafts kept (%.2f a step)\n",
                mt->lsteps, mt->lkept, mt->ldrafted, (double)mt->lkept / mt->lsteps);
#ifdef COLI_VULKAN
    const Ink2Mc *mc = mt->mc;
    if (mc) fprintf(stderr, "[VK] INK2_MTP: the drafts: layers %.3f s, the head on the host %.3f s, lm_head %.3f s; %llu rollbacks; "
                            "steps with 0/1/2/3/4+ drafts %llu/%llu/%llu/%llu/%llu\n",
                    mc->t_layers, mc->t_cpu, mc->t_lm, mc->rollbacks, mt->ksteps[0], mt->ksteps[1], mt->ksteps[2], mt->ksteps[3],
                    mt->ksteps[4] + mt->ksteps[5] + mt->ksteps[6] + mt->ksteps[7]);
#endif
#ifdef COLI_CUDA
    const Ink2Mcc *mcc = (const Ink2Mcc *)mt->mcc;
    if (mcc) fprintf(stderr, "[CUDA] INK2_MTP: the drafts: layers %.3f s, the head on the host %.3f s, lm_head %.3f s; %llu rollbacks; "
                             "steps with 0/1/2/3/4+ drafts %llu/%llu/%llu/%llu/%llu\n",
                     mcc->t_layers, mcc->t_cpu, mcc->t_lm, mcc->rollbacks, mt->ksteps[0], mt->ksteps[1], mt->ksteps[2], mt->ksteps[3],
                     mt->ksteps[4] + mt->ksteps[5] + mt->ksteps[6] + mt->ksteps[7]);
    if (mt->vgraph || mt->vslow)
        fprintf(stderr, "[CUDA] INK2_MTP: %llu steps through the verify graph (a decode step's bits), %llu the other way%s\n",
                mt->vgraph, mt->vslow, mcc && mcc->dhead ? "; the drafts' head on the device" : "");
    if (mt->df) df_report((const DfDrafter *)mt->df);
#endif
}
/* serve: each request's drafting on its own line (the counters start again) */
static void ink2m_report_reset(Model *m) {
    Ink2Mtp *mt = m->mtp;
    if (!mt || !mt->steps) return;
    ink2m_report(m);
    mt->steps = mt->drafted = mt->kept = mt->lsteps = mt->ldrafted = mt->lkept = mt->vgraph = mt->vslow = 0;
    mt->t_draft = mt->t_verify = mt->t_redo = 0.0;
    memset(mt->ksteps, 0, sizeof mt->ksteps);
#ifdef COLI_CUDA
    Ink2Mcc *mcc = (Ink2Mcc *)mt->mcc;
    if (mcc) { mcc->t_layers = mcc->t_cpu = mcc->t_lm = 0.0; mcc->rollbacks = 0; }
    DfDrafter *df = (DfDrafter *)mt->df;
    if (df) { df->blocks = df->ctx_rows = 0; df->ms = df->ctx_ms = 0.0; }
#endif
#ifdef COLI_VULKAN
    Ink2Mc *mc = mt->mc;
    if (mc) { mc->t_layers = mc->t_cpu = mc->t_lm = 0.0; mc->rollbacks = 0; }
#endif
}

#endif /* INKLING2_MTP_H */
