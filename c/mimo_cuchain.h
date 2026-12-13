/* mimo_cuchain.h -- MiMo-V2.6's layers as a dense chain on the CUDA device (cuda_chain.h), the twin
 * of mimo_chain.h (Vulkan): the same frames, the same caches and the same fallbacks, read there.
 * Included once by mimo.c in a COLI_CUDA build, after the CPU pieces it reuses (moe() for the
 * routed experts, which runs the CUDA tier's batch, cu_tier.h, and the CPU's share).
 *
 * What runs where, per layer, for one block of rows (decode: one row):
 *   device: the routed sum of the layer before joins the residual, the input RMSNorm, the fused
 *     qkv projection, partial RoPE on q and k (the CPU's own cosf/sinf in a host table, one per
 *     layer kind), the value scale, the new K/V rows into the device's mirrors, attention with
 *     the layer's sliding window and sink logits (cc_attn_w, cc_attn_wr on a ring), o_proj, the
 *     residual add, the post-attention RMSNorm; the dense layer's MLP too. A MoE layer's frame
 *     ends with the normalized rows going down and is waited for.
 *   host: moe() as the CPU runs it on those rows (the router, the tier's batch and the CPU's
 *     share, joined in each row's routing order). MiMo has no shared expert.
 *   last frame: the final norm and lm_head on the last row (every row for a read-out).
 *
 * The caches. The host's stay canonical, in the CPU's layout (a full layer [ctx][kvh][hd], V
 * [ctx][kvh][vd]; a windowed layer a ring of rows = min(window, ctx), position p in row p %
 * rows), and each step's new rows reach them when the step's last frame is done: a device lost
 * in the middle of a step loses nothing the host holds, and the CPU runs the step's remaining
 * rows from where its caches end. The device mirrors each layer behind a watermark (positions
 * below it equal the host's), in the layout the CUDA chain's attention reads: head-major
 * ([kvh][rows][hd]), and V as wide as K (MiMo's values are 128 wide, its queries and keys
 * 192): a value row's last hd - vd floats are never written, and only reach the output's last
 * hd - vd columns of each head, which the chain drops before o_proj. A step at pos_base lowers
 * the watermark to it and uploads the host's rows below (a ring whole, it is small); a CPU step
 * lowers it to its own; a photo that rewrites the host's rings drops theirs to 0.
 *
 * The mirrors take memory the expert tier would hold, and MiMo's decode is its experts' (about
 * 95% of a token on an RTX PRO 4000, the disk and the CPU's share): mirrors for the whole
 * 131072-position context (7 GB) left the tier 1184 experts instead of 2105 and the decode a
 * tenth slower than the per-matrix path, mirrors for 16384 (0.9 GB) 1941 and the decode the
 * same. So a full layer's mirror holds COLI_CUDA_KV_ROWS positions (16384, at most the
 * context), planned once (COLI_KV_PLAN), and a step past them takes the per-matrix path, as a
 * step the chain declines: the host's caches hold every position, nothing moves.
 *
 * A windowed layer's attention: one decode row reads its ring in place (cc_attn_wr: the window
 * is the ring's rows); a block of rows gathers the window's earlier rows from the ring and its
 * own new rows into one linear scratch, attends there, then writes its last rows into the ring,
 * as mimo_chain.h and the CPU's attention() do.
 *
 * The chain declines (the per-matrix path runs: cu_dense.h's matmuls, the CPU's attention) when
 * the dense part did not fit cu_dense.h's budget whole, for a matrix the device has no form for
 * (the release's FP8 and BF16: MIMO_DENSE_BITS=8 makes them int8), for head dims past 256 or a
 * value wider than its key, with several conversations at once (KV_SLOTS), and under MIMO_TRACE.
 * COLI_CUDA_CHAIN=0 keeps the per-matrix path. */
#ifndef MIMO_CUCHAIN_H
#define MIMO_CUCHAIN_H
#include "cuda_chain.h"

static size_t mimo_cu_w(const DW *d);   /* mimo.c: a matrix's bytes on the card */

typedef struct {
    int ok, failed;
    int rows, held;                            /* scratch capacity in rows; the most reserved */
    int wcap;                                  /* a windowed block's scratch rows a head (window - 1 + rows) */
    int rd_off[2];                             /* the RoPE table of each layer kind in cs */
    CcBuf *prm;                                /* the norms and the sink logits */
    size_t *o_ln1, *o_ln2, *o_sink, o_final;
    ColiCudaTensor **t_qkv, **t_o, **t_g, **t_u, **t_d, *t_head;
    CcBuf **kc, **vc;                          /* the mirrors, head-major [kvh][cap][hd] */
    int *cap, *kv_valid;
    int full_cap;                              /* the positions every full layer's mirror holds (0: none) */
    int said_cap;
    size_t *o_kvd;                             /* a layer's new K rows in kvd (V after them) */
    CcBuf *x, *nrm, *tmp, *qkv, *kn, *vn, *wk, *wv, *octx, *ctx, *g, *u, *fin;
    CcBuf *h2d, *kvd, *outd, *routed, *cs;
    float *host_out, *stage; size_t stage_n;
    unsigned long long forwards, frames, rows_run;
    double wait_ms, host_ms;
    /* MTP drafts (mimo.c's mtp_draft): the MTP layer (M 1) at L in the arrays above, with its own ring
     * on the card only; the trunk's last rows (after its final norm) and the layer's outputs (after its
     * final_layernorm) in rings of mh_cap rows by position, the host's bookkeeping beside */
    int M, mh_cap;
    size_t o_men, o_mhn, o_mfn;
    ColiCudaTensor *t_eh;
    CcBuf *mh, *my, *me, *mcat, *mx, *mhin;
    int mh_lo, mh_hi;                          /* the trunk rows mh holds: positions [lo, hi) */
    int y_lo, y_hi;                            /* the entries my holds */
    int valid, from;                           /* the layer's ring: entries [from, valid] read from the trunk's rows */
    unsigned long long mt_frames;
    double mt_ms;
} McuChain;
static McuChain *g_mcu;
static int g_mcu_on;     /* decided at start (mcu_decide) */
static int g_mcu_off;    /* declined for good */

/* the geometry of layer li's attention (mimo_chain.h's McGeo) */
typedef struct { int k, nh, kvh, hd, vd, qd, kd, vdd, rw, half, rows, swa; } McuGeo;
static McuGeo mcu_geo(const Model *m, int li) {
    const Cfg *c = &m->c;
    McuGeo g;
    g.k = c->swa[li]; g.swa = g.k;
    g.nh = c->heads[g.k]; g.kvh = c->kv_heads[g.k]; g.hd = c->head_dim[g.k]; g.vd = c->v_dim[g.k];
    g.qd = g.nh * g.hd; g.kd = g.kvh * g.hd; g.vdd = g.kvh * g.vd; g.rw = g.qd + g.kd + g.vdd;
    g.half = c->rope_dim[g.k] / 2;
    g.rows = m->L[li].rows;
    return g;
}
/* the positions a full layer's mirror holds: COLI_CUDA_KV_ROWS (16384), at most the host's rows */
static int mcu_kv_cap(const Model *m, int li) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_KV_ROWS"); r = e && atoi(e) > 0 ? atoi(e) : 16384; }
    const int rows = m->L[li].rows;
    return m->c.swa[li] || rows < r ? rows : r;
}
/* a prompt chunk's rows: 512, 2048 on a card that shares the host's memory (each expert more rows a step: the tier's GEMMs
 * where it ran a GEMV an expert; MiMo-V2.6-Flash IQ2_XXS on a GB10, an 11.3K-token prompt 134 s at 512, 88 at 2048, 87 at
 * 4096 with a slower decode after it) */
static int mcu_rows_env(void) {
    static int r = -1;
    if (r < 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
        r = e && atoi(e) > 0 ? atoi(e) : coli_cuda_device_integrated(g_cud.dev) ? 2048 : 512;
    }
    return r;
}
/* why the chain cannot run this model (NULL: it can) */
static const char *mcu_check(const Model *m) {
    const Cfg *c = &m->c;
    for (int k = 0; k < 2; k++) {
        if (c->head_dim[k] > 256 || c->head_dim[k] < 1) return "a head dim past the attention's 256";
        if (c->v_dim[k] > c->head_dim[k]) return "a value wider than its key";
    }
    if (g_mimo_mux_slots > 1) return "several conversations at once (KV_SLOTS): their caches stay on the host";
    if (dw_cu_fmt(&m->head) < 0) return "the head in a form the device has no matmul for";
    for (int i = 0; i < c->n_layers; i++) {
        const Layer *l = &m->L[i];
        if (dw_cu_fmt(&l->qkv) < 0 || dw_cu_fmt(&l->o) < 0 ||
            (!c->moe[i] && (dw_cu_fmt(&l->gate) < 0 || dw_cu_fmt(&l->up) < 0 || dw_cu_fmt(&l->down) < 0)))
            return "a dense matrix in a form the device has no matmul for (the release's FP8 or BF16: MIMO_DENSE_BITS=8)";
    }
    return NULL;
}
/* the device's KV mirrors in bytes: a full layer's mcu_kv_cap positions, a windowed one its ring */
static size_t mcu_kv_bytes(const Model *m) {
    size_t b = 0;
    for (int i = 0; i < m->c.n_layers; i++) {
        McuGeo g = mcu_geo(m, i);
        b += (size_t)2 * mcu_kv_cap(m, i) * g.kvh * g.hd * sizeof(float);
    }
    return b;
}
/* what the chain allocates at its first forward beside its matrices: the mirrors and a chunk's
 * scratch (the tier's budget leaves it: VktConfig.chain_bytes) */
static size_t mcu_plan_bytes(const Model *m) {
    const Cfg *c = &m->c;
    size_t row = 0;
    for (int i = 0; i < c->n_layers; i++) {
        McuGeo g = mcu_geo(m, i);
        size_t r = (size_t)3 * c->hidden + g.rw + g.kd + g.vdd + (size_t)g.nh * (g.hd + g.vd) + 2 * (size_t)c->dense_inter;
        if (r > row) row = r;
    }
    size_t mt = 0;
    if (m->n_mtp) {   /* the MTP layer: its matrices, its ring and the row rings */
        const Layer *l = &m->L[c->n_layers];
        McuGeo g = mcu_geo(m, c->n_layers);
        mt += mimo_cu_w(&l->qkv) + mimo_cu_w(&l->o) + mimo_cu_w(&l->gate) + mimo_cu_w(&l->up) + mimo_cu_w(&l->down) +
              mimo_cu_w(&m->mt_eh) + (size_t)2 * g.rows * g.kvh * g.hd * sizeof(float) + (size_t)6 * g.rows * c->hidden * sizeof(float);
    }
    return mcu_kv_bytes(m) + (size_t)mcu_rows_env() * row * 2 * sizeof(float) + (size_t)c->vocab * sizeof(float) + ((size_t)64 << 20) + mt;
}
/* at start, before the tier: whether the chain will run (the tier then leaves it its room) */
static void mcu_decide(const Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN");
    g_mcu_on = 0;
    if (e && *e == '0') return;
    if (!g_mimo_cu || !g_cud.on || !cc_available() || !cc_attn_w_ready() || !cc_attn_wr_ready()) return;
    if (getenv("MIMO_TRACE")) return;
    const char *why = mcu_check(m);
    if (why) { fprintf(stderr, "[CUDA] mimo chain: %s; the per-matrix path\n", why); g_mcu_off = 1; return; }
    g_mcu_on = 1;
}
static void mcu_decline(const char *why) {
    if (!g_mcu_off) fprintf(stderr, "[CUDA] mimo chain: %s; the per-matrix path\n", why);
    g_mcu_off = 1;
    if (g_mcu) g_mcu->ok = 0;
}

/* d's device copy (cu_dense.h's, d->cu: the per-matrix path's calls reuse it), uploaded now if it
 * is not there; NULL when the device refuses it */
static ColiCudaTensor *mcu_tensor(DW *d) {
    if (d->cu) return (ColiCudaTensor *)d->cu;
    if (d->cu_no) return NULL;
    const int f = dw_cu_fmt(d);
    if (f < 0) return NULL;
    ColiCudaTensor *t = NULL;
    int up = 0;
    if (f == 0) up = coli_cuda_tensor_upload(&t, d->w, NULL, 0, d->I, d->O, g_cud.dev);
    else if (f == 1) up = coli_cuda_tensor_upload(&t, d->w, d->s, 1, d->I, d->O, g_cud.dev);
    else {
        const int b = gq_r16_base(f - 100);
        uint8_t *rows = NULL;
        if (b >= 0) {   /* the CPU's 16 interleaved rows go up as the file's */
            if (d->O % 16 || !(rows = (uint8_t *)malloc((size_t)gq_row_bytes(b, d->I) * (size_t)d->O))) return NULL;
            gq_r16_unpack(f - 100, rows, (const uint8_t *)d->w, d->O, d->I);
        }
        up = coli_cuda_tensor_upload(&t, rows ? (const void *)rows : d->w, NULL, b >= 0 ? 100 + b : f, d->I, d->O, g_cud.dev);
        free(rows);
    }
    if (!up || !t) { if (t) coli_cuda_tensor_free(t); return NULL; }
    d->cu = t;
    g_cud.used += cud_bytes(f, d->O, d->I, 0);
    g_cud.mats++;
    return t;
}

/* ---- the dense matrices on the card only -------------------------------------------- */
/* With the chain on, every matrix it runs goes up at start, before the expert tier sizes its
 * host pool from the free RAM, and its host copy is dropped (COLI_CUDA_DENSE_HOST=1 keeps
 * them), as the Vulkan chain's COLI_VK_DENSE_HOST does: the per-matrix path then multiplies on
 * the card's copy, and the CPU reads one back from the checkpoint only when it needs it after
 * all (dw_reload: a lost device). MiMo-V2.6 Flash Q2_K_S: 5.25 GiB of RAM for the host pool,
 * which held 42.2 GiB of experts with the copies and Vulkan's 45.0 without them. */
static int g_mcu_dho;   /* the matrices placed (the tier's dense bytes: none to come) */
static size_t mcu_host_bytes(const DW *d) {
    if (!d->w) return 0;
    switch (d->fmt) {
    case DW_F32: return (size_t)d->O * d->I * sizeof(float);
    case DW_I8:  return (size_t)d->O * d->I + (size_t)d->O * sizeof(float);
    case DW_GQ:  return (size_t)gq_row_bytes(d->gqt, d->I) * (size_t)d->O;
    default:     return 0;
    }
}
static void mcu_drop(DW *d, int *n, size_t *b) {
    if (!d->w || d->vk_gone || !d->vk_name || !mcu_tensor(d)) return;   /* not up, or no way to read it back: kept */
    *b += mcu_host_bytes(d);
    free(d->w); free(d->s);
    d->w = NULL; d->s = NULL; d->vk_gone = 1;
    (*n)++;
}
static void mcu_dho_start(Model *m) {
    const char *e = getenv("COLI_CUDA_DENSE_HOST");
    if (!g_mcu_on || (e && *e == '1')) return;
    g_dw_dho_S = &m->S; g_dw_dho_c = &m->c;
    int n = 0; size_t b = 0;
    for (int li = 0; li < m->c.n_layers; li++) {
        Layer *l = &m->L[li];
        mcu_drop(&l->qkv, &n, &b); mcu_drop(&l->o, &n, &b);
        if (!m->c.moe[li]) { mcu_drop(&l->gate, &n, &b); mcu_drop(&l->up, &n, &b); mcu_drop(&l->down, &n, &b); }
    }
    mcu_drop(&m->head, &n, &b);
    g_mcu_dho = 1;
    if (n) fprintf(stderr, "[CUDA] mimo: %d dense matrices on the card only, %.2f GiB of host RAM given back "
                           "(COLI_CUDA_DENSE_HOST=1 keeps the host copies)\n", n, b / 1073741824.0);
}

/* ---- setup -------------------------------------------------------------------------- */
static int mcu_setup(Model *m) {
    if (g_mcu) return g_mcu->ok;
    Cfg *c = &m->c; const int L = c->n_layers, H = c->hidden, LM = L + m->n_mtp;
    McuChain *ch = (McuChain *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_mcu = ch;
    const char *why = NULL;
    if (!cc_init(g_cud.dev) || !cc_ready()) why = "the chain's context did not come up";
    size_t **offs[] = {&ch->o_ln1, &ch->o_ln2, &ch->o_sink, &ch->o_kvd};
    for (size_t k = 0; !why && k < sizeof offs / sizeof *offs; k++) if (!(*offs[k] = (size_t *)calloc((size_t)LM, sizeof(size_t)))) why = "memory";
    ColiCudaTensor ***ts[] = {&ch->t_qkv, &ch->t_o, &ch->t_g, &ch->t_u, &ch->t_d};
    for (size_t k = 0; !why && k < sizeof ts / sizeof *ts; k++) if (!(*ts[k] = (ColiCudaTensor **)calloc((size_t)LM, sizeof(ColiCudaTensor *)))) why = "memory";
    if (!why && (!(ch->kc = (CcBuf **)calloc((size_t)LM, sizeof(CcBuf *))) || !(ch->vc = (CcBuf **)calloc((size_t)LM, sizeof(CcBuf *))) ||
                 !(ch->cap = (int *)calloc((size_t)LM, sizeof(int))) || !(ch->kv_valid = (int *)calloc((size_t)LM, sizeof(int)))))
        why = "memory";
    /* the matrices: every layer's and the head, on the device whole (cu_dense.h's copies) */
    for (int i = 0; !why && i < L; i++) {
        Layer *l = &m->L[i];
        if (!(ch->t_qkv[i] = mcu_tensor(&l->qkv)) || !(ch->t_o[i] = mcu_tensor(&l->o)) ||
            (!c->moe[i] && (!(ch->t_g[i] = mcu_tensor(&l->gate)) || !(ch->t_u[i] = mcu_tensor(&l->up)) || !(ch->t_d[i] = mcu_tensor(&l->down)))))
            why = "a dense matrix the device refused (COLI_CUDA_DENSE_GB sizes their room)";
    }
    if (!why && !(ch->t_head = mcu_tensor(&m->head))) why = "the head the device refused";
    /* the MTP layer's matrices, their host copies dropped (it drafts on the card alone); one the
     * device refuses and the turns decode without drafts */
    ch->M = why ? 0 : m->n_mtp;
    if (ch->M) {
        Layer *l = &m->L[L];
        DW *ds[6] = {&l->qkv, &l->o, &l->gate, &l->up, &l->down, &m->mt_eh};
        ColiCudaTensor **to[6] = {&ch->t_qkv[L], &ch->t_o[L], &ch->t_g[L], &ch->t_u[L], &ch->t_d[L], &ch->t_eh};
        for (int q = 0; q < 6 && ch->M; q++) {
            if (!(*to[q] = mcu_tensor(ds[q]))) {
                fprintf(stderr, "[CUDA] mimo chain: the device refused the MTP layer's matrices; decoding without drafts\n");
                ch->M = 0;
                break;
            }
            free(ds[q]->w); free(ds[q]->s); ds[q]->w = NULL; ds[q]->s = NULL;
        }
    }
    /* the norms and the sinks */
    size_t n = 0;
    for (int i = 0; !why && i < L + ch->M; i++) {
        ch->o_ln1[i] = n; n += H; ch->o_ln2[i] = n; n += H;
        if (m->L[i].sink) { ch->o_sink[i] = n; n += c->heads[c->swa[i]]; }
    }
    if (ch->M) { ch->o_men = n; n += H; ch->o_mhn = n; n += H; ch->o_mfn = n; n += H; }
    ch->o_final = n; n += H;
    float *arena = why ? NULL : (float *)calloc(n, sizeof(float));
    if (!why && !arena) why = "memory";
    for (int i = 0; !why && i < L + ch->M; i++) {
        Layer *l = &m->L[i];
        memcpy(arena + ch->o_ln1[i], l->ln1, H * sizeof(float));
        memcpy(arena + ch->o_ln2[i], l->ln2, H * sizeof(float));
        if (l->sink) memcpy(arena + ch->o_sink[i], l->sink, c->heads[c->swa[i]] * sizeof(float));
    }
    if (!why && ch->M) {
        memcpy(arena + ch->o_men, m->mt_enorm, H * sizeof(float));
        memcpy(arena + ch->o_mhn, m->mt_hnorm, H * sizeof(float));
        memcpy(arena + ch->o_mfn, m->mt_fnorm, H * sizeof(float));
    }
    if (!why) memcpy(arena + ch->o_final, m->norm, H * sizeof(float));
    if (!why && !(ch->prm = cc_buf(n * sizeof(float), CC_DEV))) why = "device memory for the parameters";
    if (!why && !(cc_begin() && cc_write(ch->prm, 0, arena, n * sizeof(float)) && cc_submit(1))) why = "the parameters' upload";
    free(arena);
    /* the mirrors: a full layer's mcu_kv_cap positions, a windowed one's ring */
    size_t kv = 0;
    for (int i = 0; !why && i < L; i++) {
        McuGeo g = mcu_geo(m, i);
        const int cap = mcu_kv_cap(m, i);
        const size_t b = (size_t)cap * g.kvh * g.hd * sizeof(float);
        if (!(ch->kc[i] = cc_buf(b, CC_DEV)) || !(ch->vc[i] = cc_buf(b, CC_DEV))) {
            why = "device memory for the KV mirrors";
            break;
        }
        ch->cap[i] = cap;
        if (!g.swa && (!ch->full_cap || cap < ch->full_cap)) ch->full_cap = cap;
        kv += 2 * b;
    }
    /* the MTP layer's ring and the row rings (a window and its slack: the longest fill a turn asks) */
    ch->mh_cap = c->window + MIMO_MTP_SLACK;
    if (!why && ch->M) {
        McuGeo g = mcu_geo(m, L);
        const size_t b = (size_t)g.rows * g.kvh * g.hd * sizeof(float), rb = (size_t)ch->mh_cap * H * sizeof(float);
        if (!(ch->kc[L] = cc_buf(b, CC_DEV)) || !(ch->vc[L] = cc_buf(b, CC_DEV)) || !(ch->my = cc_buf(rb, CC_DEV)) ||
            !(ch->mh = cc_buf(rb, CC_DEV)) || !(ch->me = cc_buf(rb, CC_UP)) || !(ch->mcat = cc_buf(2 * rb, CC_DEV)) ||
            !(ch->mx = cc_buf(rb, CC_DEV)) || !(ch->mhin = cc_buf(rb, CC_DEV))) {
            fprintf(stderr, "[CUDA] mimo chain: no device memory for the MTP layer's rings; decoding without drafts\n");
            ch->M = 0;
        }
        ch->cap[L] = g.rows;
    }
    if (why) { mcu_decline(why); return 0; }
    ch->ok = 1;
    int swa = 0;
    for (int i = 0; i < L; i++) swa += c->swa[i];
    fprintf(stderr, "[CUDA] mimo chain: %d layers on the card (%d sliding window), the head too, %.1f MiB of KV mirrors "
                    "(%d positions; COLI_CUDA_KV_ROWS sets them, past them the per-matrix path; COLI_CUDA_CHAIN=0: always)\n",
            L, swa, kv / 1048576.0, ch->full_cap);
    if (ch->M) fprintf(stderr, "[CUDA] mimo chain: the MTP layer drafts on the card\n");
    return 1;
}
static int mcu_res(CcBuf **b, size_t floats, int kind) { return cc_reserve(b, (floats ? floats : 1) * sizeof(float), kind); }
/* scratch for `rows` rows, `out` rows of logits */
static int mcu_scratch(McuChain *ch, Model *m, int rows, int out) {
    Cfg *c = &m->c; int H = c->hidden, L = c->n_layers;
    size_t r = (size_t)rows, rw = 0, kd = 0, vdd = 0, oc = 0, cx = 0, whd = 0, kvd = 0;
    int dense = 0, win = 0;
    for (int i = 0; i < L + ch->M; i++) {
        McuGeo g = mcu_geo(m, i);
        if ((size_t)g.rw > rw) rw = g.rw;
        if ((size_t)g.kd > kd) kd = g.kd;
        if ((size_t)g.vdd > vdd) vdd = g.vdd;
        if ((size_t)g.nh * g.hd > oc) oc = (size_t)g.nh * g.hd;
        if ((size_t)g.nh * g.vd > cx) cx = (size_t)g.nh * g.vd;
        if (g.swa) {
            if ((size_t)g.kvh * g.hd > whd) whd = (size_t)g.kvh * g.hd;
            if (g.rows - 1 > win) win = g.rows - 1;
        }
        int cp = g.swa && g.rows < rows ? g.rows : rows;
        ch->o_kvd[i] = kvd; if (i < L) kvd += (size_t)cp * (g.kd + g.vdd);
        dense |= !c->moe[i];
    }
    ch->rd_off[0] = 0; ch->rd_off[1] = rows * 2 * (c->rope_dim[0] / 2);
    size_t cs = r * 2 * (size_t)(c->rope_dim[0] / 2 + c->rope_dim[1] / 2);
    int ok = mcu_res(&ch->x, r * H, CC_DEV) && mcu_res(&ch->nrm, r * H, CC_DEV) && mcu_res(&ch->tmp, r * H, CC_DEV) &&
             mcu_res(&ch->qkv, r * rw, CC_DEV) && mcu_res(&ch->kn, r * kd, CC_DEV) && mcu_res(&ch->vn, r * vdd, CC_DEV) &&
             mcu_res(&ch->octx, r * oc, CC_DEV) && mcu_res(&ch->ctx, r * cx, CC_DEV) && mcu_res(&ch->fin, (size_t)out * H, CC_DEV) &&
             mcu_res(&ch->h2d, r * H, CC_DOWN) && mcu_res(&ch->kvd, kvd, CC_DOWN) &&
             mcu_res(&ch->outd, (size_t)out * c->vocab, CC_DOWN) && mcu_res(&ch->routed, r * H, CC_UP) && mcu_res(&ch->cs, cs, CC_UP);
    ch->wcap = win + rows;
    if (ok && whd) ok = mcu_res(&ch->wk, (size_t)ch->wcap * whd, CC_DEV) && mcu_res(&ch->wv, (size_t)ch->wcap * whd, CC_DEV);
    if (ok && dense) ok = mcu_res(&ch->g, r * c->dense_inter, CC_DEV) && mcu_res(&ch->u, r * c->dense_inter, CC_DEV);
    if (!ok) return 0;
    if (ch->rows < rows) {
        float *ho = (float *)realloc(ch->host_out, r * H * sizeof(float));
        if (!ho) return 0;
        ch->host_out = ho;
    }
    ch->rows = rows;   /* o_kvd, rd_off and wcap are laid out for exactly this many */
    if (rows > ch->held) ch->held = rows;
    return 1;
}
static float *mcu_stage(McuChain *ch, size_t floats) {
    if (floats <= ch->stage_n) return ch->stage;
    float *s = (float *)realloc(ch->stage, floats * sizeof(float));
    if (!s) return NULL;
    ch->stage = s; ch->stage_n = floats;
    return s;
}

/* ---- the KV caches between the host and the device ---------------------------------- */
/* A CPU step from pos_base writes the host's rows from there on. */
static void mcu_cpu_step(Model *m, int pos_base) {
    McuChain *ch = g_mcu;
    if (!ch || !ch->ok) return;
    for (int i = 0; i < m->c.n_layers; i++) if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
    ch->mh_lo = ch->mh_hi = 0;   /* the trunk rows MTP drafts from are the CPU's now: none on the card */
}
/* The host's rings were replaced (a photo restored): the device's no longer match. */
static void mcu_rings_rewritten(Model *m) {
    McuChain *ch = g_mcu;
    if (!ch || !ch->ok) return;
    for (int i = 0; i < m->c.n_layers; i++) if (m->c.swa[i]) ch->kv_valid[i] = 0;
}
/* the host's rows [t0, t1) of one layer's cache (position-major, w floats a head) into the
 * device's head-major mirror of cap rows, hd floats a head row: a head at a time, through
 * the host's stage */
static int mcu_up_rows(McuChain *ch, CcBuf *dst, const float *src, int cap, int kvh, int hd, int w, int t0, int t1) {
    const int n = t1 - t0;
    if (n < 1) return 1;
    float *s = mcu_stage(ch, (size_t)n * hd);
    if (!s) return 0;
    for (int h = 0; h < kvh; h++) {
        for (int t = 0; t < n; t++) memcpy(s + (size_t)t * hd, src + ((size_t)(t0 + t) * kvh + h) * w, (size_t)w * sizeof(float));
        if (!cc_write(dst, ((size_t)h * cap + t0) * hd, s, (size_t)n * hd * sizeof(float))) return 0;   /* the offset in floats */
    }
    return 1;
}
/* Record the uploads that make the device's mirrors the host's, as the step of n rows at
 * pos_base reads them. */
static int mcu_push_state(McuChain *ch, Model *m, int pos_base) {
    Cfg *c = &m->c; int ok = 1;
    for (int i = 0; i < c->n_layers && ok; i++) {
        McuGeo g = mcu_geo(m, i);
        Layer *l = &m->L[i];
        if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
        if (g.swa) {
            /* the positions the window still sees must be in the host's ring, as the CPU's attention() demands */
            int lo = pos_base - (c->window - 1) > 0 ? pos_base - (c->window - 1) : 0;
            for (int p = lo; p < pos_base; p++)
                if (l->ring_pos[p % g.rows] != p) { fprintf(stderr, "[mimo] window ring lost position %d\n", p); exit(1); }
            if (ch->kv_valid[i] < pos_base)   /* the ring whole: it is small */
                ok = mcu_up_rows(ch, ch->kc[i], l->K, g.rows, g.kvh, g.hd, g.hd, 0, g.rows) &&
                     mcu_up_rows(ch, ch->vc[i], l->V, g.rows, g.kvh, g.hd, g.vd, 0, g.rows);
        } else if (ch->kv_valid[i] < pos_base) {
            ok = mcu_up_rows(ch, ch->kc[i], l->K, ch->cap[i], g.kvh, g.hd, g.hd, ch->kv_valid[i], pos_base) &&
                 mcu_up_rows(ch, ch->vc[i], l->V, ch->cap[i], g.kvh, g.hd, g.vd, ch->kv_valid[i], pos_base);
        }
        ch->kv_valid[i] = pos_base;
    }
    return ok;
}

/* ---- one layer's pieces ------------------------------------------------------------- */
static int mcu_norm(CcBuf *x, size_t xo, CcBuf *w, size_t wo, CcBuf *y, size_t yo, int rows, int D, float eps) {
    CcNorm p = {rows, D, 1, (int)xo, D, D, (int)yo, D, D, (int)wo, 0, 0, eps, 1.f};
    return cc_norm(x, w, y, &p);
}
static int mcu_add(CcBuf *x, CcBuf *b, int n) {
    CcEw p = {CC_EW_ADD, n, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(x, x, b, NULL, NULL, &p);
}
/* regions of `per` floats: for s < n and h < kvh, src row s's head h (src_row, src_head floats
 * apart) into dst's head-major rows (h * cap + base + s) * hd */
static int mcu_rows_in(CcBuf *dst, CcBuf *src, int n, int kvh, int cap, int hd, int base, size_t src_row, size_t src_head, size_t per) {
    CcRegion *rg = (CcRegion *)malloc(sizeof *rg * (size_t)n * kvh);
    if (!rg) return 0;
    for (int h = 0; h < kvh; h++)
        for (int s = 0; s < n; s++)
            rg[(size_t)h * n + s] = (CcRegion){((size_t)h * cap + base + s) * hd, (size_t)s * src_row + (size_t)h * src_head, per};
    const int ok = cc_copy_regions(dst, src, rg, n * kvh);
    free(rg);
    return ok;
}
/* the device rows of positions [t0, t1) between a head-major ring (R rows a head) and a linear
 * head-major scratch of wcap rows a head whose row 0 is position base; to_ring 1: linear -> ring */
static int mcu_ring_copy(CcBuf *ring, CcBuf *lin, int R, int wcap, int kvh, int hd, int base, int t0, int t1, int to_ring) {
    int ok = 1;
    while (ok && t0 < t1) {
        int slot = t0 % R, run = R - slot < t1 - t0 ? R - slot : t1 - t0;
        for (int h = 0; h < kvh && ok; h++) {
            size_t ro = ((size_t)h * R + slot) * hd, lo = ((size_t)h * wcap + (t0 - base)) * hd, nf = (size_t)run * hd;
            ok = to_ring ? cc_copy(ring, ro, lin, lo, nf) : cc_copy(lin, lo, ring, ro, nf);
        }
        t0 += run;
    }
    return ok;
}
/* Attention of layer i for n rows at pb, o_proj into tmp; the new rows into the device's
 * mirror and into kvd for the host. */
static int mcu_attention(McuChain *ch, Model *m, int i, int n, int pb) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    McuGeo g = mcu_geo(m, i);
    int ok = cc_matmul(ch->t_qkv[i], ch->nrm, 0, ch->qkv, 0, n);
    if (ok && g.half) {   /* q's heads and k's heads are contiguous in a qkv row: one rotation */
        CcRope p = {n * (g.nh + g.kvh), g.nh + g.kvh, 0, g.rw, g.hd, g.half, ch->rd_off[g.k], 2 * g.half};
        ok = cc_rope(ch->qkv, ch->cs, &p);
    }
    CcRegion *rg = ok ? (CcRegion *)malloc(sizeof *rg * (size_t)n) : NULL;
    if (!rg) return 0;
    for (int s = 0; s < n; s++) rg[s] = (CcRegion){(size_t)s * g.kd, (size_t)s * g.rw + g.qd, (size_t)g.kd};
    ok = cc_copy_regions(ch->kn, ch->qkv, rg, n);
    for (int s = 0; s < n; s++) rg[s] = (CcRegion){(size_t)s * g.vdd, (size_t)s * g.rw + g.qd + g.kd, (size_t)g.vdd};
    ok = ok && cc_copy_regions(ch->vn, ch->qkv, rg, n);
    free(rg);
    if (ok && c->v_scale != 1.0f) {   /* v *= attention_value_scale, as the CPU does before caching */
        CcEw p = {CC_EW_SCALE, n * g.vdd, 1, 1, 0, 1, 0, 0, 0, 0, 0, c->v_scale};
        ok = cc_ew(ch->vn, ch->vn, NULL, NULL, NULL, &p);
    }
    if (!ok) return 0;
    CcAttnW a;
    memset(&a, 0, sizeof a);
    a.a = (CcAttn){n, g.nh, g.kvh, g.hd, pb, ch->cap[i], 0, g.rw, g.hd, 0, 0, 0, 0, 0, g.nh * g.hd, 0, 0,
                   1.0f / sqrtf((float)g.hd), 0, 0};
    a.sink = l->sink != NULL; a.sink_off = (int)ch->o_sink[i];
    if (!g.swa) {                      /* full attention: the rows in at pb, then every position */
        ok = mcu_rows_in(ch->kc[i], ch->kn, n, g.kvh, ch->cap[i], g.hd, pb, g.kd, g.hd, g.hd) &&
             mcu_rows_in(ch->vc[i], ch->vn, n, g.kvh, ch->cap[i], g.hd, pb, g.vdd, g.vd, g.vd) &&
             cc_attn_w(ch->qkv, ch->kc[i], ch->vc[i], ch->octx, NULL, a.sink ? ch->prm : NULL, &a);
    } else if (n == 1) {               /* one row: its window is the ring, read in place (a ring shorter than the
                                        * window holds every position: a context below it) */
        a.win = c->window < g.rows ? c->window : g.rows;
        ok = mcu_rows_in(ch->kc[i], ch->kn, 1, g.kvh, g.rows, g.hd, pb % g.rows, g.kd, g.hd, g.hd) &&
             mcu_rows_in(ch->vc[i], ch->vn, 1, g.kvh, g.rows, g.hd, pb % g.rows, g.vdd, g.vd, g.vd) &&
             cc_attn_wr(ch->qkv, ch->kc[i], ch->vc[i], ch->octx, NULL, a.sink ? ch->prm : NULL, &a, g.rows);
    } else {                           /* a block: the window's earlier rows and the block's own, linear */
        int lo = pb - (c->window - 1) > 0 ? pb - (c->window - 1) : 0, nb = pb - lo;
        ok = mcu_ring_copy(ch->kc[i], ch->wk, g.rows, ch->wcap, g.kvh, g.hd, lo, lo, pb, 0) &&
             mcu_ring_copy(ch->vc[i], ch->wv, g.rows, ch->wcap, g.kvh, g.hd, lo, lo, pb, 0) &&
             mcu_rows_in(ch->wk, ch->kn, n, g.kvh, ch->wcap, g.hd, nb, g.kd, g.hd, g.hd) &&
             mcu_rows_in(ch->wv, ch->vn, n, g.kvh, ch->wcap, g.hd, nb, g.vdd, g.vd, g.vd);
        a.a.pos_base = nb; a.a.cap = ch->wcap; a.win = c->window;
        ok = ok && cc_attn_w(ch->qkv, ch->wk, ch->wv, ch->octx, NULL, a.sink ? ch->prm : NULL, &a);
        /* the ring keeps the block's last `rows` positions */
        int from = n > g.rows ? n - g.rows : 0;
        ok = ok && mcu_ring_copy(ch->kc[i], ch->wk, g.rows, ch->wcap, g.kvh, g.hd, lo, pb + from, pb + n, 1) &&
             mcu_ring_copy(ch->vc[i], ch->wv, g.rows, ch->wcap, g.kvh, g.hd, lo, pb + from, pb + n, 1);
    }
    /* each head's first vd outputs: the context o_proj reads */
    rg = ok ? (CcRegion *)malloc(sizeof *rg * (size_t)n * g.nh) : NULL;
    if (!rg) return 0;
    for (int s = 0; s < n; s++)
        for (int h = 0; h < g.nh; h++)
            rg[(size_t)s * g.nh + h] = (CcRegion){((size_t)s * g.nh + h) * g.vd, ((size_t)s * g.nh + h) * g.hd, (size_t)g.vd};
    ok = cc_copy_regions(ch->ctx, ch->octx, rg, n * g.nh);
    free(rg);
    /* for the host: every row of a full layer, the ring's share of a windowed one */
    int from = g.swa && n > g.rows ? n - g.rows : 0, cp = g.swa && g.rows < ch->rows ? g.rows : ch->rows;
    ok = ok && cc_copy(ch->kvd, ch->o_kvd[i], ch->kn, (size_t)from * g.kd, (size_t)(n - from) * g.kd) &&
         cc_copy(ch->kvd, ch->o_kvd[i] + (size_t)cp * g.kd, ch->vn, (size_t)from * g.vdd, (size_t)(n - from) * g.vdd);
    return ok && cc_matmul(ch->t_o[i], ch->ctx, 0, ch->tmp, 0, n);
}
/* layer 0's dense MLP: tmp = down(silu(gate(nrm)) * up(nrm)) */
static int mcu_dense_mlp(McuChain *ch, Model *m, int i, int n) {
    int F = m->L[i].gate.O;
    CcEw p = {CC_EW_SWIGLU, n * F, F, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(ch->t_g[i], ch->nrm, 0, ch->g, 0, n) && cc_matmul(ch->t_u[i], ch->nrm, 0, ch->u, 0, n) &&
           cc_ew(ch->g, ch->g, ch->u, NULL, NULL, &p) && cc_matmul(ch->t_d[i], ch->g, 0, ch->tmp, 0, n);
}
/* The rows the step at pb wrote, into the host's caches (the CPU's own placement). */
static void mcu_commit(McuChain *ch, Model *m, int n, int pb) {
    const float *kv = (const float *)cc_ptr(ch->kvd);
    for (int i = 0; i < m->c.n_layers; i++) {
        McuGeo g = mcu_geo(m, i);
        Layer *l = &m->L[i];
        int from = g.swa && n > g.rows ? n - g.rows : 0, cp = g.swa && g.rows < ch->rows ? g.rows : ch->rows;
        const float *K = kv + ch->o_kvd[i], *V = K + (size_t)cp * g.kd;
        for (int t = from; t < n; t++) {
            int p = pb + t, slot = g.swa ? p % g.rows : p;
            memcpy(l->K + (size_t)slot * g.kd, K + (size_t)(t - from) * g.kd, (size_t)g.kd * sizeof(float));
            memcpy(l->V + (size_t)slot * g.vdd, V + (size_t)(t - from) * g.vdd, (size_t)g.vdd * sizeof(float));
            if (g.swa) l->ring_pos[slot] = p;
        }
        ch->kv_valid[i] = pb + n;
    }
}
/* MTP's row rings (R rows of H floats, position p in row p % R): the linear rows [0, n) of lin
 * for positions [p0, p0 + n) into the ring (the last R of them), or the ring's rows of those
 * positions into lin */
static int mcu_rows_ring(CcBuf *ring, CcBuf *lin, int R, int H, int p0, int n, int to_ring) {
    int s = to_ring && n > R ? n - R : 0, ok = 1;
    while (ok && s < n) {
        const int slot = (p0 + s) % R, run = R - slot < n - s ? R - slot : n - s;
        ok = to_ring ? cc_copy(ring, (size_t)slot * H, lin, (size_t)s * H, (size_t)run * H)
                     : cc_copy(lin, (size_t)s * H, ring, (size_t)slot * H, (size_t)run * H);
        s += run;
    }
    return ok;
}
/* the trunk rows of positions [pb, pb + n) are in mh now: [mh_lo, mh_hi) after them */
static void mcu_mh_note(McuChain *ch, int pb, int n) {
    if (pb >= ch->mh_lo && pb <= ch->mh_hi && ch->mh_hi > ch->mh_lo) ch->mh_hi = pb + n;
    else { ch->mh_lo = pb; ch->mh_hi = pb + n; }
    if (ch->mh_lo < ch->mh_hi - ch->mh_cap) ch->mh_lo = ch->mh_hi - ch->mh_cap;
}

/* Every layer for one chunk of n rows at pb from the residual rows in hr: their K/V rows into
 * the host's caches and the last ro rows' logits into lc. 0: a frame failed. */
static int mcu_chunk(McuChain *ch, Model *m, float *hr, int n, int pb, int ro, float *lc) {
    Cfg *c = &m->c; int H = c->hidden, L = c->n_layers, V = c->vocab;
    if (!cc_begin() || !cc_write(ch->x, 0, hr, (size_t)n * H * sizeof(float)) || !mcu_push_state(ch, m, pb)) return 0;
    float *cs = (float *)cc_ptr(ch->cs);   /* the CPU's angles, cosines and sines (rope()) */
    for (int k = 0; k < 2; k++) {
        int rd = c->rope_dim[k], half = rd / 2;
        for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
            float inv = 1.0f / powf(c->theta[k], (float)(2 * j) / (float)rd);
            float ang = inv * (float)(pb + s);
            cs[ch->rd_off[k] + (s * half + j) * 2] = cosf(ang);
            cs[ch->rd_off[k] + (s * half + j) * 2 + 1] = sinf(ang);
        }
    }
    int ok = 1, pending = 0;
    for (int i = 0; i < L && ok; i++) {
        if (pending) ok = mcu_add(ch->x, ch->routed, n * H);   /* the routed experts join, as h += out */
        pending = 0;
        ok = ok && mcu_norm(ch->x, 0, ch->prm, ch->o_ln1[i], ch->nrm, 0, n, H, c->eps) &&
             mcu_attention(ch, m, i, n, pb) && mcu_add(ch->x, ch->tmp, n * H) &&
             mcu_norm(ch->x, 0, ch->prm, ch->o_ln2[i], ch->nrm, 0, n, H, c->eps);
        if (ok && !c->moe[i]) ok = mcu_dense_mlp(ch, m, i, n) && mcu_add(ch->x, ch->tmp, n * H);
        else if (ok) {
            double t0 = now_s();
            ok = cc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)n * H) && cc_submit(0) && cc_finish();
            ch->frames++; ch->wait_ms += (now_s() - t0) * 1e3;
            if (!ok) break;
            double t1 = now_s();
            moe(m, i, (const float *)cc_ptr(ch->h2d), n, ch->host_out);
            memcpy(cc_ptr(ch->routed), ch->host_out, (size_t)n * H * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = cc_begin();
            pending = 1;
        }
    }
    if (ok && pending) ok = mcu_add(ch->x, ch->routed, n * H);
    if (ok && ch->M) ok = mcu_norm(ch->x, 0, ch->prm, ch->o_final, ch->nrm, 0, n, H, c->eps) &&   /* the rows MTP drafts */
                          mcu_rows_ring(ch->mh, ch->nrm, ch->mh_cap, H, pb, n, 1);                    /* from: after the final norm */
    if (ok && ro) ok = mcu_norm(ch->x, (size_t)(n - ro) * H, ch->prm, ch->o_final, ch->fin, 0, ro, H, c->eps) &&
                       cc_matmul(ch->t_head, ch->fin, 0, ch->outd, 0, ro);
    double t0 = now_s();
    ok = ok && cc_submit(1);
    ch->frames++; ch->wait_ms += (now_s() - t0) * 1e3;
    if (!ok || cc_lost()) return 0;
    mcu_commit(ch, m, n, pb);
    if (ch->M) mcu_mh_note(ch, pb, n);
    if (ro) memcpy(lc, cc_ptr(ch->outd), (size_t)ro * V * sizeof(float));
    return 1;
}
/* Every layer for the S rows h at pos_base, the logits as forward() wants them (NULL: none;
 * all_rows: [S][V], else the last row's). Returns the rows it computed: S, or fewer when the
 * device was lost or the chain declined (the host's caches hold every position before
 * pos_base + that many, and the CPU runs the rest). */
static int mcu_forward(Model *m, float *h, int S, int pos_base, float *logits, int all_rows) {
    if (!g_mcu_on || g_mcu_off) return 0;
    if (!mcu_setup(m)) return 0;
    McuChain *ch = g_mcu;
    if (ch->failed) return 0;
    Cfg *c = &m->c; int H = c->hidden, V = c->vocab;
    if (ch->full_cap && pos_base + S > ch->full_cap) {   /* past the mirrors: the rows within them here, the rest the per-matrix path's */
        if (!ch->said_cap) {
            ch->said_cap = 1;
            fprintf(stderr, "[CUDA] mimo chain: position %d is past the %d the KV mirrors hold (COLI_CUDA_KV_ROWS); the per-matrix "
                            "path from there\n", pos_base + S, ch->full_cap);
        }
        S = ch->full_cap - pos_base;
        if (S < 1) return 0;
        if (logits && !all_rows) logits = NULL;   /* the last row is not here: the CPU's */
    }
    int CH = mcu_rows_env(), rows = S < CH ? S : CH;
    int out = logits && all_rows ? rows : 1;
    /* the first prompt reserves the whole chunk while the room is there (as mimo_chain.h) */
    if (!ch->held && S > 2 && CH > rows) mcu_scratch(ch, m, CH, logits && all_rows ? CH : 1);
    int sc = mcu_scratch(ch, m, rows, out);
    if (!sc && ch->held > 0 && ch->held < rows) { rows = ch->held; out = logits && all_rows ? rows : 1; sc = mcu_scratch(ch, m, rows, out); }
    if (!sc) { fprintf(stderr, "[CUDA] mimo chain: device memory for %d rows refused; per-matrix path\n", rows); ch->failed = 1; return 0; }
    int done = 0;
    for (int c0 = 0; c0 < S; c0 += rows) {
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0, last = c0 + n == S;
        int ro = !logits ? 0 : all_rows ? n : last ? 1 : 0;
        float *lc = !logits ? NULL : all_rows ? logits + (size_t)c0 * V : logits;
        if (!mcu_chunk(ch, m, h + (size_t)c0 * H, n, pb, ro, lc)) {
            fprintf(stderr, "[CUDA] mimo chain: the device was lost at position %d; the CPU runs from there\n", pb);
            ch->failed = 1;
            break;
        }
        done += n;
    }
    ch->forwards++; ch->rows_run += (unsigned long long)done;
    return done;
}
/* ---- MTP drafts ---------------------------------------------------------------------- */
/* MTP layer i's attention for n entries at positions [pb, pb + n): its ring's entries [lo, pb)
 * with lo the window's start or the layer's first valid entry (from), whichever is later, and the
 * block's own, linear (the trunk's block path), o_proj into tmp. Nothing goes to the host. */
static int mcu_mtp_attn(McuChain *ch, Model *m, int i, int n, int pb, int from) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    McuGeo g = mcu_geo(m, i);
    int ok = cc_matmul(ch->t_qkv[i], ch->nrm, 0, ch->qkv, 0, n);
    if (ok && g.half) {
        CcRope p = {n * (g.nh + g.kvh), g.nh + g.kvh, 0, g.rw, g.hd, g.half, ch->rd_off[g.k], 2 * g.half};
        ok = cc_rope(ch->qkv, ch->cs, &p);
    }
    CcRegion *rg = ok ? (CcRegion *)malloc(sizeof *rg * (size_t)n * g.nh) : NULL;
    if (!rg) return 0;
    for (int s = 0; s < n; s++) rg[s] = (CcRegion){(size_t)s * g.kd, (size_t)s * g.rw + g.qd, (size_t)g.kd};
    ok = cc_copy_regions(ch->kn, ch->qkv, rg, n);
    for (int s = 0; s < n; s++) rg[s] = (CcRegion){(size_t)s * g.vdd, (size_t)s * g.rw + g.qd + g.kd, (size_t)g.vdd};
    ok = ok && cc_copy_regions(ch->vn, ch->qkv, rg, n);
    if (ok && c->v_scale != 1.0f) {
        CcEw p = {CC_EW_SCALE, n * g.vdd, 1, 1, 0, 1, 0, 0, 0, 0, 0, c->v_scale};
        ok = cc_ew(ch->vn, ch->vn, NULL, NULL, NULL, &p);
    }
    int lo = pb - (c->window - 1);
    if (lo < from) lo = from;
    if (lo < 0) lo = 0;
    if (lo > pb) lo = pb;
    const int nb = pb - lo;
    CcAttnW a;
    memset(&a, 0, sizeof a);
    a.a = (CcAttn){n, g.nh, g.kvh, g.hd, nb, ch->wcap, 0, g.rw, g.hd, 0, 0, 0, 0, 0, g.nh * g.hd, 0, 0,
                   1.0f / sqrtf((float)g.hd), 0, 0};
    a.sink = l->sink != NULL; a.sink_off = (int)ch->o_sink[i]; a.win = c->window;
    ok = ok && mcu_ring_copy(ch->kc[i], ch->wk, g.rows, ch->wcap, g.kvh, g.hd, lo, lo, pb, 0) &&
         mcu_ring_copy(ch->vc[i], ch->wv, g.rows, ch->wcap, g.kvh, g.hd, lo, lo, pb, 0) &&
         mcu_rows_in(ch->wk, ch->kn, n, g.kvh, ch->wcap, g.hd, nb, g.kd, g.hd, g.hd) &&
         mcu_rows_in(ch->wv, ch->vn, n, g.kvh, ch->wcap, g.hd, nb, g.vdd, g.vd, g.vd) &&
         cc_attn_w(ch->qkv, ch->wk, ch->wv, ch->octx, NULL, a.sink ? ch->prm : NULL, &a);
    const int keep = n > g.rows ? n - g.rows : 0;
    ok = ok && mcu_ring_copy(ch->kc[i], ch->wk, g.rows, ch->wcap, g.kvh, g.hd, lo, pb + keep, pb + n, 1) &&
         mcu_ring_copy(ch->vc[i], ch->wv, g.rows, ch->wcap, g.kvh, g.hd, lo, pb + keep, pb + n, 1);
    for (int s = 0; s < n; s++)
        for (int h = 0; h < g.nh; h++)
            rg[(size_t)s * g.nh + h] = (CcRegion){((size_t)s * g.nh + h) * g.vd, ((size_t)s * g.nh + h) * g.hd, (size_t)g.vd};
    ok = ok && cc_copy_regions(ch->ctx, ch->octx, rg, n * g.nh);
    free(rg);
    return ok && cc_matmul(ch->t_o[i], ch->ctx, 0, ch->tmp, 0, n);
}
/* The MTP layer over n entries at positions [x0, x0 + n): entry x reads the hidden row of x - 1 from
 * src's ring (the trunk's rows after its final norm, mh, or the layer's own outputs after its
 * final_layernorm, my[0], when it drafts on from its last draft) and the embedding of toks[x - x0],
 * eh_proj over [enorm(e) | hnorm(h)] (the other order: no draft kept, measured), RoPE at x (its
 * attention reads its own entries only: an offset changes nothing, measured); the outputs after its
 * final_layernorm into my[0], the last entry's logits into outd. */
static int mcu_mtp_frame(McuChain *ch, Model *m, int n, int x0, const int *toks, CcBuf *src) {
    Cfg *c = &m->c; const int H = c->hidden, i = c->n_layers, R = ch->mh_cap;
    double t0 = now_s();
    if (n < 1 || n > R || !mcu_scratch(ch, m, n, 1)) return 0;
    embed_rows(m, toks, n, (float *)cc_ptr(ch->me));
    float *cs = (float *)cc_ptr(ch->cs);
    const int rd = c->rope_dim[1], half = rd / 2;
    for (int s = 0; s < n; s++)
        for (int q = 0; q < half; q++) {
            float inv = 1.0f / powf(c->theta[1], (float)(2 * q) / (float)rd), ang = inv * (float)(x0 + s);
            cs[ch->rd_off[1] + (s * half + q) * 2] = cosf(ang);
            cs[ch->rd_off[1] + (s * half + q) * 2 + 1] = sinf(ang);
        }
    CcNorm pe = {n, H, 1, 0, H, H, 0, 2 * H, 2 * H, (int)ch->o_men, 0, 0, c->eps, 1.f};
    CcNorm ph = {n, H, 1, 0, H, H, H, 2 * H, 2 * H, (int)ch->o_mhn, 0, 0, c->eps, 1.f};
    int ok = cc_begin() && mcu_rows_ring(src, ch->mhin, R, H, x0 - 1, n, 0) &&
             cc_norm(ch->me, ch->prm, ch->mcat, &pe) && cc_norm(ch->mhin, ch->prm, ch->mcat, &ph) &&
             cc_matmul(ch->t_eh, ch->mcat, 0, ch->mx, 0, n) &&
             mcu_norm(ch->mx, 0, ch->prm, ch->o_ln1[i], ch->nrm, 0, n, H, c->eps) &&
             mcu_mtp_attn(ch, m, i, n, x0, ch->from) && mcu_add(ch->mx, ch->tmp, n * H) &&
             mcu_norm(ch->mx, 0, ch->prm, ch->o_ln2[i], ch->nrm, 0, n, H, c->eps) &&
             mcu_dense_mlp(ch, m, i, n) && mcu_add(ch->mx, ch->tmp, n * H) &&
             mcu_norm(ch->mx, 0, ch->prm, ch->o_mfn, ch->nrm, 0, n, H, c->eps) &&
             mcu_rows_ring(ch->my, ch->nrm, R, H, x0, n, 1) &&
             cc_matmul(ch->t_head, ch->nrm, (size_t)(n - 1) * H, ch->outd, 0, 1) && cc_submit(1) && !cc_lost();
    ch->mt_frames++; ch->mt_ms += (now_s() - t0) * 1e3;
    return ok;
}

static void mcu_report(const char *what) {
    McuChain *ch = g_mcu;
    if (!ch || !ch->forwards) return;
    fprintf(stderr, "[CUDA] mimo chain %s: %llu forwards (%llu rows), %llu frames, %.1f ms waiting for the device, %.1f ms of routed experts on the host\n",
            what, ch->forwards, ch->rows_run, ch->frames, ch->wait_ms, ch->host_ms);
}
#endif
