/* deepseek_v4_cuchain.h -- DeepSeek V4's layers on the CUDA chain (cuda_chain.h), included by
 * deepseek_v4.c in a COLI_CUDA build, after deepseek_v4_chain.h (the Vulkan chain this follows op
 * for op, the same roundings where the CPU makes them: cuda_dsv4c.cuh's cc_ds_round and
 * cc_ds_swiglu are chain_dsv4.comp's modes 7 and 8).
 *
 * On the CUDA tier a GGUF's dense matrices go to the card a call at a time (v4_cu_ggml, cu_dense.h)
 * and the CPU runs everything between them: the hyper-connections, the compressors, the indexer,
 * the sparse attention, a host round trip a matrix. DeepSeek V4 Flash UD-IQ1_S on an RTX PRO 4000
 * spent 49 of a decode step's 170 ms there (DSV4_DECODE_PROF). Here every layer of a forward runs
 * on the card from the same device copies (cud_tensor finds them as cud_mm does), a frame a layer:
 *   frame A1: the FFN branch of the layer before written back (mHC post); the attention site's
 *     split, collapse and norm; the attention (wq_a, q_norm, the compressor and its pooled rows,
 *     the indexer's keys, queries, scores and top-k on a ratio-4 layer, wq_b, the per-head RMS,
 *     wkv, kv_norm, RoPE, the new rows into the window ring, the sparse attention with the sink,
 *     the inverse RoPE, wo_a by groups, wo_b); mHC post; the FFN site's split, collapse and norm,
 *     its rows down to the host. The host waits for it;
 *   host: the routed experts (coli_v4_moe_routed: the router, the CUDA tier's batch and the CPU's
 *     share);
 *   frame A2 (not waited for): the shared expert.
 * The final streams come back to the host, which runs final_hidden and the head as before.
 *
 * State: the host's stays canonical, as deepseek_v4_chain.h describes it: the window ring, the
 * compressed rows, the compressors' rings, the indexer's keys and ring go back once the forward's
 * last frame is through, and every host write lowers the device's watermarks (v4u_cpu_step,
 * v4u_restored, v4u_reset). A frame that fails turns the chain off; the forward runs on the CPU
 * from its input, which the chain leaves untouched until every chunk is through.
 *
 * The chain takes a GGUF whose dense matrices all reach the card (cu_dense.h's budget), every
 * layer or none; it declines a forward past the attention's 3072 entries (the window plus a
 * layer's compressed rows), past the compressed rows the card holds (they grow with the
 * conversation, as the host's do), and DSpark's verify (prompt rows only: COLI_CUDA_V4_CHAIN=0
 * turns it off). COLI_CUDA_V4_ROWS: a prompt chunk's rows (256). */
#ifndef DEEPSEEK_V4_CUCHAIN_H
#define DEEPSEEK_V4_CUCHAIN_H
#include "coli_kv_plan.h"
#include "cuda_chain.h"

typedef struct {
    int ratio, idx, kind;                       /* compress ratio (0 none), an indexer, its list kind */
    int crows, cproj;                           /* the compressor's ring: rows and floats a row */
    size_t o_an, o_fn, o_qn, o_kn, o_sink, o_hca, o_hcf, o_cn, o_ape, o_icn, o_iape;
    ColiCudaTensor *fna, *fnf, *wq_a, *wq_b, *wkv, *wo_b, *sh1, *sh2, *sh3, **wo_a;
    ColiCudaTensor *cwkv, *cwg, *iwkv, *iwg, *iwq, *iwp;
    CcBuf *win, *ckv, *ring, *ikey, *iring;
    int ccap, kv_valid, ring_ok, icap, ik_valid, iring_ok;
    size_t pw, pc, pr, pk, pir;                 /* this forward's places in the pull buffer */
    int ns, q1;                                 /* the ring rows it pulls */
} V4uLayer;

typedef struct {
    int ok, told;
    ColiV4Engine *engine;
    int L, D, H, HD, nm, hr, nh, hd, rd, QL, og, ol, gw, W, Wd, IH, ID, I, rmax, rows, nkind;
    int kratio[COLI_V4_MAX_LAYERS + 1];
    V4uLayer *ly;
    CcBuf *prm;
    ColiDeepSeekV4WindowAttentionState **attn;  /* the states the mirrors describe */
    int E, win_valid;
    int *slot_pos;                              /* the position each device ring row holds (-1 none) */
    size_t wcap;
    CcBuf *xs, *xn, *mix, *hpa, *hpf, *col, *nrm, *nq, *qa, *qr, *qrq, *q, *kv, *heads, *grp, *br;
    CcBuf *craw, *cscr, *icraw, *icscr, *iq, *ihw, *isc, *list, *cs, *sq, *gs, *us, *hs, *ds;
    CcBuf *h2d, *routed, *xd, *taps, *pull;
    float *host_routed;
    size_t host_cap;
    unsigned long long forwards;
    double host_ms;
    /* the routed experts in the frame (v4u_dmoe): a layer routed by its gate (not the hash layers) whose experts the
     * CUDA tier holds all on the card routes there (cc_route: sqrt(softplus), the pick bias) and runs them there
     * (cc_moe, act 2 the clamped SwiGLU), a decode step's rows and a prompt chunk's; dm_state 0 not tried, 1, -1 off */
    ColiCudaTensor **rt; CcBuf *rbias, *lg;
    const int64_t **htab; CcBuf *hids; int *hids_h;   /* a hash-routed layer's token -> experts table; its picks a chunk */
    int dm_state, dm_rows, dm_read, dm_reads;
    unsigned dm_epoch;
    unsigned char *dm_on; int *dm_fmt, *dm_gs, *dm_fmtd;
    uint32_t *dm_ent; CcExpert *dm_tabh;
    CcBuf *dm_tab, *dm_ids, *dm_w, *dm_hid, *dm_y;
    unsigned long long dm_steps, dm_layers;
} V4UChain;

static V4UChain *g_v4u;
static int g_v4u_off;   /* declined for good (set up refused, a frame failed, COLI_CUDA_V4_CHAIN=0) */

/* a prompt chunk's rows: 256, 2048 on a card that shares the host's memory (each expert's weights read once for more
 * rows: DeepSeek V4 Flash UD-Q2_K_XL on a GB10, a 10.7K-token prompt 87 s at 256, 64.5 at 1024, 59.6 at 2048, 57.3 at
 * 4096 with 2 GB less memory left) */
static int v4u_rows(void) {
    static int rows;
    if (!rows) {
        const char *e = getenv("COLI_CUDA_V4_ROWS");
        rows = e && atoi(e) > 0 ? atoi(e) : coli_cuda_device_integrated(g_cud.dev) ? 2048 : 256;
        if (rows > 4096) rows = 4096;
    }
    return rows;
}
static long long g_v4u_count = -1;   /* v4u_res counts instead of reserving while >= 0 (the tier's plan) */
static int v4u_res(CcBuf **b, size_t floats, int kind) {
    if (g_v4u_count >= 0) { g_v4u_count += (long long)(floats ? floats : 1) * (long long)sizeof(float); return 1; }
    return cc_reserve(b, (floats ? floats : 1) * sizeof(float), kind);
}
/* A checkpoint's chain (v4u_ckpt_open): its own FP8 and bf16 matrices on the card, its routed experts where the engine
 * keeps them (the FP4 tier, backend_cuda_dsv4.cu, or the CPU), no CUDA tier and no cu_dense.h */
static int g_v4u_ckpt;
static int v4u_wanted(const ColiV4Engine *engine) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_V4_CHAIN"); on = !(e && *e == '0'); }
    if (!on || g_v4u_off || !engine || !engine->runtime.dense_resident || !cc_available() || !cc_dsv4r_ready()) return 0;
    if (g_v4u_ckpt) return !coli_v4_index_gguf(engine->target_index);
    return xt_cuda() && g_v4_cu_dense && g_cud.on && coli_v4_index_gguf(engine->target_index);
}

/* A GGUF matrix "layers.<i>.<suffix>" on the card (cu_dense.h's copy, cud_mm's own); group > 0 rows:
 * that group of `rows` rows (attn.wo_a's output groups). NULL: the card does not take it. */
static char g_v4u_refused[COLI_V4_MAX_TENSOR_NAME + 32];
static ColiCudaTensor **g_v4u_own;   /* the copies the chain made itself (cu_dense.h's map holds the rest) */
static int g_v4u_nown, g_v4u_cown;
static size_t g_v4u_own_bytes;
static ColiCudaTensor *v4u_own(ColiCudaTensor *t, size_t bytes) {
    if (!t) return NULL;
    if (g_v4u_nown == g_v4u_cown) {
        const int n = g_v4u_cown ? 2 * g_v4u_cown : 256;
        ColiCudaTensor **m = (ColiCudaTensor **)realloc(g_v4u_own, (size_t)n * sizeof *m);
        if (!m) { coli_cuda_tensor_free(t); return NULL; }
        g_v4u_own = m; g_v4u_cown = n;
    }
    g_v4u_own[g_v4u_nown++] = t;
    g_v4u_own_bytes += bytes;
    return t;
}
/* A checkpoint's matrix on the card, a copy of the chain's own: FP8 with its 128 x 128 block scales as the backend's
 * fmt 8 (the loader's tiles of 8 rows back to rows; the scales as the loader decoded them), the same numbers the CPU's
 * kernel multiplies; bf16 as f32 rows (cud_tensor's form of a GGUF's bf16, the same values); f32 as it is. group > 0
 * rows: that group of `rows` rows (wo_a's output groups, whole blocks of 128 rows). */
static ColiCudaTensor *v4u_ckpt_mat(const ColiDeepSeekV4LayerWeights *w, const char *name, int group, int rows) {
    const ColiDeepSeekV4TensorSpec *ws = NULL;
    const unsigned char *data = coli_v4_layer_data(w, name, &ws);
    if (!data || !ws || ws->rank != 2) return NULL;
    int O = (int)ws->shape[0];
    const int I = (int)ws->shape[1];
    size_t r0 = 0;
    if (rows > 0) {
        if ((int64_t)(group + 1) * rows > O) return NULL;
        r0 = (size_t)group * rows; O = rows;
    }
    ColiCudaTensor *t = NULL;
    if (ws->dtype == COLI_ST_F8_E4M3) {
        char sname[COLI_V4_MAX_TENSOR_NAME];
        const size_t nl = strlen(name);
        if (nl < 7 || strcmp(name + nl - 7, ".weight") || nl - 7 + 7 >= sizeof sname) return NULL;
        memcpy(sname, name, nl - 7); memcpy(sname + nl - 7, ".scale", 7);
        const float *scales = (const float *)coli_v4_layer_data(w, sname, NULL);
        const size_t sc = (size_t)(I + 127) / 128;
        if (!scales || r0 % 128 || (ws->packed_rows8 && (r0 % 8 || O % 8))) return NULL;
        unsigned char *rowsb = NULL;
        const unsigned char *src = data + r0 * (size_t)I;   /* a tile of 8 rows holds them whole: the same offset */
        if (ws->packed_rows8) {
            if (!(rowsb = (unsigned char *)malloc((size_t)O * I))) return NULL;
            for (int tile = 0; tile < O / 8; tile++)
                for (int col = 0; col < I; col++)
                    for (int lane = 0; lane < 8; lane++)
                        rowsb[((size_t)tile * 8 + lane) * I + col] = src[((size_t)tile * I + col) * 8 + lane];
            src = rowsb;
        }
        if (!coli_cuda_tensor_upload(&t, src, scales + r0 / 128 * sc, 8, I, O, g_cud.dev)) t = NULL;
        free(rowsb);
        return v4u_own(t, (size_t)O * I + (size_t)(O + 127) / 128 * sc * sizeof(float));
    }
    if (ws->dtype == COLI_ST_F32) {
        if (!coli_cuda_tensor_upload(&t, data + r0 * I * sizeof(float), NULL, 0, I, O, g_cud.dev)) t = NULL;
        return v4u_own(t, (size_t)O * I * sizeof(float));
    }
    if (ws->dtype != COLI_ST_BF16) return NULL;
    float *fl = (float *)malloc((size_t)O * I * sizeof(float));
    if (!fl) return NULL;
    const uint16_t *h = (const uint16_t *)data + r0 * I;
    for (size_t k = 0; k < (size_t)O * I; k++) fl[k] = coli_bf16_decode(h[k]);
    if (!coli_cuda_tensor_upload(&t, fl, NULL, 0, I, O, g_cud.dev)) t = NULL;
    free(fl);
    return v4u_own(t, (size_t)O * I * sizeof(float));
}
static ColiCudaTensor *v4u_mat(const ColiDeepSeekV4LayerWeights *w, const char *suffix, int group, int rows) {
    char name[COLI_V4_MAX_TENSOR_NAME];
    const ColiDeepSeekV4TensorSpec *ws = NULL;
    snprintf(name, sizeof name, "layers.%d.%s", w->plan.layer, suffix);
    if (g_v4u_ckpt) {
        ColiCudaTensor *c = v4u_ckpt_mat(w, name, group, rows);
        if (!c) snprintf(g_v4u_refused, sizeof g_v4u_refused, "%s", name);
        return c;
    }
    const unsigned char *data = coli_v4_layer_data(w, name, &ws);
    ColiCudaTensor *t = NULL;
    /* a GGUF's blocks, or the loader's bf16 or f32 rows (unsloth's compressor and indexer matrices, the mHC
     * mixes) as their ggml type, the key the per-call path's copy has (coli_v4_ggml_view) */
    const int type = !ws ? -1 : st_is_ggml(ws->dtype) ? st_ggml_type(ws->dtype)
                   : ws->dtype == COLI_ST_BF16 ? GQ_BF16 : ws->dtype == COLI_ST_F32 ? GQ_F32 : -1;
    if (data && ws && ws->rank == 2 && type >= 0) {
        const int O = (int)ws->shape[0], I = (int)ws->shape[1];
        if (rows <= 0) {
            t = cud_tensor(data, 100 + type, O, I);
            if (!t && type == GQ_F32 && coli_cuda_tensor_upload(&t, data, NULL, 0, I, O, g_cud.dev) && t)   /* past the budget */
                t = v4u_own(t, (size_t)O * I * sizeof(float));
        }
        else {
            const int fl = type == GQ_F32 || type == GQ_F16 || type == GQ_BF16;
            const int64_t rb = fl ? (int64_t)I * (type == GQ_F32 ? 4 : 2) : gq_row_bytes(type, I);
            if (rb > 0 && (int64_t)(group + 1) * rows <= O && (fl || gq_r16_base(type) < 0 || rows % 16 == 0))
                t = cud_tensor(data + (size_t)group * rows * (size_t)rb, 100 + type, rows, I);
        }
    }
    if (!t) snprintf(g_v4u_refused, sizeof g_v4u_refused, "%s", name);
    return t;
}
/* v4u_mat's whole matrix, a copy of the chain's own past cu_dense.h's budget (the routers of the frame's MoE: 2 MB a
 * layer of bf16; a GB10's budget held 24 of DeepSeek V4 Flash's 40) */
static ColiCudaTensor *v4u_mat_own(const ColiDeepSeekV4LayerWeights *w, const char *suffix) {
    ColiCudaTensor *t = v4u_mat(w, suffix, 0, 0);
    if (t) return t;
    char name[COLI_V4_MAX_TENSOR_NAME];
    const ColiDeepSeekV4TensorSpec *ws = NULL;
    snprintf(name, sizeof name, "layers.%d.%s", w->plan.layer, suffix);
    const unsigned char *data = coli_v4_layer_data(w, name, &ws);
    const int type = !ws ? -1 : st_is_ggml(ws->dtype) ? st_ggml_type(ws->dtype)
                   : ws->dtype == COLI_ST_BF16 ? GQ_BF16 : ws->dtype == COLI_ST_F32 ? GQ_F32 : -1;
    if (!data || !ws || ws->rank != 2 || type < 0) return NULL;
    if (!coli_cuda_tensor_upload(&t, data, NULL, type == GQ_F32 ? 0 : 100 + type, (int)ws->shape[1], (int)ws->shape[0], g_cud.dev) || !t)
        return NULL;
    return v4u_own(t, 0);
}
static const void *v4u_val(const ColiDeepSeekV4LayerWeights *w, const char *suffix) {
    char name[COLI_V4_MAX_TENSOR_NAME];
    snprintf(name, sizeof name, "layers.%d.%s", w->plan.layer, suffix);
    return coli_v4_layer_data(w, name, NULL);
}
/* a norm's n weights as floats: bf16 as the checkpoint keeps them (deepseek_v4_chain.h reads them so), or
 * the loader's floats. 0: not there. */
static int v4u_vec(const ColiDeepSeekV4LayerWeights *w, const char *suffix, float *dst, int n) {
    char name[COLI_V4_MAX_TENSOR_NAME];
    const ColiDeepSeekV4TensorSpec *ws = NULL;
    snprintf(name, sizeof name, "layers.%d.%s", w->plan.layer, suffix);
    const void *data = coli_v4_layer_data(w, name, &ws);
    if (!data) return 0;
    if (ws && ws->dtype == COLI_ST_F32) { memcpy(dst, data, (size_t)n * sizeof(float)); return 1; }
    const uint16_t *h = (const uint16_t *)data;
    for (int k = 0; k < n; k++) dst[k] = coli_bf16_decode(h[k]);
    return 1;
}

/* ---- the host's writes: the device's copies follow ------------------------------------- */
static void v4u_lower(int pos) {
    V4UChain *ch = g_v4u;
    if (!ch || !ch->ok) return;
    if (pos < 0) pos = 0;
    if (ch->win_valid > pos) ch->win_valid = pos;
    for (int i = 0; i < ch->L; i++) {
        V4uLayer *ly = &ch->ly[i];
        if (ly->ratio > 0 && ly->kv_valid > pos / ly->ratio) ly->kv_valid = pos / ly->ratio;
        if (ly->idx && ly->ik_valid > pos / 4) ly->ik_valid = pos / 4;
        ly->ring_ok = ly->iring_ok = 0;
    }
    ch->E = -1;
}
static void v4u_cpu_step(int start) { v4u_lower(start); }   /* a CPU forward from start */
static void v4u_restored(int pos) { v4u_lower(pos); }       /* the state restored to pos, the rows before it kept */
static void v4u_reset(void) { v4u_lower(0); }               /* a reset, or a state from elsewhere */

/* ---- setup ----------------------------------------------------------------------------- */
static void v4u_geom(V4UChain *ch, ColiV4Engine *engine) {
    const ColiDeepSeekV4Config *c = &engine->config;
    ch->engine = engine; ch->L = c->num_hidden_layers;
    ch->D = c->hidden_size; ch->H = c->hc_mult; ch->HD = ch->H * ch->D;
    ch->nm = (2 + ch->H) * ch->H; ch->hr = 2 * ch->H + ch->H * ch->H;
    ch->nh = c->num_attention_heads; ch->hd = c->head_dim; ch->rd = c->qk_rope_head_dim; ch->QL = c->q_lora_rank;
    ch->og = c->o_groups; ch->ol = c->o_lora_rank; ch->gw = (ch->nh / ch->og) * ch->hd;
    ch->W = c->sliding_window;
    ch->IH = c->index_n_heads > 0 ? c->index_n_heads : 1; ch->ID = c->index_head_dim > 0 ? c->index_head_dim : 2;
    ch->I = c->moe_intermediate_size; ch->rmax = 1; ch->nkind = 1;
    for (int i = 0; i < ch->L; i++) {
        V4uLayer *ly = &ch->ly[i];
        ly->ratio = c->compress_ratios[i]; ly->idx = ly->ratio == 4; ly->kind = 0;
        if (ly->ratio > ch->rmax) ch->rmax = ly->ratio;
        ly->crows = ly->ratio == 4 ? 8 : ly->ratio; ly->cproj = (ly->ratio == 4 ? 2 : 1) * ch->hd;
        if (ly->ratio > 0 && !ly->idx) {
            int k = 1;
            while (k < ch->nkind && ch->kratio[k] != ly->ratio) k++;
            if (k == ch->nkind) ch->kratio[ch->nkind++] = ly->ratio;
            ly->kind = k;
        }
    }
}
static size_t v4u_offsets(V4UChain *ch) {
    size_t n = 0;
    for (int i = 0; i < ch->L; i++) {
        V4uLayer *ly = &ch->ly[i];
        ly->o_an = n; n += ch->D; ly->o_fn = n; n += ch->D; ly->o_qn = n; n += ch->QL; ly->o_kn = n; n += ch->hd;
        ly->o_sink = n; n += ch->nh; ly->o_hca = n; n += 3 + ch->nm; ly->o_hcf = n; n += 3 + ch->nm;
        if (ly->ratio > 0) { ly->o_cn = n; n += ch->hd; ly->o_ape = n; n += (size_t)ly->ratio * ly->cproj; }
        if (ly->idx) { ly->o_icn = n; n += ch->ID; ly->o_iape = n; n += (size_t)4 * 2 * ch->ID; }
    }
    return n;
}
static int v4u_scratch(V4UChain *ch, int rows, int E, int LR);
/* What the chain allocates on the card for a forward of `rows` rows at `ctx` positions, beside the
 * matrices (cu_dense.h's budget counts them): its scratch, the window rings, the compressors' and the
 * indexer's state, the compressed rows and keys at ctx, the parameters. The CUDA tier leaves it
 * (VktConfig.chain_bytes). */
/* the matrices v4u_setup puts on the card for every layer (attn.wo_a as o_groups slices); the hc mixes are floats */
static const char *const g_v4u_mats[] = {"attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_b.weight",
    "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight", "attn.compressor.wkv.weight",
    "attn.compressor.wgate.weight", "attn.indexer.compressor.wkv.weight", "attn.indexer.compressor.wgate.weight",
    "attn.indexer.weights_proj.weight", "attn.indexer.wq_b.weight", "attn.wo_a.weight", "hc_attn_fn", "hc_ffn_fn"};
/* a checkpoint's own copies of them (v4u_ckpt_mat), read from the index: FP8 with a float scale per 128x128 block,
 * bf16 and f32 as f32. The tier counts them in the chain's room (#3478): no cu_dense.h holds a checkpoint's. */
static size_t v4u_ckpt_bytes(const ColiV4Engine *engine) {
    const ColiDeepSeekV4Config *c = &engine->config;
    const size_t og = c->o_groups > 0 ? (size_t)c->o_groups : 1;
    size_t n = 0;
    for (int i = 0; i < c->num_hidden_layers; i++)
        for (size_t k = 0; k < sizeof g_v4u_mats / sizeof *g_v4u_mats; k++) {
            char name[COLI_V4_MAX_TENSOR_NAME];
            snprintf(name, sizeof name, "layers.%d.%s", i, g_v4u_mats[k]);
            const ColiSafetensorsTensor *t = coli_st_find(engine->target_index, name);
            if (!t || t->rank != 2) continue;
            const size_t g = strcmp(g_v4u_mats[k], "attn.wo_a.weight") ? 1 : og;
            const size_t O = (size_t)t->shape[0] / g, I = (size_t)t->shape[1];
            n += g * (t->dtype == COLI_ST_F8_E4M3 ? O * I + (O + 127) / 128 * ((I + 127) / 128) * sizeof(float)
                                                  : O * I * sizeof(float));
        }
    return n;
}
static size_t v4u_plan_bytes(ColiV4Engine *engine, int ctx) {
    const ColiDeepSeekV4Config *c = &engine->config;
    if (!c->num_hidden_layers) return 0;
    V4UChain t;
    memset(&t, 0, sizeof t);
    if (!(t.ly = (V4uLayer *)calloc((size_t)c->num_hidden_layers, sizeof *t.ly))) return 0;
    v4u_geom(&t, engine);
    const int rows = v4u_rows(), E = ctx > rows ? ctx : rows;
    int K = 0;
    for (int i = 0; i < t.L; i++) {
        const int k = t.ly[i].idx ? c->index_topk : t.ly[i].ratio > 0 ? E / t.ly[i].ratio : 0;
        if (k > K) K = k;
    }
    if (t.W + K > 3072) K = 3072 - t.W;
    g_v4u_count = 0;
    v4u_scratch(&t, rows, E, t.W + (K > 0 ? K : 1));
    size_t b = (size_t)g_v4u_count;
    g_v4u_count = -1;
    const int placed = g_v4u && g_v4u->ok;   /* v4u_preload set it up: its parameters, rings and windows are there */
    if (!placed) b += v4u_offsets(&t) * sizeof(float);
    for (int i = 0; i < t.L; i++) {
        const V4uLayer *ly = &t.ly[i];
        if (!placed) b += (size_t)(t.W + rows) * t.hd * sizeof(float);
        if (ly->ratio > 0) b += ((size_t)(placed ? 0 : 2 * ly->crows * ly->cproj) + (size_t)(E / ly->ratio + 1) * t.hd) * sizeof(float);
        if (ly->idx) b += ((size_t)(placed ? 0 : 2 * 8 * 2 * t.ID) + (size_t)(E / 4 + 1) * t.ID) * sizeof(float);
    }
    free(t.ly);
    if (g_v4u_ckpt && !placed) b += v4u_ckpt_bytes(engine);   /* the matrices it uploads at its first forward */
    return b + ((size_t)64 << 20);   /* the GEMMs' passing scratch and the allocator's rounding */
}

/* off for good: the device memory it took goes back to the card, for the tier and the per-call path (#3478).
 * cc_free waits for the frames that may read a buffer, and skips a lost context's. */
static void v4u_drop(V4UChain *ch, const char *why) {
    fprintf(stderr, "[CUDA] deepseek_v4 chain: %s; the CPU runs the layers between the card's matrices\n", why);
    g_v4u_off = 1;
    if (!ch) return;
    ch->ok = 0;
    CcBuf **bufs[] = {&ch->prm, &ch->xs, &ch->xn, &ch->mix, &ch->hpa, &ch->hpf, &ch->col, &ch->nrm, &ch->nq, &ch->qa,
        &ch->qr, &ch->qrq, &ch->q, &ch->kv, &ch->heads, &ch->grp, &ch->br, &ch->craw, &ch->cscr, &ch->icraw, &ch->icscr,
        &ch->iq, &ch->ihw, &ch->isc, &ch->list, &ch->cs, &ch->sq, &ch->gs, &ch->us, &ch->hs, &ch->ds, &ch->h2d,
        &ch->routed, &ch->xd, &ch->taps, &ch->pull, &ch->rbias, &ch->lg, &ch->hids, &ch->dm_tab, &ch->dm_ids, &ch->dm_w,
        &ch->dm_hid, &ch->dm_y};
    for (size_t k = 0; k < sizeof bufs / sizeof *bufs; k++) { cc_free(*bufs[k]); *bufs[k] = NULL; }
    for (int i = 0; ch->ly && i < ch->L; i++) {
        V4uLayer *ly = &ch->ly[i];
        cc_free(ly->win); cc_free(ly->ckv); cc_free(ly->ring); cc_free(ly->ikey); cc_free(ly->iring);
        ly->win = ly->ckv = ly->ring = ly->ikey = ly->iring = NULL;
    }
    for (int k = 0; k < g_v4u_nown; k++) coli_cuda_tensor_free(g_v4u_own[k]);   /* its own matrices; cu_dense.h's stay */
    g_v4u_nown = 0; g_v4u_own_bytes = 0;
}
static int v4u_setup(ColiV4Engine *engine) {
    if (g_v4u) return g_v4u->ok;
    const ColiDeepSeekV4Config *c = &engine->config;
    V4UChain *ch = (V4UChain *)calloc(1, sizeof *ch);
    if (!ch) return 0;
    g_v4u = ch;
    const int L = c->num_hidden_layers;
    if (L > COLI_V4_MAX_LAYERS || !(ch->ly = (V4uLayer *)calloc((size_t)L, sizeof *ch->ly))) { v4u_drop(ch, "memory"); return 0; }
    if (c->head_dim > 1024 || c->qk_rope_head_dim < 2 || (c->qk_rope_head_dim & 1) || c->hc_mult < 1 || c->hc_mult > 8 ||
        c->o_groups < 1 || c->num_attention_heads % c->o_groups || c->sliding_window < 1 || c->sliding_window > 3072 ||
        (c->index_head_dim & (c->index_head_dim - 1)) || c->index_head_dim > 4096 || c->index_topk > 4096) {
        v4u_drop(ch, "a geometry its kernels do not take"); return 0;
    }
    if (!cc_init(g_cud.dev) || !cc_ready()) { v4u_drop(ch, "the chain's context did not come up"); return 0; }
    v4u_geom(ch, engine);
    ch->rows = v4u_rows(); ch->Wd = ch->W + ch->rows; ch->E = -1;
    if (!(ch->slot_pos = (int *)malloc((size_t)ch->Wd * sizeof(int)))) { v4u_drop(ch, "memory"); return 0; }
    for (int k = 0; k < ch->Wd; k++) ch->slot_pos[k] = -1;
    /* every layer's matrices: the per-call path's device copies, uploaded now where they are not yet */
    char err[256] = {0};
    const ColiSafetensorsIndex *index = coli_v4_engine_target_index(engine);
    for (int i = 0; i < L; i++) {
        ColiDeepSeekV4LayerWeights lw;
        if (coli_v4_layer_load(engine, &lw, c, index, i, err, sizeof err) || !engine->dense_resident.ready[i]) {
            v4u_drop(ch, "a layer did not load"); return 0;
        }
        V4uLayer *ly = &ch->ly[i];
        const ColiDeepSeekV4LayerWeights *w = &engine->dense_resident.layers[i];
        ly->wo_a = (ColiCudaTensor **)calloc((size_t)ch->og, sizeof *ly->wo_a);
        int ok = ly->wo_a && (ly->fna = v4u_mat(w, "hc_attn_fn", 0, 0)) && (ly->fnf = v4u_mat(w, "hc_ffn_fn", 0, 0)) &&
                 (ly->wq_a = v4u_mat(w, "attn.wq_a.weight", 0, 0)) && (ly->wq_b = v4u_mat(w, "attn.wq_b.weight", 0, 0)) &&
                 (ly->wkv = v4u_mat(w, "attn.wkv.weight", 0, 0)) && (ly->wo_b = v4u_mat(w, "attn.wo_b.weight", 0, 0)) &&
                 (ly->sh1 = v4u_mat(w, "ffn.shared_experts.w1.weight", 0, 0)) &&
                 (ly->sh2 = v4u_mat(w, "ffn.shared_experts.w2.weight", 0, 0)) &&
                 (ly->sh3 = v4u_mat(w, "ffn.shared_experts.w3.weight", 0, 0));
        for (int g = 0; ok && g < ch->og; g++) ok = (ly->wo_a[g] = v4u_mat(w, "attn.wo_a.weight", g, ch->ol)) != NULL;
        if (ok && ly->ratio > 0)
            ok = (ly->cwkv = v4u_mat(w, "attn.compressor.wkv.weight", 0, 0)) && (ly->cwg = v4u_mat(w, "attn.compressor.wgate.weight", 0, 0));
        if (ok && ly->idx)
            ok = (ly->iwkv = v4u_mat(w, "attn.indexer.compressor.wkv.weight", 0, 0)) &&
                 (ly->iwg = v4u_mat(w, "attn.indexer.compressor.wgate.weight", 0, 0)) &&
                 (ly->iwp = v4u_mat(w, "attn.indexer.weights_proj.weight", 0, 0)) &&
                 (ly->iwq = v4u_mat(w, "attn.indexer.wq_b.weight", 0, 0));
        if (!ok) {
            fprintf(stderr, "[CUDA] deepseek_v4 chain: %s not on the card (the dense budget %.2f of %.2f GiB used)\n",
                    g_v4u_refused[0] ? g_v4u_refused : "a matrix", g_cud.used / 1073741824.0, g_cud.budget / 1073741824.0);
            v4u_drop(ch, "a matrix the card's dense budget or format does not take"); return 0;
        }
        if ((ly->ratio > 0 && !(ly->ring = cc_buf((size_t)2 * ly->crows * ly->cproj * sizeof(float), CC_DEV))) ||
            (ly->idx && !(ly->iring = cc_buf((size_t)2 * 8 * 2 * ch->ID * sizeof(float), CC_DEV))) ||
            !(ly->win = cc_buf((size_t)ch->Wd * ch->hd * sizeof(float), CC_DEV))) {
            v4u_drop(ch, "device memory for the layers' state refused"); return 0;
        }
    }
    /* the parameters: norms decoded from bf16, sinks, hc scales and bases, the rings' biases */
    const size_t n = v4u_offsets(ch);
    float *a = (float *)calloc(n ? n : 1, sizeof(float));
    int ok = a != NULL;
    for (int i = 0; ok && i < L; i++) {
        V4uLayer *ly = &ch->ly[i];
        const ColiDeepSeekV4LayerWeights *w = &engine->dense_resident.layers[i];
        const int D = ch->D, nm = ch->nm;
        const float *sink = (const float *)v4u_val(w, "attn.attn_sink"), *hsa = (const float *)v4u_val(w, "hc_attn_scale"),
                    *hba = (const float *)v4u_val(w, "hc_attn_base"), *hsf = (const float *)v4u_val(w, "hc_ffn_scale"),
                    *hbf = (const float *)v4u_val(w, "hc_ffn_base");
        ok = sink && hsa && hba && hsf && hbf && v4u_vec(w, "attn_norm.weight", a + ly->o_an, D) &&
             v4u_vec(w, "ffn_norm.weight", a + ly->o_fn, D) && v4u_vec(w, "attn.q_norm.weight", a + ly->o_qn, ch->QL) &&
             v4u_vec(w, "attn.kv_norm.weight", a + ly->o_kn, ch->hd);
        if (ok) {
            memcpy(a + ly->o_sink, sink, (size_t)ch->nh * sizeof(float));
            memcpy(a + ly->o_hca, hsa, 3 * sizeof(float)); memcpy(a + ly->o_hca + 3, hba, (size_t)nm * sizeof(float));
            memcpy(a + ly->o_hcf, hsf, 3 * sizeof(float)); memcpy(a + ly->o_hcf + 3, hbf, (size_t)nm * sizeof(float));
        }
        if (ok && ly->ratio > 0) {
            const float *ape = (const float *)v4u_val(w, "attn.compressor.ape");
            ok = ape && v4u_vec(w, "attn.compressor.norm.weight", a + ly->o_cn, ch->hd);
            if (ok) memcpy(a + ly->o_ape, ape, (size_t)ly->ratio * ly->cproj * sizeof(float));
        }
        if (ok && ly->idx) {
            const float *iape = (const float *)v4u_val(w, "attn.indexer.compressor.ape");
            ok = iape && v4u_vec(w, "attn.indexer.compressor.norm.weight", a + ly->o_icn, ch->ID);
            if (ok) memcpy(a + ly->o_iape, iape, (size_t)8 * ch->ID * sizeof(float));
        }
    }
    ok = ok && v4u_res(&ch->prm, n, CC_DEV) && cc_begin() && cc_write(ch->prm, 0, a, n * sizeof(float)) && cc_submit(1);
    free(a);
    if (!ok) { v4u_drop(ch, "the parameters did not reach the card"); return 0; }
    ch->ok = 1;
    int ncomp = 0, nidx = 0;
    for (int i = 0; i < L; i++) { ncomp += ch->ly[i].ratio > 0; nidx += ch->ly[i].idx; }
    fprintf(stderr, "[CUDA] deepseek_v4 chain: %d layers on the card (%d compressing, %d indexing), %d streams, %.1f MiB of "
                    "parameters, the dense budget %.2f of %.2f GiB used (COLI_CUDA_V4_CHAIN=0: the CPU between the matrices)\n",
            L, ncomp, nidx, ch->H, n * 4 / 1048576.0, g_cud.used / 1073741824.0, g_cud.budget / 1073741824.0);
    if (g_v4u_ckpt)
        fprintf(stderr, "[CUDA] deepseek_v4 chain: the checkpoint's matrices, %.2f GiB of the chain's own copies (FP8 with its "
                        "block scales, bf16 as f32)\n", g_v4u_own_bytes / 1073741824.0);
    return 1;
}

/* The context the tier leaves the chain's state room for (v4u_plan_bytes): the served one, at most
 * 16384 positions (V4 Flash serves 262144: its compressed rows there would take 3.2 GiB of the card
 * from the experts for positions few conversations reach, at 65536 still 1.15 GiB, 179 experts of
 * UD-IQ1_S; past it they grow as the host's do, from the room the tier keeps free). */
#define V4U_PLAN_CTX 16384
static int v4u_plan_ctx(const ColiV4Engine *engine) {
    const int top = engine->config.max_position_embeddings, t = engine->runtime.context_tokens > 0 ? engine->runtime.context_tokens : 4096;
    const int s = t < top ? t : top;
    return s < V4U_PLAN_CTX ? s : V4U_PLAN_CTX;
}
/* room on the card for `rows` compressed rows (and keys) of a layer: grown by doubling (the rows
 * then go up again from the host's); planned (coli_kv_plan.h), the planned context's at the first
 * (v4u_plan_ctx). 0: refused (the forward is the CPU's). */
static int v4u_cache(V4UChain *ch, V4uLayer *ly, int rows) {
    const int host = ly->ratio > 0 ? v4u_plan_ctx(ch->engine) / ly->ratio + 1 : 0;
    if (ly->ratio > 0 && ly->ccap < rows) {
        int cap = 64; while (cap < rows) cap *= 2;
        if (coli_kv_plan() && host > cap && ly->ccap == 0) cap = host;
        CcBuf *b = cc_buf((size_t)cap * ch->hd * sizeof(float), CC_DEV);
        if (!b && cap > rows) { cap = 64; while (cap < rows) cap *= 2; b = cc_buf((size_t)cap * ch->hd * sizeof(float), CC_DEV); }
        if (!b) return 0;
        cc_free(ly->ckv); ly->ckv = b; ly->kv_valid = 0; ly->ccap = cap;
    }
    if (ly->idx && ly->icap < rows) {
        int cap = 64; while (cap < rows) cap *= 2;
        if (coli_kv_plan() && host > cap && ly->icap == 0) cap = host;
        CcBuf *b = cc_buf((size_t)cap * ch->ID * sizeof(float), CC_DEV);
        if (!b && cap > rows) { cap = 64; while (cap < rows) cap *= 2; b = cc_buf((size_t)cap * ch->ID * sizeof(float), CC_DEV); }
        if (!b) return 0;
        cc_free(ly->ikey); ly->ikey = b; ly->ik_valid = 0; ly->icap = cap;
    }
    return 1;
}
/* The window rings for chunks of `rows`: W + rows rows each; rings that grow are mirrored again. */
static int v4u_grow_win(V4UChain *ch, int rows) {
    if (ch->W + rows <= ch->Wd) return 1;
    const int Wd = ch->W + rows;
    int *sp = (int *)realloc(ch->slot_pos, (size_t)Wd * sizeof(int));
    if (!sp) return 0;
    ch->slot_pos = sp;
    for (int k = 0; k < Wd; k++) sp[k] = -1;
    for (int i = 0; i < ch->L; i++) {
        cc_free(ch->ly[i].win);
        if (!(ch->ly[i].win = cc_buf((size_t)Wd * ch->hd * sizeof(float), CC_DEV))) return 0;
    }
    ch->Wd = Wd; ch->win_valid = 0;
    return 1;
}
static int v4u_scratch(V4UChain *ch, int rows, int E, int LR) {
    const size_t r = (size_t)rows;
    const int cp = 2 * ch->hd, taps = coli_v4_full_dspark_wanted ? 3 : 1;
    ch->wcap = (size_t)(E / 4 > 1 ? E / 4 : 1);
    int ok = v4u_res(&ch->xs, r * ch->HD, CC_DEV) && v4u_res(&ch->xn, r * ch->HD, CC_DEV) &&
             v4u_res(&ch->mix, r * ch->nm, CC_DEV) && v4u_res(&ch->hpa, r * ch->hr, CC_DEV) &&
             v4u_res(&ch->hpf, r * ch->hr, CC_DEV) && v4u_res(&ch->col, r * ch->D, CC_DEV) &&
             v4u_res(&ch->nrm, r * ch->D, CC_DEV) && v4u_res(&ch->nq, r * ch->D, CC_DEV) &&
             v4u_res(&ch->qa, r * ch->QL, CC_DEV) && v4u_res(&ch->qr, r * ch->QL, CC_DEV) &&
             v4u_res(&ch->qrq, r * ch->QL, CC_DEV) && v4u_res(&ch->q, r * ch->nh * ch->hd, CC_DEV) &&
             v4u_res(&ch->kv, r * ch->hd, CC_DEV) && v4u_res(&ch->heads, r * ch->nh * ch->hd, CC_DEV) &&
             v4u_res(&ch->grp, r * ch->og * ch->ol, CC_DEV) && v4u_res(&ch->br, r * ch->D, CC_DEV) &&
             v4u_res(&ch->craw, r * cp, CC_DEV) && v4u_res(&ch->cscr, r * cp, CC_DEV) &&
             v4u_res(&ch->icraw, r * 2 * ch->ID, CC_DEV) && v4u_res(&ch->icscr, r * 2 * ch->ID, CC_DEV) &&
             v4u_res(&ch->iq, r * ch->IH * ch->ID, CC_DEV) && v4u_res(&ch->ihw, r * ch->IH, CC_DEV) &&
             v4u_res(&ch->isc, r * ch->wcap, CC_DEV) && v4u_res(&ch->list, (size_t)ch->nkind * r * LR, CC_DEV) &&
             v4u_res(&ch->cs, (2 * r + ch->rmax) * ch->rd, CC_DEV) && v4u_res(&ch->sq, r * ch->D, CC_DEV) &&
             v4u_res(&ch->gs, r * ch->I, CC_DEV) && v4u_res(&ch->us, r * ch->I, CC_DEV) &&
             v4u_res(&ch->hs, r * ch->I, CC_DEV) && v4u_res(&ch->ds, r * ch->D, CC_DEV) &&
             v4u_res(&ch->h2d, r * ch->D, CC_DOWN) && v4u_res(&ch->routed, r * ch->D, CC_UP) &&
             v4u_res(&ch->xd, r * ch->HD, CC_DOWN) && v4u_res(&ch->taps, (size_t)taps * r * ch->HD, CC_DOWN);
    if (!ok || g_v4u_count >= 0) return ok;
    if (ch->host_cap < r) {
        float *hr = (float *)realloc(ch->host_routed, r * ch->D * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->host_cap = r;
    }
    return 1;
}

/* ---- one layer's pieces (deepseek_v4_chain.h's, op for op) ------------------------------ */
static int v4u_round(CcBuf *x, CcBuf *y, int kind, int nseg, int per_row, int len, int block, int flags,
                     int x_off, int x_row, int x_seg, int y_off, int y_row, int y_seg) {
    CcDsRound p = {kind, nseg, per_row, len, block, flags, x_off, x_row, x_seg, y_off, y_row, y_seg,
                   kind == CC_DS_HADAMARD ? 1.0f / sqrtf((float)len) : 0.0f};
    return cc_ds_round(x, y, &p);
}
static int v4u_bf16(CcBuf *x, int n, int len, int off, int row) {   /* n rows of len floats at off, row apart, in place */
    return v4u_round(x, x, CC_DS_BF16, n, 1, len, 0, 0, off, row, 0, off, row, 0);
}
static int v4u_e4m3(CcBuf *x, CcBuf *y, int n, int len) {   /* n contiguous rows to E4M3 per 128 (an fp8 matrix's input) */
    return v4u_round(x, y, CC_DS_E4M3, n, 1, len, 128, 0, 0, len, 0, 0, len, 0);
}
static int v4u_norm(V4UChain *ch, CcBuf *x, int xo, int xrow, size_t wo, CcBuf *y, int yo, int yrow, int rows, int D, int flags) {
    CcNorm p = {rows, D, 1, xo, xrow, D, yo, yrow, D, (int)wo, 0, flags, ch->engine->config.rms_norm_eps, 1.f};
    return cc_norm(x, ch->prm, y, &p);
}
static int v4u_rope(V4UChain *ch, CcBuf *x, int nseg, int per_row, int x_off, int x_row, int x_seg, int cs_off, int cs_row, int inverse) {
    CcDsRope p = {nseg, per_row, ch->rd, x_off, x_row, x_seg, cs_off, cs_row, inverse, 1};   /* both to bf16 after */
    return cc_ds_rope(x, ch->cs, &p);
}
/* mHC's entry for a site: the mix, the split into hp, the collapse, bf16, the norm, bf16, into nrm */
static int v4u_pre(V4UChain *ch, ColiCudaTensor *fn, size_t hco, CcBuf *hp, size_t lno, int n) {
    const ColiDeepSeekV4Config *c = &ch->engine->config;
    const int H = ch->H, D = ch->D, HD = ch->HD;
    CcMhc sp = {n, H, D, c->hc_sinkhorn_iters, 0, HD, 0, ch->nm, 0, ch->hr, 0, D, (int)hco, 0, c->rms_norm_eps, c->hc_eps, 0.f};
    return cc_matmul(fn, ch->xs, 0, ch->mix, 0, n) && cc_mhc(CC_MHC_SPLIT, ch->xs, ch->mix, hp, ch->prm, NULL, &sp) &&
           cc_mhc(CC_MHC_COLLAPSE, ch->xs, NULL, hp, NULL, ch->col, &sp) && v4u_bf16(ch->col, n, D, 0, D) &&
           v4u_norm(ch, ch->col, 0, D, lno, ch->nrm, 0, D, n, D, 0) && v4u_bf16(ch->nrm, n, D, 0, D);
}
/* mHC's exit: xn = comb(xs) + post * br, bf16, then the two swap */
static int v4u_post(V4UChain *ch, CcBuf *hp, int n) {
    const ColiDeepSeekV4Config *c = &ch->engine->config;
    CcMhc po = {n, ch->H, ch->D, c->hc_sinkhorn_iters, 0, ch->HD, 0, ch->D, 0, ch->hr, 0, ch->HD, 0, 0, c->rms_norm_eps, c->hc_eps, 0.f};
    if (!cc_mhc(CC_MHC_POST, ch->xs, ch->br, hp, NULL, ch->xn, &po) || !v4u_bf16(ch->xn, n, ch->HD, 0, ch->HD)) return 0;
    CcBuf *t = ch->xs; ch->xs = ch->xn; ch->xn = t;
    return 1;
}

typedef struct { int start, n, pb, nr, csW, csC, LR, s_ident; } V4uFwd;

/* the compressor's ring for nr rows into out, then the produced rows' pooled-latent pipeline: bf16,
 * norm, bf16, RoPE at the group's first position, and the attention's E4M3 per 64 on the no-position
 * part (or the indexer's Hadamard and E2M1) */
static int v4u_compress(V4UChain *ch, const V4uFwd *f, ColiCudaTensor *wkv, ColiCudaTensor *wg, CcBuf *kvb, CcBuf *scb,
                        CcBuf *ring, size_t ape, CcBuf *out, int r, int D, size_t norm, int fp4) {
    const int nr = f->nr, pb = f->pb, P = r == 4 ? 2 * D : D, g0 = pb / r, np = (pb + nr) / r - g0, rd = ch->rd;
    CcDsComp cp = {nr, pb, r, P, D, r == 4, 0, P, 0, P, (int)ape, 0, D, 0};
    if (!cc_matmul(wkv, ch->nrm, 0, kvb, 0, nr) || !cc_matmul(wg, ch->nrm, 0, scb, 0, nr) ||
        !cc_ds_compress(kvb, scb, ring, ch->prm, out, &cp)) return 0;
    if (np <= 0) return 1;
    const int o = g0 * D, cs = f->csC + (g0 * r - (pb - ch->rmax + 1)) * rd;
    if (!v4u_bf16(out, np, D, o, D) || !v4u_norm(ch, out, o, D, norm, out, o, D, np, D, 0) || !v4u_bf16(out, np, D, o, D) ||
        !v4u_rope(ch, out, np, 1, o + D - rd, D, 0, cs, r * rd, 0)) return 0;
    if (!fp4) return v4u_round(out, out, CC_DS_E4M3, np, 1, D - rd, 64, 1, o, D, 0, o, D, 0);
    return v4u_round(out, out, CC_DS_HADAMARD, np, 1, D, 0, 0, o, D, 0, o, D, 0) &&
           v4u_round(out, out, CC_DS_E2M1, np, 1, D, 32, 1, o, D, 0, o, D, 0);
}
/* wo_a: its output groups' matrices; a chunk's rows to group-major order in q, a GEMM a group, the
 * rows back in grp's order (deepseek_v41_cuchain.h's v41u_wo_a) */
static int v4u_wo_a(V4UChain *ch, V4uLayer *ly, int nr) {
    const int og = ch->og, ol = ch->ol, pg = ch->gw;
    int ok = 1;
    if (og == 1) return cc_matmul(ly->wo_a[0], ch->heads, 0, ch->grp, 0, nr);
    if (nr == 1) {
        for (int k = 0; ok && k < og; k++) ok = cc_matmul(ly->wo_a[k], ch->heads, (size_t)k * pg, ch->grp, (size_t)k * ol, 1);
        return ok;
    }
    static CcRegion *rg; static int crg;
    const int n = nr * og;
    if (n > crg) {
        CcRegion *nrg = (CcRegion *)realloc(rg, (size_t)n * sizeof *rg);
        if (!nrg) return 0;
        rg = nrg; crg = n;
    }
    for (int s = 0; s < nr; s++)
        for (int k = 0; k < og; k++) rg[s * og + k] = (CcRegion){(size_t)k * nr * pg + (size_t)s * pg, (size_t)s * og * pg + (size_t)k * pg, (size_t)pg};
    ok = cc_copy_regions(ch->q, ch->heads, rg, n);
    for (int k = 0; ok && k < og; k++) ok = cc_matmul(ly->wo_a[k], ch->q, (size_t)k * nr * pg, ch->heads, (size_t)k * nr * ol, nr);
    for (int s = 0; s < nr; s++)
        for (int k = 0; k < og; k++) rg[s * og + k] = (CcRegion){(size_t)s * og * ol + (size_t)k * ol, (size_t)k * nr * ol + (size_t)s * ol, (size_t)ol};
    return ok && cc_copy_regions(ch->grp, ch->heads, rg, n);
}
/* attention_token_impl for nr rows on the card, into ch->br */
static int v4u_attention(V4UChain *ch, int i, const V4uFwd *f) {
    const ColiDeepSeekV4Config *c = &ch->engine->config;
    V4uLayer *ly = &ch->ly[i];
    const int hd = ch->hd, nh = ch->nh, rd = ch->rd, QL = ch->QL, D = ch->D, nr = f->nr, pb = f->pb, qrow = nh * hd;
    const int tcs = ly->ratio > 0 ? f->csC + (ch->rmax - 1) * rd : f->csW;   /* the table row of position pb */
    int ok = v4u_e4m3(ch->nrm, ch->nq, nr, D) &&
             cc_matmul(ly->wq_a, ch->nq, 0, ch->qa, 0, nr) && v4u_bf16(ch->qa, nr, QL, 0, QL) &&
             v4u_norm(ch, ch->qa, 0, QL, ly->o_qn, ch->qr, 0, QL, nr, QL, 0) && v4u_bf16(ch->qr, nr, QL, 0, QL) &&
             v4u_e4m3(ch->qr, ch->qrq, nr, QL);
    if (ok && ly->ratio > 0)
        ok = v4u_compress(ch, f, ly->cwkv, ly->cwg, ch->craw, ch->cscr, ly->ring, ly->o_ape, ly->ckv, ly->ratio, hd, ly->o_cn, 0);
    if (ok && ly->idx) {   /* the indexer: keys, queries, scores, top-k */
        const int IH = ch->IH, ID = ch->ID, width = (pb + nr) / 4, K = c->index_topk;
        ok = v4u_compress(ch, f, ly->iwkv, ly->iwg, ch->icraw, ch->icscr, ly->iring, ly->o_iape, ly->ikey, 4, ID, ly->o_icn, 1) &&
             cc_matmul(ly->iwq, ch->qrq, 0, ch->iq, 0, nr) && v4u_bf16(ch->iq, nr, IH * ID, 0, IH * ID) &&
             v4u_rope(ch, ch->iq, nr * IH, IH, ID - rd, IH * ID, ID, tcs, rd, 0) &&
             v4u_round(ch->iq, ch->iq, CC_DS_HADAMARD, nr * IH, IH, ID, 0, 0, 0, IH * ID, ID, 0, IH * ID, ID) &&
             v4u_round(ch->iq, ch->iq, CC_DS_E2M1, nr * IH, IH, ID, 32, 1, 0, IH * ID, ID, 0, IH * ID, ID) &&
             cc_matmul(ly->iwp, ch->nrm, 0, ch->ihw, 0, nr);
        if (ok && width > 0) {
            CcDsScore sp = {nr, pb, 4, IH, ID, width, 0, IH * ID, 0, IH, 0, ID, 0, (int)ch->wcap, 1.0f / sqrtf((float)(ID * IH)), 0, 0};
            CcDsTopk tp = {nr, width, K, (int)ch->wcap, ch->W, f->LR, ch->Wd, 1};
            ok = cc_ds_score(ch->iq, ch->ihw, ly->ikey, NULL, ch->isc, &sp) && cc_ds_topk(ch->isc, ch->list, &tp);
            if (ok && f->s_ident > 0) {   /* V4_IDX_IDENTITY: index order while all fit */
                CcDsTopk ti = tp; ti.S = f->s_ident; ti.order = 0;
                ok = cc_ds_topk(ch->isc, ch->list, &ti);
            }
        }
    }
    ok = ok && cc_matmul(ly->wq_b, ch->qrq, 0, ch->q, 0, nr) && v4u_bf16(ch->q, nr, qrow, 0, qrow);
    if (ok) {   /* the per-head RMS without weight, bf16 */
        CcNorm p = {nr * nh, hd, nh, 0, qrow, hd, 0, qrow, hd, 0, 0, CC_NORM_NOW, c->rms_norm_eps, 1.f};
        ok = cc_norm(ch->q, ch->prm, ch->q, &p) && v4u_bf16(ch->q, nr, qrow, 0, qrow);
    }
    ok = ok && cc_matmul(ly->wkv, ch->nq, 0, ch->kv, 0, nr) && v4u_bf16(ch->kv, nr, hd, 0, hd) &&
         v4u_norm(ch, ch->kv, 0, hd, ly->o_kn, ch->kv, 0, hd, nr, hd, 0) && v4u_bf16(ch->kv, nr, hd, 0, hd) &&
         v4u_rope(ch, ch->q, nr * nh, nh, hd - rd, qrow, hd, tcs, rd, 0) &&
         v4u_rope(ch, ch->kv, nr, 1, hd - rd, hd, 0, tcs, rd, 0) &&
         v4u_round(ch->kv, ch->kv, CC_DS_E4M3, nr, 1, hd - rd, 64, 1, 0, hd, 0, 0, hd, 0);
    if (!ok) return 0;
    CcRegion *rg = (CcRegion *)malloc((size_t)nr * sizeof *rg);   /* the new rows into the window ring */
    if (!rg) return 0;
    for (int s = 0; s < nr; s++) rg[s] = (CcRegion){(size_t)((pb + s) % ch->Wd) * hd, (size_t)s * hd, (size_t)hd};
    ok = cc_copy_regions(ly->win, ch->kv, rg, nr);
    free(rg);
    int cnt = ch->W;
    if (ly->idx) cnt += c->index_topk;
    else if (ly->ratio > 0) cnt += (pb + nr) / ly->ratio;
    const int kind = ly->ratio > 0 && !ly->idx ? ly->kind : 0;
    CcDsAttn a = {nr, nh, hd, cnt, kind * nr * f->LR, f->LR, ch->Wd, 0, 0, 0, qrow, 0, qrow, (int)ly->o_sink, 1, 1.0f / sqrtf((float)hd)};
    ok = ok && cc_ds_attn(ch->q, ly->win, ly->ratio > 0 ? ly->ckv : NULL, ch->list, ch->prm, ch->heads, &a) &&
         v4u_rope(ch, ch->heads, nr * nh, nh, hd - rd, qrow, hd, tcs, rd, 1) &&
         v4u_round(ch->heads, ch->heads, CC_DS_E4M3, nr, 1, qrow, 128, 0, 0, qrow, 0, 0, qrow, 0);
    const int og = ch->og, ol = ch->ol;
    return ok && v4u_wo_a(ch, ly, nr) && v4u_bf16(ch->grp, nr, og * ol, 0, og * ol) && v4u_e4m3(ch->grp, ch->grp, nr, og * ol) &&
           cc_matmul(ly->wo_b, ch->grp, 0, ch->br, 0, nr) && v4u_bf16(ch->br, nr, D, 0, D);
}
/* the shared expert: E4M3 input, w1 and w3, V4's SwiGLU, E4M3, w2, bf16 into ds */
static int v4u_shared(V4UChain *ch, V4uLayer *ly, int nr) {
    const float lim = ch->engine->config.swiglu_limit;
    CcDsSwiglu sw = {nr * ch->I, 0, 0, 0, lim > 0.0f ? lim : 0.0f};
    return v4u_e4m3(ch->nrm, ch->sq, nr, ch->D) && cc_matmul(ly->sh1, ch->sq, 0, ch->gs, 0, nr) &&
           cc_matmul(ly->sh3, ch->sq, 0, ch->us, 0, nr) && cc_ds_swiglu(ch->gs, ch->us, ch->hs, &sw) &&
           v4u_e4m3(ch->hs, ch->hs, nr, ch->I) && cc_matmul(ly->sh2, ch->hs, 0, ch->ds, 0, nr) && v4u_bf16(ch->ds, nr, ch->D, 0, ch->D);
}
/* the FFN branch joins: br = bf16(routed + shared), then mHC's exit */
static int v4u_join(V4UChain *ch, int nr) {
    CcEw add = {CC_EW_ADD, nr * ch->D, ch->D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(ch->br, ch->routed, ch->ds, NULL, NULL, &add) && v4u_bf16(ch->br, nr, ch->D, 0, ch->D) && v4u_post(ch, ch->hpf, nr);
}
static int v4u_read_count(ColiDeepSeekV4WindowAttentionState *s, int *count, int *keys) {
    ColiV4AttentionView v;
    if (coli_v4_attention_view(s, &v)) return 0;
    *count = v.compressed_count;
    *keys = 0;
    if (v.indexer) { ColiV4IndexerView iv; if (coli_v4_indexer_view(v.indexer, &iv)) return 0; *keys = iv.count; }
    return 1;
}

/* ---- the routed experts in the frame (cc_route, cc_moe; the CUDA tier's table) ---------------------------------- */
/* glm53_cuchain.h's g53u_dm_*: a layer routed by its gate whose experts the tier holds all on the card, in one form,
 * runs its routing (sqrt(softplus) of the gate's logits, the bias for the pick only, the picks' scores over their sum
 * times routed_scaling_factor: coli_v4_route's) and its experts (the clamped SwiGLU of swiglu_limit) on the card, with
 * no wait for the host between layers; a prompt chunk's rows through the backend's sorted tiles. The hash-routed
 * layers keep the host's step. COLI_CUDA_CHAIN_MOE=0: the host's step everywhere. On a GB10 a 10.7K-token prompt of
 * DeepSeek V4 Flash UD-Q2_K_XL was 2.6 million launches, the card busy 37% of the time. */
#define V4U_ENT 32   /* the words of a cut_dev_table entry (cu_xb.cu's) */
static int v4u_dm_layer(V4UChain *ch, int i, const uint32_t *ent) {
    const ColiDeepSeekV4Config *c = &ch->engine->config; const int E = c->n_routed_experts;
    const uint32_t fg = ent[14], gs = ent[15], fd = ent[16], gd = ent[17];
    for (int e = 0; e < E; e++) {
        const uint32_t *w = ent + (size_t)e * V4U_ENT;
        CcExpert x; memcpy(&x, w, sizeof x);
        if (w[18] != 1u || w[14] != fg || w[15] != gs || w[16] != fd || w[17] != gd || !x.g || x.host) return 0;
    }
    int ok;
    if (fg >= 100) ok = fd >= 100 && cc_moe_block_type((int)fg - 100) && cc_moe_block_type((int)fd - 100);
    else ok = (fg == 1 || fg == 2 || (fg == 4 && gs >= 16 && gs % 16 == 0)) && fd == fg && gd == gs;
    if (!ok || ch->D % 32 || ch->I % 32 || ch->D > CC_MOE_DIM_MAX || ch->I > CC_MOE_DIM_MAX) return 0;
    ch->dm_fmt[i] = (int)fg; ch->dm_gs[i] = fg == 4 ? (int)gs : 0; ch->dm_fmtd[i] = fg >= 100 ? (int)fd : 0;
    return 1;
}
static int v4u_dm_table(V4UChain *ch) {
    const ColiDeepSeekV4Config *c = &ch->engine->config; const int L = ch->L, E = c->n_routed_experts;
    if (ch->dm_read && ch->dm_epoch == XT(epoch)()) {
        for (int i = 0; i < L; i++) if (ch->dm_on[i]) return 1;
        return 0;
    }
    int any = 0, no_rt = 0, part = 0, form = 0;
    for (int i = 0; i < L; i++) {
        ch->dm_on[i] = 0;
        if (!ch->rt[i]) { no_rt++; continue; }
        const int nres = XT(dev_table)(i, ch->dm_ent);
        if (nres < 0) { ch->dm_state = -1; return 0; }
        ch->dm_on[i] = nres == E && v4u_dm_layer(ch, i, ch->dm_ent);
        part += nres != E; form += nres == E && !ch->dm_on[i];
        any |= ch->dm_on[i];
        for (int e = 0; e < E; e++) memcpy(&ch->dm_tabh[(size_t)i * E + e], ch->dm_ent + (size_t)e * V4U_ENT, sizeof(CcExpert));
    }
    if (!cc_begin() || !cc_write(ch->dm_tab, 0, ch->dm_tabh, (size_t)L * E * sizeof(CcExpert)) || !cc_submit(1)) {
        ch->dm_state = -1; return 0;
    }
    ch->dm_epoch = XT(epoch)(); ch->dm_read = 1; ch->dm_reads++;
    if (ch->dm_reads == 1) {
        int nl = 0;
        for (int i = 0; i < L; i++) nl += ch->dm_on[i];
        fprintf(stderr, "[CUDA] deepseek_v4 chain: the routed experts of %d of %d layers in the frame (the tier holds them all on "
                        "the card; the hash-routed ones and COLI_CUDA_CHAIN_MOE=0: the host's step; %d without a router on the "
                        "card, %d with experts off it, %d in a form the frame does not take)\n", nl, L, no_rt, part, form);
    }
    return any;
}
/* the buffers, the routers and the table: 1 when a layer of this chunk may run its experts in the frame */
static int v4u_dmoe(V4UChain *ch, int rows) {
    const ColiDeepSeekV4Config *c = &ch->engine->config;
    const int L = ch->L, E = c->n_routed_experts, K = c->num_experts_per_tok;
    if (ch->dm_state < 0) return 0;
    if (ch->dm_state == 0) {
        ch->dm_state = -1;
        const char *env = getenv("COLI_CUDA_CHAIN_MOE");
        const int R = ch->rows > CC_MOE_FRAME_ROWS ? ch->rows : CC_MOE_FRAME_ROWS;
        if ((env && *env == '0') || !xt_cuda() || !cc_moe_ready() || !XT(ready)() || XT(devices)() > 1 ||
            (c->swiglu_limit > 0.0f && !(cc_ink2_caps() & CC_MOE_CLAMP)) || !(cc_ink2_caps() & CC_INK2_MOE_ROWS) ||
            E < 1 || E > CC_ROUTE_EMAX || K < 1 || K > CC_ROUTE_KMAX) return 0;
        const size_t nt = (size_t)L * E;
        ch->rt = (ColiCudaTensor **)calloc((size_t)L, sizeof *ch->rt);
        ch->dm_on = (unsigned char *)calloc((size_t)L, 1); ch->dm_fmt = (int *)calloc((size_t)L, sizeof(int));
        ch->dm_gs = (int *)calloc((size_t)L, sizeof(int)); ch->dm_fmtd = (int *)calloc((size_t)L, sizeof(int));
        ch->dm_ent = (uint32_t *)malloc((size_t)E * V4U_ENT * sizeof(uint32_t));
        ch->dm_tabh = (CcExpert *)calloc(nt, sizeof(CcExpert));
        float *bias = (float *)calloc(nt, sizeof(float));
        if (!ch->rt || !ch->dm_on || !ch->dm_fmt || !ch->dm_gs || !ch->dm_fmtd || !ch->dm_ent || !ch->dm_tabh || !bias) { free(bias); return 0; }
        int routers = 0;
        const int given = (cc_ink2_caps() & CC_ROUTE_GIVEN) != 0;
        ch->htab = (const int64_t **)calloc((size_t)L, sizeof *ch->htab);
        if (!ch->htab) { free(bias); return 0; }
        for (int i = 0; i < L; i++) {   /* the gate as the GGUF holds it; a hash layer's picks from its table, given to the router */
            const ColiDeepSeekV4LayerWeights *w = &ch->engine->dense_resident.layers[i];
            if (w->plan.uses_hash_router) {
                if (!given || !(ch->htab[i] = (const int64_t *)v4u_val(w, "ffn.gate.tid2eid"))) continue;
            }
            const float *b = (const float *)v4u_val(w, "ffn.gate.bias");
            if (b) memcpy(bias + (size_t)i * E, b, (size_t)E * sizeof(float));
            if ((ch->rt[i] = v4u_mat_own(w, "ffn.gate.weight"))) routers++;
        }
        int ok = routers > 0 && (ch->rbias = cc_buf(nt * sizeof(float), CC_DEV)) && cc_begin() &&
                 cc_write(ch->rbias, 0, bias, nt * sizeof(float)) && cc_submit(1);
        free(bias);
        ok = ok && (ch->dm_tab = cc_buf(nt * sizeof(CcExpert), CC_DEV)) &&
             (ch->dm_ids = cc_buf((size_t)L * R * K * sizeof(int), CC_DOWN)) &&
             (ch->dm_w = cc_buf((size_t)L * R * K * sizeof(float), CC_DEV)) &&
             (ch->dm_hid = cc_buf(cc_moe_hid_floats(R, K, ch->D, ch->I, E) * sizeof(float), CC_DEV)) &&
             (ch->dm_y = cc_buf((size_t)R * ch->D * sizeof(float), CC_DEV)) &&
             (ch->lg = cc_buf((size_t)R * E * sizeof(float), CC_DEV)) &&
             (ch->hids = cc_buf((size_t)L * R * K * sizeof(int), CC_DEV)) &&
             (ch->hids_h = (int *)malloc((size_t)R * K * sizeof(int)));
        if (!ok) {
            fprintf(stderr, "[CUDA] deepseek_v4 chain: no device memory or routers for the routed experts in the frame; the host's step\n");
            return 0;
        }
        ch->dm_rows = R;
        ch->dm_state = 1;
    }
    if (rows > ch->dm_rows) return 0;
    return v4u_dm_table(ch);
}
/* layer i's routes, routed and shared experts in the frame, and the FFN branch's join (v4u_join's, the routed rows
 * from the frame) */
static int v4u_dm_ffn(V4UChain *ch, V4uLayer *ly, int i, int nr) {
    const ColiDeepSeekV4Config *c = &ch->engine->config;
    const int D = ch->D, E = c->n_routed_experts, K = c->num_experts_per_tok, ko = i * ch->dm_rows * K;
    CcRoute rp = {nr, E, K, 2, 0, E, i * E, 1, ko, K, ko, K, 1, 1, 1, 1.f, c->routed_scaling_factor, 0.f};
    CcBuf *rb = ch->rbias;
    if (ch->htab[i]) { rp.b_off = ko; rp.has_bias = 0; rp.n_group = -1; rb = ch->hids; }   /* a hash layer: its picks given */
    CcMoe mp; memset(&mp, 0, sizeof mp);
    mp.S = nr; mp.K = K; mp.D = D; mp.I = ch->I; mp.fmt = ch->dm_fmt[i]; mp.gs = ch->dm_gs[i];
    mp.act = c->swiglu_limit > 0.0f ? 2 : 0; mp.act_a = c->swiglu_limit; mp.parts = 3;
    mp.t_off = i * E; mp.x_row = D; mp.i_off = ko; mp.i_row = K; mp.w_off = ko; mp.w_row = K; mp.y_row = D; mp.h_off = -1;
    mp.E = E; mp.fmt_d = ch->dm_fmtd[i];
    CcEw add = {CC_EW_ADD, nr * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_matmul(ch->rt[i], ch->nrm, 0, ch->lg, 0, nr) && cc_route(ch->lg, rb, ch->dm_ids, ch->dm_w, &rp) &&
           cc_moe(ch->dm_tab, ch->nrm, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp) && v4u_shared(ch, ly, nr) &&
           cc_ew(ch->br, ch->dm_y, ch->ds, NULL, NULL, &add) && v4u_bf16(ch->br, nr, D, 0, D) && v4u_post(ch, ch->hpf, nr);
}
/* after the frame: the tier's heat for the layers that ran in it */
static void v4u_dm_books(V4UChain *ch, int nr) {
    const int K = ch->engine->config.num_experts_per_tok;
    int any = 0;
    for (int i = 0; i < ch->L; i++) {
        if (!ch->dm_on[i]) continue;
        XT(dev_count)(i, nr, K, (const int *)cc_ptr(ch->dm_ids) + (size_t)i * ch->dm_rows * K);
        ch->dm_layers++; any = 1;
    }
    if (any) ch->dm_steps++;
}

/* Every layer for the n rows of streams in *state_ptr (positions start..), the streams after the
 * last layer into *state_ptr (swapped with *next_ptr, as the CPU's layer loop leaves them).
 * Returns the layers run (all of them); 0: not taken (nothing changed); -1: the MoE failed (error
 * set, as a CPU forward failing at that layer leaves the host state). */
static int v4u_forward(ColiV4Engine *engine, float **state_ptr, float **next_ptr,
                       ColiDeepSeekV4WindowAttentionState **attention, const ColiDeepSeekV4Config *config,
                       ColiExpertStore *experts, const int *tokens, int start, int n, int pool,
                       char *error, size_t error_size) {
    if (!attention || n < 1 || !v4u_wanted(engine) || !v4u_setup(engine)) return 0;
    /* beside the FP4 tier (backend_cuda_dsv4.cu) a prompt chunk keeps the engine's own path: its expert bank runs a
     * chunk's routed and shared experts together on the card, where this chain's host step would run the routed ones
     * through the per-expert union (DeepSeek V4 Flash REAP on a GB10, a 2.6K-token prompt: 116 s against 351) */
    if (g_v4u_ckpt && experts && experts->gpu && n > CC_MOE_FRAME_ROWS) return 0;
    V4UChain *ch = g_v4u;
    if (!ch->ok || ch->engine != engine) return 0;
    const ColiDeepSeekV4Config *c = config;
    const int L = ch->L, D = ch->D, HD = ch->HD, hd = ch->hd, rd = ch->rd, W = ch->W, E = start + n;
    int K = 0;   /* the compressed slots of a list row */
    for (int i = 0; i < L; i++) {
        const V4uLayer *ly = &ch->ly[i];
        const int k = ly->idx ? c->index_topk : ly->ratio > 0 ? E / ly->ratio : 0;
        if (k > K) K = k;
    }
    if (W + K > 3072) {
        if (!ch->told) fprintf(stderr, "[CUDA] deepseek_v4 chain: %d compressed rows at position %d pass the attention's "
                                       "3072 entries; the CPU runs the layers from here\n", K, E);
        ch->told = 1;
        return 0;
    }
    char err[256] = {0};
    for (int i = 0; i < L; i++)   /* the compressors and the indexer exist on the host */
        if (ch->ly[i].ratio > 0 &&
            coli_v4_window_attention_prepare(attention[i], &engine->dense_resident.layers[i], config, err, sizeof err))
            return 0;
    if (attention != ch->attn) { v4u_lower(0); ch->attn = attention; }
    if (start != ch->E) v4u_lower(start);
    for (int i = 0; i < L; i++) {   /* the host's state is where the forward starts */
        const V4uLayer *ly = &ch->ly[i];
        int cnt, keys;
        if (ly->ratio <= 0) continue;
        if (!v4u_read_count(attention[i], &cnt, &keys) || cnt != start / ly->ratio || (ly->idx && keys != start / 4)) {
            if (!ch->told) fprintf(stderr, "[CUDA] deepseek_v4 chain: layer %d holds %d compressed rows at position %d; "
                                           "the CPU runs this forward\n", i, cnt, start);
            ch->told = 1;
            return 0;
        }
    }
    const int LR = W + (K > 0 ? K : 1), rows = n < ch->rows ? n : ch->rows;
    int ok = v4u_grow_win(ch, rows) && v4u_scratch(ch, rows, E, LR);
    for (int i = 0; ok && i < L; i++) ok = v4u_cache(ch, &ch->ly[i], E / (ch->ly[i].ratio > 0 ? ch->ly[i].ratio : 1) + 1);
    /* what comes back at the end: the window rows, each layer's new compressed rows and keys, the
     * rings (a ring of ratio r without the overlap: the slots this forward wrote) */
    size_t pn = 0;
    const int q0 = E - W > start ? E - W : start, nq = E - q0;
    for (int i = 0; ok && i < L; i++) {
        V4uLayer *ly = &ch->ly[i];
        ly->pw = pn; pn += (size_t)nq * hd;
        if (ly->ratio <= 0) continue;
        const int r = ly->ratio;
        ly->pc = pn; pn += (size_t)(E / r - start / r) * hd;
        ly->q1 = E - r > start ? E - r : start;
        ly->ns = r == 4 ? ly->crows : E - ly->q1;
        ly->pr = pn; pn += (size_t)2 * ly->ns * ly->cproj;
        if (!ly->idx) continue;
        ly->pk = pn; pn += (size_t)(E / 4 - start / 4) * ch->ID;
        ly->pir = pn; pn += (size_t)2 * 8 * 2 * ch->ID;
    }
    ok = ok && v4u_res(&ch->pull, pn, CC_DOWN);
    float *cs = (float *)malloc((size_t)(2 * rows + ch->rmax) * rd * sizeof(float));
    int *wl = (int *)malloc((size_t)ch->nkind * rows * LR * sizeof(int));
    float *cos_ = (float *)malloc((size_t)rd / 2 * sizeof(float)), *sin_ = (float *)malloc((size_t)rd / 2 * sizeof(float));
    CcRegion *rgw = (CcRegion *)malloc((size_t)(nq > 0 ? nq : 1) * sizeof *rgw);
    CcRegion *rgr = (CcRegion *)malloc((size_t)2 * (ch->rmax + rows) * sizeof *rgr);
    if (!ok || !cs || !wl || !cos_ || !sin_ || !rgw || !rgr) {
        free(cs); free(wl); free(cos_); free(sin_); free(rgw); free(rgr);
        if (!ch->told) fprintf(stderr, "[CUDA] deepseek_v4 chain: device memory for %d rows at %d positions refused; the CPU runs "
                                       "this forward\n", rows, E);
        ch->told = 1;
        return 0;
    }
    static int ident = -1;
    if (ident < 0) { const char *e = getenv("V4_IDX_IDENTITY"); ident = e && *e == '1'; }
    float *state = *state_ptr, *next = *next_ptr;
    const int T0 = L - 3, taps = coli_v4_full_dspark_wanted;   /* DSpark's targets: the model's last three layers */
    for (int c0 = 0; c0 < n; c0 += rows) {
        const int nr = n - c0 < rows ? n - c0 : rows, pb = start + c0, last = c0 + nr == n;
        V4uFwd f = {start, n, pb, nr, 0, nr * rd, LR, 0};
        if (ident) for (int s = 0; s < nr && (pb + s + 1) / 4 <= c->index_topk; s++) f.s_ident = s + 1;
        /* this chunk's RoPE rows, the CPU's own tables: the window table from position pb, the compress
         * table (YaRN, compress_rope_theta) from pb - rmax + 1 */
        for (int s = 0; s < nr + ch->rmax - 1; s++)
            for (int t = 0; t < 2; t++) {
                if (t == 0 && s >= nr) continue;
                const int p = t == 0 ? pb + s : pb - ch->rmax + 1 + s;
                float *dst = cs + (t == 0 ? f.csW : f.csC) + (size_t)s * rd;
                if (p < 0 || coli_v4_rope_position(cos_, sin_, rd, p, t ? c->original_max_position_embeddings : 0,
                                                   t ? c->compress_rope_theta : c->rope_theta, c->rope_factor,
                                                   c->rope_beta_fast, c->rope_beta_slow)) {
                    memset(dst, 0, (size_t)rd * sizeof(float));
                    continue;
                }
                for (int k = 0; k < rd / 2; k++) { dst[2 * k] = cos_[k]; dst[2 * k + 1] = sin_[k]; }
            }
        /* each list kind's rows: the window (the last W positions a row reaches, oldest first, as
         * device ring rows), then the compressed rows: the indexer's top-k slots (written on the
         * card), or every row a layer of that ratio has made, in order */
        for (int k = 0; k < ch->nkind; k++)
            for (int s = 0; s < nr; s++) {
                const int p = pb + s;
                int *row = wl + ((size_t)k * nr + s) * LR;
                for (int j = 0; j < W; j++) { const int q = p - W + 1 + j; row[j] = q >= 0 ? q % ch->Wd : -1; }
                for (int j = W; j < LR; j++) {
                    const int g = j - W;
                    row[j] = k > 0 && g < (p + 1) / ch->kratio[k] ? ch->Wd + g : -1;
                }
            }
        const int dmoe = v4u_dmoe(ch, nr);   /* the table read (and uploaded) before the frame begins */
        if (!cc_begin() || !cc_write(ch->xs, 0, state + (size_t)c0 * HD, (size_t)nr * HD * sizeof(float)) ||
            !cc_write(ch->list, 0, wl, (size_t)ch->nkind * nr * LR * sizeof(int)) ||
            !cc_write(ch->cs, 0, cs, (size_t)(f.csC + (nr + ch->rmax - 1) * rd) * sizeof(float))) goto lost;
        if (dmoe)   /* the hash layers' picks for this chunk's tokens (coli_v4 routing's tid2eid) */
            for (int i = 0; i < L; i++) {
                if (!ch->dm_on[i] || !ch->htab[i]) continue;
                const int Kx = c->num_experts_per_tok;
                for (int r = 0; r < nr; r++) {
                    const int tk = tokens[c0 + r];
                    for (int k = 0; k < Kx; k++)
                        ch->hids_h[r * Kx + k] = tk >= 0 && tk < c->vocab_size ? (int)ch->htab[i][(size_t)tk * Kx + k] : -1;
                }
                if (!cc_write(ch->hids, (size_t)i * ch->dm_rows * Kx, ch->hids_h, (size_t)nr * Kx * sizeof(int))) goto lost;
            }
        if (c0 == 0) {   /* the card's copies made the host's, as the forward needs them */
            const int q_lo = start - W + 1 < 0 ? 0 : start - W + 1;
            for (int i = 0; ok && i < L; i++) {
                V4uLayer *ly = &ch->ly[i];
                ColiV4AttentionView v;
                if (coli_v4_attention_view(attention[i], &v)) goto lost;
                for (int q = q_lo; ok && q < start; q++)
                    if (q >= ch->win_valid || ch->slot_pos[q % ch->Wd] != q)   /* stale, or its row taken since */
                        ok = cc_write(ly->win, (size_t)(q % ch->Wd) * hd, v.kv + (size_t)(q % W) * hd, (size_t)hd * sizeof(float));
                if (ly->ratio <= 0) continue;
                const int t0 = ly->kv_valid, t1 = start / ly->ratio;
                if (ok && t1 > t0) ok = cc_write(ly->ckv, (size_t)t0 * hd, v.compressed + (size_t)t0 * hd, (size_t)(t1 - t0) * hd * sizeof(float));
                ColiV4CompressorView cv;
                const size_t rf = (size_t)ly->crows * ly->cproj;
                if (ok && !ly->ring_ok)
                    ok = !coli_v4_compressor_view(v.compressor, &cv) && cv.rows == ly->crows && cv.projection == ly->cproj &&
                         cc_write(ly->ring, 0, cv.kv, rf * sizeof(float)) && cc_write(ly->ring, rf, cv.score, rf * sizeof(float));
                if (!ly->idx) continue;
                ColiV4IndexerView iv;
                ok = ok && !coli_v4_indexer_view(v.indexer, &iv);
                const int k0 = ly->ik_valid, k1 = start / 4;
                if (ok && k1 > k0) ok = cc_write(ly->ikey, (size_t)k0 * ch->ID, iv.keys + (size_t)k0 * ch->ID, (size_t)(k1 - k0) * ch->ID * sizeof(float));
                const size_t ir = (size_t)8 * 2 * ch->ID;
                if (ok && !ly->iring_ok)
                    ok = !coli_v4_compressor_view(iv.compressor, &cv) && cv.rows == 8 && cv.projection == 2 * ch->ID &&
                         cc_write(ly->iring, 0, cv.kv, ir * sizeof(float)) && cc_write(ly->iring, ir, cv.score, ir * sizeof(float));
            }
            if (!ok) goto lost;
            for (int q = q_lo; q < start; q++) ch->slot_pos[q % ch->Wd] = q;
        }
        for (int s = 0; s < nr; s++) ch->slot_pos[(pb + s) % ch->Wd] = pb + s;   /* this chunk's rows go in below */
        int pending = 0;
        for (int i = 0; i < L && ok; i++) {
            V4uLayer *ly = &ch->ly[i];
            if (pending) {   /* the FFN branch of the layer before */
                ok = v4u_join(ch, nr);
                if (ok && taps && i - 1 >= T0) ok = cc_copy(ch->taps, (size_t)(i - 1 - T0) * nr * HD, ch->xs, 0, (size_t)nr * HD);
                pending = 0;
            }
            ok = ok && v4u_pre(ch, ly->fna, ly->o_hca, ch->hpa, ly->o_an, nr) && v4u_attention(ch, i, &f) &&
                 v4u_post(ch, ch->hpa, nr) && v4u_pre(ch, ly->fnf, ly->o_hcf, ch->hpf, ly->o_fn, nr);
            if (dmoe && ch->dm_on[i]) {   /* its routes and experts in the frame: no wait */
                ok = ok && v4u_dm_ffn(ch, ly, i, nr) &&
                     (!taps || i < T0 || cc_copy(ch->taps, (size_t)(i - T0) * nr * HD, ch->xs, 0, (size_t)nr * HD));
                continue;
            }
            ok = ok && cc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)nr * D) && cc_submit(0);   /* A1 */
            if (ok && xt_cuda()) XT(stream_prefetch)(i, nr);   /* the experts a big chunk will likely stream, while it runs */
            ok = ok && cc_finish();
            if (!ok) break;
            /* A2: the shared expert, while the host computes the routed experts */
            ok = cc_begin() && v4u_shared(ch, ly, nr) && cc_submit(0);
            if (!ok) break;
            const double t1 = spec_now();
            if (pool) coli_v4_expert_store_prefill_pool(experts, i);
            if (coli_v4_moe_routed(ch->host_routed, &engine->dense_resident.layers[i], config, experts,
                                   (const float *)cc_ptr(ch->h2d), tokens + c0, nr, error, error_size)) {
                if (pool) coli_v4_expert_store_prefill_pool(experts, -1);
                cc_finish();
                for (int k = 0; k < ch->Wd; k++) ch->slot_pos[k] = -1;   /* some layers wrote this chunk's rows */
                v4u_lower(start);
                free(cs); free(wl); free(cos_); free(sin_); free(rgw); free(rgr);
                return -1;
            }
            /* the host's rows for the join (A2 does not read them; the join before was A1's, waited for) */
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)nr * D * sizeof(float));
            ch->host_ms += (spec_now() - t1) * 1e3;
            ok = cc_begin();
            pending = 1;
        }
        if (ok && pending) {
            ok = v4u_join(ch, nr);
            if (ok && taps && L - 1 >= T0) ok = cc_copy(ch->taps, (size_t)(L - 1 - T0) * nr * HD, ch->xs, 0, (size_t)nr * HD);
        }
        ok = ok && cc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD);
        if (ok && last) {   /* what the host's state gets back */
            for (int i = 0; i < L && ok; i++) {
                V4uLayer *ly = &ch->ly[i];
                for (int q = q0; q < E; q++) rgw[q - q0] = (CcRegion){ly->pw + (size_t)(q - q0) * hd, (size_t)(q % ch->Wd) * hd, (size_t)hd};
                ok = nq <= 0 || cc_copy_regions(ch->pull, ly->win, rgw, nq);
                if (!ok || ly->ratio <= 0) continue;
                const int r = ly->ratio, g0 = start / r, np = E / r - g0;
                const size_t rf = (size_t)ly->crows * ly->cproj, cp = (size_t)ly->cproj;
                ok = np <= 0 || cc_copy(ch->pull, ly->pc, ly->ckv, (size_t)g0 * hd, (size_t)np * hd);
                if (ok && r == 4) ok = cc_copy(ch->pull, ly->pr, ly->ring, 0, 2 * rf);
                else if (ok) {
                    for (int j = 0; j < ly->ns; j++) {
                        const size_t slot = (size_t)((ly->q1 + j) % r);
                        rgr[2 * j] = (CcRegion){ly->pr + j * cp, slot * cp, cp};
                        rgr[2 * j + 1] = (CcRegion){ly->pr + ((size_t)ly->ns + j) * cp, rf + slot * cp, cp};
                    }
                    ok = ly->ns <= 0 || cc_copy_regions(ch->pull, ly->ring, rgr, 2 * ly->ns);
                }
                if (!ok || !ly->idx) continue;
                const int k0 = start / 4, nk = E / 4 - k0;
                ok = (nk <= 0 || cc_copy(ch->pull, ly->pk, ly->ikey, (size_t)k0 * ch->ID, (size_t)nk * ch->ID)) &&
                     cc_copy(ch->pull, ly->pir, ly->iring, 0, (size_t)2 * 8 * 2 * ch->ID);
            }
        }
        ok = ok && cc_submit(1);
        if (!ok) goto lost;
        if (dmoe) v4u_dm_books(ch, nr);
        memcpy(next + (size_t)c0 * HD, cc_ptr(ch->xd), (size_t)nr * HD * sizeof(float));
        if (taps) {
            const float *tp = (const float *)cc_ptr(ch->taps);
            for (int t = T0 > 0 ? T0 : 0; t < L; t++)
                for (int s = 0; s < nr; s++) v4_mainh_tap(c, t, tp + ((size_t)(t - T0) * nr + s) * HD, (int64_t)pb + s);
        }
    }
    if (pool) coli_v4_expert_store_prefill_pool(experts, -1);
    {   /* every chunk is through: the host's state as the CPU would have left it */
        const float *pl = (const float *)cc_ptr(ch->pull);
        for (int i = 0; i < L; i++) {
            V4uLayer *ly = &ch->ly[i];
            ColiV4AttentionView v;
            coli_v4_attention_view(attention[i], &v);
            for (int q = q0; q < E; q++) memcpy(v.kv + (size_t)(q % W) * hd, pl + ly->pw + (size_t)(q - q0) * hd, (size_t)hd * sizeof(float));
            if (ly->ratio <= 0) continue;
            const int r = ly->ratio, g0 = start / r, np = E / r - g0;
            if (coli_v4_attention_reserve(attention[i], E / r)) goto host_oom;
            coli_v4_attention_view(attention[i], &v);
            if (np > 0) memcpy(v.compressed + (size_t)g0 * hd, pl + ly->pc, (size_t)np * hd * sizeof(float));
            coli_v4_attention_set_count(attention[i], E / r);
            ColiV4CompressorView cv;
            coli_v4_compressor_view(v.compressor, &cv);
            const size_t rf = (size_t)ly->crows * ly->cproj, cp = (size_t)ly->cproj;
            if (r == 4) {
                memcpy(cv.kv, pl + ly->pr, rf * sizeof(float));
                memcpy(cv.score, pl + ly->pr + rf, rf * sizeof(float));
            } else for (int j = 0; j < ly->ns; j++) {
                const size_t slot = (size_t)((ly->q1 + j) % r);
                memcpy(cv.kv + slot * cp, pl + ly->pr + j * cp, cp * sizeof(float));
                memcpy(cv.score + slot * cp, pl + ly->pr + ((size_t)ly->ns + j) * cp, cp * sizeof(float));
            }
            if (!ly->idx) continue;
            ColiV4IndexerView iv;
            const int k0 = start / 4, nk = E / 4 - k0;
            if (coli_v4_indexer_reserve(v.indexer, E / 4)) goto host_oom;
            coli_v4_indexer_view(v.indexer, &iv);
            if (nk > 0) memcpy(iv.keys + (size_t)k0 * ch->ID, pl + ly->pk, (size_t)nk * ch->ID * sizeof(float));
            coli_v4_indexer_set_count(v.indexer, E / 4);
            coli_v4_compressor_view(iv.compressor, &cv);
            const size_t ir = (size_t)8 * 2 * ch->ID;
            memcpy(cv.kv, pl + ly->pir, ir * sizeof(float));
            memcpy(cv.score, pl + ly->pir + ir, ir * sizeof(float));
        }
        ch->win_valid = E; ch->E = E;
        for (int i = 0; i < L; i++) {
            V4uLayer *ly = &ch->ly[i];
            if (ly->ratio > 0) { ly->kv_valid = E / ly->ratio; ly->ring_ok = 1; }
            if (ly->idx) { ly->ik_valid = E / 4; ly->iring_ok = 1; }
        }
    }
    *state_ptr = next; *next_ptr = state;
    free(cs); free(wl); free(cos_); free(sin_); free(rgw); free(rgr);
    ch->forwards++;
    return L;
host_oom:   /* the host state half written: as a failed CPU forward leaves it, an error */
    free(cs); free(wl); free(cos_); free(sin_); free(rgw); free(rgr);
    v4u_lower(0);
    if (error && error_size) snprintf(error, error_size, "out of memory writing the chained forward's state back");
    return -1;
lost:   /* a frame failed: the chain goes off, the CPU runs this forward again from its input */
    free(cs); free(wl); free(cos_); free(sin_); free(rgw); free(rgr);
    if (pool) coli_v4_expert_store_prefill_pool(experts, -1);
    for (int k = 0; k < ch->Wd; k++) ch->slot_pos[k] = -1;
    v4u_lower(0);
    v4u_drop(ch, "a frame failed");
    return 0;
}
/* At the CUDA tier's start, before it sizes its budget (v4_cu_open): the head's device copy (the resident one
 * head_scores_ggml multiplies; uploaded at its first use, after the tier had filled the card, it found no room and
 * the CPU read its 298 MB a token, V4 Flash UD-IQ1_S's Q4_K) and, with the chain wanted, its matrices and state, so
 * that the tier sizes from what they leave. */
/* the bytes of a GGUF block matrix's arena slot (cu_dense.h's cud_bytes at its base type), 0 for a float one */
static size_t v4u_slot(int type, int O, int I) {
    const int b = gq_r16_base(type), f = 100 + (b >= 0 ? b : type);
    return cud_float(f) ? 0 : cud_arena_slot(cud_bytes(f, O, I, 0));
}
/* the arena for the chain's block matrices and the head (cud_arena_open): their slots, as v4u_setup takes them */
static size_t v4u_arena_bytes(ColiV4Engine *engine, const ColiSafetensorsTensor *head) {
    const char *const *mats = g_v4u_mats;   /* the hc mixes in it are floats: no slot */
    const size_t nmats = sizeof g_v4u_mats / sizeof *g_v4u_mats;
    const ColiDeepSeekV4Config *c = &engine->config;
    size_t n = 0;
    for (int i = 0; i < c->num_hidden_layers && i < COLI_V4_MAX_LAYERS; i++) {
        if (!engine->dense_resident.ready[i]) return 0;
        const ColiDeepSeekV4LayerWeights *w = &engine->dense_resident.layers[i];
        for (size_t k = 0; k < nmats; k++) {
            char name[COLI_V4_MAX_TENSOR_NAME];
            const ColiDeepSeekV4TensorSpec *ws = NULL;
            snprintf(name, sizeof name, "layers.%d.%s", i, mats[k]);
            if (!coli_v4_layer_data(w, name, &ws) || !ws || ws->rank != 2 || !st_is_ggml(ws->dtype)) continue;
            const int type = st_ggml_type(ws->dtype), O = (int)ws->shape[0], I = (int)ws->shape[1];
            const int wo = !strcmp(mats[k], "attn.wo_a.weight"), og = c->o_groups > 0 ? c->o_groups : 1;
            n += wo ? (size_t)og * v4u_slot(type, O / og, I) : v4u_slot(type, O, I);
        }
    }
    if (head && st_is_ggml(head->dtype)) n += v4u_slot(st_ggml_type(head->dtype), c->vocab_size, c->hidden_size);
    return n;
}
static void v4u_preload(ColiV4Engine *engine) {
    const ColiSafetensorsIndex *index = engine ? engine->target_index : NULL;
    const ColiSafetensorsTensor *head = index ? coli_st_find(index, "head.weight") : NULL;
    {   /* the arena for the block matrices about to go up (the chain's, the head) */
        const size_t want = v4u_wanted(engine) ? v4u_arena_bytes(engine, head) : 0;
        const int fits = want && g_cud.used + want <= g_cud.budget + (g_cud.budget >> 3), opened = fits && cud_arena_open(want);
        fprintf(stderr, "[CUDA] deepseek_v4: the dense matrices in one block of %.2f GiB: %s\n", want / 1073741824.0,
                opened ? "on the card" : !want ? "nothing to place" : !fits ? "past the dense budget" : "refused, a block a matrix");
    }
    if (head && st_is_ggml(head->dtype)) {
        const int type = st_ggml_type(head->dtype), d = engine->config.hidden_size, vocab = engine->config.vocab_size;
        const int64_t rb = gq_row_bytes(type, d);
        const void *resident = rb > 0 && head->nbytes == rb * (int64_t)vocab
            ? coli_v4_head_cache_data(engine, coli_st_tensor_shard(index, head), (uint64_t)head->off, (size_t)head->nbytes) : NULL;
        ColiCudaTensor *t = resident ? cud_tensor(resident, 100 + type, vocab, d) : NULL;
        fprintf(stderr, "[CUDA] deepseek_v4: the head (%s, %.0f MiB) %s\n", gq_type_name(type), head->nbytes / 1048576.0,
                t ? "on the card before the tier sizes itself" : resident ? "stays on the CPU: the card did not take it" :
                "stays on the CPU: no resident copy");
    }
    if (v4u_wanted(engine)) v4u_setup(engine);
}
static void v4u_close(void) {
    V4UChain *ch = g_v4u;
    if (!ch) return;
    if (ch->forwards)
        fprintf(stderr, "[CUDA] deepseek_v4 chain: %llu forwards, %.1f ms of routed experts on the host, %llu chunks with %llu layers' "
                        "routed experts in the frame\n", ch->forwards, ch->host_ms, ch->dm_steps, ch->dm_layers);
    if (ch->ok && !cc_lost()) cc_finish();
    for (int k = 0; k < g_v4u_nown; k++) coli_cuda_tensor_free(g_v4u_own[k]);
    free(g_v4u_own);
    g_v4u_own = NULL; g_v4u_nown = g_v4u_cown = 0; g_v4u_own_bytes = 0;
}
/* A checkpoint's chain (g_v4u_ckpt), when the engine opens: the backend's device for the chain's own copies and its
 * E4M3 table (fmt 8 decodes through it: the CPU's coli_e4m3fn_decode, value for value). Its routed experts stay where the
 * engine put them (the FP4 tier on this card, or the CPU); a GGUF takes the CUDA tier's chain instead (v4_cu_open). */
float coli_e4m3fn_decode(uint8_t value);
static void v4u_ckpt_open(const ColiV4Engine *engine) {
    const char *e = getenv("COLI_CUDA_V4_CHAIN");
    if ((e && *e == '0') || !engine || coli_v4_index_gguf(engine->target_index) || !engine->runtime.dense_resident ||
        !cc_available() || !cc_dsv4r_ready()) return;
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) { fprintf(stderr, "[CUDA] deepseek_v4 chain: no CUDA device for the chain\n"); return; }
    float lut[256];
    for (int k = 0; k < 256; k++) lut[k] = coli_e4m3fn_decode((uint8_t)k);
    if (!coli_cuda_fp8_set_lut(lut)) { fprintf(stderr, "[CUDA] deepseek_v4 chain: the E4M3 table did not reach the card\n"); return; }
    g_cud.dev = coli_cuda_device_at(0);
    setenv("COLI_CUDA_F8_TILES", "1", 0);   /* a prompt chunk's fp8 matrices on the f16 tiles (backend_cuda.cu) */
    g_v4u_ckpt = 1;
}
#endif
