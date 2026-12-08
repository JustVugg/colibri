/* glm53_chain.h -- GLM-5.3 Flash's layers as a dense chain on the Vulkan device
 * (vk_chain.h). Included once by glm53.c in a COLI_VULKAN build, after run_layers, the
 * CPU forward it stands in for; COLI_VK_CHAIN decides (coli_vk_chain_decide, this
 * engine's integrated GPU default COLI_VK_CHAIN_UNMEASURED: off, not measured on a
 * GLM-5.3 checkpoint).
 *
 * The residual is hc_mult streams per position (mHC). What runs where, per layer, for
 * one block of rows (decode: one row):
 *   device, frame A1: the previous layer's FFN branch joins the streams (the routed sum
 *     from the host plus the shared expert, then mHC's write back); the attention site:
 *     mHC's mix (hc_fn, the split with Sinkhorn, the collapse), the input RMSNorm, then
 *     the KDA layer (the q/k/v, decay, beta and gate projections, the short convolution
 *     with its window, the delta rule with its state, the output norm and gate, o) or the
 *     MLA layer (vkc_mla_qkv, the k-pooled indexer: index keys with their LayerNorm, the
 *     pool gates, each completed pool's key, every row's pools; vkc_mla_attn over the
 *     selection), mHC's write back; the FFN site's mix, collapse and post-attention
 *     RMSNorm, and on a dense layer its MLP (clamped SwiGLU) and write back with no host
 *     step. Then the frame is waited for.
 *   host: the router and the routed experts (ffn_layer without the shared expert: the
 *     expert tier's batch and the CPU's share), the new MLA rows into the host's cache.
 *   device, frame A2 (not waited for): the shared expert (clamped SwiGLU).
 * The final streams come back to the host, which collapses them and runs the final norm
 * and the head as before.
 *
 * State and who owns it (one session at a time, `owner`):
 *   - the MLA caches (latent, index keys, pool gates): the host's stay canonical (every
 *     step copies its new rows back); the device mirrors them behind a watermark that
 *     every host write lowers (a CPU forward of the session, a pin restore rewinding
 *     `filled`); the pools' keys have a watermark of their own.
 *   - the KDA state and convolution windows: on the device while the chain runs (too
 *     large to copy per token). `where` says which side holds the newest copy; the host's
 *     is brought back before anything reads it there (a pin, a state capture, a CPU
 *     forward of the session, another session taking the device) and pushed up after
 *     anything writes it there (a restored pin or state).
 * Past the device's budget (vk_kvsplit.h) each MLA layer keeps only some blocks of its
 * latent rows on the device: the window of the newest, and the blocks the k-pooled
 * selection reads most. The attention core runs over those on the device and over the
 * rest on the CPU (from the host's canonical cache) at once, merged through the softmax
 * statistics; the index keys, pool gates and pooled keys, which every row scores, stay
 * whole.
 * A device lost while the device holds the newest KDA state: the state is rebuilt on the
 * CPU from the input rows of the positions since the host's copy was last current (the
 * chain keeps them: the embedding rows, or the vision tower's), the forward runs again on
 * the CPU and the CPU runs from there. COLI_VK_CHAIN_FAULT=n fakes the loss at the n-th
 * frame.
 *
 * The chain declines (the CPU path runs, the state synced first) for a layer range (a
 * segment), a session above the device's limits, and matrices or a geometry its shaders
 * do not take (kv_lora above 1024, qk_rope above 0 is not GLM-5.3's and is declined too,
 * a KDA head above 256 key or 128 value floats, an indexer above 64 heads, 4096 query
 * floats or k-pooling below 2).
 *
 * A partial chain (vk_chain.h, vkc_fit; docs/vulkan.md, "A partial chain"): when the
 * device's free memory does not hold every layer, the chain takes layers 0..N-1 and the
 * CPU runs N..L-1, the final collapse, norm and head (the head stays on the host unless
 * the whole chain and the head fit). N is decided at load, once the device is open and
 * before the expert cache and the tier size themselves (g53c_start, from
 * model_load_range); with COLI_VK_DENSE_HOST only the N layers give their host copies
 * back, each once all of it reached the device. A forward runs every chunk of its rows
 * through the N device layers, then run_layers goes on from layer N with the hc_mult
 * streams (H x D floats a row, once per chunk). The KDA state and windows on the device,
 * the MLA mirror, its watermarks and the KV split cover the N layers; the CPU layers'
 * state is the host's alone, so a lost device rebuilds the device layers' KDA state
 * only.
 *
 * Layers on two devices (docs/vulkan.md, "Layers on two devices"): with COLI_VK_DEV2 a
 * second chain takes the layers after the primary's on that device (its own fit from
 * layer N, COLI_VK_CHAIN_LAYERS2); a forward runs the streams through the primary's
 * layers, then through these, and the CPU runs what is left. The head stays on the host.
 * Both chains' KDA state moves together (the host's copy current for both, or for
 * neither): the second device's is read back first, so a read that fails leaves the
 * primary's untouched; the primary's record of input rows rebuilds both. Losing either
 * device turns both off. */
#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the KV for the whole context at once */
#include "vk_chain.h"
#include "vk_kvsplit.h"
#include "kv16.h"           /* kv16_pack: the host's latent rows rounded into a float16 mirror */

#define G53C_HOST 0
#define G53C_DEV  1
#define G53C_BOTH 2

typedef struct {
    int ok, failed, rows, cap, pcap;
    int lo, d;                                /* its layers start at lo, on device d (vkc_device) */
    int n;                                    /* layers on the device: lo..lo+n-1 (the rest run elsewhere) */
    const GSession *owner;
    int where;                                /* G53C_HOST / DEV / BOTH for owner's KDA state */
    VkcBuf *prm;
    size_t *o_in, *o_post, *o_hca, *o_hcf, *o_qn, *o_kn, *o_ikw, *o_ikb, *o_ape, *o_conv, *o_kda;
    ColiVkTensor **fna, **fnf;                /* the mHC mix matrices, f32 */
    VkcMla *mla;
    VkcMlaCache *kv; VkcBuf **ik, **ig, **pk, **win, **st;
    int *kv_valid, *pool_valid;
    int *ik_base, icap;                       /* the index keys' and gates' window (g53c_icap): its first position, rows */
    int *mla_ord, n_mla, dev_rows;            /* the MLA layers' order; device latent rows a layer */
    int lat16;                                /* the latent mirror in float16 (g53c_lat16_want, the whole mirror) */
    uint16_t *lat16_up; size_t lat16_cap;     /* a host row block rounded before its upload */
    VkcKvSplit ks;                            /* the split past the device's budget (ks.on) */
    VkcMlaCache kvtmp;                        /* the split: a step's new rows before their slots */
    VkcMlaScratch sc;
    VkcBuf *xs, *xn, *col, *nrm, *br, *mix, *hp, *gs, *us, *hs, *ds, *qkv3, *cm, *kf, *kb, *kg, *klow, *ky;
    VkcBuf *ikd, *iq, *ihw, *igd, *isc, *sel;
    VkcBuf *h2d, *kvd, *xd, *routed;
    size_t kvd_layer;
    float *host_routed;
    /* the input rows since the host's KDA state was last current: [rec_base, rec_base + rec_len)
     * (the primary's: they rebuild both chains' layers) */
    float *rec; int rec_base, rec_len, rec_cap, rec_ok;
    unsigned long long forwards;
    double host_ms;
    /* KV_SLOTS > 1 (glm53.c's serve_mux): a place a session, its KDA states and windows and its MLA mirrors on the
     * device (g53c_place_*); pl_cur the place the chain's arrays are now (the owner's) */
    struct G53cPlace *pl; int npl, pl_cur, pl_full, pl_off;
    unsigned long long pl_clock, pl_handed, pl_switches;
} G53Chain;
typedef struct G53cPlace {
    const GSession *s; unsigned long long used;
    VkcMlaCache *kv; VkcBuf **ik, **ig, **pk, **win, **st;
    int *kv_valid, *pool_valid, *ik_base, where;
    float *rec; int rec_base, rec_len, rec_cap, rec_ok;
} G53cPlace;

static G53Chain *g_g53c;
static int g_vk_chain = 0;
static int g_g53c_inited = 0;
static VkcFit g_g53c_fit;                     /* how many layers the device holds (vkc_fit), when g_g53c_fitted */
static int g_g53c_fitted;
static size_t g_g53c_lazy;                    /* what the chain allocates at its first forward: one chunk's
                                               * scratch and the N layers' MLA caches at their first size */
static size_t *g_g53c_mir;                    /* each layer's MLA caches at their first size */
static size_t g_g53c_mir_sum;                 /* the placed layers' (coli_kv_plan: the tier keeps them free) */
/* the second device's chain (layers g_g53c_fit.n..), its fit; g_g53c_dev: the device
 * g53c_tensor uploads a new matrix to */
static G53Chain *g_g53c2;
static VkcFit g_g53c_fit2;
static int g_g53c_fit2_on, g_g53c_dev;
static G53Chain *g53c_of(int d) { return d ? g_g53c2 : g_g53c; }
static const char *g53c_name(const G53Chain *ch) { return ch && ch->d ? "glm53 dev2" : "glm53"; }

/* A GGUF matrix's device format: its blocks as the file has them (100 + the ggml type; the
 * CPU's rows interleaved by 16 go back to the file's), where the backend has a block form
 * for that type; -1 none. */
static int g53c_gq_fmt(const Mat *w) {
    if (w->fmt != G53_GGML || !w->q4 || w->rows < 1 || w->columns < 1) return -1;
    const int b = gq_r16_base(w->gs), t = b >= 0 ? b : w->gs, be = coli_vk_block_elems(100 + t);
    if (b >= 0 && w->rows % 16) return -1;   /* gq_r16_unpack gives whole groups back */
    if (w->vk_hgemv) return 10;              /* the MLA's per-head matrices: dequantized, as floats */
    return be > 0 && w->columns % be == 0 ? 100 + t : -1;
}
/* A Mat's device copy (the per-matrix path's own, where it made one); f32 as bf16 or f16 where
 * that holds it exactly, else fmt 10; a GGUF's blocks as the file has them. The second
 * device's layers hold theirs there (g_g53c_dev at setup). */
static ColiVkTensor *g53c_tensor(const Mat *wc) {
    Mat *w = (Mat *)wc;
    if (w->vk) return (ColiVkTensor *)w->vk;
    int fmt; const void *p;
    switch (w->fmt) {
    case 0:
        if (!w->f || w->rows < 1 || w->columns < 1) return NULL;
        return coli_vk_tensor_ensure_f32((ColiVkTensor **)&w->vk, w->f, w->columns, w->rows, g_g53c_dev) ? (ColiVkTensor *)w->vk : NULL;
    case 1: fmt = 1; p = w->q8; break;
    case 4: if (w->gs < 8 || w->gs % 8) return NULL; fmt = 4; p = w->q4; break;
    case G53_GGML: {
        int f = g53c_gq_fmt(w);
        if (f < 0) return NULL;
        const int b = gq_r16_base(w->gs), t = b >= 0 ? b : w->gs;
        uint8_t *rows = NULL;   /* rows interleaved by 16 for the CPU: the file's back */
        if (b >= 0) {
            if (!(rows = malloc((size_t)gq_row_bytes(t, w->columns) * (size_t)w->rows))) return NULL;
            gq_r16_unpack(w->gs, rows, w->q4, w->rows, w->columns);
        }
        if (f == 10) {   /* dequantized: the floats the CPU's rows hold */
            const uint8_t *src = rows ? rows : w->q4;
            const int64_t rb = gq_row_bytes(t, w->columns);
            float *fl = malloc((size_t)w->rows * (size_t)w->columns * sizeof(float));
            if (!fl) { free(rows); return NULL; }
            for (int r = 0; r < w->rows; r++) gq_dequant_row(t, src + (int64_t)r * rb, fl + (size_t)r * w->columns, w->columns);
            free(rows);
            int ok = coli_vk_tensor_ensure_f32((ColiVkTensor **)&w->vk, fl, w->columns, w->rows, g_g53c_dev);
            free(fl);
            return ok ? (ColiVkTensor *)w->vk : NULL;
        }
        const void *src = rows ? (const void *)rows : (const void *)w->q4;
        int ok = g_g53c_dev ? coli_vk_tensor_ensure2((ColiVkTensor **)&w->vk, src, NULL, f, w->columns, w->rows, 0)
                            : coli_vk_tensor_ensure((ColiVkTensor **)&w->vk, src, NULL, f, w->columns, w->rows, 0);
        free(rows);
        return ok ? (ColiVkTensor *)w->vk : NULL;
    }
    default: return NULL;
    }
    if (!p || w->rows < 1 || w->columns < 1) return NULL;
    const float *sc = w->s;
    int gs = w->fmt == 4 ? w->gs : 0;
    return (g_g53c_dev ? coli_vk_tensor_ensure2((ColiVkTensor **)&w->vk, p, sc, fmt, w->columns, w->rows, gs)
                       : coli_vk_tensor_ensure((ColiVkTensor **)&w->vk, p, sc, fmt, w->columns, w->rows, gs)) ? (ColiVkTensor *)w->vk : NULL;
}

/* ---- the KDA state between the host and the device --------------------------------- */
/* (each covers both chains: the second device's first, see the top) */
static void g53c_rec_reset(G53Chain *ch, int base) { ch->rec_base = base; ch->rec_len = 0; ch->rec_ok = 1; }

/* ---- several sessions at once (KV_SLOTS > 1, serve_mux) ------------------------------------------
 * A place a session on the device: its KDA layers' states and windows, its MLA layers' latent mirrors, index keys,
 * pool gates and pooled keys, their watermarks, and the input rows since the host's copy of its KDA state was
 * current (g53c_recover rebuilds a place's from them). The chain's own arrays are the place of the session it runs
 * now (its owner); another session's step loads that one's place (pointers, not copies), so a decode step of each
 * conversation in turn reads and writes the device and the host only for its own rows. Places only for a whole
 * chain on one device with the mirrors planned whole (COLI_KV_PLAN, no split); otherwise the owner hands over as
 * before (the host's copy current, the next one's rows up from the host). */
static int g53c_places_want(const G53Chain *ch) {
    return g_g53_mux && ch && ch->ok && !ch->failed && !ch->pl_off && !g_g53c2 && !ch->ks.on && coli_kv_plan() && ch->cap > 0;
}
static void g53c_place_save(G53Chain *ch) {
    if (!ch->pl || ch->pl_cur < 0) return;
    G53cPlace *p = &ch->pl[ch->pl_cur];
    p->s = ch->owner; p->kv = ch->kv; p->ik = ch->ik; p->ig = ch->ig; p->pk = ch->pk; p->win = ch->win; p->st = ch->st;
    p->kv_valid = ch->kv_valid; p->pool_valid = ch->pool_valid; p->ik_base = ch->ik_base; p->where = ch->where;
    p->rec = ch->rec; p->rec_base = ch->rec_base; p->rec_len = ch->rec_len; p->rec_cap = ch->rec_cap; p->rec_ok = ch->rec_ok;
}
static void g53c_place_load(G53Chain *ch, int k) {
    G53cPlace *p = &ch->pl[k];
    ch->owner = p->s; ch->kv = p->kv; ch->ik = p->ik; ch->ig = p->ig; ch->pk = p->pk; ch->win = p->win; ch->st = p->st;
    ch->kv_valid = p->kv_valid; ch->pool_valid = p->pool_valid; ch->ik_base = p->ik_base; ch->where = p->where;
    ch->rec = p->rec; ch->rec_base = p->rec_base; ch->rec_len = p->rec_len; ch->rec_cap = p->rec_cap; ch->rec_ok = p->rec_ok;
    ch->pl_cur = k;
}
/* the place of s (k), -1 none; the chain's own when s is its owner */
static int g53c_place_of(const G53Chain *ch, const GSession *s) {
    if (!ch || !ch->pl || !s) return -1;
    for (int k = 0; k < ch->npl; k++) if (k != ch->pl_cur && ch->pl[k].s == s) return k;
    return ch->owner == s ? ch->pl_cur : -1;
}
static size_t g53c_place_bytes(const G53Chain *ch, const GModel *m) {
    const Cfg *c = &m->c; size_t b = 0;
    for (int i = ch->lo; i < ch->lo + ch->n; i++)
        b += c->is_full[i] ? (size_t)ch->dev_rows * c->kv_lora * (ch->lat16 ? 2 : 4) + 2 * (size_t)ch->icap * c->index_hd * 4 +
                             ((size_t)ch->cap / c->index_kpool + 1) * c->index_hd * 4
                           : (size_t)3 * c->kda_proj * c->conv_k * 4 + (size_t)c->kda_heads * c->kda_hd * c->kda_hd * 4;
    return b;
}
static void g53c_place_free(G53Chain *ch, G53cPlace *p) {
    for (int i = 0; i < ch->lo + ch->n; i++) {
        if (p->kv) vkc_free(p->kv[i].lat);
        if (p->ik) vkc_free(p->ik[i]);
        if (p->ig) vkc_free(p->ig[i]);
        if (p->pk) vkc_free(p->pk[i]);
        if (p->win) vkc_free(p->win[i]);
        if (p->st) vkc_free(p->st[i]);
    }
    free(p->kv); free(p->ik); free(p->ig); free(p->pk); free(p->win); free(p->st); free(p->kv_valid); free(p->pool_valid);
    free(p->ik_base);
    free(p->rec);
    memset(p, 0, sizeof *p);
}
/* one more place, when the device has its room; -1 none */
static int g53c_place_new(G53Chain *ch, const GModel *m) {
    const Cfg *c = &m->c; const int L = ch->lo + ch->n, ID = c->index_hd, pool = c->index_kpool;
    if (ch->pl_full || ch->npl >= g_n_slots || (g_g53_places_plan > 0 && ch->npl >= g_g53_places_plan)) return -1;
    const size_t need = g53c_place_bytes(ch, m), fr = vkc_dev_avail();
    G53cPlace p = {0};
    p.where = G53C_HOST;
    /* a place the plan kept room for leaves 64 MiB free; one past a plan, 512 */
    int ok = need + ((size_t)(g_g53_places_plan > 0 ? 64 : 512) << 20) <= fr;
    if (ok) {
        p.kv = calloc((size_t)L, sizeof *p.kv); p.ik = calloc((size_t)L, sizeof *p.ik); p.ig = calloc((size_t)L, sizeof *p.ig);
        p.pk = calloc((size_t)L, sizeof *p.pk); p.win = calloc((size_t)L, sizeof *p.win); p.st = calloc((size_t)L, sizeof *p.st);
        p.kv_valid = calloc((size_t)L, sizeof(int)); p.pool_valid = calloc((size_t)L, sizeof(int));
        p.ik_base = calloc((size_t)L, sizeof(int));
        ok = p.kv && p.ik && p.ig && p.pk && p.win && p.st && p.kv_valid && p.pool_valid && p.ik_base;
    }
    for (int i = ch->lo; i < L && ok; i++) {
        if (c->is_full[i]) {
            /* the chain's latent element (float16 with COLI_VK_KV16): a place's rows go up and are read as its own */
            p.kv[i].lat = vkc_buf((size_t)ch->dev_rows * c->kv_lora * (ch->lat16 ? 2 : sizeof(float)), VKC_DEV);
            p.kv[i].cap = ch->dev_rows; p.kv[i].h = ch->lat16;
            p.ik[i] = vkc_buf((size_t)ch->icap * ID * sizeof(float), VKC_DEV);
            p.ig[i] = vkc_buf((size_t)ch->icap * ID * sizeof(float), VKC_DEV);
            p.pk[i] = vkc_buf((size_t)(ch->cap / pool + 1) * ID * sizeof(float), VKC_DEV);
            ok = p.kv[i].lat && p.ik[i] && p.ig[i] && p.pk[i];
        } else {
            p.win[i] = vkc_buf((size_t)3 * c->kda_proj * c->conv_k * sizeof(float), VKC_DEV);
            p.st[i] = vkc_buf((size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float), VKC_DEV);
            ok = p.win[i] && p.st[i];
        }
    }
    if (ok) { ch->pl[ch->npl] = p; return ch->npl++; }
    g53c_place_free(ch, &p);
    ch->pl_full = 1;
    fprintf(stderr, "[VK] glm53 chain: %d session%s state on the device (one more takes %.2f GiB, %.2f GiB free); the "
                    "others hand a place over\n", ch->npl, ch->npl == 1 ? "'s" : "s'", need / 1073741824.0, fr / 1073741824.0);
    return -1;
}
static void g53c_places_report(void) {
    G53Chain *ch = g_g53c;
    if (!ch || !ch->pl) return;
    int held = 0; for (int k = 0; k < ch->npl; k++) held += ch->pl[k].s != NULL || k == ch->pl_cur;
    fprintf(stderr, "[VK] glm53 chain: KV_SLOTS=%d: %d sessions' state on the device (%d places), %llu switches between them, "
                    "%llu handed over\n", g_n_slots, held, ch->npl, ch->pl_switches, ch->pl_handed);
}
static int g53c_sync_one(const GModel *m, const GSession *s, G53Chain *ch);
/* s takes the device: its place's arrays the chain's; a new one when it has none, else the place used longest ago
 * (its session's state read back to the host first: it is taken up from there when it comes back) */
static int g53c_place_enter(G53Chain *ch, const GModel *m, const GSession *s) {
    if (!ch->pl) {
        if (!(ch->pl = calloc((size_t)g_n_slots, sizeof *ch->pl))) return 0;
        ch->npl = 1; ch->pl_cur = 0;
        g53c_place_save(ch);   /* the chain's own arrays: the first place, its owner's */
        fprintf(stderr, "[VK] glm53 chain: KV_SLOTS=%d: each session's state on the device while there is room (%.2f GiB a "
                        "session at %d positions), a decode step of each in turn\n", g_n_slots, g53c_place_bytes(ch, m) / 1073741824.0, ch->cap);
    }
    ch->pl_clock++;
    int k = g53c_place_of(ch, s);
    if (k == ch->pl_cur) { ch->pl[k].used = ch->pl_clock; return 1; }
    g53c_place_save(ch);
    if (k < 0) {
        for (int j = 0; j < ch->npl && k < 0; j++) if (!ch->pl[j].s) k = j;
        if (k < 0) k = g53c_place_new(ch, m);
        if (k < 0) {   /* hand the oldest over: its session's state to the host */
            for (int j = 0; j < ch->npl; j++) if (k < 0 || ch->pl[j].used < ch->pl[k].used) k = j;
            if (k < 0) return 0;
            g53c_place_load(ch, k);
            if (!g53c_sync_one(m, ch->owner, ch)) return 0;
            ch->pl_handed++;
        }
        g53c_place_load(ch, k);
        ch->owner = s; ch->where = G53C_HOST;
        for (int i = 0; i < ch->lo + ch->n; i++) ch->kv_valid[i] = ch->pool_valid[i] = 0;
    } else g53c_place_load(ch, k);
    ch->pl[k].used = ch->pl_clock;
    ch->pl_switches++;
    return 1;
}
/* One chain's copy of s's KDA state read back into the host's (DEV: BOTH); 0 = the
 * device was lost on the way (where stays DEV). */
static int g53c_sync_one(const GModel *m, const GSession *s, G53Chain *ch) {
    if (!ch || !ch->ok || ch->owner != s || ch->where != G53C_DEV || !s) return 1;
    const Cfg *c = &m->c;
    size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
    int was = vkc_device(ch->d), ok = 1;
    for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {   /* the device's layers: a CPU layer's state is the host's already */
        if (c->is_full[i]) continue;
        ok = vkc_read(ch->st[i], 0, s->layer[i].kda_state, ns * sizeof(float)) &&
             vkc_read(ch->win[i], 0, s->layer[i].kda_window, nw * sizeof(float));
    }
    vkc_device(was);
    if (ok) ch->where = G53C_BOTH;
    return ok;
}
/* The host's copy of s's KDA state made current (before anything reads it there). */
static void g53c_sync_host(const GModel *m, const GSession *s) {
    G53Chain *ch = g_g53c, *ch2 = g_g53c2;
    int pk = g53c_place_of(ch, s);
    if (pk >= 0 && pk != ch->pl_cur) {   /* a parked place: its state read back where it is */
        if (ch->pl[pk].where != G53C_DEV) return;
        const int cur = ch->pl_cur;
        g53c_place_save(ch); g53c_place_load(ch, pk);
        if (g53c_sync_one(m, s, ch)) g53c_rec_reset(ch, s->filled);
        else fprintf(stderr, "[VK] glm53 chain: the device was lost holding a session's KDA state\n");
        g53c_place_save(ch); g53c_place_load(ch, cur);
        return;
    }
    int dev = (ch && ch->ok && ch->owner == s && ch->where == G53C_DEV) ||
              (ch2 && ch2->ok && ch2->owner == s && ch2->where == G53C_DEV);
    if (!dev || !s) return;
    if (!g53c_sync_one(m, s, ch2) || !g53c_sync_one(m, s, ch)) {
        fprintf(stderr, "[VK] glm53 chain: the device was lost holding the KDA state; it is rebuilt at the next step\n");
        return;   /* where stays DEV: the next forward rebuilds from the record */
    }
    if (ch && ch->ok && ch->owner == s) g53c_rec_reset(ch, s->filled);
}
/* The host wrote s's KDA state (a restored pin or state). */
static void g53c_host_wrote(const GSession *s) {
    for (int d = 0; d < 2; d++) { G53Chain *ch = g53c_of(d); if (ch && ch->owner == s) ch->where = G53C_HOST; }
    G53Chain *ch = g_g53c;
    int pk = g53c_place_of(ch, s);
    if (pk >= 0 && pk != ch->pl_cur) ch->pl[pk].where = G53C_HOST;   /* a parked place's state goes up again too */
}
/* s goes away: whatever the devices hold for it goes with it. */
static void g53c_session_gone(const GSession *s) {
    for (int d = 0; d < 2; d++) {
        G53Chain *ch = g53c_of(d);
        if (ch && ch->owner == s) { ch->owner = NULL; ch->where = G53C_HOST; }
    }
    G53Chain *ch = g_g53c;
    int pk = g53c_place_of(ch, s);
    if (pk >= 0 && pk != ch->pl_cur) { ch->pl[pk].s = NULL; ch->pl[pk].where = G53C_HOST; }   /* its place is free */
}
/* The CPU runs one chain's layers of s from `start`: the device's state stale after (and
 * the MLA rows from start on). */
static void g53c_cpu_one(const GModel *m, G53Chain *ch, int start) {
    ch->where = G53C_HOST;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) {
        if (ch->kv_valid[i] > start) ch->kv_valid[i] = start;
        if (ch->pool_valid[i] > start / m->c.index_kpool) ch->pool_valid[i] = start / m->c.index_kpool;
        if (m->c.is_full[i]) vkc_kv_lower(&ch->ks, ch->mla_ord[i], start);
    }
}
/* A CPU forward of s from `start`: its state current on the host first. */
static void g53c_cpu_step(const GModel *m, const GSession *s, int start) {
    G53Chain *ch = g_g53c;
    int pk = g53c_place_of(ch, s);
    if (ch && ch->ok && pk >= 0 && pk != ch->pl_cur) {   /* a parked place: its state current on the host, its rows stale */
        g53c_sync_host(m, s);
        G53cPlace *p = &ch->pl[pk];
        p->where = G53C_HOST;
        for (int i = ch->lo; i < ch->lo + ch->n; i++) {
            if (p->kv_valid[i] > start) p->kv_valid[i] = start;
            if (p->pool_valid[i] > start / m->c.index_kpool) p->pool_valid[i] = start / m->c.index_kpool;
        }
        return;
    }
    if (!ch || !ch->ok || ch->owner != s) return;
    g53c_sync_host(m, s);
    for (int d = 0; d < 2; d++) { G53Chain *x = g53c_of(d); if (x && x->ok && x->owner == s) g53c_cpu_one(m, x, start); }
}
/* A forward of s from `start` stopped between layers (g_layer_halt): its chunk is thrown
 * away, so nothing the devices hold from `start` on counts. The host's KDA state is not
 * read back: forward_prefill puts back the copy it took when the chunk began. */
static void g53c_halted(const GModel *m, const GSession *s, int start) {
    for (int d = 0; d < 2; d++) { G53Chain *x = g53c_of(d); if (x && x->ok && x->owner == s) g53c_cpu_one(m, x, start); }
}

/* ---- setup ----------------------------------------------------------------------------- */
/* g53c_tensor's backend format for w without uploading it (-1: no device form) and its
 * group size; the fit counts the bytes from it. */
static int g53c_form(const Mat *w, int *gs) {
    *gs = 0;
    if (w->rows < 1 || w->columns < 1) return -1;
    switch (w->fmt) {
    case 0: return w->f ? coli_vk_f32_fmt(w->f, (size_t)w->rows * w->columns) : -1;
    case 1: return w->q8 ? 1 : -1;
    case 4: if (w->gs < 8 || w->gs % 8 || !w->q4) return -1; *gs = w->gs; return 4;
    case G53_GGML: return g53c_gq_fmt(w);
    default: return -1;
    }
}
/* Layer i's matrices on the device (the chain's set; up to 13) */
static int g53c_layer_mats(const GModel *m, int i, Mat **w) {
    const Cfg *c = &m->c; GLayer *l = &m->layer[i]; int n = 0;
    if (c->is_full[i]) {
        Mat *a[] = {&l->qa, &l->qb, &l->kva, &l->kvb_kt, &l->kvb_v, &l->o, &l->iwq, &l->iwk, &l->iwp, &l->ikpg};
        for (size_t k = 0; k < sizeof a / sizeof *a; k++) w[n++] = a[k];
    } else {
        Mat *a[] = {&l->kq, &l->kk, &l->kv, &l->ko, &l->kga, &l->kgb, &l->kfa, &l->kfb, &l->kb};
        for (size_t k = 0; k < sizeof a / sizeof *a; k++) w[n++] = a[k];
    }
    if (i < c->first_dense) { w[n++] = &l->dg; w[n++] = &l->du; w[n++] = &l->dd; }
    else { w[n++] = &l->rg; w[n++] = &l->ru; w[n++] = &l->rd; }
    return n;
}
/* What the chain's shaders do not take (NULL: nothing), from the shapes alone: no upload. */
static const char *g53c_check(const GModel *m) {
    const Cfg *c = &m->c; int L = c->n_layers, H = c->hc_mult, P = c->kda_proj;
    if (m->layer_begin != 0 || m->layer_end != L || !m->has_io) return "a layer range";
    if (c->kv_lora > 1024 || c->qk_rope != 0 || c->qk_nope > 1024 || c->q_lora < 1) return "an attention geometry its shaders do not take";
    if (c->index_nh > 64 || c->index_nh * c->index_hd > 4096 || c->index_kpool < 2 || c->index_topk % c->index_kpool ||
        c->index_topk / c->index_kpool > 1024) return "an indexer its shaders do not take";
    if (P > 0 && (c->kda_hd > 128 || c->conv_k > 8)) return "a KDA head its shaders do not take";
    if (H < 1 || H > 8 || c->hc_iters < 1) return "hyper-connections its shaders do not take";
    Mat *w[16]; int gs;
    for (int i = 0; i < L; i++) {
        int n = g53c_layer_mats(m, i, w);
        for (int k = 0; k < n; k++)
            if (g53c_form(w[k], &gs) < 0) return "a matrix with no device form";
    }
    return NULL;
}
/* Layer i's share of the parameter arena, in floats */
static size_t g53c_arena_floats(const Cfg *c, int i) {
    size_t nm = (size_t)(2 + c->hc_mult) * c->hc_mult, n = 2 * (size_t)c->hidden + 2 * (3 + nm);
    if (c->is_full[i]) n += (size_t)c->q_lora + c->kv_lora + 2 * (size_t)c->index_hd + (size_t)c->index_kpool * c->index_hd;
    else n += (size_t)3 * c->kda_proj * c->conv_k + (size_t)c->kda_heads + c->kda_proj + c->kda_hd;
    return n;
}

/* g53c_res counts instead of reserving while g_g53c_count >= 0 (the chunk's sizing); with
 * g_g53c_count_fit, each buffer at the bytes the device gives it (the fit's scratch) */
static long long g_g53c_count = -1;
static int g_g53c_count_fit;
static int g53c_res(VkcBuf **b, size_t floats, int kind) {
    size_t bytes = (floats ? floats : 1) * sizeof(float);
    if (g_g53c_count >= 0) { g_g53c_count += (long long)(g_g53c_count_fit ? vkc_fit_buf(bytes) : bytes); return 1; }
    return vkc_reserve(b, bytes, kind);
}
static int g53c_scratch(G53Chain *ch, const GModel *m, int rows, int ctx);

/* COLI_VK_KV16 (on): the MLA layers' latent mirror in float16 where the device takes it (vkc_mla_lat16_ready) and
 * the mirror is whole; the host's cache stays float32, so the device's attention reads each position's latent
 * rounded to the nearest half. Half the latent's room: the plan keeps twice the context before the split (which
 * keeps float32). The index keys, pool gates and pooled keys stay float32. */
#define G53C_KV_MARGIN ((size_t)128 << 20)   /* g53c_mirror: past a prompt step's room, for what the driver's budget lags */
static int g53c_lat16_env(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_KV16"); on = !(e && *e == '0'); }
    return on;
}
static int g53c_lat16_want(const Cfg *c) {
    return g53c_lat16_env() && c->kv_lora % 2 == 0 && (!vkc_ready() || vkc_mla_lat16_ready());
}
/* The index keys' and gates' window (COLI_VK_IDX_WINDOW, on): a step reads them only for the pooled keys of the
 * pools it completes, from the incomplete pool's first position floor(pos / pool) * pool, and writes its own rows;
 * every complete pool's key is in pk, which stays whole. So the device holds them for a window of positions (its
 * first one ik_base) of two pools past a step's most rows (g53c_rows_cap), not the whole context: at GLM-5.3
 * Flash's 131072 positions 4 MiB a layer each instead of 64. The whole context where that is no bigger, or
 * COLI_VK_IDX_WINDOW=0. */
static int g53c_rows_cap(void) {   /* the most rows a step of the chain takes (vkc_chunk_rows' cap, or its rows set) */
    const char *e = getenv("COLI_VK_CHAIN_ROWS");
    int v = 8192;
    if (e && *e && strcmp(e, "auto") != 0) v = atoi(e);
    else { const char *mx = getenv("COLI_VK_CHAIN_ROWS_MAX"); if (mx && *mx) v = atoi(mx); }
    return v < 1 ? 1 : v > 65535 ? 65535 : v;
}
static int g53c_icap(int cap, int pool) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_IDX_WINDOW"); on = !(e && *e == '0'); }
    const long w = 2L * pool + g53c_rows_cap();
    return on && w < cap ? (int)w : cap;
}
/* The fit (vkc_fit), before any upload: each layer's device bytes (the mHC mixes and its
 * matrices as g53c_setup uploads them, its share of the parameter arena, a KDA layer's
 * state and window, an MLA layer's caches at the first size g53c_mirror gives them), the
 * chain's fixed bytes (the scratch of one prompt chunk of vkc_fit_rows(128) rows at the
 * context GLM53_MAXT, the arena's alignment) and the tail: the head, which goes up only
 * with every layer there (COLI_VK_DENSE_HOST and the per-matrix path place it). */
static void g53c_fit_plan(GModel *m) {
    const Cfg *c = &m->c;
    int L = c->n_layers, D = c->hidden, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, P = c->kda_proj, ID = c->index_hd;
    size_t *lb = calloc(L ? L : 1, sizeof(size_t)), *mb = calloc(L ? L : 1, sizeof(size_t));
    size_t *mir = calloc(L ? L : 1, sizeof(size_t));
    if (!lb || !mb || !mir) { free(lb); free(mb); free(mir); return; }
    /* g53c_mirror's first size: 256, or planned (coli_kv_plan.h) a serve slot's whole context, its latent rows at
     * most 32768 positions (past them the split keeps a window on the device; the index keys stay whole) */
    const int ctx0 = coli_kv_plan() ? g53_slot_ctx_env() : 256, cap0 = ctx0 < 32768 ? ctx0 : 32768;
    for (int i = 0; i < L; i++) {
        lb[i] = 2 * vkc_fit_tensor(10, HD, nm, 0);
        mb[i] = 2 * coli_vk_tensor_payload(10, HD, nm, 0);
        Mat *w[16]; int gs, n = g53c_layer_mats(m, i, w);
        for (int k = 0; k < n; k++) {
            int f = g53c_form(w[k], &gs);
            lb[i] += vkc_fit_tensor(f, w[k]->columns, w[k]->rows, gs);
            mb[i] += coli_vk_tensor_payload(f, w[k]->columns, w[k]->rows, gs);
        }
        lb[i] += g53c_arena_floats(c, i) * sizeof(float);
        if (c->is_full[i])
            mir[i] = vkc_fit_buf((size_t)cap0 * c->kv_lora * (g53c_lat16_want(c) ? 2 : sizeof(float))) +
                     2 * vkc_fit_buf((size_t)g53c_icap(ctx0, c->index_kpool) * ID * sizeof(float)) +
                     vkc_fit_buf((size_t)(ctx0 / c->index_kpool + 1) * ID * sizeof(float));
        else
            lb[i] += vkc_fit_buf((size_t)3 * P * c->conv_k * sizeof(float)) +
                     vkc_fit_buf((size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float));
        lb[i] += mir[i];
    }
    /* one chunk's scratch: g53c_scratch's buffers (every layer's rows down) and the MLA
     * scratch at the context of a serve slot */
    int R = vkc_fit_rows(128), ctx = getenv("GLM53_MAXT") ? atoi(getenv("GLM53_MAXT")) : 8192;
    if (ctx < 64) ctx = 64;
    G53Chain tmp; memset(&tmp, 0, sizeof tmp); tmp.n = L;
    g_g53c_count = 0; g_g53c_count_fit = 1; g53c_scratch(&tmp, m, R, ctx);
    size_t scratch = (size_t)g_g53c_count;
    g_g53c_count = -1; g_g53c_count_fit = 0;
    int any_mla = 0; for (int i = 0; i < L; i++) any_mla |= c->is_full[i];
    if (any_mla) {
        size_t r = (size_t)R, Hh = (size_t)c->n_heads;
        scratch += vkc_fit_buf(r * c->q_lora * 4) + vkc_fit_buf(r * Hh * c->qk_nope * 4) + vkc_fit_buf(r * c->kv_lora * 4) +
                   2 * vkc_fit_buf(r * Hh * c->kv_lora * 4) + vkc_fit_buf(r * Hh * c->v_head * 4);
    }
    size_t fixed = scratch + vkc_fit_buf(4), tail = 0;   /* + the arena's alignment */
    { int gs, f = m->head.resident ? g53c_form(&m->head, &gs) : -1;
      if (f >= 0) tail = vkc_fit_tensor(f, m->head.columns, m->head.rows, gs); }
    vkc_fit("glm53", L, lb, mb, fixed, tail, &g_g53c_fit);
    g_g53c_fitted = 1;
    g_g53c_lazy = scratch;
    g_g53c_mir = mir;
    /* the layers the primary leaves, on COLI_VK_DEV2's device: a fit of its own from layer
     * n0 (the head stays on the host), with that device's free memory, its pipelines up now */
    int n0 = g_g53c_fit.n;
    if (vkc_fit_partial(&g_g53c_fit) && n0 > 0 && n0 < L && vkc_dev2_wanted() && getenv("COLI_VK_DEV2") &&
        coli_vk_dev2_open_env()) {
        vkc_device(1);
        int n2 = vkc_fit("glm53 dev2", L - n0, lb + n0, mb + n0, fixed, 0, &g_g53c_fit2);
        if (n2 > 0 && !(vkc_init() && vkc_mla_ready() && vkc_kda_ready() && vkc_mhc_ready())) {
            fprintf(stderr, "[VK] glm53 chain: the second device's pipelines did not come up; its layers stay on the CPU\n");
            n2 = 0;
        }
        g_g53c_fit2_on = n2 > 0;
        vkc_device(0);
    }
    free(lb); free(mb);
}

/* Layer i's device objects (its mHC mixes, matrices, KDA state and window) freed: a layer
 * that did not fully reach the device leaves nothing there. */
static void g53c_layer_free(G53Chain *ch, GModel *m, int i) {
    Mat *w[16]; int n = g53c_layer_mats(m, i, w);
    ColiVkTensor **t[18]; int nt = 0;
    t[nt++] = &ch->fna[i]; t[nt++] = &ch->fnf[i];
    for (int k = 0; k < n; k++) t[nt++] = (ColiVkTensor **)&w[k]->vk;
    VkcBuf **b[2] = {&ch->win[i], &ch->st[i]};
    vkc_layer_free(t, nt, b, 2);
}

/* The parameters and layers 0..N-1 on the device (N = the fit's), layer by layer: its mHC
 * mixes, its matrices and a KDA layer's state and window, then (COLI_VK_DENSE_HOST) its
 * host copies given back once all of it is there. A layer that does not reach the device
 * is freed whole and the chain keeps the layers before it (vkc_fit_shrink). 0 = no layer
 * on the device: the chain stays off. d = 1: the second device's chain, its layers from
 * g_g53c_fit.n with copies of their own there (device 1 current; the host keeps its). */
static int g53c_setup_dev(GModel *m, int d) {
    const Cfg *c = &m->c;
    int L = c->n_layers, D = c->hidden, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, P = c->kda_proj;
    VkcFit *fit = d ? &g_g53c_fit2 : &g_g53c_fit;
    int N = fit->n, lo = d ? g_g53c_fit.n : 0;
    const char *nmc = d ? "glm53 dev2" : "glm53";
    G53Chain *ch = calloc(1, sizeof *ch);
    if (!ch) return 0;
    ch->d = d; ch->lo = lo;
    size_t **offs[] = {&ch->o_in, &ch->o_post, &ch->o_hca, &ch->o_hcf, &ch->o_qn, &ch->o_kn, &ch->o_ikw, &ch->o_ikb,
                       &ch->o_ape, &ch->o_conv, &ch->o_kda};
    for (size_t k = 0; k < sizeof offs / sizeof *offs; k++) if (!(*offs[k] = calloc(L, sizeof(size_t)))) return 0;
    ch->fna = calloc(L, sizeof(void *)); ch->fnf = calloc(L, sizeof(void *));
    ch->mla = calloc(L, sizeof(VkcMla)); ch->kv = calloc(L, sizeof(VkcMlaCache));
    ch->ik = calloc(L, sizeof(void *)); ch->ig = calloc(L, sizeof(void *)); ch->pk = calloc(L, sizeof(void *));
    ch->win = calloc(L, sizeof(void *)); ch->st = calloc(L, sizeof(void *));
    ch->kv_valid = calloc(L, sizeof(int)); ch->pool_valid = calloc(L, sizeof(int)); ch->mla_ord = calloc(L, sizeof(int));
    ch->ik_base = calloc(L, sizeof(int));
    if (!ch->fna || !ch->fnf || !ch->mla || !ch->kv || !ch->ik || !ch->ig || !ch->pk || !ch->win || !ch->st ||
        !ch->kv_valid || !ch->pool_valid || !ch->mla_ord || !ch->ik_base) return 0;
    if (d) g_g53c2 = ch; else g_g53c = ch;
    /* the parameter arena of the N layers */
    size_t n = 0;
    for (int i = lo; i < lo + N; i++) {
        ch->o_in[i] = n; n += D; ch->o_post[i] = n; n += D;
        ch->o_hca[i] = n; n += 3 + nm; ch->o_hcf[i] = n; n += 3 + nm;
        if (c->is_full[i]) {
            ch->o_qn[i] = n; n += c->q_lora; ch->o_kn[i] = n; n += c->kv_lora;
            ch->o_ikw[i] = n; n += c->index_hd; ch->o_ikb[i] = n; n += c->index_hd;
            ch->o_ape[i] = n; n += (size_t)c->index_kpool * c->index_hd;
        } else {
            ch->o_conv[i] = n; n += (size_t)3 * P * c->conv_k;
            ch->o_kda[i] = n; n += (size_t)c->kda_heads + P + c->kda_hd;
        }
    }
    float *a = calloc(n ? n : 1, sizeof(float));
    if (!a) return 0;
    for (int i = lo; i < lo + N; i++) {
        const GLayer *l = &m->layer[i];
        memcpy(a + ch->o_in[i], l->in_ln, D * sizeof(float));
        memcpy(a + ch->o_post[i], l->post_ln, D * sizeof(float));
        memcpy(a + ch->o_hca[i], l->hc_attn_scale, 3 * sizeof(float));
        memcpy(a + ch->o_hca[i] + 3, l->hc_attn_base, nm * sizeof(float));
        memcpy(a + ch->o_hcf[i], l->hc_ffn_scale, 3 * sizeof(float));
        memcpy(a + ch->o_hcf[i] + 3, l->hc_ffn_base, nm * sizeof(float));
        if (c->is_full[i]) {
            memcpy(a + ch->o_qn[i], l->qa_ln, c->q_lora * sizeof(float));
            memcpy(a + ch->o_kn[i], l->kva_ln, c->kv_lora * sizeof(float));
            memcpy(a + ch->o_ikw[i], l->ik_nw, c->index_hd * sizeof(float));
            if (l->ik_nb) memcpy(a + ch->o_ikb[i], l->ik_nb, c->index_hd * sizeof(float));
            memcpy(a + ch->o_ape[i], l->ikpa, (size_t)c->index_kpool * c->index_hd * sizeof(float));
        } else {
            memcpy(a + ch->o_conv[i], l->conv, (size_t)3 * P * c->conv_k * sizeof(float));
            memcpy(a + ch->o_kda[i], l->alog, c->kda_heads * sizeof(float));
            memcpy(a + ch->o_kda[i] + c->kda_heads, l->dt, P * sizeof(float));
            memcpy(a + ch->o_kda[i] + c->kda_heads + P, l->onorm, c->kda_hd * sizeof(float));
        }
    }
    ch->prm = vkc_buf(n * sizeof(float), VKC_DEV);
    int ok = ch->prm && vkc_begin() && vkc_write(ch->prm, 0, a, n * sizeof(float)) && vkc_submit(1);
    free(a);
    if (!ok) {
        vkc_free(ch->prm); ch->prm = NULL;
        vkc_fit_shrink(nmc, fit, 0, vkc_lost() ? "the device was lost" : "the parameters' buffer was refused");
        return 0;
    }
    g_g53c_dev = d;
    for (int i = lo; i < lo + N; i++) {
        GLayer *l = &m->layer[i];
        Mat *w[16]; int nw = g53c_layer_mats(m, i, w);
        int up = d ? coli_vk_tensor_ensure2(&ch->fna[i], l->hc_attn_fn, NULL, 10, HD, nm, 0) &&
                     coli_vk_tensor_ensure2(&ch->fnf[i], l->hc_ffn_fn, NULL, 10, HD, nm, 0)
                   : coli_vk_tensor_ensure(&ch->fna[i], l->hc_attn_fn, NULL, 10, HD, nm, 0) &&
                     coli_vk_tensor_ensure(&ch->fnf[i], l->hc_ffn_fn, NULL, 10, HD, nm, 0);
        for (int k = 0; k < nw && up; k++) up = g53c_tensor(w[k]) != NULL;
        if (up && !c->is_full[i]) {
            ch->win[i] = vkc_buf((size_t)3 * P * c->conv_k * sizeof(float), VKC_DEV);
            ch->st[i] = vkc_buf((size_t)c->kda_heads * c->kda_hd * c->kda_hd * sizeof(float), VKC_DEV);
            up = ch->win[i] && ch->st[i];
        }
        if (!up) {   /* free what it placed: the layer runs on the CPU, from its host copies */
            g53c_layer_free(ch, m, i);
            vkc_fit_shrink(nmc, fit, i - lo, vkc_lost() ? "the device was lost" : "a matrix or buffer was refused");
            break;
        }
        if (c->is_full[i])
            ch->mla[i] = (VkcMla){c->n_heads, c->qk_nope, 0, c->v_head, c->kv_lora, D, c->q_lora, c->eps,
                                  1.0f / sqrtf((float)c->qk_nope), VKC_ROPE_HALF, l->qa.vk, l->qb.vk, l->kva.vk, NULL,
                                  l->kvb_kt.vk, l->kvb_v.vk, l->o.vk, ch->prm, ch->o_qn[i], ch->o_kn[i], 0};
        if (!d) g53_dho_drop_layer(m, i);   /* COLI_VK_DENSE_HOST: all of the layer is there, its host copies go */
        vkc_fit_mark(fit, i - lo);
    }
    g_g53c_dev = 0;
    ch->n = fit->n;
    if (!ch->n) { vkc_free(ch->prm); ch->prm = NULL; return 0; }
    for (int i = lo; i < lo + ch->n; i++) if (c->is_full[i]) ch->mla_ord[i] = ch->n_mla++;
    ch->ok = 1;
    int full = 0, dense = 0;
    for (int i = lo; i < lo + ch->n; i++) { full += c->is_full[i]; dense += i < c->first_dense; }
    if (d) fprintf(stderr, "[VK] glm53 chain: layers %d..%d on the second device (%d KDA, %d MLA with the k-pooled indexer, "
                           "%d dense), %d streams, %.1f MiB of parameters\n", lo, lo + ch->n - 1, ch->n - full, full, dense, H,
                   n * 4 / 1048576.0);
    else fprintf(stderr, "[VK] glm53 chain: %d layers on the device (%d KDA, %d MLA with the k-pooled indexer, %d dense), "
                         "%d streams, %.1f MiB of parameters\n", ch->n, ch->n - full, full, dense, H, n * 4 / 1048576.0);
    return 1;
}
static int g53c_setup(GModel *m) { return g53c_setup_dev(m, 0); }

/* Prompt rows per chunk (vkc_chunk_rows): the chain's scratch a row, counted from the
 * reservations (the MLA scratch as vkc_mla_scratch sizes it, the indexer's scores at
 * the session's capacity), and the routed experts' outputs (the tier's rows, the
 * host's sum) for it. */
static size_t g53c_row_bytes(G53Chain *ch, const GModel *m, int ctx);
static int g53c_rows(G53Chain *ch, const GModel *m, int ctx) {
    if (!vkc_chunk_auto()) return vkc_chunk_rows(g53c_name(ch), 0);
    return vkc_chunk_rows(g53c_name(ch), g53c_row_bytes(ch, m, ctx));
}
static size_t g53c_row_bytes(G53Chain *ch, const GModel *m, int ctx) {
    const Cfg *c = &m->c;
    size_t mla = 0;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) if (c->is_full[i]) {
        const VkcMla *a = &ch->mla[i];
        mla = (size_t)(a->q_lora > 0 ? a->q_lora : 1) + (size_t)a->H * (a->Q + a->R) + (size_t)(a->K + a->R) +
              2 * (size_t)a->H * a->K + (size_t)a->H * a->V;
        break;
    }
    size_t ksz = ch->kvd_layer;
    g_g53c_count = 0; g53c_scratch(ch, m, 1, ctx); long long b1 = g_g53c_count;
    g_g53c_count = 0; g53c_scratch(ch, m, 2, ctx); long long b2 = g_g53c_count;
    g_g53c_count = -1; ch->kvd_layer = ksz;
    size_t row = (size_t)(b2 - b1) + mla * sizeof(float) + (size_t)(2 * c->topk + 2) * c->hidden * sizeof(float);
    /* ffn_layer_ex allocates both activation matrices and its gather/output
     * buffers even when the tier takes every routed assignment. */
    size_t wide = c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter;
    row += 2 * (wide + c->hidden) * sizeof(float);
    return row;
}

static int g53c_scratch(G53Chain *ch, const GModel *m, int rows, int ctx) {
    const Cfg *c = &m->c;
    int D = c->hidden, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, P = c->kda_proj;
    int IH = c->index_nh, ID = c->index_hd, MI = c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter;
    int width = coli_sparse_index_width(c->index_topk, c->index_kpool, c->index_kpool_tail);
    int mfull = -1; for (int i = ch->lo; i < ch->lo + ch->n; i++) if (c->is_full[i]) { mfull = i; break; }   /* the device's MLA layers */
    size_t r = (size_t)rows;
    ch->kvd_layer = r * (c->kv_lora + 2 * ID);
    int ok = (mfull < 0 || g_g53c_count >= 0 || vkc_mla_scratch(&ch->sc, &ch->mla[mfull], rows)) &&
             g53c_res(&ch->xs, r * HD, VKC_DEV) && g53c_res(&ch->xn, r * HD, VKC_DEV) && g53c_res(&ch->col, r * D, VKC_DEV) &&
             g53c_res(&ch->nrm, r * D, VKC_DEV) && g53c_res(&ch->br, r * D, VKC_DEV) && g53c_res(&ch->mix, r * nm, VKC_DEV) &&
             g53c_res(&ch->hp, r * (2 * H + H * H), VKC_DEV) && g53c_res(&ch->gs, r * MI, VKC_DEV) &&
             g53c_res(&ch->us, r * MI, VKC_DEV) && g53c_res(&ch->hs, r * MI, VKC_DEV) && g53c_res(&ch->ds, r * D, VKC_DEV) &&
             g53c_res(&ch->h2d, r * D, VKC_DOWN) && g53c_res(&ch->kvd, (size_t)ch->n * ch->kvd_layer, VKC_DOWN) &&
             g53c_res(&ch->xd, r * HD, VKC_DOWN) && g53c_res(&ch->routed, r * D, VKC_UP);
    if (ok && P > 0)
        ok = g53c_res(&ch->qkv3, 3 * r * P, VKC_DEV) && g53c_res(&ch->cm, r * 3 * P, VKC_DEV) && g53c_res(&ch->kf, r * P, VKC_DEV) &&
             g53c_res(&ch->kb, r * c->kda_heads, VKC_DEV) && g53c_res(&ch->kg, r * P, VKC_DEV) &&
             g53c_res(&ch->klow, r * c->kda_hd, VKC_DEV) && g53c_res(&ch->ky, r * P, VKC_DEV);
    if (ok && mfull >= 0)
        ok = g53c_res(&ch->ikd, r * ID, VKC_DEV) && g53c_res(&ch->iq, r * IH * ID, VKC_DEV) && g53c_res(&ch->ihw, r * IH, VKC_DEV) &&
             g53c_res(&ch->igd, r * ID, VKC_DEV) && g53c_res(&ch->isc, r * (size_t)(ctx / c->index_kpool + 1), VKC_DEV) &&
             g53c_res(&ch->sel, r * (size_t)(1 + width), VKC_DEV);
    if (g_g53c_count >= 0) {   /* count the split scratch without allocating or changing capacities */
        if (ch->ks.on && mfull >= 0)
            g_g53c_count += (long long)r * (3LL * c->n_heads * (c->kv_lora + 2) +
                                  (long long)c->n_heads * c->kv_lora + c->kv_lora + 1 +
                                  coli_sparse_index_width(c->index_topk, c->index_kpool, c->index_kpool_tail)) * sizeof(float);
        return ok;
    }
    if (ok && ch->ks.on && mfull >= 0)   /* the split: the partial results, a step's new rows before their slots */
        ok = vkc_kv_parts(&ch->ks, r * c->n_heads * (c->kv_lora + 2)) &&
             (ch->kvtmp.cap >= rows || (g53c_res(&ch->kvtmp.lat, r * c->kv_lora, VKC_DEV) && (ch->kvtmp.cap = rows)));
    if (!ok) return 0;
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, r * D * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}

/* The MLA mirror: room for `need` positions (the owner's), filled again when it grows,
 * and planned again then (vkc_kv_plan): whole when it fits the device's budget, else the
 * split (the latent rows; the index keys, pool gates and pooled keys stay whole), for
 * steps of `rows` rows. */
static int g53c_mirror(G53Chain *ch, const GModel *m, int need, int limit, int rows) {
    const Cfg *c = &m->c; int lo = ch->lo, hi = lo + ch->n, ID = c->index_hd, pool = c->index_kpool;   /* the device's layers */
    if (ch->cap >= need) return 1;
    int cap = 256; while (cap < need) cap *= 2;
    if (coli_kv_plan()) cap = limit;   /* planned: the slot's whole context at the first, never grown (coli_kv_plan.h) */
    if (cap > limit) cap = limit;
    if (cap < need) return 0;
    /* float16 first (half the room); a mirror that still needs the split keeps float32, which the split's slots take */
    int h = g53c_lat16_want(c);
    size_t row = (size_t)c->kv_lora * (h ? 2 : sizeof(float)), held = (size_t)ch->n_mla * ch->dev_rows * c->kv_lora * (ch->lat16 ? 2 : 4);
    /* What the plan leaves beside the latent rows: the index keys, pool gates and pooled keys, which go up whole
     * after it, and a prompt step's room: the free memory vkc_chunk_rows takes half of for 256 rows, the tier's
     * staging room it takes off first, and a margin (qwen36's rule, #3170). Planned for the whole context
     * (coli_kv_plan.h), the float16 latent took the room of v2.2.0's 256-row chunks: GLM-5.3 Flash's came out 91
     * rows, its 1000-token prompt 17.5 -> 14 tok/s (an RTX PRO 4000 with 62 GB). Where the free memory lacks it
     * beside the whole mirror the tier gives it back first (vkt_give_back, the primary's coldest experts), as
     * qwen36's mirror takes its room. */
    const int icap = g53c_icap(cap, pool);
    const size_t idx_room = (size_t)ch->n_mla * (2 * (size_t)icap * ID + (size_t)(cap / pool + 1) * ID) * sizeof(float),
                 idx_held = (size_t)ch->n_mla * (ch->cap ? 2 * (size_t)ch->icap * ID + (size_t)(ch->cap / pool + 1) * ID : 0) * sizeof(float);
    const size_t step_room = vkc_chunk_auto() && ch->n_mla ?
        2 * (size_t)256 * g53c_row_bytes(ch, m, limit) + (vkc_device_now() == 0 ? vkt_stage_room() : 0) + G53C_KV_MARGIN : 0;
    if (ch->n_mla && step_room && vkc_device_now() == 0 && vkt_ready()) {
        double used = 0, bud = 0;
        const size_t want = (size_t)ch->n_mla * cap * row + idx_room + step_room, av = vkc_dev_avail() + held + idx_held;
        if (coli_vk_mem_budget_dev(0, &used, &bud) && av < want) {
            const size_t took = vkt_give_back(want - av);
            if (took)
                fprintf(stderr, "[VK] %s chain: the expert tier gave back %.1f MiB for the MLA mirror at %d positions and a "
                                "prompt step of 256 rows beside it\n", g53c_name(ch), took / 1048576.0, cap);
        }
    }
    g_vkc_kv_keep = idx_room + step_room;
    g_vkc_kv_quiet = h;   /* the float16 trial says nothing: the plan that stands does */
    const int planned = !ch->n_mla || vkc_kv_plan(&ch->ks, g53c_name(ch), ch->n_mla, row, cap, rows, 1, held + idx_held);
    g_vkc_kv_quiet = 0;
    if (!planned) { g_vkc_kv_keep = 0; return 0; }
    if (h && ch->ks.on) {
        h = 0; row = (size_t)c->kv_lora * sizeof(float);
        if (ch->n_mla && !vkc_kv_plan(&ch->ks, g53c_name(ch), ch->n_mla, row, cap, rows, 1, held + idx_held)) { g_vkc_kv_keep = 0; return 0; }
    }
    g_vkc_kv_keep = 0;
    int dr = ch->ks.on ? ch->ks.rows : cap;
    for (int i = lo; i < hi; i++) {
        if (!c->is_full[i]) continue;
        vkc_free(ch->kv[i].lat); vkc_free(ch->ik[i]); vkc_free(ch->ig[i]); vkc_free(ch->pk[i]);
        ch->kv[i] = (VkcMlaCache){NULL, NULL, 0, 0}; ch->ik[i] = ch->ig[i] = ch->pk[i] = NULL;
        ch->kv_valid[i] = ch->pool_valid[i] = 0;
    }
    ch->cap = 0; ch->dev_rows = 0;
    for (int i = lo; i < hi; i++) {
        if (!c->is_full[i]) continue;
        ch->kv[i].lat = vkc_buf((size_t)dr * c->kv_lora * (h ? 2 : sizeof(float)), VKC_DEV); ch->kv[i].cap = dr; ch->kv[i].h = h;
        ch->ik[i] = vkc_buf((size_t)icap * ID * sizeof(float), VKC_DEV);
        ch->ig[i] = vkc_buf((size_t)icap * ID * sizeof(float), VKC_DEV);
        ch->ik_base[i] = 0;
        ch->pk[i] = vkc_buf((size_t)(cap / pool + 1) * ID * sizeof(float), VKC_DEV);
        if (!ch->kv[i].lat || !ch->ik[i] || !ch->ig[i] || !ch->pk[i]) return 0;
    }
    ch->cap = cap; ch->icap = icap; ch->dev_rows = dr; ch->lat16 = h;
    static int said = -1;
    if (ch->n_mla && said != h) {
        said = h;
        fprintf(stderr, "[VK] %s chain: the MLA latent mirror in %s (%.1f MiB a layer at %d positions)%s\n", g53c_name(ch),
                h ? "float16" : "float32", (double)dr * c->kv_lora * (h ? 2 : 4) / 1048576.0, dr,
                h ? "" : g53c_lat16_env() ? (ch->ks.on ? "; the split keeps float32" : "; the device takes no float16 latent")
                                          : "; COLI_VK_KV16=0");
    }
    return 1;
}

/* The index keys and gates g53c_mla reads from `start` on: with the whole context's (no window) the rows [t0, start)
 * up from the host's, as before. In the window (g53c_icap): the pools the device has not pooled yet (pool_valid up
 * to start / pool) pooled now, each window of them from the device's rows where it holds them, else up from the
 * host's (the device's own bits: g53c_pull copied them there), then the incomplete pool's rows [start / pool * pool,
 * start) in the window, from the host's where the device lacks them. */
static int g53c_ik_push(G53Chain *ch, const GModel *m, const GLayerState *ls, int i, int t0, int start) {
    const Cfg *c = &m->c; const int ID = c->index_hd, pool = c->index_kpool;
    if (ch->icap >= ch->cap) {
        const int n = start - t0;
        return n <= 0 || (vkc_write(ch->ik[i], (size_t)t0 * ID, ls->ikeys + (size_t)t0 * ID, (size_t)n * ID * sizeof(float)) &&
                          vkc_write(ch->ig[i], (size_t)t0 * ID, ls->igates + (size_t)t0 * ID, (size_t)n * ID * sizeof(float)));
    }
    /* the window's rows that are the session's: [wb, we) (the device's from its steps, below the watermark) */
    int wb = ch->ik_base[i], we = t0 < start ? t0 : start;
    if (we < wb || we - wb > ch->icap) we = wb;
    const int P1 = start / pool, B = (ch->icap - pool) / pool;
    for (int p = ch->pool_valid[i]; p < P1; ) {
        const int np = P1 - p < B ? P1 - p : B, r0 = p * pool, r1 = (p + np) * pool;
        if (r0 < wb || r1 > we) {   /* up from the host's rows */
            if (!vkc_write(ch->ik[i], 0, ls->ikeys + (size_t)r0 * ID, (size_t)(r1 - r0) * ID * sizeof(float)) ||
                !vkc_write(ch->ig[i], 0, ls->igates + (size_t)r0 * ID, (size_t)(r1 - r0) * ID * sizeof(float))) return 0;
            wb = r0; we = r1;
        }
        VkcDsaPool kp = {np, pool, p, ID, -wb * ID, ID, (int)ch->o_ape[i], 0, -wb * ID, ID};
        if (!vkc_dsa_pool_keys(ch->ik[i], ch->ig[i], ch->prm, ch->pk[i], &kp)) return 0;
        p += np; ch->pool_valid[i] = p;
    }
    const int s0 = P1 * pool;
    if (s0 < wb || start > we || start - wb > ch->icap) {   /* the incomplete pool's rows, from the window's start */
        if (start > s0 && (!vkc_write(ch->ik[i], 0, ls->ikeys + (size_t)s0 * ID, (size_t)(start - s0) * ID * sizeof(float)) ||
                           !vkc_write(ch->ig[i], 0, ls->igates + (size_t)s0 * ID, (size_t)(start - s0) * ID * sizeof(float)))) return 0;
        wb = s0;
    }
    ch->ik_base[i] = wb;
    return 1;
}
/* g53c_mla's window before a step of n rows at pb writes its rows: the rows it reads, [pb / pool * pool, pb), at
 * its start when the step would pass its end (a copy that never overlaps: the window is two pools past a step's
 * rows, so they sit more than a pool past its start) */
static int g53c_ik_slide(G53Chain *ch, int i, int pb, int n, int pool, int ID) {
    if (ch->icap >= ch->cap) return 1;
    const int base = ch->ik_base[i], s0 = pb / pool * pool;
    if (s0 < base || pb + n - s0 > ch->icap - pool) return 0;   /* g53c_ik_push and the step's rows keep both */
    if (pb + n - base <= ch->icap) return 1;
    const int k = pb - s0;
    if (k > 0 && !(vkc_copy(ch->ik[i], 0, ch->ik[i], (size_t)(s0 - base) * ID, (size_t)k * ID) &&
                   vkc_copy(ch->ig[i], 0, ch->ig[i], (size_t)(s0 - base) * ID, (size_t)k * ID))) return 0;
    ch->ik_base[i] = s0;
    return 1;
}
/* Record the uploads that make the device the owner's below `start`, for a step of
 * n_rows rows (the split: its window placed first). */
static int g53c_push(G53Chain *ch, const GModel *m, const GSession *s, int start, int n_rows) {
    const Cfg *c = &m->c; int ok = 1, K = c->kv_lora;
    if (ch->where == G53C_HOST) {
        size_t ns = (size_t)c->kda_heads * c->kda_hd * c->kda_hd, nw = (size_t)3 * c->kda_proj * c->conv_k;
        for (int i = ch->lo; i < ch->lo + ch->n && ok; i++)
            if (!c->is_full[i])
                ok = vkc_write(ch->st[i], 0, s->layer[i].kda_state, ns * sizeof(float)) &&
                     vkc_write(ch->win[i], 0, s->layer[i].kda_window, nw * sizeof(float));
        ch->where = G53C_BOTH;
    }
    for (int i = ch->lo; i < ch->lo + ch->n && ok; i++) {
        if (!c->is_full[i]) continue;
        const GLayerState *ls = &s->layer[i];
        int t0 = ch->kv_valid[i], n = start - t0;
        if (ch->pool_valid[i] > start / c->index_kpool) ch->pool_valid[i] = start / c->index_kpool;   /* rows from start change */
        if (ch->ks.on) {      /* the split: the window placed, its latent rows below start uploaded */
            VkcKvPart pl = {1, K, ls->latent, 0, ch->kv[i].lat, 0, 0};
            vkc_kv_place(&ch->ks, ch->mla_ord[i], start, n_rows);
            ok = vkc_kv_push(&ch->ks, ch->mla_ord[i], &pl, 1, start);
        }
        /* no rows up (the device's are current, or a rewind): the index keys' window still at start's pool */
        if (ok && n <= 0 && ch->icap < ch->cap) ok = g53c_ik_push(ch, m, ls, i, t0, start);
        if (n <= 0 || !ok) continue;
        if (ok && !ch->ks.on && ch->kv[i].h) {   /* float16: the host's rows rounded as the device rounds its own */
            size_t e = (size_t)n * K;
            if (ch->lat16_cap < e) {
                uint16_t *nb = realloc(ch->lat16_up, e * sizeof *nb);
                if (!nb) return 0;
                ch->lat16_up = nb; ch->lat16_cap = e;
            }
            kv16_pack(ch->lat16_up, ls->latent + (size_t)t0 * K, (int64_t)e);
            ok = vkc_write(ch->kv[i].lat, (size_t)t0 * K / 2, ch->lat16_up, e * 2);
        } else if (ok && !ch->ks.on) ok = vkc_write(ch->kv[i].lat, (size_t)t0 * K, ls->latent + (size_t)t0 * K, (size_t)n * K * sizeof(float));
        ok = ok && g53c_ik_push(ch, m, ls, i, t0, start);
        ch->kv_valid[i] = start;
    }
    return ok;
}
static void g53c_pull(G53Chain *ch, const GModel *m, GSession *s, int from, int to, int pb, int n) {
    const Cfg *c = &m->c; int K = c->kv_lora, ID = c->index_hd;
    for (int i = from; i < to; i++) {
        if (!c->is_full[i]) continue;
        const float *kv = (const float *)vkc_ptr(ch->kvd) + (size_t)(i - ch->lo) * ch->kvd_layer;
        GLayerState *ls = &s->layer[i];
        memcpy(ls->latent + (size_t)pb * K, kv, (size_t)n * K * sizeof(float));
        memcpy(ls->ikeys + (size_t)pb * ID, kv + (size_t)n * K, (size_t)n * ID * sizeof(float));
        memcpy(ls->igates + (size_t)pb * ID, kv + (size_t)n * (K + ID), (size_t)n * ID * sizeof(float));
    }
}

/* ---- one layer's pieces ---------------------------------------------------------------- */
/* mHC's entry for a site: the mix, the split, the collapse, the RMSNorm into nrm */
static int g53c_pre(G53Chain *ch, const GModel *m, ColiVkTensor *fn, size_t hco, size_t lno, int n) {
    const Cfg *c = &m->c; int H = c->hc_mult, D = c->hidden, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H;
    VkcMhc sp = {n, H, D, c->hc_iters, 0, HD, 0, nm, 0, hr, 0, D, (int)hco, 0, c->eps, c->hc_eps, 0.f};
    VkcNorm nr = {n, D, 1, 0, D, D, 0, D, D, (int)lno, 0, 0, c->eps, 1.f};
    return vkc_matmul(fn, ch->xs, 0, ch->mix, 0, n) && vkc_mhc(VKC_MHC_SPLIT, ch->xs, ch->mix, ch->hp, ch->prm, NULL, &sp) &&
           vkc_mhc(VKC_MHC_COLLAPSE, ch->xs, NULL, ch->hp, NULL, ch->col, &sp) && vkc_norm(ch->col, ch->prm, ch->nrm, &nr);
}
/* mHC's exit: xn = mix(xs) + post * br, then the two swap */
static int g53c_post(G53Chain *ch, const GModel *m, int n) {
    const Cfg *c = &m->c; int H = c->hc_mult, D = c->hidden, HD = H * D, hr = 2 * H + H * H;
    VkcMhc po = {n, H, D, c->hc_iters, 0, HD, 0, D, 0, hr, 0, HD, 0, 0, c->eps, c->hc_eps, 0.f};
    if (!vkc_mhc(VKC_MHC_POST, ch->xs, ch->br, ch->hp, NULL, ch->xn, &po)) return 0;
    VkcBuf *t = ch->xs; ch->xs = ch->xn; ch->xn = t;
    return 1;
}
static int g53c_mlp(G53Chain *ch, const GModel *m, const Mat *g, const Mat *u, const Mat *d, VkcBuf *out, int n) {
    int I = g->rows;
    VkcMhc sw = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, n * I, 0.f, 0.f, m->c.swiglu_limit};
    return vkc_matmul(g53c_tensor(g), ch->nrm, 0, ch->gs, 0, n) && vkc_matmul(g53c_tensor(u), ch->nrm, 0, ch->us, 0, n) &&
           vkc_mhc(VKC_SWIGLU_CLAMP, ch->gs, ch->us, NULL, NULL, ch->hs, &sw) && vkc_matmul(g53c_tensor(d), ch->hs, 0, out, 0, n);
}
static int g53c_kda(G53Chain *ch, const GModel *m, const GLayer *l, int i, int n) {
    const Cfg *c = &m->c; int P = c->kda_proj, HK = c->kda_heads, KD = c->kda_hd, r = ch->rows;
    VkcKdaConv cp = {n, 3 * P, c->conv_k, P, 0, P, r * P, 0, 3 * P, (int)ch->o_conv[i], 0};
    VkcKdaRec rp = {n, HK, KD, P, 0, 3 * P, 0, P, 0, HK, 0, P, 0, P, 0, (int)ch->o_kda[i], c->gate_lb, 1e-6f, c->eps};
    return vkc_matmul(g53c_tensor(&l->kq), ch->nrm, 0, ch->qkv3, 0, n) &&
           vkc_matmul(g53c_tensor(&l->kk), ch->nrm, 0, ch->qkv3, (size_t)r * P, n) &&
           vkc_matmul(g53c_tensor(&l->kv), ch->nrm, 0, ch->qkv3, (size_t)2 * r * P, n) &&
           vkc_matmul(g53c_tensor(&l->kfa), ch->nrm, 0, ch->klow, 0, n) &&
           vkc_matmul(g53c_tensor(&l->kfb), ch->klow, 0, ch->kf, 0, n) &&
           vkc_matmul(g53c_tensor(&l->kb), ch->nrm, 0, ch->kb, 0, n) &&
           vkc_matmul(g53c_tensor(&l->kga), ch->nrm, 0, ch->klow, 0, n) &&
           vkc_matmul(g53c_tensor(&l->kgb), ch->klow, 0, ch->kg, 0, n) &&
           vkc_kda_conv(ch->qkv3, ch->prm, ch->win[i], ch->cm, &cp) &&
           vkc_kda_rec(KD, ch->cm, ch->kf, ch->kb, ch->kg, ch->prm, ch->st[i], ch->ky, &rp) &&
           vkc_matmul(g53c_tensor(&l->ko), ch->ky, 0, ch->br, 0, n);
}
static int g53c_mla(G53Chain *ch, const GModel *m, const GSession *s, const GLayer *l, int i, int n, int pb) {
    const Cfg *c = &m->c; int IH = c->index_nh, ID = c->index_hd, pool = c->index_kpool, K = c->kv_lora;
    int width = coli_sparse_index_width(c->index_topk, pool, c->index_kpool_tail);
    size_t ko = (size_t)(i - ch->lo) * ch->kvd_layer;
    if (!g53c_ik_slide(ch, i, pb, n, pool, ID)) return 0;
    const int ib = ch->ik_base[i];   /* the index keys' and gates' window from position ib (0: the whole context) */
    VkcMlaRow ln = {n, 1, 0, ID, 0, 0, ID, 0, (pb - ib) * ID, ID, 0, 0, 0, (int)ch->o_ikw[i], (int)ch->o_ikb[i], l->ik_nb != NULL, 1e-5f};
    int done = (pb + n) / pool, p0 = ch->pool_valid[i];
    VkcDsaPool kp = {done > p0 ? done - p0 : 0, pool, p0, ID, -ib * ID, ID, (int)ch->o_ape[i], 0, -ib * ID, ID};
    VkcDsaPick sp = {n, pb, IH, ID, c->index_topk, pool, 0, IH * ID, 0, IH, 0, c->index_kpool_tail, (pb + n) / pool + 1,
                     1 + width, sqrtf((float)IH), 1.f / sqrtf((float)ID)};
    int ok = (ch->ks.on ? vkc_kv_mla_qkv(&ch->ks, ch->mla_ord[i], &ch->mla[i], &ch->sc, ch->nrm, 0, n, pb, NULL, &ch->kv[i],
                                         &ch->kvtmp, ch->kvd, ko)
                        : vkc_mla_qkv(&ch->mla[i], &ch->sc, ch->nrm, 0, n, pb, NULL, &ch->kv[i], ch->kvd, ko)) &&
             vkc_matmul(g53c_tensor(&l->iwq), ch->sc.qa, 0, ch->iq, 0, n) &&
             vkc_matmul(g53c_tensor(&l->iwk), ch->nrm, 0, ch->ikd, 0, n) &&
             vkc_mla_lnorm(ch->ikd, ch->prm, ch->ik[i], &ln) &&
             vkc_matmul(g53c_tensor(&l->ikpg), ch->nrm, 0, ch->igd, 0, n) &&
             vkc_copy(ch->ig[i], (size_t)(pb - ib) * ID, ch->igd, 0, (size_t)n * ID) &&
             vkc_matmul(g53c_tensor(&l->iwp), ch->nrm, 0, ch->ihw, 0, n) &&
             vkc_copy(ch->kvd, ko + (size_t)n * K, ch->ik[i], (size_t)(pb - ib) * ID, (size_t)n * ID) &&
             vkc_copy(ch->kvd, ko + (size_t)n * (K + ID), ch->igd, 0, (size_t)n * ID) &&
             vkc_dsa_pool_keys(ch->ik[i], ch->ig[i], ch->prm, ch->pk[i], &kp) &&
             vkc_dsa_pool_select(ch->iq, ch->ihw, ch->pk[i], ch->isc, ch->sel, &sp) &&
             (ch->ks.on ? vkc_kv_mla_attn(&ch->ks, ch->mla_ord[i], &ch->mla[i], &ch->sc, n, pb, 0, &ch->kv[i], ch->sel, 0, 1 + width,
                                          NULL, 0, ch->br, 0, s->layer[i].latent, NULL)
                        : vkc_mla_attn(&ch->mla[i], &ch->sc, n, pb, 0, &ch->kv[i], ch->sel, 0, 1 + width, NULL, 0, ch->br, 0));
    if (ok && done > ch->pool_valid[i]) ch->pool_valid[i] = done;
    return ok;
}

/* A device is gone (who: the chain whose device it was); both chains go off. If the
 * devices held s's newest KDA state (dev0, dev2: the primary's and the second device's
 * held it when the forward from `start` began), the state of their layers is rebuilt on
 * the CPU from the recorded input rows of [rec_base, start), from the host's copy at
 * rec_base. The second device's is read back first (g53c_sync_host): dev2 without dev0
 * does not happen. */
static int g_g53c_mode;   /* the chain's mode before a stop (g53c_retry brings it back) */
/* A request after the chain stopped with the device alive (vkc_frame_failed): the chain again where vkc_chain_retry
 * says so. g53c_recover gave the state to the host and the device no owner: the next forward takes the session as
 * any new owner, its rows and state up from the host. One device. */
static void g53c_retry(void) {
    G53Chain *ch = g_g53c;
    if (g_vk_chain || !ch || !ch->ok || !ch->failed || g_g53c2 || !vkc_chain_retry("glm53")) return;
    ch->owner = NULL; ch->where = G53C_HOST;
    for (int i = 0; i < ch->lo + ch->n; i++) ch->kv_valid[i] = ch->pool_valid[i] = 0;
    for (int k = 0; ch->pl && k < ch->npl; k++) {   /* every place's session from the host, which g53c_recover made current */
        if (k == ch->pl_cur) continue;
        G53cPlace *p = &ch->pl[k];
        p->s = NULL; p->where = G53C_HOST;
        for (int i = 0; i < ch->lo + ch->n; i++) p->kv_valid[i] = p->pool_valid[i] = 0;
    }
    ch->failed = 0; g_vk_chain = g_g53c_mode ? g_g53c_mode : 1;
}
/* the CPU rebuilds the devices' layers of s up to `upto` from the loaded place's recorded rows */
static void g53c_rebuild(GModel *m, GSession *s, G53Chain *ch, int upto, int hi, const char *nm) {
    const Cfg *c = &m->c; int H = c->hc_mult, D = c->hidden;
    if (!ch->rec_ok || ch->rec_base + ch->rec_len < upto) {
        fprintf(stderr, "[VK] %s chain: the device was lost with a KDA state its recorded rows do not describe -- stopping "
                        "(COLI_VK_CHAIN=0 keeps the state on the CPU)\n", nm);
        exit(1);
    }
    int n = upto - ch->rec_base;
    if (n <= 0) return;
    float *xs = malloc((size_t)n * H * D * sizeof(float)), *xn = malloc((size_t)n * H * D * sizeof(float));
    if (!xs || !xn) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    for (int t = 0; t < n; t++) for (int h = 0; h < H; h++)
        memcpy(xs + ((size_t)t * H + h) * D, ch->rec + (size_t)t * D, (size_t)D * sizeof(float));
    run_layers(m, s, xs, xn, n, ch->rec_base, 0, hi);
    free(xs); free(xn);
}
static void g53c_recover(GModel *m, GSession *s, int start, int dev0, int dev2, const G53Chain *who) {
    G53Chain *ch = g_g53c, *ch2 = g_g53c2;
    if (g_vk_chain) g_g53c_mode = g_vk_chain;
    g_vk_chain = 0;
    if (!ch) return;
    if (ch->pl) {   /* the parked places whose sessions' newest KDA state was on the device: rebuilt first */
        const int cur = ch->pl_cur;
        for (int k = 0; k < ch->npl; k++) {
            if (k == cur || !ch->pl[k].s || ch->pl[k].where != G53C_DEV) continue;
            g53c_place_save(ch); g53c_place_load(ch, k);
            GSession *ps = (GSession *)ch->owner;
            fprintf(stderr, "[VK] %s chain: %s; rebuilding a parked session's state of %d positions on the host's path\n",
                    g53c_name(who), vkc_lost_any() ? "the device was lost" : "the chain stopped, the device stays", ps->filled - ch->rec_base);
            g53c_rebuild(m, ps, ch, ps->filled, ch->lo + ch->n, g53c_name(who));
            ch->where = G53C_HOST;
            g53c_place_save(ch);
        }
        g53c_place_load(ch, cur);
    }
    int had = ch->owner == s && (dev0 || dev2);
    int hi = ch->lo + ch->n + (dev2 && ch2 ? ch2->n : 0);   /* the layers whose state the devices held */
    for (int d = 0; d < 2; d++) {
        G53Chain *x = g53c_of(d);
        if (x) { x->failed = 1; x->owner = NULL; x->where = G53C_HOST; }
    }
    const char *nm = g53c_name(who);
    if (!had) {
        fprintf(stderr, "[VK] %s chain: %s; the host's state is current, the host's path runs from here on\n", nm, vkc_lost_any() ? "the device was lost" : "the chain stopped, the device stays");
        return;
    }
    const Cfg *c = &m->c; int H = c->hc_mult, D = c->hidden;
    if (!ch->rec_ok || ch->rec_base + ch->rec_len < start || !dev0) {
        fprintf(stderr, "[VK] %s chain: the device was lost with a KDA state its recorded rows do not describe -- stopping "
                        "(COLI_VK_CHAIN=0 keeps the state on the CPU)\n", nm);
        exit(1);
    }
    int n = start - ch->rec_base;
    fprintf(stderr, "[VK] %s chain: %s; rebuilding the state of %d positions on the host's path, "
                    "which runs from here on\n", nm, vkc_lost_any() ? "the device was lost" : "the chain stopped, the device stays", n);
    /* the devices' layers only: a partial chain's CPU layers ran every position already */
    if (n <= 0) return;
    float *xs = malloc((size_t)n * H * D * sizeof(float)), *xn = malloc((size_t)n * H * D * sizeof(float));
    if (!xs || !xn) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    for (int t = 0; t < n; t++) for (int h = 0; h < H; h++)
        memcpy(xs + ((size_t)t * H + h) * D, ch->rec + (size_t)t * D, (size_t)D * sizeof(float));
    run_layers(m, s, xs, xn, n, ch->rec_base, 0, hi);
    free(xs); free(xn);
}

/* The prompt block forward_prefill hands the chain: its chunk, when the chain runs with
 * a chunk from the budget (vkc_chunk_auto), the smaller of the two chains'; 0 =
 * forward_prefill's own (GLM53_PREFILL_CHUNK). */
static int g53c_prefill_rows(GModel *m, GSession *s, int n) {
    G53Chain *ch = g_g53c, *ch2 = g_g53c2;
    if (!g_vk_chain || !ch || !ch->ok || ch->failed || !vkc_chunk_auto()) return 0;
    if (!g53c_mirror(ch, m, s->filled + n, s->cap, 1)) return 0;
    int rows = g53c_rows(ch, m, s->cap);
    if (ch->ks.on && rows > ch->ks.chunk) rows = ch->ks.chunk;
    if (ch->icap < ch->cap && rows > ch->icap - 2 * m->c.index_kpool) rows = ch->icap - 2 * m->c.index_kpool;
    if (ch2 && ch2->ok && !ch2->failed) {
        vkc_device(1);
        if (g53c_mirror(ch2, m, s->filled + n, s->cap, 1)) {
            int r2 = g53c_rows(ch2, m, s->cap);
            if (ch2->ks.on && r2 > ch2->ks.chunk) r2 = ch2->ks.chunk;
            if (ch2->icap < ch2->cap && r2 > ch2->icap - 2 * m->c.index_kpool) r2 = ch2->icap - 2 * m->c.index_kpool;
            if (r2 < rows) rows = r2;
        }
        vkc_device(0);
    }
    return rows;
}
/* One chain's layers (lo..lo+n-1, on its device, current) for n rows of `streams` (the
 * session's positions start..), the streams after the last of them back into it. Returns
 * ch->n; 0 = not taken: memory refused (the streams untouched), or *lost = 1: a frame
 * failed (the device marked lost); -1 = g_layer_halt stopped it between two layers (the
 * device idle, the streams untouched). */
static int g53c_forward_seg(GModel *m, GSession *s, G53Chain *ch, float *streams, int n, int start, int *lost) {
    *lost = 0;
    const Cfg *c = &m->c; int D = c->hidden, H = c->hc_mult, HD = H * D, lo = ch->lo, hi = lo + ch->n;
    int mirror_ok = g53c_mirror(ch, m, start + n, s->cap, 1);
    int CH = mirror_ok ? g53c_rows(ch, m, s->cap) : 1, rows = n < CH ? n : CH;
    if (ch->ks.on && rows > ch->ks.chunk) rows = ch->ks.chunk;   /* a step's rows fit the split's window */
    if (ch->icap < ch->cap && rows > ch->icap - 2 * m->c.index_kpool) rows = ch->icap - 2 * m->c.index_kpool;   /* and the index keys' */
    if (!mirror_ok || !g53c_scratch(ch, m, rows, start + n)) {
        fprintf(stderr, "[VK] %s chain: device memory for %d rows at %d positions refused; per-matrix path\n",
                g53c_name(ch), rows, start + n);
        return 0;
    }
    vkc_gemm_rows(-1);
    /* the final streams wait here until every chunk is through: a lost device leaves
     * the caller's rows the forward's input, for the CPU to run again */
    float *outs = malloc((size_t)n * HD * sizeof(float));
    if (!outs) return 0;
    for (int c0 = 0; c0 < n; c0 += rows) {
        int nr = n - c0 < rows ? n - c0 : rows, pb = start + c0;
        if (!vkc_begin() || !g53c_push(ch, m, s, pb, nr) || !vkc_write(ch->xs, 0, streams + (size_t)c0 * HD, (size_t)nr * HD * sizeof(float)))
            goto lost;
        int ok = 1, pending = 0, pulled = lo;
        for (int i = lo; i < hi && ok; i++) {
            /* between two layers, as run_layers on the CPU: not before the forward's first */
            if (g_layer_halt && (i > lo || c0 > 0 || lo > 0) && g_layer_halt(g_layer_halt_arg)) {
                if (!vkc_finish()) goto lost;
                g_halted_at_layer = i;
                g_halted_on_device = 1;
                free(outs);
                return -1;
            }
            const GLayer *l = &m->layer[i];
            if (pending) {                       /* the FFN branch of the layer before: shared + routed, written back */
                VkcEw add = {VKC_EW_ADD, nr * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                ok = vkc_ew(ch->br, ch->ds, ch->routed, NULL, NULL, &add) && g53c_post(ch, m, nr);
                pending = 0;
            }
            double ta = now_s();
            ok = ok && g53c_pre(ch, m, ch->fna[i], ch->o_hca[i], ch->o_in[i], nr) &&
                 (c->is_full[i] ? g53c_mla(ch, m, s, l, i, nr, pb) : g53c_kda(ch, m, l, i, nr)) &&
                 g53c_post(ch, m, nr) &&
                 g53c_pre(ch, m, ch->fnf[i], ch->o_hcf[i], ch->o_post[i], nr);
            if (!ok) break;
            if (i < c->first_dense) {
                ok = g53c_mlp(ch, m, &l->dg, &l->du, &l->dd, ch->br, nr) && g53c_post(ch, m, nr);
                m->t_attn += now_s() - ta;
                continue;
            }
            /* A1; while it runs, the tier loads the experts this layer will likely
             * stream (a big prompt chunk only) */
            ok = vkc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)nr * D) && vkc_submit(0);
            if (ok) vkt_stream_prefetch(i, nr);
            ok = ok && vkc_finish();
            m->t_attn += now_s() - ta;
            if (!ok) break;
            g53c_pull(ch, m, s, pulled, i + 1, pb, nr); pulled = i + 1;
            /* A2: the shared expert, while the host computes the routed experts */
            ok = vkc_begin() && g53c_mlp(ch, m, &l->rg, &l->ru, &l->rd, ch->ds, nr) && vkc_submit(0);
            double t1 = now_s();
            ffn_layer_ex(m, l, i, (const float *)vkc_ptr(ch->h2d), nr, ch->host_routed, 0);
            memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)nr * D * sizeof(float));
            double dt = now_s() - t1; ch->host_ms += dt * 1e3; m->t_ffn += dt;
            ok = ok && vkc_begin();
            pending = 1;
        }
        if (ok && pending) {
            VkcEw add = {VKC_EW_ADD, nr * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
            ok = vkc_ew(ch->br, ch->ds, ch->routed, NULL, NULL, &add) && g53c_post(ch, m, nr);
        }
        ok = ok && vkc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD) && vkc_submit(1);
        if (!ok) goto lost;
        g53c_pull(ch, m, s, pulled, hi, pb, nr);
        memcpy(outs + (size_t)c0 * HD, vkc_ptr(ch->xd), (size_t)nr * HD * sizeof(float));
        for (int i = lo; i < hi; i++) if (c->is_full[i]) { ch->kv_valid[i] = pb + nr; vkc_kv_done(&ch->ks, ch->mla_ord[i], pb + nr); }
        ch->where = G53C_DEV;
    }
    memcpy(streams, outs, (size_t)n * HD * sizeof(float));
    free(outs);
    ch->forwards++;
    return ch->n;
lost:   /* a frame failed: the device is gone (or would not take a command) */
    free(outs);
    vkc_frame_failed("glm53", start, n);   /* the device lost only when it said so (#2793) */
    *lost = 1;
    return 0;
}
/* The devices' layers (every layer, or the first N of a partial chain, and the second
 * device's after them) for n rows of `streams` (the session's positions start..), the
 * streams after the last of them back into it. Returns how many layers ran: L, or fewer
 * (run_layers goes on from there on the CPU); 0 = not taken: the CPU runs the layers
 * (streams as they came in); -1 = stopped between layers (g53c_halted: the chunk is the
 * caller's to throw away). */
static int g53c_forward(GModel *m, GSession *s, float *streams, int n, int start) {
    G53Chain *ch = g_g53c, *ch2 = g_g53c2;
    if (!g_vk_chain || !ch || !ch->ok || ch->failed) return 0;
    if (g_vk_chain == COLI_VK_CHAIN_PREFILL && n <= 2) return 0;
    if (ch2 && (!ch2->ok || ch2->failed || ch2->lo != ch->lo + ch->n)) ch2 = NULL;
    const Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, H = c->hc_mult, HD = H * D;
    if (ch->owner != s && g53c_places_want(ch) && g53c_place_enter(ch, m, s)) {
        /* its place: its state and rows on the device as it left them */
    } else if (ch->owner != s) {                /* another session takes the devices */
        if (ch->owner) g53c_sync_host(m, ch->owner);
        for (int d = 0; d < 2; d++) {
            G53Chain *x = g53c_of(d);
            if (!x || !x->ok) continue;
            x->owner = s; x->where = G53C_HOST;
            for (int i = 0; i < L; i++) x->kv_valid[i] = x->pool_valid[i] = 0;
            vkc_kv_reset(&x->ks);
        }
    }
    int dev0 = ch->where == G53C_DEV, dev2 = ch2 && ch2->where == G53C_DEV;
    int lost2 = 0;
    if (ch2) { vkc_device(1); lost2 = vkc_lost(); vkc_device(0); }
    if (vkc_lost() || lost2) { g53c_recover(m, s, start, dev0, dev2, lost2 ? ch2 : ch); return 0; }
    /* the input rows, for a rebuild should a device go: from the position where the
     * host's KDA state is current (here, when the devices take it up now) */
    if (ch->where == G53C_HOST) g53c_rec_reset(ch, start);
    else if (ch->rec_ok && start != ch->rec_base + ch->rec_len) {
        if (start < ch->rec_base + ch->rec_len && start >= ch->rec_base) ch->rec_len = start - ch->rec_base;
        else ch->rec_ok = 0;
    }
    if (ch->rec_ok) {
        if (ch->rec_len + n > ch->rec_cap) {
            int nc = ch->rec_cap ? ch->rec_cap : 256; while (nc < ch->rec_len + n) nc *= 2;
            float *r = realloc(ch->rec, (size_t)nc * D * sizeof(float));
            if (!r) ch->rec_ok = 0; else { ch->rec = r; ch->rec_cap = nc; }
        }
        if (ch->rec_ok) {
            for (int t = 0; t < n; t++) memcpy(ch->rec + (size_t)(ch->rec_len + t) * D, streams + (size_t)t * HD, (size_t)D * sizeof(float));
            ch->rec_len += n;
        }
    }
    /* the streams as they came in: the primary's replace them, and if the second device
     * is lost the CPU runs the forward again from these */
    float *keep = ch2 ? malloc((size_t)n * HD * sizeof(float)) : NULL;
    if (ch2 && !keep) ch2 = NULL;
    if (keep) memcpy(keep, streams, (size_t)n * HD * sizeof(float));
    int lost = 0;
    int done = g53c_forward_seg(m, s, ch, streams, n, start, &lost);
    if (done < 0) { free(keep); g53c_halted(m, s, start); return -1; }
    if (!done) {
        free(keep);
        if (lost) { g53c_recover(m, s, start, dev0, dev2, ch); return 0; }
        g53c_cpu_step(m, s, start);   /* memory refused: the CPU from here on, the state current first */
        ch->failed = 1; g_vk_chain = 0;
        return 0;
    }
    if (!ch2) return done;
    vkc_device(1);
    int done2 = g53c_forward_seg(m, s, ch2, streams, n, start, &lost);
    vkc_device(0);
    if (done2 < 0) { free(keep); g53c_halted(m, s, start); return -1; }
    if (lost) {
        memcpy(streams, keep, (size_t)n * HD * sizeof(float));
        free(keep);
        g53c_recover(m, s, start, dev0, dev2, ch2);
        return 0;
    }
    if (!done2) {   /* memory refused there: its layers on the CPU from this step on, their state current first */
        if (!g53c_sync_one(m, s, ch2)) {   /* lost on the way: the CPU runs the forward again, from its input */
            memcpy(streams, keep, (size_t)n * HD * sizeof(float));
            free(keep);
            g53c_recover(m, s, start, dev0, dev2, ch2);
            return 0;
        }
        free(keep);
        g53c_cpu_one(m, ch2, start);
        ch2->failed = 1;
        return done;
    }
    free(keep);
    return done + done2;
}

static void g53c_report(void) {
    for (int d = 0; d < 2; d++) {
        G53Chain *ch = g53c_of(d);
        if (!ch || !ch->ok || !ch->forwards) continue;
        int was = vkc_device(d);
        VkcStats st; vkc_stats(&st);
        fprintf(stderr, "[VK] %s chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                        "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %.1f MiB on the device\n",
                g53c_name(ch), ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, ch->host_ms,
                st.dev_bytes / 1048576.0);
        vkc_kv_report(&ch->ks);
        vkc_prof_print();
        vkc_device(was);
    }
}

/* COLI_VK_CHAIN at load, once the device is open (model_load_range): before the expert
 * cache sizes itself from the free memory and before the tier (the trunk's device copies
 * count as used): the decision, the pipelines, the fit (how many layers the device holds),
 * COLI_VK_DENSE_HOST's decision for those layers (g53_dho_start), the tensors layer by
 * layer, then the head's host copy (g53_dho_finish). Without a fit (the chain off)
 * g53_dho_start does as before. */
static void g53c_start(GModel *m) {
    if (!g_vk_ready) return;
    const Cfg *c = &m->c;
    int tier_on = vkt_wanted() && m->streaming && c->n_experts > 0 && c->swiglu_limit > 0.f;
    if (!m->has_io || m->layer_begin != 0 || m->layer_end != c->n_layers) return;   /* a segment: no chain, no drop */
    int on = coli_vk_chain_decide("glm53", tier_on, COLI_VK_CHAIN_UNMEASURED);
    const char *no = NULL;
    const char *why = on ? g53c_check(m) : NULL;
    if (why) fprintf(stderr, "[VK] glm53 chain: %s; per-matrix path\n", why);
    /* the fit before anything of the chain is on the device (its pools' first blocks are
     * the fit's own granularity, as coli plan counts them) */
    if (on && !why) g53c_fit_plan(m);
    if (on && !(g_g53c_inited = vkc_init())) no = "the chain's pipelines did not come up";
    if (on && !no && !(vkc_mla_ready() && vkc_kda_ready() && vkc_mhc_ready()))
        no = "the MLA, KDA or mHC shaders are missing";
    if (no) fprintf(stderr, "[VK] glm53: %s: the dense chain stays off\n", no);
    if (no) g_g53c_fitted = 0;   /* no chain after all: everything as before */
    g53_dho_start(m, tier_on, g_g53c_fitted ? g_g53c_fit.n : -1, g_g53c_fitted ? g_g53c_fit.tail : 1);
    if (!g_g53c_fitted) return;
    int n0 = g_g53c_fit.n;
    if (g_g53c_fit.n > 0 && g53c_setup(m)) g_vk_chain = on;
    if (g_g53c_fit2_on) {
        vkc_device(1);
        if (!g_vk_chain || !g_g53c || g_g53c->n < n0) {
            /* the primary placed fewer layers than its fit: the second device's would not
             * follow them, so they stay on the CPU too */
            fprintf(stderr, "[VK] glm53 chain: the primary device stopped before layer %d; layers %d..%d stay on the CPU, "
                            "not on the second device\n", n0, n0, n0 + g_g53c_fit2.n - 1);
            g_g53c_fit2_on = 0;
            vkc_shutdown();
        } else {
            if (!g53c_setup_dev(m, 1)) { g_g53c_fit2_on = 0; vkc_shutdown(); }
            vkc_fit_placed("glm53 dev2", &g_g53c_fit2);
        }
        vkc_device(0);
    }
    g_g53_partial = vkc_fit_partial(&g_g53c_fit);
    for (int i = 0; i < g_g53c_fit.n; i++) g_g53c_lazy += g_g53c_mir[i];   /* for the tier (glm53_vk_tier_start) */
    for (int i = 0; i < g_g53c_fit.n; i++) g_g53c_mir_sum += g_g53c_mir[i];   /* a whole chain's mirrors, planned (g53_tier_dense_bytes) */
    vkc_fit_placed("glm53", &g_g53c_fit);
    g53_dho_finish(m, g_g53c_fit.n, g_g53c_fit.tail, g_g53_partial);
}
/* A partial chain at exit: the matrices the device holds, which must be the ones the
 * setup placed (the per-matrix path put nothing of a CPU layer or the head there). */
static void g53c_held_atexit(void) {
    size_t w = 0, nt = 0;
    coli_vk_mem_info(&w, &nt);
    fprintf(stderr, "[VK] glm53 chain: %d of %d layers held at exit: %zu B of matrices on the device\n",
            g_g53c_fit.n, g_g53c_fit.L, w);
}
/* After the tier's: at exit the chain goes before the device. */
static void g53c_atexit(void) {
    if (g_g53c_inited) atexit(vkc_shutdown_all);
    if (g_g53c_fitted && g_g53_partial) atexit(g53c_held_atexit);
}
