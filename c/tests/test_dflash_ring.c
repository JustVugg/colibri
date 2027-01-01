/* DFlash2's drafter cache as a ring of its sliding window (dflash_cuda.h, df_window), without a device: the
 * chain's ops are host stand-ins, every K and V row carries its position and token, and the attention's checks
 * that each of a block's queries reads the positions its window has, each holding the row last verified there.
 *   steady   a prompt in chunks (one longer than the ring), then verifies that keep part of their rows;
 *   random   the same with conversations going back, starting over and growing the context;
 *   back     further back than the ring's rows: drafts over the rows from there on, then the whole window again;
 *   store    a prefix's rows saved and loaded back over another conversation's;
 *   whole    no window: the cache holds every position and the plain attention reads it;
 *   config   which configs give a window.
 *   make tests/test_dflash_ring && ./tests/test_dflash_ring */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../st.h"
#include "../json.h"
#include "../cuda_chain.h"
static double now_s(void) { return 0.0; }   /* the engine's, as falloc */
static float *falloc(int64_t n) { return (float *)calloc((size_t)n, sizeof(float)); }
#define DF_RING_ROWS 568   /* the engine's 8192: a ring this test's positions wrap */
#include "../dflash_cuda.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 10) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

enum { HD = 4, KVH = 2, HN = 4, LN = 2, DM = 32, BS = 16, WIN = 40, CTX = 3000, TOKS = 60 };
struct CcBuf { size_t bytes; float *p; };
static int g_tok[CTX + BS + 1];      /* the verified token at each position */
static int g_block = -1, g_pos0;     /* a block's first position while one is drafted; a chunk's */
static int g_window, g_lo, g_causal, g_attns, g_wr;   /* g_lo: the first position the ring still has */
static char g_k, g_v, g_other;       /* the tensors the matmuls name */

static float tag_ctx(int p) { return (float)(p * 64 + g_tok[p]); }
static float tag_blk(int p) { return (float)(p * 64 + 63); }

static CcBuf *g_whole;                /* the cache f_attn_wr found without a row never written */
/* new memory is not a number: a cache row nobody wrote */
static CcBuf *f_buf(size_t b, int kind) {
    (void)kind; CcBuf *x = (CcBuf *)calloc(1, sizeof *x); x->bytes = b; x->p = (float *)malloc(b + 64); memset(x->p, 0xff, b + 64); g_whole = NULL; return x;
}
static void f_free(CcBuf *b) { free(b->p); free(b); }
static int f_reserve(CcBuf **b, size_t n, int kind) { if (*b && (*b)->bytes >= n) return 1; if (*b) f_free(*b); *b = f_buf(n, kind); return 1; }
static void *f_ptr(const CcBuf *b) { return b->p; }
static int f_begin(void) { return 1; }
static int f_submit(int w) { (void)w; return 1; }
static int f_copy(CcBuf *d, size_t doff, CcBuf *s, size_t soff, size_t n) {
    if ((doff + n) * 4 > d->bytes || (soff + n) * 4 > s->bytes) { CHECK(0, "copy out of bounds"); return 0; }
    memmove(d->p + doff, s->p + soff, n * 4); return 1;
}
static int f_zero(CcBuf *d, size_t off, size_t n) { if ((off + n) * 4 > d->bytes) { CHECK(0, "zero out of bounds"); return 0; } memset(d->p + off, 0, n * 4); return 1; }
/* the backend copies the regions at once: two of them to one row are a race */
static int f_regions(CcBuf *d, CcBuf *s, const CcRegion *r, int n) {
    static unsigned char seen[(size_t)LN * KVH * CTX]; memset(seen, 0, sizeof seen);
    for (int i = 0; i < n; i++) { CHECK(r[i].dst / HD < sizeof seen && !seen[r[i].dst / HD]++, "two rows of a copy to %zu", (size_t)r[i].dst); }
    for (int i = 0; i < n; i++) if (!f_copy(d, r[i].dst, s, r[i].src, r[i].n)) return 0;
    return 1;
}
static int f_write(CcBuf *d, size_t off, const void *s, size_t b) { if (off * 4 + b > d->bytes) { CHECK(0, "write out of bounds"); return 0; } memcpy(d->p + off, s, b); return 1; }
static int f_read(CcBuf *s, size_t off, void *d, size_t b) { if (off * 4 + b > s->bytes) { CHECK(0, "read out of bounds"); return 0; } memcpy(d, s->p + off, b); return 1; }
static int f_matmul(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    (void)x; (void)xo;
    if ((char *)t != &g_k && (char *)t != &g_v) return 1;
    for (int s = 0; s < S; s++) for (int h = 0; h < KVH; h++)
        y->p[yo + (size_t)(s * KVH + h) * HD] = g_block >= 0 ? tag_blk(g_block + s) : tag_ctx(g_pos0 + s);
    return 1;
}
static int f_norm(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) { (void)x; (void)w; (void)y; (void)p; return 1; }
static int f_rope(CcBuf *x, CcBuf *cs, const CcRope *p) { (void)x; (void)cs; (void)p; return 1; }
static int f_ew(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *c, CcBuf *e, const CcEw *p) { (void)y; (void)a; (void)b; (void)c; (void)e; (void)p; return 1; }
static int f_yes(void) { return 1; }
static int f_dfconv(CcBuf *x, CcBuf *kp, CcBuf *prm, CcBuf *y, const CcDfConv *p) { (void)x; (void)kp; (void)prm; (void)y; (void)p; return 1; }
static int f_dftopk(CcBuf *x, CcBuf *sc, CcBuf *out, const CcDfTopk *p) { (void)x; (void)sc; (void)out; (void)p; return 1; }
static int f_dftap(CcBuf *x, CcBuf *y, const CcDfTap *p) { (void)x; (void)y; (void)p; return 1; }
static int f_pick(CcBuf *l, size_t off, CcBuf *out, int n, int rows) { (void)l; (void)off; (void)n; memset(out->p, 0, (size_t)rows * 8); return 1; }

static void reads(CcBuf *kc, CcBuf *vc, const CcAttn *a, int win, int ring) {
    g_attns++;
    for (int s = 0; s < a->S; s++) {
        const int P = a->pos_base + s, r = (a->q_off + s * a->q_row) / (HN * HD);
        const int first = win > 0 && P + 1 > win ? P + 1 - win : 0, own = g_block + r;
        int want0 = g_window && own + 1 > g_window ? own + 1 - g_window : 0;
        if (g_causal ? g_block + 1 - g_window < g_lo && g_lo > 0 : want0 < g_lo) want0 = g_lo + (g_causal ? r : 0);
        CHECK(first == want0, "row %d at %d reads from %d, not %d", r, own, first, want0);
        CHECK(ring || P < a->cap, "position %d past a cache of %d", P, a->cap);
        for (int h = 0; h < a->KVH; h++) for (int p = first; p <= P; p++) {
            const size_t at = (size_t)(h * a->cap + (ring ? p % ring : p)) * a->hd;
            const float want = p >= g_block ? tag_blk(p) : tag_ctx(p);
            CHECK(kc->p[a->k_off + at] == want && vc->p[a->v_off + at] == want, "block at %d, row %d, head %d, position %d: %g, not %g",
                  g_block, r, h, p, kc->p[a->k_off + at], want);
        }
    }
}
static int f_attn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *g, CcBuf *sel, const CcAttn *a) {
    (void)q; (void)o; (void)g; (void)sel; CHECK(!g_window, "the plain attention with a window"); reads(kc, vc, a, 0, 0); return 1;
}
static int f_attn_wr(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *g, CcBuf *snk, const CcAttnW *w, int ring) {
    (void)q; (void)o; (void)g; (void)snk; g_wr++;
    if (ring && (ring != w->a.cap || w->win < 1 || ring < w->win + w->a.S - 1)) { CHECK(0, "ring %d, cap %d, window %d", ring, w->a.cap, w->win); return 0; }   /* the backend's own check */
    /* the tensor cores load whole blocks of keys: a masked one that is not a number would spoil the sum */
    if (g_whole != kc) { g_whole = kc; size_t bad = 0; for (size_t i = 0; i < kc->bytes / 4; i += HD) bad += kc->p[i] != kc->p[i] || vc->p[i] != vc->p[i]; CHECK(!bad, "%zu rows of the cache never written", bad); }
    reads(kc, vc, &w->a, w->win, ring); return 1;
}
static const ColiCudaChainOps g_ops = {
    .size = sizeof(ColiCudaChainOps), .buf = f_buf, .free = f_free, .reserve = f_reserve, .ptr = f_ptr, .begin = f_begin, .submit = f_submit,
    .copy = f_copy, .zero = f_zero, .copy_regions = f_regions, .write = f_write, .read = f_read, .matmul = f_matmul, .norm = f_norm, .rope = f_rope,
    .attn = f_attn, .ew = f_ew, .attn_wr = f_attn_wr, .dflash = f_yes, .dfconv = f_dfconv, .dftopk = f_dftopk, .dftap = f_dftap, .pick_rows = f_pick };
const ColiCudaChainOps *coli_cuda_chain_ops(void) { return &g_ops; }
/* df_load's and df_free's, which the test does not run */
void coli_cuda_tensor_free(ColiCudaTensor *t) { (void)t; }

static void drafter(DfDrafter *d, int window) {
    memset(d, 0, sizeof *d);
    d->causal = g_causal;
    d->on = 1; d->D = DM; d->L = LN; d->H = HN; d->KV = KVH; d->hd = HD; d->I = 32; d->bs = BS; d->gs = 16; d->G = DM / 16;
    d->V = 64; d->nt = 1; d->topk = 1; d->rank = 1; d->window = g_window = window;
    for (int l = 0; l < LN; l++) {
        DfLayer *y = &d->ly[l];
        y->q = y->o = y->gate = y->up = y->down = y->acp = y->mcp = (ColiCudaTensor *)&g_other;
        y->k = (ColiCudaTensor *)&g_k; y->v = (ColiCudaTensor *)&g_v;
    }
    CcBuf **b[] = {&d->prm, &d->h, &d->n, &d->a, &d->t, &d->kp, &d->qb, &d->kb, &d->vb, &d->att, &d->g, &d->u, &d->sw, &d->cs, &d->fin, &d->lg, &d->pick, &d->up};
    for (size_t i = 0; i < sizeof b / sizeof *b; i++) *b[i] = f_buf(16384, 0);
    d->mask_row = (float *)calloc(DM, 4);
}
/* a forward of S tokens at pos in chunks of rows: the chain's calls, then df_note */
static void forward(DfDrafter *d, int *fed, int pos, int S, int chunk) {
    for (int i = 0; i < S; i++) g_tok[pos + i] = rand() % TOKS;
    for (int c = 0; c < S; c += chunk) {
        const int n = S - c < chunk ? S - c : chunk;
        g_pos0 = pos + c; g_block = -1;
        CHECK(df_ctx(d, n, pos + c), "df_ctx %d rows at %d", n, pos + c);
    }
    df_note(d, g_tok + pos, S, pos, fed, pos);
    memcpy(fed + pos, g_tok + pos, (size_t)S * sizeof(int));
}
static int draft(DfDrafter *d, int pos) {
    float emb[DM] = {0}, pr[BS]; int out[BS];
    if (!df_ready(d, pos)) return 0;
    g_block = pos; g_lo = d->lo;
    if (pos + BS > d->hi && pos + BS - d->cap > g_lo) g_lo = pos + BS - d->cap;   /* the block's own rows push the oldest out */
    const int k = df_draft(d, emb, 1, pos, 7, out, pr);
    g_block = -1;
    CHECK(k == 7, "a block at %d gave %d drafts", pos, k);
    return 1;
}
static void drop(DfDrafter *d) { for (int l = 0; l < LN; l++) memset(&d->ly[l], 0, sizeof d->ly[l]); d->fc = d->hp = NULL; df_free(d); }

static void steady(int window) {
    DfDrafter d; static int fed[CTX + BS];
    drafter(&d, window);
    CHECK(df_reserve(&d, 700, CTX), "reserve");
    CHECK(d.cap == (window ? DF_RING_ROWS : CTX), "cap %d", d.cap);
    int pos = 0; const int prompt[] = {1, 30, 700, 64, 9};
    for (int i = 0; i < 5; i++) { forward(&d, fed, pos, prompt[i], 700); pos += prompt[i]; CHECK(draft(&d, pos), "no block after the prompt at %d", pos); }
    while (pos + BS <= CTX) {
        CHECK(draft(&d, pos), "no block at %d", pos);
        const int S = 1 + rand() % 8 < CTX - pos ? 8 < CTX - pos ? 8 : CTX - pos : 1;
        forward(&d, fed, pos, S, 700);
        pos += 1 + rand() % S;   /* the rows that stand */
    }
    drop(&d);
}
/* a context the ring's rows, or the window's, do not fit: the cache holds every position */
static void small(int ctx) {
    DfDrafter d; static int fed[CTX + BS];
    drafter(&d, WIN);
    CHECK(df_reserve(&d, 64, ctx) && d.cap == ctx, "cap %d for %d positions", d.cap, ctx);
    forward(&d, fed, 0, 3, 64);
    for (int pos = 3; pos + BS <= ctx; pos++) { CHECK(draft(&d, pos), "no block at %d of %d", pos, ctx); forward(&d, fed, pos, 1, 64); }
    CHECK(!df_ready(&d, ctx - BS + 1), "a block past the context");
    drop(&d);
}
/* going back: the ring's other rows still hold the window; further back the drafts read the rows from there on */
static void back(void) {
    DfDrafter d; static int fed[CTX + BS]; DfRows r;
    drafter(&d, WIN);
    CHECK(df_reserve(&d, 64, CTX), "reserve");
    forward(&d, fed, 0, 2000, 64);
    const int room = DF_RING_ROWS - WIN - DF_MAX_B;
    CHECK(draft(&d, 2000 - room) && df_first(&d, 2000 - room) == 2001 - room - WIN, "no whole window %d positions back", room);
    CHECK(!df_ready(&d, 1000), "a block over rows the ring lost");
    CHECK(!df_rows_save(&d, g_tok, 1000, &r) && !r.k, "saved rows the ring lost");
    CHECK(df_rows_save(&d, g_tok, 1700, &r), "save an earlier prefix"); df_rows_free(&r);
    CHECK(!df_ready(&d, 2000 - DF_RING_ROWS), "a block with no row before it");
    forward(&d, fed, 1000, 8, 64); CHECK(draft(&d, 1008) && df_first(&d, 1008) == 1000, "no block over the 8 rows fed since");
    CHECK(df_rows_save(&d, g_tok, 1008, &r) && r.lo == 1000 && r.n == 1008, "the 8 rows saved");
    forward(&d, fed, 0, 1200, 64); CHECK(df_rows_load(&d, &r, fed), "and loaded");
    df_rows_free(&r);
    forward(&d, fed, 1008, WIN, 64); CHECK(draft(&d, 1008 + WIN) && df_first(&d, 1008 + WIN) == 1009, "no whole window past the position gone back to");
    drop(&d);
}
static void wander(void) {
    DfDrafter d; static int fed[CTX + BS];
    drafter(&d, WIN);
    int ctx = 100, pos = 0, len = 0, blocks = 0;
    CHECK(df_reserve(&d, 64, ctx), "reserve");
    for (int i = 0; i < 60000; i++) {
        const int w = rand() % 100;
        if (w == 0) { pos = 0; len = 0; }                                      /* another conversation */
        else if (w == 1 && len > 1) pos = 1 + rand() % len;                    /* an earlier position */
        else if (w == 2 && ctx < CTX) { ctx += rand() % 400; if (ctx > CTX) ctx = CTX; CHECK(df_reserve(&d, 64, ctx), "grow"); }
        if (pos >= ctx) { pos = 0; len = 0; }
        blocks += draft(&d, pos);
        int S = pos == 0 ? 1 + rand() % 900 : 1 + rand() % 8;
        if (S > ctx - pos) S = ctx - pos;
        forward(&d, fed, pos, S, 1 + rand() % 64);
        len = pos + S; pos = pos == 0 ? S : pos + 1 + rand() % S;
    }
    CHECK(blocks > 40000, "only %d blocks", blocks);
    drop(&d);
}
static void store(int window) {
    DfDrafter d; static int fed[CTX + BS], keep[CTX + BS]; DfRows r;
    drafter(&d, window);
    CHECK(df_reserve(&d, 64, CTX), "reserve");
    const int at[] = {5, WIN - 1, WIN, 200, 568, 1700};
    for (int i = 0; i < 6; i++) {
        const int n = at[i];
        forward(&d, fed, 0, n, 64); memcpy(keep, g_tok, sizeof keep);
        CHECK(df_rows_save(&d, g_tok, n, &r), "save %d", n);
        CHECK(df_rows_bytes(&r) == 2u * (size_t)(window && n >= WIN ? WIN - 1 : n) * LN * KVH * HD * 4, "%zu bytes at %d", df_rows_bytes(&r), n);
        forward(&d, fed, 0, 2000, 64);
        memcpy(g_tok, keep, sizeof keep); memcpy(fed, keep, sizeof keep);
        CHECK(df_rows_load(&d, &r, g_tok), "load %d", n);
        CHECK(draft(&d, n), "no block at the restored %d", n);
        /* before the restored prefix's end: only over its own rows (a block's rows go where it is: loaded again) */
        if (n > 20) { draft(&d, n - 20); CHECK(df_rows_load(&d, &r, g_tok), "load %d again", n); }
        forward(&d, fed, n, 8, 64); CHECK(draft(&d, n + 3), "no block past the restored %d", n);
        df_rows_free(&r);
    }
    drop(&d);
}
static int window_of(const char *txt, int L) {
    char *arena = NULL; jval *c = json_parse(txt, &arena); const int w = df_window(c, L);
    json_free(c); free(arena); return w;
}
static void config(void) {
#define ST "\"sliding_attention\""
    CHECK(window_of("{\"use_sliding_window\":true,\"sliding_window\":2048,\"layer_types\":[" ST "," ST "]}", 2) == 2048, "every layer's window");
    CHECK(window_of("{\"use_sliding_window\":false,\"sliding_window\":2048,\"layer_types\":[" ST "," ST "]}", 2) == 0, "off");
    CHECK(window_of("{\"sliding_window\":2048,\"layer_types\":[" ST "," ST "]}", 2) == 0, "unsaid");
    CHECK(window_of("{\"use_sliding_window\":true,\"sliding_window\":2048,\"layer_types\":[" ST ",\"full_attention\"]}", 2) == 0, "mixed");
    CHECK(window_of("{\"use_sliding_window\":true,\"sliding_window\":null,\"layer_types\":[" ST "," ST "]}", 2) == 0, "null");
    CHECK(window_of("{\"use_sliding_window\":true,\"sliding_window\":2048}", 2) == 0, "no types");
}
int main(void) {
    srand(1);
    for (g_causal = 0; g_causal < 2; g_causal++) { steady(WIN); back(); wander(); store(WIN); }
    g_causal = 0;
    CHECK(g_wr == g_attns && g_wr > 0, "the ring's attention %d of %d", g_wr, g_attns);
    small(45); small(60); small(DF_RING_ROWS); config();
    g_wr = 0; steady(0); store(0); CHECK(g_wr == 0, "no window, %d calls of the ring's attention", g_wr);
    if (fails) { printf("test_dflash_ring: %d failure(s)\n", fails); return 1; }
    printf("test_dflash_ring: ok (%d attention calls checked)\n", g_attns);
    return 0;
}
