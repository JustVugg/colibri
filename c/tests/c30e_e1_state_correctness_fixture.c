/* R1a (C30E E1 remaining closure): native state correctness, model-free.
 *
 * Includes the candidate qwen36.c and enters its real deltanet(), ensure_kv()
 * and q36_pcache_store()/q36_pcache_restore() code on tiny synthetic Models.
 * Expected values are hand-computed from the named equations in
 * docs/experiments/C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md section 2
 * (S_d = exp(g) S; delta = beta (v - k^T S_d); S' = S_d + k delta^T;
 * causal conv shifts oldest -> newest), using gate/conv values whose float
 * results are exact: silu(200)=200 and silu(0)=0 (denominator 1+exp(-200)=1),
 * sigmoid(200)=1, sigmoid(-200)=0, exp(-200)=0 (decay 0), exp(0)*softplus(0)
 * gives exp(g)=1/2, and a 200-magnitude axis vector l2-normalises to exactly
 * 1.0f. No sigmoid/projection/transcendental accuracy is inferred beyond
 * those saturated/exact cases, and no second copy of the inference math is
 * used as an oracle: the expected states below are literal constants worked
 * out in the comments.
 *
 * Usage: fixture <outdir>   (prompt-cache files go to <outdir>/promptcache)
 */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

static int failures;
#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "STATE-FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)
#define SECTION(name) do { if (failures == _before) puts(name); else \
    fprintf(stderr, "STATE section failed before: %s\n", name); } while (0)

static void set_dn_dims(Model *m, int vh, int vk, int kd, int vd, int convk, int conv_dim) {
    Cfg *c = &m->c;
    c->dn_vheads = vh; c->dn_kheads = vk; c->dn_kdim = kd; c->dn_vdim = vd;
    c->dn_convk = convk; c->dn_conv_dim = conv_dim;
    m->DN_rec = calloc(1, sizeof(float *));
    m->DN_conv = calloc(1, sizeof(float *));
    m->DN_rec[0] = calloc((size_t)vh * kd * vd, sizeof(float));
    m->DN_conv[0] = calloc((size_t)conv_dim * (convk - 1), sizeof(float));
    CHECK(m->DN_rec && m->DN_conv && m->DN_rec[0] && m->DN_conv[0]);
}

/* Two value heads share one key head (rep=2). Per-channel conv weights are
 * (1,2,3) over ring (oldest,newest); the qkv coefficients and ring seeds sum
 * to acc=200 or acc=0 per channel (see table), so conv_out is exactly
 * [200,0, 200,0, 200,0, 0,200]: q=e0*200, k=e0*200, v_h0=e0*200, v_h1=e1*200.
 * h0: egh=1 (A_log=-200), beta=1 (b=200): kv = row0(S) = [1,2],
 * delta = [199,-2], S' = [200,0; 3,4].
 * h1: egh=1/2 (A_log=0, a+dt=0), beta=0 (b=-200): S' = S/2 = [2.5,3; 3.5,4]. */
static void dn_headed_exact(void) {
    int _before = failures;
    Model m; Layer l;
    memset(&m, 0, sizeof m); memset(&l, 0, sizeof l);
    m.c.n_layers = 1; m.c.hidden = 1; m.c.eps = 1e-6f;
    set_dn_dims(&m, 2, 1, 2, 2, 3, 8);
    float ring_seed[16] = { 20,30, 4,7, 14,3, 9,3, 2,9, 12,6, 1,4, 5,12 };
    float qkv_w[8] = { 40,-6, 60,-5, 60,-8, -3,57 };   /* acc = r0 + 2 r1 + 3 qkv */
    float conv_w[24]; for (int i = 0; i < 8; i++) { conv_w[3*i] = 1; conv_w[3*i+1] = 2; conv_w[3*i+2] = 3; }
    float z_w[4] = {0,0,0,0}, out_w[4] = {0,0,0,0};
    float b_w[2] = {200,-200}, a_w[2] = {0,0}, dt_w[2] = {0,0}, alog_w[2] = {-200,0}, norm_w[2] = {1,1};
    l.dn_qkv.w = qkv_w; l.dn_z.w = z_w; l.dn_out.w = out_w;
    l.dn_b = b_w; l.dn_a = a_w; l.dn_dtbias = dt_w; l.dn_alog = alog_w;
    l.dn_norm = norm_w; l.dn_conv = conv_w;
    memcpy(m.DN_conv[0], ring_seed, sizeof ring_seed);
    float sold[8] = {1,2,3,4, 5,6,7,8};
    memcpy(m.DN_rec[0], sold, sizeof sold);
    float x[1] = {1}, out[1] = {-99};
    deltanet(&m, &l, 0, x, 1, 0, out);
    float expect_rec[8] = {200,0,3,4, 2.5f,3,3.5f,4};
    CHECK(!memcmp(m.DN_rec[0], expect_rec, sizeof expect_rec));
    float expect_ring[16] = { 30,40, 7,-6, 3,60, 3,-5, 9,60, 6,-8, 4,-3, 12,57 };
    CHECK(!memcmp(m.DN_conv[0], expect_ring, sizeof expect_ring));
    CHECK(out[0] == 0.f);
    SECTION("STATE dn-headed-exact PASS");
}

/* Scalar head (kdim=vdim=1): q=k=200 post-conv normalise to 1, v=256,
 * S_old=0, beta=1, egh=1 -> S'=256, out=q S' gated by silu(z=256)=256 with
 * RMSNorm factor 1/256 -> out=256 exactly. A second step with egh=0
 * (a+dt=200 -> softplus=200, g=-200) and beta=0 leaves S'=0. */
static void dn_scalar_exact(void) {
    int _before = failures;
    Model m; Layer l;
    memset(&m, 0, sizeof m); memset(&l, 0, sizeof l);
    m.c.n_layers = 1; m.c.hidden = 1; m.c.eps = 0.f;
    set_dn_dims(&m, 1, 1, 1, 1, 2, 3);
    float ring_seed[3] = {4,8,10};
    float qkv_w[3] = {98,96,123};              /* acc = ring + 2 qkv = 200,200,256 */
    float conv_w[6] = {1,2, 1,2, 1,2};
    float z_w[1] = {256}, out_w[1] = {1};
    float b_w[1] = {200}, a_w[1] = {0}, dt_w[1] = {0}, alog_w[1] = {-200}, norm_w[1] = {1};
    l.dn_qkv.w = qkv_w; l.dn_z.w = z_w; l.dn_out.w = out_w;
    l.dn_b = b_w; l.dn_a = a_w; l.dn_dtbias = dt_w; l.dn_alog = alog_w;
    l.dn_norm = norm_w; l.dn_conv = conv_w;
    memcpy(m.DN_conv[0], ring_seed, sizeof ring_seed);
    float x[1] = {1}, out[1] = {-99};
    deltanet(&m, &l, 0, x, 1, 0, out);
    CHECK(m.DN_rec[0][0] == 256.f);
    CHECK(out[0] == 256.f);
    float expect_ring[3] = {98,96,123};
    CHECK(!memcmp(m.DN_conv[0], expect_ring, sizeof expect_ring));
    alog_w[0] = 0; a_w[0] = 200; b_w[0] = -200;   /* egh = exp(-200) = 0, beta = 0 */
    deltanet(&m, &l, 0, x, 1, 1, out);
    CHECK(m.DN_rec[0][0] == 0.f);
    SECTION("STATE dn-scalar-out-exact PASS");
}

/* Block (S=3 in one call) and ordinary-row (3 x S=1) schedules of the same
 * candidate deltanet() must consume the same ordered state: bitwise equal
 * recurrences, conv rings and outputs from identical seeds. */
static void dn_block_serial(void) {
    int _before = failures;
    enum { H = 4, S = 3 };
    float qkv_w[8*H], z_w[4*H], out_w[H*4], b_w[2*H], a_w[2*H], conv_w[8*3];
    float dt_w[2] = {0.25f,-0.5f}, alog_w[2] = {-0.75f,0.5f}, norm_w[2] = {1.25f,0.75f};
    for (int i = 0; i < 8*H; i++) qkv_w[i] = (float)((i % 5) - 2) * 0.125f;
    for (int i = 0; i < 4*H; i++) z_w[i] = (float)((i % 3) - 1) * 0.25f;
    for (int i = 0; i < H*4; i++) out_w[i] = (float)((i % 7) - 3) * 0.0625f;
    for (int i = 0; i < 2*H; i++) { b_w[i] = (float)((i % 4) - 2) * 0.5f; a_w[i] = (float)((i % 3) - 1) * 0.25f; }
    for (int i = 0; i < 8*3; i++) conv_w[i] = (float)((i % 6) - 2) * 0.125f;
    Layer l; memset(&l, 0, sizeof l);
    l.dn_qkv.w = qkv_w; l.dn_z.w = z_w; l.dn_out.w = out_w;
    l.dn_b = b_w; l.dn_a = a_w; l.dn_dtbias = dt_w; l.dn_alog = alog_w;
    l.dn_norm = norm_w; l.dn_conv = conv_w;
    float rec_seed[8] = {0.5f,-1.25f,2,-0.75f, 1.5f,0.25f,-2,3};
    float conv_seed[16];
    for (int i = 0; i < 16; i++) conv_seed[i] = (float)(i - 8) * 0.375f;
    float xs[S*H] = {1,0.5f,-0.25f,2, -1,1.5f,0.75f,0.125f, 0.25f,-2,1,-0.5f};
    Model mb, ms;
    float out_b[S*H], out_s[S*H];
    for (int rep = 0; rep < 2; rep++) {
        Model *m = rep ? &ms : &mb;
        memset(m, 0, sizeof *m);
        m->c.n_layers = 1; m->c.hidden = H; m->c.eps = 1e-6f;
        set_dn_dims(m, 2, 1, 2, 2, 3, 8);
        memcpy(m->DN_rec[0], rec_seed, sizeof rec_seed);
        memcpy(m->DN_conv[0], conv_seed, sizeof conv_seed);
    }
    deltanet(&mb, &l, 0, xs, S, 0, out_b);
    for (int r = 0; r < S; r++) deltanet(&ms, &l, 0, xs + (size_t)r * H, 1, r, out_s + (size_t)r * H);
    CHECK(!memcmp(out_b, out_s, sizeof out_b));
    CHECK(!memcmp(mb.DN_rec[0], ms.DN_rec[0], sizeof rec_seed));
    CHECK(!memcmp(mb.DN_conv[0], ms.DN_conv[0], sizeof conv_seed));
    SECTION("STATE dn-block-serial-exact PASS");
}

/* ---- KV addressing / growth (candidate f16 KV element size) ---- */
static float kv_expected(int kv, int h, int t, int j, int cold) {
    int v = 100*h + 10*t + j;              /* all values are fp16-exact integers */
    if (!cold) return kv ? 1700.f - v : (float)v;
    return kv ? 1500.f - v : 400.f + v;
}
static void kv_write_rows(Model *m, int layer, int np, int cold) {
    float tmp[4];
    for (int kv = 0; kv < 2; kv++) {
        void *base = kv ? m->V[layer] : m->K[layer];
        for (int t = 0; t < np; t++)
            for (int h = 0; h < m->c.kv_heads; h++) {
                for (int j = 0; j < m->c.k_head_dim; j++) tmp[j] = kv_expected(kv, h, t, j, cold);
                q36_kv_put(base, q36_kv_at(m, layer, h, t), tmp, m->c.k_head_dim);
            }
    }
}
static float kv_read(Model *m, int layer, int kv, int h, int t, int j) {
    float e[64] = {0}; e[j] = 1.f;         /* k_head_dim <= 64 in this fixture */
    return q36_kv_dot(e, kv ? m->V[layer] : m->K[layer], q36_kv_at(m, layer, h, t), m->c.k_head_dim);
}
static void kv_check_rows(Model *m, int layer, int np, int cold) {
    for (int kv = 0; kv < 2; kv++)
        for (int t = 0; t < np; t++)
            for (int h = 0; h < m->c.kv_heads; h++)
                for (int j = 0; j < m->c.k_head_dim; j++)
                    CHECK(kv_read(m, layer, kv, h, t, j) == kv_expected(kv, h, t, j, cold));
}

/* 3 layers: attn, attn, DeltaNet. kv_heads=3, k_head_dim=4, vocab=8. */
static void make_kv_model(Model *m) {
    memset(m, 0, sizeof *m);
    Cfg *c = &m->c;
    c->n_layers = 3; c->hidden = 2; c->vocab = 8; c->topk = 2; c->n_experts = 4;
    c->kv_heads = 3; c->k_head_dim = 4;
    c->dn_vheads = 2; c->dn_kheads = 1; c->dn_kdim = 2; c->dn_vdim = 3;
    c->dn_conv_dim = 5; c->dn_convk = 3;
    c->is_attn = calloc(3, 1);
    c->is_attn[0] = 1; c->is_attn[1] = 1; c->is_attn[2] = 0;
    m->max_t = 1024;
    ensure_kv(m);
    CHECK(m->K && m->V && m->kv_cap == 1024 && m->max_t == 1024);
    m->DN_rec = calloc(3, sizeof(float *));
    m->DN_conv = calloc(3, sizeof(float *));
    m->DN_rec[2] = calloc((size_t)2 * 2 * 3, sizeof(float));
    m->DN_conv[2] = calloc((size_t)5 * 2, sizeof(float));
    CHECK(m->DN_rec && m->DN_conv && m->DN_rec[2] && m->DN_conv[2]);
}
static void free_kv_model(Model *m) {
    if (m->K) for (int i = 0; i < m->c.n_layers; i++) { free(m->K[i]); free(m->V[i]); }
    free(m->K); free(m->V);
    if (m->DN_rec) for (int i = 0; i < m->c.n_layers; i++) free(m->DN_rec[i]);
    if (m->DN_conv) for (int i = 0; i < m->c.n_layers; i++) free(m->DN_conv[i]);
    free(m->DN_rec); free(m->DN_conv);
    free(m->c.is_attn); free(m->attn_sc); free(m->ring_pos); free(m->kvp.fed);
}

static void kv_growth(const int *ids64) {
    int _before = failures;
    Model m; make_kv_model(&m);
    kv_write_rows(&m, 0, 64, 0);
    kv_write_rows(&m, 1, 64, 0);
    kv_prefix_record(&m.kvp, ids64, 0, 64);
    m.kv_len = 64;
    /* addressing: non-ring rows are h-major with stride max_t */
    CHECK(q36_kv_at(&m, 0, 1, 0) == (int64_t)1024 * 4);
    CHECK(q36_kv_at(&m, 0, 2, 63) == ((int64_t)2 * 1024 + 63) * 4);
    /* 1024 -> 1536 growth copies the kept prefix per head at the new stride */
    m.max_t = 1500;
    ensure_kv(&m);
    CHECK(m.kv_cap == 1536 && m.max_t == 1536);
    CHECK(m.kv_len == 64 && m.kvp.len == 64);
    CHECK(!memcmp(m.kvp.fed, ids64, 64 * sizeof(int)));
    kv_check_rows(&m, 0, 64, 0);
    kv_check_rows(&m, 1, 64, 0);
    /* a subsequent shorter request keeps the allocation stride (and rows) */
    m.max_t = 128;
    ensure_kv(&m);
    CHECK(m.max_t == 1536 && m.kv_cap == 1536 && m.kv_len == 64 && m.kvp.len == 64);
    kv_check_rows(&m, 0, 64, 0);
    SECTION("STATE kv-growth-1024-to-1536 PASS");
    free_kv_model(&m);
}

/* ---- prompt-cache I/O and the caller's cold branch ---- */
/* generate()'s branch (qwen36.c): when restore yields no reuse, the caller
 * resets the recurrent state, forgets the prefix record and sets kv_len=0
 * before any consumer can read the (possibly payload-dirtied) buffers. */
static int caller_after_restore(Model *m, int reuse) {
    if (!reuse) { reset_recurrent(m); m->kv_len = 0; }
    return reuse;
}
static void check_cold_reset(Model *m) {
    CHECK(m->kv_len == 0 && m->kvp.len == 0);
    for (int i = 0; i < 12; i++) CHECK(m->DN_rec[2][i] == 0.f);
    for (int i = 0; i < 10; i++) CHECK(m->DN_conv[2][i] == 0.f);
}
static void write_bytes(const char *path, const uint8_t *b, size_t n) {
    FILE *f = fopen(path, "wb"); CHECK(f != NULL); if (!f) return;
    CHECK(fwrite(b, 1, n, f) == n);
    CHECK(fclose(f) == 0);
}
static uint8_t *read_bytes(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb"); CHECK(f != NULL); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)n); CHECK(b != NULL);
    CHECK(fread(b, 1, (size_t)n, f) == (size_t)n);
    fclose(f); *n_out = (size_t)n; return b;
}
static void dirty_model(Model *m) {
    make_kv_model(m);
    size_t bytes = (size_t)m->c.kv_heads * 1024 * m->c.k_head_dim * q36_kv_es();
    for (int i = 0; i < 2; i++) { memset(m->K[i], 0xFF, bytes); memset(m->V[i], 0xFF, bytes); }
    for (int i = 0; i < 12; i++) m->DN_rec[2][i] = -777.f;
    for (int i = 0; i < 10; i++) m->DN_conv[2][i] = -777.f;
}
static void cold_reconstruct_and_check(Model *m) {
    memset(m->DN_rec[2], 0, 12 * sizeof(float));          /* the rewrite's start state */
    kv_write_rows(m, 0, 64, 1);
    kv_write_rows(m, 1, 64, 1);
    kv_check_rows(m, 0, 64, 1);
    kv_check_rows(m, 1, 64, 1);
}

static void pcache_cases(const int *ids64, const char *outdir) {
    int _before;
    Model src; make_kv_model(&src);
    kv_write_rows(&src, 0, 64, 0);
    kv_write_rows(&src, 1, 64, 0);
    float rec_save[12], conv_save[10];
    for (int i = 0; i < 12; i++) { rec_save[i] = (float)(i - 5) * 0.5f; src.DN_rec[2][i] = rec_save[i]; }
    for (int i = 0; i < 10; i++) { conv_save[i] = (float)(i - 4) * 0.25f; src.DN_conv[2][i] = conv_save[i]; }
    float logit[8] = {0.5f,-1.5f,2.25f,0,-0.25f,4,1.125f,-2};
    snprintf(g_pc_dir, sizeof g_pc_dir, "%s/promptcache", outdir);
    q36_pcache_store(&src, ids64, 64, logit);
    char path[4352]; q36_pcache_path(ids64, 64, path, sizeof path);
    size_t file_len = 0; uint8_t *orig = read_bytes(path, &file_len);
    CHECK(orig != NULL && file_len > 400);
    if (!orig) { free_kv_model(&src); return; }

    /* exact restore into a garbage-filled model of the same geometry */
    _before = failures;
    { Model m; dirty_model(&m);
      float *lo = NULL;
      int r = q36_pcache_restore(&m, ids64, 64, &lo);
      CHECK(r == 64 && lo != NULL && !memcmp(lo, logit, sizeof logit));
      free(lo);
      CHECK(!memcmp(m.DN_rec[2], rec_save, sizeof rec_save));
      CHECK(!memcmp(m.DN_conv[2], conv_save, sizeof conv_save));
      kv_check_rows(&m, 0, 64, 0);
      kv_check_rows(&m, 1, 64, 0);
      CHECK(m.kv_len == 64 && m.kvp.len == 64 && !memcmp(m.kvp.fed, ids64, 64 * sizeof(int)));
      SECTION("STATE pcache-exact-restore PASS");
      free_kv_model(&m); }

    /* wrong token ids: probe mismatch, buffers untouched, caller cold branch */
    _before = failures;
    { int bad[64]; memcpy(bad, ids64, sizeof bad); bad[63]++;
      Model m; dirty_model(&m);
      int r = caller_after_restore(&m, q36_pcache_restore(&m, bad, 64, NULL));
      CHECK(r == 0);
      check_cold_reset(&m);
      cold_reconstruct_and_check(&m);
      SECTION("STATE pcache-wrong-ids-cold-reset PASS");
      free_kv_model(&m); }

    /* bad payload hash: replay writes payloads, hash rejects, caller resets */
    _before = failures;
    { uint8_t *b = malloc(file_len); memcpy(b, orig, file_len); b[400] ^= 0xFF;
      write_bytes(path, b, file_len); free(b);
      Model m; dirty_model(&m);
      int r = caller_after_restore(&m, q36_pcache_restore(&m, ids64, 64, NULL));
      CHECK(r == 0);
      check_cold_reset(&m);
      cold_reconstruct_and_check(&m);
      SECTION("STATE pcache-bad-hash-cold-reset PASS");
      free_kv_model(&m); }

    /* truncated payload: probe passes (header+ids), replay fread fails */
    _before = failures;
    { write_bytes(path, orig, 400);
      Model m; dirty_model(&m);
      int r = caller_after_restore(&m, q36_pcache_restore(&m, ids64, 64, NULL));
      CHECK(r == 0);
      check_cold_reset(&m);
      cold_reconstruct_and_check(&m);
      SECTION("STATE pcache-truncated-cold-reset PASS");
      free_kv_model(&m); }

    /* wrong shape in the header (rec-cells field): probe gate rejects */
    _before = failures;
    { uint8_t *b = malloc(file_len); memcpy(b, orig, file_len); b[32] ^= 0xFF;
      write_bytes(path, b, file_len); free(b);
      Model m; dirty_model(&m);
      int r = q36_pcache_restore(&m, ids64, 64, NULL);
      CHECK(r == 0);
      for (int i = 0; i < 12; i++) CHECK(m.DN_rec[2][i] == -777.f);   /* untouched */
      r = caller_after_restore(&m, r);
      CHECK(r == 0);
      check_cold_reset(&m);
      SECTION("STATE pcache-wrong-shape-cold-reset PASS");
      free_kv_model(&m); }

    write_bytes(path, orig, file_len);
    free(orig);
    free_kv_model(&src);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: fixture <outdir>\n"); return 2; }
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    int ids64[64];
    for (int i = 0; i < 64; i++) ids64[i] = 100 + i;
    dn_headed_exact();
    dn_scalar_exact();
    dn_block_serial();
    kv_growth(ids64);
    pcache_cases(ids64, argv[1]);
    if (failures) { printf("STATE all FAIL failures=%d\n", failures); return 1; }
    puts("STATE all PASS");
    return 0;
}
