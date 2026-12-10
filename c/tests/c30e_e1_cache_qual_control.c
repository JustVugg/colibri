/* R2/R3a preparation control (model-free): exercises the NEW diagnostic
 * post-restore capture (c30e_cache_qual_capture_post_restore) on a tiny
 * synthetic Model through the actual q36_pcache_store/restore code.
 * This is not a repeat of the R1a fixture: it covers only the new
 * route-less checkpoint writer and its refusal guard.
 *
 * Build with -DC30E_FIRST_DIVERGENCE -DC30E_CACHE_QUAL (see
 * c/tools/c30e_e1_cache_controls.py). Usage:
 *   control <outdir>          full store -> dirty restore -> capture
 *   control <outdir> refuse  capture with kv_len==0 must exit(2)
 */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

static int failures;
#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "CTRL-FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static float kv_expected(int kv, int h, int t, int j) {
    int v = 100 * h + 10 * t + j;      /* fp16/f32-exact small integers */
    return kv ? 1700.f - v : (float)v;
}
static void kv_write_rows(Model *m, int layer, int np) {
    float tmp[4];
    for (int kv = 0; kv < 2; kv++) {
        void *base = kv ? m->V[layer] : m->K[layer];
        for (int t = 0; t < np; t++)
            for (int h = 0; h < m->c.kv_heads; h++) {
                for (int j = 0; j < m->c.k_head_dim; j++) tmp[j] = kv_expected(kv, h, t, j);
                q36_kv_put(base, q36_kv_at(m, layer, h, t), tmp, m->c.k_head_dim);
            }
    }
}
/* 3 layers: attn, attn, DeltaNet. kv_heads=3, k_head_dim=4, vocab=8. */
static void make_model(Model *m) {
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
    CHECK(m->K && m->V && m->kv_cap == 1024);
    m->DN_rec = calloc(3, sizeof(float *));
    m->DN_conv = calloc(3, sizeof(float *));
    m->DN_rec[2] = calloc((size_t)2 * 2 * 3, sizeof(float));
    m->DN_conv[2] = calloc((size_t)5 * 2, sizeof(float));
    CHECK(m->DN_rec && m->DN_conv && m->DN_rec[2] && m->DN_conv[2]);
}
static void free_model(Model *m) {
    if (m->K) for (int i = 0; i < m->c.n_layers; i++) { free(m->K[i]); free(m->V[i]); }
    free(m->K); free(m->V);
    if (m->DN_rec) for (int i = 0; i < m->c.n_layers; i++) free(m->DN_rec[i]);
    if (m->DN_conv) for (int i = 0; i < m->c.n_layers; i++) free(m->DN_conv[i]);
    free(m->DN_rec); free(m->DN_conv);
    free(m->c.is_attn); free(m->attn_sc); free(m->ring_pos); free(m->kvp.fed);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: control <outdir> [refuse]\n"); return 2; }
    int ids64[64];
    for (int i = 0; i < 64; i++) ids64[i] = 100 + i;
    snprintf(g_pc_dir, sizeof g_pc_dir, "%s/promptcache", argv[1]);
    if (argc > 2 && !strcmp(argv[2], "refuse")) {
        Model m; make_model(&m);
        float logit[8] = {0};
        setenv("C30E_QUAL_CAPTURE", argv[1], 1);
        setenv("C30E_QUAL_END", "0", 1);
        c30e_cache_qual_capture_post_restore(&m, ids64, logit);  /* must exit(2) */
        printf("CTRL refuse FAIL (capture was not refused)\n");
        return 1;
    }
    Model src; make_model(&src);
    kv_write_rows(&src, 0, 64);
    kv_write_rows(&src, 1, 64);
    for (int i = 0; i < 12; i++) src.DN_rec[2][i] = (float)(i - 5) * 0.5f;
    for (int i = 0; i < 10; i++) src.DN_conv[2][i] = (float)(i - 4) * 0.25f;
    float logit[8] = {0.5f, -1.5f, 2.25f, 0, -0.25f, 4, 1.125f, -2};
    q36_pcache_store(&src, ids64, 64, logit);

    Model m; make_model(&m);
    size_t bytes = (size_t)m.c.kv_heads * 1024 * m.c.k_head_dim * q36_kv_es();
    for (int i = 0; i < 2; i++) { memset(m.K[i], 0xFF, bytes); memset(m.V[i], 0xFF, bytes); }
    for (int i = 0; i < 12; i++) m.DN_rec[2][i] = -777.f;
    for (int i = 0; i < 10; i++) m.DN_conv[2][i] = -777.f;
    float *lo = NULL;
    int r = q36_pcache_restore(&m, ids64, 64, &lo);
    CHECK(r == 64 && lo != NULL && !memcmp(lo, logit, sizeof logit));
    CHECK(m.kv_len == 64 && m.kvp.len == 64);
    if (!failures) puts("CTRL post-restore-state PASS");

    char cap[4096];
    snprintf(cap, sizeof cap, "%s/post.bin", argv[1]);
    setenv("C30E_QUAL_CAPTURE", cap, 1);
    setenv("C30E_QUAL_END", "64", 1);
    c30e_cache_qual_capture_post_restore(&m, ids64, lo);
    free(lo);
    if (!failures) puts("CTRL post-restore-capture PASS");
    free_model(&src);
    free_model(&m);
    if (failures) { printf("CTRL all FAIL failures=%d\n", failures); return 1; }
    puts("CTRL all PASS");
    return 0;
}
