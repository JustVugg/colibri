/* V4 oracle test: the Muse Glimmer vision tower forward (mg_vision_forward) against the
 * torch fixture from tools/make_muse_glimmer_vision_tiny.py (MuseGlimmerVisionModel, depth 2,
 * hidden 64, 4 heads, grid 4x4, seed 20261229).
 *
 * The fixture is safetensors with the HF names (layers.N.attn.q_proj.weight, ...), so this
 * test fills an MgVisionTower directly instead of going through mg_vision_load (the GGUF
 * mmproj path is exercised in V5). Two comparisons, both against ref_vision.json:
 *   1. pre_merge: the ln_post output in raster order, [16, 64] -- isolates block/rope/pos
 *      defects from merge defects;
 *   2. output: the post pixel_shuffle merge, [4, 256] -- the tower's real output.
 * Tolerance 1e-4 max abs error (the plan's V4 acceptance).
 *
 * The fixture regenerates under MG_VISION_FIXTURE (default /tmp/agent-scratch/vision_fixture)
 * when missing. Run from c/ so the generator's relative path resolves. */
#include "../muse_glimmer_vision.h"
#include "../st.h"

#include <unistd.h>

static int fails;
static void ck(int ok, const char *what) {
    if (ok) { printf("  ok   %s\n", what); return; }
    printf("  FAIL %s\n", what);
    fails++;
}

/* Minimal scan of the fixture's ref_vision.json: pull one flat float array by key. The
 * fixture is machine-generated, so a targeted scanner is enough (no general JSON needed). */
static int ref_array(const char *js, const char *key, float *dst, int cap, int *n_out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\": [", key);
    const char *p = strstr(js, pat);
    if (!p) return -1;
    p += strlen(pat);
    int n = 0;
    char *end;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',') p++;
        if (*p == ']') break;
        float f = strtof(p, &end);
        if (end == p) return -1;
        if (n < cap) dst[n] = f;
        n++;
        p = end;
    }
    *n_out = n;
    return 0;
}

static float *st_f32(shards *S, const char *name, int64_t *numel) {
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "  fixture missing %s\n", name); fails++; return NULL; }
    float *buf = (float *)malloc((size_t)t->numel * sizeof(float));
    st_read_f32(S, name, buf, 1);
    if (numel) *numel = t->numel;
    return buf;
}

int main(void) {
    const char *dir = getenv("MG_VISION_FIXTURE");
    if (!dir) dir = "/tmp/agent-scratch/vision_fixture";
    char path[4200], cmd[4400];
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    if (access(path, R_OK)) {
        snprintf(cmd, sizeof cmd,
                 "python3 tools/make_muse_glimmer_vision_tiny.py --out %s", dir);
        printf("  ..   generating the vision fixture: %s\n", cmd);
        if (system(cmd)) { printf("  FAIL fixture generator did not run\n"); return 1; }
    }
    snprintf(path, sizeof path, "%s/ref_vision.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  FAIL no ref_vision.json in %s\n", dir); return 1; }
    fseek(f, 0, SEEK_END); long js_len = ftell(f); fseek(f, 0, SEEK_SET);
    char *js = (char *)malloc((size_t)js_len + 1);
    fread(js, 1, (size_t)js_len, f); js[js_len] = 0; fclose(f);

    shards S;
    st_init(&S, dir);

    /* geometry: the fixture's toy dims (config.json says depth 2, hidden 64, heads 4,
     * inter 128, patch 14, temporal 2, merge 2, pos_side 4, eps 1e-5, theta 10000). */
    MgVisionTower v;
    memset(&v, 0, sizeof v);
    MgVisionCfg *c = &v.cfg;
    c->depth = 2; c->hidden = 64; c->heads = 4; c->head_dim = 16; c->inter = 128;
    c->patch = 14; c->temporal = 2; c->merge = 2; c->pos_side = 4;
    c->eps = 1e-5f; c->rope_theta = 10000.0f;
    c->out_hidden = 256; c->proj_hidden = 0; c->text_hidden = 0;
    v.layers = (MgVisionLayer *)calloc((size_t)c->depth, sizeof *v.layers);

    int64_t nn;
    v.pre_ln_w = st_f32(&S, "ln_pre.weight", NULL);
    v.pre_ln_b = st_f32(&S, "ln_pre.bias", NULL);
    v.post_ln_w = st_f32(&S, "ln_post.weight", NULL);
    v.post_ln_b = st_f32(&S, "ln_post.bias", NULL);
    /* HF patch_embedding.weight is [hidden, feat] row-major -- exactly the layout the
     * forward consumes, no transpose. */
    v.patch_embd = st_f32(&S, "patch_embedder.patch_embedding.weight", &nn);
    ck(nn == 64 * 1176, "patch_embedding.weight is [64, 1176]");
    /* position_embedding_table is [npos, hidden]; the forward wants [hidden, npos]. */
    float *table = st_f32(&S, "patch_embedder.position_embedding_table.weight", &nn);
    ck(nn == 16 * 64, "position_embedding_table is [16, 64]");
    if (table) {
        v.pos_embd = (float *)malloc((size_t)nn * sizeof(float));
        for (int64_t d = 0; d < 64; d++)
            for (int64_t t = 0; t < 16; t++)
                v.pos_embd[d * 16 + t] = table[t * 64 + d];
        free(table);
    }
    for (int l = 0; l < c->depth; l++) {
        MgVisionLayer *L = &v.layers[l];
        char nm[96];
        #define ST(suf) (snprintf(nm, sizeof nm, "layers.%d.%s", l, suf), nm)
        L->ln1_w = st_f32(&S, ST("norm1.weight"), NULL);
        L->ln1_b = st_f32(&S, ST("norm1.bias"), NULL);
        L->ln2_w = st_f32(&S, ST("norm2.weight"), NULL);
        L->ln2_b = st_f32(&S, ST("norm2.bias"), NULL);
        L->q_w = st_f32(&S, ST("attn.q_proj.weight"), NULL);
        L->q_b = st_f32(&S, ST("attn.q_proj.bias"), NULL);
        L->k_w = st_f32(&S, ST("attn.k_proj.weight"), NULL);
        L->k_b = st_f32(&S, ST("attn.k_proj.bias"), NULL);
        L->v_w = st_f32(&S, ST("attn.v_proj.weight"), NULL);
        L->v_b = st_f32(&S, ST("attn.v_proj.bias"), NULL);
        L->out_w = st_f32(&S, ST("attn.proj.weight"), NULL);
        L->out_b = st_f32(&S, ST("attn.proj.bias"), NULL);
        L->ffn_up_w = st_f32(&S, ST("mlp.fc1.weight"), NULL);
        L->ffn_up_b = st_f32(&S, ST("mlp.fc1.bias"), NULL);
        L->ffn_down_w = st_f32(&S, ST("mlp.fc2.weight"), NULL);
        L->ffn_down_b = st_f32(&S, ST("mlp.fc2.bias"), NULL);
        #undef ST
    }

    int64_t pix_n;
    float *pixels = st_f32(&S, "input.pixel_values", &pix_n);
    ck(pix_n == 16 * 1176, "input.pixel_values is [16, 1176]");

    float out[4 * 256], pre_merge[16 * 64];
    int rc = mg_vision_forward(&v, pixels, 16, 4, 4, out, pre_merge);
    ck(rc == 0, "mg_vision_forward returns 0");

    float *ref_out = (float *)malloc(sizeof(float) * 4 * 256);
    float *ref_pre = (float *)malloc(sizeof(float) * 16 * 64);
    int n1 = 0, n2 = 0;
    ck(ref_array(js, "output", ref_out, 4 * 256, &n1) == 0 && n1 == 4 * 256, "ref output has 1024 values");
    ck(ref_array(js, "pre_merge", ref_pre, 16 * 64, &n2) == 0 && n2 == 16 * 64, "ref pre_merge has 1024 values");

    double m_pre = 0, m_out = 0;
    for (int i = 0; i < 16 * 64; i++) { double d = fabs((double)pre_merge[i] - ref_pre[i]); if (d > m_pre) m_pre = d; }
    for (int i = 0; i < 4 * 256; i++) { double d = fabs((double)out[i] - ref_out[i]); if (d > m_out) m_out = d; }
    printf("  ..   max abs err: pre_merge %.3e, post-merge %.3e\n", m_pre, m_out);
    ck(m_pre < 1e-4, "pre_merge matches the torch oracle (< 1e-4)");
    ck(m_out < 1e-4, "post-merge output matches the torch oracle (< 1e-4)");

    /* geometry refusal: a grid the merge does not close must be refused, not computed. */
    float dummy[4];
    ck(mg_vision_forward(&v, pixels, 16, 3, 4, dummy, NULL) == -1, "odd grid refused");
    ck(mg_vision_forward(&v, pixels, 15, 4, 4, dummy, NULL) == -1, "token/grid mismatch refused");

    free(ref_out); free(ref_pre); free(pixels); free(v.pos_embd);
    free(v.pre_ln_w); free(v.pre_ln_b); free(v.post_ln_w); free(v.post_ln_b);
    free(v.patch_embd);
    for (int l = 0; l < c->depth; l++) {
        MgVisionLayer *L = &v.layers[l];
        free(L->ln1_w); free(L->ln1_b); free(L->ln2_w); free(L->ln2_b);
        free(L->q_w); free(L->q_b); free(L->k_w); free(L->k_b);
        free(L->v_w); free(L->v_b); free(L->out_w); free(L->out_b);
        free(L->ffn_up_w); free(L->ffn_up_b); free(L->ffn_down_w); free(L->ffn_down_b);
    }
    free(v.layers);
    st_destroy(&S);
    free(js);

    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}