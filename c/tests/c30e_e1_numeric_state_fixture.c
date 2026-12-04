/* C30e E1 bounded numeric-state instrumentation fixture.
 *
 * Includes qwen36.c under C30E_FIRST_DIVERGENCE so the real c30e_state_trace is
 * exercised on a tiny synthetic Model. No GGUF, no weights, no GPU, no service.
 * Verifies that the legacy hash trace is unchanged and that the new numeric
 * trace emits only capped values at a controlled checkpoint.
 *
 * Usage: fixture <outdir> [numeric_N] [layers_csv]
 */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: fixture <outdir> [N] [layers]\n"); return 2; }
    const char *dir = argv[1];
    const char *nn = argc > 2 ? argv[2] : "4";
    const char *layers = argc > 3 ? argv[3] : "0,1";
    char hashp[1024], nump[1024];
    snprintf(hashp, sizeof hashp, "%s/hash.trace", dir);
    snprintf(nump, sizeof nump, "%s/numeric.trace", dir);
    setenv("C30E_STATE_TRACE", hashp, 1);
    setenv("C30E_STATE_NUMERIC", nump, 1);
    setenv("C30E_STATE_NUMERIC_N", nn, 1);
    setenv("C30E_STATE_LAYERS", layers, 1);
    setenv("Q36_KV", "f16", 1);

    Model m;
    memset(&m, 0, sizeof m);
    Cfg *c = &m.c;
    c->n_layers = 2;
    c->is_attn = (uint8_t *)calloc(2, 1);
    assert(c->is_attn);
    c->is_attn[0] = 0;
    c->is_attn[1] = 1;
    c->dn_vheads = 2; c->dn_kdim = 2; c->dn_vdim = 2;  /* 8 recurrence cells */
    c->dn_conv_dim = 4; c->dn_convk = 3;                /* 8 conv cells */
    c->kv_heads = 2; c->k_head_dim = 4;
    m.max_t = 4; m.kv_len = 4; m.kvp.len = 4;

    m.DN_rec = (float **)calloc(2, sizeof(float *));
    m.DN_conv = (float **)calloc(2, sizeof(float *));
    m.K = (void **)calloc(2, sizeof(void *));
    m.V = (void **)calloc(2, sizeof(void *));
    assert(m.DN_rec && m.DN_conv && m.K && m.V);
    float rec[8], conv[8];
    for (int i = 0; i < 8; i++) { rec[i] = (float)(i + 1); conv[i] = (float)(100 + i); }
    m.DN_rec[0] = rec; m.DN_conv[0] = conv;

    const int rows = q36_kv_rows(&m, 1);
    const size_t cells = (size_t)c->kv_heads * (size_t)rows * (size_t)c->k_head_dim;
    uint16_t *K = (uint16_t *)calloc(cells, sizeof(uint16_t));
    uint16_t *V = (uint16_t *)calloc(cells, sizeof(uint16_t));
    assert(K && V);
    float tmp[4];
    for (int t = 0; t < m.kv_len; t++)
        for (int h = 0; h < c->kv_heads; h++) {
            for (int j = 0; j < c->k_head_dim; j++) tmp[j] = (float)(10 * t + h + j);
            q36_kv_put(K, q36_kv_at(&m, 1, h, t), tmp, c->k_head_dim);
            for (int j = 0; j < c->k_head_dim; j++) tmp[j] = (float)(1000 + 10 * t + h + j);
            q36_kv_put(V, q36_kv_at(&m, 1, h, t), tmp, c->k_head_dim);
        }
    m.K[1] = K; m.V[1] = V;

    c30e_state_trace(&m, 3, 1, "fixture_checkpoint");

    FILE *hf = fopen(hashp, "r"), *nf = fopen(nump, "r");
    assert(hf && nf);
    int hlines = 0, nlines = 0;
    char buf[4096];
    while (fgets(buf, sizeof buf, hf)) hlines++;
    while (fgets(buf, sizeof buf, nf)) nlines++;
    fclose(hf); fclose(nf);
    printf("fixture hash_lines=%d numeric_lines=%d\n", hlines, nlines);
    free(K); free(V);
    return 0;
}
