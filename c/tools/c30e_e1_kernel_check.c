/* C30e E1 reproducible weight-addressing / kernel cross-check.
 *
 * Read-only research instrument: opens a GGUF only to parse its header and
 * pread ONE expert's gate matrix by the engine's own byte offset. It never
 * loads a model, runs inference, or touches a service. It confirms that the
 * recorded CPU gate output in a preserved C30E_FIRST_DIVERGENCE op dump is
 * reproduced bit-exactly by the engine's gq_matmul_act over those exact static
 * bytes, the recorded signed int8 activation codes and scales. This is the
 * control that validates weight addressing and activation representation
 * before the independent double oracle is interpreted.
 *
 * Build (Apple Silicon / libomp):
 *   clang -O2 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include \
 *     c/tools/c30e_e1_kernel_check.c -o /tmp/c30e_e1_kernel_check \
 *     -lm -L/opt/homebrew/opt/libomp/lib -lomp
 *
 * Run:
 *   /tmp/c30e_e1_kernel_check DUMP_CPU MODEL.gguf 2048 512 \
 *     blk.0.ffn_gate_exps.weight 0
 *
 * Arguments: dump gguf D I [tensor_name] [expert_slot].
 * Expected on the preserved evidence: "max |engine - recorded| = 0".
 * No model weights, dumps or binaries are committed; pass them on the command
 * line. No arithmetic or tolerance contract is changed.
 */
#include "../gguf.h"
#include "../ggml_quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dump> <gguf> <D> <I> [tensor] [expert_slot]\n", argv[0]);
        return 2;
    }
    const char *dump_path = argv[1], *gguf_path = argv[2];
    int D = atoi(argv[3]), I = atoi(argv[4]);
    const char *tensor_name = argc > 5 ? argv[5] : "blk.0.ffn_gate_exps.weight";
    int slot = argc > 6 ? atoi(argv[6]) : 0;
    if (D <= 0 || I <= 0 || D % 256) { fprintf(stderr, "bad D/I\n"); return 2; }

    FILE *f = fopen(dump_path, "rb");
    if (!f) { perror("dump"); return 1; }
    int n = 0;
    if (fread(&n, 4, 1, f) != 1 || n <= 0) { fprintf(stderr, "bad dump header\n"); return 1; }
    int *ids = malloc((size_t)n * sizeof *ids);
    float *x = malloc((size_t)D * sizeof *x);
    int8_t *q = malloc((size_t)D);
    float *d = malloc((size_t)(D / 32) * sizeof *d);
    size_t gu_n = (size_t)n * 2 * I;
    float *gu = malloc(gu_n * sizeof *gu);
    if (!ids || !x || !q || !d || !gu) { fprintf(stderr, "OOM dump buffers\n"); return 1; }
    int rc = (fread(ids, 4, (size_t)n, f) == (size_t)n &&
              fread(x, 4, (size_t)D, f) == (size_t)D &&
              fread(q, 1, (size_t)D, f) == (size_t)D &&   /* SIGNED int8 codes */
              fread(d, 4, (size_t)(D / 32), f) == (size_t)(D / 32) &&
              fread(gu, 4, gu_n, f) == gu_n) ? 0 : 1;
    fclose(f);
    if (rc) { fprintf(stderr, "short dump\n"); return 1; }
    if (slot < 0 || slot >= n) { fprintf(stderr, "expert_slot %d out of range (n=%d)\n", slot, n); return 1; }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0) { fprintf(stderr, "negative expert id at slot %d\n", i); return 1; }
    }
    for (int i = 0; i < D / 32; i++) {
        if (!isfinite(d[i])) { fprintf(stderr, "non-finite activation scale at %d\n", i); return 1; }
    }
    for (int i = 0; i < D; i++) {
        if (!isfinite(x[i])) { fprintf(stderr, "non-finite input row value at %d\n", i); return 1; }
    }
    for (size_t i = 0; i < gu_n; i++) {
        if (!isfinite(gu[i])) { fprintf(stderr, "non-finite recorded gate/up value at %zu\n", i); return 1; }
    }

    gguf_ctx g;
    if (gguf_open(&g, gguf_path)) { fprintf(stderr, "GGUF: %s\n", g.err); return 1; }
    gguf_tensor *t = NULL;
    for (int i = 0; i < g.n_tensors; i++)
        if (!strcmp(g.t[i].name, tensor_name)) { t = &g.t[i]; break; }
    if (!t) { fprintf(stderr, "tensor %s not found\n", tensor_name); return 1; }
    if (t->ne[0] != D || t->ne[1] != I || t->ne[2] <= 0 || t->type != GQ_IQ2_XXS) {
        fprintf(stderr, "tensor %s shape/type mismatch\n", tensor_name); return 1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] >= t->ne[2]) {
            fprintf(stderr, "expert id %d at slot %d out of range (experts=%lld)\n",
                    ids[i], i, (long long)t->ne[2]);
            return 1;
        }
    }
    int64_t eb_g = t->nbytes / t->ne[2];
    if (eb_g != (int64_t)(D / 256) * 66 * I) {
        fprintf(stderr, "bytes/expert %lld != derived %lld\n",
                (long long)eb_g, (long long)((D / 256) * 66 * I)); return 1;
    }
    printf("tensor %s off=%llu nbytes=%lld experts=%lld bytes/expert=%lld\n",
           tensor_name, (unsigned long long)t->off, (long long)t->nbytes,
           (long long)t->ne[2], (long long)eb_g);

    uint8_t *w = malloc((size_t)eb_g);
    int32_t *s = malloc(((size_t)D / 16 + 1) * sizeof *s);
    int32_t *l4 = malloc(((size_t)D / 4 + 1) * sizeof *l4);
    float *out = malloc((size_t)I * sizeof *out);
    if (!w || !s || !l4 || !out) { fprintf(stderr, "OOM work buffers\n"); return 1; }
    memset(s, 0, ((size_t)D / 16 + 1) * sizeof *s);
    if (gguf_read(&g, t, w, (int64_t)ids[slot] * eb_g, eb_g)) {
        fprintf(stderr, "gguf_read failed\n"); return 1;
    }

    gq_act a; memset(&a, 0, sizeof a);
    a.cap = D; a.q = q; a.d = d; a.s = s; a.l4 = l4; a.S = 1; a.I = D;
    gq_lane_sums(a.q, D, a.l4);
    gq_matmul_act(out, &a, w, GQ_IQ2_XXS, I);

    const float *recorded = gu + (size_t)slot * 2 * I;
    float maxd = 0.f; int arg = 0;
    for (int o = 0; o < I; o++) {
        if (!isfinite(out[o]) || !isfinite(recorded[o])) {
            fprintf(stderr, "non-finite engine/recorded result at lane %d\n", o);
            return 1;
        }
        float e = fabsf(out[o] - recorded[o]);
        if (e > maxd) { maxd = e; arg = o; }
    }
    printf("slot %d expert %d: recorded[4]=%.9g engine[4]=%.9g\n",
           slot, ids[slot], recorded[4], out[4]);
    printf("max |engine - recorded| over %d gate lanes = %.9g at lane %d\n",
           I, maxd, arg);
    if (maxd != 0.f) {
        fprintf(stderr, "exact reproduction failed\n");
        free(w); free(s); free(l4); free(out);
        free(ids); free(x); free(q); free(d); free(gu);
        gguf_close(&g);
        return 1;
    }

    free(w); free(s); free(l4); free(out);
    free(ids); free(x); free(q); free(d); free(gu);
    gguf_close(&g);
    return 0;
}
