/* The routed experts' FP8 scale bank from two layouts of one checkpoint.
 *
 * q38_prepare_expert_scale_bank read a layer's scale sidecars as two byte ranges of a shard: its
 * gate/up ones, then its down ones, the way Qwen3.8-Flash-Next's FP8 release stores them. Qwen4-35B-A3B's
 * stores them an expert at a time (gate, up, down, the next expert's gate, ...), so neither group is a
 * range, the layer had no bank, and the CUDA tier, the chain, the parallel reads and the batched loads
 * gave it up ("layer 1 experts are not native FP8; staying on the CPU", #3254). Such a layer's sidecars
 * are read now as the unbroken runs they are (q38_scale_bank_runs).
 *
 * ./qwen38_tiny_fp8 is the tiny FP8 fixture in the first layout; tools/safetensors_interleave_scales.py writes the
 * same bytes in the others (make qwen38-fp8-scale-layout-check):
 *   _interleaved           Qwen4's order, a layer's sidecars one run            one read a layer
 *   _interleaved_apart     an expert's sidecars after its weights: gaps         a read an expert
 *   _interleaved_shards    a layer's experts in two shards (Qwen4's layer 0)    two reads a layer
 *   _interleaved_f32       F32 sidecars, as the release has them                one read a layer, the same floats
 *   _interleaved_overlap   two of layer 0's sidecars on one byte range          no bank for layer 0
 * Every layer must have a bank in each of the first four, the same floats bit for bit as the first layout's; and
 * the tier must start on the second (the fake backend: no card). */
#define main qwen38_main_unused
#include "../qwen38.c"
#undef main

#include "qwen36_fake_cuda.h"

#include "../qwen36_tier.c"

static int t_fails;
static void tk(int ok, const char *what) {
    if (ok) { printf("  ok   %s\n", what); return; }
    printf("  FAIL %s\n", what);
    t_fails++;
}

/* the banks of `dir` against the first layout's: how many layers have one, how many are its floats, the reads */
static Model g_a;
static void against(const char *dir, int *have, int *same, uint64_t *reads, Model *keep) {
    static Model tmp; Model *b = keep ? keep : &tmp;
    if (!keep) memset(&tmp, 0, sizeof tmp);
    model_init(b, dir, 1, 8);
    const Cfg *c = &g_a.c; *have = *same = 0;
    const uint64_t r0 = b->expert_scale_reads;
    for (int l = 0; l < c->layers; l++) {
        if (!q38_prepare_expert_scale_bank(b, l)) continue;
        (*have)++;
        const Q38ExpertScaleCache *ca = &g_a.expert_scales[l], *cb = &b->expert_scales[l];
        *same += ca->ready > 0 && ca->scale_count == cb->scale_count && ca->scale_count > 0 &&
                 !memcmp(ca->values, cb->values, (size_t)c->experts * 3 * (size_t)ca->scale_count * sizeof(float));
    }
    *reads = b->expert_scale_reads - r0;
}

int main(void) {
    printf("the FP8 scale bank from the layouts of one checkpoint\n");
    static Model b;
    model_init(&g_a, "./qwen38_tiny_fp8", 1, 8);
    const Cfg *c = &g_a.c; const uint64_t L = (uint64_t)c->layers;
    int have_a = 0, have, same; uint64_t reads; const uint64_t ra0 = g_a.expert_scale_reads;
    for (int l = 0; l < c->layers; l++) have_a += q38_prepare_expert_scale_bank(&g_a, l);
    tk(g_a.native_fp8 && have_a == c->layers, "the release's layout: native FP8, every layer has its bank");
    tk(g_a.expert_scale_reads - ra0 == 2u * L, "the release's layout: two reads a layer, as before");

    against("./qwen38_tiny_fp8_interleaved", &have, &same, &reads, &b);
    tk(b.native_fp8 && b.c.layers == c->layers && b.c.experts == c->experts && b.c.hidden == c->hidden && b.c.inter == c->inter,
       "a layer's sidecars together: native FP8, the same geometry");
    tk(have == c->layers, "a layer's sidecars together: every layer has its bank");
    tk(same == c->layers, "the two banks are the same floats, bit for bit, in every layer");
    tk(reads == L, "a layer's sidecars together: one read a layer");

    against("./qwen38_tiny_fp8_interleaved_apart", &have, &same, &reads, NULL);
    tk(have == c->layers && same == c->layers, "an expert's sidecars after its weights: every layer's bank, the same floats");
    tk(reads == L * (uint64_t)c->experts, "the weights between them start a new run: a read an expert");

    against("./qwen38_tiny_fp8_interleaved_shards", &have, &same, &reads, NULL);
    tk(have == c->layers && same == c->layers, "a layer's experts in two shards: every layer's bank, the same floats");
    tk(reads == 2u * L, "a run does not cross a shard: two reads a layer");

    against("./qwen38_tiny_fp8_interleaved_f32", &have, &same, &reads, NULL);
    tk(have == c->layers && same == c->layers, "F32 sidecars: every layer's bank, the floats of the BF16 ones");
    tk(reads == L, "F32 sidecars: one read a layer");

    against("./qwen38_tiny_fp8_interleaved_overlap", &have, &same, &reads, NULL);
    tk(have == c->layers - 1 && same == c->layers - 1, "two sidecars on one byte range: that layer has no bank, the others theirs");
    tk(reads == L - 1, "and nothing of it is read");

    /* every routed expert's weights are found there too (gate then up in one range, q38_native_fp8_expert_tensors) */
    int tens = 0;
    for (int l = 0; l < c->layers; l++) for (int e = 0; e < c->experts; e++) { st_tensor *w[3]; tens += q38_native_fp8_expert_tensors(&b, l, e, w); }
    tk(tens == c->layers * c->experts, "every expert's FP8 weights are found in the second layout");

    /* the tier starts on it: it asks every layer for its bank and stays on the CPU where one is missing */
    setenv("COLI_CUDA", "1", 1); setenv("COLI_GPUS", "0", 1); setenv("QT_NO_WARMSTART", "1", 1);
    fake_ndev = 1;
    q38_tier_start(&b, 1);
    tk(G.on, "the CUDA tier starts on the second layout");
    qt_shutdown();

    if (t_fails) { printf("test_qwen38_fp8_scale_layout: %d failure(s)\n", t_fails); return 1; }
    printf("OK test_qwen38_fp8_scale_layout: the scale bank does not depend on where the sidecars lie in the shards\n");
    return 0;
}
