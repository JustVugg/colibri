/* The routed experts' FP8 scale bank from two layouts of one checkpoint.
 *
 * q38_prepare_expert_scale_bank read a layer's scale sidecars as two byte ranges of a shard: its
 * gate/up ones, then its down ones, the way Qwen3.8-Flash-Next's FP8 release stores them. Qwen4-35B-A3B's
 * stores them an expert at a time (gate, up, down, the next expert's gate, ...), so neither group is a
 * range, the layer had no bank, and the CUDA tier, the chain, the parallel reads and the batched loads
 * gave it up ("layer 1 experts are not native FP8; staying on the CPU", #3254). Such a layer's sidecars
 * are read now as the unbroken runs they are (q38_scale_bank_runs).
 *
 * ./qwen38_tiny_fp8 is the tiny FP8 fixture in the first layout, ./qwen38_tiny_fp8_interleaved the same
 * bytes in the second (tools/safetensors_interleave_scales.py; make qwen38-fp8-scale-layout-check). Every
 * layer must have a bank in both, the same floats bit for bit, the second from one read a layer; and the
 * tier must start on the second (the fake backend: no card). */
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

int main(void) {
    printf("the FP8 scale bank from two layouts of one checkpoint\n");
    static Model a, b;
    model_init(&a, "./qwen38_tiny_fp8", 1, 8);
    model_init(&b, "./qwen38_tiny_fp8_interleaved", 1, 8);
    const Cfg *c = &a.c;
    tk(a.native_fp8 && b.native_fp8, "both layouts load as native FP8");
    tk(b.c.layers == c->layers && b.c.experts == c->experts && b.c.hidden == c->hidden && b.c.inter == c->inter, "the same geometry");

    int have_a = 0, have_b = 0, same = 0, sized = 0;
    const uint64_t ra0 = a.expert_scale_reads, rb0 = b.expert_scale_reads;
    for (int l = 0; l < c->layers; l++) {
        const int oa = q38_prepare_expert_scale_bank(&a, l), ob = q38_prepare_expert_scale_bank(&b, l);
        have_a += oa; have_b += ob;
        if (!oa || !ob) continue;
        const Q38ExpertScaleCache *ca = &a.expert_scales[l], *cb = &b.expert_scales[l];
        sized += ca->scale_count == cb->scale_count && ca->scale_count > 0;
        same += ca->scale_count == cb->scale_count &&
                !memcmp(ca->values, cb->values, (size_t)c->experts * 3 * (size_t)ca->scale_count * sizeof(float));
    }
    tk(have_a == c->layers, "the release's layout: every layer has its bank");
    tk(have_b == c->layers, "an expert's sidecars together: every layer has its bank");
    tk(sized == c->layers && same == c->layers, "the two banks are the same floats, bit for bit, in every layer");
    tk(a.expert_scale_reads - ra0 == 2u * (uint64_t)c->layers, "the release's layout: two reads a layer, as before");
    tk(b.expert_scale_reads - rb0 == (uint64_t)c->layers, "an expert's sidecars together: one read a layer");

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
    printf("OK test_qwen38_fp8_scale_layout: the scale bank does not depend on the order of the sidecars in the shard\n");
    return 0;
}
