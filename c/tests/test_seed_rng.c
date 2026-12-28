/* Unit tests for per-request deterministic RNG (coli_rng_seed / coli_rng_u01)
 * and qwen36_sample.h's serve_sample_rng (#1698, step 2). */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "compat.h"
#include "qwen36_sample.h"

static void test_rng_basic_and_edge_seeds(void) {
    /* 0, -1, and adjacent seeds must all yield non-zero states and distinct streams */
    uint64_t s0 = coli_rng_seed(0);
    uint64_t s1 = coli_rng_seed(1);
    uint64_t sm1 = coli_rng_seed((uint64_t)-1);
    assert(s0 != 0 && s1 != 0 && sm1 != 0);
    assert(s0 != s1 && s0 != sm1 && s1 != sm1);

    /* Identical seeds produce identical sequences */
    uint64_t a = coli_rng_seed(42), b = coli_rng_seed(42);
    for (int i = 0; i < 128; i++) {
        double ua = coli_rng_u01(&a);
        double ub = coli_rng_u01(&b);
        assert(ua >= 0.0 && ua < 1.0);
        assert(ua == ub);
    }
    assert(a == b);
}

static void test_sample_rng_reproducibility_and_isolation(void) {
    /* Flat-ish logits over 64 tokens so temperature=1.0, top_p=0.95 draws across many tokens */
    float logits[64];
    for (int i = 0; i < 64; i++) logits[i] = 0.05f * (float)(i % 13);

    uint64_t r1 = coli_rng_seed(1234567);
    uint64_t r2 = coli_rng_seed(1234567);
    uint64_t r_other = coli_rng_seed(9999999);

    int seq1[32], seq2[32], seq_other[32];
    int diff = 0;
    for (int step = 0; step < 32; step++) {
        /* Interleave another request's RNG to verify zero cross-request interference */
        seq1[step] = serve_sample_rng(logits, 64, 1.0f, 0.95f, &r1);
        seq_other[step] = serve_sample_rng(logits, 64, 1.0f, 0.95f, &r_other);
        seq2[step] = serve_sample_rng(logits, 64, 1.0f, 0.95f, &r2);
        assert(seq1[step] == seq2[step]);
        if (seq1[step] != seq_other[step]) diff++;
    }
    assert(diff > 10);

    /* Full-vocab (top_p = 1.0) path also respects per-request RNG */
    uint64_t f1 = coli_rng_seed(0), f2 = coli_rng_seed(0);
    for (int step = 0; step < 16; step++) {
        assert(serve_sample_rng(logits, 64, 1.0f, 1.0f, &f1) ==
               serve_sample_rng(logits, 64, 1.0f, 1.0f, &f2));
    }

    /* Greedy (temp = 0) ignores RNG and returns argmax */
    uint64_t g = coli_rng_seed(77);
    uint64_t g_before = g;
    int greedy = serve_sample_rng(logits, 64, 0.0f, 0.95f, &g);
    assert(greedy == 12);
    assert(g == g_before);
}

int main(void) {
    test_rng_basic_and_edge_seeds();
    test_sample_rng_reproducibility_and_isolation();
    printf("test_seed_rng: OK\n");
    return 0;
}
