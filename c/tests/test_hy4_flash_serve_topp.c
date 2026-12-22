/* Unit tests for Hy4-Flash nucleus (top_p) sampling (#3335) and STOP/CANCEL
 * polling (#3333), compiling hy4_flash.c directly without model weights. */
#define main coli_hy4_main_unused
#include "../hy4_flash.c"
#undef main

#include <assert.h>
#include <math.h>

static void test_hy4_probs_nucleus_and_sample_token(void)
{
    const float logits[4] = {2.0f, 1.8f, -5.0f, -12.0f};
    float probs[4] = {0};

    hy4_probs(logits, 4, 1.0f, 0.8f, probs);
    assert(probs[0] > 0.0f && probs[1] > 0.0f);
    assert(probs[2] == 0.0f && probs[3] == 0.0f);
    assert(fabsf((probs[0] + probs[1]) - 1.0f) < 1e-5f);

    for (int i = 0; i < 500; i++) {
        int tok = sample_token(logits, 4, 1.0f, 0.8f);
        assert(tok == 0 || tok == 1);
    }

    /* Fast path: when top-1 already meets top_p, only top-1 survives. */
    const float peaked[4] = {5.0f, 0.0f, -1.0f, -2.0f};
    hy4_probs(peaked, 4, 1.0f, 0.5f, probs);
    assert(probs[0] == 1.0f);
    assert(probs[1] == 0.0f && probs[2] == 0.0f && probs[3] == 0.0f);

    /* DFly resample skipping token 0 when only 0 and 1 are in the nucleus. */
    hy4_probs(logits, 4, 1.0f, 0.8f, probs);
    for (int i = 0; i < 100; i++) {
        int tok = hy4_sample_from(probs, 4, 0);
        assert(tok == 1);
    }
}

int main(void)
{
    test_hy4_probs_nucleus_and_sample_token();
    puts("hy4_flash top_p & serve compile tests: ok");
    return 0;
}
