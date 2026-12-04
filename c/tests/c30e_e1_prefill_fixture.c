/* Bounded synthetic S=8 MoE, with resident synthetic quant blocks: no loader. */
#define C30E_FIRST_DIVERGENCE
#define QWEN36_NO_MAIN
#include "../qwen36.c"
#include <assert.h>

enum { D = 256, I = 256, E = 2, K = 1, S = 8, MATRIX = 256 * 66 };
static uint8_t weights[E][3][MATRIX];

int main(int argc, char **argv) {
    assert(argc == 3);
    const char *path = argv[1], *select = argv[2];
    int existed = access(path, F_OK) == 0;
    int index[E] = {0, 1};
    Slot slots[E] = {0};
    for (int e = 0; e < E; e++) {
        for (int m = 0; m < 3; m++)
            for (int o = 0; o < 256; o++)
                weights[e][m][66 * o + 1] = 0x28 + m + e;
        slots[e] = (Slot){.eid = e, .zcg = weights[e][0],
                          .zcu = weights[e][1], .zcd = weights[e][2]};
    }
    GqExp exp = {.hg = GQ_IQ2_XXS, .hu = GQ_IQ2_XXS, .hd = GQ_IQ2_XXS};
    LCache cache = {.n = E, .cap = E, .slot_by_expert = index, .slots = slots};
    Layer layer = {0};
    Model model = {.c = {.hidden = D, .inter = I, .n_experts = E, .topk = K, .n_layers = 1},
                   .gqx = &exp, .cache = &cache, .L = &layer};
    float x[S * D], residual[S * D], out[S * D], logits[S * E];
    for (int r = 0; r < S; r++) {
        logits[r * E] = r % 2 ? -1.f : 1.f;
        logits[r * E + 1] = -logits[r * E];
        for (int d = 0; d < D; d++) {
            x[r * D + d] = (float)(r - 4) * 0.125f + (float)(d % 7) * 0.03125f;
            residual[r * D + d] = 0.125f;
        }
    }
    assert(!c30e_capture_begin(path, select, 0, 0, 0, S, D, I, E, K));
    assert(!c30e_capture_begin(path, select, 1, 1, 0, S, D, I, E, K));
    assert(!c30e_capture_begin(path, select, 1, 0, 1, S, D, I, E, K));
    assert(!c30e_capture_begin(path, select, 1, 0, 0, 1, D, I, E, K));
    assert((access(path, F_OK) == 0) == existed);
    assert(c30e_capture_begin(path, select, 1, 0, 0, S, D, I, E, K));
    int row = c30e_capture.row;
    c30e_capture_write(residual + row * D, sizeof(float), D);
    g_gguf = 1;  /* select the real generic GGUF MoE; nothing is opened */
    moe_ex(&model, &layer, 0, x, S, out, logits, 0);
    c30e_capture_write(out + row * D, sizeof(float), D);
    q36_residual(residual, out, NULL, NULL, S, D);
    c30e_capture_write(residual + row * D, sizeof(float), D);
    c30e_capture_finish(K);
    /* Same process, same selection: exclusive open must exit 2. */
    if (getenv("C30E_FIXTURE_REPEAT"))
        c30e_capture_begin(path, select, 1, 0, 0, S, D, I, E, K);
    return 0;
}
