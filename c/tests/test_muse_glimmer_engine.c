/* The Muse Glimmer engine test (micro-slice 2i): the whole engine over the
 * tiny fixture, in one translation unit.
 *
 * The fixture is tools/make_muse_glimmer_tiny.py at --layers 52 (the engine
 * hard-requires block_count == MG_N_LAYERS, so the importer's 2-layer fixture
 * cannot load): the published tensor names and the muse-glimmer.* keys at toy
 * geometry (hidden 64, 4 heads x 2 KV x 32, inter 128, window 8, vocab 100),
 * F32 weights, seed 20261022 — deterministic, so the greedy token sequence is
 * a stable oracle. The test regenerates it under /tmp/mg-tiny52 when missing
 * (MG_TINY52 overrides the directory); run from c/ so the generator's relative
 * path resolves, exactly as `make test-c` does.
 *
 * What is pinned here:
 *   1. the loader's config reading (52 layers, the [L,G] pattern, window,
 *      softcap 20.0, the output multiplier, the qk_scale_factor 3.87);
 *   2. token-exactness: the greedy (temperature 0) continuation of a known
 *      prompt over the seeded fixture, against the golden ids below — the
 *      same role ref_*.json plays for the qwen36 tests, embedded here so the
 *      test needs no fixture of its own beyond the generator;
 *   3. ring-KV eviction: a SWA layer's cache caps at the window and wraps
 *      (the oldest row overwritten), a global layer keeps every row, and the
 *      windowed attention at a position past the window sees exactly the last
 *      `window` rows;
 *   4. the softcap: every logit within +-softcap * output_multiplier.
 *
 * Include order: muse_glimmer.c first with main renamed (the
 * test_qwen36_tier_int8_engine.c pattern) — the engine is a single TU of
 * shared headers, so every mg_* static is right here. */
#define main muse_glimmer_main_unused
#include "../muse_glimmer.c"
#undef main

#include <unistd.h>

static int fails;
static void ck(int ok, const char *what) {
    if (ok) {
        printf("  ok   %s\n", what);
        return;
    }
    printf("  FAIL %s\n", what);
    fails++;
}

/* The golden greedy continuation of the prompt below over the seeded fixture
 * (MG_N_TOKENS tokens, temperature 0). Regenerate with MG_PRINT_GOLDEN=1 if
 * the fixture's seed or geometry moves. Regenerated at micro-slice 6a: the
 * original ids were never verified against a real 52-layer fixture (the
 * generator lacked --layers until then). */
static const int golden_ids[] = {98, 80, 98, 7, 87, 88, 6, 35};
#define MG_N_TOKENS ((int)(sizeof golden_ids / sizeof golden_ids[0]))

/* The known prompt: five ids inside the toy vocabulary. */
static const int prompt_ids[] = {5, 17, 42, 3, 61};
#define MG_N_PROMPT ((int)(sizeof prompt_ids / sizeof prompt_ids[0]))

/* The fixture: regenerate under `dir` when model.gguf is missing. The
 * generator is deterministic (seed 20261022), so the golden ids hold. */
static void ensure_fixture(const char *dir) {
    char path[4200];
    snprintf(path, sizeof path, "%s/model.gguf", dir);
    if (!access(path, R_OK)) return;
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "python3 tools/make_muse_glimmer_tiny.py --out %s --layers %d --seed 20261022", dir,
             MG_N_LAYERS);
    printf("  ..   generating the tiny fixture: %s\n", cmd);
    if (system(cmd) != 0) {
        printf("  FAIL the fixture generator did not run (python3 + numpy?)\n");
        fails++;
    }
}

/* One prefill of ids[0,n) into a fresh state, the logits of the last position
 * in `logits`. */
static void prefill(mg_ctx *x, const int *ids, int n, float *logits) {
    mg_reset(x);
    if (!mg_prefill(x, ids, 0, n, logits)) {
        printf("  FAIL prefill ran past the context ceiling\n");
        fails++;
    }
}

int main(void) {
    const char *dir = getenv("MG_TINY52");
    if (!dir || !*dir) dir = "/tmp/mg-tiny52";
    ensure_fixture(dir);
    if (fails) {
        printf("test_muse_glimmer_engine: %d failure(s) before the engine even loaded\n", fails);
        return 1;
    }

    char snap[4200];
    snprintf(snap, sizeof snap, "%s/model.gguf", dir);
    mg_ctx *x = mg_load(snap);

    /* 1. the loader's reading of the fixture. */
    ck(x->cfg.n_layers == MG_N_LAYERS, "block_count 52 loaded");
    ck(x->cfg.swa[0] == 1 && x->cfg.swa[1] == 0 && x->cfg.swa[2] == 1, "the [L,G] pattern alternates");
    ck(x->cfg.window == 8, "the sliding window is 8");
    ck(x->cfg.softcap == 20.0f, "final_logit_softcapping is 20.0");
    ck(x->cfg.out_mult > 0.196f && x->cfg.out_mult < 0.197f, "the output multiplier is ~0.1961");
    ck(x->cfg.qk_scale == 3.87f, "qk_scale_factor is 3.87");
    ck(x->cfg.vocab == 100, "the vocabulary is 100");
    ck(x->kv[0].ring == 1 && x->kv[0].cap == 8, "layer 0 (SWA) keeps a ring of the window");
    ck(x->kv[1].ring == 0 && x->kv[1].cap == x->max_t, "layer 1 (global) keeps the full cache");

    /* 2. the forward pass: softcap bounds, determinism, the greedy oracle. */
    float *logits = coli_falloc(x->cfg.vocab);
    float *h = coli_falloc(x->cfg.hidden);
    prefill(x, prompt_ids, MG_N_PROMPT, logits);

    const float bound = x->cfg.softcap * x->cfg.out_mult;
    int in_bound = 1;
    for (int i = 0; i < x->cfg.vocab; i++)
        if (!(logits[i] >= -bound && logits[i] <= bound)) in_bound = 0;
    ck(in_bound, "every logit is within +-softcap * output_multiplier");

    float *again = coli_falloc(x->cfg.vocab);
    prefill(x, prompt_ids, MG_N_PROMPT, again);
    ck(memcmp(logits, again, (size_t)x->cfg.vocab * sizeof(float)) == 0, "the forward pass is deterministic");
    free(again);

    /* The greedy continuation: temperature 0 (argmax), the stop set armed as
     * the serve path arms it, the same feed-back loop as mg_generate. */
    stops_arm_tok(&x->cfg, x->cfg.eos, NULL);
    const float saved_temp = g_temp;
    g_temp = 0.0f;
    int toks[MG_N_TOKENS], n_gen = 0;
    for (; n_gen < MG_N_TOKENS; n_gen++) {
        int tok = mg_sample(x, logits);
        toks[n_gen] = tok;
        if (is_stop(tok)) break;
        const int pos = x->kvp.len;
        mg_embed_row(x, tok, x->xb + (size_t)pos * x->cfg.hidden);
        mg_forward(x, pos);
        kv_prefix_record(&x->kvp, &tok, pos, 1);
        mg_final_norm(x, h, x->xb + (size_t)pos * x->cfg.hidden);
        mg_logits(x, h, logits);
    }
    g_temp = saved_temp;
    int gold_ok = n_gen == MG_N_TOKENS;
    for (int i = 0; gold_ok && i < MG_N_TOKENS; i++) gold_ok = toks[i] == golden_ids[i];
    if (!gold_ok) {
        printf("  ..   greedy ids:");
        for (int i = 0; i < n_gen; i++) printf(" %d", toks[i]);
        printf("\n");
    }
    ck(gold_ok, "the greedy continuation matches the golden ids (token-exact)");
    if (getenv("MG_PRINT_GOLDEN")) {
        printf("golden_ids[] = {");
        for (int i = 0; i < n_gen; i++) printf("%s%d", i ? ", " : "", toks[i]);
        printf("};  /* MG_N_TOKENS = %d */\n", n_gen);
    }

    /* 3. ring-KV eviction: 12 tokens over a window of 8. The SWA layer's
     * ring caps at 8 rows (positions 0..3 overwritten by 8..11); the global
     * layer keeps all 12. */
    int long_ids[12];
    for (int i = 0; i < 12; i++) long_ids[i] = (i * 7 + 2) % 100;
    prefill(x, long_ids, 12, logits);
    ck(x->kv[0].n == 8, "the SWA ring caps at the window (8 of 12 rows)");
    ck(x->kv[1].n == 12, "the global layer keeps every row");

    /* The windowed attention at position 11 sees exactly the last 8 rows
     * (positions 4..11): recompute head 0's context by hand over those slots
     * and compare with mg_attention_scores. */
    {
        const mg_config *c = &x->cfg;
        const mg_kv *kv = &x->kv[0];
        const int hd = c->head_dim, kd = c->kv_heads * hd, grp = c->heads / c->kv_heads;
        const int pos = 11, first = pos + 1 - kv->cap; /* the ring holds the last cap rows */
        ck(first == 4, "the ring's first visible row is position 4");
        /* head 0, kv head 0: scores over j in [first, pos], softmax, sum v.
         * The engine's own scores over a hand-built q must equal a hand-rolled
         * windowed softmax over exactly 8 rows. */
        float sc[8];
        float q[128];
        /* Zero-init every head's slice (review M1): mg_attention_scores and
         * the hand-rolled softmax below read q[h*hd+i] for ALL heads, but the
         * old loop only filled head 0, leaving the rest uninitialised for
         * valgrind/MSAN. Head 0's values are unchanged (i % 5). */
        for (int i = 0; i < c->heads * hd; i++) q[i] = (float)(i % 5) - 2.0f;
        float *ctx2 = coli_falloc(c->heads * hd);
        mg_attention_scores(c, q, kv, pos, ctx2);
        float want[128];
        const float inv = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < c->heads; h++) {
            const float *kh = kv->k + (size_t)(h / grp) * hd;
            const float *vh = kv->v + (size_t)(h / grp) * hd;
            float mx = -INFINITY, sum = 0;
            for (int j = 0; j < 8; j++) {
                const float *kj = kh + (size_t)((first + j) % kv->cap) * kd;
                float d = 0;
                for (int i = 0; i < hd; i++) d += q[h * hd + i] * kj[i];
                sc[j] = d * inv;
                if (sc[j] > mx) mx = sc[j];
            }
            for (int j = 0; j < 8; j++) {
                sc[j] = expf(sc[j] - mx);
                sum += sc[j];
            }
            for (int i = 0; i < hd; i++) {
                float a = 0;
                for (int j = 0; j < 8; j++) a += (sc[j] / sum) * vh[(size_t)((first + j) % kv->cap) * kd + i];
                want[h * hd + i] = a;
            }
        }
        int same = 1;
        for (int i = 0; i < c->heads * hd; i++)
            if (fabsf(ctx2[i] - want[i]) > 1e-4f) same = 0;
        ck(same, "attention past the window sees exactly the last 8 rows");
        free(ctx2);
    }

    /* 4. the softcap bound holds through a decode step too. */
    in_bound = 1;
    for (int i = 0; i < x->cfg.vocab; i++)
        if (!(logits[i] >= -bound && logits[i] <= bound)) in_bound = 0;
    ck(in_bound, "the decode-step logits stay within the softcap bound");

    free(logits);
    free(h);
    printf("test_muse_glimmer_engine: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
