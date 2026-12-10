/* Focused model-free control for diagnostic prefill phase attribution.
 * Exercises the ACTUAL moe_gq_run() region classification (with all routes
 * -1, so no expert weights are touched) under the three contexts the
 * C30E_CACHE_QUAL driver passes through:
 *   cold prefill   (timing pointer established, as serve_start does)
 *   missing timing (the old diagnostic bug: S>1 falls to XVERIFY_*)
 *   continuation / warm-hit steps (S==1, timing NULL, decode phase)
 * Region call counts are read from g_exec, the real accounting ledger.
 * Build: -DC30E_FIRST_DIVERGENCE -DC30E_CACHE_QUAL (CPU only).
 */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

static int failures;
#define CHECK(cond, label) do { if (!(cond)) { \
    fprintf(stderr, "CTRL-FAIL %s\n", label); failures++; } \
    else printf("CTRL-PASS %s\n", label); } while (0)

static Model m;
static float xs[64 * 4], out[64 * 4], idxv[64 * 2], valv[64 * 2];

static void run_case(int S, int timing_on, const char *label) {
    Q36PrefillTiming timing = {0};
    /* Mirror the corrected driver exactly. */
    g_q36_e1_phase = timing_on ? E1_PHASE_PREFILL : E1_PHASE_DECODE;
    g_q36_prefill_timing = timing_on ? &timing : NULL;
    memset(&g_exec, 0, sizeof g_exec);
    g_exec.on = 1;
    for (int i = 0; i < S * 2; i++) idxv[i] = -1.f;
    moe_gq_run(&m, 0, xs, S, out, (const int *)0, valv);
    (void)label;
}

int main(void) {
    setenv("Q36_EXEC_PROFILE", "1", 1);
    setenv("GQ_NODECODE", "1", 1);   /* S==1 takes the generic decode path */
    memset(&m, 0, sizeof m);
    Cfg *c = &m.c;
    c->hidden = 4; c->ehid = 4; c->topk = 2; c->inter = 4; c->n_experts = 2;
    c->n_layers = 1;
    m.gqx = calloc(1, sizeof(GqExp));

    /* 1. Cold prefill with the production timing context established. */
    g_q36_prefill_timing = NULL;
    memset(&g_exec, 0, sizeof g_exec); g_exec.on = 1;
    Q36PrefillTiming timing = {0};
    g_q36_e1_phase = E1_PHASE_PREFILL;
    g_q36_prefill_timing = &timing;
    CHECK(q36_prefill_active() == 1, "cold prefill: q36_prefill_active() with timing context");
    for (int i = 0; i < 64 * 2; i++) idxv[i] = -1.f;
    {
        int idx[128]; for (int i = 0; i < 128; i++) idx[i] = -1;
        moe_gq_run(&m, 0, xs, 64, out, idx, valv);
    }
    g_q36_prefill_timing = NULL;
    CHECK(g_exec.r[XPRE_MOE_WHOLE].calls == 1, "cold prefill attributed to XPRE_MOE_WHOLE");
    CHECK(g_exec.r[XVERIFY_MOE_WHOLE].calls == 0, "cold prefill not attributed to XVERIFY_MOE_WHOLE");
    CHECK(g_exec.r[XVERIFY_MOE].calls == 0 && g_exec.r[XVERIFY_MOE_HOLD].calls == 0,
          "cold prefill absent from all verify regions");

    /* 2. The old bug: timing pointer missing for an S>1 forward. */
    memset(&g_exec, 0, sizeof g_exec); g_exec.on = 1;
    g_q36_e1_phase = E1_PHASE_PREFILL;
    g_q36_prefill_timing = NULL;
    CHECK(q36_prefill_active() == 0, "missing timing: q36_prefill_active()==0");
    {
        int idx[128]; for (int i = 0; i < 128; i++) idx[i] = -1;
        moe_gq_run(&m, 0, xs, 64, out, idx, valv);
    }
    CHECK(g_exec.r[XVERIFY_MOE_WHOLE].calls == 1,
          "S>1 without timing falls to XVERIFY_MOE_WHOLE (old defect reproduced)");
    CHECK(g_exec.r[XPRE_MOE_WHOLE].calls == 0, "S>1 without timing absent from XPRE_MOE_WHOLE");

    /* 3. Ordinary continuation / warm-hit step: S==1, no timing, decode phase. */
    memset(&g_exec, 0, sizeof g_exec); g_exec.on = 1;
    g_q36_e1_phase = E1_PHASE_DECODE;
    g_q36_prefill_timing = NULL;
    {
        int idx[2] = {-1, -1};
        moe_gq_run(&m, 0, xs, 1, out, idx, valv);
    }
    CHECK(g_exec.r[XDEC_MOE_MATMUL].calls >= 1, "S=1 continuation attributed to decode region");
    CHECK(g_exec.r[XPRE_MOE_WHOLE].calls == 0 && g_exec.r[XVERIFY_MOE_WHOLE].calls == 0,
          "S=1 continuation absent from prefill and verify regions");

    free(m.gqx);
    if (failures) { printf("CTRL phase FAIL failures=%d\n", failures); return 1; }
    puts("CTRL phase all PASS");
    return 0;
}
