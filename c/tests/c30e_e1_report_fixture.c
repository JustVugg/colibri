/* C30e E1 bounded logging-contract fixture.
 *
 * Includes the production qwen36.c under the same COLI_METAL /
 * C30E_FIRST_DIVERGENCE gates as the gated engine build, then calls the REAL
 * q36_iq2_verbose_report() and q36_e1_iq2_report() with deterministic counters.
 * No model weights, GPU dispatch, service or log-format copy is involved: the
 * report text is emitted by the production functions themselves.
 *
 * Usage: report_fixture <mode>   (mode = ordinary | reject | bad)
 */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: report_fixture <mode>\n"); return 2; }
    const char *mode = argv[1];
    int verify = strcmp(mode, "reject") == 0 || strcmp(mode, "bad") == 0;

    setenv("COLI_METAL_IQ2_XXS", "1", 1);
    setenv("Q36_IQ2_VERBOSE", "1", 1);
    setenv("Q36_E1_ACCOUNTING", "1", 1);

    g_iq2_metal_ready = 1;
    g_iq2_zc_state = 1;
    g_iq2_zc_intervals = 78;
    g_iq2_zc_failed = 0;
    g_iq2_zc_bytes = 5399347200ULL;
    g_q36_iq2_eligible_matrices = 120;
    g_q36_iq2_ineligible_matrices = 3;
    g_q36_iq2_gpu_return_matrices = 96;
    g_q36_iq2_fallback_complete_matrices = 17;
    g_q36_iq2_gu_matrices_read = 1000;
    g_q36_e1_pending_cpu.valid = 0;

    g_q36_e1_iq2_operations = 256;
    g_q36_e1_iq2_invalid = (strcmp(mode, "bad-accounting") == 0) ? 1 : 0;
    g_q36_e1_iq2_gpu_rows[E1_PHASE_PREFILL] = 100;
    g_q36_e1_iq2_cpu_rows[E1_PHASE_PREFILL] = 20;
    g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] = 200;
    g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] = 0;
    g_q36_e1_iq2_gpu_rows[E1_PHASE_VERIFY] = verify ? 40 : 0;
    g_q36_e1_iq2_cpu_rows[E1_PHASE_VERIFY] = verify ? 5 : 0;
    g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_PREFILL] = 0;
    g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] = 0;
    g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_VERIFY] =
        (strcmp(mode, "bad") == 0) ? 9 : 0;

    /* The production engine calls only q36_e1_iq2_report(); it emits the
     * verbose report itself when Q36_IQ2_VERBOSE is on. */
    q36_e1_iq2_report();
    return 0;
}
