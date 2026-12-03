#include <stdio.h>
#include <string.h>

#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

int main(void) {
    memset(g_q36_iq2_metal, 0, sizeof g_q36_iq2_metal);
    memset(g_q36_iq2_fallback, 0, sizeof g_q36_iq2_fallback);

    g_q36_perf_enabled = 0;
    g_q36_perf_phase = Q36_PERF_VERIFY;
    q36_perf_iq2(1);
    q36_perf_iq2(0);
    if (g_q36_iq2_metal[Q36_PERF_VERIFY] || g_q36_iq2_fallback[Q36_PERF_VERIFY]) {
        fprintf(stderr, "FAIL: disabled phase2 stats changed counters\n");
        return 1;
    }

    g_q36_perf_enabled = 1;
    g_q36_perf_phase = Q36_PERF_MTP_DRAFT;
    q36_perf_iq2(1);
    g_q36_perf_phase = Q36_PERF_VERIFY;
    q36_perf_iq2(0);
    if (g_q36_iq2_metal[Q36_PERF_MTP_DRAFT] != 1 ||
        g_q36_iq2_fallback[Q36_PERF_MTP_DRAFT] != 0 ||
        g_q36_iq2_metal[Q36_PERF_VERIFY] != 0 ||
        g_q36_iq2_fallback[Q36_PERF_VERIFY] != 1) {
        fprintf(stderr, "FAIL: phase2 stats were not isolated by phase and dispatch\n");
        return 1;
    }

    memset(g_q36_e1_iq2_gpu_rows, 0, sizeof g_q36_e1_iq2_gpu_rows);
    memset(g_q36_e1_iq2_cpu_rows, 0, sizeof g_q36_e1_iq2_cpu_rows);
    memset(g_q36_e1_iq2_discarded_gpu_rows, 0, sizeof g_q36_e1_iq2_discarded_gpu_rows);
    g_q36_e1_iq2_invalid = 0;
    g_q36_e1_iq2_operations = 0;
    q36_perf_phase(Q36_PERF_VERIFY);
    q36_e1_iq2_record(1, 512, 1, E1_REASON_NONE, 1, E1_REASON_NONE);
    q36_e1_iq2_record(1, 512, 1, E1_REASON_NONE, 0, E1_REASON_DISPATCH);
    if (g_q36_e1_iq2_gpu_rows[E1_PHASE_VERIFY] != 512 ||
        g_q36_e1_iq2_cpu_rows[E1_PHASE_VERIFY] != 0 ||
        !g_q36_e1_pending_cpu.valid || g_q36_e1_iq2_operations != 1 ||
        g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: E1 phase attribution or pending CPU completion boundary\n");
        return 1;
    }
    /* A CPU total is valid only after the caller confirms recomputation ended. */
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_cpu_done();
    g_q36_e1_cpu_confirmed = 0;
    if (g_q36_e1_iq2_gpu_rows[E1_PHASE_VERIFY] != 512 ||
        g_q36_e1_iq2_cpu_rows[E1_PHASE_VERIFY] != 512 ||
        g_q36_e1_iq2_operations != 2 || g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: E1 successful CPU completion was not published\n");
        return 1;
    }

    memset(g_q36_e1_iq2_gpu_rows, 0, sizeof g_q36_e1_iq2_gpu_rows);
    memset(g_q36_e1_iq2_cpu_rows, 0, sizeof g_q36_e1_iq2_cpu_rows);
    memset(g_q36_e1_iq2_discarded_gpu_rows, 0, sizeof g_q36_e1_iq2_discarded_gpu_rows);
    g_q36_e1_iq2_invalid = 0;
    g_q36_e1_iq2_operations = 0;
    memset(&g_q36_e1_pending_cpu, 0, sizeof g_q36_e1_pending_cpu);
    g_q36_e1_cpu_confirmed = 0;
    q36_perf_phase(Q36_PERF_MTP_DRAFT);
    q36_e1_iq2_record_matrices(2, 1, 512, 1, E1_REASON_NONE, 0,
                               E1_REASON_COMPLETION, 512);
    if (g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] != 0 ||
        g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] != 0 ||
        g_q36_e1_pending_cpu.valid != 1 || g_q36_e1_iq2_operations != 0 ||
        g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] != 0 ||
        g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: partial GPU work published before CPU completion\n");
        return 1;
    }
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_cpu_done();
    g_q36_e1_cpu_confirmed = 0;
    if (g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] != 0 ||
        g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] != 1024 ||
        g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] != 512 ||
        g_q36_e1_iq2_operations != 1 || g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: completed partial-GPU/whole-CPU accounting\n");
        return 1;
    }

    memset(&g_q36_e1_pending_cpu, 0, sizeof g_q36_e1_pending_cpu);
    g_q36_e1_cpu_confirmed = 0;
    q36_perf_phase(Q36_PERF_VERIFY);
    q36_e1_iq2_record(1, 512, 0, E1_REASON_UNREGISTERED, 0, E1_REASON_NONE);
    if (g_q36_e1_iq2_cpu_rows[E1_PHASE_VERIFY] != 0 ||
        !g_q36_e1_pending_cpu.valid || g_q36_e1_iq2_operations != 1 ||
        g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: unregistered fallback published before CPU completion\n");
        return 1;
    }
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_cpu_done();
    g_q36_e1_cpu_confirmed = 0;
    if (g_q36_e1_iq2_cpu_rows[E1_PHASE_VERIFY] != 512 ||
        g_q36_e1_iq2_operations != 2 || g_q36_e1_iq2_invalid) {
        fprintf(stderr, "FAIL: completed unregistered CPU fallback not published\n");
        return 1;
    }

    /* Exercise the actual mux decode entry with a zero-layer synthetic model.
     * No weights, KV tensors, Metal backend or model load are involved. */
    Model mux = {0};
    mux.c.hidden=8; mux.c.vocab=4; mux.c.n_layers=0; mux.c.eps=1e-5f;
    mux.embed=calloc(4*8,sizeof(float));
    mux.final_norm=malloc(8*sizeof(float));
    float *head_weights=calloc(4*8,sizeof(float));
    mux.lm_head.w=head_weights;
    assert(mux.embed && mux.final_norm && head_weights);
    mux.lm_head.I=8; mux.lm_head.O=4;
    for(int i=0;i<4*8;i++) { mux.embed[i]=(float)(i+1)*0.03125f; head_weights[i]=(float)(i%5+1)*0.0625f; }
    for(int i=0;i<8;i++) mux.final_norm[i]=1.f;
    int token=2;
    Q36Seq seq={0}; Q36Row row={&seq,0};
    assert(kv_prefix_alloc(&seq.kvp,4));
    g_q36_e1_phase=E1_PHASE_PREFILL;
    float *mux_logits=q36_step_rows(&mux,&row,&token,1);
    assert(g_q36_e1_phase==E1_PHASE_DECODE);
    for(int v=0;v<4;v++) assert(isfinite(mux_logits[v]));
    assert(seq.kv_len==1 && seq.kvp.len==1 && seq.kvp.fed[0]==token);
    free(mux_logits); free(mux.embed); free(mux.final_norm); free(head_weights); free(seq.kvp.fed);
    puts("OK test_qwen36_phase2_stats: accounting and mux decode phase entry");
    return 0;
}
