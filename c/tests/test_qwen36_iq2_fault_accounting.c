/* Isolated runtime-call-path test for a second GEMV failing after the first
 * registered GEMV has completed, followed by whole-operation CPU recompute. */
#define COLI_QWEN_OWNER_TEST 1
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>
#include <sys/wait.h>
#include <unistd.h>

#if !defined(COLI_METAL) || !defined(COLI_METAL_LIFETIME_TEST) || defined(NDEBUG)
#error "requires Metal lifetime hooks and assertions"
#endif

enum { I=256, O=1, PAGE=16384, BATCH=65 };
static uint8_t weights_a[PAGE] __attribute__((aligned(PAGE)));
static uint8_t weights_b[PAGE] __attribute__((aligned(PAGE)));
static uint8_t weights_batch[PAGE] __attribute__((aligned(PAGE)));
static float x[BATCH*I], out[2*O], reference[2*O],
             batch_out[2*BATCH*O], batch_ref[2*BATCH*O];

int main(void) {
    memset(weights_a,0,sizeof weights_a);
    memset(weights_b,0,sizeof weights_b);
    memset(weights_batch,0,sizeof weights_batch);
    for (int i=0;i<3;i++) {
        uint8_t *w=i==0?weights_a:i==1?weights_b:weights_batch;
        w[0]=0; w[1]=0x3c;
        for(int j=2;j<66;j++) w[j]=(uint8_t)(j*7+i*13);
    }
    for(int i=0;i<BATCH*I;i++) x[i]=(float)((i%17)-8)*0.125f;
    /* The checked CPU helper is shared by gate/up/down and both build modes.
     * Fork before backend init, so no Metal runtime threads exist in the child. */
    float cpu_projection[O]={0}, cpu_expected[O]={0};
    assert(!gq_matmul(cpu_expected,x,weights_a,GQ_IQ2_XXS,1,I,O));
    q36_vk_gq_cpu_matmul(cpu_projection,x,weights_a,GQ_IQ2_XXS,1,I,O,"gate");
    assert(!memcmp(cpu_projection,cpu_expected,sizeof cpu_projection));
    pid_t child=fork();
    assert(child>=0);
    if (!child) {
        q36_vk_gq_cpu_matmul(cpu_projection,x,weights_a,-1,1,I,O,"gate");
        _exit(0);
    }
    int child_status=0;
    assert(waitpid(child,&child_status,0)==child);
    assert(WIFEXITED(child_status) && WEXITSTATUS(child_status)==1);
    assert(coli_metal_init());
    assert(coli_metal_register_checked(weights_a,PAGE));
    assert(coli_metal_register_checked(weights_b,PAGE));
    assert(coli_metal_register_checked(weights_batch,PAGE));
    assert(!setenv("COLI_METAL_IQ2_XXS","1",1));
    q36_perf_init(); g_q36_perf_enabled=0;
    g_zc=0; /* copied-slot eligibility path for this isolated helper fixture */
    g_q36_e1_phase=E1_PHASE_DECODE;
    memset(g_q36_e1_iq2_gpu_rows,0,sizeof g_q36_e1_iq2_gpu_rows);
    memset(g_q36_e1_iq2_cpu_rows,0,sizeof g_q36_e1_iq2_cpu_rows);
    memset(g_q36_e1_iq2_discarded_gpu_rows,0,sizeof g_q36_e1_iq2_discarded_gpu_rows);
    g_q36_e1_iq2_operations=0; g_q36_e1_iq2_invalid=0;
    memset(&g_q36_e1_pending_cpu,0,sizeof g_q36_e1_pending_cpu);

    assert(!gq_matmul(reference,x,weights_a,GQ_IQ2_XXS,1,I,O));
    assert(!gq_matmul(reference+O,x,weights_b,GQ_IQ2_XXS,1,I,O));

    gq_act act={0}; assert(gq_act_set(&act,x,1,I)==0);
    float positive[2*O];
    assert(coli_metal_iq2_xxs_gemv(NULL,positive,act.q,act.d,weights_a,I,O));
    assert(coli_metal_iq2_xxs_gemv(NULL,positive+O,act.q,act.d,weights_b,I,O));

    /* First dispatch completes; the second is refused after registration
     * resolution but before submission. Runtime wrapper returns CPU fallback. */
    coli_metal_test_fail_iq2_dispatch_after(2);
    int metal_pair=q36_iq2_xxs_metal_try2_act(out,weights_a,GQ_IQ2_XXS,
                                             out+O,weights_b,GQ_IQ2_XXS,&act,O);
    assert(!metal_pair && coli_metal_test_iq2_dispatch_failures()==1);
    assert(g_q36_e1_pending_cpu.valid &&
           g_q36_e1_pending_cpu.gpu_completed_rows==O);
    assert(g_q36_e1_v2_active>=0);
    e1_iq2_op_v2 *v=&g_q36_e1_v2_entries[g_q36_e1_v2_active].op;
    assert(v->submitted_commands==1 && v->completed_commands==1 &&
           v->published_units==O && !v->completed_unpublished_units);
    gq_matmul2_act(out,weights_a,GQ_IQ2_XXS,out+O,weights_b,GQ_IQ2_XXS,&act,O);
    q36_e1_iq2_cpu_done();
    assert(!memcmp(out,reference,sizeof out));
    assert(g_q36_e1_iq2_operations==1 && !g_q36_e1_iq2_invalid &&
           !g_q36_e1_pending_cpu.valid);
    assert(g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE]==0 &&
           g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE]==2*O &&
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE]==O);
    assert(g_q36_e1_v2_operations==1 && g_q36_e1_v2_discarded[E1_PHASE_DECODE]==O &&
           !g_q36_e1_v2_completed_unpublished[E1_PHASE_DECODE] &&
           !g_q36_e1_v2_invalid);
    if (q36_iq2_verbose_on())
        assert(g_q36_iq2_eligible_matrices==2 &&
               g_q36_iq2_fallback_complete_matrices==2 &&
               g_q36_iq2_gpu_return_matrices==0);
    else
        assert(!g_q36_iq2_eligible_matrices && !g_q36_iq2_fallback_complete_matrices);
    printf("second GEMV refusal: CPU-completed=%llu discarded-GPU=%llu outputs-identical=yes\n",
           g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE],
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE]);
    gq_act_free(&act);

    assert(!setenv("COLI_METAL_IQ2_XXS_BATCH","1",1));
    gq_act batched={0}; assert(gq_act_set(&batched,x,BATCH,I)==0);
    for(int r=0;r<BATCH;r++) {
        assert(!gq_matmul(batch_ref+r*O,x+r*I,weights_a,GQ_IQ2_XXS,1,I,O));
        assert(!gq_matmul(batch_ref+BATCH*O+r*O,x+r*I,weights_b,GQ_IQ2_XXS,1,I,O));
    }
    float *batch_g=batch_out;
    float *batch_h=batch_out+BATCH*O;
    memset(g_q36_e1_iq2_gpu_rows,0,sizeof g_q36_e1_iq2_gpu_rows);
    memset(g_q36_e1_iq2_cpu_rows,0,sizeof g_q36_e1_iq2_cpu_rows);
    memset(g_q36_e1_iq2_discarded_gpu_rows,0,sizeof g_q36_e1_iq2_discarded_gpu_rows);
    g_q36_e1_iq2_operations=0; g_q36_e1_iq2_invalid=0;
    memset(&g_q36_e1_pending_cpu,0,sizeof g_q36_e1_pending_cpu);
    coli_metal_test_fail_iq2_multi_after(2);
    int metal_batch=q36_iq2_xxs_metal_try2_batch(batch_g,weights_a,GQ_IQ2_XXS,
                                                  batch_h,weights_b,GQ_IQ2_XXS,
                                                  &batched,O);
    assert(!metal_batch && coli_metal_test_iq2_dispatch_failures()==1);
    assert(g_q36_e1_pending_cpu.valid &&
           g_q36_e1_pending_cpu.gpu_completed_rows==2*BATCH*O-2*O);
    assert(g_q36_e1_v2_active>=0);
    v=&g_q36_e1_v2_entries[g_q36_e1_v2_active].op;
    assert(v->submitted_commands==1 && v->completed_commands==1 &&
           v->published_units==2*BATCH*O-2*O && !v->completed_unpublished_units);
    gq_matmul2_act(batch_g,weights_a,GQ_IQ2_XXS,batch_h,weights_b,
                   GQ_IQ2_XXS,&batched,O);
    q36_e1_iq2_cpu_done();
    assert(!memcmp(batch_out,batch_ref,sizeof batch_out));
    assert(g_q36_e1_iq2_operations==1 && !g_q36_e1_iq2_invalid &&
           !g_q36_e1_pending_cpu.valid);
    assert(g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE]==0 &&
           g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE]==2*BATCH*O &&
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE]==2*BATCH*O-2*O);
    assert(g_q36_e1_v2_discarded[E1_PHASE_DECODE]==O+2*BATCH*O-2*O &&
           !g_q36_e1_v2_completed_unpublished[E1_PHASE_DECODE] &&
           !g_q36_e1_v2_invalid);
    if (q36_iq2_verbose_on())
        assert(g_q36_iq2_eligible_matrices==4 &&
               g_q36_iq2_fallback_complete_matrices==4 &&
               g_q36_iq2_gpu_return_matrices==0);
    assert(q36_iq2_xxs_metal_try2_act(out,weights_a,GQ_IQ2_XXS,
                                       out+O,weights_b,GQ_IQ2_XXS,&(gq_act){
                                           .S=1,.I=I,.q=batched.q,.d=batched.d},O));
    /* The helper has returned; only now does this fixture accept/read out. */
    int unconsumed=0;
    for (int i=0;i<128;i++)
        if (g_q36_e1_v2_entries[i].live &&
            g_q36_e1_v2_entries[i].output==out &&
            !g_q36_e1_v2_entries[i].op.consumed_units) ++unconsumed;
    assert(unconsumed==1);
    q36_e1_v2_accept(out,O);
    q36_e1_v2_accept(out+O,O);
    assert(!memcmp(out,reference,sizeof out));
    if (q36_iq2_verbose_on())
        assert(g_q36_iq2_eligible_matrices==6 &&
               g_q36_iq2_gpu_return_matrices==2 &&
               g_q36_iq2_fallback_complete_matrices==4 &&
               g_q36_iq2_gu_matrices_read==0);
    else
        assert(!g_q36_iq2_eligible_matrices && !g_q36_iq2_gpu_return_matrices &&
               !g_q36_iq2_fallback_complete_matrices && !g_q36_iq2_gu_matrices_read);
    q36_e1_iq2_report();
    /* A cancelled live mux turn also emits a bounded cumulative snapshot on
     * stderr. No model or request payload is needed for this terminal case. */
    Model empty_model={0};
    Q36MuxReq cancelled={0};
    cancelled.q.slot=0;
    strcpy(cancelled.q.id,"fixture");
    cancelled.cancel=1;
    cancelled.active=1;
    g_q36_mux_cur=0;
    q36_mux_finish(&empty_model,&cancelled);
    assert(!cancelled.active);
    printf("later chunk refusal: CPU-completed=%llu discarded-GPU=%llu outputs-identical=yes\n",
           g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE],
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE]);
    gq_act_free(&batched);
    coli_metal_unregister(weights_a); coli_metal_unregister(weights_b);
    coli_metal_unregister(weights_batch);
    coli_metal_shutdown();
    return 0;
}
