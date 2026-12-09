/* Same-link Qwen synthetic dispatch: model-less, real Metal and Qwen paths.
 * No GGUF load, service, speculative gate bypass, or target inference. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>

#if !defined(COLI_METAL) || !defined(QWEN36_QPACK) || defined(NDEBUG)
#error "requires ordinary Metal Qwen/qpack linkage and assertions"
#endif

enum { D=256, I=32, PAGE=16384 };
static uint8_t gate[PAGE] __attribute__((aligned(PAGE)));
static uint8_t up[PAGE] __attribute__((aligned(PAGE)));
static uint8_t down[PAGE] __attribute__((aligned(PAGE)));

static void check_pending_reuse(void) {
    float scratch[2]={41,42};
    unsigned long long invalid=g_q36_e1_v2_invalid, consumed=g_q36_e1_v2_consumed[E1_PHASE_DECODE];
    q36_e1_v2_begin(2,1,1,scratch);
    int old=g_q36_e1_v2_active;
    e1_v2_observation o={2,1,1,1,0,2};
    assert(e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[old].op,&o,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[old].op,scratch,2,sizeof(float)));
    g_q36_e1_v2_active=-1; /* interrupted before caller's read */
    q36_e1_v2_begin(1,1,1,scratch+1); /* partially overlapping reused scratch */
    int newer=g_q36_e1_v2_active;
    assert(newer>=0 && g_q36_e1_v2_invalid==invalid+1 &&
           g_q36_e1_v2_entries[newer].op.units==1);
    q36_e1_v2_cpu_done();
    q36_e1_v2_accept(scratch+1,1); /* cannot attribute to abandoned GPU */
    assert(scratch[0]==41 && scratch[1]==42);
    assert(g_q36_e1_v2_consumed[E1_PHASE_DECODE]==consumed &&
           g_q36_e1_v2_cpu_direct[E1_PHASE_DECODE]>=1);
    float distinct=0;
    q36_e1_v2_begin(1,1,1,&distinct);
    int pending=g_q36_e1_v2_active;
    assert(e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[pending].op,
                                &(e1_v2_observation){2,1,1,1,0,1},E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[pending].op,
                                      &distinct,1,sizeof(float)));
    g_q36_e1_v2_active=-1;
    q36_e1_iq2_report(); /* distinct abandoned output stays explicitly pending */
    assert(g_q36_e1_v2_entries[pending].live &&
           g_q36_e1_v2_entries[pending].op.published_units==1);
    q36_e1_v2_fail_entry(&g_q36_e1_v2_entries[pending],"test interrupted owner");
    assert(g_q36_e1_v2_invalid==invalid+2);
    puts("PROFILE abandoned_reuse=invalid stale_consumed=0 distinct_pending=unresolved");
}

static void check_output_slices(void) {
    unsigned long long invalid=g_q36_e1_v2_invalid;
    float gate[2]={17,18}, up[2]={27,28};
    float *pair[2]={gate,up};
    q36_e1_v2_begin_slices(2,1,1,pair,2,1);
    int pair_owner=g_q36_e1_v2_active;
    e1_v2_observation o={2,1,1,1,0,2};
    assert(e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[pair_owner].op,&o,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[pair_owner].op,gate,1,sizeof(float)));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[pair_owner].op,up,1,sizeof(float)));

    float separate=0;
    float *separate_output[1]={&separate};
    q36_e1_v2_begin_slices(1,1,1,separate_output,1,1);
    assert(g_q36_e1_v2_invalid==invalid);
    q36_e1_v2_cpu_done();

    q36_e1_v2_accept(gate,1);
    q36_e1_v2_accept(up,1);
    assert(g_q36_e1_v2_invalid==invalid);

    float reused[2]={31,32};
    float *again[2]={reused,reused+1};
    q36_e1_v2_begin_slices(2,1,1,again,2,1);
    pair_owner=g_q36_e1_v2_active;
    assert(e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[pair_owner].op,&o,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[pair_owner].op,reused,1,sizeof(float)));
    assert(e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[pair_owner].op,reused+1,1,sizeof(float)));
    g_q36_e1_v2_active=-1;
    float *reused_output[1]={reused};
    q36_e1_v2_begin_slices(1,1,1,reused_output,1,1);
    assert(g_q36_e1_v2_invalid==invalid+1);
    q36_e1_v2_cpu_done();

    unsigned long long direct=g_q36_e1_v2_cpu_direct[E1_PHASE_DECODE];
    float cpu_pair[2]={41,42};
    float *cpu_outputs[2]={cpu_pair,cpu_pair+1};
    q36_e1_iq2_cpu_direct_slices(2,1,1,cpu_outputs,2,1);
    assert(g_q36_e1_v2_cpu_direct[E1_PHASE_DECODE]>=direct+2 &&
           g_q36_e1_v2_invalid==invalid+1);
    puts("PROFILE slices=disjoint+multi cpu_direct=actual_intervals abandoned_overlap=invalid");
}

static void check_slice_capacity(void) {
    float storage[2*E1_V2_MAX_SLICES+1]={0};
    float *outputs[E1_V2_MAX_SLICES+1];
    for (int i=0;i<E1_V2_MAX_SLICES+1;i++) outputs[i]=storage+2*i;
    const int counts[]={128,129,E1_V2_MAX_SLICES};
    unsigned long long invalid=g_q36_e1_v2_invalid;
    for (size_t i=0;i<sizeof counts/sizeof counts[0];i++) {
        int n=counts[i];
        q36_e1_v2_begin_slices((uint64_t)n,1,1,outputs,n,1);
        assert(g_q36_e1_v2_active>=0 &&
               g_q36_e1_v2_entries[g_q36_e1_v2_active].op.units==(uint64_t)n);
        q36_e1_v2_cpu_done();
        assert(g_q36_e1_v2_active==-1 && g_q36_e1_v2_invalid==invalid);
    }
    q36_e1_v2_begin_slices(E1_V2_MAX_SLICES+1,1,1,outputs,
                           E1_V2_MAX_SLICES+1,1);
    assert(g_q36_e1_v2_active==-1 && g_q36_e1_v2_invalid==invalid+1);
    printf("PROFILE slice_capacity=128,129,%d excessive=%d_rejected\n",
           E1_V2_MAX_SLICES,E1_V2_MAX_SLICES+1);
}

static void check_cpu_scratch_reuse(void) {
    float interleaved[8]={0};
    q36_e1_v2_begin(1,1,1,interleaved+7);
    int abandoned=g_q36_e1_v2_active;
    e1_v2_observation observation={2,1,1,1,0,1};
    assert(abandoned>=0 &&
           e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[abandoned].op,
                                &observation,E1_REASON_NONE) &&
           e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[abandoned].op,
                                      interleaved+7,1,sizeof(float)));
    g_q36_e1_v2_active=-1;

    /* Two mixed-format experts write four disjoint gate/up slices. */
    float *cpu_outputs[4]={interleaved,interleaved+2,interleaved+4,interleaved+6};
    unsigned long long invalid=g_q36_e1_v2_invalid;
    unsigned long long consumed=g_q36_e1_v2_consumed[E1_PHASE_DECODE];
    q36_e1_v2_cpu_scratch_write(cpu_outputs,4,2);
    assert(!g_q36_e1_v2_entries[abandoned].live &&
           g_q36_e1_v2_invalid==invalid+1);
    float *current_output[1]={interleaved+6};
    q36_e1_v2_begin_slices(1,1,1,current_output,1,1);
    int current=g_q36_e1_v2_active;
    assert(current>=0);
    e1_v2_observation current_observation={2,1,1,1,0,1};
    assert(e1_iq2_op_v2_observe(&g_q36_e1_v2_entries[current].op,
                                &current_observation,E1_REASON_NONE) &&
           e1_iq2_op_v2_publish_slice(&g_q36_e1_v2_entries[current].op,
                                      current_output[0],1,sizeof(float)));
    invalid=g_q36_e1_v2_invalid;
    q36_e1_v2_cpu_scratch_write(current_output,1,1);
    assert(g_q36_e1_v2_active==current &&
           g_q36_e1_v2_entries[current].live &&
           g_q36_e1_v2_invalid==invalid);
    interleaved[6]=73.f;
    q36_e1_v2_cpu_done();
    q36_e1_v2_accept(interleaved+6,1);
    assert(g_q36_e1_v2_consumed[E1_PHASE_DECODE]==consumed);
    puts("PROFILE cpu_scratch=interleaved_gate_up early_refusal_stale_consumed=0");
}

int main(void) {
    const char *disabled[]={"QWEN36_QPACK","COLI_METAL_IQ2_FUSE_GU",
                            "COLI_METAL_RESSET","COLI_METAL_UNTRACKED",
                            "Q36_EXP_I8","COLI_LOOKUP","Q36_MTP"};
    for (size_t i=0;i<sizeof disabled/sizeof disabled[0];i++) {
        const char *v=getenv(disabled[i]);
        assert((v && !strcmp(v,"0")) || (!v && i==0));
    }
    assert(!strcmp(getenv("COLI_METAL_IQ2_XXS"),"1") &&
           !strcmp(getenv("COLI_METAL_IQ2_XXS_BATCH"),"1") &&
           !strcmp(getenv("Q36_E1_ACCOUNTING"),"1"));
    assert(q36_e1_v2_on() && q36_iq2_batch_on() && !q36_iq2_fuse_gu_on());
    assert(coli_metal_init());
    double flush=0;
    assert(!coli_metal_resset_stats(&flush) && flush==0);
    assert(coli_metal_register_checked(gate,PAGE));
    assert(coli_metal_register_checked(up,PAGE));
    assert(coli_metal_register_checked(down,PAGE));
    assert(!coli_metal_register_checked(gate+128,PAGE)); /* overlap rejected */
    size_t count=0,bytes=0;
    coli_metal_stats(&count,&bytes);
    assert(!count && !bytes); /* raw registered slabs are not counted tensor handles */
    void *ranges[]={gate,up,down};
    for (int k=0;k<3;k++) {
        ColiMetalOwnerHold *lease=coli_metal_owner_hold(ranges[k],PAGE);
        assert(lease);
        coli_metal_owner_release(lease);
    }
    gate[1]=up[1]=0x3c; /* IQ2 f16 scales; all remaining codes bounded */
    Model m={0};
    GqExp gx={.hg=GQ_IQ2_XXS,.hu=GQ_IQ2_XXS,.hd=GQ_Q4_0};
    gx.hb_g=(int64_t)gq_row_bytes(gx.hg,D)*I;
    gx.hb_u=(int64_t)gq_row_bytes(gx.hu,D)*I;
    gx.hb_d=(int64_t)gq_row_bytes(gx.hd,I)*D;
    assert(gx.hb_g<PAGE && gx.hb_u<PAGE && gx.hb_d<PAGE);
    Slot slot={.eid=0,.zcg=gate,.zcu=up,.zcd=down};
    int indexed=0;
    LCache cache={.slots=&slot,.slot_by_expert=&indexed,.n=1,.cap=1};
    m.c=(Cfg){.hidden=D,.inter=I,.n_layers=1,.n_experts=1,.topk=1};
    m.gqx=&gx; m.cache=&cache;
    m.L=calloc(1,sizeof *m.L);
    assert(m.L);
    /* No GGUF loader in this harness: set only the Qwen registration gate
     * after all three real backend mappings were independently leased. */
    g_zc=1; g_iq2_zc_state=1;
    g_iq2_zc_intervals=3; g_iq2_zc_bytes=3*PAGE;
    assert(q36_iq2_expert_metal_enabled());
    q36_perf_init();
    g_q36_e1_phase=E1_PHASE_DECODE;
    float x[2*D], y[2*D]={0};
    for (int i=0;i<2*D;i++) x[i]=(float)((i%7)+1)*0.125f;
    int route[2]={0,0};
    float weight[2]={1.f,1.f};
    moe_gq_run(&m,0,x,1,y,route,weight);
    assert(!slot.busy && !g_q36_e1_v2_invalid);
    assert(g_q36_e1_v2_commands[E1_PHASE_DECODE]==2 &&
           g_q36_e1_v2_consumed[E1_PHASE_DECODE]==2*I &&
           g_q36_e1_v2_cpu[E1_PHASE_DECODE]==0);
    puts("PROFILE decode=gemv commands=2 published_consumed=64 down=cpu");
    fflush(stdout);
    g_q36_e1_phase=E1_PHASE_PREFILL;
    moe_gq_run(&m,0,x,2,y,route,weight);
    assert(!slot.busy && !g_q36_e1_v2_invalid);
    assert(g_q36_e1_v2_commands[E1_PHASE_PREFILL]==1 &&
           g_q36_e1_v2_submitted[E1_PHASE_PREFILL]==2*2*I &&
           g_q36_e1_v2_completed[E1_PHASE_PREFILL]==2*2*I &&
           g_q36_e1_v2_published[E1_PHASE_PREFILL]==2*2*I &&
           g_q36_e1_v2_consumed[E1_PHASE_PREFILL]==2*2*I &&
           g_q36_e1_v2_cpu[E1_PHASE_PREFILL]==0);
    assert(c30e_d3_records==1 && c30e_d3_last.valid &&
           c30e_d3_last.gate!=NULL && c30e_d3_last.up!=NULL &&
           c30e_d3_last.gate!=c30e_d3_last.up && c30e_d3_last.rows==2 &&
           c30e_d3_last.inner==I && c30e_d3_last.phase==E1_PHASE_PREFILL &&
           c30e_d3_last.submitted_commands==1 &&
           c30e_d3_last.completed_commands==1 &&
           c30e_d3_last.submitted_units==2*2*I &&
           c30e_d3_last.completed_units==2*2*I &&
           c30e_d3_last.published_units==2*2*I);
    puts("PROFILE gathered=multi commands=1 dispatches=2 rows=2 submitted=128 completed=128 published=128 consumed=128 cpu_fallback=0");
    fflush(stdout);
    /* A registered slab is not enough if the exact subrange is uncovered. */
    coli_metal_unregister(up);
    g_q36_e1_phase=E1_PHASE_DECODE;
    unsigned long long submitted=g_q36_e1_v2_submitted[E1_PHASE_DECODE];
    moe_gq_run(&m,0,x,1,y,route,weight);
    assert(!slot.busy && g_q36_e1_v2_submitted[E1_PHASE_DECODE]==submitted+I &&
           g_q36_e1_v2_discarded[E1_PHASE_DECODE]==I &&
           g_q36_e1_v2_cpu_recomputed[E1_PHASE_DECODE]==2*I &&
           !g_q36_e1_v2_invalid);
    puts("PROFILE uncovered=first_completed_second_pre_submit submitted_delta=32 discarded=32 cpu_recomputed=64");
    assert(coli_metal_register_checked(up,PAGE));
    /* Ineligible matrix type cannot enter the IQ2 pair dispatch. */
    gx.hu=GQ_Q4_0;
    submitted=g_q36_e1_v2_submitted[E1_PHASE_DECODE];
    moe_gq_run(&m,0,x,1,y,route,weight);
    assert(!slot.busy && g_q36_e1_v2_submitted[E1_PHASE_DECODE]==submitted);
    puts("PROFILE ineligible=cpu no_iq2_submission=1");
    gx.hu=GQ_IQ2_XXS;
    check_pending_reuse();
    check_output_slices();
    check_slice_capacity();
    check_cpu_scratch_reuse();
    uint16_t kv[4]={0};
    float src[4]={0.5f,-0.25f,1.f,0.f};
    q36_kv_put(kv,0,src,4);
    assert(q36_kv16() && q36_kv_dot(src,kv,0,4)>0.f);
    assert(!coli_metal_kv_write(NULL,NULL,NULL,NULL,NULL,0,0,0,0,0.f,0.f));
    puts("PROFILE cpu_kv=roundtrip gpu_kv=refused");
    coli_metal_unregister(gate);
    coli_metal_unregister(up);
    coli_metal_unregister(down);
    coli_metal_stats(&count,&bytes);
    assert(!count && !bytes);
    coli_metal_shutdown();
    free(m.L);
    assert(!g_q36_e1_pending_cpu.valid);
    puts("PROFILE ownership=drained metadata=zero qpack=linked_not_entered");
    return 0;
}
