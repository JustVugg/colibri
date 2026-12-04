/* Real Metal command terminals with a test-only caller-visible error.
 * Uses synthetic weights only: no snapshot, model loader or serving path. */
#define COLI_QWEN_OWNER_TEST 1
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>
#include <stdatomic.h>

#if !defined(COLI_METAL) || !defined(COLI_METAL_LIFETIME_TEST) || defined(NDEBUG)
#error "requires Metal lifetime hooks and assertions"
#endif

enum { WIDTH = 256, PAGE = 16384, CHUNK_ROWS = 65, WAIT_MS = 3000 };
enum Path { DENSE, PAIR, CHUNKED, GEMM };

static uint8_t gate_weights[PAGE] __attribute__((aligned(PAGE)));
static uint8_t up_weights[PAGE] __attribute__((aligned(PAGE)));
static float input[CHUNK_ROWS * WIDTH];
static const float sentinel = 12345.f;

typedef struct {
    enum Path path;
    int rows;
    gq_act act;
    float gate[CHUNK_ROWS], up[CHUNK_ROWS], gate_ref[CHUNK_ROWS], up_ref[CHUNK_ROWS];
} Projection;

typedef struct {
    void *base;
    atomic_int returned;
} Retirement;

static void *retire(void *arg) {
    Retirement *r = arg;
    coli_metal_unregister(r->base);
    atomic_store(&r->returned, 1);
    return NULL;
}

static void expect_unpublished(uint64_t previously_completed, e1_reason reason) {
    assert(g_q36_e1_pending_cpu.valid && g_q36_e1_pending_cpu.gpu_reason == reason);
    assert(g_q36_e1_pending_cpu.gpu_completed_rows == previously_completed);
    assert(!g_q36_e1_iq2_operations && !g_q36_e1_iq2_invalid);
    assert(!g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] &&
           !g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] &&
           !g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE]);
    assert(g_q36_e1_v2_active >= 0);
    e1_iq2_op_v2 *v = &g_q36_e1_v2_entries[g_q36_e1_v2_active].op;
    assert(v->completed_unpublished_units == (previously_completed == 128 ? 2 : 1));
    assert(v->published_units == previously_completed);
    assert(v->injected_commands == 1 && v->completed_commands >= 1);
    assert(!v->consumed_units && !v->cpu_units);
}

static float *dense_out;
static void before_dense_cpu(void) {
    assert(*dense_out == sentinel);
    expect_unpublished(0, E1_REASON_DISPATCH);
}

static void *project(void *arg) {
    Projection *p = arg;
    if (p->path == DENSE) {
        QW weight = {.gq = gate_weights, .gq_type = GQ_IQ2_XXS, .gs = 1.f,
                     .gq_metal_len = PAGE};
        dense_out = p->gate;
        q36_test_before_cpu_fallback = before_dense_cpu;
        matmul_d(p->gate, input, &weight, 1, WIDTH, 1);
        q36_test_before_cpu_fallback = NULL;
    } else if (p->path == GEMM) {
        assert(!coli_metal_iq2_xxs_gemm(NULL, p->gate, p->act.q, p->act.d,
                                        gate_weights, p->rows, WIDTH, 1));
        for (int row = 0; row < p->rows; ++row) assert(p->gate[row] == sentinel);
        return NULL;
    } else {
        int ok = p->path == PAIR
            ? q36_iq2_xxs_metal_try2_act(p->gate, gate_weights, GQ_IQ2_XXS,
                                         p->up, up_weights, GQ_IQ2_XXS, &p->act, 1)
            : q36_iq2_xxs_metal_try2_batch(p->gate, gate_weights, GQ_IQ2_XXS,
                                           p->up, up_weights, GQ_IQ2_XXS, &p->act, 1);
        assert(!ok);
        int last = p->rows - 1;
        assert(p->up[last] == sentinel);
        /* The prior successful command wrote its chunk (or the first GEMV). */
        assert(p->gate[0] != sentinel);
        if (p->path == CHUNKED) {
            assert(p->up[0] != sentinel && p->gate[last] == sentinel);
        }
        expect_unpublished(p->path == PAIR ? 1 : 128, E1_REASON_COMPLETION);
        gq_matmul2_act(p->gate, gate_weights, GQ_IQ2_XXS,
                       p->up, up_weights, GQ_IQ2_XXS, &p->act, 1);
        q36_e1_iq2_cpu_done();
        assert(!memcmp(p->up, p->up_ref, p->rows * sizeof(float)));
    }
    assert(!memcmp(p->gate, p->gate_ref, p->rows * sizeof(float)));
    assert(!g_q36_e1_pending_cpu.valid);
    return NULL;
}

static void check_terminal(enum Path path, const char *name, int rows, unsigned nth,
                           unsigned leases, unsigned cpu, unsigned discarded) {
    Projection p = {.path = path, .rows = rows};
    for (int row = 0; row < rows; ++row) {
        p.gate[row] = p.up[row] = sentinel;
        const float *x = input + row * WIDTH;
        assert(!gq_matmul(p.gate_ref + row, x, gate_weights, GQ_IQ2_XXS, 1, WIDTH, 1));
        assert(!gq_matmul(p.up_ref + row, x, up_weights, GQ_IQ2_XXS, 1, WIDTH, 1));
    }
    assert(!gq_act_set(&p.act, input, rows, WIDTH));
    assert(coli_metal_register_checked(gate_weights, PAGE));
    assert(coli_metal_register_checked(up_weights, PAGE));
    g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] = 0;
    g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] = 0;
    g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] = 0;
    g_q36_e1_iq2_operations = 0;
    for (int i=E1_PHASE_PREFILL;i<=E1_PHASE_VERIFY;i++) {
        g_q36_e1_v2_submitted[i] = 0;
        g_q36_e1_v2_consumed[i] = 0;
        g_q36_e1_v2_discarded[i] = 0;
        g_q36_e1_v2_completed_unpublished[i] = 0;
        g_q36_e1_v2_completed[i] = 0;
        g_q36_e1_v2_published[i] = 0;
        g_q36_e1_v2_error[i] = 0;
        g_q36_e1_v2_cpu[i] = 0;
        g_q36_e1_v2_cpu_recomputed[i] = 0;
        g_q36_e1_v2_cpu_direct[i] = 0;
        g_q36_e1_v2_commands[i] = 0;
        g_q36_e1_v2_injected[i] = 0;
    }
    g_q36_e1_v2_operations = g_q36_e1_v2_invalid = 0;

    pthread_t worker, retirees[2];
    Retirement retiring[2] = {{.base = path == PAIR ? up_weights : gate_weights},
                              {.base = up_weights}};
    coli_metal_test_iq2_terminal_arm(nth);
    assert(!pthread_create(&worker, NULL, project, &p));
    assert(coli_metal_test_iq2_terminal_wait_pending(WAIT_MS));
    for (unsigned i = 0; i < leases; ++i) {
        coli_metal_test_watch_drain(retiring[i].base);
        assert(!pthread_create(&retirees[i], NULL, retire, &retiring[i]));
        assert(coli_metal_test_wait_drain_leases(WAIT_MS));
        assert(!atomic_load(&retiring[i].returned));
    }
    ColiMetalIq2TerminalTest before = coli_metal_test_iq2_terminal_result();
    assert(before.submitted_pending == 1 && !before.completed && !before.device_errors &&
           !before.releases && !before.simulated);
    coli_metal_test_iq2_terminal_resume();
    assert(!pthread_join(worker, NULL));
    for (unsigned i = 0; i < leases; ++i) {
        assert(!pthread_join(retirees[i], NULL));
        assert(atomic_load(&retiring[i].returned));
    }
    ColiMetalIq2TerminalTest after = coli_metal_test_iq2_terminal_result();
    assert(after.submitted_pending == 1 && after.completed == 1 && !after.device_errors &&
           after.releases == leases && after.simulated == 1);
    assert(g_q36_e1_iq2_operations == (cpu != 0) && !g_q36_e1_iq2_invalid);
    assert(g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] == cpu &&
           g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] == 0 &&
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] == discarded);
    assert(g_q36_e1_v2_operations == (cpu != 0) && !g_q36_e1_v2_invalid);
    assert(g_q36_e1_v2_completed_unpublished[E1_PHASE_DECODE] ==
           (cpu ? (path == CHUNKED ? 2 : 1) : 0));
    assert(g_q36_e1_v2_discarded[E1_PHASE_DECODE] == discarded &&
           !g_q36_e1_v2_consumed[E1_PHASE_DECODE]);
    if (cpu) {
        assert(g_q36_e1_v2_cpu[E1_PHASE_DECODE]==cpu &&
               g_q36_e1_v2_published[E1_PHASE_DECODE]==discarded &&
               g_q36_e1_v2_completed[E1_PHASE_DECODE]==
                   discarded+g_q36_e1_v2_completed_unpublished[E1_PHASE_DECODE] &&
               g_q36_e1_v2_submitted[E1_PHASE_DECODE]==
                   g_q36_e1_v2_completed[E1_PHASE_DECODE] &&
               !g_q36_e1_v2_error[E1_PHASE_DECODE] &&
               g_q36_e1_v2_injected[E1_PHASE_DECODE]==1);
    }
    printf("TERMINAL %s submitted_pending=1 completed=1 device_errors=0 releases=%u "
           "simulated=1 cpu=%u gpu=0 discarded=%u\n", name, after.releases, cpu, discarded);
    gq_act_free(&p.act);
    coli_metal_unregister(gate_weights);
    coli_metal_unregister(up_weights);
}

static void check_v2_validator(void) {
    e1_iq2_op_v2 op;
    e1_v2_observation observed = {2,1,2,2,1,2}; /* real Completed, injected Error */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,2));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_COMPLETION));
    assert(op.completed_units==2 && op.completed_unpublished_units==2 &&
           !op.published_units && op.injected_commands==1);
    assert(e1_iq2_op_v2_cpu_done(&op,2));
    assert(op.cpu_recomputed_units==2 && !op.cpu_direct_units);
    assert(e1_iq2_op_v2_finalize(&op,1));
    observed = (e1_v2_observation){2,2,2,2,0,1}; /* actual terminal Error */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_COMPLETION));
    assert(!op.completed_units && op.error_units==1 && !op.injected_commands);
    assert(e1_iq2_op_v2_cpu_done(&op,1) && e1_iq2_op_v2_finalize(&op,1));
    assert(op.cpu_recomputed_units==1 && !op.cpu_direct_units);
    observed = (e1_v2_observation){0,0,0,0,0,1}; /* missing submission witness */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_FAILURE_UNKNOWN));
    assert(op.submission_unknown_units==1 && op.unknown_units==1 &&
           !op.submitted_units);
    assert(e1_iq2_op_v2_cpu_done(&op,1) && e1_iq2_op_v2_finalize(&op,0));
    observed = (e1_v2_observation){2,3,3,2,0,1}; /* unexpected terminal */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_FAILURE_UNKNOWN));
    assert(op.submitted_units==1 && op.unknown_units==1 && !op.completed_units);
    assert(e1_iq2_op_v2_cpu_done(&op,1) && e1_iq2_op_v2_finalize(&op,0));
    observed = (e1_v2_observation){2,1,1,0,0,1}; /* unknown copy/publication */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_FAILURE_UNKNOWN));
    assert(op.completed_units==1 && op.publication_unknown_units==1 &&
           !op.published_units && !op.completed_unpublished_units);
    assert(e1_iq2_op_v2_cpu_done(&op,1) && e1_iq2_op_v2_finalize(&op,0));
    uint64_t units=123;
    assert(!e1_iq2_work_units(UINT64_MAX,2,1,&units) && !units);
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    observed = (e1_v2_observation){2,1,1,1,0,1};
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE));
    float one=1;
    assert(e1_iq2_op_v2_publish_slice(&op,&one,1,sizeof one));
    assert(e1_iq2_op_v2_dispose_slice(&op,&one,1,E1_V2_SLICE_CONSUMED));
    assert(e1_iq2_op_v2_finalize(&op,1));
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_cpu_done(&op,1));
    assert(op.cpu_direct_units==1 && !op.cpu_recomputed_units);
    assert(e1_iq2_op_v2_finalize(&op,1));
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&op,&one,1,sizeof one));
    assert(e1_iq2_op_v2_dispose_slice(&op,&one,1,E1_V2_SLICE_CONSUMED));
    assert(!e1_iq2_op_v2_dispose_slice(&op,&one,1,E1_V2_SLICE_CONSUMED) &&
           !op.valid); /* duplicate acceptance poisons, never counts twice */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,2));
    observed = (e1_v2_observation){2,1,1,1,0,1};
    float distinct[2]={0};
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&op,distinct,1,sizeof(float)));
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE));
    assert(e1_iq2_op_v2_publish_slice(&op,distinct+1,1,sizeof(float)));
    op.slices[1].command=0; /* total dots match, individual command does not */
    assert(!e1_iq2_op_v2_finalize(&op,0) && !op.valid);
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,2));
    observed = (e1_v2_observation){2,1,1,1,0,2};
    assert(e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE));
    float overlap[2]={0};
    assert(e1_iq2_op_v2_publish_slice(&op,overlap,2,sizeof(float)));
    assert(!e1_iq2_op_v2_publish_slice(&op,overlap+1,1,sizeof(float)) &&
           !op.valid); /* same command cannot claim overlapping output slices */
    assert(e1_iq2_op_v2_init(&op,E1_PHASE_DECODE,1));
    op.submitted_units=UINT64_MAX;
    observed = (e1_v2_observation){2,1,1,1,0,1};
    assert(!e1_iq2_op_v2_observe(&op,&observed,E1_REASON_NONE) && !op.valid);
    printf("V2 terminal-classification unknown overflow complete-case PASS\n");
}

static void check_noncurrent_failure_and_overflow(void) {
    float first=0,second=0;
    q36_e1_v2_begin(1,1,1,&first);
    int old=g_q36_e1_v2_active;
    assert(old>=0);
    q36_e1_v2_begin(1,1,1,&second);
    int current=g_q36_e1_v2_active;
    assert(current>=0 && current!=old);
    unsigned long long before=g_q36_e1_v2_invalid;
    g_q36_e1_v2_entries[old].op.valid=0;
    q36_e1_v2_finish(&g_q36_e1_v2_entries[old]);
    assert(g_q36_e1_v2_invalid==before+1 &&
           g_q36_e1_v2_active==current &&
           g_q36_e1_v2_entries[current].live);
    q36_e1_v2_cpu_done();
    assert(!g_q36_e1_v2_entries[current].live);
    q36_e1_v2_begin(1,1,1,&first);
    old=g_q36_e1_v2_active;
    ColiIq2Result observed={COLI_IQ2_SUBMITTED,COLI_IQ2_TERMINAL_COMPLETED,
                             COLI_IQ2_TERMINAL_COMPLETED,COLI_IQ2_PUBLISHED,
                             COLI_IQ2_REFUSAL_UNKNOWN,0};
    float *out[1]={&first};
    q36_e1_v2_observe(&observed,1,out,1,1);
    q36_e1_v2_begin(1,1,1,&second);
    current=g_q36_e1_v2_active;
    g_q36_e1_v2_entries[old].op.published_units=0; /* force consumer mismatch */
    q36_e1_v2_accept(&first,1);
    assert(g_q36_e1_v2_active==current &&
           g_q36_e1_v2_entries[current].live &&
           !g_q36_e1_v2_entries[old].live &&
           g_q36_e1_v2_invalid==before+2);
    q36_e1_v2_cpu_done();
    float pair[2]={0};
    q36_e1_v2_begin(2,1,1,pair);
    old=g_q36_e1_v2_active;
    float *first_out[1]={pair}, *second_out[1]={pair+1};
    q36_e1_v2_observe(&observed,1,first_out,1,1);
    q36_e1_v2_observe(&observed,1,second_out,1,1);
    g_q36_e1_v2_active=-1;
    q36_e1_v2_accept(pair,1);
    q36_e1_v2_begin(1,1,1,&second);
    current=g_q36_e1_v2_active;
    q36_e1_v2_accept(pair,1); /* repeat a consumed slice before up is read */
    assert(g_q36_e1_v2_active==current &&
           !g_q36_e1_v2_entries[old].live &&
           g_q36_e1_v2_entries[current].live &&
           g_q36_e1_v2_invalid==before+3);
    q36_e1_v2_cpu_done();
    unsigned long long operations=g_q36_e1_v2_operations;
    unsigned long long cpu=g_q36_e1_v2_cpu[E1_PHASE_DECODE];
    g_q36_e1_v2_cpu[E1_PHASE_DECODE]=ULLONG_MAX;
    q36_e1_v2_begin(1,1,1,NULL);
    q36_e1_v2_cpu_done();
    assert(g_q36_e1_v2_cpu[E1_PHASE_DECODE]==ULLONG_MAX &&
           g_q36_e1_v2_operations==operations &&
           g_q36_e1_v2_invalid==before+4);
    g_q36_e1_v2_cpu[E1_PHASE_DECODE]=cpu;
    printf("V2 noncurrent failure and cumulative overflow PASS\n");
}

static void check_synthetic_down_accept(void) {
    assert(coli_metal_register_checked(gate_weights,PAGE));
    gq_act a={0};
    assert(!gq_act_set(&a,input,1,WIDTH));
    float down=sentinel, sum=0;
    unsigned long long before=g_q36_e1_v2_consumed[E1_PHASE_DECODE];
    assert(q36_iq2_xxs_metal_try_act(&down,gate_weights,GQ_IQ2_XXS,&a,1));
    int pending=0;
    for (int i=0;i<128;i++)
        pending+=g_q36_e1_v2_entries[i].live &&
                 g_q36_e1_v2_entries[i].output==&down;
    assert(pending==1 && g_q36_e1_v2_consumed[E1_PHASE_DECODE]==before);
    /* Mirrors moe_gq_decode's post-down routed-accumulation boundary. */
    q36_e1_v2_accept(&down,1);
    sum+=down;
    assert(sum==down && g_q36_e1_v2_consumed[E1_PHASE_DECODE]==before+1);
    gq_act_free(&a);
    coli_metal_unregister(gate_weights);
    puts("V2 synthetic eligible down acceptance PASS (not target D5)");
}

static void check_successful_consumption(void) {
    float out=sentinel;
    QW weight={.gq=gate_weights,.gq_type=GQ_IQ2_XXS,.gs=1.f,.gq_metal_len=PAGE};
    assert(coli_metal_register_checked(gate_weights,PAGE));
    size_t count=0,bytes=0;
    coli_metal_stats(&count,&bytes);
    matmul_d(&out,input,&weight,1,WIDTH,1);
    assert(out!=sentinel && !g_q36_e1_v2_invalid);
    assert(g_q36_e1_v2_consumed[E1_PHASE_DECODE]==1);
    assert(g_q36_e1_v2_operations==1 && !g_q36_e1_v2_entries[0].live);
    ColiIq2Result r;
    gq_act a={0};
    assert(!gq_act_set(&a,input,1,WIDTH));
    out=sentinel;
    assert(coli_iq2_gemv_outcome(NULL,&out,a.q,a.d,gate_weights,WIDTH,1,NULL,&r));
    assert(r.submission==COLI_IQ2_SUBMITTED &&
           r.observed_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.effective_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.publication==COLI_IQ2_PUBLISHED && !r.injected);
    gq_act_free(&a);
    assert(!gq_act_set(&a,input,2,WIDTH));
    float batched[2]={sentinel,sentinel}, legacy[2]={sentinel,sentinel};
    assert(coli_iq2_gemm_outcome(NULL,batched,a.q,a.d,gate_weights,2,WIDTH,1,&r));
    assert(r.submission==COLI_IQ2_SUBMITTED &&
           r.observed_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.effective_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.publication==COLI_IQ2_PUBLISHED && !r.injected);
    assert(coli_metal_iq2_xxs_gemm(NULL,legacy,a.q,a.d,gate_weights,2,WIDTH,1));
    assert(!memcmp(batched,legacy,sizeof batched));
    assert(coli_metal_register_checked(up_weights,PAGE));
    float multi_gate[2]={sentinel,sentinel}, multi_up[2]={sentinel,sentinel};
    float multi_gate_legacy[2]={sentinel,sentinel}, multi_up_legacy[2]={sentinel,sentinel};
    const void *mw[2]={gate_weights,up_weights};
    float *mo[2]={multi_gate,multi_up};
    float *ml[2]={multi_gate_legacy,multi_up_legacy};
    assert(coli_iq2_multi_outcome(a.q,a.d,2,mw,mo,2,WIDTH,1,&r));
    assert(r.submission==COLI_IQ2_SUBMITTED &&
           r.observed_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.effective_terminal==COLI_IQ2_TERMINAL_COMPLETED &&
           r.publication==COLI_IQ2_PUBLISHED && !r.injected);
    assert(coli_metal_iq2_xxs_multi(a.q,a.d,2,mw,ml,2,WIDTH,1));
    assert(!memcmp(multi_gate,multi_gate_legacy,sizeof multi_gate) &&
           !memcmp(multi_up,multi_up_legacy,sizeof multi_up));
    gq_act_free(&a);
    assert(!gq_act_set(&a,input,1,WIDTH));
    float pair_gate=sentinel,pair_up=sentinel;
    assert(q36_iq2_xxs_metal_try2_act(&pair_gate,gate_weights,GQ_IQ2_XXS,
                                      &pair_up,up_weights,GQ_IQ2_XXS,&a,1));
    int pending=0;
    for (int i=0;i<128;i++)
        pending+=g_q36_e1_v2_entries[i].live &&
            g_q36_e1_v2_entries[i].output==&pair_gate;
    assert(pending==1);
    q36_e1_iq2_report(); /* output not yet read: pending consumer is unknown */
    q36_e1_v2_accept(&pair_gate,1);
    q36_e1_v2_accept(&pair_up,1);
    assert(!g_q36_e1_v2_invalid);
    gq_act_free(&a);
    coli_metal_unregister(gate_weights);
    coli_metal_unregister(up_weights);
    printf("V2 successful caller consumption and boolean parity PASS\n");
}

static uint8_t meta_a[PAGE] __attribute__((aligned(PAGE)));
static uint8_t meta_b[PAGE*2] __attribute__((aligned(PAGE)));
static atomic_int meta_done;
static void *meta_snapshots(void *unused) {
    (void)unused;
    while (!atomic_load(&meta_done)) {
        size_t count,bytes;
        coli_metal_stats(&count,&bytes);
        assert((count==0 && bytes==0) ||
               (count==1 && (bytes==PAGE || bytes==PAGE*2)) ||
               (count==2 && bytes==PAGE*3));
    }
    return NULL;
}
static void check_metadata(void) {
    size_t count,bytes;
    pthread_t reader;
    assert(!pthread_create(&reader,NULL,meta_snapshots,NULL));
    for (int i=0;i<32;i++) {
        ColiMetalSlotBuffer *a=coli_metal_slot_register(meta_a,PAGE);
        ColiMetalSlotBuffer *b=coli_metal_slot_register(meta_b,PAGE*2);
        assert(a && b);
        coli_metal_stats(&count,&bytes);
        assert(count==2 && bytes==PAGE*3);
        coli_metal_slot_unregister(a);
        coli_metal_slot_unregister(b);
    }
    atomic_store(&meta_done,1);
    assert(!pthread_join(reader,NULL));
    coli_metal_stats(&count,&bytes);
    assert(!count && !bytes && !coli_metal_test_tensor_meta_invalid());
    ColiMetalSlotBuffer *retired=coli_metal_slot_register(meta_a,PAGE);
    assert(retired);
    coli_metal_shutdown();
    coli_metal_stats(&count,&bytes);
    assert(!count && !bytes);
    assert(coli_metal_init());
    ColiMetalSlotBuffer *current=coli_metal_slot_register(meta_b,PAGE*2);
    assert(current);
    coli_metal_slot_unregister(retired); /* old generation must not subtract */
    coli_metal_stats(&count,&bytes);
    assert(count==1 && bytes==PAGE*2 && !coli_metal_test_tensor_meta_invalid());
    coli_metal_slot_unregister(current);
    coli_metal_stats(&count,&bytes);
    assert(!count && !bytes);
    printf("METADATA coherent-pair reset stale-generation PASS\n");
}

int main(void) {
    gate_weights[1] = up_weights[1] = 0x3c;
    for (int i = 2; i < 66; ++i) {
        gate_weights[i] = (uint8_t)(7 * i);
        up_weights[i] = (uint8_t)(11 * i);
    }
    for (int i = 0; i < CHUNK_ROWS * WIDTH; ++i) input[i] = (float)(i % 17 - 8) * 0.125f;
    assert(coli_metal_init());
    assert(!setenv("COLI_METAL_IQ2_XXS", "1", 1));
    assert(!setenv("COLI_METAL_IQ2_XXS_BATCH", "1", 1));
    q36_perf_init();
    g_q36_perf_enabled = 0;
    g_zc = 0; /* synthetic registered slots, with process-lifetime storage */
    g_q36_e1_phase = E1_PHASE_DECODE;
    check_terminal(DENSE, "dense-gemv", 1, 1, 1, 1, 0);
    check_terminal(PAIR, "second-gemv", 1, 2, 1, 2, 1);
    check_terminal(CHUNKED, "later-multi-chunk", CHUNK_ROWS, 2, 2, 130, 128);
    check_terminal(GEMM, "standalone-gemm", 2, 1, 1, 0, 0);
    check_v2_validator();
    check_successful_consumption();
    check_synthetic_down_accept();
    check_noncurrent_failure_and_overflow();
    check_metadata();
    coli_metal_shutdown();
    return 0;
}
