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
    printf("TERMINAL %s submitted_pending=1 completed=1 device_errors=0 releases=%u "
           "simulated=1 cpu=%u gpu=0 discarded=%u\n", name, after.releases, cpu, discarded);
    gq_act_free(&p.act);
    coli_metal_unregister(gate_weights);
    coli_metal_unregister(up_weights);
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
    coli_metal_shutdown();
    return 0;
}
