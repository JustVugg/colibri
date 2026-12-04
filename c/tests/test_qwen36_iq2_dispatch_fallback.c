/* Engine matmul_d fallback holds a registered QW until CPU consumption ends.
 * Controlled direct-call interleaving; not a public concurrent-close claim. */
#define COLI_QWEN_OWNER_TEST 1
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>
#include <time.h>

#if !defined(COLI_METAL) || !defined(COLI_METAL_LIFETIME_TEST) || defined(NDEBUG)
#error "requires Metal lifetime test hooks and enabled assertions"
#endif

static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int paused, resume_reader, free_boundary, reader_done;
static QW weight;
static float input[256], output[1], reference[1];

static void wait_for(int *flag) {
    struct timespec deadline;
    if (clock_gettime(CLOCK_REALTIME, &deadline)) abort();
    deadline.tv_sec += 5;
    while (!*flag) if (pthread_cond_timedwait(&cv, &mx, &deadline)) abort();
}
static void on_fallback(void) {
    pthread_mutex_lock(&mx);
    paused = 1;
    pthread_cond_broadcast(&cv);
    wait_for(&resume_reader);
    pthread_mutex_unlock(&mx);
}
static void on_free(void) {
    pthread_mutex_lock(&mx);
    free_boundary = 1;
    pthread_cond_broadcast(&cv);
    /* Keep mutation/failure cases from freeing memory under the reader. */
    wait_for(&reader_done);
    pthread_mutex_unlock(&mx);
}
static void *reader(void *unused) {
    (void)unused;
    matmul_d(output, input, &weight, 1, 256, 1);
    pthread_mutex_lock(&mx);
    reader_done = 1;
    pthread_cond_broadcast(&cv);
    pthread_mutex_unlock(&mx);
    return NULL;
}
static void *destroyer(void *unused) {
    (void)unused;
    qw_free(&weight);
    return NULL;
}
int main(void) {
    pthread_t r, d;
    void *p = NULL;
    int rc = posix_memalign(&p, 16384, 16384);
    assert(!rc && p);
    memset(p, 0, 16384);
    ((uint8_t *)p)[0] = 0;
    ((uint8_t *)p)[1] = 0x3c; /* f16 1.0; remaining bytes are valid IQ2 codes */
    for (int i = 0; i < 256; i++) input[i] = (i % 7 + 1) * 0.125f;
    assert(!gq_matmul(reference, input, p, GQ_IQ2_XXS, 1, 256, 1));
    assert(isfinite(reference[0]) && reference[0] != 0.f);
    weight.gq = p;
    weight.gq_type = GQ_IQ2_XXS;
    weight.gs = 1.f;
    assert(coli_metal_init());
    assert(coli_metal_register_checked(p, 16384));
    weight.gq_metal_len = 16384;
    assert(!setenv("COLI_METAL_IQ2_XXS", "1", 1));
    q36_perf_init();
    g_q36_perf_enabled = 0;
    g_q36_e1_phase = E1_PHASE_DECODE;
    memset(g_q36_e1_iq2_gpu_rows, 0, sizeof g_q36_e1_iq2_gpu_rows);
    memset(g_q36_e1_iq2_cpu_rows, 0, sizeof g_q36_e1_iq2_cpu_rows);
    memset(g_q36_e1_iq2_discarded_gpu_rows, 0, sizeof g_q36_e1_iq2_discarded_gpu_rows);
    g_q36_e1_iq2_invalid = 0;
    g_q36_e1_iq2_operations = 0;
    memset(&g_q36_e1_pending_cpu, 0, sizeof g_q36_e1_pending_cpu);
    /* A successful real backend call establishes that the registered fixture
     * is dispatchable before the injected failure exercises matmul_d. */
    gq_act act = {0};
    assert(!gq_act_set(&act, input, 1, 256));
    float gpu[1];
    assert(coli_metal_iq2_xxs_gemv(NULL, gpu, act.q, act.d, p, 256, 1));
    assert(fabsf(gpu[0] - reference[0]) <= 1e-5f * (1.f + fabsf(reference[0])));
    gq_act_free(&act);
    coli_metal_test_watch_drain(p);
    q36_test_before_cpu_fallback = on_fallback;
    q36_test_before_weight_free = on_free;
    coli_metal_test_fail_next_iq2_dispatch();
    rc = pthread_create(&r, NULL, reader, NULL);
    assert(!rc);
    pthread_mutex_lock(&mx);
    wait_for(&paused);
    pthread_mutex_unlock(&mx);
    assert(coli_metal_test_iq2_dispatch_failures() == 1);
    rc = pthread_create(&d, NULL, destroyer, NULL);
    assert(!rc);
    assert(coli_metal_test_wait_drain_leases(5000));
    pthread_mutex_lock(&mx);
    assert(!free_boundary);
    resume_reader = 1;
    pthread_cond_broadcast(&cv);
    pthread_mutex_unlock(&mx);
    rc = pthread_join(r, NULL); assert(!rc);
    rc = pthread_join(d, NULL); assert(!rc);
    assert(free_boundary && !memcmp(output, reference, sizeof output));
    assert(g_q36_e1_iq2_cpu_rows[E1_PHASE_DECODE] == 1 &&
           g_q36_e1_iq2_gpu_rows[E1_PHASE_DECODE] == 0 &&
           g_q36_e1_iq2_discarded_gpu_rows[E1_PHASE_DECODE] == 0 &&
           g_q36_e1_iq2_operations == 1 && !g_q36_e1_iq2_invalid &&
           !g_q36_e1_pending_cpu.valid);
    assert(g_q36_e1_v2_operations==1 && !g_q36_e1_v2_invalid &&
           !g_q36_e1_v2_submitted[E1_PHASE_DECODE] &&
           !g_q36_e1_v2_completed_unpublished[E1_PHASE_DECODE] &&
           !g_q36_e1_v2_discarded[E1_PHASE_DECODE]);
    coli_metal_shutdown();
    puts("registered IQ2 backend dispatch failure -> CPU fallback drains before free: ok");
    return 0;
}
