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
static float input[512], output[2], reference[2];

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
    matmul_d(output, input, &weight, 2, 256, 1);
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
    for (int i = 0; i < 512; i++) input[i] = (i % 7 + 1) * 0.125f;
    assert(!gq_matmul(reference, input, p, GQ_IQ2_XXS, 2, 256, 1));
    assert(isfinite(reference[0]) && reference[0] != 0.f);
    weight.gq = p;
    weight.gq_type = GQ_IQ2_XXS;
    weight.gs = 1.f;
    assert(coli_metal_init());
    assert(coli_metal_register_checked(p, 16384));
    weight.gq_metal_len = 16384;
    coli_metal_test_watch_drain(p);
    q36_test_before_cpu_fallback = on_fallback;
    q36_test_before_weight_free = on_free;
    rc = pthread_create(&r, NULL, reader, NULL);
    assert(!rc);
    pthread_mutex_lock(&mx);
    wait_for(&paused);
    pthread_mutex_unlock(&mx);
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
    coli_metal_shutdown();
    puts("registered QW CPU fallback drains before free: ok");
    return 0;
}
