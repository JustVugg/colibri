/* Observe the real dense fallback and free boundary without accessing freed
 * memory. This test demonstrates absence of exclusion, not an allowed API race. */
#define COLI_QWEN_OWNER_TEST 1
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>
#include <errno.h>
#include <time.h>

#ifndef COLI_METAL
#error "This observation fixture requires a COLI_METAL build"
#endif
#ifdef NDEBUG
#error "This observation fixture requires assertions enabled"
#endif

static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int fallback_paused, free_boundary, fallback_done;
static QW weight;
static float input[512], output[2];

/* Always called with mx held. A failed rendezvous must not hang the suite. */
static void wait_for(int *flag) {
    struct timespec deadline;
    if (clock_gettime(CLOCK_REALTIME, &deadline)) abort();
    deadline.tv_sec += 5;
    while (!*flag) {
        int rc = pthread_cond_timedwait(&cv, &mx, &deadline);
        if (rc) {
            fprintf(stderr, "owner observation rendezvous failed: %d%s\n",
                    rc, rc == ETIMEDOUT ? " (timeout)" : "");
            abort();
        }
    }
}

static void on_fallback(void) {
    pthread_mutex_lock(&mx);
    fallback_paused = 1;
    pthread_cond_broadcast(&cv);
    wait_for(&free_boundary);
    pthread_mutex_unlock(&mx);
}

static void on_free(void) {
    pthread_mutex_lock(&mx);
    free_boundary = 1;
    pthread_cond_broadcast(&cv);
    /* Prevent actual free until the CPU reader finishes. */
    wait_for(&fallback_done);
    pthread_mutex_unlock(&mx);
}

static void *reader(void *unused) {
    (void)unused;
    matmul_d(output, input, &weight, 2, 256, 1);
    pthread_mutex_lock(&mx);
    fallback_done = 1;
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
    weight.gq = calloc(1, 66);
    assert(weight.gq);
    weight.gq_type = GQ_IQ2_XXS;
    weight.gs = 1.f;
    /* No registration: covers the unavailable/refused registration state. */
    assert(weight.gq_metal_len == 0);
    q36_test_before_cpu_fallback = on_fallback;
    q36_test_before_weight_free = on_free;
    int rc = pthread_create(&r, NULL, reader, NULL);
    assert(!rc);
    pthread_mutex_lock(&mx);
    wait_for(&fallback_paused);
    pthread_mutex_unlock(&mx);
    rc = pthread_create(&d, NULL, destroyer, NULL);
    assert(!rc);
    rc = pthread_join(r, NULL);
    assert(!rc);
    rc = pthread_join(d, NULL);
    assert(!rc);
    assert(free_boundary && fallback_done);
    puts("OBSERVED: unregistered QW free reaches free boundary during CPU fallback; test delayed free");
    return 0;
}
