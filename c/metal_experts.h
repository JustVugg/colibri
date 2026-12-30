/* Metal chain engines: one routed row's host work while the GPU runs its batch.
 * The caller reserves distinct slots before starting and owns them through
 * promotion. Only reads run concurrently. Computation uses the caller's
 * scratch, writes one result per rank and never changes the summation order. */
#ifndef COLI_METAL_EXPERTS_H
#define COLI_METAL_EXPERTS_H
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>

typedef struct {
    unsigned long long loans, returns, loan_hits, parallel_steps, parallel_loads;
} MetalExpertStats;

static void metal_expert_report(const MetalExpertStats *s) {
    if (s->loans) fprintf(stderr, "[Metal] adaptive: %llu borrowed, %llu returned, %llu hits\n",
                          s->loans, s->returns, s->loan_hits);
    if (s->parallel_steps) fprintf(stderr, "[Metal] progressive: %llu decode layers, %llu reads\n",
                                   s->parallel_steps, s->parallel_loads);
}

enum { METAL_EXPERT_MAX = 64 };
typedef struct MetalExperts {
    void *ctx, *read_ctx;
    void (*read)(void *, int rank, int part);
    void (*compute)(void *, int rank);
    /* A GPU batch can be committed before the ordinary parallel reads.
     * In that case no per-rank CPU compute callback is needed. */
    void (*submit_hits)(void *, const int *ranks, int count);
    int hit[METAL_EXPERT_MAX], miss[METAL_EXPERT_MAX], nh, nm;
} MetalExperts;

typedef struct {
    MetalExperts *work;
    int parts, pending[METAL_EXPERT_MAX], ready[METAL_EXPERT_MAX], count;
    pthread_mutex_t lock;
    dispatch_semaphore_t available;
} MetalReads;

static void metal_expert_read(void *ctx, size_t j) {
    MetalReads *r = ctx;
    int i = (int)j / r->parts, rank = r->work->miss[i];
    r->work->read(r->work->read_ctx, rank, (int)j % r->parts);
    pthread_mutex_lock(&r->lock);
    int done = --r->pending[i] == 0;
    if (done) r->ready[r->count++] = rank;
    pthread_mutex_unlock(&r->lock);
    if (done) dispatch_semaphore_signal(r->available);
}
static void metal_expert_group(void *ctx) {
    MetalReads *r = ctx;
    dispatch_apply_f((size_t)r->work->nm * r->parts, DISPATCH_APPLY_AUTO, ctx, metal_expert_read);
}
static void metal_experts_run(MetalExperts *w, int parts) {
    MetalReads r = {.work = w, .parts = parts, .lock = PTHREAD_MUTEX_INITIALIZER};
    for (int i = 0; i < w->nm; i++) r.pending[i] = parts;
    r.available = dispatch_semaphore_create(0);
    dispatch_group_t group = dispatch_group_create();
    dispatch_group_async_f(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &r, metal_expert_group);
    for (int i = 0; i < w->nh; i++) w->compute(w->ctx, w->hit[i]);
    for (int i = 0; i < w->nm; i++) {
        dispatch_semaphore_wait(r.available, DISPATCH_TIME_FOREVER);
        pthread_mutex_lock(&r.lock);
        int rank = r.ready[i];
        pthread_mutex_unlock(&r.lock);
        w->compute(w->ctx, rank);
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);
    dispatch_release(r.available);
    pthread_mutex_destroy(&r.lock);
}

static int metal_expert_option(const char *s, int default_on) {
    return s && *s ? atoi(s) > 0 : default_on;
}

/* Give staging slot j to layer j % layers. Never promise more than the
 * remaining population of that layer. A rejected slot stays with the tier. */
static int metal_expert_extra(int available, int layers, int layer, int remaining) {
    if (available <= layer || remaining <= 0) return 0;
    int n = 1 + (available - layer - 1) / layers;
    return n < remaining ? n : remaining;
}
#endif
