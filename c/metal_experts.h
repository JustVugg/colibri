/* Include after the engine's Slot and LCache definitions. Schedule one
 * routed row's host work while the GPU runs its batch.
 * The caller reserves distinct slots before starting and owns them through
 * promotion. Only reads run concurrently. Computation uses the caller's
 * scratch, writes one result per rank and never changes the summation order. */
#ifndef COLI_METAL_EXPERTS_H
#define COLI_METAL_EXPERTS_H
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>

/* Each engine builds this header once and reports cumulative counts. */
static struct {
    unsigned long long loans, returns, loan_hits, parallel_steps, parallel_loads;
} metal_stats;

static void metal_expert_report(void) {
    if (metal_stats.loans) fprintf(stderr, "[Metal] adaptive: %llu borrowed, %llu returned, %llu hits\n",
                                   metal_stats.loans, metal_stats.returns, metal_stats.loan_hits);
    if (metal_stats.parallel_steps) fprintf(stderr, "[Metal] progressive: %llu decode layers, %llu reads\n",
                                            metal_stats.parallel_steps, metal_stats.parallel_loads);
}

static int metal_expert_option(const char *s, int default_on) {
    return s && *s ? atoi(s) > 0 : default_on;
}
static int metal_adaptive(void) {
    static int enabled = -1;
    if (enabled < 0) enabled = metal_expert_option(getenv("COLI_METAL_ADAPTIVE"), 1);
    return enabled;
}
static int metal_progressive(int default_on) {
    static int enabled = -1;
    if (enabled < 0) enabled = metal_expert_option(getenv("COLI_METAL_PROGRESSIVE"), default_on);
    return enabled;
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

static inline void metal_expert_rank(MetalExperts *w, int rank, int cached) {
    if (cached) w->hit[w->nh++] = rank;
    else w->miss[w->nm++] = rank;
}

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
    metal_stats.parallel_steps++;
    metal_stats.parallel_loads += w->nm;
}

/* Tail slots borrow Metal storage. The engine owns the layout and eviction
 * policy. Distribute slot j to layer j % layers, capped by its population.
 * Reserve metadata first. A failed loan must not inflate cache capacity. */
static int metal_cache_reserve(LCache *c, int available, int layers, int layer, int experts) {
    if (!c->slots || c->borrowed || available <= layer || c->cap >= experts) return 0;
    int extra = 1 + (available - layer - 1) / layers;
    if (extra > experts - c->cap) extra = experts - c->cap;
    Slot *slots = realloc(c->slots, (size_t)(c->cap + extra) * sizeof(Slot));
    if (!slots) return 0;
    c->slots = slots;
    return extra;
}

static Slot *metal_cache_append(LCache *c) {
    Slot *s = &c->slots[c->cap++];
    *s = (Slot){.eid = -1};
    c->borrowed++;
    metal_stats.loans++;
    return s;
}

static inline void metal_cache_hit(const LCache *c, int index) {
    if (index >= c->cap - c->borrowed) metal_stats.loan_hits++;
}

/* Flat index caches. OLMoE also removes LRU links via cache_hide. */
static void metal_cache_return(LCache *c, int *index) {
    c->cap -= c->borrowed;
    while (c->n > c->cap) {
        int id = c->slots[--c->n].eid;
        if (id >= 0) index[id] = -1;
    }
    metal_stats.returns += c->borrowed;
    c->borrowed = 0;
}
#endif
