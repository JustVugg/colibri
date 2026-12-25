/* expert_jobs.h -- a step's routed experts over the threads of the team: a thread takes an expert,
 * reads it if the layer's cache lacks it, computes the rows that asked for it, gives its slot back
 * and takes the next.
 *
 * A step of S rows asks for S*K (row, rank) pairs. Walked in token order through a cache with room
 * for a part of the layer, one step evicts an expert and reads it again many times: 494 tokens of
 * prompt and 32 after them, on the first 8 layers of Qwen3.6-35B with room for 64 of a layer's 256
 * experts, made 10,871 reads where 2,231 are enough. So the pairs go by expert (expert_jobs_plan):
 * first the experts the cache holds, held from the start so that no read evicts one before its
 * turn, then the others, both by rising number of rows.
 *
 * A thread waits for the others only when all the reads or the slots the step may have are taken, and
 * at the step's end. While one waits for the disk the others compute. Where a read comes from the
 * page cache, and is a core's work like the unpacking and the compute, the team shares it; and an
 * expert just unpacked is computed by the core whose cache holds it. An expert that many rows asked
 * for is shared: a job is some of its rows (expert_jobs_take), and any thread takes the next.
 *
 * A slot given back counts as used at its expert's heat, the place of the expert by rising number
 * of rows, and not at the moment it was computed. So the next read takes, of the slots no thread
 * holds, the one the fewest rows asked for: of the experts its rows asked for most, a step on T
 * threads leaves in a cache of C slots, none of them pinned, the first C - T at least.
 *
 * An engine keeps every pair's output in a row of its own and adds them in rank order when all are
 * done, so neither the order nor the thread moves a bit. No engine types and no I/O here:
 * tests/test_expert_jobs.c runs it alone. */
#ifndef COLI_EXPERT_JOBS_H
#define COLI_EXPERT_JOBS_H
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int n, resident;   /* the distinct experts, and how many of them (the first ones) the cache held */
    int *expert;       /* [n] their ids, in the order to take them */
    int *heat;         /* [n] their places by rising number of rows, from 0 */
    int *first;        /* [n + 1] expert j's pairs: pair[first[j] .. first[j + 1]) */
    int *pair;         /* [first[n]] pair numbers (row * K + rank), rising within an expert */
} ExpertJobs;

/* The engine's side of a step, called by any thread of the team. */
typedef struct {
    void *ctx;
    /* the expert's slot, read if the cache lacks it, resident until release */
    void *(*hold)(void *ctx, int expert);
    /* done with a slot: of those given back, the lowest heat is the first to go */
    void (*release)(void *ctx, void *slot, int heat);
    /* the pairs pair[at .. at + n) of the plan, all of the expert in slot, on the calling thread alone */
    void (*compute)(void *ctx, void *slot, const ExpertJobs *w, int at, int n, int thread);
    double (*now)(void);   /* a clock, in seconds */
} ExpertJobsOps;

/* Where the time of the runs added to it went, in seconds: the compute, shared out over the threads that
 * had a job to take, and what the runs took beyond it, waiting for reads (which overlap: the threads' own
 * times added up would be longer than the run). */
typedef struct { double compute, waited; } ExpertJobsTime;

typedef struct { int id, pairs, last, out; } ExpertJobsKey;

/* rising number of rows; of as many, the one a later row used comes later */
static inline int expert_jobs_heat(const ExpertJobsKey *x, const ExpertJobsKey *y) {
    if (x->pairs != y->pairs) return x->pairs < y->pairs ? -1 : 1;
    return x->last < y->last ? -1 : x->last > y->last;
}
static inline int expert_jobs_cmp(const void *a, const void *b) {
    const ExpertJobsKey *x = (const ExpertJobsKey *)a, *y = (const ExpertJobsKey *)b;
    return x->out != y->out ? x->out - y->out : expert_jobs_heat(x, y);
}

static inline void expert_jobs_free(ExpertJobs *w) {
    free(w->expert);   /* the head of the one block */
    memset(w, 0, sizeof *w);
}

/* Plan the pairs idx[0 .. pairs) (an id < 0 is no pair) over a layer of `experts` experts;
 * resident[e] != 0 where the cache holds e. 0 when memory runs out (nothing to free). */
static inline int expert_jobs_plan(ExpertJobs *w, const int *idx, int pairs, int experts, const uint8_t *resident) {
    const size_t E = (size_t)experts + 1;
    ExpertJobsKey *key = (ExpertJobsKey *)calloc(E, sizeof *key);
    int *at = (int *)malloc(E * sizeof *at);   /* where an expert's next pair goes */
    memset(w, 0, sizeof *w);
    w->expert = (int *)malloc((3 * E + (size_t)pairs) * sizeof(int));
    if (!key || !at || !w->expert) { free(key); free(at); expert_jobs_free(w); return 0; }
    w->heat = w->expert + E; w->first = w->heat + E; w->pair = w->first + E;
    for (int i = 0; i < pairs; i++) if (idx[i] >= 0) { key[idx[i]].pairs++; key[idx[i]].last = i; }
    int n = 0;
    for (int e = 0; e < experts; e++) {
        if (!key[e].pairs) continue;
        ExpertJobsKey k = key[e];
        k.id = e; k.out = !resident[e];
        w->resident += !k.out;
        key[n++] = k;
    }
    qsort(key, (size_t)n, sizeof *key, expert_jobs_cmp);
    w->n = n;
    w->first[0] = 0;
    for (int j = 0; j < n; j++) {
        w->expert[j] = key[j].id;
        w->first[j + 1] = w->first[j] + key[j].pairs;
        at[key[j].id] = w->first[j];
    }
    for (int i = 0; i < pairs; i++) if (idx[i] >= 0) w->pair[at[idx[i]]++] = i;
    for (int h = 0, a = 0, b = w->resident; h < n; h++)   /* both halves rise: merge them */
        w->heat[b == n || (a < w->resident && expert_jobs_heat(&key[a], &key[b]) < 0) ? a++ : b++] = h;
    free(key); free(at);
    return 1;
}

/* How many rows of a step to take at once: their outputs (row_bytes a row) wait for their sum in an
 * eighth of the free RAM, or `least` rows whatever it is. Each block of rows reads the experts it
 * is short of again, so more rows are fewer reads. */
static inline int expert_jobs_rows(int S, int least, double row_bytes, double free_bytes) {
    const double rows = free_bytes / 8 / row_bytes;
    if (S <= least || rows >= S) return S;
    return rows > least ? (int)rows : least;
}

static inline int expert_jobs_team(void) {   /* the threads expert_jobs_run numbers from 0 */
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* The threads there are for each expert where `slots` of the n are in RAM at a time: more than one where
 * these are half as many as the threads, or fewer. */
static inline int expert_jobs_parts(int team, int slots, int n) {
    const int at_once = slots < n ? slots : n;
    return at_once > 0 && at_once < team ? team / at_once : 1;
}

/* The pairs an expert's next job takes, of the `left` of its `pairs` that no thread has: `most` at most, fewer to
 * share them among `parts` threads. */
static inline int expert_jobs_take(int left, int pairs, int most, int parts) {
    const int share = (pairs + parts - 1) / parts, size = share < most ? share : most;
    return left < size ? left : size;
}

/* Compute the plan's experts on the team, `most` of an expert's pairs a job; no read starts while `room` slots
 * are held or `reads` reads are under way (all at least 1). Adds its time to `time`. 0 when memory runs out
 * (nothing done). */
static inline int expert_jobs_run(const ExpertJobs *w, const ExpertJobsOps *o, int room, int most, int reads, ExpertJobsTime *time) {
    typedef struct { void *slot; int taken, done; } Expert;   /* its pairs given to a thread, and computed */
    Expert *x = (Expert *)calloc((size_t)w->n + 1, sizeof *x);
    int *open = (int *)malloc(((size_t)w->n + 1) * sizeof *open);   /* experts in RAM with pairs no thread has */
    if (!x || !open) { free(x); free(open); return 0; }
    const int team = expert_jobs_team();
    /* the threads for each expert the cache held (pinned ones are not in `room`), and for each it reads */
    const int parts[2] = { expert_jobs_parts(team, room > w->resident ? room : w->resident, w->n), expert_jobs_parts(team, room, w->n) };
    const double start = o->now();
    for (int j = 0; j < w->resident; j++) x[j].slot = o->hold(o->ctx, w->expert[j]);
    int next = 0, opened = 0, held = w->resident, reading = 0;
    int shared = 0;   /* experts being read that will have pairs for other threads too */
    int jobs = 0; double busy = 0;   /* taken, and the threads' time in them */
    pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;   /* all of the above */
    pthread_cond_t turn = PTHREAD_COND_INITIALIZER;   /* a read done, or nothing left */
    #pragma omp parallel
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        pthread_mutex_lock(&mx);
        for (;;) {
            if (!opened && next < w->resident) open[opened++] = next++;
            else if (!opened && next < w->n && held < room && reading < reads) {
                const int j = next++, pairs = w->first[j + 1] - w->first[j];
                const int share = pairs > expert_jobs_take(pairs, pairs, most, parts[1]);
                held++; reading++; shared += share;
                pthread_mutex_unlock(&mx);
                void *slot = o->hold(o->ctx, w->expert[j]);
                pthread_mutex_lock(&mx);
                x[j].slot = slot; reading--; shared -= share;
                open[opened++] = j;
                if (share) pthread_cond_broadcast(&turn); else pthread_cond_signal(&turn);
            } else if (!opened) {
                if (next < w->n || shared) { pthread_cond_wait(&turn, &mx); continue; }
                pthread_cond_signal(&turn);   /* nothing left: each thread that leaves wakes the next */
                break;
            }
            const int j = open[opened - 1], at = w->first[j] + x[j].taken, left = w->first[j + 1] - at;
            const int n = expert_jobs_take(left, w->first[j + 1] - w->first[j], most, parts[j >= w->resident]);
            x[j].taken += n;
            if (n == left) opened--;
            jobs++;
            void *slot = x[j].slot;
            pthread_mutex_unlock(&mx);
            const double t = o->now();
            o->compute(o->ctx, slot, w, at, n, thread);
            const double spent = o->now() - t;
            pthread_mutex_lock(&mx);
            busy += spent;
            x[j].done += n;
            if (x[j].done == w->first[j + 1] - w->first[j]) {
                o->release(o->ctx, slot, w->heat[j]);
                held--;   /* wakes nobody: the next read is this thread's own */
            }
        }
        pthread_mutex_unlock(&mx);
    }
    pthread_cond_destroy(&turn); pthread_mutex_destroy(&mx);
    free(x); free(open);
    const int had = jobs < 1 ? 1 : jobs < team ? jobs : team;
    const double all = o->now() - start, compute = busy / had < all ? busy / had : all;
    time->compute += compute; time->waited += all - compute;
    return 1;
}

#endif /* COLI_EXPERT_JOBS_H */
