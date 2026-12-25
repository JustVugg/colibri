/* expert_jobs.h on a made-up layer cache: a plan names every (row, rank) pair once, the resident
 * experts first and the others after them, both by rising number of rows; on teams of one thread to
 * many, a step computes every pair on its own expert, each job on a thread of its own, reads each
 * missing expert once, never holds more slots than its room nor reads more at a time than it was
 * told, shares an expert that many rows asked for, or any where its slots are few, and leaves in the
 * cache the experts it used most, but for one a thread at most. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../expert_jobs.h"

static int failures, checks;
#define CHECK(c, ...) do { __atomic_add_fetch(&checks, 1, __ATOMIC_RELAXED); \
    if (!(c) && __atomic_fetch_add(&failures, 1, __ATOMIC_RELAXED) < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static unsigned g_seed = 7;
static unsigned rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }
static void pause_us(int us) { nanosleep(&(struct timespec){ .tv_nsec = us * 1000L }, NULL); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static void by_hand(void) {
    /* 4 rows, 2 ranks: expert 3 three times, 1 twice, 5 and 0 once, one hole */
    const int idx[8] = { 3, 1,  5, 3,  -1, 1,  3, 0 };
    uint8_t res[6] = { 0 };
    res[1] = res[4] = 1;                                   /* 4 is resident and not asked for */
    ExpertJobs w;
    CHECK(expert_jobs_plan(&w, idx, 8, 6, res), "plan failed");
    CHECK(w.n == 4 && w.resident == 1, "n %d resident %d, expected 4 and 1", w.n, w.resident);
    const int order[4] = { 1, 5, 0, 3 }, heat[4] = { 2, 0, 1, 3 }, first[5] = { 0, 2, 3, 4, 7 }, pair[7] = { 1, 5, 2, 7, 0, 3, 6 };
    CHECK(!memcmp(w.expert, order, sizeof order), "order %d %d %d %d", w.expert[0], w.expert[1], w.expert[2], w.expert[3]);
    CHECK(!memcmp(w.heat, heat, sizeof heat), "heat %d %d %d %d", w.heat[0], w.heat[1], w.heat[2], w.heat[3]);
    CHECK(!memcmp(w.first, first, sizeof first), "offsets differ");
    CHECK(!memcmp(w.pair, pair, sizeof pair), "pairs differ");
    expert_jobs_free(&w);
    const int none[2] = { -1, -1 };
    CHECK(expert_jobs_plan(&w, none, 2, 6, res) && w.n == 0 && w.first[0] == 0, "a step without pairs");
    expert_jobs_free(&w);
    CHECK(expert_jobs_rows(100, 256, 1e3, 0) == 100 && expert_jobs_rows(1000, 256, 1e3, 0) == 256 &&
          expert_jobs_rows(1000, 256, 1e3, 4e6) == 500 && expert_jobs_rows(1000, 256, 1e3, 1e9) == 1000, "rows a block");
    CHECK(expert_jobs_parts(16, 8, 100) == 2 && expert_jobs_parts(16, 9, 100) == 1 && expert_jobs_parts(16, 64, 3) == 5 &&
          expert_jobs_parts(4, 4, 100) == 1 && expert_jobs_parts(4, 1, 0) == 1, "threads an expert");
    CHECK(expert_jobs_take(10, 10, 4, 1) == 4 && expert_jobs_take(2, 10, 4, 1) == 2 && expert_jobs_take(10, 10, 64, 1) == 10 &&
          expert_jobs_take(10, 10, 64, 4) == 3 && expert_jobs_take(3, 3, 64, 16) == 1 && expert_jobs_take(10, 10, 2, 4) == 2, "pairs a job");
}

/* A layer's cache as the engines keep it: least recently used out, never a slot that is held,
 * pinned or being read. */
enum { TEAM = 16 };
typedef struct { int id, busy, pinned, computing; unsigned used; } FakeSlot;
typedef struct {
    pthread_mutex_t mx;
    FakeSlot slot[64];
    int cap, n, reads, held, most_held, reading, most_reading, read_us, compute_us;
    unsigned clock, base;                         /* base: the date of the step's heat 0 */
    const int *idx; int *done, most;              /* the step in hand; the pairs a job may have */
    int at_work[TEAM], jobs[TEAM], most_on_one;   /* a thread's; the most threads that computed one expert together */
    int meet, met, came[TEAM], on;                /* a thread's first job (on expert `on` - 1, where it is set) waits, 20 s at most, until as many threads have one */
} Fake;

static FakeSlot *fake_at(Fake *f, int e) { for (int i = 0; i < f->n; i++) if (f->slot[i].id == e) return &f->slot[i]; return NULL; }
static void *fake_hold(void *ctx, int e) {
    Fake *f = ctx;
    pthread_mutex_lock(&f->mx);
    if (++f->held > f->most_held) f->most_held = f->held;
    FakeSlot *s = fake_at(f, e);
    if (!s) {
        f->reads++;
        if (++f->reading > f->most_reading) f->most_reading = f->reading;
        if (f->n < f->cap) s = &f->slot[f->n++];
        else for (int i = 0; i < f->n; i++) {
            FakeSlot *t = &f->slot[i];
            if (!t->busy && !t->pinned && (!s || t->used < s->used)) s = t;
        }
        if (!s) { printf("FAIL: no slot to read expert %d into: %d held of %d\n", e, f->held, f->cap); exit(1); }
        s->id = -1; s->busy = 1;
        const unsigned spin = rnd();
        pthread_mutex_unlock(&f->mx);
        /* the read: the threads end theirs in any order, one in 16 long enough for others to start beside it */
        if (f->read_us) pause_us(f->read_us);
        else if (spin & 15) for (volatile unsigned i = 0; i < (spin >> 4 & 1023); i++) {}
        else pause_us(50);
        pthread_mutex_lock(&f->mx);
        s->id = e; s->busy = 0;
        f->reading--;
    }
    s->busy++; s->used = ++f->clock;
    pthread_mutex_unlock(&f->mx);
    return s;
}
static void fake_release(void *ctx, void *slot, int heat) {
    Fake *f = ctx; FakeSlot *s = slot;
    pthread_mutex_lock(&f->mx);
    CHECK(!s->computing, "expert %d given back while %d threads compute it", s->id, s->computing);
    s->used = f->base + (unsigned)heat;
    s->busy--; f->held--;
    pthread_mutex_unlock(&f->mx);
}
static void fake_compute(void *ctx, void *slot, const ExpertJobs *w, int at, int n, int thread) {
    Fake *f = ctx; FakeSlot *s = slot;
    CHECK(n >= 1 && n <= f->most, "%d pairs in a job, asked for %d at most", n, f->most);
    CHECK(thread >= 0 && thread < expert_jobs_team() && thread < TEAM, "thread %d of a team of %d", thread, expert_jobs_team());
    CHECK(!__atomic_exchange_n(&f->at_work[thread], 1, __ATOMIC_ACQ_REL), "two jobs at a time are thread %d's", thread);
    pthread_mutex_lock(&f->mx);
    const int e = s->id, together = ++s->computing;
    if (together > f->most_on_one) f->most_on_one = together;
    CHECK(s->busy > 0, "expert %d computed from a slot nobody holds", e);
    pthread_mutex_unlock(&f->mx);
    if (f->meet && !f->came[thread] && (!f->on || e == f->on - 1)) {
        f->came[thread] = 1;
        __atomic_add_fetch(&f->met, 1, __ATOMIC_ACQ_REL);
        for (int ms = 0; ms < 20000 && __atomic_load_n(&f->met, __ATOMIC_ACQUIRE) < f->meet && !__atomic_load_n(&failures, __ATOMIC_RELAXED); ms++) pause_us(1000);
    }
    if (f->compute_us) pause_us(f->compute_us);
    for (int p = at; p < at + n; p++) {
        CHECK(f->idx[w->pair[p]] == e, "pair %d goes to expert %d, computed on %d", w->pair[p], f->idx[w->pair[p]], e);
        f->done[w->pair[p]]++;
    }
    f->jobs[thread]++;
    pthread_mutex_lock(&f->mx);
    s->computing--;
    CHECK(s->id == e, "the slot of expert %d went to %d under a job", e, s->id);
    pthread_mutex_unlock(&f->mx);
    __atomic_store_n(&f->at_work[thread], 0, __ATOMIC_RELEASE);
}

static int most_at_once;            /* the most reads that ran together, over many steps */
static const int *g_rows, *g_last;   /* a step's rows an expert, and the last pair that asked for it */
static int hotter_first(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    return g_rows[x] != g_rows[y] ? g_rows[y] - g_rows[x] : g_last[y] - g_last[x];
}

/* Three steps of S rows on one cache, `pinned` of whose slots no other expert may take. */
static void steps(int S, int K, int E, int cap, int pinned, int most, int reads) {
    const int threads = expert_jobs_team();
    int *idx = malloc(sizeof(int) * (size_t)S * K), *done = malloc(sizeof(int) * (size_t)S * K);
    int rows[256], last[256] = {0}, hot[256];
    uint8_t res[256];
    Fake f = { .cap = cap, .idx = idx, .done = done, .most = most };
    pthread_mutex_init(&f.mx, NULL);
    for (int i = 0; i < pinned; i++) f.slot[i] = (FakeSlot){ .id = E - 1 - i * 3, .pinned = 1 };
    f.n = pinned;
    for (int step = 0; step < 3; step++) {
        memset(rows, 0, sizeof rows); memset(done, 0, sizeof(int) * (size_t)S * K);
        for (int s = 0; s < S; s++) for (int k = 0; k < K; k++) {   /* a skewed routing, no expert twice a row */
            int e, again;
            do {
                e = (int)((rnd() % (unsigned)E) * (rnd() % (unsigned)E) / (unsigned)E);
                again = 0;
                for (int j = 0; j < k; j++) again |= idx[s * K + j] == e;
            } while (again);
            idx[s * K + k] = e; rows[e]++; last[e] = s * K + k;
        }
        const int room = cap - pinned;
        int distinct = 0, held = 0;
        for (int e = 0; e < E; e++) {
            res[e] = fake_at(&f, e) != NULL;
            if (rows[e]) { hot[distinct++] = e; held += res[e]; }
        }
        ExpertJobs w;
        CHECK(expert_jobs_plan(&w, idx, S * K, E, res), "plan failed");
        CHECK(w.n == distinct && w.resident == held && w.first[w.n] == S * K, "n %d resident %d pairs %d, expected %d, %d and %d", w.n, w.resident, w.first[w.n], distinct, held, S * K);
        f.reads = f.most_held = f.most_reading = 0;
        f.base = f.clock + 1; f.clock += (unsigned)E;
        const ExpertJobsOps o = { &f, fake_hold, fake_release, fake_compute, now };
        ExpertJobsTime time = { 0, 0 };
        CHECK(expert_jobs_run(&w, &o, room, most, reads, &time), "run failed");
        for (int i = 0; i < S * K; i++) CHECK(done[i] == 1, "pair %d computed %d times", i, done[i]);
        CHECK(f.reads == distinct - held, "S=%d cap=%d threads=%d: %d reads for %d experts, %d of them resident", S, cap, threads, f.reads, distinct, held);
        CHECK(f.most_held <= (held > room ? held : room), "%d slots held at once: room %d, %d resident", f.most_held, room, held);
        CHECK(f.most_reading <= reads, "%d reads at a time, asked for %d at most", f.most_reading, reads);
        if (f.most_reading > most_at_once) most_at_once = f.most_reading;
        CHECK(f.held == 0, "%d slots still held", f.held);
        g_rows = rows; g_last = last;
        qsort(hot, (size_t)distinct, sizeof *hot, hotter_first);
        for (int j = 0; j < distinct; j++) {
            const FakeSlot *s = fake_at(&f, hot[j]);
            CHECK(!s || s->used == f.base + (unsigned)(distinct - 1 - j), "expert %d is dated %u, not by its place from the step's %u", hot[j], s->used, f.base);
        }
        /* a read takes the coldest slot no other thread holds, so all but as many of the cap hottest
         * experts as there are threads are there */
        if (!pinned) for (int j = 0; j < cap - threads && j < distinct; j++)
            CHECK(fake_at(&f, hot[j]) != NULL, "S=%d cap=%d threads=%d: the step's expert %d, %d hotter ones, left the cache", S, cap, threads, hot[j], j);
        expert_jobs_free(&w);
    }
    pthread_mutex_destroy(&f.mx);
    free(idx); free(done);
}

/* Every row asks for one expert, which the cache lacks: the threads with nothing to do meanwhile
 * wait for it and compute their share, all of them at once. */
static void one_for_all(void) {
    enum { S = 400 };
    int idx[S], done[S] = { 0 };
    uint8_t res[4] = { 0 };
    for (int s = 0; s < S; s++) idx[s] = 2;
    Fake f = { .cap = 4, .idx = idx, .done = done, .most = 8, .read_us = 5000, .meet = expert_jobs_team() };
    pthread_mutex_init(&f.mx, NULL);
    ExpertJobs w;
    CHECK(expert_jobs_plan(&w, idx, S, 4, res) && w.n == 1, "plan failed");
    const ExpertJobsOps o = { &f, fake_hold, fake_release, fake_compute, now };
    ExpertJobsTime time = { 0, 0 };
    CHECK(expert_jobs_run(&w, &o, 4, 8, 4, &time), "run failed");
    int at_work = 0;
    for (int t = 0; t < TEAM; t++) at_work += f.jobs[t] > 0;
    for (int s = 0; s < S; s++) CHECK(done[s] == 1, "row %d computed %d times", s, done[s]);
    CHECK(f.reads == 1, "%d reads of one expert", f.reads);
    CHECK(at_work == expert_jobs_team() && f.most_on_one == at_work, "one expert's 50 jobs: %d threads of %d, %d at a time", at_work, expert_jobs_team(), f.most_on_one);
    expert_jobs_free(&w);
    pthread_mutex_destroy(&f.mx);
}

/* A few slots, or a few experts, of no more rows than a job may have: with one in RAM for two threads or more they
 * share it, else none is cut. The cache holds the first `had` experts, in slots beside its room where they are
 * pinned. */
static void few_at_once(int room, int had, int pinned, int missing) {
    enum { S = 192, MOST = 64 };
    int idx[S], done[S] = { 0 }, rows[TEAM + 1] = { 0 }, jobs = 0, expected = 0, early = 0;
    uint8_t res[TEAM + 1] = { 0 };
    const int n = had + missing, team = expert_jobs_team();
    const int parts_had = expert_jobs_parts(team, had > room ? had : room, n), parts_read = expert_jobs_parts(team, room, n);
    Fake f = { .cap = room + (pinned ? had : 0), .n = had, .idx = idx, .done = done, .most = MOST, .read_us = 5000 };
    for (int s = 0; s < S; s++) rows[idx[s] = s % n]++;
    for (int e = 0; e < had; e++) { res[e] = 1; f.slot[e] = (FakeSlot){ .id = e, .pinned = pinned }; }
    int cut = 0;
    for (int e = 0; e < n; e++) {
        const int parts = e < had ? parts_had : parts_read, share = (rows[e] + parts - 1) / parts, size = share < MOST ? share : MOST;
        cut = (rows[e] + size - 1) / size;
        expected += cut;
        if (e < had || e < room) early += cut;            /* in RAM, or read, while the first are still held */
    }
    if (pinned && missing) { early = cut; f.on = n; }     /* the last expert's jobs are for the threads that waited for it */
    f.meet = early < team ? early : team;
    pthread_mutex_init(&f.mx, NULL);
    ExpertJobs w;
    CHECK(expert_jobs_plan(&w, idx, S, n, res) && w.n == n && w.resident == had, "plan failed");
    const ExpertJobsOps o = { &f, fake_hold, fake_release, fake_compute, now };
    ExpertJobsTime time = { 0, 0 };
    const double start = now();
    CHECK(expert_jobs_run(&w, &o, room, MOST, 64, &time), "run failed");
    for (int t = 0; t < TEAM; t++) jobs += f.jobs[t];
    for (int s = 0; s < S; s++) CHECK(done[s] == 1, "row %d computed %d times", s, done[s]);
    CHECK(f.met >= f.meet && now() - start < 10, "room for %d, %d experts in RAM and %d to read: %d threads of %d had a job together", room, had, missing, f.met, f.meet);
    CHECK(jobs == expected, "room for %d, %d threads: %d experts in RAM and %d to read in %d jobs, not %d", room, team, had, missing, jobs, expected);
    expert_jobs_free(&w);
    pthread_mutex_destroy(&f.mx);
}

/* One read at a time, the first long enough for the whole team to be waiting at its end: while the thread
 * that made it computes, another reads the next. */
static void a_read_hands_over(void) {
    enum { S = 16 };
    int idx[S], done[S] = { 0 };
    uint8_t res[S] = { 0 };
    for (int s = 0; s < S; s++) idx[s] = s;
    Fake f = { .cap = S, .idx = idx, .done = done, .most = 8, .read_us = 5000, .compute_us = 3000 };
    pthread_mutex_init(&f.mx, NULL);
    ExpertJobs w;
    CHECK(expert_jobs_plan(&w, idx, S, S, res) && w.n == S, "plan failed");
    const ExpertJobsOps o = { &f, fake_hold, fake_release, fake_compute, now };
    ExpertJobsTime time = { 0, 0 };
    CHECK(expert_jobs_run(&w, &o, S, 8, 1, &time), "run failed");
    int at_work = 0;
    for (int t = 0; t < TEAM; t++) at_work += f.jobs[t] > 0;
    CHECK(f.reads == S && f.most_reading == 1, "%d reads, %d at a time", f.reads, f.most_reading);
    CHECK(at_work > 1 || expert_jobs_team() == 1, "one thread of %d read and computed every expert", expert_jobs_team());
    expert_jobs_free(&w);
    pthread_mutex_destroy(&f.mx);
}

/* Two rows of an expert each, on any team: a thread's read and compute, or both threads' side by side. The
 * run's time is the one plus the other, the compute not spread over threads that had nothing to do. */
static void where_the_time_goes(void) {
    enum { READ = 3000, COMPUTE = 6000 };
    const int idx[2] = { 0, 1 }, team = expert_jobs_team();
    int done[2] = { 0 };
    uint8_t res[2] = { 0 };
    Fake f = { .cap = 2, .idx = idx, .done = done, .most = 8, .read_us = READ, .compute_us = COMPUTE };
    pthread_mutex_init(&f.mx, NULL);
    ExpertJobs w;
    CHECK(expert_jobs_plan(&w, idx, 2, 2, res), "plan failed");
    const ExpertJobsOps o = { &f, fake_hold, fake_release, fake_compute, now };
    ExpertJobsTime time = { 1, 2 };                        /* a run adds to what is there */
    const double start = now();
    CHECK(expert_jobs_run(&w, &o, 2, 8, 2, &time), "run failed");
    const double all = now() - start, compute = time.compute - 1, waited = time.waited - 2;
    CHECK(compute >= .99e-6 * (team > 1 ? 1 : 2) * COMPUTE, "%.1f ms computing on %d threads", 1e3 * compute, team);
    CHECK(waited >= .99e-6 * READ, "%.1f ms waiting for reads on %d threads", 1e3 * waited, team);
    CHECK(compute + waited <= all && compute + waited >= .99e-6 * (READ + COMPUTE), "%.1f + %.1f ms of %.1f", 1e3 * compute, 1e3 * waited, 1e3 * all);
    expert_jobs_free(&w);
    pthread_mutex_destroy(&f.mx);
}

int main(void) {
    by_hand();
    static const int team[4] = { 1, 2, 4, TEAM }, reads[4] = { 1, 2, 5, 64 };
    for (int t = 0; t < 4; t++) {
#ifdef _OPENMP
        omp_set_num_threads(team[t]);
#else
        (void)team;
#endif
        if (expert_jobs_team() > TEAM) return 1;
        one_for_all();
        a_read_hands_over();
        where_the_time_goes();
        for (int room = 1; room <= 4; room++) for (int experts = 1; experts <= 3; experts++) few_at_once(room, 0, 0, experts);
        few_at_once(4, 3, 0, 1); few_at_once(TEAM, TEAM - 1, 0, 1);
        few_at_once(1, TEAM, 1, 0); few_at_once(1, TEAM, 1, 1); few_at_once(1, 2, 1, 1);
        for (int r = 0; r < 4; r++) {
            most_at_once = 0;
            for (int cap = 1; cap <= 64; cap = cap < 4 ? cap + 1 : cap * 2)
                for (int S = 1; S <= 400; S = S * 3 + 1) {
                    steps(S, 8, 64, cap, 0, 7, reads[r]);
                    steps(S, 8, 200, cap, 0, 5, reads[r]);
                    steps(S, 8, 200, cap, cap / 4, 64, reads[r]);
                }
            CHECK(reads[r] < 2 || expert_jobs_team() < 2 || most_at_once > 1, "%d reads allowed to %d threads, and no two ever ran together", reads[r], expert_jobs_team());
        }
    }
    printf("expert_jobs: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
