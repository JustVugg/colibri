/* omp_spin.c -- the OpenMP runtime calls gcc's code makes, with a team that spins between
 * regions, for the MinGW builds (Windows).
 *
 * MinGW's libgomp is built "mingw32 posix": its barriers and the end of every parallel region
 * wait on a semaphore without spinning (config/posix/bar.c), so OMP_WAIT_POLICY and
 * GOMP_SPINCOUNT do nothing on Windows (#2286, docs/tuning.md), and every region pays a kernel
 * wake-up of each worker: an empty region costs 52 us at 8 threads and 82 us at 16 on a Ryzen 9
 * 7940HX under Windows 11, 1.75 and 2.9 us on Linux on the same machine. A decode token of
 * Qwen3.6 opens 878 regions. DeepSeek V4's release build links LLVM's libomp through clang for
 * this (#2800); this file gives every engine gcc builds the same team, with gcc: the Makefile
 * puts it in a libgomp.a of its own (omp_spin/), which the link takes in place of MinGW's, so
 * the arithmetic and the compiler are unchanged and only where the threads wait moves.
 *
 * What it implements is what the engines call, and the forms gcc picks for the same loops
 * elsewhere (tests/test_omp_spin.c covers each entry): GOMP_parallel and the combined
 * GOMP_parallel_loop_*, GOMP_barrier, the dynamic and guided loops (each a run of chunks from one
 * counter), the runtime loops under the schedule omp_set_schedule chose (vk_tier.c's; static split
 * as libgomp splits it), the dynamic and runtime ones over unsigned long long too (a 64-bit index,
 * where MinGW's long has 32 bits: qwen38's, vk_tier.c's), single, critical and atomic, and omp_get_thread_num,
 * omp_get_num_threads, omp_get_max_threads, omp_set_num_threads, omp_set_schedule,
 * omp_get_schedule, omp_in_parallel, omp_set_max_active_levels, omp_get_max_active_levels,
 * omp_get_level, omp_get_num_procs, omp_get_wtime. A call to anything
 * else fails at the link (there is no other libgomp to take it from), never silently.
 *
 * libgomp's semantics, kept: OMP_NUM_THREADS (its first value) or the CPUs the process may run
 * on; omp_set_num_threads for the regions the calling thread starts; a nested region runs on
 * one thread unless omp_set_max_active_levels allows more levels; a thread waits by spinning
 * GOMP_SPINCOUNT times (default 300000, 30 billion under OMP_WAIT_POLICY=active, 0 under
 * passive; at most 1000 while more threads run than CPUs), then sleeps. It reads no other
 * variable: OMP_NESTED, OMP_MAX_ACTIVE_LEVELS and OMP_STACKSIZE, which no engine or launcher
 * sets, keep their defaults (one active level, the system's thread stack). Regions started at once from
 * different threads each get a team, as with libgomp, up to OS_POOLS of them; a region that finds
 * none free runs on its own thread. Portable C11 and pthreads: the tests run it on Linux, where
 * the engines keep libgomp. */
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <sys/timeb.h>
#else
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define OS_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define OS_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define OS_RELAX() ((void)0)
#endif

#define OS_MAX 256      /* threads a team holds at most */
#define OS_RING 16      /* work-sharing constructs (loops, single) a thread may run ahead of the others */
#define OS_POOLS 8      /* teams running at once */
#define OS_KBITS 20     /* a construct's number within its region, in its id's low bits */

/* the tests link against it to know they run this runtime, not the system's */
const char omp_spin_runtime[] = "omp_spin";

/* a worker's start signal (the region's number) and its own place to sleep: a region wakes
 * only the workers it takes, so one that runs on fewer threads than the team holds does not
 * wake the others at every start */
typedef struct {
    _Alignas(64) atomic_ullong go;
    atomic_int sleeping;
    pthread_mutex_t mu; pthread_cond_t cv;
} OsGo;   /* a worker's start signal: the region's number */

typedef struct {                       /* one work-sharing construct */
    _Alignas(64) atomic_long next;     /* the next iteration to hand out */
    long end, incr, step;              /* step: a chunk's iterations times incr */
    int cas;                           /* next could pass LONG_MAX (LONG_MIN): chunks taken by compare-and-swap */
    atomic_ullong next_ull;            /* the same for a loop over unsigned long long (a 64-bit */
    unsigned long long end_ull, step_ull;   /* index where long has 32 bits: MinGW) */
    int up;
    int stat;                          /* a static schedule (schedule(runtime) after omp_set_schedule): */
    unsigned long long niters, schunk; /* each thread computes its own chunks of the niters iterations */
    unsigned long long start_ull, incr_ull;   /* from its number; schunk 0: one block a thread */
    atomic_ullong claim, id;           /* the construct that claimed the slot, and the one ready in it */
    atomic_int left;                   /* threads that have not left it yet */
} OsWork;

typedef struct {
    _Alignas(64) atomic_int busy;      /* a thread runs a region on this team */
    pthread_mutex_t mu; pthread_cond_t cv;
    atomic_int sleepers;               /* threads asleep on cv */
    int nworkers;                      /* worker threads started */
    unsigned long long seq;            /* regions run (the master's) */
    void (*fn)(void *); void *data;    /* this region */
    int nthreads, icv, level, active;
    unsigned sched; int sched_chunk;   /* the master's run-sched-var, the workers' too */
    int pre;                           /* the region opens inside a shared loop (construct 0) */
    _Alignas(64) atomic_int running;   /* workers still inside the region */
    _Alignas(64) atomic_int bar_count;
    atomic_uint bar_gen;
    OsWork ws[OS_RING];
    OsGo go[OS_MAX];
} OsPool;

typedef struct {
    OsPool *team;          /* the team this thread works in, NULL in a region of one thread or none */
    int tid, n;            /* thread number and team size in the innermost region */
    int level, active;     /* regions around this thread, and the active ones (more than one thread) */
    int icv;               /* nthreads-var set by omp_set_num_threads, 0: the default */
    long ws;               /* constructs this thread entered in its region */
    OsWork *cur;           /* the loop it takes chunks from */
    int solo;              /* a region of one thread opened inside a shared loop: [solo_s, solo_e) is */
    long solo_s, solo_e;   /* its whole range, the first chunk asked for (os_t is saved around a region) */
    unsigned sched;        /* run-sched-var (omp_set_schedule): kind, 0 for libgomp's default (dynamic, */
    int sched_chunk;       /* chunks of one); a region's threads take the master's */
    unsigned long long sk; /* static chunks this thread took from the loop it is in */
} OsThread;

static _Thread_local OsThread os_t;
static OsPool os_pools[OS_POOLS];
static pthread_once_t os_once = PTHREAD_ONCE_INIT;
static int os_default = 1, os_procs_n = 1, os_max_active = 1;
static long long os_spin = 300000;
static atomic_int os_threads_busy;     /* threads in active regions, every team */
static pthread_mutex_t os_critical_mu = PTHREAD_MUTEX_INITIALIZER, os_atomic_mu = PTHREAD_MUTEX_INITIALIZER,
                       os_name_mu = PTHREAD_MUTEX_INITIALIZER;

static int os_lower(int c) { return c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c; }
static int os_is(const char *s, const char *word) {   /* s is word, any case, spaces around */
    while (*s == ' ' || *s == '\t') s++;
    while (*word && os_lower((unsigned char)*s) == *word) { s++; word++; }
    while (*s == ' ' || *s == '\t') s++;
    return !*word && !*s;
}

static int os_procs(void) {
#ifdef _WIN32
    DWORD_PTR proc = 0, sys = 0; int n = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys))
        for (; proc; proc &= proc - 1) n++;
    if (n < 1) { SYSTEM_INFO si; GetSystemInfo(&si); n = (int)si.dwNumberOfProcessors; }
    return n > 0 ? n : 1;
#elif defined(CPU_COUNT) && defined(__linux__)
    cpu_set_t set; CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0) return CPU_COUNT(&set);
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1;
#endif
}

/* "300000", "2k", "infinite": libgomp's GOMP_SPINCOUNT (k, M, G, T multiply by powers of 1000) */
static int os_parse_spin(const char *s, long long *out) {
    if (os_is(s, "infinite") || os_is(s, "infinity")) { *out = LLONG_MAX; return 1; }
    char *e; long long v = strtoll(s, &e, 10);
    if (e == s || v < 0) return 0;
    while (*e == ' ') e++;
    long long m = 1;
    switch (os_lower((unsigned char)*e)) {
        case 'k': m = 1000LL; e++; break; case 'm': m = 1000000LL; e++; break;
        case 'g': m = 1000000000LL; e++; break; case 't': m = 1000000000000LL; e++; break;
    }
    while (*e == ' ') e++;
    if (*e) return 0;
    *out = v > LLONG_MAX / m ? LLONG_MAX : v * m;
    return 1;
}

static void os_init_env(void) {
    os_procs_n = os_procs();
    os_default = os_procs_n > OS_MAX ? OS_MAX : os_procs_n;
    const char *e = getenv("OMP_NUM_THREADS");
    if (e && *e) { long v = strtol(e, NULL, 10); if (v > 0) os_default = v > OS_MAX ? OS_MAX : (int)v; }
    const char *wp = getenv("OMP_WAIT_POLICY");
    if (wp && os_is(wp, "active")) os_spin = 30000000000LL;
    else if (wp && os_is(wp, "passive")) os_spin = 0;
    long long sc;
    if ((e = getenv("GOMP_SPINCOUNT")) && *e && os_parse_spin(e, &sc)) os_spin = sc;
    for (int i = 0; i < OS_POOLS; i++) {
        pthread_mutex_init(&os_pools[i].mu, NULL);
        pthread_cond_init(&os_pools[i].cv, NULL);
    }
}
static void os_init(void) { pthread_once(&os_once, os_init_env); }

/* The spins a wait may take: libgomp's throttle, while more threads run than there are CPUs. */
static long long os_spins(void) {
    return atomic_load_explicit(&os_threads_busy, memory_order_relaxed) > os_procs_n && os_spin > 1000 ? 1000 : os_spin;
}
/* Wait until cond holds: spin, then sleep on the team's condition variable. Every store that
 * can make a cond true is sequentially consistent and followed by os_wake, and a sleeper counts
 * itself before it reads cond: either the waker sees the sleeper or the sleeper sees the store. */
#define OS_WAIT(p, cond) do {                                                      \
        long long os_n_ = os_spins();                                              \
        for (long long os_i_ = 0; !(cond); os_i_++) {                              \
            if (os_i_ < os_n_) { OS_RELAX(); continue; }                           \
            pthread_mutex_lock(&(p)->mu);                                          \
            atomic_fetch_add(&(p)->sleepers, 1);                                   \
            while (!(cond)) pthread_cond_wait(&(p)->cv, &(p)->mu);                 \
            atomic_fetch_sub(&(p)->sleepers, 1);                                   \
            pthread_mutex_unlock(&(p)->mu);                                        \
            break;                                                                 \
        }                                                                          \
    } while (0)
static void os_wake(OsPool *p) {
    if (atomic_load(&p->sleepers)) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
}

static int os_icv(void) { return os_t.icv > 0 ? os_t.icv : os_default; }

typedef struct { OsPool *p; int i; } OsArg;
static void *os_worker(void *arg) {
    OsPool *p = ((OsArg *)arg)->p; const int i = ((OsArg *)arg)->i;
    free(arg);
    OsGo *g = &p->go[i];
    unsigned long long seen = 0;
    for (;;) {
        const long long spins = os_spins();
        for (long long k = 0; atomic_load(&g->go) == seen; k++) {
            if (k < spins) { OS_RELAX(); continue; }
            pthread_mutex_lock(&g->mu);   /* asleep until a region takes this worker (os_parallel) */
            atomic_store(&g->sleeping, 1);
            while (atomic_load(&g->go) == seen) pthread_cond_wait(&g->cv, &g->mu);
            atomic_store(&g->sleeping, 0);
            pthread_mutex_unlock(&g->mu);
            break;
        }
        seen = atomic_load(&g->go);
        os_t = (OsThread){ .team = p, .tid = i + 1, .n = p->nthreads, .level = p->level,
                           .active = p->active, .icv = p->icv, .sched = p->sched, .sched_chunk = p->sched_chunk, .ws = p->pre, .cur = p->pre ? &p->ws[0] : NULL };
        p->fn(p->data);
        os_t.team = NULL; os_t.cur = NULL;
        if (atomic_fetch_sub(&p->running, 1) == 1) os_wake(p);
    }
    return NULL;
}
/* Start workers until the team has want of them; fewer if the system refuses a thread. */
static void os_grow(OsPool *p, int want) {
    while (p->nworkers < want) {
        OsArg *a = malloc(sizeof *a);
        if (!a) return;
        a->p = p; a->i = p->nworkers;
        pthread_mutex_init(&p->go[a->i].mu, NULL);
        pthread_cond_init(&p->go[a->i].cv, NULL);
        pthread_attr_t at; pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_t th;
        int rc = pthread_create(&th, &at, os_worker, a);
        pthread_attr_destroy(&at);
        if (rc) { free(a); return; }
        p->nworkers++;
    }
}
static OsPool *os_take(void) {
    for (int i = 0; i < OS_POOLS; i++) {
        int z = 0;
        if (atomic_load_explicit(&os_pools[i].busy, memory_order_relaxed) == 0 &&
            atomic_compare_exchange_strong(&os_pools[i].busy, &z, 1)) return &os_pools[i];
    }
    return NULL;
}

/* A shared loop's slot filled for n threads, chunks of chunk iterations from start */
static void os_loop_init(OsWork *w, long start, long end, long incr, long chunk, int n) {
    long step;
    if (chunk < 1) chunk = 1;
    if (__builtin_mul_overflow(chunk, incr, &step)) step = incr > 0 ? LONG_MAX : LONG_MIN;
    w->end = end; w->incr = incr; w->step = step;
    /* every thread adds one step past the end before it sees the loop done: past the type's
     * range there, take chunks one compare-and-swap at a time (libgomp's mode 0) */
    long long span, past;
    w->cas = __builtin_mul_overflow((long long)n + 1, (long long)step, &span) ||
             __builtin_add_overflow((long long)end, span, &past) || past > LONG_MAX || past < LONG_MIN;
    w->stat = 0;
    atomic_store_explicit(&w->next, start, memory_order_relaxed);
    atomic_store_explicit(&w->left, n, memory_order_relaxed);
}
static int os_empty(long start, long end, long incr) { return incr > 0 ? start >= end : start <= end; }

/* A static schedule's slot: the loop as niters iterations from start by incr, which each thread
 * cuts by its own number (os_static_next); chunk 0: one block a thread */
static void os_static_init(OsWork *w, unsigned long long niters, unsigned long long start, unsigned long long incr,
                           long chunk, int n) {
    w->stat = 1; w->niters = niters; w->schunk = chunk > 0 ? (unsigned long long)chunk : 0;
    w->start_ull = start; w->incr_ull = incr;
    atomic_store_explicit(&w->left, n, memory_order_relaxed);
}
/* iterations of a long loop: |end - start| / |incr|, rounded up, 0 when it is empty */
static unsigned long long os_niters(long start, long end, long incr) {
    if (os_empty(start, end, incr)) return 0;
    const unsigned long long span = incr > 0 ? (unsigned long long)end - (unsigned long long)start
                                             : (unsigned long long)start - (unsigned long long)end;
    const unsigned long long st = incr > 0 ? (unsigned long long)incr : 0ULL - (unsigned long long)incr;
    return span / st + (span % st != 0);
}
/* This thread's next chunk of a static loop, as iteration numbers [*i0, *i1): libgomp's split,
 * one block a thread (the first niters % n threads one iteration more) or chunks dealt in turn */
static int os_static_next(const OsWork *w, unsigned long long *i0, unsigned long long *i1) {
    const unsigned long long n = (unsigned long long)os_t.n, t = (unsigned long long)os_t.tid, N = w->niters;
    if (!w->schunk) {
        if (os_t.sk++) return 0;
        const unsigned long long q = N / n, r = N % n, s = t * q + (t < r ? t : r), e = s + q + (t < r);
        if (s >= e) return 0;
        *i0 = s; *i1 = e;
        return 1;
    }
    const unsigned long long c = t + os_t.sk++ * n, chunks = N / w->schunk + (N % w->schunk != 0);
    if (c >= chunks) return 0;
    *i0 = c * w->schunk;
    *i1 = N - *i0 > w->schunk ? *i0 + w->schunk : N;
    return 1;
}
/* run-sched-var: 1 static, 2 dynamic, 3 guided (omp_sched_t, the monotonic bit dropped); auto is
 * static with libgomp's default split (one block a thread), as libgomp runs it */
static unsigned os_sched_kind(void) {
    const unsigned k = os_t.sched ? os_t.sched & 0x7fffffffu : 2;
    return k == 4 ? 1 : k;
}
static long os_sched_chunk(void) {
    if (!os_t.sched) return 1;
    return (os_t.sched & 0x7fffffffu) == 4 ? 0 : os_t.sched_chunk;
}

typedef struct { long start, end, incr, chunk; int runtime; } OsLoop;
/* A parallel region; pre: a loop shared from its start (GOMP_parallel_loop_*), whose body
 * takes its chunks with the _next calls alone. */
static void os_parallel(void (*fn)(void *), void *data, unsigned num_threads, const OsLoop *pre) {
    os_init();
    const OsThread saved = os_t;
    int n = num_threads ? (num_threads > OS_MAX ? OS_MAX : (int)num_threads) : os_icv();
    OsPool *p = n > 1 && saved.active < __atomic_load_n(&os_max_active, __ATOMIC_RELAXED) ? os_take() : NULL;
    if (p) {
        os_grow(p, n - 1);
        if (n > p->nworkers + 1) n = p->nworkers + 1;
        if (n < 2) { atomic_store(&p->busy, 0); p = NULL; }
    }
    if (!p) {   /* a team of one: the region runs here, a loop's whole range in one chunk */
        os_t = (OsThread){ .team = NULL, .tid = 0, .n = 1, .level = saved.level + 1,
                           .active = saved.active, .icv = saved.icv, .sched = saved.sched, .sched_chunk = saved.sched_chunk };
        if (pre && !os_empty(pre->start, pre->end, pre->incr)) { os_t.solo = 1; os_t.solo_s = pre->start; os_t.solo_e = pre->end; }
        fn(data);
        os_t = saved;
        return;
    }
    p->fn = fn; p->data = data; p->nthreads = n; p->icv = os_icv();
    p->level = saved.level + 1; p->active = saved.active + 1; p->pre = pre != NULL;
    p->sched = saved.sched; p->sched_chunk = saved.sched_chunk;
    atomic_fetch_add(&os_threads_busy, n);
    atomic_store(&p->running, n - 1);
    const unsigned long long s = ++p->seq;
    if (pre) {   /* construct 0, claimed and ready before anyone starts (every slot is free between regions) */
        const unsigned long long me = s << OS_KBITS;
        OsWork *w = &p->ws[0];
        atomic_store(&w->claim, me);
        if (pre->runtime && os_sched_kind() == 1) {   /* os_t is still the master's: its schedule */
            w->end = pre->end; w->incr = pre->incr;
            os_static_init(w, os_niters(pre->start, pre->end, pre->incr), (unsigned long long)pre->start,
                           (unsigned long long)pre->incr, os_sched_chunk(), n);
        } else os_loop_init(w, pre->start, pre->end, pre->incr,
                            pre->runtime ? os_sched_chunk() : pre->chunk, n);
        atomic_store(&w->id, me);
    }
    for (int i = 0; i < n - 1; i++) {   /* the worker counts itself asleep before it reads go: one of the two sees the other */
        OsGo *g = &p->go[i];
        atomic_store(&g->go, s);
        if (atomic_load(&g->sleeping)) { pthread_mutex_lock(&g->mu); pthread_cond_signal(&g->cv); pthread_mutex_unlock(&g->mu); }
    }
    os_t = (OsThread){ .team = p, .tid = 0, .n = n, .level = p->level, .active = p->active, .icv = saved.icv, .sched = saved.sched, .sched_chunk = saved.sched_chunk,
                       .ws = p->pre, .cur = p->pre ? &p->ws[0] : NULL };
    fn(data);
    OS_WAIT(p, atomic_load(&p->running) == 0);
    os_t = saved;
    atomic_fetch_sub(&os_threads_busy, n);
    atomic_store(&p->busy, 0);
}

void GOMP_parallel(void (*fn)(void *), void *data, unsigned num_threads, unsigned flags) {
    (void)flags;   /* proc_bind: MinGW's libgomp binds nothing on Windows either */
    os_parallel(fn, data, num_threads, NULL);
}
#define OS_PARALLEL_LOOP(name)                                                                        \
    void name(void (*fn)(void *), void *data, unsigned nt, long s, long e, long i, long c, unsigned f) { \
        (void)f; const OsLoop l = { s, e, i, c, 0 }; os_parallel(fn, data, nt, &l);                       \
    }
#define OS_PARALLEL_RUNTIME(name)                                                                     \
    void name(void (*fn)(void *), void *data, unsigned nt, long s, long e, long i, unsigned f) {       \
        (void)f; const OsLoop l = { s, e, i, 1, 1 }; os_parallel(fn, data, nt, &l);                       \
    }
OS_PARALLEL_LOOP(GOMP_parallel_loop_dynamic)
OS_PARALLEL_LOOP(GOMP_parallel_loop_nonmonotonic_dynamic)
OS_PARALLEL_LOOP(GOMP_parallel_loop_guided)
OS_PARALLEL_LOOP(GOMP_parallel_loop_nonmonotonic_guided)
OS_PARALLEL_RUNTIME(GOMP_parallel_loop_runtime)
OS_PARALLEL_RUNTIME(GOMP_parallel_loop_nonmonotonic_runtime)
OS_PARALLEL_RUNTIME(GOMP_parallel_loop_maybe_nonmonotonic_runtime)

void GOMP_barrier(void) {
    OsPool *p = os_t.team;
    if (!p) return;
    const unsigned g = atomic_load(&p->bar_gen);
    if (atomic_fetch_add(&p->bar_count, 1) == os_t.n - 1) {
        atomic_store(&p->bar_count, 0);
        atomic_fetch_add(&p->bar_gen, 1);
        os_wake(p);
    } else OS_WAIT(p, atomic_load(&p->bar_gen) != g);
}

/* The calling thread's next construct in its team's ring: *first is 1 for the one thread that
 * claims it (it fills the slot, then publishes the id), 0 for the others, who return once it is
 * ready. A slot is claimed again only once every thread has left the construct it held. */
static OsWork *os_enter(unsigned long long *me, int *first) {
    OsPool *p = os_t.team;
    const long k = os_t.ws++;
    OsWork *w = &p->ws[k % OS_RING];
    *me = (p->seq << OS_KBITS) | (unsigned long long)(k & ((1L << OS_KBITS) - 1));
    for (;;) {
        if (atomic_load(&w->id) == *me) { *first = 0; return w; }
        unsigned long long c = atomic_load(&w->claim);
        if (c == *me) { OS_WAIT(p, atomic_load(&w->id) == *me); *first = 0; return w; }
        if (atomic_compare_exchange_strong(&w->claim, &c, *me)) {
            OS_WAIT(p, atomic_load(&w->left) == 0);
            *first = 1;
            return w;
        }
    }
}
static void os_publish(OsWork *w, unsigned long long me) { atomic_store(&w->id, me); os_wake(os_t.team); }
static void os_leave(OsWork *w) { if (atomic_fetch_sub(&w->left, 1) == 1) os_wake(os_t.team); }

static int os_done(const OsWork *w, long s) { return w->incr > 0 ? s >= w->end : s <= w->end; }
/* the end of the chunk that starts at s (not past the loop's end) */
static long os_chunk_end(const OsWork *w, long s) {
    long long left;   /* > 0 counting up, < 0 counting down */
    if (__builtin_sub_overflow((long long)w->end, (long long)s, &left)) return s + w->step;   /* more than a chunk left */
    return (w->incr > 0 ? left > w->step : left < w->step) ? s + w->step : w->end;
}
static bool os_loop_next(long *istart, long *iend) {
    OsWork *w = os_t.cur;
    if (!w) {   /* a team of one: the range a combined loop opened with, once */
        if (!os_t.solo) return false;
        os_t.solo = 0; *istart = os_t.solo_s; *iend = os_t.solo_e;
        return true;
    }
    if (w->stat) {   /* the last chunk ends at the loop's own bound */
        unsigned long long i0, i1;
        if (!os_static_next(w, &i0, &i1)) return false;
        *istart = (long)(w->start_ull + i0 * w->incr_ull);
        *iend = i1 >= w->niters ? w->end : (long)(w->start_ull + i1 * w->incr_ull);
        return true;
    }
    long s, e;
    if (w->cas) {
        s = atomic_load_explicit(&w->next, memory_order_relaxed);
        do {
            if (os_done(w, s)) return false;
            e = os_chunk_end(w, s);
        } while (!atomic_compare_exchange_weak_explicit(&w->next, &s, e, memory_order_relaxed, memory_order_relaxed));
    } else {
        s = atomic_fetch_add_explicit(&w->next, w->step, memory_order_relaxed);
        if (os_done(w, s)) return false;
        e = os_chunk_end(w, s);
    }
    *istart = s; *iend = e;
    return true;
}
static bool os_loop_start(long start, long end, long incr, long chunk, long *istart, long *iend) {
    if (!os_t.team) {   /* one thread: the whole range in one chunk (no state a nested region's loop could take over) */
        os_t.cur = NULL; os_t.solo = 0;
        if (os_empty(start, end, incr)) return false;
        *istart = start; *iend = end;
        return true;
    }
    unsigned long long me; int first;
    OsWork *w = os_enter(&me, &first);
    if (first) {
        os_loop_init(w, start, end, incr, chunk, os_t.n);
        os_publish(w, me);
    }
    os_t.cur = w;
    return os_loop_next(istart, iend);
}
static void os_loop_end_nowait(void) {
    OsWork *w = os_t.cur;
    os_t.cur = NULL; os_t.solo = 0;
    if (w) os_leave(w);
}

bool GOMP_loop_nonmonotonic_dynamic_start(long s, long e, long i, long c, long *a, long *b) { return os_loop_start(s, e, i, c, a, b); }
bool GOMP_loop_nonmonotonic_dynamic_next(long *a, long *b) { return os_loop_next(a, b); }
bool GOMP_loop_dynamic_start(long s, long e, long i, long c, long *a, long *b) { return os_loop_start(s, e, i, c, a, b); }
bool GOMP_loop_dynamic_next(long *a, long *b) { return os_loop_next(a, b); }
/* guided: chunks of the given size (a guided schedule's chunks are at least that) */
bool GOMP_loop_nonmonotonic_guided_start(long s, long e, long i, long c, long *a, long *b) { return os_loop_start(s, e, i, c, a, b); }
bool GOMP_loop_nonmonotonic_guided_next(long *a, long *b) { return os_loop_next(a, b); }
bool GOMP_loop_guided_start(long s, long e, long i, long c, long *a, long *b) { return os_loop_start(s, e, i, c, a, b); }
bool GOMP_loop_guided_next(long *a, long *b) { return os_loop_next(a, b); }
/* runtime: the calling thread's run-sched-var (omp_set_schedule), libgomp's default dynamic with
 * chunks of one; static as libgomp splits it, auto as dynamic, guided in chunks of its size */
static bool os_loop_runtime_start(long start, long end, long incr, long *a, long *b) {
    const unsigned kind = os_sched_kind();
    if (kind != 1 || !os_t.team) return os_loop_start(start, end, incr, os_sched_chunk(), a, b);
    unsigned long long me; int first;
    OsWork *w = os_enter(&me, &first);
    if (first) {
        w->end = end; w->incr = incr;
        os_static_init(w, os_niters(start, end, incr), (unsigned long long)start, (unsigned long long)incr,
                       os_sched_chunk(), os_t.n);
        os_publish(w, me);
    }
    os_t.cur = w; os_t.sk = 0;
    return os_loop_next(a, b);
}
bool GOMP_loop_runtime_start(long s, long e, long i, long *a, long *b) { return os_loop_runtime_start(s, e, i, a, b); }
bool GOMP_loop_runtime_next(long *a, long *b) { return os_loop_next(a, b); }
bool GOMP_loop_nonmonotonic_runtime_start(long s, long e, long i, long *a, long *b) { return os_loop_runtime_start(s, e, i, a, b); }
bool GOMP_loop_nonmonotonic_runtime_next(long *a, long *b) { return os_loop_next(a, b); }
bool GOMP_loop_maybe_nonmonotonic_runtime_start(long s, long e, long i, long *a, long *b) { return os_loop_runtime_start(s, e, i, a, b); }
bool GOMP_loop_maybe_nonmonotonic_runtime_next(long *a, long *b) { return os_loop_next(a, b); }
/* unsigned long long loops (libgomp's loop_ull.c): incr and step wrap below zero when counting
 * down; the next chunk is cut to what is left, and the loop is done when next reaches end */
static bool os_ull_next(unsigned long long *istart, unsigned long long *iend) {
    OsWork *w = os_t.cur;
    if (!w) return false;
    if (w->stat) {
        unsigned long long i0, i1;
        if (!os_static_next(w, &i0, &i1)) return false;
        *istart = w->start_ull + i0 * w->incr_ull;
        *iend = i1 >= w->niters ? w->end_ull : w->start_ull + i1 * w->incr_ull;
        return true;
    }
    unsigned long long s = atomic_load_explicit(&w->next_ull, memory_order_relaxed), e;
    do {
        if (s == w->end_ull) return false;
        unsigned long long left = w->end_ull - s, c = w->step_ull;
        if (w->up ? c > left : c < left) c = left;
        e = s + c;
    } while (!atomic_compare_exchange_weak_explicit(&w->next_ull, &s, e, memory_order_relaxed, memory_order_relaxed));
    *istart = s; *iend = e;
    return true;
}
static bool os_ull_start(bool up, unsigned long long start, unsigned long long end, unsigned long long incr,
                         unsigned long long chunk, unsigned long long *istart, unsigned long long *iend) {
    const int empty = up ? start >= end : start <= end;
    if (chunk < 1) chunk = 1;
    if (!os_t.team) {
        os_t.cur = NULL;
        if (empty) return false;
        *istart = start; *iend = end;
        return true;
    }
    unsigned long long me; int first;
    OsWork *w = os_enter(&me, &first);
    if (first) {
        w->up = up; w->end_ull = end; w->step_ull = chunk * incr; w->stat = 0;
        atomic_store_explicit(&w->next_ull, empty ? end : start, memory_order_relaxed);
        atomic_store_explicit(&w->left, os_t.n, memory_order_relaxed);
        os_publish(w, me);
    }
    os_t.cur = w;
    return os_ull_next(istart, iend);
}
bool GOMP_loop_ull_nonmonotonic_dynamic_start(bool up, unsigned long long s, unsigned long long e, unsigned long long i,
                                              unsigned long long c, unsigned long long *a, unsigned long long *b) {
    return os_ull_start(up, s, e, i, c, a, b);
}
bool GOMP_loop_ull_nonmonotonic_dynamic_next(unsigned long long *a, unsigned long long *b) { return os_ull_next(a, b); }
bool GOMP_loop_ull_dynamic_start(bool up, unsigned long long s, unsigned long long e, unsigned long long i,
                                 unsigned long long c, unsigned long long *a, unsigned long long *b) {
    return os_ull_start(up, s, e, i, c, a, b);
}
bool GOMP_loop_ull_dynamic_next(unsigned long long *a, unsigned long long *b) { return os_ull_next(a, b); }
/* schedule(runtime) over unsigned long long: vk_tier.c's host_pairs, static or dynamic as its
 * omp_set_schedule chose */
static bool os_ull_runtime_start(bool up, unsigned long long start, unsigned long long end, unsigned long long incr,
                                 unsigned long long *a, unsigned long long *b) {
    const unsigned kind = os_sched_kind();
    if (kind != 1 || !os_t.team)
        return os_ull_start(up, start, end, incr, (unsigned long long)os_sched_chunk(), a, b);
    unsigned long long me; int first;
    OsWork *w = os_enter(&me, &first);
    if (first) {
        const int empty = up ? start >= end : start <= end;
        const unsigned long long span = up ? end - start : start - end, st = up ? incr : 0ULL - incr;
        w->up = up; w->end_ull = end;
        os_static_init(w, empty ? 0 : span / st + (span % st != 0), start, incr, os_sched_chunk(), os_t.n);
        os_publish(w, me);
    }
    os_t.cur = w; os_t.sk = 0;
    return os_ull_next(a, b);
}
#define OS_ULL_RUNTIME(start_name, next_name)                                                              \
    bool start_name(bool up, unsigned long long s, unsigned long long e, unsigned long long i,               \
                    unsigned long long *a, unsigned long long *b) { return os_ull_runtime_start(up, s, e, i, a, b); } \
    bool next_name(unsigned long long *a, unsigned long long *b) { return os_ull_next(a, b); }
OS_ULL_RUNTIME(GOMP_loop_ull_runtime_start, GOMP_loop_ull_runtime_next)
OS_ULL_RUNTIME(GOMP_loop_ull_nonmonotonic_runtime_start, GOMP_loop_ull_nonmonotonic_runtime_next)
OS_ULL_RUNTIME(GOMP_loop_ull_maybe_nonmonotonic_runtime_start, GOMP_loop_ull_maybe_nonmonotonic_runtime_next)
void GOMP_loop_end_nowait(void) { os_loop_end_nowait(); }
void GOMP_loop_end(void) { os_loop_end_nowait(); GOMP_barrier(); }

bool GOMP_single_start(void) {
    if (!os_t.team) return true;
    unsigned long long me; int first;
    OsWork *w = os_enter(&me, &first);
    if (first) { atomic_store_explicit(&w->left, os_t.n, memory_order_relaxed); os_publish(w, me); }
    os_leave(w);
    return first != 0;
}

void GOMP_critical_start(void) { pthread_mutex_lock(&os_critical_mu); }
void GOMP_critical_end(void) { pthread_mutex_unlock(&os_critical_mu); }
void GOMP_atomic_start(void) { pthread_mutex_lock(&os_atomic_mu); }
void GOMP_atomic_end(void) { pthread_mutex_unlock(&os_atomic_mu); }
/* a named critical section: its own mutex, made at its first use, kept in the name's word */
static pthread_mutex_t *os_name_lock(void **pptr) {
    pthread_mutex_t *m = __atomic_load_n((pthread_mutex_t **)pptr, __ATOMIC_ACQUIRE);
    if (m) return m;
    pthread_mutex_lock(&os_name_mu);
    if (!(m = *(pthread_mutex_t **)pptr)) {
        m = malloc(sizeof *m);
        if (!m) abort();
        pthread_mutex_init(m, NULL);
        __atomic_store_n((pthread_mutex_t **)pptr, m, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&os_name_mu);
    return m;
}
void GOMP_critical_name_start(void **pptr) { pthread_mutex_lock(os_name_lock(pptr)); }
void GOMP_critical_name_end(void **pptr) { pthread_mutex_unlock(os_name_lock(pptr)); }

int omp_get_thread_num(void) { return os_t.tid; }
int omp_get_num_threads(void) { return os_t.n > 0 ? os_t.n : 1; }
int omp_get_max_threads(void) { os_init(); return os_icv(); }
void omp_set_num_threads(int n) { os_init(); os_t.icv = n > 0 ? (n > OS_MAX ? OS_MAX : n) : 1; }   /* libgomp: n < 1 means 1 */
int omp_in_parallel(void) { return os_t.active > 0; }
int omp_get_level(void) { return os_t.level; }
/* run-sched-var, the calling thread's, as libgomp keeps it: kind is omp_sched_t (omp.h is not
 * needed here, the enum is passed as an int); static takes 0 for its default split, dynamic and
 * guided at least 1, auto no chunk, an unknown kind changes nothing */
void omp_set_schedule(unsigned kind, int chunk) {
    switch (kind & 0x7fffffffu) {
        case 1: if (chunk < 1) chunk = 0; os_t.sched_chunk = chunk; break;
        case 2: case 3: if (chunk < 1) chunk = 1; os_t.sched_chunk = chunk; break;
        case 4: break;
        default: return;
    }
    os_t.sched = kind;
}
void omp_get_schedule(unsigned *kind, int *chunk) {
    *kind = os_t.sched ? os_t.sched : 2;
    *chunk = os_t.sched ? os_t.sched_chunk : 1;
}
void omp_set_max_active_levels(int n) { os_init(); if (n >= 0) __atomic_store_n(&os_max_active, n, __ATOMIC_RELAXED); }
int omp_get_max_active_levels(void) { os_init(); return __atomic_load_n(&os_max_active, __ATOMIC_RELAXED); }
int omp_get_num_procs(void) { os_init(); return os_procs_n; }
/* MinGW's libgomp reads the wall clock in milliseconds (its time.o imports _ftime64): the same
 * clock here, so what the engines time with it reads as before (omp_tune.h's team probe sees its
 * sub-millisecond regions as 0 and keeps the team, as it did); elsewhere a monotonic clock */
double omp_get_wtime(void) {
#ifdef _WIN32
    struct __timeb64 tb;
    _ftime64(&tb);
    return (double)tb.time + (double)tb.millitm * 1e-3;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* libgomp reads its environment when the program loads, before main: so here, so a setenv in main
 * (colibri.c and inkling.c set OMP_WAIT_POLICY / GOMP_SPINCOUNT for a re-exec) changes nothing */
__attribute__((constructor)) static void os_ctor(void) { os_init(); }
