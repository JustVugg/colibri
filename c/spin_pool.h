/* spin_pool.h - a persistent spinning worker team for the many small matmuls of a decode step.
 *
 * MinGW's libgomp syncs its team through posix semaphores (config/posix: no futex, so
 * GOMP_SPINCOUNT and OMP_WAIT_POLICY do nothing): measured on a Ryzen 9 9950X3D under
 * Windows 11, an empty `#pragma omp parallel for` costs 31 us at 4 threads, 42 at 8, 66 at 16,
 * 117 at 32 - and a decode step runs hundreds of them (one a matrix). This team's workers spin
 * on a generation counter between jobs (for a time window, then they sleep on a condition
 * variable), so a dispatch costs about a microsecond while the step keeps them busy.
 *
 * sp_for(n, fn, ctx): fn(ctx, lo, hi) over [0, n) in contiguous static slices, one a thread,
 * the caller taking slice 0 - schedule(static)'s split, so per-output results are the same
 * bits as the OpenMP loop they replace. Runs fn(ctx, 0, n) inline when called from inside an
 * OpenMP region or a worker, when another thread holds the team, or with one thread.
 * The team is on by default on Windows only: elsewhere libgomp wakes its team through futexes
 * and the engines' hot team (omp_tune.h) already spins between regions, and a second spinning
 * team beside it measured slower (WSL2, Ryzen 7 9700X). COLI_SPIN_POOL=1 turns it on anywhere,
 * 0|off|false|no off (every call then takes an OpenMP loop over the same slices).
 * COLI_SPIN_POOL_US sets how long an idle worker spins before it sleeps (default 300 us; a
 * time, not a pause count: PAUSE costs ~140 cycles on Skylake and ~65 on Zen).
 * sp_quiet() makes that 0 unless COLI_SPIN_POOL_US is set: the CUDA chain calls it, its own
 * threads spin already and its CPU jobs come a layer apart, so a spinning team would only burn
 * cores beside them. The team size is omp_get_max_threads() of the thread that called
 * sp_init() (the engine's main thread right after coli_omp_tune_threads: omp_set_num_threads
 * sets only the calling thread's value, a helper thread has libgomp's default), else of the
 * first caller; at most SP_MAX. */
#ifndef SPIN_POOL_H
#define SPIN_POOL_H
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <immintrin.h>
#define SP_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define SP_PAUSE() __asm__ __volatile__("yield")
#else
#define SP_PAUSE() ((void)0)
#endif

#define SP_MAX 256
typedef void (*SpFn)(void *ctx, int lo, int hi);
typedef struct {
    int n, state, want;                 /* state: 0 not started, 1 on, -1 off; want: sp_init's size */
    atomic_int spin_us;                 /* an idle worker's spin window; -1 not chosen yet */
    atomic_uint gen;
    atomic_int left, sleepers, busy;
    SpFn fn; void *ctx; int total;
    pthread_mutex_t mu; pthread_cond_t cv;
} SpPool;
static SpPool g_sp = { .spin_us = -1, .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };
static _Thread_local int sp_in_worker;

static inline long long sp_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (long long)t.tv_sec * 1000000 + t.tv_nsec / 1000; }
/* the spin window, once: COLI_SPIN_POOL_US, else `dflt` */
static void sp_window(int dflt) {
    const char *s = getenv("COLI_SPIN_POOL_US");
    int v = s && *s ? atoi(s) : dflt, exp = -1;
    atomic_compare_exchange_strong(&g_sp.spin_us, &exp, v < 0 ? 0 : v);
}
static inline void sp_quiet(void) {
    const char *s = getenv("COLI_SPIN_POOL_US");
    if (!(s && *s)) atomic_store(&g_sp.spin_us, 0);
}
static inline void sp_init(void) {
#ifdef _OPENMP
    if (!g_sp.want) g_sp.want = omp_get_max_threads();
#endif
}

static inline void sp_slice(int total, int nt, int t, int *lo, int *hi) {
    int q = total / nt, r = total % nt;   /* libgomp's schedule(static) split: the first r get one more */
    *lo = t * q + (t < r ? t : r);
    *hi = *lo + q + (t < r);
}
static void *sp_worker(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned seen = 0;
    sp_in_worker = 1;
    for (;;) {
        unsigned g; int spins = 0; long long t0 = sp_us();
        while ((g = atomic_load_explicit(&g_sp.gen, memory_order_acquire)) == seen) {
            if (++spins & 63) { SP_PAUSE(); continue; }
            if (sp_us() - t0 < atomic_load_explicit(&g_sp.spin_us, memory_order_relaxed)) { sched_yield(); continue; }
            pthread_mutex_lock(&g_sp.mu);
            atomic_fetch_add(&g_sp.sleepers, 1);   /* seq_cst: the dispatcher's gen++ / sleepers read pairs with it */
            while (atomic_load(&g_sp.gen) == seen) pthread_cond_wait(&g_sp.cv, &g_sp.mu);
            atomic_fetch_sub(&g_sp.sleepers, 1);
            pthread_mutex_unlock(&g_sp.mu);
        }
        seen = g;
        int lo, hi;
        sp_slice(g_sp.total, g_sp.n, id, &lo, &hi);
        if (lo < hi) g_sp.fn(g_sp.ctx, lo, hi);
        atomic_fetch_sub_explicit(&g_sp.left, 1, memory_order_release);
    }
    return NULL;
}
/* 1: COLI_SPIN_POOL (or the platform's default) wants the team */
static int sp_wanted(void) {
    const char *e = getenv("COLI_SPIN_POOL");
    if (e && *e) return !(!strcmp(e, "0") || !strcmp(e, "off") || !strcmp(e, "false") || !strcmp(e, "no"));   /* coli_omp_env_on's off words */
#ifdef _WIN32
    return 1;
#else
    return 0;
#endif
}
static int sp_start(void) {
    if (!sp_wanted()) return g_sp.state = -1;
    int n = 1;
#ifdef _OPENMP
    n = g_sp.want ? g_sp.want : omp_get_max_threads();
#endif
    if (n > SP_MAX) n = SP_MAX;
    if (n < 2) return g_sp.state = -1;
    sp_window(300);
    for (int i = 1; i < n; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, sp_worker, (void *)(intptr_t)i)) { if (i == 1) return g_sp.state = -1; n = i; break; }
        pthread_detach(t);
    }
    g_sp.n = n;
    return g_sp.state = 1;
}
/* 1: the team ran it; 0: the caller must run it another way */
static int sp_try(int n, SpFn fn, void *ctx) {
    if (sp_in_worker) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    int exp = 0;
    if (!atomic_compare_exchange_strong(&g_sp.busy, &exp, 1)) return 0;   /* another host thread has the team */
    if (g_sp.state == 0) sp_start();
    if (g_sp.state < 0) { atomic_store(&g_sp.busy, 0); return 0; }
    g_sp.fn = fn; g_sp.ctx = ctx; g_sp.total = n;
    atomic_store_explicit(&g_sp.left, g_sp.n - 1, memory_order_relaxed);
    atomic_fetch_add(&g_sp.gen, 1);   /* seq_cst, then the sleepers' count: one of the two sees the other */
    if (atomic_load(&g_sp.sleepers)) { pthread_mutex_lock(&g_sp.mu); pthread_cond_broadcast(&g_sp.cv); pthread_mutex_unlock(&g_sp.mu); }
    int lo, hi;
    sp_slice(n, g_sp.n, 0, &lo, &hi);
    if (lo < hi) fn(ctx, lo, hi);
    for (int k = 1; atomic_load_explicit(&g_sp.left, memory_order_acquire) > 0; k++) { if (k & 63) SP_PAUSE(); else sched_yield(); }
    atomic_store(&g_sp.busy, 0);
    return 1;
}
/* fn over [0, n): the team, else an OpenMP static loop over the same slices, else inline */
static void sp_for(int n, SpFn fn, void *ctx) {
    if (n <= 0) return;
    if (sp_try(n, fn, ctx)) return;
#ifdef _OPENMP
    if (!omp_in_parallel() && !sp_in_worker) {
        #pragma omp parallel
        { int lo, hi; sp_slice(n, omp_get_num_threads(), omp_get_thread_num(), &lo, &hi); if (lo < hi) fn(ctx, lo, hi); }
        return;
    }
#endif
    fn(ctx, 0, n);
}
/* fn over [0, n): the team, else on the caller (a loop too small for an OpenMP region) */
static inline void sp_run(int n, SpFn fn, void *ctx) {
    if (n > 0 && !sp_try(n, fn, ctx)) fn(ctx, 0, n);
}
#endif
