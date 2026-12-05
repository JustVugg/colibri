/* spin_pool.h, with no model: sp_init sizes the team from its caller even when another thread
 * dispatches first; the team covers [0, n) once in schedule(static)'s slices; an idle
 * worker's spin window is a time (COLI_SPIN_POOL_US), and sp_quiet() (the CUDA chain's) puts
 * the workers to sleep as soon as a job ends; COLI_SPIN_POOL's off words turn the team off,
 * and unset it is on on Windows only. */
#include <stdio.h>
#include "../compat.h"   /* setenv/unsetenv: MinGW has neither */
#include "../spin_pool.h"

static int fails;
static void ck(int ok, const char *what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; }
static void nap_ms(int ms) { struct timespec t = { ms / 1000, (long)(ms % 1000) * 1000000L }; nanosleep(&t, NULL); }

static atomic_int hits[1000];
static void mark(void *ctx, int lo, int hi) { (void)ctx; for (int i = lo; i < hi; i++) atomic_fetch_add(&hits[i], 1); }
static int covered_once(int n) { for (int i = 0; i < n; i++) if (atomic_exchange(&hits[i], 0) != 1) return 0; return 1; }
static void *first_job(void *p) { (void)p; sp_for(1000, mark, NULL); return NULL; }
/* 1: both workers asleep before `ms` pass (polled: a stalled runner only waits longer) */
static int both_sleep_within(int ms) {
    for (int i = 0; i < ms; i += 5) { if (atomic_load(&g_sp.sleepers) == 2) return 1; nap_ms(5); }
    return atomic_load(&g_sp.sleepers) == 2;
}

int main(void) {
#ifndef _OPENMP
    puts("OK test_spin_pool (OpenMP unavailable: the team never starts)");
    return 0;
#else
    setenv("COLI_SPIN_POOL", "1", 1);
    omp_set_num_threads(3);   /* this thread's only: a new thread has libgomp's default */
    sp_init();
    setenv("COLI_SPIN_POOL_US", "2000000", 1);   /* 2 s: margins a loaded CI runner cannot eat */
    pthread_t t; pthread_create(&t, NULL, first_job, NULL); pthread_join(t, NULL);
    ck(g_sp.state == 1 && g_sp.n == 3, "the first job from another thread: a team of sp_init's caller's 3");
    ck(covered_once(1000), "every index once");
    for (int n = 1; n <= 7; n++) { sp_for(n, mark, NULL); if (!covered_once(n)) { ck(0, "fewer items than threads: every index once"); break; } }
    long long t0 = sp_us();
    nap_ms(60);
    ck(atomic_load(&g_sp.sleepers) == 0, "COLI_SPIN_POOL_US=2000000: 60 ms after a job no worker sleeps yet");
    ck(both_sleep_within(10000) && sp_us() - t0 >= 1900000, "both sleep, and not before the 2 s window");
    unsetenv("COLI_SPIN_POOL_US");
    sp_quiet();
    sp_for(1000, mark, NULL);
    ck(covered_once(1000), "a sleeping team wakes for the next job, every index once");
    ck(both_sleep_within(1000), "sp_quiet(): both sleep well inside the 2 s window");
    static const char *const offs[] = {"0", "off", "false", "no"};
    for (int i = 0; i < 4; i++) { setenv("COLI_SPIN_POOL", offs[i], 1); char w[64]; snprintf(w, sizeof w, "COLI_SPIN_POOL=%s turns the team off", offs[i]); ck(!sp_wanted(), w); }
    unsetenv("COLI_SPIN_POOL");
#ifdef _WIN32
    ck(sp_wanted(), "unset: on (Windows, MinGW libgomp's semaphore team)");
#else
    ck(!sp_wanted(), "unset: off (libgomp's futex team, the engines' hot team spins)");
#endif
    setenv("COLI_SPIN_POOL", "off", 1);
    ck(sp_start() == -1, "COLI_SPIN_POOL=off: sp_start leaves the team off");
    sp_for(1000, mark, NULL);
    ck(covered_once(1000), "the team off: the OpenMP loop covers every index once");
    if (fails) { printf("test_spin_pool: %d failure(s)\n", fails); return 1; }
    printf("OK test_spin_pool\n");
    return 0;
#endif
}
