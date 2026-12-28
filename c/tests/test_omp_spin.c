/* tests/test_omp_spin.c -- omp_spin.c, the OpenMP runtime gcc's Windows builds link in place of
 * MinGW's libgomp, against the rules the engines rely on: every iteration of a shared loop exactly
 * once (dynamic, guided, runtime; counting up and down; long and unsigned long long; at the edge
 * of the type), nowait loops past the construct ring, barriers, single, critical, the team's
 * numbers, a nested region on one thread, if(0), omp_set_num_threads, teams started at once from
 * several threads, and workers asleep between regions. It links omp_spin.c ahead of the system's
 * runtime (omp_spin_runtime below fails the link otherwise), and runs itself a second time with
 * GOMP_SPINCOUNT=0, where every wait sleeps on the condition variable. A gcc build only: clang's
 * OpenMP calls are LLVM's (__kmpc_*), which omp_spin.c does not take. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP) && defined(__GNUC__) && !defined(__clang__)
#include <limits.h>
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
static void nap_us(int us) { Sleep((DWORD)((us + 999) / 1000)); }
#else
#include <unistd.h>
static void nap_us(int us) { usleep((useconds_t)us); }
#endif

extern const char omp_spin_runtime[];
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                                   fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

#define N 4099
static atomic_int hits[N];
static void reset(void) { for (int i = 0; i < N; i++) atomic_store(&hits[i], 0); }
static int bad(int want) { for (int i = 0; i < N; i++) if (atomic_load(&hits[i]) != want) return i; return -1; }

/* How a dynamic loop was split: who[k] ran logical iteration k. Each run of c iterations from
 * the loop's start went to one thread, and with t > 1 threads more than one thread took some (a
 * runtime that hands the whole rest to the first thread is exact, and serial). The thread that
 * runs iteration 0 holds it until a second thread has run one (10 s at most): a runtime that
 * deals chunks always lets one through, however late the others wake, while one that gave the
 * first thread everything leaves none. -1 when so, else the first iteration that breaks it. */
static atomic_int who[N], started;
static void work(int k) {   /* k: the iteration's place in the loop's own order */
    for (volatile int d = 0; d < 400; d++) {}
    atomic_store(&who[k], omp_get_thread_num());
    atomic_fetch_or(&started, 1 << omp_get_thread_num());
    if (k == 0 && omp_get_num_threads() > 1)
        for (int w = 0; w < 10000 && __builtin_popcount((unsigned)atomic_load(&started)) < 2; w++) nap_us(1000);
}
static void split_start(void) { atomic_store(&started, 0); }
static int split_bad(int c, int t) {
    int other = 0;
    for (int k = 0; k < N; k++) {
        if (atomic_load(&who[k]) != atomic_load(&who[k - k % c])) return k;
        if (atomic_load(&who[k]) != atomic_load(&who[0])) other = 1;
    }
    return t > 1 && !other ? N : -1;
}

static void loops(int t) {
    for (int chunk = 1; chunk <= 64; chunk *= 4) {
        reset();
        #pragma omp parallel for schedule(dynamic, chunk) num_threads(t)
        for (int i = 0; i < N; i++) atomic_fetch_add(&hits[i], 1);
        int b = bad(1); CHECK(b < 0, "dynamic chunk %d, %d threads: iteration %d ran %d times", chunk, t, b, b < 0 ? 0 : atomic_load(&hits[b]));
        reset();
        #pragma omp parallel for schedule(guided, chunk) num_threads(t)
        for (int i = N - 1; i >= 0; i--) atomic_fetch_add(&hits[i], 1);
        b = bad(1); CHECK(b < 0, "guided down chunk %d, %d threads: iteration %d", chunk, t, b);
        reset();
        #pragma omp parallel for schedule(dynamic, chunk) num_threads(t)
        for (int i = 1; i < N; i += 3) atomic_fetch_add(&hits[i], 1);
        for (int i = 0; i < N; i++) CHECK(atomic_load(&hits[i]) == (i % 3 == 1), "step 3, chunk %d, %d threads: iteration %d", chunk, t, i);
    }
    reset();
    #pragma omp parallel for schedule(runtime) num_threads(t)
    for (int i = 0; i < N; i++) atomic_fetch_add(&hits[i], 1);
    int b = bad(1); CHECK(b < 0, "runtime, %d threads: iteration %d", t, b);
    /* past LONG_MAX on every platform, so gcc calls the unsigned long long loops (MinGW, whose
     * long has 32 bits, calls them for any 64-bit index) */
    const unsigned long long base = ULLONG_MAX - N - 1;
    reset();
    #pragma omp parallel for schedule(dynamic, 5) num_threads(t)
    for (unsigned long long i = base; i < base + N; i++) atomic_fetch_add(&hits[i - base], 1);
    b = bad(1); CHECK(b < 0, "unsigned long long up, %d threads: iteration %d", t, b);
    reset();
    #pragma omp parallel for schedule(dynamic, 5) num_threads(t)
    for (unsigned long long i = base + N; i > base; i--) atomic_fetch_add(&hits[i - 1 - base], 1);
    b = bad(1); CHECK(b < 0, "unsigned long long down, %d threads: iteration %d", t, b);
    split_start();
    #pragma omp parallel for schedule(dynamic, 5) num_threads(t)
    for (unsigned long long i = base; i < base + N; i++) work((int)(i - base));
    b = split_bad(5, t); CHECK(b < 0, "unsigned long long up, %d threads: split wrong at %d", t, b);
    split_start();
    #pragma omp parallel for schedule(dynamic, 5) num_threads(t)
    for (unsigned long long i = base + N; i > base; i--) work((int)(base + N - i));
    b = split_bad(5, t); CHECK(b < 0, "unsigned long long down, %d threads: split wrong at %d", t, b);
    split_start();
    #pragma omp parallel for schedule(dynamic, 7) num_threads(t)
    for (int i = N - 1; i >= 0; i--) work(N - 1 - i);
    b = split_bad(7, t); CHECK(b < 0, "long down, %d threads: split wrong at %d", t, b);
    reset();
    #pragma omp parallel for schedule(dynamic, 3) num_threads(t)
    for (long long i = 0; i < N; i++) atomic_fetch_add(&hits[i], 1);
    b = bad(1); CHECK(b < 0, "long long, %d threads: iteration %d", t, b);
    /* the type's edge: the counter would pass LONG_MAX / LONG_MIN */
    atomic_long cnt = 0, sum = 0;
    #pragma omp parallel for schedule(dynamic, 7) num_threads(t)
    for (long i = LONG_MAX - 1000; i < LONG_MAX; i++) { atomic_fetch_add(&cnt, 1); atomic_fetch_add(&sum, (long)(LONG_MAX - i)); }
    CHECK(cnt == 1000 && sum == 500500, "near LONG_MAX, %d threads: %ld iterations, sum %ld", t, (long)cnt, (long)sum);
    cnt = 0; sum = 0;
    #pragma omp parallel for schedule(dynamic, 7) num_threads(t)
    for (long i = LONG_MIN + 1000; i > LONG_MIN; i--) { atomic_fetch_add(&cnt, 1); atomic_fetch_add(&sum, (long)(i - LONG_MIN)); }
    CHECK(cnt == 1000 && sum == 500500, "near LONG_MIN, %d threads: %ld iterations, sum %ld", t, (long)cnt, (long)sum);
    cnt = 0;
    #pragma omp parallel for schedule(dynamic, 3) num_threads(t)
    for (int i = 0; i < 0; i++) atomic_fetch_add(&cnt, 1);
    CHECK(cnt == 0, "empty loop ran %ld iterations", (long)cnt);
}

/* nowait loops one after the other: more of them than the ring holds, then single and barrier */
static void constructs(int t) {
    reset();
    atomic_int singles = 0, crit_bad = 0;
    int plain = 0, named = 0;
    static int phase_of[64];
    #pragma omp parallel num_threads(t)
    {
        for (int r = 0; r < 40; r++) {
            #pragma omp for schedule(dynamic, 7) nowait
            for (int i = 0; i < N; i++) atomic_fetch_add(&hits[i], 1);
        }
        for (int r = 0; r < 20; r++) {
            #pragma omp single
            atomic_fetch_add(&singles, 1);
            #pragma omp single nowait
            atomic_fetch_add(&singles, 1);
        }
        const int me = omp_get_thread_num();
        for (int ph = 1; ph <= 200; ph++) {
            phase_of[me] = ph;
            #pragma omp barrier
            for (int k = 0; k < omp_get_num_threads(); k++) if (phase_of[k] != ph) atomic_fetch_add(&crit_bad, 1);
            #pragma omp barrier
        }
        for (int r = 0; r < 500; r++) {
            #pragma omp critical
            plain++;
            #pragma omp critical(named_one)
            named++;
        }
    }
    int b = bad(40); CHECK(b < 0, "40 nowait loops, %d threads: iteration %d ran %d times", t, b, b < 0 ? 0 : atomic_load(&hits[b]));
    /* one thread late, the others through many short nowait loops: they must wait for it at the
     * ring's end before they reuse the slot of a loop it has not left */
    static atomic_int small[100][3];
    memset(small, 0, sizeof small);
    #pragma omp parallel num_threads(t)
    {
        if (omp_get_thread_num() == t - 1) nap_us(3000);
        for (int r = 0; r < 100; r++) {
            #pragma omp for schedule(dynamic, 1) nowait
            for (int i = 0; i < 3; i++) atomic_fetch_add(&small[r][i], 1);
        }
    }
    for (int r = 0; r < 100; r++) for (int i = 0; i < 3; i++)
        if (atomic_load(&small[r][i]) != 1) { CHECK(0, "late thread, %d threads: loop %d iteration %d ran %d times", t, r, i, atomic_load(&small[r][i])); r = 100; break; }
    CHECK(singles == 40, "single, %d threads: %d bodies for 40", t, (int)singles);
    CHECK(crit_bad == 0, "barrier, %d threads: %d threads seen a phase behind", t, (int)crit_bad);
    CHECK(plain == 500 * t && named == 500 * t, "critical, %d threads: %d and %d for %d", t, plain, named, 500 * t);
}

static void numbers(int t) {
    atomic_int seen = 0, wrong = 0;
    #pragma omp parallel num_threads(t)
    {
        const int me = omp_get_thread_num();
        atomic_fetch_or(&seen, 1 << me);
        if (omp_get_num_threads() != t || me < 0 || me >= t || omp_in_parallel() != (t > 1) || omp_get_level() != 1)
            atomic_fetch_add(&wrong, 1);
        /* nested: one thread inside an active region; inside a team of one (not active) it is the
         * first active level and gets its four */
        #pragma omp parallel num_threads(4)
        {
            if (omp_get_num_threads() != (t > 1 ? 1 : 4) || omp_get_thread_num() >= omp_get_num_threads() ||
                (t > 1 && omp_get_thread_num() != 0) || !omp_in_parallel() || omp_get_level() != 2)
                atomic_fetch_add(&wrong, 1);
            #pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < 3; i++) atomic_fetch_add(&hits[i], 1);
            #pragma omp barrier
        }
    }
    CHECK(seen == (int)((1u << t) - 1), "%d threads: thread numbers seen %#x", t, (unsigned)seen);
    CHECK(wrong == 0, "%d threads: %d threads saw wrong numbers", t, (int)wrong);
    CHECK(omp_get_num_threads() == 1 && omp_get_thread_num() == 0 && !omp_in_parallel() && omp_get_level() == 0,
          "outside a region: %d threads, number %d, in parallel %d", omp_get_num_threads(), omp_get_thread_num(), omp_in_parallel());
    int n_if = -1, in_if = -1;
    #pragma omp parallel if(0)
    { n_if = omp_get_num_threads(); in_if = omp_in_parallel(); }
    CHECK(n_if == 1 && in_if == 0, "if(0): %d threads, in parallel %d", n_if, in_if);
}

/* a loop in a region of one thread whose body runs another such region with a loop of its own:
 * the inner loop must not take the outer one's remaining chunks away */
static void nested_loops(void) {
    reset();
    atomic_int inner = 0;
    #pragma omp parallel for schedule(dynamic, 3) num_threads(1)
    for (int i = 0; i < 300; i++) {
        atomic_fetch_add(&hits[i], 1);
        #pragma omp parallel for schedule(dynamic, 2) if(0)
        for (int j = 0; j < 5; j++) atomic_fetch_add(&inner, 1);
    }
    int b = -1;
    for (int i = 0; i < 300; i++) if (atomic_load(&hits[i]) != 1) { b = i; break; }
    CHECK(b < 0 && inner == 1500, "loop in a loop, one thread each: outer iteration %d ran %d times, inner %d for 1500",
          b, b < 0 ? 1 : atomic_load(&hits[b]), (int)inner);
}

/* schedule(runtime) after omp_set_schedule, as vk_tier.c's host_pairs: static splits the loop as
 * libgomp does (one block a thread, the first N % t threads one iteration more; or chunks dealt
 * round-robin), dynamic in chunks of the size given; long and unsigned long long, up and down;
 * workers take the master's schedule */
static int static_owner(int k, int t, int chunk) {   /* libgomp's static split of N iterations */
    if (chunk > 0) return (k / chunk) % t;
    const int q = N / t, r = N % t;
    return k < r * (q + 1) ? k / (q + 1) : r + (k - r * (q + 1)) / q;
}
static void runtime_schedules(int t) {
    for (int c = 0; c <= 3; c += 3) {
        omp_set_schedule(omp_sched_static, c);
        omp_sched_t kind; int got;
        omp_get_schedule(&kind, &got);
        CHECK(kind == omp_sched_static && got == c, "omp_get_schedule: %d, %d for static, %d", (int)kind, got, c);
        split_start();
        #pragma omp parallel for schedule(runtime) num_threads(t)
        for (int i = N - 1; i >= 0; i--) work(N - 1 - i);
        int bad_k = -1;
        for (int k = 0; k < N; k++) if (atomic_load(&who[k]) != static_owner(k, t, c)) { bad_k = k; break; }
        CHECK(bad_k < 0, "runtime static %d, %d threads, long down: iteration %d ran on %d, not %d", c, t, bad_k,
              bad_k < 0 ? 0 : atomic_load(&who[bad_k]), bad_k < 0 ? 0 : static_owner(bad_k, t, c));
        const unsigned long long base = ULLONG_MAX - N - 1;
        split_start();
        #pragma omp parallel for schedule(runtime) num_threads(t)
        for (unsigned long long i = base; i < base + N; i++) work((int)(i - base));
        bad_k = -1;
        for (int k = 0; k < N; k++) if (atomic_load(&who[k]) != static_owner(k, t, c)) { bad_k = k; break; }
        CHECK(bad_k < 0, "runtime static %d, %d threads, unsigned long long: iteration %d ran on %d", c, t, bad_k,
              bad_k < 0 ? 0 : atomic_load(&who[bad_k]));
        split_start();
        #pragma omp parallel for schedule(runtime) num_threads(t)
        for (unsigned long long i = base + N; i > base; i--) work((int)(base + N - i));
        bad_k = -1;
        for (int k = 0; k < N; k++) if (atomic_load(&who[k]) != static_owner(k, t, c)) { bad_k = k; break; }
        CHECK(bad_k < 0, "runtime static %d, %d threads, unsigned long long down: iteration %d ran on %d", c, t, bad_k,
              bad_k < 0 ? 0 : atomic_load(&who[bad_k]));
        reset();
        #pragma omp parallel for schedule(runtime) num_threads(t)
        for (int i = 2; i < N; i += 5) atomic_fetch_add(&hits[i], 1);
        for (int i = 0; i < N; i++)
            if (atomic_load(&hits[i]) != (i >= 2 && (i - 2) % 5 == 0)) { CHECK(0, "runtime static %d, step 5, %d threads: iteration %d", c, t, i); break; }
    }
    omp_set_schedule(omp_sched_dynamic, 8);
    split_start();
    #pragma omp parallel for schedule(runtime) num_threads(t)
    for (unsigned long long i = ULLONG_MAX - N - 1; i < ULLONG_MAX - 1; i++) work((int)(i - (ULLONG_MAX - N - 1)));
    int b = split_bad(8, t); CHECK(b < 0, "runtime dynamic 8, %d threads, unsigned long long: split wrong at %d", t, b);
    omp_set_schedule(omp_sched_auto, 0);   /* libgomp runs auto as static, one block a thread */
    split_start();
    #pragma omp parallel for schedule(runtime) num_threads(t)
    for (int i = 0; i < N; i++) work(i);
    int bad_k = -1;
    for (int k = 0; k < N; k++) if (atomic_load(&who[k]) != static_owner(k, t, 0)) { bad_k = k; break; }
    CHECK(bad_k < 0, "runtime auto, %d threads: iteration %d ran on %d, not %d", t, bad_k,
          bad_k < 0 ? 0 : atomic_load(&who[bad_k]), bad_k < 0 ? 0 : static_owner(bad_k, t, 0));
    omp_set_schedule(omp_sched_dynamic, 1);
}

/* two active levels allowed: the nested region gets a team of its own; an atomic update of a type
 * no instruction updates at once goes through GOMP_atomic_start/end */
static void levels_and_atomics(void) {
    const int before = omp_get_max_active_levels();
    omp_set_max_active_levels(2);
    atomic_int wrong = 0;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp parallel num_threads(3)
        { if (omp_get_num_threads() != 3 || omp_get_level() != 2 || !omp_in_parallel()) atomic_fetch_add(&wrong, 1); }
    }
    omp_set_max_active_levels(before);
    CHECK(wrong == 0 && omp_get_max_active_levels() == before, "two active levels: %d inner threads saw wrong numbers", (int)wrong);
    long double total = 0;
    #pragma omp parallel for schedule(dynamic, 16) num_threads(8)
    for (int i = 0; i < 20000; i++) {
        #pragma omp atomic
        total += 1.0L;
    }
    CHECK(total == 20000.0L, "atomic long double: %.1Lf for 20000", total);
    CHECK(omp_get_num_procs() >= 1, "omp_get_num_procs: %d", omp_get_num_procs());
}

static void set_threads(void) {
    const int before = omp_get_max_threads();
    omp_set_num_threads(3);
    int n = 0, inner = 0;
    #pragma omp parallel
    {
        #pragma omp single
        { n = omp_get_num_threads(); inner = omp_get_max_threads(); }
    }
    CHECK(n == 3 && omp_get_max_threads() == 3 && inner == 3, "omp_set_num_threads(3): team %d, max %d, inside %d", n, omp_get_max_threads(), inner);
    omp_set_num_threads(0);   /* libgomp: under 1 means 1 */
    CHECK(omp_get_max_threads() == 1, "omp_set_num_threads(0): max %d, not 1", omp_get_max_threads());
    omp_set_num_threads(before);
#ifdef _WIN32
    /* the clock MinGW's libgomp reads, milliseconds (_ftime64): what omp_tune.h's probe times with */
    double a = omp_get_wtime(), z;
    while ((z = omp_get_wtime()) == a) {}
    CHECK(z - a > 0.0005, "omp_get_wtime moved by %.6f s: not MinGW libgomp's millisecond clock", z - a);
#endif
}

/* teams started at once from more threads than there are teams (omp_spin.c's OS_POOLS, 8): the
 * regions that find none free run on their own thread, each its own loop */
#define MASTERS 10
static atomic_int mhits[MASTERS][N];
static void *master(void *arg) {
    const int m = (int)(size_t)arg;
    for (int r = 0; r < 150; r++) {
        #pragma omp parallel for schedule(dynamic, 2) num_threads(3)
        for (int i = 0; i < N; i++) atomic_fetch_add(&mhits[m][i], 1);
        if (r % 37 == 0) nap_us(2000);
    }
    return NULL;
}
static void masters(void) {
    pthread_t th[MASTERS];
    for (int m = 0; m < MASTERS; m++) pthread_create(&th[m], NULL, master, (void *)(size_t)m);
    for (int m = 0; m < MASTERS; m++) pthread_join(th[m], NULL);
    for (int m = 0; m < MASTERS; m++) for (int i = 0; i < N; i++)
        if (atomic_load(&mhits[m][i]) != 150) { CHECK(0, "master %d: iteration %d ran %d times for 150", m, i, atomic_load(&mhits[m][i])); break; }
}

/* regions with pauses longer than the spin between them: the workers sleep and wake */
static void sleepers(int t) {
    for (int r = 0; r < 30; r++) {
        reset();
        #pragma omp parallel for schedule(dynamic, 9) num_threads(t)
        for (int i = 0; i < N; i++) atomic_fetch_add(&hits[i], 1);
        int b = bad(1); if (b >= 0) { CHECK(0, "after a pause, %d threads: iteration %d", t, b); break; }
        nap_us(r % 3 == 0 ? 15000 : 300);
    }
}

/* a lost wake-up hangs: fail instead, after 240 s (OMP_SPIN_TEST_WATCHDOG=<s> under a slow sanitizer) */
static int watchdog_secs(void) {
    const char *e = getenv("OMP_SPIN_TEST_WATCHDOG");
    return e && atoi(e) > 0 ? atoi(e) : 240;
}
static void *watchdog(void *arg) {
    (void)arg;
    const int secs = watchdog_secs();
    for (int s = 0; s < 2 * secs; s++) nap_us(500000);
    fprintf(stderr, "FAIL: still running after %d s\n", secs);
    exit(1);
    return NULL;
}

int main(int argc, char **argv) {
    (void)argc;
    const char *child = getenv("OMP_SPIN_TEST_SLEEP");
    printf("runtime: %s, GOMP_SPINCOUNT=%s\n", omp_spin_runtime, getenv("GOMP_SPINCOUNT") ? getenv("GOMP_SPINCOUNT") : "(default)");
    pthread_t wd; pthread_create(&wd, NULL, watchdog, NULL); pthread_detach(wd);
    const double t0 = omp_get_wtime();
    for (int t = 1; t <= 8; t++) { loops(t); constructs(t); numbers(t); runtime_schedules(t); }
    loops(16); constructs(16); numbers(16); runtime_schedules(16);
    loops(24); constructs(24); numbers(24); runtime_schedules(24);   /* more threads than 16 */
    nested_loops();
    levels_and_atomics();
    set_threads();
    masters();
    sleepers(4); sleepers(8);
    const double dt = omp_get_wtime() - t0;
    CHECK(dt > 0 && dt < watchdog_secs(), "omp_get_wtime: %.3f s", dt);
    /* what a region costs: printed, not judged */
    const int reps = 5000; static volatile int sink;
    double r0 = omp_get_wtime();
    for (int r = 0; r < reps; r++) {
        #pragma omp parallel num_threads(8)
        { if (omp_get_thread_num() == 0) sink++; }
    }
    printf("an empty region of 8 threads: %.2f us (%d)\n", (omp_get_wtime() - r0) * 1e6 / reps, sink);
    if (!child && !fails) {   /* again, every wait asleep */
        char cmd[4096];
        snprintf(cmd, sizeof cmd, "\"%s\"", argv[0]);
#ifdef _WIN32
        for (char *c = cmd; *c; c++) if (*c == '/') *c = '\\';   /* cmd.exe */
        _putenv("OMP_SPIN_TEST_SLEEP=1"); _putenv("GOMP_SPINCOUNT=0");
#else
        setenv("OMP_SPIN_TEST_SLEEP", "1", 1); setenv("GOMP_SPINCOUNT", "0", 1);
#endif
        int rc = system(cmd);
        CHECK(rc == 0, "the run with GOMP_SPINCOUNT=0 failed (%d)", rc);
    }
    printf("%s: %d failures\n", child ? "GOMP_SPINCOUNT=0" : "default", fails);
    return fails ? 1 : 0;
}
#else
int main(void) { printf("SKIP: omp_spin.c serves gcc's OpenMP calls; this build has none\n"); return 0; }
#endif
