/* hy4_pool.h - the CPU experts' worker pool of a decode step.
 *
 * A layer's missed experts are a few megabytes read against one activation, and a decode step runs one such batch a
 * layer, microseconds apart: OpenMP's team, asleep between them, cost more to wake than the work (0.55 to 0.77 ms a
 * layer whatever the experts, measured on an i5-13500, 23 to 31 ms a token on 41 layers). So, as the CUDA engines of
 * GGUF files keep their CPU experts:
 *   - one worker a physical core (never two on one core: the bandwidth is the cores', not the threads'), pinned to it
 *     where the system allows (Linux, Windows; macOS places threads itself), the first core left to the thread that
 *     runs the step; on a CPU with two kinds of core, the performance cores and half of the efficiency cores;
 *   - that thread takes tasks too (hy4p_run claims as the workers do, then waits for the last);
 *   - a worker that finished spins (a pause a turn) for 20 ms before it sleeps: batches microseconds apart never pay
 *     the system's wake-up;
 *   - a batch's claims carry its epoch in the same 64-bit word as its next index, so a late worker's claim on a
 *     batch gone fails instead of taking work from the next one.
 * COLI_HY4_CPU_POOL=0 keeps OpenMP; COLI_HY4_CPU_POOL=N sets the workers (the step's thread not counted);
 * COLI_HY4_CPU_POOL_SPIN_US the spin before a worker sleeps (20000). */
#ifndef HY4_POOL_H
#define HY4_POOL_H

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#include <unistd.h>
#else
#include <sched.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <immintrin.h>
#define HY4P_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define HY4P_PAUSE() __asm__ __volatile__("yield")
#else
#define HY4P_PAUSE() ((void)0)
#endif

#define HY4P_ON 1
#define HY4P_MAX 256
typedef void (*hy4p_fn)(void *ctx, int task);
typedef struct {
    int n;                                   /* workers */
    pthread_t th[HY4P_MAX];
    int cpu[HY4P_MAX], host_cpu;             /* logical processors (-1: not pinned) */
    _Alignas(64) volatile uint32_t epoch;    /* bumped by every batch (and by the stop) */
    _Alignas(64) volatile uint64_t head;     /* epoch << 32 | the next task */
    _Alignas(64) volatile int done;          /* tasks finished of the batch */
    _Alignas(64) volatile int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    hy4p_fn fn; void *ctx; int ntask;
    volatile int stop;
    double spin_s;
} Hy4Pool;

static double hy4p_now(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}
/* the calling thread on logical processor cpu (-1: left alone); *saved its placement before, for hy4p_unpin */
typedef struct { int ok;
#if defined(_WIN32)
    DWORD_PTR mask;
#elif defined(__linux__)
    cpu_set_t set;
#endif
} Hy4Place;
static int hy4p_pin(int cpu, Hy4Place *saved) {
    if (saved) saved->ok = 0;
    if (cpu < 0) return 0;
#if defined(_WIN32)
    if (cpu >= (int)(8 * sizeof(DWORD_PTR))) return 0;   /* beyond the first processor group: left to the system */
    const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    if (!prev) return 0;
    if (saved) { saved->mask = prev; saved->ok = 1; }
    return 1;
#elif defined(__linux__)
    cpu_set_t s;
    if (saved && pthread_getaffinity_np(pthread_self(), sizeof saved->set, &saved->set) != 0) return 0;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s) != 0) return 0;
    if (saved) saved->ok = 1;
    return 1;
#else
    (void)saved;
    return 0;
#endif
}
static void hy4p_unpin(const Hy4Place *saved) {
    if (!saved || !saved->ok) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), saved->mask);
#elif defined(__linux__)
    pthread_setaffinity_np(pthread_self(), sizeof saved->set, &saved->set);
#endif
}

/* claim the next task of batch `ep`, -1 when it is exhausted or is not the current one */
static int hy4p_claim(Hy4Pool *p, uint32_t ep) {
    uint64_t h = __atomic_load_n(&p->head, __ATOMIC_ACQUIRE);
    for (;;) {
        if ((uint32_t)(h >> 32) != ep || (int)(uint32_t)h >= p->ntask) return -1;
        if (__atomic_compare_exchange_n(&p->head, &h, h + 1, 1, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return (int)(uint32_t)h;
    }
}
static void hy4p_drain(Hy4Pool *p, uint32_t ep) {
    int t;
    while ((t = hy4p_claim(p, ep)) >= 0) {
        p->fn(p->ctx, t);
        __atomic_fetch_add(&p->done, 1, __ATOMIC_RELEASE);
    }
}
typedef struct { Hy4Pool *p; int id; } Hy4WorkerArg;
static void *hy4p_worker(void *arg) {
    Hy4Pool *p = ((Hy4WorkerArg *)arg)->p;
    const int id = ((Hy4WorkerArg *)arg)->id;
    free(arg);
    (void)hy4p_pin(p->cpu[id], NULL);
    uint32_t seen = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
    for (;;) {
        double t0 = hy4p_now();
        uint32_t ep;
        for (unsigned spin = 1;; spin++) {
            ep = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
            if (ep != seen) break;
            HY4P_PAUSE();
            if ((spin & 1023u) == 0 && hy4p_now() - t0 > p->spin_s) {   /* asleep until the next batch */
                pthread_mutex_lock(&p->mu);
                __atomic_fetch_add(&p->sleepers, 1, __ATOMIC_SEQ_CST);
                while (__atomic_load_n(&p->epoch, __ATOMIC_SEQ_CST) == seen) pthread_cond_wait(&p->cv, &p->mu);
                __atomic_fetch_sub(&p->sleepers, 1, __ATOMIC_SEQ_CST);
                pthread_mutex_unlock(&p->mu);
                t0 = hy4p_now();
            }
        }
        seen = ep;
        if (p->stop) return NULL;
        hy4p_drain(p, ep);
    }
}

/* The logical processors to use, one a physical core, the performance cores first; -1 entries where the system
 * places threads itself. The count: every core of one kind, or the performance cores and half of the efficiency
 * ones. Returns how many. */
static int hy4p_plan(int *out, int cap) {
    int n = 0;
#if defined(__linux__)
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return 0;
    int perf[HY4P_MAX + 1], eff[HY4P_MAX + 1], np = 0, ne = 0, keys[1024][2], nk = 0;
    char atom[512] = "";
    FILE *f = fopen("/sys/devices/cpu_atom/cpus", "r");   /* an Intel hybrid CPU's efficiency cores */
    if (f) { if (!fgets(atom, sizeof atom, f)) atom[0] = 0; fclose(f); }
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128]; int core = -1, pkg = -1;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        if ((f = fopen(path, "r"))) { if (fscanf(f, "%d", &core) != 1) core = -1; fclose(f); }
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        if ((f = fopen(path, "r"))) { if (fscanf(f, "%d", &pkg) != 1) pkg = -1; fclose(f); }
        if (core >= 0) {
            int dup = 0;
            for (int k = 0; k < nk && !dup; k++) dup = keys[k][0] == core && keys[k][1] == pkg;
            if (dup) continue;
            if (nk < 1024) { keys[nk][0] = core; keys[nk][1] = pkg; nk++; }
        }
        int is_eff = 0;
        if (atom[0]) {
            char buf[512];
            memcpy(buf, atom, sizeof buf);
            for (char *t = strtok(buf, ",\n"); t && !is_eff; t = strtok(NULL, ",\n")) {
                int a = -1, b = -1;
                if (sscanf(t, "%d-%d", &a, &b) == 2) is_eff = c >= a && c <= b;
                else if (sscanf(t, "%d", &a) == 1) is_eff = c == a;
            }
        }
        if (is_eff) { if (ne <= HY4P_MAX) eff[ne++] = c; }
        else if (np <= HY4P_MAX) perf[np++] = c;
    }
    for (int i = 0; i < np && n < cap; i++) out[n++] = perf[i];
    for (int i = 0; i < (np ? ne / 2 : ne) && n < cap; i++) out[n++] = eff[i];
#elif defined(_WIN32)
    DWORD need = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &need);
    char *buf = need ? (char *)malloc(need) : NULL;
    if (!buf) return 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &need)) { free(buf); return 0; }
    int cls_max = -1, cls_min = 256;
    for (char *p = buf; p < buf + need;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
        if (!r->Size) break;
        const int cls = (unsigned char)((const char *)&r->Processor)[1];   /* EfficiencyClass (Reserved in old headers) */
        if (cls > cls_max) cls_max = cls;
        if (cls < cls_min) cls_min = cls;
        p += r->Size;
    }
    int ne = 0, ke = 0;
    for (int pass = 0; pass < 3; pass++)   /* count the efficiency cores, then the performance ones, then half those */
        for (char *p = buf; p < buf + need;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
            if (!r->Size) break;
            p += r->Size;
            const int cls = (unsigned char)((const char *)&r->Processor)[1], is_eff = cls_max > cls_min && cls < cls_max;
            if (pass == 0) { ne += is_eff; continue; }
            if ((pass == 1) == is_eff || n >= cap) continue;
            if (pass == 2 && ke++ >= ne / 2) continue;
            int cpu = -1;
            const GROUP_AFFINITY *g = &r->Processor.GroupMask[0];
            if (g->Group == 0)
                for (int b = 0; b < (int)(8 * sizeof(KAFFINITY)) && cpu < 0; b++) if (g->Mask & ((KAFFINITY)1 << b)) cpu = b;
            out[n++] = cpu;
        }
    free(buf);
#elif defined(__APPLE__)
    int pc = 0, ec = 0;
    size_t sz = sizeof pc;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pc, &sz, NULL, 0) != 0) pc = 0;
    sz = sizeof ec;
    if (sysctlbyname("hw.perflevel1.physicalcpu", &ec, &sz, NULL, 0) != 0) ec = 0;
    if (pc <= 0) { sz = sizeof pc; if (sysctlbyname("hw.physicalcpu", &pc, &sz, NULL, 0) != 0) pc = 0; ec = 0; }
    for (int i = 0; i < pc + ec / 2 && n < cap; i++) out[n++] = -1;
#else
    const long c = sysconf(_SC_NPROCESSORS_ONLN);
    for (long i = 0; i < c && n < cap; i++) out[n++] = -1;
#endif
    return n;
}

/* NULL when off (COLI_HY4_CPU_POOL=0, one core, or no thread would start) */
static Hy4Pool *hy4p_new(void) {
    const char *e = getenv("COLI_HY4_CPU_POOL");
    if (e && *e == '0' && !e[1]) return NULL;
    int cores[HY4P_MAX + 1];
    const int nc = hy4p_plan(cores, HY4P_MAX + 1);
    if (nc < 2) return NULL;
    Hy4Pool *p = (Hy4Pool *)calloc(1, sizeof *p);
    if (!p) return NULL;
    int want = nc - 1;
    if (e && atoi(e) > 0 && atoi(e) < HY4P_MAX) want = atoi(e);
    p->host_cpu = cores[0];
    for (int i = 0; i < want; i++) p->cpu[i] = i + 1 < nc ? cores[i + 1] : -1;
    const char *sp = getenv("COLI_HY4_CPU_POOL_SPIN_US");
    p->spin_s = (sp && atof(sp) > 0 ? atof(sp) : 20000.0) * 1e-6;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    for (int i = 0; i < want; i++) {
        Hy4WorkerArg *a = (Hy4WorkerArg *)malloc(sizeof *a);
        if (!a) break;
        a->p = p; a->id = i;
        if (pthread_create(&p->th[i], NULL, hy4p_worker, a) != 0) { free(a); break; }
        p->n++;
    }
    if (!p->n) { pthread_mutex_destroy(&p->mu); pthread_cond_destroy(&p->cv); free(p); return NULL; }
    return p;
}
/* every task of fn on the workers and the calling thread, back when all are done */
static void hy4p_run(Hy4Pool *p, hy4p_fn fn, void *ctx, int ntask) {
    if (ntask <= 0) return;
    p->fn = fn; p->ctx = ctx; p->ntask = ntask;
    __atomic_store_n(&p->done, 0, __ATOMIC_RELAXED);
    const uint32_t ep = p->epoch + 1;
    __atomic_store_n(&p->head, (uint64_t)ep << 32, __ATOMIC_RELEASE);
    __atomic_store_n(&p->epoch, ep, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&p->sleepers, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    hy4p_drain(p, ep);
    while (__atomic_load_n(&p->done, __ATOMIC_ACQUIRE) < ntask) HY4P_PAUSE();
}
static void hy4p_free(Hy4Pool *p) {
    if (!p) return;
    p->stop = 1;
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->epoch, p->epoch + 1, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n; i++) pthread_join(p->th[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
    free(p);
}
#endif
