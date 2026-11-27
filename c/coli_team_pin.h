/* coli_team_pin.h -- a decode's OpenMP team pinned one thread a physical core, a prompt's left to the scheduler
 * (COLI_TEAM_PIN=1; the launcher sets it where it measured a gain).
 *
 * Bound for the whole run (OMP_PLACES=cores OMP_PROC_BIND=close), GLM-5.3 Flash's decode on an i5-13500 gained 5%
 * (unbound, Linux put two threads on some P-cores and left E-cores idle), but a server's first long prompt took 7 s
 * longer: the helper threads the bound main thread starts (the tier's prefetch and uploader, the readers) inherit its
 * core, and the prompt's own CPU share ran slower bound. Here the team is pinned only while a decode runs, each
 * thread to one logical CPU (each core's first, in the OS's order, then the second ones), and given the whole mask
 * back when a prompt comes; a helper thread takes the whole mask back when it starts (coli_team_unpin_self). Where
 * the user bound the team (OMP_PROC_BIND or OMP_PLACES set) nothing moves. Linux only. The same arithmetic, the
 * threads only placed. */
#ifndef COLI_TEAM_PIN_H
#define COLI_TEAM_PIN_H
#if defined(__linux__)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#ifdef _OPENMP
#include <omp.h>
#endif
/* the kernel's affinity calls as they are (no _GNU_SOURCE needed by the files that include this) */
#define CTP_MAX 1024
typedef struct { unsigned long b[CTP_MAX / (8 * sizeof(unsigned long))]; } CtpSet;
static inline int ctp_isset(const CtpSet *s, int c) { return (int)((s->b[c / (8 * sizeof(unsigned long))] >> (c % (8 * sizeof(unsigned long)))) & 1ul); }
static inline int ctp_get(CtpSet *s) { memset(s, 0, sizeof *s); return syscall(SYS_sched_getaffinity, 0, sizeof *s, s) > 0; }
static inline void ctp_put(const CtpSet *s) { (void)syscall(SYS_sched_setaffinity, 0, sizeof *s, s); }
static CtpSet g_ctp_full __attribute__((unused));
static int g_ctp_state __attribute__((unused)) = -1, g_ctp_mode __attribute__((unused)) = -1, g_ctp_n __attribute__((unused)),
           g_ctp_cpu[CTP_MAX] __attribute__((unused));
static inline int ctp_on(void) {
    if (g_ctp_state >= 0) return g_ctp_state;
    g_ctp_state = 0;
    const char *e = getenv("COLI_TEAM_PIN");
    if (!(e && *e == '1') || getenv("OMP_PROC_BIND") || getenv("OMP_PLACES")) return 0;
    if (!ctp_get(&g_ctp_full)) return 0;
    static int second[CTP_MAX];
    int ns = 0;
    for (int c = 0; c < CTP_MAX; c++) {
        if (!ctp_isset(&g_ctp_full, c)) continue;
        char p[128];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *f = fopen(p, "r");
        int lo = c;
        if (f) { if (fscanf(f, "%d", &lo) != 1) lo = c; fclose(f); }
        if (lo == c || lo < 0 || lo >= CTP_MAX || !ctp_isset(&g_ctp_full, lo)) g_ctp_cpu[g_ctp_n++] = c; else second[ns++] = c;
    }
    for (int i = 0; i < ns; i++) g_ctp_cpu[g_ctp_n++] = second[i];
    g_ctp_state = g_ctp_n > 1;
    if (g_ctp_state) fprintf(stderr, "[team] a decode's threads pinned one a core (COLI_TEAM_PIN=1), a prompt's left free\n");
    return g_ctp_state;
}
/* decode 1: the team pinned (thread t to the t-th CPU of the list); 0: the whole mask back. Called on the
 * engine's thread outside any parallel region, before the forward's first. */
static inline void coli_team_mode(int decode) {
    if (!ctp_on() || decode == g_ctp_mode) return;
    g_ctp_mode = decode;
#ifdef _OPENMP
    #pragma omp parallel
    {
        CtpSet s;
        if (decode) {
            const int c = g_ctp_cpu[omp_get_thread_num() % g_ctp_n];
            memset(&s, 0, sizeof s);
            s.b[c / (8 * sizeof(unsigned long))] |= 1ul << (c % (8 * sizeof(unsigned long)));
        } else s = g_ctp_full;
        ctp_put(&s);
    }
#endif
}
/* a helper thread's first call: the process's whole mask (not its starter's pinned CPU) */
static inline void coli_team_unpin_self(void) {
    if (g_ctp_state > 0) ctp_put(&g_ctp_full);
}
#else
static inline void coli_team_mode(int decode) { (void)decode; }
static inline void coli_team_unpin_self(void) {}
#endif
#endif
