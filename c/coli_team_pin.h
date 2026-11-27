/* coli_team_pin.h -- a decode's OpenMP team pinned one thread a physical core, a prompt's left to the scheduler
 * (COLI_TEAM_PIN=1; the launcher sets it where it measured a gain).
 *
 * Bound for the whole run (OMP_PLACES=cores OMP_PROC_BIND=close), GLM-5.3 Flash's decode on an i5-13500 gained 5%
 * (unbound, Linux put two threads on some P-cores and left E-cores idle), but a server's first long prompt took 7 s
 * longer: the helper threads the bound main thread starts (the tier's prefetch and uploader, the readers) inherit its
 * core, and the prompt's own CPU share ran slower bound. Here the team is pinned only while a decode runs, each
 * thread to one core (its logical CPUs, the cores in the OS's order: OMP_PLACES=cores's places; t181 measured one
 * logical CPU a thread no faster than unbound, 7.91 against 7.91 tok/s), and given the whole mask back when a prompt
 * comes; a helper thread takes the whole mask back when it starts (coli_team_unpin_self). Where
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
static inline void ctp_put_tid(long tid, const CtpSet *s) { (void)syscall(SYS_sched_setaffinity, (int)tid, sizeof *s, s); }
/* the helper threads (coli_team_helper): in a decode on the main thread's core with it, in a prompt free (COLI_TEAM_PIN=2) */
#define CTP_HELPERS 32
static long g_ctp_helper[CTP_HELPERS] __attribute__((unused));
static int g_ctp_nhelper __attribute__((unused)), g_ctp_kind __attribute__((unused));
static CtpSet g_ctp_full __attribute__((unused));
static CtpSet *g_ctp_core __attribute__((unused));   /* each core's logical CPUs (its siblings), cores in the OS's order */
static int g_ctp_state __attribute__((unused)) = -1, g_ctp_mode __attribute__((unused)) = -1, g_ctp_n __attribute__((unused));
/* "0-1" or "0,1" or "4": the CPUs of a sibling list into s (within the process's mask) */
static inline void ctp_parse(const char *t, CtpSet *s) {
    memset(s, 0, sizeof *s);
    while (*t) {
        char *e;
        long a = strtol(t, &e, 10), b = a;
        if (e == t) break;
        if (*e == '-') { t = e + 1; b = strtol(t, &e, 10); if (e == t) break; }
        for (long c = a; c <= b && c < CTP_MAX; c++)
            if (c >= 0 && ctp_isset(&g_ctp_full, (int)c)) s->b[c / (8 * sizeof(unsigned long))] |= 1ul << (c % (8 * sizeof(unsigned long)));
        t = *e == ',' ? e + 1 : e;
        if (*t == '\n' || !*t) break;
    }
}
static inline int ctp_on(void) {
    if (g_ctp_state >= 0) return g_ctp_state;
    g_ctp_state = 0;
    const char *e = getenv("COLI_TEAM_PIN");
    if (!(e && (*e == '1' || *e == '2' || *e == '3')) || getenv("OMP_PROC_BIND") || getenv("OMP_PLACES")) return 0;
    g_ctp_kind = *e - '0';   /* 1: the team pinned; 2: the helpers on the main thread's core; 3: both */
    if (!ctp_get(&g_ctp_full)) return 0;
    g_ctp_core = calloc(CTP_MAX, sizeof *g_ctp_core);
    if (!g_ctp_core) return 0;
    for (int c = 0; c < CTP_MAX; c++) {   /* a core once, at its first logical CPU */
        if (!ctp_isset(&g_ctp_full, c)) continue;
        char p[128], line[256];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *f = fopen(p, "r");
        if (!f || !fgets(line, sizeof line, f)) { if (f) fclose(f); snprintf(line, sizeof line, "%d", c); } else fclose(f);
        CtpSet sib;
        ctp_parse(line, &sib);
        int first = -1;
        for (int d = 0; d < CTP_MAX && first < 0; d++) if (ctp_isset(&sib, d)) first = d;
        if (first == c || first < 0) {
            if (first < 0) { memset(&sib, 0, sizeof sib); sib.b[c / (8 * sizeof(unsigned long))] |= 1ul << (c % (8 * sizeof(unsigned long))); }
            g_ctp_core[g_ctp_n++] = sib;
        }
    }
    g_ctp_state = g_ctp_n > 1;
    if (g_ctp_state) fprintf(stderr, "[team] a decode: %s%s%s (COLI_TEAM_PIN=%d; %d cores); a prompt's threads left free\n",
                             g_ctp_kind & 1 ? "the team pinned one a core" : "", g_ctp_kind == 3 ? ", " : "",
                             g_ctp_kind & 2 ? "the helper threads on the main thread's core" : "", g_ctp_kind, g_ctp_n);
    return g_ctp_state;
}
/* decode 1: the team pinned (thread t to the t-th core's logical CPUs); 0: the whole mask back. Called on the
 * engine's thread outside any parallel region, before the forward's first. */
static inline void coli_team_mode(int decode) {
    if (!ctp_on() || decode == g_ctp_mode) return;
    g_ctp_mode = decode;
#ifdef _OPENMP
    if (g_ctp_kind & 1) {
        #pragma omp parallel
        {
            ctp_put(decode ? &g_ctp_core[omp_get_thread_num() % g_ctp_n] : &g_ctp_full);   /* thread t: the t-th core, either of its siblings */
        }
    }
#endif
    if (g_ctp_kind & 2) {   /* the helpers: the main thread's core (the first) while a decode runs, the whole mask otherwise */
        const int nh = __atomic_load_n(&g_ctp_nhelper, __ATOMIC_ACQUIRE);
        for (int i = 0; i < nh && i < CTP_HELPERS; i++) ctp_put_tid(g_ctp_helper[i], decode ? &g_ctp_core[0] : &g_ctp_full);
    }
}
/* a helper thread's first call: the process's whole mask (not its starter's pinned CPU), and its id kept so that a
 * decode puts it on the main thread's core (COLI_TEAM_PIN=2 or 3) */
static inline void coli_team_unpin_self(void) {
    if (g_ctp_state <= 0) return;
    const int i = __atomic_fetch_add(&g_ctp_nhelper, 1, __ATOMIC_ACQ_REL);
    if (i < CTP_HELPERS) g_ctp_helper[i] = syscall(SYS_gettid);
    ctp_put(g_ctp_mode == 1 && (g_ctp_kind & 2) ? &g_ctp_core[0] : &g_ctp_full);
}
/* a short-lived helper's: the whole mask, its id not kept (a thread that ends gives its id back to the system) */
static inline void coli_team_unpin_only(void) {
    if (g_ctp_state > 0) ctp_put(&g_ctp_full);
}
#else
static inline void coli_team_mode(int decode) { (void)decode; }
static inline void coli_team_unpin_self(void) {}
static inline void coli_team_unpin_only(void) {}
#endif
#endif
