/* Physical-core OpenMP sizing (#718).
 *
 * The helper is shared by the GLM, Kimi K3, and OLMoE engines.  Exercise its
 * runtime contract directly: cap an SMT host to physical cores when topology is
 * available (to a hybrid CPU's performance cores), preserve an explicit
 * OMP_NUM_THREADS override, and honor the
 * existing COLI_NO_OMP_TUNE kill switch.  Hosts without SMT still validate the
 * two override paths and correctly leave the OpenMP default unchanged. */
#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#include "../compat.h"       /* setenv/unsetenv: MinGW has neither */
#include "../omp_tune.h"

#ifdef _WIN32
static int test_windows_variable_records(void)
{
    const size_t record_size =
        offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
        offsetof(PROCESSOR_RELATIONSHIP, GroupMask) + sizeof(GROUP_AFFINITY);
    unsigned char records[2 * record_size];
    memset(records, 0, sizeof(records));

    for (int i = 0; i < 2; i++) {
        unsigned char *record = records + i * record_size;
        LOGICAL_PROCESSOR_RELATIONSHIP relationship = RelationProcessorCore;
        DWORD size = (DWORD)record_size;
        memcpy(record + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Relationship),
               &relationship, sizeof(relationship));
        memcpy(record + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size),
               &size, sizeof(size));
    }
    if (coli_count_windows_physical_cores(records, sizeof(records)) != 2) {
        fprintf(stderr, "Windows variable-sized topology records lost a core\n");
        return 1;
    }
    int perf = -1;
    coli_count_windows_physical_cores_ex(records, sizeof(records), &perf);
    if (perf != 0) {
        fprintf(stderr, "one EfficiencyClass read as a hybrid CPU (%d performance cores)\n", perf);
        return 1;
    }
    return 0;
}
/* a hybrid CPU: two cores of EfficiencyClass 1 among five, the others 0 */
static int test_windows_hybrid_records(void)
{
    const size_t hs = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    const size_t record_size = hs + offsetof(PROCESSOR_RELATIONSHIP, GroupMask) + sizeof(GROUP_AFFINITY);
    unsigned char records[5 * record_size];
    memset(records, 0, sizeof(records));
    for (int i = 0; i < 5; i++) {
        unsigned char *record = records + i * record_size;
        LOGICAL_PROCESSOR_RELATIONSHIP relationship = RelationProcessorCore;
        DWORD size = (DWORD)record_size;
        memcpy(record + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Relationship),
               &relationship, sizeof(relationship));
        memcpy(record + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), &size, sizeof(size));
        record[hs + 1] = (unsigned char)(i == 1 || i == 3);   /* EfficiencyClass */
    }
    int perf = -1, cores = coli_count_windows_physical_cores_ex(records, sizeof(records), &perf);
    if (cores != 5 || perf != 2) {
        fprintf(stderr, "hybrid topology: %d cores, %d performance cores (want 5, 2)\n", cores, perf);
        return 1;
    }
    return 0;
}
#endif

#ifdef _OPENMP
typedef struct {
    char base[256];
    char proc_path[512];
    char max_path[512];
} CgroupFixture;

static int cgroup_fixture_setup(CgroupFixture *f, const char *cpu_max_content)
{
    snprintf(f->base, sizeof(f->base), "test_omp_cg_XXXXXX");
    if (!mkdtemp(f->base)) {
        perror("cgroup fixture: mkdtemp");
        return 1;
    }
    snprintf(f->proc_path, sizeof(f->proc_path), "%s/proc", f->base);
    snprintf(f->max_path, sizeof(f->max_path), "%s/cpu.max", f->base);
    FILE *fp = fopen(f->proc_path, "w");
    if (!fp) {
        perror("cgroup fixture: fopen proc");
        rmdir(f->base);
        return 1;
    }
    int err = (fputs("0::/\n", fp) == EOF);
    if (fclose(fp) != 0 || err) {
        perror("cgroup fixture: write proc");
        remove(f->proc_path);
        rmdir(f->base);
        return 1;
    }
    fp = fopen(f->max_path, "w");
    if (!fp) {
        perror("cgroup fixture: fopen cpu.max");
        remove(f->proc_path);
        rmdir(f->base);
        return 1;
    }
    err = (fputs(cpu_max_content, fp) == EOF);
    if (fclose(fp) != 0 || err) {
        perror("cgroup fixture: write cpu.max");
        remove(f->max_path);
        remove(f->proc_path);
        rmdir(f->base);
        return 1;
    }
    setenv("COLIBRI_CGROUP_ROOT", f->base, 1);
    setenv("COLIBRI_PROC_CGROUP", f->proc_path, 1);
    return 0;
}

static void cgroup_fixture_teardown(const CgroupFixture *f)
{
    unsetenv("COLIBRI_CGROUP_ROOT");
    unsetenv("COLIBRI_PROC_CGROUP");
    remove(f->max_path);
    remove(f->proc_path);
    rmdir(f->base);
}

static int test_cgroup_cpu_quota_bound(void)
{
    CgroupFixture cg;
    /* 1.0 core quota: 100000 us / 100000 us */
    if (cgroup_fixture_setup(&cg, "100000 100000\n")) return 1;
    unsetenv("OMP_NUM_THREADS");
    unsetenv("COLI_NO_OMP_TUNE");

    int logical = omp_get_num_procs();
    omp_set_num_threads(logical);
    coli_omp_tune_threads("test_cg");

    int got = omp_get_max_threads();
    int fail = 0;
    if (got != 1) {
        fprintf(stderr, "cgroup cpu.max 1-core bound failed: got %d threads, want 1\n", got);
        fail = 1;
    }

    cgroup_fixture_teardown(&cg);
    return fail;
}
#else
static int test_cgroup_cpu_quota_bound(void) { return 0; }
#endif

/* Apple Silicon's tiers (coli_apple_team): every tier but the efficiency ones by name, the
 * last one taken for efficiency when a name is missing. A pure function, checked on any OS. */
static int test_apple_tiers(void)
{
    static const struct { const char *chip; int n, cpus[3], eff[3], want; } cases[] = {
        {"M1 Max: Performance + Efficiency", 2, {8, 2}, {0, 1}, 8},
        {"M6: Super + Performance + Efficiency (#2194)", 3, {2, 4, 6}, {0, 0, 1}, 6},
        {"M5 Pro: Super + Performance, no efficiency tier (#2938)", 2, {6, 12}, {0, 0}, 18},
        {"no names: the last tier is the efficiency one", 2, {6, 12}, {-1, -1}, 6},
        {"one name missing: the same", 3, {2, 4, 6}, {0, -1, 1}, 6},
        {"one tier: every core", 1, {8}, {-1}, 8},
        {"only efficiency tiers: every core", 1, {4}, {1}, 4},
    };
    int fail = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        const int got = coli_apple_team(cases[i].n, cases[i].cpus, cases[i].eff);
        if (got != cases[i].want) {
            fprintf(stderr, "apple tiers, %s: got %d, want %d\n", cases[i].chip, got, cases[i].want);
            fail = 1;
        }
    }
    return fail;
}

/* The team from the counts (coli_omp_team_from), with the topology unreadable too (#3038) */
static int test_team_from(void)
{
    struct { int phys, perf, logical, quota, want, bounded; const char *what; } c[] = {
        {0, 0, 20, 1, 1, 1, "no topology, a quota of one CPU: one thread (#3038)"},
        {0, 0, 20, 7, 7, 1, "no topology, a quota of seven"},
        {0, 0, 20, 0, 20, 0, "no topology, no quota: OpenMP's team stands"},
        {0, 0, 20, 32, 20, 0, "no topology, a quota above the team"},
        {16, 0, 32, 0, 16, 0, "SMT: the physical cores"},
        {24, 8, 24, 0, 8, 0, "hybrid: the performance cores"},
        {48, 0, 96, 7, 7, 1, "a quota of 7.65 on a 48-core host (#2914)"},
        {16, 0, 8, 0, 8, 0, "a cpuset of 8 on 16 cores: never above OpenMP's team"},
        {16, 0, 4, 7, 4, 1, "a quota of 7 on a cpuset of 4 stays at the 4"},
        {8, 8, 8, 0, 8, 0, "one kind of core: every core"},
    };
    int fail = 0;
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        int bounded = -1;
        int got = coli_omp_team_from(c[i].phys, c[i].perf, c[i].logical, c[i].quota, &bounded);
        if (got != c[i].want || bounded != c[i].bounded) {
            fprintf(stderr, "team from counts: %s: got %d (bounded %d), want %d (bounded %d)\n",
                    c[i].what, got, bounded, c[i].want, c[i].bounded);
            fail = 1;
        }
    }
    if (coli_omp_team_from(0, 0, 20, 1, NULL) != 1) { fprintf(stderr, "team from counts: no flag asked for\n"); fail = 1; }
    return fail;
}

/* The probe's decision on a table of region times: `slow_from` is the first team size the
 * machine does not give its CPUs (0: every size is fine), `asked` counts the sizes timed. */
typedef struct { int slow_from; double fast, slow; int asked; } ProbeTable;
static double probe_table_s(int team, void *ctx)
{
    ProbeTable *t = ctx;
    t->asked++;
    return t->slow_from && team >= t->slow_from ? t->slow : t->fast;
}
static int test_probe_pick(void)
{
    struct { int team, slow_from; double fast, slow; int want, asked; const char *what; } c[] = {
        {24, 0, 50e-6, 0, 24, 2, "a team that gets its CPUs is kept, on two measurements"},
        {24, 18, 50e-6, 3e-3, 12, 5, "24 CPUs counted, 17 given: 15 holds, one step under it"},
        {24, 24, 50e-6, 3e-3, 18, 3, "only the whole team is slow: 21 holds, 18"},
        {24, 7, 50e-6, 3e-3, 6, 7, "nothing above the quarter team holds: the quarter team"},
        {24, 18, 50e-6, 190e-6, 24, 2, "3.8 times the base is not a collapse"},
        {24, 18, 50e-6, 210e-6, 12, 5, "4.2 times is"},
        {96, 64, 50e-6, 5e-3, 48, 5, "a 96-CPU host that gives 63"},
        {8, 6, 50e-6, 3e-3, 4, 5, "a small team: 8 counted, 5 given: 5 holds, 4"},
        {3, 2, 50e-6, 3e-3, 3, 0, "a team under 4 has nothing to be compared to"},
        {24, 1, 3e-3, 3e-3, 24, 2, "slow at every size is not a team too large"},
        {24, 18, 0.0, 3e-3, 24, 2, "a base that could not be timed decides nothing"},
    };
    int fail = 0;
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        ProbeTable t = { c[i].slow_from, c[i].fast, c[i].slow, 0 };
        double base = -1, full = -1;
        int got = coli_omp_probe_pick(c[i].team, probe_table_s, &t, &base, &full);
        if (got != c[i].want || t.asked != c[i].asked) {
            fprintf(stderr, "probe pick: %s: got %d after %d measurements, want %d after %d\n",
                    c[i].what, got, t.asked, c[i].want, c[i].asked);
            fail = 1;
        }
    }
    if (coli_omp_probe_pick(24, NULL, NULL, NULL, NULL) != 24) { fprintf(stderr, "probe pick: no timer must keep the team\n"); fail = 1; }
    return fail;
}

int main(void)
{
    if (test_apple_tiers()) return 1;
#ifndef _OPENMP
    if (test_probe_pick() || test_team_from()) return 1;
    puts("test_omp_tune: ok (OpenMP unavailable; helper is a no-op)");
    return 0;
#else
    int fail = 0;
    /* the cases below are of the count; the probe's decision has its own table, and this
     * host may well be one that does not give a test every CPU it counts */
    setenv("COLI_OMP_PROBE", "0", 1);
    int logical = omp_get_num_procs();
    int physical = coli_physical_cores();

#ifdef _WIN32
    fail |= test_windows_variable_records();
    fail |= test_windows_hybrid_records();
#endif

    fail |= test_cgroup_cpu_quota_bound();
    fail |= test_probe_pick();
    fail |= test_team_from();

    CgroupFixture unlimited_cg;
    if (cgroup_fixture_setup(&unlimited_cg, "max 100000\n")) {
        fail = 1;
    } else {
        unsetenv("OMP_NUM_THREADS");
        unsetenv("COLI_NO_OMP_TUNE");
        omp_set_num_threads(logical);
        coli_omp_tune_threads("test");
        int got = omp_get_max_threads();
        int perf = coli_performance_cores();   /* a hybrid CPU's P-cores, else 0 */
        int team = perf > 0 && perf < physical ? perf : physical;
        int want = team > 0 && team < logical ? team : logical;
        if (got != want) {
            fprintf(stderr, "default sizing: got %d threads, want %d (physical=%d performance=%d logical=%d)\n",
                    got, want, physical, perf, logical);
            fail = 1;
        }
        cgroup_fixture_teardown(&unlimited_cg);
    }

    int sentinel = logical > 1 ? logical - 1 : 1;
    omp_set_num_threads(sentinel);
    setenv("OMP_NUM_THREADS", "7", 1);
    coli_omp_tune_threads("test");
    if (omp_get_max_threads() != sentinel) {
        fprintf(stderr, "explicit OMP_NUM_THREADS override was not preserved\n");
        fail = 1;
    }
    unsetenv("OMP_NUM_THREADS");

    omp_set_num_threads(sentinel);
    setenv("COLI_NO_OMP_TUNE", "1", 1);
    coli_omp_tune_threads("test");
    if (omp_get_max_threads() != sentinel) {
        fprintf(stderr, "COLI_NO_OMP_TUNE kill switch was not preserved\n");
        fail = 1;
    }
    unsetenv("COLI_NO_OMP_TUNE");

    if (fail) {
        puts("test_omp_tune: FAIL");
        return 1;
    }
    printf("test_omp_tune: ok (physical=%d performance=%d logical=%d)\n", physical, coli_performance_cores(), logical);
    return 0;
#endif
}
