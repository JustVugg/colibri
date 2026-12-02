/* Private CPU-only startup/cache/storage oracle, one fresh process per row. */
#include "hybrid_oracle.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned checks;
#define CHECK(x) do { ++checks; if (!(x)) { \
    fprintf(stderr, "hybrid check failed line=%d\n", __LINE__); exit(1); } } while (0)
typedef struct { double d[2]; unsigned long long u[4]; } Stats;

static void *direct_address(int ref, int i) {
    void *candidate[] = {&g_v4_hyb_fill_bw, &g_v4_hyb_host_bw, &g_v4_hyb_gpu_n,
                         &g_v4_hyb_cpu_n, &g_v4_hyb_upload_n, &g_v4_hyb_skip_n};
    void *reference[] = {&reference_g_v4_hyb_fill_bw, &reference_g_v4_hyb_host_bw,
                         &reference_g_v4_hyb_gpu_n, &reference_g_v4_hyb_cpu_n,
                         &reference_g_v4_hyb_upload_n, &reference_g_v4_hyb_skip_n};
    return ref ? reference[i] : candidate[i];
}
static Stats snapshot(int ref) {
    Stats s;
    memset(&s, 0, sizeof(s));
    for (int i = 0; i < 6; ++i)
        if (i < 2) s.d[i] = *(double *)direct_address(ref, i);
        else s.u[i - 2] = *(unsigned long long *)direct_address(ref, i);
    return s;
}
static void same(Stats expected, int ref) {
    Stats actual = snapshot(ref);
    CHECK(memcmp(&actual, &expected, sizeof(actual)) == 0);
}
static void selectors(int hybrid, int hot, int first) {
    Stats a = snapshot(0), b = snapshot(1);
#define SELECT(expr, expected) do { CHECK((expr) == (expected)); same(a, 0); same(b, 1); } while (0)
    SELECT(coli_v4_hybrid_enabled(), hybrid);
    SELECT(reference_coli_v4_hybrid_enabled(), hybrid);
    SELECT(coli_v4_hot_split_on(), hot);
    SELECT(reference_coli_v4_hot_split_on(), hot);
    SELECT(coli_v4_gpu_resident_first(), first);
    SELECT(reference_coli_v4_gpu_resident_first(), first);
#undef SELECT
}
static void storage_checks(void) {
    const unsigned long long uv[] = {0ULL, 1ULL, 17ULL, ULLONG_MAX};
    const double dv[] = {0.0, 0.5, 1.25, 32.0};
    for (int i = 0; i < 6; ++i) {
        CHECK(observer_address(0, i) == direct_address(0, i));
        CHECK(observer_address(1, i) == direct_address(1, i));
        CHECK(direct_address(0, i) != direct_address(1, i));
        for (int j = 0; j < i; ++j) {
            CHECK(direct_address(0, i) != direct_address(0, j));
            CHECK(direct_address(1, i) != direct_address(1, j));
        }
        for (int v = 0; v < 4; ++v) {
            for (int ref = 0; ref < 2; ++ref) {
                Stats expected = snapshot(ref), other = snapshot(!ref);
                if (i < 2) expected.d[i] = dv[v]; else expected.u[i - 2] = uv[v];
                observer_store(ref, i, uv[v], dv[v]);
                same(expected, ref);
                same(other, !ref);
                if (i < 2) {
                    CHECK(*(double *)direct_address(ref, i) == dv[v]);
                    *(double *)direct_address(ref, i) = dv[(v + 1) % 4];
                    CHECK(observer_double(ref, i) == dv[(v + 1) % 4]);
                } else {
                    CHECK(*(unsigned long long *)direct_address(ref, i) == uv[v]);
                    *(unsigned long long *)direct_address(ref, i) = uv[(v + 1) % 4];
                    CHECK(observer_unsigned(ref, i) == uv[(v + 1) % 4]);
                    if (v == 3) {
                        *(unsigned long long *)direct_address(ref, i) = ULLONG_MAX;
                        observer_increment(ref, i);
                        CHECK(*(unsigned long long *)direct_address(ref, i) == 0ULL);
                    }
                }
            }
        }
    }
}
int main(int argc, char **argv) {
    CHECK(argc == 7);
    const int dual = atoi(argv[1]), hybrid = atoi(argv[2]), auto_mode = atoi(argv[3]);
    const int explicit_hot = atoi(argv[4]), resident_dual1 = atoi(argv[5]), before = atoi(argv[6]);
    const int resident = dual ? resident_dual1 : 0;
    Stats zero;
    memset(&zero, 0, sizeof(zero));
    same(zero, 0);
    same(zero, 1);
    coli_v4_hot_split_auto(before);
    reference_coli_v4_hot_split_auto(before);
    int hot = auto_mode ? before : explicit_hot;
    selectors(hybrid, hot, resident);
    CHECK(setenv("DSV4_HYBRID", hybrid ? "0" : "1", 1) == 0);
    CHECK(setenv("V4_HOT_SPLIT", hot ? "0" : "1", 1) == 0);
    CHECK(setenv("V4_GPU_RESIDENT_FIRST", resident ? "0" : "1", 1) == 0);
    selectors(hybrid, hot, resident);
    const int sequence[] = {0, 1, -3, 7, 0};
    for (int i = 0; i < 5; ++i) {
        coli_v4_hot_split_auto(sequence[i]);
        reference_coli_v4_hot_split_auto(sequence[i]);
        hot = auto_mode ? sequence[i] : explicit_hot;
        selectors(hybrid, hot, resident);
    }
    storage_checks();
    for (int i = 0; i < 3; ++i) selectors(hybrid, hot, resident);
    printf("{\"checks\":%u,\"matched\":true,\"dual\":%d,\"GPU_calls\":0}\n", checks, dual);
    return 0;
}
