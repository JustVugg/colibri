/* Bounded CPU-only observer microbenchmark. No model, Metal init or GPU call.
 * Compare two separate processes with Q36_E1_ACCOUNTING=0/1, never hot-toggle
 * the engine's cached environment. Values are observations, not pass budgets. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
#include <assert.h>
#include <mach/mach_time.h>

#if !defined(COLI_METAL) || defined(NDEBUG)
#error "requires Metal Qwen build and assertions"
#endif

enum { REPEATS=7, OPERATIONS=2000 };
static uint64_t tick(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) assert(!mach_timebase_info(&tb));
    return mach_absolute_time()*tb.numer/tb.denom;
}
static uint64_t median(uint64_t *v) {
    for (int i=1;i<REPEATS;i++) {
        uint64_t x=v[i]; int j=i;
        while (j>0 && v[j-1]>x) { v[j]=v[j-1]; j--; }
        v[j]=x;
    }
    return v[REPEATS/2]/OPERATIONS;
}
static uint64_t run(int accept, int enabled) {
    uint64_t durations[REPEATS];
    float output=0;
    ColiIq2Result result={COLI_IQ2_SUBMITTED,COLI_IQ2_TERMINAL_COMPLETED,
                           COLI_IQ2_TERMINAL_COMPLETED,COLI_IQ2_PUBLISHED,
                           COLI_IQ2_REFUSAL_UNKNOWN,0};
    for (int round=0;round<REPEATS;round++) {
        uint64_t start=tick();
        for (int i=0;i<OPERATIONS;i++) {
            q36_e1_v2_begin(1,1,1,accept?&output:NULL);
            if (accept) {
                float *out[1]={&output};
                q36_e1_v2_observe(&result,1,out,1,1);
                g_q36_e1_v2_active=-1; /* synthetic helper return, not acceptance */
                q36_e1_v2_accept(&output,1);
            } else q36_e1_v2_cpu_done();
        }
        durations[round]=tick()-start;
    }
    assert(!g_q36_e1_v2_invalid);
    if (enabled) {
        assert(g_q36_e1_v2_entries && g_q36_e1_v2_operations==
               (unsigned long long)REPEATS*OPERATIONS*(accept?2:1));
    } else assert(!g_q36_e1_v2_entries && !g_q36_e1_v2_operations);
    return median(durations);
}
static uint64_t tail_lookup(void) {
    uint64_t samples[REPEATS];
    float output[128]={0};
    ColiIq2Result result={COLI_IQ2_SUBMITTED,COLI_IQ2_TERMINAL_COMPLETED,
                           COLI_IQ2_TERMINAL_COMPLETED,COLI_IQ2_PUBLISHED,
                           COLI_IQ2_REFUSAL_UNKNOWN,0};
    for (int round=0;round<REPEATS;round++) {
        for (int i=0;i<128;i++) {
            q36_e1_v2_begin(1,1,1,&output[i]);
            float *out[1]={&output[i]};
            q36_e1_v2_observe(&result,1,out,1,1);
            g_q36_e1_v2_active=-1;
        }
        uint64_t start=tick();
        q36_e1_v2_accept(&output[127],1);
        samples[round]=tick()-start;
        for (int i=0;i<127;i++) q36_e1_v2_accept(&output[i],1);
    }
    /* One measured acceptance, not divided by OPERATIONS. */
    for (int i=1;i<REPEATS;i++) {
        uint64_t x=samples[i]; int j=i;
        while (j>0 && samples[j-1]>x) { samples[j]=samples[j-1]; j--; }
        samples[j]=x;
    }
    return samples[REPEATS/2];
}
int main(void) {
    int enabled=q36_e1_v2_on();
    g_q36_e1_phase=E1_PHASE_DECODE;
    uint64_t init_start=tick();
    q36_e1_v2_begin(1,1,1,NULL);
    q36_e1_v2_cpu_done();
    uint64_t init_ns=tick()-init_start;
    if (enabled) g_q36_e1_v2_operations=0;
    uint64_t cpu=run(0,enabled), accept=run(1,enabled);
    uint64_t tail=tail_lookup();
    assert(!g_q36_e1_v2_invalid);
    printf("OVERHEAD enabled=%d op_bytes=%zu pool_bytes=%zu init_ns=%llu "
           "cpu_ns_per_op=%llu accept_ns_per_op=%llu "
           "tail_ns_per_accept=%llu invalid=%llu\n",
           enabled,sizeof(e1_iq2_op_v2),
           g_q36_e1_v2_entries?128*sizeof *g_q36_e1_v2_entries:0,
           (unsigned long long)init_ns,(unsigned long long)cpu,
           (unsigned long long)accept,(unsigned long long)tail,
           g_q36_e1_v2_invalid);
    return 0;
}
