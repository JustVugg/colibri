/* Isolated allocator-failure qualification for CPU IQ2 fallback paths.
 * Successful arithmetic remains untouched. Child processes isolate expected
 * aborts, and custom malloc injection affects only this test translation unit.
 */
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <assert.h>
#include <sys/wait.h>
#include <unistd.h>

static int deny_allocations;
static void *test_malloc(size_t n) {
    if (deny_allocations) return NULL;
    return malloc(n);
}
#define malloc test_malloc
#include "../ggml_quants.h"
#undef malloc

static void fixture(uint8_t *weights, float *x) {
    enum { I=256, O=8 };
    memset(weights, 0, O*66);
    for (int o=0; o<O; ++o) { weights[o*66]=0; weights[o*66+1]=0x3c; }
    for (int i=0; i<I; ++i) x[i]=(float)((i%19)-9)*0.03125f;
}

static int float_reference_failure(void) {
    enum { I=256, O=8 };
    uint8_t weights[O*66]; float x[I], y[O];
    fixture(weights,x);
    for (int o=0; o<O; ++o) y[o]=12345.f;
    deny_allocations=1;
    int rc=gq_matmul(y,x,weights,GQ_IQ2_XXS,1,I,O);
    deny_allocations=0;
    int untouched=1; for (int o=0;o<O;o++) untouched &= y[o]==12345.f;
    printf("float_fallback_rc=%d output_untouched=%d\n",rc,untouched);
    return rc!=0 && untouched;
}

static int generic_integer_row_failure(void) {
    enum { I=256, O=8 };
    uint8_t weights[O*144]; float x[I], y[O];
    memset(weights,0,sizeof weights);
    for (int o=0;o<O;o++) for (int b=0;b<I/32;b++) {
        uint8_t *block=weights+o*144+b*18;
        block[0]=0; block[1]=0x3c; /* finite half 1.0 */
        memset(block+2,0x88,16);   /* Q4_0 codes centered at zero */
    }
    for (int i=0;i<I;i++) x[i]=(float)((i%19)-9)*0.03125f;
    gq_act a={0};
    assert(gq_act_set(&a,x,1,I)==0);
    for (int o=0;o<O;o++) y[o]=12345.f;
    deny_allocations=1;
    gq_matmul_act(y,&a,weights,GQ_Q4_0,O);
    deny_allocations=0;
    gq_act_free(&a);
    return 0; /* reaching here indicates the expected fail-loud path did not fire */
}

static int run_child(int (*fn)(void), const char *name, int expect_abort) {
    pid_t pid=fork(); assert(pid>=0);
    if (!pid) _exit(fn() ? 0 : 3);
    int status=0; assert(waitpid(pid,&status,0)==pid);
    if (expect_abort) {
        int ok=WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT;
        printf("%s_expected_abort=%d exited=%d exit_code=%d signaled=%d signal=%d\n",
               name,ok,WIFEXITED(status),WIFEXITED(status)?WEXITSTATUS(status):-1,
               WIFSIGNALED(status),WIFSIGNALED(status)?WTERMSIG(status):0);
        return ok;
    }
    int ok=WIFEXITED(status) && WEXITSTATUS(status)==0;
    printf("%s_fail_closed=%d\n",name,ok);
    return ok;
}

int main(void) {
    enum { I=256, O=8 };
    uint8_t weights[O*66]; float x[I], y[O];
    fixture(weights,x);
    assert(gq_matmul(y,x,weights,GQ_IQ2_XXS,1,I,O)==0);
    int produced=0; for (int o=0;o<O;o++) produced |= y[o]!=0.f;
    assert(produced);
    int ok=run_child(float_reference_failure,"float-reference",0);
    ok &= run_child(generic_integer_row_failure,"generic-integer-row-scratch",1);
    puts(ok ? "CPU IQ2 fallback allocation failures fail closed: ok" :
              "CPU IQ2 fallback allocation qualification failed");
    return ok ? 0 : 1;
}
