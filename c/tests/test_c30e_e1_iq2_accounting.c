#include "../c30e_e1_iq2_accounting.h"
#include <assert.h>
#include <stdio.h>
#include <stdint.h>

#ifdef NDEBUG
#error "accounting tests require assertions enabled"
#endif

int main(void) {
    e1_iq2_account a;
    int p, r;
    uint64_t n, chunk;
    n=17;
    assert(!e1_iq2_work_units(UINT64_MAX, 2, 1, &n) && n==0);
    assert(!e1_iq2_work_units(2, 1, UINT64_MAX, &n));
    assert(!e1_iq2_work_units(1, 0, 1, &n));
    assert(!e1_iq2_work_units(1, 1, 1, NULL));
    n=17;
    assert(!e1_iq2_add_units(UINT64_MAX, 1, &n) && n==0);
    assert(e1_iq2_add_units(3, 4, &n) && n==7);
    assert(!e1_iq2_add_units(1, 1, NULL));
    for (int s=64; s<=128; s+=(s==64 ? 1 : 63)) {
        assert(e1_iq2_work_units(2, (uint64_t)s, 512, &n));
        assert(e1_iq2_work_units(2, 64, 512, &chunk));
        assert(e1_iq2_init(&a, E1_PHASE_VERIFY, n));
        assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
        assert(e1_iq2_gpu_begin(&a));
        assert(e1_iq2_gpu_completed(&a, chunk));
        if (s==64) {
            assert(e1_iq2_finish_gpu(&a));
            assert(a.final_gpu_rows==n && e1_iq2_valid_final(&a));
        } else {
            /* Later chunk fails: all completed work is discarded. */
            assert(e1_iq2_gpu_failure(&a, E1_REASON_DISPATCH));
            assert(e1_iq2_finish_cpu(&a));
            assert(e1_iq2_valid_final(&a));
            assert(a.gpu_completed_rows==chunk && a.final_cpu_rows==n &&
                   a.final_gpu_rows==0);
        }
    }
    for (int s=65; s<=128; s+=63) {
        assert(e1_iq2_work_units(2, (uint64_t)s, 512, &n));
        assert(e1_iq2_work_units(2, 64, 512, &chunk));
        assert(e1_iq2_init(&a, E1_PHASE_PREFILL, n));
        assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
        assert(e1_iq2_gpu_begin(&a));
        assert(e1_iq2_gpu_completed(&a, chunk));
        assert(e1_iq2_gpu_completed(&a, n-chunk));
        assert(e1_iq2_finish_gpu(&a) && e1_iq2_valid_final(&a));
    }
    assert(e1_iq2_init(&a, E1_PHASE_DECODE, 1024));
    assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_gpu_failure(&a, E1_REASON_FAILURE_UNKNOWN));
    assert(e1_iq2_finish_cpu(&a) && e1_iq2_valid_final(&a));
    assert(e1_iq2_init(&a, E1_PHASE_DECODE, 1024));
    assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_gpu_begin(&a));
    assert(e1_iq2_gpu_failure(&a, E1_REASON_FAILURE_UNKNOWN));
    assert(e1_iq2_finish_cpu(&a) && !a.gpu_completed_rows &&
           e1_iq2_valid_final(&a));
    /* Non-fused first GEMV succeeds, second fails; CPU recomputes both. */
    assert(e1_iq2_work_units(2, 1, 512, &n));
    assert(e1_iq2_init(&a, E1_PHASE_DECODE, n));
    assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_gpu_begin(&a) && e1_iq2_gpu_completed(&a, 512));
    assert(e1_iq2_gpu_failure(&a, E1_REASON_DISPATCH));
    assert(e1_iq2_finish_cpu(&a) && e1_iq2_valid_final(&a));
    assert(a.gpu_completed_rows==512 && a.final_cpu_rows==1024);
    for (p = E1_PHASE_PREFILL; p <= E1_PHASE_VERIFY; ++p) {
        assert(e1_iq2_init(&a, (e1_phase)p, 12));
        assert(!e1_iq2_valid_final(&a));
        assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
        assert(e1_iq2_gpu_begin(&a));
        assert(e1_iq2_gpu_completed(&a, 5));
        assert(e1_iq2_gpu_completed(&a, 7));
        assert(e1_iq2_finish_gpu(&a));
        assert(e1_iq2_valid_final(&a));
        assert(a.final_gpu_rows == 12 && a.final_cpu_rows == 0);

        for (r = E1_REASON_DISABLED; r <= E1_REASON_UNREGISTERED; ++r) {
            assert(e1_iq2_init(&a, (e1_phase)p, 12));
            assert(e1_iq2_eligibility(&a, 0, (e1_reason)r));
            assert(e1_iq2_finish_cpu(&a));
            assert(e1_iq2_valid_final(&a));
            assert(a.reason == (e1_reason)r && a.gpu_completed_rows == 0);
        }
        for (r = E1_REASON_BACKEND; r <= E1_REASON_FAILURE_UNKNOWN; ++r) {
            assert(e1_iq2_init(&a, (e1_phase)p, 12));
            assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
            if (r != E1_REASON_BACKEND) {
                assert(e1_iq2_gpu_begin(&a));
                assert(e1_iq2_gpu_completed(&a, 5));
            }
            assert(e1_iq2_gpu_failure(&a, (e1_reason)r));
            assert(e1_iq2_finish_cpu(&a));
            assert(e1_iq2_valid_final(&a));
            assert(a.final_cpu_rows == 12 && a.final_gpu_rows == 0);
            assert(a.gpu_completed_rows == (r == E1_REASON_BACKEND ? 0u : 5u));
        }
    }
    assert(!e1_iq2_init(NULL, E1_PHASE_DECODE, 1));
    assert(!e1_iq2_init(&a, E1_PHASE_DECODE, 0));
    assert(!e1_iq2_init(&a, (e1_phase)99, 1));
    assert(e1_iq2_init(&a, E1_PHASE_DECODE, UINT64_MAX));
    assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_gpu_begin(&a));
    assert(e1_iq2_gpu_completed(&a, UINT64_MAX));
    assert(!e1_iq2_gpu_completed(&a, 1));
    assert(!e1_iq2_finish_gpu(&a) && !e1_iq2_valid_final(&a));

    assert(e1_iq2_init(&a, E1_PHASE_PREFILL, 2));
    assert(!e1_iq2_eligibility(&a, 1, E1_REASON_SHAPE));
    assert(!e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_init(&a, E1_PHASE_PREFILL, 2));
    assert(!e1_iq2_eligibility(&a, 0, E1_REASON_DISPATCH));
    assert(e1_iq2_init(&a, E1_PHASE_PREFILL, 2));
    assert(e1_iq2_eligibility(&a, 1, E1_REASON_NONE));
    assert(e1_iq2_gpu_begin(&a));
    assert(e1_iq2_gpu_completed(&a, 1));
    assert(!e1_iq2_finish_gpu(&a));
    assert(!e1_iq2_valid_final(&a));
    assert(e1_iq2_init(&a, E1_PHASE_VERIFY, 2));
    assert(e1_iq2_eligibility(&a, 0, E1_REASON_SHAPE));
    assert(!e1_iq2_gpu_begin(&a));
    assert(!e1_iq2_finish_cpu(&a));
    puts("E1 IQ2 accounting state machine: ok");
    return 0;
}
