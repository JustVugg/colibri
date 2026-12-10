/* The old public and private tables disagree at byte 864 and on bit 4. Exercise the real
 * wrappers against separate providers; neither a public bit nor one ready row owns a slot pool. */
#include <assert.h>
#include <stdio.h>
#include "../cuda_ink2_chain.h"

_Static_assert(sizeof(void *) != 8 || offsetof(ColiCudaChainOps, graph_begin) == 864, "public graph offset");
_Static_assert(sizeof(void *) != 8 || offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe) == 864, "private prefill offset");
_Static_assert(CC_INK2_MOE_ROWS == 4 && CC_INK2_L4_PREFILL_MOE == 4 && CC_INK2_L4_MOE_ROWS == 8192, "distinct contracts");

_Static_assert(CC_INK2_CHAIN_VERSION != 1u, "v1 has a different operation at the device-profile offset");
static int queries, mask, prefill_calls;
static int public_caps(void) { return CC_INK2_MOE_ROWS; }
static int single_caps(void) { return mask; }
static int prefill(CcBuf *x, CcBuf *y, const CcInk2PrefillMoe *p) {
    (void)x; (void)y; (void)p; return ++prefill_calls;
}
static int mix(CcBuf *x, CcBuf *b, CcBuf *w, CcBuf *y, const CcInk2Mix *p) {
    (void)x; (void)b; (void)w; (void)y; (void)p; return 1;
}
static int attention(CcBuf *q, CcBuf *k, CcBuf *v, CcBuf *o, CcBuf *kv, CcBuf *r, CcBuf *p, CcBuf *t, const CcRelAttn *a) {
    (void)q; (void)k; (void)v; (void)o; (void)kv; (void)r; (void)p; (void)t; (void)a; return 1;
}
static ColiCudaInk2ChainOps single = {
    .size = sizeof single, .relattn = attention, .ink2_mix = mix, .ink2_caps = single_caps, .ink2_prefill_moe = prefill
};
const ColiCudaChainOps *coli_cuda_chain_ops(void) {
    static const ColiCudaChainOps pub = {.size = sizeof pub, .ink2_caps = public_caps};
    return &pub;
}
const ColiCudaInk2ChainOps *coli_cuda_ink2_chain_ops(uint32_t version) {
    queries++;
    return version == CC_INK2_CHAIN_VERSION ? &single : NULL;
}
/* A declined fused projection and its sequential replacement have the same
 * half-element input offsets and float-element output offsets. */
static int fused_rc, fail_at, calls, separate;
static char handles[16];
#define T(i) ((ColiCudaTensor *)(void *)&handles[i])
#define B(i) ((CcBuf *)(void *)&handles[i])
static int five(ColiCudaTensor *q, ColiCudaTensor *k, ColiCudaTensor *v, ColiCudaTensor *r, ColiCudaTensor *ag,
                CcBuf *hq, size_t qo, CcBuf *hk, size_t ko, CcBuf *hv, size_t vo, CcBuf *y, CcBuf *kv,
                size_t vs, CcBuf *yr, CcBuf *yg, int n) {
    assert(n == 512 && qo == 7 && ko == 11 && vo == 13 && vs == 19);
    return fused_rc;
}
static int one(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int n) {
    const int tid[] = {0, 4, 1, 2, 3}, yid[] = {8, 11, 9, 9, 10};
    const int xid[] = {5, 5, separate ? 6 : 5, separate ? 7 : 5, 5};
    const size_t xi[] = {7, 7, separate ? 11u : 7u, separate ? 13u : 7u, 7};
    const int j = calls++;
    assert(j < 5 && t == T(tid[j]) && x == B(xid[j]) && xo == xi[j]);
    assert(y == B(yid[j]) && yo == (j == 3 ? 19u : 0u) && n == 512);
    return j == fail_at ? -1 : 1;
}
static int projections(void) {
    calls = 0;
    return cc_ink2_qkrvag_f16x_pf(T(0), T(1), T(2), T(3), T(4), B(5), 7, separate ? B(6) : NULL, 11,
                                  separate ? B(7) : NULL, 13, B(8), B(9), 19, B(10), B(11), 512);
}
static void test_declined_projection(void) {
    single.ink2_qkrvag_f16x_pf = five; single.ink2_q8_gemm_f16x_pf = one; fail_at = -1;
    fused_rc = 1; assert(projections() == 1 && calls == 0);
    fused_rc = 0; assert(projections() == 0 && calls == 0);
    fused_rc = -1;
    for (separate = 0; separate <= 1; separate++) assert(projections() == 1 && calls == 5);
    fail_at = 0; assert(projections() == -1 && calls == 1);
    fail_at = 2; assert(projections() == 0 && calls == 3);
    single.ink2_q8_gemm_f16x_pf = NULL; assert(projections() == -1 && calls == 0);
}
#undef T
#undef B
int main(void) {
    assert(!cc_ink2_single_ready(2) && queries == 0);
    assert(cc_ink2_caps() == CC_INK2_MOE_ROWS && !cc_ink2_single_ready(1));
    mask = CC_INK2_L4_PREFILL_MOE;
    assert(cc_ink2_single_ready(1) && queries == 1 && !cc_ink2_l6_ready());
    assert(!cc_ink2_single_ready(2) && !cc_ink2_single_ready(16));
    single.size = offsetof(ColiCudaInk2ChainOps, ink2_prefill_moe);
    assert(!cc_ink2_single_ready(1) && !cc_ink2_prefill_moe(NULL, NULL, NULL) && prefill_calls == 0);
    single.size = offsetof(ColiCudaInk2ChainOps, ink2_device_profile) + sizeof single.ink2_device_profile - 1;
    assert(!cc_ink2_single_ready(1));
    single.size = sizeof single;
    single.relattn = NULL; assert(!cc_ink2_single_ready(1)); single.relattn = attention;
    single.ink2_mix = NULL; assert(!cc_ink2_single_ready(1)); single.ink2_mix = mix;
    single.ink2_prefill_moe = NULL; assert(!cc_ink2_single_ready(1)); single.ink2_prefill_moe = prefill;
    assert(cc_ink2_single_ready(1) && cc_ink2_prefill_moe(NULL, NULL, NULL) == 1 && prefill_calls == 1);
    test_declined_projection();
    puts("inkling2 chain: public and single dispatch are independent");
    return 0;
}
