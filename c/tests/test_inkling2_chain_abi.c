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
    single.size++;
    assert(cc_ink2_single_ready(1) && !cc_ink2_shared_table(NULL, NULL) && !cc_ink2_gate_pf_ops());
    assert(cc_ink2_short_moe(NULL, NULL, NULL, NULL) == -1);
    single.size = sizeof single;
    single.relattn = NULL; assert(!cc_ink2_single_ready(1)); single.relattn = attention;
    single.ink2_mix = NULL; assert(!cc_ink2_single_ready(1)); single.ink2_mix = mix;
    single.ink2_prefill_moe = NULL; assert(!cc_ink2_single_ready(1)); single.ink2_prefill_moe = prefill;
    assert(cc_ink2_single_ready(1) && cc_ink2_prefill_moe(NULL, NULL, NULL) == 1 && prefill_calls == 1);
    puts("inkling2 chain: public and single dispatch are independent");
    return 0;
}
