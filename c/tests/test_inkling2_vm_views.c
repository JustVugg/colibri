/* A window borrows its working views; only the view pool owns the descriptors. Record the
 * actual chain's releases on the host, including cleanup after a refused reservation. */
#define COLI_CUDA 1
#define INKLING_NO_MAIN
#include "../inkling.c"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct CcBuf { CcBuf *base; size_t off, bytes; int releases; };
static CcBuf descriptors[12], *decline;
static int used, refusals, cases;
static CcBuf *bind_view(CcBuf *v, CcBuf *base, size_t off, size_t bytes) {
    if (!base || base == decline) return NULL;
    if (!v) { REQUIRE(used < 12); v = &descriptors[used++]; }
    v->base = base; v->off = off; v->bytes = bytes;
    return v;
}
static void record_free(CcBuf *b) { b->releases++; }
static int not_ready(void) { return 0; }
static int refuse(CcBuf **b, size_t bytes, int kind) { (void)b; (void)bytes; (void)kind; refusals++; return 0; }
static size_t buf_bytes(const CcBuf *b) { return b->bytes; }
static int probe(CcBuf *b, const CcInk2PrefillMoeVm *p) { (void)p; return !b; }
const ColiCudaChainOps *coli_cuda_chain_ops(void) {
    static const ColiCudaChainOps t = {.size = sizeof t, .free = record_free, .reserve = refuse, .ready = not_ready, .bytes = buf_bytes};
    return &t;
}
const ColiCudaInk2ChainOps *coli_cuda_ink2_chain_ops(uint32_t version) {
    static const ColiCudaInk2ChainOps t = {.size = sizeof t, .buf_view = bind_view, .ink2_prefill_moe_vm_prep = probe};
    return version == CC_INK2_CHAIN_VERSION ? &t : NULL;
}
void coli_cuda_tensor_free(ColiCudaTensor *t) { REQUIRE(!t); }
void cut_dev_count(int layer, int S, int K, const int *idx) { (void)layer; (void)S; (void)K; (void)idx; }
size_t coli_cuda_ink2_vm_reserved_bytes(int device) { (void)device; return 0; }
int coli_cuda_mem_info(int device, size_t *avail, size_t *total) { (void)device; (void)avail; (void)total; return 0; }

static void check_views(int super_batch, int fp16, int loop, int cleanup) {
    static Model m;
    Ink2CuChain ch = {0};
    CcBuf bases[6] = {0}, scratch = {0}, scatter = {0};
    used = refusals = 0;
    memset(descriptors, 0, sizeof descriptors);
    setenv("COLI_CUDA_INK2_PREFILL_SUPER_BATCH", super_batch ? "1" : "0", 1);
    ch.vm_x = &bases[0]; ch.vm_blk = &bases[1]; ch.vm_nq = &bases[2];
    ch.vm_xpre = &bases[3]; ch.vm_pblk = &bases[4]; ch.vm_lmeta = &bases[5];
    ch.maxb = 3; ch.nq = &scratch; ch.vw_mo = &scatter;
    const int D = 8, widths[] = {D, ch.maxb * D, D, D, 2 * D, 20};
    for (int w = 0; w < 2; w++) {
        const int slot = super_batch ? w : 0, off = 64 * w, rows = 64 - w;
        REQUIRE(ink2cc_vm_bind_window(&ch, slot, off, rows, D, !fp16, loop ? widths[5] : 0));
        ink2cc_vm_select_window(&ch, slot, fp16);
        CcBuf *active[] = {ch.vw_x, ch.vw_blk, ch.vw_nq, ch.vw_xpre, ch.vw_pblk, ch.vw_lmeta};
        for (int j = 0; j < 6; j++) {
            if (j >= 3 && !loop) { REQUIRE(!active[j]); continue; }
            if (j == 2 && fp16) { REQUIRE(active[j] == &scratch); continue; }
            REQUIRE(active[j] && active[j]->base == &bases[j]);
            REQUIRE(active[j]->off == (size_t)off * widths[j] * sizeof(float));
            REQUIRE(active[j]->bytes == (size_t)rows * widths[j] * sizeof(float));
        }
    }
    REQUIRE(used == (super_batch ? 2 : 1) * (3 - fp16 + 3 * loop));
    if (super_batch) REQUIRE(ch.vm_views[0].x->off == 0);
    /* A failed rebind must not lose the old descriptor. */
    decline = ch.vm_blk;
    REQUIRE(!ink2cc_vm_bind_window(&ch, 0, 0, 64, D, !fp16, 0));
    decline = NULL;
    if (cleanup == 0) ink2cc_vm_free(&ch);
    else if (cleanup == 1) ink2cc_free_own(&m, &ch);
    else {
        m.c.hidden = D; m.c.topk = 8; m.c.n_experts = 128;
        REQUIRE(!ink2cc_vm_reserve(&ch, &m, 2, 64, fp16) && refusals == 1);
    }
    REQUIRE(!ch.vw_x && !ch.vw_blk && !ch.vw_nq && !ch.vw_xpre && !ch.vw_pblk && !ch.vw_lmeta && !ch.vw_mo);
    ink2cc_vm_free(&ch);   /* already clean */
    for (int i = 0; i < used; i++) REQUIRE(descriptors[i].releases == 1);
    for (int i = 0; i < 6; i++) REQUIRE(bases[i].releases == 1);
    REQUIRE(scatter.releases == 1 && scratch.releases == 0 && ch.nq == &scratch);
    cases++;
}
int main(void) {
    setenv("COLI_CUDA_CHAIN_TEST", "1", 1);
    setenv("COLI_CUDA_INK2_VM_WINS", "2", 1);
    for (int sb = 0; sb <= 1; sb++) for (int half = 0; half <= sb; half++)
        for (int loop = 0; loop <= 1; loop++) for (int cleanup = 0; cleanup < 3; cleanup++)
            check_views(sb, half, loop, cleanup);
    printf("inkling2 window views: %d ownership cases passed\n", cases);
    return 0;
}
