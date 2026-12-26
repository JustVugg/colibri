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
/* Both tables offer half rings. Only dev's public attention accepts FP8. */
static int public_half, private_half, fp8;
static int kvh(void) { return 1; }
static int set_public_half(int on) { return public_half = on; }
static int set_private_half(int on) { return private_half = on; }
static int set_fp8(int on) { return fp8 = on; }
static CcBuf *alloc_ring(size_t bytes, int kind) {
    REQUIRE(kind == CC_DEV && used < 12);
    CcBuf *b = &descriptors[used++];
    b->bytes = bytes;
    return b;
}
/* Readiness checks look for these ops. Allocating rings must never launch them. */
static int sconv(CcBuf *x, CcBuf *w, CcBuf *r, const CcSconv *p) { abort(); }
static int attn(CcBuf *q, CcBuf *k, CcBuf *v, CcBuf *o, CcBuf *kv, CcBuf *r, CcBuf *b, CcBuf *t, const CcRelAttn *p) { abort(); }
static int mix(CcBuf *x, CcBuf *b, CcBuf *w, CcBuf *y, const CcInk2Mix *p) { abort(); }
static int clip(CcBuf *x, CcBuf *w, const CcInk2Clip *p) { abort(); }
static int dconv(CcBuf *x, CcBuf *d, CcBuf *w, CcBuf *r, const CcInk2Dconv *p) { abort(); }
static int put8(CcBuf *k, CcBuf *v, CcBuf *kv, int pb, int s0, int n, int heads, int hd, int cap, int vs) { abort(); }
const ColiCudaChainOps *coli_cuda_chain_ops(void) {
    static const ColiCudaChainOps t = {
        .size = sizeof t, .free = record_free, .reserve = refuse, .ready = not_ready, .bytes = buf_bytes, .buf = alloc_ring,
        .sconv = sconv, .relattn = attn, .ink2_mix = mix, .ink2_clip = clip, .ink2_dconv = dconv, .kvh = kvh,
        .relattn_kv16 = set_public_half, .relattn_kv8 = set_fp8, .ink2_kv8_put = put8
    };
    return &t;
}
const ColiCudaInk2ChainOps *coli_cuda_ink2_chain_ops(uint32_t version) {
    static const ColiCudaInk2ChainOps t = {
        .size = sizeof t, .buf_view = bind_view, .ink2_prefill_moe_vm_prep = probe, .relattn_kv16 = set_private_half
    };
    return version == CC_INK2_CHAIN_VERSION ? &t : NULL;
}
void coli_cuda_tensor_free(ColiCudaTensor *t) { REQUIRE(!t); }
void cut_dev_count(int layer, int S, int K, const int *idx) { (void)layer; (void)S; (void)K; (void)idx; }
size_t coli_cuda_ink2_vm_reserved_bytes(int device) { (void)device; return 0; }
int coli_cuda_mem_info(int device, size_t *avail, size_t *total) { (void)device; (void)avail; (void)total; return 0; }

static void check_mirror(int single, int legacy, int hd, size_t row_bytes) {
    static Model m;
    int cap, lo, hi, dev_lo, dev_hi;
    CcBuf *kc = NULL, *vc = NULL;
    Ink2CuChain ch = {.NS = 1, .single = single, .legacy = legacy, .kc = &kc, .vc = &vc, .cap = &cap,
                      .dlo = &lo, .dhi = &hi, .dev_lo = &dev_lo, .dev_hi = &dev_hi};
    m.c.head_dim = hd; m.c.n_kv = 2; m.max_t = 128;
    used = 0;
    public_half = private_half = fp8 = -1;
    REQUIRE(ink2cc_mirror(&ch, &m));
    REQUIRE(used == 2 && kc->bytes == 2 * 128 * row_bytes && vc->bytes == kc->bytes);
    REQUIRE(fp8 == (!legacy && hd == 128) && ch.kv8 == fp8);
    REQUIRE(ch.kvh == (!fp8 && hd % 2 == 0));
    REQUIRE(public_half == (legacy ? -1 : ch.kvh));
    REQUIRE(private_half == (legacy ? ch.kvh : -1));
    REQUIRE(ink2cc_mirror(&ch, &m) && used == 2);
    cc_free(kc); cc_free(vc);
}

static void check_routes(void) {
    CcBuf mapped = {0}, device = {0};
    Ink2CuChain ch = {.NS = 48, .dm_rows = 2048, .dm_ids = &mapped};
    static Model m;
    m.c.topk = 8; m.c.n_experts = 128; m.c.hidden = 2304;
    Layer layer = {0};
    m.L = &layer;
    int fmt = 140, gs = 0;
    ch.dm_fmt = ch.dm_fmtd = &fmt;
    ch.dm_gs = &gs;
    for (int pass = 0; pass < 3; pass++) {
        ch.single = pass != 0;   /* public, L4 mapped fallback, L4 device */
        ch.dm_ids_dev = pass == 2 ? &device : NULL;
        REQUIRE(ink2cc_route_ids(&ch) == (pass == 2 ? &device : &mapped));
        const int rows[] = {2048, 1, 876, 1};
        for (int j = 0; j < 4; j++) {
            const int n = rows[j], stride = pass == 2 ? n : ch.dm_rows;
            CcMoe mp;
            ink2cc_moe_of(&ch, &m, 0, 47, n, &mp);
            REQUIRE(mp.i_off == 47 * stride * 8 && mp.w_off == mp.i_off);
            REQUIRE(mp.i_off + n * 8 <= ch.NS * stride * 8);
        }
    }
}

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
    setenv("COLI_INK2_KV_FP8", "1", 1);
    setenv("COLI_CUDA_KV16", "1", 1);
    check_routes();
    check_mirror(0, 0, 128, 144);
    check_mirror(1, 0, 128, 144);
    check_mirror(1, 1, 128, 256);
    check_mirror(0, 0, 64, 128);
    check_mirror(1, 0, 64, 128);
    check_mirror(1, 1, 63, 252);
    for (int sb = 0; sb <= 1; sb++) for (int half = 0; half <= sb; half++)
        for (int loop = 0; loop <= 1; loop++) for (int cleanup = 0; cleanup < 3; cleanup++)
            check_views(sb, half, loop, cleanup);
    printf("inkling2 cache: 3 route layouts, 6 mirror cases and %d view ownership cases passed\n", cases);
    return 0;
}
