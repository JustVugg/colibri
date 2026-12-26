/* A window borrows its working views; only the view pool owns the descriptors. Record the
 * actual chain's releases on the host, including cleanup after a refused reservation. */
#define COLI_CUDA 1
#define INKLING_NO_MAIN
#include "../inkling.c"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct CcBuf { CcBuf *base; size_t off, bytes; int releases; float *host; };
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
static CcBuf allocations[64];
static int reserving, nalloc, copies;
static int reserve(CcBuf **b, size_t bytes, int kind) {
    if (!reserving) { refusals++; return 0; }
    if (!*b) { REQUIRE(nalloc < 64); *b = &allocations[nalloc++]; }
    if ((*b)->bytes < bytes) (*b)->bytes = bytes;
    return 1;
}
static void *mapped(const CcBuf *b) { return b->host; }
static int copy_floats(CcBuf *dst, size_t d, CcBuf *src, size_t s, size_t n) {
    REQUIRE(dst->host && src->host && (d + n) * 4 <= dst->bytes && (s + n) * 4 <= src->bytes);
    memcpy(dst->host + d, src->host + s, n * sizeof(float));
    copies++;
    return 1;
}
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
/* Record the real host dispatch. The first 876-row turn and the same
 * turn after a wider one must keep their original FP8 eligibility. */
static int conv_caps, nbank, nprep, nproj, npost, decline_fp8, nq8;
static size_t vs_expected;
static CcBuf ctx, kv, stream_in, residual, attn_out, block, experts;
static int get_caps(void) { return conv_caps; }
/* Refuse the fifth projection so that the tail check stops before the
 * unrelated convolutions. A file-order multi-matrix reader must never see
 * a 16x128 projection, even for the short last chunk of a long prompt. */
static int tail_rows, tail_single, tail_multi;
static int proj(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    if (!tail_rows) return 1;
    REQUIRE(S == tail_rows && !xo && !t);
    const int j = tail_single++;
    REQUIRE(j < 5 && yo == (j == 4 ? vs_expected : 0));
    if (j >= 3) REQUIRE(y == &kv);
    return j != 4;
}
static int multi(ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo,
                 int S, const CcEw *const *ew) {
    REQUIRE(tail_rows == S && (n == 3 || n == 5));
    tail_multi++;
    return 0;
}
static int f8mm(ColiCudaTensor *const *w, int n, CcBuf *const *x, const size_t *xo, int S,
                CcBuf *const *y, const size_t *yo, CcBuf *scr, CcBuf *ws) {
    if (n == 1) return 1;   /* output projection after the mirror copy */
    CcBuf *dst = decline_fp8 ? &kv : &ctx;
    REQUIRE(n == 5 && S == 876 && y[3] == dst && y[4] == dst && yo[3] == 0 && yo[4] == vs_expected);
    nproj++;
    return decline_fp8 ? -1 : 1;
}
static int prompt_q8(ColiCudaTensor *q, ColiCudaTensor *k, ColiCudaTensor *v, ColiCudaTensor *r, ColiCudaTensor *g,
                     CcBuf *xq, CcBuf *xk, CcBuf *xv, CcBuf *yq, CcBuf *ykv, size_t vs, CcBuf *yr, CcBuf *yg, int S) {
    REQUIRE(decline_fp8 && nproj == 1 && S == 876 && vs == vs_expected && ykv == &ctx);
    nq8++;
    return 1;
}
static int prompt_static(CcBuf *x, CcBuf *w, CcBuf *r, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p) {
    REQUIRE(p->S == 876 && p->CK == 4 && x != y);
    if (!p->post) {
        REQUIRE(x == &ctx && y == &kv && !res && !blk && p->C == 1024);
        REQUIRE(p->x_off == nbank * (int)vs_expected && p->x_off == p->y_off);
        nbank++;
    } else if (p->post == 2) {
        REQUIRE(x == &attn_out && y == &residual && res == &stream_in && blk == &block);
        REQUIRE(p->blk_off == 3 * 2304 && p->blk_row == 8 * 2304);
        npost++;
    } else {
        REQUIRE(p->post == 1 && !blk && p->C == 2304);
        REQUIRE((x == &attn_out && y == &residual && res == &stream_in) ||
                (x == &experts && y == &stream_in && res == &residual));
        npost++;
    }
    return 1;
}
static int prompt_dynamic(CcBuf *x, CcBuf *d, CcBuf *w, CcBuf *r, CcBuf *y, const CcInk2Dconv *p) {
    REQUIRE(x == &ctx && y == &kv && p->S == 876 && p->x_off == nbank * (int)vs_expected);
    nbank++;
    return 1;
}
static int prep(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *prm, const CcInk2QkrvPrep *p) {
    REQUIRE(nbank == 2 && kvs == &kv && p->v_off == (int)vs_expected && p->kv_row == 1024);
    nprep++;
    return 1;
}
const ColiCudaChainOps *coli_cuda_chain_ops(void) {
    static const ColiCudaChainOps t = {
        .size = sizeof t, .free = record_free, .reserve = reserve, .copy = copy_floats, .ptr = mapped, .ready = not_ready, .bytes = buf_bytes, .buf = alloc_ring,
        .matmul = proj, .matmul_multi = multi, .ink2_f8mm = f8mm,
        .sconv = sconv, .relattn = attn, .ink2_mix = mix, .ink2_clip = clip, .ink2_dconv = dconv, .kvh = kvh,
        .relattn_kv16 = set_public_half, .relattn_kv8 = set_fp8, .ink2_kv8_put = put8
    };
    return &t;
}
const ColiCudaInk2ChainOps *coli_cuda_ink2_chain_ops(uint32_t version) {
    static const ColiCudaInk2ChainOps t = {
        .size = sizeof t, .buf_view = bind_view, .ink2_prefill_moe_vm_prep = probe, .relattn_kv16 = set_private_half,
        .ink2_caps = get_caps, .ink2_qkrvag_pf = prompt_q8, .ink2_sconv_fused = prompt_static, .ink2_dconv_pf = prompt_dynamic, .ink2_qkrv_prep = prep
    };
    return version == CC_INK2_CHAIN_VERSION ? &t : NULL;
}
void coli_cuda_tensor_free(ColiCudaTensor *t) { REQUIRE(!t); }
static int shutdowns;
void cut_shutdown(void) { shutdowns++; }
unsigned cut_epoch(void) { return 1; }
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

static void check_reservations(void) {
    static Model m;
    Ink2CuChain ch = {.single = 1, .qo_max = 3072, .kvo_max = 1024, .ro_max = 384, .hmax = 24, .maxb = 4};
    m.c.hidden = 2304; m.c.n_experts = 128; m.c.unpad_vocab = 200058;
    m.c.loop_p = 3; m.c.loop_r = 64;
    reserving = 1;
    REQUIRE(ink2cc_bufs(&ch, &m, 2048, 1));
    REQUIRE(!ch.q && !ch.r && !ch.gt && !ch.kvs && !ch.ctx && !ch.a && !ch.rows && !ch.vs_off);
    REQUIRE(ch.hn2->bytes == (size_t)2048 * 2 * 2304 * 4);
    REQUIRE(ink2cc_scratch(&ch, &m, 876) && ch.rows == 876 && ch.vs_off == 876 * 1024);
    REQUIRE(ch.q->bytes == 876 * 3072 * 4 && ch.a->bytes == 876 * 2304 * 4);
    REQUIRE(ch.r->bytes == 876 * 384 * 4 && ch.gt->bytes == ch.q->bytes);
    REQUIRE(ch.kvs->bytes == 876 * 2048 * 4 && ch.ctx->bytes == ch.q->bytes);
    REQUIRE(ink2cc_scratch(&ch, &m, 2048) && ink2cc_scratch(&ch, &m, 876));
    REQUIRE(ch.rows == 2048 && ch.vs_off == 2048 * 1024 && ch.kvs->bytes == 2048 * 2048 * 4);
    free(ch.host_routed);
    reserving = 0;
}
static void check_host_ring(void) {
    enum { R = 320, KV = 2, HD = 8, W = 257, STRIDE = R * KV * HD };
    float data[2 * STRIDE], staging[4 * STRIDE], k[STRIDE], v[STRIDE], *keys[2] = {NULL, k}, *values[2] = {NULL, v};
    CcBuf src = {.host = data, .bytes = sizeof data}, dst = {.host = staging, .bytes = sizeof staging};
    ColiCudaTensor *ts[6] = {0};
    static Model m;
    int cap[2] = {0};
    Ink2CuChain ch = {.single = 1, .shared_tiles = 1, .kvs = &src, .kvl = &dst, .t8 = ts,
                      .vs_off = STRIDE, .dm_rows = R, .kvo_max = KV * HD, .cap = cap};
    m.K = keys; m.V = values; m.c.window = W;
    m.c.head_dim = m.c.swa_hd = HD; m.c.n_kv = m.c.swa_kv = KV; m.c.swa_heads = m.c.n_heads = 3 * KV;
    for (int j = 0; j < 2 * STRIDE; j++) data[j] = (float)(j + 1);
    const int ns[] = {9, W - 2, W - 1, W, W + 1, R};
    for (int local = 0; local < 2; local++) for (int t = 0; t < 6; t++) {
        const int n = ns[t], pb = 7, skip = local && n > W ? n - W : 0;
        m.c.local[0] = m.c.local[1] = local;
        cap[1] = local ? W : R;
        memset(staging, 0, sizeof staging);
        memset(k, 0, sizeof k); memset(v, 0, sizeof v);
        ch.ep_done = 1; copies = 0;
        REQUIRE(ink2cc_attn_post(&ch, &m, 0, n, &dst, 2 * STRIDE, STRIDE) && copies == 2);
        ink2cc_grouped_kv(&ch, &m, 1, n, pb);
        for (int j = 0; j < 2 * STRIDE; j++) REQUIRE(staging[j] == 0.f);
        for (int j = 0; j < skip * KV * HD; j++)
            REQUIRE(staging[2 * STRIDE + j] == 0.f && staging[3 * STRIDE + j] == 0.f);
        for (int j = skip; j < n; j++) for (int h = 0; h < KV; h++) {
            const int a = (h * cap[1] + (pb + j) % cap[1]) * HD, b = (j * KV + h) * HD;
            REQUIRE(!memcmp(k + a, data + b, HD * sizeof(float)));
            REQUIRE(!memcmp(v + a, data + b + STRIDE, HD * sizeof(float)));
        }
    }
    puts("inkling2 prompt scratch and 12 wrapped host mirror layouts passed");
}

static void check_prompt_dispatch(void) {
    static Model m;
    size_t off[4] = {0};
    ColiCudaTensor *t[6] = {0};
    Ink2CuChain ch = {.NS = 1, .single = 1, .rows = 876, .maxb = 8, .kvs = &kv, .ctx = &ctx,
                      .x = &stream_in, .res = &residual, .blk = &block, .a = &attn_out, .dm_y = &experts,
                      .o_csd = off, .o_cw = {off, off, off, off}, .o_qc = off, .o_rc = off, .t_wp = {t, t},
                      .t8 = t, .t_q = t, .t_r = t, .t_ag = t, .t_k = t, .t_v = t, .t_sink = t};
    m.c.head_dim = m.c.swa_hd = 128; m.c.n_kv = m.c.swa_kv = 8;
    m.c.n_heads = m.c.swa_heads = 24; m.c.d_rel = 16; m.c.hidden = 2304; m.c.conv_k = 4;
    setenv("COLI_CUDA_INK2_FUSIONS", "1", 1);
    setenv("COLI_CUDA_INK2_PREFILL_CONV_KV", "1", 1);
    setenv("COLI_INK2_ATTN_FP8_MM", "1", 1);
    setenv("GQ_EXACT", "0", 1);
    REQUIRE(!ink2cc_prompt_conv(&ch, 64));
    conv_caps = CC_INK2_L4_FUSIONS;
    REQUIRE(!ink2cc_prompt_conv(&ch, 1) && !ink2cc_prompt_conv(&ch, 8) && ink2cc_prompt_conv(&ch, 9));
    ch.single = 0; REQUIRE(!ink2cc_prompt_conv(&ch, 64)); ch.single = 1;
    ch.legacy = 1; REQUIRE(!ink2cc_prompt_conv(&ch, 64)); ch.legacy = 0;
    InkRow row = {0};
    ch.mx_rows = &row; REQUIRE(!ink2cc_prompt_conv(&ch, 64)); ch.mx_rows = NULL;
    setenv("GQ_EXACT", "1", 1); REQUIRE(!ink2cc_prompt_conv(&ch, 64)); setenv("GQ_EXACT", "0", 1);
    setenv("COLI_CUDA_INK2_PREFILL_CONV_KV", "0", 1); REQUIRE(!ink2cc_prompt_conv(&ch, 64));
    setenv("COLI_CUDA_INK2_PREFILL_CONV_KV", "1", 1);
    ch.vs_off = 876 * 1024;
    kv.bytes = 2 * ch.vs_off * sizeof(float);
    ctx.bytes = 876 * 3072 * sizeof(float);
    REQUIRE(ink2cc_prompt_kv_target(&ch, 876, 1024) == &kv);
    conv_caps |= CC_INK2_L4_PF_PROJ;
    ch.shared_tiles = decline_fp8 = 1;
    vs_expected = ch.vs_off;
    for (int local = 0; local <= 1; local++) {
        m.c.local[0] = local;
        nbank = nprep = nproj = nq8 = 0;
        REQUIRE(ink2cc_attn_pre(&ch, &m, 0, 0, !local, 876));
        REQUIRE(nbank == 2 && nprep == 1 && nproj == 1 && nq8 == 1);
    }
    decline_fp8 = nq8 = 0;
    ch.rows = 896; ch.vs_off = 896 * 1024;
    vs_expected = ch.vs_off;
    kv.bytes = 2 * ch.vs_off * sizeof(float);
    ctx.bytes = kv.bytes - 4;
    REQUIRE(ink2cc_prompt_kv_target(&ch, 876, 1024) == &kv);
    ctx.bytes = kv.bytes;
    for (int local = 0; local <= 1; local++) {
        m.c.local[0] = local;
        nbank = nprep = nproj = 0;
        REQUIRE(ink2cc_attn_pre(&ch, &m, 0, 0, !local, 876));
        REQUIRE(nbank == 2 && nprep == 1 && nproj == 1 && !nq8);
    }
    REQUIRE(ink2cc_attn_residual(&ch, &m.c, 0, 0, 876, 3, 1));
    REQUIRE(ink2cc_attn_residual(&ch, &m.c, 0, 0, 876, 3, 0));
    REQUIRE(ink2cc_join(&ch, &m, 0, 0, 876, &experts) && npost == 3);
    for (int sep = 0; sep <= 1; sep++) {
        for (int n = 2; n <= CC_MOE_FRAME_ROWS; n++) {
            tail_rows = n;
            tail_single = tail_multi = 0;
            ch.dense_p16 = 16;
            REQUIRE(!ink2cc_attn_pre(&ch, &m, 0, 0, sep, n));
            REQUIRE(tail_single == 5 && !tail_multi);
            ch.dense_p16 = 0;
            tail_single = 0;
            REQUIRE(!ink2cc_attn_pre(&ch, &m, 0, 0, sep, n));
            REQUIRE(!tail_single && tail_multi == 1);
        }
    }
    tail_rows = 0;
    puts("inkling2 prompt: padding, dispatch, packed and unpacked tails, convolution banks and residuals passed");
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
/* Run the actual public conversion and L4 conversion on identical GGUF
 * blocks. Compare the scale as well as every byte, including negative zero. */
static void check_q8_fp8(void) {
    enum { I = 256, O = 256, blocks = I * O / 32 };
    static uint8_t raw[blocks * 34], ref[I * O], got[I * O];
    Wt w = {0};
    const int saved = g_ink2_profile;
    for (int pass = 0; pass <= 32; pass++) {
        for (int b = 0; b < blocks; b++) {
            uint8_t *bk = raw + 34 * b;
            /* All half scales, sorted by magnitude so a single infinity
             * cannot mask the finite batches. Also cover all-zero blocks. */
            unsigned h = pass == 32 ? 0x8000 : ((pass << 10) | (b >> 1) | ((b & 1) << 15));
            bk[0] = (uint8_t)h; bk[1] = (uint8_t)(h >> 8);
            for (int j = 0; j < 32; j++)
                bk[2 + j] = j == 0 || b % 17 == 0 ? 0 : (uint8_t)(b * 61 + j * 13);
        }
        g_ink2_profile = Q36_GPU_NONE;
        const float a = ink2cc_af8_quant(&w, raw, ref, I, O);
        g_ink2_profile = INK2_GPU_L4;
        const float b = ink2cc_af8_quant(&w, raw, got, I, O);
        REQUIRE(!memcmp(&a, &b, sizeof a) && !memcmp(ref, got, sizeof got));
    }
    g_ink2_profile = saved;
    puts("inkling2 Q8_0 to FP8: 33 batches, scales and codes identical");
}

static void check_controller_codes(void) {
    for (int i = 0; i < 65536; i++) {
        const float v = ink2cc_h2f((uint16_t)i);
        REQUIRE(ink2cc_lg_code(v) == ink2cc_e4m3(v));
    }
    for (int i = 0; i < 126; i++) {
        const float mid = (ink2cc_e4m3_val(i) + ink2cc_e4m3_val(i + 1)) * 0.5f;
        const float values[] = {nextafterf(mid, 0.f), mid, nextafterf(mid, INFINITY)};
        for (int j = 0; j < 3; j++) {
            REQUIRE(ink2cc_lg_code(values[j]) == ink2cc_e4m3(values[j]));
            REQUIRE(ink2cc_lg_code(-values[j]) == ink2cc_e4m3(-values[j]));
        }
    }
    REQUIRE(ink2cc_lg_code(-0.f) == 0 && ink2cc_e4m3_fast(-0.f) == 128);
    puts("inkling2 controller FP8 codes match for all binary16 inputs and E4M3 rounding boundaries");
}

static void check_shared_tiles(void) {
    static CcExpert ex[24 * 128];
    static Model m;
    Cfg *c = &m.c;
    c->n_layers = 24; c->n_experts = 128; c->topk = 8; c->hidden = 2304; c->moe_inter = 1152;
    uint8_t on[24];
    int gu[24], dn[24];
    for (int i = 0; i < 24; i++) { on[i] = 1; gu[i] = 140; dn[i] = i % 2 ? 140 : 108; }
    for (size_t j = 0; j < 24 * 128; j++) ex[j].g = ex[j].u = ex[j].d = (const void *)(uintptr_t)128;
    Ink2CuChain ch = {.single = 1, .kv8 = 1, .dm_read = 1, .dm_rows = 2048, .dm_ids_dev = &ctx,
                      .dm_tabh = ex, .dm_fmt = gu, .dm_fmtd = dn, .dm_on = on};
    const int profile = g_ink2_profile, chain = g_cu_chain, caps = conv_caps;
    g_ink2_profile = INK2_GPU_L4; g_cu_chain = 1;
    conv_caps = CC_INK2_L4_FUSIONS | CC_INK2_L4_PF_DEV_ROUTE | CC_INK2_L4_PREFILL_MOE | CC_INK2_L4_PF_MOE_TILES;
    unsetenv("COLI_CUDA_INK2_SHARED_TILES");
    unsetenv("COLI_CUDA_INK2_LEGACY");
    REQUIRE(!ink2cc_shared_tiles_wanted(&ch));
    conv_caps |= CC_INK2_L4_SHARED_TILES;
    REQUIRE(ink2cc_shared_tiles_wanted(&ch));
    g_ink2_profile = Q36_GPU_NONE; REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); g_ink2_profile = INK2_GPU_L4;
    ch.kv8 = 0; REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); ch.kv8 = 1;
    setenv("COLI_CUDA_INK2_LEGACY", "1", 1); REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); unsetenv("COLI_CUDA_INK2_LEGACY");
    setenv("COLI_CUDA_BD_FLOAT", "1", 1); REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); unsetenv("COLI_CUDA_BD_FLOAT");
    setenv("COLI_CUDA_INK2_SHARED_TILES", "1", 1);
    ch.legacy = 1; REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); ch.legacy = 0;
    ch.single = 0; REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); ch.single = 1;
    g_cu_chain = 2; REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); g_cu_chain = 1;
    setenv("GQ_EXACT", "1", 1); REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); setenv("GQ_EXACT", "0", 1);
    const char *switches[] = {"COLI_CUDA_INK2_SHARED_TILES", "COLI_CUDA_INK2_PREFILL_MOE_TILES",
        "COLI_CUDA_MOE_NV4", "COLI_CUDA_BD_TILES", "COLI_CUDA_INK2_GLU_FUSE", "COLI_CUDA_INK2_Q8_GRP"};
    for (size_t i = 0; i < sizeof switches / sizeof switches[0]; i++) {
        setenv(switches[i], "0", 1); REQUIRE(!ink2cc_shared_tiles_wanted(&ch)); setenv(switches[i], "1", 1);
    }
    REQUIRE(ink2cc_shared_tiles_wanted(&ch) && ink2cc_shared_table_ok(&ch, c));
    on[23] = 0; REQUIRE(!ink2cc_shared_table_ok(&ch, c)); on[23] = 1;
    dn[19] = 0; REQUIRE(!ink2cc_shared_table_ok(&ch, c)); dn[19] = 140;
    ex[3071].host = 1; REQUIRE(!ink2cc_shared_table_ok(&ch, c)); ex[3071].host = 0;
    ex[3071].u = (const void *)(uintptr_t)129; REQUIRE(!ink2cc_shared_table_ok(&ch, c));
    ex[3071].u = ex[3071].d; REQUIRE(ink2cc_shared_table_ok(&ch, c));
    ch.dm_rows = 8; REQUIRE(!ink2cc_shared_table_ok(&ch, c));
    ch.dm_rows = 4096; REQUIRE(!ink2cc_shared_table_ok(&ch, c));
    ch.shared_tiles = 1; ch.dm_rep_g = calloc(24 * 128, sizeof(*ch.dm_rep_g));
    ink2cc_release_shared_tiles(&ch, &m); ink2cc_release_shared_tiles(&ch, &m);
    REQUIRE(shutdowns == 1 && !ch.shared_tiles && !ch.dm_rep_g && ch.dm_state == -1);
    g_ink2_profile = profile; g_cu_chain = chain; conv_caps = caps;
    unsetenv("COLI_CUDA_INK2_SHARED_TILES");
    puts("inkling2 experts: shared tile dispatch, layout and fallback passed");
}

int main(void) {
    setenv("COLI_CUDA_CHAIN_TEST", "1", 1);
    setenv("COLI_CUDA_INK2_VM_WINS", "2", 1);
    setenv("COLI_INK2_KV_FP8", "1", 1);
    setenv("COLI_CUDA_KV16", "1", 1);
    check_prompt_dispatch();
    check_reservations();
    check_host_ring();
    check_shared_tiles();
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
    check_q8_fp8();
    check_controller_codes();
    printf("inkling2 cache: 3 route layouts, 6 mirror cases and %d view ownership cases passed\n", cases);
    return 0;
}
