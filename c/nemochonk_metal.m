/* nemochonk_metal.m: NemoChonk's decode on an Apple GPU, as the library a NC_GPU_DLL=1 engine loads
 * (nemochonk.h's NcGpu): libnemochonk_metal.dylib beside the program, or NC_GPU_LIB.
 *
 * The weights the snapshot maps are the GPU's without a copy: a view a dense tensor (page-aligned, resident), the
 * small f32 tensors copied once. The routed experts too are read where the mapping holds them, a view an expert
 * made the first time it is picked (its four tensors lie in a row in the file, the layout of nc_ex1v/nc_ex2v; the
 * few split across two files copied once), so the page cache is their only cache, as on the CPU. NCM_EXVIEW=0:
 * slots of a cache of our own the CPU fills from the mapping (a clock picks the victim), as the CUDA path's.
 * A token: the blocks' kernels in order (metal/nemochonk.metal), the command buffer handed in at each MoE router,
 * whose logits the CPU reads to pick the experts, the latent and the shared expert running meanwhile; the indexer's
 * top keys picked on the GPU (the prompt's on the CPU, a wait a layer and chunk). The prompt in chunks (p_chunk). Not here (the engine's CPU or
 * nothing): the MTP head, the verify steps, the vision tower.
 *
 * NCM_PROF=1: every dispatch its own command buffer, the GPU's time by kernel at the end (slow, a profile only). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "nemochonk.h"

static const char ncm_source[] = {
#embed "metal/nemochonk.metal"
    , 0
};

/* twins of metal/nemochonk.metal's argument structs */
typedef struct { uint32_t I, O, kind, add, act; float clamp; } NcMv;
typedef struct { uint32_t n, tg0[7], I[6], O[6], kind[6], act[6]; float clamp; } NcMvm;
typedef struct { uint32_t D, nread; float eps, w0, w1, w2, r0, r1, r2, f0, f1, f2, g0, g1, g2; } NcWrrd;
typedef struct { uint32_t D; float eps, f0, f1, f2; } NcRd;
typedef struct { uint32_t n; float eps; uint32_t hasw; } NcRms;
typedef struct { uint32_t dv, nh; float eps, gmin; } NcGdp;
typedef struct { uint32_t T, H, hd, kd, sel; float sc; } NcAtt;
typedef struct { uint32_t T, IH, IHD; } NcDsa;
typedef struct { uint32_t L, I, K; float clamp; uint64_t stride; uint32_t slot[16]; float wt[16]; } NcEx;
typedef struct { uint32_t L, I, K; float clamp; uint64_t off[16]; float wt[16]; } NcExV;
typedef struct { uint32_t I, O, kind, S, act, add, ldy; float clamp; } NcMm;
typedef struct { uint32_t dv, nh, S, qw, kw, vw, gw, dw, bw; float eps, gmin; } NcGdpB;
typedef struct { uint32_t pos0, Tm, H, hd, kd, sel, topk; float sc; } NcAttB;
typedef struct { uint32_t pos0, Tm, IH, IHD; } NcDsaB;
typedef struct { uint32_t L, I, ne; float clamp; uint32_t start[13]; uint64_t off[12]; } NcExB;

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;
static id g_rs;   /* id<MTLResidencySet>: the weights' views, the slots, the state */
static id<MTLComputePipelineState> P_mv, P_mvw, P_mvm, P_wrrd, P_rdrms, P_rms, P_gdpc, P_score, P_soft, P_aout, P_ln,
    P_dkey, P_dq, P_dlog, P_dtop, P_ex1, P_ex2, P_ex1v, P_ex2v,
    P_mm, P_prd, P_pwr, P_prms, P_pgdp, P_pscore, P_psoft, P_paout, P_pln, P_pdkey, P_pdq, P_pdlog, P_pex1, P_pex2, P_pcomb;
static size_t g_page;
static float g_clamp;
static NcHost g_host;

/* a matrix on the GPU: its bytes (a view, or a copy for f32) and its scales */
typedef struct { id<MTLBuffer> qb, sb; size_t qo, so; int kind, O, I; } GW;
/* a vector of f32 copied once */
typedef struct { id<MTLBuffer> b; } GV;
typedef struct {
    GW wq, wk, wv, wog, wdec, wbeta, wo, iq, ik, iw, w1, w2, gate, down, up, sw1, sw2;
    id<MTLBuffer> att_norm, ffn_norm, sc_norm, qconv, kconv, vconv, A, dtb, onorm, iqn_w, iqn_b, ikn_w, ikn_b, bias, renorm;
    id<MTLBuffer> st, hq, hk, hv, kc, vc, ik8, iks;
    id<MTLBuffer> keep[4];   /* nc_state's copy */
    int moe;                 /* its index among the MoE blocks, -1 none */
} GB;
static GB *g_b;
static GW g_out;
static id<MTLBuffer> g_norm;
/* the token's buffers */
static id<MTLBuffer> bS, bx, bsc, bU, bq, bk, bv, bgt, bdec, bbeta, by, bao, bp, bxn, bdq, bdk, bdw, bdwq, bdlg, bsel,
    bglog, blat, bh, bacc, bsh, blog;
/* the expert slots */
static id<MTLBuffer> g_slots;
static size_t g_stride, g_w1b, g_s1b, g_w2b, g_s2b;
static int g_nslot, g_nmoe, g_clock;
static int *g_slot_of;      /* [nmoe][nexp] its slot, -1 none */
static int *g_owner;        /* [slot] moe * nexp + e, -1 free */
static uint8_t *g_ref;      /* [slot] the clock's second chance */
static long long g_hits, g_misses, g_tok;
static double g_wait_s, g_load_s, g_gpu_s;
static long long g_ncb;
static int g_exview;   /* the experts read from the mapping (the page cache their cache); NCM_EXVIEW=0 the slots */
static void **g_exv; static size_t *g_exo; static long long g_excopy;
/* the prompt's chunks (p_chunk): g_C rows a chunk, their buffers */
static int g_C;
static id<MTLBuffer> cS, cx, csc, cU, cq, ck, cv, cgt, cdec, cbeta, cy, cao, cp, cxn, cdq, cdk, cdw, cdwq, cdlg, csel, ccnt,
    cglog, clat, csh, ch, cout, cpr, cpi, cwt, cacc;
static int g_Tm;   /* cp's keys a row */
static size_t g_qkv_max, g_sh_max;

static double ncm_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* the views of the mapping: one buffer per page-aligned range, kept */
typedef struct { uintptr_t base; size_t len; void *buf; } View;
static View *g_views; static int g_nviews, g_cviews;
static id<MTLBuffer> view_of(const void *p, size_t bytes, size_t *off) {
    uintptr_t a = (uintptr_t)p, base = a & ~(uintptr_t)(g_page - 1);
    size_t len = ((a + bytes + g_page - 1) & ~(uintptr_t)(g_page - 1)) - base;
    for (int i = 0; i < g_nviews; i++)
        if (g_views[i].base <= base && base + len <= g_views[i].base + g_views[i].len) { *off = a - g_views[i].base; return (__bridge id<MTLBuffer>)g_views[i].buf; }
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) return nil;
    if (g_nviews == g_cviews) { g_cviews = g_cviews ? 2 * g_cviews : 1024; g_views = realloc(g_views, sizeof(View) * (size_t)g_cviews); }
    g_views[g_nviews++] = (View){base, len, (__bridge_retained void *)b};
    if (g_rs) { if (@available(macOS 15.0, *)) [(id<MTLResidencySet>)g_rs addAllocation:b]; }
    *off = a - base;
    return b;
}
static id<MTLBuffer> buf(size_t bytes) {
    id<MTLBuffer> b = [g_dev newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared];
    if (b) { memset(b.contents, 0, b.length); if (g_rs) { if (@available(macOS 15.0, *)) [(id<MTLResidencySet>)g_rs addAllocation:b]; } }
    return b;
}
static id<MTLBuffer> vecb(const float *p, size_t n) {
    if (!p) return nil;
    id<MTLBuffer> b = buf(n * 4); memcpy(b.contents, p, n * 4); return b;
}
static int g_bad;
static GW mat(const Mat *m) {
    GW w = {0}; w.kind = m->kind; w.O = m->O; w.I = m->I;
    if (!m->O) return w;
    if (m->kind != 4 && m->kind != 8 && m->kind != 32) { fprintf(stderr, "nemochonk metal: a matrix of kind %d, which these kernels do not read\n", m->kind); g_bad = 1; return w; }
    if (m->I % 8) { fprintf(stderr, "nemochonk metal: a matrix %d wide, not a multiple of 8\n", m->I); g_bad = 1; return w; }
    if (m->kind == 32) { w.qb = vecb(m->f, (size_t)m->O * m->I); return w; }
    const size_t qbytes = m->kind == 4 ? (size_t)m->O * m->I / 2 : (size_t)m->O * m->I;
    const size_t sn = m->kind == 4 ? (size_t)m->O * (m->I / 64) : (size_t)m->O;
    w.qb = view_of(m->q, qbytes, &w.qo);
    if ((uintptr_t)m->s % 4) { w.sb = vecb(m->s, sn); w.so = 0; }   /* (an f32 off its alignment: a copy) */
    else w.sb = view_of(m->s, sn * 4, &w.so);
    if (!w.qb || !w.sb) { fprintf(stderr, "nemochonk metal: no view of a matrix\n"); g_bad = 1; }
    return w;
}

static id<MTLCommandBuffer> g_cb;
static id<MTLComputeCommandEncoder> g_en;
static void enc_begin(void) { g_cb = [g_q commandBuffer]; g_en = [g_cb computeCommandEncoder]; }
static id<MTLCommandBuffer> enc_commit(void) {
    [g_en endEncoding]; [g_cb commit];
    id<MTLCommandBuffer> c = g_cb; g_cb = nil; g_en = nil; return c;
}
static void cb_wait(id<MTLCommandBuffer> c) {
    const double t0 = ncm_now();
    [c waitUntilCompleted];
    g_wait_s += ncm_now() - t0; g_gpu_s += c.GPUEndTime - c.GPUStartTime; g_ncb++;
    if (c.status == MTLCommandBufferStatusError) { fprintf(stderr, "nemochonk metal: the GPU failed: %s\n", c.error.localizedDescription.UTF8String); exit(1); }
}

/* NCM_PROF=1: each dispatch its own command buffer, waited for, its GPU time to its kernel's line (slow: a profile only) */
static int g_prof = -1;
static struct { const char *nm; double s; long long n; } g_pt[32];
static void prof_cut(const char *nm) {
    [g_en endEncoding]; [g_cb commit]; [g_cb waitUntilCompleted];
    const double t = g_cb.GPUEndTime - g_cb.GPUStartTime;
    int i = 0; while (i < 31 && g_pt[i].nm && strcmp(g_pt[i].nm, nm)) i++;
    g_pt[i].nm = nm; g_pt[i].s += t; g_pt[i].n++;
    enc_begin();
}
#define PCUT(nm) do { if (g_prof) { prof_cut(nm); e = g_en; } } while (0)

/* y = W x; flags 1 adds to y, 2 relu2c on the result */
static void mv(const GW *w, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo, int flags) {
    id<MTLComputeCommandEncoder> e = g_en;
    static int wide = -1; if (wide < 0) wide = !(getenv("NCM_WIDE") && !atoi(getenv("NCM_WIDE")));
    const int wd = wide && ((w->kind == 4 && w->I % 1024 == 0) || (w->kind == 8 && w->I % 512 == 0));
    [e setComputePipelineState:wd ? P_mvw : P_mv];
    [e setBuffer:w->qb offset:w->qo atIndex:0];
    [e setBuffer:w->sb ? w->sb : w->qb offset:w->sb ? w->so : 0 atIndex:1];
    [e setBuffer:x offset:xo atIndex:2]; [e setBuffer:y offset:yo atIndex:3];
    NcMv a = {(uint32_t)w->I, (uint32_t)w->O, (uint32_t)w->kind, (uint32_t)(flags & 1), (uint32_t)(flags >> 1 & 1), g_clamp};
    [e setBytes:&a length:sizeof a atIndex:4];
    if (wd) [e dispatchThreadgroups:MTLSizeMake(((size_t)w->O + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    else [e dispatchThreadgroups:MTLSizeMake(((size_t)w->O + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT(w->O > 100000 ? "head" : w->kind == 4 ? "mv4" : w->kind == 8 ? "mv8" : "mv32");
}
static void rdrms(const NcModel *m, const float f[NS], id<MTLBuffer> w, id<MTLBuffer> out) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_rdrms];
    [e setBuffer:bS offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2];
    NcRd a = {(uint32_t)m->dim, m->eps, f[0], f[1], f[2]};
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    PCUT("rdrms");
}
static void rmsk(id<MTLBuffer> x, id<MTLBuffer> w, int n, float eps) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_rms];
    [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:w ? w : x offset:0 atIndex:1];
    NcRms a = {(uint32_t)n, eps, w != nil};
    [e setBytes:&a length:sizeof a atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 1024 ? 256 : 1024, 1, 1)];
    PCUT("rms");
}
/* products of one dispatch: each its matrix, input, output (at an offset) and relu2c or not */
typedef struct { const GW *w; id<MTLBuffer> x, y; size_t yo; int act; } Seg;
static void mvm(const Seg *g, int n) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_mvm];
    NcMvm a = {0}; a.n = (uint32_t)n; a.clamp = g_clamp;
    uint32_t tg = 0;
    for (int i = 0; i < 6; i++) {
        const Seg *q = &g[i < n ? i : 0];
        [e setBuffer:q->w->qb offset:q->w->qo atIndex:(NSUInteger)i];
        [e setBuffer:q->w->sb ? q->w->sb : q->w->qb offset:q->w->sb ? q->w->so : 0 atIndex:(NSUInteger)(6 + i)];
        [e setBuffer:q->y offset:q->yo atIndex:(NSUInteger)(12 + i)];
        [e setBuffer:q->x offset:0 atIndex:(NSUInteger)(18 + i)];
        if (i >= n) continue;
        a.tg0[i] = tg; a.I[i] = (uint32_t)q->w->I; a.O[i] = (uint32_t)q->w->O; a.kind[i] = (uint32_t)q->w->kind; a.act[i] = (uint32_t)q->act;
        tg += (uint32_t)(q->w->O + 7) / 8;
    }
    a.tg0[n] = tg;
    [e setBytes:&a length:sizeof a atIndex:24];
    [e dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("mvm");
}
/* the wide residual's write from U, then nread (0-2) of the next reads, RMS-normed */
static void wrrd(const NcModel *m, const float w[NS], const float r[NS], int nread, const float *f1, id<MTLBuffer> n1,
                 id<MTLBuffer> o1, const float *f2, id<MTLBuffer> n2, id<MTLBuffer> o2) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_wrrd];
    static const float z[NS] = {0};
    if (!f1) f1 = z;
    if (!f2) f2 = z;
    NcWrrd a = {(uint32_t)m->dim, (uint32_t)nread, m->eps, w[0], w[1], w[2], r[0], r[1], r[2], f1[0], f1[1], f1[2], f2[0], f2[1], f2[2]};
    [e setBuffer:bS offset:0 atIndex:0]; [e setBuffer:bU offset:0 atIndex:1];
    [e setBuffer:o1 ? o1 : bx offset:0 atIndex:2]; [e setBuffer:n1 ? n1 : g_norm offset:0 atIndex:3];
    [e setBuffer:o2 ? o2 : bsc offset:0 atIndex:4]; [e setBuffer:n2 ? n2 : g_norm offset:0 atIndex:5];
    [e setBytes:&a length:sizeof a atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    PCUT("wrrd");
}

static void gdp(const NcModel *m, const Block *B, GB *G) {
    const Seg g[6] = {{&G->wq, bx, bq, 0, 0}, {&G->wk, bx, bk, 0, 0}, {&G->wv, bx, bv, 0, 0},
                      {&G->wog, bx, bgt, 0, 0}, {&G->wdec, bx, bdec, 0, 0}, {&G->wbeta, bx, bbeta, 0, 0}};
    mvm(g, 6);
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_gdpc];
    id<MTLBuffer> bs[18] = {bq, bk, bv, bgt, bdec, bbeta, G->A, G->dtb, G->onorm, G->st, by, nil,
                            G->hq, G->hk, G->hv, G->qconv, G->kconv, G->vconv};
    for (int i = 0; i < 18; i++) if (i != 11) [e setBuffer:bs[i] offset:0 atIndex:(NSUInteger)i];
    NcGdp a = {(uint32_t)m->gdv, (uint32_t)m->gnh, m->eps, m->gmin};
    [e setBytes:&a length:sizeof a atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake((size_t)m->gH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    PCUT("gdpc");
    mv(&G->wo, by, 0, bU, 0, 0);
}

static float *g_lgtmp;
static FILE *g_dump;   /* NCM_DUMP: the residual after each block of the token at NCM_DUMP_POS (0), a check against the CPU */
/* the indexer's top keys of T on the CPU, as nemochonk.c's dsa_select picks them: the count */
static int dsa_pick(const NcModel *m, const float *lg, int T, int *sel) {
    memcpy(g_lgtmp, lg, (size_t)T * 4);
    float *cp = g_lgtmp;
    int lo = 0, hi = T - 1; const int kth = m->dsa_topk - 1;
    while (lo < hi) {
        const float piv = cp[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j) { while (cp[i] > piv) i++; while (cp[j] < piv) j--; if (i <= j) { float t2 = cp[i]; cp[i] = cp[j]; cp[j] = t2; i++; j--; } }
        if (kth <= j) hi = j; else if (kth >= i) lo = i; else break;
    }
    const float thr = cp[kth];
    int n = 0; for (int t = 0; t < T && n < m->dsa_topk; t++) if (lg[t] > thr) sel[n++] = t;
    for (int t = 0; t < T && n < m->dsa_topk; t++) if (lg[t] == thr) sel[n++] = t;
    return n;
}
static void attn(const NcModel *m, const Block *B, GB *G) {
    const int kd = B->wk.O, T0 = m->pos + 1;
    if (G->ik8) {   /* the indexer's query reads the input LayerNorm-ed */
        id<MTLComputeCommandEncoder> e = g_en;
        [e setComputePipelineState:P_ln];
        [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:G->iqn_w offset:0 atIndex:1]; [e setBuffer:G->iqn_b offset:0 atIndex:2]; [e setBuffer:bxn offset:0 atIndex:3];
        uint32_t D = (uint32_t)m->dim; [e setBytes:&D length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        PCUT("ln");
    }
    const Seg g[6] = {{&G->wq, bx, bq, 0, 0}, {&G->wk, bx, G->kc, (size_t)m->pos * kd * 4, 0}, {&G->wv, bx, G->vc, (size_t)m->pos * kd * 4, 0},
                      {&G->iq, bxn, bdq, 0, 0}, {&G->ik, bx, bdk, 0, 0}, {&G->iw, bx, bdw, 0, 0}};
    mvm(g, G->ik8 ? 6 : 3);
    int T = T0, use_sel = 0;
    if (G->ik8) {
        const int IH = m->dsa_nh, IHD = m->dsa_hd;
        id<MTLComputeCommandEncoder> e = g_en;
        [e setComputePipelineState:P_dkey];
        [e setBuffer:bdk offset:0 atIndex:0]; [e setBuffer:G->ikn_w offset:0 atIndex:1]; [e setBuffer:G->ikn_b offset:0 atIndex:2];
        [e setBuffer:G->ik8 offset:0 atIndex:3]; [e setBuffer:G->iks offset:0 atIndex:4];
        uint32_t pos = (uint32_t)m->pos; [e setBytes:&pos length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake((size_t)IHD, 1, 1)];
        PCUT("dkey");
        if (T0 > m->dsa_topk) {
            NcDsa a = {(uint32_t)T0, (uint32_t)IH, (uint32_t)IHD};
            [e setComputePipelineState:P_dq];
            [e setBuffer:bdq offset:0 atIndex:0]; [e setBuffer:bdw offset:0 atIndex:1]; [e setBuffer:bdwq offset:0 atIndex:2];
            [e setBytes:&a length:sizeof a atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake((size_t)IH * 32, 1, 1)];
            PCUT("dq");
            [e setComputePipelineState:P_dlog];
            [e setBuffer:bdq offset:0 atIndex:0]; [e setBuffer:bdwq offset:0 atIndex:1]; [e setBuffer:G->ik8 offset:0 atIndex:2];
            [e setBuffer:G->iks offset:0 atIndex:3]; [e setBuffer:bdlg offset:0 atIndex:4]; [e setBytes:&a length:sizeof a atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(((size_t)T0 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PCUT("dlog");
            /* the picks on the GPU, the CPU's dsa_pick's (no wait; T0 > top: the top's count) */
            [e setComputePipelineState:P_dtop];
            [e setBuffer:bdlg offset:0 atIndex:0]; [e setBuffer:bsel offset:0 atIndex:1];
            const uint32_t TK[2] = {(uint32_t)T0, (uint32_t)m->dsa_topk}; [e setBytes:TK length:sizeof TK atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            PCUT("dtop");
            T = m->dsa_topk;
            use_sel = 1;
        }
    }
    id<MTLComputeCommandEncoder> e = g_en;
    NcAtt a = {(uint32_t)T, (uint32_t)m->nh, (uint32_t)m->hd, (uint32_t)kd, (uint32_t)use_sel, 1.f / sqrtf((float)m->hd)};
    [e setComputePipelineState:P_score];
    [e setBuffer:bq offset:0 atIndex:0]; [e setBuffer:G->kc offset:0 atIndex:1]; [e setBuffer:bsel offset:0 atIndex:2]; [e setBuffer:bp offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)T + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("score");
    [e setComputePipelineState:P_soft];
    [e setBuffer:bp offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((size_t)m->nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    PCUT("soft");
    [e setComputePipelineState:P_aout];
    [e setBuffer:bp offset:0 atIndex:0]; [e setBuffer:G->vc offset:0 atIndex:1]; [e setBuffer:bsel offset:0 atIndex:2]; [e setBuffer:bao offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4];
    [e dispatchThreads:MTLSizeMake((size_t)m->nh * m->hd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("aout");
    mv(&G->wo, bao, 0, bU, 0, 0);
}

/* the expert's slot: a hit, or the clock's victim, loaded */
static void slot_copy(uint8_t *d, const Expert *X) {
    memcpy(d, X->w1, g_w1b); memcpy(d + g_w1b, X->s1, g_s1b);
    memcpy(d + g_w1b + g_s1b, X->w2, g_w2b); memcpy(d + g_w1b + g_s1b + g_w2b, X->s2, g_s2b);
}
static void slot_load(const NcModel *m, int s, const Expert *X) { slot_copy((uint8_t *)g_slots.contents + (size_t)s * g_stride, X); }
static int slot_victim(const int *keep, int nk) {
    for (;;) {
        const int s = g_clock; g_clock = (g_clock + 1) % g_nslot;
        int kept = 0; for (int i = 0; i < nk; i++) kept |= keep[i] == s;
        if (kept) continue;
        if (g_ref[s]) { g_ref[s] = 0; continue; }
        return s;
    }
}
/* the router's top K of its logits (sigmoid, the bias picks, the sigmoid weighs): ids, weights, their sum */
static void route(const NcModel *m, const Block *B, const float *lg0, int *ids, float *w, float *sum) {
    const int E = m->nexp, K = m->topk;
    float lg[1024], key[1024]; *sum = 0;
    for (int e = 0; e < E; e++) { lg[e] = 1.f / (1.f + expf(-lg0[e])); key[e] = (m->rb_logit ? lg0[e] : lg[e]) + B->bias[e]; }
    for (int k = 0; k < K; k++) {
        int bi = -1; for (int e = 0; e < E; e++) if (key[e] > -INFINITY && (bi < 0 || key[e] > key[bi])) bi = e;
        ids[k] = bi; w[k] = lg[bi]; *sum += w[k]; key[bi] = -INFINITY;
    }
}
/* expert e's view (made the first time it is picked, kept) and the offset of its w1 in it */
static id<MTLBuffer> exview(const NcModel *m, const Block *B, const GB *G, int e, uint64_t *off) {
    const size_t ix = (size_t)G->moe * m->nexp + e;
    if (!g_exv[ix]) {
        g_misses++;
        const Expert *X = &B->ex[e];
        const uint8_t *p = X->w1; uintptr_t base = (uintptr_t)p & ~(uintptr_t)(g_page - 1);
        id<MTLBuffer> b;
        if (X->s1 == X->w1 + g_w1b && X->w2 == X->s1 + g_s1b && X->s2 == X->w2 + g_w2b) {   /* a slot's layout */
            size_t len = (((uintptr_t)p + g_stride + g_page - 1) & ~(uintptr_t)(g_page - 1)) - base;
            b = [g_dev newBufferWithBytesNoCopy:(void *)base length:len options:MTLResourceStorageModeShared deallocator:nil];
            g_exo[ix] = (uintptr_t)p - base;
        } else {   /* its tensors apart (two files): a copy in that layout, once */
            b = [g_dev newBufferWithLength:g_stride options:MTLResourceStorageModeShared];
            if (b) slot_copy((uint8_t *)b.contents, X);
            g_exo[ix] = 0; g_excopy++;
        }
        if (!b) { fprintf(stderr, "nemochonk metal: no view of an expert\n"); exit(1); }
        g_exv[ix] = (__bridge_retained void *)b;
    } else g_hits++;
    *off = g_exo[ix];
    return (__bridge id<MTLBuffer>)g_exv[ix];
}
static void moe(const NcModel *m, const Block *B, GB *G) {
    const int E = m->nexp, K = m->topk, L = m->lat, I = m->einter;
    const Seg g[3] = {{&G->gate, bsc, bglog, 0, 0}, {&G->down, bsc, blat, 0, 0}, {&G->sw1, bx, bsh, 0, 1}};
    mvm(g, 3);
    id<MTLCommandBuffer> c1 = enc_commit();
    /* while the CPU waits and picks: the shared expert's second product (its output in U, the up projection adds) */
    enc_begin();
    mv(&G->sw2, bsh, 0, bU, 0, 0);
    enc_commit();
    cb_wait(c1);
    float w[64], sum; int ids[64];
    route(m, B, (const float *)bglog.contents, ids, w, &sum);
    if (g_exview) {   /* the experts where the mapping holds them: a view an expert, made once, kept */
        NcExV v = {(uint32_t)L, (uint32_t)I, (uint32_t)K, m->clamp, {0}, {0}};
        id<MTLBuffer> eb[16];
        for (int k = 0; k < K; k++) {
            v.wt[k] = w[k] / sum * m->rscale;
            eb[k] = exview(m, B, G, ids[k], &v.off[k]);
        }
        enc_begin();
        id<MTLComputeCommandEncoder> e = g_en;
        [e setComputePipelineState:P_ex1v];
        [e setBuffer:blat offset:0 atIndex:1]; [e setBuffer:bh offset:0 atIndex:2]; [e setBytes:&v length:sizeof v atIndex:3];
        for (int k = 0; k < 12; k++) [e setBuffer:eb[k < K ? k : 0] offset:0 atIndex:(NSUInteger)(4 + k)];
        [e dispatchThreadgroups:MTLSizeMake(((size_t)I + 7) / 8, (size_t)K, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PCUT("ex1v");
        [e setComputePipelineState:P_ex2v];
        [e setBuffer:bh offset:0 atIndex:1]; [e setBuffer:bacc offset:0 atIndex:2]; [e setBytes:&v length:sizeof v atIndex:3];
        for (int k = 0; k < 12; k++) [e setBuffer:eb[k < K ? k : 0] offset:0 atIndex:(NSUInteger)(4 + k)];
        [e dispatchThreadgroups:MTLSizeMake(((size_t)L + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PCUT("ex2v");
        rmsk(bacc, G->renorm, L, m->eps);
        mv(&G->up, bacc, 0, bU, 0, 1);
        return;
    }
    NcEx a = {(uint32_t)L, (uint32_t)I, (uint32_t)K, m->clamp, g_stride, {0}, {0}};
    int miss[64], nmiss = 0, keep[64];
    for (int k = 0; k < K; k++) {
        a.wt[k] = w[k] / sum * m->rscale;
        int *so = &g_slot_of[(size_t)G->moe * E + ids[k]];
        if (*so >= 0) { g_hits++; g_ref[*so] = 1; keep[k] = *so; }
        else { g_misses++; keep[k] = -1; miss[nmiss++] = k; }
    }
    for (int j = 0; j < nmiss; j++) {
        const int k = miss[j], s = slot_victim(keep, K);
        if (g_owner[s] >= 0) g_slot_of[g_owner[s]] = -1;
        g_owner[s] = G->moe * E + ids[k]; g_slot_of[(size_t)G->moe * E + ids[k]] = s; g_ref[s] = 1; keep[k] = s;
    }
    if (nmiss) {   /* the missing experts from the mapping, in parallel (the page cache, or the disk) */
        const double t0 = ncm_now();
        int ls[64]; const Expert *lx[64];
        for (int j = 0; j < nmiss; j++) { ls[j] = keep[miss[j]]; lx[j] = &B->ex[ids[miss[j]]]; }
        int *lsp = ls; const Expert **lxp = lx;
        dispatch_apply((size_t)nmiss, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
            slot_load(m, lsp[j], lxp[j]);
        });
        g_load_s += ncm_now() - t0;
    }
    for (int k = 0; k < K; k++) a.slot[k] = (uint32_t)keep[k];
    enc_begin();
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_ex1];
    [e setBuffer:g_slots offset:0 atIndex:0]; [e setBuffer:blat offset:0 atIndex:1]; [e setBuffer:bh offset:0 atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)I + 7) / 8, (size_t)K, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT(nmiss ? "ex1miss" : "ex1hit");
    [e setComputePipelineState:P_ex2];
    [e setBuffer:g_slots offset:0 atIndex:0]; [e setBuffer:bh offset:0 atIndex:1]; [e setBuffer:bacc offset:0 atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)L + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("ex2");
    rmsk(bacc, G->renorm, L, m->eps);
    mv(&G->up, bacc, 0, bU, 0, 1);
}

static void topk(const float *lg, int V, int k, int *ids, float *vals) {
    for (int j = 0; j < k; j++) {
        int b = -1;
        for (int v = 0; v < V; v++) {
            if (b >= 0 && !(lg[v] > lg[b])) continue;
            int seen = 0; for (int i = 0; i < j; i++) seen |= ids[i] == v;
            if (!seen) b = v;
        }
        ids[j] = b; vals[j] = lg[b];
    }
}

/* a token through the blocks; the head when k > 0 */
static void step(NcModel *m, int tok, float *logits, int k, int *top_ids, float *top_vals) {
    const int D = m->dim;
    float *S = (float *)bS.contents;
    nc_embed_row(m, tok, m->pos, S);
    for (int s = 1; s < NS; s++) memcpy(S + (size_t)s * D, S, (size_t)D * 4);
    enc_begin();
    const int head = k > 0 || logits;
    rdrms(m, m->b[0].rd_att, g_b[0].att_norm, bx);
    if (m->b[0].ffn == 'E') rdrms(m, m->b[0].rd_sc, g_b[0].sc_norm, bsc);
    for (int bi = 0; bi < m->nb; bi++) {
        const Block *B = &m->b[bi]; GB *G = &g_b[bi];
        /* the reads after this block's last write: the next block's (its attention's, a MoE's shortcut), or the head's */
        int nr = 0; const float *f1 = NULL, *f2 = NULL; id<MTLBuffer> n1 = nil, n2 = nil;
        if (bi + 1 < m->nb) {
            const Block *N = &m->b[bi + 1];
            nr = 1; f1 = N->rd_att; n1 = g_b[bi + 1].att_norm;
            if (N->ffn == 'E') { nr = 2; f2 = N->rd_sc; n2 = g_b[bi + 1].sc_norm; }
        } else if (head) { nr = 1; f1 = m->rd_out; n1 = g_norm; }
        if (B->mixer == 'M') gdp(m, B, G); else attn(m, B, G);
        if (!B->ffn) { wrrd(m, B->wr_att, B->rt_att, nr, f1, n1, bx, f2, n2, bsc); continue; }
        wrrd(m, B->wr_att, B->rt_att, 1, B->rd_ffn, G->ffn_norm, bx, NULL, nil, nil);
        if (B->ffn == '-') { mv(&G->w1, bx, 0, bsh, 0, 2); mv(&G->w2, bsh, 0, bU, 0, 0); }
        else moe(m, B, G);
        wrrd(m, B->wr_ffn, B->rt_ffn, nr, f1, n1, bx, f2, n2, bsc);
        if (g_dump && m->pos == (getenv("NCM_DUMP_POS") ? atoi(getenv("NCM_DUMP_POS")) : 0)) { cb_wait(enc_commit()); fwrite(bS.contents, 4, (size_t)NS * D, g_dump); fflush(g_dump); enc_begin(); }
    }
    if (head) mv(&g_out, bx, 0, blog, 0, 0);
    cb_wait(enc_commit());
    m->pos++; g_tok++;
    if (logits) memcpy(logits, blog.contents, (size_t)m->out.O * 4);
    if (k > 0) topk((const float *)blog.contents, m->out.O, k, top_ids, top_vals);
}

static id<MTLComputePipelineState> pipe_of(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) { fprintf(stderr, "nemochonk metal: no pipeline %s\n", name); g_bad = 1; }
    return p;
}

static int ncm_init(NcModel *m, double cache_gb) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "nemochonk metal: no Metal device\n"); return 1; }
        if (m->hd % 8 || m->hd > 256 || m->gdk != 128 || m->gnh > 4 || m->gdv > 256 || m->topk > 16 || m->nexp > 1024 ||
            m->lat % 8 || m->einter % 8 || (m->dsa_hd && (m->dsa_hd > 1024 || m->dsa_nh > 32))) {
            fprintf(stderr, "nemochonk metal: shapes these kernels do not take\n"); return 1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:ncm_source] options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "nemochonk metal: the kernels do not build: %s\n", err.localizedDescription.UTF8String); return 1; }
        P_mv = pipe_of(lib, "nc_mv"); P_mvw = pipe_of(lib, "nc_mv_wide"); P_mvm = pipe_of(lib, "nc_mvm"); P_wrrd = pipe_of(lib, "nc_wrrd");
        P_rdrms = pipe_of(lib, "nc_rdrms"); P_rms = pipe_of(lib, "nc_rms");
        P_gdpc = pipe_of(lib, "nc_gdpc");
        P_score = pipe_of(lib, "nc_att_score"); P_soft = pipe_of(lib, "nc_att_soft"); P_aout = pipe_of(lib, "nc_att_out");
        P_ln = pipe_of(lib, "nc_ln"); P_dkey = pipe_of(lib, "nc_dsa_key"); P_dq = pipe_of(lib, "nc_dsa_q"); P_dlog = pipe_of(lib, "nc_dsa_logit"); P_dtop = pipe_of(lib, "nc_dsa_top");
        P_ex1 = pipe_of(lib, "nc_ex1"); P_ex2 = pipe_of(lib, "nc_ex2");
        P_ex1v = pipe_of(lib, "nc_ex1v"); P_ex2v = pipe_of(lib, "nc_ex2v");
        P_mm = pipe_of(lib, "nc_mm"); P_prd = pipe_of(lib, "nc_pf_rdrms"); P_pwr = pipe_of(lib, "nc_pf_wrrd"); P_prms = pipe_of(lib, "nc_pf_rms");
        P_pgdp = pipe_of(lib, "nc_pf_gdp"); P_pscore = pipe_of(lib, "nc_pf_score"); P_psoft = pipe_of(lib, "nc_pf_soft"); P_paout = pipe_of(lib, "nc_pf_aout");
        P_pln = pipe_of(lib, "nc_pf_ln"); P_pdkey = pipe_of(lib, "nc_pf_dkey"); P_pdq = pipe_of(lib, "nc_pf_dq"); P_pdlog = pipe_of(lib, "nc_pf_dlog");
        P_pex1 = pipe_of(lib, "nc_pf_ex1"); P_pex2 = pipe_of(lib, "nc_pf_ex2"); P_pcomb = pipe_of(lib, "nc_pf_comb");
        g_clamp = m->clamp;
        if (g_bad) return 1;
        if (P_rdrms.maxTotalThreadsPerThreadgroup < 1024 || P_wrrd.maxTotalThreadsPerThreadgroup < 1024 || P_soft.maxTotalThreadsPerThreadgroup < 1024 || P_dtop.maxTotalThreadsPerThreadgroup < 1024 || P_ln.maxTotalThreadsPerThreadgroup < 1024) {
            fprintf(stderr, "nemochonk metal: threadgroups of 1024 not possible\n"); return 1;
        }
        g_q = [g_dev newCommandQueue];
        g_page = (size_t)getpagesize();
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            d.initialCapacity = 4096;
            id<MTLResidencySet> set = [g_dev newResidencySetWithDescriptor:d error:&err];
            if (set) { [g_q addResidencySet:set]; g_rs = set; }
        }
        const double t0 = ncm_now();
        const int D = m->dim, ctx = m->ctx;
        g_b = calloc((size_t)m->nb, sizeof(GB));
        size_t sh_max = 0, qkv_max = 0;
        for (int bi = 0; bi < m->nb; bi++) {
            const Block *B = &m->b[bi]; GB *G = &g_b[bi];
            G->moe = -1;
            G->att_norm = vecb(B->att_norm, (size_t)D);
            if (B->mixer == 'M') {
                G->wq = mat(&B->wq); G->wk = mat(&B->wk); G->wv = mat(&B->wv); G->wog = mat(&B->wog);
                G->wdec = mat(&B->wdec); G->wbeta = mat(&B->wbeta); G->wo = mat(&B->wo);
                G->qconv = vecb(B->qconv, (size_t)B->wq.O * 4); G->kconv = vecb(B->kconv, (size_t)B->wk.O * 4); G->vconv = vecb(B->vconv, (size_t)B->wv.O * 4);
                G->A = vecb(B->A, (size_t)m->gH); G->dtb = vecb(B->dtb, (size_t)m->gH); G->onorm = vecb(B->onorm, (size_t)m->gH * m->gdv);
                G->hq = buf((size_t)B->wq.O * 12); G->hk = buf((size_t)B->wk.O * 12); G->hv = buf((size_t)B->wv.O * 12);
                G->st = buf((size_t)m->gH * m->gdv * m->gdk * 4);
                qkv_max = fmax(qkv_max, fmax(B->wq.O, fmax(B->wk.O, fmax(B->wv.O, B->wog.O))));
            } else {
                G->wq = mat(&B->wq); G->wk = mat(&B->wk); G->wv = mat(&B->wv); G->wo = mat(&B->wo);
                G->kc = buf((size_t)ctx * B->wk.O * 4); G->vc = buf((size_t)ctx * B->wv.O * 4);
                qkv_max = fmax(qkv_max, B->wq.O);
                if (B->ik8) {
                    G->iq = mat(&B->iq); G->ik = mat(&B->ik); G->iw = mat(&B->iw);
                    G->iqn_w = vecb(B->iqn_w, (size_t)D); G->iqn_b = vecb(B->iqn_b, (size_t)D);
                    G->ikn_w = vecb(B->ikn_w, (size_t)m->dsa_hd); G->ikn_b = vecb(B->ikn_b, (size_t)m->dsa_hd);
                    G->ik8 = buf((size_t)ctx * m->dsa_hd * 4); G->iks = buf((size_t)ctx * 4);
                }
            }
            if (!B->ffn) continue;
            G->ffn_norm = vecb(B->ffn_norm, (size_t)D);
            if (B->ffn == '-') { G->w1 = mat(&B->w1); G->w2 = mat(&B->w2); sh_max = fmax(sh_max, B->w1.O); continue; }
            G->sc_norm = vecb(B->sc_norm, (size_t)D);
            G->gate = mat(&B->gate); G->down = mat(&B->down); G->up = mat(&B->up); G->sw1 = mat(&B->sw1); G->sw2 = mat(&B->sw2);
            G->renorm = vecb(B->renorm, (size_t)m->lat);
            sh_max = fmax(sh_max, B->sw1.O);
            G->moe = g_nmoe++;
            if (!B->ex[0].s1) { fprintf(stderr, "nemochonk metal: a GGUF's experts, which these kernels do not read\n"); g_bad = 1; }
        }
        g_out = mat(&m->out); g_norm = vecb(m->norm, (size_t)D);
        if (g_bad) return 1;
        bS = buf((size_t)NS * D * 4); bx = buf((size_t)D * 4); bsc = buf((size_t)D * 4); bU = buf((size_t)D * 4);
        bq = buf(qkv_max * 4); bk = buf(qkv_max * 4); bv = buf(qkv_max * 4); bgt = buf(qkv_max * 4);
        bdec = buf(256 * 4); bbeta = buf(1024 * 4); by = buf((size_t)m->gH * m->gdv * 4);
        bao = buf((size_t)m->nh * m->hd * 4); bp = buf((size_t)m->nh * ctx * 4);
        bxn = buf((size_t)D * 4); bdq = buf((size_t)(m->dsa_nh + 1) * (m->dsa_hd + 1) * 4); bdk = buf((size_t)(m->dsa_hd + 1) * 4);
        bdw = buf(64 * 4); bdwq = buf(64 * 4); bdlg = buf((size_t)ctx * 4); bsel = buf((size_t)ctx * 4);
        bglog = buf((size_t)m->nexp * 4); blat = buf((size_t)m->lat * 4); bh = buf((size_t)m->topk * m->einter * 4);
        bacc = buf((size_t)m->lat * 4); bsh = buf(sh_max * 4); blog = buf((size_t)m->out.O * 4);
        g_lgtmp = malloc((size_t)ctx * 4);
        /* the prompt's chunks: NCM_CHUNK rows (2048; 0 a token at a time). Large: a chunk reads each expert it picks
         * once, and a prompt's chunk picks most of them (2656 rows on a 24 GB Mac: 60 s in one chunk, 86 s in 1024s,
         * 172 s in 256s, 506 s a token at a time). Their buffers made for a prompt and freed after it (the page cache's) */
        g_C = getenv("NCM_CHUNK") ? atoi(getenv("NCM_CHUNK")) : 2048;
        if (g_C > ctx) g_C = ctx;
        g_qkv_max = qkv_max; g_sh_max = sh_max;
        g_prof = getenv("NCM_PROF") && atoi(getenv("NCM_PROF"));
        if (getenv("NCM_DUMP")) g_dump = fopen(getenv("NCM_DUMP"), "wb");
        /* the slots: --cache-gb, else what the GPU's working set leaves (the views, the state) less 2 GB, in one buffer */
        const int L = m->lat, I = m->einter;
        g_w1b = (size_t)I * L / 2; g_s1b = (size_t)I * L / 32; g_w2b = (size_t)L * I / 2; g_s2b = (size_t)L * I / 32;
        g_stride = (g_w1b + g_s1b + g_w2b + g_s2b + 255) & ~(size_t)255;
        size_t used = 0; for (int i = 0; i < g_nviews; i++) used += g_views[i].len;
        used += (size_t)ctx * 4 * (size_t)(2 * 256 + 160) * 8;
        double gb = cache_gb > 0 ? cache_gb : ((double)g_dev.recommendedMaxWorkingSetSize - (double)used) / 1e9 - 2.0;
        const char *ev = getenv("NCM_CACHE_GB"); if (ev) gb = atof(ev);
        g_exview = !(getenv("NCM_EXVIEW") && !atoi(getenv("NCM_EXVIEW")));
        if (g_exview) {
            g_stride = g_w1b + g_s1b + g_w2b + g_s2b;
            g_exv = calloc((size_t)g_nmoe * m->nexp, sizeof(void *)); g_exo = calloc((size_t)g_nmoe * m->nexp, sizeof(size_t));
            if (g_rs) { if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_rs commit]; [(id<MTLResidencySet>)g_rs requestResidency]; } }
            fprintf(stderr, "nemochonk metal: %s, %d views (%.2f GB of weights), the experts read from the mapping, ready in %.1f s\n",
                    g_dev.name.UTF8String, g_nviews, used / 1e9, ncm_now() - t0);
            return 0;
        }
        size_t want = (size_t)(gb * 1e9);
        if (want > g_dev.maxBufferLength) want = g_dev.maxBufferLength;
        g_nslot = (int)(want / g_stride);
        const int all = g_nmoe * m->nexp;
        if (g_nslot > all) g_nslot = all;
        if (g_nslot < 4 * m->topk) { fprintf(stderr, "nemochonk metal: room for %d experts only\n", g_nslot); return 1; }
        g_slots = [g_dev newBufferWithLength:(size_t)g_nslot * g_stride options:MTLResourceStorageModeShared];
        if (!g_slots) { fprintf(stderr, "nemochonk metal: no %.1f GB for the experts\n", (double)g_nslot * g_stride / 1e9); return 1; }
        if (g_rs) { if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_rs addAllocation:g_slots]; [(id<MTLResidencySet>)g_rs commit]; [(id<MTLResidencySet>)g_rs requestResidency]; } }
        g_slot_of = malloc(sizeof(int) * (size_t)all); for (int i = 0; i < all; i++) g_slot_of[i] = -1;
        g_owner = malloc(sizeof(int) * (size_t)g_nslot); for (int i = 0; i < g_nslot; i++) g_owner[i] = -1;
        g_ref = calloc((size_t)g_nslot, 1);
        fprintf(stderr, "nemochonk metal: %s, %d views (%.2f GB of weights), %d expert slots of %d (%.1f GB), ready in %.1f s\n",
                g_dev.name.UTF8String, g_nviews, used / 1e9 - (double)ctx * 4 * (2 * 256 + 160) * 8 / 1e9, g_nslot, all,
                (double)g_nslot * g_stride / 1e9, ncm_now() - t0);
    }
    return 0;
}

static void ncm_forward(NcModel *m, int tok, float *logits, int k, int *ids, float *vals) {
    @autoreleasepool { step(m, tok, logits, k, ids, vals); }
}
static void ncm_stats(char *out, int n) {
    for (int i = 0; i < 32 && g_pt[i].nm; i++) fprintf(stderr, "nemochonk metal prof: %-8s %8.3f s %8lld dispatches %8.1f us each\n", g_pt[i].nm, g_pt[i].s, g_pt[i].n, 1e6 * g_pt[i].s / g_pt[i].n);
    snprintf(out, n, "experts: %lld hits, %lld misses (%.1f%% hit), %lld tokens, %.2f s waiting for the GPU (%.2f s its work, %lld waits), %.2f s loading experts",
             g_hits, g_misses, g_hits + g_misses ? 100.0 * g_hits / (g_hits + g_misses) : 0.0, g_tok, g_wait_s, g_gpu_s, g_ncb, g_load_s);
}
static void ncm_forward_t(NcModel *m, const int *toks, int t, int k, int *ids, float *vals, int save) {
    (void)save;
    for (int i = 0; i < t; i++) ncm_forward(m, toks[i], NULL, k, ids + (size_t)i * k, vals + (size_t)i * k);
}
static void ncm_keep(NcModel *m, int n) { (void)m; (void)n; }
static int ncm_mtp(NcModel *m, const int *toks, int t, int pos0) { (void)m; (void)toks; (void)t; (void)pos0; return -1; }
static void ncm_state(NcModel *m, int op) {
    for (int bi = 0; bi < m->nb; bi++) {
        GB *G = &g_b[bi];
        if (m->b[bi].mixer != 'M') continue;
        id<MTLBuffer> a[4] = {G->st, G->hq, G->hk, G->hv};
        for (int j = 0; j < 4; j++) {
            if (op == 0) memset(a[j].contents, 0, a[j].length);
            else if (op == 1) { if (!G->keep[j]) G->keep[j] = [g_dev newBufferWithLength:a[j].length options:MTLResourceStorageModeShared]; memcpy(G->keep[j].contents, a[j].contents, a[j].length); }
            else if (G->keep[j]) memcpy(a[j].contents, G->keep[j].contents, a[j].length);
        }
    }
}
/* a block's caches for the prefix store, in the buffers' shared memory; every step waits for its last command */
static int ncm_cache(NcModel *m, int bi, NcCache out[4]) {
    const Block *B = &m->b[bi]; GB *G = &g_b[bi];
    if (B->mixer == 'M') {
        id<MTLBuffer> a[4] = {G->st, G->hq, G->hk, G->hv};
        for (int j = 0; j < 4; j++) out[j] = (NcCache){a[j].contents, a[j].length};
        return 4;
    }
    out[0] = (NcCache){G->kc.contents, (size_t)B->wk.O * 4}; out[1] = (NcCache){G->vc.contents, (size_t)B->wv.O * 4};
    if (!G->ik8) return 2;
    out[2] = (NcCache){G->ik8.contents, (size_t)m->dsa_hd * 4}; out[3] = (NcCache){G->iks.contents, 4};
    return 4;
}
static void ncm_cache_copy(void *host, void *cache, size_t n, int out) { memcpy(out ? host : cache, out ? cache : host, n); }
static id<MTLBuffer> __strong *const g_cbufs[] = {&cS, &cx, &csc, &cU, &cq, &ck, &cv, &cgt, &cdec, &cbeta, &cy, &cao, &cp, &cxn, &cdq,
    &cdk, &cdw, &cdwq, &cdlg, &csel, &ccnt, &cglog, &clat, &csh, &ch, &cout, &cpr, &cpi, &cwt, &cacc};
/* the chunks' buffers for C rows (0: freed, out of the residency set) */
static int p_bufs(const NcModel *m, int Cn) {
    const int nb = (int)(sizeof g_cbufs / sizeof *g_cbufs);
    for (int i = 0; i < nb; i++) {
        if (*g_cbufs[i] && g_rs) { if (@available(macOS 15.0, *)) [(id<MTLResidencySet>)g_rs removeAllocation:*g_cbufs[i]]; }
        *g_cbufs[i] = nil;
    }
    if (!Cn) { if (g_rs) { if (@available(macOS 15.0, *)) [(id<MTLResidencySet>)g_rs commit]; } return 0; }
    const size_t C = (size_t)Cn, D = (size_t)m->dim, ctx = (size_t)m->ctx, qkv_max = g_qkv_max, sh_max = g_sh_max;
    int all_dsa = 1; for (int bi = 0; bi < m->nb; bi++) if (m->b[bi].mixer != 'M' && !m->b[bi].ik8) all_dsa = 0;
    g_Tm = all_dsa && m->dsa_topk > 0 && (size_t)m->dsa_topk < ctx ? m->dsa_topk : (int)ctx;
    cS = buf(C * NS * D * 4); cx = buf(C * D * 4); csc = buf(C * D * 4); cU = buf(C * D * 4);
    cq = buf(C * qkv_max * 4); ck = buf(C * qkv_max * 4); cv = buf(C * qkv_max * 4); cgt = buf(C * qkv_max * 4);
    cdec = buf(C * 256 * 4); cbeta = buf(C * 1024 * 4); cy = buf(C * m->gH * m->gdv * 4);
    cao = buf(C * m->nh * m->hd * 4); cp = buf(C * m->nh * (size_t)g_Tm * 4);
    cxn = buf(C * D * 4); cdq = buf(C * (m->dsa_nh + 1) * (m->dsa_hd + 1) * 4); cdk = buf(C * (m->dsa_hd + 1) * 4);
    cdw = buf(C * 64 * 4); cdwq = buf(C * 64 * 4); cdlg = buf(C * ctx * 4); csel = buf(C * (size_t)(m->dsa_topk + 1) * 4); ccnt = buf(C * 4);
    cglog = buf(C * m->nexp * 4); clat = buf(C * m->lat * 4); csh = buf(C * sh_max * 4);
    ch = buf(C * m->topk * m->einter * 4); cout = buf(C * m->topk * m->lat * 4);
    cpr = buf(C * m->topk * 8); cpi = buf(C * m->topk * 4); cwt = buf(C * m->topk * 4); cacc = buf(C * m->lat * 4);
    if (g_rs) { if (@available(macOS 15.0, *)) [(id<MTLResidencySet>)g_rs commit]; }
    for (int i = 0; i < nb; i++) if (!*g_cbufs[i]) { p_bufs(m, 0); return 1; }
    return 0;
}
/* ---- the prompt in chunks of up to g_C rows: a layer for all of them before the next, each weight read once a
 * chunk (the routed experts once a chunk each, their rows grouped by expert); the GDP recurrence and the caches
 * filled in the rows' order, the indexer's picks a row each on the CPU ---- */
static void mm(const GW *w, id<MTLBuffer> x, id<MTLBuffer> y, size_t yo, int ldy, int S, int act, int add) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_mm];
    [e setBuffer:w->qb offset:w->qo atIndex:0];
    [e setBuffer:w->sb ? w->sb : w->qb offset:w->sb ? w->so : 0 atIndex:1];
    [e setBuffer:x offset:0 atIndex:2]; [e setBuffer:y offset:yo atIndex:3];
    NcMm a = {(uint32_t)w->I, (uint32_t)w->O, (uint32_t)w->kind, (uint32_t)S, (uint32_t)act, (uint32_t)add, (uint32_t)(ldy ? ldy : w->O), g_clamp};
    [e setBytes:&a length:sizeof a atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)w->O + 7) / 8, ((size_t)S + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    PCUT("pmm");
}
static void p_wrrd(const NcModel *m, int S, const float w[NS], const float r[NS], int nread, const float *f1, id<MTLBuffer> n1,
                   id<MTLBuffer> o1, const float *f2, id<MTLBuffer> n2, id<MTLBuffer> o2) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_pwr];
    static const float z[NS] = {0};
    if (!f1) f1 = z;
    if (!f2) f2 = z;
    NcWrrd a = {(uint32_t)m->dim, (uint32_t)nread, m->eps, w[0], w[1], w[2], r[0], r[1], r[2], f1[0], f1[1], f1[2], f2[0], f2[1], f2[2]};
    [e setBuffer:cS offset:0 atIndex:0]; [e setBuffer:cU offset:0 atIndex:1];
    [e setBuffer:o1 ? o1 : cx offset:0 atIndex:2]; [e setBuffer:n1 ? n1 : g_norm offset:0 atIndex:3];
    [e setBuffer:o2 ? o2 : csc offset:0 atIndex:4]; [e setBuffer:n2 ? n2 : g_norm offset:0 atIndex:5];
    [e setBytes:&a length:sizeof a atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    PCUT("pwrrd");
}
static void p_rdrms(const NcModel *m, int S, const float f[NS], id<MTLBuffer> w, id<MTLBuffer> out) {
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_prd];
    [e setBuffer:cS offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2];
    NcRd a = {(uint32_t)m->dim, m->eps, f[0], f[1], f[2]};
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    PCUT("prdrms");
}
static void p_gdp(const NcModel *m, const Block *B, GB *G, int S) {
    mm(&G->wq, cx, cq, 0, 0, S, 0, 0); mm(&G->wk, cx, ck, 0, 0, S, 0, 0); mm(&G->wv, cx, cv, 0, 0, S, 0, 0);
    mm(&G->wog, cx, cgt, 0, 0, S, 0, 0); mm(&G->wdec, cx, cdec, 0, 0, S, 0, 0); mm(&G->wbeta, cx, cbeta, 0, 0, S, 0, 0);
    id<MTLComputeCommandEncoder> e = g_en;
    [e setComputePipelineState:P_pgdp];
    id<MTLBuffer> bs[18] = {cq, ck, cv, cgt, cdec, cbeta, G->A, G->dtb, G->onorm, G->st, cy, nil,
                            G->hq, G->hk, G->hv, G->qconv, G->kconv, G->vconv};
    for (int i = 0; i < 18; i++) if (i != 11) [e setBuffer:bs[i] offset:0 atIndex:(NSUInteger)i];
    NcGdpB a = {(uint32_t)m->gdv, (uint32_t)m->gnh, (uint32_t)S, (uint32_t)B->wq.O, (uint32_t)B->wk.O, (uint32_t)B->wv.O,
                (uint32_t)B->wog.O, (uint32_t)B->wdec.O, (uint32_t)B->wbeta.O, m->eps, m->gmin};
    [e setBytes:&a length:sizeof a atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake((size_t)m->gH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    PCUT("pgdp");
    mm(&G->wo, cy, cU, 0, 0, S, 0, 0);
}
static void p_attn(const NcModel *m, const Block *B, GB *G, int S) {
    const int kd = B->wk.O, pos0 = m->pos, H = m->nh, topk = m->dsa_topk;
    id<MTLComputeCommandEncoder> e = g_en;
    mm(&G->wq, cx, cq, 0, 0, S, 0, 0);
    mm(&G->wk, cx, G->kc, (size_t)pos0 * kd * 4, kd, S, 0, 0);
    mm(&G->wv, cx, G->vc, (size_t)pos0 * kd * 4, kd, S, 0, 0);
    int sel = 0, Tmax = pos0 + S;
    if (G->ik8) {
        const int IH = m->dsa_nh, IHD = m->dsa_hd;
        e = g_en;
        [e setComputePipelineState:P_pln];
        [e setBuffer:cx offset:0 atIndex:0]; [e setBuffer:G->iqn_w offset:0 atIndex:1]; [e setBuffer:G->iqn_b offset:0 atIndex:2]; [e setBuffer:cxn offset:0 atIndex:3];
        uint32_t D = (uint32_t)m->dim; [e setBytes:&D length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        PCUT("pln");
        mm(&G->iq, cxn, cdq, 0, 0, S, 0, 0); mm(&G->ik, cx, cdk, 0, 0, S, 0, 0); mm(&G->iw, cx, cdw, 0, 0, S, 0, 0);
        e = g_en;
        [e setComputePipelineState:P_pdkey];
        [e setBuffer:cdk offset:0 atIndex:0]; [e setBuffer:G->ikn_w offset:0 atIndex:1]; [e setBuffer:G->ikn_b offset:0 atIndex:2];
        [e setBuffer:G->ik8 offset:0 atIndex:3]; [e setBuffer:G->iks offset:0 atIndex:4];
        uint32_t p0 = (uint32_t)pos0; [e setBytes:&p0 length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake((size_t)IHD, 1, 1)];
        PCUT("pdkey");
        if (pos0 + S > topk) {   /* a row past the indexer's top: its keys picked */
            NcDsa q = {0, (uint32_t)IH, (uint32_t)IHD};
            [e setComputePipelineState:P_pdq];
            [e setBuffer:cdq offset:0 atIndex:0]; [e setBuffer:cdw offset:0 atIndex:1]; [e setBuffer:cdwq offset:0 atIndex:2];
            [e setBytes:&q length:sizeof q atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake((size_t)IH * 32, 1, 1)];
            PCUT("pdq");
            NcDsaB a = {(uint32_t)pos0, (uint32_t)(pos0 + S), (uint32_t)IH, (uint32_t)IHD};
            [e setComputePipelineState:P_pdlog];
            [e setBuffer:cdq offset:0 atIndex:0]; [e setBuffer:cdwq offset:0 atIndex:1]; [e setBuffer:G->ik8 offset:0 atIndex:2];
            [e setBuffer:G->iks offset:0 atIndex:3]; [e setBuffer:cdlg offset:0 atIndex:4]; [e setBytes:&a length:sizeof a atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(((size_t)pos0 + S + 7) / 8, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PCUT("pdlog");
            cb_wait(enc_commit());
            int *sl = (int *)csel.contents, *cn = (int *)ccnt.contents;
            const float *lg = (const float *)cdlg.contents;
            Tmax = 0;
            for (int s = 0; s < S; s++) {
                const int T0 = pos0 + s + 1;
                if (T0 > topk) cn[s] = dsa_pick(m, lg + (size_t)s * (pos0 + S), T0, sl + (size_t)s * topk);
                else { cn[s] = T0; for (int t = 0; t < T0; t++) sl[(size_t)s * topk + t] = t; }
                if (cn[s] > Tmax) Tmax = cn[s];
            }
            sel = 1;
            enc_begin();
        }
    }
    if (Tmax > g_Tm) { fprintf(stderr, "nemochonk metal: %d keys a row, room for %d\n", Tmax, g_Tm); exit(1); }
    e = g_en;
    NcAttB a = {(uint32_t)pos0, (uint32_t)g_Tm, (uint32_t)H, (uint32_t)m->hd, (uint32_t)kd, (uint32_t)sel, (uint32_t)topk, 1.f / sqrtf((float)m->hd)};
    [e setComputePipelineState:P_pscore];
    [e setBuffer:cq offset:0 atIndex:0]; [e setBuffer:G->kc offset:0 atIndex:1]; [e setBuffer:csel offset:0 atIndex:2]; [e setBuffer:cp offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4]; [e setBuffer:ccnt offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)Tmax + 7) / 8, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("pscore");
    [e setComputePipelineState:P_psoft];
    [e setBuffer:cp offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1]; [e setBuffer:ccnt offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake((size_t)H, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("psoft");
    [e setComputePipelineState:P_paout];
    [e setBuffer:cp offset:0 atIndex:0]; [e setBuffer:G->vc offset:0 atIndex:1]; [e setBuffer:csel offset:0 atIndex:2]; [e setBuffer:cao offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4]; [e setBuffer:ccnt offset:0 atIndex:5];
    [e dispatchThreads:MTLSizeMake((size_t)H * m->hd, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("paout");
    mm(&G->wo, cao, cU, 0, 0, S, 0, 0);
}
static void p_moe(const NcModel *m, const Block *B, GB *G, int S) {
    const int E = m->nexp, K = m->topk, L = m->lat, I = m->einter;
    mm(&G->gate, csc, cglog, 0, 0, S, 0, 0); mm(&G->down, csc, clat, 0, 0, S, 0, 0); mm(&G->sw1, cx, csh, 0, 0, S, 1, 0);
    id<MTLCommandBuffer> c1 = enc_commit();
    enc_begin();
    mm(&G->sw2, csh, cU, 0, 0, S, 0, 0);
    enc_commit();
    cb_wait(c1);
    /* the rows' picks, then their pairs (row, k) grouped by expert in the experts' order */
    static int *pid; static float *pw; static int *cnt, *at;
    if (!pid) { pid = malloc(sizeof(int) * (size_t)g_C * K); pw = malloc(sizeof(float) * (size_t)g_C * K); cnt = malloc(sizeof(int) * (size_t)E + 4); at = malloc(sizeof(int) * (size_t)E + 4); }
    float *wt = (float *)cwt.contents;
    for (int s = 0; s < S; s++) {
        float sum;
        route(m, B, (const float *)cglog.contents + (size_t)s * E, pid + (size_t)s * K, pw + (size_t)s * K, &sum);
        for (int k = 0; k < K; k++) wt[s * K + k] = pw[s * K + k] / sum * m->rscale;
    }
    memset(cnt, 0, sizeof(int) * (size_t)E);
    for (int i = 0; i < S * K; i++) cnt[pid[i]]++;
    for (int e = 0, a = 0; e < E; e++) { at[e] = a; a += cnt[e]; }
    uint32_t *pr = (uint32_t *)cpr.contents, *pi = (uint32_t *)cpi.contents;
    for (int s = 0; s < S; s++) for (int k = 0; k < K; k++) {
        const int p = at[pid[s * K + k]]++;
        pr[2 * p] = (uint32_t)s; pr[2 * p + 1] = (uint32_t)k; pi[s * K + k] = (uint32_t)p;
    }
    enc_begin();
    id<MTLComputeCommandEncoder> e = g_en;
    NcExB x = {(uint32_t)L, (uint32_t)I, 0, m->clamp, {0}, {0}};
    id<MTLBuffer> eb[12];
    uint32_t p0 = 0;
    for (int ex = 0; ex <= E; ex++) {
        if (ex < E && !cnt[ex]) continue;
        if (ex < E) {
            eb[x.ne] = exview(m, B, G, ex, &x.off[x.ne]);
            x.start[x.ne] = p0; p0 += (uint32_t)cnt[ex]; x.ne++;
        }
        if (x.ne == 12 || (ex == E && x.ne)) {
            x.start[x.ne] = p0;
            for (int j = 0; j < 12; j++) [e setBuffer:eb[j < (int)x.ne ? j : 0] offset:0 atIndex:(NSUInteger)(4 + j)];
            [e setComputePipelineState:P_pex1];
            [e setBuffer:clat offset:0 atIndex:1]; [e setBuffer:ch offset:0 atIndex:2]; [e setBytes:&x length:sizeof x atIndex:3];
            [e setBuffer:cpr offset:0 atIndex:16];
            [e dispatchThreadgroups:MTLSizeMake(((size_t)I + 7) / 8, x.ne, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PCUT("pex1");
            [e setComputePipelineState:P_pex2];
            [e setBuffer:ch offset:0 atIndex:1]; [e setBuffer:cout offset:0 atIndex:2]; [e setBytes:&x length:sizeof x atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(((size_t)L + 7) / 8, x.ne, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PCUT("pex2");
            x.ne = 0;
        }
    }
    [e setComputePipelineState:P_pcomb];
    [e setBuffer:cout offset:0 atIndex:0]; [e setBuffer:cwt offset:0 atIndex:1]; [e setBuffer:cpi offset:0 atIndex:2]; [e setBuffer:cacc offset:0 atIndex:3];
    const uint32_t LK[2] = {(uint32_t)L, (uint32_t)K}; [e setBytes:LK length:sizeof LK atIndex:4];
    [e dispatchThreads:MTLSizeMake((size_t)L, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("pcomb");
    [e setComputePipelineState:P_prms];
    [e setBuffer:cacc offset:0 atIndex:0]; [e setBuffer:G->renorm offset:0 atIndex:1];
    NcRms r = {(uint32_t)L, m->eps, 1}; [e setBytes:&r length:sizeof r atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, (size_t)S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    PCUT("prms");
    mm(&G->up, cacc, cU, 0, 0, S, 0, 1);
}
static void p_chunk(NcModel *m, const int *toks, int S) {
    const int D = m->dim;
    float *St = (float *)cS.contents;
    for (int s = 0; s < S; s++) {
        float *r = St + (size_t)s * NS * D;
        nc_embed_row(m, toks[s], m->pos + s, r);
        for (int j = 1; j < NS; j++) memcpy(r + (size_t)j * D, r, (size_t)D * 4);
    }
    enc_begin();
    p_rdrms(m, S, m->b[0].rd_att, g_b[0].att_norm, cx);
    if (m->b[0].ffn == 'E') p_rdrms(m, S, m->b[0].rd_sc, g_b[0].sc_norm, csc);
    const int dp = getenv("NCM_DUMP_POS") ? atoi(getenv("NCM_DUMP_POS")) : 0;
    for (int bi = 0; bi < m->nb; bi++) {
        const Block *B = &m->b[bi]; GB *G = &g_b[bi];
        int nr = 0; const float *f1 = NULL, *f2 = NULL; id<MTLBuffer> n1 = nil, n2 = nil;
        if (bi + 1 < m->nb) {
            const Block *N = &m->b[bi + 1];
            nr = 1; f1 = N->rd_att; n1 = g_b[bi + 1].att_norm;
            if (N->ffn == 'E') { nr = 2; f2 = N->rd_sc; n2 = g_b[bi + 1].sc_norm; }
        }
        if (B->mixer == 'M') p_gdp(m, B, G, S); else p_attn(m, B, G, S);
        if (!B->ffn) p_wrrd(m, S, B->wr_att, B->rt_att, nr, f1, n1, cx, f2, n2, csc);
        else {
            p_wrrd(m, S, B->wr_att, B->rt_att, 1, B->rd_ffn, G->ffn_norm, cx, NULL, nil, nil);
            if (B->ffn == '-') { mm(&G->w1, cx, csh, 0, 0, S, 1, 0); mm(&G->w2, csh, cU, 0, 0, S, 0, 0); }
            else p_moe(m, B, G, S);
            p_wrrd(m, S, B->wr_ffn, B->rt_ffn, nr, f1, n1, cx, f2, n2, csc);
            if (g_dump && dp >= m->pos && dp < m->pos + S) {   /* (as step's: after the blocks with an FFN) */
                cb_wait(enc_commit());
                fwrite((const float *)cS.contents + (size_t)(dp - m->pos) * NS * D, 4, (size_t)NS * D, g_dump); fflush(g_dump);
                enc_begin();
            }
        }
    }
    cb_wait(enc_commit());
    m->pos += S;
}
/* The engine's thread has no pool of its own: what Metal autoreleases outside one stays until the process exits. The chunk
 * buffers' references from p_bufs did, about 840 MB a prompt on a Mac mini M4 (#3678), hence the pool around the prompt. */
static void ncm_prefill(NcModel *m, const int *toks, int n) {
    if (!g_C || !g_exview) {   /* (the slots' path: a token at a time) */
        for (int i = 0; i < n; i++) { @autoreleasepool { step(m, toks[i], NULL, 0, NULL, NULL); } }
        return;
    }
    @autoreleasepool {
        const int C = n < g_C ? n : g_C;
        if (p_bufs(m, C)) { fprintf(stderr, "nemochonk metal: no room for a prompt's chunk of %d rows\n", C); exit(1); }
        for (int i = 0; i < n; i += C) { @autoreleasepool { p_chunk(m, toks + i, n - i < C ? n - i : C); } }
        p_bufs(m, 0);
    }
}
static void ncm_warm(NcModel *m, const char *p) { (void)m; (void)p; }
static void ncm_save_usage(NcModel *m, const char *p) { (void)m; (void)p; }
static int ncm_vis_mm(const void *w, int bf16, int O, int I, const float *x, int S, float *y) { (void)w; (void)bf16; (void)O; (void)I; (void)x; (void)S; (void)y; return 0; }
static int ncm_vis_attn(const float *q, const float *k, const float *v, float *att, int N, int H, int hd, float scale) { (void)q; (void)k; (void)v; (void)att; (void)N; (void)H; (void)hd; (void)scale; return 0; }
static void ncm_vis_free(void) {}

__attribute__((visibility("default"))) int nc_gpu_open(int abi, const NcHost *host, NcGpu *gpu) {
    if (abi != NC_GPU_ABI || !host || !gpu) return 0;
    g_host = *host;
    *gpu = (NcGpu){ncm_init, ncm_forward, ncm_stats, ncm_forward_t, ncm_keep, ncm_mtp, ncm_state, ncm_prefill,
                   ncm_warm, ncm_save_usage, ncm_vis_mm, ncm_vis_attn, ncm_vis_free,
                   ncm_cache, ncm_cache_copy};
    return 1;
}
