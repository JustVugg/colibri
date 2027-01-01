/* qwen38_metal.m -- see qwen38_metal.h. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "qwen38_metal.h"
#include "ggml_grids.h"

static const char q38m_source[] = {
#embed "metal/qwen38.metal"
    , 0
};

/* Twin of q36_gq_args in metal/qwen38.metal. */
typedef struct { uint32_t rows, in, out, type, row_bytes; float scale; uint32_t lpr; } q38m_gq_args;

enum { GQ_Q8_0 = 8, GQ_Q4_K = 12, GQ_Q5_K = 13, GQ_Q6_K = 14, GQ_IQ4_NL = 20, GQ_IQ4_XS = 23, GQ_IQ2_XXS = 16,
       GQ_IQ2_XS = 17, GQ_IQ3_XXS = 18, GQ_IQ3_S = 21, GQ_IQ2_S = 22, GQ_IQ1_M = 29 };

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_state;   /* 0 not tried, 1 ready, -1 off */
static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_mm, g_silu, g_dn, g_attn, g_vec, g_dnc;
static id<MTLComputePipelineState> g_moe;   /* q38m_moe_mm: a matrix of a layer's experts a dispatch */
static id<MTLBuffer> g_mex, g_mtile;
static id<MTLBuffer> g_fx, g_fh, g_fy;
static id<MTLComputePipelineState> g_gr_rms, g_gr_silu, g_gr_mix, g_gr_inj;
static id<MTLBuffer> g_gr[6];   /* staging of q38m_gr_read */
static unsigned long long g_gr_calls;   /* staging of q38m_ffn */
static unsigned long long g_ffn_calls;        /* its expert and tile tables */
static id<MTLComputePipelineState> g_dl_conv, g_dl_l2, g_dl_gates, g_dl_rmsg;
static id<MTLBuffer> g_dl[20];   /* staging of q38m_dn_layer */
static unsigned long long g_dnl_calls;
/* decode on the GPU (q38m_dec_*) */
static id<MTLComputePipelineState> g_gr_apply, g_moe_vec, g_moe_sum, g_dl_conv_snap, g_dn_snap, g_vmr[5], g_apart, g_amerge;
static id<MTLComputePipelineState> g_route;
static id<MTLComputePipelineState> g_qprep, g_qscore, g_qsel;   /* QSA on the GPU (q38m_dec_qsa) */
static unsigned long long g_qsa_layers;   /* the router on the GPU (q38m_dec_route) */
static id<MTLCommandBuffer> g_dcb;
static id<MTLCommandBuffer> g_hits;
static unsigned long long g_hit_submits;
static id<MTLComputeCommandEncoder> g_denc;
static id<MTLBuffer> g_db[Q38M_DEC_BUFS];
static id<MTLBuffer> g_dsc[32];   /* the decode ops' own scratch */
static unsigned long long g_dec_flushes, g_dec_layers;
static double g_dec_s, g_dec_gpu;
static id<MTLBuffer> g_st[8];   /* staging for the DeltaNet and attention calls */
static unsigned long long g_dn_calls, g_attn_calls;
static id<MTLBuffer> g_tab;
static id<MTLBuffer> g_x, g_y, g_mx, g_mg, g_mu, g_my;   /* staging: gemm x, y; moe x, gate, up, out */
static unsigned long long g_calls, g_moe_calls, g_moe_experts, g_fail;
static double g_gpu_s;
static size_t g_page;

/* GPU views of the weights' memory: one buffer per page-aligned range, made once (no copy). */
typedef struct { uintptr_t base; size_t len; void *buf; } q38m_view;
#define Q38M_VIEWS (1u << 16)
static q38m_view g_views[Q38M_VIEWS];
/* The weight views stay resident (macOS 15: a residency set on the queue): without it every
 * command buffer made each buffer it used resident again, about 30 ms a layer's routed experts
 * when memory is short (their slots' pages wired, some first decompressed). Q38_METAL_RESIDENT=0:
 * per command buffer, as before. */
static id g_rs;          /* id<MTLResidencySet> */
static int g_rs_dirty;
static unsigned g_nviews;
/* the router on the GPU's expert tables (q38m_dec_etab): g_etab_e[slot] its experts, 0 none */
#define Q38M_ETABS 128
static id<MTLBuffer> g_etab[Q38M_ETABS];
static int g_etab_e[Q38M_ETABS];
/* Q38_METAL_POLL_US (0, off): a wait polls g_poll, which each command buffer signals as its last
 * command, every Q38_METAL_POLL_STEP_US (25) for up to that many us, then sleeps in waitUntilCompleted */
static id<MTLSharedEvent> g_poll;
static uint64_t g_poll_n;
static unsigned g_poll_us, g_poll_step;


static double q38m_now(void);
/* One small GPU dispatch at a time, only while the decode queue is active. */
static pthread_mutex_t ka_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ka_wake = PTHREAD_COND_INITIALIZER;
static double ka_deadline;
static id<MTLCommandQueue> ka_queue;
static id<MTLComputePipelineState> ka_pipeline;
static id<MTLBuffer> ka_buffer;
static int ka_enabled;
static double ka_window;

static void *ka_worker(void *unused) {
    pthread_mutex_lock(&ka_lock);
    for (;;) {
        while (q38m_now() >= ka_deadline)
            pthread_cond_wait(&ka_wake, &ka_lock);
        pthread_mutex_unlock(&ka_lock);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ka_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ka_pipeline];
            [enc setBuffer:ka_buffer offset:0 atIndex:0];
            const unsigned iterations = 500000;
            [enc setBytes:&iterations length:sizeof iterations atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr,"[metal] Qwen4 keep-alive failed\n");
                return NULL;
            }
        }
        pthread_mutex_lock(&ka_lock);
    }
    return NULL;
}

static void ka_init(id<MTLLibrary> lib) {
    const char *mode = getenv("Q38_METAL_KEEPALIVE_MS");
    if (!mode || !*mode) return;
    char *end;
    long ms = strtol(mode, &end, 10);
    if (*end || ms <= 0 || ms > 1000) return;
    ka_window = ms / 1000.0;
    id<MTLFunction> fn = [lib newFunctionWithName:@"colibri_keepalive"];
    if (!fn) return;
    ka_pipeline = [g_dev newComputePipelineStateWithFunction:fn error:NULL];
    ka_queue = [g_dev newCommandQueue];
    ka_buffer = [g_dev newBufferWithLength:32 * 4 * sizeof(float) options:MTLResourceStorageModeShared];
    pthread_t thread;
    if (ka_pipeline && ka_queue && ka_buffer && !pthread_create(&thread,NULL,ka_worker,NULL)) {
        pthread_detach(thread);
        ka_enabled = 1;
        fprintf(stderr,"[metal] Qwen4 keep-alive %ld ms ready\n", ms);
    }
}
static void ka_touch(void) {
    if (!ka_enabled) return;
    pthread_mutex_lock(&ka_lock);
    ka_deadline = q38m_now() + ka_window;
    pthread_cond_signal(&ka_wake);
    pthread_mutex_unlock(&ka_lock);
}

static int q38m_init_locked(void) {
    if (g_state) return g_state > 0;
    g_state = -1;
    const char *on = getenv("COLI_METAL");   /* on by default in a METAL=1 build; COLI_METAL=0 keeps the CPU */
    if (on && on[0] == '0' && !on[1]) return 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "[metal] qwen38: no Metal device, the CPU computes\n"); return 0; }
        if ([g_dev.name containsString:@"Paravirtual"]) {
            fprintf(stderr, "[metal] qwen38: %s is a virtual device, the CPU computes\n", g_dev.name.UTF8String);
            return 0;
        }
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        /* the i-quants' grids (ggml_grids.h) as constant arrays ahead of the kernels' source */
        NSMutableString *src = [NSMutableString stringWithCapacity:sizeof q38m_source + 200000];
        {
            /* each entry one word or two: IQ2's and IQ1's 8 bytes a uint2, IQ3's 4 a uint (little-endian bytes) */
            struct { const char *name, *ty; const uint8_t *p; size_t n, per; } gr[] = {
                {"q38_g_iq2xxs", "uint2", GGML_IQ2XXS_GRID, sizeof GGML_IQ2XXS_GRID, 8},
                {"q38_g_iq2xs", "uint2", GGML_IQ2XS_GRID, sizeof GGML_IQ2XS_GRID, 8},
                {"q38_g_iq2s", "uint2", GGML_IQ2S_GRID, sizeof GGML_IQ2S_GRID, 8},
                {"q38_g_iq3xxs", "uint", GGML_IQ3XXS_GRID, sizeof GGML_IQ3XXS_GRID, 4},
                {"q38_g_iq3s", "uint", GGML_IQ3S_GRID, sizeof GGML_IQ3S_GRID, 4},
                {"q38_g_iq1s", "uint2", (const uint8_t *)GGML_IQ1S_GRID, sizeof GGML_IQ1S_GRID, 8},
                {"q38_g_ksigns", "uchar", GGML_KSIGNS_IQ2XS, sizeof GGML_KSIGNS_IQ2XS, 1}};
            char *buf = malloc(16 * 16384 + 256);
            for (size_t g = 0; buf && g < sizeof gr / sizeof gr[0]; g++) {
                const size_t ne = gr[g].n / gr[g].per;
                size_t o = (size_t)sprintf(buf, "constant %s %s[%zu] = {", gr[g].ty, gr[g].name, ne);
                for (size_t i = 0; i < ne; i++) {
                    const uint8_t *e = gr[g].p + i * gr[g].per;
                    uint32_t w0 = 0, w1 = 0;
                    for (size_t b = 0; b < gr[g].per && b < 4; b++) w0 |= (uint32_t)e[b] << (8 * b);
                    for (size_t b = 4; b < gr[g].per; b++) w1 |= (uint32_t)e[b] << (8 * (b - 4));
                    if (gr[g].per == 8) o += (size_t)sprintf(buf + o, "{0x%xu,0x%xu},", w0, w1);
                    else o += (size_t)sprintf(buf + o, "0x%xu,", w0);
                }
                sprintf(buf + o, "};\n");
                [src appendString:[NSString stringWithUTF8String:buf]];
            }
            free(buf);
            [src appendString:[NSString stringWithUTF8String:q38m_source]];
        }
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src
                                                 options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] qwen38: the kernels do not build: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }
        ka_init(lib);
        id<MTLFunction> fm = [lib newFunctionWithName:@"q36_dot_gq_mm"], fs = [lib newFunctionWithName:@"q38m_silu_mul"];
        g_mm = fm ? [g_dev newComputePipelineStateWithFunction:fm error:&err] : nil;
        g_silu = fs ? [g_dev newComputePipelineStateWithFunction:fs error:&err] : nil;
        {
            id<MTLFunction> f1 = [lib newFunctionWithName:@"q38m_dnl_conv"], f2 = [lib newFunctionWithName:@"q38m_dnl_l2"],
                            f3 = [lib newFunctionWithName:@"q38m_dnl_gates"], f4 = [lib newFunctionWithName:@"q38m_dnl_rmsg"];
            g_dl_conv = f1 ? [g_dev newComputePipelineStateWithFunction:f1 error:&err] : nil;
            g_dl_l2 = f2 ? [g_dev newComputePipelineStateWithFunction:f2 error:&err] : nil;
            g_dl_gates = f3 ? [g_dev newComputePipelineStateWithFunction:f3 error:&err] : nil;
            g_dl_rmsg = f4 ? [g_dev newComputePipelineStateWithFunction:f4 error:&err] : nil;
        }
        {
            id<MTLFunction> f1 = [lib newFunctionWithName:@"q38m_gr_rms"], f2 = [lib newFunctionWithName:@"q38m_gr_silu"],
                            f3 = [lib newFunctionWithName:@"q38m_gr_mix"], f4 = [lib newFunctionWithName:@"q38m_gr_inj"];
            g_gr_rms = f1 ? [g_dev newComputePipelineStateWithFunction:f1 error:&err] : nil;
            g_gr_silu = f2 ? [g_dev newComputePipelineStateWithFunction:f2 error:&err] : nil;
            g_gr_mix = f3 ? [g_dev newComputePipelineStateWithFunction:f3 error:&err] : nil;
            g_gr_inj = f4 ? [g_dev newComputePipelineStateWithFunction:f4 error:&err] : nil;
        }
        {
            const char *names[15] = {"q38m_gr_apply", "q38m_moe_vec", "q38m_moe_sum", "q38m_dnl_conv_snap", "q38m_dn_rec_snap",
                                     "q38m_vec_mr1", "q38m_vec_mr2", "q38m_vec_mr3", "q38m_vec_mr4", "q38m_attn_part",
                                     "q38m_attn_merge", "q38m_route", "q38m_qsa_prep", "q38m_qsa_score", "q38m_qsa_select"};
            id<MTLComputePipelineState> __strong *dst[15] = {&g_gr_apply, &g_moe_vec, &g_moe_sum, &g_dl_conv_snap, &g_dn_snap,
                                                             &g_vmr[1], &g_vmr[2], &g_vmr[3], &g_vmr[4], &g_apart, &g_amerge,
                                                             &g_route, &g_qprep, &g_qscore, &g_qsel};
            for (int i = 0; i < 15; i++) {
                id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
                *dst[i] = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
            }
        }
        id<MTLFunction> fx = [lib newFunctionWithName:@"q38m_moe_mm"];
        g_moe = fx ? [g_dev newComputePipelineStateWithFunction:fx error:&err] : nil;
        if (g_moe && g_moe.maxTotalThreadsPerThreadgroup < 128) g_moe = nil;
        id<MTLFunction> fc = [lib newFunctionWithName:@"q38m_dn_chunk"];
        g_dnc = fc ? [g_dev newComputePipelineStateWithFunction:fc error:&err] : nil;
        id<MTLFunction> fv = [lib newFunctionWithName:@"q36_dot_gq_vec"];
        g_vec = fv ? [g_dev newComputePipelineStateWithFunction:fv error:&err] : nil;
        id<MTLFunction> fd = [lib newFunctionWithName:@"q38m_dn_rec"], fa = [lib newFunctionWithName:@"q38m_attn"];
        g_dn = fd ? [g_dev newComputePipelineStateWithFunction:fd error:&err] : nil;
        g_attn = fa ? [g_dev newComputePipelineStateWithFunction:fa error:&err] : nil;
        if (!g_dn || !g_attn || g_attn.maxTotalThreadsPerThreadgroup < 256) {
            fprintf(stderr, "[metal] qwen38: no DeltaNet / attention pipeline: %s\n",
                    err ? err.localizedDescription.UTF8String : "?");
            return 0;
        }
        if (!g_mm || !g_silu || g_mm.maxTotalThreadsPerThreadgroup < 128) {
            fprintf(stderr, "[metal] qwen38: no pipeline: %s\n", err ? err.localizedDescription.UTF8String : "?");
            return 0;
        }
        g_queue = [g_dev newCommandQueue];
        const char *rs = getenv("Q38_METAL_RESIDENT");
        if (!(rs && rs[0] == '0')) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
                d.initialCapacity = 4096;
                id<MTLResidencySet> set = [g_dev newResidencySetWithDescriptor:d error:&err];
                if (set) { [g_queue addResidencySet:set]; g_rs = set; }
            }
        }
        const char *pu = getenv("Q38_METAL_POLL_US"), *ps = getenv("Q38_METAL_POLL_STEP_US");
        g_poll_us = pu && atoi(pu) > 0 ? (unsigned)atoi(pu) : 0;
        g_poll_step = ps && atoi(ps) > 0 ? (unsigned)atoi(ps) : 25;
        if (g_poll_us) g_poll = [g_dev newSharedEvent];
        if (g_poll) fprintf(stderr, "[metal] qwen38: polled waits, every %u us for up to %u us\n", g_poll_step, g_poll_us);
        /* blockdec_table.h's layout: only kvalues_iq4nl (at 214) is read by these kernels */
        static const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        int tab[256] = {0};
        memcpy(tab + 214, kv, sizeof kv);
        g_tab = [g_dev newBufferWithBytes:tab length:sizeof tab options:MTLResourceStorageModeShared];
        g_page = (size_t)getpagesize();
        fprintf(stderr, "[metal] qwen38: %s, the prompt's GGUF matrix products and routed experts on the GPU "
                        "(COLI_METAL=0 keeps them on the CPU)\n", g_dev.name.UTF8String);
    }
    g_state = 1;
    return 1;
}

int q38m_ready(void) {
    if (g_state) return g_state > 0;
    pthread_mutex_lock(&g_lock);
    int r = q38m_init_locked();
    pthread_mutex_unlock(&g_lock);
    return r;
}

int q38m_type_ok(int type, int cols) {
    int blk;
    switch (type) {
    case 0: case 1: case 30:   /* F32, F16, BF16 rows */
    case GQ_Q8_0: case GQ_IQ4_NL: blk = 32; break;
    case GQ_Q4_K: case GQ_Q5_K: case GQ_Q6_K: case GQ_IQ4_XS: blk = 256; break;
    case GQ_IQ2_XXS: case GQ_IQ2_XS: case GQ_IQ2_S: case GQ_IQ3_XXS: case GQ_IQ3_S: case GQ_IQ1_M: blk = 256; break;   /* q38_iq_group8 */
    default: return 0;
    }
    return cols > 0 && cols % blk == 0;
}

/* The dedicated decoder has its own scratch (g_dsc). Between prompt chunks
 * lend whole slots from g_dl, never wrapping an existing Metal allocation in
 * another no-copy view. No slot straddles buffers. */
static struct { uintptr_t base; size_t bytes; int buffer; } g_loan[sizeof g_dl / sizeof g_dl[0]];
static int g_nloan;
static size_t g_stride;

int q38m_dec_lend(size_t stride) {
    pthread_mutex_lock(&g_lock);
    if (g_rs) {
        if (@available(macOS 15.0, *)) {
            for (int i = 0; i < g_nloan; i++) {
                [(id<MTLResidencySet>)g_rs removeAllocation:g_dl[g_loan[i].buffer]];
                g_rs_dirty = 1;
            }
        }
    }
    g_nloan = 0;
    g_stride = stride;
    int slots = 0;
    for (unsigned i = 0; stride && i < sizeof g_dl / sizeof g_dl[0]; i++) {
        size_t n = g_dl[i].length / stride;
        if (!n || n > (size_t)(INT_MAX - slots)) continue;
        g_loan[g_nloan].base = (uintptr_t)g_dl[i].contents;
        g_loan[g_nloan].bytes = n * stride;
        g_loan[g_nloan++].buffer = i;
        slots += (int)n;
        if (g_rs) {
            if (@available(macOS 15.0, *)) {
                [(id<MTLResidencySet>)g_rs addAllocation:g_dl[i]];
                g_rs_dirty = 1;
            }
        }
    }
    pthread_mutex_unlock(&g_lock);
    return slots;
}

void *q38m_dec_loan(int slot) {
    for (int i = 0; slot >= 0 && i < g_nloan; i++) {
        int count = (int)(g_loan[i].bytes / g_stride);
        if (slot < count) return (void *)(g_loan[i].base + (size_t)slot * g_stride);
        slot -= count;
    }
    return NULL;
}

static id<MTLBuffer> q38m_view_of(const void *p, size_t bytes, size_t *off) {
    uintptr_t a = (uintptr_t)p, base = a & ~(uintptr_t)(g_page - 1);
    size_t len = ((a + bytes + g_page - 1) & ~(uintptr_t)(g_page - 1)) - base;
    unsigned h = (unsigned)((base / g_page) * 2654435761u) & (Q38M_VIEWS - 1);
    for (unsigned i = 0; i < Q38M_VIEWS; i++) {
        q38m_view *v = &g_views[(h + i) & (Q38M_VIEWS - 1)];
        if (!v->base) {
            for (int j = 0; j < g_nloan; j++) {
                size_t offset = a - g_loan[j].base;
                if (offset >= g_loan[j].bytes) continue;
                if (bytes > g_loan[j].bytes - offset) return nil;
                *off = offset;
                return g_dl[g_loan[j].buffer];
            }
            if (g_nviews > Q38M_VIEWS * 3 / 4) return nil;
            id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base length:len
                                                      options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) return nil;
            v->base = base; v->len = len; v->buf = (__bridge_retained void *)b;
            if (g_rs) {
                if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_rs addAllocation:b]; g_rs_dirty = 1; }
            }
            g_nviews++;
            *off = a - base;
            return b;
        }
        if (v->base == base && v->len == len) { *off = a - base; return (__bridge id<MTLBuffer>)v->buf; }
    }
    return nil;
}

void q38m_forget(const void *p) {
    if (g_state <= 0 || !p) return;
    uintptr_t a = (uintptr_t)p;
    pthread_mutex_lock(&g_lock);
    int removed = 0;
    for (unsigned i = 0; i < Q38M_VIEWS; i++) {
        q38m_view *v = &g_views[i];
        if (v->base && a >= v->base && a < v->base + v->len) {
            if (g_rs) {
                if (@available(macOS 15.0, *)) {
                    [(id<MTLResidencySet>)g_rs removeAllocation:(__bridge id<MTLBuffer>)v->buf];
                    g_rs_dirty = 1;
                }
            }
            CFRelease(v->buf);
            v->base = 0; v->buf = NULL; g_nviews--; removed = 1;
        }
    }
    if (removed) for (int i = 0; i < Q38M_ETABS; i++) g_etab_e[i] = 0;   /* a table may name it */
    if (removed) {   /* rebuild the probe chains */
        q38m_view *old = malloc(sizeof g_views);
        if (old) {
            memcpy(old, g_views, sizeof g_views);
            memset(g_views, 0, sizeof g_views);
            for (unsigned i = 0; i < Q38M_VIEWS; i++) if (old[i].base) {
                unsigned h = (unsigned)((old[i].base / g_page) * 2654435761u) & (Q38M_VIEWS - 1);
                while (g_views[h].base) h = (h + 1) & (Q38M_VIEWS - 1);
                g_views[h] = old[i];
            }
            free(old);
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static id<MTLBuffer> q38m_staging(id<MTLBuffer> __strong *b, size_t bytes) {
    if (*b && (*b).length >= bytes) return *b;
    size_t want = bytes + bytes / 4;
    *b = [g_dev newBufferWithLength:want options:MTLResourceStorageModeShared];
    return *b;
}

/* q38m_moe_run's tables (metal/qwen38.metal q38m_mex, q38m_mtile, q38m_moe_args) */
typedef struct { uint64_t w; uint32_t type, rb, pad; } q38m_mex;
typedef struct { uint32_t ex, row, n, pad; } q38m_mtile;
typedef struct { uint32_t in, out, act; } q38m_moe_args;
#define Q38M_NO 64   /* outputs and rows of a threadgroup of q38m_moe_mm */
#define Q38M_NR 32
#define Q38M_TGMEM ((64 * 36 + 32 * 36) * 4)

/* Q38_METAL_MM_OLD=1: the dense products of more than 8 rows on q36_dot_gq_mm, as before */
static int q38m_mm_old(void) {
    static int old = -1;
    if (old < 0) { const char *e = getenv("Q38_METAL_MM_OLD"); old = e && e[0] == '1'; }
    return old;
}

/* q38m_moe_mm over one matrix; act 1: y holds the gate's product and becomes silu(gate) * x . w
 * (the caller has checked the new kernel applies: S > 8, at most 256 tiles) */
static void q38m_encode_mm_act(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, size_t woff, int type, size_t rb,
                               id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff, int S, int I, int O, int act);
static void q38m_encode_vec(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wv, size_t wo, int type, size_t rb, int O,
                            int I, id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff, int S, id<MTLBuffer> sv,
                            size_t so);
static void q38m_encode_mm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, size_t woff, int type, size_t rb,
                           id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff, int S, int I, int O) {
    const int nt = (S + Q38M_NR - 1) / Q38M_NR;
    if (S > 8 && g_moe && !q38m_mm_old() && nt <= 256) {
        q38m_encode_mm_act(enc, w, woff, type, rb, x, xoff, y, yoff, S, I, O, 0);
        return;
    }
    q38m_gq_args a = {(uint32_t)S, (uint32_t)I, (uint32_t)O, (uint32_t)type, (uint32_t)rb, 1.f, 32};
    if (S <= 8 && g_vmr[1] && g_vmr[2] && g_vmr[3] && g_vmr[4]) {
        /* a few rows (decode, a verify, lm_head): q38m_vec_mr, the weights decoded once for the rows */
        q38m_encode_vec(enc, w, woff, type, rb, O, I, x, xoff, y, yoff, S, nil, 0);
        return;
    }
    if (S <= 8 && g_vec && type != 0 && type != 1 && type != 30) {
        /* a few rows (decode, a verify, a decode step's experts): a SIMD group a weight row, the
         * rows of x in turn (q36_dot_gq_vec), instead of 32-row tiles mostly empty */
        [enc setComputePipelineState:g_vec];
        [enc setBuffer:w offset:woff atIndex:0];
        [enc setBuffer:g_tab offset:0 atIndex:1];
        [enc setBuffer:x offset:xoff atIndex:2];
        [enc setBuffer:y offset:yoff atIndex:3];
        [enc setBytes:&a length:sizeof a atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(O, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [enc setComputePipelineState:g_mm];
    [enc setBuffer:w offset:woff atIndex:0];
    [enc setBuffer:g_tab offset:0 atIndex:1];
    [enc setBuffer:x offset:xoff atIndex:2];
    [enc setBuffer:y offset:yoff atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc setThreadgroupMemoryLength:4096 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((S + 31) / 32, (O + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


static void q38m_encode_mm_act(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, size_t woff, int type, size_t rb,
                           id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff, int S, int I, int O, int act) {
    const int nt = (S + Q38M_NR - 1) / Q38M_NR;
    /* q38m_moe_mm with one "expert", the matrix, and the rows in tiles of 32: its weights
     * decoded 16 at a time into threadgroup memory (passed inline: the table and the tiles) */
    q38m_mex e = {w.gpuAddress + woff, (uint32_t)type, (uint32_t)rb, 0};
    q38m_mtile t[256];
    for (int i = 0; i < nt; i++)
        t[i] = (q38m_mtile){0, (uint32_t)(i * Q38M_NR), (uint32_t)(S - i * Q38M_NR < Q38M_NR ? S - i * Q38M_NR : Q38M_NR), 0};
    q38m_moe_args a = {(uint32_t)I, (uint32_t)O, (uint32_t)act};
    if (!g_rs) [enc useResource:w usage:MTLResourceUsageRead];
    [enc setComputePipelineState:g_moe];
    [enc setBytes:&e length:sizeof e atIndex:0];
    [enc setBuffer:g_tab offset:0 atIndex:1];
    [enc setBuffer:x offset:xoff atIndex:2];
    [enc setBuffer:y offset:yoff atIndex:3];
    [enc setBytes:t length:(size_t)nt * sizeof t[0] atIndex:4];
    [enc setBytes:&a length:sizeof a atIndex:5];
    [enc setThreadgroupMemoryLength:Q38M_TGMEM atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nt, (O + Q38M_NO - 1) / Q38M_NO, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static double q38m_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* cb committed, the residency set brought up to date first; the value it signals g_poll with, 0 none */
static uint64_t q38m_commit(id<MTLCommandBuffer> cb) {
    if (g_rs_dirty) {
        if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_rs commit]; [(id<MTLResidencySet>)g_rs requestResidency]; }
        g_rs_dirty = 0;
    }
    uint64_t v = g_poll ? ++g_poll_n : 0;
    if (v) [cb encodeSignalEvent:g_poll value:v];
    [cb commit];
    return v;
}
/* 1: g_poll reached v within the window, the cb's commands done (Metal may not mark it completed yet) */
static int q38m_poll(uint64_t v) {
    if (!v) return 0;
    const double end = q38m_now() + g_poll_us * 1e-6;
    while (g_poll.signaledValue < v) {
        const long left = (long)((end - q38m_now()) * 1e9), ns = g_poll_step * 1000L < left ? g_poll_step * 1000L : left;
        if (left <= 0) return 0;
        nanosleep(&(struct timespec){ns / 1000000000, ns % 1000000000}, NULL);
    }
    return 1;
}
/* a committed cb waited for (v: its q38m_commit's value): 1 completed */
static int q38m_wait_done(id<MTLCommandBuffer> cb, uint64_t v, const char *what) {
    if (q38m_poll(v)) return 1;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        g_fail++;
        fprintf(stderr, "[metal] qwen38: %s failed (%s), the CPU computes it\n", what,
                cb.error ? cb.error.localizedDescription.UTF8String : "no error given");
        return 0;
    }
    return 1;
}
static int q38m_wait(id<MTLCommandBuffer> cb, const char *what) {
    if (q38m_poll(q38m_commit(cb))) return 1;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        g_fail++;
        fprintf(stderr, "[metal] qwen38: %s failed (%s), the CPU computes it\n", what,
                cb.error ? cb.error.localizedDescription.UTF8String : "no error given");
        return 0;
    }
    return 1;
}

int q38m_gemm(float *y, const float *x, const void *w, int type, size_t rb, int S, int I, int O) {
    if (!q38m_ready() || S < 1 || !q38m_type_ok(type, I) || rb > UINT32_MAX) return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        size_t woff = 0, xb = (size_t)S * I * sizeof(float), yb = (size_t)S * O * sizeof(float);
        id<MTLBuffer> wb = q38m_view_of(w, rb * (size_t)O, &woff);
        id<MTLBuffer> xs = q38m_staging(&g_x, xb), ys = q38m_staging(&g_y, yb);
        if (wb && xs && ys) {
            memcpy(xs.contents, x, xb);
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            q38m_encode_mm(enc, wb, woff, type, rb, xs, 0, ys, 0, S, I, O);
            [enc endEncoding];
            if (q38m_wait(cb, "a matrix product")) {
                memcpy(y, ys.contents, yb);
                ok = 1;
                g_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_moe_end(void);
static int g_mp_pending(void);
float *q38m_moe_x(size_t rows, int H) {
    if (!q38m_ready()) return NULL;
    if (g_mp_pending() && (!g_mx || g_mx.length < rows * (size_t)H * sizeof(float))) q38m_moe_end();   /* no resize under a run */
    pthread_mutex_lock(&g_lock);
    id<MTLBuffer> b = q38m_staging(&g_mx, rows * (size_t)H * sizeof(float));
    pthread_mutex_unlock(&g_lock);
    return b ? (float *)b.contents : NULL;
}


static int q38m_moe_run_each(const Q38mExpert *ex, int n, int H, int I, float *out);

/* The experts' three matrices as three dispatches of q38m_moe_mm (gate; up and the SwiGLU into the
 * gate's buffer; down), over tiles of up to 32 rows of one expert: the weights reached through
 * their GPU addresses, so one dispatch spans every expert. Q38_METAL_MOE_OLD=1: an expert's
 * products a dispatch each (q38m_moe_run_each). */
/* A routed-expert run committed and not yet waited for (q38m_moe_begin .. q38m_moe_end): one at a time; its
 * results land in out at its experts' rows when it is waited for. */
static struct {
    id<MTLCommandBuffer> cb;
    uint64_t poll;
    id<MTLBuffer> yb;
    int *first, *count, n, H;
    float *out;
    double t0;
} g_mp;

static int g_mp_pending(void) { return g_mp.cb != nil; }

int q38m_moe_end(void) {
    if (!g_mp.cb) return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        if (q38m_wait_done(g_mp.cb, g_mp.poll, "a layer's routed experts")) {
            const float *ys = (const float *)g_mp.yb.contents;
            for (int e = 0; e < g_mp.n; e++)
                memcpy(g_mp.out + (size_t)g_mp.first[e] * g_mp.H, ys + (size_t)g_mp.first[e] * g_mp.H,
                       (size_t)g_mp.count[e] * g_mp.H * sizeof(float));
            ok = 1;
            g_moe_calls++;
            g_moe_experts += (unsigned long long)g_mp.n;
        }
        g_gpu_s += q38m_now() - g_mp.t0;
        g_mp.cb = nil; g_mp.poll = 0; g_mp.yb = nil;
        free(g_mp.first); g_mp.first = g_mp.count = NULL;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

/* The experts' three matrices as three dispatches of q38m_moe_mm (gate; up and the SwiGLU into the
 * gate's buffer; down), over tiles of up to 32 rows of one expert: the weights reached through
 * their GPU addresses, so one dispatch spans every expert. Committed, not waited for: q38m_moe_end
 * waits and copies the results out (a run still pending is ended first). The inputs stay in
 * q38m_moe_x's buffer until then, and their weights must not change. 1: committed. */
int q38m_moe_begin(const Q38mExpert *ex, int n, int H, int I, float *out) {
    if (g_mp.cb) q38m_moe_end();
    if (!q38m_ready() || n < 1 || !g_mx || !g_moe) return 0;
    for (int e = 0; e < n; e++)
        for (int k = 0; k < 3; k++)
            if (!q38m_type_ok(ex[e].type[k], k < 2 ? H : I) || ex[e].rb[k] > UINT32_MAX) return 0;
    int hi = 0, nt = 0;
    for (int e = 0; e < n; e++) {
        if (ex[e].first + ex[e].count > hi) hi = ex[e].first + ex[e].count;
        nt += (ex[e].count + Q38M_NR - 1) / Q38M_NR;
    }
    int *fc = (int *)malloc(sizeof(int) * 2 * (size_t)n);
    if (!fc) return 0;
    for (int e = 0; e < n; e++) { fc[e] = ex[e].first; fc[n + e] = ex[e].count; }
    if (!nt) { free(fc); return 0; }
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        size_t A = (size_t)hi;
        id<MTLBuffer> gb = q38m_staging(&g_mg, A * I * sizeof(float)), yb = q38m_staging(&g_my, A * H * sizeof(float)),
                      eb = q38m_staging(&g_mex, (size_t)3 * n * sizeof(q38m_mex)),
                      tb = q38m_staging(&g_mtile, (size_t)nt * sizeof(q38m_mtile));
        int bad = !(gb && yb && eb && tb && g_mx.length >= A * H * sizeof(float));
        id<MTLCommandBuffer> cb = bad ? nil : [g_queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;   /* serial: gate, up, down in turn */
        if (!enc) bad = 1;
        q38m_mex *et = bad ? NULL : (q38m_mex *)eb.contents;
        q38m_mtile *tt = bad ? NULL : (q38m_mtile *)tb.contents;
        int t = 0;
        for (int e = 0; e < n && !bad; e++) {
            const int O[3] = {I, I, H};
            for (int k = 0; k < 3; k++) {
                size_t woff = 0;
                id<MTLBuffer> w = q38m_view_of(ex[e].w[k], ex[e].rb[k] * (size_t)O[k], &woff);
                if (!w) { bad = 1; break; }
                if (!g_rs) [enc useResource:w usage:MTLResourceUsageRead];   /* else resident already */
                et[k * n + e] = (q38m_mex){w.gpuAddress + woff, (uint32_t)ex[e].type[k], (uint32_t)ex[e].rb[k], 0};
            }
            for (int r = 0; r < ex[e].count; r += Q38M_NR)
                tt[t++] = (q38m_mtile){(uint32_t)e, (uint32_t)(ex[e].first + r),
                                       (uint32_t)(ex[e].count - r < Q38M_NR ? ex[e].count - r : Q38M_NR), 0};
        }
        if (!bad) {
            [enc setComputePipelineState:g_moe];
            [enc setBuffer:g_tab offset:0 atIndex:1];
            [enc setBuffer:tb offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:Q38M_TGMEM atIndex:0];
            for (int k = 0; k < 3; k++) {
                const int in = k < 2 ? H : I, O = k < 2 ? I : H;
                q38m_moe_args a = {(uint32_t)in, (uint32_t)O, (uint32_t)(k == 1)};
                [enc setBuffer:eb offset:(size_t)k * n * sizeof(q38m_mex) atIndex:0];
                [enc setBuffer:k == 2 ? gb : g_mx offset:0 atIndex:2];
                [enc setBuffer:k == 2 ? yb : gb offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof a atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(nt, (O + Q38M_NO - 1) / Q38M_NO, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        if (enc) [enc endEncoding];
        uint64_t poll = cb ? q38m_commit(cb) : 0;   /* nothing was dispatched when bad: nothing waits on it */
        if (!bad) {
            g_mp.cb = cb; g_mp.poll = poll; g_mp.yb = yb; g_mp.first = fc; g_mp.count = fc + n; g_mp.n = n; g_mp.H = H;
            g_mp.out = out; g_mp.t0 = t0;
            fc = NULL;
            ok = 1;
        } else {
            g_gpu_s += q38m_now() - t0;
        }
    }
    pthread_mutex_unlock(&g_lock);
    free(fc);
    return ok;
}

int q38m_moe_run(const Q38mExpert *ex, int n, int H, int I, float *out) {
    static int old = -1;
    if (old < 0) { const char *e = getenv("Q38_METAL_MOE_OLD"); old = e && e[0] == '1'; }
    if (!q38m_ready() || n < 1 || !g_mx) return 0;
    if (old || !g_moe) return q38m_moe_run_each(ex, n, H, I, out);
    return q38m_moe_begin(ex, n, H, I, out) && q38m_moe_end();
}

static int q38m_moe_run_each(const Q38mExpert *ex, int n, int H, int I, float *out) {
    if (!q38m_ready() || n < 1 || !g_mx) return 0;
    for (int e = 0; e < n; e++)
        for (int k = 0; k < 3; k++)
            if (!q38m_type_ok(ex[e].type[k], k < 2 ? H : I) || ex[e].rb[k] > UINT32_MAX) return 0;
    int lo = ex[0].first, hi = ex[0].first + ex[0].count;
    for (int e = 1; e < n; e++) {
        if (ex[e].first < lo) lo = ex[e].first;
        if (ex[e].first + ex[e].count > hi) hi = ex[e].first + ex[e].count;
    }
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        size_t A = (size_t)hi;
        id<MTLBuffer> gb = q38m_staging(&g_mg, A * I * sizeof(float)), ub = q38m_staging(&g_mu, A * I * sizeof(float)),
                      yb = q38m_staging(&g_my, A * H * sizeof(float));
        if (gb && ub && yb && g_mx.length >= A * H * sizeof(float)) {
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            int bad = 0;
            NSMutableArray *keep = [NSMutableArray arrayWithCapacity:3 * n];
            for (int e = 0; e < n && !bad; e++) {
                if (!ex[e].count) continue;
                const int O[3] = {I, I, H};
                for (int k = 0; k < 2; k++) {
                    size_t woff = 0;
                    id<MTLBuffer> w = q38m_view_of(ex[e].w[k], ex[e].rb[k] * (size_t)O[k], &woff);
                    if (!w) { bad = 1; break; }
                    [keep addObject:w];
                    q38m_encode_mm(enc, w, woff, ex[e].type[k], ex[e].rb[k], g_mx, (size_t)ex[e].first * H * 4,
                                   k ? ub : gb, (size_t)ex[e].first * I * 4, ex[e].count, H, I);
                }
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t cnt = (uint32_t)((size_t)(hi - lo) * I);
            [enc setComputePipelineState:g_silu];
            [enc setBuffer:gb offset:(size_t)lo * I * 4 atIndex:0];
            [enc setBuffer:ub offset:(size_t)lo * I * 4 atIndex:1];
            [enc setBytes:&cnt length:sizeof cnt atIndex:2];
            [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (int e = 0; e < n && !bad; e++) {
                if (!ex[e].count) continue;
                size_t woff = 0;
                id<MTLBuffer> w = q38m_view_of(ex[e].w[2], ex[e].rb[2] * (size_t)H, &woff);
                if (!w) { bad = 1; break; }
                [keep addObject:w];
                q38m_encode_mm(enc, w, woff, ex[e].type[2], ex[e].rb[2], gb, (size_t)ex[e].first * I * 4,
                               yb, (size_t)ex[e].first * H * 4, ex[e].count, I, H);
            }
            [enc endEncoding];
            if (bad) {
                [cb commit];   /* nothing waits on it; its outputs are not read */
            } else if (q38m_wait(cb, "a layer's routed experts")) {
                const float *ys = (const float *)yb.contents;
                for (int e = 0; e < n; e++)
                    memcpy(out + (size_t)ex[e].first * H, ys + (size_t)ex[e].first * H,
                           (size_t)ex[e].count * H * sizeof(float));
                ok = 1;
                g_moe_calls++;
                g_moe_experts += (unsigned long long)n;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

typedef struct { uint32_t rows, vh, kh, kd, vd, tiled, cd, voff; } q38m_dn_args;
typedef struct { uint32_t rows, qh, kvh, d, npos, maxsel; } q38m_attn_args;

/* staging buffer i holding a copy of src (bytes), or just sized when src is NULL */
static id<MTLBuffer> q38m_put(int i, const void *src, size_t bytes) {
    id<MTLBuffer> b = q38m_staging(&g_st[i], bytes ? bytes : 4);
    if (b && src && bytes) memcpy(b.contents, src, bytes);
    return b;
}

int q38m_dn(const float *qk, const float *conv, int cd, int voff, const float *alpha, const float *beta,
            float *state, float *out, int rows, int vh, int kh, int kd, int vd, int tiled, int chunked) {
    if (!q38m_ready() || rows < 1 || kd > 128 || kd % 32 || vd % 16 || kh < 1 || vh % kh) return 0;
    if (chunked && (!g_dnc || vd % 32 || g_dnc.maxTotalThreadsPerThreadgroup < 256)) return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        size_t sb = (size_t)vh * kd * vd * sizeof(float), ob = (size_t)rows * vh * vd * sizeof(float);
        id<MTLBuffer> bq = q38m_put(0, qk, (size_t)rows * 2 * kh * kd * sizeof(float)),
                      bc = q38m_put(1, conv, (size_t)rows * cd * sizeof(float)),
                      ba = q38m_put(2, alpha, (size_t)rows * vh * sizeof(float)),
                      bb = q38m_put(3, beta, (size_t)rows * vh * sizeof(float)),
                      bs = q38m_put(4, state, sb), bo = q38m_put(5, NULL, ob);
        if (bq && bc && ba && bb && bs && bo) {
            q38m_dn_args a = {(uint32_t)rows, (uint32_t)vh, (uint32_t)kh, (uint32_t)kd, (uint32_t)vd, (uint32_t)tiled,
                              (uint32_t)cd, (uint32_t)voff};
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:chunked ? g_dnc : g_dn];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bc offset:0 atIndex:1];
            [enc setBuffer:ba offset:0 atIndex:2];
            [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:bs offset:0 atIndex:4];
            [enc setBuffer:bo offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof a atIndex:6];
            if (chunked)
                [enc dispatchThreadgroups:MTLSizeMake(vd / 32, vh, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(vd / 16, vh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            if (q38m_wait(cb, "a DeltaNet chunk")) {
                memcpy(state, bs.contents, sb);
                memcpy(out, bo.contents, ob);
                ok = 1;
                g_dn_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_attn(const float *q, const float *qraw, const float *K, const float *V, size_t kv_cap, int npos,
              const int *sel, const int *nsel, int maxsel, int S, int QH, int KVH, int D, float *out) {
    if (!q38m_ready() || S < 1 || npos < 1 || KVH < 1 || QH % KVH || D % 32 || D > 1024 ||
        (size_t)maxsel * sizeof(float) + 64 > [g_dev maxThreadgroupMemoryLength])
        return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        size_t rowb = (size_t)D * sizeof(float), kvb = (size_t)KVH * npos * rowb, ob = (size_t)S * QH * rowb;
        id<MTLBuffer> bq = q38m_put(0, q, (size_t)S * QH * rowb), br = q38m_put(1, qraw, (size_t)S * QH * 2 * rowb),
                      bk = q38m_put(2, NULL, kvb), bv = q38m_put(3, NULL, kvb),
                      bs = q38m_put(4, sel, (size_t)S * maxsel * sizeof(int)), bn = q38m_put(5, nsel, (size_t)S * sizeof(int)),
                      bo = q38m_put(6, NULL, ob);
        if (bq && br && bk && bv && bs && bn && bo) {
            for (int h = 0; h < KVH; h++) {   /* the caches' first npos rows of each KV head */
                memcpy((char *)bk.contents + (size_t)h * npos * rowb, K + (size_t)h * kv_cap * D, (size_t)npos * rowb);
                memcpy((char *)bv.contents + (size_t)h * npos * rowb, V + (size_t)h * kv_cap * D, (size_t)npos * rowb);
            }
            q38m_attn_args a = {(uint32_t)S, (uint32_t)QH, (uint32_t)KVH, (uint32_t)D, (uint32_t)npos, (uint32_t)maxsel};
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_attn];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:bk offset:0 atIndex:2];
            [enc setBuffer:bv offset:0 atIndex:3];
            [enc setBuffer:bs offset:0 atIndex:4];
            [enc setBuffer:bn offset:0 atIndex:5];
            [enc setBuffer:bo offset:0 atIndex:6];
            [enc setBytes:&a length:sizeof a atIndex:7];
            [enc setThreadgroupMemoryLength:(((size_t)maxsel * sizeof(float) + 15) & ~(size_t)15) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(S, QH, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (q38m_wait(cb, "a QSA attention chunk")) {
                memcpy(out, bo.contents, ob);
                ok = 1;
                g_attn_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

typedef struct { uint32_t rows, cd, ck, vh, kh, kd, vd, tiled, adirect; float eps; } q38m_dnl_args;

static id<MTLBuffer> q38m_dlput(int i, const void *src, size_t bytes) {
    id<MTLBuffer> b = q38m_staging(&g_dl[i], bytes ? bytes : 4);
    if (b && src && bytes) memcpy(b.contents, src, bytes);
    return b;
}

int q38m_dn_layer(const float *x, int S, int H, const Q38mMat *mqkv, const Q38mMat *mz, const Q38mMat *mb,
                  const Q38mMat *ma, const Q38mMat *mout, const float *convw, float *ring, const float *alog,
                  const float *dtbias, const float *normw, int adirect, float *state, int VH, int KH, int KD, int VD,
                  int CK, float eps, int tiled, float *y) {
    const Q38mMat *mats[5] = {mqkv, mz, mb, ma, mout};
    const int K = KH * KD, V = VH * VD, CD = 2 * K + V;
    if (!q38m_ready() || g_nloan || S < 1 || !g_dl_conv || !g_dl_l2 || !g_dl_gates || !g_dl_rmsg || CK < 2 || CK > 9 ||
        KD > 128 || KD % 32 || VD % 32 || KH < 1 || VH % KH)
        return 0;
    const int outs[5] = {CD, V, VH, VH, H}, ins[5] = {H, H, H, H, V};
    for (int k = 0; k < 5; k++)
        if (!mats[k]->w || mats[k]->rows != outs[k] || mats[k]->cols != ins[k] || !q38m_type_ok(mats[k]->type, ins[k]) ||
            mats[k]->rb > UINT32_MAX)
            return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        const size_t F = sizeof(float), sb = (size_t)VH * KD * VD * F, rb = (size_t)CD * (CK - 1) * F;
        id<MTLBuffer> bx = q38m_dlput(0, x, (size_t)S * H * F), bqkv = q38m_dlput(1, NULL, (size_t)S * CD * F),
                      bz = q38m_dlput(2, NULL, (size_t)S * V * F), bb = q38m_dlput(3, NULL, (size_t)S * VH * F),
                      ba = q38m_dlput(4, NULL, (size_t)S * VH * F), bconv = q38m_dlput(5, NULL, (size_t)S * CD * F),
                      bqk = q38m_dlput(6, NULL, (size_t)S * 2 * K * F), bal = q38m_dlput(7, NULL, (size_t)S * VH * F),
                      bbe = q38m_dlput(8, NULL, (size_t)S * VH * F), bst = q38m_dlput(9, state, sb),
                      bcore = q38m_dlput(10, NULL, (size_t)S * V * F), bnorm = q38m_dlput(11, NULL, (size_t)S * V * F),
                      bout = q38m_dlput(12, NULL, (size_t)S * H * F), bring = q38m_dlput(13, ring, rb),
                      bcw = q38m_dlput(14, convw, (size_t)CD * CK * F), balog = q38m_dlput(15, alog, (size_t)VH * F),
                      bdt = q38m_dlput(16, dtbias, (size_t)VH * F), bnw = q38m_dlput(17, normw, (size_t)VD * F);
        id<MTLBuffer> wv[5];
        size_t wo[5];
        int have = bx && bqkv && bz && bb && ba && bconv && bqk && bal && bbe && bst && bcore && bnorm && bout && bring &&
                   bcw && balog && bdt && bnw;
        for (int k = 0; k < 5 && have; k++) {
            wv[k] = q38m_view_of(mats[k]->w, mats[k]->rb * (size_t)outs[k], &wo[k]);
            if (!wv[k]) have = 0;
        }
        if (have) {
            q38m_dnl_args a = {(uint32_t)S, (uint32_t)CD, (uint32_t)CK, (uint32_t)VH, (uint32_t)KH, (uint32_t)KD,
                               (uint32_t)VD, (uint32_t)tiled, (uint32_t)adirect, eps};
            q38m_dn_args r = {(uint32_t)S, (uint32_t)VH, (uint32_t)KH, (uint32_t)KD, (uint32_t)VD, (uint32_t)tiled,
                              (uint32_t)CD, (uint32_t)(2 * K)};
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];   /* serial: each step sees the last */
            id<MTLBuffer> projo[4] = {bqkv, bz, bb, ba};
            for (int k = 0; k < 4; k++)
                q38m_encode_mm(enc, wv[k], wo[k], mats[k]->type, mats[k]->rb, bx, 0, projo[k], 0, S, H, outs[k]);
            [enc setComputePipelineState:g_dl_conv];
            [enc setBuffer:bqkv offset:0 atIndex:0];
            [enc setBuffer:bcw offset:0 atIndex:1];
            [enc setBuffer:bring offset:0 atIndex:2];
            [enc setBuffer:bconv offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof a atIndex:4];
            [enc dispatchThreads:MTLSizeMake(CD, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:g_dl_l2];
            [enc setBuffer:bconv offset:0 atIndex:0];
            [enc setBuffer:bqk offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * KH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:g_dl_gates];
            [enc setBuffer:bb offset:0 atIndex:0];
            [enc setBuffer:ba offset:0 atIndex:1];
            [enc setBuffer:balog offset:0 atIndex:2];
            [enc setBuffer:bdt offset:0 atIndex:3];
            [enc setBuffer:bal offset:0 atIndex:4];
            [enc setBuffer:bbe offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof a atIndex:6];
            [enc dispatchThreads:MTLSizeMake((size_t)S * VH, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:g_dn];
            [enc setBuffer:bqk offset:0 atIndex:0];
            [enc setBuffer:bconv offset:0 atIndex:1];
            [enc setBuffer:bal offset:0 atIndex:2];
            [enc setBuffer:bbe offset:0 atIndex:3];
            [enc setBuffer:bst offset:0 atIndex:4];
            [enc setBuffer:bcore offset:0 atIndex:5];
            [enc setBytes:&r length:sizeof r atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(VD / 16, VH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:g_dl_rmsg];
            [enc setBuffer:bcore offset:0 atIndex:0];
            [enc setBuffer:bz offset:0 atIndex:1];
            [enc setBuffer:bnw offset:0 atIndex:2];
            [enc setBuffer:bnorm offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof a atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * VH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q38m_encode_mm(enc, wv[4], wo[4], mats[4]->type, mats[4]->rb, bnorm, 0, bout, 0, S, V, H);
            [enc endEncoding];
            if (q38m_wait(cb, "a DeltaNet layer")) {
                memcpy(y, bout.contents, (size_t)S * H * F);
                memcpy(state, bst.contents, sb);
                memcpy(ring, bring.contents, rb);
                ok = 1;
                g_dnl_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_ffn(const float *x, int S, int H, int SI, const Q38mMat *mg, const Q38mMat *mu, const Q38mMat *md, float *y) {
    const Q38mMat *mats[3] = {mg, mu, md};
    const int outs[3] = {SI, SI, H}, ins[3] = {H, H, SI};
    if (!q38m_ready() || !g_moe || q38m_mm_old() || S <= 8 || (S + Q38M_NR - 1) / Q38M_NR > 256) return 0;
    for (int k = 0; k < 3; k++)
        if (!mats[k]->w || mats[k]->rows != outs[k] || mats[k]->cols != ins[k] || !q38m_type_ok(mats[k]->type, ins[k]) ||
            mats[k]->rb > UINT32_MAX)
            return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        const size_t F = sizeof(float);
        id<MTLBuffer> bx = q38m_staging(&g_fx, (size_t)S * H * F), bh = q38m_staging(&g_fh, (size_t)S * SI * F),
                      by = q38m_staging(&g_fy, (size_t)S * H * F);
        id<MTLBuffer> wv[3];
        size_t wo[3];
        int have = bx && bh && by;
        for (int k = 0; k < 3 && have; k++)
            if (!(wv[k] = q38m_view_of(mats[k]->w, mats[k]->rb * (size_t)outs[k], &wo[k]))) have = 0;
        if (have) {
            memcpy(bx.contents, x, (size_t)S * H * F);
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];   /* serial: gate, up, down in turn */
            q38m_encode_mm(enc, wv[0], wo[0], mats[0]->type, mats[0]->rb, bx, 0, bh, 0, S, H, SI);
            q38m_encode_mm_act(enc, wv[1], wo[1], mats[1]->type, mats[1]->rb, bx, 0, bh, 0, S, H, SI, 1);
            q38m_encode_mm(enc, wv[2], wo[2], mats[2]->type, mats[2]->rb, bh, 0, by, 0, S, SI, H);
            [enc endEncoding];
            if (q38m_wait(cb, "a shared expert")) {
                memcpy(y, by.contents, (size_t)S * H * F);
                ok = 1;
                g_ffn_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

typedef struct { uint32_t rows, h, c, r; float eps; } q38m_gr_args;

int q38m_gr_read(const float *hyper, int S, int H, int C, int R, const float *normw, const Q38mMat *down,
                 const Q38mMat *up, const Q38mMat *inject, float eps, float *mixed, float *inj) {
    const int W = C * H;
    const Q38mMat *mats[3] = {down, up, inject};
    const int outs[3] = {R, W, C}, ins[3] = {W, R, W};
    if (!q38m_ready() || !g_moe || q38m_mm_old() || !g_gr_rms || !g_gr_silu || !g_gr_mix || !g_gr_inj || (S <= 8 && !g_vmr[4]) ||
        (S + Q38M_NR - 1) / Q38M_NR > 256 || C < 1 || H % 32)
        return 0;
    for (int k = 0; k < 3; k++) {
        if (k == 2 && !inj) break;
        if (!mats[k]->w || mats[k]->rows != outs[k] || mats[k]->cols != ins[k] || !q38m_type_ok(mats[k]->type, ins[k]) ||
            mats[k]->rb > UINT32_MAX)
            return 0;
    }
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        double t0 = q38m_now();
        const size_t F = sizeof(float);
        id<MTLBuffer> bh = q38m_staging(&g_gr[0], (size_t)S * W * F), bn = q38m_staging(&g_gr[1], (size_t)S * W * F),
                      bl = q38m_staging(&g_gr[2], (size_t)S * R * F), bm = q38m_staging(&g_gr[3], (size_t)S * W * F),
                      bo = q38m_staging(&g_gr[4], (size_t)S * H * F), bi = q38m_staging(&g_gr[5], (size_t)S * C * F + 4);
        id<MTLBuffer> wv[3];
        size_t wo[3], nwo = 0;
        id<MTLBuffer> nwb = q38m_view_of(normw, (size_t)W * F, &nwo);
        int have = bh && bn && bl && bm && bo && bi && nwb;
        for (int k = 0; k < 3 && have; k++) {
            if (k == 2 && !inj) break;
            if (!(wv[k] = q38m_view_of(mats[k]->w, mats[k]->rb * (size_t)outs[k], &wo[k]))) have = 0;
        }
        if (have) {
            memcpy(bh.contents, hyper, (size_t)S * W * F);
            q38m_gr_args a = {(uint32_t)S, (uint32_t)H, (uint32_t)C, (uint32_t)R, eps};
            id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];   /* serial: each step sees the last */
            [enc setComputePipelineState:g_gr_rms];
            [enc setBuffer:bh offset:0 atIndex:0];
            [enc setBuffer:nwb offset:nwo atIndex:1];
            [enc setBuffer:bn offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q38m_encode_mm(enc, wv[0], wo[0], down->type, down->rb, bn, 0, bl, 0, S, W, R);
            [enc setComputePipelineState:g_gr_silu];
            [enc setBuffer:bl offset:0 atIndex:0];
            [enc setBytes:&a length:sizeof a atIndex:1];
            [enc dispatchThreads:MTLSizeMake((size_t)S * R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q38m_encode_mm(enc, wv[1], wo[1], up->type, up->rb, bl, 0, bm, 0, S, R, W);
            [enc setComputePipelineState:g_gr_mix];
            [enc setBuffer:bm offset:0 atIndex:0];
            [enc setBuffer:bn offset:0 atIndex:1];
            [enc setBuffer:bo offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc dispatchThreads:MTLSizeMake((size_t)S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (inj) {
                q38m_encode_mm(enc, wv[2], wo[2], inject->type, inject->rb, bn, 0, bi, 0, S, W, C);
                [enc setComputePipelineState:g_gr_inj];
                [enc setBuffer:bi offset:0 atIndex:0];
                [enc setBytes:&a length:sizeof a atIndex:1];
                [enc dispatchThreads:MTLSizeMake((size_t)S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding];
            if (q38m_wait(cb, "a hyper-connection read")) {
                memcpy(mixed, bo.contents, (size_t)S * H * F);
                if (inj) memcpy(inj, bi.contents, (size_t)S * C * F);
                ok = 1;
                g_gr_calls++;
            }
        }
        g_gpu_s += q38m_now() - t0;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

/* ---- Decode on the GPU (q38m_dec_*): a decode step's layers in a few command buffers ----------
 * The ops encode into the step's open command buffer (made on the first op after a flush, retaining
 * what it binds); q38m_dec_flush runs it and waits. The scratch buffers are shared memory the CPU
 * reads and writes between flushes. Every op returns 0 when it does not encode (no pipeline, a
 * type the kernels do not read, a view it cannot make): what was encoded before it stays. */
typedef struct { uint64_t p[4]; uint32_t n, pad[3]; } q38m_snap_c;
typedef struct { uint32_t ex, first, n, pad; } q38m_vtile_c;
typedef struct { uint32_t in, out, act, gather; } q38m_vargs_c;
typedef struct { uint32_t rows, h, k, shared, acc; } q38m_sum_args_c;
typedef struct { uint32_t rows, e, k, norm; } q38m_route_args_c;
typedef struct { uint32_t rows, h, c, r; float eps; } q38m_gr_args_c;
typedef struct { uint32_t rows, cd, ck, vh, kh, kd, vd, tiled, adirect; float eps; } q38m_dnl_args_c;
typedef struct { uint32_t rows, vh, kh, kd, vd, tiled, cd, voff; } q38m_dn_args_c;

int q38m_dec_ready(void) {
    return q38m_ready() && g_gr_apply && g_moe_vec && g_moe_sum && g_dl_conv_snap && g_dn_snap && g_vmr[1] && g_vmr[2] && g_vmr[3] && g_vmr[4] && g_vec && g_gr_rms &&
           g_gr_silu && g_gr_mix && g_gr_inj && g_dl_l2 && g_dl_gates && g_dl_rmsg && g_silu;
}

float *q38m_dec_buf(int bi, size_t floats) {
    if (bi < 0 || bi >= Q38M_DEC_BUFS || !q38m_ready()) return NULL;
    pthread_mutex_lock(&g_lock);
    if (g_denc && !(g_db[bi] && g_db[bi].length >= (floats ? floats : 1) * sizeof(float))) {
        pthread_mutex_unlock(&g_lock);
        return NULL;   /* not while a step's ops are encoded */
    }
    id<MTLBuffer> b = q38m_staging(&g_db[bi], (floats ? floats : 1) * sizeof(float));
    pthread_mutex_unlock(&g_lock);
    return b ? (float *)b.contents : NULL;
}

static id<MTLComputeCommandEncoder> q38m_dec_enc(void) {
    if (!g_denc) {
        g_dcb = [g_queue commandBuffer];
        g_denc = [g_dcb computeCommandEncoder];
    }
    return g_denc;
}

static id<MTLBuffer> q38m_dec_sc(int i, size_t bytes) { return q38m_staging(&g_dsc[i], bytes ? bytes : 4); }

static int q38m_dec_type_ok(const Q38mMat *m) {
    return m->type == Q38M_I8ROW ? m->sc && m->cols % 4 == 0 && m->rb == (size_t)m->cols : q38m_type_ok(m->type, m->cols);
}
static int q38m_mat_ok(const Q38mMat *m, int rows, int cols) {
    return m && m->w && m->rows == rows && m->cols == cols && q38m_dec_type_ok(m) && m->rb <= UINT32_MAX;
}

/* q38m_vec_mr over S rows (offsets in bytes): a row of weights decoded once for up to 4 rows of x; a SIMD
 * group a row, or for few outputs (fewer than the GPU's lanes would keep busy) ns of them, about 1 KB of
 * the row each (Q38_METAL_DEC_NS sets ns, tests). sv: the scales of Q38M_I8ROW rows. */
static void q38m_encode_vec(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wv, size_t wo, int type, size_t rb, int O,
                            int I, id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff, int S, id<MTLBuffer> sv,
                            size_t so) {
    static int ns_env = -1;
    if (ns_env < 0) { const char *e = getenv("Q38_METAL_DEC_NS"); ns_env = e ? atoi(e) : 0; }
    int ns = 1;
    if (O < 1024) {
        ns = (int)(rb / 1024);
        if (ns > 16) ns = 16;
        if (ns < 1) ns = 1;
    }
    if (ns_env > 0) ns = ns_env > 16 ? 16 : ns_env;
    for (int r0 = 0; r0 < S; r0 += 4) {
        const int n = S - r0 < 4 ? S - r0 : 4;
        /* no more lanes than the pipeline takes (its registers: fewer for some row counts) */
        while (ns > 1 && (NSUInteger)(32 * ns) > g_vmr[n].maxTotalThreadsPerThreadgroup) ns /= 2;
        uint32_t a[6] = {(uint32_t)n, (uint32_t)I, (uint32_t)O, (uint32_t)type, (uint32_t)rb, (uint32_t)ns};
        [enc setComputePipelineState:g_vmr[n]];
        [enc setBuffer:wv offset:wo atIndex:0];
        [enc setBuffer:g_tab offset:0 atIndex:1];
        [enc setBuffer:x offset:xoff + (size_t)r0 * I * sizeof(float) atIndex:2];
        [enc setBuffer:y offset:yoff + (size_t)r0 * O * sizeof(float) atIndex:3];
        [enc setBytes:a length:sizeof a atIndex:4];
        [enc setBuffer:sv ? sv : g_tab offset:sv ? so : 0 atIndex:5];
        [enc setThreadgroupMemoryLength:256 atIndex:0];
        if (ns > 1)
            [enc dispatchThreadgroups:MTLSizeMake(O, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * ns, 1, 1)];
        else
            [enc dispatchThreadgroups:MTLSizeMake((O + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

/* y[S][O] (+ yoff floats) = x[S][I] (+ xoff) . w^T on encoder enc */
static int q38m_dec_mm_enc(id<MTLComputeCommandEncoder> enc, const Q38mMat *w, id<MTLBuffer> x, size_t xoff,
                           id<MTLBuffer> y, size_t yoff, int S) {
    size_t wo = 0;
    id<MTLBuffer> wv = q38m_view_of(w->w, w->rb * (size_t)w->rows, &wo);
    if (!wv) return 0;
    if (!g_rs) [enc useResource:wv usage:MTLResourceUsageRead];
    id<MTLBuffer> sv = nil;
    size_t so = 0;
    if (w->type == Q38M_I8ROW) {
        sv = q38m_view_of(w->sc, (size_t)w->rows * sizeof(float), &so);
        if (!sv) return 0;
        if (!g_rs) [enc useResource:sv usage:MTLResourceUsageRead];
    }
    q38m_encode_vec(enc, wv, wo, w->type, w->rb, w->rows, w->cols, x, xoff * sizeof(float), y, yoff * sizeof(float), S, sv, so);
    return 1;
}

int q38m_dec_mm(const Q38mMat *w, int x, size_t xoff, int y, size_t yoff, int S) {
    if (!q38m_dec_ready() || S < 1 || S > 8 || !w || !w->w || !q38m_dec_type_ok(w) || w->rb > UINT32_MAX ||
        x < 0 || y < 0 || x >= Q38M_DEC_BUFS || y >= Q38M_DEC_BUFS || !g_db[x] || !g_db[y])
        return 0;
    pthread_mutex_lock(&g_lock);
    int ok;
    @autoreleasepool { ok = q38m_dec_mm_enc(q38m_dec_enc(), w, g_db[x], xoff, g_db[y], yoff, S); }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_gr_read(int hyper, int S, int H, int C, int R, const float *normw, const Q38mMat *down, const Q38mMat *up,
                     const Q38mMat *inject, float eps, int mixed, int inj) {
    const int W = C * H;
    if (!q38m_dec_ready() || S < 1 || S > 8 || C < 1 || H % 32 || !q38m_mat_ok(down, R, W) || !q38m_mat_ok(up, W, R) ||
        (inject && !q38m_mat_ok(inject, C, W)) || !g_db[hyper] || !g_db[mixed] || (inject && !g_db[inj]))
        return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t F = sizeof(float);
        size_t nwo = 0;
        id<MTLBuffer> nwb = q38m_view_of(normw, (size_t)W * F, &nwo);
        id<MTLBuffer> bn = q38m_dec_sc(0, (size_t)8 * W * F), bl = q38m_dec_sc(1, (size_t)8 * R * F),
                      bm = q38m_dec_sc(2, (size_t)8 * W * F);
        if (nwb && bn && bl && bm) {
            id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
            if (!g_rs) [enc useResource:nwb usage:MTLResourceUsageRead];
            q38m_gr_args_c a = {(uint32_t)S, (uint32_t)H, (uint32_t)C, (uint32_t)R, eps};
            [enc setComputePipelineState:g_gr_rms];
            [enc setBuffer:g_db[hyper] offset:0 atIndex:0];
            [enc setBuffer:nwb offset:nwo atIndex:1];
            [enc setBuffer:bn offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ok = q38m_dec_mm_enc(enc, down, bn, 0, bl, 0, S);
            if (ok) {
                [enc setComputePipelineState:g_gr_silu];
                [enc setBuffer:bl offset:0 atIndex:0];
                [enc setBytes:&a length:sizeof a atIndex:1];
                [enc dispatchThreads:MTLSizeMake((size_t)S * R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ok = q38m_dec_mm_enc(enc, up, bl, 0, bm, 0, S);
            }
            if (ok) {
                [enc setComputePipelineState:g_gr_mix];
                [enc setBuffer:bm offset:0 atIndex:0];
                [enc setBuffer:bn offset:0 atIndex:1];
                [enc setBuffer:g_db[mixed] offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof a atIndex:3];
                [enc dispatchThreads:MTLSizeMake((size_t)S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (ok && inject) {
                ok = q38m_dec_mm_enc(enc, inject, bn, 0, g_db[inj], 0, S);
                if (ok) {
                    [enc setComputePipelineState:g_gr_inj];
                    [enc setBuffer:g_db[inj] offset:0 atIndex:0];
                    [enc setBytes:&a length:sizeof a atIndex:1];
                    [enc dispatchThreads:MTLSizeMake((size_t)S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_gr_apply(int hyper, int block, int inj, int S, int H, int C) {
    if (!q38m_dec_ready() || !g_db[hyper] || !g_db[block] || !g_db[inj]) return 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        q38m_gr_args_c a = {(uint32_t)S, (uint32_t)H, (uint32_t)C, 0, 0.f};
        [enc setComputePipelineState:g_gr_apply];
        [enc setBuffer:g_db[hyper] offset:0 atIndex:0];
        [enc setBuffer:g_db[block] offset:0 atIndex:1];
        [enc setBuffer:g_db[inj] offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof a atIndex:3];
        [enc dispatchThreads:MTLSizeMake((size_t)S * C * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    pthread_mutex_unlock(&g_lock);
    return 1;
}

int q38m_dec_ffn(int x, int S, int H, int SI, const Q38mMat *gate, const Q38mMat *up, const Q38mMat *down, int y) {
    if (!q38m_dec_ready() || S < 1 || S > 8 || !q38m_mat_ok(gate, SI, H) || !q38m_mat_ok(up, SI, H) ||
        !q38m_mat_ok(down, H, SI) || !g_db[x] || !g_db[y])
        return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t F = sizeof(float);
        id<MTLBuffer> bg = q38m_dec_sc(3, (size_t)8 * SI * F), bu = q38m_dec_sc(4, (size_t)8 * SI * F);
        if (bg && bu) {
            id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
            ok = q38m_dec_mm_enc(enc, gate, g_db[x], 0, bg, 0, S) && q38m_dec_mm_enc(enc, up, g_db[x], 0, bu, 0, S);
            if (ok) {
                uint32_t n = (uint32_t)S * SI;
                [enc setComputePipelineState:g_silu];
                [enc setBuffer:bg offset:0 atIndex:0];
                [enc setBuffer:bu offset:0 atIndex:1];
                [enc setBytes:&n length:sizeof n atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ok = q38m_dec_mm_enc(enc, down, bg, 0, g_db[y], 0, S);
            }
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

/* a float array's view (weights' vectors, the DeltaNet state); 0 when none */
static id<MTLBuffer> q38m_dec_view(id<MTLComputeCommandEncoder> enc, const void *p, size_t bytes, size_t *off,
                                   MTLResourceUsage use) {
    id<MTLBuffer> b = q38m_view_of(p, bytes, off);
    if (b && !g_rs) [enc useResource:b usage:use];
    return b;
}

int q38m_dec_dn(int x, int S, int H, const Q38mMat *mqkv, const Q38mMat *mz, const Q38mMat *mb, const Q38mMat *ma,
                const Q38mMat *mout, const float *convw, float *ring, const float *alog, const float *dtbias,
                const float *normw, int adirect, float *state, float *const *snap_state, float *const *snap_ring,
                int nsnap, int VH, int KH, int KD, int VD, int CK, float eps, int tiled, int y) {
    const int K = KH * KD, V = VH * VD, CD = 2 * K + V;
    if (!q38m_dec_ready() || S < 1 || S > 8 || nsnap < 0 || nsnap > 4 || nsnap > S || CK < 2 || CK > 9 || KD > 128 ||
        KD % 32 || VD % 16 || KH < 1 || VH % KH || !q38m_mat_ok(mqkv, CD, H) || !q38m_mat_ok(mz, V, H) ||
        !q38m_mat_ok(mb, VH, H) || !q38m_mat_ok(ma, VH, H) || !q38m_mat_ok(mout, H, V) || !g_db[x] || !g_db[y])
        return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t F = sizeof(float), sb = (size_t)VH * KD * VD * F, rb = (size_t)CD * (CK - 1) * F;
        id<MTLBuffer> bqkv = q38m_dec_sc(5, 8 * (size_t)CD * F), bz = q38m_dec_sc(6, 8 * (size_t)V * F),
                      bb = q38m_dec_sc(7, 8 * (size_t)VH * F), ba = q38m_dec_sc(8, 8 * (size_t)VH * F),
                      bconv = q38m_dec_sc(9, 8 * (size_t)CD * F), bqk = q38m_dec_sc(10, 8 * (size_t)2 * K * F),
                      bal = q38m_dec_sc(11, 8 * (size_t)VH * F), bbe = q38m_dec_sc(12, 8 * (size_t)VH * F),
                      bcore = q38m_dec_sc(13, 8 * (size_t)V * F), bnorm = q38m_dec_sc(14, 8 * (size_t)V * F);
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        size_t ost = 0, orr = 0, ocw = 0, oal = 0, odt = 0, onw = 0;
        id<MTLBuffer> bst = q38m_dec_view(enc, state, sb, &ost, MTLResourceUsageRead | MTLResourceUsageWrite),
                      bring = q38m_dec_view(enc, ring, rb, &orr, MTLResourceUsageRead | MTLResourceUsageWrite),
                      bcw = q38m_dec_view(enc, convw, (size_t)CD * CK * F, &ocw, MTLResourceUsageRead),
                      balog = q38m_dec_view(enc, alog, (size_t)VH * F, &oal, MTLResourceUsageRead),
                      bdt = q38m_dec_view(enc, dtbias, (size_t)VH * F, &odt, MTLResourceUsageRead),
                      bnw = q38m_dec_view(enc, normw, (size_t)VD * F, &onw, MTLResourceUsageRead);
        q38m_snap_c sst = {{0}, (uint32_t)nsnap, {0}}, srg = {{0}, (uint32_t)nsnap, {0}};
        int have = bqkv && bz && bb && ba && bconv && bqk && bal && bbe && bcore && bnorm && bst && bring && bcw && balog &&
                   bdt && bnw;
        for (int r = 0; r < nsnap && have; r++) {
            size_t o1 = 0, o2 = 0;
            id<MTLBuffer> v1 = q38m_dec_view(enc, snap_state[r], sb, &o1, MTLResourceUsageWrite),
                          v2 = q38m_dec_view(enc, snap_ring[r], rb, &o2, MTLResourceUsageWrite);
            if (!v1 || !v2) { have = 0; break; }
            sst.p[r] = v1.gpuAddress + o1;
            srg.p[r] = v2.gpuAddress + o2;
        }
        const Q38mMat *proj[4] = {mqkv, mz, mb, ma};
        id<MTLBuffer> projo[4] = {bqkv, bz, bb, ba};
        for (int k = 0; k < 4 && have; k++)
            if (!q38m_dec_mm_enc(enc, proj[k], g_db[x], 0, projo[k], 0, S)) have = 0;
        if (have) {
            q38m_dnl_args_c a = {(uint32_t)S, (uint32_t)CD, (uint32_t)CK, (uint32_t)VH, (uint32_t)KH, (uint32_t)KD,
                                 (uint32_t)VD, (uint32_t)tiled, (uint32_t)adirect, eps};
            q38m_dn_args_c r = {(uint32_t)S, (uint32_t)VH, (uint32_t)KH, (uint32_t)KD, (uint32_t)VD, (uint32_t)tiled,
                                (uint32_t)CD, (uint32_t)(2 * K)};
            [enc setComputePipelineState:g_dl_conv_snap];
            [enc setBuffer:bqkv offset:0 atIndex:0];
            [enc setBuffer:bcw offset:ocw atIndex:1];
            [enc setBuffer:bring offset:orr atIndex:2];
            [enc setBuffer:bconv offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof a atIndex:4];
            [enc setBytes:&srg length:sizeof srg atIndex:5];
            [enc dispatchThreads:MTLSizeMake(CD, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:g_dl_l2];
            [enc setBuffer:bconv offset:0 atIndex:0];
            [enc setBuffer:bqk offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * KH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:g_dl_gates];
            [enc setBuffer:bb offset:0 atIndex:0];
            [enc setBuffer:ba offset:0 atIndex:1];
            [enc setBuffer:balog offset:oal atIndex:2];
            [enc setBuffer:bdt offset:odt atIndex:3];
            [enc setBuffer:bal offset:0 atIndex:4];
            [enc setBuffer:bbe offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof a atIndex:6];
            [enc dispatchThreads:MTLSizeMake((size_t)S * VH, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:g_dn_snap];
            [enc setBuffer:bqk offset:0 atIndex:0];
            [enc setBuffer:bconv offset:0 atIndex:1];
            [enc setBuffer:bal offset:0 atIndex:2];
            [enc setBuffer:bbe offset:0 atIndex:3];
            [enc setBuffer:bst offset:ost atIndex:4];
            [enc setBuffer:bcore offset:0 atIndex:5];
            [enc setBytes:&r length:sizeof r atIndex:6];
            [enc setBytes:&sst length:sizeof sst atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(VD / 16, VH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:g_dl_rmsg];
            [enc setBuffer:bcore offset:0 atIndex:0];
            [enc setBuffer:bz offset:0 atIndex:1];
            [enc setBuffer:bnw offset:onw atIndex:2];
            [enc setBuffer:bnorm offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof a atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * VH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ok = q38m_dec_mm_enc(enc, mout, bnorm, 0, g_db[y], 0, S);
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_experts(const Q38mExpert *ex, int n, const int *xrow, int na, int x, int H, int I, int eo) {
    if (!q38m_dec_ready() || n < 1 || n > 64 || na < 1 || na > 64 || !g_db[x] || !g_db[eo]) return 0;
    for (int e = 0; e < n; e++)
        for (int k = 0; k < 3; k++)
            if (!q38m_type_ok(ex[e].type[k], k < 2 ? H : I) || ex[e].type[k] == 0 || ex[e].type[k] == 1 ||
                ex[e].type[k] == 30 || ex[e].rb[k] > UINT32_MAX)
                return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t F = sizeof(float);
        id<MTLBuffer> bg = q38m_dec_sc(15, (size_t)64 * I * F);
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        q38m_mex et[3][64];
        q38m_vtile_c tt[64];
        uint32_t rows[64];
        int have = bg != nil;
        for (int e = 0; e < n && have; e++) {
            const int O[3] = {I, I, H};
            for (int k = 0; k < 3; k++) {
                size_t wo = 0;
                id<MTLBuffer> w = q38m_view_of(ex[e].w[k], ex[e].rb[k] * (size_t)O[k], &wo);
                if (!w) { have = 0; break; }
                if (!g_rs) [enc useResource:w usage:MTLResourceUsageRead];
                et[k][e] = (q38m_mex){w.gpuAddress + wo, (uint32_t)ex[e].type[k], (uint32_t)ex[e].rb[k], 0};
            }
            tt[e] = (q38m_vtile_c){(uint32_t)e, (uint32_t)ex[e].first, (uint32_t)ex[e].count, 0};
        }
        for (int a = 0; a < na; a++) rows[a] = (uint32_t)xrow[a];
        if (have) {
            [enc setComputePipelineState:g_moe_vec];
            [enc setBuffer:g_tab offset:0 atIndex:1];
            [enc setBytes:tt length:(size_t)n * sizeof tt[0] atIndex:4];
            [enc setBytes:rows length:(size_t)na * sizeof rows[0] atIndex:6];
            for (int k = 0; k < 3; k++) {
                const int in = k < 2 ? H : I, O = k < 2 ? I : H;
                q38m_vargs_c va = {(uint32_t)in, (uint32_t)O, (uint32_t)(k == 1), (uint32_t)(k < 2)};
                [enc setBytes:et[k] length:(size_t)n * sizeof(q38m_mex) atIndex:0];
                [enc setBuffer:k < 2 ? g_db[x] : bg offset:0 atIndex:2];
                [enc setBuffer:k < 2 ? bg : g_db[eo] offset:0 atIndex:3];
                [enc setBytes:&va length:sizeof va atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((O + 3) / 4, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            ok = 1;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_sum(int eo, int shared, int sgl, int block, const int *pos, const float *gate, int S, int H, int K,
                 int with_shared, int acc) {
    if (!q38m_dec_ready() || S < 1 || S > 8 || K > 16 || !g_db[block] || (K && !g_db[eo]) ||
        (with_shared && (!g_db[shared] || !g_db[sgl])))
        return 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        int pz[128];
        float gz[128];
        for (int i = 0; i < S * K; i++) { pz[i] = pos[i]; gz[i] = gate[i]; }
        if (!K) { pz[0] = -1; gz[0] = 0.f; }
        q38m_sum_args_c a = {(uint32_t)S, (uint32_t)H, (uint32_t)K, (uint32_t)with_shared, (uint32_t)acc};
        [enc setComputePipelineState:g_moe_sum];
        [enc setBuffer:g_db[K ? eo : block] offset:0 atIndex:0];
        [enc setBuffer:g_db[with_shared ? shared : block] offset:0 atIndex:1];
        [enc setBuffer:g_db[with_shared ? sgl : block] offset:0 atIndex:2];
        [enc setBuffer:g_db[block] offset:0 atIndex:3];
        [enc setBytes:pz length:(size_t)(S * K ? S * K : 1) * sizeof(int) atIndex:4];
        [enc setBytes:gz length:(size_t)(S * K ? S * K : 1) * sizeof(float) atIndex:5];
        [enc setBytes:&a length:sizeof a atIndex:6];
        [enc dispatchThreads:MTLSizeMake((size_t)S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    pthread_mutex_unlock(&g_lock);
    return 1;
}

/* ---- The router on the GPU (Q38_METAL_ROUTE): a layer whose every expert is in RAM keeps one table
 * of their three matrices' GPU addresses (g_etab[slot], [3][E] q38m_mex), so the softmax, the top k,
 * the grouping by expert, the experts and their sum encode after the router's product in the same
 * command buffer: no wait for the CPU to pick. The picks land in g_ridx / g_rgate at record rec (a
 * layer of the step) for the CPU to replay the statistics after the flush. Needs the residency set
 * (macOS 15): the table's weights are reached through their addresses, never bound. */
#define Q38M_RREC 128
#define Q38M_RSTRIDE 64   /* ints a record: 256 bytes, a constant buffer's offset alignment */
static id<MTLBuffer> g_ridx, g_rgate;
static unsigned long long g_route_layers;

int q38m_dec_route_ready(void) {
    if (!q38m_dec_ready() || !g_route || !g_rs || g_route.maxTotalThreadsPerThreadgroup < 256) return 0;
    pthread_mutex_lock(&g_lock);
    if (!g_ridx) g_ridx = [g_dev newBufferWithLength:(size_t)Q38M_RREC * Q38M_RSTRIDE * sizeof(int) options:MTLResourceStorageModeShared];
    if (!g_rgate) g_rgate = [g_dev newBufferWithLength:(size_t)Q38M_RREC * Q38M_RSTRIDE * sizeof(float) options:MTLResourceStorageModeShared];
    int ok = g_ridx && g_rgate;
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_etab(int slot, const Q38mExpert *ex, int E, int H, int I) {
    if (slot < 0 || slot >= Q38M_ETABS || E < 1 || E > 512 || !q38m_dec_route_ready()) return 0;
    for (int e = 0; e < E; e++)
        for (int k = 0; k < 3; k++)
            if (!ex[e].w[k] || !q38m_type_ok(ex[e].type[k], k < 2 ? H : I) || ex[e].type[k] == 0 || ex[e].type[k] == 1 ||
                ex[e].type[k] == 30 || ex[e].rb[k] > UINT32_MAX)
                return 0;
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t bytes = (size_t)3 * E * sizeof(q38m_mex);
        id<MTLBuffer> b = g_etab[slot];
        if (!b || b.length < bytes) b = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) {
            q38m_mex *et = (q38m_mex *)b.contents;
            ok = 1;
            for (int e = 0; e < E && ok; e++) {
                const int O[3] = {I, I, H};
                for (int k = 0; k < 3; k++) {
                    size_t wo = 0;
                    id<MTLBuffer> w = q38m_view_of(ex[e].w[k], ex[e].rb[k] * (size_t)O[k], &wo);
                    if (!w) { ok = 0; break; }
                    et[(size_t)k * E + e] = (q38m_mex){w.gpuAddress + wo, (uint32_t)ex[e].type[k], (uint32_t)ex[e].rb[k], 0};
                }
            }
            if (ok) { g_etab[slot] = b; g_etab_e[slot] = E; }
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

void q38m_dec_etab_drop(void) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < Q38M_ETABS; i++) g_etab_e[i] = 0;
    pthread_mutex_unlock(&g_lock);
}

int q38m_dec_route(int slot, int logits, int S, int E, int K, int norm, int x, int H, int I, int eo, int shared, int sgl,
                   int block, int rec) {
    const int np = S * K;
    if (slot < 0 || slot >= Q38M_ETABS || g_etab_e[slot] != E || !g_etab[slot] || rec < 0 || rec >= Q38M_RREC || S < 1 ||
        S > 8 || K < 1 || K > 32 || np > Q38M_RSTRIDE || E > 512 || !g_ridx || !g_rgate || !g_db[logits] || !g_db[x] ||
        !g_db[eo] || !g_db[shared] || !g_db[sgl] || !g_db[block])
        return 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        const size_t F = sizeof(float), ro = (size_t)rec * Q38M_RSTRIDE * sizeof(int);
        id<MTLBuffer> bg = q38m_dec_sc(15, (size_t)64 * I * F), bt = q38m_dec_sc(19, (size_t)64 * sizeof(q38m_vtile_c)),
                      bp = q38m_dec_sc(20, 64 * sizeof(int)), bx = q38m_dec_sc(21, 64 * sizeof(uint32_t)),
                      bd = q38m_dec_sc(22, 8 * sizeof(uint32_t));
        if (!bg || !bt || !bp || !bx || !bd) { pthread_mutex_unlock(&g_lock); return 0; }
        const uint32_t io[2] = {(uint32_t)I, (uint32_t)H};
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        q38m_route_args_c ra = {(uint32_t)S, (uint32_t)E, (uint32_t)K, (uint32_t)(norm != 0)};
        [enc setComputePipelineState:g_route];
        [enc setBuffer:g_db[logits] offset:0 atIndex:0];
        [enc setBuffer:g_ridx offset:ro atIndex:1];
        [enc setBuffer:g_rgate offset:ro atIndex:2];
        [enc setBytes:&ra length:sizeof ra atIndex:3];
        [enc setBuffer:bt offset:0 atIndex:4];
        [enc setBuffer:bp offset:0 atIndex:5];
        [enc setBuffer:bx offset:0 atIndex:6];
        [enc setBuffer:bd offset:0 atIndex:7];
        [enc setBytes:io length:sizeof io atIndex:8];
        const NSUInteger nth = (NSUInteger)(S > 2 ? S : 2) * 32;   /* a SIMD group a row, and np <= 64 threads */
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        /* the experts: q38m_dec_experts' three dispatches, a tile a distinct expert (grids from the GPU) */
        [enc setComputePipelineState:g_moe_vec];
        [enc setBuffer:g_tab offset:0 atIndex:1];
        [enc setBuffer:bt offset:0 atIndex:4];
        [enc setBuffer:bx offset:0 atIndex:6];
        for (int k = 0; k < 3; k++) {
            const int in = k < 2 ? H : I, O = k < 2 ? I : H;
            q38m_vargs_c va = {(uint32_t)in, (uint32_t)O, (uint32_t)(k == 1), (uint32_t)(k < 2)};
            [enc setBuffer:g_etab[slot] offset:(size_t)k * E * sizeof(q38m_mex) atIndex:0];
            [enc setBuffer:k < 2 ? g_db[x] : bg offset:0 atIndex:2];
            [enc setBuffer:k < 2 ? bg : g_db[eo] offset:0 atIndex:3];
            [enc setBytes:&va length:sizeof va atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:bd indirectBufferOffset:(k < 2 ? 0 : 3) * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        /* their weighted sum with the shared expert's (q38m_dec_sum), pos and gate from the GPU */
        q38m_sum_args_c a = {(uint32_t)S, (uint32_t)H, (uint32_t)K, 1u, 0u};
        [enc setComputePipelineState:g_moe_sum];
        [enc setBuffer:g_db[eo] offset:0 atIndex:0];
        [enc setBuffer:g_db[shared] offset:0 atIndex:1];
        [enc setBuffer:g_db[sgl] offset:0 atIndex:2];
        [enc setBuffer:g_db[block] offset:0 atIndex:3];
        [enc setBuffer:bp offset:0 atIndex:4];
        [enc setBuffer:g_rgate offset:ro atIndex:5];
        [enc setBytes:&a length:sizeof a atIndex:6];
        [enc dispatchThreads:MTLSizeMake((size_t)S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        g_route_layers++;
    }
    pthread_mutex_unlock(&g_lock);
    return 1;
}

void q38m_rs_sync(void) {
    pthread_mutex_lock(&g_lock);
    if (g_rs && g_rs_dirty && !g_denc) {
        if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_rs commit]; [(id<MTLResidencySet>)g_rs requestResidency]; }
        g_rs_dirty = 0;
    }
    pthread_mutex_unlock(&g_lock);
}

const int *q38m_dec_route_idx(int rec) {
    return g_ridx && rec >= 0 && rec < Q38M_RREC ? (const int *)g_ridx.contents + (size_t)rec * Q38M_RSTRIDE : NULL;
}
const float *q38m_dec_route_gate(int rec) {
    return g_rgate && rec >= 0 && rec < Q38M_RREC ? (const float *)g_rgate.contents + (size_t)rec * Q38M_RSTRIDE : NULL;
}

#define Q38M_ACH 64   /* selected positions a threadgroup of q38m_attn_part */
static int q38m_dec_attn_locked(int q, int qraw, const float *K, const float *V, size_t kv_cap, const int *sel,
                                const int *nsel, int maxsel, int S, int QH, int KVH, int D, int out, int locked);
int q38m_dec_attn(int q, int qraw, const float *K, const float *V, size_t kv_cap, const int *sel, const int *nsel,
                  int maxsel, int S, int QH, int KVH, int D, int out) {
    return sel ? q38m_dec_attn_locked(q, qraw, K, V, kv_cap, sel, nsel, maxsel, S, QH, KVH, D, out, 0) : 0;
}
static int q38m_dec_attn_locked(int q, int qraw, const float *K, const float *V, size_t kv_cap, const int *sel,
                                const int *nsel, int maxsel, int S, int QH, int KVH, int D, int out, int locked) {
    const int G = KVH > 0 ? QH / KVH : 0;
    if (!q38m_dec_ready() || S < 1 || S > 8 || KVH < 1 || QH % KVH || G > 16 || D % 32 || D > 1024 || !g_apart ||
        !g_amerge || g_apart.maxTotalThreadsPerThreadgroup < 256 || g_amerge.maxTotalThreadsPerThreadgroup < 256 ||
        (size_t)G * (D + Q38M_ACH) * sizeof(float) > [g_dev maxThreadgroupMemoryLength] || !g_db[q] || !g_db[qraw] ||
        !g_db[out])
        return 0;
    int mx = 0;
    for (int s = 0; s < S; s++) if (nsel[s] > mx) mx = nsel[s];
    const int nch = mx > 0 ? (mx + Q38M_ACH - 1) / Q38M_ACH : 1;
    int ok = 0;
    if (!locked) pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        const size_t kvb = (size_t)KVH * kv_cap * D * sizeof(float);
        size_t ko = 0, vo = 0;
        const int nchmax = (maxsel + Q38M_ACH - 1) / Q38M_ACH;
        /* the caches in place: views of the whole of them (pages never written stay unallocated) */
        id<MTLBuffer> bk = q38m_dec_view(enc, K, kvb, &ko, MTLResourceUsageRead),
                      bv = q38m_dec_view(enc, V, kvb, &vo, MTLResourceUsageRead),
                      bs = q38m_dec_sc(16, (size_t)8 * maxsel * sizeof(int) + 64),
                      bpo = q38m_dec_sc(17, (size_t)8 * QH * nchmax * D * sizeof(float)),
                      bps = q38m_dec_sc(18, (size_t)8 * QH * nchmax * 2 * sizeof(float));
        if (bk && bv && bs && bpo && bps && nch <= nchmax) {
            if (sel) memcpy(bs.contents, sel, (size_t)S * maxsel * sizeof(int));   /* NULL: q38m_dec_qsa wrote it there */
            int ns[8];
            for (int s = 0; s < S; s++) ns[s] = nsel[s];
            uint32_t a[7] = {(uint32_t)S, (uint32_t)QH, (uint32_t)KVH, (uint32_t)D, (uint32_t)kv_cap, (uint32_t)maxsel, (uint32_t)nch};
            [enc setComputePipelineState:g_apart];
            [enc setBuffer:g_db[q] offset:0 atIndex:0];
            [enc setBuffer:bk offset:ko atIndex:1];
            [enc setBuffer:bv offset:vo atIndex:2];
            [enc setBuffer:bs offset:0 atIndex:3];
            [enc setBytes:ns length:(size_t)S * sizeof(int) atIndex:4];
            [enc setBuffer:bpo offset:0 atIndex:5];
            [enc setBuffer:bps offset:0 atIndex:6];
            [enc setBytes:a length:sizeof a atIndex:7];
            [enc setThreadgroupMemoryLength:(((size_t)G * (D + Q38M_ACH) * sizeof(float) + 15) & ~(size_t)15) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(nch, (size_t)S * KVH, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:g_amerge];
            [enc setBuffer:bpo offset:0 atIndex:0];
            [enc setBuffer:bps offset:0 atIndex:1];
            [enc setBuffer:g_db[qraw] offset:0 atIndex:2];
            [enc setBuffer:g_db[out] offset:0 atIndex:3];
            [enc setBytes:a length:sizeof a atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * QH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ok = 1;
        }
    }
    if (!locked) pthread_mutex_unlock(&g_lock);
    return ok;
}

/* QSA on the GPU (q38_attn_core's work between the projections and the attention, metal/qwen38.metal
 * q38m_qsa_*): the K, V and index-key rows normed, turned and written to the caches in place, the
 * queries (into buffer qn) and index queries, every context block's pooled key scored, each row's
 * budget / r best blocks chosen there, then the attention over them (q38m_dec_attn's kernels) into out.
 * nsel: each row's count, the CPU's formula. 0: not encoded (the CPU's path then). */
typedef struct { uint32_t rows, qh, kvh, d, iq, id, cap, hf, pos0, r, budget, maxsel, kv16, maxblocks; float eps; } q38m_qsa_args_c;
int q38m_dec_qsa(int qp, int kp, int vp, int ip, float *K, float *V, float *IK, size_t kv_cap, const float *wk,
                 const float *wq, const float *wik, const float *wiq, const float *base, int half, int pos0, int S, int QH,
                 int KVH, int D, int IQ, int ID, int R, int budget, int kv16, float eps, int qn, int out) {
    const int maxsel = budget + R - 1, maxblocks = (pos0 + S) / R;
    if (!q38m_dec_ready() || !g_qprep || !g_qscore || !g_qsel || g_qsel.maxTotalThreadsPerThreadgroup < 256 || S < 1 ||
        S > 8 || D % 32 || ID % 32 || D > 512 || ID > 512 || half < 32 || half % 32 || 2 * half > ID || 2 * half > D ||
        half > 256 || R < 1 || budget < R || pos0 < 0 || (size_t)(pos0 + S) > kv_cap || !g_db[qp] || !g_db[kp] ||
        !g_db[vp] || !g_db[ip] || !g_db[qn] || !g_db[out])
        return 0;
    int nsel[8];
    for (int s = 0; s < S; s++) {
        const int visible = pos0 + s + 1, nb = visible / R, take = nb < budget / R ? nb : budget / R;
        nsel[s] = take * R + visible - nb * R;
    }
    int ok = 0;
    pthread_mutex_lock(&g_lock);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = q38m_dec_enc();
        const size_t F = sizeof(float), kvb = (size_t)KVH * kv_cap * D * F;
        size_t ko = 0, vo = 0, io = 0, wko = 0, wqo = 0, wiko = 0, wiqo = 0;
        id<MTLBuffer> bk = q38m_dec_view(enc, K, kvb, &ko, MTLResourceUsageRead | MTLResourceUsageWrite),
                      bv = q38m_dec_view(enc, V, kvb, &vo, MTLResourceUsageRead | MTLResourceUsageWrite),
                      bi = q38m_dec_view(enc, IK, kv_cap * ID * F, &io, MTLResourceUsageRead | MTLResourceUsageWrite),
                      bwk = q38m_dec_view(enc, wk, (size_t)D * F, &wko, MTLResourceUsageRead),
                      bwq = q38m_dec_view(enc, wq, (size_t)D * F, &wqo, MTLResourceUsageRead),
                      bwik = q38m_dec_view(enc, wik, (size_t)ID * F, &wiko, MTLResourceUsageRead),
                      bwiq = q38m_dec_view(enc, wiq, (size_t)ID * F, &wiqo, MTLResourceUsageRead),
                      bqi = q38m_dec_sc(23, (size_t)S * IQ * ID * F),
                      bsc = q38m_dec_sc(24, (size_t)S * (maxblocks ? maxblocks : 1) * F),
                      bs = q38m_dec_sc(16, (size_t)8 * maxsel * sizeof(int) + 64);
        if (bk && bv && bi && bwk && bwq && bwik && bwiq && bqi && bsc && bs) {
            q38m_qsa_args_c a = {(uint32_t)S, (uint32_t)QH, (uint32_t)KVH, (uint32_t)D, (uint32_t)IQ, (uint32_t)ID,
                                 (uint32_t)kv_cap, (uint32_t)half, (uint32_t)pos0, (uint32_t)R, (uint32_t)budget,
                                 (uint32_t)maxsel, (uint32_t)(kv16 != 0), (uint32_t)maxblocks, eps};
            const size_t bb = (size_t)half * F;
            [enc setComputePipelineState:g_qprep];
            [enc setBuffer:g_db[qp] offset:0 atIndex:0];
            [enc setBuffer:g_db[kp] offset:0 atIndex:1];
            [enc setBuffer:g_db[vp] offset:0 atIndex:2];
            [enc setBuffer:g_db[ip] offset:0 atIndex:3];
            [enc setBuffer:bk offset:ko atIndex:4];
            [enc setBuffer:bv offset:vo atIndex:5];
            [enc setBuffer:bi offset:io atIndex:6];
            [enc setBuffer:g_db[qn] offset:0 atIndex:7];
            [enc setBuffer:bqi offset:0 atIndex:8];
            [enc setBuffer:bwk offset:wko atIndex:9];
            [enc setBuffer:bwq offset:wqo atIndex:10];
            [enc setBuffer:bwiq offset:wiqo atIndex:11];
            [enc setBytes:base length:bb atIndex:12];
            [enc setBytes:&a length:sizeof a atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)S * (KVH + QH + IQ + 1), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (maxblocks > 0) {
                [enc setComputePipelineState:g_qscore];
                [enc setBuffer:bi offset:io atIndex:0];
                [enc setBuffer:bqi offset:0 atIndex:1];
                [enc setBuffer:bwik offset:wiko atIndex:2];
                [enc setBytes:base length:bb atIndex:3];
                [enc setBuffer:bsc offset:0 atIndex:4];
                [enc setBytes:&a length:sizeof a atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(((size_t)maxblocks + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            NSUInteger nt = g_qsel.maxTotalThreadsPerThreadgroup < 1024 ? g_qsel.maxTotalThreadsPerThreadgroup : 1024;
            nt &= ~(NSUInteger)31;
            [enc setComputePipelineState:g_qsel];
            [enc setBuffer:bsc offset:0 atIndex:0];
            [enc setBuffer:bs offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
            ok = q38m_dec_attn_locked(qn, qp, K, V, kv_cap, NULL, nsel, maxsel, S, QH, KVH, D, out, 1);
            if (ok) g_qsa_layers++;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

/* The two groups share the same in-order queue. Their tiles name disjoint
 * assignment rows. Keep the first command buffer for its error status, but
 * leave the CPU free to read the misses and encode the rest of the layer. */
int q38m_dec_submit_hits(void) {
    pthread_mutex_lock(&g_lock);
    int ok = g_denc && !g_hits;
    if (ok) {
        [g_denc endEncoding];
        ka_touch();
        g_hits = g_dcb;
        q38m_commit(g_hits);
        g_denc = nil;
        g_dcb = nil;
        g_hit_submits++;
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

int q38m_dec_flush(void) {
    if (g_state <= 0) return 0;
    pthread_mutex_lock(&g_lock);
    int ok = 1;
    @autoreleasepool {
        if (g_denc) {
            double t0 = q38m_now();
            [g_denc endEncoding];
            ka_touch();
            ok = q38m_wait(g_dcb, "a decode step's layers");
            if (g_dcb.status == MTLCommandBufferStatusCompleted)   /* not always yet after a polled wait */
                g_dec_gpu += g_dcb.GPUEndTime - g_dcb.GPUStartTime;
            g_denc = nil;
            g_dcb = nil;
            g_dec_flushes++;
            g_dec_s += q38m_now() - t0;
        }
        if (g_hits) {
            if (g_hits.status != MTLCommandBufferStatusCompleted)
                ok = q38m_wait_done(g_hits, 0, "a decode step's cache hits") && ok;
            if (g_hits.status == MTLCommandBufferStatusCompleted)
                g_dec_gpu += g_hits.GPUEndTime - g_hits.GPUStartTime;
            g_hits = nil;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

void q38m_dec_count(int layers) { g_dec_layers += (unsigned long long)layers; }

void q38m_report(void) {
    if (g_state <= 0) return;
    fprintf(stderr, "[metal] qwen38: %llu matrix products and %llu expert batches (%llu experts) on the GPU, "
                    "%llu shared experts, %llu hyper-connection reads, %llu DeltaNet layers, %llu DeltaNet and %llu attention chunks, %.2f s; %llu failed; %u weight views\n",
            g_calls, g_moe_calls, g_moe_experts, g_ffn_calls, g_gr_calls, g_dnl_calls, g_dn_calls, g_attn_calls, g_gpu_s, g_fail, g_nviews);
    if (g_dec_layers)
        fprintf(stderr, "[metal] qwen38: decode on the GPU: %llu layers in %llu command buffers, %.2f s waited (%.2f s on the GPU); "
                        "%llu layers routed on the GPU, %llu attention layers' QSA on the GPU\n",
                g_dec_layers, g_dec_flushes + g_hit_submits, g_dec_s, g_dec_gpu, g_route_layers, g_qsa_layers);
    if (g_hit_submits)
        fprintf(stderr, "[metal] qwen38: %llu early expert batches, %llu decode flushes\n", g_hit_submits, g_dec_flushes);
}
