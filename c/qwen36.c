/* Qwen3.6-35B-A3B inference engine in pure C, Phase 2: Gated Attention + Gated
 * DeltaNet (recurrent linear attention) + streaming MoE.
 *
 * The full model is a hybrid: 10 x (3 x Gated DeltaNet -> MoE, 1 x Gated
 * Attention -> MoE). Phase 1 implemented ONLY the 25% attention layers and
 * treated the DeltaNet layers as identity; Phase 2 implements BOTH:
 *   - Gated Attention (GQA, per-head q/k RMSNorm, partial RoPE, output gate).
 *   - Gated DeltaNet: causal depthwise conv1d + recurrent gated-delta-rule with a
 *     carried conv ring + state S[h]=[kdim,vdim], then per-head Gated RMSNorm.
 * Every layer (attention or DeltaNet) carries its own MoE/MLP block.
 *
 * DENSE (embed, attn/dn q/k/v/o & projections, q/k norms, RMSNorm, router gate,
 * shared expert, lm_head, final norm) resident in RAM (float32). Expert weights
 * read from disk on-demand via pread + posix_fadvise(DONTNEED), cached LRU
 * per-layer, with a PILOT prefetch thread -- the same mechanism that fits
 * GLM-5.2 in 15 GB.
 *
 * Env vars (inherited from olmoe.c): PILOT, HOT, WARMUP, WIDE, SMOOTH, CONF_LIMIT.
 * Plus: SNAP=<dir>, and argv: qwen36 <cache/layer> <ebits> [ref.json] [PPL=1].
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <pthread.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>   /* C15: cblas_sgemm prefill attention (Q36_ATTN_SGEMM) */
#define Q36_ATTN_SGEMM_AVAILABLE 1
#else
#define Q36_ATTN_SGEMM_AVAILABLE 0
#endif
#include "c30e_e1_iq2_accounting.h"
#include <limits.h>
#ifdef COLI_METAL
#include "c30e_e1_iq2_result.h"
#endif

#ifdef C30E_FIRST_DIVERGENCE
#include <unistd.h>
#include "c30e_e1_qual_capture.h"
#ifdef COLI_METAL
#include "backend_metal.h"
#endif
static _Thread_local int c30e_tf_prefill;
static void c30e_memory_phase(const char *phase) {
    if (!getenv("C30E_MEMORY_PHASES")) return;
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return;
    unsigned long long ns = (unsigned long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
#ifdef COLI_METAL
    size_t allocated;
    if (coli_metal_mem_info(&allocated, NULL)) {
        fprintf(stderr, "C30E_MEM %llu %ld %s %zu\n", ns, (long)getpid(), phase, allocated);
        fflush(stderr);
        return;
    }
#endif
    fprintf(stderr, "C30E_MEM %llu %ld %s -\n", ns, (long)getpid(), phase);
    fflush(stderr);
}
#endif

/* Hard context ceiling: the model's max_position_embeddings. Every buffer that
 * scales with position (KV cache, attention score row) is allocated from max_t,
 * so this is a policy limit, not a buffer limit -- but it is ONE limit, named
 * once. It used to be the literal 8192 in two unrelated places: the size of a
 * stack array in attention() and the default of Q36_MAXT in serve_one(). They
 * agreed by luck, and raising Q36_MAXT moved the guard without moving the
 * buffer, so a longer prompt overran the stack instead of being refused.
 * Context costs 40 KB/token in KV (10 attention layers, f32) -- 128k is 5.0 GiB
 * -- which is why Q36_MAXT still defaults far below this. */
#define QWEN36_ATTN_MAX_CTX 262144
#define QWEN36_DEFAULT_MAX_CTX 8192
/* A speculative verify's rows: the picked token and up to seven MTP/lookup drafts.
 * A rejection after row k restores the state the verify copied after that row. */
#define Q36_SPEC_ROWS 8
#define Q36_SPEC_SNAPS (Q36_SPEC_ROWS - 1)
static int g_q36_rowwise;   /* set for a speculative verify: its rows must get a decode step's bits (q36_spec_step) */

#define Q36_PERF_PHASES 5
enum {
    Q36_PERF_DECODE,
    Q36_PERF_MTP_FEED,
    Q36_PERF_MTP_DRAFT,
    Q36_PERF_VERIFY,
    Q36_PERF_OTHER
};
static int g_q36_perf_enabled;
static int g_q36_perf_initialized;
static int g_q36_perf_phase = Q36_PERF_OTHER;
static unsigned long long g_q36_iq2_metal[Q36_PERF_PHASES];
static unsigned long long g_q36_iq2_fallback[Q36_PERF_PHASES];
/* C30e E1: separate, phase-aware IQ2 output-row-dot-product accounting.
 * These totals deliberately do not change the legacy C30d counters above. */
static unsigned long long g_q36_e1_iq2_gpu_rows[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_iq2_cpu_rows[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_iq2_invalid;
static unsigned long long g_q36_e1_iq2_operations;
static unsigned long long g_q36_e1_iq2_discarded_gpu_rows[Q36_PERF_PHASES];
/* Opt-in matrix counts. The core E1 row ledger above remains unconditional. */
static unsigned long long g_q36_iq2_eligible_matrices;
static unsigned long long g_q36_iq2_ineligible_matrices;
static unsigned long long g_q36_iq2_gpu_return_matrices;
static unsigned long long g_q36_iq2_fallback_complete_matrices;
static unsigned long long g_q36_iq2_gu_matrices_read;
/* Environment is fixed for the engine's lifetime; initialize on first use.
 * Forward/serve callers are serialized at this boundary (workers run inside kernels). */
static int q36_iq2_verbose_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q36_IQ2_VERBOSE");
        on = e && *e && *e != '0';
    }
    return on;
}
#ifdef COLI_METAL
static int g_iq2_metal_ready;
#endif
/* E1 phase is independent of the optional C30d performance recorder. */
static e1_phase g_q36_e1_phase = E1_PHASE_PREFILL;
typedef struct {
    uint64_t matrices, S, O, gpu_completed_rows;
    int eligible;
    e1_reason reason, gpu_reason;
    e1_phase phase;
    int valid;
} Q36E1PendingCPU;
static _Thread_local Q36E1PendingCPU g_q36_e1_pending_cpu;
static _Thread_local int g_q36_e1_cpu_confirmed;
static e1_phase q36_e1_phase(void);
#ifdef COLI_METAL
/* One v2 record per logical projection, not a second backend ledger. The
 * small pending array holds successful gate/up projections until their actual
 * activation read. CPU fallbacks settle at the existing cpu_done boundary.
 * The serialized forward owner is the only writer; never reset an in-flight
 * entry. Legacy E1 counters above keep their historical helper-return units. */
typedef struct {
    e1_iq2_op_v2 op;
    const float *output;
    int live;
} Q36E1V2Entry;
/* Zero TLS reservation on an uninstrumented thread. Allocate the bounded
 * record pool only after explicit opt-in, once per serialized forward owner. */
static _Thread_local Q36E1V2Entry *g_q36_e1_v2_entries;
static _Thread_local int g_q36_e1_v2_active = -1;
static int q36_e1_v2_on(void) {
    static int on=-1;
    if (on<0) {
        const char *e=getenv("Q36_E1_ACCOUNTING");
        on=e && *e && *e!='0';
    }
    return on;
}
static pthread_mutex_t g_q36_e1_v2_totals_lock=PTHREAD_MUTEX_INITIALIZER;
static unsigned long long g_q36_e1_v2_consumed[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_discarded[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_completed_unpublished[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_submitted[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_completed[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_published[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_error[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_cpu[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_cpu_recomputed[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_cpu_direct[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_unknown[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_publication_unknown[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_submission_unknown[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_slice_unknown[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_commands[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_injected[Q36_PERF_PHASES];
static unsigned long long g_q36_e1_v2_operations, g_q36_e1_v2_invalid;

static void q36_e1_v2_fail_entry(Q36E1V2Entry *p, const char *where) {
    pthread_mutex_lock(&g_q36_e1_v2_totals_lock);
    if (g_q36_e1_v2_invalid!=ULLONG_MAX) ++g_q36_e1_v2_invalid;
    pthread_mutex_unlock(&g_q36_e1_v2_totals_lock);
    fprintf(stderr,"[qwen36] E1 v2 invalid %s\n",where);
    /* Accounting failure must not change production arithmetic or turn a
     * safe CPU fallback into a process abort. Expose invalid evidence and
     * discard only this observer record. The legacy path continues. */
    if (p) { p->live=0; p->output=NULL; }
    if (g_q36_e1_v2_active>=0 && g_q36_e1_v2_entries &&
        p == &g_q36_e1_v2_entries[g_q36_e1_v2_active])
        g_q36_e1_v2_active=-1;
}
static void q36_e1_v2_fail(const char *where) {
    Q36E1V2Entry *p=g_q36_e1_v2_active>=0 && g_q36_e1_v2_entries
        ? &g_q36_e1_v2_entries[g_q36_e1_v2_active] : NULL;
    q36_e1_v2_fail_entry(p,where);
}
static int q36_e1_v2_invalidate_reused_slices(float *const *outputs, int count,
                                               uint64_t slice_units,
                                               int preserve_active) {
    uintptr_t prospective[2*E1_V2_MAX_SLICES];
    if (count < 0 || count > E1_V2_MAX_SLICES ||
        (count && (!outputs || !slice_units ||
                   slice_units > SIZE_MAX/sizeof(float) ||
                   slice_units > UINTPTR_MAX/sizeof(float))))
        return 0;
    if (!g_q36_e1_v2_entries || !count) return 1;
    size_t prospective_count=0;
    for (int i=0;i<count;i++) {
        if (!outputs[i]) return 0;
        uintptr_t lo=(uintptr_t)outputs[i];
        uintptr_t bytes=(uintptr_t)(slice_units*sizeof(float));
        if (bytes>UINTPTR_MAX-lo) return 0;
        prospective[prospective_count++]=lo;
        prospective[prospective_count++]=lo+bytes;
    }
    for (int k=0;k<128;k++) {
        if (preserve_active && k==g_q36_e1_v2_active) continue;
        Q36E1V2Entry *old=&g_q36_e1_v2_entries[k];
        if (!old->live || !old->output) continue;
        for (unsigned j=0;j<old->op.slice_count;j++) {
            const e1_v2_slice *s=&old->op.slices[j];
            for (size_t n=0;n<prospective_count;n+=2)
                if (prospective[n]<s->end && s->begin<prospective[n+1]) {
                    q36_e1_v2_fail_entry(old,"abandoned output reused");
                    goto next_old;
                }
        }
next_old:
        (void)0;
    }
    return 1;
}
static void q36_e1_v2_cpu_scratch_write(float *const *outputs, int count,
                                        uint64_t slice_units) {
    if (!q36_e1_v2_on()) return;
    if (!q36_e1_v2_invalidate_reused_slices(outputs,count,slice_units,1)) {
        q36_e1_v2_fail("CPU scratch interval");
        if (g_q36_e1_v2_entries)
            for (int i=0;i<128;i++) {
                Q36E1V2Entry *p=&g_q36_e1_v2_entries[i];
                if (p->live && p->output)
                    q36_e1_v2_fail_entry(p,"CPU scratch interval unknown");
            }
    }
}
static void q36_e1_v2_begin_slices(uint64_t matrices, uint64_t S, uint64_t O,
                                   float *const *outputs, int count,
                                   uint64_t slice_units) {
    if (!q36_e1_v2_on()) return;
    if (!g_q36_e1_v2_entries) {
        g_q36_e1_v2_entries=calloc(128,sizeof *g_q36_e1_v2_entries);
        if (!g_q36_e1_v2_entries) {
            g_q36_e1_v2_active=-1;
            q36_e1_v2_fail("pool allocation");
            return;
        }
    }
    uint64_t units;
    if (!e1_iq2_work_units(matrices,S,O,&units)) {
        g_q36_e1_v2_active=-1;
        q36_e1_v2_fail("geometry"); return;
    }
    /* An abandoned result cannot claim a later operation's reused scratch.
     * Validate actual output slices (not one contiguous estimate) before
     * opening the forward owner and invalidate only overlapping live slices. */
    if (count < 0 || count > E1_V2_MAX_SLICES ||
        (count && (!outputs || !slice_units || (uint64_t)count>UINT64_MAX/slice_units ||
                   (uint64_t)count*slice_units!=units))) {
        g_q36_e1_v2_active=-1;
        q36_e1_v2_fail("slice geometry"); return;
    }
    if (!q36_e1_v2_invalidate_reused_slices(outputs,count,slice_units,0)) {
        g_q36_e1_v2_active=-1;
        q36_e1_v2_fail("output interval"); return;
    }
    int i;
    for (i=0;i<128 && g_q36_e1_v2_entries[i].live;i++);
    if (i==128) {
        g_q36_e1_v2_active=-1;
        q36_e1_v2_fail("pending capacity"); return;
    }
    Q36E1V2Entry *p=&g_q36_e1_v2_entries[i];
    if (!e1_iq2_op_v2_init(&p->op,q36_e1_phase(),units))
        { q36_e1_v2_fail("begin"); return; }
    p->output=count ? outputs[0] : NULL; p->live=1;
    g_q36_e1_v2_active=i;
}
static void q36_e1_v2_begin(uint64_t matrices, uint64_t S, uint64_t O,
                             const float *output) {
    if (output) {
        float *const outputs[1]={ (float *)output };
        uint64_t units;
        if (!e1_iq2_work_units(matrices,S,O,&units)) {
            g_q36_e1_v2_active=-1;
            q36_e1_v2_fail("geometry"); return;
        }
        q36_e1_v2_begin_slices(matrices,S,O,outputs,1,units);
    } else {
        q36_e1_v2_begin_slices(matrices,S,O,NULL,0,0);
    }
}
static void q36_e1_v2_observe(const ColiIq2Result *r, uint64_t units,
                              float *const *outputs, int count, uint64_t slice_units) {
    if (!q36_e1_v2_on()) return;
    if (g_q36_e1_v2_active<0 || !r) { q36_e1_v2_fail("observation owner"); return; }
    e1_v2_observation o={r->submission,r->observed_terminal,r->effective_terminal,
                          r->publication,r->injected,
                          r->submission==COLI_IQ2_NOT_SUBMITTED ? 0 : units};
    e1_reason reason=r->submission==COLI_IQ2_SUBMITTED
        ? (r->effective_terminal==COLI_IQ2_TERMINAL_COMPLETED
           ? E1_REASON_NONE : E1_REASON_COMPLETION)
        : E1_REASON_DISPATCH;
    e1_iq2_op_v2 *op=&g_q36_e1_v2_entries[g_q36_e1_v2_active].op;
    if (!e1_iq2_op_v2_observe(op,&o,reason)) {
        q36_e1_v2_fail("observation");
        return;
    }
    if (r->publication==COLI_IQ2_PUBLISHED) {
        if (!outputs || count<1 || !slice_units ||
            (uint64_t)count>UINT64_MAX/slice_units ||
            (uint64_t)count*slice_units!=units)
            { q36_e1_v2_fail("slice geometry"); return; }
        for (int i=0;i<count;i++)
            if (!e1_iq2_op_v2_publish_slice(op,outputs[i],slice_units,sizeof(float)))
                { q36_e1_v2_fail("publication overlap"); return; }
    }
}
static void q36_e1_v2_finish(Q36E1V2Entry *p) {
    e1_iq2_op_v2 *a=&p->op;
    /* Incomplete command evidence is retained, never silently zeroed. */
    int complete=!a->unknown_units && !a->publication_unknown_units &&
        !a->published_unresolved_units;
    if (!e1_iq2_op_v2_finalize(a,complete))
        { q36_e1_v2_fail_entry(p,"reconciliation"); return; }
    int phase=(int)a->phase;
    /* The forward owner serializes finalization. Preflight *all* totals
     * before publishing any; an overflow cannot wrap or publish a partial
     * successful summary. */
    unsigned long long *dest[]={
        &g_q36_e1_v2_consumed[phase], &g_q36_e1_v2_discarded[phase],
        &g_q36_e1_v2_completed_unpublished[phase],&g_q36_e1_v2_submitted[phase],
        &g_q36_e1_v2_completed[phase],&g_q36_e1_v2_published[phase],
        &g_q36_e1_v2_error[phase],&g_q36_e1_v2_cpu[phase],
        &g_q36_e1_v2_cpu_recomputed[phase],&g_q36_e1_v2_cpu_direct[phase],
        &g_q36_e1_v2_unknown[phase],&g_q36_e1_v2_publication_unknown[phase],
        &g_q36_e1_v2_submission_unknown[phase],&g_q36_e1_v2_slice_unknown[phase],
        &g_q36_e1_v2_commands[phase],&g_q36_e1_v2_injected[phase],
        &g_q36_e1_v2_operations
    };
    uint64_t value[]={
        a->consumed_units,a->discarded_units,a->completed_unpublished_units,
        a->submitted_units,a->completed_units,a->published_units,
        a->error_units,a->cpu_units,a->cpu_recomputed_units,a->cpu_direct_units,
        a->unknown_units,a->publication_unknown_units,a->submission_unknown_units,
        a->published_unresolved_units,a->submitted_commands,a->injected_commands,1
    };
    int overflow=0;
    pthread_mutex_lock(&g_q36_e1_v2_totals_lock);
    for (size_t i=0;i<sizeof value/sizeof value[0];i++)
        if (value[i]>ULLONG_MAX-*dest[i]) { overflow=1; break; }
    if (!overflow)
        for (size_t i=0;i<sizeof value/sizeof value[0];i++) *dest[i]+=value[i];
    pthread_mutex_unlock(&g_q36_e1_v2_totals_lock);
    if (overflow) { q36_e1_v2_fail_entry(p,"cumulative overflow"); return; }
    p->live=0; p->output=NULL;
    if (g_q36_e1_v2_active>=0 &&
        p == &g_q36_e1_v2_entries[g_q36_e1_v2_active]) g_q36_e1_v2_active=-1;
}
static void q36_e1_v2_cpu_done(void) {
    if (!q36_e1_v2_on()) return;
    if (g_q36_e1_v2_active<0) { q36_e1_v2_fail("CPU owner"); return; }
    Q36E1V2Entry *p=&g_q36_e1_v2_entries[g_q36_e1_v2_active];
    e1_iq2_op_v2 *a=&p->op;
    for (unsigned i=0;i<a->slice_count;i++)
        if (!e1_iq2_op_v2_dispose_slice(a,(void *)a->slices[i].begin,
                a->slices[i].units,E1_V2_SLICE_DISCARDED))
            { q36_e1_v2_fail("CPU discard"); return; }
    if (!e1_iq2_op_v2_cpu_done(a,a->units))
        { q36_e1_v2_fail("CPU completion"); return; }
    q36_e1_v2_finish(p);
}
static void q36_e1_v2_accept(const float *output, uint64_t units) {
    if (!q36_e1_v2_on() || !g_q36_e1_v2_entries) return;
    for (int i=0;i<128;i++) {
        Q36E1V2Entry *p=&g_q36_e1_v2_entries[i];
        if (!p->live || !p->output) continue;
        int matched=0, duplicate=0;
        for (unsigned j=0;j<p->op.slice_count;j++)
            if (p->op.slices[j].begin==(uintptr_t)output &&
                p->op.slices[j].units==units) {
                if (p->op.slices[j].disposition==E1_V2_SLICE_UNRESOLVED)
                    { matched=1; break; }
                if (p->op.slices[j].disposition==E1_V2_SLICE_CONSUMED)
                    duplicate=1;
            }
        if (duplicate && !matched) {
            q36_e1_v2_fail_entry(p,"duplicate consumer");
            return;
        }
        if (!matched) continue;
        if (!e1_iq2_op_v2_dispose_slice(&p->op,output,units,E1_V2_SLICE_CONSUMED))
            { q36_e1_v2_fail_entry(p,"consumer slice"); return; }
        if (p->op.consumed_units==p->op.units) q36_e1_v2_finish(p);
        return;
    }
}
#endif
static int g_iq2_zc_state = -1;
static int g_iq2_zc_intervals, g_iq2_zc_failed;
static size_t g_iq2_zc_bytes;
static void q36_perf_init(void) {
    if (g_q36_perf_initialized) return;
    const char *e = getenv("Q36_PERF_STATS");
    g_q36_perf_enabled = e && *e && *e != '0';
    g_q36_perf_initialized = 1;
}
static void q36_perf_phase(int phase) {
    if (phase == Q36_PERF_VERIFY) g_q36_e1_phase = E1_PHASE_VERIFY;
    else if (phase == Q36_PERF_DECODE || phase == Q36_PERF_MTP_DRAFT)
        g_q36_e1_phase = E1_PHASE_DECODE;
    if (g_q36_perf_enabled) g_q36_perf_phase = phase;
}
static void q36_perf_iq2(int metal) {
    if (!g_q36_perf_enabled) return;
    unsigned long long *n = metal ? &g_q36_iq2_metal[g_q36_perf_phase]
                                  : &g_q36_iq2_fallback[g_q36_perf_phase];
    __sync_fetch_and_add(n, 1ULL);
}
static e1_phase q36_e1_phase(void) {
    return g_q36_e1_phase;
}
/* Publish only final, valid operation outcomes. Rejected/overflowed records
 * remain visible as invalid accounting rather than as GPU or CPU work. */
static void q36_e1_iq2_record_matrices(uint64_t matrices, uint64_t S,
                                       uint64_t O, int eligible,
                                       e1_reason reason, int gpu_success,
                                       e1_reason gpu_reason,
                                       uint64_t gpu_completed_rows) {
    if (q36_iq2_verbose_on() && !g_q36_e1_cpu_confirmed) {
        unsigned long long *counter = eligible
            ? &g_q36_iq2_eligible_matrices : &g_q36_iq2_ineligible_matrices;
        __sync_fetch_and_add(counter, (unsigned long long)matrices);
    }
    if (!gpu_success && !g_q36_e1_cpu_confirmed) {
        Q36E1PendingCPU *p = &g_q36_e1_pending_cpu;
        if (p->valid) {
            __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
            fprintf(stderr, "[qwen36] E1 CPU fallback not completed before next operation\n");
            exit(1);
        }
#ifdef COLI_METAL
        /* No backend attempt (shape/disabled/activation preparation): the
         * caller's eventual cpu_done remains the only completion witness. */
        uint64_t v2_units;
        if (q36_e1_v2_on() && g_q36_e1_v2_active < 0 &&
            e1_iq2_work_units(matrices,S,O,&v2_units))
            q36_e1_v2_begin(matrices,S,O,NULL);
#endif
        *p = (Q36E1PendingCPU){matrices,S,O,gpu_completed_rows,eligible,
                               reason,gpu_reason,q36_e1_phase(),1};
        return;
    }
    e1_iq2_account a;
    uint64_t units;
    if (!e1_iq2_work_units(matrices, S, O, &units)) {
        __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
        return;
    }
    if (!e1_iq2_init(&a, q36_e1_phase(), units) ||
        !e1_iq2_eligibility(&a, eligible, reason)) {
        __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
        return;
    }
    if (eligible) {
        if (gpu_success) {
            if (!e1_iq2_gpu_begin(&a) ||
                !e1_iq2_gpu_completed(&a, gpu_completed_rows ? gpu_completed_rows : units) ||
                !e1_iq2_finish_gpu(&a)) {
                __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
                return;
            }
        } else {
            int ok;
            if (gpu_reason == E1_REASON_BACKEND ||
                gpu_reason == E1_REASON_FAILURE_UNKNOWN) {
                ok = e1_iq2_gpu_failure(&a, gpu_reason);
            } else {
                ok = e1_iq2_gpu_begin(&a);
                if (ok && gpu_completed_rows)
                    ok = e1_iq2_gpu_completed(&a, gpu_completed_rows);
                if (ok)
                    ok = e1_iq2_gpu_failure(&a, gpu_reason);
            }
            if (!ok || !e1_iq2_finish_cpu(&a)) {
                __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
                return;
            }
        }
    } else if (!e1_iq2_finish_cpu(&a)) {
        __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
        return;
    }
    if (!e1_iq2_valid_final(&a)) {
        __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
        return;
    }
    int phase = (int)a.phase;
    if (a.state == E1_DONE_GPU) {
        __sync_fetch_and_add(&g_q36_e1_iq2_gpu_rows[phase], units);
        if (q36_iq2_verbose_on())
            __sync_fetch_and_add(&g_q36_iq2_gpu_return_matrices,
                                 (unsigned long long)matrices);
    } else {
        if (eligible && q36_iq2_verbose_on())
            __sync_fetch_and_add(&g_q36_iq2_fallback_complete_matrices,
                                 (unsigned long long)matrices);
        __sync_fetch_and_add(&g_q36_e1_iq2_cpu_rows[phase], units);
        if (a.gpu_completed_rows)
            __sync_fetch_and_add(&g_q36_e1_iq2_discarded_gpu_rows[phase],
                                 (unsigned long long)a.gpu_completed_rows);
    }
    __sync_fetch_and_add(&g_q36_e1_iq2_operations, 1ULL);
#ifdef COLI_METAL
    /* A published helper return is not consumption. Leave its live record
     * keyed by output address for the later caller read, but release the
     * active CPU-fallback owner slot before the next logical operation. */
    if (gpu_success) g_q36_e1_v2_active = -1;
#endif
}
/* Only the caller can attest that its CPU recomputation returned successfully.
 * A failed or interrupted fallback must never publish DONE_CPU at dispatch time. */
static void q36_e1_iq2_cpu_done(void) {
    Q36E1PendingCPU p = g_q36_e1_pending_cpu;
    if (!p.valid) {
        __sync_fetch_and_add(&g_q36_e1_iq2_invalid, 1ULL);
        fprintf(stderr, "[qwen36] E1 CPU completion without attempted operation\n");
        exit(1);
    }
    g_q36_e1_pending_cpu.valid = 0;
#ifdef COLI_METAL
    if (g_q36_e1_v2_active >= 0) q36_e1_v2_cpu_done();
#endif
    e1_phase saved = g_q36_e1_phase;
    g_q36_e1_phase = p.phase;
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_record_matrices(p.matrices,p.S,p.O,p.eligible,p.reason,0,
                               p.gpu_reason,p.gpu_completed_rows);
    g_q36_e1_cpu_confirmed = 0;
    g_q36_e1_phase = saved;
}
/* A CPU-only branch with no attempted Metal dispatch has no pending record. */
static void q36_e1_iq2_cpu_direct(uint64_t matrices, uint64_t S, uint64_t O) {
#ifdef COLI_METAL
    q36_e1_v2_begin(matrices,S,O,NULL);
    q36_e1_v2_cpu_done();
#endif
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_record_matrices(matrices,S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE,0);
    g_q36_e1_cpu_confirmed = 0;
}
static void q36_e1_iq2_cpu_direct_slices(uint64_t matrices, uint64_t S, uint64_t O,
                                         float *const *outputs, int count,
                                         uint64_t slice_units) {
#ifdef COLI_METAL
    q36_e1_v2_begin_slices(matrices,S,O,outputs,count,slice_units);
    q36_e1_v2_cpu_done();
#endif
    g_q36_e1_cpu_confirmed = 1;
    q36_e1_iq2_record_matrices(matrices,S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE,0);
    g_q36_e1_cpu_confirmed = 0;
}
static void q36_e1_iq2_record(uint64_t S, uint64_t O, int eligible,
                               e1_reason reason, int gpu_success,
                               e1_reason gpu_reason) {
    q36_e1_iq2_record_matrices(1, S, O, eligible, reason, gpu_success, gpu_reason, 0);
}
static void q36_iq2_verbose_report(void) {
    const char *requested = getenv("COLI_METAL_IQ2_XXS");
#ifdef COLI_METAL
    unsigned long long discarded = 0;
    for (int i=E1_PHASE_PREFILL;i<=E1_PHASE_VERIFY;i++)
        discarded += __sync_fetch_and_add(&g_q36_e1_iq2_discarded_gpu_rows[i],0ULL);
    fprintf(stderr,
            "[qwen36 iq2] requested=%d backend_initialized=%d registration_state=%d "
            "eligible_matrices=%llu ineligible_matrices=%llu "
            "confirmed_dispatched_completed_host_matrices=%llu "
            "discarded_completed_gpu_row_dots=%llu eligible_cpu_fallback_completed_matrices=%llu "
            "gq_moe_iq2_gu_matrices_read=%llu "
            "pending_cpu=%d failed_attempt_submission=unknown snapshot=process_cumulative\n",
            requested && *requested && *requested!='0', g_iq2_metal_ready,
            g_iq2_zc_state,
            (unsigned long long)__sync_fetch_and_add(&g_q36_iq2_eligible_matrices,0ULL),
            (unsigned long long)__sync_fetch_and_add(&g_q36_iq2_ineligible_matrices,0ULL),
            (unsigned long long)__sync_fetch_and_add(&g_q36_iq2_gpu_return_matrices,0ULL),
            discarded,
            (unsigned long long)__sync_fetch_and_add(&g_q36_iq2_fallback_complete_matrices,0ULL),
            (unsigned long long)__sync_fetch_and_add(&g_q36_iq2_gu_matrices_read,0ULL),
            g_q36_e1_pending_cpu.valid);
#else
    fprintf(stderr,"[qwen36 iq2] requested=%d backend=unavailable in this build\n",
            requested && *requested && *requested!='0');
#endif
}
static void q36_e1_iq2_report(void) {
    const char *e = getenv("Q36_E1_ACCOUNTING");
    const int accounting = e && *e && *e!='0';
    const int diagnostics = q36_iq2_verbose_on();
    if (!accounting && !diagnostics) return;
    if (diagnostics) q36_iq2_verbose_report();
    if (!accounting) return;
    fprintf(stderr, "[qwen36 c30e-e1-iq2] operations=%llu invalid=%llu",
            (unsigned long long)__sync_fetch_and_add(&g_q36_e1_iq2_operations,0ULL),
            (unsigned long long)__sync_fetch_and_add(&g_q36_e1_iq2_invalid,0ULL));
#ifdef COLI_METAL
    fprintf(stderr," registration_state=%d registration_intervals=%d "
                   "registration_failed=%d registration_bytes=%llu",
            g_iq2_zc_state,g_iq2_zc_intervals,g_iq2_zc_failed,
            (unsigned long long)g_iq2_zc_bytes);
#endif
    static const char *phase_name[] = {"unattributed", "prefill", "decode", "verify"};
    for (int i=E1_PHASE_PREFILL;i<=E1_PHASE_VERIFY;i++) {
        unsigned long long gpu=__sync_fetch_and_add(&g_q36_e1_iq2_gpu_rows[i],0ULL);
        unsigned long long cpu=__sync_fetch_and_add(&g_q36_e1_iq2_cpu_rows[i],0ULL);
        unsigned long long discarded=__sync_fetch_and_add(&g_q36_e1_iq2_discarded_gpu_rows[i],0ULL);
        if (gpu || cpu || discarded)
            fprintf(stderr," %s=GPU:%llu/CPU:%llu/DISCARDED_GPU:%llu",
                    phase_name[i],gpu,cpu,discarded);
    }
    fprintf(stderr," units=output_row_dot_products\n");
#ifdef COLI_METAL
    int pending=0;
    uint64_t pending_published=0, pending_unresolved=0;
    if (g_q36_e1_v2_entries)
        for (int i=0;i<128;i++) {
            Q36E1V2Entry *p=&g_q36_e1_v2_entries[i];
            if (!p->live) continue;
            pending++;
            uint64_t pub=p->op.published_units, unresolved=pub;
            if (p->op.consumed_units>unresolved ||
                p->op.discarded_units>unresolved-p->op.consumed_units ||
                p->op.published_unresolved_units>
                    unresolved-p->op.consumed_units-p->op.discarded_units) {
                pending_published=pending_unresolved=UINT64_MAX;
                break;
            }
            unresolved-=p->op.consumed_units+p->op.discarded_units+
                        p->op.published_unresolved_units;
            if (pub>UINT64_MAX-pending_published ||
                unresolved>UINT64_MAX-pending_unresolved) {
                pending_published=pending_unresolved=UINT64_MAX;
                break; /* saturated unknown, not a fabricated zero */
            }
            pending_published+=pub;
            pending_unresolved+=unresolved;
        }
    fprintf(stderr,"[qwen36 c30e-e1-iq2-v2] operations=%llu invalid=%llu pending=%d "
                   "pending_published=%llu pending_consumer_unknown=%llu "
                   "coverage=bound_qwen_iq2_operations units=output_row_dot_products",
            g_q36_e1_v2_operations,g_q36_e1_v2_invalid,pending,
            (unsigned long long)pending_published,
            (unsigned long long)pending_unresolved);
    for (int i=E1_PHASE_PREFILL;i<=E1_PHASE_VERIFY;i++) {
        if (g_q36_e1_v2_submitted[i] || g_q36_e1_v2_cpu[i] ||
            g_q36_e1_v2_consumed[i] ||
            g_q36_e1_v2_discarded[i] || g_q36_e1_v2_completed_unpublished[i] ||
            g_q36_e1_v2_unknown[i] || g_q36_e1_v2_publication_unknown[i] ||
            g_q36_e1_v2_submission_unknown[i] || g_q36_e1_v2_slice_unknown[i])
            fprintf(stderr," %s=SUBMITTED:%llu/COMPLETED:%llu/PUBLISHED:%llu/"
                           "CONSUMED:%llu/DISCARDED_PUBLISHED:%llu/"
                           "COMPLETED_UNPUBLISHED:%llu/ERROR:%llu/UNKNOWN:%llu/"
                           "SUBMISSION_UNKNOWN:%llu/PUBLICATION_UNKNOWN:%llu/"
                           "PUBLISHED_SLICE_UNKNOWN:%llu/"
                           "CPU_DONE:%llu/CPU_RECOMPUTED:%llu/CPU_DIRECT:%llu/"
                           "COMMANDS:%llu/INJECTED:%llu",
                    phase_name[i],g_q36_e1_v2_submitted[i],
                    g_q36_e1_v2_completed[i],g_q36_e1_v2_published[i],
                    g_q36_e1_v2_consumed[i],
                    g_q36_e1_v2_discarded[i],g_q36_e1_v2_completed_unpublished[i],
                    g_q36_e1_v2_error[i],g_q36_e1_v2_unknown[i],
                    g_q36_e1_v2_submission_unknown[i],
                    g_q36_e1_v2_publication_unknown[i],
                    g_q36_e1_v2_slice_unknown[i],
                    g_q36_e1_v2_cpu[i],g_q36_e1_v2_cpu_recomputed[i],
                    g_q36_e1_v2_cpu_direct[i],g_q36_e1_v2_commands[i],
                    g_q36_e1_v2_injected[i]);
    }
    fputc('\n',stderr);
#endif
}
/* C30e D4: explicit expert-path eligibility/fallback reasons. The C30d ledger's
 * IQ2 counters only saw matmul_d; the MoE path could fall back with every
 * counter quiet. These are always counted (a few atomics per expert, dwarfed by
 * the matmul) and reported once at exit, so an all-CPU run cannot look like a
 * successful GPU run. */
enum { Q36_IQ2_FB_CALLS=0, Q36_IQ2_FB_GPU, Q36_IQ2_FB_TYPE,
       Q36_IQ2_FB_UNREG, Q36_IQ2_FB_DISPATCH, Q36_IQ2_FB_DOWN,
       Q36_IQ2_FB_BATCH_OFF, Q36_IQ2_FB_COUNT };
static unsigned long long g_q36_iq2_fb_reason[Q36_IQ2_FB_COUNT];
static int g_q36_iq2_fb_armed;
static void q36_iq2_fb_report(void) {
    static const char *name[Q36_IQ2_FB_COUNT] = {
        "attempts", "gpu", "type-ineligible", "not-registered",
        "dispatch-failed", "down-type", "batch-off" };
    unsigned long long total = 0;
    for (int i = 0; i < Q36_IQ2_FB_COUNT; i++) total += g_q36_iq2_fb_reason[i];
    if (!total) return;
    fprintf(stderr, "[qwen36] IQ2 expert path:");
    for (int i = 0; i < Q36_IQ2_FB_COUNT; i++)
        if (g_q36_iq2_fb_reason[i])
            fprintf(stderr, " %s=%llu", name[i],
                    (unsigned long long)g_q36_iq2_fb_reason[i]);
    fprintf(stderr, "\n");
}
static void q36_iq2_fb(int reason) {
    if (reason < 0 || reason >= Q36_IQ2_FB_COUNT) return;
    __sync_fetch_and_add(&g_q36_iq2_fb_reason[reason], 1ULL);
    if (!g_q36_iq2_fb_armed &&
        __sync_bool_compare_and_swap(&g_q36_iq2_fb_armed, 0, 1))
        atexit(q36_iq2_fb_report);
}
/* Effective ceiling: Q36_MAXT if set and sane, the conservative default
 * otherwise; never above the hard limit. */
/* A Clef checkpoint raises the default to its own input budget, 16384 (clef_head.h):
 * the KV rows are allocated as a request needs them, so the ceiling costs nothing
 * until a record that long arrives (2 GiB of f32 rows on the 27B at 16384). */
static int g_q36_default_ctx = QWEN36_DEFAULT_MAX_CTX;
static int qwen36_max_ctx(void) {
    const char *e = getenv("Q36_MAXT");
    int v = (e && *e) ? atoi(e) : g_q36_default_ctx;
    if (v < 1) v = g_q36_default_ctx;
    return v > QWEN36_ATTN_MAX_CTX ? QWEN36_ATTN_MAX_CTX : v;
}
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#if defined(_WIN32) || defined(__MINGW32__)
#include <sys/utime.h>      /* _utime: restore touches the snapshot for LRU eviction */
#define q36_pcache_touch(path) _utime((path), NULL)
#else
#include <utime.h>          /* restore touches the snapshot: LRU eviction */
#define q36_pcache_touch(path) utime((path), NULL)
#endif
#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "serve_poll.h"       /* CANCEL a meta' turno (#1332) */
#include "cli_args.h"
/* Hooks used only by ggml_quants.h when this engine enables C30b.  Keeping
 * them undefined in other engines leaves their kernels byte-for-byte alone. */
static int q36_exec_moe_active(void);
static int q36_exec_moe_enter(int region);
static double q36_exec_moe_begin(void);
static void q36_exec_moe_worker(int tid, double started);
static void q36_exec_moe_end(double started, int team);
#define Q36_EXEC_MOE_HOOKS 1
#include "st.h"
#include "omp_tune.h"
#include "kv_prefix.h"
#include "spec_draft.h" /* prompt-lookup drafts and the gate that decides when they pay (COLI_LOOKUP=1) */
#include "pin_pool.h"   /* riuso del prefisso tra turni (shared) */
#include "decode_batch.h" /* ColiSubmit + coli_submit_ext: le chiavi key=value di SUBMIT */
#include "json.h"   /* tokenizer.json parsing (reuse minimal parser) */
#include "tok_unicode.h"        /* is_S/is_L/is_N: the exact pre-tokenizer classes (Clef) */
#include "tok_unicode_o200k.h"  /* is_U/is_X: the case classes of o200k's letter rules (Flint) */
#include "tok_unicode_flint.h"  /* is_PS: [\p{P}\p{S}] (Flint) */
#include "qwen38_nfc.h"         /* NFC, the tokenizer.json normalizer (Clef) */
#include "qwen36_tier.h"   /* optional CUDA VRAM expert tier */
#include "vk_tier.h"       /* optional Vulkan routed-expert tier (COLI_VULKAN=1; stubs without VK=1) */
#include "route_trace.h"   /* the tier's expert history (.coli_usage), kept only while the tier is on */
#include "draft_vocab.h"   /* the tokens the MTP head scores for a draft (Q36_MTP_VOCAB) */
#include "expert_ffn.h"    /* routed experts: planar int4 kernel + layer runner */
#include "idot.h"          /* integer dot kernels for the dense trunk (COLI_DENSE_IDOT, COLI_DENSE_BITS) */
#include "qwen38_vision.h" /* the ViT: the same tower in Qwen3.5/3.6/3.8 (#1757) */
#include "lfm3_vision.h"   /* LFM3-VL's tower and projector */
#include "qwen36_qpack.h"  /* optional MLX-affine qpack routed-expert path */
#include "affine_quant.h"  /* MLX affine dense triples in model.safetensors */
#ifdef COLI_METAL
#include "backend_metal.h" /* coli_metal_init: affine pipelines for the store */
static int q36_iq2_expert_metal_enabled(void);   /* D1: registered zero-copy experts */
static pthread_once_t g_iq2_metal_once = PTHREAD_ONCE_INIT;
#ifdef C30E_FIRST_DIVERGENCE
static int c30e_force_cpu;
#endif
static void q36_iq2_metal_init_once(void) {
    const char *e = getenv("COLI_METAL_IQ2_XXS");
    if (e && *e && *e != '0') g_iq2_metal_ready = coli_metal_init();
    if (e && *e && *e != '0' && !g_iq2_metal_ready)
        fprintf(stderr, "[qwen36] native IQ2_XXS Metal unavailable; using CPU\n");
}
static int q36_iq2_metal_enabled(void) {
#ifdef C30E_FIRST_DIVERGENCE
    if (c30e_force_cpu) return 0;
#endif
    const char *e = getenv("COLI_METAL_IQ2_XXS");
    if (!e || !*e || *e == '0') return 0;
    pthread_once(&g_iq2_metal_once, q36_iq2_metal_init_once);
    return g_iq2_metal_ready;
}
#else
static int q36_iq2_metal_enabled(void) { return 0; }
#endif
#include "qwen36_embedding.h"     /* the embedding rows read in place from the checkpoint */
#include "qwen36_dense_file.h"    /* canonical.qc: the INT8 dense matrices, converted once */
#ifdef COLI_VULKAN
#include "backend_vulkan.h" /* COLI_VULKAN=1: the resident dense trunk on a Vulkan device */
static int g_vk_ready = 0;
static int g_vk_dense = 1;  /* COLI_VK_DENSE=0: the dense trunk stays on the CPU, the expert tier alone uses the device */
static int g_vk_import = 0; /* COLI_VK_IMPORT: the device reads the int8, f16 and f32 rows where the host keeps them */
#endif
/* The dense rows' host allocation. With COLI_VULKAN set (a VK=1 build), page-aligned and
 * a whole number of pages, so a device that shares the CPU's RAM can read them in place
 * (coli_vk_tensor_import) instead of holding a second copy; otherwise malloc. The
 * values, and what the CPU computes from them, are the same either way. */
#define Q36_PAGE 4096
static int q36_waligned(void){
#ifdef COLI_VULKAN
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VULKAN"); on = e && atoi(e) != 0; }
    return on;
#else
    return 0;
#endif
}
static void *q36_walloc(size_t bytes){
    if (q36_waligned()) {
        void *p = NULL;
        size_t sz = (bytes + Q36_PAGE - 1) / Q36_PAGE * Q36_PAGE;
        return posix_memalign(&p, Q36_PAGE, sz ? sz : Q36_PAGE) ? NULL : p;
    }
    return malloc(bytes);
}
static void q36_wfree(void *p){
    /* Windows' posix_memalign is _aligned_malloc. Every q/h allocation uses
     * the same cached choice as q36_walloc, including an int8 copy discarded
     * after int4 packing, so its matching release must follow that choice. */
    if (q36_waligned()) compat_aligned_free(p);
    else free(p);
}
static uint8_t *q36_iq2_gq_alloc(size_t bytes, size_t *registered_len) {
    if (registered_len) *registered_len=0;
#ifdef COLI_METAL
    if (q36_iq2_metal_enabled()) {
        const size_t page=16384;
        if (bytes>SIZE_MAX-(page-1)) return NULL;
        size_t len=(bytes+page-1)&~(page-1);
        void *p=NULL;
        if (posix_memalign(&p,page,len?len:page)) return (uint8_t *)malloc(bytes);
        memset(p,0,len?len:page);
        int registered=coli_metal_register_checked(p,len?len:page);
        if (registered_len && registered) *registered_len=len?len:page;
        return (uint8_t *)p;
    }
#else
    (void)registered_len;
#endif
    return (uint8_t *)malloc(bytes);
}
#ifdef COLI_QWEN_OWNER_TEST
/* Test-only observation points: never part of a production build. */
static void (*q36_test_before_weight_free)(void);
static void (*q36_test_before_cpu_fallback)(void);
#endif
static void q36_iq2_gq_free(void *p, size_t registered_len) {
    if (!p) return;
#ifdef COLI_METAL
    if (registered_len) coli_metal_unregister(p);
#else
    (void)registered_len;
#endif
#ifdef COLI_QWEN_OWNER_TEST
    if (q36_test_before_weight_free) q36_test_before_weight_free();
#endif
    free(p);
}
#include "gguf.h"          /* SNAP=model.gguf: read a GGUF in place, ggml weight types natively */
/* GGUF mode (SNAP names a .gguf). The file is llama.cpp's conversion of the
 * same checkpoint, which changes three things the forward pass reads, and
 * each is taken as the file stores it instead of transformed back:
 *  - RMSNorm weights are stored as full gamma (+1): the config says
 *    zero_centered_norms = 0 and load_norm_n takes the 1 off, as for a
 *    full-gamma safetensors checkpoint;
 *  - A_log is stored as A = -exp(A_log) (g_ssm_a_direct);
 *  - DeltaNet value heads are "tiled" instead of grouped by key head, so
 *    value head h reads key head h % kheads, not h / rep (g_dn_tiled).
 * Undoing the last one would mean permuting columns inside quantized blocks,
 * which is not lossless; reading in the file's order is. */
static gguf_ctx g_gg;
static gguf_ctx g_mmproj; static int g_mmproj_open;   /* a GGUF's vision tower, its own file (gguf.json "mmproj") */
static int   g_gguf = 0;
static int   g_gguf_dry = 0;       /* GGUF_CHECK=1: validate every tensor the loader wants, read none */
static int   g_gguf_plain = 0;     /* qwen3moe, qwen3, lfm3: llama.cpp's names for a Qwen3 layer (ffn_norm after attention) */
static int   g_ssm_a_direct = 0, g_dn_tiled = 0;
#ifdef COLI_SEGMENT_ADAPTER
#include "segment_runtime.h"
#include "segment_adapters.h"
#include "segment_adapter_internal.h"
#endif
#ifdef COLI_EDGE_ADAPTER
#include "edge_runtime.h"
#include "edge_adapters.h"
#include "edge_adapter_internal.h"
#include <limits.h>
#endif

#ifdef _WIN32
#include <windows.h>
#define sleep_ms(ms) Sleep(ms)
#else
#include <dlfcn.h>
#define sleep_ms(ms) usleep((ms) * 1000)
#endif

/* ---------- tokenizer (optional, for human-readable output) ---------- */
static char **g_tok = NULL;   /* id -> piece string (strdup'd) */
static int    g_tok_n = 0;

static int hexnib(char c){
    if (c>='0'&&c<='9') return c-'0';
    if (c>='a'&&c<='f') return c-'a'+10;
    if (c>='A'&&c<='F') return c-'A'+10;
    return 0;
}

/* ===== text -> ids : BPE encoder (mirrors HF/Qwen tokenizer.json) =====
 * Builds piece->id (reverse vocab) + pair->rank (merges) maps, plus the
 * GPT-2 byte-to-unicode mapping. Encode = special-token split + GPT-2 regex
 * pre-tokenize + per-piece ByteLevel map + BPE merges. */
typedef struct { char **keys; int *vals; int *used; int cap; } SMap;
static unsigned shash(const char *s){ unsigned h=2166136261u; while(*s){ h^=(unsigned char)*s++; h*=16777619u; } return h; }
static void smap_init(SMap *m,int cap){ m->cap=cap; m->keys=calloc((size_t)cap,sizeof(char*)); m->vals=malloc((size_t)cap*sizeof(int)); m->used=calloc((size_t)cap,sizeof(int)); }
static void smap_put(SMap *m,const char *k,int v){ if(!k)return; unsigned h=shash(k)&(m->cap-1); while(m->used[h]){ if(m->keys[h]&&strcmp(m->keys[h],k)==0){m->vals[h]=v;return;} h=(h+1)&(m->cap-1);} m->used[h]=1; m->keys[h]=(char*)k; m->vals[h]=v; }
static int smap_get(SMap *m,const char *k){ if(!m||!m->cap||!k)return -1; unsigned h=shash(k)&(m->cap-1); while(m->used[h]){ if(m->keys[h]&&strcmp(m->keys[h],k)==0)return m->vals[h]; h=(h+1)&(m->cap-1);} return -1; }

static SMap  g_rev;                 /* piece string -> id (encode) */
static SMap  g_merge;               /* "a\x1F b" pair -> rank (encode) */
static char  byte_sym_utf8[256][8]; /* byte -> UTF-8 of mapped codepoint */
static short g_unmap[512];          /* mapped codepoint -> original byte (-1 = unused) */
static int   g_nspecial = 0;
static char **g_sp_str = NULL; static int *g_sp_id = NULL; static int *g_sp_len = NULL;

static const char *jstr(jval *o,const char *k){ jval *v=json_get(o,k); return (v&&v->t==J_STR)?v->str:NULL; }
static double jnum(jval *o,const char *k){ jval *v=json_get(o,k); return (v&&v->t==J_NUM)?v->num:0; }

enum { U_W=0, U_L=1, U_M=2, U_N=3, U_P=4, U_O=5 };
/* Clef (clef_head.h) renders every request into the prompt its reference
 * tokenizes, so its token ids must be the reference's to the last one: the full
 * Unicode classes and the NFC normalizer. The regex is the one its tokenizer.json
 * and transformers' Qwen2Tokenizer apply, `[^\r\n\p{L}\p{N}]?\p{L}+` and
 * ` ?[^\s\p{L}\p{N}]+[\r\n]*`: a combining mark is not part of a letter run there
 * (measured: "x" U+0303 U+0304 "y" is three pieces), so it is classed with
 * punctuation and U_M never comes out. The ranges below are the original
 * approximation, kept for every other checkpoint so their ids do not move. */
static int g_tok_exact = 0;
#ifndef QWEN36_NO_MAIN
static int g_clef = 0;        /* a Clef decision head is loaded (DECIDE answered) */
#endif
static int uclass(unsigned cp){
    if (g_tok_exact) {
        if (is_S(cp)) return U_W;
        if (is_L(cp)) return U_L;
        if (is_N(cp)) return U_N;
        return U_P;
    }
    if (cp==0x20||cp==0x09||cp==0x0A||cp==0x0D||cp==0x0B||cp==0x0C) return U_W;
    if (cp==0x00A0||cp==0x2000||cp==0x2001||cp==0x2002||cp==0x2003||cp==0x2004||cp==0x2005||cp==0x2006||cp==0x2007||cp==0x2008||cp==0x2009||cp==0x200A||cp==0x2028||cp==0x2029||cp==0x202F||cp==0x205F||cp==0x3000||cp==0xFEFF) return U_W;
    if (cp>=0x30&&cp<=0x39) return U_N;
    if (cp>=0xFF10&&cp<=0xFF19) return U_N;
    if (cp>=0x0660&&cp<=0x0669) return U_N;
    if ((cp>=0x41&&cp<=0x5A)||(cp>=0x61&&cp<=0x7A)) return U_L;
    if (cp>=0x00C0&&cp<=0x024F) return U_L;
    if (cp>=0x0400&&cp<=0x04FF) return U_L;
    if (cp>=0x0600&&cp<=0x06FF) return U_L;
    if (cp>=0x1F00&&cp<=0x1FFF) return U_L;
    if (cp>=0x3040&&cp<=0x30FF) return U_L;
    if (cp>=0x3400&&cp<=0x4DBF) return U_L;
    if (cp>=0x4E00&&cp<=0x9FFF) return U_L;
    if (cp>=0xAC00&&cp<=0xD7A3) return U_L;
    if (cp>=0x300&&cp<=0x36F) return U_M;
    if (cp>=0x1AB0&&cp<=0x1AFF) return U_M;
    if (cp>=0x1DC0&&cp<=0x1DFF) return U_M;
    if (cp>=0x20D0&&cp<=0x20FF) return U_M;
    if (cp>=0xFE20&&cp<=0xFE2F) return U_M;
    if (cp>=0x21&&cp<=0x2F) return U_P;
    if (cp>=0x3A&&cp<=0x40) return U_P;
    if (cp>=0x5B&&cp<=0x60) return U_P;
    if (cp>=0x7B&&cp<=0x7E) return U_P;
    if (cp>=0x3000&&cp<=0x303F) return U_P;
    if (cp>=0xFF01&&cp<=0xFF0F) return U_P;
    if (cp>=0xFF1A&&cp<=0xFF20) return U_P;
    if (cp>=0xFF3B&&cp<=0xFF40) return U_P;
    if (cp>=0xFF5B&&cp<=0xFF65) return U_P;
    if (cp>=0x2010&&cp<=0x2027) return U_P;
    if (cp>=0x2030&&cp<=0x205E) return U_P;
    return U_O;
}
/* A serving payload is byte-counted and may end in a truncated multibyte
 * sequence. Treat that byte as one invalid unit without reading past it: this
 * is qwen38's utf8_decode, which the two engines share a pre-tokenizer with. */
static int utf8_decode(const char *s,int i,int n,int *adv){
    if(!s||i<0||i>=n){if(adv)*adv=0;return 0xfffd;}
    unsigned char c=(unsigned char)s[i]; int cp,a;
    if(c<0x80){cp=c;a=1;}
    else if((c>>5)==6){cp=c&0x1F;a=2;}
    else if((c>>4)==14){cp=c&0x0F;a=3;}
    else if((c>>3)==30){cp=c&0x07;a=4;}
    else {cp=c;a=1;}
    for(int k=1;k<a;k++){
        if(i+k>=n||((unsigned char)s[i+k]&0xC0)!=0x80){if(adv)*adv=1;return c;}
        cp=(cp<<6)|((unsigned char)s[i+k]&0x3F);
    }
    if(adv)*adv=a; return cp;
}
static int utf8_adv(const char *s,int i,int n){ int a; utf8_decode(s,i,n,&a); return a?a:1; }

static void build_byte_sym(void){
    for(int i=0;i<512;i++) g_unmap[i]=-1;
    int bs[256]; for(int b=0;b<256;b++) bs[b]=0;
    for(int b=33;b<=126;b++) bs[b]=1;
    for(int b=161;b<=172;b++) bs[b]=1;
    for(int b=174;b<=255;b++) bs[b]=1;
    int cn=0;
    for(int b=0;b<256;b++){
        int cp = bs[b]?b:(256+cn); if(!bs[b]) cn++;
        int k=0; unsigned c=(unsigned)cp;
        if(c<0x80) byte_sym_utf8[b][k++]=(char)c;
        else if(c<0x800){ byte_sym_utf8[b][k++]=0xC0|(c>>6); byte_sym_utf8[b][k++]=0x80|(c&0x3F); }
        else { byte_sym_utf8[b][k++]=0xE0|(c>>12); byte_sym_utf8[b][k++]=0x80|((c>>6)&0x3F); byte_sym_utf8[b][k++]=0x80|(c&0x3F); }
        byte_sym_utf8[b][k]=0;
        g_unmap[cp]=(short)b;   /* reverse: mapped codepoint -> original byte */
    }
}
static void push_id(int **ids,int *n,int *cap,int v){
    if(*n==*cap){
        *cap*=2;
        int *tmp=realloc(*ids,*cap*sizeof(int));
        if(!tmp){ fprintf(stderr,"qwen36: OOM reallocating token id buffer (%d entries)\n",*cap); exit(1); }
        *ids=tmp;
    }
    (*ids)[(*n)++]=v;
}

/* The special tokens a reply is written in (Muse Spark's messages: <|start|>assistant
 * to=...<|message|>...<|eom|>): they decode to their text so the gateway can read the
 * messages apart (openai_server.py MuseChannels); every other special decodes to nothing. */
static int q36_special_shown(const char *s){
    return s && (!strcmp(s,"<|start|>") || !strcmp(s,"<|message|>") || !strcmp(s,"<|eom|>"));
}
static int try_special(const char *s,int i,int n,int *id_out){
    int best_len=0,best_id=-1;
    for(int k=0;k<g_nspecial;k++){
        int L=g_sp_len[k]; if(L<=0||i+L>n) continue;
        if(memcmp(s+i,g_sp_str[k],L)==0){ if(L>best_len){best_len=L;best_id=g_sp_id[k];} }
    }
    *id_out=best_id; return best_len;
}
/* Pre-tokenize splitter, mirrors the HF/Qwen regex alternation:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
 *   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * g_pretok_d3: the same regex with \p{N}{1,3}, digits by three (LFM3's, a GGUF's
 * tokenizer.ggml.pre "lfm2").
 * Returns the byte index just past the piece starting at i. */
static int g_pretok_d3 = 0;
static int pretok_end(const char *s,int i,int n){
    if (s[i]=='\''){
        const char *cands[]={"ll","ve","re","s","t","m","d"}; int clen[]={2,2,2,1,1,1,1};
        int best=0;
        for(int c=0;c<7;c++){ int L=clen[c]; if(i+1+L>n) continue; int ok=1; for(int k=0;k<L;k++){ char a=(char)tolower((unsigned char)s[i+1+k]); if(a!=cands[c][k]){ok=0;break;} } if(ok&&L>best)best=L; }
        if(best>0) return i+1+best;
    }
    int adv; unsigned c0=utf8_decode(s,i,n,&adv);
    { /* rule2: optional non-(cr/lf/letter/number) prefix then letter/mark run */
        int k=i; unsigned c=c0; int prefix=0;
        if(k<n && c!='\r'&&c!='\n'&&uclass(c)!=U_L&&uclass(c)!=U_N){
            int a2; unsigned c1=utf8_decode(s,k+adv,n,&a2);
            if(uclass(c1)==U_L||uclass(c1)==U_M){ prefix=1; k+=adv; }
        }
        if(prefix || uclass(c)==U_L || uclass(c)==U_M){
            while(k<n){ int a; unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)==U_L||uclass(cc)==U_M) k+=a; else break; }
            return k;
        }
    }
    if(uclass(c0)==U_N){
        if(!g_pretok_d3) return i+adv;
        int k=i+adv;
        for(int d=1;d<3&&k<n;d++){ int a; unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)!=U_N) break; k+=a; }
        return k;
    }
    { /* rule4: optional space + punctuation run (+ trailing newlines) */
        int k=i;
        if(s[i]==' '&&i+1<n){ int a1; unsigned c1=utf8_decode(s,i+1,n,&a1); if(uclass(c1)!=U_W&&uclass(c1)!=U_L&&uclass(c1)!=U_N&&c1!='\r'&&c1!='\n'){ k=i+1; while(k<n){int a;unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)!=U_W&&uclass(cc)!=U_L&&uclass(cc)!=U_N&&cc!='\r'&&cc!='\n')k+=a; else break;} while(k<n&&(s[k]=='\r'||s[k]=='\n'))k++; return k; } }
        if(uclass(c0)!=U_W&&uclass(c0)!=U_L&&uclass(c0)!=U_N&&c0!='\r'&&c0!='\n'){ int k2=i; while(k2<n){int a;unsigned cc=utf8_decode(s,k2,n,&a); if(uclass(cc)!=U_W&&uclass(cc)!=U_L&&uclass(cc)!=U_N&&cc!='\r'&&cc!='\n')k2+=a; else break;} while(k2<n&&(s[k2]=='\r'||s[k2]=='\n'))k2++; return k2; }
    }
    if(uclass(c0)==U_W){
        /* The three whitespace rules, in the regex's order. `last` is where the
         * final whitespace char of the run starts, `nl_end` where the last CR/LF
         * inside the run ends. */
        int k=i,last=i,nl_end=-1;
        while(k<n){int a;unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)!=U_W) break; last=k; k+=a; if(cc=='\r'||cc=='\n') nl_end=k;}
        /* rule5: \s*[\r\n]+ -- greedy up to the LAST newline; spaces after it
         * belong to the next piece ("\n  x" is "\n" then " " then " x"). */
        if(nl_end>0) return nl_end;
        /* rule6: \s+(?!\S) -- a run followed by a non-space keeps its last char
         * for the next piece, which then takes it as " x" or " ." (HF: "  <" is
         * " " then " <", not "  " then "<"). A single char cannot back off and
         * falls to rule7, \s+, which takes it whole. */
        if(k<n && last>i) return last;
        return k;
    }
    return i+adv;
}
static void bpe_piece(const char *piece,int len,int **ids,int *n,int *cap);
/* Flint's pre-tokenizer (its tokenizer.json): a Sequence of three Splits, each Isolated,
 * every one on the pieces the one before left:
 *   1. \p{N}{1,3}
 *   2. [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
 *   3. A: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *      B: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *      D: ' ?[\p{P}\p{S}]+[\r\n]*'   E: \s*[\r\n]+   F: \s+(?!\S)   G: \s+
 * So a digit group and a CJK run are pieces of their own, the regex never reaches across
 * them, and what it matches nowhere (a control character) is a piece up to its next match.
 * The letter rules replay the regex's backtracking order as tok.h's o200k splitter does. */
static int g_pretok_flint = 0;
static int fl_cjk(uint32_t c){ return (c>=0x4E00&&c<=0x9FA5)||(c>=0x3040&&c<=0x309F)||(c>=0x30A0&&c<=0x30FF); }
#define FL_S1(c) (is_U(c)||is_X(c))
#define FL_S2(c) (is_X(c)||(is_L(c)&&!is_U(c)))
static int fl_contraction(const uint32_t *cp,int n,int k){
    if(k<n && cp[k]=='\'' && k+1<n){
        uint32_t d=cp[k+1]>='A'&&cp[k+1]<='Z'?cp[k+1]+32:cp[k+1];
        if(k+2<n){ uint32_t e=cp[k+2]>='A'&&cp[k+2]<='Z'?cp[k+2]+32:cp[k+2];
            if((d=='r'&&e=='e')||(d=='v'&&e=='e')||(d=='l'&&e=='l')) return k+3; }
        if(d=='s'||d=='t'||d=='m'||d=='d') return k+2;
    }
    return k;
}
static int fl_letters(const uint32_t *cp,int n,int i){
    for(int branch=0;branch<2;branch++)
        for(int pfx=1;pfx>=0;pfx--){
            int j0=i;
            if(pfx){ uint32_t c=cp[i]; if(c=='\r'||c=='\n'||is_L(c)||is_N(c)||i+1>=n) continue; j0=i+1; }
            int m1=j0; while(m1<n && FL_S1(cp[m1])) m1++;
            if(branch==0){   /* A: S1* given back until S2+ takes one */
                for(int sp=m1;sp>=j0;sp--)
                    if(sp<n && FL_S2(cp[sp])){ int k=sp+1; while(k<n && FL_S2(cp[k])) k++; return fl_contraction(cp,n,k); }
            } else if(m1>j0){   /* B */
                int k=m1; while(k<n && FL_S2(cp[k])) k++; return fl_contraction(cp,n,k);
            }
        }
    return -1;
}
/* the end of the third Split's match at i in cp[0..n), or -1 */
static int fl_match(const uint32_t *cp,int n,int i){
    int e=fl_letters(cp,n,i); if(e>i) return e;
    int j=i;
    if(cp[i]==' ' && j+1<n && is_PS(cp[j+1])) j++;
    if(j<n && is_PS(cp[j])){
        while(j<n && is_PS(cp[j])) j++;
        while(j<n && (cp[j]=='\r'||cp[j]=='\n')) j++;
        return j;
    }
    int r=i; while(r<n && is_S(cp[r])) r++;
    if(r>i){
        int last=-1; for(int k=i;k<r;k++) if(cp[k]=='\r'||cp[k]=='\n') last=k;
        if(last>=0) return last+1;
        int end=r<n?r-1:r; return end>i?end:i+1;
    }
    return -1;
}
/* o200k's pre-tokenizer (GPT-4o, Llama 4's tiktoken pattern; Muse Spark's l4_200k_base, a
 * GGUF's tokenizer.ggml.pre "gpt-4o"), as tok.h's pretok_chunk_o200k splits:
 *   A|B: Flint's letter rules (fl_letters)   C: \p{N}{1,3}
 *   D: ' ?[^\s\p{L}\p{N}]+[\r\n/]*'   E: \s*[\r\n]+   F: \s+(?!\S)   G: \s+
 * g_ignore_merges: a piece that is a token of its own is that token (tiktoken's rule, HF's
 * ignore_merges), the merges only for the others. */
static int g_pretok_o200k = 0, g_ignore_merges = 0;
static void o200k_encode_span(const char *s,int a,int b,int **ids,int *n,int *cap){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((size_t)(nb+1)*sizeof(uint32_t)); int *off=malloc((size_t)(nb+2)*sizeof(int));
    if(!cp||!off){ fprintf(stderr,"qwen36: OOM pre-tokenizing\n"); exit(1); }
    int m=0;
    for(int i=a;i<b;){ int adv; cp[m]=utf8_decode(s,i,b,&adv); if(adv<1) adv=1; off[m++]=i; i+=adv; }
    off[m]=b;
    #define O2NL(c) ((c)=='\r'||(c)=='\n')
    for(int i=0;i<m;){
        int j=fl_letters(cp,m,i);
        if(j<=i && is_N(cp[i])){ j=i; while(j<m && j-i<3 && is_N(cp[j])) j++; }
        if(j<=i){   /* D */
            int k=i;
            if(cp[i]==' ' && k+1<m && !is_S(cp[k+1]) && !is_L(cp[k+1]) && !is_N(cp[k+1])) k++;
            if(k<m && !is_S(cp[k]) && !is_L(cp[k]) && !is_N(cp[k])){
                while(k<m && !is_S(cp[k]) && !is_L(cp[k]) && !is_N(cp[k])) k++;
                while(k<m && (O2NL(cp[k]) || cp[k]=='/')) k++;
                j=k;
            }
        }
        if(j<=i){   /* E, F, G */
            int r=i; while(r<m && is_S(cp[r])) r++;
            if(r>i){
                int last=-1; for(int k=i;k<r;k++) if(O2NL(cp[k])) last=k;
                if(last>=0) j=last+1;
                else { int end=r<m?r-1:r; j=end>i?end:i+1; }
            }
        }
        if(j<=i) j=i+1;
        bpe_piece(s+off[i],off[j]-off[i],ids,n,cap);
        i=j;
    }
    #undef O2NL
    free(cp); free(off);
}
static void flint_encode_span(const char *s,int a,int b,int **ids,int *n,int *cap){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((size_t)(nb+1)*sizeof(uint32_t)); int *off=malloc((size_t)(nb+2)*sizeof(int));
    if(!cp||!off){ fprintf(stderr,"qwen36: OOM pre-tokenizing\n"); exit(1); }
    int m=0;
    for(int i=a;i<b;){ int adv; cp[m]=utf8_decode(s,i,b,&adv); if(adv<1) adv=1; off[m++]=i; i+=adv; }
    off[m]=b;
    for(int i=0;i<m;){
        int j;
        if(is_N(cp[i])){ j=i; while(j<m && j-i<3 && is_N(cp[j])) j++; }
        else if(fl_cjk(cp[i])){ j=i; while(j<m && fl_cjk(cp[j])) j++; }
        else {
            int seg=i; while(seg<m && !is_N(cp[seg]) && !fl_cjk(cp[seg])) seg++;
            j=fl_match(cp+0,seg,i);
            if(j<=i){ j=i+1; while(j<seg && fl_match(cp,seg,j)<0) j++; }
        }
        bpe_piece(s+off[i],off[j]-off[i],ids,n,cap);
        i=j;
    }
    free(cp); free(off);
}
static void bpe_piece(const char *piece,int len,int **ids,int *n,int *cap){
    if(len<=0) return;
    if(g_ignore_merges){   /* the piece whole, when the vocabulary has it */
        size_t tl=0; for(int b=0;b<len;b++) tl+=strlen(byte_sym_utf8[(unsigned char)piece[b]]);
        char *whole=malloc(tl+1); if(!whole){ fprintf(stderr,"qwen36: OOM in BPE\n"); exit(1); }
        whole[0]=0; for(int b=0;b<len;b++) strcat(whole,byte_sym_utf8[(unsigned char)piece[b]]);
        int id=smap_get(&g_rev,whole); free(whole);
        if(id>=0){ push_id(ids,n,cap,id); return; }
    }
    int sc=0,scap=16; char **syms=malloc(scap*sizeof(char*));
    for(int b=0;b<len;b++){
        const char *sym=byte_sym_utf8[(unsigned char)piece[b]];
        int sl=(int)strlen(sym); char *d=malloc(sl+1); memcpy(d,sym,sl); d[sl]=0;
        if(sc==scap){
            scap*=2;
            char **tmp=realloc(syms,scap*sizeof(char*));
            if(!tmp){ fprintf(stderr,"qwen36: OOM reallocating BPE symbol buffer (%d entries)\n",scap); exit(1); }
            syms=tmp;
        }
        syms[sc++]=d;
    }
    while(sc>1){
        int best=-1,besti=-1;
        for(int k=0;k<sc-1;k++){
            const char *a=syms[k],*b=syms[k+1];
            size_t kl=(size_t)strlen(a)+1+(size_t)strlen(b)+1;
            char *key=malloc(kl); snprintf(key,kl,"%s\x1F%s",a,b);
            int r=smap_get(&g_merge,key); free(key);
            if(r>=0 && (best<0||r<best)){best=r;besti=k;}
        }
        if(besti<0) break;
        char *m=malloc(strlen(syms[besti])+strlen(syms[besti+1])+1);
        strcpy(m,syms[besti]); strcat(m,syms[besti+1]);
        free(syms[besti]); free(syms[besti+1]); syms[besti]=m;
        for(int k=besti+1;k<sc-1;k++) syms[k]=syms[k+1]; sc--;
    }
    for(int k=0;k<sc;k++){ int id=smap_get(&g_rev,syms[k]); if(id<0) id=0; push_id(ids,n,cap,id); free(syms[k]); }
    free(syms);
}
/* The next added token at or after i, or n when there is none. HF splits the
 * added tokens out FIRST and pre-tokenizes only the ordinary text between them.
 * Looking for the special at the start of each piece is not the same thing: the
 * punctuation rule ` ?[^\s\p{L}\p{M}\p{N}]+` swallows the `<|` of `<|im_end|>`
 * together with the `.` before it, so the special was never at a piece start and
 * got encoded as text (#1653: `X.<|im_end|>` was 7 tokens instead of 3, and
 * every chat turn ending in punctuation paid +4). qwen38.c already splits this
 * way; this is the same shape. */
static int next_special(const char *s,int i,int n){
    for(int k=i;k<n;k++){ int sid; if(try_special(s,k,n,&sid)>0) return k; }
    return n;
}
static void encode_text(const char *text,int **out_ids,int *out_n){
    int cap=1024,n=0; int *ids=malloc(cap*sizeof(int));
    int tlen=(int)strlen(text); int i=0;
    while(i<tlen){
        int sid; int L=try_special(text,i,tlen,&sid);
        if(L>0){ push_id(&ids,&n,&cap,sid); i+=L; continue; }
        /* Ordinary text runs to the next added token, and the pre-tokenizer
         * sees that boundary as the end of its input, exactly as HF's does. */
        int end=next_special(text,i+1,tlen);
        if(g_tok_exact){
            /* the added tokens are matched on the original bytes (normalized=false),
             * the ordinary span is NFC-normalized before the regex (qwen38.c) */
            char *norm=NULL; size_t nl=0;
            if(q38_nfc_normalize(text+i,(size_t)(end-i),&norm,&nl)||nl>(size_t)INT_MAX){
                free(norm); fprintf(stderr,"[enc] NFC normalization failed\n"); exit(1);
            }
            for(int k=0;k<(int)nl;){
                int j=pretok_end(norm,k,(int)nl); if(j<=k) j=k+utf8_adv(norm,k,(int)nl);
                if(j>(int)nl) j=(int)nl;
                bpe_piece(norm+k,j-k,&ids,&n,&cap);
                k=j;
            }
            free(norm); i=end; continue;
        }
        if(g_pretok_flint){ flint_encode_span(text,i,end,&ids,&n,&cap); i=end; continue; }
        if(g_pretok_o200k){ o200k_encode_span(text,i,end,&ids,&n,&cap); i=end; continue; }
        while(i<end){
            int j=pretok_end(text,i,end); if(j<=i) j=i+utf8_adv(text,i,end);
            if(j>end) j=end;
            bpe_piece(text+i,j-i,&ids,&n,&cap);
            i=j;
        }
    }
    *out_ids=ids; *out_n=n;
}

/* Load Qwen tokenizer.json and build an id->piece table from model.vocab
 * and added_tokens. Merges are irrelevant for decoding. */
static void load_tokenizer(const char *path){
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[tok] cannot open %s\n", path); return; }
    fseek(f,0,SEEK_END); long n = ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc(n+1);
    if (fread(buf,1,(size_t)n,f) != (size_t)n) { /* ignore short read */ }
    buf[n] = 0; fclose(f);
    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    jval *model = json_get(root, "model"); if (!model) model = root;
    jval *vocab = json_get(model, "vocab");
    if (!vocab) vocab = json_get(model, "tokens");
    if (!vocab) { fprintf(stderr, "[tok] no model.vocab/tokens in %s\n", path); free(buf); return; }
    jval *adds = json_get(root, "added_tokens");
    {   /* Flint's pre-tokenizer: a Split of \p{N}{1,3} first, and the punctuation class later */
        jval *pt = json_get(root, "pre_tokenizer"), *seq = pt ? json_get(pt, "pretokenizers") : NULL;
        int digits = 0, ps = 0;
        for (int k = 0; seq && seq->t == J_ARR && k < seq->len; k++) {
            jval *pat = json_get(seq->kids[k], "pattern"), *rx = pat ? json_get(pat, "Regex") : NULL;
            if (!rx || rx->t != J_STR) continue;
            if (k == 0 && !strcmp(rx->str, "\\p{N}{1,3}")) digits = 1;
            if (strstr(rx->str, "[\\p{P}\\p{S}]") && strstr(rx->str, "\\p{Lu}")) ps = 1;
        }
        g_pretok_flint = digits && ps;
        if (g_pretok_flint) fprintf(stderr, "[tok] Flint's pre-tokenizer (digits by three, CJK runs, o200k letters)\n");
        /* o200k's one regex (its letter rules and the "[\r\n/]*" tail of its punctuation rule) */
        for (int k = 0; !g_pretok_flint && seq && seq->t == J_ARR && k < seq->len; k++) {
            jval *pat = json_get(seq->kids[k], "pattern"), *rx = pat ? json_get(pat, "Regex") : NULL;
            if (rx && rx->t == J_STR && strstr(rx->str, "\\p{Lu}") && strstr(rx->str, "[\\r\\n/]*")) g_pretok_o200k = 1;
        }
        /* the Qwen regex with \p{N}{1,3} (LFM3's): digits by three */
        for (int k = 0; !g_pretok_flint && !g_pretok_o200k && seq && seq->t == J_ARR && k < seq->len; k++) {
            jval *pat = json_get(seq->kids[k], "pattern"), *rx = pat ? json_get(pat, "Regex") : NULL;
            if (rx && rx->t == J_STR && strstr(rx->str, "|\\p{N}{1,3}|") && strstr(rx->str, "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+")) g_pretok_d3 = 1;
        }
        if (g_pretok_d3) fprintf(stderr, "[tok] digits by three\n");
        jval *im = json_get(model, "ignore_merges");
        g_ignore_merges = im && im->t == J_BOOL && im->boolean;
        if (g_pretok_o200k) fprintf(stderr, "[tok] o200k's pre-tokenizer%s\n", g_ignore_merges ? ", whole pieces first" : "");
    }

    int mx = 0;
    if (vocab->t == J_OBJ){
        for (int i=0;i<vocab->len;i++){ int id=(int)vocab->kids[i]->num; if(id>mx)mx=id; }
    } else {
        mx = vocab->len - 1;
    }
    if (adds && adds->t==J_ARR){
        for (int k=0;k<adds->len;k++){
            jval *t = adds->kids[k];
            int id = (int)jnum(t,"id");
            if (id > mx) mx = id;
        }
    }

    g_tok = calloc((size_t)mx+1, sizeof(char*));
    if (vocab->t == J_OBJ){
        for (int i=0;i<vocab->len;i++){ int id=(int)vocab->kids[i]->num; if(id>=0 && id<=mx) g_tok[id]=strdup(vocab->keys[i]); }
    } else {
        for (int i=0;i<vocab->len;i++){ if(vocab->kids[i] && vocab->kids[i]->t==J_STR) g_tok[i]=strdup(vocab->kids[i]->str); }
    }
    if (adds && adds->t==J_ARR){
        for (int k=0;k<adds->len;k++){
            jval *t = adds->kids[k];
            const char *c = jstr(t,"content");
            int id = (int)jnum(t,"id");
            /* Only the non-special ones: <think>, </think>, <tool_call>,
             * <tool_response> are text the gateway parses. Special tokens
             * (<|im_start|>, <|endoftext|>, ...) keep decoding to nothing,
             * as reference decoding does with skip_special_tokens. */
            jval *sp = json_get(t,"special");
            if (sp && sp->t==J_BOOL && sp->boolean && !q36_special_shown(c)) continue;
            if (c && id>=0 && id<=mx && !g_tok[id])
                g_tok[id]=strdup(c);
        }
    }
    g_tok_n = mx+1;

    /* ---- encoder tables (text -> ids) ---- */
    smap_init(&g_rev, 1<<19);
    for (int i=0;i<g_tok_n;i++) if (g_tok[i]) smap_put(&g_rev, g_tok[i], i);

    smap_init(&g_merge, 1<<19);
    jval *merges = json_get(model, "merges");
    if (merges && merges->t==J_ARR){
        for (int r=0;r<merges->len;r++){
            /* Two on-disk spellings for one merge table: legacy tokenizer.json
             * writes "a b" strings, tokenizers >= 0.20 (transformers 4.45+,
             * the Qwen3.6 checkpoints included) writes ["a","b"] pairs.  The
             * string-only reader SILENTLY indexed zero merges from the pair
             * form, and encode_text degraded to one token per byte-symbol --
             * 24 tokens for a 24-char prompt, real-model run -- because
             * bpe_piece treats an empty merge table as "nothing to merge",
             * not as an error. */
            jval *mk = merges->kids[r];
            const char *a, *b;
            int la, lb;
            if (mk && mk->t==J_STR && mk->str){
                const char *sp = strchr(mk->str, ' '); if(!sp) continue;
                a = mk->str; la = (int)(sp - mk->str);
                b = sp + 1;  lb = (int)strlen(b);
            } else if (mk && mk->t==J_ARR && mk->len==2 &&
                       mk->kids[0] && mk->kids[0]->t==J_STR && mk->kids[0]->str &&
                       mk->kids[1] && mk->kids[1]->t==J_STR && mk->kids[1]->str){
                a = mk->kids[0]->str; la = (int)strlen(a);
                b = mk->kids[1]->str; lb = (int)strlen(b);
            } else continue;
            char *key=malloc(la+1+lb+1);
            memcpy(key,a,la); key[la]=0x1F; memcpy(key+la+1,b,lb); key[la+1+lb]=0;
            smap_put(&g_merge, key, r);
        }
    }
    if (adds && adds->t==J_ARR && g_nspecial==0){
        g_nspecial = adds->len;
        g_sp_str = malloc(g_nspecial*sizeof(char*));
        g_sp_id   = malloc(g_nspecial*sizeof(int));
        g_sp_len  = malloc(g_nspecial*sizeof(int));
        for (int k=0;k<adds->len;k++){
            jval *t = adds->kids[k];
            const char *c = jstr(t,"content");
            g_sp_str[k] = c?strdup(c):strdup("");
            g_sp_id[k]  = (int)jnum(t,"id");
            g_sp_len[k] = (int)strlen(g_sp_str[k]);
        }
    }
    build_byte_sym();

    fprintf(stderr, "[tok] loaded %d pieces (max id %d) from %s\n", vocab->len, mx, path);
    free(buf);
}

/* The tokenizer a GGUF carries (tokenizer.ggml.tokens / merges / token_type),
 * into the same tables load_tokenizer builds from tokenizer.json. token_type 3
 * (CONTROL) is what HF calls a special added token: no decode piece, split out
 * before BPE. 4 (USER_DEFINED) is a non-special added token (<think>,
 * <tool_call>): decoded as text and also split out. Everything else is vocab. */
static int load_tokenizer_gguf(const gguf_ctx *g){
    const gguf_kv *tk = gguf_get(g, "tokenizer.ggml.tokens");
    const gguf_kv *mg = gguf_get(g, "tokenizer.ggml.merges");
    const gguf_kv *ty = gguf_get(g, "tokenizer.ggml.token_type");
    const char *model = gguf_get_str(g, "tokenizer.ggml.model");
    if (!tk || tk->type != GGUF_T_ARRAY || tk->atype != GGUF_T_STRING || tk->n == 0 || tk->n > (1u << 22)) {
        fprintf(stderr, "[tok] the GGUF carries no usable tokenizer.ggml.tokens\n"); return -1;
    }
    if (model && strcmp(model, "gpt2")) {
        fprintf(stderr, "[tok] GGUF tokenizer model is '%s', not byte-level BPE (gpt2): refusing\n", model); return -1;
    }
    const char *pre = gguf_get_str(g, "tokenizer.ggml.pre");
    g_pretok_flint = pre && !strcmp(pre, "flint");
    g_pretok_o200k = g_ignore_merges = pre && (!strcmp(pre, "gpt-4o") || !strcmp(pre, "llama4"));   /* tiktoken's split and rule */
    if (pre && !strcmp(pre, "lfm2")) g_pretok_d3 = g_ignore_merges = 1;   /* LFM3: digits by three, whole pieces first */
    int n = (int)tk->n;
    const int32_t *types = (ty && ty->type == GGUF_T_ARRAY && (ty->atype == GGUF_T_I32 || ty->atype == GGUF_T_U32) && ty->n == tk->n)
                           ? (const int32_t *)ty->arr : NULL;
    g_tok = calloc((size_t)n, sizeof(char*));
    if (!g_tok) { fprintf(stderr, "[tok] out of memory\n"); return -1; }
    int nsp = 0;
    for (int i = 0; i < n; i++) {
        int t = types ? types[i] : 1;
        if (t == 3 || t == 4) nsp++;
        if (t == 3 && !q36_special_shown(tk->strs[i])) continue;
        g_tok[i] = strdup(tk->strs[i] ? tk->strs[i] : "");
    }
    g_tok_n = n;
    smap_init(&g_rev, 1<<19);
    for (int i = 0; i < g_tok_n; i++) if (g_tok[i]) smap_put(&g_rev, g_tok[i], i);
    smap_init(&g_merge, 1<<19);
    int nm = 0;
    if (mg && mg->type == GGUF_T_ARRAY && mg->atype == GGUF_T_STRING) {
        for (uint64_t r = 0; r < mg->n; r++) {
            const char *str = mg->strs[r]; if (!str) continue;
            const char *sp = strchr(str, ' '); if (!sp) continue;
            int la = (int)(sp - str), lb = (int)strlen(sp + 1);
            char *key = malloc((size_t)la + 1 + (size_t)lb + 1);
            memcpy(key, str, (size_t)la); key[la] = 0x1F; memcpy(key + la + 1, sp + 1, (size_t)lb); key[la + 1 + lb] = 0;
            smap_put(&g_merge, key, (int)r); nm++;
        }
    }
    if (g_nspecial == 0 && nsp) {
        g_sp_str = malloc((size_t)nsp * sizeof(char*)); g_sp_id = malloc((size_t)nsp * sizeof(int)); g_sp_len = malloc((size_t)nsp * sizeof(int));
        for (int i = 0; i < n; i++) {
            int t = types ? types[i] : 1;
            if (t != 3 && t != 4) continue;
            g_sp_str[g_nspecial] = strdup(tk->strs[i] ? tk->strs[i] : "");
            g_sp_id[g_nspecial] = i; g_sp_len[g_nspecial] = (int)strlen(g_sp_str[g_nspecial]);
            g_nspecial++;
        }
    }
    build_byte_sym();
    fprintf(stderr, "[tok] loaded %d pieces, %d merges, %d added tokens from the GGUF\n", n, nm, g_nspecial);
    return 0;
}

/* Decode token ids to text using g_tok, writing to stdout. Handles Qwen's
 * byte-representation markers (Ġ=space, Ċ=newline, ▁=space) and <0xXX> byte
 * fallback. Only active when a tokenizer was loaded. */
/* ---- streaming / incremental decode support ---- */
static int    g_stream = 0;            /* 1 = emit tokens as they are generated */
static unsigned char g_sbuf[16];       /* carries a partial UTF-8 char across tokens */
static int    g_sbn = 0;

/* ---- OpenAI-compatible output + timing ---- */
static int    g_openai = 0;            /* 1 = emit OpenAI Chat Completions format (SSE/JSON) */
static double g_gen_t0 = 0;            /* generate() start (monotonic seconds) */
static double g_ttft   = -1;           /* time to first token (s); -1 = unset */
static long   g_oa_created = 0;        /* unix timestamp for OpenAI "created" */
static char   g_oa_id[64];             /* OpenAI-style id, e.g. chatcmpl-... */
static const char *g_model = "qwen3.6-35b-a3b-colibri";
static double now_s(void);   /* forward decl; defined later near model code */

/* Output sink for server mode: when g_sock_out >= 0, SSE/JSON bytes are routed
 * to the live socket via g_sock_send instead of stdout. Lets qwen36_serve.c
 * reuse all emit logic without any change to the CLI path. */
static long long g_sock_out = -1;
static void (*g_sock_send)(long long fd, const char *buf, int n) = NULL;

/* JSON-escape a byte string into out (no surrounding quotes). Returns length. */
static int json_escape(const unsigned char *s, int n, char *out, int outsz){
    int o = 0;
    for (int i=0;i<n;i++){
        unsigned char c = s[i];
        if (c == '"'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='"'; } }
        else if (c == '\\'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='\\'; } }
        else if (c == '\n'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='n'; } }
        else if (c == '\r'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='r'; } }
        else if (c == '\t'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='t'; } }
        else if (c == '\b'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='b'; } }
        else if (c == '\f'){ if(o+2<outsz){ out[o++]='\\'; out[o++]='f'; } }
        else if (c < 0x20){ if(o+6<outsz){ sprintf(out+o, "\\u%04x", c); o+=6; } }
        else { if(o+1<outsz) out[o++] = (char)c; }
    }
    if (o < outsz) out[o] = 0;
    return o;
}

/* Append b[0..n) into buf (*bn), extract as many LEADING complete UTF-8
 * codepoints as possible into out[0..*outn) (max 255). Trailing partial
 * sequence stays in buf. Returns bytes written to out. The codepoints are
 * taken after every byte, so buf only ever holds a partial one (at most
 * three bytes): appending the whole token first cut every byte past the
 * 16th, and a Cyrillic word is often a token longer than that (" экскурсии"
 * 19 bytes, " удовольствием" 27), #2492. */
static int utf8_drain(unsigned char *buf, int *bn, const unsigned char *b, int n, unsigned char *out, int *outn){
    *outn = 0;
    for (int k=0;k<n;k++){
        if (*bn < 16) buf[(*bn)++] = b[k];
        int j = 0;
        while (j < *bn){
            unsigned char lead = buf[j]; int need;
            if (lead < 0x80) need = 1;
            else if ((lead & 0xE0) == 0xC0) need = 2;
            else if ((lead & 0xF0) == 0xE0) need = 3;
            else if ((lead & 0xF8) == 0xF0) need = 4;
            else { memmove(buf+j, buf+j+1, *bn-j-1); (*bn)--; continue; }
            if (j+need > *bn) break;
            if (*outn + need <= 255){ for (int x=0;x<need;x++) out[(*outn)++] = buf[j+x]; }
            memmove(buf+j, buf+j+need, *bn-j-need);
            *bn -= need;
        }
    }
    return *outn;
}

/* Emit one Server-Sent-Event chunk (OpenAI streaming uses `data: <json>` lines). */
static void sse_chunk(const char *json){
    char hdr[8]; int hl = snprintf(hdr, sizeof hdr, "data: ");
    if (g_sock_out >= 0 && g_sock_send){
        g_sock_send(g_sock_out, hdr, hl);
        g_sock_send(g_sock_out, json, (int)strlen(json));
        g_sock_send(g_sock_out, "\n\n", 2);
    } else {
        fwrite(hdr, 1, (size_t)hl, stdout);
        fwrite(json, 1, (size_t)strlen(json), stdout);
        fwrite("\n\n", 1, 2, stdout);
        fflush(stdout);
    }
}

/* Decode a single token id into its raw (unmapped) bytes.
 * The vocab stores byte-level BPE pieces: each piece is UTF-8 of the
 * GPT-2 byte_to_unicode-mapped codepoints. We reverse that mapping so the
 * output is the original text bytes (correct for CJK / non-ASCII too).
 * <0xXX> byte-fallback tokens emit the raw byte directly. */
static void decode_id_to_bytes(int id, unsigned char *out, int *outn){
    *outn = 0;
    if (!g_tok || id<0 || id>=g_tok_n || !g_tok[id]) return;
    const unsigned char *pc = (const unsigned char*)g_tok[id];
    /* byte-fallback token: <0xXX> -> raw byte */
    if (pc[0]=='<' && pc[1]=='0' && pc[2]=='x' && pc[5]=='>'){
        out[(*outn)++] = (unsigned char)(hexnib((char)pc[3])*16 + hexnib((char)pc[4]));
        return;
    }
    int i = 0;
    while (pc[i]){
        int cp, extra;
        if (pc[i] < 0x80){ cp = pc[i]; extra = 0; }
        else if ((pc[i] & 0xE0) == 0xC0){ cp = pc[i] & 0x1F; extra = 1; }
        else if ((pc[i] & 0xF0) == 0xE0){ cp = pc[i] & 0x0F; extra = 2; }
        else if ((pc[i] & 0xF8) == 0xF0){ cp = pc[i] & 0x07; extra = 3; }
        else { i++; continue; }                 /* stray lead byte, skip */
        int ok = 1;
        for (int e=0; e<extra; e++){ if (!pc[i+1+e]){ ok=0; break; } cp = (cp<<6) | (pc[i+1+e] & 0x3F); }
        i += 1 + extra;
        if (!ok) continue;
        if (cp == 0x2581) out[(*outn)++] = ' ';             /* SentencePiece space marker (kept safe) */
        else if (cp < 512 && g_unmap[cp] >= 0) out[(*outn)++] = (unsigned char)g_unmap[cp]; /* reverse byte_to_unicode */
        else out[(*outn)++] = (unsigned char)cp;
        if (*outn >= 255) break;
    }
}

/* Decode a range of token ids into a NUL-terminated text buffer (non-streaming). */
static int decode_range(const int *arr, int from, int to, char *ob, int obsz){
    unsigned char sb[16]; int sbn = 0; int o = 0;
    for (int i=from;i<to;i++){
        unsigned char tmp[256]; int tn = 0; decode_id_to_bytes(arr[i], tmp, &tn);
        unsigned char chunk[256]; int cn = 0; utf8_drain(sb, &sbn, tmp, tn, chunk, &cn);
        for (int k=0;k<cn && o<obsz-1;k++) ob[o++] = (char)chunk[k];
    }
    for (int k=0;k<sbn && o<obsz-1;k++) ob[o++] = (char)sb[k];   /* flush any trailing partial */
    if (o < obsz) ob[o] = 0;
    return o;
}

/* Append bytes to a buffer and flush any complete UTF-8 codepoints; any
 * trailing partial sequence is left in the buffer for the next call. */
static void out_bytes(unsigned char *buf, int *bn, const unsigned char *b, int n){
    for (int k=0; k<n; k++){
        if (*bn < 16) buf[(*bn)++] = b[k];
        int j = 0;
        while (j < *bn){
            unsigned char lead = buf[j]; int need;
            if (lead < 0x80) need = 1;
            else if ((lead & 0xE0) == 0xC0) need = 2;
            else if ((lead & 0xF0) == 0xE0) need = 3;
            else if ((lead & 0xF8) == 0xF0) need = 4;
            else { putchar(buf[j]); memmove(buf+j, buf+j+1, *bn-j-1); (*bn)--; continue; }
            if (j+need > *bn) break;
            fwrite(buf+j, 1, (size_t)need, stdout);
            memmove(buf+j, buf+j+need, *bn-j-need);
            *bn -= need;
        }
    }
}

static void print_decoded(const int *arr, int from, int to){
    unsigned char buf[16]; int bn = 0;
    for (int i=from;i<to;i++){
        unsigned char tmp[256]; int tn = 0;
        decode_id_to_bytes(arr[i], tmp, &tn);
        out_bytes(buf, &bn, tmp, tn);
    }
    if (bn) fwrite(buf, 1, (size_t)bn, stdout);
}

/* Streaming variants: emit one token at a time. In OpenAI mode each token is
 * one SSE `chat.completion.chunk` (delta.content = decoded text for this token,
 * carrying partial UTF-8 across tokens so CJK never splits mid-codepoint).
 * Otherwise emit raw readable text, flushing complete UTF-8 codepoints. */
static void stream_token(int id){
    if (g_openai){
        if (g_ttft < 0) g_ttft = now_s() - g_gen_t0;   /* TTFT on first token */
        if (!g_tok){
            char jb[512];
            snprintf(jb, sizeof jb,
              "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
              "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%d\"},\"finish_reason\":null}]}",
              g_oa_id, g_oa_created, g_model, id);
            sse_chunk(jb); return;
        }
        unsigned char tmp[256]; int tn = 0;
        decode_id_to_bytes(id, tmp, &tn);
        unsigned char chunk[256]; int cn = 0;
        utf8_drain(g_sbuf, &g_sbn, tmp, tn, chunk, &cn);
        if (cn > 0){
            char esc[1024]; json_escape(chunk, cn, esc, sizeof esc);
            char jb[2048];
            snprintf(jb, sizeof jb,
              "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
              "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}",
              g_oa_id, g_oa_created, g_model, esc);
            sse_chunk(jb);
        }
        return;
    }
    /* default raw-text streaming */
    if (!g_tok){ printf("%d ", id); fflush(stdout); return; }
    unsigned char tmp[256]; int tn = 0;
    decode_id_to_bytes(id, tmp, &tn);
    out_bytes(g_sbuf, &g_sbn, tmp, tn);
    fflush(stdout);   /* make streaming visible immediately even when piped */
}
static void stream_flush(void){ if (g_sbn){ fwrite(g_sbuf, 1, (size_t)g_sbn, stdout); g_sbn = 0; } }

/* Emit the final OpenAI Chat Completions response for a finished generation.
 * Streaming: flushes any trailing partial UTF-8 as a last content chunk, then
 * sends the termination chunk (finish_reason + usage + timings) and "data: [DONE]".
 * Non-streaming: sends a single chat.completion JSON object.
 * When g_sock_out >= 0 the bytes go to the live socket; otherwise to stdout. */
static void emit_openai_result(const int *out, int np, int n_new, int stream){
    double total = now_s() - g_gen_t0;
    if (g_ttft < 0) g_ttft = total;   /* non-streaming: all tokens arrive at once */
    double gen_t = total - g_ttft;
    double tps = (gen_t > 1e-6 && n_new > 1) ? n_new / gen_t : (total > 0 ? n_new / total : 0.0);
    if (stream){
        if (g_sbn > 0){
            unsigned char chunk[16]; int cn = 0;
            for (int k=0;k<g_sbn;k++) chunk[cn++] = g_sbuf[k]; g_sbn = 0;
            if (cn > 0){
                char esc[256]; json_escape(chunk, cn, esc, sizeof esc);
                char jb[768];
                snprintf(jb, sizeof jb,
                  "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                  "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}",
                  g_oa_id, g_oa_created, g_model, esc);
                sse_chunk(jb);
            }
        }
        char jb[700];
        snprintf(jb, sizeof jb,
          "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
          "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
          "\"timings\":{\"ttft_s\":%.3f,\"tokens_per_sec\":%.3f,\"total_s\":%.3f}}",
          g_oa_id, g_oa_created, g_model, np, n_new, np+n_new, g_ttft, tps, total);
        sse_chunk(jb);
        char done[16]; int dl = snprintf(done, sizeof done, "data: [DONE]\n\n");
        if (g_sock_out >= 0 && g_sock_send) g_sock_send(g_sock_out, done, dl);
        else { fwrite(done, 1, (size_t)dl, stdout); fflush(stdout); }
    } else {
        char text[1<<16]; decode_range(out, np, np+n_new, text, sizeof text);
        char esc[1<<16]; json_escape((const unsigned char*)text, (int)strlen(text), esc, sizeof esc);
        char buf[1<<20];
        int bl = snprintf(buf, sizeof buf,
          "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
          "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
          "\"timings\":{\"ttft_s\":%.3f,\"tokens_per_sec\":%.3f,\"total_s\":%.3f}}\n",
          g_oa_id, g_oa_created, g_model, esc, np, n_new, np+n_new, g_ttft, tps, total);
        if (g_sock_out >= 0 && g_sock_send) g_sock_send(g_sock_out, buf, bl);
        else { fwrite(buf, 1, (size_t)bl, stdout); fflush(stdout); }
    }
}

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_active;
    int q_heads, kv_heads, head_dim;        /* k/v head dim == attention head dim */
    int q_head_dim;                         /* q per-head total = head_dim*2 when attn_output_gate */
    int k_head_dim, v_head_dim, o_in;       /* o_in = q_heads*head_dim (o_proj input) */
    int rope_dim, rotary_dim;               /* rotary_dim = actual rotated dims (head_dim*partial_rotary_factor) */
    int n_experts, topk, inter, shared_inter, vocab;
    int n_group, topk_group;
    float theta, eps, partial_rotary_factor;
    int norm_topk, has_qk_norm, has_bias, attn_output_gate;
    /* RMSNorm weight dialect for the tensors rmsnorm_row touches (input/post
     * layernorms, q/k norms, final norm).  1 = HF Qwen3.6 zero-centered
     * storage, apply (1 + w) -- the convention every converted snapshot uses
     * and the engine has always assumed.  0 = full-gamma storage (MLX-derived
     * containers: mlx-lm materialises the +1 into the weights at conversion),
     * unshifted back to zero-centered at LOAD so the forward pass stays one
     * convention.  The DeltaNet gated norm is full-gamma in BOTH dialects and
     * is untouched by this flag. */
    int zero_centered_norms;
    uint8_t *is_attn;   /* [n_layers] 1 if Gated Attention layer, 0 if DeltaNet */
    /* Gated DeltaNet (linear_attention) dims, read from qwen36_meta.json. */
    int dn_vheads, dn_kheads, dn_kdim, dn_vdim, dn_convk, dn_conv_dim;
    int expert_gs;      /* expert scale group size along input dim; 0 = per-row */
    /* Mixed expert layout (convert_qwen36.py --down-bits): gate/up stay int4
     * (ebits, expert_gs), down_proj is int8 with its own group size. One slab
     * per expert, [gate int4 packed | up int4 packed | down int8], 2*inter*hidden
     * bytes -- told apart from int4 (1.5x) and int8 (3x) by size, like today. */
    int expert_down_bits, expert_down_gs;
    /* Vision (#1757). The tower is the same in Qwen3.5, 3.6 and 3.8 -- only its
     * output width follows the text model -- so the qwen38 one is reused. 0 depth
     * = text only (a container converted without it, or a text-only checkpoint). */
    int vis_depth, vis_hidden, vis_heads, vis_inter, vis_patch, vis_merge;
    int vis_temporal, vis_in_ch, vis_out_hidden, vis_num_pos;
    /* LFM3-VL's tower (lfm3_vision.h): grouped-query heads, a projector of its own width,
     * the layers that attend (the others convolve), its norms' epsilon and rope base */
    int vis_lfm3, vis_kv_heads, vis_proj_hidden; float vis_eps, vis_theta; uint64_t vis_attn;
    int image_token;
    /* Interleaved M-RoPE: frequency j rotates by the height position when
     * j % 3 == 1 and j < 3*sec[1], by the width one when j % 3 == 2 and
     * j < 3*sec[2], else by the temporal one. Text has all three equal. */
    int mrope_section[3];
    /* Flint (RecursiveSI/flint, tools/make_flint_tiny.py): sigmoid routing (the top-k of
     * sigmoid(logits), renormalised), a sink logit per attention head, sliding-window
     * layers that see `window` rows (their own included), layers without RoPE, and dense
     * layers (one SwiGLU MLP of dense_inter, no router) in a model with experts. All zero
     * for the Qwen checkpoints. */
    int router_sigmoid, attn_sinks, window, dense_inter;
    uint8_t *win_layer, *nope_layer, *dense_layer;   /* [n_layers], NULL when none */
    /* Muse Spark (muse-spark GGUF, tools/make_muse_tiny.py): Flint's window and layers
     * without RoPE, plus an RMSNorm without a weight on the embedding, on every attention
     * head's output (times sigmoid(attn_gate(x)) then) and on the attention branch
     * (post_eps); residual gates (x = alpha * x + beta * branch) after attention and after
     * the feed-forward; the router's logits times logit_scale, the top-k chosen on
     * sigmoid + bias and weighted by the sigmoid; the experts at their own width `ehid`
     * between two projections (ffn_latent_down / up), normalised in front, and every
     * expert's output scaled then normalised (post_eps), as is the whole branch; the
     * logits times logit_scale and capped at softcap * tanh(x / softcap). ehid is the
     * experts' width for every model: hidden but on Muse. */
    int muse, ehid;
    float post_eps, logit_scale, softcap;
    /* LFM3 (LiquidAI/LFM3-VL, the lfm3 GGUF): a dense model whose layers are short gated
     * convolutions (is_attn 0: in_proj to B, C, x; C * conv(B * x) over the last dn_convk
     * rows, channel by channel; out_proj) or attention with q/k norms and one sigmoid gate
     * per head (attn_gate, D -> H, on the attention's input), the sliding layers (win_layer)
     * at theta_swa with every frequency, the full ones at theta with only the first
     * rot_full of head_dim/2 (the rest unrotated); every branch normalised before its
     * residual (post_op, post_ffn: sandwich norms). The conv's window is DN_conv
     * (dn_conv_dim = hidden channels, dn_convk taps), the layers carry no DN_rec. */
    int lfm3, rot_full;
    float theta_swa;
} Cfg;
/* a recurrent layer's state cells: DeltaNet's [vh, kdim, vdim] recurrence; an LFM3 conv layer has
 * none and keeps one cell, so DN_rec[i] marks every layer with a state (its ring in DN_conv) */
static inline size_t q36_rec_cells(const Cfg *c) { size_t n = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim; return n ? n : 1; }
/* the experts' width: ehid, or hidden for a Cfg built without it (the tests' hand-made ones) */
static inline int q36_eh(const Cfg *c) { return c->ehid > 0 ? c->ehid : c->hidden; }

/* ---- Dense int8: a dense matrix that is quantized to int8 during load
 * (load_tq, below matmul_d) instead of loaded as f32 and quantized in a
 * separate pass afterward -- so the f32 staging buffer for THIS matrix alone
 * is what's briefly resident, not every dense matrix in the model at once.
 * `w` is the f32 copy: kept (and `q`/`sc` left NULL) when COLI_DENSE_I8=0,
 * the reference/parity path; freed once `q`/`sc` are populated otherwise
 * (COLI_KEEP_F32=1 keeps it alongside them, for debugging). matmul_d
 * dispatches on q!=NULL directly -- no pointer-keyed scan. */
/* q/sc: int8 rows with one scale per row (the classic copy, what the VRAM
 * tier uploads). q4/sg: the same matrix as int4 planar blocks of 64 with one
 * scale per group (COLI_DENSE_BITS=4), the layout the K1b grouped kernel
 * reads; ng = I/64 groups per row.
 * gq/gq_type/gs: the matrix as the GGUF stores it (O rows of ggml blocks, times
 * its ".scale" gs), used as is by gq_matmul; set only in GGUF mode, and then
 * w/q/q4/h stay NULL.
 * vk/vk_off: the Vulkan device copy (COLI_VULKAN=1) of whichever of q4, q or w
 * matmul_d reads, uploaded at the first matmul_d and kept; vk_off = the upload
 * failed once, this matrix stays on the CPU. Both stay zero without VK=1. */
/* h: the matrix as f16 (COLI_DENSE_BITS=16), the only copy then.
 * wf16: a GGUF's F16 (1) or BF16 (30) matrix: w holds it in f32 for the CPU, and the GPUs
 * get the file's 16-bit rows back from w (q36_wf16_rows, exact) as block format 100 + wf16. */
/* vk_name, vk_tag, vk_quant: what load_tq read it with, to read it back from disk
 * (q36_dho_reload); vk_fmt, vk_gone: with the dense weights on the device only
 * (COLI_VK_DENSE_HOST), the device copy's format and 1 while no host copy is kept. */
typedef struct { const float *w; int8_t *q; float *sc; int I, O; uint8_t *q4; float *sg; int ng;
                 void *vk; int vk_off; uint16_t *h;
                 char *vk_name; const char *vk_tag; int vk_quant, vk_fmt, vk_gone, vk_imported;
                 uint8_t *gq; int gq_type; float gs; int wf16;
                 int q8r16;
#ifdef COLI_METAL
                 size_t gq_metal_len; ColiMetalTensor *iq2_metal;
#endif
                 } QW;   /* q8r16: q's rows interleaved by 16 (idot.h i8r16_*, q36_trunk_q8_interleave) */
static void qw_free(QW *w) {
#ifdef COLI_VULKAN
    if (w->vk) coli_vk_tensor_free((ColiVkTensor *)w->vk);
    w->vk = NULL; w->vk_off = 0; w->vk_imported = 0;
    free(w->vk_name); w->vk_name = NULL; w->vk_gone = 0;
#endif
    free((void*)w->w); q36_wfree(w->q); free(w->sc); free(w->q4); free(w->sg); q36_wfree(w->h);
#ifdef COLI_METAL
    if (w->iq2_metal) coli_metal_tensor_free(w->iq2_metal);
    q36_iq2_gq_free(w->gq,w->gq_metal_len);
    w->iq2_metal=NULL; w->gq_metal_len=0;
#else
    free(w->gq);
#endif
    w->w = NULL; w->q = NULL; w->sc = NULL; w->q4 = NULL; w->sg = NULL; w->ng = 0; w->h = NULL; w->gq = NULL;
}

/* ---------- per-layer dense weights ---------- */
typedef struct {
    float *in_ln, *post_ln, *qn, *kn, *gate_bias;
    QW q, k, v, o, gate;
    QW sh_g, sh_u, sh_d; float *sh_gate;   /* shared expert (dense, int8-during-load) + shared_expert_gate */
    int sh_I;                              /* its width: shared_inter, or dense_inter on a Flint dense layer */
    float *sinks;                          /* Flint: a sink logit per attention head (self_attn.softmax_offset) */
    /* Muse Spark: the attention's output gate (attn_gate), the residual gates' alpha and
     * beta after attention (ra_*) and after the feed-forward (rf_*), the projections to
     * and from the experts' width, the norm in front of the experts (pre_en, applied as
     * rmsnorm_row does), and the scales of the two "scale, then normalise" norms: every
     * expert's output (post_en) and the branch (post_fn). */
    QW ag, lat_d, lat_u;
    float *ra_a, *ra_b, *rf_a, *rf_b, *pre_en, *post_en, *post_fn;
    /* LFM3: the short conv's projections and taps [hidden, convk], and the norms after
     * each branch (post_op after the conv or attention, post_ffn after the MLP) */
    QW sc_in, sc_out; float *sc_conv, *post_op, *post_ffn;
    /* Gated DeltaNet (linear_attention) dense weights (f16->f32 via st_read_f32). */
    QW dn_qkv, dn_z; float *dn_b, *dn_a;   /* in_proj_qkv/z (int8-during-load), b/a (not dense-matmul'd) */
    float *dn_conv;                        /* conv1d.weight [conv_dim, convk] (groups=conv_dim) */
    float *dn_dtbias, *dn_alog;            /* dt_bias[vh], A_log[vh] */
    float *dn_norm;                        /* RMSNormGated weight [vdim] */
    QW dn_out;                             /* out_proj [hidden, value_dim] */
    /* VRAM copies the tier placed (qt_dense handle + 1, 0 = stays on the CPU):
     * the DeltaNet out_proj, the attention q/k/v/o and the shared expert's
     * three matrices. Offered per layer as "dnout", "attnproj", "shexp";
     * see trunk_offer_dense / trunk_place_dense. */
    int qth_dnout, qth_q, qth_k, qth_v, qth_o, qth_shg, qth_shu, qth_shd;
    int qth_ag, qth_ld, qth_lu;   /* Muse Spark's attention gate (with "attnproj") and latent projections ("shexp") */
    int qth_scin, qth_scout;      /* LFM3's conv projections (with "dnout") */
} Layer;

/* ---------- LRU expert cache (int8 weights + per-row float scales) ---------- */
/* pw: the expert as expert_ffn.h wants it (planar int4, gate|up|down), the
 * only weight copy a slot holds when the shared kernel is active; g/u/d and
 * g4/u4/d4 are then NULL. */
typedef struct { int eid; int pinned; int is_int4; int8_t *g, *u, *d; uint8_t *g4, *u4, *d4; uint8_t *pw; float *gs, *us, *ds; uint64_t used;
                 unsigned busy; /* callers computing from this slot (expert_hold): never evicted */
                 uint8_t *gqe;  /* GGUF mode: the expert, [gate | up | down] in their held types (GqExp hg/hu/hd) */
                 size_t gqe_metal_len;
                 const uint8_t *zcg, *zcu, *zcd;   /* GGUF zero-copy (Q36_GQ_ZC, ledger C3): the expert's three matrices read straight from the file's mapped bytes; NULL: the copied gqe buffer */
                 int8_t *t8; float *t8s; int t8_eid;   /* GGUF mode, the Vulkan tier: gqe as int8 with one scale per 32 weights (gq_slot_i8),
                                                          or as the file's rows when gqe holds them interleaved (vk_slot_src), for expert t8_eid - 1 */
                 int8_t *gi8, *ui8, *di8; float *rgi8, *rui8, *rdi8; int i8_eid;   /* C10b (Q36_EXP_I8): the slot as the matmul_q_idot contract, per-row int8 + scale, for expert i8_eid - 1 */ } Slot;
/* GGUF mode: where layer L's experts live. The three fused tensors hold
 * n_experts contiguous matrices each; expert e of gate is eb_g bytes at
 * e*eb_g. The types can differ per matrix and per layer (a Q4_K_M file keeps
 * down in Q5_K or Q6_K), so each keeps its own. hg/hu/hd and hb_*: the types
 * and bytes a slot holds them in (q36_gq_held: the file's, or its rows
 * interleaved by 16 for the CPU). */
typedef struct { const gguf_tensor *g, *u, *d; int tg, tu, td; int64_t eb_g, eb_u, eb_d;
                 int hg, hu, hd; int64_t hb_g, hb_u, hb_d;
                 const gguf_tensor *packed; int64_t stride;
                 float *sg, *su, *sd; } GqExp;   /* per-expert ".scale" factors, NULL when the file has none */   /* packed: tools/gguf_import.py --mode copy */
typedef struct {
    Slot *slots;
    int *slot_by_expert;                  /* expert id -> resident slot, -1 if absent */
    int n, cap;
} LCache;

/* CACHE_ROUTE telemetry (docs/CACHE_ROUTE.md): the lever changes which experts
 * run, so it carries its own meters. Only touched when the lever is on. */
typedef struct {
    uint64_t slots, swaps, swaps_vram;    /* chosen slots; not in the true top-K; of those, VRAM-resident */
    uint64_t agree_hit, agree_tot;        /* |chosen ∩ true top-K| summed, K summed */
    double kl_sum; uint64_t kl_n;         /* mean KL(true top-K mass || chosen mass) */
} RouteStats;

/* One conversation's state for a multiplexed serve (KV_SLOTS>1, serve_mux below):
 * what a forward reads and writes that belongs to one token sequence. The Model holds
 * the conversation being prefilled; the others wait here, and q36_seq_swap trades the
 * two sets. A multiplexed decode step parks them all and reads each row's from its
 * Q36Row. mpos and rope_delta are an image turn's rope positions: the decode rows of
 * that turn sit past them. */
typedef struct {
    void **K, **V;   /* q36_kv_es() bytes an element */
    float **DN_rec, **DN_conv;
    int kv_len;
    kv_prefix kvp;
    int *mpos, mpos_len, rope_delta;
    int *ring_pos;
} Q36Seq;
typedef struct { Q36Seq *seq; int pos; } Q36Row;
/* serve_mux's conversations (defined with it, below), for the chains that keep each
 * conversation's state on the device (qwen36_chain.h, q36c_conv_*) */
static int g_q36_mux_slots;
static Q36Seq *g_q36_mux_seq;
static int g_q36_mux_cur;

typedef struct {
    Cfg c;
    shards S;
    int quant_bits;
    float *embed, *final_norm;
    uint16_t *embed_h;      /* COLI_DENSE_BITS=16: the table in f16, embed is NULL */
    uint8_t *embed_gq; int embed_type; int64_t embed_rb;   /* GGUF: embedding rows kept in their ggml type */
    float embed_gs;                                         /* its ".scale" factor, 1 when absent */
    GqExp *gqx; int64_t gqe_max;                            /* GGUF: per-layer expert tensors, largest expert */
    QwenEmbedding embed_native; /* the rows read in place from the checkpoint; embed is then NULL */
    QW lm_head;
    QdfFile dense_file;        /* canonical.qc while the model loads (closed after) */
    Layer *L;
    LCache *cache;          /* [n_layers] */
    int *active_of;         /* [n_layers] original->active idx (Phase 2: identity for all layers) */
    float **DN_rec;         /* [n_layers] recurrent state S[h]=[kdim,vdim] for DeltaNet layers (NULL for attn) */
    float **DN_conv;        /* [n_layers] conv ring [conv_dim, convk-1] for DeltaNet layers (NULL for attn) */
    /* DeltaNet layers on the GPU (Q36_DN_GPU=1, qt_dn_gpu_*): the host arrays
     * above stay canonical; per layer, dn_dev_fresh says the device holds the
     * newest state (nothing to upload before a GPU step), dn_host_stale says
     * the device advanced past the host copy (download before any CPU use:
     * a CPU step, a snapshot, a reset that must not be undone). */
    uint8_t *dn_dev_fresh, *dn_host_stale; int dn_dev;
    uint64_t clock, hits, miss;
    RouteStats route;          /* CACHE_ROUTE / ROUTE_AGREE meters */
    /* Telemetria per la dashboard (Brain/Profile): tempo di lettura esperti
     * accumulato dall'avvio, e bitmap degli esperti toccati nel turno. */
    double t_disk;
    uint8_t **ehit;
    void **K, **V; int kv_len, max_t, kv_cap;   /* K, V: q36_kv_es() bytes an element (float16 or float) */
    int kv_ring, *ring_pos;   /* a sliding-window layer's KV ring (q36_kv_rows): its rows, the position each holds */
    /* What the current attention and DeltaNet state was built from, so a
     * turn that resends the transcript prefills only the new tail. The ids
     * are recorded where they are fed, never derived from a counter: see
     * kv_prefix.h for why that distinction is the whole safety argument. */
    kv_prefix kvp;
    float *attn_sc;            /* [attn_sc_thr * kv_cap] score rows, one per thread */
    int attn_sc_thr;
    double dense_load_s;
    uint32_t *freq;
    int freq_token_count, hot_pinned, hot_n, warmup_tokens, token_count;
    int hybrid_hot_n;           /* Q36_HYBRID_GB: top routed GGUF experts copied into RAM per layer */
    float *momentum_logits;
    float pilot_smooth, pilot_conf_limit;
    uint8_t *is_pinned;
    uint8_t *is_queued;
    uint8_t *seen;             /* prefill-collected experts (COLIBRI_RESIDENT) */
    int resident_mode;         /* 0 off; 1 pin this-prompt experts (CPU no-evict -> GPU resident) */
    int resident_collecting;   /* prefill in progress, collecting routed experts */
    int vk_hist;               /* the Vulkan tier is on: routes counted into route_trace.h's history */
    int first_step;            /* the first step() call is the prefill */
    /* Vision, for the turn that carries an image. vis_map maps an ABSOLUTE
     * position to a row of vis_rows or -1; mpos holds the (t, h, w) rope
     * positions of the prompt, and past it every axis is pos + rope_delta
     * (HF's mrope_position_deltas). All of it is dropped after the turn. */
    Q38Vision vis; int vis_ready;
    Lfm3Vision lvis;
    float *vis_rows; int vis_rows_n;
    int *vis_map, vis_map_len;
    int *mpos, mpos_len, rope_delta;
#ifdef COLI_VULKAN
    void *vkchain;             /* the dense chain's device state (qwen36_chain.h), NULL until it runs */
    void *vkchain2;            /* its layers on COLI_VK_DEV2's device, after the primary's (qwen36_chain.h) */
#endif
#ifdef COLI_CUDA
    void *cchain;              /* the CUDA dense chain's device state (qwen36_cuda_chain.h), NULL until it runs */
#endif
    /* A speculative verify (prompt lookup, q36_spec_step) copies the DeltaNet state
     * after each of its first snap_rows rows, row r into slot r (0 = no copy), so a
     * draft rejected after row r+1 rolls back by swapping slot r in. snap_slots: the
     * slots allocated, the first time a verify that deep runs. */
    int snap_rows, snap_slots;
    float **snap_rec[Q36_SPEC_SNAPS], **snap_conv[Q36_SPEC_SNAPS];
    /* A multiplexed decode step (q36_step_rows): row s is the token at
     * mux_rows[s].pos of mux_rows[s].seq, so the attention and DeltaNet read and
     * write that conversation's state; NULL in every other forward. */
    const Q36Row *mux_rows;
} Model;

/* ---- a sliding-window layer's KV ring (Flint, Muse Spark) ---------------------------
 * A sliding-window layer reads its last `window` positions only, so its K and V keep a
 * ring of kv_ring rows (window + Q36_RING_SPARE): position t in row t % kv_ring, where a
 * full layer keeps max_t rows, t in row t. Flint's 35 sliding layers of 49 keep 769 rows
 * each instead of the context's 32768 or more. The spare rows: what a step may write and
 * then undo (a verify's rejected drafts, a pinned prefix's option) without overwriting a
 * row the window still sees, and a chain step's rows, which the device writes before its
 * attention reads them (a chain step writes at most spare + 1 rows). ring_pos[r]: the
 * position row r holds (-1: none), the same for every sliding layer, since each step
 * writes the same positions in all of them; a rewind (a pin, a reused prefix) checks it
 * before it trusts the rows. kv_ring 0: every layer linear (Q36_KV_RING=0, a context the
 * ring would not shorten, a model without sliding layers). */
#define Q36_RING_SPARE 256
static int q36_ring_spare(void) {
    /* Q36_KV_RING_SPARE: the tests' small ring, never under what a verify can undo: k drafts
     * of which j stand leave rows to k past the next step's first, and the window that step
     * reads must survive them (spare >= k - j - 1, SPEC_MAX_DRAFTS - 1 at worst) */
    static int s = -1;
    if (s < 0) { const char *e = getenv("Q36_KV_RING_SPARE"); s = e && *e ? atoi(e) : Q36_RING_SPARE; }
    if (s < SPEC_MAX_DRAFTS + 1) s = SPEC_MAX_DRAFTS + 1;
    return s;
}
static int q36_ring_for(const Cfg *c, int max_t) {
    const char *e = getenv("Q36_KV_RING");
    if (!c->win_layer || c->window < 1 || (e && *e == '0')) return 0;
    int R = c->window + q36_ring_spare();
    return R < max_t ? R : 0;
}
static inline int q36_kv_rows(const Model *m, int layer) {
    return m->kv_ring && m->c.win_layer && m->c.win_layer[layer] ? m->kv_ring : m->max_t;
}
/* where position t of KV head h starts in layer `layer`'s K or V, in elements (q36_kv_es) */
static inline int64_t q36_kv_at(const Model *m, int layer, int h, int t) {
    int R = q36_kv_rows(m, layer);
    return ((int64_t)h * R + t % R) * m->c.k_head_dim;
}
/* the ring still holds positions [t0, t1) */
static int q36_ring_holds(const int *ring_pos, int R, int t0, int t1) {
    if (!ring_pos || !R) return 1;
    for (int t = t0 < 0 ? 0 : t0; t < t1; t++) if (ring_pos[t % R] != t) return 0;
    return 1;
}

static pthread_mutex_t g_pilot_mx = PTHREAD_MUTEX_INITIALIZER;
static struct { int l, e; } pilot_q[4096];
static volatile unsigned pilot_r = 0, pilot_w = 0;
static Model *pilot_m = NULL;
static int g_pilot = 0;
static int g_wide  = 1;
/* CACHE_ROUTE family, same names and defaults as the GLM engine (docs/CACHE_ROUTE.md). */
static int   g_cache_route = 0;
static int   g_route_j     = 2;
static int   g_route_m     = 12;
static float g_route_p     = 0.f;
static float g_route_alpha = 1.f;
static int   g_route_agree = 0;

static void pilot_prefetch(Model *m, int lnext, const float *x, int S);
static void *pilot_worker(void *arg);
static void ensure_pilot_worker_started(Model *m);
static void slot_ensure_allocated(Model *m, int layer, Slot *s);
/* The cap main() must hand to qt_init.
 *
 * model_init_range resolves the cap<=0 "auto" sentinel into its own local copy
 * and writes the result to every layer's cache; main()'s variable keeps the
 * sentinel. qt_init keeps pointers into the slots only for cap >= n_experts and
 * copies every expert it takes otherwise, so passing the unresolved 0 would
 * put a model the RAM holds whole into copy mode. (It used to switch the tier
 * off outright, when cap != n_experts was refused: found by review on #1747,
 * not by a run, since the guard sits behind COLI_CUDA and the CPU build links
 * the inline stub.)
 *
 * Pure on purpose, same convention as qwen36_cap_for_ram below: no Model
 * pointer, no globals, no I/O, so test_qwen36_cap_precedence.c can pin it
 * without a container. */
static int qwen36_resolved_cap(int cap, const LCache *cache, int n_layers) {
    if (cap > 0 || !cache || n_layers < 1) return cap;
    return cache[0].cap;
}

static int qwen36_hybrid_hot_count(double budget_gb, int64_t expert_bytes,
                                    int active_layers, int cap, int n_experts);
static int qwen36_cap_for_ram(double resident_gb, double avail_gb, double ram_gb_override,
                               int hidden, int inter, int n_experts, int n_active_layers,
                               int is_int4, double *slot_gb_out, double *budget_gb_out);

#ifdef COLI_CACHE_INDEX_TEST
static uint64_t g_slot_index_probes;
#endif

/* Runtime callers hold g_pilot_mx.  Validate both sides so stale bookkeeping
 * can only become a cache miss, never a wrong-expert hit. */
static Slot *slot_indexed(Model *m, int layer, int eid) {
    if (layer < 0 || layer >= m->c.n_layers || eid < 0 ||
        eid >= m->c.n_experts) return NULL;
    LCache *lc = &m->cache[layer];
    if (!lc->slot_by_expert) return NULL;
#ifdef COLI_CACHE_INDEX_TEST
    g_slot_index_probes++;
#endif
    int i = lc->slot_by_expert[eid];
    if (i < 0 || i >= lc->n || lc->slots[i].eid != eid) return NULL;
    return &lc->slots[i];
}

static void cache_unindex(Model *m, int layer, Slot *s) {
    LCache *lc = &m->cache[layer];
    int eid = s->eid, i = (int)(s - lc->slots);
    if (lc->slot_by_expert && eid >= 0 && eid < m->c.n_experts &&
        lc->slot_by_expert[eid] == i)
        lc->slot_by_expert[eid] = -1;
}

static void cache_hide(Model *m, int layer, Slot *s) {
    cache_unindex(m, layer, s);
    s->eid = -1;
}

static void cache_publish(Model *m, int layer, Slot *s, int eid) {
    LCache *lc = &m->cache[layer];
    cache_unindex(m, layer, s);
    s->eid = eid;
    if (lc->slot_by_expert && eid >= 0 && eid < m->c.n_experts)
        lc->slot_by_expert[eid] = (int)(s - lc->slots);
}

/* A slot someone is computing from, as colibri.c's ESlot.in_flight: taken
 * under g_pilot_mx at lookup (expert_hold), dropped without it when the
 * compute is done. A release without its hold would wrap the count and
 * leave the slot unevictable for good, so it stops here instead. */
static void slot_hold(Slot *s)    { __atomic_add_fetch(&s->busy, 1, __ATOMIC_ACQ_REL); }
static void slot_release(Slot *s) {
    if (__atomic_fetch_sub(&s->busy, 1, __ATOMIC_ACQ_REL) == 0) {
        fprintf(stderr, "qwen36: expert slot released more often than held\n"); abort();
    }
}
static int  slot_busy(const Slot *s) { return __atomic_load_n(&s->busy, __ATOMIC_ACQUIRE) != 0; }

/* The slot a full layer cache gives up, caller holds g_pilot_mx: the least
 * recently used one that is neither being loaded (eid < 0) nor computed from
 * (busy), unpinned unless allow_pinned. -1 when there is none. The demand
 * path and the PILOT worker both pick here, so neither can evict an expert a
 * moe run is still reading. One whose expert the Vulkan tier holds goes first
 * (vkt_ram_first: RAM and VRAM do not keep the same experts when RAM is short). */
static int slot_victim(const LCache *lc, int layer, int allow_pinned) {
    int lru = -1, dev = -1;
    for (int i = 0; i < lc->n; i++) {
        const Slot *s = &lc->slots[i];
        if (s->eid < 0 || slot_busy(s) || (s->pinned && !allow_pinned)) continue;
        if (vkt_ram_first(layer, s->eid)) { if (dev < 0 || s->used < lc->slots[dev].used) dev = i; continue; }
        if (lru < 0 || s->used < lc->slots[lru].used) lru = i;
    }
    return dev >= 0 ? dev : lru;
}

static void ensure_pilot_worker_started(Model *m) {
    if (!pilot_m) {
        pilot_m = m;
        pthread_t t;
        if (pthread_create(&t, NULL, pilot_worker, NULL) != 0) {
            fprintf(stderr, "Error: Failed to create pilot prefetch worker thread\n");
            exit(1);
        }
        pthread_detach(t);
    }
}

/* ---------- utility ---------- */
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }
#if defined(__APPLE__)
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0*1024.0); }
#else
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0); }
#endif
/* same wrapper convention as colibri.c/olmoe.c/inkling.c/kimi_k3.c/deepseek_v4.c */
static double mem_available_gb(void) { return compat_mem_available_gb(); }

/* ---- M-PROF (R2): per-phase wall-clock accumulators, COLI_TIMERS=1 ---- */
static int g_timers = -1;
static double g_tm_dec[6], g_tm_pre[6];   /* 0=deltanet 1=attention 2=moe_total 3=shared 4=router 5=lm_head */
static long g_tm_dec_tokens = 0, g_tm_pre_tokens = 0;
static double tm_now(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e3 + ts.tv_nsec/1e6; }
static int tm_on(void){ if(g_timers<0){ const char *e=getenv("COLI_TIMERS"); g_timers = (e && *e=='1'); } return g_timers; }
double g_qt_iss=0, g_qt_cpu=0, g_qt_tak=0;   /* QTIER-Phasen (Decode) */
double g_dn_sub[4];                           /* DN: proj, conv+split, l2n+rec, norm+out */
static double g_dn_pre_sub[4];                 /* prefill DN: proj, conv, state+norm, out_proj */
double g_tm_step=0;                           /* step() total (decode) */
static double g_xf_load=0, g_xf_run=0;        /* expert_ffn path: expert fetch (misses) vs compute, decode */
static double g_tm_win_moe=0; static int g_tm_win_n=0;
/* C30b: request-scoped OpenMP accounting.  It is deliberately opt-in: these
 * clocks describe the loop envelope (including work assignment), not CPU time
 * or a claim that the residual is a barrier.  The residual is named
 * "unassigned capacity": it may be barriers, scheduling, page/cache stalls,
 * time outside the instrumented loop, or measurement boundaries. */
#define Q36_EXEC_REGIONS 19
#define Q36_EXEC_THREADS 64
/* C30d: whole-phase envelopes (pre/verify/dec_moe_whole) are parents of the
 * inner regions (pre_moe, verify_moe, dec_moe_gu, dec_moe_down); the hold
 * regions are subsets of their envelope.  Only the envelopes may be summed
 * into the top-level wall ledger, never parent + child.  Prefill and
 * speculative verification are separated by the engine's own prefill signal,
 * not by S.
 *
 * Attention has one region per phase.  The C15 SGEMM prefill path runs inside
 * Accelerate's own (opaque) thread pool, so it is booked as the serial
 * pre_attn_sgemm region: engine-side wall, team=1, no worker bodies.  That
 * records the cost without claiming a worker topology the engine does not own.
 *
 * DeltaNet recurrence is one ledger call per DeltaNet layer per row that takes
 * the per-row path (ordinary decode and speculative verification rows; a
 * prompt block uses the batched path).  The model has 30 linear-attention
 * (DeltaNet) layers and 10 full-attention layers, so dec_dn_rec_calls is
 * 30 x decode rows and verify_dn_rec_calls is 30 x verify rows.  The factor 30
 * is the layer count, not a per-layer multiplicity. */
enum { XPRE_ATTN, XDEC_ATTN, XVERIFY_ATTN, XPRE_ATTN_SGEMM,
       XPRE_DN_CONV, XPRE_DN_REC, XDEC_DN_REC, XVERIFY_DN_REC,
       XPRE_MOE, XDEC_MOE_GU, XDEC_MOE_DOWN, XDEC_MOE_MATMUL,
       XVERIFY_MOE, XVERIFY_MOE_WHOLE, XVERIFY_MOE_HOLD,
       XPRE_MOE_WHOLE, XPRE_MOE_HOLD, XDEC_MOE_WHOLE, XDEC_MOE_HOLD };
typedef struct {
    double wall_ms, capacity_ms, body_ms, body[Q36_EXEC_THREADS];
    int calls, team_min, team_max, used[Q36_EXEC_THREADS];
} Q36ExecRegion;
typedef struct { int on; Q36ExecRegion r[Q36_EXEC_REGIONS]; } Q36ExecProfile;
static Q36ExecProfile g_exec;
/* Defined with the prompt timers; the attention and DeltaNet ledgers use the
 * same exact prefill signal as the MoE envelope selector. */
static int q36_prefill_active(void);
static int q36_exec_on(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("Q36_EXEC_PROFILE"); cached = e && *e == '1';
        if (cached) fprintf(stderr, "[exec-profile] C30b accounting armed (single-slot requests only)\n");
    }
    return cached;
}
static void q36_exec_reset(void) { if (q36_exec_on()) memset(&g_exec, 0, sizeof(g_exec)), g_exec.on = 1; }
static double q36_exec_begin(void) { return g_exec.on ? tm_now() : 0.0; }
static void q36_exec_worker(int region, int tid, double started) {
    if (!g_exec.on || tid < 0 || tid >= Q36_EXEC_THREADS) return;
    g_exec.r[region].body[tid] += tm_now() - started; g_exec.r[region].used[tid] = 1;
}
static void q36_exec_add(int region, double wall, int team) {
    if (!g_exec.on || wall < 0) return;
    Q36ExecRegion *r = &g_exec.r[region];
    r->wall_ms += wall; r->capacity_ms += wall * team; r->calls++;
    if (!r->team_min || team < r->team_min) r->team_min = team;
    if (team > r->team_max) r->team_max = team;
}
static void q36_exec_end(int region, double started, int team) {
    if (!g_exec.on) return;
    q36_exec_add(region, tm_now() - started, team);
}
/* The routed-expert kernels are shared with the dense trunk (gq_matmul is used
 * for dense GGUF rows too).  The MoE caller names its ledger region; every
 * other caller leaves the hook unset so dense work is never booked as MoE. */
static int g_moe_hook_region = -1;
static int q36_exec_moe_active(void) { return g_exec.on && g_moe_hook_region >= 0; }
static int q36_exec_moe_enter(int region) { int prev = g_moe_hook_region; g_moe_hook_region = region; return prev; }
static double q36_exec_moe_begin(void) { return q36_exec_begin(); }
static void q36_exec_moe_worker(int tid, double started) { q36_exec_worker(g_moe_hook_region, tid, started); }
static void q36_exec_moe_end(double started, int team) { q36_exec_end(g_moe_hook_region, started, team); }
static void q36_exec_emit(void) {
    static const char *name[Q36_EXEC_REGIONS] = {
        "pre_attn", "dec_attn", "verify_attn", "pre_attn_sgemm",
        "pre_dn_conv", "pre_dn_rec", "dec_dn_rec", "verify_dn_rec",
        "pre_moe", "dec_moe_gu", "dec_moe_down", "dec_moe_matmul",
        "verify_moe", "verify_moe_whole", "verify_moe_hold",
        "pre_moe_whole", "pre_moe_hold", "dec_moe_whole", "dec_moe_hold"
    };
    if (!g_exec.on) return;
    printf(" exec_profile=1");
    for (int i = 0; i < Q36_EXEC_REGIONS; i++) {
        Q36ExecRegion *r = &g_exec.r[i];
        if (!r->calls) continue;
        double mn = 0, mx = 0, sum = 0; int n = 0;
        for (int t = 0; t < Q36_EXEC_THREADS; t++) if (r->used[t]) {
            double v = r->body[t]; if (!n || v < mn) mn = v; if (v > mx) mx = v; sum += v; n++;
        }
        r->body_ms = sum;
        printf(" exec_%s_calls=%d exec_%s_wall_s=%.6f exec_%s_capacity_s=%.6f"
               " exec_%s_body_s=%.6f exec_%s_worker_min_s=%.6f exec_%s_worker_max_s=%.6f"
               " exec_%s_workers=%d exec_%s_team_min=%d exec_%s_team_max=%d",
               name[i], r->calls, name[i], r->wall_ms/1e3, name[i], r->capacity_ms/1e3,
               name[i], sum/1e3, name[i], mn/1e3, name[i], mx/1e3,
               name[i], n, name[i], r->team_min, name[i], r->team_max);
    }
}
static void tm_add(int S, int idx, double ms){
    if(S==1){
        g_tm_dec[idx]+=ms;
        if(idx==2) g_tm_win_moe+=ms;
        if(idx==5 && ++g_tm_win_n==32){
            if(tm_on()) fprintf(stderr,"[timers] window: moe %.0f ms/token (last 32)\n", g_tm_win_moe/32.0);
            g_tm_win_moe=0; g_tm_win_n=0;
        }
    } else g_tm_pre[idx]+=ms;
}
static void tm_report(void){
    if(!tm_on()) return;
    static const char *nm[6]={"deltanet","attention","moe_total","(shared)","(router)","lm_head"};
    fprintf(stderr,"[timers] decode: %ld tokens  (shared/router are subsets of moe_total)\n", g_tm_dec_tokens);
    double sum=0;
    for(int i=0;i<6;i++){
        fprintf(stderr,"[timers]   %-10s %9.1f ms  %8.2f ms/token\n",
                nm[i], g_tm_dec[i], g_tm_dec_tokens? g_tm_dec[i]/g_tm_dec_tokens:0.0);
        if(i!=3&&i!=4) sum+=g_tm_dec[i];
    }
    fprintf(stderr,"[timers]   %-10s %9.1f ms  %8.2f ms/token\n","TOTAL",sum,g_tm_dec_tokens?sum/g_tm_dec_tokens:0.0);
    if(g_tm_step>0)
        fprintf(stderr,"[timers]   step() total: %.1f ms/token (outside the phases: %.1f)\n",
            g_tm_step/g_tm_dec_tokens,
            (g_tm_step-(g_tm_dec[0]+g_tm_dec[1]+g_tm_dec[2]+g_tm_dec[5]))/g_tm_dec_tokens);
    if(g_dn_sub[0]+g_dn_sub[1]+g_dn_sub[2]+g_dn_sub[3]>0)
        fprintf(stderr,"[timers]   dn-sub: proj %.1f | conv %.1f | l2n+rec %.1f | norm+out %.1f ms/token\n",
            g_dn_sub[0]/g_tm_dec_tokens,g_dn_sub[1]/g_tm_dec_tokens,g_dn_sub[2]/g_tm_dec_tokens,g_dn_sub[3]/g_tm_dec_tokens);
    if(g_dn_pre_sub[0]+g_dn_pre_sub[1]+g_dn_pre_sub[2]+g_dn_pre_sub[3]>0)
        fprintf(stderr,"[timers] prefill dn-sub: proj %.1f | conv %.1f | state+norm %.1f | out_proj %.1f ms\n",
            g_dn_pre_sub[0],g_dn_pre_sub[1],g_dn_pre_sub[2],g_dn_pre_sub[3]);
    if(g_xf_load+g_xf_run>0)
        fprintf(stderr,"[timers]   expert kernel: fetch %.2f | compute %.2f ms/token\n",
                g_xf_load/g_tm_dec_tokens, g_xf_run/g_tm_dec_tokens);
    if(g_qt_iss+g_qt_cpu+g_qt_tak>0)
        fprintf(stderr,"[timers]   qtier: issue %.2f | cpu-miss %.2f | take %.2f ms/token\n",
                g_qt_iss/g_tm_dec_tokens, g_qt_cpu/g_tm_dec_tokens, g_qt_tak/g_tm_dec_tokens);
    fprintf(stderr,"[timers] prefill: %ld tokens  dn=%.0f attn=%.0f moe=%.0f(sh=%.0f rt=%.0f) head=%.0f ms\n",
            g_tm_pre_tokens,g_tm_pre[0],g_tm_pre[1],g_tm_pre[2],g_tm_pre[3],g_tm_pre[4],g_tm_pre[5]);
}
static float *falloc(int64_t n) { float *p = malloc(n*sizeof(float)); if(!p){fprintf(stderr,"OOM %ld\n",(long)n);exit(1);} return p; }

#include "matmul_f32.h"   /* y[S,O] = x[S,I] @ W^T, W [O,I] f32 row-major */
#include "kv16.h"

/* ---- the KV cache's numbers (kv16.h) ------------------------------------------------
 * K and V are kept as float16: half the RAM of float32, each value clamped to +-65504 and
 * rounded to the nearest float16 (kv16.h says why float16 and not bf16). A step's rows
 * are rounded in its scratch before anything reads them (attention), so every read sees
 * the same numbers: a key from the cache or from the scratch, the CPU's or a chain's,
 * which rounds its rows alike before it writes them. Q36_KV=f32 keeps float32 (an A/B,
 * the float32 references of the tiny oracles). The arrays are void *: their elements are
 * q36_kv_es() bytes, and these helpers read and write them as floats. */
static int g_q36_kv16 = -1;
static inline int q36_kv16(void) {
    if (g_q36_kv16 < 0) { const char *e = getenv("Q36_KV"); g_q36_kv16 = !(e && !strcmp(e, "f32")); }
    return g_q36_kv16;
}
static inline size_t q36_kv_es(void) { return q36_kv16() ? sizeof(uint16_t) : sizeof(float); }
static inline void *q36_kv_ptr(void *base, int64_t idx) { return (char *)base + idx * (int64_t)q36_kv_es(); }
static inline void q36_kv_put(void *base, int64_t idx, const float *src, int64_t n) {
    if (q36_kv16()) kv16_pack((uint16_t *)base + idx, src, n);
    else memcpy((float *)base + idx, src, (size_t)n * sizeof(float));
}
static inline float q36_kv_dot(const float *q, const void *base, int64_t idx, int n) {
    return q36_kv16() ? kv16_dot_lanes(q, (const uint16_t *)base + idx, n) : dot_f32_lanes(q, (const float *)base + idx, n);
}
static inline void q36_kv_axpy(float *y, float a, const void *base, int64_t idx, int n) {
    if (q36_kv16()) { kv16_axpy(y, a, (const uint16_t *)base + idx, n); return; }
    const float *v = (const float *)base + idx;
    for (int i = 0; i < n; i++) y[i] += a * v[i];
}

/* Q36_ATTN_ROWBLOCK=N (rows per block, 2..64): the prompt-attention score and
 * context loops process N query rows per pass over the cache, so each K/V row
 * is read ~N times less. Off (0) by default until the A/B validates it.
 * Read per call so a rebuild is not needed to toggle; getenv at ten calls a
 * prompt chunk costs nothing next to the attention work itself. */
static int q36_attn_rowblock(void) {
    const char *e = getenv("Q36_ATTN_ROWBLOCK");
    if (!e || !*e) return 0;
    int n = atoi(e);
    if (n < 0) n = 0;
    if (n > 64) n = 64;
    return n;
}

/* Exact S=1 GQA cache traversal.  Qwen3.6 maps eight query heads onto each
 * KV head.  The ordinary decode loop schedules every query head separately,
 * so the same [time][head_dim] K/V stream is traversed by up to eight workers.
 * A tile makes time outermost for a small group of those query heads: a K or V
 * row remains hot while its consumers run, but each query retains its exact
 * dot reduction, softmax and ascending-token context FMA sequence.
 *
 * Off by default pending fixture and real-model A/B.  Only 2 is currently
 * eligible: C29 showed it preserves six-worker utilization and improves 24K/
 * 49K; tiles 4/8 did not produce a sufficient stable gain. */
static int q36_attn_gqa_tile(void) {
    const char *e = getenv("Q36_ATTN_GQA_TILE");
    if (!e || !*e) return 0;
    return atoi(e) == 2 ? 2 : 0;
}

/* ---- C15 sgemm prefill attention (Q36_ATTN_SGEMM=1) ---------------------------
 * A plain prompt prefill's score and context passes run as Accelerate cblas_sgemm
 * calls instead of the per-(head, row) scalar loop: scores = query rows x K^T
 * (fp32 query, the cache's K/V rows widened fp16->f32 once per pass), context =
 * probs x V. Changes the summation order, so outputs are NOT bit-exact vs the
 * scalar path -- this is the programme's first tolerance-contract kernel: the
 * correctness gate is the measured score/context maxdiff (bench gate
 * `researchLogs/logs/colibri-c12-workloads/c15_sgemm_gate.c`: rel 1.8e-05 scores,
 * 2.4e-06 ctx) plus the real-model A/B, not sha identity. Adopted as the
 * default (2026-11-15, user decision after the adoption sweep: cold prompts
 * 4K/12K/16K/24K agree bit-for-bit, cold TTFT -37..-48% at 16K/24K, both
 * configs deterministic per build, one valid-continuation argmax flip at an
 * agent-session turn). Q36_ATTN_SGEMM=0 restores the scalar loop as fallback;
 * decode (S==1), multiplexed rows, a
 * speculative verify's rows (g_q36_rowwise: decode-step bits), ring/window
 * layers and sink heads keep the scalar loop untouched. macOS only (Accelerate
 * framework); Q36_ATTN_SGEMM_CHECK=1 additionally computes the scalar reference
 * per block and reports the per-layer maxdiff on real activations (doubles the
 * attention work, a measurement aid only). */
static int g_q36_attn_sgemm = -1, g_q36_attn_sgemm_check = -1;
static inline int q36_attn_sgemm(void) {
    if (!Q36_ATTN_SGEMM_AVAILABLE) return 0;
    if (g_q36_attn_sgemm < 0) {
        const char *e = getenv("Q36_ATTN_SGEMM");
        g_q36_attn_sgemm = !(e && *e && *e == '0');
    }
    return g_q36_attn_sgemm;
}
static inline int q36_attn_sgemm_check(void) {
    if (g_q36_attn_sgemm_check < 0) {
        const char *e = getenv("Q36_ATTN_SGEMM_CHECK");
        g_q36_attn_sgemm_check = e && *e && *e != '0';
    }
    return g_q36_attn_sgemm_check;
}

/* ---- C14 phase-0 MoE profile (Q36_MOE_PROF=1) --------------------------------
 * Splits moe_gq_run's prefill wall into expert-pin (hold) vs matmul (compute,
 * which is also where a cold page faults on the mmap'd weights) and counts the
 * activated experts and their weight bytes, so the stream-vs-compute split is
 * measured, not inferred. Off by default: zero cost when off (one getenv per
 * call, cached). */
static int g_mp_on = -1;
static double g_mp_hold, g_mp_mm, g_mp_act, g_mp_bytes;
static long g_mp_experts, g_mp_pairs, g_mp_calls;
static inline int q36_moe_prof(void) {
    if (g_mp_on < 0) { const char *e = getenv("Q36_MOE_PROF"); g_mp_on = (e && *e == '1'); }
    return g_mp_on;
}

/* y[1,O] = x[1,I] @ W^T with W quantized: q[O,I] int8 + scale per row.
 * matmul_q lives in qgemv.h so tests/test_qgemv.c can link the exact kernel
 * the engine runs (qwen36.c has a main() and cannot itself be linked into a
 * test binary). */
#include "qgemv.h"

/* Multi-row dense-int8 prefill kernel.  matmul_q() above is deliberately kept
 * as the S=1 decode implementation: its four AVX accumulators stay in
 * registers and its reduction order is covered by the token-exact oracle.
 *
 * For prompt rows, process two independent activations per weight decode.  A
 * two-row tile leaves enough AVX2 registers for both sets of four accumulators
 * plus the converted weights; a four-row tile spills on the x86-64-v3 target.
 * Each row uses the exact same FMA streams and reduction tree as matmul_q(), so
 * batching changes neither a float bit nor the decode path. */
static void matmul_q_batch(float *y, const float *x, const int8_t *q,
                           const float *scale, int S, int I, int O) {
#if defined(__AVX2__) && defined(__FMA__)
    /* Every shipping Qwen3.6 dense input width is 32-aligned.  Keep unusual
     * checkpoint shapes on the literal historical kernel instead of trying
     * to make two interleaved scalar tails depend on compiler contraction. */
    if (I & 31) {
        for (int s = 0; s < S; s++)
            matmul_q(y+(int64_t)s*O, x+(int64_t)s*I, q, scale, I, O);
        return;
    }
    #pragma omp parallel for schedule(static) if(O >= 256)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        int row = 0;
        for (; row + 1 < S; row += 2) {
            const float *x0 = x + (int64_t)row * I;
            const float *x1 = x0 + I;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 32 <= I; i += 32) {
                __m128i b0 = _mm_loadu_si128((const __m128i*)(w + i));
                __m128i b1 = _mm_loadu_si128((const __m128i*)(w + i + 16));
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0,8)));
                __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
                __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1,8)));
                a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0+i),    w0, a00);
                a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x0+i+8),  w1, a01);
                a02 = _mm256_fmadd_ps(_mm256_loadu_ps(x0+i+16), w2, a02);
                a03 = _mm256_fmadd_ps(_mm256_loadu_ps(x0+i+24), w3, a03);
                a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1+i),    w0, a10);
                a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1+i+8),  w1, a11);
                a12 = _mm256_fmadd_ps(_mm256_loadu_ps(x1+i+16), w2, a12);
                a13 = _mm256_fmadd_ps(_mm256_loadu_ps(x1+i+24), w3, a13);
            }
            a00 = _mm256_add_ps(_mm256_add_ps(a00,a01), _mm256_add_ps(a02,a03));
            a10 = _mm256_add_ps(_mm256_add_ps(a10,a11), _mm256_add_ps(a12,a13));
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a00), _mm256_extractf128_ps(a00,1));
            __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a10), _mm256_extractf128_ps(a10,1));
            s0 = _mm_add_ps(s0, _mm_movehl_ps(s0,s0));
            s1 = _mm_add_ps(s1, _mm_movehl_ps(s1,s1));
            s0 = _mm_add_ss(s0, _mm_shuffle_ps(s0,s0,1));
            s1 = _mm_add_ss(s1, _mm_shuffle_ps(s1,s1,1));
            y[(int64_t)row*O + o] = _mm_cvtss_f32(s0) * scale[o];
            y[(int64_t)(row+1)*O + o] = _mm_cvtss_f32(s1) * scale[o];
        }
        if (row < S) {
            const float *xs = x + (int64_t)row * I;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 32 <= I; i += 32) {
                __m128i b0 = _mm_loadu_si128((const __m128i*)(w + i));
                __m128i b1 = _mm_loadu_si128((const __m128i*)(w + i + 16));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xs+i),    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xs+i+8),  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0,8))), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(xs+i+16), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(xs+i+24), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1,8))), a3);
            }
            a0 = _mm256_add_ps(_mm256_add_ps(a0,a1), _mm256_add_ps(a2,a3));
            __m128 ss = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0,1));
            ss = _mm_add_ps(ss, _mm_movehl_ps(ss,ss));
            ss = _mm_add_ss(ss, _mm_shuffle_ps(ss,ss,1));
            y[(int64_t)row*O + o] = _mm_cvtss_f32(ss) * scale[o];
        }
    }
#else
    /* Other ISAs retain the established implementation until they have an
     * independently exact multi-row kernel. */
    for (int s = 0; s < S; s++)
        matmul_q(y+(int64_t)s*O, x+(int64_t)s*I, q, scale, I, O);
#endif
}

/* Group-scaled int8 GEMV: one f32 scale per `gs` input elements per row
 * (gs64 expert containers). Row layout of `scale`: [O][I/gs] row-major.
 * matmul_q_gs lives in gsgemv.h so tests/test_gsgemv.c can link the exact
 * kernel the engine runs. */
static int g_expert_gs = 0;   /* set from qwen36_meta.json (expert_gs) at load */
#include "gsgemv.h"

static int g_expert_mixed = 0;   /* mixed layout on disk (int4 gate/up, int8 down) */
static int g_expert_down_gs = 0; /* down_proj's group size in the mixed layout (0 = per row) */
/* 1 = expert container packs int4 (tier fmt=4); 0 = int8 per-row (tier fmt=1).
 * Same signal main's nbytes probe and tier_warmstart receive; the decode path
 * needs it to offer int8 experts (#1391): on an int8 container e->g4 is NULL. */
static int g_expert_is_int4 = 1;

/* Shared expert kernel (expert_ffn.h): routed experts stay planar int4 in
 * RAM and a layer runs as (expert, row-chunk) items. On by default for an
 * int4 gs=64 container whose widths are multiples of 64, also under the CUDA
 * expert tier (which converts the planar bytes to its pairs when it stages an
 * upload, qt_source_planar), off with QWEN_EXPERT_KERNEL=0, which keeps the
 * historical unpack-to-int8 path for A/Bs. Decided once from the container
 * itself. It used to be off under CUDA: every expert then sat in RAM as int8
 * plus the packed int4 the tier uploaded from, three times the bytes on disk,
 * while the planner priced the bytes on disk; 32 GB could not hold Qwen3.6
 * whole at the cap the plan gave (#2090). */
static int container_layer_is_int4(Model *m, int layer);
/* The routed experts take the same integer path as the dense trunk
 * (expert_ffn.h mode 1: activation to int8 once per row, dpbusd against the
 * planar nibbles). Measured on the 35B: expert compute 22.7 to 15.9
 * ms/token for +0.1% perplexity. QWEN_EXPERT_ACT=f32 restores mode 0, f32
 * activations and the bit-identical contract with the pair kernels. */
static int xf_act_mode(void){ static int v=-1; if(v<0){ const char *e=getenv("QWEN_EXPERT_ACT"); v=(e&&!strcmp(e,"f32"))?0:1; } return v; }
static int xf_mode(Model *m) {
    static int v = -1;
    if (v >= 0) return v;
    const char *e = getenv("QWEN_EXPERT_KERNEL");
    int on = !(e && *e == '0');
    Cfg *c = &m->c;
    if (c->expert_gs != XF_BLOCK || !xf_layout_ok(q36_eh(c)) || !xf_layout_ok(c->inter)) on = 0;
    if (on) {
        int probe = -1;
        for (int l = 0; l < c->n_layers && probe < 0; l++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.0.merged_weight", m->active_of[l]);
            if (st_find(&m->S, nm)) probe = container_layer_is_int4(m, m->active_of[l]);
        }
        if (probe != 1) on = 0;
    }
    v = on;
    if (v) fprintf(stderr, "[qwen36] expert kernel: planar int4 in RAM (expert_ffn.h), QWEN_EXPERT_KERNEL=0 restores int8 unpack\n");
    return v;
}
/* The int4 experts' numbers: activations per 32, exact integer sums per 32, one fma per
 * 64 (expert_ffn.h xf16_ref), on an AVX2 build with the shared kernel in its integer
 * mode. QWEN_EXPERT_ACT=f32 (the pair kernels' bits) and Q36_ILV16=0 keep the rows'
 * per-row int8 numbers. */
static int xf_a32(Model *m) {
#ifdef XF16_ON
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("Q36_ILV16");
        v = !(e && !strcmp(e, "0")) && xf_mode(m) && xf_act_mode() == 1 && q36_eh(&m->c) % 16 == 0 && m->c.inter % 16 == 0;
    }
    return v;
#else
    (void)m; return 0;
#endif
}
/* Those numbers held as rows interleaved by 16 for the CPU (xf16_*, XF_MODE_R16), unless
 * the CUDA expert tier reads the slots: it keeps pointers to their planar rows (qt_note,
 * tier_src), and the CPU then takes the same numbers from them (XF_MODE_A32), so a CUDA
 * build computes what a CPU build does. Decided at the first expert, after qt_init. */
static int xf_r16(Model *m) {
    static int v = -1;
    if (v < 0) v = xf_a32(m) && !(qt_ready() && qt_experts_on());
    return v;
}
static int xf_run_mode(Model *m) { return xf_r16(m) ? XF_MODE_R16 : xf_a32(m) ? XF_MODE_A32 : xf_act_mode(); }

/* The single offer decision the decode path makes for a routed expert: offer
 * whichever format the container actually packed, exactly what tier_warmstart
 * does (int4 → the packed g4/u4/d4, int8 → the live RAM weights, tier fmt=1
 * since #1334). moe()'s resident offer, the pilot-prefetch lookahead, and the
 * #1391 test all call THIS function, so the gate can't drift between them.
 * Read-only: never frees, never rewrites -- ownership stays in warmstart
 * (#1341). */
static int64_t g_pw_gp;   /* bytes of one planar matrix (gate, up or down) in a slot's pw */
static const uint8_t *gq_slot_file_rows(Model *m, int layer, Slot *e);
static void tier_offer_slot(Model *m, int layer, int eid, Slot *s) {
    if (g_gguf) {   /* a GGUF's experts: the file's rows (gq_slot_file_rows), no scales */
        if (!s->gqe) return;
        const uint8_t *b = gq_slot_file_rows(m, layer, s);
        const GqExp *x = &m->gqx[layer];
        if (b) qt_note(layer, eid, b, b + x->eb_g, b + x->eb_g + x->eb_u, NULL, NULL, NULL);
        return;
    }
    if (s->pw)   /* planar int4 (expert_ffn.h): the tier converts while it stages */
        qt_note(layer, eid, s->pw, s->pw + g_pw_gp, s->pw + 2 * g_pw_gp, s->gs, s->us, s->ds);
    else if (s->g4)
        qt_note(layer, eid, s->g4, s->u4, s->d4, s->gs, s->us, s->ds);
    else if (!g_expert_is_int4 && s->g)
        qt_note(layer, eid, (const uint8_t *)s->g, (const uint8_t *)s->u,
                (const uint8_t *)s->d, s->gs, s->us, s->ds);
}
/* Expert-GEMV dispatch: per-row scales (classic) or grouped (gs64 container). */
static void matmul_qe(float *y, const float *x, const int8_t *q, const float *scale, int I, int O) {
    if (g_expert_gs) matmul_q_gs(y, x, q, scale, I, O, g_expert_gs);
    else matmul_q(y, x, q, scale, I, O);
}
/* down_proj: in the mixed layout it carries its own scale layout (int8, per
 * row or expert_down_gs), everywhere else it is matmul_qe. */
static void matmul_qd(float *y, const float *x, const int8_t *q, const float *scale, int I, int O) {
    if (!g_expert_mixed) { matmul_qe(y, x, q, scale, I, O); return; }
    if (g_expert_down_gs) matmul_q_gs(y, x, q, scale, I, O, g_expert_down_gs);
    else matmul_q(y, x, q, scale, I, O);
}

/* C10b (ledger): the routed experts in the dense idot regime. Q36_EXP_I8=1: a GGUF
 * slot's three matrices are also kept as per-row int8 + one scale per row
 * (qw_quantize's contract, decoded exact to the bit out of the file's blocks,
 * row by row -- no f32 staging), read by the same kernels that serve the int8
 * trunk and the lm_head (measured ~52 GMAC/s on this M4 where the file's
 * IQ2_XXS/IQ3_XXS kernels took 42.7 ms of a 76 ms verify row for ~24M MACs,
 * ~12.5 GMAC/s). A copy is 3 MB + 12 KB of scales per slot: the cache plan
 * already budgets 3 MB/slot, so the cap stands. The per-expert ".scale" factors
 * stay outside the rows -- the reader applies them exactly where the gq path
 * does (gate after sum, up after sum, down after sum) -- and the activation
 * quantization is the dense one (one int8 row per matmul input). Q36_EXP_I8
 * unset or 0: the file's blocks run as always. A requantization: outputs are
 * re-baselined against it, not claimed identical. */
static int q36_exp_i8_on(void){
    static int v = -1;
    if (v < 0) { const char *e = getenv("Q36_EXP_I8"); v = e && e[0] == '1' && g_gguf; }
    return v;
}
static void q36_row_i8_from_gq(int t, const uint8_t *src, int O, int I, int8_t *q, float *sc) {
    const int64_t rb = gq_row_bytes(t, I);
    float *row = malloc((size_t)I * sizeof(float));
    if (!row) { fprintf(stderr, "OOM expert int8\n"); exit(1); }
    for (int o = 0; o < O; o++) {
        if (gq_r16_base(t) >= 0) gq_r16_dequant_row(t, src, o, row, I);
        else if (gq_dequant_row(t, src + (int64_t)o * rb, row, I)) { fprintf(stderr, "GGUF expert: dequantize to int8 failed\n"); exit(1); }
        int8_t *d = q + (int64_t)o * I;
        #if defined(__ARM_NEON)
        {   /* amax and the transform+clamp+cast fused into vector passes: a scalar
             * lrintf a weight made one miss pay tens of ms and C10b lost to its
             * own conversion cost -- this is that trial's known fix */
            float32x4_t m4 = vdupq_n_f32(0.f);
            int i = 0;
            for (; i + 8 <= I; i += 8) {
                float32x4_t a = vabsq_f32(vld1q_f32(row + i)), b = vabsq_f32(vld1q_f32(row + i + 4));
                m4 = vmaxq_f32(m4, vmaxq_f32(a, b));
            }
            float am = vmaxvq_f32(m4);
            for (; i < I; i++) { float a = fabsf(row[i]); if (a > am) am = a; }
            float s = am > 1e-12f ? am / 127.f : 1.f; sc[o] = s;
            const float32x4_t kInv = vdupq_n_f32(1.f / s), kMax = vdupq_n_f32(127.f), kMin = vdupq_n_f32(-127.f);
            i = 0;
            for (; i + 8 <= I; i += 8) {
                float32x4_t x0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(row + i), kInv), kMin), kMax);
                float32x4_t x1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(row + i + 4), kInv), kMin), kMax);
                int16x8_t r = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(x0)), vqmovn_s32(vcvtnq_s32_f32(x1)));
                vst1_s8(d + i, vqmovn_s16(r));
            }
            for (; i < I; i++) { int v = (int)lrintf(row[i] / s); if (v > 127) v = 127; if (v < -127) v = -127; d[i] = (int8_t)v; }
        }
        #else
        float am = 0.f;
        for (int i = 0; i < I; i++) { float a = fabsf(row[i]); if (a > am) am = a; }
        float s = am > 1e-12f ? am / 127.f : 1.f; sc[o] = s; float inv = 1.f / s;
        for (int i = 0; i < I; i++) { int v = (int)lrintf(row[i] * inv); if (v > 127) v = 127; if (v < -127) v = -127; d[i] = (int8_t)v; }
        #endif
    }
    free(row);
}
/* The i8 copy rides the file-copy slots' lifetime: stale the marker when a slot
 * is republished, give the bytes back when the slot's other copies go. */
static void q36_slot_i8_stale(Slot *s) { if (s) s->i8_eid = 0; }
static void q36_slot_i8_free(Slot *s) {
    if (!s) return;
    free(s->gi8); free(s->rgi8);
    s->gi8 = s->ui8 = s->di8 = NULL; s->rgi8 = s->rui8 = s->rdi8 = NULL; s->i8_eid = 0;
}

/* ---- Dense int8: per-row quantized copies of the large f32 matrices.
 * matmul_d dispatches directly off QW.q (no pointer-keyed scan -- see QW,
 * above Layer); COLI_DENSE_I8=0 falls back to f32 (QW.w, reference path for
 * parity tests). ~4x less memory traffic. */
/* ---- Dense trunk, integer dot products ------------------------------------
 *
 * Every dense GEMV of a token (DeltaNet projections and out_proj, attention
 * q/k/v/o, the shared expert, lm_head) used to multiply int8 weights by f32
 * activations: each weight byte converted to f32 and fed to an FMA, eight
 * weights per instruction. Measured on lm_head (248320 x 2048 int8, 508 MB)
 * that runs at 29 GB/s on a 16-core AVX-512 host whose memory bus does 80:
 * the kernel, not the bus, was the limit, and the dense part of a token is
 * 1.9 GB of int8 on the 35B, three times the routed experts.
 *
 * The activation is now quantized to int8 once per call (one scale,
 * amax/127, the qrow_i8 contract the expert IDOT already uses) and the dot
 * is integer: 32 weights per instruction on AVX2 (maddubs), 64 on AVX-512
 * VNNI, exact int32 sums scaled once per output. Not bit-identical to the
 * f32 path (the activation is rounded): measured on the 35B, +1.0%
 * perplexity on 4 x 512 tokens, lm_head 12.6 to 10.2 ms/token, decode
 * 6.71 to 7.35 tok/s alone and 8.23 with the experts' int8 activations.
 * COLI_DENSE_IDOT=0 restores the f32-activation kernel.
 *
 * COLI_DENSE_BITS=4 additionally stores the dense matrices as int4 in blocks
 * of 64 with one scale per block, the K1b planar layout, halving the bytes
 * the token reads; lm_head alone goes from 508 to 254 MB. It implies the
 * integer dot (that layout has no f32 kernel). Same gate: measured. */
static int dense_idot_on(void){ static int v=-1; if(v<0){ const char *e=getenv("COLI_DENSE_IDOT"); v=!(e&&*e=='0'); } return v; }
/* COLI_DENSE_BITS: 8 (default) int8 rows, 4 the int4 planar copy per
 * COLI_DENSE_INT4, 16 the container's own f16 values (no quantization: twice
 * the RAM of int8, the precision the checkpoint was converted at). */
static int dense_bits(void){ static int v=-1; if(v<0){ const char *e=getenv("COLI_DENSE_BITS"); int b=e?atoi(e):8; v=b==4?4:b==16?16:8; } return v; }

/* f32 rows -> int4 in blocks of 64 with one f32 scale per block, packed as the
 * K1b planar layout (unsigned nibbles v+8, block b: lo nibbles = elements
 * b*64..b*64+31, hi = b*64+32..b*64+63). The quantizer is the symmetric
 * absmax/7 the expert containers use. */
static void pack_int4_g64_planar(const float *w, uint8_t *q4, float *sg, int O, int I){
    int rb = I / 2, ng = I / 64;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *wr = w + (int64_t)o * I;
        uint8_t *row = q4 + (int64_t)o * rb;
        float *sr = sg + (int64_t)o * ng;
        for (int g = 0; g < ng; g++) {
            const float *blk = wr + g * 64;
            float amax = 0.f;
            for (int k = 0; k < 64; k++) { float a = fabsf(blk[k]); if (a > amax) amax = a; }
            /* absmax/7 is where the search starts; the scale is then refined
             * by least squares against the rounded codes (s = w.q / q.q) and
             * the candidate with the smallest squared error wins. Three
             * rounds: measured on the 35B this recovers a third of the
             * perplexity absmax alone loses at 4 bits. */
            float best_s = amax / 7.f; if (best_s < 1e-8f) best_s = 1e-8f;
            int best_q[64]; double best_err = 1e30;
            float s = best_s;
            for (int round = 0; round < 4; round++) {
                int q[64]; double err = 0, wq = 0, qq = 0;
                float inv = 1.f / s;
                for (int k = 0; k < 64; k++) {
                    int v = (int)lrintf(blk[k] * inv); if (v > 7) v = 7; if (v < -8) v = -8;
                    q[k] = v; double d = (double)blk[k] - (double)v * s; err += d * d;
                    wq += (double)blk[k] * v; qq += (double)v * v;
                }
                if (err < best_err) { best_err = err; best_s = s; memcpy(best_q, q, sizeof q); }
                if (qq <= 0) break;
                float ns = (float)(wq / qq);          /* least-squares scale for these codes */
                if (ns <= 0.f || ns == s) break;
                s = ns;
            }
            sr[g] = best_s;
            uint8_t *dst = row + g * 32;
            for (int k = 0; k < 32; k++)
                dst[k] = (uint8_t)((best_q[k] + 8) | ((best_q[k + 32] + 8) << 4));
        }
    }
}
#ifdef COLI_QWEN_BATCH_TEST
static uint64_t g_qwen_matmul_d_calls;
#endif
static int dense_i8_on(void){ static int v=-1; if(v<0){ const char *e=getenv("COLI_DENSE_I8"); v=!(e&&*e=='0'); } return v; }
/* COLI_KV_PREFIX=0: never reuse a previous turn's state. Kept as an escape
 * hatch and as the B arm of the A/B that shows reuse changes nothing but
 * the time. */
static int kv_prefix_off(void){ const char *e=getenv("COLI_KV_PREFIX"); return e && *e=='0'; }
static int dense_batch_on(void){ const char *e=getenv("QWEN_DENSE_BATCH"); return !(e&&*e=='0'); }
/* COLI_DENSE_INT4 names which components take the int4 copy when
 * COLI_DENSE_BITS=4: a comma list of lmhead, dnproj, dnout, attn, shexp,
 * router; unset means all of them. The parts of the trunk pay 4 bits
 * differently (measured: the attention projections and the DeltaNet input
 * projections cost the most perplexity, lm_head the least per byte saved),
 * so the default is chosen per component from the numbers, not for the
 * whole trunk at once. */
static int dense_int4_wanted(const char *tag){
    if (dense_bits() != 4 || !tag) return 0;
    const char *e = getenv("COLI_DENSE_INT4");
    if (!e || !*e) return 1;
    size_t n = strlen(tag);
    for (const char *p = e; *p; ) {
        while (*p == ',' || *p == ' ') p++;
        const char *q = p; while (*q && *q != ',' && *q != ' ') q++;
        if ((size_t)(q - p) == n && !strncmp(p, tag, n)) return 1;
        p = q;
    }
    return 0;
}
/* Per-row max-abs / round-clamp int8 quantization of an in-memory f32 matrix
 * W [O][I] row-major -- same math load_tq runs during streamed load, factored
 * out so it can also run on a caller-owned buffer directly (tests that
 * synthesize weights in memory, without a shard file to load from). Does not
 * touch out->w -- the caller sets that (or leaves it, e.g. load_tq frees it
 * right after). `tag` selects the int4 planar copy per dense_int4_wanted
 * (NULL/COLI_DENSE_BITS!=4: skipped, out->q4 stays NULL). */
/* Whether a matrix that got its int4 copy keeps the int8 one too. Only the CUDA
 * placer reads it (it uploads int8 rows); on the CPU matmul_d takes the int4 copy
 * whenever there is one, so keeping both doubled the trunk for nothing: measured on
 * Qwen3.8-27B with COLI_DENSE_BITS=4, 42.4 GB resident against 29.1 in int8 (#1757).
 * COLI_DENSE_KEEP_I8=1 keeps both. */
static int dense_keep_i8(void){
    static int v = -1;
    if (v < 0) {
        v = getenv("COLI_DENSE_KEEP_I8") && getenv("COLI_DENSE_KEEP_I8")[0] == '1';
#ifdef COLI_CUDA
        { const char *cu = getenv("COLI_CUDA"); if (cu && *cu == '1') v = 1; }
#endif
    }
    return v;
}
static void qw_quantize(const float *W, int I, int O, const char *tag, QW *out) {
    int8_t *q = q36_walloc((size_t)O*I); float *sc = malloc((size_t)O*sizeof(float));
    if (!q || !sc) { fprintf(stderr, "OOM qw_quantize\n"); exit(1); }
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *r = W + (int64_t)o*I; float am = 0.f;
        for (int i = 0; i < I; i++) { float a = fabsf(r[i]); if (a > am) am = a; }
        float s = am > 1e-12f ? am/127.f : 1.f; sc[o] = s; float inv = 1.f/s;
        int8_t *d = q + (int64_t)o*I;
        for (int i = 0; i < I; i++) { int v = (int)lrintf(r[i]*inv); if (v>127) v=127; if (v<-127) v=-127; d[i] = (int8_t)v; }
    }
    out->q = q; out->sc = sc; out->I = I; out->O = O;
    out->q4 = NULL; out->sg = NULL; out->ng = 0;
    if (dense_int4_wanted(tag) && I % 64 == 0) {
        uint8_t *q4 = malloc((size_t)O*(I/2)); float *sg = malloc((size_t)O*(I/64)*sizeof(float));
        if (q4 && sg) {
            pack_int4_g64_planar(W, q4, sg, O, I);
            out->q4 = q4; out->sg = sg; out->ng = I/64;
            if (!dense_keep_i8()) { q36_wfree(out->q); free(out->sc); out->q = NULL; out->sc = NULL; }
        } else { free(q4); free(sg); }
    }
}
#ifdef COLI_VULKAN
/* COLI_VULKAN=1: a resident dense matrix answers from the Vulkan device, with
 * the weights the CPU would read, in the order matmul_d picks them: the int4
 * copy when there is one, else the int8 rows (fmt 1, one scale per row), else
 * the f32 matrix (fmt 10, COLI_DENSE_I8=0: the reference path). The planar
 * int4 blocks are not the shader's layout (fmt 4: low nibble = even column),
 * so they are repacked once at upload, nibble for nibble: the same codes v+8
 * and the same per-64 scales, nothing requantized. For the quantized copies
 * only the activation differs from the CPU's default: it stays f32 on the
 * device, where the integer dot rounds it to int8 (COLI_DENSE_IDOT=0 is the
 * CPU arm with the same arithmetic); the f32 matrix differs from the CPU only
 * in the order of the sums. The device copy lives in w->vk from the first
 * call; a failed upload sets vk_off and the matrix stays on the CPU.
 * The backend has one command buffer: never from a parallel region. */
static void vk_q4_planar_to_fmt4(const QW *w, uint8_t *dst) {
    const int I = w->I, rb = I / 2, ng = I / 64;
    for (int o = 0; o < w->O; o++) {
        const uint8_t *src = w->q4 + (size_t)o * rb;
        uint8_t *row = dst + (size_t)o * rb;
        for (int g = 0; g < ng; g++)
            for (int p = 0; p < 32; p++) {
                int lo = 2 * p, hi = 2 * p + 1;   /* columns g*64+lo, g*64+hi */
                uint8_t a = lo < 32 ? (src[g * 32 + lo] & 15) : (src[g * 32 + lo - 32] >> 4);
                uint8_t b = hi < 32 ? (src[g * 32 + hi] & 15) : (src[g * 32 + hi - 32] >> 4);
                row[g * 32 + p] = (uint8_t)(a | (b << 4));
            }
    }
}
static uint16_t *q36_wf16_rows(const QW *w);
static unsigned g_vk_placed[4];   /* uploads by format: int8 rows, int4, f32, f16 */
static int g_q36_vk_dev;          /* the device vk_qw_tensor uploads a new matrix to: 1 for the
                                   * chain's layers on COLI_VK_DEV2's (qwen36_chain.h) */
/* The format a matrix goes to the device in: the copy matmul_d reads (int4, int8 rows,
 * f16 with COLI_DENSE_BITS=16, else f32), its rows and its scales. */
static int vk_qw_fmt(const QW *w, const void **wq, const float **sc) {
    if (w->vk_gone) { *wq = NULL; *sc = NULL; return w->vk_fmt; }
    if (w->gq) {   /* a GGUF's: its blocks, the file's type (vk_qw_tensor gives the device the file's rows) */
        const int base = gq_r16_base(w->gq_type);
        *wq = w->gq; *sc = NULL;
        return 100 + (base >= 0 ? base : w->gq_type);
    }
    if (w->q4) { *wq = w->q4; *sc = w->sg; return 4; }
    if (w->q) { *wq = w->q; *sc = w->sc; return 1; }
    if (w->h) { *wq = w->h; *sc = NULL; return 14; }
    *wq = w->w; *sc = NULL;
    /* a GGUF's F16 or BF16: the block format of its 16 bits (vk_qw_tensor rebuilds them from w),
     * the block formats' GEMVs and tiled GEMMs; fmt 10 (f32, no scales) where the device lacks it */
    if (w->wf16 && w->I % 32 == 0 && coli_vk_block_elems(100 + w->wf16)) return 100 + w->wf16;
    return 10;
}
static void q36_dho_reload(QW *w);
/* w's device copy, uploaded on the first call (the int4 copy repacked); NULL when it
 * cannot be (vk_off then keeps the matrix on the CPU). The dense chain reads the same
 * tensor, so the per-matrix path and the chain never hold a matrix twice. With
 * COLI_VK_IMPORT and host copies retained (or an integrated GPU), the int8 and f16
 * rows are not copied: the device reads q36_walloc's pages in place, and a matrix
 * the import refuses is copied as before. */
static ColiVkTensor *vk_qw_tensor(const QW *w) {
    if (w->vk_off) return NULL;
    QW *mw = (QW *)w;   /* vk is a cache in a matrix the forward pass treats as read-only */
    ColiVkTensor **t = (ColiVkTensor **)&mw->vk;
    if (*t) return *t;
    if (w->vk_gone) return NULL;
    int I = w->I, O = w->O;
    const void *wq; const float *sc;
    int fmt = vk_qw_fmt(w, &wq, &sc), gs = fmt == 4 ? 64 : 0;
    if (!wq) return NULL;
    int ok;
    if (w->gq || fmt >= 100) {   /* a GGUF's blocks for the dense chain (blockdec.glsl), as the file has them */
        const int be = coli_vk_block_elems(fmt);
        if ((w->gq && w->gs != 1.f) || !be || I % be) { mw->vk_off = 1; return NULL; }   /* no device form, or a scale the shader lacks */
        uint8_t *rows = NULL;
        if (!w->gq) {   /* F16, BF16: their 16 bits again */
            if (!(rows = (uint8_t *)q36_wf16_rows(w))) { mw->vk_off = 1; return NULL; }
        } else if (gq_r16_base(w->gq_type) >= 0 && !(rows = malloc((size_t)gq_row_bytes(fmt - 100, I) * O))) { mw->vk_off = 1; return NULL; }
        else if (rows) gq_r16_unpack(w->gq_type, rows, w->gq, O, I);
        const void *src = rows ? (const void *)rows : (const void *)w->gq;
        ok = g_q36_vk_dev ? coli_vk_tensor_ensure2(t, src, NULL, fmt, I, O, 0) : coli_vk_tensor_ensure(t, src, NULL, fmt, I, O, 0);
        free(rows);
        if (!ok) { mw->vk_off = 1; return NULL; }
        g_vk_placed[2]++;
        return *t;
    }
    /* On an integrated device these are already one shared allocation. Retain
     * it instead of moving the same physical bytes into a smaller logical
     * device-local heap. q36_dho_drop keeps imported pages alive. */
    if (g_q36_vk_dev) {   /* the second device: a copy there (no import, no per-matrix path) */
        uint8_t *packed = w->q4 ? malloc((size_t)O * (I / 2)) : NULL;
        if (packed) vk_q4_planar_to_fmt4(w, packed);
        ok = (!w->q4 || packed) && coli_vk_tensor_ensure2(t, w->q4 ? (const void *)packed : wq, sc, fmt, I, O, gs);
        free(packed);
        if (!ok) { mw->vk_off = 1; return NULL; }
        g_vk_placed[fmt == 1 ? 0 : fmt == 4 ? 1 : fmt == 14 ? 3 : 2]++;
        return *t;
    }
    if (g_vk_import && (coli_vk_device_integrated() || !coli_vk_dense_device_only()) &&
        fmt != 4 && w->w != wq) {   /* q36_walloc'd rows (f32 rows are falloc's) */
        size_t rb = fmt == 1 ? (size_t)I : (size_t)I * 2;
        size_t alloc = (rb * (size_t)O + Q36_PAGE - 1) / Q36_PAGE * Q36_PAGE;
        if (coli_vk_tensor_import(t, wq, alloc, sc, fmt, I, O, gs)) {
            mw->vk_imported = 1;
            g_vk_placed[fmt == 1 ? 0 : 3]++;
            return *t;
        }
    }
    if (w->q4) {
        uint8_t *packed = malloc((size_t)O * (I / 2));
        if (packed) vk_q4_planar_to_fmt4(w, packed);
        ok = packed && coli_vk_tensor_ensure(t, packed, sc, fmt, I, O, gs);
        free(packed);
    } else ok = coli_vk_tensor_ensure(t, wq, sc, fmt, I, O, gs);
    if (!ok) { mw->vk_off = 1; return NULL; }
    g_vk_placed[fmt == 1 ? 0 : fmt == 4 ? 1 : fmt == 14 ? 3 : 2]++;
    return *t;
}
static int vk_dense_matmul(float *y, const float *x, const QW *w, int S, int I, int O) {
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    if (w->vk_off || w->I != I || w->O != O || S < 1 || S > 65535) return 0;
    const void *wq; const float *sc;
    int fmt = vk_qw_fmt(w, &wq, &sc), gs = fmt == 4 ? 64 : 0;
    if (!wq && !w->vk_gone) return 0;
    ColiVkTensor *t = vk_qw_tensor(w);
    if (!t || coli_vk_tensor_dev(t)) return 0;   /* a matrix of the second device's layers: only its chain reads it */
    /* a verify's rows (g_q36_rowwise) one at a time: a decode step's GEMV, not the batch's GEMM */
    if (g_q36_rowwise && S > 1) {
        for (int s = 0; s < S; s++)
            if (!coli_vk_matmul(&t, y + (int64_t)s * O, x + (int64_t)s * I, wq, sc, fmt, 1, I, O, gs)) return 0;
        return 1;
    }
    return coli_vk_matmul(&t, y, x, wq, sc, fmt, S, I, O, gs);
}
/* One line at the end of a run or a serve turn: how many matmuls the device
 * really answered, so a test can tell a used path from an initialised one. */
/* The tier's line and, while it keeps one, its history: at every run and turn end. */
static char g_vk_usage[2100];   /* where the tier's history lives (vk_tier_start) */
static void vk_tier_turn(Model *m, const char *scope) {
    if (!m->vk_hist) return;
    vkt_report(scope, m->hits, m->miss);
    rt_save(g_vk_usage, 1);
}
static void vk_report(void) {
    if (!g_vk_ready) return;
    size_t bytes = 0, tensors = 0;
    coli_vk_mem_info(&bytes, &tensors);
    char more[96] = "";
    size_t imp = coli_vk_imported_bytes();
    if (g_vk_placed[3] || imp)
        snprintf(more, sizeof more, ", f16 %u; %.1f MiB read in place", g_vk_placed[3], imp / 1048576.0);
    fprintf(stderr, "[VK] qwen36: %llu matmuls on the GPU (%zu matrices resident, %.1f MiB; placed int8 %u, int4 %u, f32 %u%s)\n",
            coli_vk_matmul_calls(), tensors, bytes / 1048576.0,
            g_vk_placed[0], g_vk_placed[1], g_vk_placed[2], more);
}
#endif
/* f32 -> f16, round to nearest even: exact for a value that came from f16 (the
 * container, a GGUF's F16), which is the only use (COLI_DENSE_BITS=16, q36_wf16_rows). */
static uint16_t f32_to_f16_bits(float f){
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = 1u << (shift - 1), rest = mant & ((1u << shift) - 1), v = mant >> shift;
        if (rest > half || (rest == half && (v & 1))) v++;
        return (uint16_t)(sign | v);
    }
    uint32_t v = ((uint32_t)exp << 10) | (mant >> 13), rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (v & 1))) v++;
    return (uint16_t)(sign | v);
}
/* A GGUF's F16 or BF16 matrix for a GPU: its rows in the file's 16 bits again, from the f32
 * copy the CPU reads (exact: every value came from them, rotary rows already in their order);
 * malloc'd, NULL when out of memory. */
static uint16_t *q36_wf16_rows(const QW *w) {
    const int64_t n = (int64_t)w->I * w->O;
    uint16_t *r = w->w ? malloc((size_t)n * 2) : NULL;
    if (!r) return NULL;
    #pragma omp parallel for schedule(static) if (n > (1 << 20))
    for (int64_t k = 0; k < n; k++) {
        uint32_t b; memcpy(&b, &w->w[k], 4);
        r[k] = w->wf16 == GQ_F16 ? f32_to_f16_bits(w->w[k]) : (uint16_t)(b >> 16);
    }
    return r;
}

/* y[S,O] = x[S,I] @ W^T with W in f16 (COLI_DENSE_BITS=16). A thread converts
 * 16 rows of W to f32 at a time and runs every row of x against them, four
 * outputs per pass over x, so W is read once per call and x stays in cache. */
#define Q36_H16_TILE 16
static inline void dot4_f32_lanes(const float *x, const float *w, int I, float *out){
    float a0[16] = {0}, a1[16] = {0}, a2[16] = {0}, a3[16] = {0};
    const float *w1 = w + I, *w2 = w + 2 * (int64_t)I, *w3 = w + 3 * (int64_t)I;
    int i = 0;
    for (; i + 16 <= I; i += 16)
        for (int j = 0; j < 16; j++) {
            float xv = x[i + j];
            a0[j] = MATMUL_F32_MADD(a0[j], xv, w[i + j]);
            a1[j] = MATMUL_F32_MADD(a1[j], xv, w1[i + j]);
            a2[j] = MATMUL_F32_MADD(a2[j], xv, w2[i + j]);
            a3[j] = MATMUL_F32_MADD(a3[j], xv, w3[i + j]);
        }
    for (int j = 0; i + j < I; j++) {
        float xv = x[i + j];
        a0[j] = MATMUL_F32_MADD(a0[j], xv, w[i + j]);
        a1[j] = MATMUL_F32_MADD(a1[j], xv, w1[i + j]);
        a2[j] = MATMUL_F32_MADD(a2[j], xv, w2[i + j]);
        a3[j] = MATMUL_F32_MADD(a3[j], xv, w3[i + j]);
    }
    for (int h = 8; h > 0; h >>= 1)
        for (int j = 0; j < h; j++) { a0[j] += a0[j + h]; a1[j] += a1[j + h]; a2[j] += a2[j + h]; a3[j] += a3[j + h]; }
    out[0] = a0[0]; out[1] = a1[0]; out[2] = a2[0]; out[3] = a3[0];
}
static void matmul_h(float *y, const float *x, const uint16_t *W, int S, int I, int O){
    int tiles = (O + Q36_H16_TILE - 1) / Q36_H16_TILE;
    #pragma omp parallel
    {
        float *wt = malloc((size_t)Q36_H16_TILE * I * sizeof(float));
        if (!wt) { fprintf(stderr, "OOM in the f16 dense GEMM\n"); exit(1); }
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < tiles; t++) {
            int o0 = t * Q36_H16_TILE, n = O - o0 < Q36_H16_TILE ? O - o0 : Q36_H16_TILE;
            f16_to_f32_bulk(W + (int64_t)o0 * I, wt, (int64_t)n * I);
            for (int s = 0; s < S; s++) {
                const float *xs = x + (int64_t)s * I;
                float *ys = y + (int64_t)s * O + o0;
                int r = 0;
                for (; r + 4 <= n; r += 4) dot4_f32_lanes(xs, wt + (int64_t)r * I, I, ys + r);
                for (; r < n; r++) ys[r] = dot_f32_lanes(xs, wt + (int64_t)r * I, I);
            }
        }
        free(wt);
    }
}

#ifdef COLI_METAL
static void q36_perf_iq2_fallback(int type) {
    if (type == GQ_IQ2_XXS) q36_perf_iq2(0);
}
static int q36_iq2_xxs_metal_try(float *y, const float *x, const uint8_t *W,
                                 int t, int S, int I, int O, ColiMetalTensor **tensor) {
    if (t!=GQ_IQ2_XXS) {
        return 0;
    }
    if (S!=1 || !gq_int_ok(t,I)) {
        q36_e1_iq2_record(S,O,0,E1_REASON_SHAPE,E1_REASON_NONE,0);
        return 0;
    }
    if (!q36_iq2_metal_enabled()) {
        q36_e1_iq2_record(S,O,0,E1_REASON_DISABLED,E1_REASON_NONE,0);
        return 0;
    }
    gq_act a; memset(&a,0,sizeof a);
    if (gq_act_set(&a,x,S,I)) {
        gq_act_free(&a);
        q36_e1_iq2_record(S,O,1,E1_REASON_NONE,0,E1_REASON_BACKEND);
        return 0;
    }
    q36_e1_v2_begin(1,S,O,y);
    ColiIq2Result observation;
    int done=coli_iq2_gemv_outcome(tensor,y,a.q,a.d,W,I,O,NULL,&observation);
    float *outputs[1]={y};
    q36_e1_v2_observe(&observation,(uint64_t)S*(uint64_t)O,outputs,1,
                      (uint64_t)S*(uint64_t)O);
    gq_act_free(&a);
    if (done) {
        q36_perf_iq2(1);
        q36_e1_iq2_record(S,O,1,E1_REASON_NONE,1,E1_REASON_NONE);
    } else {
        q36_e1_iq2_record(S,O,1,E1_REASON_NONE,0,E1_REASON_DISPATCH);
    }
    return done;
}
static int q36_iq2_xxs_metal_try_act(float *y, const uint8_t *W, int t,
                                     const gq_act *a, int O) {
    if (t!=GQ_IQ2_XXS) {
        return 0;
    }
    if (!a || a->S!=1 || !gq_int_ok(t,a->I)) {
        q36_e1_iq2_record(a ? a->S : 0,O,0,E1_REASON_SHAPE,0,E1_REASON_NONE);
        return 0;
    }
    if (!q36_iq2_metal_enabled()) {
        q36_e1_iq2_record(a->S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE);
        return 0;
    }
    q36_e1_v2_begin(1,a->S,O,y);
    ColiIq2Result observation;
    int done = coli_iq2_gemv_outcome(NULL,y,a->q,a->d,W,a->I,O,NULL,&observation);
    float *outputs[1]={y};
    q36_e1_v2_observe(&observation,(uint64_t)a->S*(uint64_t)O,outputs,1,
                      (uint64_t)a->S*(uint64_t)O);
    if (done) {
        q36_perf_iq2(1);
        q36_e1_iq2_record(a->S,O,1,E1_REASON_NONE,1,E1_REASON_NONE);
    } else {
        q36_e1_iq2_record(a->S,O,1,E1_REASON_NONE,0,E1_REASON_DISPATCH);
    }
    return done;
}
static int q36_iq2_xxs_metal_try2_act(float *y1, const uint8_t *W1, int t1,
                                      float *y2, const uint8_t *W2, int t2,
                                      const gq_act *a, int O) {
    if (t1!=GQ_IQ2_XXS || t2!=GQ_IQ2_XXS) {
        return 0;
    }
    if (!a || a->S!=1 || !gq_int_ok(t1,a->I) || !gq_int_ok(t2,a->I)) {
        q36_e1_iq2_record_matrices(2,a ? a->S : 0,O,0,E1_REASON_SHAPE,0,E1_REASON_NONE,0);
        return 0;
    }
    if (!q36_iq2_metal_enabled()) {
        q36_e1_iq2_record_matrices(2,a->S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE,0);
        return 0;
    }
    float *pair_outputs[2]={y1,y2};
    q36_e1_v2_begin_slices(2,a->S,O,pair_outputs,2,(uint64_t)a->S*O);
    ColiIq2Result first, second;
    int first_done=coli_iq2_gemv_outcome(NULL,y1,a->q,a->d,W1,a->I,O,NULL,&first);
    float *first_out[1]={y1};
    q36_e1_v2_observe(&first,(uint64_t)a->S*(uint64_t)O,first_out,1,
                      (uint64_t)a->S*(uint64_t)O);
    if (!first_done) {
        q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,0,E1_REASON_DISPATCH,0);
        return 0;
    }
    q36_perf_iq2(1);
    int done = coli_iq2_gemv_outcome(NULL,y2,a->q,a->d,W2,a->I,O,NULL,&second);
    float *second_out[1]={y2};
    q36_e1_v2_observe(&second,(uint64_t)a->S*(uint64_t)O,second_out,1,
                      (uint64_t)a->S*(uint64_t)O);
    if (done) {
        q36_perf_iq2(1);
        q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,1,E1_REASON_NONE,0);
    } else {
        q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,0,E1_REASON_COMPLETION,
                                   (uint64_t)a->S*(uint64_t)O);
    }
    return done;
}
/* D2: the switch is opt-in so the S==1 decode baseline stays the exact
 * multi-call sequence unless a run asks for the batched kernel. */
static int q36_iq2_batch_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_METAL_IQ2_XXS_BATCH"); on = e && *e && *e != '0'; }
    return on;
}
/* D3: encode all ready gate/up dispatches for one layer in one command buffer. */
static int q36_iq2_fuse_gu_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_METAL_IQ2_FUSE_GU"); on = e && *e && *e != '0'; }
    return on;
}
#if defined(C30E_FIRST_DIVERGENCE) && defined(COLI_METAL)
typedef struct {
    const float *gate, *up;
    e1_phase phase;
    uint64_t rows, inner, submitted_units, completed_units, published_units;
    unsigned submitted_commands, completed_commands;
    int valid;
} C30ED3Pending;
static _Thread_local C30ED3Pending c30e_d3_pending;
static _Thread_local C30ED3Pending c30e_d3_last;
static _Thread_local unsigned c30e_d3_records;
#endif
/* One command buffer for `count` IQ2 GEMV dispatches sharing activation `a`.
 * `a->S` rows per dispatch; S==1 for decode. Returns 0 (CPU fallback) unless
 * every weight resolved and the single command buffer completed. */
static int q36_iq2_xxs_metal_multi_w_raw(const void *const *w, float *const *y,
                                         int count, const gq_act *a, int O) {
    if (!a || a->S < 1 || a->S > 64 || count < 1 || count > 512 ||
        !q36_iq2_expert_metal_enabled() ||
        !gq_int_ok(GQ_IQ2_XXS, a->I))
        return 0;
    ColiIq2Result observation;
    int ok = coli_iq2_multi_outcome(a->q, a->d, a->S, w, y, count, a->I, O,
                                    &observation);
    q36_e1_v2_observe(&observation,(uint64_t)count*(uint64_t)a->S*(uint64_t)O,
                      y,count,(uint64_t)a->S*(uint64_t)O);
#if defined(C30E_FIRST_DIVERGENCE) && defined(COLI_METAL)
    if (ok && a->S>1 && count==2) {
        c30e_d3_pending=(C30ED3Pending){0};
        if (g_q36_e1_v2_active>=0 && g_q36_e1_v2_entries) {
            const e1_iq2_op_v2 *op=&g_q36_e1_v2_entries[g_q36_e1_v2_active].op;
            c30e_d3_pending.gate=y[0]; c30e_d3_pending.up=y[1];
            c30e_d3_pending.phase=op->phase;
            c30e_d3_pending.rows=(uint64_t)a->S; c30e_d3_pending.inner=(uint64_t)O;
            c30e_d3_pending.submitted_units=op->submitted_units;
            c30e_d3_pending.completed_units=op->completed_units;
            c30e_d3_pending.published_units=op->published_units;
            c30e_d3_pending.submitted_commands=op->submitted_commands;
            c30e_d3_pending.completed_commands=op->completed_commands;
            c30e_d3_pending.valid=op->valid && !op->finalized &&
                                  op->phase==E1_PHASE_PREFILL &&
                                  op->units==2ULL*(uint64_t)a->S*(uint64_t)O &&
                                  op->submitted_units==op->units &&
                                  op->completed_units==op->units &&
                                  op->published_units==op->units &&
                                  op->submitted_commands==op->completed_commands &&
                                  op->completed_commands==((unsigned)a->S+63U)/64U;
        }
    }
#endif
    if (ok) {
        q36_perf_iq2(count);
        for (int i = 0; i < count; i++) q36_iq2_fb(Q36_IQ2_FB_GPU);
    } else {
        q36_iq2_fb(Q36_IQ2_FB_DISPATCH);
    }
    return ok;
}
static int q36_iq2_xxs_metal_multi_w(const void *const *w, float *const *y,
                                     int count, const gq_act *a, int O) {
    if (!a || a->S < 1 || a->S > 64 || count < 1 || count > 512 ||
        !gq_int_ok(GQ_IQ2_XXS, a->I)) {
        q36_e1_iq2_record_matrices(count,a ? a->S : 0,O,0,E1_REASON_SHAPE,0,E1_REASON_NONE,0);
        return 0;
    }
    if (!q36_iq2_expert_metal_enabled()) {
        q36_e1_iq2_record_matrices(count,a->S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE,0);
        return 0;
    }
    q36_e1_v2_begin_slices(count,a->S,O,y,count,(uint64_t)a->S*O);
    int ok = q36_iq2_xxs_metal_multi_w_raw(w, y, count, a, O);
    if (ok) {
        q36_perf_iq2(count);
        q36_e1_iq2_record_matrices(count,a->S,O,1,E1_REASON_NONE,1,E1_REASON_NONE,0);
    } else {
        q36_iq2_fb(Q36_IQ2_FB_DISPATCH);
        q36_e1_iq2_record_matrices(count,a->S,O,1,E1_REASON_NONE,0,E1_REASON_DISPATCH,0);
    }
    return ok;
}
/* D2/D3 for gate+up of one expert (or a chunk of its rows). S==1 defers to the
 * legacy sequence unless fusion is on; S>1 uses the batched kernel, chunked to
 * the 64-row per-call cap. */
static int q36_iq2_xxs_metal_try2_batch(float *y1, const uint8_t *W1, int t1,
                                        float *y2, const uint8_t *W2, int t2,
                                        const gq_act *a, int O) {
    if (t1 != GQ_IQ2_XXS || t2 != GQ_IQ2_XXS) {
        return 0;
    }
    if (!a || a->S < 1 || !gq_int_ok(t1, a->I) || !gq_int_ok(t2, a->I)) {
        q36_e1_iq2_record_matrices(2,a ? a->S : 0,O,0,E1_REASON_SHAPE,0,E1_REASON_NONE,0);
        return 0;
    }
    if (!q36_iq2_expert_metal_enabled()) {
        q36_e1_iq2_record_matrices(2,a->S,O,0,E1_REASON_UNREGISTERED,0,E1_REASON_NONE,0);
        return 0;
    }
    if (a->S == 1) {
        if (!q36_iq2_fuse_gu_on()) return q36_iq2_xxs_metal_try2_act(y1,W1,t1,y2,W2,t2,a,O);
        const void *w[2] = { W1, W2 };
        float *y[2] = { y1, y2 };
        return q36_iq2_xxs_metal_multi_w(w, y, 2, a, O);
    }
    if (!q36_iq2_batch_on()) {
        q36_iq2_fb(Q36_IQ2_FB_BATCH_OFF);
        q36_e1_iq2_record_matrices(2,a->S,O,0,E1_REASON_DISABLED,0,E1_REASON_NONE,0);
        return 0;
    }
    uint64_t gpu_completed_rows = 0;
    float *pair_outputs[2]={y1,y2};
    q36_e1_v2_begin_slices(2,a->S,O,pair_outputs,2,(uint64_t)a->S*O);
    for (int off = 0; off < a->S; off += 64) {
        int b = a->S - off < 64 ? a->S - off : 64;
        gq_act one = *a;
        one.S = b;
        one.q = a->q + (int64_t)off * a->I;
        one.d = a->d + (int64_t)off * (a->I / 32);
        const void *w[2] = { W1, W2 };
        float *y[2] = { y1 + (int64_t)off * O, y2 + (int64_t)off * O };
        if (!q36_iq2_xxs_metal_multi_w_raw(w, y, 2, &one, O)) {
            q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,0,
                                       E1_REASON_COMPLETION,gpu_completed_rows);
            return 0;
        }
        if (gpu_completed_rows <= UINT64_MAX - (uint64_t)b*(uint64_t)O*2)
            gpu_completed_rows += (uint64_t)b*(uint64_t)O*2;
        else {
            q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,0,
                                       E1_REASON_COMPLETION,0);
            return 0;
        }
    }
    q36_e1_iq2_record_matrices(2,a->S,O,1,E1_REASON_NONE,1,E1_REASON_NONE,0);
    return 1;
}
#endif

static void matmul_d(float *y, const float *x, QW *w, int S, int I, int O){
#ifdef COLI_QWEN_BATCH_TEST
    g_qwen_matmul_d_calls++;
#endif
    if (w->gq) {
#ifdef COLI_METAL
        /* Pin the registered mapping across both the Metal attempt and the CPU
         * fallback: unregister must not drain or grant free permission while
         * this owner lease is held. NULL when this weight is not registered. */
        ColiMetalOwnerHold *hold = w->gq_metal_len
            ? coli_metal_owner_hold(w->gq, w->gq_metal_len) : NULL;
        if (q36_iq2_xxs_metal_try(y,x,w->gq,w->gq_type,S,I,O,&w->iq2_metal)) {
            coli_metal_owner_release(hold);
            if (w->gs != 1.f) for (int o=0;o<O;o++) y[o] *= w->gs;
            if (w->gq_type == GQ_IQ2_XXS) q36_e1_v2_accept(y,(uint64_t)S*O);
            return;
        }
#endif
        if (w->gq_type == GQ_IQ2_XXS) q36_perf_iq2(0);
#ifdef COLI_QWEN_OWNER_TEST
        if (q36_test_before_cpu_fallback) q36_test_before_cpu_fallback();
#endif
#ifdef C30E_FIRST_DIVERGENCE
        if (getenv("C30E_ABORT_CPU_FALLBACK")) {
            q36_e1_iq2_report(); /* pending attempt must not appear as completed CPU */
            exit(77);
        }
#endif
#ifdef COLI_METAL
        if (S > 0 && O > 0) {
            float *outputs[1]={y};
            q36_e1_v2_cpu_scratch_write(outputs,1,(uint64_t)S*(uint64_t)O);
        }
#endif
        if (gq_matmul(y, x, w->gq, w->gq_type, S, I, O)) {
            fprintf(stderr, "qwen36: CPU fallback failed for GGUF type %s, S=%d I=%d O=%d; refusing result\n",
                    gq_type_name(w->gq_type),S,I,O);
            exit(1);
        }
#ifdef COLI_METAL
        if (w->gq_type == GQ_IQ2_XXS) q36_e1_iq2_cpu_done();
        coli_metal_owner_release(hold);   /* mapping spans Metal attempt + CPU fallback */
#endif
        if (w->gs != 1.f) for (int64_t i = 0; i < (int64_t)S * O; i++) y[i] *= w->gs;
        return;
    }
#ifdef COLI_VULKAN
    if (g_vk_ready && g_vk_dense && (w->q || w->q4 || w->w || w->h || w->vk_gone) && vk_dense_matmul(y, x, w, S, I, O)) return;
    /* the CPU needs a matrix the device holds alone (a lost device): read it back */
    if (w->vk_gone) q36_dho_reload((QW *)w);
#endif
    if (w->h) { matmul_h(y, x, w->h, S, I, O); return; }
    if (w->q || w->q4) {
        if (w->q4 || dense_idot_on()) {
            /* integer dot: the activation rows to int8 once, then the K1b
             * grouped kernel (int4 planar) or the per-row int8 kernel */
            int ng = I / 64;
            int8_t *xq = malloc((size_t)S * I);
            float *sx = malloc((size_t)S * sizeof(float));
            int32_t *xsg = w->q4 ? malloc((size_t)S * ng * sizeof(int32_t)) : NULL;
            if (xq && sx && (!w->q4 || xsg)) {
                for (int s = 0; s < S; s++)
                    sx[s] = dense_act_i8(x + (int64_t)s * I, I, xq + (int64_t)s * I, xsg ? xsg + (int64_t)s * ng : NULL);
                if (w->q4) matmul_i4p_grouped_idot(y, xq, sx, xsg, w->q4, w->sg, S, I, O, 64);
#ifdef IDOT_R16
                else if (w->q8r16) {   /* interleaved rows: 128 * each activation row's sum comes off */
                    int32_t xsum[64], *xs = S <= 64 ? xsum : malloc((size_t)S * sizeof(int32_t));
                    if (!xs) { fprintf(stderr, "OOM activation quantization\n"); exit(1); }
                    for (int s = 0; s < S; s++) { int32_t t = 0; const int8_t *r = xq + (int64_t)s * I; for (int i = 0; i < I; i++) t += r[i]; xs[s] = t; }
                    matmul_q_idot_r16(y, xq, sx, xs, w->q, w->sc, S, I, O);
                    if (xs != xsum) free(xs);
                }
#endif
                else       matmul_q_idot(y, xq, sx, w->q, w->sc, S, I, O);
                free(xq); free(sx); free(xsg);
                return;
            }
            free(xq); free(sx); free(xsg);      /* out of memory: the f32 path below */
            if (w->q8r16) { fprintf(stderr, "OOM activation quantization\n"); exit(1); }   /* the f32 kernels read rows */
            if (!w->q) { fprintf(stderr, "OOM in the int4 dense GEMV (no int8 copy to fall back on)\n"); exit(1); }
        }
        if (S > 1 && dense_batch_on())
            matmul_q_batch(y, x, w->q, w->sc, S, I, O);
        else
            for (int s = 0; s < S; s++) matmul_q(y+(int64_t)s*O, x+(int64_t)s*I, w->q, w->sc, I, O);
        return;
    }
    matmul(y, x, w->w, S, I, O);
}
/* The trunk's int8 rows interleaved by 16 for the CPU's kernel (idot.h matmul_q_idot_r16):
 * the same bytes and the same bits, a prompt's rows about twice as fast. In place, a group
 * of 16 rows at a time (a group's rows and its interleaved form are the same byte range).
 * Only matrices the integer path reads from q (no int4 or f16 copy), and only when no
 * device reads them: main() skips it under the CUDA tier or a Vulkan device. Q36_ILV16=0
 * keeps the rows, as COLI_DENSE_IDOT=0 does (its f32 kernels read rows). */
#ifdef IDOT_R16
static int q36_q8_interleave_one(QW *w) {
    if (!w->q || w->q8r16 || w->q4 || w->h || w->gq || w->O % 16 || w->I % 4) return 0;
    const int I = w->I;
    #pragma omp parallel
    {
        int8_t *t = malloc((size_t)16 * I);
        if (!t) { fprintf(stderr, "OOM trunk interleave\n"); exit(1); }
        #pragma omp for schedule(static)
        for (int g = 0; g < w->O / 16; g++) {
            int8_t *grp = w->q + (size_t)g * 16 * I;
            i8r16_pack(t, grp, 16, I); memcpy(grp, t, (size_t)16 * I);
        }
        free(t);
    }
    w->q8r16 = 1;
    return 1;
}
#endif
static void q36_trunk_q8_interleave(Model *m) {
    (void)m;
#ifdef IDOT_R16
    const char *e = getenv("Q36_ILV16"); if ((e && !strcmp(e, "0")) || !dense_idot_on()) return;
    double t0 = now_s();
    int n = q36_q8_interleave_one(&m->lm_head);
    for (int i = 0; i < m->c.n_layers; i++) {
        Layer *l = &m->L[i];
        QW *ws[] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->sh_g, &l->sh_u, &l->sh_d, &l->dn_qkv, &l->dn_z, &l->dn_out};
        for (size_t k = 0; k < sizeof ws / sizeof ws[0]; k++) n += q36_q8_interleave_one(ws[k]);
    }
    if (n) fprintf(stderr, "[qwen36] trunk: %d int8 matrices interleaved by 16 for the CPU in %.2fs (Q36_ILV16=0 keeps the rows)\n", n, now_s() - t0);
#endif
}
/* A dense matrix the tier placed in VRAM (handle+1 kept in the Layer, 0 = CPU):
 * a device matmul, or 0 and the caller runs matmul_d as before. The
 * tier turns a failing handle off itself, so the fallback is permanent. */
static inline int qtd_batch(int hp1, float *y, const float *x, int S, int I, int O){
    return hp1 > 0 && qt_dense_matmul_batch(hp1 - 1, y, x, S, I, O);
}
static inline int qtd(int hp1, float *y, const float *x, int I, int O){
    return hp1 > 0 && qt_dense_matmul(hp1 - 1, y, x, I, O);
}
/* Bytes of w's dense-i8 copy (int8 rows + per-row scales), 0 when there is
 * none (COLI_DENSE_I8=0): nothing to offer, the CPU path stands. */
/* A GGUF matrix on the CUDA device: the backend's block format 100 + its type, the file's
 * rows (back from the CPU's copy interleaved by 16), each padded to words there; 0 when the
 * backend does not take the type or the tensor carries a scale the kernels lack. */
#ifdef COLI_CUDA
int coli_cuda_block_elems(int fmt);
#endif
static int qdw_gq_fmt(const QW *w) {
#ifdef COLI_CUDA
    if (g_gguf && !w->gq && w->wf16 && w->w) {   /* F16, BF16: blocks of 32 of their 16 bits (q36_wf16_rows) */
        const int be = coli_cuda_block_elems(100 + w->wf16);
        return be > 0 && w->I % be == 0 && w->I % 32 == 0 ? 100 + w->wf16 : 0;
    }
    if (!g_gguf || !w->gq || w->gs != 1.f) return 0;
    const int r = gq_r16_base(w->gq_type), t = r >= 0 ? r : w->gq_type, be = coli_cuda_block_elems(100 + t);
    return be > 0 && w->I % be == 0 && w->I % 32 == 0 ? 100 + t : 0;
#else
    (void)w; return 0;
#endif
}
static size_t qdw_gq_bytes(const QW *w) {
    const int fmt = qdw_gq_fmt(w);
    return fmt ? (size_t)w->O * (((size_t)gq_row_bytes(fmt - 100, w->I) + 3) / 4 * 4) : 0;
}
/* the file's rows of a GGUF matrix of fmt: w->gq itself, or a copy un-interleaved into
 * *rows (free it after the upload); NULL when out of memory */
static const void *qdw_gq_rows(const QW *w, int fmt, uint8_t **rows) {
    *rows = NULL;
    if (!w->gq) return *rows = (uint8_t *)q36_wf16_rows(w);   /* F16, BF16 */
    if (gq_r16_base(w->gq_type) < 0) return w->gq;
    if (!(*rows = malloc((size_t)gq_row_bytes(fmt - 100, w->I) * w->O))) return NULL;
    gq_r16_unpack(w->gq_type, *rows, w->gq, w->O, w->I);
    return *rows;
}
static size_t qdw_bytes(const QW *w){
    return w->q ? (size_t)w->I * w->O + (size_t)w->O * sizeof(float) : qdw_gq_bytes(w);
}
/* Upload w's dense-i8 copy (a GGUF's: its blocks) to `dev`; handle+1, or 0 when it stays on the CPU. */
static int qdw_place(const QW *w, int dev){
    if (dev == QT_PLACE_CPU) return 0;
    if (!w->q) {
        const int fmt = qdw_gq_fmt(w);
        uint8_t *rows; const void *src = fmt ? qdw_gq_rows(w, fmt, &rows) : NULL;
        int h = src ? qt_dense_init_fmt(src, NULL, fmt, w->I, w->O, dev) : -1;
        if (src) free(rows);
        return h >= 0 ? h + 1 : 0;
    }
    int h = qt_dense_init(w->q, w->sc, w->I, w->O, dev);
    return h >= 0 ? h + 1 : 0;
}

/* rmsnorm over a row of length D (in-place capable: out may == x).
 * Qwen3_5MoeRMSNorm: out = (x * rsqrt(mean(x^2)+eps)) * (1.0 + weight). */
static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * (1.0f + w[i]);
}

/* Muse Spark's norms without a weight: x / rms(x) (the embedding, every attention head's
 * output, the attention branch), and "scale, then normalise": x * s / rms(x * s) (every
 * expert's output, the feed-forward branch). */
static void rmsnorm_plain(float *out, const float *x, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r;
}
static void rmsnorm_scaled(float *out, const float *x, const float *s, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) { double v = (double)x[i] * s[i]; ms += v * v; }
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * s[i] * r;
}
/* the residual after a branch: x += branch, or Muse Spark's gate x = alpha * x + beta * branch */
static void q36_residual(float *x, const float *br, const float *a, const float *b, int S, int D) {
    if (!a) { for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += br[j]; return; }
    for (int s = 0; s < S; s++) {
        float *xs = x + (int64_t)s*D; const float *bs = br + (int64_t)s*D;
        for (int d = 0; d < D; d++) xs[d] = a[d] * xs[d] + b[d] * bs[d];
    }
}
/* the logits as the model gives them: Muse Spark's times logit_scale and capped at
 * softcap * tanh(x / softcap); every other model's as lm_head leaves them */
static void q36_logits_out(const Cfg *c, float *lo, int64_t n) {
    if (!c->muse) return;
    const float sc = c->logit_scale, cap = c->softcap;
    #pragma omp parallel for schedule(static) if (n > 65536)
    for (int64_t i = 0; i < n; i++) lo[i] = cap > 0.f ? cap * tanhf(lo[i] * sc / cap) : lo[i] * sc;
}

static void softmax_row(float *x, int n) {
    float m = -1e30f; for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i]-m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* The router's scores over E experts, in place: the softmax of the Qwen checkpoints, or
 * Flint's sigmoid of each logit (scoring_func sigmoid). The top-k is taken from them and
 * renormalised to sum to one either way. */
static void router_probs(const Cfg *c, float *x, int n) {
    if (!c->router_sigmoid) { softmax_row(x, n); return; }
    const float sc = c->muse ? c->logit_scale : 1.f;   /* Muse Spark: the logits times logit_scale first */
    for (int i = 0; i < n; i++) x[i] = 1.f / (1.f + expf(-x[i] * sc));
}

/* A Flint dense layer: one MLP, no router, no routed experts. */
static inline int q36_dense_l(const Cfg *c, int layer) { return c->dense_layer && c->dense_layer[layer]; }

/* softplus(z) = log(1+exp(z)), stable for large z (HF GatedDeltaNet g_rule). */
static float softplus_f(float z) { return z > 20.f ? z : log1pf(expf(z)); }

/* ---------- loading ---------- */
static double req_num(jval *r, const char *k){
    jval *v=json_get(r,k);
    if(!v||v->t!=J_NUM){ fprintf(stderr,"config.json: missing or non-numeric \"%s\"\n",k); exit(1); }
    return v->num;
}
/* The tokens the model ends a turn with, as it declares them: config.json's and
 * generation_config.json's eos_token_id (a number or a list), a GGUF's
 * tokenizer.ggml.eog_token_ids, eos, eot and eom. serve_eos_ids adds them to the ones it
 * knows by name: Flint ends a turn with <|observation|> before a tool's answer, and with
 * <|user|>, and without them the engine wrote the tool's answer itself and went on. */
#define Q36_MAX_EOS 16
static int g_model_eos[Q36_MAX_EOS], g_n_model_eos;
static void model_eos_add(long id) {
    if (id < 0 || id > 0x7fffffff) return;
    for (int k = 0; k < g_n_model_eos; k++) if (g_model_eos[k] == (int)id) return;
    if (g_n_model_eos < Q36_MAX_EOS) g_model_eos[g_n_model_eos++] = (int)id;
}
static void model_eos_json(const jval *v) {
    if (!v) return;
    if (v->t == J_NUM) model_eos_add((long)v->num);
    else if (v->t == J_ARR)
        for (int k = 0; k < v->len; k++) if (v->kids[k] && v->kids[k]->t == J_NUM) model_eos_add((long)v->kids[k]->num);
}
/* generation_config.json beside config.json, when there is one */
static void model_eos_file(const char *snap, const char *name) {
    char path[2048]; snprintf(path, sizeof(path), "%s/%s", snap, name);
    FILE *f = fopen(path, "rb"); if (!f) return;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > (16L << 20)) { fclose(f); return; }
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return; }
    buf[n] = 0; fclose(f);
    char *arena = NULL; jval *r = json_parse(buf, &arena);
    if (r) model_eos_json(json_get(r, "eos_token_id"));
    free(buf); free(arena);
}
static void load_cfg(Cfg *c, const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    if(n<0 || n>(256L<<20)){ fprintf(stderr,"%s: config.json missing or larger than 256 MB\n",path); exit(1); }
    char *buf = malloc((size_t)n+1); if(!buf){ fprintf(stderr,"OOM reading %s\n",path); exit(1); }
    if(fread(buf,1,(size_t)n,f)!=(size_t)n){ fprintf(stderr,"%s: short read\n",path); exit(1); } buf[n]=0; fclose(f);
    char *arena=NULL; jval *r = json_parse(buf, &arena);
    c->hidden    = (int)req_num(r,"hidden_size");
    c->n_layers  = (int)req_num(r,"num_hidden_layers");
    c->vocab     = (int)req_num(r,"vocab_size");
    c->eps       = (float)req_num(r,"rms_norm_eps");
    jval *th = json_get(r,"rope_theta"); c->theta = th ? (float)th->num : 10000.f;
    model_eos_json(json_get(r,"eos_token_id"));
    /* A folder no colibri tool wrote has no qwen36_meta.json, and the defaults below are
     * Qwen3.6's: an attention layer in four, Gated DeltaNet between. Another layout then
     * stopped on a DeltaNet check that named nothing ("dn_vheads 0 / dn_kheads 0", #2321:
     * Flint's MLX build). Said here instead: an MLX checkpoint (config.json's
     * "quantization", group-affine weights packed in 32-bit words: the Apple Silicon
     * build) is no format qwen36 reads, and a layer_types the defaults do not follow
     * needs the converter. tools/make_qwen36_qpack_snap.py's views have the meta file. */
    {
        char meta[2048]; snprintf(meta, sizeof(meta), "%s/qwen36_meta.json", snap);
        FILE *mf = fopen(meta, "rb");
        if (mf) fclose(mf);
        else {
            jval *q = json_get(r, "quantization"), *mt = json_get(r, "model_type");
            const char *type = mt && mt->t == J_STR ? mt->str : "?";
            if ((q && q->t == J_OBJ) || json_get(r, "mlx_export")) {
                fprintf(stderr, "[cfg] %s: an MLX checkpoint (model_type %s: group-affine weights packed in 32-bit words, "
                                "the Apple Silicon build), which qwen36 does not read. Import a GGUF of the model "
                                "(coli import <file>.gguf) or convert its original weights (tools/convert_qwen36.py); "
                                "docs/qwen36.md -- refusing\n", snap, type);
                exit(1);
            }
            jval *lt = json_get(r, "layer_types");
            for (int i = 0; lt && lt->t == J_ARR && i < lt->len; i++) {
                const char *k = lt->kids[i]->t == J_STR ? lt->kids[i]->str : "";
                if (strcmp(k, i % 4 == 3 ? "full_attention" : "linear_attention")) {
                    fprintf(stderr, "[cfg] %s: no qwen36_meta.json, and config.json's layer_types (model_type %s, layer %d "
                                    "\"%s\") is not the Qwen3.6 layout the engine would assume. Convert the model with "
                                    "tools/convert_qwen36.py, or import a GGUF of it (coli import <file>.gguf); "
                                    "docs/qwen36.md -- refusing\n", snap, type, i, k);
                    exit(1);
                }
            }
        }
    }
    free(buf); free(arena);
    model_eos_file(snap, "generation_config.json");
    /* Phase-1 defaults; overridden by qwen36_meta.json in load_meta.
     * Clamped so a missing meta file can never produce a divide-by-zero. */
    c->q_heads = (c->hidden >= 16) ? (c->hidden / 16) : 1;
    if (c->q_heads < 1) c->q_heads = 1;
    c->kv_heads = c->q_heads / 8; if (c->kv_heads < 1) c->kv_heads = 1;
    c->head_dim = c->hidden / c->q_heads; if (c->head_dim < 1) c->head_dim = 1;
    c->k_head_dim = c->head_dim; c->v_head_dim = c->head_dim;
    c->q_head_dim = c->head_dim * 2;        /* includes attn_output_gate */
    c->o_in = c->q_heads * c->head_dim;
    c->rotary_dim = (c->head_dim >= 4) ? (c->head_dim / 4) : 2;
    if (c->rotary_dim % 2 != 0) c->rotary_dim += 1;
    c->rope_dim = c->head_dim;
    c->partial_rotary_factor = 0.25f;
    c->n_experts = 256; c->topk = 8; c->inter = 512; c->shared_inter = 512;
    c->n_group = 1; c->topk_group = 1; c->norm_topk = 1; c->has_qk_norm = 1; c->has_bias = 0;
    c->attn_output_gate = 1; c->n_active = 0; c->zero_centered_norms = 1;
    c->vis_depth = 0; c->image_token = -1;
    c->router_sigmoid = c->attn_sinks = c->window = c->dense_inter = 0;
    c->win_layer = c->nope_layer = c->dense_layer = NULL;
    c->muse = 0; c->ehid = c->hidden; c->post_eps = c->logit_scale = c->softcap = 0.f;
    c->mrope_section[0] = 11; c->mrope_section[1] = 11; c->mrope_section[2] = 10;
    if (c->n_layers <= 0 || c->n_layers > 512) { fprintf(stderr, "load_cfg: n_layers=%d out of range 1..512\n", c->n_layers); exit(1); }
    c->is_attn = calloc((size_t)c->n_layers, sizeof(uint8_t));
    for (int i = 0; i < c->n_layers; i++) c->is_attn[i] = (i % 4 == 3) ? 1 : 0;
}

/* Read qwen36_meta.json (emitted FLAT by convert_qwen36.py) to override the
 * Phase-1 defaults with the real model dimensions. The converter derives the
 * head dims from the actual weight shapes, so these are authoritative. Falls
 * back silently to the i%4==3 pattern and defaults if the file is absent. */

/* Every dimension the forward pass indexes with, checked once against the
 * buffers that actually exist. Both config.json and qwen36_meta.json ship
 * INSIDE the container, so a mismatched or hostile pair is a supply-chain
 * input, not a programmer error -- and the repo just spent six advisories
 * removing this bug class (unvalidated config -> heap OOB). Pattern follows
 * kimi_k3.c: one guarded expression per dimension, exit with a clear message.
 *
 * The fixed-size buffers below are the reason the ceilings are what they are;
 * raising one means raising the buffer with it:
 *   moe()      uint8_t keep[1024]        -> n_experts <= 1024
 *   moe()      int idx[256], val[256]    -> topk      <= 256
 *   deltanet() float kvl[512], dl[512]   -> dn_vdim   <= 512   (OpenMP region)
 */
#define CFG_NEED(cond, ...) do { if (!(cond)) {         fprintf(stderr, "[cfg] "); fprintf(stderr, __VA_ARGS__);         fprintf(stderr, " -- refusing\n"); exit(1); } } while (0)

static void validate_cfg(const Cfg *c, int n_layers_from_config) {
    CFG_NEED(c->n_layers > 0 && c->n_layers <= 512,
             "n_layers %d out of range 1..512", c->n_layers);
    /* A layer count that disagrees between the two files is a broken container:
     * is_attn was sized from config.json before meta could override n_layers. */
    CFG_NEED(c->n_layers == n_layers_from_config,
             "config.json says %d layers, qwen36_meta.json says %d",
             n_layers_from_config, c->n_layers);
    CFG_NEED(c->hidden > 0 && c->hidden <= 65536, "hidden %d out of range", c->hidden);
    CFG_NEED(c->vocab > 0, "vocab %d must be positive", c->vocab);
    if (c->n_experts == 0) {
        /* A dense checkpoint of the same family (Qwen3.5 / Qwen3.8 27B, #1757): the
         * layer's MLP is loaded as the shared expert, ungated, and nothing is routed. */
        CFG_NEED(c->topk == 0, "a dense model (num_experts 0) routes nothing, but topk is %d",
                 c->topk);
        CFG_NEED(c->shared_inter > 0, "dense MLP width %d must be positive", c->shared_inter);
    } else {
        CFG_NEED(c->n_experts > 0 && c->n_experts <= 1024,
                 "num_experts %d out of range 1..1024 (keep[] in moe())", c->n_experts);
        CFG_NEED(c->topk > 0 && c->topk <= 256,
                 "topk %d out of range 1..256 (idx[]/val[] in moe())", c->topk);
        CFG_NEED(c->topk <= c->n_experts, "topk %d exceeds num_experts %d",
                 c->topk, c->n_experts);
        /* shared_inter 0: no shared expert (Qwen3 MoE, qwen3_moe); Qwen3.5/3.6 carry one. */
        CFG_NEED(c->inter > 0 && c->shared_inter >= 0 && c->shared_inter <= 1 << 20,
                 "moe_inter %d must be positive and shared_inter %d in 0..1048576",
                 c->inter, c->shared_inter);
    }
    if (c->vis_depth) {
        CFG_NEED(c->vis_depth > 0 && c->vis_depth <= 64, "vision depth %d out of range", c->vis_depth);
        CFG_NEED(c->vis_hidden > 0 && c->vis_hidden <= 8192 && c->vis_heads > 0 &&
                 c->vis_hidden % c->vis_heads == 0, "vision hidden %d / heads %d", c->vis_hidden, c->vis_heads);
        CFG_NEED(c->vis_inter > 0 && c->vis_inter <= 65536, "vision inter %d", c->vis_inter);
        CFG_NEED(c->vis_patch > 0 && c->vis_patch <= 64 && c->vis_merge > 0 && c->vis_merge <= 8 &&
                 c->vis_temporal > 0 && c->vis_temporal <= 8 && c->vis_in_ch > 0 && c->vis_in_ch <= 8,
                 "vision patch %d merge %d temporal %d channels %d", c->vis_patch, c->vis_merge,
                 c->vis_temporal, c->vis_in_ch);
        if (c->vis_lfm3)
            CFG_NEED(c->vis_kv_heads > 0 && c->vis_heads % c->vis_kv_heads == 0 && (c->vis_hidden / c->vis_heads) % 4 == 0 &&
                     c->vis_proj_hidden > 0 && c->vis_proj_hidden <= 65536 && c->vis_eps > 0.f && c->vis_theta > 0.f,
                     "LFM3 vision: %d heads over %d key heads, projector %d, eps %g, theta %g", c->vis_heads,
                     c->vis_kv_heads, c->vis_proj_hidden, c->vis_eps, c->vis_theta);
        else
            CFG_NEED(c->vis_num_pos > 0 && c->vis_num_pos <= 65536, "vision positions %d", c->vis_num_pos);
        CFG_NEED(c->vis_out_hidden == c->hidden, "vision tower writes %d wide rows into a %d-wide model",
                 c->vis_out_hidden, c->hidden);
        CFG_NEED(c->image_token >= 0 && c->image_token < c->vocab, "image_token_id %d outside the vocabulary",
                 c->image_token);
        if (!c->vis_lfm3)   /* LFM3 keeps its text positions across a picture: no M-RoPE */
        CFG_NEED(c->mrope_section[0] >= 0 && c->mrope_section[1] >= 0 && c->mrope_section[2] >= 0 &&
                 2 * (c->mrope_section[0] + c->mrope_section[1] + c->mrope_section[2]) == c->rotary_dim,
                 "mrope_section %d+%d+%d does not cover rotary_dim %d", c->mrope_section[0],
                 c->mrope_section[1], c->mrope_section[2], c->rotary_dim);
    }
    CFG_NEED(c->q_heads > 0 && c->kv_heads > 0 && c->head_dim > 0,
             "attention dims q_heads=%d kv_heads=%d head_dim=%d must be positive",
             c->q_heads, c->kv_heads, c->head_dim);
    CFG_NEED(c->q_heads % c->kv_heads == 0,
             "q_heads %d is not a multiple of kv_heads %d (GQA grouping)",
             c->q_heads, c->kv_heads);
    CFG_NEED(c->k_head_dim > 0 && c->v_head_dim > 0 && c->q_head_dim > 0,
             "per-head dims must be positive");
    /* LFM3's conv layers: the ring of hidden channels, convk - 1 rows, and nothing else */
    if (c->lfm3 && c->n_active < c->n_layers)
        CFG_NEED(c->dn_convk >= 2 && c->dn_conv_dim == c->hidden && c->dn_vheads == 0,
                 "lfm3 conv layers: %d taps over %d channels (hidden %d)", c->dn_convk, c->dn_conv_dim, c->hidden);
    /* DeltaNet: every one of these indexes a buffer or divides. */
    else if (c->n_active < c->n_layers) {          /* at least one DeltaNet layer */
        CFG_NEED(c->dn_vheads > 0 && c->dn_kheads > 0,
                 "dn_vheads %d / dn_kheads %d must be positive (rep = vh / vk)",
                 c->dn_vheads, c->dn_kheads);
        CFG_NEED(c->dn_vheads % c->dn_kheads == 0,
                 "dn_vheads %d is not a multiple of dn_kheads %d",
                 c->dn_vheads, c->dn_kheads);
        CFG_NEED(c->dn_kdim > 0, "dn_kdim %d must be positive", c->dn_kdim);
        CFG_NEED(c->dn_vdim > 0 && c->dn_vdim <= 512,
                 "dn_vdim %d out of range 1..512 (kvl[]/dl[] in deltanet())",
                 c->dn_vdim);
        CFG_NEED(c->dn_convk >= 2, "dn_convk %d must be >= 2 (conv ring is convk-1)",
                 c->dn_convk);
        CFG_NEED(c->dn_conv_dim ==
                 2 * c->dn_kheads * c->dn_kdim + c->dn_vheads * c->dn_vdim,
                 "dn_conv_dim %d != 2*kheads*kdim + vheads*vdim (%d)",
                 c->dn_conv_dim,
                 2 * c->dn_kheads * c->dn_kdim + c->dn_vheads * c->dn_vdim);
    }
}

static void load_meta(Cfg *c, const char *snap) {
    /* is_attn was sized by load_cfg from config.json and is NOT resized here, so
     * every write below is bounded by this count, not by whatever the meta says. */
    const int is_attn_len = c->n_layers;
    char path[2048]; snprintf(path, sizeof(path), "%s/qwen36_meta.json", snap);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "[meta] %s not found; using i%%4==3 + defaults\n", path); return; }
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc((size_t)n+1); if(!buf){fclose(f);return;}
    if(fread(buf,1,(size_t)n,f)!=(size_t)n){ free(buf); fclose(f); return; } buf[n]=0; fclose(f);
    char *arena=NULL; jval *r = json_parse(buf, &arena);
    if (r && r->t == J_OBJ) {
        jval *v;
        #define G(name,field) if((v=json_get(r,name))&&v->t==J_NUM) c->field=(int)v->num
        G("hidden", hidden); G("n_layers", n_layers); G("n_active", n_active);
        G("q_heads", q_heads); G("kv_heads", kv_heads); G("head_dim", head_dim);
        G("q_head_dim", q_head_dim); G("k_head_dim", k_head_dim); G("v_head_dim", v_head_dim);
        G("o_in", o_in); G("rope_dim", rope_dim); G("qk_rope_head_dim", rope_dim);
        G("expert_gs", expert_gs);
        G("expert_down_bits", expert_down_bits); G("expert_down_gs", expert_down_gs);
        G("num_experts", n_experts); G("topk", topk);
        G("moe_inter", inter); G("shared_inter", shared_inter);
        G("n_group", n_group); G("topk_group", topk_group);
        G("dn_vheads", dn_vheads); G("dn_kheads", dn_kheads); G("dn_kdim", dn_kdim);
        G("dn_vdim", dn_vdim); G("dn_convk", dn_convk); G("dn_conv_dim", dn_conv_dim);
        #undef G
        /* validate_cfg makes exactly this check, and used to be the only one --
         * but it runs AFTER load_meta returns, one line too late to stop the
         * is_attn writes below. A container whose config.json said 4 layers and
         * whose meta said 8 therefore wrote past a 4-byte allocation before
         * anything refused it: ASan heap-buffer-overflow at the layer_types
         * loop, reached from an ordinary model directory. Refuse here, while
         * is_attn is still the only thing that has been sized. */
        CFG_NEED(c->n_layers == is_attn_len,
                 "config.json says %d layers, qwen36_meta.json says %d",
                 is_attn_len, c->n_layers);
        if((v=json_get(r,"partial_rotary_factor"))&&v->t==J_NUM) c->partial_rotary_factor=(float)v->num;
        if((v=json_get(r,"rope_theta"))&&v->t==J_NUM) c->theta=(float)v->num;
        if((v=json_get(r,"rms_eps"))&&v->t==J_NUM) c->eps=(float)v->num;
        if((v=json_get(r,"attn_output_gate"))&&v->t==J_BOOL) c->attn_output_gate=v->boolean;
        if((v=json_get(r,"norm_topk_prob"))&&v->t==J_BOOL) c->norm_topk=v->boolean;
        if((v=json_get(r,"zero_centered_norms"))&&v->t==J_BOOL) c->zero_centered_norms=v->boolean;
        if((v=json_get(r,"has_bias"))&&v->t==J_BOOL) c->has_bias=v->boolean;
        if((v=json_get(r,"has_qk_norm"))&&v->t==J_BOOL) c->has_qk_norm=v->boolean;
        /* LFM3 (the Cfg comment): layer_types "conv" are its short convolutions */
        if((v=json_get(r,"lfm3"))&&v->t==J_BOOL) c->lfm3=v->boolean;
        if((v=json_get(r,"rope_theta_swa"))&&v->t==J_NUM) c->theta_swa=(float)v->num;
        if((v=json_get(r,"rot_full"))&&v->t==J_NUM) c->rot_full=(int)v->num;
        if((v=json_get(r,"image_token_id"))&&v->t==J_NUM) c->image_token=(int)v->num;
        if((v=json_get(r,"mrope_section"))&&v->t==J_ARR&&v->len==3)
            for(int k=0;k<3;k++) if(v->kids[k]->t==J_NUM) c->mrope_section[k]=(int)v->kids[k]->num;
        {   /* the tower, written by the converter only when it copied the weights */
            jval *vv = json_get(r,"vision");
            if (vv && vv->t==J_OBJ) {
                jval *w;
                #define GV(name,field) if((w=json_get(vv,name))&&w->t==J_NUM) c->field=(int)w->num
                GV("depth",vis_depth); GV("hidden",vis_hidden); GV("heads",vis_heads);
                GV("inter",vis_inter); GV("patch",vis_patch); GV("merge",vis_merge);
                GV("temporal",vis_temporal); GV("in_ch",vis_in_ch);
                GV("out_hidden",vis_out_hidden); GV("num_pos",vis_num_pos);
                GV("kv_heads",vis_kv_heads); GV("proj_hidden",vis_proj_hidden);
                #undef GV
                if((w=json_get(vv,"kind"))&&w->t==J_STR&&!strcmp(w->str,"lfm3")) c->vis_lfm3=1;
                if((w=json_get(vv,"eps"))&&w->t==J_NUM) c->vis_eps=(float)w->num;
                if((w=json_get(vv,"theta"))&&w->t==J_NUM) c->vis_theta=(float)w->num;
                if((w=json_get(vv,"attn_layers"))&&w->t==J_ARR)
                    for(int k=0;k<w->len&&k<64;k++) if(w->kids[k]->t==J_NUM&&w->kids[k]->num!=0) c->vis_attn|=1ull<<k;
            }
        }
        /* derive rotary_dim from head_dim * partial_rotary_factor (HF formula) */
        if (c->partial_rotary_factor > 0.f)
            c->rotary_dim = (int)(c->head_dim * c->partial_rotary_factor + 0.5f);
        else
            c->rotary_dim = c->head_dim;
        if (c->rotary_dim < 2) c->rotary_dim = 2;
        if (c->rotary_dim % 2 != 0) c->rotary_dim += 1;
        if (c->rotary_dim > c->head_dim) c->rotary_dim = c->head_dim;
        /* rebuild is_attn from explicit layer_types if present */
        jval *lt = json_get(r,"layer_types");
        if (lt && lt->t==J_ARR) {
            for (int i=0;i<c->n_layers;i++) c->is_attn[i]=0;
            c->n_active=0;
            for (int i=0;i<lt->len && i<c->n_layers;i++){
                const char *s = (lt->kids[i]->t==J_STR)? lt->kids[i]->str : "";
                if (s && strcmp(s,"full_attention")==0) { c->is_attn[i]=1; c->n_active++; }
                if (s && strcmp(s,"sliding_attention")==0) {   /* Flint: attention over a window */
                    c->is_attn[i]=1; c->n_active++;
                    if (!c->win_layer) c->win_layer = calloc((size_t)is_attn_len, 1);
                    if (c->win_layer) c->win_layer[i] = 1;
                }
            }
        }
        if((v=json_get(r,"scoring_func"))&&v->t==J_STR) {
            if (!strcmp(v->str,"sigmoid")) c->router_sigmoid = 1;
            else CFG_NEED(!strcmp(v->str,"softmax"), "scoring_func %s: softmax or sigmoid", v->str);
        }
        if((v=json_get(r,"attn_sinks"))&&v->t==J_BOOL) c->attn_sinks=v->boolean;
        if((v=json_get(r,"sliding_window"))&&v->t==J_NUM) c->window=(int)v->num;
        if((v=json_get(r,"dense_inter"))&&v->t==J_NUM) c->dense_inter=(int)v->num;
        {   /* Flint's per-layer lists: indices into the layers, each checked */
            const char *keys[2] = {"no_rope_layers", "mlp_only_layers"};
            uint8_t **into[2] = {&c->nope_layer, &c->dense_layer};
            for (int k = 0; k < 2; k++) {
                jval *a = json_get(r, keys[k]);
                if (!a || a->t != J_ARR || a->len == 0) continue;
                *into[k] = calloc((size_t)is_attn_len, 1);
                if (!*into[k]) { fprintf(stderr, "OOM %s\n", keys[k]); exit(1); }
                for (int j = 0; j < a->len; j++) {
                    CFG_NEED(a->kids[j]->t == J_NUM && a->kids[j]->num >= 0 && a->kids[j]->num < is_attn_len,
                             "%s: entry %d is not a layer index below %d", keys[k], j, is_attn_len);
                    (*into[k])[(int)a->kids[j]->num] = 1;
                }
            }
        }
        CFG_NEED(!c->win_layer || c->window > 0, "sliding_attention layers need sliding_window > 0 (got %d)", c->window);
        CFG_NEED(!c->lfm3 || (c->rot_full >= 0 && c->rot_full <= c->head_dim / 2 && c->theta_swa > 0.f),
                 "lfm3: rot_full %d (0..%d) and rope_theta_swa %g", c->rot_full, c->head_dim / 2, c->theta_swa);
        CFG_NEED(!c->dense_layer || c->dense_inter > 0, "mlp_only_layers need dense_inter > 0 (got %d)", c->dense_inter);
    }
    free(buf); free(arena);
    fprintf(stderr, "[meta] loaded: q_heads=%d kv_heads=%d head_dim=%d q_head_dim=%d k_head_dim=%d v_head_dim=%d "
           "o_in=%d rotary_dim=%d n_experts=%d topk=%d inter=%d shared_inter=%d n_group=%d topk_group=%d "
           "attn_output_gate=%d n_active=%d\n",
           c->q_heads, c->kv_heads, c->head_dim, c->q_head_dim, c->k_head_dim, c->v_head_dim,
           c->o_in, c->rotary_dim, c->n_experts, c->topk, c->inter, c->shared_inter,
           c->n_group, c->topk_group, c->attn_output_gate, c->n_active);
    if (c->dn_vheads > 0)
        fprintf(stderr, "[meta] DeltaNet: vheads=%d kheads=%d kdim=%d vdim=%d convk=%d conv_dim=%d\n",
               c->dn_vheads, c->dn_kheads, c->dn_kdim, c->dn_vdim, c->dn_convk, c->dn_conv_dim);
}

/* Multimodal Qwen3.5/3.6 checkpoints (a Swiftlet qpack container's
 * model.safetensors included) store the text stack under a `language_model.`
 * prefix; the engine and the converter both speak unprefixed names.  Resolve
 * the plain name first so converted snapshots are untouched, then the
 * prefixed one; when neither exists return the CANONICAL name so the caller's
 * refusal names the tensor the engine actually wanted. */
#define QW_DENSE_NAME_MAX 288   /* 256-byte call-site buffers + the prefix */
static const char *dense_resolve(Model *m, const char *name,
                                 char *buf, size_t cap) {
    if (st_has(&m->S, name)) return name;
    snprintf(buf, cap, "language_model.%s", name);
    if (st_has(&m->S, buf)) return buf;
    return name;
}
static const gguf_tensor *gg_tensor(const char *name);   /* GGUF names, defined with the loader below */
static int dense_has(Model *m, const char *name) {
    if (g_gguf) return gg_tensor(name) != NULL;   /* GGUF names map through gg_tensor */
    char rn[QW_DENSE_NAME_MAX];
    return st_has(&m->S, dense_resolve(m, name, rn, sizeof rn));
}

/* Dense tensor stored as an MLX affine triple (packed U32 `.weight` + sibling
 * `.scales`/`.biases`, the layout Swiftlet writes into a qpack container's
 * model.safetensors): expand to f32 rows through the checked affine contract.
 * Every dimension is anchored to `want`, the CONFIG-implied element count the
 * forward pass will index with -- the same discipline as load_t_n below, so a
 * container whose packed geometry disagrees with config.json is a refusal,
 * never a plausible heap OOB.  bits (Q4/Q8) and the group size are DERIVED
 * from the shapes (logical input over packed words, logical input over scale
 * groups) rather than parsed from config quantization overrides: the file's
 * own byte layout is what the expansion must agree with, and the affine
 * validator re-checks the derived geometry against every buffer length. */
static float *load_t_affine(Model *m, const char *wname, int64_t want) {
    st_tensor *w = st_find(&m->S, wname);
    if (!w) { fprintf(stderr, "missing %s\n", wname); exit(1); }
    size_t wlen = strlen(wname);
    char sname[QW_DENSE_NAME_MAX], bname[QW_DENSE_NAME_MAX];
    if (wlen < 7 || strcmp(wname + wlen - 7, ".weight") != 0 ||
        wlen - 7 + sizeof(".scales") > sizeof(sname)) {
        fprintf(stderr, "%s: U32 tensor is not a `.weight` with room for "
                "`.scales`/`.biases` siblings -- refusing\n", wname); exit(1);
    }
    snprintf(sname, sizeof(sname), "%.*s.scales", (int)(wlen - 7), wname);
    snprintf(bname, sizeof(bname), "%.*s.biases", (int)(wlen - 7), wname);
    st_tensor *s = st_find(&m->S, sname), *b = st_find(&m->S, bname);
    if (!s || !b) {
        fprintf(stderr, "%s: affine `.scales`/`.biases` siblings are missing "
                "-- refusing\n", wname); exit(1);
    }
    ColiAffineScalarFormat sf;
    switch (s->dtype) {
        case 0: sf = COLI_AFFINE_SCALAR_BF16; break;
        case 1: sf = COLI_AFFINE_SCALAR_F16; break;
        case 2: sf = COLI_AFFINE_SCALAR_F32; break;
        default:
            fprintf(stderr, "%s: scales dtype %s is not BF16/F16/F32 -- "
                    "refusing\n", sname, st_dtype_name(s->dtype)); exit(1);
    }
    if (b->dtype != s->dtype || b->numel != s->numel) {
        fprintf(stderr, "%s: biases dtype/numel disagree with scales -- "
                "refusing\n", bname); exit(1);
    }
    int64_t packed = w->rank >= 2 ? w->shape[w->rank - 1] : 0;
    int64_t rows = packed > 0 ? w->numel / packed : 0;
    if (want <= 0 || rows <= 0 || w->numel != rows * packed ||
        want % rows != 0) {
        fprintf(stderr, "%s: packed shape does not divide the config-implied "
                "%lld elements -- refusing\n", wname, (long long)want); exit(1);
    }
    int64_t in = want / rows;
    int64_t per_word = packed > 0 && in % packed == 0 ? in / packed : 0;
    if (per_word != 8 && per_word != 4) {
        fprintf(stderr, "%s: %lld packed words for %lld logical columns is "
                "neither Q4 nor Q8 -- refusing\n",
                wname, (long long)packed, (long long)in); exit(1);
    }
    int64_t groups = s->numel % rows == 0 ? s->numel / rows : 0;
    int64_t gs = groups > 0 && in % groups == 0 ? in / groups : 0;
    if (gs <= 0) {
        fprintf(stderr, "%s: %lld scale groups do not tile %lld logical "
                "columns -- refusing\n",
                sname, (long long)groups, (long long)in); exit(1);
    }
    void *wraw = malloc((size_t)w->nbytes);
    void *sraw = malloc((size_t)s->nbytes);
    void *braw = malloc((size_t)b->nbytes);
    if (!wraw || !sraw || !braw) { fprintf(stderr, "OOM reading %s\n", wname); exit(1); }
    st_read_raw(&m->S, wname, wraw, 1);
    st_read_raw(&m->S, sname, sraw, 1);
    st_read_raw(&m->S, bname, braw, 1);
    ColiAffineQuantizedView view = {
        wraw, sraw, braw,
        (size_t)w->nbytes, (size_t)s->nbytes, (size_t)b->nbytes,
        (size_t)rows, (size_t)in, (size_t)gs,
        per_word == 8 ? COLI_AFFINE_MLX_Q4 : COLI_AFFINE_MLX_Q8, sf
    };
    float *p = falloc(want);
    ColiAffineStatus status = coli_affine_dequant_ref(&view, p);
    if (status != COLI_AFFINE_OK) {
        fprintf(stderr, "%s: affine expansion refused (%s)\n",
                wname, coli_affine_status_string(status)); exit(1);
    }
    free(wraw); free(sraw); free(braw);
    return p;
}

/* `want` is the element count the forward pass will index with. The container
 * is a file, not an invariant: this used to allocate whatever st_numel reported
 * while every read afterwards used CONFIG dims, so a short tensor was a plain
 * heap OOB read (embed is indexed as m->embed + ids[s]*D). The expert path
 * already refuses a wrong size; this is the same discipline for the dense set. */
/* GGUF mode: the llama.cpp name of a converter-named tensor (qwen35moe, qwen35).
 * NULL for a name the arch does not have. */
static const char *gg_name(const char *hf, char *out, size_t cap) {
    static const struct { const char *hf, *gg; } glob[] = {
        { "model.embed_tokens.weight", "token_embd.weight" },
        { "lm_head.weight", "output.weight" },
        { "model.norm.weight", "output_norm.weight" },
    };
    for (size_t i = 0; i < sizeof glob / sizeof *glob; i++)
        if (!strcmp(hf, glob[i].hf)) { snprintf(out, cap, "%s", glob[i].gg); return out; }
    static const struct { const char *hf, *gg; } lay[] = {
        { "input_layernorm.weight", "attn_norm.weight" },
        { "post_attention_layernorm.weight", "post_attention_norm.weight" },
        { "mlp.gate.weight", "ffn_gate_inp.weight" },
        { "mlp.gate.e_score_correction_bias", "exp_probs_b.bias" },
        { "self_attn.q_norm.weight", "attn_q_norm.weight" },
        { "self_attn.k_norm.weight", "attn_k_norm.weight" },
        { "self_attn.softmax_offset", "attn_sinks.weight" },   /* flint */
        /* muse-spark (names of this engine's own for the gates' folded alpha and beta) */
        { "self_attn.gate_proj.weight", "attn_gate.weight" },
        { "post_attention_residual_gate.alpha", "attn_resid_alpha.weight" },
        { "post_attention_residual_gate.beta", "attn_resid_beta.weight" },
        { "post_feedforward_residual_gate.alpha", "ffn_resid_alpha.weight" },
        { "post_feedforward_residual_gate.beta", "ffn_resid_beta.weight" },
        { "mlp.pre_expert_proj.weight", "ffn_latent_down.weight" },
        { "mlp.pre_expert_norm.weight", "ffn_pre_exp_norm.weight" },
        { "mlp.experts.post_expert_norm.weight", "ffn_post_exp_norm.weight" },
        { "mlp.post_expert_proj.weight", "ffn_latent_up.weight" },
        { "post_feedforward_layernorm.weight", "post_ffw_norm.weight" },
        { "mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight" },
        { "mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight" },
        { "mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight" },
        { "mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight" },
        { "mlp.gate_proj.weight", "ffn_gate.weight" },   /* qwen35: a dense model's MLP */
        { "mlp.up_proj.weight", "ffn_up.weight" },
        { "mlp.down_proj.weight", "ffn_down.weight" },
        { "self_attn.q_proj.weight", "attn_q.weight" },
        { "self_attn.k_proj.weight", "attn_k.weight" },
        { "self_attn.v_proj.weight", "attn_v.weight" },
        { "self_attn.o_proj.weight", "attn_output.weight" },
        { "linear_attn.in_proj_qkv.weight", "attn_qkv.weight" },
        { "linear_attn.in_proj_z.weight", "attn_gate.weight" },
        { "linear_attn.in_proj_b.weight", "ssm_beta.weight" },
        { "linear_attn.in_proj_a.weight", "ssm_alpha.weight" },
        { "linear_attn.conv1d.weight", "ssm_conv1d.weight" },
        /* the GGUF-native MTP head (unsloth "-MTP" exports): the engine's last block */
        { "nextn.eh_proj.weight", "nextn.eh_proj.weight" },
        { "nextn.enorm.weight", "nextn.enorm.weight" },
        { "nextn.hnorm.weight", "nextn.hnorm.weight" },
        { "nextn.shared_head_norm.weight", "nextn.shared_head_norm.weight" },
        { "linear_attn.dt_bias", "ssm_dt.bias" },
        { "linear_attn.A_log", "ssm_a" },
        { "linear_attn.norm.weight", "ssm_norm.weight" },
        { "linear_attn.out_proj.weight", "ssm_out.weight" },
        /* lfm3: the short conv and the norm after the conv or attention branch */
        { "conv.in_proj.weight", "shortconv.in_proj.weight" },
        { "conv.conv.weight", "shortconv.conv.weight" },
        { "conv.out_proj.weight", "shortconv.out_proj.weight" },
        { "post_operator_norm.weight", "post_attention_norm.weight" },
    };
    int L = -1, off = 0;
    if (sscanf(hf, "model.layers.%d.%n", &L, &off) != 1 || L < 0 || !off) return NULL;
    if (g_gguf_plain && !strcmp(hf + off, "post_attention_layernorm.weight")) { snprintf(out, cap, "blk.%d.ffn_norm.weight", L); return out; }
    for (size_t i = 0; i < sizeof lay / sizeof *lay; i++)
        if (!strcmp(hf + off, lay[i].hf)) { snprintf(out, cap, "blk.%d.%s", L, lay[i].gg); return out; }
    return NULL;
}
static const gguf_tensor *gg_tensor(const char *hf) {
    char nm[256]; const char *g = gg_name(hf, nm, sizeof nm);
    /* tied embeddings (the small dense models): no output.weight, the head reads token_embd */
    if (g && !strcmp(g, "output.weight") && !gguf_find(&g_gg, g)) g = "token_embd.weight";
    /* Ollama's converter names the DeltaNet's dt bias blk.N.ssm_dt (the same values) */
    if (g && !gguf_find(&g_gg, g)) { size_t L = strlen(g); if (L > 12 && !strcmp(g + L - 12, ".ssm_dt.bias")) { nm[L - 5] = 0; g = nm; } }
    return g ? gguf_mark(&g_gg, g) : NULL;
}
static int64_t gg_numel(const gguf_tensor *t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }
/* The optional "<name>.scale" companion of a weight: a global factor on the
 * product (NVFP4's weight_scale_2, and llama.cpp's generic per-tensor scale):
 * n values, one per tensor (n = 1) or one per expert. Returns them in out
 * (NULL-safe in GGUF_CHECK mode), 1 when present, 0 when absent. */
static int gg_scale(const gguf_tensor *w, int64_t n, float *out) {
    char nm[256]; size_t L = strlen(w->name);
    if (L < 8 || strcmp(w->name + L - 7, ".weight") || L + 1 > sizeof nm) return 0;
    snprintf(nm, sizeof nm, "%.*s.scale", (int)(L - 7), w->name);
    const gguf_tensor *t = gguf_mark(&g_gg, nm);
    if (!t) return 0;
    if (t->type != GQ_F32 || gg_numel(t) != n) { fprintf(stderr, "GGUF %s: expected %lld F32 values, found %lld of %s\n", nm, (long long)n, (long long)gg_numel(t), gq_type_name(t->type)); exit(1); }
    if (g_gguf_dry || !out) return 1;
    if (gguf_read(&g_gg, t, out, 0, n * 4)) { fprintf(stderr, "GGUF %s: read failed\n", nm); exit(1); }
    return 1;
}
/* st_has / st_read_f32 for either source. */
static int mt_has(Model *m, const char *name) { return g_gguf ? gg_tensor(name) != NULL : st_has(&m->S, name); }

static float *load_t_n(Model *m, const char *name, int64_t want) {
    if (g_gguf) {
        const gguf_tensor *t = gg_tensor(name);
        if (!t) { fprintf(stderr, "GGUF: missing %s\n", name); exit(1); }
        int64_t n = gg_numel(t);
        if (want > 0 && n != want) {
            fprintf(stderr, "GGUF %s: %lld elements, config implies %lld -- refusing\n", t->name, (long long)n, (long long)want); exit(1);
        }
        if (t->type != GQ_F32 && t->type != GQ_F16 && t->type != GQ_BF16 && !gq_blk_decoder(t->type)) {
            fprintf(stderr, "GGUF %s: type %s is not supported\n", t->name, gq_type_name(t->type)); exit(1);
        }
        float s1;
        int has_s = gg_scale(t, 1, &s1);
        if (g_gguf_dry) return NULL;
        float *p = falloc(n);
        if (gguf_read_f32(&g_gg, t, p)) { fprintf(stderr, "GGUF %s: read failed (type %s)\n", t->name, gq_type_name(t->type)); exit(1); }
        if (has_s) for (int64_t i = 0; i < n; i++) p[i] *= s1;
        return p;
    }
    char rn[QW_DENSE_NAME_MAX];
    const char *nm = dense_resolve(m, name, rn, sizeof rn);
    st_tensor *t = st_find(&m->S, nm);
    if (!t) { fprintf(stderr, "missing %s\n", name); exit(1); }
    if (t->dtype == 7) return load_t_affine(m, nm, want);
    int64_t n = t->numel;
    if (want > 0 && n != want) {
        fprintf(stderr, "%s: %lld elements, config implies %lld -- refusing\n",
                nm, (long long)n, (long long)want); exit(1);
    }
    float *p = falloc(n);
    st_read_f32(&m->S, nm, p, 0);
    return p;
}

/* The type a GGUF matrix of a ggml block type is held in for the CPU: its rows
 * interleaved by 16 (gq_r16_*, GQ_*_R16), the same bytes or a few percent more,
 * on an AVX2 or AVX-512 build, when the type has that form and the matrix whole
 * groups; else the file's rows. Q36_ILV16=0 keeps the file's rows, as GQ_EXACT=1
 * does. Only the CPU reads these copies: the Vulkan tier and the dense chain get
 * the file's rows back (vk_slot_src, vk_qw_tensor), CUDA takes no GGUF. */
static int q36_gq_held(int type, int rows, int cols) {
#ifdef COLI_METAL
    if (type==GQ_IQ2_XXS && q36_iq2_metal_enabled()) return type;
#endif
#ifdef GQ_R16_ON
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q36_ILV16"); on = !(e && !strcmp(e, "0")) && !gq_exact_mode(); }
    const int r = gq_r16_of(type);
    if (on && r >= 0 && rows % 16 == 0 && cols % GQ_TYPES[type].blck == 0) return r;
#else
    (void)rows; (void)cols;
#endif
    return type;
}
/* ---- canonical.qc: the INT8 dense matrices converted once (qwen36-canonical)
 * and read from the file at start instead of converted again. */
typedef struct { int count; QdfSpec *spec; char (*name)[QDF_NAME]; } QwenDenseList;
static void qwen_dense_list_free(QwenDenseList *l) {
    free(l->spec); free(l->name); memset(l, 0, sizeof(*l));
}
/* Every dense matrix model_init_range quantizes to INT8, with its shape and
 * under the same conditions: per layer the router (a model with routed
 * experts) and the shared expert or a dense model's MLP (when there is one),
 * then attention or DeltaNet projections; lm_head last. */
static int qwen_dense_list(const Cfg *c, QwenDenseList *l) {
    memset(l, 0, sizeof(*l));
    int max = 8 * c->n_layers + 1;
    l->spec = calloc((size_t)max, sizeof(*l->spec)); l->name = calloc((size_t)max, sizeof(*l->name));
    if (!l->spec || !l->name) { qwen_dense_list_free(l); return 0; }
    int qr = c->q_heads * c->q_head_dim, kr = c->kv_heads * c->k_head_dim, vr = c->kv_heads * c->v_head_dim;
    int vd = c->dn_vheads * c->dn_vdim;
    #define QDL_ADD(I_, O_, ...) do { char *nm = l->name[l->count]; snprintf(nm, QDF_NAME, __VA_ARGS__); \
        l->spec[l->count++] = (QdfSpec){nm, (I_), (O_)}; } while (0)
    for (int i = 0; i < c->n_layers; i++) {
        const int dense_l = c->dense_layer && c->dense_layer[i];   /* Flint: one MLP, no router */
        const char *shp = c->n_experts && !dense_l ? "mlp.shared_expert." : "mlp.";
        const int SI = dense_l ? c->dense_inter : c->shared_inter;
        if (c->n_experts && !dense_l) QDL_ADD(c->hidden, c->n_experts, "model.layers.%d.mlp.gate.weight", i);
        if (SI > 0) {
            QDL_ADD(c->hidden, SI, "model.layers.%d.%sgate_proj.weight", i, shp);
            QDL_ADD(c->hidden, SI, "model.layers.%d.%sup_proj.weight", i, shp);
            QDL_ADD(SI, c->hidden, "model.layers.%d.%sdown_proj.weight", i, shp);
        }
        if (c->is_attn[i]) {
            QDL_ADD(c->hidden, qr, "model.layers.%d.self_attn.q_proj.weight", i);
            QDL_ADD(c->hidden, kr, "model.layers.%d.self_attn.k_proj.weight", i);
            QDL_ADD(c->hidden, vr, "model.layers.%d.self_attn.v_proj.weight", i);
            QDL_ADD(c->o_in, c->hidden, "model.layers.%d.self_attn.o_proj.weight", i);
            if (c->lfm3) QDL_ADD(c->hidden, c->q_heads, "model.layers.%d.self_attn.gate_proj.weight", i);
        } else if (c->lfm3) {   /* LFM3's short conv */
            QDL_ADD(c->hidden, 3 * c->hidden, "model.layers.%d.conv.in_proj.weight", i);
            QDL_ADD(c->hidden, c->hidden, "model.layers.%d.conv.out_proj.weight", i);
        } else {
            QDL_ADD(c->hidden, c->dn_conv_dim, "model.layers.%d.linear_attn.in_proj_qkv.weight", i);
            QDL_ADD(c->hidden, vd, "model.layers.%d.linear_attn.in_proj_z.weight", i);
            QDL_ADD(vd, c->hidden, "model.layers.%d.linear_attn.out_proj.weight", i);
        }
    }
    QDL_ADD(c->hidden, c->vocab, "lm_head.weight");
    #undef QDL_ADD
    return 1;
}
/* The checkpoint tensor of a dense matrix: its name, or the name under the
 * language_model. prefix, as dense_resolve finds it. NULL: not there. */
static const st_tensor *qwen_dense_source(shards *S, const char *name) {
    const st_tensor *t = st_find(S, name);
    char rn[QW_DENSE_NAME_MAX];
    if (!t && snprintf(rn, sizeof rn, "language_model.%s", name) < (int)sizeof rn) t = st_find(S, rn);
    return t;
}
/* What canonical.qc is checked against: the matrix list, the quantizer, and
 * the first and last 128 bytes of every source matrix. A sample, not a
 * checksum: a fine-tune of the same shape changes it, an edit confined to the
 * middle of a matrix does not. 0: a source is missing. */
static uint64_t qwen_dense_fingerprint(shards *S, const QdfSpec *s, int n) {
    uint64_t h = qdf_hash(QDF_SEED, QDF_QUANTIZER, sizeof(QDF_QUANTIZER));
    for (int i = 0; i < n; i++) {
        const st_tensor *t = qwen_dense_source(S, s[i].name);
        if (!t || t->nbytes <= 0) return 0;
        unsigned char sample[256]; int64_t k = t->nbytes < 128 ? t->nbytes : 128;
        st_pread_full(t->fd, sample, k, t->off, "canonical.qc fingerprint");
        st_pread_full(t->fd, sample + k, k, t->off + t->nbytes - k, "canonical.qc fingerprint");
        int32_t shape[3] = {s[i].I, s[i].O, t->dtype};
        h = qdf_hash(h, s[i].name, strlen(s[i].name) + 1);
        h = qdf_hash(h, shape, sizeof shape);
        h = qdf_hash(h, sample, (size_t)(2 * k));
    }
    return h ? h : 1;
}
/* canonical.qc (QWEN_DENSE_CACHE, or beside the model). Only where every dense
 * matrix is the INT8 copy qw_quantize would make: the whole model, COLI_DENSE_BITS
 * 8, no COLI_KEEP_F32, and a run on the CPU (not COLI_CUDA=1 or COLI_VULKAN=1, which
 * place or upload the matrices their own way), outside the adapters. A file beside
 * the model that does not match it is set aside with the reason, and the matrices
 * are converted as without it; one named by QWEN_DENSE_CACHE stops the start. */
static void qwen_dense_file_open(Model *m, const char *snap, int full) {
    const char *path = getenv("QWEN_DENSE_CACHE");
    if (path && !*path) path = NULL;   /* empty: unset */
    char beside[1100]; struct stat st;
    int usable = full && dense_i8_on() && dense_bits() == 8 && !getenv("COLI_KEEP_F32") && !q36_waligned();
#ifdef COLI_CUDA
    { const char *cu = getenv("COLI_CUDA"); if (cu && *cu == '1') usable = 0; }
#endif
#if defined(COLI_SEGMENT_ADAPTER) || defined(COLI_EDGE_ADAPTER)
    usable = 0;
#endif
    if (!usable) {
        if (path) { fprintf(stderr, "[qwen-dense] QWEN_DENSE_CACHE needs the whole model in INT8 (COLI_DENSE_BITS=8, not COLI_DENSE_I8=0), without COLI_KEEP_F32, COLI_CUDA=1, COLI_VULKAN=1 or an adapter\n"); exit(1); }
        return;
    }
    int named = path != NULL;
    if (!path) {
        snprintf(beside, sizeof beside, "%s/canonical.qc", snap);
        if (stat(beside, &st)) return;
        path = beside;
    }
    QwenDenseList l; char error[1300]; double started = now_s();
    if (!qwen_dense_list(&m->c, &l)) { fprintf(stderr, "[qwen-dense] out of memory\n"); exit(1); }
    uint64_t fingerprint = qwen_dense_fingerprint(&m->S, l.spec, l.count);
    if (!fingerprint || !qdf_open(&m->dense_file, path, l.spec, l.count, fingerprint, error, sizeof error)) {
        if (!fingerprint) snprintf(error, sizeof error, "%s: a dense matrix of the model is missing", path);
        qwen_dense_list_free(&l);
        if (named) { fprintf(stderr, "[qwen-dense] %s\n", error); exit(1); }
        fprintf(stderr, "[qwen-dense] %s; converting the matrices at start instead\n", error);
        return;
    }
    fprintf(stderr, "[qwen-dense] %s: %d INT8 matrices (%zu bytes) checked in %.3f s, read instead of converted\n",
            path, l.count, m->dense_file.bytes, now_s() - started);
    qwen_dense_list_free(&l);
}
/* A matrix canonical.qc holds: its rows and scales copied out of the file.
 * The CPU reads every dense matrix at every token, so they live in ordinary
 * memory as after a conversion: file pages would be dropped by the expert
 * reads and read again at the next token (measured on an 8 GB M1 against dev
 * 01f32c06, a 64-token prompt and 8 generated tokens: with the matrices used
 * in place, prompt -5% and generation -29%, and 1.3 to 4.8 times the page
 * faults of one read of the file). */
static int qwen_dense_read(Model *m, const char *name, int I, int O, QW *out) {
    if (!m->dense_file.base) return 0;
    const int8_t *q; const float *sc;
    if (!qdf_find(&m->dense_file, name, I, O, &q, &sc)) {
        fprintf(stderr, "[qwen-dense] %s: not in canonical.qc\n", name); exit(1);
    }
    memset(out, 0, sizeof(*out));
    out->q = q36_walloc((size_t)O * I); out->sc = malloc((size_t)O * sizeof(float));
    if (!out->q || !out->sc) { fprintf(stderr, "OOM reading %s from canonical.qc\n", name); exit(1); }
    memcpy(out->q, q, (size_t)O * I); memcpy(out->sc, sc, (size_t)O * sizeof(float));
    out->I = I; out->O = O;
    return 1;
}

/* Dense matrix load, quantized to int8 (+ int4 planar per `tag`, see
 * dense_int4_wanted) DURING loading rather than in a separate pass over the
 * whole model afterward (see QW, above Layer): reads `name` (I*O elements,
 * same size discipline as load_t_n), and when `quantize` && COLI_DENSE_I8 is
 * on, quantizes it via qw_quantize and frees the f32 staging buffer right
 * away -- so at most one dense matrix's f32 copy is ever resident at a time,
 * not the whole model's. `quantize` is false for loaders that never ran
 * through the old post-hoc qdw_register pass either (the Segment/Edge
 * adapters build partial or auxiliary models straight off
 * model_init_range/load_t_n, never main()'s dense-i8 block) -- passing it
 * through keeps their f32-only behavior exactly as it was; `tag` is unused
 * on that path. */
/* A GGUF whose q and k rows are in the interleaved rotary order: within each head the rows of the
 * two halves interleaved (file row 2i + j = checkpoint row j * hd/2 + i), so that a rotation of
 * adjacent pairs is the checkpoint's of the two halves. Put back in the checkpoint's order at
 * load (rows are whole blocks: a byte copy), every kernel then rotates the halves as for every
 * other model. q36_gguf_rope_perm: 1 for such a file (muse-spark, Q36_GGUF_ROPE_PERM=0/1 sets it). */
static int g_q36_rope_perm = 0;
static int q36_rope_heads(const Model *m, const char *name) {
    if (!g_q36_rope_perm || !name) return 0;
    size_t L = strlen(name);
    if (L > 23 && !strcmp(name + L - 23, "self_attn.q_proj.weight")) return m->c.q_heads;
    if (L > 23 && !strcmp(name + L - 23, "self_attn.k_proj.weight")) return m->c.kv_heads;
    if (L > 23 && !strcmp(name + L - 23, "self_attn.q_norm.weight")) return 1;
    if (L > 23 && !strcmp(name + L - 23, "self_attn.k_norm.weight")) return 1;
    return 0;
}
static void q36_rope_unpermute(void *rows, size_t row_bytes, int heads, int hd) {
    if (heads <= 0 || hd < 2 || hd % 2) return;
    const int half = hd / 2;
    uint8_t *tmp = malloc(row_bytes * (size_t)hd), *base = (uint8_t *)rows;
    if (!tmp) { fprintf(stderr, "OOM un-permuting rotary rows\n"); exit(1); }
    for (int h = 0; h < heads; h++) {
        uint8_t *hb = base + (size_t)h * hd * row_bytes;
        memcpy(tmp, hb, row_bytes * (size_t)hd);
        for (int i = 0; i < half; i++) for (int j = 0; j < 2; j++)
            memcpy(hb + (size_t)(j * half + i) * row_bytes, tmp + (size_t)(2 * i + j) * row_bytes, row_bytes);
    }
    free(tmp);
}
static void load_tq(Model *m, const char *name, int I, int O, int quantize, const char *tag, QW *out) {
    if (g_gguf) {
        /* the matrix as the file stores it: rows along I, one ggml type */
        const gguf_tensor *t = gg_tensor(name);
        memset(out, 0, sizeof *out); out->I = I; out->O = O;
        if (!t) { fprintf(stderr, "GGUF: missing %s\n", name); exit(1); }
        if (t->ne[0] != I || gg_numel(t) != (int64_t)I * O) {
            fprintf(stderr, "GGUF %s: shape [%lld x %lld], config implies [%d x %d] -- refusing\n",
                    t->name, (long long)t->ne[0], (long long)(gg_numel(t) / t->ne[0]), I, O); exit(1);
        }
        const int rheads = q36_rope_heads(m, name) > 1 ? q36_rope_heads(m, name) : 0;
        if (t->type == GQ_F32 || t->type == GQ_F16 || t->type == GQ_BF16) {
            out->w = load_t_n(m, name, (int64_t)I * O);
            if (rheads && out->w) q36_rope_unpermute((void *)out->w, (size_t)I * sizeof(float), rheads, O / rheads);
            out->wf16 = t->type == GQ_F32 ? 0 : t->type;
            return;
        }
        if (!gq_blk_decoder(t->type)) { fprintf(stderr, "GGUF %s: type %s is not supported\n", t->name, gq_type_name(t->type)); exit(1); }
        if (!gg_scale(t, 1, &out->gs)) out->gs = 1.f;
        if (g_gguf_dry) { out->gq_type = t->type; return; }
#ifdef COLI_METAL
        if (t->type==GQ_IQ2_XXS)
            out->gq=q36_iq2_gq_alloc((size_t)t->nbytes,&out->gq_metal_len);
        else
#endif
            out->gq = malloc((size_t)t->nbytes);
        out->gq_type = t->type;
        if (!out->gq || gguf_read(&g_gg, t, out->gq, 0, t->nbytes)) { fprintf(stderr, "GGUF %s: read failed\n", t->name); exit(1); }
        if (rheads) q36_rope_unpermute(out->gq, (size_t)gq_row_bytes(t->type, I), rheads, O / rheads);
        const int ht = q36_gq_held(t->type, O, I);
        if (ht != t->type) {   /* interleaved by 16 for the CPU's kernels */
            const int64_t rb = gq_row_bytes(t->type, I), hb = gq_row_bytes(ht, I);
            uint8_t *h = malloc((size_t)(hb * O));
            if (!h) { fprintf(stderr, "OOM GGUF %s\n", t->name); exit(1); }
            #pragma omp parallel for schedule(static)
            for (int g = 0; g < O / 16; g++) gq_r16_pack(ht, h + (int64_t)g * 16 * hb, out->gq + (int64_t)g * 16 * rb, 16, I);
#ifdef COLI_METAL
            q36_iq2_gq_free(out->gq,out->gq_metal_len); out->gq_metal_len=0;
#else
            free(out->gq);
#endif
            out->gq = h; out->gq_type = ht;
        }
        /* C9: the GGUF lm_head also gets the int8 rows the checkpoint path makes
         * (qw_quantize's contract: one scale per row, amax/127, clamped to +/-
         * 127), decoded straight out of the gq blocks row by row so no f32
         * staging matrix ever exists. The idot kernels then read it as any
         * other dense matrix (measured: the head row's lm_head GEMV dominates
         * at ~19 ms of a 21 ms row on Q4_K), and the gq blocks are given back
         * (286 MB of Q4_K out, 508 MB of int8 in). Only the head: the routed
         * experts keep the file's slots (the zero-copy readers and 2-3 bit
         * types -- int8 would be 3-4x their RAM). The file's matrix scale rides
         * in the row scale: the int8 matmuls apply no gs of their own. This is
         * a requantization, not a bit copy: outputs are re-baselined against
         * it once, and COLI_DENSE_IDOT=0 reads the file's rows as always. */
        int wanti8 = tag && !strcmp(tag, "lmhead");
        if (!wanti8) { const char *te = getenv("Q36_TRUNK_I8");   /* C10: the trunk's GGUF dense joins the int8 idot regime by default (measured +30% on the M4); Q36_TRUNK_I8=0 keeps the file's blocks, e.g. where a device tier reads them */
                       wanti8 = !(te && te[0] == '0'); }
        if (dense_idot_on() && dense_bits() == 8 && wanti8 &&
            out->gq_type != GQ_IQ2_XXS && out->gq_type != GQ_IQ3_XXS) {
            const float gsf = out->gs;
            int8_t *q = q36_walloc((size_t)O * I);
            float *sc = malloc((size_t)O * sizeof(float));
            if (!q || !sc) { fprintf(stderr, "OOM GGUF %s int8 conversion\n", name); exit(1); }
            const int64_t rb = gq_row_bytes(out->gq_type, I);
            const int rt = out->gq_type; const uint8_t *src = out->gq;
            #pragma omp parallel
            {
                float *row = malloc((size_t)I * sizeof(float));
                if (!row) { fprintf(stderr, "OOM GGUF %s int8 conversion\n", name); exit(1); }
                #pragma omp for schedule(static)
                for (int o = 0; o < O; o++) {
                    if (gq_r16_base(rt) >= 0) gq_r16_dequant_row(rt, src, o, row, I);
                    else if (gq_dequant_row(rt, src + (int64_t)o * rb, row, I)) {
                        fprintf(stderr, "GGUF %s: dequantize to int8 failed\n", name); exit(1);
                    }
                    float am = 0.f;
                    for (int i = 0; i < I; i++) { float a = fabsf(row[i]); if (a > am) am = a; }
                    float s = am > 1e-12f ? am / 127.f : 1.f; sc[o] = s * gsf; float inv = 1.f / s;
                    int8_t *d = q + (int64_t)o * I;
                    for (int i = 0; i < I; i++) { int v = (int)lrintf(row[i] * inv); if (v > 127) v = 127; if (v < -127) v = -127; d[i] = (int8_t)v; }
                }
                free(row);
            }
            #ifdef COLI_METAL
            q36_iq2_gq_free(out->gq,out->gq_metal_len); out->gq_metal_len=0;
            #else
            free(out->gq);
            #endif
            out->gq = NULL; out->gq_type = 0; out->gs = 1.f;
            out->q = q; out->sc = sc;
        }
        return;
    }
    if (quantize && dense_i8_on() && qwen_dense_read(m, name, I, O, out)) return;
    float *p = load_t_n(m, name, (int64_t)I * O);
    out->w = p; out->q = NULL; out->sc = NULL; out->I = I; out->O = O;
    out->q4 = NULL; out->sg = NULL; out->ng = 0;
    out->vk = NULL; out->vk_off = 0; out->h = NULL;
    if (!quantize || !dense_i8_on()) return;
    if (dense_bits() == 16) {
        uint16_t *h = q36_walloc((size_t)I * O * sizeof(uint16_t));
        if (!h) { fprintf(stderr, "OOM keeping %s in f16\n", name); exit(1); }
        #pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < (int64_t)I * O; k++) h[k] = f32_to_f16_bits(p[k]);
        out->h = h;
        free(p); out->w = NULL;
        return;
    }
    qw_quantize(p, I, O, tag, out);
    if (getenv("COLI_KEEP_F32")) out->w = p; else { free(p); out->w = NULL; }
}
/* load_tq, and under COLI_VULKAN a note of what it read (name, tag, whether it was
 * quantized) for q36_dho_reload. Every resident dense matrix of the model loads here. */
static void load_tq_noted(Model *m, const char *name, int I, int O, int quantize, const char *tag, QW *out) {
    load_tq(m, name, I, O, quantize, tag, out);
#ifdef COLI_VULKAN
    out->vk_name = strdup(name); out->vk_tag = tag; out->vk_quant = quantize;
    out->vk_fmt = 0; out->vk_gone = 0;
    if (!out->vk_name) { fprintf(stderr, "OOM dense matrix name\n"); exit(1); }
#endif
}
#ifdef COLI_VULKAN
/* ---- dense weights on the device only (COLI_VK_DENSE_HOST) ------------------------
 * With the dense part on the device (the chain, or COLI_VK_DENSE), every resident
 * dense matrix goes up at start and its host copy (int8 rows, the int4 copy, f32 or f16) is
 * given back. The CPU then never multiplies by it, except after a lost device:
 * matmul_d first reads it back here, through load_tq with what it was loaded with
 * (the same quantization, so the same bytes), and keeps it from there on. What keeps
 * its host copy: the embedding (its rows are gathered on the CPU), the DeltaNet's
 * dn_a/dn_b and the shared expert's gate vector (the CPU's DeltaNet and shared expert
 * read them, and the chain uploads its own copies), norms, the vision tower, a matrix
 * the device refused, or rows it already imported in place. */
static Model *g_q36_dho_model;
static pthread_mutex_t g_q36_dho_mx = PTHREAD_MUTEX_INITIALIZER;
static size_t q36_dho_host_bytes(const QW *w) {
    size_t b = 0;
    if (w->q4) b += (size_t)w->O * (w->I / 2) + (size_t)w->O * (w->I / 64) * sizeof(float);
    if (w->q) b += (size_t)w->O * w->I + (size_t)w->O * sizeof(float);
    if (w->w) b += (size_t)w->O * w->I * sizeof(float);
    if (w->h) b += (size_t)w->O * w->I * sizeof(uint16_t);
    return b;
}
static void q36_dho_reload(QW *w) {
    pthread_mutex_lock(&g_q36_dho_mx);
    if (w->vk_gone) {
        Model *m = g_q36_dho_model;
        if (!m || !w->vk_name) { fprintf(stderr, "[VK] qwen36: a dense matrix the device held alone cannot be read back\n"); exit(1); }
        QW t; memset(&t, 0, sizeof t);
        load_tq(m, w->vk_name, w->I, w->O, w->vk_quant, w->vk_tag, &t);
        w->w = t.w; w->q = t.q; w->sc = t.sc; w->q4 = t.q4; w->sg = t.sg; w->ng = t.ng; w->h = t.h;
        w->vk_gone = 0;
        coli_vk_dense_host_reloaded(q36_dho_host_bytes(w));
    }
    pthread_mutex_unlock(&g_q36_dho_mx);
}
static void q36_dho_drop(QW *w, size_t *bytes, int *n) {
    if (!w->vk_name || w->vk_gone || w->vk_off || w->vk_imported || !(w->q || w->q4 || w->w || w->h)) return;
    const void *wq; const float *sc;
    int fmt = vk_qw_fmt(w, &wq, &sc);
    if (!vk_qw_tensor(w) || w->vk_imported) return;   /* refused or still read in place: keep its host pages */
    size_t b = q36_dho_host_bytes(w);
    free((void *)w->w); q36_wfree(w->q); free(w->sc); free(w->q4); free(w->sg); q36_wfree(w->h);
    w->h = NULL; w->w = NULL; w->q = NULL; w->sc = NULL; w->q4 = NULL; w->sg = NULL;
    w->vk_fmt = fmt; w->vk_gone = 1;
    coli_vk_dense_host_dropped(b);
    *bytes += b; (*n)++;
}
static void q36_dho_count(QW *w, size_t *bytes, int *n) {
    if (w->vk_name && !w->vk_off && !w->vk_imported && (w->q || w->q4 || w->w || w->h)) { *bytes += q36_dho_host_bytes(w); (*n)++; }
}
/* Every resident dense matrix: the head, then each layer's. */
static void q36_dho_each(Model *m, void (*f)(QW *, size_t *, int *), size_t *bytes, int *n) {
    f(&m->lm_head, bytes, n);
    for (int i = 0; i < m->c.n_layers; i++) {
        Layer *l = &m->L[i];
        QW *ws[] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->sh_g, &l->sh_u, &l->sh_d,
                    &l->dn_qkv, &l->dn_z, &l->dn_out};
        for (size_t k = 0; k < sizeof ws / sizeof ws[0]; k++) f(ws[k], bytes, n);
    }
}
#endif

/* ---------- vision (#1757) ----------
 * The weights are the checkpoint's own model.visual.*, copied by the converter,
 * read as f32 like every other small tensor here. */
static void q36_vis_linear(Model *m, Q38Linear *l, const char *stem, int out, int in) {
    char nm[256];
    snprintf(nm, sizeof nm, "model.visual.%s.weight", stem);
    l->w = load_t_n(m, nm, (int64_t)out * in);
    snprintf(nm, sizeof nm, "model.visual.%s.bias", stem);
    l->b = st_has(&m->S, nm) ? load_t_n(m, nm, out) : NULL;
    l->out = out; l->in = in;
}
static void q36_vis_norm(Model *m, Q38Norm *n, const char *stem, int width) {
    char nm[256];
    snprintf(nm, sizeof nm, "model.visual.%s.weight", stem); n->w = load_t_n(m, nm, width);
    snprintf(nm, sizeof nm, "model.visual.%s.bias", stem);   n->b = load_t_n(m, nm, width);
}
static void q36_load_lfm3_vision(Model *m);
static void q36_load_vision(Model *m) {
    Cfg *c = &m->c;
    if (!c->vis_depth) return;
    if (c->vis_lfm3) {
        if (!g_mmproj_open && !st_has(&m->S, "model.vision_tower.patchifier.weight")) {
            fprintf(stderr, "[qwen36] qwen36_meta.json describes a vision tower but the container has none; text only\n");
            c->vis_depth = 0; return;
        }
        q36_load_lfm3_vision(m);
        return;
    }
    if (!st_has(&m->S, "model.visual.pos_embed.weight")) {
        fprintf(stderr, "[qwen36] qwen36_meta.json describes a vision tower but the container has none; text only\n");
        c->vis_depth = 0; return;
    }
    Q38Vision *v = &m->vis;
    memset(v, 0, sizeof *v);
    v->depth = c->vis_depth; v->hidden = c->vis_hidden; v->heads = c->vis_heads;
    v->head_dim = c->vis_hidden / c->vis_heads; v->inter = c->vis_inter;
    v->patch = c->vis_patch; v->merge = c->vis_merge; v->temporal = c->vis_temporal;
    v->in_ch = c->vis_in_ch; v->out_hidden = c->vis_out_hidden;
    v->num_pos = c->vis_num_pos; v->side = (int)(sqrt((double)c->vis_num_pos) + 0.5);
    v->eps = 1e-6f;
    if (v->side * v->side != v->num_pos) {
        fprintf(stderr, "[qwen36] vision num_position_embeddings %d is not a square grid -- refusing\n", v->num_pos);
        exit(1);
    }
    q36_vis_linear(m, &v->patch_embed, "patch_embed.proj", v->hidden, v->in_ch * v->temporal * v->patch * v->patch);
    v->pos_embed = load_t_n(m, "model.visual.pos_embed.weight", (int64_t)v->num_pos * v->hidden);
    v->blocks = calloc((size_t)v->depth, sizeof(Q38VBlock));
    if (!v->blocks) { fprintf(stderr, "OOM vision blocks\n"); exit(1); }
    for (int i = 0; i < v->depth; i++) {
        char stem[96];
        snprintf(stem, sizeof stem, "blocks.%d.norm1", i);          q36_vis_norm(m, &v->blocks[i].norm1, stem, v->hidden);
        snprintf(stem, sizeof stem, "blocks.%d.norm2", i);          q36_vis_norm(m, &v->blocks[i].norm2, stem, v->hidden);
        snprintf(stem, sizeof stem, "blocks.%d.attn.qkv", i);       q36_vis_linear(m, &v->blocks[i].qkv, stem, 3 * v->hidden, v->hidden);
        snprintf(stem, sizeof stem, "blocks.%d.attn.proj", i);      q36_vis_linear(m, &v->blocks[i].proj, stem, v->hidden, v->hidden);
        snprintf(stem, sizeof stem, "blocks.%d.mlp.linear_fc1", i); q36_vis_linear(m, &v->blocks[i].fc1, stem, v->inter, v->hidden);
        snprintf(stem, sizeof stem, "blocks.%d.mlp.linear_fc2", i); q36_vis_linear(m, &v->blocks[i].fc2, stem, v->hidden, v->inter);
    }
    int wide = v->hidden * v->merge * v->merge;
    q36_vis_norm(m, &v->merger_norm, "merger.norm", v->hidden);
    q36_vis_linear(m, &v->merger_fc1, "merger.linear_fc1", wide, wide);
    q36_vis_linear(m, &v->merger_fc2, "merger.linear_fc2", v->out_hidden, wide);
    m->vis_ready = 1;
    fprintf(stderr, "[qwen36] vision tower: %d blocks, hidden %d, %d heads, patch %d, merge %d\n",
            v->depth, v->hidden, v->heads, v->patch, v->merge);
}

/* LFM3-VL's tower (lfm3_vision.h): from the container (model.vision_tower.*, the converter's
 * copy) or from a GGUF's mmproj file (v.*, mm.*: the patch embedding as one conv kernel per
 * frame, interleaved back into the patchifier's C x T x P x P inputs) */
static float *l3v_load(Model *m, const char *hf, const char *gg, int64_t want) {
    if (!g_mmproj_open) return load_t_n(m, hf, want);
    const gguf_tensor *t = gguf_mark(&g_mmproj, gg);
    if (!t) { fprintf(stderr, "mmproj: missing %s\n", gg); exit(1); }
    if (gg_numel(t) != want) { fprintf(stderr, "mmproj %s: %lld values, %lld expected\n", gg, (long long)gg_numel(t), (long long)want); exit(1); }
    float *p = falloc(want);
    if (gguf_read_f32(&g_mmproj, t, p)) { fprintf(stderr, "mmproj %s: read failed (type %s)\n", gg, gq_type_name(t->type)); exit(1); }
    return p;
}
static void q36_load_lfm3_vision(Model *m) {
    Cfg *c = &m->c;
    Lfm3Vision *v = &m->lvis;
    memset(v, 0, sizeof *v);
    v->depth = c->vis_depth; v->hidden = c->vis_hidden; v->heads = c->vis_heads; v->kv_heads = c->vis_kv_heads;
    v->head_dim = c->vis_hidden / c->vis_heads; v->inter = c->vis_inter; v->patch = c->vis_patch;
    v->merge = c->vis_merge; v->temporal = c->vis_temporal; v->in_ch = c->vis_in_ch;
    v->out_hidden = c->vis_out_hidden; v->proj_hidden = c->vis_proj_hidden;
    v->eps = c->vis_eps; v->proj_eps = 1e-6f; v->theta = c->vis_theta;
    const int D = v->hidden, F = v->inter, hd = v->head_dim, PP = v->patch * v->patch, PD = v->in_ch * v->temporal * PP;
    if (g_mmproj_open) {   /* one [D, C, P, P] kernel a frame: patchifier[o][c][t][p] = frame t's [o][c][p] */
        float *pw = falloc((int64_t)D * PD);
        for (int t = 0; t < v->temporal; t++) {
            char nm[64];
            if (t) snprintf(nm, sizeof nm, "v.patch_embd.weight.%d", t); else snprintf(nm, sizeof nm, "v.patch_embd.weight");
            float *f = l3v_load(m, NULL, nm, (int64_t)D * v->in_ch * PP);
            for (int o = 0; o < D; o++)
                for (int ch = 0; ch < v->in_ch; ch++)
                    memcpy(pw + (size_t)o * PD + ((size_t)ch * v->temporal + t) * PP, f + ((size_t)o * v->in_ch + ch) * PP, PP * sizeof(float));
            free(f);
        }
        v->patchifier = pw;
    } else v->patchifier = l3v_load(m, "model.vision_tower.patchifier.weight", NULL, (int64_t)D * PD);
    v->emb_norm = l3v_load(m, "model.vision_tower.embedding_norm.weight", "v.embedding_norm.weight", D);
    v->layers = calloc((size_t)v->depth, sizeof(L3VLayer));
    if (!v->layers) { fprintf(stderr, "OOM vision layers\n"); exit(1); }
    for (int i = 0; i < v->depth; i++) {
        L3VLayer *L = &v->layers[i];
        char h[160], g[96];
        #define L3V(dst, hfs, ggs, n) do { snprintf(h, sizeof h, "model.vision_tower.layers.%d.%s.weight", i, hfs); \
                                           snprintf(g, sizeof g, "v.blk.%d.%s.weight", i, ggs); dst = l3v_load(m, h, g, n); } while (0)
        L->attn = (int)((c->vis_attn >> i) & 1);
        L3V(L->op_norm, "operator_norm", "ln1", D);
        L3V(L->ffn_norm, "ffn_norm", "ln2", D);
        if (L->attn) {
            L3V(L->q, "self_attn.q_proj", "attn_q", (int64_t)v->heads * hd * D);
            L3V(L->k, "self_attn.k_proj", "attn_k", (int64_t)v->kv_heads * hd * D);
            L3V(L->v, "self_attn.v_proj", "attn_v", (int64_t)v->kv_heads * hd * D);
            L3V(L->o, "self_attn.out_proj", "attn_out", (int64_t)D * v->heads * hd);
            L3V(L->qn, "self_attn.q_layernorm", "attn_q_norm", hd);
            L3V(L->kn, "self_attn.k_layernorm", "attn_k_norm", hd);
        } else {
            L3V(L->in_proj, "conv.in_proj", "conv2d_in_proj", (int64_t)3 * D * D);
            L3V(L->spatial, "conv.spatial_conv", "conv2d_spatial", (int64_t)D * 9);
            L3V(L->out_proj, "conv.out_proj", "conv2d_out_proj", (int64_t)D * D);
        }
        L3V(L->w1, "feed_forward.w1", "ffn_gate", (int64_t)F * D);
        L3V(L->w3, "feed_forward.w3", "ffn_up", (int64_t)F * D);
        L3V(L->w2, "feed_forward.w2", "ffn_down", (int64_t)D * F);
        #undef L3V
    }
    const int W4 = D * v->merge * v->merge, P = v->proj_hidden;
    v->ln_w = l3v_load(m, "model.multi_modal_projector.layer_norm.weight", "mm.input_norm.weight", D);
    v->ln_b = l3v_load(m, "model.multi_modal_projector.layer_norm.bias", "mm.input_norm.bias", D);
    v->l1_w = l3v_load(m, "model.multi_modal_projector.linear_1.weight", "mm.0.weight", (int64_t)P * W4);
    v->l1_b = l3v_load(m, "model.multi_modal_projector.linear_1.bias", "mm.0.bias", P);
    v->l2_w = l3v_load(m, "model.multi_modal_projector.linear_2.weight", "mm.2.weight", (int64_t)v->out_hidden * P);
    v->l2_b = l3v_load(m, "model.multi_modal_projector.linear_2.bias", "mm.2.bias", v->out_hidden);
    m->vis_ready = 1;
    int na = 0; for (int i = 0; i < v->depth; i++) na += v->layers[i].attn;
    fprintf(stderr, "[qwen36] LFM3 vision tower%s: %d layers (%d attention, %d convolution), hidden %d, %d heads over %d, patch %d, merge %d\n",
            g_mmproj_open ? " (mmproj)" : "", v->depth, na, v->depth - na, D, v->heads, v->kv_heads, v->patch, v->merge);
}
/* an mmproj's shape (clip.vision.*) into the config: LFM3's tower, the layers with attention
 * those that carry attn_q. 0 when the file is not one. */
static int q36_mmproj_cfg(Cfg *c) {
    const gguf_ctx *g = &g_mmproj;
    const char *pt = gguf_get_str(g, "clip.vision.projector_type");
    if (!pt || strcmp(pt, "lfm3vl")) { fprintf(stderr, "[qwen36] mmproj projector %s: not LFM3's, text only\n", pt ? pt : "(none)"); return 0; }
    c->vis_lfm3 = 1;
    c->vis_depth = (int)gguf_get_int(g, "clip.vision.block_count", 0);
    c->vis_hidden = (int)gguf_get_int(g, "clip.vision.embedding_length", 0);
    c->vis_inter = (int)gguf_get_int(g, "clip.vision.feed_forward_length", 0);
    c->vis_heads = (int)gguf_get_int(g, "clip.vision.attention.head_count", 0);
    c->vis_kv_heads = (int)gguf_get_int(g, "clip.vision.attention.head_count_kv", c->vis_heads);
    c->vis_patch = (int)gguf_get_int(g, "clip.vision.patch_size", 16);
    c->vis_merge = (int)gguf_get_int(g, "clip.vision.spatial_merge_size", 2);
    c->vis_out_hidden = (int)gguf_get_int(g, "clip.vision.projection_dim", 0);
    c->vis_eps = (float)gguf_get_float(g, "clip.vision.attention.layer_norm_epsilon", 1e-5);
    c->vis_theta = 1e6f;   /* the checkpoint's rope_theta; the mmproj does not carry it */
    c->vis_in_ch = 3;
    c->vis_temporal = gguf_find(g, "v.patch_embd.weight.1") ? 2 : 1;
    const gguf_tensor *l1 = gguf_find(g, "mm.0.bias");
    c->vis_proj_hidden = l1 ? (int)l1->ne[0] : 0;
    c->vis_attn = 0;
    for (int i = 0; i < c->vis_depth && i < 64; i++) {
        char nm[64]; snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", i);
        if (gguf_find(g, nm)) c->vis_attn |= 1ull << i;
    }
    return c->vis_depth > 0;
}

static void q36_vision_detach(Model *m) {
    free(m->vis_rows); free(m->vis_map); free(m->mpos);
    m->vis_rows = NULL; m->vis_map = NULL; m->mpos = NULL;
    m->vis_rows_n = m->vis_map_len = m->mpos_len = m->rope_delta = 0;
}

/* Run the tower on one image and lay its rows and rope positions over the prompt
 * `ids` (absolute positions 0..n-1). One image per prompt: its placeholders must
 * be one contiguous run of exactly as many tokens as the merged grid gives.
 * Positions follow HF Qwen3_5Model.get_rope_index: text counts up on all three
 * axes; the image's token (row, col) sits at (start, start+row, start+col); the
 * text after it resumes at start + max(rows, cols); past the prompt every axis
 * is pos + rope_delta, rope_delta = max position + 1 - n. */
static int q36_vision_attach(Model *m, const float *patches, int grid_h, int grid_w,
                             const int *ids, int n) {
    Cfg *c = &m->c;
    if (!m->vis_ready || n <= 0) return -1;
    if (grid_h <= 0 || grid_w <= 0 || grid_h % c->vis_merge || grid_w % c->vis_merge) return -1;
    int lh = grid_h / c->vis_merge, lw = grid_w / c->vis_merge, tokens = lh * lw;
    int first = -1, slots = 0;
    for (int i = 0; i < n; i++) if (ids[i] == c->image_token) { if (first < 0) first = i; slots++; }
    if (slots != tokens || first < 0) {
        fprintf(stderr, "[qwen36] prompt has %d image placeholders but the grid gives %d tokens\n", slots, tokens);
        return -1;
    }
    for (int i = first; i < first + tokens; i++)
        if (ids[i] != c->image_token) {
            fprintf(stderr, "[qwen36] the image placeholders are not one contiguous run (one image per prompt)\n");
            return -1;
        }
    q36_vision_detach(m);
    if (c->vis_lfm3) {   /* LFM3: the picture's rows over its tokens, the text's positions unchanged */
        m->vis_rows = calloc((size_t)tokens * c->hidden, sizeof(float));
        m->vis_map = malloc((size_t)n * sizeof(int));
        if (!m->vis_rows || !m->vis_map) { q36_vision_detach(m); return -1; }
        double t0 = now_s();
        if (lfm3_vision_forward(&m->lvis, patches, grid_h, grid_w, m->vis_rows) != tokens) { q36_vision_detach(m); return -1; }
        fprintf(stderr, "[qwen36] picture: %d x %d patches, %d rows, the tower %.2f s\n", grid_h, grid_w, tokens, now_s() - t0);
        const char *dump = getenv("Q36_VIS_DUMP");   /* the picture's rows, raw f32, for a check against a reference */
        if (dump && *dump) { FILE *f = fopen(dump, "wb"); if (f) { fwrite(m->vis_rows, sizeof(float), (size_t)tokens * c->hidden, f); fclose(f); } }
        for (int i = 0; i < n; i++) m->vis_map[i] = i >= first && i < first + tokens ? i - first : -1;
        m->vis_rows_n = tokens; m->vis_map_len = n;
        return tokens;
    }
    m->vis_rows = calloc((size_t)tokens * c->hidden, sizeof(float));
    m->vis_map = malloc((size_t)n * sizeof(int));
    m->mpos = malloc((size_t)n * 3 * sizeof(int));
    if (!m->vis_rows || !m->vis_map || !m->mpos) { q36_vision_detach(m); return -1; }
    if (q38_vision_forward(&m->vis, patches, grid_h, grid_w, m->vis_rows) != tokens) { q36_vision_detach(m); return -1; }
    int cur = 0, maxpos = -1;
    for (int i = 0; i < n; i++) {
        int *pp = m->mpos + (size_t)i * 3;
        if (i >= first && i < first + tokens) {
            int k = i - first, start = cur;
            m->vis_map[i] = k;
            pp[0] = start; pp[1] = start + k / lw; pp[2] = start + k % lw;
            if (k == tokens - 1) cur = start + (lh > lw ? lh : lw);
        } else {
            m->vis_map[i] = -1;
            pp[0] = pp[1] = pp[2] = cur++;
        }
        for (int a = 0; a < 3; a++) if (pp[a] > maxpos) maxpos = pp[a];
    }
    m->vis_rows_n = tokens; m->vis_map_len = n; m->mpos_len = n;
    m->rope_delta = maxpos + 1 - n;
    return tokens;
}

/* Loader for the RMSNorm weights rmsnorm_row applies as (1 + w).  HF Qwen3.6
 * stores them zero-centered and the forward pass is written for that; an
 * MLX-derived container stores FULL gamma (mlx-lm materialises the +1 at
 * conversion -- measured on the production qpack container: input_layernorm
 * mean 1.03, q_norm mean 1.33, where the zero-centered forms centre on 0).
 * Feeding full gamma through (1 + w) doubles every normalised activation and
 * the model degenerates to noise, so the shift is undone HERE, at load, and
 * the forward pass keeps exactly one convention.  The DeltaNet gated norm is
 * full gamma in both dialects (its forward multiplies plain w) and must NOT
 * come through this loader. */
static float *load_norm_n(Model *m, const char *name, int64_t want) {
    float *w = load_t_n(m, name, want);
    if (!w) return NULL;   /* GGUF_CHECK=1: shapes checked, nothing read */
    if (g_gguf && q36_rope_heads(m, name) == 1) q36_rope_unpermute(w, sizeof(float), 1, (int)want);   /* a head's q/k norm, as its rows */
    if (!m->c.zero_centered_norms)
        for (int64_t i = 0; i < want; i++) w[i] -= 1.0f;
    return w;
}

/* Cfg from a qwen35moe GGUF: the same fields load_cfg + load_meta read from
 * config.json + qwen36_meta.json, and the tensor shapes checked against them. */
/* A GGUF's integer array element, whatever width it was written in */
static long q36_kv_arr_int(const gguf_kv *kv, uint64_t k) {
    switch (kv->atype) {
    case GGUF_T_U8:  return ((const uint8_t *)kv->arr)[k];
    case GGUF_T_I8:  return ((const int8_t *)kv->arr)[k];
    case GGUF_T_U16: return ((const uint16_t *)kv->arr)[k];
    case GGUF_T_I16: return ((const int16_t *)kv->arr)[k];
    case GGUF_T_U32: return (long)((const uint32_t *)kv->arr)[k];
    case GGUF_T_I32: return ((const int32_t *)kv->arr)[k];
    case GGUF_T_U64: return (long)((const uint64_t *)kv->arr)[k];
    case GGUF_T_I64: return (long)((const int64_t *)kv->arr)[k];
    default: return -1;
    }
}
static void gguf_model_eos(const gguf_ctx *g) {
    const gguf_kv *eog = gguf_get(g, "tokenizer.ggml.eog_token_ids");
    if (eog && eog->type == GGUF_T_ARRAY && eog->arr)
        for (uint64_t k = 0; k < eog->n; k++) model_eos_add(q36_kv_arr_int(eog, k));
    const char *keys[3] = { "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" };
    for (int k = 0; k < 3; k++) model_eos_add((long)gguf_get_int(g, keys[k], -1));
}
static void gguf_load_cfg(Cfg *c) {
    const gguf_ctx *g = &g_gg;
    gguf_model_eos(g);
    const char *arch = gguf_get_str(g, "general.architecture");
    const char *gtype = gguf_get_str(g, "general.type");
    if (!arch && ((gtype && !strcmp(gtype, "imatrix")) || gguf_get(g, "imatrix.datasets") || gguf_get(g, "imatrix.chunk_count"))) {
        fprintf(stderr, "this GGUF is an importance matrix (imatrix): calibration data for quantizing, not a model to run\n"); exit(1);
    }
    /* qwen35moe: Qwen3.5 / Qwen3.6 MoE; qwen35: the dense checkpoints of the same family
     * (Qwen3.5 0.8B to 27B, Qwen3.8 27B), their MLP run as the shared expert, ungated (#1757);
     * qwen3moe: Qwen3 MoE (Qwen3-30B-A3B, Qwen3-Coder), every layer attention, no output
     * gate, no shared expert, full rotary, plain RMSNorm (stored as is, so the 1 still comes off);
     * qwen3: the dense Qwen3 (0.6B to 32B), qwen3moe's layers with qwen35's dense MLP */
    /* flint: Flint (RecursiveSI/flint), qwen3moe's layer with a sink per head, sliding-window
     * layers, layers without RoPE, dense layers in front and sigmoid routing */
    /* muse-spark: Muse Spark (meta-models/Muse-Spark-Open), every layer attention, the
     * layer of the Cfg comment */
    /* lfm3: LFM3 (LiquidAI/LFM3-VL), dense, short convolutions and attention (the Cfg comment) */
    const int lfm3 = arch && !strcmp(arch, "lfm3");
    const int dense = arch && (!strcmp(arch, "qwen35") || !strcmp(arch, "qwen3") || lfm3);
    const int flint = arch && !strcmp(arch, "flint");
    const int muse = arch && !strcmp(arch, "muse-spark");
    const int plain = arch && (!strcmp(arch, "qwen3moe") || !strcmp(arch, "qwen3") || flint || muse);
    if (!arch || (strcmp(arch, "qwen35moe") && !dense && !plain)) {
        fprintf(stderr, "GGUF architecture '%s' is not one of qwen35moe (Qwen3.5 / 3.6 MoE), qwen35 (their dense models), "
                        "qwen3moe (Qwen3 MoE), qwen3 (dense Qwen3), flint, muse-spark or lfm3: this engine cannot run it\n", arch ? arch : "?"); exit(1);
    }
    g_gguf_plain = plain || lfm3;
    char key[128];
    #define GK(k) (snprintf(key, sizeof key, "%s.%s", arch, k), key)
    memset(c, 0, sizeof *c);
    int n_mtp = (int)gguf_get_int(g, GK("nextn_predict_layers"), 0);
    c->n_layers = (int)gguf_get_int(g, GK("block_count"), 0) - n_mtp;
    c->hidden   = (int)gguf_get_int(g, GK("embedding_length"), 0);
    c->q_heads  = (int)gguf_get_int(g, GK("attention.head_count"), 0);
    c->kv_heads = (int)gguf_get_int(g, GK("attention.head_count_kv"), 0);
    {   /* Ollama's converter writes it per layer (0 on the DeltaNet layers): the attention layers' value */
        const gguf_kv *kvh = gguf_get(g, GK("attention.head_count_kv"));
        if (kvh && kvh->type == GGUF_T_ARRAY && kvh->arr && (kvh->atype == GGUF_T_U32 || kvh->atype == GGUF_T_I32))
            for (uint64_t j = 0; j < kvh->n; j++) { int v = (int)((const int32_t *)kvh->arr)[j]; if (v > c->kv_heads) c->kv_heads = v; }
    }
    c->head_dim = (int)gguf_get_int(g, GK("attention.key_length"), c->q_heads > 0 ? c->hidden / c->q_heads : 0);
    c->k_head_dim = c->head_dim;
    c->v_head_dim = (int)gguf_get_int(g, GK("attention.value_length"), c->head_dim);
    c->n_experts = (int)gguf_get_int(g, GK("expert_count"), 0);
    c->topk      = (int)gguf_get_int(g, GK("expert_used_count"), 0);
    c->inter     = (int)gguf_get_int(g, GK("expert_feed_forward_length"), 0);
    c->shared_inter = (int)gguf_get_int(g, GK("expert_shared_feed_forward_length"), 0);
    c->theta = (float)gguf_get_float(g, GK("rope.freq_base"), 10000.0);
    c->eps   = (float)gguf_get_float(g, GK("attention.layer_norm_rms_epsilon"), 1e-6);
    int rope_n = (int)gguf_get_int(g, GK("rope.dimension_count"), c->head_dim / 4);
    const int rope_given = gguf_get(g, GK("rope.dimension_count")) != NULL;
    int interval = (int)gguf_get_int(g, GK("full_attention_interval"), 4);
    c->dn_kheads = (int)gguf_get_int(g, GK("ssm.group_count"), 0);
    c->dn_vheads = (int)gguf_get_int(g, GK("ssm.time_step_rank"), 0);
    c->dn_kdim   = (int)gguf_get_int(g, GK("ssm.state_size"), 0);
    int inner    = (int)gguf_get_int(g, GK("ssm.inner_size"), 0);
    c->dn_convk  = (int)gguf_get_int(g, GK("ssm.conv_kernel"), 0);
    if (dense) {   /* nothing routed: the MLP is feed_forward_length wide */
        c->n_experts = 0; c->topk = 0; c->inter = 0;
        c->shared_inter = (int)gguf_get_int(g, GK("feed_forward_length"), 0);
        CFG_NEED(c->shared_inter > 0, "GGUF %s.feed_forward_length %d", arch, c->shared_inter);
    }
    int flint_lead = 0;
    if (flint) {
        /* expert_gating_func 2: sigmoid; the first leading_dense_block_count layers carry one
         * MLP of feed_forward_length; sliding_window_pattern and rope_pattern by layer */
        CFG_NEED(gguf_get_int(g, GK("expert_gating_func"), 2) == 2, "GGUF flint.expert_gating_func %lld: only sigmoid (2)",
                 (long long)gguf_get_int(g, GK("expert_gating_func"), 2));
        c->router_sigmoid = 1;
        c->window = (int)gguf_get_int(g, GK("attention.sliding_window"), 0);
        flint_lead = (int)gguf_get_int(g, GK("leading_dense_block_count"), 0);
        c->dense_inter = (int)gguf_get_int(g, GK("feed_forward_length"), 0);
        CFG_NEED(!flint_lead || c->dense_inter > 0, "GGUF flint.feed_forward_length %d", c->dense_inter);
    }
    c->ehid = c->hidden;
    if (muse) {
        CFG_NEED(gguf_get_int(g, GK("expert_gating_func"), 2) == 2, "GGUF muse-spark.expert_gating_func %lld: only sigmoid (2)",
                 (long long)gguf_get_int(g, GK("expert_gating_func"), 2));
        const gguf_kv *nrm = gguf_get(g, GK("expert_weights_norm"));
        CFG_NEED(!nrm || (nrm->type == GGUF_T_BOOL && gguf_get_int(g, GK("expert_weights_norm"), 1)),
                 "GGUF muse-spark.expert_weights_norm: the top-k weights are renormalised");
        CFG_NEED(gguf_get_float(g, GK("expert_weights_scale"), 1.0) == 1.0, "GGUF muse-spark.expert_weights_scale %g: only 1",
                 gguf_get_float(g, GK("expert_weights_scale"), 1.0));
        c->muse = 1; c->router_sigmoid = 1;
        { const char *e = getenv("Q36_GGUF_ROPE_PERM"); g_q36_rope_perm = e && *e ? atoi(e) != 0 : 1; }
        c->window = (int)gguf_get_int(g, GK("attention.sliding_window"), 0);
        c->ehid = (int)gguf_get_int(g, GK("moe_latent_size"), 0);
        c->post_eps = (float)gguf_get_float(g, GK("post_norm_epsilon"), 1e-8);
        c->logit_scale = (float)gguf_get_float(g, GK("logit_scale"), 1.0);
        c->softcap = (float)gguf_get_float(g, GK("final_logit_softcapping"), 0.0);
        const double swa = gguf_get_float(g, GK("rope.freq_base_swa"), gguf_get_float(g, GK("rope.freq_base"), 10000.0));
        CFG_NEED(swa == gguf_get_float(g, GK("rope.freq_base"), 10000.0), "GGUF muse-spark.rope.freq_base_swa %g: one theta for every layer", swa);
        CFG_NEED(q36_eh(c) > 0 && c->window > 0 && c->post_eps > 0.f && c->logit_scale > 0.f && c->softcap >= 0.f,
                 "GGUF muse-spark: moe_latent_size %d, sliding_window %d, post_norm_epsilon %g, logit_scale %g, softcapping %g",
                 q36_eh(c), c->window, c->post_eps, c->logit_scale, c->softcap);
    }
    if (lfm3) {
        /* the conv's window rides on the DeltaNet layers' ring: hidden channels, l_cache taps */
        c->lfm3 = 1;
        c->dn_convk = (int)gguf_get_int(g, GK("shortconv.l_cache"), 0);
        c->dn_conv_dim = c->hidden; c->dn_vheads = c->dn_kheads = c->dn_kdim = c->dn_vdim = 0;
        c->window = (int)gguf_get_int(g, GK("attention.sliding_window"), 0);
        c->theta_swa = (float)gguf_get_float(g, GK("rope.freq_base_swa"), c->theta);
        CFG_NEED(c->dn_convk >= 2 && c->dn_convk <= 64 && c->window > 0,
                 "GGUF lfm3: shortconv.l_cache %d, sliding_window %d", c->dn_convk, c->window);
    }
    #undef GK
    CFG_NEED(c->n_layers > 0 && c->n_layers <= 512 && c->hidden > 0 && c->q_heads > 0 && c->head_dim > 0 && interval > 0,
             "GGUF metadata: layers %d hidden %d heads %d head_dim %d interval %d", c->n_layers, c->hidden, c->q_heads, c->head_dim, interval);
    if (plain) {   /* no DeltaNet: every layer attends; the rotary spans the head */
        if (!rope_given) rope_n = c->head_dim;
        interval = 1;
    } else if (lfm3) {   /* the layers' kinds come from their tensors, below */
        if (!rope_given) rope_n = c->head_dim;
    } else {
        CFG_NEED(c->dn_vheads > 0 && inner % c->dn_vheads == 0, "GGUF ssm.inner_size %d / time_step_rank %d", inner, c->dn_vheads);
        c->dn_vdim = inner / c->dn_vheads;
        c->dn_conv_dim = 2 * c->dn_kheads * c->dn_kdim + c->dn_vheads * c->dn_vdim;
    }
    c->n_group = 1; c->topk_group = 1; c->norm_topk = 1; c->attn_output_gate = !plain && !lfm3;
    c->partial_rotary_factor = (float)rope_n / (float)c->head_dim;
    c->rotary_dim = rope_n; c->rope_dim = rope_n;
    c->o_in = c->q_heads * c->head_dim;
    c->q_head_dim = plain || lfm3 ? c->head_dim : c->head_dim * 2;
    c->expert_gs = 0;
    const gguf_tensor *emb = gguf_find(g, "token_embd.weight");
    CFG_NEED(emb && emb->ne[0] == c->hidden, "GGUF token_embd.weight missing or not [hidden x vocab]");
    c->vocab = (int)emb->ne[1];
    c->is_attn = calloc((size_t)c->n_layers, 1);
    c->n_active = 0;
    char nm[96];
    for (int i = 0; i < c->n_layers; i++) {
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", i);
        const gguf_tensor *q = gguf_find(g, nm);
        c->is_attn[i] = q != NULL;
        if (lfm3) {   /* head_count_kv per layer: 0 on a conv layer */
            const gguf_kv *kvh = gguf_get(g, "lfm3.attention.head_count_kv");
            const long kv_i = kvh && kvh->type == GGUF_T_ARRAY && kvh->arr && (uint64_t)i < kvh->n ? q36_kv_arr_int(kvh, (uint64_t)i) : c->kv_heads;
            CFG_NEED((kv_i > 0) == c->is_attn[i] && (!kv_i || kv_i == c->kv_heads),
                     "GGUF lfm3 layer %d: head_count_kv %ld and its attention tensors disagree", i, kv_i);
        } else
        CFG_NEED(c->is_attn[i] == ((i + 1) % interval == 0), "GGUF layer %d: attention tensors disagree with full_attention_interval %d", i, interval);
        if (q) {
            c->n_active++;
            /* q_proj carries the output gate (qwen35moe, qwen35): 2 x head_dim per head */
            CFG_NEED(q->ne[0] == c->hidden && q->ne[1] == (int64_t)c->q_heads * c->q_head_dim, "GGUF %s: [%lld x %lld]", nm, (long long)q->ne[0], (long long)q->ne[1]);
        }
    }
    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", c->n_layers - 1);
    c->has_qk_norm = gguf_find(g, nm) != NULL;
    for (int i = 0; lfm3 && !c->has_qk_norm && i < c->n_layers; i++) {   /* its last layer is a conv */
        snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", i);
        c->has_qk_norm = c->is_attn[i] && gguf_find(g, nm) != NULL;
    }
    if (flint) {
        c->attn_sinks = gguf_find(g, "blk.0.attn_sinks.weight") != NULL;
        c->win_layer = calloc((size_t)c->n_layers, 1); c->nope_layer = calloc((size_t)c->n_layers, 1);
        c->dense_layer = calloc((size_t)c->n_layers, 1);
        if (!c->win_layer || !c->nope_layer || !c->dense_layer) { fprintf(stderr, "OOM flint layers\n"); exit(1); }
        const char *keys[2] = {"flint.attention.sliding_window_pattern", "flint.attention.rope_pattern"};
        for (int k = 0; k < 2; k++) {
            const gguf_kv *a = gguf_get(g, keys[k]);
            CFG_NEED(a && a->type == GGUF_T_ARRAY && a->atype == GGUF_T_BOOL && a->n == (uint64_t)c->n_layers,
                     "GGUF %s: a bool per layer (%d)", keys[k], c->n_layers);
            for (int i = 0; i < c->n_layers; i++) {
                const int on = ((const uint8_t *)a->arr)[i] != 0;
                if (k == 0) c->win_layer[i] = (uint8_t)on;
                else c->nope_layer[i] = (uint8_t)!on;   /* rope_pattern: 1 = the layer takes RoPE */
            }
        }
        CFG_NEED(c->window > 0, "GGUF flint.attention.sliding_window %d", c->window);
        CFG_NEED(flint_lead >= 0 && flint_lead <= c->n_layers, "GGUF flint.leading_dense_block_count %d", flint_lead);
        for (int i = 0; i < flint_lead; i++) c->dense_layer[i] = 1;
        int nwin = 0, nnope = 0;
        for (int i = 0; i < c->n_layers; i++) { nwin += c->win_layer[i]; nnope += c->nope_layer[i]; }
        fprintf(stderr, "[gguf] flint: %d sliding-window layers of %d rows, %d without RoPE, %d dense in front (MLP %d), "
                        "sigmoid routing, %s\n", nwin, c->window, nnope, flint_lead, c->dense_inter,
                c->attn_sinks ? "a sink per head" : "no sinks");
    }
    if (muse) {
        /* the sliding layers take RoPE, the full-attention ones none (layer_rope_theta 0 on
         * every full layer of the release; the GGUF keeps only the window's pattern) */
        c->win_layer = calloc((size_t)c->n_layers, 1); c->nope_layer = calloc((size_t)c->n_layers, 1);
        if (!c->win_layer || !c->nope_layer) { fprintf(stderr, "OOM muse layers\n"); exit(1); }
        const gguf_kv *a = gguf_get(g, "muse-spark.attention.sliding_window_pattern");
        CFG_NEED(a && a->type == GGUF_T_ARRAY && a->atype == GGUF_T_BOOL && a->n == (uint64_t)c->n_layers,
                 "GGUF muse-spark.attention.sliding_window_pattern: a bool per layer (%d)", c->n_layers);
        int nwin = 0;
        for (int i = 0; i < c->n_layers; i++) {
            c->win_layer[i] = ((const uint8_t *)a->arr)[i] != 0;
            c->nope_layer[i] = !c->win_layer[i];
            nwin += c->win_layer[i];
        }
        CFG_NEED(c->has_qk_norm && c->shared_inter == 0, "GGUF muse-spark: q/k norms and no shared expert");
        fprintf(stderr, "[gguf] muse-spark: %d sliding-window layers of %d rows, %d full without RoPE, experts at %d "
                        "between two projections, logits x %g capped at %g\n",
                nwin, c->window, c->n_layers - nwin, q36_eh(c), c->logit_scale, c->softcap);
    }
    if (lfm3) {
        /* sliding_window_pattern: 1 on a sliding layer (theta_swa, every frequency). The full
         * layers rotate the frequencies rope_freqs leaves at 1, a prefix; the others carry a
         * factor that divides them to nothing (1e30): HF's partial_rotary_factor, zero-tailed */
        c->win_layer = calloc((size_t)c->n_layers, 1);
        if (!c->win_layer) { fprintf(stderr, "OOM lfm3 layers\n"); exit(1); }
        const gguf_kv *a = gguf_get(g, "lfm3.attention.sliding_window_pattern");
        CFG_NEED(a && a->type == GGUF_T_ARRAY && a->atype == GGUF_T_BOOL && a->n == (uint64_t)c->n_layers,
                 "GGUF lfm3.attention.sliding_window_pattern: a bool per layer (%d)", c->n_layers);
        int nwin = 0;
        for (int i = 0; i < c->n_layers; i++) {
            c->win_layer[i] = ((const uint8_t *)a->arr)[i] != 0;
            CFG_NEED(!c->win_layer[i] || c->is_attn[i], "GGUF lfm3 layer %d: a sliding window on a conv layer", i);
            nwin += c->win_layer[i];
        }
        const int half = c->head_dim / 2;
        CFG_NEED(rope_n == c->head_dim, "GGUF lfm3.rope.dimension_count %d: the rotary spans the head (%d)", rope_n, c->head_dim);
        c->rot_full = half;
        const gguf_tensor *rf = gguf_mark(g, "rope_freqs.weight");
        if (rf) {
            CFG_NEED(gg_numel(rf) == half, "GGUF rope_freqs.weight: %lld factors for %d frequencies", (long long)gg_numel(rf), half);
            float *f = g_gguf_dry ? NULL : falloc(half);
            if (f) {
                if (gguf_read_f32(g, rf, f)) { fprintf(stderr, "GGUF rope_freqs.weight: read failed\n"); exit(1); }
                int k = 0; while (k < half && f[k] == 1.f) k++;
                for (int j = k; j < half; j++)
                    CFG_NEED(f[j] >= 1e20f, "GGUF rope_freqs.weight[%d] = %g: only a prefix of 1 and the rest unrotated", j, f[j]);
                c->rot_full = k; free(f);
            }
        }
        fprintf(stderr, "[gguf] lfm3: %d layers (%d attention, %d of them sliding over %d rows), hidden %d, MLP %d, vocab %d, "
                        "conv %d taps, full layers rotate %d of %d frequencies (theta %g), sliding all (theta %g)\n",
                c->n_layers, c->n_active, nwin, c->window, c->hidden, c->shared_inter, c->vocab, c->dn_convk,
                c->rot_full, half, c->theta, c->theta_swa);
    }
    snprintf(nm, sizeof nm, "blk.0.exp_probs_b.bias");
    c->has_bias = gguf_find(g, nm) != NULL;
    if (lfm3) {
        if (g_mmproj_open && q36_mmproj_cfg(c)) {   /* the picture's placeholder, by its piece */
            const gguf_kv *tk = gguf_get(g, "tokenizer.ggml.tokens");
            for (uint64_t i = 0; tk && tk->type == GGUF_T_ARRAY && tk->atype == GGUF_T_STRING && i < tk->n; i++)
                if (tk->strs[i] && !strcmp(tk->strs[i], "<|image|>")) { c->image_token = (int)i; break; }
            if (c->image_token < 0) { fprintf(stderr, "[gguf] lfm3: an mmproj but no <|image|> token; text only\n"); c->vis_depth = 0; }
        }
    }
    else if (plain && dense)
        fprintf(stderr, "[gguf] qwen3 (dense): %d layers (all attention), hidden %d, MLP %d, vocab %d\n",
                c->n_layers, c->hidden, c->shared_inter, c->vocab);
    else if (plain)
        fprintf(stderr, "[gguf] %s: %d layers (all attention), hidden %d, %d experts top-%d, inter %d, vocab %d\n",
                muse ? "muse-spark" : flint ? "flint" : "qwen3moe", c->n_layers, c->hidden, c->n_experts, c->topk, c->inter, c->vocab);
    else if (dense)
        fprintf(stderr, "[gguf] qwen35 (dense): %d layers (%d attention), hidden %d, MLP %d, vocab %d, DeltaNet v/k heads %d/%d\n",
                c->n_layers, c->n_active, c->hidden, c->shared_inter, c->vocab, c->dn_vheads, c->dn_kheads);
    else
        fprintf(stderr, "[gguf] qwen35moe: %d layers (%d attention), hidden %d, %d experts top-%d, inter %d, vocab %d, DeltaNet v/k heads %d/%d\n",
                c->n_layers, c->n_active, c->hidden, c->n_experts, c->topk, c->inter, c->vocab, c->dn_vheads, c->dn_kheads);
}

/* blk.L.ffn_{gate,up,down}_exps.scale: one factor per expert, by name so the
 * packed container (which keeps them as separate tensors) finds them too. */
static void gguf_expert_scales(Model *m, int L) {
    Cfg *c = &m->c; GqExp *x = &m->gqx[L]; float **dst[3] = { &x->sg, &x->su, &x->sd };
    const char *kind[3] = { "gate", "up", "down" };
    for (int k = 0; k < 3; k++) {
        char nm[96]; snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", L, kind[k]);
        gguf_tensor fake; memset(&fake, 0, sizeof fake); fake.name = nm;
        float *v = g_gguf_dry ? NULL : falloc(c->n_experts);
        if (gg_scale(&fake, c->n_experts, v)) *dst[k] = v; else { free(v); *dst[k] = NULL; }
    }
}

/* Layer x's experts as a slot holds them (q36_gq_held) and the slot size that needs. */
static void gguf_expert_held(Model *m, GqExp *x) {
    const int D = q36_eh(&m->c), I = m->c.inter;
    x->hg = q36_gq_held(x->tg, I, D); x->hu = q36_gq_held(x->tu, I, D); x->hd = q36_gq_held(x->td, D, I);
    x->hb_g = x->hg == x->tg ? x->eb_g : gq_row_bytes(x->hg, D) * I;
    x->hb_u = x->hu == x->tu ? x->eb_u : gq_row_bytes(x->hu, D) * I;
    x->hb_d = x->hd == x->td ? x->eb_d : gq_row_bytes(x->hd, I) * D;
    const int64_t tot = x->hb_g + x->hb_u + x->hb_d;
    if (tot > m->gqe_max) m->gqe_max = tot;
}
static int gguf_expert_ilv(const GqExp *x) { return x->hg != x->tg || x->hu != x->tu || x->hd != x->td; }
/* The CUDA expert tier takes a GGUF's experts as the file has them: the RAM slots then hold the
 * file's rows too, not the rows interleaved by 16. The tier reads them in place (an interleaved
 * slot unpacked each into a second buffer of its own: Flint UD-Q3_K_XL, an 18.5 GB file, took
 * 30.6 GB of RSS), the host pool copies a prompt chunk's experts from them to the device, and
 * the CPU computes its experts eight rows at a time (gq_rows_f8). Before any slot is filled. */
static void gguf_hold_file_rows(Model *m) {
    for (int i = 0; i < m->c.n_layers; i++) {
        GqExp *x = &m->gqx[i];
        x->hg = x->tg; x->hu = x->tu; x->hd = x->td;
        x->hb_g = x->eb_g; x->hb_u = x->eb_u; x->hb_d = x->eb_d;
    }
}

/* C3 (ledger): zero-copy GGUF experts. One read-only mmap per shard (the
 * st.h/qwen36_dense_file.h precedent), then a slot points straight into the
 * file's bytes -- no per-expert preads and no per-slot copy of the expert
 * matrices. The OS page cache becomes the expert cache: an eviction drops
 * only the slot's index, the file's pages stay. Q36_GQ_ZC=0 keeps the
 * copying expert_fetch path; Q36_ZC_VERBOSE=1 prints the mapping. */
static int g_zc_nfiles;
static int g_zc = -1;
static compat_ro_map g_zc_map[64];
static const uint8_t *g_zc_base[64];
static size_t g_zc_size[64];
#ifdef _WIN32
#define ZC_MADV(addr, len, advice) ((void)0)
#else
#include <sys/mman.h>   /* madvise on the file's views (C3): the kernel mirrors expert_fetch to the page cache */
#define ZC_MADV(addr, len, advice) madvise((void *)(addr), (size_t)(len), (advice))
#endif
static void gguf_zc_init(void) {
    if (g_zc >= 0) return;
    const char *e = getenv("Q36_GQ_ZC");
    int on = e && *e ? atoi(e) != 0 : 1;
    if (on && (g_gg.n_files < 1 || g_gg.n_files > (int)(sizeof g_zc_map / sizeof *g_zc_map))) on = 0;
    if (on) {
        g_zc_nfiles = g_gg.n_files;
        for (int i = 0; i < g_gg.n_files; i++) {
            const void *data = NULL;
            int64_t sz = (int64_t)lseek(g_gg.fds[i], 0, SEEK_END);
            if (sz <= 0 || sz > (int64_t)0x7ffffffffffLL ||
                compat_map_readonly(g_gg.fds[i], 0, (size_t)sz, &g_zc_map[i], &data)) {
                for (int j=0; j<i; j++) {
                    compat_unmap_readonly(&g_zc_map[j]);
                    g_zc_base[j]=NULL; g_zc_size[j]=0;
                }
                g_zc_nfiles=0;
                on = 0; break;
            }
            g_zc_base[i] = (const uint8_t *)data;
            g_zc_size[i] = (size_t)sz;
            ZC_MADV(data, (size_t)sz, MADV_RANDOM);   /* C3: per-expert access is scattered; no readahead, WILLNEED does the fetching */
        }
        if (on && getenv("Q36_ZC_VERBOSE"))
            fprintf(stderr, "[gguf] zero-copy expert reads: %d shard(s) mapped read-only\n", g_zc_nfiles);
    }
    g_zc = on;
}

#ifdef COLI_METAL
/* C30e D1: bounded, page-aligned registration of the zero-copy gate/up shard
 * ranges. The whole shard cannot be one MTLBuffer (it is larger than this
 * device's maxBufferLength), so each tensor is split only at a 16 KiB-aligned
 * EXPERTS boundary: a dispatch resolves one expert's whole matrix, and a split
 * inside one would make `resolve` refuse it. Every step is checked; any refusal
 * disables the expert GPU path loudly instead of falling back per call. */

/* Largest expert boundary <= stop, > cur, and 16 KiB aligned. */
static uint64_t q36_iq2_aligned_boundary(uint64_t t_off, int64_t eb,
                                         uint64_t cur, uint64_t stop, uint64_t page) {
    if (eb <= 0 || stop < t_off) return 0;
    const uint64_t e = (uint64_t)eb;
    const uint64_t nmax = (stop - t_off) / e;
    if (!nmax) return 0;
    uint64_t a = e, b = page;             /* gcd(e, page) */
    while (b) { uint64_t r = a % b; a = b; b = r; }
    if (!a || (t_off % a)) return 0;
    const uint64_t period = page / a;     /* experts between aligned boundaries */
    uint64_t n0 = 0;
    for (uint64_t n = 0; n < period; n++)
        if (((t_off + n * e) % page) == 0) { n0 = n; break; }
    if (n0 >= period || nmax < n0) return 0;
    const uint64_t n = n0 + ((nmax - n0) / period) * period;
    if (!n) return 0;
    const uint64_t ab = t_off + n * e;
    return (ab > cur && ab <= stop) ? ab : 0;
}

static void q36_iq2_zc_register(Model *m) {
    if (g_iq2_zc_state >= 0) return;
    g_iq2_zc_state = 0;
    const char *e = getenv("COLI_METAL_IQ2_ZC_REG");
    int want = e && *e && *e != '0';
    if (g_zc == 0) return;                /* copied slots are registered by q36_iq2_gq_alloc */
    if (!want) {
        const char *m = getenv("COLI_METAL_IQ2_XXS");
        if (m && *m && *m != '0' && g_zc > 0)
            fprintf(stderr, "[metal] IQ2 expert path is off: set COLI_METAL_IQ2_ZC_REG=1 "
                            "to register zero-copy gate/up ranges; using the CPU\n");
        return;
    }
    if (g_zc < 0) { g_iq2_zc_state = 2; return; }
    if (!q36_iq2_metal_enabled()) { g_iq2_zc_state = 2; return; }
    const size_t page = 16384;
    const size_t maxlen = coli_metal_max_buffer_length();
    const size_t maxchunk = maxlen ? (maxlen & ~(page - 1)) : 0;
    if (maxchunk < page) {
        fprintf(stderr, "[metal] IQ2 expert zero-copy REFUSED: maxBufferLength unavailable\n");
        g_iq2_zc_state = 2; return;
    }
    int intervals = 0, failed = 0;
    ColiMetalRange *ranges = NULL;
    size_t capacity = 0;
    size_t bytes = 0;
    Cfg *c = &m->c;
    for (int L = 0; L < c->n_layers && !failed; L++) {
        if (q36_dense_l(c, L)) continue;
        const GqExp *x = &m->gqx[L];
        if (!x->g || !x->u || x->hg != GQ_IQ2_XXS || x->hu != GQ_IQ2_XXS) continue;
        for (int k = 0; k < 2 && !failed; k++) {
            const gguf_tensor *t = k ? x->u : x->g;
            const int64_t eb = k ? x->eb_u : x->eb_g;
            if (!t || eb <= 0 || t->file < 0 || t->file >= g_zc_nfiles ||
                !g_zc_base[t->file]) { failed++; break; }
            const uint64_t off = t->off;
            const uint64_t file_size = g_zc_size[t->file];
            if (t->nbytes <= 0 || c->n_experts <= 0 ||
                (uint64_t)eb > UINT64_MAX / (uint64_t)c->n_experts ||
                off > file_size ||
                (uint64_t)t->nbytes > file_size - off ||
                (uint64_t)t->nbytes != (uint64_t)eb * (uint64_t)c->n_experts ||
                file_size > UINT64_MAX - (page - 1)) {
                failed++; break;
            }
            const uint64_t len = (uint64_t)t->nbytes;
            const uint64_t start = off & ~(uint64_t)(page - 1);
            const uint64_t end = (off + len + page - 1) & ~(uint64_t)(page - 1);
            const uint64_t mapped_end = (file_size + page - 1) & ~(uint64_t)(page - 1);
            if (end > mapped_end) { failed++; break; }
            uint64_t cur = start;
            while (cur < end) {
                uint64_t stop = end;
                if (end - cur > (uint64_t)maxchunk) {
                    stop = q36_iq2_aligned_boundary(off, eb, cur,
                                                    cur + (uint64_t)maxchunk, page);
                    if (!stop) { failed++; break; }
                }
                if (stop <= cur || intervals == INT_MAX || stop-cur > SIZE_MAX-bytes) {
                    failed++; break;
                }
                if ((size_t)intervals == capacity) {
                    if (capacity > SIZE_MAX/2/sizeof(*ranges)) { failed++; break; }
                    capacity = capacity ? 2*capacity : 16;
                    ColiMetalRange *p = realloc(ranges,capacity*sizeof(*ranges));
                    if (!p) { failed++; break; }
                    ranges = p;
                }
                ranges[intervals]=(ColiMetalRange){(void *)(g_zc_base[t->file]+cur),(size_t)(stop-cur)};
                intervals++; bytes += (size_t)(stop - cur);
                cur = stop;
            }
        }
    }
    if (!failed && intervals && !coli_metal_register_ranges(ranges,intervals)) failed++;
    free(ranges);
    if (failed) { intervals=0; bytes=0; }
    g_iq2_zc_intervals = intervals;
    g_iq2_zc_failed = failed;
    g_iq2_zc_bytes = bytes;
    if (failed || intervals == 0) {
        g_iq2_zc_state = 2;
        fprintf(stderr, "[metal] IQ2 expert zero-copy REFUSED: %d interval(s), %d failure(s), "
                        "%.2f MiB; the expert path stays on the CPU\n",
                intervals, failed, (double)bytes / 1048576.0);
    } else {
        g_iq2_zc_state = 1;
        fprintf(stderr, "[metal] IQ2 expert zero-copy registered: %d interval(s), %.2f MiB "
                        "(maxBufferLength %.2f MiB); gate/up only\n",
                intervals, (double)bytes / 1048576.0, (double)maxlen / 1048576.0);
    }
}

static int q36_iq2_expert_metal_enabled(void) {
    if (!q36_iq2_metal_enabled()) return 0;
    if (g_zc < 0) return 0;
    if (g_zc == 0) return 1;              /* copied slots: q36_iq2_gq_alloc registered them */
    return g_iq2_zc_state == 1;
}
#else
#define q36_iq2_expert_metal_enabled() 0
#endif

/* An expert slot's k-th matrix (0 gate, 1 up, 2 down) exactly as gq_matmul
 * and the kernels read their W: zero-copy slots answer with the file's bytes
 * (they hold the file's types already: an ILV expert never goes zero-copy),
 * the copied slot their gqe buffer. expert_fetch loads before any reader
 * sees the slot, so these answers never dangle past a publish. */
static inline const uint8_t *gq_slot_W(const Slot *e, const GqExp *x, int k) {
    if (!e->zcg) return e->gqe + (k == 0 ? 0 : k == 1 ? x->hb_g : x->hb_g + x->hb_u);
    return k == 0 ? e->zcg : k == 1 ? e->zcu : e->zcd;
}

/* GGUF mode: locate every layer's fused expert tensors and size the slot. */
static void gguf_map_experts(Model *m) {
    Cfg *c = &m->c; char nm[96];
    m->gqx = calloc((size_t)c->n_layers, sizeof(GqExp)); m->gqe_max = 0;
    const char *layout = gguf_get_str(&g_gg, "colibri.layout");
    if (layout && !strcmp(layout, "expert-packed-v1")) {
        /* the colibri container: per layer one tensor [stride x n_experts], each
         * expert's gate | up | down contiguous in a 4 KiB-aligned slot */
        const gguf_kv *ty = gguf_get(&g_gg, "colibri.expert_types"), *by = gguf_get(&g_gg, "colibri.expert_bytes"), *st = gguf_get(&g_gg, "colibri.expert_stride");
        if (!ty || !by || !st || ty->type != GGUF_T_ARRAY || by->type != GGUF_T_ARRAY || st->type != GGUF_T_ARRAY ||
            ty->atype != GGUF_T_U32 || by->atype != GGUF_T_U64 || st->atype != GGUF_T_U64 ||
            ty->n != (uint64_t)3 * c->n_layers || by->n != (uint64_t)3 * c->n_layers || st->n != (uint64_t)c->n_layers) {
            fprintf(stderr, "colibri container: expert layout keys missing or not sized for %d layers\n", c->n_layers); exit(1);
        }
        const uint32_t *tt = (const uint32_t *)ty->arr; const uint64_t *bb = (const uint64_t *)by->arr, *ss = (const uint64_t *)st->arr;
        for (int i = 0; i < c->n_layers; i++) {
            if (q36_dense_l(c, i)) continue;   /* Flint's dense layers carry no experts */
            GqExp *x = &m->gqx[i];
            snprintf(nm, sizeof nm, "blk.%d.ffn_exps_colibri", i);
            x->packed = gguf_mark(&g_gg, nm);
            x->tg = (int)tt[3 * i]; x->tu = (int)tt[3 * i + 1]; x->td = (int)tt[3 * i + 2];
            x->eb_g = (int64_t)bb[3 * i]; x->eb_u = (int64_t)bb[3 * i + 1]; x->eb_d = (int64_t)bb[3 * i + 2]; x->stride = (int64_t)ss[i];
            int ok = x->packed && x->packed->ne[0] == x->stride && x->packed->ne[1] == c->n_experts &&
                     x->eb_g == gq_row_bytes(x->tg, q36_eh(c)) * c->inter && x->eb_u == gq_row_bytes(x->tu, q36_eh(c)) * c->inter &&
                     x->eb_d == gq_row_bytes(x->td, c->inter) * q36_eh(c) && x->eb_g + x->eb_u + x->eb_d <= x->stride;
            if (!ok) { fprintf(stderr, "colibri container: layer %d expert tensor disagrees with its declared layout\n", i); exit(1); }
            int64_t tot = x->eb_g + x->eb_u + x->eb_d;
            if (tot > m->gqe_max) m->gqe_max = tot;
            gguf_expert_held(m, x);
        }
        for (int i = 0; i < c->n_layers; i++) if (!q36_dense_l(c, i)) gguf_expert_scales(m, i);
        fprintf(stderr, "[gguf] colibri container: experts packed, one read each (layer 0 gate %s up %s down %s, %.2f MB)\n",
                gq_type_name(m->gqx[0].tg), gq_type_name(m->gqx[0].tu), gq_type_name(m->gqx[0].td), m->gqe_max / 1048576.0);
        return;
    }
    int first = -1;
    for (int i = 0; i < c->n_layers; i++) {
        if (q36_dense_l(c, i)) continue;   /* Flint's dense layers carry no experts */
        if (first < 0) first = i;
        GqExp *x = &m->gqx[i];
        const gguf_tensor **dst[3] = { &x->g, &x->u, &x->d };
        const char *kind[3] = { "gate", "up", "down" };
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", i, kind[k]);
            const gguf_tensor *t = gguf_mark(&g_gg, nm);
            int64_t in = k == 2 ? c->inter : q36_eh(c), outd = k == 2 ? q36_eh(c) : c->inter;
            if (!t || t->n_dims != 3 || t->ne[0] != in || t->ne[1] != outd || t->ne[2] != c->n_experts) {
                fprintf(stderr, "GGUF %s: missing or not [%lld x %lld x %d]\n", nm, (long long)in, (long long)outd, c->n_experts); exit(1);
            }
            if (!gq_blk_decoder(t->type) && t->type != GQ_F32 && t->type != GQ_F16 && t->type != GQ_BF16) {
                fprintf(stderr, "GGUF %s: type %s is not supported\n", nm, gq_type_name(t->type)); exit(1);
            }
            *dst[k] = t;
        }
        x->tg = x->g->type; x->tu = x->u->type; x->td = x->d->type;
        gguf_expert_scales(m, i);
        x->eb_g = x->g->nbytes / c->n_experts; x->eb_u = x->u->nbytes / c->n_experts; x->eb_d = x->d->nbytes / c->n_experts;
        int64_t tot = x->eb_g + x->eb_u + x->eb_d;
        if (tot > m->gqe_max) m->gqe_max = tot;
        gguf_expert_held(m, x);
    }
    if (first < 0) first = 0;
    /* a dense layer takes the types of the first layer with experts and holds none: the
     * loops over layers (the tiers' forms) see one shape, and nothing ever routes there */
    for (int i = 0; i < c->n_layers; i++)
        if (q36_dense_l(c, i)) {
            GqExp *x = &m->gqx[i], *f = &m->gqx[first];
            x->tg = f->tg; x->tu = f->tu; x->td = f->td; x->eb_g = f->eb_g; x->eb_u = f->eb_u; x->eb_d = f->eb_d;
        }
    fprintf(stderr, "[gguf] experts: layer %d gate %s up %s down %s, %.2f MB per expert at most%s\n", first,
            gq_type_name(m->gqx[first].tg), gq_type_name(m->gqx[first].tu), gq_type_name(m->gqx[first].td), m->gqe_max / 1048576.0,
            gguf_expert_ilv(&m->gqx[first]) ? "; held interleaved by 16 for the CPU (Q36_ILV16=0 keeps the rows)" : "");
}

/* After loading: every tensor of the file the engine did not consume. The
 * MTP head (layers past n_layers) and FP4 activation calibration
 * (.input_scale) are known and skipped; anything else is a part of the model
 * this engine would silently drop, so it is refused unless GGUF_IGNORE_UNUSED=1. */
static int gguf_report_unused(const Cfg *c) {
    int n = 0; char seen[16][96]; int ns = 0;
    for (int i = 0; i < g_gg.n_tensors; i++) {
        const gguf_tensor *t = &g_gg.t[i];
        if (t->used) continue;
        size_t L = strlen(t->name);
        if (L > 12 && !strcmp(t->name + L - 12, ".input_scale")) continue;
        int layer = -1;
        if (sscanf(t->name, "blk.%d.", &layer) == 1 && layer >= c->n_layers) continue;   /* MTP / nextn */
        /* Ollama's files carry the MTP head (mtp.*) and the vision tower and projector (v.*, mm.*) in the model's file */
        if (!strncmp(t->name, "mtp.", 4) || !strncmp(t->name, "v.", 2) || !strncmp(t->name, "mm.", 3)) continue;
        n++;
        char pat[96]; const char *d = t->name; int o = 0;   /* blk.N. -> blk.*. for a short summary */
        while (*d && o < 90) { if (d[0] == '.' && d[1] >= '0' && d[1] <= '9') { pat[o++] = '.'; pat[o++] = '*'; d++; while (*d >= '0' && *d <= '9') d++; } else pat[o++] = *d++; }
        pat[o] = 0;
        int dup = 0; for (int k = 0; k < ns; k++) if (!strcmp(seen[k], pat)) dup = 1;
        if (!dup && ns < 16) { snprintf(seen[ns++], 96, "%s", pat); }
    }
    if (n) {
        fprintf(stderr, "GGUF: %d tensor(s) of this file are not used by the qwen36 engine:", n);
        for (int k = 0; k < ns; k++) fprintf(stderr, " %s", seen[k]);
        fprintf(stderr, "\n");
    }
    return n;
}

static void model_init_range(Model *m, const char *snap, int cap, int bits,
                             int layer_begin, int layer_end,
                             int load_boundaries, int allocate_state) {
    memset(m, 0, sizeof(*m));
    m->quant_bits = bits;
    if (g_gguf) {
        gguf_load_cfg(&m->c);
        validate_cfg(&m->c, m->c.n_layers);
    } else {
        load_cfg(&m->c, snap);
        int n_layers_from_config = m->c.n_layers;
        load_meta(&m->c, snap);
        validate_cfg(&m->c, n_layers_from_config);
    }
    /* load_cfg and validate_cfg both guard n_layers, but the compiler can't see
     * across function boundaries, so re-assert here to silence -Walloc-size-larger-than. */
    if (m->c.n_layers <= 0) { fprintf(stderr, "model_init: n_layers=%d invalid\n", m->c.n_layers); exit(1); }
    if (m->c.rotary_dim > m->c.head_dim || m->c.rotary_dim % 2 != 0) {
        fprintf(stderr, "rotary_dim %d invalid for head_dim %d\n", m->c.rotary_dim, m->c.head_dim); exit(1);
    }
    if (!g_gguf) st_init(&m->S, snap);
    Cfg *c = &m->c;
    if (layer_end == 0) layer_end = c->n_layers;
    if (layer_begin < 0 || layer_end > c->n_layers ||
        layer_begin >= layer_end) {
        fprintf(stderr, "invalid Qwen3.6 layer range [%d,%d) for %d layers\n",
                layer_begin, layer_end, c->n_layers);
        exit(1);
    }
    double t0 = now_s();
    qwen_dense_file_open(m, snap, load_boundaries && allocate_state && layer_begin == 0 && layer_end == c->n_layers);
    /* Quantize during load only for the full-model path (main()'s static Model,
     * load_boundaries=1): the Segment/Edge adapters build partial or auxiliary
     * models straight off this same loop and never ran the old post-hoc
     * qdw_register pass either, so gating on load_boundaries keeps their
     * f32-only numerics exactly as they were. */
    /* GGUF: the dense matrices stay in the ggml type the file chose; a second
     * quantization to int8 is exactly what reading GGUF natively avoids. */
    int quantize_dense = load_boundaries && dense_i8_on() && !g_gguf;
    int qcount = 0; double qfreed = 0;
    if (load_boundaries) {
        const gguf_tensor *et = g_gguf ? gg_tensor("model.embed_tokens.weight") : NULL;
        if (et && !gg_scale(et, 1, &m->embed_gs)) m->embed_gs = 1.f;
        if (et && g_gguf_dry) {
            if (et->ne[0] != c->hidden || et->ne[1] != c->vocab || (!gq_blk_decoder(et->type) && et->type != GQ_F32 && et->type != GQ_F16 && et->type != GQ_BF16)) {
                fprintf(stderr, "GGUF token_embd.weight: [%lld x %lld] %s does not fit\n", (long long)et->ne[0], (long long)et->ne[1], gq_type_name(et->type)); exit(1);
            }
        } else if (et && gq_blk_decoder(et->type)) {
            /* rows decoded per token in step(): a Q8_0 embedding stays ~1 byte/weight */
            m->embed_type = et->type; m->embed_rb = gq_row_bytes(et->type, c->hidden);
            m->embed_gq = malloc((size_t)et->nbytes);
            if (!m->embed_gq || et->ne[0] != c->hidden || et->ne[1] != c->vocab || gguf_read(&g_gg, et, m->embed_gq, 0, et->nbytes)) {
                fprintf(stderr, "GGUF token_embd.weight: read failed\n"); exit(1);
            }
        } else {
            /* With the INT8 trunk the embedding rows are read in place from the
             * checkpoint (qwen36_embedding.h): the same f32 values as the table,
             * without the table in RAM (2 GB on the 35B). COLI_EMBED_MMAP=0 keeps
             * the table; a tensor it cannot map (another dtype or shape) falls
             * back to it. A Vulkan run (COLI_VULKAN=1 in a VK=1 build, as
             * q36_waligned tells) keeps the table: qwen36_chain.h rebuilds the
             * state from it. */
            const char *embed_env = getenv("COLI_EMBED_MMAP");
            int embed_native = quantize_dense && dense_bits() == 8 && !getenv("COLI_KEEP_F32") &&
                               !(embed_env && *embed_env == '0') && !q36_waligned();
            char en[QW_DENSE_NAME_MAX];
            const char *ename = dense_resolve(m, "model.embed_tokens.weight", en, sizeof en);
            if (embed_native && qem_open(&m->embed_native, &m->S, ename, c->hidden, c->vocab))
                fprintf(stderr, "[qwen36] embedding: rows read in place from the checkpoint, COLI_EMBED_MMAP=0 builds the f32 table\n");
            else
                m->embed = load_t_n(m, "model.embed_tokens.weight", (int64_t)c->vocab * c->hidden);
#ifndef COLI_VULKAN
            if (quantize_dense && dense_bits() == 16) {   /* 16-bit trunk: the table too, 2.5 GB less on the 27B */
                int64_t n = (int64_t)c->vocab * c->hidden;
                m->embed_h = malloc((size_t)n * sizeof(uint16_t));
                if (!m->embed_h) { fprintf(stderr, "OOM keeping the embeddings in f16\n"); exit(1); }
                #pragma omp parallel for schedule(static)
                for (int64_t k = 0; k < n; k++) m->embed_h[k] = f32_to_f16_bits(m->embed[k]);
                free(m->embed); m->embed = NULL;
            }
#endif
        }
        load_tq_noted(m, "lm_head.weight", c->hidden, c->vocab, quantize_dense, "lmhead", &m->lm_head);
        if (m->lm_head.q || m->lm_head.q4 || m->lm_head.h) { qcount++; qfreed += (double)c->hidden * c->vocab * sizeof(float); }
        m->final_norm = load_norm_n(m, "model.norm.weight", c->hidden);
        q36_load_vision(m);
    }
    m->L = calloc((size_t)c->n_layers, sizeof(Layer));
    /* Phase 2: the converter stores EVERY layer (Gated-Attention + Gated DeltaNet)
     * under its OWN original index model.layers.{i}. So active_of is the identity
     * map; experts and dense weights are read from model.layers.{i} for all i. */
    m->active_of = malloc((size_t)c->n_layers * sizeof(int));
    for (int i = 0; i < c->n_layers; i++) m->active_of[i] = i;
    char nm[256];
    int q_out = c->q_heads * c->q_head_dim, kv_out = c->kv_heads * c->k_head_dim;
    #define QCOUNT(field) do { if ((field).q || (field).q4 || (field).h) { qcount++; qfreed += (double)(field).I * (field).O * sizeof(float); } } while (0)
    for (int i = layer_begin; i < layer_end; i++) {
        int ai = m->active_of[i];        /* == i for Phase 2 */
        Layer *l = &m->L[i];
        /* input/post layernorms exist for every layer; they go through
         * load_norm_n (rmsnorm_row weights), the router does not. */
        #define LD(field, suffix, want) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,ai); l->field = load_norm_n(m,nm,(want))
        LD(in_ln,  "input_layernorm.weight", c->hidden);
        LD(post_ln,"post_attention_layernorm.weight", c->hidden);
        #undef LD
        const int dense_l = c->dense_layer && c->dense_layer[i];   /* Flint: one MLP, no router */
        if (c->n_experts && !dense_l) {
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.gate.weight", ai);
            load_tq_noted(m, nm, c->hidden, c->n_experts, quantize_dense, "router", &l->gate);
            QCOUNT(l->gate);
        } else l->gate = (QW){0};
        /* q/k norms are per-head [head_dim]; only on attention layers, load if present */
        if (c->has_qk_norm) {
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.q_norm.weight", ai);
            l->qn = dense_has(m, nm) ? load_norm_n(m, nm, c->head_dim) : NULL;
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.k_norm.weight", ai);
            l->kn = dense_has(m, nm) ? load_norm_n(m, nm, c->head_dim) : NULL;
        } else { l->qn = NULL; l->kn = NULL; }
        /* router correction bias (optional) */
        snprintf(nm,sizeof(nm),"model.layers.%d.mlp.gate.e_score_correction_bias", ai);
        if (c->n_experts && !dense_l && dense_has(m, nm)) { l->gate_bias = load_t_n(m, nm, c->n_experts); }
        else l->gate_bias = NULL;
        /* shared expert (dense, int8-during-load). A dense model's MLP is the same
         * SwiGLU under mlp.{gate,up,down}_proj, with no gate in front of it, and so is
         * the MLP of a Flint dense layer (dense_inter wide). */
        const char *shp = c->n_experts && !dense_l ? "mlp.shared_expert." : "mlp.";
        l->sh_I = dense_l ? c->dense_inter : c->shared_inter;
        if (l->sh_I > 0) {   /* Qwen3 MoE has none: its sh_* stay empty */
        snprintf(nm,sizeof(nm),"model.layers.%d.%sgate_proj.weight", ai, shp);
        load_tq_noted(m, nm, c->hidden, l->sh_I, quantize_dense, "shexp", &l->sh_g); QCOUNT(l->sh_g);
        snprintf(nm,sizeof(nm),"model.layers.%d.%sup_proj.weight", ai, shp);
        load_tq_noted(m, nm, c->hidden, l->sh_I, quantize_dense, "shexp", &l->sh_u); QCOUNT(l->sh_u);
        snprintf(nm,sizeof(nm),"model.layers.%d.%sdown_proj.weight", ai, shp);
        load_tq_noted(m, nm, l->sh_I, c->hidden, quantize_dense, "shexp", &l->sh_d); QCOUNT(l->sh_d);
        }
        /* shared_expert_gate: Linear(hidden -> 1), sigmoid-gated shared expert */
        snprintf(nm,sizeof(nm),"model.layers.%d.mlp.shared_expert_gate.weight", ai);
        l->sh_gate = c->n_experts && !dense_l && c->shared_inter > 0 && dense_has(m, nm) ? load_t_n(m, nm, c->hidden) : NULL;
        /* Flint's sinks: one logit per query head, in the softmax's denominator only */
        snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.softmax_offset", ai);
        l->sinks = c->attn_sinks && c->is_attn[i] ? load_t_n(m, nm, c->q_heads) : NULL;
        if (c->muse) {   /* Muse Spark's own tensors (the Cfg comment) */
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.gate_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, c->q_heads * c->head_dim, quantize_dense, "attn", &l->ag); QCOUNT(l->ag);
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.pre_expert_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, q36_eh(c), quantize_dense, "shexp", &l->lat_d); QCOUNT(l->lat_d);
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.post_expert_proj.weight", ai);
            load_tq_noted(m, nm, q36_eh(c), c->hidden, quantize_dense, "shexp", &l->lat_u); QCOUNT(l->lat_u);
            #define LDM(field, suffix, want) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,ai); l->field = load_t_n(m,nm,(want))
            LDM(ra_a, "post_attention_residual_gate.alpha", c->hidden);
            LDM(ra_b, "post_attention_residual_gate.beta", c->hidden);
            LDM(rf_a, "post_feedforward_residual_gate.alpha", c->hidden);
            LDM(rf_b, "post_feedforward_residual_gate.beta", c->hidden);
            LDM(post_en, "mlp.experts.post_expert_norm.weight", q36_eh(c));
            LDM(post_fn, "post_feedforward_layernorm.weight", c->hidden);
            #undef LDM
            snprintf(nm,sizeof(nm),"model.layers.%d.mlp.pre_expert_norm.weight", ai);
            l->pre_en = load_norm_n(m, nm, q36_eh(c));
        }
        if (c->lfm3) {   /* LFM3 (the Cfg comment): the norms after each branch, the heads' gate */
            snprintf(nm,sizeof(nm),"model.layers.%d.post_operator_norm.weight", ai);
            l->post_op = load_norm_n(m, nm, c->hidden);
            snprintf(nm,sizeof(nm),"model.layers.%d.post_feedforward_layernorm.weight", ai);
            l->post_ffn = load_norm_n(m, nm, c->hidden);
            if (c->is_attn[i]) {
                snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.gate_proj.weight", ai);
                load_tq_noted(m, nm, c->hidden, c->q_heads, quantize_dense, "attn", &l->ag); QCOUNT(l->ag);
            }
        }
        if (c->is_attn[i]) {
            /* Gated Attention (full_attention) layer, dense projections int8-during-load */
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.q_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, q_out, quantize_dense, "attn", &l->q); QCOUNT(l->q);
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.k_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, kv_out, quantize_dense, "attn", &l->k); QCOUNT(l->k);
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.v_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, kv_out, quantize_dense, "attn", &l->v); QCOUNT(l->v);
            snprintf(nm,sizeof(nm),"model.layers.%d.self_attn.o_proj.weight", ai);
            load_tq_noted(m, nm, c->o_in, c->hidden, quantize_dense, "attn", &l->o); QCOUNT(l->o);
            l->dn_qkv=l->dn_z=(QW){0}; l->dn_b=l->dn_a=l->dn_conv=NULL;
            l->dn_dtbias=l->dn_alog=l->dn_norm=NULL; l->dn_out=(QW){0};
        } else if (c->lfm3) {
            /* LFM3's short conv: in_proj to B, C and x, the taps by channel, out_proj */
            l->q=l->k=l->v=l->o=(QW){0};
            snprintf(nm,sizeof(nm),"model.layers.%d.conv.in_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, 3 * c->hidden, quantize_dense, "scproj", &l->sc_in); QCOUNT(l->sc_in);
            snprintf(nm,sizeof(nm),"model.layers.%d.conv.conv.weight", ai);
            l->sc_conv = load_t_n(m, nm, (int64_t)c->hidden * c->dn_convk);
            snprintf(nm,sizeof(nm),"model.layers.%d.conv.out_proj.weight", ai);
            load_tq_noted(m, nm, c->hidden, c->hidden, quantize_dense, "scproj", &l->sc_out); QCOUNT(l->sc_out);
        } else {
            /* Gated DeltaNet (linear_attention) layer */
            l->q=l->k=l->v=l->o=(QW){0};
            #define LD4(field, suffix, want) snprintf(nm,sizeof(nm),"model.layers.%d.linear_attn." suffix,ai); l->field = load_t_n(m,nm,(want))
            int64_t vdim_tot = (int64_t)c->dn_vheads * c->dn_vdim;
            snprintf(nm,sizeof(nm),"model.layers.%d.linear_attn.in_proj_qkv.weight", ai);
            load_tq_noted(m, nm, c->hidden, c->dn_conv_dim, quantize_dense, "dnproj", &l->dn_qkv); QCOUNT(l->dn_qkv);
            snprintf(nm,sizeof(nm),"model.layers.%d.linear_attn.in_proj_z.weight", ai);
            load_tq_noted(m, nm, c->hidden, (int)vdim_tot, quantize_dense, "dnproj", &l->dn_z); QCOUNT(l->dn_z);
            LD4(dn_b,   "in_proj_b.weight",   (int64_t)c->dn_vheads * c->hidden);
            LD4(dn_a,   "in_proj_a.weight",   (int64_t)c->dn_vheads * c->hidden);
            LD4(dn_conv,"conv1d.weight",      (int64_t)c->dn_conv_dim * c->dn_convk);
            LD4(dn_dtbias, "dt_bias",         c->dn_vheads);
            LD4(dn_alog,"A_log",              c->dn_vheads);
            LD4(dn_norm, "norm.weight",       c->dn_vdim);
            #undef LD4
            snprintf(nm,sizeof(nm),"model.layers.%d.linear_attn.out_proj.weight", ai);
            load_tq_noted(m, nm, (int)vdim_tot, c->hidden, quantize_dense, "dnout", &l->dn_out); QCOUNT(l->dn_out);
        }
    }
    #undef QCOUNT
    if (quantize_dense && m->dense_file.base)
        fprintf(stderr, "[dense-i8] %d matrices read from canonical.qc, no f32 copies\n", qcount);
    else if (quantize_dense)
        fprintf(stderr, "[dense-i8] %d matrices %s during load, %.1f GB f32 freed\n", qcount,
                dense_bits() == 16 ? "kept in f16" : "quantized", qfreed/1073741824.0);
    if (g_gguf) {
        if (c->n_experts > 0) {
            gguf_map_experts(m);
#ifdef COLI_METAL
            /* D1 must decide before the first expert is held, so a refused
             * registration is never mistaken for a per-call fallback. */
            if (!g_gguf_dry) {
                gguf_zc_init();
#ifdef C30E_FIRST_DIVERGENCE
                c30e_memory_phase("registration");
#endif
                q36_iq2_zc_register(m);
#ifdef C30E_FIRST_DIVERGENCE
                c30e_memory_phase("registered");
#endif
            }
#endif
        }
        if (load_boundaries && gguf_report_unused(c) && !g_gguf_dry && !getenv("GGUF_IGNORE_UNUSED")) {
            fprintf(stderr, "refusing: running without them would compute a different model (GGUF_IGNORE_UNUSED=1 to run anyway)\n"); exit(1);
        }
    }
    qdf_close(&m->dense_file);   /* every matrix it held is copied: closed before the RAM sizes the cache */
    if (cap <= 0 && c->n_experts <= 0) {
        /* Dense checkpoint (#1757): nothing is ever routed, so the per-layer
         * expert cache is never touched by moe()/expert_get(). Sizing it
         * from RAM would be meaningless -- n_experts==0 has nothing to clamp
         * qwen36_cap_for_ram's derived value against, so an unclamped RAM
         * budget could otherwise calloc an absurd slot count for a cache
         * that will sit empty. cap=1 is a harmless placeholder. */
        cap = 1;
    } else if (cap <= 0) {
        /* cap<=0 sentinel: derive from host RAM, same "0 = auto" convention as
         * colibri.c/olmoe.c. rss_gb() here reflects all dense weights resident
         * (this loop just finished) but not yet DN_rec/DN_conv/m->cache
         * themselves (allocated below) -- a known, small underestimate left
         * inside the 12% margin rather than reordering allocation here.
         * xf_mode(m) is resolvable at this point (st_init/active_of already
         * ran) but is memoized process-globally, not per-Model* -- a
         * pre-existing, unrelated bug if this process ever builds two models
         * with different container formats (out of scope here). */
        double resident = rss_gb();
        double avail = mem_available_gb();
        const char *ram_env = getenv("RAM_GB");
        double ram_override = ram_env ? atof(ram_env) : 0.0;
        int n_active = layer_end - layer_begin;
        double slot_gb = 0.0, budget_gb = 0.0;
        cap = qwen36_cap_for_ram(resident, avail, ram_override,
                                  q36_eh(c), c->inter, c->n_experts, n_active,
                                  xf_mode(m), &slot_gb, &budget_gb);
        fprintf(stderr, "[qwen36] cache auto-sized: %d slots/layer of %d experts "
                        "(%.1f GB budget via %s, %.1f GB dense resident, %.0f MB/slot)\n",
                cap, c->n_experts, budget_gb,
                ram_override > 0.0 ? "RAM_GB" : "88% of available RAM",
                resident, slot_gb * 1000.0);
    }
    m->cache = calloc((size_t)c->n_layers, sizeof(LCache));
    for (int i = layer_begin; i < layer_end; i++) {
        m->cache[i].cap = cap;
        m->cache[i].slots = calloc((size_t)cap, sizeof(Slot));
        m->cache[i].slot_by_expert = malloc((size_t)c->n_experts * sizeof(int));
        if (!m->cache[i].slot_by_expert) { fprintf(stderr,"OOM expert cache index\n"); exit(1); }
        for (int e = 0; e < c->n_experts; e++) m->cache[i].slot_by_expert[e] = -1;
    }
    /* per-layer DeltaNet recurrent + conv state (only for linear_attention layers) */
    m->DN_rec = calloc((size_t)c->n_layers, sizeof(float*));
    m->DN_conv = calloc((size_t)c->n_layers, sizeof(float*));
    m->dn_dev_fresh = calloc((size_t)c->n_layers, 1); m->dn_host_stale = calloc((size_t)c->n_layers, 1); m->dn_dev = 0;
    for (int i = layer_begin; allocate_state && i < layer_end; i++) {
        if (c->is_attn[i]) { m->DN_rec[i] = NULL; m->DN_conv[i] = NULL; continue; }
        if (c->dn_vheads <= 0 && !c->lfm3) { fprintf(stderr, "layer %d is DeltaNet but dn dims missing from meta\n", i); exit(1); }
        m->DN_rec[i]  = calloc(q36_rec_cells(c), sizeof(float));
        m->DN_conv[i] = calloc((size_t)c->dn_conv_dim * (c->dn_convk - 1), sizeof(float));
    }
    m->freq = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint32_t));
    m->hot_pinned = 0; m->freq_token_count = 0;
    m->hot_n         = getenv("HOT")    ? atoi(getenv("HOT"))    : 0;
    m->hybrid_hot_n  = 0;
    const char *hybrid_env = getenv("Q36_HYBRID_GB");
    double hybrid_gb = hybrid_env ? atof(hybrid_env) : 0.0;
    if (g_gguf && hybrid_gb > 0.0 && m->gqe_max > 0) {
        int active_layers = layer_end - layer_begin;
        m->hybrid_hot_n = qwen36_hybrid_hot_count(hybrid_gb, m->gqe_max,
                                                   active_layers, cap, c->n_experts);
        if (m->hybrid_hot_n > 0 && m->hot_n <= 0) m->hot_n = 1; /* start collecting routes */
        fprintf(stderr, "[qwen36] hybrid expert copies: budget %.2f GB, up to %d hot experts/layer; cold experts remain mapped\n",
                hybrid_gb, m->hybrid_hot_n);
    }
    m->warmup_tokens = getenv("WARMUP")    ? atoi(getenv("WARMUP"))    : 5;
    m->token_count = 0;
    m->momentum_logits = calloc((size_t)c->n_layers * c->n_experts, sizeof(float));
    float sv = getenv("SMOOTH") ? (float)atof(getenv("SMOOTH")) : 0.3f;
    if (sv < 0.f) sv = 0.f; if (sv > 0.95f) sv = 0.95f;
    m->pilot_smooth = sv;
    m->is_pinned = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint8_t));
    m->seen = calloc((size_t)c->n_layers * c->n_experts, 1);
    m->resident_mode = getenv("COLIBRI_RESIDENT") ? atoi(getenv("COLIBRI_RESIDENT")) : 0;
    m->resident_collecting = 0;
    m->first_step = 1;
    m->is_queued = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint8_t));
    float cl = getenv("CONF_LIMIT") ? (float)atof(getenv("CONF_LIMIT")) : 0.92f;
    if (cl < 0.1f) cl = 0.1f; if (cl > 1.0f) cl = 1.0f;
    m->pilot_conf_limit = cl;
    m->dense_load_s = now_s() - t0;
}

static void model_init(Model *m, const char *snap, int cap, int bits) {
    model_init_range(m, snap, cap, bits, 0, 0, 1, 1);
}

/* scale counts per expert matrix: per-row (gs=0) or grouped along input dim */
static int64_t scale_count_gu(const Cfg *c){ return c->expert_gs ? (int64_t)c->inter * ((q36_eh(c) + c->expert_gs - 1) / c->expert_gs) : c->inter; }
static int down_gs_of(const Cfg *c){ return c->expert_down_bits ? c->expert_down_gs : c->expert_gs; }
static int64_t scale_count_d (const Cfg *c){ int gs = down_gs_of(c); return gs ? (int64_t)q36_eh(c) * ((c->inter + gs - 1) / gs) : q36_eh(c); }

/* Pure: no Model pointer, no globals, no I/O, same testability contract as
 * coli_resolve_cap / k3_cap_for_ram. cap<=0 sentinel ("auto") resolves to
 * this. Mirrors olmoe.c's cap<=0 budget block (resident + avail*0.88, same
 * margin as colibri.c's cap_for_ram), extended with the int4/xf_mode slot-size split that
 * slot_ensure_allocated() above uses (half the int8 bytes) and with
 * n_active_layers instead of always c->n_layers, for the Segment/Edge
 * partial-model layer-range builds. Approximates the scale-float block the
 * same way olmoe.c does (ignores expert_gs grouping precision) -- this is a
 * budget estimate under a safety margin, not exact accounting. */
static int qwen36_hybrid_hot_count(double budget_gb, int64_t expert_bytes,
                                    int active_layers, int cap, int n_experts) {
    if (!(budget_gb > 0.0) || expert_bytes <= 0 || active_layers <= 0 || cap <= 0 || n_experts <= 0)
        return 0;
    int max_hot = cap < n_experts ? cap : n_experts;
    double per_expert_gb = (double)expert_bytes / 1e9;
    double requested = budget_gb / (per_expert_gb * active_layers);
    if (!(requested > 0.0)) return 0;
    return requested >= max_hot ? max_hot : (int)requested;
}

static int qwen36_cap_for_ram(double resident_gb, double avail_gb, double ram_gb_override,
                               int hidden, int inter, int n_experts, int n_active_layers,
                               int is_int4, double *slot_gb_out, double *budget_gb_out) {
    double budget = ram_gb_override > 0.0 ? ram_gb_override : resident_gb + avail_gb * 0.88;
    if (budget_gb_out) *budget_gb_out = budget;
    double room = budget - resident_gb;
    double per_expert = (double)hidden * inter * (is_int4 ? 1.5 : 3.0);
    double slot_gb = (per_expert + (double)(inter * 2 + hidden) * sizeof(float)) / 1e9;
    if (slot_gb_out) *slot_gb_out = slot_gb;
    int layers = n_active_layers < 1 ? 1 : n_active_layers;
    int derived = room > 0.0 && slot_gb > 0.0 ? (int)(room / slot_gb / (double)layers) : 0;
    if (derived < 1) derived = 1;
    if (n_experts > 0 && derived > n_experts) derived = n_experts;
    return derived;
}

static void slot_gqe_free(Slot *s) {
    if (!s) return;
    s->zcg = s->zcu = s->zcd = NULL;   /* the file's mapped bytes: no per-slot storage to give back */
    if (!s->gqe) return;
    q36_iq2_gq_free(s->gqe,s->gqe_metal_len);
    s->gqe=NULL; s->gqe_metal_len=0;
}

static void slot_ensure_allocated(Model *m, int layer, Slot *s) {
    if (s->g || s->pw || s->gqe) return;
    Cfg *c = &m->c;
    if (g_gguf) {
        gguf_zc_init();   /* C3: decided once, the first slot ever needs an answer */
        /* a zero-copy expert copies nothing into the slot; its mapped file
         * bytes answer the reads (load_expert_merged). Only an expert that will
         * be repacked (interleaved rows) keeps a buffer. The slot stays in the
         * "allocated" state with gqe NULL; gq_slot_W answers with the pointers. */
        if (g_zc > 0 && m->gqx &&!gguf_expert_ilv(&m->gqx[layer])) return;
        if (q36_iq2_metal_enabled())
            s->gqe=q36_iq2_gq_alloc((size_t)m->gqe_max,&s->gqe_metal_len);
        else
            s->gqe = malloc((size_t)m->gqe_max);
        if (!s->gqe) { fprintf(stderr, "Error: OOM allocating slot weights\n"); exit(1); }
        s->pinned = 0; s->is_int4 = 0; s->g = s->u = s->d = NULL; s->g4 = s->u4 = s->d4 = NULL; s->pw = NULL;
        return;
    }
    int64_t ng = (int64_t)c->inter * q36_eh(c);
    int64_t nd = (int64_t)q36_eh(c) * c->inter;
    if (xf_mode(m)) {
        /* half the bytes of the int8 block: the int4 stays packed */
        g_pw_gp = ng / 2;
        if (xf_r16(m)) {   /* codes and scales together in xf16 groups: the same bytes, no scale arrays */
            s->pw = malloc((size_t)(ng + ng + nd) / 2 + (size_t)(2 * scale_count_gu(c) + scale_count_d(c)) * sizeof(float));
            if (!s->pw) { fprintf(stderr, "Error: OOM allocating slot weights\n"); exit(1); }
            s->gs = s->us = s->ds = NULL;
            s->pinned = 0; s->is_int4 = 1; s->g = s->u = s->d = NULL; s->g4 = s->u4 = s->d4 = NULL;
            return;
        }
        s->pw = malloc((size_t)(ng + ng + nd) / 2);
        if (!s->pw) { fprintf(stderr, "Error: OOM allocating slot weights\n"); exit(1); }
        float *s_block = falloc(2*scale_count_gu(c) + scale_count_d(c));
        s->gs = s_block; s->us = s_block + scale_count_gu(c); s->ds = s_block + 2*scale_count_gu(c);
        s->pinned = 0; s->is_int4 = 1; s->g = s->u = s->d = NULL; s->g4 = s->u4 = s->d4 = NULL;
        return;
    }
    int8_t *w_block = malloc(ng + ng + nd);
    if (!w_block) { fprintf(stderr, "Error: OOM allocating slot weights\n"); exit(1); }
    s->g = w_block;
    s->u = w_block + ng;
    s->d = w_block + ng + ng;
    float *s_block = falloc(2*scale_count_gu(c) + scale_count_d(c));
    s->gs = s_block;
    s->us = s_block + scale_count_gu(c);
    s->ds = s_block + 2*scale_count_gu(c);
    s->pinned = 0;
    s->is_int4 = 0;
    s->g4 = s->u4 = s->d4 = NULL;   /* packed int4 (allocated on int4 load if GPU int4 active) */
}


/* Unpack packed signed-int4 experts to int8. Two nibbles per byte; LOW nibble is
 * element 2k, HIGH is 2k+1, each signed 4-bit two's complement. Must stay in step
 * with pack_int4 in c/tools/convert_qwen36.py.
 *
 * This is the hottest thing on this engine's CPU decode path. Every expert cache
 * miss unpacks a whole expert -- 3*inter*hidden = 6.29M values on
 * Qwen3.6-35B-A3B -- and a fit of decode time against miss count put ~60% of
 * decode inside it.
 *
 * The loop this replaces was indexed by ELEMENT, so it reloaded raw[i>>1], did an
 * i&1 select and took a branch for every value. Walking BYTES and sign-extending
 * by shifting removes the branch. Vectorising then needs an INTERLEAVING store,
 * which is why no compiler gets there from the scalar form: the two nibble
 * streams are consecutive in the output, so it needs vst2q on NEON or
 * unpacklo/unpackhi on AVX2 rather than a strided store. Checking the
 * disassembly after the branchless rewrite confirmed zero vector registers.
 *
 * Sign extension is branchless in both paths. In vectors the signed value of a
 * nibble n is (n ^ 8) - 8; the scalar tail gets the same result more cheaply by
 * casting the nibble into the top four bits and arithmetic-shifting back down.
 *
 * Integer throughout, so unlike a float reduction this is bit-exact by
 * construction rather than by tolerance -- verified identical to the original
 * branching form over all 256 byte values, at every length around a vector
 * boundary, and on a full-size 6.29M-value random expert, on AVX2 and NEON. */
static void unpack_int4_to_int8(int8_t *out, const uint8_t *raw, int64_t n)
{
    int64_t nb = n / 2, b = 0;                  /* n is 3*inter*hidden, always even */
#if defined(__AVX2__)
    const __m128i m4 = _mm_set1_epi8(0x0F), e8 = _mm_set1_epi8(8);
    for (; b + 16 <= nb; b += 16) {
        __m128i by = _mm_loadu_si128((const __m128i *)(raw + b));
        __m128i lo = _mm_and_si128(by, m4);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);   /* 16-bit shift: mask after */
        lo = _mm_sub_epi8(_mm_xor_si128(lo, e8), e8);
        hi = _mm_sub_epi8(_mm_xor_si128(hi, e8), e8);
        _mm_storeu_si128((__m128i *)(out + 2 * b),      _mm_unpacklo_epi8(lo, hi));
        _mm_storeu_si128((__m128i *)(out + 2 * b + 16), _mm_unpackhi_epi8(lo, hi));
    }
#elif defined(__ARM_NEON)
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t e8 = vdupq_n_s8(8);
    for (; b + 16 <= nb; b += 16) {
        uint8x16_t by = vld1q_u8(raw + b);
        int8x16x2_t z;
        z.val[0] = vsubq_s8(veorq_s8(vreinterpretq_s8_u8(vandq_u8(by, m4)), e8), e8);
        z.val[1] = vsubq_s8(veorq_s8(vreinterpretq_s8_u8(vshrq_n_u8(by, 4)), e8), e8);
        vst2q_s8(out + 2 * b, z);               /* the interleaved store is the trick */
    }
#endif
    for (; b < nb; b++) {                       /* tail, and the whole loop if scalar */
        uint8_t byte = raw[b];
        out[2 * b]     = (int8_t)(byte << 4) >> 4;
        out[2 * b + 1] = (int8_t)(byte & 0xF0) >> 4;
    }
}

static void load_expert_merged(Model *m, int layer, int eid, Slot *s) {
    /* new bytes in the slot: the copy derived from the last ones (gq_slot_i8's int8,
     * gq_slot_file_rows' file rows, keyed by t8_eid) is stale. The CUDA tier's copy-mode
     * warm start reads every expert through one slot a thread whose eid never changes,
     * and handed the device the first expert's rows for all of them. */
    s->t8_eid = 0;
    if (g_gguf) {
        /* three reads, one per fused tensor: expert eid's gate, up, down rows */
        const GqExp *x = &m->gqx[layer]; const int ilv = gguf_expert_ilv(x);
        gguf_zc_init();
        const int hybrid_copy = m->hybrid_hot_n > 0 && m->is_pinned &&
                                m->is_pinned[layer * m->c.n_experts + eid];
        if (g_zc > 0 && !ilv && !hybrid_copy) {   /* C3: cold experts stay file-backed */
            const gguf_tensor *t[3] = { x->g, x->u, x->d };
            const int64_t eb[3] = { x->eb_g, x->eb_u, x->eb_d };
            /* the slot's previous expert leaves the page cache the way the copied
             * path's free() left RAM: its bytes as DONTNEED, the next load's as
             * WILLNEED -- an asynchronous readahead kick (F_RDADVISE on macOS,
             * cf. compat_fadvise), NOT madvise: WILLNEED on the mapping pages the
             * range in synchronously and that cost showed up in the profile */
            const uint8_t *old[3] = { s->zcg, s->zcu, s->zcd };
            /* Clear/free the old backing before publishing the replacement
             * views: slot_gqe_free also clears zcg/zcu/zcd. */
            slot_gqe_free(s);
            if (!x->packed && t[0] && t[1] && t[2]) {
                s->zcg = g_zc_base[t[0]->file] + t[0]->off + (int64_t)eid * eb[0];
                s->zcu = g_zc_base[t[1]->file] + t[1]->off + (int64_t)eid * eb[1];
                s->zcd = g_zc_base[t[2]->file] + t[2]->off + (int64_t)eid * eb[2];
            } else if (x->packed) {   /* the colibri container's gate|up|down contiguous slab */
                const uint8_t *b8 = g_zc_base[x->packed->file] + x->packed->off + (int64_t)eid * x->stride;
                s->zcg = b8; s->zcu = b8 + eb[0]; s->zcd = b8 + eb[0] + eb[1];
            }
            if (s->zcg) {
                if (!s->zcu || !s->zcd) {
                    fprintf(stderr, "qwen36: incomplete zero-copy expert mapping at layer %d expert %d\n",
                            layer, eid);
                    exit(1);
                }
                for (int k = 0; k < 3; k++) {
                    const uint8_t *nw = k == 0 ? s->zcg : k == 1 ? s->zcu : s->zcd;
                    const int file = x->packed ? x->packed->file : t[k]->file;
                    const int64_t off = (int64_t)(nw - g_zc_base[file]), len = eb[k];
                    if (old[k])
                        posix_fadvise(g_gg.fds[file], (off_t)(old[k] - g_zc_base[file]), (off_t)len, POSIX_FADV_DONTNEED);
                    posix_fadvise(g_gg.fds[file], (off_t)off, (off_t)len, POSIX_FADV_WILLNEED);
                }
                s->is_int4 = 0; q36_slot_i8_stale(s); return;   /* the pointers are the load */
            }
        }
        if (hybrid_copy) {
            if (!s->gqe) {
                if (q36_iq2_metal_enabled()) s->gqe = q36_iq2_gq_alloc((size_t)m->gqe_max, &s->gqe_metal_len);
                else s->gqe = malloc((size_t)m->gqe_max);
                if (!s->gqe) { fprintf(stderr, "OOM allocating hybrid expert copy\n"); exit(1); }
            }
            s->zcg = s->zcu = s->zcd = NULL;
        }
        uint8_t *b = s->gqe;
        if (!b) { fprintf(stderr, "qwen36: expert slot has no backing storage\n"); exit(1); }
        if (ilv) {   /* read beside, interleave into the slot (each loader thread its buffer) */
            static _Thread_local uint8_t *raw; static _Thread_local int64_t cap;
            const int64_t need = x->eb_g + x->eb_u + x->eb_d;
            if (cap < need) {
                free(raw); raw = malloc((size_t)need); cap = raw ? need : 0;
                if (!raw) { fprintf(stderr, "OOM GGUF expert\n"); exit(1); }
            }
            b = raw;
        }
        if (x->packed) {
            if (gguf_read(&g_gg, x->packed, b, (int64_t)eid * x->stride, x->eb_g + x->eb_u + x->eb_d)) {
                fprintf(stderr, "GGUF: reading layer %d expert %d failed\n", layer, eid); exit(1);
            }
        } else if (gguf_read(&g_gg, x->g, b, (int64_t)eid * x->eb_g, x->eb_g) ||
                   gguf_read(&g_gg, x->u, b + x->eb_g, (int64_t)eid * x->eb_u, x->eb_u) ||
                   gguf_read(&g_gg, x->d, b + x->eb_g + x->eb_u, (int64_t)eid * x->eb_d, x->eb_d)) {
            fprintf(stderr, "GGUF: reading layer %d expert %d failed\n", layer, eid); exit(1);
        }
        if (ilv) {   /* the three matrices' groups of 16 rows on the threads, unless the caller already runs on them */
            const int D = q36_eh(&m->c), I = m->c.inter;
            const int ft[3] = { x->tg, x->tu, x->td }, ht[3] = { x->hg, x->hu, x->hd }, rows[3] = { I, I, D }, cols[3] = { D, D, I };
            const int64_t fo[3] = { 0, x->eb_g, x->eb_g + x->eb_u }, ho[3] = { 0, x->hb_g, x->hb_g + x->hb_u }, fb[3] = { x->eb_g, x->eb_u, x->eb_d };
            int ng[3];
            uint8_t *dst = s->gqe;
            for (int k = 0; k < 3; k++) {
                ng[k] = ht[k] != ft[k] ? rows[k] / 16 : 0;
                if (!ng[k]) memcpy(dst + ho[k], b + fo[k], (size_t)fb[k]);
            }
            #pragma omp parallel for schedule(static) if (!omp_in_parallel())
            for (int j = 0; j < ng[0] + ng[1] + ng[2]; j++) {
                const int k = j < ng[0] ? 0 : j < ng[0] + ng[1] ? 1 : 2, g = j - (k > 0 ? ng[0] : 0) - (k > 1 ? ng[1] : 0);
                const int64_t fr = gq_row_bytes(ft[k], cols[k]), hr = gq_row_bytes(ht[k], cols[k]);
                gq_r16_pack(ht[k], dst + ho[k] + (int64_t)g * 16 * hr, b + fo[k] + (int64_t)g * 16 * fr, 16, cols[k]);
            }
        }
        s->is_int4 = 0;
        q36_slot_i8_stale(s);
        return;
    }
    char nm[256], qsnm[256];
    int la = m->active_of[layer];   /* container stores experts under active index */
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.merged_weight", la, eid);
    snprintf(qsnm, sizeof(qsnm), "model.layers.%d.mlp.experts.%d.qs", la, eid);
    Cfg *cc = &m->c;
    int64_t ng = (int64_t)cc->inter * q36_eh(cc), nd = (int64_t)q36_eh(cc) * cc->inter;
    int64_t want_w = ng + ng + nd;
    int64_t want_s = 2*scale_count_gu(cc) + scale_count_d(cc);
    st_tensor *tw = st_find(&m->S, nm), *ts = st_find(&m->S, qsnm);
    int64_t want_mixed = ng + nd;   /* gate|up packed int4 (ng bytes) + down int8 (nd bytes) */
    if (!tw || (tw->nbytes != want_w && tw->nbytes != want_w / 2 && tw->nbytes != want_mixed)) {
        fprintf(stderr, "%s: expert weight is %lld bytes — expected %lld (int8), %lld (int4) or %lld (int4 gate/up + int8 down)\n",
                nm, (long long)(tw ? tw->nbytes : -1), (long long)want_w, (long long)(want_w / 2), (long long)want_mixed); exit(1); }
    if (!ts || ts->numel != want_s) {
        fprintf(stderr, "%s: scale array is %lld elems — expected %lld (refusing)\n",
                qsnm, (long long)(ts ? ts->numel : -1), (long long)want_s); exit(1); }
    /* int4 detection by ON-DISK SIZE (robust against a mislabeled meta.ebits, e.g. the
       i8 container whose meta says ebits=4 but stores int8).  True int4 packed uint8 is
       exactly N/2 bytes (N = 3*inter*hidden, always even).  Unpack in-place to int8 so the
       rest of the MoE path (matmul_q) is unchanged.  Nibble convention (must match
       c/tools/convert_qwen36.py pack_int4): LOW nibble = element 2k, HIGH nibble = 2k+1;
       each nibble is signed 4-bit (sign-extend if bit3 set). */
    if (tw->nbytes == want_mixed) {
        /* mixed layout: unpack gate|up (2*ng int4 elements in ng bytes) into the
         * slot's g|u block, copy down's int8 rows behind them. No packed copy is
         * kept: the tier does not take this layout yet (main refuses it). */
        static int noted_m = 0;
        if (!noted_m) { fprintf(stderr, "[qwen36] mixed expert layout detected (int4 gate/up, int8 down) — unpacking gate/up to int8 in slot\n"); noted_m = 1; }
        uint8_t *raw = (uint8_t *)malloc((size_t)want_mixed);
        if (!raw) { fprintf(stderr, "OOM reading mixed expert %s\n", nm); exit(1); }
        st_read_raw(&m->S, nm, raw, 1);
        unpack_int4_to_int8(s->g, raw, ng + ng);          /* 2*ng elements from ng bytes */
        memcpy(s->d, raw + ng, (size_t)nd);
        free(raw);
        s->is_int4 = 0;
        free(s->g4); free(s->u4); free(s->d4); s->g4 = s->u4 = s->d4 = NULL;
        st_read_f32(&m->S, qsnm, s->gs, 0);
        return;
    }
    if (tw->nbytes == want_w / 2) {
        static int noted = 0;
        if (!noted) { fprintf(stderr, "[qwen36] int4 packed weights detected — %s\n", s->pw ? (xf_r16(m) ? "kept int4, rows interleaved by 16 for expert_ffn.h (Q36_ILV16=0 keeps the rows)" : "kept int4, repacked planar for expert_ffn.h") : "unpacking to int8 in slot"); noted = 1; }
        /* The packed bytes pass through a block the thread keeps (one per thread
         * that loads experts, 1.5 MB on the 35B, never given back). Allocated and
         * freed for every miss, a block this size is mapped, zeroed and unmapped
         * each time on Windows: measured there, a copy and a repack of 1.5 MB take
         * 0.67 ms with the malloc and the free and 0.09 ms without. */
        static _Thread_local uint8_t *raw; static _Thread_local size_t raw_cap;
        if (raw_cap < (size_t)(want_w / 2)) {
            free(raw); raw = (uint8_t *)malloc((size_t)(want_w / 2)); raw_cap = raw ? (size_t)(want_w / 2) : 0;
        }
        if (!raw) { fprintf(stderr, "OOM reading int4 expert %s\n", nm); exit(1); }
        st_read_raw(&m->S, nm, raw, 1);
        if (s->pw && xf_r16(m)) {
            /* shared kernel, rows interleaved by 16: pairs -> planar beside, then the slot's
             * groups with the scales, on the threads unless the caller already runs on them */
            const int H = q36_eh(cc), I = cc->inter, ngI = I / 16, ngH = H / 16;
            const int64_t gp = ng / 2, scu = scale_count_gu(cc), nsc = 2 * scu + scale_count_d(cc);
            const size_t gbH = xf16_group_bytes(H), gbI = xf16_group_bytes(I);
            static _Thread_local uint8_t *pl; static _Thread_local float *scb; static _Thread_local int64_t pcap;
            if (pcap < 3 * gp + nsc) {
                free(pl); free(scb); pl = malloc((size_t)(3 * gp)); scb = malloc((size_t)nsc * sizeof(float));
                if (!pl || !scb) { fprintf(stderr, "OOM reading int4 expert %s\n", nm); exit(1); }
                pcap = 3 * gp + nsc;
            }
            xf_repack_pairs_signed(pl,          raw,          I, H);
            xf_repack_pairs_signed(pl + gp,     raw + gp,     I, H);
            xf_repack_pairs_signed(pl + 2 * gp, raw + 2 * gp, H, I);
            st_read_f32(&m->S, qsnm, scb, 0);
            const uint8_t *plw = pl; const float *scw = scb; uint8_t *dst = s->pw;
            #pragma omp parallel for schedule(static) if (!omp_in_parallel())
            for (int j = 0; j < 2 * ngI + ngH; j++) {
                if (j < 2 * ngI) {
                    const int k = j / ngI, g = j % ngI;
                    xf16_pack(dst + (size_t)(k * ngI + g) * gbH, plw + k * gp + (size_t)g * 16 * (H / 2), scw + k * scu + (size_t)g * 16 * (H / 64), 16, H);
                } else {
                    const int g = j - 2 * ngI;
                    xf16_pack(dst + (size_t)2 * ngI * gbH + (size_t)g * gbI, plw + 2 * gp + (size_t)g * 16 * (I / 2), scw + 2 * scu + (size_t)g * 16 * (I / 64), 16, I);
                }
            }
            s->is_int4 = 1;
            return;
        }
        if (s->pw) {
            /* shared kernel: pairs -> planar, never int8 */
            int64_t gp = ng / 2;
            xf_repack_pairs_signed(s->pw,          raw,          cc->inter,  q36_eh(cc));
            xf_repack_pairs_signed(s->pw + gp,     raw + gp,     cc->inter,  q36_eh(cc));
            xf_repack_pairs_signed(s->pw + 2 * gp, raw + 2 * gp, q36_eh(cc), cc->inter);
            s->is_int4 = 1;
            st_read_f32(&m->S, qsnm, s->gs, 0);
            return;
        }
        unpack_int4_to_int8(s->g, raw, want_w);
        s->is_int4 = 1;
        /* Free any previous occupant first (LRU slot reuse). */
        free(s->g4); free(s->u4); free(s->d4); s->g4 = s->u4 = s->d4 = NULL;
        /* Keep the packed int4 bytes alongside the unpacked int8 copy only when
         * the CUDA tier is actually running: they are its upload source, and
         * they let slot_ensure_int8() rematerialize an evicted expert whose
         * int8 copy the warmstart freed. Without the tier nothing ever reads
         * them, and keeping them would add ~50% to expert-cache RSS on the
         * recommended gs64 container -- so qt_ready() gates the allocation.
         * Under CUDA=0 that is an inline `return 0` and this costs nothing. */
        if (qt_ready() && qt_experts_on()) {
            int64_t gp = ng / 2, up = ng / 2, dp = nd / 2;   /* gate/up/down packed sizes */
            s->g4 = (uint8_t *)malloc((size_t)gp);
            s->u4 = (uint8_t *)malloc((size_t)up);
            s->d4 = (uint8_t *)malloc((size_t)dp);
            if (!s->g4 || !s->u4 || !s->d4) { fprintf(stderr, "OOM int4-packed %s\n", nm); exit(1); }
            memcpy(s->g4, raw,           (size_t)gp);
            memcpy(s->u4, raw + gp,      (size_t)up);
            memcpy(s->d4, raw + gp + up, (size_t)dp);
        }
    } else {
        s->is_int4 = 0;
        free(s->g4); free(s->u4); free(s->d4); s->g4 = s->u4 = s->d4 = NULL;
        st_read_raw(&m->S, nm, s->g, 1);
    }
    st_read_f32(&m->S, qsnm, s->gs, 0);
}

/* Robust int4 detection by on-disk size of one expert tensor (ignores a possibly
 * mislabeled meta.ebits — cf. load_expert_merged).  Returns 1 if the container
 * stores true int4 packed weights, 0 otherwise.  Used to pick the Vulkan
 * pipeline at init time. */
static int container_layer_is_int4(Model *m, int layer) {
    Cfg *cc = &m->c;
    int64_t ng = (int64_t)cc->inter * q36_eh(cc), nd = (int64_t)q36_eh(cc) * cc->inter;
    int64_t want_w = ng + ng + nd;
    char nm[256];
    snprintf(nm, sizeof(nm),
             "model.layers.%d.mlp.experts.0.merged_weight", layer);
    st_tensor *tw = st_find(&m->S, nm);
    if (!tw) return 0;
    return (tw->nbytes == want_w / 2) ? 1 : 0;
}

/* Rematerialize a slot's int8 block from its packed int4 copy on demand
 * (~0.5 ms, no container access). Needed after the warmstart freed the int8
 * copies of VRAM-resident experts and one of them got LFRU-evicted. */
static void slot_ensure_int8(Model *m, Slot *s) {
    if (s->g || !s->g4) return;
    Cfg *c = &m->c;
    int64_t ng = (int64_t)c->inter * q36_eh(c), nd = (int64_t)q36_eh(c) * c->inter;
    int8_t *w = malloc((size_t)(ng + ng + nd));
    if (!w) { fprintf(stderr, "OOM slot_ensure_int8\n"); exit(1); }
    /* #1271's unpack_int4_to_int8 (branchless, AVX2/NEON/scalar -- see its
     * definition above load_expert_merged, which already uses it for the
     * container's int4 read) instead of this function's own separate scalar
     * copy of the same nibble-unpack math. g4/u4/d4 are three independently
     * malloc'd packed buffers here (unlike load_expert_merged's single
     * contiguous `raw`), so one call per segment. */
    unpack_int4_to_int8(w,           s->g4, ng);
    unpack_int4_to_int8(w + ng,      s->u4, ng);
    unpack_int4_to_int8(w + ng + ng, s->d4, nd);
    s->g = w; s->u = w + ng; s->d = w + ng + ng;
}

/* Experts the VRAM tier evicted since the last token (LFRU and re-plan swaps)
 * lose their VRAM copy, and on an int4 container their int8 copy went at the
 * warmstart; the first CPU miss then pays slot_ensure_int8 (a malloc and a
 * 3 MB unpack) inside the decode step. Rebuilding them here, in parallel and
 * before the layers run, keeps that out of the miss path: measured on the
 * 3070, 2,000 re-plan victims cost ~7 ms/token over the next 300 tokens on
 * the miss path and nothing here. */
static void expert_get(Model *m, int layer, int eid, Slot **out);
static void tier_rebuild_evicted(Model *m) {
    if (!qt_ready()) return;
    int ls[512], es[512];
    int n = qt_evicted_take(ls, es, 512);
    if (n <= 0 || xf_mode(m)) return;   /* planar int4 keeps its RAM copy in every slot */
    #pragma omp parallel for schedule(dynamic, 1)   /* a promotion's few victims a token: every thread one */
    for (int i = 0; i < n; i++) {
        Slot *e; expert_get(m, ls[i], es[i], &e);
        slot_ensure_int8(m, e);
    }
}

/* QT_PREFILL_REPLAN=1: after each prefill layer's routing, hand the tier that
 * layer's counts over the prompt rows (qt_replan), so residents this prompt
 * never routes to make way for the ones it routes to most while the rest of
 * the prefill still computes. Measured on the 3070 (docs/qwen36-cuda-tier.md):
 * +13..37 points decode hit rate over a heat file from other prompts, at equal
 * budget, output unchanged (placement never changes routing). */
static int prefill_replan_on(void) {
    static int on = -1;
    if (on < 0) { const char *p = getenv("QT_PREFILL_REPLAN"); on = p && *p == '1'; }
    return on;
}
static int prefill_replan_cap(void) {
    static int cap = -1;
    if (cap < 0) { const char *p = getenv("QT_PREFILL_REPLAN_MAX"); cap = p ? atoi(p) : 24; if (cap < 0) cap = 0; }
    return cap;
}

/* Segna l'esperto instradato per la bitmap HITS della dashboard. Vive qui,
 * fuori dalla regione QWEN36_NO_MAIN: expert_get la chiama anche nel build
 * del segment adapter, dove il resto della telemetria serve non esiste. */
static pthread_mutex_t g_ehit_mx = PTHREAD_MUTEX_INITIALIZER;
static void ehit_mark(Model *m, int layer, int eid){
    const Cfg *c=&m->c;
    /* The first touch can come from a parallel region (qwen36: the tier
     * warmstart's omp loop calls expert_get from twelve threads at once):
     * one thread published m->ehit while it was still filling the rows and
     * a sibling dereferenced m->ehit[layer] == NULL -- SIGSEGV in about one
     * run in twelve on a CUDA warmstart. Build the table privately, publish
     * it once under a lock (double-checked), and read it with acquire order. */
    uint8_t **ehit=__atomic_load_n(&m->ehit,__ATOMIC_ACQUIRE);
    if(!ehit){
        pthread_mutex_lock(&g_ehit_mx);
        ehit=m->ehit;
        if(!ehit){
            ehit=calloc((size_t)c->n_layers,sizeof(uint8_t*));
            for(int i=0;i<c->n_layers;i++) ehit[i]=calloc((size_t)c->n_experts,1);
            __atomic_store_n(&m->ehit,ehit,__ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_ehit_mx);
    }
    if(layer>=0&&layer<c->n_layers&&eid>=0&&eid<c->n_experts) ehit[layer][eid]=1;
}
/* hold=1 marks the slot busy before the lock drops, so nothing can evict it
 * between this lookup and the caller's slot_release. */
static void expert_fetch(Model *m, int layer, int eid, Slot **out, int hold) {
    ehit_mark(m, layer, eid);   /* tocca solo m->ehit[layer][eid] */
    LCache *lc = &m->cache[layer];
    const int qidx = layer * m->c.n_experts + eid;
retry:
    pthread_mutex_lock(&g_pilot_mx);
    Slot *hit = slot_indexed(m, layer, eid);
    if (hit) {
        m->hits++; hit->used = ++m->clock; *out = hit;
        if (hold) slot_hold(hit);
        pthread_mutex_unlock(&g_pilot_mx); return;
    }
    if (m->is_queued[qidx]) {
        pthread_mutex_unlock(&g_pilot_mx);
        sleep_ms(1);
        goto retry;
    }
    m->miss++;
    Cfg *c = &m->c; Slot *s;
    if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, layer, s); }
    else {
        /* LRU eviction: an unpinned slot first, else the oldest pinned one;
         * never one being loaded or computed from. */
        int lru = slot_victim(lc, layer, 0);
        if (lru < 0) lru = slot_victim(lc, layer, 1);
        while (lru < 0) {
            /* Every slot is held or being loaded. Only this thread holds (the
             * PILOT worker never does) and a moe run holds fewer slots than
             * cap, so with nothing loading a hold leaked: say so, don't hang. */
            int loading = 0;
            for (int i = 0; i < lc->n; i++) if (lc->slots[i].eid < 0) loading = 1;
            if (!loading) { fprintf(stderr, "qwen36: layer %d: all %d expert slots held, none loading\n", layer, lc->n); exit(1); }
            /* EVERY slot is in flight: each buffer is owned by an unlocked pread
             * in the pilot worker (or a demand load) that will publish into it.
             * The old last resort (lru=0) stole such a slot mid-load — two writers
             * racing the same slab, then whichever published last decided the
             * expert id the resident bytes answered to. Wait for a publish instead
             * and rescan; in-flight always drains because a load either finishes
             * or the process is already dead in the water.
             *
             * Taken verbatim from olmoe.c, which this cache derives from and
             * where this exact fallback was deleted for exactly this reason.
             * Reachable whenever cap is smaller than the number of candidates a
             * layer has in flight — PILOT queues up to 128 per layer — i.e. on
             * any small-RAM box, and it corrupts silently rather than crashing. */
            pthread_mutex_unlock(&g_pilot_mx);
            sleep_ms(1);
            pthread_mutex_lock(&g_pilot_mx);
            lru = slot_victim(lc, layer, 1);
        }
        s = &lc->slots[lru]; s->pinned = 0;
        if (vkt_ram_first(layer, s->eid)) vkt_ram_gave();
    }
    cache_hide(m, layer, s); s->used = ++m->clock;
    pthread_mutex_unlock(&g_pilot_mx);
    double t_read0 = now_s();
    load_expert_merged(m, layer, eid, s);
    double t_read = now_s() - t_read0;
    pthread_mutex_lock(&g_pilot_mx);
    m->t_disk += t_read;        /* sotto lock: qui arrivano anche i thread del PILOT */
    cache_publish(m, layer, s, eid); s->pinned = m->is_pinned[layer * c->n_experts + eid]; s->used = ++m->clock;
    if (hold) slot_hold(s);
    *out = s; pthread_mutex_unlock(&g_pilot_mx);
}
static void expert_get(Model *m, int layer, int eid, Slot **out) { expert_fetch(m, layer, eid, out, 0); }
/* expert_get for a caller that computes from the slot after the lock drops:
 * it stays resident until slot_release. */
static Slot *expert_hold(Model *m, int layer, int eid) { Slot *s; expert_fetch(m, layer, eid, &s, 1); return s; }

/* Promote a pinned mmap-backed expert to an owned RAM copy without holding the
 * global cache mutex during the weight copy. The caller's slot remains indexed;
 * the mmap bytes are immutable and remain valid for readers that already captured
 * their pointers. Publication is rechecked under the mutex after the copy. */
static void q36_hybrid_promote(Model *m, int layer, int eid, Slot *s) {
    if (!m || !s || !m->gqx || !m->is_pinned) return;
    const GqExp *x = &m->gqx[layer];
    if (gguf_expert_ilv(x)) return;
    const uint8_t *src[3] = { s->zcg, s->zcu, s->zcd };
    if (!src[0] || !src[1] || !src[2]) return;
    const int64_t off[3] = { 0, x->hb_g, x->hb_g + x->hb_u };
    const int64_t len[3] = { x->hb_g, x->hb_u, x->hb_d };
    size_t registered_len = 0;
    uint8_t *copy = q36_iq2_metal_enabled()
        ? q36_iq2_gq_alloc((size_t)m->gqe_max, &registered_len)
        : malloc((size_t)m->gqe_max);
    if (!copy) return; /* retain mmap mode on allocation pressure */
    for (int k = 0; k < 3; k++) memcpy(copy + off[k], src[k], (size_t)len[k]);
    pthread_mutex_lock(&g_pilot_mx);
    if (slot_indexed(m, layer, eid) == s && s->zcg == src[0] && s->zcu == src[1] && s->zcd == src[2]) {
        s->gqe = copy;
        s->gqe_metal_len = registered_len;
        s->zcg = s->zcu = s->zcd = NULL;
        s->is_int4 = 0;
        q36_slot_i8_stale(s);
        copy = NULL;
    }
    pthread_mutex_unlock(&g_pilot_mx);
    q36_iq2_gq_free(copy, registered_len);
}

static void pin_hot_experts(Model *m) {
    Cfg *c = &m->c;
    if ((m->hot_n <= 0 && m->hybrid_hot_n <= 0) || m->hot_pinned) return;
    m->hot_pinned = 1;
    int is_hybrid = m->hybrid_hot_n > 0;
    int is_dynamic = !is_hybrid && (m->hot_n >= 100);
    double thresh = is_dynamic ? (double)m->hot_n / 1000.0 : 0.0;
    int pinned_total = 0;
    for (int l = 0; l < c->n_layers; l++) {
        uint32_t *freq_l = m->freq + (int64_t)l * c->n_experts;
        uint64_t layer_total = 0;
        for (int e = 0; e < c->n_experts; e++) layer_total += freq_l[e];
        if (layer_total == 0) continue;
        int max_pin = m->cache[l].cap - 8; if (max_pin < 4) max_pin = 4;
        int hn = is_hybrid ? m->hybrid_hot_n :
                 is_dynamic ? max_pin : (m->hot_n < c->n_experts ? m->hot_n : c->n_experts);
        if (is_hybrid && hn > m->cache[l].cap) hn = m->cache[l].cap;
        if (hn > c->n_experts) hn = c->n_experts;
        if (hn > 256) hn = 256;
        int hot_eids[256], actual_hn = 0;
        for (int k = 0; k < hn; k++) {
            int best = -1; uint32_t bv = 0;
            for (int e = 0; e < c->n_experts; e++) {
                int already = 0;
                for (int j = 0; j < k; j++) if (hot_eids[j] == e) { already = 1; break; }
                if (!already && freq_l[e] > bv) { bv = freq_l[e]; best = e; }
            }
            if (best < 0 || bv == 0) break;
            if (is_dynamic && bv < thresh * layer_total) break;
            hot_eids[k] = best; actual_hn++;
        }
        for (int k = 0; k < actual_hn; k++) {
            int eid = hot_eids[k];
            m->is_pinned[l * c->n_experts + eid] = 1;
            int found = 0;
            Slot *promote = NULL;
            pthread_mutex_lock(&g_pilot_mx);
            Slot *resident = slot_indexed(m, l, eid);
            if (resident) {
                resident->pinned = 1; found = 1;
                if (is_hybrid && resident->zcg && !slot_busy(resident)) {
                    promote = resident;
                    slot_hold(resident);
                }
            }
            pthread_mutex_unlock(&g_pilot_mx);
            if (promote) {
                q36_hybrid_promote(m, l, eid, promote);
                slot_release(promote);
            }
            if (!found && g_pilot > 0) {
                ensure_pilot_worker_started(m);
                unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
                unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                int gidx = l * c->n_experts + eid;
                pthread_mutex_lock(&g_pilot_mx);
                int already = m->is_queued[gidx];
                if (!already && w - r < 4096) {
                    pilot_q[w & 4095].l = l; pilot_q[w & 4095].e = eid; m->is_queued[gidx] = 1;
                    __atomic_store_n(&pilot_w, w + 1, __ATOMIC_RELEASE);
                }
                pthread_mutex_unlock(&g_pilot_mx);
            }
            pinned_total++;
        }
    }
    fprintf(stderr, "[HOT] Pinned %d experts (top-%d/layer) after %d warmup tokens\n", pinned_total, m->hot_n, m->freq_token_count);
}

/* COLIBRI_RESIDENT: after prefill (mode 1) and continuously through decode (mode 2),
 * pin every expert this prompt routed to, so the CPU LRU never evicts their RAM
 * slots. `quiet` suppresses the log line when nothing new was pinned
 * (used for the per-token mid-decode calls). A per-layer pin budget = cap prevents
 * pinning more experts than fit in the cache (which would deadlock the LRU). */
static int apply_resident(Model *m, int quiet) {
    Cfg *c = &m->c;
    int newly = 0, over = 0;
    for (int l = 0; l < c->n_layers; l++) {
        uint8_t *row = m->seen + (int64_t)l * c->n_experts;
        int cap = m->cache[l].cap;
        int already = 0;
        for (int e = 0; e < c->n_experts; e++) if (m->is_pinned[l * c->n_experts + e]) already++;
        int budget = cap - already;                 /* free pin slots in this layer */
        int seen = 0;
        for (int e = 0; e < c->n_experts; e++) {
            if (!row[e]) continue;
            seen++;
            if (m->is_pinned[l * c->n_experts + e]) continue;   /* already pinned */
            if (budget <= 0) { over++; continue; }             /* layer full, skip */
            m->is_pinned[l * c->n_experts + e] = 1;
            newly++; budget--;
        }
        if (seen > cap) over += seen - cap;
        LCache *lc = &m->cache[l];
        for (int i = 0; i < lc->n; i++)
            if (lc->slots[i].eid >= 0 && row[lc->slots[i].eid])
                lc->slots[i].pinned = 1;
    }
    if (!quiet || newly > 0)
        fprintf(stderr, "[RESIDENT] Pinned %d new experts (CPU no-evict -> GPU resident)%s\n",
                newly, over > 0 ? " | WARN: exceed per-layer cap, raise cap for full coverage" : "");
    return newly;
}

/* ---------- RoPE: applied to the FIRST rope_dim dims of each head (Qwen3 partial rope) ---------- */
static void rope_head_partial(float *x, int pos, int rope_dim, int head_dim, float theta) {
    int h = rope_dim / 2;
    for (int j = 0; j < h; j++) {
        float inv = powf(theta, -2.0f * j / rope_dim);
        float ang = pos * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}

/* LFM3's rotation (HF Lfm3RotaryEmbedding, zero-tailed): the pairs (j, j + hd/2) of the first
 * nrot frequencies of the whole head, theta^(-2j/hd); the others stay as they are. With
 * nrot = hd/2 it is rope_head_partial over the head, operation for operation. */
static void rope_head_zt(float *x, int pos, int hd, int nrot, float theta) {
    int h = hd / 2;
    for (int j = 0; j < nrot && j < h; j++) {
        float inv = powf(theta, -2.0f * j / hd);
        float ang = pos * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}

/* The same rotation with a position per axis (interleaved M-RoPE, see Cfg).
 * With the three positions equal it is rope_head_partial, operation for
 * operation. */
static void rope_head_mrope(float *x, const int pos3[3], const int sec[3], int rope_dim, float theta) {
    int h = rope_dim / 2;
    for (int j = 0; j < h; j++) {
        int axis = (j % 3 == 1 && j < 3 * sec[1]) ? 1 : (j % 3 == 2 && j < 3 * sec[2]) ? 2 : 0;
        float inv = powf(theta, -2.0f * j / rope_dim);
        float ang = pos3[axis] * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}
static inline void mrope_at(const Model *m, int p, int pos3[3]) {
    if (m->mpos && p >= 0 && p < m->mpos_len) {
        pos3[0] = m->mpos[(size_t)p * 3]; pos3[1] = m->mpos[(size_t)p * 3 + 1]; pos3[2] = m->mpos[(size_t)p * 3 + 2];
    } else pos3[0] = pos3[1] = pos3[2] = p + m->rope_delta;
}

/* The C15 sgemm pass itself: causal row-blocks of up to 512 query rows per head.
 * No query packing is needed: cblas's lda covers the [S][H][hd] layout's stride,
 * and the context sgemm writes straight into ctx's strided per-head rows via
 * ldc. blk holds one block's scores (and then its probabilities) over the full
 * causal column range [0, pos_base+s1); columns past a row's own position are
 * zeroed after the softmax so the context contraction skips them, exactly what
 * the scalar loop's `t <= qpos` bound does. The scale is folded into the score
 * sgemm's alpha, so the softmax sees the scaled scores as the engine does. */
static void q36_attn_prefill_sgemm(Model *m, int layer, const float *query, float *ctx,
                                   int S, int pos_base) {
    Cfg *c = &m->c;
    int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, kvd = c->k_head_dim;
    int q_per_kv = H / KV;
    int T = pos_base + S;                      /* rows [0, T) hold every key this call reads */
    int rbmax = S < 512 ? S : 512;
    const float scale = 1.f / sqrtf((float)hd);
    const int chk = q36_attn_sgemm_check();
    /* widen the cache's K and V rows once: the same bits the scalar path reads
     * per dot, unpacked one row at a time into contiguous [T][kvd] per kv head */
    float *Kf = falloc((int64_t)KV*T*kvd), *Vf = falloc((int64_t)KV*T*kvd);
    const void *Kl = m->K[layer], *Vl = m->V[layer];
    for (int kvh = 0; kvh < KV; kvh++) {
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            int64_t ki = q36_kv_at(m, layer, kvh, t);
            if (q36_kv16()) {
                kv16_unpack(Kf + ((int64_t)kvh*T + t)*kvd, (const uint16_t *)Kl + ki, kvd);
                kv16_unpack(Vf + ((int64_t)kvh*T + t)*kvd, (const uint16_t *)Vl + ki, kvd);
            } else {
                memcpy(Kf + ((int64_t)kvh*T + t)*kvd, (const float *)Kl + ki, (size_t)kvd*sizeof(float));
                memcpy(Vf + ((int64_t)kvh*T + t)*kvd, (const float *)Vl + ki, (size_t)kvd*sizeof(float));
            }
        }
    }
    float *blk = falloc((int64_t)rbmax*T);
    float *scr = chk ? falloc((int64_t)T) : NULL;      /* check mode's scalar reference row */
    float *cxr = chk ? falloc((int64_t)rbmax*kvd) : NULL;   /* check mode's per-row scalar ctx */

    double sc_abs = 0, sc_rel = 0, cx_abs = 0, cx_rel = 0;
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / q_per_kv;
        const float *Kk = Kf + (int64_t)kvh*T*kvd, *Vk = Vf + (int64_t)kvh*T*kvd;
        for (int s0 = 0; s0 < S; s0 += rbmax) {
            int rb = S - s0 < rbmax ? S - s0 : rbmax;
            int s1 = s0 + rb;
            int ncol = pos_base + s1;          /* row s attends t <= pos_base+s < ncol */
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rb, ncol, hd,
                        scale, query + ((int64_t)s0*H + hh)*hd, H*hd, Kk, kvd, 0.0f, blk, ncol);
            if (chk) {
                /* the scalar reference scores for this block, straight from the
                 * cache: the engine's exact q36_kv_dot calls, compared BEFORE the
                 * softmax touches blk. The scalar probs and ctx rows are kept for
                 * the ctx comparison after the context sgemm below. */
                for (int i = 0; i < rb; i++) {
                    int s = s0 + i, qp = pos_base + s;
                    const float *qv = query + ((int64_t)s*H + hh)*hd;
                    float mx = 0;
                    for (int t = 0; t <= qp; t++) {
                        scr[t] = q36_kv_dot(qv, Kl, q36_kv_at(m, layer, kvh, t), kvd) * scale;
                        float d = fabsf(scr[t] - blk[(int64_t)i*ncol + t]);
                        if (d > sc_abs) sc_abs = d;
                        if (fabsf(scr[t]) > mx) mx = fabsf(scr[t]);
                    }
                    for (int t = 0; t <= qp; t++) {
                        float r = fabsf(scr[t] - blk[(int64_t)i*ncol + t]) / (mx > 0 ? mx : 1);
                        if (r > sc_rel) sc_rel = r;
                    }
                    softmax_row(scr, qp + 1);
                    float *cr = cxr + (int64_t)i*kvd;
                    for (int dd = 0; dd < kvd; dd++) cr[dd] = 0;
                    for (int t = 0; t <= qp; t++)
                        q36_kv_axpy(cr, scr[t], Vl, q36_kv_at(m, layer, kvh, t), kvd);
                }
            }
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < rb; i++) {
                float *row = blk + (int64_t)i*ncol;
                softmax_row(row, pos_base + s0 + i + 1);
                for (int t = pos_base + s0 + i + 1; t < ncol; t++) row[t] = 0.f;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rb, kvd, ncol,
                        1.0f, blk, ncol, Vk, kvd, 0.0f,
                        ctx + ((int64_t)s0*H + hh)*hd, H*hd);
            if (chk) {
                for (int i = 0; i < rb; i++) {
                    int s = s0 + i;
                    const float *cr = cxr + (int64_t)i*kvd;
                    float mxc = 0;
                    for (int dd = 0; dd < kvd; dd++) if (fabsf(cr[dd]) > mxc) mxc = fabsf(cr[dd]);
                    for (int dd = 0; dd < kvd; dd++) {
                        float d = fabsf(cr[dd] - ctx[((int64_t)s*H + hh)*hd + dd]);
                        if (d > cx_abs) cx_abs = d;
                        float r = d / (mxc > 0 ? mxc : 1);
                        if (r > cx_rel) cx_rel = r;
                    }
                }
            }
        }
    }
    if (chk)
        fprintf(stderr, "[qwen36] attn-sgemm check layer %d: scores maxdiff abs %.3e rel %.3e | ctx abs %.3e rel %.3e\n",
                layer, sc_abs, sc_rel, cx_abs, cx_rel);
    free(Kf); free(Vf); free(blk); free(scr); free(cxr);
}

/* Gated Attention (GQA) matching HF Qwen3_5MoeAttention:
 *  - q_proj outputs query(head_dim) ++ attn_output_gate(head_dim); k/v are head_dim.
 *  - per-head q/k RMSNorm (weight [head_dim], 1.0+weight).
 *  - partial RoPE on the first rotary_dim dims of each head (text: mRoPE == standard).
 *  - scale = head_dim^-0.5; GQA repeat_kv.
 *  - attn_out = attn_out * sigmoid(gate), then o_proj (input dim = q_heads*head_dim). */
static void attention(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out) {
    Cfg *c = &m->c;
    int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, D = c->hidden;
    int kvd = c->k_head_dim;
    int qdim = c->q_head_dim;                  /* per-head q total (query+gate) */
    int q_out = H * qdim;                      /* q_proj output dim */
    int kv_out = KV * kvd;                     /* k/v_proj output dim */
    int q_per_kv = H / KV;
    int rotary = c->rotary_dim;
    /* HF always chunks q_proj output into query(head_dim) ++ gate(head_dim),
     * regardless of the attn_output_gate config flag -- so split whenever the
     * q per-head dim exceeds the (k/v) head dim. */
    int gate_dim = (qdim > hd) ? (qdim - hd) : 0;
    float *q = falloc((int64_t)S*q_out);
    float *k = falloc((int64_t)S*kv_out);
    float *vv= falloc((int64_t)S*kv_out);
    /* The projections the tier placed answer from VRAM for the whole batch,
     * with one backend call per matrix; unavailable handles use CPU matmul. */
    if (!qtd_batch(l->qth_q, q, x, S, D, q_out))   matmul_d(q, x, &l->q, S, D, q_out);
    if (!qtd_batch(l->qth_k, k, x, S, D, kv_out))  matmul_d(k, x, &l->k, S, D, kv_out);
    if (!qtd_batch(l->qth_v, vv, x, S, D, kv_out)) matmul_d(vv, x, &l->v, S, D, kv_out);
    /* split q into query (first hd) and gate (next gate_dim), both per head */
    float *query = falloc((int64_t)S*H*hd);
    float *gate  = gate_dim ? falloc((int64_t)S*H*gate_dim) : NULL;   /* qwen3_moe: no gate */
    for (int s = 0; s < S; s++) {
        for (int hh = 0; hh < H; hh++) {
            const float *qs = q + (int64_t)s*q_out + hh*qdim;
            memcpy(query + ((int64_t)s*H + hh)*hd, qs, hd*sizeof(float));
            if (gate_dim) memcpy(gate + ((int64_t)s*H + hh)*gate_dim, qs + hd, gate_dim*sizeof(float));
        }
    }
    const Q36Row *mr = m->mux_rows;   /* a multiplexed step: each row's own conversation and position */
    const int nope = c->nope_layer && c->nope_layer[layer];   /* Flint: a layer without RoPE */
    /* LFM3: a sliding layer rotates every frequency at theta_swa, a full one the first rot_full at theta */
    const int lswa = c->lfm3 && c->win_layer && c->win_layer[layer];
    const int lrot = c->lfm3 ? (lswa ? hd / 2 : c->rot_full) : 0;
    const float ltheta = lswa ? c->theta_swa : c->theta;
    for (int s = 0; s < S; s++) {
        int pos = mr ? mr[s].pos : pos_base + s;
        /* the rope of the row's conversation: an image turn's decode rows sit at
         * pos + rope_delta on every axis (mrope_at past the prompt) */
        int mrope = mr ? (mr[s].seq->mpos || mr[s].seq->rope_delta) : (m->mpos || m->rope_delta);
        int p3[3];
        if (mrope) { if (mr) p3[0] = p3[1] = p3[2] = pos + mr[s].seq->rope_delta; else mrope_at(m, pos, p3); }
        for (int hh = 0; hh < H; hh++) {
            float *qh = query + ((int64_t)s*H + hh)*hd;
            if (l->qn) rmsnorm_row(qh, qh, l->qn, hd, c->eps);
            if (nope) continue;
            if (c->lfm3) rope_head_zt(qh, pos, hd, lrot, ltheta);
            else if (mrope) rope_head_mrope(qh, p3, c->mrope_section, rotary, c->theta);
            else rope_head_partial(qh, pos, rotary, hd, c->theta);
        }
        for (int kvh = 0; kvh < KV; kvh++) {
            float *kh = k + (int64_t)s*KV*kvd + kvh*kvd;
            if (l->kn) rmsnorm_row(kh, kh, l->kn, kvd, c->eps);
            if (nope) continue;
            if (c->lfm3) rope_head_zt(kh, pos, kvd, lrot, ltheta);
            else if (mrope) rope_head_mrope(kh, p3, c->mrope_section, rotary, c->theta);
            else rope_head_partial(kh, pos, rotary, kvd, c->theta);
        }
    }
    /* the step's K and V as the cache keeps them (float16, q36_kv16), before anything reads them:
     * a row reads the same numbers from here as from the cache */
    if (q36_kv16()) { kv16_round(k, (int64_t)S*KV*kvd); kv16_round(vv, (int64_t)S*KV*kvd); }
    float scale = 1.f / sqrtf((float)hd);
    const int win = c->win_layer && c->win_layer[layer] ? c->window : 0;
    /* A sliding layer's ring (q36_kv_rows): the step's own rows are read from k/vv, where
     * the cache would have them, and go into the ring after the scores; written first, the
     * later rows of a long step would overwrite rows its earlier rows still see. */
    const int ring = q36_kv_rows(m, layer) != m->max_t ? m->kv_ring : 0;
    if (!ring)
        for (int s = 0; s < S; s++) for (int kvh = 0; kvh < KV; kvh++) {
            int t = mr ? mr[s].pos : pos_base + s;
            void *Kl = mr ? mr[s].seq->K[layer] : m->K[layer], *Vl = mr ? mr[s].seq->V[layer] : m->V[layer];
            q36_kv_put(Kl, q36_kv_at(m, layer, kvh, t), k + (int64_t)s*KV*kvd + kvh*kvd, kvd);
            q36_kv_put(Vl, q36_kv_at(m, layer, kvh, t), vv + (int64_t)s*KV*kvd + kvh*kvd, kvd);
        }
    else
        for (int s = 0; s < (mr ? S : 1); s++) {   /* the rows before the step's: still in the ring */
            int p = mr ? mr[s].pos : pos_base;
            if (!q36_ring_holds(mr ? mr[s].seq->ring_pos : m->ring_pos, ring, p - win + 1, p)) {
                fprintf(stderr, "[qwen36] layer %d: the KV ring no longer holds the window before position %d "
                                "(a rewind past its %d spare rows)\n", layer, p, ring - win);
                exit(1);
            }
        }
    float *ctx = falloc((int64_t)S*H*hd);
    int rbn = q36_attn_rowblock();
    if (q36_attn_sgemm() && !mr && !g_q36_rowwise && !ring && !win && !l->sinks
        && hd == kvd && S > 1) {
        /* C15 sgemm prefill attention (Q36_ATTN_SGEMM=1): the two GEMM-shaped
         * passes go to Accelerate. Not bit-exact by design -- the tolerance
         * contract is the correctness gate (see the helper's comment above).
         * Runs serially here: cblas_sgemm drives its own thread pool.  The
         * ledger therefore records the engine-side wall only (team=1, no
         * worker bodies): Accelerate's internal topology is not ours to claim. */
        double _xp_sg = q36_exec_begin();
        q36_attn_prefill_sgemm(m, layer, query, ctx, S, pos_base);
        q36_exec_end(XPRE_ATTN_SGEMM, _xp_sg, 1);
    } else if (rbn >= 2 && !mr && !ring && !win && !l->sinks && S > 1) {
        /* Row-blocked prefill attention (Q36_ATTN_ROWBLOCK=N): the score and
         * context passes handle N query rows per trip over the cache, so each
         * K/V row is read ~N times less (16 q-heads share each of the 2 KV
         * heads here, and the old loop re-read every row per (head, prompt
         * row) pair — the measured prefill attention is bandwidth-bound on
         * exactly that traffic). Bit-exactness by construction: every score
         * is still the same per-pair q36_kv_dot, softmax_row sees the same
         * values in the same per-row order, and each row's context keeps its
         * ascending-t accumulation; only the order of independent pairs
         * changes, so outputs must stay identical (fixture oracles + A/B).
         * Decode (S==1), multiplexed rows, ring/window layers and sinks keep
         * the original loop below. */
        int nth = 1;
#ifdef _OPENMP
        nth = omp_get_max_threads();
#endif
        float *scb = falloc((int64_t)rbn * nth * m->kv_cap);
        int _xreg = q36_prefill_active() ? XPRE_ATTN : XVERIFY_ATTN;
        double _xp = q36_exec_begin();
        int _xteam = 1;
        #pragma omp parallel
        {
        int _xtid = 0;
#ifdef _OPENMP
        _xtid = omp_get_thread_num();
        if (_xtid == 0) _xteam = omp_get_num_threads();
#endif
        double _xb = q36_exec_begin();
        #pragma omp for collapse(2) schedule(static) nowait
        for (int hh = 0; hh < H; hh++) {
            for (int s0 = 0; s0 < S; s0 += rbn) {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                float *sc = scb + ((int64_t)tid * rbn) * m->kv_cap;
                int kvh = hh / q_per_kv;
                const void *Kl = m->K[layer], *Vl = m->V[layer];
                int rb = S - s0 < rbn ? S - s0 : rbn;
                int qmax = pos_base + s0 + rb - 1;
                /* scores: the K row is loaded once for the block's query rows */
                for (int t = 0; t <= qmax; t++) {
                    int64_t ki = q36_kv_at(m, layer, kvh, t);
                    int i0 = t - pos_base - s0;
                    if (i0 < 0) i0 = 0;
                    for (int i = i0; i < rb; i++)
                        sc[(int64_t)i * m->kv_cap + t] =
                            q36_kv_dot(query + ((int64_t)(s0+i)*H + hh)*hd, Kl, ki, kvd) * scale;
                }
                for (int i = 0; i < rb; i++)
                    softmax_row(sc + (int64_t)i * m->kv_cap, pos_base + s0 + i + 1);
                /* context: per row ascending t, as the reference loop writes it */
                for (int i = 0; i < rb; i++) {
                    float *cx = ctx + ((int64_t)(s0+i)*H + hh)*hd;
                    for (int dd = 0; dd < kvd; dd++) cx[dd] = 0;
                }
                for (int t = 0; t <= qmax; t++) {
                    int64_t vi = q36_kv_at(m, layer, kvh, t);
                    int i0 = t - pos_base - s0;
                    if (i0 < 0) i0 = 0;
                    for (int i = i0; i < rb; i++)
                        q36_kv_axpy(ctx + ((int64_t)(s0+i)*H + hh)*hd,
                                    sc[(int64_t)i * m->kv_cap + t], Vl, vi, kvd);
                }
            }
        }
        q36_exec_worker(_xreg, _xtid, _xb);
        #pragma omp barrier
        }
        q36_exec_end(_xreg, _xp, _xteam);
        free(scb);
    } else if (S == 1 && !mr && !ring && !win && !l->sinks && hd == kvd &&
               q36_attn_gqa_tile() == 2 && q_per_kv % 2 == 0) {
        /* C29's bit-exact GQA decode traversal.  For the approved two-head
         * tile there are eight independent tasks (2 KV heads x 4 tiles), so
         * OMP=6 remains occupied while each task consumes a K/V cache row for
         * both queries before advancing in time.  Do not use this for any
         * special attention form until it has its own gate. */
        const int gt = q36_attn_gqa_tile(), qpos = pos_base;
        #pragma omp parallel for schedule(static)
        for (int task = 0; task < KV * (q_per_kv / gt); task++) {
            int kvh = task / (q_per_kv / gt);
            int h0 = (task % (q_per_kv / gt)) * gt;
            const void *Kl = m->K[layer], *Vl = m->V[layer];
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int t0 = 0;
            const float *qbase = query + (int64_t)(kvh*q_per_kv + h0)*hd;
            /* Two score rows per worker were allocated with the normal
             * scratch.  They cannot alias another worker's row. */
            float *scbase = m->attn_sc + (int64_t)tid * gt * m->kv_cap;
            for (int t = t0; t <= qpos; t++) {
                int64_t ki = q36_kv_at(m, layer, kvh, t);
                for (int j = 0; j < gt; j++)
                    scbase[(int64_t)j * m->kv_cap + t] =
                        q36_kv_dot(qbase + (int64_t)j*hd, Kl, ki, kvd) * scale;
            }
            for (int j = 0; j < gt; j++)
                softmax_row(scbase + (int64_t)j*m->kv_cap + t0, qpos + 1 - t0);
            float *cxbase = ctx + (int64_t)(kvh*q_per_kv + h0)*hd;
            for (int j = 0; j < gt; j++)
                for (int dd = 0; dd < kvd; dd++) cxbase[(int64_t)j*hd + dd] = 0;
            for (int t = t0; t <= qpos; t++) {
                int64_t vi = q36_kv_at(m, layer, kvh, t);
                for (int j = 0; j < gt; j++)
                    q36_kv_axpy(cxbase + (int64_t)j*hd,
                                scbase[(int64_t)j*m->kv_cap + t], Vl, vi, kvd);
            }
        }
    } else {
    int _xreg = S == 1 ? XDEC_ATTN
                       : (q36_prefill_active() ? XPRE_ATTN : XVERIFY_ATTN);
    double _xp = q36_exec_begin();
    int _xteam = 1;
    #pragma omp parallel
    {
    int _xtid = 0;
#ifdef _OPENMP
    _xtid = omp_get_thread_num();
    if (_xtid == 0) _xteam = omp_get_num_threads();
#endif
    double _xb = q36_exec_begin();
    #pragma omp for collapse(2) schedule(static) nowait
    for (int hh = 0; hh < H; hh++) {
        for (int s = 0; s < S; s++) {
            int kvh = hh / q_per_kv;
            int qpos = mr ? mr[s].pos : pos_base + s;
            const void *Kl = mr ? mr[s].seq->K[layer] : m->K[layer], *Vl = mr ? mr[s].seq->V[layer] : m->V[layer];
            const float *qv = query + ((int64_t)s*H + hh)*hd;
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            float *sc = m->attn_sc + (int64_t)tid * m->kv_cap;
            /* a sliding-window layer (Flint) sees the window's rows, its own included */
            int t0 = win > 0 && qpos - win + 1 > 0 ? qpos - win + 1 : 0;
            /* from tb on, the step's own rows (a ring's, from the scratch): a multiplexed
             * row's is itself, the others' from pos_base */
            int sp0 = mr ? qpos : pos_base, tb = ring ? (sp0 > t0 ? sp0 : t0) : qpos + 1;
            const float *Kb = k + (int64_t)(mr ? s : 0)*KV*kvd + kvh*kvd, *Vb = vv + (int64_t)(mr ? s : 0)*KV*kvd + kvh*kvd;
            for (int t = t0; t <= qpos; t++) {
                float acc = t < tb ? q36_kv_dot(qv, Kl, q36_kv_at(m, layer, kvh, t), kvd)
                                   : dot_f32_lanes(qv, Kb + (int64_t)(t - sp0)*KV*kvd, kvd);
                sc[t] = acc * scale;
            }
            if (l->sinks) {   /* Flint: the head's sink is one more logit in the denominator, with no value */
                float mx = l->sinks[hh];
                for (int t = t0; t <= qpos; t++) if (sc[t] > mx) mx = sc[t];
                float sum = expf(l->sinks[hh] - mx);
                for (int t = t0; t <= qpos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                float inv = 1.f / sum;
                for (int t = t0; t <= qpos; t++) sc[t] *= inv;
            } else softmax_row(sc + t0, qpos + 1 - t0);
            float *cx = ctx + ((int64_t)s*H + hh)*hd;
            for (int dd = 0; dd < kvd; dd++) cx[dd] = 0;
            for (int t = t0; t <= qpos; t++) {
                float a = sc[t];
                if (t < tb) { q36_kv_axpy(cx, a, Vl, q36_kv_at(m, layer, kvh, t), kvd); continue; }
                const float *vrow = Vb + (int64_t)(t - sp0)*KV*kvd;
                for (int dd = 0; dd < kvd; dd++) cx[dd] += a * vrow[dd];
            }
        }
    }
    q36_exec_worker(_xreg, _xtid, _xb);
    #pragma omp barrier
    }
    q36_exec_end(_xreg, _xp, _xteam);
    }
    if (ring)   /* the step's rows into the ring: its last `ring` (an earlier one would be overwritten here) */
        for (int s = !mr && S > ring ? S - ring : 0; s < S; s++) {
            int t = mr ? mr[s].pos : pos_base + s;
            void *Kl = mr ? mr[s].seq->K[layer] : m->K[layer], *Vl = mr ? mr[s].seq->V[layer] : m->V[layer];
            for (int kvh = 0; kvh < KV; kvh++) {
                q36_kv_put(Kl, q36_kv_at(m, layer, kvh, t), k + (int64_t)s*KV*kvd + kvh*kvd, kvd);
                q36_kv_put(Vl, q36_kv_at(m, layer, kvh, t), vv + (int64_t)s*KV*kvd + kvh*kvd, kvd);
            }
            int *rp = mr ? mr[s].seq->ring_pos : m->ring_pos;
            if (rp) rp[t % ring] = t;
        }
    /* Muse Spark: every head's output normalised, and the gate its own projection of the
     * attention's input (attn_gate), H x hd wide like the heads */
    if (c->muse) {
        for (int64_t r = 0; r < (int64_t)S*H; r++) rmsnorm_plain(ctx + r*hd, ctx + r*hd, hd, c->eps);
        if (l->ag.O) {
            gate = falloc((int64_t)S*H*hd); gate_dim = hd;
            if (!qtd_batch(l->qth_ag, gate, x, S, D, H*hd)) matmul_d(gate, x, &l->ag, S, D, H*hd);
        }
    }
    /* LFM3: one gate per head, its own projection of the attention's input (attn_gate, D -> H),
     * spread over the head's hd outputs */
    if (c->lfm3 && l->ag.O) {
        float *hg = falloc((int64_t)S*H);
        if (!qtd_batch(l->qth_ag, hg, x, S, D, H)) matmul_d(hg, x, &l->ag, S, D, H);
        gate = falloc((int64_t)S*H*hd); gate_dim = hd;
        for (int64_t r = 0; r < (int64_t)S*H; r++) for (int dd = 0; dd < hd; dd++) gate[r*hd + dd] = hg[r];
        free(hg);
    }
    /* apply attn_output_gate: attn_out *= sigmoid(gate). Without a gate (Qwen3 MoE)
     * the output passes as it is: a missing gate is not sigmoid(0) = 0.5. */
    float *ag = falloc((int64_t)S*H*hd);
    for (int s = 0; s < S; s++) for (int hh = 0; hh < H; hh++) for (int dd = 0; dd < hd; dd++) {
        int o = ((int64_t)s*H + hh)*hd + dd;
        ag[o] = gate_dim ? ctx[o] * (1.f / (1.f + expf(-gate[o]))) : ctx[o];
    }
    if (!qtd_batch(l->qth_o, out, ag, S, H*hd, D)) matmul_d(out, ag, &l->o, S, H*hd, D);
    free(q); free(k); free(vv); free(query); free(gate); free(ctx); free(ag);
}

/* Batch the CPU shared expert across prompt rows.  The three resident matrices
 * are otherwise traversed S times even though every row uses the same weights.
 * Decode (S=1) stays on the scalar matmul_d -> matmul_q path above.  Long
 * prompts are chunked so the additional activations consume at most 32 MiB;
 * QWEN_SHARED_BATCH=0 is an exact scalar A/B switch, while a positive value
 * sets a smaller row cap. */
static int qwen_shared_batch_rows(int S, int D, int I) {
    if (S <= 1) return 1;
    const char *env = getenv("QWEN_SHARED_BATCH");
    if (env) {
        int requested = atoi(env);
        if (requested <= 0) return 1;
        if (requested < S) S = requested;
    }
    int64_t row_bytes = ((int64_t)2*I + D) * (int64_t)sizeof(float);
    int64_t bounded = (32LL << 20) / (row_bytes > 0 ? row_bytes : 1);
    if (bounded < 1) bounded = 1;
    if (S > bounded) S = (int)bounded;
    return S;
}

static void qwen_shared_experts_cpu(Model *m, Layer *l, const float *x, int S,
                                    float *out, float *g, float *u, float *hh) {
    Cfg *c=&m->c; int D=c->hidden, I=l->sh_I;
    if (I <= 0) return;   /* no shared expert (qwen3_moe) */
    int B=qwen_shared_batch_rows(S,D,I);
    double _ts=tm_now();
    if (B == 1) {
        for (int s=0;s<S;s++) {
            const float *xs=x+(int64_t)s*D;
            if(!qtd(l->qth_shg,g,xs,D,I)) matmul_d(g,xs,&l->sh_g,1,D,I);
            if(!qtd(l->qth_shu,u,xs,D,I)) matmul_d(u,xs,&l->sh_u,1,D,I);
            for(int i=0;i<I;i++){float sv=g[i];g[i]=(sv/(1.f+expf(-sv)))*u[i];}
            if(!qtd(l->qth_shd,hh,g,I,D)) matmul_d(hh,g,&l->sh_d,1,I,D);
            float sgate=1.f;
            if(l->sh_gate){float sg=0.f;for(int i=0;i<D;i++)sg+=xs[i]*l->sh_gate[i];sgate=1.f/(1.f+expf(-sg));}
            float *os=out+(int64_t)s*D;
            for(int d=0;d<D;d++)os[d]+=sgate*hh[d];
        }
    } else {
        float *bg=falloc((int64_t)2*B*I), *bu=bg+(int64_t)B*I;
        float *bh=falloc((int64_t)B*D);
        for(int base=0;base<S;base+=B){
            int rows=S-base<B?S-base:B;
            matmul_d(bg,x+(int64_t)base*D,&l->sh_g,rows,D,I);
            matmul_d(bu,x+(int64_t)base*D,&l->sh_u,rows,D,I);
            for(int64_t q=0;q<(int64_t)rows*I;q++){float sv=bg[q];bg[q]=(sv/(1.f+expf(-sv)))*bu[q];}
            matmul_d(bh,bg,&l->sh_d,rows,I,D);
            for(int s=0;s<rows;s++){
                const float *xs=x+(int64_t)(base+s)*D;
                float sgate=1.f;
                if(l->sh_gate){float sg=0.f;for(int i=0;i<D;i++)sg+=xs[i]*l->sh_gate[i];sgate=1.f/(1.f+expf(-sg));}
                float *os=out+(int64_t)(base+s)*D;const float *hs=bh+(int64_t)s*D;
                for(int d=0;d<D;d++)os[d]+=sgate*hs[d];
            }
        }
        free(bg);free(bh);
    }
    tm_add(S,3,tm_now()-_ts);
}

/* MoE: grouped top-k routing (+ optional router bias) + shared expert.
 * Mirrors HF Qwen3 MoE: softmax(gate), optional group-limited top-k, normalized
 * weights, sum routed experts, then add the un-gated shared expert. */
/* A slot's expert as the shared kernel takes it: planar rows and scale arrays, or the
 * xf16 groups (xf_r16) */
static XfExpert xf_slot_expert(Model *m, const Slot *e) {
    const int H = q36_eh(&m->c), I = m->c.inter;
    if (xf_r16(m)) { const size_t gu = (size_t)(I / 16) * xf16_group_bytes(H); return (XfExpert){e->pw, e->pw + gu, e->pw + 2 * gu, NULL, NULL, NULL}; }
    const int64_t gp = (int64_t)I * H / 2;
    return (XfExpert){e->pw, e->pw + gp, e->pw + 2 * gp, e->gs, e->us, e->ds};
}
/* One MoE layer through expert_ffn.h. The experts a run holds must all be
 * resident at once: each is held (expert_hold) until the kernel is done with
 * it, so neither the run's next load nor the PILOT worker can evict it, and
 * the batch is cut to what the layer cache can hold:
 * as many rows as route to at most cap distinct experts when cap covers K
 * (xf_rows_fit, up to QWEN_XF_ROWS rows), one (token, expert) pair otherwise
 * (cap=1 in CI evicts on every routed expert). A run counted S*K slots before,
 * one per pair, so a prompt longer than cap/K rows went one token at a time
 * and read its K experts from DRAM for every row; the rows of a run that share
 * an expert read it once per chunk. out starts at zero (moe) and every cut adds
 * into it through the one xf_moe_add call below, val*expert in rank order, so
 * every cut produces the same bits. A pair run used to go through a zeroed
 * buffer and a second add: two roundings where the fused multiply-add of an
 * FMA build does one, and cap=1 moved the logits in their last bits.
 * A run is sized on the slots that are not pinned (every pinned slot counts as
 * taken, whether or not the run routes to it), so the experts it holds are the
 * most recently used ones and the next load evicts what a token-at-a-time pass
 * would have evicted: the same loads, the same evictions, no pinned expert
 * given up for a run. */
#define QWEN_XF_ROWS 256   /* rows per run at most: about 31 MB of scratch on the 35B */
static void moe_xf_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, F = c->inter;
    int cap = m->cache[layer].cap;
    int kper = cap >= K ? K : 1;              /* experts per run */
    int room = cap;                           /* slots a run may fill */
    if (S > 1 && kper == K) {
        pthread_mutex_lock(&g_pilot_mx);
        for (int i = 0; i < m->cache[layer].n; i++) room -= m->cache[layer].slots[i].pinned != 0;
        pthread_mutex_unlock(&g_pilot_mx);
    }
    int per_max = kper < K || room < K ? 1 : S < QWEN_XF_ROWS ? S : QWEN_XF_ROWS;   /* tokens per run, at most */
    int n = per_max * kper;
    XfExpert *ex = malloc(sizeof(XfExpert) * (size_t)n);
    const XfExpert **exp = malloc(sizeof(XfExpert *) * (size_t)n);
    int *ridx = malloc(sizeof(int) * (size_t)n); float *rval = falloc(n);
    Slot **held = malloc(sizeof(Slot *) * (size_t)n);
    void *scratch = malloc(xf_moe_scratch_bytes(per_max, kper, D, F));
    if (!ex || !exp || !ridx || !held || !scratch) { fprintf(stderr, "OOM moe_xf_run\n"); exit(1); }
    int timed = tm_on() && S == 1;
    for (int s0 = 0, per; s0 < S; s0 += per) {
        per = per_max > 1 ? xf_rows_fit(idx, s0, S, K, room, per_max) : 1;
        for (int k0 = 0; k0 < K; k0 += kper) {
            double t0 = timed ? tm_now() : 0;
            for (int s = 0; s < per; s++) for (int k = 0; k < kper; k++) {
                int src = (s0 + s) * K + (k0 + k), dst = s * kper + k;
                ridx[dst] = idx[src]; rval[dst] = val[src]; exp[dst] = NULL; held[dst] = NULL;
                if (idx[src] < 0) continue;
                Slot *e = held[dst] = expert_hold(m, layer, idx[src]);
                ex[dst] = xf_slot_expert(m, e);
                exp[dst] = &ex[dst];
            }
            double t1 = timed ? tm_now() : 0;
            xf_moe_add(out + (int64_t)s0 * D, x + (int64_t)s0 * D, per, kper, D, F, ridx, rval, exp, xf_run_mode(m), scratch);
            if (timed) { double t2 = tm_now(); g_xf_load += t1 - t0; g_xf_run += t2 - t1; }
            for (int i = 0; i < per * kper; i++) if (held[i]) slot_release(held[i]);
        }
    }
    free(ex); free(exp); free(ridx); free(rval); free(held); free(scratch);
}

/* The CUDA tier's CPU share of one token: the routed experts qt_issue left
 * (mask bit clear), each held while the tier sees its bytes and the CPU
 * computes it, val*expert added to os in rank order. Offering the bytes of the
 * expert in hand (tier_offer_slot, whichever format the container packed,
 * #1391) is what lets a tier in copy mode promote it: qt_note copies before it
 * returns. Planar slots run through expert_ffn.h, the token's misses as one
 * xf_moe_add when the layer cache holds them all at once and one at a time
 * otherwise (cap < K: holding a second would evict the first); int8 slots
 * through the int8 path, one at a time. */
static void moe_gq_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val);
static void qt_cpu_misses(Model *m, int layer, const float *xs, const int *idx, const float *val,
                          uint32_t mask, float *os, float *g, float *u, float *hh) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, I = c->inter;
    if (g_gguf) {   /* a GGUF's misses through its own CPU path, each offered to the tier first */
        int mi[64]; float mv[64];
        for (int kk = 0; kk < K && kk < 64; kk++) {
            mi[kk] = idx[kk] >= 0 && !(mask & (1u << kk)) ? idx[kk] : -1; mv[kk] = val[kk];
            if (mi[kk] >= 0) { Slot *e = expert_hold(m, layer, mi[kk]); tier_offer_slot(m, layer, mi[kk], e); slot_release(e); }
        }
        moe_gq_run(m, layer, xs, 1, os, mi, mv);
        (void)g; (void)u; (void)hh;
        return;
    }
    if (xf_mode(m)) {
        int per = m->cache[layer].cap >= K ? K : 1;
        XfExpert ex[32]; const XfExpert *exp[32]; int ridx[32]; float rval[32]; Slot *held[32];
        void *scratch = malloc(xf_moe_scratch_bytes(1, per, D, I));
        if (!scratch) { fprintf(stderr, "OOM qt_cpu_misses\n"); exit(1); }
        for (int k0 = 0; k0 < K; k0 += per) {
            int n = K - k0 < per ? K - k0 : per, any = 0;
            for (int j = 0; j < n; j++) {
                int kk = k0 + j;
                ridx[j] = -1; rval[j] = 0.f; exp[j] = NULL; held[j] = NULL;
                if (idx[kk] < 0 || (mask & (1u << kk))) continue;
                Slot *e = held[j] = expert_hold(m, layer, idx[kk]);
                tier_offer_slot(m, layer, idx[kk], e);
                ex[j] = xf_slot_expert(m, e);
                exp[j] = &ex[j]; ridx[j] = idx[kk]; rval[j] = val[kk]; any = 1;
            }
            if (any) xf_moe_add(os, xs, 1, n, D, I, ridx, rval, exp, xf_run_mode(m), scratch);
            for (int j = 0; j < n; j++) if (held[j]) slot_release(held[j]);
        }
        free(scratch);
        return;
    }
    for (int kk = 0; kk < K; kk++) {
        if (idx[kk] < 0 || (mask & (1u << kk))) continue;
        Slot *e = expert_hold(m, layer, idx[kk]);
        slot_ensure_int8(m, e);
        tier_offer_slot(m, layer, idx[kk], e);
        matmul_qe(g, xs, e->g, e->gs, D, I);
        matmul_qe(u, xs, e->u, e->us, D, I);
        for (int i = 0; i < I; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
        matmul_qd(hh, g, e->d, e->ds, I, D);
        slot_release(e);
        float w = val[kk];
        for (int d = 0; d < D; d++) os[d] += w * hh[d];
    }
}

/* ---------- CACHE_ROUTE: residency-aware top-K fill (docs/CACHE_ROUTE.md) ----------
 * The GLM engine's max-rank lever (arXiv:2412.00099) with one more level: an
 * expert already in the VRAM tier outranks one that is only in the RAM cache,
 * which outranks one on disk. The ranking is the same softmax mass the plain
 * path uses, restricted to `keep`. Selection inside the top-`win` window: the
 * true top-J first, then VRAM-resident experts in rank order, then RAM-
 * resident ones, then the true ranking. lvl(ctx, e) answers 2 / 1 / 0 and is
 * asked only for ranked candidates past J. val[] carries the raw mass, with
 * substitutes scaled by alpha; moe() renormalises afterwards exactly as it
 * does for the plain top-K. Callable without a Model so
 * tests/test_qwen36_cache_route.c can pin the selection against a residency
 * table. */
#define ROUTE_RANK_MAX 256
static void route_select(const float *pr, const uint8_t *keep, int E, int K,
                         int J, int M, float P, float alpha,
                         int (*lvl)(void *ctx, int e), void *ctx,
                         int *idx, float *val, RouteStats *st) {
    if (K > ROUTE_RANK_MAX) K = ROUTE_RANK_MAX;
    if (J < 0) J = 0; if (J > K) J = K;
    int cap = (P > 0.f && P < 1.f) ? (M > 4*K ? M : 4*K) : (M > K ? M : K);
    if (cap > E) cap = E;
    if (cap > ROUTE_RANK_MAX) cap = ROUTE_RANK_MAX;
    int rank[ROUTE_RANK_MAX]; float rw[ROUTE_RANK_MAX]; int8_t rl[ROUTE_RANK_MAX];
    int n = 0;
    for (int r = 0; r < cap; r++) {
        int best = -1; float bv = -1e30f;
        for (int e = 0; e < E; e++) {
            if (keep && !keep[e]) continue;
            int taken = 0; for (int j = 0; j < n; j++) if (rank[j] == e) { taken = 1; break; }
            if (!taken && pr[e] > bv) { bv = pr[e]; best = e; }
        }
        if (best < 0) break;
        rank[n] = best; rw[n] = bv; n++;
    }
    int Kt = K < n ? K : n;             /* the true top-K is rank[0..Kt) */
    int win = n;
    if (P > 0.f && P < 1.f) {           /* cumulative-mass window: grow past K until P of the ranked mass */
        float tot = 1e-20f; for (int r = 0; r < n; r++) tot += rw[r] > 0 ? rw[r] : 0;
        float cum = 0; win = Kt;
        for (int r = 0; r < n; r++) { cum += rw[r] > 0 ? rw[r] : 0; win = r + 1; if (cum >= P * tot) break; }
        if (win < Kt) win = Kt;
    }
    for (int r = 0; r < n; r++) rl[r] = (r >= J && r < win) ? (int8_t)lvl(ctx, rank[r]) : 0;
    int chosen = 0, pos[ROUTE_RANK_MAX]; uint8_t used[ROUTE_RANK_MAX] = {0};
    for (int r = 0; r < J && r < n && chosen < K; r++) { pos[chosen++] = r; used[r] = 1; }
    for (int level = 2; level >= 1; level--)
        for (int r = J; r < win && chosen < K; r++)
            if (!used[r] && rl[r] == level) { pos[chosen++] = r; used[r] = 1; }
    for (int r = 0; r < n && chosen < K; r++)
        if (!used[r]) { pos[chosen++] = r; used[r] = 1; }
    for (int kk = 0; kk < chosen; kk++) {
        int r = pos[kk]; idx[kk] = rank[r]; val[kk] = rw[r];
        if (r >= Kt && alpha > 0.f && alpha < 1.f) val[kk] *= alpha;
    }
    for (int kk = chosen; kk < K; kk++) { idx[kk] = -1; val[kk] = 0.f; }   /* fewer eligible than K: keep mask */
    if (!st) return;
    st->slots += (uint64_t)chosen; st->agree_tot += (uint64_t)chosen;
    float tsum = 1e-20f, csum = 1e-20f;
    for (int t = 0; t < Kt; t++) tsum += rw[t] > 0 ? rw[t] : 0;
    for (int kk = 0; kk < chosen; kk++) {
        csum += val[kk] > 0 ? val[kk] : 0;
        if (pos[kk] < Kt) st->agree_hit++;
        else { st->swaps++; if (rl[pos[kk]] == 2) st->swaps_vram++; }
    }
    double kl = 0;                      /* KL(true top-K mass || chosen mass), as the GLM meter */
    for (int t = 0; t < Kt; t++) {
        double pt = (rw[t] > 0 ? rw[t] : 0) / tsum; if (pt <= 0) continue;
        double pc = 1e-12;
        for (int kk = 0; kk < chosen; kk++) if (pos[kk] == t) { pc = (val[kk] > 0 ? val[kk] : 0) / csum; break; }
        kl += pt * log(pt / pc);
    }
    st->kl_sum += kl; st->kl_n++;
}

/* Residency levels for route_select: 2 = in the VRAM tier, 1 = in this
 * layer's RAM cache (pinned or LRU), 0 = would be read from disk. */
typedef struct { Model *m; int layer; } RouteCtx;
static int route_level(void *vctx, int e) {
    RouteCtx *rc = (RouteCtx *)vctx;
    if (qt_is_resident(rc->layer, e) || vkt_resident(rc->layer, e)) return 2;
    pthread_mutex_lock(&g_pilot_mx);
    Slot *s = slot_indexed(rc->m, rc->layer, e);
    pthread_mutex_unlock(&g_pilot_mx);
    return s ? 1 : 0;
}

static void route_footer(FILE *f, const Model *m) {
    if (g_cache_route && m->route.slots)
        fprintf(f, "CACHE_ROUTE J=%d M=%d P=%.2f alpha=%.2f | swap %.1f%% (%llu/%llu, %llu to VRAM)\n",
                g_route_j, g_route_m, g_route_p, g_route_alpha,
                100.0*m->route.swaps/m->route.slots, (unsigned long long)m->route.swaps,
                (unsigned long long)m->route.slots, (unsigned long long)m->route.swaps_vram);
    if (m->route.agree_tot)
        fprintf(f, "route_agree %.1f%% | route_kl %.4f\n", 100.0*m->route.agree_hit/m->route.agree_tot,
                m->route.kl_n ? m->route.kl_sum/(double)m->route.kl_n : 0.0);
}

/* ---- the Vulkan routed-expert tier (vk_tier.c) ---------------------------------
 * One MoE layer with the tier on, per block of rows: the block's resident experts go
 * to the device as one batch (vkt_issue) and the CPU computes the other (row, rank)
 * pairs into output rows of their own -- the shared kernel's in cache-sized cuts,
 * the int8 slots' one at a time -- and the shared expert into a buffer of its own
 * while the batch runs. Then every rank of every row joins `out` in rank order,
 * the device's and the CPU's alike, and the shared expert after them, as moe()
 * adds them; so the order of the sum never depends on which experts were resident.
 * Every expert the CPU computed passes its RAM bytes to the tier (vkt_note), which
 * may promote it. */
#define QWEN_VK_ROWS 64
static void gq_slot_i8(Model *m, int layer, Slot *e) {
    if (e->t8_eid == e->eid + 1) return;
    const Cfg *c = &m->c; const GqExp *x = &m->gqx[layer];
    const int D = q36_eh(c), I = c->inter; const int64_t n = (int64_t)I * D;
    if (!e->t8) {
        e->t8 = malloc((size_t)(3 * n)); e->t8s = malloc((size_t)(3 * (n / 32)) * sizeof(float));
        if (!e->t8 || !e->t8s) { fprintf(stderr, "OOM gq_slot_i8\n"); exit(1); }
    }
    gq_rows_i8(x->hg, gq_slot_W(e, x, 0), I, D, x->sg ? x->sg[e->eid] : 1.f, e->t8, e->t8s);
    gq_rows_i8(x->hu, gq_slot_W(e, x, 1), I, D, x->su ? x->su[e->eid] : 1.f, e->t8 + n, e->t8s + n / 32);
    gq_rows_i8(x->hd, gq_slot_W(e, x, 2), D, I, x->sd ? x->sd[e->eid] : 1.f, e->t8 + 2 * n, e->t8s + 2 * (n / 32));
    e->t8_eid = e->eid + 1;
}
static int g_vk_gguf_raw;   /* the tier holds the GGUF experts' blocks as the file has them (blockdec.glsl) */
/* A GGUF expert as the file has it, gate | up | down at 0, eb_g, eb_g + eb_u, for a device
 * that reads the file's rows (the Vulkan tier, the CUDA tier): gqe itself, or when the slot
 * holds the rows interleaved by 16 for the CPU, a copy back in e->t8, made once per expert */
static const uint8_t *gq_slot_file_rows(Model *m, int layer, Slot *e) {
    const GqExp *x = &m->gqx[layer];
    if (!gguf_expert_ilv(x) && !e->zcg) return e->gqe;   /* C3: a zero-copy slot's rows are three apart views, copied below */
    const int D = q36_eh(&m->c), I = m->c.inter;
    /* the largest layer's: a slot can hold experts of several layers in turn (the CUDA
     * tier's copy-mode warm start reads every expert through one slot a thread), and a
     * published file's layers differ in their block types */
    if (!e->t8 && !(e->t8 = malloc((size_t)m->gqe_max))) { fprintf(stderr, "OOM GGUF expert for the device tier\n"); exit(1); }
    uint8_t *b = (uint8_t *)e->t8;
    if (e->t8_eid != e->eid + 1) {
        const int ft[3] = { x->tg, x->tu, x->td }, ht[3] = { x->hg, x->hu, x->hd }, rows[3] = { I, I, D }, cols[3] = { D, D, I };
        const int64_t fo[3] = { 0, x->eb_g, x->eb_g + x->eb_u }, ho[3] = { 0, x->hb_g, x->hb_g + x->hb_u }, fb[3] = { x->eb_g, x->eb_u, x->eb_d };
        for (int k = 0; k < 3; k++) {
            const uint8_t *src = e->zcg   /* C3: the file's views, not a copied gqe buffer */
                               ? (k == 0 ? e->zcg : k == 1 ? e->zcu : e->zcd) : e->gqe + ho[k];
            if (ht[k] != ft[k]) gq_r16_unpack(ht[k], b + fo[k], src, rows[k], cols[k]);
            else memcpy(b + fo[k], src, (size_t)fb[k]);
        }
        e->t8_eid = e->eid + 1;
    }
    return b;
}
static VktExpertSrc vk_slot_src(Model *m, int layer, Slot *e) {
    if (g_gguf && g_vk_gguf_raw) {   /* the device reads the file's rows */
        const GqExp *x = &m->gqx[layer];
        const uint8_t *b = gq_slot_file_rows(m, layer, e);
        return (VktExpertSrc){b, b + x->eb_g, b + x->eb_g + x->eb_u, NULL, NULL, NULL};
    }
    if (g_gguf) {
        int64_t n = (int64_t)m->c.inter * q36_eh(&m->c);
        gq_slot_i8(m, layer, e);
        return (VktExpertSrc){e->t8, e->t8 + n, e->t8 + 2 * n, e->t8s, e->t8s + n / 32, e->t8s + 2 * (n / 32)};
    }
    if (e->pw) {
        int64_t gp = (int64_t)m->c.inter * q36_eh(&m->c) / 2;
        if (xf_r16(m)) {   /* the device reads planar rows and scale arrays: back from the groups, once per expert */
            const int H = q36_eh(&m->c), I = m->c.inter; const int64_t scu = scale_count_gu(&m->c), nsc = 2 * scu + scale_count_d(&m->c);
            const size_t gu = (size_t)(I / 16) * xf16_group_bytes(H);
            if (!e->t8 && !(e->t8 = malloc((size_t)(3 * gp)))) { fprintf(stderr, "OOM int4 expert for the Vulkan tier\n"); exit(1); }
            if (!e->t8s && !(e->t8s = malloc((size_t)nsc * sizeof(float)))) { fprintf(stderr, "OOM int4 expert for the Vulkan tier\n"); exit(1); }
            uint8_t *b = (uint8_t *)e->t8;
            if (e->t8_eid != e->eid + 1) {
                xf16_unpack(b,          e->t8s,           e->pw,          I, H);
                xf16_unpack(b + gp,     e->t8s + scu,     e->pw + gu,     I, H);
                xf16_unpack(b + 2 * gp, e->t8s + 2 * scu, e->pw + 2 * gu, H, I);
                e->t8_eid = e->eid + 1;
            }
            return (VktExpertSrc){b, b + gp, b + 2 * gp, e->t8s, e->t8s + scu, e->t8s + 2 * scu};
        }
        return (VktExpertSrc){e->pw, e->pw + gp, e->pw + 2 * gp, e->gs, e->us, e->ds};
    }
    return (VktExpertSrc){e->g, e->u, e->d, e->gs, e->us, e->ds};
}
/* The shared kernel's CPU pairs (want[i] set), into ctb[i]: moe_xf_run's cuts, the
 * held slots released after each. */
static void moe_vk_xf_cpu(Model *m, int layer, const float *x, int S, const int *idx,
                          const uint8_t *want, float *ctb) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, F = c->inter;
    int cap = m->cache[layer].cap;
    int per = cap >= S * K ? S : 1, kper = cap >= K ? K : 1, n = per * kper;
    XfExpert *ex = malloc(sizeof(XfExpert) * (size_t)n);
    const XfExpert **exp = malloc(sizeof(XfExpert *) * (size_t)n);
    int *ridx = malloc(sizeof(int) * (size_t)n); Slot **held = malloc(sizeof(Slot *) * (size_t)n);
    float *lctb = falloc((int64_t)n * D);
    void *scratch = malloc(xf_moe_scratch_bytes(per, kper, D, F));
    if (!ex || !exp || !ridx || !held || !scratch) { fprintf(stderr, "OOM moe_vk_xf_cpu\n"); exit(1); }
    for (int s0 = 0; s0 < S; s0 += per)
        for (int k0 = 0; k0 < K; k0 += kper) {
            int any = 0;
            for (int s = 0; s < per; s++) for (int k = 0; k < kper; k++) {
                int src = (s0 + s) * K + (k0 + k), dst = s * kper + k;
                ridx[dst] = -1; exp[dst] = NULL; held[dst] = NULL;
                if (idx[src] < 0 || !want[src]) continue;
                Slot *e = held[dst] = expert_hold(m, layer, idx[src]);
                ex[dst] = xf_slot_expert(m, e);
                exp[dst] = &ex[dst]; ridx[dst] = idx[src]; any = 1;
            }
            if (any) xf_moe_compute(lctb, x + (int64_t)s0 * D, per, kper, D, F, ridx, exp, xf_run_mode(m), scratch);
            for (int s = 0; s < per; s++) for (int k = 0; k < kper; k++) {
                int src = (s0 + s) * K + (k0 + k), dst = s * kper + k;
                if (!held[dst]) continue;
                memcpy(ctb + (int64_t)src * D, lctb + (int64_t)dst * D, (size_t)D * sizeof(float));
                VktExpertSrc vs = vk_slot_src(m, layer, held[dst]); vkt_note(layer, idx[src], &vs);
                slot_release(held[dst]);
            }
        }
    free(ex); free(exp); free(ridx); free(held); free(lctb); free(scratch);
}
/* The int8 slots' CPU pairs (want[i] set), into ctb[i], one at a time. */
static void moe_vk_i8_cpu(Model *m, int layer, const float *x, int S, const int *idx,
                          const uint8_t *want, float *ctb, float *g, float *u) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, I = c->inter;
    for (int i = 0; i < S * K; i++) {
        if (idx[i] < 0 || !want[i]) continue;
        const float *xs = x + (int64_t)(i / K) * D;
        Slot *e = expert_hold(m, layer, idx[i]);   /* the PILOT worker may not evict it mid-matmul */
        slot_ensure_int8(m, e);
        matmul_qe(g, xs, e->g, e->gs, D, I);
        matmul_qe(u, xs, e->u, e->us, D, I);
        for (int j = 0; j < I; j++) { float gv = g[j]; g[j] = (gv / (1.f + expf(-gv))) * u[j]; }
        matmul_qd(ctb + (int64_t)i * D, g, e->d, e->ds, I, D);
        VktExpertSrc vs = vk_slot_src(m, layer, e); vkt_note(layer, idx[i], &vs);
        slot_release(e);
    }
}
/* GGUF mode: the pairs the tier did not take, from the ggml rows as the CPU path reads
 * them; an expert the tier would take now is converted for it (vkt_wants) and noted. */
static void q36_vk_gq_cpu_matmul(float *y, const float *x, const uint8_t *W,
                                 int type, int S, int I, int O, const char *projection) {
    if (gq_matmul(y, x, W, type, S, I, O)) {
        fprintf(stderr, "qwen36: VK GGUF CPU %s failed; refusing incomplete output\n", projection);
        exit(1); /* void forward chain has no request-error unwind contract */
    }
}
static void moe_vk_gq_cpu(Model *m, int layer, const float *x, int S, const int *idx,
                          const uint8_t *want, float *ctb) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, I = c->inter;
    const GqExp *gx = &m->gqx[layer];
    float *G = falloc(I), *U = falloc(I);
    for (int i = 0; i < S * K; i++) {
        if (idx[i] < 0 || !want[i]) continue;
        const float *xs = x + (int64_t)(i / K) * D; float *y = ctb + (int64_t)i * D;
        Slot *e = expert_hold(m, layer, idx[i]);
        const uint8_t *wg = gq_slot_W(e, gx, 0), *wu = gq_slot_W(e, gx, 1), *wd = gq_slot_W(e, gx, 2);   /* C3: point, don't copy */
#ifdef COLI_METAL
        if (!q36_iq2_xxs_metal_try(G,xs,wg,gx->hg,1,D,I,NULL)) {
            q36_perf_iq2_fallback(gx->hg);
            float *outputs[1]={G};
            q36_e1_v2_cpu_scratch_write(outputs,1,I);
            q36_vk_gq_cpu_matmul(G,xs,wg,gx->hg,1,D,I,"gate");
            if (gx->hg == GQ_IQ2_XXS) q36_e1_iq2_cpu_done();
        }
#else
        q36_vk_gq_cpu_matmul(G,xs,wg,gx->hg,1,D,I,"gate");
#endif
#ifdef COLI_METAL
        if (!q36_iq2_xxs_metal_try(U,xs,wu,gx->hu,1,D,I,NULL)) {
            q36_perf_iq2_fallback(gx->hu);
            float *outputs[1]={U};
            q36_e1_v2_cpu_scratch_write(outputs,1,I);
            q36_vk_gq_cpu_matmul(U,xs,wu,gx->hu,1,D,I,"up");
            if (gx->hu == GQ_IQ2_XXS) q36_e1_iq2_cpu_done();
        }
#else
        q36_vk_gq_cpu_matmul(U,xs,wu,gx->hu,1,D,I,"up");
#endif
#ifdef COLI_METAL
        q36_e1_v2_accept(G,(uint64_t)I);
        q36_e1_v2_accept(U,(uint64_t)I);
#endif
        float sg = gx->sg ? gx->sg[idx[i]] : 1.f, su = gx->su ? gx->su[idx[i]] : 1.f;
        for (int j = 0; j < I; j++) { float gv = G[j] * sg; G[j] = (gv / (1.f + expf(-gv))) * (U[j] * su); }
#ifdef COLI_METAL
        if (!q36_iq2_xxs_metal_try(y,G,wd,gx->hd,1,I,D,NULL)) {
            q36_perf_iq2_fallback(gx->hd);
            float *outputs[1]={y};
            q36_e1_v2_cpu_scratch_write(outputs,1,D);
            q36_vk_gq_cpu_matmul(y,G,wd,gx->hd,1,I,D,"down");
            if (gx->hd == GQ_IQ2_XXS) q36_e1_iq2_cpu_done();
        }
#else
        q36_vk_gq_cpu_matmul(y,G,wd,gx->hd,1,I,D,"down");
#endif
#ifdef COLI_METAL
        q36_e1_v2_accept(y,(uint64_t)D);
#endif
        if (gx->sd) for (int d = 0; d < D; d++) y[d] *= gx->sd[idx[i]];
        if (vkt_wants(layer, idx[i])) { VktExpertSrc vs = vk_slot_src(m, layer, e); vkt_note(layer, idx[i], &vs); }
        slot_release(e);
    }
    free(G); free(U);
}
static void moe_vk_run(Model *m, Layer *l, int layer, const float *x, int S, float *out,
                       const int *idx, const float *val, int routed_only) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, I = c->inter, SI = routed_only ? 0 : c->shared_inter;
    int xf = xf_mode(m), B = vkt_step_rows(S, QWEN_VK_ROWS);   /* a whole prompt chunk when the tier streams */
    float *ctb = falloc((int64_t)B * K * D), *shb = SI > 0 ? falloc((int64_t)B * D) : NULL;
    float *g = falloc(I > SI ? I : SI), *u = falloc(I > SI ? I : SI), *hh = falloc(D);
    uint8_t *taken = malloc((size_t)B * K), *want = malloc((size_t)B * K);
    const float **dev = malloc(sizeof(*dev) * (size_t)B * K);
    if (!taken || !want || !dev) { fprintf(stderr, "OOM moe_vk_run\n"); exit(1); }
    for (int s0 = 0; s0 < S; s0 += B) {
        int rows = S - s0 < B ? S - s0 : B, n = rows * K;
        const float *xb = x + (int64_t)s0 * D; const int *ib = idx + (int64_t)s0 * K;
        const float *vb = val + (int64_t)s0 * K;
        int ndev = vkt_issue(layer, xb, rows, K, ib, taken);
        for (int i = 0; i < n; i++) { want[i] = !taken[i]; if (taken[i]) ehit_mark(m, layer, ib[i]); }
        if (g_gguf) moe_vk_gq_cpu(m, layer, xb, rows, ib, want, ctb);
        else if (xf) moe_vk_xf_cpu(m, layer, xb, rows, ib, want, ctb);
        else    moe_vk_i8_cpu(m, layer, xb, rows, ib, want, ctb, g, u);
        if (shb) { memset(shb, 0, (size_t)rows * D * sizeof(float)); qwen_shared_experts_cpu(m, l, xb, rows, shb, g, u, hh); }
        const float *dsum = NULL;   /* a step wholly on the device: its routed rows summed there */
        /* Muse Spark normalises every expert's output before the sum: the rows come back apart */
        if (ndev && !(l->post_en ? vkt_join(dev) : vkt_join_sum(dev, vb, &dsum))) {   /* the batch failed (the tier stops): those pairs here */
            if (g_gguf) moe_vk_gq_cpu(m, layer, xb, rows, ib, taken, ctb);
            else if (xf) moe_vk_xf_cpu(m, layer, xb, rows, ib, taken, ctb);
            else    moe_vk_i8_cpu(m, layer, xb, rows, ib, taken, ctb, g, u);
            memset(taken, 0, (size_t)n);
        }
        /* rows apart (a prompt step reads tens of MB here); each row in rank order */
        #pragma omp parallel for schedule(static) if (rows >= 64)
        for (int s = 0; s < rows; s++) {
            float *os = out + (int64_t)(s0 + s) * D;
            if (dsum) {   /* the device's sum is this loop's for a zeroed row */
                const float *ds = dsum + (int64_t)s * D;
                for (int d = 0; d < D; d++) os[d] += ds[d];
                if (shb) { const float *sp = shb + (int64_t)s * D; for (int d = 0; d < D; d++) os[d] += sp[d]; }
                continue;
            }
            for (int k = 0; k < K; k++) {
                int i = s * K + k;
                if (ib[i] < 0) continue;
                const float *cp = taken[i] ? dev[i] : ctb + (int64_t)i * D;
                float w = vb[i];
                if (l->post_en) {   /* Muse Spark: w * rmsnorm_scaled(cp), the same products in the same order */
                    const float *ps = l->post_en;
                    double ms = 0; for (int d = 0; d < D; d++) { double v = (double)cp[d] * ps[d]; ms += v * v; }
                    const float r = 1.f / sqrtf((float)(ms / D) + c->post_eps);
                    for (int d = 0; d < D; d++) os[d] += w * (cp[d] * ps[d] * r);
                    continue;
                }
                for (int d = 0; d < D; d++) os[d] += w * cp[d];
            }
            if (shb) { const float *sp = shb + (int64_t)s * D; for (int d = 0; d < D; d++) os[d] += sp[d]; }
        }
    }
    free(ctb); free(shb); free(g); free(u); free(hh); free(taken); free(want); free(dev);
}

/* GGUF mode: the routed experts of S tokens, one expert at a time. Each expert
 * is fetched once and its rows unpacked once for every token routed to it
 * (prefill). The slot stays held through its computation so prefetch cannot
 * recycle the backing bytes. out += sum_k val * expert(x). */
/* Decode (one token, cache can hold all K at once): every routed expert's
 * gate and up rows in ONE parallel region, then every down row in another,
 * instead of two regions per expert. Returns 0, or -1 to take the general path. */
/* u rows of W from its first (a group of 16 when t is a GQ_*_R16 form, eight file rows
 * through gq_rows_f8) against the one-row activation a */
static inline void gq_rows_u(float *y, int u, const gq_act *a, const uint8_t *W, int t, int I) {
#ifdef GQ_R16_ON
    if (gq_r16_base(t) >= 0) { gq_r16_rows(t, y, 16, W, a, I); return; }
#endif
    const int64_t rb = gq_row_bytes(t, I);
    if (u == 8 && gq_f8_ok(t, I)) { gq_rows_f8(y, 8, a, W, rb, t, I, 8); return; }
    for (int j = 0; j < u; j++) gq_row_all(y + j, 1, a, W + (int64_t)j * rb, t, I);
}
/* Q36_EXP_I8 (the C10b experiment): one slot's three matrices as the matmul_q_idot
 * contract. Serial (one expert); the callers parallelize across experts. */
static void q36_slot_i8(Model *m, int layer, Slot *e) {
    if (e->i8_eid == e->eid + 1) return;
    const Cfg *c = &m->c; const GqExp *x = &m->gqx[layer];
    const int D = q36_eh(c), I = c->inter; const int64_t n = (int64_t)I * D;
    if (!e->gi8) {
        e->gi8 = malloc((size_t)(3 * n));
        e->rgi8 = malloc((size_t)(2 * I + D) * sizeof(float));
        if (!e->gi8 || !e->rgi8) { fprintf(stderr, "OOM expert int8\n"); exit(1); }
        e->ui8 = e->gi8 + n; e->di8 = e->gi8 + 2 * n;
        e->rui8 = e->rgi8 + I; e->rdi8 = e->rgi8 + 2 * I;
    }
    q36_row_i8_from_gq(x->hg, gq_slot_W(e, x, 0), I, D, e->gi8, e->rgi8);
    q36_row_i8_from_gq(x->hu, gq_slot_W(e, x, 1), I, D, e->ui8, e->rui8);
    q36_row_i8_from_gq(x->hd, gq_slot_W(e, x, 2), D, I, e->di8, e->rdi8);
    e->i8_eid = e->eid + 1;
}

#ifdef C30E_FIRST_DIVERGENCE
#include "c30e_prefill_capture.h"
#endif

static int moe_gq_decode(Model *m, int layer, const float *x, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, I = c->inter;    const GqExp *gx = &m->gqx[layer];
    if (m->cache[layer].cap < K || K > 64 || !gq_int_ok(gx->hg, D) || !gq_int_ok(gx->hu, D) || !gq_int_ok(gx->hd, I)) return -1;
    /* rows interleaved by 16 (q36_gq_held) go a group at a time, and then every matrix's rows by 16;
     * the file's rows by eight where all three types have gq_rows_f8 */
    const int u = gguf_expert_ilv(gx) ? 16 : I % 8 == 0 && D % 8 == 0 && gq_f8_ok(gx->hg, D) && gq_f8_ok(gx->hu, D) && gq_f8_ok(gx->hd, I) ? 8 : 1;
    if (u == 16 && (I % 16 || D % 16)) return -1;
    Slot *sl[64]; int ids[64]; float w[64]; int n = 0;
    for (int k = 0; k < K; k++) if (idx[k] >= 0) { ids[n] = idx[k]; w[n] = val[k]; n++; }
#ifdef C30E_FIRST_DIVERGENCE
    {
        const char *path = getenv("C30E_ROUTE_TRACE");
        if (path && *path) {
            FILE *f = fopen(path, "a");
            if (f) {
                fprintf(f, "%d %d %d", m->kv_len, layer, n);
                for (int k = 0; k < n; k++) fprintf(f, " %d:%.9g", ids[k], w[k]);
                fputc('\n', f);
                fclose(f);
            }
        }
    }
#endif
    double _xh0 = g_exec.on ? tm_now() : 0.0;
    for (int k = 0; k < n; k++) sl[k] = expert_hold(m, layer, ids[k]);
    if (g_exec.on) q36_exec_add(XDEC_MOE_HOLD, tm_now() - _xh0, 1);
    for (int k = 0; k < n; k++) if (sl[k]->eid != ids[k]) {
        fprintf(stderr, "qwen36: held expert slot changed while fetching layer %d expert %d\n",
                layer, ids[k]);
        for (int j = 0; j < n; j++) slot_release(sl[j]);
        return -1;
    }
    /* moe() runs on the engine's thread; the worker threads get these through
     * the local pointers below (thread-local storage here would hand each
     * worker its own empty copy) */
    static gq_act ax_s, ah_s; static float *GU_s, *H_s, *Y_s; static int cap;
    static int8_t *AQ8_s, *HQ8_s;   /* C10b: the int8 row scratches, cap elems = enough float rows */
    gq_act *pax = &ax_s, *pah = &ah_s;
    if (n * 2 * I > cap || n * D > cap) {
        free(GU_s); free(H_s); free(Y_s); free(AQ8_s); free(HQ8_s); cap = (2 * I > D ? 2 * I : D) * 64;
        GU_s = falloc((int64_t)cap); H_s = falloc((int64_t)cap); Y_s = falloc((int64_t)cap);
        AQ8_s = malloc((size_t)cap); HQ8_s = malloc((size_t)cap);
        if (!AQ8_s || !HQ8_s) { fprintf(stderr, "OOM expert int8 scratch\n"); exit(1); }
    }
    float *GU = GU_s, *H = H_s, *Y = Y_s;
#ifdef COLI_METAL
    float *gu_outputs[128];
    for (int k=0;k<n;k++) {
        gu_outputs[2*k]=GU+(int64_t)k*2*I;
        gu_outputs[2*k+1]=gu_outputs[2*k]+I;
    }
#endif
    const int64_t rbg = gq_row_bytes(gx->hg, D), rbu = gq_row_bytes(gx->hu, D), rbd = gq_row_bytes(gx->hd, I);
    const int gI = I / u, gD = D / u;
    const int e8 = q36_exp_i8_on();
    if (e8) {   /* C10b: the i8 copies first (one expert a thread), the row's int8 activation once */
#ifdef COLI_METAL
        q36_e1_v2_cpu_scratch_write(gu_outputs,2*n,I);
#endif
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int k = 0; k < n; k++) q36_slot_i8(m, layer, sl[k]);
        const float sxr = dense_act_i8(x, D, AQ8_s, NULL);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n * 2 * I; j++) {
            const int k = j / (2 * I), o = j % (2 * I);
            GU[j] = o < I
                ? (float)dot_i8i8(sl[k]->gi8 + (int64_t)o * D, AQ8_s, D) * sl[k]->rgi8[o] * sxr
                : (float)dot_i8i8(sl[k]->ui8 + (int64_t)(o - I) * D, AQ8_s, D) * sl[k]->rui8[o - I] * sxr;
        }
    } else {
    if (gq_act_set(pax, x, 1, D)) {
        for (int k = 0; k < n; k++) slot_release(sl[k]);
        return -1;
    }
#ifdef COLI_METAL
    /* D4: per-matrix eligibility, not the dead per-layer gate. Down is never
     * IQ2 and never enters this decision. Every attempt/reason is counted. */
    const int metal_want = q36_iq2_metal_enabled();
    int metal_gu = n > 0 && metal_want &&
                   gx->hg==GQ_IQ2_XXS && gx->hu==GQ_IQ2_XXS &&
                   q36_iq2_expert_metal_enabled();
    if (metal_want) {
        for (int k = 0; k < 2*n; k++) q36_iq2_fb(Q36_IQ2_FB_CALLS);
        if (gx->hg!=GQ_IQ2_XXS || gx->hu!=GQ_IQ2_XXS) q36_iq2_fb(Q36_IQ2_FB_TYPE);
        else if (!q36_iq2_expert_metal_enabled()) q36_iq2_fb(Q36_IQ2_FB_UNREG);
    }
    if (metal_gu && q36_iq2_fuse_gu_on()) {
        const void *mw[128]; float *my[128];
        for (int k = 0; k < n; k++) {
            float *g = GU + (int64_t)k * 2 * I, *up = g + I;
            mw[2*k] = gq_slot_W(sl[k], gx, 0); mw[2*k+1] = gq_slot_W(sl[k], gx, 1);
            my[2*k] = g; my[2*k+1] = up;
        }
        if (!q36_iq2_xxs_metal_multi_w(mw, my, 2*n, pax, I)) {
#ifdef COLI_METAL
            q36_e1_v2_cpu_scratch_write(gu_outputs,2*n,I);
#endif
            for (int k = 0; k < n; k++) {
                float *g = GU + (int64_t)k * 2 * I, *up = g + I;
                gq_matmul2_act(g,gq_slot_W(sl[k],gx,0),gx->hg,
                               up,gq_slot_W(sl[k],gx,1),gx->hu,pax,I);
            }
            q36_e1_iq2_cpu_done();
        }
    } else if (metal_gu) {
        for (int k = 0; k < n; k++) {
            float *g = GU + (int64_t)k * 2 * I, *up = g + I;
            const uint8_t *kg = gq_slot_W(sl[k], gx, 0), *ku = gq_slot_W(sl[k], gx, 1);   /* C3 */
            if (!q36_iq2_xxs_metal_try2_batch(g,kg,gx->hg,up,ku,gx->hu,pax,I)) {
#ifdef COLI_METAL
                float *pair_outputs[2]={g,up};
                q36_e1_v2_cpu_scratch_write(pair_outputs,2,I);
#endif
                gq_matmul2_act(g,kg,gx->hg,up,ku,gx->hu,pax,I);
                q36_e1_iq2_cpu_done();
            }
        }
    } else
#endif
    {
#ifdef COLI_METAL
    q36_e1_v2_cpu_scratch_write(gu_outputs,2*n,I);
#endif
    double _xp_gu = q36_exec_begin(); int _xteam_gu = 1;
    #pragma omp parallel
    {
    int _xtid_gu = omp_get_thread_num();
    if (_xtid_gu == 0) _xteam_gu = omp_get_num_threads();
    double _xb_gu = q36_exec_begin();
    #pragma omp for schedule(static) nowait
    for (int r = 0; r < n * 2 * gI; r++) {
        int k = r / (2 * gI), rr = (r % (2 * gI)) * u;
        const uint8_t *wg = gq_slot_W(sl[k], gx, 0), *wu = gq_slot_W(sl[k], gx, 1);   /* C3: file views answer the rows */
        if (rr < I) gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, wg + (int64_t)rr * rbg, gx->hg, D);
        else        gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, wu + (int64_t)(rr - I) * rbu, gx->hu, D);
    }
    q36_exec_worker(XDEC_MOE_GU, _xtid_gu, _xb_gu);
    #pragma omp barrier
    }
    q36_exec_end(XDEC_MOE_GU, _xp_gu, _xteam_gu);
#ifdef COLI_METAL
    if (!metal_gu)
#endif
    {
        float *iq2_outputs[128];
        int count=0;
        for (int k=0;k<n;k++) {
            if (gx->hg==GQ_IQ2_XXS) iq2_outputs[count++]=GU+(int64_t)k*2*I;
            if (gx->hu==GQ_IQ2_XXS) iq2_outputs[count++]=GU+(int64_t)k*2*I+I;
        }
        if (count) {
            q36_e1_iq2_cpu_direct_slices((uint64_t)count,1,I,iq2_outputs,count,I);
        }
    }
    }
    }   /* C10b: the gq gate/up else */
    for (int k = 0; k < n; k++) {
        float *g = GU + (int64_t)k * 2 * I, *u = g + I; float *h = H + (int64_t)k * I;
#ifdef COLI_METAL
        q36_e1_v2_accept(g,(uint64_t)I);
        q36_e1_v2_accept(u,(uint64_t)I);
#endif
        if (gx->sg) for (int i = 0; i < I; i++) g[i] *= gx->sg[ids[k]];
        if (gx->su) for (int i = 0; i < I; i++) u[i] *= gx->su[ids[k]];
        for (int i = 0; i < I; i++) { float gv = g[i]; h[i] = (gv / (1.f + expf(-gv))) * u[i]; }
    }
    if (!e8 && gx->hg==GQ_IQ2_XXS && gx->hu==GQ_IQ2_XXS)
        if (q36_iq2_verbose_on())
            __sync_fetch_and_add(&g_q36_iq2_gu_matrices_read,(unsigned long long)2*n);
    if (e8) {   /* C10b: the down's activations quantized once per expert, rows of H */
        float hxs[64];
        for (int k = 0; k < n; k++) hxs[k] = dense_act_i8(H + (int64_t)k * I, I, HQ8_s + (int64_t)k * I, NULL);
#ifdef COLI_METAL
        float *down_outputs[1]={Y};
        q36_e1_v2_cpu_scratch_write(down_outputs,1,(uint64_t)n*D);
#endif
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n * D; j++) {
            const int k = j / D, o = j % D;
            Y[j] = (float)dot_i8i8(sl[k]->di8 + (int64_t)o * I, HQ8_s + (int64_t)k * I, I) * sl[k]->rdi8[o] * hxs[k];
        }
    } else {
    if (gq_act_set(pah, H, n, I)) {
        for (int k = 0; k < n; k++) slot_release(sl[k]);
        return -1;
    }   /* row k of ah is expert k's hidden */
#ifdef COLI_METAL
    /* Down is structurally ineligible in this checkpoint: IQ3_XXS/IQ4_XS/Q3_K,
     * never IQ2. Record it instead of letting the branch disappear silently. */
    if (q36_iq2_metal_enabled() && gx->hd != GQ_IQ2_XXS)
        q36_iq2_fb(Q36_IQ2_FB_DOWN);
    int metal_down = gx->hd==GQ_IQ2_XXS && q36_iq2_metal_enabled();
    if (metal_down) {
        for (int k = 0; k < n; k++) {
            gq_act one = *pah;
            one.S=1; one.q=pah->q+(int64_t)k*I; one.d=pah->d+(int64_t)k*(I/32);
            one.s=pah->s+(int64_t)k*(I/16);
            one.l4=pah->l4?pah->l4+(int64_t)k*(I/4):NULL;
            float *yk=Y+(int64_t)k*D;
            const uint8_t *W = gq_slot_W(sl[k], gx, 2);   /* C3 */
            if (!q36_iq2_xxs_metal_try_act(yk,W,gx->hd,&one,D)) {
#ifdef COLI_METAL
                float *down_outputs[1]={yk};
                q36_e1_v2_cpu_scratch_write(down_outputs,1,D);
#endif
                gq_matmul_act(yk,&one,W,gx->hd,D);
                q36_e1_iq2_cpu_done();
            }
        }
    } else
#endif
    {
#ifdef COLI_METAL
    float *down_outputs[1]={Y};
    q36_e1_v2_cpu_scratch_write(down_outputs,1,(uint64_t)n*D);
#endif
    double _xp_down = q36_exec_begin(); int _xteam_down = 1;
    #pragma omp parallel
    {
    int _xtid_down = omp_get_thread_num();
    if (_xtid_down == 0) _xteam_down = omp_get_num_threads();
    double _xb_down = q36_exec_begin();
    #pragma omp for schedule(static) nowait
    for (int r = 0; r < n * gD; r++) {
        int k = r / gD, o = (r % gD) * u;
        gq_act one = *pah; one.S = 1; one.q = pah->q + (int64_t)k * I; one.d = pah->d + (int64_t)k * (I / 32); one.s = pah->s + (int64_t)k * (I / 16);
        one.l4 = pah->l4 ? pah->l4 + (int64_t)k * (I / 4) : NULL;
        gq_rows_u(Y + (int64_t)k * D + o, u, &one, gq_slot_W(sl[k], gx, 2) + (int64_t)o * rbd, gx->hd, I);
    }
    q36_exec_worker(XDEC_MOE_DOWN, _xtid_down, _xb_down);
    #pragma omp barrier
    }
    q36_exec_end(XDEC_MOE_DOWN, _xp_down, _xteam_down);
    if (gx->hd == GQ_IQ2_XXS) {
        float *down_outputs[1]={Y};
        q36_e1_iq2_cpu_direct_slices(n,1,D,down_outputs,1,(uint64_t)n*D);
    }
    }
    }   /* C10b: the gq down else */
    /* accumulate in expert-id order, as the general path does: same sums, same bits */
    int ord[64]; for (int k = 0; k < n; k++) ord[k] = k;
    for (int a = 1; a < n; a++) { int v = ord[a], b = a; while (b > 0 && ids[ord[b - 1]] > ids[v]) { ord[b] = ord[b - 1]; b--; } ord[b] = v; }
    for (int j = 0; j < n; j++) {
        int k = ord[j]; float *ys = Y + (int64_t)k * D;
#ifdef COLI_METAL
        /* The optional native IQ2 down result is first accepted by the
         * routed accumulation here, not when try_act returns. Target down
         * formats are not IQ2; this also covers a synthetic eligible down. */
        if (gx->hd==GQ_IQ2_XXS && q36_iq2_metal_enabled())
            q36_e1_v2_accept(ys,(uint64_t)D);
#endif
        if (gx->sd) for (int d = 0; d < D; d++) ys[d] *= gx->sd[ids[k]];
        if (m->L[layer].post_en) rmsnorm_scaled(ys, ys, m->L[layer].post_en, D, c->post_eps);   /* Muse Spark */
        for (int d = 0; d < D; d++) out[d] += w[k] * ys[d];
    }
    for (int k = 0; k < n; k++) slot_release(sl[k]);
    return 0;
}

static int q36_prefill_active(void);   /* exact phase signal, defined with the prefill timer */

static void moe_gq_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, I = c->inter, E = c->n_experts;
    const GqExp *gx = &m->gqx[layer];
    int mp = S > 1 && q36_moe_prof();
    if (mp) g_mp_calls++;
    static int nodec = -1; if (nodec < 0) { const char *e = getenv("GQ_NODECODE"); nodec = e && *e == '1'; }
    if (S == 1 && !nodec) {
        double _xd_whole = q36_exec_begin();
        int _dec_ok = !moe_gq_decode(m, layer, x, out, idx, val);
        q36_exec_end(XDEC_MOE_WHOLE, _xd_whole, 1);
        if (_dec_ok) return;
    }
    /* S>1 is verify/prefill.  An S==1 fallback that the decode kernel declined is the
     * decode-mode generic path (dec_moe_matmul), never prefill: the forward's mode is
     * never mislabelled, and the failed probe above is its own small sample. */
    int _pref = (S > 1) ? q36_prefill_active() : 0;
    int _whole_reg = (S == 1) ? XDEC_MOE_MATMUL : (_pref ? XPRE_MOE_WHOLE : XVERIFY_MOE_WHOLE);
    int _inner_reg = (S == 1) ? XDEC_MOE_MATMUL : (_pref ? XPRE_MOE : XVERIFY_MOE);
    int _hold_reg  = (S == 1) ? XDEC_MOE_HOLD  : (_pref ? XPRE_MOE_HOLD : XVERIFY_MOE_HOLD);
    double _xp_whole = q36_exec_begin();
    int _prev_hook = q36_exec_moe_enter(_inner_reg);
    int *cnt = calloc((size_t)E + 1, sizeof(int)), *tok = malloc(sizeof(int) * (size_t)S * K);
    float *wt = falloc((int64_t)S * K);
    for (int r = 0; r < S * K; r++) if (idx[r] >= 0) cnt[idx[r] + 1]++;
    for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];            /* start offsets */
    int *fill = malloc(sizeof(int) * (size_t)E); memcpy(fill, cnt, sizeof(int) * (size_t)E);
    for (int r = 0; r < S * K; r++) if (idx[r] >= 0) { int p = fill[idx[r]]++; tok[p] = r / K; wt[p] = val[r]; }
    int nmax = 0; for (int e = 0; e < E; e++) { int n = cnt[e + 1] - cnt[e]; if (n > nmax) nmax = n; }
    float *X = falloc((int64_t)nmax * D), *G = falloc((int64_t)nmax * I), *U = falloc((int64_t)nmax * I), *Y = falloc((int64_t)nmax * D);
    int8_t *AQ = malloc((size_t)nmax * D), *HQ = malloc((size_t)nmax * D);
    float *AS = falloc((int64_t)nmax);
    if (!AQ || !HQ) { fprintf(stderr, "OOM expert int8 scratch\n"); exit(1); }
    gq_act act; memset(&act, 0, sizeof act);
    for (int e = 0; e < E; e++) {
        int n = cnt[e + 1] - cnt[e]; if (!n) continue;
        const int *tl = tok + cnt[e]; const float *wl = wt + cnt[e];
#ifdef C30E_FIRST_DIVERGENCE
        int capture_row = -1, capture_iq2 = 0, capture_metal = 0;
#ifdef COLI_METAL
        int c30e_d3_multi_completed = 0;
#endif
        if (c30e_capture.file)
            for (int r = 0; r < n; r++)
                if (tl[r] == c30e_capture.row) capture_row = r;
#endif
        double _h0 = mp ? tm_now() : 0;
        double _xh0 = g_exec.on ? tm_now() : 0.0;
        Slot *sl = expert_hold(m, layer, e);
        if (g_exec.on) q36_exec_add(_hold_reg, tm_now() - _xh0, 1);
        if (mp) {
            g_mp_hold += tm_now() - _h0;
            g_mp_experts++;
            g_mp_pairs += n;
            /* one expert's weight bytes exactly as the matmuls read them: D rows
             * of I (gate), D rows of I (up), I rows of D (down) */
            int64_t rb1 = gq_row_bytes(gx->hg, I), rb2 = gq_row_bytes(gx->hu, I), rb3 = gq_row_bytes(gx->hd, D);
            if (rb1 >= 0 && rb2 >= 0 && rb3 >= 0)
                g_mp_bytes += (double)rb1 * D + (double)rb2 * D + (double)rb3 * I;
        }
        double _m0 = mp ? tm_now() : 0;
        for (int r = 0; r < n; r++) memcpy(X + (int64_t)r * D, x + (int64_t)tl[r] * D, sizeof(float) * (size_t)D);
        if (q36_exp_i8_on()) {   /* C10b: this expert as the idot contract, the rows' activations quantized per matmul input */
            q36_slot_i8(m, layer, sl);
            for (int r = 0; r < n; r++) AS[r] = dense_act_i8(X + (int64_t)r * D, D, AQ + (int64_t)r * D, NULL);
#ifdef COLI_METAL
            float *gu_outputs[2]={G,U};
            q36_e1_v2_cpu_scratch_write(gu_outputs,2,(uint64_t)n*I);
#endif
            matmul_q_idot(G, AQ, AS, sl->gi8, sl->rgi8, n, D, I);
            matmul_q_idot(U, AQ, AS, sl->ui8, sl->rui8, n, D, I);
        }
        else if (gq_int_ok(gx->hg, D) && gq_int_ok(gx->hu, D) && !gq_act_set(&act, X, n, D)) {
#ifdef C30E_FIRST_DIVERGENCE
            capture_iq2 = gx->hg == GQ_IQ2_XXS && gx->hu == GQ_IQ2_XXS;
#endif
#ifdef COLI_METAL
            if (q36_iq2_metal_enabled()) {
                for (int q = 0; q < 2*n; q++) q36_iq2_fb(Q36_IQ2_FB_CALLS);
                if (gx->hg!=GQ_IQ2_XXS || gx->hu!=GQ_IQ2_XXS) q36_iq2_fb(Q36_IQ2_FB_TYPE);
                else if (!q36_iq2_expert_metal_enabled()) q36_iq2_fb(Q36_IQ2_FB_UNREG);
            }
            int pair_ok = q36_iq2_xxs_metal_try2_batch(G,gq_slot_W(sl,gx,0),gx->hg,
                                                       U,gq_slot_W(sl,gx,1),gx->hu,&act,I);
            if (!pair_ok) {
#ifdef C30E_FIRST_DIVERGENCE
                if (getenv("C30E_ABORT_CPU_FALLBACK")) {
                    q36_e1_iq2_report();
                    exit(77);
                }
#endif
                float *gu_outputs[2]={G,U};
                q36_e1_v2_cpu_scratch_write(gu_outputs,2,(uint64_t)n*I);
                gq_matmul2_act(G, gq_slot_W(sl, gx, 0), gx->hg, U, gq_slot_W(sl, gx, 1), gx->hu, &act, I);
                if (gx->hg == GQ_IQ2_XXS && gx->hu == GQ_IQ2_XXS)
                    q36_e1_iq2_cpu_done();
                else {
                    int count = (gx->hg == GQ_IQ2_XXS) + (gx->hu == GQ_IQ2_XXS);
                    if (count) {
                        float *one_output=(gx->hg==GQ_IQ2_XXS)?G:U;
                        float *gu_outputs[2]={G,U};
                        q36_e1_iq2_cpu_direct_slices((uint64_t)n*count,1,I,
                                                     count==2?gu_outputs:&one_output,
                                                     count,(uint64_t)n*I);
                    }
                }
            }
#ifdef C30E_FIRST_DIVERGENCE
            else {
                capture_metal = 1;
#ifdef COLI_METAL
                /* For S>1, try2_batch is the gathered multi kernel. Defer the
                 * diagnostic record until the caller consumes both output slices. */
                c30e_d3_multi_completed = n > 1 && c30e_d3_pending.valid &&
                    c30e_d3_pending.gate==G && c30e_d3_pending.up==U;
#endif
            }
#endif
#else
            gq_matmul2_act(G, gq_slot_W(sl, gx, 0), gx->hg, U, gq_slot_W(sl, gx, 1), gx->hu, &act, I);
#endif

        }
        else {
#ifdef COLI_METAL
            float *gu_outputs[2]={G,U};
            q36_e1_v2_cpu_scratch_write(gu_outputs,2,(uint64_t)n*I);
#endif
            if (gq_matmul(G, X, gq_slot_W(sl, gx, 0), gx->hg, n, D, I) ||
                gq_matmul(U, X, gq_slot_W(sl, gx, 1), gx->hu, n, D, I)) {
                fprintf(stderr, "qwen36: expert gate/up CPU matrix failed; refusing incomplete output\n");
                exit(1);
            }
        }
#ifdef C30E_FIRST_DIVERGENCE
        if (capture_row >= 0 && capture_iq2) {
            int batch[] = {e, n, capture_row, capture_metal};
            c30e_capture_write(batch, sizeof(int), 4);
            c30e_capture_write(tl, sizeof(int), n);
            c30e_capture_write(wl, sizeof(float), n);
            c30e_capture_write(X, sizeof(float), (size_t)n * D);
            c30e_capture_write(act.q, 1, (size_t)n * D);
            c30e_capture_write(act.d, sizeof(float), (size_t)n * (D / 32));
            c30e_capture_write(G, sizeof(float), (size_t)n * I);
            c30e_capture_write(U, sizeof(float), (size_t)n * I);
            c30e_capture.experts++;
        }
#endif
        if (gx->sg) for (int64_t q = 0; q < (int64_t)n * I; q++) G[q] *= gx->sg[e];
        if (gx->su) for (int64_t q = 0; q < (int64_t)n * I; q++) U[q] *= gx->su[e];
        if (mp) g_mp_mm += tm_now() - _m0;
        double _a0 = mp ? tm_now() : 0;
#ifdef COLI_METAL
#ifdef C30E_FIRST_DIVERGENCE
        e1_phase c30e_d3_phase = q36_e1_phase();
        unsigned long long c30e_d3_consumed_before =
            g_q36_e1_v2_consumed[(int)c30e_d3_phase];
#endif
        for (int off=0;off<n;off+=64) {
            int b=n-off<64?n-off:64;
            q36_e1_v2_accept(G+(int64_t)off*I,(uint64_t)b*I);
            q36_e1_v2_accept(U+(int64_t)off*I,(uint64_t)b*I);
        }
#ifdef C30E_FIRST_DIVERGENCE
        if (c30e_d3_multi_completed) {
            const unsigned long long consumed =
                g_q36_e1_v2_consumed[(int)c30e_d3_phase] - c30e_d3_consumed_before;
            const uint64_t expected = 2ULL * (uint64_t)n * (uint64_t)I;
            const unsigned long long expected_commands=((unsigned long long)n+63ULL)/64ULL;
            if (!c30e_d3_pending.valid || c30e_d3_pending.gate!=G ||
                c30e_d3_pending.up!=U || c30e_d3_pending.phase!=c30e_d3_phase ||
                c30e_d3_phase!=E1_PHASE_PREFILL ||
                c30e_d3_pending.submitted_commands!=expected_commands ||
                c30e_d3_pending.completed_commands!=expected_commands ||
                c30e_d3_pending.rows!=(uint64_t)n || c30e_d3_pending.inner!=(uint64_t)I ||
                c30e_d3_pending.submitted_units!=expected ||
                c30e_d3_pending.completed_units!=expected ||
                c30e_d3_pending.published_units!=expected ||
                consumed!=expected) {
                fprintf(stderr, "[qwen36 c30e-e1-d3] conservation failure layer=%d expert=%d rows=%d\n",
                        layer,e,n);
                fflush(stderr);
                exit(78);
            }
            fprintf(stderr, "[qwen36 c30e-e1-d3] phase=prefill layer=%d expert=%d rows=%d matrices=2 inner=%d "
                            "commands=%u dispatches=%u submitted_units=%llu completed_units=%llu "
                            "published_units=%llu consumed_units=%llu cpu_fallback_units=0\n",
                    layer,e,n,(int)c30e_d3_pending.inner,c30e_d3_pending.submitted_commands,
                    2U*c30e_d3_pending.submitted_commands,
                    (unsigned long long)c30e_d3_pending.submitted_units,
                    (unsigned long long)c30e_d3_pending.completed_units,
                    (unsigned long long)c30e_d3_pending.published_units,consumed);
            fflush(stderr);
            c30e_d3_last=c30e_d3_pending;
            c30e_d3_records++;
            c30e_d3_pending=(C30ED3Pending){0};
        }
#endif
#endif
        for (int64_t q = 0; q < (int64_t)n * I; q++) { float gv = G[q]; G[q] = (gv / (1.f + expf(-gv))) * U[q]; }
        if (!q36_exp_i8_on() && q36_iq2_verbose_on())
            __sync_fetch_and_add(&g_q36_iq2_gu_matrices_read,
                                 (unsigned long long)((gx->hg==GQ_IQ2_XXS)+(gx->hu==GQ_IQ2_XXS)));
        if (mp) g_mp_act += tm_now() - _a0;
        double _d0 = mp ? tm_now() : 0;
        if (q36_exp_i8_on()) {   /* C10b: the rows of G as the down's int8 activations */
            for (int r = 0; r < n; r++) AS[r] = dense_act_i8(G + (int64_t)r * I, I, HQ + (int64_t)r * I, NULL);
#ifdef COLI_METAL
            float *down_outputs[1]={Y};
            q36_e1_v2_cpu_scratch_write(down_outputs,1,(uint64_t)n*D);
#endif
            matmul_q_idot(Y, HQ, AS, sl->di8, sl->rdi8, n, I, D);
        }
        else
#ifdef COLI_METAL
        {
            float *down_outputs[1]={Y};
            q36_e1_v2_cpu_scratch_write(down_outputs,1,(uint64_t)n*D);
#endif
        if (gq_matmul(Y, G, gq_slot_W(sl, gx, 2), gx->hd, n, I, D)) {
            fprintf(stderr, "qwen36: expert down CPU matrix failed; refusing incomplete output\n");
            exit(1);
        }
#ifdef COLI_METAL
        }
#endif
#ifdef C30E_FIRST_DIVERGENCE
        if (capture_row >= 0 && capture_iq2) {
            c30e_capture_write(G, sizeof(float), (size_t)n * I);
            c30e_capture_write(Y, sizeof(float), (size_t)n * D);
        }
#endif
        if (gx->sd) for (int64_t q = 0; q < (int64_t)n * D; q++) Y[q] *= gx->sd[e];
        if (m->L[layer].post_en)   /* Muse Spark: every expert's output scaled, then normalised */
            for (int r = 0; r < n; r++) rmsnorm_scaled(Y + (int64_t)r * D, Y + (int64_t)r * D, m->L[layer].post_en, D, c->post_eps);
        for (int r = 0; r < n; r++) {
            float *os = out + (int64_t)tl[r] * D; const float *ys = Y + (int64_t)r * D; const float w = wl[r];
            for (int d = 0; d < D; d++) os[d] += w * ys[d];
        }
        if (mp) g_mp_mm += tm_now() - _d0;
        slot_release(sl);
    }
#ifdef C30E_FIRST_DIVERGENCE
    if (c30e_capture.file)
        c30e_capture_write(out + (int64_t)c30e_capture.row * D, sizeof(float), D);
#endif
    q36_exec_moe_enter(_prev_hook);
    q36_exec_end(_whole_reg, _xp_whole, 1);
    gq_act_free(&act);
    free(cnt); free(tok); free(wt); free(fill); free(X); free(G); free(U); free(Y); free(AQ); free(HQ); free(AS);
}

/* moe_ex: logits_in (the router's raw rows, S x E) when the caller already has them,
 * else NULL and the router runs here; routed_only = 1 leaves the shared expert out,
 * so `out` gets the routed experts' rank-order sum alone (the Vulkan dense chain runs
 * the router and the shared expert on the device and adds them there). moe() is
 * moe_ex(..., NULL, 0): the same operations in the same order as before. */
static void moe_ex(Model *m, Layer *l, int layer, float *x, int S, float *out,
                   const float *logits_in, int routed_only) {
    /* D: the experts' width, the rows of x and out (Muse Spark's latent, hidden otherwise) */
    Cfg *c = &m->c; int D = q36_eh(c), E = c->n_experts, K = c->topk, I = c->inter;
    if (E == 0 || (c->dense_layer && c->dense_layer[layer])) {   /* a dense model, or a Flint dense layer */
        memset(out, 0, (int64_t)S*D*sizeof(float));
        if (routed_only) return;
        float *g = falloc(l->sh_I), *u = falloc(l->sh_I), *hh = falloc(D);
        qwen_shared_experts_cpu(m, l, x, S, out, g, u, hh);
        free(g); free(u); free(hh);
        (void)layer;
        return;
    }
    float *logits = falloc((int64_t)S*E);
    double _tr = tm_now();
    if (logits_in) memcpy(logits, logits_in, (size_t)S*E*sizeof(float));
    else matmul_d(logits, x, &l->gate, S, D, E);
    tm_add(S, 4, tm_now()-_tr);
    /* the router's bias: on a softmax router a term of the logits; on a sigmoid one
     * (Muse Spark's e_score_correction_bias) it moves the choice of the top-k only, and
     * the chosen experts weigh their sigmoid */
    const float *selb = c->has_bias && l->gate_bias && c->router_sigmoid ? l->gate_bias : NULL;
    if (c->has_bias && l->gate_bias && !selb) {
        for (int s = 0; s < S; s++) { float *pr = logits + (int64_t)s*E; for (int e = 0; e < E; e++) pr[e] += l->gate_bias[e]; }
    }
    memset(out, 0, (int64_t)S*D*sizeof(float));
    float *g = falloc(I), *u = falloc(I), *hh = falloc(D);
    /* shared expert scratch: its own width, which is not the routed experts' (Flint: 1024 and 512) */
    const int SIw = c->shared_inter > I ? c->shared_inter : I;
    float *sh = falloc(SIw), *shu = falloc(SIw), *shd = falloc(D);
    /* When a qpack container owns the routed experts, they run through
     * the MLX-affine path (Metal on Apple, CPU reference elsewhere);
     * neither the CUDA tier nor the expert_ffn kernel is consulted.
     * Routing, shared expert, and the combine stay on the CPU below. */
    /* GGUF: the experts as the file stores them, ggml blocks no tier reads (moe_gq_run) */
    /* Muse Spark's prompt rows go to the CPU's batched path (each expert read once for every row
     * routed to it): the CUDA chain's frame does not run its experts, and the tier's host step
     * takes a token at a time */
    const int qt_rows = qt_ready() && qt_experts_on() && !(c->muse && S >= 16);
    int use_gq = g_gguf && !vkt_ready() && !qt_rows;   /* the device tiers take a GGUF's experts */
    int use_qq = !use_gq && qq_active();
    int use_qt = !use_gq && !use_qq && qt_rows;   /* a trunk-only tier leaves the experts to the paths below */
    /* the Vulkan tier takes the routed experts of every format it was given
     * (moe_vk_run): the routing is collected first, as for the shared kernel */
    int use_vk = !use_gq && !use_qq && !use_qt && vkt_ready();
    int use_xf = !use_gq && !use_qq && !use_qt && !use_vk && xf_mode(m);
    /* prefill re-plan: this layer's routing counts over the prompt rows */
    uint32_t *rp_cnt = (use_qt && S > 1 && prefill_replan_on()) ? calloc((size_t)E, sizeof(uint32_t)) : NULL;
    int *xidx = use_xf || use_vk || use_gq ? malloc(sizeof(int) * (size_t)S * K) : NULL;
    float *xval = use_xf || use_vk || use_gq ? falloc((int64_t)S * K) : NULL;
    /* A prompt's routing in parallel (the shared kernel's and the Vulkan tier's, which
     * collect the routing first): softmax, group-limited top-k and renormalisation per
     * token are independent, each exactly as the loop below; the momentum logits cross
     * tokens but never feed the routing, so they go first in token order, and the
     * bookkeeping (collected experts, frequencies, the tier's history) after, in token
     * order. Not with cache routing or the agreement meter, whose state crosses tokens.
     * 1011 tokens of Qwen3.6: about 4 ms a layer on one core. */
    int par_route = (use_xf || use_vk || use_gq) && S >= 64 && !g_cache_route && !g_route_agree && E <= 1024 && K <= 256 &&
                    !(c->n_group > 1 && c->n_group > E);
    if (par_route) {
        if (m->momentum_logits && m->pilot_smooth > 0.f) {
            float *ema = m->momentum_logits + (int64_t)layer * E;
            for (int s = 0; s < S; s++) {
                const float *pr = logits + (int64_t)s*E;
                int is_zero = 1; for (int e = 0; e < E; e++) if (ema[e] != 0.f) { is_zero = 0; break; }
                if (is_zero) { for (int e = 0; e < E; e++) ema[e] = pr[e]; }
                else { for (int e = 0; e < E; e++) ema[e] = (1.f - m->pilot_smooth)*pr[e] + m->pilot_smooth*ema[e]; }
            }
        }
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < S; s++) {
            float *pr = logits + (int64_t)s*E;
            router_probs(c, pr, E);
            uint8_t keep[1024]; int Ec = E;
            if (c->n_group > 1 && c->n_group <= Ec) {
                int per = E / c->n_group;
                float gs[1024];
                for (int gi = 0; gi < c->n_group; gi++) {
                    float b1 = -1e30f, b2 = -1e30f;
                    for (int e = gi*per; e < gi*per+per; e++) { float v = pr[e]; if (v > b1) { b2=b1; b1=v; } else if (v > b2) b2=v; }
                    gs[gi] = b1 + b2;
                }
                uint8_t gkeep[1024] = {0};
                for (int kk = 0; kk < c->topk_group; kk++) {
                    int bg = -1; float bv = -1e30f;
                    for (int gi = 0; gi < c->n_group; gi++) { if (!gkeep[gi] && gs[gi] > bv) { bv = gs[gi]; bg = gi; } }
                    if (bg < 0) break; gkeep[bg] = 1;
                }
                for (int e = 0; e < Ec; e++) keep[e] = 0;
                for (int gi = 0; gi < c->n_group; gi++) if (gkeep[gi]) for (int e = gi*per; e < gi*per+per; e++) keep[e] = 1;
            } else {
                for (int e = 0; e < Ec; e++) keep[e] = 1;
            }
            int *idx = xidx + (int64_t)s*K; float *val = xval + (int64_t)s*K;
            for (int kk = 0; kk < K; kk++) {
                int best = -1; float bv = -1e30f;
                for (int e = 0; e < E; e++) {
                    if (!keep[e]) continue;
                    int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;}
                    const float ce = selb ? pr[e] + selb[e] : pr[e];
                    if (!taken && ce > bv) { bv = ce; best = e; }
                }
                idx[kk] = best; val[kk] = best >= 0 ? pr[best] : 0.f;
            }
            for (int kk = 0; kk < K; kk++) if (idx[kk] < 0) { idx[kk] = -1 - kk; val[kk] = 0.f; }   /* degraded: below */
            float sm=0; for (int kk=0;kk<K;kk++) sm+=val[kk]; if (sm>0) for (int kk=0;kk<K;kk++) val[kk]/=sm;
        }
        for (int s = 0; s < S; s++) {
            int *idx = xidx + (int64_t)s*K;
            for (int kk = 0; kk < K; kk++) {   /* the serial loop's degradation, its warning once */
                if (idx[kk] >= 0) continue;
                static int warned_par;
                if (!warned_par) {
                    warned_par = 1;
                    fprintf(stderr, "[router] non-finite logits at layer %d, or fewer than top-k "
                                    "experts eligible: selection degraded\n", layer);
                }
                idx[kk] = kk;
            }
#ifdef C30E_FIRST_DIVERGENCE
            if (c30e_qual_pos() == m->kv_len + S) {
                c30e_qual_write(C30E_QUAL_ROUTE_IDS, m->kv_len + S, layer, s,
                                idx, (size_t)K * sizeof(int));
                c30e_qual_write(C30E_QUAL_ROUTE_WEIGHTS, m->kv_len + S, layer, s,
                                xval + (int64_t)s*K, (size_t)K * sizeof(float));
            }
#endif
            if (m->resident_collecting)
                for (int kk = 0; kk < K; kk++) m->seen[(int64_t)layer * E + idx[kk]] = 1;
            if (!m->hot_pinned && m->freq) {
                uint32_t *freq_l = m->freq + (int64_t)layer * E;
                for (int kk = 0; kk < K; kk++) freq_l[idx[kk]]++;
            }
            if (use_vk && m->vk_hist) rt_count(layer, idx, K);
        }
    }
    for (int s = par_route ? S : 0; s < S; s++) {
        float *pr = logits + (int64_t)s*E;
        if (m->momentum_logits && m->pilot_smooth > 0.f) {
            float *ema = m->momentum_logits + (int64_t)layer * E;
            int is_zero = 1; for (int e = 0; e < E; e++) if (ema[e] != 0.f) { is_zero = 0; break; }
            if (is_zero) { for (int e = 0; e < E; e++) ema[e] = pr[e]; }
            else { for (int e = 0; e < E; e++) ema[e] = (1.f - m->pilot_smooth)*pr[e] + m->pilot_smooth*ema[e]; }
        }
#ifdef C30E_FIRST_DIVERGENCE
        int capture_route = c30e_capture.file && s == c30e_capture.row;
        if (capture_route) {
            c30e_capture_write(x + (int64_t)s * D, sizeof(float), D);
            c30e_capture_write(pr, sizeof(float), E);
        }
#endif
        router_probs(c, pr, E);
        /* group-limited top-k selection */
        uint8_t keep[1024]; int Ec = E < 1024 ? E : 1024;
        if (c->n_group > 1 && c->n_group <= Ec) {
            int per = E / c->n_group;
            float gs[1024];
            for (int gi = 0; gi < c->n_group; gi++) {
                float b1 = -1e30f, b2 = -1e30f;
                for (int e = gi*per; e < gi*per+per; e++) { float v = pr[e]; if (v > b1) { b2=b1; b1=v; } else if (v > b2) b2=v; }
                gs[gi] = b1 + b2;
            }
            uint8_t gkeep[1024] = {0};
            for (int kk = 0; kk < c->topk_group; kk++) {
                int bg = -1; float bv = -1e30f;
                for (int gi = 0; gi < c->n_group; gi++) { if (!gkeep[gi] && gs[gi] > bv) { bv = gs[gi]; bg = gi; } }
                if (bg < 0) break; gkeep[bg] = 1;
            }
            for (int e = 0; e < Ec; e++) keep[e] = 0;
            for (int gi = 0; gi < c->n_group; gi++) if (gkeep[gi]) for (int e = gi*per; e < gi*per+per; e++) keep[e] = 1;
        } else {
            for (int e = 0; e < Ec; e++) keep[e] = 1;
        }
        int idx[256]; float val[256];
        if (g_cache_route && !selb) {
            RouteCtx rc = { m, layer };
            route_select(pr, keep, E, K, g_route_j, g_route_m, g_route_p, g_route_alpha,
                         route_level, &rc, idx, val, &m->route);
        } else {
            for (int kk = 0; kk < K; kk++) {
                int best = -1; float bv = -1e30f;
                for (int e = 0; e < E; e++) {
                    if (!keep[e]) continue;
                    int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;}
                    const float ce = selb ? pr[e] + selb[e] : pr[e];
                    if (!taken && ce > bv) { bv = ce; best = e; }
                }
                idx[kk] = best; val[kk] = best >= 0 ? pr[best] : 0.f;
            }
            if (g_route_agree) {            /* plain routing: full agreement by construction */
                m->route.agree_hit += (uint64_t)K; m->route.agree_tot += (uint64_t)K; m->route.kl_n++;
            }
        }
        /* SEC: an all-NaN router row (a corrupt tile, an fp overflow) leaves best at
         * -1 above -- NaN > bv is false for every expert -- and route_select pads
         * with -1 when fewer than K experts rank. Every consumer below takes the id
         * as an index and a file offset: expert_get() went looking for experts.-1.
         * Same degradation as rt_router_pick in route_trace.h, which this engine
         * does not include: the slot's own index, in range because topk <=
         * n_experts is a config check, at weight 0 so the slot adds nothing. */
        for (int kk = 0; kk < K; kk++) {
            if (idx[kk] >= 0) continue;
            static int warned;
            if (!warned) {
                warned = 1;
                fprintf(stderr, "[router] non-finite logits at layer %d, or fewer than top-k "
                                "experts eligible: selection degraded\n", layer);
            }
            idx[kk] = kk; val[kk] = 0.f;
        }
        if (m->resident_collecting) {
            for (int kk = 0; kk < K; kk++) if (idx[kk] >= 0) m->seen[(int64_t)layer * E + idx[kk]] = 1;
        }
        if (s == S - 1 && getenv("ROUTE_DEBUG")) {   /* routing of the last token: chosen experts and the margin to the first one left out */
            float nxt = -1e30f; for (int e = 0; e < E; e++) { int t = 0; for (int j = 0; j < K; j++) if (idx[j] == e) t = 1; if (!t && pr[e] > nxt) nxt = pr[e]; }
            fprintf(stderr, "[route] layer %d:", layer); for (int j = 0; j < K; j++) fprintf(stderr, " %d(%.7f)", idx[j], val[j]);
            fprintf(stderr, " | next %.7f margin %.2e\n", nxt, val[K - 1] - nxt);
        }
        /* HF renormalizes the top-k router weights unconditionally */
        { float sm=0; for (int kk=0;kk<K;kk++) sm+=val[kk]; if (sm>0) for (int kk=0;kk<K;kk++) val[kk]/=sm; }
#ifdef C30E_FIRST_DIVERGENCE
        if (c30e_qual_pos() == m->kv_len + S) {
            c30e_qual_write(C30E_QUAL_ROUTE_IDS, m->kv_len + S, layer, s,
                            idx, (size_t)K * sizeof(int));
            c30e_qual_write(C30E_QUAL_ROUTE_WEIGHTS, m->kv_len + S, layer, s,
                            val, (size_t)K * sizeof(float));
        }
        if (capture_route) {
            c30e_capture_write(pr, sizeof(float), E);
            c30e_capture_write(idx, sizeof(int), K);
            c30e_capture_write(val, sizeof(float), K);
        }
        {
            const char *path = getenv("C30E_ROUTER_TRACE");
            if (path && *path) {
                FILE *f = fopen(path, "a");
                if (f) {
                    fprintf(f, "%d %d %d %d", m->kv_len, S, s, layer);
                    for (int kk = 0; kk < K; kk++)
                        fprintf(f, " %d:%.9g", idx[kk], val[kk]);
                    fputc('\n', f);
                    fclose(f);
                }
            }
        }
#endif
        if (!m->hot_pinned && m->freq) {
            uint32_t *freq_l = m->freq + (int64_t)layer * E;
            for (int kk = 0; kk < K; kk++) if (idx[kk] >= 0) freq_l[idx[kk]]++;
        }
        if (rp_cnt) for (int kk = 0; kk < K; kk++) if (idx[kk] >= 0) rp_cnt[idx[kk]]++;
        const float *xs = x + (int64_t)s*D;
        if (use_qq) {
            /* A failed expert is fatal: once the container owns the routed
             * experts there is no other weight source to fall back to, and a
             * silently skipped expert would just be a wrong answer. */
            for (int kk = 0; kk < K; kk++) {
                if (idx[kk] < 0) continue;
                if (!qq_expert_forward(layer, idx[kk], xs, val[kk],
                                       out + (int64_t)s*D)) {
                    fprintf(stderr, "qpack expert layer %d expert %d failed"
                            " -- refusing\n", layer, idx[kk]);
                    exit(1);
                }
            }
        } else if (use_xf || use_vk || use_gq) {
            for (int kk = 0; kk < K; kk++) { xidx[s*K+kk] = idx[kk]; xval[s*K+kk] = val[kk]; }
            if (use_vk && m->vk_hist) rt_count(layer, idx, K);   /* the tier's history (.coli_usage) */
        } else if (use_qt) {
            /* CUDA expert tier: run the resident experts as async groups on
             * all devices, compute the misses on the CPU (overlapped), then
             * collect the GPU results. The residents go first and are never
             * read into RAM for it: below full residency the RAM cache and the
             * VRAM tier then add up instead of holding the same experts. */
            double _q0 = tm_now();
            uint32_t qmask = qt_issue(layer, idx, K, xs);
            double _q1 = tm_now();
            qt_cpu_misses(m, layer, xs, idx, val, qmask, out + (int64_t)s*D, g, u, hh);
            /* Compute the shared expert NOW so it overlaps with the GPU
             * groups; the common block below is skipped. Not for a caller that
             * wants the routed experts only (the dense chain runs the shared
             * expert on the device, qwen36_cuda_chain.h). */
            if (l->sh_I > 0 && !routed_only) {   /* the layer's own width, as the chains and the batch read it */
                double _ts2 = tm_now();
                int Ish = l->sh_I;
                if (!qtd(l->qth_shg, sh, xs, D, Ish))  matmul_d(sh, xs, &l->sh_g, 1, D, Ish);
                if (!qtd(l->qth_shu, shu, xs, D, Ish)) matmul_d(shu, xs, &l->sh_u, 1, D, Ish);
                for (int i = 0; i < Ish; i++) { float sv = sh[i]; sh[i] = (sv / (1.f + expf(-sv))) * shu[i]; }
                if (!qtd(l->qth_shd, shd, sh, Ish, D)) matmul_d(shd, sh, &l->sh_d, 1, Ish, D);
                float sgate = 1.f;
                if (l->sh_gate) {
                    float sg = 0.f; const float *wg = l->sh_gate;
                    for (int i = 0; i < D; i++) sg += xs[i] * wg[i];
                    sgate = 1.f / (1.f + expf(-sg));
                }
                float *os = out + (int64_t)s*D;
                for (int d = 0; d < D; d++) os[d] += sgate * shd[d];
                tm_add(S, 3, tm_now()-_ts2);
            }
            double _q2 = tm_now();
            if(!(l->post_en ? qt_take_scaled(qmask, val, K, out + (int64_t)s*D, l->post_en, c->post_eps)
                            : qt_take(qmask, val, K, out + (int64_t)s*D))){
                fprintf(stderr,"qwen36: CUDA expert collection failed at layer %d; stopping inference\n",layer);
                exit(1);
            }
            if (tm_on() && S==1) {
                extern double g_qt_iss, g_qt_cpu, g_qt_tak;
                g_qt_iss += _q1-_q0; g_qt_cpu += _q2-_q1; g_qt_tak += tm_now()-_q2;
            }
        } else {
            for (int kk = 0; kk < K; kk++) {
                Slot *e = expert_hold(m, layer, idx[kk]);   /* the PILOT worker may not evict it mid-matmul */
                slot_ensure_int8(m, e);
                matmul_qe(g, xs, e->g, e->gs, D, I);
                matmul_qe(u, xs, e->u, e->us, D, I);
                for (int i = 0; i < I; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
                matmul_qd(hh, g, e->d, e->ds, I, D);
                slot_release(e);
                if (l->post_en) rmsnorm_scaled(hh, hh, l->post_en, D, c->post_eps);   /* Muse Spark */
                float w = val[kk];
                float *os = out + (int64_t)s*D;
                for (int d = 0; d < D; d++) os[d] += w * hh[d];
            }
        }
    }
    if (rp_cnt) { qt_replan(layer, rp_cnt, prefill_replan_cap()); free(rp_cnt); }   /* this layer's swaps upload while the next layers compute */
    if (use_xf) { moe_xf_run(m, layer, x, S, out, xidx, xval); free(xidx); free(xval); }
    if (use_vk) { moe_vk_run(m, l, layer, x, S, out, xidx, xval, routed_only); free(xidx); free(xval); }
    if (use_gq) { moe_gq_run(m, layer, x, S, out, xidx, xval); free(xidx); free(xval); }
    /* The CUDA tier keeps its per-token shared block above because it overlaps
     * resident GPU experts, and the Vulkan tier computes it inside moe_vk_run while
     * its batch runs.  CPU prefill instead traverses each shared matrix once per
     * bounded chunk. */
    if (!use_qt && !use_vk && !routed_only) qwen_shared_experts_cpu(m,l,x,S,out,sh,shu,shd);
    free(logits); free(g); free(u); free(hh); free(sh); free(shu); free(shd);
}
/* Muse Spark's feed-forward: the router on the hidden width, the experts at theirs
 * (ehid) between the two projections, normalised in front (pre_en); moe_ex runs the
 * routed experts on the latent rows and normalises every expert's output. */
static void moe_muse(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    Cfg *c = &m->c; const int D = c->hidden, L = q36_eh(c), E = c->n_experts;
    float *logits = falloc((int64_t)S*E), *lat = falloc((int64_t)S*L), *lo = falloc((int64_t)S*L);
    double _tr = tm_now();
    matmul_d(logits, x, &l->gate, S, D, E);
    tm_add(S, 4, tm_now()-_tr);
    if (!qtd_batch(l->qth_ld, lat, x, S, D, L)) matmul_d(lat, x, &l->lat_d, S, D, L);
    for (int s = 0; s < S; s++) rmsnorm_row(lat + (int64_t)s*L, lat + (int64_t)s*L, l->pre_en, L, c->eps);
    moe_ex(m, l, layer, lat, S, lo, logits, 1);
    if (!qtd_batch(l->qth_lu, out, lo, S, L, D)) matmul_d(out, lo, &l->lat_u, S, L, D);
    free(logits); free(lat); free(lo);
}
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    if (m->c.muse) { moe_muse(m, l, layer, x, S, out); return; }
    moe_ex(m, l, layer, x, S, out, NULL, 0);
}

/* Gated DeltaNet (linear_attention) forward — recurrent gated-delta-rule.
 * Mirrors HF Qwen3_5MoeGatedDeltaNet with a carried causal-conv ring + recurrent
 * state S[h]=[kdim,vdim]. The conv ring and S persist in m->DN_conv/rec[layer]
 * across step() calls (prefill chunk -> decode tokens). Math validated
 * torch-free against the prefill (zero-padded conv) path in tools/_ref_dn_stream.py.
 *
 * Per token: qkv=x@qkv^T; z=x@z^T; b=x@b^T; a=x@a^T; beta=sigmoid(b);
 *   g=-exp(A_log)*softplus(a+dt_bias);
 *   conv_out[c]=silu(sum_{kk} w[kk]*ring[kk] + w[convk-1]*qkv[c]); advance ring;
 *   split conv_out -> q_in/k_in/v_in; repeat_interleave q,k by rep; l2norm
 *   (q scaled by 1/sqrt(kdim)); recurrence S[h]*=exp(g); kv=k@S; delta=(v-kv)*beta;
 *   S+=k (x) delta; out=q@S; per-head Gated RMSNorm (plain weight) -> out_proj. */
/* Bound both the host result block and device input/output staging. */
static int dnproj_batch_rows(int S, int H, int O) {
    int64_t rows = (32LL << 20) / (((int64_t)H + O) * sizeof(float));
    if (rows < 1) rows = 1;
    if (rows > 256) rows = 256;
    return S < rows ? S : (int)rows;
}

/* Host/device state hand-over for a DeltaNet layer that runs on the GPU. The
 * host arrays are canonical: the device copy is a cache that is fresh (holds
 * what the host holds) or ahead (host_stale: the device advanced). */
static void dn_gpu_push(Model *m, int layer) {
    if (!m->dn_dev_fresh[layer]) {
        if (qt_dn_gpu_set_state(layer, m->DN_conv[layer], m->DN_rec[layer])) m->dn_dev_fresh[layer] = 1;
    }
}
static void dn_gpu_pull(Model *m, int layer) {
    if (m->dn_host_stale && m->dn_host_stale[layer]) {
        if (qt_dn_gpu_get_state(layer, m->DN_conv[layer], m->DN_rec[layer])) m->dn_host_stale[layer] = 0;
        else fprintf(stderr, "[dn] layer %d: could not read the GPU state back; the CPU continues from a stale copy\n", layer);
    }
}
static void dn_gpu_pull_all(Model *m) {
    if (!m->dn_dev) return;
    for (int i = 0; i < m->c.n_layers; i++) if (!m->c.is_attn[i]) dn_gpu_pull(m, i);
}
/* the host state was rewritten (reset, restore): the device copy is old */
static void dn_gpu_invalidate(Model *m) {
    if (!m->dn_dev_fresh) return;
    memset(m->dn_dev_fresh, 0, (size_t)m->c.n_layers);
    memset(m->dn_host_stale, 0, (size_t)m->c.n_layers);
}
static int dn_gpu_env_on(void) {
    static int on = -1;
    if (on < 0) { const char *p = getenv("Q36_DN_GPU"); on = p && *p == '1'; }
    return on;
}

/* LFM3's short gated convolution (HF Lfm3ShortConv): B, C, x = in_proj(x) in three, then
 * out_proj(C * conv(B * x)). The conv is causal and by channel over dn_convk taps,
 * conv[t] = sum_k w[k] * bx[t + k - (K-1)]; the K-1 rows before the step come from the ring
 * (DN_conv[layer], [hidden, K-1], oldest first, deltanet's layout) and the step's rows go in
 * after them, each conversation's own in a multiplexed step, and a verify keeps the ring after
 * each row as deltanet does. A prompt runs channel by channel, every row in order: the same
 * sums in the same order as one row at a time. */
static void shortconv(Model *m, Layer *l, int layer, const float *x, int S, float *out) {
    Cfg *c = &m->c;
    const int D = c->hidden, K = c->dn_convk, W = K - 1;
    float *bcx = falloc((int64_t)S * 3 * D), *y = falloc((int64_t)S * D);
    if (!qtd_batch(l->qth_scin, bcx, x, S, D, 3 * D)) matmul_d(bcx, x, &l->sc_in, S, D, 3 * D);
    const Q36Row *mr = m->mux_rows;
    float *ring = m->DN_conv ? m->DN_conv[layer] : NULL;
    #pragma omp parallel for schedule(static) if ((int64_t)S * D >= 65536)
    for (int ch = 0; ch < D; ch++) {
        const float *w = l->sc_conv + (int64_t)ch * K;
        for (int s = 0; s < S; s++) {
            float *rg = (mr ? mr[s].seq->DN_conv[layer] : ring) + (int64_t)ch * W;
            const float *r = bcx + (int64_t)s * 3 * D;
            const float bx = r[ch] * r[2 * D + ch];
            float acc = 0.f;
            for (int k = 0; k < W; k++) acc += w[k] * rg[k];
            acc += w[W] * bx;
            for (int k = 0; k + 1 < W; k++) rg[k] = rg[k + 1];
            rg[W - 1] = bx;
            y[(int64_t)s * D + ch] = r[D + ch] * acc;
            /* a verify: the ring after each of its first snap_rows rows (q36_spec_rollback) */
            if (s < m->snap_rows) memcpy(m->snap_conv[s][layer] + (int64_t)ch * W, rg, (size_t)W * sizeof(float));
        }
    }
    if (!qtd_batch(l->qth_scout, out, y, S, D, D)) matmul_d(out, y, &l->sc_out, S, D, D);
    free(bcx); free(y);
}

static void deltanet(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out) {
    (void)pos_base;
    Cfg *c = &m->c;
    int vh = c->dn_vheads, vk = c->dn_kheads, kdim = c->dn_kdim, vdim = c->dn_vdim;
    int convk = c->dn_convk, conv_dim = c->dn_conv_dim;
    int rep = vh / vk;
    int key_dim_tot = vk * kdim;
    int value_dim = vh * vdim;
    float scale = 1.f / sqrtf((float)kdim);
    int H = c->hidden;

    /* The projections have no recurrent dependency: the input ones (qkv, z, b,
     * a) run once for a bounded block of rows, the conv and the recurrence then
     * consume the block in order, and the out_proj runs once over the block's
     * normed outputs. Every kernel computes each row on its own, so a block
     * gives the bits of one call per token; what it changes is the device
     * path, which sees one S-row call (a GEMM) instead of S one-row GEMVs.
     * The CUDA tier projects qkv ++ z into one interleaved block (qkvz). */
    int proj_dim = conv_dim + value_dim;
    int B = dnproj_batch_rows(S, H, proj_dim);
    float *qkvz = falloc((int64_t)B * proj_dim);
    float *qkvb = falloc((int64_t)B * conv_dim);
    float *zb   = falloc((int64_t)B * value_dim);
    float *bb   = falloc((int64_t)B * vh);
    float *ab   = falloc((int64_t)B * vh);
    float *outrb = falloc((int64_t)B * value_dim);
    float *beta= falloc(vh);
    float *gg  = falloc(vh);
    float *conv_out = falloc(conv_dim);
    float *q = falloc(vh * kdim);
    float *k = falloc(vh * kdim);
    float *outv = falloc(value_dim);
    float *kv = falloc(vdim);
    float *delta = falloc(vdim);

    /* [vh*kdim*vdim] and [conv_dim*(convk-1)]; a multiplexed step parks every
     * conversation and takes each row's below */
    float *rec = m->DN_rec ? m->DN_rec[layer] : NULL;
    float *ring = m->DN_conv ? m->DN_conv[layer] : NULL;
    FILE *dbg = layer == 0 && getenv("DN_DBG") ? fopen(getenv("DN_DBG"), "wb") : NULL;

    /* Decode token with the layer on the GPU: gates on the CPU (two tiny
     * matmuls), everything else -- in_proj, conv, recurrence, gated norm,
     * out_proj -- in one device chain, host in, host out. The state stays on
     * the card; the host copy is refreshed only when something on the CPU
     * asks for it (dn_gpu_pull). */
    if (S == 1 && m->dn_dev && qt_dn_gpu_ready(layer)) {
        extern double g_dn_sub[4];
        double _g0 = tm_now();
        matmul(bb, x, l->dn_b, 1, H, vh);
        matmul(ab, x, l->dn_a, 1, H, vh);
        for (int h = 0; h < vh; h++) {
            beta[h] = 1.f / (1.f + expf(-bb[h]));
            gg[h] = expf(-expf(l->dn_alog[h]) * softplus_f(ab[h] + l->dn_dtbias[h]));   /* egh */
        }
        dn_gpu_push(m, layer);
        int ok = m->dn_dev_fresh[layer] && qt_dn_gpu_step(layer, x, out, gg, beta);
        if (ok) {
            m->dn_host_stale[layer] = 1;
            if (tm_on()) g_dn_sub[0] += tm_now() - _g0;
            if (dbg) fclose(dbg);
            free(qkvz); free(qkvb); free(zb); free(bb); free(ab); free(outrb);
            free(beta); free(gg);
            free(conv_out); free(q); free(k); free(outv); free(kv); free(delta);
            return;
        }
        /* the tier turned the layer off: continue on the CPU from the state
         * the card still holds (a failed step may or may not have advanced it) */
        dn_gpu_pull(m, layer);
    } else if (m->dn_dev) {
        dn_gpu_pull(m, layer);              /* prefill or a CPU-only layer: the host must be current */
    }

    for (int base = 0; base < S; base += B) {
        int rows = S - base < B ? S - base : B;
        const float *xb = x + (int64_t)base * H;
        extern double g_dn_sub[4];
        double _d0 = tm_now();
        double _dn_stage = (S > 1 && rows > 1 && !m->mux_rows && !dbg &&
                            m->snap_rows <= 0 && tm_on()) ? tm_now() : 0.0;
        int gpu_block = qt_dnproj_ready(layer) && qt_dnproj_matmul_batch(layer, qkvz, xb, rows, H, proj_dim);
        if (!gpu_block) {
            matmul_d(qkvb, xb, &l->dn_qkv, rows, H, conv_dim);
            matmul_d(zb,   xb, &l->dn_z,   rows, H, value_dim);
        }
        matmul(bb, xb, l->dn_b, rows, H, vh);
        matmul(ab, xb, l->dn_a, rows, H, vh);
        if (_dn_stage) { g_dn_pre_sub[0] += tm_now() - _dn_stage; _dn_stage = tm_now(); }
        if (tm_on() && S==1){ double t=tm_now(); g_dn_sub[0]+=t-_d0; _d0=t; }
        /* A prompt's block (not a multiplexed step, a verify or DN_DBG): the conv by channel with
         * every row in order, then each value head with every row in turn while its state is in
         * one core's cache, two passes over it a row (the decay with k^T S, the update with q^T S
         * on the updated row) and its gated norm, in one parallel region for the block. The
         * per-row loop below forked a region per row for four passes. Every value is computed
         * from the same values with the same operations in the same order: the same bits. */
        if (rows > 1 && !m->mux_rows && !dbg && m->snap_rows <= 0) {
            float *conv_all = falloc((int64_t)rows * conv_dim);
            #pragma omp parallel for schedule(static)
            for (int cc = 0; cc < conv_dim; cc++) {
                const float *w = l->dn_conv + (int64_t)cc * convk;
                float *rg = ring + (int64_t)cc * (convk - 1);
                for (int r = 0; r < rows; r++) {
                    const float *qkv = gpu_block ? qkvz + (int64_t)r * proj_dim : qkvb + (int64_t)r * conv_dim;
                    float acc = 0.f;
                    for (int kk = 0; kk < convk - 1; kk++) acc += w[kk] * rg[kk];
                    acc += w[convk - 1] * qkv[cc];
                    conv_all[(int64_t)r * conv_dim + cc] = acc / (1.f + expf(-acc));   /* silu */
                    for (int kk = 0; kk < convk - 2; kk++) rg[kk] = rg[kk + 1];
                    rg[convk - 2] = qkv[cc];
                }
            }
            if (_dn_stage) { g_dn_pre_sub[1] += tm_now() - _dn_stage; _dn_stage = tm_now(); }
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < vh; h++) {
                float qh[512], kh[512], kvl[512], dl[512], ov[512];   /* kdim, vdim <= 512 */
                float *Sh = rec + (int64_t)h * kdim * vdim;
                const int vk_idx = g_dn_tiled ? h % vk : h / rep;
                for (int r = 0; r < rows; r++) {
                    const float *cv = conv_all + (int64_t)r * conv_dim;
                    const float *b = bb + (int64_t)r * vh, *a = ab + (int64_t)r * vh;
                    const float bet = 1.f / (1.f + expf(-b[h]));
                    const float g = (g_ssm_a_direct ? l->dn_alog[h] : -expf(l->dn_alog[h])) * softplus_f(a[h] + l->dn_dtbias[h]);
                    memcpy(qh, cv + (int64_t)vk_idx * kdim, kdim * sizeof(float));
                    memcpy(kh, cv + key_dim_tot + (int64_t)vk_idx * kdim, kdim * sizeof(float));
                    double sq = 1e-6; for (int d = 0; d < kdim; d++) sq += (double)qh[d] * qh[d];
                    double nq = sqrt(sq);
                    for (int d = 0; d < kdim; d++) qh[d] = (float)((double)qh[d] / nq * scale);
                    double sk = 1e-6; for (int d = 0; d < kdim; d++) sk += (double)kh[d] * kh[d];
                    double nk = sqrt(sk);
                    for (int d = 0; d < kdim; d++) kh[d] = (float)((double)kh[d] / nk);
                    const float egh = expf(g);
                    const float *vd = cv + 2 * key_dim_tot + (int64_t)h * vdim;
                    for (int vv = 0; vv < vdim; vv++) kvl[vv] = 0.f;
                    for (int kk = 0; kk < kdim; kk++) {
                        float kkd = kh[kk]; float *Sr = Sh + (int64_t)kk * vdim;
                        for (int vv = 0; vv < vdim; vv++) { Sr[vv] *= egh; kvl[vv] += kkd * Sr[vv]; }
                    }
                    for (int vv = 0; vv < vdim; vv++) dl[vv] = (vd[vv] - kvl[vv]) * bet;
                    for (int vv = 0; vv < vdim; vv++) ov[vv] = 0.f;
                    for (int kk = 0; kk < kdim; kk++) {
                        float kkd = kh[kk], qkd = qh[kk]; float *Sr = Sh + (int64_t)kk * vdim;
                        for (int vv = 0; vv < vdim; vv++) { Sr[vv] += kkd * dl[vv]; ov[vv] += qkd * Sr[vv]; }
                    }
                    const float *zr = (gpu_block ? qkvz + (int64_t)r * proj_dim + conv_dim : zb + (int64_t)r * value_dim) + (int64_t)h * vdim;
                    const float *w = l->dn_norm;
                    double ms = 0; for (int d = 0; d < vdim; d++) ms += (double)ov[d] * ov[d];
                    float rr = 1.f / sqrtf((float)(ms / vdim) + c->eps);
                    float *outr = outrb + (int64_t)r * value_dim + (int64_t)h * vdim;
                    for (int d = 0; d < vdim; d++) {
                        float val = ov[d] * rr * w[d];
                        outr[d] = val * zr[d] / (1.f + expf(-zr[d]));
                    }
                }
            }
            if (_dn_stage) { g_dn_pre_sub[2] += tm_now() - _dn_stage; _dn_stage = tm_now(); }
            free(conv_all);
        } else
        for (int r = 0; r < rows; r++) {
        if (m->mux_rows) { rec = m->mux_rows[base + r].seq->DN_rec[layer]; ring = m->mux_rows[base + r].seq->DN_conv[layer]; }
        const float *qkv = gpu_block ? qkvz + (int64_t)r * proj_dim : qkvb + (int64_t)r * conv_dim;
        const float *z = gpu_block ? qkv + conv_dim : zb + (int64_t)r * value_dim;
        const float *b = bb + (int64_t)r * vh, *a = ab + (int64_t)r * vh;
        float *outr = outrb + (int64_t)r * value_dim;
        for (int h = 0; h < vh; h++) {
            beta[h] = 1.f / (1.f + expf(-b[h]));
            gg[h] = (g_ssm_a_direct ? l->dn_alog[h] : -expf(l->dn_alog[h])) * softplus_f(a[h] + l->dn_dtbias[h]);
        }
        /* causal depthwise conv1d (groups=conv_dim, kernel=convk) with carried ring
         * (serial: ~33k FLOP, an OpenMP fork/join would cost more) */
        for (int cc = 0; cc < conv_dim; cc++) {
            const float *w = l->dn_conv + (int64_t)cc * convk;
            const float *rg = ring + (int64_t)cc * (convk - 1);
            float acc = 0.f;
            for (int kk = 0; kk < convk - 1; kk++) acc += w[kk] * rg[kk];
            acc += w[convk - 1] * qkv[cc];
            conv_out[cc] = acc / (1.f + expf(-acc));   /* silu */
        }
        /* advance ring: drop oldest, append current token's qkv */
        for (int cc = 0; cc < conv_dim; cc++) {
            float *rg = ring + (int64_t)cc * (convk - 1);
            for (int kk = 0; kk < convk - 2; kk++) rg[kk] = rg[kk + 1];
            rg[convk - 2] = qkv[cc];
        }
        if (tm_on() && S==1){ double t=tm_now(); g_dn_sub[1]+=t-_d0; _d0=t; }
        /* split into query/key (key_dim_tot each) + value (value_dim) */
        const float *q_in = conv_out;
        const float *k_in = conv_out + key_dim_tot;
        const float *v_in = conv_out + 2 * key_dim_tot;
        /* repeat_interleave q/k by rep along head dim (vk heads -> vh heads).
         * HF semantics (torch repeat_interleave): each key head is repeated
         * `rep` consecutive times, so VALUE head h takes KEY head (h / rep).
         * This is NOT h % vk. Verified against _ref_dn.py L245-247. */
        for (int h = 0; h < vh; h++) {
            int vk_idx = g_dn_tiled ? h % vk : h / rep;
            memcpy(q + (int64_t)h * kdim, q_in + (int64_t)vk_idx * kdim, kdim * sizeof(float));
            memcpy(k + (int64_t)h * kdim, k_in + (int64_t)vk_idx * kdim, kdim * sizeof(float));
        }
        /* per-head l2norm (+ scale q by 1/sqrt(kdim)); eps 1e-6 inside sqrt (HF default) */
        for (int oh = 0; oh < vh; oh++) {
            float *qh = q + (int64_t)oh * kdim;
            double sq = 1e-6; for (int d = 0; d < kdim; d++) sq += (double)qh[d] * qh[d];
            double nq = sqrt(sq);
            for (int d = 0; d < kdim; d++) qh[d] = (float)((double)qh[d] / nq * scale);
            float *kh = k + (int64_t)oh * kdim;
            double sk = 1e-6; for (int d = 0; d < kdim; d++) sk += (double)kh[d] * kh[d];
            double nk = sqrt(sk);
            for (int d = 0; d < kdim; d++) kh[d] = (float)((double)kh[d] / nk);
        }
        /* recurrent gated delta rule over the value heads (heads are
         * independent -> parallel; kv/delta thread-local) */
        /* One ledger call per DeltaNet layer per row on this path.  There are
         * 30 DeltaNet layers, so the factor 30 is the layer count: decode rows
         * book dec_dn_rec, speculative-verify rows book verify_dn_rec. */
        int _xreg_rec = q36_prefill_active() ? XPRE_DN_REC
                       : (S == 1 ? XDEC_DN_REC : XVERIFY_DN_REC);
        double _xp_rec = q36_exec_begin();
        int _xteam_rec = 1;
        #pragma omp parallel
        {
        int _xtid_rec = 0;
#ifdef _OPENMP
        _xtid_rec = omp_get_thread_num();
        if (_xtid_rec == 0) _xteam_rec = omp_get_num_threads();
#endif
        double _xb_rec = q36_exec_begin();
        #pragma omp for schedule(static) nowait
        for (int h = 0; h < vh; h++) {
            float kvl[512], dl[512];   /* vdim <= 512 */
            float *Sh = rec + (int64_t)h * kdim * vdim;
            float egh = expf(gg[h]);
            for (int t = 0; t < kdim * vdim; t++) Sh[t] *= egh;
            const float *kd = k + (int64_t)h * kdim;
            const float *vd = v_in + (int64_t)h * vdim;
            /* kv = kd @ Sh  (length vdim) */
            for (int vv = 0; vv < vdim; vv++) kvl[vv] = 0.f;
            for (int kk = 0; kk < kdim; kk++) {
                float kkd = kd[kk]; const float *Sr = Sh + (int64_t)kk * vdim;
                for (int vv = 0; vv < vdim; vv++) kvl[vv] += kkd * Sr[vv];
            }
            /* delta = (v - kv) * beta */
            for (int vv = 0; vv < vdim; vv++) dl[vv] = (vd[vv] - kvl[vv]) * beta[h];
            /* Sh += outer(kd, delta) */
            for (int kk = 0; kk < kdim; kk++) {
                float kkd = kd[kk]; float *Sr = Sh + (int64_t)kk * vdim;
                for (int vv = 0; vv < vdim; vv++) Sr[vv] += kkd * dl[vv];
            }
            /* out = qd @ Sh */
            const float *qd = q + (int64_t)h * kdim;
            float *ov = outv + (int64_t)h * vdim;
            for (int vv = 0; vv < vdim; vv++) ov[vv] = 0.f;
            for (int kk = 0; kk < kdim; kk++) {
                float qkd = qd[kk]; const float *Sr = Sh + (int64_t)kk * vdim;
            for (int vv = 0; vv < vdim; vv++) ov[vv] += qkd * Sr[vv];
            }
        }
        q36_exec_worker(_xreg_rec, _xtid_rec, _xb_rec);
        #pragma omp barrier
        }
        q36_exec_end(_xreg_rec, _xp_rec, _xteam_rec);
        if (tm_on() && S==1){ double t=tm_now(); g_dn_sub[2]+=t-_d0; _d0=t; }
        /* a verify: the state this row leaves, for the rollback of a draft rejected
         * after it (q36_spec_rollback) */
        if (base + r < m->snap_rows) {
            memcpy(m->snap_rec[base + r][layer], rec, (size_t)vh * kdim * vdim * sizeof(float));
            memcpy(m->snap_conv[base + r][layer], ring, (size_t)conv_dim * (convk - 1) * sizeof(float));
        }
        /* per-head Gated RMSNorm (plain weight, r=1/sqrt(mean+eps)) then silu(z) gate; the
         * out_proj runs over the block below.
         * HF Qwen3_5MoeRMSNormGated: out = (o*r)*weight * silu(z) = (o*r)*weight * z/(1+e^-z).
         * NB: it is silu (z in numerator), NOT sigmoid. */
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < vh; h++) {
            const float *o = outv + (int64_t)h * vdim;
            const float *zr = z + (int64_t)h * vdim;
            const float *w = l->dn_norm;
            double ms = 0; for (int d = 0; d < vdim; d++) ms += (double)o[d] * o[d];
            float r = 1.f / sqrtf((float)(ms / vdim) + c->eps);
            for (int d = 0; d < vdim; d++) {
                float val = o[d] * r * w[d];
                outr[(int64_t)h * vdim + d] = val * zr[d] / (1.f + expf(-zr[d]));
            }
        }
        if (dbg && base + r == 0) {   /* DN_DBG: the first token of layer 0 */
            fwrite(conv_out, sizeof(float), conv_dim, dbg);
            fwrite(q, sizeof(float), (int64_t)vh * kdim, dbg);
            fwrite(outv, sizeof(float), value_dim, dbg);
            fwrite(z, sizeof(float), value_dim, dbg);
            fwrite(outr, sizeof(float), value_dim, dbg);
        }
        }
        float *ob = out + (int64_t)base * H;
        if (rows == 1 ? !qtd(l->qth_dnout, ob, outrb, value_dim, H)
                      : !qtd_batch(l->qth_dnout, ob, outrb, rows, value_dim, H))
            matmul_d(ob, outrb, &l->dn_out, rows, value_dim, H);
        if (_dn_stage) g_dn_pre_sub[3] += tm_now() - _dn_stage;
        if (tm_on() && S==1){ g_dn_sub[3]+=tm_now()-_d0; }
        if (dbg && base == 0) {       /* ... its out_proj row and gates, then done */
            fwrite(ob, sizeof(float), H, dbg);
            fwrite(bb, sizeof(float), vh, dbg);
            fwrite(ab, sizeof(float), vh, dbg);
            for (int h = 0; h < vh; h++) beta[h] = 1.f / (1.f + expf(-bb[h]));
            fwrite(beta, sizeof(float), vh, dbg);
            for (int h = 0; h < vh; h++) gg[h] = -expf(l->dn_alog[h]) * softplus_f(ab[h] + l->dn_dtbias[h]);
            fwrite(gg, sizeof(float), vh, dbg);
            fclose(dbg); dbg = NULL;
        }
    }
    if (m->dn_dev_fresh) m->dn_dev_fresh[layer] = 0;   /* the host advanced: the device copy is old */
    free(qkvz); free(qkvb); free(zb); free(bb); free(ab); free(outrb);
    free(beta); free(gg);
    free(conv_out); free(q); free(k); free(outv); free(kv); free(delta);
}

/* The rest of the dense trunk, offered to the placer by name and layer with
 * the bytes of the dense-i8 copies (docs/qwen36-cuda-tier.md, "Placement"):
 *   dnout    -- the DeltaNet out_proj, one matrix per DeltaNet layer
 *   attnproj -- q, k, v, o of every attention layer, offered as one item
 *   shexp    -- gate, up, down of the shared expert, every layer
 * Measured on ds (CPU, 8 threads): of the 37.5 ms a DeltaNet layer stack
 * costs per decoded token, 23.4 are the input projections (already placeable
 * as "dnproj"), 8.3 the out_proj and norm, 3.3 the convolution and 2.4 the
 * recurrence -- the matmuls are the cost, not the recurrence, so this is
 * where the trunk goes. Offer order after lmhead and dnproj: dnout, attnproj,
 * shexp, each in layer order, so a partial placement is whole layers. A
 * component is offered only when every matrix of it has a dense-i8 copy. */
static void trunk_offer_dense(Model *m){
    Cfg *c = &m->c;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_attn[i]) continue;
        /* LFM3: a conv layer's two projections, its non-attention work */
        size_t b = c->lfm3 ? qdw_bytes(&m->L[i].sc_in) + qdw_bytes(&m->L[i].sc_out) : qdw_bytes(&m->L[i].dn_out);
        if (b) qt_trunk_offer("dnout", i, b);
    }
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->is_attn[i]) continue;
        Layer *l = &m->L[i];
        size_t bq = qdw_bytes(&l->q), bk = qdw_bytes(&l->k), bv = qdw_bytes(&l->v), bo = qdw_bytes(&l->o);
        if (bq && bk && bv && bo) qt_trunk_offer("attnproj", i, bq + bk + bv + bo + qdw_bytes(&l->ag));
    }
    /* The shared expert is offered only on request (Q36_OFFER_SHEXP=1). On the
     * card it is 120 synchronous small GEMVs per token that sit between
     * qt_issue and qt_take, where on the CPU it hides behind the expert group:
     * measured on the 35B, 3070, shared 3.7-4.0 ms/token on the CPU against
     * 6.3 on the same card and 11-12.7 with layers on a slower second card
     * (docs/qwen36-cuda-tier.md). A hand-written COLI_PLACE naming shexp is
     * still obeyed when the offer is made. */
    { const char *so = getenv("Q36_OFFER_SHEXP"), *cc = getenv("COLI_CUDA_CHAIN");   /* the chain runs it on the device, beside the host's experts */
      if ((so && *so == '1') || !(cc && *cc == '0'))
        for (int i = 0; i < c->n_layers; i++) {
            Layer *l = &m->L[i];
            size_t bg = qdw_bytes(&l->sh_g), bu = qdw_bytes(&l->sh_u), bd = qdw_bytes(&l->sh_d);
            if (bg && bu && bd) qt_trunk_offer("shexp", i, bg + bu + bd);
        } }
    /* Muse Spark's projections to and from the experts' width, under "shexp": the dense
     * work beside the routed experts (no shared expert there) */
    for (int i = 0; c->muse && i < c->n_layers; i++) {
        size_t bd = qdw_bytes(&m->L[i].lat_d), bu = qdw_bytes(&m->L[i].lat_u);
        if (bd && bu) qt_trunk_offer("shexp", i, bd + bu);
    }
}
/* After qt_init decided: upload what was placed, keep the handles in the
 * Layer. Every matrix falls back on its own, so a failed upload costs one
 * GEMV on the CPU, never the component. Returns the number of matrices
 * placed; `vram_bytes` gets their size. */
static int trunk_place_dense(Model *m, double *vram_bytes, int kinds[3]){
    Cfg *c = &m->c; int placed = 0; double vram = 0;
    kinds[0] = kinds[1] = kinds[2] = 0;   /* dnout, attnproj, shexp: the line says which went up */
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        if (!c->is_attn[i] && c->lfm3) {
            int dev = qt_place_of("dnout", i);
            l->qth_scin = qdw_place(&l->sc_in, dev); l->qth_scout = qdw_place(&l->sc_out, dev);
            if (l->qth_scin) { placed++; kinds[0]++; vram += (double)qdw_bytes(&l->sc_in); }
            if (l->qth_scout) { placed++; kinds[0]++; vram += (double)qdw_bytes(&l->sc_out); }
        } else if (!c->is_attn[i]) {
            l->qth_dnout = qdw_place(&l->dn_out, qt_place_of("dnout", i));
            if (l->qth_dnout) { placed++; kinds[0]++; vram += (double)qdw_bytes(&l->dn_out); }
        } else {
            int dev = qt_place_of("attnproj", i);
            l->qth_q = qdw_place(&l->q, dev); l->qth_k = qdw_place(&l->k, dev);
            l->qth_v = qdw_place(&l->v, dev); l->qth_o = qdw_place(&l->o, dev);
            if (l->qth_q) { placed++; kinds[1]++; vram += (double)qdw_bytes(&l->q); }
            if (l->qth_k) { placed++; kinds[1]++; vram += (double)qdw_bytes(&l->k); }
            if (l->qth_v) { placed++; kinds[1]++; vram += (double)qdw_bytes(&l->v); }
            if (l->qth_o) { placed++; kinds[1]++; vram += (double)qdw_bytes(&l->o); }
            if (l->ag.O && (l->qth_ag = qdw_place(&l->ag, dev))) { placed++; kinds[1]++; vram += (double)qdw_bytes(&l->ag); }
        }
        int dev = qt_place_of("shexp", i);
        l->qth_shg = qdw_place(&l->sh_g, dev); l->qth_shu = qdw_place(&l->sh_u, dev); l->qth_shd = qdw_place(&l->sh_d, dev);
        if (l->qth_shg) { placed++; kinds[2]++; vram += (double)qdw_bytes(&l->sh_g); }
        if (l->qth_shu) { placed++; kinds[2]++; vram += (double)qdw_bytes(&l->sh_u); }
        if (l->qth_shd) { placed++; kinds[2]++; vram += (double)qdw_bytes(&l->sh_d); }
        if (l->lat_d.O && (l->qth_ld = qdw_place(&l->lat_d, dev))) { placed++; kinds[2]++; vram += (double)qdw_bytes(&l->lat_d); }
        if (l->lat_u.O && (l->qth_lu = qdw_place(&l->lat_u, dev))) { placed++; kinds[2]++; vram += (double)qdw_bytes(&l->lat_u); }
    }
    if (vram_bytes) *vram_bytes = vram;
    return placed;
}

/* Measured, not assumed. The placer prices a trunk component by the bytes it
 * saves on the CPU's memory bus, which presumes the GPU answers a GEMV faster
 * than the CPU does. Four Tesla M10 (sm_50) said otherwise: every placed
 * component ran slower there, lm_head 68.8 ms against 41.7 on the CPU, and
 * decode fell from 3.56 to 2.68 tok/s (#1652). So before any trunk upload,
 * one DeltaNet input projection (the most numerous placed matrix) is timed
 * both ways on the device that would host it, ten GEMVs each, best of three
 * rounds after a warm-up, and the trunk goes to VRAM only if the GPU wins.
 * The CPU's ten GEMVs read ten layers' projections, not one ten times: one
 * 16 MiB projection (the 35B's) stays in a big L3 after the first GEMV, while
 * decode reads each projection once a step, from RAM. Beside an RTX PRO 6000
 * an EPYC 9B45 (three 32 MiB L3s) timed the one matrix at 0.050-0.051 ms
 * against the card's 0.045-0.046; under nsys the two tied and the trunk and
 * the experts went to the CPU: decode 21.5 tok/s, 113 on the card.
 * Only the automatic placement is questioned: a hand-written COLI_PLACE
 * stands. COLI_TRUNK_PROBE=0 skips the probe and trusts the placer. The
 * probe's copy stays resident (one projection, 16 MiB on the 35B). */
static int trunk_probe_gpu_wins(Model *m){
    const char *e = getenv("COLI_TRUNK_PROBE");
    if (e && *e == '0') return 1;
    if (!qt_place_is_auto()) return 1;
    Cfg *c = &m->c;
    QW *w = NULL, *cw[10]; int dev = QT_PLACE_CPU, nc = 0;
    for (int i = 0; i < c->n_layers && nc < 10; i++) {
        if (c->is_attn[i] || !m->L[i].dn_qkv.q) continue;
        if (!w) { w = &m->L[i].dn_qkv; dev = qt_place_of("dnproj", i); }
        if (m->L[i].dn_qkv.I == w->I && m->L[i].dn_qkv.O == w->O) cw[nc++] = &m->L[i].dn_qkv;
    }
    if (!w) return 1;                                /* dense-i8 off: nothing will be placed */
    if (dev == QT_PLACE_CPU) dev = qt_place_of("lmhead", 0);
    if (dev == QT_PLACE_CPU) return 1;               /* nothing placed: nothing to measure */
    int I = w->I, O = w->O;
    int h = qt_dense_init(w->q, w->sc, I, O, dev);
    if (h < 0) return 1;                             /* cannot measure: the placer's word stands */
    float *x = malloc((size_t)I * sizeof(float)), *y = malloc((size_t)O * sizeof(float));
    if (!x || !y) { free(x); free(y); return 1; }
    for (int i = 0; i < I; i++) x[i] = sinf(0.37f * (float)i);
    double gpu = 1e30, cpu = 1e30;
    for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 3; k++) if (!qt_dense_matmul(h, y, x, I, O)) { free(x); free(y); return 1; }
        double t0 = now_s();
        for (int k = 0; k < 10; k++) if (!qt_dense_matmul(h, y, x, I, O)) { free(x); free(y); return 1; }
        double tg = (now_s() - t0) / 10;
        /* with ten, the warm-up takes the last three, so the timed ten do not start in the cache it filled */
        for (int k = 0; k < 3; k++) matmul_q(y, x, cw[(7 + k) % nc]->q, cw[(7 + k) % nc]->sc, I, O);
        t0 = now_s();
        for (int k = 0; k < 10; k++) matmul_q(y, x, cw[k % nc]->q, cw[k % nc]->sc, I, O);
        double tc = (now_s() - t0) / 10;
        if (tg < gpu) gpu = tg;
        if (tc < cpu) cpu = tc;
    }
    free(x); free(y);
    int wins = gpu < cpu;
    fprintf(stderr, "[place] probe: one [%d x %d] int8 GEMV takes %.3f ms on CUDA dev %d, %.3f ms on the CPU -> trunk %s\n",
            O, I, gpu * 1e3, dev, cpu * 1e3, wins ? "to VRAM" : "stays on the CPU");
    return wins;
}

/* Only single-slot serve prefill supplies a control callback. Other
 * forwards, including decode, speculation and Segment, never read stdin. */
typedef struct {
    int (*poll)(void *ctx);
    void *ctx;
    int result;
} Q36StepControl;

typedef struct {
    double embedding_s, chunk_total_s, chunk_max_s;
    int chunk_count;
} Q36PrefillTiming;
static Q36PrefillTiming *g_q36_prefill_timing;
static int q36_prefill_active(void) { return g_q36_prefill_timing != NULL; }
static void q36_prefill_chunk_record(double seconds) {
    Q36PrefillTiming *timing = g_q36_prefill_timing;
    if (!timing || seconds < 0.0) return;
    timing->chunk_count++;
    timing->chunk_total_s += seconds;
    if (seconds > timing->chunk_max_s) timing->chunk_max_s = seconds;
}

/* The prompt's control for the chains (qwen36_chain.h, qwen36_cuda_chain.h): set by
 * step_ex_control around their forward, polled between two prompt chunks. A chain that
 * sees a STOP or CANCEL there returns 0 with control->result set: the chunks before it
 * stand on the device, and step_ex_control drops the whole prompt (q36_prefill_abort). */
static Q36StepControl *g_q36_ctl;
static inline int q36_chunk_control(void) {
    return g_q36_ctl && (g_q36_ctl->result = g_q36_ctl->poll(g_q36_ctl->ctx)) != 0;
}

static int layers_forward_control(Model *m, float *x, int S, int pos_base,
                                  int layer_begin, int layer_end,
                                  int allow_prefetch, FILE *lf, Q36StepControl *control) {
    Cfg *c = &m->c;
    int D = c->hidden;
    float *nrm = falloc((int64_t)S*D), *tmp = falloc((int64_t)S*D);
#ifdef C30E_FIRST_DIVERGENCE
    const int dump_row = getenv("C30E_LAYER_FIRST_ROW") ? 0 : S-1;
#else
    const int dump_row = S-1;
#endif
    for (int i = layer_begin; i < layer_end; i++) {
        if (control && (control->result = control->poll(control->ctx))) break;
        Layer *l = &m->L[i];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->in_ln, D, c->eps);
        double _t0 = tm_now();
        if (c->is_attn[i]) {
            attention(m, l, i, nrm, S, pos_base, tmp);
            tm_add(S, 1, tm_now()-_t0);
        } else if (c->lfm3) {
            shortconv(m, l, i, nrm, S, tmp);
            tm_add(S, 0, tm_now()-_t0);
        } else {
            deltanet(m, l, i, nrm, S, pos_base, tmp);
            tm_add(S, 0, tm_now()-_t0);
        }
        if (lf) fwrite(tmp + (int64_t)dump_row*D, sizeof(float), D, lf);   /* sublayer output */
        if (c->muse) for (int s = 0; s < S; s++) rmsnorm_plain(tmp + (int64_t)s*D, tmp + (int64_t)s*D, D, c->post_eps);
        if (c->lfm3) for (int s = 0; s < S; s++) rmsnorm_row(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_op, D, c->eps);
        q36_residual(x, tmp, l->ra_a, l->ra_b, S, D);
        if (lf) fwrite(x + (int64_t)dump_row*D, sizeof(float), D, lf);   /* post-deltanet residual */
        if (allow_prefetch && g_pilot >= 1 && S <= 8 && i + 1 < c->n_layers)
            pilot_prefetch(m, i + 1, x, S);
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
#ifdef C30E_FIRST_DIVERGENCE
        int capture = c30e_capture_begin(getenv("C30E_PREFILL_CAPTURE"),
            getenv("C30E_PREFILL_SELECT"), c30e_tf_prefill, pos_base, i, S,
            D, c->inter, c->n_experts, c->topk);
        if (capture) {
            if (c->muse || c->lfm3 || !g_gguf || l->post_en || l->rf_a ||
                m->gqx[i].sg || m->gqx[i].su || m->gqx[i].sd) {
                fprintf(stderr, "C30E capture: unsupported MoE path\n");
                exit(2);
            }
            c30e_capture_write(x + (int64_t)c30e_capture.row * D, sizeof(float), D);
        }
#endif
        _t0 = tm_now();
        moe(m, l, i, nrm, S, tmp);
        tm_add(S, 2, tm_now()-_t0);
        if (c->muse) for (int s = 0; s < S; s++) rmsnorm_scaled(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_fn, D, c->post_eps);
        if (c->lfm3) for (int s = 0; s < S; s++) rmsnorm_row(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_ffn, D, c->eps);
#ifdef C30E_FIRST_DIVERGENCE
        if (capture)
            c30e_capture_write(tmp + (int64_t)c30e_capture.row * D, sizeof(float), D);
#endif
        q36_residual(x, tmp, l->rf_a, l->rf_b, S, D);
#ifdef C30E_FIRST_DIVERGENCE
        if (capture) {
            c30e_capture_write(x + (int64_t)c30e_capture.row * D, sizeof(float), D);
            c30e_capture_finish(c->topk);
        }
#endif
        if (lf) fwrite(x + (int64_t)dump_row*D, sizeof(float), D, lf);
        if (allow_prefetch && g_pilot >= 2 && S <= 8 && i + 2 < c->n_layers)
            pilot_prefetch(m, i + 2, x, S);
        if (allow_prefetch && g_pilot >= 3 && S <= 8 && i + 3 < c->n_layers)
            pilot_prefetch(m, i + 3, x, S);
    }
    /* The last layer also has a boundary, before logits and prefix recording. */
    if (control && !control->result) control->result = control->poll(control->ctx);
    free(nrm); free(tmp);
    return control ? control->result : 0;
}

static void layers_forward_range(Model *m, float *x, int S, int pos_base,
                                 int layer_begin, int layer_end,
                                 int allow_prefetch, FILE *lf) {
    (void)layers_forward_control(m, x, S, pos_base, layer_begin, layer_end,
                                 allow_prefetch, lf, NULL);
}

/* Fotografia dello stato dopo un prefill "pinnato" (SUBMIT pin=1).
 *
 * A cosa serve. Punteggiare un menu chiuso significa mandare N volte
 * "prompt + opzione_i". Il prefisso condiviso e sempre lo stesso, ma
 * kv_prefix.h e tutto-o-niente: dopo l'opzione 1 lo stato tenuto e
 * "prompt + opzione_1", che NON e un prefisso di "prompt + opzione_2", e si
 * ricomincia da capo. Misurato su qwen36: 0,90 s quando il riuso prende,
 * 40 s quando non prende.
 *
 * Perche una fotografia e non il riuso parziale. Tenere il prefisso comune e
 * ricalcolare dalla divergenza e corretto per l'attenzione, che guarda solo
 * indietro, ma NON per gli strati ricorrenti: lo stato di una ricorrenza non
 * si riavvolge a una posizione arbitraria. qwen36 ha 30 layer lineari su 40.
 * Una fotografia invece funziona ovunque, perche riporta lo stato a un punto
 * in cui c'e davvero stato.
 *
 * Cosa contiene. Le righe KV delle posizioni del prompt non si copiano: non
 * sono state toccate, basta riportare indietro kv_len. Si copiano lo stato
 * ricorrente (DN_rec + DN_conv, ~63 MB su questo modello) e il vettore di
 * logit finale, cosi il predittore del primo token fresco esiste e la lettura
 * del prefill copre anche quello. */
static ColiPinPool g_pins;              /* piu scatti annidati, vedi pin_pool.h */
static const float *g_pin_logit = NULL; /* logit dello scatto rimesso */
static int    g_pin_use_logit = 0;   /* 1 quando questa richiesta e ripartita dalla fotografia */

/* Lo stato che questo motore deve fotografare oltre alle righe K/V: la
 * ricorrenza e la finestra di convoluzione di ogni strato DeltaNet. Sono
 * decine di MB per scatto, quindi COLI_PIN_SLOTS conta davvero qui. */
typedef struct { float **rec, **conv; int n_layers;
    float *mtp_pend; int mtp_len, mtp_valid;
} Q36PinState;

/* Stato della lettura del prefill: dichiarato qui perche step() lo consulta e
 * step() viene prima del codice di servizio che lo accende. Solo il servizio
 * lo accende e solo il servizio definisce serve_echo: senza main non esiste. */
#ifndef QWEN36_NO_MAIN
static int   g_echo_k  = 0;      /* 0 = spento */
static const char *g_echo_id = NULL;
static void serve_echo(const char *id, int pos, int token, const float *lo, int V, int k);
#endif
/* Clef's decision head reads the final-normed hidden state of EVERY position of
 * the prompt (clef_head.h). When set, step() writes them here, [S, hidden]; the
 * DECIDE path sets it around its one prefill and nothing else ever does. */
static float *g_hidden_sink = NULL;

static void q36_seq_swap(Model *m, Q36Seq *q);   /* below: a chain swaps a conversation in to rebuild it */
#ifdef COLI_VULKAN
#include "qwen36_chain.h"  /* COLI_VK_CHAIN: every layer's dense chain on the device */
#endif
static void q36_embed_row(Model *m, int id, int pos, float *row);
static int q36_cuda_tier_drafts(Model *m);   /* the CUDA tier whole, run by the CUDA chain */
#include "qwen36_mtp.h"    /* Q36_MTP: the MTP head drafts for the speculative step */
static void q36_mtp_lm_head(Model *m, const float *row, float *logits) {
    Cfg *c = &m->c;
#ifdef COLI_VULKAN
    /* the chain's lm_head on the device: one small frame */
    Q36Chain *ch = (Q36Chain *)m->vkchain;
    if (g_vk_chain && ch && ch->ok && !ch->failed && ch->head && ch->fin && ch->outd &&
        vkc_begin() && vkc_write(ch->fin, 0, row, (size_t)c->hidden * sizeof(float)) &&
        vkc_matmul(vk_qw_tensor(&m->lm_head), ch->fin, 0, ch->outd, 0, 1) && vkc_submit(1)) {
        memcpy(logits, vkc_ptr(ch->outd), (size_t)c->vocab * sizeof(float));
        return;
    }
#endif
    if (!qt_lmhead_matmul(logits, row, c->hidden, c->vocab)) matmul_d(logits, row, &m->lm_head, 1, c->hidden, c->vocab);
}
/* The scores of the lm_head rows ids[0..n) on one normed row, on the host: the MTP head's draft
 * list (Q36_MTP_VOCAB). Without host rows, the whole vocabulary and then the listed ids. */
static void q36_mtp_lm_rows(Model *m, const float *row, const int *ids, int n, float *scores) {
    Cfg *c = &m->c; const QW *w = &m->lm_head; int D = c->hidden;
    if (w->gq && g_gguf) {   /* GGUF-native: a listed row dequantized, then the dot */
        int rb = gq_row_bytes(w->gq_type, D);
        float *tmp = falloc(D);
        for (int j = 0; j < n; j++) {
            gq_dequant_row(w->gq_type, w->gq + (int64_t)ids[j] * rb, tmp, D);
            float a = dot_f32_lanes(row, tmp, D);
            scores[j] = a * w->gs;
        }
        free(tmp);
    } else if (w->q && w->sc && dense_idot_on()) {
        int8_t *xq = malloc((size_t)D);
        if (!xq) { fprintf(stderr, "OOM MTP activation\n"); exit(1); }
        float sx = dense_act_i8(row, D, xq, NULL);
#ifdef IDOT_R16
        if (w->q8r16) matmul_q_idot_rows_r16(scores, xq, sx, w->q, w->sc, ids, n, D);
        else
#endif
        matmul_q_idot_rows(scores, xq, sx, w->q, w->sc, ids, n, D);
        free(xq);
    } else if (w->q && w->sc) {
        for (int j = 0; j < n; j++)
            matmul_q(scores + j, row, w->q + (int64_t)ids[j] * D, w->sc + ids[j], D, 1);
    } else if (w->w) {
        for (int j = 0; j < n; j++)
            scores[j] = dot_f32_lanes(row, w->w + (int64_t)ids[j] * D, D);
    } else {
        float *full = falloc(c->vocab);
        q36_mtp_lm_head(m, row, full);
        for (int j = 0; j < n; j++) scores[j] = full[ids[j]];
        free(full);
    }
}

static void q36_embed_row(Model *m, int id, int pos, float *row) {
    int D = m->c.hidden;
    int vrow = (m->vis_map && pos < m->vis_map_len) ? m->vis_map[pos] : -1;
    if (vrow >= 0 && vrow < m->vis_rows_n)
        memcpy(row, m->vis_rows + (int64_t)vrow*D, D*sizeof(float));
    else if (m->embed_h)
        f16_to_f32_bulk(m->embed_h + (int64_t)id*D, row, D);
    else if (m->embed_gq) {   /* GGUF: the row decoded from its ggml blocks, times the ".scale" */
        gq_dequant_row(m->embed_type, m->embed_gq + (int64_t)id*m->embed_rb, row, D);
        if (m->embed_gs != 1.f) for (int d = 0; d < D; d++) row[d] *= m->embed_gs;
    }
    else if (m->embed_native.data) {
        if (!qem_row(&m->embed_native, id, row, (size_t)D)) { fprintf(stderr, "invalid embedding row for token %d\n", id); exit(1); }
    } else
        memcpy(row, m->embed + (int64_t)id*D, D*sizeof(float));
    if (m->c.muse && !(vrow >= 0 && vrow < m->vis_rows_n)) rmsnorm_plain(row, row, D, m->c.eps);   /* Muse Spark: the token's row normalised */
}

#ifdef COLI_CUDA
#include "qwen36_cuda_chain.h"  /* COLI_CUDA_CHAIN: every layer's dense chain on the CUDA device */
/* The CUDA chain's prompt staging (q36cc_gguf_stage_bytes), out of the tier's expert budget when
 * the card holds fewer than every routed expert of a GGUF (qt_reserve_short): taken from the
 * mirrors' room instead, a 16K prompt on Flint (RTX PRO 4000) found no memory for the routed
 * experts' buffers and took the host's step from then on. COLI_CUDA_HOST_POOL=0: none. */
static void q36_gguf_stage_reserve(Model *m) {
    const char *e = getenv("COLI_CUDA_HOST_POOL");
    size_t st = g_gguf && !(e && *e == '0') ? q36cc_gguf_stage_bytes(m) : 0, routed = 0;
    for (int i = 0; i < m->c.n_layers; i++) routed += !q36_dense_l(&m->c, i);
    if (st) qt_reserve_short(st, routed * (size_t)m->c.n_experts);
}
#endif

/* The CUDA tier with every routed expert on the device, run by the CUDA chain: what a step
 * computes no longer depends on what is resident, so a verify's rows get a decode step's
 * bits and the speculative step runs as on the Vulkan chain. Native Metal IQ2 experts
 * are also gated off: their S>1 routed path changes the first-row state and subsequent
 * greedy picks versus S=1 decode. A tier holding part of the
 * experts (the rest on the CPU, residency following the routed rows, rejected drafts'
 * too) keeps it off. */
static int q36_cuda_tier_drafts(Model *m) {
#ifdef COLI_CUDA
    if (!qt_ready() || !g_cuda_chain || m->dn_dev) return 0;
    for (int i = 0; i < m->c.n_layers; i++)
        for (int e = 0; e < m->c.n_experts && !q36_dense_l(&m->c, i); e++)   /* Flint's dense layers hold none */
            if (!qt_is_resident(i, e)) return 0;
    return 1;
#else
    (void)m;
    return 0;
#endif
}
#ifdef COLI_CUDA
#include "qwen36_mtp_cuda.h"   /* Q36_MTP: the head on the CUDA chain's device */
#endif

/* The forward: ids[0..S) at pos_base through every layer, the final norm and
 * lm_head on the last `nlogits` rows (one for a step, every row of a speculative
 * verify), each row's logits computed as a decode step computes them. */
static void q36_prefill_abort(Model *m);

#ifdef C30E_FIRST_DIVERGENCE
static uint64_t c30e_hash_bytes(uint64_t h, const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}
/* Bounded numeric state sample, diagnostic only. The hash trace below is kept
 * byte-for-byte unchanged; this writes a SEPARATE file so a hash-only harness
 * cannot be affected. Every line is capped at C30E_NUMERIC_CAP values per
 * layer/kind, taken by direct indexing (no whole-state copy or extra dump). */
#define C30E_NUMERIC_CAP 64
static void c30e_numeric_values(FILE *f, const char *event, int pos, int layer,
                                const char *kind, const void *base, int n, size_t es) {
    fprintf(f, "%s pos=%d layer=%d kind=%s n=%d", event, pos, layer, kind, n);
    for (int j = 0; j < n; j++) {
        float v;
        if (es == sizeof(uint16_t)) v = f16_to_f32(((const uint16_t *)base)[j]);
        else memcpy(&v, (const char *)base + (size_t)j * sizeof(float), sizeof v);
        fprintf(f, " %.9g", v);
    }
    fputc('\n', f);
}
static unsigned long long c30e_numeric_layer_mask(const Cfg *c) {
    const char *e = getenv("C30E_STATE_LAYERS");
    unsigned long long mask = c->n_layers >= 64 ? ~UINT64_C(0)
                                                : ((UINT64_C(1) << c->n_layers) - 1);
    if (!e || !*e) return mask;
    mask = 0;
    const char *p = e;
    while (*p) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 0 && v < 64) mask |= UINT64_C(1) << v;
        p = end;
        if (*p == ',') p++;
    }
    return mask;
}
static void c30e_state_trace(Model *m, int pos, int S, const char *event) {
    const char *path = getenv("C30E_STATE_TRACE");
    const char *npath = getenv("C30E_STATE_NUMERIC");
    if ((!path || !*path) && (!npath || !*npath)) return;
    const char *from = getenv("C30E_TRACE_FROM");
    if (from && pos < atoi(from)) return;
    FILE *f = path && *path ? fopen(path, "a") : NULL;
    FILE *nf = npath && *npath ? fopen(npath, "a") : NULL;
    if (!f && !nf) return;
    Cfg *c = &m->c;
    const uint64_t seed = UINT64_C(14695981039346656037);
    int nn = 8;
    const char *ne = getenv("C30E_STATE_NUMERIC_N");
    if (ne && *ne) {
        long v = strtol(ne, NULL, 10);
        if (v > 0) nn = v > C30E_NUMERIC_CAP ? C30E_NUMERIC_CAP : (int)v;
    }
    const unsigned long long lmask = c30e_numeric_layer_mask(c);
    if (f) fprintf(f, "%s pos=%d rows=%d kv_len=%d prefix_len=%d\n",
                   event, pos, S, m->kv_len, m->kvp.len);
    if (nf) fprintf(nf, "%s pos=%d rows=%d kv_len=%d prefix_len=%d ncap=%d\n",
                    event, pos, S, m->kv_len, m->kvp.len, nn);
    for (int i = 0; i < c->n_layers; i++) {
        uint64_t rec = seed, conv = seed, kv = seed;
        if (!c->is_attn[i]) {
            size_t nr = q36_rec_cells(c);
            size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
            if (f) {
                rec = c30e_hash_bytes(seed, m->DN_rec[i], nr * sizeof(float));
                conv = c30e_hash_bytes(seed, m->DN_conv[i], nc * sizeof(float));
            }
            if (nf && i < 64 && (lmask >> i) & 1) {
                int nrp = nr > (size_t)nn ? nn : (int)nr;
                int ncp = nc > (size_t)nn ? nn : (int)nc;
                c30e_numeric_values(nf, event, pos, i, "rec", m->DN_rec[i], nrp, sizeof(float));
                c30e_numeric_values(nf, event, pos, i, "conv", m->DN_conv[i], ncp, sizeof(float));
            }
        } else if (m->K[i] && m->V[i]) {
            int es = (int)q36_kv_es(), end = m->kv_len;
            if (f) for (int t = 0; t < end; t++)
                for (int h = 0; h < c->kv_heads; h++) {
                    size_t off = (size_t)q36_kv_at(m, i, h, t) * es;
                    size_t bytes = (size_t)c->k_head_dim * es;
                    kv = c30e_hash_bytes(kv, (const char *)m->K[i] + off, bytes);
                    kv = c30e_hash_bytes(kv, (const char *)m->V[i] + off, bytes);
                }
            if (nf && i < 64 && end > 0 && (lmask >> i) & 1) {
                size_t off = (size_t)q36_kv_at(m, i, 0, end - 1) * es;
                int dp = c->k_head_dim > nn ? nn : c->k_head_dim;
                const char *kb = (const char *)m->K[i] + off;
                const char *vb = (const char *)m->V[i] + off;
                c30e_numeric_values(nf, event, pos, i, "kvK", kb, dp, q36_kv_es());
                c30e_numeric_values(nf, event, pos, i, "kvV", vb, dp, q36_kv_es());
            }
        }
        if (f) fprintf(f, "%d %016llx %016llx %016llx\n", i,
                       (unsigned long long)rec, (unsigned long long)conv,
                       (unsigned long long)kv);
    }
    if (f) fclose(f);
    if (nf) fclose(nf);
}
/* Logical live state, not allocated capacity or a sparse hash. At the
 * forward boundary only; no restore/verification hook and no state mutation. */
static void c30e_qual_state(Model *m, const int *ids, int pos, int S) {
    Cfg *c = &m->c;
    if (c30e_qual_pos() != m->kv_len) return;
    int meta[] = { S, m->kv_len, m->kvp.len, c->n_layers,
                   c->vocab, c->topk, c->kv_heads, c->k_head_dim };
    c30e_qual_write(C30E_QUAL_META, m->kv_len, -1, -1, meta, sizeof meta);
    c30e_qual_write(C30E_QUAL_IDS, m->kv_len, -1, -1, ids, (size_t)S * sizeof(int));
    for (int l = 0; l < c->n_layers; l++) {
        if (!c->is_attn[l]) {
            c30e_qual_write(C30E_QUAL_REC, m->kv_len, l, -1, m->DN_rec[l],
                            q36_rec_cells(c) * sizeof(float));
            c30e_qual_write(C30E_QUAL_CONV, m->kv_len, l, -1, m->DN_conv[l],
                            (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float));
        } else {
            size_t es = q36_kv_es(), n = (size_t)c->k_head_dim * es;
            if (!m->K[l] || !m->V[l]) abort(); /* incomplete selected state */
            for (int t = 0; t < m->kv_len; t++)
                for (int h = 0; h < c->kv_heads; h++) {
                    size_t off = (size_t)q36_kv_at(m, l, h, t) * es;
                    int row = t * c->kv_heads + h;
                    c30e_qual_write(C30E_QUAL_K, m->kv_len, l, row,
                                    (const char *)m->K[l] + off, n);
                    c30e_qual_write(C30E_QUAL_V, m->kv_len, l, row,
                                    (const char *)m->V[l] + off, n);
                }
        }
    }
}
static void c30e_snapshot_trace(Model *m, int pos, const char *event) {
    const char *path = getenv("C30E_SNAPSHOT_TRACE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "a");
    if (!f) return;
    const uint64_t seed = UINT64_C(14695981039346656037);
    Cfg *c = &m->c;
    fprintf(f, "%s pos=%d kv_len=%d\n", event, pos, m->kv_len);
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_attn[i]) continue;
        size_t nr = q36_rec_cells(c) * sizeof(float);
        size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float);
        fprintf(f, "%d %016llx %016llx %016llx %016llx\n", i,
                (unsigned long long)c30e_hash_bytes(seed, m->snap_rec[0][i], nr),
                (unsigned long long)c30e_hash_bytes(seed, m->DN_rec[i], nr),
                (unsigned long long)c30e_hash_bytes(seed, m->snap_conv[0][i], nc),
                (unsigned long long)c30e_hash_bytes(seed, m->DN_conv[i], nc));
    }
    fclose(f);
}
static void c30e_token_trace(const float *logit, int vocab, int pos) {
    const char *path = getenv("C30E_TOKEN_TRACE");
    if (!path || !*path || !logit || vocab < 2) return;
    int a = 0, b = 1;
    if (logit[b] > logit[a]) { a = 1; b = 0; }
    for (int i = 2; i < vocab; i++) {
        if (logit[i] > logit[a]) { b = a; a = i; }
        else if (logit[i] > logit[b]) b = i;
    }
    FILE *f = fopen(path, "a");
    if (f) {
        fprintf(f, "%d %d %.9g %d %.9g %.9g\n", pos, a, logit[a], b, logit[b], logit[a]-logit[b]);
        fclose(f);
    }
}
#endif

static float *step_ex_control(Model *m, const int *ids, int S, int pos_base, int nlogits,
                              Q36StepControl *control) {
    Cfg *c = &m->c; int D = c->hidden;
    if (control) control->result = 0;
    if (m->resident_mode && m->first_step) m->resident_collecting = 1;
    /* Per-layer residual dump (last token) for torch-free cosine debugging.
     * Set DUMP_LAYERS=<path> to write n_layers * D raw float32 rows. */
    FILE *lf = NULL; const char *lfn = getenv("DUMP_LAYERS");
#ifdef C30E_FIRST_DIVERGENCE
    const char *c30e_layers = getenv("C30E_LAYER_TRACE");
    if (c30e_layers && *c30e_layers) {
        lf = fopen(c30e_layers, "ab");
        if (lf) { fwrite(&pos_base, sizeof pos_base, 1, lf); fwrite(&S, sizeof S, 1, lf); }
    } else
#endif
    if (lfn) { lf = fopen(lfn, "wb"); if (!lf) fprintf(stderr, "DUMP_LAYERS: cannot open %s\n", lfn); }
    if (g_pilot && m->token_count > 0) {
        pthread_mutex_lock(&g_pilot_mx);
        memset(m->is_queued, 0, (size_t)c->n_layers * c->n_experts);
        pthread_mutex_unlock(&g_pilot_mx);
    }
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) {
        /* The gather indexes embed by token id, so an id outside the vocabulary
         * reads off the end. Ids reach here from the tokenizer, from a serve
         * request and from the engine's own sampler -- three sources, one of
         * which is remote, and none of them checked until now. */
        if (ids[s] < 0 || ids[s] >= c->vocab) {
            fprintf(stderr, "token id %d out of range 0..%d -- refusing\n",
                    ids[s], c->vocab - 1);
            exit(1);
        }
    }
    /* a prompt's rows over the team: each decoded from the file's blocks on its own (LFM3's
     * Q6_K table, 2048 a row: on one thread the prompt waited for them before the device) */
    double embedding_started = now_s();
    #pragma omp parallel for schedule(static) if (S >= 16)
    for (int s = 0; s < S; s++) q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
    if (g_q36_prefill_timing)
        g_q36_prefill_timing->embedding_s += now_s() - embedding_started;
    tier_rebuild_evicted(m);
    int chain_n = 0;   /* layers the chain ran (a partial chain: the CPU runs the rest) */
    float *chain_logit = NULL;   /* the Vulkan or the CUDA chain ran the final norm and lm_head */
    int stopped = 0;   /* a chain saw the prompt's control between two chunks */
    (void)chain_logit; (void)stopped;
#ifdef COLI_VULKAN
    /* COLI_VK_CHAIN: the layers, the final norm and lm_head on the device; x comes
     * back only when the prefill read-out below needs every row. A partial chain
     * brings back every row's residual after its layers: the CPU continues from there. */
    if (g_vk_chain) {
        int echo = 0, rows_only = 0;
#ifndef QWEN36_NO_MAIN
        echo = g_echo_k > 0 && g_echo_id && S > 1;
#endif
        if (g_hidden_sink || g_q36_mtp.on) echo = 1;   /* the head reads every row */
        chain_logit = falloc((int64_t)nlogits * c->vocab);
        g_q36_ctl = control;
        chain_n = q36c_forward(m, x, S, pos_base, lf, echo, nlogits, chain_logit, &rows_only);
        g_q36_ctl = NULL;
        if (!chain_n && control && control->result) {   /* stopped between two prompt chunks */
            free(chain_logit); chain_logit = NULL; stopped = 1;
        } else if (!chain_n) {
            free(chain_logit); chain_logit = NULL;
            q36c_cpu_step(m, pos_base);
            /* Earlier chunks may have returned their final rows for Clef or
             * prompt logprobs. A failed forward replays every row on the CPU. */
            embedding_started = now_s();
            for (int s = 0; s < S; s++)
                q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
            if (g_q36_prefill_timing)
                g_q36_prefill_timing->embedding_s += now_s() - embedding_started;
        } else if (rows_only) { free(chain_logit); chain_logit = NULL; }
    }
#endif
#ifdef COLI_CUDA
    /* COLI_CUDA_CHAIN: the same on the CUDA device (qwen36_cuda_chain.h), every layer */
    if (g_cuda_chain && !chain_logit && !stopped) {
        int echo = 0, rows_only = 0;
#ifndef QWEN36_NO_MAIN
        echo = g_echo_k > 0 && g_echo_id && S > 1;
#endif
        if (g_hidden_sink || g_q36_mtp.on) echo = 1;   /* the head reads every row */
        chain_logit = falloc((int64_t)nlogits * c->vocab);
        g_q36_ctl = control;
        chain_n = q36cc_forward(m, x, S, pos_base, lf, echo, nlogits, chain_logit, &rows_only);
        g_q36_ctl = NULL;
        if (!chain_n && control && control->result) {
            free(chain_logit); chain_logit = NULL; stopped = 1;
        } else if (!chain_n) {
            free(chain_logit); chain_logit = NULL;
            q36cc_cpu_step(m, pos_base);
            embedding_started = now_s();
            for (int s = 0; s < S; s++)
                q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
            if (g_q36_prefill_timing)
                g_q36_prefill_timing->embedding_s += now_s() - embedding_started;
        } else if (rows_only) { free(chain_logit); chain_logit = NULL; }
    }
#endif
    if (stopped) {
        /* Some layers (or a chain's first chunks) may have advanced, others not. Neither
         * the previous prefix nor a partially processed prompt describes this state. */
        q36_prefill_abort(m);
        free(x);
        if (lf) fclose(lf);
        return NULL;
    }
    if (!chain_logit) {
        double chunk_started = now_s();
        if (layers_forward_control(m, x, S, pos_base, chain_n,
                                   c->n_layers, 1, lf, control)) {
            q36_prefill_abort(m);
            free(x);
            if (lf) fclose(lf);
            return NULL;
        }
        q36_prefill_chunk_record(now_s() - chunk_started);
    }
    if (g_q36_mtp.on) q36_mtp_feed(m, ids, S, pos_base, x);   /* either chain brought every row back */
    if (g_hidden_sink) {
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < S; s++)
            rmsnorm_row(g_hidden_sink + (int64_t)s*D, x + (int64_t)s*D, m->final_norm, D, c->eps);
    }
    /* Recorded HERE, where the tokens actually entered the state, rather than
     * derived from the caller's bookkeeping: the invariant that fed[0..len-1]
     * are the ids the state was built from is the whole safety argument. */
    kv_prefix_record(&m->kvp, ids, pos_base, S);
    /* the placeholders' ids do not say which picture they held */
    if (m->vis_map && m->vis_rows_n > 0) kv_prefix_taint(&m->kvp);
    m->token_count += S; m->freq_token_count += S;
    if (!m->hot_pinned && m->hot_n > 0 && m->freq_token_count >= m->warmup_tokens) pin_hot_experts(m);
    m->kv_len = pos_base + S;
#ifdef C30E_FIRST_DIVERGENCE
    c30e_state_trace(m, pos_base, S, "forward");
    c30e_qual_state(m, ids, pos_base, S);
#endif
    /* Lettura del prefill: una passata di lm_head per posizione, pagata SOLO
     * dalle richieste che hanno chiesto il canale. La posizione p predice il
     * token p+1, quindi si copre l'intero blocco fresco tranne il suo primo
     * token, il cui predittore sta nello stato precedente. Per questo il
     * chiamante arretra di uno il riuso del prefisso quando la lettura e
     * accesa: cosi il primo token dell'opzione ricade sempre qui dentro. */
#ifndef QWEN36_NO_MAIN
    if (g_echo_k > 0 && g_echo_id && S > 0) {
        float *erow = falloc(D), *elog = falloc(c->vocab);
        /* Il primo token fresco e predetto dallo stato PRECEDENTE, che dopo un
         * riavvolgimento e proprio quello fotografato: senza questi logit
         * l'opzione perderebbe il suo primo token, che spesso e l'unico. */
        if (g_pin_use_logit && g_pin_logit)
            serve_echo(g_echo_id, pos_base, ids[0], g_pin_logit, c->vocab, g_echo_k);
        else if (pos_base == 0)
            /* Nothing conditions position 0: its predictor is a state that does not exist
             * (a fresh slot has no previous token), and the case above is the only way to
             * hold one. Emit the same " nan 0" placeholder colibri.c's mux_echo writes for
             * an echo's position 0 (coli_logprob_tail: lo==NULL), which the gateway maps to
             * OpenAI's null. Without this frame the read-out starts at position 1 and the
             * gateway refuses the request by name rather than shifting every logprob by
             * one token. */
            serve_echo(g_echo_id, pos_base, ids[0], NULL, c->vocab, 0);
        for (int p = 0; p + 1 < S; p++) {
            rmsnorm_row(erow, x + (int64_t)p*D, m->final_norm, D, c->eps);
            if (!qt_lmhead_matmul(elog, erow, D, c->vocab))
                matmul_d(elog, erow, &m->lm_head, 1, D, c->vocab);
            q36_logits_out(c, elog, c->vocab);
            serve_echo(g_echo_id, pos_base + p + 1, ids[p+1], elog, c->vocab, g_echo_k);
        }
        free(erow); free(elog);
    }
#endif
    float *last = falloc(D);
    float *logit;
    if (chain_logit) logit = chain_logit;   /* the chain ran the final norm and lm_head */
    else
    logit = falloc((int64_t)nlogits * c->vocab);
    double _th = tm_now();
    if (!chain_logit)
    for (int r = 0; r < nlogits; r++) {
        float *lr = logit + (int64_t)r * c->vocab;
        rmsnorm_row(last, x + (int64_t)(S - nlogits + r)*D, m->final_norm, D, c->eps);
        if (!qt_lmhead_matmul(lr, last, D, c->vocab))
            matmul_d(lr, last, &m->lm_head, 1, D, c->vocab);
    }
    q36_logits_out(c, logit, (int64_t)nlogits * c->vocab);   /* the chain's too */
#ifdef C30E_FIRST_DIVERGENCE
    if (c30e_qual_pos() == pos_base + S) {
        for (int r = 0; r < nlogits; r++)
            c30e_qual_write(C30E_QUAL_LOGITS, pos_base + S, -1,
                            S - nlogits + r, logit + (int64_t)r * c->vocab,
                            (size_t)c->vocab * sizeof(float));
        c30e_qual_finish(pos_base + S);
    }
#endif
    if (tm_on()) { tm_add(S, 5, tm_now()-_th); if (S==1) g_tm_dec_tokens++; else g_tm_pre_tokens += S; }
    free(x); free(last);
    if (lf) fclose(lf);
    if (m->resident_collecting) {
        int prefill_end = m->first_step;
        apply_resident(m, prefill_end ? 0 : 1);   /* always report after prefill; quiet mid-decode */
        if (prefill_end) {
            m->first_step = 0;
            if (m->resident_mode < 2) m->resident_collecting = 0;  /* mode 1: stop after prefill */
            /* mode 2: keep collecting through decode for incremental pin */
        }
    }
    return logit;
}

static float *step_ex(Model *m, const int *ids, int S, int pos_base, int nlogits) {
    return step_ex_control(m, ids, S, pos_base, nlogits, NULL);
}

static float *step(Model *m, const int *ids, int S, int pos_base) {
    return step_ex(m, ids, S, pos_base, 1);
}

/* ---- several conversations at once (KV_SLOTS>1, serve_mux) --------------------
 * Each conversation owns a Q36Seq: its K and V rows, its DeltaNet state, its record
 * of the tokens its rows hold, an image turn's rope positions. The Model holds the
 * conversation a prefill runs on (q36_seq_swap trades it for a parked one); a decode
 * step parks them all and runs one forward over a row of each (q36_step_rows). */
static void q36_seq_swap(Model *m, Q36Seq *q) {
#define Q36_SEQ_SWAP(T,a,b) do { T t_ = (a); (a) = (b); (b) = t_; } while (0)
    Q36_SEQ_SWAP(void **, m->K, q->K); Q36_SEQ_SWAP(void **, m->V, q->V);
    Q36_SEQ_SWAP(float **, m->DN_rec, q->DN_rec); Q36_SEQ_SWAP(float **, m->DN_conv, q->DN_conv);
    Q36_SEQ_SWAP(int, m->kv_len, q->kv_len); Q36_SEQ_SWAP(kv_prefix, m->kvp, q->kvp);
    Q36_SEQ_SWAP(int *, m->mpos, q->mpos); Q36_SEQ_SWAP(int, m->mpos_len, q->mpos_len);
    Q36_SEQ_SWAP(int, m->rope_delta, q->rope_delta);
    Q36_SEQ_SWAP(int *, m->ring_pos, q->ring_pos);
#undef Q36_SEQ_SWAP
}

/* A conversation's state of its own, at the Model's KV capacity (ensure_kv sized it
 * for the whole context before the serve began): 0 when out of memory. */
static void q36_seq_free(Model *m, Q36Seq *q) {
    for (int i = 0; i < m->c.n_layers; i++) {
        if (q->K) free(q->K[i]); if (q->V) free(q->V[i]);
        if (q->DN_rec) free(q->DN_rec[i]); if (q->DN_conv) free(q->DN_conv[i]);
    }
    free(q->K); free(q->V); free(q->DN_rec); free(q->DN_conv);
    kv_prefix_free(&q->kvp); free(q->mpos); free(q->ring_pos);
    memset(q, 0, sizeof *q);
}
static int q36_seq_alloc(Model *m, Q36Seq *q) {
    Cfg *c = &m->c; memset(q, 0, sizeof *q);
    int n = c->n_layers;
    q->K = calloc((size_t)n, sizeof(void *)); q->V = calloc((size_t)n, sizeof(void *));
    q->DN_rec = calloc((size_t)n, sizeof(float *)); q->DN_conv = calloc((size_t)n, sizeof(float *));
    int ok = q->K && q->V && q->DN_rec && q->DN_conv && kv_prefix_alloc(&q->kvp, m->kv_cap);
    if (ok && m->kv_ring) {   /* the Model's layout: its sliding layers' rings */
        ok = (q->ring_pos = malloc((size_t)m->kv_ring * sizeof(int))) != NULL;
        for (int r = 0; ok && r < m->kv_ring; r++) q->ring_pos[r] = -1;
    }
    for (int i = 0; ok && i < n; i++) {
        if (c->is_attn[i]) {
            size_t kv = (size_t)c->kv_heads * q36_kv_rows(m, i) * c->k_head_dim;
            q->K[i] = malloc(kv * q36_kv_es()); q->V[i] = malloc(kv * q36_kv_es());
            ok = q->K[i] && q->V[i];
        } else if (m->DN_rec[i]) {
            q->DN_rec[i] = calloc(q36_rec_cells(c), sizeof(float));
            q->DN_conv[i] = calloc((size_t)c->dn_conv_dim * (c->dn_convk - 1), sizeof(float));
            ok = q->DN_rec[i] && q->DN_conv[i];
        }
    }
    if (!ok) { q36_seq_free(m, q); return 0; }
    return 1;
}

/* One decode step of several conversations: row s is the token ids[s] at
 * rows[s].pos of the conversation rows[s].seq, every conversation parked. The
 * projections, the routed experts and lm_head run once over the S rows; the
 * attention and DeltaNet read and write each row's own conversation (m->mux_rows).
 * The CPU kernels give a row the same bits whatever S is, so each conversation gets
 * the logits it would alone. Decode rows are never an image's. S rows of logits. */
static float *q36_step_rows(Model *m, const Q36Row *rows, const int *ids, int S) {
    /* serve_mux uses this path for ordinary decode without q36_spec_begin(). */
    g_q36_e1_phase = E1_PHASE_DECODE;
    Cfg *c = &m->c; int D = c->hidden;
    if (g_pilot && m->token_count > 0) {
        pthread_mutex_lock(&g_pilot_mx);
        memset(m->is_queued, 0, (size_t)c->n_layers * c->n_experts);
        pthread_mutex_unlock(&g_pilot_mx);
    }
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) {
        if (ids[s] < 0 || ids[s] >= c->vocab) {
            fprintf(stderr, "token id %d out of range 0..%d -- refusing\n", ids[s], c->vocab - 1);
            exit(1);
        }
        q36_embed_row(m, ids[s], INT_MAX, x + (int64_t)s*D);   /* never an image's row */
    }
    tier_rebuild_evicted(m);
    float *chain_logit = NULL;
#ifdef COLI_VULKAN
    /* the Vulkan chain, each row's attention and DeltaNet on its conversation's state on the
     * device (q36c_mux_step); else the host's path, every row's state on the host first */
    if (g_vk_chain) {
        chain_logit = falloc((int64_t)S * c->vocab);
        if (!q36c_mux_step(m, rows, S, x, chain_logit)) { free(chain_logit); chain_logit = NULL; q36c_mux_host(m, rows, S, 0); }
    }
#endif
#ifdef COLI_CUDA
    if (!chain_logit && g_cuda_chain) {   /* the same on the CUDA chain */
        chain_logit = falloc((int64_t)S * c->vocab);
        if (!q36cc_mux_step(m, rows, S, x, chain_logit)) { free(chain_logit); chain_logit = NULL; q36cc_mux_host(m, rows, S, 0); }
    }
#endif
    if (!chain_logit) {
        m->mux_rows = rows;
        layers_forward_range(m, x, S, 0, 0, c->n_layers, 1, NULL);
        m->mux_rows = NULL;
#ifdef COLI_VULKAN
        if (g_vk_chain) q36c_mux_host(m, rows, S, 1);
#endif
#ifdef COLI_CUDA
        if (m->cchain) q36cc_mux_host(m, rows, S, 1);
#endif
    }
    for (int s = 0; s < S; s++) {
        Q36Seq *q = rows[s].seq;
        kv_prefix_record(&q->kvp, ids + s, rows[s].pos, 1);
        q->kv_len = rows[s].pos + 1;
    }
    m->token_count += S; m->freq_token_count += S;
    if (!m->hot_pinned && m->hot_n > 0 && m->freq_token_count >= m->warmup_tokens) pin_hot_experts(m);
    if (chain_logit) {   /* the chain ran the final norm and lm_head */
        q36_logits_out(c, chain_logit, (int64_t)S * c->vocab);
        free(x);
        return chain_logit;
    }
    float *last = falloc((int64_t)S*D), *logit = falloc((int64_t)S * c->vocab);
    double _th = tm_now();
    for (int s = 0; s < S; s++) rmsnorm_row(last + (int64_t)s*D, x + (int64_t)s*D, m->final_norm, D, c->eps);
    /* the head once for every row; the CUDA tier's copy answers a row at a time */
    int on_card = 1;
    for (int s = 0; s < S && on_card; s++)
        on_card = qt_lmhead_matmul(logit + (int64_t)s * c->vocab, last + (int64_t)s*D, D, c->vocab);
    if (!on_card) matmul_d(logit, last, &m->lm_head, S, D, c->vocab);
    q36_logits_out(c, logit, (int64_t)S * c->vocab);
    if (tm_on()) { tm_add(S, 5, tm_now()-_th); g_tm_dec_tokens += S; }
    free(x); free(last);
    return logit;
}

static void pilot_realload(Model *m, int layer, int eid) {
    LCache *lc = &m->cache[layer]; Cfg *c = &m->c;
    pthread_mutex_lock(&g_pilot_mx);
    if (!m->is_queued[layer * c->n_experts + eid]) { pthread_mutex_unlock(&g_pilot_mx); return; }
    if (slot_indexed(m, layer, eid)) { m->is_queued[layer*c->n_experts+eid]=0; pthread_mutex_unlock(&g_pilot_mx); return; }
    Slot *s;
    if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, layer, s); }
    else {
        int lru = slot_victim(lc, layer, 0);
        if (lru < 0) { m->is_queued[layer*c->n_experts+eid]=0; pthread_mutex_unlock(&g_pilot_mx); return; }
        s = &lc->slots[lru]; s->pinned = 0;
        if (vkt_ram_first(layer, s->eid)) vkt_ram_gave();
    }
    cache_hide(m, layer, s); s->used = ++m->clock;
    pthread_mutex_unlock(&g_pilot_mx);
    double t_read0 = now_s();
    load_expert_merged(m, layer, eid, s);
    double t_read = now_s() - t_read0;
    pthread_mutex_lock(&g_pilot_mx);
    m->t_disk += t_read;        /* sotto lock: qui arrivano anche i thread del PILOT */
    cache_publish(m, layer, s, eid); s->pinned = m->is_pinned[layer*c->n_experts+eid]; s->used = ++m->clock;
    m->is_queued[layer*c->n_experts+eid] = 0; pthread_mutex_unlock(&g_pilot_mx);
}

static void *pilot_worker(void *arg) {
    (void)arg;
    while (1) {
        unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
        unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_ACQUIRE);
        if (r == w) { sleep_ms(1); continue; }
        int layer = pilot_q[r & 4095].l, eid = pilot_q[r & 4095].e;
        pilot_realload(pilot_m, layer, eid);
        __atomic_store_n(&pilot_r, r + 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void pilot_prefetch(Model *m, int lnext, const float *x, int S) {
    if (lnext < 0 || lnext >= m->c.n_layers || m->c.n_experts == 0) return;
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts;
    ensure_pilot_worker_started(m);
    const int samples = S < 8 ? S : 8;
    float *logits = falloc((int64_t)samples * E);
    Layer *l = &m->L[lnext];
    float *nrm_x = falloc((int64_t)samples * D);
    for (int s = 0; s < samples; s++) {
        int row = samples == S ? s : samples == 1 ? S - 1 : (int)((int64_t)s * (S - 1) / (samples - 1));
        rmsnorm_row(nrm_x + (int64_t)s*D, x + (int64_t)row*D, l->post_ln, D, c->eps);
    }
    matmul_d(logits, nrm_x, &l->gate, samples, D, E);   /* int8 copy (f32 may be freed) */
    free(nrm_x);
    for (int s = 0; s < samples; s++) {
        float *pr = logits + (int64_t)s*E;
        float *blended = pr;
        float *ema = m->momentum_logits + (int64_t)lnext*E;
        if (m->pilot_smooth > 0.f) {
            blended = falloc(E); int is_zero = 1;
            for (int e = 0; e < E; e++) if (ema[e] != 0.f) { is_zero = 0; break; }
            if (is_zero) { for (int e = 0; e < E; e++) { ema[e] = pr[e]; blended[e] = pr[e]; } }
            else { for (int e = 0; e < E; e++) { blended[e] = (1.f-m->pilot_smooth)*pr[e] + m->pilot_smooth*ema[e]; ema[e] = blended[e]; } }
        }
        int cand = 0; int idx[128];
        float max_logit = -1e30f; for (int e = 0; e < E; e++) if (blended[e] > max_logit) max_logit = blended[e];
        float *exps = falloc(E); float sum_exps = 0.f;
        for (int e = 0; e < E; e++) { exps[e] = expf(blended[e] - max_logit); sum_exps += exps[e]; }
        float cum_sum = 0.f; int min_cand = c->topk; int max_cand = c->topk * g_wide;
        if (max_cand < min_cand) max_cand = min_cand; if (max_cand > 128) max_cand = 128; if (max_cand > E) max_cand = E;
        for (int kk = 0; kk < max_cand; kk++) {
            int best = -1; float bv = -1.f;
            for (int e = 0; e < E; e++) { int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;} if (!taken && exps[e] > bv) { bv = exps[e]; best = e; } }
            if (best < 0) break;
            idx[kk] = best; cum_sum += bv; cand++;
            if (cum_sum >= m->pilot_conf_limit * sum_exps && cand >= min_cand) break;
        }
        free(exps);
        if (blended != pr) free(blended);
        for (int a = 0; a < cand-1; a++) for (int b = a+1; b < cand; b++)
            if (idx[b] >= 0 && (idx[a] < 0 || idx[a] > idx[b])) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
        for (int kk = 0; kk < cand; kk++) {
            int eid = idx[kk]; if (eid < 0) continue;
            int found = 0, fz = -1; pthread_mutex_lock(&g_pilot_mx); LCache *lc = &m->cache[lnext];
            Slot *resident = slot_indexed(m, lnext, eid);
            if (resident) { found = 1; fz = (int)(resident - lc->slots); }
            pthread_mutex_unlock(&g_pilot_mx);
            /* Lookahead: RAM-resident layer-L+1 candidates go to VRAM asynchronously.
             * Not in copy mode: the slot is not held here, and a recycled slot
             * would hand the tier another expert's bytes under this one's id. */
            if (found && fz >= 0 && qt_ready() && !qt_streaming()) {
                Slot *ps = &lc->slots[fz];
                /* Same int8 container case as the resident offer in moe():
                 * on an int8 container ps->g4 is NULL and the prefetch offer
                 * never fired (#1391). tier_offer_slot handles both formats. */
                if (!g_gguf) tier_offer_slot(m, lnext, eid, ps);   /* a GGUF's would write the slot's file rows unheld */
            }
            if (!found && vkt_ram_first(lnext, eid)) found = 1;   /* the device serves it: nothing to read */
            if (!found && qt_is_resident(lnext, eid)) found = 1;  /* the CUDA tier's too */
            if (!found) {
                int gidx = lnext*E + eid;
                pthread_mutex_lock(&g_pilot_mx); int already_queued = m->is_queued[gidx];
                if (!already_queued) m->is_queued[gidx] = 1;
                pthread_mutex_unlock(&g_pilot_mx);
                if (!already_queued) {
                    unsigned w2 = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
                    unsigned r2 = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                    if (w2 - r2 < 4096) { pilot_q[w2 & 4095].l = lnext; pilot_q[w2 & 4095].e = eid; __atomic_store_n(&pilot_w, w2+1, __ATOMIC_RELEASE); }
                    else { pthread_mutex_lock(&g_pilot_mx); m->is_queued[gidx] = 0; pthread_mutex_unlock(&g_pilot_mx); }
                }
            }
        }
    }
    free(logits);
}

/* When DUMP=<path> is set, generate() copies the last-token logits here so main()
 * can write them to <path> (raw float32, length = vocab). Lets a torch-free
 * cosine comparison against tools/_ref_dn.py's numpy logits validate the port. */
static float *g_last_logit = NULL;

/* Zero the DeltaNet recurrent state so a new request doesn't inherit the
 * previous conversation's hidden state. Must be called at the start of every
 * generation (the CLI runs once, so this is also correct there). */
static void q36_pin_state_free(void *v){
    Q36PinState *st = (Q36PinState *)v;
    if (!st) return;
    for (int i = 0; i < st->n_layers; i++){
        if (st->rec)  free(st->rec[i]);
        if (st->conv) free(st->conv[i]);
    }
    free(st->rec); free(st->conv); free(st->mtp_pend); free(st);
}

static void pin_drop(void){
    coli_pin_pool_clear(&g_pins, q36_pin_state_free);
    g_pin_logit = NULL; g_pin_use_logit = 0;
}

static Q36PinState *q36_pin_state_save(Model *m, Q36PinState *reuse){
    Cfg *c = &m->c;
#ifdef COLI_VULKAN
    q36c_sync_host(m);   /* the dense chain keeps the newest state on the device */
#endif
#ifdef COLI_CUDA
    q36cc_sync_host(m);
#endif
    size_t nr = q36_rec_cells(c);
    size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    Q36PinState *st = reuse;
    if (st && st->n_layers != c->n_layers) { q36_pin_state_free(st); st = NULL; }
    if (!st){
        st = (Q36PinState *)calloc(1, sizeof(*st));
        if (!st) return NULL;
        st->n_layers = c->n_layers;
        st->rec  = (float**)calloc((size_t)c->n_layers, sizeof(float*));
        st->conv = (float**)calloc((size_t)c->n_layers, sizeof(float*));
        if (!st->rec || !st->conv) { q36_pin_state_free(st); return NULL; }
        for (int i = 0; i < c->n_layers; i++){
            if (c->is_attn[i]) continue;
            st->rec[i]  = (float*)malloc(nr * sizeof(float));
            st->conv[i] = (float*)malloc(nc * sizeof(float));
            if (!st->rec[i] || !st->conv[i]) { q36_pin_state_free(st); return NULL; }
        }
    }
    dn_gpu_pull_all(m);   /* the card may be ahead of the host copy */
    for (int i = 0; i < c->n_layers; i++){
        if (c->is_attn[i]) continue;
        if (m->DN_rec[i]  && st->rec[i])  memcpy(st->rec[i],  m->DN_rec[i],  nr * sizeof(float));
        if (m->DN_conv[i] && st->conv[i]) memcpy(st->conv[i], m->DN_conv[i], nc * sizeof(float));
    }
    st->mtp_valid = g_q36_mtp.on && q36_mtp_ready(m->kv_len);
    if (st->mtp_valid) {
        q36_mtp_pend_at(m, m->kv_len);
        if (!st->mtp_pend) st->mtp_pend = falloc(c->hidden);
        memcpy(st->mtp_pend, g_q36_mtp.pend, (size_t)c->hidden * sizeof(float));
        st->mtp_len = g_q36_mtp.len;
    }
    return st;
}

static void pin_save(Model *m, const int *ids, int n, const float *logit){
    Cfg *c = &m->c;
    coli_pin_pool_init(&g_pins, c->vocab);
    ColiPin *k = coli_pin_store(&g_pins, ids, n, logit);
    if (!k) return;                       /* ottimizzazione, mai un errore */
    Q36PinState *st = q36_pin_state_save(m, (Q36PinState *)k->state);
    if (!st) { k->len = 0; return; }      /* senza stato lo scatto sarebbe una bugia */
    k->state = st;
    fprintf(stderr, "[PIN] scatto a %d token\n", n); fflush(stderr);
}

/* A saved state back into the Model: the DeltaNet layers' recurrences and conv windows,
 * the MTP head's pending row. The chains and the card's DeltaNet copy read it from the
 * host before their next step. */
static void q36_pin_state_put(Model *m, const Q36PinState *st){
    Cfg *c = &m->c;
    size_t nr = q36_rec_cells(c);
    size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int i = 0; i < c->n_layers; i++){
        if (c->is_attn[i]) continue;
        if (m->DN_rec[i]  && st->rec[i])  memcpy(m->DN_rec[i],  st->rec[i],  nr * sizeof(float));
        if (m->DN_conv[i] && st->conv[i]) memcpy(m->DN_conv[i], st->conv[i], nc * sizeof(float));
    }
#ifdef COLI_VULKAN
    q36c_host_wrote(m, 0);   /* the device's copy goes up again before the next chain step */
#endif
#ifdef COLI_CUDA
    q36cc_host_wrote(m, 0);
#endif
    dn_gpu_invalidate(m);   /* restored on the host: the card's copy is from another prompt */
    if (g_q36_mtp.on) {
        g_q36_mtp.has_pend = st->mtp_valid;
        if (st->mtp_valid) {
            memcpy(g_q36_mtp.pend, st->mtp_pend, (size_t)c->hidden * sizeof(float));
            g_q36_mtp.len = st->mtp_len;
        }
        g_q36_mtp.last_n = 0; g_q36_mtp.done_pos = -1;
    }
}

/* Se la fotografia e un prefisso del nuovo prompt, la si rimette e si riparte
 * da li. Restituisce quanti token sono gia fatti, 0 se non si applica. */
static int pin_restore(Model *m, const int *ids, int n){
    Cfg *c = &m->c;
    g_pin_logit = NULL;
    /* Il piu profondo degli scatti che sia un prefisso stretto di questo
     * prompt. Gli strati di attenzione non stanno nella fotografia: le loro
     * righe K/V restano dove sono, e se i banchi sono stati ributtati quelle
     * righe non descrivono piu niente -- solo il registro del prefisso lo sa
     * (kv_prefix_holds). Uno scatto orfano si butta e si riprova col
     * precedente, invece di rinunciare e rifare tutto da zero. */
    int s = coli_pin_best(&g_pins, ids, n);
    while (s >= 0) {
        ColiPin *k = &g_pins.slot[s];
        Q36PinState *st = (Q36PinState *)k->state;
        if (st && kv_prefix_holds(&m->kvp, k->ids, k->len) &&
            q36_ring_holds(m->ring_pos, m->kv_ring, k->len - c->window + 1, k->len)) {   /* and the window's rows in the rings */
            q36_pin_state_put(m, st);
            m->kv_len = k->len;
            kv_prefix_clear(&m->kvp);
            kv_prefix_record(&m->kvp, k->ids, 0, k->len);
            g_pin_logit = k->logit;
            coli_pin_touch(&g_pins, s);
            return k->len;
        }
        k->len = 0;
        s = coli_pin_best(&g_pins, ids, n);
    }
    return 0;
}

static void reset_recurrent(Model *m){
    Cfg *c = &m->c;
    /* Paired with the record on purpose: whoever zeroes the state must also
     * forget what it was built from, or the two disagree in favour of the one
     * nobody can check. */
    kv_prefix_clear(&m->kvp);
    if (m->ring_pos) for (int r = 0; r < m->kv_ring; r++) m->ring_pos[r] = -1;
    for (int i = 0; i < c->n_layers; i++){
        if (c->is_attn[i]) continue;
        if (m->DN_rec[i])  memset(m->DN_rec[i],  0, q36_rec_cells(c) * sizeof(float));
        if (m->DN_conv[i]) memset(m->DN_conv[i], 0, (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float));
    }
#ifdef COLI_VULKAN
    q36c_host_wrote(m, 1);   /* zeros: the dense chain fills its copy with zeros */
#endif
#ifdef COLI_CUDA
    q36cc_host_wrote(m, 1);
#endif
    dn_gpu_invalidate(m);   /* zero on the host is the truth now; the card re-loads it before its next step */
}

static void q36_prefill_abort(Model *m) {
    reset_recurrent(m);
    m->kv_len = 0;
    pin_drop();   /* the prefix record no longer certifies the pins' KV rows */
    m->resident_collecting = 0;
    m->first_step = 1;
    if (m->seen) memset(m->seen, 0, (size_t)m->c.n_layers * m->c.n_experts);
}

/* A client's short request between two turns of a conversation (Hermes asks for its title
 * after the first) leaves the conversation after a few tokens and would take the only state
 * there is: the conversation's next turn then reads every token again (Qwen3.6-35B on the
 * CPU: 4,325 tokens, 32.1 s, where the turn after it read 25 in 6.6 s). The conversation is
 * parked instead: its tokens, its DeltaNet state (a pin's copy, the MTP head's pending row)
 * and the K/V rows the request may write over (a full layer's first rows, a sliding layer's
 * ring rows, the MTP head's on the host and on the device); the request runs from the start;
 * when its turn ends the conversation is back as it was, and its next turn reads only what
 * is new. One conversation at a time (serve_one), a held one of at least Q36_PARK_MIN tokens
 * (COLI_PARK_MIN sets another), a request shorter than it with what it may write;
 * COLI_PARK=0 never parks. qwen38.c parks the same way. */
#define Q36_PARK_MIN 1024
#define Q36_PARK_GEN 4096                     /* the request's tokens whose rows are kept apart: past them it is not a short one */
#define Q36_PARK_SPEC Q36_SPEC_ROWS          /* the rows a verify writes past the tokens that stand, and one more */
static struct { int on, len, kv_len, rows, kv_cap, kv_ring, mtp_rows, mtp_stride; int *fed, *ring_pos;
                Q36PinState *st; void **K, **V, *mk, *mv; } g_q36_park;

static void q36_park_free(Model *m) {
    for (int i = 0; i < m->c.n_layers; i++) {
        if (g_q36_park.K) free(g_q36_park.K[i]);
        if (g_q36_park.V) free(g_q36_park.V[i]);
    }
    free(g_q36_park.K); free(g_q36_park.V); free(g_q36_park.mk); free(g_q36_park.mv);
    free(g_q36_park.fed); free(g_q36_park.ring_pos);
    q36_pin_state_free(g_q36_park.st);
#ifdef COLI_VULKAN
    q36_mg_park(m, 0, -1);
#endif
#ifdef COLI_CUDA
    q36_mc_park(m, 0, -1);
#endif
    memset(&g_q36_park, 0, sizeof g_q36_park);
}
/* rows [0, r) of a K or V cache of `rows` rows a head, head by head, between it and a copy */
static void q36_park_copy(const Cfg *c, void *kv, int rows, void *copy, int r, int out) {
    const size_t es = q36_kv_es(), D = (size_t)c->k_head_dim, b = (size_t)r * D * es;
    for (int h = 0; h < c->kv_heads; h++) {
        char *a = (char *)kv + (size_t)h * rows * D * es, *p = (char *)copy + (size_t)h * b;
        if (out) memcpy(p, a, b); else memcpy(a, p, b);
    }
}
static int q36_park_rows(const Model *m, int i, int n) { int R = q36_kv_rows(m, i); return n < R ? n : R; }
static void q36_park(Model *m, int np, int max_tok) {
    const char *e = getenv("COLI_PARK"), *mn = getenv("COLI_PARK_MIN");
    const int H = m->kvp.len, gen = max_tok < Q36_PARK_GEN ? max_tok : Q36_PARK_GEN,
              least = mn && atoi(mn) > 0 ? atoi(mn) : Q36_PARK_MIN, n = np + gen + Q36_PARK_SPEC;
    if ((e && *e == '0') || g_q36_park.on || g_q36_mux_slots != 1 || !m->kvp.fed || m->kvp.tainted ||
        H < least || m->kv_len != H || m->vis_rows || n >= H || !m->K || !m->V) return;
    const Cfg *c = &m->c; const size_t es = q36_kv_es(), D = (size_t)c->k_head_dim;
    int ok = (g_q36_park.K = calloc((size_t)c->n_layers, sizeof(void *))) != NULL &&
             (g_q36_park.V = calloc((size_t)c->n_layers, sizeof(void *))) != NULL &&
             (g_q36_park.fed = malloc((size_t)H * sizeof(int))) != NULL;
    for (int i = 0; ok && i < c->n_layers; i++) {
        if (!c->is_attn[i] || !m->K[i] || !m->V[i]) continue;
        int r = q36_park_rows(m, i, n);
        size_t b = (size_t)c->kv_heads * r * D * es;
        ok = (g_q36_park.K[i] = malloc(b)) != NULL && (g_q36_park.V[i] = malloc(b)) != NULL;
        if (ok) {
            q36_park_copy(c, m->K[i], q36_kv_rows(m, i), g_q36_park.K[i], r, 1);
            q36_park_copy(c, m->V[i], q36_kv_rows(m, i), g_q36_park.V[i], r, 1);
        }
    }
    if (ok && m->kv_ring && m->ring_pos) {
        ok = (g_q36_park.ring_pos = malloc((size_t)m->kv_ring * sizeof(int))) != NULL;
        if (ok) memcpy(g_q36_park.ring_pos, m->ring_pos, (size_t)m->kv_ring * sizeof(int));
    }
    const Q36Mtp *p = &g_q36_mtp;
    if (ok && p->on && p->Kc && p->Vc) {   /* the CPU head's rows (with the device's head: rows it never wrote) */
        int r = n < p->stride ? n : p->stride;
        size_t b = (size_t)c->kv_heads * r * D * es;
        ok = (g_q36_park.mk = malloc(b)) != NULL && (g_q36_park.mv = malloc(b)) != NULL;
        if (ok) {
            q36_park_copy(c, p->Kc, p->stride, g_q36_park.mk, r, 1);
            q36_park_copy(c, p->Vc, p->stride, g_q36_park.mv, r, 1);
            g_q36_park.mtp_rows = r; g_q36_park.mtp_stride = p->stride;
        }
    }
#ifdef COLI_VULKAN
    ok = ok && q36_mg_park(m, n, 1);
#endif
#ifdef COLI_CUDA
    ok = ok && q36_mc_park(m, n, 1);
#endif
    /* the DeltaNet state from the device too, before anything of the request runs */
    ok = ok && (g_q36_park.st = q36_pin_state_save(m, NULL)) != NULL;
    if (!ok) { q36_park_free(m); return; }
    memcpy(g_q36_park.fed, m->kvp.fed, (size_t)H * sizeof(int));
    g_q36_park.len = H; g_q36_park.kv_len = m->kv_len; g_q36_park.rows = n;
    g_q36_park.kv_cap = m->kv_cap; g_q36_park.kv_ring = m->kv_ring; g_q36_park.on = 1;
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] the %d-token conversation parked for a %d-token request (%d rows kept apart)\n", H, np, n);
}
/* the end of the request's turn: the conversation back, its tokens, state and rows; the
 * chains read its rows and its DeltaNet state from the host again */
static void q36_unpark(Model *m) {
    if (!g_q36_park.on) return;
    const Cfg *c = &m->c;
    Q36Mtp *p = &g_q36_mtp;
    if (m->kv_len + Q36_PARK_SPEC > g_q36_park.rows || m->kv_cap != g_q36_park.kv_cap ||
        m->kv_ring != g_q36_park.kv_ring || (g_q36_park.mk && p->stride != g_q36_park.mtp_stride)) {
        if (getenv("COLI_PREFIX_LOG"))
            fprintf(stderr, "[PREFIX] the request wrote past the rows kept apart: the conversation will be read again\n");
        q36_park_free(m); return;
    }
    for (int i = 0; i < c->n_layers; i++) {
        if (!g_q36_park.K[i] || !m->K[i] || !m->V[i]) continue;
        int r = q36_park_rows(m, i, g_q36_park.rows);
        q36_park_copy(c, m->K[i], q36_kv_rows(m, i), g_q36_park.K[i], r, 0);
        q36_park_copy(c, m->V[i], q36_kv_rows(m, i), g_q36_park.V[i], r, 0);
    }
    if (g_q36_park.ring_pos && m->ring_pos) memcpy(m->ring_pos, g_q36_park.ring_pos, (size_t)m->kv_ring * sizeof(int));
    if (g_q36_park.mk && p->Kc && p->Vc) {
        q36_park_copy(c, p->Kc, p->stride, g_q36_park.mk, g_q36_park.mtp_rows, 0);
        q36_park_copy(c, p->Vc, p->stride, g_q36_park.mv, g_q36_park.mtp_rows, 0);
    }
    int head = 1;
#ifdef COLI_VULKAN
    head = q36_mg_park(m, 0, 0) && head;
#endif
#ifdef COLI_CUDA
    head = q36_mc_park(m, 0, 0) && head;
#endif
    q36_pin_state_put(m, g_q36_park.st);
    if (!head && p->on) { p->has_pend = 0; p->len = -1; }   /* the head's device rows are the request's: it rests until a prompt from 0 */
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp, g_q36_park.fed, 0, g_q36_park.len);
    m->kv_len = g_q36_park.kv_len;
#ifdef COLI_VULKAN
    q36c_rollback(m, -1, 0);   /* every mirror's watermark to 0: the rows go up again from the host */
#endif
#ifdef COLI_CUDA
    q36cc_rollback(m, -1, 0);
#endif
    if (getenv("COLI_PREFIX_LOG")) fprintf(stderr, "[PREFIX] the %d-token conversation is back\n", g_q36_park.len);
    q36_park_free(m);
}

/* ---- the disk prompt cache (COLI_PROMPT_CACHE) -------------------------
 * What park/unpark and the pin pool do for ONE parked conversation in RAM,
 * this does on disk for every conversation that ever finished a prefill: a
 * photograph of the state at the prompt's end (the KV rows of every touched
 * position, the DeltaNet recurrence and conv windows, the MTP pending row)
 * keyed by the token prefix that produced it.
 *
 * Why keying by ids is the whole safety story: like kv_prefix.h, the snapshot
 * claims "the state under this prefix of ids". Verifying that claim is a
 * memcmp of the stored ids against the NEW request's own ids, after reading
 * back a header that names every dimension the bytes depend on. The photo is
 * taken right after a prefill and before any decoding, so it is exactly the
 * state "after consuming these ids through the prefill"; a fresh run computes
 * the same state at the same position, so the tail prefill of a longer prompt
 * continues from what a full prefill would have built. On every other case --
 * different ids, a foreign geometry, a truncated or corrupted file -- the
 * snapshot is skipped whole, never partially applied: the RAM paths
 * (kv_prefix_reuse, park/unpark, pins) stay in charge. A partially applied
 * one is still safe: the only buffers touched (KV rows, the DeltaNet layers'
 * state) are exactly what a cold turn rewrites, and the caller's `!reuse`
 * branch does rewrite them.
 *
 * The file: magic "Q36PC01", 12 int32, the model key, the payload hash --
 * then ids, per attention layer K and V (positions [0..len), t-major
 * [t][head][dim]; the live arrays keep their h-major stride and q36_kv_at is
 * the translator, so a restore assumes nothing about a future kv_cap), one
 * rec + one conv row per DeltaNet layer, the vocab logits row (kept so the
 * format matches the pin photo; the tail prefill produces fresh ones), and
 * the MTP pending row when its header says it was valid.
 *
 * What it pays for. 2026-11-09, the 35B-A3B on this host: an agent's first
 * prompt on a 1.8k-token transcript prefills for ~66 s -- routed experts
 * stream off disk and attention is quadratic in the transcript. A restore
 * replaces that with one file read and a prefill of just the tail. RAM holds
 * two conversations (serve_one parks one beside the active one), so an agent
 * bouncing between three-plus talks re-prefilled from zero at every switch,
 * and a process restart threw both away; the disk holds every finished
 * conversation's boundary instead.
 *
 * Scope, v1: single-slot serve, generation requests (a logprobs request still
 * pays a full prefill, the rule reuse itself follows), no vision payloads
 * (vis_map is set) and no sliding-window models (a ring's rows are per-turn
 * scratch in a stride a snapshot cannot assume). C20 (2026-11-15) lifted the
 * single-slot gate: under KV_SLOTS>1 the disk cache now runs too, on the CPU
 * chain (q36_pcache_ok) — restore/store touch only the bound slot's own
 * Q36Seq state, and the device chains stay single-slot until their audit.
 * Eviction keeps MAX files and
 * evicts the least-recently-used snapshot by modification time (restore touches
 * the file): recently reused deep conversations survive instead of always being
 * displaced by the next longer prompt. File timestamps have platform resolution,
 * so ties are possible. */

#include <dirent.h>
#include <sys/stat.h>

static char g_pc_dir[4096];   /* SNAP/.promptcache or COLI_PROMPT_CACHE_DIR; set in main */
static int  g_pc_state = -1;  /* tri-state: -1 until first consulted */

static int q36_pcache_on(void) {
    if (g_pc_state >= 0) return g_pc_state;
    const char *e = getenv("COLI_PROMPT_CACHE");
    const char *srv = getenv("SERVE");
    /* default: on while serving, off for a one-shot CLI run unless forced */
    g_pc_state = (e && *e == '0') ? 0 : ((e && *e) || (srv && *srv == '1') ? 1 : 0);
    return g_pc_state;
}
static int q36_pcache_min(void) {   /* store only prompts of at least this many tokens */
    const char *e = getenv("COLI_PROMPT_CACHE_MIN");
    int v = e && *e ? atoi(e) : 256;
    return v < 64 ? 64 : v;
}
static int q36_pcache_dbg(void) {   /* COLI_PCACHE_LOG=1: the probe's decisions */
    static int d = -1;
    if (d < 0) { const char *e = getenv("COLI_PCACHE_LOG"); d = e && *e; }
    return d;
}
static int q36_pcache_max_files(void) {   /* files kept in the directory; 0 = never prune */
    const char *e = getenv("COLI_PROMPT_CACHE_MAX");
    int v = e && *e ? atoi(e) : 8;
    return v < 0 ? 0 : v > 64 ? 64 : v;
}
static double q36_pcache_max_gb(void) {   /* total snapshot bytes kept; 0 = no byte budget */
    const char *e = getenv("COLI_PROMPT_CACHE_GB");
    double v = e && *e ? atof(e) : 8.0;
    return v < 0 ? 0 : v > 1024 ? 1024 : v;
}

static uint64_t q36_fnv64a(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= (uint64_t)b[i]; h *= 0x100000001b3ull; }
    return h;
}

/* The snapshot's identity, so a file from another geometry can never apply:
 * the family tag plus every shape the payload's byte layout depends on. */
static uint64_t q36_pcache_key(const Model *m) {
    static const char tag[] = "qwen36-pcache-v1";
    const Cfg *c = &m->c;
    uint64_t h = q36_fnv64a(0xcbf29ce484222325ull, tag, sizeof tag);
    int32_t g[10] = { c->n_layers, c->n_experts, c->hidden, c->k_head_dim, c->kv_heads,
                      c->vocab, c->topk, c->dn_conv_dim, c->dn_convk,
                      (int32_t)q36_rec_cells(c) };
    return q36_fnv64a(h, g, sizeof g);
}

static void q36_pcache_path(const int *ids, int np, char *out, size_t cap) {
    uint64_t h1 = q36_fnv64a(0xcbf29ce484222325ull, ids, (size_t)np * sizeof(int));
    uint64_t h2 = q36_fnv64a(0xfeedbeefcafe600dull, ids, (size_t)np * sizeof(int));
    snprintf(out, cap, "%s/pfx_%016llx%016llx.bin", g_pc_dir,
             (unsigned long long)h1, (unsigned long long)h2);
}

static void q36_pcache_mkdir(void) {
#if defined(_WIN32) || defined(__MINGW32__)
    _mkdir(g_pc_dir);
#else
    mkdir(g_pc_dir, 0755);   /* EEXIST is fine; any other failure keeps save() from writing */
#endif
}

/* Retention: oldest modification time first, under both a file-count cap and a
 * total-bytes budget (`COLI_PROMPT_CACHE_MAX`, `COLI_PROMPT_CACHE_GB`). A count
 * cap alone is blind to snapshot size: snapshots scale with prompt length, so a
 * few long-session states can fill the count cap and silently evict a small
 * prompt's snapshot that repeated requests still need. `keep_path` survives;
 * restored snapshots update their modification time to count as use. */
static void q36_pcache_prune(const char *keep_path) {
    int maxf = q36_pcache_max_files();
    double maxb = q36_pcache_max_gb() * 1073741824.0;
    if (maxf <= 0 && maxb <= 0) return;
    DIR *d = opendir(g_pc_dir);
    if (!d) return;
    struct dirent *de;
    char name[64][512]; double born[64]; double bytes[64]; int n = 0;
    while ((de = readdir(d)) != NULL && n < 64) {
        if (strncmp(de->d_name, "pfx_", 4) != 0 || !strstr(de->d_name, ".bin")) continue;
        char full[4352]; snprintf(full, sizeof full, "%s/%s", g_pc_dir, de->d_name);
        if (!strcmp(full, keep_path)) continue;   /* the one just written stays */
        struct stat sb;
        FILE *g = fopen(full, "rb"); int llen = -1;
        if (g) {
            char magic[8]; int32_t hdr[12];
            if (fread(magic, 1, 8, g) == 8 && !memcmp(magic, "Q36PC01", 8) &&
                fread(hdr, sizeof hdr, 1, g) == 1) llen = hdr[0];
            fclose(g);
        }
        if (llen < 0) { remove(full); continue; }   /* not a snapshot this engine wrote: gone */
        if (stat(full, &sb) != 0) { remove(full); continue; }
        snprintf(name[n], sizeof name[0], "%s", full); born[n] = sb.st_mtime; bytes[n] = (double)sb.st_size; n++;
    }
    closedir(d);
    double keep_bytes = 0;
    struct stat ksb;
    if (stat(keep_path, &ksb) == 0) keep_bytes = (double)ksb.st_size;
    int count = n + 1;                          /* the candidates + the file just written */
    double total = keep_bytes;
    for (int j = 0; j < n; j++) total += bytes[j];
    for (;;) {
        int over = (maxf > 0 && count > maxf) || (maxb > 0 && total > maxb);
        if (!over) break;
        int wi = -1;
        for (int j = 0; j < n; j++)
            if (born[j] >= 0 && (wi < 0 || born[j] < born[wi])) wi = j;
        if (wi < 0) break;                      /* fewer stored than the caps want gone */
        total -= bytes[wi]; count--;
        remove(name[wi]);
        if (q36_pcache_dbg())
            fprintf(stderr, "[PCACHE] pruned %s (%.1f MB)%s\n",
                    name[wi], bytes[wi] / 1048576.0,
                    maxf > 0 && count > maxf ? " count cap" : " byte budget");
        born[wi] = -1;
    }
}

/* Store: photograph the state right after a prefill, write tmp, rename. The
 * KV blobs hold positions [0..np) laid out t-major -- the live arrays keep
 * their h-major stride, q36_kv_at() is the translator -- so a restore needs
 * no guess about the reading process's future kv_cap. One blob at a time
 * through the staging buffer: a per-row fwrite would be tens of thousands of
 * locked calls for what is here one sequential write. Failure modes match the
 * pin pool's: the fast path stays off and the request is never the worse. */
static void q36_pcache_store(Model *m, const int *ids, int np, const float *logit) {
    const Cfg *c = &m->c;
    if (c->window > 0 || m->vis_map) return;   /* no ring layout, no token-opaque payload */
    uint64_t mk = q36_pcache_key(m);
    char path[4352], tmp[4352 + 8];
    q36_pcache_path(ids, np, path, sizeof path);
    struct stat sb;
    if (stat(path, &sb) == 0 && sb.st_size > 0) return;   /* same prefix, already saved */
    /* q36_pin_state_save also pulls the device's newest bytes into the host
     * copies the K/V rows below read (and the DeltaNet state it photographs). */
    Q36PinState *st = q36_pin_state_save(m, NULL);
    if (!st) return;
    q36_pcache_mkdir();
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { q36_pin_state_free(st); return; }
    const int es = (int)q36_kv_es();
    const size_t kv_b = (size_t)c->k_head_dim * es;      /* one head at one position */
    const size_t rec_f = q36_rec_cells(c);
    const size_t conv_f = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int n_attn = 0, n_linear = 0;
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_attn[i]) n_attn++; else n_linear++;
    int32_t hdr[12] = { np, c->n_layers, n_attn, es, c->hidden, c->vocab,
                        (int32_t)rec_f, (int32_t)conv_f, st->mtp_valid, st->mtp_len,
                        c->topk, n_linear };
    uint64_t hsh = q36_fnv64a(0xcbf29ce484222325ull, hdr, sizeof hdr);
    hsh = q36_fnv64a(hsh, &mk, 8);
    int ok = fwrite("Q36PC01", 1, 8, f) == 8 &&
             fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr &&
             fwrite(&mk, 8, 1, f) == 1;
    uint64_t zero = 0;
    ok = ok && fwrite(&zero, 8, 1, f) == 1;   /* the hash slot, filled after the payload */
    ok = ok && fwrite(ids, sizeof(int), (size_t)np, f) == (size_t)np;
    if (ok) hsh = q36_fnv64a(hsh, ids, (size_t)np * sizeof(int));
    char *blob = ok ? (char *)malloc((size_t)np * c->kv_heads * kv_b) : NULL;
    if (ok && !blob) ok = 0;
    for (int i = 0; ok && i < c->n_layers; i++) {   /* K then V of every attention layer */
        if (!c->is_attn[i]) continue;
        if (!m->K[i] || !m->V[i]) { ok = 0; break; }   /* half a layer is no layer */
        for (int kv = 0; ok && kv < 2; kv++) {
            const char *base = (const char *)(kv ? m->V[i] : m->K[i]);
            for (int t = 0; t < np; t++)
                for (int h = 0; h < c->kv_heads; h++)
                    memcpy(blob + ((size_t)t * c->kv_heads + h) * kv_b,
                           q36_kv_ptr((void *)base, q36_kv_at(m, i, h, t)), kv_b);
            size_t bytes = (size_t)np * kv_b * c->kv_heads;
            ok = fwrite(blob, 1, bytes, f) == bytes;
            if (ok) hsh = q36_fnv64a(hsh, blob, bytes);
        }
    }
    for (int i = 0; ok && i < c->n_layers; i++) {   /* the DeltaNet state, layer by layer */
        if (c->is_attn[i]) continue;
        ok = fwrite(st->rec[i], sizeof(float), rec_f, f) == rec_f &&
             fwrite(st->conv[i], sizeof(float), conv_f, f) == conv_f;
        if (ok) { hsh = q36_fnv64a(hsh, st->rec[i], rec_f * sizeof(float));
                  hsh = q36_fnv64a(hsh, st->conv[i], conv_f * sizeof(float)); }
    }
    ok = ok && fwrite(logit, sizeof(float), (size_t)c->vocab, f) == (size_t)c->vocab;
    if (ok) hsh = q36_fnv64a(hsh, logit, (size_t)c->vocab * sizeof(float));
    if (ok && st->mtp_valid)
        ok = fwrite(st->mtp_pend, sizeof(float), (size_t)c->hidden, f) == (size_t)c->hidden;
    if (ok) hsh = q36_fnv64a(hsh, st->mtp_pend, st->mtp_valid ? (size_t)c->hidden : 0);
    free(blob);
    if (ok) {   /* the payload's own hash rides the header's last slot (offset 64) */
        ok = fseek(f, 64, SEEK_SET) == 0 && fwrite(&hsh, 8, 1, f) == 1;
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok) { remove(tmp); q36_pin_state_free(st); return; }
    if (rename(tmp, path) != 0) { remove(tmp); q36_pin_state_free(st); return; }
    fprintf(stderr, "[PCACHE] saved %d tokens\n", np);
    fflush(stderr);
    q36_pin_state_free(st);
    q36_pcache_prune(path);
}

/* Restore the DEEPEST stored prefix of `ids` and return its length, 0 when
 * nothing applies. Two passes, because the deepest candidate is unknown until
 * all are probed: probe headers + ids across the directory, then replay the
 * winner's bytes. Replay verifies the payload hash BEFORE deciding the state
 * is the ids'; by then the only buffers touched (KV rows, the DeltaNet state)
 * are exactly what a cold turn rewrites, and that is what the caller's `!reuse`
 * branch does.
 *
 * A FULL-length match (len == np) is accepted too, and only then `logit_out`
 * (when non-NULL) receives the snapshot's logits row: the predictor of the
 * first token AFTER the prompt. A tail prefill would produce fresh logits, so
 * for a strict prefix it is read and dropped; for an exact repeat there is no
 * tail, and that row is what lets the request resume with zero prefill. The
 * caller owns the buffer (free() it after sampling). */
static int q36_pcache_restore(Model *m, const int *ids, int np, float **logit_out) {
    const Cfg *c = &m->c;
    if (c->window > 0 || m->vis_map) return 0;
    uint64_t mk = q36_pcache_key(m);
    DIR *d = opendir(g_pc_dir);
    if (!d) return 0;
    int best_len = 0; char best_path[4352]; best_path[0] = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "pfx_", 4) != 0 || !strstr(de->d_name, ".bin")) continue;
        char full[4352]; snprintf(full, sizeof full, "%s/%s", g_pc_dir, de->d_name);
        FILE *g = fopen(full, "rb");
        if (!g) continue;
        char magic[8]; int32_t hdr[12]; uint64_t mk2, hslot;
        if (fread(magic, 1, 8, g) != 8 || memcmp(magic, "Q36PC01", 8) != 0 ||
            fread(hdr, sizeof hdr, 1, g) != 1 || fread(&mk2, 8, 1, g) != 1 ||
            fread(&hslot, 8, 1, g) != 1 || mk2 != mk) { fclose(g); continue; }
        int len = hdr[0];
        /* the ids decide everything else, so the cheap checks come first.
         * len == np is allowed: the full-length match is the exact-repeat
         * fast path (zero prefill, the snapshot's logits row resumes it). */
        if (len < 64 || len > np || len > m->max_t || len > qwen36_max_ctx() ||
            hdr[1] != c->n_layers ||
            hdr[3] != (int)q36_kv_es() || hdr[4] != c->hidden || hdr[5] != c->vocab ||
            (int)q36_rec_cells(c) != hdr[6] ||
            (int)((size_t)c->dn_conv_dim * (c->dn_convk - 1)) != hdr[7] ||
            hdr[10] != c->topk) {
            if (q36_pcache_dbg())
                fprintf(stderr, "[PCACHE] gate: len=%d np=%d max_t=%d hdr={%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d} "
                        "cfg={L%d es%d h%d V%d rec%d conv%d top%d\n", len, np, m->max_t,
                        hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
                        hdr[8], hdr[9], hdr[10], hdr[11],
                        c->n_layers, (int)q36_kv_es(), c->hidden, c->vocab,
                        (int)q36_rec_cells(c), (int)((size_t)c->dn_conv_dim * (c->dn_convk - 1)), c->topk);
            fclose(g); continue;
        }
        int *sid = (int *)malloc((size_t)len * sizeof(int));
        if (!sid) { fclose(g); continue; }
        if (fread(sid, sizeof(int), (size_t)len, g) != (size_t)len ||
            memcmp(sid, ids, (size_t)len * sizeof(int)) != 0) {
            if (q36_pcache_dbg()) {
                for (int t = 0; t < len; t++)
                    if (sid[t] != ids[t]) { fprintf(stderr, "[PCACHE] ids diverge at %d: file %d run %d\n", t, sid[t], ids[t]); break; }
            }
            free(sid); fclose(g); continue;
        }
        free(sid);
        if (len > best_len) {   /* strictly deeper only: the first one seen keeps the crown */
            best_len = len;
            snprintf(best_path, sizeof best_path, "%s", full);
        }
        fclose(g);
    }
    closedir(d);
    if (best_len < 64) return 0;

    FILE *g = fopen(best_path, "rb");
    if (!g) { if (q36_pcache_dbg()) fprintf(stderr, "[PCACHE] reopen failed: %s\n", best_path); return 0; }
    char magic[8]; int32_t hdr[12]; uint64_t fkey, hsh_file;
    if (fread(magic, 1, 8, g) != 8 || memcmp(magic, "Q36PC01", 8) != 0 ||
        fread(hdr, sizeof hdr, 1, g) != 1 || fread(&fkey, 8, 1, g) != 1 ||
        fread(&hsh_file, 8, 1, g) != 1) { if (q36_pcache_dbg()) fprintf(stderr, "[PCACHE] header reread failed\n"); fclose(g); return 0; }
    const int len = hdr[0];
    const size_t es = q36_kv_es();
    const size_t rb = (size_t)c->k_head_dim * es;             /* one head at one position */
    const size_t blob_b = (size_t)len * c->kv_heads * rb;     /* one layer's K or V */
    const size_t rec_f = (size_t)hdr[6], conv_f = (size_t)hdr[7];
    uint64_t hsh = q36_fnv64a(0xcbf29ce484222325ull, hdr, sizeof hdr);
    hsh = q36_fnv64a(hsh, &fkey, 8);
    int *ids_r = (int *)malloc((size_t)len * sizeof(int));
    char *blob = (char *)malloc(blob_b);
    if (!ids_r || !blob) { free(ids_r); free(blob); fclose(g); return 0; }
    int ok = fread(ids_r, sizeof(int), (size_t)len, g) == (size_t)len &&
             memcmp(ids_r, ids, (size_t)len * sizeof(int)) == 0;
    if (ok) hsh = q36_fnv64a(hsh, ids_r, (size_t)len * sizeof(int));
    if (!ok && q36_pcache_dbg()) fprintf(stderr, "[PCACHE] apply: ids reread/mismatch\n");
    free(ids_r);
    if (ok) for (int i = 0; ok && i < c->n_layers; i++) {   /* K/V back into the h-major stride */
        if (!c->is_attn[i]) continue;
        if (!m->K[i] || !m->V[i]) { ok = 0; break; }
        for (int kv = 0; ok && kv < 2; kv++) {
            if (fread(blob, 1, blob_b, g) != blob_b) { ok = 0; break; }
            hsh = q36_fnv64a(hsh, blob, blob_b);
            char *arr = (char *)(kv ? m->V[i] : m->K[i]);
            for (int t = 0; t < len; t++)
                for (int h = 0; h < c->kv_heads; h++)
                    memcpy(q36_kv_ptr(arr, q36_kv_at(m, i, h, t)),
                           blob + ((size_t)t * c->kv_heads + h) * rb, rb);
        }
    }
    /* the DeltaNet layers, straight into the Model's rows: a hash failure
     * would dirty K/V rows and the recurrence -- the caller's `!reuse` branch
     * (reset_recurrent, kv_len 0, a full prefill) rewrites both */
    for (int i = 0; ok && i < c->n_layers; i++) {
        if (c->is_attn[i]) continue;
        if (!m->DN_rec[i] || !m->DN_conv[i]) { ok = 0; break; }
        if (fread(m->DN_rec[i], sizeof(float), rec_f, g) != rec_f ||
            fread(m->DN_conv[i], sizeof(float), conv_f, g) != conv_f) { ok = 0; break; }
        hsh = q36_fnv64a(hsh, m->DN_rec[i], rec_f * sizeof(float));
        hsh = q36_fnv64a(hsh, m->DN_conv[i], conv_f * sizeof(float));
    }
    /* the logits row: read and hash. A strict prefix's tail prefill produces
     * fresh ones, so it is dropped; a FULL match keeps it -- it is the first
     * fresh token's predictor and the only thing an exact repeat needs. */
    float *lo = NULL;
    if (ok) {
        lo = (float *)malloc((size_t)c->vocab * sizeof(float));
        if (!lo) ok = 0;
        else { ok = fread(lo, sizeof(float), (size_t)c->vocab, g) == (size_t)c->vocab;
               if (ok) hsh = q36_fnv64a(hsh, lo, (size_t)c->vocab * sizeof(float)); }
    }
    /* the MTP pending row through a small temp; q36_pin_state_put installs it */
    Q36PinState put; memset(&put, 0, sizeof put);
    put.n_layers = c->n_layers;
    put.rec  = (float **)calloc((size_t)c->n_layers, sizeof(float *));   /* entries NULL: */
    put.conv = (float **)calloc((size_t)c->n_layers, sizeof(float *));   /* put's row copies skip */
    ok = ok && put.rec && put.conv;
    if (ok && hdr[8]) {
        put.mtp_valid = 1; put.mtp_len = hdr[9];
        put.mtp_pend = (float *)malloc((size_t)c->hidden * sizeof(float));
        if (!put.mtp_pend) ok = 0;
        else { ok = fread(put.mtp_pend, sizeof(float), (size_t)c->hidden, g) == (size_t)c->hidden;
               if (ok) hsh = q36_fnv64a(hsh, put.mtp_pend, (size_t)c->hidden * sizeof(float)); }
    }
    /* every byte agrees with the header's promise? then the state installs */
    if (ok && hsh == hsh_file) {
        q36_pin_state_put(m, &put);
        m->kv_len = len;
        kv_prefix_clear(&m->kvp);
        kv_prefix_record(&m->kvp, ids, 0, len);   /* pin_restore's exact bookkeeping */
        if (logit_out && len == np) { *logit_out = lo; lo = NULL; }   /* ownership passes */
        else { free(lo); lo = NULL; }
        /* touch the file: eviction is LRU (oldest written dies first), so a
         * snapshot that keeps serving must keep looking recent -- exact
         * repeats restore without rewriting anything, and would otherwise
         * age out while hot. */
#ifdef COLI_VULKAN
        q36c_rollback(m, -1, 0);   /* every mirror's watermark to 0: rows re-upload (q36_unpark) */
#endif
#ifdef COLI_CUDA
        q36cc_rollback(m, -1, 0);
#endif
        fprintf(stderr, "[PCACHE] restored %d of %d prompt tokens%s\n", len, np,
                len == np ? " (full: no prefill)" : "");
        fflush(stderr);
        q36_pcache_touch(best_path);   /* restore counts as use: eviction is oldest-first */
    } else {
        ok = 0;
        if (q36_pcache_dbg())
            fprintf(stderr, "[PCACHE] apply rejected: %s (file hash %016llx, computed %016llx)\n",
                    ok ? "hash mismatch" : "payload truncated or ids mismatch",
                    (unsigned long long)hsh_file, (unsigned long long)hsh);
    }
    free(blob);
    free(put.rec); free(put.conv); free(put.mtp_pend);
    free(lo);   /* NULL when the caller took ownership or nothing was read */
    fclose(g);
    return ok ? len : 0;
}

/* Allocate (once) or reuse the KV cache across requests. Grows only when a
 * longer context is needed; never shrinks. Frees the previous buffers on
 * growth so the server doesn't leak KV memory across requests. */
static void ensure_kv(Model *m){
    Cfg *c = &m->c;
    if (m->kv_cap >= m->max_t && m->K) {
        /* max_t is the ROW STRIDE of the KV cache, not just a capacity: a row
         * lives at (head*max_t + position)*head_dim. Callers set it per request
         * from prompt+max_tok, so a shorter request used to shrink the stride
         * while the allocation stayed the same size -- harmless only as long as
         * every turn rewrote every row from position 0. Reuse reads rows an
         * earlier turn wrote, so the stride has to stay the one they were
         * written with: the allocation's, which is kv_cap. */
        m->max_t = m->kv_cap;
        return;
    }
    /* Growth COPIES the rows instead of discarding them. A chat resends a
     * longer transcript every turn, so this reallocation lands on exactly the
     * turn that wants to reuse the previous one's state: freeing the rows here
     * would make kv_prefix_reuse miss in the one case it exists for. The copy
     * is a memcpy at DRAM speed; the prefill it saves is seconds of expert
     * reads on a streaming engine. The row stride IS max_t, so the copy must be
     * per head -- one flat memcpy would land every head but the first at the
     * wrong offset, and that reads as a plausible answer from another
     * conversation rather than as a crash. */
    /* Growth by half again at least, from 1024 rows, in steps of 256, up to the context the
     * engine holds: a chat resends a longer transcript every turn, and growing to exactly the
     * new length paid the reallocation, the rows' copy and (a GPU chain) its KV mirrors' again
     * on every turn (LFM3-VL-2B on CUDA: a prompt of a new length 48 ms instead of 35). The
     * RAM plan reserves the whole context's cache already. */
    {
        const int top = qwen36_max_ctx();
        int want = m->max_t;
        if (m->K && m->kv_cap + m->kv_cap / 2 > want) want = m->kv_cap + m->kv_cap / 2;
        if (want < 1024) want = 1024;
        want = (want + 255) / 256 * 256;
        if (want > top) want = top;
        if (want > m->max_t) m->max_t = want;
    }
    void **oldK = m->K, **oldV = m->V;
    int old_stride = m->kv_cap, keep = m->K ? m->kvp.len : 0;
    if (keep > old_stride) keep = old_stride;
    if (keep > m->max_t)   keep = m->max_t;
    /* A sliding layer's ring (q36_kv_rows): the same rows at any longer context, so it
     * keeps its buffer; one that was linear (a context no longer than the ring) holds
     * positions [0, keep) in rows [0, keep), which are their rows in the ring too. */
    int old_ring = m->K ? m->kv_ring : 0, ring = q36_ring_for(c, m->max_t);
    if (ring && ring != old_ring) {
        int *rp = malloc((size_t)ring * sizeof(int));
        if (!rp) { ring = 0; }
        else {
            for (int r = 0; r < ring; r++) rp[r] = r < keep ? r : -1;
            free(m->ring_pos); m->ring_pos = rp;
        }
    }
    if (!ring) { free(m->ring_pos); m->ring_pos = NULL; }
    m->K = calloc((size_t)c->n_layers, sizeof(void *)); m->V = calloc((size_t)c->n_layers, sizeof(void *));
    const size_t es = q36_kv_es();
    for (int i = 0; i < c->n_layers; i++){
        if (c->is_attn[i]){
            int64_t kvd = c->k_head_dim;
            int win = ring && c->win_layer && c->win_layer[i];
            if (win && old_ring == ring && oldK && oldK[i]) {   /* the ring as it is */
                m->K[i] = oldK[i]; m->V[i] = oldV[i]; oldK[i] = oldV[i] = NULL;
                continue;
            }
            int rows = win ? ring : m->max_t, ostride = old_ring && c->win_layer && c->win_layer[i] ? old_ring : old_stride;
            m->K[i] = malloc((size_t)c->kv_heads * rows * kvd * es);
            m->V[i] = malloc((size_t)c->kv_heads * rows * kvd * es);
            if (!m->K[i] || !m->V[i]) { fprintf(stderr, "OOM KV cache, layer %d\n", i); exit(1); }
            if (keep > 0 && oldK && oldK[i] && oldV[i])
                for (int h = 0; h < c->kv_heads; h++){
                    memcpy(q36_kv_ptr(m->K[i], (int64_t)h*rows*kvd),
                           q36_kv_ptr(oldK[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
                    memcpy(q36_kv_ptr(m->V[i], (int64_t)h*rows*kvd),
                           q36_kv_ptr(oldV[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
                }
        } else { m->K[i] = NULL; m->V[i] = NULL; }
    }
    if (ring && ring != old_ring) {
        int nw = 0;
        for (int i = 0; i < c->n_layers; i++) nw += c->is_attn[i] && c->win_layer[i];
        double row = 2.0 * c->kv_heads * c->k_head_dim * (double)es / 1073741824.0;
        fprintf(stderr, "[qwen36] KV: %d sliding-window layers keep a ring of %d rows (window %d, %d spare), not %d: "
                        "%.2f GiB of their cache instead of %.2f\n", nw, ring, c->window, ring - c->window, m->max_t,
                nw * row * ring, nw * row * m->max_t);
    }
    m->kv_ring = ring;
    if (!oldK) {   /* the first cache: its numbers, said once */
        double gib = 0;
        for (int i = 0; i < c->n_layers; i++)
            if (c->is_attn[i]) gib += 2.0 * c->kv_heads * q36_kv_rows(m, i) * c->k_head_dim * (double)es / 1073741824.0;
        fprintf(stderr, "[qwen36] KV cache: %s, %.2f GiB at %d positions%s\n", q36_kv16() ? "float16" : "float32", gib, m->max_t,
                q36_kv16() ? " (half of float32; Q36_KV=f32 keeps float32)" : "");
    }
    if (oldK){
        for (int i = 0; i < c->n_layers; i++){ if (oldK[i]) free(oldK[i]); if (oldV[i]) free(oldV[i]); }
        free(oldK); free(oldV);
    }
    /* Attention scores: one query tile per thread, indexed by absolute
     * position. Sized with the KV cache so long-context calls do not allocate
     * scratch per attention layer. */
    free(m->attn_sc);
    m->attn_sc_thr = 1;
#ifdef _OPENMP
    m->attn_sc_thr = omp_get_max_threads();
    if (m->attn_sc_thr < 1) m->attn_sc_thr = 1;
#endif
    /* Reserve two rows per worker for the opt-in exact GQA decode tile; the
     * ordinary loop uses its first row exactly as before. */
    m->attn_sc = falloc((int64_t)2 * m->attn_sc_thr * m->max_t);
    m->kv_cap = m->max_t;
    /* The record describes those same positions, so it survives with them. If
     * its own allocation fails, reuse simply stops: this is an optimisation and
     * must never be the reason a turn fails. */
    if (keep > 0) {
        if (!kv_prefix_grow(&m->kvp, m->max_t, keep)) { kv_prefix_clear(&m->kvp); m->kv_len = 0; }
        else if (m->kv_len > keep) m->kv_len = keep;
    } else if (!kv_prefix_alloc(&m->kvp, m->max_t)) {
        kv_prefix_clear(&m->kvp);
    }
}

/* ---- speculative decoding with prompt lookup (COLI_LOOKUP=1) ----------------
 * The caller asks for the logits that follow the token it just picked
 * (q36_spec_step). When the recent tokens repeat an n-gram of the context, the
 * tokens that followed it there are proposed (spec_draft.h, up to
 * COLI_LOOKUP_DRAFTS of them), and one forward over the token and its k drafts
 * (the verify, S = k+1 rows) returns the first row's logits as step() would and
 * keeps the others. The caller's next picks settle the drafts one at a time: a
 * pick equal to the next draft is answered with that draft's row and no
 * forward; the first pick that differs undoes the rows after the ones that
 * stood. The DeltaNet state and conv rings go back to the copy the verify took
 * after its last standing row (deltanet() copies them after each of the first
 * snap_rows rows, row r into slot r; the rollback swaps pointers), kv_len and
 * the kv_prefix record go back to it, and the attention rows past it are a
 * stale tail the next forward overwrites.
 *
 * Every verify row is computed as a decode step computes it: the CPU kernels
 * give a row the same bits whatever S is, a Vulkan matrix runs a verify's rows
 * one at a time (g_q36_rowwise, vk_dense_matmul and the chain), and lm_head
 * reads each row on its own (step_ex). So the logits the caller sees, and its
 * picks, greedy or sampled, are those of plain decoding. Drafting stays off
 * where that does not hold: the CUDA tier (its float order follows residency),
 * CACHE_ROUTE (it routes by residency) and a qpack container.
 *
 * Whether a proposal is drafted is the gate's call (spec_draft.h): the measured
 * acceptance by draft position and the measured cost of a verify by its rows;
 * COLI_SPEC_GATE=0 drafts every proposal in full (tests). */
typedef struct {
    int lookup, lookup_max;      /* COLI_LOOKUP: on; COLI_LOOKUP_DRAFTS: drafts per verify, 1..5 */
    int mtp_force, mtp_force_row;
    int mtp, ahead_src;          /* Q36_MTP: the head drafts too; the source of the verify ahead */
    int mtp_depth;               /* Q36_MTP_DRAFTS: drafts per verify, 1..7 (1 unset); 0 ("auto") = the gate's pick up to 7 */
    int mtp_pstep;               /* Q36_MTP_PSTEP: the verify's depth from the drafts' own probabilities */
    float ahead_p[Q36_SPEC_ROWS];/* those probabilities, for the gate once the verify is judged */
    uint64_t mtp_drafts, mtp_accepted;
    uint64_t mtp_proposed, mtp_verified_drafts, mtp_verifies, ordinary_forwards, verify_rows;
    double mtp_draft_s, verify_s;
    unsigned long long iq2_metal_start[Q36_PERF_PHASES], iq2_fallback_start[Q36_PERF_PHASES];
    unsigned long long mtp_rows_start, mtp_kv_rows_start;
    double mtp_ms_start, mtp_kv_ms_start;
    int force, force_row;        /* COLI_LOOKUP_FORCE (tests): the oracle's tokens as the proposal */
    int *hist, hist_n, hist_cap; /* the tokens fed so far and the one about to be: what lookup searches */
    SpecGate gate;
    int ahead_n, ahead_i, ahead_pos;   /* a verify's rows at ahead_pos.., ahead_i the next to hand out */
    int ids[Q36_SPEC_ROWS];
    float *ahead_logit;
    uint64_t drafts, accepted, verifies, forwards, tokens;
    int ended_ahead;             /* the generation ended with a verify's rows unconsumed (undone) */
} Q36Spec;
static const int *g_q36_oracle; static int g_q36_oracle_n;   /* ref.json's full ids (COLI_LOOKUP_FORCE) */

static int q36_spec_force_mode(const char *v, int *row) {
    *row = 0;
    if (!v || !*v) return 0;
    if (!strcmp(v, "reject")) return 'r';
    if (!strcmp(v, "accept")) return 'a';
    if (!strcmp(v, "mixed")) return 'm';
    if (!strcmp(v, "cycle")) return 'c';
    if (!strncmp(v, "row", 3) && v[3] >= '1' && v[3] <= '0' + Q36_SPEC_SNAPS && !v[4]) { *row = v[3] - '0'; return 'w'; }
    fprintf(stderr, "speculative FORCE must be reject, accept, mixed, cycle or row1..row%d\n", Q36_SPEC_SNAPS);
    exit(1);
}

static void q36_spec_begin(Model *m, Q36Spec *sp, const int *prompt, int np) {
    memset(sp, 0, sizeof *sp);
    q36_perf_init();
    q36_perf_phase(Q36_PERF_DECODE);
    for (int i = 0; i < Q36_PERF_PHASES; i++) {
        sp->iq2_metal_start[i] = __sync_fetch_and_add(&g_q36_iq2_metal[i], 0ULL);
        sp->iq2_fallback_start[i] = __sync_fetch_and_add(&g_q36_iq2_fallback[i], 0ULL);
    }
    sp->mtp_rows_start = g_q36_mtp.rows; sp->mtp_ms_start = g_q36_mtp.ms;
    sp->mtp_kv_rows_start = g_q36_mtp.kv_rows; sp->mtp_kv_ms_start = g_q36_mtp.kv_ms;
    const char *e = getenv("COLI_LOOKUP");
    /* on by default, always gated (docs/speculative.md): COLI_LOOKUP=0 turns it off */
    int asked = e && *e == '1';
    sp->lookup = !(e && *e == '0');
    e = getenv("COLI_LOOKUP_DRAFTS");
    sp->lookup_max = e && *e ? atoi(e) : 5;
    if (sp->lookup_max < 1 || sp->lookup_max > Q36_SPEC_SNAPS) {
        fprintf(stderr, "COLI_LOOKUP_DRAFTS must be an integer in 1..%d\n", Q36_SPEC_SNAPS); exit(1);
    }
    sp->force = q36_spec_force_mode(getenv("COLI_LOOKUP_FORCE"), &sp->force_row);
    e = getenv("COLI_SPEC_GATE");
    spec_gate_init(&sp->gate, e && *e == '0');
    int tier_off = (qt_ready() || m->dn_dev) && !q36_cuda_tier_drafts(m);
    /* A Metal IQ2 one-row decode and a multi-row verify currently take
     * different arithmetic paths. On the target that changed the accepted
     * first-row state and even the greedy next token. Until the rowwise
     * contract is qualified, do not speculate on this backend: ordinary
     * decode remains enabled, including its native Metal IQ2 projection. */
    int iq2_metal_spec_off = 0;
#ifdef COLI_METAL
    if (q36_iq2_expert_metal_enabled())
        for (int l = 0; l < m->c.n_layers; l++)
            if (m->gqx && m->gqx[l].hg == GQ_IQ2_XXS &&
                m->gqx[l].hu == GQ_IQ2_XXS) {
                iq2_metal_spec_off = 1;
                break;
            }
#endif
    tier_off |= iq2_metal_spec_off;
    if (sp->lookup && (tier_off || g_cache_route || qq_active())) {
        static int said;
        if (!said && asked) {   /* the default stays quiet: nothing was asked for */
            said = 1;
            fprintf(stderr, "[qwen36] COLI_LOOKUP=1: no drafts under %s (%s)\n",
                    iq2_metal_spec_off ? "native Metal IQ2 experts" :
                    tier_off ? "a CUDA tier holding part of the experts" : g_cache_route ? "CACHE_ROUTE" : "a qpack container",
                    iq2_metal_spec_off ? "multi-row verification changes ordinary decode results" :
                    "results depend on what is resident, so a verify would not reproduce plain decoding");
        }
        sp->lookup = 0;
    }
    /* the MTP head (Q36_MTP) drafts under the same conditions as prompt lookup */
    sp->mtp_force = q36_spec_force_mode(getenv("Q36_MTP_FORCE"), &sp->mtp_force_row);
    sp->mtp = g_q36_mtp.on && !(tier_off || g_cache_route || qq_active());
    /* one draft by default: deeper ones measured slower here (each costs a head row on
     * the CPU and a verify row, more than their acceptance returns); "auto": the gate */
    e = getenv("Q36_MTP_DRAFTS");
    sp->mtp_depth = !e || !*e ? 1 : !strcmp(e, "auto") ? 0 : atoi(e);
    if (sp->mtp_depth < 0 || sp->mtp_depth > Q36_SPEC_ROWS - 1) { fprintf(stderr, "Q36_MTP_DRAFTS must be 0 (auto) or 1..%d\n", Q36_SPEC_ROWS - 1); exit(1); }
    /* the depth a verify carries, from each step's drafts' probabilities (spec_gate_pick_p),
     * within a fixed depth above; Q36_MTP_PSTEP=0 keeps it whatever the drafts look like */
    e = getenv("Q36_MTP_PSTEP");
    sp->mtp_pstep = !(e && *e == '0');
    if (sp->lookup && prompt && np > 0) {
        sp->hist_cap = np + 256;
        sp->hist = (int *)malloc((size_t)sp->hist_cap * sizeof(int));
        if (sp->hist) { memcpy(sp->hist, prompt, (size_t)np * sizeof(int)); sp->hist_n = np; }
        else { sp->lookup = 0; sp->hist_cap = 0; }
    }
    if (sp->mtp) q36_mtp_vocab_begin(prompt, np);
}

static void q36_spec_free(Q36Spec *sp) { free(sp->hist); sp->hist = NULL; sp->hist_n = sp->hist_cap = 0; }

/* Copy slots for a verify of up to rows+1 rows, allocated the first time they are
 * needed. 0 = out of memory (the caller takes a plain step). */
static int q36_spec_alloc(Model *m, int rows) {
    Cfg *c = &m->c;
    if (rows > Q36_SPEC_SNAPS) rows = Q36_SPEC_SNAPS;
    size_t nr = q36_rec_cells(c), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int sl = m->snap_slots; sl < rows; sl++) {
        if (!m->snap_rec[sl] && !(m->snap_rec[sl] = (float **)calloc((size_t)c->n_layers, sizeof(float *)))) return 0;
        if (!m->snap_conv[sl] && !(m->snap_conv[sl] = (float **)calloc((size_t)c->n_layers, sizeof(float *)))) return 0;
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_attn[i]) continue;
            if (!m->snap_rec[sl][i] && !(m->snap_rec[sl][i] = (float *)malloc(nr * sizeof(float)))) return 0;
            if (!m->snap_conv[sl][i] && !(m->snap_conv[sl][i] = (float *)malloc(nc * sizeof(float)))) return 0;
        }
        m->snap_slots = sl + 1;
    }
    return 1;
}

/* Back to the state after the verify's first `keep` rows, `len` positions fed. */
static void q36_spec_rollback(Model *m, int len, int keep) {
    Cfg *c = &m->c; int slot = keep - 1;
#ifdef COLI_VULKAN
    q36c_rollback(m, slot, len);   /* the dense chain's own copies: its device buffers swap too */
#endif
#ifdef COLI_CUDA
    q36cc_rollback(m, slot, len);
#endif
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_attn[i]) continue;
        float *t = m->DN_rec[i]; m->DN_rec[i] = m->snap_rec[slot][i]; m->snap_rec[slot][i] = t;
        t = m->DN_conv[i]; m->DN_conv[i] = m->snap_conv[slot][i]; m->snap_conv[slot][i] = t;
    }
    m->kv_len = len;
    if (m->kvp.len > len) m->kvp.len = len;
}

static void q36_spec_settle(Model *m, Q36Spec *sp, int keep, int rejected) {
    if (keep < sp->ahead_n) q36_spec_rollback(m, sp->ahead_pos + keep, keep);
#ifdef C30E_FIRST_DIVERGENCE
    c30e_state_trace(m, sp->ahead_pos, keep, rejected ? "reject" : "accept");
#endif
    if (sp->ahead_src == SPEC_SRC_MTP && sp->mtp_pstep)
        spec_gate_result_p(&sp->gate, sp->ahead_src, keep - 1 + (rejected ? 1 : 0), keep - 1, sp->ahead_p);
    else spec_gate_result(&sp->gate, sp->ahead_src, keep - 1 + (rejected ? 1 : 0), keep - 1);
    free(sp->ahead_logit); sp->ahead_logit = NULL; sp->ahead_n = sp->ahead_i = 0;
}

/* The oracle's token at draft row j (1-based) of a verify at pos, or a wrong one at
 * the row the forced mode rejects; -1 past the oracle. */
static int q36_spec_forced(const Q36Spec *sp, int k, int j, int pos, int V) {
    int truth = pos + j < g_q36_oracle_n ? g_q36_oracle[pos + j] : -1;
    if (truth < 0) return -1;
    int v = (int)sp->verifies, wrong = sp->force == 'm' ? (v & 1) : sp->force == 'w' ? sp->force_row :
                                       sp->force == 'c' ? v % (k + 1) + 1 : sp->force == 'r' ? 1 : 0;
    return j == wrong ? (truth + 1) % V : truth;
}

static void q36_spec_hist_push(Q36Spec *sp, int tok, int pos) {
    if (!sp->lookup || pos < 0) return;
    if (pos >= sp->hist_cap) {
        int cap = sp->hist_cap ? sp->hist_cap : 256; while (cap <= pos) cap *= 2;
        int *h = (int *)realloc(sp->hist, (size_t)cap * sizeof(int));
        if (!h) { sp->lookup = 0; return; }
        sp->hist = h; sp->hist_cap = cap;
    }
    if (pos > sp->hist_n) { sp->lookup = 0; return; }   /* a gap: the caller's history is not ours */
    sp->hist[pos] = tok; sp->hist_n = pos + 1;
}

/* How many head drafts the next verify carries: Q36_MTP_DRAFTS, or the gate's pick up to
 * 7, within the room the caller leaves. A fixed depth of 2 or more that the drafts'
 * probabilities trim takes a plain step every SPEC_REFRESH forwards: the trim prices
 * rows with T(1) and rho, and nothing else measures T(1) there. */
static int q36_mtp_depth(Q36Spec *sp, int room, double *value) {
    int maxm = room < Q36_SPEC_ROWS - 1 ? room : Q36_SPEC_ROWS - 1;
    if (maxm <= 0) return 0;
    if (sp->mtp_depth) {
        if (sp->mtp_depth > 1 && sp->mtp_pstep && !sp->gate.off && !sp->mtp_force &&
            sp->gate.since_plain >= SPEC_REFRESH) {
            sp->gate.declined[SPEC_SRC_MTP]++;
            if (value) *value = 1.0;
            return 0;
        }
        int km = sp->mtp_depth < maxm ? sp->mtp_depth : maxm;
        if (value) *value = spec_gate_value(&sp->gate, SPEC_SRC_MTP, km, NULL);
        return km;
    }
    return spec_gate_pick(&sp->gate, SPEC_SRC_MTP, maxm, value);
}

/* The logits that follow `tok`, fed at `pos`, exactly as step(m,&tok,1,pos) gives
 * them; `more` is how many tokens the caller may still want after `tok`. The
 * returned buffer is the caller's (it may hold more rows past the first vocab). */
static float *q36_spec_step(Model *m, Q36Spec *sp, int tok, int pos, int more) {
    Cfg *c = &m->c; int V = c->vocab;
    q36_perf_phase(Q36_PERF_DECODE);
    sp->tokens++;
    q36_spec_hist_push(sp, tok, pos);
    if (sp->mtp) q36_mtp_vocab_step(tok);
    if (sp->ahead_n) {
        int i = sp->ahead_i;
        if (tok == sp->ids[i] && pos == sp->ahead_pos + i &&
            (sp->ahead_src == SPEC_SRC_MTP ? sp->mtp_force : sp->force) != 'r') {
            float *logit = falloc(V);
            memcpy(logit, sp->ahead_logit + (int64_t)(i - 1) * V, (size_t)V * sizeof(float));
            if (sp->ahead_src == SPEC_SRC_MTP) sp->mtp_accepted++; else sp->accepted++;
            if (++sp->ahead_i == sp->ahead_n) q36_spec_settle(m, sp, sp->ahead_n, 0);
            return logit;
        }
        q36_spec_settle(m, sp, i, 1);
    }
    int room = more - 1;
    if (room > Q36_SPEC_ROWS - 1) room = Q36_SPEC_ROWS - 1;
    if (pos + room >= m->kv_cap) room = m->kv_cap - 1 - pos;
    int d[Q36_SPEC_ROWS], k = 0, src = SPEC_SRC_LOOKUP;
    double t_verify = 0;   /* an MTP draft's head row is the one a plain step feeds too: the verify's */
    if (sp->lookup && room > 0) {
        int n = 0, lr = room < sp->lookup_max ? room : sp->lookup_max; double vl = 0;
        if (sp->force)
            while (n < lr) { int t = q36_spec_forced(sp, lr, n + 1, pos, V); if (t < 0) break; d[n++] = t; }
        else n = spec_lookup(sp->hist, sp->hist_n, 2, 4, lr, d);
        if (n > 0) k = spec_gate_pick(&sp->gate, SPEC_SRC_LOOKUP, n, &vl);
        /* the head's drafts instead, when the gate values them more */
        if (sp->mtp && !sp->force && q36_mtp_ready(pos)) {
            double vm = 0; int km = q36_mtp_depth(sp, room, &vm);
            if (km > 0 && (k == 0 || vm > vl)) k = -km;
        }
        if (k > 0 && !q36_spec_alloc(m, k)) k = 0;
    } else if (sp->mtp && room > 0 && q36_mtp_ready(pos)) k = -q36_mtp_depth(sp, room, NULL);
    if (k < 0) {   /* the MTP head's drafts: the first from the model's row, the deeper ones
                    * from the head's own row before */
        int km = -k;
        k = q36_spec_alloc(m, km) ? km : 0;
        if (k) {
            float *hd = falloc(c->hidden);
            t_verify = now_s();
            double draft_start = now_s();
            q36_perf_phase(Q36_PERF_MTP_DRAFT);
            d[0] = q36_mtp_draft(m, tok, pos, hd);
            sp->mtp_proposed++;
            sp->ahead_p[0] = g_q36_mtp.last_p;
            double t_first = now_s();
            static float pmin = -1.f;
            if (pmin < 0) { const char *pe = getenv("Q36_MTP_PMIN"); pmin = pe && *pe ? (float)atof(pe) : 0.f; }
            for (int j = 1; j < k; j++) {
                /* no deeper draft when the head is below Q36_MTP_PMIN, or when the drafts
                 * so far leave no next draft that could pass */
                if (g_q36_mtp.last_p < pmin ||
                    (sp->mtp_pstep && sp->mtp_depth && !sp->mtp_force &&
                     !spec_gate_deeper_p(&sp->gate, SPEC_SRC_MTP, j, sp->ahead_p))) { k = j; break; }
                double t1 = now_s();
                d[j] = q36_mtp_draft_more(m, hd, d[j - 1], pos + j);
                sp->mtp_proposed++;
                sp->ahead_p[j] = g_q36_mtp.last_p;
                spec_gate_draft_cost(&sp->gate, SPEC_SRC_MTP, now_s() - t1);
            }
            /* the depth this step's drafts are worth, from their probabilities (DeepSeek's
             * confidence-scheduled verification): the drafts past it go unverified. The first
             * stays (the head pass that made it is a plain step's too). Within a fixed depth
             * only: under auto the averages would learn from the drafts it kept, the sure
             * ones, and pick deeper (measured: 392 head rows against 303, a prompt 8% slower). */
            if (sp->mtp_pstep && sp->mtp_depth && !sp->mtp_force && k > 1) {
                int kp = spec_gate_pick_p(&sp->gate, SPEC_SRC_MTP, k, sp->ahead_p, NULL);
                k = kp < 1 ? 1 : kp;
            }
            t_verify += now_s() - t_first;   /* the deeper drafts are the gate's draft cost, not the verify's */
            free(hd);
            if (sp->mtp_force) {
                Q36Spec forced = *sp; forced.force = sp->mtp_force; forced.force_row = sp->mtp_force_row;
                for (int j = 1; j <= k; j++) {
                    int t = q36_spec_forced(&forced, k, j, pos, V);
                    if (t >= 0) d[j - 1] = t;
                }
            }
            sp->mtp_draft_s += now_s() - draft_start;
            q36_perf_phase(Q36_PERF_DECODE);
            src = SPEC_SRC_MTP;
        }
    }
    if (!k) {
        sp->forwards++;
        sp->ordinary_forwards++;
        double t0 = now_s();
        float *logit = step(m, &tok, 1, pos);
        spec_gate_forward(&sp->gate, 1, now_s() - t0);
        return logit;
    }
    int S = k + 1;
    sp->ids[0] = tok; memcpy(sp->ids + 1, d, (size_t)k * sizeof(int));
    m->snap_rows = k; g_q36_rowwise = 1;
    double t0 = t_verify ? t_verify : now_s();
    double verify_start = now_s();
    q36_perf_phase(Q36_PERF_VERIFY);
    float *logit = step_ex(m, sp->ids, S, pos, S);
    sp->verify_s += now_s() - verify_start;
    sp->verify_rows += (uint64_t)S;
    spec_gate_forward(&sp->gate, S, now_s() - t0);
    m->snap_rows = 0; g_q36_rowwise = 0;
    sp->forwards++; sp->verifies++;
    if (src == SPEC_SRC_MTP) {
        sp->mtp_drafts += (uint64_t)k;
        sp->mtp_verified_drafts += (uint64_t)k;
        sp->mtp_verifies++;
    } else sp->drafts += (uint64_t)k;
    q36_perf_phase(Q36_PERF_DECODE);
    sp->ahead_n = S; sp->ahead_i = 1; sp->ahead_pos = pos; sp->ahead_src = src;
    sp->ahead_logit = falloc((int64_t)k * V);
    memcpy(sp->ahead_logit, logit + V, (size_t)k * V * sizeof(float));
    return logit;
}

/* End of a generation: verify rows the caller never consumed are undone, so the
 * state is the one plain decoding leaves after the same tokens. */
static void q36_spec_end(Model *m, Q36Spec *sp) {
    if (sp->ahead_n) { sp->ended_ahead = 1; q36_spec_settle(m, sp, sp->ahead_i, 0); }
}

static void q36_spec_report(const Q36Spec *sp, const char *scope) {
    if (g_q36_perf_enabled) {
        const uint64_t verified = sp->mtp_verified_drafts;
        const double accepted_pct = verified ? 100.0 * (double)sp->mtp_accepted / (double)verified : 0.0;
        const double accepted_per_verify = sp->mtp_verifies
            ? (double)sp->mtp_accepted / (double)sp->mtp_verifies : 0.0;
        fprintf(stderr,
                "[qwen36 phase2] %s: MTP proposed %llu, verified %llu, accepted %llu "
                "(%.1f%% of verified; %.2f accepted/MTP verify) | "
                "verify forwards %llu (%llu rows, %.2f target rows/s), "
                "MTP verifies %llu, ordinary decode forwards %llu | "
                "draft %.3f s (%.2f proposed/s), verify %.3f s\n",
                scope, (unsigned long long)sp->mtp_proposed, (unsigned long long)verified,
                (unsigned long long)sp->mtp_accepted, accepted_pct, accepted_per_verify,
                (unsigned long long)sp->verifies, (unsigned long long)sp->verify_rows,
                sp->verify_s > 0.0 ? (double)sp->verify_rows / sp->verify_s : 0.0,
                (unsigned long long)sp->mtp_verifies,
                (unsigned long long)sp->ordinary_forwards, sp->mtp_draft_s,
                sp->mtp_draft_s > 0.0 ? (double)sp->mtp_proposed / sp->mtp_draft_s : 0.0,
                sp->verify_s);
        fprintf(stderr,
                "[qwen36 phase2] %s: MTP head %.3f s/%llu rows, feed K/V %.3f s/%llu rows\n",
                scope, g_q36_mtp.ms - sp->mtp_ms_start,
                (unsigned long long)(g_q36_mtp.rows - sp->mtp_rows_start),
                g_q36_mtp.kv_ms - sp->mtp_kv_ms_start,
                (unsigned long long)(g_q36_mtp.kv_rows - sp->mtp_kv_rows_start));
        fprintf(stderr, "[qwen36 phase2] %s: IQ2_XXS GEMV Metal/CPU fallback by phase",
                scope);
        for (int i = 0; i < Q36_PERF_PHASES; i++) {
            unsigned long long metal = __sync_fetch_and_add(&g_q36_iq2_metal[i], 0ULL) -
                                       sp->iq2_metal_start[i];
            unsigned long long fallback = __sync_fetch_and_add(&g_q36_iq2_fallback[i], 0ULL) -
                                          sp->iq2_fallback_start[i];
            if (metal || fallback)
                fprintf(stderr, " %d:%llu/%llu", i, metal, fallback);
        }
        fprintf(stderr, " (phase index: decode=0 feed=1 draft=2 verify=3 other=4)\n");
    }
    if (sp->mtp_proposed || sp->mtp_drafts) {
        char g[384]; spec_gate_describe(&sp->gate, SPEC_SRC_MTP, g, sizeof g);
        fprintf(stderr, "[qwen36 mtp] %s: %.2f tokens/forward (%llu forwards per %llu tokens) | acceptance %.1f%% (%llu/%llu drafts) | gate %s\n", scope,
                sp->forwards ? (double)sp->tokens / sp->forwards : 0.0,
                (unsigned long long)sp->forwards, (unsigned long long)sp->tokens,
                sp->mtp_drafts ? 100.0 * sp->mtp_accepted / sp->mtp_drafts : 0.0, (unsigned long long)sp->mtp_accepted,
                (unsigned long long)sp->mtp_drafts, g);
        q36_mtp_report();
    }
    if (!sp->lookup && !sp->verifies) return;
    if (!sp->gate.off) {
        char g[384];
        spec_gate_describe(&sp->gate, SPEC_SRC_LOOKUP, g, sizeof g);
        fprintf(stderr, "[qwen36 spec gate] %s: %s\n", scope, g);
    }
    fprintf(stderr, "[qwen36 lookup] %s: %.2f tokens/forward (%llu forwards per %llu tokens) | "
                    "acceptance %.1f%% (%llu/%llu drafts in %llu verifies) | gate %s, %llu declined, %llu probes%s\n",
            scope, sp->forwards ? (double)sp->tokens / sp->forwards : 0.0,
            (unsigned long long)sp->forwards, (unsigned long long)sp->tokens,
            sp->drafts ? 100.0 * sp->accepted / sp->drafts : 0.0,
            (unsigned long long)sp->accepted, (unsigned long long)sp->drafts, (unsigned long long)sp->verifies,
            sp->gate.off ? "off" : "on", (unsigned long long)sp->gate.declined[SPEC_SRC_LOOKUP],
            (unsigned long long)sp->gate.probes[SPEC_SRC_LOOKUP], sp->ended_ahead ? " | ended mid-verify" : "");
}

static Q36Spec g_q36_run_spec;   /* generate()'s, reported by main() */

static void generate(Model *m, const int *prompt, int np, int n_new, int *out) {
    Cfg *c = &m->c;
    /* Same ceiling serve_one() enforces. Past max_position_embeddings the RoPE
     * positions leave the range the model was trained on, so this is a
     * correctness limit, not just a memory one. */
    if (np + n_new > QWEN36_ATTN_MAX_CTX) {
        fprintf(stderr, "[ctx] prompt %d + %d new exceeds the %d-token ceiling\n",
                np, n_new, QWEN36_ATTN_MAX_CTX);
        exit(1);
    }
    m->max_t = np + n_new;
    ensure_kv(m);
    /* The disk prompt cache covers a one-shot CLI run too (COLI_PROMPT_CACHE=1
     * forces it on): restore the deepest stored prefix of the prompt and read
     * only the tail, or start cold. A full-length match resumes with no
     * prefill at all, on the snapshot's own logits row. */
    float *pc_logit = NULL;
    int pc = (g_pc_dir[0] && !m->kvp.tainted && q36_pcache_on())
           ? q36_pcache_restore(m, prompt, np, &pc_logit) : 0;
    if (pc > 0) {
        m->kv_len = pc;   /* restore wrote rows [0..pc), the DeltaNet state and the record */
    } else {
        reset_recurrent(m);
        m->kv_len = 0;
    }
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    g_q36_e1_phase = E1_PHASE_PREFILL;
    float *logit = (pc == np) ? pc_logit
                              : step(m, prompt + pc, np - pc, pc);
    qt_stats_mark();   /* [qtier] stats also report the hit rate from here on */
    /* The state photograph of THIS prompt's end: the tail the restore left
     * has just been prefilled, so the state is again "after consuming
     * ids[0..np)" and the file it saves serves the next, longer turn. */
    if (g_pc_dir[0] && np >= q36_pcache_min() && !m->kvp.tainted && q36_pcache_on())
        q36_pcache_store(m, prompt, np, logit);
    int len = np;
    Q36Spec *sp = &g_q36_run_spec;
    q36_spec_begin(m, sp, prompt, np);   /* COLI_LOOKUP=1: drafts, every token still the argmax below */
    for (int s = 0; s < n_new; s++) {
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
#ifdef C30E_FIRST_DIVERGENCE
        c30e_token_trace(logit, c->vocab, len);
#endif
        if (s == 0 && g_ttft < 0) g_ttft = now_s() - g_gen_t0;   /* record TTFT */
        if (g_stream) { stream_token(best); fflush(stdout); }
        if (s == n_new - 1) {
            if (getenv("DUMP")) {
                g_last_logit = malloc((size_t)c->vocab * sizeof(float));
                memcpy(g_last_logit, logit, (size_t)c->vocab * sizeof(float));
            }
            free(logit); out[len++] = best; break;
        }
        free(logit); out[len++] = best;
        { extern double g_tm_step; double _s0 = tm_now();
          logit = q36_spec_step(m, sp, best, len - 1, n_new - 1 - s);
          if (tm_on()) g_tm_step += tm_now()-_s0; }
    }
    q36_spec_end(m, sp);
}

static int tf_nll(Model *m, const int *full, int nfull, int np, double *nll_out) {
    Cfg *c = &m->c;
    if (nfull > QWEN36_ATTN_MAX_CTX) {
        fprintf(stderr, "[ctx] %d tokens exceed the %d-token ceiling\n",
                nfull, QWEN36_ATTN_MAX_CTX);
        exit(1);
    }
    m->max_t = nfull;
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    double nll = 0; int scored = 0;
    g_q36_e1_phase = E1_PHASE_PREFILL;
#ifdef C30E_FIRST_DIVERGENCE
    c30e_memory_phase("prefill");
    c30e_tf_prefill = 1;
    const int capture_only = getenv("C30E_PREFILL_CAPTURE") != NULL;
#endif
    float *logit = step(m, full, np, 0);
#ifdef C30E_FIRST_DIVERGENCE
    c30e_tf_prefill = 0;
    c30e_memory_phase("prefill_complete");
    if (!capture_only && np + 1 < nfull) c30e_memory_phase("decode");
#endif
    for (int i = np; i < nfull; i++) {
#ifdef C30E_FIRST_DIVERGENCE
        c30e_token_trace(logit, c->vocab, i);
#endif
        float mx = logit[0]; for (int v = 1; v < c->vocab; v++) if (logit[v] > mx) mx = logit[v];
        double Z = 0; for (int v = 0; v < c->vocab; v++) Z += exp((double)logit[v] - mx);
        nll += -((double)logit[full[i]] - mx - log(Z));
        scored++;
        free(logit); logit = NULL;
#ifdef C30E_FIRST_DIVERGENCE
        if (capture_only) break;
#endif
        if (i == nfull - 1) break;
        g_q36_e1_phase = E1_PHASE_DECODE;
#ifdef C30E_FIRST_DIVERGENCE
        /* Isolated teacher-forced S=2 verify/reject probe. The prefix, first
         * verified token and subsequent tokens are the same as ordinary PPL. */
        const char *verify_at = getenv("C30E_VERIFY_AT");
        if (verify_at && i == atoi(verify_at) && i + 1 < nfull) {
            if (!q36_spec_alloc(m, 1)) { fprintf(stderr, "C30E verify: no snapshot\n"); exit(2); }
            m->snap_rows = 1; g_q36_rowwise = 1;
            q36_perf_phase(Q36_PERF_VERIFY);
            c30e_memory_phase("verify");
            logit = step_ex(m, full + i, 2, i, 2);
            m->snap_rows = 0; g_q36_rowwise = 0;
            c30e_snapshot_trace(m, i, "before_settle");
            /* Observe only the accepted KV prefix; do not write or discard
             * either physical row while taking this diagnostic photograph. */
            int c30e_kv_len = m->kv_len, c30e_prefix_len = m->kvp.len;
            m->kv_len = i + 1;
            m->kvp.len = i + 1;
            c30e_state_trace(m, i, 1, "before_settle_first_row_kv");
            m->kv_len = c30e_kv_len;
            m->kvp.len = c30e_prefix_len;
            const char *accept = getenv("C30E_VERIFY_ACCEPT");
            if (accept && *accept == '1') {
                c30e_token_trace(logit + c->vocab, c->vocab, i + 2);
                c30e_state_trace(m, i, 2, "controlled_accept");
                free(logit); logit = NULL;
                break; /* this diagnostic has already fed row i+1 */
            }
            q36_spec_rollback(m, i + 1, 1);
            c30e_snapshot_trace(m, i, "after_rollback");
            c30e_state_trace(m, i, 1, "controlled_reject");
            q36_perf_phase(Q36_PERF_DECODE);
            c30e_memory_phase("decode");
            continue;
        }
        q36_perf_phase(Q36_PERF_DECODE);
#ifdef COLI_METAL
        const char *force_cpu_at = getenv("C30E_FORCE_CPU_AT");
        c30e_force_cpu = force_cpu_at && i == atoi(force_cpu_at);
#endif
#endif
        logit = step(m, &full[i], 1, i);
#if defined(C30E_FIRST_DIVERGENCE) && defined(COLI_METAL)
        c30e_force_cpu = 0;
#endif
    }
    if (logit) free(logit);
    *nll_out = nll / scored;
    return scored;
}

/* R2/R3a cache-restoration diagnostic (C30E_CACHE_QUAL builds only; requires
 * C30E_FIRST_DIVERGENCE capture machinery). One teacher-forced process:
 * seed = prompt[0..64), then exactly full[64] (end 65) and full[65] (end 66)
 * as ordinary S=1 steps. Modes via env C30E_CACHE_QUAL:
 *   cold_on  - prefill 64, capture pre-store, actual q36_pcache_store,
 *              capture ends 65/66.
 *   cold_off - identical to cold_on except Q36_EXEC_PROFILE (the caller
 *              stores into its own fresh cache dir the same way).
 *   warm_on  - actual q36_pcache_restore of the 64 seed; on a full hit,
 *              capture the restored state/logits with no forward at all,
 *              then the same two continuation steps (first forward is at
 *              position 64: zero prefix recomputation). On any miss the
 *              driver takes generate()'s exact miss branch --
 *              reset_recurrent() + kv_len=0 BEFORE any forward -- so the
 *              buffers a failed replay may have dirtied are never consumed.
 * Capture paths are fresh absolute env paths (PRE/POST/END65/END66); every
 * step boundary is logged as a fixed numeric C30E_CACHE_QUAL event. */
#if defined(C30E_CACHE_QUAL) && !defined(C30E_FIRST_DIVERGENCE)
#error "C30E_CACHE_QUAL requires C30E_FIRST_DIVERGENCE"
#endif
#ifdef C30E_CACHE_QUAL
static void c30e_cache_qual_event(const char *name, long a, long b) {
    fprintf(stderr, "C30E_CACHE_QUAL %s %ld %ld\n", name, a, b);
    fflush(stderr);
}
static int c30e_cache_qual_set_capture(const char *path_env, int end) {
    const char *p = getenv(path_env);
    if (!p || p[0] != '/') return 0;
    char buf[16];
    snprintf(buf, sizeof buf, "%d", end);
    if (setenv("C30E_QUAL_CAPTURE", p, 1) || setenv("C30E_QUAL_END", buf, 1)) return 0;
    return 1;
}
/* Restored-state checkpoint: the same record stream c30e_qual_state +
 * step-end logits write, but with no forward and therefore no route
 * records (the cache retains none; none are fabricated). */
static void c30e_cache_qual_capture_post_restore(Model *m, const int *ids,
                                                 const float *logit) {
    if (!logit || m->kv_len != 64 || m->kvp.len != 64) {
        c30e_cache_qual_event("post_restore_capture_refused", m->kv_len, m->kvp.len);
        exit(2);
    }
    c30e_qual_state(m, ids, 0, 64);
    c30e_qual_write(C30E_QUAL_LOGITS, 64, -1, 63, logit,
                    (size_t)m->c.vocab * sizeof(float));
    c30e_qual_finish(64);
}
static int c30e_cache_qual_run(Model *m, const int *prompt, const int *full,
                               int np, int nfull) {
    if (np != 64 || nfull != 66) {
        c30e_cache_qual_event("refused_shape", np, nfull);
        return 2;
    }
    const char *mode = getenv("C30E_CACHE_QUAL");
    const int warm = mode && !strcmp(mode, "warm_on");
    const int cold_on = mode && !strcmp(mode, "cold_on");
    const int cold_off = mode && !strcmp(mode, "cold_off");
    if (!warm && !cold_on && !cold_off) {
        c30e_cache_qual_event("refused_mode", warm ? 1 : 0, cold_on ? 1 : 0);
        return 2;
    }
    q36_exec_reset();           /* serve_start's per-request arming, once */
    m->max_t = nfull;
    ensure_kv(m);
    int restored = 0;
    if (warm) {
        float *pc_logit = NULL;
        c30e_cache_qual_event("restore_begin", m->kv_len, np);
        int pc = (g_pc_dir[0] && !m->kvp.tainted && q36_pcache_on())
                     ? q36_pcache_restore(m, prompt, np, &pc_logit)
                     : 0;
        c30e_cache_qual_event("restore_done", pc, m->kv_len);
        if (pc == np && pc_logit) {
            if (!c30e_cache_qual_set_capture("C30E_CACHE_QUAL_POST", 64)) return 2;
            c30e_cache_qual_capture_post_restore(m, prompt, pc_logit);
            c30e_cache_qual_event("post_restore_captured", m->kv_len, m->kvp.len);
            free(pc_logit);
            restored = 1;
        } else {
            free(pc_logit);
            reset_recurrent(m);
            m->kv_len = 0;
            c30e_cache_qual_event("cold_reset_after_restore_miss",
                                  m->kv_len, m->kvp.len);
        }
    }
    if (!restored) {
        reset_recurrent(m);
        m->kv_len = 0;
        if (!c30e_cache_qual_set_capture("C30E_CACHE_QUAL_PRE", 64)) return 2;
        /* Production-equivalent prefill context (cf. q36_serve_start):
           q36_prefill_active() keys on g_q36_prefill_timing, not on
           g_q36_e1_phase, so establish and clear it around the forward. */
        Q36PrefillTiming prefill_timing = {0};
        g_q36_e1_phase = E1_PHASE_PREFILL;
        g_q36_prefill_timing = &prefill_timing;
        c30e_memory_phase("prefill");
        float *logit = step(m, prompt, np, 0);
        g_q36_prefill_timing = NULL;
        c30e_memory_phase("prefill_complete");
        c30e_cache_qual_event("pre_store_captured", m->kv_len, np);
        if (cold_on || cold_off) {
            if (!(g_pc_dir[0] && np >= q36_pcache_min() && !m->kvp.tainted &&
                  q36_pcache_on())) {
                c30e_cache_qual_event("store_skipped_conditions", np, 0);
                free(logit);
                return 2;
            }
            q36_pcache_store(m, prompt, np, logit);
            c30e_cache_qual_event("store_done", np, m->kv_len);
        }
        free(logit);
    }
    g_q36_e1_phase = E1_PHASE_DECODE;
    c30e_memory_phase("decode");
    if (!c30e_cache_qual_set_capture("C30E_CACHE_QUAL_END65", 65)) return 2;
    float *l65 = step(m, &full[64], 1, 64);
    free(l65);
    c30e_cache_qual_event("end65_captured", m->kv_len, 65);
    if (!c30e_cache_qual_set_capture("C30E_CACHE_QUAL_END66", 66)) return 2;
    float *l66 = step(m, &full[65], 1, 65);
    free(l66);
    c30e_cache_qual_event("end66_captured", m->kv_len, 66);
    q36_exec_emit();
    printf("\n");
    fflush(stdout);
    q36_e1_iq2_report();
    return 0;
}
#endif

static int *read_int_array(jval *o, const char *key, int *n_out) {
    jval *a = json_get(o, key);
    if (!a || a->t != J_ARR) { fprintf(stderr, "ref.json: missing array \"%s\"\n", key); exit(1); }
    int *r = malloc(a->len * sizeof(int));
    for (int i = 0; i < a->len; i++) r[i] = (int)a->kids[i]->num;
    *n_out = a->len; return r;
}

#ifndef QWEN36_NO_MAIN

/* ===================== coli serve mode (SERVE=1) ===================== *
 * Implements the colibri gateway wire protocol so `coli chat` / `coli web` /
 * `coli serve` can drive this engine. Without it the engine is unreachable:
 * users run `coli chat`, not the binary directly.
 * Protocol (matches kimi_k3.c / inkling.c, the other non-GLM engines):
 *   engine:  \x01\x01READY\x01\x01\n
 *            STAT 0 0.00 0.0 <rss>\n
 *   gateway: SUBMIT <id> <slot> <plen> <max_tok> <temp> <top_p>\n <payload bytes>\n
 *   engine:  ACCEPT <id> <np>\n
 *            DATA <id> <n>\n <bytes>\n     (repeated per decoded chunk)
 *            DONE <id> STAT <gen> <tps> <hit%> <rss> <np> <limited>\n
 *   gateway: CANCEL <id>  (abort current turn)
 * Windows: stdout/stdin must go binary BEFORE the READY sentinel or the CRT
 * rewrites the trailing \n as \r\n and the gateway never matches it -> the
 * session hangs forever (#748). compat.h's coli_serve_binary_mode (#749)
 * carries that fix for every engine; see its comment for the full story. */

typedef struct { char id[64]; int slot, max_tok; float temp, top_p; char *payload; int plen;
                 int logprobs;   /* SUBMIT logprobs=k: 0 = canale spento (opt-in) */
                 int pin;        /* SUBMIT pin=1: fotografa lo stato dopo il prefill */
               } ServeReq;

/* An image waiting for the SUBMIT that uses it (IMAGE <id> <bytes> <grid_h>
 * <grid_w>, then the float32 patches and a newline -- the frame serve_codec.h
 * defines and the gateway already sends to qwen38). A second one before the
 * SUBMIT replaces the first, and says so. */
static struct { unsigned char *patches; unsigned long long bytes; int grid_h, grid_w, present; } g_pending_image;
static void q36_pending_image_clear(void){
    free(g_pending_image.patches);
    memset(&g_pending_image, 0, sizeof g_pending_image);
}

static int serve_read_req(ServeReq *q){
    char line[512], cmd[16], id[64];
    if(!fgets(line,sizeof(line),stdin)) return -1;
    if(sscanf(line,"%15s %63s",cmd,id)<2) return 0;
    if(!strcmp(cmd,"IMAGE")){
        /* The payload is consumed whatever happens next: left in the stream it
         * would be read as the following frame's header. A header that does not
         * say how long the payload is cannot be skipped, so it ends the session. */
        unsigned long long bytes; int gh, gw;
        if(sscanf(line,"%*s %*s %llu %d %d",&bytes,&gh,&gw)!=3 || bytes>(1ull<<30) || gh<1 || gw<1){
            printf("ERROR %s bad image header\n",id); fflush(stdout); return -1;
        }
        unsigned char *buf = malloc((size_t)bytes + 1);
        if(!buf){ printf("ERROR %s out of memory\n",id); fflush(stdout); return -1; }
        if(bytes && fread(buf,1,(size_t)bytes,stdin)!=(size_t)bytes){ free(buf); return -1; }
        int t = fgetc(stdin); if(t=='\r') t = fgetc(stdin);
        if(t!='\n'){ free(buf); return -1; }
        if(g_pending_image.present) fprintf(stderr,"[qwen36] a second image arrived before its SUBMIT; dropping the first\n");
        q36_pending_image_clear();
        g_pending_image.patches = buf; g_pending_image.bytes = bytes;
        g_pending_image.grid_h = gh; g_pending_image.grid_w = gw; g_pending_image.present = 1;
        return 0;
    }
    if(g_clef && !strcmp(cmd,"DECIDE")){
        /* DECIDE <id> <slot> <bytes>, then the record and a newline (Clef only:
         * an engine without the head never announced decide=1). As for IMAGE, a
         * header that does not say how long the payload is ends the session. */
        int dslot; unsigned long long bytes;
        if(sscanf(line,"%*s %*s %d %llu",&dslot,&bytes)!=2 || dslot<0 || bytes>(64ull<<20)){
            printf("ERROR %s BAD_FRAME\n",id); fflush(stdout); return -1;
        }
        char *payload=malloc((size_t)bytes+1);
        if(!payload){ printf("ERROR %s DECIDE_FAILED out of memory\n",id); fflush(stdout); return -1; }
        if(bytes && fread(payload,1,(size_t)bytes,stdin)!=(size_t)bytes){ free(payload); return -1; }
        int t = fgetc(stdin); if(t=='\r') t = fgetc(stdin);
        if(t!='\n'){ free(payload); return -1; }
        payload[bytes]=0;
        snprintf(q->id,sizeof(q->id),"%s",id);
        q->payload=payload; q->plen=(int)bytes; q->slot=dslot;
        return 3;
    }
    /* 4: cancelled; 5: normal stop (a lone serve reads these mid-turn). */
    if(!strcmp(cmd,"CANCEL")||!strcmp(cmd,"STOP")){
        snprintf(q->id,sizeof(q->id),"%s",id); return !strcmp(cmd,"CANCEL") ? 4 : 5;
    }
    if(strcmp(cmd,"SUBMIT")) return 0;
    int slot, plen, max_tok; float temp, top_p;
    if(sscanf(line,"%*s %*s %d %d %d %f %f",&slot,&plen,&max_tok,&temp,&top_p)!=5 ||
       plen<0||plen>(1<<24)||max_tok<0){   /* 0 = modalita jev, vedi sotto */
        printf("ERROR %s bad submit header\n",id); fflush(stdout); return 0;
    }
    q->slot = slot;
    /* Le chiavi key=value stanno dopo i campi fissi. Si riusa il parser
     * condiviso di decode_batch.h invece di scriverne un secondo: e lo stesso
     * namespace che colibri.c gia accetta, quindi i due motori non divergono.
     * Un client vecchio non manda nessuna chiave e finisce a logprobs=0. */
    q->logprobs = 0;
    q->pin = 0;
    {
        /* Stessa tecnica di coli_submit_parse: %n da l'offset dopo i campi
         * numerici, e la chiave deve essere separata da spazio (altrimenti
         * "1logprobs=5" sarebbe un campo malformato, non un opt-in). Qui i
         * campi fissi sono 6 e non 7, perche questo header non ha gbytes. */
        int base = 0;
        int sd, sp_, smt; float st, stp;
        if (sscanf(line, "%*s %*s %d %d %d %f %f%n", &sd, &sp_, &smt, &st, &stp, &base) == 5 &&
            base > 0 && (line[base] == ' ' || line[base] == '\t')) {
            /* coli_submit_ext rifiuta qualunque byte non-spazio dopo il valore,
             * e fgets lascia il '\n' in fondo: va tolto, o "logprobs=5\n" e
             * un valore con spazzatura attaccata. Si lavora su una copia per
             * non toccare la riga che il chiamante ha gia parsato. */
            char ext_buf[256];
            snprintf(ext_buf, sizeof ext_buf, "%s", line + base);
            for (char *e = ext_buf; *e; e++) if (*e == '\n' || *e == '\r') { *e = 0; break; }
            const char *tail = ext_buf;
            while (*tail == ' ' || *tail == '\t') tail++;
            if (*tail) {
                ColiSubmit ext; memset(&ext, 0, sizeof ext);
                if (coli_submit_ext(ext_buf, &ext)) { q->logprobs = ext.logprobs; q->pin = ext.pin; }
                else { printf("ERROR %s bad submit extension\n", id); fflush(stdout); return 0; }
            }
        }
    }
    /* La convalida di max_tok si chiude QUI, non sopra: 0 e legittimo solo in
     * modalita jev, e se logprobs c'e si sa solo dopo aver letto le chiavi. */
    if(max_tok < 1 && !(max_tok == 0 && q->logprobs > 0)){
        printf("ERROR %s bad submit header\n",id); fflush(stdout); return 0;
    }
    char *payload=malloc((size_t)plen+1);
    if(!payload){ printf("ERROR %s out of memory\n",id); fflush(stdout); return 0; }
    if(fread(payload,1,(size_t)plen,stdin)!=(size_t)plen){ free(payload); return -1; }
    (void)fgetc(stdin); payload[plen]=0;
    snprintf(q->id,sizeof(q->id),"%s",id);
    q->max_tok=max_tok; q->temp=temp; q->top_p=top_p;
    q->payload=payload; q->plen=plen;
    return 2;
}

/* Coda numerica di un token, formato IDENTICO a logprob_tail di colibri.c:
 * " <lp> <k> [tid tlp]*k", normalizzata in log-softmax sul vocabolario intero.
 * Due motori che scrivono lo stesso canale devono scrivere lo stesso formato,
 * altrimenti il client ne ha due da conoscere. lo==NULL da " nan 0". */

/* Un token -> un frame, con la coda numerica. Si usa SOLO quando il client ha
 * chiesto logprobs=k: quel client punteggia, non mostra testo, quindi il buffer
 * UTF-8 (che accorpa i byte di piu token in un DATA) qui sarebbe di intralcio.
 * Senza logprobs il percorso resta quello di prima, byte per byte. */
static void serve_data_lp(const char *id, const char *p, int n, const char *tail){
    printf("DATA %s %d%s\n",id,n,tail);
    if(n>0) fwrite(p,1,(size_t)n,stdout);
    fputc('\n',stdout); fflush(stdout);
}

/* Lettura del prefill (canale logprobs, opt-in). I logit alla posizione p
 * predicono il token p+1, quindi scorrendo le posizioni fresche si ottiene il
 * logprob di OGNI token del blocco, non solo dei primi k di una classifica:
 * e cio che serve a punteggiare un'opzione che non e fra le piu probabili, e
 * a punteggiarne una di piu token sommando i suoi pezzi.
 * Vive in variabili globali e non nella firma di step() perche step() e la
 * matematica: il protocollo non deve entrarci. */
static void serve_echo(const char *id, int pos, int token, const float *lo, int V, int k){
    char tail[1024]; coli_logprob_tail(tail,sizeof tail,lo,V,token,k);
    unsigned char b[256]; int n=0; decode_id_to_bytes(token,b,&n);
    printf("ECHO %s %d %d%s\n",id,n,pos,tail);
    if(n>0) fwrite(b,1,(size_t)n,stdout);
    fputc('\n',stdout); fflush(stdout);
}

static void serve_data(const char *id, const char *p, int n){
    if(n<=0) return;
    printf("DATA %s %d\n",id,n);
    fwrite(p,1,(size_t)n,stdout); fputc('\n',stdout); fflush(stdout);
}

#include "qwen36_sample.h"

/* Chat turns end on <|im_end|>, base completions on <|endoftext|>. Resolve
 * both ids from the tokenizer's added_tokens: Qwen3.6's 248320-token vocab
 * puts them at 248044+, so the old hardcoded 151645 (the 151k-vocab Qwen id)
 * silently never matched and every serve turn ran into max_tok. Q36_EOS
 * still overrides for experiments. */
static int serve_eos_ids(int *ids, int cap){
    int n=0;
    if(getenv("Q36_EOS")){ ids[n++]=atoi(getenv("Q36_EOS")); return n; }
    for(int k=0;k<g_nspecial && n<cap;k++)
        if(!strcmp(g_sp_str[k],"<|im_end|>")||!strcmp(g_sp_str[k],"<|endoftext|>")||
           !strcmp(g_sp_str[k],"<|eot|>")||!strcmp(g_sp_str[k],"<|end_of_text|>"))   /* Muse Spark's two */
            ids[n++]=g_sp_id[k];
    for(int k=0;k<g_n_model_eos && n<cap;k++){   /* the model's own (model_eos_add) */
        int seen=0; for(int e=0;e<n;e++) if(ids[e]==g_model_eos[k]) seen=1;
        if(!seen) ids[n++]=g_model_eos[k];
    }
    if(!n) ids[n++]=151645;   /* tokenizer without added_tokens: old default */
    return n;
}

/* Un CANCEL per la richiesta in corso, visto SENZA bloccare (#1332).
 *
 * Prima serve_read_req era l'unico posto che leggeva un CANCEL, e viene
 * chiamata solo fra una richiesta e l'altra: quando il comando arrivava, il
 * turno che doveva fermare era gia' finito. Il gateway intanto manda CANCEL e
 * aspetta l'ack tenendo l'ammissione dello scheduler, quindi un client che si
 * disconnette non liberava niente.
 *
 * Returns CANCEL or STOP for `id`; STOP must finish with DONE, not an error.
 * Le righe che non
 * riconosciamo si scartano, com'e' sempre stato: la regola di compatibilita'
 * del protocollo vale in tutte e due le direzioni. Un SUBMIT non puo'
 * legalmente arrivare mentre l'unico slot e' occupato; se arriva viene
 * ignorato qui e sara' la lettura normale a rifiutarlo.
 *
 * Non legge MAI se stdin non e' pronto: una getline bloccante qui fermerebbe la
 * generazione in attesa di un comando che potrebbe non arrivare mai. */
static int g_q36_mux_slots = 1;
enum { Q36_CONTROL_NONE, Q36_CONTROL_STOP, Q36_CONTROL_CANCEL };
static int serve_control_pending(const char *id){
    int control = Q36_CONTROL_NONE;
    while(coli_serve_stdin_ready()){
        char line[512], cmd[16], who[64];
        if(!fgets(line,sizeof(line),stdin)) break;
        if(sscanf(line,"%15s %63s",cmd,who)<2) continue;
        if(strcmp(who,id)) continue;
        if(!strcmp(cmd,"CANCEL")) control = Q36_CONTROL_CANCEL;
        else if(!strcmp(cmd,"STOP") && control == Q36_CONTROL_NONE) control = Q36_CONTROL_STOP;
    }
    return control;
}

static int serve_prefill_poll(void *id) {
    return serve_control_pending((const char *)id);
}

/* --- Dashboard: Brain e Profile ------------------------------------------
 * Stesse quattro righe di colibri.c/glm53.c, stessi byte: EMAP dopo READY,
 * HITS e PROF prima di DONE. Qui ogni layer e' MoE, quindi la griglia e'
 * n_layers x n_experts. La griglia distingue disco (0), cache RAM (1) e
 * VRAM CUDA/Vulkan (2). Le fasi del Profile
 * vengono dai timer che il motore ha gia' (deltanet, attention, moe, head),
 * ora accumulati sempre e riportati a schermo solo con COLI_TIMERS=1; il
 * disco e' misurato attorno a load_expert_merged su entrambi i percorsi.
 * L'attesa asincrona resta 0 per costruzione. */
static void dash_hex(const uint8_t *bytes,int n,char *hex){
    for(int b=0;b<n;b++){ hex[2*b]="0123456789abcdef"[bytes[b]>>4]; hex[2*b+1]="0123456789abcdef"[bytes[b]&15]; }
    hex[2*n]=0;
}
static void emap_emit(Model *m){
    const Cfg *c=&m->c; const int rows=c->n_layers, cols=c->n_experts;
    /* A dense model has no expert grid. "EMAP 64 0 " would be a three-field line,
     * and the gateway stops its dispatcher on a line it cannot parse (#1757). */
    if(cols==0) return;
    uint8_t *cells=calloc((size_t)rows*cols,1);
    pthread_mutex_lock(&g_pilot_mx);
    for(int i=0;i<rows;i++) for(int e=0;e<cols;e++)
        cells[(size_t)i*cols+e]=(uint8_t)(((qt_is_resident(i,e)||vkt_resident(i,e))?2:slot_indexed(m,i,e)?1:0)<<6);   /* 2 = on a CUDA/Vulkan device */
    pthread_mutex_unlock(&g_pilot_mx);
    char *hex=malloc((size_t)rows*cols*2+1); dash_hex(cells,rows*cols,hex);
    printf("EMAP %d %d %s\n",rows,cols,hex); fflush(stdout); free(hex); free(cells);
}
static void hits_emit(Model *m){
    const Cfg *c=&m->c; const int rows=c->n_layers, cols=c->n_experts, nb=(rows*cols+7)/8;
    if(cols==0) return;   /* see emap_emit */
    if(!m->ehit) ehit_mark(m,-1,-1);
    uint8_t *bm=calloc((size_t)nb,1); int bit=0;
    for(int i=0;i<rows;i++) for(int e=0;e<cols;e++,bit++)
        if(m->ehit[i][e]){ bm[bit>>3]|=(uint8_t)(1<<(bit&7)); m->ehit[i][e]=0; }
    char *hex=malloc((size_t)nb*2+1); dash_hex(bm,nb,hex);
    printf("HITS %d %d %s\n",rows,cols,hex); fflush(stdout); free(hex); free(bm);
}
static double tm_sum(int idx){ return (g_tm_dec[idx]+g_tm_pre[idx])/1e3; }   /* ms -> s */

/* The generation budget a request gets. max_tokens is a CEILING, not a
 * target (#260/#382, the rule GLM and DeepSeek V4 already apply): the prompt
 * must fit with room for one token (none for a read-only logprobs request,
 * docs/systemone.md), and the budget is then clamped to what the context can hold.
 * Returns the budget, or -1 when the PROMPT does not fit. Refusing when
 * prompt + budget exceeded the context (#1641) turned the gateway's default
 * output budget -- 8192 here, the whole default context -- into a 400 on
 * every message of `coli chat` and on every request without max_tokens. */
static int qwen36_serve_budget(int np, int max_tok, int max_ctx, int read_only){
    if (np < 1) return -1;
    int room = max_ctx - np;
    if (read_only) return room < 0 ? -1 : (max_tok < room ? max_tok : room);
    if (room < 1) return -1;
    return max_tok > room ? room : max_tok;
}

/* The counters when a request's decoding began: PROF and DONE report its share. */
typedef struct {
    double s_disk, s_attn, s_moe, s_head, t0, prefill_s;
    double tokenize_s, prefix_match_s, snapshot_restore_s, snapshot_store_s;
    double prefill_embedding_s, prefill_chunk_avg_s, prefill_chunk_max_s;
    double prefill_deltanet_s, prefill_attention_s, prefill_moe_s;
    double prefill_dn_proj_s, prefill_dn_conv_s, prefill_dn_state_norm_s, prefill_dn_out_proj_s;
    double prefill_shared_s, prefill_router_s, prefill_lm_head_s;
    double prefill_moe_hold_s, prefill_moe_mm_s, prefill_moe_act_s, prefill_moe_bytes;
    long prefill_moe_experts, prefill_moe_pairs, prefill_moe_calls;
    double first_sample_s, first_emit_after_prefill_s;
    int reused_prompt_tokens, prefill_chunk_count;
    const char *prefix_reuse_source, *prefix_reuse_miss;
    uint64_t hits, miss;
} Q36ReqClock;
/* the expert cache's hit rate over a request's decoding, for DONE (it said 0.0, and
 * tools/datapoint.py read a 0% hit rate for every qwen36 run, #2081) */
static double q36_turn_hit(const Model *m, const Q36ReqClock *c) {
    const double h = (double)(m->hits - c->hits), n = h + (double)(m->miss - c->miss);
    return n > 0 ? 100.0 * h / n : 0.0;
}

/* C20: the disk prompt cache under mux. Restore/store touch only the bound
 * slot's own Q36Seq state (the set q36_seq_swap trades), mux prefills never
 * interleave, and a failed restore dirties only the bound slot -- what the
 * `!reuse` reset rewrites, exactly the single-slot argument carried to slots.
 * The Vulkan/CUDA chains keep each conversation's state on the DEVICE while it
 * waits (q36c/cc_mux_*): a snapshot there must also fix the right slot's
 * device rows, so those chains stay single-slot until their audit. */
static int q36_pcache_ok(void) {
#ifdef COLI_VULKAN
    if (g_vk_chain) return g_q36_mux_slots == 1;
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain) return g_q36_mux_slots == 1;
#endif
    return 1;
}

/* A request's prompt into the conversation the Model holds: its tokens and image,
 * the budget, ACCEPT, the prefix reuse and the pins, the prefill and its read-out.
 * 1 with the prompt's ids and the logits after it; 0 when the request ended here,
 * its ERROR written. serve_one and serve_mux start every request here. */
static int q36_serve_start(Model *m, ServeReq *q, int **ids_out, int *np_out, float **lo_out,
                           Q36ReqClock *clk){
    int *ids=NULL, np=0;
    /* C30b is request-scoped. Multiplexed requests are excluded: their
     * workers would combine independent conversations into one trace. */
    if (g_q36_mux_slots == 1) q36_exec_reset();
    clk->snapshot_store_s = 0.0;
    double tokenize_started = now_s();
    encode_text(q->payload, &ids, &np);          /* payload is raw prompt text; qwen36 adds no BOS */
    clk->tokenize_s = now_s() - tokenize_started;
    if(g_pending_image.present){
        Cfg *vc = &m->c;
        if(!m->vis_ready){
            printf("ERROR %s this engine has no vision tower; images are not supported\n",q->id);
            fflush(stdout); q36_pending_image_clear(); free(ids); return 0;
        }
        unsigned long long want = (unsigned long long)g_pending_image.grid_h*g_pending_image.grid_w*
            vc->vis_in_ch*vc->vis_temporal*vc->vis_patch*vc->vis_patch*sizeof(float);
        if(g_pending_image.bytes!=want){
            printf("ERROR %s BAD_IMAGE bytes=%llu expected=%llu\n",q->id,g_pending_image.bytes,want);
            fflush(stdout); q36_pending_image_clear(); free(ids); return 0;
        }
        if(q36_vision_attach(m,(const float*)g_pending_image.patches,g_pending_image.grid_h,
                             g_pending_image.grid_w,ids,np)<0){
            printf("ERROR %s BAD_IMAGE the prompt and the grid disagree\n",q->id);
            fflush(stdout); q36_pending_image_clear(); free(ids); return 0;
        }
        q36_pending_image_clear();
    }
    int max_ctx = qwen36_max_ctx();
    int budget = qwen36_serve_budget(np, q->max_tok, max_ctx, q->logprobs > 0);
    if(budget < 0){
        printf("ERROR %s CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d\n",q->id,np,q->max_tok,max_ctx);
        fflush(stdout); free(ids); return 0;
    }
    if(budget < q->max_tok){
        fprintf(stderr,"[serve] max_tokens %d clamped to %d (context %d - prompt %d); raise Q36_MAXT for longer answers\n",
                q->max_tok, budget, max_ctx, np);
        q->max_tok = budget;
    }
    printf("ACCEPT %s %d\n",q->id,np); fflush(stdout);
    m->max_t = np + q->max_tok;
    /* Grow the cache BEFORE deciding, so the decision sees the state that will
     * actually be there: ensure_kv preserves both the rows and the record. */
    ensure_kv(m);
    /* A chat client resends the whole transcript every turn. If this prompt
     * begins with the ids the current state was built from, that state already
     * IS the state at those positions: prefill only the tail. Either the reused
     * positions are token-identical or nothing is reused -- there is no partial
     * case, because nothing here can rewind a state. COLI_KV_PREFIX=0 turns it
     * off for an A/B; COLI_PREFIX_LOG=1 reports the decision and its reason,
     * because "it did not get faster" is otherwise indistinguishable from
     * "reuse is not wired up". */
    double prefix_match_started = now_s();
    int reuse = kv_prefix_off() ? 0 : kv_prefix_reuse(&m->kvp, ids, np);
    const char *reuse_source = reuse ? "live_state" : "none";
    const char *reuse_miss = NULL;
    if (!reuse) {
        if (kv_prefix_off()) reuse_miss = "disabled";
        else if (m->kvp.tainted) reuse_miss = "tainted_state";
        else if (m->kvp.len <= 0 || !m->kvp.fed) reuse_miss = "no_live_state";
        else if (m->kvp.len >= np) reuse_miss = "prompt_not_longer";
        else if (memcmp(m->kvp.fed, ids, (size_t)m->kvp.len * sizeof(int)) != 0)
            reuse_miss = "divergent_prefix";
        else reuse_miss = "state_not_reusable";
    }
    /* the sliding layers' rings must still hold the window before the first fresh token */
    if (reuse && !q36_ring_holds(m->ring_pos, m->kv_ring, reuse - m->c.window + 1, reuse)) {
        reuse = 0;
        reuse_source = "none";
        reuse_miss = "ring_window_unavailable";
    }
    clk->prefix_match_s = now_s() - prefix_match_started;
    if (getenv("COLI_PREFIX_LOG")) {
        if (reuse)
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens (%.0f%%)\n",
                    reuse, np, 100.0 * reuse / np);
        else
            fprintf(stderr, "[PREFIX] no reuse: held=%d cap=%d prompt=%d%s%s\n",
                    m->kvp.len, m->kvp.cap, np, m->kvp.tainted ? " tainted" : "",
                    (m->kvp.len > 0 && m->kvp.len < np) ? " (diverged)" : "");
        if (!reuse) kv_prefix_miss_log(&m->kvp, ids, np, decode_id_to_bytes);
        fflush(stderr);
    }
    /* Con la lettura accesa il riuso arretra di un token: il predittore del
     * primo token fresco deve ricadere nel blocco che ricalcoliamo, altrimenti
     * quel token resta senza logprob ed e proprio quello che al chiamante
     * serve (il primo token dell'opzione). Costa una posizione. */
    /* La fotografia si prova SEMPRE, non solo quando il riuso vivo fallisce.
     * Altrimenti la prima opzione (che trova ancora lo stato del prompt e
     * quindi passa dal riuso normale) resterebbe senza i logit salvati, e il
     * suo primo token senza logprob: proprio il token che serve. Rimetterla
     * quando lo stato e gia quello costa una memcpy, non un prefill. */
    g_pin_use_logit = 0;
    double snapshot_restore_started = now_s();
    {
        int pinned = pin_restore(m, ids, np);
        if (pinned) {
            reuse = pinned;
            reuse_source = "pin_snapshot";
            reuse_miss = NULL;
            g_pin_use_logit = 1;
        }
    }
    g_echo_k = q->logprobs; g_echo_id = q->id;
    /* The read-out promises a frame for EVERY prompt position, starting at 0. A live
     * prefix is not recomputed, so its positions would carry no frame at all -- the hole
     * the gateway refuses by name (engine_pinned_prefix_not_echoed) rather than serving
     * logprobs shifted by a token. A request that asked for the channel therefore never
     * resumes one: it is a scoring request, not a chat turn, and it pays a full prefill.
     * The pin path above is untouched -- a photograph carries the logits for the position
     * that follows it, so it still resumes. */
    if (g_echo_k > 0 && !g_pin_use_logit) {
        reuse = 0;
        reuse_source = "none";
        reuse_miss = "logprobs_requires_full_prompt";
    }
    /* The disk prompt cache: no live record and no pin took this request, so
     * check whether one of the saved snapshots holds the state of a prefix of
     * these ids -- including the FULL prompt, in which case the snapshot's
     * logits row lets the exact repeat resume with zero prefill. A v1
     * optimisation like every other fast path here: on failure the request
     * pays the full prefill it was always going to. */
    float *pc_logit = NULL;   /* full-length restore: the first fresh token's predictor */
    if (!reuse && g_pc_dir[0] && g_echo_k == 0 && !q->pin && !m->kvp.tainted &&
        q36_pcache_on() && q36_pcache_ok()) {
        int pr = q36_pcache_restore(m, ids, np, &pc_logit);
        if (pr > 0) {
            reuse = pr;   /* the state is the ids[0..pr)'s: the reset below is skipped */
            reuse_source = "disk_snapshot";
            reuse_miss = NULL;
        } else if (!strcmp(reuse_miss, "no_live_state") ||
                   !strcmp(reuse_miss, "state_not_reusable")) {
            /* The live-state analysis had nothing to say about WHY (no state
             * at all, or an unusable one): the disk lookup ran and failed, so
             * that is the reportable reason. Informative live misses
             * (prompt_not_longer, divergent_prefix, tainted_state, ...) stand,
             * instead of being masked by this branch. */
            reuse_miss = "no_matching_disk_snapshot";
        }
    }
    clk->snapshot_restore_s = now_s() - snapshot_restore_started;
    if (!reuse) {
        q36_park(m, np, q->max_tok);   /* a short request keeps the conversation (q36_unpark) */
        reset_recurrent(m); m->kv_len = 0;
    }
    /* Per-REQUEST state, not per-process: without this the server keeps the
     * first request's prefill flag and expert-collection set forever, so
     * COLIBRI_RESIDENT=1 collects on request #1 and never again, and the
     * router EMA carries one conversation's history into the next. */
    m->first_step = 1;
    if (m->seen) memset(m->seen, 0, (size_t)m->c.n_layers * m->c.n_experts);
    if (m->momentum_logits)
        memset(m->momentum_logits, 0,
               (size_t)m->c.n_layers * m->c.n_experts * sizeof(float));
    /* `reuse` is the ABSOLUTE position of the first fresh token: attention and
     * the KV rows are position-indexed, so this has to be the real offset. */
    /* Keep all fresh rows in one pass through each layer, without adding
     * row-chunk traversals over streamed experts when the cache is small.
     * The CPU's layers poll between two layers (the device's matrices and the
     * expert tier hold no state of the prompt), the Vulkan and CUDA chains
     * between two prompt chunks (#2290: a client gone mid-prompt freed its slot
     * only once the whole prompt was read). The multiplexed loop exclusively
     * owns its command stream. */
    int interruptible = g_q36_mux_slots == 1 && q->logprobs == 0
                       && !getenv("DUMP_LAYERS") && !m->vis_rows
                       && !qq_active();
    Q36StepControl control = {serve_prefill_poll, q->id, Q36_CONTROL_NONE};
    int prefill_control = g_q36_mux_slots == 1 ? serve_control_pending(q->id) : Q36_CONTROL_NONE;
    float *lo = NULL;
    if (reuse == np) {   /* full disk resume: nothing left to prefill */
        lo = pc_logit;   /* the snapshot's logits row predicts the first fresh token */
        pc_logit = NULL;
    }
    double prefill_started = now_s();
    double prefill_tm_start[6];
    double dn_pre_sub_start[4];
    Q36PrefillTiming prefill_timing = {0};
    double mp_hold0 = g_mp_hold, mp_mm0 = g_mp_mm, mp_act0 = g_mp_act, mp_bytes0 = g_mp_bytes;
    long mp_experts0 = g_mp_experts, mp_pairs0 = g_mp_pairs, mp_calls0 = g_mp_calls;
    memcpy(prefill_tm_start, g_tm_pre, sizeof prefill_tm_start);
    memcpy(dn_pre_sub_start, g_dn_pre_sub, sizeof dn_pre_sub_start);
    g_q36_e1_phase = E1_PHASE_PREFILL;
    g_q36_prefill_timing = &prefill_timing;
    if (!prefill_control && reuse < np) {
        lo = step_ex_control(m, ids + reuse, np - reuse, reuse, 1,
                             interruptible ? &control : NULL);
        prefill_control = control.result;
    }
    g_q36_prefill_timing = NULL;
    double prefill_s = now_s() - prefill_started;
    clk->prefill_deltanet_s = (g_tm_pre[0] - prefill_tm_start[0]) / 1000.0;
    clk->prefill_attention_s = (g_tm_pre[1] - prefill_tm_start[1]) / 1000.0;
    clk->prefill_moe_s = (g_tm_pre[2] - prefill_tm_start[2]) / 1000.0;
    clk->prefill_dn_proj_s = (g_dn_pre_sub[0] - dn_pre_sub_start[0]) / 1000.0;
    clk->prefill_dn_conv_s = (g_dn_pre_sub[1] - dn_pre_sub_start[1]) / 1000.0;
    clk->prefill_dn_state_norm_s = (g_dn_pre_sub[2] - dn_pre_sub_start[2]) / 1000.0;
    clk->prefill_dn_out_proj_s = (g_dn_pre_sub[3] - dn_pre_sub_start[3]) / 1000.0;
    clk->prefill_shared_s = (g_tm_pre[3] - prefill_tm_start[3]) / 1000.0;
    clk->prefill_router_s = (g_tm_pre[4] - prefill_tm_start[4]) / 1000.0;
    clk->prefill_lm_head_s = (g_tm_pre[5] - prefill_tm_start[5]) / 1000.0;
    if (tm_on())
        fprintf(stderr,"[timers] request prefill dn-sub: proj %.1f | conv %.1f | state+norm %.1f | out_proj %.1f ms\n",
                g_dn_pre_sub[0]-dn_pre_sub_start[0],g_dn_pre_sub[1]-dn_pre_sub_start[1],
                g_dn_pre_sub[2]-dn_pre_sub_start[2],g_dn_pre_sub[3]-dn_pre_sub_start[3]);
    clk->prefill_moe_hold_s = (g_mp_hold - mp_hold0) / 1000.0;
    clk->prefill_moe_mm_s = (g_mp_mm - mp_mm0) / 1000.0;
    clk->prefill_moe_act_s = (g_mp_act - mp_act0) / 1000.0;
    clk->prefill_moe_bytes = g_mp_bytes - mp_bytes0;
    clk->prefill_moe_experts = g_mp_experts - mp_experts0;
    clk->prefill_moe_pairs = g_mp_pairs - mp_pairs0;
    clk->prefill_moe_calls = g_mp_calls - mp_calls0;
    /* Also honor a control arriving during the final projection before DATA.
     * In that case the fully completed prefix is still safe to reuse. */
    if(g_q36_mux_slots == 1 && !prefill_control) prefill_control = serve_control_pending(q->id);
    if(prefill_control){
        free(lo);
        g_echo_k = 0; g_echo_id = NULL;
        if(prefill_control == Q36_CONTROL_CANCEL) printf("ERROR %s CANCELLED\n",q->id);
        else printf("DONE %s STAT 0 0.000 0.0 %.2f %d 0\n",q->id,rss_gb(),np);
        fflush(stdout);
        free(ids);
        return 0;
    }
    qt_stats_mark();
    if (q->pin) pin_save(m, ids, np, lo);
    /* The disk prompt cache's store end: this prompt's state photograph, no
     * pin asked for one and the prompt is long enough to be worth a file.
     * After a pc-restored turn the tail's prefill has brought the state to
     * ids[0..np) again, so a deeper file for the same conversation gets
     * written here too. */
    if (g_pc_dir[0] && !q->pin && g_echo_k == 0 && !m->kvp.tainted &&
        np >= q36_pcache_min() && q36_pcache_on() && q36_pcache_ok()) {
        double snapshot_store_started = now_s();
        q36_pcache_store(m, ids, np, lo);
        clk->snapshot_store_s = now_s() - snapshot_store_started;
    }
    clk->s_disk=m->t_disk; clk->s_attn=tm_sum(0)+tm_sum(1); clk->s_moe=tm_sum(2); clk->s_head=tm_sum(5);
    clk->hits=m->hits; clk->miss=m->miss;
    clk->prefill_s=prefill_s; clk->reused_prompt_tokens=reuse;
    clk->prefill_embedding_s=prefill_timing.embedding_s;
    clk->prefill_chunk_count=prefill_timing.chunk_count;
    clk->prefill_chunk_avg_s=prefill_timing.chunk_count
        ? prefill_timing.chunk_total_s / prefill_timing.chunk_count : 0.0;
    clk->prefill_chunk_max_s=prefill_timing.chunk_max_s;
    clk->prefix_reuse_source=reuse_source; clk->prefix_reuse_miss=reuse_miss;
    clk->t0=now_s();
    g_echo_k = 0; g_echo_id = NULL;   /* la lettura riguarda il prefill, non la decodifica */
    g_q36_mtp.voc_reuse = reuse;
    *ids_out=ids; *np_out=np; *lo_out=lo;
    return 1;
}

static void serve_one_turn(Model *m, ServeReq *q){
    double req_dec_start[6], req_dn_start[4];
    long req_dec_tokens_start = g_tm_dec_tokens;
    double req_step_start = g_tm_step, req_xf_load_start = g_xf_load,
           req_xf_run_start = g_xf_run;
    memcpy(req_dec_start, g_tm_dec, sizeof req_dec_start);
    memcpy(req_dn_start, g_dn_sub, sizeof req_dn_start);
    int *ids=NULL, np=0; float *lo=NULL; Q36ReqClock clk;
    if(!q36_serve_start(m,q,&ids,&np,&lo,&clk)) return;
    clk.first_sample_s=-1.0; clk.first_emit_after_prefill_s=-1.0;
    int gen=0, limited=1, forwards=1;   /* il prefill e' il primo forward */
    const double s_disk=clk.s_disk, s_attn=clk.s_attn, s_moe=clk.s_moe, s_head=clk.s_head;
    int eos_ids[Q36_MAX_EOS + 4]; int n_eos=serve_eos_ids(eos_ids,Q36_MAX_EOS + 4);
    double t0=clk.t0;
    unsigned char sbuf[16]; int sbn=0;
    Q36Spec spec; q36_spec_begin(m, &spec, ids, np);   /* COLI_LOOKUP=1: drafts, every token still sampled from the exact logits */
    for(int s=0;s<q->max_tok;s++){
        double sample_started=now_s();
        int tk = serve_sample(lo, m->c.vocab, q->temp, q->top_p);
        if(gen==0) clk.first_sample_s=now_s()-sample_started;
        /* La coda si calcola PRIMA della free: dopo, lo non c'e piu. */
        char lptail[1024]; lptail[0]=0;
        if(q->logprobs>0) coli_logprob_tail(lptail,sizeof lptail,lo,m->c.vocab,tk,q->logprobs);
        free(lo); lo=NULL;
        int is_eos=0; for(int e=0;e<n_eos;e++) if(tk==eos_ids[e]) is_eos=1;
        if(is_eos){ limited=0; break; }
        unsigned char tmp[256]; int tn=0; decode_id_to_bytes(tk, tmp, &tn);
        if(q->logprobs>0){
            if(tn>0 && clk.first_emit_after_prefill_s<0)
                clk.first_emit_after_prefill_s=now_s()-clk.t0;
            serve_data_lp(q->id,(char*)tmp,tn,lptail);
        } else {
            unsigned char chunk[256]; int cn=0; utf8_drain(sbuf,&sbn,tmp,tn,chunk,&cn);
            if(cn>0){
                if(clk.first_emit_after_prefill_s<0) clk.first_emit_after_prefill_s=now_s()-clk.t0;
                serve_data(q->id,(char*)chunk,cn);
            }
        }
        gen++;
        /* #1332: una guardata a stdin per token. Il costo e' una select con
         * timeout zero; il guadagno e' che il gateway smette di aspettare un
         * turno che nessuno vuole piu'. */
        int control = serve_control_pending(q->id);
        if(control == Q36_CONTROL_STOP){ limited=0; break; }
        if(control == Q36_CONTROL_CANCEL){
            free(lo); lo=NULL;
            q36_spec_end(m, &spec); q36_spec_free(&spec);   /* the state of the tokens fed, drafts undone */
            if(sbn>0) serve_data(q->id,(char*)sbuf,sbn);
            printf("ERROR %s CANCELLED\n",q->id); fflush(stdout);
            free(ids);
            return;
        }
        /* The next logits are not needed after the final requested token.
         * serve_one() resets the recurrent/KV state for every request, so
         * stepping here would only run a full discarded decode pass. */
        if(s == q->max_tok - 1) break;
        lo = q36_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);
    }
    q36_spec_end(m, &spec);
    forwards += (int)spec.forwards;
    if(sbn>0) {
        if(clk.first_emit_after_prefill_s<0) clk.first_emit_after_prefill_s=now_s()-clk.t0;
        serve_data(q->id,(char*)sbuf,sbn);   /* flush trailing partial UTF-8 */
    }
    free(lo); free(ids);
    double dt=now_s()-t0;
    hits_emit(m);
    if (tm_on()) {
        fprintf(stderr, "[timers] request decode: %ld engine tokens",
                g_tm_dec_tokens - req_dec_tokens_start);
        for (int i = 0; i < 6; i++)
            fprintf(stderr, " %s=%.1fms",
                    (const char *[]){"dn", "attn", "moe", "shared", "router", "head"}[i],
                    g_tm_dec[i] - req_dec_start[i]);
        fprintf(stderr, " step=%.1fms expert_fetch=%.1fms expert_compute=%.1fms\n",
                g_tm_step - req_step_start, g_xf_load - req_xf_load_start,
                g_xf_run - req_xf_run_start);
        fprintf(stderr, "[timers] request decode dn-sub: proj %.1f | conv %.1f | l2n+rec %.1f | norm+out %.1f ms\n",
                g_dn_sub[0]-req_dn_start[0], g_dn_sub[1]-req_dn_start[1],
                g_dn_sub[2]-req_dn_start[2], g_dn_sub[3]-req_dn_start[3]);
    }
    {
        double disk=m->t_disk-s_disk, moe=tm_sum(2)-s_moe;
        /* microsecond resolution: a tiny-fixture turn on a fast runner is under
         * a millisecond, and at %.3f every phase (and the wall) printed 0.000,
         * which the dashboard tests read as "not measured" (dev CI, 2026-09-14) */
        printf("PROF %.6f %d %d %.6f %.6f %.6f %.6f %.6f %llu\n", dt, np, gen,
               disk, 0.0, moe>disk?moe-disk:0.0, tm_sum(0)+tm_sum(1)-s_attn, tm_sum(5)-s_head,
               (unsigned long long)forwards);   /* contati, non dedotti: l'ultimo token non ne fa uno */
        fflush(stdout);
    }
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d prefill_s=%.6f reused_prompt_tokens=%d"
           " tokenize_s=%.6f prefix_match_s=%.6f snapshot_restore_s=%.6f snapshot_store_s=%.6f"
           " prefill_embedding_s=%.6f prefill_chunk_count=%d prefill_chunk_avg_s=%.6f"
           " prefill_chunk_max_s=%.6f"
           " prefill_deltanet_s=%.6f prefill_attention_s=%.6f prefill_moe_s=%.6f"
           " prefill_shared_s=%.6f prefill_router_s=%.6f prefill_lm_head_s=%.6f"
           " prefix_reuse_source=%s",
           q->id,gen,
           dt>0?gen/dt:0.0,q36_turn_hit(m,&clk),rss_gb(),np,limited,
           clk.prefill_s,clk.reused_prompt_tokens,
           clk.tokenize_s,clk.prefix_match_s,clk.snapshot_restore_s,clk.snapshot_store_s,
           clk.prefill_embedding_s,clk.prefill_chunk_count,clk.prefill_chunk_avg_s,
           clk.prefill_chunk_max_s,
           clk.prefill_deltanet_s,clk.prefill_attention_s,clk.prefill_moe_s,
           clk.prefill_shared_s,clk.prefill_router_s,clk.prefill_lm_head_s,
           clk.prefix_reuse_source ? clk.prefix_reuse_source : "none");
    if (clk.prefix_reuse_miss)
        printf(" prefix_reuse_miss=%s", clk.prefix_reuse_miss);
    if (q36_moe_prof())
        printf(" prefill_moe_hold_s=%.6f prefill_moe_mm_s=%.6f prefill_moe_act_s=%.6f"
               " prefill_moe_bytes=%.0f prefill_moe_experts=%ld prefill_moe_pairs=%ld"
               " prefill_moe_calls=%ld",
               clk.prefill_moe_hold_s, clk.prefill_moe_mm_s, clk.prefill_moe_act_s,
                clk.prefill_moe_bytes, clk.prefill_moe_experts, clk.prefill_moe_pairs,
                clk.prefill_moe_calls);
    if (tm_on()) {
        printf(" prefill_dn_proj_s=%.6f prefill_dn_conv_s=%.6f"
               " prefill_dn_state_norm_s=%.6f prefill_dn_out_proj_s=%.6f",
               clk.prefill_dn_proj_s, clk.prefill_dn_conv_s,
               clk.prefill_dn_state_norm_s, clk.prefill_dn_out_proj_s);
        printf(" decode_engine_tokens=%ld"
               " decode_deltanet_s=%.6f decode_attention_s=%.6f decode_moe_s=%.6f"
               " decode_shared_s=%.6f decode_router_s=%.6f decode_head_s=%.6f"
               " decode_step_s=%.6f decode_expert_fetch_s=%.6f decode_expert_compute_s=%.6f"
               " decode_dn_proj_s=%.6f decode_dn_conv_s=%.6f"
               " decode_dn_recur_norm_s=%.6f decode_dn_norm_out_s=%.6f",
               g_tm_dec_tokens - req_dec_tokens_start,
               (g_tm_dec[0] - req_dec_start[0]) / 1000.0,
               (g_tm_dec[1] - req_dec_start[1]) / 1000.0,
               (g_tm_dec[2] - req_dec_start[2]) / 1000.0,
               (g_tm_dec[3] - req_dec_start[3]) / 1000.0,
               (g_tm_dec[4] - req_dec_start[4]) / 1000.0,
               (g_tm_dec[5] - req_dec_start[5]) / 1000.0,
               (g_tm_step - req_step_start) / 1000.0,
               (g_xf_load - req_xf_load_start) / 1000.0,
               (g_xf_run - req_xf_run_start) / 1000.0,
               (g_dn_sub[0] - req_dn_start[0]) / 1000.0,
               (g_dn_sub[1] - req_dn_start[1]) / 1000.0,
               (g_dn_sub[2] - req_dn_start[2]) / 1000.0,
               (g_dn_sub[3] - req_dn_start[3]) / 1000.0);
    }
    if (clk.first_sample_s >= 0)
        printf(" first_sample_s=%.6f", clk.first_sample_s);
    if (clk.first_emit_after_prefill_s >= 0)
        printf(" first_emit_after_prefill_s=%.6f", clk.first_emit_after_prefill_s);
    q36_exec_emit();
    /* stderr only; live serve_loop does not reach the CLI end-of-run report. */
    q36_e1_iq2_report();
    putchar('\n');
    fflush(stdout);
    {char scope[96]; snprintf(scope, sizeof scope, "turn %s", q->id); q36_spec_report(&spec, scope);}
    q36_spec_free(&spec);
#ifdef COLI_CUDA
    q36cc_report(m);
#endif
#ifdef COLI_VULKAN
    vk_report();   /* stderr: the wire protocol on stdout is untouched */
    q36c_report(m);
    vk_tier_turn(m, "turn");
#endif
}
/* one request on its own; a conversation it parked comes back when its turn ends */
static void serve_one(Model *m, ServeReq *q){
    serve_one_turn(m, q);
    q36_unpark(m);
}

/* ======================= Clef: DECIDE on the same engine ======================= *
 * Cloudflare's Clef (docs/clef.md) is Qwen3.8-27B post-trained with a joint schema
 * head: a container converted from it carries joint_head_config.json and
 * joint_head.safetensors next to its shards (tools/convert_qwen36.py copies them).
 * With them the engine still chats, and also answers DECIDE: the record is
 * rendered the way the reference renders it (clef_head.h), the backbone reads it
 * in one prefill, and the head scores every option from the final-normed hidden
 * state of every position. Without the two files none of this runs: g_clef stays
 * 0, CAPS says what it always said, and a DECIDE frame is not even parsed. */
#include "clef_head.h"

static ClefHead g_clef_head;
static int g_clef_max_len = CLEF_MAX_LENGTH;

static int q36_has_clef_head(const char *snap){
    char a[2048], b[2048];
    snprintf(a, sizeof a, "%s/joint_head_config.json", snap);
    snprintf(b, sizeof b, "%s/joint_head.safetensors", snap);
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int both = fa && fb;
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return both;
}

/* A tensor of joint_head.safetensors (st_init indexed it with the shards) as f32. */
static float *q36_clef_tensor(void *ctx, const char *name, int64_t numel){
    Model *m = (Model *)ctx;
    st_tensor *t = st_find(&m->S, name);
    if (!t || t->numel != numel || t->dtype > 2) return NULL;   /* BF16, F16, F32 */
    float *p = (float *)malloc((size_t)numel * sizeof(float));
    if (!p) return NULL;
    st_read_f32(&m->S, name, p, 0);
    return p;
}

/* The LM head's row for a token, at the precision on disk: the lexical option
 * vectors average them, and the dense copy the engine multiplies with may be
 * int8 or int4. */
static int q36_clef_lm_row(void *ctx, int id, float *out){
    Model *m = (Model *)ctx;
    int D = m->c.hidden;
    if (id < 0 || id >= m->c.vocab) return 0;
    if (m->lm_head.w) { memcpy(out, m->lm_head.w + (int64_t)id * D, (size_t)D * sizeof(float)); return 1; }
    if (m->lm_head.h) { f16_to_f32_bulk(m->lm_head.h + (int64_t)id * D, out, D); return 1; }
    char rn[QW_DENSE_NAME_MAX];
    st_tensor *t = st_find(&m->S, dense_resolve(m, "lm_head.weight", rn, sizeof rn));
    if (!t || t->numel != (int64_t)m->c.vocab * D || t->dtype > 2) return 0;
    int esz = st_dtype_esz(t->dtype);
    uint16_t *raw = (uint16_t *)malloc((size_t)D * esz);
    if (!raw) return 0;
    st_read_range_raw_cap(&m->S, t->fd, t->off + (int64_t)id * D * esz, (int64_t)D * esz,
                          raw, (int64_t)D * esz, 0, "clef lm_head row");
    if (t->dtype == 0) bf16_to_f32_bulk(raw, out, D);
    else if (t->dtype == 1) f16_to_f32_bulk(raw, out, D);
    else memcpy(out, raw, (size_t)D * sizeof(float));
    free(raw);
    return 1;
}

static int q36_clef_encode(void *ctx, const char *text, int **ids, int *count){
    (void)ctx;
    encode_text(text, ids, count);
    return 1;
}

/* joint_head_config.json -> the head's shape, checked against the backbone, then
 * every tensor. A broken head is a refusal at load, never a chat model that
 * quietly cannot decide. */
static void q36_clef_load(Model *m, const char *snap){
    char path[2048];
    snprintf(path, sizeof path, "%s/joint_head_config.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > (1L << 20)) { fprintf(stderr, "[clef] %s: empty or larger than 1 MB\n", path); exit(1); }
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "[clef] cannot read %s\n", path); exit(1); }
    buf[n] = 0; fclose(f);
    jval *cfg = json_parse_checked(buf);
    free(buf);
    if (!cfg || cfg->t != J_OBJ) { fprintf(stderr, "[clef] %s is not a JSON object\n", path); exit(1); }
    ClefHead *h = &g_clef_head;
    memset(h, 0, sizeof(*h));
    #define CLEF_KEY(key, field, lo, hi) do { jval *v = json_get(cfg, key); \
        if (!v || v->t != J_NUM || v->num != floor(v->num) || v->num < (lo) || v->num > (hi)) { \
            fprintf(stderr, "[clef] %s: \"%s\" missing or outside %d..%d -- refusing\n", path, key, lo, hi); exit(1); } \
        h->field = (int)v->num; } while (0)
    CLEF_KEY("hidden_size", hidden, 1, 65536);
    CLEF_KEY("width", width, 1, 16384);
    CLEF_KEY("routing_layers", routing_layers, 0, 64);
    CLEF_KEY("layers", layers, 0, 64);
    CLEF_KEY("heads", heads, 1, 256);
    CLEF_KEY("feedforward", feedforward, 1, 65536);
    #undef CLEF_KEY
    json_free(cfg);
    if (h->hidden != m->c.hidden || h->width % h->heads) {
        fprintf(stderr, "[clef] head hidden_size %d / width %d / heads %d do not fit a %d-wide backbone -- refusing\n",
                h->hidden, h->width, h->heads, m->c.hidden);
        exit(1);
    }
    char err[256];
    if (!clef_head_load(h, m, q36_clef_tensor, err, sizeof err)) {
        fprintf(stderr, "[clef] joint_head.safetensors: %s -- refusing\n", err);
        exit(1);
    }
    const char *e = getenv("COLI_CLEF_MAX_LEN");
    if (e && *e) {
        g_clef_max_len = atoi(e);
        if (g_clef_max_len < 1) { fprintf(stderr, "[clef] COLI_CLEF_MAX_LEN must be positive\n"); exit(1); }
    }
    g_clef = 1;
    if (g_clef_max_len > g_q36_default_ctx) g_q36_default_ctx = g_clef_max_len;
    fprintf(stderr, "[clef] decision head: %d routing + %d decoder layers, width %d, %d heads; "
            "a record reads up to %d tokens (the engine's context is %d)\n",
            h->routing_layers, h->layers, h->width, h->heads, g_clef_max_len, qwen36_max_ctx());
}

/* One record: rendered, one prefill that keeps every position's hidden state,
 * the head, a softmax per question. `keep` (the --records test mode) leaves the
 * rendered input in *last for the caller to print. */
static int q36_clef_decide(Model *m, const DecideRecord *rec, DecideAnswer *answers, int *input_tokens,
                           ClefInput *last, char *err, size_t cap){
    Cfg *c = &m->c;
    ClefInput in;
    if (!clef_render(rec, q36_clef_encode, NULL, g_clef_max_len, &in, err, cap)) return 0;
    int max_ctx = qwen36_max_ctx();
    if (in.n > max_ctx) {
        int n = in.n;
        clef_input_free(&in);
        return decide_fail(err, cap, "record: %d tokens do not fit this engine's context of %d, "
                           "set by Q36_MAXT (Clef itself reads up to %d; unset, the context is that)",
                           n, max_ctx, g_clef_max_len);
    }
    float *hidden = (float *)malloc((size_t)in.n * c->hidden * sizeof(float));
    double **logits = (double **)calloc((size_t)in.n_q, sizeof(double *));
    int ok = hidden && logits;
    for (int q = 0; ok && q < in.n_q; q++) ok = (logits[q] = (double *)calloc((size_t)in.q[q].n, sizeof(double))) != NULL;
    if (!ok) snprintf(err, cap, "out of memory for %d positions", in.n);
    if (ok) {
        /* a decision reads from position 0, with no picture and no reuse: the
         * attention rows and the recurrence it leaves behind are recorded in kvp
         * by step(), so the next chat turn or snapshot checks them as usual */
        q36_vision_detach(m);
        m->max_t = in.n;
        ensure_kv(m);
        reset_recurrent(m);
        m->kv_len = 0;
        m->first_step = 1;
        if (m->seen) memset(m->seen, 0, (size_t)c->n_layers * c->n_experts);
        if (m->momentum_logits) memset(m->momentum_logits, 0, (size_t)c->n_layers * c->n_experts * sizeof(float));
        g_hidden_sink = hidden;
#ifdef COLI_VULKAN
        double tb = decide_now_ms();
#endif
        float *lo = step(m, in.ids, in.n, 0);
        g_hidden_sink = NULL;
        free(lo);
#ifdef COLI_VULKAN
        double th = decide_now_ms();
#endif
        ok = clef_head_forward(&g_clef_head, hidden, &in, q36_clef_lm_row, m, logits, err, cap);
#ifdef COLI_VULKAN
        /* where a decision's time goes, for the device's measurements (docs/vulkan.md) */
        fprintf(stderr, "[clef] %d tokens: backbone %.1f ms, head %.1f ms\n", in.n, th - tb, decide_now_ms() - th);
#endif
    }
    for (int q = 0; ok && q < in.n_q; q++) {
        ok = clef_answer(&in.q[q], logits[q], &answers[q]);
        answers[q].tokens = in.n;
        answers[q].state_tokens = in.state_tokens;
        answers[q].state_dropped = in.state_tokens - in.state_used;
        if (!ok) snprintf(err, cap, "out of memory");
    }
    if (logits) for (int q = 0; q < in.n_q; q++) free(logits[q]);
    free(logits); free(hidden);
    *input_tokens = in.n;
    if (ok && last) *last = in;
    else clef_input_free(&in);
    return ok;
}

/* DECIDE <id>: DECISION + DONE, or ERROR <id> DECIDE_INVALID|DECIDE_FAILED. */
static void clef_serve_one(Model *m, ServeReq *q){
    char reason[1024] = "";
    DecideRecord rec;
    if (!decide_record_parse(q->payload, &rec, reason, sizeof reason)) {
        decide_write_refusal(stdout, q->id, "DECIDE_INVALID", reason);
        return;
    }
    DecideAnswer *answers = (DecideAnswer *)calloc((size_t)rec.n_questions, sizeof(DecideAnswer));
    int tokens = 0;
    double started = decide_now_ms();
    int ok = answers && q36_clef_decide(m, &rec, answers, &tokens, NULL, reason, sizeof reason);
    double elapsed = decide_now_ms() - started;
    if (!ok) {
        if (!answers) snprintf(reason, sizeof reason, "out of memory");
        decide_write_refusal(stdout, q->id, decide_is_request_error(reason) ? "DECIDE_INVALID" : "DECIDE_FAILED",
                             reason);
    } else {
        size_t length = 0;
        char *json = decide_answers_json(&rec, answers, tokens, elapsed, &length);
        if (!json) coli_serve_write_error(stdout, q->id, "DECIDE_FAILED out of memory");
        else {
            ColiServeDone done = {0, elapsed > 0 ? tokens / (elapsed / 1e3) : 0.0, 0.0, rss_gb(), tokens, 0};
            coli_serve_write_decision(stdout, q->id, json, length);
            coli_serve_write_done(stdout, q->id, &done);
            free(json);
        }
    }
    fprintf(stderr, "[clef] DECIDE %s: %d question(s), %d tokens, %.1f ms\n", q->id, rec.n_questions, tokens, elapsed);
#ifdef COLI_CUDA
    q36cc_report(m);
#endif
#ifdef COLI_VULKAN
    vk_report();   /* stderr: the device's share of the decision */
    q36c_report(m);
#endif
    decide_answers_free(answers, answers ? rec.n_questions : 0);
    free(answers);
    decide_record_free(&rec);
}

static char *q36_read_file(const char *path){
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0; fclose(f);
    return buf;
}

/* Test modes (tests/test_clef_tiny.py), the path the serve loop takes minus the
 * wire: CLEF_TOKENIZE=<json array of strings> prints their ids; CLEF_RECORDS=
 * <json array of {"payload": record}> prints one DECISION object per record, and
 * with CLEF_IDS=1 the rendered input (ids, spans, option order) beside it. */
static int q36_clef_test_modes(Model *m){
    const char *tok = getenv("CLEF_TOKENIZE"), *recs = getenv("CLEF_RECORDS");
    if (tok) {
        char *text = q36_read_file(tok);
        jval *root = text ? json_parse_checked(text) : NULL;
        if (!root || root->t != J_ARR) { fprintf(stderr, "%s: expected a JSON array of strings\n", tok); return 1; }
        printf("[");
        for (int i = 0; i < root->len; i++) {
            if (root->kids[i]->t != J_STR) { fprintf(stderr, "%s: entry %d is not a string\n", tok, i); return 1; }
            int *ids = NULL, n = 0;
            encode_text(root->kids[i]->str, &ids, &n);
            printf("%s[", i ? "," : "");
            for (int t = 0; t < n; t++) printf("%s%d", t ? "," : "", ids[t]);
            printf("]");
            free(ids);
        }
        printf("]\n");
        json_free(root); free(text);
        return 0;
    }
    if (!g_clef) { fprintf(stderr, "CLEF_RECORDS: this checkpoint has no decision head\n"); return 1; }
    int dump = getenv("CLEF_IDS") && getenv("CLEF_IDS")[0] == '1';
    char *text = q36_read_file(recs);
    jval *root = text ? json_parse_checked(text) : NULL;
    if (!root || root->t != J_ARR) { fprintf(stderr, "%s: expected a JSON array of records\n", recs); return 1; }
    for (int i = 0; i < root->len; i++) {
        jval *payload = json_get(root->kids[i], "payload");
        char reason[1024] = "";
        DecideRecord rec;
        DecideBuf out = {0};
        if (!payload || payload->t != J_STR || !decide_record_parse(payload->str, &rec, reason, sizeof reason)) {
            if (!payload || payload->t != J_STR) snprintf(reason, sizeof reason, "record %d has no string payload", i);
            decide_buf_put(&out, "{\"error\":", 9); decide_buf_string(&out, reason); decide_buf_put(&out, "}", 1);
            printf("%s\n", out.data); fflush(stdout); free(out.data);
            continue;
        }
        DecideAnswer *answers = (DecideAnswer *)calloc((size_t)rec.n_questions, sizeof(DecideAnswer));
        ClefInput in; memset(&in, 0, sizeof in);
        int tokens = 0;
        double t0 = decide_now_ms();
        int ok = answers && q36_clef_decide(m, &rec, answers, &tokens, &in, reason, sizeof reason);
        double ms = decide_now_ms() - t0;
        if (!ok) {
            decide_buf_put(&out, "{\"error\":", 9); decide_buf_string(&out, reason); decide_buf_put(&out, "}", 1);
        } else {
            size_t len = 0;
            char *json = decide_answers_json(&rec, answers, tokens, ms, &len);
            if (json && len > 1) {
                decide_buf_put(&out, json, len - 1);            /* reopen the object */
                if (dump) {
                    decide_buf_put(&out, ",\"input_ids\":[", 14);
                    for (int t = 0; t < in.n; t++) decide_buf_printf(&out, "%s%d", t ? "," : "", in.ids[t]);
                    decide_buf_printf(&out, "],\"state_tokens\":%d,\"state_used\":%d,\"spans\":[",
                                      in.state_tokens, in.state_used);
                    for (int q = 0; q < in.n_q; q++) {
                        const ClefQuestion *cq = &in.q[q];
                        decide_buf_printf(&out, "%s{\"type\":%d,\"question\":[%d,%d],\"options\":[",
                                          q ? "," : "", cq->type, cq->qs, cq->qe);
                        for (int k = 0; k < cq->n; k++) decide_buf_printf(&out, "%s[%d,%d]", k ? "," : "", cq->os[k], cq->oe[k]);
                        decide_buf_put(&out, "],\"order\":[", 11);
                        for (int k = 0; k < cq->n; k++) decide_buf_printf(&out, "%s%d", k ? "," : "", cq->record_index[k]);
                        decide_buf_put(&out, "]}", 2);
                    }
                    decide_buf_put(&out, "]", 1);
                }
                decide_buf_put(&out, "}", 1);
            }
            free(json);
        }
        printf("%s\n", out.data ? out.data : "{\"error\":\"out of memory\"}");
        fflush(stdout);
        free(out.data);
#ifdef COLI_CUDA
        q36cc_report(m);
#endif
#ifdef COLI_VULKAN
        vk_report();
        q36c_report(m);
#endif
        clef_input_free(&in);
        decide_answers_free(answers, answers ? rec.n_questions : 0);
        free(answers);
        decide_record_free(&rec);
    }
    json_free(root); free(text);
    return 0;
}

/* ---- several conversations at once (KV_SLOTS>1) -------------------------------
 * The gateway's cache slots, each a conversation with a state of its own (Q36Seq).
 * A SUBMIT on a free slot starts its request at once through q36_serve_start, on
 * that slot's state: its prefix reuse and pins work as a lone serve's. Then every
 * step picks the next token of each active request and runs one forward over a row
 * of each (q36_step_rows): the matrices and the experts are read once for all of
 * them. A request's frames are a lone request's; they interleave by id. Nothing
 * drafts (speculation follows one conversation). STOP finishes with DONE; CANCEL
 * ends with ERROR CANCELLED, as in serve_one. A Clef DECIDE runs at once on its slot. */
static Q36Seq *g_q36_mux_seq;   /* [slots]: the conversations the Model does not hold */
static int g_q36_mux_cur;       /* the slot the Model holds, -1 when every one is parked */

typedef struct {
    ServeReq q;
    int active, cancel, stop, limited, forwards;
    int *ids, np, gen;
    float *lo;                  /* the logits the next pick reads */
    Q36ReqClock clk;
    unsigned char sbuf[16]; int sbn;
} Q36MuxReq;

static void q36_mux_bind(Model *m, int slot){
    if (g_q36_mux_cur == slot) return;
    /* the chains' device state is the held conversation's: its DeltaNet state to the
     * host before it leaves, nothing on the device the next one's */
#ifdef COLI_VULKAN
    if (g_vk_chain && g_q36_mux_cur >= 0) q36c_mux_leave(m);
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain && g_q36_mux_cur >= 0) q36cc_mux_leave(m);
#endif
    if (g_q36_mux_cur >= 0) q36_seq_swap(m, &g_q36_mux_seq[g_q36_mux_cur]);   /* the held one back */
    if (slot >= 0) q36_seq_swap(m, &g_q36_mux_seq[slot]);
    g_q36_mux_cur = slot;
#ifdef COLI_VULKAN
    if (g_vk_chain) q36c_mux_enter(m, slot);
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain) q36cc_mux_enter(m, slot);
#endif
}

/* The whole context's KV for every slot, before READY: slot 0 is the Model's own. */
static int q36_mux_alloc(Model *m){
    int n = g_q36_mux_slots;
    m->max_t = qwen36_max_ctx(); ensure_kv(m);
    g_q36_mux_seq = calloc((size_t)n, sizeof *g_q36_mux_seq);
    if (!g_q36_mux_seq || !m->K) return 0;
    for (int i = 1; i < n; i++) if (!q36_seq_alloc(m, &g_q36_mux_seq[i])) return 0;
    g_q36_mux_cur = 0;
    return 1;
}

/* A request's end, as serve_one ends one. */
static void q36_mux_finish(Model *m, Q36MuxReq *r){
    free(r->lo); r->lo = NULL; free(r->ids); r->ids = NULL; r->active = 0;
    /* Concurrent slots share one process ledger: this is a cumulative snapshot,
     * not a per-request attribution. Also emit on cancellation. */
    q36_e1_iq2_report();
    if (g_q36_mux_cur != r->q.slot) q36_mux_bind(m, r->q.slot);
    /* an image turn's rope positions go with the turn, as q36_vision_detach drops them */
    free(m->mpos); m->mpos = NULL; m->mpos_len = m->rope_delta = 0;
    if (r->sbn > 0) {
        if (r->clk.first_emit_after_prefill_s < 0)
            r->clk.first_emit_after_prefill_s = now_s() - r->clk.t0;
        serve_data(r->q.id, (char *)r->sbuf, r->sbn);   /* the trailing partial UTF-8 */
    }
    if (r->cancel) { printf("ERROR %s CANCELLED\n", r->q.id); fflush(stdout); return; }
    double dt = now_s() - r->clk.t0;
    hits_emit(m);
    {
        double disk = m->t_disk - r->clk.s_disk, moe = tm_sum(2) - r->clk.s_moe;
        printf("PROF %.6f %d %d %.6f %.6f %.6f %.6f %.6f %llu\n", dt, r->np, r->gen,
               disk, 0.0, moe > disk ? moe - disk : 0.0, tm_sum(0) + tm_sum(1) - r->clk.s_attn,
               tm_sum(5) - r->clk.s_head, (unsigned long long)r->forwards);
        fflush(stdout);
    }
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d prefill_s=%.6f reused_prompt_tokens=%d"
           " tokenize_s=%.6f prefix_match_s=%.6f snapshot_restore_s=%.6f snapshot_store_s=%.6f"
           " prefill_embedding_s=%.6f prefill_chunk_count=%d prefill_chunk_avg_s=%.6f"
           " prefill_chunk_max_s=%.6f"
           " prefill_deltanet_s=%.6f prefill_attention_s=%.6f prefill_moe_s=%.6f"
           " prefill_shared_s=%.6f prefill_router_s=%.6f prefill_lm_head_s=%.6f"
           " prefix_reuse_source=%s",
           r->q.id, r->gen,
           dt > 0 ? r->gen / dt : 0.0, q36_turn_hit(m, &r->clk), rss_gb(), r->np, r->limited,
           r->clk.prefill_s, r->clk.reused_prompt_tokens,
           r->clk.tokenize_s, r->clk.prefix_match_s, r->clk.snapshot_restore_s,
           r->clk.snapshot_store_s, r->clk.prefill_embedding_s, r->clk.prefill_chunk_count,
           r->clk.prefill_chunk_avg_s, r->clk.prefill_chunk_max_s,
           r->clk.prefill_deltanet_s, r->clk.prefill_attention_s, r->clk.prefill_moe_s,
           r->clk.prefill_shared_s, r->clk.prefill_router_s, r->clk.prefill_lm_head_s,
           r->clk.prefix_reuse_source ? r->clk.prefix_reuse_source : "none");
    if (r->clk.prefix_reuse_miss)
        printf(" prefix_reuse_miss=%s", r->clk.prefix_reuse_miss);
    if (r->clk.first_sample_s >= 0)
        printf(" first_sample_s=%.6f", r->clk.first_sample_s);
    if (r->clk.first_emit_after_prefill_s >= 0)
        printf(" first_emit_after_prefill_s=%.6f", r->clk.first_emit_after_prefill_s);
    putchar('\n');
    fflush(stdout);
}

/* The next token of an active request, as serve_one's loop picks and sends it: 1
 * with the token when the request goes on, 0 when it ended. */
static int q36_mux_pick(Model *m, Q36MuxReq *r, const int *eos_ids, int n_eos, int *tk_out){
    if (r->stop) r->limited = 0;
    if (r->cancel || r->stop || r->gen >= r->q.max_tok) { q36_mux_finish(m, r); return 0; }
    double sample_started = now_s();
    int tk = serve_sample(r->lo, m->c.vocab, r->q.temp, r->q.top_p);
    if (r->gen == 0) r->clk.first_sample_s = now_s() - sample_started;
    char lptail[1024]; lptail[0] = 0;
    if (r->q.logprobs > 0) coli_logprob_tail(lptail, sizeof lptail, r->lo, m->c.vocab, tk, r->q.logprobs);
    free(r->lo); r->lo = NULL;
    for (int e = 0; e < n_eos; e++) if (tk == eos_ids[e]) { r->limited = 0; q36_mux_finish(m, r); return 0; }
    unsigned char tmp[256]; int tn = 0; decode_id_to_bytes(tk, tmp, &tn);
    if (r->q.logprobs > 0) {
        if (tn > 0 && r->clk.first_emit_after_prefill_s < 0)
            r->clk.first_emit_after_prefill_s = now_s() - r->clk.t0;
        serve_data_lp(r->q.id, (char *)tmp, tn, lptail);
    }
    else {
        unsigned char chunk[256]; int cn = 0; utf8_drain(r->sbuf, &r->sbn, tmp, tn, chunk, &cn);
        if (cn > 0) {
            if (r->clk.first_emit_after_prefill_s < 0)
                r->clk.first_emit_after_prefill_s = now_s() - r->clk.t0;
            serve_data(r->q.id, (char *)chunk, cn);
        }
    }
    r->gen++;
    /* the next logits are not needed after the last requested token (serve_one) */
    if (r->gen >= r->q.max_tok) { q36_mux_finish(m, r); return 0; }
    *tk_out = tk; return 1;
}

static void serve_mux(Model *m){
    int n = g_q36_mux_slots, V = m->c.vocab, input_eof = 0;
    Q36MuxReq *rq = calloc((size_t)n, sizeof *rq);
    Q36Row *rows = malloc((size_t)n * sizeof *rows);
    int *tok = malloc((size_t)n * sizeof(int)), *who = malloc((size_t)n * sizeof(int));
    if (!rq || !rows || !tok || !who) { fprintf(stderr, "[serve] out of memory\n"); exit(1); }
    int eos_ids[Q36_MAX_EOS + 4]; int n_eos = serve_eos_ids(eos_ids, Q36_MAX_EOS + 4);
    unsigned long long steps = 0, nrows = 0;
    fprintf(stderr, "[qwen36] serving %d conversations at once (KV_SLOTS)\n", n);
#ifdef COLI_VULKAN
    if (g_vk_chain) q36c_mux_init(m);   /* each conversation's state on the device while there is room */
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain) q36cc_mux_init(m);
#endif
    for (;;) {
        int active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        /* idle: wait for a command; decoding: take one only when one is there */
        if (!input_eof && (!active || coli_serve_stdin_ready())) {
            ServeReq q = {0};
            int r = serve_read_req(&q);
            if (r < 0) input_eof = 1;
            else if (r == 4 || r == 5) {
                for (int i = 0; i < n; i++) if (rq[i].active && !strcmp(rq[i].q.id, q.id)) {
                    if (r == 4) rq[i].cancel = 1;
                    else rq[i].stop = 1;
                }
            } else if (r == 2 || r == 3) {
                int bad = q.slot < 0 || q.slot >= n;
                if (bad || rq[q.slot].active) {
                    printf("ERROR %s %s\n", q.id, bad ? "invalid cache slot" : "SLOT_BUSY"); fflush(stdout);
                } else if (r == 3) {
                    q36_mux_bind(m, q.slot); clef_serve_one(m, &q);
                    q36_e1_iq2_report();
                } else {
                    Q36MuxReq *t = &rq[q.slot];
                    memset(t, 0, sizeof *t); t->q = q; q.payload = NULL;
                    q36_mux_bind(m, t->q.slot);
                    int ok = q36_serve_start(m, &t->q, &t->ids, &t->np, &t->lo, &t->clk);
                    /* the image's rows are the prompt's: no decode row reads them; its rope
                     * positions stay with the conversation until the turn ends */
                    free(m->vis_rows); free(m->vis_map); m->vis_rows = NULL; m->vis_map = NULL;
                    m->vis_rows_n = m->vis_map_len = 0;
                    if (ok) {
                        t->clk.first_sample_s = -1.0;
                        t->clk.first_emit_after_prefill_s = -1.0;
                        t->active = 1; t->limited = 1; t->forwards = 1;
                    }
                    else { free(m->mpos); m->mpos = NULL; m->mpos_len = m->rope_delta = 0; }
                    free(t->q.payload); t->q.payload = NULL;
                    if (ok) emap_emit(m);
                }
                free(q.payload);
            }
        }
        active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        if (!active) { if (input_eof) break; continue; }
        int S = 0, ended = 0;
        for (int i = 0; i < n; i++) if (rq[i].active) {
            int tk;
            if (!q36_mux_pick(m, &rq[i], eos_ids, n_eos, &tk)) { ended = 1; continue; }
            rows[S] = (Q36Row){&g_q36_mux_seq[i], rq[i].np + rq[i].gen - 1}; tok[S] = tk; who[S] = i; S++;
        }
        if (S) {
            /* every conversation parked: the rows read theirs from g_q36_mux_seq */
            q36_mux_bind(m, -1);
            float *lo = q36_step_rows(m, rows, tok, S);
            steps++; nrows += (unsigned long long)S;
            for (int s = 0; s < S; s++) {
                Q36MuxReq *t = &rq[who[s]];
                t->lo = falloc(V); memcpy(t->lo, lo + (int64_t)s * V, (size_t)V * sizeof(float));
                t->forwards++;
            }
            free(lo);
        }
        if (ended) {
#ifdef COLI_CUDA
            q36cc_report(m);
#endif
#ifdef COLI_VULKAN
            vk_report();
            q36c_report(m);   /* the prompts the chain ran */
            vk_tier_turn(m, "turn");
#endif
            emap_emit(m);
        }
    }
    fprintf(stderr, "[qwen36] KV_SLOTS=%d: %llu decode steps, %llu rows (%.2f a step)\n", n, steps, nrows,
            steps ? (double)nrows / (double)steps : 0.0);
    q36_mux_bind(m, 0);
    free(rq); free(rows); free(tok); free(who);
}

static void serve_loop(Model *m){
    coli_serve_binary_mode();
    setvbuf(stdin,NULL,_IONBF,0);
    if(g_q36_mux_slots>1 && !q36_mux_alloc(m)){
        fprintf(stderr,"[serve] unable to allocate the state of %d conversations (KV_SLOTS)\n",g_q36_mux_slots); return;
    }
    fputs("\x01\x01READY\x01\x01\n",stdout);
    /* fra READY e STAT: il gateway lo legge nella stretta di mano, quindi sa che
     * modalita' serve prima della prima richiesta (docs/serve_protocol.md) */
    /* Clef answers DECIDE too, and still chats: decide=1 without chat=0. Its
     * records come in the raw form (decide_record=raw, decide_serve.h). */
    printf("CAPS vision=%d%s\n",m->vis_ready?1:0,g_clef?" decide=1 decide_record=raw":"");
    printf("STAT 0 0.00 0.0 %.2f\n",rss_gb());
    fflush(stdout);
    emap_emit(m);          /* dopo READY e STAT: il boot reader legge STAT dopo il sentinel */
    fflush(stdout);
    if(g_q36_mux_slots>1){ serve_mux(m); return; }
    for(;;){
        ServeReq q={0}; int r;
        do r=serve_read_req(&q); while(r==0||r==4||r==5);
        if(r<0){ q36_mtp_vocab_save(); return; }
        /* Resend the grid after EVERY turn, not only after READY: at boot the
         * expert cache is empty by definition, and that cold snapshot stayed
         * the only one the dashboard ever saw -- all grey, RAM 0, everything
         * on disk, forever. HITS was already per turn, which is why the white
         * "routed now" flash worked while the residency colour never moved.
         * inkling.c, kimi_k3.c, qwen38.c, deepseek_v41.c and colibri.c
         * already do this. */
        if(r==2){ serve_one(m,&q); q36_vision_detach(m); free(q.payload); emap_emit(m); }
        if(r==3){ clef_serve_one(m,&q); q36_e1_iq2_report(); free(q.payload); }
    }
}

/* Warmstart body, lifted out of main so a test can drive it against an
 * in-memory model without a container (the QT_NO_WARMSTART check stays at the
 * call site). expert_is_int4 is what main probed from the on-disk expert size.
 */
/* The bytes a slot hands the tier: planar int4 (the shared kernel's slots), the
 * container's packed int4, or the int8 weights themselves on an int8 container. */
static void tier_src(Model *m, int layer, Slot *e, int expert_is_int4, const uint8_t **wg, const uint8_t **wu, const uint8_t **wd) {
    if (g_gguf) {   /* the file's rows */
        const GqExp *x = &m->gqx[layer];
        const uint8_t *b = e->gqe ? gq_slot_file_rows(m, layer, e) : NULL;
        *wg = b; *wu = b ? b + x->eb_g : NULL; *wd = b ? b + x->eb_g + x->eb_u : NULL;
        return;
    }
    if (e->pw) { *wg = e->pw; *wu = e->pw + g_pw_gp; *wd = e->pw + 2 * g_pw_gp; return; }
    *wg = expert_is_int4 ? e->g4 : (const uint8_t *)e->g;
    *wu = expert_is_int4 ? e->u4 : (const uint8_t *)e->u;
    *wd = expert_is_int4 ? e->d4 : (const uint8_t *)e->d;
}
static void tier_warmstart(Model *m, int expert_is_int4) {
    /* Plan the set (heat order), then load+stage IN PARALLEL. The
     * load path is thread-safe: expert_get locks the layer cache
     * (g_pilot_mx), st_read_raw uses pread; entries are unique. */
    double t0 = now_s();
    int cap_total = m->c.n_layers * m->c.n_experts;
    int *wpl = malloc((size_t)cap_total*sizeof(int));
    int *wpe = malloc((size_t)cap_total*sizeof(int));
    int wn = qt_plan_fill(wpl, wpe, cap_total);
    if (qt_streaming()) {
        /* Copy mode (the RAM holds fewer than every expert of a layer): each
         * planned expert is read into a slot of the thread's own, handed over
         * (the tier copies it before qt_note_planned returns) and dropped. The
         * RAM cache is left to the experts the CPU computes, filled as they are
         * routed: loading the planned ones there would spend its slots on
         * experts the CPU never reads. */
        #pragma omp parallel
        {
            Slot tmp; memset(&tmp, 0, sizeof tmp);
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < wn; i++) {
                const uint8_t *wg, *wu, *wd;
                slot_ensure_allocated(m, wpl[i], &tmp);
                load_expert_merged(m, wpl[i], wpe[i], &tmp);
                tier_src(m, wpl[i], &tmp, expert_is_int4, &wg, &wu, &wd);
                qt_note_planned(wpl[i], wpe[i], wg, wu, wd, tmp.gs, tmp.us, tmp.ds);
            }
            free(tmp.pw); free(tmp.g); free(tmp.gs); free(tmp.g4); free(tmp.u4); free(tmp.d4);
            slot_gqe_free(&tmp); q36_slot_i8_free(&tmp); free(tmp.t8);
        }
        qt_fill_wait();
        free(wpl); free(wpe);
        fprintf(stderr, "[qtier] warmstart (parallel): %d experts in VRAM, the RAM cache fills as the CPU's experts are routed -- %.1f s\n",
                wn, now_s()-t0);
        return;
    }
    /* Load ALL experts into RAM, not just the planned (VRAM) set:
     * otherwise the first touch of a CPU-fallback expert triggers a
     * ~12 ms container read in the middle of decode (measured: 139
     * ms/token on a single-GPU run). Planned ones also go to VRAM. */
    uint8_t *planned = calloc((size_t)cap_total, 1);
    for (int i = 0; i < wn; i++) planned[wpl[i]*m->c.n_experts + wpe[i]] = 1;
    int keep8 = getenv("COLI_KEEP_INT8") != NULL;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int gi = 0; gi < cap_total; gi++) {
        int l = gi / m->c.n_experts, eidw = gi % m->c.n_experts;
        if (q36_dense_l(&m->c, l)) continue;   /* Flint's dense layers carry no experts */
        Slot *e; expert_get(m, l, eidw, &e);
        /* int4: i puntatori impacchettati (o planari); int8: i pesi stessi.
         * Prima qui si esigeva e->g4, che su un container int8 e' NULL: la
         * promozione non partiva mai e il budget restava riservato a
         * vuoto (#1331). */
        const uint8_t *wg, *wu, *wd;
        tier_src(m, l, e, expert_is_int4, &wg, &wu, &wd);
        if (planned[gi]) {
            /* Reported even when wg is NULL: the tier reserved budget for
             * this expert in qt_plan_fill, and a planned expert that is never
             * reported keeps that reservation forever. With no weights the
             * tier hands the bytes back instead of uploading. */
            qt_note_planned(l, eidw, wg, wu, wd, e->gs, e->us, e->ds);
            if (!wg) continue;
            /* The staging copy is done. On an int4 container the int8 copy
             * can go RIGHT AWAY so it never shows up in peak RSS: g4/u4/d4
             * stay as the source of truth, and slot_ensure_int8() rebuilds
             * the int8 block on an LFRU eviction with no container access.
             * An int8 container has no second copy -- e->g4 is NULL -- so
             * freeing e->g there both dangles the pointer qt_note_planned
             * just stored (any later stage() reads freed memory) and leaves
             * slot_ensure_int8() unable to bring the expert back: it returns
             * early without g4, and the CPU fallback in the decode loop then
             * dereferences NULL. Keep it (#1341). COLI_KEEP_INT8 keeps its
             * meaning for int4.
             * The condition is ownership, not format: do not free what was
             * just handed over. int4 handed g4 (wg != e->g), so the int8
             * copy is spare; int8 handed e->g itself, so it stays. A future
             * format that also aliases e->g is then correct without anyone
             * remembering to extend a format check here. */
            if (!keep8 && e->g && wg != (const uint8_t *)e->g) { free(e->g); e->g = e->u = e->d = NULL; }
        } else if (wg) {
            /* the host pool: the RAM copy the device copies a prompt chunk's experts from */
            qt_note_host(l, eidw, wg, wu, wd, e->gs, e->us, e->ds);
        }
    }
    qt_fill_wait();
    if (qt_chain_host_count())
        fprintf(stderr, "[qtier] host pool: %d experts of the RAM cache page-locked for the device to copy a prompt chunk's "
                        "experts from (COLI_CUDA_HOST_POOL=0 off)\n", qt_chain_host_count());
    free(wpl); free(wpe); free(planned);
    /* The parenthesis used to read "int8 only for non-residents", which was
     * true only while the int8 copy of every resident was freed. Since #1341
     * that free is int4-only: on an int8 container every resident keeps its
     * weights, so the RSS saving the old line implied does not exist there.
     * Say which container this is instead of promising a saving the reader
     * will not see. */
    fprintf(stderr, "[qtier] warmstart (parallel): all %d experts in RAM (%s), %d in VRAM -- %.1f s\n",
            cap_total,
            xf_mode(m) ? "planar int4, the only copy"
            : expert_is_int4 ? "int8 copy dropped for residents, kept for non-residents"
                             : "int8 container: all experts keep their weights in RAM",
            wn, now_s()-t0);
}

#ifdef COLI_VULKAN
/* ---- the Vulkan routed-expert tier: start ----------------------------------------
 * After the weights and the device: how the experts sit in the slots (the shared
 * kernel's planar int4, or the int8 copy of an int4 / int8 container, gate/up and
 * down each with their own scales), the dense matrices still to come to the device,
 * the RAM the expert cache may still take; the history this engine keeps for the
 * tier (route_trace.h's .coli_usage, beside the snapshot or COLI_USAGE), and from it
 * a warm start, read through temporary slots in parallel. */
static size_t vk_qw_bytes(const QW *w) {
    return w->q4 ? (size_t)w->O * (w->I / 2) + (size_t)w->O * (w->I / 64) * sizeof(float)
         : w->q  ? (size_t)w->O * w->I + (size_t)w->O * sizeof(float)
         : w->w  ? (size_t)w->O * w->I * sizeof(float) : 0;
}
/* What still goes to the device after the tier starts: not a matrix placed already (the
 * chain's setup at start, or the dense weights on the device only) nor one that stays
 * on the CPU (a partial chain's CPU layers and head: vk_off). */
static size_t vk_qw_still(const QW *w) { return w->vk || w->vk_off ? 0 : vk_qw_bytes(w); }
static size_t vk_dense_bytes(Model *m) {
    if (!g_vk_dense && !g_vk_chain) return 0;
    if (coli_vk_dense_device_only()) return 0;   /* placed already (q36_dho_start): the free memory the tier reads counts them */
    size_t b = vk_qw_still(&m->lm_head);
    for (int i = 0; i < m->c.n_layers; i++) {
        Layer *L = &m->L[i];
        const QW *w[] = {&L->q, &L->k, &L->v, &L->o, &L->gate, &L->sh_g, &L->sh_u, &L->sh_d,
                         &L->dn_qkv, &L->dn_z, &L->dn_out};
        for (size_t k = 0; k < sizeof w / sizeof *w; k++) b += vk_qw_still(w[k]);
    }
    return b;
}
/* Is the expert in this layer's RAM cache now (the tier's balance asks)? */
static int vk_in_ram(void *ctx, int layer, int e) {
    Model *m = ctx;
    pthread_mutex_lock(&g_pilot_mx);
    int r = slot_indexed(m, layer, e) != NULL;
    pthread_mutex_unlock(&g_pilot_mx);
    return r;
}
/* The tier's host pool took `bytes` of the RAM the expert cache was sized from (vk_tier.h,
 * ram_given): fewer slots a layer, top-k at least (COLI_VK_TIER_HOST_GB sizes the pool
 * instead, and the cache keeps its size). */
static size_t g_vk_slot_bytes;
static void vk_ram_given(void *ctx, size_t bytes) {
    Model *m = ctx;
    const Cfg *c = &m->c;
    int L = 0, was = 0, now = 0;
    for (int i = 0; m->cache && i < c->n_layers; i++) L += m->cache[i].slots != NULL;
    if (L < 1 || !g_vk_slot_bytes) return;
    const size_t per = g_vk_slot_bytes * (size_t)L;
    const int cut = (int)((bytes + per - 1) / per);
    pthread_mutex_lock(&g_pilot_mx);
    for (int i = 0; i < c->n_layers; i++) {
        LCache *lc = &m->cache[i];
        if (!lc->slots) continue;
        int cap = lc->cap - cut;
        if (cap < c->topk) cap = c->topk;
        if (cap < lc->n) cap = lc->n;   /* slots filled already stay */
        if (cap > lc->cap) cap = lc->cap;
        was = lc->cap; now = cap; lc->cap = cap;
    }
    pthread_mutex_unlock(&g_pilot_mx);
    fprintf(stderr, "[VK] qwen36: the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: %d slots a layer, not %d\n",
            bytes / 1073741824.0, now, was);
}
/* After the device, the chain, a qpack container and the CUDA tier are decided, before
 * the expert tier sizes its budget: the dense matrices go up now, so the tier sees them
 * placed. The CUDA tier and a qpack container keep the host copies (the dense part
 * stays theirs or the CPU's). */
/* With the fit of a partial chain (q36c_start) only the N layers' matrices (and the head's
 * when it goes up) count: the CPU's are vk_off. The chain's setup then drops each layer's
 * host copies once the layer is on the device (q36c_place, then q36_dho_placed). */
static void q36_dho_placed(void) {
    if (coli_vk_device_integrated() && coli_vk_imported_bytes())
        fprintf(stderr, "[VK] qwen36: dense rows shared with the integrated GPU, %.1f MiB read in place; "
                        "the imported pages stay alive as the only weight copy\n", coli_vk_imported_bytes() / 1048576.0);
    coli_vk_dense_host_placed("qwen36", "the embedding (its rows are gathered on the CPU), the DeltaNet's a/b rows and "
                              "the shared expert's gate vector, norms, the vision tower, any imported pages");
}
static void q36_dho_start(Model *m) {
    if (!g_vk_ready) return;
    size_t bytes = 0; int n = 0;
    q36_dho_each(m, q36_dho_count, &bytes, &n);
    if (!coli_vk_dense_host_decide("qwen36", (g_vk_chain || g_vk_dense) && n > 0 && !qt_ready() && !qq_active(), bytes))
        return;
    g_q36_dho_model = m;
    g_vk_dense = 1;   /* the steps the chain declines run their matrices on the device too: the CPU has none */
    if (g_q36c_fit_on && g_vk_chain) return;   /* the chain's setup drops them layer by layer (q36c_place) */
    bytes = 0; n = 0;
    q36_dho_each(m, q36_dho_drop, &bytes, &n);
    q36_dho_placed();
}

/* The tier's streaming (a big prompt chunk's cold experts on the device): an expert's
 * bytes as the CPU path would have them, its RAM cache or the disk, held until the tier
 * has copied them. */
static int vk_load(void *ctx, int layer, int e, VktExpertSrc *src, void **h) {
    Model *m = ctx;
    Slot *s = expert_hold(m, layer, e);
    if (!s) return 0;
    if (!xf_mode(m) && !g_gguf) slot_ensure_int8(m, s);
    *src = vk_slot_src(m, layer, s); *h = s;
    return 1;
}
static void vk_release(void *ctx, void *h) { (void)ctx; slot_release((Slot *)h); }
/* What the serve allocates once the tier is up (VktConfig.ram_later): the KV cache at the
 * served context, a sliding layer's ring (q36_ring_for), for each conversation (KV_SLOTS),
 * and the attention's score rows, one per thread (#2314: a pool sized from the RAM free
 * before them took their room and the KV cache's allocation failed). */
static size_t q36_kv_later(Model *m) {
    Cfg *c = &m->c; int ctx = qwen36_max_ctx(), R = q36_ring_for(c, ctx);
    size_t row = (size_t)c->kv_heads * c->k_head_dim * 2 * q36_kv_es(), b = 0;
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_attn[i]) b += row * (size_t)(R && c->win_layer && c->win_layer[i] ? R : ctx);
    int thr = 1;
#ifdef _OPENMP
    thr = omp_get_max_threads();
#endif
    return b * (size_t)(g_q36_mux_slots > 1 ? g_q36_mux_slots : 1) + (size_t)thr * ctx * sizeof(float);
}
static void vk_tier_start(Model *m, const char *snap, int cap, int expert_is_int4, int expert_mixed) {
    Cfg *c = &m->c;
    if (!g_vk_ready || c->n_experts == 0 || qq_active()) return;
    if (qt_ready()) { fprintf(stderr, "[VK] tier qwen36: the CUDA expert tier is on and wins; the Vulkan tier stays off\n"); return; }
    const char *on = getenv("COLI_VK_TIER");
    if (on && *on == '0') return;
    int gs = c->expert_gs, dgs = down_gs_of(c);
    VktFmt gu, dn;
    VktFmt *lgu = NULL, *ldn = NULL;   /* the GGUF's types by layer, when they differ */
    if (g_gguf) {
        /* the blocks as the file has them when every layer has one type for gate and up,
         * no per-expert scale and whole blocks in both widths, the types free to change
         * from layer to layer (published files give a few layers bigger ones); else int8
         * per 32 (COLI_VK_GGUF_RAW=0 too) */
        const char *re = getenv("COLI_VK_GGUF_RAW");
        int raw = !(re && re[0] == '0'), L = c->n_layers, best = 0, bestn = 0, mixed = 0;
        for (int l = 0; raw && l < L; l++) {
            const GqExp *x = &m->gqx[l];
            int bg = coli_vk_block_elems(100 + x->tg), bd = coli_vk_block_elems(100 + x->td);
            if (x->tu != x->tg || x->sg || x->su || x->sd || !bg || !bd || q36_eh(c) % bg || c->inter % bd) raw = 0;
            if (x->tg != m->gqx[0].tg || x->td != m->gqx[0].td) mixed = 1;
        }
        for (int l = 0; raw && l < L; l++) {   /* the commonest pair is the tier's main form */
            int n = 0;
            for (int j = 0; j < L; j++) n += m->gqx[j].tg == m->gqx[l].tg && m->gqx[j].td == m->gqx[l].td;
            if (n > bestn) { bestn = n; best = l; }
        }
        if (raw && mixed && (!(lgu = malloc((size_t)L * sizeof *lgu)) || !(ldn = malloc((size_t)L * sizeof *ldn)))) raw = 0;
        if (raw) {
            const int tg = m->gqx[best].tg, td = m->gqx[best].td;
            gu = (VktFmt){(VktSrc)(VKT_SRC_GGML + tg), 0}; dn = (VktFmt){(VktSrc)(VKT_SRC_GGML + td), 0};
            for (int l = 0; mixed && l < L; l++) {
                lgu[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + m->gqx[l].tg), 0};
                ldn[l] = (VktFmt){(VktSrc)(VKT_SRC_GGML + m->gqx[l].td), 0};
            }
            g_vk_gguf_raw = 1;
            fprintf(stderr, "[VK] tier qwen36: the GGUF experts' blocks go to the device as the file has them "
                            "(%s gate/up, %s down", gq_type_name(tg), gq_type_name(td));
            if (mixed) fprintf(stderr, " on %d of %d layers, the others their own types", bestn, L);
            fprintf(stderr, "; COLI_VK_GGUF_RAW=0: int8 per 32)\n");
        } else { free(lgu); free(ldn); lgu = ldn = NULL; gu = (VktFmt){VKT_SRC_I8_GS, 32}; dn = gu; }
    }
    else if (xf_mode(m)) { gu = (VktFmt){VKT_SRC_I4U_PLANAR64, 64}; dn = gu; }
    else if (expert_mixed) {   /* int4 gate/up unpacked to int8 in the slot, int8 down */
        gu = (VktFmt){gs ? VKT_SRC_I8_AS_I4_GS : VKT_SRC_I8_AS_I4_ROW, gs};
        dn = (VktFmt){dgs ? VKT_SRC_I8_GS : VKT_SRC_I8_ROW, dgs};
    } else if (expert_is_int4) {
        gu = (VktFmt){gs ? VKT_SRC_I8_AS_I4_GS : VKT_SRC_I8_AS_I4_ROW, gs}; dn = gu;
    } else {
        gu = (VktFmt){gs ? VKT_SRC_I8_GS : VKT_SRC_I8_ROW, gs}; dn = gu;
    }
    int64_t ng = (int64_t)c->inter * q36_eh(c);
    size_t slot = g_vk_slot_bytes = g_gguf ? (size_t)m->gqe_max
                : (size_t)(xf_mode(m) ? (2 * ng + ng) / 2 : 3 * ng) +
                  (size_t)(2 * scale_count_gu(c) + scale_count_d(c)) * sizeof(float);
    VktConfig vc = {.engine = "qwen36", .layers = c->n_layers, .experts = c->n_experts,
                    .hidden = q36_eh(c), .inter = c->inter, .topk = c->topk,
                    .gate_up = gu, .down = dn, .act = VKT_ACT_SWIGLU,
                    .max_rows = QWEN_VK_ROWS * c->topk,
                    .ram_reserve = slot * (size_t)cap * (size_t)c->n_layers,
                    .ram_floor = slot * (size_t)c->topk * (size_t)c->n_layers, .ram_given = vk_ram_given,
                    .ram_later = q36_kv_later(m),
                    .dense_bytes = vk_dense_bytes(m), .stage = g_vk_chain,
                    .chain_bytes = g_vk_chain ? q36c_late_bytes(m, qwen36_max_ctx() < Q36C_KV_START ? qwen36_max_ctx() : Q36C_KV_START) : 0,
                    .in_ram = vk_in_ram, .ram_ctx = m,
                    .load = vk_load, .release = vk_release, .load_ctx = m,
                    .layer_gate_up = lgu, .layer_down = ldn};
    rt_init("qwen36", c->n_layers, c->n_experts);
    rt_drop_row(c->n_layers);   /* no MTP row */
    for (int i = 0; i < c->n_layers; i++)   /* Flint's dense layers: no experts, no history row */
        if (c->dense_layer && c->dense_layer[i]) rt_drop_row(i);
    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_vk_usage, sizeof g_vk_usage, "%s", up);
    else snprintf(g_vk_usage, sizeof g_vk_usage, "%s/.coli_usage", snap);
    int64_t h = rt_load(g_vk_usage);
    if (h > 0) fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n", (long long)h, g_vk_usage);
    atexit(coli_vk_shutdown);   /* before vkt_init, which makes the expert batch's pipelines and can still refuse (no room): the device goes at exit either way, after the tier's teardown */
    int tier_on = vkt_init(&vc, rt_counts_all());
    free(lgu); free(ldn);   /* read during vkt_init only */
    if (!tier_on) { rt_destroy(); return; }
    m->vk_hist = 1;
    atexit(vkt_shutdown);
    int all = c->n_layers * c->n_experts;
    int *pl = malloc((size_t)all * sizeof(int)), *pe = malloc((size_t)all * sizeof(int));
    const char *warm = getenv("COLI_VK_TIER_WARM");   /* 0: no warm start, the tier fills as experts pass by */
    int n = pl && pe && !(warm && *warm == '0') ? vkt_plan(pl, pe, all) : 0;
    if (n > 0) {
        double t0 = now_s();
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < n; i++) {
            Slot tmp; memset(&tmp, 0, sizeof tmp);
            slot_ensure_allocated(m, wpl[i], &tmp);
            load_expert_merged(m, pl[i], pe[i], &tmp);
            VktExpertSrc src = vk_slot_src(m, pl[i], &tmp);
            vkt_put(pl[i], pe[i], &src);
            free(tmp.pw); free(tmp.g); free(tmp.gs); free(tmp.g4); free(tmp.u4); free(tmp.d4);
            slot_gqe_free(&tmp); q36_slot_i8_free(&tmp); free(tmp.t8); free(tmp.t8s);
        }
        vkt_put_done();
        vkt_warm_report("qwen36", n, now_s() - t0);
    }
    free(pl); free(pe);
}
#endif

int main(int argc, char **argv) {
#ifdef C30E_FIRST_DIVERGENCE
    c30e_memory_phase("loading");
#endif
    /* Physical-core team sizing, as colibri/inkling/kimi_k3/olmoe/deepseek-v41
     * do. Without it this engine takes one thread per logical CPU, which on an
     * SMT host doubles the team for no arithmetic and pays a barrier per tiny
     * per-expert region (#718 measured +2.3x from the sizing alone on a
     * 16C/32T part). OMP_NUM_THREADS wins, COLI_NO_OMP_TUNE=1 disables. Before it,
     * the hot team (omp_tune.h), which re-runs the engine once with libgomp's settings. */
    coli_omp_hot_team(argv, "qwen36", coli_omp_env_on("COLI_CUDA") || coli_omp_env_on("COLI_METAL"));
    coli_omp_tune_threads("qwen36");
    const char *snap = getenv("SNAP");
    if (!snap) { coli_print_launcher_help("Qwen3.6", "SNAP=<model directory> ./qwen36 ..."); return 1; }
    {   /* the disk prompt cache's directory, beside the snapshot (or wherever
         * COLI_PROMPT_CACHE_DIR says: a shared cache across snapshots). The
         * gates themselves lie with the prefill (q36_pcache_* in qwen36.c). */
        const char *pc = getenv("COLI_PROMPT_CACHE_DIR");
        if (pc && *pc) snprintf(g_pc_dir, sizeof g_pc_dir, "%s", pc);
        else snprintf(g_pc_dir, sizeof g_pc_dir, "%s/.promptcache", snap);
    }
    static char gguf_path[4096], mmproj_path[4096]; int gguf_dir = 0;
    {   /* a model directory made by tools/gguf_import.py: gguf.json names the file */
        char gj[4096]; snprintf(gj, sizeof gj, "%s/gguf.json", snap);
        FILE *f = fopen(gj, "rb");
        if (f) {
            char buf[8192]; size_t n = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[n] = 0;
            char *arena = NULL; jval *r = json_parse(buf, &arena);
            const char *g = r ? jstr(r, "gguf") : NULL;
            if (!g || !*g) { fprintf(stderr, "%s: no \"gguf\" path\n", gj); return 1; }
            gguf_path_join(gguf_path, sizeof gguf_path, snap, g);
            const char *mp = jstr(r, "mmproj");   /* a vision tower's file (LFM3-VL's) */
            if (mp && *mp) gguf_path_join(mmproj_path, sizeof mmproj_path, snap, mp);
            free(arena); gguf_dir = 1;
        }
    }
    if (gguf_dir || gguf_is_file(snap)) {
        const char *gp = gguf_dir ? gguf_path : snap;
        {   /* the vision tower's own GGUF: gguf.json's mmproj, Q36_MMPROJ over it (0: none) */
            const char *e = getenv("Q36_MMPROJ");
            const char *mp = e ? (strcmp(e, "0") ? e : NULL) : (mmproj_path[0] ? mmproj_path : NULL);
            if (mp && *mp) {
                if (gguf_open(&g_mmproj, mp)) fprintf(stderr, "[qwen36] mmproj %s: %s; text only\n", mp, g_mmproj.err);
                else g_mmproj_open = 1;
            }
        }
        if (getenv("GGUF_CHECK")) gguf_header_only = 1;
        if (gguf_open(&g_gg, gp)) { fprintf(stderr, "GGUF: %s\n", g_gg.err); return 1; }
        if (getenv("GGUF_CHECK")) {
            /* everything the engine would load, checked against the header alone */
            g_gguf = 1; g_gguf_dry = 1; g_ssm_a_direct = 1; g_dn_tiled = 1;
            static Model mc; model_init(&mc, snap, 1, 4);
            int unused = gguf_report_unused(&mc.c);
            int tok = load_tokenizer_gguf(&g_gg);
            int64_t bytes = 0; for (int i = 0; i < g_gg.n_tensors; i++) bytes += g_gg.t[i].nbytes;
            if (unused) { printf("GGUF CHECK FAIL: %s | %d tensors the engine would not use (listed above)\n", gp, unused); return 3; }
            printf("GGUF CHECK OK: %s | %d layers, %d experts top-%d | %d tensors, %.2f GB of weights | tokenizer %s\n",
                   gp, mc.c.n_layers, mc.c.n_experts, mc.c.topk, g_gg.n_tensors, bytes / 1e9, tok ? "MISSING" : "ok");
            return tok ? 2 : 0;
        }
        g_gguf = 1; g_ssm_a_direct = 1; g_dn_tiled = 1;
        fprintf(stderr, "[gguf] %s: %d file(s), %d tensors, read in place (native ggml types, no conversion)\n",
                gp, g_gg.n_files, g_gg.n_tensors);
        /* The CUDA tier and chain take a GGUF's blocks (cuda_bd.cuh) when the backend has the
         * types of every routed expert (the chain's frame computes them: cc_moe_block_type):
         * Qwen3.6-35B-A3B on an RTX PRO 4000, UD-IQ2_XXS 118 tok/s of decode against 100 on
         * the Vulkan chain, UD-Q4_K_M 96 against 75. A file with another expert type (or a
         * backend without the block formats: 13.7 tok/s, the experts on the CPU) runs on
         * Vulkan in a build with both backends when CUDA was asked for and COLI_VULKAN was not
         * set; COLI_VULKAN=0 keeps CUDA. */
        int cuda_blocks = 1;
#ifdef COLI_CUDA
        for (int i = 0; i < g_gg.n_tensors && cuda_blocks; i++) {
            const char *nm = g_gg.t[i].name;
            if (!strstr(nm, "_exps.weight")) continue;
            const int t = g_gg.t[i].type;
            cuda_blocks = cc_moe_block_type(t) && coli_cuda_block_elems(100 + t) > 0;
        }
#else
        cuda_blocks = 0;
#endif
        {   const char *cu = getenv("COLI_CUDA"), *vk = getenv("COLI_VULKAN");
            if (cu && *cu == '1' && !(vk && *vk) && !cuda_blocks) {
#if defined(COLI_CUDA) && defined(COLI_VULKAN)
                setenv("COLI_VULKAN", "1", 1); setenv("COLI_CUDA", "0", 1);
                fprintf(stderr, "[gguf] the CUDA backend has no ggml block types: this GGUF runs on Vulkan, the same card "
                                "(COLI_VULKAN=0 keeps CUDA, the routed experts then on the CPU)\n");
#else
                fprintf(stderr, "[gguf] the CUDA backend has no ggml block types: this GGUF's routed experts run on the CPU "
                                "(a VK=1 build runs them on the card through Vulkan)\n");
#endif
            }
        }
    }
    g_pilot = getenv("PILOT") ? atoi(getenv("PILOT")) : 0;
    g_wide  = getenv("WIDE")  ? atoi(getenv("WIDE"))  : 1;
    if (g_wide < 1) g_wide = 1; if (g_wide > 4) g_wide = 4;
    g_cache_route = getenv("CACHE_ROUTE") ? atoi(getenv("CACHE_ROUTE")) : 0;         /* prefer resident experts (VRAM tier, then RAM cache) inside the top-M window; changes which experts run: docs/CACHE_ROUTE.md */
    g_route_j     = getenv("ROUTE_J")     ? atoi(getenv("ROUTE_J"))     : 2;         /* true top-J always taken, resident or not, under CACHE_ROUTE=1 */
    g_route_m     = getenv("ROUTE_M")     ? atoi(getenv("ROUTE_M"))     : 12;        /* rank window inside which a resident expert may replace an unresident one */
    g_route_p     = getenv("ROUTE_P")     ? (float)atof(getenv("ROUTE_P"))     : 0.f; /* cumulative-mass window for CACHE_ROUTE (0 = fixed M) */
    g_route_alpha = getenv("ROUTE_ALPHA") ? (float)atof(getenv("ROUTE_ALPHA")) : 1.f; /* scale substituted experts' gate mass before renorm (1 = off) */
    g_route_agree = getenv("ROUTE_AGREE") ? atoi(getenv("ROUTE_AGREE")) : g_cache_route; /* overlap% + KL vs the true top-K in the footer; auto-on under CACHE_ROUTE=1 */
    if (g_cache_route)
        fprintf(stderr, "[qwen36] CACHE_ROUTE=1 J=%d M=%d P=%.2f alpha=%.2f: VRAM tier > RAM cache > disk inside the top-M window (lossy: A/B it)\n",
                g_route_j, g_route_m, g_route_p, g_route_alpha);
    if (getenv("OPENAI")) g_openai = 1;                       /* OpenAI-compatible output */
    const char *mv = getenv("MODEL"); if (mv && *mv) g_model = mv;
    int hot_n = getenv("HOT") ? atoi(getenv("HOT")) : 0;
    int cap   = argc > 1 ? coli_arg_int(argv[1], "cache/layer") : 0;
    int bits  = argc > 2 ? coli_arg_int(argv[2], "expert bits") : 4;
    /* cap<=0 (explicit 0, or bare omission above) is the "auto-size from host
     * RAM" sentinel resolved later in model_init_range, once dense weights are
     * resident and xf_mode is known -- see qwen36_cap_for_ram(). The invariant
     * that a cap<1 must never reach the per-layer calloc (expert_get would
     * then find no slot to evict and wait for a publish that can never come;
     * the old lru=0 fallback turned that into a heap OOB instead) still holds,
     * just enforced there instead of only here for the auto path. */
    if (cap < 0) { fprintf(stderr, "cache/layer must be >= 0 (0 = auto; got %d)\n", cap); return 1; }
    if (bits < 2 || bits > 8) { fprintf(stderr, "quant_bits must be 2..8 (got %d)\n", bits); return 1; }
    const char *refpath = argc > 3 ? argv[3] : "ref.json";
    /* An argv reference (.json: the tiny oracles' tokens, PPL's text) was written by float32
     * arithmetic: its run keeps a float32 KV cache unless Q36_KV says otherwise, so a token
     * compares against the numbers that chose it (a tiny random model's near ties flip on a
     * rounding of K and V: Muse Spark's oracle, 3 of 16 in bf16). A serve, a chat, a prompt: float16. */
    if (argc > 3 && !getenv("Q36_KV") && !(getenv("SERVE") && getenv("SERVE")[0] == '1')) {
        size_t n = strlen(refpath);
        if (n >= 5 && !strcmp(refpath + n - 5, ".json")) g_q36_kv16 = 0;
    }

    float smooth = getenv("SMOOTH") ? (float)atof(getenv("SMOOTH")) : 0.3f;
    float conf   = getenv("CONF_LIMIT") ? (float)atof(getenv("CONF_LIMIT")) : 0.92f;

    /* #1376: every capacity knob announced itself here except the one that
     * refuses requests. The context ceiling surfaced only in the
     * CONTEXT_EXCEEDED line, i.e. after a request had already failed. */
    char cap_disp[16];
    if (cap > 0) snprintf(cap_disp, sizeof cap_disp, "%d", cap);
    else snprintf(cap_disp, sizeof cap_disp, "auto");
    fprintf(stderr, "== qwen36 Phase-2 engine | cache=%s/layer bits=%d ctx=%d pilot=%d wide=%d hot=%d smooth=%.2f conf=%.2f ==\n",
           cap_disp, bits, qwen36_max_ctx(), g_pilot, g_wide, hot_n, smooth, conf);


    int is_ref = 0;
    jval *ref_image = NULL;      /* {"grid_h", "grid_w", "patches": [...]}: one image for the oracle */
    int rplen = (int)strlen(refpath);
    if (rplen>=5 && strcmp(refpath+rplen-5, ".json")==0) is_ref = 1;

    int *prompt=NULL, *full=NULL, *out=NULL;
    int np=0, nfull=0, n_new=0;
    char *buf=NULL, *arena=NULL;
    /* serve mode gets its prompts over the wire: skip the argv prompt file
     * entirely, or the default "ref.json" kills the engine before serve_loop
     * is ever reached — which is exactly how `coli` launches it (SERVE=1, no
     * prompt argument). */
    int serve_mode = getenv("SERVE") && getenv("SERVE")[0]=='1';
    if (serve_mode) {   /* KV_SLOTS: how many conversations the serve decodes at once */
        const char *ks = getenv("KV_SLOTS");
        if (ks && *ks) {
            char *end = NULL; long v = strtol(ks, &end, 10);
            if (end == ks || *end || v < 1 || v > 16) { fprintf(stderr, "KV_SLOTS must be between 1 and 16\n"); return 2; }
            g_q36_mux_slots = (int)v;
        }
        if (g_q36_mux_slots > 1)
            fprintf(stderr, "[qwen36] KV_SLOTS=%d: nothing drafts (speculation follows one conversation)\n", g_q36_mux_slots);
    }
    if (getenv("CLEF_RECORDS") || getenv("CLEF_TOKENIZE")) serve_mode = 1;   /* Clef's test modes: no prompt */

    /* load tokenizer early so text-prompt mode can encode before model_init */
    {
        const char *tokpath = getenv("TOK");
        if (tokpath && *tokpath) load_tokenizer(tokpath);
        else if (argc > 4 && argv[4] && *argv[4]) load_tokenizer(argv[4]);
        else if (g_gguf && !gguf_dir) load_tokenizer_gguf(&g_gg);
        else { char tpb[2048]; snprintf(tpb,sizeof tpb,"%s/tokenizer.json",snap); load_tokenizer(tpb); }
        /* Clef: its requests are rendered into prompts, and the ids must be the
         * reference tokenizer's (see g_tok_exact) */
        if (q36_has_clef_head(snap)) g_tok_exact = 1;
    }

    if (serve_mode) {
        /* no argv prompt to load */
    } else if (is_ref) {
        FILE *f = fopen(refpath, "rb"); if (!f) { perror(refpath); return 1; }
        fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
        buf=malloc(n+1); if (fread(buf,1,n,f)!=(size_t)n) {} buf[n]=0; fclose(f);
        jval *ref = json_parse(buf, &arena);
        ref_image = ref ? json_get(ref, "image") : NULL;
        prompt = read_int_array(ref,"prompt_ids",&np);
        full   = read_int_array(ref,"full_ids",&nfull);
        n_new  = nfull - np;
    } else {
        /* text-prompt mode: read file as raw text, encode in C */
        FILE *f = fopen(refpath, "rb"); if (!f) { perror(refpath); return 1; }
        fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
        char *txt=malloc(n+1); if (fread(txt,1,n,f)!=(size_t)n) {} txt[n]=0; fclose(f);
        if (!g_tok) { fprintf(stderr, "[enc] no tokenizer loaded; cannot encode text. Put tokenizer.json in SNAP or set TOK.\n"); free(txt); return 1; }
        encode_text(txt, &prompt, &np);
        free(txt);
        if (getenv("TOK_ONLY")) {   /* tokenizer check: the ids, nothing else */
            for (int i = 0; i < np; i++) printf("%d%c", prompt[i], i + 1 < np ? ' ' : '\n');
            return 0;
        }
        n_new = getenv("N_NEW") ? atoi(getenv("N_NEW")) : 64;
        if (n_new < 1) n_new = 1;
        fprintf(stderr, "[enc] prompt tokens: %d | generating %d new tokens\n", np, n_new);
        if (getenv("ENC_DEBUG") && np <= 300) { fprintf(stderr, "[enc] prompt ids: "); for (int i=0;i<np;i++) fprintf(stderr, "%d ", prompt[i]); fprintf(stderr, "\n"); }
    }

    /* static, not a stack local: the PILOT prefetch worker is detached and
     * loops forever, and it keeps this address in the global pilot_m. A stack
     * Model dies when main returns while that thread is still dereferencing
     * it -- ASan: stack-use-after-return, READ of size 8, in a worker thread,
     * with the run's tokens already correct (#1262). Static storage outlives
     * every thread, so the pointer the worker holds stays valid. */
    static Model m; model_init(&m, snap, cap, bits);
    if (g_tok_exact) q36_clef_load(&m, snap);
    g_expert_gs = m.c.expert_gs;
    if (g_expert_gs) fprintf(stderr, "[qwen36] group-scaled experts: gs=%d\n", g_expert_gs);
    fprintf(stderr, "resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());
#ifdef COLI_VULKAN
    /* After the weights: the dense matrices upload at their first matmul_d.
     * No device (or COLI_VULKAN unset) leaves g_vk_ready 0, the CPU path. */
    g_vk_ready = coli_vk_init_env_tier("qwen36", vkt_wanted() && m.c.n_experts > 0 && !qq_active());
    g_vk_dense = coli_vk_dense();   /* COLI_VK_DENSE; unset, off on a device sharing the CPU's RAM with the tier on */
    /* COLI_VK_CHAIN: every layer's dense chain on the device (qwen36_chain.h); the
     * CUDA expert tier and a qpack container keep it off, as they keep the tier off */
    /* measured on a Radeon 780M: decode and prefill both faster (docs/vulkan.md) */
    if (g_vk_ready && !qq_active())
        g_vk_chain = coli_vk_chain_decide("qwen36", vkt_wanted() && m.c.n_experts > 0, COLI_VK_CHAIN_ON);
    if (g_vk_chain && g_q36_mux_slots > 1)
        fprintf(stderr, "[VK] qwen36: KV_SLOTS=%d: the dense chain keeps each conversation's state on the device while there "
                        "is room, and runs its prompts and every conversation's decode rows (COLI_VK_CHAIN_MUX caps the places)\n",
                g_q36_mux_slots);
    if (g_vk_ready) {
        /* COLI_VK_IMPORT: 1 the device reads the dense rows in place, 0 it copies them.
         * Unset: in place for a model without routed experts (Qwen3.8-27B, Clef) on a
         * device that shares the CPU's RAM, whose trunk is the whole model and would be
         * held twice (54 GB in f16: past a 61 GB box; measured on a Radeon 780M, a
         * prompt's GEMM within 4% and a decode GEMV within 9% of the copy's); a copy
         * elsewhere, as before. */
        const char *e = getenv("COLI_VK_IMPORT");
        int want = e && *e ? atoi(e) != 0 : m.c.n_experts == 0 && coli_vk_device_shares_ram();
        g_vk_import = want && coli_vk_import_alignment() > 0 && coli_vk_import_alignment() <= Q36_PAGE;
        if (want || (e && *e))
            fprintf(stderr, "[VK] qwen36: int8 and f16 dense rows %s (%s)\n", g_vk_import ? "read in place, not copied" : "copied",
                    !want ? "COLI_VK_IMPORT=0" : g_vk_import ? (e && *e ? "COLI_VK_IMPORT=1" :
                    "a dense model on a device sharing the CPU's RAM; COLI_VK_IMPORT=0 copies them")
                    : "this device cannot import host memory");
    }
    /* the chain's pipelines come up with its fit (q36c_start, below): nothing of the
     * chain is on the device before it has decided how many layers fit */
#endif
    if (ref_image && ref_image->t == J_OBJ) {
        jval *gh = json_get(ref_image, "grid_h"), *gw = json_get(ref_image, "grid_w");
        jval *pv = json_get(ref_image, "patches");
        if (!gh || !gw || !pv || gh->t != J_NUM || gw->t != J_NUM || pv->t != J_ARR) {
            fprintf(stderr, "ref.json image needs grid_h, grid_w and patches\n"); return 1;
        }
        float *px = malloc((size_t)pv->len * sizeof(float));
        if (!px) { fprintf(stderr, "OOM image patches\n"); return 1; }
        for (int i = 0; i < pv->len; i++) px[i] = pv->kids[i]->t == J_NUM ? (float)pv->kids[i]->num : 0.f;
        Cfg *vc = &m.c;
        long long want = (long long)gh->num * (long long)gw->num * vc->vis_in_ch * vc->vis_temporal * vc->vis_patch * vc->vis_patch;
        if (!m.vis_ready || pv->len != want ||
            q36_vision_attach(&m, px, (int)gh->num, (int)gw->num, prompt, np) < 0) {
            fprintf(stderr, "the ref.json image does not fit this model (%d values, %lld expected, tower %s)\n",
                    pv->len, want, m.vis_ready ? "loaded" : "absent");
            return 1;
        }
        free(px);
        fprintf(stderr, "[qwen36] oracle image: %dx%d patches, %d tokens, rope delta %d\n",
                (int)gh->num, (int)gw->num, m.vis_rows_n, m.rope_delta);
    }
    /* dense matrices are quantized to int8 (+ int4 planar per COLI_DENSE_BITS/
     * COLI_DENSE_INT4, see dense_int4_wanted) during model_init above
     * (COLI_DENSE_I8=0 disables it) -- see load_tq/QW; model_init_range
     * already logged the count and freed bytes. */

    /* QWEN36_QPACK=<dir> hands the routed experts to a Swiftlet qpack
     * container through the MLX-affine path (Metal on Apple builds, CPU
     * reference elsewhere).  A mismatched or unsupported container is a
     * refusal, not a silent fallback to the snapshot experts. */
    const char *qq_dir = getenv("QWEN36_QPACK");
    if (qq_dir && *qq_dir) {
        char qq_err[256];
#ifdef COLI_METAL
        /* Compile the Metal affine pipelines BEFORE the store opens.  The
         * store dispatches through coli_metal_matmul_affine_slot, which is
         * gated on coli_metal_affine_available() -- i.e. on pipelines that
         * only coli_metal_init() compiles.  The parity gates call it in
         * their own main; the ENGINE never did, so a METAL=1 build ran every
         * real-model routed projection on the CPU affine reference while
         * looking identical apart from qq_counts (measured: metal=0
         * cpu=37440 on the first 35B smoke).  Not a refusal when
         * unavailable: the CPU reference is the documented oracle arm, but
         * it must be CHOSEN (QWEN36_QPACK_SYNC / qq_force_cpu) or loudly
         * reported, never a silent default. */
        if (coli_metal_init())
            fprintf(stderr, "[qpack] Metal affine pipelines ready\n");
        else
            fprintf(stderr, "[qpack] Metal unavailable -- routed experts"
                    " fall back to the CPU affine reference\n");
#endif
        /* QWEN36_QPACK_SLOTS=<n> bounds the refillable expert slot pool
         * (0/unset = the default in qwen36_qpack.c, clamped to the container
         * total either way). */
        const char *qq_slots_env = getenv("QWEN36_QPACK_SLOTS");
        if (qq_slots_env && *qq_slots_env)
            qq_set_slot_count(atoi(qq_slots_env));
        if (!qq_open(qq_dir, m.c.n_layers, m.c.n_experts, m.c.hidden,
                     m.c.inter, qq_err, sizeof(qq_err))) {
            fprintf(stderr, "[qpack] %s: %s\n", qq_dir, qq_err);
            return 1;
        }
        atexit(qq_close);
        {
            int qq_slots = 0;
            qq_slot_stats(&qq_slots, NULL, NULL);
            fprintf(stderr, "[qpack] routed experts <- MLX affine container"
                    " %s (%d bounded slots)\n", qq_dir, qq_slots);
        }
    }

    /* Optional CUDA VRAM expert tier (COLI_CUDA=1): hot experts live in
     * DEVICE_LOCAL memory across the configured GPUs, misses fall back to the
     * CPU int8 path. See qwen36_tier.h. Skipped when the qpack container owns
     * the routed experts: the tier would warmstart-load the snapshot experts
     * moe() no longer computes. */
    /* Formato degli esperti dalla TAGLIA SU DISCO del primo, non da meta.ebits:
     * esiste un container i8 il cui meta dichiara ebits=4 (stesso motivo per cui
     * il loader piu' sopra guarda nbytes). Il tier ne ha bisogno prima di
     * riservare qualunque budget: e' int4 impacchettato che va in VRAM come
     * fmt=4, int8 come fmt=1. Sbagliare qui era #1331 -- budget riservato,
     * planned=1, e zero promozioni per tutta la vita del processo. */
    int expert_is_int4 = 1, expert_mixed = 0;
    {
        char probe[256];
        st_tensor *pt = NULL;
        for (int l = 0; !g_gguf && !pt && l < m.c.n_layers; l++) {   /* the first layer with experts (Flint's start dense) */
            snprintf(probe, sizeof(probe), "model.layers.%d.mlp.experts.0.merged_weight", m.active_of[l]);
            pt = st_find(&m.S, probe);
        }
        if (g_gguf) expert_is_int4 = 0;
        int64_t want = 2*(int64_t)m.c.inter*q36_eh(&m.c) + (int64_t)q36_eh(&m.c)*m.c.inter;
        if (pt && pt->nbytes == want) expert_is_int4 = 0;   /* int8: un byte per elemento */
        /* mixed (convert_qwen36.py --down-bits): int4 gate/up + int8 down = 2/3 of int8 */
        if (pt && pt->nbytes == want * 2 / 3) { expert_is_int4 = 0; expert_mixed = 1; }
    }
    /* Una riga, sempre: e' l'unico modo di verificare il probe dall'esterno
     * (CI sul container tiny int8, #1331) senza una scheda. */
    fprintf(stderr, "[qwen36] expert format on disk: %s\n",
            g_gguf ? "GGUF native ggml types (the CUDA and Vulkan tiers hold the file's blocks)"
            : m.c.n_experts == 0 ? "none (dense model: every layer's MLP is resident)"
            : expert_mixed ? "int4 gate/up + int8 down (mixed; experts on the CPU, the VRAM tier takes the trunk only)"
                         : expert_is_int4 ? "int4 packed (tier fmt=4)" : "int8 (tier fmt=1)");
    g_expert_is_int4 = expert_is_int4;
    g_expert_mixed = expert_mixed; g_expert_down_gs = expert_mixed ? m.c.expert_down_gs : 0;
    if (expert_mixed && m.c.expert_down_bits == 0)
        fprintf(stderr, "[qwen36] mixed layout on disk but qwen36_meta.json has no expert_down_bits -- down scales assumed per row\n");
    /* Offer the dense trunk to the placer before the tier decides its budget:
     * sizes only, from the same dense-i8 entries the uploads below will use.
     * No entry (dense-i8 off) means nothing to offer, and the CPU path stands.
     * A qpack container owns routed execution outright, so it must not seed
     * CUDA placement state for a tier that is deliberately skipped below. */
    if (!qq_active()) {
        int O_qkv = m.c.dn_conv_dim, O_z = m.c.dn_vheads * m.c.dn_vdim;
        if (m.lm_head.q)
            qt_trunk_offer("lmhead", 0, (size_t)m.lm_head.I * m.lm_head.O + (size_t)m.lm_head.O * sizeof(float));
        else if (qdw_gq_bytes(&m.lm_head)) qt_trunk_offer("lmhead", 0, qdw_gq_bytes(&m.lm_head));   /* a GGUF's blocks */
        for (int i = 0; i < m.c.n_layers; i++) {
            if (m.c.is_attn[i]) continue;
            if (m.L[i].dn_qkv.q && m.L[i].dn_z.q)
                qt_trunk_offer("dnproj", i, (size_t)(O_qkv + O_z) * m.c.hidden + (size_t)(O_qkv + O_z) * sizeof(float));
            else if (qdw_gq_fmt(&m.L[i].dn_qkv) && qdw_gq_fmt(&m.L[i].dn_qkv) == qdw_gq_fmt(&m.L[i].dn_z))   /* one type: one fused matrix */
                qt_trunk_offer("dnproj", i, qdw_gq_bytes(&m.L[i].dn_qkv) + qdw_gq_bytes(&m.L[i].dn_z));
        }
        trunk_offer_dense(&m);   /* dnout, attnproj, shexp: the rest of the per-token dense work */
    }
    if (expert_mixed && getenv("COLI_CUDA") && getenv("COLI_CUDA")[0] == '1')
        fprintf(stderr, "[qwen36] COLI_CUDA=1: the VRAM expert tier does not take the mixed layout (one format per expert): "
                        "the routed experts stay on the CPU\n");
    /* The sentinel never leaves main() unresolved: see qwen36_resolved_cap. */
    cap = qwen36_resolved_cap(cap, m.cache, m.c.n_layers);
    /* A GGUF's experts go to the CUDA tier as the file has them (the backend's block formats)
     * when every layer's types are ones the dense chain's frame computes (cc_moe); else the
     * tier holds the trunk only and the experts stay the CPU's. */
    int gguf_tier = 0;
#ifdef COLI_CUDA
    /* the CUDA chain uploads its own router, DeltaNet b|a and gate rows after the tier sized
     * its budget: out of the tier's allowance, or the tier fills the card and the chain's
     * prompt scratch and KV mirror find no room (Muse Spark's f32 router: 496 MiB) */
    if (q36cc_env_on() && getenv("COLI_CUDA") && getenv("COLI_CUDA")[0] == '1') {
        qt_reserve(q36cc_own_bytes(&m) + q36cc_mirror_bytes(&m, qwen36_max_ctx()));   /* and the KV mirrors of a model whose chain needs them whole */
        q36_gguf_stage_reserve(&m);   /* and a GGUF's prompt staging, where the card holds fewer than all its experts */
    }
#endif
#ifdef COLI_CUDA
    if (g_gguf && !qq_active() && m.c.n_experts > 0 && getenv("COLI_CUDA") && getenv("COLI_CUDA")[0] == '1') {
        const int L = m.c.n_layers;
        int *tg = malloc((size_t)L * sizeof(int)), *td = malloc((size_t)L * sizeof(int));
        size_t *bg = malloc((size_t)L * sizeof(size_t)), *bdn = malloc((size_t)L * sizeof(size_t));
        int ok = tg && td && bg && bdn;
        for (int l = 0; ok && l < L; l++) {
            const GqExp *x = &m.gqx[l];
            ok = x->tg == x->tu && !x->sg && !x->su && !x->sd && cc_moe_block_type(x->tg) && cc_moe_block_type(x->td) &&
                 coli_cuda_block_elems(100 + x->tg) > 0 && coli_cuda_block_elems(100 + x->td) > 0 &&
                 q36_eh(&m.c) % coli_cuda_block_elems(100 + x->tg) == 0 && m.c.inter % coli_cuda_block_elems(100 + x->td) == 0;
            if (ok) { tg[l] = x->tg; td[l] = x->td; bg[l] = (size_t)x->eb_g; bdn[l] = (size_t)x->eb_d; }
        }
        /* each expert in a slot of its own layer's size (COLI_CUDA_EXACT_SLOTS=0: the largest layer's) */
        { const char *xs = getenv("COLI_CUDA_EXACT_SLOTS"); qt_gguf_exact_slots(!(xs && *xs == '0')); }
        if (ok && qt_init_gguf(L, m.c.n_experts, q36_eh(&m.c), m.c.inter, cap, m.c.topk, tg, td, bg, bdn, 0)) {
            gguf_tier = 1;   /* the slots' rows stay */
            gguf_hold_file_rows(&m);
        }
        else fprintf(stderr, "[qwen36] COLI_CUDA=1: %s; the routed experts stay on the CPU\n",
                     ok ? "the CUDA expert tier did not start" : "the GGUF's expert types are not all ones the CUDA chain's experts take");
        free(tg); free(td); free(bg); free(bdn);
    }
#endif
    /* The tier takes the experts whatever the RAM holds (below full residency it
     * copies them as they pass), as planar int4 when the shared kernel keeps
     * them so, and no experts of the mixed layout (one format per expert): the
     * dense trunk goes to the devices all the same (-1). Not a GGUF. */
    if (m.c.n_experts > 0 && !g_gguf) qt_source_planar(xf_mode(&m));
    /* a dense model (no routed experts: LFM3, the dense Qwen3.5 and Qwen3) starts the tier for
     * its trunk alone (-1), which the CUDA chain runs whole */
    if (gguf_tier || (!qq_active() && !g_gguf && m.c.n_experts > 0 &&
        qt_init(m.c.n_layers, m.c.n_experts, q36_eh(&m.c), m.c.inter, cap, m.c.topk,
                m.c.expert_gs, expert_mixed ? -1 : expert_is_int4)) ||
        (!qq_active() && m.c.n_experts == 0 && qt_init(m.c.n_layers, 0, m.c.hidden, 0, 1, 1, 0, -1))) {
        fprintf(stderr, qt_experts_on() ? "[gpu] MoE experts -> CUDA VRAM tier\n"
                                        : "[gpu] dense trunk -> CUDA (the routed experts stay on the CPU)\n");
        atexit(qt_shutdown);
        for (int i = 0; i < m.c.n_layers; i++) if (q36_dense_l(&m.c, i)) qt_layer_off(i);   /* Flint's dense layers */
        /* The placer predicted; measure before uploading a byte of trunk. */
        if (!trunk_probe_gpu_wins(&m)) {
            qt_trunk_withdraw("measured slower than the CPU");
            qt_experts_withdraw("the device's GEMV measured slower than the CPU's");
        }
        /* R4 role split: park the dense-i8 lm_head on COLI_LMHEAD_GPU. The
         * QW struct on m.lm_head holds the int8 rows + per-row scales the
         * CPU path uses; the GPU applies the identical semantics. */
        if (m.lm_head.q)
            qt_lmhead_init(m.lm_head.q, m.lm_head.sc, m.lm_head.I, m.lm_head.O);
        else if (qdw_gq_fmt(&m.lm_head)) {   /* a GGUF's blocks */
            const int fmt = qdw_gq_fmt(&m.lm_head);
            uint8_t *rows; const void *src = qdw_gq_rows(&m.lm_head, fmt, &rows);
            if (src) qt_lmhead_init_fmt(src, NULL, fmt, m.lm_head.I, m.lm_head.O);
            free(rows);
        }
        /* R4 step 2: DeltaNet input projections, per layer, wherever
         * COLI_PLACE puts them. qkv and z are both [O_x, hidden] int8 with
         * per-row scales, so fusing them is a concatenation along O -- two
         * memcpys, no requantization, and the GPU sees one GEMV per layer
         * instead of two. The host copy is freed right after the upload. */
        {
            int placed = 0, O_qkv = m.c.dn_conv_dim, O_z = m.c.dn_vheads * m.c.dn_vdim;
            int Of = O_qkv + O_z, Hd = m.c.hidden;
            double vram = 0;
            for (int i = 0; i < m.c.n_layers; i++) {
                if (m.c.is_attn[i]) continue;
                int dev = qt_place_of("dnproj", i);
                if (dev == QT_PLACE_CPU) continue;
                const int8_t *q1 = m.L[i].dn_qkv.q, *q2 = m.L[i].dn_z.q;
                const float *s1 = m.L[i].dn_qkv.sc, *s2 = m.L[i].dn_z.sc;
                const int gf = qdw_gq_fmt(&m.L[i].dn_qkv);
                if (!q1 && gf && gf == qdw_gq_fmt(&m.L[i].dn_z)) {   /* a GGUF's blocks: qkv's rows, then z's */
                    const size_t rb = (size_t)gq_row_bytes(gf - 100, Hd);
                    uint8_t *ra, *rz, *cat = malloc(rb * Of);
                    const void *a = qdw_gq_rows(&m.L[i].dn_qkv, gf, &ra), *z = qdw_gq_rows(&m.L[i].dn_z, gf, &rz);
                    if (cat && a && z) {
                        memcpy(cat, a, rb * O_qkv); memcpy(cat + rb * O_qkv, z, rb * O_z);
                        if (qt_dnproj_init_fmt(i, cat, NULL, gf, Hd, Of, dev)) { placed++; vram += (double)rb * Of; }
                    }
                    free(ra); free(rz); free(cat);
                    continue;
                }
                if (!q1 || !q2) continue;      /* dense-i8 off: CPU path stands */
                int8_t *qf = malloc((size_t)Of * Hd);
                float  *sf = malloc((size_t)Of * sizeof(float));
                if (!qf || !sf) { free(qf); free(sf); break; }
                memcpy(qf, q1, (size_t)O_qkv * Hd);
                memcpy(qf + (size_t)O_qkv * Hd, q2, (size_t)O_z * Hd);
                memcpy(sf, s1, (size_t)O_qkv * sizeof(float));
                memcpy(sf + O_qkv, s2, (size_t)O_z * sizeof(float));
                if (qt_dnproj_init(i, qf, sf, Hd, Of, dev)) {
                    placed++; vram += (double)Of * Hd;
                }
                free(qf); free(sf);
            }
            if (placed)
                fprintf(stderr, "[dnp] %d DeltaNet-Projektionen auf GPU (%.2f GB VRAM)\n",
                        placed, vram / 1073741824.0);
        }
        /* The rest of the trunk, wherever the placer put it: out_proj,
         * attention projections, shared expert. Handles live in the Layer. */
        {
            double vram = 0; int kinds[3];
            int placed = trunk_place_dense(&m, &vram, kinds);
            if (placed)   /* by kind: the shared expert is placed only when offered (#2082) */
                fprintf(stderr, "[dense] %d trunk matrices on GPU (%d dnout, %d attnproj, %d shexp; %.2f GB VRAM)\n",
                        placed, kinds[0], kinds[1], kinds[2], vram / 1073741824.0);
        }
        /* Q36_DN_GPU=1: where the in_proj and the out_proj of a DeltaNet layer
         * both sit on one card, the conv ring, the recurrence and the gated
         * norm go there too, and a decode token runs the layer end to end on
         * the device (qt_dn_gpu_step). Measured motivation: with the trunk in
         * VRAM the CPU still spent ~8 of 39 ms/token on these steps -- not
         * arithmetic, host round trips, thirty per token. */
        /* the CUDA chain (on unless COLI_CUDA_CHAIN=0): every layer on the device as one chain (qwen36_cuda_chain.h),
         * set up here, after the tier placed the trunk; it owns the DeltaNet state, so the
         * per-layer step below is not set up beside it. */
        int chain_up = 0;
#ifdef COLI_CUDA
        if (q36cc_env_on() && q36cc_setup(&m, g_q36_mux_slots)) { g_cuda_chain = 1; chain_up = 1; atexit(cc_shutdown); }
#endif
        if (!chain_up && dn_gpu_env_on()) {
            int n = 0; double vram = 0;
            for (int i = 0; i < m.c.n_layers; i++) {
                if (m.c.is_attn[i] || !m.L[i].qth_dnout || !qt_dnproj_ready(i)) continue;
                if (qt_dn_gpu_init(i, m.c.dn_vheads, m.c.dn_kheads, m.c.dn_kdim, m.c.dn_vdim, m.c.dn_conv_dim, m.c.dn_convk,
                                   m.c.hidden, m.L[i].dn_conv, m.L[i].dn_norm, m.c.eps, m.L[i].qth_dnout)) {
                    n++; vram += (double)m.c.dn_vheads * m.c.dn_kdim * m.c.dn_vdim * 4 + (double)m.c.dn_conv_dim * (m.c.dn_convk - 1) * 4;
                }
            }
            m.dn_dev = n > 0;
            if (m.dn_dev && g_q36_mux_slots > 1) {   /* the card holds one conversation's DeltaNet state */
                m.dn_dev = 0;
                fprintf(stderr, "[dn] KV_SLOTS=%d: DeltaNet on the CPU\n", g_q36_mux_slots);
            }
            if (n) fprintf(stderr, "[dn] %d DeltaNet layers run on the GPU end to end (conv, recurrence, gated norm; %.0f MB of state in VRAM)\n",
                           n, vram / 1048576.0);
            else fprintf(stderr, "[dn] Q36_DN_GPU=1 but no layer has both projections on one card; the CPU path stands\n");
        }
        /* Warmstart: fill the VRAM budget BEFORE the first token (heat order
         * when HEAT_FILE exists, otherwise every layer's expert 0, then 1, ...),
         * loading all RAM slots along the way. */
        const char *nws = getenv("QT_NO_WARMSTART");
        if (!(nws && *nws=='1') && qt_experts_on()) tier_warmstart(&m, expert_is_int4);
    }

#ifdef COLI_VULKAN
    q36c_start(&m);      /* COLI_VK_CHAIN: how many layers the chain places (vkc_fit), before any upload */
    if (g_vk_chain && !g_q36c_fit_on && !vkc_init()) g_vk_chain = 0;   /* no fit (PILOT, a geometry, ...): as before */
    q36_dho_start(&m);   /* COLI_VK_DENSE_HOST: the dense matrices on the device only, before the tier sizes its budget */
    if (g_q36c_fit_on && g_vk_chain) {   /* the chain's layers on the device now, so the tier sizes after them */
        q36c_place(&m);
        if (coli_vk_dense_device_only()) {
            coli_vk_dense_host_layers(g_q36c_fit.n, g_q36c_fit.L);
            q36_dho_placed();
        }
    }
    vk_tier_start(&m, snap, cap, expert_is_int4, expert_mixed);   /* COLI_VULKAN=1: hot routed experts on the device */
    if (g_vk_ready && !vkt_ready() && !g_vk_dense) g_vk_dense = coli_vk_dense_decide("qwen36", 0, 1);   /* no tier after all */
    if (g_vk_chain && qt_ready()) {   /* the CUDA tier keeps its priority */
        fprintf(stderr, "[VK] qwen36: dense chain off, the CUDA expert tier is on\n");
        g_vk_chain = 0;
    }
    if (g_vk_chain && g_pilot) fprintf(stderr, "[VK] qwen36: PILOT prefetch reads the residual on the host: the dense chain stays off\n");
    if (g_vk_chain || g_q36c_fit_on) atexit(vkc_shutdown_all);   /* registered after the tier's: runs before the device goes */
#endif
    q36_mtp_attach(&m);   /* Q36_MTP=1: the MTP head */

    {   /* the trunk's int8 rows interleaved for the CPU, when no device reads them */
        int dev = qt_ready();
#ifdef COLI_VULKAN
        dev = dev || g_vk_ready;
#endif
        if (!dev) q36_trunk_q8_interleave(&m);
    }
    /* coli serve mode: speak the gateway wire protocol instead of argv
     * generation. AFTER the tier init: serve sessions ride the VRAM experts
     * exactly like argv runs, and serve_loop never returns. */
    if (getenv("CLEF_RECORDS") || getenv("CLEF_TOKENIZE")) {
        if (!g_tok) { fprintf(stderr, "[clef] tokenizer.json required\n"); return 1; }
        return q36_clef_test_modes(&m);
    }
    if (getenv("SERVE") && getenv("SERVE")[0] == '1') {
        if (!g_tok) { fprintf(stderr, "[serve] tokenizer.json required (put in SNAP or set TOK)\n"); return 1; }
        serve_loop(&m);
        return 0;
    }

#ifdef C30E_CACHE_QUAL
    if (getenv("C30E_CACHE_QUAL") && is_ref) {
        int rc = c30e_cache_qual_run(&m, prompt, full, np, nfull);
        /* The diagnostic path returns before tf_nll()'s normal teardown;
         * emit the same terminal phase marker so owned-process phase
         * coverage is complete for the effective-execution evidence. */
        c30e_memory_phase("teardown");
        free(buf); free(arena);
        return rc;
    }
#endif
    if (is_ref && getenv("PPL") && atoi(getenv("PPL")) == 1) {
        double nll; double t = now_s();
        int scored = tf_nll(&m, full, nfull, np, &nll);
        double dt = now_s() - t;
        double tot = m.hits + m.miss;
        printf("TF-NLL: %.6f nats/token over %d tokens | ppl = %.4f\n", nll, scored, exp(nll));
        printf("Expert cache hit rate: %.1f%% (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss);
        route_footer(stdout, &m);
        printf("Speed: %.2f tok/s (%.1fs for %d tokens) | PEAK RSS: %.2f GB\n", scored/dt, dt, scored, rss_gb());
#ifdef C30E_FIRST_DIVERGENCE
        q36_e1_iq2_report();
#endif
#ifdef COLI_CUDA
        q36cc_report(&m);
#endif
#ifdef COLI_VULKAN
        vk_report();
        q36c_report(&m);
        vk_tier_turn(&m, "run");
#endif
#ifdef C30E_FIRST_DIVERGENCE
        c30e_memory_phase("teardown");
#endif
        free(buf); free(arena); return 0;
    }

    out = malloc((np + n_new) * sizeof(int));
    /* timing + OpenAI id setup (before generation) */
    g_ttft = -1; g_gen_t0 = now_s();
    if (g_openai){
        g_oa_created = (long)time(NULL);
        snprintf(g_oa_id, sizeof g_oa_id, "chatcmpl-%ld%04d", g_oa_created, (int)(now_s()*1000) % 10000);
    }
    /* streaming text: emit tokens as they are produced (text mode + tokenizer only) */
    if (!is_ref && g_tok && !getenv("NOSTREAM")) {
        g_stream = 1; g_sbn = 0;
        if (g_openai){
            char jb[320];
            snprintf(jb, sizeof jb,
              "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
              "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}",
              g_oa_id, g_oa_created, g_model);
            sse_chunk(jb);
        } else {
            fprintf(stderr, "Generated (%d new tokens):\nText : ", n_new); fflush(stderr);
        }
    }
    double t = now_s();
    if (is_ref) { g_q36_oracle = full; g_q36_oracle_n = nfull; }   /* COLI_LOOKUP_FORCE */
    generate(&m, prompt, np, n_new, out);
    double dt = now_s() - t;

    /* DUMP=<path>: write last-token logits (raw float32, vocab) for a torch-free
     * cosine comparison against tools/_ref_dn.py --dump. */
    if (g_last_logit) {
        const char *dp = getenv("DUMP");
        FILE *df = fopen(dp && *dp ? dp : "qwen36_logits.f32", "wb");
        if (df) { fwrite(g_last_logit, sizeof(float), (size_t)m.c.vocab, df); fclose(df);
                  fprintf(stderr, "[dump] wrote %d logits -> %s\n", m.c.vocab, dp && *dp ? dp : "qwen36_logits.f32"); }
        else fprintf(stderr, "[dump] cannot open %s\n", dp ? dp : "qwen36_logits.f32");
    }

    int ref_match = 0;
    if (is_ref) {
        int match = 0;
        printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
        printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
        if (g_tok) { printf("Text      : "); print_decoded(out, np, nfull); printf("\n"); }
        printf("\nMatching tokens: %d/%d\n", match, n_new);
        ref_match = match;
    } else {
    if (g_openai) {
        emit_openai_result(out, np, n_new, g_stream);
    } else if (g_stream) {
        stream_flush(); fprintf(stderr, "\n");
    } else {
        fprintf(stderr, "\nGenerated (%d new tokens):\n", n_new);
        if (g_tok) { fprintf(stderr, "Text      : "); print_decoded(out, np, np+n_new); fprintf(stderr, "\n"); }
        else { fprintf(stderr, "Ids       : "); for (int i=np;i<np+n_new;i++) fprintf(stderr, "%d ", out[i]); fprintf(stderr, "\n"); }
    }
    }
    double tot = m.hits + m.miss;
    if (g_ttft >= 0) fprintf(stderr, "TTFT: %.3f s (time to first token)\n", g_ttft);
    q36_spec_report(&g_q36_run_spec, "run");
    q36_e1_iq2_report();
    q36_spec_free(&g_q36_run_spec);
    tm_report();
    qt_stats();
    /* qpack dispatch evidence, mirroring what the parity gates assert: which
     * path computed the routed projections (coli_metal_matmul_affine_slot
     * returns 0 for CPU fallback by contract, and qq_counts is where that
     * becomes visible) and how hard the bounded slot pool worked.  A run
     * whose experts silently fell back to the CPU reference shows cpu != 0
     * here instead of hiding it. */
    if (qq_active()) {
        uint64_t qmp = 0, qcp = 0, qev = 0, qfl = 0;
        int qsl = 0;
        qq_counts(&qmp, &qcp);
        qq_slot_stats(&qsl, &qev, &qfl);
        fprintf(stderr, "[qpack] projections: metal=%llu cpu=%llu"
                " | slots=%d fills=%llu evictions=%llu\n",
                (unsigned long long)qmp, (unsigned long long)qcp,
                qsl, (unsigned long long)qfl, (unsigned long long)qev);
    }
    fprintf(stderr, "\nPEAK RSS: %.2f GB\n", rss_gb());
    fprintf(stderr, "Expert cache hit rate: %.1f%% (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
           (unsigned long long)m.hits, (unsigned long long)m.miss);
    route_footer(stderr, &m);
    fprintf(stderr, "Speed: %.2f tok/s (%.1fs for %d tokens)\n", n_new/dt, dt, n_new);
#ifdef COLI_CUDA
    q36cc_report(&m);
#endif
#ifdef COLI_VULKAN
    vk_report();
    q36c_report(&m);
    vk_tier_turn(&m, "run");
#endif
    q36_mtp_vocab_save();
    free(buf); free(arena);
    /* Oracle mode is a gate, not a report: a mismatch must fail the caller.
     * inkling.c does the same (`return (match == ngen) ? 0 : 1;`) and its CI
     * job relies on it — without this, tools/make_qwen36_oracle.py could be
     * wired into a workflow that stays green through any regression. */
    if (is_ref) return ref_match == n_new ? 0 : 1;
    return 0;
}
#endif /* QWEN36_NO_MAIN */

#ifdef COLI_SEGMENT_ADAPTER
/* ---------- engine-owned Segment adapter ------------------------------ */

typedef struct {
    Model model;
    uint32_t layer_begin, layer_end, context_tokens;
    pthread_mutex_t run_lock;
} Qwen36SegmentEngine;

typedef struct {
    Qwen36SegmentEngine *engine;
    void **K, **V;   /* q36_kv_es() bytes an element */
    float **DN_rec, **DN_conv;
    uint32_t context_tokens, position;
} Qwen36SegmentSession;

static void qwen36_segment_layer_free(Layer *layer) {
    free(layer->in_ln); free(layer->post_ln);
    qw_free(&layer->q); qw_free(&layer->k); qw_free(&layer->v); qw_free(&layer->o);
    free(layer->qn); free(layer->kn); qw_free(&layer->gate); free(layer->gate_bias);
    qw_free(&layer->ag); qw_free(&layer->lat_d); qw_free(&layer->lat_u);
    free(layer->ra_a); free(layer->ra_b); free(layer->rf_a); free(layer->rf_b);
    free(layer->pre_en); free(layer->post_en); free(layer->post_fn);
    qw_free(&layer->sh_g); qw_free(&layer->sh_u); qw_free(&layer->sh_d); free(layer->sh_gate);
    qw_free(&layer->dn_qkv); qw_free(&layer->dn_z); free(layer->dn_b); free(layer->dn_a);
    free(layer->dn_conv); free(layer->dn_dtbias); free(layer->dn_alog);
    free(layer->dn_norm); qw_free(&layer->dn_out);
}

static void qwen36_segment_model_destroy(Qwen36SegmentEngine *engine) {
    if (!engine) return;
    Model *model = &engine->model;
    for (uint32_t layer = engine->layer_begin; layer < engine->layer_end;
         layer++) {
        qwen36_segment_layer_free(&model->L[layer]);
        LCache *cache = &model->cache[layer];
        for (int slot = 0; slot < cache->n; slot++) {
            free(cache->slots[slot].g);
            free(cache->slots[slot].pw);
            slot_gqe_free(&cache->slots[slot]); q36_slot_i8_free(&cache->slots[slot]); free(cache->slots[slot].t8); free(cache->slots[slot].t8s);
            free(cache->slots[slot].gs);
            free(cache->slots[slot].g4);
            free(cache->slots[slot].u4);
            free(cache->slots[slot].d4);
        }
        free(cache->slot_by_expert); free(cache->slots);
    }
    free(model->attn_sc);
    free(model->seen); free(model->is_queued); free(model->is_pinned);
    free(model->momentum_logits); free(model->freq);
    free(model->DN_conv); free(model->DN_rec); free(model->dn_dev_fresh); free(model->dn_host_stale);
    free(model->cache); free(model->active_of); free(model->L);
    free(model->c.is_attn);
    st_destroy(&model->S);
}

static int qwen36_segment_engine_open(
    void **engine_impl, ColiSegmentCapabilities *capabilities,
    const ColiSegmentEngineOptions *options, char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options)
        return coli_segment_adapter_error(error, error_size,
                                           "invalid Qwen3.6 Segment open");
    *engine_impl = NULL;
    if (options->backend_mask &&
        (options->backend_mask & ~COLI_SEGMENT_CAP_CPU))
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 Segment currently supports CPU");
    if (options->context_tokens > QWEN36_ATTN_MAX_CTX)
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 Segment context exceeds model limit");
    Cfg config;
    memset(&config, 0, sizeof(config));
    load_cfg(&config, options->model_dir);
    int configured_layers = config.n_layers;
    load_meta(&config, options->model_dir);
    validate_cfg(&config, configured_layers);
    if (options->layer_end > (uint32_t)config.n_layers) {
        free(config.is_attn);
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 Segment range exceeds model");
    }
    int range_layers = (int)(options->layer_end - options->layer_begin);
    int cap = 0; /* sentinel: model_init_range derives it from host RAM,
                  * honoring memory_limit_bytes==0's own doc comment ("uses
                  * the adapter's ordinary automatic budget") */
    if (options->memory_limit_bytes) {
        uint64_t weights = (uint64_t)config.hidden * config.inter * 3u;
        uint64_t per_slot = weights +
            (uint64_t)(config.inter * 2 + config.hidden) * sizeof(float);
        uint64_t slots = per_slot && range_layers > 0
            ? options->memory_limit_bytes / per_slot / (uint64_t)range_layers
            : 0;
        cap = slots > (uint64_t)config.n_experts ? config.n_experts : (int)slots;
        if (cap < 1) cap = 1;
    }
    Qwen36SegmentEngine *engine = calloc(1, sizeof(*engine));
    if (!engine) {
        free(config.is_attn);
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory opening Qwen3.6 Segment");
    }
    engine->layer_begin = options->layer_begin;
    engine->layer_end = options->layer_end;
    engine->context_tokens = options->context_tokens;
    if (pthread_mutex_init(&engine->run_lock, NULL)) {
        free(config.is_attn); free(engine);
        return coli_segment_adapter_error(error, error_size,
                                           "cannot initialize Qwen3.6 Segment lock");
    }
    free(config.is_attn);
    model_init_range(&engine->model, options->model_dir, cap, 8,
                     (int)options->layer_begin, (int)options->layer_end, 0, 0);
    engine->model.quant_bits = container_layer_is_int4(
        &engine->model, (int)options->layer_begin) ? 4 : 8;
    free(engine->model.DN_rec); free(engine->model.DN_conv); free(engine->model.dn_dev_fresh); free(engine->model.dn_host_stale);
    engine->model.DN_rec = NULL; engine->model.DN_conv = NULL;
    engine->model.dn_dev_fresh = NULL; engine->model.dn_host_stale = NULL;   /* a segment run re-reads them (deltanet) and teardown frees again */
    engine->model.max_t = (int)options->context_tokens;
    engine->model.kv_cap = (int)options->context_tokens;
    engine->model.attn_sc_thr = 1;
#ifdef _OPENMP
    engine->model.attn_sc_thr = omp_get_max_threads();
    if (engine->model.attn_sc_thr < 1) engine->model.attn_sc_thr = 1;
#endif
    size_t scratch_cells;
    if (coli_segment_size_mul((size_t)2 * engine->model.attn_sc_thr,
                               options->context_tokens, &scratch_cells)) {
        qwen36_segment_model_destroy(engine);
        pthread_mutex_destroy(&engine->run_lock); free(engine);
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 attention scratch overflows");
    }
    engine->model.attn_sc = calloc(scratch_cells, sizeof(float));
    if (!engine->model.attn_sc) {
        qwen36_segment_model_destroy(engine);
        pthread_mutex_destroy(&engine->run_lock); free(engine);
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory for Qwen3.6 attention");
    }
    engine->model.resident_mode = 0;

    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = sizeof(*capabilities);
    capabilities->abi_version = COLI_SEGMENT_ABI_VERSION;
    capabilities->flags = COLI_SEGMENT_CAP_SNAPSHOT |
                          COLI_SEGMENT_CAP_RANGE_NATIVE |
                          COLI_SEGMENT_CAP_MULTI_SESSION |
                          COLI_SEGMENT_CAP_CPU;
    coli_segment_capability_string(capabilities->engine_id,
                                   sizeof(capabilities->engine_id), "qwen36");
    coli_segment_capability_string(capabilities->state_schema,
                                   sizeof(capabilities->state_schema),
                                   "qwen36/kv-deltanet-conv-f32-v1");
    snprintf(capabilities->numeric_class,
             sizeof(capabilities->numeric_class),
             "qwen36/f32-int%d/cpu-v1", engine->model.quant_bits);
    capabilities->state_dtype = COLI_SEGMENT_DTYPE_F32;
    capabilities->state_width = (uint32_t)engine->model.c.hidden;
    capabilities->max_batch_rows = 128;
    capabilities->max_context_tokens = QWEN36_ATTN_MAX_CTX;
    capabilities->num_layers = (uint32_t)engine->model.c.n_layers;
    *engine_impl = engine;
    return 0;
}

static void qwen36_segment_engine_destroy(void *engine_impl) {
    Qwen36SegmentEngine *engine = (Qwen36SegmentEngine *)engine_impl;
    if (!engine) return;
    qwen36_segment_model_destroy(engine);
    pthread_mutex_destroy(&engine->run_lock);
    free(engine);
}

static int qwen36_segment_session_create(
    void *engine_impl, void **session_impl,
    const ColiSegmentSessionOptions *options, char *error, size_t error_size) {
    Qwen36SegmentEngine *engine = (Qwen36SegmentEngine *)engine_impl;
    if (!engine || !session_impl || !options)
        return coli_segment_adapter_error(error, error_size,
                                           "invalid Qwen3.6 Segment session");
    *session_impl = NULL;
    Qwen36SegmentSession *session = calloc(1, sizeof(*session));
    if (!session)
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory creating Qwen3.6 session");
    session->engine = engine;
    session->context_tokens = options->context_tokens;
    int layers = engine->model.c.n_layers;
    session->K = calloc((size_t)layers, sizeof(*session->K));
    session->V = calloc((size_t)layers, sizeof(*session->V));
    session->DN_rec = calloc((size_t)layers, sizeof(*session->DN_rec));
    session->DN_conv = calloc((size_t)layers, sizeof(*session->DN_conv));
    if (!session->K || !session->V || !session->DN_rec || !session->DN_conv)
        goto oom;
    Cfg *config = &engine->model.c;
    for (uint32_t layer = engine->layer_begin; layer < engine->layer_end;
         layer++) {
        size_t cells;
        if (config->is_attn[layer]) {
            if (coli_segment_size_mul((size_t)config->kv_heads,
                                      options->context_tokens, &cells) ||
                coli_segment_size_mul(cells, (size_t)config->k_head_dim,
                                      &cells)) goto oom;
            session->K[layer] = calloc(cells, q36_kv_es());
            session->V[layer] = calloc(cells, q36_kv_es());
            if (!session->K[layer] || !session->V[layer]) goto oom;
        } else {
            if (coli_segment_size_mul((size_t)config->dn_vheads,
                                      (size_t)config->dn_kdim, &cells) ||
                coli_segment_size_mul(cells, (size_t)config->dn_vdim,
                                      &cells)) goto oom;
            session->DN_rec[layer] = calloc(cells, sizeof(float));
            if (coli_segment_size_mul((size_t)config->dn_conv_dim,
                                      (size_t)(config->dn_convk - 1),
                                      &cells)) goto oom;
            session->DN_conv[layer] = calloc(cells, sizeof(float));
            if (!session->DN_rec[layer] || !session->DN_conv[layer]) goto oom;
        }
    }
    *session_impl = session;
    return 0;

oom:
    for (uint32_t layer = engine->layer_begin; layer < engine->layer_end;
         layer++) {
        free(session->K ? session->K[layer] : NULL);
        free(session->V ? session->V[layer] : NULL);
        free(session->DN_rec ? session->DN_rec[layer] : NULL);
        free(session->DN_conv ? session->DN_conv[layer] : NULL);
    }
    free(session->K); free(session->V);
    free(session->DN_rec); free(session->DN_conv); free(session);
    return coli_segment_adapter_error(error, error_size,
                                       "out of memory allocating Qwen3.6 state");
}

static void qwen36_segment_session_destroy(void *session_impl) {
    Qwen36SegmentSession *session = (Qwen36SegmentSession *)session_impl;
    if (!session) return;
    for (uint32_t layer = session->engine->layer_begin;
         layer < session->engine->layer_end; layer++) {
        free(session->K[layer]); free(session->V[layer]);
        free(session->DN_rec[layer]); free(session->DN_conv[layer]);
    }
    free(session->K); free(session->V);
    free(session->DN_rec); free(session->DN_conv); free(session);
}

static int qwen36_segment_session_run(void *session_impl,
                                      const ColiSegmentRunRequest *request,
                                      char *error, size_t error_size) {
    Qwen36SegmentSession *session = (Qwen36SegmentSession *)session_impl;
    if (!session || !request || request->position != session->position)
        return coli_segment_adapter_error(
            error, error_size, "Qwen3.6 Segment requires contiguous positions");
    if (request->should_cancel &&
        request->should_cancel(request->cancel_user_data))
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 Segment run cancelled");
    Qwen36SegmentEngine *engine = session->engine;
    if (request->output != request->input)
        memcpy(request->output, request->input, request->input_bytes);
    pthread_mutex_lock(&engine->run_lock);
    Model *model = &engine->model;
    model->K = session->K; model->V = session->V;
    model->DN_rec = session->DN_rec; model->DN_conv = session->DN_conv;
    model->max_t = (int)session->context_tokens;
    model->kv_len = (int)session->position;
    layers_forward_range(model, (float *)request->output, (int)request->rows,
                         (int)request->position, (int)engine->layer_begin,
                         (int)engine->layer_end, 0, NULL);
    model->K = NULL; model->V = NULL;
    model->DN_rec = NULL; model->DN_conv = NULL;
    model->kv_len = 0;
    pthread_mutex_unlock(&engine->run_lock);
    session->position += request->rows;
    return 0;
}

static int qwen36_segment_spans(
    Qwen36SegmentSession *session, uint32_t position,
    ColiSegmentStateSpan **spans_output, size_t *count_output,
    char *error, size_t error_size) {
    Cfg *config = &session->engine->model.c;
    size_t capacity = (size_t)(session->engine->layer_end -
                               session->engine->layer_begin) *
                      (size_t)(2 * config->kv_heads + 2);
    ColiSegmentStateSpan *spans = capacity
        ? calloc(capacity, sizeof(*spans)) : NULL;
    if (capacity && !spans)
        return coli_segment_adapter_error(error, error_size,
                                           "out of memory describing Qwen3.6 state");
    size_t count = 0;
    for (uint32_t layer = session->engine->layer_begin;
         layer < session->engine->layer_end; layer++) {
        if (config->is_attn[layer]) {
            size_t row_bytes = (size_t)position * config->k_head_dim *
                               q36_kv_es();
            size_t stride = (size_t)session->context_tokens *
                            config->k_head_dim;
            for (int kv = 0; kv < 2; kv++) {
                void *state = kv ? session->V[layer] : session->K[layer];
                for (int head = 0; head < config->kv_heads; head++)
                    spans[count++] = (ColiSegmentStateSpan){
                        q36_kv_ptr(state, (int64_t)(head * stride)), row_bytes};
            }
        } else {
            size_t rec_cells, conv_cells;
            if (coli_segment_size_mul((size_t)config->dn_vheads,
                                      (size_t)config->dn_kdim, &rec_cells) ||
                coli_segment_size_mul(rec_cells, (size_t)config->dn_vdim,
                                      &rec_cells) ||
                coli_segment_size_mul((size_t)config->dn_conv_dim,
                                      (size_t)(config->dn_convk - 1),
                                      &conv_cells)) {
                free(spans);
                return coli_segment_adapter_error(error, error_size,
                                                   "Qwen3.6 state size overflow");
            }
            spans[count++] = (ColiSegmentStateSpan){
                session->DN_rec[layer], rec_cells * sizeof(float)};
            spans[count++] = (ColiSegmentStateSpan){
                session->DN_conv[layer], conv_cells * sizeof(float)};
        }
    }
    *spans_output = spans; *count_output = count;
    return 0;
}

static int qwen36_segment_session_snapshot(
    void *session_impl, ColiSegmentWriteFn write_fn, void *write_user_data,
    char *error, size_t error_size) {
    Qwen36SegmentSession *session = (Qwen36SegmentSession *)session_impl;
    ColiSegmentStateSpan *spans = NULL; size_t count = 0, payload_bytes;
    if (!session || qwen36_segment_spans(session, session->position, &spans,
                                         &count, error, error_size) ||
        coli_segment_spans_size(spans, count, &payload_bytes)) {
        free(spans);
        return coli_segment_adapter_error(error, error_size,
                                           "Qwen3.6 snapshot size overflow");
    }
    ColiSegmentSnapshotHeader header;
    coli_segment_snapshot_header_init(
        &header, "qwen36", session->engine->layer_begin,
        session->engine->layer_end, session->context_tokens, session->position,
        payload_bytes, coli_segment_spans_hash(spans, count));
    int result = coli_segment_stream_write(
        write_fn, write_user_data, &header, sizeof(header), error, error_size);
    if (!result)
        result = coli_segment_spans_write(spans, count, write_fn,
                                          write_user_data, error, error_size);
    free(spans);
    return result;
}

static int qwen36_segment_session_restore(
    void *session_impl, ColiSegmentReadFn read_fn, void *read_user_data,
    char *error, size_t error_size) {
    Qwen36SegmentSession *session = (Qwen36SegmentSession *)session_impl;
    ColiSegmentSnapshotHeader header;
    if (!session || coli_segment_stream_read(read_fn, read_user_data, &header,
                                             sizeof(header), error, error_size))
        return -1;
    ColiSegmentStateSpan *spans = NULL; size_t count = 0, payload_bytes;
    if (qwen36_segment_spans(session, header.position, &spans, &count,
                             error, error_size) ||
        coli_segment_spans_size(spans, count, &payload_bytes) ||
        coli_segment_snapshot_header_valid(
            &header, "qwen36", session->engine->layer_begin,
            session->engine->layer_end, session->context_tokens, payload_bytes,
            error, error_size)) {
        free(spans); return -1;
    }
    int result = coli_segment_spans_restore(
        spans, count, header.payload_hash, read_fn, read_user_data,
        error, error_size);
    free(spans);
    if (!result) session->position = header.position;
    return result;
}

static const ColiSegmentAdapter qwen36_segment_adapter = {
    sizeof(ColiSegmentAdapter), COLI_SEGMENT_ABI_VERSION, "qwen36",
    qwen36_segment_engine_open, qwen36_segment_engine_destroy,
    qwen36_segment_session_create, qwen36_segment_session_destroy,
    qwen36_segment_session_run, qwen36_segment_session_snapshot,
    qwen36_segment_session_restore, {0}
};

int coli_qwen36_segment_adapter_register(void) {
    return coli_segment_adapter_register(&qwen36_segment_adapter);
}
#endif /* COLI_SEGMENT_ADAPTER */

#ifdef COLI_EDGE_ADAPTER
/* ---------- engine-owned model Edge adapter --------------------------- */

typedef struct {
    Model model;
} Qwen36EdgeEngine;

static void qwen36_edge_tokenizer_destroy(void) {
    for (int item = 0; item < g_tok_n; item++) free(g_tok[item]);
    free(g_tok); g_tok = NULL; g_tok_n = 0;
    for (int slot = 0; slot < g_merge.cap; slot++)
        if (g_merge.used && g_merge.used[slot]) free(g_merge.keys[slot]);
    free(g_rev.keys); free(g_rev.vals); free(g_rev.used);
    free(g_merge.keys); free(g_merge.vals); free(g_merge.used);
    memset(&g_rev, 0, sizeof(g_rev)); memset(&g_merge, 0, sizeof(g_merge));
    for (int item = 0; item < g_nspecial; item++) free(g_sp_str[item]);
    free(g_sp_str); free(g_sp_id); free(g_sp_len);
    g_sp_str = NULL; g_sp_id = NULL; g_sp_len = NULL; g_nspecial = 0;
}

static void qwen36_edge_engine_destroy(void *engine_impl) {
    Qwen36EdgeEngine *engine = (Qwen36EdgeEngine *)engine_impl;
    if (!engine) return;
    free(engine->model.embed);
    qw_free(&engine->model.lm_head);
    free(engine->model.final_norm);
    free(engine->model.c.is_attn);
    st_destroy(&engine->model.S);
    qwen36_edge_tokenizer_destroy();
    free(engine);
}

static int qwen36_edge_engine_open(
    void **engine_impl, ColiEdgeCapabilities *capabilities,
    const ColiEdgeEngineOptions *options, char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options)
        return coli_edge_adapter_error(error, error_size,
                                       "invalid Qwen3.6 Edge open");
    *engine_impl = NULL;
    if (options->backend_mask &&
        (options->backend_mask & ~COLI_EDGE_CAP_CPU))
        return coli_edge_adapter_error(error, error_size,
                                       "Qwen3.6 Edge supports CPU only");
    /* qwen36.c's production tokenizer is process-global. The Edge runtime
     * makes that limitation explicit instead of silently cross-wiring two
     * model vocabularies in one process. Lumabri hosts one active model per
     * chatter process; a future tokenizer refactor can lift this restriction. */
    if (g_tok)
        return coli_edge_adapter_error(error, error_size,
                                       "a Qwen3.6 tokenizer is already active");
    Qwen36EdgeEngine *engine = calloc(1, sizeof(*engine));
    if (!engine)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory opening Qwen3.6 Edge");
    load_cfg(&engine->model.c, options->model_dir);
    int config_layers = engine->model.c.n_layers;
    load_meta(&engine->model.c, options->model_dir);
    validate_cfg(&engine->model.c, config_layers);
    st_init(&engine->model.S, options->model_dir);
    Cfg *config = &engine->model.c;
    engine->model.embed = load_t_n(
        &engine->model, "model.embed_tokens.weight",
        (int64_t)config->vocab * config->hidden);
    /* quantize=0: this engine never ran the old post-hoc qdw_register pass
     * either (only main()'s static Model did), so lm_head stays f32-only here,
     * exactly as before. */
    load_tq(&engine->model, "lm_head.weight", config->hidden, config->vocab, 0, "lmhead", &engine->model.lm_head);
    engine->model.final_norm = load_norm_n(
        &engine->model, "model.norm.weight", config->hidden);
    int probe_layer = 0;   /* the first layer with experts: Flint's first layers are dense */
    while (probe_layer + 1 < config->n_layers && q36_dense_l(config, probe_layer)) probe_layer++;
    engine->model.quant_bits = container_layer_is_int4(&engine->model, probe_layer) ? 4 : 8;
    char tokenizer_path[4096];
    snprintf(tokenizer_path, sizeof(tokenizer_path), "%s/tokenizer.json",
             options->model_dir);
    load_tokenizer(tokenizer_path);
    if (!g_tok) {
        qwen36_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error, error_size,
                                       "cannot load Qwen3.6 tokenizer");
    }
    uint64_t cells = (uint64_t)config->vocab * config->hidden;
    uint64_t resident = (2u * cells + (uint64_t)config->hidden) * sizeof(float);
    if (options->memory_limit_bytes && resident > options->memory_limit_bytes) {
        qwen36_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error, error_size,
                                       "Qwen3.6 Edge exceeds memory limit");
    }

    memset(capabilities, 0, sizeof(*capabilities));
    capabilities->struct_size = sizeof(*capabilities);
    capabilities->abi_version = COLI_EDGE_ABI_VERSION;
    capabilities->flags = COLI_EDGE_CAP_TOKENIZE |
                          COLI_EDGE_CAP_DETOKENIZE |
                          COLI_EDGE_CAP_GREEDY | COLI_EDGE_CAP_LOGITS |
                          COLI_EDGE_CAP_CPU;
    coli_edge_capability_string(capabilities->engine_id,
                                sizeof(capabilities->engine_id), "qwen36");
    coli_edge_capability_string(capabilities->state_schema,
                                sizeof(capabilities->state_schema),
                                "qwen36/kv-deltanet-conv-f32-v1");
    snprintf(capabilities->numeric_class,
             sizeof(capabilities->numeric_class),
             "qwen36/f32-int%d/cpu-v1", engine->model.quant_bits);
    coli_edge_capability_string(capabilities->tokenizer_class,
                                sizeof(capabilities->tokenizer_class),
                                "qwen36/hf-byte-bpe-v1");
    capabilities->state_dtype = COLI_EDGE_DTYPE_F32;
    capabilities->state_width = (uint32_t)config->hidden;
    capabilities->vocab_size = (uint32_t)config->vocab;
    capabilities->max_batch_rows = 128;
    capabilities->max_context_tokens = QWEN36_ATTN_MAX_CTX;
    capabilities->num_layers = (uint32_t)config->n_layers;
    capabilities->bos_token_id = -1;
    capabilities->eos_token_id = -1;
    capabilities->resident_bytes = resident;
    *engine_impl = engine;
    return 0;
}

static int qwen36_edge_tokenize(
    void *engine_impl, const char *text, size_t text_bytes,
    int32_t *token_ids, size_t token_capacity, size_t *token_count,
    char *error, size_t error_size) {
    (void)engine_impl;
    if (!text || !token_count || text_bytes > INT_MAX)
        return coli_edge_adapter_error(error, error_size,
                                       "invalid Qwen3.6 tokenizer input");
    char *copy = malloc(text_bytes + 1u);
    if (!copy)
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory tokenizing Qwen3.6 text");
    memcpy(copy, text, text_bytes); copy[text_bytes] = '\0';
    int *ids = NULL, count = 0;
    encode_text(copy, &ids, &count);
    free(copy);
    if (count < 0 || (token_ids && token_capacity < (size_t)count)) {
        free(ids);
        return coli_edge_adapter_error(error, error_size,
                                       "Qwen3.6 token output buffer is too small");
    }
    *token_count = (size_t)count;
    if (token_ids)
        for (int item = 0; item < count; item++) token_ids[item] = ids[item];
    free(ids);
    return 0;
}

static int qwen36_edge_detokenize(
    void *engine_impl, const int32_t *token_ids, size_t token_count,
    char *text, size_t text_capacity, size_t *text_bytes,
    char *error, size_t error_size) {
    (void)engine_impl;
    if (!token_ids || !token_count || !text_bytes || token_count > INT_MAX ||
        token_count > (SIZE_MAX - 1u) / 255u ||
        token_count > ((size_t)INT_MAX - 1u) / 255u)
        return coli_edge_adapter_error(error, error_size,
                                       "invalid Qwen3.6 detokenizer input");
    int *ids = malloc(token_count * sizeof(*ids));
    size_t capacity = token_count * 255u + 1u;
    char *temporary = malloc(capacity);
    if (!ids || !temporary) {
        free(temporary); free(ids);
        return coli_edge_adapter_error(error, error_size,
                                       "out of memory detokenizing Qwen3.6 tokens");
    }
    for (size_t item = 0; item < token_count; item++) ids[item] = token_ids[item];
    int count = decode_range(ids, 0, (int)token_count,
                             temporary, (int)capacity);
    free(ids);
    *text_bytes = (size_t)count;
    if (text && text_capacity < (size_t)count + 1u) {
        free(temporary);
        return coli_edge_adapter_error(error, error_size,
                                       "Qwen3.6 text output buffer is too small");
    }
    if (text) memcpy(text, temporary, (size_t)count + 1u);
    free(temporary);
    return 0;
}

static int qwen36_edge_embed(void *engine_impl,
                             const ColiEdgeEmbedRequest *request,
                             char *error, size_t error_size) {
    Qwen36EdgeEngine *engine = (Qwen36EdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *output = (float *)request->output;
    for (uint32_t row = 0; row < request->rows; row++) {
        int token = request->token_ids[row];
        if (token < 0 || token >= config->vocab)
            return coli_edge_adapter_error(error, error_size,
                                           "Qwen3.6 token ID is out of range");
        memcpy(output + (size_t)row * config->hidden,
               engine->model.embed + (size_t)token * config->hidden,
               (size_t)config->hidden * sizeof(float));
    }
    return 0;
}

static int qwen36_edge_select(void *engine_impl,
                              const ColiEdgeSelectRequest *request,
                              char *error, size_t error_size) {
    Qwen36EdgeEngine *engine = (Qwen36EdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *normalized = falloc(config->hidden);
    float *logits = falloc(config->vocab);
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(logits); free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Qwen3.6 Edge selection cancelled");
        }
        rmsnorm_row(normalized, input + (size_t)row * config->hidden,
                    engine->model.final_norm, config->hidden, config->eps);
        matmul_d(logits, normalized, &engine->model.lm_head,
                 1, config->hidden, config->vocab);
        if (coli_edge_argmax(logits, (uint32_t)config->vocab,
                            &request->token_ids[row],
                            request->scores ? &request->scores[row] : NULL)) {
            free(logits); free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Qwen3.6 Edge head failed");
        }
    }
    free(logits); free(normalized);
    return 0;
}

static int qwen36_edge_logits(void *engine_impl,
                              const ColiEdgeLogitsRequest *request,
                              char *error, size_t error_size) {
    Qwen36EdgeEngine *engine = (Qwen36EdgeEngine *)engine_impl;
    Cfg *config = &engine->model.c;
    float *normalized = falloc(config->hidden);
    const float *input = (const float *)request->input;
    for (uint32_t row = 0; row < request->rows; row++) {
        if (request->should_cancel &&
            request->should_cancel(request->cancel_user_data)) {
            free(normalized);
            return coli_edge_adapter_error(error, error_size,
                                           "Qwen3.6 Edge logits cancelled");
        }
        rmsnorm_row(normalized, input + (size_t)row * config->hidden,
                    engine->model.final_norm, config->hidden, config->eps);
        matmul_d(request->logits + (size_t)row * config->vocab,
                 normalized, &engine->model.lm_head,
                 1, config->hidden, config->vocab);
    }
    free(normalized);
    return 0;
}

static const ColiEdgeAdapter qwen36_edge_adapter = {
    sizeof(ColiEdgeAdapter), COLI_EDGE_ABI_VERSION, "qwen36",
    qwen36_edge_engine_open, qwen36_edge_engine_destroy,
    qwen36_edge_tokenize, qwen36_edge_detokenize,
    qwen36_edge_embed, qwen36_edge_select, qwen36_edge_logits, {0}
};

int coli_qwen36_edge_adapter_register(void) {
    return coli_edge_adapter_register(&qwen36_edge_adapter);
}
#endif /* COLI_EDGE_ADAPTER */
