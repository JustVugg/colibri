/* qwen36_tier.c -- CUDA VRAM expert tier for the qwen36 engine. See header. */
#ifdef COLI_CUDA
#include "backend_names.h"   /* COLI_GPU_TAG and the other words a message uses for the device */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#ifdef __linux__
#include <unistd.h>
#include <sys/syscall.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "qwen36_tier.h"
#ifdef COLI_SYCL
#include "qwen36_route_policy.h"
#endif
#include "backend_cuda.h"
#include "tier.h"

#define QT_MAX_DEV 8
/* Max rows in one issued group = max topk. The stride of a device's input
 * replica block, the width of every per-device row array and the topk clamp
 * must all agree: #1339 was three of these disagreeing, each spelling the
 * same literal 32 separately. Name it once. */
#define QT_MAX_ROWS 32
#define QT_QCAP 48            /* upload queue depth (staging ~1.6 MB/entry) */
#define QT_CHG_CAP 512        /* residency changes the chain reads between two of its forwards */
#define QT_PM_CAP 4096        /* a step's misses the chain may promote */
#define QT_CONV_DECAY 1024    /* ticks between halvings of the conversation's counts */

typedef struct {
    ColiCudaTensor *tg, *tu, *td;
    uint32_t heat;
    uint32_t conv;   /* this conversation's routes (qt_chain_count), halved every QT_CONV_DECAY ticks */
    uint8_t resident, queued, planned;
    /* raw RAM pointers (slots are never evicted when cap==n_experts) -- lets
     * warmstart, lookahead and LFRU swaps run without an engine callback */
    const uint8_t *g4,*u4,*d4; const float *gs,*us,*ds;
    /* the host pool (qt_note_host): g4 and gs page-locked for the device's copies */
    uint8_t hreg;
    int aslot;   /* a GGUF's arena slot on its device, plus one (0: none) */
} QSlot;

typedef struct {
    int layer, eid;
    uint8_t *w; float *s;
    int v_layer, v_eid;
#ifdef COLI_SYCL
    int replace;   /* adaptive promotion: old slot index + 1, kept live until completion */
#endif
} QtUpload;

static struct {
    int on, nl, ne, D, Ih, topk, ndev;
    int egs; size_t sc_gu, sc_d;   /* expert group size + per-matrix scale counts (gs64) */
    /* Formato dei pesi che il tier spedisce in VRAM: 4 = int4 raggruppato
     * (container gs64), 1 = int8 per-riga. Prima era cablato a 4 in ogni punto,
     * e su un container int8 -- dove s->g4 e' NULL perche' non c'e' nulla da
     * impacchettare -- il tier riservava budget, marcava planned=1 e non
     * promuoveva mai niente, senza dire una parola (#1331). backend_cuda sa
     * gia' leggere fmt=1: mancava solo che glielo offrissimo. */
    int wfmt;
    int dev[QT_MAX_DEV];
    size_t budget[QT_MAX_DEV], used[QT_MAX_DEV];
    size_t exp_bytes;                     /* estimated VRAM bytes per expert */
    QSlot *slot;                          /* [nl*ne] */
    pthread_mutex_t mx;
    pthread_t th;
    int th_stop, waiters;
    /* upload ring with staging copies */
    QtUpload q[QT_QCAP];
#ifdef COLI_SYCL
    int packed, adaptive, spare, group_promote;
    int q38_split;
    uint8_t *q38_home;  /* initial priority order frozen for the lifetime of the arenas */
    int *layer_live; /* SYCL native INT4. Counts published entries only, under G.mx. */
    uint8_t *batch_scratch;       /* one pageable expert, serialized by issue_open */
    int batch_slot[QT_MAX_DEV];   /* transient expert, arena slot plus one, outside the free list */
    int batch_rows[QT_MAX_DEV];   /* high water of the backend's reusable group scratch */
    uint64_t batches, batch_slots, forecasts, landed;
#endif
    int qh, qt_, qn;
    int inflight;   /* enqueued and not yet resident. qn frees the ring slot at
                     * dequeue, BEFORE the backend copies anything, so "queue
                     * empty" says nothing about the last expert; qt_fill_wait
                     * needs this separate completion count (#1360). */
    pthread_cond_t cv;
    /* statistics */
    uint64_t hits[QT_MAX_DEV], miss, uploads, q_full_skips;
    /* issue state of the (single) decode thread */
    int is_cnt[QT_MAX_DEV];
    int is_k[QT_MAX_DEV][QT_MAX_ROWS];
    float *is_x; size_t is_x_floats;      /* QT_MAX_ROWS*D input replicas per device */
    /* M3 */
    int *fill_order; int fill_cur;        /* warmstart order (heat desc) */
    uint8_t *off;                         /* layers without experts (qt_layer_off): never planned */
    int issue_open;                       /* guard: no tensor_free while a group is in flight */
    pthread_cond_t cv_take;               /* signals qt_take done + queue space */
    uint64_t tick, swaps, inplace, pf_hits, pf_notes;
    uint32_t *heat0;                      /* heat table loaded from HEAT_FILE */
    /* re-plan (qt_replan): pending (candidate, victim) slot-index pairs, drained on the decode ticks */
    int *rp_c, *rp_v; int rp_n, rp_i; uint64_t rp_planned, rp_done;
    /* evicted-expert ring for qt_evicted_take (slot indices) */
    int *ev; int ev_h, ev_n;
    /* qt_stats_mark: counters at the prefill/decode boundary */
    uint64_t mk_hits, mk_miss; int mk_on;
    /* the dense chain's routed experts (qt_chain_*): residency changes counted, and its
     * forwards in flight, which no swap may touch the tensors of */
    unsigned epoch; int chain_hold, nres;
    /* the uploader is inside device calls (an allocation, a copy, a free): a chain that holds
     * the tier waits for them to end before its forward (qt_chain_hold) */
    int uploading;
    /* the chain's promotions (qt_chain_promote): this step's misses, their draw, how many moved and
     * landed; the residency changes since the chain last read them (qt_chain_changes; chg_over:
     * more than the ring holds, or a change the ring does not describe) */
    int *pm; int pm_n, pm_cap; uint32_t rng; uint64_t promos, promo_done;
    int chg[QT_CHG_CAP]; int chg_n, chg_over, chg_on;
} G;
#define QT_EV_CAP 8192

/* Count parked callers so shutdown can reclaim their shared storage safely. */
static void wait_take_locked(void){
    G.waiters++;
    pthread_cond_wait(&G.cv_take,&G.mx);
    if(--G.waiters==0 && G.th_stop) pthread_cond_broadcast(&G.cv_take);
}

static QSlot *qs(int layer, int eid){ return &G.slot[(size_t)layer*G.ne + eid]; }
/* G.mx held: every change of residency goes through here (qt_chain_epoch) */
static void res_set(QSlot *s, int r){
    if(s->resident==r) return;
    s->resident=(uint8_t)r; G.epoch++; G.nres += r ? 1 : -1;
#ifdef COLI_SYCL
    if(G.layer_live) G.layer_live[(s-G.slot)/G.ne] += r ? 1 : -1;
#endif
    if(G.chg_on){ if(G.chg_n<QT_CHG_CAP) G.chg[G.chg_n++]=(int)(s-G.slot); else G.chg_over=1; }
}
/* Expert homes. Default: expert eid lives on device index eid % ndev in every
 * layer (each layer's group joins across the cards). QT_HOME=layer: every
 * expert of layer l lives on one device, chosen per layer range, so a token
 * runs each layer on one card and the cards form a pipeline -- no per-layer
 * join, which on unequal cards is what the slower one paced (measured: take
 * 5.2 ms/token on two cards against 0.2 on one). */
static int home2(int layer, int eid);
static void evict_note_locked(int gi);

/* Copy mode (G_stream): the fp8 experts (qt_init_fp8), and any format when the
 * RAM holds fewer than every expert of a layer (cap < n_experts): its slots are
 * recycled then, exactly the Qwen3.8 case, so the tier copies what it takes
 * while the bytes pass by. Before, qwen36 refused the tier outright below full
 * residency, and a 32 GB box with a 4 GB card ran the CPU alone (#2090). */
static int G_stream;
static uint32_t G_cold_heat[QT_MAX_DEV];   /* copy mode: the coldest resident's heat a device (UINT32_MAX: none), each tick */
/* No expert format the tier takes (the mixed layout, int8 with grouped scales,
 * experts=cpu): the devices still take the dense trunk, which is read on every
 * token. Before, each of these switched the trunk off as well. */
static int G_trunk_only;
static int G_chain_own;   /* qt_chain_own: the arena's experts are the dense chain's to move */
/* Where the engine's int4 bytes come from (qt_source_planar): 0 = the
 * container's signed pairs, 1 = expert_ffn.h's planar blocks, the layout the
 * engine keeps in RAM when its shared kernel computes the CPU's experts. */
static int G_src_planar;
/* qt_note_copies: the bytes qt_note hands over live only for the call (an engine whose RAM slots
 * get recycled, or that converts into a buffer of its own), so the tier copies them as they pass,
 * the streaming mode, even with every expert in RAM */
static int G_note_copy;
/* A GGUF's experts (qt_init_gguf): the file's rows, padded to words on the device, gate and
 * up of ggml type G_gtg[l] and down of G_gtd[l] in layer l (the types change from layer to
 * layer in published files), fmt 100 + type (cuda_bd.cuh); no scale arrays. G.wfmt QT_GGUF. */
#define QT_GGUF 100
static int *G_gtg, *G_gtd, G_gguf_init, G_gguf_copy;   /* G_gguf_copy: the rows qt_note hands over live only for the call */
static size_t *G_gmb, *G_gmbd;          /* a gate (or up) matrix's bytes and a down's, per layer */
/* A GGUF's experts in one arena a device: slots of G_aslot bytes, an expert's gate, up and
 * down rows (padded to words) at 0, G_aoff_u, G_aoff_d, any layer's types in any slot. A
 * cudaMalloc a matrix rounded each up to the allocator's granularity (Qwen3.6 Q4_K's 576 KiB
 * gate took 1 MiB: 3 MiB an expert for 2.0 of bytes, a third fewer experts held), and a swap
 * into another layer's types freed and allocated, synchronising the device; a slot does
 * neither. Off when the backend lacks coli_cuda_tensor_upload_at or the arena is refused. */
static void *G_arena[QT_MAX_DEV];
static int *G_afree[QT_MAX_DEV], G_anfree[QT_MAX_DEV], G_aslots[QT_MAX_DEV], G_arena_on;
static int G_slots_lost;   /* slots a refused promotion batch left out of use (qt_chain_promote_done, ok -1) */
static size_t G_aslot, G_aoff_u, G_aoff_d;
/* int4 experts with group scales (G.wfmt 4, G.egs) in the same arena (G_int4_arena): a slot holds gate, up and down,
 * each its weights then its scales (coli_cuda_tensor_upload_g_at), at G_aoff_u and G_aoff_d; QT_INT4_ARENA=0 off */
static int G_int4_arena;
/* Two arenas for the native int4 experts exist side by side and never both at once (qt_init): upstream's
 * G_int4_arena above, where the backend has coli_cuda_tensor_upload_g_at (CUDA), and G_nat_arena below, where it
 * has coli_cuda_slot_fill_s4 and coli_cuda_tensor_at_g (the SYCL build). G_int4_arena is asked first. */
/* The native int4 format with grouped scales in the same arena (COLI_CUDA_EXPERT_ARENA=1; off by default):
 * a slot holds an expert's three matrices back to back, as the staging has them, and their scales from
 * G_aoff_s. One copy for the weights and one for the scales where an upload a matrix made two device
 * allocations and two waited copies each (coli_cuda_slot_fill_s4, coli_cuda_tensor_at_g). */
static int G_nat_arena;
/* Only SYCL uses adaptive placement. CUDA/HIP retain the original
 * promotion policy unless the new COLI_CUDA_EXPERT_ARENA was selected. */
#ifdef COLI_SYCL
#define QT_TRACK_SLOTS 1
#define QT_DIRECT_PROMOTION_OFF (G.adaptive && !G.group_promote)
#define QT_ADAPTIVE_ON (G.adaptive)
#else
#define QT_TRACK_SLOTS (G_nat_arena)
#define QT_DIRECT_PROMOTION_OFF 0
#define QT_ADAPTIVE_ON 0
#endif
static size_t G_aoff_s;
/* The fp8-e4m3 experts (Qwen3.8; always copy mode) in the same arena, under the same switch. A slot is the
 * staging's own layout: gate | up | down, a byte an element, then the three block-scale tables (gate, up,
 * down) from G_aoff_s. An expert goes up as ONE copy of its slot (coli_cuda_pipe_upload) and three views
 * over it (coli_cuda_tensor_at_f8), where three uploads made six device allocations and six waited copies;
 * a swap refills the victim's slot. The staging is one block of a slot's layout, from the page-locked pool
 * at 2 (swaps too: copy mode stages every expert in enqueue_locked) or one malloc. */
static int qt_f8_slotted(void){ return G_nat_arena && G.wfmt==8; }
/* COLI_CUDA_EXPERT_ARENA=2: the warm start's staging in page-locked host memory as well, and outside the lock.
 * A pool of QT_STG_N buffers of a slot's layout (coli_cuda_host_alloc: host USM), so the copy to the card is
 * the device's own: from pageable memory it passed through a copy on the uploader's thread, about 7 GB/s
 * whatever the size of a call. And enqueue_staged repacks an expert with G.mx released, where enqueue_locked
 * stages one expert at a time under it (more loader threads then only added contention: 3.9 s with 16,
 * 7.6 s with 32, 12.0 s with 64 on a Max 1100). One device only; a buffer the pool cannot give, and every
 * swap, stage as before. */
#define QT_STG_N (QT_QCAP + 1 + 64)
static uint8_t *G_stg;
static size_t G_stg_sz;                 /* the pool's buffer size (G_aslot when it was made: a later tier may differ) */
static int G_stg_free[QT_STG_N], G_stg_nfree, G_stg_dev = -1, G_stg_want;
static int G_stg_closing;               /* qt_stg_down found buffers out: the pool is kept, none handed out */
static unsigned long long G_stg_used;   /* experts staged through the pool (tests, the summary) */
static pthread_mutex_t G_stg_mx = PTHREAD_MUTEX_INITIALIZER;
static int qt_stg_owns(const void *w){
    /* Pageable fallbacks need not belong to the staging allocation. */
    return G_stg && (uintptr_t)w>=(uintptr_t)G_stg &&
           (uintptr_t)w-(uintptr_t)G_stg < (size_t)QT_STG_N*G_stg_sz;
}
static uint8_t *qt_stg_take(void){
    uint8_t *b=NULL;
    pthread_mutex_lock(&G_stg_mx);
    if(G_stg && !G_stg_closing && G_stg_nfree>0){ b=G_stg + (size_t)G_stg_free[--G_stg_nfree]*G_stg_sz; G_stg_used++; }
    pthread_mutex_unlock(&G_stg_mx);
    return b;
}
/* an expert's staging back: the pool's buffer to the pool (its scales are inside it), malloc's to free */
static void qt_stg_release(uint8_t *w, float *sc){
    if(qt_stg_owns(w)){
        pthread_mutex_lock(&G_stg_mx);
        G_stg_free[G_stg_nfree++]=(int)((size_t)(w - G_stg)/G_stg_sz);
        pthread_mutex_unlock(&G_stg_mx);
    } else if(qt_f8_slotted()) free(w);   /* one block of a slot's layout: the scales are inside it */
    else { free(w); free(sc); }
}
/* the pool back to the device -- unless a buffer is still out. qt_shutdown first waits for the threads staging
 * an expert outside the tier's lock (enqueue_staged counts them in G.waiters), so a buffer still out then is one
 * nobody is writing; it is kept all the same: no buffer is handed out from now on, a release still lands in it,
 * the device stays open for it (qt_shutdown), and the next qt_init or the process's exit returns it. */
static void qt_stg_down(void){
    pthread_mutex_lock(&G_stg_mx);
    if(G_stg && G_stg_nfree<QT_STG_N) G_stg_closing=1;
    else {
        if(G_stg) coli_cuda_host_free(G_stg_dev, G_stg);
        G_stg=NULL; G_stg_nfree=0; G_stg_dev=-1; G_stg_closing=0;
    }
    pthread_mutex_unlock(&G_stg_mx);
}
static size_t qt_pad256(size_t b){ return (b + 255) / 256 * 256; }
/* Exact slots (qt_gguf_exact_slots, one device): each expert in the room of its own layer's
 * matrices (G_lsl bytes, up and down at G_lou and G_lod), carved from one allocation of the
 * budget as the warm start fills it, a freed slot kept for the next expert of its size. A slot
 * of the largest layer's left Flint UD-Q3_K_XL's average expert 18 % of it unused, UD-Q4_K_XL's
 * 28 % (2.45 MB slots for 1.91 MB): on an RTX PRO 4000 the card held 8140 of its 12032 experts.
 * The budget counts each expert at its slot (qt_ebytes); a swap pairs slots of one size. The
 * qwen38 chain takes the arena over by qt_chain_arena_exact and pairs its promotions by size class. */
static int G_exact_want, G_exact;
static size_t *G_lsl, *G_lou, *G_lod, G_lsl_min, G_abump;
static int *G_lcls, G_ncls;                 /* a layer's size class, of G_ncls */
static size_t **G_cfree; static int *G_cnfree, *G_ccap;   /* a class's freed slots (byte offsets) */
void qt_gguf_exact_slots(int on){ G_exact_want = on; }
static size_t qt_ebytes(int layer){ return G_exact ? G_lsl[layer] : G.exp_bytes; }
static size_t qt_ebytes_min(void){ return G_exact ? G_lsl_min : G.exp_bytes; }
/* a slot for an expert of layer l in the exact arena: a freed one of its size, else carved; -1 none */
static long long qt_slot_take(int l){
    int c = G_lcls[l];
    if (G_cnfree[c] > 0) return (long long)G_cfree[c][--G_cnfree[c]];
    if (G_abump + G_lsl[l] > (size_t)G_aslots[0] * 256u) return -1;
    long long o = (long long)G_abump; G_abump += G_lsl[l];
    return o;
}
static void qt_slot_give(int l, size_t off){
    int c = G_lcls[l];
    if (G_cnfree[c] == G_ccap[c]) {
        int nc = G_ccap[c] ? 2 * G_ccap[c] : 64;
        size_t *f = realloc(G_cfree[c], (size_t)nc * sizeof *f);
        if (!f) return;   /* the slot is lost to the arena, not to correctness */
        G_cfree[c] = f; G_ccap[c] = nc;
    }
    G_cfree[c][G_cnfree[c]++] = off;
}
/* A swap writes the newcomer into the victim's device buffers: a GGUF's layers of other types
 * have buffers of other sizes, and freeing them for a new upload synchronises the device,
 * which a dense chain's hybrid layer (the device waiting for the host's word, the host's next
 * launch waiting for the free) turns into a deadlock. So without the arena (whose slots take
 * any layer's types in place) a GGUF's swaps pair same-typed layers. */
#ifdef COLI_SYCL
/* A single eviction from a complete layer adds a host dependency to
 * every subsequent step. Protect it even if its coldest expert is idle.
 * Capacity reductions for KV have a separate, unconditional path. */
static int protected_layer(int layer){
    return G.layer_live && G.layer_live[layer]==G.ne;
}
#else
static int protected_layer(int layer){ (void)layer; return 0; }
#endif
static int swap_ok(int cand_layer, int victim_layer){
    if(protected_layer(victim_layer)) return 0;
    if(G_exact) return G_lsl[cand_layer]==G_lsl[victim_layer];   /* the victim's slot holds the newcomer's matrices */
    return G.wfmt!=QT_GGUF || G_arena_on || (G_gtg[cand_layer]==G_gtg[victim_layer] && G_gtd[cand_layer]==G_gtd[victim_layer]);
}
/* bytes of one gate (or up) matrix and of one down matrix as the staging holds them */
static size_t qt_mb_gu(int layer){ return G.wfmt==QT_GGUF ? G_gmb[layer] : (size_t)G.D*G.Ih/(G.wfmt==4?2:1); }
static size_t qt_mb_d(int layer){ return G.wfmt==QT_GGUF ? G_gmbd[layer] : (size_t)G.D*G.Ih/(G.wfmt==4?2:1); }
void qt_source_planar(int on){ G_src_planar = on ? 1 : 0; }
void qt_note_copies(int on){ G_note_copy = on ? 1 : 0; }

/* One planar block (64 elements in 32 bytes: byte k = element k low, k+32
 * high, both v+8) as the backend's offset-binary pairs (byte j = element 2j
 * low, 2j+1 high, both v+8): the same 32 bytes in pair order, no sign change.
 * noinline: inlined three times into stage(), GCC 13 at -O3 -march=native took
 * over 2 GB and 150 s to compile this file (0.76 s and 68 MB without). */
__attribute__((noinline))
static void planar_to_pairs(uint8_t *dst, const uint8_t *src, size_t bytes){
    size_t b=0;
#if defined(__AVX2__)
    const __m256i m0f=_mm256_set1_epi16(0x000F), mf0=_mm256_set1_epi16(0x00F0);
    for(; b+32<=bytes; b+=32){
        __m256i v=_mm256_loadu_si256((const __m256i*)(src+b)), v4=_mm256_srli_epi16(v,4);
        __m256i lo=_mm256_or_si256(_mm256_and_si256(v,m0f), _mm256_and_si256(v4,mf0));
        __m256i hi=_mm256_or_si256(_mm256_and_si256(v4,m0f), _mm256_and_si256(_mm256_srli_epi16(v,8),mf0));
        _mm256_storeu_si256((__m256i*)(dst+b), _mm256_permute4x64_epi64(_mm256_packus_epi16(lo,hi),0xD8));
    }
#endif
    for(; b<bytes; b+=32){
        const uint8_t *p=src+b; uint8_t *q=dst+b;
        for(int j=0;j<16;j++){
            q[j]    = (uint8_t)((p[2*j]&0x0F) | (p[2*j+1]<<4));
            q[16+j] = (uint8_t)((p[2*j]>>4)   | (p[2*j+1]&0xF0));
        }
    }
}

#ifdef COLI_SYCL
#include "qwen36_int4_signed.h"
#else
/* The same 32-byte planar blocks as the device's signed pairs: XOR 0x88 is the
 * offset-to-signed step the upload otherwise runs on the device after its copy
 * (offset_to_signed_s4), done here because the chain copies straight into the
 * victim's buffers. bytes is whole blocks: a matrix of int4 groups of 64. */
__attribute__((noinline))
static void planar_to_pairs_signed(uint8_t *dst, const uint8_t *src, size_t bytes){
    size_t b=0;
#if defined(__AVX2__)
    const __m256i m0f=_mm256_set1_epi16(0x000F), mf0=_mm256_set1_epi16(0x00F0), x88=_mm256_set1_epi8((char)0x88);
    for(; b+32<=bytes; b+=32){
        __m256i v=_mm256_loadu_si256((const __m256i*)(src+b)), v4=_mm256_srli_epi16(v,4);
        __m256i lo=_mm256_or_si256(_mm256_and_si256(v,m0f), _mm256_and_si256(v4,mf0));
        __m256i hi=_mm256_or_si256(_mm256_and_si256(v4,m0f), _mm256_and_si256(_mm256_srli_epi16(v,8),mf0));
        __m256i pk=_mm256_permute4x64_epi64(_mm256_packus_epi16(lo,hi),0xD8);
        _mm256_storeu_si256((__m256i*)(dst+b), _mm256_xor_si256(pk,x88));
    }
#endif
    for(; b<bytes; b+=32){
        const uint8_t *p=src+b;
        uint8_t tmp[32];
        for(int j=0;j<16;j++){
            tmp[j]    = (uint8_t)(((p[2*j]&0x0F) | (p[2*j+1]<<4)) ^ 0x88);
            tmp[16+j] = (uint8_t)(((p[2*j]>>4)   | (p[2*j+1]&0xF0)) ^ 0x88);
        }
        memcpy(dst+b, tmp, 32);
    }
}
#endif

/* Staging: packed int4 (g|u|d) two's-complement -> offset-binary (XOR 0x88,
 * the upload format of backend_cuda fmt=2), or planar -> pairs, + copy the
 * scales (gs|us|ds). */
static void stage(uint8_t *dw, float *dsc, int layer,
                  const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
                  const float *gs,const float *us,const float *ds){
    size_t mb = (size_t)G.D*G.Ih/(G.wfmt==4?2:1);
    if(G.wfmt==QT_GGUF){   /* the file's rows as they are: gate | up | down, no scales */
        size_t mg=qt_mb_gu(layer);
        memcpy(dw, g4, mg); memcpy(dw+mg, u4, mg); memcpy(dw+2*mg, d4, qt_mb_d(layer));
        return;
    }
    if(G.wfmt==4 && G_src_planar){
        planar_to_pairs(dw,      g4, mb);
        planar_to_pairs(dw+mb,   u4, mb);
        planar_to_pairs(dw+2*mb, d4, mb);
    } else if(G.wfmt==1 || G.wfmt==8){
        /* int8: il formato del backend e' gia' quello in RAM, si copia e basta.
         * Niente XOR: quello serve a portare i nibble int4 da complemento a due
         * a binario sfalsato, e su byte interi sarebbe corruzione. */
        memcpy(dw,        g4, mb);
        memcpy(dw+mb,     u4, mb);
        memcpy(dw+2*mb,   d4, mb);
    } else {
    const uint64_t X=0x8888888888888888ull;
    const uint64_t *sg=(const uint64_t*)g4,*su=(const uint64_t*)u4,*sd=(const uint64_t*)d4;
    uint64_t *w0=(uint64_t*)dw,*w1=(uint64_t*)(dw+mb),*w2=(uint64_t*)(dw+2*mb);
    for(size_t i=0;i<mb/8;i++){ w0[i]=sg[i]^X; w1[i]=su[i]^X; w2[i]=sd[i]^X; }
    }
    memcpy(dsc,                 gs, G.sc_gu*sizeof(float));
    memcpy(dsc+G.sc_gu,         us, G.sc_gu*sizeof(float));
    memcpy(dsc+2*G.sc_gu,       ds, G.sc_d *sizeof(float));
}

/* Thread affinity around the tier's own threads (Linux).
 *
 * With OMP_PROC_BIND set, libgomp binds the initial thread to place 0 before
 * main() runs, and a pthread inherits the CPU mask of the thread that creates
 * it. The uploader thread and the CUDA runtime's own threads were therefore
 * jailed on the OpenMP master's core: every staging copy and every driver
 * call competed with the master thread's share of each expert matmul, and
 * the whole team waited for it. Measured on Qwen3.8 (12 threads, one card):
 * the CPU time per remaining expert rose 64 % while the tier was on, eating
 * the whole gain of computing 45-59 % of the experts on the GPU. So the tier
 * widens the calling thread's mask to every online CPU while it creates its
 * thread and initializes CUDA, and restores the caller's mask afterwards.
 * Raw syscalls, no _GNU_SOURCE: this file is also #included by tests after
 * the engine's own headers. */
#ifdef __linux__
#define QT_AFF_WORDS 64                              /* 4096 CPUs */
typedef struct { unsigned long w[QT_AFF_WORDS]; int len; } qt_affmask;
static int qt_aff_get(qt_affmask *m){
    long r=syscall(SYS_sched_getaffinity,0,sizeof m->w,m->w);
    if(r<=0) return 0;
    m->len=(int)r; return 1;
}
static void qt_aff_widen(const qt_affmask *saved){
    if(!saved->len) return;
    long n=sysconf(_SC_NPROCESSORS_ONLN);
    if(n<=1) return;
    qt_affmask all; memset(&all,0,sizeof all);
    for(long i=0;i<n && i<(long)(8*sizeof all.w);i++) all.w[i/(8*sizeof(unsigned long))] |= 1ul<<(i%(8*sizeof(unsigned long)));
    syscall(SYS_sched_setaffinity,0,(size_t)saved->len,all.w);
}
static void qt_aff_restore(const qt_affmask *saved){
    if(saved->len) syscall(SYS_sched_setaffinity,0,(size_t)saved->len,saved->w);
}
static int qt_aff_count_self(void){
    qt_affmask m; if(!qt_aff_get(&m)) return 0;
    int c=0; for(int i=0;i<m.len/(int)sizeof(unsigned long);i++) c+=__builtin_popcountl(m.w[i]);
    return c;
}
#else
typedef struct { int len; } qt_affmask;
static int  qt_aff_get(qt_affmask *m){ m->len=0; return 0; }
static void qt_aff_widen(const qt_affmask *m){ (void)m; }
static void qt_aff_restore(const qt_affmask *m){ (void)m; }
static int  qt_aff_count_self(void){ return 0; }
#endif
static int G_uploader_cpus;   /* CPUs the uploader thread may run on (0 = unknown) */

#ifdef COLI_SYCL
/* The pinned native INT4 staging layout already matches a whole device slot.
 * Write signed pairs directly (the regular slot_fill_s4 converts on device).
 * The only padding is after the scales. */
static void stage_signed(uint8_t *w, const QSlot *s){
    QtPromo p = {.g=s->g4, .u=s->u4, .d=s->d4, .gs=s->gs, .us=s->us, .ds=s->ds,
                 .mb=G_aoff_s/3, .sb_gu=G.sc_gu*sizeof(float), .sb_d=G.sc_d*sizeof(float)};
    qt_chain_promote_stage(w,&p);
    size_t end=G_aoff_s+2*p.sb_gu+p.sb_d;
    memset(w+end,0,G_aslot-end);
}

static int packed_views(int dev,uint8_t *base,ColiCudaTensor **v){
    float *sc=(float*)(base+G_aoff_s);
    size_t mb=G_aoff_s/3;
    return coli_cuda_tensor_at_g(&v[0],base,sc,G.D,G.Ih,dev,G.egs) &&
           coli_cuda_tensor_at_g(&v[1],base+mb,sc+G.sc_gu,G.D,G.Ih,dev,G.egs) &&
           coli_cuda_tensor_at_g(&v[2],base+2*mb,sc+2*G.sc_gu,G.Ih,G.D,dev,G.egs);
}

/* Enter and leave with G.mx held. The existing uploader owns the transfers.
 * Only contiguous, already ready pinned blocks and adjacent free device slots
 * coalesce. Never wait for more work or move another copy through the CPU. */
static void upload_packed(void){
    enum { LIMIT=8 };
    QtUpload b[LIMIT];
    ColiCudaTensor *views[LIMIT][3]={{NULL}};
    int landed[LIMIT]={0}, n=0, first=0;
    /* Non-streaming INT4 weights live through shutdown. The worker can
     * repack a prediction even during a forward, before touching the device.
     * It is the only consumer, so the queue head remains reserved. */
    QtUpload *head=&G.q[G.qh];
    if(head->replace && !G.th_stop){
        const QSlot *src=qs(head->layer,head->eid);
        pthread_mutex_unlock(&G.mx);
        stage_signed(head->w,src);
        pthread_mutex_lock(&G.mx);
    }
    while(G.chain_hold && !G.th_stop) wait_take_locked();
    int stop=G.th_stop;
    do {
        b[n]=G.q[G.qh];
        int slot=G_anfree[0] ? G_afree[0][--G_anfree[0]] : -1;
        if(!n) first=slot;
        G.qh=(G.qh+1)%QT_QCAP; G.qn--; n++;
        if(n==LIMIT || !G.qn || !G_anfree[0] || b[0].replace ||
           G_afree[0][G_anfree[0]-1]!=first+n) break;
        /* Loader threads may finish repacking these buffers out of order. */
        int j=0;
        for(;j<G.qn;j++){
            QtUpload *u=&G.q[(G.qh+j)%QT_QCAP];
            if(u->w==b[n-1].w+G_aslot && !u->replace && u->v_eid<0 && qt_stg_owns(u->w)){
                QtUpload x=*u; *u=G.q[G.qh]; G.q[G.qh]=x;
                break;
            }
        }
        if(j==G.qn) break;
    } while(1);
    G.uploading=1;
    pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);

    int dev=G.dev[0];
    uint8_t *dst=first<0 ? NULL : (uint8_t*)G_arena[0]+(size_t)first*G_aslot;
    int copied=!stop && dst && coli_cuda_pipe_upload(dev,dst,b[0].w,(size_t)n*G_aslot);
    for(int i=0;copied && i<n;i++)
        landed[i]=packed_views(dev,dst+(size_t)i*G_aslot,views[i]);
    /* The pool is a stack. Reuse an adjacent run in ascending order. */
    for(int i=n;i-->0;) qt_stg_release(b[i].w,b[i].s);
    pthread_mutex_lock(&G.mx);
    if(copied){ G.batches++; G.batch_slots+=n; }
    for(int i=0;i<n;i++){
        QSlot *s=qs(b[i].layer,b[i].eid);
        QSlot *old=b[i].replace ? &G.slot[b[i].replace-1] : NULL;
        int ok=landed[i] && !G.th_stop;
        /* A decode group can start while the worker copies. The old slot is
         * still reachable there, so defer this replacement to another tick. */
        if(old && (G.issue_open || protected_layer((int)(old-G.slot)/G.ne))) ok=0;   /* a new chain_hold waits for G.uploading */
        if(ok){
            s->tg=views[i][0]; s->tu=views[i][1]; s->td=views[i][2];
            s->aslot=first+i+1; res_set(s,1); G.uploads++;
            if(old){
                res_set(old,0); evict_note_locked(b[i].replace-1);
                G_afree[0][G_anfree[0]++]=old->aslot-1;
                views[i][0]=old->tg; views[i][1]=old->tu; views[i][2]=old->td;
                old->tg=old->tu=old->td=NULL; old->aslot=0;
                G.swaps++; G.landed++;
            }
        } else {
            if(first>=0) G_afree[0][G_anfree[0]++]=first+i;
            if(!old) G.used[0]-=G_aslot;
        }
        if(old) old->queued=0;
        s->queued=0;
        if(!ok || old){
            pthread_mutex_unlock(&G.mx);
            for(int j=0;j<3;j++) if(views[i][j]) coli_cuda_tensor_free(views[i][j]);
            pthread_mutex_lock(&G.mx);
        }
    }
    G.inflight-=n; G.uploading=0;
    pthread_cond_broadcast(&G.cv_take);
}
#endif

static void *uploader(void *arg){
    (void)arg;
    G_uploader_cpus=qt_aff_count_self();
    for(;;){
        pthread_mutex_lock(&G.mx);
        while(G.qn==0 && !G.th_stop) pthread_cond_wait(&G.cv,&G.mx);
        if(G.th_stop && G.qn==0){ pthread_mutex_unlock(&G.mx); return NULL; }
#ifdef COLI_SYCL
        if(G.adaptive && G.q[G.qh].v_eid<0 && qt_stg_owns(G.q[G.qh].w)){
            upload_packed();
            pthread_mutex_unlock(&G.mx);
            continue;
        }
#endif
        int layer=G.q[G.qh].layer, eid=G.q[G.qh].eid;
        int vl=G.q[G.qh].v_layer, ve=G.q[G.qh].v_eid;
        uint8_t *w=G.q[G.qh].w; float *sc=G.q[G.qh].s;
        G.qh=(G.qh+1)%QT_QCAP; G.qn--;
        pthread_cond_broadcast(&G.cv_take);          /* queue space available */
        /* staging layout: three matrices of mb bytes each; int4 packed = half a
         * byte per element, int8/fp8 = one. Scales follow the format. */
        size_t mb=qt_mb_gu(layer);
        const float *sg=sc, *su, *sd;
        if(G.wfmt==8||G.egs){ su=sc+G.sc_gu; sd=sc+2*G.sc_gu; } else { su=sc+G.Ih; sd=sc+2*G.Ih; }
        int dv = G.dev[home2(layer,eid)];
        ColiCudaTensor *tg=NULL,*tu=NULL,*td=NULL;
        int ok=0, inplace=0, aslot=-1;   /* a GGUF's arena slot: the victim's, or a free one */
        if(G_arena_on){
            if(ve>=0){ QSlot *v=qs(vl,ve); aslot=v->aslot-1; v->aslot=0; }
            else if(G_exact){ long long o=qt_slot_take(layer); aslot = o<0 ? -1 : (int)(o/256); }   /* in 256-byte units */
            else { int hi=home2(layer,eid); if(G_anfree[hi]>0) aslot=G_afree[hi][--G_anfree[hi]]; }
        }
        if(ve>=0){
            /* LFRU swap: touch the victim only when no group and no chain forward is in flight */
            while((G.issue_open||G.chain_hold) && !G.th_stop) wait_take_locked();
            QSlot *v=qs(vl,ve);
            if(G.th_stop && (G.issue_open||G.chain_hold)){
                /* Shutting down with a group still open: qt_take() -- the only
                 * thing that clears issue_open -- will never come. Abandon
                 * this swap instead of freeing a victim tensor the in-flight
                 * group may still reference; qt_lfru_tick_locked already
                 * cleared the victim's resident flag before enqueueing, so
                 * restore it to keep the flag consistent with the tensor it
                 * still holds. */
                res_set(v,1); qs(layer,eid)->queued=0; G.inflight--;
                if(aslot>=0) v->aslot=aslot+1;   /* the victim keeps its slot */
                pthread_cond_broadcast(&G.cv_take);
                pthread_mutex_unlock(&G.mx); qt_stg_release(w,sc); continue;
            }
            ColiCudaTensor *a=v->tg,*b=v->tu,*ct=v->td;
            v->tg=v->tu=v->td=NULL;
            G.uploading=1;
            pthread_mutex_unlock(&G.mx);
            /* Every expert has the same geometry: write the newcomer into the
             * victim's device buffers instead of cudaFree + cudaMalloc, each
             * of which synchronises the device under the async groups (a
             * re-plan of 1,500 swaps cost 1.3 s of prefill that way). A
             * backend without the entry point, or a failure half-way, falls
             * back to the old free-then-upload. */
            int same=G.wfmt!=QT_GGUF || (G_gtg[vl]==G_gtg[layer] && G_gtd[vl]==G_gtd[layer]);   /* a GGUF's layers differ: the arena re-uploads */
            /* the fp8 arena: the victim's tensors are views that own no device memory, so there is nothing
             * to overwrite through them; they are dropped and its slot (aslot, taken above) refilled below */
            if(qt_f8_slotted() && G_arena_on) same=0;
            if(a&&b&&ct && same && coli_cuda_tensor_overwrite(a,w,sg) && coli_cuda_tensor_overwrite(b,w+mb,su)
                        && coli_cuda_tensor_overwrite(ct,w+2*mb,sd)){
                tg=a; tu=b; td=ct; ok=1; inplace=1;
            } else {
                if(a)coli_cuda_tensor_free(a); if(b)coli_cuda_tensor_free(b); if(ct)coli_cuda_tensor_free(ct);
            }
        } else {
            /* A free slot's upload waits for a chain's forward too, as a victim's swap does.
             * The forward's frame may hold a kernel that waits for a word the host writes later
             * in the frame (a hybrid layer, qwen36_cuda_chain.h): a synchronous copy or
             * allocation here then waits for that kernel, the host's next launch for this
             * thread's driver lock, and the frame never ends. A cold tier's uploads are all
             * free slots': a first prompt of a few tokens hung 9 times in 10. */
            while(G.chain_hold && !G.th_stop) wait_take_locked();
            G.uploading=1;
            pthread_mutex_unlock(&G.mx);
        }

        if(!inplace){
            char ln[64];   /* Ledger (ledger_map.h): an arena slot holds one expert, then another */
            if(G.wfmt==QT_GGUF && G_arena_on) snprintf(ln,sizeof ln,"experts.dev%d.slot.%d",dv,aslot);
            else snprintf(ln,sizeof ln,"layers.%d.experts.%d",layer,eid);
            coli_cuda_ledger_label("weight",ln);
            if(G.wfmt==QT_GGUF && G_arena_on){
                const size_t ou = G_exact ? G_lou[layer] : G_aoff_u, od = G_exact ? G_lod[layer] : G_aoff_d,
                             sl = G_exact ? G_lsl[layer] : G_aslot;
                char *b=(char *)G_arena[home2(layer,eid)] + (size_t)(aslot<0?0:aslot)*(G_exact ? 256u : G_aslot);
                ok = aslot>=0
                  && coli_cuda_tensor_upload_at(&tg, b,      ou,      w,      100+G_gtg[layer], G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload_at(&tu, b + ou, od - ou, w+mb,   100+G_gtg[layer], G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload_at(&td, b + od, sl - od, w+2*mb, 100+G_gtd[layer], G.Ih, G.D,  dv);
            } else if(G_int4_arena && G_arena_on){
                char *b=(char *)G_arena[home2(layer,eid)] + (size_t)(aslot<0?0:aslot)*G_aslot;
                ok = aslot>=0
                  && coli_cuda_tensor_upload_g_at(&tg, b,            G_aoff_u,            w,      sg, 4, G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_upload_g_at(&tu, b + G_aoff_u, G_aoff_d - G_aoff_u, w+mb,   su, 4, G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_upload_g_at(&td, b + G_aoff_d, G_aslot - G_aoff_d,  w+2*mb, sd, 4, G.Ih, G.D,  dv, G.egs);
            } else if(G.wfmt==QT_GGUF){
                ok = coli_cuda_tensor_upload(&tg, w,      NULL, 100+G_gtg[layer], G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&tu, w+mb,   NULL, 100+G_gtg[layer], G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&td, w+2*mb, NULL, 100+G_gtd[layer], G.Ih, G.D,  dv);
            } else if(G.wfmt==8 && G_nat_arena && G_arena_on){
                /* the fp8 expert into its slot in ONE copy: the staging is the slot's layout (enqueue_locked),
                 * page-locked at COLI_CUDA_EXPERT_ARENA=2; then a view a matrix, no device allocation */
                char *b=(char *)G_arena[home2(layer,eid)] + (size_t)(aslot<0?0:aslot)*G_aslot;
                float *bs=(float *)(b + G_aoff_s);
                ok = aslot>=0 && (const uint8_t *)sc==w+G_aoff_s
                  && coli_cuda_pipe_upload(dv, b, w, G_aslot)
                  && coli_cuda_tensor_at_f8(&tg, b,      bs,             G.D,  G.Ih, dv)
                  && coli_cuda_tensor_at_f8(&tu, b+mb,   bs+G.sc_gu,     G.D,  G.Ih, dv)
                  && coli_cuda_tensor_at_f8(&td, b+2*mb, bs+2*G.sc_gu,   G.Ih, G.D,  dv);
            } else if(G.wfmt==8){
                /* e4m3 bytes as they came from the checkpoint, block scales
                 * [ceil(O/128), ceil(I/128)] per matrix -- the layout #817's
                 * kernels and tensor_upload(fmt=8) already agree on */
                ok = coli_cuda_tensor_upload(&tg, w,      sg, 8, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&tu, w+mb,   su, 8, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&td, w+2*mb, sd, 8, G.Ih, G.D,  dv);
            } else if(G.wfmt==1){
                /* int8, scale per riga: qt_init ha gia' rifiutato il caso raggruppato,
                 * che questo formato non sa esprimere. */
                ok = coli_cuda_tensor_upload(&tg, w,      sg, 1, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&tu, w+mb,   su, 1, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&td, w+2*mb, sd, 1, G.Ih, G.D,  dv);
            } else if(G.egs && G_nat_arena && G_arena_on){
                /* the expert into its slot: the three matrices in one copy, the scales in one more, one wait */
                char *b=(char *)G_arena[home2(layer,eid)] + (size_t)(aslot<0?0:aslot)*G_aslot;
                float *bs=(float *)(b + G_aoff_s);
                ok = aslot>=0
                  && coli_cuda_slot_fill_s4(dv, b, w, 3*mb, bs, sc, 2*G.sc_gu + G.sc_d)
                  && coli_cuda_tensor_at_g(&tg, b,      bs,             G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_at_g(&tu, b+mb,   bs+G.sc_gu,     G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_at_g(&td, b+2*mb, bs+2*G.sc_gu,   G.Ih, G.D,  dv, G.egs);
            } else if(G.egs){
                ok = coli_cuda_tensor_upload_g(&tg, w,      sg, 4, G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_upload_g(&tu, w+mb,   su, 4, G.D,  G.Ih, dv, G.egs)
                  && coli_cuda_tensor_upload_g(&td, w+2*mb, sd, 4, G.Ih, G.D,  dv, G.egs);
            } else {
                ok = coli_cuda_tensor_upload(&tg, w,      sg, 2, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&tu, w+mb,   su, 2, G.D,  G.Ih, dv)
                  && coli_cuda_tensor_upload(&td, w+2*mb, sd, 2, G.Ih, G.D,  dv);
            }
            coli_cuda_ledger_label(NULL,NULL);
        }
        qt_stg_release(w,sc);
        if(!ok){
            if(tg) coli_cuda_tensor_free(tg);
            if(tu) coli_cuda_tensor_free(tu);
            if(td) coli_cuda_tensor_free(td);
        }
        pthread_mutex_lock(&G.mx);
        QSlot *s=qs(layer,eid);
        if(G_arena_on && aslot>=0){
            if(ok) s->aslot=aslot+1;
            else if(G_exact) qt_slot_give(layer, (size_t)aslot*256u);
            else { int hi=home2(layer,eid); G_afree[hi][G_anfree[hi]++]=aslot; }   /* the slot back */
        }
        if(ok){ s->tg=tg; s->tu=tu; s->td=td; res_set(s,1); G.uploads++; if(inplace) G.inplace++; }
        else  { int hd=home2(layer,eid); G.used[hd]-=qt_ebytes(layer);
                G.budget[hd]=G.used[hd];   /* device genuinely full: stop trying */ }
        s->queued=0;
        G.inflight--;
        G.uploading=0;
        pthread_cond_broadcast(&G.cv_take);          /* this upload is complete */
        pthread_mutex_unlock(&G.mx);
    }
}

/* R4 role split: lm_head as a resident int8 tensor on its own device.
 * The dense-i8 quantization (engine-side) provides q/sc with the same
 * per-row semantics quant_matmul's fmt=1 applies (y[o] = acc * sc[o]),
 * so CPU and GPU compute the same numbers up to accumulation order. */
static struct {
    ColiCudaTensor *t;
    int dev, dev_ok, on, fmt;   /* fmt: 1 int8 rows, 100 + t a GGUF's blocks */
#ifdef COLI_SYCL
    int I, O;
#endif
} G_lmh;
#ifdef COLI_SYCL
#define QT_LMH_PARTS 4
static ColiCudaTensor *G_lmh_part[QT_LMH_PARTS];   /* row ranges of it on the chain's cards (qt_lmhead_part) */
#endif

/* ---- placement table (COLI_PLACE) --------------------------------------- */
/* Parsed lazily on first query and cached: qt_place_of runs per layer during
 * init and must not re-parse the environment 30 times. */
#define QT_PLACE_MAX 8
#define QT_SPLIT_MAX 8
static struct {
    char name[16];
    struct { int dev, count; } seg[QT_SPLIT_MAX];   /* count<=0: all remaining */
    int nseg;
} G_place[QT_PLACE_MAX];
static int G_place_n = 0, G_place_done = 0;

/* one component spec: "cpu" | "<dev>" | "<dev>:<n>+<dev>:<n>..." */
#define QT_PLACE_ALL (-2)   /* only meaningful for "experts" */
static void place_add(const char *name, size_t nlen, const char *spec){
    if(G_place_n >= QT_PLACE_MAX) return;
    if(nlen >= sizeof(G_place[0].name)) nlen = sizeof(G_place[0].name)-1;
    memcpy(G_place[G_place_n].name, name, nlen);
    G_place[G_place_n].name[nlen] = 0;
    int ns = 0;
    for(const char *p = spec; *p && ns < QT_SPLIT_MAX; ){
        while(*p==' ') p++;
        int dev, count = -1;
        if(!strncmp(p,"cpu",3)){ dev = QT_PLACE_CPU; p += 3; }
        else if(!strncmp(p,"all",3)){ dev = QT_PLACE_ALL; p += 3; }   /* experts=all: every COLI_GPUS card, reserved or not */
        else { dev = atoi(p); while(*p && *p!=':' && *p!='+') p++; }
        if(*p==':'){ count = atoi(p+1); p++; while(*p && *p!='+') p++; }
        G_place[G_place_n].seg[ns].dev = dev;
        G_place[G_place_n].seg[ns].count = count;
        ns++;
        if(*p=='+') p++; else break;
    }
    G_place[G_place_n].nseg = ns;
    G_place_n++;
}

static void place_parse(void){
    G_place_done = 1;
    const char *e = getenv("COLI_PLACE");
    if(!e || !*e) return;
    const char *p = e;
    while(*p){
        while(*p==' '||*p==','||*p==';') p++;
        const char *name = p;
        while(*p && *p!='=' && *p!=',' && *p!=';') p++;
        if(*p!='='){ while(*p && *p!=','&&*p!=';') p++; continue; }
        size_t nlen = (size_t)(p - name);
        p++;                                   /* past '=' */
        char spec[64]; size_t si = 0;
        while(*p && *p!=',' && *p!=';' && si < sizeof(spec)-1) spec[si++] = *p++;
        spec[si] = 0;
        place_add(name, nlen, spec);
    }
    fprintf(stderr,"[place] COLI_PLACE=%s\n", e);
}

/* Was this component named at all? Distinguishes "experts=cpu" (an explicit
 * request to disable the tier) from "not mentioned" (keep today's default). */
static int qt_place_named(const char *component){
    if(!G_place_done) place_parse();
    for(int i=0;i<G_place_n;i++) if(!strcmp(G_place[i].name,component)) return 1;
    return 0;
}

/* ---- DeltaNet input projections ----------------------------------------- */
/* One fused qkv++z tensor per DeltaNet layer. Indexed by model layer index,
 * so the array is n_layers wide and the attention slots stay empty. */
#define QT_DN_MAX_LAYERS 128
static struct { ColiCudaTensor *t; int dev, on, fmt, O; } G_dnp[QT_DN_MAX_LAYERS],
    G_dnz[QT_DN_MAX_LAYERS];   /* z's rows when a GGUF gives them another type than qkv's (qt_dnproj_z_init_fmt) */
static int G_home_layer;                          /* QT_HOME=layer */
#ifdef COLI_SYCL
static int G_peer_want;                           /* qt_peer_context_want: one context for two cards (SYCL) */
#endif
static uint8_t G_layer_dev[QT_DN_MAX_LAYERS];     /* device INDEX per layer in that mode */
static int home(int eid){ return eid % G.ndev; }   /* the expert-index mapping (tests read it too) */
static int home2(int layer, int eid){
#ifdef COLI_SYCL
    if(G.q38_home) return G.q38_home[(size_t)layer*G.ne+eid];
#endif
    return G_home_layer ? G_layer_dev[layer] : home(eid);
}

/* ---- automatic placement (COLI_PLACE unset or "auto") ------------------ */
/* The hand-written list above is a measurement tool. Nobody running a 6 GB
 * card should have to work out that 1.2 GB of dense trunk is worth more than
 * 800 experts (#1040); the engine knows every size involved and decides.
 *
 * Rule: bytes saved on the memory bus per token, per byte of VRAM spent.
 *   dense component  -> read on EVERY token: value 1.0 per byte.
 *   routed expert    -> read with the probability p_e that a token routes to
 *                       it (heat share when a HEAT_FILE exists, topk/n_experts
 *                       otherwise), and the CPU fallback reads the int8 slot,
 *                       which is twice the bytes an int4 expert occupies in
 *                       VRAM: value 2*p_e per byte (1*p_e on an int8 container).
 * A trunk item goes to the device with the most room if its value beats the
 * value of the coldest experts it would push out of that device -- the
 * experts at the tail of the heat order that still fit today. Without heat
 * that tail is worth 2*topk/n_experts per byte (0.06 on the 35B) and the
 * trunk always wins; with heat, a card whose marginal expert is routed on
 * more than every second token keeps its experts. That is the R4
 * measurement: on two near-full 8 GB cards, moving all projections onto one
 * card cost 0.7 GB of hot experts and lost 13 ms of savings again.
 *
 * The engine OFFERS the trunk before qt_init (qt_trunk_offer: component,
 * layer, bytes -- sizes only, pointers come later as before); the decision
 * lands in the same table qt_place_of() reads, so nothing downstream
 * changes. Placed bytes are subtracted from that device's expert budget,
 * which the hand-written list never did (the 0.7 GB above was the
 * discovery). COLI_PLACE=off keeps today's behaviour: nothing placed. */
#define QT_OFFER_MAX 1024
static struct { char name[16]; int layer; size_t bytes; int dev; size_t (*fit)(size_t); size_t (*plan)(size_t); } G_offer[QT_OFFER_MAX];
static int G_offer_n;
static int G_auto_on;                                  /* auto placement decided */
static int G_auto_lmh = QT_PLACE_CPU;
static int G_auto_dnp[QT_DN_MAX_LAYERS];               /* per layer, or QT_PLACE_CPU */
static size_t G_trunk_bytes[QT_MAX_DEV];               /* placed trunk per device index */

int qt_place_of(const char *component, int layer){
    if(G_auto_on){
        /* the decision lives on the offer: any component name an engine
         * offered can be asked for (lmhead/dnproj for qwen36, the trunk
         * matrices of qwen38 by their own names) */
        for(int o = 0; o < G_offer_n; o++)
            if(G_offer[o].layer == layer && !strcmp(G_offer[o].name, component)) return G_offer[o].dev;
        return QT_PLACE_CPU;               /* experts follow COLI_GPUS */
    }
    if(!G_place_done) place_parse();
    for(int i = 0; i < G_place_n; i++){
        if(strcmp(G_place[i].name, component)) continue;
        int seen = 0;
        for(int s = 0; s < G_place[i].nseg; s++){
            int cnt = G_place[i].seg[s].count;
            if(cnt <= 0) return G_place[i].seg[s].dev;      /* rest of the layers */
            if(layer < seen + cnt) return G_place[i].seg[s].dev;
            seen += cnt;
        }
        return QT_PLACE_CPU;             /* past the last segment: stay on CPU */
    }
    return QT_PLACE_CPU;
}


void qt_trunk_offer(const char *component, int layer, size_t bytes){
    if(!component || !bytes || G_offer_n >= QT_OFFER_MAX) return;
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS) return;
    snprintf(G_offer[G_offer_n].name, sizeof G_offer[0].name, "%s", component);
    G_offer[G_offer_n].layer = layer; G_offer[G_offer_n].bytes = bytes; G_offer[G_offer_n].dev = QT_PLACE_CPU;
    G_offer[G_offer_n].fit = NULL; G_offer[G_offer_n].plan = NULL;
    G_offer_n++;
}
/* The last offer's size as the engine prices it once the room is known: plan(room) is asked when the component's
 * turn comes, with what its device has left, and returns the bytes to place (0: the offer's as they are). Asked
 * before fit, which is for a size the room is short of. An engine whose component can trade its size for the
 * experts' room (a chain's K/V mirrors, which grow later) lowers it here, where the card's room is first known. */
void qt_trunk_offer_plan(size_t (*plan)(size_t room)){
    if(G_offer_n > 0) G_offer[G_offer_n - 1].plan = plan;
}
void qt_trunk_offer_fit(const char *component, int layer, size_t bytes, size_t (*fit)(size_t room)){
    const int n = G_offer_n;
    qt_trunk_offer(component, layer, bytes);
    if(G_offer_n > n) G_offer[n].fit = fit;
}

static int auto_mode(void){
    const char *e = getenv("COLI_PLACE");
    return !e || !*e || !strcmp(e, "auto");
}

/* p_e of the k coldest experts that still fit on device index di, summed as
 * bytes-per-token they save; heat from the HEAT_FILE table when present. */
static int cmp_double_desc(const void *a, const void *b){
    double x=*(const double*)a, y=*(const double*)b; return x<y ? 1 : x>y ? -1 : 0;
}
static int auto_dnp_count(int dev){
    int c = 0; for(int l = 0; l < QT_DN_MAX_LAYERS; l++) if(G_auto_dnp[l] == dev) c++; return c;
}

static double auto_displaced_value(int di, size_t room, int k, size_t exp_bytes,
                                   int nl, int ne, int topk, const uint32_t *heat0,
                                   double *p_marginal_out){
    size_t homed = 0;
    for(int l = 0; l < nl; l++) for(int e = 0; e < ne; e++) if(home2(l, e) == di) homed++;
    size_t fit = room / exp_bytes;
    if(fit >= homed || G_trunk_only){ *p_marginal_out = 0; return 0; }   /* room to spare: displaces nothing */
    if(k <= 0){ *p_marginal_out = 0; return 0; }
    /* the CPU reads the int8 slot, or the int4 one when the engine keeps them planar */
    double cpu_factor = (G.wfmt == 1 || G_src_planar) ? 1.0 : 2.0;
    if(!heat0){
        double p = (double)topk / ne;
        *p_marginal_out = p;
        return (double)k * cpu_factor * p * (double)exp_bytes;
    }
    /* heat share per expert on this device, sorted descending; the marginal
     * ones sit at ranks [fit-k, fit) */
    size_t n = homed; double *p = malloc(n * sizeof *p); size_t m = 0;
    for(int l = 0; l < nl; l++){
        double sum = 0;
        for(int e = 0; e < ne; e++) sum += (double)heat0[(size_t)l*ne + e];
        for(int e = 0; e < ne; e++){
            if(home2(l, e) != di) continue;
            double pe = sum > 0 ? (double)topk * heat0[(size_t)l*ne + e] / sum : (double)topk / ne;
            p[m++] = pe > 1.0 ? 1.0 : pe;
        }
    }
    qsort(p, m, sizeof *p, cmp_double_desc);
    double value = 0, pm = 0;
    for(size_t r = (fit > (size_t)k ? fit - k : 0); r < fit && r < m; r++){ value += cpu_factor * p[r] * (double)exp_bytes; pm = p[r]; }
    free(p);
    *p_marginal_out = pm;
    return value;
}

/* Whether the trunk placement is the automatic one (COLI_PLACE unset or
 * "auto"): the only decision the engine's startup probe may overturn. A
 * hand-written list, or "off", is the user's word and stands. */
int qt_place_is_auto(void){ return G_auto_on && auto_mode(); }

/* Undo the automatic trunk placement: every offer back to the CPU, lm_head and
 * the DeltaNet projections included, and the bytes it had taken back into each
 * device's expert budget. The engine calls this BEFORE any trunk upload, when
 * its startup probe measured the GPU GEMV slower than the CPU's: on four Tesla
 * M10 every placed component lost, lm_head 68.8 ms against 41.7 on the CPU,
 * decode 2.68 against 3.56 tok/s (#1652). Nothing to undo when the placement
 * was not automatic. */
void qt_trunk_withdraw(const char *why){
    if(!qt_place_is_auto()) return;
    size_t back = 0;
    for(int o = 0; o < G_offer_n; o++) G_offer[o].dev = QT_PLACE_CPU;
    G_auto_lmh = QT_PLACE_CPU; G_lmh.dev_ok = 0;
    for(int l = 0; l < QT_DN_MAX_LAYERS; l++) G_auto_dnp[l] = QT_PLACE_CPU;
    for(int i = 0; i < G.ndev; i++){ back += G_trunk_bytes[i]; G.budget[i] += G_trunk_bytes[i]; G_trunk_bytes[i] = 0; }
    fprintf(stderr,"[place] trunk stays on the CPU (%s): %.2f GB of VRAM back to the experts\n",
            why ? why : "withdrawn", back/1073741824.0);
}

/* The experts follow the trunk back to the CPU (#2211). The probe that withdrew the trunk
 * times the same int8 GEMV the tier runs for a resident expert, a round trip over PCIe
 * included, and the tier's share of a layer waits for it: on a GTX 1650 Max-Q (0.900 ms
 * against 0.306 on the CPU) the tier with a tenth of the experts resident lost decode
 * (9.2 against 10.9 tok/s) and prefill (14 against 46 tok/s). Only an automatic allowance
 * is withdrawn: CUDA_EXPERT_GB as a number is the user's word. The engine calls this
 * before its warm start, so nothing is resident yet; the tier stays up for nothing else
 * and every expert call answers "not here". */
/* qt_reserve: device bytes the engine places after the tier sized itself (qwen36_tier.h) */
static size_t G_reserve;
void qt_reserve(size_t bytes){ G_reserve = bytes; }
/* What the allowance leaves free of a card: 1 GiB, and on a card of 8.5 GiB or less half of it (640 MiB under
 * Windows, whose driver pages a card's memory to RAM near its end). A gigabyte is an eighth of an 8 GB card, about
 * 800 of Qwen4-35B-A3B's IQ3_XXS experts: at 131072 positions on 7.4 GiB free the experts' share of the routes on
 * the card went 85.9 -> 89.8 % with it (CUDA_EXPERT_GB sets the allowance by hand). COLI_CUDA_HEADROOM_MB sets it. */
size_t qt_headroom(size_t total){
    const char *e=getenv("COLI_CUDA_HEADROOM_MB");
    if(e && *e && atoi(e)>=0) return (size_t)atoi(e)<<20;
    if(total && total <= (8ull<<30)+(512ull<<20)){
#ifdef _WIN32
        return 640ull<<20;
#else
        return 512ull<<20;
#endif
    }
    return 1ull<<30;
}
static size_t G_mirror_full, G_mirror_least, G_mirror_room = (size_t)-1;
void qt_reserve_mirror(size_t full, size_t least){ G_mirror_full = full; G_mirror_least = least < full ? least : full; G_mirror_room = full; }
size_t qt_mirror_room(void){ return G_mirror_room < G_mirror_full ? G_mirror_room : (size_t)-1; }   /* (size_t)-1: nothing taken */
static size_t (*G_reserve_fn)(size_t, int);
void qt_reserve_fn(size_t (*fn)(size_t, int)){ G_reserve_fn = fn; }
/* qt_reserve_short: bytes kept out of a device's expert budget only when it holds fewer than
 * `experts` of them (a chain's staging of the experts the RAM keeps, which with every expert on
 * the card would hold memory for nothing) */
static size_t G_reserve_short, G_short_experts;
void qt_reserve_short(size_t bytes, size_t experts){ G_reserve_short = bytes; G_short_experts = experts; }
/* qt_reserve_stage: the qwen38 chain's prompt staging past the `base` bytes its own reserve holds,
 * toward `full` (every expert of its largest layer): what the layer's experts off the card would
 * take, a fifth more for a layer the card holds fewer of than the average, at most a sixteenth of
 * the expert budget (one device). Unsloth's UD-IQ2_XS on an RTX PRO 4000 (13.95 GB of experts): a
 * 4220-token prompt 318-371 tok/s with 512 MiB, 719-729 with 800 and 726-728 with 1100, its decode
 * the same with 800 and 2-4 tok/s down with 1100 (the card's 8647 experts 8471 and 8313) */
static size_t G_stage_base, G_stage_full, G_stage_extra;
void qt_reserve_stage(size_t base, size_t full){ G_stage_base = base; G_stage_full = full; G_stage_extra = 0; }
size_t qt_stage_extra(void){ return G_stage_extra; }
void qt_experts_withdraw(const char *why){
    const char *bg = getenv("CUDA_EXPERT_GB");
    if(!G.on || G_trunk_only || (bg && strcmp(bg,"auto") && atof(bg) > 0)) return;
    G_trunk_only = 1;
    for(int i = 0; i < G.ndev; i++) G.budget[i] = 0;
    for(int i = 0; i < QT_MAX_DEV; i++){   /* a GGUF's arena: nothing is resident yet (before the warm start) */
        if(G_arena[i]) coli_cuda_pipe_free(G.dev[i], G_arena[i]);
        G_arena[i] = NULL; free(G_afree[i]); G_afree[i] = NULL; G_aslots[i] = G_anfree[i] = 0;
    }
    G_arena_on = 0; G_int4_arena = 0;
    qt_stg_down();
    fprintf(stderr,"[qtier] the experts stay on the CPU too (%s; " COLI_GPU_SWN "EXPERT_GB=<GB> keeps them on the device)\n",
            why ? why : "withdrawn");
}

#ifdef COLI_SYCL
/* On several B60s, splitting the small Qwen3.6 trunk disables its device chain:
 * the general placer balances bytes, and with the trunk on more than one card a
 * token is walked matrix by matrix (four cards: 7.6 tok/s against 71 on one).
 * A host-coordinated INT4 tier can serve an expert from RAM. It needs the
 * trunk together even when the arena cannot hold every expert. Peer mode
 * still requires all expert homes. Keep manual and layer placements intact. */
static int auto_place_b60_qwen(int nl, int ne, int topk, const size_t *capacity, int enabled){
    const char *chain = getenv("COLI_CUDA_CHAIN");
    if(!enabled || G.ndev<2 || G.ndev>QT_MAX_DEV || nl!=40 || ne!=256 || topk!=8 || G.D!=2048 || G.Ih!=512 ||
       G.wfmt!=4 || G.egs!=64 || G_stream || G_trunk_only || G_home_layer || !G.exp_bytes ||
       (chain && *chain=='0')) return 0;

    unsigned char dn[40]={0}, dno[40]={0}, attn[40]={0}, shared[40]={0};
    int lm=0, ndn=0, nattn=0;
    size_t trunk=0;
    for(int o=0;o<G_offer_n;o++){
        int l=G_offer[o].layer; size_t bytes=G_offer[o].bytes;
        if(l<0 || l>=nl || bytes>(size_t)-1-trunk) return 0;
        trunk+=bytes;
        if(!strcmp(G_offer[o].name,"lmhead")){ if(l!=0 || lm++) return 0; }
        else if(!strcmp(G_offer[o].name,"dnproj")){ if(dn[l]++) return 0; ndn++; }
        else if(!strcmp(G_offer[o].name,"dnout")){ if(dno[l]++) return 0; }
        else if(!strcmp(G_offer[o].name,"attnproj")){ if(attn[l]++) return 0; nattn++; }
        else if(!strcmp(G_offer[o].name,"shexp")){ if(shared[l]++) return 0; }
        else return 0;
    }
    if(lm!=1 || ndn!=30 || nattn!=10) return 0;
    for(int l=0;l<nl;l++)
        if(!shared[l] || (dn[l] ? (!dno[l] || attn[l]) : (dno[l] || !attn[l]))) return 0;

    if(trunk>capacity[0]) return 0;
    const int spill = G_int4_arena && G_reserve_fn && G_mirror_full && !G_peer_want;
    if(!spill){
        size_t need[QT_MAX_DEV]={0};
        for(int l=0;l<nl;l++) for(int e=0;e<ne;e++){
            int di=home2(l,e);
            if(di<0 || di>=G.ndev || G.exp_bytes>capacity[di] || need[di]>capacity[di]-G.exp_bytes) return 0;
            need[di]+=G.exp_bytes;
        }
        if(trunk>capacity[0]-need[0]) return 0;
    }

    for(int o=0;o<G_offer_n;o++){
        G_offer[o].dev=G.dev[0];
        if(!strcmp(G_offer[o].name,"dnproj")) G_auto_dnp[G_offer[o].layer]=G.dev[0];
    }
    G_auto_lmh=G.dev[0]; G_trunk_bytes[0]=trunk;
    for(int i=1;i<G.ndev;i++) G_trunk_bytes[i]=0;
    G_auto_on=1;
    fprintf(stderr,"[place] auto: Qwen3.6 trunk together on B60 dev %d, %d expert devices%s\n",
            G.dev[0], G.ndev, spill ? " with RAM backing" : " with full residency");
    return 1;
}
#endif

/* qt_trunk_together: every offer on one card (an engine whose device chain needs its whole trunk on its card) */
static int G_trunk_together;
void qt_trunk_together(int on){ G_trunk_together = on; }
static void auto_place(int nl, int ne, int topk, const size_t *capacity, const uint32_t *heat0){
    size_t room[QT_MAX_DEV];
    for(int i = 0; i < G.ndev; i++){ room[i] = capacity[i]; G_trunk_bytes[i] = 0; }
    for(int l = 0; l < QT_DN_MAX_LAYERS; l++) G_auto_dnp[l] = QT_PLACE_CPU;
    G_auto_lmh = QT_PLACE_CPU;
    int placed = 0, kept = 0;
    /* lmhead first (one call per token, latency-tolerant), then the
     * projections in layer order */
    for(int o = 0; o < G_offer_n; o++) G_offer[o].dev = QT_PLACE_CPU;
#ifdef COLI_SYCL
    if(G.ndev>=2 && nl==40 && ne==256 && topk==8 && G.D==2048 && G.Ih==512 && G.wfmt==4 &&
       G.egs==64 && !G_stream && !G_trunk_only && !G_home_layer &&
       auto_place_b60_qwen(nl, ne, topk, capacity,
                          coli_cuda_tuned_default("Q36_SYCL_CHAIN_COLOCATE", 0))) return;
#endif
    /* lmhead first (one call per token, latency-tolerant), then every other
     * offered component in offer order -- the engine offers in layer order,
     * so a partial placement is a prefix of the layers (#1361: whole
     * layers, never a slice of the stream) */
    for(int pass = 0; pass < 2; pass++)
        for(int o = 0; o < G_offer_n; o++){
            int is_lmh = !strcmp(G_offer[o].name, "lmhead");
            if((pass == 0) != is_lmh) continue;
            size_t bytes = G_offer[o].bytes;
            int di = 0;
            for(int i = 1; i < G.ndev; i++) if(room[i] > room[di]) di = i;
            /* the trunk together (qt_trunk_together): the card with the most room at the start for every offer. Two L4s
             * by the room alone took Qwen4's trunk half and half and the chain's reserve on the second card, and the
             * chain, which runs its layers on one card, stayed off: 4.2 tok/s against 50 on one card */
            if(G_trunk_together && !G_home_layer){ di = 0; for(int i = 1; i < G.ndev; i++) if(capacity[i] > capacity[di]) di = i; }
            /* pipeline homes: a layer's trunk goes where its experts live, lm_head
             * to the last layer's card -- the token then changes card once */
            if(G_home_layer) di = is_lmh ? G_layer_dev[nl-1] : G_layer_dev[G_offer[o].layer < QT_DN_MAX_LAYERS ? G_offer[o].layer : nl-1];
            /* a layer's out_proj goes where its in_proj went when that card has
             * the room: with both on one device the whole DeltaNet layer can run
             * there (qt_dn_gpu_init), which is worth more than balancing bytes */
            if(!strcmp(G_offer[o].name, "dnout") && G_offer[o].layer < QT_DN_MAX_LAYERS && G_auto_dnp[G_offer[o].layer] != QT_PLACE_CPU)
                for(int i = 0; i < G.ndev; i++) if(G.dev[i] == G_auto_dnp[G_offer[o].layer] && room[i] >= bytes) di = i;
            if(G_offer[o].plan){   /* the engine's size for this room (qt_trunk_offer_plan) */
                const size_t nb = G_offer[o].plan(room[di]);
                if(nb) bytes = G_offer[o].bytes = nb;
            }
            const size_t asked = bytes; int fitted = 0;
            if(room[di] < bytes && G_offer[o].fit){   /* a size the engine can lower (qt_trunk_offer_fit) */
                const size_t nb = G_offer[o].fit(room[di]);
                if(nb && nb <= room[di]){ bytes = G_offer[o].bytes = nb; fitted = 1; }
                else fprintf(stderr,"[place] auto: %s is not placed -- %.2f GB asked, %.2f GB left on dev %d after the trunk; "
                                    "the experts take that room\n", G_offer[o].name, bytes/1073741824.0, room[di]/1073741824.0, G.dev[di]);
            }
            if(room[di] < bytes){ kept++; continue; }
            int k = (int)((bytes + G.exp_bytes - 1) / G.exp_bytes);
            double pm = 0;
            double lose = auto_displaced_value(di, room[di], k, G.exp_bytes, nl, ne, topk, heat0, &pm);
            if((double)bytes < lose){
                fprintf(stderr,"[place] auto: %s layer %d stays on CPU -- %.1f MB would displace %d experts "
                               "worth %.1f MB/token on dev %d (p_marginal %.3f)\n",
                        G_offer[o].name, G_offer[o].layer, bytes/1048576.0, k, lose/1048576.0, G.dev[di], pm);
                /* not placed after all: the offer is what was asked again, and the engine takes back what it lowered for it */
                if(fitted){ G_offer[o].bytes = asked; (void)G_offer[o].fit(0); }
                kept++; continue;
            }
            G_offer[o].dev = G.dev[di];
            if(is_lmh) G_auto_lmh = G.dev[di];
            else if(!strcmp(G_offer[o].name, "dnproj")) G_auto_dnp[G_offer[o].layer] = G.dev[di];
            room[di] -= bytes; G_trunk_bytes[di] += bytes; placed++;
        }
    G_auto_on = 1;
    for(int i = 0; i < G.ndev; i++)
        fprintf(stderr,"[place] auto: dev %d holds %.1f MB of trunk (lmhead%s, %d dnproj layers), %.2f GB left for experts\n",
                G.dev[i], G_trunk_bytes[i]/1048576.0, G_auto_lmh == G.dev[i] ? " yes" : " no",
                auto_dnp_count(G.dev[i]), room[i]/1073741824.0);
    (void)placed; (void)kept;
}


/* ---- copy ("streaming") mode: fp8 (Qwen3.8), and qwen36 below full residency --
 * With every expert in RAM (cap == n_experts) qwen36 lets the tier retain raw
 * pointers into slots that are never recycled. A model whose experts do not
 * fit in RAM (Qwen3.8: 24 576 x 4.7 MiB; Qwen3.6 on a 32 GB box) streams them
 * through an LRU whose slots ARE recycled, so a retained pointer would dangle
 * by the next token (G_stream). In this mode the tier owns what it uploads: the
 * bytes are copied into the staging buffer inside the qt_note call, while the
 * engine's slot is still live, and the pointers are dropped right after. A
 * promotion can therefore only happen when the bytes pass by -- the LFRU
 * decision moves from the periodic tick into qt_note, which asks: is this
 * expert, now in hand, hotter than the coldest resident on its device? */
static int G_fp8_stream;
static const float *G_fp8_lut;
static int G_upload_sync;             /* QT_UPLOAD_SYNC=1: qt_issue waits for in-flight uploads first (tests) */

int qt_init_fp8(int nl, int ne, int D, int Ih, int cap, int topk, const float *e4m3_lut){
    if(G.on) return 0;
    G_fp8_stream = 1; G_fp8_lut = e4m3_lut;
    int ok = qt_init(nl, ne, D, Ih, cap, topk, 0, 0);
    if(!ok) G_fp8_stream = 0;
    return ok;
}

#ifdef COLI_SYCL
static int (*q38_pair)(int, int);
void qt_q38_split_offer(int (*pair)(int, int)){ q38_pair=pair; }
int qt_q38_split_mode(void){ return G.on ? G.q38_split : 0; }
static int fill_order_make(void);

/* Admission follows trunk placement and all deductions from the tier's
 * budgets. Both arenas use the largest padded GGUF slot on two devices.
 * Keep the existing homes until the whole plan has passed. */
static const char *q38_split_plan(int selected, int known){
    if(!q38_pair) return NULL;
    const char *split=getenv("COLI_CUDA_CHAIN_SPLIT"), *rest=getenv("COLI_CUDA_CHAIN_SPLIT_REST");
    const int first=rest && !strcmp(rest,"1");
    if(split && !strcmp(split,"0")) return NULL;
    if(!first && (!split || strcmp(split,"1"))) return NULL;
    const char *ctx=getenv("COLI_SYCL_PEER_CONTEXT"), *peer=getenv("COLI_CUDA_CHAIN_PEER"),
               *copy=getenv("COLI_CUDA_CHAIN_PEER_COPY"), *p2p=getenv("COLI_CUDA_P2P");
    if((split && strcmp(split,"1")) || (peer && *peer=='0') || (copy && *copy=='0') || (p2p && *p2p=='0'))
        return "peer dispatch or copies disabled";
    if(selected!=2 || G.ndev!=2 || G.dev[0]==G.dev[1] || !known ||
       !ctx || strcmp(ctx,"1") || !q38_pair(G.dev[0],G.dev[1]))
        return "need two distinct devices reporting free memory in one peer context";
    if(!G_trunk_together || !G_offer_n || !qt_place_is_auto() || G_home_layer || G_trunk_only ||
       G.wfmt!=QT_GGUF || !G_aslot || G.exp_bytes!=G_aslot)
        return "need automatic GGUF placement with arenas";
    for(int o=0;o<G_offer_n;o++) if(G_offer[o].dev!=G.dev[0]) return "trunk not on first device";
    /* Eight decode rows, at most 32 routes. Each side reserves 64 MiB
     * for the copied rows, marks, peer tables and intermediate results.
     * Bound the shape so those buffers fit even with 64-byte entries. */
    if(G.nl<1 || G.ne<1 || G.nl>65536/G.ne || G.D<1 || G.D>12032 ||
       G.Ih<1 || G.Ih>12032 || G.topk<1 || G.topk>32) return "unsupported split shape";
    const size_t reserve=(size_t)64<<20, n=(size_t)G.nl*G.ne;
    size_t slots[2];
    for(int d=0;d<2;d++) slots[d]=G.budget[d]>reserve ? (G.budget[d]-reserve)/G_aslot : 0;
    const size_t a=first ? slots[0] : (size_t)G.nl*((G.ne+1)/2);
    if(!a || a>=n || a>slots[0] || n-a>slots[1]) return "two nonempty resident shares do not fit";
    if(first){
        uint8_t *homes=malloc(n);
        if(!homes || !fill_order_make()){ free(homes); return "no memory for expert homes"; }
        for(size_t k=0;k<n;k++) homes[G.fill_order[k]]=(uint8_t)(k>=a);
        G.q38_home=homes;
    }
    G.q38_split=first ? 2 : 1;
    return NULL;
}
static void q38_split_clear(void){
    free(G.q38_home); G.q38_home=NULL; G.q38_split=0;
}
#endif

/* each device's arena: as many slots as its budget holds and its homed experts need */
static int qt_arena_up(void){
    if(G_exact && G.ndev != 1) G_exact = 0;
    if(G_exact){   /* one allocation of the budget (or of every homed expert's slot, if less), carved as it fills */
        size_t all=0;
        for(int l=0;l<G.nl;l++) all += (size_t)G.ne*G_lsl[l];
        size_t bytes = G.budget[0] < all ? G.budget[0] : all;
        bytes = bytes/256*256;
        G_aslots[0]=(int)(bytes/256); G_anfree[0]=0; G_abump=0;
        if(bytes && !(G_arena[0]=coli_cuda_pipe_alloc(G.dev[0], bytes))){ G_aslots[0]=0; G_exact=0; return 0; }
        fprintf(stderr,"[qtier] dev %d: the GGUF experts' arena, %.2f GB in slots of their layers' sizes (%d sizes, %.2f to %.2f MB; "
                       "the largest layer's for every expert would hold %.0f%% fewer)\n", G.dev[0], bytes/1073741824.0, G_ncls,
                G_lsl_min/1048576.0, G_aslot/1048576.0, 100.0*(1.0 - (double)all/G.ne/G.nl/(double)G_aslot));
        G_arena_on=1;
        return 1;
    }
    for(int i=0;i<G.ndev;i++){
        size_t homed=0;
        for(int l=0;l<G.nl;l++) for(int e=0;e<G.ne;e++) if(home2(l,e)==i) homed++;
        size_t n=G.budget[i]/G_aslot; if(n>homed) n=homed;
        G_aslots[i]=(int)n; G_anfree[i]=0;
        if(!n) continue;
        G_arena[i]=coli_cuda_pipe_alloc(G.dev[i], n*G_aslot);
        G_afree[i]=malloc(n*sizeof(int));
        if(!G_arena[i] || !G_afree[i]){
            for(int j=0;j<=i;j++){ if(G_arena[j]) coli_cuda_pipe_free(G.dev[j],G_arena[j]); G_arena[j]=NULL; free(G_afree[j]); G_afree[j]=NULL; G_aslots[j]=G_anfree[j]=0; }
            return 0;
        }
        for(size_t k=0;k<n;k++) G_afree[i][k]=(int)(n-1-k);
        G_anfree[i]=(int)n;
        fprintf(stderr,"[qtier] dev %d: the %s experts' arena, %zu slots of %.2f MB (%.2f GB)\n",
                G.dev[i], G_int4_arena ? "int4" : G_nat_arena ? (G.wfmt==8 ? "fp8" : "int4") : "GGUF", n, G_aslot/1048576.0, n*G_aslot/1073741824.0);
    }
    G_arena_on=1;
    return 1;
}
/* the arenas back to their devices, when nothing resident points into them (qt_init's refusals) */
static void qt_arena_down(void){
    for(int i=0;i<QT_MAX_DEV;i++){
        if(G_arena[i]) coli_cuda_pipe_free(G.dev[i],G_arena[i]);
        G_arena[i]=NULL; free(G_afree[i]); G_afree[i]=NULL; G_aslots[i]=G_anfree[i]=0;
    }
    G_arena_on=0;
}
int qt_init_gguf(int nl, int ne, int D, int Ih, int cap, int topk, const int *tg, const int *td,
                 const size_t *gu_bytes, const size_t *d_bytes, int copy){
    if(G.on || nl<1 || !tg || !td || !gu_bytes || !d_bytes) return 0;
    G_gguf_copy = copy;
    free(G_gtg); free(G_gtd); free(G_gmb); free(G_gmbd);
    G_gtg=malloc((size_t)nl*sizeof(int)); G_gtd=malloc((size_t)nl*sizeof(int));
    G_gmb=malloc((size_t)nl*sizeof(size_t)); G_gmbd=malloc((size_t)nl*sizeof(size_t));
    if(!G_gtg||!G_gtd||!G_gmb||!G_gmbd) return 0;
    for(int l=0;l<nl;l++){
        int bg=coli_cuda_block_elems(100+tg[l]), bd=coli_cuda_block_elems(100+td[l]);
        if(bg<=0 || bd<=0 || D%bg || Ih%bd) return 0;
        G_gtg[l]=tg[l]; G_gtd[l]=td[l];
        G_gmb[l]=gu_bytes[l]; G_gmbd[l]=d_bytes[l];
    }
    G_gguf_init=1;
    int ok=qt_init(nl,ne,D,Ih,cap,topk,0,1);
    G_gguf_init=0;
    return ok;
}

/* VRAM an allocation of `bytes` really occupies (cudaMalloc granularity,
 * see the exp_bytes comment in qt_init). */
static size_t dev_alloc_footprint(size_t bytes){
    /* measured with cudaMemGetInfo over 256 allocations each (driver 5xx):
     *   400 B, 3 KiB, 4 KiB -> 8 KiB      10 KiB -> 16 KiB     16..64 KiB -> exact
     *   96 KiB -> 104 KiB   384 KiB -> 416 KiB   768 KiB -> 1 MiB   1 MiB -> 1 MiB
     *   1.5 MiB -> 2 MiB    3 MiB -> 4 MiB
     * i.e. above 1 MiB multiples of 2 MiB, above 512 KiB one 1 MiB page, and
     * below that roughly the size plus a sixteenth, in 8 KiB steps, 8 KiB
     * minimum. The small-size rule is a fit, slightly conservative. */
    const size_t KiB = 1024u, MiB = 1048576u;
    if(bytes > MiB) return (bytes + 2*MiB - 1) / (2*MiB) * (2*MiB);
    if(bytes > 512*KiB) return MiB;
    size_t b = bytes + bytes/16;
    if(b < 8*KiB) b = 8*KiB;
    return (b + 8*KiB - 1) / (8*KiB) * (8*KiB);
}

int qt_init(int nl, int ne, int D, int Ih, int cap, int topk, int expert_gs,
            int expert_is_int4){
    if(G.on) return 0;
    const char *e=getenv("COLI_CUDA");
    if(!(e && *e=='1')) return 0;
    if(topk>QT_MAX_ROWS){ fprintf(stderr,"[qtier] topk>%d unsupported\n",QT_MAX_ROWS); return 0; }
    /* cap > n_experts holds every expert too (a slot per expert, never recycled):
     * it used to be refused along with the smaller caps */
    G_stream = G_fp8_stream || cap < ne || (G_gguf_init && G_gguf_copy) || G_note_copy;
    G_trunk_only = expert_is_int4 < 0;
    if(G_stream && !G_fp8_stream && !G_trunk_only)
        fprintf(stderr,cap < ne ? "[qtier] RAM holds %d of %d experts a layer: the tier copies each expert it takes as it passes\n"
                                : "[qtier] RAM holds %d of %d experts a layer; the engine's bytes live for the call: the tier copies each expert it takes as it passes\n",cap,ne);
    memset(&G,0,sizeof G);
    { const char *e=getenv("QT_UPLOAD_SYNC"); G_upload_sync=e&&*e&&*e!='0'; }
    G.nl=nl; G.ne=ne; G.D=D; G.Ih=Ih; G.topk=topk;
    /* Placement state is re-derived per init: the device fold-in below reads
     * COLI_PLACE before the automatic placement has decided anything, and a
     * parse latched from an earlier init (tests start the tier many times)
     * would otherwise stand in for the current environment. */
    G_place_done = 0; G_place_n = 0; G_auto_on = 0;

    /* devices: COLI_GPUS="0,1" (default: first two visible devices).
     * COLI_GPU is the singular the planner writes for a one-device plan
     * (resource_plan.py) and colibri.c reads; accept it here as well, or a
     * `coli chat --gpu 1` lands on every visible device. */
    const char *gl=getenv("COLI_GPUS");
    if(!gl || !*gl) gl=getenv("COLI_GPU");
    if (gl && *gl) {
        char buf[128]; snprintf(buf,sizeof buf,"%s",gl);
        for(char *t=strtok(buf,","); t && G.ndev<QT_MAX_DEV; t=strtok(NULL,","))
            G.dev[G.ndev++]=atoi(t);
    } else {
        int available=coli_cuda_available_device_count();
        int want=available<2?available:2;
        for(int i=0;i<want && i<QT_MAX_DEV;i++) G.dev[G.ndev++]=i;
        fprintf(stderr,"[qtier] COLI_GPUS unset: selecting %d visible device(s)\n",G.ndev);
    }
    /* A device named only in COLI_PLACE still needs a CUDA context before
     * anything can be uploaded to it. Fold those in here rather than making
     * the caller repeat every device in COLI_GPUS as well -- forgetting that
     * would silently drop a component back to the CPU mid-A/B. */
    {
        static const char *comps[] = {"lmhead","dnproj","dnout","attnproj","shexp"};
        for(size_t ci=0; ci<sizeof comps/sizeof *comps; ci++)
            for(int l=0; l<nl && G.ndev<QT_MAX_DEV; l++){
                int d=qt_place_of(comps[ci],l);
                if(d==QT_PLACE_CPU) continue;
                int seen=0; for(int i=0;i<G.ndev;i++) if(G.dev[i]==d) seen=1;
                if(!seen){ G.dev[G.ndev++]=d;
#ifdef COLI_SYCL
                    fprintf(stderr,"[place] dev %d added from COLI_PLACE to the " COLI_GPU_NAME " initialisation\n",d);
#else
                    fprintf(stderr,"[place] dev %d aus COLI_PLACE zur CUDA-Init ergaenzt\n",d);
#endif
                }
            }
    }
    if(G.ndev<1){ fprintf(stderr,"[qtier] no visible " COLI_GPU_DEVS " -> CPU path\n"); return 0; }
#ifdef COLI_SYCL
    /* Two cards for an engine's chain that splits its routed experts between them (qt_peer_context_want):
     * their kernels store into each other's memory, which needs one context for both, asked for before the
     * devices open. Unset COLI_SYCL_PEER_CONTEXT only: an explicit 0 keeps a context a card. */
    /* Qwen38 requires an explicit context request. */
    if(!q38_pair && G_peer_want && G.ndev==2 && !getenv("COLI_SYCL_PEER_CONTEXT")) setenv("COLI_SYCL_PEER_CONTEXT","1",1);
#endif
    qt_affmask aff; qt_aff_get(&aff); qt_aff_widen(&aff);   /* CUDA's threads are born here */
#ifdef COLI_SYCL
    const int selected=G.ndev;
    int budgets_known=1;
#endif
    int cuda_ok_=coli_cuda_init(G.dev,G.ndev);
    qt_aff_restore(&aff);
    if(!cuda_ok_){ fprintf(stderr,"[qtier] " COLI_GPU_INIT " failed -> CPU path\n"); return 0; }
    int have=coli_cuda_device_count();
    if(have<G.ndev){ G.ndev=have; }
    if(G.ndev<1){ fprintf(stderr,"[qtier] no " COLI_GPU_DEVS " -> CPU path\n"); return 0; }
    if(G_fp8_stream){
        if(!G_fp8_lut || !coli_cuda_fp8_set_lut(G_fp8_lut)){
            fprintf(stderr,"[qtier] fmt=8 decode table not published -> CPU path\n");
            return 0;
        }
    }

    /* Weight format and bytes per expert come first now: the automatic
     * placement below needs them to price the experts a trunk item displaces. */
    G.wfmt = G_gguf_init ? QT_GGUF : G_fp8_stream ? 8 : (expert_is_int4 > 0 ? 4 : 1);
    if(G.wfmt==1 && expert_gs>0 && !G_trunk_only){
        fprintf(stderr,"[qtier] int8 experts with grouped scales (gs=%d) cannot be "
                       "expressed on the GPU (fmt=1 is per-row only)\n", expert_gs);
        G_trunk_only = 1;
    }
    if(G.wfmt!=4) G_src_planar = 0;   /* planar is an int4 layout */
    G.egs = expert_gs;
    if(G.wfmt==QT_GGUF){ G.sc_gu = G.sc_d = 0; }   /* the scales are in the blocks */
    else if(G.wfmt==8){
        /* one f32 scale per 128x128 block of [O,I]: gate/up are [Ih,D], down is
         * [D,Ih] -- the same count either way, kept as two fields for symmetry */
        size_t nbD=(size_t)(D+127)/128, nbI=(size_t)(Ih+127)/128;
        G.sc_gu = nbI*nbD; G.sc_d = nbD*nbI;
    } else {
        G.sc_gu = expert_gs ? (size_t)Ih * ((D + expert_gs - 1)/expert_gs) : (size_t)Ih;
        G.sc_d  = expert_gs ? (size_t)D  * ((Ih + expert_gs - 1)/expert_gs) : (size_t)D;
    }
    /* Charge what the device allocator takes, not what the bytes measure:
     * cudaMalloc rounds an allocation above 1 MiB up to a multiple of 2 MiB,
     * one above 512 KiB up to 1 MiB, and small ones to 8 KiB steps
     * (dev_alloc_footprint has the measured table).
     * An expert is three weight allocations plus three scale allocations.
     * Charged by payload, the fp8 Qwen3.8 expert (3 x 1.56 MiB) looked like
     * 4.69 MiB and took 6.03 MiB: the budget filled the card to the last
     * megabyte and the uploader ran into "tensor allocation: out of memory"
     * before its stop-trying fallback shrank the budget. Now the planned count
     * is the resident count. The 22-28 % the granularity costs is real; only
     * pooling experts into one arena per device would win it back (open). */
    size_t mat_bytes = G.wfmt==4 ? (size_t)D*Ih/2 : (size_t)D*Ih;
    G.exp_bytes = 3*dev_alloc_footprint(mat_bytes)
                + 2*dev_alloc_footprint(G.sc_gu*sizeof(float))
                + dev_alloc_footprint(G.sc_d*sizeof(float));
    G_int4_arena = 0;
    if(G.wfmt==4 && G.egs>0 && coli_cuda_upload_g_at_ok()){   /* the arena: an expert's bytes, not six allocations' */
        const char *ae=getenv("QT_INT4_ARENA");
        if(!(ae && *ae=='0')){
            G_aoff_u = qt_pad256((size_t)Ih*(D/2)) + qt_pad256(G.sc_gu*sizeof(float));
            G_aoff_d = 2*G_aoff_u;
            G_aslot = G_aoff_d + qt_pad256((size_t)D*(Ih/2)) + qt_pad256(G.sc_d*sizeof(float));
            G.exp_bytes = G_aslot; G_int4_arena = 1; G_exact = 0;
        }
    }
    G_nat_arena = 0;
    {   /* the native int4 format's arena, where upstream's above was not taken: matrices of whole 256 bytes and scale blocks of whole 64 lie in a
         * slot at the offsets the device allocator gave them one by one */
        const int int4_ok = G.wfmt==4 && G.egs>0 && !G_int4_arena && !G_trunk_only && mat_bytes%256==0 && (G.sc_gu*sizeof(float))%64==0;
        const char *ae = getenv("COLI_CUDA_EXPERT_ARENA");
#ifdef COLI_SYCL
        char ae_t[2] = {0, 0};
        if(int4_ok && !(ae && *ae)){   /* native int4 only; qwen38's FP8 tier has its own defaults */
            int t = coli_cuda_tuned_default("COLI_CUDA_EXPERT_ARENA", 0);
            /* B60's value was measured on the full-resident Qwen3.6 35B model. */
            if(!t && nl==40 && ne==256 && D==2048 && Ih==512 && topk==8 && expert_gs==64 && !G_stream)
                t = coli_cuda_tuned_default("Q36_SYCL_EXPERT_ARENA", 0);
            if(t == 1 || t == 2){ ae_t[0] = (char)('0' + t); ae = ae_t; }
        }
#endif
        G_stg_want = 0; G_stg_used = 0; G_slots_lost = 0;
        if(int4_ok && ae && (*ae=='1' || *ae=='2')){
            G_stg_want = *ae=='2';
            G_aoff_s = qt_pad256(3*mat_bytes);
            G_aslot = G_aoff_s + qt_pad256((2*G.sc_gu + G.sc_d)*sizeof(float));
            G_arena_on = 0; G_exact = 0;
            G_nat_arena = 1;
            G.exp_bytes = G_aslot;
        }
    }
    if(G.wfmt==8 && !G_trunk_only){
        /* the fp8 experts' arena (qt_f8_slotted): matrices of whole 256 bytes, so each starts in its slot
         * aligned as an allocation of its own would be for the kernels' loads; the scales are read a float
         * at a time. 2560 x 640: 3 x 1 638 400 + 1 200 bytes of scales, padded to 4 916 480. */
        const char *ae = getenv("COLI_CUDA_EXPERT_ARENA");
        const size_t nsb = (2*G.sc_gu + G.sc_d)*sizeof(float);
        if(ae && (*ae=='1' || *ae=='2') && mat_bytes && mat_bytes%256==0 && nsb){
            G_stg_want = *ae=='2';
            G_aoff_s = qt_pad256(3*mat_bytes);
            G_aslot = G_aoff_s + qt_pad256(nsb);
            G_arena_on = 0; G_exact = 0;
            G_nat_arena = 1;
            G.exp_bytes = G_aslot;
        }
    }
    if(G.wfmt==QT_GGUF){   /* the biggest layer's (a slot takes any layer's expert); padded rows, no scales */
        G.exp_bytes = 0; size_t mg=0, md=0;
        for(int l=0;l<nl;l++){
            size_t pg=(G_gmb[l]+3*(size_t)Ih)/4*4, pd=(G_gmbd[l]+3*(size_t)D)/4*4;
            size_t e = 2*dev_alloc_footprint(pg) + dev_alloc_footprint(pd);
            if(e>G.exp_bytes) G.exp_bytes=e;
            if(pg>mg) mg=pg; if(pd>md) md=pd;
        }
        /* the arena's slot (qt_arena_up below): the matrices back to back, 256-byte aligned */
        G_aoff_u=qt_pad256(mg); G_aoff_d=2*G_aoff_u; G_aslot=G_aoff_d+qt_pad256(md);
        G_arena_on=0;
        G_exact=0;
        if(G_exact_want){   /* each layer's own slot, its sizes in classes */
            free(G_lsl); free(G_lou); free(G_lod); free(G_lcls);
            G_lsl=calloc((size_t)nl,sizeof(size_t)); G_lou=calloc((size_t)nl,sizeof(size_t)); G_lod=calloc((size_t)nl,sizeof(size_t));
            G_lcls=calloc((size_t)nl,sizeof(int));
            size_t *cl=calloc((size_t)nl,sizeof(size_t));
            if(G_lsl && G_lou && G_lod && G_lcls && cl){
                G_ncls=0; G_lsl_min=0;
                for(int l=0;l<nl;l++){
                    size_t pg=(G_gmb[l]+3*(size_t)Ih)/4*4, pd=(G_gmbd[l]+3*(size_t)D)/4*4;
                    G_lou[l]=qt_pad256(pg); G_lod[l]=2*G_lou[l]; G_lsl[l]=G_lod[l]+qt_pad256(pd);
                    if(!G_lsl_min || G_lsl[l]<G_lsl_min) G_lsl_min=G_lsl[l];
                    int c=0; while(c<G_ncls && cl[c]!=G_lsl[l]) c++;
                    if(c==G_ncls) cl[G_ncls++]=G_lsl[l];
                    G_lcls[l]=c;
                }
                G_cfree=calloc((size_t)G_ncls,sizeof *G_cfree); G_cnfree=calloc((size_t)G_ncls,sizeof(int)); G_ccap=calloc((size_t)G_ncls,sizeof(int));
                G_exact = G_cfree && G_cnfree && G_ccap;
            }
            free(cl);
        }
        { const char *ae=getenv("QT_GGUF_ARENA"); if(!(ae && *ae=='0')) G.exp_bytes=G_aslot; }   /* 0: a cudaMalloc a matrix (tests) */
    }

    /* Per-device allowance for tier + trunk: CUDA_EXPERT_GB when numeric,
     * else free minus 1 GB headroom and what the engine reserved (qt_reserve). The heat table is loaded here too (it
     * used to be loaded after the budgets) because the placer prices
     * experts by heat. */
    size_t capacity[QT_MAX_DEV], pcap[QT_MAX_DEV]; int capdev[QT_MAX_DEV]; int ncap = G.ndev;
    const char *bg=getenv("CUDA_EXPERT_GB");
    for(int i=0;i<G.ndev;i++){
        size_t freeb=0,totb=0; const int known = coli_cuda_mem_info(G.dev[i],&freeb,&totb) && totb > 0;
#ifdef COLI_SYCL
        if(!known || !freeb || freeb>totb) budgets_known=0;
#endif
        capdev[i] = G.dev[i];
        capacity[i] = (bg && strcmp(bg,"auto") && atof(bg)>0)
                   ? (size_t)(atof(bg)*1024.0*1024.0*1024.0)
                   : (freeb>qt_headroom(totb)+G_reserve+G_mirror_full ? freeb-qt_headroom(totb)-G_reserve-G_mirror_full : 0);
        /* The number is the user's word up to what the card has: past its free memory less the headroom and what the
         * engine keeps beside the tier (its reserve, the K/V mirrors at their least), the trunk and the experts took
         * the room of the chain's own buffers, which its first request then found refused. Qwen4-35B-A3B IQ3_XXS on an
         * RTX 3070 with 7.3 GB free and --vram 7.6, 100000 positions: the chain off, 0 % of the routes on the card and
         * the experts read from the disk, the first request 48 s; with --vram 6.5 its prompt took 1.7 s (#3553). So
         * the allowance is the automatic one's at most, with the mirrors at their least, and the line says so. */
        if((bg && strcmp(bg,"auto") && atof(bg)>0) && known && !coli_cuda_device_integrated(G.dev[i])){
            const size_t keep = qt_headroom(totb) + G_reserve + G_mirror_least, top = freeb > keep ? freeb - keep : 0;
            if(capacity[i] > top){
                fprintf(stderr,"[qtier] dev %d: CUDA_EXPERT_GB=%s (--vram) is more than the card has for it: %.1f GB free, "
                               "%.1f GB of it kept (%.1f GB headroom, COLI_CUDA_HEADROOM_MB; %.1f GB for the engine's K/V "
                               "mirrors and buffers); the allowance lowered to %.1f GB\n",
                        G.dev[i], bg, freeb/1073741824.0, keep/1073741824.0, qt_headroom(totb)/1073741824.0,
                        (G_reserve + G_mirror_least)/1073741824.0, top/1073741824.0);
                capacity[i] = top;
            }
        }
        /* a card that shares the host's memory: the plan's CUDA_EXPERT_GB is the experts and the trunk out of the shared
         * pool, the chain's own reserve (its K/V mirrors, its scratch) not in it; taken from it, Qwen3.8-Flash-Next's
         * int4-g64 experts left 2065 of 24576 to the CPU with 35 GB of the memory unused (the RAM caches brake at what
         * the system keeps, so this stays inside it) */
        if((bg && strcmp(bg,"auto") && atof(bg)>0) && coli_cuda_device_integrated(G.dev[i]))
            capacity[i] += G_reserve + G_mirror_full;
        /* The trunk is placed against the KV mirrors at their least (a short chat's), not the whole context's: the
         * chain needs every trunk matrix on the card, and a matrix left on the CPU turns it off. Qwen3.8-27B dense
         * UD-IQ2_XXS at 32768 positions on an RTX 3080 10 GB (8.9 GB free): the whole context's 2 GiB of mirrors out
         * of the allowance (5.8 GB) left 18 trunk matrices on the CPU, the chain and the MTP head off, the decode
         * 54.6 -> 10.0 tok/s (#3249). What the trunk takes past the whole-context allowance comes out of the mirrors'
         * room (qt_mirror_room), which the chain then plans its mirrors for. */
        pcap[i] = capacity[i];
        if(i == 0 && G_mirror_full > G_mirror_least && !(bg && strcmp(bg,"auto") && atof(bg)>0))
            pcap[i] = freeb>qt_headroom(totb)+G_reserve+G_mirror_least ? freeb-qt_headroom(totb)-G_reserve-G_mirror_least : 0;
        fprintf(stderr,"[qtier] dev %d: %.1f GB free, allowance %.1f GB\n",
                G.dev[i], freeb/1073741824.0, capacity[i]/1073741824.0);
    }
    G.slot=calloc((size_t)nl*(ne>0?ne:1),sizeof(QSlot));   /* a dense model's tier (ne 0): its trunk alone */
    if(!G.slot) return 0;
    const char *hf=getenv("HEAT_FILE");
    if(hf){
        FILE *f=fopen(hf,"rb");
        if(f){
            uint32_t hdr[3]={0,0,0};
            if(fread(hdr,4,3,f)==3 && hdr[0]==0x51544831u && hdr[1]==(uint32_t)nl && hdr[2]==(uint32_t)ne){
                G.heat0=malloc((size_t)nl*ne*4);
                if(G.heat0 && fread(G.heat0,4,(size_t)nl*ne,f)==(size_t)nl*ne){
                    for(size_t i=0;i<(size_t)nl*ne;i++) G.slot[i].heat=G.heat0[i]>>1; /* decay */
                    fprintf(stderr,"[qtier] HEAT_FILE loaded: %s\n",hf);
                } else { free(G.heat0); G.heat0=NULL; }
            }
            fclose(f);
        }
    }
    if(auto_mode()){
    /* QT_HOME=layer: expert homes per layer range, proportional to the cards'
     * allowances unless QT_LAYER_SPLIT=<n> says how many layers the first card
     * takes (two cards). Layers on one card form a pipeline stage. */
    G_home_layer = 0;
    { const char *hm = getenv("QT_HOME");
      if(hm && !strcmp(hm, "layer") && G.ndev > 1 && nl <= QT_DN_MAX_LAYERS){
          G_home_layer = 1;
          /* Weight of a card = its allowance divided by the time it needs for a
           * dense GEMV: a slower card takes fewer layers, or the token waits
           * on it for every one of them (3070 + Quadro RTX 4000: 0.16 against
           * 0.26 ms for 16 MB). Probed here with a 64 MB int8 matrix, ten
           * GEMVs, best of three rounds; a backend that answers in no time
           * (the fake) leaves the weights at the allowances. */
          double w[QT_MAX_DEV], tprobe[QT_MAX_DEV]; int probed = 1;
          { const int PI = 4096, PO = 16384;                 /* 64 MB int8 */
            int8_t *pw = malloc((size_t)PI * PO); float *psc = malloc((size_t)PO * sizeof(float));
            float *px = malloc((size_t)PI * sizeof(float)), *py = malloc((size_t)PO * sizeof(float));
            if(pw && psc && px && py){
                for(size_t i = 0; i < (size_t)PI * PO; i++) pw[i] = (int8_t)(i * 7 % 13) - 6;
                for(int o = 0; o < PO; o++) psc[o] = 0.01f;
                for(int i = 0; i < PI; i++) px[i] = (float)((i * 37) % 101) / 50.f - 1.f;
                for(int i = 0; i < G.ndev; i++){
                    ColiCudaTensor *pt = NULL; tprobe[i] = 0;
                    if(!coli_cuda_matmul(&pt, py, px, pw, psc, 1, 1, PI, PO, G.dev[i], 0)){ probed = 0; break; }
                    double best = 1e30;
                    for(int r = 0; r < 3; r++){
                        for(int j = 0; j < 3; j++) coli_cuda_matmul(&pt, py, px, NULL, NULL, 1, 1, PI, PO, G.dev[i], 0);
                        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
                        for(int j = 0; j < 10; j++) coli_cuda_matmul(&pt, py, px, NULL, NULL, 1, 1, PI, PO, G.dev[i], 0);
                        clock_gettime(CLOCK_MONOTONIC, &t1);
                        double dt = ((t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9) / 10;
                        if(dt < best) best = dt;
                    }
                    tprobe[i] = best;
                    coli_cuda_tensor_free(pt);
                    if(best < 20e-6) probed = 0;               /* no real GEMV happened: keep the allowances */
                }
            } else probed = 0;
            free(pw); free(psc); free(px); free(py); }
          double tot = 0;
          for(int i = 0; i < G.ndev; i++){ w[i] = (double)capacity[i] / (probed ? tprobe[i] : 1.0); tot += w[i]; }
          const char *sp = getenv("QT_LAYER_SPLIT"); int k = (sp && *sp) ? atoi(sp) : -1;
          for(int l = 0; l < nl; l++){
              int di = G.ndev - 1;
              if(k >= 0 && k <= nl && G.ndev == 2) di = l < k ? 0 : 1;
              else { double f = (l + 0.5) / nl, acc = 0; for(int i = 0; i < G.ndev; i++){ acc += tot > 0 ? w[i] / tot : 1.0 / G.ndev; if(f < acc){ di = i; break; } } }
              G_layer_dev[l] = (uint8_t)di;
          }
          if(probed){
              int slow = 0; for(int i = 1; i < G.ndev; i++) if(tprobe[i] > tprobe[slow]) slow = i;
              int fast = 0; for(int i = 1; i < G.ndev; i++) if(tprobe[i] < tprobe[fast]) fast = i;
              fprintf(stderr,"[qtier] homes: dense GEMV probe (64 MB int8):");
              for(int i = 0; i < G.ndev; i++) fprintf(stderr," dev %d %.3f ms", G.dev[i], tprobe[i]*1e3);
              if(slow != fast) fprintf(stderr," -> dev %d is %.0f %% slower per dense byte; every layer it holds pays that", G.dev[slow], (tprobe[slow]/tprobe[fast]-1)*100);
              fprintf(stderr,"%s\n", k >= 0 ? " (QT_LAYER_SPLIT set: split taken from it)" : "");
          }
          for(int i = 0; i < G.ndev; i++){
              int lo = -1, hi = -1, n = 0;
              for(int l = 0; l < nl; l++) if(G_layer_dev[l] == i){ if(lo < 0) lo = l; hi = l; n++; }
              fprintf(stderr,"[qtier] homes: layers %d-%d (%d) with their experts and trunk on dev %d\n", lo, hi, n, G.dev[i]);
          }
      } }
        if(G_offer_n) auto_place(nl, ne, topk, pcap, G.heat0);
        else { G_auto_on = 1; G_auto_lmh = QT_PLACE_CPU; for(int l=0;l<QT_DN_MAX_LAYERS;l++) G_auto_dnp[l]=QT_PLACE_CPU; }
    } else {
        const char *e = getenv("COLI_PLACE");
        if(e && !strcmp(e, "off")){ G_auto_on = 1; G_auto_lmh = QT_PLACE_CPU; for(int l=0;l<QT_DN_MAX_LAYERS;l++) G_auto_dnp[l]=QT_PLACE_CPU; }
    }

    /* R4 role split: the lm_head device (COLI_LMHEAD_GPU) is initialized above
     * but removed from the expert PLACEMENT list. Zeroing its budget instead
     * is not enough: home() still hashes experts onto it, and those can never
     * be placed — measured as a hit-rate collapse 89.9% -> 49.5% (only the
     * half of the hot set homed to the remaining device got resident). Its
     * take() would also pace every layer (Quadro: 12.8 ms/token vs 3070 2.4),
     * while lm_head is one latency-tolerant call per token. If it is the ONLY
     * device, experts stay on it — a role split needs two cards. */
    {
        int reserved[QT_MAX_DEV], nres=0;
        /* lm_head: COLI_LMHEAD_GPU stays honoured, COLI_PLACE wins when both
         * are set (it is the newer, general form). */
        const char *lhx=getenv("COLI_LMHEAD_GPU");
        int ld=qt_place_of("lmhead",0);
        if(ld==QT_PLACE_CPU && lhx && *lhx) ld=atoi(lhx);
        if(ld!=QT_PLACE_CPU){
            int present=0; for(int i=0;i<G.ndev;i++) if(G.dev[i]==ld) present=1;
            if(present){ G_lmh.dev=ld; G_lmh.dev_ok=1; reserved[nres++]=ld; }
            else fprintf(stderr,"[qtier] lm_head-Device %d nicht verfuegbar -> CPU\n",ld);
        }
        /* every other component's devices, deduplicated */
        static const char *comps[] = {"dnproj","dnout","attnproj","shexp"};
        for(size_t ci=0; ci<sizeof comps/sizeof *comps; ci++)
            for(int l=0; l<nl; l++){
                int d=qt_place_of(comps[ci],l);
                if(d==QT_PLACE_CPU) continue;
                int seen=0; for(int r=0;r<nres;r++) if(reserved[r]==d) seen=1;
                if(!seen && nres<QT_MAX_DEV) reserved[nres++]=d;
            }
        /* experts=<dev> pins the tier to one card, experts=cpu turns it off.
         * Explicit beats inference: with BOTH cards reserved for other
         * components, the fallback below would hand the experts back to both
         * -- including the slow card, whose take() paces every layer (the
         * measured reason asymmetric expert placement lost). */
        int ed=qt_place_of("experts",0);
        if(G_home_layer){
            /* layer homes: every card keeps the experts of its own layers,
             * whatever a hand-written list reserved on it */
        } else if(ed==QT_PLACE_ALL){
            /* experts=all: every COLI_GPUS card keeps its experts, reserved or
             * not -- the form for "trunk on the fast card, experts on both" */
            fprintf(stderr,"[place] experts=all: the experts stay on all %d cards, the reserved ones included\n",G.ndev);
        } else if(ed!=QT_PLACE_CPU){
            int present=0; for(int i=0;i<G.ndev;i++) if(G.dev[i]==ed) present=1;
            if(present){
                G.dev[0]=ed; G.ndev=1;
                fprintf(stderr,"[place] Experten auf Device %d festgelegt\n",ed);
            } else fprintf(stderr,"[place] experts=%d nicht verfuegbar -> COLI_GPUS bleibt\n",ed);
        } else if(!G_auto_on && G_place_n && qt_place_named("experts")){
            fprintf(stderr,"[place] experts=cpu: no experts in VRAM, the placed trunk stays\n");
            G_trunk_only = 1;
        } else if(nres && !G_auto_on){
            int w=0;
            for(int i=0;i<G.ndev;i++){
                int res=0; for(int r=0;r<nres;r++) if(G.dev[i]==reserved[r]) res=1;
                if(!res) G.dev[w++]=G.dev[i];
            }
            /* w==0: the reserved devices are the only ones -- experts stay on
             * them, exactly as the single-card lm_head case did. */
            if(w>0 && w<G.ndev){
                G.ndev=w;
                fprintf(stderr,"[qtier] %d Device(s) reserviert: aus der Experten-Platzierung genommen\n",nres);
            }
        }
    }

    /* Expert budget per device: the allowance minus the trunk that landed
     * there. The hand-written list gets the same subtraction now: with
     * COLI_PLACE="dnproj=0" the 0.7 GB of projections used to come out of the
     * expert cache unannounced (the R4 measurement). Devices may have been
     * dropped from the expert list by the role split above; match by ordinal. */
    for(int i=0;i<G.ndev;i++){
        size_t trunk = 0;
        for(int o=0;o<G_offer_n;o++)
            if(qt_place_of(G_offer[o].name, G_offer[o].layer)==G.dev[i]) trunk += G_offer[o].bytes;
        size_t cap_i = 0;
        for(int j=0;j<ncap;j++) if(capdev[j]==G.dev[i]) cap_i = capacity[j];
        G_trunk_bytes[i] = trunk;                 /* by expert-device index, for qt_stats */
        G.budget[i] = G_trunk_only ? 0 : cap_i > trunk ? cap_i - trunk : 0;
        if(i == 0 && G.dev[0] == capdev[0] && trunk > cap_i && G_mirror_full > G_mirror_least && pcap[0] > cap_i){   /* the trunk into the mirrors' room */
            const size_t take = trunk - cap_i < G_mirror_full - G_mirror_least ? trunk - cap_i : G_mirror_full - G_mirror_least;
            G_mirror_room = G_mirror_full - take;
            fprintf(stderr,"[qtier] dev %d: %.2f GB of the KV mirrors' room to the trunk so that all of it is on the card (%.2f GB "
                           "left for the mirrors, %.2f GB for the whole context)\n",
                    G.dev[i], take/1073741824.0, G_mirror_room/1073741824.0, G_mirror_full/1073741824.0);
        }
        if(i == 0 && G_reserve_fn){   /* the planned places: out of the room the trunk and every expert leave (#3247) */
            size_t all_e = 0, left = cap_i > trunk ? cap_i - trunk : 0;
            if(!G_trunk_only && G.ne > 0){
                if(G_exact){ for(int l=0;l<G.nl;l++) all_e += (size_t)G.ne*G_lsl[l]; }
                else all_e = G.exp_bytes*(size_t)G.ne*(size_t)G.nl;
                left = left > all_e ? left - all_e : 0;
            }
            const size_t pl = G_reserve_fn(left, !G_trunk_only && G.ne > 0);
            if(!G_trunk_only) G.budget[i] = G.budget[i] > pl ? G.budget[i] - pl : 0;
        }
        /* with exact slots the experts' count at their layers' average slot */
        size_t per = G.exp_bytes;
        if(G_exact){ size_t all=0; for(int l=0;l<G.nl;l++) all+=G_lsl[l]; per = all/(size_t)G.nl; }
        /* The KV mirrors' room, where it alone keeps a GGUF's every expert off the card: what the budget lacks for them
         * comes out of it, down to its least, and the chain plans its mirror for the rest (qt_mirror_room), growing past
         * it by taking experts back. Qwen3.6-35B UD-Q4_K_M on an RTX PRO 4000 at its 128K default context kept 2.2 GB
         * for positions a chat never reaches, 543 of its 10240 experts off the card: a 2670-token prompt at 332 tok/s
         * and the decode at 96-99, against 4009 and 104-108 with every expert on it (--ctx 16384). */
        if(i == 0 && G.ndev == 1 && G_exact && G.budget[i] && G_mirror_full > G_mirror_least && !(bg && strcmp(bg,"auto") && atof(bg)>0)){
            size_t all_m = 0;
            for(int l=0;l<G.nl;l++) all_m += (size_t)G.ne*G_lsl[l];
            const size_t margin = (size_t)64 << 20;
            if(G.budget[i] < all_m && all_m + margin - G.budget[i] <= G_mirror_full - G_mirror_least){
                const size_t take = all_m + margin - G.budget[i];
                G.budget[i] += take;
                G_mirror_room = G_mirror_full - take;
                fprintf(stderr,"[qtier] dev %d: %.2f GB of the KV mirrors' room to the experts so that every one fits (%.2f GB left "
                               "for them; they grow past it by taking experts back)\n",
                        G.dev[i], take/1073741824.0, G_mirror_room/1073741824.0);
            }
        }
        /* the room every routed expert takes, at its own layer's slot with exact slots: the average over every
         * layer counted the dense ones' (no slot) too, so Flint UD-Q4_K_XL's 18.19 GB looked like room for all
         * 12032 (12545 at the average) where its arena held 10143; the staging kept nothing, and a 2525-token
         * prompt's host-pool experts went to the host's step (244 tok/s on an RTX PRO 4000) */
        size_t all_b = 0;
        if(G_exact){ for(int l=0;l<G.nl;l++) all_b += (size_t)G.ne*G_lsl[l]; }
        else all_b = per * G_short_experts;
        if(G_reserve_short && G.ndev == 1 && G.budget[i] && per && G.budget[i] < all_b){
            G.budget[i] = G.budget[i] > G_reserve_short ? G.budget[i] - G_reserve_short : 0;
            fprintf(stderr,"[qtier] dev %d: %.2f GB kept for a prompt chunk's experts from the host pool (fewer than all %zu fit)\n",
                    G.dev[i], G_reserve_short/1073741824.0, G_short_experts);
        }
        G_stage_extra = 0;
        if(G_stage_full > G_stage_base && G.ndev == 1 && G.budget[i] && per && G.nl > 0 && G.ne > 0){
            double all = (double)per * G.nl * G.ne, on = (double)G.budget[i] / all;
            if(on > 1) on = 1;
            size_t want = (size_t)((double)G_stage_full * (1.0 - on) * 1.2), cap = G.budget[i] / 16;
            if(want > G_stage_full) want = G_stage_full;
            if(want > cap) want = cap;
            if(want > G_stage_base){
                G_stage_extra = (want - G_stage_base + 255) / 256 * 256;
                G.budget[i] -= G_stage_extra;
                fprintf(stderr,"[qtier] dev %d: %.0f MiB more for a prompt's staging of the experts off the card (%.0f MiB in all; a layer's every expert %.0f MiB)\n",
                        G.dev[i], G_stage_extra/1048576.0, (G_stage_base+G_stage_extra)/1048576.0, G_stage_full/1048576.0);
            }
        }
        fprintf(stderr,"[qtier] dev %d: budget %.2f GB for experts (~%zu experts)%s\n",
                G.dev[i], G.budget[i]/1073741824.0, G.budget[i]/per,
                trunk ? " after trunk" : "");
    }
    if(G_int4_arena && !G_trunk_only && !qt_arena_up()){
        /* no arena: an expert costs what six cudaMallocs take */
        G_int4_arena = 0;
        G.exp_bytes = 3*dev_alloc_footprint((size_t)D*Ih/2) + 2*dev_alloc_footprint(G.sc_gu*sizeof(float))
                    + dev_alloc_footprint(G.sc_d*sizeof(float));
        fprintf(stderr,"[qtier] the int4 experts' arena was refused: a device allocation a matrix and its scales (%.2f MB an expert)\n",
                G.exp_bytes/1048576.0);
    }
    if(G_nat_arena && (G_trunk_only || !qt_arena_up())){
        /* no arena: an expert costs what its six device allocations take, as before */
        G_nat_arena = 0;
        G.exp_bytes = 3*dev_alloc_footprint(mat_bytes) + 2*dev_alloc_footprint(G.sc_gu*sizeof(float))
                    + dev_alloc_footprint(G.sc_d*sizeof(float));
        if(!G_trunk_only) fprintf(stderr,"[qtier] the experts' arena was refused: a device allocation an expert matrix (%.2f MB an expert)\n",
                                  G.exp_bytes/1048576.0);
    }
    if(G_nat_arena && G_arena_on && G.wfmt==8){
        /* the fp8 slot needs the backend's view of a matrix in memory it does not own: asked once, over the
         * first slot, before anything is staged for it. 0 from a backend without the entry point, or for an
         * arena that is not word-aligned: no arena then, and an expert is three uploads as without the switch */
        int di=-1; for(int i=0;i<G.ndev;i++) if(G_arena[i]){ di=i; break; }
        ColiCudaTensor *pv=NULL;
        if(di>=0 && !coli_cuda_tensor_at_f8(&pv, G_arena[di], (float *)((char *)G_arena[di]+G_aoff_s), G.D, G.Ih, G.dev[di])){
            qt_arena_down();
            G_nat_arena = 0;
            G.exp_bytes = 3*dev_alloc_footprint(mat_bytes) + 2*dev_alloc_footprint(G.sc_gu*sizeof(float))
                        + dev_alloc_footprint(G.sc_d*sizeof(float));
            fprintf(stderr,"[qtier] the backend has no fp8 view of an arena's slot: a device allocation an expert matrix (%.2f MB an expert)\n",
                    G.exp_bytes/1048576.0);
        }
        if(pv) coli_cuda_tensor_free(pv);
    }
    if(G_nat_arena && G_arena_on && G_stg_want){   /* the page-locked staging pool, one device */
        if(G_stg) qt_stg_down();   /* an earlier tier's kept pool: returned now if every buffer came back */
        if(G_stg) fprintf(stderr,"[qtier] no page-locked staging: an earlier tier's pool still has buffers out\n");
        else if(G.ndev==1 && (G_stg=coli_cuda_host_alloc(G.dev[0], (size_t)QT_STG_N*G_aslot))){
            for(int k=0;k<QT_STG_N;k++) G_stg_free[k]=QT_STG_N-1-k;
            G_stg_nfree=QT_STG_N; G_stg_dev=G.dev[0]; G_stg_sz=G_aslot;
            fprintf(stderr,"[qtier] dev %d: page-locked staging for the experts' uploads, %d buffers (%.0f MiB); %s\n",
                    G.dev[0], QT_STG_N, (double)QT_STG_N*G_aslot/1048576.0,
                    G.wfmt==8 ? "an fp8 expert is copied into one as it passes and goes to the card in one copy"
                              : "an expert is repacked outside the lock");
        } else fprintf(stderr,"[qtier] no page-locked staging (%s): the experts' uploads stage in pageable memory, under the lock\n",
                       G.ndev==1 ? "the device refused it" : "more than one device");
    }
#ifdef COLI_SYCL
    const char *adapt=getenv("QT_ADAPTIVE");
    G.packed=adapt && !strcmp(adapt,"1") && ne>0 && G.wfmt==4 && G_nat_arena && G_arena_on && !G_stream;
    G.adaptive=G.packed && G.ndev==1 && G_stg && !G_stg_closing;
    if(ne>0 && G.wfmt==4 && G_nat_arena && G_arena_on && !G_stream){
        G.layer_live=calloc((size_t)nl,sizeof *G.layer_live);
        if(!G.layer_live) goto fail_storage;
    }
    const char *promote=getenv("Q36_SYCL_GROUP_PROMOTE");
    G.group_promote=G.adaptive && promote && !strcmp(promote,"1");
    if(G.group_promote) fprintf(stderr,"[qtier] layer-preserving decode promotions enabled\n");
    /* Keep a physical spare within the existing allocation only if a partial
     * layer has at least two slots. Never sacrifice a whole layer. */
    if(G.adaptive && G_aslots[0]%ne>1){
        G.spare=1;
        G.budget[0]=(size_t)(G_aslots[0]-1)*G_aslot;
    }
    if(G.packed) fprintf(stderr,"[qtier] QT_ADAPTIVE=1: layer order, pinned batches %d, spare slot %d\n",
                         G.adaptive,G.spare);
    /* A transient expert must never overwrite a resident, an in-flight upload
     * or the adaptive prefetch spare. Remove its slot before warmup plans any
     * uploads. Do not grow the arena or reduce a full device's residency. */
    const int route=q36_route_mode();
    if((route==QR_AUTO || route==QR_GPU) &&
       G_nat_arena && G_arena_on && G.wfmt==4 && G.egs==64 && !G_stream){
        int homed[QT_MAX_DEV]={0};
        for(int l=0;l<nl;l++) for(int e=0;e<ne;e++) homed[home2(l,e)]++;
        for(int i=0;i<G.ndev;i++){
            int keep=i==0 ? G.spare : 0;
            if(G_aslots[i]>=homed[i] || G_anfree[i]<=1+keep) continue;
            G.batch_slot[i]=1+G_afree[i][--G_anfree[i]];
            G.budget[i]=(size_t)(G_anfree[i]-keep)*G_aslot;
            fprintf(stderr,"[qtier] dev %d: one transient expert slot, %d resident slots, %d prefetch\n",
                    G.dev[i],G_anfree[i]-keep,keep);
        }
    }
#endif
#ifdef COLI_SYCL
    const char *declined=q38_split_plan(selected,budgets_known);
    if(declined) fprintf(stderr,"[qtier] qwen38: SYCL split declined: %s\n",declined);
#endif
    if(G.wfmt==QT_GGUF && G.exp_bytes==G_aslot && !G_trunk_only && !qt_arena_up()){
#ifdef COLI_SYCL
        if(G.q38_split){
            fprintf(stderr,"[qtier] qwen38: SYCL split declined: arena allocation failed\n");
            q38_split_clear();
        }
#endif
        /* no arena: an expert costs what three cudaMallocs take */
        G.exp_bytes=0;
        for(int l=0;l<nl;l++){
            size_t e = 2*dev_alloc_footprint((G_gmb[l]+3*(size_t)Ih)/4*4) + dev_alloc_footprint((G_gmbd[l]+3*(size_t)D)/4*4);
            if(e>G.exp_bytes) G.exp_bytes=e;
        }
        fprintf(stderr,"[qtier] the GGUF experts' arena was refused: a device allocation an expert matrix (%.2f MB an expert)\n",
                G.exp_bytes/1048576.0);
    }
    /* qt_issue strides each device's block by QT_MAX_ROWS*D floats (its max
     * row count), not 8*D: a device other than 0 with a full 32-row issue
     * used to run past its own slice and off the end of this allocation
     * (#1339). The stride and G.is_k's row capacity are the same constant. */
    { const char *fl=getenv("QT_FAIL_INIT_LATE"); if(fl && *fl=='1') goto fail_storage; }   /* tests: a refusal after the arena and the pool */
    G.is_x_floats=(size_t)G.ndev*QT_MAX_ROWS*D;
    G.is_x=malloc(G.is_x_floats*sizeof(float));
    if(!G.is_x) goto fail_storage;
    if(pthread_mutex_init(&G.mx,NULL)) goto fail_storage;
    if(pthread_cond_init(&G.cv,NULL)) goto fail_mutex;
    if(pthread_cond_init(&G.cv_take,NULL)) goto fail_cv;
    qt_aff_get(&aff); qt_aff_widen(&aff);                  /* the uploader inherits this mask */
    int th_ok=pthread_create(&G.th,NULL,uploader,NULL)==0;
    qt_aff_restore(&aff);
    if(!th_ok) goto fail_cv_take;
    G.on=1;
    if(G_trunk_only)
        fprintf(stderr,"[qtier] " COLI_GPU_NAME ": the dense trunk only, the experts of this container stay on the CPU\n");
    else
        fprintf(stderr,"[qtier] " COLI_GPU_W " VRAM expert tier active: %d device(s), %.2f MB/expert%s\n",
                G.ndev, G.exp_bytes/1048576.0, G_stream ? ", copied as they pass" : "");
    /* The launcher and coli doctor recognise a Windows CUDA_DLL build by this
     * literal in the binary (they cannot read an import table for a DLL
     * loaded at run time); without it a working GPU build of this engine read
     * as CPU-only and --gpu was refused (#1533). */
    fprintf(stderr,COLI_GPU_TAG " mode: routed experts (qwen36 VRAM tier)\n");
    return 1;

fail_cv_take:
    pthread_cond_destroy(&G.cv_take);
fail_cv:
    pthread_cond_destroy(&G.cv);
fail_mutex:
    pthread_mutex_destroy(&G.mx);
fail_storage:
    free(G.fill_order); G.fill_order=NULL;
    free(G.is_x); G.is_x=NULL; G.is_x_floats=0;
    free(G.heat0); G.heat0=NULL;
#ifdef COLI_SYCL
    q38_split_clear();
    free(G.layer_live); G.layer_live=NULL;
#endif
    free(G.slot); G.slot=NULL;
    G_lmh.dev_ok=0;
    /* the arenas and the staging pool this call made: nothing resident points into them yet; without this
     * they stayed allocated and G_arena_on stayed set for whatever ran next */
    qt_arena_down(); G_nat_arena=0; G_int4_arena=0;
    qt_stg_down();
    /* CUDA contexts may also serve standalone dense projections. */
    return 0;
}

int qt_ready(void){ return G.on; }
int qt_vision_matmul(float *y, const float *x, const float *w, int rows, int in, int out){
    return G.on && G.ndev > 0 && coli_cuda_vision_linear(G.dev[0], y, x, w, rows, in, out);
}
int qt_vision_attention(float *out, const float *qkv, int n, int heads, int D, float scale){
    return G.on && G.ndev > 0 && coli_cuda_vision_attention(G.dev[0], out, qkv, n, heads, D, scale);
}
int qt_vision_blocks(float *x, int n, int heads, int D, int inter, float eps, const float *cos_t, const float *sin_t,
                     const float *const *mats, int count){
    if(!G.on || G.ndev < 1 || count < 1 || !mats) return 0;
    ColiCudaVisBlock *b = (ColiCudaVisBlock *)malloc((size_t)count * sizeof *b);
    if(!b) return 0;
    for(int l = 0; l < count; l++){
        const float *const *m = mats + (size_t)l * QT_VIS_MATS;
        b[l] = (ColiCudaVisBlock){m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]};
    }
    int ok = coli_cuda_vision_blocks(G.dev[0], x, n, heads, D, inter, eps, cos_t, sin_t, b, count);
    free(b);
    return ok;
}
int qt_streaming(void){ return G.on && G_stream; }
int qt_experts_on(void){
    if(!G.on || G_trunk_only) return 0;
    for(int i=0;i<G.ndev;i++) if(G.budget[i]>=G.exp_bytes) return 1;
    return 0;
}

/* coli_cuda_tensor_upload, or with rows (qwen36_tier.h) a block format a range of rows at a time
 * through rows' buffer: the host never holds the whole matrix */
static int qt_upload(ColiCudaTensor **t, const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O, int dev){
    if(!rows) return coli_cuda_tensor_upload(t, w, sc, fmt, I, O, dev);
    int step = rows->row_bytes ? (int)(rows->cap / rows->row_bytes) : 0;
    if(rows->align > 1) step -= step % rows->align;
    if(fmt < 100 || step < 1) return 0;
    for(int r0 = 0; r0 < O; r0 += step){
        const int n = O - r0 < step ? O - r0 : step;
        if(!rows->read(rows->ctx, r0, n, rows->buf) || !coli_cuda_tensor_upload_rows(t, rows->buf, fmt, I, O, dev, r0, n)){
            coli_cuda_tensor_free(*t); *t = NULL;
            return 0;
        }
    }
    return 1;
}

int qt_lmhead_init_fmt(const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O){
    if(!G_lmh.dev_ok||!G.on||!(w||rows)||(fmt<100&&!sc)) return 0;
    int dev=G_lmh.dev;
    if(!qt_upload(&G_lmh.t,w,rows,sc,fmt,I,O,dev)){
        fprintf(stderr,"[lmh] lm_head upload failed -> stays on CPU\n");
        return 0;
    }
    G_lmh.dev=dev; G_lmh.on=1; G_lmh.fmt=fmt;
#ifdef COLI_SYCL
    G_lmh.I=I; G_lmh.O=O;
#endif
    fprintf(stderr,"[lmh] lm_head [%d x %d] %s resident on " COLI_GPU_DEV " %d (%.2f GB)\n",
            O,I,fmt>=100?"the GGUF's blocks":"int8",dev,coli_cuda_tensor_bytes(G_lmh.t)/1073741824.0);
    return 1;
}
int qt_lmhead_init(const int8_t *q, const float *sc, int I, int O){ return qt_lmhead_init_fmt(q, NULL, sc, 1, I, O); }

int qt_dnproj_init_fmt(int layer, const void *w, const QtRows *rows, const float *sc, int fmt,
                       int I, int O, int device){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS) return 0;
    if(device == QT_PLACE_CPU || !(w || rows) || (fmt < 100 && !sc)) return 0;
    /* No G.on requirement: the projections are independent of the expert tier,
     * so they can be measured on a card that holds no experts at all. */
    if(!qt_upload(&G_dnp[layer].t, w, rows, sc, fmt, I, O, device)){
        fprintf(stderr,"[dnp] layer %d upload failed -> stays on CPU\n", layer);
        return 0;
    }
    G_dnp[layer].dev = device; G_dnp[layer].on = 1; G_dnp[layer].fmt = fmt; G_dnp[layer].O = O;
    return 1;
}
int qt_dnproj_z_init_fmt(int layer, const void *w, const QtRows *rows, int fmt, int I, int O, int device){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS || !G_dnp[layer].on || G_dnp[layer].dev != device || !(w || rows) || fmt < 100) return 0;
    if(!qt_upload(&G_dnz[layer].t, w, rows, NULL, fmt, I, O, device)){
        fprintf(stderr,"[dnp] layer %d: z's upload failed -> the in_proj stays on CPU\n", layer);
        coli_cuda_tensor_free(G_dnp[layer].t); G_dnp[layer].t = NULL; G_dnp[layer].on = 0;
        return 0;
    }
    G_dnz[layer].dev = device; G_dnz[layer].on = 1; G_dnz[layer].fmt = fmt; G_dnz[layer].O = O;
    return 1;
}
ColiCudaTensor *qt_dnproj_z_tensor(int layer, int *dev){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS || !G_dnp[layer].on || !G_dnz[layer].on || !G_dnz[layer].t) return NULL;
    if(dev) *dev = G_dnz[layer].dev;
    return G_dnz[layer].t;
}
int qt_dnproj_init(int layer, const int8_t *q, const float *sc,
                   int I, int O, int device){ return qt_dnproj_init_fmt(layer, q, NULL, sc, 1, I, O, device); }

/* ---- generic resident dense matrices (Qwen3.8 trunk) -----------------------
 * Same mechanism as lmhead/dnproj -- an int8 per-row tensor resident on one
 * device, one GEMV per call -- but addressed by a handle the engine keeps in
 * its weight, so any matrix of any layer can live on the GPU without the
 * tier learning its name. The engine offers sizes through qt_trunk_offer(),
 * asks qt_place_of() where each went, and hands the quantized bytes here. */
#define QT_DENSE_MAX 1024
static struct { ColiCudaTensor *t; int dev, on, fmt; size_t bytes; } G_dense[QT_DENSE_MAX];
static int G_dense_n;
int qt_dense_init_fmt(const void *w, const QtRows *rows, const float *sc, int fmt, int I, int O, int device){
    if(device == QT_PLACE_CPU || !(w || rows) || (fmt < 100 && !sc) || I <= 0 || O <= 0) return -1;
    if(G_dense_n >= QT_DENSE_MAX) return -1;
    int h = G_dense_n;
    if(!qt_upload(&G_dense[h].t, w, rows, sc, fmt, I, O, device)){
        fprintf(stderr,"[dense] upload [%d x %d] to dev %d failed -> stays on CPU\n", O, I, device);
        return -1;
    }
    G_dense[h].dev = device; G_dense[h].on = 1; G_dense[h].fmt = fmt; G_dense[h].bytes = coli_cuda_tensor_bytes(G_dense[h].t);
    G_dense_n++;
    return h;
}
int qt_dense_init(const int8_t *q, const float *sc, int I, int O, int device){ return qt_dense_init_fmt(q, NULL, sc, 1, I, O, device); }
int qt_dense_matmul_batch(int h, float *y, const float *x, int S, int I, int O){
    if(h < 0 || h >= G_dense_n || !G_dense[h].on || S <= 0) return 0;
    if(coli_cuda_matmul(&G_dense[h].t, y, x, NULL, NULL, G_dense[h].fmt, S, I, O, G_dense[h].dev, 0)) return 1;
    fprintf(stderr,"[dense] handle %d GPU matmul failed; CPU from here on\n", h);
    G_dense[h].on = 0;
    return 0;
}
/* Qwen3.8's Q38_TRUNK_GPU_I8: a resident int8 matrix (fmt 1) times activations the engine quantized as its CPU path
 * does (coli_cuda_matmul_i8act): the CPU's bits. 0: not done (not int8, not resident, the backend refused). */
int qt_dense_matmul_i8act(int h, float *y, const signed char *xq, const float *sx, int S, int I, int O){
    if(h < 0 || h >= G_dense_n || !G_dense[h].on || G_dense[h].fmt != 1 || S <= 0) return 0;
    return coli_cuda_matmul_i8act(G_dense[h].t, y, xq, sx, S, I, O);
}
int qt_dense_matmul(int h, float *y, const float *x, int I, int O){
    return qt_dense_matmul_batch(h, y, x, 1, I, O);
}
ColiCudaTensor *qt_dense_tensor(int h, int *dev){
    if(h < 0 || h >= G_dense_n || !G_dense[h].on || !G_dense[h].t) return NULL;
    if(dev) *dev = G_dense[h].dev;
    return G_dense[h].t;
}
ColiCudaTensor *qt_dnproj_tensor(int layer, int *dev){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS || !G_dnp[layer].on || !G_dnp[layer].t) return NULL;
    if(dev) *dev = G_dnp[layer].dev;
    return G_dnp[layer].t;
}
ColiCudaTensor *qt_lmhead_tensor(int *dev){
    if(!G_lmh.on || !G_lmh.t) return NULL;
    if(dev) *dev = G_lmh.dev;
    return G_lmh.t;
}
#ifdef COLI_SYCL
/* Rows [row0, row0 + n) of the lm_head as a tensor of their own on device dev, one of the tier's cards: a chain
 * that splits the head by vocabulary between two cards (qwen36_cuda_chain.h). Only where the whole head is int8
 * rows on a card (fmt 1, placed as COLI_PLACE / the automatic placement put it); q and sc are its every row as the
 * engine holds them in RAM (the CPU path's), so each row is the uploaded head's row, byte for byte. The tier frees
 * it with the rest. NULL: not so placed, dev not the tier's, the upload refused. */
ColiCudaTensor *qt_lmhead_part(const int8_t *q, const float *sc, int I, int O, int row0, int n, int dev){
    if(!G.on || !G_lmh.on || !G_lmh.t || G_lmh.fmt != 1 || !q || !sc || I < 1 || row0 < 0 || n < 1 || row0 + n > O) return NULL;
    int k = 0, mine = 0;
    if(G_lmh.I != I || G_lmh.O != O) return NULL;
    for(int i = 0; i < G.ndev; i++) if(G.dev[i] == dev) mine = 1;
    if(!mine && dev != G_lmh.dev) return NULL;
    while(k < QT_LMH_PARTS && G_lmh_part[k]) k++;
    if(k == QT_LMH_PARTS) return NULL;
    if(!coli_cuda_tensor_upload(&G_lmh_part[k], q + (size_t)row0 * I, sc + row0, 1, I, n, dev)){
        G_lmh_part[k] = NULL;
        fprintf(stderr,"[SYCL] lm_head rows %d..%d: the upload to card %d failed\n", row0, row0 + n - 1, dev);
        return NULL;
    }
    fprintf(stderr,"[SYCL] lm_head rows %d..%d on card %d too (%.2f GB)\n", row0, row0 + n - 1, dev,
            coli_cuda_tensor_bytes(G_lmh_part[k])/1073741824.0);
    return G_lmh_part[k];
}
#endif
int qt_dense_count(void){ return G_dense_n; }

int qt_dnproj_ready(int layer){
    return layer >= 0 && layer < QT_DN_MAX_LAYERS && G_dnp[layer].on;
}
int qt_dnproj_matmul_batch(int layer, float *y, const float *x, int S, int I, int O){
    if(!qt_dnproj_ready(layer) || S <= 0) return 0;
    if(G_dnz[layer].on){   /* two tensors: qkv's rows then z's, each row of y qkv ++ z as one tensor gives it */
        const int Oq = G_dnp[layer].O, Oz = G_dnz[layer].O;
        if(Oq + Oz != O) return 0;
        float *yq = S == 1 ? y : malloc((size_t)S * Oq * sizeof(float)), *yz = S == 1 ? y + Oq : malloc((size_t)S * Oz * sizeof(float));
        int ok = yq && yz &&
                 coli_cuda_matmul(&G_dnp[layer].t,yq,x,NULL,NULL,G_dnp[layer].fmt,S,I,Oq,G_dnp[layer].dev,0) &&
                 coli_cuda_matmul(&G_dnz[layer].t,yz,x,NULL,NULL,G_dnz[layer].fmt,S,I,Oz,G_dnz[layer].dev,0);
        if(ok && S > 1)
            for(int s = 0; s < S; s++){
                memcpy(y + (size_t)s * O, yq + (size_t)s * Oq, (size_t)Oq * sizeof(float));
                memcpy(y + (size_t)s * O + Oq, yz + (size_t)s * Oz, (size_t)Oz * sizeof(float));
            }
        if(S > 1){ free(yq); free(yz); }
        if(ok) return 1;
        if(!yq || !yz) return 0;   /* no host memory: this call on the CPU, the tensors stay */
        fprintf(stderr,"[dnp] layer %d GPU matmul failed; CPU from here on\n", layer);
        G_dnp[layer].on = 0; G_dnz[layer].on = 0;
        return 0;
    }
    if(coli_cuda_matmul(&G_dnp[layer].t,y,x,NULL,NULL,G_dnp[layer].fmt,S,I,O,G_dnp[layer].dev,0))
        return 1;
    fprintf(stderr,"[dnp] layer %d GPU matmul failed; CPU from here on\n", layer);
    G_dnp[layer].on = 0;
    return 0;
}

/* ---- the DeltaNet layer on the device (see qwen36_tier.h) ---------------- */
static struct { ColiCudaDn *d; int dev, on; ColiCudaTensor *proj, *projz, *outp; } G_dn[QT_DN_MAX_LAYERS];
int qt_dn_gpu_ready(int layer){ return layer >= 0 && layer < QT_DN_MAX_LAYERS && G_dn[layer].on; }
int qt_dn_gpu_init(int layer, int vh, int vk, int kdim, int vdim, int conv_dim, int convk, int hidden,
                   const float *conv_w, const float *norm_w, float eps, int dnout_handle_plus1){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS) return 0;
    if(!qt_dnproj_ready(layer)) return 0;                              /* the in_proj must be on the card */
    int h = dnout_handle_plus1 - 1;
    if(h < 0 || h >= G_dense_n || !G_dense[h].on) return 0;             /* and the out_proj */
    if(G_dense[h].dev != G_dnp[layer].dev) return 0;                    /* on the same card */
    ColiCudaDn *d = coli_cuda_dn_create(G_dnp[layer].dev, vh, vk, kdim, vdim, conv_dim, convk, hidden, conv_w, norm_w, eps, 0);
    if(!d) return 0;                                                    /* older backend or no memory: CPU path stands */
    G_dn[layer].d = d; G_dn[layer].dev = G_dnp[layer].dev; G_dn[layer].on = 1;
    G_dn[layer].proj = G_dnp[layer].t; G_dn[layer].projz = G_dnz[layer].on ? G_dnz[layer].t : NULL; G_dn[layer].outp = G_dense[h].t;
    return 1;
}
/* The same layer from three dense handles (qwen38: dnqkv, dnz, dnout as the
 * engine's own trunk items), all on one device; gate_sigmoid selects the
 * gated norm's gate (sigmoid(z) for Qwen3.8, silu(z) for Qwen3.6). */
int qt_dn_gpu_init_dense(int layer, int vh, int vk, int kdim, int vdim, int conv_dim, int convk, int hidden,
                         const float *conv_w, const float *norm_w, float eps, int gate_sigmoid,
                         int proj_handle_plus1, int projz_handle_plus1, int dnout_handle_plus1){
    if(layer < 0 || layer >= QT_DN_MAX_LAYERS) return 0;
    int hp = proj_handle_plus1 - 1, hz = projz_handle_plus1 - 1, ho = dnout_handle_plus1 - 1;
    if(hp < 0 || hp >= G_dense_n || !G_dense[hp].on) return 0;
    if(hz < 0 || hz >= G_dense_n || !G_dense[hz].on) return 0;
    if(ho < 0 || ho >= G_dense_n || !G_dense[ho].on) return 0;
    if(G_dense[hp].dev != G_dense[hz].dev || G_dense[hp].dev != G_dense[ho].dev) return 0;   /* one card */
    ColiCudaDn *d = coli_cuda_dn_create(G_dense[hp].dev, vh, vk, kdim, vdim, conv_dim, convk, hidden, conv_w, norm_w, eps, gate_sigmoid);
    if(!d) return 0;
    G_dn[layer].d = d; G_dn[layer].dev = G_dense[hp].dev; G_dn[layer].on = 1;
    G_dn[layer].proj = G_dense[hp].t; G_dn[layer].projz = G_dense[hz].t; G_dn[layer].outp = G_dense[ho].t;
    return 1;
}
int qt_dn_gpu_set_state(int layer, const float *ring, const float *rec){
    return qt_dn_gpu_ready(layer) && coli_cuda_dn_set_state(G_dn[layer].d, ring, rec);
}
int qt_dn_gpu_get_state(int layer, float *ring, float *rec){
    /* also after a failed step (on == 0): the object still holds the state */
    return layer >= 0 && layer < QT_DN_MAX_LAYERS && G_dn[layer].d && coli_cuda_dn_get_state(G_dn[layer].d, ring, rec);
}
int qt_dn_gpu_step(int layer, const float *x, float *out, const float *egh, const float *beta){
    if(!qt_dn_gpu_ready(layer)) return 0;
    if(coli_cuda_dn_step(G_dn[layer].d, G_dn[layer].proj, G_dn[layer].projz, G_dn[layer].outp, x, out, egh, beta)) return 1;
    fprintf(stderr,"[dn] layer %d GPU step failed; CPU from here on\n", layer);
    G_dn[layer].on = 0;
    return 0;
}
static void dn_gpu_free_all(void){
    for(int l=0;l<QT_DN_MAX_LAYERS;l++){ if(G_dn[l].d) coli_cuda_dn_free(G_dn[l].d); G_dn[l].d=NULL; G_dn[l].on=0; }
}

int qt_dnproj_matmul(int layer, float *y, const float *x, int I, int O){
    return qt_dnproj_matmul_batch(layer, y, x, 1, I, O);
}

int qt_lmhead_matmul(float *y, const float *x, int I, int O){
    if(!G_lmh.on) return 0;
    /* cached-tensor path: upload params are ignored once *t exists */
    if(coli_cuda_matmul(&G_lmh.t,y,x,NULL,NULL,G_lmh.fmt,1,I,O,G_lmh.dev,0)) return 1;
    fprintf(stderr,"[lmh] GPU matmul failed; falling back to CPU from here on\n");
    G_lmh.on=0;
    return 0;
}

/* Is (layer,eid) currently VRAM-resident? (used to free RAM-side int8 copies) */
/* ---- the dense chain's routed experts (qwen36_cuda_chain.h, qwen38_cuda_chain.h) ----
 * The chain reads the residents' tensors by address from a table it builds when the epoch
 * moved, and holds the tier for each forward that reads that table: no swap writes into a
 * resident's buffers while one is in flight (an eviction only clears the flag at once,
 * which moves the epoch; its buffers wait for the hold to drop). The books qt_issue keeps
 * for the experts it serves, qt_chain_count keeps for the chain's. */
static void qt_lfru_tick_locked(int skip_full_scan);
static int G_tick_rows_more;   /* qt_chain_count_rows' rows but the last (qt_lfru_tick_locked) */
/* ---- the host pool: the RAM cache the device copies a prompt chunk's experts from -------------
 * A prompt chunk routes nearly every expert of a layer, and the CPU's step costs per row while a
 * copy over the bus costs per expert: from a few dozen rows up, copying a layer's non-resident
 * experts into VRAM (the chain's staging, one layer at a time, the copy of the next overlapping
 * the layer before) and running them there beats the host's step. The engine's RAM cache serves
 * the copies as it is, page-locked here (a copy at the bus's full rate, no second copy in RAM).
 * A decode step's slots stay the CPU's. On when the RAM holds every expert (no slot is ever
 * recycled), one device, and the RAM copy is a layout the device's GEMMs read: expert_ffn.h's
 * planar int4 per 64 (coli_cuda_planar_rows), int4 in pairs (a per-row container, or per group
 * off the shared kernel: the bytes the residents' tensors hold, gate, up and down in one block),
 * or a GGUF's rows as the file has them (gate, up and down back to back, no scales; the engine
 * holds them so when this tier takes a GGUF's experts). A per-row container had none: its
 * 12.7K-token prompt ran the experts outside VRAM on the CPU (#2734). COLI_CUDA_HOST_POOL=0 off. */
/* The warm start pools the experts off the card, and the residents' copies too when the card holds
 * fewer than every expert and the chain runs; G_host_all: it did, every one (qt_chain_host_all). */
static int G_host_on = -1, G_host_all;
static unsigned long long G_host_n, G_host_bytes;
static int host_pool_on(void){
    if(G_host_on >= 0) return G_host_on;
    const char *e = getenv("COLI_CUDA_HOST_POOL");
    G_host_on = !(e && *e == '0') && G.on && !G_stream && !G_trunk_only && G.ndev == 1 &&
                ((G_src_planar && G.wfmt == 4 && G.egs == 64 && coli_cuda_planar_rows(G.dev[0], G.D, G.Ih)) ||
                 (!G_src_planar && G.wfmt == 4) || G.wfmt == QT_GGUF);
    return G_host_on;
}
/* Why the host pool is off, NULL when it is on (or the tier is): the startup says it, since a
 * prompt chunk's experts outside VRAM then take the host's step, a long prompt ten times slower. */
const char *qt_chain_host_off(void){
    if(!G.on || G_trunk_only || host_pool_on()) return NULL;
    const char *e = getenv("COLI_CUDA_HOST_POOL");
    if(e && *e == '0') return COLI_GPU_SW "_HOST_POOL=0";
    if(G_stream) return G_note_copy && !G_fp8_stream ? "the engine's expert bytes live for a call only" : "the RAM holds fewer than every expert";
    if(G.ndev != 1) return "more than one device";
    if(G.wfmt == 1) return "int8 experts";
    if(G.wfmt == 8) return "fp8 experts";
    if(G.wfmt == 4 && G_src_planar) return "planar int4 the device's GEMMs do not read at these widths";
    return "the experts' format";
}
/* the host pool's int4 in expert_ffn.h's planar blocks (else in pairs, as the residents hold it) */
int qt_chain_host_planar(void){ return G.on && G_host_on > 0 && G.wfmt == 4 && G_src_planar; }
/* a host pool expert's bytes: its matrices (three of mb, a GGUF's gate, up and down) and scales */
static size_t host_w_bytes(int layer){ return G.wfmt == QT_GGUF ? 2*G_gmb[layer] + G_gmbd[layer] : 3*((size_t)G.D*G.Ih/2); }
static size_t host_s_bytes(void){ return G.wfmt == QT_GGUF ? 0 : (2*G.sc_gu + G.sc_d)*sizeof(float); }
void qt_note_host(int layer,int eid,
                  const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
                  const float *gs,const float *us,const float *ds){
    const int gg = G.wfmt == QT_GGUF;
    if(!G.on || !g4 || (!gs && !gg) || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return;
    size_t mb = gg ? G_gmb[layer] : (size_t)G.D*G.Ih/2, wb = host_w_bytes(layer), sb = host_s_bytes();
    /* one block each: the three matrices and the three scale arrays, as the engine's slot holds them */
    if(u4 != g4 + mb || d4 != g4 + 2*mb || (!gg && (us != gs + G.sc_gu || ds != gs + 2*G.sc_gu))) return;
    pthread_mutex_lock(&G.mx);
    QSlot *s = qs(layer,eid);
    int skip = !host_pool_on() || s->hreg || G.th_stop;   /* decided once, under the lock (the warm start's threads) */
    int remember=!skip;
#ifdef COLI_SYCL
    /* For the fully cached warm start the caller's bytes live until shutdown.
     * Keep their addresses even on multiple devices with no host registration. */
    if(G.batch_slot[home2(layer,eid)] && !G.th_stop && !s->g4) remember=1;
#endif
    if(remember){ s->g4=g4; s->u4=u4; s->d4=d4; s->gs=gg?NULL:gs; s->us=gg?NULL:us; s->ds=gg?NULL:ds; }
    pthread_mutex_unlock(&G.mx);
    if(skip) return;
    if(!coli_cuda_host_register((void *)g4, wb)) return;
    if(sb && !coli_cuda_host_register((void *)gs, sb)){ coli_cuda_host_unregister((void *)g4); return; }
    pthread_mutex_lock(&G.mx);
    s->hreg = 1; G.epoch++; if(G.chg_on) G.chg_over=1;
    G_host_n++; G_host_bytes += wb + sb;
    pthread_mutex_unlock(&G.mx);
}
int qt_chain_host(int layer,int eid,const void **w,size_t *wb,const float **sc,size_t *sb){
    if(!G.on || G_host_on <= 0 || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return 0;
    pthread_mutex_lock(&G.mx);
    QSlot *s = qs(layer,eid);
    int r = s->hreg;
    if(r){
        *w = s->g4; *wb = host_w_bytes(layer);
        *sc = s->gs; *sb = host_s_bytes();
    }
    pthread_mutex_unlock(&G.mx);
    return r;
}
int qt_chain_host_count(void){ return G.on && G_host_on > 0 ? (int)G_host_n : 0; }
/* Every expert in the pool: the residents' copies too, the slots' own (qt_note_planned kept
 * them), page-locked once the warm start's loop has done the non-residents. An expert the card
 * lets go (a promotion, a swap, the KV mirrors' give-back) is then in the pool already, for a
 * prompt chunk of any size, and the follow below has nothing to do. The residents come last: if
 * the page-locks run out, those of the experts the pool is for are taken. The follow is turned
 * off (G_host_all) only if every expert with a RAM copy ended up in the pool: with one left out
 * (a page-lock refused) it stays on, as before this existed, so that an expert leaving the card
 * still joins. 1 when the pool holds them all. Cleared at the exit. */
int qt_chain_host_all(void){
    if(!G.on || !host_pool_on()) return 0;
    for(int i=0; i<G.nl*G.ne; i++){
        pthread_mutex_lock(&G.mx);
        const QSlot c = G.slot[i];
        pthread_mutex_unlock(&G.mx);
        if(!c.hreg && c.g4) qt_note_host(i/G.ne, i%G.ne, c.g4, c.u4, c.d4, c.gs, c.us, c.ds);
    }
    int out = 0;
    pthread_mutex_lock(&G.mx);
    for(int i=0; i<G.nl*G.ne; i++) out += G.slot[i].g4 && !G.slot[i].hreg;
    G_host_all = out == 0;
    pthread_mutex_unlock(&G.mx);
    return G_host_all;
}
/* The pool follows the residents. The warm start page-locks the experts it leaves in RAM; the
 * chain's promotions and the tier's LFRU swaps then trade experts between the card and the RAM, and
 * the pool kept its first set: an expert that left the card was not in it, so a prompt chunk's
 * layer holding one went to the host's step whole (q36cc_stage_table), and one that came in kept
 * its RAM page-locked for nothing. Before a large prompt chunk (Q36CC_FOLLOW_ROWS) the chain calls
 * this: the non-residents join the pool, the residents leave it; the CUDA calls outside the lock,
 * as in qt_note_host. Nothing when the pool holds every expert (qt_chain_host_all).
 * 1 when the pool changed; *joined and *left say how many. */
int qt_chain_host_follow(int *joined,int *left){
    *joined=*left=0;
    if(!G.on || G_host_on <= 0 || G_host_all) return 0;
    size_t n = (size_t)G.nl*G.ne, mb = (size_t)G.D*G.Ih/2, sb = (2*G.sc_gu + G.sc_d)*sizeof(float);
    int *mv = malloc(n*sizeof(int)), nj = 0, nl = 0;   /* the joins from the front, the leaves from the back */
    if(!mv) return 0;
    pthread_mutex_lock(&G.mx);
    for(size_t i=0; i<n && !G.th_stop; i++){
        QSlot *s = &G.slot[i];
        if(!s->resident && !s->hreg && s->g4 && s->gs &&
           s->u4 == s->g4 + mb && s->d4 == s->g4 + 2*mb && s->us == s->gs + G.sc_gu && s->ds == s->gs + 2*G.sc_gu)
            mv[nj++] = (int)i;
        else if(s->resident && s->hreg){   /* out of qt_chain_host now, released below */
            s->hreg = 0; G_host_n--; G_host_bytes -= 3*mb + sb; mv[n-1-nl++] = (int)i;
        }
    }
    pthread_mutex_unlock(&G.mx);
    /* the slots' RAM stays where it is: the pool is on only when the RAM holds every expert */
    for(int k=0; k<nl; k++){ QSlot *s = &G.slot[mv[n-1-k]]; coli_cuda_host_unregister((void *)s->g4); coli_cuda_host_unregister((void *)s->gs); }
    int in = 0;
    for(int k=0; k<nj; k++){
        QSlot *s = &G.slot[mv[k]];
        if(!coli_cuda_host_register((void *)s->g4, 3*mb)) continue;
        if(!coli_cuda_host_register((void *)s->gs, sb)){ coli_cuda_host_unregister((void *)s->g4); continue; }
        pthread_mutex_lock(&G.mx);
        int still = !s->resident && !s->hreg && !G.th_stop;
        if(still){ s->hreg = 1; G_host_n++; G_host_bytes += 3*mb + sb; }
        pthread_mutex_unlock(&G.mx);
        if(still) in++;
        else { coli_cuda_host_unregister((void *)s->g4); coli_cuda_host_unregister((void *)s->gs); }
    }
    free(mv);
    *joined = in; *left = nl;
    return in + nl > 0;
}

unsigned qt_chain_epoch(void){
    if(!G.on) return 0;
    pthread_mutex_lock(&G.mx);
    unsigned e=G.epoch;
    pthread_mutex_unlock(&G.mx);
    return e;
}
int qt_chain_devices(void){ return G.on ? G.ndev : 0; }
int qt_chain_device(int k){ return G.on && k>=0 && k<G.ndev ? G.dev[k] : -1; }
#ifdef COLI_SYCL
void qt_peer_context_want(int on){ G_peer_want = on; }
#endif
int qt_chain_history(void){ return G.on && G.heat0; }
int qt_chain_resident(int layer,int eid,int device,ColiCudaTensor **g,ColiCudaTensor **u,ColiCudaTensor **d){
    if(!G.on || G_trunk_only || G_chain_own || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return 0;
    pthread_mutex_lock(&G.mx);
    QSlot *s=qs(layer,eid);
    int r=s->resident && s->tg && s->tu && s->td && G.dev[home2(layer,eid)]==device;
    if(r){ *g=s->tg; *u=s->tu; *d=s->td; }
    pthread_mutex_unlock(&G.mx);
    return r;
}
void qt_chain_hold(int on){
    if(!G.on) return;
    pthread_mutex_lock(&G.mx);
    if(on){
        G.chain_hold++;
        while(G.uploading && !G.th_stop) wait_take_locked();   /* an upload in flight ends before the forward */
    }
    else if(G.chain_hold>0 && --G.chain_hold==0) pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);
}
static void qt_chain_count_rows_mode(int layer,const int *eids,int rows,int K,int skip_full_scan){
    if(!G.on || layer<0 || layer>=G.nl || rows<1) return;
    pthread_mutex_lock(&G.mx);
    if(G.th_stop){ pthread_mutex_unlock(&G.mx); return; }
    for(int row=0;row<rows;row++){
        /* Decay and pending moves precede this row's routes, as in a single-row call. */
        if(layer==0){ G_tick_rows_more = row+1<rows; qt_lfru_tick_locked(skip_full_scan); G_tick_rows_more = 0; }
        for(int k=0;k<K;k++){
            int eid=eids[(size_t)row*K+k];
            if(eid<0 || eid>=G.ne) continue;
            QSlot *s=qs(layer,eid);
            if(s->conv<0xFFFFFFFFu) s->conv++;
            if(s->resident){ if(s->heat<0xFFFFFFFFu) s->heat++; G.hits[home2(layer,eid)]++; }
            else {
                G.miss++;
                if(QT_DIRECT_PROMOTION_OFF) continue;
                if(!G.pm){ G.pm=malloc(QT_PM_CAP*sizeof(int)); G.pm_cap=G.pm?QT_PM_CAP:0; }
                if(G.pm_n<G.pm_cap && !s->queued && s->g4) G.pm[G.pm_n++]=(int)(s-G.slot);
            }
        }
    }
    pthread_mutex_unlock(&G.mx);
}
void qt_chain_count_rows(int layer,const int *eids,int rows,int K){
    qt_chain_count_rows_mode(layer,eids,rows,K,1);
}
void qt_chain_count(int layer,const int *eids,int K){
    qt_chain_count_rows_mode(layer,eids,1,K,0);
}
/* The chain's promotions, after a decode-sized step: up to max of the step's misses, the most
 * worth the most first (pm_score: the heat, which carries the history and this conversation,
 * and this conversation's routes once more), each into the buffers of the coldest of up to 64
 * residents drawn at random on its device (none queued, swap_ok), where the newcomer clears
 * the tier's admission margin (tier_should_promote). The victim computes on the CPU from now
 * on (its flag cleared, the epoch moved, its int8 copy rebuilt by tier_rebuild_evicted before
 * the next forward where QWEN_EXPERT_KERNEL=0 needs one, planar int4 keeping its RAM blocks)
 * and both slots are marked queued until qt_chain_promote_done: the chain
 * copies the newcomer's RAM bytes into the victim's device buffers itself, on its copy stream
 * (the tier's uploader would take the device's lock from another thread while the chain's
 * frame waits for the host: a deadlock inside the driver, seen on an RTX 3070). The bytes go
 * into the chain's staging slot through qt_chain_promote_stage: as the RAM holds them for
 * int8 and pair-ordered int4 rows, or converted from planar blocks into signed pairs.
 * Returns how many pairs out holds. max 0 (the chain's brake held, or its rate is 0) drops the
 * step's misses: the list is a step's, the next step's begins empty. */
/* an expert's worth: its heat (the history's routes, decayed, plus this conversation's: the
 * residents' from qt_chain_count, the misses' from qt_note) and this conversation's routes
 * once more, so that a conversation away from the history overtakes within tens of tokens */
static inline uint64_t pm_score(const QSlot *s){ return (uint64_t)s->heat + s->conv; }
static int cmp_pm(const void *a,const void *b){          /* score desc, conv desc, index asc: a total order */
    int ia=*(const int*)a, ib=*(const int*)b;
    uint64_t sa=pm_score(&G.slot[ia]), sb=pm_score(&G.slot[ib]);
    if(sa!=sb) return sa<sb ? 1 : -1;
    uint32_t ca=G.slot[ia].conv, cb=G.slot[ib].conv;
    if(ca!=cb) return ca<cb ? 1 : -1;
    return ia<ib ? -1 : ia>ib ? 1 : 0;
}
static int G_promo_min=-1;   /* COLI_CUDA_CHAIN_PROMOTE_MIN: routes in this conversation a miss needs before it is promoted (a one-off is not worth a swap) */
int qt_chain_promote(int max,QtPromo *out){
    if(!G.on) return 0;
    if(QT_DIRECT_PROMOTION_OFF || max<=0 || !out){ pthread_mutex_lock(&G.mx); G.pm_n=0; pthread_mutex_unlock(&G.mx); return 0; }
    if(G_chain_own || G_trunk_only || G_stream) return 0;
    if(G_promo_min<0){ const char *e=getenv("COLI_CUDA_CHAIN_PROMOTE_MIN"); G_promo_min = e && *e ? atoi(e) : 2; if(G_promo_min<1) G_promo_min=1; }
    if(G.wfmt==QT_GGUF) { G.pm_n=0; return 0; }
    pthread_mutex_lock(&G.mx);
    int done=0;
    if(G.pm_n>0 && !G.th_stop){
        size_t n=(size_t)G.nl*G.ne, mb=(size_t)G.D*G.Ih/(G.wfmt==4?2:1);
        if(G.wfmt==2) mb=(size_t)G.D*G.Ih/2;
        if(!G.rng) G.rng=0x9e3779b9u;
        qsort(G.pm,(size_t)G.pm_n,sizeof(int),cmp_pm);
        for(int a=0;a<G.pm_n && done<max;a++){
            int ci=G.pm[a]; QSlot *cs=&G.slot[ci];
            if(cs->conv<(uint32_t)G_promo_min) continue;       /* a one-off is not worth a swap */
            if(cs->resident||cs->queued||!cs->g4) continue;   /* taken by an earlier entry (a verify routes a slot twice), or landed */
            /* the victim of a tier swap still in the upload queue: only the newcomer is marked queued, and the victim
             * keeps its tensors and its slot until the uploader takes them. Promoted now, it would take another
             * victim's tensors over its own, and the uploader would then write the swap's newcomer into the slot
             * this expert computes from (the chain's table still pointing there) */
            if(QT_TRACK_SLOTS && (cs->tg||cs->tu||cs->td||cs->aslot)) continue;
            int cl=ci/G.ne, di=home2(cl,ci%G.ne);
            int v=-1, found=0; uint64_t vsc=0;
#ifdef COLI_SYCL
            /* A packed cache can have only one or two eligible slots.
             * Sampling the full table would usually miss them. */
            if(G.packed){
                for(int l=0;l<G.nl;l++){
                    if(!G.layer_live[l] || !swap_ok(cl,l)) continue;
                    for(int e=0;e<G.ne;e++){
                        QSlot *s=qs(l,e);
                        if(!s->resident || s->queued || !s->tg || !s->tu || !s->td || home2(l,e)!=di) continue;
                        if(v<0 || pm_score(s)<vsc){ v=l*G.ne+e; vsc=pm_score(s); }
                    }
                }
            } else
#endif
            for(int t=0;t<1024 && found<64;t++){
                G.rng=G.rng*1664525u+1013904223u;
                int r=(int)((G.rng>>8)%(unsigned)n);
                QSlot *s=&G.slot[r];
                if(!s->resident||s->queued||!s->tg||!s->tu||!s->td||home2(r/G.ne,r%G.ne)!=di||!swap_ok(cl,r/G.ne)) continue;
                found++;
                if(v<0 || pm_score(s)<vsc){ v=r; vsc=pm_score(s); }
            }
            /* the tier's admission margin (tier.h): a quarter and four over the victim, no ping-pong */
            if(v<0 || !tier_should_promote((uint32_t)(pm_score(cs)>0xFFFFFFFFu?0xFFFFFFFFu:pm_score(cs)), (uint32_t)(vsc>0xFFFFFFFFu?0xFFFFFFFFu:vsc))) continue;
            QSlot *vs=&G.slot[v];
            res_set(vs,0); evict_note_locked(v);               /* CPU fallback from now on, from its RAM copy (see above) */
            vs->queued=1; cs->queued=1;                        /* neither moves until qt_chain_promote_done */
            QtPromo *o=&out[done++];
            o->ci=ci; o->vi=v; o->g=cs->g4; o->u=cs->u4; o->d=cs->d4; o->gs=cs->gs; o->us=cs->us; o->ds=cs->ds;
            o->tg=vs->tg; o->tu=vs->tu; o->td=vs->td;
            o->mb=mb; o->sb_gu=G.sc_gu*sizeof(float); o->sb_d=G.sc_d*sizeof(float);
#ifdef COLI_SYCL
            o->upload=(Q36UploadSlot){0};
            if(G.wfmt==4 && G_nat_arena && G_arena_on && G_arena[di] && vs->aslot>0 && vs->aslot<=G_aslots[di]){
                o->upload.arena=G_arena[di];
                o->upload.slot=(const char *)G_arena[di]+(size_t)(vs->aslot-1)*G_aslot;
                o->upload.bytes=G_aslot;
            }
#endif
            G.swaps++; G.promos++;
        }
    }
    G.pm_n=0;
    pthread_mutex_unlock(&G.mx);
    return done;
}
/* Fill a page-locked staging slot with the newcomer's three matrices (3 * p->mb bytes)
 * followed by its three scale arrays (2 * p->sb_gu + p->sb_d bytes), in the layout the
 * victim's device tensors hold: planar int4 blocks become signed pairs, int8 and pair-ordered
 * int4 rows are copied as they are. */
void qt_chain_promote_stage(void *dst,const QtPromo *p){
    if(!dst || !p) return;
    uint8_t *dw=(uint8_t*)dst;
    if(G.wfmt==4 && G_src_planar){
        planar_to_pairs_signed(dw,         p->g, p->mb);
        planar_to_pairs_signed(dw+p->mb,   p->u, p->mb);
        planar_to_pairs_signed(dw+2*p->mb, p->d, p->mb);
    } else {
        memcpy(dw,         p->g, p->mb);
        memcpy(dw+p->mb,   p->u, p->mb);
        memcpy(dw+2*p->mb, p->d, p->mb);
    }
    char *sc=(char*)dst + 3*p->mb;
    memcpy(sc,            p->gs, p->sb_gu);
    memcpy(sc+p->sb_gu,   p->us, p->sb_gu);
    memcpy(sc+2*p->sb_gu, p->ds, p->sb_d);
}
/* the copy of a pair qt_chain_promote gave landed (ok) or failed: the newcomer takes the
 * victim's tensors and is resident; on a failure the victim's buffers hold neither expert
 * and are left to the tier's exit (nobody's from now on). With the arena the tensors are
 * views of the victim's slot, so the slot's number goes with them (aslot): the newcomer
 * owns it from now on, and a later eviction of the newcomer hands that slot on. Before,
 * the victim kept its number while not resident and the newcomer had none: an eviction of
 * the newcomer stranded the slot, and a victim promoted again later carried the stale
 * number into its next eviction, which then wrote a newcomer into a slot another resident
 * still computes from.
 * ok: 1 the copy landed; 0 it failed with nothing in flight (refused before a byte went, or settled after the
 * chain's finish): the victim's slot goes back to the free slots with its budget, so a plain upload refills it;
 * -1 a refused batch whose earlier copies may still land in the slot: the slot stays out of use with its budget
 * still counted (G_slots_lost), since nothing may be uploaded where a late copy could overwrite it. */
void qt_chain_promote_done(int ci,int vi,int ok){
    if(!G.on || ci<0 || vi<0 || (size_t)ci>=(size_t)G.nl*G.ne || (size_t)vi>=(size_t)G.nl*G.ne) return;
    pthread_mutex_lock(&G.mx);
    QSlot *cs=&G.slot[ci], *vs=&G.slot[vi];
    if(ok>0){
        cs->tg=vs->tg; cs->tu=vs->tu; cs->td=vs->td; vs->tg=vs->tu=vs->td=NULL;
        if(QT_TRACK_SLOTS){ cs->aslot=vs->aslot; vs->aslot=0; }
        res_set(cs,1); G.uploads++; G.inplace++; G.promo_done++;
    } else {
        vs->tg=vs->tu=vs->td=NULL;
        if(QT_TRACK_SLOTS && G_arena_on && vs->aslot>0){
            const int a=vs->aslot-1, vl=vi/G.ne, ve=vi%G.ne, hi=home2(vl,ve);
            if(ok==0){
                if(G_exact) qt_slot_give(vl,(size_t)a*256u);
                else if(G_afree[hi] && G_anfree[hi]<G_aslots[hi]) G_afree[hi][G_anfree[hi]++]=a;
                const size_t eb=qt_ebytes(vl);
                G.used[hi] = G.used[hi]>=eb ? G.used[hi]-eb : 0;
            } else G_slots_lost++;
        }
        if(QT_TRACK_SLOTS) vs->aslot=0;
    }
    cs->queued=0; vs->queued=0;
    pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);
}
/* the residency changes since the last call (slot indices layer*ne+eid, at most max of them);
 * *overflow 1: more than fit, or one the list does not describe -- read every entry again.
 * The first call turns the recording on: before it the chain reads every entry anyway. */
int qt_chain_changes(int *idx,int max,int *overflow){
    if(!G.on){ *overflow=0; return 0; }
    pthread_mutex_lock(&G.mx);
    int n=G.chg_n<max?G.chg_n:max;
    if(n>0) memcpy(idx,G.chg,(size_t)n*sizeof(int));
    *overflow = !G.chg_on || G.chg_over || G.chg_n>max;
    G.chg_on=1; G.chg_n=0; G.chg_over=0;
    pthread_mutex_unlock(&G.mx);
    return n;
}
uint64_t qt_chain_promoted(void){ return G.on ? G.promo_done : 0; }
/* Device memory back from the tier for the chain's KV mirrors (#2734): residents leave the card,
 * their buffers freed, and the budget comes down by as much, so neither the swaps nor the
 * promotions fill it again. Under CUDA_EXPERT_GB=auto the tier fills the card, and a long
 * prompt's mirrors then took what the chain's scratch and the driver needed: on an 8 GB card
 * a 44K-token prompt ran out of memory mid-step and every later step went to the CPU. The
 * experts given back compute on the CPU from their RAM copy (qt_evicted_take: an int4
 * container's int8 again), and join the host pool before the next large prompt chunk
 * (qt_chain_host_follow), or are in it already (qt_chain_host_all).
 *
 * The driver packs allocations under 2 MiB into 2 MiB pages and releases a page only when
 * nothing in it is left: an expert's matrices are 512 KiB each on Qwen3.6, so the coldest
 * residents, spread over the card, freed 142 MB of them and not a byte of free memory. With
 * addr (a tensor's device address, from the chain) the residents are taken by page, as the
 * Vulkan tier gives back whole blocks: pages its matrices fill (four of 512 KiB) before any
 * other, each pick the page whose release costs the fewest residents still on the card (one
 * each plus its routes and heat), every resident with a matrix in it out, until the picked
 * pages hold `bytes`. Picking the coldest pages took the pages with one resident in, whose
 * other allocations kept them: 261 MB of experts gave the chain 6 MB. Without addr, the
 * coldest residents.
 * Between the chain's forwards (no group, no forward, no upload in flight); the chain reads the
 * moves at its next step (qt_chain_epoch). A GGUF's arena keeps its one allocation: nothing
 * back. Returns the bytes the experts given back held. */
#define QT_GB_PAGE_SHIFT 21
typedef struct { uintptr_t page; int ci; size_t bytes; } QtGbRef;   /* a matrix's bytes in a page */
static int cmp_gb_ref(const void *a, const void *b){
    const QtGbRef *x = a, *y = b;
    return x->page < y->page ? -1 : x->page > y->page ? 1 : x->ci - y->ci;
}
typedef struct { size_t at, n, cover; } QtGbPage;   /* a page's refs (ref[at], n of them) and the bytes they cover */

size_t qt_chain_give_back(size_t bytes, int (*addr)(const struct ColiCudaTensor *t, uintptr_t *at)){
    if(!G.on || G_trunk_only || G_arena_on || G.ndev != 1 || !bytes) return 0;
    size_t n = (size_t)G.nl*G.ne;
    int *cand = malloc(n*sizeof(int));
    ColiCudaTensor **ft = malloc(3*n*sizeof *ft);
    uint8_t *out_of = calloc(n, 1);
    QtGbRef *ref = addr ? malloc(6*n*sizeof *ref) : NULL;   /* a matrix in two pages at most (none passes 2 MiB) */
    QtGbPage *pg = addr ? malloc(6*n*sizeof *pg) : NULL;
    if(!cand || !ft || !out_of || (addr && (!ref || !pg))){ free(cand); free(ft); free(out_of); free(ref); free(pg); return 0; }
    pthread_mutex_lock(&G.mx);
    while((G.issue_open || G.chain_hold || G.uploading) && !G.th_stop) wait_take_locked();
    int nc = 0, nf = 0, out = 0, pages = 0;
    size_t freed = 0;
    if(!G.th_stop){
        for(size_t i = 0; i < n; i++){
            const QSlot *x = &G.slot[i];
            if(x->resident && !x->queued && x->tg && x->tu && x->td) cand[nc++] = (int)i;
        }
        size_t nr = 0;
        const size_t page = (size_t)1 << QT_GB_PAGE_SHIFT;
        for(int k = 0; addr && k < nc; k++){
            const QSlot *x = &G.slot[cand[k]];
            const int l = cand[k] / G.ne;
            ColiCudaTensor *t3[3] = {x->tg, x->tu, x->td};
            const size_t mb3[3] = {qt_mb_gu(l), qt_mb_gu(l), qt_mb_d(l)};
            for(int j = 0; j < 3; j++){
                uintptr_t at;
                if(!addr(t3[j], &at) || mb3[j] > page) continue;
                const uintptr_t p0 = at >> QT_GB_PAGE_SHIFT, p1 = (at + mb3[j] - 1) >> QT_GB_PAGE_SHIFT;
                const size_t in0 = p0 == p1 ? mb3[j] : (size_t)(((p0 + 1) << QT_GB_PAGE_SHIFT) - at);
                ref[nr++] = (QtGbRef){p0, cand[k], in0};
                if(p1 != p0) ref[nr++] = (QtGbRef){p1, cand[k], mb3[j] - in0};
            }
        }
        if(nr){   /* by page: the coldest pages' residents */
            qsort(ref, nr, sizeof *ref, cmp_gb_ref);
            size_t np = 0;
            for(size_t a = 0; a < nr; ){
                size_t b = a, cov = 0;
                for(; b < nr && ref[b].page == ref[a].page; b++) cov += ref[b].bytes;
                pg[np++] = (QtGbPage){a, b - a, cov};
                a = b;
            }
            /* greedy: the page whose release costs the fewest residents still on the card (their
             * routes and heat), a page the tier's matrices fill before any other; the residents a
             * pick takes out leave their other matrices' pages cheaper, so an expert's three go
             * together where they lie side by side */
            uint8_t *took = calloc(np, 1);
            while(took && (size_t)pages * page < bytes){
                size_t best = np; double bc = 0; int bf = 0; size_t bcov = 0;
                for(size_t q = 0; q < np; q++){
                    if(took[q]) continue;
                    double c = 0;
                    for(size_t r = pg[q].at; r < pg[q].at + pg[q].n; r++)
                        if(!out_of[ref[r].ci] && (r == pg[q].at || ref[r].ci != ref[r-1].ci)) c += 1.0 + (double)pm_score(&G.slot[ref[r].ci]);
                    const int f = pg[q].cover >= page;
                    if(best == np || f > bf || (f == bf && (f ? c < bc : (pg[q].cover > bcov || (pg[q].cover == bcov && c < bc))))){
                        best = q; bc = c; bf = f; bcov = pg[q].cover;
                    }
                }
                if(best == np) break;
                took[best] = 1; pages++;
                for(size_t r = pg[best].at; r < pg[best].at + pg[best].n; r++) out_of[ref[r].ci] = 1;
            }
            free(took);
        } else {   /* the coldest residents */
            qsort(cand, (size_t)nc, sizeof(int), cmp_pm);   /* the hottest first: taken from the end */
            size_t want = 0;
            for(int k = nc - 1; k >= 0 && want < bytes; k--){ out_of[cand[k]] = 1; want += qt_ebytes(cand[k] / G.ne); }
        }
        for(int k = 0; k < nc; k++){
            if(!out_of[cand[k]]) continue;
            QSlot *x = &G.slot[cand[k]];
            ft[nf++] = x->tg; ft[nf++] = x->tu; ft[nf++] = x->td; x->tg = x->tu = x->td = NULL;
            res_set(x, 0); evict_note_locked(cand[k]);
            size_t eb = qt_ebytes(cand[k] / G.ne);
            G.used[0] = G.used[0] > eb ? G.used[0] - eb : 0;
            freed += eb; out++;
        }
        G.budget[0] = G.budget[0] > freed ? G.budget[0] - freed : 0;
        if(G.budget[0] < G.used[0]) G.budget[0] = G.used[0];
    }
    pthread_mutex_unlock(&G.mx);
    for(int k = 0; k < nf; k++) coli_cuda_tensor_free(ft[k]);
    free(cand); free(ft); free(out_of); free(ref); free(pg);
    if(out){
        char by[64] = "";
        if(pages) snprintf(by, sizeof by, ", the residents of %d pages of 2 MiB", pages);
        fprintf(stderr, "[qtier] dev %d: %.2f GiB of experts back for the chain's KV mirrors (%d experts to the CPU%s; "
                        "the tier's budget now %.2f GB)\n", G.dev[0], freed/1073741824.0, out, by, G.budget[0]/1073741824.0);
    }
    return freed;
}
/* The arena of a GGUF's experts on the tier's one device, for a chain that takes it over
 * (qt_chain_own): its base, a slot's bytes, the up and down rows' offsets in a slot (gate at
 * 0), its slots; 0 without an arena. qt_chain_slot: the slot expert eid of layer holds, -1
 * none. qt_chain_own: from now on the chain moves experts in and out of the slots itself;
 * the tier places, swaps and computes none (qt_note*, qt_issue and qt_chain_resident answer
 * nothing), its uploads in flight done first. */
int qt_chain_arena(void **base,size_t *slot,size_t *off_u,size_t *off_d,int *nslots){
    if(!G.on || G.ndev!=1 || G.wfmt!=QT_GGUF || !G_arena_on || !G_arena[0] || G_exact) return 0;   /* slots of one size only */
    *base=G_arena[0]; *slot=G_aslot; *off_u=G_aoff_u; *off_d=G_aoff_d; *nslots=G_aslots[0];
    return 1;
}
int qt_chain_arena_exact(QtChainArena *a){
    if(!G.on || G.ndev!=1 || G.wfmt!=QT_GGUF || !G_arena_on || !G_arena[0] || !G_exact || !a) return 0;
    a->base=G_arena[0]; a->bytes=(size_t)G_aslots[0]*256u; a->bump=G_abump; a->nl=G.nl; a->ncls=G_ncls;
    a->lsl=G_lsl; a->lou=G_lou; a->lod=G_lod; a->lcls=G_lcls;
    a->cfree=(const size_t *const *)G_cfree; a->cnfree=G_cnfree;
    return 1;
}
int qt_chain_slot(int layer,int eid){
    if(!G.on || !G_arena_on || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return -1;
    pthread_mutex_lock(&G.mx);
    QSlot *s=qs(layer,eid);
    int r=s->resident && s->aslot>0 ? s->aslot-1 : -1;
    pthread_mutex_unlock(&G.mx);
    return r;
}
void qt_chain_own(void){
    if(!G.on) return;
    qt_fill_wait();
    pthread_mutex_lock(&G.mx);
    G_chain_own=1;
    pthread_mutex_unlock(&G.mx);
}
int qt_chain_format(int *fmt,int *gs){
    if(!G.on) return 0;
    if(fmt) *fmt=G.wfmt==QT_GGUF?QT_GGUF:G.wfmt==8?8:G.wfmt==1?1:G.egs?4:2;
    if(gs) *gs=G.egs;
    return 1;
}
int qt_chain_layer_format(int layer,int *fmt,int *fmt_d){
    if(!G.on || layer<0 || layer>=G.nl) return 0;
    int f; qt_chain_format(&f,NULL);
    *fmt = G.wfmt==QT_GGUF ? 100+G_gtg[layer] : f;
    *fmt_d = G.wfmt==QT_GGUF ? 100+G_gtd[layer] : f;
    return 1;
}

int qt_is_resident(int layer,int eid){
    if(!G.on) return 0;
    pthread_mutex_lock(&G.mx);
    int r = qs(layer,eid)->resident;
    pthread_mutex_unlock(&G.mx);
    return r;
}
/* the device index (0..ndev-1) an expert is resident on now, else -1; a hint (qt_prefill_group checks again) */
int qt_resident_home(int layer,int eid){
    if(!G.on || G_chain_own || G_trunk_only || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return -1;
    pthread_mutex_lock(&G.mx);
    const QSlot *s=qs(layer,eid);
    int d = s->resident && s->tg ? home2(layer,eid) : -1;
    pthread_mutex_unlock(&G.mx);
    return d;
}
/* A prompt chunk's resident experts computed on the card (Qwen3.8's Q38_PREFILL_GPU): n experts of `layer` (up to 64,
 * the backend's group), rows[i] rows each, their inputs in x expert by expert, the outputs into y the same way.
 * Synchronous, from any thread. Every expert must be resident on one device now, else 0 and nothing is computed (the
 * caller runs them on the CPU). No heat, hit or tick: a prompt pass does not move the tier. Holds issue_open as a
 * decode group does, so no swap frees a tensor meanwhile; refused while a decode group is open. */
static int G_chain_card=-1;   /* qt_chain_card's */
void qt_chain_card(int device){ G_chain_card=device; }
static int qt_group_any(int layer,const int *eids,const int *rows,int n,const float *x,float *y,int off_chain);
int qt_prefill_group(int layer,const int *eids,const int *rows,int n,const float *x,float *y){
    return qt_group_any(layer,eids,rows,n,x,y,0);
}
int qt_peer_group(int layer,const int *eids,const int *rows,int n,const float *x,float *y){
    return qt_group_any(layer,eids,rows,n,x,y,1);
}
static int qt_group_any(int layer,const int *eids,const int *rows,int n,const float *x,float *y,int off_chain){
    if(!G.on || G_chain_own || G_trunk_only || n<1 || n>64 || layer<0 || layer>=G.nl || !eids || !rows || !x || !y) return 0;
    if(off_chain && G_chain_card<0) return 0;
    ColiCudaTensor *tg[64],*tu[64],*td[64]; int dev=-1;
    pthread_mutex_lock(&G.mx);
    /* nor during a chain frame, unless the group's card is not the chain's (qt_peer_group) */
    if(G.th_stop || G.issue_open || (G.chain_hold && !off_chain)){ pthread_mutex_unlock(&G.mx); return 0; }
    for(int i=0;i<n;i++){
        if(eids[i]<0 || eids[i]>=G.ne || rows[i]<1){ pthread_mutex_unlock(&G.mx); return 0; }
        const QSlot *s=qs(layer,eids[i]); const int di=home2(layer,eids[i]);
        if(!s->resident || !s->tg || !s->tu || !s->td || (dev>=0 && di!=dev) || (off_chain && G.dev[di]==G_chain_card)){
            pthread_mutex_unlock(&G.mx); return 0;
        }
        dev=di; tg[i]=s->tg; tu[i]=s->tu; td[i]=s->td;
    }
    G.issue_open=1;
    pthread_mutex_unlock(&G.mx);
    const int ok=coli_cuda_expert_group(tg,tu,td,rows,n,y,x);
    pthread_mutex_lock(&G.mx);
    G.issue_open=0;
    pthread_cond_broadcast(&G.cv_take);   /* a swap parked on issue_open */
    pthread_mutex_unlock(&G.mx);
    return ok;
}

#ifdef COLI_SYCL
/* The chain owner calls this after its routing readback has finished. The
 * shared expert may still run, but no pending kernel can be waiting on the
 * host. In particular this is never called from a chain host callback. */
int qt_sycl_batch(int layer,const int *eids,const int *rows,int n,const float *x,float *y,int allow_stage){
    if(!G.on || G_chain_own || G_trunk_only || G.wfmt!=4 || G.egs!=64 ||
       n<1 || n>64 || layer<0 || layer>=G.nl || !eids || !rows || !x || !y) return 0;
    ColiCudaTensor *tg[64],*tu[64],*td[64],*views[3]={NULL};
    int di=-1,total=0,result=0;
    QSlot staged={0};
    pthread_mutex_lock(&G.mx);
    if(G.th_stop || G.issue_open || G.uploading) goto decline;
    for(int i=0;i<n;i++){
        if(eids[i]<0 || eids[i]>=G.ne || rows[i]<1 || rows[i]>QT_SYCL_BATCH_ROWS-total) goto decline;
        total+=rows[i];
        const QSlot *s=qs(layer,eids[i]);
        int home=home2(layer,eids[i]);
        if(di>=0 && home!=di) goto decline;
        di=home;
        if(!s->resident){
            if(!allow_stage || n!=1 || !G.batch_slot[di] || s->queued || s->planned ||
               !s->g4 || !s->u4 || !s->d4 || !s->gs || !s->us || !s->ds) goto decline;
            staged=*s;
        } else {
            if(!s->tg || !s->tu || !s->td) goto decline;
            tg[i]=s->tg; tu[i]=s->tu; td[i]=s->td;
        }
    }
    G.issue_open=1;   /* protects resident views and serializes transient slot reuse */
    G.waiters++;      /* shutdown must also wait for this synchronous group */
    pthread_mutex_unlock(&G.mx);
    const int dev=G.dev[di];
    if(total>G.batch_rows[di]){
        /* The group backend grows x, y, gate and up, plus up to 64 descriptors.
         * Check on growth only. Preserve the tier's configured free margin. */
        size_t freeb=0,all=0;
        size_t need=2*sizeof(float)*((size_t)G.D+G.Ih)*total+64*128;
        if(!coli_cuda_mem_info(dev,&freeb,&all)){ result=-1; goto done; }
        if(need>freeb || freeb-need<qt_headroom(all)) goto done;
    }
    if(staged.g4){
        if(!G.batch_scratch) G.batch_scratch=malloc(G_aslot);
        if(!G.batch_scratch) goto done;
        stage_signed(G.batch_scratch,&staged);
        uint8_t *base=(uint8_t*)G_arena[di]+(size_t)(G.batch_slot[di]-1)*G_aslot;
        if(!coli_cuda_pipe_upload(dev,base,G.batch_scratch,G_aslot) ||
           !packed_views(dev,base,views)){ result=-1; goto done; }
        tg[0]=views[0]; tu[0]=views[1]; td[0]=views[2];
    }
    result=coli_cuda_expert_group(tg,tu,td,rows,n,y,x) ? 1 : -1;
done:
    for(int j=0;j<3;j++) if(views[j]) coli_cuda_tensor_free(views[j]);
    pthread_mutex_lock(&G.mx);
    if(result==1 && total>G.batch_rows[di]) G.batch_rows[di]=total;
    G.issue_open=0;
    G.waiters--;
    pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);
    return result;
decline:
    pthread_mutex_unlock(&G.mx);
    return 0;
}
#endif

/* internal, G.mx held: enqueue one upload. victim=-1: plain upload (budget is
 * reserved here); victim>=0: LFRU swap (budget neutral). */
static int enqueue_locked(int layer,int eid,int v_layer,int v_eid,int reserved){
    QSlot *s=qs(layer,eid);
    /* Nothing is accepted once shutdown has been requested: a waiter woken by
     * the shutdown broadcast (qt_note_block / qt_note_planned on a full queue)
     * would otherwise enqueue into a queue the uploader may already have left,
     * and that entry stays queued=1 with its staging buffers forever. */
    if(G.th_stop) return 0;
    if(s->resident||s->queued||!s->g4) return 0;
    if(G.qn>=QT_QCAP){ G.q_full_skips++; return 0; }
    int hd=home2(layer,eid);
    if(!reserved && v_eid<0 && G.used[hd]+qt_ebytes(layer)>G.budget[hd]) return 0;
    /* staging: three matrices (int8/fp8 a byte an element, a GGUF's the file's rows), their scales */
    uint8_t *w; float *sc;
    if(qt_f8_slotted()){
        /* ONE block of a slot's layout (gate | up | down, the scales from G_aoff_s), which the uploader
         * hands to the device in one copy: from the page-locked pool at 2, a swap's too; else malloc's */
        const size_t nsb=(2*G.sc_gu+G.sc_d)*sizeof(float);
        w=qt_stg_take();
        if(!w) w=malloc(G_aslot);
        if(!w) return 0;
        sc=(float *)(w+G_aoff_s);
        memset(w+G_aoff_s+nsb,0,G_aslot-G_aoff_s-nsb);   /* the slot's padding goes to the device too */
    } else {
        w=malloc(2*qt_mb_gu(layer)+qt_mb_d(layer)); sc=malloc((2*G.sc_gu+G.sc_d+1)*sizeof(float));
        if(!w||!sc){ free(w); free(sc); return 0; }
    }
    if(!reserved && v_eid<0) G.used[hd]+=qt_ebytes(layer);
    s->queued=1;
    stage(w,sc,layer,s->g4,s->u4,s->d4,s->gs,s->us,s->ds);
    G.q[G.qt_].layer=layer; G.q[G.qt_].eid=eid; G.q[G.qt_].w=w; G.q[G.qt_].s=sc;
    G.q[G.qt_].v_layer=v_layer; G.q[G.qt_].v_eid=v_eid;
#ifdef COLI_SYCL
    G.q[G.qt_].replace=0;
#endif
    G.qt_=(G.qt_+1)%QT_QCAP; G.qn++; G.inflight++;
    pthread_cond_signal(&G.cv);
    return 1;
}
/* enqueue_locked for the warm start's plain uploads with the pool up (COLI_CUDA_EXPERT_ARENA=2): the expert is
 * admitted and marked under G.mx as there, repacked into a page-locked buffer with G.mx RELEASED, and put in
 * the queue under it again. G.mx is held on entry and on return. The expert counts as in flight from its
 * admission, so qt_fill_wait covers the repacking; a shutdown that arrives during it finds nothing enqueued
 * and the admission undone. 0 as enqueue_locked: not enqueued (the caller returns a reservation it made). */
static int enqueue_staged(int layer,int eid,int reserved){
    QSlot *s=qs(layer,eid);
    if(G.th_stop) return 0;
    if(s->resident||s->queued||!s->g4) return 0;
    int hd=home2(layer,eid);
    if(!reserved && G.used[hd]+qt_ebytes(layer)>G.budget[hd]) return 0;
    uint8_t *w=qt_stg_take();
    if(!w) return enqueue_locked(layer,eid,-1,-1,reserved);   /* every buffer is out: the old way for this one */
    float *sc=(float *)(w+G_aoff_s);
    if(!reserved) G.used[hd]+=qt_ebytes(layer);
    s->queued=1; G.inflight++;
    const uint8_t *g4=s->g4,*u4=s->u4,*d4=s->d4; const float *gs=s->gs,*us=s->us,*ds=s->ds;
    /* counted with the waiters while the lock is released: qt_shutdown waits for them before it frees G.slot, the
     * lock and the pool (an exit() from another loader thread runs it while this one repacks) */
    G.waiters++;
    pthread_mutex_unlock(&G.mx);
#ifdef COLI_SYCL
    if(G.adaptive){
        QSlot src={.g4=g4,.u4=u4,.d4=d4,.gs=gs,.us=us,.ds=ds};
        stage_signed(w,&src);
    } else
#endif
        stage(w,sc,layer,g4,u4,d4,gs,us,ds);
    pthread_mutex_lock(&G.mx);
    if(--G.waiters==0 && G.th_stop) pthread_cond_broadcast(&G.cv_take);
    while(G.qn>=QT_QCAP && !G.th_stop) wait_take_locked();
    if(G.th_stop){
        s->queued=0; G.inflight--;
        if(!reserved) G.used[hd]-=qt_ebytes(layer);
        qt_stg_release(w,sc);
        pthread_cond_broadcast(&G.cv_take);
        return 0;
    }
    G.q[G.qt_].layer=layer; G.q[G.qt_].eid=eid; G.q[G.qt_].w=w; G.q[G.qt_].s=sc;
    G.q[G.qt_].v_layer=-1; G.q[G.qt_].v_eid=-1;
#ifdef COLI_SYCL
    G.q[G.qt_].replace=0;
#endif
    G.qt_=(G.qt_+1)%QT_QCAP; G.qn++;
    pthread_cond_signal(&G.cv);
    return 1;
}

/* streaming mode: the bytes in hand are valid only during this call, so set
 * the pointers for the enqueue (which stages a copy under the lock) and drop
 * them again before returning. Nothing downstream may read them later. */
static void stream_point(QSlot *s,const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
                         const float *gs,const float *us,const float *ds){
    s->g4=g4; s->u4=u4; s->d4=d4; s->gs=gs; s->us=us; s->ds=ds;
}
static void stream_forget(QSlot *s){ s->g4=s->u4=s->d4=NULL; s->gs=s->us=s->ds=NULL; }

/* The LFRU decision at the moment the bytes pass by: if this expert is not
 * resident and its device has no room, evict the coldest resident there when
 * the admission rule says the newcomer is worth it. Budget-neutral swap. */
static void stream_promote_locked(int layer,int eid){
    QSlot *s=qs(layer,eid);
    if(s->resident||s->queued) return;
    int hd=home2(layer,eid);
    if(G.used[hd]+qt_ebytes(layer)<=G.budget[hd]){ enqueue_locked(layer,eid,-1,-1,0); return; }
    size_t n=(size_t)G.nl*G.ne; int cold=-1; uint32_t ch=0;
    for(size_t i=0;i<n;i++){
        QSlot *c=&G.slot[i];
        if(home2((int)(i/G.ne),(int)(i%G.ne))!=hd || !c->resident || c->queued || !swap_ok(layer,(int)(i/G.ne))) continue;
        if(cold<0||c->heat<ch){ cold=(int)i; ch=c->heat; }
    }
    if(cold<0 || !tier_should_promote(s->heat,ch)) return;
    QSlot *v=&G.slot[cold];
    res_set(v,0);
    if(enqueue_locked(layer,eid,cold/G.ne,cold%G.ne,0)) G.swaps++;
    else res_set(v,1);
}

void qt_note(int layer,int eid,
             const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
             const float *gs,const float *us,const float *ds){
    if(!G.on || !g4 || G_trunk_only || G_chain_own) return;
    QSlot *s=qs(layer,eid);
    pthread_mutex_lock(&G.mx);
    if(G_stream){
        if(s->heat<0xFFFFFFFFu) s->heat++;
        stream_point(s,g4,u4,d4,gs,us,ds);
        stream_promote_locked(layer,eid);
        stream_forget(s);
        pthread_mutex_unlock(&G.mx);
        return;
    }
    if(!s->g4){ s->g4=g4; s->u4=u4; s->d4=d4; s->gs=gs; s->us=us; s->ds=ds; }
    if(s->heat<0xFFFFFFFFu) s->heat++;
    enqueue_locked(layer,eid,-1,-1,0);
    pthread_mutex_unlock(&G.mx);
}

/* The warm start's order from an engine's expert history (route_trace.h's counts, counts[l][e]
 * for nl layers of ne experts): qt_plan_fill hands out the most used first, as HEAT_FILE's. */
void qt_heat_order(uint32_t *const *counts, int nl, int ne){
    if(!G.on || !counts || nl!=G.nl || ne!=G.ne) return;
    pthread_mutex_lock(&G.mx);
    if(!G.heat0) G.heat0=malloc((size_t)nl*ne*4);
    if(G.heat0){
        for(int l=0;l<nl;l++) for(int e=0;e<ne;e++) G.heat0[(size_t)l*ne+e]=counts[l]?counts[l][e]:0;
        free(G.fill_order); G.fill_order=NULL;   /* sorted again at the next plan */
    }
    pthread_mutex_unlock(&G.mx);
}
/* Copy mode: whether a qt_note of this expert now would copy it (not resident nor queued,
 * and room on its device or a resident colder than it, as of the last tick), so an engine
 * converts the bytes only then; qt_note_heat counts a pass of one it does not hand over. */
int qt_note_wanted(int layer,int eid){
    if(!G.on || G_trunk_only || G_chain_own || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return 0;
    if(!G_stream) return 1;
    QSlot *s=qs(layer,eid);
    if(s->resident || s->queued) return 0;
    int hd=home2(layer,eid);
    if(G.used[hd]+qt_ebytes(layer)<=G.budget[hd]) return 1;
    return G_cold_heat[hd]!=0xFFFFFFFFu && tier_should_promote(s->heat+1,G_cold_heat[hd]);
}
void qt_cold_refresh(void){
    if(!G.on || !G_stream || G_chain_own) return;
    pthread_mutex_lock(&G.mx);
    size_t n=(size_t)G.nl*G.ne;
    for(int di=0;di<G.ndev;di++) G_cold_heat[di]=0xFFFFFFFFu;
    for(size_t i=0;i<n;i++){
        QSlot *s=&G.slot[i]; int di=home2((int)(i/G.ne),(int)(i%G.ne));
        if(s->resident && !s->queued && s->heat<G_cold_heat[di]) G_cold_heat[di]=s->heat;
    }
    pthread_mutex_unlock(&G.mx);
}
void qt_note_heat(int layer,int eid){
    if(!G.on || layer<0 || layer>=G.nl || eid<0 || eid>=G.ne) return;
    QSlot *s=qs(layer,eid);
    if(s->heat<0xFFFFFFFFu) __atomic_add_fetch(&s->heat,1u,__ATOMIC_RELAXED);
}
/* qt_note_heat for a prompt pass (Qwen3.8's Q38_PREFILL_TIER_NOTE): nothing where the tier holds no experts or the
 * CUDA chain owns them (the chain keeps its own heat), as qt_note_wanted */
void qt_note_heat_pass(int layer,int eid){
    if(!G.on || G_trunk_only || G_chain_own) return;
    qt_note_heat(layer,eid);
}

/* blocking variant for the warmstart (waits for queue space). */
void qt_note_block(int layer,int eid,
             const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
             const float *gs,const float *us,const float *ds){
    if(!G.on || !g4 || G_trunk_only || G_chain_own) return;
    QSlot *s=qs(layer,eid);
    pthread_mutex_lock(&G.mx);
    if(G_stream) stream_point(s,g4,u4,d4,gs,us,ds);
    else if(!s->g4){ s->g4=g4; s->u4=u4; s->d4=d4; s->gs=gs; s->us=us; s->ds=ds; }
    while(G.qn>=QT_QCAP && !G.th_stop) wait_take_locked();
    if(G_stg && !G_stream) enqueue_staged(layer,eid,0);
    else enqueue_locked(layer,eid,-1,-1,0);
    if(G_stream) stream_forget(s);
    pthread_mutex_unlock(&G.mx);
}

/* warmstart order -- heat descending (HEAT_FILE, or an engine's qt_heat_order), else expert
 * by expert across the layers: expert 0 of every layer, then expert 1, ... Index order
 * filled whole layers (a T4: layers 0-24 and part of 25 on the card, 26-39 none), and a
 * prompt chunk then copied each of those layers' 256 experts over the bus while it waited,
 * after 25 layers with the bus idle; spread, every layer copies its share beside the work of
 * the layer before. Under G.mx; 0: no memory. */
static const uint32_t *g_sort_heat;
static int cmp_heat_desc(const void *a,const void *b){
    uint32_t ha=g_sort_heat[*(const int*)a], hb=g_sort_heat[*(const int*)b];
    return ha<hb ? 1 : ha>hb ? -1 : 0;
}
#ifdef COLI_SYCL
/* Spend the available slots on complete layers first. A full layer stays
 * inside the chain even on a large prompt. Rank layers by total past demand,
 * then the final partial layer by individual heat. Equal counts use IDs. */
typedef struct { uint64_t heat; int layer; } QtLayer;
static int layer_order(const void *a,const void *b){
    const QtLayer *x=a,*y=b;
    if(x->heat!=y->heat) return x->heat>y->heat?-1:1;
    return x->layer-y->layer;
}
static int expert_order(const void *a,const void *b){
    int h=cmp_heat_desc(a,b);
    return h?h:*(const int*)a-*(const int*)b;
}
#endif
static int fill_order_make(void){
    size_t n=(size_t)G.nl*G.ne;
    G.fill_order=malloc(n*sizeof(int));
    if(!G.fill_order) return 0;
#ifdef COLI_SYCL
    if(G.packed){
        QtLayer *rank=calloc((size_t)G.nl,sizeof *rank);
        if(rank){
            for(int l=0;l<G.nl;l++){
                rank[l].layer=l;
                if(G.heat0) for(int e=0;e<G.ne;e++) rank[l].heat+=G.heat0[l*G.ne+e];
            }
            qsort(rank,G.nl,sizeof *rank,layer_order);
            g_sort_heat=G.heat0;
            for(int l=0;l<G.nl;l++){
                int *ids=G.fill_order+l*G.ne;
                for(int e=0;e<G.ne;e++) ids[e]=rank[l].layer*G.ne+e;
                if(G.heat0) qsort(ids,G.ne,sizeof *ids,expert_order);
            }
            free(rank); G.fill_cur=0;
            return 1;
        }
    }
#endif
    /* no heat: the i-th pick is layer i%nl, expert i/nl; with heat: index order, sorted below */
    for(size_t i=0;i<n;i++) G.fill_order[i]=G.heat0 ? (int)i : (int)((i%G.nl)*G.ne+i/G.nl);
    if(G.heat0){ g_sort_heat=G.heat0; qsort(G.fill_order,n,sizeof(int),cmp_heat_desc); }
    G.fill_cur=0;
    return 1;
}
/* Returns 0 once all budgets are full or the list is exhausted. */
int qt_fill_next(int *layer,int *eid){
    if(!G.on) return 0;
    size_t n=(size_t)G.nl*G.ne;
    pthread_mutex_lock(&G.mx);
    if(!G.fill_order && !fill_order_make()){ pthread_mutex_unlock(&G.mx); return 0; }
    while((size_t)G.fill_cur<n){
        int gi=G.fill_order[G.fill_cur];
        int l=gi/G.ne, e=gi%G.ne, hd=home2(l,e);
        QSlot *s=qs(l,e);
        int full=1; for(int i=0;i<G.ndev;i++) if(G.used[i]+qt_ebytes_min()<=G.budget[i]) full=0;
        if(full){ pthread_mutex_unlock(&G.mx); return 0; }
        G.fill_cur++;
        if(s->resident||s->queued) continue;
        if(G.used[hd]+qt_ebytes(l)>G.budget[hd]) continue;   /* dieses Device voll */
        *layer=l; *eid=e;
        pthread_mutex_unlock(&G.mx);
        return 1;
    }
    pthread_mutex_unlock(&G.mx);
    return 0;
}

/* Plan the whole warmstart set in one pass -- same heat order and budget
 * reservation as qt_fill_next, but without loading. The experts are then
 * loaded by any number of threads and handed over via qt_note_planned. */
/* Layer `layer` routes nothing (a Flint dense layer): no expert of it is ever planned. */
void qt_layer_off(int layer){
    if(!G.on || layer<0 || layer>=G.nl) return;
    pthread_mutex_lock(&G.mx);
    if(!G.off) G.off=calloc((size_t)G.nl,1);
    if(G.off) G.off[layer]=1;
    free(G.fill_order); G.fill_order=NULL;   /* planned again without it */
    pthread_mutex_unlock(&G.mx);
}
int qt_plan_fill(int *layers,int *eids,int max){
    if(!G.on) return 0;
    size_t n=(size_t)G.nl*G.ne;
    int cnt=0;
    pthread_mutex_lock(&G.mx);
    if(!G.fill_order && !fill_order_make()){ pthread_mutex_unlock(&G.mx); return 0; }
    while((size_t)G.fill_cur<n && cnt<max){
        int full=1; for(int i=0;i<G.ndev;i++) if(G.used[i]+qt_ebytes_min()<=G.budget[i]) full=0;
        if(full) break;
        int gi=G.fill_order[G.fill_cur++];
        int l=gi/G.ne, e=gi%G.ne, hd=home2(l,e);
        if(G.off && G.off[l]) continue;   /* a layer with no experts (Flint's dense ones) */
        QSlot *s=qs(l,e);
        if(s->resident||s->queued||s->planned) continue;
        if(G.used[hd]+qt_ebytes(l)>G.budget[hd]) continue;
        G.used[hd]+=qt_ebytes(l);         /* reserve */
        s->planned=1;
        layers[cnt]=l; eids[cnt]=e; cnt++;
    }
    pthread_mutex_unlock(&G.mx);
    return cnt;
}

/* Thread-safe (callable from multiple loader threads): stage + enqueue one
 * expert reserved by qt_plan_fill; blocks only while the queue is full. */
/* g/u/d: i pesi COME STANNO IN RAM -- int4 impacchettati su un container gs64,
 * int8 su un container int8. Il formato lo decide qt_init dal container, e da
 * li' in poi staging e upload lo seguono. */
void qt_note_planned(int layer,int eid,
             const uint8_t *g4,const uint8_t *u4,const uint8_t *d4,
             const float *gs,const float *us,const float *ds){
    if(!G.on || G_chain_own) return;
    QSlot *s=qs(layer,eid);
    pthread_mutex_lock(&G.mx);
    if(!g4){
        /* The loader had nothing to hand over. qt_plan_fill reserved budget
         * and set planned=1 for this expert; returning here without undoing
         * both keeps the bytes out of the budget for the life of the process
         * and "if(resident||queued||planned) continue" never reconsiders the
         * expert. #1331 was this leak for every expert of an int8 container. */
        if(s->planned){ G.used[home2(layer,eid)]-=qt_ebytes(layer); s->planned=0; }
        pthread_mutex_unlock(&G.mx);
        return;
    }
    if(G_stream) stream_point(s,g4,u4,d4,gs,us,ds);
    else if(!s->g4){ s->g4=g4; s->u4=u4; s->d4=d4; s->gs=gs; s->us=us; s->ds=ds; }
    while(G.qn>=QT_QCAP && !G.th_stop) wait_take_locked();
    if(!(G_stg && !G_stream ? enqueue_staged(layer,eid,1) : enqueue_locked(layer,eid,-1,-1,1))){
        /* not enqueueable (e.g. already resident): return the reservation */
        if(s->planned) G.used[home2(layer,eid)]-=qt_ebytes(layer);
    }
    s->planned=0;
    if(G_stream) stream_forget(s);
    pthread_mutex_unlock(&G.mx);
}

/* Blocks until every enqueued upload has COMPLETED (end of warmstart): the
 * engine frees the RAM int8 copies of the planned experts right after this
 * returns, so "dequeued" is not enough -- the uploader drops qn before it
 * calls the backend, and the last expert would still be queued=1 (#1360).
 * Must not be called with an expert group open: an LFRU swap parks the
 * uploader on issue_open until qt_take() clears it. */
void qt_fill_wait(void){
    if(!G.on) return;
    pthread_mutex_lock(&G.mx);
    while(G.inflight>0 && !G.th_stop) wait_take_locked();
    pthread_mutex_unlock(&G.mx);
}

/* Adaptive swap check (every 16 ticks = tokens): per device, coldest resident
 * vs hottest non-resident. Decay every 1024 ticks so an old workload cannot
 * permanently own the tier; admission uses the shared tier.h contract. */
/* G.mx held: remember an evicted slot for qt_evicted_take. */
static void evict_note_locked(int gi){
    if(!G.ev){ G.ev=malloc(QT_EV_CAP*sizeof(int)); if(!G.ev) return; G.ev_h=0; G.ev_n=0; }
    if(G.ev_n==QT_EV_CAP) return;                     /* full: the miss path rebuilds lazily */
    G.ev[(G.ev_h+G.ev_n)%QT_EV_CAP]=gi; G.ev_n++;
}
int qt_evicted_take(int *layers,int *eids,int max){
    if(!G.on||max<=0) return 0;
    pthread_mutex_lock(&G.mx);
    int n=0;
    while(n<max && G.ev_n>0){
        int gi=G.ev[G.ev_h]; G.ev_h=(G.ev_h+1)%QT_EV_CAP; G.ev_n--;
        layers[n]=gi/G.ne; eids[n]=gi%G.ne; n++;
    }
    pthread_mutex_unlock(&G.mx);
    return n;
}

/* G.mx held: start up to `max` pending re-plan swaps, as many as the queue
 * takes. Flags are re-checked -- the LFRU tick or an earlier drain may have
 * moved a slot since the plan was made. */
static void replan_drain_locked(int max){
    while(max-- > 0 && G.rp_i<G.rp_n && G.qn<QT_QCAP && !G.th_stop){
        int ci=G.rp_c[G.rp_i], vi=G.rp_v[G.rp_i]; G.rp_i++;
        QSlot *cs=&G.slot[ci], *vs=&G.slot[vi];
        if(cs->resident||cs->queued||!cs->g4) continue;
        if(!vs->resident||vs->queued) continue;
#ifdef COLI_SYCL
        /* A pending plan can outlive a promotion into the last hole. */
        if(!swap_ok(ci/G.ne,vi/G.ne)) continue;
#endif
        res_set(vs,0);                                    /* CPU fallback from now on */
        if(enqueue_locked(ci/G.ne,ci%G.ne,vi/G.ne,vi%G.ne,0)){ G.swaps++; G.rp_done++; evict_note_locked(vi); }
        else { res_set(vs,1); G.rp_i--; break; }          /* no staging memory: retry later */
    }
    if(G.rp_i==G.rp_n){ free(G.rp_c); free(G.rp_v); G.rp_c=G.rp_v=NULL; G.rp_n=G.rp_i=0; }
}
#define QT_REPLAN_PER_TICK 4   /* a decode tick starts at most this many pending swaps: each swap is a
                                * cudaFree + cudaMalloc, which synchronise the device under the async groups */

static const uint32_t *g_rp_cnt; static int g_rp_base;   /* counts indexed by slot - base */
/* Both orders are total (the slot index breaks the last tie): qsort is not
 * stable, and glibc's and msvcrt's disagree on ties, so without it the same
 * counts would pick different victims on Linux and Windows. */
static int cmp_rp_cand(const void *a,const void *b){          /* count desc, index asc */
    int ia=*(const int*)a, ib=*(const int*)b;
    uint32_t fa=g_rp_cnt[ia-g_rp_base], fb=g_rp_cnt[ib-g_rp_base];
    if(fa!=fb) return fa<fb ? 1 : -1;
    return ia<ib ? -1 : ia>ib ? 1 : 0;
}
static int cmp_rp_vict(const void *a,const void *b){          /* count asc, heat asc, index asc */
    int ia=*(const int*)a, ib=*(const int*)b;
    uint32_t fa=g_rp_cnt[ia-g_rp_base], fb=g_rp_cnt[ib-g_rp_base];
    if(fa!=fb) return fa<fb ? -1 : 1;
    uint32_t ha=G.slot[ia].heat, hb=G.slot[ib].heat;
    if(ha!=hb) return ha<hb ? -1 : 1;
    return ia<ib ? -1 : ia>ib ? 1 : 0;
}
int qt_replan(int layer,const uint32_t *counts,int max_swaps){
    if(!G.on||!counts||G_stream||QT_ADAPTIVE_ON||max_swaps<=0||layer>=G.nl) return 0;
    size_t lo = layer>=0 ? (size_t)layer*G.ne : 0, hi = layer>=0 ? lo+G.ne : (size_t)G.nl*G.ne;
    size_t n=hi-lo;
    int *cand=malloc(n*sizeof(int)), *vict=malloc(n*sizeof(int));
    if(!cand||!vict){ free(cand); free(vict); return 0; }
    pthread_mutex_lock(&G.mx);
    g_rp_cnt=counts; g_rp_base=(int)lo;
    int np=0, seen=0;
    int *pc=realloc(G.rp_c,(size_t)(G.rp_n+(int)n)*sizeof(int)), *pv=realloc(G.rp_v,(size_t)(G.rp_n+(int)n)*sizeof(int));
    if(!pc||!pv){ free(pc?pc:G.rp_c); free(pv?pv:G.rp_v); G.rp_c=G.rp_v=NULL; G.rp_n=G.rp_i=0;
                  pthread_mutex_unlock(&G.mx); free(cand); free(vict); return 0; }
    G.rp_c=pc; G.rp_v=pv;
    for(int di=0;di<G.ndev && np<max_swaps;di++){
        int nc=0, nv=0;
        for(size_t i=lo;i<hi;i++){
            QSlot *s=&G.slot[i]; int e=(int)(i%G.ne);
            if(home2((int)(i/G.ne),e)!=di || s->queued) continue;
            if(s->resident){
                if(!protected_layer((int)(i/G.ne))) vict[nv++]=(int)i;
            }
            else if(s->g4 && counts[i-lo]>0) cand[nc++]=(int)i;
        }
        seen+=nc;
        qsort(cand,nc,sizeof(int),cmp_rp_cand);
        qsort(vict,nv,sizeof(int),cmp_rp_vict);
        if(G.wfmt!=QT_GGUF){
            for(int k=0;k<nc && k<nv && np<max_swaps;k++){
                if(counts[cand[k]-lo]<=counts[vict[k]-lo]) break;    /* the rest is not worth a swap */
                G.rp_c[G.rp_n+np]=cand[k]; G.rp_v[G.rp_n+np]=vict[k]; np++;
            }
        } else {
            /* a GGUF's: each candidate, hottest first, with the coldest unused victim of its
             * layer's types (swap_ok); a used victim is marked -1 */
            for(int k=0;k<nc && np<max_swaps;k++){
                int v=-1;
                for(int j=0;j<nv;j++) if(vict[j]>=0 && swap_ok(cand[k]/G.ne,vict[j]/G.ne)){ v=j; break; }
                if(v<0 || counts[cand[k]-lo]<=counts[vict[v]-lo]) continue;
                G.rp_c[G.rp_n+np]=cand[k]; G.rp_v[G.rp_n+np]=vict[v]; np++; vict[v]=-1;
            }
        }
    }
    G.rp_n+=np; G.rp_planned+=np;
    replan_drain_locked(QT_QCAP);                         /* start what the queue takes */
    pthread_mutex_unlock(&G.mx);
    free(cand); free(vict);
    if(layer<0) fprintf(stderr,"[qtier] replan: %d swaps planned from %d routed non-residents\n",np,seen);
    return np;
}

void qt_stats_mark(void){
    if(!G.on) return;
    pthread_mutex_lock(&G.mx);
    G.mk_hits=0; for(int i=0;i<G.ndev;i++) G.mk_hits+=G.hits[i];
    G.mk_miss=G.miss; G.mk_on=1;
    pthread_mutex_unlock(&G.mx);
}

int qt_counters(QtCounters *out){
    memset(out,0,sizeof *out);
    if(!G.on) return 0;
    pthread_mutex_lock(&G.mx);
    for(int i=0;i<G.ndev;i++) out->hits+=G.hits[i];
    out->miss=G.miss; out->uploads=G.uploads; out->swaps=G.swaps; out->q_full_skips=G.q_full_skips;
    pthread_mutex_unlock(&G.mx);
    return 1;
}

#ifdef COLI_SYCL
/* Forecast the most valuable missing expert from decayed demand. The
 * coldest resident of an incomplete layer can donate its slot only after
 * the upload succeeds. No driver interaction on the issuing thread. */
static void adaptive_prefetch_locked(void){
    if(!G.spare || G.th_stop || G.inflight || !G_anfree[0] || G.issue_open) return;
    int hot=-1, cold=-1;
    for(int l=0;l<G.nl;l++){
        int count=0, victim=-1;
        for(int e=0;e<G.ne;e++){
            int i=l*G.ne+e; QSlot *s=&G.slot[i];
            if(s->resident) count++;
            if(s->queued || s->planned) continue;
            if(s->resident){
                if(s->aslot && (victim<0 || pm_score(s)<pm_score(&G.slot[victim]))) victim=i;
            } else if(s->g4 && !s->aslot && !s->tg && (hot<0 || pm_score(s)>pm_score(&G.slot[hot]))) hot=i;
        }
        if(count<G.ne && victim>=0 && (cold<0 || pm_score(&G.slot[victim])<pm_score(&G.slot[cold]))) cold=victim;
    }
    if(hot<0 || cold<0) return;
    QSlot *next=&G.slot[hot], *old=&G.slot[cold];
    uint64_t h=pm_score(next), v=pm_score(old);
    if(!tier_should_promote(h>UINT32_MAX?UINT32_MAX:(uint32_t)h,v>UINT32_MAX?UINT32_MAX:(uint32_t)v)) return;
    uint8_t *w=qt_stg_take();
    if(!w) return;
    G.q[G.qt_]=(QtUpload){hot/G.ne,hot%G.ne,w,(float*)(w+G_aoff_s),-1,-1,cold+1};
    G.qt_=(G.qt_+1)%QT_QCAP; G.qn++; G.inflight++; G.forecasts++;
    next->queued=old->queued=1;
    pthread_cond_signal(&G.cv);
}
#endif

/* qt_chain_count_rows' rows but the last: the coldest resident's heat is read after the call, so the scan
 * that finds it runs at the last row's tick alone (a 12564-row prompt scanned 10240 slots at each row's
 * tick, 0.44 s of the host's with the card idle, a tenth of the prompt) */
static void qt_lfru_tick_locked(int skip_full_scan){
    if(G_chain_own) return;   /* the chain's to move */
    size_t n=(size_t)G.nl*G.ne;
    G.tick++;
    if(G_stream && !G_tick_rows_more){   /* copy mode: qt_note_wanted's bar */
        for(int di=0;di<G.ndev;di++) G_cold_heat[di]=0xFFFFFFFFu;
        for(size_t i=0;i<n;i++){
            QSlot *s=&G.slot[i]; int di=home2((int)(i/G.ne),(int)(i%G.ne));
            if(s->resident && !s->queued && s->heat<G_cold_heat[di]) G_cold_heat[di]=s->heat;
        }
    }
    if(!(G.tick%1024))
        for(size_t i=0;i<n;i++) G.slot[i].heat=tier_decay_value(G.slot[i].heat);
    if(!(G.tick%QT_CONV_DECAY))
        for(size_t i=0;i<n;i++) G.slot[i].conv>>=1;
#ifdef COLI_SYCL
    if(G.adaptive){
        /* The chain owns swaps during its hold. The asynchronous prefetcher
         * still serves other forwards, with no overlapping replacement. */
        if(!(G.tick%16) && !(G.group_promote && G.chain_hold)) adaptive_prefetch_locked();
        return;
    }
#endif
    replan_drain_locked(QT_REPLAN_PER_TICK);              /* pending re-plan pairs, a few per token */
    if(G.tick%16 || (skip_full_scan && (size_t)G.nres >= n)) return;
    for(int di=0;di<G.ndev;di++){
        int cold=-1, hot=-1; uint32_t ch=0, hh=0;
        for(size_t i=0;i<n;i++){
            QSlot *s=&G.slot[i];
            int e=(int)(i%G.ne);
            if(home2((int)(i/G.ne),e)!=di) continue;
            if(!s->resident && !s->queued && s->g4){ if(hot<0||s->heat>hh){ hot=(int)i; hh=s->heat; } }
        }
        if(hot<0) continue;
        for(size_t i=0;i<n;i++){   /* the coldest resident the hottest may replace (swap_ok) */
            QSlot *s=&G.slot[i];
            int e=(int)(i%G.ne);
            if(home2((int)(i/G.ne),e)!=di || !swap_ok(hot/G.ne,(int)(i/G.ne))) continue;
            if(s->resident && !s->queued){ if(cold<0||s->heat<ch){ cold=(int)i; ch=s->heat; } }
        }
        if(cold<0) continue;
        if(!tier_should_promote(hh,ch)) continue;
        QSlot *v=&G.slot[cold];
        res_set(v,0);                                     /* CPU fallback from now on */
        if(enqueue_locked(hot/G.ne,hot%G.ne,cold/G.ne,cold%G.ne,0)){ G.swaps++; evict_note_locked(cold); }
        else res_set(v,1);                                /* queue full: revert */
    }
}

static uint32_t qt_issue_any(int layer,const int *eids,int K,const float *x,const float *const *xk,int skip_full_scan);
uint32_t qt_issue(int layer,const int *eids,int K,const float *x){
    return qt_issue_any(layer,eids,K,x,NULL,0);
}
uint32_t qt_issue_mode(int layer,const int *eids,int K,const float *x,int skip_full_scan){
    return qt_issue_any(layer,eids,K,x,NULL,skip_full_scan);
}
uint32_t qt_issue_rows(int layer,const int *eids,int K,const float *const *xk){
    return xk ? qt_issue_any(layer,eids,K,NULL,xk,0) : 0;
}
static uint32_t qt_issue_any(int layer,const int *eids,int K,const float *x,const float *const *xk,int skip_full_scan){
    if(!G.on||K>QT_MAX_ROWS||G_chain_own) return 0;
    uint32_t mask=0;
    ColiCudaTensor *tg[QT_MAX_DEV][QT_MAX_ROWS],*tu[QT_MAX_DEV][QT_MAX_ROWS],*td[QT_MAX_DEV][QT_MAX_ROWS];
    static int rows[QT_MAX_ROWS]={0};
    if(!rows[0]) for(int i=0;i<QT_MAX_ROWS;i++) rows[i]=1;
    for(int i=0;i<G.ndev;i++) G.is_cnt[i]=0;

    pthread_mutex_lock(&G.mx);
    /* QT_UPLOAD_SYNC=1: everything enqueued so far is resident before this
     * group is formed. Costs the upload/compute overlap, so it is for tests
     * and diagnostics: the fake-backend engine test asserts on residency and
     * hits after eight tokens, and on a two-vCPU runner the uploader thread
     * did not get scheduled once before the run was over (0 uploads, 0 hits,
     * six entries still queued). No group is open here, so the wait cannot
     * meet a swap parked on issue_open. */
    if(G_upload_sync) while(G.inflight>0 && !G.th_stop) wait_take_locked();
    if(G.th_stop){ pthread_mutex_unlock(&G.mx); return 0; }
    if(layer==0) qt_lfru_tick_locked(skip_full_scan);
    G.issue_open=1;
    for(int k=0;k<K;k++){
        QSlot *s=qs(layer,eids[k]);
        if(s->resident){
            /* a hit is routed heat too: the engine notes (qt_note) only what the
             * CPU computes, so without this a resident in copy mode never warmed
             * again and the coldest-resident test let any newcomer evict it */
            if(s->heat<0xFFFFFFFFu) s->heat++;
            int di=home2(layer,eids[k]); int c=G.is_cnt[di];
            tg[di][c]=s->tg; tu[di][c]=s->tu; td[di][c]=s->td;
            G.is_k[di][c]=k; G.is_cnt[di]=c+1;
            mask|=1u<<k; G.hits[di]++;
        } else G.miss++;
    }
    pthread_mutex_unlock(&G.mx);

    for(int di=0;di<G.ndev;di++){
        int c=G.is_cnt[di];
        if(!c) continue;
        float *xr=G.is_x + (size_t)di*QT_MAX_ROWS*G.D;     /* per-device input block */
        for(int j=0;j<c;j++) memcpy(xr+(size_t)j*G.D, xk ? xk[G.is_k[di][j]] : x, (size_t)G.D*sizeof(float));
        if(!coli_cuda_expert_group_issue(tg[di],tu[di],td[di],rows,c,xr)){
            /* issue failed -> hand these k back to the CPU */
            for(int j=0;j<c;j++) mask &= ~(1u<<G.is_k[di][j]);
            G.is_cnt[di]=0;
        }
    }
    return mask;
}

int qt_take(uint32_t mask,const float *val,int K,float *out){ return qt_take_scaled(mask,val,K,out,NULL,0.f); }
int qt_take_scaled(uint32_t mask,const float *val,int K,float *out,const float *s,float eps){
    (void)K;
    if(!G.on) return mask==0;
    const float *result[QT_MAX_DEV]={0};
    int ok=1;
    /* Drain every device before deciding whether this layer is usable. */
    if(mask) for(int di=0;di<G.ndev;di++){
        if(!G.is_cnt[di]) continue;
        result[di]=coli_cuda_expert_group_take(G.dev[di]);
        if(!result[di]){
            fprintf(stderr,"[qtier] dev %d: expert group result unavailable\n",G.dev[di]);
            ok=0;
        }
    }
    /* Do not publish a partial contribution when any device failed. */
    for(int di=0;di<G.ndev;di++){
        if(ok && result[di]) for(int j=0;j<G.is_cnt[di];j++){
            float w=val[G.is_k[di][j]];
            const float *row=result[di]+(size_t)j*G.D;
            if(s){   /* Muse Spark: w * rmsnorm(row * s) */
                double ms=0; for(int d=0;d<G.D;d++){ double v=(double)row[d]*s[d]; ms+=v*v; }
                const float r=1.f/sqrtf((float)(ms/G.D)+eps);
                for(int d=0;d<G.D;d++) out[d]+=w*(row[d]*s[d]*r);
                continue;
            }
            for(int d=0;d<G.D;d++) out[d]+=w*row[d];
        }
        G.is_cnt[di]=0;
    }
    pthread_mutex_lock(&G.mx);
    G.issue_open=0;
    pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);
    return ok;
}

int qt_take_rows(uint32_t mask,int K,float *rows,size_t stride){
    if(!G.on) return mask==0;
    const float *result[QT_MAX_DEV]={0};
    uint32_t seen=0;
    int ok=K>=0&&K<=QT_MAX_ROWS;
    if(mask && (!rows||K<1||G.D<1||stride<(size_t)G.D||
                (K>1&&stride>(SIZE_MAX/sizeof(float)-(size_t)G.D)/(size_t)(K-1)))) ok=0;
    /* Even invalid arguments or mask0 must drain an outstanding group. The
     * uploader cannot recycle its tensors until every borrowed row is copied. */
    for(int di=0;di<G.ndev;di++){
        int n=G.is_cnt[di];
        if(!n) continue;
        result[di]=coli_cuda_expert_group_take(G.dev[di]);
        if(!result[di]) ok=0;
        if(n<0||n>QT_MAX_ROWS){ok=0;continue;}
        for(int j=0;j<n;j++){
            int k=G.is_k[di][j];
            if(k<0||k>=K||k>=QT_MAX_ROWS){ok=0;continue;}
            uint32_t bit=1u<<k;
            if(seen&bit) ok=0;
            seen|=bit;
        }
    }
    if(seen!=mask) ok=0;
    if(ok) for(int di=0;di<G.ndev;di++) for(int j=0;j<G.is_cnt[di];j++)
        memcpy(rows+(size_t)G.is_k[di][j]*stride,result[di]+(size_t)j*G.D,(size_t)G.D*sizeof(float));
    if(!ok) fprintf(stderr,"[qtier] raw expert collection failed (mask=%08x ranks=%08x K=%d)\n",mask,seen,K);
    for(int di=0;di<G.ndev;di++) G.is_cnt[di]=0;
    pthread_mutex_lock(&G.mx);
    G.issue_open=0;
    pthread_cond_broadcast(&G.cv_take);
    pthread_mutex_unlock(&G.mx);
    return ok;
}

void qt_stats(void){
    if(!G.on) return;
    /* Snapshot the uploader's counters before querying the device. */
    pthread_mutex_lock(&G.mx);
    size_t res=G.nres;
    uint64_t uploads=G.uploads, swaps=G.swaps, inplace=G.inplace;
#ifdef COLI_SYCL
    if(G.adaptive){
        fprintf(stderr,"[qtier] adaptive: %llu slots in %llu transfers, %llu/%llu prefetches installed\n",
                (unsigned long long)G.batch_slots,(unsigned long long)G.batches,
                (unsigned long long)G.landed,(unsigned long long)G.forecasts);
    }
#endif
    pthread_mutex_unlock(&G.mx);
    uint64_t hits=0;
    fprintf(stderr,"[qtier] resident %zu/%d experts | uploads %llu | miss(CPU) %llu | q_skips %llu\n",
            res, G.nl*G.ne, (unsigned long long)uploads,
            (unsigned long long)G.miss, (unsigned long long)G.q_full_skips);
    for(int i=0;i<G.ndev;i++){
        size_t tc=0,tb=0; coli_cuda_stats(G.dev[i],&tc,&tb);
        hits+=G.hits[i];
        /* tb counts every tensor on the device, trunk included; say how much of
         * it is trunk so "used > budget" does not read like an overrun. */
        fprintf(stderr,"[qtier]   dev %d: hits %llu | %zu tensors, %.2f GB VRAM used (%.2f GB trunk + experts, budget %.2f GB)\n",
                G.dev[i], (unsigned long long)G.hits[i], tc, tb/1073741824.0,
                G_trunk_bytes[i]/1073741824.0, G.budget[i]/1073741824.0);
    }
    double tot=(double)(hits+G.miss);
    fprintf(stderr,"[qtier] VRAM hit rate: %.1f %% | swaps %llu (%llu in place)\n",
            tot>0? 100.0*hits/tot : 0.0, (unsigned long long)swaps, (unsigned long long)inplace);
    if(G.mk_on){
        uint64_t dh=hits-G.mk_hits, dm=G.miss-G.mk_miss;
        fprintf(stderr,"[qtier] decode VRAM hit rate: %.1f %% (%llu hits, %llu misses after the prefill)\n",
                dh+dm? 100.0*dh/(dh+dm) : 0.0, (unsigned long long)dh, (unsigned long long)dm);
    }
    if(G.rp_planned)
        fprintf(stderr,"[qtier] replan: %llu swaps planned, %llu done, %d still pending\n",
                (unsigned long long)G.rp_planned, (unsigned long long)G.rp_done, G.rp_n-G.rp_i);
    { uint64_t calls=0,ex=0,rows=0; double h2d=0,kms=0,d2h=0;
      coli_cuda_group_stats(&calls,&ex,&rows,&h2d,&kms,&d2h);
      if(calls) fprintf(stderr,"[qtier] group_stats: %llu calls, %llu experts | h2d %.0f ms, kernel %.0f ms, d2h %.0f ms\n",
              (unsigned long long)calls,(unsigned long long)ex,h2d,kms,d2h); }
}

static void dense_free_all(void){
    dn_gpu_free_all();
    for(int h = 0; h < G_dense_n; h++){ if(G_dense[h].t) coli_cuda_tensor_free(G_dense[h].t); G_dense[h].t = NULL; G_dense[h].on = 0; }
    G_dense_n = 0;
    if(G_lmh.t) coli_cuda_tensor_free(G_lmh.t);
    memset(&G_lmh,0,sizeof G_lmh);
#ifdef COLI_SYCL
    for(int k=0;k<QT_LMH_PARTS;k++){ if(G_lmh_part[k]) coli_cuda_tensor_free(G_lmh_part[k]); G_lmh_part[k]=NULL; }
#endif
    for(int l=0;l<QT_DN_MAX_LAYERS;l++)
        if(G_dnp[l].t) coli_cuda_tensor_free(G_dnp[l].t);
    memset(G_dnp,0,sizeof G_dnp);
}
void qt_shutdown(void){
    dense_free_all();
    if(!G.on) return;
    const char *hf=getenv("HEAT_FILE");
    if(hf){
        FILE *f=fopen(hf,"wb");
        if(f){
            uint32_t hdr[3]={0x51544831u,(uint32_t)G.nl,(uint32_t)G.ne};
            fwrite(hdr,4,3,f);
            for(size_t i=0;i<(size_t)G.nl*G.ne;i++) fwrite(&G.slot[i].heat,4,1,f);
            fclose(f);
            fprintf(stderr,"[qtier] HEAT_FILE saved: %s\n",hf);
        }
    }
    /* Wake cv_take too: the uploader's LFRU victim wait (and qt_note_block /
     * qt_note_planned / qt_fill_wait, all waiting on the same condvar) would
     * otherwise never notice th_stop and pthread_join below would hang (#1340). */
    pthread_mutex_lock(&G.mx); G.th_stop=1; pthread_cond_signal(&G.cv); pthread_cond_broadcast(&G.cv_take); pthread_mutex_unlock(&G.mx);
    pthread_join(G.th,NULL);
    pthread_mutex_lock(&G.mx);
    while(G.waiters) pthread_cond_wait(&G.cv_take,&G.mx);
    pthread_mutex_unlock(&G.mx);
#ifdef COLI_SYCL
    free(G.batch_scratch); G.batch_scratch=NULL;
#endif
    /* A finishing adaptive upload may append an eviction and table changes. */
    free(G.rp_c); free(G.rp_v); G.rp_c=G.rp_v=NULL; G.rp_n=G.rp_i=0;
    free(G.ev); G.ev=NULL; G.ev_n=0;
    free(G.pm); G.pm=NULL; G.pm_n=G.pm_cap=0; G.chg_n=G.chg_over=G.chg_on=0;
    /* The uploader is stopped, but a decode group may still own the tensors. */
    for(int di=0;di<G.ndev;di++)
        if(G.is_cnt[di]) coli_cuda_expert_group_take(G.dev[di]);
    if(G_host_n) fprintf(stderr,"[qtier] host pool: %llu experts (%.2f GB of the RAM cache) page-locked for the device's copies\n",
                         G_host_n, G_host_bytes/1073741824.0);
    for(size_t i=0;i<(size_t)G.nl*G.ne;i++){
        QSlot *s=&G.slot[i];
        if(s->hreg){ coli_cuda_host_unregister((void *)s->g4); coli_cuda_host_unregister((void *)s->gs); s->hreg=0; }
        if(s->tg) coli_cuda_tensor_free(s->tg);
        if(s->tu) coli_cuda_tensor_free(s->tu);
        if(s->td) coli_cuda_tensor_free(s->td);
        s->aslot=0;
    }
    for(int i=0;i<QT_MAX_DEV;i++){   /* the arenas, once no tensor points into them */
        if(G_arena[i]) coli_cuda_pipe_free(G.dev[i],G_arena[i]);
        G_arena[i]=NULL; free(G_afree[i]); G_afree[i]=NULL; G_aslots[i]=G_anfree[i]=0;
    }
    G_arena_on=0; G_int4_arena=0; G_chain_own=0;
    qt_stg_down();
    if(G_cfree) for(int c=0;c<G_ncls;c++) free(G_cfree[c]);
    free(G_cfree); G_cfree=NULL; free(G_cnfree); G_cnfree=NULL; free(G_ccap); G_ccap=NULL;
    free(G_lsl); G_lsl=NULL; free(G_lou); G_lou=NULL; free(G_lod); G_lod=NULL; free(G_lcls); G_lcls=NULL;
    G_exact=0; G_ncls=0; G_abump=0;
#ifdef COLI_SYCL
    q38_split_clear();
    free(G.layer_live); G.layer_live=NULL;
#endif
    free(G.slot); G.slot=NULL;
    free(G.is_x); G.is_x=NULL; G.is_x_floats=0;
    free(G.fill_order); G.fill_order=NULL;
    free(G.off); G.off=NULL;
    free(G.heat0); G.heat0=NULL;
    pthread_cond_destroy(&G.cv_take);
    pthread_cond_destroy(&G.cv);
    pthread_mutex_destroy(&G.mx);
    G.issue_open=0;
    memset(G.is_cnt,0,sizeof G.is_cnt);
    G.on=0;
    G_fp8_stream=0; G_stream=0; G_trunk_only=0; G_src_planar=0; G_note_copy=0;
    G_host_on=-1; G_host_all=0; G_host_n=G_host_bytes=0;
    if(G_slots_lost) fprintf(stderr,"[qtier] %d arena slot(s) left out of use after refused promotion copies\n",G_slots_lost);
    /* a staging buffer still out keeps the pool (qt_stg_down), and the pool's page-locked memory lives as long as the
     * device context it came from: the device stays open for it. A qt_init on the same devices reuses the open
     * context (coli_cuda_init accepts the same set) and returns the pool once every buffer is back; another device
     * set is refused until a shutdown; the process's exit closes it otherwise */
    if(G_stg) fprintf(stderr,"[qtier] a staging buffer is still out: the device stays open for the kept pool\n");
    else coli_cuda_shutdown();
}

#endif /* COLI_CUDA */
