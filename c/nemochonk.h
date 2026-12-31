/* nemochonk.h: the model as nemochonk.c loads it, shared with the CUDA path (nemochonk_cuda.cu). */
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
#define NS 3          /* the wide residual's streams */

typedef struct { int kind, O, I; const uint8_t *q; const float *s; float *f; const uint16_t *bf; } Mat;   /* kind 4 int4g64, 8 int8 rows, 32 f32 (bf: the file's bf16 when it had it), NC_GGML + t a GGUF's ggml type t (q its rows) */
#define NC_GGML 1000
typedef struct { const uint8_t *w1, *s1, *w2, *s2; int t1, t2; } Expert;   /* t1, t2: a GGUF's ggml types (s1, s2 NULL), 0 MXFP4 */

typedef struct {
    char mixer;           /* 'M' GDP, '*' attention */
    int idx, fidx;        /* the mixer's layer index; its FFN's (the dense FFN's own, a MoE's the mixer's) */
    char ffn;             /* 0, '-' dense, 'E' MoE */
    float rd_att[NS], rd_ffn[NS], rd_sc[NS], wr_att[NS], rt_att[NS], wr_ffn[NS], rt_ffn[NS];
    float *att_norm, *ffn_norm, *sc_norm;
    /* GDP */
    Mat wq, wk, wv, wog, wdec, wbeta, wo;
    float *qconv, *kconv, *vconv, *A, *dtb, *onorm;
    float *hq, *hk, *hv;  /* conv history [C][3], oldest first */
    float *st;            /* state [H][dv][dk] */
    /* attention */
    float *kc, *vc;       /* [ctx][256] */
    /* the sparse attention's lightning indexer (DSA): its query, key and head weights, the keys' fp8 cache */
    Mat iq, ik, iw;
    float *iqn_w, *iqn_b, *ikn_w, *ikn_b;
    float *ik8, *iks;     /* [ctx][128] the keys' e4m3 values, [ctx] their power-of-two scales */
    /* FFN */
    Mat w1, w2;           /* dense */
    Mat gate, down, up, sw1, sw2;
    float *bias, *renorm;
    Expert *ex;
} Block;

typedef struct {
    int dim, nh, hd, hdim, vocab, nb;
    float eps, maxf, clamp, rscale; int topk, nexp, lat, einter;
    int gH, gdk, gdv, gnh;
    Block *b;
    const uint16_t *emb; int emb_mapped;   /* (emb_mapped: the file's own rows, not a copy) */
    Mat out;
    float *norm, rd_out[NS];
    int pos, ctx;         /* the position, the context the K/V caches hold */
    int dsa_topk, dsa_nh, dsa_hd;   /* the indexer's keys kept a query (2048), its heads and their width; 0 no indexer */
    int mtp;              /* the MTP head loaded: its block b[nb], its input projection and norms */
    Mat mtp_lin; float *mtp_ne, *mtp_nh, *mtp_n;
    /* a picture's rows (the vision tower's, dim wide) at the prompt's [IMG] positions: vis_map[pos] the row,
     * -1 the token's own embedding; NULL none */
    const float *vis_rows; const int *vis_map; int vis_len;
    int advise;   /* nc_advise_on: set once the shards are mapped */
    int rb_logit;         /* the router's bias for the choice: 0 on its sigmoid scores (Nano), 1 on its logits (Flash) */
    float gmin;           /* the GDP's log decay no lower than this (gdp.decay.lower_bound; -INFINITY none) */
} NcModel;
/* NC_ADVISE: an expert about to be read asked of the OS whole. The shards are mapped, so one the page cache does not
 * hold is otherwise read a fault at a time, by the thread that copies or multiplies it; asked for as soon as the router
 * has picked, a step's missing experts are read side by side. Only advice: the bytes are the mapping's either way.
 * Unset, on only when the shards are more than 85% of the RAM (nc_advise_pick): where the page cache holds them all
 * the calls only cost (Mistral 5 Nano, RTX PRO 4000 with 62 GB of RAM: decode 62.8-66.1 tok/s on, 65.3-67.6 off) */
static inline int nc_advise_on(const NcModel *m) { return m->advise; }
static inline int nc_advise_pick(size_t shard_bytes) {
    const char *e = getenv("NC_ADVISE");
    if (e && *e) return atoi(e) != 0;
#if !defined(_WIN32) && defined(_SC_PHYS_PAGES)
    const long pages = sysconf(_SC_PHYS_PAGES), pg = sysconf(_SC_PAGESIZE);
    return pages > 0 && pg > 0 && (double)shard_bytes > 0.85 * (double)pages * (double)pg;
#else
    (void)shard_bytes;
    return 0;
#endif
}
static inline void nc_advise(const NcModel *m, const Expert *x) {
#if !defined(_WIN32) && defined(MADV_WILLNEED)
    const uint8_t *const p[4] = {x->w1, x->s1, x->w2, x->s2};
    const size_t o = (size_t)m->einter, l = (size_t)m->lat, n[4] = {o * (l / 2), o * (l / 32), l * (o / 2), l * (o / 32)};
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    if (!nc_advise_on(m)) return;
    for (int i = 0; i < 4;) {   /* the pieces that follow one another in the file in one call: all four in the release's */
        const uint8_t *a = p[i]; size_t len = n[i++];
        while (i < 4 && p[i] == a + len) len += n[i++];
        /* 128 KB a call: Linux reads no more of one than the device's read-ahead or its largest request, whichever is
         * more, and drops the rest without a word (128 KB of an expert's 3.3 MB on a drive left at the default) */
        for (uintptr_t q = (uintptr_t)a & ~(pg - 1), end = (uintptr_t)a + len; q < end; q += 128 << 10)
            (void)madvise((void *)q, end - q < 128 << 10 ? (size_t)(end - q) : (size_t)128 << 10, MADV_WILLNEED);
    }
#else
    (void)m; (void)x;
#endif
}
/* the input row of token tok at position pos: the picture's row there, else the token's bf16 embedding */
static inline void nc_embed_row(const NcModel *m, int tok, int pos, float *out) {
    const int D = m->dim;
    if (m->vis_map && pos >= 0 && pos < m->vis_len && m->vis_map[pos] >= 0) {
        memcpy(out, m->vis_rows + (size_t)m->vis_map[pos] * D, (size_t)D * sizeof(float));
        return;
    }
    const uint16_t *e = m->emb + (size_t)tok * D;
    for (int d = 0; d < D; d++) { union { uint32_t u; float f; } b; b.u = (uint32_t)e[d] << 16; out[d] = b.f; }
}

#ifdef __cplusplus
extern "C" {
#endif
/* the CUDA path (nemochonk_cuda.cu): the weights to the device once, then a token at a time; logits to the host
 * (all of them when logits != NULL), the top k ids and values always */
int  nc_cuda_init(NcModel *m, double cache_gb);
void nc_cuda_forward(NcModel *m, int tok, float *logits, int k, int *top_ids, float *top_vals);
void nc_cuda_stats(char *out, int n);
void nc_cuda_forward_t(NcModel *m, const int *toks, int t, int k, int *top_ids, float *top_vals, int save);   /* t tokens (<= 4) in one verify step, top k a token */
void nc_cuda_keep(NcModel *m, int n);
int  nc_cuda_mtp(NcModel *m, const int *toks, int t, int pos0);
void nc_cuda_state(NcModel *m, int op);   /* the recurrent state: 0 zeroed, 1 kept aside, 2 back from it */   /* the MTP head over t positions from pos0 (the last step's states, the tokens after them): the last one's draft */   /* after a verify step with save: its first n tokens kept, the GDP state after them */
void nc_cuda_prefill(NcModel *m, const int *toks, int n);   /* the prompt's rows in chunks, from m->pos */
/* block bi's caches where the backend keeps them, for the prefix store (nemochonk.c nc_ps_*). An attention block:
 * the K and V rows and, with an indexer, its keys' codes and scales, row bytes a position. A GDP block: its state and
 * its three conv histories, row bytes in all. How many; the work in flight on them done first */
typedef struct { void *base; size_t row; } NcCache;
int  nc_cuda_cache(NcModel *m, int bi, NcCache out[4]);
void nc_cuda_cache_copy(void *host, void *cache, size_t n, int out);   /* n bytes of one to the host (out) or back */
void nc_cuda_warm(NcModel *m, const char *usage_path);        /* the slots filled from the routing history, if any */
void nc_cuda_save_usage(NcModel *m, const char *usage_path);
/* the vision tower's y[S, O] = x[S, I] w^T on the card (w bf16 or f32 rows): 1 done, 0 left to the CPU; then freed */
int  nc_cuda_vis_mm(const void *w, int bf16, int O, int I, const float *x, int S, float *y);
int  nc_cuda_vis_attn(const float *q, const float *k, const float *v, float *att, int N, int H, int hd, float scale);
void nc_cuda_vis_free(void);
/* the CPU's expert (nemochonk.c): out[lat] = w2 relu2c(w1 lat), from the host's mapping */
void nc_cpu_expert(const NcModel *m, const Expert *x, const float *lat, float *out);
void nc_cpu_expert_rows(const NcModel *m, const Expert *x, const float *lat, int S, float *out);
/* a decode step's CPU experts of one block together: out[i * lat] = nc_cpu_expert(xs[i]) */
void nc_cpu_experts(const NcModel *m, const Expert *const *xs, int n, const float *lat, float *out);
/* a GGUF expert of another ggml type as the card's MXFP4 slot (w1's codes, its scales, w2's codes, its scales) */
void nc_cpu_expert_mx(const NcModel *m, const Expert *x, uint8_t *dst);

/* The GPU path as a library the engine loads at run time (Windows: nemochonk_cuda.dll built by nvcc with MSVC, or
 * nemochonk_hip.dll built by hipcc, neither of which a MinGW engine can link; Linux: libnemochonk_gpu.so, to check the
 * same loader with CUDA). Its one export, nc_gpu_open,
 * takes the host's two CPU experts (a DLL cannot call into the program that loaded it) and fills the table. The
 * structures cross the boundary as they are: ints, floats and pointers, the same layout under MSVC and MinGW. */
#define NC_GPU_ABI 6
typedef struct {
    void (*expert)(const NcModel *m, const Expert *x, const float *lat, float *out);
    void (*expert_rows)(const NcModel *m, const Expert *x, const float *lat, int S, float *out);
    void (*expert_mx)(const NcModel *m, const Expert *x, uint8_t *dst);
    void (*experts)(const NcModel *m, const Expert *const *xs, int n, const float *lat, float *out);
} NcHost;
typedef struct {
    int  (*init)(NcModel *m, double cache_gb);
    void (*forward)(NcModel *m, int tok, float *logits, int k, int *top_ids, float *top_vals);
    void (*stats)(char *out, int n);
    void (*forward_t)(NcModel *m, const int *toks, int t, int k, int *top_ids, float *top_vals, int save);
    void (*keep)(NcModel *m, int n);
    int  (*mtp)(NcModel *m, const int *toks, int t, int pos0);
    void (*state)(NcModel *m, int op);
    void (*prefill)(NcModel *m, const int *toks, int n);
    void (*warm)(NcModel *m, const char *usage_path);
    void (*save_usage)(NcModel *m, const char *usage_path);
    int  (*vis_mm)(const void *w, int bf16, int O, int I, const float *x, int S, float *y);
    int  (*vis_attn)(const float *q, const float *k, const float *v, float *att, int N, int H, int hd, float scale);
    void (*vis_free)(void);
    int  (*cache)(NcModel *m, int bi, NcCache out[4]);
    void (*cache_copy)(void *host, void *cache, size_t n, int out);
} NcGpu;
typedef int (*nc_gpu_open_fn)(int abi, const NcHost *host, NcGpu *gpu);
#ifdef __cplusplus
}
#endif
