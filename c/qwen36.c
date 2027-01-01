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
#include "backend_names.h"   /* COLI_GPU_TAG and the other words a message uses for the device */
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

/* Native context ceiling: the model's max_position_embeddings. Every buffer that
 * scales with position (KV cache, attention score row) is allocated from max_t,
 * so this is a policy limit, not a buffer limit -- but it is ONE limit, named
 * once. It used to be the literal 8192 in two unrelated places: the size of a
 * stack array in attention() and the default of Q36_MAXT in serve_one(). They
 * agreed by luck, and raising Q36_MAXT moved the guard without moving the
 * buffer, so a longer prompt overran the stack instead of being refused.
 * Context costs 40 KB/token in KV (10 attention layers, f32) -- 128k is 5.0 GiB
 * -- which is why Q36_MAXT still defaults far below this. */
#define QWEN36_ATTN_MAX_CTX 262144
/* Qwen/Qwen3.6-35B-A3B model card (345d467b), Processing Ultra-Long
 * Texts. Static scaling changes short inputs too. Only the standalone text
 * CLI can opt in, never the default or the Segment API. */
#define Q36_YARN_MAX_CTX 1010000
static int g_q36_limit = QWEN36_ATTN_MAX_CTX;
#ifdef COLI_SYCL
#include "qwen36_kv_layout.h"
static Q36KVLayout g_q36_layout;
#endif
static int q36_cli_limit(const char *factor) {
    if (!factor || !*factor || !strcmp(factor, "0")) return QWEN36_ATTN_MAX_CTX;
    return !strcmp(factor, "4") ? Q36_YARN_MAX_CTX : 0;
}
/* Static YaRN also changes short-input scores (2.777748 vs 2.759711
 * nats/token on 512 frozen targets). Choose once before prefill. Never
 * switch the position scheme after writing the first key. */
static int q36_request_limit(int configured, int prompt, int output) {
    return configured == Q36_YARN_MAX_CTX && (int64_t)prompt + output > QWEN36_ATTN_MAX_CTX
        ? Q36_YARN_MAX_CTX : QWEN36_ATTN_MAX_CTX;
}
#define QWEN36_DEFAULT_MAX_CTX 8192
/* A speculative verify's rows: the picked token and up to seven MTP/lookup drafts.
 * A rejection after row k restores the state the verify copied after that row. */
#define Q36_SPEC_ROWS 8
#define Q36_SPEC_SNAPS (Q36_SPEC_ROWS - 1)
static int g_q36_rowwise;   /* set for a speculative verify: its rows must get a decode step's bits (q36_spec_step) */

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
    return v > g_q36_limit ? g_q36_limit : v;
}
/* Only direct text has a known end before the tier reserves memory.
 * Keep the public ceiling and positional encoding decision independent. */
static int q36_cache_target(void) {
#ifdef COLI_SYCL
    if (g_q36_layout.devices) return g_q36_layout.positions;
#endif
    return qwen36_max_ctx();
}
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>   /* the preload workers' own priority (q36_preload_worker) */
#endif
#include <unistd.h>
#endif
#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "coli_kv_plan.h"   /* the KV cache for the whole context at once (COLI_KV_PLAN) */
#include "serve_poll.h"       /* CANCEL a meta' turno (#1332) */
#include "cli_args.h"
#include "st.h"
#include "omp_tune.h"
#include "kv_prefix.h"
#include "spec_draft.h" /* prompt-lookup drafts and the gate that decides when they pay (COLI_LOOKUP=1) */
#include "pin_pool.h"   /* riuso del prefisso tra turni (shared) */
#include "decode_batch.h" /* ColiSubmit + coli_submit_ext: le chiavi key=value di SUBMIT */
#include "serve_codec.h"  /* the request frames, as the sibling engines read them */
#include "json.h"   /* tokenizer.json parsing (reuse minimal parser) */
#include "tok_unicode.h"        /* is_S/is_L/is_N: the exact pre-tokenizer classes (Clef) */
#include "tok_unicode_o200k.h"  /* is_U/is_X: the case classes of o200k's letter rules (Flint) */
#include "tok_unicode_flint.h"  /* is_PS: [\p{P}\p{S}] (Flint) */
#include "qwen38_nfc.h"         /* NFC, the tokenizer.json normalizer (Clef) */
#include "coli_env.h"
#include "qwen36_tier.h"   /* optional CUDA VRAM expert tier */
#ifdef COLI_CUDA
#include "cuda_chain.h"    /* resident-chain placement probe, before the engine chain */
#endif
#include "vk_tier.h"       /* optional Vulkan routed-expert tier (COLI_VULKAN=1; stubs without VK=1) */
#include "route_trace.h"   /* the tier's expert history (.coli_usage), kept only while the tier is on */
#include "draft_vocab.h"   /* the tokens the MTP head scores for a draft (Q36_MTP_VOCAB) */
#include "idot.h"          /* integer dot kernels for the dense trunk (COLI_DENSE_IDOT, COLI_DENSE_BITS) */
#define XF_Q36_AMX 1
#if defined(COLI_SYCL) && defined(COLI_CUDA)
#include "qwen36_route_policy.h"
#endif
#include "expert_ffn.h"    /* routed experts: planar int4 kernel + layer runner */
#include "expert_jobs.h"   /* a step's experts, each read and computed by a thread of the team */
#include "expert_store.h"  /* leases on the GGUF experts the CPU MoE reads */
#include "qwen38_vision.h" /* the ViT: the same tower in Qwen3.5/3.6/3.8 (#1757) */
#include "lfm3_vision.h"   /* LFM3-VL's tower and projector */
#include "qwen36_qpack.h"  /* optional MLX-affine qpack routed-expert path */
#include "affine_quant.h"  /* MLX affine dense triples in model.safetensors */
#ifdef COLI_METAL
#include "backend_metal.h" /* coli_metal_init: affine pipelines for the store */
#endif
#include "qwen36_embedding.h"     /* the embedding rows read in place from the checkpoint */
#include "qwen36_dense_file.h"    /* canonical.qc: the INT8 dense matrices, converted once */
/* The Metal graph (qwen36_graph.h) is the forward of the Metal engine build
 * (`make qwen36 METAL=1` defines QWEN36_METAL). CUDA, the segment/edge adapters
 * and the tests that include this file keep the CPU engine. */
#if defined(COLI_METAL) && defined(QWEN36_METAL) && !defined(COLI_CUDA) && \
    !defined(COLI_SEGMENT_ADAPTER) && !defined(COLI_EDGE_ADAPTER)
#define QWEN36_METAL_GRAPH 1
#endif
#ifdef QWEN36_METAL_GRAPH
#include "qwen36_gpu.h"
#include "qwen36_expert_source.h" /* optional experts.qc: checkpoint stamp and fixed planar records */
#include <dispatch/dispatch.h>
#include <sys/mman.h>     /* QWEN36_PREFETCH: experts.qc mapped to ask mincore; a GGUF mapped (qwen_gguf_map) */
#include <sys/sysctl.h>
#endif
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
/* the MTP head's own GGUF (unsloth's mtp-*.gguf, gguf.json "mtp"): a tensor the model's file lacks is
 * read from it, so its own copies of token_embd and output stay unread */
static gguf_ctx g_gg_mtp; static int g_gg_mtp_open;
static const gguf_ctx *gg_ctx_of(const gguf_tensor *t) {
    return g_gg_mtp_open && t >= g_gg_mtp.t && t < g_gg_mtp.t + g_gg_mtp.n_tensors ? &g_gg_mtp : &g_gg;
}
static gguf_ctx g_mmproj; static int g_mmproj_open;   /* a GGUF's vision tower, its own file (gguf.json "mmproj") */
static int   g_gguf = 0;
static int   g_gguf_dry = 0;       /* GGUF_CHECK=1: validate every tensor the loader wants, read none */
static int   g_gguf_plain = 0;     /* qwen3moe, qwen3, lfm3: llama.cpp's names for a Qwen3 layer (ffn_norm after attention) */
static int   g_ssm_a_direct = 0, g_dn_tiled = 0;
/* prism.hadamard (Prism ML's ternary Bonsai GGUFs, e.g. Ternary-Bonsai-2-27B): every matrix the file
 * names in weight_names was multiplied offline by an orthogonal blockwise rotation along its input, so it
 * gives W x only from the activation in the same basis, A(x) = H (D x): D the file's sign vector for
 * that input width, H a normalized Sylvester Walsh-Hadamard transform on each block of block_size.
 * token_embd's rows (inverse_weight_names) are stored in that basis too and come back with A^-1 = D H.
 * The matrices keep their ternary blocks as they are; a row of activations costs I log2(block) adds.
 * gdn_v_grouped: the DeltaNet output projection (ssm_out) was rotated with its value heads grouped by key
 * head while the file's other tensors keep llama.cpp's tiled order, so its input goes from tiled
 * [hd, nk, rep] to grouped [hd, rep, nk] before the rotation (QW hd_rep, hd_nk).
 * Version 2 (tied_output, the small models): no output.weight, the head reads token_embd's rotated rows,
 * so its input is rotated as a named matrix's is. */
static int g_hd_block, g_hd_n, g_hd_embed, g_hd_hits, g_hd_vgrouped, g_hd_tied;
static int g_hd_width[8]; static float *g_hd_sign[8];
static char **g_hd_names; static uint64_t g_hd_names_n;
static void q36_fwht(float *x, int n) {   /* in place, normalized: H_n / sqrt(n), its own inverse */
    int h = 1;
    if (n >= 8) {   /* the first three stages on 8 values at a time in registers, the same sums in the same order:
                     * 1.5 ms of a 27B token's 64 layers against 4.4 a stage at a time */
        for (int i = 0; i < n; i += 8) {
            const float a0 = x[i] + x[i+1], a1 = x[i] - x[i+1], a2 = x[i+2] + x[i+3], a3 = x[i+2] - x[i+3];
            const float a4 = x[i+4] + x[i+5], a5 = x[i+4] - x[i+5], a6 = x[i+6] + x[i+7], a7 = x[i+6] - x[i+7];
            const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3, b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
            x[i] = b0 + b4; x[i+4] = b0 - b4; x[i+1] = b1 + b5; x[i+5] = b1 - b5;
            x[i+2] = b2 + b6; x[i+6] = b2 - b6; x[i+3] = b3 + b7; x[i+7] = b3 - b7;
        }
        h = 8;
    }
    for (; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
            for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
    const float k = 1.f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= k;
}
/* one row: A(x) = H (D x) for the input of a rotated matrix, or A^-1(y) = D (H y) (inv) for an embedding row */
static void q36_hd_row(float *x, int I, const float *sign, int inv) {
    if (!inv) for (int i = 0; i < I; i++) x[i] *= sign[i];
    for (int b = 0; b + g_hd_block <= I; b += g_hd_block) q36_fwht(x + b, g_hd_block);
    if (inv) for (int i = 0; i < I; i++) x[i] *= sign[i];
}
static const float *q36_hd_sign_of(int I) {
    for (int k = 0; k < g_hd_n; k++) if (g_hd_width[k] == I) return g_hd_sign[k];
    return NULL;
}
/* the sign vector a matrix of the file reads its input with, NULL when it is not rotated */
static const float *q36_hd_of(const char *name, int I) {
    if (!g_hd_block || !name) return NULL;
    for (uint64_t k = 0; k < g_hd_names_n; k++) {
        if (!g_hd_names[k] || strcmp(g_hd_names[k], name)) continue;
        const float *sg = q36_hd_sign_of(I);
        if (!sg || I % g_hd_block) {
            fprintf(stderr, "GGUF %s: rotated (prism.hadamard) along an input of %d no sign vector of the file covers -- refusing\n", name, I);
            exit(1);
        }
        g_hd_hits++;
        return sg;
    }
    return NULL;
}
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
    if (pre && !strcmp(pre, "qwen4")) g_ignore_merges = 1;   /* Qwen4: Qwen3.5's split, tiktoken-encoded (whole pieces first) */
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
 * (COLI_VK_DENSE_HOST), the device copy's format and 1 while no host copy is kept.
 * gq_gone: 1 while the CUDA tier holds this GGUF matrix alone (q36_gq_drop), 2 while the loader
 * has read its header only (load_tq_noted under the CUDA tier, q36_gq_settle): no gq, gq_type
 * what load_tq gives it; matmul_d reads the rows from the file first (q36_gq_reload). */
typedef struct { const float *w; int8_t *q; float *sc; int I, O; uint8_t *q4; float *sg; int ng;
                 void *vk; int vk_off; uint16_t *h;
                 char *vk_name; const char *vk_tag; int vk_quant, vk_fmt, vk_gone, vk_imported;
                 uint8_t *gq; int gq_type; float gs; int wf16; int gq_gone;
                 int mapped; /* q/sc are canonical.qc's pages (qwen_dense_mapped), or gq the GGUF's
                              * (the Metal graph, qwen_gguf_map): never freed */
                 int q8r16, q4r16;
                 const float *hd; int hd_rep, hd_nk; } QW;
/* q8r16: q's rows interleaved by 16 (idot.h i8r16_*, q36_trunk_q8_interleave); q4r16: q4's and sg's likewise
 * (idot.h i4r16_*, q36_q4_interleave_one). hd: prism.hadamard's signs for I when the file rotated this matrix
 * (q36_hd_of); hd_rep > 1: its input's value heads from tiled to grouped first (gdn_v_grouped, ssm_out). */
static void qw_free(QW *w) {
#ifdef COLI_VULKAN
    if (w->vk) coli_vk_tensor_free((ColiVkTensor *)w->vk);
    w->vk = NULL; w->vk_off = 0; w->vk_imported = 0;
    w->vk_gone = 0;
#endif
    free(w->vk_name); w->vk_name = NULL; w->gq_gone = 0;
    if (!w->mapped) { q36_wfree(w->q); free(w->sc); free(w->gq); }
    free((void*)w->w); free(w->q4); free(w->sg); q36_wfree(w->h);
    w->w = NULL; w->q = NULL; w->sc = NULL; w->q4 = NULL; w->sg = NULL; w->ng = 0; w->h = NULL; w->gq = NULL; w->mapped = 0;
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
                 int8_t *t8; float *t8s; int t8_eid;   /* GGUF mode, the Vulkan tier: gqe as int8 with one scale per 32 weights (gq_slot_i8),
                                                          or as the file's rows when gqe holds them interleaved (vk_slot_src), for expert t8_eid - 1 */
#ifdef QWEN36_METAL_GRAPH
                 q36_tensor *gpu; /* Metal graph: the slot itself, weights then scales; with the experts read in
                                     place (qwen_in_place_open) the expert's window (a GGUF's: its gate's) */
                 q36_tensor *own; /* read in place: storage of the slot's own, made when it takes an expert of the
                                     MTP head, which is read from the checkpoint */
                 int xkey;         /* read in place, QWEN36_EXPERTS_IN_PLACE=2: the key + 1 whose windows it holds */
#endif
               } Slot;
#ifdef QWEN36_METAL_GRAPH
#include "qwen36_global_cache.h"   /* the Metal graph's expert cache */
#endif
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
    QdfFile dense_file;        /* canonical.qc while the model loads; the Metal graph keeps it */
#ifdef QWEN36_METAL_GRAPH
    QefFile expert_file;       /* experts.qc, when present: one pread into a Metal slot */
    QwenGlobalCache *global_cache; /* the Metal graph's experts (qwen36_global_cache.h) */
    Slot *global_slots;     /* its slot descriptors */
    size_t global_cache_budget;
#endif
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
    float *attn_sc_grp;        /* reusable grouped-GQA score scratch [threads * gq * len] */
    size_t attn_sc_grp_cap;
    double dense_load_s;
    uint32_t *freq;
    int freq_token_count, hot_pinned, hot_n, warmup_tokens, token_count;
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
#if defined(COLI_SYCL) && defined(COLI_CUDA)
    Q36RouteStats route_stats;
#endif
    void *cchain;              /* the CUDA dense chain's device state (qwen36_cuda_chain.h), NULL until it runs */
#endif
    int *greedy_out, greedy_done;   /* Q36_GREEDY_CARD: a greedy step's argmax a logit row, picked on the card */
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
#ifdef QWEN36_METAL_GRAPH
    int metal_graph;                /* the forward runs as the Metal graph */
    struct Qwen36Graph *graph;
    /* The checkpoint's MTP head (qwen36_graph_mtp_load): one more decoder layer, index
     * c.n_layers, which reads the model's final residual at a position with the token
     * after it and drafts the token after that. Its routed experts are the expert
     * cache's layer c.n_layers. */
    int mtp;
    Layer mtp_L;
    QW mtp_fc;
    float *mtp_norm_emb, *mtp_norm_hid, *mtp_norm;
#endif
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
/* the first attention layer that keeps a ring, -1 when none does */
static int q36_first_ring_layer(const Model *m) {
    for (int i = 0; i < m->c.n_layers; i++) if (m->c.is_attn[i] && q36_kv_rows(m, i) != m->max_t) return i;
    return -1;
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
#ifdef QWEN36_METAL_GRAPH
#define QWEN_GRAPH(m) ((m)->metal_graph)
typedef struct Qwen36Graph Qwen36Graph;
static int g_q36_mux_slots;   /* KV_SLOTS (serve_mux): main() sets it before the model loads */
static int qg_create(Model *);
static void qg_free(Model *);
static int qg_reserve(Model *, int);
static void qg_reset(Model *);
static int qg_forward(Model *, const int *, int, int, float *, FILE *);
#else
#define QWEN_GRAPH(m) 0
#endif

static pthread_mutex_t g_pilot_mx = PTHREAD_MUTEX_INITIALIZER;
static struct { int l, e; } pilot_q[4096];
static volatile unsigned pilot_r = 0, pilot_w = 0;
static Model *pilot_m = NULL;
static int g_pilot = 0;
static _Thread_local int tl_loader_thread = 0;   /* set on PILOT pool threads: their loads stay single-threaded */

/* PAR_LOAD=0 turns off the parallel expert loads added for small-RAM streaming (default on):
 * a token's / a prefill chunk's missed experts are read from disk concurrently instead of
 * one pread at a time, so the drive sees a queue depth of up to PF_CHUNK (default 8). The
 * maths and the token ids are unchanged: only the order in which misses are served differs. */
static int par_load_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("PAR_LOAD"); on = !(e && *e == '0'); } return on; }
static int pf_chunk(void) { static int n = -1; if (n < 0) { const char *e = getenv("PF_CHUNK"); n = e ? atoi(e) : 8; if (n < 1) n = 1; if (n > 64) n = 64; } return n; }
static int pilot_threads(void) { static int n = -1; if (n < 0) { const char *e = getenv("PILOT_THREADS"); n = e ? atoi(e) : 1; if (n < 1) n = 1; if (n > 16) n = 16; } return n; }
static int g_wide  = 1;
/* CACHE_ROUTE family, same names and defaults as the GLM engine (docs/CACHE_ROUTE.md). */
static int   g_cache_route = 0;
static int   g_route_j     = 2;
static int   g_route_m     = 12;
static float g_route_p     = 0.f;
static float g_route_alpha = 1.f;
static int   g_route_agree = 0;

static void pilot_prefetch(Model *m, int lnext, const float *x, int S);
static int pilot_enqueue(Model *m, int layer, int eid);
static int pf_ahead_on(void);
static void *pilot_worker(void *arg);
static void ensure_pilot_worker_started(Model *m);
static void slot_ensure_allocated(Model *m, Slot *s);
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
        const int nw = pilot_threads();
        for (int i = 0; i < nw; i++) {
            pthread_t t;
            if (pthread_create(&t, NULL, pilot_worker, NULL) != 0) {
                fprintf(stderr, "Error: Failed to create pilot prefetch worker thread\n");
                exit(1);
            }
            pthread_detach(t);
        }
    }
}

/* ---------- utility ---------- */
static double now_s(void) { return compat_now_s(); }
static double rss_gb(void) { return compat_rss_gb(); }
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
double g_tm_step=0;                           /* step() total (decode) */
static double g_xf_load=0, g_xf_run=0;        /* expert_ffn path: expert fetch (misses) vs compute, decode */
static double g_tm_win_moe=0; static int g_tm_win_n=0;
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
    if(g_xf_load+g_xf_run>0)
        fprintf(stderr,"[timers]   expert kernel: fetch %.2f | compute %.2f ms/token\n",
                g_xf_load/g_tm_dec_tokens, g_xf_run/g_tm_dec_tokens);
    if(g_qt_iss+g_qt_cpu+g_qt_tak>0)
        fprintf(stderr,"[timers]   qtier: issue %.2f | cpu-miss %.2f | take %.2f ms/token\n",
                g_qt_iss/g_tm_dec_tokens, g_qt_cpu/g_tm_dec_tokens, g_qt_tak/g_tm_dec_tokens);
    fprintf(stderr,"[timers] prefill: %ld tokens  dn=%.0f attn=%.0f moe=%.0f(sh=%.0f rt=%.0f) head=%.0f ms\n",
            g_tm_pre_tokens,g_tm_pre[0],g_tm_pre[1],g_tm_pre[2],g_tm_pre[3],g_tm_pre[4],g_tm_pre[5]);
}
static inline float *falloc(int64_t n) { return coli_falloc(n); }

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
static int g_xf_quiet;   /* the Metal graph's checks ask without the CPU engine's line */
static int xf_mode(Model *m) {
    static int v = -1, said;
    if (v >= 0) {
        if (v && !said && !g_xf_quiet && !QWEN_GRAPH(m)) {
            said = 1;
            fprintf(stderr, "[qwen36] expert kernel: planar int4 in RAM (expert_ffn.h), QWEN_EXPERT_KERNEL=0 restores int8 unpack\n");
        }
        return v;
    }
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
    return xf_mode(m);   /* says it, for the CPU engine */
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
 * build computes what a CPU build does. Nor under the Metal graph (an x86 Mac): its kernels
 * read the planar rows. Decided at the first expert, after qt_init. */
static int xf_r16(Model *m) {
    static int v = -1;
    if (v < 0) v = xf_a32(m) && !(qt_ready() && qt_experts_on()) && !QWEN_GRAPH(m);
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

static long long g_q36_codes;    /* q36_codes_now: a dense IQ1/IQ2/IQ3 matrix's larger form at its first product here */
static int g_q36_cap_arg;              /* the cache size asked for (argv[1], 0 = automatic) */
static long long g_q36_exp_codes;
static double g_q36_exp_bytes __attribute__((unused));   /* read only where GQ_R16_ON (AVX2, AVX-512) */
static void q36_codes_now(QW *w);
static void q36_gq_reload(QW *w);
static void q36_gq_drop(QW *w);
static void matmul_d_body(float *y, const float *x, const QW *w, int S, int I, int O);
/* prism.hadamard: S rows of x as the rotated matrix w reads them (A(x), ssm_out's heads grouped first), a copy
 * to free; NULL when w is not rotated. matmul_d and every device path fed from the host read it. */
static float *q36_hd_copy(const QW *w, const float *x, int S, int I) {
    if (!w || !w->hd) return NULL;
    float *xr = malloc((size_t)S * I * sizeof(float));
    if (!xr) { fprintf(stderr, "OOM rotating an activation (prism.hadamard)\n"); exit(1); }
    if (w->hd_rep > 1) {   /* value heads tiled (head k + nk r) to grouped (head r + rep k), each hd wide */
        const int rep = w->hd_rep, nk = w->hd_nk, hdim = I / (rep * nk);
        #pragma omp parallel for schedule(static) if (S > 1)
        for (int s = 0; s < S; s++)
            for (int k = 0; k < nk; k++) for (int r = 0; r < rep; r++)
                memcpy(xr + (int64_t)s * I + (size_t)(r + rep * k) * hdim, x + (int64_t)s * I + (size_t)(k + nk * r) * hdim, (size_t)hdim * sizeof(float));
    } else memcpy(xr, x, (size_t)S * I * sizeof(float));
    #pragma omp parallel for schedule(static) if (S > 1)
    for (int s = 0; s < S; s++) q36_hd_row(xr + (int64_t)s * I, I, w->hd, 0);
    return xr;
}
#ifdef COLI_SYCL
/* One row of x against n (2 or 3) trunk matrices at once, the matrices that read the same x (a layer's
 * qkv and z, q k v, a shared expert's gate and up): the row quantized once and one parallel region over
 * all their 16-row groups, where matmul_d forks a region and quantizes for each. For int8 matrices
 * interleaved by 16 only (the default CPU path); returns 0, having done nothing, for anything else and
 * the caller runs matmul_d on each. Each group is the call matmul_q_idot_r16 makes for one row: the same bits. */
static int matmul_d_multi(int n, float *const *y, const QW *const *w, const float *x, int I,
                          int nf, float *const *fy, const float *const *fw, const int *fO) {
#if defined(IDOT_R16) && !defined(COLI_VULKAN)
    if (n < 2 || n > 4 || I > 8192 || !dense_idot_on() || omp_in_parallel()) return 0;
    int ng[4], tot = 0;
    for (int i = 0; i < n; i++) {
        const QW *q = w[i];
        if (!q || !q->q || !q->q8r16 || q->q4 || q->h || q->gq || q->hd || q->I != I || q->O % 16 ||
            __atomic_load_n(&q->gq_gone, __ATOMIC_ACQUIRE)) return 0;
        ng[i] = q->O / 16; tot += ng[i];
    }
    int8_t xq[8192] __attribute__((aligned(64)));
    const float sx = dense_act_i8(x, I, xq, NULL);
    int32_t xs = 0; for (int i = 0; i < I; i++) xs += xq[i];
    /* nf f32 matrices (a layer's two gates, 32 rows) ride in the same region: one row a unit */
    int frows = 0; for (int i = 0; i < nf; i++) frows += fO[i];
    #pragma omp parallel
    {
        #pragma omp for schedule(static) nowait
        for (int r = 0; r < frows; r++) {
            int m = 0, rl = r; while (rl >= fO[m]) { rl -= fO[m]; m++; }
            fy[m][rl] = dot_f32_lanes(x, fw[m] + (int64_t)rl * I, I);
        }
        #pragma omp for schedule(static)
        for (int g = 0; g < tot; g++) {
            int m = 0, gl = g; while (gl >= ng[m]) { gl -= ng[m]; m++; }
            const QW *q = w[m];
            i8r16_group(y[m] + 16 * gl, q->O, q->q + (size_t)gl * 16 * I, q->sc + 16 * gl, xq, &sx, &xs, I, 1);
        }
    }
    return 1;
#else
    (void)n; (void)y; (void)w; (void)x; (void)I; (void)nf; (void)fy; (void)fw; (void)fO;
    return 0;
#endif
}
#endif
/* a rotated matrix (prism.hadamard) reads A(x): the rows rotated into a copy, the product as for any matrix */
static void matmul_d(float *y, const float *x, const QW *w, int S, int I, int O) {
    float *xr = q36_hd_copy(w, x, S, I);
    matmul_d_body(y, xr ? xr : x, w, S, I, O);
    free(xr);
}
static void matmul_d_body(float *y, const float *x, const QW *w, int S, int I, int O){
#ifdef COLI_QWEN_BATCH_TEST
    g_qwen_matmul_d_calls++;
#endif
    if (__atomic_load_n(&w->gq_gone, __ATOMIC_ACQUIRE)) q36_gq_reload((QW *)w);
    if (w->gq) {
        if (gq_r16_of_grown(w->gq_type) >= 0 && __atomic_load_n(&g_q36_codes, __ATOMIC_ACQUIRE) != 0) q36_codes_now((QW *)w);
        if (gq_matmul(y, x, w->gq, w->gq_type, S, I, O)) {
            fprintf(stderr, "qwen36: GGUF matrix of type %s is not supported\n", gq_type_name(w->gq_type)); exit(1);
        }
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
#ifdef IDOT_I4R16
                if (w->q4r16) matmul_i4p_gidot_r16(y, xq, sx, xsg, w->q4, w->sg, S, I, O);
                else
#endif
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
 * device reads them: main() skips it under the CUDA tier, a Vulkan device or the Metal
 * graph. Q36_ILV16=0 keeps the rows, as COLI_DENSE_IDOT=0 does (its f32 kernels read rows). */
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
/* The trunk's int4 groups (COLI_DENSE_BITS=4) interleaved by 16 for the CPU's kernel (idot.h
 * matmul_i4p_gidot_r16): the K1b kernel's bits without its horizontal sum a group and row.
 * Qwen3.8-27B, every matrix in int4, a 1000-token prompt on a Ryzen 7 8700GE: see the
 * CHANGELOG. In place, a set of 16 rows at a time; matrices the CPU alone reads (main skips it
 * under a device), not where the AMX kernel takes the K1b matrices. */
#ifdef IDOT_I4R16
static int q36_q4_interleave_one(QW *w) {
    if (!w->q4 || !w->sg || w->q4r16 || w->h || w->gq || w->O % 16 || w->I % 64) return 0;
#if defined(COLI_HAVE_AMX_I4P)
    if (coli_amx_ok()) return 0;
#endif
    const int I = w->I, rb = I / 2, ng = I / 64;
    int bad = 0;
    #pragma omp parallel reduction(|:bad)
    {
        uint8_t *t = malloc((size_t)16 * rb); float *ts = malloc((size_t)16 * ng * sizeof(float));
        if (!t || !ts) bad = 1;
        else {
            #pragma omp for schedule(static)
            for (int g = 0; g < w->O / 16; g++) i4r16_pack_set(w->q4 + (size_t)g * 16 * rb, w->sg + (size_t)g * 16 * ng, I, t, ts);
        }
        free(t); free(ts);
    }
    if (bad) { fprintf(stderr, "OOM trunk interleave\n"); exit(1); }
    w->q4r16 = 1;
    return 1;
}
#endif
static void q36_trunk_q8_interleave(Model *m) {
    (void)m;
#if defined(IDOT_R16) || defined(IDOT_I4R16)
    const char *e = getenv("Q36_ILV16"); if (e && !strcmp(e, "0")) return;
    double t0 = now_s();
    int n = 0, n4 = 0;
    QW *top[] = {&m->lm_head};
    for (int i = -1; i < m->c.n_layers; i++) {
        Layer *l = i >= 0 ? &m->L[i] : NULL;
        QW *lw[] = {l ? &l->q : NULL, l ? &l->k : NULL, l ? &l->v : NULL, l ? &l->o : NULL, l ? &l->gate : NULL,
                    l ? &l->sh_g : NULL, l ? &l->sh_u : NULL, l ? &l->sh_d : NULL, l ? &l->dn_qkv : NULL,
                    l ? &l->dn_z : NULL, l ? &l->dn_out : NULL};
        QW **ws = l ? lw : top;
        const size_t nw = l ? sizeof lw / sizeof lw[0] : 1;
        for (size_t k = 0; k < nw; k++) {
#ifdef IDOT_I4R16
            n4 += q36_q4_interleave_one(ws[k]);   /* the int4 copy is the one matmul_d reads */
#endif
#ifdef IDOT_R16
            if (dense_idot_on()) n += q36_q8_interleave_one(ws[k]);
#endif
        }
    }
    if (n) fprintf(stderr, "[qwen36] trunk: %d int8 matrices interleaved by 16 for the CPU in %.2fs (Q36_ILV16=0 keeps the rows)\n", n, now_s() - t0);
    if (n4) fprintf(stderr, "[qwen36] trunk: %d int4 matrices interleaved by 16 for the CPU in %.2fs (Q36_ILV16=0 keeps the groups)\n", n4, now_s() - t0);
#endif
}
/* A dense matrix the tier placed in VRAM (handle+1 kept in the Layer, 0 = CPU):
 * a device matmul, or 0 and the caller runs matmul_d as before. The
 * tier turns a failing handle off itself, so the fallback is permanent. */
/* the tier's lm_head (qt_lmhead_matmul) on the rows a rotated head reads (prism.hadamard) */
static int q36_qt_lmhead(Model *m, float *y, const float *x, int I, int O) {
    float *xr = q36_hd_copy(&m->lm_head, x, 1, I);
    const int ok = qt_lmhead_matmul(y, xr ? xr : x, I, O);
    free(xr);
    return ok;
}
/* prism.hadamard: the rotated matrix each placed handle holds (qdw_place), so its device product reads A(x) too */
static const QW **g_qtd_hd; static int g_qtd_hd_n;
static void q36_qtd_hd_note(int h, const QW *w) {
    if (!w->hd || h < 0) return;
    if (h >= g_qtd_hd_n) {
        const int n = h + 64;
        const QW **t = realloc(g_qtd_hd, (size_t)n * sizeof *t);
        if (!t) { fprintf(stderr, "OOM prism.hadamard handles\n"); exit(1); }
        for (int k = g_qtd_hd_n; k < n; k++) t[k] = NULL;
        g_qtd_hd = t; g_qtd_hd_n = n;
    }
    g_qtd_hd[h] = w;
}
static inline const QW *q36_qtd_hd_of(int hp1) { return hp1 > 0 && hp1 - 1 < g_qtd_hd_n ? g_qtd_hd[hp1 - 1] : NULL; }
static inline int qtd_batch(int hp1, float *y, const float *x, int S, int I, int O){
    if (hp1 <= 0) return 0;
    float *xr = q36_hd_copy(q36_qtd_hd_of(hp1), x, S, I);
    const int ok = qt_dense_matmul_batch(hp1 - 1, y, xr ? xr : x, S, I, O);
    free(xr);
    return ok;
}
static inline int qtd(int hp1, float *y, const float *x, int I, int O){
    if (hp1 <= 0) return 0;
    float *xr = q36_hd_copy(q36_qtd_hd_of(hp1), x, 1, I);
    const int ok = qt_dense_matmul(hp1 - 1, y, xr ? xr : x, I, O);
    free(xr);
    return ok;
}
/* Bytes of w's dense-i8 copy (int8 rows + per-row scales), 0 when there is
 * none (COLI_DENSE_I8=0): nothing to offer, the CPU path stands. */
/* A GGUF matrix on the CUDA device: the backend's block format 100 + its type, the file's
 * rows (back from the CPU's copy interleaved by 16), each padded to words there; 0 when the
 * backend does not take the type or the tensor carries a scale the kernels lack. */
#ifdef COLI_CUDA
int coli_cuda_block_elems(int fmt);
struct ColiCudaTensor;
int coli_cuda_tensor_upload_rows(struct ColiCudaTensor **tensor, const void *weights, int fmt, int I, int O, int device, int row0, int n);
int coli_cuda_host_register(void *p, size_t bytes);
void coli_cuda_host_unregister(void *p);
void coli_cuda_ledger_step(void);
/* Ledger (ledger_map.h): one generated token; inert without LEDGER_OUT */
static void q36_ledger_token(void) { coli_cuda_ledger_step(); }
#else
static void q36_ledger_token(void) {}
#endif
/* a GGUF matrix the loader left in the file (gq_gone 2), read as the tier uploads it (q36_gq_stream) */
typedef struct { QtRows r; const QW *w[2]; int O0; } Q36Rows;   /* rows [0, O0) of w[0], then w[1]'s */
static const QtRows *q36_gq_stream(Q36Rows *s, const QW *a, const QW *b, int fmt);
static int qdw_gq_fmt(const QW *w) {
#ifdef COLI_CUDA
    if (g_gguf && !w->gq && w->wf16 && w->w) {   /* F16, BF16: blocks of 32 of their 16 bits (q36_wf16_rows) */
        const int be = coli_cuda_block_elems(100 + w->wf16);
        return be > 0 && w->I % be == 0 && w->I % 32 == 0 ? 100 + w->wf16 : 0;
    }
    if (!g_gguf || !(w->gq || w->gq_gone) || w->gs != 1.f) return 0;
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
    if (__atomic_load_n(&w->gq_gone, __ATOMIC_ACQUIRE)) q36_gq_reload((QW *)w);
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
        Q36Rows s; const QtRows *r = fmt ? q36_gq_stream(&s, w, NULL, fmt) : NULL;
        uint8_t *rows = NULL; const void *src = fmt && !r ? qdw_gq_rows(w, fmt, &rows) : NULL;
        int h = src || r ? qt_dense_init_fmt(src, r, NULL, fmt, w->I, w->O, dev) : -1;
        free(rows);
        if (h >= 0) q36_gq_drop((QW *)w);   /* the device's copy is the one read from here on */
        q36_qtd_hd_note(h, w);
        return h >= 0 ? h + 1 : 0;
    }
    int h = qt_dense_init(w->q, w->sc, w->I, w->O, dev);
    q36_qtd_hd_note(h, w);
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
    /* The attention takes one width per head: query, key, value, their norms and
     * each head's output are head_dim floats, a query head may carry its output
     * gate after it (as wide again), and o_proj reads all the heads' outputs. */
    CFG_NEED(c->k_head_dim == c->head_dim && c->v_head_dim == c->head_dim,
             "k_head_dim %d / v_head_dim %d differ from head_dim %d",
             c->k_head_dim, c->v_head_dim, c->head_dim);
    CFG_NEED(c->q_head_dim == c->head_dim || (int64_t)c->q_head_dim == 2 * (int64_t)c->head_dim,
             "q_head_dim %d is neither head_dim %d nor twice it (query and output gate)",
             c->q_head_dim, c->head_dim);
    CFG_NEED((int64_t)c->o_in == (int64_t)c->q_heads * c->head_dim,
             "o_in %d is not q_heads %d x head_dim %d", c->o_in, c->q_heads, c->head_dim);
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
/* The MTP head's layer in a GGUF (llama.cpp's nextn layer, blk.<n_layers>); -1 without one */
static int g_gg_mtp_layer = -1;
static const char *gg_name(const char *hf, char *out, size_t cap) {
    /* the MTP head: llama.cpp writes it as one more layer, its own tensors under nextn. */
    static const struct { const char *hf, *gg; } mtp[] = {
        { "mtp.fc.weight", "nextn.eh_proj.weight" },
        { "mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight" },
        { "mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight" },
        { "mtp.norm.weight", "nextn.shared_head_norm.weight" },
    };
    if (!strncmp(hf, "mtp.", 4)) {
        if (g_gg_mtp_layer < 0) return NULL;
        for (size_t i = 0; i < sizeof mtp / sizeof *mtp; i++)
            if (!strcmp(hf, mtp[i].hf)) { snprintf(out, cap, "blk.%d.%s", g_gg_mtp_layer, mtp[i].gg); return out; }
    }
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
    if (!strncmp(hf, "mtp.layers.0.", 13)) { L = g_gg_mtp_layer; off = 13; }   /* the head's decoder layer */
    else if (sscanf(hf, "model.layers.%d.%n", &L, &off) != 1 || L < 0 || !off) return NULL;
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
    if (g && g_gg_mtp_open && !gguf_find(&g_gg, g) && gguf_find(&g_gg_mtp, g)) return gguf_mark(&g_gg_mtp, g);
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
    const gguf_tensor *t = gguf_mark(gg_ctx_of(w), nm);
    if (!t) return 0;
    if (t->type != GQ_F32 || gg_numel(t) != n) { fprintf(stderr, "GGUF %s: expected %lld F32 values, found %lld of %s\n", nm, (long long)n, (long long)gg_numel(t), gq_type_name(t->type)); exit(1); }
    if (g_gguf_dry || !out) return 1;
    if (gguf_read(gg_ctx_of(w), t, out, 0, n * 4)) { fprintf(stderr, "GGUF %s: read failed\n", nm); exit(1); }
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
        if (gguf_read_f32(gg_ctx_of(t), t, p)) { fprintf(stderr, "GGUF %s: read failed (type %s)\n", t->name, gq_type_name(t->type)); exit(1); }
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
/* A dense matrix the CPU computes, in a form that takes more bytes than its rows (ggml_quants.h
 * gq_r16_of_grown): IQ3_S as one 4-bit code a value, a quarter more bytes, read by IQ4_XS's
 * interleaved kernels instead of a grid gather per four values (#2704). On a Ryzen 7 PRO 8700GE, six
 * threads, the release's x86-64-v3: a 2560 x 2560 IQ3_S matrix 0.128 -> 0.059 ms (22 -> 60 GB/s);
 * Qwen3.8-27B UD-Q3_K_XL (27% of its bytes IQ3_S) on its CPU 2.35 -> 2.82 tok/s, 2.38 -> 3.04 built
 * native, 12.3 -> 13.1 GB of RSS. An i5-13500's six P-cores read the file's rows near their RAM's
 * speed already: 2.4 -> 2.5. Made at a matrix's first product on the CPU (matmul_d), so a matrix a
 * device holds keeps the file's rows: made at load, the 27B on a card whose VRAM held it all took
 * 0.83 GB more RAM and 42 s instead of 9 to start (every matrix unpacked again for its upload).
 * The other grid types the same way since: IQ3_XXS as codes too (1.4x its bytes), IQ2_XXS, IQ2_XS,
 * IQ2_S, IQ1_S and IQ1_M as planes of two-bit levels with their signs or deltas (1.3 to 1.6x), each
 * read by a kernel with no grid lookup: on the same 8700GE a 17408 x 5120 matrix on 16 threads,
 * IQ2_XXS 0.94 -> 0.37 ms, IQ1_S 1.06 -> 0.21, IQ3_XXS 1.16 -> 0.56 (native; x86-64-v3 0.87 -> 0.48,
 * 1.09 -> 0.34, 1.11 -> 0.56).
 * Decided once for the model, at the first, type by type: the types whose larger form saves the most
 * time per byte it adds first (measured on the 8700GE, 8 threads, a 27B's matrices: about 85 ms of
 * decode a GB added for IQ1_M, 80 for IQ1_S and IQ3_S, 60 for IQ2_S, 40 for IQ2_XS, 27 for IQ3_XXS,
 * 20 for IQ2_XXS), each while the RAM free then still holds its matrices' larger forms and 2 GB, so
 * a machine with a little room gets the best of it. Q36_CODES_GB=<GB> caps the RAM they may add;
 * Q36_IQ3S_CODES=0 (or Q36_ILV16=0) keeps the file's rows; never for experts (gguf_expert_held): the
 * RAM slots would hold fewer of them. */
static long long g_q36_codes = -1;   /* -1 undecided, else bit t: type t's dense matrices take their larger form */
static pthread_mutex_t g_q36_codes_mx __attribute__((unused)) = PTHREAD_MUTEX_INITIALIZER;   /* GQ_R16_ON only */
static long long q36_codes_decide(void) {
#ifdef GQ_R16_ON
    const char *e = getenv("Q36_IQ3S_CODES"), *i16 = getenv("Q36_ILV16");
    if ((e && *e == '0') || (i16 && !strcmp(i16, "0")) || gq_exact_mode()) return 0;
    double extra[64] = {0};   /* by type: the bytes its dense matrices' larger forms add */
    for (int k = 0; k < g_gg.n_tensors; k++) {
        const gguf_tensor *t = &g_gg.t[k];
        const int ht = gq_r16_of_grown(t->type);
        if (ht >= 0 && t->type < 64 && !strstr(t->name, "_exps"))   /* a block's bytes -> its share of a group block */
            extra[t->type] += (double)t->nbytes * (gq_r16_group_bytes(ht) / 16.0 - GQ_TYPES[t->type].bytes) / GQ_TYPES[t->type].bytes;
    }
    const double avail = mem_available_gb() * 1e9;
    double budget = avail > 0 ? avail - 2e9 - g_q36_exp_bytes : 1e30;   /* less what the experts' larger forms will take */
    const char *cap = getenv("Q36_CODES_GB");
    if (cap && *cap && atof(cap) * 1e9 < budget) budget = atof(cap) * 1e9;
    static const int rank[] = { GQ_IQ1_M, GQ_IQ1_S, GQ_IQ3_S, GQ_IQ2_S, GQ_IQ2_XS, GQ_IQ3_XXS, GQ_IQ2_XXS };
    long long mask = 0; double used = 0, left = 0; char took[160] = "", kept[160] = "";
    for (size_t i = 0; i < sizeof rank / sizeof rank[0]; i++) {
        const int t = rank[i];
        if (extra[t] <= 0) continue;
        char *list = used + extra[t] <= budget ? took : kept;
        if (list == took) { mask |= 1LL << t; used += extra[t]; } else left += extra[t];
        snprintf(list + strlen(list), 160 - strlen(list), "%s%s", *list ? " " : "", gq_type_name(t));
    }
    if (mask)
        fprintf(stderr, "[qwen36] dense %s matrices held as codes and planes for the CPU: %.2f GB more RAM, no grid lookups "
                        "(Q36_IQ3S_CODES=0 keeps the file's rows)\n", took, used / 1e9);
    if (*kept)
        fprintf(stderr, "[qwen36] dense %s matrices kept in the file's rows: %.2f GB allowed (%.1f GB free less 2%s), their larger "
                        "forms would add %.2f GB more\n", kept, (budget > 0 ? budget : 0) / 1e9, avail / 1e9, cap && *cap ? ", Q36_CODES_GB" : "", left / 1e9);
    return mask;
#else
    return 0;
#endif
}
/* matmul_d's first product of a dense matrix with a larger form: that form from here on (the file's rows freed) */
static void q36_codes_now(QW *w) {
#ifdef GQ_R16_ON
    pthread_mutex_lock(&g_q36_codes_mx);
    if (g_q36_codes < 0) __atomic_store_n(&g_q36_codes, q36_codes_decide(), __ATOMIC_RELEASE);
    const int ht = gq_r16_of_grown(w->gq_type);
    if (ht >= 0 && w->gq_type < 64 && ((g_q36_codes >> w->gq_type) & 1) && w->O % 16 == 0 && w->I % GQ_TYPES[w->gq_type].blck == 0) {
        const int64_t rb = gq_row_bytes(w->gq_type, w->I), hb = gq_row_bytes(ht, w->I);
        uint8_t *h = malloc((size_t)(hb * w->O));
        if (h) {
            #pragma omp parallel for schedule(static)
            for (int g = 0; g < w->O / 16; g++) gq_r16_pack(ht, h + (int64_t)g * 16 * hb, w->gq + (int64_t)g * 16 * rb, 16, w->I);
            free(w->gq); w->gq = h; w->gq_type = ht;
        }
    }
    pthread_mutex_unlock(&g_q36_codes_mx);
#else
    (void)w;
#endif
}
#ifdef QWEN36_METAL_GRAPH
/* GGUF mode under the Metal graph: every part of the file mapped read-only. The graph sees the
 * dense matrices in it in place (qg_dense) and the CPU reads the embedding rows from it, as
 * canonical.qc's matrices are read: nothing is copied, and the system's file cache holds what was
 * read. The experts are read into the expert cache's slots (load_expert_merged). */
static const uint8_t **g_gg_map;
static size_t *g_gg_map_bytes;
static int qwen_gguf_map(void) {
    g_gg_map = calloc((size_t)g_gg.n_files, sizeof *g_gg_map);
    g_gg_map_bytes = calloc((size_t)g_gg.n_files, sizeof *g_gg_map_bytes);
    int p = 0;
    for (; g_gg_map && g_gg_map_bytes && p < g_gg.n_files; p++) {
        struct stat st;
        if (fstat(g_gg.fds[p], &st)) break;
        if (st.st_size <= 0) { errno = EINVAL; break; }   /* an empty part: errno holds no reason */
        void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, g_gg.fds[p], 0);
        if (base == MAP_FAILED) break;
        g_gg_map[p] = base;
        g_gg_map_bytes[p] = (size_t)st.st_size;
    }
    if (g_gg_map && g_gg_map_bytes && p == g_gg.n_files) return 1;
    int error = errno;   /* the reason, for the caller's line */
    while (p-- > 0) munmap((void *)g_gg_map[p], g_gg_map_bytes[p]);
    free(g_gg_map); free(g_gg_map_bytes);
    g_gg_map = NULL; g_gg_map_bytes = NULL;
    errno = error;
    return 0;
}
#endif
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
 * are converted as without it; one named by QWEN_DENSE_CACHE stops the start.
 *
 * COLI_CUDA_DENSE_CACHE=1 lets a COLI_CUDA=1 run use the file too. The placer
 * uploads the INT8 rows and scales load_tq leaves in the QW (dense_keep_i8 keeps
 * them under COLI_CUDA=1), and those are the file's bytes or the conversion's:
 * the same either way. Default off: a COLI_CUDA=1 start converts as before.
 * QWEN_DENSE_CACHE_VERIFY=1 converts every matrix as without the file and
 * compares the result with the file's rows and scales (a start that proves the
 * file for this build and this model; it saves no time). */
static int qwen_dense_verify_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("QWEN_DENSE_CACHE_VERIFY"); v = e && *e == '1'; }
    return v;
}
static int g_dense_release = 0;   /* COLI_CUDA_DENSE_CACHE=1 in effect: qwen_dense_read gives the file's pages back as it copies */
static void qwen_dense_file_open_(Model *m, const char *snap, int full);
static void qwen_dense_file_open(Model *m, const char *snap, int full) {
    qwen_dense_file_open_(m, snap, full);
    /* A verify start that compares nothing must not look like one that passed. */
    if (full && qwen_dense_verify_on() && !m->dense_file.base) {
        fprintf(stderr, "[qwen-dense] QWEN_DENSE_CACHE_VERIFY=1, but this start uses no canonical.qc (none found, set aside above, or not allowed: " COLI_GPU_SW "=1 needs " COLI_GPU_SW "_DENSE_CACHE=1): nothing to compare\n");
        exit(1);
    }
}
static void qwen_dense_file_open_(Model *m, const char *snap, int full) {
    const char *path = getenv("QWEN_DENSE_CACHE");
    if (path && !*path) path = NULL;   /* empty: unset */
    char beside[1100]; struct stat st;
    int usable = full && dense_i8_on() && dense_bits() == 8 && !getenv("COLI_KEEP_F32") && !q36_waligned();
#ifdef COLI_CUDA
    { const char *cu = getenv("COLI_CUDA"), *dc = getenv("COLI_CUDA_DENSE_CACHE");
#ifdef COLI_SYCL
      /* unset: the platform's measured default (the file used on Data Center GPU Max cards, where there is one) */
      if (cu && *cu == '1' && !(dc && *dc) && coli_cuda_tuned_default("COLI_CUDA_DENSE_CACHE", 0) == 1) dc = "1";
#endif
      if (cu && *cu == '1' && !(dc && *dc == '1')) usable = 0;
      else if (cu && *cu == '1') g_dense_release = 1; }
#endif
#if defined(COLI_SEGMENT_ADAPTER) || defined(COLI_EDGE_ADAPTER)
    usable = 0;
#endif
    if (!usable) {
        if (path) { fprintf(stderr, "[qwen-dense] QWEN_DENSE_CACHE needs the whole model in INT8 (COLI_DENSE_BITS=8, not COLI_DENSE_I8=0), without COLI_KEEP_F32, " COLI_GPU_SW "=1 (unless " COLI_GPU_SW "_DENSE_CACHE=1), COLI_VULKAN=1 or an adapter\n"); exit(1); }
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
    fprintf(stderr, "[qwen-dense] %s: %d INT8 matrices (%zu bytes) checked in %.3f s, %s\n",
            path, l.count, m->dense_file.bytes, now_s() - started,
            qwen_dense_verify_on() ? "to be compared with this start's conversion (QWEN_DENSE_CACHE_VERIFY=1)" : "read instead of converted");
    qwen_dense_list_free(&l);
}
/* A matrix canonical.qc holds: its rows and scales copied out of the file.
 * The CPU reads every dense matrix at every token, so they live in ordinary
 * memory as after a conversion: file pages would be dropped by the expert
 * reads and read again at the next token (measured on an 8 GB M1 against dev
 * 01f32c06, a 64-token prompt and 8 generated tokens: with the matrices used
 * in place, prompt -5% and generation -29%, and 1.3 to 4.8 times the page
 * faults of one read of the file). */
/* COLI_CUDA_DENSE_CACHE=1: the rows copied `blk` bytes a block (64 MB), the blocks over the threads, and a
 * block's whole pages of the mapping given back once it is copied (they stay in the page
 * cache). Without the release every page of the file counts in the process's peak resident
 * size beside its copy -- on the 35B, 3.74 GB at the end of the load against 2.95 GB for a
 * conversion (ru_maxrss, which the auto cap subtracts from RAM_GB). The bytes copied are the
 * same; the other callers keep the one memcpy. */
static void qwen_dense_copy_release(int8_t *dst, const int8_t *src, size_t n, size_t blk) {
    const int64_t nb = (int64_t)((n + blk - 1) / blk);
#ifndef _WIN32
    long pgl = sysconf(_SC_PAGESIZE);
    const uintptr_t pg = pgl > 0 ? (uintptr_t)pgl : 4096;
#endif
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {
        size_t at = (size_t)b * blk, k = n - at < blk ? n - at : blk;
        memcpy(dst + at, src + at, k);
#ifndef _WIN32
        uintptr_t lo = ((uintptr_t)(src + at) + pg - 1) / pg * pg, hi = (uintptr_t)(src + at + k) / pg * pg;
        if (hi > lo) madvise((void *)lo, hi - lo, MADV_DONTNEED);
#endif
    }
}
static int qwen_dense_read(Model *m, const char *name, int I, int O, QW *out) {
    if (!m->dense_file.base) return 0;
    const int8_t *q; const float *sc;
    if (!qdf_find(&m->dense_file, name, I, O, &q, &sc)) {
        fprintf(stderr, "[qwen-dense] %s: not in canonical.qc\n", name); exit(1);
    }
    memset(out, 0, sizeof(*out));
    out->q = q36_walloc((size_t)O * I); out->sc = malloc((size_t)O * sizeof(float));
    if (!out->q || !out->sc) { fprintf(stderr, "OOM reading %s from canonical.qc\n", name); exit(1); }
    if (g_dense_release) qwen_dense_copy_release(out->q, q, (size_t)O * I, (size_t)64 << 20);
    else memcpy(out->q, q, (size_t)O * I);
    memcpy(out->sc, sc, (size_t)O * sizeof(float));
    out->I = I; out->O = O;
    return 1;
}
/* QWEN_DENSE_CACHE_VERIFY=1: w is the matrix `name` as this start converted it. 1 when
 * canonical.qc holds the same rows and the same scales, byte for byte; 0 when it does
 * not, or does not hold the matrix. */
static int qwen_dense_same(const Model *m, const char *name, int I, int O, const QW *w) {
    const int8_t *q; const float *sc;
    if (!m->dense_file.base || !w->q || !w->sc) return 0;
    if (!qdf_find(&m->dense_file, name, I, O, &q, &sc)) return 0;
    return !memcmp(w->q, q, (size_t)O * I) && !memcmp(w->sc, sc, (size_t)O * sizeof(float));
}
static int g_dense_verified = 0;   /* matrices QWEN_DENSE_CACHE_VERIFY=1 compared (all equal: a difference stops the start) */

/* The Metal graph uses canonical.qc's rows and scales in place: the GPU reads
 * them from the mapping (qwen36_graph.h), which it keeps for the run. */
static int qwen_dense_mapped(Model *m, const char *name, int I, int O, QW *out) {
    if (!m->dense_file.base) return 0;
    const int8_t *q; const float *sc;
    if (!qdf_find(&m->dense_file, name, I, O, &q, &sc)) {
        fprintf(stderr, "[qwen-dense] %s: not in canonical.qc\n", name); exit(1);
    }
    memset(out, 0, sizeof(*out));
    out->q = (int8_t *)(uintptr_t)q; out->sc = (float *)(uintptr_t)sc; out->I = I; out->O = O; out->mapped = 1;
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
/* g_q36_gq_defer: main's GGUF run under the CUDA tier, whose loader reads a matrix's header only
 * (load_tq_noted: g_q36_gq_defer_one, gq_gone 2) and the tier's upload its rows (q36_gq_settle) */
static int g_q36_gq_defer, g_q36_gq_defer_one;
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
        out->hd = q36_hd_of(t->name, I);
        if (!out->hd && g_hd_tied && !strcmp(t->name, "token_embd.weight") && !strcmp(name, "lm_head.weight"))
            out->hd = q36_hd_sign_of(I);   /* version 2: the head is the rotated embedding */
        if (out->hd && g_hd_vgrouped && strstr(t->name, ".ssm_out.")) {
            const int vh = m->c.dn_vheads, nk = m->c.dn_kheads;
            if (vh <= 0 || nk <= 0 || vh % nk || I % vh) {
                fprintf(stderr, "GGUF %s: prism.hadamard gdn_v_grouped with %d value and %d key heads over %d -- refusing\n", t->name, vh, nk, I);
                exit(1);
            }
            out->hd_rep = vh / nk; out->hd_nk = nk;
        }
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
        if (g_q36_gq_defer_one) { out->gq_type = q36_gq_held(t->type, O, I); out->gq_gone = 2; return; }   /* q36_gq_settle */
#ifdef QWEN36_METAL_GRAPH
        if (QWEN_GRAPH(m) && g_gg_map) {   /* the Metal graph reads the file's blocks in place (qg_dense) */
            out->gq = (uint8_t *)g_gg_map[t->file] + t->off; out->gq_type = t->type; out->mapped = 1;
            return;
        }
#endif
        out->gq = malloc((size_t)t->nbytes); out->gq_type = t->type;
        if (!out->gq || gguf_read(gg_ctx_of(t), t, out->gq, 0, t->nbytes)) { fprintf(stderr, "GGUF %s: read failed\n", t->name); exit(1); }
        if (rheads) q36_rope_unpermute(out->gq, (size_t)gq_row_bytes(t->type, I), rheads, O / rheads);
        const int ht = q36_gq_held(t->type, O, I);   /* IQ1/IQ2/IQ3: their larger form at the first product on the CPU (q36_codes_now) */
        if (ht != t->type) {   /* interleaved by 16 for the CPU's kernels */
            const int64_t rb = gq_row_bytes(t->type, I), hb = gq_row_bytes(ht, I);
            uint8_t *h = malloc((size_t)(hb * O));
            if (!h) { fprintf(stderr, "OOM GGUF %s\n", t->name); exit(1); }
            #pragma omp parallel for schedule(static)
            for (int g = 0; g < O / 16; g++) gq_r16_pack(ht, h + (int64_t)g * 16 * hb, out->gq + (int64_t)g * 16 * rb, 16, I);
            free(out->gq); out->gq = h; out->gq_type = ht;
        }
        return;
    }
    if (quantize && dense_i8_on() && !qwen_dense_verify_on() &&
        (QWEN_GRAPH(m) ? qwen_dense_mapped(m, name, I, O, out) : qwen_dense_read(m, name, I, O, out))) return;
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
    if (m->dense_file.base && qwen_dense_verify_on()) {
        if (!qwen_dense_same(m, name, I, O, out)) {
            fprintf(stderr, "[qwen-dense] QWEN_DENSE_CACHE_VERIFY: %s differs from this start's conversion (or is not in canonical.qc)\n", name);
            exit(1);
        }
        g_dense_verified++;
    }
    if (getenv("COLI_KEEP_F32")) out->w = p; else { free(p); out->w = NULL; }
}
/* load_tq, and under COLI_VULKAN or COLI_CUDA a note of what it read (name, tag, whether it was
 * quantized) for q36_dho_reload and q36_gq_reload. Every resident dense matrix of the model loads here.
 * With g_q36_gq_defer, a GGUF matrix's header only: g_q36_gq_left lists it for q36_gq_settle. */
static QW **g_q36_gq_left;
static int g_q36_gq_nleft;
static void load_tq_noted(Model *m, const char *name, int I, int O, int quantize, const char *tag, QW *out) {
    g_q36_gq_defer_one = g_q36_gq_defer;
    load_tq(m, name, I, O, quantize, tag, out);
    g_q36_gq_defer_one = 0;
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    out->vk_name = strdup(name); out->vk_tag = tag; out->vk_quant = quantize;
    out->vk_fmt = 0; out->vk_gone = 0;
    if (!out->vk_name) { fprintf(stderr, "OOM dense matrix name\n"); exit(1); }
#endif
    if (out->gq_gone == 2) {
        QW **l = realloc(g_q36_gq_left, (size_t)(g_q36_gq_nleft + 1) * sizeof *l);
        if (!l) { fprintf(stderr, "OOM dense matrix list\n"); exit(1); }
        (g_q36_gq_left = l)[g_q36_gq_nleft++] = out;
    }
}
/* ---- GGUF matrices the CUDA tier holds alone --------------------------------------
 * A GGUF matrix the CUDA tier took (qdw_place, the DeltaNet projections, lm_head) gives its
 * host rows back right after its upload: the device's copy is the one read from then on. The
 * CPU multiplies by it again only after a lost device or a handle the tier turned off, and
 * matmul_d first reads it back here, through load_tq with what it was loaded with (the same
 * bytes: the file's rows, un-permuted and interleaved as at load). Before, every placed matrix
 * kept its host rows: Qwen3.8-27B Q4_K_M, the trunk on a 32 GB card, gave back 14.0 GB of RAM
 * it held beside its VRAM copy for the whole run. g_q36_gq_model: set by main where the CUDA tier
 * places the trunk; NULL (every other path) keeps the host rows.
 * Nor does the loader read them first: under the CUDA tier it reads a GGUF matrix's header only
 * (gq_gone 2), the tier's upload reads its rows from the file a range at a time through one
 * staging buffer (q36_gq_stream: Q36_GGUF_STAGE_KB, 64 MiB, pinned where the backend gives it),
 * and q36_gq_settle reads the matrices the tier did not take, as load_tq would have at load.
 * Before, the loader read all of them into RAM first: that model passed 19 GB of RAM during the
 * load and a 32 GB PC with 22 GB free ran out of memory; streamed, it runs in about 8 GB. */
static Model *g_q36_gq_model;
static pthread_mutex_t g_q36_gq_mx = PTHREAD_MUTEX_INITIALIZER;
static size_t g_q36_gq_dropped;
static int g_q36_gq_ndrop, g_q36_gq_nreload;
static void q36_gq_drop(QW *w) {
    if (!g_q36_gq_model || !(w->gq || w->gq_gone == 2) || w->mapped || !w->vk_name) return;   /* not noted (an MTP head's): its rows stay */
    g_q36_gq_dropped += (size_t)gq_row_bytes(w->gq_type, w->I) * w->O; g_q36_gq_ndrop++;
    free(w->gq); w->gq = NULL;
    __atomic_store_n(&w->gq_gone, 1, __ATOMIC_RELEASE);
}
/* load_tq with what w was noted with: the same bytes, the file's rows un-permuted and interleaved as at load */
static void q36_gq_read(QW *w) {
    QW t; memset(&t, 0, sizeof t);
    load_tq(g_q36_gq_model, w->vk_name, w->I, w->O, w->vk_quant, w->vk_tag, &t);
    w->gq_type = t.gq_type; w->gq = t.gq;
    __atomic_store_n(&w->gq_gone, 0, __ATOMIC_RELEASE);
}
static void q36_gq_reload(QW *w) {
    pthread_mutex_lock(&g_q36_gq_mx);
    if (w->gq_gone) {
        const int back = w->gq_gone == 1;   /* 2: the first read of a matrix the loader left in the file */
        q36_gq_read(w);
        if (back && !g_q36_gq_nreload++)
            fprintf(stderr, "[gguf] the CPU multiplies by a matrix the " COLI_GPU_W " tier held alone (%s): its rows read back from the file\n", w->vk_name);
    }
    pthread_mutex_unlock(&g_q36_gq_mx);
}
static uint8_t *g_q36_stage;
static size_t g_q36_stage_cap;
static int g_q36_stage_pinned;
/* QtRows.read: rows [row0, row0 + n) of s's matrices from the file, un-permuted as load_tq reads
 * them before it interleaves them for the CPU: the rows qdw_gq_rows gives the device, byte for byte */
static int q36_gq_file_rows(void *ctx, int row0, int n, void *buf) {
    const Q36Rows *s = ctx; uint8_t *dst = buf;
    while (n > 0) {
        const int k = row0 >= s->O0, r = row0 - (k ? s->O0 : 0), c = k || row0 + n <= s->O0 ? n : s->O0 - row0;
        const QW *w = s->w[k];
        const gguf_tensor *t = gg_tensor(w->vk_name);
        const size_t rb = (size_t)gq_row_bytes(t->type, w->I);
        const int rh = q36_rope_heads(g_q36_gq_model, w->vk_name);
        if (gguf_read(gg_ctx_of(t), t, dst, (int64_t)r * rb, (int64_t)c * rb)) { fprintf(stderr, "GGUF %s: read failed\n", t->name); exit(1); }
        if (rh) q36_rope_unpermute(dst, rb, c / (w->O / rh), w->O / rh);   /* whole heads: QtRows.align */
        dst += (size_t)c * rb; row0 += c; n -= c;
    }
    return 1;
}
/* What the tier's upload of a (then b: a DeltaNet's qkv ++ z) reads, when the loader left both
 * in the file and the backend takes a range of rows; NULL: the caller hands the rows whole */
static const QtRows *q36_gq_stream(Q36Rows *s, const QW *a, const QW *b, int fmt) {
#ifdef COLI_CUDA
    if (a->gq_gone != 2 || (b && b->gq_gone != 2) || !coli_cuda_tensor_upload_rows(NULL, NULL, 0, 0, 0, 0, 0, 0)) return NULL;
    const gguf_tensor *ta = gg_tensor(a->vk_name), *tb = b ? gg_tensor(b->vk_name) : NULL;
    if (!ta || ta->type != fmt - 100 || (b && (!tb || tb->type != fmt - 100 || b->I != a->I))) return NULL;
    const int rh = b ? 0 : q36_rope_heads(g_q36_gq_model, a->vk_name), align = rh ? a->O / rh : 1;
    const size_t rb = (size_t)gq_row_bytes(fmt - 100, a->I);
    if (!g_q36_stage) {
        const char *e = getenv("Q36_GGUF_STAGE_KB");
        g_q36_stage_cap = (size_t)(e && atol(e) > 0 ? atol(e) : 65536) << 10;
        if (!(g_q36_stage = malloc(g_q36_stage_cap))) return NULL;
        g_q36_stage_pinned = coli_cuda_host_register(g_q36_stage, g_q36_stage_cap);   /* the copies DMA */
    }
    if (rb * (size_t)align > g_q36_stage_cap) return NULL;   /* not one range fits */
    s->w[0] = a; s->w[1] = b; s->O0 = a->O;
    s->r = (QtRows){ q36_gq_file_rows, s, g_q36_stage, g_q36_stage_cap, rb, align };
    return &s->r;
#else
    (void)s; (void)a; (void)b; (void)fmt;
    return NULL;
#endif
}
/* After the tier's placement, or where none came: the matrices it did not take read now, as
 * load_tq would have at load; the staging buffer goes */
static void q36_gq_settle(void) {
    if (!g_q36_gq_defer) return;
    int n = 0; double bytes = 0;
    pthread_mutex_lock(&g_q36_gq_mx);
    for (int i = 0; i < g_q36_gq_nleft; i++) {
        QW *w = g_q36_gq_left[i];
        if (w->gq_gone != 2) continue;
        q36_gq_read(w);
        n++; bytes += (double)gq_row_bytes(w->gq_type, w->I) * w->O;
    }
    pthread_mutex_unlock(&g_q36_gq_mx);
    if (g_q36_stage)
        fprintf(stderr, "[gguf] the " COLI_GPU_W " tier's matrices went from the file to the device through a %zu MiB staging buffer (%s); "
                        "%d for the CPU read after them (%.2f GB)\n", g_q36_stage_cap >> 20, g_q36_stage_pinned ? "pinned" : "pageable",
                n, bytes / 1073741824.0);
    else if (n) fprintf(stderr, "[gguf] %d matrices for the CPU read after the placement (%.2f GB)\n", n, bytes / 1073741824.0);
#ifdef COLI_CUDA
    if (g_q36_stage_pinned) coli_cuda_host_unregister(g_q36_stage);
#endif
    free(g_q36_stage);
    g_q36_stage = NULL; g_q36_stage_pinned = 0;
    free(g_q36_gq_left); g_q36_gq_left = NULL; g_q36_gq_nleft = 0;
    g_q36_gq_defer = 0;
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
    if (!w->vk_name || w->vk_gone || w->vk_off || w->vk_imported || w->mapped || !(w->q || w->q4 || w->w || w->h)) return;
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
static float *l3v_load(Model *m, const char *hf, const char *gg, int64_t want);
/* a tower's matrix and its bias: the container's (model.visual.<stem>), or an mmproj's (<gg>, llama.cpp's names) */
static void q36_vis_linear(Model *m, Q38Linear *l, const char *stem, const char *gg, int out, int in) {
    char nm[256];
    if (g_mmproj_open) {
        snprintf(nm, sizeof nm, "%s.weight", gg); l->w = l3v_load(m, NULL, nm, (int64_t)out * in);
        snprintf(nm, sizeof nm, "%s.bias", gg);   l->b = gguf_find(&g_mmproj, nm) ? l3v_load(m, NULL, nm, out) : NULL;
    } else {
        snprintf(nm, sizeof nm, "model.visual.%s.weight", stem);
        l->w = load_t_n(m, nm, (int64_t)out * in);
        snprintf(nm, sizeof nm, "model.visual.%s.bias", stem);
        l->b = st_has(&m->S, nm) ? load_t_n(m, nm, out) : NULL;
    }
    l->out = out; l->in = in;
}
static void q36_vis_norm(Model *m, Q38Norm *n, const char *stem, const char *gg, int width) {
    char nm[256], g2[256];
    snprintf(nm, sizeof nm, "model.visual.%s.weight", stem); snprintf(g2, sizeof g2, "%s.weight", gg); n->w = l3v_load(m, nm, g2, width);
    snprintf(nm, sizeof nm, "model.visual.%s.bias", stem);   snprintf(g2, sizeof g2, "%s.bias", gg);   n->b = l3v_load(m, nm, g2, width);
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
    if (!g_mmproj_open && !st_has(&m->S, "model.visual.pos_embed.weight")) {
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
    if (g_mmproj_open) {   /* one [hidden, C, P, P] kernel a frame: proj[o][c][t][p] = frame t's [o][c][p] (as LFM3's mmproj) */
        const int PP = v->patch * v->patch, PD = v->in_ch * v->temporal * PP;
        float *pw = falloc((int64_t)v->hidden * PD);
        for (int t = 0; t < v->temporal; t++) {
            char nm[64];
            if (t) snprintf(nm, sizeof nm, "v.patch_embd.weight.%d", t); else snprintf(nm, sizeof nm, "v.patch_embd.weight");
            float *f = l3v_load(m, NULL, nm, (int64_t)v->hidden * v->in_ch * PP);
            for (int o = 0; o < v->hidden; o++)
                for (int ch = 0; ch < v->in_ch; ch++)
                    memcpy(pw + (size_t)o * PD + ((size_t)ch * v->temporal + t) * PP, f + ((size_t)o * v->in_ch + ch) * PP, PP * sizeof(float));
            free(f);
        }
        v->patch_embed.w = pw;
        v->patch_embed.b = gguf_find(&g_mmproj, "v.patch_embd.bias") ? l3v_load(m, NULL, "v.patch_embd.bias", v->hidden) : NULL;
        v->patch_embed.out = v->hidden; v->patch_embed.in = PD;
    } else q36_vis_linear(m, &v->patch_embed, "patch_embed.proj", NULL, v->hidden, v->in_ch * v->temporal * v->patch * v->patch);
    v->pos_embed = l3v_load(m, "model.visual.pos_embed.weight", "v.position_embd.weight", (int64_t)v->num_pos * v->hidden);
    v->blocks = calloc((size_t)v->depth, sizeof(Q38VBlock));
    if (!v->blocks) { fprintf(stderr, "OOM vision blocks\n"); exit(1); }
    for (int i = 0; i < v->depth; i++) {
        char stem[96], gg[64];
#define VB(field, fn, hf, ggs, ...) snprintf(stem, sizeof stem, "blocks.%d." hf, i); snprintf(gg, sizeof gg, "v.blk.%d." ggs, i); \
        fn(m, &v->blocks[i].field, stem, gg, __VA_ARGS__)
        VB(norm1, q36_vis_norm, "norm1", "ln1", v->hidden);
        VB(norm2, q36_vis_norm, "norm2", "ln2", v->hidden);
        VB(qkv, q36_vis_linear, "attn.qkv", "attn_qkv", 3 * v->hidden, v->hidden);
        VB(proj, q36_vis_linear, "attn.proj", "attn_out", v->hidden, v->hidden);
        VB(fc1, q36_vis_linear, "mlp.linear_fc1", "ffn_up", v->inter, v->hidden);
        VB(fc2, q36_vis_linear, "mlp.linear_fc2", "ffn_down", v->hidden, v->inter);
#undef VB
    }
    int wide = v->hidden * v->merge * v->merge;
    q36_vis_norm(m, &v->merger_norm, "merger.norm", "v.post_ln", v->hidden);
    q36_vis_linear(m, &v->merger_fc1, "merger.linear_fc1", "mm.0", wide, wide);
    q36_vis_linear(m, &v->merger_fc2, "merger.linear_fc2", "mm.2", v->out_hidden, wide);
    m->vis_ready = 1;
    fprintf(stderr, "[qwen36] vision tower%s: %d blocks, hidden %d, %d heads, patch %d, merge %d\n",
            g_mmproj_open ? " (mmproj)" : "", v->depth, v->hidden, v->heads, v->patch, v->merge);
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
/* The Qwen family's tower (Qwen3.5, 3.6, 3.8: q36_load_vision) from llama.cpp's mmproj
 * (projector qwen3vl_merger, unsloth's mmproj-*.gguf), its shape from clip.vision.*: the frames
 * the patch embedding has (v.patch_embd.weight.1: two), the positions the table has. Its rows
 * must be the model's width; a tower with deepstack mergers is another one. 0: text only. */
static int q36_mmproj_qwen(Cfg *c) {
    const gguf_ctx *g = &g_mmproj;
    for (int i = 0; i < g->n_tensors; i++)
        if (!strncmp(g->t[i].name, "v.deepstack", 11)) {
            fprintf(stderr, "[qwen36] mmproj: a tower with deepstack mergers, not this family's; text only\n");
            return 0;
        }
    int out = (int)gguf_get_int(g, "clip.vision.projection_dim", 0), hid = (int)gguf_get_int(g, "clip.vision.embedding_length", 0);
    const gguf_tensor *pe = gguf_find(g, "v.position_embd.weight");
    if (out != c->hidden || hid <= 0 || !pe) {
        fprintf(stderr, "[qwen36] mmproj: rows %d wide for a %d-wide model; text only\n", out, c->hidden);
        return 0;
    }
    c->vis_lfm3 = 0;
    c->vis_depth = (int)gguf_get_int(g, "clip.vision.block_count", 0);
    c->vis_hidden = hid;
    c->vis_inter = (int)gguf_get_int(g, "clip.vision.feed_forward_length", 0);
    c->vis_heads = (int)gguf_get_int(g, "clip.vision.attention.head_count", 0);
    c->vis_patch = (int)gguf_get_int(g, "clip.vision.patch_size", 16);
    c->vis_merge = (int)gguf_get_int(g, "clip.vision.spatial_merge_size", 2);
    c->vis_temporal = gguf_find(g, "v.patch_embd.weight.1") ? 2 : 1;
    c->vis_in_ch = 3;
    c->vis_out_hidden = out;
    c->vis_num_pos = (int)(gg_numel(pe) / hid);
    return c->vis_depth > 0;
}
/* an mmproj's shape (clip.vision.*) into the config: LFM3's tower, the layers with attention
 * those that carry attn_q; the Qwen family's (q36_mmproj_qwen). 0 when the file is not one. */
static int q36_mmproj_cfg(Cfg *c) {
    const gguf_ctx *g = &g_mmproj;
    const char *pt = gguf_get_str(g, "clip.vision.projector_type");
    if (!pt) pt = gguf_get_str(g, "clip.projector_type");
    if (pt && !strcmp(pt, "qwen3vl_merger")) return q36_mmproj_qwen(c);
    if (!pt || strcmp(pt, "lfm3vl")) { fprintf(stderr, "[qwen36] mmproj projector %s: not LFM3's or Qwen's, text only\n", pt ? pt : "(none)"); return 0; }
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
#ifdef COLI_CUDA
/* The Qwen tower's matrices on the CUDA card (q38v_device_linear): each uploaded for its call and freed
 * after it, so a picture takes the room of one matrix at a time (the largest of Qwen3.8-27B's tower,
 * its merger's, 85 MB), never the tier's; 0 where the card refuses, and the CPU computes it.
 * COLI_CUDA_VISION=0 keeps the tower on the CPU. */
static int q36_vis_device(float *out, const float *in, const Q38Linear *l, int rows) {
    return qt_vision_matmul(out, in, l->w, rows, l->in, l->out);
}
static int q36_vis_device_attention(float *att, const float *qkv, int n, int heads, int D, float scale) {
    return qt_vision_attention(att, qkv, n, heads, D, scale);
}
/* the blocks whole on the card (qt_vision_blocks): x crosses once each way, not every matrix */
static int q36_vis_device_blocks(float *x, const Q38Vision *v, int l0, int l1, int n, const float *cos_t, const float *sin_t) {
    const int count = l1 - l0;
    const float **mats = count > 0 ? (const float **)malloc((size_t)count * Q38V_BLOCK_MATS * sizeof *mats) : NULL;
    int ok = mats && q38v_block_mats(v, l0, l1, mats) &&
             qt_vision_blocks(x, n, v->heads, v->head_dim, v->inter, v->eps, cos_t, sin_t, mats, count);
    free(mats);
    return ok;
}
#endif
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
    const char *where = "the CPU";
#ifdef COLI_CUDA
    {
        const char *e = getenv("COLI_CUDA_VISION");
        q38v_device_linear = qt_ready() && !(e && *e == '0') ? q36_vis_device : NULL;
        q38v_device_attention = q38v_device_linear ? q36_vis_device_attention : NULL;
        q38v_device_blocks = q38v_device_linear ? q36_vis_device_blocks : NULL;
        if (q38v_device_linear) where = "the " COLI_GPU_CARD;
    }
#endif
    double tv = now_s();
    if (q38_vision_forward(&m->vis, patches, grid_h, grid_w, m->vis_rows) != tokens) { q36_vision_detach(m); return -1; }
    fprintf(stderr, "[qwen36] picture: %d x %d patches, %d rows, the tower %.2f s (its matrices on %s)\n",
            grid_h, grid_w, tokens, now_s() - tv, where);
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
/* prism.hadamard from the file's metadata (see g_hd_block): 0 when the file declares no rotation, 1 when it
 * does. Anything this engine does not implement refuses the file, as the format asks:
 * read without the rotation it would only give noise. */
static int q36_hd_open(const gguf_ctx *g) {
    if (!gguf_get(g, "prism.hadamard.version")) return 0;
    const int64_t ver = gguf_get_int(g, "prism.hadamard.version", 0), B = gguf_get_int(g, "prism.hadamard.block_size", 0);
    const char *tr = gguf_get_str(g, "prism.hadamard.transform"), *ax = gguf_get_str(g, "prism.hadamard.axis"),
               *sm = gguf_get_str(g, "prism.hadamard.sign_mode");
    const gguf_kv *wd = gguf_get(g, "prism.hadamard.sign_widths"), *sv = gguf_get(g, "prism.hadamard.sign_values"),
                  *wn = gguf_get(g, "prism.hadamard.weight_names"), *iv = gguf_get(g, "prism.hadamard.inverse_weight_names"),
                  *vg = gguf_get(g, "prism.hadamard.gdn_v_grouped");
    const gguf_kv *to = gguf_get(g, "prism.hadamard.tied_output");
    const int tied = to && to->v.u;
    if ((ver != 1 && ver != 2) || (ver == 2) != tied || (tied && gguf_find(g, "output.weight")) || B < 2 || (B & (B - 1)) || B > (1 << 16) || !tr || strcmp(tr, "normalized-sylvester-walsh-hadamard") ||
        !ax || strcmp(ax, "input-last-dimension") || !sm || strcmp(sm, "explicit") ||
        !wd || wd->type != GGUF_T_ARRAY || !wd->arr || !wd->n || wd->n > 8 || !sv || sv->type != GGUF_T_ARRAY || !sv->arr ||
        !wn || wn->type != GGUF_T_ARRAY || !wn->strs || (iv && (iv->type != GGUF_T_ARRAY || (iv->n && !iv->strs)))) {
        fprintf(stderr, "GGUF: a prism.hadamard rotation this engine does not implement (version %lld, block %lld, %s, %s, signs %s) -- refusing\n",
                (long long)ver, (long long)B, tr ? tr : "?", ax ? ax : "?", sm ? sm : "?");
        exit(1);
    }
    uint64_t at = 0;
    for (uint64_t k = 0; k < wd->n; k++) {
        const long n = q36_kv_arr_int(wd, k);
        if (n <= 0 || n % B || at + (uint64_t)n > sv->n) { fprintf(stderr, "GGUF: prism.hadamard sign width %ld does not fit its blocks or values -- refusing\n", n); exit(1); }
        float *sg = malloc((size_t)n * sizeof(float));
        if (!sg) { fprintf(stderr, "OOM prism.hadamard signs\n"); exit(1); }
        for (long i = 0; i < n; i++) {
            const long v = q36_kv_arr_int(sv, at + (uint64_t)i);
            if (v != 1 && v != -1) { fprintf(stderr, "GGUF: prism.hadamard sign %ld is not +1 or -1 -- refusing\n", v); exit(1); }
            sg[i] = (float)v;
        }
        g_hd_width[k] = (int)n; g_hd_sign[k] = sg; at += (uint64_t)n;
    }
    if (at != sv->n) { fprintf(stderr, "GGUF: prism.hadamard has %llu signs for widths of %llu -- refusing\n", (unsigned long long)sv->n, (unsigned long long)at); exit(1); }
    g_hd_n = (int)wd->n; g_hd_block = (int)B; g_hd_names = wn->strs; g_hd_names_n = wn->n;
    for (uint64_t k = 0; iv && k < iv->n; k++) {
        if (iv->strs[k] && !strcmp(iv->strs[k], "token_embd.weight")) { g_hd_embed = 1; continue; }
        fprintf(stderr, "GGUF: prism.hadamard inverse rotation of %s, which this engine does not implement -- refusing\n", iv->strs[k] ? iv->strs[k] : "?");
        exit(1);
    }
    g_hd_vgrouped = vg && vg->v.u;
    g_hd_tied = tied;
    if (tied && !g_hd_embed) { fprintf(stderr, "GGUF: prism.hadamard ties the head to an embedding it does not rotate -- refusing\n"); exit(1); }
    fprintf(stderr, "[gguf] prism.hadamard: %llu matrices in a rotated basis (blocks of %d, %d sign vectors%s%s%s); "
                    "the activations they read are rotated to match\n",
            (unsigned long long)g_hd_names_n, g_hd_block, g_hd_n, g_hd_embed ? ", the embedding's rows rotated back" : "",
            g_hd_vgrouped ? ", ssm_out's value heads grouped" : "", g_hd_tied ? ", the head tied to it" : "");
    return 1;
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
    g_gg_mtp_layer = n_mtp > 0 || g_gg_mtp_open ? c->n_layers : -1;   /* the head (Q36_MTP=1) reads blk.<n_layers>, here or in its own file */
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
    if (!lfm3 && !plain && g_mmproj_open && q36_mmproj_cfg(c)) {   /* Qwen3.5/3.6/3.8 and unsloth's mmproj */
        /* a picture's rows rotate by three positions (M-RoPE): the sections the GGUF names */
        snprintf(key, sizeof key, "%s.rope.dimension_sections", arch);
        const gguf_kv *rs = gguf_get(g, key);
        if (rs && rs->type == GGUF_T_ARRAY && rs->n >= 3 && (rs->atype == GGUF_T_I32 || rs->atype == GGUF_T_U32))
            for (int k = 0; k < 3; k++) c->mrope_section[k] = ((const int32_t *)rs->arr)[k];
        if (2 * (c->mrope_section[0] + c->mrope_section[1] + c->mrope_section[2]) != c->rotary_dim) {
            fprintf(stderr, "[gguf] an mmproj but no rope.dimension_sections covering %d rotary dimensions; text only\n", c->rotary_dim);
            c->vis_depth = 0;
        }
        const gguf_kv *tk = gguf_get(g, "tokenizer.ggml.tokens");
        for (uint64_t i = 0; tk && tk->type == GGUF_T_ARRAY && tk->atype == GGUF_T_STRING && i < tk->n; i++)
            if (tk->strs[i] && !strcmp(tk->strs[i], "<|image_pad|>")) { c->image_token = (int)i; break; }
        if (c->image_token < 0) { fprintf(stderr, "[gguf] an mmproj but no <|image_pad|> token; text only\n"); c->vis_depth = 0; }
    }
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

/* The experts' types held in their larger form (bit t, gq_r16_of_grown), decided in gguf_map_experts:
 * only when the cache holds every expert (the cache size automatic or at least the experts' count:
 * else they are read again, packed at every read and fewer would fit) and 88% of the RAM free, less
 * 4 GB, holds all of them with what their larger forms add; type by type in q36_codes_decide's
 * order. g_q36_exp_bytes: what they will take, which the dense decision leaves to them. */
static int q36_exp_grown_type(int t, int rows, int cols) {
    const int ht = gq_r16_of_grown(t);
    return ht >= 0 && t < 64 && ((g_q36_exp_codes >> t) & 1) && rows % 16 == 0 && cols % GQ_TYPES[t].blck == 0 ? ht : -1;
}
/* Layer x's experts as a slot holds them (q36_gq_held, or the larger form q36_exp_grown_type picks; the
 * Metal graph's kernels read the file's rows) and the slot size that needs. */
static void gguf_expert_held(Model *m, GqExp *x) {
    const int D = q36_eh(&m->c), I = m->c.inter;
    x->hg = q36_gq_held(x->tg, I, D); x->hu = q36_gq_held(x->tu, I, D); x->hd = q36_gq_held(x->td, D, I);
    int g; if ((g = q36_exp_grown_type(x->tg, I, D)) >= 0) x->hg = g;
    if ((g = q36_exp_grown_type(x->tu, I, D)) >= 0) x->hu = g;
    if ((g = q36_exp_grown_type(x->td, D, I)) >= 0) x->hd = g;
    if (QWEN_GRAPH(m)) { x->hg = x->tg; x->hu = x->tu; x->hd = x->td; }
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

/* q36_exp_codes_decide: the experts' larger forms, when they fit (g_q36_exp_codes above); then
 * every layer held again and the slot size taken anew. */
static void q36_exp_codes_decide(Model *m) {
#ifdef GQ_R16_ON
    const Cfg *c = &m->c;
    const char *e = getenv("Q36_IQ3S_CODES"), *i16 = getenv("Q36_ILV16");
    if ((e && *e == '0') || (i16 && !strcmp(i16, "0")) || gq_exact_mode() || QWEN_GRAPH(m)) return;
    if (g_q36_cap_arg > 0 && g_q36_cap_arg < c->n_experts) return;
    double file = 0, extra[64] = {0};
    for (int i = 0; i < c->n_layers; i++) {
        if (q36_dense_l(c, i)) continue;
        const GqExp *x = &m->gqx[i]; const int ft[3] = { x->tg, x->tu, x->td }; const int64_t fb[3] = { x->eb_g, x->eb_u, x->eb_d };
        for (int k = 0; k < 3; k++) {
            file += (double)fb[k] * c->n_experts;
            const int ht = gq_r16_of_grown(ft[k]);
            if (ht >= 0 && ft[k] < 64) extra[ft[k]] += (double)fb[k] * c->n_experts * (gq_r16_group_bytes(ht) / 16.0 - GQ_TYPES[ft[k]].bytes) / GQ_TYPES[ft[k]].bytes;
        }
    }
    const double avail = mem_available_gb() * 1e9, budget = avail * 0.88 - 4e9 - file;
    static const int rank[] = { GQ_IQ1_M, GQ_IQ1_S, GQ_IQ3_S, GQ_IQ2_S, GQ_IQ2_XS, GQ_IQ3_XXS, GQ_IQ2_XXS };
    long long mask = 0; double used = 0; char took[160] = "";
    for (size_t r = 0; r < sizeof rank / sizeof rank[0]; r++) {
        const int t = rank[r];
        if (extra[t] <= 0 || used + extra[t] > budget) continue;
        mask |= 1LL << t; used += extra[t];
        snprintf(took + strlen(took), sizeof took - strlen(took), "%s%s", *took ? " " : "", gq_type_name(t));
    }
    if (!mask) return;
    g_q36_exp_codes = mask; g_q36_exp_bytes = file + used;
    m->gqe_max = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (q36_dense_l(c, i)) continue;
        GqExp *x = &m->gqx[i];
        const int64_t tot = x->eb_g + x->eb_u + x->eb_d;
        if (tot > m->gqe_max) m->gqe_max = tot;
        gguf_expert_held(m, x);
    }
    fprintf(stderr, "[qwen36] experts %s held as codes and planes for the CPU: every expert fits in RAM, %.2f GB more "
                    "(Q36_IQ3S_CODES=0 keeps the file's rows)\n", took, used / 1e9);
#else
    (void)m;
#endif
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
            for (int k = 0; k < 3; k++)
                if (!gguf_file_type_ok((int)tt[3 * i + k])) {
                    fprintf(stderr, "colibri container: layer %d expert matrix %d: type %d (%s) is not one a file holds\n",
                            i, k, (int)tt[3 * i + k], gq_type_name((int)tt[3 * i + k]));
                    exit(1);
                }
            /* gate and up are [inter, eh], down [eh, inter]; each fits what the slot has left */
            int ok = x->packed && gguf_packed_tensor_ok(x->packed, ss[i]) && x->packed->ne[1] == c->n_experts &&
                     gguf_packed_matrix_ok(x->tg, q36_eh(c), c->inter, bb[3 * i], ss[i]) &&
                     gguf_packed_matrix_ok(x->tu, q36_eh(c), c->inter, bb[3 * i + 1], ss[i] - bb[3 * i]) &&
                     gguf_packed_matrix_ok(x->td, c->inter, q36_eh(c), bb[3 * i + 2], ss[i] - bb[3 * i] - bb[3 * i + 1]);
            if (!ok) { fprintf(stderr, "colibri container: layer %d expert tensor disagrees with its declared layout\n", i); exit(1); }
            int64_t tot = x->eb_g + x->eb_u + x->eb_d;
            if (tot > m->gqe_max) m->gqe_max = tot;
            gguf_expert_held(m, x);
        }
        for (int i = 0; i < c->n_layers; i++) if (!q36_dense_l(c, i)) gguf_expert_scales(m, i);
        q36_exp_codes_decide(m);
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
    q36_exp_codes_decide(m);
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

#ifdef QWEN36_METAL_GRAPH
/* GGUF mode: why the Metal graph's kernels cannot read the file, NULL when they can. They read the
 * dense matrices in place as the file's blocks of six types, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and
 * IQ4_XS (q36_gq_row_bytes), at even offsets (their f16 fields are read as halves), and a dense
 * matrix of floats (F32, F16 or BF16, as the published files keep the router) as the CPU engine
 * holds it, in F32; the routed experts in the six types. A tensor that is not there, or of another
 * shape, is the loader's to report. */
/* The model's own file carries the MTP head (mtp.*) or the vision tower and projector (v.*, mm.*):
 * Ollama's files do, the files the graph was measured on (unsloth's) do not. */
static int qwen_gguf_carries_heads(void) {
    for (int k = 0; k < g_gg.n_tensors; k++) {
        const char *n = g_gg.t[k].name;
        if (!strncmp(n, "mtp.", 4) || !strncmp(n, "v.", 2) || !strncmp(n, "mm.", 3)) return 1;
    }
    return 0;
}
static const char *qwen_gguf_graph_off(const Cfg *c, char *text, size_t cap) {
    static const char *const attn[] = {"attn_q", "attn_k", "attn_v", "attn_output"};
    static const char *const delta[] = {"attn_qkv", "attn_gate", "ssm_out"};
    static const char *const ffn[] = {"ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                                      "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    const char *layout = gguf_get_str(&g_gg, "colibri.layout");
    const int packed = layout && !strcmp(layout, "expert-packed-v1");
    char name[96];
    int type = 0, experts = 0;
    for (int i = -1; i < c->n_layers; i++) {   /* the head, then each layer */
        int own = i < 0 ? 0 : c->is_attn[i] ? 4 : 3, n = i < 0 ? 1 : own + 7;
        for (int k = 0; k < n; k++) {
            experts = i >= 0 && k - own >= 4;
            const char *part = i < 0 ? NULL : k < own ? (c->is_attn[i] ? attn : delta)[k] : ffn[k - own];
            if (part) snprintf(name, sizeof name, "blk.%d.%s.weight", i, part);
            else snprintf(name, sizeof name, "%s", gguf_find(&g_gg, "output.weight") ? "output.weight"
                                                                                     : "token_embd.weight");   /* tied */
            const gguf_tensor *t = experts && packed ? NULL : gguf_find(&g_gg, name);   /* packed: below */
            int floats = t && (t->type == GQ_F32 || t->type == GQ_F16 || t->type == GQ_BF16);
            if (!t || t->ne[0] > INT_MAX || (floats && !experts)) continue;
            if (!q36_gq_row_bytes(type = t->type, (int)t->ne[0])) goto refused;
            if (!experts && t->off % 2) {
                snprintf(text, cap, "%s lies at an odd offset of the file", name);
                return text;
            }
        }
    }
    const gguf_kv *types = packed ? gguf_get(&g_gg, "colibri.expert_types") : NULL;   /* checked by the loader */
    if (types && types->type == GGUF_T_ARRAY && types->atype == GGUF_T_U32 && types->n == (uint64_t)3 * c->n_layers)
        for (int i = 0; i < 3 * c->n_layers; i++)
            if (!q36_gq_row_bytes(type = (int)((const uint32_t *)types->arr)[i], i % 3 == 2 ? c->inter : c->hidden)) {
                snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", i / 3,
                         (const char *[]){"gate", "up", "down"}[i % 3]);
                experts = 1;
                goto refused;
            }
    return NULL;
refused:
    snprintf(text, cap, "%s is %s, a type its kernels do not read (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS%s)", name,
             gq_type_name(type), experts ? "" : ", and floats in a dense matrix");
    return text;
}

/* Whether the Metal graph runs this model: the INT8 dense trunk and the packed INT4 experts
 * with groups of 64, or a GGUF's blocks (qwen_gguf_graph_off), the geometry of its kernels and
 * a GPU that runs them. Otherwise the CPU engine runs it, and one line says why. */
static int qwen_graph_eligible(Model *m) {
    const Cfg *c = &m->c;
    const char *qpack = getenv("QWEN36_QPACK"), *why = NULL;
    char text[200], gguf[300];
    if (!g_gguf && (!dense_i8_on() || dense_bits() != 8))
        why = "the dense weights are not INT8 (COLI_DENSE_I8=0 or COLI_DENSE_BITS)";
    else if (!g_gguf && getenv("COLI_KEEP_F32")) why = "COLI_KEEP_F32 keeps the f32 dense weights";
    else if (qpack && *qpack) why = "a qpack container (QWEN36_QPACK)";
    else if (q36_waligned()) why = "COLI_VULKAN=1 runs the Vulkan dense chain";
    else if (g_q36_mux_slots > 1 && (g_q36_mux_slots > 6 || !getenv("COLIBRI_QWEN_BATCH") || strcmp(getenv("COLIBRI_QWEN_BATCH"),"1"))) {
        snprintf(text, sizeof text, "KV_SLOTS=%d (the graph keeps one conversation's state on the GPU)", g_q36_mux_slots);
        why = text;
    } else if (g_cache_route) why = "CACHE_ROUTE=1 (cache-aware routing is the CPU engine's)";
    else if (c->n_experts < 1) why = "a dense model, with no routed experts";
    else if (c->shared_inter < 1) why = "a model without a shared expert";
    else if (c->router_sigmoid || c->attn_sinks || c->window || c->dense_inter || c->muse)
        why = "sigmoid routing, attention sinks, a sliding window or dense layers (Flint and Muse Spark are the "
              "CPU engine's)";
    else if (c->topk < 1 || c->topk > 8 || c->n_experts > 256 || c->head_dim > 256 || c->dn_kdim > 128 ||
             c->hidden % 64 || c->inter % 64)
        why = "a geometry outside the graph's kernels (top-k<=8, experts<=256, head_dim<=256, DeltaNet key "
              "dim<=128, hidden and expert sizes multiples of 64)";
    else if (c->lfm3) why = "LFM3 (its convolution layers are the CPU engine's)";
    else if (g_gguf && qwen_gguf_carries_heads())
        why = "a GGUF with its MTP head or vision tower in the model's file (Ollama's), which the graph has not been run on";
    else if (g_tok_exact)   /* main sets it before model_init exactly when the snapshot has a Clef head */
        why = "a Clef decision head (DECIDE reads every position's hidden state, the graph returns the last one)";
    else if (g_gguf) why = qwen_gguf_graph_off(c, gguf, sizeof gguf);
    else {
        g_xf_quiet = 1; int packed = xf_mode(m); g_xf_quiet = 0;
        size_t bytes = (size_t)3 * c->hidden * c->inter / 2;
        for (int l = 0; packed && l < c->n_layers; l++) for (int e = 0; packed && e < c->n_experts; e++) {
            char name[256]; snprintf(name, sizeof name, "model.layers.%d.mlp.experts.%d.merged_weight", m->active_of[l], e);
            const st_tensor *t = st_find(&m->S, name);
            packed = t && t->nbytes == (int64_t)bytes;
        }
        if (!packed) why = "the routed experts are not all packed INT4 with groups of 64 (or QWEN_EXPERT_KERNEL=0)";
    }
    if (!why) {
        const char *device = q36_gpu_default_device_name();
        if (!*device) why = "no Metal device";
        else if (!q36_gpu_completes(5.0)) why = "the Metal device does not finish work (as the Apple Paravirtual device of "
                                                "GitHub's macOS runners)";
        else if (!q36_gpu_init()) why = "the Metal device cannot run the graph's kernels";
    }
    if (why) fprintf(stderr, "[qwen36-metal] the Metal graph is off: %s; the CPU engine runs the model\n", why);
    return !why;
}
#endif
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
        if (g_mmproj_open && !m->c.lfm3 && !q36_mmproj_qwen(&m->c)) m->c.vis_depth = 0;   /* Q36_MMPROJ */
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
    int full_model = load_boundaries && allocate_state && layer_begin == 0 && layer_end == c->n_layers;
    /* Phase 2: the converter stores EVERY layer (Gated-Attention + Gated DeltaNet)
     * under its OWN original index model.layers.{i}. So active_of is the identity
     * map; experts and dense weights are read from model.layers.{i} for all i. */
    m->active_of = malloc((size_t)c->n_layers * sizeof(int));
    for (int i = 0; i < c->n_layers; i++) m->active_of[i] = i;
#ifdef QWEN36_METAL_GRAPH
    /* A Metal engine build runs the forward on the GPU (qwen36_graph.h) where the
     * graph can (qwen_graph_eligible); COLI_METAL=0 keeps the CPU engine. */
    const char *metal_option = getenv("COLI_METAL");
    if (full_model && (!metal_option || atoi(metal_option))) m->metal_graph = qwen_graph_eligible(m);
    if (m->metal_graph && g_gguf_dry) {   /* GGUF_CHECK: a header, checked by the CPU engine's loader */
        fprintf(stderr, "[qwen36-metal] GGUF_CHECK: the Metal graph would run this model\n");
        m->metal_graph = 0;
    }
    if (m->metal_graph && g_gguf && !qwen_gguf_map()) {
        fprintf(stderr, "[qwen36-metal] the Metal graph is off: the GGUF file cannot be mapped (%s); the CPU engine "
                        "runs the model\n", strerror(errno));
        m->metal_graph = 0;
    }
#endif
    qwen_dense_file_open(m, snap, full_model);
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
            int in_place = 0;
#ifdef QWEN36_METAL_GRAPH
            /* the Metal graph maps the file: the rows are read from it in place (540 MB on the 35B) */
            if ((in_place = QWEN_GRAPH(m) && g_gg_map)) m->embed_gq = (uint8_t *)g_gg_map[et->file] + et->off;
#endif
            if (!in_place) m->embed_gq = malloc((size_t)et->nbytes);
            if (!m->embed_gq || et->ne[0] != c->hidden || et->ne[1] != c->vocab ||
                (!in_place && gguf_read(&g_gg, et, m->embed_gq, 0, et->nbytes))) {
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
        if (!QWEN_GRAPH(m)) q36_load_vision(m);
        else if (c->vis_depth)   /* the Metal graph takes no images */
            fprintf(stderr, "[qwen36-metal] the vision tower is not loaded: the Metal graph takes no images "
                            "(COLI_METAL=0 runs the CPU engine, which does)\n");
    }
    m->L = calloc((size_t)c->n_layers, sizeof(Layer));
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
    if (quantize_dense && m->dense_file.base && qwen_dense_verify_on() && g_dense_verified != qcount) {
        fprintf(stderr, "[qwen-dense] QWEN_DENSE_CACHE_VERIFY: %d matrices quantized, %d compared with canonical.qc\n", qcount, g_dense_verified);
        exit(1);
    }
    if (quantize_dense && m->dense_file.base && qwen_dense_verify_on())
        fprintf(stderr, "[dense-i8] %d matrices quantized during load, %.1f GB f32 freed; QWEN_DENSE_CACHE_VERIFY: %d of them compared with canonical.qc, rows and scales identical\n",
                qcount, qfreed/1073741824.0, g_dense_verified);
    else if (quantize_dense && m->dense_file.base)
        fprintf(stderr, "[dense-i8] %d matrices read from canonical.qc, no f32 copies\n", qcount);
    else if (quantize_dense)
        fprintf(stderr, "[dense-i8] %d matrices %s during load, %.1f GB f32 freed\n", qcount,
                dense_bits() == 16 ? "kept in f16" : "quantized", qfreed/1073741824.0);
    if (g_gguf) {
        if (c->n_experts > 0) gguf_map_experts(m);
        if (load_boundaries && gguf_report_unused(c) && !g_gguf_dry && !getenv("GGUF_IGNORE_UNUSED")) {
            fprintf(stderr, "refusing: running without them would compute a different model (GGUF_IGNORE_UNUSED=1 to run anyway)\n"); exit(1);
        }
    }
    /* The CPU engine copied every matrix the file held: closed before the RAM
     * sizes the cache. The Metal graph reads it in place and keeps it. */
    if (!QWEN_GRAPH(m)) qdf_close(&m->dense_file);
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
        for (int i = 0; i < g_q36_gq_nleft; i++)   /* left in the file (q36_gq_settle): counted as read, as before */
            resident += (double)gq_row_bytes(g_q36_gq_left[i]->gq_type, g_q36_gq_left[i]->I) * g_q36_gq_left[i]->O / 1073741824.0;
        double avail = mem_available_gb();
        const char *ram_env = getenv("RAM_GB");
        double ram_override = ram_env ? atof(ram_env) : 0.0;
        int n_active = layer_end - layer_begin;
        double slot_gb = 0.0, budget_gb = 0.0;
        cap = qwen36_cap_for_ram(resident, avail, ram_override,
                                  q36_eh(c), c->inter, c->n_experts, n_active,
                                  xf_mode(m), &slot_gb, &budget_gb);
        if (!QWEN_GRAPH(m))   /* the Metal graph has one cache of its own (QWEN_EXPERT_CACHE_BYTES) */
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
        if (QWEN_GRAPH(m)) continue;   /* the graph keeps its state on the GPU */
        m->DN_rec[i]  = calloc(q36_rec_cells(c), sizeof(float));
        m->DN_conv[i] = calloc((size_t)c->dn_conv_dim * (c->dn_convk - 1), sizeof(float));
    }
    m->freq = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint32_t));
    m->hot_pinned = 0; m->freq_token_count = 0;
    m->hot_n         = getenv("HOT")    ? atoi(getenv("HOT"))    : 0;
    m->warmup_tokens = getenv("WARMUP") ? atoi(getenv("WARMUP")) : 5;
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

#ifdef QWEN36_METAL_GRAPH
static int qwen_global_cache_init(Model *m);
static void qwen_expert_file_open(Model *m, const char *snap);
static void qwen_in_place_open(Model *m);
static int qwen_slot_storage(Model *m, Slot *s);
static void qwen_prefetch_open(Model *m);
#endif
#ifdef QWEN36_METAL_GRAPH
static int64_t scale_count_gu(const Cfg *c);
static int64_t scale_count_d(const Cfg *c);
/* The MTP head, when the container carries it (tools/convert_qwen36.py writes it as
 * model-mtp.safetensors, and --mtp-only adds it to a container converted before):
 * the checkpoint's mtp.* tensors, f16 dense weights and routed experts in the
 * container's int4 layout. Its dense matrices are quantized to INT8 here, as the
 * model's are without canonical.qc; its experts load into the expert cache as layer
 * c.n_layers (load_expert_merged). On by default with the Metal graph (speculative
 * decoding, q36_spec_step); QWEN36_MTP=0 turns it off. The other engines' head
 * (qwen36_mtp.h, Q36_MTP=1) is not loaded beside it. */
/* One dense matrix of the head, [O][I], to INT8 as qw_quantize makes it (a scale per
 * row: its largest magnitude over 127), read 256 rows at a time: freed float copies of
 * whole matrices stayed in the process's footprint (110 MiB of it after loading the 35B
 * model's head). A tensor that is not f16, bf16 or f32 goes through load_t_n. */
static void qwen_mtp_dense(Model *m, const char *name, int I, int O, QW *out) {
    char rn[QW_DENSE_NAME_MAX];
    const char *nm = dense_resolve(m, name, rn, sizeof rn);
    st_tensor *t = st_find(&m->S, nm);
    int64_t want = (int64_t)I * O;
    if (!t || t->dtype > 2) {
        float *p = load_t_n(m, name, want);
        qw_quantize(p, I, O, "mtp", out);
        free(p);
        return;
    }
    int esz = st_dtype_esz(t->dtype), rows = 256;
    if (t->numel != want || t->nbytes != want * esz) {
        fprintf(stderr, "%s: %lld elements (%lld bytes), config implies %lld -- refusing\n", nm,
                (long long)t->numel, (long long)t->nbytes, (long long)want);
        exit(1);
    }
    int8_t *q = q36_walloc((size_t)want);
    float *sc = malloc((size_t)O * sizeof(float)), *w = malloc((size_t)rows * I * sizeof(float));
    void *raw = malloc((size_t)rows * I * esz);
    if (!q || !sc || !w || !raw) { fprintf(stderr, "OOM reading %s\n", nm); exit(1); }
    for (int o0 = 0; o0 < O; o0 += rows) {
        int n = O - o0 < rows ? O - o0 : rows;
        int64_t k = (int64_t)n * I;
        st_pread_full(t->fd, raw, k * esz, t->off + (int64_t)o0 * I * esz, "pread data");
        if (t->dtype == 2) memcpy(w, raw, (size_t)k * sizeof(float));
        else if (t->dtype == 0) bf16_to_f32_bulk((const uint16_t *)raw, w, k);
        else f16_to_f32_bulk((const uint16_t *)raw, w, k);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < n; r++) {
            const float *x = w + (int64_t)r * I; float am = 0.f;
            for (int i = 0; i < I; i++) { float a = fabsf(x[i]); if (a > am) am = a; }
            float s = am > 1e-12f ? am/127.f : 1.f; sc[o0 + r] = s; float inv = 1.f/s;
            int8_t *d = q + (int64_t)(o0 + r) * I;
            for (int i = 0; i < I; i++) { int v = (int)lrintf(x[i]*inv); if (v>127) v=127; if (v<-127) v=-127; d[i] = (int8_t)v; }
        }
    }
    free(raw);
    free(w);
    out->q = q; out->sc = sc; out->I = I; out->O = O;
    out->q4 = NULL; out->sg = NULL; out->ng = 0;
}
static void qwen36_graph_mtp_load(Model *m) {
    const char *v = getenv("QWEN36_MTP");
    Cfg *c = &m->c;
    if (v && *v && strcmp(v, "0") && strcmp(v, "1"))
        fprintf(stderr, "[qwen36-mtp] QWEN36_MTP=%s ignored: 0 turns the head off, 1 (the default) on\n", v);
    if (v && !strcmp(v, "0")) return;
    if (g_gguf) {   /* the head comes from model-mtp.safetensors (tools/convert_qwen36.py), beside our own format */
        char key[96];
        const char *arch = gguf_get_str(&g_gg, "general.architecture");
        snprintf(key, sizeof key, "%s.nextn_predict_layers", arch ? arch : "?");
        if ((v && !strcmp(v, "1")) || gguf_get_int(&g_gg, key, 0) > 0)
            fprintf(stderr, "[qwen36-mtp] no drafts: the graph reads no MTP head from a GGUF model\n");
        return;
    }
    if (!st_find(&m->S, "mtp.fc.weight")) {
        if (v && !strcmp(v, "1"))
            fprintf(stderr, "[qwen36-mtp] QWEN36_MTP=1 ignored: the container has no MTP head (tools/convert_qwen36.py "
                            "writes it, model-mtp.safetensors)\n");
        return;
    }
    if (!c->n_experts || c->shared_inter <= 0) {
        fprintf(stderr, "[qwen36-mtp] an MTP head needs a model with routed and shared experts; drafting off\n");
        return;
    }
    int H = c->hidden, q_out = c->q_heads * c->q_head_dim, kv_out = c->kv_heads * c->k_head_dim;
    int64_t packed = (int64_t)3 * c->hidden * c->inter / 2, scales = 2 * scale_count_gu(c) + scale_count_d(c);
    for (int e = 0; e < c->n_experts; e++) {
        char nm[160], qs[160];
        snprintf(nm, sizeof nm, "mtp.layers.0.mlp.experts.%d.merged_weight", e);
        snprintf(qs, sizeof qs, "mtp.layers.0.mlp.experts.%d.qs", e);
        st_tensor *tw = st_find(&m->S, nm), *ts = st_find(&m->S, qs);
        if (!tw || tw->nbytes != packed || !ts || ts->numel != scales) {
            fprintf(stderr, "[qwen36-mtp] %s: missing or not int4 gs=%d like the model's experts -- refusing "
                            "(QWEN36_MTP=0 runs without the head)\n", nm, c->expert_gs);
            exit(1);
        }
    }
    Layer *l = &m->mtp_L;
    m->mtp_norm_emb = load_norm_n(m, "mtp.pre_fc_norm_embedding.weight", H);
    m->mtp_norm_hid = load_norm_n(m, "mtp.pre_fc_norm_hidden.weight", H);
    m->mtp_norm = load_norm_n(m, "mtp.norm.weight", H);
    l->in_ln = load_norm_n(m, "mtp.layers.0.input_layernorm.weight", H);
    l->post_ln = load_norm_n(m, "mtp.layers.0.post_attention_layernorm.weight", H);
    l->qn = load_norm_n(m, "mtp.layers.0.self_attn.q_norm.weight", c->head_dim);
    l->kn = load_norm_n(m, "mtp.layers.0.self_attn.k_norm.weight", c->head_dim);
    qwen_mtp_dense(m, "mtp.fc.weight", 2 * H, H, &m->mtp_fc);
    qwen_mtp_dense(m, "mtp.layers.0.self_attn.q_proj.weight", H, q_out, &l->q);
    qwen_mtp_dense(m, "mtp.layers.0.self_attn.k_proj.weight", H, kv_out, &l->k);
    qwen_mtp_dense(m, "mtp.layers.0.self_attn.v_proj.weight", H, kv_out, &l->v);
    qwen_mtp_dense(m, "mtp.layers.0.self_attn.o_proj.weight", c->o_in, H, &l->o);
    qwen_mtp_dense(m, "mtp.layers.0.mlp.gate.weight", H, c->n_experts, &l->gate);
    qwen_mtp_dense(m, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", H, c->shared_inter, &l->sh_g);
    qwen_mtp_dense(m, "mtp.layers.0.mlp.shared_expert.up_proj.weight", H, c->shared_inter, &l->sh_u);
    qwen_mtp_dense(m, "mtp.layers.0.mlp.shared_expert.down_proj.weight", c->shared_inter, H, &l->sh_d);
    l->sh_gate = load_t_n(m, "mtp.layers.0.mlp.shared_expert_gate.weight", H);
    /* the head's layer is an attention layer: is_attn grows by its entry */
    uint8_t *attn = realloc(c->is_attn, (size_t)c->n_layers + 1);
    if (!attn) { fprintf(stderr, "OOM\n"); exit(1); }
    c->is_attn = attn;
    c->is_attn[c->n_layers] = 1;
    m->mtp = 1;
    fprintf(stderr, "[qwen36-mtp] the MTP head drafts (speculative decoding; QWEN36_MTP=0 turns it off)\n");
}

/* One routed expert of the MTP head into a slot: int4 pairs repacked planar, f32 scales. */
static void qwen36_graph_mtp_expert(Model *m, int eid, Slot *s) {
    Cfg *c = &m->c;
    char nm[160], qs[160];
    snprintf(nm, sizeof nm, "mtp.layers.0.mlp.experts.%d.merged_weight", eid);
    snprintf(qs, sizeof qs, "mtp.layers.0.mlp.experts.%d.qs", eid);
    int64_t ng = (int64_t)c->inter * c->hidden, gp = ng / 2, bytes = 3 * ng / 2;
    const int64_t nsc = 2 * scale_count_gu(c) + scale_count_d(c);   /* the slot's scales (slot_alloc) */
    /* the packed int4 form only, as qwen36_mtp.h checks the CPU's: the slot holds that many bytes
     * and scales, and the file says what it holds */
    st_tensor *t = st_find(&m->S, nm);
    if (!t || t->nbytes != bytes || st_numel(&m->S, qs) != nsc || q36_eh(c) != c->hidden || !s->gs) {
        fprintf(stderr, "[qwen36-mtp] %s: not a packed int4 expert of %lld bytes with %lld scales\n",
                nm, (long long)bytes, (long long)nsc);
        exit(1);
    }
    uint8_t *raw = malloc((size_t)bytes);
    if (!raw || !s->pw) { fprintf(stderr, "OOM reading %s\n", nm); exit(1); }
    st_read_raw_cap(&m->S, nm, raw, bytes, 1);
    xf_repack_pairs_signed(s->pw, raw, c->inter, c->hidden);
    xf_repack_pairs_signed(s->pw + gp, raw + gp, c->inter, c->hidden);
    xf_repack_pairs_signed(s->pw + 2 * gp, raw + 2 * gp, c->hidden, c->inter);
    free(raw);
    st_read_f32_cap(&m->S, qs, s->gs, nsc, 0);
    s->is_int4 = 1;
}
#endif

static void model_init(Model *m, const char *snap, int cap, int bits) {
    model_init_range(m, snap, cap, bits, 0, 0, 1, 1);
#ifdef QWEN36_METAL_GRAPH
    if (m->metal_graph) {
        double built = now_s();
        /* The graph's expert cache: QWEN_EXPERT_CACHE_BYTES, else a sixteenth
         * of the RAM (512 MiB on 8 GB). Every token needs every non-expert
         * weight too; a larger cache helps only while the rest still fits. */
        const char *budget = getenv("QWEN_EXPERT_CACHE_BYTES");
        if (budget && *budget) {
            char *end = NULL; errno = 0; unsigned long long bytes = strtoull(budget, &end, 10);
            if (errno || !end || *end || *budget < '0' || *budget > '9' || !bytes || bytes > SIZE_MAX) {
                fprintf(stderr, "[qwen-cache] QWEN_EXPERT_CACHE_BYTES must be a positive number of bytes\n"); exit(1);
            }
            m->global_cache_budget = (size_t)bytes;
        } else {
            uint64_t ram = 0; size_t len = sizeof(ram);
            if (sysctlbyname("hw.memsize", &ram, &len, NULL, 0) || !ram) ram = (uint64_t)8 << 30;
            m->global_cache_budget = (size_t)(ram / 16);
        }
        qwen_expert_file_open(m, snap);
        if (g_q36_mux_slots == 1) qwen36_graph_mtp_load(m);
        qwen_in_place_open(m);
        if (!qwen_global_cache_init(m) || !qg_create(m)) exit(1);
        qwen_prefetch_open(m);
        m->dense_load_s += now_s() - built;
    }
#endif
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

/* A slot's packed int4 (the CUDA tier's source): one block, u4 and d4 inside it. */
static void slot_free_i4(Slot *s) { free(s->g4); s->g4 = s->u4 = s->d4 = NULL; }
static void slot_ensure_allocated(Model *m, Slot *s) {
    if (s->g || s->pw || s->gqe) return;
    Cfg *c = &m->c;
    if (g_gguf) {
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

/* Whether an expert's bytes are dropped from the page cache once read (st_read_raw's drop). 1, the default:
 * the cache does not hold a second copy of what the slot keeps, and every start reads the experts from the
 * drive again (qwen36-35b-a3b on a Max 1100 host: 16 GB at 4.4 GB/s, 3.65 s of a 3.8 s warm start, start
 * after start). COLI_EXPERT_PAGECACHE=1 leaves them in the cache: a restart takes them from memory, for
 * that much reclaimable page cache. */
static int q36_expert_drop(void) {
    static int drop = -1;
    if (drop < 0) {
        const char *e = getenv("COLI_EXPERT_PAGECACHE");
        int keep = e && *e == '1';
#if defined(COLI_SYCL) && defined(COLI_CUDA)
        /* unset, on the card: the platform's measured default (kept on Data Center GPU Max cards); a CPU run never
         * asks the backend (it would start the device runtime for nothing) */
        { const char *cu = getenv("COLI_CUDA");
          if (!(e && *e) && cu && cu[0] == '1' && !cu[1] && coli_cuda_tuned_default("COLI_EXPERT_PAGECACHE", 0) == 1) keep = 1; }
#endif
        drop = !keep;
    }
    return drop;
}
#ifdef QWEN36_METAL_GRAPH
/* One experts.qc record straight into a Metal slot, which holds the weights
 * and then the scales in the same order. */
static int qwen_planar_record(Model *m, int layer, int eid, Slot *s, char *error, size_t cap) {
    const QefHeader *h = &m->expert_file.h;
    int contiguous = m->expert_file.opened && s->gpu && s->pw && s->pw == q36_tensor_data(s->gpu) &&
        q36_tensor_bytes(s->gpu) >= qef_payload_bytes(h) &&
        (const unsigned char *)s->gs == s->pw + (size_t)h->packed_bytes &&
        s->us == s->gs + (size_t)(h->scale_count / 3) &&
        s->ds == s->gs + (size_t)(2 * (h->scale_count / 3));
    if (!contiguous) {
        if (error && cap) snprintf(error, cap, "cache slot is not contiguous Metal storage");
        return 0;
    }
    return qef_read(&m->expert_file, (uint32_t)layer, (uint32_t)eid,
                    s->pw, q36_tensor_bytes(s->gpu), error, cap);
}

/* The routed experts read in place (QWEN36_EXPERTS_IN_PLACE, on unless 0): the GPU reads an expert from the
 * file's pages, in windows over the mapping made on the expert's first read and kept (a GGUF's three
 * matrices, experts.qc's record), so a cache slot holds no bytes: a load only reads the pages the system's
 * file cache does not hold, and an expert it holds costs no copy. One window an expert, since the GPU makes
 * a window resident whole. A GGUF whose experts are held interleaved for the CPU, and experts.qc with its
 * scales as codes, are copied into the slots as before. */
static q36_tensor **g_xp;            /* per key, g_xp_parts windows; NULL until the expert is first read */
static int g_xp_parts;               /* 3 (a GGUF: gate, up, down) or 1 (experts.qc's record) */
static q36_map **g_xp_map;           /* per GGUF part, or experts.qc */
static int g_xp_maps;
static const uint8_t *g_xq_base;     /* experts.qc mapped */
static size_t g_xq_bytes;
static size_t g_xp_keys;
static unsigned long long g_xp_cold, g_xp_warm;   /* loads that read pages from the disk, that found them all */
static int g_xp_bounded;   /* 2: an expert's windows released when its slot takes another (as many as the slots) */

/* Whether every page of [p, p + bytes) is in memory (mincore); a range too long to ask counts as out. */
static int qwen_pages_in(const uint8_t *p, size_t bytes) {
    size_t page = (size_t)getpagesize();
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(page - 1), e = ((uintptr_t)p + bytes + page - 1) & ~(uintptr_t)(page - 1);
    char vec[1024];
    size_t n = (e - a) / page;
    if (!bytes || n > sizeof vec || mincore((void *)a, e - a, vec)) return 0;
    for (size_t i = 0; i < n; i++) if (!(vec[i] & 1)) return 0;
    return 1;
}

static void qwen_in_place_report(void) {
    size_t made = 0;
    for (size_t i = 0; g_xp && i < g_xp_keys * (size_t)g_xp_parts; i++) made += g_xp[i] != NULL;
    fprintf(stderr, "[qwen-experts] read in place: %llu loads found the expert's pages in memory, %llu read them "
                    "from the disk; %zu windows over the file\n", g_xp_warm, g_xp_cold, made);
}

static void qwen_in_place_open(Model *m) {
    const char *env = getenv("QWEN36_EXPERTS_IN_PLACE"), *why = NULL;
    if (env && !strcmp(env, "0")) return;
    if (g_gguf) {
        if (!g_gg_map) why = "the GGUF is not mapped";
        for (int l = 0; !why && l < m->c.n_layers; l++)
            if (gguf_expert_ilv(&m->gqx[l])) why = "its experts are held interleaved by 16 for the CPU";
        g_xp_parts = 3; g_xp_maps = g_gg.n_files;
    } else if (m->expert_file.opened) {
        const QefHeader *h = &m->expert_file.h;
        struct stat st;
        if (h->layout == QEF_LAYOUT_CODES) why = "experts.qc keeps its scales as codes, which a read turns into floats";
        else if (fstat(m->expert_file.fd, &st) || st.st_size <= 0) why = strerror(errno);
        else {
            void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, m->expert_file.fd, 0);
            if (base == MAP_FAILED) why = strerror(errno);
            else { g_xq_base = base; g_xq_bytes = (size_t)st.st_size; }
        }
        g_xp_parts = 1; g_xp_maps = 1;
    } else return;   /* the experts come from the checkpoint's tensors */
    g_xp_keys = (size_t)m->c.n_layers * (size_t)m->c.n_experts;
    if (!why && !(g_xp_map = calloc((size_t)g_xp_maps, sizeof *g_xp_map))) why = "out of memory";
    for (int p = 0; !why && p < g_xp_maps; p++)
        if (!(g_xp_map[p] = g_gguf ? q36_map_new(g_gg_map[p], g_gg_map_bytes[p]) : q36_map_new(g_xq_base, g_xq_bytes)))
            why = "the device cannot see the file's pages";
    if (!why && !(g_xp = calloc(g_xp_keys * (size_t)g_xp_parts, sizeof *g_xp))) why = "out of memory";
    if (why) {
        for (int p = 0; g_xp_map && p < g_xp_maps; p++) q36_map_free(g_xp_map[p]);
        free(g_xp_map); g_xp_map = NULL;
        if (g_xq_base) munmap((void *)g_xq_base, g_xq_bytes);
        g_xq_base = NULL; g_xp = NULL;
        fprintf(stderr, "[qwen-experts] the experts are copied into the cache's slots: %s\n", why);
        return;
    }
    g_xp_bounded = env && !strcmp(env, "2");
    atexit(qwen_in_place_report);
    fprintf(stderr, "[qwen-experts] the GPU reads the routed experts in place, from the file's pages; a cache slot "
                    "holds none of their bytes (QWEN36_EXPERTS_IN_PLACE=0 copies them)\n");
}

/* An expert read in place: the pages the file cache does not hold read from the disk (into a buffer of the
 * thread's, which leaves them in the cache), its windows made once, the slot pointing at them. */
static void qwen_expert_in_place(Model *m, int layer, int eid, Slot *s) {
    static _Thread_local uint8_t *buf; static _Thread_local size_t cap;
    size_t key = (size_t)layer * (size_t)m->c.n_experts + (size_t)eid;
    q36_tensor **w = g_xp + (size_t)g_xp_parts * key;
    int cold = 0;
    if (g_xp_bounded && s->xkey && (size_t)(s->xkey - 1) != key) {   /* the GPU is done with the slot's last expert */
        q36_tensor **old = g_xp + (size_t)g_xp_parts * (size_t)(s->xkey - 1);
        for (int k = 0; k < g_xp_parts; k++) { q36_tensor_free(old[k]); old[k] = NULL; }
    }
    s->xkey = (int)key + 1;
    for (int k = 0; k < g_xp_parts; k++) {
        const gguf_tensor *t = NULL;
        int file = 0;
        int64_t rel = 0, bytes;
        uint64_t at;
        if (g_gguf) {
            const GqExp *x = &m->gqx[layer];
            const int64_t eb[3] = {x->eb_g, x->eb_u, x->eb_d};
            if (x->packed) { t = x->packed; rel = (int64_t)eid * x->stride + (k > 0 ? x->eb_g : 0) + (k > 1 ? x->eb_u : 0); }
            else { t = k == 0 ? x->g : k == 1 ? x->u : x->d; rel = (int64_t)eid * eb[k]; }
            file = t->file; at = t->off + (uint64_t)rel; bytes = eb[k];
        } else {
            const QefHeader *h = &m->expert_file.h;
            at = h->data_offset + (uint64_t)key * h->stride; bytes = (int64_t)qef_payload_bytes(h);
        }
        const uint8_t *p = (g_gguf ? g_gg_map[file] : g_xq_base) + at;
        if (!qwen_pages_in(p, (size_t)bytes)) {
            char error[256] = "";
            cold = 1;
            if (cap < (size_t)bytes) {
                free(buf); buf = malloc((size_t)bytes); cap = buf ? (size_t)bytes : 0;
                if (!buf) { fprintf(stderr, "OOM reading an expert\n"); exit(1); }
            }
            if (g_gguf ? gguf_read(&g_gg, t, buf, rel, bytes) != 0
                       : !qef_pread_all(m->expert_file.fd, buf, (size_t)bytes, (off_t)at, error, sizeof error)) {
                fprintf(stderr, "[qwen-experts] reading layer %d expert %d failed %s\n", layer, eid, error); exit(1);
            }
        }
        q36_tensor *v = __atomic_load_n(&w[k], __ATOMIC_ACQUIRE);
        if (!v) {
            q36_tensor *made = q36_map_piece(g_xp_map[file], (size_t)at, (size_t)bytes);
            if (!made) {
                fprintf(stderr, "[qwen-experts] layer %d expert %d: the device refused a window over its pages\n",
                        layer, eid);
                exit(1);
            }
            if (__atomic_compare_exchange_n(&w[k], &v, made, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) v = made;
            else q36_tensor_free(made);
        }
    }
    __atomic_fetch_add(cold ? &g_xp_cold : &g_xp_warm, 1ULL, __ATOMIC_RELAXED);
    s->gpu = w[0];
    s->gqe = NULL;
    s->is_int4 = !g_gguf;
}
#endif

static void load_expert_merged(Model *m, int layer, int eid, Slot *s) {
    /* new bytes in the slot: the copy derived from the last ones (gq_slot_i8's int8,
     * gq_slot_file_rows' file rows, keyed by t8_eid) is stale. The CUDA tier's copy-mode
     * warm start reads every expert through one slot a thread whose eid never changes,
     * and handed the device the first expert's rows for all of them. */
    s->t8_eid = 0;
#ifdef QWEN36_METAL_GRAPH
    if (g_xp && layer < m->c.n_layers && !s->gqe && !s->g && !s->g4 && (!s->pw || s->own)) {   /* a cache slot */ qwen_expert_in_place(m, layer, eid, s); return; }
#endif
    if (g_gguf) {
        /* three reads, one per fused tensor: expert eid's gate, up, down rows */
        const GqExp *x = &m->gqx[layer]; const int ilv = gguf_expert_ilv(x);
        uint8_t *b = s->gqe;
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
            #pragma omp parallel for schedule(static) if (!omp_in_parallel() && !tl_loader_thread)
            for (int j = 0; j < ng[0] + ng[1] + ng[2]; j++) {
                const int k = j < ng[0] ? 0 : j < ng[0] + ng[1] ? 1 : 2, g = j - (k > 0 ? ng[0] : 0) - (k > 1 ? ng[1] : 0);
                const int64_t fr = gq_row_bytes(ft[k], cols[k]), hr = gq_row_bytes(ht[k], cols[k]);
                gq_r16_pack(ht[k], dst + ho[k] + (int64_t)g * 16 * hr, b + fo[k] + (int64_t)g * 16 * fr, 16, cols[k]);
            }
        }
        s->is_int4 = 0;
        return;
    }
#ifdef QWEN36_METAL_GRAPH
    if (layer == m->c.n_layers && m->mtp) {
        if (g_xp) {   /* the slot's own storage, kept for the MTP head's experts that come back to it */
            if (!s->own) {
                if (!qwen_slot_storage(m, s)) { fprintf(stderr, "Error: OOM allocating slot weights\n"); exit(1); }
                s->own = s->gpu;
            }
            s->gpu = s->own;
        }
        qwen36_graph_mtp_expert(m, eid, s);
        return;
    }
    if (m->expert_file.opened) {
        char error[320];
        if (!qwen_planar_record(m, layer, eid, s, error, sizeof error)) {
            fprintf(stderr, "[qwen-experts] %s\n", error);
            exit(1);
        }
        s->is_int4 = 1;
        return;
    }
#endif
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
        st_read_raw(&m->S, nm, raw, q36_expert_drop());
        unpack_int4_to_int8(s->g, raw, ng + ng);          /* 2*ng elements from ng bytes */
        memcpy(s->d, raw + ng, (size_t)nd);
        free(raw);
        s->is_int4 = 0;
        slot_free_i4(s);
        st_read_f32(&m->S, qsnm, s->gs, 0);
        return;
    }
    if (tw->nbytes == want_w / 2) {
        static int noted = 0;   /* the Metal graph's readers come here from four threads: said once */
        if (!__atomic_exchange_n(&noted, 1, __ATOMIC_RELAXED))
            fprintf(stderr, "[qwen36] int4 packed weights detected — %s\n", s->pw ? (xf_r16(m) ? "kept int4, rows interleaved by 16 for expert_ffn.h (Q36_ILV16=0 keeps the rows)" : "kept int4, repacked planar for expert_ffn.h") : "unpacking to int8 in slot");
        /* The packed bytes pass through a block the thread keeps (one per thread
         * that loads experts, 1.5 MB on the 35B, never given back). Allocated and
         * freed for every miss, a block this size is mapped, zeroed and unmapped
         * each time on Windows: measured there, a copy and a repack of 1.5 MB take
         * 0.67 ms with the malloc and the free and 0.09 ms without. The Metal
         * graph's readers give it back after each read: they are threads of the
         * system's pool (Grand Central Dispatch), which ends a thread left
         * waiting, or the four readers of a long prompt, which end with it, and
         * a block such a thread kept would be lost with it. */
        static _Thread_local uint8_t *raw; static _Thread_local size_t raw_cap;
        if (raw_cap < (size_t)(want_w / 2)) {
            free(raw); raw = (uint8_t *)malloc((size_t)(want_w / 2)); raw_cap = raw ? (size_t)(want_w / 2) : 0;
        }
        if (!raw) { fprintf(stderr, "OOM reading int4 expert %s\n", nm); exit(1); }
        st_read_raw(&m->S, nm, raw, q36_expert_drop());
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
            if (QWEN_GRAPH(m)) { free(raw); raw = NULL; raw_cap = 0; }   /* the graph's readers keep no block (above) */
            st_read_f32(&m->S, qsnm, s->gs, 0);
            return;
        }
        unpack_int4_to_int8(s->g, raw, want_w);
        s->is_int4 = 1;
        /* Free any previous occupant first (LRU slot reuse). */
        slot_free_i4(s);
        /* Keep the packed int4 bytes alongside the unpacked int8 copy only when
         * the CUDA tier is actually running: they are its upload source, and
         * they let slot_ensure_int8() rematerialize an evicted expert whose
         * int8 copy the warmstart freed. Without the tier nothing ever reads
         * them, and keeping them would add ~50% to expert-cache RSS on the
         * recommended gs64 container -- so qt_ready() gates the allocation.
         * Under CUDA=0 that is an inline `return 0` and this costs nothing. */
        if (qt_ready() && qt_experts_on()) {
            /* one block, gate | up | down as the container has them: the host pool page-locks it
             * whole and a prompt chunk copies it as it is (qt_note_host) */
            int64_t gp = ng / 2, up = ng / 2, dp = nd / 2;   /* gate/up/down packed sizes */
            s->g4 = (uint8_t *)malloc((size_t)(gp + up + dp));
            if (!s->g4) { fprintf(stderr, "OOM int4-packed %s\n", nm); exit(1); }
            s->u4 = s->g4 + gp; s->d4 = s->u4 + up;
            memcpy(s->g4, raw, (size_t)(gp + up + dp));
        }
    } else {
        s->is_int4 = 0;
        slot_free_i4(s);
        st_read_raw(&m->S, nm, s->g, q36_expert_drop());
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

#ifdef QWEN36_METAL_GRAPH
/* ---- The Metal graph's expert cache (qwen36_global_cache.h): one budget for
 * the whole model instead of a cache per layer, slots that are Metal buffers
 * (the planar int4 weights, then the scales, or a GGUF's blocks: what the
 * graph's kernels read), reads announced to the disk before they are made,
 * and a group's misses loaded in parallel. The CPU engine keeps its per-layer
 * cache. */
static int qwen_slot_storage(Model *m, Slot *s) {
    Cfg *c = &m->c;
    if (g_gguf) {   /* a GGUF's expert as the file holds it, gate | up | down (load_expert_merged) */
        s->gpu = q36_tensor_new((size_t)m->gqe_max);
        if (!s->gpu) return 0;
        s->gqe = q36_tensor_data(s->gpu); s->eid = -1; s->is_int4 = 0;
        return 1;
    }
    size_t packed = (size_t)3 * c->hidden * c->inter / 2;
    size_t gu = (size_t)scale_count_gu(c), ns = 2 * gu + (size_t)scale_count_d(c);
    s->gpu = q36_tensor_new(packed + ns * sizeof(float));
    if (!s->gpu) return 0;
    s->pw = q36_tensor_data(s->gpu);
    s->gs = (float *)(s->pw + packed);
    s->us = s->gs + gu; s->ds = s->gs + 2 * gu; s->eid = -1; s->is_int4 = 1;
    return 1;
}
static void *qwen_global_allocate(void *context, size_t index) {
    Model *m = context; Slot *s = &m->global_slots[index];
    if (g_xp) { s->eid = -1; return s; }   /* read in place: the expert's windows, no bytes of the slot's */
    return qwen_slot_storage(m, s) ? s : NULL;
}
/* Ask the kernel to start reading an expert into the page cache (F_RDADVISE
 * on macOS). Advisory only: the pread that follows returns the same bytes
 * whether or not the readahead has finished, but misses announced together
 * are read by the SSD in parallel instead of one pread at a time. */
static void qwen_expert_advise(Model *m, int layer, int eid) {
    if (layer == m->c.n_layers && m->mtp) {
        char nm[160], qs[160];
        snprintf(nm, sizeof nm, "mtp.layers.0.mlp.experts.%d.merged_weight", eid);
        snprintf(qs, sizeof qs, "mtp.layers.0.mlp.experts.%d.qs", eid);
        st_prefetch(&m->S, nm); st_prefetch(&m->S, qs);
        return;
    }
    if (m->expert_file.opened && layer >= 0 && eid >= 0 &&
        (uint32_t)layer < m->expert_file.h.layers && (uint32_t)eid < m->expert_file.h.experts) {
        const QefHeader *h = &m->expert_file.h;
        uint64_t key = (uint64_t)(uint32_t)layer * h->experts + (uint32_t)eid;
        uint64_t offset = h->data_offset + key * h->stride;
        posix_fadvise(m->expert_file.fd, (off_t)offset, (off_t)h->record_bytes, POSIX_FADV_WILLNEED);
        return;
    }
    if (g_gguf) {   /* the expert's rows in the layer's three tensors (load_expert_merged), or its packed slot */
        if (layer < 0 || layer >= m->c.n_layers || eid < 0 || eid >= m->c.n_experts) return;
        const GqExp *x = &m->gqx[layer];
        const gguf_tensor *t[3] = {x->packed ? x->packed : x->g, x->u, x->d};
        int64_t bytes[3] = {x->packed ? x->eb_g + x->eb_u + x->eb_d : x->eb_g, x->eb_u, x->eb_d};
        int64_t stride[3] = {x->packed ? x->stride : x->eb_g, x->eb_u, x->eb_d};
        for (int k = 0; k < (x->packed ? 1 : 3); k++)
            posix_fadvise(g_gg.fds[t[k]->file], (off_t)(t[k]->off + (uint64_t)eid * stride[k]), (off_t)bytes[k],
                          POSIX_FADV_WILLNEED);
        return;
    }
    char nm[256], qsnm[256]; int la = m->active_of[layer];
    snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.%d.merged_weight", la, eid);
    snprintf(qsnm, sizeof qsnm, "model.layers.%d.mlp.experts.%d.qs", la, eid);
    st_prefetch(&m->S, nm); st_prefetch(&m->S, qsnm);
}
/* QWEN36_PREFETCH=1 (qwen_prefetch_open): a decode step copies the next
 * layer's guesses (the ones qg_advise_ahead announces) while this layer
 * computes, on two serial queues of their own, into eight slots beside the
 * expert cache (qwen36_prefetch_ring.h). When the next layer misses one of
 * them, its load takes the copy instead of reading the record while the step
 * waits, after waiting for a copy still reading: the two slots trade their
 * storage (qwen_slot_swap). A copy done when the layer starts is also lent
 * to it (qwen_prefetch_lend): the GPU computes it early, with the experts the
 * cache holds, while the layer's other misses read. The cache makes the same
 * choices as without the copies and its slots end up with the same bytes, so
 * the output does not change, in any mode. A guess is not copied when a
 * later layer's guesses were issued (its layer has read its experts), when
 * the cache holds it, or when the system's file cache does not hold every
 * page of its record (mincore): a cold one would hold a queue for a disk
 * read, and is only announced, as before. */
#include "qwen36_prefetch_ring.h"
static int qpf_on, qpf_said;
static QprRing qpf_ring;
static uint64_t qpf_issue;                  /* grows with each layer's guesses (qwen_prefetch_issue) */
static dispatch_queue_t qpf_queue[2];
static const unsigned char *qpf_map;        /* experts.qc mapped read-only, only asked with mincore */
static char *qpf_pages[2];                  /* each queue's mincore vector, qpf_page_count pages */
static size_t qpf_page_count;
static uint64_t qpf_late[2], qpf_held[2], qpf_cold[2], qpf_twice[2];   /* each queue's guesses not copied */
static uint64_t qpf_early;                  /* lent copies computed early (qwen36_graph.h) */
typedef struct { Model *m; uint64_t issue; int queue, n, keys[8]; } QwenPrefetchJob;
static void qwen_slot_swap(void *a, void *b) {
    Slot *x = a, *y = b;
    Slot t = *x;
    x->gpu = y->gpu; x->pw = y->pw; x->gs = y->gs; x->us = y->us; x->ds = y->ds;
    y->gpu = t.gpu; y->pw = t.pw; y->gs = t.gs; y->us = t.us; y->ds = t.ds;
}
/* 1 when the system's file cache holds every page of key's record in experts.qc. */
static int qwen_record_warm(Model *m, int key, char *pages) {
    const QefHeader *h = &m->expert_file.h;
    uintptr_t page = (uintptr_t)getpagesize();
    uintptr_t at = (uintptr_t)(qpf_map + h->data_offset + (uint64_t)key * h->stride), first = at & ~(page - 1);
    size_t n = (size_t)((at + h->record_bytes - first + page - 1) / page);
    if (n > qpf_page_count || mincore((void *)first, n * page, pages)) return 0;
    for (size_t i = 0; i < n; i++) if (!(pages[i] & MINCORE_INCORE)) return 0;
    return 1;
}
static void qwen_prefetch_run(void *context) {
    QwenPrefetchJob *j = context;
    Model *m = j->m;
    int q = j->queue;
    for (int i = 0; i < j->n; i++) {
        int key = j->keys[i], at;
        void *payload;
        char error[320];
        if (__atomic_load_n(&qpf_issue, __ATOMIC_RELAXED) != j->issue) { qpf_late[q] += (uint64_t)(j->n - i); break; }
        if (qgc_contains(m->global_cache, key)) { qpf_held[q]++; continue; }
        if (!qwen_record_warm(m, key, qpf_pages[q])) { qpf_cold[q]++; continue; }
        if ((at = qpr_reserve(&qpf_ring, key, j->issue, &payload)) < 0) { if (at == -1) qpf_twice[q]++; continue; }
        int ok = qwen_planar_record(m, key / m->c.n_experts, key % m->c.n_experts, payload, error, sizeof error);
        if (!ok && !__atomic_exchange_n(&qpf_said, 1, __ATOMIC_RELAXED))
            fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH: a copy failed (its layer reads the expert itself): %s\n",
                    error);
        qpr_done(&qpf_ring, at, ok);
    }
    free(j);
}
static void qwen_prefetch_issue(Model *m, int layer, const int *eids, int n) {
    if (!qpf_on || layer < 0 || layer >= m->c.n_layers || n < 1) return;
    uint64_t issue = __atomic_add_fetch(&qpf_issue, 1, __ATOMIC_RELAXED);
    if (n > 8) n = 8;
    for (int q = 0; q < 2; q++) {               /* the guesses in turn on the two queues */
        QwenPrefetchJob *j = malloc(sizeof *j);
        if (!j) return;
        j->m = m; j->issue = issue; j->queue = q; j->n = 0;
        for (int i = q; i < n; i += 2) j->keys[j->n++] = layer * m->c.n_experts + eids[i];
        if (j->n) dispatch_async_f(qpf_queue[q], j, qwen_prefetch_run); else free(j);
    }
}
/* The tensor of a slot, which a loan reads under the ring's lock. */
static void *qwen_slot_tensor(void *slot) { return ((Slot *)slot)->gpu; }
/* A copy of key done before its layer's loads start, for the GPU to compute
 * early: the tensor of its slot, NULL when there is none. The copy is lent
 * (qpr_hold): no other copy reuses its slot until the load takes it, which
 * moves the tensor into the cache's slot that the layer then holds, or until
 * qwen_prefetch_settle. */
static q36_tensor *qwen_prefetch_lend(int key) {
    void *tensor;
    return qpf_on && qpr_hold(&qpf_ring, key, &tensor, qwen_slot_tensor) ? tensor : NULL;
}
/* After a sync: the GPU is done with the lent copies; those no load took can be reused. */
static void qwen_prefetch_settle(void) {
    if (qpf_on) qpr_release(&qpf_ring);
}
static void qwen_prefetch_noop(void *context) { (void)context; }
static void qpf_report(void) {
    if (!qpf_on) return;
    for (int q = 0; q < 2; q++) dispatch_sync_f(qpf_queue[q], NULL, qwen_prefetch_noop);   /* the queued copies first */
    QprStats s = qpr_snapshot(&qpf_ring);
    fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH: %llu guesses copied beside the cache, %llu of them taken by "
                    "their layer (%llu after waiting for the copy, %llu computed early while the layer read the "
                    "rest); not copied: %llu held by the cache, %llu not in the file cache, %llu too late, %llu "
                    "copied already, %llu without a free slot, %llu failed\n",
            (unsigned long long)s.copies, (unsigned long long)s.taken, (unsigned long long)s.waited,
            (unsigned long long)qpf_early,
            (unsigned long long)(qpf_held[0] + qpf_held[1]), (unsigned long long)(qpf_cold[0] + qpf_cold[1]),
            (unsigned long long)(qpf_late[0] + qpf_late[1]), (unsigned long long)(qpf_twice[0] + qpf_twice[1]),
            (unsigned long long)s.busy, (unsigned long long)s.failed);
}
static void qwen_global_advise(void *context, int key) {
    Model *m = context; qwen_expert_advise(m, key / m->c.n_experts, key % m->c.n_experts);
}
static int qwen_global_load(void *context, int key, void *payload) {
    Model *m = context; Slot *s = payload; int layer = key / m->c.n_experts, eid = key % m->c.n_experts;
    double start = now_s();
    /* QWEN36_PREFETCH: a copy of the record made beside the cache becomes the slot's storage */
    if (qpf_on && layer < m->c.n_layers && qpr_take(&qpf_ring, key, s, qwen_slot_swap)) s->is_int4 = 1;
    else load_expert_merged(m, layer, eid, s);
    double elapsed = now_s() - start;
    pthread_mutex_lock(&g_pilot_mx); m->t_disk += elapsed; pthread_mutex_unlock(&g_pilot_mx);
    s->eid = eid; return 1;   /* tensor I/O errors stay process-fatal, as in load_expert_merged */
}
/* A group's misses on up to four of the system's worker threads (Grand
 * Central Dispatch: they sleep between groups, where OpenMP's spin and take
 * power from the GPU). The reads were announced together, so a load is
 * mostly a copy out of the page cache and a repack: CPU work that one thread
 * did one expert after the other. */
typedef struct { Model *m; const int *keys; void *const *payloads; unsigned n, workers; int ok; } QwenLoadMany;
static void qwen_global_load_some(void *context, size_t worker) {
    QwenLoadMany *w = context;
    for (size_t i = worker; i < w->n; i += w->workers)
        if (!qwen_global_load(w->m, w->keys[i], w->payloads[i])) __atomic_store_n(&w->ok, 0, __ATOMIC_RELAXED);
}
static int qwen_global_load_many(void *context, const int *keys, void *const *payloads, unsigned n) {
    QwenLoadMany w = {context, keys, payloads, n, n < 4 ? n : 4, 1};
    dispatch_apply_f(w.workers, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), &w, qwen_global_load_some);
    return __atomic_load_n(&w.ok, __ATOMIC_RELAXED);   /* a failed load never publishes its slot */
}
static void qwen_global_free(void *context, void *payload) {
    Slot *s = payload; (void)context;
    if (g_xp) { if (s->own) q36_tensor_free(s->own); }   /* the windows are g_xp's */
    else if (s->gpu) q36_tensor_free(s->gpu);
    memset(s, 0, sizeof(*s));
}
static int qwen_global_cache_init(Model *m) {
    Cfg *c = &m->c;
    (void)xf_r16(m);   /* decided once here, before the readers reach it from four threads at once */
    /* Decode keeps the experts by their expected reuse (qwen36_expected_policy.h);
     * the graph tells the cache when decode starts. QWEN36_CACHE_EXPECTED=0
     * keeps the frequency policy, to measure. */
    const char *expected_env = getenv("QWEN36_CACHE_EXPECTED");
    int expected_on = !expected_env || strcmp(expected_env, "0");
    if ((!xf_mode(m) && !g_gguf) || c->topk < 1 || c->topk > QGC_MAX_GROUP ||
        c->n_layers < 1 || c->n_experts < 1 || c->n_layers > INT_MAX / c->n_experts) {
        fprintf(stderr, "[qwen-cache] the Metal graph needs the packed INT4 experts\n"); return 0;
    }
    if (c->hidden <= 0 || c->inter <= 0 || (uint64_t)c->hidden > (uint64_t)INT64_MAX / 3 / (uint64_t)c->inter) return 0;
    size_t packed = (size_t)3 * c->hidden * c->inter / 2;
    size_t scales = (size_t)(2 * scale_count_gu(c) + scale_count_d(c)) * sizeof(float);
    if (g_gguf) { packed = (size_t)m->gqe_max; scales = 0; }   /* a GGUF's experts: its blocks (qwen_slot_storage) */
    if (!packed || packed > SIZE_MAX - scales) return 0;
    size_t layers = (size_t)c->n_layers + (m->mtp ? 1 : 0);   /* the MTP head's experts: one more layer */
    size_t payload = packed + scales, keys = layers * c->n_experts;
    size_t slots = m->global_cache_budget / payload;
    /* With the MTP head a verify of two rows leases both rows' experts at once: groups up to twice top-k */
    size_t group = (size_t)c->topk * (m->mtp ? 2 : 1);
    if (group > QGC_MAX_GROUP) group = QGC_MAX_GROUP;
    if (slots > (size_t)INT_MAX || slots < group) {
        fprintf(stderr, "[qwen-cache] budget cannot hold %s\n", m->mtp ?
                "two top-k groups, which a verify with the MTP head leases at once (QWEN36_MTP=0 needs one)" :
                "one complete top-k group");
        return 0;
    }
    if (slots > keys + group) slots = keys + group;
    /* One physical representation for every slot: check every expert first (a GGUF's, gguf_map_experts). */
    for (int l = 0; !g_gguf && l < c->n_layers; l++) for (int e = 0; e < c->n_experts; e++) {
        char name[256]; snprintf(name, sizeof name, "model.layers.%d.mlp.experts.%d.merged_weight", m->active_of[l], e);
        st_tensor *t = st_find(&m->S, name);
        if (!t || t->nbytes != (int64_t)packed) { fprintf(stderr, "[qwen-cache] incompatible packed expert %s\n", name); return 0; }
    }
    m->global_slots = calloc(slots, sizeof(Slot)); m->global_cache = calloc(1, sizeof(QwenGlobalCache));
    if (!m->global_slots || !m->global_cache) goto fail;
    uint64_t age_interval = (uint64_t)c->n_layers * c->topk * 8;
    if (!qgc_init(m->global_cache, keys, slots, group, payload, payload, age_interval,
                  m, qwen_global_allocate, qwen_global_load, qwen_global_free)) goto fail;
    if (expected_on && !qgc_expected_enable(m->global_cache, layers, (size_t)c->n_experts, (size_t)c->topk)) {
        fprintf(stderr, "[qwen-cache] cannot allocate the decode reuse estimates\n");
        qgc_destroy(m->global_cache); goto fail;
    }
    if (m->global_cache->expected) m->global_cache->expected->group_max = group;   /* a verify's rows: one visit */
    m->global_cache->advise = qwen_global_advise;
    m->global_cache->load_many = qwen_global_load_many;
    m->global_cache->stats.metadata += slots * sizeof(Slot);
    fprintf(stderr, "[qwen-cache] global_bytes=%zu slots=%zu slot_bytes=%zu decode_policy=%s\n",
            m->global_cache->budget, slots, payload, expected_on ? "expected-reuse" : "frequency");
    return 1;
fail:
    free(m->global_cache); free(m->global_slots); m->global_cache = NULL; m->global_slots = NULL; return 0;
}
/* experts.qc beside the model, or the file QWEN36_EXPERTS_QC names; =0 reads
 * the checkpoint. Only a cache: one beside the model that is stale (the
 * checkpoint was copied, replaced or touched), damaged in its header or size,
 * or unreadable is reported and the experts come from the checkpoint; one the
 * variable names stops the start instead, as QWEN_DENSE_CACHE does. */
static void qwen_expert_file_open(Model *m, const char *snap) {
    char path[2048], error[2300]; struct stat info;
    const char *named = getenv("QWEN36_EXPERTS_QC");
    if (g_gguf) {   /* a GGUF's experts are read from it */
        if (named && *named && strcmp(named, "0"))
            fprintf(stderr, "[qwen-experts] QWEN36_EXPERTS_QC=%s ignored: a GGUF model's experts are read from the "
                            "file\n", named);
        return;
    }
    if (named && !strcmp(named, "0")) {
        fprintf(stderr, "[qwen-experts] QWEN36_EXPERTS_QC=0: the experts are read from the checkpoint\n");
        return;
    }
    if (named && !*named) named = NULL;
    int length = named ? snprintf(path, sizeof path, "%s", named) : snprintf(path, sizeof path, "%s/experts.qc", snap);
    if (length < 0 || (size_t)length >= sizeof path) {
        if (named) { fprintf(stderr, "[qwen-experts] QWEN36_EXPERTS_QC: the path is too long\n"); exit(1); }
        return;
    }
    if (stat(path, &info)) {
        if (named) { fprintf(stderr, "[qwen-experts] QWEN36_EXPERTS_QC=%s: %s\n", path, strerror(errno)); exit(1); }
        if (errno != ENOENT) fprintf(stderr, "[qwen-experts] %s: %s; reading the checkpoint instead\n", path, strerror(errno));
        return;
    }
    QefGeometry geometry = {(uint32_t)m->c.n_layers, (uint32_t)m->c.n_experts,
        (uint32_t)m->c.hidden, (uint32_t)m->c.inter, (uint32_t)m->c.expert_gs};
    double started = now_s();
    uint64_t fingerprint = qes_fingerprint(&m->S, &geometry, error, sizeof error);
    if (fingerprint && qef_open(&m->expert_file, path, &geometry, fingerprint, error, sizeof error)) {
        /* A record goes straight into a slot of the global cache
         * (qwen_global_allocate): the weights, then the gate, up and down
         * scales, a third each. Checked once here, so a file that does not fit
         * the slots is not used, instead of stopping at the first read. */
        const QefHeader *h = &m->expert_file.h;
        uint64_t packed = (uint64_t)3 * m->c.hidden * m->c.inter / 2;
        uint64_t gu = (uint64_t)scale_count_gu(&m->c), down = (uint64_t)scale_count_d(&m->c);
        if (h->packed_bytes != packed || gu != down || h->scale_count != 2 * gu + down) {
            qef_close(&m->expert_file);
            snprintf(error, sizeof error, "its records do not fit the cache slots");
        }
    }
    if (!m->expert_file.opened) {
        if (named) {
            fprintf(stderr, "[qwen-experts] %s: %s (QWEN36_EXPERTS_QC names it: rebuild it with qwen36-canonical "
                            "--experts, or unset the variable)\n", path, error);
            exit(1);
        }
        fprintf(stderr, "[qwen-experts] %s: %s; reading the checkpoint instead (rebuild it with qwen36-canonical --experts)\n",
                path, error);
        return;
    }
    fprintf(stderr, "[qwen-experts] %s: %llu planar records, %llu bytes each (scales %s); checkpoint metadata and shard samples checked in %.3f s\n",
        path, (unsigned long long)m->expert_file.h.count, (unsigned long long)m->expert_file.h.record_bytes,
        m->expert_file.h.layout == QEF_LAYOUT_CODES ? "as 16-bit codes" : "F32", now_s() - started);
}
/* QWEN36_PREFETCH=1 (qwen_prefetch_issue): experts.qc mapped read-only, only
 * to ask which records the system's file cache holds, the copies' slots
 * beside the expert cache, one expert's storage each, and their two queues.
 * Unset or 0, the default, keeps it off; another value and the variable
 * without experts.qc are refused with a line. A line at start gives the
 * slots' bytes, one at exit counts the copies and how many their layer took. */
static void qwen_prefetch_open(Model *m) {
    const char *v = getenv("QWEN36_PREFETCH"), *why = NULL;
    struct stat info;
    void *base = MAP_FAILED, *payloads[QPR_MAX] = {0};
    if (!v || !*v || !strcmp(v, "0")) return;
    if (strcmp(v, "1")) {
        fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=%s ignored: 1 turns it on, 0 (the default) off\n", v);
        return;
    }
    if (!m->expert_file.opened || !m->global_cache) {
        fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=1 ignored: it copies from experts.qc, which is not in use\n");
        return;
    }
    if (g_xp) {
        fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=1 ignored: the experts are read in place, nothing is copied "
                        "(QWEN36_EXPERTS_IN_PLACE=0 copies them)\n");
        return;
    }
    if (fstat(m->expert_file.fd, &info)) why = strerror(errno);
    else if (info.st_size <= 0) why = "it is empty";
    else if ((base = mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_SHARED, m->expert_file.fd, 0)) == MAP_FAILED)
        why = strerror(errno);
    if (why) {
        fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=1 ignored: experts.qc cannot be mapped: %s\n", why);
        return;
    }
    uintptr_t page = (uintptr_t)getpagesize();
    Slot *slots = calloc(QPR_MAX, sizeof *slots);
    int made = 0, ring = 0;
    qpf_page_count = (size_t)((m->expert_file.h.record_bytes + page - 1) / page) + 1;
    qpf_pages[0] = malloc(qpf_page_count);
    qpf_pages[1] = malloc(qpf_page_count);
    if (slots && qpf_pages[0] && qpf_pages[1])
        for (; made < QPR_MAX && qwen_slot_storage(m, &slots[made]); made++) payloads[made] = &slots[made];
    if (made == QPR_MAX && (ring = qpr_init(&qpf_ring, payloads, QPR_MAX))) {
        dispatch_queue_attr_t attr =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        qpf_queue[0] = dispatch_queue_create("qwen36.prefetch.0", attr);
        qpf_queue[1] = dispatch_queue_create("qwen36.prefetch.1", attr);
    }
    if (!ring || !qpf_queue[0] || !qpf_queue[1]) {    /* nothing is queued yet: all of it is undone */
        fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=1 ignored: its %d slots, their page vectors or their two "
                        "queues cannot be made\n", QPR_MAX);
        for (int q = 0; q < 2; q++) if (qpf_queue[q]) dispatch_release(qpf_queue[q]);
        qpf_queue[0] = qpf_queue[1] = NULL;
        if (ring) qpr_destroy(&qpf_ring);
        for (int i = 0; i < made; i++) q36_tensor_free(slots[i].gpu);
        free(slots); free(qpf_pages[0]); free(qpf_pages[1]);
        qpf_pages[0] = qpf_pages[1] = NULL;
        munmap(base, (size_t)info.st_size);
        return;
    }
    qpf_map = base;
    qpf_on = 1;
    atexit(qpf_report);
    fprintf(stderr, "[qwen-experts] QWEN36_PREFETCH=1: a decode step copies the next layer's guesses that the "
                    "system's file cache holds while this layer computes, into %d slots beside the expert cache "
                    "(%zu bytes)\n", QPR_MAX, (size_t)QPR_MAX * m->global_cache->payload_bytes);
}
#endif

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
 * between this lookup and the caller's slot_release. hold=2: also, the caller
 * counts the time its read takes (moe_xf_jobs, whose reads overlap). */
/* ---- Background preload (Q36_PRELOAD=1) -----------------------------------
 * A cache with a slot for every expert still fills on demand: an expert's
 * first use reads and unpacks it on the engine's thread, in the middle of a
 * token. Measured on 2x Xeon E5-2670 with every expert in the page cache:
 * the routed-expert phase fell from 455 to 57 ms/token over the first ~700
 * tokens of a fresh server and was still falling. With Q36_PRELOAD=1, loader
 * threads fill the free slots of every layer at startup, in file order, at
 * low priority, while the server already answers. They only take free slots
 * (never evict), and an expert is loaded once: the engine waits for a preload
 * of the expert it wants (g_pl_busy), and the loaders skip the one the engine
 * is reading (g_pl_engine). Placement only: the bytes a slot holds are
 * load_expert_merged's either way. q36_preload_start says where it runs. */
#define Q36_PL_MAX 16
static int g_pl_on = 0, g_pl_threads = 0;
static struct { int layer, eid; } g_pl_busy[Q36_PL_MAX], g_pl_engine = { -1, -1 };   /* under g_pilot_mx */
static int pl_busy_locked(int layer, int eid) {
    for (int i = 0; i < g_pl_threads; i++) if (g_pl_busy[i].layer == layer && g_pl_busy[i].eid == eid) return 1;
    return 0;
}
static void expert_fetch(Model *m, int layer, int eid, Slot **out, int hold) {
    ehit_mark(m, layer, eid);   /* tocca solo m->ehit[layer][eid] */
    LCache *lc = &m->cache[layer];
    pthread_mutex_lock(&g_pilot_mx);
    while (g_pl_on && pl_busy_locked(layer, eid)) {   /* a loader is reading this very expert: take its copy */
        pthread_mutex_unlock(&g_pilot_mx);
        usleep(100);
        pthread_mutex_lock(&g_pilot_mx);
    }
    Slot *hit = slot_indexed(m, layer, eid);
    if (hit) {
        m->hits++; hit->used = ++m->clock; *out = hit;
        if (hold) slot_hold(hit);
        pthread_mutex_unlock(&g_pilot_mx); return;
    }
    m->miss++;
    Cfg *c = &m->c; Slot *s;
    if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, s); }
    else {
        /* LRU eviction: an unpinned slot first, else the oldest pinned one;
         * never one being loaded or computed from. */
        int lru = slot_victim(lc, layer, 0);
        if (lru < 0) lru = slot_victim(lc, layer, 1);
        while (lru < 0) {
            /* Every slot is held or being loaded. Only the threads of the
             * engine's step hold (the PILOT worker never does), fewer slots
             * than cap between them before each load (expert_jobs_run), so
             * with nothing loading a hold leaked: say so, don't hang. */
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
    g_pl_engine.layer = layer; g_pl_engine.eid = eid;
    pthread_mutex_unlock(&g_pilot_mx);
    double t_read0 = now_s();
    load_expert_merged(m, layer, eid, s);
    double t_read = now_s() - t_read0;
    pthread_mutex_lock(&g_pilot_mx);
    if (hold < 2) m->t_disk += t_read;   /* sotto lock: qui arrivano anche i thread del PILOT */
    cache_publish(m, layer, s, eid); s->pinned = m->is_pinned[layer * c->n_experts + eid]; s->used = ++m->clock;
    g_pl_engine.layer = -1; g_pl_engine.eid = -1;
    if (hold) slot_hold(s);
    *out = s; pthread_mutex_unlock(&g_pilot_mx);
}
static Model *g_pl_m; static int g_pl_next = 0, g_pl_done = 0, g_pl_loaded = 0; static double g_pl_t0;
static void *q36_preload_worker(void *arg) {
    int me = (int)(intptr_t)arg; Model *m = g_pl_m; Cfg *c = &m->c;
#if defined(__linux__) && defined(CPU_SETSIZE)   /* as omp_tune.h: only where the including source asked for the GNU names */
    {   /* the engine's thread is bound to one core (OMP_PROC_BIND): do not inherit that, and stay out of its way */
        cpu_set_t all; CPU_ZERO(&all);
        long n = sysconf(_SC_NPROCESSORS_ONLN); if (n > CPU_SETSIZE) n = CPU_SETSIZE;
        for (long i = 0; i < n; i++) CPU_SET((int)i, &all);
        sched_setaffinity(0, sizeof all, &all);
#ifdef SYS_gettid
        setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 19);
#endif
    }
#endif
#ifdef _OPENMP
    omp_set_num_threads(1);   /* load_expert_merged's parallel loops: no second team beside the engine's */
#endif
    const int total = c->n_layers * c->n_experts;
    for (;;) {
        int w = __atomic_fetch_add(&g_pl_next, 1, __ATOMIC_ACQ_REL);
        if (w >= total) break;
        int layer = w / c->n_experts, eid = w % c->n_experts;
        if (c->dense_layer && c->dense_layer[layer]) continue;
        LCache *lc = &m->cache[layer];
        pthread_mutex_lock(&g_pilot_mx);
        if (lc->n >= lc->cap || slot_indexed(m, layer, eid) || pl_busy_locked(layer, eid) ||
            (g_pl_engine.layer == layer && g_pl_engine.eid == eid)) { pthread_mutex_unlock(&g_pilot_mx); continue; }
        Slot *s = &lc->slots[lc->n++]; slot_ensure_allocated(m, s);
        cache_hide(m, layer, s); s->used = 0;          /* never used yet: the first to go if the cache must evict */
        g_pl_busy[me].layer = layer; g_pl_busy[me].eid = eid;
        pthread_mutex_unlock(&g_pilot_mx);
        load_expert_merged(m, layer, eid, s);
        pthread_mutex_lock(&g_pilot_mx);
        cache_publish(m, layer, s, eid); s->pinned = m->is_pinned[layer * c->n_experts + eid];
        g_pl_busy[me].layer = -1; g_pl_busy[me].eid = -1; g_pl_loaded++;
        pthread_mutex_unlock(&g_pilot_mx);
    }
    if (__atomic_add_fetch(&g_pl_done, 1, __ATOMIC_ACQ_REL) == g_pl_threads)
        fprintf(stderr, "[qwen36] preload: %d experts loaded in %.1f s, RSS %.2f GB\n", g_pl_loaded, now_s() - g_pl_t0, rss_gb());
    return NULL;
}
static void q36_preload_start(Model *m) {
    const char *e = getenv("Q36_PRELOAD");
    if (!e || *e != '1' || m->c.n_experts == 0) return;
    {   /* the CPU's cache of a safetensors container only: what was measured. A device tier keeps
         * pointers into the slots or copies of them, the Metal graph reads its own records, PILOT's
         * worker loads experts itself, and a GGUF's slots take another path through the loader. */
        int dev = qt_ready();
#ifdef COLI_VULKAN
        dev = dev || g_vk_ready;
#endif
        if (dev || QWEN_GRAPH(m) || g_pilot || g_gguf) {
            fprintf(stderr, "[qwen36] preload: Q36_PRELOAD=1 is for the CPU expert cache of a safetensors container (no device tier, no PILOT): off\n");
            return;
        }
    }
    int nt = getenv("Q36_PRELOAD_THREADS") ? atoi(getenv("Q36_PRELOAD_THREADS")) : 4;
    if (nt < 1) nt = 1; if (nt > Q36_PL_MAX) nt = Q36_PL_MAX;
    for (int i = 0; i < Q36_PL_MAX; i++) { g_pl_busy[i].layer = -1; g_pl_busy[i].eid = -1; }
    /* The slots' buffers are allocated here, on the engine's thread, and the loaders only fill
     * them. A loader that allocates takes the buffer from its own thread's malloc arena, and with
     * four loaders that cost the routed experts 5 ms a token for as long as the server ran (41.3
     * against 36.3 ms, three runs each on 2x Xeon E5-2670; one or two loaders, or one arena, did
     * not show it, and neither page migration nor the buffers' alignment explains it). Untouched
     * memory is address space only: a slot the loaders never reach costs nothing. */
    for (int l = 0; l < m->c.n_layers; l++) {
        if (m->c.dense_layer && m->c.dense_layer[l]) continue;
        LCache *lc = &m->cache[l];
        for (int i = lc->n; i < lc->cap; i++) slot_ensure_allocated(m, &lc->slots[i]);
    }
    g_pl_m = m; g_pl_t0 = now_s();
    pthread_mutex_lock(&g_pilot_mx); g_pl_threads = nt; g_pl_on = 1; pthread_mutex_unlock(&g_pilot_mx);
    fprintf(stderr, "[qwen36] preload: filling the expert cache in the background (%d threads, Q36_PRELOAD=0 to skip)\n", nt);
    for (int i = 0; i < nt; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, q36_preload_worker, (void *)(intptr_t)i) != 0) { __atomic_add_fetch(&g_pl_done, 1, __ATOMIC_ACQ_REL); continue; }
        pthread_detach(t);
    }
}
/* An argv run returns from main, where the Model lives: its loaders are waited for before the
 * prompt, so none outlives it and the prompt finds every expert in its slot (a warm start, as the
 * device tiers make). Measured on a Xeon Platinum 8580 with Qwen3.6 35B int4 and every expert in the
 * page cache: a first use costs the engine's thread about 1.4 ms, 5,540 of them in a 128-token answer. */
static void q36_preload_wait(void) {
    if (!g_pl_on) return;
    while (__atomic_load_n(&g_pl_done, __ATOMIC_ACQUIRE) < g_pl_threads) usleep(1000);
}
static void expert_get(Model *m, int layer, int eid, Slot **out) { expert_fetch(m, layer, eid, out, 0); }
/* expert_get for a caller that computes from the slot after the lock drops:
 * it stays resident until slot_release. */
static Slot *expert_hold(Model *m, int layer, int eid) { Slot *s; expert_fetch(m, layer, eid, &s, 1); return s; }

/* Borrowed ExpertStore facade over a GGUF model's expert cache: the Model owns the cache and
 * outlives every facade and lease. A lookup is expert_hold and a release slot_release, so the
 * PILOT worker cannot evict an expert a view still reads; allocation, the PILOT policy and the
 * GPU tiers stay with the engine. The views are the three matrices as the slot holds them
 * (hg/hu/hd, GQ_*_R16 where the rows are interleaved). */
static ColiTensorView q36_gq_tensor(const uint8_t *data, int type, int rows, int cols) {
    return (ColiTensorView){ .format = COLI_TENSOR_GGML, .data = data, .rows = rows, .columns = cols,
                             .block_columns = (uint32_t)type,
                             .data_bytes = (size_t)rows * (size_t)gq_row_bytes(type, cols) };
}
static int q36_gq_store_lookup(ColiExpertStore *store, ColiExpertKey key, ColiExpertView *view) {
    Model *m = store->state;
    if (!view) return -1;
    memset(view, 0, sizeof(*view));
    if (!m || !m->cache || !m->gqx || key.layer < 0 || key.layer >= m->c.n_layers ||
        key.expert < 0 || key.expert >= m->c.n_experts) return -1;
    const GqExp *gx = &m->gqx[key.layer]; const int D = q36_eh(&m->c), I = m->c.inter;
    Slot *s = expert_hold(m, key.layer, key.expert);
    view->key = key;
    view->lease = s;
    view->gate = q36_gq_tensor(s->gqe, gx->hg, I, D);
    view->up = q36_gq_tensor(s->gqe + gx->hb_g, gx->hu, I, D);
    view->down = q36_gq_tensor(s->gqe + gx->hb_g + gx->hb_u, gx->hd, D, I);
    return 0;
}
static void q36_gq_store_release(ColiExpertStore *store, ColiExpertView *view) {
    (void)store;
    if (view && view->lease) slot_release(view->lease);
    if (view) memset(view, 0, sizeof(*view));
}
static ColiExpertStore q36_gq_expert_store(Model *m) {
    static const ColiExpertStoreOps ops = { .lookup = q36_gq_store_lookup, .release = q36_gq_store_release };
    return (ColiExpertStore){ .ops = &ops, .state = m };
}
static void q36_gq_expert_acquire(ColiExpertStore *store, int layer, int expert, ColiExpertView *view) {
    if (coli_expert_lookup(store, (ColiExpertKey){ layer, expert }, view)) {
        fprintf(stderr, "qwen36: invalid expert key %d/%d\n", layer, expert); exit(1);
    }
}

static void pin_hot_experts(Model *m) {
    Cfg *c = &m->c;
    if (m->hot_n <= 0 || m->hot_pinned) return;
    m->hot_pinned = 1;
    int is_dynamic = (m->hot_n >= 100);
    double thresh = is_dynamic ? (double)m->hot_n / 1000.0 : 0.0;
    int pinned_total = 0;
    for (int l = 0; l < c->n_layers; l++) {
        uint32_t *freq_l = m->freq + (int64_t)l * c->n_experts;
        uint64_t layer_total = 0;
        for (int e = 0; e < c->n_experts; e++) layer_total += freq_l[e];
        if (layer_total == 0) continue;
        int max_pin = m->cache[l].cap - 8; if (max_pin < 4) max_pin = 4;
        int hn = is_dynamic ? max_pin : (m->hot_n < c->n_experts ? m->hot_n : c->n_experts);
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
            pthread_mutex_lock(&g_pilot_mx);
            Slot *resident = slot_indexed(m, l, eid);
            if (resident) { resident->pinned = 1; found = 1; }
            pthread_mutex_unlock(&g_pilot_mx);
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

/* Text-only Qwen3.6-35B-A3B. The model card specifies 4x static YaRN.
 * Transformers 5.16.1 modeling_rope_utils._compute_yarn_parameters uses a
 * 32-to-1 rotation ramp. For dim=64, theta=1e7 and original context 262144
 * the floor and ceil of the correction indices are 14 and 22. Apply the
 * amplitude to each rotary pair of Q and K, leaving other lanes untouched. */
static int g_q36_yarn;
static float q36_yarn_freq[32];
static void q36_yarn_init(void) {
    for (int j = 0; j < 32; ++j) {
        float r = fminf(1, fmaxf(0, (j - 14) / 8.f));
        float inv = 1.f / powf(1.e7f, j / 32.f);
        q36_yarn_freq[j] = (inv * .25f) * r + inv * (1.f - r);
    }
    g_q36_yarn = 1;
}
static inline void q36_yarn_pair(int pos, int j, float *cs, float *sn) {
    float a = pos * q36_yarn_freq[j], scale = (float)(1. + .1 * log(4.));
    *cs = cosf(a) * scale;
    *sn = sinf(a) * scale;
}

/* ---------- RoPE: applied to the FIRST rope_dim dims of each head (Qwen3 partial rope) ---------- */
static void rope_head_partial(float *x, int pos, int rope_dim, int head_dim, float theta) {
    int h = rope_dim / 2;
    for (int j = 0; j < h; j++) {
        float cs, sn;
        if (g_q36_yarn) q36_yarn_pair(pos, j, &cs, &sn);
        else {
            float ang = pos * powf(theta, -2.0f * j / rope_dim);
            cs = cosf(ang); sn = sinf(ang);
        }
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

/* Grouped GQA attention core: share each K/V row read and float16 conversion
 * across a group of gq query heads that map to the same KV head. Every head
 * runs the exact same lane dot-products, softmax, and FMA axpy order as the
 * per-head loop, so every output bit is unchanged. */
static inline void attention_task(const Model *m, const Layer *l, int layer,
                                  const float *query, const float *k, const float *vv,
                                  int S, int pos_base, int win, int ring,
                                  int gq, int nsub, int kv16, int sc_stride,
                                  float *sc, float *ctx, int it) {
    const Cfg *c = &m->c;
    const int H = c->q_heads, KV = c->kv_heads, hd = c->head_dim, kvd = c->k_head_dim;
    const int q_per_kv = H / KV;
    const float scale = 1.f / sqrtf((float)hd);
    const Q36Row *mr = m->mux_rows;
    const int s = (S - 1) - it / (KV * nsub);
    const int r = it % (KV * nsub);
    const int kvh = r / nsub;
    const int h0 = kvh * q_per_kv + (r % nsub) * gq;
    const int qpos = mr ? mr[s].pos : pos_base + s;
    const void *Kl = mr ? mr[s].seq->K[layer] : m->K[layer], *Vl = mr ? mr[s].seq->V[layer] : m->V[layer];
    /* a sliding-window layer (Flint) sees the window's rows, its own included */
    const int t0 = win > 0 && qpos - win + 1 > 0 ? qpos - win + 1 : 0;
    const int len = qpos + 1 - t0;
    /* from tb on, the step's own rows (a ring's, from the scratch): a multiplexed
     * row's is itself, the others' from pos_base */
    const int sp0 = mr ? qpos : pos_base, tb = ring ? (sp0 > t0 ? sp0 : t0) : qpos + 1;
    const int tc = tb < qpos + 1 ? tb : qpos + 1;
    const float *Kb = k + (int64_t)(mr ? s : 0)*KV*kvd + kvh*kvd, *Vb = vv + (int64_t)(mr ? s : 0)*KV*kvd + kvh*kvd;
    const float *qbase = query + ((int64_t)s*H + h0)*hd;
    float *cbase = ctx + ((int64_t)s*H + h0)*hd;
    const int64_t ss = sc_stride;

    /* 1. QK scores: cache rows [t0, tc) then scratch rows [tc, qpos] */
    if (kv16) {
        if (gq == 1) {
            for (int t = t0; t < tc; t++)
                sc[t - t0] = kv16_dot_lanes(qbase, (const uint16_t *)Kl + q36_kv_at(m, layer, kvh, t), kvd) * scale;
        } else {
            for (int t = t0; t < tc; t++) {
                const int j = t - t0;
                const uint16_t *krow16 = (const uint16_t *)Kl + q36_kv_at(m, layer, kvh, t);
                int g = 0;
                for (; g + 3 < gq; g += 4) {   /* the key row converted once for four heads (the same bits) */
                    float d4[4];
                    kv16_dot_lanes_x4(d4, qbase + (int64_t)g*hd, qbase + (int64_t)(g + 1)*hd, qbase + (int64_t)(g + 2)*hd,
                                      qbase + (int64_t)(g + 3)*hd, krow16, kvd);
                    for (int q = 0; q < 4; q++) sc[(int64_t)(g + q)*ss + j] = d4[q] * scale;
                }
                for (; g + 1 < gq; g += 2) {
                    float d2[2];
                    kv16_dot_lanes_x2(d2, qbase + (int64_t)g*hd, qbase + (int64_t)(g + 1)*hd, krow16, kvd);
                    sc[(int64_t)g*ss + j]       = d2[0] * scale;
                    sc[(int64_t)(g + 1)*ss + j] = d2[1] * scale;
                }
                if (g < gq) sc[(int64_t)g*ss + j] = kv16_dot_lanes(qbase + (int64_t)g*hd, krow16, kvd) * scale;
            }
        }
    } else {
        for (int t = t0; t < tc; t++) {
            const int j = t - t0;
            const float *krow = (const float *)Kl + q36_kv_at(m, layer, kvh, t);
            int g = 0;
            for (; g + 1 < gq; g += 2) {
                float d2[2];
                dot_f32_lanes_x2(d2, qbase + (int64_t)g*hd, qbase + (int64_t)(g + 1)*hd, krow, kvd);
                sc[(int64_t)g*ss + j]       = d2[0] * scale;
                sc[(int64_t)(g + 1)*ss + j] = d2[1] * scale;
            }
            if (g < gq) sc[(int64_t)g*ss + j] = dot_f32_lanes(qbase + (int64_t)g*hd, krow, kvd) * scale;
        }
    }
    for (int t = tc; t <= qpos; t++) {
        const int j = t - t0;
        const float *krow = Kb + (int64_t)(t - sp0)*KV*kvd;
        int g = 0;
        for (; g + 1 < gq; g += 2) {
            float d2[2];
            dot_f32_lanes_x2(d2, qbase + (int64_t)g*hd, qbase + (int64_t)(g + 1)*hd, krow, kvd);
            sc[(int64_t)g*ss + j]       = d2[0] * scale;
            sc[(int64_t)(g + 1)*ss + j] = d2[1] * scale;
        }
        if (g < gq) sc[(int64_t)g*ss + j] = dot_f32_lanes(qbase + (int64_t)g*hd, krow, kvd) * scale;
    }

    /* 2. Softmax (+ optional Flint sinks) and zero output accumulators */
    for (int g = 0; g < gq; g++) {
        float *scg = sc + (int64_t)g*ss;
        if (l->sinks) {   /* Flint: the head's sink is one more logit in the denominator, with no value */
            float mx = l->sinks[h0 + g];
            for (int j = 0; j < len; j++) if (scg[j] > mx) mx = scg[j];
            float sum = expf(l->sinks[h0 + g] - mx);
            for (int j = 0; j < len; j++) { scg[j] = expf(scg[j] - mx); sum += scg[j]; }
            float inv = 1.f / sum;
            for (int j = 0; j < len; j++) scg[j] *= inv;
        } else softmax_row(scg, len);
        float *cx = cbase + (int64_t)g*hd;
        for (int dd = 0; dd < kvd; dd++) cx[dd] = 0;
    }

    /* 3. PV accumulation: cache rows [t0, tc) then scratch rows [tc, qpos] */
    if (kv16) {
        if (gq == 1) {
            for (int t = t0; t < tc; t++)
                kv16_axpy(cbase, sc[t - t0], (const uint16_t *)Vl + q36_kv_at(m, layer, kvh, t), kvd);
        } else {
            for (int t = t0; t < tc; t++) {
                const int j = t - t0;
                const uint16_t *vrow16 = (const uint16_t *)Vl + q36_kv_at(m, layer, kvh, t);
                int g = 0;
                for (; g + 3 < gq; g += 4)
                    kv16_axpy_x4(cbase + (int64_t)g*hd, cbase + (int64_t)(g + 1)*hd,
                                 cbase + (int64_t)(g + 2)*hd, cbase + (int64_t)(g + 3)*hd,
                                 sc[(int64_t)g*ss + j], sc[(int64_t)(g + 1)*ss + j],
                                 sc[(int64_t)(g + 2)*ss + j], sc[(int64_t)(g + 3)*ss + j], vrow16, kvd);
                for (; g + 1 < gq; g += 2)
                    kv16_axpy_x2(cbase + (int64_t)g*hd, cbase + (int64_t)(g + 1)*hd,
                                 sc[(int64_t)g*ss + j], sc[(int64_t)(g + 1)*ss + j], vrow16, kvd);
                if (g < gq) kv16_axpy(cbase + (int64_t)g*hd, sc[(int64_t)g*ss + j], vrow16, kvd);
            }
        }
    } else {
        for (int t = t0; t < tc; t++) {
            const int j = t - t0;
            const float *vrow = (const float *)Vl + q36_kv_at(m, layer, kvh, t);
            for (int g = 0; g < gq; g++) {
                float a = sc[(int64_t)g*ss + j];
                float *cx = cbase + (int64_t)g*hd;
                for (int dd = 0; dd < kvd; dd++) cx[dd] += a * vrow[dd];
            }
        }
    }
    for (int t = tc; t <= qpos; t++) {
        const int j = t - t0;
        const float *vrow = Vb + (int64_t)(t - sp0)*KV*kvd;
        for (int g = 0; g < gq; g++) {
            float a = sc[(int64_t)g*ss + j];
            float *cx = cbase + (int64_t)g*hd;
            for (int dd = 0; dd < kvd; dd++) cx[dd] += a * vrow[dd];
        }
    }
}

static void attention_scores_ctx(Model *m, Layer *l, int layer,
                                 const float *query, const float *k, const float *vv,
                                 int S, int pos_base, int win, int ring, float *ctx) {
    Cfg *c = &m->c;
    const int H = c->q_heads, KV = c->kv_heads;
    const int q_per_kv = H / KV;
    const Q36Row *mr = m->mux_rows;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (threads < 1) threads = 1;
#endif
    int gq = q_per_kv;
    {
        int64_t want = S == 1 ? (int64_t)threads : (int64_t)4 * threads;
        while (gq > 1 && (int64_t)S * KV * (q_per_kv / gq) < want) {
            int d = gq - 1;
            while (d > 1 && q_per_kv % d) d--;
            gq = d;
        }
        /* For single-token decode, grouping fewer than 4 heads does not beat
         * the single-head static loop's contiguous score stream. */
        if (S == 1 && gq < 4) gq = 1;
    }
    const int nsub = q_per_kv / gq;
    const int kv16 = q36_kv16();
    int max_len = 0;
    for (int s = 0; s < S; s++) {
        int qpos = mr ? mr[s].pos : pos_base + s;
        int t0 = win > 0 && qpos - win + 1 > 0 ? qpos - win + 1 : 0;
        int len = qpos + 1 - t0;
        if (len > max_len) max_len = len;
    }
    /* Pad row stride away from 4 KB multiples to prevent L1 set-aliasing across heads. */
    int sc_stride = (max_len + 15) & ~15;
    if (sc_stride < 16) sc_stride = 16;
    if ((sc_stride & 1023) == 0) sc_stride += 16;
    size_t per_thr = (size_t)gq * (size_t)sc_stride;
    if (gq > 1) {
        size_t need = (size_t)threads * per_thr;
        if (need > m->attn_sc_grp_cap) {
            free(m->attn_sc_grp);
            m->attn_sc_grp = falloc((int64_t)need);
            m->attn_sc_grp_cap = need;
        }
    }
    const int nitems = S * KV * nsub;
    if (S == 1) {
        #pragma omp parallel for schedule(static)
        for (int it = 0; it < nitems; it++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            float *sc = gq == 1 ? m->attn_sc + (int64_t)tid * m->kv_cap
                                : m->attn_sc_grp + (size_t)tid * per_thr;
            attention_task(m, l, layer, query, k, vv, S, pos_base, win, ring,
                           gq, nsub, kv16, sc_stride, sc, ctx, it);
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int it = 0; it < nitems; it++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            float *sc = gq == 1 ? m->attn_sc + (int64_t)tid * m->kv_cap
                                : m->attn_sc_grp + (size_t)tid * per_thr;
            attention_task(m, l, layer, query, k, vv, S, pos_base, win, ring,
                           gq, nsub, kv16, sc_stride, sc, ctx, it);
        }
    }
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
#ifdef COLI_SYCL
    float *const my[3] = { q, k, vv }; const QW *const mw[3] = { &l->q, &l->k, &l->v };
    if (S == 1 && l->qth_q <= 0 && l->qth_k <= 0 && l->qth_v <= 0 && matmul_d_multi(3, my, mw, x, D, 0, NULL, NULL, NULL)) { /* one region */ }
    else
#endif
    {
        if (!qtd_batch(l->qth_q, q, x, S, D, q_out))   matmul_d(q, x, &l->q, S, D, q_out);
        if (!qtd_batch(l->qth_k, k, x, S, D, kv_out))  matmul_d(k, x, &l->k, S, D, kv_out);
        if (!qtd_batch(l->qth_v, vv, x, S, D, kv_out)) matmul_d(vv, x, &l->v, S, D, kv_out);
    }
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
    /* The rows before the step's: still in the ring. ring_pos is every sliding layer's, and the
     * first one writes the step's rows into it after its scores: a step longer than the spare
     * rows has overwritten there the window before pos_base, which the next sliding layers still
     * hold, unwritten, in their own buffers. So a step's own check is the first sliding layer's;
     * a multiplexed row's is its own position, a few rows of one conversation at most. */
    else if (mr || layer == q36_first_ring_layer(m))
        for (int s = 0; s < (mr ? S : 1); s++) {
            int p = mr ? mr[s].pos : pos_base;
            if (!q36_ring_holds(mr ? mr[s].seq->ring_pos : m->ring_pos, ring, p - win + 1, p)) {
                fprintf(stderr, "[qwen36] layer %d: the KV ring no longer holds the window before position %d "
                                "(a rewind past its %d spare rows)\n", layer, p, ring - win);
                exit(1);
            }
        }
    float *ctx = falloc((int64_t)S*H*hd);
    attention_scores_ctx(m, l, layer, query, k, vv, S, pos_base, win, ring, ctx);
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
#ifdef COLI_SYCL
            float *const my[2] = { g, u }; const QW *const mw[2] = { &l->sh_g, &l->sh_u };
            if (l->qth_shg <= 0 && l->qth_shu <= 0 && matmul_d_multi(2, my, mw, xs, D, 0, NULL, NULL, NULL)) { /* one region */ }
            else
#endif
            {
                if(!qtd(l->qth_shg,g,xs,D,I)) matmul_d(g,xs,&l->sh_g,1,D,I);
                if(!qtd(l->qth_shu,u,xs,D,I)) matmul_d(u,xs,&l->sh_u,1,D,I);
            }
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
 * into it through the one statement of xf_moe_sum, val*expert in rank order, so
 * every cut produces the same bits. A pair run used to go through a zeroed
 * buffer and a second add: two roundings where the fused multiply-add of an
 * FMA build does one, and cap=1 moved the logits in their last bits.
 * A run is sized on the slots that are not pinned (every pinned slot counts as
 * taken, whether or not the run routes to it), so the experts it holds are the
 * most recently used ones and the next load evicts what a token-at-a-time pass
 * would have evicted: the same loads, the same evictions, no pinned expert
 * given up for a run. A step two of whose pairs or more ask for an expert the cache
 * lacks goes by moe_xf_jobs instead. */
#define QWEN_XF_ROWS 256   /* rows per run at most: about 31 MB of scratch on the 35B */

#define QWEN_XF_JOB 64     /* rows a thread computes of one expert before it looks for more work */

/* Q36_EXPERT_JOBS=0: a step's experts in token order, one read after the other */
static int expert_jobs_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("Q36_EXPERT_JOBS"); on = !(e && *e == '0'); } return on; }
/* How many of the pairs idx[0 .. n) ask for an expert the layer's cache lacks. The ones it holds are dated
 * on the way, from the last pair to the first: a read then evicts none of them before the one needed last. */
static int xf_lacking(Model *m, int layer, const int *idx, int n) {
    int lacking = 0;
    pthread_mutex_lock(&g_pilot_mx);
    for (int i = n - 1; i >= 0; i--) {
        Slot *s = idx[i] < 0 ? NULL : slot_indexed(m, layer, idx[i]);
        if (s) s->used = ++m->clock;
        else lacking += idx[i] >= 0;
    }
    pthread_mutex_unlock(&g_pilot_mx);
    return lacking;
}

/* A block of a step's rows on its way through expert_jobs_run. */
typedef struct {
    Model *m; int layer, D, F, K, rows, mode;
    const float *x; void *act;     /* [rows * D], and as the kernels take them */
    float *ctb; int *at;           /* the pairs' outputs, and where each pair's is */
    char *scratch; size_t each;    /* a thread's part of it */
    uint64_t clock;                /* the LRU date of the block's heat 0 */
} XfStep;
static void *xf_step_hold(void *ctx, int eid) { XfStep *b = ctx; Slot *s; expert_fetch(b->m, b->layer, eid, &s, 2); return s; }
static void xf_step_release(void *ctx, void *slot, int heat) {
    pthread_mutex_lock(&g_pilot_mx);
    ((Slot *)slot)->used = ((XfStep *)ctx)->clock + (uint64_t)heat;
    pthread_mutex_unlock(&g_pilot_mx);
    slot_release(slot);
}
static void xf_step_compute(void *ctx, void *slot, const ExpertJobs *w, int at, int n, int thread) {
    XfStep *b = ctx;
    const XfExpert ex = xf_slot_expert(b->m, slot), *exp[QWEN_XF_JOB];
    int row[QWEN_XF_JOB], id[QWEN_XF_JOB];
    for (int i = 0; i < n; i++) {
        const int pair = w->pair[at + i];
        row[i] = pair / b->K; id[i] = 0; exp[i] = &ex; b->at[pair] = at + i;
    }
    xf_pairs_compute(b->ctb + (int64_t)at * b->D, b->x, b->act, b->rows, row, (size_t)n, 1, b->D, b->F, id, exp, b->mode, b->scratch + (size_t)thread * b->each);
}

/* A step that asks more than once for experts the layer's cache lacks. In token order they are read one
 * after the other, each before anything computes, and a prompt whose experts the cache has no room for
 * evicts and reads them again for as long as the step runs. Here each is read once a block of rows, and
 * the team's threads take an expert each: read, unpack, compute (expert_jobs.h; PF_CHUNK reads at a time
 * where it is set, one with PAR_LOAD=0). The outputs wait in ctb, a row a pair, and join
 * out in rank order through the statement every cut goes through (xf_moe_sum): the same bits. */
static void moe_xf_jobs(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, F = c->inter, E = c->n_experts, T = expert_jobs_team();
    const int B = S <= QWEN_XF_ROWS ? S : expert_jobs_rows(S, QWEN_XF_ROWS, (double)K * D * sizeof(float), mem_available_gb() * 1e9);
    const int most = S < QWEN_XF_JOB ? S : QWEN_XF_JOB;   /* a row asks for an expert once */
    /* the preload's loaders skip the one expert the engine says it is reading (g_pl_engine) */
    const int loaders = g_pl_on && __atomic_load_n(&g_pl_done, __ATOMIC_ACQUIRE) < g_pl_threads;
    const int reads = !par_load_on() || loaders ? 1 : getenv("PF_CHUNK") ? pf_chunk() : T;
    XfStep b = { .m = m, .layer = layer, .D = D, .F = F, .K = K, .mode = xf_run_mode(m), .each = xf_pairs_scratch_bytes((size_t)most, F) };
    uint8_t *resident = malloc((size_t)E);
    b.ctb = falloc((int64_t)B * K * D); b.at = malloc(sizeof(int) * (size_t)B * K);
    b.act = malloc(xf_rows_bytes(B, D)); b.scratch = malloc(b.each * (size_t)T);
    int ok = resident && b.at && b.act && b.scratch;
    const ExpertJobsOps ops = { &b, xf_step_hold, xf_step_release, xf_step_compute, now_s };
    ExpertJobsTime spent = { 0, 0 };
    for (int s0 = 0; s0 < S && ok; s0 += B) {
        const int *want = idx + (int64_t)s0 * K;
        b.rows = S - s0 < B ? S - s0 : B; b.x = x + (int64_t)s0 * D;
        xf_rows_act(b.act, b.x, b.rows, D, b.mode);
        LCache *lc = &m->cache[layer];
        int room = lc->cap;                    /* the slots the block's reads take in turn: not the pinned ones */
        pthread_mutex_lock(&g_pilot_mx);
        for (int i = 0; i < lc->n; i++) room -= lc->slots[i].pinned != 0;
        for (int e = 0; e < E; e++) resident[e] = slot_indexed(m, layer, e) != NULL;
        /* what PILOT still has queued for the layer: the block reads it now, and it would be read twice */
        if (m->is_queued) memset(m->is_queued + (size_t)layer * E, 0, (size_t)E);
        b.clock = m->clock + 1; m->clock += (uint64_t)E;
        pthread_mutex_unlock(&g_pilot_mx);
        ExpertJobs w;
        ok = expert_jobs_plan(&w, want, b.rows * K, E, resident);
        for (int j = w.resident; j < w.n; j++) room -= m->is_pinned[(size_t)layer * E + w.expert[j]] != 0;   /* read once, theirs from then on */
        /* the free slots its reads fill get their buffers here: buffers from the loaders' own malloc
         * arenas made every later token slower (q36_preload_start) */
        pthread_mutex_lock(&g_pilot_mx);
        for (int i = lc->n; i < lc->cap && i < lc->n + w.n - w.resident; i++) slot_ensure_allocated(m, &lc->slots[i]);
        if (ok) m->hits += (uint64_t)(w.first[w.n] - w.n);   /* the experts' other pairs find them in RAM */
        pthread_mutex_unlock(&g_pilot_mx);
        ok = ok && expert_jobs_run(&w, &ops, room < 1 ? 1 : room, most, reads, &spent);
        if (ok) xf_moe_sum(out + (int64_t)s0 * D, b.rows, K, D, want, val + (int64_t)s0 * K, NULL, b.ctb, b.at);
        expert_jobs_free(&w);
    }
    if (!ok) { fprintf(stderr, "OOM moe_xf_jobs\n"); exit(1); }
    /* the disk's part of the step is what it took beyond its compute: the threads' reads overlap */
    pthread_mutex_lock(&g_pilot_mx); m->t_disk += spent.waited; pthread_mutex_unlock(&g_pilot_mx);
    if (tm_on() && S == 1) { g_xf_load += spent.waited * 1e3; g_xf_run += spent.compute * 1e3; }
    free(resident); free(b.ctb); free(b.at); free(b.act); free(b.scratch);
}

static void moe_xf_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, F = c->inter;
    if (expert_jobs_on() && xf_lacking(m, layer, idx, S * K) > 1) { moe_xf_jobs(m, layer, x, S, out, idx, val); return; }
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

#if defined(COLI_SYCL) && defined(COLI_CUDA)
#include "qwen36_sycl_route.h"
#endif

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
    gq_rows_i8(x->hg, e->gqe, I, D, x->sg ? x->sg[e->eid] : 1.f, e->t8, e->t8s);
    gq_rows_i8(x->hu, e->gqe + x->hb_g, I, D, x->su ? x->su[e->eid] : 1.f, e->t8 + n, e->t8s + n / 32);
    gq_rows_i8(x->hd, e->gqe + x->hb_g + x->hb_u, D, I, x->sd ? x->sd[e->eid] : 1.f, e->t8 + 2 * n, e->t8s + 2 * (n / 32));
    e->t8_eid = e->eid + 1;
}
static int g_vk_gguf_raw;   /* the tier holds the GGUF experts' blocks as the file has them (blockdec.glsl) */
/* A GGUF expert as the file has it, gate | up | down at 0, eb_g, eb_g + eb_u, for a device
 * that reads the file's rows (the Vulkan tier, the CUDA tier): gqe itself, or when the slot
 * holds the rows interleaved by 16 for the CPU, a copy back in e->t8, made once per expert */
static const uint8_t *gq_slot_file_rows(Model *m, int layer, Slot *e) {
    const GqExp *x = &m->gqx[layer];
    if (!gguf_expert_ilv(x)) return e->gqe;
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
            if (ht[k] != ft[k]) gq_r16_unpack(ht[k], b + fo[k], e->gqe + ho[k], rows[k], cols[k]);
            else memcpy(b + fo[k], e->gqe + ho[k], (size_t)fb[k]);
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
static void moe_vk_gq_cpu(Model *m, int layer, const float *x, int S, const int *idx,
                          const uint8_t *want, float *ctb) {
    Cfg *c = &m->c; int D = q36_eh(c), K = c->topk, I = c->inter;
    const GqExp *gx = &m->gqx[layer];
    float *G = falloc(I), *U = falloc(I);
    for (int i = 0; i < S * K; i++) {
        if (idx[i] < 0 || !want[i]) continue;
        const float *xs = x + (int64_t)(i / K) * D; float *y = ctb + (int64_t)i * D;
        Slot *e = expert_hold(m, layer, idx[i]);
        gq_matmul(G, xs, e->gqe, gx->hg, 1, D, I);
        gq_matmul(U, xs, e->gqe + gx->hb_g, gx->hu, 1, D, I);
        float sg = gx->sg ? gx->sg[idx[i]] : 1.f, su = gx->su ? gx->su[idx[i]] : 1.f;
        for (int j = 0; j < I; j++) { float gv = G[j] * sg; G[j] = (gv / (1.f + expf(-gv))) * (U[j] * su); }
        gq_matmul(y, G, e->gqe + gx->hb_g + gx->hb_u, gx->hd, 1, I, D);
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
 * (prefill), and an expert is only referenced while it is being computed, so
 * any cache capacity works. out += sum_k val * expert(x). */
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
/* the rows moe_gq_decode reads at once: rows interleaved by 16 (q36_gq_held) a group at a time, and
 * then every matrix's rows by 16; the file's rows by eight where all three types have gq_rows_f8 */
static int moe_gq_unit(const GqExp *gx, int D, int I) {
    return gguf_expert_ilv(gx) ? 16 : I % 8 == 0 && D % 8 == 0 && gq_f8_ok(gx->hg, D) && gq_f8_ok(gx->hu, D) && gq_f8_ok(gx->hd, I) ? 8 : 1;
}
/* GQ_Q8K (on): a decode step's Q4_K / Q5_K / Q6_K experts against a Q8_K activation (gq_dot_q8k), the reference engine's
 * CPU dots: a 256-block's scales in integers and one float multiply (an E-core of an i5-13500, Qwen3.6's 2048 x 512 experts:
 * 0.249 ms an expert against 0.339). The activation's codes take one scale a 256, not a 32: the logits move by rounding.
 * 0: gq_act's codes and gq_rows_f8 */
static int gq_q8k_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("GQ_Q8K"); on = !(e && *e == '0'); }
    return on;
}
static int moe_gq_decode(Model *m, int layer, const float *x, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, I = c->inter;
    const GqExp *gx = &m->gqx[layer];
    if (m->cache[layer].cap < K || K > 64 || !gq_int_ok(gx->hg, D) || !gq_int_ok(gx->hu, D) || !gq_int_ok(gx->hd, I)) return -1;
    const int u0 = moe_gq_unit(gx, D, I);
    const int q8k = u0 != 16 && gq_q8k_on() && gq_q8k_type(gx->hg) && gq_q8k_type(gx->hu) && gq_q8k_type(gx->hd) && D % 256 == 0 && I % 256 == 0;
    const int u = q8k ? 8 : u0;
    if (u == 16 && (I % 16 || D % 16)) return -1;
    if (q8k && (I % 8 || D % 8)) return -1;
    ColiExpertStore store = q36_gq_expert_store(m);
    ColiExpertView ev[64]; int ids[64]; float w[64]; int n = 0;
    for (int k = 0; k < K; k++) if (idx[k] >= 0) { ids[n] = idx[k]; w[n] = val[k]; n++; }
    /* moe() runs on the engine's thread; the worker threads get these through
     * the local pointers below (thread-local storage here would hand each
     * worker its own empty copy) */
    static gq_act ax_s, ah_s; static float *GU_s, *H_s, *Y_s; static int cap;
    gq_act *pax = &ax_s, *pah = &ah_s;
    if (n * 2 * I > cap || n * D > cap) {
        free(GU_s); free(H_s); free(Y_s); cap = (2 * I > D ? 2 * I : D) * 64;
        GU_s = falloc((int64_t)cap); H_s = falloc((int64_t)cap); Y_s = falloc((int64_t)cap);
    }
    float *GU = GU_s, *H = H_s, *Y = Y_s;
    static gq_q8k *q8_s; static int q8cap;
    if (q8k && D / 256 + 64 * (I / 256) > q8cap) {
        free(q8_s); q8cap = D / 256 + 64 * (I / 256);
        if (!(q8_s = malloc((size_t)q8cap * sizeof *q8_s))) { q8cap = 0; return -1; }
    }
    gq_q8k *xq = q8_s, *hq = q8k ? q8_s + D / 256 : NULL;
    if (q8k) gq_q8k_set(x, D, xq);
    else if (gq_act_set(pax, x, 1, D)) return -1;
    const int64_t rbg = gq_row_bytes(gx->hg, D), rbu = gq_row_bytes(gx->hu, D), rbd = gq_row_bytes(gx->hd, I);
    const int gI = I / u, gD = D / u;
    /* the token's misses read concurrently (expert_fetch loads outside its lock, as the PILOT worker
     * does), each leased until the step is done: a PILOT load (the lookahead's or the next layer's)
     * picks its victim among the slots nobody computes from, so it cannot take one of these */
    #pragma omp parallel for schedule(dynamic, 1) if (par_load_on() && n > 1)
    for (int k = 0; k < n; k++) q36_gq_expert_acquire(&store, layer, ids[k], &ev[k]);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n * 2 * gI; r++) {
        int k = r / (2 * gI), rr = (r % (2 * gI)) * u;
        const uint8_t *wg = ev[k].gate.data, *wu = ev[k].up.data;
        if (q8k) {
            float *y = GU + (int64_t)k * 2 * I + rr;
            if (rr < I) for (int j = 0; j < u; j++) y[j] = gq_dot_q8k(gx->hg, D, wg + (int64_t)(rr + j) * rbg, xq);
            else        for (int j = 0; j < u; j++) y[j] = gq_dot_q8k(gx->hu, D, wu + (int64_t)(rr - I + j) * rbu, xq);
        } else
        if (rr < I) gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, wg + (int64_t)rr * rbg, gx->hg, D);
        else        gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, wu + (int64_t)(rr - I) * rbu, gx->hu, D);
    }
    for (int k = 0; k < n; k++) {
        float *g = GU + (int64_t)k * 2 * I, *u = g + I; float *h = H + (int64_t)k * I;
        if (gx->sg) for (int i = 0; i < I; i++) g[i] *= gx->sg[ids[k]];
        if (gx->su) for (int i = 0; i < I; i++) u[i] *= gx->su[ids[k]];
        for (int i = 0; i < I; i++) { float gv = g[i]; h[i] = (gv / (1.f + expf(-gv))) * u[i]; }
    }
    if (q8k) for (int k = 0; k < n; k++) gq_q8k_set(H + (int64_t)k * I, I, hq + (int64_t)k * (I / 256));
    else if (gq_act_set(pah, H, n, I)) { for (int k = 0; k < n; k++) coli_expert_release(&store, &ev[k]); return -1; }   /* row k of ah is expert k's hidden */
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n * gD; r++) {
        int k = r / gD, o = (r % gD) * u;
        if (q8k) {
            const uint8_t *wd = (const uint8_t *)ev[k].down.data + (int64_t)o * rbd;
            for (int j = 0; j < u; j++) Y[(int64_t)k * D + o + j] = gq_dot_q8k(gx->hd, I, wd + (int64_t)j * rbd, hq + (int64_t)k * (I / 256));
            continue;
        }
        gq_act one = *pah; one.S = 1; one.q = pah->q + (int64_t)k * I; one.d = pah->d + (int64_t)k * (I / 32); one.s = pah->s + (int64_t)k * (I / 16);
        one.l4 = pah->l4 ? pah->l4 + (int64_t)k * (I / 4) : NULL;
        gq_rows_u(Y + (int64_t)k * D + o, u, &one, (const uint8_t *)ev[k].down.data + (int64_t)o * rbd, gx->hd, I);
    }
    for (int k = 0; k < n; k++) coli_expert_release(&store, &ev[k]);
    /* accumulate in expert-id order, as moe_gq_run's row path below does (it walks the experts
     * e = 0..E-1): the same sums in the same order, so a decode step's logits are those of the
     * row path bit for bit (measured: 64 tokens of Qwen3.6 UD-Q4_K_M, GQ_NODECODE=0 against 1,
     * identical dumps; with GQ_Q8K's dots, the K-quant products are no longer the row path's,
     * GQ_Q8K=0 keeps that). The planar-int4 and int8 paths (expert_ffn.h's xf_moe_run, moe_ex) and
     * the device chains sum a token's experts in RANK order instead; a GGUF container and an
     * int4 container therefore round the MoE sum differently, each consistently. */
    int ord[64]; for (int k = 0; k < n; k++) ord[k] = k;
    for (int a = 1; a < n; a++) { int v = ord[a], b = a; while (b > 0 && ids[ord[b - 1]] > ids[v]) { ord[b] = ord[b - 1]; b--; } ord[b] = v; }
    for (int j = 0; j < n; j++) {
        int k = ord[j]; float *ys = Y + (int64_t)k * D;
        if (gx->sd) for (int d = 0; d < D; d++) ys[d] *= gx->sd[ids[k]];
        if (m->L[layer].post_en) rmsnorm_scaled(ys, ys, m->L[layer].post_en, D, c->post_eps);   /* Muse Spark */
        for (int d = 0; d < D; d++) out[d] += w[k] * ys[d];
    }
    return 0;
}

static int moe_gq_par_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MOE_GQ_PAR"); on = !(e && *e == '0'); }
    return on;
}
static void moe_gq_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, I = c->inter, E = c->n_experts;
    const GqExp *gx = &m->gqx[layer];
    static int nodec = -1; if (nodec < 0) { const char *e = getenv("GQ_NODECODE"); nodec = e && *e == '1'; }
    if (S == 1 && !nodec && !moe_gq_decode(m, layer, x, out, idx, val)) return;
    int *cnt = calloc((size_t)E + 1, sizeof(int)), *tok = malloc(sizeof(int) * (size_t)S * K);
    float *wt = falloc((int64_t)S * K);
    for (int r = 0; r < S * K; r++) if (idx[r] >= 0) cnt[idx[r] + 1]++;
    for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];            /* start offsets */
    int *fill = malloc(sizeof(int) * (size_t)E); memcpy(fill, cnt, sizeof(int) * (size_t)E);
    for (int r = 0; r < S * K; r++) if (idx[r] >= 0) { int p = fill[idx[r]]++; tok[p] = r / K; wt[p] = val[r]; }
    int nmax = 0; for (int e = 0; e < E; e++) { int n = cnt[e + 1] - cnt[e]; if (n > nmax) nmax = n; }
    float *X = falloc((int64_t)nmax * D), *G = falloc((int64_t)nmax * I), *U = falloc((int64_t)nmax * I), *Y = falloc((int64_t)nmax * D);
    gq_act act, ah; memset(&act, 0, sizeof act); memset(&ah, 0, sizeof ah);
    /* a speculative verify's rows (S <= GQ_EXACT_ROWS) read the experts as a decode step does, the
     * file's rows by eight where moe_gq_decode does: a row's bits are then a plain step's (#2874) */
    const int f8 = S <= GQ_EXACT_ROWS && moe_gq_unit(gx, D, I) == 8;
    ColiExpertStore store = q36_gq_expert_store(m);
    /* the experts this chunk needs, in order; misses of the next PF_CHUNK of them are read
     * concurrently before their compute (bounded well below cap so nothing prefetched is
     * evicted before it is used: prefetched slots carry the newest LRU clocks) */
    int *need = malloc(sizeof(int) * (size_t)E), nn = 0;
    for (int e = 0; e < E; e++) if (cnt[e + 1] - cnt[e]) need[nn++] = e;
    int pf = pf_chunk(); { int capl = m->cache[layer].cap; if (pf > capl / 2) pf = capl / 2 > 0 ? capl / 2 : 1; }
    const int ahead = pf_ahead_on() && m->is_queued != NULL;
    if (ahead) ensure_pilot_worker_started(m);
    for (int i0 = 0; i0 < nn; i0 += pf) {
        const int i1 = i0 + pf < nn ? i0 + pf : nn;
        if (par_load_on() && i1 - i0 > 1) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int i = i0; i < i1; i++) { Slot *t; expert_get(m, layer, need[i], &t); }
        }
        if (ahead) { const int j1 = i1 + pf < nn ? i1 + pf : nn; for (int j = i1; j < j1; j++) pilot_enqueue(m, layer, need[j]); }
    for (int ii = i0; ii < i1; ii++) {
        const int e = need[ii];
        int n = cnt[e + 1] - cnt[e]; if (!n) continue;
        const int *tl = tok + cnt[e]; const float *wl = wt + cnt[e];
        ColiExpertView ev; q36_gq_expert_acquire(&store, layer, e, &ev);   /* leased: the lookahead's PILOT loads may not evict it mid-matmul */
        const uint8_t *wg = ev.gate.data, *wu = ev.up.data, *wd = ev.down.data;
        /* the expert's loops past its matmuls over the threads too (MOE_GQ_PAR, on): its rows' gather, the
         * activation and the sum. A prompt's team waited on them, an expert at a time: a quarter of a Coder
         * prompt's samples in libgomp. A row is a token of its own within one expert, so each output's sum
         * keeps its order (the experts one after the other), and every element's arithmetic is its own. */
        const int par = moe_gq_par_on() && n > 1;
        #pragma omp parallel for schedule(static) if (par)
        for (int r = 0; r < n; r++) memcpy(X + (int64_t)r * D, x + (int64_t)tl[r] * D, sizeof(float) * (size_t)D);
        const int ex = f8 && !gq_act_set(&act, X, n, D);
        if (ex) {
            const int64_t rbg = gq_row_bytes(gx->hg, D), rbu = gq_row_bytes(gx->hu, D);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < 2 * (I / 8); r++) {
                if (r < I / 8) gq_rows_f8(G + 8 * r, I, &act, wg + (int64_t)8 * r * rbg, rbg, gx->hg, D, 8);
                else gq_rows_f8(U + 8 * (r - I / 8), I, &act, wu + (int64_t)8 * (r - I / 8) * rbu, rbu, gx->hu, D, 8);
            }
        } else if (gq_int_ok(gx->hg, D) && gq_int_ok(gx->hu, D) && !gq_act_set(&act, X, n, D))
            gq_matmul2_act(G, wg, gx->hg, U, wu, gx->hu, &act, I);   /* x quantized once */
        else {
            gq_matmul(G, X, wg, gx->hg, n, D, I);
            gq_matmul(U, X, wu, gx->hu, n, D, I);
        }
        {
            const float sgv = gx->sg ? gx->sg[e] : 1.f, suv = gx->su ? gx->su[e] : 1.f;
            const int64_t nq = (int64_t)n * I;
            #pragma omp parallel for schedule(static) if (par)
            for (int64_t q = 0; q < nq; q++) {
                if (gx->sg) G[q] *= sgv;
                if (gx->su) U[q] *= suv;
                float gv = G[q]; G[q] = (gv / (1.f + expf(-gv))) * U[q];
            }
        }
        if (ex && !gq_act_set(&ah, G, n, I)) {
            const int64_t rbd = gq_row_bytes(gx->hd, I);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < D / 8; r++) gq_rows_f8(Y + 8 * r, D, &ah, wd + (int64_t)8 * r * rbd, rbd, gx->hd, I, 8);
        } else
        gq_matmul(Y, G, wd, gx->hd, n, I, D);
        coli_expert_release(&store, &ev);
        #pragma omp parallel for schedule(static) if (par)
        for (int r = 0; r < n; r++) {
            float *ys = Y + (int64_t)r * D;
            if (gx->sd) for (int d = 0; d < D; d++) ys[d] *= gx->sd[e];
            if (m->L[layer].post_en)   /* Muse Spark: every expert's output scaled, then normalised */
                rmsnorm_scaled(ys, ys, m->L[layer].post_en, D, c->post_eps);
            float *os = out + (int64_t)tl[r] * D; const float w = wl[r];
            for (int d = 0; d < D; d++) os[d] += w * ys[d];
        }
    }
    }
    free(need);
    gq_act_free(&act); gq_act_free(&ah);
    free(cnt); free(tok); free(wt); free(fill); free(X); free(G); free(U); free(Y);
}

/* moe_ex: logits_in (the router's raw rows, S x E) when the caller already has them,
 * else NULL and the router runs here; routed_only = 1 leaves the shared expert out,
 * so `out` gets the routed experts' rank-order sum alone (the Vulkan dense chain runs
 * the router and the shared expert on the device and adds them there). moe() is
 * moe_ex(..., NULL, 0): the same operations in the same order as before. */
#ifdef COLI_CUDA
static int q36cc_skip_tier_scan(Model *m);
#endif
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
#if defined(COLI_SYCL) && defined(COLI_CUDA)
    const int batch = use_qt && routed_only && S >= 32 && S <= 4096 && K <= 32 &&
        !g_gguf && !c->muse && !l->post_en && !qt_streaming() && xf_mode(m) &&
        m->cache[layer].cap >= E && q36_route_mode() != QR_LEGACY;
    if (batch) { use_qt = 0; use_xf = 1; }
#endif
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
            int skip_full_scan = 0;
#ifdef COLI_CUDA
            skip_full_scan = q36cc_skip_tier_scan(m);
#endif
            uint32_t qmask = qt_issue_mode(layer, idx, K, xs, skip_full_scan);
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
                fprintf(stderr,"qwen36: " COLI_GPU_W " expert collection failed at layer %d; stopping inference\n",layer);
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
    if (use_xf) {
#if defined(COLI_SYCL) && defined(COLI_CUDA)
        if (batch) q36_route_batch(m, layer, x, S, out, xidx, xval);
        else
#endif
            moe_xf_run(m, layer, x, S, out, xidx, xval);
        free(xidx); free(xval);
    }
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
        int gpu_block = 0;
        if (qt_dnproj_ready(layer)) {   /* prism.hadamard: qkv and z read the same rotated rows */
            float *xr = q36_hd_copy(&l->dn_qkv, xb, rows, H);
            gpu_block = qt_dnproj_matmul_batch(layer, qkvz, xr ? xr : xb, rows, H, proj_dim);
            free(xr);
        }
#ifdef COLI_SYCL
        float *const my[2] = { qkvb, zb }; const QW *const mw[2] = { &l->dn_qkv, &l->dn_z };
        float *const fy[2] = { bb, ab }; const float *const fw[2] = { l->dn_b, l->dn_a }; const int fO[2] = { vh, vh };
        if (gpu_block || rows != 1 || !matmul_d_multi(2, my, mw, xb, H, 2, fy, fw, fO))
#endif
        {
            if (!gpu_block) {
                matmul_d(qkvb, xb, &l->dn_qkv, rows, H, conv_dim);
                matmul_d(zb,   xb, &l->dn_z,   rows, H, value_dim);
            }
            matmul(bb, xb, l->dn_b, rows, H, vh);
            matmul(ab, xb, l->dn_a, rows, H, vh);
        }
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
#ifdef COLI_SYCL
        /* A one-row step with no snapshot to take: the conv + ring advance by channel, then the
         * l2norm, the recurrence and the gated norm by head, in one parallel region (two loops).
         * Every channel and every head is computed alone with the operations in the order of the
         * serial code below: the same bits. */
        if (!dbg && base + r >= m->snap_rows && kdim <= 512 && vdim <= 512) {
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (int cc = 0; cc < conv_dim; cc++) {
                    const float *w = l->dn_conv + (int64_t)cc * convk;
                    float *rg = ring + (int64_t)cc * (convk - 1);
                    float acc = 0.f;
                    for (int kk = 0; kk < convk - 1; kk++) acc += w[kk] * rg[kk];
                    acc += w[convk - 1] * qkv[cc];
                    conv_out[cc] = acc / (1.f + expf(-acc));   /* silu */
                    for (int kk = 0; kk < convk - 2; kk++) rg[kk] = rg[kk + 1];
                    rg[convk - 2] = qkv[cc];
                }
                #pragma omp for schedule(static)
                for (int h = 0; h < vh; h++) {
                    float qh[512], kh[512], kvl[512], dl[512], ov[512];
                    const int vk_idx = g_dn_tiled ? h % vk : h / rep;
                    memcpy(qh, conv_out + (int64_t)vk_idx * kdim, kdim * sizeof(float));
                    memcpy(kh, conv_out + key_dim_tot + (int64_t)vk_idx * kdim, kdim * sizeof(float));
                    double sq = 1e-6; for (int d = 0; d < kdim; d++) sq += (double)qh[d] * qh[d];
                    double nq = sqrt(sq);
                    for (int d = 0; d < kdim; d++) qh[d] = (float)((double)qh[d] / nq * scale);
                    double sk = 1e-6; for (int d = 0; d < kdim; d++) sk += (double)kh[d] * kh[d];
                    double nk = sqrt(sk);
                    for (int d = 0; d < kdim; d++) kh[d] = (float)((double)kh[d] / nk);
                    float *Sh = rec + (int64_t)h * kdim * vdim;
                    float egh = expf(gg[h]);
                    for (int t = 0; t < kdim * vdim; t++) Sh[t] *= egh;
                    const float *vd = conv_out + 2 * key_dim_tot + (int64_t)h * vdim;
                    for (int vv = 0; vv < vdim; vv++) kvl[vv] = 0.f;
                    for (int kk = 0; kk < kdim; kk++) {
                        float kkd = kh[kk]; const float *Sr = Sh + (int64_t)kk * vdim;
                        for (int vv = 0; vv < vdim; vv++) kvl[vv] += kkd * Sr[vv];
                    }
                    for (int vv = 0; vv < vdim; vv++) dl[vv] = (vd[vv] - kvl[vv]) * beta[h];
                    for (int kk = 0; kk < kdim; kk++) {
                        float kkd = kh[kk]; float *Sr = Sh + (int64_t)kk * vdim;
                        for (int vv = 0; vv < vdim; vv++) Sr[vv] += kkd * dl[vv];
                    }
                    for (int vv = 0; vv < vdim; vv++) ov[vv] = 0.f;
                    for (int kk = 0; kk < kdim; kk++) {
                        float qkd = qh[kk]; const float *Sr = Sh + (int64_t)kk * vdim;
                        for (int vv = 0; vv < vdim; vv++) ov[vv] += qkd * Sr[vv];
                    }
                    const float *zr = z + (int64_t)h * vdim;
                    const float *w = l->dn_norm;
                    double ms = 0; for (int d = 0; d < vdim; d++) ms += (double)ov[d] * ov[d];
                    float rr = 1.f / sqrtf((float)(ms / vdim) + c->eps);
                    for (int d = 0; d < vdim; d++) {
                        float val = ov[d] * rr * w[d];
                        outr[(int64_t)h * vdim + d] = val * zr[d] / (1.f + expf(-zr[d]));
                    }
                }
            }
            if (tm_on() && S==1){ double t=tm_now(); g_dn_sub[1]+=t-_d0; _d0=t; }
            goto dn_row_done;
        }
#endif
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
        #pragma omp parallel for schedule(static)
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
#ifdef COLI_SYCL
        dn_row_done:;
#endif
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

#ifdef COLI_CUDA
/* Time the path the resident chain actually runs: device inputs/outputs, ten
 * distinct weights and one completion per batch. No tensor or buffer survives
 * the probe. Keep the context: shutting it down also ends frame profiling.
 * 0: legacy probe requested/unavailable; 1: measured; -1: GPU operation failed.
 * A failure must not start another probe or silently continue on the device. */
static int trunk_probe_chain(QW **cw, int nc, int dev, const float *x, float *y,
                             double *gpu, double *cpu) {
    const char *e = getenv("COLI_TRUNK_PROBE_PIPE"), *chain = getenv("COLI_CUDA_CHAIN");
#ifdef COLI_SYCL
    int enabled = !(e && *e == '0');
#else
    int enabled = e && *e == '1';   /* other backends keep their measured policy */
#endif
    if (!enabled || (chain && *chain == '0')) return 0;
    const ColiCudaChainOps *op = coli_cuda_chain_ops();
    if (!op || op->size < CC_OPS_BASE_SIZE) return 0;
    int I = cw[0]->I, O = cw[0]->O, ok = 0;
    ColiCudaTensor *t[10] = {0};
    CcBuf *xb = NULL, *yb = NULL;
    if (!op->init(dev)) goto done;
    for (int k = 0; k < nc; k++)
        if (!coli_cuda_tensor_upload(&t[k], cw[k]->q, cw[k]->sc, 1, I, O, dev)) goto done;
    xb = op->buf((size_t)I * sizeof(float), CC_DEV);
    if (!xb) goto done;
    yb = op->buf((size_t)O * sizeof(float), CC_DEV);
    if (!yb || !op->begin() || !op->write(xb, 0, x, (size_t)I * sizeof(float)) || !op->submit(1)) goto done;
    *gpu = *cpu = 1e30;
    for (int r = 0; r < 3; r++) {
        if (!op->begin()) goto done;
        for (int k = 0; k < 3; k++)
            if (!op->matmul(t[(7 + k) % nc], xb, 0, yb, 0, 1)) goto done;
        if (!op->submit(1)) goto done;
        double t0 = now_s();
        if (!op->begin()) goto done;
        for (int k = 0; k < 10; k++)
            if (!op->matmul(t[k % nc], xb, 0, yb, 0, 1)) goto done;
        if (!op->submit(1)) goto done;
        double tg = (now_s() - t0) / 10;
        for (int k = 0; k < 3; k++) matmul_q(y, x, cw[(7 + k) % nc]->q, cw[(7 + k) % nc]->sc, I, O);
        t0 = now_s();
        for (int k = 0; k < 10; k++) matmul_q(y, x, cw[k % nc]->q, cw[k % nc]->sc, I, O);
        double tc = (now_s() - t0) / 10;
        if (tg < *gpu) *gpu = tg;
        if (tc < *cpu) *cpu = tc;
    }
    ok = 1;
done:
    /* free waits for readers even if recording failed before submit. */
    if (xb) op->free(xb);
    if (yb) op->free(yb);
    for (int k = 0; k < nc; k++) if (t[k]) coli_cuda_tensor_free(t[k]);
    if (!ok) fprintf(stderr, "[place] resident-chain probe failed; stopping startup\n");
    return ok ? 1 : -1;
}
#endif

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
 * legacy probe's copy stays resident (one projection, 16 MiB on the 35B).
 * SYCL with the chain enabled uses the resident probe above by default;
 * COLI_TRUNK_PROBE_PIPE=0 restores the synchronous probe below. Unset, the
 * platform's measured default: no probe on a Data Center GPU Max
 * (coli_cuda_tuned_default), where a start beside a busy card otherwise fell
 * back to the CPU with another text in 4 of 8 pairs of starts. */
static int trunk_probe_gpu_wins(Model *m){
    const char *e = getenv("COLI_TRUNK_PROBE");
    if (e && *e == '0') return 1;
#if defined(COLI_SYCL) && defined(COLI_CUDA)
    if (!(e && *e) && coli_cuda_tuned_default("COLI_TRUNK_PROBE", 1) == 0) return 1;
#endif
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
    float *x = malloc((size_t)I * sizeof(float)), *y = malloc((size_t)O * sizeof(float));
    if (!x || !y) { free(x); free(y); return 1; }
    for (int i = 0; i < I; i++) x[i] = sinf(0.37f * (float)i);
    double gpu = 1e30, cpu = 1e30;
#ifdef COLI_CUDA
    int piped = trunk_probe_chain(cw, nc, dev, x, y, &gpu, &cpu);
    if (piped) {
        free(x); free(y);
        if (piped < 0) return -1;
        int wins = gpu < cpu;
        fprintf(stderr, "[place] probe: resident chain [%d x %d] int8 GEMV, %d distinct weights, %.3f ms on GPU dev %d, %.3f ms on the CPU -> trunk %s\n",
                O, I, nc, gpu * 1e3, dev, cpu * 1e3, wins ? "to VRAM" : "stays on the CPU");
        return wins;
    }
#endif
    int h = qt_dense_init(w->q, w->sc, I, O, dev);
    if (h < 0) { free(x); free(y); return 1; }        /* cannot measure: the placer's word stands */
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
    /* The trunk stays on the CPU only when the CPU is clearly faster, by QT_PROBE_CPU_MARGIN_PCT.
     * A burst this short flatters the CPU: in a container under a CPU quota (#2914, 7.65 CPUs
     * of a 48-core host) a team of 48 timed 0.114-0.169 ms against the card's 0.131-0.136,
     * before the quota throttled it, and three starts of four kept the trunk on the CPU at
     * 2-4 tok/s against 134 on the card; the EPYC above tied the card under nsys and decoded
     * at 21.5 tok/s, 113 on the card. Where the CPU did win it won by far: 0.860 ms against
     * 2.303 on the M10 (#1652), 0.306 against 0.900 on a GTX 1650 Max-Q (#2211). */
    enum { QT_PROBE_CPU_MARGIN_PCT = 130 };
    int wins = gpu * 100.0 <= cpu * QT_PROBE_CPU_MARGIN_PCT;
    fprintf(stderr, "[place] probe: one [%d x %d] int8 GEMV takes %.3f ms on " COLI_GPU_DEV " %d, %.3f ms on the CPU -> trunk %s\n",
            O, I, gpu * 1e3, dev, cpu * 1e3, wins ? "to VRAM" : "stays on the CPU");
    return wins;
}

/* Only a served prompt supplies a control callback. Other forwards,
 * including decode, speculation and Segment, never read stdin. */
typedef struct {
    int (*poll)(void *ctx);
    void *ctx;
    int result;
} Q36StepControl;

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
        if (lf) fwrite(tmp + (int64_t)(S-1)*D, sizeof(float), D, lf);   /* sublayer output */
        if (c->muse) for (int s = 0; s < S; s++) rmsnorm_plain(tmp + (int64_t)s*D, tmp + (int64_t)s*D, D, c->post_eps);
        if (c->lfm3) for (int s = 0; s < S; s++) rmsnorm_row(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_op, D, c->eps);
        q36_residual(x, tmp, l->ra_a, l->ra_b, S, D);
        if (lf) fwrite(x + (int64_t)(S-1)*D, sizeof(float), D, lf);   /* post-deltanet residual */
        if (allow_prefetch && g_pilot >= 1 && S <= 8 && i + 1 < c->n_layers)
            pilot_prefetch(m, i + 1, x, S);
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
        _t0 = tm_now();
        moe(m, l, i, nrm, S, tmp);
        tm_add(S, 2, tm_now()-_t0);
        if (c->muse) for (int s = 0; s < S; s++) rmsnorm_scaled(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_fn, D, c->post_eps);
        if (c->lfm3) for (int s = 0; s < S; s++) rmsnorm_row(tmp + (int64_t)s*D, tmp + (int64_t)s*D, l->post_ffn, D, c->eps);
        q36_residual(x, tmp, l->rf_a, l->rf_b, S, D);
        if (lf) fwrite(x + (int64_t)(S-1)*D, sizeof(float), D, lf);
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
/* step_ex's layers on the CPU, a prompt's rows Q36_CPU_ROWS at a time as the chains read them: the
 * layers' scratch (attention's q, k, v, gate and context, nrm and tmp: 192 KiB a row on Qwen3.8-27B)
 * is a chunk's, not the prompt's (a 93K-token prompt off the chain: 18 GB). The CPU's kernels compute
 * a row on its own and a chunk's attention reads the rows before it from the cache: the same bits.
 * A sliding layer's ring reads a step's own rows apart and DUMP_LAYERS writes a step's last row:
 * those take the prompt whole. */
#define Q36_CPU_ROWS 4096
static int layers_forward_rows(Model *m, float *x, int S, int pos_base, int layer_begin, FILE *lf,
                               Q36StepControl *control) {
    const int C = lf || m->kv_ring ? S : Q36_CPU_ROWS;
    for (int s0 = 0; s0 < S; s0 += C) {
        const int n = S - s0 < C ? S - s0 : C;
        if (layers_forward_control(m, x + (int64_t)s0 * m->c.hidden, n, pos_base + s0, layer_begin,
                                   m->c.n_layers, 1, lf, control)) return 1;
    }
    return 0;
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
/* KV_SLOTS > 1 with COLI_KV_PLAN (coli_kv_plan.h): the conversations whose places on the device hold
 * their whole context from the start. A place past the chain's own takes its DeltaNet state and its KV
 * mirrors at the context's length when it opens and keeps them: no place grows, shrinks or takes
 * another's mirrors while conversations run. Before, a place started at 2048 positions and doubled as
 * its conversation grew, taking the room from the least recently used places' mirrors and then from
 * the expert tier, mid-answer. As many places as half of `avail` holds, the room past every expert the
 * card can take (q36c_places_bytes, q36cc_places_reserve: a card short of its experts plans the chain's
 * own place alone and room for 2048-row prompt chunks, #3247); past them a conversation takes the least recently used place, its state
 * through the host, as when the device has no room for one more. es: the mirrors' element size. */
static int g_q36_places_plan = -1;
/* KV_SLOTS: the slots whose requests run now (serve_mux keeps it). A place a running conversation holds is never
 * handed to another conversation (q36c_conv_get, q36cc_conv_get), and a request that finds no place waits for one
 * (q36_mux_room) instead of starting without: a step with one conversation short of a place ran every row on the
 * host's path (the 27B at 8 conversations on a 24 GB card, 5 places: 1.8 tok/s each against 15 at 4). */
static unsigned char *g_q36_mux_busy;
static size_t q36_place_bytes(Model *m, int ctx, size_t es) {
    Cfg *c = &m->c; int R = q36_ring_for(c, ctx);
    size_t b = 0, nr = q36_rec_cells(c) * sizeof(float), nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float);
    for (int i = 0; i < c->n_layers; i++)
        b += c->is_attn[i] ? 2 * (size_t)c->kv_heads * c->k_head_dim * es * (size_t)(R && c->win_layer && c->win_layer[i] ? R : ctx)
                           : nr + nc;
    return b;
}
#define Q36_PLACE_MARGIN ((size_t)512 << 20)   /* q36c_conv_new's and q36cc_conv_new's */
/* the places planned (the chain's own counted), and what the ones past it take */
static int q36_places_plan(Model *m, size_t es, size_t avail, size_t *bytes) {
    const int n = g_q36_mux_slots;
    if (bytes) *bytes = 0;
    if (n < 2 || !coli_kv_plan()) return n;
    const size_t per = q36_place_bytes(m, qwen36_max_ctx(), es);
    int p = 1;
    while (p < n && (size_t)p * per + Q36_PLACE_MARGIN <= avail / 2) p++;
    g_q36_places_plan = p;
    if (bytes && p > 1) *bytes = (size_t)(p - 1) * per + Q36_PLACE_MARGIN;
    fprintf(stderr, "[qwen36] KV plan: %d of KV_SLOTS=%d conversations keep their whole context (%d positions) on the "
                    "device, %.2f GiB each%s\n", p, n, qwen36_max_ctx(), per / 1073741824.0,
            p < n ? "; the others' state goes through the host when they come back (a shorter --ctx holds more)" : "");
    return p;
}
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
    if (!q36_qt_lmhead(m, logits, row, c->hidden, c->vocab)) matmul_d(logits, row, &m->lm_head, 1, c->hidden, c->vocab);
}
/* The scores of the lm_head rows ids[0..n) on one normed row, on the host: the MTP head's draft
 * list (Q36_MTP_VOCAB). Without host rows, the whole vocabulary and then the listed ids. */
static void q36_mtp_lm_rows(Model *m, const float *row, const int *ids, int n, float *scores) {
    Cfg *c = &m->c; const QW *w = &m->lm_head; int D = c->hidden;
    if (w->q && w->sc && dense_idot_on()) {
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
    if (g_hd_embed && !(vrow >= 0 && vrow < m->vis_rows_n))
        q36_hd_row(row, D, q36_hd_sign_of(D), 1);   /* prism.hadamard: a token's row back from the rotated basis */
    if (m->c.muse && !(vrow >= 0 && vrow < m->vis_rows_n)) rmsnorm_plain(row, row, D, m->c.eps);   /* Muse Spark: the token's row normalised */
}
#ifdef QWEN36_METAL_GRAPH
/* A token's embedding row, without the image rows (the Metal graph takes no images). */
static int qwen_embedding_row(Model *m, int id, float *row) {
    if (id < 0 || id >= m->c.vocab) return 0;
    q36_embed_row(m, id, INT_MAX, row);
    return 1;
}
#include "qwen36_selected_loader.h"
#include "qwen36_graph.h"
#endif

#ifdef COLI_CUDA
#include "cuda_chain.h"
#include "dflash_cuda.h"        /* COLI_DFLASH: DFlash2's drafter on the CUDA chain's device */
static DfDrafter g_q36_df;
#include "qwen36_cuda_chain.h"  /* COLI_CUDA_CHAIN: every layer's dense chain on the CUDA device */
static int q36cc_skip_tier_scan(Model *m) {
    Q36CChain *ch = q36cc_of(m);
    return g_cuda_chain && q36cc_permits(ch, Q36_ASYNC_COPIES);
}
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
 * bits and the speculative step runs as on the Vulkan chain. A tier holding part of the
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
static void q36_df_embed(void *ctx, int id, float *out) { q36_embed_row((Model *)ctx, id, 0, out); }
/* COLI_DFLASH=<dir>: DFlash2's drafter (dflash_cuda.h) on the CUDA chain's device, its context the
 * chain's rows after the drafter's target layers; it drafts in the MTP head's place (Q36_MTP's
 * depth and gate) */
static void q36_df_attach(Model *m) {
    const char *dir = getenv("COLI_DFLASH");
    if (!dir || !*dir) return;
    Q36CChain *ch = q36cc_of(m);
    if (!g_cuda_chain || !ch || !ch->ok || ch->failed || !ch->t_lm || m->mpos || m->rope_delta) {
        fprintf(stderr, "[dflash] COLI_DFLASH: the drafter runs on the " COLI_GPU_W " chain's device, which is not up here: off\n");
        return;
    }
    if (getenv("Q36_MTP") && !strcmp(getenv("Q36_MTP"), "1"))
        fprintf(stderr, "[dflash] COLI_DFLASH and Q36_MTP=1: the drafter drafts, the MTP head stays off\n");
    df_load(&g_q36_df, dir, m->c.hidden, m->c.vocab, ch->dev, ch->t_lm, q36_df_embed, m, m->c.n_layers, 0);
}
static int q36_df_on(void) { return g_q36_df.on; }
static int q36_draft_ready(int pos) { return g_q36_df.on ? df_ready(&g_q36_df, pos) : q36_mtp_ready(pos); }
#else
static int q36_df_on(void) { return 0; }
static int q36_draft_ready(int pos) { return q36_mtp_ready(pos); }
#endif

/* The forward: ids[0..S) at pos_base through every layer, the final norm and
 * lm_head on the last `nlogits` rows (one for a step, every row of a speculative
 * verify), each row's logits computed as a decode step computes them. */
static void q36_prefill_abort(Model *m, int pos_base, int S);

static float *step_ex_control(Model *m, const int *ids, int S, int pos_base, int nlogits,
                              Q36StepControl *control) {
    Cfg *c = &m->c; int D = c->hidden;
    if (control) control->result = 0;
    if (m->resident_mode && m->first_step) m->resident_collecting = 1;
    /* Per-layer residual dump (last token) for torch-free cosine debugging.
     * Set DUMP_LAYERS=<path> to write n_layers * D raw float32 rows. */
    FILE *lf = NULL; const char *lfn = getenv("DUMP_LAYERS");
    if (lfn) { lf = fopen(lfn, "wb"); if (!lf) fprintf(stderr, "DUMP_LAYERS: cannot open %s\n", lfn); }
#ifdef QWEN36_METAL_GRAPH
    /* The Metal graph: the forward pass on the GPU, the last row's logits back. */
    if (m->graph) {
        /* a verify (q36_spec_step): every row's logits, the state after each of its first rows copied */
        int verify = nlogits == S && S > 1 && S <= Q36_SPEC_ROWS && m->snap_rows == S - 1;
        if ((nlogits != 1 && !verify) || g_hidden_sink) {
            fprintf(stderr, "[qwen36-metal] the Metal graph returns the last row, or every row of a verify\n");
            exit(1);
        }
        for (int s = 0; s < S; s++)
            if (ids[s] < 0 || ids[s] >= c->vocab) {
                fprintf(stderr, "token id %d out of range 0..%d -- refusing\n", ids[s], c->vocab - 1);
                exit(1);
            }
        float *logit = falloc((int64_t)nlogits * c->vocab);
        m->graph->verify = verify ? S : 0;
        int ok = qg_forward(m, ids, S, pos_base, logit, lf);
        m->graph->verify = 0;
        if (!ok) { fprintf(stderr, "[qwen36-metal] forward failed\n"); exit(1); }
        if (lf) fclose(lf);
        kv_prefix_record(&m->kvp, ids, pos_base, S);
        m->token_count += S; m->freq_token_count += S;
        m->kv_len = pos_base + S;
        return logit;
    }
#endif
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
    #pragma omp parallel for schedule(static) if (S >= 16)
    for (int s = 0; s < S; s++) q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
    tier_rebuild_evicted(m);
    int chain_n = 0;   /* layers the chain ran (a partial chain: the CPU runs the rest) */
    float *chain_logit = NULL;   /* the Vulkan or the CUDA chain ran the final norm and lm_head */
    int chain_took = 0;   /* a chain ran every layer, the final norm and lm_head (its logits, or its argmax on the card) */
    int stopped = 0;   /* a chain saw the prompt's control between two chunks */
    (void)chain_logit; (void)stopped; (void)chain_took;
    m->greedy_done = 0;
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
            for (int s = 0; s < S; s++)
                q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
        } else if (rows_only) { free(chain_logit); chain_logit = NULL; }
        else chain_took = 1;
    }
#endif
#ifdef COLI_CUDA
    /* COLI_CUDA_CHAIN: the same on the CUDA device (qwen36_cuda_chain.h), every layer */
    if (g_cuda_chain && !chain_took && !stopped) {
        int echo = 0, rows_only = 0, prompt_echo = 0;
#ifndef QWEN36_NO_MAIN
        prompt_echo = g_echo_k > 0 && g_echo_id && S > 1;
        echo = prompt_echo;
#endif
        if (g_hidden_sink || g_q36_mtp.on) echo = 1;   /* the head reads every row */
        /* Q36_GREEDY_CARD: the caller wants the argmax only; the card picks it, no logits down */
        const int card_greedy = !prompt_echo && !g_hidden_sink && !lf && q36cc_greedy_ok(m, S, nlogits);
        if (!card_greedy) chain_logit = falloc((int64_t)nlogits * c->vocab);
        g_q36_ctl = control;
        chain_n = q36cc_forward(m, x, S, pos_base, lf, echo, nlogits, chain_logit, &rows_only);
        g_q36_ctl = NULL;
        if (!chain_n && control && control->result) {
            free(chain_logit); chain_logit = NULL; stopped = 1; m->greedy_done = 0;
        } else if (!chain_n) {
            free(chain_logit); chain_logit = NULL; m->greedy_done = 0;
            q36cc_cpu_step(m, pos_base);
            for (int s = 0; s < S; s++)
                q36_embed_row(m, ids[s], pos_base + s, x + (int64_t)s*D);
        } else if (rows_only) { free(chain_logit); chain_logit = NULL; m->greedy_done = 0; }
        else chain_took = 1;
    }
#endif
    if (stopped || (!chain_took && layers_forward_rows(m, x, S, pos_base, chain_n, lf, control))) {
        /* Some layers (or a chain's first chunks) may have advanced, others not. Neither
         * the previous prefix nor a partially processed prompt describes this state. */
        q36_prefill_abort(m, pos_base, S);
        free(x);
        if (lf) fclose(lf);
        return NULL;
    }
    if (g_q36_mtp.on) q36_mtp_feed(m, ids, S, pos_base, x);   /* either chain brought every row back */
    if (g_hidden_sink) {
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < S; s++)
            rmsnorm_row(g_hidden_sink + (int64_t)s*D, x + (int64_t)s*D, m->final_norm, D, c->eps);
    }
#ifdef COLI_CUDA
    /* DFlash2's drafter: the chain put this forward's rows in its cache when it ran every layer */
    if (g_q36_df.on) df_note(&g_q36_df, ids, S, pos_base, m->kvp.fed, m->kvp.len);
#endif
    /* Recorded HERE, where the tokens actually entered the state, rather than
     * derived from the caller's bookkeeping: the invariant that fed[0..len-1]
     * are the ids the state was built from is the whole safety argument. */
    kv_prefix_record(&m->kvp, ids, pos_base, S);
    /* the placeholders' ids do not say which picture they held */
    if (m->vis_map && m->vis_rows_n > 0) kv_prefix_taint(&m->kvp);
    m->token_count += S; m->freq_token_count += S;
    if (!m->hot_pinned && m->hot_n > 0 && m->freq_token_count >= m->warmup_tokens) pin_hot_experts(m);
    m->kv_len = pos_base + S;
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
            if (!q36_qt_lmhead(m, elog, erow, D, c->vocab))
                matmul_d(elog, erow, &m->lm_head, 1, D, c->vocab);
            q36_logits_out(c, elog, c->vocab);
            serve_echo(g_echo_id, pos_base + p + 1, ids[p+1], elog, c->vocab, g_echo_k);
        }
        free(erow); free(elog);
    }
#endif
    float *logit = NULL;
    double _th = tm_now();
    if (chain_took && m->greedy_done) {
        /* Q36_GREEDY_CARD: the argmax of every row is in m->greedy_out, no logits */
    } else if (chain_logit) {
        logit = chain_logit;   /* the chain ran the final norm and lm_head */
        q36_logits_out(c, logit, (int64_t)nlogits * c->vocab);
    } else {
        float *last = falloc(D);
        logit = falloc((int64_t)nlogits * c->vocab);
        for (int r = 0; r < nlogits; r++) {
            float *lr = logit + (int64_t)r * c->vocab;
            rmsnorm_row(last, x + (int64_t)(S - nlogits + r)*D, m->final_norm, D, c->eps);
            if (!q36_qt_lmhead(m, lr, last, D, c->vocab))
                matmul_d(lr, last, &m->lm_head, 1, D, c->vocab);
        }
        q36_logits_out(c, logit, (int64_t)nlogits * c->vocab);
        free(last);
    }
    if (tm_on()) { tm_add(S, 5, tm_now()-_th); if (S==1) g_tm_dec_tokens++; else g_tm_pre_tokens += S; }
    free(x);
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
#ifdef COLI_CUDA
    Q36CChain *owned = q36cc_begin_if_idle(m, pos_base, S);
#endif
    float *logit = step_ex(m, ids, S, pos_base, 1);
#ifdef COLI_CUDA
    if (owned) q36cc_end_request(owned);
#endif
    return logit;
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
 * the logits it would alone. Decode rows are never an image's. S rows of logits.
 * snap (NULL or S slots, -1 none): a verify's rows on the CUDA chain, row s's DeltaNet state copied
 * to snapshot slot snap[s] for its conversation's rollback (q36cc_mux_rollback); NULL back when the
 * chain did not take them (the caller runs the step again without drafts). hid (NULL or S rows of
 * D): the rows' outputs after the final norm, the MTP head's. */
static float *q36_step_rows(Model *m, const Q36Row *rows, const int *ids, int S, const int *snap, float *hid) {
    Cfg *c = &m->c; int D = c->hidden;
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) {
        Qwen36Graph *g=m->graph;
        if (snap || hid || S<1 || S>g_q36_mux_slots) abort();
        for (int i=0;i<S;i++) {
            if (rows[i].pos<0 || rows[i].pos>=g->cap || ids[i]<0 || ids[i]>=c->vocab) abort();
            for(int j=0;j<i;j++) if(rows[i].seq==rows[j].seq) abort();
        }
        float *logits=falloc((int64_t)S*c->vocab);
        g->batch=rows;
        int ok=qg_forward(m,ids,S,rows[0].pos,logits,NULL);
        g->batch=NULL;
        if (!ok) { fprintf(stderr,"Metal batch failed (%d rows)\n",S); exit(1); }
        g->histogram[S]++;
        for (int i=0;i<S;i++) {
            Q36Seq *q=rows[i].seq;
            kv_prefix_record(&q->kvp,ids+i,rows[i].pos,1);
            q->kv_len=rows[i].pos+1;
        }
        m->token_count+=S; m->freq_token_count+=S;
        return logits;
    }
#endif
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
        if (!q36cc_mux_step(m, rows, S, x, chain_logit, snap, hid != NULL)) {
            free(chain_logit); chain_logit = NULL;
            if (snap) { free(x); return NULL; }   /* nothing ran: the caller's step again, without its drafts */
            q36cc_mux_host(m, rows, S, 0);
        }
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
    if (hid)
        #pragma omp parallel for schedule(static) if(S > 8)
        for (int s = 0; s < S; s++) rmsnorm_row(hid + (int64_t)s * D, x + (int64_t)s * D, m->final_norm, D, c->eps);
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
        on_card = q36_qt_lmhead(m, logit + (int64_t)s * c->vocab, last + (int64_t)s*D, D, c->vocab);
    if (!on_card) matmul_d(logit, last, &m->lm_head, S, D, c->vocab);
    q36_logits_out(c, logit, (int64_t)S * c->vocab);
    if (tm_on()) { tm_add(S, 5, tm_now()-_th); g_tm_dec_tokens += S; }
    free(x); free(last);
    return logit;
}

/* queue (layer, eid) for the prefetch pool unless resident or already queued; returns 1 if queued */
static int pilot_enqueue(Model *m, int layer, int eid) {
    Cfg *c = &m->c; const int gidx = layer * c->n_experts + eid;
    pthread_mutex_lock(&g_pilot_mx);
    if (slot_indexed(m, layer, eid) || m->is_queued[gidx]) { pthread_mutex_unlock(&g_pilot_mx); return 0; }
    m->is_queued[gidx] = 1;
    pthread_mutex_unlock(&g_pilot_mx);
    unsigned w2 = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
    unsigned r2 = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
    if (w2 - r2 < 4096) { pilot_q[w2 & 4095].l = layer; pilot_q[w2 & 4095].e = eid; __atomic_store_n(&pilot_w, w2 + 1, __ATOMIC_RELEASE); return 1; }
    pthread_mutex_lock(&g_pilot_mx); m->is_queued[gidx] = 0; pthread_mutex_unlock(&g_pilot_mx);
    return 0;
}
/* PF_AHEAD=0 turns off the prefill lookahead: while a chunk of experts computes, the pool reads the next chunk */
static int pf_ahead_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("PF_AHEAD"); on = !(e && *e == '0'); } return on; }

static void pilot_realload(Model *m, int layer, int eid) {
    LCache *lc = &m->cache[layer]; Cfg *c = &m->c;
    pthread_mutex_lock(&g_pilot_mx);
    if (!m->is_queued[layer * c->n_experts + eid]) { pthread_mutex_unlock(&g_pilot_mx); return; }
    if (slot_indexed(m, layer, eid)) { m->is_queued[layer*c->n_experts+eid]=0; pthread_mutex_unlock(&g_pilot_mx); return; }
    Slot *s;
    if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, s); }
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
    tl_loader_thread = 1;
    while (1) {
        unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
        unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_ACQUIRE);
        if (r == w) { sleep_ms(1); continue; }
        /* several workers (PILOT_THREADS) share the ring: claim the entry before reading it */
        if (!__atomic_compare_exchange_n(&pilot_r, &r, r + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        int layer = pilot_q[r & 4095].l, eid = pilot_q[r & 4095].e;
        pilot_realload(pilot_m, layer, eid);
    }
    return NULL;
}

static void pilot_prefetch(Model *m, int lnext, const float *x, int S) {
    if (lnext < 0 || lnext >= m->c.n_layers || m->c.n_experts == 0) return;
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts;
    ensure_pilot_worker_started(m);
    float *logits = falloc((int64_t)S * E);
    Layer *l = &m->L[lnext];
    float *nrm_x = falloc((int64_t)S * D);
    for (int s = 0; s < S; s++) rmsnorm_row(nrm_x + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
    matmul_d(logits, nrm_x, &l->gate, S, D, E);   /* int8 copy (f32 may be freed) */
    free(nrm_x);
    for (int s = 0; s < S; s++) {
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

/* DUMP=<path>: every logits row a token is sampled from, appended to <path> as raw float32
 * (vocab floats a row), as colibri.c's dump_logits writes them: generate()'s rows (the
 * prompt's last position first, then each step's) and serve's (each request's rows in
 * turn). It used to hold the last row only, which left a torch-free comparison one
 * position to look at and nothing of the path there (#I4 of the audit). The file is
 * opened at the first row and closed at exit, with a line saying how many rows it got. */
static FILE *g_dump = NULL; static int g_dump_init = 0; static long g_dump_rows = 0;
static void dump_logits(const float *lo, int n) {
    if (!g_dump_init) { g_dump_init = 1; const char *p = getenv("DUMP"); if (p && *p) g_dump = fopen(p, "wb"); }
    if (g_dump) { fwrite(lo, sizeof(float), (size_t)n, g_dump); fflush(g_dump); g_dump_rows++; }
}
/* At the end of an argv run: close the file and say how many rows it got (or that it never opened). */
static void dump_close(int vocab) {
    if (g_dump) { fclose(g_dump); g_dump = NULL;
                  fprintf(stderr, "[dump] wrote %ld rows of %d logits -> %s\n", g_dump_rows, vocab, getenv("DUMP")); }
    else if (getenv("DUMP") && *getenv("DUMP") && g_dump_init) fprintf(stderr, "[dump] cannot open %s\n", getenv("DUMP"));
}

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
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) { qg_reset(m); return; }
#endif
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

static int q36_pes_after_abort(Model *m, int pos_base, int S);
static void q36_prefill_abort(Model *m, int pos_base, int S) {
    /* back to the prompt-end snapshot when its rows lie before the stopped read; else nothing */
    if (!q36_pes_after_abort(m, pos_base, S)) { reset_recurrent(m); m->kv_len = 0; }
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
    if (QWEN_GRAPH(m)) return;   /* the copies are the CPU engine's state; the graph's is on the GPU */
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
/* A parked conversation's fate is decided by the next request, not when the request that parked
 * it ends (#2703): an agent that runs one task after another on one slot sends a new
 * conversation shorter than the last, which parked the old one at every turn and got it back
 * after every turn, so its own state never stayed and each of its turns read everything again.
 * A prompt that follows the parked conversation further than the state held now brings it back;
 * one whose rows (the prompt, its answer budget and a verify's) stay within the rows kept apart
 * keeps it parked; any other drops it. Before the cache grows (ensure_kv), so the rows come back
 * in the layout they were kept in. */
static void q36_park_decide(Model *m, const int *ids, int np, int max_tok) {
    if (!g_q36_park.on) return;
    int a = 0; const int top = g_q36_park.len < np - 1 ? g_q36_park.len : np - 1;
    while (a < top && g_q36_park.fed[a] == ids[a]) a++;
    const int b = kv_prefix_common(&m->kvp, ids, np);
    if (a > b) { q36_unpark(m); return; }
    const int gen = max_tok < Q36_PARK_GEN ? max_tok : Q36_PARK_GEN, n = np + gen + Q36_PARK_SPEC;
    if (n <= g_q36_park.rows && m->kv_cap == g_q36_park.kv_cap && m->kv_ring == g_q36_park.kv_ring) {
        if (getenv("COLI_PREFIX_LOG"))
            fprintf(stderr, "[PREFIX] the %d-token conversation stays parked: this request's %d rows fit the %d kept apart\n",
                    g_q36_park.len, n, g_q36_park.rows);
        return;
    }
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] the parked %d-token conversation is dropped: this request follows the state held now "
                        "(%d of its tokens against the parked one's %d)\n", g_q36_park.len, b, a);
    q36_park_free(m);
}

/* ---- every prompt read, kept by content for later requests (prefix_store.h) -----------------
 * An agent starts each task as a new conversation on the same system prompt and tools; the
 * DeltaNet state the slot holds cannot be wound back to where the new conversation parts from the
 * old one, so the new one read its whole prompt again: 9,736 of 9,757 tokens shared, 2.9 s on an
 * RTX PRO 4000 with the model on the card, minutes where the experts stream. With two slots a
 * conversation sent back to the other slot read everything too. The store keeps the full layers'
 * K/V rows in blocks named by their tokens, shared by every prompt that starts with them, and
 * checkpoints of the rest (the DeltaNet recurrences and conv windows, a sliding layer's ring, the
 * rings' positions) where a prompt's messages start and where a turn ends. A request takes the
 * deepest checkpoint its prompt starts with when it reaches further than what the slot holds
 * (a model without recurrences or rings may take whole blocks alone). COLI_PREFIX_STORE=0 off;
 * COLI_PREFIX_STORE_MB its budget (unset: a quarter of the RAM free at the first request, at most
 * 4096); COLI_PREFIX_STORE_BLOCK the tokens a block (256). Off with the MTP head (its rows live on
 * its device), for a picture's prompt (its placeholder tokens are the same for every picture) and
 * for a read-out (logprobs: every position's frame). */
#include "prefix_store.h"
static ColiPrefixStore g_q36_ps;
static int g_q36_ps_init;
/* The MiB the expert cache will still take: its slots not filled yet, at a slot's size as the
 * cache was sized (qwen36_cap_for_ram; a GGUF's, its largest expert). Its slots fill as the
 * experts are routed, so the RAM free at the first request still holds them: the store's
 * budget, a quarter of that, took RAM the cache filled after it. The plan prices the cache
 * from the engine's own sizes (resource_plan._q36_dense_tensors), no longer with the slack
 * the checkpoint's sizes left, which had made room for both. */
static double q36_cache_unfilled_mb(const Model *m) {
    const Cfg *c = &m->c;
    if (!m->cache || QWEN_GRAPH(m)) return 0;
    const double slot = g_gguf ? (double)m->gqe_max
                               : (double)q36_eh(c) * c->inter * (xf_mode((Model *)m) ? 1.5 : 3.0) +
                                 (double)(c->inter * 2 + q36_eh(c)) * sizeof(float);
    double n = 0;
    for (int i = 0; i < c->n_layers; i++) if (m->cache[i].cap > m->cache[i].n) n += m->cache[i].cap - m->cache[i].n;
    return n * slot / 1048576.0;
}
/* The store, set up once: less_mb, RAM the engine will still take that the free RAM holds now */
static void q36_ps_open(double less_mb) {
    if (g_q36_ps_init) return;
    g_q36_ps_init = 1;
    double avail = compat_mem_available_gb() * 1024.0;
    if (avail > 0) { avail -= less_mb; if (avail < 1.0) avail = 1.0; }   /* known: what is left of it */
    coli_ps_init_env(&g_q36_ps, kv_prefix_off(), avail);
}
static int q36_ps_on(const Model *m) {
    q36_ps_open(q36_cache_unfilled_mb(m));
    /* the graph keeps its state on the GPU: the store's copies are the CPU engine's (QWEN_GRAPH) */
    return g_q36_ps.on && !g_q36_mtp.on && !m->vis_rows_n && !m->mpos && !m->rope_delta && !QWEN_GRAPH(m);
}
/* the store's budget, decided when the engine plans its RAM: a tier's host pool leaves it (ram_later),
 * and the pool then sizes the cache, so the cache's slots are not taken off here */
static size_t q36_ps_plan(const Model *m) { q36_ps_open(0); q36_ps_on(m); return g_q36_ps.on ? g_q36_ps.budget : 0; }
/* whether a checkpoint needs more than rows by position: a recurrence, a ring */
static int q36_ps_needs_state(const Model *m) {
    for (int i = 0; i < m->c.n_layers; i++) if (!m->c.is_attn[i] || (m->kv_ring && m->c.win_layer && m->c.win_layer[i])) return 1;
    return 0;
}
static int q36_ps_ring(const Model *m, int i) { return m->kv_ring && m->c.win_layer && m->c.win_layer[i]; }
/* the full layers' K and V rows, by position */
static int q36_ps_parts(const Model *m, ColiPsPart *parts) {
    const Cfg *c = &m->c; int n = 0;
    const size_t row = (size_t)c->k_head_dim * q36_kv_es();
    for (int i = 0; i < c->n_layers; i++) {
        if (!c->is_attn[i] || q36_ps_ring(m, i) || !m->K[i] || !m->V[i]) continue;
        const int R = q36_kv_rows(m, i);
        parts[n++] = (ColiPsPart){m->K[i], row, R, c->kv_heads, (size_t)R * row, 1};
        parts[n++] = (ColiPsPart){m->V[i], row, R, c->kv_heads, (size_t)R * row, 1};
    }
    return n;
}
/* a checkpoint's state: the DeltaNet layers' (a pin's), every ring's rows and positions */
typedef struct { Q36PinState *st; void **rk, **rv; int *ring_pos; int R, n_layers; } Q36PsState;
static void q36_ps_state_free(void *v) {
    Q36PsState *x = (Q36PsState *)v;
    if (!x) return;
    q36_pin_state_free(x->st);
    for (int i = 0; i < x->n_layers; i++) { if (x->rk) free(x->rk[i]); if (x->rv) free(x->rv[i]); }
    free(x->rk); free(x->rv); free(x->ring_pos); free(x);
}
static Q36PsState *q36_ps_state_save(Model *m, size_t *bytes) {
    const Cfg *c = &m->c;
    Q36PsState *x = (Q36PsState *)calloc(1, sizeof *x);
    if (!x) return NULL;
    x->n_layers = c->n_layers; x->R = m->kv_ring;
    x->st = q36_pin_state_save(m, NULL);   /* the devices' newest state comes to the host first */
    int ok = x->st != NULL;
    *bytes = 0;
    for (int i = 0; i < c->n_layers; i++) if (!c->is_attn[i]) *bytes += (q36_rec_cells(c) + (size_t)c->dn_conv_dim * (c->dn_convk - 1)) * sizeof(float);
    if (ok && m->kv_ring && m->ring_pos) {
        const size_t rb = (size_t)c->kv_heads * m->kv_ring * c->k_head_dim * q36_kv_es();
        ok = (x->rk = (void **)calloc((size_t)c->n_layers, sizeof(void *))) && (x->rv = (void **)calloc((size_t)c->n_layers, sizeof(void *))) &&
             (x->ring_pos = (int *)malloc((size_t)m->kv_ring * sizeof(int)));
        for (int i = 0; ok && i < c->n_layers; i++) {
            if (!c->is_attn[i] || !q36_ps_ring(m, i)) continue;
            ok = (x->rk[i] = malloc(rb)) && (x->rv[i] = malloc(rb));
            if (ok) { memcpy(x->rk[i], m->K[i], rb); memcpy(x->rv[i], m->V[i], rb); *bytes += 2 * rb; }
        }
        if (ok) memcpy(x->ring_pos, m->ring_pos, (size_t)m->kv_ring * sizeof(int));
    }
    if (!ok) { q36_ps_state_free(x); return NULL; }
    return x;
}
/* kept for later requests: ids[0, P) as the Model holds them now, with its state at P (with_state) */
static void q36_ps_save(Model *m, const int *ids, int P, int with_state) {
    if (!q36_ps_on(m) || P < g_q36_ps.B || m->kvp.tainted || m->kv_len != P) return;
    if (!with_state && q36_ps_needs_state(m)) return;   /* blocks alone serve nothing here */
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)2 * m->c.n_layers * sizeof *parts);
    if (!parts) return;
    int np = q36_ps_parts(m, parts);
    void *st = NULL; size_t sb = 0;
    if (with_state && q36_ps_needs_state(m) && !(st = q36_ps_state_save(m, &sb))) { free(parts); return; }
    coli_ps_save(&g_q36_ps, ids, P, parts, np, st, sb, q36_ps_state_free, compat_mem_available_gb() * 1024.0);
    free(parts);
}
/* The deepest prefix the store holds of ids[0, np), when it reaches past `held` positions: its rows
 * and state put back, the record and the chains told. The positions now held; 0 when nothing. */
static int q36_ps_take(Model *m, const int *ids, int np, int held) {
    if (!q36_ps_on(m) || np < 2) return 0;
    const Cfg *c = &m->c;
    ColiPsPart *parts = (ColiPsPart *)malloc((size_t)2 * c->n_layers * sizeof *parts);
    if (!parts) return 0;
    int nparts = q36_ps_parts(m, parts);
    if (!coli_ps_layout(&g_q36_ps, parts, nparts)) { free(parts); return 0; }
    ColiPsHit h;
    int P = coli_ps_lookup(&g_q36_ps, ids, np, np - 1, q36_ps_needs_state(m), &h);
    if (P <= held + coli_ps_min_gain(&g_q36_ps) || !coli_ps_parts_hold(parts, nparts, P)) { coli_ps_hit_free(&h); free(parts); return 0; }
    if (h.ck >= 0) {
        const Q36PsState *x = (const Q36PsState *)g_q36_ps.ck[h.ck].state;
        if (!x || x->R != m->kv_ring || x->n_layers != c->n_layers || (m->kv_ring && (!x->ring_pos || !m->ring_pos))) {
            coli_ps_hit_free(&h); free(parts); return 0;   /* rings of another size: the checkpoint is no state here */
        }
    }
    /* the whole blocks the slot holds already (its record shares them with the prompt) stay in
     * place, on the host and in the mirrors */
    int keep = kv_prefix_common(&m->kvp, ids, np);
    if (keep > m->kv_len) keep = m->kv_len;
    const Q36PsState *x = (const Q36PsState *)coli_ps_load_from(&g_q36_ps, &h, parts, nparts, keep);
    keep = coli_ps_kept(&g_q36_ps, &h, keep);
    free(parts);
    if (x) {
        q36_pin_state_put(m, x->st);
        if (x->ring_pos) {
            const size_t rb = (size_t)c->kv_heads * m->kv_ring * c->k_head_dim * q36_kv_es();
            for (int i = 0; i < c->n_layers; i++)
                if (c->is_attn[i] && q36_ps_ring(m, i) && x->rk[i]) { memcpy(m->K[i], x->rk[i], rb); memcpy(m->V[i], x->rv[i], rb); }
            memcpy(m->ring_pos, x->ring_pos, (size_t)m->kv_ring * sizeof(int));
        }
    }
    m->kv_len = P;
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp, ids, 0, P);
    /* the mirrors' watermarks to what stayed, the rows past it going up again; a sliding layer's
     * ring is the checkpoint's whole, so with rings everything goes up again */
    const int kept_dev = m->kv_ring ? 0 : keep;
#ifdef COLI_VULKAN
    q36c_rollback(m, -1, kept_dev);
#endif
#ifdef COLI_CUDA
    q36cc_rollback(m, -1, kept_dev);
#endif
    (void)kept_dev;
    if (getenv("COLI_PREFIX_LOG")) {
        fprintf(stderr, "[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d%s, %d rows in place; the slot held %d)\n",
                P, np, h.depth, g_q36_ps.B, h.ck >= 0 ? " and a checkpoint" : "", keep, held);
        fflush(stderr);
    }
    coli_ps_hit_free(&h);
    return P;
}
/* where a prompt read from `from` keeps checkpoints (coli_ps_marks): where its messages start */
static int q36_ps_marks(const Model *m, const int *ids, int np, int from, int *marks) {
    static int start_id = -2;
    if (start_id == -2) {   /* the special token that opens a message, from the tokenizer's added tokens */
        start_id = -1;
        static const char *opens[] = {"<|im_start|>", "<start_of_turn>", "<|start_header_id|>", "<|turn_start|>"};
        for (size_t o = 0; o < sizeof opens / sizeof *opens && start_id < 0; o++)
            for (int k = 0; k < g_nspecial && g_sp_str && start_id < 0; k++) if (!strcmp(g_sp_str[k], opens[o])) start_id = g_sp_id[k];
    }
    if (start_id < 0 || !q36_ps_on(m)) return 0;
    return coli_ps_marks(ids, np, from, g_q36_ps.B, &start_id, 1, marks);
}
static void q36_ps_report(void) { coli_ps_report(&g_q36_ps); }

/* The prompt-end snapshot (#2589), qwen38's g_q38_prefix in qwen36's terms: the DeltaNet
 * state, the ids and the first token's logits as the last prompt read to its end left them.
 * A client that retries a reply it cancelled sends a prompt SHORTER than the state (the
 * prompt and the reply's first tokens), one that edits or re-renders the last answer sends
 * one that leaves it after the last prompt's end; the recurrences cannot step back, so both
 * read the whole conversation again. The K/V rows are not copied: they stay where they are,
 * as a pin's do, and kv_prefix_holds says whether they still stand. One conversation at a
 * time (KV_SLOTS=1) and chat turns only: a scoring request (logprobs) and a pin=1 keep the
 * pins' pool, a parked conversation's short request takes nothing. COLI_PROMPT_SNAPSHOT=0
 * (or COLI_KV_PREFIX=0) turns it off. */
static struct { int *ids; int len, cap; float *logit; Q36PinState *st; } g_q36_pes;

static int q36_pes_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_PROMPT_SNAPSHOT"); on = !(e && *e == '0'); }
    return on && g_q36_mux_slots == 1 && !kv_prefix_off();
}

/* After a prompt read to its end: its ids and its first token's logits now, the state once
 * the first token is out (q36_pes_commit). Copying the DeltaNet state from a device costs a
 * frame's worth (66 MB on Qwen3.6-35B: 13 ms on CUDA, 20 ms on Vulkan, 6 ms on the CPU),
 * which the time to the first token would pay; before the decode's first step the state is
 * still the prompt's end. A cancel at the first token still finds it. */
static int g_q36_pes_due;   /* the prompt's length whose state is still to copy, 0 none */
static void q36_pes_take(Model *m, const int *ids, int np, const float *logit) {
    g_q36_pes_due = 0;
    if (QWEN_GRAPH(m)) return;   /* a copy of the CPU engine's state: the graph has its own snapshot */
    if (!q36_pes_on() || !logit || np < 1 || m->kvp.tainted || g_q36_park.on || m->kv_len != np) return;
    if (g_q36_pes.len == np && !memcmp(g_q36_pes.ids, ids, (size_t)np * sizeof(int))) return;   /* the snapshot that served it */
    g_q36_pes.len = 0;
    if (g_q36_pes.cap < np) {
        int *grown = (int *)realloc(g_q36_pes.ids, (size_t)np * sizeof(int));
        if (!grown) return;
        g_q36_pes.ids = grown; g_q36_pes.cap = np;
    }
    if (!g_q36_pes.logit && !(g_q36_pes.logit = (float *)malloc((size_t)m->c.vocab * sizeof(float)))) return;
    memcpy(g_q36_pes.ids, ids, (size_t)np * sizeof(int));
    memcpy(g_q36_pes.logit, logit, (size_t)m->c.vocab * sizeof(float));
    g_q36_pes_due = np;
}
static void q36_pes_commit(Model *m) {
    const int np = g_q36_pes_due;
    g_q36_pes_due = 0;
    if (!np || m->kv_len != np) return;   /* the state moved past the prompt's end: no snapshot */
    const double t0 = now_s();
    g_q36_pes.st = q36_pin_state_save(m, g_q36_pes.st);   /* NULL: none, and the old one is gone */
    if (!g_q36_pes.st) return;
    g_q36_pes.len = np;
    if (getenv("COLI_PREFIX_LOG")) {
        fprintf(stderr, "[PREFIX] prompt-end snapshot at %d tokens, %.1f ms\n", np, (now_s() - t0) * 1e3);
        fflush(stderr);
    }
}

/* the snapshot's state into the Model, its n positions the record; the devices' rows past them
 * are the abandoned turn's (the chains' watermarks come down to n) */
static void q36_pes_put(Model *m, int n) {
    q36_pin_state_put(m, g_q36_pes.st);
    m->kv_len = n;
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp, g_q36_pes.ids, 0, n);
#ifdef COLI_VULKAN
    q36c_rollback(m, -1, n);
#endif
#ifdef COLI_CUDA
    q36cc_rollback(m, -1, n);
#endif
}

/* The snapshot back when it begins this prompt and its rows still stand: its length, the
 * prompt's first fresh position, or 0. A prompt that IS the snapshot (a retry) reads nothing:
 * *logit is its first token's. */
static int q36_pes_restore(Model *m, const int *ids, int np, const float **logit) {
    const int n = g_q36_pes.len;
    *logit = NULL;
    if (QWEN_GRAPH(m)) return 0;
    if (!q36_pes_on() || n < 1 || n > np || !g_q36_pes.st ||
        memcmp(g_q36_pes.ids, ids, (size_t)n * sizeof(int)) != 0) return 0;
    if (!kv_prefix_holds(&m->kvp, g_q36_pes.ids, n) ||
        !q36_ring_holds(m->ring_pos, m->kv_ring, n - m->c.window + 1, n)) { g_q36_pes.len = 0; return 0; }
    q36_pes_put(m, n);
    if (n == np) *logit = g_q36_pes.logit;
    return n;
}

/* A read stopped part way (a client gone mid-prompt): some layers advanced, others not, and
 * the record still says what came before the read. The rows before pos_base are untouched, so
 * a snapshot that lies before it is the state again at once (the next turn reads only what is
 * new), with the ring slots the read may have written forgotten, whatever order the layers
 * wrote them in. */
static int q36_pes_after_abort(Model *m, int pos_base, int S) {
    const int n = g_q36_pes.len;
    if (QWEN_GRAPH(m)) return 0;
    if (!q36_pes_on() || n < 1 || n > pos_base || !g_q36_pes.st ||
        !kv_prefix_holds(&m->kvp, g_q36_pes.ids, n)) return 0;
    if (m->ring_pos && m->kv_ring)
        for (int t = pos_base; t < pos_base + S && t < pos_base + m->kv_ring; t++) m->ring_pos[t % m->kv_ring] = -1;
    if (!q36_ring_holds(m->ring_pos, m->kv_ring, n - m->c.window + 1, n)) return 0;
    q36_pes_put(m, n);
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] the read stopped at %d: back to the prompt-end snapshot, %d tokens\n", pos_base, n);
    return 1;
}

/* Allocate (once) or reuse the KV cache across requests. Grows only when a
 * longer context is needed; never shrinks. Frees the previous buffers on
 * growth so the server doesn't leak KV memory across requests. */
static void ensure_kv(Model *m){
    Cfg *c = &m->c;
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) {
        if (!qg_reserve(m, m->max_t)) { fprintf(stderr, "[qwen36-metal] cannot reserve the KV cache\n"); exit(1); }
        /* The graph keeps its rows when it grows, so the record of what built
         * them stays too (kv_prefix_reuse). */
        if (m->kvp.cap < m->max_t &&
            !(m->kvp.fed ? kv_prefix_grow(&m->kvp, m->max_t, m->kvp.len) : kv_prefix_alloc(&m->kvp, m->max_t)))
            kv_prefix_clear(&m->kvp);
        return;
    }
#endif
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
#ifdef COLI_CUDA
    Q36CChain *ch = q36cc_of(m);
    if (ch && ch->pend_books) {
        /* The completed chunk still belongs to the old buffers and their head stride. */
        int want = m->max_t;
        m->max_t = m->kv_cap;
        q36cc_dm_flush_books(ch, m);
        m->max_t = want;
    }
#endif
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
    /* planned (coli_kv_plan.h): the whole context's rows at the first allocation, so the rows never move */
    if (m->max_t < q36_cache_target()) {
        const int top = q36_cache_target(), R = q36_ring_for(c, top);
        double b = 0;
        for (int i = 0; i < c->n_layers; i++)
            if (c->is_attn[i]) b += 2.0 * c->kv_heads * c->k_head_dim * (double)q36_kv_es() * (R && c->win_layer && c->win_layer[i] ? R : top);
        if (coli_kv_plan_host(b, compat_mem_available_gb() * 1e9)) m->max_t = top;
    }
#ifdef COLI_CUDA
    if (!(g_cuda_chain && q36cc_prompt_cache_enabled(ch)))
#endif
    {
        const int top = q36_cache_target();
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
#ifdef COLI_CUDA
    const int parallel_copy = g_cuda_chain && q36cc_prompt_cache_enabled(ch);
#else
    const int parallel_copy = 0;
#endif
    for (int i = 0; i < c->n_layers; i++){
        if (c->is_attn[i]){
            int64_t kvd = c->k_head_dim;
            int win = ring && c->win_layer && c->win_layer[i];
            if (win && old_ring == ring && oldK && oldK[i]) {   /* the ring as it is */
                m->K[i] = oldK[i]; m->V[i] = oldV[i]; oldK[i] = oldV[i] = NULL;
                continue;
            }
            int rows = win ? ring : m->max_t;
            m->K[i] = malloc((size_t)c->kv_heads * rows * kvd * es);
            m->V[i] = malloc((size_t)c->kv_heads * rows * kvd * es);
            if (!m->K[i] || !m->V[i]) { fprintf(stderr, "OOM KV cache, layer %d\n", i); exit(1); }
            if (!parallel_copy && keep > 0 && oldK && oldK[i] && oldV[i]) {
                int ostride = old_ring && c->win_layer && c->win_layer[i] ? old_ring : old_stride;
                for (int h = 0; h < c->kv_heads; h++) {
                    memcpy(q36_kv_ptr(m->K[i], (int64_t)h*rows*kvd),
                           q36_kv_ptr(oldK[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
                    memcpy(q36_kv_ptr(m->V[i], (int64_t)h*rows*kvd),
                           q36_kv_ptr(oldV[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
                }
            }
        } else { m->K[i] = NULL; m->V[i] = NULL; }
    }
    if (parallel_copy && keep > 0 && oldK && oldV) {
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < c->n_layers; i++) {
            for (int h = 0; h < c->kv_heads; h++) {
                if (!c->is_attn[i] || !oldK[i] || !oldV[i]) continue;
                int64_t kvd = c->k_head_dim;
                int win = ring && c->win_layer && c->win_layer[i];
                int rows = win ? ring : m->max_t;
                int ostride = old_ring && c->win_layer && c->win_layer[i] ? old_ring : old_stride;
                memcpy(q36_kv_ptr(m->K[i], (int64_t)h*rows*kvd),
                       q36_kv_ptr(oldK[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
                memcpy(q36_kv_ptr(m->V[i], (int64_t)h*rows*kvd),
                       q36_kv_ptr(oldV[i], (int64_t)h*ostride*kvd), (size_t)keep*kvd*es);
            }
        }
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
    /* Attention scores: one row per thread, indexed by absolute position, so
     * each row must hold max_t entries. Sized here rather than in attention()
     * because it grows with the context exactly like the KV cache does, and
     * because a per-call allocation would run 10x per token. */
    free(m->attn_sc);
    m->attn_sc_thr = 1;
#ifdef _OPENMP
    m->attn_sc_thr = omp_get_max_threads();
    if (m->attn_sc_thr < 1) m->attn_sc_thr = 1;
#endif
    m->attn_sc = falloc((int64_t)m->attn_sc_thr * m->max_t);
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
 * CACHE_ROUTE (it routes by residency) and a qpack container. The Metal graph
 * drafts with its own MTP head (q36_spec_begin), and with prompt lookup only in
 * tests (COLI_LOOKUP_FORCE).
 *
 * Whether a proposal is drafted is the gate's call (spec_draft.h): the measured
 * acceptance by draft position and the measured cost of a verify by its rows;
 * COLI_SPEC_GATE=0 drafts every proposal in full (tests). */
#include "argmax_first.h"   /* Q36_GREEDY_CARD: the host's argmax, the card's on a tie too */
typedef struct {
    int lookup, lookup_max;      /* COLI_LOOKUP: on; COLI_LOOKUP_DRAFTS: drafts per verify, 1..5 */
    int mtp_force, mtp_force_row;
    int mtp, ahead_src;          /* Q36_MTP: the head drafts too; the source of the verify ahead */
    int mtp_depth;               /* Q36_MTP_DRAFTS: drafts per verify, 1..7 (1 unset); 0 ("auto") = the gate's pick up to 7 */
    int mtp_pstep;               /* Q36_MTP_PSTEP: the verify's depth from the drafts' own probabilities */
    float ahead_p[Q36_SPEC_ROWS];/* those probabilities, for the gate once the verify is judged */
    uint64_t mtp_drafts, mtp_accepted;
    int force, force_row;        /* COLI_LOOKUP_FORCE (tests): the oracle's tokens as the proposal */
    int *hist, hist_n, hist_cap; /* the tokens fed so far and the one about to be: what lookup searches */
    SpecGate gate;
    int ahead_n, ahead_i, ahead_pos;   /* a verify's rows at ahead_pos.., ahead_i the next to hand out */
    int ids[Q36_SPEC_ROWS];
    float *ahead_logit;
    int greedy, next_tok, ahead_tok[Q36_SPEC_ROWS];   /* Q36_GREEDY_CARD: the caller takes the argmax only (next_tok),
                                                      * a verify's rows keep each row's (ahead_tok), not the logits */
    uint64_t drafts, accepted, verifies, forwards, tokens;
    int ended_ahead;             /* the generation ended with a verify's rows unconsumed (undone) */
    /* The Metal graph's MTP head (qwen36_graph_mtp_load) drafts, one token a verify. Its confidence (the draft's
     * probability under its softmax): a draft goes to a verify only from min_p on (QWEN36_MTP_MIN_P, default
     * 0.6); skipped: the drafts below it. past: the last 16 tokens, a bit each (the newest lowest), set for a
     * token past the ids the head drafts from (qg_mtp_vocab); idle: the steps it did not run (q36_spec_step). */
    int graph_mtp;
    float min_p, draft_p;
    uint64_t skipped, idle;
    unsigned past;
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

static int q36_spec_alloc(Model *m, int rows);

#ifdef QWEN36_METAL_GRAPH
/* tok joins the last 16 tokens the graph's MTP head looks back on (Q36Spec.past). */
static void q36_spec_past(Model *m, Q36Spec *sp, int tok) {
    sp->past = (sp->past << 1 | (unsigned)(tok >= qg_mtp_vocab(m->c.vocab))) & 0xffffu;
}

/* QWEN36_MTP_MIN_P: the head's confidence from which a draft goes to a verify, a number from 0 (every draft) to 1;
 * 0.6 when unset, and with a line when it is not such a number. */
static float q36_mtp_min_p(void) {
    static float p = -1;
    if (p < 0) {
        const char *v = getenv("QWEN36_MTP_MIN_P");
        char *end = NULL;
        float x = v && *v ? strtof(v, &end) : 0.6f;
        p = 0.6f;
        if (v && *v && (*end || !(x >= 0 && x <= 1)))
            fprintf(stderr, "[qwen36-mtp] QWEN36_MTP_MIN_P=%s ignored: a number from 0 to 1 (0.6, the default)\n", v);
        else p = x;
    }
    return p;
}
#endif

static void q36_spec_begin(Model *m, Q36Spec *sp, const int *prompt, int np) {
    memset(sp, 0, sizeof *sp);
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
    /* DFlash2: a request's first step plain, so its deep verifies are priced with T(1) measured
     * (SPEC_RHO0 makes eight rows cost 4.5 steps: the drafts were cut at about four, 56 tok/s on code
     * against 65 at seven) */
    if (q36_df_on() && !sp->gate.off) sp->gate.since_plain = SPEC_REFRESH;
    int tier_off = (qt_ready() || m->dn_dev) && !q36_cuda_tier_drafts(m);
    if (sp->lookup && (tier_off || g_cache_route || qq_active())) {
        static int said;
        if (!said && asked) {   /* the default stays quiet: nothing was asked for */
            said = 1;
            fprintf(stderr, "[qwen36] COLI_LOOKUP=1: no drafts under %s (its results depend on what is "
                            "resident, so a verify would not reproduce plain decoding)\n",
                    tier_off ? "a " COLI_GPU_W " tier holding part of the experts" : g_cache_route ? "CACHE_ROUTE" : "a qpack container");
        }
        sp->lookup = 0;
    }
    /* the MTP head (Q36_MTP) drafts under the same conditions as prompt lookup */
    sp->mtp_force = q36_spec_force_mode(getenv("Q36_MTP_FORCE"), &sp->mtp_force_row);
    sp->mtp = (g_q36_mtp.on || q36_df_on()) && !(tier_off || g_cache_route || qq_active());
    /* one draft by default: deeper ones measured slower here (each costs a head row on
     * the CPU and a verify row, more than their acceptance returns); "auto": the gate.
     * DFlash2's drafter: its whole block (one pass makes every draft) */
    e = getenv("Q36_MTP_DRAFTS");
    sp->mtp_depth = !e || !*e ? (q36_df_on() ? Q36_SPEC_ROWS - 1 : 1) : !strcmp(e, "auto") ? 0 : atoi(e);
    if (sp->mtp_depth < 0 || sp->mtp_depth > Q36_SPEC_ROWS - 1) { fprintf(stderr, "Q36_MTP_DRAFTS must be 0 (auto) or 1..%d\n", Q36_SPEC_ROWS - 1); exit(1); }
    /* the depth a verify carries, from each step's drafts' probabilities (spec_gate_pick_p),
     * within a fixed depth above; Q36_MTP_PSTEP=0 keeps it whatever the drafts look like */
    e = getenv("Q36_MTP_PSTEP");
    sp->mtp_pstep = !(e && *e == '0');
#ifdef QWEN36_METAL_GRAPH
    /* The Metal graph drafts with its own MTP head (the other engines' head is not loaded beside it, so sp->mtp
     * is 0); prompt lookup only under COLI_LOOKUP_FORCE (tests of the verify). */
    if (QWEN_GRAPH(m)) {
        sp->graph_mtp = m->mtp;
        /* A draft goes to a verify from the head's confidence 0.6 on (q36_mtp_min_p). The gate stays off for
         * these drafts: it weighs a verify against the plain steps of the same run, and a verify also helps the
         * steps after it (both rows' experts are read in one lease, and the cache then holds two tokens'
         * experts), so it refused verifies that paid. */
        sp->min_p = q36_mtp_min_p();
        if (sp->graph_mtp) sp->gate.off = 1;
        /* the copies a verify needs, now: the first verify would pay their allocation */
        if (sp->graph_mtp && !q36_spec_alloc(m, 1)) {
            static int said_alloc;
            if (!said_alloc) {
                said_alloc = 1;
                fprintf(stderr, "[qwen36-mtp] no memory for a verify's copies: no drafts until there is (prompts "
                                "still run the head; QWEN36_MTP=0 turns it off)\n");
            }
            sp->graph_mtp = 0;
        }
        for (int i = np > 16 ? np - 16 : 0; sp->graph_mtp && prompt && i < np; i++) q36_spec_past(m, sp, prompt[i]);
        if (!sp->force && sp->lookup && asked) {
            static int said_graph;
            if (!said_graph) {
                said_graph = 1;
                fprintf(stderr, sp->graph_mtp ? "[qwen36] COLI_LOOKUP=1: the Metal graph drafts with the checkpoint's "
                                                "MTP head only (model-mtp.safetensors); no prompt lookup\n"
                                : g_gguf ? "[qwen36] COLI_LOOKUP=1: the Metal graph drafts with a checkpoint's MTP head "
                                           "only, which it does not read beside a GGUF model: no drafts\n"
                                : "[qwen36] COLI_LOOKUP=1: no prompt lookup on the Metal graph, and its MTP head is off "
                                  "or absent (model-mtp.safetensors)\n");
            }
        }
        if (!sp->force) sp->lookup = 0;
    }
#endif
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
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) return rows >= 1 && rows <= Q36_SPEC_SNAPS && qg_spec_alloc(m, rows);
#endif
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
#ifdef COLI_CUDA
    if (!q36cc_verify_room(m, rows)) return 0;
#endif
    return 1;
}

/* Back to the state after the verify's first `keep` rows, `len` positions fed. */
static void q36_spec_rollback(Model *m, int len, int keep) {
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) {
        qg_spec_rollback(m, keep);
        m->kv_len = len;
        if (m->kvp.len > len) m->kvp.len = len;
        return;
    }
#endif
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
#ifdef QWEN36_METAL_GRAPH
    if (m->graph && m->mtp) qg_mtp_keep(m, keep);   /* the head reads the rows that stood */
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
#ifdef COLI_CUDA
    Q36CChain *request_chain = g_cuda_chain ? q36cc_of(m) : NULL;
    if (request_chain && request_chain->device_profile && !request_chain->failed && request_chain->request_phase == Q36CC_REQUEST_PREFILL) {
        request_chain->request_phase = Q36CC_REQUEST_DECODE;
        q36cc_set_permissions(request_chain, request_chain->decode_permissions);
    }
#endif
    Cfg *c = &m->c; int V = c->vocab;
    sp->tokens++;
    q36_spec_hist_push(sp, tok, pos);
    if (sp->mtp) q36_mtp_vocab_step(tok);
#ifdef QWEN36_METAL_GRAPH
    if (sp->graph_mtp) q36_spec_past(m, sp, tok);
#endif
    if (sp->ahead_n) {
        int i = sp->ahead_i;
        if (tok == sp->ids[i] && pos == sp->ahead_pos + i &&
            (sp->ahead_src == SPEC_SRC_MTP ? sp->mtp_force : sp->force) != 'r') {
            float *logit = NULL;
            if (sp->greedy && !sp->ahead_logit) sp->next_tok = sp->ahead_tok[i];
            else {
                logit = falloc(V);
                memcpy(logit, sp->ahead_logit + (int64_t)(i - 1) * V, (size_t)V * sizeof(float));
            }
            if (sp->ahead_src == SPEC_SRC_MTP) sp->mtp_accepted++; else sp->accepted++;
            if (++sp->ahead_i == sp->ahead_n) q36_spec_settle(m, sp, sp->ahead_n, 0);
            return logit;
        }
        q36_spec_settle(m, sp, i, 1);
    }
    int room = more - 1;
    if (room > Q36_SPEC_ROWS - 1) room = Q36_SPEC_ROWS - 1;
    int kv_cap = m->kv_cap;
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) kv_cap = m->graph->cap;   /* the graph's own KV cache (ensure_kv reserved it) */
#endif
    if (pos + room >= kv_cap) room = kv_cap - 1 - pos;
    int d[Q36_SPEC_ROWS], k = 0, src = SPEC_SRC_LOOKUP;
    double t_verify = 0;   /* an MTP draft's head row is the one a plain step feeds too: the verify's */
#ifdef QWEN36_METAL_GRAPH
    /* The Metal graph's MTP head reads the rows the last forward left with tok and
     * drafts what follows tok; it reads them even when no draft goes on, so its
     * attention holds every position, but not when nothing can follow (room 0: the
     * generation ends with this step), nor while half or more of the last 16 tokens
     * lie past the ids it drafts from (every Chinese character does): there it could
     * draft only the other tokens, and it costs about 5% of a step on the 35B model.
     * Its attention starts again when it runs again, and a prompt that ends so does
     * not run it (qg_mtp_idle_prompt). One draft a verify. */
    if (sp->graph_mtp && room > 0) {
        int past = 0;
        for (unsigned b = sp->past; b; b &= b - 1) past++;
        int drafted = past < 8 && qg_mtp_draft(m, tok, &d[0], &sp->draft_p);
        if (past >= 8) sp->idle++;
        else if (drafted && sp->draft_p < sp->min_p) sp->skipped++;
        else if (drafted) { k = 1; src = SPEC_SRC_MTP; }
        if (k > 0 && !q36_spec_alloc(m, k)) k = 0;
    } else
#endif
    if (sp->lookup && room > 0) {
        int n = 0, lr = room < sp->lookup_max ? room : sp->lookup_max; double vl = 0;
        if (sp->force)
            while (n < lr) { int t = q36_spec_forced(sp, lr, n + 1, pos, V); if (t < 0) break; d[n++] = t; }
        else n = spec_lookup(sp->hist, sp->hist_n, 2, 4, lr, d);
        if (n > 0) k = spec_gate_pick(&sp->gate, SPEC_SRC_LOOKUP, n, &vl);
        /* the head's drafts instead, when the gate values them more */
        if (sp->mtp && !sp->force && q36_draft_ready(pos)) {
            double vm = 0; int km = q36_mtp_depth(sp, room, &vm);
            if (km > 0 && (k == 0 || vm > vl)) k = -km;
        }
        if (k > 0 && !q36_spec_alloc(m, k)) k = 0;
    } else if (sp->mtp && room > 0 && q36_draft_ready(pos)) k = -q36_mtp_depth(sp, room, NULL);
    if (k < 0) {   /* the MTP head's drafts: the first from the model's row, the deeper ones
                    * from the head's own row before */
        int km = -k;
        k = q36_spec_alloc(m, km) ? km : 0;
#ifdef COLI_CUDA
        if (k && g_q36_df.on) {   /* DFlash2's drafter: the block in one pass, its time the verify's */
            float pr[Q36_SPEC_ROWS], *emb = falloc(c->hidden);
            t_verify = now_s();
            q36_embed_row(m, tok, pos, emb);
            int n = df_draft(&g_q36_df, emb, tok, pos, k, d, pr);
            free(emb);
            if (n < k) k = n;
            for (int j = 0; j < k; j++) sp->ahead_p[j] = pr[j];
            if (sp->mtp_pstep && sp->mtp_depth && !sp->mtp_force && k > 1) {
                int kp = spec_gate_pick_p(&sp->gate, SPEC_SRC_MTP, k, sp->ahead_p, NULL);
                k = kp < 1 ? 1 : kp;
            }
            if (k && sp->mtp_force) {
                Q36Spec forced = *sp; forced.force = sp->mtp_force; forced.force_row = sp->mtp_force_row;
                for (int j = 1; j <= k; j++) {
                    int t = q36_spec_forced(&forced, k, j, pos, V);
                    if (t >= 0) d[j - 1] = t;
                }
            }
            src = SPEC_SRC_MTP;
        } else
#endif
        if (k) {
            float *hd = falloc(c->hidden);
            t_verify = now_s();
            d[0] = q36_mtp_draft(m, tok, pos, hd);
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
            src = SPEC_SRC_MTP;
        }
    }
    if (!k) {
        sp->forwards++;
        double t0 = now_s();
        if (sp->greedy) m->greedy_out = &sp->next_tok;
        float *logit = step(m, &tok, 1, pos);
        m->greedy_out = NULL;
        spec_gate_forward(&sp->gate, 1, now_s() - t0);
        if (sp->greedy && logit) { sp->next_tok = argmax_first(logit, V); free(logit); logit = NULL; }
        return logit;
    }
    int S = k + 1, picks[Q36_SPEC_ROWS];
    sp->ids[0] = tok; memcpy(sp->ids + 1, d, (size_t)k * sizeof(int));
    m->snap_rows = k; g_q36_rowwise = 1;
    double t0 = t_verify ? t_verify : now_s();
    if (sp->greedy) m->greedy_out = picks;
    float *logit = step_ex(m, sp->ids, S, pos, S);
    m->greedy_out = NULL;
    spec_gate_forward(&sp->gate, S, now_s() - t0);
    m->snap_rows = 0; g_q36_rowwise = 0;
    sp->forwards++; sp->verifies++;
    if (src == SPEC_SRC_MTP) sp->mtp_drafts += (uint64_t)k; else sp->drafts += (uint64_t)k;
    sp->ahead_n = S; sp->ahead_i = 1; sp->ahead_pos = pos; sp->ahead_src = src;
    if (sp->greedy) {   /* each row's argmax: the card's, or the host's scan of the rows' logits */
        if (logit) {
            for (int r = 0; r < S; r++) picks[r] = argmax_first(logit + (int64_t)r * V, V);
            free(logit);
        }
        sp->next_tok = picks[0];
        for (int r = 1; r < S; r++) sp->ahead_tok[r] = picks[r];
        sp->ahead_logit = NULL;
        return NULL;
    }
    sp->ahead_logit = falloc((int64_t)k * V);
    memcpy(sp->ahead_logit, logit + V, (size_t)k * V * sizeof(float));
    return logit;
}

/* End of a generation: verify rows the caller never consumed are undone, so the
 * state is the one plain decoding leaves after the same tokens. */
static void q36_spec_end(Model *m, Q36Spec *sp) {
    if (sp->ahead_n) { sp->ended_ahead = 1; q36_spec_settle(m, sp, sp->ahead_i, 0); }
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) qg_gguf_lock(m, m->graph, 0, 1);   /* a request without a decode step: the dense pages go back */
#endif
}

static void q36_spec_report(const Q36Spec *sp, const char *scope) {
    if (sp->mtp_drafts) {
        char g[384]; spec_gate_describe(&sp->gate, SPEC_SRC_MTP, g, sizeof g);
        /* the graph's drafts skip the gate: what it measured follows "off:" */
        fprintf(stderr, "[qwen36 mtp] %s: %.2f tokens/forward (%llu forwards per %llu tokens) | acceptance %.1f%% (%llu/%llu drafts) | gate %s%s\n", scope,
                sp->forwards ? (double)sp->tokens / sp->forwards : 0.0,
                (unsigned long long)sp->forwards, (unsigned long long)sp->tokens,
                100.0 * sp->mtp_accepted / sp->mtp_drafts, (unsigned long long)sp->mtp_accepted,
                (unsigned long long)sp->mtp_drafts, sp->graph_mtp ? "off: " : "", g);
        q36_mtp_report();
#ifdef COLI_CUDA
        df_report(&g_q36_df);
#endif
    }
    if (sp->graph_mtp) {   /* every verify on the graph is its head's: no lookup line */
        fprintf(stderr, "[qwen36 mtp] %s: %llu drafts below the confidence %.2f left out, %llu steps without the "
                        "head%s\n", scope, (unsigned long long)sp->skipped, sp->min_p, (unsigned long long)sp->idle,
                sp->ended_ahead ? " | ended mid-verify" : "");
        return;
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
    /* Include every generated token in the positional limit. */
    if ((int64_t)np + n_new > g_q36_limit) {
        fprintf(stderr, "[ctx] prompt %d + %d new exceeds the %d-token ceiling\n",
                np, n_new, g_q36_limit);
        exit(1);
    }
    m->max_t = np + n_new;
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    for (int i = 0; i < np; i++) out[i] = prompt[i];
#ifdef COLI_CUDA
    Q36CChain *owned = q36cc_begin_if_idle(m, 0, np);
#endif
    float *logit = step(m, prompt, np, 0);
    qt_stats_mark();   /* [qtier] stats also report the hit rate from here on */
    int len = np;
    Q36Spec *sp = &g_q36_run_spec;
    q36_spec_begin(m, sp, prompt, np);   /* COLI_LOOKUP=1: drafts, every token still the argmax below */
    sp->greedy = !getenv("DUMP") && !getenv("COLI_LOGIT_DUMP");   /* the steps after the prompt's: the argmax only */
    for (int s = 0; s < n_new; s++) {
        int best = sp->next_tok;
        if (logit) {
            dump_logits(logit, c->vocab);
            best = 0; float bv = logit[0];
            for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        }
        if (s == 0 && g_ttft < 0) g_ttft = now_s() - g_gen_t0;   /* record TTFT */
        if (g_stream) { stream_token(best); fflush(stdout); }
        if (s == n_new - 1) { free(logit); out[len++] = best; break; }
        free(logit); out[len++] = best;
        { extern double g_tm_step; double _s0 = tm_now();
          logit = q36_spec_step(m, sp, best, len - 1, n_new - 1 - s);
          if (tm_on()) g_tm_step += tm_now()-_s0; }
    }
    q36_spec_end(m, sp);
#ifdef COLI_CUDA
    if (owned) q36cc_end_request(owned);
#endif
}

static int tf_nll(Model *m, const int *full, int nfull, int np, double *nll_out) {
    Cfg *c = &m->c;
    if (nfull > g_q36_limit) {
        fprintf(stderr, "[ctx] %d tokens exceed the %d-token ceiling\n",
                nfull, g_q36_limit);
        exit(1);
    }
    m->max_t = nfull;
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    double nll = 0; int scored = 0;
#ifdef COLI_CUDA
    Q36CChain *owned = q36cc_begin_if_idle(m, 0, np);
#endif
    float *logit = step(m, full, np, 0);
    for (int i = np; i < nfull; i++) {
        float mx = logit[0]; for (int v = 1; v < c->vocab; v++) if (logit[v] > mx) mx = logit[v];
        double Z = 0; for (int v = 0; v < c->vocab; v++) Z += exp((double)logit[v] - mx);
        nll += -((double)logit[full[i]] - mx - log(Z));
        scored++;
        free(logit); logit = NULL;
        if (i == nfull - 1) break;
        logit = step(m, &full[i], 1, i);
    }
    if (logit) free(logit);
#ifdef COLI_CUDA
    if (owned) q36cc_end_request(owned);
#endif
    *nll_out = nll / scored;
    return scored;
}

#include "argmax_first.h"
/* DEBUG_LOGITS=1 under TF: a mismatched position's top five logits and its top1-top2 gap
 * (colibri.c's dump_top5_logits), so a near tie shows as the small gap it is and not as a
 * bare token mismatch. */
static void tf_top5(int pos, const float *lo, int V, int expected, int got) {
    int idx[5]; float val[5];
    for (int k = 0; k < 5; k++) { idx[k] = -1; val[k] = -INFINITY; }
    for (int i = 0; i < V; i++) { float v = lo[i];
        for (int k = 0; k < 5; k++) if (v > val[k]) {
            for (int j = 4; j > k; j--) { val[j] = val[j-1]; idx[j] = idx[j-1]; }
            val[k] = v; idx[k] = i; break; } }
    double gap = idx[1] >= 0 ? (double)(val[0] - val[1]) : 0.0;
    fprintf(stderr, "[LOGITS] pos=%d top1-top2 gap=%.3e | expected=%d (%.5f)  got=%d (%.5f) | top5:",
            pos, gap, expected, (expected >= 0 && expected < V) ? (double)lo[expected] : 0.0,
            got, (got >= 0 && got < V) ? (double)lo[got] : 0.0);
    for (int k = 0; k < 5 && idx[k] >= 0; k++) fprintf(stderr, " %d:%.5f", idx[k], (double)val[k]);
    fprintf(stderr, "\n");
}

#define Q36_TF_ROWS 256   /* rows of logits held at once (256 x vocab floats) */

/* TF=1 on a .json reference: teacher forcing, colibri.c's forward_all for this engine. The
 * reference's full_ids go through the model as a prompt, Q36_TF_ROWS rows at a time, every
 * row's logits read out (step_ex's nlogits): the argmax at position s is the engine's
 * prediction for full_ids[s+1], the prompt's positions included, which the greedy oracle
 * never looks at. Each position is compared with the reference's tf_pred (the torch model's
 * argmax over one forward of the whole sequence; tools/make_qwen36_tiny.py --emit-ref and
 * tools/make_qwen36_oracle.py write it): a mismatch fails the run, ORACLE_TF_MAX_MISMATCHES
 * of them allowed. A reference without tf_pred gets its predictions printed and fails too,
 * as colibri's does: nothing was validated. DUMP takes every row as it is read; DEBUG_LOGITS=1
 * prints a mismatched position's top five. Returns the exit status. */
static int tf_run(Model *m, const int *full, int nfull, const int *tf, int ntf) {
    Cfg *c = &m->c; int V = c->vocab;
    if (nfull > g_q36_limit) {
        fprintf(stderr, "[ctx] %d tokens exceed the %d-token ceiling\n", nfull, g_q36_limit);
        exit(1);
    }
    if (tf && ntf != nfull) {
        fprintf(stderr, "[tf] tf_pred has %d entries, full_ids %d: not the same sequence\n", ntf, nfull);
        return 1;
    }
    int allowed = 0;
    { const char *a = getenv("ORACLE_TF_MAX_MISMATCHES");
      if (a && *a) {
          char *end = NULL; long v = strtol(a, &end, 10);
          if (end == a || *end || v < 0 || v >= nfull) {
              fprintf(stderr, "[tf] ORACLE_TF_MAX_MISMATCHES must be an integer in [0,%d)\n", nfull);
              return 1;
          }
          allowed = (int)v;
      } }
    int dbg = tf && getenv("DEBUG_LOGITS") && *getenv("DEBUG_LOGITS");
    m->max_t = nfull;
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    int *pred = malloc((size_t)nfull * sizeof(int));
    if (!pred) { fprintf(stderr, "[tf] out of memory\n"); return 1; }
    int finite = 1, mism = 0;
    double t0 = now_s();
    for (int at = 0; at < nfull; at += Q36_TF_ROWS) {
        int S = nfull - at < Q36_TF_ROWS ? nfull - at : Q36_TF_ROWS;
        float *lo = step_ex(m, full + at, S, at, S);
        for (int r = 0; r < S; r++) {
            const float *row = lo + (int64_t)r * V; int s = at + r;
            dump_logits(row, V);
            int ok = 1; for (int v = 0; v < V; v++) if (!isfinite(row[v])) { ok = 0; break; }
            if (!ok) {
                fprintf(stderr, "[tf] non-finite logits at position %d\n", s);
                finite = 0; pred[s] = -1; continue;
            }
            pred[s] = argmax_first(row, V);
            if (tf && pred[s] != tf[s]) {
                mism++;
                fprintf(stderr, "[tf] mismatch pos=%d expected=%d got=%d\n", s, tf[s], pred[s]);
                if (dbg) tf_top5(s, row, V, tf[s], pred[s]);
            }
        }
        free(lo);
    }
    double dt = now_s() - t0;
    int rc;
    if (!tf) {
        printf("TF pred  : "); for (int s = 0; s < nfull; s++) printf("%d ", pred[s]); printf("\n");
        fprintf(stderr, "[tf] the reference has no tf_pred: %d predictions and nothing to compare them with "
                        "(tools/make_qwen36_tiny.py --emit-ref and tools/make_qwen36_oracle.py write it)\n", nfull);
        rc = 1;
    } else {
        printf("TEACHER-FORCING: %d/%d positions match the reference | %.1f pos/s\n", nfull - mism, nfull, nfull / dt);
        if (mism) fprintf(stderr, "[tf] %d/%d mismatches, %d allowed%s\n", mism, nfull, allowed,
                          dbg ? "" : " (DEBUG_LOGITS=1 for the top five logits of each)");
        rc = (!finite || mism > allowed) ? 1 : 0;
    }
    free(pred);
    return rc;
}

static int *read_int_array(jval *o, const char *key, int *n_out) {
    return json_read_int_array(o, key, n_out, 1, 0, INT_MIN);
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
                 int has_seed; uint64_t rng;   /* SUBMIT seed=<n>: per-request sampler state (#1698) */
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

/* The frames go through serve_codec.h, as for the sibling engines: a header longer than
 * the line, a payload that does not end on its newline or a short read end the session
 * instead of reading the rest of the stream as commands. The limits are the ones this
 * reader always had (an image up to 1 GiB, a prompt up to 16 MiB, a decision record up
 * to 64 MiB), the last two checked once the payload is consumed, so a refusal leaves the
 * next frame where it starts. */
#define Q36_MAX_PROMPT_BYTES (1ull << 24)
#define Q36_MAX_DECIDE_BYTES (64ull << 20)
static const ColiServeWireProfile q36_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1ull << 30,
    .require_exact_lf = 1,
};

/* 2: SUBMIT, 3: DECIDE, 4: CANCEL, 5: STOP (a lone serve reads these mid-turn),
 * 0: nothing to run, -1: end of input or a frame the stream cannot recover from. */
static int g_q36_input_lost;   /* a frame broke off: what follows is no longer a header */
static int serve_read_req(FILE *in, FILE *out, ServeReq *q){
    if(g_q36_input_lost) return -1;
    ColiServeCommand c;
    ColiServeReadResult r = coli_serve_read_command(in, &q36_wire, &c);
    if(r == COLI_SERVE_READ_BAD_FRAME) g_q36_input_lost = 1;
    if(r == COLI_SERVE_READ_EOF || r == COLI_SERVE_READ_BAD_FRAME) return -1;
    if(r == COLI_SERVE_READ_NOMEM){
        coli_serve_write_error(out, c.id, c.kind == COLI_SERVE_COMMAND_DECIDE ? "DECIDE_FAILED out of memory" : "out of memory");
        return -1;
    }
    if(r == COLI_SERVE_READ_BAD_REQUEST){
        const ColiServeCommandKind kind = c.kind; int rc = 0;
        if(kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(out, c.id, "bad submit header");
        /* their payload's length is unknown: it cannot be skipped */
        else if(kind == COLI_SERVE_COMMAND_IMAGE){ coli_serve_write_error(out, c.id, "bad image header"); rc = -1; }
        else if(kind == COLI_SERVE_COMMAND_DECIDE && g_clef){ coli_serve_write_error(out, c.id, "BAD_FRAME"); rc = -1; }
        coli_serve_command_dispose(&c);
        return rc;
    }
    if(r != COLI_SERVE_READ_OK) return 0;
    snprintf(q->id, sizeof(q->id), "%s", c.id);
    switch(c.kind){
    case COLI_SERVE_COMMAND_CANCEL: return 4;
    case COLI_SERVE_COMMAND_STOP: return 5;
    case COLI_SERVE_COMMAND_IMAGE:
        if(g_pending_image.present) fprintf(stderr,"[qwen36] a second image arrived before its SUBMIT; dropping the first\n");
        q36_pending_image_clear();
        g_pending_image.bytes = c.payload_bytes; g_pending_image.grid_h = c.grid_h; g_pending_image.grid_w = c.grid_w;
        g_pending_image.patches = coli_serve_command_take_payload(&c); g_pending_image.present = 1;
        return 0;
    case COLI_SERVE_COMMAND_DECIDE:
        /* an engine without a Clef head never announced decide=1: nothing to answer */
        if(!g_clef){ coli_serve_command_dispose(&c); return 0; }
        if(c.payload_bytes > Q36_MAX_DECIDE_BYTES){ coli_serve_command_dispose(&c); coli_serve_write_error(out, q->id, "BAD_FRAME"); return 0; }
        q->slot = c.slot; q->plen = (int)c.payload_bytes;
        q->payload = (char *)coli_serve_command_take_payload(&c);
        return 3;
    case COLI_SERVE_COMMAND_SUBMIT:
        if(c.payload_bytes > Q36_MAX_PROMPT_BYTES){ coli_serve_command_dispose(&c); coli_serve_write_error(out, q->id, "bad submit header"); return 0; }
        q->slot = c.slot; q->max_tok = c.max_tokens; q->temp = c.temperature; q->top_p = c.top_p;
        q->logprobs = c.logprobs; q->pin = c.pin;
        q->has_seed = c.has_seed; q->rng = c.has_seed ? coli_rng_seed(c.seed) : 0;
        q->plen = (int)c.payload_bytes;
        q->payload = (char *)coli_serve_command_take_payload(&c);
        return 2;
    default:
        coli_serve_command_dispose(&c);
        return 0;
    }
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

#ifdef QWEN36_METAL_GRAPH
/* The token that opens a turn of the chat template, -1 without one. */
static int serve_turn_id(void){
    for(int k=0;k<g_nspecial;k++)
        if(!strcmp(g_sp_str[k],"<|im_start|>")) return g_sp_id[k];
    return -1;
}
#endif

/* Un CANCEL per la richiesta in corso, visto SENZA bloccare (#1332).
 *
 * Prima serve_read_req era l'unico posto che leggeva un CANCEL, e viene
 * chiamata solo fra una richiesta e l'altra: quando il comando arrivava, il
 * turno che doveva fermare era gia' finito. Il gateway intanto manda CANCEL e
 * aspetta l'ack tenendo l'ammissione dello scheduler, quindi un client che si
 * disconnette non liberava niente.
 *
 * Returns CANCEL or STOP for `id`; STOP must finish with DONE, not an error.
 *
 * Non legge MAI se stdin non e' pronto: una getline bloccante qui fermerebbe la
 * generazione in attesa di un comando che potrebbe non arrivare mai. */
static int g_q36_mux_slots = 1;
enum { Q36_CONTROL_NONE, Q36_CONTROL_STOP, Q36_CONTROL_CANCEL };
/* Whole frames, as serve_read_req reads them between turns: a SUBMIT or DECIDE that
 * arrives while the one slot is busy is consumed and refused, so its payload is never
 * read as the next header, and an IMAGE is held for the SUBMIT it belongs to. The end
 * of input, or a frame that broke off, lets the turn finish; the next read ends the
 * session. */
static int serve_control_read(FILE *in, FILE *out, int (*ready)(void), const char *id){
    int control = Q36_CONTROL_NONE;
    while(ready()){
        ServeReq q = {0};
        const int r = serve_read_req(in, out, &q);
        if(r < 0) break;
        if(r == 2 || r == 3) coli_serve_write_error(out, q.id, "SLOT_BUSY");
        free(q.payload);
        if(strcmp(q.id, id)) continue;
        if(r == 4) control = Q36_CONTROL_CANCEL;
        else if(r == 5 && control == Q36_CONTROL_NONE) control = Q36_CONTROL_STOP;
    }
    return control;
}
/* KV_SLOTS>1 (serve_mux): the frames a prompt's checks read for the other conversations while one
 * conversation's prompt is read. serve_mux takes them in their order once the prompt is read
 * (q36_mux_held_take), an IMAGE as its own entry so that it stays with the SUBMIT after it; the
 * end of input there is serve_mux's. */
enum { Q36_HELD_IMAGE = 6 };
typedef struct { int r; ServeReq q; unsigned char *patches; unsigned long long bytes; int grid_h, grid_w; } Q36HeldFrame;
static Q36HeldFrame *g_q36_held;
static int g_q36_nheld, g_q36_held_cap, g_q36_held_eof;
static int q36_mux_hold(const Q36HeldFrame *f){
    if(g_q36_nheld == g_q36_held_cap){
        const int cap = g_q36_held_cap ? 2 * g_q36_held_cap : 8;
        Q36HeldFrame *grown = realloc(g_q36_held, (size_t)cap * sizeof *grown);
        if(!grown) return 0;
        g_q36_held = grown; g_q36_held_cap = cap;
    }
    g_q36_held[g_q36_nheld++] = *f;
    return 1;
}
/* The prompt's STOP or CANCEL for `id` (CANCEL wins), the other conversations' frames held: the
 * ones an earlier prompt's checks held first (a request taken from them may find its CANCEL
 * there), then the ones on stdin. Never blocks. */
static int q36_mux_control(const char *id){
    int control = Q36_CONTROL_NONE;
    for(int i = 0; i < g_q36_nheld; ){
        Q36HeldFrame *f = &g_q36_held[i];
        if((f->r == 4 || f->r == 5) && !strcmp(f->q.id, id)){
            if(f->r == 4) control = Q36_CONTROL_CANCEL;
            else if(control == Q36_CONTROL_NONE) control = Q36_CONTROL_STOP;
            free(f->q.payload);
            memmove(f, f + 1, (size_t)(g_q36_nheld - i - 1) * sizeof *f);
            g_q36_nheld--;
        } else i++;
    }
    while(!g_q36_held_eof && coli_serve_stdin_ready()){
        Q36HeldFrame f = {0};
        f.r = serve_read_req(stdin, stdout, &f.q);
        if(f.r < 0){ g_q36_held_eof = 1; break; }
        if((f.r == 4 || f.r == 5) && !strcmp(f.q.id, id)){
            if(f.r == 4) control = Q36_CONTROL_CANCEL;
            else if(control == Q36_CONTROL_NONE) control = Q36_CONTROL_STOP;
            free(f.q.payload);
            continue;
        }
        if(f.r == 0){   /* an IMAGE (the SUBMIT before this prompt took its own) or a frame answered there */
            if(!g_pending_image.present) continue;
            f.r = Q36_HELD_IMAGE; f.patches = g_pending_image.patches; f.bytes = g_pending_image.bytes;
            f.grid_h = g_pending_image.grid_h; f.grid_w = g_pending_image.grid_w;
            memset(&g_pending_image, 0, sizeof g_pending_image);
        }
        if(!q36_mux_hold(&f)){
            /* no memory to keep it: the request is answered at once instead of lost */
            if(f.r == 2 || f.r == 3) coli_serve_write_error(stdout, f.q.id, "SLOT_BUSY");
            free(f.q.payload); free(f.patches);
        }
    }
    return control;
}
/* The first held frame for serve_mux, as serve_read_req returns one: an IMAGE goes back to
 * g_pending_image for the SUBMIT after it, and gives 0. */
static int q36_mux_held_take(ServeReq *q){
    Q36HeldFrame f = g_q36_held[0];
    memmove(g_q36_held, g_q36_held + 1, (size_t)(--g_q36_nheld) * sizeof *g_q36_held);
    if(f.r != Q36_HELD_IMAGE){ *q = f.q; return f.r; }
    if(g_pending_image.present) fprintf(stderr,"[qwen36] a second image arrived before its SUBMIT; dropping the first\n");
    q36_pending_image_clear();
    g_pending_image.patches = f.patches; g_pending_image.bytes = f.bytes;
    g_pending_image.grid_h = f.grid_h; g_pending_image.grid_w = f.grid_w; g_pending_image.present = 1;
    return 0;
}
static int serve_control_pending(const char *id){
    if(g_q36_mux_slots > 1) return q36_mux_control(id);
    return serve_control_read(stdin, stdout, coli_serve_stdin_ready, id);
}

/* A served prompt's checks for its STOP or CANCEL: the one before its forward, then one before
 * each layer or chunk. COLI_PROMPT_BREAK_AFTER=n (tests, as prompt_break.h has it): stdin is
 * read from the (n+1)-th check of the request on, so a CANCEL written with its SUBMIT stops
 * the forward after n-1 layers, in the middle of the state it changes. */
static int g_q36_prompt_checks;
static int q36_prompt_check(const char *id) {
    static int after = -1;
    if (after < 0) { const char *e = getenv("COLI_PROMPT_BREAK_AFTER"); after = e && atoi(e) > 0 ? atoi(e) : 0; }
    if (g_q36_prompt_checks++ < after) return Q36_CONTROL_NONE;
    return serve_control_pending(id);
}
static int serve_prefill_poll(void *id) {
    return q36_prompt_check((const char *)id);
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
    {
        const int held=qt_is_resident(i,e)?2:vkt_map_tier(i,e);   /* 2 on a CUDA/Vulkan device, 1 in the host pool (RAM) */
        cells[(size_t)i*cols+e]=(uint8_t)((held?held:slot_indexed(m,i,e)?1:0)<<6);
    }
    pthread_mutex_unlock(&g_pilot_mx);
#ifdef QWEN36_METAL_GRAPH
    if(QWEN_GRAPH(m))   /* the graph's experts are in its one cache, which takes its own lock */
        for(int i=0;i<rows;i++) for(int e=0;e<cols;e++)
            cells[(size_t)i*cols+e]=(uint8_t)((qgc_contains(m->global_cache,i*cols+e)?1:0)<<6);
#endif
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
typedef struct { double s_disk, s_attn, s_moe, s_head, t0; uint64_t hits, miss; int cached_tokens; } Q36ReqClock;
/* the expert cache's hit rate over a request's decoding, for DONE (it said 0.0, and
 * tools/datapoint.py read a 0% hit rate for every qwen36 run, #2081) */
static double q36_turn_hit(const Model *m, const Q36ReqClock *c) {
    const double h = (double)(m->hits - c->hits), n = h + (double)(m->miss - c->miss);
    return n > 0 ? 100.0 * h / n : 0.0;
}

/* A model whose state is attention alone: every layer full attention, no sliding window,
 * no MTP head, no picture rows. Its rows depend on their prefix and nothing later, so a
 * prompt that leaves the held state in the middle can resume there (kv_prefix_common), as
 * olmoe.c does. Qwen3-Coder (qwen3_moe) and the dense Qwen3 are this; the hybrid Qwen3.6
 * and Qwen3.8 carry a DeltaNet recurrence, which cannot be cut back, and keep the
 * all-or-nothing reuse. One sequence only: the multiplexed slots keep their own. */
static int q36_attention_only(const Model *m) {
    const Cfg *c = &m->c;
    if (c->win_layer || c->window > 0 || g_q36_mtp.on || m->vis_rows_n > 0 || g_q36_mux_slots > 1)
        return 0;
    for (int i = 0; i < c->n_layers; i++) if (!c->is_attn[i]) return 0;
    return 1;
}

/* Back to the first `len` positions of the held state: what q36_spec_rollback does for
 * a verify, without the recurrence there is none of. The device mirrors keep their rows
 * up to `len` and take the rest again from the host. */
static void q36_rewind(Model *m, int len) {
#ifdef COLI_VULKAN
    q36c_rollback(m, -1, len);
#endif
#ifdef COLI_CUDA
    q36cc_rollback(m, -1, len);
#endif
    m->kv_len = len;
    if (m->kvp.len > len) m->kvp.len = len;
}

#ifdef COLI_CUDA
static void q36cc_reserve_prompt_cache(Model *m, int need, int max_ctx) {
    Q36CChain *ch = g_cuda_chain ? q36cc_of(m) : NULL;
    m->max_t = need;
    if (q36cc_prompt_cache_enabled(ch) && need > m->kv_cap) {
        int step = m->kv_cap / 8 > 1024 ? m->kv_cap / 8 : 1024;
        int cap = m->kv_cap ? ((m->kv_cap + step + 1023) / 1024) * 1024 : 2048;
        if (cap < need) cap = ((need + (need / 8 > 1024 ? need / 8 : 1024) + 1023) / 1024) * 1024;
        m->max_t = cap > max_ctx ? max_ctx : cap;
    }
    ensure_kv(m);
}

static int q36cc_reuses_live_prefix(Model *m, const int *ids, int np) {
    if (!q36_3090_uses_exact_cache(m->kv_len, np - m->kv_len)) return 0;
    int held = kv_prefix_reuse(&m->kvp, ids, np);
    if (held != m->kv_len || !q36_ring_holds(m->ring_pos, m->kv_ring, held - m->c.window + 1, held) ||
        coli_pin_best(&g_pins, ids, np) >= 0) return 0;
    if (q36_ps_on(m)) {
        for (int i = 0; i < g_q36_ps.nck; i++) {
            const ColiPsCkpt *ck = &g_q36_ps.ck[i];
            int len = ck->depth * g_q36_ps.B + ck->tail;
            if (ck->live && len > held + coli_ps_min_gain(&g_q36_ps) && len < np) return 0;
        }
    }
    return 1;
}
#endif

/* A request's prompt into the conversation the Model holds: its tokens and image,
 * the budget, ACCEPT, the prefix reuse and the pins, the prefill and its read-out.
 * 1 with the prompt's ids and the logits after it; 0 when the request ended here,
 * its ERROR written. serve_one and serve_mux start every request here. */
static int q36_serve_start(Model *m, ServeReq *q, int **ids_out, int *np_out, float **lo_out,
                           Q36ReqClock *clk, int *prefill_at){
    int *ids=NULL, np=0;
#ifdef COLI_VULKAN
    q36c_retry(m);   /* a chain that stopped with the device alive comes back (vkc_chain_retry) */
#endif
    encode_text(q->payload, &ids, &np);          /* payload is raw prompt text; qwen36 adds no BOS */
    if(g_pending_image.present){
        Cfg *vc = &m->c;
        if(!m->vis_ready){
            if(QWEN_GRAPH(m) && vc->vis_depth)
                printf("ERROR %s the Metal graph takes no images; COLI_METAL=0 runs the CPU engine, which does\n",q->id);
            else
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
#ifdef QWEN36_METAL_GRAPH
    if(m->graph && q->logprobs > 0){   /* the graph returns the last row's logits only */
        printf("ERROR %s the Metal graph returns no prompt logprobs; COLI_METAL=0 runs the CPU engine, which does\n",q->id);
        fflush(stdout); free(ids); return 0;
    }
    if(m->graph && q->pin){
        static int said_pin;
        if(!said_pin){ said_pin = 1; fprintf(stderr, "[qwen36-metal] pin=1: the Metal graph keeps no pins (its state is on the GPU); the requests run without\n"); }
    }
#endif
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
#ifdef COLI_CUDA
    q36cc_dm_flush_books(q36cc_of(m), m);   /* park, rewind and prefix restores may read or overwrite the host KV */
#endif
    q36_park_decide(m, ids, np, q->max_tok);   /* a conversation parked by the last request: back, kept or dropped */
    int need = np + q->max_tok;
    m->max_t = need;
#ifdef COLI_CUDA
    Q36CChain *request_chain = g_cuda_chain ? q36cc_of(m) : NULL;
    const int select_live_cache = request_chain && request_chain->device_profile == Q36_GPU_3090 && !q->pin && !q->logprobs &&
                             !m->vis_rows_n && !kv_prefix_off();
    const int defer_cache_growth = request_chain && q36_has_request_rules(request_chain->device_profile) && !request_chain->failed && m->K != NULL;
    if (defer_cache_growth) m->max_t = m->kv_cap;
    else {
        int direct = select_live_cache && q36cc_reuses_live_prefix(m, ids, np) ? m->kv_len : 0;
        q36cc_begin_request(request_chain, direct, np - direct, direct != 0);
        q36cc_reserve_prompt_cache(m, need, max_ctx);
    }
#else
    ensure_kv(m);
#endif
    /* A chat client resends the whole transcript every turn. If this prompt
     * begins with the ids the current state was built from, that state already
     * IS the state at those positions: prefill only the tail. Either the reused
     * positions are token-identical or nothing is reused -- there is no partial
     * case, because nothing here can rewind a state. COLI_KV_PREFIX=0 turns it
     * off for an A/B; COLI_PREFIX_LOG=1 reports the decision and its reason,
     * because "it did not get faster" is otherwise indistinguishable from
     * "reuse is not wired up". */
    int reuse = kv_prefix_off() ? 0 : kv_prefix_reuse(&m->kvp, ids, np);
    /* the sliding layers' rings must still hold the window before the first fresh token */
    if (reuse && !q36_ring_holds(m->ring_pos, m->kv_ring, reuse - m->c.window + 1, reuse)) reuse = 0;
    /* Attention alone resumes where the prompt leaves the held state: a client that starts
     * a new task on the same system prompt and tools, or changes a turn, reads only what
     * follows the shared positions. A read-out asks a frame for every position, so it
     * reads the whole prompt. */
    int rewind = 0;
    if (!reuse && !kv_prefix_off() && q->logprobs == 0 && q36_attention_only(m) && !QWEN_GRAPH(m))
        rewind = kv_prefix_common(&m->kvp, ids, np);
    if (getenv("COLI_PREFIX_LOG")) {
        if (reuse)
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens (%.0f%%)\n",
                    reuse, np, 100.0 * reuse / np);
        else if (rewind)
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens (%.0f%%), up to where it leaves the held state\n",
                    rewind, np, 100.0 * rewind / np);
        else
            fprintf(stderr, "[PREFIX] no reuse: held=%d cap=%d prompt=%d%s%s\n",
                    m->kvp.len, m->kvp.cap, np, m->kvp.tainted ? " tainted" : "",
                    (m->kvp.len > 0 && m->kvp.len < np) ? " (diverged)" : "");
        if (!reuse && !rewind) kv_prefix_miss_log(&m->kvp, ids, np, decode_id_to_bytes);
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
#ifdef QWEN36_METAL_GRAPH
    if (!m->graph)   /* pins copy the CPU engine's state; the graph keeps its own on the GPU */
#endif
    {
        int pinned = pin_restore(m, ids, np);
        if (pinned) { reuse = pinned; g_pin_use_logit = 1; }
    }
    /* a retry, an edited or re-rendered last answer: back to where the last prompt ended */
    const float *pes_logit = NULL;
    if (!reuse && q->logprobs == 0 && !q->pin) {
        reuse = q36_pes_restore(m, ids, np, &pes_logit);
        if (reuse && getenv("COLI_PREFIX_LOG")) {
            fprintf(stderr, "[PREFIX] resuming from the prompt-end snapshot: %d of %d prompt tokens\n", reuse, np);
            fflush(stderr);
        }
    }
    /* the prompt the store holds further than the slot does: another conversation's on the same
     * system prompt, or this one's before another took the slot (q36_ps_take) */
    if (q->logprobs == 0 && !pes_logit) {
        int got = q36_ps_take(m, ids, np, reuse > rewind ? reuse : rewind);
        if (got) { reuse = got; rewind = 0; g_pin_use_logit = 0; }
    }
    g_echo_k = q->logprobs; g_echo_id = q->id;
#ifdef QWEN36_METAL_GRAPH
    /* With the graph a chat turn also finds the state where the previous
     * prompt's last turn opened (its last <|im_start|>): the template rewrites
     * the open turn's header and <think> block with the answer, so a prompt
     * that resends the conversation usually diverges right after it, where
     * kv_prefix_reuse finds nothing. The forward keeps a copy of the DeltaNet
     * state there; the KV rows before it stay where they are. */
    int snap_cut = np - 1, snap_armed = 0;
    if (m->graph && g_q36_mux_slots==1 && !kv_prefix_off()) {   /* COLI_KV_PREFIX=0: no reuse at all, as on the CPU engine */
        Qwen36Graph *g = m->graph; int turn = serve_turn_id();
        for (int i = np - 1; i > 0; i--) if (ids[i] == turn) { snap_cut = i; break; }
        int snap_ok = g->snap_len > 0 && g->snap_len <= snap_cut &&
                      !memcmp(ids, g->snap_ids, (size_t)g->snap_len * sizeof(int));
        if (snap_ok && reuse < g->snap_len) {
            qg_snapshot_load(m); reuse = g->snap_len;
            kv_prefix_clear(&m->kvp); kv_prefix_record(&m->kvp, ids, 0, reuse);
            fprintf(stderr, "[qwen36] prompt of %d tokens: %d from the previous turn\n", np, reuse);
        } else if (!snap_ok) g->snap_len = 0;   /* its KV rows are about to be overwritten */
    }
#endif
    /* The read-out promises a frame for EVERY prompt position, starting at 0. A live
     * prefix is not recomputed, so its positions would carry no frame at all -- the hole
     * the gateway refuses by name (engine_pinned_prefix_not_echoed) rather than serving
     * logprobs shifted by a token. A request that asked for the channel therefore never
     * resumes one: it is a scoring request, not a chat turn, and it pays a full prefill.
     * The pin path above is untouched -- a photograph carries the logits for the position
     * that follows it, so it still resumes. */
    if (g_echo_k > 0 && !g_pin_use_logit) reuse = 0;
#ifdef COLI_CUDA
    int reused_tokens = !reuse && !g_pin_use_logit ? rewind : reuse;
    q36cc_begin_request(request_chain, reused_tokens, np - reused_tokens, select_live_cache);
    if (defer_cache_growth) {
        q36cc_reserve_prompt_cache(m, need, max_ctx);
        if (reused_tokens > m->kvp.len) {
            reuse = rewind = g_pin_use_logit = 0; pes_logit = NULL;
            q36cc_begin_request(request_chain, 0, np, 0);
        }
    }
#endif
    if (!reuse) {
        q36_park(m, np, q->max_tok);   /* a short request keeps the conversation (q36_unpark) */
        if (rewind > 0 && !g_pin_use_logit) {
            q36_rewind(m, rewind);     /* parked first: the copy holds the whole conversation */
            reuse = rewind;
        } else {
            reset_recurrent(m); m->kv_len = 0;
        }
    }
#ifdef QWEN36_METAL_GRAPH
    if (m->graph && g_q36_mux_slots==1 && !kv_prefix_off()) snap_armed = snap_cut > reuse && qg_snapshot_arm(m, snap_cut);
#endif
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
     * only once the whole prompt was read). With several conversations
     * (serve_mux) the checks hold the other conversations' frames for serve_mux,
     * which reads them in their order after the prompt (q36_mux_control). */
    int interruptible = q->logprobs == 0
                       && !getenv("DUMP_LAYERS") && !m->vis_rows
                       && !qq_active();
    /* The Metal graph is given the control too and does not poll it: a control
     * that arrives during its prompt is taken below, once the prompt is read. */
    Q36StepControl control = {serve_prefill_poll, q->id, Q36_CONTROL_NONE};
    g_q36_prompt_checks = 0;
    int prefill_control = q36_prompt_check(q->id);
    float *lo = NULL;
    if (!prefill_control && pes_logit) {   /* the prompt is the snapshot: nothing to read */
        lo = falloc(m->c.vocab);
        memcpy(lo, pes_logit, (size_t)m->c.vocab * sizeof(float));
#ifdef QWEN36_METAL_GRAPH
    } else if (!prefill_control && prefill_at && m->graph && interruptible &&
               !q->pin && np > reuse) {
        *prefill_at = reuse;
#endif
    } else if (!prefill_control) {
        /* read in pieces where the prompt's messages start, the state there kept for later requests */
        int marks[2], nm = q->logprobs == 0 ? q36_ps_marks(m, ids, np, reuse, marks) : 0, at = reuse;
        for (int k = 0; k < nm && !prefill_control; k++) {
            free(step_ex_control(m, ids + at, marks[k] - at, at, 1, interruptible ? &control : NULL));
            prefill_control = control.result;
            if (!prefill_control) { q36_ps_save(m, ids, marks[k], 1); at = marks[k]; }
        }
        if (!prefill_control) {
            lo = step_ex_control(m, ids + at, np - at, at, 1,
                                 interruptible ? &control : NULL);
            prefill_control = control.result;
        }
    }
    /* Also honor a control arriving during the final projection before DATA.
     * In that case the fully completed prefix is still safe to reuse. */
    if(!prefill_control) prefill_control = serve_control_pending(q->id);
#ifdef QWEN36_METAL_GRAPH
    /* The forward ran whole (lo): its copy of the state where the turn opens counts, whether the
     * request goes on or a STOP or CANCEL ends it below. The graph takes a control only here,
     * once the prompt is read, and a client that sends the conversation again starts from the copy. */
    if (snap_armed && lo) qg_snapshot_taken(m, ids);
#endif
    if(prefill_control){
        /* a STOP or CANCEL seen once the prompt was read whole: the state is its end, the
         * snapshot a client that sends the same prompt again resumes from */
        if(lo && !q->pin && q->logprobs == 0){ q36_pes_take(m, ids, np, lo); q36_pes_commit(m); }
        free(lo);
#ifdef QWEN36_METAL_GRAPH
        /* no decode step follows and q36_spec_end is not reached: a GGUF's dense matrices go back here */
        if (m->graph) qg_gguf_lock(m, m->graph, 0, 1);
#endif
        g_echo_k = 0; g_echo_id = NULL;
        if(getenv("COLI_PREFIX_LOG")){   /* what the next request finds (prompt_break.h's line) */
            fprintf(stderr,"[PREFIX] %s while reading the prompt: %d of %d prompt tokens held\n",
                    prefill_control == Q36_CONTROL_CANCEL ? "cancelled" : "stopped", m->kv_len, np);
            fflush(stderr);
        }
        if(prefill_control == Q36_CONTROL_CANCEL) printf("ERROR %s CANCELLED\n",q->id);
        else printf("DONE %s STAT 0 0.000 0.0 %.2f %d 0 cached=%d\n",q->id,rss_gb(),np,reuse);
        fflush(stdout);
#ifdef COLI_CUDA
        q36cc_end_request(request_chain);
#endif
        free(ids);
        return 0;
    }
    qt_stats_mark();
#ifdef QWEN36_METAL_GRAPH
    if (!m->graph)   /* both copy the CPU engine's state */
#endif
    {
        if (q->pin) pin_save(m, ids, np, lo);
        else if (q->logprobs == 0) q36_pes_take(m, ids, np, lo);   /* its state after the first token: q36_pes_commit */
    }
    clk->s_disk=m->t_disk; clk->s_attn=tm_sum(0)+tm_sum(1); clk->s_moe=tm_sum(2); clk->s_head=tm_sum(5);
    clk->hits=m->hits; clk->miss=m->miss;
    clk->t0=now_s();
    clk->cached_tokens=reuse;
    g_echo_k = 0; g_echo_id = NULL;   /* la lettura riguarda il prefill, non la decodifica */
    g_q36_mtp.voc_reuse = reuse;
    *ids_out=ids; *np_out=np; *lo_out=lo;
    return 1;
}

static void serve_one_turn(Model *m, ServeReq *q){
    int *ids=NULL, np=0; float *lo=NULL; Q36ReqClock clk;
    if(!q36_serve_start(m,q,&ids,&np,&lo,&clk,NULL)) return;
    int gen=0, limited=1, forwards=1;   /* il prefill e' il primo forward */
    const double s_disk=clk.s_disk, s_attn=clk.s_attn, s_moe=clk.s_moe, s_head=clk.s_head;
    int eos_ids[Q36_MAX_EOS + 4]; int n_eos=serve_eos_ids(eos_ids,Q36_MAX_EOS + 4);
    double t0=clk.t0;
    unsigned char sbuf[16]; int sbn=0;
    Q36Spec spec; q36_spec_begin(m, &spec, ids, np);   /* COLI_LOOKUP=1: drafts, every token still sampled from the exact logits */
    /* temperature 0 and no logprobs: the steps after the prompt's hand back their argmax only (Q36_GREEDY_CARD) */
    spec.greedy = q->temp <= 0.f && q->logprobs == 0 && !getenv("COLI_LOGIT_DUMP") && !getenv("DUMP");
    for(int s=0;s<q->max_tok;s++){
        int tk;
        if(lo){ dump_logits(lo, m->c.vocab);
                tk = serve_sample_rng(lo, m->c.vocab, q->temp, q->top_p, q->has_seed ? &q->rng : NULL); }
        else tk = spec.next_tok;
        /* La coda si calcola PRIMA della free: dopo, lo non c'e piu. */
        char lptail[1024]; lptail[0]=0;
        if(q->logprobs>0) coli_logprob_tail(lptail,sizeof lptail,lo,m->c.vocab,tk,q->logprobs);
        free(lo); lo=NULL;
        int is_eos=0; for(int e=0;e<n_eos;e++) if(tk==eos_ids[e]) is_eos=1;
        if(is_eos){ limited=0; break; }
        unsigned char tmp[256]; int tn=0; decode_id_to_bytes(tk, tmp, &tn);
        if(q->logprobs>0){
            serve_data_lp(q->id,(char*)tmp,tn,lptail);
        } else {
            unsigned char chunk[256]; int cn=0; utf8_drain(sbuf,&sbn,tmp,tn,chunk,&cn);
            if(cn>0) serve_data(q->id,(char*)chunk,cn);
        }
        gen++; q36_ledger_token();
        if(s == 0) q36_pes_commit(m);   /* the first token is out; the state is still the prompt's end */
        /* #1332: una guardata a stdin per token. Il costo e' una select con
         * timeout zero; il guadagno e' che il gateway smette di aspettare un
         * turno che nessuno vuole piu'. */
        int control = serve_control_pending(q->id);
        if(control == Q36_CONTROL_STOP){ limited=0; break; }
        if(control == Q36_CONTROL_CANCEL){
            free(lo); lo=NULL;
            q36_spec_end(m, &spec);
#ifdef COLI_CUDA
            q36cc_end_request(q36cc_of(m));
#endif
            q36_spec_free(&spec);   /* the state of the tokens fed, drafts undone */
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
    q36_pes_commit(m);   /* a turn that ended on its first token (an EOS) */
    q36_spec_end(m, &spec);
#ifdef COLI_CUDA
    q36cc_end_request(q36cc_of(m));
#endif
    forwards += (int)spec.forwards;
    if(sbn>0) serve_data(q->id,(char*)sbuf,sbn);   /* flush trailing partial UTF-8 */
    free(lo); free(ids);
    double dt=now_s()-t0;
    hits_emit(m);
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
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d cached=%d\n",q->id,gen,
           dt>0?gen/dt:0.0,q36_turn_hit(m,&clk),rss_gb(),np,limited,clk.cached_tokens);
    fflush(stdout);
    /* the conversation as the turn left it, for its next turn after another took the slot (one as
     * long as a parked one at least: COLI_PARK_MIN) */
    {
        const char *mn = getenv("COLI_PARK_MIN");
        const int least = mn && atoi(mn) > 0 ? atoi(mn) : Q36_PARK_MIN;
        if (m->kv_len >= least && m->kvp.len == m->kv_len) q36_ps_save(m, m->kvp.fed, m->kv_len, 1);
    }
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
/* one request on its own; a conversation it parked waits for the next request (q36_park_decide) */
static void serve_one(Model *m, ServeReq *q){
    serve_one_turn(m, q);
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
 * them. A request's frames are a lone request's; they interleave by id. With the MTP head
 * on the CUDA chain's card, the greedy conversations draft within a budget of rows a step
 * (q36_mux_budget); a step's rows verify them as one conversation's verify does, each row a
 * decode step's bits, so every conversation's text is its plain decoding's. STOP finishes with
 * DONE; CANCEL ends with ERROR CANCELLED, as in serve_one. A Clef DECIDE runs at once on its slot. */
static Q36Seq *g_q36_mux_seq;   /* [slots]: the conversations the Model does not hold */
static int g_q36_mux_cur;       /* the slot the Model holds, -1 when every one is parked */

typedef struct {
    ServeReq q;
    int active, cancel, stop, limited, forwards;
    int waiting; unsigned long long wseq;   /* read, waiting for a place on the device (q36_mux_room), in arrival order */
    int *ids, np, gen;
    int prefill_at;   /* next absolute prompt position, or -1 when ready to sample */
    int prefill_blocks, interleaved_blocks;
    float *lo;                  /* the logits the next pick reads */
    Q36ReqClock clk;
    unsigned char sbuf[16]; int sbn;
    /* the last step's drafts (q36_mux_settle): d[0..dn) fed after tok0 at pos0, their rows' logits
     * in ahead, acc of them accepted (picked from those logits next, before the next row's token) */
    int d[Q36_SPEC_ROWS], dn, acc, tok0, pos0, snap0;
    float *ahead;
    unsigned long long drafts, accepted;
} Q36MuxReq;

static void q36_mux_bind(Model *m, int slot){
#ifdef COLI_CUDA
    if (slot >= 0 && g_q36_mcv) q36_mtp_conv_bind(m, slot);   /* the MTP head's state follows the conversation */
#endif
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
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) m->graph->L=m->graph->banks[slot<0 ? 0:slot];
#endif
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
#ifdef QWEN36_METAL_GRAPH
    if (m->graph && g_q36_mux_seq) {
        Qwen36Graph *g=m->graph;
        g->banks[0]=g->L;
        g->last_rows=q36_tensor_new((size_t)n*m->c.hidden*sizeof(float));
        g->head_rows=q36_tensor_new((size_t)n*m->c.vocab*sizeof(float));
        if (!g->last_rows || !g->head_rows) return 0;
        for(int j=1;j<n;j++){
            if(!kv_prefix_alloc(&g_q36_mux_seq[j].kvp,m->max_t)) return 0;
            g->banks[j]=calloc(m->c.n_layers,sizeof(QgLayer));
            if(!g->banks[j]) return 0;
            for(int i=0;i<m->c.n_layers;i++){
                QgLayer *b=g->banks[j]+i,*a=g->L+i;
                *b=*a;
                b->kc=b->vc=b->state=b->ring=NULL;
#define SLOT_TENSOR(f) if(a->f && !(b->f=q36_tensor_new(q36_tensor_bytes(a->f)))) return 0
                SLOT_TENSOR(kc); SLOT_TENSOR(vc); SLOT_TENSOR(state); SLOT_TENSOR(ring);
#undef SLOT_TENSOR
            }
        }
        g_q36_mux_cur=0;
        fprintf(stderr,"[continuous-metal] graphs=1 slots=%d context=%d\n",n,g->cap);
        return 1;
    }
#endif
    if (!g_q36_mux_seq || !m->K) return 0;
    for (int i = 1; i < n; i++) if (!q36_seq_alloc(m, &g_q36_mux_seq[i])) return 0;
    g_q36_mux_cur = 0;
    return 1;
}

/* A request's end, as serve_one ends one. */
static void q36_mux_finish(Model *m, Q36MuxReq *r){
    free(r->lo); r->lo = NULL; free(r->ids); r->ids = NULL; r->active = 0;
    if (g_q36_mux_busy && r->q.slot >= 0 && r->q.slot < g_q36_mux_slots) g_q36_mux_busy[r->q.slot] = 0;   /* its place may go to a waiting one */
    free(r->ahead); r->ahead = NULL; r->dn = r->acc = 0;
    if (g_q36_mux_cur != r->q.slot) q36_mux_bind(m, r->q.slot);
    /* an image turn's rope positions go with the turn, as q36_vision_detach drops them */
    free(m->mpos); m->mpos = NULL; m->mpos_len = m->rope_delta = 0;
    if (r->sbn > 0) serve_data(r->q.id, (char *)r->sbuf, r->sbn);   /* the trailing partial UTF-8 */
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
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d cached=%d\n", r->q.id, r->gen,
           dt > 0 ? r->gen / dt : 0.0, q36_turn_hit(m, &r->clk), rss_gb(), r->np, r->limited,
           r->clk.cached_tokens);
    fflush(stdout);
    /* the slot's conversation as the turn left it, for its next turn on another slot (one as long
     * as a parked one at least: COLI_PARK_MIN) */
    const char *mn = getenv("COLI_PARK_MIN");
    const int least = mn && atoi(mn) > 0 ? atoi(mn) : Q36_PARK_MIN;
    if (m->kv_len >= least && m->kvp.len == m->kv_len) q36_ps_save(m, m->kvp.fed, m->kv_len, 1);
}

/* The next token of an active request, as serve_one's loop picks and sends it: 1
 * with the token when the request goes on, 0 when it ended. */
static int q36_mux_pick(Model *m, Q36MuxReq *r, const int *eos_ids, int n_eos, int *tk_out){
    if (r->stop) r->limited = 0;
    if (r->cancel || r->stop || r->gen >= r->q.max_tok) { q36_mux_finish(m, r); return 0; }
    dump_logits(r->lo, m->c.vocab);
    int tk = serve_sample_rng(r->lo, m->c.vocab, r->q.temp, r->q.top_p, r->q.has_seed ? &r->q.rng : NULL);
    char lptail[1024]; lptail[0] = 0;
    if (r->q.logprobs > 0) coli_logprob_tail(lptail, sizeof lptail, r->lo, m->c.vocab, tk, r->q.logprobs);
    free(r->lo); r->lo = NULL;
    for (int e = 0; e < n_eos; e++) if (tk == eos_ids[e]) { r->limited = 0; q36_mux_finish(m, r); return 0; }
    unsigned char tmp[256]; int tn = 0; decode_id_to_bytes(tk, tmp, &tn);
    if (r->q.logprobs > 0) serve_data_lp(r->q.id, (char *)tmp, tn, lptail);
    else {
        unsigned char chunk[256]; int cn = 0; utf8_drain(r->sbuf, &r->sbn, tmp, tn, chunk, &cn);
        if (cn > 0) serve_data(r->q.id, (char *)chunk, cn);
    }
    r->gen++; q36_ledger_token();
#ifdef COLI_CUDA
    if (g_q36_mcv) q36_mtp_vocab_step(tk);   /* the draft vocabulary counts it, as a lone request's */
#endif
    /* the next logits are not needed after the last requested token (serve_one) */
    if (r->gen >= r->q.max_tok) { q36_mux_finish(m, r); return 0; }
    *tk_out = tk; return 1;
}

#ifdef COLI_CUDA
/* The drafts a step's rows verified for request r (mux slot `slot`), right after the step with every
 * conversation parked: picked as the next tokens will be (greedy: serve_sample's argmax) while they
 * match, the generation goes on and no end token comes; the rest undone (q36cc_mux_rollback: the state
 * after the last standing row, the positions past it gone). Then the MTP head reads the standing rows
 * (hid: the step's rows of r, after the final norm). */
static void q36_mux_settle(Model *m, Q36MuxReq *r, int slot, const float *hid, const int *eos_ids, int n_eos) {
    const int V = m->c.vocab;
    int acc = 0;
    if (r->dn) {
        const float *row = r->lo;
        while (acc < r->dn && !r->stop && !r->cancel && r->gen + acc + 1 < r->q.max_tok) {
            dump_logits(row, V);
            const int t = serve_sample_rng(row, V, r->q.temp, r->q.top_p, r->q.has_seed ? &r->q.rng : NULL);
            int end = t != r->d[acc];
            for (int e = 0; e < n_eos && !end; e++) end = t == eos_ids[e];
            if (end) break;
            row = r->ahead + (int64_t)acc * V; acc++;
        }
        if (acc < r->dn) {
            Q36Seq *q = &g_q36_mux_seq[slot];
            const int len = r->pos0 + acc + 1;
            if (!q36cc_mux_rollback(m, slot, r->snap0 + acc, len)) {
                fprintf(stderr, "[qwen36] KV_SLOTS: a verify's rejected drafts could not be undone on the device\n");
                exit(1);
            }
            q->kv_len = len;
            if (q->kvp.len > len) q->kvp.len = len;
        }
        r->drafts += (unsigned long long)r->dn; r->accepted += (unsigned long long)acc;
    }
    if (hid && q36_mtp_conv_bind(m, slot)) {
        int ids[Q36_SPEC_ROWS];
        ids[0] = r->tok0;
        for (int j = 0; j < acc; j++) ids[j + 1] = r->d[j];
        q36_mtp_feed_rows(m, ids, acc + 1, r->pos0, hid);
    }
    r->acc = acc; r->dn = 0;
}
/* Q36_MUX_ROWS (default 8): the rows a step holds, the conversations' own and their drafts. On an RTX
 * PRO 4000 a step of 8 rows costs 1.2-1.4 decode steps on the tensor cores (bd_mmg_k) and 32 rows 4 to 5,
 * more than their drafts bring: the drafts share what the conversations leave of 8. */
static int q36_mux_budget(void) {
    static int b = -1;
    if (b < 0) { const char *e = getenv("Q36_MUX_ROWS"); b = e && *e ? atoi(e) : 8; if (b < 1) b = 1; if (b > Q36_SPEC_ROWS) b = Q36_SPEC_ROWS; }
    return b;
}
#endif

/* can slot's conversation start now with its state on the device (the chain's places)? 1 without places */
static int q36_mux_room(Model *m, int slot) {
#ifdef COLI_VULKAN
    if (g_vk_chain) return q36c_mux_room(m, slot);
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain) return q36cc_mux_room(m, slot);
#endif
    (void)m; (void)slot;
    return 1;
}
/* a read request's prompt and first token (serve_mux's, when it has a place) */
static int q36_prefill_chunk;

static void q36_mux_admit(Model *m, Q36MuxReq *t, int mux_drafts) {
    t->waiting = 0;
    q36_mux_bind(m, t->q.slot);
    t->prefill_at = -1;
    int ok = q36_serve_start(m, &t->q, &t->ids, &t->np, &t->lo, &t->clk,
                             q36_prefill_chunk ? &t->prefill_at : NULL);
    /* the image's rows are the prompt's: no decode row reads them; its rope
     * positions stay with the conversation until the turn ends */
    free(m->vis_rows); free(m->vis_map); m->vis_rows = NULL; m->vis_map = NULL;
    m->vis_rows_n = m->vis_map_len = 0;
    if (ok) { t->active = 1; t->limited = 1; t->forwards = 1; if (g_q36_mux_busy) g_q36_mux_busy[t->q.slot] = 1; }
    else { free(m->mpos); m->mpos = NULL; m->mpos_len = m->rope_delta = 0; }
#ifdef COLI_CUDA
    if (ok && mux_drafts) q36_mtp_vocab_begin(t->ids, t->np);   /* the draft vocabulary, as a lone request's */
#else
    (void)mux_drafts;
#endif
    free(t->q.payload); t->q.payload = NULL;
    if (ok) emap_emit(m);
}
/* the waiting requests that find a place start, the oldest first (a later one does not pass it) */
static int q36_mux_admit_waiting(Model *m, Q36MuxReq *rq, int n, int mux_drafts) {
    int started = 0;
    for (;;) {
        int k = -1;
        for (int i = 0; i < n; i++) if (rq[i].waiting && (k < 0 || rq[i].wseq < rq[k].wseq)) k = i;
        if (k < 0 || !q36_mux_room(m, rq[k].q.slot)) break;
        q36_mux_admit(m, &rq[k], mux_drafts);
        started++;
    }
    return started;
}

static void serve_mux(Model *m){
    int n = g_q36_mux_slots, V = m->c.vocab, input_eof = 0;
    Q36MuxReq *rq = calloc((size_t)n, sizeof *rq);
    unsigned char *busy = calloc((size_t)n, 1);
    unsigned long long wclock = 0, waits = 0;
    g_q36_mux_busy = busy;
    const int R = n * Q36_SPEC_ROWS;   /* a step's rows, drafts too */
    Q36Row *rows = malloc((size_t)R * sizeof *rows);
    int *tok = malloc((size_t)R * sizeof(int)), *who = malloc((size_t)R * sizeof(int)), *snap = malloc((size_t)R * sizeof(int));
    float *hid = NULL;
    if (!rq || !busy || !rows || !tok || !who || !snap) { fprintf(stderr, "[serve] out of memory\n"); exit(1); }
    int mux_drafts = 0;
#ifdef COLI_CUDA
    /* the conversations draft with the MTP head on the CUDA chain's card (its state a conversation each) */
#ifdef COLI_VULKAN
    const int vk_on = g_vk_chain;
#else
    const int vk_on = 0;
#endif
    if (g_q36_mtp.on && g_cuda_chain && !vk_on && q36_mtp_conv_init(m, n)) {
        mux_drafts = 1; hid = falloc((int64_t)R * m->c.hidden);
        fprintf(stderr, "[qwen36] KV_SLOTS=%d: the greedy conversations draft with the MTP head, %d rows a step at most "
                        "(Q36_MUX_ROWS)\n", n, q36_mux_budget());
    }
#endif
    int eos_ids[Q36_MAX_EOS + 4]; int n_eos = serve_eos_ids(eos_ids, Q36_MAX_EOS + 4);
    unsigned long long steps = 0, nrows = 0;
    fprintf(stderr, "[qwen36] serving %d conversations at once (KV_SLOTS)\n", n);
#ifdef COLI_VULKAN
    if (g_vk_chain) q36c_mux_init(m);   /* each conversation's state on the device while there is room */
#endif
#ifdef COLI_CUDA
    if (g_cuda_chain) q36cc_mux_init(m);
#endif
    int decode_credit = 0;
#ifdef QWEN36_METAL_GRAPH
    if (m->graph) {
        const char *value = getenv("COLIBRI_PREFILL_CHUNK");
        char *end = NULL;
        long size = value ? strtol(value, &end, 10) : 0;
        if (end && !*end && size > 0 && size <= INT_MAX) q36_prefill_chunk = (int)size;
        if (q36_prefill_chunk) fprintf(stderr, "[continuous-metal] prefill chunk=%d tokens\n", q36_prefill_chunk);
    }
#endif
    for (;;) {
        q36_mux_admit_waiting(m, rq, n, mux_drafts);
        int active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        if (g_q36_held_eof) input_eof = 1;   /* a prompt's checks read the end of input */
        /* idle: wait for a command; decoding: take one only when one is there. The frames a
         * prompt's checks held come first, in their order (q36_mux_control). */
        if (g_q36_nheld || (!input_eof && (!active || coli_serve_stdin_ready()))) {
            ServeReq q = {0};
            int r = g_q36_nheld ? q36_mux_held_take(&q) : serve_read_req(stdin, stdout, &q);
            if (r < 0) input_eof = 1;
            else if (r == 4 || r == 5) {
                for (int i = 0; i < n; i++) if (rq[i].active && !strcmp(rq[i].q.id, q.id)) {
                    if (r == 4) rq[i].cancel = 1;
                    else rq[i].stop = 1;
                }
                for (int i = 0; i < n; i++) if (rq[i].waiting && !strcmp(rq[i].q.id, q.id)) {
                    if (r == 4) {   /* cancelled before it started: it ends as a cancelled prompt does */
                        printf("ERROR %s CANCELLED\n", rq[i].q.id); fflush(stdout);
                        free(rq[i].q.payload); rq[i].q.payload = NULL; rq[i].waiting = 0;
                    } else rq[i].stop = 1;   /* stopped: it starts and its first pick ends it, as for a running one */
                }
            } else if (r == 2 || r == 3) {
                int bad = q.slot < 0 || q.slot >= n;
                if (bad || rq[q.slot].active || rq[q.slot].waiting) {
                    printf("ERROR %s %s\n", q.id, bad ? "invalid cache slot" : "SLOT_BUSY"); fflush(stdout);
                } else if (r == 3) {
                    q36_mux_bind(m, q.slot); clef_serve_one(m, &q);
                } else {
                    Q36MuxReq *t = &rq[q.slot];
                    memset(t, 0, sizeof *t); t->q = q; q.payload = NULL;
                    t->waiting = 1; t->wseq = ++wclock;
                    q36_mux_admit_waiting(m, rq, n, mux_drafts);
                    if (t->waiting && !waits++)
                        fprintf(stderr, "[qwen36] KV_SLOTS=%d: a conversation waits for a place on the device (the others' "
                                        "keep it and their speed; it starts when one of them ends)\n", n);
                }
                free(q.payload);
            }
        }
        active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        if (!active) { if (input_eof && !g_q36_nheld) break; continue; }
        /* Complete the oldest prompt first. Between its chunks, give conversations
         * already producing output a bounded run of decode steps. */
        int oldest = -1, ready = 0;
        for (int i = 0; i < n; i++) if (rq[i].active) {
            if (rq[i].prefill_at < 0) ready++;
            else if (rq[i].cancel || rq[i].stop) {
                rq[i].limited = 0;
                q36_mux_finish(m, &rq[i]);
            } else if (oldest < 0 || rq[i].wseq < rq[oldest].wseq) oldest = i;
        }
        if (oldest >= 0 && (!ready || !decode_credit)) {
            Q36MuxReq *r = &rq[oldest];
            int at = r->prefill_at, count = r->np - at;
            if (count > q36_prefill_chunk) count = q36_prefill_chunk;
            q36_mux_bind(m, r->q.slot);
            float *logits = step_ex_control(m, r->ids + at, count, at, 1, NULL);
            r->prefill_at += count;
            r->prefill_blocks++;
            if (ready) r->interleaved_blocks++;
            if (r->prefill_at == r->np) {
                fprintf(stderr, "[continuous-metal] slot=%d prefill=%d blocks=%d with_decode=%d\n",
                        r->q.slot, r->np, r->prefill_blocks, r->interleaved_blocks);
                r->prefill_at = -1;
                r->lo = logits;
                r->clk.t0 = now_s();
            } else free(logits);
            decode_credit = 4;
        } else if (decode_credit) decode_credit--;
        int S = 0, ended = 0, N = 0, greedy = 0;
        for (int i = 0; i < n; i++) if (rq[i].active && rq[i].prefill_at < 0) {
            Q36MuxReq *r = &rq[i];
            int tk = -1, alive = 1;
            /* the drafts the last step accepted first, each picked from its own row's logits */
            for (int j = 0; j <= r->acc && alive; j++) {
                alive = q36_mux_pick(m, r, eos_ids, n_eos, &tk);
                if (alive && j < r->acc) { r->lo = falloc(V); memcpy(r->lo, r->ahead + (int64_t)j * V, (size_t)V * sizeof(float)); }
            }
            free(r->ahead); r->ahead = NULL; r->acc = 0;
            if (!alive) { ended = 1; continue; }
            r->tok0 = tk; r->pos0 = r->np + r->gen - 1; r->dn = 0;
            N++; greedy += r->q.temp <= 0.f;
        }
        int kd = 0;   /* each greedy conversation's drafts this step */
#ifdef COLI_CUDA
        if (mux_drafts && greedy) {
            const char *de = getenv("Q36_MTP_DRAFTS");   /* each conversation's most, as one conversation's (3 unset) */
            const int left = q36_mux_budget() - N, kmax = de && *de && atoi(de) > 0 ? atoi(de) : 3;
            kd = left > 0 ? left / greedy : 0;
            if (kd > kmax) kd = kmax;
            if (kd > Q36_SPEC_ROWS - 1) kd = Q36_SPEC_ROWS - 1;
        }
#endif
        /* the head reads the rows only in the steps that draft: a step with no room for drafts (as
         * many conversations as the budget's rows) leaves it, and a conversation's head waits for its
         * next prompt (q36_mtp_ready); the head's rows cost 3 % at 8 conversations */
        const int head_on = mux_drafts && kd > 0;
        int snapc = 0, any_snap = 0;
        for (int i = 0; i < n; i++) if (rq[i].active && rq[i].prefill_at < 0) {
            Q36MuxReq *r = &rq[i];
            int k = 0;
#ifdef COLI_CUDA
            if (kd > 0 && r->q.temp <= 0.f && r->pos0 + kd < m->kv_cap && q36_mtp_conv_bind(m, i) && q36_mtp_ready(r->pos0)) {
                float *hd = falloc(m->c.hidden);
                r->d[0] = q36_mtp_draft(m, r->tok0, r->pos0, hd);
                for (k = 1; k < kd; k++) r->d[k] = q36_mtp_draft_more(m, hd, r->d[k - 1], r->pos0 + k);
                free(hd);
            }
#endif
            r->dn = k; r->snap0 = snapc;
            rows[S] = (Q36Row){&g_q36_mux_seq[i], r->pos0}; tok[S] = r->tok0; who[S] = i; snap[S] = k ? snapc++ : -1; S++;
            for (int j = 0; j < k; j++) {
                rows[S] = (Q36Row){&g_q36_mux_seq[i], r->pos0 + 1 + j}; tok[S] = r->d[j]; who[S] = i;
                snap[S] = j + 1 < k ? snapc++ : -1; S++;
            }
            any_snap |= k > 0;
        }
        if (S) {
            /* every conversation parked: the rows read theirs from g_q36_mux_seq */
            q36_mux_bind(m, -1);
            float *lo = q36_step_rows(m, rows, tok, S, any_snap ? snap : NULL, head_on ? hid : NULL);
#ifdef COLI_CUDA
            if (!lo) {   /* the chain did not take the verify's rows: the step again without drafts, and no more */
                fprintf(stderr, "[qwen36] KV_SLOTS: the " COLI_GPU_W " chain did not take a step's drafts; the conversations stop drafting\n");
                mux_drafts = 0;
                int S1 = 0;
                for (int s = 0; s < S; s++)
                    if (s == 0 || who[s] != who[s - 1]) { rows[S1] = rows[s]; tok[S1] = tok[s]; who[S1] = who[s]; S1++; }
                S = S1;
                for (int i = 0; i < n; i++) rq[i].dn = 0;
                lo = q36_step_rows(m, rows, tok, S, NULL, NULL);
            }
#endif
            steps++; nrows += (unsigned long long)S;
            for (int s = 0; s < S; s++) {
                if (s > 0 && who[s] == who[s - 1]) continue;   /* a draft's row: its conversation's below */
                Q36MuxReq *t = &rq[who[s]];
                t->lo = falloc(V); memcpy(t->lo, lo + (int64_t)s * V, (size_t)V * sizeof(float));
                if (t->dn) {
                    t->ahead = falloc((int64_t)t->dn * V);
                    memcpy(t->ahead, lo + (int64_t)(s + 1) * V, (size_t)t->dn * V * sizeof(float));
                }
#ifdef COLI_CUDA
                if (head_on || t->dn) q36_mux_settle(m, t, who[s], head_on && mux_drafts ? hid + (int64_t)s * m->c.hidden : NULL, eos_ids, n_eos);
#endif
                t->forwards++;
            }
            free(lo);
        }
        if (ended) {
#ifdef QWEN36_METAL_GRAPH
            if (m->graph) {
                unsigned long long *h=m->graph->histogram;
                fprintf(stderr,"[continuous-metal] steps by width 1..6: %llu %llu %llu %llu %llu %llu\n",h[1],h[2],h[3],h[4],h[5],h[6]);
            }
#endif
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
    {
        unsigned long long dr = 0, ac = 0;
        for (int i = 0; i < n; i++) { dr += rq[i].drafts; ac += rq[i].accepted; }
        if (dr) fprintf(stderr, "[qwen36] KV_SLOTS=%d: %llu drafts, %llu accepted (%.1f%%)\n", n, dr, ac, 100.0 * (double)ac / (double)dr);
    }
    if (waits) fprintf(stderr, "[qwen36] KV_SLOTS=%d: %llu request%s waited for a place on the device\n", n, waits, waits == 1 ? "" : "s");
    g_q36_mux_busy = NULL;
    free(rq); free(busy); free(rows); free(tok); free(who); free(snap); free(hid);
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
    int slot_metal = 0;
#ifdef QWEN36_METAL_GRAPH
    slot_metal = m->metal_graph;
#endif
    printf("CAPS vision=%d metal=%d%s\n",m->vis_ready?1:0,slot_metal,g_clef?" decide=1 decide_record=raw":"");
    printf("STAT 0 0.00 0.0 %.2f\n",rss_gb());
    fflush(stdout);
    emap_emit(m);          /* dopo READY e STAT: il boot reader legge STAT dopo il sentinel */
    fflush(stdout);
    if(g_q36_mux_slots>1){ serve_mux(m); q36_ps_report(); return; }
    for(;;){
        ServeReq q={0}; int r;
#ifdef COLI_VULKAN
vkc_restart_if_lost("qwen36");   /* a device lost for real: a fresh engine (the gateway) */
#endif
        do r=serve_read_req(stdin,stdout,&q); while(r==0||r==4||r==5);
        if(r<0){ q36_mtp_vocab_save(); q36_ps_report(); return; }
        /* Resend the grid after EVERY turn, not only after READY: at boot the
         * expert cache is empty by definition, and that cold snapshot stayed
         * the only one the dashboard ever saw -- all grey, RAM 0, everything
         * on disk, forever. HITS was already per turn, which is why the white
         * "routed now" flash worked while the residency colour never moved.
         * inkling.c, kimi_k3.c, qwen38.c, deepseek_v41.c and colibri.c
         * already do this. */
        if(r==2){ serve_one(m,&q); q36_vision_detach(m); free(q.payload); emap_emit(m); }
        if(r==3){ clef_serve_one(m,&q); free(q.payload); }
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
            slot_ensure_allocated(m, &tmp);
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < wn; i++) {
                const uint8_t *wg, *wu, *wd;
                load_expert_merged(m, wpl[i], wpe[i], &tmp);
                tier_src(m, wpl[i], &tmp, expert_is_int4, &wg, &wu, &wd);
                qt_note_planned(wpl[i], wpe[i], wg, wu, wd, tmp.gs, tmp.us, tmp.ds);
            }
            free(tmp.pw); free(tmp.g); free(tmp.gs); slot_free_i4(&tmp);
            free(tmp.gqe); free(tmp.t8);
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
    /* The chain's host pool takes the residents' RAM copies too when the card holds fewer than every
     * expert: the chain's promotions, the tier's swaps and the KV mirrors' give-back then move
     * experts off the card, and each one that leaves is in the pool already, for a prompt chunk of
     * any size, with no follow to pay for (qt_chain_host_follow: before a large chunk only, a
     * cost per expert moved). After the loop, so a page-lock refused costs a resident its copy
     * and not a non-resident, the pool's first use. If a page-lock was refused the pool is not
     * whole: the follow stays on and the line says so. Vulkan's tier keeps every expert in its
     * host pool the same way (vk_tier.c). */
    int pool_all = 0, all_in = 0, nres = 0;
#ifdef COLI_CUDA
    int off = 0;   /* the experts the card does not hold */
    for (int gi = 0; gi < cap_total; gi++) off += !planned[gi] && !q36_dense_l(&m->c, gi / m->c.n_experts);
    pool_all = off > 0 && g_cuda_chain;
    if (pool_all) { const int was = qt_chain_host_count(); all_in = qt_chain_host_all(); nres = qt_chain_host_count() - was; }
#endif
    if (qt_chain_host_count()) {
        char how[128] = "";
        if (pool_all && all_in) snprintf(how, sizeof how, "%d of them the residents', so an expert that leaves the card is in it; ", nres);
        else if (pool_all) snprintf(how, sizeof how, "the page-locks did not reach every expert, so it follows the residents as before; ");
        fprintf(stderr, "[qtier] host pool: %d experts of the RAM cache page-locked for the device to copy a prompt chunk's "
                        "experts from (%s" COLI_GPU_SW "_HOST_POOL=0 off)\n", qt_chain_host_count(), how);
    }
#ifdef COLI_CUDA
    else if (g_cuda_chain && wn < cap_total && qt_chain_host_off())
        fprintf(stderr, "[qtier] no host pool (%s): a prompt chunk's experts outside VRAM take the CPU's step\n", qt_chain_host_off());
#endif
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
    if (qt_ready()) { fprintf(stderr, "[VK] tier qwen36: the " COLI_GPU_W " expert tier is on and wins; the Vulkan tier stays off\n"); return; }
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
    const size_t chain_own = g_vk_chain ? q36c_late_bytes(m, coli_kv_plan() || qwen36_max_ctx() < Q36C_KV_START ? qwen36_max_ctx() : Q36C_KV_START) : 0;
    size_t slot = g_vk_slot_bytes = g_gguf ? (size_t)m->gqe_max
                : (size_t)(xf_mode(m) ? (2 * ng + ng) / 2 : 3 * ng) +
                  (size_t)(2 * scale_count_gu(c) + scale_count_d(c)) * sizeof(float);
    VktConfig vc = {.engine = "qwen36", .layers = c->n_layers, .experts = c->n_experts,
                    .hidden = q36_eh(c), .inter = c->inter, .topk = c->topk,
                    .gate_up = gu, .down = dn, .act = VKT_ACT_SWIGLU,
                    .max_rows = QWEN_VK_ROWS * c->topk,
                    .ram_reserve = slot * (size_t)cap * (size_t)c->n_layers,
                    .ram_floor = slot * (size_t)c->topk * (size_t)c->n_layers, .ram_given = vk_ram_given,
                    .ram_later = q36_kv_later(m) + q36_ps_plan(m),
                    .dense_bytes = vk_dense_bytes(m), .stage = g_vk_chain,
                    .chain_bytes = g_vk_chain ? chain_own + q36c_places_bytes(m, chain_own + vk_dense_bytes(m) + slot * (size_t)c->n_experts * (size_t)c->n_layers) : 0,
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
            slot_ensure_allocated(m, &tmp);
            load_expert_merged(m, pl[i], pe[i], &tmp);
            VktExpertSrc src = vk_slot_src(m, pl[i], &tmp);
            vkt_put(pl[i], pe[i], &src);
            free(tmp.pw); free(tmp.g); free(tmp.gs); slot_free_i4(&tmp);
            free(tmp.gqe); free(tmp.t8); free(tmp.t8s);
        }
        vkt_put_done();
        vkt_warm_report("qwen36", n, now_s() - t0);
    }
    free(pl); free(pe);
}
#endif

/* COLI_NUMA=1 on a CPU run: the pages this process touches from here on are spread over the
 * machine's memory nodes in turn (the task's memory policy: kept across the hot team's re-exec,
 * inherited by every thread, no mapping of its own to split, #419). The weights are read by
 * loader threads, so first touch puts them wherever those ran, and a token then streams all of
 * them through the memory channels of one node. Measured on a Xeon Platinum 8580 (60 cores, two
 * nodes of four DDR5-4800 channels) with Qwen3.6 35B int4, 60 threads, every expert in its slot:
 * 34.2 and 36.1 tok/s as first touch left them, 43.4 spread; 30 threads on one node's cores 26.4
 * against 32.6 with every page on one node. colibri.c binds its slabs one by one for the same
 * reason (#82); here the whole process is CPU-side, and a device tier's staging buffers, which
 * that issue found ten times slower when spread, are the reason this stays off with one on.
 * A policy already set (numactl) is left alone. */
static void q36_numa_spread(int device_on) {
#ifdef __linux__
    const char *e = getenv("COLI_NUMA");
    if (!e || !atoi(e)) return;
    int mode = 0;
    if (syscall(SYS_get_mempolicy, &mode, NULL, 0UL, NULL, 0UL) != 0 || mode != 0) return;   /* the user's, or the first pass's */
    if (getenv("COLI_OMP_TUNED")) return;   /* the hot team's second pass: decided, and said, in the first */
    if (device_on) { fprintf(stderr, "[NUMA] qwen36: COLI_NUMA=1 is for a CPU run, off with a device tier on\n"); return; }
    int nodes = 0;
    for (int i = 0; i < 64; i++) {
        char pth[64]; struct stat st;
        snprintf(pth, sizeof pth, "/sys/devices/system/node/node%d", i);
        if (stat(pth, &st)) break;
        nodes = i + 1;
    }
    if (nodes < 2) { fprintf(stderr, "[NUMA] qwen36: single node, COLI_NUMA ignored\n"); return; }
    unsigned long mask = nodes >= 64 ? ~0UL : (1UL << nodes) - 1;
    if (syscall(SYS_set_mempolicy, 3 /* MPOL_INTERLEAVE */, &mask, (unsigned long)(nodes + 1)) != 0) {
        fprintf(stderr, "[NUMA] qwen36: the memory policy was refused (%s), COLI_NUMA has no effect\n", strerror(errno));
        return;
    }
    fprintf(stderr, "[NUMA] qwen36: memory spread over %d nodes (COLI_NUMA=0 leaves it where it is first touched)\n", nodes);
#else
    (void)device_on;
#endif
}

int main(int argc, char **argv) {
    coli_env_sycl_aliases();   /* a SYCL build: COLI_SYCL<x> is read as COLI_CUDA<x>; first, before the OpenMP re-exec */
    coli_env_check(CE_QWEN, "qwen36");
    coli_env_dump(CE_QWEN, "qwen36");
    /* Physical-core team sizing, as colibri/inkling/kimi_k3/olmoe/deepseek-v41
     * do. Without it this engine takes one thread per logical CPU, which on an
     * SMT host doubles the team for no arithmetic and pays a barrier per tiny
     * per-expert region (#718 measured +2.3x from the sizing alone on a
     * 16C/32T part). OMP_NUM_THREADS wins, COLI_NO_OMP_TUNE=1 disables. Before it,
     * the hot team (omp_tune.h), which re-runs the engine once with libgomp's settings. */
    q36_numa_spread(coli_omp_env_on("COLI_CUDA") || coli_omp_env_on("COLI_METAL") || coli_omp_env_on("COLI_VULKAN"));
    coli_omp_hot_team(argv, "qwen36", coli_omp_env_on("COLI_CUDA") || coli_omp_env_on("COLI_METAL"));
    coli_omp_tune_threads("qwen36");
    /* The sampler (qwen36_sample.h) draws from libc's rand(), which glibc seeds with 1: every
     * run drew the same sequence, and nothing could repeat a run on purpose or vary it. SEED
     * seeds it as the other engines do (mimo, inkling, deepseek_v41; coli_env.h): set, a run
     * repeats to the token at a temperature above 0; unset, the clock and the pid seed it. */
    { const char *seed = getenv("SEED");
      srand(seed && *seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)(time(NULL) ^ (unsigned)getpid())); }
    const char *snap = getenv("SNAP");
    if (!snap || !*snap) snap = getenv("COLI_MODEL");   /* the launcher's name for it, as colibri.c takes it */
    if (!snap || !*snap) { coli_print_launcher_help("Qwen3.6", "SNAP=<model directory> ./qwen36 ..."); return 1; }
    static char gguf_path[4096], mmproj_path[4096], mtp_path[4096]; int gguf_dir = 0;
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
            const char *mt = jstr(r, "mtp");   /* the MTP head's own GGUF (unsloth's mtp-*.gguf) */
            if (mt && *mt) gguf_path_join(mtp_path, sizeof mtp_path, snap, mt);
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
        if (mtp_path[0]) {   /* a head of the same architecture with one nextn layer */
            if (gguf_open(&g_gg_mtp, mtp_path)) { fprintf(stderr, "GGUF (MTP head): %s\n", g_gg_mtp.err); return 1; }
            const char *ma = gguf_get_str(&g_gg_mtp, "general.architecture"), *mm = gguf_get_str(&g_gg, "general.architecture");
            char nk[96]; snprintf(nk, sizeof nk, "%s.nextn_predict_layers", ma ? ma : "");
            if (!ma || !mm || strcmp(ma, mm) || gguf_get_int(&g_gg_mtp, nk, 0) != 1) {
                fprintf(stderr, "GGUF %s: not this model's MTP head (architecture %s, one nextn layer: %s)\n", mtp_path,
                        ma ? ma : "(none)", gguf_get_int(&g_gg_mtp, nk, 0) == 1 ? "yes" : "no");
                return 1;
            }
            g_gg_mtp_open = 1;
            fprintf(stderr, "[gguf] MTP head %s: %d tensors\n", mtp_path, g_gg_mtp.n_tensors);
        }
        if (getenv("GGUF_CHECK")) {
            /* everything the engine would load, checked against the header alone */
            g_gguf = 1; g_gguf_dry = 1; g_ssm_a_direct = 1; g_dn_tiled = 1;
            q36_hd_open(&g_gg);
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
        {   const int hd = q36_hd_open(&g_gg);
            if (hd) {   /* CUDA and Vulkan rotate (their chains' hadamard op, or the host's rows before a per-matrix product);
                         * the Metal graph does not yet */
                const char *me = getenv("COLI_METAL");
                if (me && *me == '1') fprintf(stderr, "[gguf] prism.hadamard: the Metal graph does not rotate the activations yet; the CPU\n");
                setenv("COLI_METAL", "0", 1);
            }
        }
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
                fprintf(stderr, "[gguf] the " COLI_GPU_BACKEND " has no ggml block types: this GGUF runs on Vulkan, the same card "
                                "(COLI_VULKAN=0 keeps " COLI_GPU_NAME ", the routed experts then on the CPU)\n");
#else
                fprintf(stderr, "[gguf] the " COLI_GPU_BACKEND " has no ggml block types: this GGUF's routed experts run on the CPU "
                                "(a VK=1 build runs them on the card through Vulkan)\n");
#endif
            }
        }
    } else {   /* a container: Q36_MMPROJ names a tower to read from an mmproj (its shape too) */
        const char *e = getenv("Q36_MMPROJ");
        if (e && *e && strcmp(e, "0")) {
            if (gguf_open(&g_mmproj, e)) fprintf(stderr, "[qwen36] mmproj %s: %s; the container's own tower\n", e, g_mmproj.err);
            else g_mmproj_open = 1;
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
    g_q36_cap_arg = cap;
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

    g_q36_limit = q36_cli_limit(getenv("Q36_YARN"));
    if (!g_q36_limit) {
        fprintf(stderr, "Q36_YARN must be 0 (native) or 4 (static YaRN)\n");
        return 2;
    }
    /* #1376: every capacity knob announced itself here except the one that
     * refuses requests. The context ceiling surfaced only in the
     * CONTEXT_EXCEEDED line, i.e. after a request had already failed. */
    char cap_disp[16];
    if (cap > 0) snprintf(cap_disp, sizeof cap_disp, "%d", cap);
    else snprintf(cap_disp, sizeof cap_disp, "auto");
    fprintf(stderr, "== qwen36 Phase-2 engine | cache=%s/layer bits=%d ctx=%d pilot=%d wide=%d hot=%d smooth=%.2f conf=%.2f ==\n",
           cap_disp, bits, qwen36_max_ctx(), g_pilot, g_wide, hot_n, smooth, conf);


    int is_ref = 0;
    jval *ref_root = NULL;       /* the parsed reference (TF reads its tf_pred) */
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
        if (g_q36_mux_slots > 1 && !getenv("Q36_MTP"))
            fprintf(stderr, "[qwen36] KV_SLOTS=%d: nothing drafts without the MTP head (Q36_MTP=1 on the " COLI_GPU_W " chain)\n", g_q36_mux_slots);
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
        ref_root = ref;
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

    if (g_q36_limit == Q36_YARN_MAX_CTX) {
#if defined(COLI_VULKAN) || defined(COLI_METAL) || (defined(COLI_CUDA) && !defined(COLI_SYCL))
        fprintf(stderr, "Q36_YARN=4 requires the CPU or SYCL engine\n");
        return 2;
#endif
        if (serve_mode || ref_image || g_gguf || !g_q36_kv16 || getenv("COLI_DFLASH") ||
            (getenv("Q36_MTP") && getenv("Q36_MTP")[0] == '1')) {
            fprintf(stderr, "Q36_YARN=4 requires direct text inference with Q36_KV=f16 and no drafter\n");
            return 2;
        }
        if (np <= 0 || n_new < 0 || (int64_t)np + n_new > qwen36_max_ctx()) {
            fprintf(stderr, "[ctx] invalid YaRN request (%d + %d tokens, Q36_MAXT limit %d)\n",
                    np, n_new, qwen36_max_ctx());
            return 2;
        }
        g_q36_limit = q36_request_limit(g_q36_limit, np, n_new);
        if (g_q36_limit == QWEN36_ATTN_MAX_CTX)
            fprintf(stderr, "[ctx] native positions for %d + %d tokens, limit=%d\n",
                    np, n_new, qwen36_max_ctx());
    }

    /* static, not a stack local: the PILOT prefetch worker is detached and
     * loops forever, and it keeps this address in the global pilot_m. A stack
     * Model dies when main returns while that thread is still dereferencing
     * it -- ASan: stack-use-after-return, READ of size 8, in a worker thread,
     * with the run's tokens already correct (#1262). Static storage outlives
     * every thread, so the pointer the worker holds stays valid. */
    static Model m;
#ifdef COLI_CUDA
    /* a GGUF under the CUDA tier: the loader reads each matrix's header, the tier's upload its rows
     * (Q36_GGUF_STAGE_KB=0: every matrix read at load, as before; the placed ones still give theirs back) */
    const char *stage_kb = getenv("Q36_GGUF_STAGE_KB");
    if (g_gguf && getenv("COLI_CUDA") && getenv("COLI_CUDA")[0] == '1' && !(stage_kb && !strcmp(stage_kb, "0"))) {
        g_q36_gq_defer = 1; g_q36_gq_model = &m;
    }
#endif
    model_init(&m, snap, cap, bits);
    if (g_q36_limit == Q36_YARN_MAX_CTX) {
        const Cfg *c = &m.c;
        if (c->n_layers != 40 || c->hidden != 2048 || c->q_heads != 16 || c->kv_heads != 2 ||
            c->n_experts != 256 || c->head_dim != 256 || c->rotary_dim != 64 || c->theta != 1.e7f ||
            c->win_layer || c->attn_sinks) {
            fprintf(stderr, "Q36_YARN=4 requires the Qwen3.6-35B-A3B text architecture\n");
            return 2;
        }
        q36_yarn_init();
        fprintf(stderr, "[ctx] static YaRN factor=4 original=262144 limit=%d\n", qwen36_max_ctx());
    }
    if (g_tok_exact) q36_clef_load(&m, snap);
    g_expert_gs = m.c.expert_gs;
    if (g_expert_gs) fprintf(stderr, "[qwen36] group-scaled experts: gs=%d\n", g_expert_gs);
    fprintf(stderr, "resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());
    if (g_hd_embed && !q36_hd_sign_of(m.c.hidden)) {
        fprintf(stderr, "GGUF: prism.hadamard rotates the embedding's rows with no sign vector of the hidden width %d -- refusing\n", m.c.hidden);
        return 1;
    }
    if (g_hd_block && (uint64_t)g_hd_hits != g_hd_names_n) {   /* a rotated matrix read by another loader would be noise */
        fprintf(stderr, "GGUF: prism.hadamard names %llu rotated matrices, the engine read %d of them through the rotation -- refusing\n",
                (unsigned long long)g_hd_names_n, g_hd_hits);
        return 1;
    }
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
            g_gguf ? "GGUF native ggml types (the " COLI_GPU_NAME " and Vulkan tiers hold the file's blocks)"
            : m.c.n_experts == 0 ? "none (dense model: every layer's MLP is resident)"
            : expert_mixed ? "int4 gate/up + int8 down (mixed; experts on the CPU, the VRAM tier takes the trunk only)"
                         : expert_is_int4 ? "int4 packed (tier fmt=4)" : "int8 (tier fmt=1)");
    g_expert_is_int4 = expert_is_int4;
#ifdef COLI_SYCL
    const char *kv_devices = getenv("COLI_SYCL_KV_DEVICES");
    const char *kv_host = getenv("COLI_SYCL_KV_HOST_LAYERS");
    if (kv_devices || kv_host) {
        const Cfg *cfg = &m.c;
        int attention = 0;
        for (int i = 0; i < cfg->n_layers; ++i) attention += !!cfg->is_attn[i];
        if (serve_mode || ref_image || g_gguf || !expert_is_int4 || expert_mixed ||
            !g_q36_kv16 || !coli_kv_plan() || !q36cc_env_on() || g_q36_mux_slots != 1 ||
            cfg->n_layers != 40 || cfg->n_experts != 256 || cfg->hidden != 2048 ||
            cfg->kv_heads != 2 || cfg->k_head_dim != 256 || cfg->q_heads != 16 ||
            cfg->win_layer || cfg->attn_sinks || attention != 10 ||
            getenv("COLI_DFLASH") || getenv("Q36_MTP") || g_pilot ||
            !q36_layout_parse(&g_q36_layout, kv_devices, kv_host, np, n_new, qwen36_max_ctx())) {
            fprintf(stderr, "[kv] request layout requires direct 35B INT4 text, FP16 KV, 1/2/4 devices and valid host layers\n");
            return 2;
        }
        const char *peer = getenv("COLI_SYCL_PEER_CONTEXT");
        if (g_q36_layout.devices > 1 && (!peer || strcmp(peer, "1"))) {
            fprintf(stderr, "[kv] distributed layout requires COLI_SYCL_PEER_CONTEXT=1\n");
            return 2;
        }
        const int rows = q36_cache_target();
        const size_t host = q36_layout_bytes(&g_q36_layout, rows, -1);
        const size_t canonical = (size_t)rows * 20480;
        if (2.0 * (canonical + host) > compat_mem_available_gb() * 1e9) {
            fprintf(stderr, "[kv] cannot reserve the host cache and mapped mirrors safely\n");
            return 2;
        }
        fprintf(stderr, "[kv] request=%d limit=%d rows=%d canonical_bytes=%zu mapped_bytes=%zu devices=%d\n",
                np + n_new, qwen36_max_ctx(), rows, canonical, host, g_q36_layout.devices);
    }
#endif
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
#ifndef COLI_SYCL
        /* the chain runs its layers on one card and takes the trunk's matrices there (q36cc_take): with more than one
         * card every trunk offer on the card with the most room, the experts on all of them (q36cc_peer_setup) */
        {
            const char *pe = getenv("COLI_CUDA_CHAIN_PEER"), *on = getenv("COLI_CUDA_CHAIN"), *cu = getenv("COLI_CUDA");
            if (cu && cu[0] == '1' && !(on && *on == '0') && !(pe && *pe == '0')) qt_trunk_together(1);
        }
#endif
        if (m.lm_head.q)
            qt_trunk_offer("lmhead", 0, (size_t)m.lm_head.I * m.lm_head.O + (size_t)m.lm_head.O * sizeof(float));
        else if (qdw_gq_bytes(&m.lm_head)) qt_trunk_offer("lmhead", 0, qdw_gq_bytes(&m.lm_head));   /* a GGUF's blocks */
        for (int i = 0; i < m.c.n_layers; i++) {
            if (m.c.is_attn[i]) continue;
            if (m.L[i].dn_qkv.q && m.L[i].dn_z.q)
                qt_trunk_offer("dnproj", i, (size_t)(O_qkv + O_z) * m.c.hidden + (size_t)(O_qkv + O_z) * sizeof(float));
            else if (qdw_gq_fmt(&m.L[i].dn_qkv) && qdw_gq_fmt(&m.L[i].dn_z))   /* a GGUF's: one fused matrix, or two of two types */
                qt_trunk_offer("dnproj", i, qdw_gq_bytes(&m.L[i].dn_qkv) + qdw_gq_bytes(&m.L[i].dn_z));
        }
        trunk_offer_dense(&m);   /* dnout, attnproj, shexp: the rest of the per-token dense work */
    }
    if (expert_mixed && getenv("COLI_CUDA") && getenv("COLI_CUDA")[0] == '1')
        fprintf(stderr, "[qwen36] " COLI_GPU_SW "=1: the VRAM expert tier does not take the mixed layout (one format per expert): "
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
        qt_reserve(q36cc_own_bytes(&m));
        {   /* and the KV mirrors of a model whose chain needs them whole, at the least the chain starts with (a short chat's) */
            const int ctx = q36_cache_target();
            int least = ctx < 8192 ? ctx : 8192;
#ifdef COLI_SYCL
            /* The direct request already contains all the generation slack.
             * No part of its mirror budget is available to a fixed arena. */
            if (g_q36_layout.devices) least = ctx;
#endif
            qt_reserve_mirror(q36cc_mirror_bytes(&m, ctx), q36cc_mirror_bytes(&m, least));
        }
        q36cc_places_plan_at_tier(&m);   /* and the planned places', from the free memory the tier reads */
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
        else fprintf(stderr, "[qwen36] " COLI_GPU_SW "=1: %s; the routed experts stay on the CPU\n",
                     ok ? "the " COLI_GPU_W " expert tier did not start" : "the GGUF's expert types are not all ones the " COLI_GPU_W " chain's experts take");
        free(tg); free(td); free(bg); free(bdn);
    }
#endif
    /* The tier takes the experts whatever the RAM holds (below full residency it
     * copies them as they pass), as planar int4 when the shared kernel keeps
     * them so, and no experts of the mixed layout (one format per expert): the
     * dense trunk goes to the devices all the same (-1). Not a GGUF. */
    if (m.c.n_experts > 0 && !g_gguf) qt_source_planar(xf_mode(&m));
#if defined(COLI_SYCL) && defined(COLI_CUDA)
    /* two cards for the chain's experts split between them: one context for both (qt_init opens the cards) */
    if (m.c.n_experts > 0 && !g_gguf) qt_peer_context_want(q36cc_split_wanted());
#endif
    /* a dense model (no routed experts: LFM3, the dense Qwen3.5 and Qwen3) starts the tier for
     * its trunk alone (-1), which the CUDA chain runs whole */
    if (gguf_tier || (!qq_active() && !g_gguf && m.c.n_experts > 0 &&
        qt_init(m.c.n_layers, m.c.n_experts, q36_eh(&m.c), m.c.inter, cap, m.c.topk,
                m.c.expert_gs, expert_mixed ? -1 : expert_is_int4)) ||
        (!qq_active() && m.c.n_experts == 0 && qt_init(m.c.n_layers, 0, m.c.hidden, 0, 1, 1, 0, -1))) {
        fprintf(stderr, qt_experts_on() ? "[gpu] MoE experts -> " COLI_GPU_W " VRAM tier\n"
                                        : "[gpu] dense trunk -> " COLI_GPU_NAME " (the routed experts stay on the CPU)\n");
        atexit(qt_shutdown);
#ifdef COLI_SYCL
        if (g_q36_layout.devices && (!q36cc_kvh() ||
             (g_q36_layout.devices > 1 && cc_sycl_kv_devices() != g_q36_layout.devices))) {
            fprintf(stderr, "[kv] missing FP16 or shared peer context for requested layout\n");
            return 2;
        }
#endif
        for (int i = 0; i < m.c.n_layers; i++) if (q36_dense_l(&m.c, i)) qt_layer_off(i);   /* Flint's dense layers */
        /* The placer predicted; measure before uploading a byte of trunk. */
        int probe = trunk_probe_gpu_wins(&m);
        if (probe < 0) return 1;
        if (!probe) {
            qt_trunk_withdraw("measured slower than the CPU");
            qt_experts_withdraw("the device's GEMV measured slower than the CPU's");
        }
        /* R4 role split: park the dense-i8 lm_head on COLI_LMHEAD_GPU. The
         * QW struct on m.lm_head holds the int8 rows + per-row scales the
         * CPU path uses; the GPU applies the identical semantics. */
        if (g_gguf) g_q36_gq_model = &m;   /* a GGUF matrix placed from here on gives its host rows back (q36_gq_drop) */
        if (m.lm_head.q)
            qt_lmhead_init(m.lm_head.q, m.lm_head.sc, m.lm_head.I, m.lm_head.O);
        else if (qdw_gq_fmt(&m.lm_head)) {   /* a GGUF's blocks */
            const int fmt = qdw_gq_fmt(&m.lm_head);
            Q36Rows s; const QtRows *r = q36_gq_stream(&s, &m.lm_head, NULL, fmt);
            uint8_t *rows = NULL; const void *src = r ? NULL : qdw_gq_rows(&m.lm_head, fmt, &rows);
            const int up = (src || r) && qt_lmhead_init_fmt(src, r, NULL, fmt, m.lm_head.I, m.lm_head.O);
            free(rows);
            if (up) q36_gq_drop(&m.lm_head);
        }
        /* R4 step 2: DeltaNet input projections, per layer, wherever
         * COLI_PLACE puts them. qkv and z are both [O_x, hidden] int8 with
         * per-row scales, so fusing them is a concatenation along O -- two
         * memcpys, no requantization, and the GPU sees one GEMV per layer
         * instead of two. The host copy is freed right after the upload. */
        {
            int placed = 0, split = 0, O_qkv = m.c.dn_conv_dim, O_z = m.c.dn_vheads * m.c.dn_vdim;
            int Of = O_qkv + O_z, Hd = m.c.hidden;
            double vram = 0;
            for (int i = 0; i < m.c.n_layers; i++) {
                if (m.c.is_attn[i]) continue;
                int dev = qt_place_of("dnproj", i);
                if (dev == QT_PLACE_CPU) continue;
                const int8_t *q1 = m.L[i].dn_qkv.q, *q2 = m.L[i].dn_z.q;
                const float *s1 = m.L[i].dn_qkv.sc, *s2 = m.L[i].dn_z.sc;
                const int gf = qdw_gq_fmt(&m.L[i].dn_qkv), gz = qdw_gq_fmt(&m.L[i].dn_z);
                if (!q1 && gf && gf == gz) {   /* a GGUF's blocks: qkv's rows, then z's */
                    const size_t rb = (size_t)gq_row_bytes(gf - 100, Hd);
                    Q36Rows s; const QtRows *r = q36_gq_stream(&s, &m.L[i].dn_qkv, &m.L[i].dn_z, gf);
                    uint8_t *ra = NULL, *rz = NULL, *cat = r ? NULL : malloc(rb * Of);
                    const void *a = r ? NULL : qdw_gq_rows(&m.L[i].dn_qkv, gf, &ra), *z = r ? NULL : qdw_gq_rows(&m.L[i].dn_z, gf, &rz);
                    int up = 0;
                    if (r || (cat && a && z)) {
                        if (!r) { memcpy(cat, a, rb * O_qkv); memcpy(cat + rb * O_qkv, z, rb * O_z); }
                        if ((up = qt_dnproj_init_fmt(i, cat, r, NULL, gf, Hd, Of, dev))) { placed++; vram += (double)rb * Of; }
                    }
                    free(ra); free(rz); free(cat);
                    if (up) { q36_gq_drop(&m.L[i].dn_qkv); q36_gq_drop(&m.L[i].dn_z); }
                    continue;
                }
                if (!q1 && gf && gz) {   /* two types (unsloth's mixes): two tensors, each the file's blocks */
                    const size_t rq = (size_t)gq_row_bytes(gf - 100, Hd), rzb = (size_t)gq_row_bytes(gz - 100, Hd);
                    Q36Rows s, sz;
                    const QtRows *r = q36_gq_stream(&s, &m.L[i].dn_qkv, NULL, gf), *rzs = q36_gq_stream(&sz, &m.L[i].dn_z, NULL, gz);
                    uint8_t *ra = NULL, *rz = NULL;
                    const void *a = r ? NULL : qdw_gq_rows(&m.L[i].dn_qkv, gf, &ra), *z = rzs ? NULL : qdw_gq_rows(&m.L[i].dn_z, gz, &rz);
                    const int up = (a || r) && (z || rzs) && qt_dnproj_init_fmt(i, a, r, NULL, gf, Hd, O_qkv, dev) &&
                                   qt_dnproj_z_init_fmt(i, z, rzs, gz, Hd, O_z, dev);
                    if (up) { placed++; split++; vram += (double)rq * O_qkv + (double)rzb * O_z; }
                    free(ra); free(rz);
                    if (up) { q36_gq_drop(&m.L[i].dn_qkv); q36_gq_drop(&m.L[i].dn_z); }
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
                fprintf(stderr, "[dnp] %d DeltaNet projections on the GPU (%.2f GB VRAM)\n",
                        placed, vram / 1073741824.0);
            if (split)
                fprintf(stderr, "[dnp] %d of them as two tensors, qkv and z in the file's two types\n", split);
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
        if (g_q36_gq_ndrop)
            fprintf(stderr, "[gguf] %d matrices on the " COLI_GPU_W " tier gave their host rows back: %.2f GB of RAM "
                            "(the CPU reads one back from the file only if it needs it)\n",
                    g_q36_gq_ndrop, g_q36_gq_dropped / 1073741824.0);
        q36_gq_settle();   /* what the tier did not take, before the chain and the rest read it */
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
        const Q36Checkpoint profile_checkpoint = q36_qualified_checkpoint(snap);
        if (q36cc_env_on() && q36cc_setup(&m, g_q36_mux_slots, &profile_checkpoint)) { g_cuda_chain = 1; chain_up = 1; atexit(cc_shutdown); }
#endif
        /* prism.hadamard: the per-layer DeltaNet step reads the host's rows into in_proj and out_proj without the rotation */
        if (!chain_up && dn_gpu_env_on() && !g_hd_block) {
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
#ifdef COLI_CUDA
        if (chain_up) q36cc_warmstart(&m);
#endif
    }
#ifdef COLI_SYCL
    if (g_q36_layout.devices && !g_cuda_chain) {
        fprintf(stderr, "[kv] requested layout requires an active chain\n");
        return 2;
    }
#endif
    q36_gq_settle();   /* no tier: every matrix the loader left in the file */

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
        fprintf(stderr, "[VK] qwen36: dense chain off, the " COLI_GPU_W " expert tier is on\n");
        g_vk_chain = 0;
    }
    if (g_vk_chain && g_pilot) fprintf(stderr, "[VK] qwen36: PILOT prefetch reads the residual on the host: the dense chain stays off\n");
    if (g_vk_chain || g_q36c_fit_on) atexit(vkc_shutdown_all);   /* registered after the tier's: runs before the device goes */
#endif
#ifdef COLI_CUDA
    q36_df_attach(&m);    /* COLI_DFLASH=<dir>: DFlash2's drafter, in the MTP head's place */
    if (!g_q36_df.on)
#endif
    q36_mtp_attach(&m);   /* Q36_MTP=1: the MTP head */

    {   /* the trunk's int8 rows interleaved for the CPU, when no device reads them */
        int dev = qt_ready();
#ifdef COLI_VULKAN
        dev = dev || g_vk_ready;
#endif
        if (!dev && !QWEN_GRAPH(&m)) q36_trunk_q8_interleave(&m);   /* the Metal graph reads the rows as they are */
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
        q36_preload_start(&m);
        serve_loop(&m);
        return 0;
    }
    q36_preload_start(&m); q36_preload_wait();   /* Q36_PRELOAD=1 in an argv run: the same loaders, waited for */

    if (is_ref && getenv("TF") && *getenv("TF")) {
        /* teacher forcing: every position's argmax against the reference's tf_pred */
        int ntf = 0; int *tf = NULL;
        if (ref_root && json_get(ref_root, "tf_pred")) tf = read_int_array(ref_root, "tf_pred", &ntf);
        int rc = tf_run(&m, full, nfull, tf, ntf);
        dump_close(m.c.vocab);
        double tot = m.hits + m.miss;
        printf("Expert cache hit rate: %.1f%% (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss);
        route_footer(stdout, &m);
        printf("PEAK RSS: %.2f GB\n", rss_gb());
#ifdef COLI_CUDA
        q36cc_report(&m);
#endif
#ifdef COLI_VULKAN
        vk_report();
        q36c_report(&m);
        vk_tier_turn(&m, "run");
#endif
        free(tf); free(buf); free(arena); return rc;
    }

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
#ifdef COLI_CUDA
        q36cc_report(&m);
#endif
#ifdef COLI_VULKAN
        vk_report();
        q36c_report(&m);
        vk_tier_turn(&m, "run");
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

    /* DUMP=<path>: the rows went out as they were sampled (dump_logits); say how many */
    dump_close(m.c.vocab);

    int ref_match = 0;
    if (is_ref) {
        int match = 0;
        printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
        printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
        /* the "C engine :" line holds the ids only */
        if (g_tok) { printf("\nText      : "); print_decoded(out, np, nfull); }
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
            free(cache->slots[slot].gqe); free(cache->slots[slot].t8); free(cache->slots[slot].t8s);
            free(cache->slots[slot].gs);
            slot_free_i4(&cache->slots[slot]);
        }
        free(cache->slot_by_expert); free(cache->slots);
    }
    free(model->attn_sc);
    free(model->attn_sc_grp); model->attn_sc_grp = NULL; model->attn_sc_grp_cap = 0;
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
    if (coli_segment_size_mul((size_t)engine->model.attn_sc_thr,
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
