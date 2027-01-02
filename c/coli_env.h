#ifndef COLI_ENV_H
#define COLI_ENV_H
/* coli_env.h — the single place that knows which environment variables exist.
 *
 * WHY THIS EXISTS
 * ---------------
 * The engines read hundreds of environment variables from getenv() call sites
 * scattered across the sources, and until this header there was no list of
 * them anywhere in the code. (`make check-env` prints the current count; it is
 * the one number here that cannot go stale, because it is computed.)
 * Two consequences, both of which cost real debugging time:
 *
 *   COLI_PREFIL_CHUNK=512 ./colibri ...      <- typo: silently ignored
 *   K3_BITS=8 ./colibri ...                  <- wrong engine: silently ignored
 *
 * Neither prints anything. The run proceeds with the default, produces
 * perfectly plausible output, and the number you write down is wrong. That is
 * the failure mode this header removes: coli_env_check() is called once at
 * startup, compares the process environment against the table below, and says
 * so.
 *
 * This is the approach vLLM converged on (vllm/envs.py): one declaration point,
 * one prefix convention, validation at the boundary. It is worth stating that
 * the exact count is not the problem; the absence of a registry was.
 *
 * WHAT IT DELIBERATELY DOES NOT DO
 * --------------------------------
 * It does not replace the getenv() calls. Rewriting 187 read sites is a
 * mechanical but large change with a real chance of altering a default by
 * accident; it belongs in its own commit, engine by engine, and this table is
 * the precondition for doing it safely. Here the table is checked against the
 * source by `make check-env` (and CI), so it cannot drift in the meantime.
 *
 * KEEPING IT HONEST
 * -----------------
 * Read a new variable anywhere and `make check-env` fails until it is in the
 * table. Remove one and it fails until the row is gone. There is no way to
 * update the code and forget the registry.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The environment block. POSIX declares `environ` but not in any header you are
 * allowed to rely on; Windows spells it _environ; on macOS a program linked
 * against the shared libc must go through _NSGetEnviron(). */
#if defined(_WIN32)
#define COLI_ENVIRON _environ
#elif defined(__APPLE__)
#include <crt_externs.h>
#define COLI_ENVIRON (*_NSGetEnviron())
#else
extern char **environ;
#define COLI_ENVIRON environ
#endif

/* Value shape. Only used for reporting today -- coli_env_dump prints it so a
 * "why did my float get truncated" question answers itself. */
typedef enum { CE_BOOL, CE_INT, CE_FLOAT, CE_STR, CE_PATH } ColiEnvType;

/* Which binaries read the variable. The engines do NOT share a knob set: K3_*
 * is kimi_k3 only, INK_* is inkling only, and a few live in headers everyone
 * includes (route_trace.h, rans.h, omp_tune.h) and so are CE_ALL. */
#define CE_COLIBRI  0x1
#define CE_KIMI     0x2
#define CE_INKLING  0x4
#define CE_OLMOE    0x8
#define CE_DSV4     0x10
#define CE_QWEN     0x20
#define CE_GLM53    0x40
#define CE_QWEN38   0x80
#define CE_DSV41    0x100
#define CE_QWENIMAGE 0x200
#define CE_MIMO     0x400
#define CE_LAYA     0x800
#define CE_GLINER   0x1000
#define CE_HY4      0x2000
#define CE_ERGO     0x4000
#define CE_NEMOCHONK 0x8000
#define CE_QWEN3ASR  0x10000
#define CE_MUSE_GLIMMER 0x20000
/* CE_ALL is retained for declarations shared by the original four engines.
 * New rows use explicit engine masks derived from their actual call sites. */
#define CE_ALL      (CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE)
/* engines == 0: read only by a tool (coli tui, iobench), never by an engine, so
 * no engine warns about it. */

#define CE_DEPRECATED 0x1   /* still read; `replacement` names what to use */
/* set for whichever engine runs, by coli or its gateway (NGEN, SERVE_BATCH, ...) or by the
 * system (Windows' cmd keeps its own prompt in PROMPT): an engine that does not read it says
 * nothing, the user did not set it for that engine */
#define CE_LAUNCHER   0x2

typedef struct {
    const char *name;
    unsigned char type;
    unsigned int engines;
    unsigned char flags;
    const char *replacement;   /* non-NULL only for CE_DEPRECATED */
} ColiEnvVar;

/* Sorted by name; check-env asserts the ordering so a merge cannot silently
 * introduce a duplicate. */
static const ColiEnvVar coli_env_table[] = {
    {"ABLATE_OUT",                       CE_PATH  , CE_COLIBRI                                      , 0             , NULL},
    {"ABLATE_SCORE",                     CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"ABSORB",                           CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"ADAPTER", CE_STR, CE_COLIBRI, 0, NULL},
    {"AMX", CE_BOOL, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_ERGO, 0, NULL},
    {"AMX_S_MIN", CE_INT, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_ERGO, 0, NULL},
    {"AUTOPIN",                          CE_INT   , CE_COLIBRI | CE_KIMI                            , 0             , NULL},
    {"CACHE_ROUTE",                      CE_INT   , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"CAP",                              CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CAP_RAISE",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CHAT",                             CE_STR   , CE_OLMOE                                        , CE_LAUNCHER             , NULL},
    {"CHAT_TEMPLATE",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CLEF_IDS", CE_STR, CE_QWEN, 0, NULL},
    {"CLEF_RECORDS", CE_STR, CE_QWEN, 0, NULL},
    {"CLEF_TOKENIZE", CE_STR, CE_QWEN, 0, NULL},
    {"CLUSTER_SHARED", CE_INT, CE_COLIBRI, 0, NULL},
    {"CLUSTER_TIMEOUT", CE_INT, CE_COLIBRI | CE_DSV41, 0, NULL},
    {"CLUSTER_WORKERS", CE_STR, CE_COLIBRI | CE_GLM53 | CE_DSV41, CE_LAUNCHER, NULL},
    {"CLUSTER_WORKER_BIND", CE_STR, CE_COLIBRI | CE_GLM53 | CE_DSV41, 0, NULL},
    {"CLUSTER_WORKER_CACHE", CE_INT, CE_DSV41, 0, NULL},
    {"CLUSTER_WORKER_PORT", CE_STR, CE_COLIBRI | CE_GLM53 | CE_DSV41, 0, NULL},
    {"COLIBRI_CGROUP_ROOT", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLIBRI_PREFILL_CHUNK", CE_INT, CE_QWEN, 0, NULL},
    {"COLIBRI_PROC_CGROUP", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLIBRI_QWEN_BATCH", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLIBRI_RESIDENT",                 CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"COLI_ANSWER_SNAP_MIN", CE_INT, CE_QWEN38, 0, NULL}, /* A prompt shorter than this many tokens (512 with coli_hip.dll, else 0) read in one pass with its snapshot where it ends; 0: always the answer's opening apart. */
    {"COLI_ANS_DIRECT", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_ANS_PACK", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_ANS_PROFILE", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_ANS_SIDECAR", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_API_KEY", CE_STR, 0, 0, NULL},
    {"COLI_BD_Q8_EARLY", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CAP_PLANNED", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CC_TRACE", CE_BOOL, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_LAYA | CE_GLINER | CE_KIMI | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_HY4, 0, NULL},
    {"COLI_CLEF_MAX_LEN", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_CLUSTER_ACT", CE_STR, CE_COLIBRI, 0, NULL},
    {"COLI_CLUSTER_WEIGHTS", CE_INT, CE_GLM53, 0, NULL},
    {"COLI_CORPUS_K",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CORPUS_MINACC",               CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CPU_CHECK", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_CPU_MISSING", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_CUDA", CE_INT, CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_OLMOE | CE_DSV4 | CE_GLM53 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_QWENIMAGE | CE_HY4 | CE_ERGO | CE_NEMOCHONK, CE_LAUNCHER, NULL},
    {"COLI_CUDA_ADDNORM", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_APPLY_NORM", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_APPLY_NORM_R", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_APPLY_NORM_RQ", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt chunk's hyper-connection read from the apply's f16 rows (int8 tiles and the inject's sums from them) instead of from that pass. */
    {"COLI_CUDA_ASYNC", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ASYNC_DOWN", CE_BOOL, CE_QWEN, 0, NULL}, /* Large device-to-host copies on the copy stream. Default on. */
    {"COLI_CUDA_ATTN",                   CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_ATTN_BATCH",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_CUDA_ATTN_DEC", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_DEC_CODES", CE_BOOL, CE_QWEN38, 0, NULL}, /* A decode step's attention over a 4-bit K/V cache reads the codes as they are, the same bits; 0: float16 copies first. */
    {"COLI_CUDA_ATTN_DEC_GQA", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_DEC_SEL", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_DEC_STAGE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A decode step's attention over a selection list copies each block's V rows into shared memory behind its scores; 0: read in place. */
    {"COLI_CUDA_ATTN_DEC_TPP", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_F2_NW8", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_F2_WARPS", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_GROUPED", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_LONG_PLAIN", CE_STR, CE_QWEN, 0, NULL}, /* When set, bypass the one-pass long-prefix specialization. */
    {"COLI_CUDA_ATTN_PREFIX",            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_ATTN_SEL_PACK", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_SEL_PIPE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_SEL_TC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ATTN_SG", CE_INT , CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* QSA prompt attention over a whole-card 4/8-bit K/V cache's codes, a block per (row, kv head); 0 off, 2 also from float16 copies. */
    {"COLI_CUDA_ATTN_SHARD",             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_ATTN_TRACE", CE_BOOL, CE_COLIBRI, 0, NULL},
    {"COLI_CUDA_ATTN_W11", CE_BOOL, CE_QWEN38, 0, NULL}, /* Attention on gfx11's matrix cores where the device has them; 0: never. */
    {"COLI_CUDA_ATTN_W4", CE_BOOL, CE_QWEN38, 0, NULL}, /* gfx11's selection-list prompt attention four rows a block over the union of their lists (a key read once for four rows); 0: a block a row. */
    {"COLI_CUDA_BD_FLOAT", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_HCM", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_MMQ", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_PREQ", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_TILE2", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_TILES", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BD_XSM", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_BF16_GEMV",              CE_BOOL  , CE_HY4                                          , 0             , NULL},
    {"COLI_CUDA_CHAIN", CE_INT, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_LAYA | CE_GLINER | CE_KIMI | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_HY4 | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_CUDA_CHAIN_BENCH", CE_STR, CE_QWEN, 0, NULL}, /* Selects a CUDA chain benchmark. Its presence makes the CUDA kernels reread kernel settings. Default unset. */
    {"COLI_CUDA_CHAIN_FAULT", CE_INT, CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_CHAIN_FLASH", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_CHAIN_FLASH2", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_CHAIN_GREEDY_CARD", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_HEAT_DECAY", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_HEAT_PROMPT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_HOST_SKIP", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_HOST_THREAD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LANES", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LANE_STAGE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LATE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LAYERS", CE_INT, CE_KIMI, 0, NULL},
    {"COLI_CUDA_CHAIN_LAYERWISE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LAYERWISE_RESIDENT", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LAYERWISE_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LAZY_STREAMS", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LEND", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LEND_GROUP", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LM_ASYNC", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LM_MAPPED", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_LM_PIPE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_MOE", CE_STR, CE_INKLING | CE_QWEN | CE_QWEN38 | CE_GLM53, 0, NULL},
    {"COLI_CUDA_CHAIN_MOE_GROUP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_MOE_GROUP_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* Qwen3.8/Qwen4: a prompt's routed experts in groups of up to this many rows where the card has the room free (16384; 0 off). */
    {"COLI_CUDA_CHAIN_MOE_ROWS", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_CHAIN_MTP_CARD", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_MTP_POOL", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_ONE_STREAM", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PEER", CE_BOOL, CE_INKLING | CE_QWEN | CE_QWEN38 | CE_GLM53, 0, NULL}, /* inkling (Inkling-2), qwen36, qwen38, glm53: the chain with more than one card, the other cards' experts computed there; 0: one card. */
    {"COLI_CUDA_CHAIN_PEER_COPY", CE_BOOL, CE_QWEN38, 0, NULL}, /* qwen38: the other cards' slots in the frame, rows copied between the cards; 0: the host's step. */
    {"COLI_CUDA_CHAIN_PLE_BF16", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_BUS", CE_STR, CE_QWEN38, 0, NULL}, /* qwen38: the share of a decode step's pooled experts the device reads over the bus while the CPU computes the others; 0 off. */
    {"COLI_CUDA_CHAIN_POOL_CPU_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_EXACT", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_GB", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_LOAN", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_NEAR", CE_INT, CE_QWEN38, 0, NULL}, /* qwen38: a pool may lack one in N of the experts the card leaves and keep the swaps (32; 0: every one) */
    {"COLI_CUDA_CHAIN_POOL_READ", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_STAGE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_POOL_THREADS", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMOTE", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMOTE_FILE", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMOTE_HITS", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMOTE_MIN", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMOTE_PARTIAL", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMPT_HYBRID", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_PROMPT_STAGE_MB", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_QKV", CE_STR, CE_OLMOE, 0, NULL},
    {"COLI_CUDA_CHAIN_ROUTER_GATE", CE_STR, CE_QWEN, 0, NULL},
    {"COLI_CUDA_CHAIN_ROWS", CE_INT, CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO, 0, NULL},
    {"COLI_CUDA_CHAIN_SERVE_LAG", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_SERVE_THREADS", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_SIDE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_SPLIT", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_CUDA_CHAIN_STAGE_RING", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_SWAP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_SYNC_ONE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_CHAIN_TEST", CE_BOOL, CE_QWEN, 0, NULL}, /* Presence enables test-mode kernel settings, including when set to 0. Default unset. */
    {"COLI_CUDA_COPY_K", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_DENSE", CE_INT, CE_COLIBRI | CE_KIMI | CE_DSV4 | CE_GLM53 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_CUDA_DENSE_BM", CE_INT, CE_QWEN, 0, NULL}, /* Dense tensor-core tile or kernel mode. Default automatic. */
    {"COLI_CUDA_DENSE_CACHE", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_CUDA_DENSE_GB", CE_INT, CE_COLIBRI | CE_KIMI | CE_DSV4 | CE_GLM53 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_CUDA_DENSE_HOST", CE_STR, CE_MIMO, 0, NULL},
    {"COLI_CUDA_DENSE_I8", CE_BOOL, CE_QWEN, 0, NULL}, /* INT8 dense Tensor Core dispatch. Defaults to the active profile, or off in test mode without a benchmark. */
    {"COLI_CUDA_DNCONV_FAST", CE_INT, CE_QWEN, 0, NULL}, /* DeltaNet convolution mode. Default 1 enables the tiled long-prompt path. */
    {"COLI_CUDA_DNCONV_FUSE", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt chunk's DeltaNet convolution written by its own pass before the recurrence (the same bits). */
    {"COLI_CUDA_DNCONV_RUN", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_DNNORM_PUB", CE_BOOL, CE_QWEN38, 0, NULL}, /* DeltaNet's norm writing its rows' f16 copy for the next matmul as well; 0: the floats only. */
    {"COLI_CUDA_DNREC_CFG", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_DNREC_DEC", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_DNREC_DPP", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: the prompt's DeltaNet recurrence meets a column's four partials by shuffles (DPP broadcasts: the same sums). */
    {"COLI_CUDA_DNREC_GDN", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's DeltaNet recurrence with its gated norm in one kernel (cc_dnrec_gdn_k); 0: four blocks a head and the norm after. */
    {"COLI_CUDA_DNREC_KH", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A prompt chunk's DeltaNet recurrence a key head at a time (its value heads together); 0: a value head at a time. */
    {"COLI_CUDA_DNREC_QUAD", CE_BOOL, CE_QWEN38, 0, NULL}, /* Under HIP a prompt chunk's DeltaNet rows four lanes a column, q and k prepared once; 0: the general kernel. */
    {"COLI_CUDA_DNREC_ROWS", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_DNREC_SPLIT", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_DNREC_TC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A prompt chunk's DeltaNet recurrence in chunks of 32 tokens on the tensor cores; 0: a token at a time (COLI_CUDA_DNREC_KH). */
    {"COLI_CUDA_DNREC_VSG", CE_INT, CE_QWEN38, 0, NULL}, /* Under HIP a decode step's or a verify's DeltaNet column of 128 rows over this many threads (4; 8, or 0 for one thread a column): other last bits. */
    {"COLI_CUDA_DNREC_VSPLIT", CE_BOOL, CE_QWEN38, 0, NULL}, /* Under HIP a decode step's or a verify's DeltaNet rows over VD / 32 blocks a head, the same bits; 0: a block a head. */
    {"COLI_CUDA_DNTC_PREPK", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_DNTC_RAW", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_DN_SNAP_ONE", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_DSV4_PA", CE_BOOL, CE_DSV4 | CE_DSV41, 0, NULL},
    {"COLI_CUDA_DSV4_PA_SMALL", CE_INT, CE_DSV4 | CE_DSV41, 0, NULL},
    {"COLI_CUDA_DSV4_PS", CE_BOOL, CE_DSV4 | CE_DSV41, 0, NULL},
    {"COLI_CUDA_DS_SCORE_TILE", CE_BOOL, CE_DSV4 | CE_DSV41, 0, NULL},
    {"COLI_CUDA_DUAL_PROJ", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_EW_VEC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_EXACT_SLOTS", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_EXPERT_ARENA", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_F2_MODE", CE_INT, CE_QWEN, 0, NULL}, /* Prompt attention kernel variant for head dimension 256. Default 0. */
    {"COLI_CUDA_F32G_FAST", CE_INT, CE_QWEN, 0, NULL}, /* FP32 GEMM tile selection for narrow outputs. Default 1. */
    {"COLI_CUDA_F32T", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_F32_FEW_R", CE_INT, CE_QWEN38, 0, NULL}, /* An f32 matrix of up to 4 outputs: its rows a block (2, 4 or 8; 2 by default). */
    {"COLI_CUDA_F32_FEW_TREES", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt chunk's float products of up to 4 outputs (the shared expert's gate) sum a row after another. */
    {"COLI_CUDA_F8_TC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_F8_TC_MIN_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_F8_TILES", CE_BOOL, CE_DSV4, 0, NULL},
    {"COLI_CUDA_F8_WARP", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_FLUSH", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_FUSED_SWIGLU", CE_BOOL, CE_QWEN, 0, NULL}, /* Fuse shared-expert projections with SwiGLU where supported. Defaults to the active profile. */
    {"COLI_CUDA_G53_ROWS", CE_INT, CE_GLM53, 0, NULL},
    {"COLI_CUDA_G53_SEG", CE_INT, CE_GLM53, 0, NULL},
    {"COLI_CUDA_GEMV_I2F", CE_INT, CE_QWEN, 0, NULL}, /* Integer-to-float GEMV kernel mode. Default 1. */
    {"COLI_CUDA_GEMV_NR", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_GEMV_SK", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_GEMV_W4", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_GFM", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's Q4_K/Q5_K gate-up and Q8_0/Q5_K/Q6_K down experts on gfx11 with the codes in registers; 0: the f16 tile kernel's float decoder. */
    {"COLI_CUDA_GFM_EPI", CE_BOOL, CE_QWEN38, 0, NULL}, /* The routed experts' f16 down GEMM storing its rows staged in f16 (Q8_0, Q5_K, Q6_K down); 0: the plain stores. */
    {"COLI_CUDA_GLM_ROWS", CE_INT, CE_COLIBRI, 0, NULL},
    {"COLI_CUDA_GLU", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_GROUP_MOE", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCG_PAIR", CE_BOOL, CE_QWEN38, 0, NULL}, /* Under HIP two matrices of the same input in one launch (coli_cuda_tensor_pair_async); 0: two launches. */
    {"COLI_CUDA_HCG_SPLIT", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCMIX", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCMIX_BM", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCMIX_DEC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCMIX_LO", CE_BOOL, CE_QWEN38, 0, NULL}, /* A hyper-connection read's up matmul with its mix's activation in one launch; 0: two. */
    {"COLI_CUDA_HCM_SPLIT", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCM_TILE", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HCM_XH", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HEADROOM_MB", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_HOST_POOL", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_HOST_WAIT_FAULT", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_HOST_WAIT_S", CE_FLOAT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_CUDA_K3_ROWS", CE_INT, CE_KIMI, 0, NULL},
    {"COLI_CUDA_KDA_ROWS", CE_BOOL, CE_KIMI | CE_GLM53, 0, NULL},
    {"COLI_CUDA_KV16", CE_STR, CE_QWEN | CE_INKLING | CE_GLM53, 0, NULL},
    {"COLI_CUDA_KV_KBITS", CE_INT, CE_QWEN38, 0, NULL}, /* qwen38's quantized CUDA K/V mirrors' keys: 4, 8 or 16 bits; unset, 4 on a card short of the experts, else 8. */
    {"COLI_CUDA_KV_PAGE", CE_INT, CE_QWEN38, 0, NULL}, /* the positions of a K/V page (the indexer block, 4). */
    {"COLI_CUDA_KV_PAGES", CE_STR, CE_QWEN38, 0, NULL}, /* qwen38: the context's K/V in RAM, its most read pages on the card; 0 off, 1 on at any context. */
    {"COLI_CUDA_KV_Q4", CE_BOOL, CE_QWEN38, 0, NULL}, /* qwen38's CUDA K/V mirrors quantized (Walsh-Hadamard rotated q4_0 / q8_0); 0: float16. */
    {"COLI_CUDA_KV_RESIDENT", CE_INT, CE_QWEN38, 0, NULL}, /* the positions a layer's page pool on the card holds (16384). */
    {"COLI_CUDA_KV_ROWS", CE_INT, CE_MIMO, 0, NULL},
    {"COLI_CUDA_KV_START", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_KV_STORE", CE_BOOL, CE_QWEN, 0, NULL}, /* A qwen38 attention step's new K, V and index-key rows stored in one launch; 0: six. */
    {"COLI_CUDA_KV_VBITS", CE_INT, CE_QWEN38, 0, NULL}, /* their values' bits, as the keys'. */
    {"COLI_CUDA_L2_GRAN", CE_INT, CE_QWEN, 0, NULL}, /* L2 fetch granularity in bytes. Default 128. Zero leaves the device limit alone. */
    {"COLI_CUDA_LM_BOOKS_LATE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_LM_PLE_BANKS", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_LM_PLE_DIRECT", CE_BOOL, CE_QWEN38, 0, NULL}, /* 1: the PLE rows read straight from the GGUF's table by their kernel; unset: the host's gather. */
    {"COLI_CUDA_LM_PLE_EARLY", CE_BOOL, CE_QWEN38, 0, NULL}, /* On Windows a prompt's PLE rows gathered on a thread as its forward starts; 0: when the forward needs them. */
    {"COLI_CUDA_MIX_PUB", CE_BOOL, CE_QWEN38, 0, NULL}, /* A hyper-connection up's mixed rows also written in f16 for the next matmul; unset or 0: off. */
    {"COLI_CUDA_MLA_HG", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_GLM53, 0, NULL},
    {"COLI_CUDA_MLA_HGN", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_GLM53, 0, NULL},
    {"COLI_CUDA_MLA_HGT", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_GLM53, 0, NULL},
    {"COLI_CUDA_MLA_PQ", CE_INT, CE_COLIBRI | CE_KIMI | CE_GLM53, 0, NULL},
    {"COLI_CUDA_MOE_BATCH",              CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_CUDA_MOE_BATCH_MIN",          CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_CUDA_MOE_BM", CE_INT, CE_QWEN, 0, NULL}, /* Routed-expert tensor-core tile or kernel mode. Default 0 selects automatically. */
    {"COLI_CUDA_MOE_DEDUP", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MOE_DN_I8", CE_INT, CE_QWEN, 0, NULL}, /* INT8 expert down-projection mode. Inherits MOE_I8 when unset. */
    {"COLI_CUDA_MOE_DOUBLE",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_CUDA_MOE_FP4", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_MOE_FUSED", CE_BOOL, CE_QWEN, 0, NULL}, /* Set to 1 to enable experimental fused routed-expert down sums. Default off. */
    {"COLI_CUDA_MOE_GV", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MOE_HCM", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MOE_I8", CE_BOOL, CE_QWEN, 0, NULL}, /* INT8 routed-expert gate and up projections. Default on except in a test without a benchmark. */
    {"COLI_CUDA_MOE_IQ8", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A prompt chunk's IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S experts on the int8 tensor cores; 0: the f16 tiles. */
    {"COLI_CUDA_MOE_NV4", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_MOE_STRIP", CE_INT, CE_QWEN, 0, NULL}, /* Down-projection strip width in columns. Requires a multiple of 256 below D. Default 0 disables strips. */
    {"COLI_CUDA_MOE_TILE128", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MTP",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_MULTI", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MULTI_MMQ", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MULTI_SPLIT", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_MUX_BATCH", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_CUDA_MUX_BATCH_MIN", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_CUDA_NHMOE", CE_BOOL, CE_QWEN38, 0, NULL}, /* The routed experts' prompt GEMM on gfx11's matrix cores (nhm_moe_k) where the shapes fit; 0: never. */
    {"COLI_CUDA_NHM_COLSKIP", CE_BOOL, CE_QWEN38, 0, NULL}, /* The gfx11 expert GEMM skipping the tiles of an expert's empty columns; 0: every tile. */
    {"COLI_CUDA_NHM_DM16", CE_BOOL, CE_QWEN38, 0, NULL}, /* The gfx11 expert GEMM's down rows in f16 (half the bytes written and summed); 0: floats. */
    {"COLI_CUDA_NHM_H16", CE_BOOL, CE_QWEN38, 0, NULL}, /* The gfx11 expert GEMM decoding IQ3_XXS weights straight to f16; 0: through the float decoder. */
    {"COLI_CUDA_NHM_IQ2S", CE_BOOL, CE_QWEN38, 0, NULL}, /* IQ2_S experts on the native f16 GEMM; 0: the others. */
    {"COLI_CUDA_NHM_IQ4NL", CE_BOOL, CE_QWEN38, 0, NULL}, /* IQ4_NL experts on the native f16 GEMM; 0: the others. */
    {"COLI_CUDA_NORM256_FAST", CE_INT, CE_QWEN, 0, NULL}, /* In-place 256-wide normalization and RoPE fusion mode. Default 1. */
    {"COLI_CUDA_NORM_HALF", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_NORM_PLAIN", CE_STR, CE_QWEN, 0, NULL}, /* Use the ordinary normalization kernel when set to 1. */
    {"COLI_CUDA_NORM_Q", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_NORM_RB", CE_BOOL, CE_QWEN38, 0, NULL}, /* Under HIP a norm of 2049 to 4096 values a row in the wide kernel (cc_norm_rb_k); 0: not taken past 2048. */
    {"COLI_CUDA_NORM_ROPE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_NORM_ROPE_WARP", CE_BOOL, CE_QWEN38, 0, NULL}, /* A decode step's norm and rope of heads of 256 or less with a warp a head, the same bits; 0: a block a head. */
    {"COLI_CUDA_NORM_SKIP_Y", CE_BOOL, CE_QWEN, 0, NULL}, /* Allows normalization to omit the float output when the caller requests quantized output only. Default on. */
    {"COLI_CUDA_NORM_WARP", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_ORT_FUSE", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a 4-bit K/V cache's prompt attention output rotated back and gated by its own launch (the same bits). */
    {"COLI_CUDA_P2P", CE_BOOL, CE_QWEN38, 0, NULL}, /* the chain's copies between two cards: 0 through the host, not the direct path. */
    {"COLI_CUDA_PDL", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_NEMOCHONK, 0, NULL},
    {"COLI_CUDA_PFG", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's Q8_0 matrices on the matrix cores' f16 GEMM of decoded weights; 0: the integer kernels. */
    {"COLI_CUDA_PFG_F32W", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's float matrices (the router) on gfx11's f16 matrix cores as three f16 products (hi and lo halves); 0: the f32 GEMM. */
    {"COLI_CUDA_PFG_FEW_Q8", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's Q8_0 matrices of up to 8 outputs (a hyper-connection's inject) from a norm's f16 rows on gfx11; 0: the read from the floats again. */
    {"COLI_CUDA_PFG_H", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's GEMM from its input's published f16 rows; 0: from the floats. */
    {"COLI_CUDA_PFG_NARROW", CE_BOOL, CE_QWEN38, 0, NULL}, /* The f16 GEMM's narrow kernel for fewer than 64 rows (its own sums); 0: the wide tiles. */
    {"COLI_CUDA_PFG_UPMIX", CE_BOOL, CE_QWEN38, 0, NULL}, /* A hyper-connection up's matmul with its mix in the f16 GEMM's epilogue; 0: a launch of its own. */
    {"COLI_CUDA_PFG_UPMIX64", CE_BOOL, CE_QWEN38, 0, NULL}, /* A hyper-connection read's up projection and mix in blocks of 64 rows by 64 columns; 0: 256 by 16. */
    {"COLI_CUDA_PFG_UPMIX_H16", CE_BOOL, CE_QWEN38, 0, NULL}, /* The up projection and mix read f16 weights and inputs made once a call; 0: each block decodes them. */
    {"COLI_CUDA_PFG_UPW_CACHE", CE_BOOL, CE_QWEN38, 0, NULL}, /* A hyper-connection up's decoded f16 weights kept from one prompt chunk to the next; 0: decoded each chunk. */
    {"COLI_CUDA_PFG_WKEEP", CE_BOOL, CE_QWEN38, 0, NULL}, /* The f16 GEMM's decoded weights kept in device memory between prompt chunks where it has room; 0: decoded each time. */
    {"COLI_CUDA_PFG_XH_KEEP", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt chunk's f16 GEMM converts its rows every product (the same rows twice in a row: once). */
    {"COLI_CUDA_PIPE",                   CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_PIPE_SHARD",             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_PIPE_S_MIN",             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_PLE_PAR", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt chunk's PLE convolution on every row at once, then its ring and snapshot (the same bits); 0: one thread a channel walks the rows. */
    {"COLI_CUDA_PR13_FLASH_DEV", CE_STR, CE_QWEN, 0, NULL}, /* Use direct Flash attention for a long prefix when set to 1. */
    {"COLI_CUDA_PROFILE", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_QROT_FUSE", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a 4-bit K/V cache's queries rotated by their own launch after the norm and rope (the same bits). */
    {"COLI_CUDA_QSA_CLUSTER", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A long row's indexer selection (over 8192 blocks) on a cluster of eight blocks (sm_90 and later); 0: one block of 256. */
    {"COLI_CUDA_QSA_FAST", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A decode step's indexer scores in staged tiles and its selection on 256 threads; 0: a thread a block of keys, one block of 128. */
    {"COLI_CUDA_QSA_MB", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_QSA_ROWS", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A decode step's rows' indexer scores past 8192 blocks in one grid, the keys read once; 0: a grid a row. */
    {"COLI_CUDA_QSA_SEL_REG", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_QSA_TC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* A prompt chunk's indexer scores on the tensor cores (3xTF32) where the indexer is 4 heads of 128; 0: FP32 tiles. */
    {"COLI_CUDA_QSA_TILES", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_QX_CACHE", CE_BOOL, CE_QWEN, 0, NULL}, /* Reuse quantized activations across eligible projections. Defaults to the active profile. */
    {"COLI_CUDA_RELATTN_GQA", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_RELATTN_SPLIT", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_RELATTN_TILE", CE_INT, CE_INKLING, 0, NULL},
    {"COLI_CUDA_RELATTN_TILE_DEC", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_CUDA_RESID",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_ROUTER",                 CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_ROUTER_ROUTE", CE_BOOL, CE_QWEN, 0, NULL}, /* A qwen38 decode step's router and its routes in one launch, x quantized there for the routed experts; 0: two launches (an AMD GPU's default, 1 the one launch). */
    {"COLI_CUDA_ROUTER_WARP", CE_BOOL, CE_QWEN38, 0, NULL}, /* A decode step's router and routes with a warp an output, the same bits; 0: a block an output. */
    {"COLI_CUDA_ROUTE_COPY_WIDE", CE_BOOL, CE_QWEN, 0, NULL}, /* A decode step's route kernel copies its rows to the host with the whole block (256 threads); 0: a warp a row. */
    {"COLI_CUDA_ROUTE_FAST", CE_BOOL, CE_QWEN, 0, NULL}, /* Specialized router for 256 experts. Defaults to the active profile. */
    {"COLI_CUDA_ROUTE_WARP", CE_BOOL, CE_QWEN, 0, NULL}, /* The 256-expert router with a warp a row (cc_route_256w_k); 0: a block of 256. */
    {"COLI_CUDA_SHARED_W4A16",           CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_SHARED_W4A16_MIN_ROWS",  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_CUDA_SK_PART", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_F16", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_GEMM", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_INT4", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_MIN_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_W4A16", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TC_W4A16_MIN", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TEST_CONV_ROOM_MB", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_CUDA_TIER_GATHER", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TIER_PIN_IMG", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TIER_STREAM", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_TIER_WARM", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_CUDA_UP_BATCH", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_V41_ROWS", CE_INT, CE_DSV41, 0, NULL},
    {"COLI_CUDA_V41_SEG", CE_INT, CE_DSV41, 0, NULL},
    {"COLI_CUDA_V4_CHAIN", CE_BOOL, CE_DSV4, 0, NULL},
    {"COLI_CUDA_V4_ROWS", CE_INT, CE_DSV4, 0, NULL},
    {"COLI_CUDA_VISION", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},   /* 0: the Qwen tower on the CPU (its blocks and matrices), not the CUDA card */
    {"COLI_CUDA_W4_PACKED", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_CUDA_W8A8", CE_INT, CE_QWEN38, 0, NULL}, /* A prompt chunk's Q8_0 products on gfx11 in int8 (the rows quantized as Q8_0, int8 matrix cores): 1 a norm's f16 rows (default), 2 all, 0 none. */
    {"COLI_CUDA_WRITE_REP_PIN", CE_BOOL, CE_QWEN38, 0, NULL}, /* A prompt's first rows packed into a pinned buffer and copied in one piece (not the pageable 2D copy); 0: the 2D copy. */
    {"COLI_CUDA_XB_BATCH", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_DBG_COPY", CE_BOOL, CE_QWEN38, 0, NULL}, /* A diagnostic: each chain copy's kinds and size to stderr. */
    {"COLI_DENSE_BITS", CE_INT, CE_QWEN, CE_LAUNCHER, NULL},
    {"COLI_DENSE_F16", CE_INT, CE_OLMOE, 0, NULL},
    {"COLI_DENSE_I8",                    CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"COLI_DENSE_IDOT", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_DENSE_INT4", CE_STR, CE_QWEN, 0, NULL},
    {"COLI_DENSE_KEEP_I8", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_DFLASH", CE_STR, CE_QWEN | CE_QWEN38 | CE_HY4, 0, NULL},
    {"COLI_DFLASH_CAUSAL", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_DFLASH_SELECT", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_DFLY_K", CE_INT, CE_HY4, 0, NULL},
    {"COLI_DISKCLASS_WINDOW",            CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_DISK_WEIGHTS",                CE_STR   , CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_QWEN38, 0, NULL},
    {"COLI_DOCS", CE_STR, 0, 0, NULL},   /* colibri-tui: the chat's document reader (ui/docs.py), set by coli tui */
    {"COLI_DRAFT_CORPUS",                CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_DSA_GATHER",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_DSV4_DLL",                    CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_E8_WARP", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_EMBED_MMAP", CE_STR, CE_QWEN, 0, NULL},
    {"COLI_ENGINE_SUPERVISED", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, CE_LAUNCHER, NULL},   /* the gateway sets it for every engine it keeps (keep_engine) */
    {"COLI_ENV_DUMP", CE_BOOL, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_ENV_STRICT", CE_BOOL, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_EVENT_LOG", CE_PATH, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_EXACT_VERIFY",                CE_BOOL  , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_EXPERT_PAGECACHE", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_EXPERT_STORE",                CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_GEMM_CHUNK",                  CE_STR   , CE_ALL                                          , 0             , NULL},
    {"COLI_GLINER_MAX_LEN", CE_INT, CE_GLINER, 0, NULL},
    {"COLI_GPU", CE_STR, CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_OLMOE | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_GPUS", CE_STR, CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_OLMOE | CE_DSV4 | CE_LAYA | CE_GLINER | CE_HY4 | CE_ERGO, CE_LAUNCHER, NULL},
    {"COLI_GPU_FAIL_AFTER", CE_STR, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_GROUP_ASYNC",                 CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_HEAD_PIN_MIN", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_HIP_MAPPED_COHERENT", CE_BOOL, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_LAYA | CE_GLINER | CE_KIMI | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_HY4 | CE_NEMOCHONK, 0, NULL},
    {"COLI_HIP_RUNTIME_DIR", CE_STR, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_LAYA | CE_GLINER | CE_KIMI | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_HY4 | CE_ERGO | CE_NEMOCHONK, 0, NULL},
    {"COLI_HITS_LIVE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_HY4_CU_ATTN", CE_BOOL, CE_HY4, 0, NULL},
    {"COLI_IMG_ACT8", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_BITS", CE_INT, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_H16", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_LOAD_THREADS", CE_INT, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_METAL", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_NATIVE", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_PREFIX_DEV", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_QA", CE_BOOL, CE_QWENIMAGE, 0, NULL},
    {"COLI_IMG_TE", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"COLI_INK2_ATTN_EP", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_ATTN_FP8", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_ATTN_FP8_MM", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_CTRL", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_CTRL_FP8", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_HEAD_CAP", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_KVD_ASYNC", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_KV_FP8", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_KV_THREAD", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_MIX4", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_MIX_NORM", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_MIX_PRE", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_MOE_JOIN", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_NORM_N", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_PF_ATTN", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_POST", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_SCONV_ADD", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_SCONV_PAR", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_TC_ATTN", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK2_TOPK", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK_CAP_GROW", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_INK_RAM_WARM", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_IQ_GATHER", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_K3_CKPT",                     CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"COLI_K3_CKPT_DIR",                 CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"COLI_KEEP_F32",                    CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"COLI_KEEP_INT8",                   CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"COLI_KTIME", CE_BOOL, CE_QWEN38, 0, NULL}, /* A measurement: each HIP launch timed by an event on its stream, the sums by kernel to stderr every 8192 launches. */
    {"COLI_KV_PLACES", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_KV_PLAN", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_KV_PREFIX", CE_BOOL, CE_DSV41 | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_KIMI | CE_INKLING | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_KV_SHARE",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_LANG", CE_STR, 0, 0, NULL},
    {"COLI_LAYA_HEAD_MAX_LEN", CE_INT, CE_LAYA, 0, NULL},
    {"COLI_LAYA_MAX_LEN", CE_INT, CE_LAYA, 0, NULL},
    {"COLI_LEDGER_WINDOW", CE_STR, CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_OLMOE | CE_KIMI | CE_INKLING | CE_GLM53 | CE_DSV4 | CE_DSV41, 0, NULL},   /* <skip>:<take> decode steps in Ledger's window (ledger_map.h) */
    {"COLI_LMHEAD_GPU", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_LOGIT_DUMP",                  CE_STR   , CE_ALL | CE_COLIBRI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_GLM53 | CE_MIMO | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_LOGIT_GAP",                   CE_BOOL  , CE_ALL | CE_COLIBRI | CE_OLMOE, 0             , NULL},
    {"COLI_LOOKUP", CE_INT, CE_COLIBRI | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_LOOKUP_DRAFTS", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_LOOKUP_FORCE", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_MAP_EXPERTS", CE_BOOL, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_METAL", CE_INT, CE_COLIBRI | CE_GLM53 | CE_INKLING | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_NEMOCHONK, CE_LAUNCHER, NULL},
    {"COLI_METAL_GEMM_MIN",              CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_METAL_MOE_EXACT",             CE_BOOL  , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_METAL_PREFILL",               CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_METAL_RESSET",                CE_INT   , CE_ALL                                          , 0             , NULL},
    {"COLI_METAL_SPIN",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_METAL_SPIN_MS", CE_FLOAT, CE_QWEN38 | CE_INKLING, 0, NULL},
    {"COLI_METAL_UNTRACKED",             CE_INT   , CE_ALL                                          , 0             , NULL},
    {"COLI_METAL_XB_FUSED", CE_BOOL, CE_QWEN38 | CE_INKLING, 0, NULL},
    {"COLI_MIR_STRIPE",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_MMAP",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_MODEL",                       CE_STR   , CE_COLIBRI | CE_QWEN | CE_QWEN38               , 0             , NULL},
    {"COLI_MODEL_DIRS",                  CE_PATH  , CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_OLMOE, 0             , NULL},
    {"COLI_MODEL_MIRROR",                CE_STR   , CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_QWEN38, 0, NULL},
    {"COLI_MTP_GUARD_PCT",               CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_MTP_GUARD_WINDOW",            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_NO_FUSED_PAIR",               CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_NO_OMP_TUNE", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_NPU",                         CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_BUCKETS",                 CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_CACHE",                   CE_PATH  , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_CHECK",                   CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_DEVICE",                  CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_MEM_MB",                  CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_MIN_ROWS",                CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_MIN_S",                   CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_OPENVINO",                CE_PATH  , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_REQS",                    CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_STATS",                   CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"COLI_NPU_VERBOSE",                 CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"COLI_NUMA",                        CE_INT   , CE_COLIBRI | CE_QWEN                            , 0             , NULL},
    {"COLI_OMP_PROBE", CE_INT, CE_COLIBRI | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_OMP_TEAM_AUTO", CE_STR, CE_COLIBRI | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_MUSE_GLIMMER, CE_LAUNCHER, NULL},   /* coli sets it for whichever engine it starts */
    {"COLI_OMP_TUNED", CE_STR, CE_COLIBRI | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_PARK", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_PARK_MIN", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_GLM53 | CE_ERGO, 0, NULL},
    {"COLI_PF_TRACE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_PIN_SLOTS", CE_INT, CE_COLIBRI | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_PIPE_BLOCK",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_PLACE", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_PLATFORM_DEFAULTS", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_POLICY",                      CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_PREFILL_CHUNK",               CE_INT   , CE_COLIBRI | CE_HY4                             , 0             , NULL},
    {"COLI_PREFIX_LOG", CE_BOOL, CE_DSV41 | CE_OLMOE | CE_QWEN | CE_COLIBRI | CE_KIMI | CE_INKLING | CE_DSV4 | CE_QWEN38 | CE_MIMO | CE_GLM53 | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_PREFIX_STORE", CE_STR, CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_MIMO | CE_INKLING | CE_OLMOE | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_PREFIX_STORE_BLOCK", CE_INT, CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_MIMO | CE_INKLING | CE_OLMOE | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_PREFIX_STORE_MB", CE_INT, CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_GLM53 | CE_KIMI | CE_MIMO | CE_INKLING | CE_OLMOE | CE_ERGO | CE_NEMOCHONK | CE_MUSE_GLIMMER, 0, NULL},
    {"COLI_PROMPT",                      CE_STR   , CE_ALL | CE_COLIBRI, 0             , NULL},
    {"COLI_PROMPT_BREAK_AFTER", CE_INT, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_PROMPT_SEGMENT", CE_INT, CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_PROMPT_SNAPSHOT", CE_STR, CE_QWEN, 0, NULL},
    {"COLI_PS_ANSWER", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_PYTHON", CE_STR, 0, 0, NULL},   /* colibri-tui: the Python that runs COLI_DOCS */
    {"COLI_RAM_OVERCOMMIT",              CE_INT   , CE_COLIBRI | CE_KIMI                            , 0             , NULL},
    {"COLI_RTOP8",                       CE_STR   , CE_ALL                                          , 0             , NULL},
    {"COLI_SERVER", CE_STR, 0, 0, NULL},
    {"COLI_SERVE_ALL_STOPS",             CE_STR   , CE_ALL | CE_COLIBRI | CE_OLMOE, 0             , NULL},
    {"COLI_SLAB_SHRINK",                 CE_BOOL  , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_SPEC_GATE", CE_INT, CE_COLIBRI | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_SSD_FAST_GBS",                CE_FLOAT , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_SYCL_DNNL_ATTN", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_F8_ASYNC_WAITS", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_F8_CPU_ORDER", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_SYCL_F8_HOST_SILU", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_SYCL_FRAME_PROF", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_KV_DEVICES", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_SYCL_KV_HOST_LAYERS", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_SYCL_LIST", CE_STR, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_MM_ROWS", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_PEER_CONTEXT", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_PROFILE", CE_STR, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_PROFILING", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_QWEN36_PROFILE", CE_BOOL, CE_QWEN, 0, NULL},   /* 0: no Qwen3.6 device profile on a Battlemage card */
    {"COLI_SYCL_SG", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_SILU_CPU", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_TIMING", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_ATTN", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_ATTN_K", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_MOE_DN_TM", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_MOE_TM", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_S8", CE_BOOL, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_SYCL_XMX_TM", CE_INT, CE_ALL | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_TEAM_PIN", CE_BOOL, CE_GLM53 | CE_DSV41, 0, NULL},
    {"COLI_TEMP", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_MIMO | CE_HY4 | CE_ERGO, CE_LAUNCHER, NULL},
    {"COLI_TIER_PF_ASYNC", CE_BOOL, CE_GLM53 | CE_DSV41, 0, NULL},
    {"COLI_TIMERS",                      CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"COLI_TOP_K", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_TRAIN_METAL_MIN", CE_INT, 0, 0, NULL},
    {"COLI_TRUNK_PROBE", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_TRUNK_PROBE_PIPE", CE_BOOL, CE_QWEN, 0, NULL},
    {"COLI_TUI_SIXEL", CE_STR, 0, 0, NULL},
    {"COLI_USAGE", CE_STR, CE_GLM53 | CE_KIMI | CE_OLMOE | CE_QWEN38 | CE_QWEN | CE_DSV41 | CE_MIMO | CE_HY4 | CE_ERGO, 0, NULL},
    {"COLI_USAGE_DECAY", CE_FLOAT, CE_COLIBRI | CE_DSV4 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN38 | CE_QWEN | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_USAGE_START", CE_STR, CE_COLIBRI | CE_DSV4 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN38 | CE_QWEN | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"COLI_V4_AUTOPIN",                  CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_DIRECT",                   CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_EXPERT_PREFETCH",          CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_EXPERT_SLOTS", CE_INT, CE_DSV4, 0, NULL},
    {"COLI_V4_MARKOV_BLOCK",             CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_MARKOV_KEEP",              CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_MARKOV_SPEC",              CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_PREFILL_POOL",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_PREWARM",                  CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_ROWS16",                   CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_SAVE_USAGE",               CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_SHARED_BATCH",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"COLI_V4_TIER_MXFP4", CE_BOOL, CE_DSV4, 0, NULL},
    {"COLI_VK_ATTN",                     CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_VK_ATTN_BLOCK", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_BLOCK_FIXED", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_DEC", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_DEC_GQA", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_DEC_TPP", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_SEL_FLASH", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_SLICE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_ATTN_SLICE_WG", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_BDA", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_CHAIN_DEV2", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_VK_CHAIN_DEVKV", CE_STR, CE_OLMOE, 0, NULL},
    {"COLI_VK_CHAIN_FAULT_ONCE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_VK_CHAIN_FLASH", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMM", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMM_BD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMM_M8", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt's dense GEMM off the 8-row matrix units (Intel's Arc), the plain tiled GEMM. */
    {"COLI_VK_CHAIN_GEMM_ROWS", CE_INT, CE_DSV4, 0, NULL},
    {"COLI_VK_CHAIN_GEMV", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMV2", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMV_BD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMV_EPI", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_GEMV_LPR", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_GEMV_NR", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_LAYERS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_LAYERWISE", CE_STR, CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_LAYERWISE_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_LAYERWISE_SPLIT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_MOE", CE_STR, CE_OLMOE | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_MOE_ROWS", CE_BOOL, CE_INKLING, 0, NULL},
    {"COLI_VK_CHAIN_MUX", CE_INT, CE_COLIBRI | CE_QWEN | CE_GLM53, 0, NULL},
    {"COLI_VK_CHAIN_POOL_CPU_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_VK_CHAIN_PREWARM", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_PROF", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_ROWS_MAX", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_SPIN_US", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_SPLIT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_STAGE_REFUSE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_STAGE_REFUSE_ALL", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_CHAIN_STAGE_REFUSE_N", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_COOP", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_COOP_M8", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* 0: no 8 x 16 x 16 matrix-unit prompt attention (chain_attn_flash_m8.spv) where the device offers only that shape (Intel Arc) */
    {"COLI_VK_COOP_SG", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_COOP_TILE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_COPY_GRID", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DENSE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DENSE_HOST", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DEV", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_VK_DEV2", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DEV2_FAULT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DEVICE_CAP_MB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DEVICE_SHORT_MB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DNCONV_ROWS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DNREC_ROWS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DSA_GRID", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DSA_TILED", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_DSV4_PA", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_EXPERTS",                  CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_VK_EXPERTS2", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_FRAME_MS", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_FREE_RESERVE_GB", CE_FLOAT, CE_DSV41, 0, NULL},
    {"COLI_VK_GEMM_MIN_S", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_GEMM_TILE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_GEMM_WIDE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_GEMV_GROUPS", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_GGUF_RAW", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_GRP_COOP", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* 0: the grouped expert GEMMs not on the 8 x 16 x 16 matrix units (qmatmul_grp_*_bdc_m8.spv) */
    {"COLI_VK_GRP_WIDE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HOST_POOL_IMPORT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HOST_Q8K", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HOST_VISIBLE_CAP_MB", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID_BIG_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID_COLD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID_COLD_UMA", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL}, /* 0: an integrated GPU's chain leaves the experts outside the tier to the host's step. */
    {"COLI_VK_HYBRID_EVENTS", CE_STR, CE_OLMOE | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_HYBRID_GATE", CE_STR, CE_OLMOE | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_HYBRID_PCIE", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID_SCHED", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYBRID_SPLIT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_VK_HYBRID_THREADS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_HYB_CHECK", CE_STR, CE_OLMOE | CE_INKLING | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_HYB_GATE_DEBUG", CE_STR, CE_OLMOE | CE_QWEN | CE_QWEN38, 0, NULL},
    {"COLI_VK_IDOT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_IDX_WINDOW", CE_BOOL, CE_GLM53, 0, NULL},
    {"COLI_VK_IMPORT", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_VK_KDA_ROWS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_KEEPALIVE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_KEEPALIVE_FAM", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_KEEPALIVE_IDLE_MS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_KEEPALIVE_N", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_KV16", CE_STR, CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_INKLING | CE_GLM53, 0, NULL},
    {"COLI_VK_KV_BLOCK", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_COLD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_DEVICE_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_GROW_SHARED", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a GPU on the host's RAM reserves the KV mirrors' whole context at once */
    {"COLI_VK_KV_PIN", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_SLICE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_SPLIT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO, 0, NULL},
    {"COLI_VK_KV_START", CE_INT, CE_QWEN38, 0, NULL},
    {"COLI_VK_LOADER", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_LOST_RESTART", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO, 0, NULL},
    {"COLI_VK_MLA_DEC", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_MOE_GV", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_MOE_GV_HQ", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_PIPELINE_CACHE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_QI_ATTN", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"COLI_VK_QI_RESIDENT", CE_INT, CE_QWENIMAGE, 0, NULL},
    {"COLI_VK_QPREP",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_VK_RELATTN_SPLIT", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_RELATTN_TILE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_RELATTN_TILE_DEC", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_RESERVE2_GB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_RESERVE_GB",               CE_FLOAT , CE_COLIBRI                                      , 0             , NULL},
    {"COLI_VK_ROUTE_SG", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_SHADERS", CE_STR, CE_COLIBRI | CE_GLM53 | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"COLI_VK_SHARED_LIMIT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_SPIN_US", CE_STR, CE_ALL | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_STAGE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_STAGED", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_STAGED_FAULT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_SUBGROUP", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_AMD_OWN", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_BALLAST", CE_INT, CE_ALL | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_CONV_ROOM_MB", CE_INT, CE_QWEN, 0, NULL},
    {"COLI_VK_TEST_EV_NOWAIT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_GEMM_BENCH", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_GEMM_FMT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_GEMM_S", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_GEMM_SHAPE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_HOSTMEM", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_IMPORT_BENCH", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_MATMUL_ONLY", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_NOFILL", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TEST_XB_LARGE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_TIER", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_ATS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_BALANCE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_COOP", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_COOP_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_DECODE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_EXCLUSIVE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_FILL", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_GB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_GEMM_BD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_GEMM_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_HOST", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_HOST_GB", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_HOST_HEAP_GB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_IDLE", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_MTP", CE_STR, CE_COLIBRI | CE_QWEN38 | CE_DSV41, 0, NULL},
    {"COLI_VK_TIER_POOL_COPY", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_PREFILL", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_PROMOTE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_PROMOTE_PARTIAL", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_QUEUE", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_RATE", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_RESERVE_GB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_STREAM", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_STREAM_HALF", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_STREAM_PAR", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_STREAM_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_STREAM_SLOTS", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_SUB_OUT", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_SYNC", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_UPLOAD_ROWS", CE_BOOL, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},
    {"COLI_VK_TIER_WARM", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_HY4, 0, NULL},
    {"COLI_VK_UP_IMPORT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_V41_LAYERWISE", CE_BOOL, CE_DSV41, 0, NULL},
    {"COLI_VK_V41_WOA", CE_BOOL, CE_DSV41, 0, NULL},
    {"COLI_VK_WAIT_FAULT", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_WINDOW_ASK_MB", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_WINDOW_PROBE_MB", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_GEMV", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_GROUPED", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_GROUPED_BD", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_GROUPED_ROWS", CE_INT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_REFUSE_MB", CE_FLOAT, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VK_XB_STEP", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"COLI_VOCAB_USAGE", CE_STR, CE_QWEN, 0, NULL},
    {"COLI_VULKAN", CE_INT, CE_COLIBRI | CE_GLM53 | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, CE_LAUNCHER, NULL},
    {"COLI_WORKER_WEIGHT", CE_INT, CE_GLM53, 0, NULL},
    {"COLI_XDNA",                        CE_BOOL  , CE_COLIBRI                                      , 0             , NULL},
    {"CONF_LIMIT",                       CE_FLOAT , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"CONSIST", CE_BOOL, CE_COLIBRI, 0, NULL},
    {"CONSIST_NP", CE_INT, CE_COLIBRI, 0, NULL},
    {"CONSIST_TOL", CE_FLOAT, CE_COLIBRI, 0, NULL},
    {"COUPLE",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"COUPLE_D",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"COUPLE_K",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CTX", CE_INT, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_OLMOE | CE_MIMO | CE_GLM53 | CE_HY4 | CE_ERGO | CE_NEMOCHONK, 0, NULL},
    {"CTX_MAX",                          CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"CUDA_DENSE",                       CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CUDA_EXPERT_GB",                   CE_FLOAT , CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_DSV4, CE_LAUNCHER      , NULL},
    {"CUDA_EXPERT_LOAD_BALANCE",         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CUDA_RAW_EXPERTS", CE_INT, CE_COLIBRI | CE_KIMI | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"CUDA_RELEASE_HOST",                CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"CUDA_RESERVE_GB",                  CE_FLOAT , CE_COLIBRI                                      , 0             , NULL},
    {"DEBUG_LOGITS",                     CE_STR   , CE_COLIBRI | CE_QWEN                            , 0             , NULL},
    {"DEGRADE_TAU", CE_FLOAT, CE_COLIBRI, 0, NULL},
    {"DEGRADE_ZERO", CE_BOOL, CE_COLIBRI, 0, NULL},
    {"DIRECT",                           CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DISK_SPLIT",                       CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DISPLAY", CE_STR, 0, 0, NULL},   /* colibri-tui: an X11 desktop, its clipboard through xclip or xsel */
    {"DN_DBG",                           CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"DRAFT",                            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DROP",                             CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"DSA",                              CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DSA_FORCE",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DSA_TOPK",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"DSV4_ATTN_PROF",                   CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CHAIN_PACK", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CS_POOL_FMA", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA",                        CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_ACT_QUANT",              CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_ATTN_ASYNC",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_ATTN_DG_AB",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_BATCHED",                CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_COMPRESSOR", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_DEEPGEMM",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DENSE_DG",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DENSE_DUMP",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DEVICE",                 CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DEVICES", CE_STR, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_DG_AB",                  CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DG_DUMP",                CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_DG_PROFILE",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_EXPERT_MIRRORS",         CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_FP4_ROWS",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_HEAD", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_HEAD_BATCH", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_HEAD_DEVICE", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_HEAD_LAZY", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_INDEXER_HEADS", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_INDEXER_PREP", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_MOE_CONTIGUOUS",         CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_MOE_FUSED6", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_MOE_GROUPED",            CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_MOE_MASKED",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_MOE_PROF",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_MOE_TP2",                CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_PEER_COMPUTE", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PEER_DEVICE", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PEER_FAULT", CE_STR, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PEER_MIRRORS", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PEER_RESERVE_MB", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PIN_CAP_GB", CE_FLOAT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_PIN_HOST",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_QKV_FUSED",              CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_REPLICATED_TP2",         CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_REQUIRE", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_RESIDENT_EXPERTS", CE_STR, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_RESIDENT_INDEXER", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_RESIDENT_RESERVE_MB", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_RESIDENT_ROUTE", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_CUDA_TC",                     CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_TP2_TRACE",              CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_VRAM_RESERVE_MB",        CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_CUDA_WO_DECODE", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_DECODE_PROF",                 CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_HEAD_VERIFY", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_HYBRID",                      CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_IDX_COAL", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_IDX_HEADW", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_IDX_PROJ_WARP", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_IDX_SCORE_K", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_IDX_TILE", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_IDX_VERIFY",                  CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"DSV4_LF_GPROF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_LF_GRAPH", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_LF_KPROF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MM_WARP", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MM_WARP_VERIFY", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MOE_EM_TB", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MOE_EXPERT_MAJOR", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MOE_EXPERT_MAJOR_VERIFY", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MV_WARP", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MV_WARP_LUT", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MV_WARP_UNROLL", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_MV_WARP_VERIFY", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_PF_KPROF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_PROJ_KPROF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_PROJ_ONEDL", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_SATTN_HPB", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_SATTN_HPB_PF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_SATTN_SPLIT", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_SATTN_SPLIT_DS", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_SATTN_V2", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_UPLOAD_SUBMIT", CE_BOOL, CE_DSV4, 0, NULL},
    {"DSV4_WO_KPROF", CE_INT, CE_DSV4, 0, NULL},
    {"DSV4_WO_VERIFY", CE_INT, CE_DSV4, 0, NULL},
    {"DUMP", CE_STR, CE_QWEN | CE_QWEN38 | CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_GLM53 | CE_DSV41, 0, NULL},
    {"DUMP_LAYERS",                      CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"ENC_DEBUG",                        CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"ERGO_CAP", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CHUNK", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CTX", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CUDA_CHAIN", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CUDA_CHAIN_ROWS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CUDA_PIN", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CUDA_Q8", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_CUDA_STREAM_SLOTS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_DENSE_BITS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_DIRECT", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_DIRS", CE_PATH, CE_ERGO, 0, NULL},
    {"ERGO_EVICT", CE_STR, CE_ERGO, 0, NULL},
    {"ERGO_GPU_EXPERTS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_GPU_EXPERT_GB", CE_STR, CE_ERGO, 0, NULL},
    {"ERGO_GPU_HOST", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_GPU_RESERVE_MB", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_HEAT_HALF", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_LAYERS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_LOGITS", CE_STR, CE_ERGO, 0, NULL},
    {"ERGO_PREFETCH", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_PREFETCH_K", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_PREFETCH_THREADS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_PRELOAD", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_PROF", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_READ_THREADS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_SPEC", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_SPEC_K", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_SPEC_MIN", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_TRACE", CE_STR, CE_ERGO, 0, NULL},
    {"ERGO_VK_CHAIN", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_VK_CHAIN_ROWS", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_VK_RESERVE_MB", CE_INT, CE_ERGO, 0, NULL},
    {"ERGO_VK_STREAM_SLOTS", CE_INT, CE_ERGO, 0, NULL},
    {"EXPERT_BUDGET",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"EXPERT_BUDGET_EXPERIMENTAL",       CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"EXPERT_DROP",                      CE_INT   , CE_OLMOE                                        , 0             , NULL},
    {"EXPERT_WORKER", CE_STR, CE_COLIBRI | CE_GLM53 | CE_DSV41, 0, NULL},
    {"FUSED3",                           CE_STR   , CE_OLMOE                                        , 0             , NULL},
    {"G53_CPU1", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_CUDA_GATE", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_DIRECT", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_FETCH_AHEAD", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_FETCH_THREADS", CE_INT, CE_GLM53, 0, NULL},
    {"G53_LEDGER_FLOOR", CE_STR, CE_GLM53, 0, NULL},
    {"G53_LOOKAHEAD", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_LOOKAHEAD_MAX", CE_INT, CE_GLM53, 0, NULL},
    {"G53_PHASES", CE_BOOL, CE_GLM53, 0, NULL},
    {"G53_SLOT_PIN", CE_BOOL, CE_GLM53, 0, NULL},
    {"GGUF_CHECK", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"GGUF_IGNORE_UNUSED", CE_STR, CE_QWEN, 0, NULL},
    {"GGUF_STRICT", CE_STR, CE_QWEN38, 0, NULL},
    {"GLM53_BITS",                       CE_INT   , CE_GLM53                                        , 0             , NULL},
    {"GLM53_CLUSTER_TIMEOUT", CE_INT, CE_GLM53, 0, NULL},
    {"GLM53_DUMP_INDEX",                 CE_BOOL  , CE_GLM53                                        , 0             , NULL},
    {"GLM53_EXPERT_GB",                  CE_FLOAT , CE_GLM53                                        , 0             , NULL},
    {"GLM53_MAXT",                       CE_INT   , CE_GLM53                                        , 0             , NULL},
    {"GLM53_MTP", CE_STR, CE_GLM53, 0, NULL},
    {"GLM53_MTP_CUDA", CE_BOOL, CE_GLM53, 0, NULL},
    {"GLM53_MTP_P2", CE_STR, CE_GLM53, 0, NULL},
    {"GLM53_MTP_PRENORM", CE_BOOL, CE_GLM53, 0, NULL},
    {"GLM53_MTP_PROF", CE_BOOL, CE_GLM53, 0, NULL},
    {"GLM53_MTP_SWAP", CE_BOOL, CE_GLM53, 0, NULL},
    {"GLM53_MUX", CE_INT, CE_GLM53, 0, NULL},
    {"GLM53_NUCLEUS", CE_BOOL, CE_GLM53, 0, NULL},
    {"GLM53_PREFILL_CHUNK",              CE_INT   , CE_GLM53                                        , 0             , NULL},
    {"GLM53_REWIND", CE_INT, CE_GLM53, 0, NULL},
    {"GLM53_VERBOSE",                    CE_BOOL  , CE_GLM53                                        , 0             , NULL},
    {"GLM_SEGMENT_DBITS",                CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"GLM_SEGMENT_EBITS",                CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"GOMP_SPINCOUNT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV4 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_HY4, 0, NULL},   /* omp_spin.c, the Windows gcc builds' OpenMP runtime (libgomp reads it everywhere else) */
    {"GPU_DEV",                          CE_INT   , CE_INKLING | CE_GLM53                           , 0             , NULL},
    {"GQ_EXACT", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, 0, NULL},
    {"GQ_NODECODE", CE_STR, CE_QWEN, 0, NULL},
    {"GQ_Q8K", CE_BOOL, CE_QWEN, 0, NULL},
    {"GRAMMAR",                          CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"GRAMMAR_DRAFT",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"HEAT_FILE",                        CE_STR   , CE_QWEN | CE_QWEN38, 0             , NULL},
    {"HOME", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, CE_LAUNCHER, NULL},   /* the system's (set for every process, so no warning where it is not read): where the Vulkan pipeline cache goes (vk_pcache.h) */
    {"HOT",                              CE_INT   , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"HY4_CC_GRAPH",                     CE_BOOL  , CE_HY4                                          , 0             , NULL},
    {"HY4_MMPROJ", CE_STR, CE_HY4, 0, NULL},
    {"I3_AVX512",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"I3_AVX512_TEST",                   CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"I4S",                              CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"I4_ACC512",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"I4_ACC512_TEST",                   CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"IDOT",                             CE_INT   , CE_COLIBRI | CE_INKLING | CE_OLMOE | CE_QWEN    , 0             , NULL},
    {"IDOT_GS",                          CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"INK2_CC_GRAPH",                    CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK2_METAL",                       CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP",                         CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP_ADAPT",                   CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP_CHAIN",                   CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP_HEAD",                    CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP_K",                       CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"INK2_MTP_ORACLE",                  CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_DENSE_Q4",                     CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"INK_FILL_ASYNC",                   CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_FILL_DELAY_US",                CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"INK_FILL_DIRECT",                  CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_FILL_THREADS",                 CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"INK_GX_GROUP",                     CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_METAL_MIN_S",                  CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"INK_METAL_SHARED",                 CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_PREFIX_LOG",                   CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"INK_PROMPT_LOG",                   CE_BOOL  , CE_INKLING                                      , 0             , NULL},
    {"INK_SEGMENT_BITS",                 CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"INK_SHARED_BATCH",                 CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"K3_BITS",                          CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_CHAT_IDS",                      CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_CHUNK",                         CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_CUDA",                          CE_INT   , CE_KIMI                                         , CE_LAUNCHER             , NULL},
    {"K3_DEBUG_OUT",                     CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_DIRECT",                        CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_DIRS",                          CE_PATH  , CE_KIMI                                         , 0             , NULL},
    {"K3_EXPERT_GB",                     CE_FLOAT , CE_KIMI                                         , 0             , NULL},
    {"K3_HEAD_BITS",                     CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_IDOT",                          CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_LAYERS",                        CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_LOAD_THREADS",                  CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_LOGITS",                        CE_PATH  , CE_KIMI                                         , 0             , NULL},
    {"K3_MAXT",                          CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_METAL",                         CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_MLA_BITS",                      CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_MMAP",                          CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_PIPE",                          CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_PREFIX_LOG",                    CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_STAT_EVERY",                    CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_THINK",                         CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_TOPP",                          CE_FLOAT , CE_KIMI                                         , 0             , NULL},
    {"K3_TRACE",                         CE_PATH  , CE_KIMI                                         , 0             , NULL},
    {"K3_VALIDATE_LAYER",                CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_VALIDATE_OUT",                  CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_VALIDATE_TOKEN",                CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_VAL_LOGITS",                    CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_VK",                            CE_STR   , CE_KIMI                                         , 0             , NULL},
    {"K3_VK_GB",                         CE_FLOAT , CE_KIMI                                         , 0             , NULL},
    {"K3_VK_UP",                         CE_INT   , CE_KIMI                                         , 0             , NULL},
    {"K3_X0",                            CE_PATH  , CE_KIMI                                         , 0             , NULL},
    {"KIMI_DSA_INDEXER", CE_BOOL, CE_KIMI, 0, NULL},
    {"KV16", CE_INT, CE_COLIBRI | CE_OLMOE, 0, NULL},
    {"KV8",                              CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KV8_GS",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KVB_FLASH",                        CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KVB_FLASH_MB",                     CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KVB_TILE_MB",                      CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KVSAVE",                           CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"KV_SLOTS", CE_INT, CE_COLIBRI | CE_GLM53 | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO, CE_LAUNCHER, NULL},
    {"KV_TQ",                            CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"KV_TQ_POLAR",                      CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"LANG", CE_STR, 0, 0, NULL},
    {"LC_ALL", CE_STR, 0, 0, NULL},
    {"LEDGER_OUT", CE_STR, CE_COLIBRI | CE_QWEN | CE_QWEN38 | CE_OLMOE | CE_KIMI | CE_INKLING | CE_GLM53 | CE_DSV4 | CE_DSV41, 0, NULL},   /* Ledger's capture directory: the CUDA backends write their memory map there (ledger_map.h) */
    {"LOCALAPPDATA", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, 0, NULL},   /* the system's: where the Vulkan pipeline cache goes (vk_pcache.h) */
    {"LOOKA",                            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"LORA_UNSAFE", CE_STR, CE_COLIBRI, 0, NULL},
    {"MAX_NEW",                          CE_INT   , CE_OLMOE                                        , CE_LAUNCHER             , NULL},
    {"MG_DFLASH", CE_STR, CE_MUSE_GLIMMER, 0, NULL},   /* DFlash-2 drafter directory (HF safetensors dir produced by tools/muse_glimmer_dflash_import.py); speculative decoding is GPU-only and NOT yet functional — parsed and refused gracefully when set */
    {"MG_ILV16", CE_BOOL, CE_MUSE_GLIMMER, 0, NULL},
    {"MG_MAXT", CE_INT, CE_MUSE_GLIMMER, 0, NULL},
    {"MG_MAX_IMAGE_TOKENS", CE_INT, CE_MUSE_GLIMMER, 0, NULL},   /* vision: cap on the image's patch-token rows (default 1024, ceiling 4096); an image over the cap is refused, never truncated */
    {"MG_MMPROJ", CE_STR, CE_MUSE_GLIMMER, 0, NULL},   /* the vision tower's GGUF (mmproj-*.gguf); unset or 0: text only */
    {"MG_THREADS", CE_INT, CE_MUSE_GLIMMER, 0, NULL},
    {"MIMO_CAP", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_CHUNK", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_CTX", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_DENSE_BITS", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_DIRECT", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_DIRS", CE_PATH, CE_MIMO, 0, NULL},
    {"MIMO_IDOT", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_LAYERS", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_LOGITS", CE_STR, CE_MIMO, 0, NULL},
    {"MIMO_MTP", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_MTP_DRAFTS", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_MTP_ORACLE", CE_PATH, CE_MIMO, 0, NULL},
    {"MIMO_MTP_ORACLE_SKIP", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_MTP_P", CE_STR, CE_MIMO, 0, NULL},
    {"MIMO_READ_THREADS", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_STATS", CE_INT, CE_MIMO, 0, NULL},
    {"MIMO_TRACE", CE_STR, CE_MIMO, 0, NULL},
    {"MIMO_VISION_DUMP", CE_STR, CE_MIMO, 0, NULL},
    {"MIMO_VK_EXPERTS", CE_INT, CE_MIMO, 0, NULL},
    {"ML4_MMPROJ", CE_STR, CE_COLIBRI, 0, NULL},
    {"ML4_VISION", CE_STR, CE_COLIBRI, 0, NULL},
    {"ML4_VISION_GPU", CE_STR, CE_COLIBRI, 0, NULL},
    {"ML4_VIS_DUMP", CE_STR, CE_COLIBRI, 0, NULL},
    {"MLOCK",                            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"MODEL",                            CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"MOE_GQ_PAR", CE_BOOL, CE_QWEN, 0, NULL},
    {"MTP",                              CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"MTP_DEBUG",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"MTP_PRENORM",                      CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"MTP_PSTEP", CE_INT, CE_COLIBRI, 0, NULL},
    {"MTP_SWAP",                         CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"NCM_CACHE_GB", CE_FLOAT, CE_NEMOCHONK, 0, NULL},
    {"NCM_CHUNK", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NCM_DUMP", CE_PATH, CE_NEMOCHONK, 0, NULL},
    {"NCM_DUMP_POS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NCM_EXVIEW", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NCM_PROF", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NCM_WIDE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ADVISE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_DMMA", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_DMMA_DENSE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_KS4", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_ROWS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_SPLITS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_ATTN_TC", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_CACHE_GB", CE_FLOAT, CE_NEMOCHONK, 0, NULL},
    {"NC_DSA_DROWS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_DSA_MMA", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_DSA_PSPLIT", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_DSA_TOPK", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_EARLY", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_EMB_BF", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_EMB_RAM", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_F32_ROW", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_FREE_ALL", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GDP4", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GDP_CONV_T", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GDP_ROWS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_GDP_WY", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GEMM_DB", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GEMM_TC", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GG_DENSE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GG_FAST", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GG_HOSTMX", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GG_RAW", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_GPU_LIB", CE_STR, CE_NEMOCHONK, 0, NULL},
    {"NC_GPU_SHARE", CE_FLOAT, CE_NEMOCHONK, 0, NULL},
    {"NC_GRAPH", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_HIT_FIRST", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_INST", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_KV16", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_L2PF", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_L2PF_BLOCKS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_LOOKUP", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_LOOKUP_FAKE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_LOOKUP_MIN", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_MOE_OV", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_MTP", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_MTP_TAIL", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_MX_TM", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_NO_USAGE_SAVE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_NO_WARM", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PACK", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PAIR", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PCHUNK", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_AHEAD", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_CPU_ROWS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_EARLY", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_GPU", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_HQ", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_IQ", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_LOG", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_PROF", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_RAW", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_TIME", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PF_WARM", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PIN", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PP_GATES", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PP_GEMM", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PP_WCACHE_MB", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PREFILL", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_PRING", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PROMOTE", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PROWS", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_PSUPER", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_Q8", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_RESIDENT", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ROUTER_F32", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_ROUTE_FUSED", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_SCREEN", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_SCREEN_CHECK", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_SGEMM", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_SLOT_FIT", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_SPLIT_ATTN", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_STAGE_PIPE", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_STEP_PROF", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_TAIL_SKIP", CE_INT, CE_NEMOCHONK, 0, NULL},
    {"NC_TAIL_UP", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_TF32", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_VISION", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NC_VISION_DUMP", CE_STR, CE_NEMOCHONK, 0, NULL},
    {"NC_VISION_GPU", CE_BOOL, CE_NEMOCHONK, 0, NULL},
    {"NGEN",                             CE_INT   , CE_COLIBRI | CE_DSV4 | CE_HY4                   , CE_LAUNCHER             , NULL},
    {"NOGPU",                            CE_STR   , CE_INKLING                                      , 0             , NULL},
    {"NOPACK",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"NOSTREAM",                         CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"NUCLEUS",                          CE_FLOAT , CE_COLIBRI | CE_OLMOE                           , 0             , NULL},
    {"N_NEW",                            CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"OMP_NUM_THREADS", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_HY4 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_NEMOCHONK, 0, NULL},
    {"OMP_PLACES", CE_STR, CE_DSV4 | CE_GLM53 | CE_DSV41, 0, NULL},
    {"OMP_PROC_BIND", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"OMP_WAIT_POLICY", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV4 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_ERGO | CE_HY4, 0, NULL},   /* omp_spin.c, as GOMP_SPINCOUNT */
    {"OPENAI",                           CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"ORACLE_STRICT", CE_BOOL, CE_COLIBRI, 0, NULL},
    {"ORACLE_TF_MAX_MISMATCHES",          CE_INT   , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"PAR_LOAD",                         CE_INT   , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"PF_AHEAD",                         CE_INT   , CE_QWEN                                         , 0             , NULL},
    {"PF_CHUNK",                         CE_INT   , CE_QWEN                                         , 0             , NULL},
    {"PILOT",                            CE_INT   , CE_COLIBRI | CE_OLMOE | CE_QWEN                 , 0             , NULL},
    {"PILOT_EVICT_GUARD",                CE_INT   , CE_COLIBRI | CE_OLMOE                           , 0             , NULL},
    {"PILOT_K",                          CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PILOT_REAL",                       CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PILOT_THREADS",                    CE_INT   , CE_QWEN                                         , 0             , NULL},
    {"PILOT_TWO",                        CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PILOT_WORKERS",                    CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PIN",                              CE_STR   , CE_COLIBRI | CE_INKLING                         , 0             , NULL},
    {"PIN_FILL",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PIN_GB",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"PIN_N",                            CE_INT   , CE_INKLING                                      , 0             , NULL},
    {"PIPE",                             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PIPE_WORKERS",                     CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PLANAR",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"PPL",                              CE_INT   , CE_OLMOE | CE_QWEN | CE_QWEN38                 , 0             , NULL},
    {"PREFETCH",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PROF",                             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"PROMPT",                           CE_STR   , CE_ALL | CE_COLIBRI | CE_HY4, CE_LAUNCHER             , NULL},
    {"Q36_CHUNK_HYBRID", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_CODES_GB", CE_FLOAT, CE_QWEN, 0, NULL},
    {"Q36_DN_GPU", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_EOS",                          CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"Q36_EXPERT_AMX", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_EXPERT_JOBS", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_GGUF_ROPE_PERM", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_GGUF_STAGE_KB", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_GREEDY_CARD", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_ILV16", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_IQ3S_CODES", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_KV", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_KV_RING", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_KV_RING_SPARE", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_MAXT",                         CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"Q36_MMPROJ", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_DMOE", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_DRAFTS", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_MTP_DUMP", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_MTP_FORCE", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_GPU", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_PMIN", CE_FLOAT, CE_QWEN, 0, NULL},
    {"Q36_MTP_PSTEP", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_VOCAB", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MTP_VOCAB_IDS", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_MUX_ROWS", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_OFFER_SHEXP", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_PRELOAD", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_PRELOAD_THREADS", CE_INT, CE_QWEN, 0, NULL},
    {"Q36_STAGE_PART", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_SYCL_GROUP_PROMOTE", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_SYCL_HEAD_SPLIT", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_SYCL_ROUTE", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_SYCL_ROUTE_GUARD", CE_BOOL, CE_QWEN, 0, NULL},
    {"Q36_VIS_DUMP", CE_STR, CE_QWEN, 0, NULL},
    {"Q36_YARN",                         CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"Q38_ACT_COV", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_ACT_DUMP", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_ACT_DUMP_LAYERS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_ACT_STATS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_BOUNDARY_LAYERS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_BOUNDARY_ROW", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_BOUNDARY_STATE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_BOUNDARY_TRACE", CE_PATH, CE_QWEN38, 0, NULL},
    {"Q38_DFLASH_SELECTOR_CONFIDENCE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_DIRECT",                       CE_BOOL  , CE_QWEN38                                      , 0             , NULL},
    {"Q38_DN_GPU", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_DRAFT_HEAD", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_EOS",                          CE_INT   , CE_QWEN38                                       , 0             , NULL},
    {"Q38_EXPERT_INT2", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_EXPERT_INT4", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_EXPERT_LOWBIT", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_EXPERT_PARALLEL_READS",        CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_EXPERT_PARTIAL", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_EXPERT_PREFETCH",              CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_FP8_KERNEL", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_HC_APPLY_NORM", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_HC_BF16", CE_BOOL, CE_QWEN38, 0, NULL}, /* Under HIP the hyper-connection streams in BF16 (an answer's words may change); 0: floats. */
    {"Q38_HC_RONLY", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_HC_SEG_NORM", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_HEAD_PIN_MARKS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_HIST_PROMPT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_HIST_START", CE_FLOAT, CE_QWEN38, 0, NULL},
    {"Q38_HKV_VERIFY", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_HOST_KV_CODES", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_IK_POOLED", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_ILV16", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_ILV16_TIER", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_KH_KEEP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_KQ_CODES", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_KV", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_KVD_ASYNC", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_KV_HINT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_HYBRID", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_HYBRID_CARD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_HYBRID_POOL", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_L1_ASYNC", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_MISS_AHEAD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_MISS_THREADS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_LM_ONE_MIN", CE_INT, CE_QWEN38, 0, NULL}, /* A prompt of one chunk and this many rows or more (1024; 0 never) run layer by layer, its streams in BF16. */
    {"Q38_LM_PICK_ONCE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_POOL_AHEAD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_PROF", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_ROUTE_ONCE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LM_SUMS_IN_PLACE", CE_BOOL, CE_QWEN38, 0, NULL}, /* The layer-major apply reading the group's sums where they are; 0: copied first. */
    {"Q38_LOOKAHEAD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_LOOKAHEAD_MAX", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_MAXT",                         CE_INT   , CE_QWEN38                                       , 0             , NULL},
    {"Q38_METAL_AHEAD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_DEC", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_DECODE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_DEC_NS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_DNL", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_DN_CHUNK", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_KEEPALIVE_MS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_MIN_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_MM_OLD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_MOE_OLD", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_PIPE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_PIPE_GROUP", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_POLL_STEP_US", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_POLL_US", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_METAL_QSA", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_RESIDENT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_METAL_ROUTE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MISS_STAGE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MISS_STAGE_FILE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MISS_STAGE_MIN", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_MMPROJ", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MOE_GROUPED", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MTP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MTP_CAP", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_MTP_CHAIN", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MTP_DRAFTS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MTP_DUMP", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MTP_FORCE", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MTP_KV_ONLY", CE_BOOL, CE_QWEN38, 0, NULL}, /* 0: a prompt's MTP head rows before its last 128 run their attention too (the CUDA chain). */
    {"Q38_MTP_MINP", CE_FLOAT, CE_QWEN38, 0, NULL},
    {"Q38_MTP_PFIRST", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MTP_PROMPT_MLP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MTP_PSTEP", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_MTP_VOCAB", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_MTP_WIRING", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_MUX_TIER", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_NATIVE_BF16",                  CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_NATIVE_FP8",                   CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_PLE_ADVISE", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_PLE_CACHE_MB", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_PLE_COALESCE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_PLE_PREFETCH",                 CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_PREFILL_BATCH",                CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_PREFILL_BATCH_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_PREFILL_GPU", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_PREFILL_GPU_BALANCE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_PREFILL_TIER_NOTE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_PREFILL_WORKSPACE_MIB", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_PREFIX_DIR", CE_PATH, CE_QWEN38, 0, NULL},
    {"Q38_PREFIX_DISK", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_PREFIX_DISK_MB", CE_FLOAT, CE_QWEN38, 0, NULL},
    {"Q38_PREFIX_LOG",                   CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_PROMPT_PROMOTE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_QSA_CACHE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_QSC_CARVE", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_READ_SPLIT", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_ROUTER_AVX2", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_ROWS_SHORT", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_SNAP_INPASS", CE_BOOL, CE_QWEN38, 0, NULL}, /* The answer's snapshot taken inside the forward that reads the prompt to its end (on with coli_hip.dll, else off); 0: a forward of the opening apart. */
    {"Q38_TIER_RANK_ORDER", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_CPU_INT4", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_CPU_INT8", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_GPU", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_GPU_I8", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_GPU_I8_ROWS", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_INT4_HEAD", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_MIN_KB", CE_INT, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_SELFTEST", CE_BOOL, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_SKIP", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_STATS", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_TRUNK_STATS_IN", CE_STR, CE_QWEN38, 0, NULL},
    {"Q38_VISION",                       CE_BOOL  , CE_QWEN38                                       , 0             , NULL},
    {"Q38_WARM_ROUNDS", CE_INT, CE_QWEN38, 0, NULL},
    {"QIV_PROFILE", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"QT_ADAPTIVE", CE_BOOL, CE_QWEN, 0, NULL},
    {"QT_FAIL_INIT_LATE", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QT_GGUF_ARENA", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QT_HOME", CE_STR, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QT_INT4_ARENA", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QT_LAYER_SPLIT", CE_INT, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QT_NO_WARMSTART",                  CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"QT_PREFILL_REPLAN", CE_STR, CE_QWEN, 0, NULL},
    {"QT_PREFILL_REPLAN_MAX", CE_INT, CE_QWEN, 0, NULL},
    {"QT_UPLOAD_SYNC", CE_BOOL, CE_QWEN | CE_QWEN38, 0, NULL},
    {"QWEN36_CACHE_EXPECTED", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_CPU_MATMUL", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_EXPERTS_IN_PLACE", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_EXPERTS_QC", CE_PATH, CE_QWEN, 0, NULL},
    {"QWEN36_FAST_EXPERTS", CE_INT, CE_QWEN, 0, NULL},
    {"QWEN36_FAST_GUESSED", CE_INT, CE_QWEN, 0, NULL},
    {"QWEN36_METAL_EXACT", CE_BOOL, CE_QWEN | CE_QWEN38 | CE_INKLING, 0, NULL},
    {"QWEN36_METAL_KEEPALIVE", CE_BOOL, CE_QWEN | CE_QWEN38 | CE_INKLING, 0, NULL},
    {"QWEN36_MTP", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_MTP_MIN_P", CE_FLOAT, CE_QWEN, 0, NULL},
    {"QWEN36_PREFETCH", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_PREFILL_STREAM", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN36_PROMPT_ROWS", CE_INT, CE_QWEN, 0, NULL},
    {"QWEN36_QPACK", CE_PATH, CE_QWEN, 0, NULL},
    {"QWEN36_QPACK_SLOTS", CE_INT, CE_QWEN, 0, NULL},
    {"QWEN3_ASR_AUDIO_EMB", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DEBUG_LAYER0", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DEBUG_TIMING", CE_BOOL, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DEBUG_TOPK", CE_INT, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DUMP", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DUMP_LAST_HIDDEN", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_DUMP_LAYERS", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWEN3_ASR_ROPE_THETA", CE_STR, CE_QWEN3ASR, 0, NULL},
    {"QWENIMAGE_ORACLE_TAG", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"QWENIMAGE_PRINT_TOKENS", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"QWENIMAGE_PROF", CE_STR, CE_QWENIMAGE, 0, NULL},
    {"QWEN_DENSE_BATCH",                 CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"QWEN_DENSE_CACHE", CE_STR, CE_QWEN, 0, NULL},
    {"QWEN_DENSE_CACHE_VERIFY", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN_EXPERT_ACT", CE_STR, CE_QWEN, 0, NULL},
    {"QWEN_EXPERT_CACHE_BYTES", CE_INT, CE_QWEN, 0, NULL},
    {"QWEN_EXPERT_KERNEL", CE_BOOL, CE_QWEN, 0, NULL},
    {"QWEN_SHARED_BATCH",                CE_STR   , CE_QWEN                                         , 0             , NULL},
    {"RAM_GB", CE_FLOAT, CE_COLIBRI | CE_DSV4 | CE_KIMI | CE_OLMOE | CE_QWEN | CE_HY4, CE_LAUNCHER, NULL},
    {"RANS_AVX512",                      CE_STR   , CE_ALL                                          , 0             , NULL},
    {"RANS_NEON",                        CE_STR   , CE_ALL                                          , 0             , NULL},
    {"RANS_PATH",                        CE_PATH  , CE_ALL                                          , 0             , NULL},
    {"REF",                              CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"REF_FORCE",                        CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"REPIN",                            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"REPIN_VERBOSE",                    CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"REPLAY",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"REP_PEN",                          CE_FLOAT , CE_INKLING                                      , 0             , NULL},
    {"ROUTE_AGREE",                      CE_INT   , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"ROUTE_ALPHA",                      CE_FLOAT , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"ROUTE_DEBUG", CE_STR, CE_QWEN, 0, NULL},
    {"ROUTE_J",                          CE_INT   , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"ROUTE_M",                          CE_INT   , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"ROUTE_P",                          CE_FLOAT , CE_COLIBRI | CE_QWEN, 0             , NULL},
    {"ROUTE_TRACE", CE_STR, CE_ALL | CE_COLIBRI | CE_DSV4 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN38 | CE_QWEN | CE_DSV41 | CE_MIMO | CE_ERGO, 0, NULL},
    {"RSS_GUARD_GB",                     CE_FLOAT , CE_COLIBRI                                      , 0             , NULL},
    {"SCHEMA",                           CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"SCORE",                            CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"SCORE_PREFIX",                     CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"SEED", CE_INT, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_INKLING | CE_MIMO | CE_QWEN | CE_QWEN38 | CE_ERGO, 0, NULL},
    {"SERVE", CE_INT, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4 | CE_ERGO | CE_NEMOCHONK, CE_LAUNCHER, NULL},
    {"SERVE_BATCH",                      CE_INT   , CE_COLIBRI | CE_GLM53 | CE_OLMOE, CE_LAUNCHER             , NULL},
    {"SMOOTH",                           CE_FLOAT , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"SNAP", CE_STR, CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN | CE_QWEN38 | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4 | CE_ERGO | CE_NEMOCHONK, CE_LAUNCHER, NULL},
    {"SNAP_MIRROR",                      CE_STR   , CE_COLIBRI | CE_DSV4 | CE_DSV41 | CE_GLM53, 0             , NULL},
    {"SPEC",                             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"SPEC_PIN",                         CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"STATS",                            CE_STR   , CE_COLIBRI                                      , 0             , NULL},
    {"TEMP", CE_FLOAT, CE_COLIBRI | CE_OLMOE | CE_KIMI | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_MIMO | CE_LAYA | CE_GLINER | CE_HY4, CE_DEPRECATED, "COLI_TEMP"},
    {"TF",                               CE_STR   , CE_COLIBRI | CE_QWEN                            , 0             , NULL},
    {"THINK",                            CE_INT   , CE_COLIBRI | CE_INKLING                         , 0             , NULL},
    {"TOK",                              CE_STR   , CE_QWEN | CE_QWEN38                             , 0             , NULL},
    {"TOKENS",                           CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"TOK_ONLY", CE_STR, CE_QWEN, 0, NULL},
    {"TOPK",                             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"TOPP",                             CE_FLOAT , CE_COLIBRI | CE_INKLING                         , 0             , NULL},
    {"TRUNK_RESIDENT_LAYERS", CE_INT, CE_COLIBRI, 0, NULL},
    {"URING",                            CE_INT   , CE_COLIBRI                                      , 0             , NULL},
    {"USAGE_SAVE", CE_STR, CE_ALL | CE_COLIBRI | CE_DSV4 | CE_GLM53 | CE_INKLING | CE_KIMI | CE_OLMOE | CE_QWEN38 | CE_QWEN | CE_DSV41 | CE_MIMO | CE_HY4 | CE_ERGO, 0, NULL},
    {"USERPROFILE", CE_STR, 0, 0, NULL},   /* colibri-tui: the home folder on Windows, where ~/colibri-images goes */
    {"V41_ATTN_ALL", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CACHE_FLOOR", CE_INT, CE_DSV41, 0, NULL},
    {"V41_CPU_PAIRS", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_DECODE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_GATE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_MULTI", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_SEG_COPY", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_SHARED_LATE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_CUDA_SUM_WAIT", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_DIRECT", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_DSPARK", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_DSPARK_GATE", CE_INT, CE_DSV41, 0, NULL},
    {"V41_DSPARK_MAX", CE_INT, CE_DSV41, 0, NULL},
    {"V41_DSPARK_MINACC", CE_INT, CE_DSV41, 0, NULL},
    {"V41_ENGRAM_ADVISE", CE_STR, CE_DSV41, 0, NULL},
    {"V41_ENGRAM_ROWS", CE_INT, CE_DSV41, 0, NULL},
    {"V41_ENGRAM_STAGE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_ENGRAM_STAGE_THREADS", CE_INT, CE_DSV41, 0, NULL},
    {"V41_FETCH_AHEAD", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_INDEX_OWNER", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_LEDGER", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_LEDGER_FLOOR", CE_STR, CE_DSV41, 0, NULL},
    {"V41_LEDGER_MAX", CE_INT, CE_DSV41, 0, NULL},
    {"V41_LOOKAHEAD", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_LOOKAHEAD_K", CE_INT, CE_DSV41, 0, NULL},
    {"V41_LOOKAHEAD_N", CE_INT, CE_DSV41, 0, NULL},
    {"V41_MHC_FUSED", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_MOE_BLOCK", CE_INT, CE_DSV41, 0, NULL},
    {"V41_NOTE_REF", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_PHASES", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_PREFETCH", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_PREFETCH_MIN", CE_INT, CE_DSV41, 0, NULL},
    {"V41_PREFILL_TAIL", CE_INT, CE_DSV41, 0, NULL},
    {"V41_READ_DEPTH", CE_INT, CE_DSV41, 0, NULL},
    {"V41_SHARED_FIRST", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_SPEC_FORCE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_STATS", CE_BOOL, CE_DSV41, 0, NULL},
    {"V41_TIER", CE_STR, CE_DSV41, 0, NULL},
    {"V41_TRACE", CE_BOOL, CE_DSV41, 0, NULL},
    {"V4_BANK_MAKE_ROOM", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_COMP_BATCH", CE_INT, CE_DSV4, 0, NULL},
    {"V4_COMP_EMIT_PAR", CE_INT, CE_DSV4, 0, NULL},
    {"V4_DECODE_GPU_PROJ", CE_INT, CE_DSV4, 0, NULL},
    {"V4_DECODE_PROJ6", CE_INT, CE_DSV4, 0, NULL},
    {"V4_DRAFT",                         CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"V4_EXPERT_UNION",                  CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"V4_GPU_RESIDENT_FIRST", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_GPU_ROUTE_REUSE", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_HC_TEAM", CE_INT, CE_DSV4, 0, NULL},
    {"V4_HOT_SPLIT", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_IDX_BATCH",                     CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_IDX_FAST", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_IDX_FUSED", CE_INT, CE_DSV4, 0, NULL},
    {"V4_IDX_IDENTITY",                  CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_LAYER_FUSED", CE_INT, CE_DSV4, 0, NULL},
    {"V4_LAYER_FUSED_EMIT", CE_INT, CE_DSV4, 0, NULL},
    {"V4_LAYER_FUSED_VERIFY", CE_INT, CE_DSV4, 0, NULL},
    {"V4_LOADER_LANES",                  CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"V4_MIRROR_BLOCK", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_MIRROR_BLOCK_VERIFY", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_MOE_BANK_FULL",                 CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_MOE_BANK_RESIDENT",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_MOE_BATCH_PROF", CE_INT, CE_DSV4, 0, NULL},
    {"V4_MOE_REFILL_GROUP",              CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP",                           CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP_CONF", CE_FLOAT, CE_DSV4, 0, NULL},
    {"V4_MTP_DRAFT",                     CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP_GB",                        CE_FLOAT , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP_GPU", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_MTP_GPU_MIRRORS",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP_LOG", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_MTP_MIN",                       CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"V4_MTP_MISS", CE_INT, CE_DSV4, 0, NULL},
    {"V4_MTP_NOISE", CE_INT, CE_DSV4, 0, NULL},
    {"V4_MTP_PARTIAL_KEEP",              CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"V4_NGRAM",                         CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"V4_NGRAM_PARTIAL_KEEP",            CE_BOOL  , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFILL_CHAIN", CE_INT, CE_DSV4, 0, NULL},
    {"V4_PREFILL_CHUNK",                 CE_INT   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFILL_SEGMENT",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFIX_CKPT",                   CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFIX_CKPT_DISK",              CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFIX_CKPT_MIN",               CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFIX_CKPT_SLOTS",             CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_PREFIX_LOG",                    CE_STR   , CE_DSV4                                         , 0             , NULL},
    {"V4_RAM_PROMPT_COLD", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_REPLAY_TRACE", CE_PATH, CE_DSV4, 0, NULL},
    {"V4_ROUTE_FORCED_ONLY", CE_INT, CE_DSV4, 0, NULL},
    {"V4_SERVE_STATS_LOG", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_SLAB_SHIFT", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_UPLOAD_FENCE", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_UPLOAD_PIECES", CE_INT, CE_DSV4, 0, NULL},
    {"V4_UPLOAD_THREAD", CE_BOOL, CE_DSV4, 0, NULL},
    {"V4_WO_CHAIN", CE_INT, CE_DSV4, 0, NULL},
    {"VK_PROF", CE_STR, CE_ALL | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},
    {"WARMUP",                           CE_INT   , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"WAYLAND_DISPLAY", CE_STR, 0, 0, NULL},   /* colibri-tui: a Wayland desktop, its clipboard through wl-copy */
    {"WIDE",                             CE_INT   , CE_OLMOE | CE_QWEN                              , 0             , NULL},
    {"XDG_CACHE_HOME", CE_STR, CE_COLIBRI | CE_KIMI | CE_INKLING | CE_OLMOE | CE_DSV4 | CE_QWEN | CE_GLM53 | CE_QWEN38 | CE_DSV41 | CE_QWENIMAGE | CE_MIMO | CE_LAYA | CE_GLINER, 0, NULL},   /* the system's: where the Vulkan pipeline cache goes (vk_pcache.h) */
    {"XEXP",                             CE_INT   , CE_COLIBRI                                      , 0             , NULL},
};
#define COLI_ENV_N ((int)(sizeof(coli_env_table) / sizeof(coli_env_table[0])))

static const char *coli_env_type_name(unsigned char t) {
    switch (t) {
    case CE_BOOL:  return "bool";
    case CE_INT:   return "int";
    case CE_FLOAT: return "float";
    case CE_PATH:  return "path";
    default:       return "string";
    }
}

static const ColiEnvVar *coli_env_find(const char *name) {
    int lo = 0, hi = COLI_ENV_N - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, c = strcmp(coli_env_table[mid].name, name);
        if (c < 0) lo = mid + 1;
        else if (c > 0) hi = mid - 1;
        else return &coli_env_table[mid];
    }
    return NULL;
}

/* The names on a SYCL build (docs/ai-engineering/arc/design/sycl-naming.md): every COLI_CUDA<suffix> switch is
 * also read as COLI_SYCL<suffix> (COLI_CUDA=1 is COLI_SYCL=1, COLI_CUDA_CHAIN is COLI_SYCL_CHAIN), and every
 * CUDA_<suffix> as SYCL_<suffix> (CUDA_EXPERT_GB is SYCL_EXPERT_GB), so that a user of an Intel card never
 * meets the word CUDA. coli_env_sycl_aliases() copies a SYCL name that is set into the CUDA row the engines
 * read, once, at the start of every engine's main (before the first read of any of them and before the OpenMP
 * re-exec, whose child inherits the copies). Both set to different values: the COLI_CUDA value wins and one
 * line says so. A row that already has the SYCL name of its own (the Intel-only COLI_SYCL_* switches) is no
 * alias; the registry check forbids a pair. The special cases are the few where the suffix would clash:
 * COLI_SYCL_PROFILE is the device profile, so the timing profile COLI_CUDA_PROFILE is read as COLI_SYCL_TIMING
 * (a row of its own, the one alias whose name is a row). Not a SYCL build: nothing, and the SYCL names stay
 * unknown. */
#ifdef COLI_SYCL
static const char *const coli_env_sycl_special[][2] = {   /* { SYCL name, CUDA row } */
    {"COLI_SYCL_TIMING", "COLI_CUDA_PROFILE"},
};
#define COLI_ENV_SYCL_SPECIAL_N ((int)(sizeof coli_env_sycl_special / sizeof coli_env_sycl_special[0]))

/* the name a CUDA row is read under on a SYCL build, in buf; 0 when the row has none */
static int coli_env_sycl_name(const char *cuda, char *buf, size_t n) {
    for (int i = 0; i < COLI_ENV_SYCL_SPECIAL_N; i++)
        if (!strcmp(cuda, coli_env_sycl_special[i][1])) { snprintf(buf, n, "%s", coli_env_sycl_special[i][0]); return 1; }
    if (!strncmp(cuda, "COLI_CUDA", 9)) snprintf(buf, n, "COLI_SYCL%s", cuda + 9);
    else if (!strncmp(cuda, "CUDA_", 5)) snprintf(buf, n, "SYCL_%s", cuda + 5);
    else return 0;
    return 1;
}

/* the CUDA row a SYCL name is the alias of, or NULL */
static const ColiEnvVar *coli_env_sycl_row(const char *key) {
    char cuda[96];
    if (strlen(key) > 80) return NULL;
    for (int i = 0; i < COLI_ENV_SYCL_SPECIAL_N; i++)
        if (!strcmp(key, coli_env_sycl_special[i][0])) return coli_env_find(coli_env_sycl_special[i][1]);
    if (coli_env_find(key)) return NULL;
    if (!strncmp(key, "COLI_SYCL", 9) && (!key[9] || key[9] == '_')) snprintf(cuda, sizeof cuda, "COLI_CUDA%s", key + 9);
    else if (!strncmp(key, "SYCL_", 5)) snprintf(cuda, sizeof cuda, "CUDA_%s", key + 5);
    else return NULL;
    return coli_env_find(cuda);
}

static void coli_env_sycl_aliases(void) {
    for (int i = 0; i < COLI_ENV_N; i++) {
        const char *n = coli_env_table[i].name;
        char alias[96];
        int special = 0;
        for (int k = 0; k < COLI_ENV_SYCL_SPECIAL_N; k++) special |= !strcmp(n, coli_env_sycl_special[k][1]);
        if (strlen(n) > 80 || !coli_env_sycl_name(n, alias, sizeof alias) || (!special && coli_env_find(alias))) continue;
        const char *g = getenv(alias), *c;
        if (!g) continue;
        c = getenv(n);
        if (!c) setenv(n, g, 0);
        else if (strcmp(c, g))
            fprintf(stderr, "[env] %s and %s are both set (%s, %s): %s wins\n", alias, n, g, c, n);
    }
}
#else
static const ColiEnvVar *coli_env_sycl_row(const char *key) { (void)key; return NULL; }
#define coli_env_sycl_aliases() ((void)0)
#endif

/* Levenshtein, capped: only used to say "did you mean" on a name the user
 * already got wrong, so the O(n*m) on two short strings is irrelevant. */
static int coli_env_edit(const char *a, const char *b) {
    int la = (int)strlen(a), lb = (int)strlen(b);
    if (la > 63 || lb > 63) return 99;
    int prev[64], cur[64];
    for (int j = 0; j <= lb; j++) prev[j] = j;
    for (int i = 1; i <= la; i++) {
        cur[0] = i;
        for (int j = 1; j <= lb; j++) {
            int del = prev[j] + 1, ins = cur[j - 1] + 1, sub = prev[j - 1] + (a[i - 1] != b[j - 1]);
            int m = del < ins ? del : ins;
            cur[j] = m < sub ? m : sub;
        }
        memcpy(prev, cur, sizeof(int) * (size_t)(lb + 1));
    }
    return prev[lb];
}

/* The nearest known name, or NULL when nothing is close enough to suggest. */
static const char *coli_env_suggest(const char *name) {
    const char *best = NULL;
    int bd = 4;   /* 3 edits is already a stretch for a 10-char name */
    for (int i = 0; i < COLI_ENV_N; i++) {
        int d = coli_env_edit(name, coli_env_table[i].name);
        if (d < bd) { bd = d; best = coli_env_table[i].name; }
    }
    return best;
}

/* Names we own. An unknown FOO=1 in the environment is not our business, but an
 * unknown COLI_FOO=1 almost certainly is. */
/* Set by `coli serve` on the engine it starts and read back by coli, or read only by the
 * gateway (`openai_server.py`), never by an engine: not an unknown variable. */
static int coli_env_launcher_only(const char *n) {
    return !strcmp(n, "COLI_SERVE_PORT") || !strcmp(n, "COLI_TOOL_TRACE") || !strcmp(n, "NC_MAX_IMAGE_TOKENS") ||
           !strcmp(n, "COLI_TOP_P");
}

static int coli_env_is_ours(const char *n) {
    static const char *const prefixes[] = {
        "COLI_", "COLIBRI_", "K3_", "KIMI_", "INK_", "INK2_", "GLM53_", "G53_",
        "Q38_", "Q36_", "QWEN_", "QWEN36_", "QWENIMAGE_", "QIV_", "DSV4_", "V4_", "V41_", "MIMO_", "ERGO_",
        "HY4_", "ML4_", "PILOT_", "NC_", "NCM_", "QWEN3_ASR_", "MG_"
    };
    for (unsigned i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i)
        if (!strncmp(n, prefixes[i], strlen(prefixes[i]))) return 1;
    /* Qt's own QT_* (QT_QPA_PLATFORM, QT_IM_MODULE: set in many desktop sessions) share the
     * expert tier's prefix, so only a near miss of one of ours is a typo */
    const char *s;
    return !strncmp(n, "QT_", 3) && (s = coli_env_suggest(n)) && !strncmp(s, "QT_", 3);
}

/* Each engine bit's binary name, for the messages: every CE_* a row uses has one. */
static const struct { unsigned int bit; const char *name; } coli_env_owners[] = {
    {CE_COLIBRI, "colibri"}, {CE_KIMI, "kimi_k3"}, {CE_INKLING, "inkling"},
    {CE_OLMOE, "olmoe"}, {CE_DSV4, "deepseek-v4"}, {CE_QWEN, "qwen36"},
    {CE_GLM53, "glm53"}, {CE_QWEN38, "qwen38"}, {CE_DSV41, "deepseek-v41"},
    {CE_QWENIMAGE, "qwenimage"}, {CE_MIMO, "mimo"}, {CE_LAYA, "laya"},
    {CE_GLINER, "gliner_decide"}, {CE_HY4, "hy4_flash"}, {CE_ERGO, "ergo"},
    {CE_NEMOCHONK, "nemochonk"}, {CE_QWEN3ASR, "qwen3_asr"},
    {CE_MUSE_GLIMMER, "muse_glimmer"}};

/* A numeric variable's value is meant for it when it reads as a number: Windows sets TEMP to its
 * temporary folder in every process, which is not the old temperature knob (the engines ignore a
 * TEMP that is not a number too), so it says nothing. */
static int coli_env_meant(const ColiEnvVar *v, const char *value) {
    if (v->type != CE_INT && v->type != CE_FLOAT) return 1;
    char *end;
    strtod(value, &end);
    return end != value && !*end;
}

/* Compare the process environment against the table. `self` is the calling
 * engine's CE_* bit, `name` its binary name for the messages.
 *
 * Warns, does not exit: an unrecognised variable has never stopped a run before
 * and turning that into a hard failure would break scripts that set a knob for
 * whichever engine they might launch. COLI_ENV_STRICT=1 makes it fatal for CI
 * and for anyone who wants the guarantee.
 *
 * Returns the number of problems found. */
static int coli_env_check(unsigned int self, const char *name) {
    int bad = 0, strict = getenv("COLI_ENV_STRICT") && atoi(getenv("COLI_ENV_STRICT"));
    char **envp = COLI_ENVIRON;
    for (char **e = envp; e && *e; e++) {
        const char *eq = strchr(*e, '=');
        if (!eq || eq == *e) continue;
        size_t n = (size_t)(eq - *e);
        if (n >= 64) continue;
        char key[64];
        memcpy(key, *e, n);
        key[n] = 0;
        const ColiEnvVar *v = coli_env_find(key);
        if (!v) v = coli_env_sycl_row(key);   /* a SYCL build: COLI_SYCL<x> is COLI_CUDA<x>'s row */
        if (!v) {
            if (!coli_env_is_ours(key) || coli_env_launcher_only(key)) continue;   /* not ours, or coli's own */
            const char *s = coli_env_suggest(key);
            fprintf(stderr, "[env] unknown variable %s", key);
            if (s) fprintf(stderr, " -- did you mean %s?", s);
            fprintf(stderr, "\n");
            bad++;
            continue;
        }
        if (v->engines && !(v->engines & self) && !(v->flags & CE_LAUNCHER)) {
            fprintf(stderr, "[env] %s is not read by %s (it belongs to", key, name);
            for (unsigned i = 0; i < sizeof(coli_env_owners) / sizeof(coli_env_owners[0]); i++)
                if (v->engines & coli_env_owners[i].bit) fprintf(stderr, " %s", coli_env_owners[i].name);
            fprintf(stderr, ") -- it will have no effect\n");
            bad++;
            continue;
        }
        if ((v->flags & CE_DEPRECATED) && coli_env_meant(v, eq + 1))
            fprintf(stderr, "[env] %s is deprecated -- use %s\n", key, v->replacement ? v->replacement : "(nothing)");
    }
    if (bad && strict) {
        fprintf(stderr, "[env] COLI_ENV_STRICT=1 and %d problem(s) above\n", bad);
        exit(2);
    }
    return bad;
}

/* Every variable this engine reads, its type, and whether it is set right now.
 * Answers "is my export actually reaching the engine" without a debugger. */
static void coli_env_dump(unsigned int self, const char *name) {
    const char *enabled = getenv("COLI_ENV_DUMP");
    if (!enabled || !atoi(enabled)) return;
    int n = 0;
    for (int i = 0; i < COLI_ENV_N; i++) {
        const ColiEnvVar *v = &coli_env_table[i];
        if (!(v->engines & self)) continue;
        const char *val = getenv(v->name);
        fprintf(stderr, "  %-32s %-6s %s%s\n", v->name, coli_env_type_name(v->type),
                val ? "= " : "(unset)", val ? val : "");
        n++;
    }
    fprintf(stderr, "[env] %d variables for %s\n", n, name);
}

#endif /* COLI_ENV_H */
